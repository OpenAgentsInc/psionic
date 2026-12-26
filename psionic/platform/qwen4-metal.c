/* Native Apple Silicon Metal 4 inference engine for Qwen4-35B-A3B (qwen4exp).
   Implements psionic/platform/qwen4-engine.h over psionic/platform/metal-host.m and
   Coax-emitted psionic/lib/qwen4/kernels.coax -> qwen4-kernels.metal. */
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif

#include "qwen4-engine.h"
#include "qwen4-session.h"
#include "metal-host.h"
#include "metal-guard.h"
#include "qwen4-coax-bundle.h"
#include "qwen4-cartridge.h"
#include "qwen4-dvocab-table.h"
#include "psionic-serve-security.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#define QWEN4_PREFILL_CHUNK  4096
#define QWEN4_NG_CAP         16384
#define QWEN4_SCORE_BATCH    64
#define QWEN4_SEL_STRIDE     2052
#define QWEN4_GQA_SPLITS     8
#define QWEN4_ARGMAX_BLOCKS  256
#define QWEN4_MTP_RING_SLOTS 8   /* Supports draft_k up to 6 & Top-2 K5/K7 trees (<= 8 verify nodes) */
#define QWEN4_MTP_PEND_CAP   512 /* Deferred MTP KV catch-up capacity across SuffixDrafter, qwen4_step & MTP steps */
#define QWEN4_DVOCAB_SIZE    40960
#define QWEN4_TOPK_BLOCKS    64
#define QWEN4_TOPK_K         64
#define QWEN4_PEN_CAP        4096
#define QWEN4_INTERNAL_I4B   0x7004u
#define QWEN4_INTERNAL_Q8S   0x7008u
#define QWEN4_M5_MAX_GRPS    24
#define QWEN4_MAX_WRAPS      1024
#define QWEN4_MAX_TMP_WRAPS  512
#define QWEN4_KV_PAGE_TOKENS 32768
#define QWEN4_MAX_SNAPS      64
#define QWEN4_SNAP_KV_MAX    262144
#define QWEN4_LOOKUP_CAP     32768
#define QW4P_FLAG_DFLASH     128u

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

typedef struct {
    PmBuffer buf;
    int64_t  byte_off;
    int64_t  nbytes;
    PmBuffer ds_buf;
    int64_t  ds_byte_off;
    int64_t  ds_nbytes;
    PmBuffer q4s4_buf;
    int64_t  q4s4_byte_off;
    int64_t  q4s4_nbytes;
    PmBuffer q6s4_buf;
    int64_t  q6s4_byte_off;
    int64_t  q6s4_nbytes;
    PmBuffer q8s4_buf;
    int64_t  q8s4_byte_off;
    int64_t  q8s4_nbytes;
    PmBuffer mn_buf;
    int64_t  mn_byte_off;
    int64_t  mn_nbytes;
    int64_t  m5_blk_off;
    int64_t  m5_mn_blk_off;
    int      m5_grp;
    int      m5_has_dmin;
    int      m5_was_q8_trunk;
    uint32_t type;
    int      rows;
    int      cols;
    int      present;
} Q4GpuWeight;

typedef struct {
    PmBuffer i4b_qs;
    PmBuffer i4b_ds;
    PmBuffer i4b_mn;
    PmBuffer q8s_qs;
    PmBuffer q8s_ds;
    int64_t  i4b_blks;
    int64_t  i4b_mn_blks;
    int64_t  q8s_blks;
} Q4M5Arena;

typedef struct {
    int64_t f32_off; /* byte offset inside s->f32_weights_buf */
    int64_t count;   /* float elements */
    int     present;
} Q4F32Vec;

typedef struct {
    int is_recurrent;
    int qsa_slot;  /* 0..n_qsa-1 for full-attn layers, -1 for GDN */
    int gdn_slot;  /* 0..n_gdn-1 for recurrent layers, -1 for QSA */
    int is_ple;

    /* Hyper-connections */
    Q4F32Vec    hc_attn_norm;
    Q4GpuWeight hc_attn_down_inject;
    Q4GpuWeight hc_attn_down;
    Q4GpuWeight hc_attn_inject;
    Q4GpuWeight hc_attn_up;

    Q4F32Vec    hc_ffn_norm;
    Q4GpuWeight hc_ffn_down_inject;
    Q4GpuWeight hc_ffn_down;
    Q4GpuWeight hc_ffn_inject;
    Q4GpuWeight hc_ffn_up;

    /* Gated DeltaNet */
    Q4GpuWeight attn_qkv_gate;
    Q4GpuWeight attn_qkv;
    Q4GpuWeight attn_gate;
    Q4GpuWeight ssm_beta_alpha;
    Q4GpuWeight ssm_beta;
    Q4GpuWeight ssm_alpha;
    Q4GpuWeight ssm_out;
    Q4F32Vec    ssm_a;
    Q4F32Vec    ssm_dt;
    Q4F32Vec    ssm_norm;
    Q4F32Vec    ssm_conv1d;

    /* QSA Full Attention */
    Q4GpuWeight attn_qk_merged;
    Q4GpuWeight attn_q;
    Q4GpuWeight attn_k;
    Q4GpuWeight attn_v;
    Q4GpuWeight attn_output;
    Q4GpuWeight indexer_kq_merged;
    Q4GpuWeight indexer_q_proj;
    Q4GpuWeight indexer_k_proj;
    Q4F32Vec    attn_q_norm;
    Q4F32Vec    attn_k_norm;
    Q4F32Vec    indexer_q_norm;
    Q4F32Vec    indexer_k_norm;

    /* Layer-1 PLE */
    Q4GpuWeight ple_key;
    Q4GpuWeight ple_value;
    Q4F32Vec    ple_norm_key;
    Q4F32Vec    ple_norm_query;
    Q4F32Vec    ple_norm_conv;
    Q4F32Vec    ple_conv1d;

    /* MoE */
    Q4GpuWeight ffn_gate_inp;
    Q4GpuWeight ffn_gate_inp_bf16;   /* [256, 2048] BF16 lossless view for prefill matmul2d */
    Q4GpuWeight ffn_gate_inp_merged; /* [257, 2048] BF16 lossless merged expert + shexp_gate */
    Q4GpuWeight ffn_gate_exps;
    Q4GpuWeight ffn_up_exps;
    Q4GpuWeight ffn_gu_exps_m5;
    Q4GpuWeight ffn_down_exps;
    Q4GpuWeight ffn_gate_shexp;
    Q4GpuWeight ffn_up_shexp;
    Q4GpuWeight ffn_gu_shexp_m5;
    Q4GpuWeight ffn_down_shexp;
    Q4GpuWeight q4c1_down_shexp_fused; /* Non-destructive W_sh + dW_sh overlay; L->ffn_down_shexp stays pristine */
    Q4F32Vec    ffn_gate_inp_shexp;

    /* MTP NextN (only on layer il == n_layer) */
    Q4GpuWeight nextn_eh_proj;
    Q4F32Vec    nextn_enorm;
    Q4F32Vec    nextn_hnorm;
    Q4F32Vec    nextn_hc_head_norm;
    Q4GpuWeight nextn_hc_head_down;
    Q4GpuWeight nextn_hc_head_up;
} Q4LayerGpu;

typedef struct {
    PmBuffer k_cache_bf16; /* [max_ctx, 2, 256] u16 */
    PmBuffer v_cache_bf16; /* [max_ctx, 2, 256] u16 */
    PmBuffer k_pool_f32;   /* [max_blocks, 128] f32 */
    PmBuffer k_raw_ring;   /* [1024, 128] f32 */
    PmBuffer pos_ring;     /* [1024, 3] u32 */
    float    last_q_raw[512];
    int      has_last_q;
} Q4QsaSlot;

typedef struct {
    int       valid;
    uint64_t  last_used;
    int       pos;
    int       mrope_pos;
    int       mtp_pos;
    int       mtp_mrope_pos;
    int       has_logits;
    int32_t  *tokens;
    float    *gdn_ssm;       /* [n_gdn * 32 * 128 * 128] */
    float    *gdn_conv;      /* [n_gdn * 8192 * 3] */
    float    *ple_conv;      /* [8192 * 9] */
    int32_t   ple_prev[2];
    float    *qsa_tail_k;    /* [n_qsa_all * 4 * 128] */
    uint32_t *qsa_tail_pos;  /* [n_qsa_all * 4 * 3] */
    float    *mtp_h_nextn;   /* [8192] */
    float    *logits;        /* [n_vocab] */
    /* Optional host KV + k_pool backup for prefixes <= QWEN4_SNAP_KV_MAX so even interleaved prompts hit! */
    int       has_kv_backup;
    uint16_t *kv_k_bak;      /* [n_qsa_all * pos * (2 * kv_head_u16)] */
    uint16_t *kv_v_bak;      /* [n_qsa_all * pos * (2 * kv_head_u16)] */
    void     *kpool_bak;     /* [n_qsa_all * (pos/4) * 128] (fp16 or fp32) */
    uint64_t  salt_id;
    int64_t   expires_at_ms;
    int       request_tier;
    int       has_dflash_ring;
    int       dflash_pos;
    int       dflash_min_pos;
    uint16_t *dflash_k_bak;    /* [5 * 2048 * 256] BF16 */
    uint16_t *dflash_v_bak;    /* [5 * 2048 * 256] BF16 */
    size_t    dflash_ring_bytes;
    size_t    ssm_bytes_alloc;
    size_t    conv_bytes_alloc;
    size_t    tail_k_bytes_alloc;
    size_t    tail_p_bytes_alloc;
    size_t    kv_bytes_alloc;
    size_t    kp_bytes_alloc;
    size_t    logits_bytes_alloc;
    int       has_gdn_ckpt;
    int       is_fork;
    int       is_endpoint;
    int       lock_refs;
    int       swa_lock_refs;
    int       gdn_lock_refs;
} Q4PrefixSnap;

typedef struct {
    Qwen4Session       *sess;
    const Q4PrefixSnap *snap;
    int                 sp;
} Q4G2AsyncCtx;

#define QWEN4_HARNESS_CKPTS 4
#define QWEN4_GDN_ANAT_RING 5

typedef struct {
    int       valid;
    int       pos;
    int       mrope_pos;
    int       live_len;
    int       mtp_pos;
    int       mtp_mrope_pos;
    int       has_logits;
    int       has_topk;
    int       has_dflash_ring;
    int       dflash_pos;
    int       dflash_min_pos;
    int32_t   ple_prev[2];
    float    *gdn_ssm;
    size_t    gdn_ssm_bytes;
    float    *gdn_conv;
    size_t    gdn_conv_bytes;
    float    *ple_conv;
    size_t    ple_conv_bytes;
    float    *qsa_tail_k;
    uint32_t *qsa_tail_pos;
    float    *mtp_h_nextn;
    uint16_t *dflash_k_bak;
    uint16_t *dflash_v_bak;
    size_t    dflash_ring_bytes;
    float    *logits;
    size_t    logits_bytes;
    float     topk_val[QWEN4_TOPK_K];
    uint32_t  topk_idx[QWEN4_TOPK_K];
    float     topk_rsum;
} Q4HarnessCkpt;

typedef struct {
    float *slots[QWEN4_GDN_ANAT_RING]; /* [128 * 128] FP32 sampled mid-layer head-0 GDN S */
    int    head;
    int    count;
} Q4GdnAnatomyRing;

static inline size_t q4_kv_head_u16(int kv_mode) {
    return (kv_mode == 1) ? 136u : ((kv_mode == 2) ? 72u : 256u);
}

static inline float q4_fp16_to_f32_host(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t fb;
    if (exp == 0) {
        if (mant == 0) {
            fb = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            fb = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        fb = sign | 0x7f800000u | (mant << 13);
    } else {
        fb = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &fb, sizeof(out));
    return out;
}

enum {
    K_MV_Q4K = 0,
    K_MV_Q6K,
    K_MV_BF16,
    K_MV_ANY,
    K_P16_Q4K,
    K_P16_Q6K,
    K_P16_BF16,
    K_P16_F32,
    K_P4_BF16,
    K_P4_Q4K,
    K_P4_Q6K,
    K_MM_BF16,
    K_MMA_Q46,
    K_MMA_ANY,
    K_EMBED_HC,
    K_HC_NORM,
    K_HC_LO,
    K_HC_MIX,
    K_HC_UP_MIX,
    K_HC_COMB,
    K_PLE_GATE,
    K_PLE_CONV,
    K_GDN_CONV,
    K_GDN_L2,
    K_GDN_REC,
    K_GDN_NORM,
    K_ATTN_PREP,
    K_QSA_RING,
    K_QSA_POOL,
    K_QSA_QPREP,
    K_QSA_SCORE,
    K_QSA_TOPK,
    K_QSA_GQA,
    K_QSA_RED,
    K_SWIGLU,
    K_MOE_ROUTE,
    K_MOE_RPLAN,
    K_MOE_GROUP,
    K_MOE_GATH,
    K_MOE_GU_16R,
    K_MOE_DN_16R,
    K_MOE_GU_DEC,
    K_MOE_DN_DEC,
    K_MOE_MMA,
    K_MOE_COMB,
    K_MOE_HC_COMB,
    K_MTP_PREP,
    K_MTP_COMMIT,
    K_COPY_F32,
    K_ARGMAX_S1,
    K_ARGMAX_S2,
    K_QUANT_BF16_Q8S,
    K_QUANT_Q6K_ROWS_Q8S,
    K_F32_TO_BF16,
    K_P2_Q8S,
    K_MM_Q8S,
    K_HC_UP_MIX_Q8S,
    K_HC_UP_MIX_BF16_V2,
    K_HC_COMB_NORM,
    K_GDN_CONV_L2,
    K_P4_Q4K_U32,
    K_P16_Q4K_U32,
    K_P4_Q6K_V2,
    K_P16_Q6K_V2,
    K_P4_BF16_V2,
    K_P16_BF16_V2,
    K_SHEXP_GU_Q4K,
    K_MOE_ROUTE_1,
    K_MOE_ROUTE_NB,
    K_MOE_GU_Q4K_1,
    K_MOE_GU_Q4K_NB,
    K_MOE_DN_Q4K_NB,
    K_MOE_DN_Q6K_NB,
    K_ARGMAX_CONF_S1,
    K_ARGMAX_CONF_S2,
    K_APPLY_PEN,
    K_TOPK64_S1,
    K_TOPK64_S2,
    K_MOE_HC_COMB_NORM,
    K_HC_DOWN_SILU_Q8S,
    K_HC_UP_MIX_Q8S_V2,
    K_GDN_FOLD_RANK1,
    K_GDN_STEP_FUSED,
    K_REPACK_Q6S4,
    K_P4_Q6S4,
    K_P16_Q6S4,
    K_MOE_DN_Q6S4_NB,
    K_ROUTER_TOP8_1,
    K_ROUTER_TOP8_NB,
    K_QSA_PREP_FUSED,
    K_MM_Q4K_16,
    K_MM_Q4K_64,
    K_MM_Q6K_16,
    K_MM_Q6K_64,
    K_MM_BF16_X16_16,
    K_MTP_CHAIN_STEP,
    K_MOE_HIST,
    K_MOE_SCAN,
    K_MOE_PLACE_BF16,
    K_MOE_SWIGLU_BF16,
    K_MOE_MM_Q4K_16,
    K_MOE_MM_Q6K_16,
    K_MOE_HC_COMB_GRP_NORM,
    K_MOE_HC_COMB_GRP,
    K_QSA_KV_PREP,
    K_QSA_DENSE_GQA_Q4,
    K_MM_Q4K_128,
    K_MM_Q6K_128,
    K_MOE_MM_Q4K_32,
    K_MOE_MM_Q6K_32,
    K_MOE_MM_Q4K_64,
    K_MOE_MM_Q6K_64,
    K_QSA_DENSE_MMA,
    K_QSA_SPARSE_MMA,
    K_GDN_CONV_BA_PAR,
    K_GDN_REC_FAST,
    K_REPACK_Q4S4,
    K_QUANT_Q8_1,
    K_HC_UP_MIX_Q8S_Q8,
    K_P4_Q4S4_Q8,
    K_P16_Q4S4_Q8,
    K_SHEXP_GU_Q4S4_Q8,
    K_MOE_GU_Q4S4_Q8_1,
    K_MOE_GU_Q4S4_Q8_NB,
    K_MOE_DN_Q4S4_Q8,
    K_MM_Q4S4_16,
    K_MM_Q4S4_64,
    K_MM_Q4S4_128,
    K_MM_Q6S4_16,
    K_MM_Q6S4_64,
    K_MM_Q6S4_128,
    K_MOE_MM_Q4S4_16,
    K_MOE_MM_Q4S4_32,
    K_MOE_MM_Q4S4_64,
    K_MOE_MM_Q6S4_16,
    K_MOE_MM_Q6S4_32,
    K_MOE_MM_Q6S4_64,
    K_REPACK_Q8S_DN,
    K_REPACK_Q8S_UP,
    K_HC_DOWN_SILU_Q8S4,
    K_HC_DOWN_SILU_Q8S4_1,
    K_HC_UP_MIX_Q8S4_Q8,
    K_HC_UP_MIX_Q8S4_Q8_1,
    K_HC_NORM_Q8,
    K_MOE_HC_COMB_Q8,
    K_P32_Q4S4_Q8_HC,
    K_P32_Q4S4_Q8_HC_1,
    K_P32_Q6S4_HC,
    K_MOE_DN_COMB_Q4S4_Q8_1,
    K_MOE_DN_COMB_Q6S4_1,
    K_HC_UP_MIX_Q8S4_1,
    K_MOE_GU_Q4S4_F32_1,
    K_P4_Q8S4_Q8,
    K_QSA_PREP_BF16,
    K_REPACK_Q6K_Q4S4,
    K_P16_Q6S4_Q8,
    K_MOE_DN_Q6S4_Q8,
    K_MOE_LORA_A,
    K_MOE_LORA_B,
    K_MM_Q8S_16,
    K_QUANT_ANY_ROWS_Q8S,
    K_DF_CAPTURE_TAP,
    K_DF_RMSNORM_BF16,
    K_DF_CTX_KV_WRITE,
    K_DF_EMBED_BLOCK,
    K_DF_CONV_PREPARE,
    K_DF_CONV_FINISH_NORM,
    K_DF_SWIGLU_BF16,
    K_DF_QK_NORM_ROPE,
    K_DF_SWA_SPLIT,
    K_DF_SWA_MERGE,
    K_DF_TOPK16_S1,
    K_DF_TOPK16_S2,
    K_DF_SELECT_CANDS,
    K_P16_Q8S4_Q8,
    K_P32_Q8S4_Q8_HC,
    K_DF_MOE_DEDUP_512,
    K_GDN_WY_PREP64_MMA,
    K_GDN_WY_SCAN64_MMA,
    K_MM_Q8S_128,
    K_QSA_SPARSE8_MMA,
    K_GDN_WY_PREP64_F16_MMA,
    K_GDN_WY_SCAN64_F16_MMA,
    K_REPACK_Q8_0_Q4S4,
    K_MM_Q4S4_256,
    K_MM_Q6S4_256,
    K_MM_Q8S_256,
    K_MOE_MM_Q4S4_128,
    K_MOE_MM_Q6S4_128,
    K_MOE_SCAN_4096,
    K_QSA_SCORE_MMA,
    K_QSA_BUILD_MASK,
    K_QSA_SPARSE8_MASK_MMA,
    K_SCALE_F32_F16_U32,
    K_QSA_DENSE_F16_MMA,
    K_M5_REPACK_Q4K_I4B,
    K_M5_REPACK_Q8_I4B_SYM,
    K_M5_REPACK_BF16_I4B_SYM,
    K_M5_REPACK_Q6K_I4B,
    K_M5_REPACK_Q8_Q8S,
    K_M5_REPACK_Q6K_Q8S,
    K_M5_QUANT_F32_Q8_1,
    K_M5_QUANT_BF16_Q8_1,
    K_M5_MM_I4B_8,
    K_M5_MM_I4B_64,
    K_M5_MM_I4B_128,
    K_M5_MM_Q8S_8,
    K_M5_MM_Q8S_64,
    K_M5_MM_Q8S_128,
    K_M5_MOE_PLACE_Q8_1,
    K_M5_MOE_GATHER_Q8_1_NB,
    K_M5_MOE_SWIGLU_Q8_1,
    K_M5_MOE_MM_I4B_GU_128,
    K_M5_MOE_MM_I4B_GU_64,
    K_M5_MOE_MM_I4B_GU_16,
    K_M5_MOE_MM_I4B_DN_128,
    K_M5_MOE_MM_I4B_DN_64,
    K_M5_MOE_MM_I4B_DN_16,
    K_M5_MOE_MM_Q8S_DN_128,
    K_M5_MOE_MM_Q8S_DN_64,
    K_M5_MOE_MM_Q8S_DN_16,
    K_M5_MOE_GU_I4B_NB,
    K_M5_MOE_DN_I4B_NB,
    K_M5_MOE_DN_Q8S_NB,
    K_M5_HC_COMB_NORM_Q8_1,
    K_M5_HC_COMB_NORM_T8_128,
    K_M5_HC_MIX_RED_Q8_1,
    K_M5_HC_LO_PREP_Q8_1,
    K_M5_MOE_HC_COMB_GRP_Q8_1,
    K_M5_MOE_HC_COMB_T8_128,
    K_M5_QSA_PREP_KV_F16,
    K_M5_QSA_PREP_Q_F16,
    K_M5_QSA_DENSE,
    K_M5_QSA_SPARSE8_MASK,
    K_M5_GDN_WY_PREP64,
    K_M5_GDN_WY_SCAN64,
    K_M5_HC_FIRST_1,
    K_M5_GDN_QKV_BA_1,
    K_M5_GDN_QKV_BA_Q8_1,
    K_M5_QSA_PROJ_1,
    K_M5_POST_PRE_MOE_1,
    K_M5_POST_MOE_HC_1,
    K_M5_GEMV_I4B_1,
    K_M5_GEMV_Q8S_1,
    K_M5_GEMM8_I4B_1R4W,
    K_M5_GEMM8_Q8S_1R4W,
    K_M5_MOE_GU_I4B_HYBRID_NB,
    K_M5_HC_UP_MIX_8,
    K_M5_HC_UP_MIX_64,
    K_LORA_A_BF16,
    K_LORA_B_BF16,
    K_HC_COMB_NORM_GATE,
    K_M5_HC_COMB_NORM_GATE_T8_128,
    K_MMA_FEWROW,
    K_FA_MS_BLK_MAP,
    K_FA_MS_MMA,
    K_FA_DENSE_ROW_LIST,
    K_FA_VEC_ROW_LIST_GQA,
    K_GUMBEL_S1,
    K_HADAMARD32_QUANT_Q8_1,
    K_HADAMARD32_BF16_Q8S,
    K_HADAMARD32_Q8S_Q8S,
    K_M5_QSA_SPARSE_GATHER,
    K_Q4C1_MOE_ROUTER,
    K_Q4C1_MOE_UP_GATE,
    K_Q4C1_MOE_DOWN_SLOT,
    K_COUNT
};

static const char *const g_kernel_names[K_COUNT] = {
    "q4k_matvec_q4k_nb",
    "q4k_matvec_q6k_nb",
    "q4k_matvec_bf16_nb",
    "q4k_matvec_any_nb",
    "q4k_proj16_q4k",
    "q4k_proj16_q6k",
    "q4k_proj16_bf16",
    "q4k_proj16_f32",
    "q4k_proj4_bf16",
    "q4k_proj4_q4k",
    "q4k_proj4_q6k",
    "q4k_mm_bf16_64x128",
    "q4k_mma_q4k_q6k",
    "q4k_mma_any",
    "q4k_embed_hc_init",
    "q4k_hc_norm_streams",
    "q4k_hc_lo_prep",
    "q4k_hc_mix_reduce",
    "q4k_hc_up_mix_fused",
    "q4k_hc_combine",
    "q4k_ple_gate_norm",
    "q4k_ple_conv_add",
    "q4k_gdn_conv_silu",
    "q4k_gdn_qk_l2norm",
    "q4k_gdn_recurrence",
    "q4k_gdn_norm_gate",
    "q4k_attn_qk_prep_store",
    "q4k_qsa_ring_write",
    "q4k_qsa_pool_blocks",
    "q4k_qsa_query_prep",
    "q4k_qsa_score_blocks",
    "q4k_qsa_topk_select",
    "q4k_qsa_sparse_gqa",
    "q4k_qsa_gqa_reduce",
    "q4k_swiglu_batch",
    "q4k_moe_router",
    "q4k_moe_route_plan",
    "q4k_moe_group_batch",
    "q4k_moe_gather_x",
    "q4k_moe_gu_16r",
    "q4k_moe_down_16r",
    "q4k_moe_gu_decode",
    "q4k_moe_down_decode",
    "q4k_moe_mma_proj",
    "q4k_moe_combine_batch",
    "q4k_moe_hc_combine",
    "q4k_mtp_eh_prep",
    "q4k_mtp_commit_state",
    "q4k_copy_f32",
    "q4k_argmax_s1",
    "q4k_argmax_s2",
    "q4k_quantize_bf16_to_q8s",
    "q4k_quantize_q6k_rows_to_q8s",
    "q4k_f32_to_bf16_vec",
    "q4k_proj2_q8s",
    "q4k_mm_q8s_64x64",
    "q4k_hc_up_mix_q8s",
    "q4k_hc_up_mix_bf16_v2",
    "q4k_hc_combine_norm",
    "q4k_gdn_conv_l2",
    "q4k_proj4_q4k_u32",
    "q4k_proj16_q4k_u32",
    "q4k_proj4_q6k_v2",
    "q4k_proj16_q6k_v2",
    "q4k_proj4_bf16_v2",
    "q4k_proj16_bf16_v2",
    "q4k_shexp_gu_q4k",
    "q4k_moe_route_1",
    "q4k_moe_route_nb",
    "q4k_moe_gu_q4k_1",
    "q4k_moe_gu_q4k_nb",
    "q4k_moe_dn_q4k_nb",
    "q4k_moe_dn_q6k_nb",
    "q4k_argmax_conf_s1",
    "q4k_argmax_conf_s2",
    "q4k_apply_penalties",
    "q4k_topk64_s1",
    "q4k_topk64_s2",
    "q4k_moe_hc_combine_norm",
    "q4k_hc_down_silu_q8s",
    "q4k_hc_up_mix_q8s_v2",
    "q4k_gdn_fold_rank1",
    "q4k_gdn_step_fused",
    "q4k_repack_q6k_q6s4",
    "q4k_proj4_q6s4",
    "q4k_proj16_q6s4",
    "q4k_moe_dn_q6s4_nb",
    "q4k_router_top8_bf16_1",
    "q4k_router_top8_bf16_nb",
    "q4k_qsa_prep_fused",
    "q4k_mm_q4k_bf16_16",
    "q4k_mm_q4k_bf16_64",
    "q4k_mm_q6k_bf16_16",
    "q4k_mm_q6k_bf16_64",
    "q4k_mm_bf16_x16_16",
    "q4k_mtp_chain_step",
    "q4k_moe_hist",
    "q4k_moe_scan",
    "q4k_moe_place_bf16",
    "q4k_moe_swiglu_bf16",
    "q4k_moe_mm_q4k_16",
    "q4k_moe_mm_q6k_16",
    "q4k_moe_hc_combine_grp_norm",
    "q4k_moe_hc_combine_grp",
    "q4k_qsa_kv_prep",
    "q4k_qsa_dense_gqa_q4",
    "q4k_mm_q4k_bf16_128",
    "q4k_mm_q6k_bf16_128",
    "q4k_moe_mm_q4k_32",
    "q4k_moe_mm_q6k_32",
    "q4k_moe_mm_q4k_64",
    "q4k_moe_mm_q6k_64",
    "q4k_qsa_dense_mma",
    "q4k_qsa_sparse_mma",
    "q4k_gdn_conv_ba_par",
    "q4k_gdn_rec_fast",
    "q4k_repack_q4k_q4s4",
    "q4k_quantize_q8_1",
    "q4k_hc_up_mix_q8s_q8",
    "q4k_proj4_q4s4_q8",
    "q4k_proj16_q4s4_q8",
    "q4k_shexp_gu_q4s4_q8",
    "q4k_moe_gu_q4s4_q8_1",
    "q4k_moe_gu_q4s4_q8_nb",
    "q4k_moe_dn_q4s4_q8",
    "q4k_mm_q4s4_bf16_16",
    "q4k_mm_q4s4_bf16_64",
    "q4k_mm_q4s4_bf16_128",
    "q4k_mm_q6s4_bf16_16",
    "q4k_mm_q6s4_bf16_64",
    "q4k_mm_q6s4_bf16_128",
    "q4k_moe_mm_q4s4_16",
    "q4k_moe_mm_q4s4_32",
    "q4k_moe_mm_q4s4_64",
    "q4k_moe_mm_q6s4_16",
    "q4k_moe_mm_q6s4_32",
    "q4k_moe_mm_q6s4_64",
    "q4k_repack_q8s_dn_q8s4",
    "q4k_repack_q8s_up_q8s4",
    "q4k_hc_down_silu_q8s4",
    "q4k_hc_down_silu_q8s4_1",
    "q4k_hc_up_mix_q8s4_q8",
    "q4k_hc_up_mix_q8s4_q8_1",
    "q4k_hc_norm_q8",
    "q4k_moe_hc_combine_q8",
    "q4k_proj32_q4s4_q8_hc",
    "q4k_proj32_q4s4_q8_hc_1",
    "q4k_proj32_q6s4_hc",
    "q4k_moe_dn_combine_q4s4_q8_1",
    "q4k_moe_dn_combine_q6s4_1",
    "q4k_hc_up_mix_q8s4_1",
    "q4k_moe_gu_q4s4_f32_1",
    "q4k_proj4_q8s4_q8",
    "q4k_qsa_prep_bf16",
    "q4k_repack_q6k_q4s4",
    "q4k_proj16_q6s4_q8",
    "q4k_moe_dn_q6s4_q8",
    "q4k_moe_lora_a",
    "q4k_moe_lora_b",
    "q4k_mm_q8s_16x64",
    "q4k_quantize_any_rows_to_q8s",
    "q4k_df_capture_tap",
    "q4k_df_rmsnorm_f32_bf16",
    "q4k_df_ctx_kv_write",
    "q4k_df_embed_block",
    "q4k_df_conv_prepare",
    "q4k_df_conv_finish_rmsnorm",
    "q4k_df_swiglu_bf16",
    "q4k_df_qk_norm_rope",
    "q4k_df_swa_split",
    "q4k_df_swa_merge",
    "q4k_df_topk16_s1",
    "q4k_df_topk16_s2",
    "q4k_df_select_candidates",
    "q4k_proj16_q8s4_q8",
    "q4k_proj32_q8s4_q8_hc",
    "q4k_dflash_moe_dedup_512",
    "q4k_gdn_wy_prep64_mma",
    "q4k_gdn_wy_scan64_mma",
    "q4k_mm_q8s_128x64",
    "q4k_qsa_sparse8_mma",
    "q4k_gdn_wy_prep64_f16_mma",
    "q4k_gdn_wy_scan64_f16_mma",
    "q4k_repack_q8_0_q4s4",
    "q4k_mm_q4s4_bf16_256",
    "q4k_mm_q6s4_bf16_256",
    "q4k_mm_q8s_256x64",
    "q4k_moe_mm_q4s4_128",
    "q4k_moe_mm_q6s4_128",
    "q4k_moe_scan_4096",
    "q4k_qsa_score_blocks_mma",
    "q4k_qsa_build_mask",
    "q4k_qsa_sparse8_mask_mma",
    "q4k_scale_f32_to_f16_u32",
    "q4k_qsa_dense_f16_mma",
    "q4k_repack_q4k_i4b",
    "q4k_repack_q8_0_i4b_sym",
    "q4k_repack_bf16_i4b_sym",
    "q4k_repack_q6k_i4b",
    "q4k_repack_q8_0_q8s",
    "q4k_repack_q6k_q8s",
    "q4k_quantize_f32_q8_1",
    "q4k_quantize_bf16_q8_1",
    "q4k_mm_i4b_8x64",
    "q4k_mm_i4b_64x64",
    "q4k_mm_i4b_128x64",
    "q4k_mm_q8s_m5_8x64",
    "q4k_mm_q8s_m5_64x64",
    "q4k_mm_q8s_m5_128x64",
    "q4k_moe_place_q8_1",
    "q4k_moe_gather_q8_1_nb",
    "q4k_moe_swiglu_q8_1",
    "q4k_moe_mm_i4b_gu_128",
    "q4k_moe_mm_i4b_gu_64",
    "q4k_moe_mm_i4b_gu_16",
    "q4k_moe_mm_i4b_dn_128",
    "q4k_moe_mm_i4b_dn_64",
    "q4k_moe_mm_i4b_dn_16",
    "q4k_moe_mm_q8s_dn_128",
    "q4k_moe_mm_q8s_dn_64",
    "q4k_moe_mm_q8s_dn_16",
    "q4k_moe_gu_i4b_nb",
    "q4k_moe_dn_i4b_nb",
    "q4k_moe_dn_q8s_nb",
    "q4k_hc_combine_norm_q8_1",
    "q4k_hc_combine_norm_t8_128",
    "q4k_hc_mix_reduce_q8_1",
    "q4k_hc_lo_prep_q8_1",
    "q4k_moe_hc_comb_grp_q8_1",
    "q4k_moe_hc_comb_t8_128",
    "q4k_qsa_prep_kv_m5_f16",
    "q4k_qsa_prep_q_m5_f16",
    "q4k_qsa_dense_m5",
    "q4k_qsa_sparse8_mask_m5",
    "q4k_gdn_wy_prep64_m5",
    "q4k_gdn_wy_scan64_m5",
    "q4k_m5_hc_first_1",
    "q4k_m5_gdn_qkv_ba_1",
    "q4k_m5_gdn_qkv_ba_q8_1",
    "q4k_m5_qsa_proj_1",
    "q4k_m5_post_pre_moe_1",
    "q4k_m5_post_moe_hc_1",
    "q4k_m5_gemv_i4b_1",
    "q4k_m5_gemv_q8s_1",
    "q4k_m5_gemm8_i4b_1r4w",
    "q4k_m5_gemm8_q8s_1r4w",
    "q4k_m5_moe_gu_i4b_hybrid_nb",
    "q4k_hc_up_mix_m5_8",
    "q4k_hc_up_mix_m5_64",
    "q4k_lora_a_bf16",
    "q4k_lora_b_bf16",
    "q4k_hc_combine_norm_gate",
    "q4k_hc_combine_norm_gate_t8_128",
    "q4k_mma_fewrow",
    "q4k_fa_multislot_blk_map",
    "q4k_fa_multislot_mma",
    "q4k_fa_build_dense_row_list",
    "q4k_fa_vec_row_list_gqa",
    "q4k_gumbel_s1",
    "q4k_hadamard32_quant_f32_q8_1",
    "q4k_hadamard32_bf16_to_q8s",
    "q4k_hadamard32_q8s_to_q8s",
    "q4k_qsa_sparse_gather_m5",
    "q4k_q4c1_moe_router",
    "q4k_q4c1_moe_up_gate",
    "q4k_q4c1_moe_down_slot"
};

typedef struct {
    uint32_t byte_off;
    uint32_t kind;
} Q4IcbPatch;

typedef struct {
    int32_t shard_idx;
    size_t  page_lo;
    size_t  page_hi;
    PmBuffer buf;
} Q4WrappedRegion;

struct Qwen4Session {
    Qwen4GGUF          gguf;
    Qwen4Tokenizer     tok;
    Qwen4VisionEncoder vision;
    Qwen4EngineBudget  budget;
    PmDeviceInfo       dev_info;
    PmModule           module;
    PmKernel           kernels[K_COUNT];

    int               max_ctx;
    int               max_blocks;
    int               layer_start;
    int               layer_end;
    int               prefill_chunk;
    int               draft_k;
    int               disable_qsa;
    int               mtp_ready;
    int               vision_ready;
    int               m4_slot;

    int               pos;
    int               mrope_pos;
    int               mtp_pos;
    int               mtp_mrope_pos;
    int               logits_valid_at;

    /* Live token sequence materialized in GPU KV/k_pool caches */
    int32_t          *live_tokens;
    int               live_len;
    int               live_cap;

    /* Zero-copy wrapped GGUF regions (excludes 14 GB PLE table + evicted turbo-replaced ranges!) */
    Q4WrappedRegion   wraps[QWEN4_MAX_WRAPS];
    int               n_wraps;
    Q4WrappedRegion   tmp_wraps[QWEN4_MAX_TMP_WRAPS];
    int               n_tmp_wraps;
    int               kv_mode;       /* 0=BF16, 1=kv_q8 (default), 2=WHT q4_0 */
    int               kpool_fp16;    /* 1=FP16 k_pool (default with kv_q8/q4), 0=FP32 */
    int               kv_cap_ctx;    /* Allocated KV token capacity (grows in 32K pages up to max_ctx) */
    int               kv_cap_blocks; /* Allocated k_pool / score block capacity */
    float            *debug_kpool_f32;
    size_t            debug_kpool_cap;

    /* Readonly GPU tables, pre-dequantized F32 1D weights, & Turbo packed arenas */
    PmBuffer          grids_buf;
    PmBuffer          f32_weights_buf;
    size_t            f32_weights_bytes;
    PmBuffer          dummy_buf;
    PmBuffer          router_bf16_buf;    /* Lossless [n_layer_all, 257, 2048] BF16 router */
    PmBuffer          qsa_qk_buf;         /* Lossless merged [attn_q ; attn_k] Q4_K */
    PmBuffer          qsa_ikq_buf;        /* Lossless merged [indexer_k ; indexer_q] BF16 */
    PmBuffer          q6s4_dense_buf;     /* 4-row aligned Q6S4 repack for w_output + dense Q6_K */
    PmBuffer          q6s4_moe_buf;       /* legacy single-slab slot (unused when sharded) */
    PmBuffer          q6s4_arenas[16];    /* <=2 GiB sharded Q6S4 slabs for MoE down_exps Q6_K */
    int               n_q6s4_arenas;
    PmBuffer          q4s4_arenas[32];    /* <=2 GiB sharded Q4S4 slabs for dense + shexp + MoE Q4_K */
    int               n_q4s4_arenas;
    PmBuffer          q8s_qs_arenas[8];   /* Lossless Q8S qs slabs for --protect-edited Q8_0 dense weights */
    PmBuffer          q8s_ds_arenas[8];   /* Lossless Q8S ds slabs for --protect-edited Q8_0 dense weights */
    PmBuffer          q8s4_arenas[8];     /* Planar Q8S4 slabs for --protect-edited Q8_0 dense weights */
    int               n_q8_arenas;
    PmBuffer          dvocab_q8s4_buf;    /* Planar Q8S4 40,960-row SLC-resident draft LM head */
    int               m5_mode;            /* 1 on Apple GPU family >= 10 (M5 Neural Accelerators) */
    int               m5_tensorops_ok;    /* 1 when AC-01 on-device startup self-test passed bit-exact */
    int               m5_selftest_failed; /* 1 when M5+ startup self-test failed -> force simdgroup fallback */
    int               m5_decode_tgs;      /* Co-resident TGs for q4k_m5_post_and_gdn_chain_1 */
    int               m5_chain_ready;     /* 1 when 40-layer superblock chain metadata is valid */
    int               n_m5_grps;
    Q4M5Arena         m5_grps[QWEN4_M5_MAX_GRPS];
    int               m5_grp_post[QWEN4_MAX_LAYERS];
    int               m5_grp_hc_attn[QWEN4_MAX_LAYERS];
    int               m5_grp_output_hc;
    PmBuffer          m5_ro_dummy_buf;    /* 64B read-only dummy slab for 0-len M5 views */
    PmBuffer          m5_meta_buf;        /* [QWEN4_MAX_LAYERS * 32] u32 superblock metadata */
    PmBuffer          m5_act_buf;         /* 40 KB T=1 Q8_1 activation slab (qs + ds + sum) */
    PmBuffer          m5_scr_f32_buf;     /* 256 KB T=1 f32 scratch slab */
    PmBuffer          m5_scr_u32_buf;     /* 256 B am_grid_barrier + route_ids scratch */
    int               cur_x_m5_q8_ntok;
    int               hc_xn_m5_q8_ntok;
    int64_t           hc_xn_m5_norm_off;
    PmBuffer          m5_reg2_src_buf;
    int               m5_reg2_ntok;
    int               m5_reg2_cols;
    int64_t           hc_xn_m5_res_off;
    PmBuffer          moe_dedup_buf;      /* [280] u32 scratch for 512-bit simd_ballot MoE dedup */
    PmBuffer          tree_masks_buf;     /* [8] u32 QSA tree ancestor masks */
    PmBuffer          parent_slots_buf;   /* [16] u32 tree parent slot indices */
    PmBuffer          draft_state_buf;    /* [8] u32 GPU-chained blk.40 state */
    PmBuffer          draft_out_buf;      /* [32] u32 GPU-chained (id1, p1, id2, p2) */
    PmBuffer          draft_ind_tmpl_buf; /* [32] u32 indirect threadgroup count templates */
    PmBuffer          draft_ind_buf;      /* [32 * 3] u32 indirect dispatch args */
    int               qsa_has_tree_mask;
    int               trunk_has_tree;
    int32_t           trunk_parent_slots[QWEN4_MTP_RING_SLOTS];
    int               qsa_repool_b0;
    int               qsa_repool_nb;
    int               cur_x_bf16_ntok;
    int               cur_x_f16_scaled_cols;
    PmBuffer          x_bf16_src_buf;
    int               cur_x_q8_ntok;
    int               cur_x_q8_is_16;
    int               gdn_q8_ntok;
    int               attn_q8_ntok;
    int               shexp_q8_ntok;
    int               ple_q8_ntok;
    int               hc_u_q8_ntok;
    int               skip_next_hc_q8;
    int64_t           hc_u_norm_off;
    int64_t           hc_u_res_off;
    PmBuffer          hc_q8s4_buf;        /* Planar Q8S4 HC w_down / w_up tiles */
    PmBuffer          hc_u_buf;           /* [8 * 8192] f32 unscaled res_hc * w_norm */
    PmBuffer          hc_u_qs;            /* [8 * 256 * 8] u32 Q8_1 hc_u */
    PmBuffer          hc_u_dm;            /* [8 * 256] u32 Q8_1 hc_u */
    PmBuffer          hc_ss_part;         /* [8 * 4 * 64] f32 stream partial sum-of-squares */
    PmBuffer          hc_inv_rms;         /* [8 * 4] f32 stream inverse RMS */
    PmBuffer          cur_x_qs;           /* [8 * 64 * 8] u32 Q8_1 cur_x */
    PmBuffer          cur_x_dm;           /* [8 * 64] u32 Q8_1 cur_x (d_f16 | sum_s16<<16) */
    PmBuffer          gdn_q8_qs;          /* [8 * 128 * 8] u32 Q8_1 gdn_gated */
    PmBuffer          gdn_q8_dm;          /* [8 * 128] u32 Q8_1 gdn_gated */
    PmBuffer          attn_q8_qs;         /* [8 * 128 * 8] u32 Q8_1 attn_cur */
    PmBuffer          attn_q8_dm;         /* [8 * 128] u32 Q8_1 attn_cur */
    PmBuffer          shexp_q8_qs;        /* [8 * 16 * 8] u32 Q8_1 shexp_swiglu */
    PmBuffer          shexp_q8_dm;        /* [8 * 16] u32 Q8_1 shexp_swiglu */
    PmBuffer          moe_q8_qs;          /* [64 * 16 * 8] u32 Q8_1 moe_swiglu_grp */
    PmBuffer          moe_q8_dm;          /* [64 * 16] u32 Q8_1 moe_swiglu_grp */
    PmBuffer          ple_q8_qs;          /* [8 * 64 * 8] u32 Q8_1 ple_emb_buf */
    PmBuffer          ple_q8_dm;          /* [8 * 64] u32 Q8_1 ple_emb_buf */
    PmBuffer          tmp_q8_qs;          /* [8 * 512 * 8] u32 Q8_1 fallback activation scratch */
    PmBuffer          tmp_q8_dm;          /* [8 * 512] u32 Q8_1 fallback activation scratch */
    int               use_m4_verify_mm;
    int               use_m4_moe_mm_min;
    int               trunk_q4s4_cnt;
    int               trunk_q8s4_cnt;
    int64_t           trunk_active_bytes;
    int               in_multi_slot_batch;
    int               ind_gate_active;
    int               ind_gate_cnt;
    uint32_t          ind_gate_tmpl[32];
    const Qwen4WorkspaceDrafter *ws_drafter;
    PmBuffer          hc_q8s_qs_buf;      /* Pre-quantized Q8S HC weights (int8 packed u32) */
    PmBuffer          hc_q8s_ds_buf;      /* Pre-quantized Q8S HC scales (FP16) */
    PmBuffer          mtp_dvocab_qs_buf;  /* 40,960-row Q8S draft LM head qs */
    PmBuffer          mtp_dvocab_ds_buf;  /* 40,960-row Q8S draft LM head ds */
    PmBuffer          dvocab_ids_buf;     /* [40,960] u32 sorted global token IDs */
    int32_t          *dvocab_rev;         /* [n_vocab] -> 0..40959 or -1 */
    Q4GpuWeight       w_mtp_dvocab;
    int               mtp_dvocab_ready;
    int               suffix_enabled;
    int               suffix_cooldown;
    float             spec_min_p;

    /* Root & per-layer GPU descriptors */
    Q4GpuWeight       w_tok_embd;
    Q4GpuWeight       w_output;
    Q4F32Vec          w_output_hc_norm;
    Q4GpuWeight       w_output_hc_down;
    Q4GpuWeight       w_output_hc_up;
    Q4LayerGpu        layers[QWEN4_MAX_LAYERS];

    /* Stateful QSA caches (10 trunk + optional 1 MTP) */
    int               n_qsa_trunk;
    int               n_qsa_all;
    Q4QsaSlot         qsa[QWEN4_MAX_LAYERS];

    /* Stateful GDN recurrent & conv buffers (30 trunk layers; default FP32 `gdn_ssm_buf` = 60 MiB, `QWEN4_GDN_BF16=1` = 30 MiB) */
    int               n_gdn;
    int               gdn_bf16;
    PmBuffer          gdn_ssm_buf;    /* [n_gdn, 32*128*128] f32 (default) or bf16 (`QWEN4_GDN_BF16=1`) */
    PmBuffer          gdn_conv_buf;   /* [n_gdn, 8192*3] f32 */
    PmBuffer          gdn_conv_alt;   /* [n_gdn, 8192*3] f32 ping-pong for fused `q4k_gdn_step_fused` */
    PmBuffer          gdn_conv_orig;  /* Initial gdn_conv_buf handle to detect ping-pong parity */

    /* Stateful Layer-1 PLE conv buffer + host n-gram history */
    PmBuffer          ple_conv_buf;   /* [8192*9] f32 */
    int32_t           ple_prev[2];

    /* MTP verification state rings, rank-1 lazy fold journal & live handoff hidden state */
    PmBuffer          gdn_rank1_log[2]; /* 2x [n_gdn, 4, 32, 257] f32 (3.76 MiB each vs 300 MiB `gdn_ssm_ring`!) */
    int               gdn_rank1_parity;
    int               gdn_pend_fold_a;
    PmBuffer          gdn_conv_ring;  /* [n_gdn, 5, 8192*3] f32 */
    PmBuffer          ple_conv_ring;  /* [5, 8192*9] f32 */
    int32_t           ple_prev_ring[QWEN4_MTP_RING_SLOTS][2];
    PmBuffer          mtp_h_nextn;    /* [8192] f32 */
    PmBuffer          trunk_h_batch;  /* [QWEN4_PREFILL_CHUNK, 8192] f32 */
    PmBuffer          mtp_pend_h_buf; /* [QWEN4_MTP_PEND_CAP, 8192] f32 */
    int               mtp_pend_a;
    int               mtp_pend_pos;
    int               mtp_pend_mrope;
    int32_t           mtp_pend_toks[QWEN4_MTP_PEND_CAP];

    /* Activation & workspace buffers for up to QWEN4_PREFILL_CHUNK = 512 tokens */
    PmBuffer          toks_buf;       /* [512] u32 */
    PmBuffer          mrope_buf;      /* [512 * 3] u32 */
    PmBuffer          ov_mask_buf;    /* [512] u8 (padded to u16) */
    PmBuffer          ov_embd_buf;    /* [512 * 2048] f32 */
    PmBuffer          tok_embd_buf;   /* [512 * 2048] f32 */
    PmBuffer          res_hc_buf;     /* [512 * 8192] f32 */
    PmBuffer          hc_xn_buf;      /* [512 * 8192] f32 */
    PmBuffer          hc_lo_inj_buf;  /* [512 * 260] f32 */
    PmBuffer          hc_inj_sep_buf; /* [512 * 4] f32 */
    PmBuffer          hc_lo_buf;      /* [512 * 256] f32 */
    PmBuffer          hc_inj_a_buf;   /* [512 * 4] f32 ping-pong gate A (#1268) */
    PmBuffer          hc_inj_b_buf;   /* [512 * 4] f32 ping-pong gate B (#1268) */
    PmBuffer          hc_inj_buf;     /* active [512 * 4] f32 alias into hc_inj_a_buf / hc_inj_b_buf */
    PmBuffer          hc_gate_buf;    /* [512 * 8192] f32 */
    PmBuffer          cur_x_buf;      /* [512 * 2048] f32 */
    PmBuffer          block_out_buf;  /* [512 * 2048] f32 */

    /* PLE scratch */
    PmBuffer          ple_emb_buf;    /* [512 * 2048] f32 */
    PmBuffer          ple_k_raw_buf;  /* [512 * 8192] f32 */
    PmBuffer          ple_val_buf;    /* [512 * 2048] f32 */
    PmBuffer          ple_gated_buf;  /* [512 * 8192] f32 */
    PmBuffer          ple_norm_buf;   /* [512 * 8192] f32 */
    int32_t          *ple_prev_scr;   /* [512 * 2] host */
    int32_t          *ple_rows_scr;   /* [512 * 16] host */

    /* GDN scratch */
    PmBuffer          qkv_gate_buf;   /* [512 * 12288] f32 */
    PmBuffer          z_sep_buf;      /* [512 * 4096] f32 */
    PmBuffer          ba_buf;         /* [512 * 64] f32 */
    PmBuffer          alpha_sep_buf;  /* [512 * 32] f32 */
    PmBuffer          gdn_conv_out;   /* [512 * 8192] f32 */
    PmBuffer          gdn_qk_l2;      /* [512 * 4096] f32 */
    PmBuffer          gdn_raw_out;    /* [512 * 4096] f32 */
    PmBuffer          gdn_gated;      /* [512 * 4096] f32 */

    /* QSA scratch */
    PmBuffer          attn_k_buf;     /* [512 * 512] f32 */
    PmBuffer          attn_v_buf;     /* [512 * 512] f32 */
    PmBuffer          attn_q_rot;     /* [512 * 4096] f32 */
    PmBuffer          idx_k_raw;      /* [512 * 128] f32 */
    PmBuffer          idx_q_raw;      /* [512 * 512] f32 */
    PmBuffer          idx_q_rot;      /* [512 * 512] f32 */
    PmBuffer          qsa_scores_buf; /* [QWEN4_SCORE_BATCH * max_blocks] u32 */
    PmBuffer          qsa_sel_idx;    /* [512 * QWEN4_SEL_STRIDE] u32 */
    PmBuffer          qsa_sel_cnt;    /* [512] u32 */
    PmBuffer          qsa_split_ml;   /* [16 * 16 * QWEN4_GQA_SPLITS * 2] f32 */
    PmBuffer          qsa_split_acc;  /* [16 * 16 * QWEN4_GQA_SPLITS * 256] f32 */
    PmBuffer          attn_cur_buf;   /* [512 * 4096] f32 */

    /* MoE scratch */
    PmBuffer          router_logits;  /* [512 * 256] f32 */
    PmBuffer          route_ids;      /* [512 * 8] u32 */
    PmBuffer          route_wts;      /* [512 * 8] f32 */
    PmBuffer          shexp_scale;    /* [512] f32 */
    PmBuffer          exp_cnt;        /* [256] u32 */
    PmBuffer          exp_off;        /* [256] u32 */
    PmBuffer          gather_tok;     /* [512 * 8] u32 */
    PmBuffer          scatter_slot;   /* [512 * 8] u32 */
    PmBuffer          active_exp;     /* [256] u32 */
    PmBuffer          mma_tiles;      /* [512] u32 */
    PmBuffer          moe_hist_buf;   /* [16384] u32: tile_hist/base + lrank + tm_tiles + slot_pos */
    PmBuffer          indirect_buf;   /* [16] u32 */
    PmBuffer          moe_x_grp;      /* [512 * 8 * 2048] f32 */
    PmBuffer          moe_gate_grp;   /* [512 * 8 * 512] f32 */
    PmBuffer          moe_swiglu_grp; /* [512 * 8 * 512] f32 */
    PmBuffer          moe_slot_out;   /* [512 * 8 * 2048] f32 */
    PmBuffer          shexp_gate;     /* [512 * 512] f32 */
    PmBuffer          shexp_up;       /* [512 * 512] f32 */
    PmBuffer          shexp_swiglu;   /* [512 * 512] f32 */
    PmBuffer          shexp_out;      /* [512 * 2048] f32 */

    /* MTP & LM head scratch */
    PmBuffer          x_bf16_scr;     /* [512 * 8192] u16 for Q8S matmul2d prefill */
    PmBuffer          x_f16_sf_scr;   /* [prefill_chunk] uint2 ({xs, xf}) for AC-01 tf32->f16 matmul2d */
    PmBuffer          mtp_eh_cat;     /* [512 * 4 * 4096] f32 */
    PmBuffer          logits_buf;     /* [n_vocab] f32 */
    PmBuffer          verify_logits;  /* [QWEN4_MTP_RING_SLOTS * n_vocab] f32 */
    PmBuffer          argmax_pval;    /* [8 * QWEN4_ARGMAX_BLOCKS] f32 */
    PmBuffer          argmax_pidx;    /* [8 * QWEN4_ARGMAX_BLOCKS] u32 */
    PmBuffer          argmax_psum;    /* [8 * QWEN4_ARGMAX_BLOCKS] f32 */
    PmBuffer          argmax_out;     /* [8] u32 */
    PmBuffer          argmax_prob;    /* [8] f32 */
    PmBuffer          argmax_eos_fb;  /* [8] u32 */
    int               eos_fallback_latched;
    PmBuffer          pen_packed_buf; /* [QWEN4_MTP_RING_SLOTS * QWEN4_PEN_CAP] u32 */
    PmBuffer          pen_delta_buf;  /* [QWEN4_MTP_RING_SLOTS * QWEN4_PEN_CAP] f32 */
    PmBuffer          topk_pval;      /* [8 * QWEN4_TOPK_BLOCKS * 4] f32 */
    PmBuffer          topk_pidx;      /* [8 * QWEN4_TOPK_BLOCKS * 4] u32 */
    PmBuffer          topk_pmax;      /* [8 * QWEN4_TOPK_BLOCKS] f32 */
    PmBuffer          topk_psum;      /* [8 * QWEN4_TOPK_BLOCKS] f32 */
    PmBuffer          topk_val;       /* [8 * QWEN4_TOPK_K] f32 */
    PmBuffer          topk_idx;       /* [8 * QWEN4_TOPK_K] u32 */
    PmBuffer          topk_rsum;      /* [8] f32 */
    int               topk_valid_at;
    float             topk_inv_temp;
    uint64_t          full_vocab_d2h_count;
    uint64_t          verify_prefill_attn_fallbacks;
    int               spec_bypass_drafter;
    int               prefill_profile;
    int               in_decode_or_verify;
    int               prefill_skip_drafter_chunk;
    uint64_t          sample_step_seq;
    const float      *batch_logits_ptr;
    int               batch_logits_at;
    int32_t           batch_argmax_id;
    int               mtp_pen_cnt;
    float             mtp_inv_temp;
    int               mtp_k_req;
    int               verify_pen_cnt;
    float             verify_inv_temp;
    int               verify_k_req;

    /* Stochastic MTP scratch (allocated lazily if temp > 0 with MTP) */
    float            *mtp_p_draft;    /* [QWEN4_MTP_RING_SLOTS * n_vocab] */
    float            *mtp_p_target;   /* [QWEN4_MTP_RING_SLOTS * n_vocab] */
    int32_t           mtp_draft_nz_idx[QWEN4_MTP_RING_SLOTS][QWEN4_TOPK_K];
    int               mtp_draft_nz_cnt[QWEN4_MTP_RING_SLOTS];
    int32_t           mtp_targ_nz_idx[QWEN4_MTP_RING_SLOTS][QWEN4_TOPK_K];
    int               mtp_targ_nz_cnt[QWEN4_MTP_RING_SLOTS];

    /* Sampling scratch */
    float            *sample_probs;
    int32_t          *sample_idx;
    int32_t          *pen_uniq_scr;

    /* Optional runtime low-rank LoRA overlay (inference-only, zero base weight mutation) */
    PmBuffer          lora_w_buf;
    PmBuffer          lora_r_buf;
    void             *lora_binds;
    int               n_lora_binds;
    int               lora_in_dispatch;
    char              active_lora_id[128];
    char              active_lora_path[1024];
    float             active_lora_scale;

    /* Hybrid prefix snapshots */
    int               active_snaps;
    int               prefix_max_tokens;
    int64_t           prefix_g1_budget_mb;
    int64_t           prefix_g2_budget_mb;
    uint64_t          prefix_g1_hits;
    uint64_t          prefix_g2_hits;
    uint64_t          prefix_misses;
    uint64_t          prefix_evictions;
    uint64_t          prefix_ttl_sweeps;
    uint64_t          prefix_zdr_zeroings;
    double            prefix_last_g1_ms;
    double            prefix_last_g2_ms;
    Q4PrefixSnap      snaps[QWEN4_MAX_SNAPS];
    Q4HarnessCkpt     harness_ckpts[QWEN4_HARNESS_CKPTS];
    Q4GdnAnatomyRing  gdn_anatomy;
    uint64_t          snap_clock;
    uint64_t          cur_salt_id;
    uint64_t          live_salt_id;
    int64_t           cur_now_ms;
    int64_t           cache_ttl_ms;
    int               zdr_mode;
    int               cur_request_tier;
    int               local_kv_reserve_percent;
    int               l3_skip_dram_kv;
    int               is_slot_clone;
    int               hybrid_ckpt_level;
    int               next_save_hint_set;

    /* Q4C1 (`psionic#1310`): Ragged-width 16-channel-tiled sparse MoE cartridge runtime */
    int               cartridge_only;
    int               cartridge_active;
    Qwen4CartridgeInfo cartridge_info;
    PmBuffer          q4c1_slab_buf;
    size_t            q4c1_slab_cap;
    PmBuffer          q4c1_shexp_buf;
    PmBuffer          q4c1_offsets_buf;
    PmBuffer          q4c1_widths_buf;
    PmBuffer          q4c1_dropped_buf;
    PmBuffer          q4c1_drop_scr_buf;
    uint32_t          q4c1_quant_type;
    int64_t           q4c1_row_bytes;
    int64_t           q4c1_padded_channels;
    int64_t           q4c1_layer_slot_start[QWEN4_MAX_LAYERS];
    int64_t           q4c1_layer_padded_slots[QWEN4_MAX_LAYERS];
    int32_t           q4c1_layer_max_width[QWEN4_MAX_LAYERS];
    int               q4c1_drop_in_decode;
    int               q4c1_drop_prefill_cols;
    int               q4c1_drop_decode_cols;
    Qwen4MoeHarvestFn moe_harvest_cb;
    void             *moe_harvest_ctx;
    int               next_save_is_fork;
    int               next_save_is_endpoint;
    int               l3_pipelined_in_apply;
    PsionicLayerDoneCounter *load_fence;
    int               load_fence_stride;
    int               load_fence_armed;
    PsionicL3AsyncRestore *l3_async_job;
    pthread_t         g2_load_thr;
    int               g2_load_active;
    Q4G2AsyncCtx      g2_load_ctx;

    /* Optional chunk-by-chunk prefill progress callback */
    Qwen4PrefillProgressFn prefill_progress_cb;
    void                  *prefill_progress_ctx;

    /* Native 5-layer B=8 DFlash2 block-diffusion drafter + (8,4,2) PromptLookup */
    Qwen4DFlashCheckpoint dflash_ck;
    int                   dflash_ready;
    int                   dflash_pos;
    int                   dflash_min_pos;
    int                   dflash_pend_pos;
    int                   dflash_pend_n;
    float                 dflash_eps;
    int                   dflash_is_causal;
    int32_t               dflash_tap_slot[QWEN4_MAX_LAYERS];
    PmBuffer              dflash_q8s_qs_buf;
    PmBuffer              dflash_q8s_ds_buf;
    PmBuffer              dflash_bf16_buf;
    PmBuffer              dflash_pred_cb_buf;
    PmBuffer              dflash_succ_cb_buf;
    PmBuffer              dflash_inv_freq_buf;
    PmBuffer              dflash_k_ring_buf;
    PmBuffer              dflash_v_ring_buf;
    PmBuffer              dflash_supp_qs_buf;
    PmBuffer              dflash_supp_ds_buf;
    PmBuffer              dflash_supp_ids_buf;
    PmBuffer              dflash_ctrl_buf;
    PmBuffer              dflash_udraw_buf;
    PmBuffer              dflash_feat_buf;
    PmBuffer              dflash_ctx_buf;
    PmBuffer              dflash_x_buf;
    PmBuffer              dflash_n_buf;
    PmBuffer              dflash_y_buf;
    PmBuffer              dflash_cproj_buf;
    PmBuffer              dflash_f32_scr;
    PmBuffer              dflash_mlp_h_buf;
    PmBuffer              dflash_q_buf;
    PmBuffer              dflash_k_buf;
    PmBuffer              dflash_v_buf;
    PmBuffer              dflash_swa_ws_buf;
    PmBuffer              dflash_logits_buf;
    PmBuffer              dflash_supp_lg_buf;

    /* AC-07: few-row MMA + partial-tile mask + M3 Ultra row-list gather state & telemetry */
    PmBuffer              fa_row_list_buf;
    PmBuffer              fa_row_cnt_buf;
    int64_t               fa_row_list_cap;
    int64_t               fa_row_cnt_cap;
    int                   is_m3_ultra;
    uint64_t              ac07_mma_fewrow_launches;
    uint64_t              ac07_mul_mm_launches;
    uint64_t              ac07_row_list_launches;
    PmBuffer              dflash_s1_vals_buf;
    PmBuffer              dflash_s1_ids_buf;
    PmBuffer              dflash_tk_vals_buf;
    PmBuffer              dflash_tk_ids_buf;
    PmBuffer              dflash_gproj_buf;
    PmBuffer              dflash_drafts_buf;
    PmBuffer              dflash_vbatch_buf;
    PmBuffer              dflash_dist_ids_buf;
    PmBuffer              dflash_dist_probs_buf;
    coax_t_DfSupplement   dflash_supp;
    uint8_t              *dflash_in_dv;
    uint32_t             *dflash_supp_stamp;
    int32_t               dflash_supp_gpu_ids[QWEN4_DFLASH_MAX_SUPP];
    int                   lookup_ready;
    coax_t_Q4PromptLookupState lookup_state;
    uint64_t             *lookup_keys;
    uint32_t             *lookup_ends;
    coax_t_Q4SpecController spec_ctrl;

    /* #authority 3-tier (n=5->4->3) rolling-hash Prompt + Workspace AST N-gram index (0 B VRAM) */
    uint64_t             *ng_keys;
    uint32_t             *ng_refs;
    int                   ng_indexed_len;
    int                   ng_ws_indexed_len;
    const Qwen4WorkspaceDrafter *ng_ws_ptr;

    /* Single-ICB Whole-40-Layer T=1 Decode Megagraph Cache (4 slots: conv_parity x is_pool_step) */
    void                 *icb_queue;
    void                 *icb_psos[K_COUNT];
    void                 *icb_slots[4];
    PmBuffer              icb_arg_buf[4];
    PmBuffer              icb_err_buf;
    int                   icb_cmd_count[4];
    int                   icb_n_waves[4];
    uint16_t              icb_wave_off[4][768];
    uint16_t              icb_wave_len[4][768];
    int                   icb_n_ro[4];
    int                   icb_n_rw[4];
    void                 *icb_res_ro[4][256];
    void                 *icb_res_rw[4][256];
    int                   icb_cached_btiles[4];
    int                   icb_cached_kv_cap[4];
    int                   icb_cached_hbatch[4];
    int                   icb_cached_df[4];
    int                   icb_n_patches[4];
    Q4IcbPatch            icb_patches[4][128];
    uint64_t              icb_exec_count;

    char              last_err[512];
};

static double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void emit_startup_status(const char *phase, const char *detail_fmt, ...) {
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

static void set_err_str(char *dst, size_t cap, const char *fmt, ...) {
    if (!dst || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dst, cap, fmt, ap);
    va_end(ap);
}

static void sess_err(Qwen4Session *s, const char *fmt, ...) {
    if (!s) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s->last_err, sizeof(s->last_err), fmt, ap);
    va_end(ap);
}

static uint64_t query_host_ram_bytes(void) {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) return mem;
    return 64ULL * 1024ULL * 1024ULL * 1024ULL;
}

static char *read_text_file(const char *path, size_t *out_len, char *err, size_t err_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        set_err_str(err, err_bytes, "open kernel file %s: %s", path ? path : "(null)", strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        set_err_str(err, err_bytes, "empty or unreadable kernel file %s", path);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        set_err_str(err, err_bytes, "short read on %s", path);
        return NULL;
    }
    fclose(f);
    buf[sz] = '\0';
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

/* ---- PmArg constructors ---- */
#define Q4_MASK_FLOOR (-1.5e38f)
static inline int q4_logit_is_unmasked_f32(float v) {
    return isfinite(v) && v > Q4_MASK_FLOOR;
}
static inline uint32_t q4_session_eos_id(const Qwen4Session *s) {
    if (s && s->gguf.hp.eos_token_id >= 0 && s->gguf.hp.eos_token_id < s->gguf.hp.n_vocab) {
        return (uint32_t)s->gguf.hp.eos_token_id;
    }
    return (uint32_t)QWEN4_TOK_IM_END;
}
static inline PmArg arg_i(int64_t v)    { PmArg a = { PM_ARG_INT, v, 0.0, NULL, 0, 0 }; return a; }
static inline PmArg arg_u32(uint32_t v) { PmArg a = { PM_ARG_U32, (int64_t)v, 0.0, NULL, 0, 0 }; return a; }
static inline PmArg arg_f(float v)      { PmArg a = { PM_ARG_F32, 0, (double)v, NULL, 0, 0 }; return a; }
static inline PmArg arg_v8(PmBuffer b, int64_t byte_off, int64_t elems) {
    PmArg a = { PM_ARG_VIEW, 0, 0.0, b, byte_off, elems };
    return a;
}
static inline PmArg arg_v16(PmBuffer b, int64_t byte_off, int64_t elems) {
    PmArg a = { PM_ARG_VIEW, 0, 0.0, b, byte_off, elems };
    return a;
}
static inline PmArg arg_v32(PmBuffer b, int64_t byte_off, int64_t elems) {
    PmArg a = { PM_ARG_VIEW, 0, 0.0, b, byte_off, elems };
    return a;
}

/* ---- Hardware Probe ---- */

const char *qwen4_backend_name(const Qwen4Session *s) {
    (void)s;
    return "psionic-metal";
}

static const char *q4_metal_diag_str(coax_t_Qwen4HwDiag d) {
    switch (d) {
        case COAX_Qwen4HwDiag_driver_too_old:                    return "driver_too_old";
        case COAX_Qwen4HwDiag_wsl_windows_driver_required:       return "wsl_windows_driver_required";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_amd_apu:    return "unsupported_gpu_vendor_amd_apu";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_amd_discrete: return "unsupported_gpu_vendor_amd_discrete";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_intel_arc:  return "unsupported_gpu_vendor_intel_arc";
        case COAX_Qwen4HwDiag_sm_unsupported:                    return "sm_unsupported";
        case COAX_Qwen4HwDiag_missing_kernels:                   return "missing_kernels";
        default:                                                 return "none";
    }
}

int qwen4_probe_roofline(Qwen4RooflineProbe *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    snprintf(out->backend, sizeof(out->backend), "psionic-metal");
    PmRooflineProbe mp;
    PmStatus st = pm_probe_roofline(&mp);
    out->ok                  = mp.ok;
    out->copy_bytes          = mp.copy_bytes;
    out->usable_gpu_bytes    = mp.usable_gpu_bytes;
    out->bandwidth_gbs       = mp.bandwidth_gbs;
    out->peak_tflops_4k      = mp.peak_tflops_4k;
    out->sustained_tflops_8k = mp.sustained_tflops_8k;
    out->probe_ms            = mp.probe_ms;
    snprintf(out->device_name, sizeof(out->device_name), "%s", mp.device_name);
    snprintf(out->gemm_source, sizeof(out->gemm_source), "%s", mp.gemm_source);
    snprintf(out->error, sizeof(out->error), "%s", mp.error);
    return (st == PM_OK && out->ok) ? 0 : -1;
}

int qwen4_probe_hw(Qwen4HwProbe *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->schema_version = 2;
    snprintf(out->platform, sizeof(out->platform), "macos");
#if defined(__aarch64__) || defined(__arm64__)
    snprintf(out->arch, sizeof(out->arch), "arm64");
#elif defined(__x86_64__)
    snprintf(out->arch, sizeof(out->arch), "x86_64");
#else
    snprintf(out->arch, sizeof(out->arch), "unknown");
#endif
    char osv[64] = {0};
    size_t osv_len = sizeof(osv) - 1u;
    if (sysctlbyname("kern.osproductversion", osv, &osv_len, NULL, 0) == 0 && osv[0]) {
        snprintf(out->driver_version, sizeof(out->driver_version), "macOS %s (Metal)", osv);
    } else {
        snprintf(out->driver_version, sizeof(out->driver_version), "Metal");
    }
    out->cuda_driver_floor_ok = 1;
    snprintf(out->backend, sizeof(out->backend), "psionic-metal");

    PmDeviceInfo info;
    memset(&info, 0, sizeof(info));
    PmStatus st = pm_open(&info);
    if (st != PM_OK) {
        snprintf(out->backend, sizeof(out->backend), "none");
        snprintf(out->error, sizeof(out->error), "%s", pm_log());
        return -1;
    }
    (void)pm_memory(&info);
    uint64_t ram_b = query_host_ram_bytes();
    snprintf(out->device_name, sizeof(out->device_name), "%s", info.name);
    out->unified_memory = info.unified_memory;
    out->system_ram_mb = (int64_t)(ram_b / (1024ULL * 1024ULL));
    out->working_set_mb = (int64_t)(info.working_set_bytes / (1024ULL * 1024ULL));
    out->apple_family = info.apple_family;
    int64_t raw_tot_mb = out->working_set_mb > 0 ? out->working_set_mb : out->system_ram_mb;
    int64_t alloc_mb = (int64_t)(info.allocated_bytes / (1024ULL * 1024ULL));
    int64_t raw_free_mb = raw_tot_mb > alloc_mb ? (raw_tot_mb - alloc_mb) : 0;

    coax_t_Qwen4HwRawDevice raw_dev;
    memset(&raw_dev, 0, sizeof(raw_dev));
    raw_dev.vendor = 1; /* QWEN4_HW_VENDOR_APPLE */
    raw_dev.raw_vram_total_mb = raw_tot_mb;
    raw_dev.raw_vram_free_mb = raw_free_mb;
    raw_dev.working_set_mb = out->working_set_mb;
    raw_dev.apple_family = info.apple_family;
    raw_dev.unified_hint = (info.unified_memory != 0);
    raw_dev.interconnect = 4; /* QWEN4_HW_LINK_UMA */

    coax_rv_t_Qwen4HwRawDevice rview = { &raw_dev, 1 };
    coax_t_Qwen4HwTopologyEval topo = q4_hw_evaluate_topology(rview, out->system_ram_mb, 0, 0, 1, 0);

    out->ok = topo.ok ? 1 : 0;
    out->cuda_driver_floor_ok = topo.cuda_driver_floor_ok ? 1 : 0;
    out->gpu_vram_total_mb = raw_tot_mb;
    out->gpu_vram_free_mb = raw_free_mb;
    out->recommended_ctx = (int)topo.recommended_ctx;

    if (topo.device_count >= 1) {
        const coax_t_Qwen4HwDeviceEval *ev = &topo.devices.e[0];
        Qwen4HwDevice *dv = &out->devices[0];
        out->n_devices = 1;
        dv->index = 0;
        snprintf(dv->vendor, sizeof(dv->vendor), "apple");
        snprintf(dv->name, sizeof(dv->name), "%s", info.name);
        snprintf(dv->pci_device_id, sizeof(dv->pci_device_id), "0x0000");
        snprintf(dv->memory_type, sizeof(dv->memory_type), "%s", ev->memory_type == 1 ? "unified" : "discrete");
        dv->vram_total_mb = ev->vram_total_mb;
        dv->vram_free_mb = ev->vram_free_mb;
        dv->vram_used_by_others_mb = ev->vram_used_by_others_mb;
        dv->contention_warning = ev->contention_warning ? 1 : 0;
        dv->sm_major = (int)ev->sm_major;
        dv->sm_minor = (int)ev->sm_minor;
        dv->apple_family = (int)ev->apple_family;
        dv->integrated_igpu = ev->integrated_igpu ? 1 : 0;
        snprintf(dv->interconnect, sizeof(dv->interconnect), "uma");
        dv->interconnect_rank = (int)ev->interconnect_rank;
        dv->supported_by_engine = ev->supported_by_engine ? 1 : 0;
        snprintf(dv->diagnostic_code, sizeof(dv->diagnostic_code), "%s", q4_metal_diag_str(ev->diagnostic));
    }
    return out->ok ? 0 : -1;
}

int64_t qwen4_allocated_bytes(const Qwen4Session *s) {
    (void)s;
    PmDeviceInfo info;
    memset(&info, 0, sizeof(info));
    if (pm_memory(&info) != PM_OK) return 0;
    return (int64_t)info.allocated_bytes;
}

int qwen4_session_mrope_pos(const Qwen4Session *s) {
    return s ? s->mrope_pos : 0;
}

const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s) {
    return (s && s->vision_ready) ? &s->vision : NULL;
}

/* ---- Quantization Unit Verification (All 20 GGML Types vs CPU qwen4_dequant_row_f32!) ---- */

static uint16_t f32_to_fp16_bits(float val) {
    uint32_t b;
    memcpy(&b, &val, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_synthetic_quant_row(uint32_t qtype, uint8_t *dst, int cols, int row_seed) {
    int be = qwen4_type_block_elems(qtype);
    int bb = qwen4_type_block_bytes(qtype);
    int nb = cols / be;
    uint32_t st = (uint32_t)(0x9e3779b9u ^ ((uint32_t)(row_seed + 1) * 0x85ebca6bu));
    for (int b = 0; b < nb; b++) {
        uint8_t *p = dst + (size_t)b * (size_t)bb;
        for (int j = 0; j < bb; j++) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            p[j] = (uint8_t)(st & 0xffu);
        }
        /* Stamp clean finite FP16/BF16/F32 scales so random bytes never form NaN/Inf! */
        uint16_t h_d = f32_to_fp16_bits(0.125f + 0.03125f * (float)((b + row_seed) % 7));
        uint16_t h_m = f32_to_fp16_bits(0.0625f + 0.015625f * (float)((b + row_seed) % 5));
        if (qtype == QWEN4_GGML_F32) {
            for (int j = 0; j < be; j++) {
                float fv = ((float)((int)((st + (uint32_t)j * 17u) & 63u) - 32)) * 0.0625f;
                memcpy(p + j * 4, &fv, 4);
            }
        } else if (qtype == QWEN4_GGML_F16) {
            uint16_t hv = f32_to_fp16_bits(((float)((int)(p[0] & 31u) - 16)) * 0.125f);
            memcpy(p, &hv, 2);
        } else if (qtype == QWEN4_GGML_BF16) {
            float fv = ((float)((int)(p[0] & 31u) - 16)) * 0.125f;
            uint32_t fb; memcpy(&fb, &fv, 4);
            uint16_t bv = (uint16_t)(fb >> 16);
            memcpy(p, &bv, 2);
        } else if (qtype == QWEN4_GGML_Q2_K) {
            memcpy(p + 80, &h_d, 2);
            memcpy(p + 82, &h_m, 2);
        } else if (qtype == QWEN4_GGML_Q3_K) {
            memcpy(p + 108, &h_d, 2);
        } else if (qtype == QWEN4_GGML_Q4_K || qtype == QWEN4_GGML_Q5_K ||
                   qtype == QWEN4_GGML_Q4_1 || qtype == QWEN4_GGML_Q5_1) {
            memcpy(p, &h_d, 2);
            memcpy(p + 2, &h_m, 2);
        } else if (qtype == QWEN4_GGML_Q6_K) {
            memcpy(p + 208, &h_d, 2);
        } else {
            memcpy(p, &h_d, 2);
        }
    }
}

int qwen4_test_quant_kernels(const char *kernel_path, char *err, size_t err_bytes) {
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err_str(err, err_bytes, "pm_open failed: %s", pm_log());
        return -1;
    }
    size_t src_len = 0;
    char *src = read_text_file(kernel_path, &src_len, err, err_bytes);
    if (!src) return -1;

    PmModule mod = NULL;
    double comp_s = 0.0;
    if (pm_compile(src, src_len, "qwen4-quant-test", &mod, &comp_s) != PM_OK) {
        free(src);
        set_err_str(err, err_bytes, "pm_compile failed: %s", pm_log());
        return -1;
    }
    free(src);

    const char *knames[7] = {
        "q4k_matvec_q4k_nb", "q4k_matvec_q6k_nb", "q4k_matvec_bf16_nb",
        "q4k_matvec_any_nb", "q4k_mm_bf16_64x128", "q4k_mma_q4k_q6k", "q4k_mma_any"
    };
    PmKernel ks[7] = {0};
    if (pm_kernels_batch(mod, knames, 7, ks) != PM_OK) {
        pm_unload(mod);
        set_err_str(err, err_bytes, "pm_kernels_batch failed: %s", pm_log());
        return -1;
    }

    static const uint32_t test_types[20] = {
        QWEN4_GGML_Q4_K, QWEN4_GGML_Q6_K, QWEN4_GGML_BF16, QWEN4_GGML_F32, QWEN4_GGML_F16,
        QWEN4_GGML_Q5_K, QWEN4_GGML_Q8_0, QWEN4_GGML_IQ4_NL, QWEN4_GGML_IQ4_XS,
        QWEN4_GGML_IQ2_XXS, QWEN4_GGML_IQ2_XS, QWEN4_GGML_IQ2_S, QWEN4_GGML_IQ3_XXS, QWEN4_GGML_IQ3_S,
        QWEN4_GGML_Q4_0, QWEN4_GGML_Q4_1, QWEN4_GGML_Q5_0, QWEN4_GGML_Q5_1, QWEN4_GGML_Q2_K, QWEN4_GGML_Q3_K
    };

    const int rows = 19;
    const int cols = 512;
    const int n_tok = 17; /* Tests both nb=3 matvec AND n_tok=17 MMA/BF16 GEMM! */

    size_t grid_cnt = 0;
    const uint32_t *grids = qwen4_type_grid_table(&grid_cnt);
    PmBuffer b_grids = NULL, b_w = NULL, b_x = NULL, b_out = NULL;
    int rc = 0;
    if (pm_alloc(grid_cnt * sizeof(uint32_t), &b_grids) != PM_OK ||
        pm_alloc((size_t)rows * (size_t)cols * 4u, &b_w) != PM_OK ||
        pm_alloc((size_t)n_tok * (size_t)cols * sizeof(float), &b_x) != PM_OK ||
        pm_alloc((size_t)n_tok * (size_t)rows * sizeof(float), &b_out) != PM_OK) {
        set_err_str(err, err_bytes, "pm_alloc failed in quant test");
        rc = -1;
        goto cleanup;
    }
    memcpy(pm_contents(b_grids), grids, grid_cnt * sizeof(uint32_t));
    pm_commit_residency();

    float *x_ptr = (float *)pm_contents(b_x);
    for (int i = 0; i < n_tok * cols; i++) {
        x_ptr[i] = sinf((float)(i + 1) * 0.137f) * 0.75f;
    }

    float w_deq[512];
    float ref[17 * 19];

    for (int ti = 0; ti < 20; ti++) {
        uint32_t qt = test_types[ti];
        uint64_t rb = qwen4_type_row_bytes(qt, (uint64_t)cols);
        uint8_t *w_ptr = (uint8_t *)pm_contents(b_w);
        for (int r = 0; r < rows; r++) {
            fill_synthetic_quant_row(qt, w_ptr + (size_t)r * (size_t)rb, cols, (int)qt * 31 + r);
            if (qwen4_dequant_row_f32(qt, w_ptr + (size_t)r * (size_t)rb, w_deq, cols) != 0) {
                set_err_str(err, err_bytes, "CPU dequant failed for %s", qwen4_type_name(qt));
                rc = -1;
                goto cleanup;
            }
            for (int b = 0; b < n_tok; b++) {
                double acc = 0.0;
                for (int c = 0; c < cols; c++) acc += (double)w_deq[c] * (double)x_ptr[b * cols + c];
                ref[b * rows + r] = (float)acc;
            }
        }

        int64_t w_u16_cnt = (int64_t)((rb * (uint64_t)rows) / 2u);
        float *out_ptr = (float *)pm_contents(b_out);

        /* 1. Test universal matvec (nb = 3) + specialized matvec if Q4_K / Q6_K / BF16 */
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1 && qt != QWEN4_GGML_Q4_K && qt != QWEN4_GGML_Q6_K && qt != QWEN4_GGML_BF16) continue;
            memset(out_ptr, 0, (size_t)(3 * rows) * sizeof(float));
            PmBatch batch = NULL;
            if (pm_begin(&batch) != PM_OK) { rc = -1; goto cleanup; }
            PmStatus st;
            int items = (rows + 7) / 8;
            if (pass == 0) {
                PmArg args[9] = {
                    arg_i(qt), arg_i(rows), arg_i(cols), arg_i(3), arg_i(0),
                    arg_v16(b_w, 0, w_u16_cnt), arg_v32(b_grids, 0, (int64_t)grid_cnt),
                    arg_v32(b_x, 0, 3 * cols), arg_v32(b_out, 0, 3 * rows)
                };
                st = pm_launch(batch, ks[3], items, 128, 128, args, 9);
            } else {
                int ki = (qt == QWEN4_GGML_Q4_K) ? 0 : (qt == QWEN4_GGML_Q6_K ? 1 : 2);
                PmArg args[7] = {
                    arg_i(rows), arg_i(cols), arg_i(3), arg_i(0),
                    arg_v16(b_w, 0, w_u16_cnt), arg_v32(b_x, 0, 3 * cols), arg_v32(b_out, 0, 3 * rows)
                };
                st = pm_launch(batch, ks[ki], items, 128, 128, args, 7);
            }
            double gs = 0.0;
            if (st != PM_OK || pm_wait(batch, &gs) != PM_OK) {
                if (batch && st != PM_OK) pm_abort(batch);
                set_err_str(err, err_bytes, "matvec launch failed on %s: %s", qwen4_type_name(qt), pm_log());
                rc = -1;
                goto cleanup;
            }
            for (int i = 0; i < 3 * rows; i++) {
                float diff = fabsf(out_ptr[i] - ref[i]);
                float tol = 1e-4f + 1e-4f * fabsf(ref[i]);
                if (!(diff <= tol)) {
                    set_err_str(err, err_bytes, "matvec(%s pass=%d) mismatch at %d: got %g want %g",
                                qwen4_type_name(qt), pass, i, out_ptr[i], ref[i]);
                    rc = -1;
                    goto cleanup;
                }
            }
        }

        /* 2. Test batched MMA / BF16 GEMM (n_tok = 17) */
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1 && qt != QWEN4_GGML_Q4_K && qt != QWEN4_GGML_Q6_K && qt != QWEN4_GGML_BF16) continue;
            memset(out_ptr, 0, (size_t)(n_tok * rows) * sizeof(float));
            PmBatch batch = NULL;
            if (pm_begin(&batch) != PM_OK) { rc = -1; goto cleanup; }
            PmStatus st;
            if (pass == 0) {
                int r_tiles = (rows + 31) / 32;
                int t_tiles = (n_tok + 63) / 64;
                PmArg args[9] = {
                    arg_i(qt), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(0),
                    arg_v16(b_w, 0, w_u16_cnt), arg_v32(b_grids, 0, (int64_t)grid_cnt),
                    arg_v32(b_x, 0, n_tok * cols), arg_v32(b_out, 0, n_tok * rows)
                };
                st = pm_launch(batch, ks[6], t_tiles * r_tiles, 128, 128, args, 9);
            } else if (qt == QWEN4_GGML_BF16) {
                int r_tiles = (rows + 127) / 128;
                int t_tiles = (n_tok + 63) / 64;
                PmArg args[6] = {
                    arg_i(rows), arg_i(cols), arg_i(n_tok),
                    arg_v32(b_w, 0, w_u16_cnt / 2), arg_v32(b_x, 0, n_tok * cols), arg_v32(b_out, 0, n_tok * rows)
                };
                st = pm_launch(batch, ks[4], t_tiles * r_tiles, 256, 256, args, 6);
            } else {
                int r_tiles = (rows + 31) / 32;
                int t_tiles = (n_tok + 63) / 64;
                PmArg args[8] = {
                    arg_i(qt), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(0),
                    arg_v16(b_w, 0, w_u16_cnt), arg_v32(b_x, 0, n_tok * cols), arg_v32(b_out, 0, n_tok * rows)
                };
                st = pm_launch(batch, ks[5], t_tiles * r_tiles, 128, 128, args, 8);
            }
            double gs = 0.0;
            if (st != PM_OK || pm_wait(batch, &gs) != PM_OK) {
                if (batch && st != PM_OK) pm_abort(batch);
                set_err_str(err, err_bytes, "MMA(%s pass=%d) failed: %s", qwen4_type_name(qt), pass, pm_log());
                rc = -1;
                goto cleanup;
            }
            for (int i = 0; i < n_tok * rows; i++) {
                float diff = fabsf(out_ptr[i] - ref[i]);
                float tol = 2e-4f + 2e-4f * fabsf(ref[i]);
                if (!(diff <= tol)) {
                    set_err_str(err, err_bytes, "MMA(%s pass=%d) mismatch at %d: got %g want %g",
                                qwen4_type_name(qt), pass, i, out_ptr[i], ref[i]);
                    rc = -1;
                    goto cleanup;
                }
            }
        }
    }

cleanup:
    if (b_out) pm_free(b_out);
    if (b_x) pm_free(b_x);
    if (b_w) pm_free(b_w);
    if (b_grids) pm_free(b_grids);
    for (int i = 0; i < 7; i++) if (ks[i]) pm_kernel_free(ks[i]);
    if (mod) pm_unload(mod);
    return rc;
}

/* ---- Page-Aligned Sub-Region Mapper (Skips 14 GB Host-Lazy PLE Table!) ---- */

typedef struct {
    int32_t shard_idx;
    size_t  lo;
    size_t  hi;
} RawSpan;

static void collect_span_if_gpu(const Qwen4Tensor *t, const Qwen4GGUF *g, RawSpan *spans, int *n_spans, int cap) {
    if (!t || !t->present || t->host_lazy || t->nbytes == 0 || *n_spans >= cap) return;
    size_t map_sz = 0;
    if (t->shard_idx >= 0 && t->shard_idx < g->n_shards) {
        map_sz = g->shards[t->shard_idx].map_size;
    } else if (t->shard_idx == -1 && g->has_companion_mtp) {
        map_sz = g->mtp_shard.map_size;
    } else {
        return;
    }
    const size_t page = 16384u;
    size_t lo = (size_t)t->offset & ~(page - 1u);
    size_t hi = ((size_t)t->offset + (size_t)t->nbytes + page - 1u) & ~(page - 1u);
    if (hi > map_sz) hi = map_sz;
    if (hi <= lo) return;
    spans[*n_spans].shard_idx = t->shard_idx;
    spans[*n_spans].lo = lo;
    spans[*n_spans].hi = hi;
    (*n_spans)++;
}

static int cmp_raw_span(const void *a, const void *b) {
    const RawSpan *sa = (const RawSpan *)a;
    const RawSpan *sb = (const RawSpan *)b;
    if (sa->shard_idx != sb->shard_idx) return (sa->shard_idx < sb->shard_idx) ? -1 : 1;
    if (sa->lo != sb->lo) return (sa->lo < sb->lo) ? -1 : 1;
    return (sa->hi < sb->hi) ? -1 : (sa->hi > sb->hi ? 1 : 0);
}

static int merge_raw_spans(RawSpan *spans, int n, int32_t ple_sh, size_t ple_lo, size_t ple_hi, size_t max_gap) {
    if (n <= 0) return 0;
    qsort(spans, (size_t)n, sizeof(RawSpan), cmp_raw_span);
    int m = 0;
    for (int i = 0; i < n; i++) {
        int can_merge = 0;
        if (m > 0 && spans[m - 1].shard_idx == spans[i].shard_idx &&
            spans[i].lo <= spans[m - 1].hi + max_gap) {
            int crosses_ple = (spans[i].shard_idx == ple_sh &&
                               spans[m - 1].hi <= ple_hi && spans[i].lo >= ple_lo);
            if (!crosses_ple) can_merge = 1;
        }
        if (can_merge) {
            if (spans[i].hi > spans[m - 1].hi) spans[m - 1].hi = spans[i].hi;
        } else {
            spans[m++] = spans[i];
        }
    }
    return m;
}

static int is_hc_q8_candidate_tensor(const Qwen4Tensor *t, int hc_q8_on) {
    if (!hc_q8_on || !t || !t->present) return 0;
    return (t->type == QWEN4_GGML_BF16 && (t->dims[0] & 31u) == 0 &&
            (t->offset & 3u) == 0 && (t->nbytes & 3u) == 0);
}

static int is_q4s4_candidate_tensor(const Qwen4Tensor *t, int q4_on) {
    if (!q4_on || !t || !t->present || t->host_lazy || t->ndims < 2) return 0;
    return (t->type == QWEN4_GGML_Q4_K && (t->dims[0] & 255u) == 0 &&
            (t->dims[1] & 3u) == 0 && (t->offset & 1u) == 0);
}

static int is_q6s4_candidate_tensor(const Qwen4Tensor *t, int q6_on) {
    if (!q6_on || !t || !t->present || t->host_lazy || t->ndims < 2) return 0;
    return (t->type == QWEN4_GGML_Q6_K && (t->dims[0] & 255u) == 0 &&
            (t->dims[1] & 3u) == 0 && (t->offset & 1u) == 0);
}

static int is_q8s4_candidate_tensor(const Qwen4Tensor *t, int q8_on) {
    if (!q8_on || !t || !t->present || t->host_lazy || t->ndims != 2) return 0;
    return (t->type == QWEN4_GGML_Q8_0 && (t->dims[0] & 255u) == 0 &&
            (t->dims[1] & 3u) == 0);
}

static int wrap_gpu_weight_regions(Qwen4Session *s, char *err, size_t err_bytes) {
    const Qwen4GGUF *g = &s->gguf;
    const uint64_t dim = g->hp.n_embd;
    const char *hc_env = getenv("QWEN4_HC_Q8");
    const int hc_q8_on = (!s->m5_selftest_failed && (!hc_env || atoi(hc_env) != 0));
    const int can_repack_s4 = (!s->m5_selftest_failed && pm_is_m4() && s->dev_info.working_set_bytes >= (24ULL << 30));
    const char *q4_env = getenv("QWEN4_Q4S4");
    const int q4_on = can_repack_s4 && (!q4_env || atoi(q4_env) != 0);
    const char *q6_env = getenv("QWEN4_Q6S4");
    const int q6_on = can_repack_s4 && (!q6_env || atoi(q6_env) != 0);
    const char *q6m_env = getenv("QWEN4_Q6S4_MOE");
    const int q6_moe_on = q6_on && (!q6m_env || atoi(q6m_env) != 0);
    const char *q8_env = getenv("QWEN4_Q8S4");
    const int q8_on = can_repack_s4 && (!q8_env || atoi(q8_env) != 0);

    int cap = 2048;
    RawSpan *spans = (RawSpan *)calloc((size_t)cap, sizeof(RawSpan));
    RawSpan *tspans = (RawSpan *)calloc((size_t)cap, sizeof(RawSpan));
    if (!spans || !tspans) { free(spans); free(tspans); return -1; }
    int n = 0, nt = 0;

    #define COLLECT_WT(tp, cond_tmp) do { \
        if (cond_tmp) collect_span_if_gpu((tp), g, tspans, &nt, cap); \
        else          collect_span_if_gpu((tp), g, spans,  &n,  cap); \
    } while (0)
    #define COLLECT_S4_DENSE(tp) COLLECT_WT((tp), is_q4s4_candidate_tensor((tp), q4_on) || is_q6s4_candidate_tensor((tp), q6_on) || is_q8s4_candidate_tensor((tp), q8_on))

    const int need_embd = (s->layer_start <= 0);
    const int need_head = (s->layer_end <= 0 || s->layer_end >= (int)g->hp.n_layer);
    if (need_embd) {
        collect_span_if_gpu(&g->tok_embd, g, spans, &n, cap);
    }
    if (need_head) {
        COLLECT_S4_DENSE(&g->output);
        COLLECT_WT(&g->output_hc_down, is_hc_q8_candidate_tensor(&g->output_hc_down, hc_q8_on));
        COLLECT_WT(&g->output_hc_up,   is_hc_q8_candidate_tensor(&g->output_hc_up, hc_q8_on));
    }

    for (int64_t il = 0; il < g->hp.n_layer_all; il++) {
        if (!mg_layer_in_slice(il, s->layer_start, s->layer_end, g->hp.n_layer, g->hp.n_layer_all)) {
            continue;
        }
        const Qwen4LayerTensors *L = &g->layers[il];
        COLLECT_WT(&L->hc_attn_down_inject, is_hc_q8_candidate_tensor(&L->hc_attn_down_inject, hc_q8_on));
        COLLECT_WT(&L->hc_attn_down,        is_hc_q8_candidate_tensor(&L->hc_attn_down, hc_q8_on));
        collect_span_if_gpu(&L->hc_attn_inject, g, spans, &n, cap);
        COLLECT_WT(&L->hc_attn_up,          is_hc_q8_candidate_tensor(&L->hc_attn_up, hc_q8_on));
        COLLECT_WT(&L->hc_ffn_down_inject,  is_hc_q8_candidate_tensor(&L->hc_ffn_down_inject, hc_q8_on));
        COLLECT_WT(&L->hc_ffn_down,         is_hc_q8_candidate_tensor(&L->hc_ffn_down, hc_q8_on));
        collect_span_if_gpu(&L->hc_ffn_inject, g, spans, &n, cap);
        COLLECT_WT(&L->hc_ffn_up,           is_hc_q8_candidate_tensor(&L->hc_ffn_up, hc_q8_on));

        COLLECT_S4_DENSE(&L->attn_qkv_gate);
        COLLECT_S4_DENSE(&L->attn_qkv);
        COLLECT_S4_DENSE(&L->attn_gate);
        collect_span_if_gpu(&L->ssm_beta_alpha, g, spans, &n, cap);
        collect_span_if_gpu(&L->ssm_beta, g, spans, &n, cap);
        collect_span_if_gpu(&L->ssm_alpha, g, spans, &n, cap);
        COLLECT_S4_DENSE(&L->ssm_out);

        int qk_merged_ok = (L->attn_q.present && L->attn_k.present &&
                            L->attn_q.type == L->attn_k.type &&
                            (L->attn_q.type == QWEN4_GGML_Q4_K || (q8_on && L->attn_q.type == QWEN4_GGML_Q8_0)) &&
                            L->attn_q.dims[1] == 8192u && L->attn_k.dims[1] == 512u &&
                            L->attn_q.dims[0] == dim && L->attn_k.dims[0] == dim);
        int ikq_merged_ok = (L->indexer_k_proj.present && L->indexer_q_proj.present &&
                             L->indexer_k_proj.type == QWEN4_GGML_BF16 && L->indexer_q_proj.type == QWEN4_GGML_BF16 &&
                             L->indexer_k_proj.dims[1] == 128u && L->indexer_q_proj.dims[1] == 512u &&
                             L->indexer_k_proj.dims[0] == dim && L->indexer_q_proj.dims[0] == dim);
        int rt_merged_ok = (L->ffn_gate_inp.present && L->ffn_gate_inp_shexp.present &&
                            L->ffn_gate_inp.dims[1] == 256u && L->ffn_gate_inp.dims[0] == 2048u);

        COLLECT_WT(&L->attn_q, qk_merged_ok || is_q4s4_candidate_tensor(&L->attn_q, q4_on) || is_q6s4_candidate_tensor(&L->attn_q, q6_on) || is_q8s4_candidate_tensor(&L->attn_q, q8_on));
        COLLECT_WT(&L->attn_k, qk_merged_ok || is_q4s4_candidate_tensor(&L->attn_k, q4_on) || is_q6s4_candidate_tensor(&L->attn_k, q6_on) || is_q8s4_candidate_tensor(&L->attn_k, q8_on));
        COLLECT_S4_DENSE(&L->attn_v);
        COLLECT_S4_DENSE(&L->attn_output);
        COLLECT_WT(&L->indexer_q_proj, ikq_merged_ok);
        COLLECT_WT(&L->indexer_k_proj, ikq_merged_ok);

        COLLECT_S4_DENSE(&L->ple_key);
        COLLECT_S4_DENSE(&L->ple_value);

        COLLECT_WT(&L->ffn_gate_inp, rt_merged_ok);
        if (!s->cartridge_only || il >= g->hp.n_layer) {
            COLLECT_WT(&L->ffn_gate_exps, is_q4s4_candidate_tensor(&L->ffn_gate_exps, q4_on));
            COLLECT_WT(&L->ffn_up_exps,   is_q4s4_candidate_tensor(&L->ffn_up_exps, q4_on));
            COLLECT_WT(&L->ffn_down_exps, is_q4s4_candidate_tensor(&L->ffn_down_exps, q4_on) || is_q6s4_candidate_tensor(&L->ffn_down_exps, q6_moe_on));
        }
        COLLECT_S4_DENSE(&L->ffn_gate_shexp);
        COLLECT_S4_DENSE(&L->ffn_up_shexp);
        COLLECT_S4_DENSE(&L->ffn_down_shexp);

        COLLECT_S4_DENSE(&L->nextn.eh_proj);
        COLLECT_WT(&L->nextn.hc_head_down, is_hc_q8_candidate_tensor(&L->nextn.hc_head_down, hc_q8_on));
        COLLECT_WT(&L->nextn.hc_head_up,   is_hc_q8_candidate_tensor(&L->nextn.hc_head_up, hc_q8_on));
    }
    #undef COLLECT_S4_DENSE
    #undef COLLECT_WT

    size_t ple_lo = SIZE_MAX, ple_hi = 0;
    int32_t ple_sh = -999;
    if (g->per_layer_tok_embd.present && g->per_layer_tok_embd.host_lazy) {
        ple_sh = g->per_layer_tok_embd.shard_idx;
        ple_lo = (size_t)g->per_layer_tok_embd.offset;
        ple_hi = ple_lo + (size_t)g->per_layer_tok_embd.nbytes;
    }

    int m  = merge_raw_spans(spans,  n,  ple_sh, ple_lo, ple_hi, 32768u);
    int mt = merge_raw_spans(tspans, nt, ple_sh, ple_lo, ple_hi, 65536u);
    if (m > QWEN4_MAX_WRAPS || mt > QWEN4_MAX_TMP_WRAPS) {
        free(spans); free(tspans);
        set_err_str(err, err_bytes, "too many wrapped regions (%d, tmp=%d)", m, mt);
        return -1;
    }

    for (int i = 0; i < m; i++) {
        uint8_t *base = (spans[i].shard_idx >= 0) ? g->shards[spans[i].shard_idx].map : g->mtp_shard.map;
        PmBuffer buf = NULL;
        if (pm_wrap(base + spans[i].lo, spans[i].hi - spans[i].lo, &buf) != PM_OK) {
            free(spans); free(tspans);
            set_err_str(err, err_bytes, "pm_wrap failed on shard %d: %s", spans[i].shard_idx, pm_log());
            return -1;
        }
        pm_mark_readonly(buf);
        s->wraps[i].shard_idx = spans[i].shard_idx;
        s->wraps[i].page_lo = spans[i].lo;
        s->wraps[i].page_hi = spans[i].hi;
        s->wraps[i].buf = buf;
        s->n_wraps++;
    }
    for (int i = 0; i < mt; i++) {
        uint8_t *base = (tspans[i].shard_idx >= 0) ? g->shards[tspans[i].shard_idx].map : g->mtp_shard.map;
        PmBuffer buf = NULL;
        if (pm_wrap(base + tspans[i].lo, tspans[i].hi - tspans[i].lo, &buf) != PM_OK) {
            free(spans); free(tspans);
            set_err_str(err, err_bytes, "pm_wrap(tmp) failed on shard %d: %s", tspans[i].shard_idx, pm_log());
            return -1;
        }
        pm_mark_readonly(buf);
        s->tmp_wraps[i].shard_idx = tspans[i].shard_idx;
        s->tmp_wraps[i].page_lo = tspans[i].lo;
        s->tmp_wraps[i].page_hi = tspans[i].hi;
        s->tmp_wraps[i].buf = buf;
        s->n_tmp_wraps++;
    }
    free(spans);
    free(tspans);
    return 0;
}

static int bind_gpu_weight(const Qwen4Session *s, const Qwen4Tensor *t, Q4GpuWeight *out) {
    memset(out, 0, sizeof(*out));
    if (!t || !t->present || t->host_lazy || t->nbytes == 0) return 0;
    for (int pass = 0; pass < 2; pass++) {
        const Q4WrappedRegion *arr = (pass == 0) ? s->wraps : s->tmp_wraps;
        int cnt = (pass == 0) ? s->n_wraps : s->n_tmp_wraps;
        for (int i = 0; i < cnt; i++) {
            const Q4WrappedRegion *wr = &arr[i];
            if (wr->shard_idx == t->shard_idx &&
                (size_t)t->offset >= wr->page_lo &&
                (size_t)t->offset + (size_t)t->nbytes <= wr->page_hi) {
                out->buf = wr->buf;
                out->byte_off = (int64_t)((size_t)t->offset - wr->page_lo);
                out->nbytes = (int64_t)t->nbytes;
                out->type = t->type;
                out->cols = (int)t->dims[0];
                out->rows = (t->ndims >= 2) ? (int)t->dims[1] : 1;
                out->present = 1;
                return 0;
            }
        }
    }
    return -1;
}

static int64_t tensor_elem_count(const Qwen4Tensor *t) {
    if (!t || !t->present || t->ndims == 0) return 0;
    int64_t n = (int64_t)t->dims[0];
    for (uint32_t d = 1; d < t->ndims; d++) n *= (int64_t)t->dims[d];
    return n;
}

static void reserve_f32_vec(const Qwen4Tensor *t, size_t *cursor) {
    if (!t || !t->present) return;
    int64_t n = tensor_elem_count(t);
    if (n > 0) *cursor += ((size_t)n * sizeof(float) + 15u) & ~(size_t)15u;
}

static int fill_f32_vec(Qwen4Session *s, const Qwen4Tensor *t, size_t *cursor, Q4F32Vec *out) {
    memset(out, 0, sizeof(*out));
    if (!t || !t->present) return 0;
    int64_t n = tensor_elem_count(t);
    if (n <= 0) return 0;
    size_t off = *cursor;
    float *dst = (float *)((uint8_t *)pm_contents(s->f32_weights_buf) + off);
    if (qwen4_dequant_row_f32(t->type, t->data, dst, n) != 0) return -1;
    out->f32_off = (int64_t)off;
    out->count = n;
    out->present = 1;
    *cursor = off + (((size_t)n * sizeof(float) + 15u) & ~(size_t)15u);
    return 0;
}

/* ---- Linear Projection Dispatcher (Matvec nb=1..8 vs BF16 / Simdgroup MMA n_tok>=9) ---- */

typedef struct {
    const Q4GpuWeight *target;
    Q4GpuWeight        w_a; /* [r_pad, cols] (2D) or [n_experts, r_pad, cols] (3D) F32 */
    Q4GpuWeight        w_b; /* [rows, r_pad] (2D) or [n_experts, rows, r_pad] (3D) F32 pre-scaled */
    int                ndims;
    int                n_experts;
    int                in_dim;
    int                out_dim;
    int                rank_pad;
    int                is_zero;
    int64_t            r_slot_off; /* Disjoint byte offset in s->lora_r_buf for n_tok <= 8 */
} Q4MetalLoraBind;

static int has_active_metal_2d_lora(const Qwen4Session *s, const Q4GpuWeight *w) {
    if (!s || s->n_lora_binds <= 0 || !s->lora_binds || !w || !w->present) return 0;
    const Q4MetalLoraBind *binds = (const Q4MetalLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if (binds[i].target && binds[i].target->buf == w->buf && binds[i].target->byte_off == w->byte_off && binds[i].ndims == 2 && !binds[i].is_zero) return 1;
    }
    return 0;
}

/* ---- Single-ICB Megagraph Recorder Hooks (#ifdef __OBJC__) ---- */
#define Q4_PATCH_POS     1u
#define Q4_PATCH_BLK4    2u
#define Q4_ICB_MAX_CMDS  1024
#define Q4_ICB_MAX_WAVES 768
#define Q4_ICB_MAX_RES   256
#define Q4_ICB_ARG_CAP   (256u * 1024u)

#ifdef __OBJC__
typedef struct {
    void *lib;
    void *archive;
    char  cache_path[512];
    int   cache_hit;
} Q4ModView;

typedef struct {
    void      *pso;
    NSUInteger max_threads;
    char       name[64];
} Q4KernView;

typedef struct {
    void      *buf;
    uint64_t   gpu_addr;
    NSUInteger length;
    void      *contents;
} Q4BufView;

typedef struct {
    Qwen4Session *sess;
    int           slot;
    int           cmd_count;
    int           wave_start;
    int           pending_barrier;
    int           aborted;
    int           next_patch_arg;
    uint32_t      next_patch_kind;
    size_t        arg_off;
    size_t        arg_cap;
    uint8_t      *arg_ptr;
} Q4IcbRec;

static _Thread_local Q4IcbRec *tls_icb_rec = NULL;

static int q4_icb_track_buf(Qwen4Session *s, int slot, PmBuffer pmb, void *mtl_buf) {
    if (!mtl_buf) return 0;
    int is_ro = (pmb == s->f32_weights_buf || pmb == s->grids_buf ||
                 pmb == s->m5_ro_dummy_buf || pmb == s->m5_meta_buf);
    for (int wi = 0; !is_ro && wi < s->n_wraps; wi++) {
        if (s->wraps[wi].buf == pmb) { is_ro = 1; break; }
    }
    for (int gi = 0; !is_ro && gi < s->n_m5_grps; gi++) {
        const Q4M5Arena *ga = &s->m5_grps[gi];
        if (pmb == ga->i4b_qs || pmb == ga->i4b_ds || pmb == ga->i4b_mn ||
            pmb == ga->q8s_qs || pmb == ga->q8s_ds) {
            is_ro = 1;
            break;
        }
    }
    if (is_ro) {
        int n = s->icb_n_ro[slot];
        for (int i = 0; i < n; i++) if (s->icb_res_ro[slot][i] == mtl_buf) return 0;
        if (n >= Q4_ICB_MAX_RES) return -1;
        s->icb_res_ro[slot][n] = mtl_buf;
        s->icb_n_ro[slot] = n + 1;
    } else {
        int n = s->icb_n_rw[slot];
        for (int i = 0; i < n; i++) if (s->icb_res_rw[slot][i] == mtl_buf) return 0;
        if (n >= Q4_ICB_MAX_RES) return -1;
        s->icb_res_rw[slot][n] = mtl_buf;
        s->icb_n_rw[slot] = n + 1;
    }
    return 0;
}

static id<MTLComputePipelineState> q4_icb_get_pso(Qwen4Session *s, int kid) {
    if (kid < 0 || kid >= K_COUNT) return nil;
    if (s->icb_psos[kid]) return (__bridge id<MTLComputePipelineState>)s->icb_psos[kid];
    if (!s->module || !s->kernels[0]) return nil;
    id<MTLComputePipelineState> p0 = (__bridge id<MTLComputePipelineState>)((Q4KernView *)s->kernels[0])->pso;
    id<MTLDevice> dev = p0.device;
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)((Q4ModView *)s->module)->lib;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:g_kernel_names[kid]]];
    if (!fn) return nil;
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) return nil;
    s->icb_psos[kid] = (__bridge_retained void *)pso;
    return pso;
}

static PmStatus q4_icb_rec_launch(Q4IcbRec *r, PmKernel kernel, int64_t items, int lanes, int block,
                                  const PmArg *args, int count) {
    const uint32_t pkind = r->next_patch_kind;
    const int parg = r->next_patch_arg;
    r->next_patch_kind = 0;
    r->next_patch_arg = -1;
    if (r->aborted) return PM_OK;
    if (items < 0 || (lanes != 1 && (lanes % 32 != 0 || lanes > 1024)) || count < 0 || count > 32) {
        r->aborted = 1;
        return PM_ARGUMENT;
    }
    if (items == 0) return PM_OK;
    Qwen4Session *s = r->sess;
    int kid = -1;
    for (int i = 0; i < K_COUNT; i++) {
        if (s->kernels[i] == kernel) { kid = i; break; }
    }
    id<MTLComputePipelineState> pso = q4_icb_get_pso(s, kid);
    if (!pso || r->cmd_count >= Q4_ICB_MAX_CMDS) {
        r->aborted = 1;
        return PM_OK;
    }
    if (lanes > 32 && (NSUInteger)lanes > pso.maxTotalThreadsPerThreadgroup) {
        r->aborted = 1;
        return PM_OK;
    }
    size_t cmd_off = (r->arg_off + 15u) & ~(size_t)15u;
    if (cmd_off + 8u + 32u * 16u > r->arg_cap) {
        r->aborted = 1;
        return PM_OK;
    }
    uint8_t *dst = r->arg_ptr + cmd_off;
    size_t at = 8u;
    memcpy(dst, &items, 8u);
    for (int i = 0; i < count; i++) {
        const PmArg *a = &args[i];
        if (pkind != 0 && i == parg) {
            int np = s->icb_n_patches[r->slot];
            if (np >= 128) { r->aborted = 1; return PM_OK; }
            s->icb_patches[r->slot][np].byte_off = (uint32_t)(cmd_off + at);
            s->icb_patches[r->slot][np].kind = pkind;
            s->icb_n_patches[r->slot] = np + 1;
        }
        switch (a->kind) {
            case PM_ARG_INT:
                memcpy(dst + at, &a->i, 8u);
                at += 8u;
                break;
            case PM_ARG_U32: {
                uint64_t v = (uint32_t)a->i;
                memcpy(dst + at, &v, 8u);
                at += 8u;
                break;
            }
            case PM_ARG_F32: {
                float v = (float)a->f;
                uint64_t z = 0;
                memcpy(&z, &v, 4u);
                memcpy(dst + at, &z, 8u);
                at += 8u;
                break;
            }
            case PM_ARG_F64: {
                float hi = (float)a->f, lo = (float)(a->f - (double)hi);
                memcpy(dst + at, &hi, 4u);
                memcpy(dst + at + 4u, &lo, 4u);
                at += 8u;
                break;
            }
            case PM_ARG_VIEW: {
                Q4BufView *bi = (Q4BufView *)a->buffer;
                if (!bi || a->offset < 0 || a->count < 0 ||
                    (NSUInteger)a->offset > bi->length ||
                    (NSUInteger)a->count > bi->length - (NSUInteger)a->offset) {
                    r->aborted = 1;
                    return PM_ARGUMENT;
                }
                if (bi->buf && q4_icb_track_buf(s, r->slot, a->buffer, bi->buf) != 0) {
                    r->aborted = 1;
                    return PM_OK;
                }
                uint64_t address = bi->gpu_addr + (uint64_t)a->offset;
                memcpy(dst + at, &address, 8u);
                memcpy(dst + at + 8u, &a->count, 8u);
                at += 16u;
                break;
            }
            default:
                r->aborted = 1;
                return PM_ARGUMENT;
        }
    }
    r->arg_off = cmd_off + at;

    if (r->pending_barrier) {
        if (r->cmd_count > r->wave_start) {
            int w = s->icb_n_waves[r->slot];
            if (w >= Q4_ICB_MAX_WAVES) { r->aborted = 1; return PM_OK; }
            s->icb_wave_off[r->slot][w] = (uint16_t)r->wave_start;
            s->icb_wave_len[r->slot][w] = (uint16_t)(r->cmd_count - r->wave_start);
            s->icb_n_waves[r->slot] = w + 1;
            r->wave_start = r->cmd_count;
        }
        r->pending_barrier = 0;
    }

    id<MTLIndirectCommandBuffer> icb = (__bridge id<MTLIndirectCommandBuffer>)s->icb_slots[r->slot];
    id<MTLBuffer> arg_mtl = (__bridge id<MTLBuffer>)((Q4BufView *)s->icb_arg_buf[r->slot])->buf;
    id<MTLBuffer> err_mtl = (__bridge id<MTLBuffer>)((Q4BufView *)s->icb_err_buf)->buf;
    id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:(NSUInteger)(r->cmd_count++)];
    [cmd reset];
    [cmd setComputePipelineState:pso];
    [cmd setKernelBuffer:arg_mtl offset:(NSUInteger)cmd_off atIndex:0];
    [cmd setKernelBuffer:err_mtl offset:0 atIndex:1];
    [cmd clearBarrier];
    if (lanes > 32) {
        [cmd concurrentDispatchThreadgroups:MTLSizeMake((NSUInteger)items, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake((NSUInteger)lanes, 1, 1)];
        return PM_OK;
    }
    NSUInteger threads = (NSUInteger)items * (NSUInteger)lanes;
    NSUInteger limit = pso.maxTotalThreadsPerThreadgroup;
    NSUInteger group = block > 0 ? (NSUInteger)block : 128;
    if (threads < group) group = ((threads + 31) / 32) * 32;
    if (group > limit) group = limit;
    group = (group / 32) * 32;
    if (group == 0) { r->aborted = 1; return PM_ARGUMENT; }
    [cmd concurrentDispatchThreads:MTLSizeMake(threads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    return PM_OK;
}

static inline void q4_icb_note_patch(PmBatch b, int arg_idx, uint32_t kind) {
    if (__builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0)) {
        tls_icb_rec->next_patch_arg = arg_idx;
        tls_icb_rec->next_patch_kind = kind;
    }
}
static inline int q4_is_icb_recording(PmBatch b) {
    return __builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0) ? 1 : 0;
}

static inline PmStatus q4_pm_launch_hook(PmBatch b, PmKernel k, int64_t items, int lanes, int block,
                                         const PmArg *args, int count) {
    if (__builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0)) {
        return q4_icb_rec_launch(tls_icb_rec, k, items, lanes, block, args, count);
    }
    return pm_launch(b, k, items, lanes, block, args, count);
}

static inline void q4_pm_barrier_hook(PmBatch b) {
    if (__builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0)) {
        tls_icb_rec->pending_barrier = 1;
        return;
    }
    pm_barrier(b);
}

static inline PmStatus q4_pm_launch_indirect_hook(PmBatch b, PmKernel k, int64_t max_items,
                                                  PmBuffer ibuf, int64_t ioff, int lanes,
                                                  const PmArg *args, int count) {
    if (__builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0)) {
        tls_icb_rec->aborted = 1;
        return PM_OK;
    }
    return pm_launch_indirect(b, k, max_items, ibuf, ioff, lanes, args, count);
}

static inline PmStatus q4_pm_launch_indirect_block_hook(PmBatch b, PmKernel k, int64_t max_items,
                                                        PmBuffer ibuf, int64_t ioff, int lanes, int block,
                                                        const PmArg *args, int count) {
    if (__builtin_expect(tls_icb_rec != NULL && b == (PmBatch)tls_icb_rec, 0)) {
        tls_icb_rec->aborted = 1;
        return PM_OK;
    }
    return pm_launch_indirect_block(b, k, max_items, ibuf, ioff, lanes, block, args, count);
}

static void q4_icb_invalidate(Qwen4Session *s) {
    if (!s || s->is_slot_clone) return;
    @autoreleasepool {
        for (int i = 0; i < 4; i++) {
            if (s->icb_slots[i]) {
                id<MTLIndirectCommandBuffer> obj = (__bridge_transfer id<MTLIndirectCommandBuffer>)s->icb_slots[i];
                (void)obj;
                s->icb_slots[i] = NULL;
            }
            s->icb_cmd_count[i] = 0;
            s->icb_n_waves[i] = 0;
            s->icb_n_ro[i] = 0;
            s->icb_n_rw[i] = 0;
            s->icb_n_patches[i] = 0;
            s->icb_cached_btiles[i] = -1;
            s->icb_cached_kv_cap[i] = -1;
        }
    }
}

static void q4_icb_free_all(Qwen4Session *s) {
    if (!s || s->is_slot_clone) return;
    q4_icb_invalidate(s);
    @autoreleasepool {
        for (int i = 0; i < K_COUNT; i++) {
            if (s->icb_psos[i]) {
                id<MTLComputePipelineState> p = (__bridge_transfer id<MTLComputePipelineState>)s->icb_psos[i];
                (void)p;
                s->icb_psos[i] = NULL;
            }
        }
        if (s->icb_queue) {
            id<MTLCommandQueue> q = (__bridge_transfer id<MTLCommandQueue>)s->icb_queue;
            (void)q;
            s->icb_queue = NULL;
        }
    }
    for (int i = 0; i < 4; i++) {
        if (s->icb_arg_buf[i]) { pm_free(s->icb_arg_buf[i]); s->icb_arg_buf[i] = NULL; }
    }
    if (s->icb_err_buf) { pm_free(s->icb_err_buf); s->icb_err_buf = NULL; }
}

#define pm_launch               q4_pm_launch_hook
#define pm_barrier              q4_pm_barrier_hook
#define pm_launch_indirect      q4_pm_launch_indirect_hook
#define pm_launch_indirect_block q4_pm_launch_indirect_block_hook
#else
static inline void q4_icb_note_patch(PmBatch b, int arg_idx, uint32_t kind) {
    (void)b; (void)arg_idx; (void)kind;
}
static inline int q4_is_icb_recording(PmBatch b) { (void)b; return 0; }
static inline void q4_icb_invalidate(Qwen4Session *s) { (void)s; }
static inline void q4_icb_free_all(Qwen4Session *s) { (void)s; }
#endif

static PmStatus q4_launch(Qwen4Session *s, PmBatch b, PmKernel k,
                          int64_t items, int64_t lanes, int64_t block,
                          const PmArg *args, int n_args) {
    if (!s->ind_gate_active) {
        return pm_launch(b, k, items, lanes, block, args, n_args);
    }
    if (items <= 0) return PM_OK;
    int64_t tgs = (lanes > 32) ? items : ((items * lanes + block - 1) / block);
    int slot = -1;
    for (int i = 0; i < s->ind_gate_cnt; i++) {
        if (s->ind_gate_tmpl[i] == (uint32_t)tgs) { slot = i; break; }
    }
    if (slot < 0) {
        if (s->ind_gate_cnt >= 32) return PM_ARGUMENT;
        slot = s->ind_gate_cnt++;
        s->ind_gate_tmpl[slot] = (uint32_t)tgs;
    }
    return pm_launch_indirect_block(b, k, items, s->draft_ind_buf, (int64_t)slot * 16, lanes, block, args, n_args);
}

static PmStatus encode_quantize_q8_1(Qwen4Session *s, PmBatch b,
                                     PmBuffer x_buf, int64_t x_off, int64_t total_elems,
                                     PmBuffer qs_out, PmBuffer dm_out) {
    int64_t n_blks = total_elems / 32;
    PmArg aq[4] = {
        arg_i(n_blks),
        arg_v32(x_buf, x_off, total_elems),
        arg_v32(qs_out, 0, n_blks * 8),
        arg_v32(dm_out, 0, n_blks)
    };
    return q4_launch(s, b, s->kernels[K_QUANT_Q8_1], (n_blks + 15) / 16, 128, 128, aq, 4);
}

static inline int m4_batch_mm_on(const Qwen4Session *s) {
    if (s->m5_selftest_failed) return 0;
    return pm_is_m4() && (s->use_m4_verify_mm >= 2 || (s->in_multi_slot_batch && s->use_m4_verify_mm >= 1));
}

static inline int m4_verify_mm_tok(const Qwen4Session *s, int n_tok) {
    if (s->m5_selftest_failed || !pm_is_m4() || n_tok <= 1) return 0;
    if (s->use_m4_verify_mm >= 2) return (n_tok >= 2);
    if (s->in_multi_slot_batch && s->use_m4_verify_mm >= 1) return (n_tok >= 5);
    return 0;
}

static inline int m4_hc_q8s4_lim(const Qwen4Session *s) {
    if (s->m5_selftest_failed || !pm_is_m4()) return 8;
    if (s->use_m4_verify_mm >= 2) return 1;
    if (s->in_multi_slot_batch && s->use_m4_verify_mm >= 1) return 4;
    return 8;
}

static inline void m5_scr_q8_region(const Qwen4Session *s, int reg, int64_t *qs_off, int64_t *ds_off, int64_t *sum_off) {
    const int64_t B = (int64_t)s->prefill_chunk;
    if (reg == 0) { *qs_off = 0;          *ds_off = B * 2048LL;  *sum_off = B * 2176LL;  }
    else if (reg == 1) { *qs_off = B * 2560LL; *ds_off = B * 10752LL; *sum_off = B * 11264LL; }
    else               { *qs_off = B * 12288LL;*ds_off = B * 28672LL; *sum_off = B * 29696LL; }
}

static PmStatus encode_m5_quant_x(Qwen4Session *s, PmBatch b, PmBuffer x_buf, int64_t x_off,
                                  int n_tok, int cols, int need_sum,
                                  int64_t *out_qs_off, int64_t *out_ds_off, int64_t *out_sum_off) {
    const int64_t x_cnt = (int64_t)n_tok * cols;
    const int64_t n_blks = x_cnt / 32;
    int reg = 2, ready = 0;
    if (x_buf == s->cur_x_buf && x_off == 0 && cols <= 2048) {
        reg = 0;
        ready = (s->cur_x_q8_ntok == n_tok && s->cur_x_q8_is_16 == 2);
    } else if (x_buf == s->hc_xn_buf && x_off == 0 && cols <= 8192) {
        reg = 1;
        ready = (s->x_bf16_src_buf == s->hc_xn_buf && s->cur_x_bf16_ntok == n_tok);
    } else if (x_off == 0 && s->m5_reg2_src_buf == x_buf && s->m5_reg2_ntok == n_tok && s->m5_reg2_cols == cols) {
        reg = 2;
        ready = 1;
        s->m5_reg2_src_buf = NULL;
    }
    m5_scr_q8_region(s, reg, out_qs_off, out_ds_off, out_sum_off);
    if (!ready) {
        int write_sum = (reg <= 1) ? 1 : (need_sum ? 1 : 0);
        if (reg == 2) { pm_barrier(b); s->m5_reg2_src_buf = NULL; }
        PmArg aq[6] = {
            arg_i(n_blks), arg_i(write_sum),
            arg_v32(x_buf, x_off, x_cnt),
            arg_v8(s->x_bf16_scr, *out_qs_off, x_cnt),
            arg_v16(s->x_bf16_scr, *out_ds_off, n_blks),
            write_sum ? arg_v32(s->x_bf16_scr, *out_sum_off, n_blks) : arg_v32(s->m5_ro_dummy_buf, 0, 4)
        };
        PmStatus st = q4_launch(s, b, s->kernels[K_M5_QUANT_F32_Q8_1], (n_blks + 7) / 8, 128, 128, aq, 6);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (reg == 0) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 2; }
        else if (reg == 1) { s->x_bf16_src_buf = s->hc_xn_buf; s->cur_x_bf16_ntok = n_tok; }
    }
    return PM_OK;
}

static PmStatus encode_m5_f16_scaled_x(Qwen4Session *s, PmBatch b,
                                       PmBuffer x_buf, int64_t x_off,
                                       int n_tok, int cols) {
    const int64_t x_cnt = (int64_t)n_tok * (int64_t)cols;
    int can_cache = (!s->m5_mode && (x_buf == s->cur_x_buf || x_buf == s->hc_xn_buf) &&
                     x_off == 0 && x_cnt <= (int64_t)s->prefill_chunk * 16384LL);
    if (can_cache && s->x_bf16_src_buf == x_buf &&
        s->cur_x_bf16_ntok == -n_tok && s->cur_x_f16_scaled_cols == cols) {
        return PM_OK;
    }
    PmStatus st = pm_m5_encode_cvt_tf32_f16(b, n_tok, cols, x_buf, x_off,
                                            s->x_bf16_scr, 0, s->x_f16_sf_scr, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    s->cur_x_q8_ntok = 0;
    s->m5_reg2_src_buf = NULL;
    if (can_cache) {
        s->x_bf16_src_buf = x_buf;
        s->cur_x_bf16_ntok = -n_tok;
        s->cur_x_f16_scaled_cols = cols;
    } else {
        s->x_bf16_src_buf = NULL;
        s->cur_x_bf16_ntok = 0;
        s->cur_x_f16_scaled_cols = 0;
    }
    return PM_OK;
}

static inline coax_string q4_env_coax_str(const char *name) {
    const char *v = getenv(name);
    coax_string cs = { v ? v : "", v ? (int64_t)strlen(v) : 0 };
    return cs;
}

static inline int q4_fa_blk_part_on(void) {
    return fa_blk_part_enabled(q4_env_coax_str("PSIONIC_FA_BLK_PART")) ? 1 : 0;
}

static inline int64_t q4_parse_mma_rows_max_env(void) {
    const char *v = getenv("PSIONIC_METAL_MMA_ROWS_MAX");
    if (!v || !v[0]) return 0;
    char *end = NULL;
    long parsed = strtol(v, &end, 10);
    if (end == v) return 0;
    return (int64_t)parsed;
}

static inline int q4_fewrow_mma_killswitch_off(void) {
    const char *v = getenv("PSIONIC_METAL_FEWROW_MMA");
    return (v && strcmp(v, "0") == 0) ? 1 : 0;
}

static inline int q4_weight_mma_qtype_and_wmode(const Q4GpuWeight *w, int *out_qtype, int *out_wmode) {
    if (!w || !w->present) return 0;
    if (w->q6s4_buf != NULL && (w->q6s4_byte_off & 15) == 0 && (w->cols & 255) == 0) {
        *out_qtype = QWEN4_GGML_Q6_K;
        *out_wmode = 4;
        return 1;
    }
    if (w->q4s4_buf != NULL && (w->q4s4_byte_off & 15) == 0 && (w->cols & 255) == 0) {
        *out_qtype = (w->type == QWEN4_GGML_Q8_0 || w->type == QWEN4_GGML_Q6_K) ? (int)w->type : QWEN4_GGML_Q4_K;
        *out_wmode = 3;
        return 1;
    }
    if (w->type == QWEN4_INTERNAL_Q8S && w->buf != NULL && w->ds_buf != NULL && (w->cols & 31) == 0) {
        *out_qtype = QWEN4_GGML_Q8_0;
        *out_wmode = 5;
        return 1;
    }
    if (w->type == QWEN4_GGML_Q4_K && w->buf != NULL && (w->cols & 255) == 0) {
        *out_qtype = QWEN4_GGML_Q4_K;
        *out_wmode = 0;
        return 1;
    }
    if (w->type == QWEN4_GGML_Q6_K && w->buf != NULL && (w->cols & 255) == 0) {
        *out_qtype = QWEN4_GGML_Q6_K;
        *out_wmode = 1;
        return 1;
    }
    if (w->type == QWEN4_GGML_Q8_0 && w->buf != NULL && (w->cols & 31) == 0) {
        *out_qtype = QWEN4_GGML_Q8_0;
        *out_wmode = 2;
        return 1;
    }
    return 0;
}

static PmStatus encode_linear_raw(Qwen4Session *s, PmBatch b, const Q4GpuWeight *w,
                                  PmBuffer x_buf, int64_t x_off,
                                  PmBuffer y_buf, int64_t y_off,
                                  int n_tok, int add) {
    if (!w->present || n_tok <= 0) return PM_ARGUMENT;
    const int rows = w->rows;
    const int cols = w->cols;
    const int64_t w_u16 = w->nbytes / 2;
    const int64_t x_cnt = (int64_t)n_tok * (int64_t)cols;
    const int64_t y_cnt = (int64_t)n_tok * (int64_t)rows;

    if (n_tok >= 9 && !q4_fewrow_mma_killswitch_off() && s->kernels[K_MMA_FEWROW] != NULL && s->dummy_buf != NULL) {
        int mma_qt = 0, mma_wm = 0;
        if (q4_weight_mma_qtype_and_wmode(w, &mma_qt, &mma_wm)) {
            const int has_m5_to = (!s->m5_selftest_failed &&
                                   (s->m5_mode != 0 || (pm_is_m4() && s->use_m4_verify_mm > 0))) ? 1 : 0;
            const int64_t env_rmax = q4_parse_mma_rows_max_env();
            if (mma_few_row_admit(has_m5_to != 0, env_rmax, (int64_t)mma_qt,
                                  (int64_t)rows, (int64_t)cols, (int64_t)n_tok)) {
                const int64_t r_tiles_f = (rows + 63) / 64;
                const int64_t t_tiles_f = (n_tok + 31) / 32;
                PmArg w16_arg = (mma_wm <= 2) ? arg_v16(w->buf, w->byte_off, w_u16) : arg_v16(s->dummy_buf, 0, 4);
                PmArg w32_arg = (mma_wm == 3) ? arg_v32(w->q4s4_buf, w->q4s4_byte_off, w->q4s4_nbytes / 4)
                              : ((mma_wm == 4) ? arg_v32(w->q6s4_buf, w->q6s4_byte_off, w->q6s4_nbytes / 4)
                              : ((mma_wm == 5) ? arg_v32(w->buf, w->byte_off, w->nbytes / 4)
                                               : arg_v32(s->dummy_buf, 0, 4)));
                PmArg ds16_arg = (mma_wm == 5) ? arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2)
                                               : arg_v16(s->dummy_buf, 0, 4);
                PmArg af[10] = {
                    arg_i(mma_wm), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(add ? 1 : 0),
                    w16_arg, w32_arg, ds16_arg,
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v32(y_buf, y_off, y_cnt)
                };
                s->ac07_mma_fewrow_launches++;
                return q4_launch(s, b, s->kernels[K_MMA_FEWROW], t_tiles_f * r_tiles_f, 128, 128, af, 10);
            }
            s->ac07_mul_mm_launches++;
        }
    }

    if (s->m5_mode && add == 0 && (cols & 31) == 0 && x_cnt <= (int64_t)s->prefill_chunk * 16384LL &&
        (w->type == QWEN4_INTERNAL_I4B || w->type == QWEN4_INTERNAL_Q8S)) {
        if (w->type == QWEN4_INTERNAL_Q8S && s->gguf.hp.n_layer > 0 &&
            w == &s->layers[s->gguf.hp.n_layer - 1].attn_v &&
            q4_prefill_use_hadamard_int8((coax_t_Q4PrefillProfile)s->prefill_profile, n_tok, s->in_decode_or_verify != 0) &&
            s->moe_swiglu_grp != NULL && x_buf != s->moe_swiglu_grp && y_buf != s->moe_swiglu_grp) {
            const int64_t w_cnt    = (int64_t)rows * (int64_t)cols;
            const int64_t w_blks   = w_cnt / 32;
            const int64_t w_ds_off = (w_cnt + 255LL) & ~255LL;
            const int64_t sw_cap_bytes = (int64_t)s->prefill_chunk * 8LL * (int64_t)s->gguf.hp.n_ff_exp * 4LL;
            if (w_ds_off + w_blks * 2LL <= sw_cap_bytes) {
                int64_t x_qs_off = 0, x_ds_off = 0, x_sum_off = 0;
                m5_scr_q8_region(s, 2, &x_qs_off, &x_ds_off, &x_sum_off);
                s->m5_reg2_src_buf = NULL;
                const int64_t x_blks = x_cnt / 32;
                pm_barrier(b);
                PmArg aqx[6] = {
                    arg_i(x_blks), arg_i(0),
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    arg_v32(s->m5_ro_dummy_buf, 0, 4)
                };
                PmArg aqw[5] = {
                    arg_i(w_blks),
                    arg_v8(w->buf, w->byte_off, w->nbytes),
                    arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                    arg_v8(s->moe_swiglu_grp, 0, w_cnt),
                    arg_v16(s->moe_swiglu_grp, w_ds_off, w_blks)
                };
                PmStatus hst = q4_launch(s, b, s->kernels[K_HADAMARD32_QUANT_Q8_1], (x_blks + 7) / 8, 256, 256, aqx, 6);
                if (hst == PM_OK) hst = q4_launch(s, b, s->kernels[K_HADAMARD32_Q8S_Q8S], (w_blks + 7) / 8, 256, 256, aqw, 5);
                if (hst != PM_OK) return hst;
                pm_barrier(b);
                int use_128_h = (n_tok >= 256) ? 1 : 0;
                int r_tiles_h = (rows + 63) / 64;
                int t_tiles_h = use_128_h ? ((n_tok + 127) / 128) : ((n_tok + 63) / 64);
                int ki_h = use_128_h ? K_M5_MM_Q8S_128 : K_M5_MM_Q8S_64;
                PmArg amh[8] = {
                    arg_i(rows), arg_i(cols), arg_i(n_tok),
                    arg_v8(s->moe_swiglu_grp, 0, w_cnt),
                    arg_v16(s->moe_swiglu_grp, w_ds_off, w_blks),
                    arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    arg_v32(y_buf, y_off, y_cnt)
                };
                hst = q4_launch(s, b, s->kernels[ki_h], (int64_t)t_tiles_h * r_tiles_h, 128, 128, amh, 8);
                if (hst == PM_OK) pm_barrier(b);
                return hst;
            }
        }
        int64_t x_qs_off = 0, x_ds_off = 0, x_sum_off = 0;
        int need_sum = (w->type == QWEN4_INTERNAL_I4B && w->m5_has_dmin) ? 1 : 0;
        PmStatus qst = encode_m5_quant_x(s, b, x_buf, x_off, n_tok, cols, need_sum, &x_qs_off, &x_ds_off, &x_sum_off);
        if (qst != PM_OK) return qst;
        int use_128 = (n_tok >= 256) ? 1 : 0;
        int use_64  = (n_tok >= 16) ? 1 : 0;
        int r_tiles = (rows + 63) / 64;
        int t_tiles = use_128 ? ((n_tok + 127) / 128) : (use_64 ? ((n_tok + 63) / 64) : ((n_tok + 7) / 8));
        int64_t x_blks = x_cnt / 32;
        const int use_sdot8 = (n_tok <= 8 && (w->byte_off & 3) == 0 && (x_qs_off & 3) == 0 &&
                               rows <= 512 && cols >= 2048 &&
                               !getenv("QWEN4_NO_M5_GEMM8_SDOT")) ? 1 : 0;
        if (w->type == QWEN4_INTERNAL_I4B) {
            if (use_sdot8) {
                PmArg am[11] = {
                    arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(w->m5_has_dmin),
                    arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                    arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                    w->m5_has_dmin ? arg_v16(w->mn_buf, w->mn_byte_off, w->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
                    arg_v32(s->x_bf16_scr, x_qs_off, x_cnt / 4),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    w->m5_has_dmin ? arg_v32(s->x_bf16_scr, x_sum_off, x_blks) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
                    arg_v32(y_buf, y_off, y_cnt)
                };
                return q4_launch(s, b, s->kernels[K_M5_GEMM8_I4B_1R4W], rows, 128, 128, am, 11);
            }
            int ki = use_128 ? K_M5_MM_I4B_128 : (use_64 ? K_M5_MM_I4B_64 : K_M5_MM_I4B_8);
            PmArg am[11] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(w->m5_has_dmin),
                arg_v8(w->buf, w->byte_off, w->nbytes),
                arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                w->m5_has_dmin ? arg_v16(w->mn_buf, w->mn_byte_off, w->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
                arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                w->m5_has_dmin ? arg_v32(s->x_bf16_scr, x_sum_off, x_blks) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
                arg_v32(y_buf, y_off, y_cnt)
            };
            return q4_launch(s, b, s->kernels[ki], (int64_t)t_tiles * r_tiles, 128, 128, am, 11);
        } else {
            if (use_sdot8) {
                PmArg am[8] = {
                    arg_i(rows), arg_i(cols), arg_i(n_tok),
                    arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                    arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                    arg_v32(s->x_bf16_scr, x_qs_off, x_cnt / 4),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    arg_v32(y_buf, y_off, y_cnt)
                };
                return q4_launch(s, b, s->kernels[K_M5_GEMM8_Q8S_1R4W], rows, 128, 128, am, 8);
            }
            int t_tiles_q8 = use_128 ? ((n_tok + 127) / 128) : (use_64 ? ((n_tok + 63) / 64) : ((n_tok + 7) / 8));
            int ki = use_128 ? K_M5_MM_Q8S_128 : (use_64 ? K_M5_MM_Q8S_64 : K_M5_MM_Q8S_8);
            PmArg am[8] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v8(w->buf, w->byte_off, w->nbytes),
                arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                arg_v32(y_buf, y_off, y_cnt)
            };
            return q4_launch(s, b, s->kernels[ki], (int64_t)t_tiles_q8 * r_tiles, 128, 128, am, 8);
        }
    }
    const int has_q4s4 = (w->q4s4_buf != NULL && (w->q4s4_byte_off & 15) == 0 && (cols & 255) == 0);
    const int has_q6s4 = (w->q6s4_buf != NULL && (w->q6s4_byte_off & 15) == 0 && (cols & 255) == 0);
    const int m4_vmm = (m4_verify_mm_tok(s, n_tok) && rows >= 1024);
    const int has_q8s4 = ((!has_active_metal_2d_lora(s, w) || w->buf == NULL) && w->q8s4_buf != NULL &&
                          (w->q8s4_byte_off & 15) == 0 && (cols & 255) == 0 &&
                          !m4_vmm);

    if (w->type == QWEN4_INTERNAL_Q8S && add == 0) {
        if (n_tok <= 8 && !has_q8s4 && !m4_vmm) {
            PmArg args[7] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                arg_v32(x_buf, x_off, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            return q4_launch(s, b, s->kernels[K_P2_Q8S], (rows + 1) / 2, 32, 128, args, 7);
        } else if (s->m5_selftest_failed && !has_q8s4) {
            for (int b0 = 0; b0 < n_tok; b0 += 8) {
                int tb = (b0 + 8 <= n_tok) ? 8 : (n_tok - b0);
                PmArg args[7] = {
                    arg_i(rows), arg_i(cols), arg_i(tb),
                    arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                    arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                    arg_v32(x_buf, x_off + (int64_t)b0 * cols * 4, (int64_t)tb * cols),
                    arg_v32(y_buf, y_off + (int64_t)b0 * rows * 4, (int64_t)tb * rows)
                };
                PmStatus st = q4_launch(s, b, s->kernels[K_P2_Q8S], (rows + 1) / 2, 32, 128, args, 7);
                if (st != PM_OK) return st;
            }
            return PM_OK;
        } else if (!s->m5_selftest_failed && (n_tok > 8 || m4_vmm || !has_q8s4)) {
            if (s->m5_tensorops_ok && (cols & 31) == 0 && n_tok <= s->prefill_chunk &&
                x_cnt <= (int64_t)s->prefill_chunk * 16384LL && s->x_f16_sf_scr != NULL) {
                PmStatus cst = encode_m5_f16_scaled_x(s, b, x_buf, x_off, n_tok, cols);
                if (cst != PM_OK) return cst;
                return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_Q8S, rows, cols, n_tok,
                                                w->buf, w->byte_off, w->nbytes / 4,
                                                w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2,
                                                x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0,
                                                y_buf, y_off);
            }
            int can_cache = ((x_buf == s->cur_x_buf || x_buf == s->hc_xn_buf) &&
                             x_off == 0 && x_cnt <= (int64_t)s->prefill_chunk * 16384);
            if (!can_cache || s->x_bf16_src_buf != x_buf || s->cur_x_bf16_ntok != n_tok) {
                PmArg ac[3] = {
                    arg_i(x_cnt),
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v16(s->x_bf16_scr, 0, x_cnt)
                };
                PmStatus st = pm_launch(b, s->kernels[K_F32_TO_BF16], (x_cnt + 1023) / 1024, 256, 256, ac, 3);
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->x_bf16_src_buf = can_cache ? x_buf : NULL;
                s->cur_x_bf16_ntok = can_cache ? n_tok : 0;
                s->cur_x_q8_ntok = 0;
            }
            const char *tm256_env = getenv("QWEN4_MM_TM256");
            const int allow_256 = (tm256_env && atoi(tm256_env) != 0);
            int use_256 = (allow_256 && n_tok >= 512 && rows >= 1024) ? 1 : 0;
            int use_128 = (!use_256 && n_tok >= 128 && rows >= 1024) ? 1 : 0;
            int use_64 = (!use_256 && !use_128 && n_tok >= 32) ? 1 : 0;
            int r_tiles = (rows + 63) / 64;
            int t_tiles = use_256 ? ((n_tok + 255) / 256)
                        : (use_128 ? ((n_tok + 127) / 128)
                        : (use_64 ? ((n_tok + 63) / 64) : ((n_tok + 15) / 16)));
            int ki = use_256 ? K_MM_Q8S_256 : (use_128 ? K_MM_Q8S_128 : (use_64 ? K_MM_Q8S : K_MM_Q8S_16));
            PmArg am[7] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            return pm_launch(b, s->kernels[ki],
                             (int64_t)t_tiles * r_tiles, 128, 128, am, 7);
        }
    }

    if (!s->m5_selftest_failed && pm_is_m4() && add == 0 && (cols & 255) == 0 &&
        x_cnt <= (int64_t)s->prefill_chunk * 16384 &&
        ((n_tok > 8 || m4_vmm) && (has_q4s4 || has_q6s4 || w->type == QWEN4_GGML_Q4_K || w->type == QWEN4_GGML_Q6_K))) {
        if (s->m5_tensorops_ok && n_tok <= s->prefill_chunk && s->x_f16_sf_scr != NULL) {
            PmStatus cst = encode_m5_f16_scaled_x(s, b, x_buf, x_off, n_tok, cols);
            if (cst != PM_OK) return cst;
            if (has_q4s4) {
                return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_Q4S4, rows, cols, n_tok,
                                                w->q4s4_buf, w->q4s4_byte_off, w->q4s4_nbytes / 4,
                                                NULL, 0, 0, x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0, y_buf, y_off);
            } else if (has_q6s4) {
                return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_Q6S4, rows, cols, n_tok,
                                                w->q6s4_buf, w->q6s4_byte_off, w->q6s4_nbytes / 4,
                                                NULL, 0, 0, x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0, y_buf, y_off);
            } else if (w->type == QWEN4_GGML_Q4_K) {
                return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_Q4_K, rows, cols, n_tok,
                                                w->buf, w->byte_off, w_u16,
                                                NULL, 0, 0, x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0, y_buf, y_off);
            } else if (w->type == QWEN4_GGML_Q6_K) {
                return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_Q6_K, rows, cols, n_tok,
                                                w->buf, w->byte_off, w_u16,
                                                NULL, 0, 0, x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0, y_buf, y_off);
            }
        }
        int can_cache = ((x_buf == s->cur_x_buf || x_buf == s->hc_xn_buf) && x_off == 0);
        if (!can_cache || s->x_bf16_src_buf != x_buf || s->cur_x_bf16_ntok != n_tok) {
            PmArg ac[3] = {
                arg_i(x_cnt),
                arg_v32(x_buf, x_off, x_cnt),
                arg_v16(s->x_bf16_scr, 0, x_cnt)
            };
            PmStatus st = pm_launch(b, s->kernels[K_F32_TO_BF16], (x_cnt + 1023) / 1024, 256, 256, ac, 3);
            if (st != PM_OK) return st;
            pm_barrier(b);
            s->x_bf16_src_buf = can_cache ? x_buf : NULL;
            s->cur_x_bf16_ntok = can_cache ? n_tok : 0;
            s->cur_x_q8_ntok = 0;
        }
        const char *tm256_env = getenv("QWEN4_MM_TM256");
        const int allow_256 = (tm256_env && atoi(tm256_env) != 0);
        int use_256 = (allow_256 && n_tok >= 512 && rows >= 1024);
        int use_128 = (!use_256 && n_tok >= 128 && rows >= 1024);
        int use_64 = (!use_256 && !use_128 && n_tok > 16);
        int r_tiles = (rows + 63) / 64;
        int t_tiles = use_256 ? ((n_tok + 255) / 256)
                    : (use_128 ? ((n_tok + 127) / 128)
                    : (use_64 ? ((n_tok + 63) / 64) : ((n_tok + 15) / 16)));
        if (has_q4s4) {
            PmArg am[6] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v32(w->q4s4_buf, w->q4s4_byte_off, w->q4s4_nbytes / 4),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            int ki = use_256 ? K_MM_Q4S4_256 : (use_128 ? K_MM_Q4S4_128 : (use_64 ? K_MM_Q4S4_64 : K_MM_Q4S4_16));
            return pm_launch(b, s->kernels[ki], (int64_t)t_tiles * r_tiles, 128, 128, am, 6);
        } else if (has_q6s4) {
            PmArg am[6] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v32(w->q6s4_buf, w->q6s4_byte_off, w->q6s4_nbytes / 4),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            int ki = use_256 ? K_MM_Q6S4_256 : (use_128 ? K_MM_Q6S4_128 : (use_64 ? K_MM_Q6S4_64 : K_MM_Q6S4_16));
            return pm_launch(b, s->kernels[ki], (int64_t)t_tiles * r_tiles, 128, 128, am, 6);
        } else if (w->type == QWEN4_GGML_Q4_K) {
            PmArg am[6] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v16(w->buf, w->byte_off, w_u16),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            int ki = (use_256 || use_128) ? K_MM_Q4K_128 : (use_64 ? K_MM_Q4K_64 : K_MM_Q4K_16);
            int tt_k = (use_256 || use_128) ? ((n_tok + 127) / 128) : t_tiles;
            return pm_launch(b, s->kernels[ki], (int64_t)tt_k * r_tiles, 128, 128, am, 6);
        } else if (w->type == QWEN4_GGML_Q6_K) {
            PmArg am[6] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v16(w->buf, w->byte_off, w_u16),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            int ki = (use_256 || use_128) ? K_MM_Q6K_128 : (use_64 ? K_MM_Q6K_64 : K_MM_Q6K_16);
            int tt_k = (use_256 || use_128) ? ((n_tok + 127) / 128) : t_tiles;
            return pm_launch(b, s->kernels[ki], (int64_t)tt_k * r_tiles, 128, 128, am, 6);
        } else {
            int r_t16 = (rows + 63) / 64;
            int t_t16 = (n_tok + 15) / 16;
            PmArg am[6] = {
                arg_i(rows), arg_i(cols), arg_i(n_tok),
                arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                arg_v16(s->x_bf16_scr, 0, x_cnt),
                arg_v32(y_buf, y_off, y_cnt)
            };
            return pm_launch(b, s->kernels[K_MM_BF16_X16_16],
                             (int64_t)t_t16 * r_t16, 128, 128, am, 6);
        }
    }

    if (n_tok <= 8 || (s->m5_selftest_failed && w->type == QWEN4_GGML_BF16)) {
        if ((cols & 255) == 0 &&
            (has_q4s4 || has_q6s4 || has_q8s4 || w->type == QWEN4_GGML_Q4_K || w->type == QWEN4_GGML_Q6_K ||
             (w->type == QWEN4_GGML_BF16 && (w->byte_off & 3) == 0 && (w->nbytes & 3) == 0) ||
             (w->type == QWEN4_GGML_F32 && (w->byte_off & 3) == 0 && (w->nbytes & 3) == 0))) {
            PmBuffer q8_qs = NULL, q8_dm = NULL;
            int q8_is_16 = 0;
            int q4k_u32_ok = (!has_q4s4 && w->type == QWEN4_GGML_Q4_K && w->buf != NULL && (w->byte_off & 15) == 0 && (w->nbytes & 15) == 0);
            int use_p4 = (((rows < 2048 && !has_q4s4 && !has_q6s4 && !has_q8s4) || rows < 512 || (rows & 15) != 0) && w->type != QWEN4_GGML_F32);
            int q6s4_q8_ok = (has_q6s4 && !use_p4);
            if (has_q4s4 || has_q8s4 || q6s4_q8_ok) {
                if (x_off == 0 && x_buf == s->cur_x_buf && s->cur_x_q8_ntok == n_tok) {
                    q8_qs = s->cur_x_qs; q8_dm = s->cur_x_dm; q8_is_16 = s->cur_x_q8_is_16;
                } else if (x_off == 0 && x_buf == s->gdn_gated && s->gdn_q8_ntok == n_tok) {
                    q8_qs = s->gdn_q8_qs; q8_dm = s->gdn_q8_dm;
                } else if (x_off == 0 && x_buf == s->attn_cur_buf && s->attn_q8_ntok == n_tok) {
                    q8_qs = s->attn_q8_qs; q8_dm = s->attn_q8_dm;
                } else if (x_off == 0 && x_buf == s->shexp_swiglu && s->shexp_q8_ntok == n_tok) {
                    q8_qs = s->shexp_q8_qs; q8_dm = s->shexp_q8_dm; q8_is_16 = 1;
                } else if (x_off == 0 && x_buf == s->ple_emb_buf && s->ple_q8_ntok == n_tok) {
                    q8_qs = s->ple_q8_qs; q8_dm = s->ple_q8_dm;
                } else {
                    PmStatus qst = encode_quantize_q8_1(s, b, x_buf, x_off, x_cnt, s->tmp_q8_qs, s->tmp_q8_dm);
                    if (qst != PM_OK) return qst;
                    pm_barrier(b);
                    q8_qs = s->tmp_q8_qs; q8_dm = s->tmp_q8_dm;
                }
            }
            int items_p = use_p4 ? ((rows + 3) / 4) : ((rows + 15) / 16);
            int step_b = (has_q4s4 || has_q8s4 || q6s4_q8_ok) ? 8 : ((has_q6s4 || q4k_u32_ok || w->type == QWEN4_GGML_Q6_K || w->type == QWEN4_GGML_BF16) ? 5 : 4);
            int blks32 = cols / 32;
            int dm_str = q8_is_16 ? (cols / 16) : blks32;
            int add_q8 = q8_is_16 ? ((add ? 1 : 0) | 2) : (add ? 1 : 0);
            for (int b0 = 0; b0 < n_tok; b0 += step_b) {
                int tb = (b0 + step_b <= n_tok) ? step_b : (n_tok - b0);
                int64_t xb_off = x_off + (int64_t)b0 * (int64_t)cols * 4;
                int64_t yb_off = y_off + (int64_t)b0 * (int64_t)rows * 4;
                int64_t xb_cnt = (int64_t)tb * (int64_t)cols;
                int64_t yb_cnt = (int64_t)tb * (int64_t)rows;
                PmStatus st;
                int64_t p16_items = (tb <= 2) ? ((rows + 15) / 16) : ((tb <= 4) ? ((rows + 7) / 8) : ((rows + 3) / 4));
                if (has_q4s4) {
                    int ki = use_p4 ? K_P4_Q4S4_Q8 : K_P16_Q4S4_Q8;
                    int64_t launch_p = use_p4 ? ((int64_t)items_p * ((tb + 1) / 2)) : p16_items;
                    PmArg args[8] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add_q8),
                        arg_v32(w->q4s4_buf, w->q4s4_byte_off, w->q4s4_nbytes / 4),
                        arg_v32(q8_qs, (int64_t)b0 * blks32 * 32, (int64_t)tb * blks32 * 8),
                        arg_v32(q8_dm, (int64_t)b0 * dm_str * 4,  (int64_t)tb * dm_str),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], launch_p, 128, 128, args, 8);
                } else if (q4k_u32_ok) {
                    int ki = use_p4 ? K_P4_Q4K_U32 : K_P16_Q4K_U32;
                    PmArg args[7] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add),
                        arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                        arg_v32(x_buf, xb_off, xb_cnt),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], items_p, 128, 128, args, 7);
                } else if (has_q8s4) {
                    int ki = use_p4 ? K_P4_Q8S4_Q8 : K_P16_Q8S4_Q8;
                    int64_t launch_p = use_p4 ? ((int64_t)items_p * ((tb + 1) / 2)) : p16_items;
                    PmArg args[8] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add_q8),
                        arg_v32(w->q8s4_buf, w->q8s4_byte_off, w->q8s4_nbytes / 4),
                        arg_v32(q8_qs, (int64_t)b0 * blks32 * 32, (int64_t)tb * blks32 * 8),
                        arg_v32(q8_dm, (int64_t)b0 * dm_str * 4,  (int64_t)tb * dm_str),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], launch_p, 128, 128, args, 8);
                } else if (q6s4_q8_ok) {
                    PmArg args[8] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add_q8),
                        arg_v32(w->q6s4_buf, w->q6s4_byte_off, w->q6s4_nbytes / 4),
                        arg_v32(q8_qs, (int64_t)b0 * blks32 * 32, (int64_t)tb * blks32 * 8),
                        arg_v32(q8_dm, (int64_t)b0 * dm_str * 4,  (int64_t)tb * dm_str),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[K_P16_Q6S4_Q8], p16_items, 128, 128, args, 8);
                } else if (has_q6s4) {
                    int ki = use_p4 ? K_P4_Q6S4 : K_P16_Q6S4;
                    PmArg args[7] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add),
                        arg_v32(w->q6s4_buf, w->q6s4_byte_off, w->q6s4_nbytes / 4),
                        arg_v32(x_buf, xb_off, xb_cnt),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], items_p, 128, 128, args, 7);
                } else if (w->type == QWEN4_GGML_Q6_K) {
                    int ki = use_p4 ? K_P4_Q6K_V2 : K_P16_Q6K_V2;
                    PmArg args[7] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add),
                        arg_v16(w->buf, w->byte_off, w_u16),
                        arg_v32(x_buf, xb_off, xb_cnt),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], items_p, 128, 128, args, 7);
                } else if (w->type == QWEN4_GGML_Q4_K) {
                    int ki = use_p4 ? K_P4_Q4K : K_P16_Q4K;
                    PmArg args[7] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add),
                        arg_v16(w->buf, w->byte_off, w_u16),
                        arg_v32(x_buf, xb_off, xb_cnt),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], items_p, 128, 128, args, 7);
                } else {
                    int ki = (w->type == QWEN4_GGML_BF16) ? (use_p4 ? K_P4_BF16_V2 : K_P16_BF16_V2) : K_P16_F32;
                    PmArg args[7] = {
                        arg_i(rows), arg_i(cols), arg_i(tb), arg_i(add),
                        arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                        arg_v32(x_buf, xb_off, xb_cnt),
                        arg_v32(y_buf, yb_off, yb_cnt)
                    };
                    st = q4_launch(s, b, s->kernels[ki], items_p, 128, 128, args, 7);
                }
                if (st != PM_OK) return st;
            }
            return PM_OK;
        }
        int items = (rows + 7) / 8;
        PmArg args[9] = {
            arg_i(w->type), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(add),
            arg_v16(w->buf, w->byte_off, w_u16),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(x_buf, x_off, x_cnt),
            arg_v32(y_buf, y_off, y_cnt)
        };
        return q4_launch(s, b, s->kernels[K_MV_ANY], items, 128, 128, args, 9);
    }

    if (!s->m5_selftest_failed && w->type == QWEN4_GGML_BF16 && add == 0 && ((w->byte_off & 3) == 0)) {
        if (s->m5_mode && rows >= 512 && cols >= 512 && (cols & 31) == 0 &&
            q4_prefill_use_hadamard_int8((coax_t_Q4PrefillProfile)s->prefill_profile, n_tok, s->in_decode_or_verify != 0) &&
            x_cnt <= (int64_t)s->prefill_chunk * 16384LL &&
            s->moe_swiglu_grp != NULL && x_buf != s->moe_swiglu_grp && y_buf != s->moe_swiglu_grp) {
            const int64_t w_cnt  = (int64_t)rows * (int64_t)cols;
            const int64_t w_blks = w_cnt / 32;
            const int64_t w_ds_off = (w_cnt + 255LL) & ~255LL;
            const int64_t sw_cap_bytes = (int64_t)s->prefill_chunk * 8LL * (int64_t)s->gguf.hp.n_ff_exp * 4LL;
            if (w_ds_off + w_blks * 2LL <= sw_cap_bytes) {
                int64_t x_qs_off = 0, x_ds_off = 0, x_sum_off = 0;
                m5_scr_q8_region(s, 2, &x_qs_off, &x_ds_off, &x_sum_off);
                s->m5_reg2_src_buf = NULL;
                const int64_t x_blks = x_cnt / 32;
                PmArg aqx[6] = {
                    arg_i(x_blks), arg_i(0),
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    arg_v32(s->m5_ro_dummy_buf, 0, 4)
                };
                PmArg aqw[4] = {
                    arg_i(w_blks),
                    arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                    arg_v8(s->moe_swiglu_grp, 0, w_cnt),
                    arg_v16(s->moe_swiglu_grp, w_ds_off, w_blks)
                };
                PmStatus st = q4_launch(s, b, s->kernels[K_HADAMARD32_QUANT_Q8_1], (x_blks + 7) / 8, 256, 256, aqx, 6);
                if (st == PM_OK) st = q4_launch(s, b, s->kernels[K_HADAMARD32_BF16_Q8S], (w_blks + 7) / 8, 256, 256, aqw, 4);
                if (st != PM_OK) return st;
                pm_barrier(b);
                int use_128 = (n_tok >= 256) ? 1 : 0;
                int r_tiles = (rows + 63) / 64;
                int t_tiles = use_128 ? ((n_tok + 127) / 128) : ((n_tok + 63) / 64);
                int ki = use_128 ? K_M5_MM_Q8S_128 : K_M5_MM_Q8S_64;
                PmArg am[8] = {
                    arg_i(rows), arg_i(cols), arg_i(n_tok),
                    arg_v8(s->moe_swiglu_grp, 0, w_cnt),
                    arg_v16(s->moe_swiglu_grp, w_ds_off, w_blks),
                    arg_v8(s->x_bf16_scr, x_qs_off, x_cnt),
                    arg_v16(s->x_bf16_scr, x_ds_off, x_blks),
                    arg_v32(y_buf, y_off, y_cnt)
                };
                return q4_launch(s, b, s->kernels[ki], (int64_t)t_tiles * r_tiles, 128, 128, am, 8);
            }
        }
        if (s->m5_tensorops_ok && (cols & 31) == 0 && n_tok <= s->prefill_chunk &&
            x_cnt <= (int64_t)s->prefill_chunk * 16384LL && s->x_f16_sf_scr != NULL) {
            PmStatus cst = encode_m5_f16_scaled_x(s, b, x_buf, x_off, n_tok, cols);
            if (cst != PM_OK) return cst;
            return pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_BF16, rows, cols, n_tok,
                                            w->buf, w->byte_off, w->nbytes / 4,
                                            NULL, 0, 0, x_buf, x_off, s->x_bf16_scr, 0, s->x_f16_sf_scr, 0,
                                            y_buf, y_off);
        }
        int r_tiles = (rows + 127) / 128;
        int t_tiles = (n_tok + 63) / 64;
        PmArg args[6] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok),
            arg_v32(w->buf, w->byte_off, w->nbytes / 4),
            arg_v32(x_buf, x_off, x_cnt),
            arg_v32(y_buf, y_off, y_cnt)
        };
        return pm_launch(b, s->kernels[K_MM_BF16], (int64_t)t_tiles * r_tiles, 256, 256, args, 6);
    }

    int r_tiles = (rows + 31) / 32;
    int t_tiles = (n_tok + 63) / 64;
    if (w->type == QWEN4_GGML_Q4_K || w->type == QWEN4_GGML_Q6_K) {
        PmArg args[8] = {
            arg_i(w->type), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(add),
            arg_v16(w->buf, w->byte_off, w_u16),
            arg_v32(x_buf, x_off, x_cnt),
            arg_v32(y_buf, y_off, y_cnt)
        };
        return pm_launch(b, s->kernels[K_MMA_Q46], (int64_t)t_tiles * r_tiles, 128, 128, args, 8);
    } else {
        PmArg args[9] = {
            arg_i(w->type), arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(add),
            arg_v16(w->buf, w->byte_off, w_u16),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(x_buf, x_off, x_cnt),
            arg_v32(y_buf, y_off, y_cnt)
        };
        return pm_launch(b, s->kernels[K_MMA_ANY], (int64_t)t_tiles * r_tiles, 128, 128, args, 9);
    }
}

typedef struct {
    int bind_idx;
    PmBuffer y_buf;
    int64_t y_off;
} Q4LoraPendingB;

static inline int64_t lora_b_bf16_items(int out_dim, int rank_pad) {
    return (rank_pad <= 32) ? ((int64_t)(out_dim + 7) / 8) : ((int64_t)(out_dim + 3) / 4);
}

static PmStatus encode_lora_flush_b(Qwen4Session *s, PmBatch b, int n_tok,
                                    const Q4LoraPendingB *pend, int n_pend) {
    if (n_pend <= 0) return PM_OK;
    const Q4MetalLoraBind *binds = (const Q4MetalLoraBind *)s->lora_binds;
    pm_barrier(b);
    for (int k = 0; k < n_pend; k++) {
        const Q4MetalLoraBind *bd = &binds[pend[k].bind_idx];
        const int64_t r_cnt = (int64_t)n_tok * (int64_t)bd->rank_pad;
        const int64_t y_cnt = (int64_t)n_tok * (int64_t)bd->out_dim;
        PmArg ab[6] = {
            arg_i(bd->out_dim), arg_i(bd->rank_pad), arg_i(n_tok),
            arg_v32(bd->w_b.buf, bd->w_b.byte_off, bd->w_b.nbytes / 4),
            arg_v32(s->lora_r_buf, bd->r_slot_off, r_cnt),
            arg_v32(pend[k].y_buf, pend[k].y_off, y_cnt)
        };
        PmStatus st = q4_launch(s, b, s->kernels[K_LORA_B_BF16], lora_b_bf16_items(bd->out_dim, bd->rank_pad), 128, 128, ab, 6);
        if (st != PM_OK) return st;
    }
    return PM_OK;
}

static PmStatus encode_linear_defer_b(Qwen4Session *s, PmBatch b, const Q4GpuWeight *w,
                                      PmBuffer x_buf, int64_t x_off,
                                      PmBuffer y_buf, int64_t y_off,
                                      int n_tok, int add,
                                      Q4LoraPendingB *pend, int *n_pend, int max_pend) {
    PmStatus st = encode_linear_raw(s, b, w, x_buf, x_off, y_buf, y_off, n_tok, add);
    if (st != PM_OK || s->n_lora_binds <= 0 || s->lora_in_dispatch || !s->lora_r_buf) return st;

    const Q4MetalLoraBind *binds = (const Q4MetalLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if (binds[i].target && binds[i].target->buf == w->buf && binds[i].target->byte_off == w->byte_off && binds[i].ndims == 2 && !binds[i].is_zero) {
            s->lora_in_dispatch = 1;
            const int use_fast_bf16 = (binds[i].w_a.type == QWEN4_GGML_BF16 &&
                                       binds[i].w_b.type == QWEN4_GGML_BF16 &&
                                       (binds[i].rank_pad & 3) == 0 &&
                                       (binds[i].in_dim & 1) == 0 &&
                                       s->kernels[K_LORA_A_BF16] != NULL &&
                                       s->kernels[K_LORA_B_BF16] != NULL);
            if (use_fast_bf16 && n_tok <= 8) {
                /* Fast single-launch BF16 LoRA A + B using per-bind disjoint r_slot_off:
                   w_a runs concurrently with base w (no pre-barrier unless in-place).
                   When caller supplies a pending list (disjoint y_bufs across concurrent projections),
                   defer K_LORA_B_BF16 so all base + LoRA_A run in Wave 1 with 1 shared barrier! */
                const int64_t r_off = binds[i].r_slot_off;
                const int64_t r_cnt = (int64_t)n_tok * (int64_t)binds[i].rank_pad;
                const int64_t x_cnt = (int64_t)n_tok * (int64_t)binds[i].in_dim;
                const int64_t y_cnt = (int64_t)n_tok * (int64_t)binds[i].out_dim;
                if (x_buf == y_buf) pm_barrier(b);
                PmArg aa[6] = {
                    arg_i(binds[i].rank_pad), arg_i(binds[i].in_dim), arg_i(n_tok),
                    arg_v32(binds[i].w_a.buf, binds[i].w_a.byte_off, binds[i].w_a.nbytes / 4),
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v32(s->lora_r_buf, r_off, r_cnt)
                };
                st = q4_launch(s, b, s->kernels[K_LORA_A_BF16], (int64_t)(binds[i].rank_pad / 4) * (int64_t)n_tok, 128, 128, aa, 6);
                if (st == PM_OK) {
                    if (pend && n_pend && *n_pend < max_pend && x_buf != y_buf) {
                        pend[*n_pend].bind_idx = i;
                        pend[*n_pend].y_buf = y_buf;
                        pend[*n_pend].y_off = y_off;
                        (*n_pend)++;
                    } else {
                        pm_barrier(b);
                        PmArg ab[6] = {
                            arg_i(binds[i].out_dim), arg_i(binds[i].rank_pad), arg_i(n_tok),
                            arg_v32(binds[i].w_b.buf, binds[i].w_b.byte_off, binds[i].w_b.nbytes / 4),
                            arg_v32(s->lora_r_buf, r_off, r_cnt),
                            arg_v32(y_buf, y_off, y_cnt)
                        };
                        st = q4_launch(s, b, s->kernels[K_LORA_B_BF16], lora_b_bf16_items(binds[i].out_dim, binds[i].rank_pad), 128, 128, ab, 6);
                    }
                }
            } else if (use_fast_bf16) {
                /* Prefill (n_tok > 8): fast BF16 LoRA A + B without falling back to scalar K_MMA_ANY. */
                const int64_t r_cnt = (int64_t)n_tok * (int64_t)binds[i].rank_pad;
                const int64_t x_cnt = (int64_t)n_tok * (int64_t)binds[i].in_dim;
                const int64_t y_cnt = (int64_t)n_tok * (int64_t)binds[i].out_dim;
                if (x_buf == y_buf) pm_barrier(b);
                PmArg aa[6] = {
                    arg_i(binds[i].rank_pad), arg_i(binds[i].in_dim), arg_i(n_tok),
                    arg_v32(binds[i].w_a.buf, binds[i].w_a.byte_off, binds[i].w_a.nbytes / 4),
                    arg_v32(x_buf, x_off, x_cnt),
                    arg_v32(s->lora_r_buf, 0, r_cnt)
                };
                st = pm_launch(b, s->kernels[K_LORA_A_BF16], (int64_t)(binds[i].rank_pad / 4) * (int64_t)n_tok, 128, 128, aa, 6);
                if (st == PM_OK) {
                    pm_barrier(b);
                    PmArg ab[6] = {
                        arg_i(binds[i].out_dim), arg_i(binds[i].rank_pad), arg_i(n_tok),
                        arg_v32(binds[i].w_b.buf, binds[i].w_b.byte_off, binds[i].w_b.nbytes / 4),
                        arg_v32(s->lora_r_buf, 0, r_cnt),
                        arg_v32(y_buf, y_off, y_cnt)
                    };
                    st = pm_launch(b, s->kernels[K_LORA_B_BF16], lora_b_bf16_items(binds[i].out_dim, binds[i].rank_pad), 128, 128, ab, 6);
                    if (st == PM_OK) pm_barrier(b);
                }
            } else {
                if (x_buf == y_buf) pm_barrier(b);
                st = encode_linear_raw(s, b, &binds[i].w_a, x_buf, x_off, s->lora_r_buf, 0, n_tok, 0);
                if (st == PM_OK) {
                    pm_barrier(b);
                    st = encode_linear_raw(s, b, &binds[i].w_b, s->lora_r_buf, 0, y_buf, y_off, n_tok, 1);
                    if (st == PM_OK) pm_barrier(b);
                }
            }
            s->lora_in_dispatch = 0;
            break;
        }
    }
    return st;
}

static PmStatus encode_linear(Qwen4Session *s, PmBatch b, const Q4GpuWeight *w,
                              PmBuffer x_buf, int64_t x_off,
                              PmBuffer y_buf, int64_t y_off,
                              int n_tok, int add) {
    return encode_linear_defer_b(s, b, w, x_buf, x_off, y_buf, y_off, n_tok, add, NULL, NULL, 0);
}

static PmStatus encode_hc_mix(Qwen4Session *s, PmBatch b, int n_tok,
                              PmBuffer res_hc_buf, int64_t res_hc_off,
                              const Q4F32Vec *w_norm,
                              const Q4GpuWeight *w_down_inject,
                              const Q4GpuWeight *w_down,
                              const Q4GpuWeight *w_inject,
                              const Q4GpuWeight *w_up,
                              int has_inject,
                              int apply_prev_combine,
                              int norm_already_done,
                              PmBuffer mixed_out, int64_t mixed_off) {
    const int dim = (int)s->gguf.hp.n_embd;
    const int hc = (int)s->gguf.hp.hc_count;
    const int hc_dim = dim * hc;
    const int lowrank = (int)s->gguf.hp.hc_lowrank;
    const float eps = s->gguf.hp.rms_eps;
    const int skip_q8 = s->skip_next_hc_q8;
    s->skip_next_hc_q8 = 0;
    PmStatus st;
    if (mixed_out == s->cur_x_buf) {
        if (s->x_bf16_src_buf == s->cur_x_buf) s->cur_x_bf16_ntok = 0;
        s->cur_x_q8_ntok = 0;
    }

    int in_stride = lowrank;
    int split_inj = 0;
    PmBuffer gate_in  = s->hc_inj_buf;
    PmBuffer gate_out = (has_inject && s->hc_inj_a_buf && s->hc_inj_b_buf)
                      ? ((gate_in == s->hc_inj_a_buf) ? s->hc_inj_b_buf : s->hc_inj_a_buf)
                      : gate_in;
    const int hc_q8s4_lim = m4_hc_q8s4_lim(s);
    const int hc_mv_lim = (m4_verify_mm_tok(s, n_tok)) ? 1 : 8;
    const Q4GpuWeight *w_dn_q8 = (has_inject && w_down_inject && w_down_inject->present) ? w_down_inject : w_down;
    const int hc_no_lora = (!has_active_metal_2d_lora(s, w_dn_q8) &&
                            !has_active_metal_2d_lora(s, w_down) &&
                            !has_active_metal_2d_lora(s, w_inject) &&
                            !has_active_metal_2d_lora(s, w_up));
    int fast_q8s4 = (hc_no_lora && n_tok <= hc_q8s4_lim && dim == 2048 && lowrank == 256 && hc == 4 &&
                     w_dn_q8 && w_dn_q8->present && w_dn_q8->q8s4_buf != NULL && (w_dn_q8->q8s4_byte_off & 15) == 0 &&
                     !(has_inject && (!w_down_inject || !w_down_inject->present)) &&
                     w_up && w_up->present && w_up->q8s4_buf != NULL && (w_up->q8s4_byte_off & 15) == 0);
    int u_ready = (fast_q8s4 && w_norm && s->hc_u_q8_ntok == n_tok &&
                   s->hc_u_norm_off == w_norm->f32_off &&
                   res_hc_buf == s->res_hc_buf && res_hc_off == s->hc_u_res_off);
    s->hc_u_q8_ntok = 0;

    if (fast_q8s4 && (u_ready || !norm_already_done)) {
        const int64_t u_blks = (int64_t)n_tok * 256;
        const int64_t u_blks16 = (int64_t)n_tok * 512;
        if (!u_ready) {
            PmArg anq[10] = {
                arg_i(n_tok), arg_i(apply_prev_combine),
                arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * hc_dim),
                arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * hc_dim),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_HC_NORM_Q8], (int64_t)n_tok * 128, 128, 128, anq, 10);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }

        in_stride = has_inject ? (lowrank + hc) : lowrank;
        const int dn_flags = (has_inject ? 1 : 0) | 2;
        if (n_tok == 1) {
            PmArg ad1[10] = {
                arg_i(in_stride), arg_i(dn_flags), arg_f(eps),
                arg_v32(w_dn_q8->q8s4_buf, w_dn_q8->q8s4_byte_off, w_dn_q8->q8s4_nbytes / 4),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16),
                arg_v32(s->hc_ss_part, 0, 512),
                arg_v32(s->hc_inv_rms, 0, 4),
                arg_v32(s->hc_lo_inj_buf, 0, in_stride),
                arg_v32(gate_out, 0, hc)
            };
            st = q4_launch(s, b, s->kernels[K_HC_DOWN_SILU_Q8S4_1], (in_stride + 3) / 4, 128, 128, ad1, 10);
        } else {
            PmArg ad4[11] = {
                arg_i(n_tok), arg_i(in_stride), arg_i(dn_flags), arg_f(eps),
                arg_v32(w_dn_q8->q8s4_buf, w_dn_q8->q8s4_byte_off, w_dn_q8->q8s4_nbytes / 4),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_inv_rms, 0, (int64_t)n_tok * 4),
                arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
                arg_v32(gate_out, 0, (int64_t)n_tok * hc)
            };
            st = q4_launch(s, b, s->kernels[K_HC_DOWN_SILU_Q8S4], (int64_t)((in_stride + 3) / 4) * ((n_tok + 1) / 2), 128, 128, ad4, 11);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);

        const int emit_q8 = (!skip_q8 && mixed_out == s->cur_x_buf && mixed_off == 0) ? 1 : 0;
        const int up_flags = (has_inject ? 1 : 0) | (emit_q8 ? 4 : 0) | 8;
        const int64_t q8_blks = (int64_t)n_tok * (dim / 32);
        const int64_t q8_blks16 = (int64_t)n_tok * (dim / 16);
        if (n_tok == 1 && !emit_q8) {
            PmArg au0[9] = {
                arg_i(dim), arg_i(up_flags),
                arg_v32(s->hc_lo_inj_buf, 0, in_stride),
                arg_v32(s->hc_inj_sep_buf, 0, hc),
                arg_v32(w_up->q8s4_buf, w_up->q8s4_byte_off, w_up->q8s4_nbytes / 4),
                arg_v32(s->hc_u_buf, 0, hc_dim),
                arg_v32(s->hc_inv_rms, 0, 4),
                arg_v32(gate_out, 0, hc),
                arg_v32(mixed_out, mixed_off, dim)
            };
            st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_Q8S4_1], (dim + 15) / 16, 128, 128, au0, 9);
        } else if (n_tok == 1) {
            PmArg au1[11] = {
                arg_i(dim), arg_i(up_flags),
                arg_v32(s->hc_lo_inj_buf, 0, in_stride),
                arg_v32(s->hc_inj_sep_buf, 0, hc),
                arg_v32(w_up->q8s4_buf, w_up->q8s4_byte_off, w_up->q8s4_nbytes / 4),
                arg_v32(s->hc_u_buf, 0, hc_dim),
                arg_v32(s->hc_inv_rms, 0, 4),
                arg_v32(gate_out, 0, hc),
                arg_v32(mixed_out, mixed_off, dim),
                arg_v32(s->cur_x_qs, 0, q8_blks * 8),
                arg_v32(s->cur_x_dm, 0, q8_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_Q8S4_Q8_1], (dim + 15) / 16, 128, 128, au1, 11);
        } else {
            PmArg au4[13] = {
                arg_i(n_tok), arg_i(dim), arg_i(in_stride), arg_i(up_flags),
                arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
                arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
                arg_v32(w_up->q8s4_buf, w_up->q8s4_byte_off, w_up->q8s4_nbytes / 4),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * hc_dim),
                arg_v32(s->hc_inv_rms, 0, (int64_t)n_tok * 4),
                arg_v32(gate_out, 0, (int64_t)n_tok * hc),
                arg_v32(mixed_out, mixed_off, (int64_t)n_tok * dim),
                arg_v32(emit_q8 ? s->cur_x_qs : s->dummy_buf, 0, emit_q8 ? (q8_blks * 8) : 4),
                arg_v32(emit_q8 ? s->cur_x_dm : s->dummy_buf, 0, emit_q8 ? q8_blks16 : 4)
            };
            st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_Q8S4_Q8], (int64_t)((dim + 15) / 16) * ((n_tok + 1) / 2), 128, 128, au4, 13);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (has_inject) s->hc_inj_buf = gate_out;
        if (emit_q8) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 1; }
        return PM_OK;
    }

    int gate_already_done = 0;
    Q4GpuWeight w_dn_slice;
    memset(&w_dn_slice, 0, sizeof(w_dn_slice));
    const Q4GpuWeight *w_down_eff = w_down;
    const Q4GpuWeight *w_down_inj_eff = w_down_inject;

    if (!norm_already_done) {
        const int64_t xn_cnt = (int64_t)n_tok * hc_dim;
        int can_fuse_gate = (hc_no_lora && n_tok <= 8 && dim == 2048 && lowrank == 256 && hc == 4 &&
                             xn_cnt <= (int64_t)s->prefill_chunk * 8192LL && !getenv("QWEN4_NO_HC_GATE_FUSE")) ? 1 : 0;
        int w_mode = 0;
        const Q4GpuWeight *w_nx = NULL;
        int64_t nx_boff = 0, nx_ds_boff = 0;
        if (can_fuse_gate) {
            if (has_inject) {
                if (w_down_inject && w_down_inject->present && w_down_inject->rows == 260 && w_down_inject->cols == 8192) {
                    w_nx = w_down_inject;
                    w_dn_slice = *w_down_inject;
                    w_dn_slice.rows = 256;
                    w_dn_slice.nbytes = (w_down_inject->nbytes / 260) * 256;
                    w_dn_slice.ds_nbytes = (w_down_inject->ds_nbytes / 260) * 256;
                    w_dn_slice.mn_nbytes = (w_down_inject->mn_nbytes / 260) * 256;
                    w_dn_slice.q4s4_buf = NULL; w_dn_slice.q6s4_buf = NULL; w_dn_slice.q8s4_buf = NULL;
                    nx_boff = w_nx->byte_off + w_dn_slice.nbytes;
                    nx_ds_boff = w_nx->ds_byte_off + w_dn_slice.ds_nbytes;
                } else if (w_down && w_down->present && w_inject && w_inject->present && w_inject->rows == 4 && w_inject->cols == 8192) {
                    w_nx = w_inject;
                    w_dn_slice = *w_down;
                    nx_boff = w_nx->byte_off;
                    nx_ds_boff = w_nx->ds_byte_off;
                } else {
                    can_fuse_gate = 0;
                }
                if (can_fuse_gate && w_nx) {
                    if (w_nx->type == QWEN4_GGML_F32 && (nx_boff & 3) == 0) w_mode = 0;
                    else if (w_nx->type == QWEN4_GGML_BF16 && (nx_boff & 3) == 0) w_mode = 1;
                    else if (w_nx->type == QWEN4_INTERNAL_Q8S && (nx_boff & 15) == 0 && w_nx->ds_buf != NULL) w_mode = 2;
                    else if (w_nx->type == QWEN4_INTERNAL_I4B && !w_nx->m5_has_dmin && (nx_boff & 15) == 0 && w_nx->ds_buf != NULL) w_mode = 3;
                    else can_fuse_gate = 0;
                }
            } else if (w_down && w_down->present) {
                w_dn_slice = *w_down;
            } else {
                can_fuse_gate = 0;
            }
        }

        if (can_fuse_gate) {
            PmBuffer ro_dum = s->m5_ro_dummy_buf ? s->m5_ro_dummy_buf : s->dummy_buf;
            int has_nx = (has_inject && w_nx != NULL) ? 1 : 0;
            PmArg nx_f32_a = (has_nx && w_mode == 0) ? arg_v32(w_nx->buf, nx_boff, 32768) : arg_v32(ro_dum, 0, 4);
            PmArg nx_u32_a = (has_nx && w_mode == 1) ? arg_v32(w_nx->buf, nx_boff, 16384)
                           : ((has_nx && w_mode == 2) ? arg_v32(w_nx->buf, nx_boff, 8192)
                           : ((has_nx && w_mode == 3) ? arg_v32(w_nx->buf, nx_boff, 4096) : arg_v32(ro_dum, 0, 4)));
            PmArg nx_ds_a  = (has_nx && w_mode >= 2) ? arg_v16(w_nx->ds_buf, nx_ds_boff, 1024) : arg_v16(ro_dum, 0, 4);
            if (s->m5_mode) {
                int64_t qs_o = 0, ds_o = 0, sm_o = 0;
                m5_scr_q8_region(s, 1, &qs_o, &ds_o, &sm_o);
                int64_t nb = xn_cnt / 32;
                int fg = (apply_prev_combine ? 3 : 0) | (has_nx << 2) | 8 | (w_mode << 5);
                if (n_tok <= 8 && s->m5_decode_tgs >= 128 && !getenv("QWEN4_NO_M5_HC128")) {
                    PmArg ag128[18] = {
                        arg_i(n_tok), arg_i(fg), arg_i(0), arg_f(eps),
                        arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                        arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                        arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                        arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                        nx_f32_a, nx_u32_a, nx_ds_a,
                        arg_v32(s->hc_xn_buf, 0, xn_cnt),
                        arg_v32(s->x_bf16_scr, qs_o, xn_cnt / 4),
                        arg_v16(s->x_bf16_scr, ds_o, nb),
                        arg_v32(s->x_bf16_scr, sm_o, nb),
                        arg_v32(s->m5_scr_f32_buf, 0, 4096),
                        arg_v32(s->m5_scr_u32_buf, 112, 4),
                        arg_v32(gate_out, 0, (int64_t)n_tok * hc)
                    };
                    st = q4_launch(s, b, s->kernels[K_M5_HC_COMB_NORM_GATE_T8_128], 128, 128, 128, ag128, 18);
                } else {
                    PmArg ag[20] = {
                        arg_i(n_tok), arg_i(fg), arg_i(0), arg_f(eps),
                        arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                        arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                        arg_v32(ro_dum, 0, 4), arg_v32(ro_dum, 0, 4), arg_v32(ro_dum, 0, 4),
                        arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                        arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                        nx_f32_a, nx_u32_a, nx_ds_a,
                        arg_v32(s->hc_xn_buf, 0, xn_cnt),
                        arg_v16(s->dummy_buf, 0, 4),
                        arg_v32(s->x_bf16_scr, qs_o, xn_cnt / 4),
                        arg_v16(s->x_bf16_scr, ds_o, nb),
                        arg_v32(s->x_bf16_scr, sm_o, nb),
                        arg_v32(gate_out, 0, (int64_t)n_tok * hc)
                    };
                    st = q4_launch(s, b, s->kernels[K_HC_COMB_NORM_GATE], n_tok, 256, 256, ag, 20);
                }
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->x_bf16_src_buf = s->hc_xn_buf;
                s->cur_x_bf16_ntok = n_tok;
            } else {
                const int emit_bf16 = (!s->m5_mode && !s->m5_tensorops_ok && !s->m5_selftest_failed && pm_is_m4() && (n_tok > 8 || m4_verify_mm_tok(s, n_tok)) && xn_cnt <= (int64_t)s->prefill_chunk * 16384) ? 1 : 0;
                int fg = (apply_prev_combine ? 3 : 0) | (has_nx << 2) | (emit_bf16 << 4) | (w_mode << 5);
                PmArg ag[20] = {
                    arg_i(n_tok), arg_i(fg), arg_i(0), arg_f(eps),
                    arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                    arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                    arg_v32(ro_dum, 0, 4), arg_v32(ro_dum, 0, 4), arg_v32(ro_dum, 0, 4),
                    arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                    arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                    nx_f32_a, nx_u32_a, nx_ds_a,
                    arg_v32(s->hc_xn_buf, 0, xn_cnt),
                    arg_v16(emit_bf16 ? s->x_bf16_scr : s->dummy_buf, 0, emit_bf16 ? xn_cnt : 4),
                    arg_v32(s->dummy_buf, 0, 4), arg_v16(s->dummy_buf, 0, 4), arg_v32(s->dummy_buf, 0, 4),
                    arg_v32(gate_out, 0, (int64_t)n_tok * hc)
                };
                st = q4_launch(s, b, s->kernels[K_HC_COMB_NORM_GATE], n_tok, 256, 256, ag, 20);
                if (st != PM_OK) return st;
                pm_barrier(b);
                if (emit_bf16) { s->x_bf16_src_buf = s->hc_xn_buf; s->cur_x_bf16_ntok = n_tok; }
            }
            gate_already_done = 1;
            w_down_eff = &w_dn_slice;
            w_down_inj_eff = NULL;
        } else if (s->m5_mode && hc == 4 && dim <= 2048 && (dim & 31) == 0 && xn_cnt <= (int64_t)s->prefill_chunk * 8192LL) {
            int64_t qs_o = 0, ds_o = 0, sm_o = 0;
            m5_scr_q8_region(s, 1, &qs_o, &ds_o, &sm_o);
            int64_t nb = xn_cnt / 32;
            if (n_tok >= 2 && n_tok <= 8 && dim == 2048 && s->m5_decode_tgs >= 128 && !getenv("QWEN4_NO_M5_HC128")) {
                PmArg anm128[14] = {
                    arg_i(n_tok), arg_i(apply_prev_combine), arg_i(1), arg_f(eps),
                    arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                    arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                    arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                    arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                    arg_v32(s->hc_xn_buf, 0, xn_cnt),
                    arg_v8(s->x_bf16_scr, qs_o, xn_cnt),
                    arg_v16(s->x_bf16_scr, ds_o, nb),
                    arg_v32(s->x_bf16_scr, sm_o, nb),
                    arg_v32(s->m5_scr_f32_buf, 0, 2048),
                    arg_v32(s->m5_scr_u32_buf, 80, 4)
                };
                st = q4_launch(s, b, s->kernels[K_M5_HC_COMB_NORM_T8_128], 128, 128, 128, anm128, 14);
            } else {
                PmArg anm[14] = {
                    arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(apply_prev_combine), arg_i(1), arg_f(eps),
                    arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                    arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                    arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                    arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                    arg_v32(s->hc_xn_buf, 0, xn_cnt),
                    arg_v8(s->x_bf16_scr, qs_o, xn_cnt),
                    arg_v16(s->x_bf16_scr, ds_o, nb),
                    arg_v32(s->x_bf16_scr, sm_o, nb)
                };
                st = q4_launch(s, b, s->kernels[K_M5_HC_COMB_NORM_Q8_1], (int64_t)n_tok * hc, 128, 128, anm, 14);
            }
            if (st != PM_OK) return st;
            pm_barrier(b);
            s->x_bf16_src_buf = s->hc_xn_buf;
            s->cur_x_bf16_ntok = n_tok;
        } else {
            const int emit_bf16 = (!s->m5_mode && !s->m5_tensorops_ok && !s->m5_selftest_failed && pm_is_m4() && (n_tok > 8 || m4_verify_mm_tok(s, n_tok)) && xn_cnt <= (int64_t)s->prefill_chunk * 16384) ? 1 : 0;
            PmArg a_norm[12] = {
                arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(apply_prev_combine), arg_i(emit_bf16), arg_f(eps),
                arg_v32(gate_in, 0, (int64_t)n_tok * hc),
                arg_v32(s->block_out_buf, 0, (int64_t)n_tok * dim),
                arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                arg_v32(s->f32_weights_buf, w_norm->f32_off, hc_dim),
                arg_v32(s->hc_xn_buf, 0, xn_cnt),
                arg_v16(emit_bf16 ? s->x_bf16_scr : s->dummy_buf, 0, emit_bf16 ? xn_cnt : 4)
            };
            st = q4_launch(s, b, s->kernels[K_HC_COMB_NORM], (int64_t)n_tok * hc, 256, 256, a_norm, 12);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (emit_bf16) { s->x_bf16_src_buf = s->hc_xn_buf; s->cur_x_bf16_ntok = n_tok; }
        }
    }

    const int has_inj_rest = gate_already_done ? 0 : (has_inject ? 1 : 0);
    const Q4GpuWeight *w_dn_q8_eff = (has_inj_rest && w_down_inj_eff && w_down_inj_eff->present) ? w_down_inj_eff : w_down_eff;
    int fast_q8s_pair = (!s->m5_mode && hc_no_lora && n_tok <= hc_mv_lim && lowrank == 256 && hc == 4 &&
                         w_dn_q8_eff && w_dn_q8_eff->present && w_dn_q8_eff->type == QWEN4_INTERNAL_Q8S &&
                         !(has_inj_rest && (!w_down_inj_eff || !w_down_inj_eff->present)) &&
                         w_up && w_up->present && w_up->type == QWEN4_INTERNAL_Q8S);
    if (fast_q8s_pair) {
        in_stride = has_inj_rest ? (lowrank + hc) : lowrank;
        PmArg a_dn[9] = {
            arg_i(n_tok), arg_i(in_stride), arg_i(hc_dim), arg_i(has_inj_rest),
            arg_v32(w_dn_q8_eff->buf, w_dn_q8_eff->byte_off, w_dn_q8_eff->nbytes / 4),
            arg_v16(w_dn_q8_eff->ds_buf, w_dn_q8_eff->ds_byte_off, w_dn_q8_eff->ds_nbytes / 2),
            arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
            arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
            arg_v32(gate_out, 0, (int64_t)n_tok * hc)
        };
        st = q4_launch(s, b, s->kernels[K_HC_DOWN_SILU_Q8S], in_stride, 128, 128, a_dn, 9);
        if (st != PM_OK) return st;
        pm_barrier(b);

        const int emit_q8 = (!skip_q8 && mixed_out == s->cur_x_buf && mixed_off == 0) ? 1 : 0;
        const int64_t q8_blks = (int64_t)n_tok * (dim / 32);
        PmArg a_up_q8[15] = {
            arg_i(n_tok), arg_i(dim), arg_i(in_stride), arg_i(has_inj_rest), arg_i(0), arg_i(emit_q8),
            arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
            arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
            arg_v32(w_up->buf, w_up->byte_off, w_up->nbytes / 4),
            arg_v16(w_up->ds_buf, w_up->ds_byte_off, w_up->ds_nbytes / 2),
            arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
            arg_v32(gate_out, 0, (int64_t)n_tok * hc),
            arg_v32(mixed_out, mixed_off, (int64_t)n_tok * dim),
            arg_v32(emit_q8 ? s->cur_x_qs : s->dummy_buf, 0, emit_q8 ? (q8_blks * 8) : 4),
            arg_v32(emit_q8 ? s->cur_x_dm : s->dummy_buf, 0, emit_q8 ? q8_blks : 4)
        };
        st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_Q8S_Q8], (dim + 31) / 32, 256, 256, a_up_q8, 15);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (has_inject) s->hc_inj_buf = gate_out;
        if (emit_q8) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 0; }
        return PM_OK;
    }

    if (has_inj_rest && w_down_inj_eff && w_down_inj_eff->present) {
        in_stride = lowrank + hc;
        st = encode_linear(s, b, w_down_inj_eff, s->hc_xn_buf, 0, s->hc_lo_inj_buf, 0, n_tok, 0);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, w_down_eff, s->hc_xn_buf, 0, s->hc_lo_inj_buf, 0, n_tok, 0);
        if (st != PM_OK) return st;
        if (has_inj_rest && w_inject && w_inject->present) {
            split_inj = 1;
            st = encode_linear(s, b, w_inject, s->hc_xn_buf, 0, s->hc_inj_sep_buf, 0, n_tok, 0);
            if (st != PM_OK) return st;
        }
    }
    pm_barrier(b);

    if (!s->m5_mode && !has_active_metal_2d_lora(s, w_up) && n_tok <= hc_mv_lim && lowrank == 256 && hc == 4 && w_up && w_up->present) {
        if (w_up->type == QWEN4_INTERNAL_Q8S) {
            const int emit_q8 = (!skip_q8 && mixed_out == s->cur_x_buf && mixed_off == 0) ? 1 : 0;
            const int64_t q8_blks = (int64_t)n_tok * (dim / 32);
            PmArg a_up_q8[15] = {
                arg_i(n_tok), arg_i(dim), arg_i(in_stride), arg_i(has_inj_rest), arg_i(split_inj), arg_i(emit_q8),
                arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
                arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
                arg_v32(w_up->buf, w_up->byte_off, w_up->nbytes / 4),
                arg_v16(w_up->ds_buf, w_up->ds_byte_off, w_up->ds_nbytes / 2),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
                arg_v32(gate_out, 0, (int64_t)n_tok * hc),
                arg_v32(mixed_out, mixed_off, (int64_t)n_tok * dim),
                arg_v32(emit_q8 ? s->cur_x_qs : s->dummy_buf, 0, emit_q8 ? (q8_blks * 8) : 4),
                arg_v32(emit_q8 ? s->cur_x_dm : s->dummy_buf, 0, emit_q8 ? q8_blks : 4)
            };
            st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_Q8S_Q8], (dim + 31) / 32, 256, 256, a_up_q8, 15);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (has_inject) s->hc_inj_buf = gate_out;
            if (emit_q8) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 0; }
            return PM_OK;
        } else if (n_tok <= 5 && w_up->type == QWEN4_GGML_BF16 && (w_up->byte_off & 3) == 0 && (w_up->nbytes & 3) == 0) {
            PmArg a_up_mix[11] = {
                arg_i(n_tok), arg_i(dim), arg_i(in_stride), arg_i(has_inj_rest), arg_i(split_inj),
                arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
                arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
                arg_v32(w_up->buf, w_up->byte_off, w_up->nbytes / 4),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
                arg_v32(gate_out, 0, (int64_t)n_tok * hc),
                arg_v32(mixed_out, mixed_off, (int64_t)n_tok * dim)
            };
            st = q4_launch(s, b, s->kernels[K_HC_UP_MIX_BF16_V2], (dim + 3) / 4, 128, 128, a_up_mix, 11);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (has_inject) s->hc_inj_buf = gate_out;
            return PM_OK;
        }
    }

    if (s->m5_mode && lowrank == 256 && (int64_t)n_tok * 256 <= (int64_t)s->prefill_chunk * 16384LL) {
        int64_t q2_qs = 0, q2_ds = 0, q2_sm = 0, qs_o = 0, ds_o = 0, sm_o = 0;
        m5_scr_q8_region(s, 2, &q2_qs, &q2_ds, &q2_sm);
        m5_scr_q8_region(s, 0, &qs_o, &ds_o, &sm_o);
        const int64_t mx_cnt_f = (int64_t)n_tok * dim, nb_f = mx_cnt_f / 32;
        const int emit_q8_f = (!skip_q8 && mixed_out == s->cur_x_buf && mixed_off == 0) ? 1 : 0;
        const int can_fuse_up = (dim == 2048 && hc == 4 && !has_active_metal_2d_lora(s, w_up) && w_up && w_up->present &&
                                 (w_up->type == QWEN4_INTERNAL_I4B || w_up->type == QWEN4_INTERNAL_Q8S) &&
                                 mx_cnt_f <= (int64_t)s->prefill_chunk * 2048LL);
        if (can_fuse_up && n_tok <= 8 && s->m5_decode_tgs >= 128) {
            int is_q8s = (w_up->type == QWEN4_INTERNAL_Q8S) ? 1 : 0;
            int has_mn = (!is_q8s && w_up->m5_has_dmin) ? 1 : 0;
            int fl = is_q8s | (has_mn << 1) | ((has_inj_rest ? 1 : 0) << 2) | ((split_inj ? 1 : 0) << 3) | (emit_q8_f << 4);
            PmArg af8[25] = {
                arg_i(n_tok), arg_i(in_stride), arg_i(fl), arg_i(0), arg_i(0), arg_i(-1),
                arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride), arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
                arg_v32(s->hc_lo_buf, 0, (int64_t)n_tok * 256), arg_v32(gate_out, 0, (int64_t)n_tok * hc),
                is_q8s ? arg_v8(s->m5_ro_dummy_buf, 0, 16) : arg_v8(w_up->buf, w_up->byte_off, w_up->nbytes),
                is_q8s ? arg_v8(w_up->buf, w_up->byte_off, w_up->nbytes) : arg_v8(s->m5_ro_dummy_buf, 0, 16),
                arg_v16(w_up->ds_buf, w_up->ds_byte_off, w_up->ds_nbytes / 2),
                has_mn ? arg_v16(w_up->mn_buf, w_up->mn_byte_off, w_up->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 8),
                arg_v8(s->x_bf16_scr, q2_qs, 32 * 2048), arg_v16(s->x_bf16_scr, q2_ds, 32 * 64), arg_v32(s->x_bf16_scr, q2_sm, 32 * 64),
                arg_v32(s->hc_gate_buf, 0, 32 * 2048), arg_v32(s->m5_scr_u32_buf, 64, 4),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim), arg_v32(mixed_out, mixed_off, mx_cnt_f),
                arg_v8(s->x_bf16_scr, qs_o, mx_cnt_f), arg_v16(s->x_bf16_scr, ds_o, nb_f), arg_v32(s->x_bf16_scr, sm_o, nb_f),
                arg_v16(s->dummy_buf, 0, 8)
            };
            st = q4_launch(s, b, s->kernels[K_M5_HC_UP_MIX_8], 128, 128, 128, af8, 25);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (has_inject) s->hc_inj_buf = gate_out;
            if (emit_q8_f) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 2; }
            return PM_OK;
        }
        int64_t lo_cnt = (int64_t)n_tok * 256, lo_blks = (int64_t)n_tok * 8;
        PmArg alo[13] = {
            arg_i(n_tok), arg_i(256), arg_i(hc), arg_i(in_stride), arg_i(has_inj_rest), arg_i(split_inj),
            arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
            arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
            arg_v32(s->hc_lo_buf, 0, lo_cnt),
            arg_v32(gate_out, 0, (int64_t)n_tok * hc),
            arg_v8(s->x_bf16_scr, q2_qs, lo_cnt),
            arg_v16(s->x_bf16_scr, q2_ds, lo_blks),
            arg_v32(s->x_bf16_scr, q2_sm, lo_blks)
        };
        st = q4_launch(s, b, s->kernels[K_M5_HC_LO_PREP_Q8_1], n_tok, 128, 128, alo, 13);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (can_fuse_up && n_tok >= 64 && ((n_tok + 63) / 64) * 64 <= s->prefill_chunk) {
            int is_q8s = (w_up->type == QWEN4_INTERNAL_Q8S) ? 1 : 0;
            int has_mn = (!is_q8s && w_up->m5_has_dmin) ? 1 : 0;
            int fl = is_q8s | (has_mn << 1) | (emit_q8_f << 4);
            int n_mt = (n_tok + 63) / 64;
            PmArg af64[20] = {
                arg_i(n_tok), arg_i(fl), arg_i(0), arg_i(0), arg_i(-1),
                is_q8s ? arg_v8(s->m5_ro_dummy_buf, 0, 16) : arg_v8(w_up->buf, w_up->byte_off, w_up->nbytes),
                is_q8s ? arg_v8(w_up->buf, w_up->byte_off, w_up->nbytes) : arg_v8(s->m5_ro_dummy_buf, 0, 16),
                arg_v16(w_up->ds_buf, w_up->ds_byte_off, w_up->ds_nbytes / 2),
                has_mn ? arg_v16(w_up->mn_buf, w_up->mn_byte_off, w_up->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 8),
                arg_v8(s->x_bf16_scr, q2_qs, lo_cnt), arg_v16(s->x_bf16_scr, q2_ds, lo_blks), arg_v32(s->x_bf16_scr, q2_sm, lo_blks),
                arg_v32(s->hc_gate_buf, 0, (int64_t)n_mt * 32 * 16384LL), arg_v32(s->m5_scr_u32_buf, 0, 4),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim), arg_v32(mixed_out, mixed_off, mx_cnt_f),
                arg_v8(s->x_bf16_scr, qs_o, mx_cnt_f), arg_v16(s->x_bf16_scr, ds_o, nb_f), arg_v32(s->x_bf16_scr, sm_o, nb_f),
                arg_v16(s->dummy_buf, 0, 8)
            };
            st = q4_launch(s, b, s->kernels[K_M5_HC_UP_MIX_64], (int64_t)n_mt * 32, 128, 128, af64, 20);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (has_inject) s->hc_inj_buf = gate_out;
            if (emit_q8_f) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 2; }
            return PM_OK;
        }
        s->m5_reg2_src_buf = s->hc_lo_buf;
        s->m5_reg2_ntok = n_tok;
        s->m5_reg2_cols = 256;
    } else {
        PmArg a_lo[10] = {
            arg_i(n_tok), arg_i(lowrank), arg_i(hc), arg_i(in_stride), arg_i(has_inj_rest), arg_i(split_inj),
            arg_v32(s->hc_lo_inj_buf, 0, (int64_t)n_tok * in_stride),
            arg_v32(s->hc_inj_sep_buf, 0, (int64_t)n_tok * hc),
            arg_v32(s->hc_lo_buf, 0, (int64_t)n_tok * lowrank),
            arg_v32(gate_out, 0, (int64_t)n_tok * hc)
        };
        st = q4_launch(s, b, s->kernels[K_HC_LO], n_tok, 256, 256, a_lo, 10);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }

    st = encode_linear(s, b, w_up, s->hc_lo_buf, 0, s->hc_gate_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    if (has_inject) s->hc_inj_buf = gate_out;

    const int64_t mx_cnt = (int64_t)n_tok * dim;
    if (s->m5_mode && (dim & 31) == 0 && dim <= 2048 && mx_cnt <= (int64_t)s->prefill_chunk * 2048LL) {
        const int emit_q8 = (!skip_q8 && mixed_out == s->cur_x_buf && mixed_off == 0) ? 1 : 0;
        int64_t qs_o = 0, ds_o = 0, sm_o = 0;
        m5_scr_q8_region(s, 0, &qs_o, &ds_o, &sm_o);
        int64_t nb = mx_cnt / 32;
        PmArg amx[14] = {
            arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(emit_q8), arg_i(0), arg_i(0), arg_i(-1),
            arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
            arg_v32(s->hc_gate_buf, 0, (int64_t)n_tok * hc_dim),
            arg_v32(mixed_out, mixed_off, mx_cnt),
            emit_q8 ? arg_v8(s->x_bf16_scr, qs_o, mx_cnt) : arg_v8(s->m5_ro_dummy_buf, 0, 4),
            emit_q8 ? arg_v16(s->x_bf16_scr, ds_o, nb)    : arg_v16(s->m5_ro_dummy_buf, 0, 4),
            emit_q8 ? arg_v32(s->x_bf16_scr, sm_o, nb)    : arg_v32(s->m5_ro_dummy_buf, 0, 4),
            arg_v16(s->dummy_buf, 0, 4)
        };
        st = q4_launch(s, b, s->kernels[K_M5_HC_MIX_RED_Q8_1], (int64_t)n_tok * ((dim + 255) / 256), 128, 128, amx, 14);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (emit_q8) { s->cur_x_q8_ntok = n_tok; s->cur_x_q8_is_16 = 2; }
        return PM_OK;
    }
    const int emit_mx_bf16 = (!s->m5_mode && !s->m5_tensorops_ok && !s->m5_selftest_failed && pm_is_m4() && (n_tok > 8 || m4_verify_mm_tok(s, n_tok)) && mixed_out == s->cur_x_buf && mixed_off == 0 &&
                              mx_cnt <= (int64_t)s->prefill_chunk * 16384) ? 1 : 0;
    PmArg a_mix[8] = {
        arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(emit_mx_bf16),
        arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim),
        arg_v32(s->hc_gate_buf, 0, (int64_t)n_tok * hc_dim),
        arg_v32(mixed_out, mixed_off, mx_cnt),
        arg_v16(emit_mx_bf16 ? s->x_bf16_scr : s->dummy_buf, 0, emit_mx_bf16 ? mx_cnt : 4)
    };
    st = q4_launch(s, b, s->kernels[K_HC_MIX], (int64_t)n_tok * ((dim + 255) / 256), 256, 256, a_mix, 8);
    if (st != PM_OK) return st;
    pm_barrier(b);
    if (emit_mx_bf16) { s->x_bf16_src_buf = s->cur_x_buf; s->cur_x_bf16_ntok = n_tok; }
    return PM_OK;
}

static int q4_qsa_fence_idx(const Qwen4Session *s, int qsa_slot) {
    return (s->load_fence_stride == 3) ? (qsa_slot * 3 + 2) : qsa_slot;
}

static int q4_is_qsa_fence_ready(const Qwen4Session *s, int qsa_slot) {
    if (!s || !s->load_fence_armed || !s->load_fence) return 1;
    if (qsa_slot < 0 || qsa_slot >= s->n_qsa_all) return 1;
    return psionic_layer_done_is_layer_ready(s->load_fence, q4_qsa_fence_idx(s, qsa_slot));
}

static PmStatus q4_wait_qsa_fence(Qwen4Session *s, int qsa_slot) {
    if (!s || !s->load_fence_armed || !s->load_fence) return PM_OK;
    if (qsa_slot < 0 || qsa_slot >= s->n_qsa_all) return PM_OK;
    if (psionic_layer_done_wait_layer(s->load_fence, q4_qsa_fence_idx(s, qsa_slot), 30000) != 0) {
        return PM_DEVICE;
    }
    return PM_OK;
}

static void q4_invalidate_poisoned_resident_kv(Qwen4Session *s);

static int q4_drain_load_fence(Qwen4Session *s) {
    if (!s) return 0;
    int rc = 0;
    if (s->g2_load_active) {
        (void)pthread_join(s->g2_load_thr, NULL);
        s->g2_load_active = 0;
    }
    if (s->l3_async_job) {
        if (psionic_l3_async_wait(s->l3_async_job) != PSIONIC_L3_OK) rc = -1;
        s->l3_async_job = NULL;
    }
    if (s->load_fence_armed && s->load_fence) {
        if (psionic_layer_done_wait_all(s->load_fence, 30000) != 0) rc = -1;
    }
    s->load_fence_armed = 0;
    if (rc != 0) {
        q4_invalidate_poisoned_resident_kv(s);
    }
    return rc;
}

static PmStatus encode_qsa_layer_kv_only(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                         int pos_base, int n_tok, PmBuffer mrope_buf, int64_t mrope_off) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    Q4QsaSlot *qs = &s->qsa[L->qsa_slot];
    const int n_head_kv = (int)hp->n_head_kv;
    const int s1 = (int)hp->rope_sections[1];
    const int s2 = (int)hp->rope_sections[2];
    const float theta = hp->rope_freq_base;
    const float eps = hp->rms_eps;
    PmStatus st;

    st = encode_linear(s, b, &L->attn_k, s->cur_x_buf, 0, s->attn_k_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    st = encode_linear(s, b, &L->attn_v, s->cur_x_buf, 0, s->attn_v_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    st = encode_linear(s, b, &L->indexer_k_proj, s->cur_x_buf, 0, s->idx_k_raw, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);

    st = q4_wait_qsa_fence(s, L->qsa_slot);
    if (st != PM_OK) return st;

    int64_t kv_cap_u16 = (int64_t)s->kv_cap_ctx * n_head_kv * (int64_t)q4_kv_head_u16(s->kv_mode);
    PmArg a_kv[17] = {
        arg_i(n_tok), arg_i(pos_base), arg_i(n_head_kv), arg_i(s->kv_mode),
        arg_i(s1), arg_i(s2), arg_f(theta), arg_f(eps),
        arg_v32(s->attn_k_buf, 0, (int64_t)n_tok * n_head_kv * 256),
        arg_v32(s->attn_v_buf, 0, (int64_t)n_tok * n_head_kv * 256),
        arg_v32(s->f32_weights_buf, L->attn_k_norm.f32_off, 256),
        arg_v32(s->idx_k_raw, 0, (int64_t)n_tok * 128),
        arg_v32(mrope_buf, mrope_off, (int64_t)n_tok * 3),
        arg_v16(qs->k_cache_bf16, 0, kv_cap_u16),
        arg_v16(qs->v_cache_bf16, 0, kv_cap_u16),
        arg_v32(qs->k_raw_ring, 0, 4096 * 128),
        arg_v32(qs->pos_ring, 0, 4096 * 3)
    };
    int64_t kv_tgs = ((int64_t)n_tok * (2 * n_head_kv + 4) + 3) / 4;
    st = q4_launch(s, b, s->kernels[K_QSA_KV_PREP], kv_tgs, 128, 128, a_kv, 17);
    if (st != PM_OK) return st;
    pm_barrier(b);

    int b_start = pos_base / 4;
    int b_end = (pos_base + n_tok) / 4;
    if (b_end > b_start) {
        int nb_pool = b_end - b_start;
        int64_t kp_cnt = (int64_t)s->kv_cap_blocks * 128;
        PmArg a_pool[12] = {
            arg_i(b_start), arg_i(nb_pool), arg_i(s1), arg_i(s2), arg_i(s->kpool_fp16), arg_f(theta), arg_f(eps),
            arg_v32(qs->k_raw_ring, 0, 4096 * 128),
            arg_v32(qs->pos_ring, 0, 4096 * 3),
            arg_v32(s->f32_weights_buf, L->indexer_k_norm.f32_off, 128),
            arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
            arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4)
        };
        q4_icb_note_patch(b, 0, Q4_PATCH_BLK4);
        st = q4_launch(s, b, s->kernels[K_QSA_POOL], nb_pool, 128, 128, a_pool, 12);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }
    return PM_OK;
}

static PmStatus encode_qsa_layer(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                 int pos_base, int n_tok, PmBuffer mrope_buf, int64_t mrope_off) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    Q4QsaSlot *qs = &s->qsa[L->qsa_slot];
    const int n_head = (int)hp->n_head;
    const int n_head_kv = (int)hp->n_head_kv;
    const int s1 = (int)hp->rope_sections[1];
    const int s2 = (int)hp->rope_sections[2];
    const float theta = hp->rope_freq_base;
    const float eps = hp->rms_eps;
    PmStatus st;

    const int use_qk_merged = (!has_active_metal_2d_lora(s, &L->attn_q) &&
                               !has_active_metal_2d_lora(s, &L->attn_k) &&
                               L->attn_qk_merged.present) ? 1 : 0;
    const int use_ikq_merged = (!has_active_metal_2d_lora(s, &L->indexer_k_proj) &&
                                !has_active_metal_2d_lora(s, &L->indexer_q_proj) &&
                                L->indexer_kq_merged.present) ? 1 : 0;
    const int qg_stride = use_qk_merged ? (n_head * 512 + n_head_kv * 256) : (n_head * 512);
    const int ikq_stride = use_ikq_merged ? 640 : 512;

    Q4LoraPendingB lora_pend[6];
    int n_lora_pend = 0;
    if (use_qk_merged) {
        st = encode_linear_defer_b(s, b, &L->attn_qk_merged, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear_defer_b(s, b, &L->attn_q, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
        st = encode_linear_defer_b(s, b, &L->attn_k, s->cur_x_buf, 0, s->attn_k_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
    }
    st = encode_linear_defer_b(s, b, &L->attn_v, s->cur_x_buf, 0, s->attn_v_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
    if (st != PM_OK) return st;
    if (use_ikq_merged) {
        st = encode_linear_defer_b(s, b, &L->indexer_kq_merged, s->cur_x_buf, 0, s->idx_q_raw, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear_defer_b(s, b, &L->indexer_k_proj, s->cur_x_buf, 0, s->idx_k_raw, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
        st = encode_linear_defer_b(s, b, &L->indexer_q_proj, s->cur_x_buf, 0, s->idx_q_raw, 0, n_tok, 0, lora_pend, &n_lora_pend, 6);
        if (st != PM_OK) return st;
    }
    st = encode_lora_flush_b(s, b, n_tok, lora_pend, n_lora_pend);
    if (st != PM_OK) return st;
    pm_barrier(b);

    st = q4_wait_qsa_fence(s, L->qsa_slot);
    if (st != PM_OK) return st;

    int64_t kv_cap_u16 = (int64_t)s->kv_cap_ctx * n_head_kv * (int64_t)q4_kv_head_u16(s->kv_mode);
    int64_t kp_cnt = (int64_t)s->kv_cap_blocks * 128;
    if (s->kv_mode <= 1) {
        PmArg a_p0[28] = {
            arg_i(n_tok), arg_i(pos_base), arg_i(n_head), arg_i(n_head_kv),
            arg_i(qg_stride), arg_i(use_qk_merged), arg_i(ikq_stride), arg_i(use_ikq_merged), arg_i(s->kv_mode),
            arg_i(s1), arg_i(s2), arg_f(theta), arg_f(eps),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qg_stride),
            arg_v32(use_qk_merged ? s->dummy_buf : s->attn_k_buf, 0, use_qk_merged ? 4 : ((int64_t)n_tok * n_head_kv * 256)),
            arg_v32(s->attn_v_buf, 0, (int64_t)n_tok * n_head_kv * 256),
            arg_v32(s->f32_weights_buf, L->attn_q_norm.f32_off, 256),
            arg_v32(s->f32_weights_buf, L->attn_k_norm.f32_off, 256),
            arg_v32(use_ikq_merged ? s->dummy_buf : s->idx_k_raw, 0, use_ikq_merged ? 4 : ((int64_t)n_tok * 128)),
            arg_v32(s->idx_q_raw, 0, (int64_t)n_tok * ikq_stride),
            arg_v32(s->f32_weights_buf, L->indexer_q_norm.f32_off, 128),
            arg_v32(mrope_buf, mrope_off, (int64_t)n_tok * 3),
            arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * n_head * 256),
            arg_v16(qs->k_cache_bf16, 0, kv_cap_u16),
            arg_v16(qs->v_cache_bf16, 0, kv_cap_u16),
            arg_v32(qs->k_raw_ring, 0, 4096 * 128),
            arg_v32(qs->pos_ring, 0, 4096 * 3),
            arg_v32(s->idx_q_rot, 0, (int64_t)n_tok * 512)
        };
        q4_icb_note_patch(b, 1, Q4_PATCH_POS);
        st = q4_launch(s, b, s->kernels[K_QSA_PREP_BF16], (int64_t)n_tok * (n_head + 2 * n_head_kv + 8), 32, 32, a_p0, 28);
    } else {
        PmArg a_pf[28] = {
            arg_i(n_tok), arg_i(pos_base), arg_i(n_head), arg_i(n_head_kv),
            arg_i(qg_stride), arg_i(use_qk_merged), arg_i(ikq_stride), arg_i(use_ikq_merged), arg_i(s->kv_mode),
            arg_i(s1), arg_i(s2), arg_f(theta), arg_f(eps),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qg_stride),
            arg_v32(use_qk_merged ? s->dummy_buf : s->attn_k_buf, 0, use_qk_merged ? 4 : ((int64_t)n_tok * n_head_kv * 256)),
            arg_v32(s->attn_v_buf, 0, (int64_t)n_tok * n_head_kv * 256),
            arg_v32(s->f32_weights_buf, L->attn_q_norm.f32_off, 256),
            arg_v32(s->f32_weights_buf, L->attn_k_norm.f32_off, 256),
            arg_v32(use_ikq_merged ? s->dummy_buf : s->idx_k_raw, 0, use_ikq_merged ? 4 : ((int64_t)n_tok * 128)),
            arg_v32(s->idx_q_raw, 0, (int64_t)n_tok * ikq_stride),
            arg_v32(s->f32_weights_buf, L->indexer_q_norm.f32_off, 128),
            arg_v32(mrope_buf, mrope_off, (int64_t)n_tok * 3),
            arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * n_head * 256),
            arg_v16(qs->k_cache_bf16, 0, kv_cap_u16),
            arg_v16(qs->v_cache_bf16, 0, kv_cap_u16),
            arg_v32(qs->k_raw_ring, 0, 4096 * 128),
            arg_v32(qs->pos_ring, 0, 4096 * 3),
            arg_v32(s->idx_q_rot, 0, (int64_t)n_tok * 512)
        };
        int64_t pf_tgs = ((int64_t)n_tok * (n_head + 2 * n_head_kv + 8) + 3) / 4;
        q4_icb_note_patch(b, 1, Q4_PATCH_POS);
        st = q4_launch(s, b, s->kernels[K_QSA_PREP_FUSED], pf_tgs, 128, 128, a_pf, 28);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    int b_start = pos_base / 4;
    int b_end = (pos_base + n_tok) / 4;
    if (L->qsa_slot < s->n_qsa_trunk && s->qsa_repool_nb > 0) {
        if (s->qsa_repool_b0 < b_start) b_start = s->qsa_repool_b0;
        if (s->qsa_repool_b0 + s->qsa_repool_nb > b_end) b_end = s->qsa_repool_b0 + s->qsa_repool_nb;
    }
    const int all_dense = (s->disable_qsa || b_end <= 512) ? 1 : 0;
    if (b_end > b_start) {
        int nb_pool = b_end - b_start;
        PmArg a_pool[12] = {
            arg_i(b_start), arg_i(nb_pool), arg_i(s1), arg_i(s2), arg_i(s->kpool_fp16), arg_f(theta), arg_f(eps),
            arg_v32(qs->k_raw_ring, 0, 4096 * 128),
            arg_v32(qs->pos_ring, 0, 4096 * 3),
            arg_v32(s->f32_weights_buf, L->indexer_k_norm.f32_off, 128),
            arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
            arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4)
        };
        q4_icb_note_patch(b, 0, Q4_PATCH_BLK4);
        st = q4_launch(s, b, s->kernels[K_QSA_POOL], nb_pool, 128, 128, a_pool, 12);
        if (st != PM_OK) return st;
        if (!all_dense) pm_barrier(b);
    }

    const int use_tm = (s->qsa_has_tree_mask && s->tree_masks_buf && L->qsa_slot < s->n_qsa_trunk) ? 1 : 0;
    const int64_t qsa_cnt = (int64_t)(pos_base + n_tok);
    const int64_t qsa_kv_pad = (qsa_cnt * 1024LL + 255LL) & ~255LL;
    const int64_t qsa_m5_bytes = 2LL * qsa_kv_pad;
    const int fast_pf_qsa = q4_prefill_use_hadamard_int8(
        (coax_t_Q4PrefillProfile)s->prefill_profile, n_tok, s->in_decode_or_verify != 0) ? 1 : 0;
    const int can_m5_long_sp8 = (fast_pf_qsa && s->m5_mode && !getenv("QWEN4_NO_M5_QSA") && !use_tm &&
                                 n_tok >= 64 && n_head == 16 && n_head_kv == 2 && hp->key_length == 256 &&
                                 s->hc_xn_buf != NULL && s->moe_slot_out != NULL &&
                                 qsa_m5_bytes <= (int64_t)s->prefill_chunk * 65536LL) ? 1 : 0;
    const int use_sp8 = (!all_dense && !(can_m5_long_sp8 && pos_base >= 2052) && !use_tm && n_tok > 16 && (pos_base + n_tok) <= 8192) ? 1 : 0;
    const int use_m5_gather_qsa = (!all_dense && !use_sp8 && can_m5_long_sp8) ? 1 : 0;
    const int dense_n = (use_sp8 && pos_base < 2048) ? ((2048 - pos_base) & ~7) : 0;
    const int sparse_start = (dense_n > 0 && dense_n < n_tok) ? dense_n : 0;
    const int sparse_n = n_tok - sparse_start;
    const int mask_words = 64;
    const int64_t moe_x_bytes  = (int64_t)s->prefill_chunk * 8LL * (int64_t)hp->n_embd * (fast_pf_qsa ? 4LL : 2LL);
    const int64_t moe_up_bytes = (int64_t)s->prefill_chunk * 8LL * (int64_t)hp->n_ff_exp * 4LL;
    int sc_batch = QWEN4_SCORE_BATCH;
    int use_big_scores = 0;
    if (!all_dense && sparse_n > QWEN4_SCORE_BATCH && s->moe_x_grp != NULL && s->kv_cap_blocks > 0) {
        int64_t max_sc_rows = moe_x_bytes / ((int64_t)s->kv_cap_blocks * 4LL);
        if (max_sc_rows >= sparse_n) {
            sc_batch = sparse_n;
            use_big_scores = 1;
        } else if (fast_pf_qsa && max_sc_rows >= 128) {
            sc_batch = (int)(max_sc_rows & ~15LL);
            use_big_scores = 1;
        }
    }
    const int use_sel_mask = (use_sp8 && sparse_n > 0 && s->moe_swiglu_grp != NULL &&
                              (int64_t)sparse_n * (int64_t)mask_words * 4LL <= moe_up_bytes) ? 1 : 0;

    /* Score & select top-512 blocks + causal tail only for sparse tokens (`max_cb > 512` & `!disable_qsa`)! */
    if (!all_dense && sparse_n > 0) {
        PmBuffer sc_buf = use_big_scores ? s->moe_x_grp : s->qsa_scores_buf;
        for (int sub0 = sparse_start; sub0 < n_tok; sub0 += sc_batch) {
            int sub_n = (sub0 + sc_batch <= n_tok) ? sc_batch : (n_tok - sub0);
            int sub_pos = pos_base + sub0;
            int max_cb = (sub_pos + sub_n) / 4;

            if (!s->disable_qsa && max_cb > 512) {
                int b_tiles = (max_cb + 31) / 32;
                int use_sc_mma = (sub_n >= 16) ? 1 : 0;
                int tg_tok = use_sc_mma ? ((sub_n + 15) / 16) : ((sub_n + 3) / 4);
                PmArg a_sc[9] = {
                    arg_i(sub_n), arg_i(sub_pos), arg_i(b_tiles), arg_i(s->kv_cap_blocks), arg_i(s->kpool_fp16),
                    arg_v32(s->idx_q_rot, (int64_t)sub0 * 512 * 4, (int64_t)sub_n * 512),
                    arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
                    arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4),
                    arg_v32(sc_buf, 0, (int64_t)sub_n * s->kv_cap_blocks)
                };
                q4_icb_note_patch(b, 1, Q4_PATCH_POS);
                st = q4_launch(s, b, s->kernels[use_sc_mma ? K_QSA_SCORE_MMA : K_QSA_SCORE],
                               (int64_t)tg_tok * b_tiles, 128, 128, a_sc, 9);
                if (st != PM_OK) return st;
                pm_barrier(b);
            }

            PmArg a_tk[8] = {
                arg_i(sub_n), arg_i(sub_pos), arg_i(s->disable_qsa), arg_i(s->kv_cap_blocks), arg_i(QWEN4_SEL_STRIDE),
                arg_v32(sc_buf, 0, (int64_t)sub_n * s->kv_cap_blocks),
                arg_v32(s->qsa_sel_idx, (int64_t)sub0 * QWEN4_SEL_STRIDE * 4, (int64_t)sub_n * QWEN4_SEL_STRIDE),
                arg_v32(s->qsa_sel_cnt, (int64_t)sub0 * 4, sub_n)
            };
            q4_icb_note_patch(b, 1, Q4_PATCH_POS);
            st = q4_launch(s, b, s->kernels[K_QSA_TOPK], sub_n, 256, 256, a_tk, 8);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }
        if (use_sel_mask) {
            PmArg a_bm[8] = {
                arg_i(sparse_n), arg_i(pos_base + sparse_start), arg_i(s->disable_qsa), arg_i(QWEN4_SEL_STRIDE), arg_i(mask_words),
                arg_v32(s->qsa_sel_idx, (int64_t)sparse_start * QWEN4_SEL_STRIDE * 4, (int64_t)sparse_n * QWEN4_SEL_STRIDE),
                arg_v32(s->qsa_sel_cnt, (int64_t)sparse_start * 4, sparse_n),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)sparse_n * mask_words)
            };
            st = pm_launch(b, s->kernels[K_QSA_BUILD_MASK], sparse_n, 256, 256, a_bm, 8);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }
    }

    /* Query-tiled & Split-K GQA FlashAttention (`n_splits=8` for decode n_tok<=16, `2` for n_tok>=256, `4` otherwise!) */
    int n_splits = (n_tok <= 16) ? QWEN4_GQA_SPLITS : ((n_tok >= 256) ? 2 : 4);
    PmBuffer sp_ml_buf  = (n_tok <= 16) ? s->qsa_split_ml  : s->moe_gate_grp;
    PmBuffer sp_acc_buf = (n_tok <= 16) ? s->qsa_split_acc : s->moe_x_grp;
    int64_t  sp_ml_cnt  = (int64_t)(n_tok <= 16 ? 16 : n_tok) * 16 * n_splits * 2;
    int64_t  sp_acc_cnt = (int64_t)(n_tok <= 16 ? 16 : n_tok) * 16 * n_splits * 256;
    float kq_scale = 1.0f / sqrtf((float)hp->key_length);
    const int use_m5_qsa = (s->m5_mode && !getenv("QWEN4_NO_M5_QSA") && !use_tm && n_tok >= 64 &&
                            n_head == 16 && n_head_kv == 2 && hp->key_length == 256 &&
                            (all_dense || (use_sp8 && use_sel_mask) || use_m5_gather_qsa) &&
                            s->hc_xn_buf != NULL && s->moe_slot_out != NULL &&
                            qsa_m5_bytes <= (int64_t)s->prefill_chunk * 65536LL) ? 1 : 0;
    if (use_m5_qsa) {
        const int64_t off_kf = 0, off_vf = qsa_kv_pad;
        if (s->x_bf16_src_buf == s->hc_xn_buf) s->cur_x_bf16_ntok = 0;
        PmArg akv[6] = {
            arg_i(qsa_cnt), arg_i(s->kv_mode),
            arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2), arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
            arg_v16(s->moe_slot_out, off_kf, qsa_cnt * 512), arg_v16(s->moe_slot_out, off_vf, qsa_cnt * 512)
        };
        st = pm_launch(b, s->kernels[K_M5_QSA_PREP_KV_F16], (qsa_cnt * 2 + 3) / 4, 128, 128, akv, 6);
        if (st == PM_OK && (all_dense || sparse_start > 0)) {
            int dn_q = all_dense ? n_tok : sparse_start;
            PmArg aqd[4] = { arg_i(dn_q), arg_f(kq_scale), arg_v32(s->attn_q_rot, 0, (int64_t)dn_q * 4096), arg_v16(s->hc_xn_buf, 0, (int64_t)dn_q * 4096) };
            st = pm_launch(b, s->kernels[K_M5_QSA_PREP_Q_F16], dn_q, 128, 128, aqd, 4);
        }
        if (st == PM_OK && !all_dense && sparse_n > 0) {
            PmArg aqs[4] = { arg_i(sparse_n), arg_f(kq_scale), arg_v32(s->attn_q_rot, (int64_t)sparse_start * 16384LL, (int64_t)sparse_n * 4096), arg_v16(s->hc_xn_buf, (int64_t)sparse_start * 8192LL, (int64_t)sparse_n * 4096) };
            st = pm_launch(b, s->kernels[K_M5_QSA_PREP_Q_F16], sparse_n, 128, 128, aqs, 4);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (all_dense || sparse_start > 0) {
            int dn_q = all_dense ? n_tok : sparse_start;
            int64_t it_d = (int64_t)dn_q * 2 * n_splits;
            PmArg adm[8] = {
                arg_i(dn_q), arg_i(pos_base), arg_i(n_splits),
                arg_v16(s->hc_xn_buf, 0, (int64_t)dn_q * 4096),
                arg_v16(s->moe_slot_out, off_kf, qsa_cnt * 512), arg_v16(s->moe_slot_out, off_vf, qsa_cnt * 512),
                arg_v32(sp_ml_buf, 0, (int64_t)dn_q * 16 * n_splits * 2), arg_v32(sp_acc_buf, 0, (int64_t)dn_q * 16 * n_splits * 256)
            };
            st = pm_launch(b, s->kernels[K_M5_QSA_DENSE], it_d, 128, 128, adm, 8);
            if (st != PM_OK) return st;
        }
        if (!all_dense && sparse_n > 0) {
            int64_t it_s = (int64_t)sparse_n * 2 * n_splits;
            if (use_m5_gather_qsa) {
                PmArg asg[10] = {
                    arg_i(sparse_n), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
                    arg_v16(s->hc_xn_buf, (int64_t)sparse_start * 8192LL, (int64_t)sparse_n * 4096),
                    arg_v16(s->moe_slot_out, off_kf, qsa_cnt * 512), arg_v16(s->moe_slot_out, off_vf, qsa_cnt * 512),
                    arg_v32(s->qsa_sel_idx, (int64_t)sparse_start * QWEN4_SEL_STRIDE * 4, (int64_t)sparse_n * QWEN4_SEL_STRIDE),
                    arg_v32(s->qsa_sel_cnt, (int64_t)sparse_start * 4, sparse_n),
                    arg_v32(sp_ml_buf, (int64_t)sparse_start * 16 * n_splits * 8, (int64_t)sparse_n * 16 * n_splits * 2),
                    arg_v32(sp_acc_buf, (int64_t)sparse_start * 16 * n_splits * 1024, (int64_t)sparse_n * 16 * n_splits * 256)
                };
                st = pm_launch(b, s->kernels[K_M5_QSA_SPARSE_GATHER], it_s, 128, 128, asg, 10);
            } else {
                PmArg asm8[10] = {
                    arg_i(sparse_n), arg_i(pos_base + sparse_start), arg_i(n_splits), arg_i(mask_words),
                    arg_v16(s->hc_xn_buf, (int64_t)sparse_start * 8192LL, (int64_t)sparse_n * 4096),
                    arg_v16(s->moe_slot_out, off_kf, qsa_cnt * 512), arg_v16(s->moe_slot_out, off_vf, qsa_cnt * 512),
                    arg_v32(s->moe_swiglu_grp, 0, (int64_t)sparse_n * mask_words),
                    arg_v32(sp_ml_buf, (int64_t)sparse_start * 16 * n_splits * 8, (int64_t)sparse_n * 16 * n_splits * 2),
                    arg_v32(sp_acc_buf, (int64_t)sparse_start * 16 * n_splits * 1024, (int64_t)sparse_n * 16 * n_splits * 256)
                };
                st = pm_launch(b, s->kernels[K_M5_QSA_SPARSE8_MASK], it_s, 128, 128, asm8, 10);
            }
            if (st != PM_OK) return st;
        }
        pm_barrier(b);
        goto qsa_post_gqa;
    }
    const int use_q_f16 = (!use_tm && n_tok > 16 && (all_dense || use_sp8) && s->hc_xn_buf != NULL) ? 1 : 0;
    if (use_q_f16) {
        int64_t q_pairs = (int64_t)n_tok * 2048;
        PmArg a_qf[4] = {
            arg_i(q_pairs), arg_f(kq_scale),
            arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * 4096),
            arg_v32(s->hc_xn_buf, 0, q_pairs)
        };
        if (s->x_bf16_src_buf == s->hc_xn_buf) s->cur_x_bf16_ntok = 0;
        st = pm_launch(b, s->kernels[K_SCALE_F32_F16_U32], (q_pairs + 255) / 256, 256, 256, a_qf, 4);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }
    if (all_dense && !use_tm && n_tok > 16) {
        int q_tiles8 = (n_tok + 7) / 8;
        if (use_q_f16) {
            PmArg a_dm[9] = {
                arg_i(n_tok), arg_i(pos_base), arg_i(n_splits), arg_i(s->kv_mode),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * 2048),
                arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(sp_ml_buf, 0, sp_ml_cnt),
                arg_v32(sp_acc_buf, 0, sp_acc_cnt)
            };
            st = pm_launch(b, s->kernels[K_QSA_DENSE_F16_MMA], (int64_t)q_tiles8 * 2 * n_splits, 128, 128, a_dm, 9);
        } else {
            PmArg a_dm[10] = {
                arg_i(n_tok), arg_i(pos_base), arg_i(n_splits), arg_i(s->kv_mode), arg_f(kq_scale),
                arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * 4096),
                arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(sp_ml_buf, 0, sp_ml_cnt),
                arg_v32(sp_acc_buf, 0, sp_acc_cnt)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_DENSE_MMA], (int64_t)q_tiles8 * 2 * n_splits, 128, 128, a_dm, 10);
        }
    } else if (use_sp8) {
        if (sparse_start > 0) {
            int q_tiles8_d = (sparse_start + 7) / 8;
            if (use_q_f16) {
                PmArg a_dm[9] = {
                    arg_i(sparse_start), arg_i(pos_base), arg_i(n_splits), arg_i(s->kv_mode),
                    arg_v32(s->hc_xn_buf, 0, (int64_t)sparse_start * 2048),
                    arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(sp_ml_buf, 0, (int64_t)sparse_start * 16 * n_splits * 2),
                    arg_v32(sp_acc_buf, 0, (int64_t)sparse_start * 16 * n_splits * 256)
                };
                st = pm_launch(b, s->kernels[K_QSA_DENSE_F16_MMA], (int64_t)q_tiles8_d * 2 * n_splits, 128, 128, a_dm, 9);
            } else {
                PmArg a_dm[10] = {
                    arg_i(sparse_start), arg_i(pos_base), arg_i(n_splits), arg_i(s->kv_mode), arg_f(kq_scale),
                    arg_v32(s->attn_q_rot, 0, (int64_t)sparse_start * 4096),
                    arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(sp_ml_buf, 0, (int64_t)sparse_start * 16 * n_splits * 2),
                    arg_v32(sp_acc_buf, 0, (int64_t)sparse_start * 16 * n_splits * 256)
                };
                st = q4_launch(s, b, s->kernels[K_QSA_DENSE_MMA], (int64_t)q_tiles8_d * 2 * n_splits, 128, 128, a_dm, 10);
            }
            if (st != PM_OK) return st;
        }
        int q_tiles8_s = (sparse_n + 7) / 8;
        int64_t ml_byte_off  = (int64_t)sparse_start * 16 * n_splits * 2 * 4;
        int64_t acc_byte_off = (int64_t)sparse_start * 16 * n_splits * 256 * 4;
        const int kv_mode_sp8 = s->kv_mode | (q4_fa_blk_part_on() ? 0 : 256);
        if (use_sel_mask && use_q_f16) {
            PmArg a_sm8m[10] = {
                arg_i(sparse_n), arg_i(pos_base + sparse_start), arg_i(n_splits), arg_i(kv_mode_sp8),
                arg_v32(s->hc_xn_buf, (int64_t)sparse_start * 2048 * 4, (int64_t)sparse_n * 2048),
                arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)sparse_n * 64),
                arg_v32(sp_ml_buf, ml_byte_off, (int64_t)sparse_n * 16 * n_splits * 2),
                arg_v32(sp_acc_buf, acc_byte_off, (int64_t)sparse_n * 16 * n_splits * 256)
            };
            st = pm_launch(b, s->kernels[K_QSA_SPARSE8_MASK_MMA], (int64_t)q_tiles8_s * 2 * n_splits, 128, 128, a_sm8m, 10);
        } else {
            PmArg a_sm8[14] = {
                arg_i(sparse_n), arg_i(pos_base + sparse_start), arg_i(s->disable_qsa), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
                arg_i(kv_mode_sp8), arg_f(kq_scale),
                arg_v32(s->attn_q_rot, (int64_t)sparse_start * 4096 * 4, (int64_t)sparse_n * 4096),
                arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(s->qsa_sel_idx, (int64_t)sparse_start * QWEN4_SEL_STRIDE * 4, (int64_t)sparse_n * QWEN4_SEL_STRIDE),
                arg_v32(s->qsa_sel_cnt, (int64_t)sparse_start * 4, sparse_n),
                arg_v32(sp_ml_buf, ml_byte_off, (int64_t)sparse_n * 16 * n_splits * 2),
                arg_v32(sp_acc_buf, acc_byte_off, (int64_t)sparse_n * 16 * n_splits * 256)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_SPARSE8_MMA], (int64_t)q_tiles8_s * 2 * n_splits, 128, 128, a_sm8, 14);
        }
    } else if (!use_tm && n_tok > 16) {
        PmArg a_sm[14] = {
            arg_i(n_tok), arg_i(pos_base), arg_i(s->disable_qsa), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
            arg_i(s->kv_mode), arg_f(kq_scale),
            arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * 4096),
            arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
            arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
            arg_v32(s->qsa_sel_idx, 0, (int64_t)n_tok * QWEN4_SEL_STRIDE),
            arg_v32(s->qsa_sel_cnt, 0, n_tok),
            arg_v32(sp_ml_buf, 0, sp_ml_cnt),
            arg_v32(sp_acc_buf, 0, sp_acc_cnt)
        };
        st = q4_launch(s, b, s->kernels[K_QSA_SPARSE_MMA], (int64_t)n_tok * 2 * n_splits, 128, 128, a_sm, 14);
    } else {
        const int64_t rl_env = fa_parse_tri_env(q4_env_coax_str("PSIONIC_METAL_FA_VEC_ROW_LIST"));
        const int rl_dense_ok = (!use_tm && !s->ind_gate_active && !q4_is_icb_recording(b) &&
                                 (s->disable_qsa || ((pos_base + n_tok) / 4) <= 512));
        const int rl_unquant = (s->kv_mode == 0 || s->kv_mode == 3) ? 1 : 0;
        const int64_t rl_span_bytes = (int64_t)(pos_base + n_tok) * (int64_t)n_head_kv * (int64_t)hp->key_length * 2LL;
        int did_rl = 0;
        if (rl_dense_ok && fa_vec_row_list_admit(s->is_m3_ultra != 0, (int64_t)hp->key_length,
                                                 (int64_t)n_tok, rl_unquant != 0, rl_span_bytes, rl_env)) {
            const int64_t row_stride = (((int64_t)pos_base + (int64_t)n_tok + 31LL) & ~31LL);
            const int64_t need_rl = (int64_t)n_tok * row_stride;
            const int64_t need_rc = (n_tok > 64) ? (int64_t)n_tok : 64LL;
            if (need_rl > s->fa_row_list_cap) {
                int64_t alloc_rl = (need_rl > 32768LL) ? need_rl : 32768LL;
                PmBuffer nb = NULL;
                if (pm_alloc((size_t)alloc_rl * 4u, &nb) == PM_OK) {
                    if (s->fa_row_list_buf) pm_free(s->fa_row_list_buf);
                    s->fa_row_list_buf = nb;
                    s->fa_row_list_cap = alloc_rl;
                    pm_commit_residency();
                }
            }
            if (need_rc > s->fa_row_cnt_cap) {
                PmBuffer nc = NULL;
                if (pm_alloc((size_t)need_rc * 4u, &nc) == PM_OK) {
                    if (s->fa_row_cnt_buf) pm_free(s->fa_row_cnt_buf);
                    s->fa_row_cnt_buf = nc;
                    s->fa_row_cnt_cap = need_rc;
                    pm_commit_residency();
                }
            }
            if (s->fa_row_list_buf != NULL && s->fa_row_cnt_buf != NULL && need_rl <= s->fa_row_list_cap) {
                PmArg a_bld[5] = {
                    arg_i(n_tok), arg_i(pos_base), arg_i((int)row_stride),
                    arg_v32(s->fa_row_list_buf, 0, need_rl),
                    arg_v32(s->fa_row_cnt_buf, 0, n_tok)
                };
                st = q4_launch(s, b, s->kernels[K_FA_DENSE_ROW_LIST], n_tok, 256, 256, a_bld, 5);
                if (st != PM_OK) return st;
                pm_barrier(b);
                PmArg a_rl[15] = {
                    arg_i(n_tok), arg_i(n_splits), arg_i((int)row_stride), arg_i(qg_stride),
                    arg_i(s->kv_mode), arg_f(kq_scale),
                    arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * 4096),
                    arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qg_stride),
                    arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                    arg_v32(s->fa_row_list_buf, 0, need_rl),
                    arg_v32(s->fa_row_cnt_buf, 0, n_tok),
                    arg_v32(sp_ml_buf, 0, sp_ml_cnt),
                    arg_v32(sp_acc_buf, 0, sp_acc_cnt),
                    arg_v32(s->attn_cur_buf, 0, (int64_t)n_tok * 4096)
                };
                s->ac07_row_list_launches++;
                st = q4_launch(s, b, s->kernels[K_FA_VEC_ROW_LIST_GQA], (int64_t)n_tok * 2 * n_splits, 256, 256, a_rl, 15);
                did_rl = 1;
            }
        }
        if (!did_rl) {
            PmArg a_gqa[19] = {
                arg_i(n_tok), arg_i(pos_base), arg_i(s->disable_qsa), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
                arg_i(qg_stride), arg_i(use_tm), arg_i(s->kv_mode), arg_f(kq_scale),
                arg_v32(s->attn_q_rot, 0, (int64_t)n_tok * 4096),
                arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qg_stride),
                arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
                arg_v32(s->qsa_sel_idx, 0, (int64_t)n_tok * QWEN4_SEL_STRIDE),
                arg_v32(s->qsa_sel_cnt, 0, n_tok),
                arg_v32(use_tm ? s->tree_masks_buf : s->dummy_buf, 0, use_tm ? 8 : 4),
                arg_v32(sp_ml_buf, 0, sp_ml_cnt),
                arg_v32(sp_acc_buf, 0, sp_acc_cnt),
                arg_v32(s->attn_cur_buf, 0, (int64_t)n_tok * 4096)
            };
            q4_icb_note_patch(b, 1, Q4_PATCH_POS);
            st = q4_launch(s, b, s->kernels[K_QSA_GQA], (int64_t)n_tok * 2 * n_splits, 256, 256, a_gqa, 19);
        }
    }
    if (st != PM_OK) return st;
    pm_barrier(b);
qsa_post_gqa:

    s->attn_q8_ntok = 0;
    s->gdn_q8_ntok = 0;
    const int hc_q8s4_lim = m4_hc_q8s4_lim(s);
    if (n_splits > 1) {
        const int m5_q8 = (s->m5_mode && (int64_t)n_tok * 4096LL <= (int64_t)s->prefill_chunk * 16384LL &&
                           (L->attn_output.type == QWEN4_INTERNAL_I4B || L->attn_output.type == QWEN4_INTERNAL_Q8S)) ? 1 : 0;
        const int emit_q8 = m5_q8 ? 2 : ((n_tok <= hc_q8s4_lim &&
                             (L->attn_output.q4s4_buf != NULL || L->attn_output.q8s4_buf != NULL)) ? 1 : 0);
        const int64_t q8_blks = (int64_t)n_tok * 128;
        int64_t q2_qs = 0, q2_ds = 0, q2_sm = 0;
        if (m5_q8) m5_scr_q8_region(s, 2, &q2_qs, &q2_ds, &q2_sm);
        PmArg a_red[11] = {
            arg_i(n_tok), arg_i(n_splits), arg_i(qg_stride), arg_i(s->kv_mode), arg_i(emit_q8),
            arg_v32(sp_ml_buf, 0, (int64_t)n_tok * 16 * n_splits * 2),
            arg_v32(sp_acc_buf, 0, (int64_t)n_tok * 16 * n_splits * 256),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qg_stride),
            arg_v32(s->attn_cur_buf, 0, (int64_t)n_tok * 4096),
            m5_q8 ? arg_v32(s->x_bf16_scr, q2_qs, q8_blks * 8) : (emit_q8 ? arg_v32(s->attn_q8_qs, 0, q8_blks * 8) : arg_v32(s->dummy_buf, 0, 4)),
            m5_q8 ? arg_v32(s->x_bf16_scr, q2_ds, (q2_sm - q2_ds) / 4 + q8_blks) : (emit_q8 ? arg_v32(s->attn_q8_dm, 0, q8_blks) : arg_v32(s->dummy_buf, 0, 4))
        };
        st = q4_launch(s, b, s->kernels[K_QSA_RED], (int64_t)n_tok * 16, 256, 256, a_red, 11);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (m5_q8) { s->m5_reg2_src_buf = s->attn_cur_buf; s->m5_reg2_ntok = n_tok; s->m5_reg2_cols = 4096; }
        else if (emit_q8) s->attn_q8_ntok = n_tok;
    }

    if (!has_active_metal_2d_lora(s, &L->attn_output) &&
        !has_active_metal_2d_lora(s, &L->hc_ffn_down_inject) &&
        !has_active_metal_2d_lora(s, &L->hc_ffn_inject) &&
        !has_active_metal_2d_lora(s, &L->hc_ffn_up) &&
        n_tok <= hc_q8s4_lim && hp->n_embd == 2048 && hp->hc_count == 4 &&
        s->hc_q8s4_buf != NULL && L->hc_ffn_norm.present &&
        L->hc_ffn_down_inject.present && L->hc_ffn_down_inject.q8s4_buf != NULL &&
        (L->hc_ffn_down_inject.q8s4_byte_off & 15) == 0 &&
        L->hc_ffn_up.present && L->hc_ffn_up.q8s4_buf != NULL &&
        (L->hc_ffn_up.q8s4_byte_off & 15) == 0 &&
        ((L->attn_output.q4s4_buf != NULL && (L->attn_output.q4s4_byte_off & 15) == 0) ||
         (L->attn_output.q8s4_buf != NULL && (L->attn_output.q8s4_byte_off & 15) == 0) ||
         (L->attn_output.q6s4_buf != NULL && (L->attn_output.q6s4_byte_off & 15) == 0))) {
        const int64_t u_blks = (int64_t)n_tok * 256;
        const int64_t u_blks16 = (int64_t)n_tok * 512;
        if (L->attn_output.q4s4_buf != NULL && (L->attn_output.q4s4_byte_off & 15) == 0) {
            if (s->attn_q8_ntok != n_tok) {
                st = encode_quantize_q8_1(s, b, s->attn_cur_buf, 0, (int64_t)n_tok * 4096, s->attn_q8_qs, s->attn_q8_dm);
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->attn_q8_ntok = n_tok;
            }
            const int64_t x_blks = (int64_t)n_tok * 128;
            if (n_tok == 1) {
                PmArg ahc1[11] = {
                    arg_i(4096),
                    arg_v32(L->attn_output.q4s4_buf, L->attn_output.q4s4_byte_off, L->attn_output.q4s4_nbytes / 4),
                    arg_v32(s->attn_q8_qs, 0, x_blks * 8),
                    arg_v32(s->attn_q8_dm, 0, x_blks),
                    arg_v32(s->hc_inj_buf, 0, 4),
                    arg_v32(s->res_hc_buf, 0, 8192),
                    arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                    arg_v32(s->hc_ss_part, 0, u_blks16),
                    arg_v32(s->hc_u_buf, 0, 8192),
                    arg_v32(s->hc_u_qs, 0, u_blks * 8),
                    arg_v32(s->hc_u_dm, 0, u_blks16)
                };
                st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC_1], 128, 128, 128, ahc1, 11);
            } else {
                PmArg ahc[12] = {
                    arg_i(4096), arg_i(n_tok),
                    arg_v32(L->attn_output.q4s4_buf, L->attn_output.q4s4_byte_off, L->attn_output.q4s4_nbytes / 4),
                    arg_v32(s->attn_q8_qs, 0, x_blks * 8),
                    arg_v32(s->attn_q8_dm, 0, x_blks),
                    arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                    arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                    arg_v32(s->hc_ss_part, 0, u_blks16),
                    arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->hc_u_qs, 0, u_blks * 8),
                    arg_v32(s->hc_u_dm, 0, u_blks16)
                };
                st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC], (int64_t)128 * ((n_tok + 1) / 2), 128, 128, ahc, 12);
            }
        } else if (L->attn_output.q8s4_buf != NULL && (L->attn_output.q8s4_byte_off & 15) == 0) {
            if (s->attn_q8_ntok != n_tok) {
                st = encode_quantize_q8_1(s, b, s->attn_cur_buf, 0, (int64_t)n_tok * 4096, s->attn_q8_qs, s->attn_q8_dm);
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->attn_q8_ntok = n_tok;
            }
            const int64_t x_blks = (int64_t)n_tok * 128;
            PmArg ahc[12] = {
                arg_i(4096), arg_i(n_tok),
                arg_v32(L->attn_output.q8s4_buf, L->attn_output.q8s4_byte_off, L->attn_output.q8s4_nbytes / 4),
                arg_v32(s->attn_q8_qs, 0, x_blks * 8),
                arg_v32(s->attn_q8_dm, 0, x_blks),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q8S4_Q8_HC], (int64_t)128 * ((n_tok + 1) / 2), 128, 128, ahc, 12);
        } else {
            PmArg ahc[11] = {
                arg_i(4096), arg_i(n_tok),
                arg_v32(L->attn_output.q6s4_buf, L->attn_output.q6s4_byte_off, L->attn_output.q6s4_nbytes / 4),
                arg_v32(s->attn_cur_buf, 0, (int64_t)n_tok * 4096),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q6S4_HC], 128, 128, 128, ahc, 11);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->hc_u_q8_ntok = n_tok;
        s->hc_u_norm_off = L->hc_ffn_norm.f32_off;
        s->hc_u_res_off = 0;
        return PM_OK;
    }

    st = encode_linear(s, b, &L->attn_output, s->attn_cur_buf, 0, s->block_out_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_gdn_layer(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L, int n_tok, int save_ring) {
    const float eps = s->gguf.hp.rms_eps;
    const int gs = L->gdn_slot;
    const int64_t state_elems = 32 * 128 * 128;
    const int64_t conv_elems = 8192 * 3;
    const int64_t state_off = (int64_t)gs * state_elems * (s->gdn_bf16 ? 2 : 4);
    const int64_t conv_off = (int64_t)gs * conv_elems * 4;
    const int64_t cring_off = save_ring ? ((int64_t)gs * QWEN4_MTP_RING_SLOTS * conv_elems * 4) : 0;
    const int64_t r1_elems = 8 * 32 * 257;
    const int64_t r1_off = (int64_t)gs * r1_elems * 4;
    PmStatus st;

    Q4LoraPendingB lora_pend[4];
    int n_lora_pend = 0;
    int qkv_stride = 8192;
    PmBuffer z_buf = s->moe_slot_out;
    int z_stride = 4096, z_off = 0;
    if (L->attn_qkv_gate.present) {
        qkv_stride = 12288;
        z_buf = s->qkv_gate_buf;
        z_stride = 12288;
        z_off = 8192;
        st = encode_linear_defer_b(s, b, &L->attn_qkv_gate, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear_defer_b(s, b, &L->attn_qkv, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
        st = encode_linear_defer_b(s, b, &L->attn_gate, s->cur_x_buf, 0, s->moe_slot_out, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
    }

    int ba_stride = 32, split_ba = 1;
    if (L->ssm_beta_alpha.present) {
        ba_stride = 64;
        split_ba = 0;
        st = encode_linear_defer_b(s, b, &L->ssm_beta_alpha, s->cur_x_buf, 0, s->ba_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear_defer_b(s, b, &L->ssm_beta, s->cur_x_buf, 0, s->ba_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
        st = encode_linear_defer_b(s, b, &L->ssm_alpha, s->cur_x_buf, 0, s->alpha_sep_buf, 0, n_tok, 0, lora_pend, &n_lora_pend, 4);
        if (st != PM_OK) return st;
    }
    st = encode_lora_flush_b(s, b, n_tok, lora_pend, n_lora_pend);
    if (st != PM_OK) return st;
    pm_barrier(b);

    s->gdn_q8_ntok = 0;
    s->attn_q8_ntok = 0;
    if (n_tok <= 8) {
        const int hc_q8s4_lim = m4_hc_q8s4_lim(s);
        const int fold_a = s->gdn_pend_fold_a;
        const int spec_on = (s->gdn_rank1_log[0] != NULL) ? 1 : 0;
        const int rank1_mode = (save_ring && spec_on) ? 1 : 0;
        const int use_tree = (s->trunk_has_tree && s->parent_slots_buf && s->tree_masks_buf) ? 1 : 0;
        const int m5_q8 = (s->m5_mode && (int64_t)n_tok * 4096LL <= (int64_t)s->prefill_chunk * 16384LL &&
                           (L->ssm_out.type == QWEN4_INTERNAL_I4B || L->ssm_out.type == QWEN4_INTERNAL_Q8S)) ? 1 : 0;
        const int emit_q8 = m5_q8 ? 2 : ((n_tok <= hc_q8s4_lim &&
                             (L->ssm_out.q4s4_buf != NULL || L->ssm_out.q8s4_buf != NULL)) ? 1 : 0);
        const int64_t q8_blks = (int64_t)n_tok * 128;
        int64_t q2_qs = 0, q2_ds = 0, q2_sm = 0;
        if (m5_q8) m5_scr_q8_region(s, 2, &q2_qs, &q2_ds, &q2_sm);
        const int gdn_flags = (s->gdn_bf16 & 3) | ((rank1_mode & 1) << 2) |
                              ((save_ring ? 1 : 0) << 3) | ((use_tree & 1) << 4) | ((emit_q8 & 3) << 5);
        PmBuffer r1_in  = (fold_a > 0 && spec_on) ? s->gdn_rank1_log[s->gdn_rank1_parity]     : s->dummy_buf;
        PmBuffer r1_out = (rank1_mode != 0)       ? s->gdn_rank1_log[s->gdn_rank1_parity ^ 1] : s->dummy_buf;
        PmArg a_fused[29] = {
            arg_i(n_tok), arg_i(qkv_stride), arg_i(ba_stride), arg_i(split_ba),
            arg_i(z_stride), arg_i(z_off), arg_i(gdn_flags), arg_i(fold_a), arg_f(eps),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qkv_stride),
            arg_v32(z_buf, 0, (int64_t)n_tok * z_stride),
            arg_v32(s->ba_buf, 0, (int64_t)n_tok * ba_stride),
            arg_v32(s->alpha_sep_buf, 0, (int64_t)n_tok * 32),
            arg_v32(s->f32_weights_buf, L->ssm_conv1d.f32_off, 8192 * 4),
            arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_norm.f32_off, 128),
            arg_v32(use_tree ? s->parent_slots_buf : s->dummy_buf, 0, use_tree ? 8 : 4),
            arg_v32(use_tree ? s->tree_masks_buf : s->dummy_buf, 0, use_tree ? 8 : 4),
            arg_v32(s->gdn_conv_buf, conv_off, conv_elems),
            arg_v32(s->gdn_conv_alt, conv_off, conv_elems),
            arg_v32(save_ring ? s->gdn_conv_ring : s->dummy_buf, cring_off, save_ring ? (QWEN4_MTP_RING_SLOTS * conv_elems) : 4),
            arg_v32(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, s->gdn_bf16 ? state_off : 0, s->gdn_bf16 ? (state_elems / 2) : 4),
            arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, s->gdn_bf16 ? 0 : state_off, s->gdn_bf16 ? 4 : state_elems),
            arg_v32(r1_in,  (fold_a > 0 && spec_on) ? r1_off : 0, (fold_a > 0 && spec_on) ? r1_elems : 4),
            arg_v32(r1_out, (rank1_mode != 0)            ? r1_off : 0, (rank1_mode != 0)            ? r1_elems : 4),
            arg_v32(s->gdn_gated, 0, (int64_t)n_tok * 4096),
            m5_q8 ? arg_v32(s->x_bf16_scr, q2_qs, q8_blks * 8) : (emit_q8 ? arg_v32(s->gdn_q8_qs, 0, q8_blks * 8) : arg_v32(s->dummy_buf, 0, 4)),
            m5_q8 ? arg_v32(s->x_bf16_scr, q2_ds, (q2_sm - q2_ds) / 4 + q8_blks) : (emit_q8 ? arg_v32(s->gdn_q8_dm, 0, q8_blks) : arg_v32(s->dummy_buf, 0, 4))
        };
        st = pm_launch(b, s->kernels[K_GDN_STEP_FUSED], 32, 256, 256, a_fused, 29);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (m5_q8) { s->m5_reg2_src_buf = s->gdn_gated; s->m5_reg2_ntok = n_tok; s->m5_reg2_cols = 4096; }
        else if (emit_q8) s->gdn_q8_ntok = n_tok;

        if (!has_active_metal_2d_lora(s, &L->ssm_out) &&
            !has_active_metal_2d_lora(s, &L->hc_ffn_down_inject) &&
            !has_active_metal_2d_lora(s, &L->hc_ffn_inject) &&
            !has_active_metal_2d_lora(s, &L->hc_ffn_up) &&
            n_tok <= hc_q8s4_lim && s->gguf.hp.n_embd == 2048 && s->gguf.hp.hc_count == 4 &&
            s->hc_q8s4_buf != NULL && L->hc_ffn_norm.present &&
            L->hc_ffn_down_inject.present && L->hc_ffn_down_inject.q8s4_buf != NULL &&
            (L->hc_ffn_down_inject.q8s4_byte_off & 15) == 0 &&
            L->hc_ffn_up.present && L->hc_ffn_up.q8s4_buf != NULL &&
            (L->hc_ffn_up.q8s4_byte_off & 15) == 0 &&
            ((L->ssm_out.q4s4_buf != NULL && (L->ssm_out.q4s4_byte_off & 15) == 0) ||
             (L->ssm_out.q8s4_buf != NULL && (L->ssm_out.q8s4_byte_off & 15) == 0) ||
             (L->ssm_out.q6s4_buf != NULL && (L->ssm_out.q6s4_byte_off & 15) == 0))) {
            const int64_t u_blks = (int64_t)n_tok * 256;
            const int64_t u_blks16 = (int64_t)n_tok * 512;
            if (L->ssm_out.q4s4_buf != NULL && (L->ssm_out.q4s4_byte_off & 15) == 0) {
                if (n_tok == 1) {
                    PmArg ahc1[11] = {
                        arg_i(4096),
                        arg_v32(L->ssm_out.q4s4_buf, L->ssm_out.q4s4_byte_off, L->ssm_out.q4s4_nbytes / 4),
                        arg_v32(s->gdn_q8_qs, 0, q8_blks * 8),
                        arg_v32(s->gdn_q8_dm, 0, q8_blks),
                        arg_v32(s->hc_inj_buf, 0, 4),
                        arg_v32(s->res_hc_buf, 0, 8192),
                        arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                        arg_v32(s->hc_ss_part, 0, u_blks16),
                        arg_v32(s->hc_u_buf, 0, 8192),
                        arg_v32(s->hc_u_qs, 0, u_blks * 8),
                        arg_v32(s->hc_u_dm, 0, u_blks16)
                    };
                    st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC_1], 128, 128, 128, ahc1, 11);
                } else {
                    PmArg ahc[12] = {
                        arg_i(4096), arg_i(n_tok),
                        arg_v32(L->ssm_out.q4s4_buf, L->ssm_out.q4s4_byte_off, L->ssm_out.q4s4_nbytes / 4),
                        arg_v32(s->gdn_q8_qs, 0, q8_blks * 8),
                        arg_v32(s->gdn_q8_dm, 0, q8_blks),
                        arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                        arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                        arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                        arg_v32(s->hc_ss_part, 0, u_blks16),
                        arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                        arg_v32(s->hc_u_qs, 0, u_blks * 8),
                        arg_v32(s->hc_u_dm, 0, u_blks16)
                    };
                    st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC], (int64_t)128 * ((n_tok + 1) / 2), 128, 128, ahc, 12);
                }
            } else if (L->ssm_out.q8s4_buf != NULL && (L->ssm_out.q8s4_byte_off & 15) == 0) {
                PmArg ahc[12] = {
                    arg_i(4096), arg_i(n_tok),
                    arg_v32(L->ssm_out.q8s4_buf, L->ssm_out.q8s4_byte_off, L->ssm_out.q8s4_nbytes / 4),
                    arg_v32(s->gdn_q8_qs, 0, q8_blks * 8),
                    arg_v32(s->gdn_q8_dm, 0, q8_blks),
                    arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                    arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                    arg_v32(s->hc_ss_part, 0, u_blks16),
                    arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->hc_u_qs, 0, u_blks * 8),
                    arg_v32(s->hc_u_dm, 0, u_blks16)
                };
                st = q4_launch(s, b, s->kernels[K_P32_Q8S4_Q8_HC], (int64_t)128 * ((n_tok + 1) / 2), 128, 128, ahc, 12);
            } else {
                PmArg ahc[11] = {
                    arg_i(4096), arg_i(n_tok),
                    arg_v32(L->ssm_out.q6s4_buf, L->ssm_out.q6s4_byte_off, L->ssm_out.q6s4_nbytes / 4),
                    arg_v32(s->gdn_gated, 0, (int64_t)n_tok * 4096),
                    arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * 4),
                    arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                    arg_v32(s->hc_ss_part, 0, u_blks16),
                    arg_v32(s->hc_u_buf, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->hc_u_qs, 0, u_blks * 8),
                    arg_v32(s->hc_u_dm, 0, u_blks16)
                };
                st = q4_launch(s, b, s->kernels[K_P32_Q6S4_HC], 128, 128, 128, ahc, 11);
            }
            if (st != PM_OK) return st;
            pm_barrier(b);
            s->hc_u_q8_ntok = n_tok;
            s->hc_u_norm_off = L->hc_ffn_norm.f32_off;
            s->hc_u_res_off = 0;
            return PM_OK;
        }

        st = encode_linear(s, b, &L->ssm_out, s->gdn_gated, 0, s->block_out_buf, 0, n_tok, 0);
        if (st != PM_OK) return st;
        pm_barrier(b);
        return PM_OK;
    }

    if (!save_ring) {
        PmArg a_cba[16] = {
            arg_i(n_tok), arg_i(qkv_stride), arg_i(ba_stride), arg_i(split_ba), arg_f(eps),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qkv_stride),
            arg_v32(s->f32_weights_buf, L->ssm_conv1d.f32_off, 8192 * 4),
            arg_v32(s->gdn_conv_buf, conv_off, conv_elems),
            arg_v32(s->ba_buf, 0, (int64_t)n_tok * ba_stride),
            arg_v32(s->alpha_sep_buf, 0, (int64_t)n_tok * 32),
            arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
            arg_v32(s->gdn_conv_alt, conv_off, conv_elems),
            arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
            arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
            arg_v32(s->moe_gate_grp, 0, (int64_t)n_tok * 64)
        };
        st = pm_launch(b, s->kernels[K_GDN_CONV_BA_PAR], (int64_t)n_tok * 64, 32, 128, a_cba, 16);
        if (st != PM_OK) return st;
        pm_barrier(b);

        if (n_tok >= 64 && !getenv("QWEN4_NO_WY_GDN")) {
            const int n_chunks = (n_tok + 63) / 64;
            const int64_t t_pad = (int64_t)n_chunks * 64;
            const int64_t wy_w_cnt = t_pad * 4096;
            const int64_t wy_u_cnt = t_pad * 4096;
            const int64_t wy_m_cnt = (int64_t)n_chunks * 32 * 4096;
            const int64_t wy_g_cnt = (int64_t)n_chunks * 32 * 65;
            const int64_t wy_u_off = wy_w_cnt * 4;
            const int64_t wy_m_off = (wy_w_cnt + wy_u_cnt) * 4;
            const int64_t wy_g_off = (wy_w_cnt + wy_u_cnt + wy_m_cnt) * 4;

            const int wy_f16 = (s->gdn_bf16 && n_tok >= 128 && !getenv("QWEN4_WY_F32")) ? 1 : 0;
            const int64_t z_rsv = L->attn_qkv_gate.present ? 0 : ((int64_t)n_tok * 16384LL);
            const int64_t p_u16 = (int64_t)n_chunks * 32LL * 36864LL;
            if (s->m5_mode && wy_f16 && !getenv("QWEN4_NO_M5_WY") &&
                z_rsv + p_u16 * 2LL <= (int64_t)s->prefill_chunk * 65536LL) {
                PmArg awp[20] = {
                    arg_i(n_tok), arg_i(16), arg_i(32), arg_i(1 | ((split_ba & 1) << 2)),
                    arg_i(4096), arg_i(2048), arg_i(8192), arg_i(4096), arg_i(ba_stride),
                    arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096), arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                    arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
                    arg_v32(s->ba_buf, 0, (int64_t)n_tok * ba_stride), arg_v32(s->alpha_sep_buf, 0, (int64_t)n_tok * 32),
                    arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32), arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
                    arg_v16(s->moe_slot_out, z_rsv, p_u16), arg_v32(s->m5_scr_u32_buf, 32, 4),
                    arg_v32(s->moe_x_grp, wy_u_off, wy_u_cnt), arg_v32(s->moe_x_grp, wy_g_off, wy_g_cnt)
                };
                st = pm_launch(b, s->kernels[K_M5_GDN_WY_PREP64], (int64_t)n_chunks * 32, 128, 128, awp, 20);
                if (st != PM_OK) return st;
                pm_barrier(b);
                PmArg aws[9] = {
                    arg_i(n_tok), arg_i(32), arg_i(1 | ((s->gdn_bf16 ? 1 : 0) << 1)),
                    arg_v16(s->moe_slot_out, z_rsv, p_u16),
                    arg_v32(s->moe_x_grp, wy_u_off, wy_u_cnt), arg_v32(s->moe_x_grp, wy_g_off, wy_g_cnt),
                    arg_v16(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, s->gdn_bf16 ? state_off : 0, s->gdn_bf16 ? state_elems : 4),
                    arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, s->gdn_bf16 ? 0 : state_off, s->gdn_bf16 ? 4 : state_elems),
                    arg_v32(s->gdn_raw_out, 0, (int64_t)n_tok * 4096)
                };
                st = pm_launch(b, s->kernels[K_M5_GDN_WY_SCAN64], 128, 128, 128, aws, 9);
                if (st != PM_OK) return st;
                pm_barrier(b);
            } else {
            PmArg a_wyp[23] = {
                arg_i(n_tok), arg_i(16), arg_i(32), arg_i(1), arg_i(0), arg_i(wy_f16),
                arg_i(4096), arg_i(2048), arg_i(8192), arg_i(4096), arg_i(ba_stride), arg_i(split_ba),
                arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
                arg_v32(s->ba_buf, 0, (int64_t)n_tok * ba_stride),
                arg_v32(s->alpha_sep_buf, 0, (int64_t)n_tok * 32),
                arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32),
                arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
                arg_v32(s->moe_x_grp, 0, wy_w_cnt),
                arg_v32(s->moe_x_grp, wy_u_off, wy_u_cnt),
                arg_v32(s->moe_x_grp, wy_m_off, wy_m_cnt),
                arg_v32(s->moe_x_grp, wy_g_off, wy_g_cnt)
            };
            st = pm_launch(b, s->kernels[wy_f16 ? K_GDN_WY_PREP64_F16_MMA : K_GDN_WY_PREP64_MMA],
                           (int64_t)n_chunks * 32, 128, 128, a_wyp, 23);
            if (st != PM_OK) return st;
            pm_barrier(b);

            PmArg a_wys[17] = {
                arg_i(n_tok), arg_i(16), arg_i(32), arg_i(1), arg_i(s->gdn_bf16), arg_i(wy_f16),
                arg_i(4096), arg_i(2048),
                arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                arg_v32(s->moe_x_grp, 0, wy_w_cnt),
                arg_v32(s->moe_x_grp, wy_u_off, wy_u_cnt),
                arg_v32(s->moe_x_grp, wy_m_off, wy_m_cnt),
                arg_v32(s->moe_x_grp, wy_g_off, wy_g_cnt),
                arg_v16(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, s->gdn_bf16 ? state_off : 0, s->gdn_bf16 ? state_elems : 4),
                arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, s->gdn_bf16 ? 0 : state_off, s->gdn_bf16 ? 4 : state_elems),
                arg_v32(s->gdn_raw_out, 0, (int64_t)n_tok * 4096)
            };
            st = pm_launch(b, s->kernels[wy_f16 ? K_GDN_WY_SCAN64_F16_MMA : K_GDN_WY_SCAN64_MMA],
                           128, 128, 128, a_wys, 17);
            if (st != PM_OK) return st;
            pm_barrier(b);
            }
        } else {
            PmArg a_rf[9] = {
                arg_i(n_tok), arg_i(1), arg_i(s->gdn_bf16),
                arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
                arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
                arg_v32(s->moe_gate_grp, 0, (int64_t)n_tok * 64),
                arg_v16(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, s->gdn_bf16 ? state_off : 0, s->gdn_bf16 ? state_elems : 4),
                arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, s->gdn_bf16 ? 0 : state_off, s->gdn_bf16 ? 4 : state_elems),
                arg_v32(s->gdn_raw_out, 0, (int64_t)n_tok * 4096)
            };
            st = pm_launch(b, s->kernels[K_GDN_REC_FAST], 512, 128, 128, a_rf, 9);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }
    } else {
        PmArg a_cl2[10] = {
            arg_i(n_tok), arg_i(qkv_stride), arg_i(save_ring), arg_f(eps),
            arg_v32(s->qkv_gate_buf, 0, (int64_t)n_tok * qkv_stride),
            arg_v32(s->f32_weights_buf, L->ssm_conv1d.f32_off, 8192 * 4),
            arg_v32(s->gdn_conv_buf, conv_off, conv_elems),
            arg_v32(save_ring ? s->gdn_conv_ring : s->dummy_buf, cring_off, save_ring ? (QWEN4_MTP_RING_SLOTS * conv_elems) : 4),
            arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
            arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096)
        };
        st = pm_launch(b, s->kernels[K_GDN_CONV_L2], 64, 32, 128, a_cl2, 10);
        if (st != PM_OK) return st;
        pm_barrier(b);

        PmArg a_rec[14] = {
            arg_i(n_tok), arg_i(1), arg_i(ba_stride), arg_i(split_ba), arg_i(s->gdn_bf16),
            arg_v32(s->gdn_qk_l2, 0, (int64_t)n_tok * 4096),
            arg_v32(s->gdn_conv_out, 0, (int64_t)n_tok * 8192),
            arg_v32(s->ba_buf, 0, (int64_t)n_tok * ba_stride),
            arg_v32(s->alpha_sep_buf, 0, (int64_t)n_tok * 32),
            arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
            arg_v16(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, s->gdn_bf16 ? state_off : 0, s->gdn_bf16 ? state_elems : 4),
            arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, s->gdn_bf16 ? 0 : state_off, s->gdn_bf16 ? 4 : state_elems),
            arg_v32(s->gdn_raw_out, 0, (int64_t)n_tok * 4096)
        };
        st = pm_launch(b, s->kernels[K_GDN_REC], 256, 128, 128, a_rec, 14);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }

    PmArg a_ng[8] = {
        arg_i(n_tok), arg_i(z_stride), arg_i(z_off), arg_f(eps),
        arg_v32(s->gdn_raw_out, 0, (int64_t)n_tok * 4096),
        arg_v32(z_buf, 0, (int64_t)n_tok * z_stride),
        arg_v32(s->f32_weights_buf, L->ssm_norm.f32_off, 128),
        arg_v32(s->gdn_gated, 0, (int64_t)n_tok * 4096)
    };
    st = pm_launch(b, s->kernels[K_GDN_NORM], (int64_t)n_tok * 32, 32, 128, a_ng, 8);
    if (st != PM_OK) return st;
    pm_barrier(b);

    st = encode_linear(s, b, &L->ssm_out, s->gdn_gated, 0, s->block_out_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_ple_subblock(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                    int n_tok, int save_ring, PmBuffer res_hc_buf) {
    const int dim = (int)s->gguf.hp.n_embd;
    const int hc = (int)s->gguf.hp.hc_count;
    const int hc_dim = dim * hc;
    const float eps = s->gguf.hp.rms_eps;
    PmStatus st;

    s->hc_u_q8_ntok = 0;
    if (n_tok <= 8 && (dim & 255) == 0 &&
        (L->ple_key.q4s4_buf != NULL || L->ple_key.q8s4_buf != NULL ||
         L->ple_value.q4s4_buf != NULL || L->ple_value.q8s4_buf != NULL) &&
        s->ple_q8_ntok != n_tok) {
        st = encode_quantize_q8_1(s, b, s->ple_emb_buf, 0, (int64_t)n_tok * dim, s->ple_q8_qs, s->ple_q8_dm);
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->ple_q8_ntok = n_tok;
    }
    st = encode_linear(s, b, &L->ple_key, s->ple_emb_buf, 0, s->moe_x_grp, 0, n_tok, 0);
    if (st != PM_OK) return st;
    st = encode_linear(s, b, &L->ple_value, s->ple_emb_buf, 0, s->ple_val_buf, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);

    const int64_t ple_g_off = (int64_t)s->prefill_chunk * hc_dim * 4;
    PmArg a_gn[12] = {
        arg_i(n_tok), arg_i(dim), arg_i(hc), arg_f(eps),
        arg_v32(s->moe_x_grp, 0, (int64_t)n_tok * hc_dim),
        arg_v32(s->ple_val_buf, 0, (int64_t)n_tok * dim),
        arg_v32(res_hc_buf, 0, (int64_t)n_tok * hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_key.f32_off, hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_query.f32_off, hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_conv.f32_off, hc_dim),
        arg_v32(s->moe_x_grp, ple_g_off, (int64_t)n_tok * hc_dim),
        arg_v32(s->moe_slot_out, 0, (int64_t)n_tok * hc_dim)
    };
    st = pm_launch(b, s->kernels[K_PLE_GATE], (int64_t)n_tok * hc, 256, 256, a_gn, 12);
    if (st != PM_OK) return st;
    pm_barrier(b);

    const int use_tree = (s->trunk_has_tree && s->parent_slots_buf) ? 1 : 0;
    PmArg a_cv[11] = {
        arg_i(n_tok), arg_i(hc_dim), arg_i(save_ring), arg_i(use_tree),
        arg_v32(s->moe_slot_out, 0, (int64_t)n_tok * hc_dim),
        arg_v32(s->moe_x_grp, ple_g_off, (int64_t)n_tok * hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_conv1d.f32_off, hc_dim * 4),
        arg_v32(use_tree ? s->parent_slots_buf : s->dummy_buf, 0, use_tree ? 8 : 4),
        arg_v32(s->ple_conv_buf, 0, hc_dim * 9),
        arg_v32(save_ring ? s->ple_conv_ring : s->dummy_buf, 0, save_ring ? (QWEN4_MTP_RING_SLOTS * hc_dim * 9) : 4),
        arg_v32(res_hc_buf, 0, (int64_t)n_tok * hc_dim)
    };
    st = pm_launch(b, s->kernels[K_PLE_CONV], (hc_dim + 255) / 256, 256, 256, a_cv, 11);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static const Q4MetalLoraBind *find_metal_moe_lora_bind(const Qwen4Session *s, const Q4GpuWeight *w) {
    if (!s || s->n_lora_binds <= 0 || !s->lora_binds || !s->lora_r_buf || !w || !w->present) return NULL;
    const Q4MetalLoraBind *binds = (const Q4MetalLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if (binds[i].target && binds[i].target->buf == w->buf && binds[i].target->byte_off == w->byte_off && binds[i].ndims == 3 && !binds[i].is_zero) return &binds[i];
    }
    return NULL;
}

static int has_metal_lora_2d(const Qwen4Session *s, const Q4GpuWeight *w) {
    if (!s || s->n_lora_binds <= 0 || !s->lora_binds || !w || !w->present) return 0;
    const Q4MetalLoraBind *binds = (const Q4MetalLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if (binds[i].target && binds[i].target->buf == w->buf && binds[i].target->byte_off == w->byte_off && binds[i].ndims == 2) return 1;
    }
    return 0;
}

static PmStatus encode_moe_lora_3d(Qwen4Session *s, PmBatch b, const Q4MetalLoraBind *bd,
                                   int total_slots, int use_gather_tok, int use_scatter_slot,
                                   PmBuffer x_buf, int64_t x_cnt,
                                   PmBuffer y_buf, int64_t y_cnt) {
    if (!bd || total_slots <= 0) return PM_OK;
    int64_t r_cnt = (int64_t)total_slots * (int64_t)bd->rank_pad;
    int64_t r_tiles = (bd->rank_pad + 3) / 4;
    pm_barrier(b);
    PmArg a_la[10] = {
        arg_i(total_slots), arg_i(bd->rank_pad), arg_i(bd->in_dim), arg_i(use_gather_tok),
        arg_v32(s->route_ids, 0, total_slots),
        arg_v32(s->scatter_slot, 0, total_slots),
        arg_v32(s->gather_tok, 0, total_slots),
        arg_v32(bd->w_a.buf, bd->w_a.byte_off, bd->w_a.nbytes / 4),
        arg_v32(x_buf, 0, x_cnt),
        arg_v32(s->lora_r_buf, 0, r_cnt)
    };
    PmStatus st = pm_launch(b, s->kernels[K_MOE_LORA_A], (int64_t)total_slots * r_tiles, 128, 128, a_la, 10);
    if (st != PM_OK) return st;
    pm_barrier(b);

    int64_t o_tiles = (bd->out_dim + 127) / 128;
    PmArg a_lb[9] = {
        arg_i(total_slots), arg_i(bd->out_dim), arg_i(bd->rank_pad), arg_i(use_scatter_slot),
        arg_v32(s->route_ids, 0, total_slots),
        arg_v32(s->scatter_slot, 0, total_slots),
        arg_v32(bd->w_b.buf, bd->w_b.byte_off, bd->w_b.nbytes / 4),
        arg_v32(s->lora_r_buf, 0, r_cnt),
        arg_v32(y_buf, 0, y_cnt)
    };
    st = pm_launch(b, s->kernels[K_MOE_LORA_B], (int64_t)total_slots * o_tiles, 128, 128, a_lb, 9);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_copy_f32(Qwen4Session *s, PmBatch b,
                                PmBuffer src, int64_t src_off,
                                PmBuffer dst, int64_t dst_off, int64_t n_elems);

static PmStatus encode_m5_moe_combine_tail(Qwen4Session *s, PmBatch b, int n_tok, int dim, int n_used, int hc,
                                           int64_t slot_cap, PmBuffer slot_pos_buf, int64_t slot_pos_off,
                                           PmBuffer res_hc_buf, int64_t res_hc_off,
                                           const Q4F32Vec *opt_next_norm, int norm_last_only,
                                           int copy_h_mode, PmBuffer opt_h_copy, int64_t opt_h_copy_off) {
    const int total_slots = n_tok * n_used;
    if (dim == 2048 && hc == 4) {
        const int do_norm = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
        const int emit_q8 = do_norm ? 1 : 0;
        const int n_out = norm_last_only ? 1 : n_tok;
        const int64_t hc_dim = 8192;
        const int64_t xn_cnt = (int64_t)n_tok * hc_dim;
        const int64_t copy_cnt = (copy_h_mode == 1) ? xn_cnt : hc_dim;
        int64_t qs_o = 0, ds_o = 0, sm_o = 0;
        m5_scr_q8_region(s, 1, &qs_o, &ds_o, &sm_o);
        PmStatus st;
        if (n_tok >= 2 && n_tok <= 8 && s->m5_decode_tgs >= 128 && !getenv("QWEN4_NO_M5_HC128")) {
            PmArg acb128[22] = {
                arg_i(n_tok), arg_i(n_used),
                arg_i(do_norm), arg_i(norm_last_only), arg_i(copy_h_mode), arg_i(emit_q8), arg_f(s->gguf.hp.rms_eps),
                arg_v32(s->route_wts, 0, total_slots),
                arg_v32(slot_pos_buf, slot_pos_off, total_slots),
                arg_v32(s->moe_slot_out, 0, slot_cap * dim),
                arg_v32(s->shexp_scale, 0, n_tok),
                arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
                arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                        (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                        (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
                arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_out * hc_dim),
                emit_q8 ? arg_v8(s->x_bf16_scr, qs_o, (int64_t)n_out * hc_dim) : arg_v8(s->m5_ro_dummy_buf, 0, 4),
                emit_q8 ? arg_v16(s->x_bf16_scr, ds_o, (int64_t)n_out * 256)   : arg_v16(s->m5_ro_dummy_buf, 0, 4),
                emit_q8 ? arg_v32(s->x_bf16_scr, sm_o, (int64_t)n_out * 256)   : arg_v32(s->m5_ro_dummy_buf, 0, 4),
                arg_v32(s->m5_scr_f32_buf, 0, 2048),
                arg_v32(s->m5_scr_u32_buf, 96, 4)
            };
            st = q4_launch(s, b, s->kernels[K_M5_MOE_HC_COMB_T8_128], 128, 128, 128, acb128, 22);
        } else {
            PmArg acb[22] = {
                arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
                arg_i(do_norm), arg_i(norm_last_only), arg_i(copy_h_mode), arg_i(emit_q8), arg_f(s->gguf.hp.rms_eps),
                arg_v32(s->route_wts, 0, total_slots),
                arg_v32(slot_pos_buf, slot_pos_off, total_slots),
                arg_v32(s->moe_slot_out, 0, slot_cap * dim),
                arg_v32(s->shexp_scale, 0, n_tok),
                arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
                arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                        (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                        (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
                arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
                arg_v32(s->hc_xn_buf, 0, (int64_t)n_out * hc_dim),
                emit_q8 ? arg_v8(s->x_bf16_scr, qs_o, (int64_t)n_out * hc_dim) : arg_v8(s->m5_ro_dummy_buf, 0, 4),
                emit_q8 ? arg_v16(s->x_bf16_scr, ds_o, (int64_t)n_out * 256)   : arg_v16(s->m5_ro_dummy_buf, 0, 4),
                emit_q8 ? arg_v32(s->x_bf16_scr, sm_o, (int64_t)n_out * 256)   : arg_v32(s->m5_ro_dummy_buf, 0, 4)
            };
            int64_t comb_items = (n_tok <= 64) ? ((int64_t)n_tok * 4) : (int64_t)n_tok;
            st = q4_launch(s, b, s->kernels[K_M5_MOE_HC_COMB_GRP_Q8_1], comb_items, 128, 128, acb, 22);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (emit_q8) { s->x_bf16_src_buf = s->hc_xn_buf; s->cur_x_bf16_ntok = n_out; }
        return PM_OK;
    }
    PmArg a_cg[11] = {
        arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
        arg_v32(s->route_wts, 0, total_slots), arg_v32(slot_pos_buf, slot_pos_off, total_slots),
        arg_v32(s->moe_slot_out, 0, slot_cap * dim), arg_v32(s->shexp_scale, 0, n_tok),
        arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim), arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
        arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * dim * hc)
    };
    PmStatus st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB_GRP], (int64_t)n_tok * ((dim + 255) / 256), 256, 256, a_cg, 11);
    if (st == PM_OK) pm_barrier(b);
    if (st == PM_OK && copy_h_mode != 0 && opt_h_copy) {
        int64_t hc_dim = (int64_t)dim * hc;
        st = encode_copy_f32(s, b, res_hc_buf, res_hc_off + (copy_h_mode == 2 ? (int64_t)(n_tok - 1) * hc_dim * 4 : 0),
                             opt_h_copy, opt_h_copy_off, (copy_h_mode == 1) ? ((int64_t)n_tok * hc_dim) : hc_dim);
    }
    return st;
}

static PmStatus encode_m5_moe_nb(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                 int n_tok, int dim, int hc, int n_used, int n_ff_exp, int n_ff_sh, float scale,
                                 int sh_gu_has_lora, PmBuffer res_hc_buf, int64_t res_hc_off,
                                 const Q4F32Vec *opt_next_norm, int norm_last_only,
                                 int copy_h_mode, PmBuffer opt_h_copy, int64_t opt_h_copy_off) {
    const int total_slots = n_tok * n_used, sh_tot = n_tok * n_ff_sh;
    const int gu_rt = (n_ff_exp + 63) / 64, dn_rt = (dim + 63) / 64;
    const int64_t B = (int64_t)s->prefill_chunk;
    const int64_t mx_qs = 0, mx_ds = B * 16384LL, mx_sm = B * 17408LL, mx_sp = B * 19456LL;
    const int64_t sw_qs = B * 20480LL, sw_ds = B * 24576LL, sw_sm = B * 24832LL;
    int64_t cx_qs = 0, cx_ds = 0, cx_sm = 0;
    PmStatus st = encode_m5_quant_x(s, b, s->cur_x_buf, 0, n_tok, dim, 1, &cx_qs, &cx_ds, &cx_sm);
    if (st != PM_OK) return st;

    int sh_fast_dn = (!has_active_metal_2d_lora(s, &L->ffn_down_shexp) && (n_ff_sh & 31) == 0 &&
                      (L->ffn_down_shexp.type == QWEN4_INTERNAL_I4B || L->ffn_down_shexp.type == QWEN4_INTERNAL_Q8S));
    int sh_cat = (n_tok <= 8 && !sh_gu_has_lora && sh_fast_dn && L->ffn_gu_shexp_m5.present && n_ff_sh <= 512 &&
                  (int64_t)n_tok * 2 * n_ff_sh <= B * 512LL);
    st = encode_linear(s, b, &L->ffn_gate_inp_merged, s->cur_x_buf, 0, s->router_logits, 0, n_tok, 0);
    if (st != PM_OK) return st;
    if (sh_cat) {
        st = encode_linear(s, b, &L->ffn_gu_shexp_m5, s->cur_x_buf, 0, s->shexp_gate, 0, n_tok, 0);
    } else {
        st = encode_linear(s, b, &L->ffn_gate_shexp, s->cur_x_buf, 0, s->shexp_gate, 0, n_tok, 0);
        if (st == PM_OK) st = encode_linear(s, b, &L->ffn_up_shexp, s->cur_x_buf, 0, s->shexp_up, 0, n_tok, 0);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    if (n_tok == 1) {
        PmArg ar1[8] = {
            arg_f(scale), arg_v32(s->router_logits, 0, 257), arg_v32(s->route_ids, 0, 8),
            arg_v32(s->route_wts, 0, 8), arg_v32(s->shexp_scale, 0, 1),
            arg_v32(s->gather_tok, 0, 8), arg_v32(s->scatter_slot, 0, 8), arg_v32(s->active_exp, 0, 8)
        };
        st = q4_launch(s, b, s->kernels[K_MOE_ROUTE_1], 1, 32, 32, ar1, 8);
    } else {
        PmArg add[22] = {
            arg_i(n_tok), arg_i(n_used), arg_i(256), arg_i(257), arg_i(8),
            arg_i(2 * gu_rt), arg_i(dn_rt), arg_i(1), arg_f(scale),
            arg_v32(s->router_logits, 0, (int64_t)n_tok * 257), arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->route_wts, 0, total_slots), arg_v32(s->shexp_scale, 0, n_tok),
            arg_v32(s->moe_dedup_buf, 0, 16), arg_v32(s->moe_dedup_buf, 64, 64),
            arg_v32(s->moe_dedup_buf, 320, 65), arg_v32(s->moe_dedup_buf, 592, 64), arg_v32(s->moe_dedup_buf, 848, 64),
            arg_v32(s->gather_tok, 0, total_slots), arg_v32(s->scatter_slot, 0, total_slots),
            arg_v32(s->active_exp, 0, 512), arg_v32(s->indirect_buf, 0, 12)
        };
        st = pm_launch(b, s->kernels[K_DF_MOE_DEDUP_512], 1, 256, 256, add, 22);
    }
    if (st != PM_OK) return st;
    int64_t q2_qs = 0, q2_ds = 0, q2_sm = 0;
    m5_scr_q8_region(s, 2, &q2_qs, &q2_ds, &q2_sm);
    if (sh_fast_dn) {
        int64_t sh_blks = sh_tot / 32;
        int ilv = (sh_cat && n_tok > 1) ? n_ff_sh : 0;
        PmArg asw[12] = {
            arg_i(sh_blks), arg_i(L->ffn_down_shexp.type == QWEN4_INTERNAL_I4B ? L->ffn_down_shexp.m5_has_dmin : 0),
            arg_i(0), arg_i(ilv), arg_i(0), arg_v32(s->m5_ro_dummy_buf, 0, 8),
            arg_v32(s->shexp_gate, 0, sh_cat ? (2 * sh_tot) : sh_tot),
            (sh_cat && n_tok == 1) ? arg_v32(s->shexp_gate, (int64_t)n_ff_sh * 4, sh_tot)
                                   : (sh_cat ? arg_v32(s->m5_ro_dummy_buf, 0, 4) : arg_v32(s->shexp_up, 0, sh_tot)),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v8(s->x_bf16_scr, q2_qs, sh_tot), arg_v16(s->x_bf16_scr, q2_ds, sh_blks), arg_v32(s->x_bf16_scr, q2_sm, sh_blks)
        };
        st = q4_launch(s, b, s->kernels[K_M5_MOE_SWIGLU_Q8_1], (sh_blks + 7) / 8, 128, 128, asw, 12);
    } else {
        PmArg asw[4] = {
            arg_i(sh_tot), arg_v32(s->shexp_gate, 0, sh_tot),
            sh_cat ? arg_v32(s->shexp_gate, (int64_t)n_ff_sh * 4, sh_tot) : arg_v32(s->shexp_up, 0, sh_tot),
            arg_v32(s->shexp_swiglu, 0, sh_tot)
        };
        st = q4_launch(s, b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, asw, 4);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    const int use_pad8 = (n_tok > 1 && (int64_t)total_slots * 8 <= B * 8LL) ? 1 : 0;
    const int64_t slot_cap = use_pad8 ? ((int64_t)total_slots * 8) : (int64_t)total_slots;
    int64_t x_bpr = dim / 32, m_blks = (slot_cap * n_ff_exp) / 32;
    PmArg agn[14] = {
        arg_i(total_slots), arg_i(dim), arg_i(use_pad8),
        arg_v32(s->active_exp, 0, n_tok == 1 ? 8 : 512), arg_v32(s->indirect_buf, 0, 12),
        arg_v32(s->gather_tok, 0, total_slots),
        arg_v32(s->scatter_slot, 0, total_slots), arg_v32(s->moe_x_grp, mx_sp, total_slots),
        arg_v8(s->x_bf16_scr, cx_qs, (int64_t)n_tok * dim), arg_v16(s->x_bf16_scr, cx_ds, (int64_t)n_tok * x_bpr),
        arg_v32(s->x_bf16_scr, cx_sm, (int64_t)n_tok * x_bpr),
        arg_v8(s->moe_x_grp, mx_qs, slot_cap * dim), arg_v16(s->moe_x_grp, mx_ds, slot_cap * x_bpr),
        arg_v32(s->moe_x_grp, mx_sm, slot_cap * x_bpr)
    };
    st = q4_launch(s, b, s->kernels[K_M5_MOE_GATHER_Q8_1_NB], total_slots, 128, 128, agn, 14);
    if (st != PM_OK) return st;
    pm_barrier(b);
    if (sh_fast_dn) {
        const Q4GpuWeight *wd = &L->ffn_down_shexp;
        int r_t = (wd->rows + 63) / 64, sh_blks = sh_tot / 32;
        if (wd->type == QWEN4_INTERNAL_I4B) {
            PmArg am[11] = {
                arg_i(wd->rows), arg_i(wd->cols), arg_i(n_tok), arg_i(wd->m5_has_dmin),
                arg_v8(wd->buf, wd->byte_off, wd->nbytes), arg_v16(wd->ds_buf, wd->ds_byte_off, wd->ds_nbytes / 2),
                wd->m5_has_dmin ? arg_v16(wd->mn_buf, wd->mn_byte_off, wd->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
                arg_v8(s->x_bf16_scr, q2_qs, sh_tot), arg_v16(s->x_bf16_scr, q2_ds, sh_blks),
                wd->m5_has_dmin ? arg_v32(s->x_bf16_scr, q2_sm, sh_blks) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
                arg_v32(s->shexp_out, 0, (int64_t)n_tok * wd->rows)
            };
            st = q4_launch(s, b, s->kernels[K_M5_MM_I4B_8], r_t, 128, 128, am, 11);
        } else {
            PmArg am[8] = {
                arg_i(wd->rows), arg_i(wd->cols), arg_i(n_tok),
                arg_v8(wd->buf, wd->byte_off, wd->nbytes), arg_v16(wd->ds_buf, wd->ds_byte_off, wd->ds_nbytes / 2),
                arg_v8(s->x_bf16_scr, q2_qs, sh_tot), arg_v16(s->x_bf16_scr, q2_ds, sh_blks),
                arg_v32(s->shexp_out, 0, (int64_t)n_tok * wd->rows)
            };
            st = q4_launch(s, b, s->kernels[K_M5_MM_Q8S_8], r_t, 128, 128, am, 8);
        }
    } else {
        st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
    }
    if (st != PM_OK) return st;

    const Q4GpuWeight *wgu = &L->ffn_gu_exps_m5, *wdn = &L->ffn_down_exps;
    const int use_hybrid_gu = (n_tok >= 2 && n_tok <= 8 && (dim & 1023) == 0 &&
                               (wgu->byte_off & 3) == 0 && (mx_qs & 3) == 0 &&
                               !getenv("QWEN4_NO_M5_MOE_GU_SDOT")) ? 1 : 0;
    if (use_hybrid_gu) {
        PmArg agh[14] = {
            arg_i(n_ff_exp), arg_i(dim), arg_i(use_pad8), arg_v32(s->active_exp, 0, 512),
            arg_v8(wgu->buf, wgu->byte_off, wgu->nbytes),
            arg_v32(wgu->buf, wgu->byte_off, wgu->nbytes / 4),
            arg_v16(wgu->ds_buf, wgu->ds_byte_off, wgu->ds_nbytes / 2),
            arg_v16(wgu->mn_buf, wgu->mn_byte_off, wgu->mn_nbytes / 2),
            arg_v8(s->moe_x_grp, mx_qs, slot_cap * dim),
            arg_v32(s->moe_x_grp, mx_qs, (slot_cap * dim) / 4),
            arg_v16(s->moe_x_grp, mx_ds, slot_cap * x_bpr),
            arg_v32(s->moe_x_grp, mx_sm, slot_cap * x_bpr),
            arg_v32(s->moe_gate_grp, 0, slot_cap * n_ff_exp),
            arg_v32(s->moe_swiglu_grp, 0, slot_cap * n_ff_exp)
        };
        st = pm_launch_indirect(b, s->kernels[K_M5_MOE_GU_I4B_HYBRID_NB], 2 * total_slots * gu_rt, s->indirect_buf, 0, 128, agh, 14);
    } else {
        PmArg agu[12] = {
            arg_i(n_ff_exp), arg_i(dim), arg_i(use_pad8), arg_v32(s->active_exp, 0, n_tok == 1 ? 8 : 512),
            arg_v8(wgu->buf, wgu->byte_off, wgu->nbytes), arg_v16(wgu->ds_buf, wgu->ds_byte_off, wgu->ds_nbytes / 2),
            arg_v16(wgu->mn_buf, wgu->mn_byte_off, wgu->mn_nbytes / 2),
            arg_v8(s->moe_x_grp, mx_qs, slot_cap * dim), arg_v16(s->moe_x_grp, mx_ds, slot_cap * x_bpr),
            arg_v32(s->moe_x_grp, mx_sm, slot_cap * x_bpr),
            arg_v32(s->moe_gate_grp, 0, slot_cap * n_ff_exp), arg_v32(s->moe_swiglu_grp, 0, slot_cap * n_ff_exp)
        };
        st = (n_tok == 1) ? q4_launch(s, b, s->kernels[K_M5_MOE_GU_I4B_NB], 16 * gu_rt, 128, 128, agu, 12)
                          : pm_launch_indirect(b, s->kernels[K_M5_MOE_GU_I4B_NB], 2 * total_slots * gu_rt, s->indirect_buf, 0, 128, agu, 12);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg amsw[12] = {
        arg_i(m_blks), arg_i(wdn->type == QWEN4_INTERNAL_I4B ? 1 : 0), arg_i(0), arg_i(0),
        arg_i(use_pad8 ? (8 * (n_ff_exp / 32)) : 0), arg_v32(s->indirect_buf, 0, 12),
        arg_v32(s->moe_gate_grp, 0, slot_cap * n_ff_exp), arg_v32(s->moe_swiglu_grp, 0, slot_cap * n_ff_exp),
        arg_v32(s->dummy_buf, 0, 4),
        arg_v8(s->moe_x_grp, sw_qs, slot_cap * n_ff_exp), arg_v16(s->moe_x_grp, sw_ds, m_blks), arg_v32(s->moe_x_grp, sw_sm, m_blks)
    };
    st = q4_launch(s, b, s->kernels[K_M5_MOE_SWIGLU_Q8_1], (m_blks + 7) / 8, 128, 128, amsw, 12);
    if (st != PM_OK) return st;
    pm_barrier(b);

    if (wdn->type == QWEN4_INTERNAL_I4B) {
        PmArg adn[11] = {
            arg_i(dim), arg_i(n_ff_exp), arg_i(use_pad8), arg_v32(s->active_exp, 0, n_tok == 1 ? 8 : 512),
            arg_v8(wdn->buf, wdn->byte_off, wdn->nbytes), arg_v16(wdn->ds_buf, wdn->ds_byte_off, wdn->ds_nbytes / 2),
            arg_v16(wdn->mn_buf, wdn->mn_byte_off, wdn->mn_nbytes / 2),
            arg_v8(s->moe_x_grp, sw_qs, slot_cap * n_ff_exp), arg_v16(s->moe_x_grp, sw_ds, m_blks),
            arg_v32(s->moe_x_grp, sw_sm, m_blks), arg_v32(s->moe_slot_out, 0, slot_cap * dim)
        };
        st = (n_tok == 1) ? q4_launch(s, b, s->kernels[K_M5_MOE_DN_I4B_NB], 8 * dn_rt, 128, 128, adn, 11)
                          : pm_launch_indirect(b, s->kernels[K_M5_MOE_DN_I4B_NB], total_slots * dn_rt, s->indirect_buf, 12, 128, adn, 11);
    } else {
        PmArg adn[9] = {
            arg_i(dim), arg_i(n_ff_exp), arg_i(use_pad8), arg_v32(s->active_exp, 0, n_tok == 1 ? 8 : 512),
            arg_v8(wdn->buf, wdn->byte_off, wdn->nbytes), arg_v16(wdn->ds_buf, wdn->ds_byte_off, wdn->ds_nbytes / 2),
            arg_v8(s->moe_x_grp, sw_qs, slot_cap * n_ff_exp), arg_v16(s->moe_x_grp, sw_ds, m_blks),
            arg_v32(s->moe_slot_out, 0, slot_cap * dim)
        };
        st = (n_tok == 1) ? q4_launch(s, b, s->kernels[K_M5_MOE_DN_Q8S_NB], 8 * dn_rt, 128, 128, adn, 9)
                          : pm_launch_indirect(b, s->kernels[K_M5_MOE_DN_Q8S_NB], total_slots * dn_rt, s->indirect_buf, 12, 128, adn, 9);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);
    return encode_m5_moe_combine_tail(s, b, n_tok, dim, n_used, hc, slot_cap, s->moe_x_grp, mx_sp,
                                      res_hc_buf, res_hc_off, opt_next_norm, norm_last_only,
                                      copy_h_mode, opt_h_copy, opt_h_copy_off);
}

static PmStatus encode_m5_moe_batch(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                    int n_tok, int dim, int hc, int n_used, int n_ff_exp, int n_ff_sh, float scale,
                                    const Q4MetalLoraBind *b_gate, const Q4MetalLoraBind *b_up, const Q4MetalLoraBind *b_down,
                                    PmBuffer res_hc_buf, int64_t res_hc_off,
                                    const Q4F32Vec *opt_next_norm, int norm_last_only,
                                    int copy_h_mode, PmBuffer opt_h_copy, int64_t opt_h_copy_off) {
    const int total_slots = n_tok * n_used, sh_tot = n_tok * n_ff_sh;
    const int64_t B = (int64_t)s->prefill_chunk, x_bpr = dim / 32;
    const int64_t mx_qs = 0, mx_ds = B * 16384LL, mx_sm = B * 17408LL;
    const int64_t sw_qs = B * 20480LL, sw_ds = B * 24576LL, sw_sm = B * 24832LL;
    const int n_hist_tiles = (total_slots + 255) / 256;
    const int64_t off_lrank = 32768LL * 4LL, off_tm16 = 65536LL * 4LL, off_tm32 = 69632LL * 4LL, off_spos = 71680LL * 4LL, off_tm128 = 104448LL * 4LL;
    int64_t cx_qs = 0, cx_ds = 0, cx_sm = 0;
    PmStatus st = encode_m5_quant_x(s, b, s->cur_x_buf, 0, n_tok, dim, 1, &cx_qs, &cx_ds, &cx_sm);
    if (st != PM_OK) return st;

    const Q4GpuWeight *w_rt256 = L->ffn_gate_inp_bf16.present ? &L->ffn_gate_inp_bf16 : &L->ffn_gate_inp;
    const int sh_cat_b = (!has_active_metal_2d_lora(s, &L->ffn_gate_shexp) && !has_active_metal_2d_lora(s, &L->ffn_up_shexp) &&
                          !has_active_metal_2d_lora(s, &L->ffn_down_shexp) && L->ffn_gu_shexp_m5.present && (n_ff_sh & 31) == 0 &&
                          (L->ffn_down_shexp.type == QWEN4_INTERNAL_I4B || L->ffn_down_shexp.type == QWEN4_INTERNAL_Q8S) &&
                          (int64_t)n_tok * 2 * n_ff_sh <= B * 8LL * n_ff_exp);
    Q4LoraPendingB lora_pend[3];
    int n_lora_pend = 0;
    st = encode_linear_defer_b(s, b, w_rt256, s->cur_x_buf, 0, s->router_logits, 0, n_tok, 0, lora_pend, &n_lora_pend, 3);
    if (st == PM_OK) {
        if (sh_cat_b) st = encode_linear_defer_b(s, b, &L->ffn_gu_shexp_m5, s->cur_x_buf, 0, s->moe_gate_grp, 0, n_tok, 0, lora_pend, &n_lora_pend, 3);
        else {
            st = encode_linear_defer_b(s, b, &L->ffn_gate_shexp, s->cur_x_buf, 0, s->shexp_gate, 0, n_tok, 0, lora_pend, &n_lora_pend, 3);
            if (st == PM_OK) st = encode_linear_defer_b(s, b, &L->ffn_up_shexp, s->cur_x_buf, 0, s->shexp_up, 0, n_tok, 0, lora_pend, &n_lora_pend, 3);
        }
    }
    if (st == PM_OK) st = encode_lora_flush_b(s, b, n_tok, lora_pend, n_lora_pend);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a_rt[10] = {
        arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_f(scale),
        arg_v32(s->router_logits, 0, (int64_t)n_tok * 256), arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
        arg_v32(s->f32_weights_buf, L->ffn_gate_inp_shexp.f32_off, dim),
        arg_v32(s->route_ids, 0, total_slots), arg_v32(s->route_wts, 0, total_slots), arg_v32(s->shexp_scale, 0, n_tok)
    };
    st = pm_launch(b, s->kernels[K_MOE_ROUTE], n_tok, 256, 256, a_rt, 10);
    if (st == PM_OK) {
        if (sh_cat_b) {
            int64_t q2_qs = 0, q2_ds = 0, q2_sm = 0, sh_blks = (int64_t)sh_tot / 32;
            m5_scr_q8_region(s, 2, &q2_qs, &q2_ds, &q2_sm);
            PmArg aswb[12] = {
                arg_i(sh_blks), arg_i(L->ffn_down_shexp.type == QWEN4_INTERNAL_I4B ? L->ffn_down_shexp.m5_has_dmin : 0),
                arg_i(0), arg_i(n_ff_sh), arg_i(0), arg_v32(s->m5_ro_dummy_buf, 0, 8),
                arg_v32(s->moe_gate_grp, 0, 2LL * sh_tot), arg_v32(s->m5_ro_dummy_buf, 0, 4), arg_v32(s->dummy_buf, 0, 4),
                arg_v8(s->x_bf16_scr, q2_qs, sh_tot), arg_v16(s->x_bf16_scr, q2_ds, sh_blks), arg_v32(s->x_bf16_scr, q2_sm, sh_blks)
            };
            st = pm_launch(b, s->kernels[K_M5_MOE_SWIGLU_Q8_1], (sh_blks + 7) / 8, 128, 128, aswb, 12);
            if (st == PM_OK) { s->m5_reg2_src_buf = s->shexp_swiglu; s->m5_reg2_ntok = n_tok; s->m5_reg2_cols = n_ff_sh; }
        } else {
            PmArg a_sw[4] = { arg_i(sh_tot), arg_v32(s->shexp_gate, 0, sh_tot), arg_v32(s->shexp_up, 0, sh_tot), arg_v32(s->shexp_swiglu, 0, sh_tot) };
            st = pm_launch(b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, a_sw, 4);
        }
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a_hist[4] = { arg_i(total_slots), arg_v32(s->route_ids, 0, total_slots), arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256), arg_v32(s->moe_hist_buf, off_lrank, total_slots) };
    st = pm_launch(b, s->kernels[K_MOE_HIST], n_hist_tiles, 256, 256, a_hist, 4);
    if (st == PM_OK) st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a_scan[11] = {
        arg_i(n_hist_tiles), arg_i(n_ff_exp), arg_i(dim), arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256),
        arg_v32(s->exp_cnt, 0, 256), arg_v32(s->exp_off, 0, 256), arg_v32(s->moe_hist_buf, off_tm16, 4096),
        arg_v32(s->moe_hist_buf, off_tm32, 2048), arg_v32(s->mma_tiles, 0, 1024), arg_v32(s->moe_hist_buf, off_tm128, 1024), arg_v32(s->indirect_buf, 0, 30)
    };
    st = pm_launch(b, s->kernels[K_MOE_SCAN_4096], 1, 256, 256, a_scan, 11);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a_pl[15] = {
        arg_i(total_slots), arg_i(n_used), arg_i(dim),
        arg_v32(s->route_ids, 0, total_slots), arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256), arg_v32(s->moe_hist_buf, off_lrank, total_slots),
        arg_v8(s->x_bf16_scr, cx_qs, (int64_t)n_tok * dim), arg_v16(s->x_bf16_scr, cx_ds, (int64_t)n_tok * x_bpr), arg_v32(s->x_bf16_scr, cx_sm, (int64_t)n_tok * x_bpr),
        arg_v32(s->gather_tok, 0, total_slots), arg_v32(s->scatter_slot, 0, total_slots), arg_v32(s->moe_hist_buf, off_spos, total_slots),
        arg_v8(s->moe_x_grp, mx_qs, (int64_t)total_slots * dim), arg_v16(s->moe_x_grp, mx_ds, (int64_t)total_slots * x_bpr), arg_v32(s->moe_x_grp, mx_sm, (int64_t)total_slots * x_bpr)
    };
    st = pm_launch(b, s->kernels[K_M5_MOE_PLACE_Q8_1], total_slots, 128, 128, a_pl, 15);
    if (st != PM_OK) return st;
    pm_barrier(b);

    const int use_128_moe = 0;
    const int use_64 = (!use_128_moe && n_tok >= 384) ? 1 : 0;
    const int split_gu64 = (use_64 && (n_ff_exp & 63) == 0) ? 1 : 0;
    PmBuffer tmt_buf = use_128_moe ? s->moe_hist_buf : (use_64 ? s->mma_tiles : s->moe_hist_buf);
    int64_t off_tmt = use_128_moe ? off_tm128 : (use_64 ? 0 : off_tm16);
    int64_t cnt_tmt = (use_128_moe || use_64) ? 1024 : 4096;
    int64_t ind_gu = use_128_moe ? 96 : (use_64 ? (split_gu64 ? 24 : 72) : 0);
    int64_t ind_dn = use_128_moe ? 108 : (use_64 ? 84 : 12);
    int max_tm = 256 + (use_128_moe ? ((total_slots + 127) / 128) : (use_64 ? ((total_slots + 63) / 64) : ((total_slots + 15) / 16)));
    int gu_rt_b = ((n_ff_exp + 63) / 64) * (split_gu64 ? 2 : 1);
    const Q4GpuWeight *wgu = &L->ffn_gu_exps_m5, *wdn = &L->ffn_down_exps;
    int64_t hid_elems = (int64_t)total_slots * n_ff_exp, m_blks = hid_elems / 32;
    PmArg agu[13] = {
        arg_i(n_ff_exp), arg_i(dim), arg_v32(tmt_buf, off_tmt, cnt_tmt), arg_v32(s->exp_cnt, 0, 256), arg_v32(s->exp_off, 0, 256),
        arg_v8(wgu->buf, wgu->byte_off, wgu->nbytes), arg_v16(wgu->ds_buf, wgu->ds_byte_off, wgu->ds_nbytes / 2), arg_v16(wgu->mn_buf, wgu->mn_byte_off, wgu->mn_nbytes / 2),
        arg_v8(s->moe_x_grp, mx_qs, (int64_t)total_slots * dim), arg_v16(s->moe_x_grp, mx_ds, (int64_t)total_slots * x_bpr), arg_v32(s->moe_x_grp, mx_sm, (int64_t)total_slots * x_bpr),
        arg_v32(s->moe_gate_grp, 0, hid_elems), arg_v32(s->moe_swiglu_grp, 0, hid_elems)
    };
    int gu_ki = use_128_moe ? K_M5_MOE_MM_I4B_GU_128 : (use_64 ? K_M5_MOE_MM_I4B_GU_64 : K_M5_MOE_MM_I4B_GU_16);
    st = pm_launch_indirect(b, s->kernels[gu_ki], max_tm * gu_rt_b, s->indirect_buf, ind_gu, 128, agu, 13);
    if (st != PM_OK) return st;
    pm_barrier(b);

    if (b_gate && (st = encode_moe_lora_3d(s, b, b_gate, total_slots, 1, 0, s->cur_x_buf, (int64_t)n_tok * dim, s->moe_gate_grp, hid_elems)) != PM_OK) return st;
    if (b_up   && (st = encode_moe_lora_3d(s, b, b_up,   total_slots, 1, 0, s->cur_x_buf, (int64_t)n_tok * dim, s->moe_swiglu_grp, hid_elems)) != PM_OK) return st;

    PmArg amsw[12] = {
        arg_i(m_blks), arg_i(wdn->type == QWEN4_INTERNAL_I4B ? 1 : 0), arg_i(b_down != NULL ? 1 : 0),
        arg_i(0), arg_i(0), arg_v32(s->m5_ro_dummy_buf, 0, 8),
        arg_v32(s->moe_gate_grp, 0, hid_elems), arg_v32(s->moe_swiglu_grp, 0, hid_elems),
        b_down ? arg_v32(s->moe_swiglu_grp, 0, hid_elems) : arg_v32(s->dummy_buf, 0, 4),
        arg_v8(s->moe_x_grp, sw_qs, hid_elems), arg_v16(s->moe_x_grp, sw_ds, m_blks), arg_v32(s->moe_x_grp, sw_sm, m_blks)
    };
    st = pm_launch(b, s->kernels[K_M5_MOE_SWIGLU_Q8_1], (m_blks + 7) / 8, 128, 128, amsw, 12);
    if (st != PM_OK) return st;
    pm_barrier(b);

    if (wdn->type == QWEN4_INTERNAL_I4B) {
        PmArg adn[12] = {
            arg_i(dim), arg_i(n_ff_exp), arg_v32(tmt_buf, off_tmt, cnt_tmt), arg_v32(s->exp_cnt, 0, 256), arg_v32(s->exp_off, 0, 256),
            arg_v8(wdn->buf, wdn->byte_off, wdn->nbytes), arg_v16(wdn->ds_buf, wdn->ds_byte_off, wdn->ds_nbytes / 2), arg_v16(wdn->mn_buf, wdn->mn_byte_off, wdn->mn_nbytes / 2),
            arg_v8(s->moe_x_grp, sw_qs, hid_elems), arg_v16(s->moe_x_grp, sw_ds, m_blks), arg_v32(s->moe_x_grp, sw_sm, m_blks),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
        };
        int dn_ki = use_128_moe ? K_M5_MOE_MM_I4B_DN_128 : (use_64 ? K_M5_MOE_MM_I4B_DN_64 : K_M5_MOE_MM_I4B_DN_16);
        st = pm_launch_indirect(b, s->kernels[dn_ki], max_tm * ((dim + 63) / 64), s->indirect_buf, ind_dn, 128, adn, 12);
    } else {
        PmArg adn[10] = {
            arg_i(dim), arg_i(n_ff_exp), arg_v32(tmt_buf, off_tmt, cnt_tmt), arg_v32(s->exp_cnt, 0, 256), arg_v32(s->exp_off, 0, 256),
            arg_v8(wdn->buf, wdn->byte_off, wdn->nbytes), arg_v16(wdn->ds_buf, wdn->ds_byte_off, wdn->ds_nbytes / 2),
            arg_v8(s->moe_x_grp, sw_qs, hid_elems), arg_v16(s->moe_x_grp, sw_ds, m_blks),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
        };
        int dn_ki = use_128_moe ? K_M5_MOE_MM_Q8S_DN_128 : (use_64 ? K_M5_MOE_MM_Q8S_DN_64 : K_M5_MOE_MM_Q8S_DN_16);
        st = pm_launch_indirect(b, s->kernels[dn_ki], max_tm * ((dim + 63) / 64), s->indirect_buf, ind_dn, 128, adn, 10);
    }
    if (st != PM_OK) return st;
    pm_barrier(b);
    if (b_down && (st = encode_moe_lora_3d(s, b, b_down, total_slots, 0, 0, s->moe_swiglu_grp, hid_elems, s->moe_slot_out, (int64_t)total_slots * dim)) != PM_OK) return st;
    return encode_m5_moe_combine_tail(s, b, n_tok, dim, n_used, hc, (int64_t)total_slots, s->moe_hist_buf, off_spos,
                                      res_hc_buf, res_hc_off, opt_next_norm, norm_last_only,
                                      copy_h_mode, opt_h_copy, opt_h_copy_off);
}

static PmStatus encode_moe_layer(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L, int il, int n_tok,
                                 PmBuffer res_hc_buf, int64_t res_hc_off,
                                 const Q4F32Vec *opt_next_norm, int norm_last_only,
                                 int copy_h_mode, PmBuffer opt_h_copy, int64_t opt_h_copy_off) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int n_used = (int)hp->n_expert_used;
    const int n_ff_exp = (int)(hp->n_ff_exp_arr[il] > 0 ? hp->n_ff_exp_arr[il] : hp->n_ff_exp);
    const int n_ff_sh = (int)hp->n_ff_shexp;
    const float scale = hp->has_expert_weights_scale ? hp->expert_weights_scale : 1.0f;
    const int total_slots = n_tok * n_used;
    const int sh_tot = n_tok * n_ff_sh;
    PmStatus st;
    const Q4MetalLoraBind *b_gate = find_metal_moe_lora_bind(s, &L->ffn_gate_exps);
    const Q4MetalLoraBind *b_up   = find_metal_moe_lora_bind(s, &L->ffn_up_exps);
    const Q4MetalLoraBind *b_down = find_metal_moe_lora_bind(s, &L->ffn_down_exps);
    const int has_moe_lora = (b_gate != NULL || b_up != NULL || b_down != NULL);

    s->shexp_q8_ntok = 0;
    if (s->cartridge_active && il >= 0 && il < (int)hp->n_layer) {
        const Q4GpuWeight *w_rt_q = L->ffn_gate_inp_bf16.present ? &L->ffn_gate_inp_bf16 : &L->ffn_gate_inp;
        st = encode_linear(s, b, w_rt_q, s->cur_x_buf, 0, s->router_logits, 0, n_tok, 0);
        if (st == PM_OK) st = encode_linear(s, b, &L->ffn_gate_shexp, s->cur_x_buf, 0, s->shexp_gate, 0, n_tok, 0);
        if (st == PM_OK) st = encode_linear(s, b, &L->ffn_up_shexp,   s->cur_x_buf, 0, s->shexp_up,   0, n_tok, 0);
        if (st != PM_OK) return st;
        pm_barrier(b);

        int drop_col = -1;
        if (!s->q4c1_drop_in_decode) {
            if (s->q4c1_drop_prefill_cols + n_tok <= Q4C1_DROP_CAP_PREFILL) drop_col = s->q4c1_drop_prefill_cols;
        } else {
            if (s->q4c1_drop_decode_cols + n_tok <= Q4C1_DROP_CAP_DECODE) drop_col = Q4C1_DROP_CAP_PREFILL + s->q4c1_drop_decode_cols;
        }
        PmBuffer drop_buf = (drop_col >= 0 && s->q4c1_dropped_buf) ? s->q4c1_dropped_buf : s->q4c1_drop_scr_buf;
        int64_t  drop_off = (drop_col >= 0 && s->q4c1_dropped_buf)
                          ? (((int64_t)il * (int64_t)Q4C1_DROP_STRIDE + (int64_t)drop_col) * 4LL)
                          : 0LL;

        PmArg a_qrt[12] = {
            arg_i((int)hp->n_expert), arg_i(n_used), arg_i(dim), arg_f(scale),
            arg_v32(s->router_logits, 0, (int64_t)n_tok * hp->n_expert),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->f32_weights_buf, L->ffn_gate_inp_shexp.f32_off, dim),
            arg_v32(s->q4c1_widths_buf, (int64_t)il * 256LL * 4LL, hp->n_expert),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->route_wts, 0, total_slots),
            arg_v32(s->shexp_scale, 0, n_tok),
            arg_v32(drop_buf, drop_off, n_tok)
        };
        st = pm_launch(b, s->kernels[K_Q4C1_MOE_ROUTER], n_tok, 256, 256, a_qrt, 12);
        if (st != PM_OK) return st;

        PmArg a_qsw[4] = {
            arg_i(sh_tot),
            arg_v32(s->shexp_gate, 0, sh_tot),
            arg_v32(s->shexp_up, 0, sh_tot),
            arg_v32(s->shexp_swiglu, 0, sh_tot)
        };
        st = pm_launch(b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, a_qsw, 4);
        if (st != PM_OK) return st;
        pm_barrier(b);

        int max_w_il = (s->q4c1_layer_max_width[il] > 0) ? (int)s->q4c1_layer_max_width[il] : 16;
        if (max_w_il > n_ff_exp) max_w_il = n_ff_exp;
        int64_t l_slots = s->q4c1_layer_padded_slots[il];
        int64_t l_start = s->q4c1_layer_slot_start[il];
        int64_t rb      = s->q4c1_row_bytes;
        int64_t plane_b = s->q4c1_padded_channels * rb;
        int64_t l_off_b = l_start * rb;
        int64_t l_u16   = (l_slots > 0) ? ((l_slots * rb) / 2) : 2;

        if (l_slots > 0) {
            int gu_items = total_slots * ((max_w_il + 15) / 16);
            PmArg a_qgu[13] = {
                arg_i(n_used), arg_i(dim), arg_i(max_w_il),
                arg_i((int)s->q4c1_quant_type), arg_i((int)s->q4c1_quant_type),
                arg_v16(s->q4c1_slab_buf, 0LL * plane_b + l_off_b, l_u16),
                arg_v16(s->q4c1_slab_buf, 1LL * plane_b + l_off_b, l_u16),
                arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
                arg_v32(s->q4c1_offsets_buf, (int64_t)il * 256LL * 4LL, hp->n_expert),
                arg_v32(s->q4c1_widths_buf,  (int64_t)il * 256LL * 4LL, hp->n_expert),
                arg_v32(s->route_ids, 0, total_slots),
                arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * max_w_il)
            };
            st = pm_launch(b, s->kernels[K_Q4C1_MOE_UP_GATE], gu_items, 128, 128, a_qgu, 13);
            if (st != PM_OK) return st;
        }

        st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
        if (st != PM_OK) return st;
        if (L->q4c1_down_shexp_fused.present) {
            pm_barrier(b);
            st = encode_linear_raw(s, b, &L->q4c1_down_shexp_fused, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 1);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);

        int dn_items = total_slots * ((dim + 255) / 256);
        int64_t dnt_off = (l_slots > 0) ? (2LL * plane_b + l_off_b) : 0LL;
        PmArg a_qdn[11] = {
            arg_i(n_used), arg_i(dim), arg_i(max_w_il), arg_i((int)s->q4c1_quant_type),
            arg_v16(s->q4c1_slab_buf, dnt_off, l_u16),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->q4c1_offsets_buf, (int64_t)il * 256LL * 4LL, hp->n_expert),
            arg_v32(s->q4c1_widths_buf,  (int64_t)il * 256LL * 4LL, hp->n_expert),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * max_w_il),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
        };
        st = pm_launch(b, s->kernels[K_Q4C1_MOE_DOWN_SLOT], dn_items, 32, 32, a_qdn, 11);
        if (st != PM_OK) return st;
        pm_barrier(b);

        if (il == (int)hp->n_layer - 1 && drop_col >= 0) {
            if (!s->q4c1_drop_in_decode) s->q4c1_drop_prefill_cols += n_tok;
            else                         s->q4c1_drop_decode_cols  += n_tok;
        }
        goto wave_m5_combine;
    }
    const int rt_has_lora = has_metal_lora_2d(s, &L->ffn_gate_inp) ||
                            has_metal_lora_2d(s, &L->ffn_gate_inp_bf16);
    const int sh_gu_has_lora = has_metal_lora_2d(s, &L->ffn_gate_shexp) ||
                               has_metal_lora_2d(s, &L->ffn_up_shexp);
    if (s->m5_mode && (dim & 31) == 0 && dim <= 2048 && (n_ff_exp & 31) == 0 && n_ff_exp <= 512 &&
        n_used == 8 && total_slots <= 32768 && L->ffn_gu_exps_m5.present &&
        L->ffn_gu_exps_m5.type == QWEN4_INTERNAL_I4B &&
        (L->ffn_down_exps.type == QWEN4_INTERNAL_I4B || L->ffn_down_exps.type == QWEN4_INTERNAL_Q8S)) {
        if (!has_moe_lora && !rt_has_lora && n_tok <= 8 && hp->n_expert == 256 && L->ffn_gate_inp_merged.present) {
            return encode_m5_moe_nb(s, b, L, n_tok, dim, hc, n_used, n_ff_exp, n_ff_sh, scale, sh_gu_has_lora,
                                    res_hc_buf, res_hc_off, opt_next_norm, norm_last_only, copy_h_mode, opt_h_copy, opt_h_copy_off);
        }
        if (hp->n_expert == 256) {
            return encode_m5_moe_batch(s, b, L, n_tok, dim, hc, n_used, n_ff_exp, n_ff_sh, scale, b_gate, b_up, b_down,
                                       res_hc_buf, res_hc_off, opt_next_norm, norm_last_only, copy_h_mode, opt_h_copy, opt_h_copy_off);
        }
    }
    const int moe_mv_lim = (m4_verify_mm_tok(s, n_tok) && n_tok >= s->use_m4_moe_mm_min) ? (s->use_m4_moe_mm_min - 1)
                         : (m4_batch_mm_on(s) ? 4 : 8);
    int moe_gu_q4s4 = (L->ffn_gate_exps.q4s4_buf != NULL && L->ffn_up_exps.q4s4_buf != NULL &&
                       (L->ffn_gate_exps.q4s4_byte_off & 15) == 0 && (L->ffn_up_exps.q4s4_byte_off & 15) == 0);
    int moe_dn_q4s4 = (L->ffn_down_exps.q4s4_buf != NULL && (L->ffn_down_exps.q4s4_byte_off & 15) == 0);
    int moe_dn_q6s4 = (L->ffn_down_exps.q6s4_buf != NULL && (L->ffn_down_exps.q6s4_byte_off & 15) == 0);
    int can_fast_moe = (!has_moe_lora && n_tok <= moe_mv_lim && n_used == 8 && (dim & 255) == 0 && (n_ff_exp & 255) == 0 &&
                        (moe_gu_q4s4 ||
                         (L->ffn_gate_exps.type == QWEN4_GGML_Q4_K && L->ffn_up_exps.type == QWEN4_GGML_Q4_K &&
                          L->ffn_gate_exps.buf != NULL && L->ffn_up_exps.buf != NULL &&
                          (L->ffn_gate_exps.byte_off & 15) == 0 && (L->ffn_up_exps.byte_off & 15) == 0)) &&
                        (moe_dn_q4s4 || moe_dn_q6s4 ||
                         (L->ffn_down_exps.type == QWEN4_GGML_Q4_K && L->ffn_down_exps.buf != NULL && (L->ffn_down_exps.byte_off & 15) == 0) ||
                         (L->ffn_down_exps.type == QWEN4_GGML_Q6_K && L->ffn_down_exps.buf != NULL)));
    int use_merged_rt = (can_fast_moe && !rt_has_lora && L->ffn_gate_inp_merged.present &&
                         (L->ffn_gate_inp_merged.byte_off & 15) == 0);
    int fast_moe_ok = use_merged_rt;
    const Q4GpuWeight *w_rt = use_merged_rt ? &L->ffn_gate_inp_merged
                            : (L->ffn_gate_inp_bf16.present ? &L->ffn_gate_inp_bf16 : &L->ffn_gate_inp);
    int shexp_q4s4 = (!sh_gu_has_lora && n_tok <= moe_mv_lim && (dim & 255) == 0 && (n_ff_sh & 31) == 0 &&
                      L->ffn_gate_shexp.q4s4_buf != NULL && L->ffn_up_shexp.q4s4_buf != NULL &&
                      (L->ffn_gate_shexp.q4s4_byte_off & 15) == 0 && (L->ffn_up_shexp.q4s4_byte_off & 15) == 0);
    int fuse_shexp_gu = shexp_q4s4 ||
                        (!sh_gu_has_lora && n_tok <= moe_mv_lim && (dim & 255) == 0 &&
                         L->ffn_gate_shexp.type == QWEN4_GGML_Q4_K && L->ffn_up_shexp.type == QWEN4_GGML_Q4_K &&
                         L->ffn_gate_shexp.buf != NULL && L->ffn_up_shexp.buf != NULL &&
                         (L->ffn_gate_shexp.byte_off & 15) == 0 && (L->ffn_up_shexp.byte_off & 15) == 0);

    int gu_rt = moe_gu_q4s4 ? ((n_ff_exp + 15) / 16) : ((n_ff_exp + 7) / 8);
    int dn_rt = (dim + 15) / 16;
    int fuse_dn_comb_1 = (n_tok == 1 && fast_moe_ok && moe_gu_q4s4 && (moe_dn_q4s4 || moe_dn_q6s4) &&
                          !has_moe_lora && !has_active_metal_2d_lora(s, &L->ffn_down_shexp) &&
                          n_used == 8 && dim == 2048 && hc == 4 && s->hc_q8s4_buf != NULL);
    int fuse_route_gu_1 = (n_tok == 1 && fast_moe_ok && moe_gu_q4s4);

    if ((shexp_q4s4 || (fast_moe_ok && moe_gu_q4s4) || w_rt->q8s4_buf != NULL ||
         L->ffn_gate_shexp.q8s4_buf != NULL || L->ffn_up_shexp.q8s4_buf != NULL) &&
        s->cur_x_q8_ntok != n_tok) {
        st = encode_quantize_q8_1(s, b, s->cur_x_buf, 0, (int64_t)n_tok * dim, s->cur_x_qs, s->cur_x_dm);
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->cur_x_q8_ntok = n_tok;
        s->cur_x_q8_is_16 = 0;
    }

    const int x_q8_16 = s->cur_x_q8_is_16 ? 1 : 0;
    const int64_t x_dm_cnt = x_q8_16 ? ((int64_t)n_tok * (dim / 16)) : ((int64_t)n_tok * (dim / 32));

    if (!s->m5_mode && !s->m5_tensorops_ok && !s->m5_selftest_failed && !fuse_shexp_gu && pm_is_m4() && (n_tok > 8 || m4_verify_mm_tok(s, n_tok)) &&
        (s->x_bf16_src_buf != s->cur_x_buf || s->cur_x_bf16_ntok != n_tok) &&
        (int64_t)n_tok * dim <= (int64_t)s->prefill_chunk * 16384) {
        int64_t xc = (int64_t)n_tok * dim;
        PmArg ac[3] = { arg_i(xc), arg_v32(s->cur_x_buf, 0, xc), arg_v16(s->x_bf16_scr, 0, xc) };
        st = pm_launch(b, s->kernels[K_F32_TO_BF16], (xc + 1023) / 1024, 256, 256, ac, 3);
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->x_bf16_src_buf = s->cur_x_buf;
        s->cur_x_bf16_ntok = n_tok;
    }

    /* Wave M1 (CONCURRENT, 0 barrier between w_rt and shexp_gu!): 65-TG Router || 32-TG shexp_gu! */
    st = encode_linear(s, b, w_rt, s->cur_x_buf, 0, s->router_logits, 0, n_tok, 0);
    if (st != PM_OK) return st;
    if (shexp_q4s4) {
        const int emit_sh_q8 = (L->ffn_down_shexp.q4s4_buf != NULL ||
                                L->ffn_down_shexp.q6s4_buf != NULL ||
                                L->ffn_down_shexp.q8s4_buf != NULL) ? 1 : 0;
        const int sh_q8_fl = (emit_sh_q8 ? 1 : 0) | (x_q8_16 ? 2 : 0);
        const int64_t x_blks = (int64_t)n_tok * (dim / 32);
        const int64_t sh_blks = (int64_t)n_tok * (n_ff_sh / 32);
        const int64_t sh_blks16 = (int64_t)n_tok * (n_ff_sh / 16);
        PmArg a_sgu[11] = {
            arg_i(n_ff_sh), arg_i(dim), arg_i(n_tok), arg_i(sh_q8_fl),
            arg_v32(L->ffn_gate_shexp.q4s4_buf, L->ffn_gate_shexp.q4s4_byte_off, L->ffn_gate_shexp.q4s4_nbytes / 4),
            arg_v32(L->ffn_up_shexp.q4s4_buf, L->ffn_up_shexp.q4s4_byte_off, L->ffn_up_shexp.q4s4_nbytes / 4),
            arg_v32(s->cur_x_qs, 0, x_blks * 8),
            arg_v32(s->cur_x_dm, 0, x_dm_cnt),
            arg_v32(s->shexp_swiglu, 0, sh_tot),
            arg_v32(emit_sh_q8 ? s->shexp_q8_qs : s->dummy_buf, 0, emit_sh_q8 ? (sh_blks * 8) : 4),
            arg_v32(emit_sh_q8 ? s->shexp_q8_dm : s->dummy_buf, 0, emit_sh_q8 ? sh_blks16 : 4)
        };
        st = q4_launch(s, b, s->kernels[K_SHEXP_GU_Q4S4_Q8], (int64_t)((n_ff_sh + 15) / 16) * ((n_tok + 1) / 2), 256, 256, a_sgu, 11);
        if (st != PM_OK) return st;
        if (emit_sh_q8) s->shexp_q8_ntok = n_tok;
    } else if (fuse_shexp_gu) {
        PmArg a_sgu[7] = {
            arg_i(n_ff_sh), arg_i(dim), arg_i(n_tok),
            arg_v32(L->ffn_gate_shexp.buf, L->ffn_gate_shexp.byte_off, L->ffn_gate_shexp.nbytes / 4),
            arg_v32(L->ffn_up_shexp.buf, L->ffn_up_shexp.byte_off, L->ffn_up_shexp.nbytes / 4),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->shexp_swiglu, 0, sh_tot)
        };
        st = q4_launch(s, b, s->kernels[K_SHEXP_GU_Q4K], (n_ff_sh + 3) / 4, 128, 128, a_sgu, 7);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, &L->ffn_gate_shexp, s->cur_x_buf, 0, s->shexp_gate, 0, n_tok, 0);
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->ffn_up_shexp, s->cur_x_buf, 0, s->shexp_up, 0, n_tok, 0);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);

    if (fast_moe_ok) {
        if (!fuse_route_gu_1 || !fuse_shexp_gu) {
            if (n_tok == 1 && !fuse_route_gu_1) {
                PmArg a_r1[8] = {
                    arg_f(scale),
                    arg_v32(s->router_logits, 0, 257),
                    arg_v32(s->route_ids, 0, 8),
                    arg_v32(s->route_wts, 0, 8),
                    arg_v32(s->shexp_scale, 0, 1),
                    arg_v32(s->gather_tok, 0, 8),
                    arg_v32(s->scatter_slot, 0, 8),
                    arg_v32(s->active_exp, 0, 8)
                };
                st = q4_launch(s, b, s->kernels[K_MOE_ROUTE_1], 1, 32, 32, a_r1, 8);
                if (st != PM_OK) return st;
            } else if (n_tok > 1) {
                const int n_exp = (int)hp->n_expert;
                const int max_nb = (moe_gu_q4s4 && (moe_dn_q4s4 || moe_dn_q6s4)) ? 8 : 5;
                if (s->moe_dedup_buf != NULL && n_exp > 0 && n_exp <= 512) {
                    PmArg a_dd[22] = {
                        arg_i(n_tok), arg_i(n_used), arg_i(n_exp), arg_i(n_exp + 1), arg_i(max_nb),
                        arg_i(gu_rt), arg_i(dn_rt), arg_i(1), arg_f(scale),
                        arg_v32(s->router_logits, 0, (int64_t)n_tok * (n_exp + 1)),
                        arg_v32(s->route_ids, 0, total_slots),
                        arg_v32(s->route_wts, 0, total_slots),
                        arg_v32(s->shexp_scale, 0, n_tok),
                        arg_v32(s->moe_dedup_buf, 0, 16),
                        arg_v32(s->moe_dedup_buf, 16 * 4, 64),
                        arg_v32(s->moe_dedup_buf, 80 * 4, 65),
                        arg_v32(s->moe_dedup_buf, 148 * 4, 64),
                        arg_v32(s->moe_dedup_buf, 212 * 4, 64),
                        arg_v32(s->gather_tok, 0, total_slots),
                        arg_v32(s->scatter_slot, 0, total_slots),
                        arg_v32(s->active_exp, 0, 512),
                        arg_v32(s->indirect_buf, 0, 12)
                    };
                    st = pm_launch(b, s->kernels[K_DF_MOE_DEDUP_512], 1, 256, 256, a_dd, 22);
                } else {
                    PmArg a_rnb[13] = {
                        arg_i(n_tok), arg_i(257), arg_i(gu_rt), arg_i(dn_rt), arg_f(scale),
                        arg_v32(s->router_logits, 0, (int64_t)n_tok * 257),
                        arg_v32(s->route_ids, 0, total_slots),
                        arg_v32(s->route_wts, 0, total_slots),
                        arg_v32(s->shexp_scale, 0, n_tok),
                        arg_v32(s->gather_tok, 0, total_slots),
                        arg_v32(s->scatter_slot, 0, total_slots),
                        arg_v32(s->active_exp, 0, 512),
                        arg_v32(s->indirect_buf, 0, 12)
                    };
                    st = pm_launch(b, s->kernels[K_MOE_ROUTE_NB], 1, 256, 256, a_rnb, 13);
                }
                if (st != PM_OK) return st;
            }
            if (!fuse_shexp_gu) {
                PmArg a_sw[4] = {
                    arg_i(sh_tot),
                    arg_v32(s->shexp_gate, 0, sh_tot),
                    arg_v32(s->shexp_up, 0, sh_tot),
                    arg_v32(s->shexp_swiglu, 0, sh_tot)
                };
                st = q4_launch(s, b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, a_sw, 4);
                if (st != PM_OK) return st;
            }
            pm_barrier(b);
        }

        /* Wave M2 (CONCURRENT, 0 moe_route_1 pass!): 256-TG x 128-thread routed GU || 128-TG shexp_down! */
        if (moe_gu_q4s4) {
            const int use_dn_q8 = (moe_dn_q4s4 || moe_dn_q6s4) ? 1 : 0;
            const int write_f32 = use_dn_q8 ? 0 : 1;
            const int emit_m_q8 = use_dn_q8;
            const int64_t x_blks = (int64_t)n_tok * (dim / 32);
            const int64_t m_blks = (int64_t)total_slots * (n_ff_exp / 32);
            const int64_t m_blks16 = (int64_t)total_slots * (n_ff_exp / 16);
            if (n_tok == 1) {
                const int gu_flags = write_f32 | (emit_m_q8 << 1) | 4 | (x_q8_16 ? 8 : 0);
                PmArg a_guf[18] = {
                    arg_i(n_ff_exp), arg_i(dim), arg_i(gu_flags), arg_f(scale),
                    arg_v32(s->router_logits, 0, 257),
                    arg_v32(s->route_ids, 0, 8),
                    arg_v32(s->route_wts, 0, 8),
                    arg_v32(s->shexp_scale, 0, 1),
                    arg_v32(s->gather_tok, 0, 8),
                    arg_v32(s->scatter_slot, 0, 8),
                    arg_v32(s->active_exp, 0, 8),
                    arg_v32(L->ffn_gate_exps.q4s4_buf, L->ffn_gate_exps.q4s4_byte_off, L->ffn_gate_exps.q4s4_nbytes / 4),
                    arg_v32(L->ffn_up_exps.q4s4_buf, L->ffn_up_exps.q4s4_byte_off, L->ffn_up_exps.q4s4_nbytes / 4),
                    arg_v32(s->cur_x_qs, 0, x_blks * 8),
                    arg_v32(s->cur_x_dm, 0, x_dm_cnt),
                    arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
                    arg_v32(emit_m_q8 ? s->moe_q8_qs : s->dummy_buf, 0, emit_m_q8 ? (m_blks * 8) : 4),
                    arg_v32(emit_m_q8 ? s->moe_q8_dm : s->dummy_buf, 0, emit_m_q8 ? m_blks16 : 4)
                };
                st = q4_launch(s, b, s->kernels[K_MOE_GU_Q4S4_F32_1], 8 * ((n_ff_exp + 15) / 16), 256, 256, a_guf, 18);
            } else {
                const int m_q8_fl = (emit_m_q8 ? 1 : 0) | (x_q8_16 ? 2 : 0);
                PmArg a_gu[13] = {
                    arg_i(n_ff_exp), arg_i(dim), arg_i(write_f32), arg_i(m_q8_fl),
                    arg_v32(s->active_exp, 0, 512),
                    arg_v32(s->gather_tok, 0, total_slots),
                    arg_v32(L->ffn_gate_exps.q4s4_buf, L->ffn_gate_exps.q4s4_byte_off, L->ffn_gate_exps.q4s4_nbytes / 4),
                    arg_v32(L->ffn_up_exps.q4s4_buf, L->ffn_up_exps.q4s4_byte_off, L->ffn_up_exps.q4s4_nbytes / 4),
                    arg_v32(s->cur_x_qs, 0, x_blks * 8),
                    arg_v32(s->cur_x_dm, 0, x_dm_cnt),
                    arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
                    arg_v32(emit_m_q8 ? s->moe_q8_qs : s->dummy_buf, 0, emit_m_q8 ? (m_blks * 8) : 4),
                    arg_v32(emit_m_q8 ? s->moe_q8_dm : s->dummy_buf, 0, emit_m_q8 ? m_blks16 : 4)
                };
                st = pm_launch_indirect(b, s->kernels[K_MOE_GU_Q4S4_Q8_NB], total_slots * gu_rt, s->indirect_buf, 0, 256, a_gu, 13);
            }
        } else {
            PmArg a_gu[8] = {
                arg_i(n_ff_exp), arg_i(dim),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->gather_tok, 0, total_slots),
                arg_v32(L->ffn_gate_exps.buf, L->ffn_gate_exps.byte_off, L->ffn_gate_exps.nbytes / 4),
                arg_v32(L->ffn_up_exps.buf, L->ffn_up_exps.byte_off, L->ffn_up_exps.nbytes / 4),
                arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_GU_Q4K_1], 8 * gu_rt, 128, 128, a_gu, 8);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_GU_Q4K_NB], total_slots * gu_rt, s->indirect_buf, 0, 128, a_gu, 8);
            }
        }
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
        if (st != PM_OK) return st;
        pm_barrier(b);

        if (fuse_dn_comb_1) {
            const int do_norm = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
            const int dc_flags = do_norm | ((copy_h_mode & 3) << 2);
            const int64_t hc_dim = (int64_t)dim * hc;
            const int64_t copy_cnt = (copy_h_mode == 1) ? ((int64_t)n_tok * hc_dim) : hc_dim;
            const int64_t u_blks = 256;
            const int64_t u_blks16 = 512;
            if (moe_dn_q4s4) {
                const int64_t m_blks = (int64_t)total_slots * (n_ff_exp / 32);
                const int64_t m_blks16 = (int64_t)total_slots * (n_ff_exp / 16);
                PmArg adc[17] = {
                    arg_i(n_ff_exp), arg_i(dc_flags),
                    arg_v32(s->active_exp, 0, 8),
                    arg_v32(s->route_wts, 0, 8),
                    arg_v32(L->ffn_down_exps.q4s4_buf, L->ffn_down_exps.q4s4_byte_off, L->ffn_down_exps.q4s4_nbytes / 4),
                    arg_v32(s->moe_q8_qs, 0, m_blks * 8),
                    arg_v32(s->moe_q8_dm, 0, m_blks16),
                    arg_v32(s->shexp_scale, 0, 1),
                    arg_v32(s->shexp_out, 0, dim),
                    arg_v32(s->hc_inj_buf, 0, hc),
                    arg_v32(res_hc_buf, res_hc_off, hc_dim),
                    arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                            (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                            (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
                    arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
                    arg_v32(do_norm ? s->hc_ss_part : s->dummy_buf, 0, do_norm ? u_blks16 : 4),
                    arg_v32(do_norm ? s->hc_u_buf : s->dummy_buf, 0, do_norm ? hc_dim : 4),
                    arg_v32(do_norm ? s->hc_u_qs : s->dummy_buf, 0, do_norm ? (u_blks * 8) : 4),
                    arg_v32(do_norm ? s->hc_u_dm : s->dummy_buf, 0, do_norm ? u_blks16 : 4)
                };
                st = q4_launch(s, b, s->kernels[K_MOE_DN_COMB_Q4S4_Q8_1], 128, 256, 256, adc, 17);
            } else {
                const int64_t m_blks = (int64_t)total_slots * (n_ff_exp / 32);
                const int64_t m_blks16 = (int64_t)total_slots * (n_ff_exp / 16);
                PmArg adc[17] = {
                    arg_i(n_ff_exp), arg_i(dc_flags),
                    arg_v32(s->active_exp, 0, 8),
                    arg_v32(s->route_wts, 0, 8),
                    arg_v32(L->ffn_down_exps.q6s4_buf, L->ffn_down_exps.q6s4_byte_off, L->ffn_down_exps.q6s4_nbytes / 4),
                    arg_v32(s->moe_q8_qs, 0, m_blks * 8),
                    arg_v32(s->moe_q8_dm, 0, m_blks16),
                    arg_v32(s->shexp_scale, 0, 1),
                    arg_v32(s->shexp_out, 0, dim),
                    arg_v32(s->hc_inj_buf, 0, hc),
                    arg_v32(res_hc_buf, res_hc_off, hc_dim),
                    arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                            (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                            (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
                    arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
                    arg_v32(do_norm ? s->hc_ss_part : s->dummy_buf, 0, do_norm ? u_blks16 : 4),
                    arg_v32(do_norm ? s->hc_u_buf : s->dummy_buf, 0, do_norm ? hc_dim : 4),
                    arg_v32(do_norm ? s->hc_u_qs : s->dummy_buf, 0, do_norm ? (u_blks * 8) : 4),
                    arg_v32(do_norm ? s->hc_u_dm : s->dummy_buf, 0, do_norm ? u_blks16 : 4)
                };
                st = q4_launch(s, b, s->kernels[K_MOE_DN_COMB_Q6S4_1], 128, 256, 256, adc, 17);
            }
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (do_norm) {
                s->hc_u_q8_ntok = 1;
                s->hc_u_norm_off = opt_next_norm->f32_off;
                s->hc_u_res_off = res_hc_off;
            }
            return PM_OK;
        }

        /* Wave M3: Planar Q4S4+Q8_1 / Q6S4 16-row/TG Down projection (direct launch for T=1!) */
        if (moe_dn_q4s4 && moe_gu_q4s4) {
            const int64_t m_blks = (int64_t)total_slots * (n_ff_exp / 32);
            const int64_t m_blks16 = (int64_t)total_slots * (n_ff_exp / 16);
            PmArg a_dn[8] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->scatter_slot, 0, total_slots),
                arg_v32(L->ffn_down_exps.q4s4_buf, L->ffn_down_exps.q4s4_byte_off, L->ffn_down_exps.q4s4_nbytes / 4),
                arg_v32(s->moe_q8_qs, 0, m_blks * 8),
                arg_v32(s->moe_q8_dm, 0, m_blks16),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_DN_Q4S4_Q8], 8 * dn_rt, 128, 128, a_dn, 8);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_DN_Q4S4_Q8], total_slots * dn_rt, s->indirect_buf, 12, 128, a_dn, 8);
            }
        } else if (L->ffn_down_exps.type == QWEN4_GGML_Q4_K && L->ffn_down_exps.buf != NULL) {
            PmArg a_dn[7] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->scatter_slot, 0, total_slots),
                arg_v32(L->ffn_down_exps.buf, L->ffn_down_exps.byte_off, L->ffn_down_exps.nbytes / 4),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_DN_Q4K_NB], 8 * dn_rt, 128, 128, a_dn, 7);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_DN_Q4K_NB], total_slots * dn_rt, s->indirect_buf, 12, 128, a_dn, 7);
            }
        } else if (moe_dn_q6s4 && moe_gu_q4s4) {
            const int64_t m_blks = (int64_t)total_slots * (n_ff_exp / 32);
            const int64_t m_blks16 = (int64_t)total_slots * (n_ff_exp / 16);
            PmArg a_dn[8] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->scatter_slot, 0, total_slots),
                arg_v32(L->ffn_down_exps.q6s4_buf, L->ffn_down_exps.q6s4_byte_off, L->ffn_down_exps.q6s4_nbytes / 4),
                arg_v32(s->moe_q8_qs, 0, m_blks * 8),
                arg_v32(s->moe_q8_dm, 0, m_blks16),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_DN_Q6S4_Q8], 8 * dn_rt, 128, 128, a_dn, 8);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_DN_Q6S4_Q8], total_slots * dn_rt, s->indirect_buf, 12, 128, a_dn, 8);
            }
        } else if (L->ffn_down_exps.q6s4_buf != NULL && (L->ffn_down_exps.q6s4_byte_off & 15) == 0) {
            PmArg a_dn[7] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->scatter_slot, 0, total_slots),
                arg_v32(L->ffn_down_exps.q6s4_buf, L->ffn_down_exps.q6s4_byte_off, L->ffn_down_exps.q6s4_nbytes / 4),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_DN_Q6S4_NB], 8 * dn_rt, 128, 128, a_dn, 7);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_DN_Q6S4_NB], total_slots * dn_rt, s->indirect_buf, 12, 128, a_dn, 7);
            }
        } else {
            PmArg a_dn[7] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(s->active_exp, 0, 512),
                arg_v32(s->scatter_slot, 0, total_slots),
                arg_v16(L->ffn_down_exps.buf, L->ffn_down_exps.byte_off, L->ffn_down_exps.nbytes / 2),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            if (n_tok == 1) {
                st = q4_launch(s, b, s->kernels[K_MOE_DN_Q6K_NB], 8 * dn_rt, 128, 128, a_dn, 7);
            } else {
                st = pm_launch_indirect(b, s->kernels[K_MOE_DN_Q6K_NB], total_slots * dn_rt, s->indirect_buf, 12, 128, a_dn, 7);
            }
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
    } else if (!has_moe_lora && n_tok <= moe_mv_lim && n_used == 8 &&
               L->ffn_gate_exps.buf != NULL && L->ffn_up_exps.buf != NULL &&
               L->ffn_down_exps.buf != NULL && s->grids_buf != NULL) {
        /* Fallback universal <=8 path for exotic quantizations */
        PmArg a_rp[16] = {
            arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(n_ff_exp), arg_i(dim), arg_f(scale),
            arg_v32(s->router_logits, 0, (int64_t)n_tok * 256),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->f32_weights_buf, L->ffn_gate_inp_shexp.f32_off, dim),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->route_wts, 0, total_slots),
            arg_v32(s->shexp_scale, 0, n_tok),
            arg_v32(s->gather_tok, 0, total_slots),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v32(s->active_exp, 0, 512),
            arg_v32(s->indirect_buf, 0, 12)
        };
        st = pm_launch(b, s->kernels[K_MOE_RPLAN], 1, 256, 256, a_rp, 16);
        if (st != PM_OK) return st;

        if (!fuse_shexp_gu) {
            PmArg a_sw[4] = {
                arg_i(sh_tot),
                arg_v32(s->shexp_gate, 0, sh_tot),
                arg_v32(s->shexp_up, 0, sh_tot),
                arg_v32(s->shexp_swiglu, 0, sh_tot)
            };
            st = pm_launch(b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, a_sw, 4);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);

        /* Wave M3 (CONCURRENT): 16-row/TG routed gate+up SwiGLU || shexp_down */
        int max_gu_items = total_slots * ((n_ff_exp + 15) / 16);
        PmArg a_gu[10] = {
            arg_i(L->ffn_gate_exps.type), arg_i(n_ff_exp), arg_i(dim),
            arg_v32(s->active_exp, 0, 512),
            arg_v32(s->gather_tok, 0, total_slots),
            arg_v16(L->ffn_gate_exps.buf, L->ffn_gate_exps.byte_off, L->ffn_gate_exps.nbytes / 2),
            arg_v16(L->ffn_up_exps.buf, L->ffn_up_exps.byte_off, L->ffn_up_exps.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp)
        };
        st = pm_launch_indirect(b, s->kernels[K_MOE_GU_16R], max_gu_items, s->indirect_buf, 0, 128, a_gu, 10);
        if (st != PM_OK) return st;

        st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
        if (st != PM_OK) return st;
        pm_barrier(b);

        /* Wave M4: 16-row/TG routed down_exps */
        int max_dn_items = total_slots * ((dim + 15) / 16);
        PmArg a_dn[9] = {
            arg_i(L->ffn_down_exps.type), arg_i(dim), arg_i(n_ff_exp),
            arg_v32(s->active_exp, 0, 512),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v16(L->ffn_down_exps.buf, L->ffn_down_exps.byte_off, L->ffn_down_exps.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
        };
        st = pm_launch_indirect(b, s->kernels[K_MOE_DN_16R], max_dn_items, s->indirect_buf, 12, 128, a_dn, 9);
        if (st != PM_OK) return st;
        pm_barrier(b);
    } else {
        /* Prefill (n_tok > 8): 3-pass parallel radix histogram + Metal 4 `matmul2d` (`TM=16, TN=64`) grouped MoE! */
        PmArg a_rt[10] = {
            arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_f(scale),
            arg_v32(s->router_logits, 0, (int64_t)n_tok * 256),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->f32_weights_buf, L->ffn_gate_inp_shexp.f32_off, dim),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->route_wts, 0, total_slots),
            arg_v32(s->shexp_scale, 0, n_tok)
        };
        st = pm_launch(b, s->kernels[K_MOE_ROUTE], n_tok, 256, 256, a_rt, 10);
        if (st != PM_OK) return st;

        if (!fuse_shexp_gu) {
            PmArg a_sw[4] = {
                arg_i(sh_tot),
                arg_v32(s->shexp_gate, 0, sh_tot),
                arg_v32(s->shexp_up, 0, sh_tot),
                arg_v32(s->shexp_swiglu, 0, sh_tot)
            };
            st = pm_launch(b, s->kernels[K_SWIGLU], (sh_tot + 255) / 256, 256, 256, a_sw, 4);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);

        const int m4_moe_mm = (!s->m5_selftest_failed && pm_is_m4() && (dim & 255) == 0 && (n_ff_exp & 255) == 0 && total_slots <= 32768 &&
                               (L->ffn_gate_exps.type == QWEN4_GGML_Q4_K || L->ffn_gate_exps.type == QWEN4_GGML_Q6_K) &&
                               (L->ffn_up_exps.type == QWEN4_GGML_Q4_K || L->ffn_up_exps.type == QWEN4_GGML_Q6_K) &&
                               (L->ffn_down_exps.type == QWEN4_GGML_Q4_K || L->ffn_down_exps.type == QWEN4_GGML_Q6_K));
        const int n_hist_tiles = (total_slots + 255) / 256;
        const int64_t off_lrank = 32768LL * 4LL;
        const int64_t off_tm16  = 65536LL * 4LL;
        const int64_t off_tm32  = 69632LL * 4LL;
        const int64_t off_spos  = 71680LL * 4LL;
        const int64_t off_tm128 = 104448LL * 4LL;

        PmArg a_hist[4] = {
            arg_i(total_slots),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256),
            arg_v32(s->moe_hist_buf, off_lrank, total_slots)
        };
        st = pm_launch(b, s->kernels[K_MOE_HIST], n_hist_tiles, 256, 256, a_hist, 4);
        if (st != PM_OK) return st;

        st = encode_linear(s, b, &L->ffn_down_shexp, s->shexp_swiglu, 0, s->shexp_out, 0, n_tok, 0);
        if (st != PM_OK) return st;
        pm_barrier(b);

        PmArg a_scan[11] = {
            arg_i(n_hist_tiles), arg_i(n_ff_exp), arg_i(dim),
            arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256),
            arg_v32(s->exp_cnt, 0, 256),
            arg_v32(s->exp_off, 0, 256),
            arg_v32(s->moe_hist_buf, off_tm16, 4096),
            arg_v32(s->moe_hist_buf, off_tm32, 2048),
            arg_v32(s->mma_tiles, 0, 1024),
            arg_v32(s->moe_hist_buf, off_tm128, 1024),
            arg_v32(s->indirect_buf, 0, 30)
        };
        st = pm_launch(b, s->kernels[K_MOE_SCAN_4096], 1, 256, 256, a_scan, 11);
        if (st != PM_OK) return st;
        pm_barrier(b);

        PmArg a_pl[12] = {
            arg_i(total_slots), arg_i(n_used), arg_i(dim), arg_i(m4_moe_mm ? 1 : 0),
            arg_v32(s->route_ids, 0, total_slots),
            arg_v32(s->moe_hist_buf, 0, n_hist_tiles * 256),
            arg_v32(s->moe_hist_buf, off_lrank, total_slots),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->gather_tok, 0, total_slots),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v32(s->moe_hist_buf, off_spos, total_slots),
            arg_v16(s->moe_x_grp, 0, (int64_t)total_slots * dim)
        };
        st = pm_launch(b, s->kernels[K_MOE_PLACE_BF16], total_slots, 256, 256, a_pl, 12);
        if (st != PM_OK) return st;
        pm_barrier(b);

        if (m4_moe_mm) {
            int g_s4 = (L->ffn_gate_exps.q4s4_buf != NULL);
            int u_s4 = (L->ffn_up_exps.q4s4_buf != NULL);
            int d_q4s4 = (L->ffn_down_exps.q4s4_buf != NULL);
            int d_q6s4 = (L->ffn_down_exps.q6s4_buf != NULL);
            const int use_moe_128 = (n_tok >= 1536 && g_s4 && u_s4 && (d_q4s4 || d_q6s4));
            const int use_moe_64 = (!use_moe_128 && n_tok >= 768);
            const int use_moe_32 = (!use_moe_128 && !use_moe_64 && n_tok >= 192);
            const int moe_lanes = 128;
            PmBuffer tmt_buf = use_moe_64 ? s->mma_tiles : s->moe_hist_buf;
            const int64_t off_tmt = use_moe_128 ? off_tm128 : (use_moe_64 ? 0 : (use_moe_32 ? off_tm32 : off_tm16));
            const int64_t cnt_tmt = use_moe_128 ? 1024 : (use_moe_64 ? 1024 : (use_moe_32 ? 2048 : 4096));
            const int64_t ind_gu = use_moe_128 ? 96 : (use_moe_64 ? 72 : (use_moe_32 ? 48 : 0));
            const int64_t ind_dn = use_moe_128 ? 108 : (use_moe_64 ? 84 : (use_moe_32 ? 60 : 12));
            int max_tm = 256 + (use_moe_128 ? ((total_slots + 127) / 128) : (use_moe_64 ? ((total_slots + 63) / 64) : (use_moe_32 ? ((total_slots + 31) / 32) : ((total_slots + 15) / 16))));
            int max_gu_mm = max_tm * ((n_ff_exp + 63) / 64);
            int max_dn_mm = max_tm * ((dim + 63) / 64);
            int k_g = g_s4 ? (use_moe_128 ? K_MOE_MM_Q4S4_128 : (use_moe_64 ? K_MOE_MM_Q4S4_64 : (use_moe_32 ? K_MOE_MM_Q4S4_32 : K_MOE_MM_Q4S4_16)))
                : ((L->ffn_gate_exps.type == QWEN4_GGML_Q4_K)
                    ? (use_moe_64 ? K_MOE_MM_Q4K_64 : (use_moe_32 ? K_MOE_MM_Q4K_32 : K_MOE_MM_Q4K_16))
                    : (use_moe_64 ? K_MOE_MM_Q6K_64 : (use_moe_32 ? K_MOE_MM_Q6K_32 : K_MOE_MM_Q6K_16)));
            int k_u = u_s4 ? (use_moe_128 ? K_MOE_MM_Q4S4_128 : (use_moe_64 ? K_MOE_MM_Q4S4_64 : (use_moe_32 ? K_MOE_MM_Q4S4_32 : K_MOE_MM_Q4S4_16)))
                : ((L->ffn_up_exps.type == QWEN4_GGML_Q4_K)
                    ? (use_moe_64 ? K_MOE_MM_Q4K_64 : (use_moe_32 ? K_MOE_MM_Q4K_32 : K_MOE_MM_Q4K_16))
                    : (use_moe_64 ? K_MOE_MM_Q6K_64 : (use_moe_32 ? K_MOE_MM_Q6K_32 : K_MOE_MM_Q6K_16)));
            int k_d = d_q4s4 ? (use_moe_128 ? K_MOE_MM_Q4S4_128 : (use_moe_64 ? K_MOE_MM_Q4S4_64 : (use_moe_32 ? K_MOE_MM_Q4S4_32 : K_MOE_MM_Q4S4_16)))
                : (d_q6s4 ? (use_moe_128 ? K_MOE_MM_Q6S4_128 : (use_moe_64 ? K_MOE_MM_Q6S4_64 : (use_moe_32 ? K_MOE_MM_Q6S4_32 : K_MOE_MM_Q6S4_16)))
                : ((L->ffn_down_exps.type == QWEN4_GGML_Q4_K)
                    ? (use_moe_64 ? K_MOE_MM_Q4K_64 : (use_moe_32 ? K_MOE_MM_Q4K_32 : K_MOE_MM_Q4K_16))
                    : (use_moe_64 ? K_MOE_MM_Q6K_64 : (use_moe_32 ? K_MOE_MM_Q6K_32 : K_MOE_MM_Q6K_16))));

            PmArg a_mg[8] = {
                arg_i(n_ff_exp), arg_i(dim),
                arg_v32(tmt_buf, off_tmt, cnt_tmt),
                arg_v32(s->exp_cnt, 0, 256),
                arg_v32(s->exp_off, 0, 256),
                g_s4 ? arg_v32(L->ffn_gate_exps.q4s4_buf, L->ffn_gate_exps.q4s4_byte_off, L->ffn_gate_exps.q4s4_nbytes / 4)
                     : arg_v16(L->ffn_gate_exps.buf, L->ffn_gate_exps.byte_off, L->ffn_gate_exps.nbytes / 2),
                arg_v16(s->moe_x_grp, 0, (int64_t)total_slots * dim),
                arg_v32(s->moe_gate_grp, 0, (int64_t)total_slots * n_ff_exp)
            };
            st = pm_launch_indirect(b, s->kernels[k_g], max_gu_mm, s->indirect_buf, ind_gu, moe_lanes, a_mg, 8);
            if (st != PM_OK) return st;

            PmArg a_mu[8] = {
                arg_i(n_ff_exp), arg_i(dim),
                arg_v32(tmt_buf, off_tmt, cnt_tmt),
                arg_v32(s->exp_cnt, 0, 256),
                arg_v32(s->exp_off, 0, 256),
                u_s4 ? arg_v32(L->ffn_up_exps.q4s4_buf, L->ffn_up_exps.q4s4_byte_off, L->ffn_up_exps.q4s4_nbytes / 4)
                     : arg_v16(L->ffn_up_exps.buf, L->ffn_up_exps.byte_off, L->ffn_up_exps.nbytes / 2),
                arg_v16(s->moe_x_grp, 0, (int64_t)total_slots * dim),
                arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp)
            };
            st = pm_launch_indirect(b, s->kernels[k_u], max_gu_mm, s->indirect_buf, ind_gu, moe_lanes, a_mu, 8);
            if (st != PM_OK) return st;
            pm_barrier(b);

            int64_t hid_elems = (int64_t)total_slots * n_ff_exp;
            if (b_gate) {
                st = encode_moe_lora_3d(s, b, b_gate, total_slots, 1, 0,
                                        s->cur_x_buf, (int64_t)n_tok * dim,
                                        s->moe_gate_grp, hid_elems);
                if (st != PM_OK) return st;
            }
            if (b_up) {
                st = encode_moe_lora_3d(s, b, b_up, total_slots, 1, 0,
                                        s->cur_x_buf, (int64_t)n_tok * dim,
                                        s->moe_swiglu_grp, hid_elems);
                if (st != PM_OK) return st;
            }

            PmArg a_swb[4] = {
                arg_i((int)hid_elems),
                arg_v32(s->moe_gate_grp, 0, hid_elems),
                arg_v32(s->moe_swiglu_grp, 0, hid_elems),
                arg_v16(s->moe_x_grp, 0, hid_elems)
            };
            st = pm_launch(b, s->kernels[K_MOE_SWIGLU_BF16], (hid_elems + 1023) / 1024, 256, 256, a_swb, 4);
            if (st != PM_OK) return st;
            pm_barrier(b);
            if (b_down) {
                PmArg a_swf[4] = {
                    arg_i((int)hid_elems),
                    arg_v32(s->moe_gate_grp, 0, hid_elems),
                    arg_v32(s->moe_swiglu_grp, 0, hid_elems),
                    arg_v32(s->moe_swiglu_grp, 0, hid_elems)
                };
                st = pm_launch(b, s->kernels[K_SWIGLU], (hid_elems + 255) / 256, 256, 256, a_swf, 4);
                if (st != PM_OK) return st;
                pm_barrier(b);
            }

            PmArg a_md[8] = {
                arg_i(dim), arg_i(n_ff_exp),
                arg_v32(tmt_buf, off_tmt, cnt_tmt),
                arg_v32(s->exp_cnt, 0, 256),
                arg_v32(s->exp_off, 0, 256),
                d_q4s4 ? arg_v32(L->ffn_down_exps.q4s4_buf, L->ffn_down_exps.q4s4_byte_off, L->ffn_down_exps.q4s4_nbytes / 4)
                : (d_q6s4 ? arg_v32(L->ffn_down_exps.q6s4_buf, L->ffn_down_exps.q6s4_byte_off, L->ffn_down_exps.q6s4_nbytes / 4)
                          : arg_v16(L->ffn_down_exps.buf, L->ffn_down_exps.byte_off, L->ffn_down_exps.nbytes / 2)),
                arg_v16(s->moe_x_grp, 0, hid_elems),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
            };
            st = pm_launch_indirect(b, s->kernels[k_d], max_dn_mm, s->indirect_buf, ind_dn, moe_lanes, a_md, 8);
            if (st != PM_OK) return st;
            pm_barrier(b);

            if (b_down) {
                st = encode_moe_lora_3d(s, b, b_down, total_slots, 0, 0,
                                        s->moe_swiglu_grp, hid_elems,
                                        s->moe_slot_out, (int64_t)total_slots * dim);
                if (st != PM_OK) return st;
            }

            if ((opt_next_norm || copy_h_mode != 0) && dim == 2048 && hc == 4) {
                const int do_norm = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
                const int64_t hc_dim = (int64_t)dim * hc;
                const int64_t xn_cnt = (int64_t)n_tok * hc_dim;
                const int emit_bf16 = (!s->m5_mode && !s->m5_tensorops_ok && !s->m5_selftest_failed && pm_is_m4() && do_norm && !norm_last_only && (n_tok > 8 || m4_verify_mm_tok(s, n_tok)) &&
                                       xn_cnt <= (int64_t)s->prefill_chunk * 16384) ? 1 : 0;
                const int64_t copy_cnt = (copy_h_mode == 1) ? xn_cnt : hc_dim;
                PmArg a_cgn[20] = {
                    arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
                    arg_i(do_norm), arg_i(norm_last_only), arg_i(copy_h_mode), arg_i(emit_bf16), arg_f(hp->rms_eps),
                    arg_v32(s->route_wts, 0, total_slots),
                    arg_v32(s->moe_hist_buf, off_spos, total_slots),
                    arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim),
                    arg_v32(s->shexp_scale, 0, n_tok),
                    arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
                    arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
                    arg_v32(res_hc_buf, res_hc_off, xn_cnt),
                    arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                            (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                            (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
                    arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
                    arg_v32(s->hc_xn_buf, 0, xn_cnt),
                    arg_v16(emit_bf16 ? s->x_bf16_scr : s->dummy_buf, 0, emit_bf16 ? xn_cnt : 4)
                };
                st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB_GRP_NORM], n_tok, 256, 256, a_cgn, 20);
                if (st != PM_OK) return st;
                pm_barrier(b);
                if (emit_bf16) { s->x_bf16_src_buf = s->hc_xn_buf; s->cur_x_bf16_ntok = n_tok; }
                return PM_OK;
            }

            PmArg a_cg[11] = {
                arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
                arg_v32(s->route_wts, 0, total_slots),
                arg_v32(s->moe_hist_buf, off_spos, total_slots),
                arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim),
                arg_v32(s->shexp_scale, 0, n_tok),
                arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
                arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * dim * hc)
            };
            st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB_GRP], (int64_t)n_tok * ((dim + 255) / 256), 256, 256, a_cg, 11);
            if (st != PM_OK) return st;
            pm_barrier(b);
            return PM_OK;
        }

        /* Fallback universal 64x32x32 MMA for non-Q4_K/Q6_K (`IQ2_*` etc.) or pre-M4 GPUs */
        PmArg a_gath[5] = {
            arg_i(total_slots), arg_i(dim),
            arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->gather_tok, 0, total_slots),
            arg_v32(s->moe_x_grp, 0, (int64_t)total_slots * dim)
        };
        st = pm_launch(b, s->kernels[K_MOE_GATH], total_slots, 256, 256, a_gath, 5);
        if (st != PM_OK) return st;
        pm_barrier(b);

        int max_mma_tiles = 256 + (total_slots + 63) / 64;
        int max_gu_mma = max_mma_tiles * ((n_ff_exp + 31) / 32);
        PmArg a_mg[13] = {
            arg_i(0), arg_i(L->ffn_gate_exps.type), arg_i(n_ff_exp), arg_i(dim),
            arg_v32(s->mma_tiles, 0, 1024),
            arg_v32(s->exp_cnt, 0, 256),
            arg_v32(s->exp_off, 0, 256),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v16(L->ffn_gate_exps.buf, L->ffn_gate_exps.byte_off, L->ffn_gate_exps.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->moe_x_grp, 0, (int64_t)total_slots * dim),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->moe_gate_grp, 0, (int64_t)total_slots * n_ff_exp)
        };
        st = pm_launch_indirect(b, s->kernels[K_MOE_MMA], max_gu_mma, s->indirect_buf, 24, 128, a_mg, 13);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (b_gate) {
            st = encode_moe_lora_3d(s, b, b_gate, total_slots, 1, 0,
                                    s->cur_x_buf, (int64_t)n_tok * dim,
                                    s->moe_gate_grp, (int64_t)total_slots * n_ff_exp);
            if (st != PM_OK) return st;
        }

        PmArg a_mu[13] = {
            arg_i(b_up ? 0 : 1), arg_i(L->ffn_up_exps.type), arg_i(n_ff_exp), arg_i(dim),
            arg_v32(s->mma_tiles, 0, 1024),
            arg_v32(s->exp_cnt, 0, 256),
            arg_v32(s->exp_off, 0, 256),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v16(L->ffn_up_exps.buf, L->ffn_up_exps.byte_off, L->ffn_up_exps.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->moe_x_grp, 0, (int64_t)total_slots * dim),
            arg_v32(s->moe_gate_grp, 0, (int64_t)total_slots * n_ff_exp),
            arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp)
        };
        st = pm_launch_indirect(b, s->kernels[K_MOE_MMA], max_gu_mma, s->indirect_buf, 24, 128, a_mu, 13);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (b_up) {
            int64_t hid_elems = (int64_t)total_slots * n_ff_exp;
            st = encode_moe_lora_3d(s, b, b_up, total_slots, 1, 0,
                                    s->cur_x_buf, (int64_t)n_tok * dim,
                                    s->moe_swiglu_grp, hid_elems);
            if (st != PM_OK) return st;
            PmArg a_swf[4] = {
                arg_i((int)hid_elems),
                arg_v32(s->moe_gate_grp, 0, hid_elems),
                arg_v32(s->moe_swiglu_grp, 0, hid_elems),
                arg_v32(s->moe_swiglu_grp, 0, hid_elems)
            };
            st = pm_launch(b, s->kernels[K_SWIGLU], (hid_elems + 255) / 256, 256, 256, a_swf, 4);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }

        int max_dn_mma = max_mma_tiles * ((dim + 31) / 32);
        PmArg a_md[13] = {
            arg_i(2), arg_i(L->ffn_down_exps.type), arg_i(dim), arg_i(n_ff_exp),
            arg_v32(s->mma_tiles, 0, 1024),
            arg_v32(s->exp_cnt, 0, 256),
            arg_v32(s->exp_off, 0, 256),
            arg_v32(s->scatter_slot, 0, total_slots),
            arg_v16(L->ffn_down_exps.buf, L->ffn_down_exps.byte_off, L->ffn_down_exps.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v32(s->moe_swiglu_grp, 0, (int64_t)total_slots * n_ff_exp),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim)
        };
        st = pm_launch_indirect(b, s->kernels[K_MOE_MMA], max_dn_mma, s->indirect_buf, 36, 128, a_md, 13);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (b_down) {
            st = encode_moe_lora_3d(s, b, b_down, total_slots, 0, 1,
                                    s->moe_swiglu_grp, (int64_t)total_slots * n_ff_exp,
                                    s->moe_slot_out, (int64_t)total_slots * dim);
            if (st != PM_OK) return st;
        }
    }

    /* Wave M5: Fused MoE combine + HC stream injection + optional h_copy + next sublayer's HC RMSNorm! */
wave_m5_combine:;
    const int do_norm_m5 = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
    const int out_ntok_m5 = norm_last_only ? 1 : n_tok;
    if (!has_moe_lora && n_tok <= 8 && (!do_norm_m5 || out_ntok_m5 <= m4_hc_q8s4_lim(s)) &&
        n_used == 8 && dim == 2048 && hc == 4 && s->hc_q8s4_buf != NULL) {
        const int do_norm = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
        const int cb_flags = do_norm | ((norm_last_only ? 1 : 0) << 1) | ((copy_h_mode & 3) << 2);
        const int64_t hc_dim = (int64_t)dim * hc;
        const int64_t copy_cnt = (copy_h_mode == 1) ? ((int64_t)n_tok * hc_dim) : hc_dim;
        const int out_ntok = norm_last_only ? 1 : n_tok;
        const int64_t u_blks = (int64_t)out_ntok * 256;
        const int64_t u_blks16 = (int64_t)out_ntok * 512;
        PmArg a_cb8[14] = {
            arg_i(n_tok), arg_i(cb_flags),
            arg_v32(s->route_wts, 0, total_slots),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim),
            arg_v32(s->shexp_scale, 0, n_tok),
            arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
            arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
            arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * hc_dim),
            arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                    (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                    (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
            arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
            arg_v32(do_norm ? s->hc_ss_part : s->dummy_buf, 0, do_norm ? u_blks16 : 4),
            arg_v32(do_norm ? s->hc_u_buf : s->dummy_buf, 0, do_norm ? ((int64_t)out_ntok * hc_dim) : 4),
            arg_v32(do_norm ? s->hc_u_qs : s->dummy_buf, 0, do_norm ? (u_blks * 8) : 4),
            arg_v32(do_norm ? s->hc_u_dm : s->dummy_buf, 0, do_norm ? u_blks16 : 4)
        };
        st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB_Q8], (int64_t)n_tok * 128, 128, 128, a_cb8, 14);
        if (st != PM_OK) return st;
        pm_barrier(b);
        if (do_norm) {
            s->hc_u_q8_ntok = out_ntok;
            s->hc_u_norm_off = opt_next_norm->f32_off;
            s->hc_u_res_off = norm_last_only ? (res_hc_off + (int64_t)(n_tok - 1) * hc_dim * 4) : res_hc_off;
        }
        return PM_OK;
    }
    if ((opt_next_norm || copy_h_mode != 0) && dim == 2048 && hc == 4) {
        const int do_norm = (opt_next_norm && opt_next_norm->present) ? 1 : 0;
        const int64_t hc_dim = (int64_t)dim * hc;
        const int64_t copy_cnt = (copy_h_mode == 1) ? ((int64_t)n_tok * hc_dim) : hc_dim;
        PmArg a_cbn[17] = {
            arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
            arg_i(do_norm), arg_i(norm_last_only), arg_i(copy_h_mode), arg_f(hp->rms_eps),
            arg_v32(s->route_wts, 0, total_slots),
            arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim),
            arg_v32(s->shexp_scale, 0, n_tok),
            arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
            arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
            arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * hc_dim),
            arg_v32((copy_h_mode != 0 && opt_h_copy) ? opt_h_copy : s->dummy_buf,
                    (copy_h_mode != 0 && opt_h_copy) ? opt_h_copy_off : 0,
                    (copy_h_mode != 0 && opt_h_copy) ? copy_cnt : 4),
            arg_v32(s->f32_weights_buf, do_norm ? opt_next_norm->f32_off : 0, do_norm ? hc_dim : 4),
            arg_v32(s->hc_xn_buf, 0, (int64_t)n_tok * hc_dim)
        };
        st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB_NORM], (int64_t)n_tok * hc, 256, 256, a_cbn, 17);
        if (st != PM_OK) return st;
        pm_barrier(b);
        return PM_OK;
    }

    PmArg a_cb[10] = {
        arg_i(n_tok), arg_i(dim), arg_i(n_used), arg_i(hc),
        arg_v32(s->route_wts, 0, total_slots),
        arg_v32(s->moe_slot_out, 0, (int64_t)total_slots * dim),
        arg_v32(s->shexp_scale, 0, n_tok),
        arg_v32(s->shexp_out, 0, (int64_t)n_tok * dim),
        arg_v32(s->hc_inj_buf, 0, (int64_t)n_tok * hc),
        arg_v32(res_hc_buf, res_hc_off, (int64_t)n_tok * dim * hc)
    };
    st = q4_launch(s, b, s->kernels[K_MOE_HC_COMB], (int64_t)n_tok * ((dim + 255) / 256), 256, 256, a_cb, 10);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_copy_f32(Qwen4Session *s, PmBatch b,
                                PmBuffer src, int64_t src_off,
                                PmBuffer dst, int64_t dst_off, int64_t n_elems) {
    if (n_elems <= 0) return PM_OK;
    PmArg args[3] = {
        arg_i(n_elems),
        arg_v32(src, src_off, n_elems),
        arg_v32(dst, dst_off, n_elems)
    };
    return q4_launch(s, b, s->kernels[K_COPY_F32], (n_elems + 1023) / 1024, 256, 256, args, 3);
}

static PmStatus encode_argmax_conf_one(Qwen4Session *s, PmBatch b, PmBuffer logits_buf, int64_t logits_off, int use_dvocab) {
    const int v_len = use_dvocab ? QWEN4_DVOCAB_SIZE : (int)s->gguf.hp.n_vocab;
    const int nb = use_dvocab ? (QWEN4_DVOCAB_SIZE / 256) : QWEN4_ARGMAX_BLOCKS;
    PmArg a1[7] = {
        arg_i(1), arg_i(v_len), arg_i(nb),
        arg_v32(logits_buf, logits_off, v_len),
        arg_v32(s->argmax_pval, 0, nb),
        arg_v32(s->argmax_pidx, 0, nb),
        arg_v32(s->argmax_psum, 0, nb)
    };
    PmStatus st = pm_launch(b, s->kernels[K_ARGMAX_CONF_S1], nb, 256, 256, a1, 7);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a2[12] = {
        arg_i(1), arg_i(v_len), arg_i(nb), arg_i(use_dvocab ? 1 : 0),
        arg_u32(q4_session_eos_id(s)),
        arg_v32(s->argmax_pval, 0, nb),
        arg_v32(s->argmax_pidx, 0, nb),
        arg_v32(s->argmax_psum, 0, nb),
        arg_v32(use_dvocab ? s->dvocab_ids_buf : s->dummy_buf, 0, use_dvocab ? QWEN4_DVOCAB_SIZE : 4),
        arg_v32(s->argmax_out, 0, 1),
        arg_v32(s->argmax_prob, 0, 1),
        arg_v32(s->argmax_eos_fb, 0, 1)
    };
    st = pm_launch(b, s->kernels[K_ARGMAX_CONF_S2], 1, 256, 256, a2, 12);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_apply_penalties(Qwen4Session *s, PmBatch b, PmBuffer logits_buf, int64_t logits_off,
                                       int row_stride, int n_entries) {
    if (n_entries <= 0) return PM_OK;
    PmArg args[5] = {
        arg_i(n_entries), arg_i(row_stride),
        arg_v32(s->pen_packed_buf, 0, n_entries),
        arg_v32(s->pen_delta_buf, 0, n_entries),
        arg_v32(logits_buf, logits_off, (int64_t)QWEN4_MTP_RING_SLOTS * row_stride)
    };
    return pm_launch(b, s->kernels[K_APPLY_PEN], (n_entries + 255) / 256, 256, 256, args, 5);
}

static PmStatus encode_topk64_rows(Qwen4Session *s, PmBatch b, PmBuffer logits_buf, int64_t logits_off,
                                   int n_rows, int v_len, int use_dvocab, float inv_temp, int k_req) {
    const int nb = QWEN4_TOPK_BLOCKS;
    const int k_lim = (k_req > 0 && k_req <= QWEN4_TOPK_K) ? k_req : QWEN4_TOPK_K;
    PmArg a1[9] = {
        arg_i(n_rows), arg_i(v_len), arg_i(nb), arg_f(inv_temp),
        arg_v32(logits_buf, logits_off, (int64_t)n_rows * v_len),
        arg_v32(s->topk_pval, 0, (int64_t)n_rows * nb * 4),
        arg_v32(s->topk_pidx, 0, (int64_t)n_rows * nb * 4),
        arg_v32(s->topk_pmax, 0, (int64_t)n_rows * nb),
        arg_v32(s->topk_psum, 0, (int64_t)n_rows * nb)
    };
    PmStatus st = q4_launch(s, b, s->kernels[K_TOPK64_S1], (int64_t)n_rows * nb, 32, 32, a1, 9);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a2[13] = {
        arg_i(n_rows), arg_i(v_len), arg_i(nb), arg_i(k_lim), arg_i(use_dvocab ? 1 : 0),
        arg_v32(s->topk_pval, 0, (int64_t)n_rows * nb * 4),
        arg_v32(s->topk_pidx, 0, (int64_t)n_rows * nb * 4),
        arg_v32(s->topk_pmax, 0, (int64_t)n_rows * nb),
        arg_v32(s->topk_psum, 0, (int64_t)n_rows * nb),
        arg_v32(use_dvocab ? s->dvocab_ids_buf : s->dummy_buf, 0, use_dvocab ? QWEN4_DVOCAB_SIZE : 4),
        arg_v32(s->topk_val, 0, (int64_t)n_rows * QWEN4_TOPK_K),
        arg_v32(s->topk_idx, 0, (int64_t)n_rows * QWEN4_TOPK_K),
        arg_v32(s->topk_rsum, 0, n_rows)
    };
    st = q4_launch(s, b, s->kernels[K_TOPK64_S2], n_rows, 32, 32, a2, 13);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_gumbel_sample_one(Qwen4Session *s, PmBatch b, PmBuffer logits_buf, int64_t logits_off,
                                         float inv_temp, float min_p_cut, uint64_t seed64, int step_id) {
    const int n_vocab = (int)s->gguf.hp.n_vocab;
    const int nb = QWEN4_ARGMAX_BLOCKS;
    const int32_t seed_lo = (int32_t)(uint32_t)(seed64 & 0xffffffffu);
    const int32_t seed_hi = (int32_t)(uint32_t)(seed64 >> 32);
    PmArg a1[11] = {
        arg_i(1), arg_i(n_vocab), arg_i(nb),
        arg_f(inv_temp), arg_f(min_p_cut),
        arg_i(seed_lo), arg_i(seed_hi), arg_i(step_id),
        arg_v32(logits_buf, logits_off, n_vocab),
        arg_v32(s->argmax_pval, 0, nb),
        arg_v32(s->argmax_pidx, 0, nb)
    };
    PmStatus st = q4_launch(s, b, s->kernels[K_GUMBEL_S1], nb, 256, 256, a1, 11);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a2[8] = {
        arg_i(1), arg_i(n_vocab), arg_i(nb),
        arg_u32(q4_session_eos_id(s)),
        arg_v32(s->argmax_pval, 0, nb),
        arg_v32(s->argmax_pidx, 0, nb),
        arg_v32(s->argmax_out, 0, 1),
        arg_v32(s->argmax_eos_fb, 0, 1)
    };
    st = q4_launch(s, b, s->kernels[K_ARGMAX_S2], 1, 1, 32, a2, 8);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static int flush_gdn_lazy_fold(Qwen4Session *s) {
    if (!s || s->gdn_pend_fold_a <= 0 || s->n_gdn <= 0) return 0;
    const int fold_a = s->gdn_pend_fold_a;
    s->gdn_pend_fold_a = 0;
    const int64_t state_elems = (int64_t)s->n_gdn * 32 * 128 * 128;
    const int64_t r1_elems = (int64_t)s->n_gdn * 8 * 32 * 257;

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) return -1;
    PmArg args[6] = {
        arg_i(s->n_gdn), arg_i(fold_a), arg_i(s->gdn_bf16),
        arg_v32(s->gdn_rank1_log[s->gdn_rank1_parity], 0, r1_elems),
        arg_v16(s->gdn_bf16 ? s->gdn_ssm_buf : s->dummy_buf, 0, s->gdn_bf16 ? state_elems : 4),
        arg_v32(s->gdn_bf16 ? s->dummy_buf : s->gdn_ssm_buf, 0, s->gdn_bf16 ? 4 : state_elems)
    };
    PmStatus st = pm_launch(b, s->kernels[K_GDN_FOLD_RANK1], (int64_t)s->n_gdn * 256, 128, 128, args, 6);
    if (st == PM_OK) pm_barrier(b);
    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        sess_err(s, "GDN rank-1 lazy fold failed: %s", pm_log());
        return -1;
    }
    return 0;
}

/* ---- MTP (`blk.40.nextn`) Forward Helper ---- */
/* Runs blk.40 on `n_tok` pairs (tokens[0..n_tok-1], h_nextn_in[0..n_tok-1]) at MTP KV pos_base.
   Updates res_hc_buf with blk.40 output [n_tok, 8192]; if compute_logits_mode == 1 computes last token logits
   into out_logits_buf; if compute_logits_mode == 2 computes all n_tok logits! */
static PmStatus encode_argmax_rows(Qwen4Session *s, PmBatch b, PmBuffer logits_buf, int64_t logits_off, int n_rows) {
    const int n_vocab = (int)s->gguf.hp.n_vocab;
    const int nb = QWEN4_ARGMAX_BLOCKS;
    PmArg a1[6] = {
        arg_i(n_rows), arg_i(n_vocab), arg_i(nb),
        arg_v32(logits_buf, logits_off, (int64_t)n_rows * n_vocab),
        arg_v32(s->argmax_pval, 0, n_rows * nb),
        arg_v32(s->argmax_pidx, 0, n_rows * nb)
    };
    PmStatus st = pm_launch(b, s->kernels[K_ARGMAX_S1], (int64_t)n_rows * nb, 256, 256, a1, 6);
    if (st != PM_OK) return st;
    pm_barrier(b);

    PmArg a2[8] = {
        arg_i(n_rows), arg_i(n_vocab), arg_i(nb),
        arg_u32(q4_session_eos_id(s)),
        arg_v32(s->argmax_pval, 0, n_rows * nb),
        arg_v32(s->argmax_pidx, 0, n_rows * nb),
        arg_v32(s->argmax_out, 0, n_rows),
        arg_v32(s->argmax_eos_fb, 0, n_rows)
    };
    st = pm_launch(b, s->kernels[K_ARGMAX_S2], n_rows, 1, 32, a2, 8);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static int run_mtp_chunk(Qwen4Session *s, const int32_t *tokens, const Qwen4MropePos *opt_mrope,
                         PmBuffer h_in_buf, int64_t h_in_off,
                         int mtp_pos_base, int mtp_mrope_base, int n_tok,
                         int compute_logits_mode, int use_dvocab_head,
                         PmBuffer out_logits_buf, int64_t out_logits_off,
                         PmBuffer opt_h_out_buf, int64_t opt_h_out_off) {
    if (!s->mtp_ready || n_tok <= 0) return 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int mtp_il = (int)hp->n_layer;
    const Q4LayerGpu *L = &s->layers[mtp_il];
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int hc_dim = dim * hc;
    const int dv = (use_dvocab_head && s->mtp_dvocab_ready && s->w_mtp_dvocab.present &&
                    !has_active_metal_2d_lora(s, &s->w_output)) ? 1 : 0;
    s->cur_x_bf16_ntok = 0;
    s->cur_x_q8_ntok = 0;
    s->attn_q8_ntok = 0;
    s->shexp_q8_ntok = 0;
    s->hc_u_q8_ntok = 0;
    if (s->hc_inj_a_buf) s->hc_inj_buf = s->hc_inj_a_buf;

    uint32_t *t_dst = (uint32_t *)pm_contents(s->toks_buf);
    uint32_t *m_dst = (uint32_t *)pm_contents(s->mrope_buf);
    for (int i = 0; i < n_tok; i++) {
        t_dst[i] = (uint32_t)tokens[i];
        if (opt_mrope) {
            m_dst[i * 3 + 0] = (uint32_t)opt_mrope[i].t;
            m_dst[i * 3 + 1] = (uint32_t)opt_mrope[i].h;
            m_dst[i * 3 + 2] = (uint32_t)opt_mrope[i].w;
        } else {
            uint32_t p = (uint32_t)(mtp_mrope_base + i);
            m_dst[i * 3 + 0] = p;
            m_dst[i * 3 + 1] = p;
            m_dst[i * 3 + 2] = p;
        }
    }

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) { sess_err(s, "pm_begin MTP failed: %s", pm_log()); return -1; }
    PmStatus st;

    /* Lookup tok_embd [n_tok, dim] */
    PmArg a_emb[12] = {
        arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
        arg_v32(s->toks_buf, 0, n_tok),
        arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
        arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
        arg_v16(s->ov_mask_buf, 0, (n_tok + 1) / 2 + 1),
        arg_v32(s->ov_embd_buf, 0, (int64_t)n_tok * dim),
        arg_v32(s->tok_embd_buf, 0, (int64_t)n_tok * dim),
        arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * hc_dim)
    };
    st = pm_launch(b, s->kernels[K_EMBED_HC], n_tok, 256, 256, a_emb, 12);
    if (st == PM_OK) pm_barrier(b);

    /* Per-stream [e_norm ; h_norm_s] -> nextn.eh_proj -> res_hc_buf [n_tok * 4, 2048] */
    if (st == PM_OK) {
        PmArg a_mp[9] = {
            arg_i(n_tok), arg_i(dim), arg_i(hc), arg_f(hp->rms_eps),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(h_in_buf, h_in_off, (int64_t)n_tok * hc_dim),
            arg_v32(s->f32_weights_buf, L->nextn_enorm.f32_off, dim),
            arg_v32(s->f32_weights_buf, L->nextn_hnorm.f32_off, hc_dim),
            arg_v32(s->moe_slot_out, 0, (int64_t)n_tok * hc * (2 * dim))
        };
        st = pm_launch(b, s->kernels[K_MTP_PREP], (int64_t)n_tok * hc, 256, 256, a_mp, 9);
        if (st == PM_OK) pm_barrier(b);
    }
    if (st == PM_OK) {
        st = encode_linear(s, b, &L->nextn_eh_proj, s->moe_slot_out, 0, s->res_hc_buf, 0, n_tok * hc, 0);
        if (st == PM_OK) pm_barrier(b);
    }

    /* blk.40 QSA + folded hc_combine_norm + MoE (KV-only fast path on positions 0 .. N - 2 when no output/logits requested!) */
    if (st == PM_OK) {
        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                           1, 0, 0, s->cur_x_buf, 0);
    }
    if (compute_logits_mode == 0 && opt_h_out_buf == NULL) {
        s->mtp_pen_cnt = 0;
        s->mtp_inv_temp = 0.0f;
        s->mtp_k_req = 0;
        if (st == PM_OK) st = encode_qsa_layer_kv_only(s, b, L, mtp_pos_base, n_tok, s->mrope_buf, 0);
        double gs_kv = 0.0;
        if (st != PM_OK || pm_wait(b, &gs_kv) != PM_OK) {
            if (b && st != PM_OK) pm_abort(b);
            if (q4_drain_load_fence(s) == 0) {
                sess_err(s, "MTP KV-only chunk failed: %s", pm_log());
            }
            return -1;
        }
        return 0;
    }
    if (st == PM_OK) st = encode_qsa_layer(s, b, L, mtp_pos_base, n_tok, s->mrope_buf, 0);

    if (st == PM_OK) {
        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                           1, 1, 0, s->cur_x_buf, 0);
    }
    const int mtp_fold_ok = (dim == 2048 && hc == 4);
    const Q4F32Vec *mtp_next_norm = (mtp_fold_ok && compute_logits_mode != 0) ? &L->nextn_hc_head_norm : NULL;
    const int mtp_norm_last = (compute_logits_mode == 2) ? 0 : 1;
    const int mtp_copy_mode = (mtp_fold_ok && opt_h_out_buf) ? 2 : 0;
    if (st == PM_OK) {
        st = encode_moe_layer(s, b, L, mtp_il, n_tok, s->res_hc_buf, 0,
                              mtp_next_norm, mtp_norm_last, mtp_copy_mode, opt_h_out_buf, opt_h_out_off);
    }

    if (st == PM_OK && opt_h_out_buf && !mtp_copy_mode) {
        st = encode_copy_f32(s, b, s->res_hc_buf, (int64_t)(n_tok - 1) * hc_dim * 4, opt_h_out_buf, opt_h_out_off, hc_dim);
    }

    const int pen_cnt = s->mtp_pen_cnt;
    const float inv_t = (s->mtp_inv_temp > 0.0f) ? s->mtp_inv_temp : 1.0f;
    const int k_req = (s->mtp_k_req > 0) ? s->mtp_k_req : QWEN4_TOPK_K;
    s->mtp_pen_cnt = 0;
    s->mtp_inv_temp = 0.0f;
    s->mtp_k_req = 0;

    if (st == PM_OK && compute_logits_mode != 0) {
        int lg_tok = (compute_logits_mode == 2) ? n_tok : 1;
        int64_t h_off = (compute_logits_mode == 2) ? 0 : ((int64_t)(n_tok - 1) * hc_dim * 4);
        const int use_dv_now = (dv && lg_tok == 1) ? 1 : 0;
        const int v_len = use_dv_now ? QWEN4_DVOCAB_SIZE : (int)hp->n_vocab;
        st = encode_hc_mix(s, b, lg_tok, s->res_hc_buf, h_off,
                           &L->nextn_hc_head_norm, NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                           0, 0, mtp_next_norm ? 1 : 0, s->cur_x_buf, 0);
        if (st == PM_OK) {
            const Q4GpuWeight *w_head = use_dv_now ? &s->w_mtp_dvocab : &s->w_output;
            st = encode_linear(s, b, w_head, s->cur_x_buf, 0, out_logits_buf, out_logits_off, lg_tok, 0);
        }
        if (st == PM_OK && pen_cnt > 0) {
            pm_barrier(b);
            st = encode_apply_penalties(s, b, out_logits_buf, out_logits_off, v_len, pen_cnt);
        }
        if (st == PM_OK && compute_logits_mode == 3) {
            pm_barrier(b);
            st = encode_argmax_conf_one(s, b, out_logits_buf, out_logits_off, use_dv_now);
        } else if (st == PM_OK && compute_logits_mode == 4) {
            pm_barrier(b);
            st = encode_topk64_rows(s, b, out_logits_buf, out_logits_off, 1, v_len, use_dv_now, inv_t, k_req);
        }
    }

    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        if (q4_drain_load_fence(s) == 0) {
            sess_err(s, "MTP chunk failed: %s", pm_log());
        }
        return -1;
    }
    return 0;
}

/* ---- Native 5-Layer B=8 DFlash2 Block-Diffusion Execution ---- */

static void dflash_reset_supplement(Qwen4Session *s) {
    if (!s || !s->dflash_ready || !s->dflash_supp_stamp) return;
    const int V = (int)s->gguf.hp.n_vocab;
    coax_v_t_DfSupplement vs = { &s->dflash_supp, 1 };
    coax_v_u32 vst = { s->dflash_supp_stamp, V };
    (void)q4_dflash_supp_reset(vs, V, vst);
    for (int i = 0; i < QWEN4_DFLASH_MAX_SUPP; i++) s->dflash_supp_gpu_ids[i] = -1;
}

static void dflash_note_tokens(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !s->dflash_ready || !tokens || n_tokens <= 0 || !s->dflash_in_dv || !s->dflash_supp_stamp) return;
    const int V = (int)s->gguf.hp.n_vocab;
    coax_v_t_DfSupplement vs = { &s->dflash_supp, 1 };
    coax_v_u8  vdv = { s->dflash_in_dv, V };
    coax_v_u32 vst = { s->dflash_supp_stamp, V };
    coax_v_s32 vt  = { (int32_t *)tokens, n_tokens };
    (void)q4_dflash_supp_note_tokens(vs, V, QWEN4_DFLASH_MAX_SUPP, vdv, vst, vt);
}

static void dflash_sync_supplement_gpu(Qwen4Session *s) {
    if (!s || !s->dflash_ready || !s->dflash_supp.dirty) return;
    uint32_t *qs_dst  = (uint32_t *)pm_contents(s->dflash_supp_qs_buf);
    uint16_t *ds_dst  = (uint16_t *)pm_contents(s->dflash_supp_ds_buf);
    int32_t  *ids_dst = (int32_t *)pm_contents(s->dflash_supp_ids_buf);
    int cnt = (int)s->dflash_supp.count;
    for (int i = 0; i < cnt && i < QWEN4_DFLASH_MAX_SUPP; i++) {
        int32_t tid = s->dflash_supp.ids.e[i];
        if (tid != s->dflash_supp_gpu_ids[i]) {
            qwen4_dflash_quantize_output_row_q8s(&s->gguf.output, tid, qs_dst + (size_t)i * 512u, ds_dst + (size_t)i * 64u);
            ids_dst[i] = tid;
            s->dflash_supp_gpu_ids[i] = tid;
        }
    }
    s->dflash_supp.dirty = 0;
}

static PmStatus encode_df_mm_q8s(Qwen4Session *s, PmBatch b, int rows, int cols, int n_tok,
                                 PmBuffer qs_buf, int64_t blk_off, PmBuffer ds_buf,
                                 PmBuffer x_bf16_buf, int64_t x_byte_off,
                                 PmBuffer out_buf, int64_t out_byte_off) {
    if (s->m5_mode && (cols & 31) == 0 && (int64_t)n_tok * cols <= (int64_t)s->prefill_chunk * 16384LL) {
        int64_t x_cnt = (int64_t)n_tok * cols, x_blks = x_cnt / 32, w_blks = (int64_t)rows * (cols / 32);
        int64_t qs_o = 0, ds_o = 0, sm_o = 0;
        m5_scr_q8_region(s, 2, &qs_o, &ds_o, &sm_o);
        pm_barrier(b);
        PmArg aq[4] = {
            arg_i(x_blks), arg_v16(x_bf16_buf, x_byte_off, x_cnt),
            arg_v8(s->x_bf16_scr, qs_o, x_cnt), arg_v16(s->x_bf16_scr, ds_o, x_blks)
        };
        PmStatus st = pm_launch(b, s->kernels[K_M5_QUANT_BF16_Q8_1], (x_blks + 7) / 8, 128, 128, aq, 4);
        if (st != PM_OK) return st;
        pm_barrier(b);
        int use_64  = (n_tok >= 16) ? 1 : 0;
        int r_tiles = (rows + 63) / 64;
        int t_tiles = use_64 ? ((n_tok + 63) / 64) : ((n_tok + 7) / 8);
        int ki = use_64 ? K_M5_MM_Q8S_64 : K_M5_MM_Q8S_8;
        PmArg am[8] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok),
            arg_v8(qs_buf, blk_off * 32, w_blks * 32), arg_v16(ds_buf, blk_off * 2, w_blks),
            arg_v8(s->x_bf16_scr, qs_o, x_cnt), arg_v16(s->x_bf16_scr, ds_o, x_blks),
            arg_v32(out_buf, out_byte_off, (int64_t)n_tok * rows)
        };
        return pm_launch(b, s->kernels[ki], (int64_t)t_tiles * r_tiles, 128, 128, am, 8);
    }
    const int r_tiles = (rows + 63) / 64;
    const int use_64  = (n_tok >= 32) ? 1 : 0;
    const int t_tiles = use_64 ? ((n_tok + 63) / 64) : ((n_tok + 15) / 16);
    const int64_t w_blks = (int64_t)rows * (cols / 32);
    PmArg am[7] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_v32(qs_buf, blk_off * 32, w_blks * 8),
        arg_v16(ds_buf, blk_off * 2, w_blks),
        arg_v16(x_bf16_buf, x_byte_off, (int64_t)n_tok * cols),
        arg_v32(out_buf, out_byte_off, (int64_t)n_tok * rows)
    };
    return pm_launch(b, s->kernels[use_64 ? K_MM_Q8S : K_MM_Q8S_16],
                     (int64_t)t_tiles * r_tiles, 128, 128, am, 7);
}

static PmStatus encode_dflash_context_kv(Qwen4Session *s, PmBatch b, int feat_row_off, int pos0, int n_rows) {
    if (!s->dflash_ready || n_rows <= 0) return PM_OK;
    int32_t *ctrl = (int32_t *)pm_contents(s->dflash_ctrl_buf);
    ctrl[5] = pos0;
    ctrl[6] = n_rows;

    PmStatus st = encode_df_mm_q8s(s, b, 2048, 10240, n_rows,
                                   s->dflash_q8s_qs_buf, 0, s->dflash_q8s_ds_buf,
                                   s->dflash_feat_buf, (int64_t)feat_row_off * 10240LL * 2LL,
                                   s->dflash_f32_scr, 0);
    if (st == PM_OK) pm_barrier(b);
    if (st == PM_OK) {
        PmArg an[5] = {
            arg_i(n_rows), arg_f(s->dflash_eps),
            arg_v32(s->dflash_f32_scr, 0, (int64_t)n_rows * 2048),
            arg_v16(s->dflash_bf16_buf, DF_BF16_HNORM_OFF * 2, 2048),
            arg_v16(s->dflash_ctx_buf, 0, (int64_t)n_rows * 2048)
        };
        st = pm_launch(b, s->kernels[K_DF_RMSNORM_BF16], n_rows, 256, 256, an, 5);
        if (st == PM_OK) pm_barrier(b);
    }
    for (int l = 0; l < QWEN4_DFLASH_LAYERS && st == PM_OK; l++) {
        int64_t kv_blk = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE + DF_Q8S_KV_OFF;
        int kn_u16 = DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE + 4224;
        st = encode_df_mm_q8s(s, b, 512, 2048, n_rows,
                              s->dflash_q8s_qs_buf, kv_blk, s->dflash_q8s_ds_buf,
                              s->dflash_ctx_buf, 0, s->dflash_f32_scr, 0);
        if (st == PM_OK) pm_barrier(b);
        if (st == PM_OK) {
            PmArg akv[9] = {
                arg_i(n_rows), arg_i(l * QWEN4_DFLASH_RING_CAP * 256), arg_f(s->dflash_eps),
                arg_v32(s->dflash_ctrl_buf, 0, 8),
                arg_v32(s->dflash_f32_scr, 0, (int64_t)n_rows * 512),
                arg_v16(s->dflash_bf16_buf, (int64_t)kn_u16 * 2, 128),
                arg_v32(s->dflash_inv_freq_buf, 0, 128),
                arg_v16(s->dflash_k_ring_buf, 0, 5 * 2048 * 256),
                arg_v16(s->dflash_v_ring_buf, 0, 5 * 2048 * 256)
            };
            st = pm_launch(b, s->kernels[K_DF_CTX_KV_WRITE], (int64_t)n_rows * 2, 64, 64, akv, 9);
            if (st == PM_OK) pm_barrier(b);
        }
    }
    if (st == PM_OK) s->dflash_pos = pos0 + n_rows;
    return st;
}

static int flush_dflash_pending(Qwen4Session *s) {
    if (!s || !s->dflash_ready || s->dflash_pend_n <= 0) return 0;
    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        sess_err(s, "pm_begin dflash flush failed: %s", pm_log());
        return -1;
    }
    int pn = s->dflash_pend_n;
    s->dflash_pend_n = 0;
    PmStatus st = encode_dflash_context_kv(s, b, 0, s->dflash_pend_pos, pn);
    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        sess_err(s, "flush_dflash_pending failed: %s", pm_log());
        return -1;
    }
    return 0;
}

static int run_dflash_draft_block(Qwen4Session *s, int32_t anchor_token,
                                  const int32_t *clamp_toks, int n_clamp, float temp,
                                  const float u_draws_7[7], double *out_draft_sec) {
    dflash_note_tokens(s, &anchor_token, 1);
    if (clamp_toks && n_clamp > 0) dflash_note_tokens(s, clamp_toks, n_clamp);
    dflash_sync_supplement_gpu(s);

    int32_t *ctrl = (int32_t *)pm_contents(s->dflash_ctrl_buf);
    uint32_t tbits = 0;
    if (temp > 1e-6f) memcpy(&tbits, &temp, sizeof(tbits));
    ctrl[0] = anchor_token;
    ctrl[1] = s->pos;
    ctrl[2] = s->dflash_min_pos;
    ctrl[3] = (int32_t)tbits;
    ctrl[4] = (int32_t)s->dflash_supp.count;
    ctrl[5] = s->dflash_pend_pos;
    ctrl[6] = s->dflash_pend_n;
    ctrl[7] = s->dflash_is_causal;
    ctrl[8] = anchor_token;
    for (int j = 0; j < 7; j++) {
        ctrl[9 + j] = (clamp_toks && j < n_clamp) ? clamp_toks[j] : -1;
    }
    memcpy(pm_contents(s->dflash_udraw_buf), u_draws_7, 7u * sizeof(float));

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        sess_err(s, "pm_begin dflash failed: %s", pm_log());
        return -1;
    }
    PmStatus st = PM_OK;
    if (s->dflash_pend_n > 0) {
        int pn = s->dflash_pend_n;
        s->dflash_pend_n = 0;
        st = encode_dflash_context_kv(s, b, 0, s->dflash_pend_pos, pn);
    }

    if (st == PM_OK) {
        PmArg ae[9] = {
            arg_i(s->w_tok_embd.type), arg_f(s->dflash_eps),
            arg_v32(s->dflash_ctrl_buf, 0, 16),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->dflash_bf16_buf, DF_BF16_MASK_OFF * 2, 2048),
            arg_v16(s->dflash_bf16_buf, DF_BF16_LN_BASE * 2, 2048),
            arg_v16(s->dflash_x_buf, 0, 8 * 2048),
            arg_v16(s->dflash_n_buf, 0, 8 * 2048)
        };
        st = pm_launch(b, s->kernels[K_DF_EMBED_BLOCK], 8, 256, 256, ae, 9);
        if (st == PM_OK) pm_barrier(b);
    }

    for (int l = 0; l < QWEN4_DFLASH_LAYERS && st == PM_OK; l++) {
        const int64_t l_q8 = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE;
        const int ln_base  = DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE;

        /* 1. Attention dynamic 2-tap grouped conv + QKV + SWA + O + conv residual + post_attn_ln */
        st = encode_df_mm_q8s(s, b, 512, 2048, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_AC_OFF,
                              s->dflash_q8s_ds_buf, s->dflash_n_buf, 0, s->dflash_cproj_buf, 0);
        if (st == PM_OK) pm_barrier(b);
        if (st == PM_OK) {
            PmArg acp[5] = {
                arg_i((2 * l + 0) * 8192), arg_v16(s->dflash_n_buf, 0, 8 * 2048),
                arg_v32(s->dflash_cproj_buf, 0, 8 * 512),
                arg_v16(s->dflash_bf16_buf, DF_BF16_BASEK_OFF * 2, 81920),
                arg_v16(s->dflash_y_buf, 0, 8 * 2048)
            };
            st = pm_launch(b, s->kernels[K_DF_CONV_PREPARE], 8, 256, 256, acp, 5);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_df_mm_q8s(s, b, 2560, 2048, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_QKV_OFF,
                                  s->dflash_q8s_ds_buf, s->dflash_y_buf, 0, s->dflash_f32_scr, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg aqk[10] = {
                arg_i(ln_base + 4096), arg_i(ln_base + 4224), arg_f(s->dflash_eps),
                arg_v32(s->dflash_ctrl_buf, 0, 8), arg_v32(s->dflash_f32_scr, 0, 8 * 2560),
                arg_v16(s->dflash_bf16_buf, 0, DF_BF16_BASEK_OFF), arg_v32(s->dflash_inv_freq_buf, 0, 128),
                arg_v16(s->dflash_q_buf, 0, 8 * 2048), arg_v16(s->dflash_k_buf, 0, 8 * 256),
                arg_v16(s->dflash_v_buf, 0, 8 * 256)
            };
            st = pm_launch(b, s->kernels[K_DF_QK_NORM_ROPE], 160, 64, 64, aqk, 10);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg asw[8] = {
                arg_i(l * QWEN4_DFLASH_RING_CAP * 256), arg_v32(s->dflash_ctrl_buf, 0, 8),
                arg_v16(s->dflash_q_buf, 0, 8 * 2048), arg_v16(s->dflash_k_buf, 0, 8 * 256),
                arg_v16(s->dflash_v_buf, 0, 8 * 256), arg_v16(s->dflash_k_ring_buf, 0, 5 * 2048 * 256),
                arg_v16(s->dflash_v_ring_buf, 0, 5 * 2048 * 256),
                arg_v32(s->dflash_swa_ws_buf, 0, 32 * 128 * 132)
            };
            st = pm_launch(b, s->kernels[K_DF_SWA_SPLIT], 256, 256, 256, asw, 8);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg amg[2] = { arg_v32(s->dflash_swa_ws_buf, 0, 32 * 128 * 132), arg_v16(s->dflash_y_buf, 0, 8 * 2048) };
            st = pm_launch(b, s->kernels[K_DF_SWA_MERGE], 128, 32, 32, amg, 2);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_df_mm_q8s(s, b, 2048, 2048, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_O_OFF,
                                  s->dflash_q8s_ds_buf, s->dflash_y_buf, 0, s->dflash_f32_scr, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg acf[10] = {
                arg_i((2 * l + 0) * 8192), arg_i(ln_base + 2048), arg_i(0), arg_f(s->dflash_eps),
                arg_v32(s->dflash_f32_scr, 0, 8 * 2048), arg_v32(s->dflash_cproj_buf, 0, 8 * 512),
                arg_v16(s->dflash_bf16_buf, DF_BF16_BASEK_OFF * 2, 81920), arg_v16(s->dflash_x_buf, 0, 8 * 2048),
                arg_v16(s->dflash_bf16_buf, 0, DF_BF16_BASEK_OFF), arg_v16(s->dflash_n_buf, 0, 8 * 2048)
            };
            st = pm_launch(b, s->kernels[K_DF_CONV_FINISH_NORM], 8, 256, 256, acf, 10);
            if (st == PM_OK) pm_barrier(b);
        }

        /* 2. MLP dynamic 2-tap grouped conv + SwiGLU + Down + conv residual + next norm */
        if (st == PM_OK) {
            st = encode_df_mm_q8s(s, b, 512, 2048, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_MC_OFF,
                                  s->dflash_q8s_ds_buf, s->dflash_n_buf, 0, s->dflash_cproj_buf, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg mcp[5] = {
                arg_i((2 * l + 1) * 8192), arg_v16(s->dflash_n_buf, 0, 8 * 2048),
                arg_v32(s->dflash_cproj_buf, 0, 8 * 512),
                arg_v16(s->dflash_bf16_buf, DF_BF16_BASEK_OFF * 2, 81920),
                arg_v16(s->dflash_y_buf, 0, 8 * 2048)
            };
            st = pm_launch(b, s->kernels[K_DF_CONV_PREPARE], 8, 256, 256, mcp, 5);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_df_mm_q8s(s, b, 12288, 2048, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_GU_OFF,
                                  s->dflash_q8s_ds_buf, s->dflash_y_buf, 0, s->dflash_f32_scr, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            PmArg asg[2] = { arg_v32(s->dflash_f32_scr, 0, 8 * 12288), arg_v16(s->dflash_mlp_h_buf, 0, 8 * 6144) };
            st = pm_launch(b, s->kernels[K_DF_SWIGLU_BF16], 192, 256, 256, asg, 2);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_df_mm_q8s(s, b, 2048, 6144, 8, s->dflash_q8s_qs_buf, l_q8 + DF_Q8S_DN_OFF,
                                  s->dflash_q8s_ds_buf, s->dflash_mlp_h_buf, 0, s->dflash_f32_scr, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            int next_nw = (l + 1 < QWEN4_DFLASH_LAYERS) ? (DF_BF16_LN_BASE + (l + 1) * DF_BF16_LN_STRIDE) : DF_BF16_NORM_OFF;
            PmArg mcf[10] = {
                arg_i((2 * l + 1) * 8192), arg_i(next_nw), arg_i((l + 1 < QWEN4_DFLASH_LAYERS) ? 0 : 1), arg_f(s->dflash_eps),
                arg_v32(s->dflash_f32_scr, 0, 8 * 2048), arg_v32(s->dflash_cproj_buf, 0, 8 * 512),
                arg_v16(s->dflash_bf16_buf, DF_BF16_BASEK_OFF * 2, 81920), arg_v16(s->dflash_x_buf, 0, 8 * 2048),
                arg_v16(s->dflash_bf16_buf, 0, DF_BF16_BASEK_OFF), arg_v16(s->dflash_n_buf, 0, 8 * 2048)
            };
            st = pm_launch(b, s->kernels[K_DF_CONV_FINISH_NORM], 8, 256, 256, mcf, 10);
            if (st == PM_OK) pm_barrier(b);
        }
    }

    /* 3. Concurrent 40,960 dvocab + 512 supplement + [256, 2048] selector projection on slots 0..6 */
    if (st == PM_OK) {
        st = encode_df_mm_q8s(s, b, QWEN4_DVOCAB_SIZE, 2048, 7,
                              s->mtp_dvocab_qs_buf, 0, s->mtp_dvocab_ds_buf,
                              s->dflash_n_buf, 0, s->dflash_logits_buf, 0);
    }
    if (st == PM_OK && s->dflash_supp.count > 0) {
        st = encode_df_mm_q8s(s, b, QWEN4_DFLASH_MAX_SUPP, 2048, 7,
                              s->dflash_supp_qs_buf, 0, s->dflash_supp_ds_buf,
                              s->dflash_n_buf, 0, s->dflash_supp_lg_buf, 0);
    }
    if (st == PM_OK) {
        PmArg asp[6] = {
            arg_i(256), arg_i(2048), arg_i(7),
            arg_v32(s->dflash_bf16_buf, DF_BF16_SELPROJ_OFF * 2, (256 * 2048) / 2),
            arg_v16(s->dflash_n_buf, 0, 7 * 2048),
            arg_v32(s->dflash_gproj_buf, 0, 7 * 256)
        };
        st = pm_launch(b, s->kernels[K_MM_BF16_X16_16], 4, 128, 128, asp, 6);
    }
    if (st == PM_OK) pm_barrier(b);

    /* 4. Top-16 S1 + Top-16 S2 + Rank-256 Bilinear Candidate Walk */
    if (st == PM_OK) {
        PmArg as1[5] = {
            arg_i(QWEN4_DVOCAB_SIZE), arg_v32(s->dflash_logits_buf, 0, 7 * QWEN4_DVOCAB_SIZE),
            arg_v32(s->dvocab_ids_buf, 0, QWEN4_DVOCAB_SIZE),
            arg_v32(s->dflash_s1_vals_buf, 0, 7 * 512), arg_v32(s->dflash_s1_ids_buf, 0, 7 * 512)
        };
        st = pm_launch(b, s->kernels[K_DF_TOPK16_S1], 224, 256, 256, as1, 5);
        if (st == PM_OK) pm_barrier(b);
    }
    if (st == PM_OK) {
        PmArg as2[7] = {
            arg_v32(s->dflash_ctrl_buf, 0, 8),
            arg_v32(s->dflash_s1_vals_buf, 0, 7 * 512), arg_v32(s->dflash_s1_ids_buf, 0, 7 * 512),
            arg_v32(s->dflash_supp_lg_buf, 0, 7 * 512), arg_v32(s->dflash_supp_ids_buf, 0, 512),
            arg_v32(s->dflash_tk_vals_buf, 0, 7 * 16), arg_v32(s->dflash_tk_ids_buf, 0, 7 * 16)
        };
        st = pm_launch(b, s->kernels[K_DF_TOPK16_S2], 7, 256, 256, as2, 7);
        if (st == PM_OK) pm_barrier(b);
    }
    if (st == PM_OK) {
        const int64_t cb_elems = (int64_t)s->gguf.hp.n_vocab * 256;
        PmArg asc[11] = {
            arg_v32(s->dflash_ctrl_buf, 0, 8),
            arg_v32(s->dflash_tk_vals_buf, 0, 7 * 16), arg_v32(s->dflash_tk_ids_buf, 0, 7 * 16),
            arg_v32(s->dflash_gproj_buf, 0, 7 * 256),
            arg_v16(s->dflash_pred_cb_buf, 0, cb_elems), arg_v16(s->dflash_succ_cb_buf, 0, cb_elems),
            arg_v32(s->dflash_udraw_buf, 0, 8),
            arg_v32(s->dflash_drafts_buf, 0, 8), arg_v32(s->dflash_vbatch_buf, 0, 8),
            arg_v32(s->dflash_dist_ids_buf, 0, 7 * 16), arg_v32(s->dflash_dist_probs_buf, 0, 7 * 16)
        };
        st = pm_launch(b, s->kernels[K_DF_SELECT_CANDS], 1, 256, 256, asc, 11);
    }

    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        sess_err(s, "run_dflash_draft_block failed: %s", pm_log());
        return -1;
    }
    if (out_draft_sec) *out_draft_sec = gs;
    return 0;
}

static PmStatus encode_m5_mm_act_1(Qwen4Session *s, PmBatch b, const Q4GpuWeight *w, PmBuffer y_buf, int64_t y_off) {
    if (!w->present) return PM_ARGUMENT;
    int r_tiles8 = (w->rows + 7) / 8;
    if (w->cols == 2048 && w->type == QWEN4_INTERNAL_I4B) {
        PmArg am[10] = {
            arg_i(w->rows), arg_i(2048), arg_i(w->m5_has_dmin),
            arg_v32(w->buf, w->byte_off, w->nbytes / 4), arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
            w->m5_has_dmin ? arg_v16(w->mn_buf, w->mn_byte_off, w->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
            arg_v32(s->m5_act_buf, 32768, 512), arg_v16(s->m5_act_buf, 24576, 64),
            w->m5_has_dmin ? arg_v32(s->m5_act_buf, 28672, 64) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
            arg_v32(y_buf, y_off, w->rows)
        };
        return pm_launch(b, s->kernels[K_M5_GEMV_I4B_1], r_tiles8, 128, 128, am, 10);
    }
    if (w->cols == 2048 && w->type == QWEN4_INTERNAL_Q8S) {
        PmArg am[7] = {
            arg_i(w->rows), arg_i(2048),
            arg_v32(w->buf, w->byte_off, w->nbytes / 4), arg_v16(w->ds_buf, w->ds_byte_off, w->ds_nbytes / 2),
            arg_v32(s->m5_act_buf, 0, 512), arg_v16(s->m5_act_buf, 24576, 64),
            arg_v32(y_buf, y_off, w->rows)
        };
        return pm_launch(b, s->kernels[K_M5_GEMV_Q8S_1], r_tiles8, 128, 128, am, 7);
    }
    s->cur_x_q8_ntok = 0;
    return encode_linear(s, b, w, s->cur_x_buf, 0, y_buf, y_off, 1, 0);
}

static PmStatus encode_m5_hc_first_1_launch(Qwen4Session *s, PmBatch b, int il, int df_dst_eff) {
    const Q4LayerGpu *L = &s->layers[il];
    const Q4M5Arena *ga = &s->m5_grps[s->m5_grp_hc_attn[il]];
    int hc_q8s = (L->hc_attn_down_inject.type == QWEN4_INTERNAL_Q8S) ? 1 : 0;
    int tap_sl = (df_dst_eff >= 0 && s->dflash_tap_slot[il] >= 0) ? s->dflash_tap_slot[il] : 7;
    int cfg0 = s->m5_decode_tgs | (hc_q8s << 10) | (1 << 11) | ((tap_sl & 7) << 13) | ((df_dst_eff + 1) << 16);
    PmArg ah[21] = {
        arg_i(cfg0), arg_i(L->hc_attn_norm.f32_off >> 2),
        arg_i(L->hc_attn_down_inject.m5_blk_off), arg_i(L->hc_attn_up.m5_blk_off), arg_f(s->gguf.hp.rms_eps),
        arg_v32(ga->i4b_qs, 0, ga->i4b_blks > 0 ? ga->i4b_blks * 4 : 4),
        arg_v16(ga->i4b_ds, 0, ga->i4b_blks > 0 ? ga->i4b_blks : 8),
        arg_v16(ga->i4b_mn, 0, ga->i4b_mn_blks > 0 ? ga->i4b_mn_blks : 8),
        arg_v32(ga->q8s_qs, 0, ga->q8s_blks > 0 ? ga->q8s_blks * 8 : 8),
        arg_v16(ga->q8s_ds, 0, ga->q8s_blks > 0 ? ga->q8s_blks : 8),
        arg_v32(s->f32_weights_buf, 0, s->f32_weights_bytes / 4),
        arg_v32(s->res_hc_buf, 0, 8192), arg_v32(s->hc_inj_buf, 0, 4), arg_v32(s->cur_x_buf, 0, 2048),
        (df_dst_eff >= 0) ? arg_v16(s->dflash_feat_buf, 0, (int64_t)(df_dst_eff + 1) * 10240LL) : arg_v16(s->dummy_buf, 0, 8),
        arg_v32(s->m5_act_buf, 0, 6144), arg_v32(s->m5_act_buf, 32768, 6144),
        arg_v16(s->m5_act_buf, 24576, 768), arg_v32(s->m5_act_buf, 28672, 768),
        arg_v32(s->m5_scr_f32_buf, 0, 65536), arg_v32(s->m5_scr_u32_buf, 0, 64)
    };
    PmStatus st = pm_launch(b, s->kernels[K_M5_HC_FIRST_1], s->m5_decode_tgs, 128, 128, ah, 21);
    if (st == PM_OK) pm_barrier(b);
    return st;
}

static PmStatus encode_m5_qsa_attn_1(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L, int pos_base, int *out_fused_splits) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    Q4QsaSlot *qs = &s->qsa[L->qsa_slot];
    const int n_head = (int)hp->n_head, n_head_kv = (int)hp->n_head_kv;
    const int s1 = (int)hp->rope_sections[1], s2 = (int)hp->rope_sections[2];
    const float theta = hp->rope_freq_base, eps = hp->rms_eps, kq_scale = 1.0f / sqrtf((float)hp->key_length);
    const int use_qk = L->attn_qk_merged.present ? 1 : 0, use_ikq = L->indexer_kq_merged.present ? 1 : 0;
    const int qg_stride = use_qk ? (n_head * 512 + n_head_kv * 256) : (n_head * 512), ikq_stride = use_ikq ? 640 : 512;
    if (out_fused_splits) *out_fused_splits = 1;
    PmStatus st;
    if (use_qk && use_ikq && L->attn_qk_merged.cols == 2048 && L->attn_v.cols == 2048 && L->indexer_kq_merged.cols == 2048 &&
        (L->attn_qk_merged.type == QWEN4_INTERNAL_I4B || L->attn_qk_merged.type == QWEN4_INTERNAL_Q8S) &&
        (L->attn_v.type == QWEN4_INTERNAL_I4B || L->attn_v.type == QWEN4_INTERNAL_Q8S) &&
        L->indexer_kq_merged.type == QWEN4_INTERNAL_Q8S) {
        const Q4GpuWeight *w0 = &L->attn_qk_merged, *w1 = &L->attn_v, *w2 = &L->indexer_kq_merged;
        int w0_q8 = (w0->type == QWEN4_INTERNAL_Q8S) ? 1 : 0, w0_mn = (!w0_q8 && w0->m5_has_dmin) ? 1 : 0;
        int w1_q8 = (w1->type == QWEN4_INTERNAL_Q8S) ? 1 : 0, w1_mn = (!w1_q8 && w1->m5_has_dmin) ? 1 : 0;
        int fl = w0_q8 | (w0_mn << 1) | (w1_q8 << 2) | (w1_mn << 3);
        int tot_t8 = (w0->rows + 7) / 8 + (w1->rows + 7) / 8 + (w2->rows + 7) / 8;
        PmArg apj[21] = {
            arg_i(w0->rows), arg_i(w1->rows), arg_i(w2->rows), arg_i(fl),
            w0_q8 ? arg_v32(s->m5_ro_dummy_buf, 0, 4) : arg_v32(w0->buf, w0->byte_off, w0->nbytes / 4),
            w0_q8 ? arg_v32(w0->buf, w0->byte_off, w0->nbytes / 4) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
            arg_v16(w0->ds_buf, w0->ds_byte_off, w0->ds_nbytes / 2),
            w0_mn ? arg_v16(w0->mn_buf, w0->mn_byte_off, w0->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
            w1_q8 ? arg_v32(s->m5_ro_dummy_buf, 0, 4) : arg_v32(w1->buf, w1->byte_off, w1->nbytes / 4),
            w1_q8 ? arg_v32(w1->buf, w1->byte_off, w1->nbytes / 4) : arg_v32(s->m5_ro_dummy_buf, 0, 4),
            arg_v16(w1->ds_buf, w1->ds_byte_off, w1->ds_nbytes / 2),
            w1_mn ? arg_v16(w1->mn_buf, w1->mn_byte_off, w1->mn_nbytes / 2) : arg_v16(s->m5_ro_dummy_buf, 0, 4),
            arg_v32(w2->buf, w2->byte_off, w2->nbytes / 4), arg_v16(w2->ds_buf, w2->ds_byte_off, w2->ds_nbytes / 2),
            arg_v32(s->m5_act_buf, 0, 512), arg_v32(s->m5_act_buf, 32768, 512),
            arg_v16(s->m5_act_buf, 24576, 64), arg_v32(s->m5_act_buf, 28672, 64),
            arg_v32(s->qkv_gate_buf, 0, w0->rows), arg_v32(s->attn_v_buf, 0, w1->rows), arg_v32(s->idx_q_raw, 0, w2->rows)
        };
        st = pm_launch(b, s->kernels[K_M5_QSA_PROJ_1], tot_t8, 128, 128, apj, 21);
    } else {
        if (use_qk) st = encode_m5_mm_act_1(s, b, &L->attn_qk_merged, s->qkv_gate_buf, 0);
        else {
            st = encode_m5_mm_act_1(s, b, &L->attn_q, s->qkv_gate_buf, 0);
            if (st == PM_OK) st = encode_m5_mm_act_1(s, b, &L->attn_k, s->attn_k_buf, 0);
        }
        if (st == PM_OK) st = encode_m5_mm_act_1(s, b, &L->attn_v, s->attn_v_buf, 0);
        if (st == PM_OK) {
            if (use_ikq) st = encode_m5_mm_act_1(s, b, &L->indexer_kq_merged, s->idx_q_raw, 0);
            else {
                st = encode_m5_mm_act_1(s, b, &L->indexer_k_proj, s->idx_k_raw, 0);
                if (st == PM_OK) st = encode_m5_mm_act_1(s, b, &L->indexer_q_proj, s->idx_q_raw, 0);
            }
        }
    }
    if (st != PM_OK) return st;
    pm_barrier(b);

    int64_t kv_cap_u16 = (int64_t)s->kv_cap_ctx * n_head_kv * (int64_t)q4_kv_head_u16(s->kv_mode);
    int64_t kp_cnt = (int64_t)s->kv_cap_blocks * 128;
    PmArg ap[28] = {
        arg_i(1), arg_i(pos_base), arg_i(n_head), arg_i(n_head_kv),
        arg_i(qg_stride), arg_i(use_qk), arg_i(ikq_stride), arg_i(use_ikq), arg_i(s->kv_mode),
        arg_i(s1), arg_i(s2), arg_f(theta), arg_f(eps),
        arg_v32(s->qkv_gate_buf, 0, qg_stride),
        arg_v32(use_qk ? s->dummy_buf : s->attn_k_buf, 0, use_qk ? 4 : (n_head_kv * 256)),
        arg_v32(s->attn_v_buf, 0, n_head_kv * 256),
        arg_v32(s->f32_weights_buf, L->attn_q_norm.f32_off, 256), arg_v32(s->f32_weights_buf, L->attn_k_norm.f32_off, 256),
        arg_v32(use_ikq ? s->dummy_buf : s->idx_k_raw, 0, use_ikq ? 4 : 128), arg_v32(s->idx_q_raw, 0, ikq_stride),
        arg_v32(s->f32_weights_buf, L->indexer_q_norm.f32_off, 128), arg_v32(s->mrope_buf, 0, 3),
        arg_v32(s->attn_q_rot, 0, n_head * 256), arg_v16(qs->k_cache_bf16, 0, kv_cap_u16), arg_v16(qs->v_cache_bf16, 0, kv_cap_u16),
        arg_v32(qs->k_raw_ring, 0, 4096 * 128), arg_v32(qs->pos_ring, 0, 4096 * 3), arg_v32(s->idx_q_rot, 0, 512)
    };
    st = (s->kv_mode <= 1) ? pm_launch(b, s->kernels[K_QSA_PREP_BF16], n_head + 2 * n_head_kv + 8, 32, 32, ap, 28)
                           : pm_launch(b, s->kernels[K_QSA_PREP_FUSED], (n_head + 2 * n_head_kv + 11) / 4, 128, 128, ap, 28);
    if (st != PM_OK) return st;
    pm_barrier(b);

    int b_start = pos_base / 4, b_end = (pos_base + 1) / 4;
    if (L->qsa_slot < s->n_qsa_trunk && s->qsa_repool_nb > 0) {
        if (s->qsa_repool_b0 < b_start) b_start = s->qsa_repool_b0;
        if (s->qsa_repool_b0 + s->qsa_repool_nb > b_end) b_end = s->qsa_repool_b0 + s->qsa_repool_nb;
    }
    int all_dense = (s->disable_qsa || b_end <= 512) ? 1 : 0;
    if (b_end > b_start) {
        PmArg apl[12] = {
            arg_i(b_start), arg_i(b_end - b_start), arg_i(s1), arg_i(s2), arg_i(s->kpool_fp16), arg_f(theta), arg_f(eps),
            arg_v32(qs->k_raw_ring, 0, 4096 * 128), arg_v32(qs->pos_ring, 0, 4096 * 3), arg_v32(s->f32_weights_buf, L->indexer_k_norm.f32_off, 128),
            arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
            arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4)
        };
        st = pm_launch(b, s->kernels[K_QSA_POOL], b_end - b_start, 128, 128, apl, 12);
        if (st != PM_OK) return st;
        if (!all_dense) pm_barrier(b);
    }
    if (!all_dense) {
        int max_cb = (pos_base + 1) / 4;
        if (!s->disable_qsa && max_cb > 512) {
            int b_tiles = (max_cb + 31) / 32;
            PmArg asc[9] = {
                arg_i(1), arg_i(pos_base), arg_i(b_tiles), arg_i(s->kv_cap_blocks), arg_i(s->kpool_fp16),
                arg_v32(s->idx_q_rot, 0, 512),
                arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
                arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4),
                arg_v32(s->qsa_scores_buf, 0, s->kv_cap_blocks)
            };
            st = pm_launch(b, s->kernels[K_QSA_SCORE], b_tiles, 128, 128, asc, 9);
            if (st != PM_OK) return st;
            pm_barrier(b);
        }
        PmArg atk[8] = {
            arg_i(1), arg_i(pos_base), arg_i(s->disable_qsa), arg_i(s->kv_cap_blocks), arg_i(QWEN4_SEL_STRIDE),
            arg_v32(s->qsa_scores_buf, 0, s->kv_cap_blocks), arg_v32(s->qsa_sel_idx, 0, QWEN4_SEL_STRIDE), arg_v32(s->qsa_sel_cnt, 0, 1)
        };
        st = pm_launch(b, s->kernels[K_QSA_TOPK], 1, 256, 256, atk, 8);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }
    int n_splits = ((pos_base + 1) <= 256) ? 1 : QWEN4_GQA_SPLITS;
    PmArg agqa[19] = {
        arg_i(1), arg_i(pos_base), arg_i(s->disable_qsa), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
        arg_i(qg_stride), arg_i(0), arg_i(s->kv_mode), arg_f(kq_scale),
        arg_v32(s->attn_q_rot, 0, 4096), arg_v32(s->qkv_gate_buf, 0, qg_stride),
        arg_v32(qs->k_cache_bf16, 0, kv_cap_u16 / 2), arg_v32(qs->v_cache_bf16, 0, kv_cap_u16 / 2),
        arg_v32(s->qsa_sel_idx, 0, QWEN4_SEL_STRIDE), arg_v32(s->qsa_sel_cnt, 0, 1), arg_v32(s->dummy_buf, 0, 4),
        arg_v32(s->qsa_split_ml, 0, 16 * n_splits * 2), arg_v32(s->qsa_split_acc, 0, 16 * n_splits * 256),
        arg_v32(s->attn_cur_buf, 0, 4096)
    };
    st = pm_launch(b, s->kernels[K_QSA_GQA], 2 * n_splits, 256, 256, agqa, 19);
    if (st != PM_OK) return st;
    pm_barrier(b);
    if (n_splits > 1) {
        if (out_fused_splits != NULL && s->kv_mode != 2 && n_head == 16) {
            *out_fused_splits = n_splits;
            return PM_OK;
        }
        PmArg ared[11] = {
            arg_i(1), arg_i(n_splits), arg_i(qg_stride), arg_i(s->kv_mode), arg_i(0),
            arg_v32(s->qsa_split_ml, 0, 16 * n_splits * 2), arg_v32(s->qsa_split_acc, 0, 16 * n_splits * 256),
            arg_v32(s->qkv_gate_buf, 0, qg_stride), arg_v32(s->attn_cur_buf, 0, 4096),
            arg_v32(s->dummy_buf, 0, 4), arg_v32(s->dummy_buf, 0, 4)
        };
        st = pm_launch(b, s->kernels[K_QSA_RED], 16, 256, 256, ared, 11);
        if (st != PM_OK) return st;
        pm_barrier(b);
    }
    return PM_OK;
}

static PmStatus encode_m5_layer_1_launch(Qwen4Session *s, PmBatch b, int il, int pos_base, int fold_a, int df_dst_eff) {
    const Q4LayerGpu *L = &s->layers[il];
    const Q4M5Arena *ga = &s->m5_grps[s->m5_grp_post[il]];
    const float scale = s->gguf.hp.has_expert_weights_scale ? s->gguf.hp.expert_weights_scale : 1.0f;
    const int spec_on = (fold_a > 0 && s->gdn_rank1_log[0] != NULL && s->n_gdn > 0) ? 1 : 0;
    int qsa_splits = 0;
    PmStatus st;
    if (L->is_recurrent) {
        if (L->attn_qkv_gate.type == QWEN4_INTERNAL_Q8S) {
            PmArg aqq[7] = {
                arg_i(il), arg_v32(s->m5_meta_buf, 0, QWEN4_MAX_LAYERS * 32),
                arg_v32(ga->q8s_qs, 0, ga->q8s_blks > 0 ? ga->q8s_blks * 8 : 8),
                arg_v16(ga->q8s_ds, 0, ga->q8s_blks > 0 ? ga->q8s_blks : 8),
                arg_v32(s->m5_act_buf, 0, 6144), arg_v16(s->m5_act_buf, 24576, 768),
                arg_v32(s->m5_scr_f32_buf, 0, 65536)
            };
            st = pm_launch(b, s->kernels[K_M5_GDN_QKV_BA_Q8_1], 1544, 128, 128, aqq, 7);
        } else {
            PmArg aq[12] = {
                arg_i(il), arg_v32(s->m5_meta_buf, 0, QWEN4_MAX_LAYERS * 32),
                arg_v32(ga->i4b_qs, 0, ga->i4b_blks > 0 ? ga->i4b_blks * 4 : 4),
                arg_v16(ga->i4b_ds, 0, ga->i4b_blks > 0 ? ga->i4b_blks : 8),
                arg_v16(ga->i4b_mn, 0, ga->i4b_mn_blks > 0 ? ga->i4b_mn_blks : 8),
                arg_v32(ga->q8s_qs, 0, ga->q8s_blks > 0 ? ga->q8s_blks * 8 : 8),
                arg_v16(ga->q8s_ds, 0, ga->q8s_blks > 0 ? ga->q8s_blks : 8),
                arg_v32(s->m5_act_buf, 0, 6144), arg_v32(s->m5_act_buf, 32768, 6144),
                arg_v16(s->m5_act_buf, 24576, 768), arg_v32(s->m5_act_buf, 28672, 768),
                arg_v32(s->m5_scr_f32_buf, 0, 65536)
            };
            st = pm_launch(b, s->kernels[K_M5_GDN_QKV_BA_1], 1544, 128, 128, aq, 12);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
    } else {
        st = q4_wait_qsa_fence(s, L->qsa_slot);
        if (st != PM_OK) return st;
        st = encode_m5_qsa_attn_1(s, b, L, pos_base, &qsa_splits);
        if (st != PM_OK) return st;
    }

    int cfg_pre = s->m5_decode_tgs | ((il & 63) << 10) | ((fold_a & 31) << 16) | ((qsa_splits & 31) << 21);
    int qg_cnt = L->attn_qk_merged.present ? 8704 : 8192;
    PmArg apre[27] = {
        arg_i(cfg_pre), arg_f(s->gguf.hp.rms_eps),
        arg_v32(s->m5_meta_buf, 0, QWEN4_MAX_LAYERS * 32),
        arg_v32(ga->i4b_qs, 0, ga->i4b_blks > 0 ? ga->i4b_blks * 4 : 4),
        arg_v16(ga->i4b_ds, 0, ga->i4b_blks > 0 ? ga->i4b_blks : 8),
        arg_v16(ga->i4b_mn, 0, ga->i4b_mn_blks > 0 ? ga->i4b_mn_blks : 8),
        arg_v32(ga->q8s_qs, 0, ga->q8s_blks > 0 ? ga->q8s_blks * 8 : 8),
        arg_v16(ga->q8s_ds, 0, ga->q8s_blks > 0 ? ga->q8s_blks : 8),
        arg_v32(s->f32_weights_buf, 0, s->f32_weights_bytes / 4),
        arg_v32(s->attn_cur_buf, 0, 4096),
        (qsa_splits > 1) ? arg_v32(s->qsa_split_ml, 0, 16 * qsa_splits * 2) : arg_v32(s->dummy_buf, 0, 4),
        (qsa_splits > 1) ? arg_v32(s->qsa_split_acc, 0, 16 * qsa_splits * 256) : arg_v32(s->dummy_buf, 0, 4),
        (qsa_splits > 1) ? arg_v32(s->qkv_gate_buf, 0, qg_cnt) : arg_v32(s->dummy_buf, 0, 4),
        s->n_gdn > 0 ? arg_v32(s->gdn_conv_buf, 0, (int64_t)s->n_gdn * 24576) : arg_v32(s->dummy_buf, 0, 4),
        s->n_gdn > 0 ? arg_v32(s->gdn_conv_alt, 0, (int64_t)s->n_gdn * 24576) : arg_v32(s->dummy_buf, 0, 4),
        (s->n_gdn > 0 && s->gdn_bf16)  ? arg_v32(s->gdn_ssm_buf, 0, (int64_t)s->n_gdn * 262144) : arg_v32(s->dummy_buf, 0, 4),
        (s->n_gdn > 0 && !s->gdn_bf16) ? arg_v32(s->gdn_ssm_buf, 0, (int64_t)s->n_gdn * 524288) : arg_v32(s->dummy_buf, 0, 4),
        spec_on ? arg_v32(s->gdn_rank1_log[s->gdn_rank1_parity], 0, (int64_t)s->n_gdn * 65792) : arg_v32(s->dummy_buf, 0, 4),
        arg_v32(s->res_hc_buf, 0, 8192), arg_v32(s->hc_inj_buf, 0, 4), arg_v32(s->cur_x_buf, 0, 2048),
        arg_v32(s->m5_act_buf, 0, 6144), arg_v32(s->m5_act_buf, 32768, 6144),
        arg_v16(s->m5_act_buf, 24576, 768), arg_v32(s->m5_act_buf, 28672, 768),
        arg_v32(s->m5_scr_f32_buf, 0, 65536), arg_v32(s->m5_scr_u32_buf, 0, 64)
    };
    st = pm_launch(b, s->kernels[K_M5_POST_PRE_MOE_1], s->m5_decode_tgs, 128, 128, apre, 27);
    if (st != PM_OK) return st;
    pm_barrier(b);

    int cfg_moe = s->m5_decode_tgs | ((il & 63) << 10) | ((df_dst_eff + 1) << 16);
    PmArg amoe[21] = {
        arg_i(cfg_moe), arg_f(s->gguf.hp.rms_eps), arg_f(scale),
        arg_v32(s->m5_meta_buf, 0, QWEN4_MAX_LAYERS * 32),
        arg_v32(ga->i4b_qs, 0, ga->i4b_blks > 0 ? ga->i4b_blks * 4 : 4),
        arg_v16(ga->i4b_ds, 0, ga->i4b_blks > 0 ? ga->i4b_blks : 8),
        arg_v16(ga->i4b_mn, 0, ga->i4b_mn_blks > 0 ? ga->i4b_mn_blks : 8),
        arg_v32(ga->q8s_qs, 0, ga->q8s_blks > 0 ? ga->q8s_blks * 8 : 8),
        arg_v16(ga->q8s_ds, 0, ga->q8s_blks > 0 ? ga->q8s_blks : 8),
        arg_v32(s->f32_weights_buf, 0, s->f32_weights_bytes / 4),
        arg_v32(s->res_hc_buf, 0, 8192), arg_v32(s->hc_inj_buf, 0, 4), arg_v32(s->cur_x_buf, 0, 2048),
        s->trunk_h_batch ? arg_v32(s->trunk_h_batch, 0, 8192) : arg_v32(s->dummy_buf, 0, 4),
        (df_dst_eff >= 0) ? arg_v16(s->dflash_feat_buf, 0, (int64_t)(df_dst_eff + 1) * 10240LL) : arg_v16(s->dummy_buf, 0, 8),
        arg_v32(s->m5_act_buf, 0, 6144), arg_v32(s->m5_act_buf, 32768, 6144),
        arg_v16(s->m5_act_buf, 24576, 768), arg_v32(s->m5_act_buf, 28672, 768),
        arg_v32(s->m5_scr_f32_buf, 0, 65536), arg_v32(s->m5_scr_u32_buf, 0, 64)
    };
    st = pm_launch(b, s->kernels[K_M5_POST_MOE_HC_1], s->m5_decode_tgs, 128, 128, amoe, 21);
    if (st == PM_OK) pm_barrier(b);
    return st;
}

/* ---- 40-Layer Trunk Chunk Execution (Single-ICB T=1 & Single-Pass T=1..8 Megagraph) ---- */
#ifdef __OBJC__
static int q4_icb_ensure_infra(Qwen4Session *s, int slot) {
    @autoreleasepool {
        if (!s->kernels[0]) return -1;
        id<MTLComputePipelineState> p0 = (__bridge id<MTLComputePipelineState>)((Q4KernView *)s->kernels[0])->pso;
        id<MTLDevice> dev = p0.device;
        if (!s->icb_queue) {
            id<MTLCommandQueue> q = [dev newCommandQueueWithMaxCommandBufferCount:16];
            if (!q) return -1;
            s->icb_queue = (__bridge_retained void *)q;
        }
        if (!s->icb_err_buf) {
            if (pm_alloc(16u, &s->icb_err_buf) != PM_OK) return -1;
        }
        if (!s->icb_arg_buf[slot]) {
            if (pm_alloc(Q4_ICB_ARG_CAP, &s->icb_arg_buf[slot]) != PM_OK) return -1;
        }
        if (!s->icb_slots[slot]) {
            MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
            icbd.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
            icbd.inheritPipelineState = NO;
            icbd.inheritBuffers = NO;
            icbd.maxKernelBufferBindCount = 2;
            id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:icbd
                                                                           maxCommandCount:Q4_ICB_MAX_CMDS
                                                                                   options:MTLResourceStorageModeShared];
            if (!icb) return -1;
            s->icb_slots[slot] = (__bridge_retained void *)icb;
        } else {
            id<MTLIndirectCommandBuffer> icb = (__bridge id<MTLIndirectCommandBuffer>)s->icb_slots[slot];
            [icb resetWithRange:NSMakeRange(0, Q4_ICB_MAX_CMDS)];
        }
        pm_commit_residency();
        return 0;
    }
}

static int q4_icb_execute_slot(Qwen4Session *s, int slot, int pos_base) {
    @autoreleasepool {
        const int cmd_cnt = s->icb_cmd_count[slot];
        const int nw = s->icb_n_waves[slot];
        if (cmd_cnt <= 0 || nw <= 0 || !s->icb_slots[slot] || !s->icb_queue || !s->icb_err_buf) return -1;
        uint8_t *arg_base = (uint8_t *)pm_contents(s->icb_arg_buf[slot]);
        const int np = s->icb_n_patches[slot];
        const int64_t pos64 = (int64_t)pos_base;
        const int64_t blk64 = (int64_t)(pos_base / 4);
        for (int i = 0; i < np; i++) {
            const int64_t val = (s->icb_patches[slot][i].kind == Q4_PATCH_BLK4) ? blk64 : pos64;
            memcpy(arg_base + s->icb_patches[slot][i].byte_off, &val, 8u);
        }
        uint32_t *ew = (uint32_t *)pm_contents(s->icb_err_buf);
        ew[0] = 0;
        ew[1] = 0;

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)s->icb_queue;
        id<MTLIndirectCommandBuffer> icb = (__bridge id<MTLIndirectCommandBuffer>)s->icb_slots[slot];
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return -1;

        __unsafe_unretained id<MTLResource> ro_list[Q4_ICB_MAX_RES];
        __unsafe_unretained id<MTLResource> rw_list[Q4_ICB_MAX_RES];
        const int n_ro = s->icb_n_ro[slot];
        const int n_rw = s->icb_n_rw[slot];
        for (int i = 0; i < n_ro; i++) ro_list[i] = (__bridge id<MTLResource>)s->icb_res_ro[slot][i];
        for (int i = 0; i < n_rw; i++) rw_list[i] = (__bridge id<MTLResource>)s->icb_res_rw[slot][i];
        if (n_ro > 0) [enc useResources:ro_list count:(NSUInteger)n_ro usage:MTLResourceUsageRead];
        if (n_rw > 0) [enc useResources:rw_list count:(NSUInteger)n_rw usage:MTLResourceUsageRead | MTLResourceUsageWrite];

        for (int w = 0; w < nw; w++) {
            if (w > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc executeCommandsInBuffer:icb
                               withRange:NSMakeRange((NSUInteger)s->icb_wave_off[slot][w],
                                                     (NSUInteger)s->icb_wave_len[slot][w])];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            sess_err(s, "ICB megagraph command buffer failed at pos=%d: %s",
                     pos_base, cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
            return -1;
        }
        if (ew[0]) {
            sess_err(s, "ICB megagraph Coax check failed (%u failures, line %u)", ew[0], ew[1]);
            return -1;
        }
        s->icb_exec_count++;
        return 0;
    }
}
#endif

/* logits_mode: 0 = none, 1 = last token -> s->logits_buf, 2 = all n_tok -> s->verify_logits! */
static int run_trunk_chunk(Qwen4Session *s,
                           const int32_t *tokens,
                           const uint8_t *opt_ov_mask,
                           const float   *opt_ov_dense, /* [n_tok * dim] if opt_ov_mask != NULL */
                           const Qwen4MropePos *opt_mrope,
                           int pos_base,
                           int mrope_base,
                           int n_tok,
                           int logits_mode,
                           int save_verify_ring,
                           int capture_h_batch) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int hc_dim = dim * hc;

    s->cur_x_bf16_ntok = 0;
    s->cur_x_q8_ntok = 0;
    s->gdn_q8_ntok = 0;
    s->attn_q8_ntok = 0;
    s->shexp_q8_ntok = 0;
    s->ple_q8_ntok = 0;
    s->hc_u_q8_ntok = 0;
    s->in_multi_slot_batch = 0;
    s->in_decode_or_verify = (n_tok <= 8 || save_verify_ring) ? 1 : 0;
    if (s->hc_inj_a_buf) s->hc_inj_buf = s->hc_inj_a_buf;
    if (n_tok > 8 && s->gdn_pend_fold_a > 0) {
        if (flush_gdn_lazy_fold(s) != 0) return -1;
    }
    int df_row0 = 0, df_keep = 0, df_dst_row = 0;
    const int skip_df_now = ((n_tok == 1 && !save_verify_ring && s->spec_bypass_drafter) || s->prefill_skip_drafter_chunk) ? 1 : 0;
    const int defer_df_1 = (n_tok == 1 && !save_verify_ring && !(getenv("QWEN4_USE_ICB") && atoi(getenv("QWEN4_USE_ICB")) != 0)) ? 1 : 0;
    if (s->dflash_ready && !skip_df_now) {
        if (save_verify_ring || defer_df_1) {
            if (s->dflash_pend_n > 0 &&
                (s->dflash_pend_pos + s->dflash_pend_n != pos_base || s->dflash_pend_n + n_tok > QWEN4_DFLASH_RING_CAP)) {
                if (flush_dflash_pending(s) != 0) return -1;
            }
            if (s->dflash_pend_n == 0) s->dflash_pend_pos = pos_base;
            df_row0 = 0;
            df_keep = n_tok;
            df_dst_row = s->dflash_pend_n;
        } else {
            if (s->dflash_pend_n > 0) {
                if (flush_dflash_pending(s) != 0) return -1;
            }
            df_row0 = (n_tok > QWEN4_DFLASH_RING_CAP) ? (n_tok - QWEN4_DFLASH_RING_CAP) : 0;
            df_keep = n_tok - df_row0;
            df_dst_row = 0;
        }
    }

    /* 1. Fill token IDs, M-RoPE 3D coords, and optional vision override buffers FIRST so GPU `embed + blk.0`
          can execute asynchronously in hardware while CPU runs `qwen4_ple_gather_f32`! */
    uint32_t *t_dst = (uint32_t *)pm_contents(s->toks_buf);
    uint32_t *m_dst = (uint32_t *)pm_contents(s->mrope_buf);
    for (int i = 0; i < n_tok; i++) {
        t_dst[i] = (uint32_t)((tokens && tokens[i] >= 0) ? tokens[i] : 0);
        if (opt_mrope) {
            m_dst[i * 3 + 0] = (uint32_t)opt_mrope[i].t;
            m_dst[i * 3 + 1] = (uint32_t)opt_mrope[i].h;
            m_dst[i * 3 + 2] = (uint32_t)opt_mrope[i].w;
        } else {
            uint32_t p = (uint32_t)(mrope_base + i);
            m_dst[i * 3 + 0] = p;
            m_dst[i * 3 + 1] = p;
            m_dst[i * 3 + 2] = p;
        }
    }
    int has_ov = (opt_ov_mask && opt_ov_dense) ? 1 : 0;
    if (has_ov) {
        memset(pm_contents(s->ov_mask_buf), 0, (size_t)n_tok + 4u);
        memcpy(pm_contents(s->ov_mask_buf), opt_ov_mask, (size_t)n_tok);
        memcpy(pm_contents(s->ov_embd_buf), opt_ov_dense, (size_t)n_tok * (size_t)dim * sizeof(float));
    }

    const int has_ple = (hp->n_ple == 1 && hp->ple_layer >= 0);
    const int async_ple = (n_tok >= 16 && has_ple && hp->ple_layer >= 1 && (int)hp->n_layer > 1 &&
                           pm_is_m4() && !getenv("PM_PASS_PROF"));
    const int fold_ok = (dim == 2048 && hc == 4);

    uint64_t t_b0 = 0;
    int sl_b0 = 0;
    int start_il = 0;
    int xn_ready = 0;

    if (async_ple) {
        PmBatch b0 = NULL;
        if (pm_begin_concurrent_slot(&b0, s->m4_slot++ & 1) != PM_OK) {
            (void)q4_drain_load_fence(s);
            sess_err(s, "pm_begin b0 failed: %s", pm_log());
            return -1;
        }
        PmArg a_emb0[12] = {
            arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(has_ov),
            arg_v32(s->toks_buf, 0, n_tok),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (n_tok + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * hc_dim)
        };
        PmStatus st0 = pm_launch(b0, s->kernels[K_EMBED_HC], n_tok, 256, 256, a_emb0, 12);
        if (st0 == PM_OK) pm_barrier(b0);

        const Q4LayerGpu *L0 = &s->layers[0];
        if (st0 == PM_OK) {
            st0 = encode_hc_mix(s, b0, n_tok, s->res_hc_buf, 0,
                                &L0->hc_attn_norm, &L0->hc_attn_down_inject, &L0->hc_attn_down, &L0->hc_attn_inject, &L0->hc_attn_up,
                                1, 0, 0, s->cur_x_buf, 0);
        }
        if (st0 == PM_OK) {
            if (L0->is_recurrent) st0 = encode_gdn_layer(s, b0, L0, n_tok, save_verify_ring);
            else st0 = encode_qsa_layer(s, b0, L0, pos_base, n_tok, s->mrope_buf, 0);
        }
        if (st0 == PM_OK) {
            st0 = encode_hc_mix(s, b0, n_tok, s->res_hc_buf, 0,
                                &L0->hc_ffn_norm, &L0->hc_ffn_down_inject, &L0->hc_ffn_down, &L0->hc_ffn_inject, &L0->hc_ffn_up,
                                1, 1, 0, s->cur_x_buf, 0);
        }
        const Q4F32Vec *l0_next_norm = (fold_ok && !s->layers[1].is_ple) ? &s->layers[1].hc_attn_norm : NULL;
        if (st0 == PM_OK) {
            st0 = encode_moe_layer(s, b0, L0, 0, n_tok, s->res_hc_buf, 0,
                                   l0_next_norm, 0, 0, NULL, 0);
        }
        if (st0 != PM_OK) {
            pm_abort(b0);
            if (q4_drain_load_fence(s) == 0) {
                sess_err(s, "trunk b0 encode failed: %s", pm_log());
            }
            return -1;
        }
        if (pm_submit_async(b0, &t_b0, &sl_b0) != PM_OK) {
            (void)q4_drain_load_fence(s);
            sess_err(s, "trunk b0 submit failed: %s", pm_log());
            return -1;
        }
        start_il = 1;
        xn_ready = (l0_next_norm != NULL) ? 1 : 0;
    }

    /* 2. Prepare host PLE n-gram rows & lazy mmap gather (overlapped with GPU `embed + blk.0` when `async_ple`!) */
    if (has_ple) {
        int32_t p0 = s->ple_prev[0], p1 = s->ple_prev[1];
        const int32_t img_tok = hp->ple_embd_token;
        for (int i = 0; i < n_tok; i++) {
            int32_t in_p0 = p0, in_p1 = p1;
            if (s->trunk_has_tree && i > 0 && i < QWEN4_MTP_RING_SLOTS) {
                int ps = s->trunk_parent_slots[i];
                if (ps >= 0 && ps < i) {
                    in_p0 = s->ple_prev_ring[ps][0];
                    in_p1 = s->ple_prev_ring[ps][1];
                }
            }
            s->ple_prev_scr[i * 2 + 0] = in_p0;
            s->ple_prev_scr[i * 2 + 1] = in_p1;
            int is_emb = (opt_ov_mask && opt_ov_mask[i] != 0) ? 1 : 0;
            int32_t eff = is_emb ? img_tok : tokens[i];
            p0 = in_p1;
            p1 = eff;
            if ((save_verify_ring || s->trunk_has_tree) && i < QWEN4_MTP_RING_SLOTS) {
                s->ple_prev_ring[i][0] = p0;
                s->ple_prev_ring[i][1] = p1;
            }
        }
        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, opt_ov_mask, (size_t)n_tok,
                                      s->ple_prev_scr, s->ple_rows_scr) != QWEN4_ADMIT_OK) {
            if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
            (void)q4_drain_load_fence(s);
            sess_err(s, "PLE n-gram hash failed");
            return -1;
        }
        char gerr[256] = {0};
        if (qwen4_ple_gather_f32(&s->gguf, s->ple_rows_scr, (size_t)n_tok * (size_t)hp->ple_n_heads,
                                 1, (float *)pm_contents(s->ple_emb_buf), gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
            if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
            (void)q4_drain_load_fence(s);
            sess_err(s, "PLE mmap gather failed: %s", gerr);
            return -1;
        }
        s->ple_prev[0] = p0;
        s->ple_prev[1] = p1;
    }

    /* 3. Metal 4 Single-Pass Concurrent Queue (default, 0 per-layer CPU encoders) OR Single-ICB Megagraph (QWEN4_USE_ICB=1) */
#ifdef __OBJC__
    const char *use_icb_env = getenv("QWEN4_USE_ICB");
    const char *no_icb_env = getenv("QWEN4_NO_ICB");
    const int can_icb = (!async_ple && !s->load_fence_armed && n_tok == 1 && !has_ov && logits_mode == 1 && !save_verify_ring &&
                         s->layer_start == 0 && s->layer_end == (int)hp->n_layer &&
                         !s->is_slot_clone && s->gdn_pend_fold_a == 0 && s->qsa_repool_nb == 0 &&
                         !s->trunk_has_tree && !s->qsa_has_tree_mask && s->n_lora_binds == 0 && !s->cartridge_active && !s->moe_harvest_cb &&
                         s->verify_pen_cnt == 0 && (use_icb_env && atoi(use_icb_env) != 0) &&
                         (!no_icb_env || atoi(no_icb_env) == 0) && !getenv("PM_PASS_PROF"));
    if (can_icb) {
        const int conv_parity = (s->n_gdn > 0 && s->gdn_conv_buf != s->gdn_conv_orig) ? 1 : 0;
        const int b_start_i = pos_base / 4;
        const int b_end_i   = (pos_base + 1) / 4;
        const int is_pool_i = (b_end_i > b_start_i) ? 1 : 0;
        const int cur_bt    = (s->disable_qsa || b_end_i <= 512) ? 0 : ((b_end_i + 31) / 32);
        const int slot      = (conv_parity << 1) | is_pool_i;
        const int want_hb   = capture_h_batch ? 1 : 0;
        const int want_df   = (s->dflash_ready && df_keep > 0) ? 1 : 0;

        if (s->icb_slots[slot] != NULL && s->icb_cmd_count[slot] > 0 &&
            s->icb_cached_btiles[slot] == cur_bt && s->icb_cached_kv_cap[slot] == s->kv_cap_ctx &&
            s->icb_cached_hbatch[slot] == want_hb && s->icb_cached_df[slot] == want_df) {
            if (s->dflash_ready && df_keep > 0) {
                int32_t *ctrl = (int32_t *)pm_contents(s->dflash_ctrl_buf);
                ctrl[5] = pos_base + df_row0;
                ctrl[6] = df_keep;
                s->dflash_pos = pos_base + df_row0 + df_keep;
            }
            if (q4_icb_execute_slot(s, slot, pos_base) != 0) return -1;
            goto trunk_epilogue;
        }
        if (q4_icb_ensure_infra(s, slot) == 0) {
            Q4IcbRec rec;
            memset(&rec, 0, sizeof(rec));
            rec.sess = s;
            rec.slot = slot;
            rec.next_patch_arg = -1;
            rec.arg_cap = Q4_ICB_ARG_CAP;
            rec.arg_ptr = (uint8_t *)pm_contents(s->icb_arg_buf[slot]);
            s->icb_n_patches[slot] = 0;
            s->icb_cmd_count[slot] = 0;
            s->icb_n_waves[slot]   = 0;
            s->icb_n_ro[slot]      = 0;
            s->icb_n_rw[slot]      = 0;
            (void)q4_icb_track_buf(s, slot, s->icb_arg_buf[slot], ((Q4BufView *)s->icb_arg_buf[slot])->buf);
            (void)q4_icb_track_buf(s, slot, s->icb_err_buf, ((Q4BufView *)s->icb_err_buf)->buf);

            tls_icb_rec = &rec;
            PmBatch b_rec = (PmBatch)&rec;
            PmStatus rst = PM_OK;
            if (s->hc_inj_a_buf) s->hc_inj_buf = s->hc_inj_a_buf;
            PmArg a_emb_r[12] = {
                arg_i(1), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
                arg_v32(s->toks_buf, 0, 1),
                arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
                arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
                arg_v16(s->ov_mask_buf, 0, 2),
                arg_v32(s->ov_embd_buf, 0, dim),
                arg_v32(s->tok_embd_buf, 0, dim),
                arg_v32(s->res_hc_buf, 0, hc_dim)
            };
            rst = pm_launch(b_rec, s->kernels[K_EMBED_HC], 1, 256, 256, a_emb_r, 12);
            if (rst == PM_OK && !s->m5_mode && has_ple && (dim & 255) == 0) {
                rst = encode_quantize_q8_1(s, b_rec, s->ple_emb_buf, 0, dim, s->ple_q8_qs, s->ple_q8_dm);
                if (rst == PM_OK) s->ple_q8_ntok = 1;
            }
            if (rst == PM_OK) pm_barrier(b_rec);

            int r_xn_ready = 0, r_head_xn = 0, r_copied_hb = 0;
            for (int il = 0; il < (int)hp->n_layer && rst == PM_OK && !rec.aborted; il++) {
                const Q4LayerGpu *L = &s->layers[il];
                const int is_last_il = (il + 1 == (int)hp->n_layer);
                if (L->is_ple) {
                    rst = encode_ple_subblock(s, b_rec, L, 1, 0, s->res_hc_buf);
                    if (rst != PM_OK) break;
                    r_xn_ready = 0;
                }
                rst = encode_hc_mix(s, b_rec, 1, s->res_hc_buf, 0,
                                    &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                                    1, 0, r_xn_ready, s->cur_x_buf, 0);
                if (rst != PM_OK) break;
                if (s->dflash_ready && df_keep > 0 && s->dflash_tap_slot[il] >= 0) {
                    PmArg atap[5] = {
                        arg_i(df_keep), arg_i(df_row0), arg_i(s->dflash_tap_slot[il]),
                        arg_v32(s->cur_x_buf, 0, dim),
                        arg_v16(s->dflash_feat_buf, (int64_t)df_dst_row * 10240LL * 2LL, (int64_t)df_keep * 10240LL)
                    };
                    rst = pm_launch(b_rec, s->kernels[K_DF_CAPTURE_TAP], df_keep, 256, 256, atap, 5);
                    if (rst != PM_OK) break;
                }
                if (L->is_recurrent) rst = encode_gdn_layer(s, b_rec, L, 1, 0);
                else                 rst = encode_qsa_layer(s, b_rec, L, pos_base, 1, s->mrope_buf, 0);
                if (rst != PM_OK) break;
                rst = encode_hc_mix(s, b_rec, 1, s->res_hc_buf, 0,
                                    &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                                    1, 1, 0, s->cur_x_buf, 0);
                if (rst != PM_OK) break;
                const Q4F32Vec *next_norm = NULL;
                int copy_mode = 0;
                if (fold_ok) {
                    if (!is_last_il) {
                        if (!s->layers[il + 1].is_ple) next_norm = &s->layers[il + 1].hc_attn_norm;
                    } else {
                        next_norm = &s->w_output_hc_norm;
                        if (capture_h_batch) copy_mode = 1;
                    }
                }
                rst = encode_moe_layer(s, b_rec, L, il, 1, s->res_hc_buf, 0,
                                       next_norm, is_last_il ? 1 : 0, copy_mode, s->trunk_h_batch, 0);
                if (rst != PM_OK) break;
                if (!is_last_il) r_xn_ready = (next_norm != NULL) ? 1 : 0;
                else { r_head_xn = (next_norm != NULL) ? 1 : 0; r_copied_hb = (copy_mode != 0) ? 1 : 0; }
            }
            if (rst == PM_OK && !rec.aborted && capture_h_batch && !r_copied_hb) {
                rst = encode_copy_f32(s, b_rec, s->res_hc_buf, 0, s->trunk_h_batch, 0, hc_dim);
            }
            if (rst == PM_OK && !rec.aborted && s->dflash_ready && df_keep > 0) {
                rst = encode_dflash_context_kv(s, b_rec, 0, pos_base + df_row0, df_keep);
            }
            if (rst == PM_OK && !rec.aborted) {
                rst = encode_hc_mix(s, b_rec, 1, s->res_hc_buf, 0,
                                    &s->w_output_hc_norm, NULL, &s->w_output_hc_down, NULL, &s->w_output_hc_up,
                                    0, 0, r_head_xn, s->cur_x_buf, 0);
                if (rst == PM_OK) rst = encode_linear(s, b_rec, &s->w_output, s->cur_x_buf, 0, s->logits_buf, 0, 1, 0);
                if (rst == PM_OK) {
                    pm_barrier(b_rec);
                    rst = encode_topk64_rows(s, b_rec, s->logits_buf, 0, 1, (int)hp->n_vocab, 0, 1.0f, QWEN4_TOPK_K);
                }
            }
            tls_icb_rec = NULL;

            if (!rec.aborted && rst == PM_OK && rec.cmd_count > rec.wave_start) {
                int w = s->icb_n_waves[slot];
                if (w >= Q4_ICB_MAX_WAVES) {
                    rec.aborted = 1;
                } else {
                    s->icb_wave_off[slot][w] = (uint16_t)rec.wave_start;
                    s->icb_wave_len[slot][w] = (uint16_t)(rec.cmd_count - rec.wave_start);
                    s->icb_n_waves[slot] = w + 1;
                }
            }
            if (!rec.aborted && rst == PM_OK && rec.cmd_count > 0 && s->icb_n_waves[slot] > 0) {
                s->icb_cmd_count[slot]     = rec.cmd_count;
                s->icb_cached_btiles[slot] = cur_bt;
                s->icb_cached_kv_cap[slot] = s->kv_cap_ctx;
                s->icb_cached_hbatch[slot] = want_hb;
                s->icb_cached_df[slot]     = want_df;
                if (q4_icb_execute_slot(s, slot, pos_base) != 0) return -1;
                goto trunk_epilogue;
            }
            /* Graceful fallback if recording aborted (e.g. unsupported pipeline) */
            s->cur_x_bf16_ntok = 0;
            s->cur_x_q8_ntok = 0;
            s->gdn_q8_ntok = 0;
            s->attn_q8_ntok = 0;
            s->shexp_q8_ntok = 0;
            s->ple_q8_ntok = 0;
            s->hc_u_q8_ntok = 0;
        }
    }
#endif

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
        (void)q4_drain_load_fence(s);
        sess_err(s, "pm_begin failed: %s", pm_log());
        return -1;
    }
    PmStatus st = PM_OK;

    if (!async_ple) {
        PmArg a_emb[12] = {
            arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(has_ov),
            arg_v32(s->toks_buf, 0, n_tok),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (n_tok + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * hc_dim)
        };
        st = pm_launch(b, s->kernels[K_EMBED_HC], n_tok, 256, 256, a_emb, 12);
        if (st == PM_OK && !s->m5_mode && has_ple && n_tok <= 8 && (dim & 255) == 0) {
            st = encode_quantize_q8_1(s, b, s->ple_emb_buf, 0, (int64_t)n_tok * dim, s->ple_q8_qs, s->ple_q8_dm);
            if (st == PM_OK) s->ple_q8_ntok = n_tok;
        }
        if (st == PM_OK) pm_barrier(b);
    }

    int head_xn_ready = 0;
    int copied_h_batch = 0;
    int m5_output_hc_done = 0;
    const int can_m5_fast_1 = (s->m5_mode && s->m5_chain_ready && !async_ple && !s->load_fence_armed && n_tok == 1 && !save_verify_ring &&
                               start_il == 0 && s->layer_start == 0 && s->layer_end == (int)hp->n_layer &&
                               !s->trunk_has_tree && !s->qsa_has_tree_mask && s->n_lora_binds == 0 && !s->moe_harvest_cb);
    if (st == PM_OK && can_m5_fast_1) {
        const int n_layer = (int)hp->n_layer;
        const int df_dst_eff = (s->dflash_ready && df_keep > 0) ? df_dst_row : -1;
        const int fold_a = (s->gdn_rank1_log[0] != NULL) ? s->gdn_pend_fold_a : 0;
        for (int il = 0; il < n_layer && st == PM_OK; il++) {
            if (s->layers[il].is_ple) {
                st = encode_ple_subblock(s, b, &s->layers[il], 1, 0, s->res_hc_buf);
                if (st != PM_OK) break;
            }
            if (il == 0 || s->layers[il].is_ple) {
                st = encode_m5_hc_first_1_launch(s, b, il, df_dst_eff);
                if (st != PM_OK) break;
            }
            st = encode_m5_layer_1_launch(s, b, il, pos_base, fold_a, df_dst_eff);
        }
        if (st == PM_OK) {
            copied_h_batch = (s->trunk_h_batch != NULL) ? 1 : 0;
            m5_output_hc_done = 1;
        }
        goto m5_after_trunk_loop;
    }
    for (int il = start_il; il < (int)hp->n_layer && st == PM_OK; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        const int is_last_il = (il + 1 == (int)hp->n_layer);

        if (L->is_ple) {
            st = encode_ple_subblock(s, b, L, n_tok, save_verify_ring, s->res_hc_buf);
            if (st != PM_OK) break;
            xn_ready = 0;
        }

        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                           1, 0, xn_ready, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        if (s->dflash_ready && df_keep > 0 && s->dflash_tap_slot[il] >= 0) {
            PmArg atap[5] = {
                arg_i(df_keep), arg_i(df_row0), arg_i(s->dflash_tap_slot[il]),
                arg_v32(s->cur_x_buf, 0, (int64_t)n_tok * dim),
                arg_v16(s->dflash_feat_buf, (int64_t)df_dst_row * 10240LL * 2LL, (int64_t)df_keep * 10240LL)
            };
            st = pm_launch(b, s->kernels[K_DF_CAPTURE_TAP], df_keep, 256, 256, atap, 5);
            if (st != PM_OK) break;
        }

        if (L->is_recurrent) {
            st = encode_gdn_layer(s, b, L, n_tok, save_verify_ring);
        } else {
            if (s->load_fence_armed && !q4_is_qsa_fence_ready(s, L->qsa_slot)) {
                /* Submit already-encoded recurrent/earlier layers to the GPU so they execute
                   in parallel while the CPU waits on this QSA layer's load-back fence! */
                uint64_t t_split = 0;
                int sl_split = 0;
                PmStatus sub_split = (t_b0 > 0)
                                         ? pm_submit_async_after(b, t_b0, &t_split, &sl_split)
                                         : pm_submit_async(b, &t_split, &sl_split);
                b = NULL;
                PmStatus w_fence = q4_wait_qsa_fence(s, L->qsa_slot);
                double gs_part = 0.0;
                PmStatus w_b0 = (t_b0 > 0) ? pm_wait_ticket(t_b0, sl_b0, &gs_part) : PM_OK;
                t_b0 = 0;
                PmStatus w_sp = (sub_split == PM_OK && t_split > 0) ? pm_wait_ticket(t_split, sl_split, &gs_part) : sub_split;
                if (sub_split != PM_OK || w_b0 != PM_OK || w_sp != PM_OK || w_fence != PM_OK) {
                    st = PM_DEVICE;
                    break;
                }
                s->cur_x_bf16_ntok = 0;
                s->cur_x_q8_ntok = 0;
                s->gdn_q8_ntok = 0;
                s->attn_q8_ntok = 0;
                s->shexp_q8_ntok = 0;
                s->hc_u_q8_ntok = 0;
                st = pm_begin_concurrent_slot(&b, s->m4_slot++ & 1);
                if (st != PM_OK) break;
            }
            st = encode_qsa_layer(s, b, L, pos_base, n_tok, s->mrope_buf, 0);
        }
        if (st != PM_OK) break;

        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                           1, 1, 0, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        if (s->moe_harvest_cb && n_tok > 0) {
            double gs_hv = 0.0;
            st = pm_wait(b, &gs_hv);
            if (st != PM_OK) break;
            b = NULL;
            const float *hx = (const float *)pm_contents(s->cur_x_buf);
            const float *hi = s->hc_inj_buf ? (const float *)pm_contents(s->hc_inj_buf) : NULL;
            s->moe_harvest_cb(s->moe_harvest_ctx, il, n_tok, hx, hi);
            s->cur_x_q8_ntok = 0;
            s->gdn_q8_ntok = 0;
            s->attn_q8_ntok = 0;
            s->shexp_q8_ntok = 0;
            s->hc_u_q8_ntok = 0;
            st = pm_begin_concurrent_slot(&b, s->m4_slot++ & 1);
            if (st != PM_OK) break;
        }

        const Q4F32Vec *next_norm = NULL;
        int norm_last = 0;
        int copy_mode = 0;
        if (fold_ok) {
            if (!is_last_il) {
                if (!s->layers[il + 1].is_ple) next_norm = &s->layers[il + 1].hc_attn_norm;
            } else {
                if (logits_mode != 0) {
                    next_norm = &s->w_output_hc_norm;
                    norm_last = (logits_mode == 1) ? 1 : 0;
                }
                if (capture_h_batch) copy_mode = 1;
            }
        }

        st = encode_moe_layer(s, b, L, il, n_tok, s->res_hc_buf, 0,
                              next_norm, norm_last, copy_mode, s->trunk_h_batch, 0);
        if (st != PM_OK) break;

        if (!is_last_il) {
            xn_ready = (next_norm != NULL) ? 1 : 0;
        } else {
            head_xn_ready = (next_norm != NULL) ? 1 : 0;
            copied_h_batch = (copy_mode != 0) ? 1 : 0;
        }
    }
m5_after_trunk_loop:

    if (st == PM_OK && capture_h_batch && !copied_h_batch) {
        st = encode_copy_f32(s, b, s->res_hc_buf, 0, s->trunk_h_batch, 0, (int64_t)n_tok * hc_dim);
    }
    if (st == PM_OK && s->dflash_ready && !save_verify_ring && !defer_df_1 && df_keep > 0) {
        st = encode_dflash_context_kv(s, b, 0, pos_base + df_row0, df_keep);
    }

    const int v_pen_cnt = s->verify_pen_cnt;
    const float v_inv_t = (s->verify_inv_temp > 0.0f) ? s->verify_inv_temp : 1.0f;
    const int v_k_req = (s->verify_k_req > 0) ? s->verify_k_req : QWEN4_TOPK_K;
    s->verify_pen_cnt = 0;
    s->verify_inv_temp = 0.0f;
    s->verify_k_req = 0;

    if (st == PM_OK && logits_mode != 0) {
        int lg_tok = (logits_mode == 1) ? 1 : n_tok;
        int64_t h_off = (logits_mode == 1) ? ((int64_t)(n_tok - 1) * hc_dim * 4) : 0;
        PmBuffer dst_lg = (logits_mode == 1) ? s->logits_buf : s->verify_logits;
        if (m5_output_hc_done && lg_tok == 1) {
            st = encode_m5_mm_act_1(s, b, &s->w_output, dst_lg, 0);
        } else {
            st = encode_hc_mix(s, b, lg_tok, s->res_hc_buf, h_off,
                               &s->w_output_hc_norm, NULL, &s->w_output_hc_down, NULL, &s->w_output_hc_up,
                               0, 0, head_xn_ready, s->cur_x_buf, 0);
            if (st == PM_OK) {
                st = encode_linear(s, b, &s->w_output, s->cur_x_buf, 0, dst_lg, 0, lg_tok, 0);
            }
        }
        if (st == PM_OK && logits_mode == 1) {
            pm_barrier(b);
            st = encode_topk64_rows(s, b, s->logits_buf, 0, 1, (int)hp->n_vocab, 0, 1.0f, QWEN4_TOPK_K);
        } else if (st == PM_OK && (logits_mode == 2 || logits_mode == 4)) {
            if (v_pen_cnt > 0) {
                pm_barrier(b);
                st = encode_apply_penalties(s, b, s->verify_logits, 0, (int)hp->n_vocab, v_pen_cnt);
            }
            if (st == PM_OK) {
                pm_barrier(b);
                if (logits_mode == 2) {
                    st = encode_argmax_rows(s, b, s->verify_logits, 0, lg_tok);
                    if (st == PM_OK) {
                        st = encode_topk64_rows(s, b, s->verify_logits, 0, lg_tok, (int)hp->n_vocab, 0, 1.0f, QWEN4_TOPK_K);
                    }
                } else {
                    st = encode_topk64_rows(s, b, s->verify_logits, 0, lg_tok, (int)hp->n_vocab, 0, v_inv_t, v_k_req);
                }
            }
        }
    }

    double gs = 0.0;
    if (async_ple && t_b0 > 0) {
        uint64_t t_b1 = 0;
        int sl_b1 = 0;
        PmStatus sub_st = (st == PM_OK) ? pm_submit_async_after(b, t_b0, &t_b1, &sl_b1) : st;
        if (st != PM_OK) pm_abort(b);
        double gs0 = 0.0;
        PmStatus w0 = pm_wait_ticket(t_b0, sl_b0, &gs0);
        PmStatus w1 = (sub_st == PM_OK) ? pm_wait_ticket(t_b1, sl_b1, &gs) : sub_st;
        if (st != PM_OK || sub_st != PM_OK || w0 != PM_OK || w1 != PM_OK) {
            if (q4_drain_load_fence(s) == 0) {
                sess_err(s, "trunk async forward failed at pos=%d n_tok=%d: %s", pos_base, n_tok, pm_log());
            }
            return -1;
        }
    } else {
        if (st != PM_OK || !b || pm_wait(b, &gs) != PM_OK) {
            if (b && st != PM_OK) pm_abort(b);
            if (q4_drain_load_fence(s) == 0) {
                sess_err(s, "trunk forward failed at pos=%d n_tok=%d: %s", pos_base, n_tok, pm_log());
            }
            return -1;
        }
    }
    if (q4_drain_load_fence(s) != 0) {
        sess_err(s, "pipelined KV load-back failed at pos=%d", pos_base);
        return -1;
    }
    if (s->dflash_ready && defer_df_1 && df_keep > 0) {
        s->dflash_pend_n += df_keep;
    }
#ifdef __OBJC__
trunk_epilogue:
#endif
    if ((n_tok <= 8 || !save_verify_ring) && s->n_gdn > 0) {
        PmBuffer tmp_c = s->gdn_conv_buf;
        s->gdn_conv_buf = s->gdn_conv_alt;
        s->gdn_conv_alt = tmp_c;
        s->gdn_pend_fold_a = 0;
        if (save_verify_ring && s->gdn_rank1_log[0] != NULL) {
            s->gdn_rank1_parity ^= 1;
        }
    }
    s->qsa_repool_nb = 0;
    if (logits_mode == 1) {
        s->topk_valid_at = pos_base + n_tok;
        s->topk_inv_temp = 1.0f;
    } else if (logits_mode == 2) {
        s->topk_valid_at = -1;
        s->topk_inv_temp = 1.0f;
    } else if (logits_mode == 4) {
        s->topk_valid_at = -1;
        s->topk_inv_temp = v_inv_t;
    } else if (logits_mode != 0) {
        s->topk_valid_at = -1;
    }

    /* Record last raw indexer query on each trunk QSA slot for debug/parity inspection */
    for (int qi = 0; qi < s->n_qsa_trunk; qi++) {
        s->qsa[qi].has_last_q = 1;
    }
    if (s->n_qsa_trunk > 0 && s->idx_q_raw) {
        int last_qsa_il = -1;
        for (int il = (int)hp->n_layer - 1; il >= 0; il--) {
            if (s->layers[il].qsa_slot == s->n_qsa_trunk - 1) { last_qsa_il = il; break; }
        }
        int ikq_m = (last_qsa_il >= 0 &&
                     !has_active_metal_2d_lora(s, &s->layers[last_qsa_il].indexer_k_proj) &&
                     !has_active_metal_2d_lora(s, &s->layers[last_qsa_il].indexer_q_proj) &&
                     s->layers[last_qsa_il].indexer_kq_merged.present) ? 1 : 0;
        size_t q_off = ikq_m ? ((size_t)(n_tok - 1) * 640u + 128u) : ((size_t)(n_tok - 1) * 512u);
        memcpy(s->qsa[s->n_qsa_trunk - 1].last_q_raw,
               (const float *)pm_contents(s->idx_q_raw) + q_off,
               512u * sizeof(float));
    }

    return 0;
}

static void q4_ng_rebuild(Qwen4Session *s) {
    if (!s || !s->ng_keys || !s->ng_refs) return;
    memset(s->ng_keys, 0, 3u * QWEN4_NG_CAP * sizeof(uint64_t));
    memset(s->ng_refs, 0, 3u * QWEN4_NG_CAP * sizeof(uint32_t));
    s->ng_indexed_len = 0;
    s->ng_ws_indexed_len = 0;
    s->ng_ws_ptr = s->ws_drafter;

    const int32_t *ws_p = (s->ws_drafter && s->ws_drafter->ws_tokens && s->ws_drafter->ws_len > 0)
                              ? s->ws_drafter->ws_tokens : NULL;
    const int ws_n = ws_p ? s->ws_drafter->ws_len : 0;
    coax_rv_s32 vws  = { ws_p, ws_n };
    coax_rv_s32 vctx = { s->live_tokens, s->live_len };
    coax_v_u64  vk   = { s->ng_keys, 3LL * QWEN4_NG_CAP };
    coax_v_u32  vr   = { s->ng_refs, 3LL * QWEN4_NG_CAP };
    if (ws_p && ws_n >= 4) {
        (void)q4_ngram_index_span(vws, vctx, 0, ws_n, true, vk, vr, QWEN4_NG_CAP);
        s->ng_ws_indexed_len = ws_n;
    }
    if (s->live_tokens && s->live_len >= 4) {
        (void)q4_ngram_index_span(vctx, vws, 0, s->live_len, false, vk, vr, QWEN4_NG_CAP);
        s->ng_indexed_len = s->live_len;
    }
}

static int q4_ng_propose_session(Qwen4Session *s, int P, int32_t current_token,
                                 int max_k, int require_unique,
                                 int32_t *out_draft, int *out_matched_n) {
    if (out_matched_n) *out_matched_n = 0;
    if (!s || !s->ng_keys || !s->ng_refs || !s->live_tokens || !out_draft ||
        s->live_len < P || s->live_cap <= P || P < 2 || max_k <= 0) {
        return 0;
    }
    const int ws_cur = (s->ws_drafter && s->ws_drafter->ws_tokens) ? s->ws_drafter->ws_len : 0;
    if (s->ng_ws_ptr != s->ws_drafter || ws_cur != s->ng_ws_indexed_len || s->ng_indexed_len > P) {
        int saved_len = s->live_len;
        s->live_len = P;
        q4_ng_rebuild(s);
        s->live_len = saved_len;
    }
    s->live_tokens[P] = current_token;
    const int32_t *ws_p = (s->ws_drafter && s->ws_drafter->ws_tokens && ws_cur > 0)
                              ? s->ws_drafter->ws_tokens : NULL;
    coax_rv_s32 vctx = { s->live_tokens, (int64_t)P + 1 };
    coax_rv_s32 vws  = { ws_p, ws_cur };
    coax_rv_u64 vrk  = { s->ng_keys, 3LL * QWEN4_NG_CAP };
    coax_rv_u32 vrr  = { s->ng_refs, 3LL * QWEN4_NG_CAP };
    int k_cap = (max_k > 7) ? 7 : max_k;
    coax_v_s32 vd = { out_draft, k_cap };
    coax_t_Q4NgramProposal pr = q4_ngram_propose(vctx, vws, vrk, vrr, QWEN4_NG_CAP,
                                                 k_cap, require_unique != 0, vd);
    if (pr.status != COAX_Q4NgramStatus_ok || pr.count <= 0) return 0;
    const int V = (int)s->gguf.hp.n_vocab;
    int k = 0;
    for (int i = 0; i < (int)pr.count && i < k_cap; i++) {
        if (out_draft[i] < 0 || out_draft[i] >= V) break;
        k++;
    }
    if (k > 0 && out_matched_n) *out_matched_n = (int)pr.matched_n;
    return k;
}

static int record_live_tokens(Qwen4Session *s, int pos0, const int32_t *tokens, int n_tokens) {
    int end = pos0 + n_tokens;
    int need = end + 16;
    if (need > s->live_cap) {
        int ncap = s->live_cap > 0 ? s->live_cap * 2 : 4096;
        while (ncap < need) ncap *= 2;
        int32_t *p = (int32_t *)realloc(s->live_tokens, (size_t)ncap * sizeof(int32_t));
        if (!p) return -1;
        s->live_tokens = p;
        s->live_cap = ncap;
    }
    if (tokens) {
        memcpy(s->live_tokens + pos0, tokens, (size_t)n_tokens * sizeof(int32_t));
    } else {
        memset(s->live_tokens + pos0, 0, (size_t)n_tokens * sizeof(int32_t));
    }
    s->live_len = end;
    if (pos0 == 0) dflash_reset_supplement(s);
    if (tokens && n_tokens > 0) dflash_note_tokens(s, tokens, n_tokens);
    if (s->ng_keys && s->ng_refs) {
        const int ws_cur = (s->ws_drafter && s->ws_drafter->ws_tokens) ? s->ws_drafter->ws_len : 0;
        if (pos0 == 0 || pos0 < s->ng_indexed_len || s->ng_ws_ptr != s->ws_drafter || ws_cur != s->ng_ws_indexed_len) {
            q4_ng_rebuild(s);
        } else if (end > s->ng_indexed_len && end >= 4) {
            const int32_t *ws_p = (s->ws_drafter && s->ws_drafter->ws_tokens && ws_cur > 0)
                                      ? s->ws_drafter->ws_tokens : NULL;
            coax_rv_s32 vctx = { s->live_tokens, end };
            coax_rv_s32 vws  = { ws_p, ws_cur };
            coax_v_u64  vk   = { s->ng_keys, 3LL * QWEN4_NG_CAP };
            coax_v_u32  vr   = { s->ng_refs, 3LL * QWEN4_NG_CAP };
            (void)q4_ngram_index_span(vctx, vws, s->ng_indexed_len, end - s->ng_indexed_len,
                                      false, vk, vr, QWEN4_NG_CAP);
            s->ng_indexed_len = end;
        }
    }
    return 0;
}

/* ---- Session-Open Turbo Weight Pre-Packer (Merged BF16 Router + Q8S HC + 40.9K Q8S dvocab) ---- */

static int is_dvocab_priority_token(const uint8_t *raw, size_t len) {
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

static void push_hc_weight_if_bf16(Q4GpuWeight *w, Q4GpuWeight **list, int *n_list, int cap) {
    if (!w || !w->present || *n_list >= cap) return;
    if (w->type == QWEN4_GGML_BF16 && (w->cols & 31) == 0 && (w->byte_off & 3) == 0 && (w->nbytes & 3) == 0) {
        list[(*n_list)++] = w;
    }
}

static void push_q6k_weight_if_aligned(Q4GpuWeight *w, Q4GpuWeight **list, int *n_list, int cap) {
    if (!w || !w->present || !w->buf || *n_list >= cap) return;
    if (w->type == QWEN4_GGML_Q6_K && (w->cols & 255) == 0 && (w->rows & 3) == 0 && (w->byte_off & 1) == 0) {
        list[(*n_list)++] = w;
    }
}

static void push_q4k_weight_if_aligned(Q4GpuWeight *w, Q4GpuWeight **list, int *n_list, int cap) {
    if (!w || !w->present || !w->buf || *n_list >= cap) return;
    if (w->type == QWEN4_GGML_Q4_K && (w->cols & 255) == 0 && (w->rows & 3) == 0 && (w->byte_off & 1) == 0) {
        list[(*n_list)++] = w;
    }
}

static void push_q8_0_weight_if_aligned(Q4GpuWeight *w, Q4GpuWeight **list, int *n_list, int cap) {
    if (!w || !w->present || !w->buf || *n_list >= cap) return;
    if (w->type == QWEN4_GGML_Q8_0 && (w->cols & 255) == 0 && (w->rows & 3) == 0 && (w->byte_off & 1) == 0) {
        list[(*n_list)++] = w;
    }
}

static int parse_layer_window_tag(const char *s, int *out_lo, int *out_hi) {
    if (!s || !s[0]) return 0;
    for (const char *p = s; *p; p++) {
        if ((p[0] == 'L' || p[0] == 'l') && p[1] >= '0' && p[1] <= '9') {
            char *e1 = NULL;
            long lo = strtol(p + 1, &e1, 10);
            if (e1 && (e1[0] == '_' || e1[0] == '-') && e1[1] >= '0' && e1[1] <= '9') {
                char *e2 = NULL;
                long hi = strtol(e1 + 1, &e2, 10);
                if (e2 && hi >= lo && lo >= 0 && hi < QWEN4_MAX_LAYERS) {
                    *out_lo = (int)lo;
                    *out_hi = (int)hi;
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int q4_trunk_q8_keep_lossless(const Qwen4Session *s, int il, int n_q8_trunk_layers) {
    const char *mode_env = getenv("QWEN4_Q8_TRUNK_Q4");
    int mode = (mode_env && mode_env[0]) ? atoi(mode_env) : 1; /* 0=keep all Q8S4, 1=selective protect edited, 2=all Q4S4 */
    if (mode == 0) return 1;
    if (mode >= 2) return 0;
    const char *prot_env = getenv("QWEN4_PROTECT_Q8_LAYERS");
    if (prot_env && prot_env[0]) {
        if (strcmp(prot_env, "all") == 0) return 1;
        if (strcmp(prot_env, "none") == 0) return 0;
        int lo = 0, hi = -1;
        if (sscanf(prot_env, "%d-%d", &lo, &hi) == 2 || parse_layer_window_tag(prot_env, &lo, &hi)) {
            return (il >= lo && il <= hi) ? 1 : 0;
        }
    }
    /* If <= 16 layers carry Q8_0 trunk tensors (e.g. strictly edited window or tiny synthetic GGUFs), keep all Q8S4. */
    if (n_q8_trunk_layers <= 16) return 1;
    /* Otherwise (e.g. 40-layer v15_L11_24 merge where all 40 layers were promoted to Q8_0),
       keep the surgical edited window (parsed L<lo>_<hi> from path, default L11..L24) in lossless Q8S4
       and quantize unedited outer trunk layers Q8_0 -> Q4S4! */
    int lo = 11, hi = 24;
    if (s->gguf.n_shards > 0) {
        (void)parse_layer_window_tag(s->gguf.shards[0].path, &lo, &hi);
    }
    return (il >= lo && il <= hi) ? 1 : 0;
}

static void clear_tmp_buf_if_repacked(const Qwen4Session *s, Q4GpuWeight *w) {
    if (!w || !w->buf || (!w->q4s4_buf && !w->q6s4_buf)) return;
    for (int i = 0; i < s->n_tmp_wraps; i++) {
        if (w->buf == s->tmp_wraps[i].buf) {
            w->buf = NULL;
            return;
        }
    }
}

typedef struct {
    Q4GpuWeight *dst;
    Q4GpuWeight  src0;
    Q4GpuWeight  src1;
    int          grp;
    int          kind0;
    int          kind1;
    int          n_exp;
    int          rows0;
    int          tot_rows;
    int          cols;
    int          has_mn;
    int          was_q8_trunk;
    int64_t      blk_off;
    int64_t      mn_blk_off;
    int64_t      n_blks;
} M5RepackJob;

static int m5_classify_weight(const Q4GpuWeight *w, int is_moe, int keep_q8, int q4_on, int q6_on,
                              int q6_moe_on, int q4_out_q6k, int is_output, int hc_i4b, int is_hc) {
    if (!w || !w->present || !w->buf || w->rows <= 0 || w->cols <= 0 || (w->cols & 31) != 0) return -1;
    if (is_hc) {
        if (w->type != QWEN4_GGML_BF16) return -1;
        if ((!keep_q8 || hc_i4b == 1) && hc_i4b >= 0 && (w->byte_off & 1) == 0) return 2;
        if ((w->byte_off & 3) == 0 && (w->nbytes & 3) == 0) return 6;
        return -1;
    }
    if (w->type == QWEN4_GGML_Q4_K && q4_on && (w->cols & 255) == 0 && (w->byte_off & 1) == 0) return 0;
    if (w->type == QWEN4_GGML_Q8_0 && !is_moe && (w->byte_off & 1) == 0) {
        return (keep_q8 || !q4_on) ? 4 : 1;
    }
    if (w->type == QWEN4_GGML_Q6_K && (w->cols & 255) == 0 && (w->byte_off & 1) == 0) {
        if (is_output && q4_out_q6k) return 3;
        if (is_moe ? q6_moe_on : q6_on) return 5;
    }
    return -1;
}

static void m5_push_single(M5RepackJob *jobs, int *n_jobs, int max_jobs, Q4M5Arena *grps,
                           int grp, Q4GpuWeight *w, int kind, int n_exp, int force_mn, int was_q8_trunk) {
    if (kind < 0 || *n_jobs >= max_jobs || grp < 0 || grp >= QWEN4_M5_MAX_GRPS) return;
    int is_i4 = (kind <= 3);
    int has_mn = is_i4 ? ((kind == 0 || force_mn) ? 1 : 0) : 0;
    int64_t n_blks = (int64_t)n_exp * (int64_t)w->rows * (w->cols / 32);
    M5RepackJob *jb = &jobs[(*n_jobs)++];
    memset(jb, 0, sizeof(*jb));
    jb->dst = w;
    jb->src0 = *w;
    jb->grp = grp;
    jb->kind0 = kind;
    jb->kind1 = -1;
    jb->n_exp = n_exp;
    jb->rows0 = w->rows;
    jb->tot_rows = w->rows;
    jb->cols = w->cols;
    jb->has_mn = has_mn;
    jb->was_q8_trunk = was_q8_trunk;
    jb->n_blks = n_blks;
    if (is_i4) {
        jb->blk_off = grps[grp].i4b_blks;
        grps[grp].i4b_blks += n_blks;
        if (has_mn) {
            jb->mn_blk_off = grps[grp].i4b_mn_blks;
            grps[grp].i4b_mn_blks += n_blks;
        }
    } else {
        jb->blk_off = grps[grp].q8s_blks;
        grps[grp].q8s_blks += n_blks;
    }
}

static void m5_push_pair_i4b(M5RepackJob *jobs, int *n_jobs, int max_jobs, Q4M5Arena *grps,
                             int grp, Q4GpuWeight *dst_w, const Q4GpuWeight *w0, const Q4GpuWeight *w1,
                             int kind0, int kind1, int n_exp) {
    if (kind0 < 0 || kind0 > 3 || kind1 < 0 || kind1 > 3 || *n_jobs >= max_jobs) return;
    int64_t n_blks = (int64_t)n_exp * (int64_t)(2 * w0->rows) * (w0->cols / 32);
    M5RepackJob *jb = &jobs[(*n_jobs)++];
    memset(jb, 0, sizeof(*jb));
    jb->dst = dst_w;
    jb->src0 = *w0;
    jb->src1 = *w1;
    jb->grp = grp;
    jb->kind0 = kind0;
    jb->kind1 = kind1;
    jb->n_exp = n_exp;
    jb->rows0 = w0->rows;
    jb->tot_rows = 2 * w0->rows;
    jb->cols = w0->cols;
    jb->has_mn = 1;
    jb->n_blks = n_blks;
    jb->blk_off = grps[grp].i4b_blks;
    jb->mn_blk_off = grps[grp].i4b_mn_blks;
    grps[grp].i4b_blks += n_blks;
    grps[grp].i4b_mn_blks += n_blks;
}

static PmStatus m5_launch_repack_src(Qwen4Session *s, PmBatch b, const Q4M5Arena *ga,
                                     const M5RepackJob *jb, const Q4GpuWeight *src,
                                     int kind, int dst_row_off) {
    int64_t sub_blks = (int64_t)jb->n_exp * (int64_t)jb->rows0 * (jb->cols / 32);
    int64_t tgs = (sub_blks + 127) / 128;
    if (kind == 6) {
        PmArg a6[4] = {
            arg_i(sub_blks),
            arg_v32(src->buf, src->byte_off, src->nbytes / 4),
            arg_v32(ga->q8s_qs, jb->blk_off * 32, sub_blks * 8),
            arg_v16(ga->q8s_ds, jb->blk_off * 2, sub_blks)
        };
        return pm_launch(b, s->kernels[K_QUANT_BF16_Q8S], sub_blks, 32, 128, a6, 4);
    }
    if (kind == 4 || kind == 5) {
        PmArg a8[8] = {
            arg_i(jb->n_exp), arg_i(jb->rows0), arg_i(dst_row_off), arg_i(jb->tot_rows), arg_i(jb->cols),
            arg_v16(src->buf, src->byte_off, src->nbytes / 2),
            arg_v8(ga->q8s_qs, jb->blk_off * 32, jb->n_blks * 32),
            arg_v16(ga->q8s_ds, jb->blk_off * 2, jb->n_blks)
        };
        return pm_launch(b, s->kernels[kind == 4 ? K_M5_REPACK_Q8_Q8S : K_M5_REPACK_Q6K_Q8S], tgs, 128, 128, a8, 8);
    }
    if (kind == 1 || kind == 2) {
        PmArg as[10] = {
            arg_i(jb->n_exp), arg_i(jb->rows0), arg_i(dst_row_off), arg_i(jb->tot_rows), arg_i(jb->cols), arg_i(jb->has_mn),
            arg_v16(src->buf, src->byte_off, src->nbytes / 2),
            arg_v8(ga->i4b_qs, jb->blk_off * 16, jb->n_blks * 16),
            arg_v16(ga->i4b_ds, jb->blk_off * 2, jb->n_blks),
            jb->has_mn ? arg_v16(ga->i4b_mn, jb->mn_blk_off * 2, jb->n_blks) : arg_v16(s->m5_ro_dummy_buf, 0, 4)
        };
        return pm_launch(b, s->kernels[kind == 1 ? K_M5_REPACK_Q8_I4B_SYM : K_M5_REPACK_BF16_I4B_SYM], tgs, 128, 128, as, 10);
    }
    PmArg a4[9] = {
        arg_i(jb->n_exp), arg_i(jb->rows0), arg_i(dst_row_off), arg_i(jb->tot_rows), arg_i(jb->cols),
        arg_v16(src->buf, src->byte_off, src->nbytes / 2),
        arg_v8(ga->i4b_qs, jb->blk_off * 16, jb->n_blks * 16),
        arg_v16(ga->i4b_ds, jb->blk_off * 2, jb->n_blks),
        jb->has_mn ? arg_v16(ga->i4b_mn, jb->mn_blk_off * 2, jb->n_blks) : arg_v16(s->m5_ro_dummy_buf, 0, 4)
    };
    return pm_launch(b, s->kernels[kind == 0 ? K_M5_REPACK_Q4K_I4B : K_M5_REPACK_Q6K_I4B], tgs, 128, 128, a4, 9);
}

static int init_m5_turbo_weights(Qwen4Session *s, uint64_t *io_turbo_bytes, int hc_q8_on,
                                 int q8_on, int n_q8_trunk_layers, char *err, size_t err_bytes) {
    const int n_all = (int)s->gguf.hp.n_layer_all;
    const int n_layer = (int)s->gguf.hp.n_layer;
    const int dim = (int)s->gguf.hp.n_embd;
    const int n_exp = (int)s->gguf.hp.n_expert;
    const char *q4_env = getenv("QWEN4_Q4S4");
    const int q4_on = (!q4_env || atoi(q4_env) != 0);
    const char *q6_env = getenv("QWEN4_Q6S4");
    const int q6_on = (!q6_env || atoi(q6_env) != 0);
    const char *q6m_env = getenv("QWEN4_Q6S4_MOE");
    const int q6_moe_on = q6_on && (!q6m_env || atoi(q6m_env) != 0);
    const int q4_out_q6k = (q4_on && !getenv("QWEN4_KEEP_OUTPUT_Q6"));
    const char *hc_i4b_env = getenv("QWEN4_M5_HC_I4B");
    const int hc_i4b = (hc_i4b_env && hc_i4b_env[0]) ? (atoi(hc_i4b_env) != 0 ? 1 : -1) : 0;

    if (pm_alloc(64u, &s->m5_ro_dummy_buf) != PM_OK ||
        pm_alloc(QWEN4_MAX_LAYERS * 32u * sizeof(uint32_t), &s->m5_meta_buf) != PM_OK ||
        pm_alloc(65536u, &s->m5_act_buf) != PM_OK ||
        pm_alloc(65536u * sizeof(float), &s->m5_scr_f32_buf) != PM_OK ||
        pm_alloc(256u, &s->m5_scr_u32_buf) != PM_OK) {
        set_err_str(err, err_bytes, "pm_alloc M5 control/scratch buffers failed");
        return -1;
    }
    memset(pm_contents(s->m5_scr_u32_buf), 0, 256u);
    pm_mark_readonly(s->m5_ro_dummy_buf);
    *io_turbo_bytes += 64u + QWEN4_MAX_LAYERS * 128u + 65536u + 262144u + 256u;

    int cur_g = 0, cur_cnt = 0;
    for (int il = 0; il < n_layer; il++) {
        if (il > 0 && (!s->layers[il].is_recurrent || s->layers[il].is_ple || cur_cnt >= 4)) {
            cur_g++;
            cur_cnt = 0;
        }
        s->m5_grp_post[il] = cur_g;
        cur_cnt++;
    }
    for (int il = 0; il < n_layer; il++) {
        s->m5_grp_hc_attn[il] = (il == 0 || s->layers[il].is_ple) ? s->m5_grp_post[il] : s->m5_grp_post[il - 1];
    }
    s->m5_grp_output_hc = (n_layer > 0) ? s->m5_grp_post[n_layer - 1] : 0;
    int g_stand = (n_layer > 0) ? (cur_g + 1) : 0;

    M5RepackJob *jobs = (M5RepackJob *)calloc(1024u, sizeof(M5RepackJob));
    if (!jobs) { set_err_str(err, err_bytes, "M5RepackJob alloc failed"); return -1; }
    int nj = 0;
    #define ADD1(grp_, wp_, moe_, keep_, is_out_, is_hc_, fmn_, trk_) do { \
        int _kd = m5_classify_weight((wp_), (moe_), (keep_), q4_on, q6_on, q6_moe_on, q4_out_q6k, (is_out_), hc_i4b, (is_hc_)); \
        int _wt = ((trk_) && (wp_)->type == QWEN4_GGML_Q8_0 && _kd >= 0) ? ((_kd <= 3) ? 1 : 2) : 0; \
        m5_push_single(jobs, &nj, 1024, s->m5_grps, (grp_), (wp_), _kd, (moe_) ? n_exp : 1, (fmn_), _wt); \
    } while (0)
    #define BUMP_STAND() do { \
        if (g_stand + 1 < QWEN4_M5_MAX_GRPS && \
            (s->m5_grps[g_stand].i4b_blks * 16LL > (1400LL << 20) || s->m5_grps[g_stand].q8s_blks * 32LL > (1400LL << 20))) g_stand++; \
    } while (0)

    ADD1(g_stand, &s->w_output, 0, 1, 1, 0, 0, 0);
    BUMP_STAND();
    if (hc_q8_on) {
        int keep_out_hc = (n_layer > 0) ? q4_trunk_q8_keep_lossless(s, n_layer - 1, n_q8_trunk_layers) : 1;
        ADD1(s->m5_grp_output_hc, &s->w_output_hc_down, 0, keep_out_hc, 0, 1, 0, 0);
        ADD1(s->m5_grp_output_hc, &s->w_output_hc_up,   0, keep_out_hc, 0, 1, 0, 0);
    }
    for (int il = 0; il < n_all; il++) {
        Q4LayerGpu *L = &s->layers[il];
        const int is_trunk = (il < n_layer);
        const int keep_q8 = (!is_trunk) || q4_trunk_q8_keep_lossless(s, il, n_q8_trunk_layers);
        const int gp = is_trunk ? s->m5_grp_post[il] : g_stand;
        const int gh = is_trunk ? s->m5_grp_hc_attn[il] : g_stand;
        if (hc_q8_on) {
            ADD1(gh, &L->hc_attn_down_inject, 0, keep_q8, 0, 1, 0, 0);
            ADD1(gh, &L->hc_attn_down,        0, keep_q8, 0, 1, 0, 0);
            ADD1(gh, &L->hc_attn_up,          0, keep_q8, 0, 1, 0, 0);
            ADD1(gp, &L->hc_ffn_down_inject,  0, keep_q8, 0, 1, 0, 0);
            ADD1(gp, &L->hc_ffn_down,         0, keep_q8, 0, 1, 0, 0);
            ADD1(gp, &L->hc_ffn_up,           0, keep_q8, 0, 1, 0, 0);
            ADD1(g_stand, &L->nextn_hc_head_down, 0, 1, 0, 1, 0, 0);
            ADD1(g_stand, &L->nextn_hc_head_up,   0, 1, 0, 1, 0, 0);
            if (L->ffn_gate_inp_merged.present && L->ffn_gate_inp_merged.type == QWEN4_GGML_BF16 &&
                (L->ffn_gate_inp_merged.byte_off & 3) == 0 && (L->ffn_gate_inp_merged.nbytes & 3) == 0)
                m5_push_single(jobs, &nj, 1024, s->m5_grps, gp, &L->ffn_gate_inp_merged, 6, 1, 0, 0);
            if (L->ssm_beta_alpha.present && L->ssm_beta_alpha.type == QWEN4_GGML_BF16 &&
                (L->ssm_beta_alpha.byte_off & 3) == 0 && (L->ssm_beta_alpha.nbytes & 3) == 0)
                m5_push_single(jobs, &nj, 1024, s->m5_grps, gp, &L->ssm_beta_alpha, 6, 1, 0, 0);
            if (L->indexer_kq_merged.present && L->indexer_kq_merged.type == QWEN4_GGML_BF16 &&
                (L->indexer_kq_merged.byte_off & 3) == 0 && (L->indexer_kq_merged.nbytes & 3) == 0)
                m5_push_single(jobs, &nj, 1024, s->m5_grps, g_stand, &L->indexer_kq_merged, 6, 1, 0, 0);
        }
        if (q8_on || L->attn_qkv_gate.type != QWEN4_GGML_Q8_0) ADD1(gp, &L->attn_qkv_gate, 0, keep_q8, 0, 0, 0, is_trunk);
        if (q8_on || L->attn_qkv.type != QWEN4_GGML_Q8_0)      ADD1(gp, &L->attn_qkv,      0, keep_q8, 0, 0, 0, is_trunk);
        if (q8_on || L->attn_gate.type != QWEN4_GGML_Q8_0)     ADD1(gp, &L->attn_gate,     0, keep_q8, 0, 0, 0, is_trunk);
        if (L->ssm_beta_alpha.present && L->ssm_beta_alpha.type == QWEN4_GGML_Q8_0 && q8_on)
            ADD1(gp, &L->ssm_beta_alpha, 0, 1, 0, 0, 0, 0);
        if (q8_on || L->ssm_out.type != QWEN4_GGML_Q8_0)       ADD1(gp, &L->ssm_out,       0, keep_q8, 0, 0, 0, is_trunk);
        if (L->attn_qk_merged.present) {
            if (q8_on || L->attn_qk_merged.type != QWEN4_GGML_Q8_0) ADD1(g_stand, &L->attn_qk_merged, 0, keep_q8, 0, 0, 0, is_trunk);
        } else {
            if (q8_on || L->attn_q.type != QWEN4_GGML_Q8_0) ADD1(g_stand, &L->attn_q, 0, keep_q8, 0, 0, 0, is_trunk);
            if (q8_on || L->attn_k.type != QWEN4_GGML_Q8_0) ADD1(g_stand, &L->attn_k, 0, keep_q8, 0, 0, 0, is_trunk);
        }
        if (q8_on || L->attn_v.type != QWEN4_GGML_Q8_0)      ADD1(g_stand, &L->attn_v,      0, keep_q8, 0, 0, 0, is_trunk);
        if (q8_on || L->attn_output.type != QWEN4_GGML_Q8_0) ADD1(gp,      &L->attn_output, 0, keep_q8, 0, 0, 0, is_trunk);
        if (q8_on || L->ple_key.type != QWEN4_GGML_Q8_0)     ADD1(g_stand, &L->ple_key,     0, 1,       0, 0, 0, 0);
        if (q8_on || L->ple_value.type != QWEN4_GGML_Q8_0)   ADD1(g_stand, &L->ple_value,   0, 1,       0, 0, 0, 0);
        if (q8_on || L->nextn_eh_proj.type != QWEN4_GGML_Q8_0) ADD1(g_stand, &L->nextn_eh_proj, 0, 1,   0, 0, 0, 0);

        int k_sg = m5_classify_weight(&L->ffn_gate_shexp, 0, 1, q4_on, q6_on, q6_moe_on, 0, 0, 0, 0);
        int k_su = m5_classify_weight(&L->ffn_up_shexp,   0, 1, q4_on, q6_on, q6_moe_on, 0, 0, 0, 0);
        if (k_sg >= 0 && k_sg <= 3 && k_su == k_sg && L->ffn_gate_shexp.rows == L->ffn_up_shexp.rows && L->ffn_gate_shexp.cols == L->ffn_up_shexp.cols) {
            L->ffn_gu_shexp_m5.rows = 2 * L->ffn_gate_shexp.rows;
            L->ffn_gu_shexp_m5.cols = L->ffn_gate_shexp.cols;
            L->ffn_gu_shexp_m5.present = 1;
            m5_push_pair_i4b(jobs, &nj, 1024, s->m5_grps, gp, &L->ffn_gu_shexp_m5, &L->ffn_gate_shexp, &L->ffn_up_shexp, k_sg, k_su, 1);
        } else {
            if (q8_on || L->ffn_gate_shexp.type != QWEN4_GGML_Q8_0) ADD1(gp, &L->ffn_gate_shexp, 0, 1, 0, 0, 1, 0);
            if (q8_on || L->ffn_up_shexp.type != QWEN4_GGML_Q8_0)   ADD1(gp, &L->ffn_up_shexp,   0, 1, 0, 0, 1, 0);
        }
        if (q8_on || L->ffn_down_shexp.type != QWEN4_GGML_Q8_0) ADD1(gp, &L->ffn_down_shexp, 0, 1, 0, 0, 1, 0);

        int k_eg = m5_classify_weight(&L->ffn_gate_exps, 1, 1, q4_on, q6_on, q6_moe_on, 0, 0, 0, 0);
        int k_eu = m5_classify_weight(&L->ffn_up_exps,   1, 1, q4_on, q6_on, q6_moe_on, 0, 0, 0, 0);
        if (n_exp > 0 && k_eg >= 0 && k_eg <= 3 && k_eu == k_eg && L->ffn_gate_exps.rows == L->ffn_up_exps.rows && L->ffn_gate_exps.cols == L->ffn_up_exps.cols) {
            L->ffn_gu_exps_m5.rows = 2 * L->ffn_gate_exps.rows;
            L->ffn_gu_exps_m5.cols = L->ffn_gate_exps.cols;
            L->ffn_gu_exps_m5.present = 1;
            m5_push_pair_i4b(jobs, &nj, 1024, s->m5_grps, gp, &L->ffn_gu_exps_m5, &L->ffn_gate_exps, &L->ffn_up_exps, k_eg, k_eu, n_exp);
        }
        ADD1(gp, &L->ffn_down_exps, 1, 1, 0, 0, 1, 0);
        BUMP_STAND();
    }
    #undef ADD1
    #undef BUMP_STAND
    s->n_m5_grps = g_stand + 1;

    for (int g = 0; g < s->n_m5_grps; g++) {
        Q4M5Arena *ga = &s->m5_grps[g];
        if (ga->i4b_blks > 0) {
            size_t qb = (size_t)ga->i4b_blks * 16u, db = (size_t)ga->i4b_blks * 2u;
            if (pm_alloc_unset(qb, &ga->i4b_qs) != PM_OK || pm_alloc_unset(db, &ga->i4b_ds) != PM_OK) {
                free(jobs); set_err_str(err, err_bytes, "pm_alloc M5 i4b arena %d failed", g); return -1;
            }
            *io_turbo_bytes += qb + db;
        }
        if (ga->i4b_mn_blks > 0) {
            size_t mb = (size_t)ga->i4b_mn_blks * 2u;
            if (pm_alloc_unset(mb, &ga->i4b_mn) != PM_OK) {
                free(jobs); set_err_str(err, err_bytes, "pm_alloc M5 i4b_mn arena %d failed", g); return -1;
            }
            *io_turbo_bytes += mb;
        }
        if (ga->q8s_blks > 0) {
            size_t qb = (size_t)ga->q8s_blks * 32u, db = (size_t)ga->q8s_blks * 2u;
            if (pm_alloc_unset(qb, &ga->q8s_qs) != PM_OK || pm_alloc_unset(db, &ga->q8s_ds) != PM_OK) {
                free(jobs); set_err_str(err, err_bytes, "pm_alloc M5 q8s arena %d failed", g); return -1;
            }
            *io_turbo_bytes += qb + db;
        }
    }

    pm_commit_residency();
    double gs = 0.0;
    if (s->mtp_dvocab_ready) {
        PmBatch dvb = NULL;
        if (pm_begin(&dvb) != PM_OK) { free(jobs); set_err_str(err, err_bytes, "pm_begin M5 dvocab failed"); return -1; }
        PmStatus dst = PM_OK;
        int bpr = dim / 32;
        for (int r0 = 0; r0 < QWEN4_DVOCAB_SIZE && dst == PM_OK; r0 += 16384) {
            int nr = (r0 + 16384 <= QWEN4_DVOCAB_SIZE) ? 16384 : (QWEN4_DVOCAB_SIZE - r0);
            int64_t items = (int64_t)nr * bpr;
            if (s->w_output.type == QWEN4_GGML_Q6_K) {
                PmArg args[6] = {
                    arg_i(nr), arg_i(dim), arg_v32(s->dvocab_ids_buf, (int64_t)r0 * 4, nr),
                    arg_v16(s->w_output.buf, s->w_output.byte_off, s->w_output.nbytes / 2),
                    arg_v32(s->mtp_dvocab_qs_buf, (int64_t)r0 * bpr * 32, items * 8),
                    arg_v16(s->mtp_dvocab_ds_buf, (int64_t)r0 * bpr * 2, items)
                };
                dst = pm_launch(dvb, s->kernels[K_QUANT_Q6K_ROWS_Q8S], items, 32, 128, args, 6);
            } else {
                PmArg args[8] = {
                    arg_i(nr), arg_i(dim), arg_i(s->w_output.type), arg_v32(s->dvocab_ids_buf, (int64_t)r0 * 4, nr),
                    arg_v16(s->w_output.buf, s->w_output.byte_off, s->w_output.nbytes / 2),
                    arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
                    arg_v32(s->mtp_dvocab_qs_buf, (int64_t)r0 * bpr * 32, items * 8),
                    arg_v16(s->mtp_dvocab_ds_buf, (int64_t)r0 * bpr * 2, items)
                };
                dst = pm_launch(dvb, s->kernels[K_QUANT_ANY_ROWS_Q8S], items, 32, 128, args, 8);
            }
        }
        if (dst != PM_OK || pm_wait(dvb, &gs) != PM_OK) {
            if (dvb && dst != PM_OK) pm_abort(dvb);
            free(jobs);
            set_err_str(err, err_bytes, "M5 dvocab repack failed: %s", pm_log());
            return -1;
        }
        pm_mark_readonly(s->mtp_dvocab_qs_buf);
        pm_mark_readonly(s->mtp_dvocab_ds_buf);
        int64_t dv_blks = (int64_t)QWEN4_DVOCAB_SIZE * (dim / 32);
        s->w_mtp_dvocab.buf = s->mtp_dvocab_qs_buf; s->w_mtp_dvocab.byte_off = 0; s->w_mtp_dvocab.nbytes = dv_blks * 32;
        s->w_mtp_dvocab.ds_buf = s->mtp_dvocab_ds_buf; s->w_mtp_dvocab.ds_byte_off = 0; s->w_mtp_dvocab.ds_nbytes = dv_blks * 2;
        s->w_mtp_dvocab.type = QWEN4_INTERNAL_Q8S; s->w_mtp_dvocab.rows = QWEN4_DVOCAB_SIZE; s->w_mtp_dvocab.cols = dim; s->w_mtp_dvocab.present = 1;
    }

    for (int j0 = 0; j0 < nj; j0 += 32) {
        PmBatch rb = NULL;
        if (pm_begin(&rb) != PM_OK) { free(jobs); set_err_str(err, err_bytes, "pm_begin M5 repack failed"); return -1; }
        PmStatus rst = PM_OK;
        int j_end = (j0 + 32 <= nj) ? (j0 + 32) : nj;
        for (int ji = j0; ji < j_end && rst == PM_OK; ji++) {
            const M5RepackJob *jb = &jobs[ji];
            const Q4M5Arena *ga = &s->m5_grps[jb->grp];
            rst = m5_launch_repack_src(s, rb, ga, jb, &jb->src0, jb->kind0, 0);
            if (rst == PM_OK && jb->kind1 >= 0) {
                rst = m5_launch_repack_src(s, rb, ga, jb, &jb->src1, jb->kind1, jb->rows0);
            }
        }
        if (rst != PM_OK || pm_wait(rb, &gs) != PM_OK) {
            if (rb && rst != PM_OK) pm_abort(rb);
            free(jobs);
            set_err_str(err, err_bytes, "M5 GPU weight repack failed: %s", pm_log());
            return -1;
        }
    }

    for (int ji = 0; ji < nj; ji++) {
        const M5RepackJob *jb = &jobs[ji];
        const Q4M5Arena *ga = &s->m5_grps[jb->grp];
        Q4GpuWeight *w = jb->dst;
        w->m5_grp = jb->grp;
        w->m5_blk_off = jb->blk_off;
        w->m5_mn_blk_off = jb->mn_blk_off;
        w->m5_has_dmin = jb->has_mn;
        w->m5_was_q8_trunk = jb->was_q8_trunk;
        if (jb->kind0 <= 3) {
            w->buf = ga->i4b_qs; w->byte_off = jb->blk_off * 16; w->nbytes = jb->n_blks * 16;
            w->ds_buf = ga->i4b_ds; w->ds_byte_off = jb->blk_off * 2; w->ds_nbytes = jb->n_blks * 2;
            w->mn_buf = jb->has_mn ? ga->i4b_mn : NULL;
            w->mn_byte_off = jb->has_mn ? (jb->mn_blk_off * 2) : 0;
            w->mn_nbytes = jb->has_mn ? (jb->n_blks * 2) : 0;
            w->type = QWEN4_INTERNAL_I4B;
        } else {
            w->buf = ga->q8s_qs; w->byte_off = jb->blk_off * 32; w->nbytes = jb->n_blks * 32;
            w->ds_buf = ga->q8s_ds; w->ds_byte_off = jb->blk_off * 2; w->ds_nbytes = jb->n_blks * 2;
            w->mn_buf = NULL; w->mn_byte_off = 0; w->mn_nbytes = 0;
            w->type = QWEN4_INTERNAL_Q8S;
        }
    }
    free(jobs);

    int qk_all_m5 = (s->qsa_qk_buf != NULL), ikq_all_m5 = (s->qsa_ikq_buf != NULL), rt_all_m5 = (s->router_bf16_buf != NULL);
    for (int il = 0; il < n_all; il++) {
        Q4LayerGpu *L = &s->layers[il];
        if (L->ffn_gu_exps_m5.present) {
            L->ffn_gate_exps.buf = NULL;
            L->ffn_up_exps.buf = NULL;
        }
        if (L->ffn_gu_shexp_m5.present && L->ffn_gu_shexp_m5.type == QWEN4_INTERNAL_I4B) {
            int r0 = L->ffn_gate_shexp.rows, bpr = L->ffn_gu_shexp_m5.cols / 32;
            int64_t hb = (int64_t)r0 * bpr;
            L->ffn_gate_shexp = L->ffn_gu_shexp_m5;
            L->ffn_gate_shexp.rows = r0; L->ffn_gate_shexp.nbytes = hb * 16; L->ffn_gate_shexp.ds_nbytes = hb * 2; L->ffn_gate_shexp.mn_nbytes = hb * 2;
            L->ffn_up_shexp = L->ffn_gate_shexp;
            L->ffn_up_shexp.byte_off += hb * 16; L->ffn_up_shexp.ds_byte_off += hb * 2; L->ffn_up_shexp.mn_byte_off += hb * 2;
            L->ffn_up_shexp.m5_blk_off += hb; L->ffn_up_shexp.m5_mn_blk_off += hb;
        }
        if (L->attn_qk_merged.present) {
            if (L->attn_qk_merged.type == QWEN4_INTERNAL_I4B || L->attn_qk_merged.type == QWEN4_INTERNAL_Q8S) {
                int qs_bpb = (L->attn_qk_merged.type == QWEN4_INTERNAL_I4B) ? 16 : 32;
                int64_t qb = 8192LL * (dim / 32), kb = 512LL * (dim / 32);
                L->attn_q = L->attn_qk_merged; L->attn_q.rows = 8192;
                L->attn_q.nbytes = qb * qs_bpb; L->attn_q.ds_nbytes = qb * 2;
                if (L->attn_q.mn_buf) L->attn_q.mn_nbytes = qb * 2;
                L->attn_k = L->attn_qk_merged; L->attn_k.rows = 512;
                L->attn_k.byte_off += qb * qs_bpb; L->attn_k.nbytes = kb * qs_bpb;
                L->attn_k.ds_byte_off += qb * 2; L->attn_k.ds_nbytes = kb * 2;
                L->attn_k.m5_blk_off += qb;
                if (L->attn_k.mn_buf) { L->attn_k.mn_byte_off += qb * 2; L->attn_k.mn_nbytes = kb * 2; L->attn_k.m5_mn_blk_off += qb; }
            } else { qk_all_m5 = 0; }
        }
        if (L->indexer_kq_merged.present) {
            if (L->indexer_kq_merged.type == QWEN4_INTERNAL_Q8S) {
                int64_t kb = 128LL * (dim / 32), qb = 512LL * (dim / 32);
                L->indexer_k_proj = L->indexer_kq_merged; L->indexer_k_proj.rows = 128;
                L->indexer_k_proj.nbytes = kb * 32; L->indexer_k_proj.ds_nbytes = kb * 2;
                L->indexer_q_proj = L->indexer_kq_merged; L->indexer_q_proj.rows = 512;
                L->indexer_q_proj.byte_off += kb * 32; L->indexer_q_proj.nbytes = qb * 32;
                L->indexer_q_proj.ds_byte_off += kb * 2; L->indexer_q_proj.ds_nbytes = qb * 2;
                L->indexer_q_proj.m5_blk_off += kb;
            } else { ikq_all_m5 = 0; }
        }
        if (L->ffn_gate_inp_merged.present) {
            if (L->ffn_gate_inp_merged.type == QWEN4_INTERNAL_Q8S) {
                int64_t rb = 256LL * (dim / 32);
                L->ffn_gate_inp = L->ffn_gate_inp_merged; L->ffn_gate_inp.rows = 256;
                L->ffn_gate_inp.nbytes = rb * 32; L->ffn_gate_inp.ds_nbytes = rb * 2;
                L->ffn_gate_inp_bf16 = L->ffn_gate_inp;
            } else { rt_all_m5 = 0; }
        }
    }
    if (qk_all_m5 && s->qsa_qk_buf)     { pm_free(s->qsa_qk_buf);     s->qsa_qk_buf = NULL; }
    if (ikq_all_m5 && s->qsa_ikq_buf)   { pm_free(s->qsa_ikq_buf);    s->qsa_ikq_buf = NULL; }
    if (rt_all_m5 && s->router_bf16_buf){ pm_free(s->router_bf16_buf); s->router_bf16_buf = NULL; }

    for (int g = 0; g < s->n_m5_grps; g++) {
        Q4M5Arena *ga = &s->m5_grps[g];
        if (ga->i4b_qs) pm_mark_readonly(ga->i4b_qs); else ga->i4b_qs = s->m5_ro_dummy_buf;
        if (ga->i4b_ds) pm_mark_readonly(ga->i4b_ds); else ga->i4b_ds = s->m5_ro_dummy_buf;
        if (ga->i4b_mn) pm_mark_readonly(ga->i4b_mn); else ga->i4b_mn = s->m5_ro_dummy_buf;
        if (ga->q8s_qs) pm_mark_readonly(ga->q8s_qs); else ga->q8s_qs = s->m5_ro_dummy_buf;
        if (ga->q8s_ds) pm_mark_readonly(ga->q8s_ds); else ga->q8s_ds = s->m5_ro_dummy_buf;
    }

    int chain_ok = (n_layer > 0 && dim == 2048 && s->gguf.hp.hc_count == 4 && s->gguf.hp.hc_lowrank == 256 &&
                    n_exp == 256 && s->gguf.hp.n_ff_exp == 512 && s->gguf.hp.n_ff_shexp == 512 &&
                    s->gguf.hp.n_expert_used == 8 && s->w_output_hc_norm.present &&
                    s->w_output_hc_down.present && s->w_output_hc_up.present &&
                    (s->w_output_hc_down.type == QWEN4_INTERNAL_Q8S || s->w_output_hc_down.type == QWEN4_INTERNAL_I4B) &&
                    s->w_output_hc_up.type == s->w_output_hc_down.type);
    uint32_t *meta = (uint32_t *)pm_contents(s->m5_meta_buf);
    memset(meta, 0, QWEN4_MAX_LAYERS * 32u * sizeof(uint32_t));
    for (int il = 0; chain_ok && il < n_layer; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        const Q4GpuWeight *sub_w = L->is_recurrent ? &L->ssm_out : &L->attn_output;
        const int is_last = (il + 1 == n_layer);
        const int do_next = is_last ? 1 : (!s->layers[il + 1].is_ple ? 1 : 0);
        const Q4GpuWeight *nx_dn = is_last ? &s->w_output_hc_down : &s->layers[il + 1].hc_attn_down_inject;
        const Q4GpuWeight *nx_up = is_last ? &s->w_output_hc_up   : &s->layers[il + 1].hc_attn_up;
        const Q4F32Vec    *nx_nm = is_last ? &s->w_output_hc_norm : &s->layers[il + 1].hc_attn_norm;
        if (!L->hc_attn_norm.present || !L->hc_attn_down_inject.present || !L->hc_attn_up.present ||
            (L->hc_attn_down_inject.type != QWEN4_INTERNAL_Q8S && L->hc_attn_down_inject.type != QWEN4_INTERNAL_I4B) ||
            L->hc_attn_up.type != L->hc_attn_down_inject.type ||
            !L->hc_ffn_norm.present || !L->hc_ffn_down_inject.present || !L->hc_ffn_up.present ||
            (L->hc_ffn_down_inject.type != QWEN4_INTERNAL_Q8S && L->hc_ffn_down_inject.type != QWEN4_INTERNAL_I4B) ||
            L->hc_ffn_up.type != L->hc_ffn_down_inject.type || !sub_w->present ||
            (sub_w->type != QWEN4_INTERNAL_I4B && sub_w->type != QWEN4_INTERNAL_Q8S) ||
            !L->ffn_gate_inp_merged.present || L->ffn_gate_inp_merged.type != QWEN4_INTERNAL_Q8S ||
            !L->ffn_gu_shexp_m5.present || L->ffn_gu_shexp_m5.type != QWEN4_INTERNAL_I4B ||
            (L->ffn_down_shexp.type != QWEN4_INTERNAL_I4B && L->ffn_down_shexp.type != QWEN4_INTERNAL_Q8S) ||
            !L->ffn_gu_exps_m5.present || L->ffn_gu_exps_m5.type != QWEN4_INTERNAL_I4B ||
            (L->ffn_down_exps.type != QWEN4_INTERNAL_I4B && L->ffn_down_exps.type != QWEN4_INTERNAL_Q8S) ||
            (L->is_recurrent && (!L->attn_qkv_gate.present || L->attn_qkv_gate.rows != 12288 ||
             (L->attn_qkv_gate.type != QWEN4_INTERNAL_I4B && L->attn_qkv_gate.type != QWEN4_INTERNAL_Q8S) ||
             !L->ssm_beta_alpha.present || L->ssm_beta_alpha.type != QWEN4_INTERNAL_Q8S)) ||
            (do_next && (!nx_nm->present || !nx_dn->present || !nx_up->present || nx_up->type != nx_dn->type))) {
            chain_ok = 0; break;
        }
        uint32_t fl = (uint32_t)(L->is_recurrent ? 1u : 0u) |
                      ((L->attn_qkv_gate.type == QWEN4_INTERNAL_Q8S ? 1u : 0u) << 1) |
                      ((sub_w->type == QWEN4_INTERNAL_Q8S ? 1u : 0u) << 2) |
                      ((L->ffn_down_exps.type == QWEN4_INTERNAL_Q8S ? 1u : 0u) << 3) |
                      ((L->ffn_down_shexp.type == QWEN4_INTERNAL_Q8S ? 1u : 0u) << 4) |
                      ((L->hc_ffn_down_inject.type == QWEN4_INTERNAL_Q8S ? 1u : 0u) << 5) |
                      ((uint32_t)do_next << 6) | ((uint32_t)do_next << 7) |
                      ((is_last ? 1u : 0u) << 8) |
                      (((uint32_t)s->gdn_bf16 & 3u) << 10) |
                      (((!is_last && do_next) ? 1u : 0u) << 12) |
                      (((nx_dn->type == QWEN4_INTERNAL_Q8S) ? 1u : 0u) << 13);
        uint32_t *m = meta + il * 32;
        m[0] = fl;
        m[1] = (uint32_t)(L->gdn_slot >= 0 ? L->gdn_slot : 0);
        m[2] = (!is_last && s->dflash_tap_slot[il + 1] >= 0) ? (uint32_t)s->dflash_tap_slot[il + 1] : 99u;
        m[3] = (uint32_t)L->attn_qkv_gate.m5_blk_off;
        m[4] = L->attn_qkv_gate.m5_has_dmin ? (uint32_t)L->attn_qkv_gate.m5_mn_blk_off : 0xffffffffu;
        m[5] = (uint32_t)L->ssm_beta_alpha.m5_blk_off;
        m[6] = (uint32_t)(L->ssm_conv1d.f32_off >> 2);
        m[7] = (uint32_t)(L->ssm_a.f32_off >> 2);
        m[8] = (uint32_t)(L->ssm_dt.f32_off >> 2);
        m[9] = (uint32_t)(L->ssm_norm.f32_off >> 2);
        m[10] = (uint32_t)sub_w->m5_blk_off;
        m[11] = sub_w->m5_has_dmin ? (uint32_t)sub_w->m5_mn_blk_off : 0xffffffffu;
        m[12] = (uint32_t)(L->hc_ffn_norm.f32_off >> 2);
        m[13] = (uint32_t)L->hc_ffn_down_inject.m5_blk_off;
        m[14] = (uint32_t)L->hc_ffn_up.m5_blk_off;
        m[15] = (uint32_t)L->ffn_gate_inp_merged.m5_blk_off;
        m[16] = (uint32_t)L->ffn_gu_shexp_m5.m5_blk_off;
        m[17] = (uint32_t)L->ffn_gu_shexp_m5.m5_mn_blk_off;
        m[18] = (uint32_t)L->ffn_down_shexp.m5_blk_off;
        m[19] = (uint32_t)L->ffn_down_shexp.m5_mn_blk_off;
        m[20] = (uint32_t)L->ffn_gu_exps_m5.m5_blk_off;
        m[21] = (uint32_t)L->ffn_gu_exps_m5.m5_mn_blk_off;
        m[22] = (uint32_t)L->ffn_down_exps.m5_blk_off;
        m[23] = (uint32_t)L->ffn_down_exps.m5_mn_blk_off;
        m[24] = (uint32_t)(nx_nm->f32_off >> 2);
        m[25] = (uint32_t)nx_dn->m5_blk_off;
        m[26] = (uint32_t)nx_up->m5_blk_off;
    }
    pm_mark_readonly(s->m5_meta_buf);
    const char *tgs_env = getenv("QWEN4_M5_TGS");
    int def_tgs = (s->dev_info.working_set_bytes >= (36ULL << 30)) ? 240 : 8;
    s->m5_decode_tgs = (tgs_env && atoi(tgs_env) > 0) ? atoi(tgs_env) : def_tgs;
    if (s->m5_decode_tgs > 240) s->m5_decode_tgs = 240;
    s->m5_chain_ready = (chain_ok && !getenv("QWEN4_NO_M5_CHAIN")) ? 1 : 0;
    return 0;
}

static int init_turbo_weights(Qwen4Session *s, uint64_t *out_turbo_bytes, char *err, size_t err_bytes) {
    uint64_t turbo_bytes = 0;
    const int n_all = (int)s->gguf.hp.n_layer_all;
    const int dim = (int)s->gguf.hp.n_embd;

    /* 1. Lossless Merged [257, 2048] BF16 Router (`ffn_gate_inp` + `ffn_gate_inp_shexp`) */
    int n_rt = 0;
    for (int il = 0; il < n_all; il++) {
        const Qwen4LayerTensors *LT = &s->gguf.layers[il];
        const Q4LayerGpu *L = &s->layers[il];
        if (LT->ffn_gate_inp.present && LT->ffn_gate_inp_shexp.present &&
            L->ffn_gate_inp.rows == 256 && L->ffn_gate_inp.cols == 2048) {
            n_rt++;
        }
    }
    if (n_rt > 0) {
        size_t per_layer_b = ((257u * 2048u * sizeof(uint16_t)) + 15u) & ~(size_t)15u;
        size_t rt_bytes = (size_t)n_rt * per_layer_b;
        if (pm_alloc_unset(rt_bytes, &s->router_bf16_buf) != PM_OK) {
            set_err_str(err, err_bytes, "pm_alloc router_bf16_buf failed");
            return -1;
        }
        turbo_bytes += rt_bytes;
        uint8_t *dst_base = (uint8_t *)pm_contents(s->router_bf16_buf);
        const uint8_t *f32_base = (const uint8_t *)pm_contents(s->f32_weights_buf);
        float row_f32[2048];
        size_t off = 0;
        for (int il = 0; il < n_all; il++) {
            const Qwen4LayerTensors *LT = &s->gguf.layers[il];
            Q4LayerGpu *L = &s->layers[il];
            if (!(LT->ffn_gate_inp.present && LT->ffn_gate_inp_shexp.present &&
                  L->ffn_gate_inp.rows == 256 && L->ffn_gate_inp.cols == 2048)) {
                continue;
            }
            uint16_t *dst_u16 = (uint16_t *)(dst_base + off);
            uint64_t rb = qwen4_type_row_bytes(LT->ffn_gate_inp.type, 2048u);
            for (int r = 0; r < 256; r++) {
                if (qwen4_dequant_row_f32(LT->ffn_gate_inp.type,
                                          (const uint8_t *)LT->ffn_gate_inp.data + (size_t)r * (size_t)rb,
                                          row_f32, 2048) != 0) {
                    set_err_str(err, err_bytes, "router dequant failed on layer %d", il);
                    return -1;
                }
                uint16_t *dr = dst_u16 + (size_t)r * 2048u;
                for (int c = 0; c < 2048; c++) {
                    uint32_t fb;
                    memcpy(&fb, &row_f32[c], 4);
                    dr[c] = (uint16_t)((fb + 0x7fffu + ((fb >> 16) & 1u)) >> 16);
                }
            }
            const float *sh_f32 = (const float *)(f32_base + L->ffn_gate_inp_shexp.f32_off);
            uint16_t *dsh = dst_u16 + 256u * 2048u;
            for (int c = 0; c < 2048; c++) {
                uint32_t fb;
                memcpy(&fb, &sh_f32[c], 4);
                dsh[c] = (uint16_t)((fb + 0x7fffu + ((fb >> 16) & 1u)) >> 16);
            }
            L->ffn_gate_inp_bf16.buf = s->router_bf16_buf;
            L->ffn_gate_inp_bf16.byte_off = (int64_t)off;
            L->ffn_gate_inp_bf16.nbytes = 256LL * 2048LL * 2LL;
            L->ffn_gate_inp_bf16.type = QWEN4_GGML_BF16;
            L->ffn_gate_inp_bf16.rows = 256;
            L->ffn_gate_inp_bf16.cols = 2048;
            L->ffn_gate_inp_bf16.present = 1;

            L->ffn_gate_inp_merged = L->ffn_gate_inp_bf16;
            L->ffn_gate_inp_merged.nbytes = 257LL * 2048LL * 2LL;
            L->ffn_gate_inp_merged.rows = 257;
            L->ffn_gate_inp = L->ffn_gate_inp_bf16;
            off += per_layer_b;
        }
        pm_mark_readonly(s->router_bf16_buf);
    }

    /* 1B. Lossless Merged QSA `[attn_q ; attn_k]` (Q4_K / Q8_0) & `[indexer.k_proj ; indexer.q_proj]` (BF16) */
    const int can_repack_s4 = (!s->m5_selftest_failed && pm_is_m4() && s->dev_info.working_set_bytes >= (24ULL << 30));
    const char *q8_env = getenv("QWEN4_Q8S4");
    const int q8_on = can_repack_s4 && (!q8_env || atoi(q8_env) != 0);
    size_t qk_tot_b = 0, ikq_tot_b = 0;
    for (int il = 0; il < n_all; il++) {
        const Qwen4LayerTensors *LT = &s->gguf.layers[il];
        const Q4LayerGpu *L = &s->layers[il];
        if (LT->attn_q.present && LT->attn_k.present &&
            L->attn_q.type == L->attn_k.type &&
            (L->attn_q.type == QWEN4_GGML_Q4_K || (q8_on && L->attn_q.type == QWEN4_GGML_Q8_0)) &&
            L->attn_q.rows == 8192 && L->attn_k.rows == 512 && L->attn_q.cols == dim && L->attn_k.cols == dim) {
            qk_tot_b += (size_t)(L->attn_q.nbytes + L->attn_k.nbytes);
        }
        if (LT->indexer_k_proj.present && LT->indexer_q_proj.present &&
            L->indexer_k_proj.type == QWEN4_GGML_BF16 && L->indexer_q_proj.type == QWEN4_GGML_BF16 &&
            L->indexer_k_proj.rows == 128 && L->indexer_q_proj.rows == 512 &&
            L->indexer_k_proj.cols == dim && L->indexer_q_proj.cols == dim) {
            ikq_tot_b += (size_t)(L->indexer_k_proj.nbytes + L->indexer_q_proj.nbytes);
        }
    }
    if (qk_tot_b > 0) {
        if (pm_alloc_unset(qk_tot_b, &s->qsa_qk_buf) != PM_OK) {
            set_err_str(err, err_bytes, "pm_alloc qsa_qk_buf failed");
            return -1;
        }
        turbo_bytes += qk_tot_b;
        uint8_t *qk_dst = (uint8_t *)pm_contents(s->qsa_qk_buf);
        size_t cur_qk = 0;
        for (int il = 0; il < n_all; il++) {
            const Qwen4LayerTensors *LT = &s->gguf.layers[il];
            Q4LayerGpu *L = &s->layers[il];
            if (!(LT->attn_q.present && LT->attn_k.present &&
                  L->attn_q.type == L->attn_k.type &&
                  (L->attn_q.type == QWEN4_GGML_Q4_K || (q8_on && L->attn_q.type == QWEN4_GGML_Q8_0)) &&
                  L->attn_q.rows == 8192 && L->attn_k.rows == 512 && L->attn_q.cols == dim && L->attn_k.cols == dim)) {
                continue;
            }
            size_t qb = (size_t)L->attn_q.nbytes, kb = (size_t)L->attn_k.nbytes;
            memcpy(qk_dst + cur_qk, LT->attn_q.data, qb);
            memcpy(qk_dst + cur_qk + qb, LT->attn_k.data, kb);
            L->attn_qk_merged.buf = s->qsa_qk_buf;
            L->attn_qk_merged.byte_off = (int64_t)cur_qk;
            L->attn_qk_merged.nbytes = (int64_t)(qb + kb);
            L->attn_qk_merged.type = L->attn_q.type;
            L->attn_qk_merged.rows = 8704;
            L->attn_qk_merged.cols = dim;
            L->attn_qk_merged.present = 1;
            L->attn_q.buf = s->qsa_qk_buf;
            L->attn_q.byte_off = (int64_t)cur_qk;
            L->attn_k.buf = s->qsa_qk_buf;
            L->attn_k.byte_off = (int64_t)(cur_qk + qb);
            cur_qk += qb + kb;
        }
        pm_mark_readonly(s->qsa_qk_buf);
    }
    if (ikq_tot_b > 0) {
        if (pm_alloc_unset(ikq_tot_b, &s->qsa_ikq_buf) != PM_OK) {
            set_err_str(err, err_bytes, "pm_alloc qsa_ikq_buf failed");
            return -1;
        }
        turbo_bytes += ikq_tot_b;
        uint8_t *ikq_dst = (uint8_t *)pm_contents(s->qsa_ikq_buf);
        size_t cur_ikq = 0;
        for (int il = 0; il < n_all; il++) {
            const Qwen4LayerTensors *LT = &s->gguf.layers[il];
            Q4LayerGpu *L = &s->layers[il];
            if (!(LT->indexer_k_proj.present && LT->indexer_q_proj.present &&
                  L->indexer_k_proj.type == QWEN4_GGML_BF16 && L->indexer_q_proj.type == QWEN4_GGML_BF16 &&
                  L->indexer_k_proj.rows == 128 && L->indexer_q_proj.rows == 512 &&
                  L->indexer_k_proj.cols == dim && L->indexer_q_proj.cols == dim)) {
                continue;
            }
            size_t kb = (size_t)L->indexer_k_proj.nbytes, qb = (size_t)L->indexer_q_proj.nbytes;
            memcpy(ikq_dst + cur_ikq, LT->indexer_k_proj.data, kb);
            memcpy(ikq_dst + cur_ikq + kb, LT->indexer_q_proj.data, qb);
            L->indexer_kq_merged.buf = s->qsa_ikq_buf;
            L->indexer_kq_merged.byte_off = (int64_t)cur_ikq;
            L->indexer_kq_merged.nbytes = (int64_t)(kb + qb);
            L->indexer_kq_merged.type = QWEN4_GGML_BF16;
            L->indexer_kq_merged.rows = 640;
            L->indexer_kq_merged.cols = dim;
            L->indexer_kq_merged.present = 1;
            L->indexer_k_proj.buf = s->qsa_ikq_buf;
            L->indexer_k_proj.byte_off = (int64_t)cur_ikq;
            L->indexer_q_proj.buf = s->qsa_ikq_buf;
            L->indexer_q_proj.byte_off = (int64_t)(cur_ikq + kb);
            cur_ikq += kb + qb;
        }
        pm_mark_readonly(s->qsa_ikq_buf);
    }

    /* 2. GPU BF16 -> Q8S Hyper-Connection Quantization (`QWEN4_HC_Q8=0` opts out to exact BF16) */
    const char *hc_env = getenv("QWEN4_HC_Q8");
    int hc_q8_on = (!s->m5_selftest_failed && (!hc_env || atoi(hc_env) != 0));
    s->m5_mode = (can_repack_s4 && s->m5_tensorops_ok && !getenv("QWEN4_NO_M5")) ? 1 : 0;
    Q4GpuWeight *hc_list[768];
    int n_hc = 0, n_hc_only = 0;
    if (hc_q8_on && !s->m5_mode) {
        push_hc_weight_if_bf16(&s->w_output_hc_down, hc_list, &n_hc, 768);
        push_hc_weight_if_bf16(&s->w_output_hc_up, hc_list, &n_hc, 768);
        for (int il = 0; il < n_all; il++) {
            Q4LayerGpu *L = &s->layers[il];
            push_hc_weight_if_bf16(&L->hc_attn_down_inject, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->hc_attn_down, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->hc_attn_up, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->hc_ffn_down_inject, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->hc_ffn_down, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->hc_ffn_up, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->nextn_hc_head_down, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->nextn_hc_head_up, hc_list, &n_hc, 768);
        }
        n_hc_only = n_hc;
        for (int il = 0; il < n_all; il++) {
            Q4LayerGpu *L = &s->layers[il];
            push_hc_weight_if_bf16(&L->ffn_gate_inp_merged, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->ssm_beta_alpha, hc_list, &n_hc, 768);
            push_hc_weight_if_bf16(&L->indexer_kq_merged, hc_list, &n_hc, 768);
        }
    }

    int64_t tot_hc_blks = 0;
    for (int i = 0; i < n_hc; i++) {
        tot_hc_blks += (int64_t)hc_list[i]->rows * (hc_list[i]->cols / 32);
    }
    if (tot_hc_blks > 0) {
        size_t qs_b = (size_t)tot_hc_blks * 32u;
        size_t ds_b = (size_t)tot_hc_blks * 2u;
        if (pm_alloc_unset(qs_b, &s->hc_q8s_qs_buf) != PM_OK ||
            pm_alloc_unset(ds_b, &s->hc_q8s_ds_buf) != PM_OK) {
            set_err_str(err, err_bytes, "pm_alloc hc_q8s buffers failed");
            return -1;
        }
        turbo_bytes += qs_b + ds_b;
    }

    /* 3. Dynamic 40,960-row SLC-friendly Q8S/Q8S4 Draft LM Head (`QWEN4_DVOCAB=0` opts out to full 248K output.weight) */
    const char *dv_env = getenv("QWEN4_DVOCAB");
    int dv_on = s->dflash_ready ? 1 : (!dv_env || atoi(dv_env) != 0);
    const int V = (int)s->gguf.hp.n_vocab;
    if (dv_on && s->w_output.present && (dim & 255) == 0 && V > QWEN4_DVOCAB_SIZE) {
        s->dvocab_rev = (int32_t *)malloc((size_t)V * sizeof(int32_t));
        if (!s->dvocab_rev || pm_alloc_unset((size_t)QWEN4_DVOCAB_SIZE * 4u, &s->dvocab_ids_buf) != PM_OK) {
            set_err_str(err, err_bytes, "dvocab alloc failed");
            return -1;
        }
        for (int v = 0; v < V; v++) s->dvocab_rev[v] = -1;
        uint32_t *dv_ids = (uint32_t *)pm_contents(s->dvocab_ids_buf);

        if (V == 248320 && QWEN4_DVOCAB_SIZE == QWEN4_ATIF_DVOCAB_ROWS) {
            coax_t_Q4DraftVocabView dv_view = {
                .rows             = QWEN4_ATIF_DVOCAB_ROWS,
                .model_vocab_size = V,
                .max_draft_rows   = 49152,
                .bytes_per_row    = (int64_t)(dim + (dim / 16)),
                .id_table_len     = QWEN4_ATIF_DVOCAB_ROWS,
                .canary_mask      = QWEN4_ATIF_DVOCAB_CANARY_MASK,
                .coverage_bps     = QWEN4_ATIF_DVOCAB_COVERAGE_BPS
            };
            coax_rv_u32 dv_slice = { k_qwen4_atif_dvocab_ids, QWEN4_ATIF_DVOCAB_ROWS };
            if (q4_admit_draft_vocab(dv_view, dv_slice) != COAX_Q4VocabRoleStatus_ok) {
                set_err_str(err, err_bytes, "SYB-03 q4_admit_draft_vocab rejected ATIF dvocab table");
                return -1;
            }
            memcpy(dv_ids, k_qwen4_atif_dvocab_ids, (size_t)QWEN4_ATIF_DVOCAB_ROWS * sizeof(uint32_t));
            for (int i = 0; i < QWEN4_ATIF_DVOCAB_ROWS; i++) {
                s->dvocab_rev[dv_ids[i]] = i;
            }
        } else {
            uint8_t *picked = (uint8_t *)calloc((size_t)V, 1u);
            if (!picked) {
                set_err_str(err, err_bytes, "dvocab picked alloc failed");
                return -1;
            }
            int sel = 0;
            int base_lim = (int)s->tok.num_base_tokens;
            if (base_lim > V) base_lim = V;
            for (int v = base_lim; v < V && sel < QWEN4_DVOCAB_SIZE; v++) {
                picked[v] = 1;
                sel++;
            }
            for (int v = 0; v < 256 && v < base_lim && sel < QWEN4_DVOCAB_SIZE; v++) {
                if (!picked[v]) { picked[v] = 1; sel++; }
            }
            for (int v = 256; v < base_lim && sel < QWEN4_DVOCAB_SIZE; v++) {
                const uint8_t *raw = s->tok.arena + s->tok.tok_off[v];
                size_t len = s->tok.tok_len[v];
                if (is_dvocab_priority_token(raw, len)) {
                    picked[v] = 1;
                    sel++;
                }
            }
            for (int v = 256; v < base_lim && sel < QWEN4_DVOCAB_SIZE; v++) {
                if (!picked[v]) { picked[v] = 1; sel++; }
            }
            int out_idx = 0;
            for (int v = 0; v < V && out_idx < QWEN4_DVOCAB_SIZE; v++) {
                if (picked[v]) {
                    dv_ids[out_idx] = (uint32_t)v;
                    s->dvocab_rev[v] = out_idx;
                    out_idx++;
                }
            }
            free(picked);
        }
        pm_mark_readonly(s->dvocab_ids_buf);

        int64_t dv_blks = (int64_t)QWEN4_DVOCAB_SIZE * (dim / 32);
        size_t dv_qs_b = (size_t)dv_blks * 32u;
        size_t dv_ds_b = (size_t)dv_blks * 2u;
        if (pm_alloc_unset(dv_qs_b, &s->mtp_dvocab_qs_buf) != PM_OK ||
            pm_alloc_unset(dv_ds_b, &s->mtp_dvocab_ds_buf) != PM_OK) {
            set_err_str(err, err_bytes, "pm_alloc mtp_dvocab buffers failed");
            return -1;
        }
        turbo_bytes += (size_t)QWEN4_DVOCAB_SIZE * 4u + dv_qs_b + dv_ds_b;
        s->mtp_dvocab_ready = 1;
    }

    /* 4. Planar Q4S4 (`37 x uint4`), Q6S4 (`53 x uint4`) & Q8S4 (`68 x uint4`) GPU Repack + Raw GGUF Eviction */
    const char *q4_env = getenv("QWEN4_Q4S4");
    const int q4_on = can_repack_s4 && (!q4_env || atoi(q4_env) != 0);
    const char *q6_env = getenv("QWEN4_Q6S4");
    const int q6_on = can_repack_s4 && (!q6_env || atoi(q6_env) != 0);
    const char *q6m_env = getenv("QWEN4_Q6S4_MOE");
    const int q6_moe_on = q6_on && (!q6m_env || atoi(q6m_env) != 0);

    Q4GpuWeight *q6_dense_list[256];
    Q4GpuWeight *q6_moe_list[64];
    Q4GpuWeight *q4_list[768];
    uint8_t      q4_is_moe[768];
    Q4GpuWeight *q8_list[768];
    int n_q6_dense = 0, n_q6_moe = 0, n_q4 = 0, n_q8 = 0;

    int n_q8_trunk_layers = 0;
    for (int il = 0; il < (int)s->gguf.hp.n_layer && il < n_all; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        if ((L->attn_qkv_gate.present && L->attn_qkv_gate.type == QWEN4_GGML_Q8_0) ||
            (L->ssm_out.present && L->ssm_out.type == QWEN4_GGML_Q8_0) ||
            (L->attn_qk_merged.present && L->attn_qk_merged.type == QWEN4_GGML_Q8_0) ||
            (L->attn_q.present && L->attn_q.type == QWEN4_GGML_Q8_0) ||
            (L->attn_v.present && L->attn_v.type == QWEN4_GGML_Q8_0) ||
            (L->attn_output.present && L->attn_output.type == QWEN4_GGML_Q8_0)) {
            n_q8_trunk_layers++;
        }
    }

    if (s->m5_mode) {
        if (init_m5_turbo_weights(s, &turbo_bytes, hc_q8_on, q8_on, n_q8_trunk_layers, err, err_bytes) != 0) {
            return -1;
        }
        if (!s->qsa_qk_buf && turbo_bytes >= qk_tot_b) turbo_bytes -= qk_tot_b;
        if (!s->qsa_ikq_buf && turbo_bytes >= ikq_tot_b) turbo_bytes -= ikq_tot_b;
        if (!s->router_bf16_buf && n_rt > 0) {
            size_t rtb = (size_t)n_rt * (((257u * 2048u * sizeof(uint16_t)) + 15u) & ~(size_t)15u);
            if (turbo_bytes >= rtb) turbo_bytes -= rtb;
        }
        goto m5_evict_tmp;
    }

    if (q8_on) {
        #define ROUTE_Q8_TRUNK(wp, keep_q8) do { \
            if ((keep_q8) || !q4_on) { \
                push_q8_0_weight_if_aligned((wp), q8_list, &n_q8, 768); \
            } else { \
                int _b4 = n_q4; \
                push_q8_0_weight_if_aligned((wp), q4_list, &n_q4, 768); \
                if (n_q4 > _b4) q4_is_moe[_b4] = 0; \
            } \
        } while (0)
        push_q8_0_weight_if_aligned(&s->w_output, q8_list, &n_q8, 768);
        for (int il = 0; il < n_all; il++) {
            Q4LayerGpu *L = &s->layers[il];
            const int is_trunk = (il < (int)s->gguf.hp.n_layer);
            const int keep_q8 = (!is_trunk) || q4_trunk_q8_keep_lossless(s, il, n_q8_trunk_layers);
            ROUTE_Q8_TRUNK(&L->attn_qkv_gate, keep_q8);
            ROUTE_Q8_TRUNK(&L->attn_qkv, keep_q8);
            ROUTE_Q8_TRUNK(&L->attn_gate, keep_q8);
            ROUTE_Q8_TRUNK(&L->ssm_out, keep_q8);
            if (L->attn_qk_merged.present && L->attn_qk_merged.type == QWEN4_GGML_Q8_0) {
                ROUTE_Q8_TRUNK(&L->attn_qk_merged, keep_q8);
            } else {
                ROUTE_Q8_TRUNK(&L->attn_q, keep_q8);
                ROUTE_Q8_TRUNK(&L->attn_k, keep_q8);
            }
            ROUTE_Q8_TRUNK(&L->attn_v, keep_q8);
            ROUTE_Q8_TRUNK(&L->attn_output, keep_q8);
            push_q8_0_weight_if_aligned(&L->ple_key, q8_list, &n_q8, 768);
            push_q8_0_weight_if_aligned(&L->ple_value, q8_list, &n_q8, 768);
            push_q8_0_weight_if_aligned(&L->ffn_gate_shexp, q8_list, &n_q8, 768);
            push_q8_0_weight_if_aligned(&L->ffn_up_shexp, q8_list, &n_q8, 768);
            push_q8_0_weight_if_aligned(&L->ffn_down_shexp, q8_list, &n_q8, 768);
            push_q8_0_weight_if_aligned(&L->nextn_eh_proj, q8_list, &n_q8, 768);
        }
        #undef ROUTE_Q8_TRUNK
    }

    const int q4_out_q6k = (q4_on && !getenv("QWEN4_KEEP_OUTPUT_Q6"));
    if (q6_on) {
        if (!q4_out_q6k) {
            push_q6k_weight_if_aligned(&s->w_output, q6_dense_list, &n_q6_dense, 256);
        }
        for (int il = 0; il < n_all; il++) {
            Q4LayerGpu *L = &s->layers[il];
            push_q6k_weight_if_aligned(&L->attn_qkv_gate, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_qkv, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_gate, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ssm_out, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_q, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_k, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_v, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->attn_output, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ple_key, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ple_value, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ffn_gate_shexp, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ffn_up_shexp, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->ffn_down_shexp, q6_dense_list, &n_q6_dense, 256);
            push_q6k_weight_if_aligned(&L->nextn_eh_proj, q6_dense_list, &n_q6_dense, 256);
            if (q6_moe_on && L->ffn_down_exps.present && L->ffn_down_exps.buf &&
                L->ffn_down_exps.type == QWEN4_GGML_Q6_K &&
                (L->ffn_down_exps.cols & 255) == 0 && (L->ffn_down_exps.rows & 3) == 0 &&
                (L->ffn_down_exps.byte_off & 1) == 0 && n_q6_moe < 64) {
                q6_moe_list[n_q6_moe++] = &L->ffn_down_exps;
            }
        }
    }

    if (q4_on) {
        #define PUSH_Q4(wp, moe_flag) do { \
            int _before = n_q4; \
            push_q4k_weight_if_aligned((wp), q4_list, &n_q4, 768); \
            if (n_q4 > _before) q4_is_moe[_before] = (uint8_t)(moe_flag); \
        } while (0)
        if (q4_out_q6k && s->w_output.present && s->w_output.buf &&
            s->w_output.type == QWEN4_GGML_Q6_K && (s->w_output.cols & 255) == 0 &&
            (s->w_output.byte_off & 1) == 0 && n_q4 < 768) {
            q4_is_moe[n_q4] = 0;
            q4_list[n_q4++] = &s->w_output;
        } else {
            PUSH_Q4(&s->w_output, 0);
        }
        for (int il = 0; il < n_all; il++) {
            Q4LayerGpu *L = &s->layers[il];
            PUSH_Q4(&L->attn_qkv_gate, 0);
            PUSH_Q4(&L->attn_qkv, 0);
            PUSH_Q4(&L->attn_gate, 0);
            PUSH_Q4(&L->ssm_out, 0);
            if (L->attn_qk_merged.present) {
                PUSH_Q4(&L->attn_qk_merged, 0);
            } else {
                PUSH_Q4(&L->attn_q, 0);
                PUSH_Q4(&L->attn_k, 0);
            }
            PUSH_Q4(&L->attn_v, 0);
            PUSH_Q4(&L->attn_output, 0);
            PUSH_Q4(&L->ple_key, 0);
            PUSH_Q4(&L->ple_value, 0);
            PUSH_Q4(&L->ffn_gate_shexp, 0);
            PUSH_Q4(&L->ffn_up_shexp, 0);
            PUSH_Q4(&L->ffn_down_shexp, 0);
            PUSH_Q4(&L->nextn_eh_proj, 0);
            PUSH_Q4(&L->ffn_gate_exps, 1);
            PUSH_Q4(&L->ffn_up_exps, 1);
            PUSH_Q4(&L->ffn_down_exps, 1);
        }
        #undef PUSH_Q4
    }

    const size_t max_slab = (s->dev_info.max_buffer_bytes > 0 && s->dev_info.max_buffer_bytes / 2 < (2ULL << 30))
                          ? (s->dev_info.max_buffer_bytes / 2) : (size_t)(2ULL << 30);
    const int n_exp = (int)s->gguf.hp.n_expert;

    int64_t tot_q6_dense_tiles = 0;
    for (int i = 0; i < n_q6_dense; i++) {
        tot_q6_dense_tiles += (int64_t)((q6_dense_list[i]->rows + 3) / 4) * (q6_dense_list[i]->cols / 256);
    }
    if (tot_q6_dense_tiles > 0) {
        size_t sz = (size_t)tot_q6_dense_tiles * 848u;
        if (pm_alloc_unset(sz, &s->q6s4_dense_buf) != PM_OK) {
            tot_q6_dense_tiles = 0;
            n_q6_dense = 0;
        } else {
            turbo_bytes += sz;
        }
    }

    for (int i = 0; i < n_q6_moe; ) {
        size_t slab_sz = 0;
        int j = i;
        while (j < n_q6_moe) {
            int64_t tr = (int64_t)n_exp * q6_moe_list[j]->rows;
            size_t b_req = (size_t)((tr / 4) * (q6_moe_list[j]->cols / 256)) * 848u;
            if (j > i && slab_sz + b_req > max_slab) break;
            slab_sz += b_req;
            j++;
        }
        PmBuffer abuf = NULL;
        if (s->n_q6s4_arenas >= 16 || pm_alloc_unset(slab_sz, &abuf) != PM_OK) {
            n_q6_moe = i;
            break;
        }
        s->q6s4_arenas[s->n_q6s4_arenas++] = abuf;
        turbo_bytes += slab_sz;
        size_t off_s = 0;
        for (int k = i; k < j; k++) {
            int64_t tr = (int64_t)n_exp * q6_moe_list[k]->rows;
            size_t b_req = (size_t)((tr / 4) * (q6_moe_list[k]->cols / 256)) * 848u;
            q6_moe_list[k]->q6s4_buf = abuf;
            q6_moe_list[k]->q6s4_byte_off = (int64_t)off_s;
            q6_moe_list[k]->q6s4_nbytes = (int64_t)b_req;
            off_s += b_req;
        }
        i = j;
    }

    for (int i = 0; i < n_q4; ) {
        size_t slab_sz = 0;
        int j = i;
        while (j < n_q4) {
            int64_t tr = q4_is_moe[j] ? ((int64_t)n_exp * q4_list[j]->rows) : (int64_t)q4_list[j]->rows;
            size_t b_req = (size_t)(((tr + 3) / 4) * (q4_list[j]->cols / 256)) * 592u;
            if (j > i && slab_sz + b_req > max_slab) break;
            slab_sz += b_req;
            j++;
        }
        PmBuffer abuf = NULL;
        if (s->n_q4s4_arenas >= 32 || pm_alloc_unset(slab_sz, &abuf) != PM_OK) {
            n_q4 = i;
            break;
        }
        s->q4s4_arenas[s->n_q4s4_arenas++] = abuf;
        turbo_bytes += slab_sz;
        size_t off_s = 0;
        for (int k = i; k < j; k++) {
            int64_t tr = q4_is_moe[k] ? ((int64_t)n_exp * q4_list[k]->rows) : (int64_t)q4_list[k]->rows;
            size_t b_req = (size_t)(((tr + 3) / 4) * (q4_list[k]->cols / 256)) * 592u;
            q4_list[k]->q4s4_buf = abuf;
            q4_list[k]->q4s4_byte_off = (int64_t)off_s;
            q4_list[k]->q4s4_nbytes = (int64_t)b_req;
            off_s += b_req;
        }
        i = j;
    }

    for (int i = 0; i < n_q8; ) {
        size_t qs_slab = 0, ds_slab = 0, s4_slab = 0;
        int j = i;
        while (j < n_q8) {
            int64_t nb = (int64_t)q8_list[j]->rows * (q8_list[j]->cols / 32);
            int64_t nt = ((int64_t)q8_list[j]->rows / 4) * (q8_list[j]->cols / 256);
            size_t qb_r = (size_t)nb * 32u;
            size_t db_r = (size_t)nb * 2u;
            size_t sb_r = (size_t)nt * 1088u;
            if (j > i && (qs_slab + qb_r > max_slab || s4_slab + sb_r > max_slab)) break;
            qs_slab += qb_r;
            ds_slab += db_r;
            s4_slab += sb_r;
            j++;
        }
        PmBuffer qs_a = NULL, ds_a = NULL, s4_a = NULL;
        if (s->n_q8_arenas >= 8 ||
            pm_alloc_unset(qs_slab, &qs_a) != PM_OK ||
            pm_alloc_unset(ds_slab, &ds_a) != PM_OK ||
            pm_alloc_unset(s4_slab, &s4_a) != PM_OK) {
            if (qs_a) pm_free(qs_a);
            if (ds_a) pm_free(ds_a);
            if (s4_a) pm_free(s4_a);
            n_q8 = i;
            break;
        }
        int ai = s->n_q8_arenas++;
        s->q8s_qs_arenas[ai] = qs_a;
        s->q8s_ds_arenas[ai] = ds_a;
        s->q8s4_arenas[ai]   = s4_a;
        turbo_bytes += qs_slab + ds_slab + s4_slab;

        uint8_t  *qs_dst = (uint8_t *)pm_contents(qs_a);
        uint16_t *ds_dst = (uint16_t *)pm_contents(ds_a);
        size_t q_off = 0, d_off = 0, s_off = 0;
        for (int k = i; k < j; k++) {
            Q4GpuWeight *w = q8_list[k];
            int64_t nb = (int64_t)w->rows * (w->cols / 32);
            int64_t nt = ((int64_t)w->rows / 4) * (w->cols / 256);
            const uint8_t *src = (const uint8_t *)pm_contents(w->buf) + w->byte_off;
            uint8_t  *wq = qs_dst + q_off;
            uint16_t *wd = (uint16_t *)((uint8_t *)ds_dst + d_off);
            for (int64_t b_idx = 0; b_idx < nb; b_idx++) {
                const uint8_t *sb = src + (size_t)b_idx * 34u;
                memcpy(&wd[b_idx], sb, 2u);
                memcpy(wq + (size_t)b_idx * 32u, sb + 2u, 32u);
            }
            w->buf = qs_a;
            w->byte_off = (int64_t)q_off;
            w->nbytes = nb * 32;
            w->ds_buf = ds_a;
            w->ds_byte_off = (int64_t)d_off;
            w->ds_nbytes = nb * 2;
            w->q8s4_buf = s4_a;
            w->q8s4_byte_off = (int64_t)s_off;
            w->q8s4_nbytes = nt * 1088;
            w->type = QWEN4_INTERNAL_Q8S;
            q_off += (size_t)nb * 32u;
            d_off += (size_t)nb * 2u;
            s_off += (size_t)nt * 1088u;
        }
        i = j;
    }

    if (tot_hc_blks > 0 || s->mtp_dvocab_ready || tot_q6_dense_tiles > 0 || n_q6_moe > 0 || n_q4 > 0 || n_q8 > 0) {
        pm_commit_residency();
        PmBatch qb = NULL;
        if (pm_begin(&qb) != PM_OK) {
            set_err_str(err, err_bytes, "pm_begin turbo quantize failed");
            return -1;
        }
        PmStatus st = PM_OK;
        int64_t blk_cur = 0;
        for (int i = 0; i < n_hc && st == PM_OK; i++) {
            Q4GpuWeight *w = hc_list[i];
            int64_t nb = (int64_t)w->rows * (w->cols / 32);
            PmArg args[4] = {
                arg_i(nb),
                arg_v32(w->buf, w->byte_off, w->nbytes / 4),
                arg_v32(s->hc_q8s_qs_buf, blk_cur * 32, nb * 8),
                arg_v16(s->hc_q8s_ds_buf, blk_cur * 2, nb)
            };
            st = pm_launch(qb, s->kernels[K_QUANT_BF16_Q8S], nb, 32, 128, args, 4);
            blk_cur += nb;
        }
        if (s->mtp_dvocab_ready && st == PM_OK) {
            int bpr = dim / 32;
            for (int r0 = 0; r0 < QWEN4_DVOCAB_SIZE && st == PM_OK; r0 += 16384) {
                int nr = (r0 + 16384 <= QWEN4_DVOCAB_SIZE) ? 16384 : (QWEN4_DVOCAB_SIZE - r0);
                int64_t items = (int64_t)nr * bpr;
                if (s->w_output.type == QWEN4_GGML_Q6_K) {
                    PmArg args[6] = {
                        arg_i(nr), arg_i(dim),
                        arg_v32(s->dvocab_ids_buf, (int64_t)r0 * 4, nr),
                        arg_v16(s->w_output.buf, s->w_output.byte_off, s->w_output.nbytes / 2),
                        arg_v32(s->mtp_dvocab_qs_buf, (int64_t)r0 * bpr * 32, items * 8),
                        arg_v16(s->mtp_dvocab_ds_buf, (int64_t)r0 * bpr * 2, items)
                    };
                    st = pm_launch(qb, s->kernels[K_QUANT_Q6K_ROWS_Q8S], items, 32, 128, args, 6);
                } else {
                    PmArg args[8] = {
                        arg_i(nr), arg_i(dim), arg_i(s->w_output.type),
                        arg_v32(s->dvocab_ids_buf, (int64_t)r0 * 4, nr),
                        arg_v16(s->w_output.buf, s->w_output.byte_off, s->w_output.nbytes / 2),
                        arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
                        arg_v32(s->mtp_dvocab_qs_buf, (int64_t)r0 * bpr * 32, items * 8),
                        arg_v16(s->mtp_dvocab_ds_buf, (int64_t)r0 * bpr * 2, items)
                    };
                    st = pm_launch(qb, s->kernels[K_QUANT_ANY_ROWS_Q8S], items, 32, 128, args, 8);
                }
            }
        }
        if (tot_q6_dense_tiles > 0 && st == PM_OK) {
            int64_t tcur = 0;
            for (int i = 0; i < n_q6_dense && st == PM_OK; i++) {
                Q4GpuWeight *w = q6_dense_list[i];
                int b256 = w->cols / 256;
                int64_t nt = (int64_t)((w->rows + 3) / 4) * b256;
                PmArg args[5] = {
                    arg_i(nt), arg_i(w->rows), arg_i(b256),
                    arg_v16(w->buf, w->byte_off, w->nbytes / 2),
                    arg_v32(s->q6s4_dense_buf, tcur * 848, nt * 212)
                };
                st = pm_launch(qb, s->kernels[K_REPACK_Q6S4], nt, 32, 128, args, 5);
                w->q6s4_buf = s->q6s4_dense_buf;
                w->q6s4_byte_off = tcur * 848;
                w->q6s4_nbytes = nt * 848;
                tcur += nt;
            }
        }
        if (n_q6_moe > 0 && st == PM_OK) {
            for (int i = 0; i < n_q6_moe && st == PM_OK; i++) {
                Q4GpuWeight *w = q6_moe_list[i];
                int b256 = w->cols / 256;
                int64_t tot_rows = (int64_t)n_exp * (int64_t)w->rows;
                int64_t nt = (tot_rows / 4) * b256;
                PmArg args[5] = {
                    arg_i(nt), arg_i(tot_rows), arg_i(b256),
                    arg_v16(w->buf, w->byte_off, w->nbytes / 2),
                    arg_v32(w->q6s4_buf, w->q6s4_byte_off, nt * 212)
                };
                st = pm_launch(qb, s->kernels[K_REPACK_Q6S4], nt, 32, 128, args, 5);
            }
        }
        double gs = 0.0;
        if (st != PM_OK || pm_wait(qb, &gs) != PM_OK) {
            if (qb && st != PM_OK) pm_abort(qb);
            set_err_str(err, err_bytes, "turbo GPU weight quantization failed: %s", pm_log());
            return -1;
        }

        for (int b0 = 0; b0 < n_q4; b0 += 32) {
            PmBatch rb = NULL;
            if (pm_begin(&rb) != PM_OK) {
                set_err_str(err, err_bytes, "pm_begin Q4S4 repack failed");
                return -1;
            }
            int b_end = (b0 + 32 <= n_q4) ? (b0 + 32) : n_q4;
            for (int i = b0; i < b_end && st == PM_OK; i++) {
                Q4GpuWeight *w = q4_list[i];
                int b256 = w->cols / 256;
                int64_t tot_rows = q4_is_moe[i] ? ((int64_t)n_exp * (int64_t)w->rows) : (int64_t)w->rows;
                int64_t nt = ((tot_rows + 3) / 4) * b256;
                PmArg args[5] = {
                    arg_i(nt), arg_i(tot_rows), arg_i(b256),
                    arg_v16(w->buf, w->byte_off, w->nbytes / 2),
                    arg_v32(w->q4s4_buf, w->q4s4_byte_off, nt * 148)
                };
                int rep_ki = (w->type == QWEN4_GGML_Q8_0) ? K_REPACK_Q8_0_Q4S4
                           : ((w->type == QWEN4_GGML_Q6_K) ? K_REPACK_Q6K_Q4S4 : K_REPACK_Q4S4);
                st = pm_launch(rb, s->kernels[rep_ki], nt, 32, 128, args, 5);
                if (w->type == QWEN4_GGML_Q8_0) w->type = QWEN4_GGML_Q4_S4;
            }
            if (st != PM_OK || pm_wait(rb, &gs) != PM_OK) {
                if (rb && st != PM_OK) pm_abort(rb);
                set_err_str(err, err_bytes, "Q4S4 GPU weight repack failed: %s", pm_log());
                return -1;
            }
        }
        if (tot_hc_blks > 0) {
            pm_mark_readonly(s->hc_q8s_qs_buf);
            pm_mark_readonly(s->hc_q8s_ds_buf);
            int64_t bc = 0;
            int64_t hc_s4_tiles = 0;
            int64_t hc_bc_offs[768];
            for (int i = 0; i < n_hc; i++) {
                Q4GpuWeight *w = hc_list[i];
                int64_t nb = (int64_t)w->rows * (w->cols / 32);
                hc_bc_offs[i] = bc;
                if (i < n_hc_only) {
                    w->buf = s->hc_q8s_qs_buf;
                    w->byte_off = bc * 32;
                    w->nbytes = nb * 32;
                    w->ds_buf = s->hc_q8s_ds_buf;
                    w->ds_byte_off = bc * 2;
                    w->ds_nbytes = nb * 2;
                    w->type = QWEN4_INTERNAL_Q8S;
                }
                bc += nb;
                if (q4_on && ((i < n_hc_only && w->cols == 256 && w->rows == 4 * dim) ||
                              ((i >= n_hc_only || w->cols == 4 * dim) && (w->cols & 255) == 0))) {
                    hc_s4_tiles += ((w->rows + 3) / 4) * (w->cols / 256);
                }
            }
            if (hc_s4_tiles > 0) {
                size_t s4_sz = (size_t)hc_s4_tiles * 1088u;
                if (pm_alloc_unset(s4_sz, &s->hc_q8s4_buf) != PM_OK) {
                    set_err_str(err, err_bytes, "pm_alloc hc_q8s4_buf failed");
                    return -1;
                }
                turbo_bytes += s4_sz;
                pm_commit_residency();
                PmBatch hb = NULL;
                if (pm_begin(&hb) != PM_OK) {
                    set_err_str(err, err_bytes, "pm_begin hc_q8s4 repack failed");
                    return -1;
                }
                int64_t tc = 0;
                for (int i = 0; i < n_hc && st == PM_OK; i++) {
                    Q4GpuWeight *w = hc_list[i];
                    int64_t nb = (int64_t)w->rows * (w->cols / 32);
                    int64_t b_off = hc_bc_offs[i];
                    if (i < n_hc_only && w->cols == 256 && w->rows == 4 * dim) {
                        PmArg au[4] = {
                            arg_i(dim),
                            arg_v32(s->hc_q8s_qs_buf, b_off * 32, nb * 8),
                            arg_v16(s->hc_q8s_ds_buf, b_off * 2, nb),
                            arg_v32(s->hc_q8s4_buf, tc * 1088, (int64_t)dim * 272)
                        };
                        st = pm_launch(hb, s->kernels[K_REPACK_Q8S_UP], (dim + 3) / 4, 32, 128, au, 4);
                        w->q8s4_buf = s->hc_q8s4_buf;
                        w->q8s4_byte_off = tc * 1088;
                        w->q8s4_nbytes = (int64_t)dim * 1088;
                        tc += dim;
                    } else if ((i >= n_hc_only || w->cols == 4 * dim) && (w->cols & 255) == 0) {
                        int b256 = w->cols / 256;
                        int64_t nt = ((w->rows + 3) / 4) * b256;
                        PmArg ad[6] = {
                            arg_i(nt), arg_i(w->rows), arg_i(b256),
                            arg_v32(s->hc_q8s_qs_buf, b_off * 32, nb * 8),
                            arg_v16(s->hc_q8s_ds_buf, b_off * 2, nb),
                            arg_v32(s->hc_q8s4_buf, tc * 1088, nt * 272)
                        };
                        st = pm_launch(hb, s->kernels[K_REPACK_Q8S_DN], nt, 32, 128, ad, 6);
                        w->q8s4_buf = s->hc_q8s4_buf;
                        w->q8s4_byte_off = tc * 1088;
                        w->q8s4_nbytes = nt * 1088;
                        tc += nt;
                    }
                }
                if (st != PM_OK || pm_wait(hb, &gs) != PM_OK) {
                    if (hb && st != PM_OK) pm_abort(hb);
                    set_err_str(err, err_bytes, "hc_q8s4 repack failed: %s", pm_log());
                    return -1;
                }
                pm_mark_readonly(s->hc_q8s4_buf);
            }
        }
        for (int b0 = 0; b0 < n_q8; b0 += 32) {
            PmBatch q8b = NULL;
            if (pm_begin(&q8b) != PM_OK) {
                set_err_str(err, err_bytes, "pm_begin Q8S4 repack failed");
                return -1;
            }
            int b_end = (b0 + 32 <= n_q8) ? (b0 + 32) : n_q8;
            for (int i = b0; i < b_end && st == PM_OK; i++) {
                Q4GpuWeight *w = q8_list[i];
                int b256 = w->cols / 256;
                int64_t nb = (int64_t)w->rows * (w->cols / 32);
                int64_t nt = ((int64_t)w->rows / 4) * b256;
                PmArg ad[6] = {
                    arg_i(nt), arg_i(w->rows), arg_i(b256),
                    arg_v32(w->buf, w->byte_off, nb * 8),
                    arg_v16(w->ds_buf, w->ds_byte_off, nb),
                    arg_v32(w->q8s4_buf, w->q8s4_byte_off, nt * 272)
                };
                st = pm_launch(q8b, s->kernels[K_REPACK_Q8S_DN], nt, 32, 128, ad, 6);
            }
            if (st != PM_OK || pm_wait(q8b, &gs) != PM_OK) {
                if (q8b && st != PM_OK) pm_abort(q8b);
                set_err_str(err, err_bytes, "Q8S4 GPU weight repack failed: %s", pm_log());
                return -1;
            }
        }
        if (s->mtp_dvocab_ready) {
            pm_mark_readonly(s->mtp_dvocab_qs_buf);
            pm_mark_readonly(s->mtp_dvocab_ds_buf);
            int64_t dv_blks = (int64_t)QWEN4_DVOCAB_SIZE * (dim / 32);
            s->w_mtp_dvocab.buf = s->mtp_dvocab_qs_buf;
            s->w_mtp_dvocab.byte_off = 0;
            s->w_mtp_dvocab.nbytes = dv_blks * 32;
            s->w_mtp_dvocab.ds_buf = s->mtp_dvocab_ds_buf;
            s->w_mtp_dvocab.ds_byte_off = 0;
            s->w_mtp_dvocab.ds_nbytes = dv_blks * 2;
            s->w_mtp_dvocab.type = QWEN4_INTERNAL_Q8S;
            s->w_mtp_dvocab.rows = QWEN4_DVOCAB_SIZE;
            s->w_mtp_dvocab.cols = dim;
            s->w_mtp_dvocab.present = 1;
            if (q4_on) {
                int b256 = dim / 256;
                int64_t dv_nt = ((int64_t)QWEN4_DVOCAB_SIZE / 4) * b256;
                size_t dv_s4_sz = (size_t)dv_nt * 1088u;
                if (pm_alloc_unset(dv_s4_sz, &s->dvocab_q8s4_buf) == PM_OK) {
                    turbo_bytes += dv_s4_sz;
                    pm_commit_residency();
                    PmBatch dvb = NULL;
                    if (pm_begin(&dvb) != PM_OK) {
                        set_err_str(err, err_bytes, "pm_begin dvocab_q8s4 repack failed");
                        return -1;
                    }
                    PmArg ad[6] = {
                        arg_i(dv_nt), arg_i(QWEN4_DVOCAB_SIZE), arg_i(b256),
                        arg_v32(s->mtp_dvocab_qs_buf, 0, dv_blks * 8),
                        arg_v16(s->mtp_dvocab_ds_buf, 0, dv_blks),
                        arg_v32(s->dvocab_q8s4_buf, 0, dv_nt * 272)
                    };
                    st = pm_launch(dvb, s->kernels[K_REPACK_Q8S_DN], dv_nt, 32, 128, ad, 6);
                    if (st != PM_OK || pm_wait(dvb, &gs) != PM_OK) {
                        if (dvb && st != PM_OK) pm_abort(dvb);
                        set_err_str(err, err_bytes, "dvocab_q8s4 repack failed: %s", pm_log());
                        return -1;
                    }
                    pm_mark_readonly(s->dvocab_q8s4_buf);
                    s->w_mtp_dvocab.q8s4_buf = s->dvocab_q8s4_buf;
                    s->w_mtp_dvocab.q8s4_byte_off = 0;
                    s->w_mtp_dvocab.q8s4_nbytes = dv_nt * 1088;
                }
            }
        }
        if (s->q6s4_dense_buf) pm_mark_readonly(s->q6s4_dense_buf);
        if (s->q6s4_moe_buf)   pm_mark_readonly(s->q6s4_moe_buf);
        for (int i = 0; i < s->n_q6s4_arenas; i++) pm_mark_readonly(s->q6s4_arenas[i]);
        for (int i = 0; i < s->n_q4s4_arenas; i++) pm_mark_readonly(s->q4s4_arenas[i]);
        for (int i = 0; i < s->n_q8_arenas; i++) {
            pm_mark_readonly(s->q8s_qs_arenas[i]);
            pm_mark_readonly(s->q8s_ds_arenas[i]);
            pm_mark_readonly(s->q8s4_arenas[i]);
        }
    }

    /* Slice `attn_q` / `attn_k` views into `attn_qk_merged` (`q4s4_buf` or `q8s4_buf`) and free `qsa_qk_buf`! */
    int qk_all_q4s4 = (s->qsa_qk_buf != NULL) ? 1 : 0;
    for (int il = 0; il < n_all; il++) {
        Q4LayerGpu *L = &s->layers[il];
        if (L->attn_qk_merged.present) {
            if (L->attn_qk_merged.q4s4_buf != NULL) {
                int64_t q_b = (int64_t)(8192 / 4) * (dim / 256) * 592;
                int64_t k_b = (int64_t)(512 / 4) * (dim / 256) * 592;
                L->attn_q.q4s4_buf = L->attn_qk_merged.q4s4_buf;
                L->attn_q.q4s4_byte_off = L->attn_qk_merged.q4s4_byte_off;
                L->attn_q.q4s4_nbytes = q_b;
                L->attn_k.q4s4_buf = L->attn_qk_merged.q4s4_buf;
                L->attn_k.q4s4_byte_off = L->attn_qk_merged.q4s4_byte_off + q_b;
                L->attn_k.q4s4_nbytes = k_b;
                L->attn_qk_merged.buf = NULL;
                L->attn_q.buf = NULL;
                L->attn_k.buf = NULL;
                if (L->attn_qk_merged.type == QWEN4_GGML_Q4_S4) {
                    L->attn_q.type = QWEN4_GGML_Q4_S4;
                    L->attn_k.type = QWEN4_GGML_Q4_S4;
                }
            } else if (L->attn_qk_merged.type == QWEN4_INTERNAL_Q8S && L->attn_qk_merged.q8s4_buf != NULL) {
                int64_t q_blks = 8192LL * (dim / 32);
                int64_t k_blks = 512LL * (dim / 32);
                int64_t q_s4 = (int64_t)(8192 / 4) * (dim / 256) * 1088;
                int64_t k_s4 = (int64_t)(512 / 4) * (dim / 256) * 1088;
                L->attn_q.buf = L->attn_qk_merged.buf;
                L->attn_q.byte_off = L->attn_qk_merged.byte_off;
                L->attn_q.nbytes = q_blks * 32;
                L->attn_q.ds_buf = L->attn_qk_merged.ds_buf;
                L->attn_q.ds_byte_off = L->attn_qk_merged.ds_byte_off;
                L->attn_q.ds_nbytes = q_blks * 2;
                L->attn_q.q8s4_buf = L->attn_qk_merged.q8s4_buf;
                L->attn_q.q8s4_byte_off = L->attn_qk_merged.q8s4_byte_off;
                L->attn_q.q8s4_nbytes = q_s4;
                L->attn_q.type = QWEN4_INTERNAL_Q8S;

                L->attn_k.buf = L->attn_qk_merged.buf;
                L->attn_k.byte_off = L->attn_qk_merged.byte_off + q_blks * 32;
                L->attn_k.nbytes = k_blks * 32;
                L->attn_k.ds_buf = L->attn_qk_merged.ds_buf;
                L->attn_k.ds_byte_off = L->attn_qk_merged.ds_byte_off + q_blks * 2;
                L->attn_k.ds_nbytes = k_blks * 2;
                L->attn_k.q8s4_buf = L->attn_qk_merged.q8s4_buf;
                L->attn_k.q8s4_byte_off = L->attn_qk_merged.q8s4_byte_off + q_s4;
                L->attn_k.q8s4_nbytes = k_s4;
                L->attn_k.type = QWEN4_INTERNAL_Q8S;
            } else {
                qk_all_q4s4 = 0;
            }
        }
    }
    if (qk_all_q4s4 && s->qsa_qk_buf) {
        pm_free(s->qsa_qk_buf);
        s->qsa_qk_buf = NULL;
        if (turbo_bytes >= qk_tot_b) turbo_bytes -= qk_tot_b;
    }

m5_evict_tmp:
    /* Evict temporary raw GGUF Metal wraps (`w_output`, `hc_*`, `Q4_K`/`Q6_K` trunk/shexp/MoE/NextN)
       and release non-shared mmap pages back to macOS (`vram_mib` stays ~20.2-20.6 GiB!) */
    clear_tmp_buf_if_repacked(s, &s->w_output);
    for (int il = 0; il < n_all; il++) {
        Q4LayerGpu *L = &s->layers[il];
        clear_tmp_buf_if_repacked(s, &L->attn_qkv_gate);
        clear_tmp_buf_if_repacked(s, &L->attn_qkv);
        clear_tmp_buf_if_repacked(s, &L->attn_gate);
        clear_tmp_buf_if_repacked(s, &L->ssm_out);
        clear_tmp_buf_if_repacked(s, &L->attn_q);
        clear_tmp_buf_if_repacked(s, &L->attn_k);
        clear_tmp_buf_if_repacked(s, &L->attn_v);
        clear_tmp_buf_if_repacked(s, &L->attn_output);
        clear_tmp_buf_if_repacked(s, &L->ple_key);
        clear_tmp_buf_if_repacked(s, &L->ple_value);
        clear_tmp_buf_if_repacked(s, &L->ffn_gate_exps);
        clear_tmp_buf_if_repacked(s, &L->ffn_up_exps);
        clear_tmp_buf_if_repacked(s, &L->ffn_down_exps);
        clear_tmp_buf_if_repacked(s, &L->ffn_gate_shexp);
        clear_tmp_buf_if_repacked(s, &L->ffn_up_shexp);
        clear_tmp_buf_if_repacked(s, &L->ffn_down_shexp);
        clear_tmp_buf_if_repacked(s, &L->nextn_eh_proj);
    }
    for (int i = 0; i < s->n_tmp_wraps; i++) {
        Q4WrappedRegion *tw = &s->tmp_wraps[i];
        if (tw->buf) { pm_free(tw->buf); tw->buf = NULL; }
        size_t m_lo = tw->page_lo, m_hi = tw->page_hi;
        for (int j = 0; j < s->n_wraps && m_lo < m_hi; j++) {
            const Q4WrappedRegion *pw = &s->wraps[j];
            if (pw->shard_idx != tw->shard_idx) continue;
            if (pw->page_lo <= m_lo && pw->page_hi > m_lo) m_lo = pw->page_hi;
            if (pw->page_lo < m_hi && pw->page_hi >= m_hi) m_hi = pw->page_lo;
        }
        if (m_hi > m_lo) {
            uint8_t *base = (tw->shard_idx >= 0) ? s->gguf.shards[tw->shard_idx].map : s->gguf.mtp_shard.map;
            (void)posix_madvise(base + m_lo, m_hi - m_lo, POSIX_MADV_DONTNEED);
        }
    }
    s->n_tmp_wraps = 0;

    s->trunk_q4s4_cnt = 0;
    s->trunk_q8s4_cnt = 0;
    s->trunk_active_bytes = 0;
    for (int il = 0; il < (int)s->gguf.hp.n_layer && il < n_all; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        const Q4GpuWeight *ws[6] = {
            &L->attn_qkv_gate, &L->ssm_out,
            L->attn_qk_merged.present ? &L->attn_qk_merged : &L->attn_q,
            L->attn_qk_merged.present ? NULL : &L->attn_k,
            &L->attn_v, &L->attn_output
        };
        for (int wi = 0; wi < 6; wi++) {
            const Q4GpuWeight *w = ws[wi];
            if (!w || !w->present) continue;
            if (w->type == QWEN4_INTERNAL_I4B) {
                s->trunk_q4s4_cnt++;
                s->trunk_active_bytes += w->nbytes + w->ds_nbytes + w->mn_nbytes;
            } else if (w->m5_was_q8_trunk == 2 && w->type == QWEN4_INTERNAL_Q8S) {
                s->trunk_q8s4_cnt++;
                s->trunk_active_bytes += w->nbytes + w->ds_nbytes;
            } else if (w->q4s4_buf != NULL) {
                s->trunk_q4s4_cnt++;
                s->trunk_active_bytes += w->q4s4_nbytes;
            } else if (w->q8s4_buf != NULL) {
                s->trunk_q8s4_cnt++;
                s->trunk_active_bytes += w->q8s4_nbytes;
            } else if (w->q6s4_buf != NULL) {
                s->trunk_active_bytes += w->q6s4_nbytes;
            } else {
                s->trunk_active_bytes += w->nbytes;
            }
        }
    }

    const char *mm_env = getenv("QWEN4_M4_VERIFY_MM");
    if (s->m5_selftest_failed) {
        s->use_m4_verify_mm = 0;
    } else if (mm_env && mm_env[0]) {
        s->use_m4_verify_mm = atoi(mm_env);
    } else {
        s->use_m4_verify_mm = s->m5_tensorops_ok ? 2 : 0;
    }
    const char *mmm_env = getenv("QWEN4_M4_MOE_MM_MIN");
    s->use_m4_moe_mm_min = (mmm_env && mmm_env[0]) ? atoi(mmm_env) : 5;
    if (s->use_m4_moe_mm_min < 2) s->use_m4_moe_mm_min = 2;
    const char *sf_env = getenv("QWEN4_SUFFIX_DRAFT");
    s->suffix_enabled = (!sf_env || atoi(sf_env) != 0) ? 1 : 0;
    const char *mp_env = getenv("QWEN4_SPEC_MIN_P");
    s->spec_min_p = (mp_env && mp_env[0]) ? (float)atof(mp_env) : 0.35f;
    if (s->spec_min_p < 0.0f) s->spec_min_p = 0.0f;
    if (s->spec_min_p > 0.99f) s->spec_min_p = 0.99f;

    if (out_turbo_bytes) *out_turbo_bytes = turbo_bytes;
    return 0;
}

static int quant_df_bf16_span(Qwen4Session *s, PmBuffer stage_buf, const uint16_t *src_bf16,
                              int64_t n_blks, int64_t dst_blk_off) {
    const int64_t max_stage_blks = 1048576LL; /* 64 MiB BF16 staging */
    int64_t done = 0;
    while (done < n_blks) {
        int64_t nb = (n_blks - done <= max_stage_blks) ? (n_blks - done) : max_stage_blks;
        memcpy(pm_contents(stage_buf), src_bf16 + done * 32, (size_t)nb * 64u);
        PmBatch b = NULL;
        if (pm_begin(&b) != PM_OK) return -1;
        PmArg args[4] = {
            arg_i(nb), arg_v32(stage_buf, 0, nb * 16),
            arg_v32(s->dflash_q8s_qs_buf, (dst_blk_off + done) * 32, nb * 8),
            arg_v16(s->dflash_q8s_ds_buf, (dst_blk_off + done) * 2, nb)
        };
        PmStatus st = pm_launch(b, s->kernels[K_QUANT_BF16_Q8S], nb, 32, 128, args, 4);
        double gs = 0.0;
        if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
            if (b && st != PM_OK) pm_abort(b);
            return -1;
        }
        done += nb;
    }
    return 0;
}

static int init_dflash_gpu_weights(Qwen4Session *s, uint64_t *out_w_bytes, uint64_t *out_rec_bytes,
                                   uint64_t *out_scr_bytes, char *err, size_t err_bytes) {
    if (!s->dflash_ready) return 0;
    const Qwen4DFlashCheckpoint *ck = &s->dflash_ck;
    const size_t V = (size_t)s->gguf.hp.n_vocab;
    const size_t qs_b = (size_t)DF_Q8S_TOTAL_BLKS * 32u;
    const size_t ds_b = (size_t)DF_Q8S_TOTAL_BLKS * 2u;
    const size_t bf_b = (size_t)DF_BF16_TOTAL_U16 * 2u;
    const size_t cb_b = V * 256u * sizeof(uint16_t);
    const size_t ring_b = 5u * 2048u * 256u * sizeof(uint16_t);

    if (pm_alloc_unset(qs_b, &s->dflash_q8s_qs_buf) != PM_OK ||
        pm_alloc_unset(ds_b, &s->dflash_q8s_ds_buf) != PM_OK ||
        pm_alloc(bf_b, &s->dflash_bf16_buf) != PM_OK ||
        pm_alloc_unset(cb_b, &s->dflash_pred_cb_buf) != PM_OK ||
        pm_alloc_unset(cb_b, &s->dflash_succ_cb_buf) != PM_OK ||
        pm_alloc(128u * sizeof(float), &s->dflash_inv_freq_buf) != PM_OK ||
        pm_alloc(ring_b, &s->dflash_k_ring_buf) != PM_OK ||
        pm_alloc(ring_b, &s->dflash_v_ring_buf) != PM_OK ||
        pm_alloc(512u * 64u * 32u, &s->dflash_supp_qs_buf) != PM_OK ||
        pm_alloc(512u * 64u * 2u, &s->dflash_supp_ds_buf) != PM_OK ||
        pm_alloc(512u * sizeof(int32_t), &s->dflash_supp_ids_buf) != PM_OK ||
        pm_alloc(16u * sizeof(int32_t), &s->dflash_ctrl_buf) != PM_OK ||
        pm_alloc(8u * sizeof(float), &s->dflash_udraw_buf) != PM_OK) {
        set_err_str(err, err_bytes, "pm_alloc DFlash2 weight/ring buffers failed");
        return -1;
    }

    uint16_t *bf_dst = (uint16_t *)pm_contents(s->dflash_bf16_buf);
    memcpy(bf_dst + DF_BF16_HNORM_OFF, ck->hidden_norm_weight, 2048u * 2u);
    memcpy(bf_dst + DF_BF16_NORM_OFF,  ck->norm_weight, 2048u * 2u);
    for (int l = 0; l < QWEN4_DFLASH_LAYERS; l++) {
        const Qwen4DFlashLayerTensors *L = &ck->layers[l];
        uint16_t *ln = bf_dst + DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE;
        memcpy(ln + 0,    L->input_layernorm,          2048u * 2u);
        memcpy(ln + 2048, L->post_attention_layernorm, 2048u * 2u);
        memcpy(ln + 4096, L->q_norm,                   128u * 2u);
        memcpy(ln + 4224, L->k_norm,                   128u * 2u);
        memcpy(bf_dst + DF_BF16_BASEK_OFF + (2 * l + 0) * 8192, L->attn_conv_base_kernel, 8192u * 2u);
        memcpy(bf_dst + DF_BF16_BASEK_OFF + (2 * l + 1) * 8192, L->mlp_conv_base_kernel,  8192u * 2u);
    }
    qwen4_dflash_dequant_embd_row_bf16(&s->gguf.tok_embd, ck->mask_token_id, bf_dst + DF_BF16_MASK_OFF);
    memcpy(bf_dst + DF_BF16_SELPROJ_OFF, ck->sel_hidden_proj, 256u * 2048u * 2u);
    memcpy(pm_contents(s->dflash_pred_cb_buf), ck->sel_pred_codebook, cb_b);
    memcpy(pm_contents(s->dflash_succ_cb_buf), ck->sel_succ_codebook, cb_b);
    qwen4_dflash_build_inv_freq(ck->rope_theta, (float *)pm_contents(s->dflash_inv_freq_buf));
    pm_mark_readonly(s->dflash_bf16_buf);
    pm_mark_readonly(s->dflash_pred_cb_buf);
    pm_mark_readonly(s->dflash_succ_cb_buf);
    pm_mark_readonly(s->dflash_inv_freq_buf);

    PmBuffer stage = NULL;
    if (pm_alloc_unset(64ULL << 20, &stage) != PM_OK) {
        set_err_str(err, err_bytes, "pm_alloc DFlash2 staging failed");
        return -1;
    }
    int qrc = quant_df_bf16_span(s, stage, ck->fc_weight, DF_Q8S_FC_BLKS, 0);
    for (int l = 0; l < QWEN4_DFLASH_LAYERS && qrc == 0; l++) {
        const Qwen4DFlashLayerTensors *L = &ck->layers[l];
        int64_t lb = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE;
        qrc |= quant_df_bf16_span(s, stage, L->attn_conv_proj, 32768,  lb + DF_Q8S_AC_OFF);
        qrc |= quant_df_bf16_span(s, stage, L->q_proj,         131072, lb + DF_Q8S_QKV_OFF);
        qrc |= quant_df_bf16_span(s, stage, L->k_proj,         16384,  lb + DF_Q8S_QKV_OFF + 131072);
        qrc |= quant_df_bf16_span(s, stage, L->v_proj,         16384,  lb + DF_Q8S_QKV_OFF + 147456);
        qrc |= quant_df_bf16_span(s, stage, L->o_proj,         131072, lb + DF_Q8S_O_OFF);
        qrc |= quant_df_bf16_span(s, stage, L->mlp_conv_proj,  32768,  lb + DF_Q8S_MC_OFF);
        qrc |= quant_df_bf16_span(s, stage, L->gate_proj,      393216, lb + DF_Q8S_GU_OFF);
        qrc |= quant_df_bf16_span(s, stage, L->up_proj,        393216, lb + DF_Q8S_GU_OFF + 393216);
        qrc |= quant_df_bf16_span(s, stage, L->down_proj,      393216, lb + DF_Q8S_DN_OFF);
    }
    pm_free(stage);
    qwen4_dflash_close(&s->dflash_ck);
    if (qrc != 0) {
        set_err_str(err, err_bytes, "DFlash2 BF16->Q8S GPU quantization failed");
        return -1;
    }
    pm_mark_readonly(s->dflash_q8s_qs_buf);
    pm_mark_readonly(s->dflash_q8s_ds_buf);

    uint64_t df_scr = 0;
    #define DF_SCR(f, sz) do { size_t _z = (sz); if (pm_alloc_unset(_z, &(f)) != PM_OK) { set_err_str(err, err_bytes, "DFlash2 scratch alloc failed"); return -1; } df_scr += _z; } while (0)
    DF_SCR(s->dflash_feat_buf,       2048u * 10240u * 2u);
    DF_SCR(s->dflash_ctx_buf,        2048u * 2048u * 2u);
    DF_SCR(s->dflash_x_buf,          8u * 2048u * 2u);
    DF_SCR(s->dflash_n_buf,          8u * 2048u * 2u);
    DF_SCR(s->dflash_y_buf,          8u * 2048u * 2u);
    DF_SCR(s->dflash_cproj_buf,      8u * 512u * 4u);
    DF_SCR(s->dflash_f32_scr,        2048u * 2048u * 4u);
    DF_SCR(s->dflash_mlp_h_buf,      8u * 6144u * 2u);
    DF_SCR(s->dflash_q_buf,          8u * 2048u * 2u);
    DF_SCR(s->dflash_k_buf,          8u * 256u * 2u);
    DF_SCR(s->dflash_v_buf,          8u * 256u * 2u);
    DF_SCR(s->dflash_swa_ws_buf,     32u * 128u * 132u * 4u);
    DF_SCR(s->dflash_logits_buf,     7u * QWEN4_DVOCAB_SIZE * 4u);
    DF_SCR(s->dflash_supp_lg_buf,    7u * 512u * 4u);
    DF_SCR(s->dflash_s1_vals_buf,    7u * 512u * 4u);
    DF_SCR(s->dflash_s1_ids_buf,     7u * 512u * 4u);
    DF_SCR(s->dflash_tk_vals_buf,    7u * 16u * 4u);
    DF_SCR(s->dflash_tk_ids_buf,     7u * 16u * 4u);
    DF_SCR(s->dflash_gproj_buf,      7u * 256u * 4u);
    DF_SCR(s->dflash_drafts_buf,     8u * 4u);
    DF_SCR(s->dflash_vbatch_buf,     8u * 4u);
    DF_SCR(s->dflash_dist_ids_buf,   7u * 16u * 4u);
    DF_SCR(s->dflash_dist_probs_buf, 7u * 16u * 4u);
    #undef DF_SCR

    s->dflash_in_dv      = (uint8_t *)calloc(V, 1u);
    s->dflash_supp_stamp = (uint32_t *)calloc(V, sizeof(uint32_t));
    if (!s->dflash_in_dv || !s->dflash_supp_stamp || !s->dvocab_rev) {
        set_err_str(err, err_bytes, "DFlash2 host supplement alloc failed");
        return -1;
    }
    for (size_t v = 0; v < V; v++) s->dflash_in_dv[v] = (s->dvocab_rev[v] >= 0) ? 1u : 0u;
    dflash_reset_supplement(s);

    if (out_w_bytes)   *out_w_bytes   = qs_b + ds_b + bf_b + 2ULL * cb_b + 512u + 512u * 64u * 34u + 2048u;
    if (out_rec_bytes) *out_rec_bytes = 2ULL * ring_b;
    if (out_scr_bytes) *out_scr_bytes = df_scr + 64u;
    return 0;
}

/* ---- Session Lifecycle ---- */

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    if (!opts || !opts->gguf_path || !opts->kernel_path || !out) {
        set_err_str(err, err_bytes, "qwen4_session_open: invalid NULL options");
        return -1;
    }
    *out = NULL;

    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(Qwen4Session));
    if (!s) {
        set_err_str(err, err_bytes, "out of host memory");
        return -1;
    }
    s->ple_prev[0] = -1;
    s->ple_prev[1] = -1;
    s->hybrid_ckpt_level = 2;
    for (int i = 0; i < QWEN4_MAX_LAYERS; i++) s->dflash_tap_slot[i] = -1;

    emit_startup_status("Opening Metal GPU…", "Initializing Apple Silicon Metal 4 device");
    if (pm_open(&s->dev_info) != PM_OK) {
        set_err_str(err, err_bytes, "Metal device open failed: %s", pm_log());
        qwen4_session_close(s);
        return -1;
    }
    s->is_m3_ultra = (strstr(s->dev_info.name, "M3 Ultra") != NULL) ? 1 : 0;
    {
        PmM5SelfTestReport m5_rep;
        (void)pm_m5_tensorops_selftest(&m5_rep, 0);
        s->m5_tensorops_ok = m5_rep.verified ? 1 : 0;
        s->m5_selftest_failed = (m5_rep.supported && !m5_rep.verified) ? 1 : 0;
        if (s->m5_selftest_failed) {
            fprintf(stderr, "[psionic-qwen4] %s\n", pm_log());
        }
    }

    emit_startup_status("Loading Qwen4 weights…", "%s · mapping GGUF shards & PLE table",
                        s->dev_info.name[0] ? s->dev_info.name : "Metal 4");
    char gerr[512] = {0};
    if (qwen4_gguf_open(opts->gguf_path, &s->gguf, gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
        set_err_str(err, err_bytes, "qwen4_gguf_open failed: %s", gerr);
        qwen4_session_close(s);
        return -1;
    }

    if ((opts->mtp_path && opts->mtp_path[0]) || (opts->mmproj_path && opts->mmproj_path[0])) {
        emit_startup_status("Loading MTP & vision…", "Attaching speculative head and vision encoder");
    }
    if (opts->mtp_path && opts->mtp_path[0]) {
        if (qwen4_gguf_attach_mtp(&s->gguf, opts->mtp_path, 0, gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
            set_err_str(err, err_bytes, "qwen4_gguf_attach_mtp failed: %s", gerr);
            qwen4_session_close(s);
            return -1;
        }
    }

    if (opts->mmproj_path && opts->mmproj_path[0]) {
        if (qwen4_gguf_attach_mmproj(&s->gguf, opts->mmproj_path, 0, gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
            set_err_str(err, err_bytes, "qwen4_gguf_attach_mmproj failed: %s", gerr);
            qwen4_session_close(s);
            return -1;
        }
        if (qwen4_vision_init(&s->gguf.mmproj, &s->vision, gerr, sizeof(gerr)) != QWEN4_VISION_OK) {
            set_err_str(err, err_bytes, "qwen4_vision_init failed: %s", gerr);
            qwen4_session_close(s);
            return -1;
        }
        s->vision_ready = 1;
    }

    if (qwen4_tokenizer_load_gguf_mem(&s->tok, s->gguf.shards[0].map, s->gguf.shards[0].file_size,
                                      gerr, sizeof(gerr)) != QWEN4_OK) {
        set_err_str(err, err_bytes, "qwen4_tokenizer_load_gguf_mem failed: %s", gerr);
        qwen4_session_close(s);
        return -1;
    }
    {
        const char *dv_lm_env = getenv("QWEN4_DVOCAB_LMHEAD");
        int dv_lm_flag = (dv_lm_env && dv_lm_env[0]) ? atoi(dv_lm_env) : 0;
        coax_t_Q4TargetVocabView tv_view = {
            .rows                = (int64_t)s->gguf.hp.n_vocab,
            .model_vocab_size    = (int64_t)s->gguf.hp.n_vocab,
            .is_truncated_dvocab = false,
            .env_dvocab_lmhead   = dv_lm_flag
        };
        if (q4_admit_target_vocab(tv_view) != COAX_Q4VocabRoleStatus_ok) {
            set_err_str(err, err_bytes,
                        "SYB-03 refused truncated target LM head (QWEN4_DVOCAB_LMHEAD=%d; DraftVocabHead is restricted strictly to DFlash2/MTP proposals)",
                        dv_lm_flag);
            qwen4_session_close(s);
            return -1;
        }
    }

    uint64_t host_ram = query_host_ram_bytes();
    int rec_ctx = (host_ram >= 96ULL * 1024ULL * 1024ULL * 1024ULL) ? 65536 : 32768;
    s->max_ctx = (opts->max_ctx > 0) ? opts->max_ctx : rec_ctx;
    if (s->max_ctx > (int)s->gguf.hp.context_length) s->max_ctx = (int)s->gguf.hp.context_length;
    if (s->max_ctx < 64) s->max_ctx = 64;
    s->max_blocks = (s->max_ctx + 3) / 4 + 4;
    s->disable_qsa = opts->disable_qsa ? 1 : 0;
    s->layer_start = (opts->layer_start > 0) ? opts->layer_start : 0;
    s->layer_end   = (opts->layer_end > 0) ? opts->layer_end : (int)s->gguf.hp.n_layer;
    if (s->layer_start < 0 || s->layer_start >= s->layer_end || s->layer_end > (int)s->gguf.hp.n_layer) {
        set_err_str(err, err_bytes, "invalid Mode S2 layer slice [%d, %d) for n_layer=%d",
                    s->layer_start, s->layer_end, (int)s->gguf.hp.n_layer);
        qwen4_session_close(s);
        return -1;
    }
    const int is_partial_stage = (s->layer_start > 0 || s->layer_end < (int)s->gguf.hp.n_layer) ? 1 : 0;
    if (is_partial_stage) {
        s->gguf.hp.n_layer_nextn = 0;
        s->gguf.hp.n_layer_all   = s->gguf.hp.n_layer;
    }
    {
        const int def_chunk = (host_ram >= (64ULL << 30) && s->dev_info.working_set_bytes >= (48ULL << 30))
                            ? QWEN4_PREFILL_CHUNK : 2048;
        const char *pc_env = getenv("QWEN4_PREFILL_CHUNK");
        if (pc_env && atoi(pc_env) >= 64) {
            int pc = (atoi(pc_env) + 63) & ~63;
            if (pc > QWEN4_PREFILL_CHUNK) pc = QWEN4_PREFILL_CHUNK;
            s->prefill_chunk = pc;
        } else if (s->max_ctx < def_chunk) {
            int pc = (s->max_ctx + 63) & ~63;
            if (pc < 64) pc = 64;
            if (pc > def_chunk) pc = def_chunk;
            s->prefill_chunk = pc;
        } else {
            s->prefill_chunk = def_chunk;
        }
    }

    char df_dir[1024] = {0};
    int df_dis = is_partial_stage || opts->no_dflash || (opts->mtp_path && opts->mtp_path[0]);
    if (opts->dflash_dir && opts->dflash_dir[0] && opts->no_dflash) {
        set_err_str(err, err_bytes, "--dflash-dir and --no-dflash cannot both be set");
        qwen4_session_close(s);
        return -1;
    }
    if (qwen4_dflash_resolve_dir(opts->gguf_path, opts->dflash_dir, df_dis, df_dir, sizeof(df_dir))) {
        emit_startup_status("Loading DFlash2 drafter…", "Mapping %s", df_dir);
        if (qwen4_dflash_open(df_dir, (int)s->gguf.hp.n_layer, (int)s->gguf.hp.n_vocab,
                              &s->dflash_ck, gerr, sizeof(gerr)) != 0) {
            set_err_str(err, err_bytes, "qwen4_dflash_open failed: %s", gerr);
            qwen4_session_close(s);
            return -1;
        }
        s->dflash_ready = 1;
        s->dflash_eps = s->dflash_ck.rms_norm_eps;
        s->dflash_is_causal = s->dflash_ck.is_causal;
        for (int t = 0; t < QWEN4_DFLASH_NUM_TAPS; t++) {
            int tl = s->dflash_ck.tap_trunk_layers[t];
            if (tl >= 0 && tl < QWEN4_MAX_LAYERS) s->dflash_tap_slot[tl] = t;
        }
        /* Skip blk.40 NextN layer wrapping & KV allocation (saves ~540 MiB GPU memory!) */
        s->gguf.hp.n_layer_nextn = 0;
        s->gguf.hp.n_layer_all   = s->gguf.hp.n_layer;
    } else if (opts->dflash_dir && opts->dflash_dir[0]) {
        set_err_str(err, err_bytes, "DFlash2 checkpoint not found at %s", opts->dflash_dir);
        qwen4_session_close(s);
        return -1;
    }

    s->mtp_ready = (!s->dflash_ready && s->gguf.hp.n_layer_nextn == 1) ? 1 : 0;
    const int max_spec_k = s->dflash_ready ? 7 : 6;
    s->draft_k = ((s->mtp_ready || s->dflash_ready) && opts->draft_k > 0) ? opts->draft_k : 0;
    if (s->draft_k > max_spec_k) s->draft_k = max_spec_k;
    s->spec_bypass_drafter = (s->draft_k <= 0) ? 1 : 0;
    s->prefill_profile = (opts->prefill_profile == 1) ? 1 : 0;
    {
        const char *cart_only_env = getenv("QWEN4_CARTRIDGE_ONLY");
        s->cartridge_only = (opts->cartridge_only ||
                             (opts->cartridge_path && opts->cartridge_path[0]) ||
                             (cart_only_env && atoi(cart_only_env) != 0)) ? 1 : 0;
    }
    s->active_snaps = (int)q4_clamp_prefix_slots((int64_t)opts->prefix_slots);
    {
        int pmax = (opts->prefix_max_tokens > 0) ? opts->prefix_max_tokens : s->max_ctx;
        if (pmax <= 0 || pmax > QWEN4_SNAP_KV_MAX) pmax = QWEN4_SNAP_KV_MAX;
        s->prefix_max_tokens = pmax;
        s->prefix_g1_budget_mb = (opts->prefix_vram_mb > 0) ? (int64_t)opts->prefix_vram_mb : 0;
        s->prefix_g2_budget_mb = (opts->prefix_ram_mb > 0) ? (int64_t)opts->prefix_ram_mb : 0;
    }

    /* Compile Metal 4 shader library & pipelines */
    emit_startup_status("Compiling Metal 4 shaders…", "Loading qwen4-kernels pipelines (%d ctx)", s->max_ctx);
    size_t klen = 0;
    char *ksrc = read_text_file(opts->kernel_path, &klen, err, err_bytes);
    if (!ksrc) { qwen4_session_close(s); return -1; }
    double comp_s = 0.0;
    PmStatus st = pm_compile_fast(ksrc, klen, "qwen4-kernels", &s->module, &comp_s);
    free(ksrc);
    if (st != PM_OK) {
        set_err_str(err, err_bytes, "pm_compile(%s) failed: %s", opts->kernel_path, pm_log());
        qwen4_session_close(s);
        return -1;
    }
    if (pm_kernels_batch(s->module, g_kernel_names, K_COUNT, s->kernels) != PM_OK) {
        set_err_str(err, err_bytes, "pm_kernels_batch failed: %s", pm_log());
        qwen4_session_close(s);
        return -1;
    }

    /* Zero-copy page-aligned sub-region wrap of GPU weights (0 MB PLE wired!) */
    if (wrap_gpu_weight_regions(s, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return -1;
    }

    /* Pre-dequantize active slice 1D / conv weights to F32 once */
    const int need_embd = (s->layer_start <= 0);
    const int need_head = (s->layer_end <= 0 || s->layer_end >= (int)s->gguf.hp.n_layer);
    size_t f32_bytes = 64;
    if (need_head) {
        reserve_f32_vec(&s->gguf.output_hc_norm, &f32_bytes);
    }
    for (int64_t il = 0; il < s->gguf.hp.n_layer_all; il++) {
        if (!mg_layer_in_slice(il, s->layer_start, s->layer_end, s->gguf.hp.n_layer, s->gguf.hp.n_layer_all)) {
            continue;
        }
        const Qwen4LayerTensors *LT = &s->gguf.layers[il];
        reserve_f32_vec(&LT->hc_attn_norm, &f32_bytes);
        reserve_f32_vec(&LT->hc_ffn_norm, &f32_bytes);
        reserve_f32_vec(&LT->ssm_a, &f32_bytes);
        reserve_f32_vec(&LT->ssm_dt_bias, &f32_bytes);
        reserve_f32_vec(&LT->ssm_norm, &f32_bytes);
        reserve_f32_vec(&LT->ssm_conv1d, &f32_bytes);
        reserve_f32_vec(&LT->attn_q_norm, &f32_bytes);
        reserve_f32_vec(&LT->attn_k_norm, &f32_bytes);
        reserve_f32_vec(&LT->indexer_q_norm, &f32_bytes);
        reserve_f32_vec(&LT->indexer_k_norm, &f32_bytes);
        reserve_f32_vec(&LT->ple_norm_key, &f32_bytes);
        reserve_f32_vec(&LT->ple_norm_query, &f32_bytes);
        reserve_f32_vec(&LT->ple_norm_conv, &f32_bytes);
        reserve_f32_vec(&LT->ple_conv1d, &f32_bytes);
        reserve_f32_vec(&LT->ffn_gate_inp_shexp, &f32_bytes);
        reserve_f32_vec(&LT->nextn.enorm, &f32_bytes);
        reserve_f32_vec(&LT->nextn.hnorm, &f32_bytes);
        reserve_f32_vec(&LT->nextn.hc_head_norm, &f32_bytes);
    }

    s->f32_weights_bytes = f32_bytes;
    if (pm_alloc(f32_bytes, &s->f32_weights_buf) != PM_OK ||
        pm_alloc(QWEN4_GRID_TOTAL_U32 * sizeof(uint32_t), &s->grids_buf) != PM_OK ||
        pm_alloc(64, &s->dummy_buf) != PM_OK) {
        set_err_str(err, err_bytes, "pm_alloc metadata buffers failed");
        qwen4_session_close(s);
        return -1;
    }
    memcpy(pm_contents(s->grids_buf), qwen4_type_grid_table(NULL), QWEN4_GRID_TOTAL_U32 * sizeof(uint32_t));
    pm_mark_readonly(s->grids_buf);

    size_t fcur = 0;
    int bind_err = 0;
    if (need_embd) {
        bind_err |= bind_gpu_weight(s, &s->gguf.tok_embd, &s->w_tok_embd);
    }
    if (need_head) {
        bind_err |= bind_gpu_weight(s, &s->gguf.output, &s->w_output);
        bind_err |= fill_f32_vec(s, &s->gguf.output_hc_norm, &fcur, &s->w_output_hc_norm);
        bind_err |= bind_gpu_weight(s, &s->gguf.output_hc_down, &s->w_output_hc_down);
        bind_err |= bind_gpu_weight(s, &s->gguf.output_hc_up, &s->w_output_hc_up);
    }

    s->n_qsa_trunk = 0;
    s->n_qsa_all = 0;
    s->n_gdn = 0;
    for (int il = 0; il < (int)s->gguf.hp.n_layer_all; il++) {
        const Qwen4LayerTensors *LT = &s->gguf.layers[il];
        Q4LayerGpu *L = &s->layers[il];
        if (!mg_layer_in_slice(il, s->layer_start, s->layer_end, s->gguf.hp.n_layer, s->gguf.hp.n_layer_all)) {
            L->gdn_slot = -1;
            L->qsa_slot = -1;
            continue;
        }
        L->is_recurrent = s->gguf.hp.is_recurrent[il] ? 1 : 0;
        L->is_ple = (il == (int)s->gguf.hp.ple_layer && s->gguf.hp.n_ple == 1) ? 1 : 0;
        if (L->is_recurrent) {
            L->gdn_slot = s->n_gdn++;
            L->qsa_slot = -1;
        } else {
            L->gdn_slot = -1;
            L->qsa_slot = s->n_qsa_all++;
            if (il < (int)s->gguf.hp.n_layer) s->n_qsa_trunk++;
        }

        bind_err |= fill_f32_vec(s, &LT->hc_attn_norm, &fcur, &L->hc_attn_norm);
        bind_err |= bind_gpu_weight(s, &LT->hc_attn_down_inject, &L->hc_attn_down_inject);
        bind_err |= bind_gpu_weight(s, &LT->hc_attn_down, &L->hc_attn_down);
        bind_err |= bind_gpu_weight(s, &LT->hc_attn_inject, &L->hc_attn_inject);
        bind_err |= bind_gpu_weight(s, &LT->hc_attn_up, &L->hc_attn_up);

        bind_err |= fill_f32_vec(s, &LT->hc_ffn_norm, &fcur, &L->hc_ffn_norm);
        bind_err |= bind_gpu_weight(s, &LT->hc_ffn_down_inject, &L->hc_ffn_down_inject);
        bind_err |= bind_gpu_weight(s, &LT->hc_ffn_down, &L->hc_ffn_down);
        bind_err |= bind_gpu_weight(s, &LT->hc_ffn_inject, &L->hc_ffn_inject);
        bind_err |= bind_gpu_weight(s, &LT->hc_ffn_up, &L->hc_ffn_up);

        bind_err |= bind_gpu_weight(s, &LT->attn_qkv_gate, &L->attn_qkv_gate);
        bind_err |= bind_gpu_weight(s, &LT->attn_qkv, &L->attn_qkv);
        bind_err |= bind_gpu_weight(s, &LT->attn_gate, &L->attn_gate);
        bind_err |= bind_gpu_weight(s, &LT->ssm_beta_alpha, &L->ssm_beta_alpha);
        bind_err |= bind_gpu_weight(s, &LT->ssm_beta, &L->ssm_beta);
        bind_err |= bind_gpu_weight(s, &LT->ssm_alpha, &L->ssm_alpha);
        bind_err |= bind_gpu_weight(s, &LT->ssm_out, &L->ssm_out);
        bind_err |= fill_f32_vec(s, &LT->ssm_a, &fcur, &L->ssm_a);
        bind_err |= fill_f32_vec(s, &LT->ssm_dt_bias, &fcur, &L->ssm_dt);
        bind_err |= fill_f32_vec(s, &LT->ssm_norm, &fcur, &L->ssm_norm);
        bind_err |= fill_f32_vec(s, &LT->ssm_conv1d, &fcur, &L->ssm_conv1d);

        bind_err |= bind_gpu_weight(s, &LT->attn_q, &L->attn_q);
        bind_err |= bind_gpu_weight(s, &LT->attn_k, &L->attn_k);
        bind_err |= bind_gpu_weight(s, &LT->attn_v, &L->attn_v);
        bind_err |= bind_gpu_weight(s, &LT->attn_output, &L->attn_output);
        bind_err |= bind_gpu_weight(s, &LT->indexer_q_proj, &L->indexer_q_proj);
        bind_err |= bind_gpu_weight(s, &LT->indexer_k_proj, &L->indexer_k_proj);
        bind_err |= fill_f32_vec(s, &LT->attn_q_norm, &fcur, &L->attn_q_norm);
        bind_err |= fill_f32_vec(s, &LT->attn_k_norm, &fcur, &L->attn_k_norm);
        bind_err |= fill_f32_vec(s, &LT->indexer_q_norm, &fcur, &L->indexer_q_norm);
        bind_err |= fill_f32_vec(s, &LT->indexer_k_norm, &fcur, &L->indexer_k_norm);

        bind_err |= bind_gpu_weight(s, &LT->ple_key, &L->ple_key);
        bind_err |= bind_gpu_weight(s, &LT->ple_value, &L->ple_value);
        bind_err |= fill_f32_vec(s, &LT->ple_norm_key, &fcur, &L->ple_norm_key);
        bind_err |= fill_f32_vec(s, &LT->ple_norm_query, &fcur, &L->ple_norm_query);
        bind_err |= fill_f32_vec(s, &LT->ple_norm_conv, &fcur, &L->ple_norm_conv);
        bind_err |= fill_f32_vec(s, &LT->ple_conv1d, &fcur, &L->ple_conv1d);

        bind_err |= bind_gpu_weight(s, &LT->ffn_gate_inp, &L->ffn_gate_inp);
        if (!s->cartridge_only || il >= (int)s->gguf.hp.n_layer) {
            bind_err |= bind_gpu_weight(s, &LT->ffn_gate_exps, &L->ffn_gate_exps);
            bind_err |= bind_gpu_weight(s, &LT->ffn_up_exps, &L->ffn_up_exps);
            bind_err |= bind_gpu_weight(s, &LT->ffn_down_exps, &L->ffn_down_exps);
        }
        bind_err |= bind_gpu_weight(s, &LT->ffn_gate_shexp, &L->ffn_gate_shexp);
        bind_err |= bind_gpu_weight(s, &LT->ffn_up_shexp, &L->ffn_up_shexp);
        bind_err |= bind_gpu_weight(s, &LT->ffn_down_shexp, &L->ffn_down_shexp);
        bind_err |= fill_f32_vec(s, &LT->ffn_gate_inp_shexp, &fcur, &L->ffn_gate_inp_shexp);

        bind_err |= bind_gpu_weight(s, &LT->nextn.eh_proj, &L->nextn_eh_proj);
        bind_err |= fill_f32_vec(s, &LT->nextn.enorm, &fcur, &L->nextn_enorm);
        bind_err |= fill_f32_vec(s, &LT->nextn.hnorm, &fcur, &L->nextn_hnorm);
        bind_err |= fill_f32_vec(s, &LT->nextn.hc_head_norm, &fcur, &L->nextn_hc_head_norm);
        bind_err |= bind_gpu_weight(s, &LT->nextn.hc_head_down, &L->nextn_hc_head_down);
        bind_err |= bind_gpu_weight(s, &LT->nextn.hc_head_up, &L->nextn_hc_head_up);
    }
    pm_mark_readonly(s->f32_weights_buf);
    if (bind_err != 0) {
        set_err_str(err, err_bytes, "failed to bind or dequantize model tensors");
        qwen4_session_close(s);
        return -1;
    }

    {
        const char *gdn_bf16_e = getenv("QWEN4_GDN_BF16");
        const char *gdn_f32_e  = getenv("QWEN4_GDN_F32");
        if (gdn_bf16_e)      s->gdn_bf16 = (atoi(gdn_bf16_e) != 0) ? 1 : 0;
        else if (gdn_f32_e)  s->gdn_bf16 = (atoi(gdn_f32_e) != 0) ? 0 : 1;
        else                 s->gdn_bf16 = (s->dev_info.working_set_bytes >= (24ULL << 30)) ? 1 : 0;
    }
    emit_startup_status("Preparing GPU weights…", "Packing Q8S Hyper-Connections & 40.9K draft head");
    uint64_t turbo_gpu_bytes = 0, df_w_bytes = 0, df_rec_bytes = 0, df_scr_bytes = 0;
    if (init_turbo_weights(s, &turbo_gpu_bytes, err, err_bytes) != 0 ||
        init_dflash_gpu_weights(s, &df_w_bytes, &df_rec_bytes, &df_scr_bytes, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return -1;
    }

    /* Allocate QSA KV & k_pool caches (default `kv_q8` + FP16 `k_pool`, elastic 32K pages!) */
    const char *kv_bf16_env = getenv("QWEN4_KV_BF16");
    const char *kv_q4_env   = getenv("QWEN4_KV_Q4");
    if (kv_bf16_env && atoi(kv_bf16_env) != 0) {
        s->kv_mode = 0;
        s->kpool_fp16 = 0;
    } else if (kv_q4_env && atoi(kv_q4_env) != 0) {
        s->kv_mode = 2;
        s->kpool_fp16 = 1;
    } else {
        s->kv_mode = 1;
        s->kpool_fp16 = 1;
    }
    s->kv_cap_ctx = (s->max_ctx <= QWEN4_KV_PAGE_TOKENS) ? s->max_ctx : QWEN4_KV_PAGE_TOKENS;
    s->kv_cap_blocks = (s->kv_cap_ctx + 3) / 4 + 4;
    emit_startup_status("Allocating KV & DeltaNet cache…", "%d/%d ctx · %s KV + 30 GDN layers",
                        s->kv_cap_ctx, s->max_ctx, s->kv_mode == 1 ? "kv_q8" : (s->kv_mode == 2 ? "kv_q4" : "bf16"));
    size_t kv_bytes_per_layer = (size_t)s->kv_cap_ctx * 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
    size_t kpool_bytes_per_layer = (size_t)s->kv_cap_blocks * 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));
    uint64_t kv_total_bytes = 0;
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        if (pm_alloc_unset(kv_bytes_per_layer, &s->qsa[qi].k_cache_bf16) != PM_OK ||
            pm_alloc_unset(kv_bytes_per_layer, &s->qsa[qi].v_cache_bf16) != PM_OK ||
            pm_alloc_unset(kpool_bytes_per_layer, &s->qsa[qi].k_pool_f32) != PM_OK ||
            pm_alloc(4096u * 128u * sizeof(float), &s->qsa[qi].k_raw_ring) != PM_OK ||
            pm_alloc(4096u * 3u * sizeof(uint32_t), &s->qsa[qi].pos_ring) != PM_OK) {
            set_err_str(err, err_bytes, "QSA KV allocation failed for kv_cap_ctx=%d", s->kv_cap_ctx);
            qwen4_session_close(s);
            return -1;
        }
        kv_total_bytes += 2ULL * kv_bytes_per_layer + kpool_bytes_per_layer + (4096u * 128u * 4u + 4096u * 12u);
    }

    /* Allocate GDN recurrent (BF16 default = 30 MiB when >=24 GiB working set; `QWEN4_GDN_F32=1` / `QWEN4_GDN_BF16=0` opts out), PLE conv, & rank-1 journal */
    const char *gdn_bf16_env = getenv("QWEN4_GDN_BF16");
    const char *gdn_f32_env  = getenv("QWEN4_GDN_F32");
    if (gdn_bf16_env) {
        s->gdn_bf16 = (atoi(gdn_bf16_env) != 0) ? 1 : 0;
    } else if (gdn_f32_env) {
        s->gdn_bf16 = (atoi(gdn_f32_env) != 0) ? 0 : 1;
    } else {
        s->gdn_bf16 = (s->dev_info.working_set_bytes >= (24ULL << 30)) ? 1 : 0;
    }
    size_t gdn_ssm_bytes = (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    size_t gdn_conv_bytes = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    size_t ple_conv_bytes = 8192u * 9u * sizeof(float);
    uint64_t rec_total_bytes = gdn_ssm_bytes + 2ULL * gdn_conv_bytes + ple_conv_bytes;

    if (pm_alloc(gdn_ssm_bytes, &s->gdn_ssm_buf) != PM_OK ||
        pm_alloc(gdn_conv_bytes, &s->gdn_conv_buf) != PM_OK ||
        pm_alloc(gdn_conv_bytes, &s->gdn_conv_alt) != PM_OK ||
        pm_alloc(ple_conv_bytes, &s->ple_conv_buf) != PM_OK) {
        set_err_str(err, err_bytes, "recurrent state allocation failed");
        qwen4_session_close(s);
        return -1;
    }
    s->gdn_conv_orig = s->gdn_conv_buf;

    {
        size_t r1_bytes = (size_t)(s->n_gdn > 0 ? s->n_gdn : 1) * 8u * 32u * 257u * sizeof(float);
        size_t c_ring_b = (gdn_conv_bytes > 0 ? gdn_conv_bytes : 64u) * QWEN4_MTP_RING_SLOTS;
        size_t p_ring_b = (s->gguf.hp.n_ple > 0) ? (ple_conv_bytes * QWEN4_MTP_RING_SLOTS) : 64u;
        size_t th_rows  = s->mtp_ready ? ((size_t)s->prefill_chunk > 16u ? (size_t)s->prefill_chunk : 16u) : 1u;
        if (pm_alloc_unset(r1_bytes, &s->gdn_rank1_log[0]) != PM_OK ||
            pm_alloc_unset(r1_bytes, &s->gdn_rank1_log[1]) != PM_OK ||
            pm_alloc_unset(c_ring_b, &s->gdn_conv_ring) != PM_OK ||
            pm_alloc_unset(p_ring_b, &s->ple_conv_ring) != PM_OK ||
            pm_alloc_unset(th_rows * 8192u * sizeof(float), &s->trunk_h_batch) != PM_OK ||
            (s->mtp_ready && (pm_alloc(8192u * sizeof(float), &s->mtp_h_nextn) != PM_OK ||
                              pm_alloc_unset((size_t)QWEN4_MTP_PEND_CAP * 8192u * sizeof(float), &s->mtp_pend_h_buf) != PM_OK))) {
            set_err_str(err, err_bytes, "speculation verify ring allocation failed");
            qwen4_session_close(s);
            return -1;
        }
        rec_total_bytes += 2ULL * r1_bytes + (uint64_t)c_ring_b +
                           (uint64_t)p_ring_b +
                           (uint64_t)th_rows * 8192u * 4u;
        if (s->mtp_ready) {
            rec_total_bytes += 8192u * 4u + (uint64_t)QWEN4_MTP_PEND_CAP * 8192u * 4u;
        }
        s->lookup_keys = (uint64_t *)calloc(3u * QWEN4_LOOKUP_CAP, sizeof(uint64_t));
        s->lookup_ends = (uint32_t *)calloc(3u * QWEN4_LOOKUP_CAP, sizeof(uint32_t));
        s->ng_keys     = (uint64_t *)calloc(3u * QWEN4_NG_CAP, sizeof(uint64_t));
        s->ng_refs     = (uint32_t *)calloc(3u * QWEN4_NG_CAP, sizeof(uint32_t));
        if (!s->lookup_keys || !s->lookup_ends || !s->ng_keys || !s->ng_refs) {
            set_err_str(err, err_bytes, "PromptLookup / N-gram host table alloc failed");
            qwen4_session_close(s);
            return -1;
        }
        coax_v_t_Q4PromptLookupState vls = { &s->lookup_state, 1 };
        coax_v_u64 vlk = { s->lookup_keys, 3 * QWEN4_LOOKUP_CAP };
        coax_v_u32 vle = { s->lookup_ends, 3 * QWEN4_LOOKUP_CAP };
        (void)q4_prompt_lookup_init(vls, QWEN4_LOOKUP_CAP, vlk, vle);
        coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };
        (void)q4_spec_ctrl_init(vsc, COAX_Q4SpecMode_auto_mode, s->dflash_ready ? 7 : 6, 7);
        s->lookup_ready = 1;
    }

    /* Allocate chunk workspace buffers (`s->prefill_chunk` tokens) */
    const size_t B = (size_t)s->prefill_chunk;
    const size_t V = (size_t)s->gguf.hp.n_vocab;
    uint64_t scr_bytes = 0;
    #define ALLOC_SCR(field, sz) do { \
        size_t _sz = (sz); \
        if (pm_alloc_unset(_sz, &(field)) != PM_OK) { \
            set_err_str(err, err_bytes, "scratchpad pm_alloc failed (%zu B)", _sz); \
            qwen4_session_close(s); \
            return -1; \
        } \
        scr_bytes += _sz; \
    } while (0)

    ALLOC_SCR(s->toks_buf, B * 4u);
    ALLOC_SCR(s->mrope_buf, B * 3u * 4u);
    ALLOC_SCR(s->ov_mask_buf, B + 16u);
    ALLOC_SCR(s->ov_embd_buf, B * 2048u * 4u);
    ALLOC_SCR(s->tok_embd_buf, B * 2048u * 4u);
    ALLOC_SCR(s->res_hc_buf, B * 8192u * 4u);
    ALLOC_SCR(s->hc_xn_buf, B * 8192u * 4u);
    ALLOC_SCR(s->hc_lo_inj_buf, B * 260u * 4u);
    ALLOC_SCR(s->hc_inj_sep_buf, B * 4u * 4u);
    ALLOC_SCR(s->hc_lo_buf, B * 256u * 4u);
    ALLOC_SCR(s->hc_inj_a_buf, B * 4u * 4u);
    ALLOC_SCR(s->hc_inj_b_buf, B * 4u * 4u);
    s->hc_inj_buf = s->hc_inj_a_buf;
    ALLOC_SCR(s->cur_x_buf, B * 2048u * 4u);
    ALLOC_SCR(s->block_out_buf, B * 2048u * 4u);

    ALLOC_SCR(s->ple_emb_buf, s->gguf.hp.n_ple > 0 ? (B * 2048u * 4u) : 64u);
    ALLOC_SCR(s->ple_k_raw_buf, 64u);
    ALLOC_SCR(s->ple_val_buf, s->gguf.hp.n_ple > 0 ? (B * 2048u * 4u) : 64u);
    ALLOC_SCR(s->ple_gated_buf, 64u);
    ALLOC_SCR(s->ple_norm_buf, 64u);

    ALLOC_SCR(s->qkv_gate_buf, B * 12288u * 4u);
    ALLOC_SCR(s->z_sep_buf, 64u);
    ALLOC_SCR(s->ba_buf, B * 64u * 4u);
    ALLOC_SCR(s->alpha_sep_buf, B * 32u * 4u);
    ALLOC_SCR(s->gdn_conv_out, B * 8192u * 4u);
    ALLOC_SCR(s->gdn_qk_l2, B * 4096u * 4u);
    ALLOC_SCR(s->gdn_raw_out, B * 4096u * 4u);
    ALLOC_SCR(s->gdn_gated, B * 4096u * 4u);
    /* Disjoint-lifetime scratch aliases (saves 256 MiB wired RAM at B = 4096):
       hc_gate_buf (HC mix only) == gdn_conv_out (GDN only);
       attn_q_rot / attn_cur_buf (QSA only) == gdn_qk_l2 / gdn_gated (GDN only). */
    s->hc_gate_buf = s->gdn_conv_out;
    s->attn_q_rot  = s->gdn_qk_l2;
    s->attn_cur_buf = s->gdn_gated;

    const int has_qsa_scr = (s->n_qsa_all > 0) ? 1 : 0;
    ALLOC_SCR(s->attn_k_buf, has_qsa_scr ? (B * 512u * 4u) : 64u);
    ALLOC_SCR(s->attn_v_buf, has_qsa_scr ? (B * 512u * 4u) : 64u);
    ALLOC_SCR(s->idx_k_raw,  has_qsa_scr ? (B * 128u * 4u) : 64u);
    ALLOC_SCR(s->idx_q_raw,  has_qsa_scr ? (B * 640u * 4u) : 64u);
    ALLOC_SCR(s->idx_q_rot,  has_qsa_scr ? (B * 512u * 4u) : 64u);
    ALLOC_SCR(s->tree_masks_buf, 16u * 4u);
    ALLOC_SCR(s->parent_slots_buf, 16u * 4u);
    ALLOC_SCR(s->draft_state_buf, 8u * 4u);
    ALLOC_SCR(s->draft_out_buf, 32u * 4u);
    ALLOC_SCR(s->draft_ind_tmpl_buf, 32u * 4u);
    ALLOC_SCR(s->draft_ind_buf, 32u * 4u * 4u);
    ALLOC_SCR(s->qsa_scores_buf, has_qsa_scr ? ((size_t)QWEN4_SCORE_BATCH * (size_t)s->kv_cap_blocks * 4u) : 64u);
    ALLOC_SCR(s->qsa_sel_idx, has_qsa_scr ? (B * QWEN4_SEL_STRIDE * 4u) : 64u);
    ALLOC_SCR(s->qsa_sel_cnt, has_qsa_scr ? (B * 4u) : 64u);
    ALLOC_SCR(s->qsa_split_ml,  has_qsa_scr ? (16u * 16u * QWEN4_GQA_SPLITS * 2u * 4u)   : 64u);
    ALLOC_SCR(s->qsa_split_acc, has_qsa_scr ? (16u * 16u * QWEN4_GQA_SPLITS * 256u * 4u) : 64u);

    ALLOC_SCR(s->router_logits, B * 257u * 4u);
    ALLOC_SCR(s->route_ids, B * 8u * 4u);
    ALLOC_SCR(s->route_wts, B * 8u * 4u);
    ALLOC_SCR(s->shexp_scale, B * 4u);
    ALLOC_SCR(s->exp_cnt, 256u * 4u);
    ALLOC_SCR(s->exp_off, 256u * 4u);
    ALLOC_SCR(s->gather_tok, B * 8u * 4u);
    ALLOC_SCR(s->scatter_slot, B * 8u * 4u);
    ALLOC_SCR(s->active_exp, 512u * 4u);
    ALLOC_SCR(s->mma_tiles, 1024u * 4u);
    ALLOC_SCR(s->moe_hist_buf, 114688u * 4u);
    ALLOC_SCR(s->moe_dedup_buf, 280u * 4u);
    ALLOC_SCR(s->indirect_buf, 32u * 4u);
    ALLOC_SCR(s->moe_x_grp, B * 8u * 2048u * 4u);
    ALLOC_SCR(s->moe_gate_grp, B * 8u * 512u * 4u);
    ALLOC_SCR(s->moe_swiglu_grp, B * 8u * 512u * 4u);
    ALLOC_SCR(s->moe_slot_out, B * 8u * 2048u * 4u);
    ALLOC_SCR(s->shexp_gate, B * 512u * 4u);
    ALLOC_SCR(s->shexp_up, B * 512u * 4u);
    ALLOC_SCR(s->shexp_swiglu, B * 512u * 4u);
    ALLOC_SCR(s->shexp_out, B * 2048u * 4u);

    ALLOC_SCR(s->x_bf16_scr, B * 16384u * 2u);
    ALLOC_SCR(s->x_f16_sf_scr, (B + 8u) * 8u);
    if (!s->m5_mode) {
        ALLOC_SCR(s->cur_x_qs,   8u * 64u * 8u * 4u);
        ALLOC_SCR(s->cur_x_dm,   8u * 128u * 4u);
        ALLOC_SCR(s->gdn_q8_qs,  8u * 128u * 8u * 4u);
        ALLOC_SCR(s->gdn_q8_dm,  8u * 128u * 4u);
        ALLOC_SCR(s->attn_q8_qs, 8u * 128u * 8u * 4u);
        ALLOC_SCR(s->attn_q8_dm, 8u * 128u * 4u);
        ALLOC_SCR(s->shexp_q8_qs, 8u * 64u * 8u * 4u);
        ALLOC_SCR(s->shexp_q8_dm, 8u * 64u * 4u);
        ALLOC_SCR(s->moe_q8_qs,  64u * 64u * 8u * 4u);
        ALLOC_SCR(s->moe_q8_dm,  64u * 64u * 4u);
        ALLOC_SCR(s->ple_q8_qs,  8u * 64u * 8u * 4u);
        ALLOC_SCR(s->ple_q8_dm,  8u * 64u * 4u);
        ALLOC_SCR(s->hc_u_buf,   8u * 8192u * 4u);
        ALLOC_SCR(s->hc_u_qs,    8u * 256u * 8u * 4u);
        ALLOC_SCR(s->hc_u_dm,    8u * 512u * 4u);
        ALLOC_SCR(s->hc_ss_part, 8u * 512u * 4u);
        ALLOC_SCR(s->hc_inv_rms, 8u * 4u * 4u);
        ALLOC_SCR(s->tmp_q8_qs,  8u * 512u * 8u * 4u);
        ALLOC_SCR(s->tmp_q8_dm,  8u * 512u * 4u);
    }
    ALLOC_SCR(s->mtp_eh_cat, 64u);
    ALLOC_SCR(s->logits_buf, V * 4u);
    ALLOC_SCR(s->verify_logits, QWEN4_MTP_RING_SLOTS * V * 4u);
    ALLOC_SCR(s->argmax_pval, 8u * QWEN4_ARGMAX_BLOCKS * 4u);
    ALLOC_SCR(s->argmax_pidx, 8u * QWEN4_ARGMAX_BLOCKS * 4u);
    ALLOC_SCR(s->argmax_psum, 8u * QWEN4_ARGMAX_BLOCKS * 4u);
    ALLOC_SCR(s->argmax_out, 8u * 4u);
    ALLOC_SCR(s->argmax_prob, 8u * 4u);
    ALLOC_SCR(s->argmax_eos_fb, 8u * 4u);
    ALLOC_SCR(s->pen_packed_buf, QWEN4_MTP_RING_SLOTS * QWEN4_PEN_CAP * 4u);
    ALLOC_SCR(s->pen_delta_buf, QWEN4_MTP_RING_SLOTS * QWEN4_PEN_CAP * 4u);
    ALLOC_SCR(s->topk_pval, 8u * QWEN4_TOPK_BLOCKS * 4u * 4u);
    ALLOC_SCR(s->topk_pidx, 8u * QWEN4_TOPK_BLOCKS * 4u * 4u);
    ALLOC_SCR(s->topk_pmax, 8u * QWEN4_TOPK_BLOCKS * 4u);
    ALLOC_SCR(s->topk_psum, 8u * QWEN4_TOPK_BLOCKS * 4u);
    ALLOC_SCR(s->topk_val, 8u * QWEN4_TOPK_K * 4u);
    ALLOC_SCR(s->topk_idx, 8u * QWEN4_TOPK_K * 4u);
    ALLOC_SCR(s->topk_rsum, 8u * 4u);
    s->topk_valid_at = -1;
    #undef ALLOC_SCR

    s->ple_prev_scr = (int32_t *)calloc(B * 2u, sizeof(int32_t));
    s->ple_rows_scr = (int32_t *)calloc(B * 16u, sizeof(int32_t));
    s->sample_probs = (float *)malloc(V * sizeof(float));
    s->sample_idx   = (int32_t *)calloc(V, sizeof(int32_t));
    s->pen_uniq_scr = (int32_t *)malloc(V * sizeof(int32_t));
    if (!s->ple_prev_scr || !s->ple_rows_scr || !s->sample_probs || !s->sample_idx || !s->pen_uniq_scr) {
        set_err_str(err, err_bytes, "host scratch malloc failed");
        qwen4_session_close(s);
        return -1;
    }

    pm_commit_residency();
    (void)pm_memory(&s->dev_info);

    uint64_t wrapped_bytes = 0;
    for (int i = 0; i < s->n_wraps; i++) wrapped_bytes += (uint64_t)(s->wraps[i].page_hi - s->wraps[i].page_lo);

    s->budget.device_ram_mb      = (int64_t)(host_ram / (1024ULL * 1024ULL));
    s->budget.os_reserve_mb      = (int64_t)((host_ram - s->dev_info.working_set_bytes) / (1024ULL * 1024ULL));
    if (s->budget.os_reserve_mb < 0) s->budget.os_reserve_mb = 4096;
    s->budget.gpu_weights_mb     = (int64_t)((wrapped_bytes + s->f32_weights_bytes + turbo_gpu_bytes + df_w_bytes) / (1024ULL * 1024ULL));
    s->budget.ple_mmap_mb        = (int64_t)(s->gguf.ple_mmap_bytes / (1024ULL * 1024ULL));
    s->budget.kv_qsa_cache_mb    = (int64_t)(kv_total_bytes / (1024ULL * 1024ULL));
    s->budget.recurrent_state_mb = (int64_t)((rec_total_bytes + df_rec_bytes) / (1024ULL * 1024ULL));
    s->budget.scratchpad_mb      = (int64_t)((scr_bytes + df_scr_bytes) / (1024ULL * 1024ULL));
    s->budget.total_gpu_mb       = s->budget.gpu_weights_mb + s->budget.kv_qsa_cache_mb +
                                   s->budget.recurrent_state_mb + s->budget.scratchpad_mb;
    int64_t ws_mb = (int64_t)(s->dev_info.working_set_bytes / (1024ULL * 1024ULL));
    s->budget.headroom_mb        = (ws_mb > s->budget.total_gpu_mb) ? (ws_mb - s->budget.total_gpu_mb) : 0;
    s->budget.max_context_len    = s->max_ctx;
    s->budget.mtp_loaded         = s->mtp_ready;
    s->budget.mmproj_loaded      = s->gguf.has_mmproj;
    s->budget.dflash_loaded      = s->dflash_ready;

    if (opts->cartridge_path && opts->cartridge_path[0]) {
        if (qwen4_session_mount_cartridge(s, opts->cartridge_path, NULL, err, err_bytes) != 0) {
            qwen4_session_close(s);
            return -1;
        }
        int64_t cart_mb = (int64_t)((s->q4c1_slab_cap + (1024ULL * 1024ULL - 1)) / (1024ULL * 1024ULL));
        s->budget.gpu_weights_mb += cart_mb;
        s->budget.total_gpu_mb   += cart_mb;
    }

    emit_startup_status("Qwen4 35B-A3B ready", "%lld MB GPU · %d ctx · %s K=%d",
                        (long long)s->budget.total_gpu_mb, s->max_ctx,
                        s->dflash_ready ? "DFlash2" : "MTP", s->draft_k);

    *out = s;
    return 0;
}

static void free_snap_ex(Q4PrefixSnap *sn, int zeroize) {
    if (!sn) return;
    if (sn->tokens && sn->pos > 0) {
        psionic_secure_zero(sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    }
    if (zeroize) {
        if (sn->gdn_ssm && sn->ssm_bytes_alloc) psionic_secure_zero(sn->gdn_ssm, sn->ssm_bytes_alloc);
        if (sn->gdn_conv && sn->conv_bytes_alloc) psionic_secure_zero(sn->gdn_conv, sn->conv_bytes_alloc);
        if (sn->ple_conv) psionic_secure_zero(sn->ple_conv, 8192u * 9u * sizeof(float));
        if (sn->qsa_tail_k && sn->tail_k_bytes_alloc) psionic_secure_zero(sn->qsa_tail_k, sn->tail_k_bytes_alloc);
        if (sn->qsa_tail_pos && sn->tail_p_bytes_alloc) psionic_secure_zero(sn->qsa_tail_pos, sn->tail_p_bytes_alloc);
        if (sn->mtp_h_nextn) psionic_secure_zero(sn->mtp_h_nextn, 8192u * sizeof(float));
        if (sn->logits && sn->logits_bytes_alloc) psionic_secure_zero(sn->logits, sn->logits_bytes_alloc);
        if (sn->kv_k_bak && sn->kv_bytes_alloc) psionic_secure_zero(sn->kv_k_bak, sn->kv_bytes_alloc);
        if (sn->kv_v_bak && sn->kv_bytes_alloc) psionic_secure_zero(sn->kv_v_bak, sn->kv_bytes_alloc);
        if (sn->kpool_bak && sn->kp_bytes_alloc) psionic_secure_zero(sn->kpool_bak, sn->kp_bytes_alloc);
        if (sn->dflash_k_bak && sn->dflash_ring_bytes) psionic_secure_zero(sn->dflash_k_bak, sn->dflash_ring_bytes);
        if (sn->dflash_v_bak && sn->dflash_ring_bytes) psionic_secure_zero(sn->dflash_v_bak, sn->dflash_ring_bytes);
    }
    free(sn->tokens);
    free(sn->gdn_ssm);
    free(sn->gdn_conv);
    free(sn->ple_conv);
    free(sn->qsa_tail_k);
    free(sn->qsa_tail_pos);
    free(sn->mtp_h_nextn);
    free(sn->logits);
    free(sn->kv_k_bak);
    free(sn->kv_v_bak);
    free(sn->kpool_bak);
    free(sn->dflash_k_bak);
    free(sn->dflash_v_bak);
    psionic_secure_zero(sn, sizeof(*sn));
}

static void free_snap(Q4PrefixSnap *sn) {
    free_snap_ex(sn, 1);
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    if (s->is_slot_clone) {
        qwen4_harness_ckpt_clear(s);
        for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
        free(s->live_tokens);
        free(s->debug_kpool_f32);
        if (s->qsa_scores_buf) pm_free(s->qsa_scores_buf);
        if (s->logits_buf) pm_free(s->logits_buf);
        if (s->gdn_ssm_buf) pm_free(s->gdn_ssm_buf);
        if (s->gdn_conv_buf) pm_free(s->gdn_conv_buf);
        if (s->gdn_conv_alt) pm_free(s->gdn_conv_alt);
        if (s->ple_conv_buf) pm_free(s->ple_conv_buf);
        for (int qi = 0; qi < s->n_qsa_all; qi++) {
            if (s->qsa[qi].k_cache_bf16) pm_free(s->qsa[qi].k_cache_bf16);
            if (s->qsa[qi].v_cache_bf16) pm_free(s->qsa[qi].v_cache_bf16);
            if (s->qsa[qi].k_pool_f32)   pm_free(s->qsa[qi].k_pool_f32);
            if (s->qsa[qi].k_raw_ring)   pm_free(s->qsa[qi].k_raw_ring);
            if (s->qsa[qi].pos_ring)     pm_free(s->qsa[qi].pos_ring);
        }
        free(s);
        return;
    }
    qwen4_session_unload_lora(s);
    qwen4_session_unmount_cartridge(s);
    if (s->q4c1_slab_buf)     { pm_free(s->q4c1_slab_buf);     s->q4c1_slab_buf     = NULL; s->q4c1_slab_cap = 0; }
    if (s->q4c1_shexp_buf)    { pm_free(s->q4c1_shexp_buf);    s->q4c1_shexp_buf    = NULL; }
    if (s->q4c1_offsets_buf)  { pm_free(s->q4c1_offsets_buf);  s->q4c1_offsets_buf  = NULL; }
    if (s->q4c1_widths_buf)   { pm_free(s->q4c1_widths_buf);   s->q4c1_widths_buf   = NULL; }
    if (s->q4c1_dropped_buf)  { pm_free(s->q4c1_dropped_buf);  s->q4c1_dropped_buf  = NULL; }
    if (s->q4c1_drop_scr_buf) { pm_free(s->q4c1_drop_scr_buf); s->q4c1_drop_scr_buf = NULL; }
    (void)q4_drain_load_fence(s);
    q4_icb_free_all(s);
    qwen4_harness_ckpt_clear(s);
    for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
    free(s->live_tokens);
    free(s->ple_prev_scr);
    free(s->ple_rows_scr);
    free(s->sample_probs);
    free(s->sample_idx);
    free(s->pen_uniq_scr);
    free(s->mtp_p_draft);
    free(s->mtp_p_target);
    free(s->dvocab_rev);
    free(s->debug_kpool_f32);
    free(s->dflash_in_dv);
    free(s->dflash_supp_stamp);
    free(s->lookup_keys);
    free(s->lookup_ends);
    free(s->ng_keys);
    free(s->ng_refs);
    qwen4_dflash_close(&s->dflash_ck);

    #define FREE_BUF(b) do { if (b) { pm_free(b); (b) = NULL; } } while (0)
    FREE_BUF(s->dflash_q8s_qs_buf); FREE_BUF(s->dflash_q8s_ds_buf); FREE_BUF(s->dflash_bf16_buf);
    FREE_BUF(s->dflash_pred_cb_buf); FREE_BUF(s->dflash_succ_cb_buf); FREE_BUF(s->dflash_inv_freq_buf);
    FREE_BUF(s->dflash_k_ring_buf); FREE_BUF(s->dflash_v_ring_buf);
    FREE_BUF(s->dflash_supp_qs_buf); FREE_BUF(s->dflash_supp_ds_buf); FREE_BUF(s->dflash_supp_ids_buf);
    FREE_BUF(s->dflash_ctrl_buf); FREE_BUF(s->dflash_udraw_buf);
    FREE_BUF(s->dflash_feat_buf); FREE_BUF(s->dflash_ctx_buf);
    FREE_BUF(s->dflash_x_buf); FREE_BUF(s->dflash_n_buf); FREE_BUF(s->dflash_y_buf);
    FREE_BUF(s->dflash_cproj_buf); FREE_BUF(s->dflash_f32_scr); FREE_BUF(s->dflash_mlp_h_buf);
    FREE_BUF(s->dflash_q_buf); FREE_BUF(s->dflash_k_buf); FREE_BUF(s->dflash_v_buf);
    FREE_BUF(s->dflash_swa_ws_buf); FREE_BUF(s->dflash_logits_buf); FREE_BUF(s->dflash_supp_lg_buf);
    FREE_BUF(s->fa_row_list_buf); FREE_BUF(s->fa_row_cnt_buf);
    FREE_BUF(s->dflash_s1_vals_buf); FREE_BUF(s->dflash_s1_ids_buf);
    FREE_BUF(s->dflash_tk_vals_buf); FREE_BUF(s->dflash_tk_ids_buf);
    FREE_BUF(s->dflash_gproj_buf); FREE_BUF(s->dflash_drafts_buf); FREE_BUF(s->dflash_vbatch_buf);
    FREE_BUF(s->dflash_dist_ids_buf); FREE_BUF(s->dflash_dist_probs_buf);
    FREE_BUF(s->pen_packed_buf); FREE_BUF(s->pen_delta_buf);
    FREE_BUF(s->topk_pval); FREE_BUF(s->topk_pidx); FREE_BUF(s->topk_pmax); FREE_BUF(s->topk_psum);
    FREE_BUF(s->topk_val); FREE_BUF(s->topk_idx); FREE_BUF(s->topk_rsum);
    FREE_BUF(s->x_bf16_scr);
    FREE_BUF(s->x_f16_sf_scr);
    FREE_BUF(s->cur_x_qs); FREE_BUF(s->cur_x_dm);
    FREE_BUF(s->gdn_q8_qs); FREE_BUF(s->gdn_q8_dm);
    FREE_BUF(s->attn_q8_qs); FREE_BUF(s->attn_q8_dm);
    FREE_BUF(s->shexp_q8_qs); FREE_BUF(s->shexp_q8_dm);
    FREE_BUF(s->moe_q8_qs); FREE_BUF(s->moe_q8_dm);
    FREE_BUF(s->ple_q8_qs); FREE_BUF(s->ple_q8_dm);
    FREE_BUF(s->hc_q8s4_buf);
    FREE_BUF(s->hc_u_buf); FREE_BUF(s->hc_u_qs); FREE_BUF(s->hc_u_dm);
    FREE_BUF(s->hc_ss_part); FREE_BUF(s->hc_inv_rms);
    FREE_BUF(s->tmp_q8_qs); FREE_BUF(s->tmp_q8_dm);
    FREE_BUF(s->argmax_psum); FREE_BUF(s->argmax_prob); FREE_BUF(s->argmax_eos_fb);
    FREE_BUF(s->mtp_pend_h_buf);
    FREE_BUF(s->router_bf16_buf);
    FREE_BUF(s->qsa_qk_buf); FREE_BUF(s->qsa_ikq_buf);
    FREE_BUF(s->q6s4_dense_buf); FREE_BUF(s->q6s4_moe_buf);
    for (int i = 0; i < s->n_q6s4_arenas; i++) FREE_BUF(s->q6s4_arenas[i]);
    for (int i = 0; i < s->n_q4s4_arenas; i++) FREE_BUF(s->q4s4_arenas[i]);
    for (int i = 0; i < s->n_q8_arenas; i++) {
        FREE_BUF(s->q8s_qs_arenas[i]);
        FREE_BUF(s->q8s_ds_arenas[i]);
        FREE_BUF(s->q8s4_arenas[i]);
    }
    FREE_BUF(s->dvocab_q8s4_buf);
    #define FREE_M5_BUF(b) do { if ((b) && (b) != s->m5_ro_dummy_buf) { pm_free(b); } (b) = NULL; } while (0)
    for (int i = 0; i < s->n_m5_grps; i++) {
        FREE_M5_BUF(s->m5_grps[i].i4b_qs);
        FREE_M5_BUF(s->m5_grps[i].i4b_ds);
        FREE_M5_BUF(s->m5_grps[i].i4b_mn);
        FREE_M5_BUF(s->m5_grps[i].q8s_qs);
        FREE_M5_BUF(s->m5_grps[i].q8s_ds);
    }
    #undef FREE_M5_BUF
    s->n_m5_grps = 0;
    FREE_BUF(s->m5_ro_dummy_buf);
    FREE_BUF(s->m5_meta_buf);
    FREE_BUF(s->m5_act_buf);
    FREE_BUF(s->m5_scr_f32_buf);
    FREE_BUF(s->m5_scr_u32_buf);
    FREE_BUF(s->moe_dedup_buf);
    FREE_BUF(s->tree_masks_buf);
    FREE_BUF(s->parent_slots_buf);
    FREE_BUF(s->draft_state_buf); FREE_BUF(s->draft_out_buf);
    FREE_BUF(s->draft_ind_tmpl_buf); FREE_BUF(s->draft_ind_buf);
    FREE_BUF(s->hc_q8s_qs_buf); FREE_BUF(s->hc_q8s_ds_buf);
    FREE_BUF(s->mtp_dvocab_qs_buf); FREE_BUF(s->mtp_dvocab_ds_buf); FREE_BUF(s->dvocab_ids_buf);
    FREE_BUF(s->toks_buf); FREE_BUF(s->mrope_buf); FREE_BUF(s->ov_mask_buf); FREE_BUF(s->ov_embd_buf);
    FREE_BUF(s->tok_embd_buf); FREE_BUF(s->res_hc_buf); FREE_BUF(s->hc_xn_buf); FREE_BUF(s->hc_lo_inj_buf);
    if (s->hc_gate_buf == s->gdn_conv_out) s->hc_gate_buf = NULL;
    if (s->attn_q_rot == s->gdn_qk_l2) s->attn_q_rot = NULL;
    if (s->attn_cur_buf == s->gdn_gated) s->attn_cur_buf = NULL;
    s->hc_inj_buf = NULL;
    FREE_BUF(s->hc_inj_sep_buf); FREE_BUF(s->hc_lo_buf);
    FREE_BUF(s->hc_inj_a_buf); FREE_BUF(s->hc_inj_b_buf); FREE_BUF(s->hc_gate_buf);
    FREE_BUF(s->cur_x_buf); FREE_BUF(s->block_out_buf);
    FREE_BUF(s->ple_emb_buf); FREE_BUF(s->ple_k_raw_buf); FREE_BUF(s->ple_val_buf);
    FREE_BUF(s->ple_gated_buf); FREE_BUF(s->ple_norm_buf);
    FREE_BUF(s->qkv_gate_buf); FREE_BUF(s->z_sep_buf); FREE_BUF(s->ba_buf); FREE_BUF(s->alpha_sep_buf);
    FREE_BUF(s->gdn_conv_out); FREE_BUF(s->gdn_qk_l2); FREE_BUF(s->gdn_raw_out); FREE_BUF(s->gdn_gated);
    FREE_BUF(s->attn_k_buf); FREE_BUF(s->attn_v_buf); FREE_BUF(s->attn_q_rot);
    FREE_BUF(s->idx_k_raw); FREE_BUF(s->idx_q_raw); FREE_BUF(s->idx_q_rot);
    FREE_BUF(s->qsa_scores_buf); FREE_BUF(s->qsa_sel_idx); FREE_BUF(s->qsa_sel_cnt);
    FREE_BUF(s->qsa_split_ml); FREE_BUF(s->qsa_split_acc); FREE_BUF(s->attn_cur_buf);
    FREE_BUF(s->router_logits); FREE_BUF(s->route_ids); FREE_BUF(s->route_wts); FREE_BUF(s->shexp_scale);
    FREE_BUF(s->exp_cnt); FREE_BUF(s->exp_off); FREE_BUF(s->gather_tok); FREE_BUF(s->scatter_slot);
    FREE_BUF(s->active_exp); FREE_BUF(s->mma_tiles); FREE_BUF(s->moe_hist_buf); FREE_BUF(s->indirect_buf);
    FREE_BUF(s->moe_x_grp); FREE_BUF(s->moe_gate_grp); FREE_BUF(s->moe_swiglu_grp); FREE_BUF(s->moe_slot_out);
    FREE_BUF(s->shexp_gate); FREE_BUF(s->shexp_up); FREE_BUF(s->shexp_swiglu); FREE_BUF(s->shexp_out);
    FREE_BUF(s->mtp_eh_cat); FREE_BUF(s->logits_buf); FREE_BUF(s->verify_logits);
    FREE_BUF(s->argmax_pval); FREE_BUF(s->argmax_pidx); FREE_BUF(s->argmax_out);
    FREE_BUF(s->gdn_rank1_log[0]); FREE_BUF(s->gdn_rank1_log[1]);
    FREE_BUF(s->gdn_conv_ring); FREE_BUF(s->ple_conv_ring);
    FREE_BUF(s->mtp_h_nextn); FREE_BUF(s->trunk_h_batch);
    FREE_BUF(s->gdn_ssm_buf); FREE_BUF(s->gdn_conv_buf); FREE_BUF(s->gdn_conv_alt); FREE_BUF(s->ple_conv_buf);
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        FREE_BUF(s->qsa[qi].k_cache_bf16);
        FREE_BUF(s->qsa[qi].v_cache_bf16);
        FREE_BUF(s->qsa[qi].k_pool_f32);
        FREE_BUF(s->qsa[qi].k_raw_ring);
        FREE_BUF(s->qsa[qi].pos_ring);
    }
    FREE_BUF(s->grids_buf);
    FREE_BUF(s->f32_weights_buf);
    FREE_BUF(s->dummy_buf);
    for (int i = 0; i < s->n_wraps; i++) FREE_BUF(s->wraps[i].buf);
    for (int i = 0; i < s->n_tmp_wraps; i++) FREE_BUF(s->tmp_wraps[i].buf);
    #undef FREE_BUF
    pm_commit_residency();

    for (int i = 0; i < K_COUNT; i++) if (s->kernels[i]) pm_kernel_free(s->kernels[i]);
    if (s->module) pm_unload(s->module);
    if (s->vision_ready) qwen4_vision_free(&s->vision);
    qwen4_tokenizer_free(&s->tok);
    qwen4_gguf_close(&s->gguf);
    free(s);
}

void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    qwen4_harness_ckpt_clear(s);
    /* 1. Overwrite all QSA KV & indexer buffers via Metal GPU blit zero fill */
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        if (s->qsa[qi].k_cache_bf16) (void)pm_zero_buffer(s->qsa[qi].k_cache_bf16, 0, 0);
        if (s->qsa[qi].v_cache_bf16) (void)pm_zero_buffer(s->qsa[qi].v_cache_bf16, 0, 0);
        if (s->qsa[qi].k_pool_f32)   (void)pm_zero_buffer(s->qsa[qi].k_pool_f32, 0, 0);
        if (s->qsa[qi].k_raw_ring)   (void)pm_zero_buffer(s->qsa[qi].k_raw_ring, 0, 0);
        if (s->qsa[qi].pos_ring)     (void)pm_zero_buffer(s->qsa[qi].pos_ring, 0, 0);
        psionic_secure_zero(s->qsa[qi].last_q_raw, sizeof(s->qsa[qi].last_q_raw));
        s->qsa[qi].has_last_q = 0;
    }
    /* 2. Overwrite all recurrent states (gdn_ssm, gdn_conv, ple_conv, mtp_h_nextn, rings) */
    if (s->gdn_ssm_buf)      (void)pm_zero_buffer(s->gdn_ssm_buf, 0, 0);
    if (s->gdn_conv_buf)     (void)pm_zero_buffer(s->gdn_conv_buf, 0, 0);
    if (s->gdn_conv_alt)     (void)pm_zero_buffer(s->gdn_conv_alt, 0, 0);
    if (s->ple_conv_buf)     (void)pm_zero_buffer(s->ple_conv_buf, 0, 0);
    if (s->gdn_rank1_log[0]) (void)pm_zero_buffer(s->gdn_rank1_log[0], 0, 0);
    if (s->gdn_rank1_log[1]) (void)pm_zero_buffer(s->gdn_rank1_log[1], 0, 0);
    if (s->gdn_conv_ring)    (void)pm_zero_buffer(s->gdn_conv_ring, 0, 0);
    if (s->ple_conv_ring)    (void)pm_zero_buffer(s->ple_conv_ring, 0, 0);
    if (s->mtp_h_nextn)      (void)pm_zero_buffer(s->mtp_h_nextn, 0, 0);
    if (s->trunk_h_batch)    (void)pm_zero_buffer(s->trunk_h_batch, 0, 0);
    if (s->mtp_pend_h_buf)   (void)pm_zero_buffer(s->mtp_pend_h_buf, 0, 0);
    /* 3. Overwrite slot scratch activation and output logit slabs */
    if (s->toks_buf)      (void)pm_zero_buffer(s->toks_buf, 0, 0);
    if (s->mrope_buf)     (void)pm_zero_buffer(s->mrope_buf, 0, 0);
    if (s->tok_embd_buf)  (void)pm_zero_buffer(s->tok_embd_buf, 0, 0);
    if (s->res_hc_buf)    (void)pm_zero_buffer(s->res_hc_buf, 0, 0);
    if (s->hc_xn_buf)     (void)pm_zero_buffer(s->hc_xn_buf, 0, 0);
    if (s->cur_x_buf)     (void)pm_zero_buffer(s->cur_x_buf, 0, 0);
    if (s->block_out_buf) (void)pm_zero_buffer(s->block_out_buf, 0, 0);
    if (s->qkv_gate_buf)  (void)pm_zero_buffer(s->qkv_gate_buf, 0, 0);
    if (s->gdn_conv_out)  (void)pm_zero_buffer(s->gdn_conv_out, 0, 0);
    if (s->attn_cur_buf)  (void)pm_zero_buffer(s->attn_cur_buf, 0, 0);
    if (s->router_logits) (void)pm_zero_buffer(s->router_logits, 0, 0);
    if (s->logits_buf)    (void)pm_zero_buffer(s->logits_buf, 0, 0);
    if (s->verify_logits) (void)pm_zero_buffer(s->verify_logits, 0, 0);
    if (s->topk_val)      (void)pm_zero_buffer(s->topk_val, 0, 0);
    if (s->topk_idx)      (void)pm_zero_buffer(s->topk_idx, 0, 0);
    /* 4. Volatile wipe host-side token/sampling buffers */
    if (s->live_tokens && s->live_cap > 0) {
        psionic_secure_zero(s->live_tokens, (size_t)s->live_cap * sizeof(int32_t));
    }
    if (s->sample_probs && s->gguf.hp.n_vocab > 0) {
        psionic_secure_zero(s->sample_probs, (size_t)s->gguf.hp.n_vocab * sizeof(float));
    }
    s->logits_valid_at = -1;
    s->topk_valid_at = -1;
    s->batch_logits_ptr = NULL;
    s->batch_logits_at = -1;
    s->eos_fallback_latched = 0;
    if (s->argmax_eos_fb) (void)pm_zero_buffer(s->argmax_eos_fb, 0, 0);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    if (s->zdr_mode || s->cartridge_active) {
        ps_zero_slot_kv_and_act(s);
    } else if (s->live_tokens && s->live_len > 0) {
        /* non-ZDR fast reset keeps KV lazy; ZDR above wiped everything */
    }
    s->eos_fallback_latched = 0;
    s->pos = 0;
    s->live_len = 0;
    s->live_salt_id = s->cur_salt_id;
    s->mrope_pos = 0;
    s->mtp_pos = 0;
    s->mtp_mrope_pos = 0;
    s->mtp_pend_a = 0;
    s->gdn_pend_fold_a = 0;
    s->gdn_rank1_parity = 0;
    s->qsa_has_tree_mask = 0;
    s->trunk_has_tree = 0;
    s->qsa_repool_nb = 0;
    s->cur_x_bf16_ntok = 0;
    s->suffix_cooldown = 0;
    s->logits_valid_at = -1;
    s->topk_valid_at = -1;
    s->batch_logits_ptr = NULL;
    s->batch_logits_at = -1;
    s->ple_prev[0] = -1;
    s->ple_prev[1] = -1;
    s->dflash_pos = 0;
    s->dflash_min_pos = 0;
    s->dflash_pend_pos = 0;
    s->dflash_pend_n = 0;
    dflash_reset_supplement(s);
    if (s->lookup_ready && s->lookup_keys && s->lookup_ends) {
        coax_v_t_Q4PromptLookupState vls = { &s->lookup_state, 1 };
        coax_v_u64 vlk = { s->lookup_keys, 3 * QWEN4_LOOKUP_CAP };
        coax_v_u32 vle = { s->lookup_ends, 3 * QWEN4_LOOKUP_CAP };
        (void)q4_prompt_lookup_init(vls, QWEN4_LOOKUP_CAP, vlk, vle);
    }
    q4_ng_rebuild(s);
    if (s->gdn_ssm_buf && s->n_gdn > 0) {
        memset(pm_contents(s->gdn_ssm_buf), 0,
               (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float)));
    }
    if (s->gdn_conv_buf && s->n_gdn > 0) {
        memset(pm_contents(s->gdn_conv_buf), 0, (size_t)s->n_gdn * 8192u * 3u * sizeof(float));
    }
    if (s->gdn_conv_alt && s->n_gdn > 0) {
        memset(pm_contents(s->gdn_conv_alt), 0, (size_t)s->n_gdn * 8192u * 3u * sizeof(float));
    }
    if (s->ple_conv_buf) {
        memset(pm_contents(s->ple_conv_buf), 0, 8192u * 9u * sizeof(float));
    }
    if (s->mtp_h_nextn) memset(pm_contents(s->mtp_h_nextn), 0, 8192u * sizeof(float));
}

static void q4_invalidate_poisoned_resident_kv(Qwen4Session *s) {
    if (!s) return;
    for (int i = 0; i < QWEN4_MAX_SNAPS; i++) {
        if (s->snaps[i].valid && !s->snaps[i].has_kv_backup) {
            if (s->zdr_mode) s->prefix_zdr_zeroings++;
            free_snap_ex(&s->snaps[i], 1);
        }
    }
    s->live_len = 0;
    s->pos = 0;
    s->logits_valid_at = -1;
    s->topk_valid_at = -1;
    qwen4_session_reset(s);
    sess_err(s, "pipelined KV load-back failed");
}

const Qwen4EngineBudget *qwen4_session_budget(const Qwen4Session *s)    { return s ? &s->budget : NULL; }
const Qwen4GGUF         *qwen4_session_gguf(const Qwen4Session *s)      { return s ? &s->gguf : NULL; }
const Qwen4Tokenizer    *qwen4_session_tokenizer(const Qwen4Session *s) { return s ? &s->tok : NULL; }
const char              *qwen4_session_error(const Qwen4Session *s)     { return s ? s->last_err : ""; }
int                      qwen4_session_pos(const Qwen4Session *s)       { return s ? s->pos : 0; }
int                      qwen4_session_max_ctx(const Qwen4Session *s)   { return s ? s->max_ctx : 0; }
int                      qwen4_session_vocab_size(const Qwen4Session *s){ return s ? (int)s->gguf.hp.n_vocab : 0; }
int                      qwen4_session_hc_dim(const Qwen4Session *s)    { return s ? (int)(s->gguf.hp.n_embd * s->gguf.hp.hc_count) : 0; }
int                      qwen4_session_n_layers(const Qwen4Session *s)  { return s ? (int)s->gguf.hp.n_layer : 0; }
int                      qwen4_session_mtp_ready(const Qwen4Session *s) { return (s && (s->mtp_ready || s->dflash_ready)) ? 1 : 0; }
int                      qwen4_session_dflash_ready(const Qwen4Session *s) { return s ? s->dflash_ready : 0; }
int                      qwen4_session_vision_ready(const Qwen4Session *s) { return s ? s->vision_ready : 0; }
uint64_t                 qwen4_session_full_vocab_d2h_count(const Qwen4Session *s) { return s ? s->full_vocab_d2h_count : 0; }
void                     qwen4_session_set_spec_bypass(Qwen4Session *s, int bypass_drafter) {
    if (s) s->spec_bypass_drafter = bypass_drafter ? 1 : 0;
}
uint64_t                 qwen4_session_verify_prefill_attn_fallbacks(const Qwen4Session *s) {
    return s ? s->verify_prefill_attn_fallbacks : 0;
}
void                     qwen4_session_set_prefill_profile(Qwen4Session *s, int prefill_profile) {
    if (s) s->prefill_profile = (prefill_profile == 1) ? 1 : 0;
}
int                      qwen4_session_get_prefill_profile(const Qwen4Session *s) {
    return s ? s->prefill_profile : 0;
}
void                     qwen4_session_kernel_cache_telemetry(const Qwen4Session *s,
                                                              int *out_cache_hit,
                                                              double *out_compile_ms,
                                                              int *out_compile_workers) {
    (void)s;
    if (out_cache_hit) *out_cache_hit = pm_last_kernel_cache_hit();
    if (out_compile_ms) *out_compile_ms = pm_last_compile_ms();
    if (out_compile_workers) *out_compile_workers = pm_last_compile_workers();
}

static const float *qwen4_logits_raw_no_cnt(const Qwen4Session *s) {
    if (!s) return NULL;
    if (s->batch_logits_ptr && s->batch_logits_at == s->pos && s->logits_valid_at == s->pos) {
        return s->batch_logits_ptr;
    }
    return s->logits_buf ? (const float *)pm_contents(s->logits_buf) : NULL;
}

const float *qwen4_logits(const Qwen4Session *s) {
    if (!s) return NULL;
    ((Qwen4Session *)s)->full_vocab_d2h_count++;
    return qwen4_logits_raw_no_cnt(s);
}

int qwen4_peek_argmax(const Qwen4Session *s, int32_t *out_tok) {
    if (!s || !out_tok) return 0;
    if (s->batch_logits_at == s->pos && s->logits_valid_at == s->pos) {
        *out_tok = s->batch_argmax_id;
        return 1;
    }
    if (s->topk_valid_at == s->pos && s->topk_idx) {
        *out_tok = (int32_t)((const uint32_t *)pm_contents(s->topk_idx))[0];
        return 1;
    }
    return 0;
}

/* ---- Hybrid Prefix Cache Save & Restore (QSA KV + k_pool + 30 GDN + PLE + MTP!) ---- */

static int ensure_kv_capacity(Qwen4Session *s, int needed_ctx) {
    if (!s || needed_ctx <= s->kv_cap_ctx) return 0;
    if (q4_drain_load_fence(s) != 0) return -1;
    if (needed_ctx > s->max_ctx) return -1;
    int new_cap = ((needed_ctx + QWEN4_KV_PAGE_TOKENS - 1) / QWEN4_KV_PAGE_TOKENS) * QWEN4_KV_PAGE_TOKENS;
    if (new_cap < QWEN4_KV_PAGE_TOKENS) new_cap = QWEN4_KV_PAGE_TOKENS;
    if (new_cap > s->max_ctx) new_cap = s->max_ctx;
    int new_blocks = (new_cap + 3) / 4 + 4;

    const size_t tok_u16 = 2u * q4_kv_head_u16(s->kv_mode);
    const size_t kp_esz = s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t new_kv_b = (size_t)new_cap * tok_u16 * sizeof(uint16_t);
    const size_t new_kp_b = (size_t)new_blocks * 128u * kp_esz;
    const size_t new_sc_b = (size_t)QWEN4_SCORE_BATCH * (size_t)new_blocks * sizeof(uint32_t);

    PmBuffer new_sc = NULL;
    if (pm_alloc_unset(new_sc_b, &new_sc) != PM_OK) {
        sess_err(s, "kv_grow qsa_scores_buf failed for %d", new_cap);
        return -1;
    }

    int copy_pos = s->pos < s->kv_cap_ctx ? s->pos : s->kv_cap_ctx;
    int copy_blk = (copy_pos / 4) < s->kv_cap_blocks ? (copy_pos / 4) : s->kv_cap_blocks;
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        PmBuffer nk = NULL, nv = NULL, nkp = NULL;
        if (pm_alloc_unset(new_kv_b, &nk) != PM_OK ||
            pm_alloc_unset(new_kv_b, &nv) != PM_OK ||
            pm_alloc_unset(new_kp_b, &nkp) != PM_OK) {
            if (nk) pm_free(nk);
            if (nv) pm_free(nv);
            if (nkp) pm_free(nkp);
            pm_free(new_sc);
            sess_err(s, "kv_grow QSA allocation failed at %d", new_cap);
            return -1;
        }
        if (copy_pos > 0) {
            size_t cb = (size_t)copy_pos * tok_u16 * sizeof(uint16_t);
            memcpy(pm_contents(nk), pm_contents(s->qsa[qi].k_cache_bf16), cb);
            memcpy(pm_contents(nv), pm_contents(s->qsa[qi].v_cache_bf16), cb);
        }
        if (copy_blk > 0) {
            size_t pb = (size_t)copy_blk * 128u * kp_esz;
            memcpy(pm_contents(nkp), pm_contents(s->qsa[qi].k_pool_f32), pb);
        }
        pm_free(s->qsa[qi].k_cache_bf16);
        pm_free(s->qsa[qi].v_cache_bf16);
        pm_free(s->qsa[qi].k_pool_f32);
        s->qsa[qi].k_cache_bf16 = nk;
        s->qsa[qi].v_cache_bf16 = nv;
        s->qsa[qi].k_pool_f32   = nkp;
    }
    pm_free(s->qsa_scores_buf);
    s->qsa_scores_buf = new_sc;
    s->kv_cap_ctx = new_cap;
    s->kv_cap_blocks = new_blocks;
    q4_icb_invalidate(s);
    pm_commit_residency();
    return 0;
}

static int flush_mtp_pending(Qwen4Session *s) {
    if (!s || s->mtp_pend_a <= 0) return 0;
    int pa = s->mtp_pend_a;
    s->mtp_pend_a = 0;
    return run_mtp_chunk(s, s->mtp_pend_toks, NULL, s->mtp_pend_h_buf, 0,
                         s->mtp_pend_pos, s->mtp_pend_mrope, pa, 0, 0, NULL, 0, NULL, 0);
}

static int append_mtp_pending(Qwen4Session *s, int pos0, int mr0,
                              const int32_t *toks, const float *h_src, int count) {
    if (!s || count <= 0) return 0;
    if (s->mtp_pend_a > 0 &&
        (s->mtp_pend_pos + s->mtp_pend_a != pos0 || s->mtp_pend_mrope + s->mtp_pend_a != mr0 ||
         s->mtp_pend_a + count > QWEN4_MTP_PEND_CAP - 2)) {
        if (flush_mtp_pending(s) != 0) return -1;
    }
    int pa = s->mtp_pend_a;
    if (pa == 0) {
        s->mtp_pend_pos = pos0;
        s->mtp_pend_mrope = mr0;
    }
    const size_t hc_dim = (size_t)s->gguf.hp.n_embd * (size_t)s->gguf.hp.hc_count;
    float *h_dst = (float *)pm_contents(s->mtp_pend_h_buf) + (size_t)pa * hc_dim;
    memcpy(h_dst, h_src, (size_t)count * hc_dim * sizeof(float));
    for (int i = 0; i < count; i++) s->mtp_pend_toks[pa + i] = toks[i];
    s->mtp_pend_a = pa + count;
    return 0;
}

static size_t q4_snap_total_bytes(const Q4PrefixSnap *sn) {
    if (!sn || !sn->valid) return 0;
    size_t total = 0;
    if (sn->tokens && sn->pos > 0) total += (size_t)sn->pos * sizeof(int32_t);
    total += sn->ssm_bytes_alloc;
    total += sn->conv_bytes_alloc;
    if (sn->ple_conv) total += 8192u * 9u * sizeof(float);
    total += sn->tail_k_bytes_alloc;
    total += sn->tail_p_bytes_alloc;
    if (sn->mtp_h_nextn) total += 8192u * sizeof(float);
    total += sn->logits_bytes_alloc;
    if (sn->kv_k_bak) total += sn->kv_bytes_alloc;
    if (sn->kv_v_bak) total += sn->kv_bytes_alloc;
    if (sn->kpool_bak) total += sn->kp_bytes_alloc;
    if (sn->dflash_k_bak) total += sn->dflash_ring_bytes;
    if (sn->dflash_v_bak) total += sn->dflash_ring_bytes;
    return total;
}

int qwen4_prefix_slot_count(const Qwen4Session *s) {
    if (!s) return 0;
    return (s->active_snaps > 0 && s->active_snaps <= QWEN4_MAX_SNAPS) ? s->active_snaps : 4;
}

void qwen4_prefix_pool_stats(const Qwen4Session *s, Qwen4PrefixPoolStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!s) return;
    const int n_slots = qwen4_prefix_slot_count(s);
    const coax_rv_s32 live_rv = {
        s->live_tokens,
        (s->live_tokens && s->live_len > 0) ? (int64_t)s->live_len : 0
    };
    int g1_n = 0, g2_n = 0;
    size_t g1_bytes = 0, g2_bytes = 0;
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        if (!sn->valid || sn->pos <= 0 || !sn->tokens) continue;
        const coax_rv_s32 sn_rv = { sn->tokens, (int64_t)sn->pos };
        int kv_live = (s->live_tokens && s->live_len >= sn->pos &&
                       s->live_salt_id == sn->salt_id &&
                       q4_common_prefix_len(live_rv, sn_rv) == (int64_t)sn->pos) ? 1 : 0;
        size_t b = q4_snap_total_bytes(sn);
        if (kv_live) {
            g1_n++;
            g1_bytes += b;
        } else {
            g2_n++;
            g2_bytes += b;
        }
    }
    int pmax = s->prefix_max_tokens > 0 ? s->prefix_max_tokens : s->max_ctx;
    if (pmax <= 0 || pmax > QWEN4_SNAP_KV_MAX) pmax = QWEN4_SNAP_KV_MAX;
    out->max_tokens         = pmax;
    out->active_slots       = g1_n + g2_n;
    out->g1_slots           = g1_n;
    out->g2_slots           = g2_n;
    out->g1_budget_mb       = s->prefix_g1_budget_mb;
    out->g2_budget_mb       = s->prefix_g2_budget_mb;
    out->g1_used_mb         = (int64_t)(g1_bytes >> 20);
    out->g2_used_mb         = (int64_t)(g2_bytes >> 20);
    out->g1_hits            = s->prefix_g1_hits;
    out->g2_hits            = s->prefix_g2_hits;
    out->misses             = s->prefix_misses;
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

static int q4_snap_is_locked(const Q4PrefixSnap *sn) {
    return sn && (sn->lock_refs > 0 || sn->swa_lock_refs > 0 || sn->gdn_lock_refs > 0);
}

static void q4_free_snap_gdn_only(Q4PrefixSnap *sn, int zeroize) {
    if (!sn) return;
    if (zeroize) {
        if (sn->gdn_ssm && sn->ssm_bytes_alloc) psionic_secure_zero(sn->gdn_ssm, sn->ssm_bytes_alloc);
        if (sn->gdn_conv && sn->conv_bytes_alloc) psionic_secure_zero(sn->gdn_conv, sn->conv_bytes_alloc);
        if (sn->ple_conv) psionic_secure_zero(sn->ple_conv, 8192u * 9u * sizeof(float));
    }
    free(sn->gdn_ssm);
    free(sn->gdn_conv);
    free(sn->ple_conv);
    sn->gdn_ssm = NULL;
    sn->gdn_conv = NULL;
    sn->ple_conv = NULL;
    sn->ssm_bytes_alloc = 0;
    sn->conv_bytes_alloc = 0;
    sn->has_gdn_ckpt = 0;
}

void qwen4_session_set_hybrid_ckpt_level(Qwen4Session *s, int level) {
    if (!s || !q4_valid_checkpoints_level((int64_t)level)) return;
    s->hybrid_ckpt_level = level;
    if (level == 2) {
        const int n_slots = qwen4_prefix_slot_count(s);
        const int max_interior = (n_slots > 2) ? (n_slots / 2) : 1;
        coax_t_Q4HybridSlot hs[QWEN4_MAX_SNAPS];
        memset(hs, 0, sizeof(hs));
        for (int i = 0; i < n_slots; i++) {
            const Q4PrefixSnap *sn = &s->snaps[i];
            hs[i].valid         = sn->valid != 0;
            hs[i].pos           = sn->pos;
            hs[i].has_gdn_ckpt  = sn->has_gdn_ckpt != 0;
            hs[i].is_fork       = sn->is_fork != 0;
            hs[i].is_endpoint   = sn->is_endpoint != 0;
            hs[i].lock_refs     = sn->lock_refs;
            hs[i].swa_lock_refs = sn->swa_lock_refs;
            hs[i].gdn_lock_refs = sn->gdn_lock_refs;
            hs[i].last_used     = (int64_t)sn->last_used;
        }
        coax_v_t_Q4HybridSlot hv = { hs, (int64_t)n_slots };
        if (q4_prune_interior_gdn_checkpoints(hv, 2, (int64_t)max_interior) > 0) {
            for (int i = 0; i < n_slots; i++) {
                if (s->snaps[i].valid && s->snaps[i].has_gdn_ckpt && !hs[i].has_gdn_ckpt) {
                    q4_free_snap_gdn_only(&s->snaps[i], s->zdr_mode);
                }
            }
        }
    }
}

void qwen4_session_set_next_save_kind(Qwen4Session *s, int is_fork, int is_endpoint) {
    if (!s) return;
    s->next_save_hint_set = 1;
    s->next_save_is_fork = is_fork ? 1 : 0;
    s->next_save_is_endpoint = is_endpoint ? 1 : 0;
}

void qwen4_session_set_load_fence(Qwen4Session *s, PsionicLayerDoneCounter *fence) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    s->load_fence = fence;
}

int qwen4_session_drain_load_fence(Qwen4Session *s) {
    return q4_drain_load_fence(s);
}

Qwen4PrefixLockReceipt qwen4_prefix_lock_matched(Qwen4Session *s, uint64_t salt_id, int cached_tokens) {
    Qwen4PrefixLockReceipt out = { 0, -1, 0, 0, 0, 0 };
    if (!s || cached_tokens <= 0) return out;
    const int n_slots = qwen4_prefix_slot_count(s);
    int best = -1;
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        if (sn->valid && sn->salt_id == salt_id && sn->pos == cached_tokens) {
            if (best < 0 || sn->last_used > s->snaps[best].last_used) best = i;
        }
    }
    if (best < 0) return out;

    coax_t_Q4HybridSlot hs[QWEN4_MAX_SNAPS];
    memset(hs, 0, sizeof(hs));
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        hs[i].valid         = sn->valid != 0;
        hs[i].pos           = sn->pos;
        hs[i].swa_tokens    = 0;
        hs[i].has_gdn_ckpt  = sn->has_gdn_ckpt != 0;
        hs[i].is_fork       = sn->is_fork != 0;
        hs[i].is_endpoint   = sn->is_endpoint != 0;
        hs[i].lock_refs     = sn->lock_refs;
        hs[i].swa_lock_refs = sn->swa_lock_refs;
        hs[i].gdn_lock_refs = sn->gdn_lock_refs;
        hs[i].last_used     = (int64_t)sn->last_used;
        hs[i].expires_at_ms = sn->expires_at_ms;
        hs[i].request_tier  = sn->request_tier;
    }
    coax_v_t_Q4HybridSlot hv = { hs, (int64_t)n_slots };
    coax_t_Q4PrefixLockReceipt r = q4_prefix_inc_lock(hv, (int64_t)best, 0, 64);
    if (!r.valid) return out;
    s->snaps[best].lock_refs     = (int)hs[best].lock_refs;
    s->snaps[best].swa_lock_refs = (int)hs[best].swa_lock_refs;
    s->snaps[best].gdn_lock_refs = (int)hs[best].gdn_lock_refs;
    out.valid          = 1;
    out.anchor_slot    = (int)r.anchor_slot;
    out.full_kv_delta  = (int)r.full_kv_delta;
    out.swa_delta      = (int)r.swa_delta;
    out.gdn_slot_delta = (int)r.gdn_slot_delta;
    out.swa_floor      = (int)r.swa_floor;
    return out;
}

int qwen4_prefix_unlock(Qwen4Session *s, Qwen4PrefixLockReceipt receipt) {
    if (!s || !receipt.valid) return 0;
    const int n_slots = qwen4_prefix_slot_count(s);
    if (receipt.anchor_slot < 0 || receipt.anchor_slot >= n_slots) return 0;

    coax_t_Q4HybridSlot hs[QWEN4_MAX_SNAPS];
    memset(hs, 0, sizeof(hs));
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        hs[i].valid         = sn->valid != 0;
        hs[i].pos           = sn->pos;
        hs[i].swa_tokens    = 0;
        hs[i].has_gdn_ckpt  = sn->has_gdn_ckpt != 0;
        hs[i].lock_refs     = sn->lock_refs;
        hs[i].swa_lock_refs = sn->swa_lock_refs;
        hs[i].gdn_lock_refs = sn->gdn_lock_refs;
    }
    coax_v_t_Q4HybridSlot hv = { hs, (int64_t)n_slots };
    coax_t_Q4PrefixLockReceipt cr;
    cr.valid          = 1;
    cr.anchor_slot    = receipt.anchor_slot;
    cr.full_kv_delta  = receipt.full_kv_delta;
    cr.swa_delta      = receipt.swa_delta;
    cr.gdn_slot_delta = receipt.gdn_slot_delta;
    cr.swa_floor      = receipt.swa_floor;
    int32_t steps[3]  = { 0, 0, 0 };
    coax_v_s32 sv_st  = { steps, 3 };
    if (!q4_prefix_dec_lock(hv, cr, sv_st)) return 0;
    s->snaps[receipt.anchor_slot].lock_refs     = (int)hs[receipt.anchor_slot].lock_refs;
    s->snaps[receipt.anchor_slot].swa_lock_refs = (int)hs[receipt.anchor_slot].swa_lock_refs;
    s->snaps[receipt.anchor_slot].gdn_lock_refs = (int)hs[receipt.anchor_slot].gdn_lock_refs;
    return 1;
}

int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) {
    if (!s) return 0;
    if (!s->l3_pipelined_in_apply) (void)q4_drain_load_fence(s);
    int64_t eff_now = (now_ms > 0) ? now_ms : s->cur_now_ms;
    if (eff_now <= 0) return 0;
    const int n_slots = qwen4_prefix_slot_count(s);
    int swept = 0;
    for (int i = 0; i < n_slots; i++) {
        Q4PrefixSnap *sn = &s->snaps[i];
        if (!sn->valid || q4_snap_is_locked(sn)) continue;
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        m.valid = 1;
        m.pos = (int64_t)sn->pos;
        m.salt_id = sn->salt_id;
        m.expires_at_ms = sn->expires_at_ms;
        if (q4_slot_expired(m, eff_now)) {
            free_snap_ex(sn, 1);
            s->prefix_ttl_sweeps++;
            if (s->zdr_mode) s->prefix_zdr_zeroings++;
            swept++;
        }
    }
    return swept;
}

static void build_prefix_slot_views(const Qwen4Session *s,
                                    const int32_t *req_tokens, int req_len,
                                    int require_gdn,
                                    coax_t_Q4PrefixSlot out_slots[QWEN4_MAX_SNAPS]) {
    const int n_slots = qwen4_prefix_slot_count(s);
    const coax_rv_s32 req_rv = { req_tokens, req_tokens && req_len > 0 ? (int64_t)req_len : 0 };
    const coax_rv_s32 live_rv = { s->live_tokens, (s->live_tokens && s->live_len > 0) ? (int64_t)s->live_len : 0 };
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        if (sn->valid && sn->pos > 0 && sn->tokens && (!require_gdn || sn->has_gdn_ckpt)) {
            const coax_rv_s32 sn_rv = { sn->tokens, (int64_t)sn->pos };
            m.valid = 1;
            m.pos = (int64_t)sn->pos;
            m.last_used = (int64_t)sn->last_used;
            m.has_logits = sn->has_logits ? 1 : 0;
            m.has_kv_backup = sn->has_kv_backup ? 1 : 0;
            m.kv_live = (s->live_tokens && s->live_len >= sn->pos &&
                         s->live_salt_id == sn->salt_id &&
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
    if (!s) return;
    (void)q4_drain_load_fence(s);
    if (s->pos <= 0 || !s->live_tokens || s->live_len < s->pos || s->pos > QWEN4_SNAP_KV_MAX) return;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[QWEN4_MAX_SNAPS];
    _Bool live_matches[QWEN4_MAX_SNAPS];
    build_prefix_slot_views(s, s->live_tokens, s->pos, 1, slots);
    for (int i = 0; i < n_slots; i++) {
        live_matches[i] = (slots[i].valid && slots[i].common_prefix == slots[i].pos) ? 1 : 0;
    }
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    const coax_rv_bool matches_rv = { live_matches, (int64_t)n_slots };
    if (q4_resident_needs_backup_salted(slots_rv, (int64_t)n_slots, (int64_t)s->pos,
                                        s->live_salt_id, s->cur_now_ms, matches_rv)) {
        uint64_t saved_req_salt = s->cur_salt_id;
        s->cur_salt_id = s->live_salt_id;
        qwen4_prefix_save(s, s->live_tokens, s->pos);
        s->cur_salt_id = saved_req_salt;
    }
}

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s) return;
    const int is_fork     = s->next_save_hint_set ? s->next_save_is_fork : 0;
    const int is_endpoint = s->next_save_hint_set ? s->next_save_is_endpoint : 1;
    s->next_save_hint_set = 0;
    s->next_save_is_fork = 0;
    s->next_save_is_endpoint = 0;

    if (!s->l3_pipelined_in_apply) {
        if (q4_drain_load_fence(s) != 0) return;
    }
    if (!tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx) return;
    if (flush_mtp_pending(s) != 0) return;
    if (flush_dflash_pending(s) != 0) return;
    if (flush_gdn_lazy_fold(s) != 0) return;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);

    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[QWEN4_MAX_SNAPS];
    build_prefix_slot_views(s, tokens, n_tokens, 0, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    int64_t reserve_slots = ((int64_t)n_slots * (int64_t)s->local_kv_reserve_percent) / 100;
    coax_t_Q4PrefixSavePlan plan = q4_prefix_plan_save_tiered(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, (int64_t)s->max_ctx,
        s->cur_salt_id, s->cur_now_ms, (int64_t)s->cur_request_tier, reserve_slots);
    if (plan.action == 0 || plan.slot < 0 || plan.slot >= n_slots) return;
    int slot = (int)plan.slot;
    int did_evict = (plan.action == 4) ? 1 : 0;

    if (plan.action == 1 && q4_snap_is_locked(&s->snaps[slot]) && s->snaps[slot].has_gdn_ckpt) {
        s->snaps[slot].last_used = ++s->snap_clock;
        if (is_fork) s->snaps[slot].is_fork = 1;
        if (is_endpoint) s->snaps[slot].is_endpoint = 1;
        return;
    }

    const int lvl = (s->hybrid_ckpt_level == 3) ? 3 : 2;
    const int max_interior = (n_slots > 2) ? (n_slots / 2) : 1;

    if (did_evict || q4_snap_is_locked(&s->snaps[slot])) {
        int alt = -1;
        did_evict = 0;
        for (int i = 0; i < n_slots; i++) {
            if (!s->snaps[i].valid) { alt = i; break; }
        }
        if (alt < 0 && lvl == 2) {
            /* Under level 2, prefer evicting unlocked interior slots whose GDN checkpoint was already pruned */
            for (int i = 0; i < n_slots; i++) {
                const Q4PrefixSnap *sn = &s->snaps[i];
                if (sn->valid && !q4_snap_is_locked(sn) && !sn->has_gdn_ckpt) {
                    if (alt < 0 || sn->request_tier < s->snaps[alt].request_tier ||
                        (sn->request_tier == s->snaps[alt].request_tier && sn->last_used < s->snaps[alt].last_used)) {
                        alt = i;
                    }
                }
            }
            if (alt >= 0) did_evict = 1;
        }
        if (alt < 0) {
            coax_t_Q4HybridSlot hs[QWEN4_MAX_SNAPS];
            memset(hs, 0, sizeof(hs));
            for (int i = 0; i < n_slots; i++) {
                const Q4PrefixSnap *sn = &s->snaps[i];
                hs[i].valid         = sn->valid != 0;
                hs[i].pos           = sn->pos;
                hs[i].swa_tokens    = 0;
                hs[i].has_gdn_ckpt  = sn->has_gdn_ckpt != 0;
                hs[i].is_fork       = sn->is_fork != 0;
                hs[i].is_endpoint   = sn->is_endpoint != 0;
                hs[i].lock_refs     = sn->lock_refs;
                hs[i].swa_lock_refs = sn->swa_lock_refs;
                hs[i].gdn_lock_refs = sn->gdn_lock_refs;
                hs[i].last_used     = (int64_t)sn->last_used;
                hs[i].expires_at_ms = sn->expires_at_ms;
                hs[i].request_tier  = sn->request_tier;
            }
            coax_v_t_Q4HybridSlot hv = { hs, (int64_t)n_slots };
            coax_t_Q4KvSupply sup = { 0, 0, 0, 0 };
            coax_t_Q4KvDemand dem = { 1, 0, 0, 1 };
            int32_t victims[8] = { 0 };
            coax_v_s32 vv = { victims, 8 };
            coax_t_Q4DemandEvictResult ev = q4_prefix_plan_evict_demand(
                hv, (int64_t)n_slots, s->cur_now_ms, (int64_t)s->cur_request_tier,
                reserve_slots, sup, dem, vv);
            if (!ev.satisfied || ev.n_evicted <= 0) return;
            alt = (int)victims[0];
            did_evict = 1;
        }
        slot = alt;
    }

    int interior_cnt = 0;
    for (int i = 0; i < n_slots; i++) {
        if (i != slot && s->snaps[i].valid && s->snaps[i].has_gdn_ckpt &&
            !s->snaps[i].is_fork && !s->snaps[i].is_endpoint) {
            interior_cnt++;
        }
    }
    const int keep_gdn = q4_should_retain_gdn_checkpoint(
        (int64_t)lvl, is_fork != 0, is_endpoint != 0,
        (int64_t)interior_cnt, (int64_t)max_interior) ? 1 : 0;

    Q4PrefixSnap next_sn;
    memset(&next_sn, 0, sizeof(next_sn));

    size_t ssm_n = (size_t)s->n_gdn * 32u * 128u * 128u;
    size_t ssm_esz = s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t conv_n = (size_t)s->n_gdn * 8192u * 3u;
    size_t ple_n = 8192u * 9u;
    size_t tail_k_n = (size_t)s->n_qsa_all * 4u * 128u;
    size_t tail_p_n = (size_t)s->n_qsa_all * 4u * 3u;
    size_t V = (size_t)s->gguf.hp.n_vocab;

    next_sn.tokens       = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (keep_gdn) {
        next_sn.gdn_ssm  = (float *)malloc(ssm_n * ssm_esz);
        next_sn.gdn_conv = (float *)malloc(conv_n * sizeof(float));
        next_sn.ple_conv = (float *)malloc(ple_n * sizeof(float));
    }
    next_sn.qsa_tail_k   = (float *)malloc(tail_k_n * sizeof(float));
    next_sn.qsa_tail_pos = (uint32_t *)malloc(tail_p_n * sizeof(uint32_t));
    if (s->mtp_ready) next_sn.mtp_h_nextn = (float *)malloc(8192u * sizeof(float));
    if (s->logits_valid_at == n_tokens) next_sn.logits = (float *)malloc(V * sizeof(float));

    next_sn.ssm_bytes_alloc    = keep_gdn ? (ssm_n * ssm_esz) : 0;
    next_sn.conv_bytes_alloc   = keep_gdn ? (conv_n * sizeof(float)) : 0;
    next_sn.tail_k_bytes_alloc = tail_k_n * sizeof(float);
    next_sn.tail_p_bytes_alloc = tail_p_n * sizeof(uint32_t);
    next_sn.logits_bytes_alloc = next_sn.logits ? (V * sizeof(float)) : 0;

    if (!next_sn.tokens ||
        (keep_gdn && (!next_sn.gdn_ssm || !next_sn.gdn_conv || !next_sn.ple_conv)) ||
        !next_sn.qsa_tail_k || !next_sn.qsa_tail_pos || (s->mtp_ready && !next_sn.mtp_h_nextn)) {
        free_snap_ex(&next_sn, s->zdr_mode);
        return;
    }

    memcpy(next_sn.tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    if (keep_gdn) {
        memcpy(next_sn.gdn_ssm, pm_contents(s->gdn_ssm_buf), ssm_n * ssm_esz);
        memcpy(next_sn.gdn_conv, pm_contents(s->gdn_conv_buf), conv_n * sizeof(float));
        memcpy(next_sn.ple_conv, pm_contents(s->ple_conv_buf), ple_n * sizeof(float));
    }
    next_sn.has_gdn_ckpt = keep_gdn;
    next_sn.is_fork      = is_fork;
    next_sn.is_endpoint  = is_endpoint;
    next_sn.ple_prev[0]  = s->ple_prev[0];
    next_sn.ple_prev[1]  = s->ple_prev[1];

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
        int base_pos = qpos & ~3;
        const float *kr = (const float *)pm_contents(s->qsa[qi].k_raw_ring);
        const uint32_t *pr = (const uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(next_sn.qsa_tail_k + ((size_t)qi * 4u + (size_t)m) * 128u, kr + (size_t)rs * 128u, 128u * sizeof(float));
            memcpy(next_sn.qsa_tail_pos + ((size_t)qi * 4u + (size_t)m) * 3u, pr + (size_t)rs * 3u, 3u * sizeof(uint32_t));
        }
    }

    if (s->mtp_ready) {
        next_sn.mtp_pos = s->mtp_pos;
        next_sn.mtp_mrope_pos = s->mtp_mrope_pos;
        memcpy(next_sn.mtp_h_nextn, pm_contents(s->mtp_h_nextn), 8192u * sizeof(float));
    }
    if (s->dflash_ready) {
        const size_t rb = 5u * 2048u * 256u * sizeof(uint16_t);
        next_sn.dflash_k_bak = (uint16_t *)malloc(rb);
        next_sn.dflash_v_bak = (uint16_t *)malloc(rb);
        if (next_sn.dflash_k_bak && next_sn.dflash_v_bak) {
            memcpy(next_sn.dflash_k_bak, pm_contents(s->dflash_k_ring_buf), rb);
            memcpy(next_sn.dflash_v_bak, pm_contents(s->dflash_v_ring_buf), rb);
            next_sn.has_dflash_ring = 1;
            next_sn.dflash_pos = s->dflash_pos;
            next_sn.dflash_min_pos = s->dflash_min_pos;
            next_sn.dflash_ring_bytes = rb;
        }
    }
    if (next_sn.logits) {
        memcpy(next_sn.logits, qwen4_logits_raw_no_cnt(s), V * sizeof(float));
        next_sn.has_logits = 1;
    }

    const int kv_max = (s->prefix_max_tokens > 0 && s->prefix_max_tokens <= QWEN4_SNAP_KV_MAX)
                           ? s->prefix_max_tokens : QWEN4_SNAP_KV_MAX;
    if (!s->l3_skip_dram_kv && !s->l3_pipelined_in_apply && plan.save_kv_backup && n_tokens <= kv_max) {
        const size_t tok_u16 = 2u * q4_kv_head_u16(s->kv_mode);
        const size_t kp_esz = s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
        size_t kv_elems = (size_t)s->n_qsa_all * (size_t)n_tokens * tok_u16;
        size_t kp_blocks = (size_t)(n_tokens / 4);
        size_t kp_elems = (size_t)s->n_qsa_all * kp_blocks * 128u;
        next_sn.kv_k_bak = (uint16_t *)malloc(kv_elems * sizeof(uint16_t));
        next_sn.kv_v_bak = (uint16_t *)malloc(kv_elems * sizeof(uint16_t));
        next_sn.kpool_bak = kp_elems > 0 ? malloc(kp_elems * kp_esz) : NULL;
        if (next_sn.kv_k_bak && next_sn.kv_v_bak && (kp_elems == 0 || next_sn.kpool_bak)) {
            for (int qi = 0; qi < s->n_qsa_all; qi++) {
                int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
                if (qpos > 0) {
                    memcpy(next_sn.kv_k_bak + (size_t)qi * (size_t)n_tokens * tok_u16,
                           pm_contents(s->qsa[qi].k_cache_bf16), (size_t)qpos * tok_u16 * sizeof(uint16_t));
                    memcpy(next_sn.kv_v_bak + (size_t)qi * (size_t)n_tokens * tok_u16,
                           pm_contents(s->qsa[qi].v_cache_bf16), (size_t)qpos * tok_u16 * sizeof(uint16_t));
                }
                int qb = qpos / 4;
                if (qb > 0 && next_sn.kpool_bak) {
                    memcpy((uint8_t *)next_sn.kpool_bak + (size_t)qi * kp_blocks * 128u * kp_esz,
                           pm_contents(s->qsa[qi].k_pool_f32), (size_t)qb * 128u * kp_esz);
                }
            }
            next_sn.has_kv_backup = 1;
            next_sn.kv_bytes_alloc = kv_elems * sizeof(uint16_t);
            next_sn.kp_bytes_alloc = kp_elems * kp_esz;
        }
    }

    next_sn.pos = n_tokens;
    next_sn.mrope_pos = s->mrope_pos;
    next_sn.last_used = ++s->snap_clock;
    next_sn.salt_id = s->cur_salt_id;
    next_sn.expires_at_ms = (s->cache_ttl_ms > 0 && s->cur_now_ms > 0) ? (s->cur_now_ms + s->cache_ttl_ms) : 0;
    next_sn.request_tier = s->cur_request_tier;
    next_sn.valid = 1;
    s->live_salt_id = s->cur_salt_id;

    if (did_evict) s->prefix_evictions++;
    if (s->snaps[slot].valid && s->zdr_mode) s->prefix_zdr_zeroings++;
    free_snap_ex(&s->snaps[slot], s->zdr_mode);
    s->snaps[slot] = next_sn;

    if (lvl == 2) {
        coax_t_Q4HybridSlot hs[QWEN4_MAX_SNAPS];
        memset(hs, 0, sizeof(hs));
        for (int i = 0; i < n_slots; i++) {
            const Q4PrefixSnap *sn = &s->snaps[i];
            hs[i].valid         = sn->valid != 0;
            hs[i].pos           = sn->pos;
            hs[i].has_gdn_ckpt  = sn->has_gdn_ckpt != 0;
            hs[i].is_fork       = sn->is_fork != 0;
            hs[i].is_endpoint   = sn->is_endpoint != 0;
            hs[i].lock_refs     = sn->lock_refs;
            hs[i].swa_lock_refs = sn->swa_lock_refs;
            hs[i].gdn_lock_refs = sn->gdn_lock_refs;
            hs[i].last_used     = (int64_t)sn->last_used;
        }
        coax_v_t_Q4HybridSlot hv = { hs, (int64_t)n_slots };
        if (q4_prune_interior_gdn_checkpoints(hv, 2, (int64_t)max_interior) > 0) {
            for (int i = 0; i < n_slots; i++) {
                if (s->snaps[i].valid && s->snaps[i].has_gdn_ckpt && !hs[i].has_gdn_ckpt) {
                    q4_free_snap_gdn_only(&s->snaps[i], s->zdr_mode);
                }
            }
        }
    }
}

int qwen4_prefix_query_match(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) return 0;
    if (q4_drain_load_fence(s) != 0) return 0;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[QWEN4_MAX_SNAPS];
    build_prefix_slot_views(s, tokens, n_tokens, 1, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, 64,
        s->cur_salt_id, s->cur_now_ms);
    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) return 0;
    return (int)plan.cached_tokens;
}

static void *q4_g2_async_load_main(void *varg) {
    Q4G2AsyncCtx *ctx = (Q4G2AsyncCtx *)varg;
    Qwen4Session *s = ctx->sess;
    const Q4PrefixSnap *sn = ctx->snap;
    const int sp = ctx->sp;
    const size_t tok_u16 = 2u * q4_kv_head_u16(s->kv_mode);
    const size_t kp_esz = s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t kp_blocks = (size_t)(sp / 4);
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? sp : sn->mtp_pos;
        if (qpos > 0) {
            memcpy(pm_contents(s->qsa[qi].k_cache_bf16),
                   sn->kv_k_bak + (size_t)qi * (size_t)sp * tok_u16, (size_t)qpos * tok_u16 * sizeof(uint16_t));
            memcpy(pm_contents(s->qsa[qi].v_cache_bf16),
                   sn->kv_v_bak + (size_t)qi * (size_t)sp * tok_u16, (size_t)qpos * tok_u16 * sizeof(uint16_t));
        }
        int qb = qpos / 4;
        if (qb > 0 && sn->kpool_bak) {
            memcpy(pm_contents(s->qsa[qi].k_pool_f32),
                   (const uint8_t *)sn->kpool_bak + (size_t)qi * kp_blocks * 128u * kp_esz, (size_t)qb * 128u * kp_esz);
        }
        if (s->load_fence) {
            (void)psionic_layer_done_complete_block(s->load_fence, qi, 0);
        }
    }
    return NULL;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s) return 0;
    if (q4_drain_load_fence(s) != 0) return 0;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    if (!tokens || n_tokens <= 0) {
        qwen4_prefix_preserve_resident(s);
        qwen4_session_reset(s);
        return 0;
    }

    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[QWEN4_MAX_SNAPS];
    build_prefix_slot_views(s, tokens, n_tokens, 1, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, 1,
        s->cur_salt_id, s->cur_now_ms);

    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) {
        s->prefix_misses++;
        if (plan.preserve_resident) qwen4_prefix_preserve_resident(s);
        qwen4_session_reset(s);
        return 0;
    }

    const double t_restore0 = q4_now_ms();
    int best = (int)plan.slot;
    int best_live_kv = !plan.need_kv_upload;
    s->snaps[best].last_used = ++s->snap_clock;
    if (plan.preserve_resident && n_slots > 1) {
        qwen4_prefix_preserve_resident(s);
    }

    Q4PrefixSnap *sn = &s->snaps[best];
    int sp = sn->pos;
    if (ensure_kv_capacity(s, sp) != 0) return 0;
    size_t ssm_n = (size_t)s->n_gdn * 32u * 128u * 128u;
    size_t ssm_esz = s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t conv_n = (size_t)s->n_gdn * 8192u * 3u;
    size_t ple_n = 8192u * 9u;

    memcpy(pm_contents(s->gdn_ssm_buf), sn->gdn_ssm, ssm_n * ssm_esz);
    memcpy(pm_contents(s->gdn_conv_buf), sn->gdn_conv, conv_n * sizeof(float));
    memcpy(pm_contents(s->ple_conv_buf), sn->ple_conv, ple_n * sizeof(float));
    s->gdn_pend_fold_a = 0;
    s->ple_prev[0] = sn->ple_prev[0];
    s->ple_prev[1] = sn->ple_prev[1];

    if (!best_live_kv && sn->has_kv_backup) {
        if (s->load_fence && s->n_qsa_all > 0 &&
            psionic_layer_done_reset(s->load_fence, s->n_qsa_all, 1) == 0) {
            s->g2_load_ctx = (Q4G2AsyncCtx){ s, sn, sp };
            s->load_fence_stride = 1;
            s->load_fence_armed = 1;
            if (pthread_create(&s->g2_load_thr, NULL, q4_g2_async_load_main, &s->g2_load_ctx) == 0) {
                s->g2_load_active = 1;
            } else {
                (void)q4_g2_async_load_main(&s->g2_load_ctx);
                s->load_fence_armed = 0;
            }
        } else {
            Q4G2AsyncCtx sync_ctx = { s, sn, sp };
            (void)q4_g2_async_load_main(&sync_ctx);
        }
        (void)record_live_tokens(s, 0, sn->tokens, sp);
    } else {
        s->live_len = sp;
        q4_ng_rebuild(s);
        if (s->dflash_ready && sn->tokens) {
            dflash_reset_supplement(s);
            dflash_note_tokens(s, sn->tokens, sp);
        }
    }

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? sp : sn->mtp_pos;
        int base_pos = qpos & ~3;
        float *kr = (float *)pm_contents(s->qsa[qi].k_raw_ring);
        uint32_t *pr = (uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(kr + (size_t)rs * 128u, sn->qsa_tail_k + ((size_t)qi * 4u + (size_t)m) * 128u, 128u * sizeof(float));
            memcpy(pr + (size_t)rs * 3u, sn->qsa_tail_pos + ((size_t)qi * 4u + (size_t)m) * 3u, 3u * sizeof(uint32_t));
        }
    }

    s->pos = sp;
    s->mrope_pos = sn->mrope_pos;
    s->mtp_pend_a = 0;
    s->dflash_pend_n = 0;
    s->qsa_repool_nb = 0;
    if (s->mtp_ready) {
        s->mtp_pos = sn->mtp_pos;
        s->mtp_mrope_pos = sn->mtp_mrope_pos;
        memcpy(pm_contents(s->mtp_h_nextn), sn->mtp_h_nextn, 8192u * sizeof(float));
    }
    if (s->dflash_ready) {
        if (sn->has_dflash_ring && sn->dflash_k_bak && sn->dflash_v_bak) {
            const size_t rb = 5u * 2048u * 256u * sizeof(uint16_t);
            memcpy(pm_contents(s->dflash_k_ring_buf), sn->dflash_k_bak, rb);
            memcpy(pm_contents(s->dflash_v_ring_buf), sn->dflash_v_bak, rb);
            s->dflash_pos = sn->dflash_pos;
            s->dflash_min_pos = sn->dflash_min_pos;
        } else {
            s->dflash_pos = sp;
            s->dflash_min_pos = sp;
        }
    }
    if (sn->has_logits && sn->logits) {
        memcpy(pm_contents(s->logits_buf), sn->logits, (size_t)s->gguf.hp.n_vocab * sizeof(float));
        s->logits_valid_at = sp;
    } else {
        s->logits_valid_at = -1;
    }
    s->topk_valid_at = -1;
    s->batch_logits_ptr = NULL;
    s->batch_logits_at = -1;
    s->live_salt_id = sn->salt_id;
    sn->last_used = ++s->snap_clock;
    {
        const double restore_ms = q4_now_ms() - t_restore0;
        if (best_live_kv) {
            s->prefix_g1_hits++;
            s->prefix_last_g1_ms = restore_ms;
        } else {
            s->prefix_g2_hits++;
            s->prefix_last_g2_ms = restore_ms;
        }
    }
    return sp;
}

/* ---- In-Decoder Harness Tier-3 Checkpoints & Zero-Sync Anatomy Probes (psionic#1263 / #1264) ---- */

static void free_harness_ckpt(Q4HarnessCkpt *ck, int zeroize) {
    if (!ck) return;
    if (zeroize) {
        if (ck->gdn_ssm && ck->gdn_ssm_bytes) psionic_secure_zero(ck->gdn_ssm, ck->gdn_ssm_bytes);
        if (ck->gdn_conv && ck->gdn_conv_bytes) psionic_secure_zero(ck->gdn_conv, ck->gdn_conv_bytes);
        if (ck->ple_conv && ck->ple_conv_bytes) psionic_secure_zero(ck->ple_conv, ck->ple_conv_bytes);
        if (ck->logits && ck->logits_bytes) psionic_secure_zero(ck->logits, ck->logits_bytes);
    }
    free(ck->gdn_ssm);
    free(ck->gdn_conv);
    free(ck->ple_conv);
    free(ck->qsa_tail_k);
    free(ck->qsa_tail_pos);
    free(ck->mtp_h_nextn);
    free(ck->dflash_k_bak);
    free(ck->dflash_v_bak);
    free(ck->logits);
    memset(ck, 0, sizeof(*ck));
}

void qwen4_harness_ckpt_clear(Qwen4Session *s) {
    if (!s) return;
    for (int i = 0; i < QWEN4_HARNESS_CKPTS; i++) {
        free_harness_ckpt(&s->harness_ckpts[i], s->zdr_mode);
    }
    for (int i = 0; i < QWEN4_GDN_ANAT_RING; i++) {
        if (s->gdn_anatomy.slots[i]) {
            if (s->zdr_mode) psionic_secure_zero(s->gdn_anatomy.slots[i], 128u * 128u * sizeof(float));
            free(s->gdn_anatomy.slots[i]);
            s->gdn_anatomy.slots[i] = NULL;
        }
    }
    s->gdn_anatomy.head = 0;
    s->gdn_anatomy.count = 0;
}

int qwen4_harness_ckpt_save(Qwen4Session *s, int slot, int seq_pos) {
    if (!s || slot < 0 || slot >= QWEN4_HARNESS_CKPTS) return -1;
    if (q4_drain_load_fence(s) != 0) return -1;
    if (flush_mtp_pending(s) != 0) return -1;
    if (flush_dflash_pending(s) != 0) return -1;
    if (flush_gdn_lazy_fold(s) != 0) return -1;
    if (seq_pos >= 0 && seq_pos != s->pos) return -1;

    Q4HarnessCkpt *ck = &s->harness_ckpts[slot];
    const size_t ssm_esz = s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t ssm_b   = (size_t)s->n_gdn * 32u * 128u * 128u * ssm_esz;
    const size_t conv_b  = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    const size_t ple_b   = 8192u * 9u * sizeof(float);
    const size_t tailk_b = (size_t)s->n_qsa_all * 4u * 128u * sizeof(float);
    const size_t tailp_b = (size_t)s->n_qsa_all * 4u * 3u * sizeof(uint32_t);
    const size_t V       = (size_t)s->gguf.hp.n_vocab;
    const size_t log_b   = V * sizeof(float);

    if (!ck->gdn_ssm || ck->gdn_ssm_bytes != ssm_b) {
        free(ck->gdn_ssm);
        ck->gdn_ssm = (float *)malloc(ssm_b);
        ck->gdn_ssm_bytes = ck->gdn_ssm ? ssm_b : 0;
    }
    if (!ck->gdn_conv || ck->gdn_conv_bytes != conv_b) {
        free(ck->gdn_conv);
        ck->gdn_conv = (float *)malloc(conv_b);
        ck->gdn_conv_bytes = ck->gdn_conv ? conv_b : 0;
    }
    if (!ck->ple_conv || ck->ple_conv_bytes != ple_b) {
        free(ck->ple_conv);
        ck->ple_conv = (float *)malloc(ple_b);
        ck->ple_conv_bytes = ck->ple_conv ? ple_b : 0;
    }
    if (!ck->qsa_tail_k) ck->qsa_tail_k = (float *)malloc(tailk_b);
    if (!ck->qsa_tail_pos) ck->qsa_tail_pos = (uint32_t *)malloc(tailp_b);
    if (s->mtp_ready && !ck->mtp_h_nextn) ck->mtp_h_nextn = (float *)malloc(8192u * sizeof(float));
    if (!ck->logits || ck->logits_bytes != log_b) {
        free(ck->logits);
        ck->logits = (float *)malloc(log_b);
        ck->logits_bytes = ck->logits ? log_b : 0;
    }

    if (!ck->gdn_ssm || !ck->gdn_conv || !ck->ple_conv || !ck->qsa_tail_k || !ck->qsa_tail_pos ||
        (s->mtp_ready && !ck->mtp_h_nextn) || !ck->logits) {
        free_harness_ckpt(ck, s->zdr_mode);
        return -1;
    }

    const int sp = s->pos;
    memcpy(ck->gdn_ssm, pm_contents(s->gdn_ssm_buf), ssm_b);
    memcpy(ck->gdn_conv, pm_contents(s->gdn_conv_buf), conv_b);
    memcpy(ck->ple_conv, pm_contents(s->ple_conv_buf), ple_b);
    ck->ple_prev[0] = s->ple_prev[0];
    ck->ple_prev[1] = s->ple_prev[1];

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? sp : s->mtp_pos;
        int base_pos = qpos & ~3;
        const float *kr = (const float *)pm_contents(s->qsa[qi].k_raw_ring);
        const uint32_t *pr = (const uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(ck->qsa_tail_k + ((size_t)qi * 4u + (size_t)m) * 128u, kr + (size_t)rs * 128u, 128u * sizeof(float));
            memcpy(ck->qsa_tail_pos + ((size_t)qi * 4u + (size_t)m) * 3u, pr + (size_t)rs * 3u, 3u * sizeof(uint32_t));
        }
    }

    if (s->mtp_ready) {
        ck->mtp_pos = s->mtp_pos;
        ck->mtp_mrope_pos = s->mtp_mrope_pos;
        memcpy(ck->mtp_h_nextn, pm_contents(s->mtp_h_nextn), 8192u * sizeof(float));
    }
    if (s->dflash_ready) {
        const size_t rb = 5u * 2048u * 256u * sizeof(uint16_t);
        if (!ck->dflash_k_bak || !ck->dflash_v_bak || ck->dflash_ring_bytes != rb) {
            free(ck->dflash_k_bak);
            free(ck->dflash_v_bak);
            ck->dflash_k_bak = (uint16_t *)malloc(rb);
            ck->dflash_v_bak = (uint16_t *)malloc(rb);
            ck->dflash_ring_bytes = (ck->dflash_k_bak && ck->dflash_v_bak) ? rb : 0;
        }
        if (ck->dflash_k_bak && ck->dflash_v_bak) {
            memcpy(ck->dflash_k_bak, pm_contents(s->dflash_k_ring_buf), rb);
            memcpy(ck->dflash_v_bak, pm_contents(s->dflash_v_ring_buf), rb);
            ck->has_dflash_ring = 1;
            ck->dflash_pos = s->dflash_pos;
            ck->dflash_min_pos = s->dflash_min_pos;
        } else {
            ck->has_dflash_ring = 0;
        }
    }
    if (s->logits_valid_at == sp && s->logits_buf) {
        memcpy(ck->logits, qwen4_logits_raw_no_cnt(s), log_b);
        ck->has_logits = 1;
    } else {
        ck->has_logits = 0;
    }
    if (s->topk_valid_at == sp && s->topk_val && s->topk_idx && s->topk_rsum) {
        memcpy(ck->topk_val, pm_contents(s->topk_val), QWEN4_TOPK_K * sizeof(float));
        memcpy(ck->topk_idx, pm_contents(s->topk_idx), QWEN4_TOPK_K * sizeof(uint32_t));
        ck->topk_rsum = ((const float *)pm_contents(s->topk_rsum))[0];
        ck->has_topk = 1;
    } else {
        ck->has_topk = 0;
    }

    ck->pos = sp;
    ck->mrope_pos = s->mrope_pos;
    ck->live_len = s->live_len;
    ck->valid = 1;
    return 0;
}

int qwen4_harness_ckpt_restore(Qwen4Session *s, int slot, int *out_seq_pos) {
    if (!s || slot < 0 || slot >= QWEN4_HARNESS_CKPTS) return -1;
    if (q4_drain_load_fence(s) != 0) return -1;
    Q4HarnessCkpt *ck = &s->harness_ckpts[slot];
    if (!ck->valid || ck->pos < 0 || ck->pos > s->pos) return -1;
    if (flush_mtp_pending(s) != 0) return -1;
    if (flush_dflash_pending(s) != 0) return -1;
    if (flush_gdn_lazy_fold(s) != 0) return -1;

    const int sp = ck->pos;
    memcpy(pm_contents(s->gdn_ssm_buf), ck->gdn_ssm, ck->gdn_ssm_bytes);
    memcpy(pm_contents(s->gdn_conv_buf), ck->gdn_conv, ck->gdn_conv_bytes);
    memcpy(pm_contents(s->ple_conv_buf), ck->ple_conv, ck->ple_conv_bytes);
    s->gdn_pend_fold_a = 0;
    s->ple_prev[0] = ck->ple_prev[0];
    s->ple_prev[1] = ck->ple_prev[1];

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? sp : ck->mtp_pos;
        int base_pos = qpos & ~3;
        float *kr = (float *)pm_contents(s->qsa[qi].k_raw_ring);
        uint32_t *pr = (uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(kr + (size_t)rs * 128u, ck->qsa_tail_k + ((size_t)qi * 4u + (size_t)m) * 128u, 128u * sizeof(float));
            memcpy(pr + (size_t)rs * 3u, ck->qsa_tail_pos + ((size_t)qi * 4u + (size_t)m) * 3u, 3u * sizeof(uint32_t));
        }
    }

    s->pos = sp;
    s->mrope_pos = ck->mrope_pos;
    s->live_len = ck->live_len <= sp ? ck->live_len : sp;
    q4_ng_rebuild(s);
    s->mtp_pend_a = 0;
    s->dflash_pend_n = 0;

    if (s->mtp_ready && ck->mtp_h_nextn) {
        s->mtp_pos = ck->mtp_pos;
        s->mtp_mrope_pos = ck->mtp_mrope_pos;
        memcpy(pm_contents(s->mtp_h_nextn), ck->mtp_h_nextn, 8192u * sizeof(float));
    }
    if (s->dflash_ready) {
        if (ck->has_dflash_ring && ck->dflash_k_bak && ck->dflash_v_bak) {
            memcpy(pm_contents(s->dflash_k_ring_buf), ck->dflash_k_bak, ck->dflash_ring_bytes);
            memcpy(pm_contents(s->dflash_v_ring_buf), ck->dflash_v_bak, ck->dflash_ring_bytes);
            s->dflash_pos = ck->dflash_pos;
            s->dflash_min_pos = ck->dflash_min_pos;
        } else {
            s->dflash_pos = sp;
            s->dflash_min_pos = sp;
        }
        if (s->live_tokens && s->live_len > 0) {
            dflash_reset_supplement(s);
            dflash_note_tokens(s, s->live_tokens, s->live_len);
        }
    }
    if (ck->has_logits && ck->logits && s->logits_buf) {
        memcpy(pm_contents(s->logits_buf), ck->logits, ck->logits_bytes);
        s->logits_valid_at = sp;
    } else {
        s->logits_valid_at = -1;
    }
    if (ck->has_topk && s->topk_val && s->topk_idx && s->topk_rsum) {
        memcpy(pm_contents(s->topk_val), ck->topk_val, QWEN4_TOPK_K * sizeof(float));
        memcpy(pm_contents(s->topk_idx), ck->topk_idx, QWEN4_TOPK_K * sizeof(uint32_t));
        ((float *)pm_contents(s->topk_rsum))[0] = ck->topk_rsum;
        s->topk_valid_at = sp;
        s->topk_inv_temp = 1.0f;
    } else {
        s->topk_valid_at = -1;
    }
    s->batch_logits_ptr = NULL;
    s->batch_logits_at = -1;
    if (out_seq_pos) *out_seq_pos = sp;
    return 0;
}

int qwen4_peek_step_signals(const Qwen4Session *s, int32_t close_tok_id, Qwen4StepSignals *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!s || !s->logits_buf) return -1;
    const int V = (int)s->gguf.hp.n_vocab;
    const float *lg = qwen4_logits_raw_no_cnt(s);
    if (!lg || V < 2) return -1;

    if (s->topk_valid_at == s->pos && s->topk_val && s->topk_rsum) {
        const float *tk_v = (const float *)pm_contents(s->topk_val);
        const float inv_t = (s->topk_inv_temp > 0.0f) ? s->topk_inv_temp : 1.0f;
        const float mx = tk_v[0];
        if (mx <= -1e30f) return -1;
        out->margin_12 = mx - tk_v[1];
        double top_sum = 0.0;
        double e_arr[QWEN4_TOPK_K];
        int kn = 0;
        for (int k = 0; k < QWEN4_TOPK_K; k++) {
            float d = tk_v[k] - mx;
            if (d < -30.0f) break;
            e_arr[k] = (double)expf(d);
            top_sum += e_arr[k];
            kn = k + 1;
        }
        double denom = (fabsf(inv_t - 1.0f) < 1e-5f) ? (double)((const float *)pm_contents(s->topk_rsum))[0] : top_sum;
        if (denom <= 0.0) denom = top_sum;
        if (denom <= 0.0) return -1;
        double ent = 0.0;
        const double inv_r = 1.0 / denom;
        for (int k = 0; k < kn; k++) {
            double pk = e_arr[k] * inv_r;
            if (pk > 1e-12) ent -= pk * log(pk);
        }
        out->entropy = (float)ent;
        if (close_tok_id >= 0 && close_tok_id < V) {
            float d_cl = lg[close_tok_id] - mx;
            double pcl = (d_cl > -40.0f) ? ((double)expf(d_cl) * inv_r) : 0.0;
            if (pcl > 1.0) pcl = 1.0;
            out->p_close = (float)pcl;
        }
        out->valid = 1;
        return 0;
    }

    ((Qwen4Session *)s)->full_vocab_d2h_count++;

    float m1 = -FLT_MAX, m2 = -FLT_MAX;
    int v = 0;
    for (; v + 3 < V; v += 4) {
        float l0 = lg[v], l1 = lg[v + 1], l2 = lg[v + 2], l3 = lg[v + 3];
        if (l0 > m1) { m2 = m1; m1 = l0; } else if (l0 > m2) { m2 = l0; }
        if (l1 > m1) { m2 = m1; m1 = l1; } else if (l1 > m2) { m2 = l1; }
        if (l2 > m1) { m2 = m1; m1 = l2; } else if (l2 > m2) { m2 = l2; }
        if (l3 > m1) { m2 = m1; m1 = l3; } else if (l3 > m2) { m2 = l3; }
    }
    for (; v < V; v++) {
        float lv = lg[v];
        if (lv > m1) { m2 = m1; m1 = lv; }
        else if (lv > m2) { m2 = lv; }
    }
    if (m1 <= -1e30f) return -1;
    const float cut = m1 - 12.0f;
    double sum_e = 0.0, sum_p_logp = 0.0;
    for (int i = 0; i < V; i++) {
        float lv = lg[i];
        if (lv > cut) {
            float d = lv - m1;
            double e = (double)expf(d);
            sum_e += e;
            sum_p_logp += e * (double)d;
        }
    }
    out->margin_12 = m1 - m2;
    if (sum_e > 0.0) {
        out->entropy = (float)(log(sum_e) - sum_p_logp / sum_e);
        if (out->entropy < 0.0f) out->entropy = 0.0f;
        if (close_tok_id >= 0 && close_tok_id < V) {
            float d_cl = lg[close_tok_id] - m1;
            double pcl = (d_cl > -40.0f) ? ((double)expf(d_cl) / sum_e) : 0.0;
            if (pcl > 1.0) pcl = 1.0;
            out->p_close = (float)pcl;
        }
    }
    out->valid = 1;
    return 0;
}

int qwen4_peek_gdn_anatomy(Qwen4Session *s, int reset_history, float *out_eff_rank, float *out_osc_ratio) {
    if (out_eff_rank) *out_eff_rank = 0.0f;
    if (out_osc_ratio) *out_osc_ratio = -1.0f;
    if (!s || !s->gdn_ssm_buf || s->n_gdn <= 0) return -1;
    if (reset_history) {
        s->gdn_anatomy.head = 0;
        s->gdn_anatomy.count = 0;
        return 0;
    }
    /* Flush any committed lazy speculative rank-1 GDN updates (bit-exact, no-op when already folded) */
    if (flush_gdn_lazy_fold(s) != 0) return -1;

    const int li = s->n_gdn / 2;
    const size_t head_elems = 128u * 128u;
    const size_t base_off = (size_t)li * 32u * head_elems;
    int slot = s->gdn_anatomy.head % QWEN4_GDN_ANAT_RING;
    if (!s->gdn_anatomy.slots[slot]) {
        s->gdn_anatomy.slots[slot] = (float *)malloc(head_elems * sizeof(float));
        if (!s->gdn_anatomy.slots[slot]) return -1;
    }
    float *cur = s->gdn_anatomy.slots[slot];
    if (s->gdn_bf16) {
        const uint16_t *src = (const uint16_t *)pm_contents(s->gdn_ssm_buf) + base_off;
        for (size_t i = 0; i < head_elems; i++) {
            uint32_t u = ((uint32_t)src[i]) << 16;
            float f;
            memcpy(&f, &u, sizeof(f));
            cur[i] = f;
        }
    } else {
        const float *src = (const float *)pm_contents(s->gdn_ssm_buf) + base_off;
        memcpy(cur, src, head_elems * sizeof(float));
    }

    double frob2 = 0.0;
    double gram2 = 0.0;
    for (int r0 = 0; r0 < 32; r0++) {
        const float *a = cur + (size_t)(r0 * 4) * 128u;
        double d_self = 0.0;
        for (int k = 0; k < 128; k++) d_self += (double)a[k] * (double)a[k];
        frob2 += d_self;
        gram2 += d_self * d_self;
        for (int r1 = r0 + 1; r1 < 32; r1++) {
            const float *b = cur + (size_t)(r1 * 4) * 128u;
            double d = 0.0;
            for (int k = 0; k < 128; k++) d += (double)a[k] * (double)b[k];
            gram2 += 2.0 * d * d;
        }
    }
    if (out_eff_rank && gram2 > 1e-20) {
        *out_eff_rank = (float)((frob2 * frob2) / gram2);
    }

    if (out_osc_ratio && s->gdn_anatomy.count >= 4) {
        int prev1 = (s->gdn_anatomy.head + QWEN4_GDN_ANAT_RING - 1) % QWEN4_GDN_ANAT_RING;
        int prev4 = (s->gdn_anatomy.head + QWEN4_GDN_ANAT_RING - 4) % QWEN4_GDN_ANAT_RING;
        const float *s1 = s->gdn_anatomy.slots[prev1];
        const float *s4 = s->gdn_anatomy.slots[prev4];
        if (s1 && s4) {
            double d1 = 0.0, d4 = 0.0;
            for (size_t i = 0; i < head_elems; i++) {
                double a = (double)cur[i] - (double)s1[i];
                double b = (double)cur[i] - (double)s4[i];
                d1 += a * a;
                d4 += b * b;
            }
            if (d4 > 1e-12) {
                *out_osc_ratio = (float)sqrt(d1 / d4);
            }
        }
    }

    s->gdn_anatomy.head = (s->gdn_anatomy.head + 1) % QWEN4_GDN_ANAT_RING;
    if (s->gdn_anatomy.count < QWEN4_GDN_ANAT_RING) s->gdn_anatomy.count++;
    return 0;
}

void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) {
    if (!s) return;
    s->ws_drafter = d;
    q4_ng_rebuild(s);
}

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t flags;
    int32_t  n_tokens;
    int32_t  mrope_pos;
    int32_t  mtp_pos;
    int32_t  mtp_mrope_pos;
    int32_t  ple_prev0;
    int32_t  ple_prev1;
    int32_t  n_gdn;
    int32_t  n_qsa_trunk;
    int32_t  n_qsa_all;
    int32_t  n_vocab;
    uint64_t total_bytes;
} Q4PrefixMmapHdr;

int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path) {
    if (!s) return -1;
    if (q4_drain_load_fence(s) != 0) return -1;
    if (!tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx || !path || !path[0]) {
        return -1;
    }
    if (flush_mtp_pending(s) != 0) return -1;
    if (flush_dflash_pending(s) != 0) return -1;
    if (flush_gdn_lazy_fold(s) != 0) return -1;

    qwen4_prefix_save(s, tokens, n_tokens);

    const size_t ssm_bytes  = (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t conv_bytes = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    const size_t ple_bytes  = 8192u * 9u * sizeof(float);
    const size_t V          = (size_t)s->gguf.hp.n_vocab;
    const int    has_lg     = (s->logits_valid_at == n_tokens) ? 1 : 0;

    const size_t tok_u16    = 2u * q4_kv_head_u16(s->kv_mode);
    const size_t kp_esz     = s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
    uint64_t total = sizeof(Q4PrefixMmapHdr) + (uint64_t)n_tokens * sizeof(int32_t) +
                     ssm_bytes + conv_bytes + ple_bytes +
                     (uint64_t)s->n_qsa_all * (4u * 128u * sizeof(float) + 4u * 3u * sizeof(uint32_t));
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
        if (qpos < 0) qpos = 0;
        total += 2ULL * (uint64_t)qpos * tok_u16 * sizeof(uint16_t) +
                 (uint64_t)(qpos / 4) * 128u * kp_esz;
    }
    const size_t df_rb = 5u * 2048u * 256u * sizeof(uint16_t);
    if (s->mtp_ready)    total += 8192u * sizeof(float);
    if (has_lg)          total += V * sizeof(float);
    if (s->dflash_ready) total += sizeof(int32_t) + 2ULL * df_rb;

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) return -1;

    Q4PrefixMmapHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "QW4PMMAP", 8);
    hdr.version       = 1u;
    hdr.flags         = (s->gdn_bf16 ? 1u : 0u) | (s->mtp_ready ? 2u : 0u) |
                        (has_lg ? 4u : 0u) | (s->disable_qsa ? 8u : 0u) |
                        (((uint32_t)(s->kv_mode & 3)) << 4) | (s->kpool_fp16 ? 64u : 0u) |
                        (s->dflash_ready ? QW4P_FLAG_DFLASH : 0u);
    hdr.n_tokens      = n_tokens;
    hdr.mrope_pos     = s->mrope_pos;
    hdr.mtp_pos       = s->mtp_pos;
    hdr.mtp_mrope_pos = s->mtp_mrope_pos;
    hdr.ple_prev0     = s->ple_prev[0];
    hdr.ple_prev1     = s->ple_prev[1];
    hdr.n_gdn         = s->n_gdn;
    hdr.n_qsa_trunk   = s->n_qsa_trunk;
    hdr.n_qsa_all     = s->n_qsa_all;
    hdr.n_vocab       = (int32_t)V;
    hdr.total_bytes   = total;

    int ok = 1;
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) ok = 0;
    if (ok && fwrite(tokens, sizeof(int32_t), (size_t)n_tokens, fp) != (size_t)n_tokens) ok = 0;
    if (ok && fwrite(pm_contents(s->gdn_ssm_buf), 1, ssm_bytes, fp) != ssm_bytes) ok = 0;
    if (ok && fwrite(pm_contents(s->gdn_conv_buf), 1, conv_bytes, fp) != conv_bytes) ok = 0;
    if (ok && fwrite(pm_contents(s->ple_conv_buf), 1, ple_bytes, fp) != ple_bytes) ok = 0;

    for (int qi = 0; ok && qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
        if (qpos < 0) qpos = 0;
        int base_pos = qpos & ~3;
        const float *kr = (const float *)pm_contents(s->qsa[qi].k_raw_ring);
        const uint32_t *pr = (const uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4 && ok; m++) {
            int rs = (base_pos + m) & 4095;
            if (fwrite(kr + (size_t)rs * 128u, sizeof(float), 128u, fp) != 128u) ok = 0;
            if (fwrite(pr + (size_t)rs * 3u, sizeof(uint32_t), 3u, fp) != 3u) ok = 0;
        }
        if (ok && qpos > 0) {
            size_t kv_n = (size_t)qpos * tok_u16;
            if (fwrite(pm_contents(s->qsa[qi].k_cache_bf16), sizeof(uint16_t), kv_n, fp) != kv_n) ok = 0;
            if (fwrite(pm_contents(s->qsa[qi].v_cache_bf16), sizeof(uint16_t), kv_n, fp) != kv_n) ok = 0;
        }
        int qb = qpos / 4;
        if (ok && qb > 0) {
            size_t kp_b = (size_t)qb * 128u * kp_esz;
            if (fwrite(pm_contents(s->qsa[qi].k_pool_f32), 1, kp_b, fp) != kp_b) ok = 0;
        }
    }
    if (ok && s->mtp_ready && fwrite(pm_contents(s->mtp_h_nextn), sizeof(float), 8192u, fp) != 8192u) ok = 0;
    if (ok && has_lg && fwrite(qwen4_logits_raw_no_cnt(s), sizeof(float), V, fp) != V) ok = 0;
    if (ok && s->dflash_ready) {
        int32_t df_min = s->dflash_min_pos;
        if (fwrite(&df_min, sizeof(int32_t), 1u, fp) != 1u ||
            fwrite(pm_contents(s->dflash_k_ring_buf), 1, df_rb, fp) != df_rb ||
            fwrite(pm_contents(s->dflash_v_ring_buf), 1, df_rb, fp) != df_rb) ok = 0;
    }
    if (fflush(fp) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;

    if (!ok || rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    (void)chmod(path, 0600);
    return 0;
}

int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *map, size_t fsize, int32_t **out_tokens, int *out_n_tokens) {
    if (out_tokens) *out_tokens = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!s || !map || fsize < sizeof(Q4PrefixMmapHdr)) return -1;
    if (q4_drain_load_fence(s) != 0) return -1;

    Q4PrefixMmapHdr hdr;
    memcpy(&hdr, map, sizeof(hdr));
    const size_t V = (size_t)s->gguf.hp.n_vocab;
    int gdn_bf16_snap = (hdr.flags & 1u) ? 1 : 0;
    int mtp_snap      = (hdr.flags & 2u) ? 1 : 0;
    int has_lg        = (hdr.flags & 4u) ? 1 : 0;
    int kv_mode_snap  = (int)((hdr.flags >> 4) & 3u);
    int kp_fp16_snap  = (hdr.flags & 64u) ? 1 : 0;
    int df_snap       = (hdr.flags & QW4P_FLAG_DFLASH) ? 1 : 0;

    if (memcmp(hdr.magic, "QW4PMMAP", 8) != 0 || hdr.version != 1u ||
        hdr.total_bytes != (uint64_t)fsize ||
        hdr.n_tokens <= 0 || hdr.n_tokens > s->max_ctx ||
        hdr.n_gdn != s->n_gdn || hdr.n_qsa_trunk != s->n_qsa_trunk ||
        hdr.n_qsa_all != s->n_qsa_all || hdr.n_vocab != (int32_t)V ||
        gdn_bf16_snap != s->gdn_bf16 || kv_mode_snap != s->kv_mode ||
        kp_fp16_snap != s->kpool_fp16 || (s->mtp_ready && !mtp_snap) ||
        ensure_kv_capacity(s, hdr.n_tokens) != 0) {
        return -1;
    }

    const size_t ssm_bytes  = (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t conv_bytes = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    const size_t ple_bytes  = 8192u * 9u * sizeof(float);
    const int    n_tokens   = hdr.n_tokens;

    size_t cur = sizeof(Q4PrefixMmapHdr);
    #define NEED_BYTES(nb) do { if (cur + (size_t)(nb) > fsize) { return -1; } } while (0)

    NEED_BYTES((size_t)n_tokens * sizeof(int32_t));
    const int32_t *tok_ptr = (const int32_t *)(map + cur);
    int32_t *tok_copy = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_copy) return -1;
    memcpy(tok_copy, tok_ptr, (size_t)n_tokens * sizeof(int32_t));
    cur += (size_t)n_tokens * sizeof(int32_t);
    #undef NEED_BYTES
    #define NEED_BYTES(nb) do { if (cur + (size_t)(nb) > fsize) { free(tok_copy); return -1; } } while (0)

    NEED_BYTES(ssm_bytes + conv_bytes + ple_bytes);
    memcpy(pm_contents(s->gdn_ssm_buf), map + cur, ssm_bytes); cur += ssm_bytes;
    memcpy(pm_contents(s->gdn_conv_buf), map + cur, conv_bytes); cur += conv_bytes;
    memcpy(pm_contents(s->ple_conv_buf), map + cur, ple_bytes); cur += ple_bytes;

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : hdr.mtp_pos;
        if (qpos < 0) qpos = 0;
        int base_pos = qpos & ~3;
        float *kr = (float *)pm_contents(s->qsa[qi].k_raw_ring);
        uint32_t *pr = (uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            NEED_BYTES(128u * sizeof(float) + 3u * sizeof(uint32_t));
            memcpy(kr + (size_t)rs * 128u, map + cur, 128u * sizeof(float)); cur += 128u * sizeof(float);
            memcpy(pr + (size_t)rs * 3u, map + cur, 3u * sizeof(uint32_t)); cur += 3u * sizeof(uint32_t);
        }
        if (qpos > 0) {
            size_t kv_bytes = (size_t)qpos * 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
            NEED_BYTES(2u * kv_bytes);
            memcpy(pm_contents(s->qsa[qi].k_cache_bf16), map + cur, kv_bytes); cur += kv_bytes;
            memcpy(pm_contents(s->qsa[qi].v_cache_bf16), map + cur, kv_bytes); cur += kv_bytes;
        }
        int qb = qpos / 4;
        if (qb > 0) {
            size_t kp_bytes = (size_t)qb * 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));
            NEED_BYTES(kp_bytes);
            memcpy(pm_contents(s->qsa[qi].k_pool_f32), map + cur, kp_bytes); cur += kp_bytes;
        }
    }
    if (mtp_snap) {
        NEED_BYTES(8192u * sizeof(float));
        if (s->mtp_ready) memcpy(pm_contents(s->mtp_h_nextn), map + cur, 8192u * sizeof(float));
        cur += 8192u * sizeof(float);
    }
    if (has_lg) {
        NEED_BYTES(V * sizeof(float));
        memcpy(pm_contents(s->logits_buf), map + cur, V * sizeof(float));
        cur += V * sizeof(float);
    }
    int32_t df_min_loaded = n_tokens;
    if (df_snap) {
        const size_t df_rb = 5u * 2048u * 256u * sizeof(uint16_t);
        NEED_BYTES(sizeof(int32_t) + 2u * df_rb);
        memcpy(&df_min_loaded, map + cur, sizeof(int32_t));
        cur += sizeof(int32_t);
        if (s->dflash_ready) {
            memcpy(pm_contents(s->dflash_k_ring_buf), map + cur, df_rb);
            memcpy(pm_contents(s->dflash_v_ring_buf), map + cur + df_rb, df_rb);
        }
        cur += 2u * df_rb;
    }
    #undef NEED_BYTES

    (void)record_live_tokens(s, 0, tok_copy, n_tokens);
    s->pos = n_tokens;
    s->live_salt_id = s->cur_salt_id;
    s->mrope_pos = hdr.mrope_pos;
    s->mtp_pos = hdr.mtp_pos;
    s->mtp_mrope_pos = hdr.mtp_mrope_pos;
    s->ple_prev[0] = hdr.ple_prev0;
    s->ple_prev[1] = hdr.ple_prev1;
    s->mtp_pend_a = 0;
    s->dflash_pend_n = 0;
    s->dflash_pos = n_tokens;
    s->dflash_min_pos = df_min_loaded;
    s->gdn_pend_fold_a = 0;
    s->qsa_repool_nb = 0;
    s->logits_valid_at = has_lg ? n_tokens : -1;
    s->topk_valid_at = -1;
    qwen4_prefix_save(s, tok_copy, n_tokens);

    if (out_tokens) *out_tokens = tok_copy;
    else { psionic_secure_zero(tok_copy, (size_t)n_tokens * sizeof(int32_t)); free(tok_copy); }
    if (out_n_tokens) *out_n_tokens = n_tokens;
    return 0;
}

int qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens) {
    if (out_tokens) *out_tokens = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!s || !path || !path[0]) return -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(Q4PrefixMmapHdr)) {
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)st.st_size;
    const uint8_t *map = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;
    (void)madvise((void *)map, fsize, MADV_SEQUENTIAL);
    int rc = qwen4_prefix_load_bytes(s, map, fsize, out_tokens, out_n_tokens);
    munmap((void *)map, fsize);
    return rc;
}

/* ---- Skip-DRAM (L1 <-> L3, cap[1] = 0) 2,048-token Block + Boundary Sidecar Streaming ---- */

void qwen4_session_set_l3_skip_dram(Qwen4Session *s, int skip_dram_kv) {
    if (!s) return;
    s->l3_skip_dram_kv = skip_dram_kv ? 1 : 0;
}

uint64_t qwen4_session_l3_quant_profile(const Qwen4Session *s) {
    if (!s) return 0ULL;
    uint64_t p = 0x51344C3300000000ULL; /* "Q4L3" */
    p |= (uint64_t)(s->kv_mode & 0xFF);
    p |= ((uint64_t)(s->gdn_bf16 ? 1 : 0)) << 8;
    p |= ((uint64_t)(s->kpool_fp16 ? 1 : 0)) << 9;
    p |= ((uint64_t)(s->mtp_ready ? 1 : 0)) << 10;
    p |= ((uint64_t)(s->disable_qsa ? 1 : 0)) << 11;
    p |= ((uint64_t)(s->n_gdn & 0xFF)) << 16;
    p |= ((uint64_t)(s->n_qsa_trunk & 0xFF)) << 24;
    return p;
}

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t flags;
    int32_t  n_tokens;
    int32_t  n_blocks;
    int32_t  mrope_pos;
    int32_t  mtp_pos;
    int32_t  mtp_mrope_pos;
    int32_t  ple_prev0;
    int32_t  ple_prev1;
    int32_t  n_gdn;
    int32_t  n_qsa_trunk;
    int32_t  n_qsa_all;
    int32_t  n_vocab;
    float    qsa_tail_k[16][4][128];
    uint32_t qsa_tail_pos[16][4][3];
} Q4L3SidecarHdr;

static void q4_l3_block_bounds(const Qwen4Session *s, int qi, int block_idx,
                               int *out_row0, int *out_nrows, int *out_kp0, int *out_nkp) {
    if (qi < s->n_qsa_trunk) {
        *out_row0  = block_idx * PSIONIC_L3_BLOCK_TOKENS;
        *out_nrows = PSIONIC_L3_BLOCK_TOKENS;
        *out_kp0   = block_idx * (PSIONIC_L3_BLOCK_TOKENS / 4);
        *out_nkp   = PSIONIC_L3_BLOCK_TOKENS / 4;
    } else {
        /* At s->pos == (k+1)*2048, s->mtp_pos == (k+1)*2048 - 1, so pooled 4-row blocks
           are materialized through (k+1)*512 - 1 (row (k+1)*2048 - 4). */
        if (block_idx == 0) {
            *out_row0  = 0;
            *out_nrows = PSIONIC_L3_BLOCK_TOKENS - 4;
            *out_kp0   = 0;
            *out_nkp   = (PSIONIC_L3_BLOCK_TOKENS / 4) - 1;
        } else {
            *out_row0  = block_idx * PSIONIC_L3_BLOCK_TOKENS - 4;
            *out_nrows = PSIONIC_L3_BLOCK_TOKENS;
            *out_kp0   = block_idx * (PSIONIC_L3_BLOCK_TOKENS / 4) - 1;
            *out_nkp   = PSIONIC_L3_BLOCK_TOKENS / 4;
        }
    }
}

static int q4_l3_gather_block_cb(void *engine_ctx,
                                 int block_idx,
                                 PsionicL3ConstSpan *out_spans,
                                 size_t max_spans,
                                 size_t *out_n_spans,
                                 size_t *out_block_bytes) {
    const Qwen4Session *s = (const Qwen4Session *)engine_ctx;
    if (!s || block_idx < 0) return -1;
    const size_t tok_bytes    = 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
    const size_t kp_blk_bytes = 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));

    size_t idx = 0;
    size_t total = 0;
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        if (idx + 3u > max_spans) return -1;
        int row0 = 0, nrows = 0, kp0 = 0, nkp = 0;
        q4_l3_block_bounds(s, qi, block_idx, &row0, &nrows, &kp0, &nkp);
        size_t kv_b = (size_t)nrows * tok_bytes;
        size_t kp_b = (size_t)nkp * kp_blk_bytes;
        out_spans[idx++] = (PsionicL3ConstSpan){
            (const uint8_t *)pm_contents(s->qsa[qi].k_cache_bf16) + (size_t)row0 * tok_bytes, kv_b
        };
        out_spans[idx++] = (PsionicL3ConstSpan){
            (const uint8_t *)pm_contents(s->qsa[qi].v_cache_bf16) + (size_t)row0 * tok_bytes, kv_b
        };
        out_spans[idx++] = (PsionicL3ConstSpan){
            (const uint8_t *)pm_contents(s->qsa[qi].k_pool_f32) + (size_t)kp0 * kp_blk_bytes, kp_b
        };
        total += 2u * kv_b + kp_b;
    }
    *out_n_spans = idx;
    *out_block_bytes = total;
    return 0;
}

static int q4_l3_prepare_block_cb(void *engine_ctx,
                                  int block_idx,
                                  int total_restored_tokens,
                                  PsionicL3MutSpan *out_spans,
                                  size_t max_spans,
                                  size_t *out_n_spans) {
    Qwen4Session *s = (Qwen4Session *)engine_ctx;
    if (!s || block_idx < 0 || total_restored_tokens <= 0 || total_restored_tokens > s->max_ctx) return -1;
    if (block_idx == 0 && ensure_kv_capacity(s, total_restored_tokens) != 0) return -1;

    const size_t tok_bytes    = 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
    const size_t kp_blk_bytes = 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));

    size_t idx = 0;
    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        if (idx + 3u > max_spans) return -1;
        int row0 = 0, nrows = 0, kp0 = 0, nkp = 0;
        q4_l3_block_bounds(s, qi, block_idx, &row0, &nrows, &kp0, &nkp);
        size_t kv_b = (size_t)nrows * tok_bytes;
        size_t kp_b = (size_t)nkp * kp_blk_bytes;
        out_spans[idx++] = (PsionicL3MutSpan){
            (uint8_t *)pm_contents(s->qsa[qi].k_cache_bf16) + (size_t)row0 * tok_bytes, kv_b
        };
        out_spans[idx++] = (PsionicL3MutSpan){
            (uint8_t *)pm_contents(s->qsa[qi].v_cache_bf16) + (size_t)row0 * tok_bytes, kv_b
        };
        out_spans[idx++] = (PsionicL3MutSpan){
            (uint8_t *)pm_contents(s->qsa[qi].k_pool_f32) + (size_t)kp0 * kp_blk_bytes, kp_b
        };
    }
    *out_n_spans = idx;
    return 0;
}

static int q4_l3_apply_sidecar_cb(void *engine_ctx,
                                  const int32_t *tokens,
                                  int n_tokens,
                                  int n_blocks,
                                  int has_logits,
                                  const uint8_t *sidecar_buf,
                                  size_t sidecar_len) {
    Qwen4Session *s = (Qwen4Session *)engine_ctx;
    if (!s || !tokens || n_tokens <= 0 || n_tokens > s->max_ctx || !sidecar_buf || sidecar_len < sizeof(Q4L3SidecarHdr)) {
        return -1;
    }
    if (ensure_kv_capacity(s, n_tokens) != 0) return -1;

    Q4L3SidecarHdr shdr;
    memcpy(&shdr, sidecar_buf, sizeof(shdr));
    const size_t V = (size_t)s->gguf.hp.n_vocab;
    int gdn_bf16_snap = (shdr.flags & 1u) ? 1 : 0;
    int mtp_snap      = (shdr.flags & 2u) ? 1 : 0;
    int has_lg_snap   = (shdr.flags & 4u) ? 1 : 0;
    int kv_mode_snap  = (int)((shdr.flags >> 4) & 3u);
    int kp_fp16_snap  = (shdr.flags & 64u) ? 1 : 0;

    if (memcmp(shdr.magic, "Q4L3SID1", 8) != 0 || shdr.version != 1u ||
        shdr.n_tokens != n_tokens || shdr.n_blocks != n_blocks ||
        shdr.n_gdn != s->n_gdn || shdr.n_qsa_trunk != s->n_qsa_trunk ||
        shdr.n_qsa_all != s->n_qsa_all || shdr.n_qsa_all > 16 ||
        shdr.n_vocab != (int32_t)V ||
        gdn_bf16_snap != s->gdn_bf16 || kv_mode_snap != s->kv_mode ||
        kp_fp16_snap != s->kpool_fp16 || (s->mtp_ready && !mtp_snap)) {
        return -1;
    }

    const size_t ssm_bytes    = (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t conv_bytes   = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    const size_t ple_bytes    = 8192u * 9u * sizeof(float);
    const size_t tok_bytes    = 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
    const size_t kp_blk_bytes = 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));

    size_t cur = sizeof(shdr);
    if (cur + ssm_bytes + conv_bytes + ple_bytes > sidecar_len) return -1;
    memcpy(pm_contents(s->gdn_ssm_buf),  sidecar_buf + cur, ssm_bytes);  cur += ssm_bytes;
    memcpy(pm_contents(s->gdn_conv_buf), sidecar_buf + cur, conv_bytes); cur += conv_bytes;
    memcpy(pm_contents(s->ple_conv_buf), sidecar_buf + cur, ple_bytes);  cur += ple_bytes;

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : shdr.mtp_pos;
        if (qpos < 0) qpos = 0;
        int base_pos = qpos & ~3;
        float    *kr = (float *)pm_contents(s->qsa[qi].k_raw_ring);
        uint32_t *pr = (uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(kr + (size_t)rs * 128u, shdr.qsa_tail_k[qi][m], 128u * sizeof(float));
            memcpy(pr + (size_t)rs * 3u,   shdr.qsa_tail_pos[qi][m], 3u * sizeof(uint32_t));
        }
        int blk_rows = (qi < s->n_qsa_trunk)
            ? (n_blocks * PSIONIC_L3_BLOCK_TOKENS)
            : ((n_blocks == 0) ? 0 : (n_blocks * PSIONIC_L3_BLOCK_TOKENS - 4));
        int blk_kp = (qi < s->n_qsa_trunk)
            ? (n_blocks * (PSIONIC_L3_BLOCK_TOKENS / 4))
            : ((n_blocks == 0) ? 0 : (n_blocks * (PSIONIC_L3_BLOCK_TOKENS / 4) - 1));
        int tail_rows = (qpos > blk_rows) ? (qpos - blk_rows) : 0;
        int tail_kp   = ((qpos / 4) > blk_kp) ? ((qpos / 4) - blk_kp) : 0;

        if (tail_rows > 0) {
            size_t kv_b = (size_t)tail_rows * tok_bytes;
            if (cur + 2u * kv_b > sidecar_len) return -1;
            memcpy((uint8_t *)pm_contents(s->qsa[qi].k_cache_bf16) + (size_t)blk_rows * tok_bytes, sidecar_buf + cur, kv_b);
            cur += kv_b;
            memcpy((uint8_t *)pm_contents(s->qsa[qi].v_cache_bf16) + (size_t)blk_rows * tok_bytes, sidecar_buf + cur, kv_b);
            cur += kv_b;
        }
        if (tail_kp > 0) {
            size_t kp_b = (size_t)tail_kp * kp_blk_bytes;
            if (cur + kp_b > sidecar_len) return -1;
            memcpy((uint8_t *)pm_contents(s->qsa[qi].k_pool_f32) + (size_t)blk_kp * kp_blk_bytes, sidecar_buf + cur, kp_b);
            cur += kp_b;
        }
    }

    if (mtp_snap) {
        if (cur + 8192u * sizeof(float) > sidecar_len) return -1;
        if (s->mtp_ready) memcpy(pm_contents(s->mtp_h_nextn), sidecar_buf + cur, 8192u * sizeof(float));
        cur += 8192u * sizeof(float);
    }
    if (has_lg_snap) {
        if (cur + V * sizeof(float) > sidecar_len) return -1;
        memcpy(pm_contents(s->logits_buf), sidecar_buf + cur, V * sizeof(float));
        cur += V * sizeof(float);
    }
    if (cur != sidecar_len) return -1;

    (void)record_live_tokens(s, 0, tokens, n_tokens);
    s->pos = n_tokens;
    s->live_salt_id = s->cur_salt_id;
    s->mrope_pos = shdr.mrope_pos;
    s->mtp_pos = shdr.mtp_pos;
    s->mtp_mrope_pos = shdr.mtp_mrope_pos;
    s->ple_prev[0] = shdr.ple_prev0;
    s->ple_prev[1] = shdr.ple_prev1;
    s->mtp_pend_a = 0;
    s->dflash_pend_n = 0;
    s->dflash_pos = n_tokens;
    s->dflash_min_pos = n_tokens;
    s->gdn_pend_fold_a = 0;
    s->qsa_repool_nb = 0;
    s->logits_valid_at = (has_logits && has_lg_snap) ? n_tokens : -1;
    s->topk_valid_at = -1;
    qwen4_prefix_save(s, tokens, n_tokens);
    if (s->l3_pipelined_in_apply) s->l3_pipelined_in_apply = 2;
    return 0;
}

int qwen4_l3_commit_session(Qwen4Session *s, PsionicL3Store *store,
                            const uint8_t model_sha32[32], uint64_t salt_id,
                            const uint8_t enc_key32[32], int cache_prompt,
                            const int32_t *tokens, int n_tokens,
                            int prev_ckpt_tokens, int is_sys_prefix) {
    if (!s || !store || !model_sha32) return PSIONIC_L3_REFUSE_SHAPE;
    if (q4_drain_load_fence(s) != 0) return PSIONIC_L3_ERR_IO;
    if (!cache_prompt || s->zdr_mode) {
        return psionic_l3_commit(store, model_sha32, qwen4_session_l3_quant_profile(s),
                                 salt_id, enc_key32, cache_prompt, tokens, n_tokens,
                                 prev_ckpt_tokens, is_sys_prefix, 0, 0,
                                 NULL, NULL, NULL, 0);
    }
    if (!tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx || s->n_qsa_all > 16) {
        return PSIONIC_L3_REFUSE_SHAPE;
    }
    if (flush_mtp_pending(s) != 0) return PSIONIC_L3_ERR_IO;
    if (flush_dflash_pending(s) != 0) return PSIONIC_L3_ERR_IO;
    if (flush_gdn_lazy_fold(s) != 0) return PSIONIC_L3_ERR_IO;

    const int n_blocks = n_tokens / PSIONIC_L3_BLOCK_TOKENS;
    const int has_lg   = (s->logits_valid_at == n_tokens) ? 1 : 0;
    const size_t V     = (size_t)s->gguf.hp.n_vocab;

    Q4L3SidecarHdr shdr;
    memset(&shdr, 0, sizeof(shdr));
    memcpy(shdr.magic, "Q4L3SID1", 8);
    shdr.version       = 1u;
    shdr.flags         = (s->gdn_bf16 ? 1u : 0u) | (s->mtp_ready ? 2u : 0u) |
                         (has_lg ? 4u : 0u) | (s->disable_qsa ? 8u : 0u) |
                         (((uint32_t)(s->kv_mode & 3)) << 4) | (s->kpool_fp16 ? 64u : 0u);
    shdr.n_tokens      = n_tokens;
    shdr.n_blocks      = n_blocks;
    shdr.mrope_pos     = s->mrope_pos;
    shdr.mtp_pos       = s->mtp_pos;
    shdr.mtp_mrope_pos = s->mtp_mrope_pos;
    shdr.ple_prev0     = s->ple_prev[0];
    shdr.ple_prev1     = s->ple_prev[1];
    shdr.n_gdn         = s->n_gdn;
    shdr.n_qsa_trunk   = s->n_qsa_trunk;
    shdr.n_qsa_all     = s->n_qsa_all;
    shdr.n_vocab       = (int32_t)V;

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
        if (qpos < 0) qpos = 0;
        int base_pos = qpos & ~3;
        const float    *kr = (const float *)pm_contents(s->qsa[qi].k_raw_ring);
        const uint32_t *pr = (const uint32_t *)pm_contents(s->qsa[qi].pos_ring);
        for (int m = 0; m < 4; m++) {
            int rs = (base_pos + m) & 4095;
            memcpy(shdr.qsa_tail_k[qi][m],   kr + (size_t)rs * 128u, 128u * sizeof(float));
            memcpy(shdr.qsa_tail_pos[qi][m], pr + (size_t)rs * 3u,   3u * sizeof(uint32_t));
        }
    }

    const size_t ssm_bytes    = (size_t)s->n_gdn * 32u * 128u * 128u * (s->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t conv_bytes   = (size_t)s->n_gdn * 8192u * 3u * sizeof(float);
    const size_t ple_bytes    = 8192u * 9u * sizeof(float);
    const size_t tok_bytes    = 2u * q4_kv_head_u16(s->kv_mode) * sizeof(uint16_t);
    const size_t kp_blk_bytes = 128u * (s->kpool_fp16 ? sizeof(uint16_t) : sizeof(float));

    PsionicL3ConstSpan ssp[64];
    size_t n_ssp = 0;
    ssp[n_ssp++] = (PsionicL3ConstSpan){ &shdr, sizeof(shdr) };
    ssp[n_ssp++] = (PsionicL3ConstSpan){ pm_contents(s->gdn_ssm_buf),  ssm_bytes };
    ssp[n_ssp++] = (PsionicL3ConstSpan){ pm_contents(s->gdn_conv_buf), conv_bytes };
    ssp[n_ssp++] = (PsionicL3ConstSpan){ pm_contents(s->ple_conv_buf), ple_bytes };

    for (int qi = 0; qi < s->n_qsa_all; qi++) {
        int qpos = (qi < s->n_qsa_trunk) ? n_tokens : s->mtp_pos;
        if (qpos < 0) qpos = 0;
        int blk_rows = (qi < s->n_qsa_trunk)
            ? (n_blocks * PSIONIC_L3_BLOCK_TOKENS)
            : ((n_blocks == 0) ? 0 : (n_blocks * PSIONIC_L3_BLOCK_TOKENS - 4));
        int blk_kp = (qi < s->n_qsa_trunk)
            ? (n_blocks * (PSIONIC_L3_BLOCK_TOKENS / 4))
            : ((n_blocks == 0) ? 0 : (n_blocks * (PSIONIC_L3_BLOCK_TOKENS / 4) - 1));
        int tail_rows = (qpos > blk_rows) ? (qpos - blk_rows) : 0;
        int tail_kp   = ((qpos / 4) > blk_kp) ? ((qpos / 4) - blk_kp) : 0;
        if (tail_rows > 0) {
            size_t kv_b = (size_t)tail_rows * tok_bytes;
            ssp[n_ssp++] = (PsionicL3ConstSpan){
                (const uint8_t *)pm_contents(s->qsa[qi].k_cache_bf16) + (size_t)blk_rows * tok_bytes, kv_b
            };
            ssp[n_ssp++] = (PsionicL3ConstSpan){
                (const uint8_t *)pm_contents(s->qsa[qi].v_cache_bf16) + (size_t)blk_rows * tok_bytes, kv_b
            };
        }
        if (tail_kp > 0) {
            size_t kp_b = (size_t)tail_kp * kp_blk_bytes;
            ssp[n_ssp++] = (PsionicL3ConstSpan){
                (const uint8_t *)pm_contents(s->qsa[qi].k_pool_f32) + (size_t)blk_kp * kp_blk_bytes, kp_b
            };
        }
    }
    if (s->mtp_ready) {
        ssp[n_ssp++] = (PsionicL3ConstSpan){ pm_contents(s->mtp_h_nextn), 8192u * sizeof(float) };
    }
    if (has_lg) {
        ssp[n_ssp++] = (PsionicL3ConstSpan){ qwen4_logits_raw_no_cnt(s), V * sizeof(float) };
    }

    return psionic_l3_commit(store, model_sha32, qwen4_session_l3_quant_profile(s),
                             salt_id, enc_key32, cache_prompt, tokens, n_tokens,
                             prev_ckpt_tokens, is_sys_prefix, has_lg, 0,
                             q4_l3_gather_block_cb, s, ssp, n_ssp);
}

int qwen4_l3_restore_session(Qwen4Session *s, PsionicL3Store *store,
                             const uint8_t model_sha32[32], uint64_t salt_id,
                             const uint8_t enc_key32[32], int cache_prompt,
                             const int32_t *req_tokens, int req_n_tokens,
                             int *out_restored_tokens) {
    if (out_restored_tokens) *out_restored_tokens = 0;
    if (!s || !store || !model_sha32 || !req_tokens || !out_restored_tokens) {
        return PSIONIC_L3_REFUSE_SHAPE;
    }
    if (q4_drain_load_fence(s) != 0) return PSIONIC_L3_ERR_IO;
    if (s->load_fence && s->n_qsa_all > 0 && 3 * s->n_qsa_all <= PSIONIC_L3_MAX_FENCE_LAYERS &&
        psionic_layer_done_reset(s->load_fence, 3 * s->n_qsa_all, 1) == 0) {
        PsionicL3AsyncRestore *ajob = NULL;
        s->l3_pipelined_in_apply = 1;
        int rc = psionic_l3_restore_pipelined(
            store, model_sha32, qwen4_session_l3_quant_profile(s),
            salt_id, enc_key32, cache_prompt, req_tokens, req_n_tokens, 0,
            q4_l3_prepare_block_cb, NULL, q4_l3_apply_sidecar_cb,
            s, s->load_fence, &ajob, out_restored_tokens);
        int applied = (s->l3_pipelined_in_apply == 2);
        s->l3_pipelined_in_apply = 0;
        if (rc == PSIONIC_L3_OK && *out_restored_tokens > 0 && ajob != NULL) {
            s->l3_async_job = ajob;
            s->load_fence_stride = 3;
            s->load_fence_armed = 1;
        } else if (rc != PSIONIC_L3_OK && applied) {
            q4_invalidate_poisoned_resident_kv(s);
        }
        return rc;
    }
    return psionic_l3_restore(store, model_sha32, qwen4_session_l3_quant_profile(s),
                              salt_id, enc_key32, cache_prompt, req_tokens, req_n_tokens, 0,
                              q4_l3_prepare_block_cb, NULL, q4_l3_apply_sidecar_cb,
                              s, out_restored_tokens);
}

/* ---- Prefill & Single-Step Decode ---- */

void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) {
    if (!s) return;
    s->prefill_progress_cb = cb;
    s->prefill_progress_ctx = ctx;
}

int qwen4_prefill_multimodal(Qwen4Session *s,
                             const int32_t *tokens,
                             const uint8_t *has_embd_mask,
                             const float   *embd_overrides,
                             const Qwen4MropePos *mrope_pos,
                             int n_tokens,
                             int compute_last_logits) {
    if (!s || (!tokens && !has_embd_mask) || n_tokens <= 0) {
        if (s) (void)q4_drain_load_fence(s);
        return -1;
    }
    if (s->pos + n_tokens > s->max_ctx) {
        (void)q4_drain_load_fence(s);
        sess_err(s, "context overflow: pos=%d + n_tokens=%d > max_ctx=%d", s->pos, n_tokens, s->max_ctx);
        return -1;
    }
    if (ensure_kv_capacity(s, s->pos + n_tokens) != 0) {
        (void)q4_drain_load_fence(s);
        return -1;
    }
    if (s->vision_ready && !has_embd_mask) qwen4_vision_evict_scratch(&s->vision, 120000.0);
    const int defer_single_mtp = (n_tokens == 1 && !has_embd_mask && !mrope_pos);
    if (!defer_single_mtp) {
        if (flush_mtp_pending(s) != 0) {
            (void)q4_drain_load_fence(s);
            return -1;
        }
    }

    const double t_pf0 = s->prefill_progress_cb ? q4_now_ms() : 0.0;
    const int dim = (int)s->gguf.hp.n_embd;
    const int hc_dim = dim * (int)s->gguf.hp.hc_count;
    float *ov_dense = NULL;
    if (has_embd_mask && embd_overrides) {
        ov_dense = (float *)calloc((size_t)s->prefill_chunk * (size_t)dim, sizeof(float));
        if (!ov_dense) {
            (void)q4_drain_load_fence(s);
            return -1;
        }
    }

    size_t packed_cursor = 0;
    for (int off = 0; off < n_tokens; ) {
        int max_c = s->prefill_chunk;
        /* k_raw_ring holds 4096 entries indexed by (pos & 4095); avoid wrapping over unpooled tail when pos%4!=0 */
        if (max_c > 4092 && (s->pos & 3) != 0) max_c = 4096 - (s->pos & 3);
        int chunk = (off + max_c <= n_tokens) ? max_c : (n_tokens - off);
        int is_last_chunk = (off + chunk == n_tokens);
        int lg_mode = (is_last_chunk && compute_last_logits) ? 1 : 0;
        int pos0 = s->pos;
        int mr0 = s->mrope_pos;

        const uint8_t *sub_mask = has_embd_mask ? (has_embd_mask + off) : NULL;
        if (sub_mask && embd_overrides && ov_dense) {
            memset(ov_dense, 0, (size_t)chunk * (size_t)dim * sizeof(float));
            for (int i = 0; i < chunk; i++) {
                if (sub_mask[i] == 2) {
                    memcpy(ov_dense + (size_t)i * (size_t)dim,
                           embd_overrides + (size_t)(off + i) * (size_t)dim,
                           (size_t)dim * sizeof(float));
                } else if (sub_mask[i] != 0) {
                    memcpy(ov_dense + (size_t)i * (size_t)dim,
                           embd_overrides + packed_cursor * (size_t)dim,
                           (size_t)dim * sizeof(float));
                    packed_cursor++;
                }
            }
        }

        const int eff_mtp_pf = (s->mtp_ready && !(n_tokens == 1 && s->spec_bypass_drafter) &&
                                !(n_tokens > 1 && s->prefill_profile == 1 && !is_last_chunk)) ? 1 : 0;
        s->prefill_skip_drafter_chunk = (n_tokens > 1 && s->prefill_profile == 1 &&
                                         off + chunk <= n_tokens - QWEN4_DFLASH_RING_CAP) ? 1 : 0;

        /* If MTP is loaded and pos0 > 0, defer single-step MTP into mtp_pend or prime MTP on multi-token prefill! */
        if (eff_mtp_pf && pos0 > 0 && s->mtp_pos == pos0 - 1) {
            int32_t t0 = (sub_mask && sub_mask[0] != 0) ? s->gguf.hp.ple_embd_token : (tokens ? tokens[off] : s->gguf.hp.ple_embd_token);
            if (defer_single_mtp) {
                if (append_mtp_pending(s, pos0 - 1, s->mtp_mrope_pos,
                                       &t0, (const float *)pm_contents(s->mtp_h_nextn), 1) != 0) {
                    s->prefill_skip_drafter_chunk = 0;
                    free(ov_dense);
                    return -1;
                }
            } else {
                if (run_mtp_chunk(s, &t0, NULL, s->mtp_h_nextn, 0, pos0 - 1, s->mtp_mrope_pos, 1, 0, 0, NULL, 0, NULL, 0) != 0) {
                    s->prefill_skip_drafter_chunk = 0;
                    free(ov_dense);
                    return -1;
                }
                s->mtp_pos = pos0;
            }
        }

        if (run_trunk_chunk(s,
                            tokens ? (tokens + off) : NULL,
                            sub_mask,
                            (sub_mask && ov_dense) ? ov_dense : NULL,
                            mrope_pos ? (mrope_pos + off) : NULL,
                            pos0,
                            mr0,
                            chunk,
                            lg_mode,
                            0,
                            eff_mtp_pf) != 0) {
            s->prefill_skip_drafter_chunk = 0;
            free(ov_dense);
            return -1;
        }
        s->prefill_skip_drafter_chunk = 0;

        int next_mr = mr0 + chunk;
        int last_mr = mr0 + chunk - 1;
        if (mrope_pos) {
            int max_c = mr0;
            for (int i = 0; i < chunk; i++) {
                const Qwen4MropePos *mp = &mrope_pos[off + i];
                if (mp->t > max_c) max_c = mp->t;
                if (mp->h > max_c) max_c = mp->h;
                if (mp->w > max_c) max_c = mp->w;
            }
            next_mr = max_c + 1;
            const Qwen4MropePos *mlp = &mrope_pos[off + chunk - 1];
            last_mr = mlp->t;
            if (mlp->h > last_mr) last_mr = mlp->h;
            if (mlp->w > last_mr) last_mr = mlp->w;
        }

        /* Warm MTP KV cache on remaining pairs (tokens[off + 1..chunk-1], trunk_h_batch[0..chunk-2]) */
        if (eff_mtp_pf) {
            if (chunk > 1) {
                int32_t *mtp_toks = NULL;
                const int32_t *mtp_src = tokens ? (tokens + off + 1) : NULL;
                if (sub_mask) {
                    mtp_toks = (int32_t *)malloc((size_t)(chunk - 1) * sizeof(int32_t));
                    if (!mtp_toks) { free(ov_dense); return -1; }
                    for (int i = 0; i < chunk - 1; i++) {
                        mtp_toks[i] = (sub_mask[i + 1] != 0) ? s->gguf.hp.ple_embd_token : (tokens ? tokens[off + 1 + i] : 0);
                    }
                    mtp_src = mtp_toks;
                }
                int rc_m = run_mtp_chunk(s,
                                         mtp_src,
                                         mrope_pos ? (mrope_pos + off) : NULL,
                                         s->trunk_h_batch, 0,
                                         pos0,
                                         mr0,
                                         chunk - 1,
                                         0, 0, NULL, 0, NULL, 0);
                free(mtp_toks);
                if (rc_m != 0) {
                    free(ov_dense);
                    return -1;
                }
            }
            memcpy(pm_contents(s->mtp_h_nextn),
                   (const float *)pm_contents(s->trunk_h_batch) + (size_t)(chunk - 1) * (size_t)hc_dim,
                   (size_t)hc_dim * sizeof(float));
            s->mtp_pos = pos0 + chunk - 1;
            s->mtp_mrope_pos = last_mr;
        }

        (void)record_live_tokens(s, pos0, tokens ? (tokens + off) : NULL, chunk);
        s->pos = pos0 + chunk;
        s->mrope_pos = next_mr;
        if (lg_mode) {
            s->logits_valid_at = s->pos;
            s->batch_logits_ptr = NULL;
            s->batch_logits_at = -1;
        }
        if (s->prefill_progress_cb) {
            if (s->prefill_progress_cb(s->prefill_progress_ctx, off + chunk, n_tokens, q4_now_ms() - t_pf0) != 0) {
                sess_err(s, "prefill aborted by caller");
                free(ov_dense);
                return QWEN4_PREFILL_ABORTED;
            }
        }
        off += chunk;
    }

    free(ov_dense);
    return 0;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    return qwen4_prefill_multimodal(s, &token_id, NULL, NULL, NULL, 1, compute_logits);
}

int qwen4_set_external_logits(Qwen4Session *s, const float *logits, int n_vocab) {
    if (!s || !logits || !s->logits_buf || n_vocab != (int)s->gguf.hp.n_vocab) return -1;
    memcpy(pm_contents(s->logits_buf), logits, (size_t)n_vocab * sizeof(float));
    s->logits_valid_at = s->pos;
    s->topk_valid_at = -1;
    s->batch_logits_ptr = NULL;
    s->batch_logits_at = -1;
    s->eos_fallback_latched = 0;
    return 0;
}

int qwen4_session_consume_eos_fallback(Qwen4Session *s) {
    if (!s) return 0;
    int v = s->eos_fallback_latched ? 1 : 0;
    s->eos_fallback_latched = 0;
    return v;
}

void qwen4_session_record_eos_fallback(Qwen4Session *s) {
    if (s) s->eos_fallback_latched = 1;
}

static int run_trunk_stage_chunk(Qwen4Session *s,
                                 const int32_t *tokens,
                                 const float *in_res_hc,
                                 int pos_base,
                                 int n_tok,
                                 int compute_last_logits,
                                 float *out_res_hc) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int hc_dim = dim * hc;
    const int l_start = s->layer_start;
    const int l_end = (s->layer_end > 0) ? s->layer_end : (int)hp->n_layer;
    const int is_final_stage = (l_end == (int)hp->n_layer);
    const int lg_mode = (is_final_stage && compute_last_logits) ? 1 : 0;

    s->cur_x_bf16_ntok = 0;
    s->cur_x_q8_ntok = 0;
    s->gdn_q8_ntok = 0;
    s->attn_q8_ntok = 0;
    s->shexp_q8_ntok = 0;
    s->ple_q8_ntok = 0;
    s->hc_u_q8_ntok = 0;
    s->in_multi_slot_batch = 0;
    if (s->hc_inj_a_buf) s->hc_inj_buf = s->hc_inj_a_buf;
    if (n_tok > 8 && s->gdn_pend_fold_a > 0) {
        if (flush_gdn_lazy_fold(s) != 0) return -1;
    }

    uint32_t *t_dst = (uint32_t *)pm_contents(s->toks_buf);
    uint32_t *m_dst = (uint32_t *)pm_contents(s->mrope_buf);
    for (int i = 0; i < n_tok; i++) {
        t_dst[i] = (uint32_t)((tokens && tokens[i] >= 0) ? tokens[i] : 0);
        uint32_t p = (uint32_t)(pos_base + i);
        m_dst[i * 3 + 0] = p;
        m_dst[i * 3 + 1] = p;
        m_dst[i * 3 + 2] = p;
    }

    const int has_stage_ple = (hp->n_ple == 1 && hp->ple_layer >= l_start && hp->ple_layer < l_end);
    if (has_stage_ple) {
        if (!tokens) {
            sess_err(s, "qwen4_forward_stage: PLE layer %d in [%d,%d) requires token IDs",
                     (int)hp->ple_layer, l_start, l_end);
            return -1;
        }
        int32_t p0 = s->ple_prev[0], p1 = s->ple_prev[1];
        for (int i = 0; i < n_tok; i++) {
            s->ple_prev_scr[i * 2 + 0] = p0;
            s->ple_prev_scr[i * 2 + 1] = p1;
            p0 = p1;
            p1 = tokens[i];
        }
        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, NULL, (size_t)n_tok,
                                      s->ple_prev_scr, s->ple_rows_scr) != QWEN4_ADMIT_OK) {
            (void)q4_drain_load_fence(s);
            sess_err(s, "PLE n-gram hash failed");
            return -1;
        }
        char gerr[256] = {0};
        if (qwen4_ple_gather_f32(&s->gguf, s->ple_rows_scr, (size_t)n_tok * (size_t)hp->ple_n_heads,
                                 1, (float *)pm_contents(s->ple_emb_buf), gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
            (void)q4_drain_load_fence(s);
            sess_err(s, "PLE mmap gather failed: %s", gerr);
            return -1;
        }
        s->ple_prev[0] = p0;
        s->ple_prev[1] = p1;
    }

    if (l_start > 0) {
        memcpy(pm_contents(s->res_hc_buf), in_res_hc, (size_t)n_tok * (size_t)hc_dim * sizeof(float));
    }

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        (void)q4_drain_load_fence(s);
        sess_err(s, "pm_begin failed: %s", pm_log());
        return -1;
    }
    PmStatus st = PM_OK;

    if (l_start == 0) {
        PmArg a_emb[12] = {
            arg_i(n_tok), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
            arg_v32(s->toks_buf, 0, n_tok),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (n_tok + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_tok * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)n_tok * hc_dim)
        };
        st = pm_launch(b, s->kernels[K_EMBED_HC], n_tok, 256, 256, a_emb, 12);
    }
    if (st == PM_OK && !s->m5_mode && has_stage_ple && n_tok <= 8 && (dim & 255) == 0) {
        st = encode_quantize_q8_1(s, b, s->ple_emb_buf, 0, (int64_t)n_tok * dim, s->ple_q8_qs, s->ple_q8_dm);
        if (st == PM_OK) s->ple_q8_ntok = n_tok;
    }
    if (st == PM_OK && (l_start == 0 || (!s->m5_mode && has_stage_ple && n_tok <= 8 && (dim & 255) == 0))) {
        pm_barrier(b);
    }

    const int fold_ok = (dim == 2048 && hc == 4);
    int xn_ready = 0;
    int head_xn_ready = 0;
    int has_stage_gdn = 0;

    for (int il = l_start; il < l_end && st == PM_OK; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        const int is_last_stage_il = (il + 1 == l_end);

        if (L->is_ple) {
            st = encode_ple_subblock(s, b, L, n_tok, 0, s->res_hc_buf);
            if (st != PM_OK) break;
            xn_ready = 0;
        }

        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                           1, 0, xn_ready, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        if (L->is_recurrent) {
            has_stage_gdn = 1;
            st = encode_gdn_layer(s, b, L, n_tok, 0);
        } else {
            st = encode_qsa_layer(s, b, L, pos_base, n_tok, s->mrope_buf, 0);
        }
        if (st != PM_OK) break;

        st = encode_hc_mix(s, b, n_tok, s->res_hc_buf, 0,
                           &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                           1, 1, 0, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        if (s->moe_harvest_cb && n_tok > 0) {
            double gs_hv = 0.0;
            st = pm_wait(b, &gs_hv);
            if (st != PM_OK) break;
            b = NULL;
            const float *hx = (const float *)pm_contents(s->cur_x_buf);
            const float *hi = s->hc_inj_buf ? (const float *)pm_contents(s->hc_inj_buf) : NULL;
            s->moe_harvest_cb(s->moe_harvest_ctx, il, n_tok, hx, hi);
            s->cur_x_q8_ntok = 0;
            s->gdn_q8_ntok = 0;
            s->attn_q8_ntok = 0;
            s->shexp_q8_ntok = 0;
            s->hc_u_q8_ntok = 0;
            st = pm_begin_concurrent_slot(&b, s->m4_slot++ & 1);
            if (st != PM_OK) break;
        }

        const Q4F32Vec *next_norm = NULL;
        int norm_last = 0;
        if (fold_ok) {
            if (!is_last_stage_il) {
                if (!s->layers[il + 1].is_ple) next_norm = &s->layers[il + 1].hc_attn_norm;
            } else if (is_final_stage && lg_mode != 0) {
                next_norm = &s->w_output_hc_norm;
                norm_last = 1;
            }
        }

        st = encode_moe_layer(s, b, L, il, n_tok, s->res_hc_buf, 0,
                              next_norm, norm_last, 0, NULL, 0);
        if (st != PM_OK) break;

        if (!is_last_stage_il) {
            xn_ready = (next_norm != NULL) ? 1 : 0;
        } else {
            head_xn_ready = (next_norm != NULL) ? 1 : 0;
        }
    }

    if (st == PM_OK && lg_mode != 0) {
        int64_t h_off = (int64_t)(n_tok - 1) * hc_dim * 4;
        st = encode_hc_mix(s, b, 1, s->res_hc_buf, h_off,
                           &s->w_output_hc_norm, NULL, &s->w_output_hc_down, NULL, &s->w_output_hc_up,
                           0, 0, head_xn_ready, s->cur_x_buf, 0);
        if (st == PM_OK) {
            st = encode_linear(s, b, &s->w_output, s->cur_x_buf, 0, s->logits_buf, 0, 1, 0);
        }
        if (st == PM_OK) {
            pm_barrier(b);
            st = encode_topk64_rows(s, b, s->logits_buf, 0, 1, (int)hp->n_vocab, 0, 1.0f, QWEN4_TOPK_K);
        }
    }

    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        if (q4_drain_load_fence(s) == 0) {
            sess_err(s, "qwen4_forward_stage failed at pos=%d n_tok=%d [%d,%d): %s",
                     pos_base, n_tok, l_start, l_end, pm_log());
        }
        return -1;
    }
    if (q4_drain_load_fence(s) != 0) {
        sess_err(s, "pipelined KV load-back failed at pos=%d", pos_base);
        return -1;
    }

    if (has_stage_gdn && s->n_gdn > 0) {
        PmBuffer tmp_c = s->gdn_conv_buf;
        s->gdn_conv_buf = s->gdn_conv_alt;
        s->gdn_conv_alt = tmp_c;
        s->gdn_pend_fold_a = 0;
    }
    s->qsa_repool_nb = 0;
    if (lg_mode == 1) {
        s->topk_valid_at = pos_base + n_tok;
    }

    if (out_res_hc) {
        memcpy(out_res_hc, pm_contents(s->res_hc_buf), (size_t)n_tok * (size_t)hc_dim * sizeof(float));
    }

    (void)record_live_tokens(s, pos_base, tokens, n_tok);
    s->pos = pos_base + n_tok;
    s->mrope_pos = pos_base + n_tok;
    if (lg_mode) {
        s->logits_valid_at = s->pos;
        s->batch_logits_ptr = NULL;
        s->batch_logits_at = -1;
    }
    return 0;
}

int qwen4_forward_stage(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                        int seq_pos, int n_tokens, int compute_last_logits, float *out_res_hc) {
    if (!s || n_tokens <= 0 || seq_pos < 0) {
        if (s) (void)q4_drain_load_fence(s);
        return -1;
    }
    const int l_start = s->layer_start;
    const int hc_dim = (int)(s->gguf.hp.n_embd * s->gguf.hp.hc_count);
    if (l_start == 0 && !tokens) {
        (void)q4_drain_load_fence(s);
        return -1;
    }
    if (l_start > 0 && !in_res_hc) {
        (void)q4_drain_load_fence(s);
        return -1;
    }
    if (seq_pos == 0 && s->pos != 0) {
        qwen4_session_reset(s);
    }
    if (seq_pos != s->pos) {
        (void)q4_drain_load_fence(s);
        sess_err(s, "qwen4_forward_stage: seq_pos=%d != session pos=%d", seq_pos, s->pos);
        return -1;
    }
    if (seq_pos + n_tokens > s->max_ctx) {
        (void)q4_drain_load_fence(s);
        sess_err(s, "context overflow: pos=%d + n_tokens=%d > max_ctx=%d", seq_pos, n_tokens, s->max_ctx);
        return -1;
    }
    if (ensure_kv_capacity(s, seq_pos + n_tokens) != 0) {
        (void)q4_drain_load_fence(s);
        return -1;
    }
    if (flush_mtp_pending(s) != 0) {
        (void)q4_drain_load_fence(s);
        return -1;
    }

    for (int off = 0; off < n_tokens; off += s->prefill_chunk) {
        int chunk = (off + s->prefill_chunk <= n_tokens) ? s->prefill_chunk : (n_tokens - off);
        int is_last = (off + chunk == n_tokens);
        if (run_trunk_stage_chunk(s,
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
        set_err_str(err, err_bytes, "invalid primary session for slot open");
        return -1;
    }
    Qwen4Session *sl = (Qwen4Session *)calloc(1, sizeof(Qwen4Session));
    if (!sl) {
        set_err_str(err, err_bytes, "slot struct calloc failed");
        return -1;
    }
    *sl = *primary;
    sl->is_slot_clone = 1;
    sl->max_ctx = (slot_max_ctx > 0 && slot_max_ctx < primary->max_ctx) ? slot_max_ctx : primary->max_ctx;
    sl->max_blocks = (sl->max_ctx + 3) / 4 + 4;
    sl->mtp_ready = 0;
    sl->dflash_ready = 0;
    sl->draft_k = 0;
    sl->n_qsa_all = sl->n_qsa_trunk;
    sl->live_tokens = NULL;
    sl->live_len = 0;
    sl->live_cap = 0;
    sl->debug_kpool_f32 = NULL;
    sl->debug_kpool_cap = 0;
    sl->mtp_h_nextn = NULL;
    sl->gdn_rank1_log[0] = NULL;
    sl->gdn_rank1_log[1] = NULL;
    sl->gdn_conv_ring = NULL;
    sl->ple_conv_ring = NULL;
    sl->mtp_pend_h_buf = NULL;
    sl->qsa_scores_buf = NULL;
    sl->logits_buf = NULL;
    sl->gdn_ssm_buf = NULL;
    sl->gdn_conv_buf = NULL;
    sl->gdn_conv_alt = NULL;
    sl->ple_conv_buf = NULL;
    sl->active_snaps = 0;
    sl->prefill_progress_cb = NULL;
    sl->prefill_progress_ctx = NULL;
    sl->ng_keys = NULL;
    sl->ng_refs = NULL;
    sl->ng_indexed_len = 0;
    sl->ng_ws_indexed_len = 0;
    sl->ng_ws_ptr = NULL;
    sl->icb_queue = NULL;
    sl->icb_err_buf = NULL;
    sl->icb_exec_count = 0;
    memset(sl->icb_psos, 0, sizeof(sl->icb_psos));
    memset(sl->icb_slots, 0, sizeof(sl->icb_slots));
    memset(sl->icb_arg_buf, 0, sizeof(sl->icb_arg_buf));
    memset(sl->icb_cmd_count, 0, sizeof(sl->icb_cmd_count));
    memset(sl->icb_n_waves, 0, sizeof(sl->icb_n_waves));
    memset(sl->icb_n_ro, 0, sizeof(sl->icb_n_ro));
    memset(sl->icb_n_rw, 0, sizeof(sl->icb_n_rw));
    memset(sl->snaps, 0, sizeof(sl->snaps));
    memset(sl->qsa, 0, sizeof(sl->qsa));

    int init_cap = sl->max_ctx < 4096 ? sl->max_ctx : 4096;
    if (init_cap < 256) init_cap = sl->max_ctx;
    int init_blocks = (init_cap + 3) / 4 + 4;
    sl->kv_cap_ctx = init_cap;
    sl->kv_cap_blocks = init_blocks;

    const size_t V = (size_t)sl->gguf.hp.n_vocab;
    const size_t ssm_esz = sl->gdn_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t tok_u16 = 2u * q4_kv_head_u16(sl->kv_mode);
    const size_t kp_esz = sl->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t kv_b = (size_t)init_cap * tok_u16 * sizeof(uint16_t);
    const size_t kp_b = (size_t)init_blocks * 128u * kp_esz;
    const size_t sc_b = (size_t)QWEN4_SCORE_BATCH * (size_t)init_blocks * sizeof(uint32_t);

    if (pm_alloc_unset(V * sizeof(float), &sl->logits_buf) != PM_OK ||
        pm_alloc_unset(sc_b, &sl->qsa_scores_buf) != PM_OK ||
        pm_alloc((size_t)sl->n_gdn * 32u * 128u * 128u * ssm_esz, &sl->gdn_ssm_buf) != PM_OK ||
        pm_alloc((size_t)sl->n_gdn * 8192u * 3u * sizeof(float), &sl->gdn_conv_buf) != PM_OK ||
        pm_alloc((size_t)sl->n_gdn * 8192u * 3u * sizeof(float), &sl->gdn_conv_alt) != PM_OK ||
        pm_alloc(8192u * 9u * sizeof(float), &sl->ple_conv_buf) != PM_OK) {
        set_err_str(err, err_bytes, "slot GDN/PLE buffer alloc failed");
        qwen4_session_close(sl);
        return -1;
    }
    sl->gdn_conv_orig = sl->gdn_conv_buf;
    for (int qi = 0; qi < sl->n_qsa_trunk; qi++) {
        if (pm_alloc_unset(kv_b, &sl->qsa[qi].k_cache_bf16) != PM_OK ||
            pm_alloc_unset(kv_b, &sl->qsa[qi].v_cache_bf16) != PM_OK ||
            pm_alloc_unset(kp_b, &sl->qsa[qi].k_pool_f32) != PM_OK ||
            pm_alloc(4096u * 128u * sizeof(float), &sl->qsa[qi].k_raw_ring) != PM_OK ||
            pm_alloc(4096u * 3u * sizeof(uint32_t), &sl->qsa[qi].pos_ring) != PM_OK) {
            set_err_str(err, err_bytes, "slot QSA KV buffer alloc failed at layer %d", qi);
            qwen4_session_close(sl);
            return -1;
        }
    }
    pm_commit_residency();
    qwen4_session_reset(sl);
    *out_slot = sl;
    return 0;
}

int qwen4_session_fork_state(Qwen4Session *dst, const Qwen4Session *src) {
    if (!dst || !src || src->pos < 0 || src->pos > dst->max_ctx) return -1;
    if (q4_drain_load_fence(dst) != 0 || q4_drain_load_fence((Qwen4Session *)src) != 0) return -1;
    if (flush_gdn_lazy_fold((Qwen4Session *)src) != 0) return -1;
    if (ensure_kv_capacity(dst, src->pos) != 0) return -1;
    qwen4_session_reset(dst);
    if (src->pos == 0) return 0;

    const size_t ssm_b = (size_t)src->n_gdn * 32u * 128u * 128u * (src->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t conv_b = (size_t)src->n_gdn * 8192u * 3u * sizeof(float);
    memcpy(pm_contents(dst->gdn_ssm_buf), pm_contents(src->gdn_ssm_buf), ssm_b);
    memcpy(pm_contents(dst->gdn_conv_buf), pm_contents(src->gdn_conv_buf), conv_b);
    memcpy(pm_contents(dst->ple_conv_buf), pm_contents(src->ple_conv_buf), 8192u * 9u * sizeof(float));

    const size_t tok_u16 = 2u * q4_kv_head_u16(src->kv_mode);
    const size_t kp_esz = src->kpool_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t kv_copy_b = (size_t)src->pos * tok_u16 * sizeof(uint16_t);
    const size_t kp_copy_b = (size_t)(src->pos / 4) * 128u * kp_esz;
    for (int qi = 0; qi < dst->n_qsa_trunk; qi++) {
        memcpy(pm_contents(dst->qsa[qi].k_cache_bf16), pm_contents(src->qsa[qi].k_cache_bf16), kv_copy_b);
        memcpy(pm_contents(dst->qsa[qi].v_cache_bf16), pm_contents(src->qsa[qi].v_cache_bf16), kv_copy_b);
        if (kp_copy_b > 0) {
            memcpy(pm_contents(dst->qsa[qi].k_pool_f32), pm_contents(src->qsa[qi].k_pool_f32), kp_copy_b);
        }
        memcpy(pm_contents(dst->qsa[qi].k_raw_ring), pm_contents(src->qsa[qi].k_raw_ring), 4096u * 128u * sizeof(float));
        memcpy(pm_contents(dst->qsa[qi].pos_ring), pm_contents(src->qsa[qi].pos_ring), 4096u * 3u * sizeof(uint32_t));
    }
    if (src->live_tokens && src->live_len >= src->pos) {
        (void)record_live_tokens(dst, 0, src->live_tokens, src->pos);
    }
    dst->pos = src->pos;
    dst->mrope_pos = src->mrope_pos;
    dst->ple_prev[0] = src->ple_prev[0];
    dst->ple_prev[1] = src->ple_prev[1];
    dst->live_salt_id = src->live_salt_id;
    dst->cur_salt_id = src->cur_salt_id;
    return 0;
}

static PmStatus encode_ple_subblock_slots(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                          Qwen4Session **slots, int n_slots, PmBuffer res_hc_buf) {
    const int dim = (int)s->gguf.hp.n_embd;
    const int hc = (int)s->gguf.hp.hc_count;
    const int hc_dim = dim * hc;
    const float eps = s->gguf.hp.rms_eps;
    PmStatus st;

    s->hc_u_q8_ntok = 0;
    if (!(m4_batch_mm_on(s) && n_slots >= 5) &&
        (dim & 255) == 0 &&
        (L->ple_key.q4s4_buf != NULL || L->ple_key.q8s4_buf != NULL ||
         L->ple_value.q4s4_buf != NULL || L->ple_value.q8s4_buf != NULL) &&
        s->ple_q8_ntok != n_slots) {
        st = encode_quantize_q8_1(s, b, s->ple_emb_buf, 0, (int64_t)n_slots * dim, s->ple_q8_qs, s->ple_q8_dm);
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->ple_q8_ntok = n_slots;
    }
    st = encode_linear(s, b, &L->ple_key, s->ple_emb_buf, 0, s->moe_x_grp, 0, n_slots, 0);
    if (st != PM_OK) return st;
    st = encode_linear(s, b, &L->ple_value, s->ple_emb_buf, 0, s->ple_val_buf, 0, n_slots, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);

    const int64_t ple_g_off = (int64_t)s->prefill_chunk * hc_dim * 4;
    PmArg a_gn[12] = {
        arg_i(n_slots), arg_i(dim), arg_i(hc), arg_f(eps),
        arg_v32(s->moe_x_grp, 0, (int64_t)n_slots * hc_dim),
        arg_v32(s->ple_val_buf, 0, (int64_t)n_slots * dim),
        arg_v32(res_hc_buf, 0, (int64_t)n_slots * hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_key.f32_off, hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_query.f32_off, hc_dim),
        arg_v32(s->f32_weights_buf, L->ple_norm_conv.f32_off, hc_dim),
        arg_v32(s->moe_x_grp, ple_g_off, (int64_t)n_slots * hc_dim),
        arg_v32(s->moe_slot_out, 0, (int64_t)n_slots * hc_dim)
    };
    st = pm_launch(b, s->kernels[K_PLE_GATE], (int64_t)n_slots * hc, 256, 256, a_gn, 12);
    if (st != PM_OK) return st;
    pm_barrier(b);

    for (int j = 0; j < n_slots; j++) {
        PmArg a_cv[11] = {
            arg_i(1), arg_i(hc_dim), arg_i(0), arg_i(0),
            arg_v32(s->moe_slot_out, (int64_t)j * hc_dim * 4, hc_dim),
            arg_v32(s->moe_x_grp, ple_g_off + (int64_t)j * hc_dim * 4, hc_dim),
            arg_v32(s->f32_weights_buf, L->ple_conv1d.f32_off, hc_dim * 4),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(slots[j]->ple_conv_buf, 0, hc_dim * 9),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(res_hc_buf, (int64_t)j * hc_dim * 4, hc_dim)
        };
        st = pm_launch(b, s->kernels[K_PLE_CONV], (hc_dim + 255) / 256, 256, 256, a_cv, 11);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_gdn_layer_slots(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                       Qwen4Session **slots, int n_slots) {
    const float eps = s->gguf.hp.rms_eps;
    const int gs = L->gdn_slot;
    const int64_t state_elems = 32 * 128 * 128;
    const int64_t conv_elems = 8192 * 3;
    const int64_t state_off = (int64_t)gs * state_elems * (s->gdn_bf16 ? 2 : 4);
    const int64_t conv_off = (int64_t)gs * conv_elems * 4;
    PmStatus st;

    int qkv_stride = 8192;
    PmBuffer z_buf = s->moe_slot_out;
    int z_stride = 4096, z_off = 0;
    if (L->attn_qkv_gate.present) {
        qkv_stride = 12288;
        z_buf = s->qkv_gate_buf;
        z_stride = 12288;
        z_off = 8192;
        st = encode_linear(s, b, &L->attn_qkv_gate, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, &L->attn_qkv, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->attn_gate, s->cur_x_buf, 0, s->moe_slot_out, 0, n_slots, 0);
        if (st != PM_OK) return st;
    }

    int ba_stride = 32, split_ba = 1;
    if (L->ssm_beta_alpha.present) {
        ba_stride = 64;
        split_ba = 0;
        st = encode_linear(s, b, &L->ssm_beta_alpha, s->cur_x_buf, 0, s->ba_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, &L->ssm_beta, s->cur_x_buf, 0, s->ba_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->ssm_alpha, s->cur_x_buf, 0, s->alpha_sep_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);

    s->gdn_q8_ntok = 0;
    const int emit_q8 = ((L->ssm_out.q4s4_buf != NULL || L->ssm_out.q8s4_buf != NULL) &&
                         !(m4_batch_mm_on(s) && n_slots >= 5)) ? 1 : 0;
    const int gdn_flags = (s->gdn_bf16 & 3) | ((emit_q8 & 1) << 5);
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        PmArg a_fused[29] = {
            arg_i(1), arg_i(qkv_stride), arg_i(ba_stride), arg_i(split_ba),
            arg_i(z_stride), arg_i(z_off), arg_i(gdn_flags), arg_i(0), arg_f(eps),
            arg_v32(s->qkv_gate_buf, (int64_t)j * qkv_stride * 4, qkv_stride),
            arg_v32(z_buf, (int64_t)j * z_stride * 4, z_stride),
            arg_v32(s->ba_buf, (int64_t)j * ba_stride * 4, ba_stride),
            arg_v32(s->alpha_sep_buf, (int64_t)j * 32 * 4, 32),
            arg_v32(s->f32_weights_buf, L->ssm_conv1d.f32_off, 8192 * 4),
            arg_v32(s->f32_weights_buf, L->ssm_a.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_dt.f32_off, 32),
            arg_v32(s->f32_weights_buf, L->ssm_norm.f32_off, 128),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(sj->gdn_conv_buf, conv_off, conv_elems),
            arg_v32(sj->gdn_conv_alt, conv_off, conv_elems),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(sj->gdn_bf16 ? sj->gdn_ssm_buf : s->dummy_buf, sj->gdn_bf16 ? state_off : 0, sj->gdn_bf16 ? (state_elems / 2) : 4),
            arg_v32(sj->gdn_bf16 ? s->dummy_buf : sj->gdn_ssm_buf, sj->gdn_bf16 ? 0 : state_off, sj->gdn_bf16 ? 4 : state_elems),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->gdn_gated, (int64_t)j * 4096 * 4, 4096),
            arg_v32(emit_q8 ? s->gdn_q8_qs : s->dummy_buf, emit_q8 ? ((int64_t)j * 128 * 8 * 4) : 0, emit_q8 ? (128 * 8) : 4),
            arg_v32(emit_q8 ? s->gdn_q8_dm : s->dummy_buf, emit_q8 ? ((int64_t)j * 128 * 4)     : 0, emit_q8 ? 128       : 4)
        };
        st = pm_launch(b, s->kernels[K_GDN_STEP_FUSED], 32, 256, 256, a_fused, 29);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);
    if (emit_q8) s->gdn_q8_ntok = n_slots;

    const int64_t q8_blks = (int64_t)n_slots * 128;
    if ((n_slots < 5 || !m4_batch_mm_on(s)) &&
        !has_active_metal_2d_lora(s, &L->ssm_out) && s->gguf.hp.n_embd == 2048 && s->gguf.hp.hc_count == 4 &&
        s->hc_q8s4_buf != NULL && L->hc_ffn_norm.present &&
        ((L->ssm_out.q4s4_buf != NULL && (L->ssm_out.q4s4_byte_off & 15) == 0) ||
         (L->ssm_out.q8s4_buf != NULL && (L->ssm_out.q8s4_byte_off & 15) == 0) ||
         (L->ssm_out.q6s4_buf != NULL && (L->ssm_out.q6s4_byte_off & 15) == 0))) {
        const int64_t u_blks = (int64_t)n_slots * 256;
        const int64_t u_blks16 = (int64_t)n_slots * 512;
        if (L->ssm_out.q4s4_buf != NULL && (L->ssm_out.q4s4_byte_off & 15) == 0) {
            PmArg ahc[12] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->ssm_out.q4s4_buf, L->ssm_out.q4s4_byte_off, L->ssm_out.q4s4_nbytes / 4),
                arg_v32(s->gdn_q8_qs, 0, q8_blks * 8),
                arg_v32(s->gdn_q8_dm, 0, q8_blks),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC], (int64_t)128 * ((n_slots + 1) / 2), 128, 128, ahc, 12);
        } else if (L->ssm_out.q8s4_buf != NULL && (L->ssm_out.q8s4_byte_off & 15) == 0) {
            PmArg ahc[12] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->ssm_out.q8s4_buf, L->ssm_out.q8s4_byte_off, L->ssm_out.q8s4_nbytes / 4),
                arg_v32(s->gdn_q8_qs, 0, q8_blks * 8),
                arg_v32(s->gdn_q8_dm, 0, q8_blks),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q8S4_Q8_HC], (int64_t)128 * ((n_slots + 1) / 2), 128, 128, ahc, 12);
        } else {
            PmArg ahc[11] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->ssm_out.q6s4_buf, L->ssm_out.q6s4_byte_off, L->ssm_out.q6s4_nbytes / 4),
                arg_v32(s->gdn_gated, 0, (int64_t)n_slots * 4096),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q6S4_HC], 128, 128, 128, ahc, 11);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->hc_u_q8_ntok = n_slots;
        s->hc_u_norm_off = L->hc_ffn_norm.f32_off;
        s->hc_u_res_off = 0;
        return PM_OK;
    }

    st = encode_linear(s, b, &L->ssm_out, s->gdn_gated, 0, s->block_out_buf, 0, n_slots, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

static PmStatus encode_qsa_layer_slots(Qwen4Session *s, PmBatch b, const Q4LayerGpu *L,
                                       Qwen4Session **slots, int n_slots) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int n_head = (int)hp->n_head;
    const int n_head_kv = (int)hp->n_head_kv;
    const int s1 = (int)hp->rope_sections[1];
    const int s2 = (int)hp->rope_sections[2];
    const float theta = hp->rope_freq_base;
    const float eps = hp->rms_eps;
    PmStatus st;

    const int use_qk_merged = (!has_active_metal_2d_lora(s, &L->attn_q) &&
                               !has_active_metal_2d_lora(s, &L->attn_k) &&
                               L->attn_qk_merged.present) ? 1 : 0;
    const int use_ikq_merged = (!has_active_metal_2d_lora(s, &L->indexer_k_proj) &&
                                !has_active_metal_2d_lora(s, &L->indexer_q_proj) &&
                                L->indexer_kq_merged.present) ? 1 : 0;
    const int qg_stride = use_qk_merged ? (n_head * 512 + n_head_kv * 256) : (n_head * 512);
    const int ikq_stride = use_ikq_merged ? 640 : 512;

    if (use_qk_merged) {
        st = encode_linear(s, b, &L->attn_qk_merged, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, &L->attn_q, s->cur_x_buf, 0, s->qkv_gate_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->attn_k, s->cur_x_buf, 0, s->attn_k_buf, 0, n_slots, 0);
        if (st != PM_OK) return st;
    }
    st = encode_linear(s, b, &L->attn_v, s->cur_x_buf, 0, s->attn_v_buf, 0, n_slots, 0);
    if (st != PM_OK) return st;
    if (q4_wait_qsa_fence(s, L->qsa_slot) != PM_OK) return PM_DEVICE;
    for (int j = 0; j < n_slots; j++) {
        if (q4_wait_qsa_fence(slots[j], L->qsa_slot) != PM_OK) return PM_DEVICE;
    }
    if (use_ikq_merged) {
        st = encode_linear(s, b, &L->indexer_kq_merged, s->cur_x_buf, 0, s->idx_q_raw, 0, n_slots, 0);
        if (st != PM_OK) return st;
    } else {
        st = encode_linear(s, b, &L->indexer_k_proj, s->cur_x_buf, 0, s->idx_k_raw, 0, n_slots, 0);
        if (st != PM_OK) return st;
        st = encode_linear(s, b, &L->indexer_q_proj, s->cur_x_buf, 0, s->idx_q_raw, 0, n_slots, 0);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);

    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        Q4QsaSlot *qsj = &sj->qsa[L->qsa_slot];
        int64_t kv_cap_u16 = (int64_t)sj->kv_cap_ctx * n_head_kv * (int64_t)q4_kv_head_u16(sj->kv_mode);
        PmArg a_p[28] = {
            arg_i(1), arg_i(sj->pos), arg_i(n_head), arg_i(n_head_kv),
            arg_i(qg_stride), arg_i(use_qk_merged), arg_i(ikq_stride), arg_i(use_ikq_merged), arg_i(sj->kv_mode),
            arg_i(s1), arg_i(s2), arg_f(theta), arg_f(eps),
            arg_v32(s->qkv_gate_buf, (int64_t)j * qg_stride * 4, qg_stride),
            arg_v32(use_qk_merged ? s->dummy_buf : s->attn_k_buf, use_qk_merged ? 0 : ((int64_t)j * n_head_kv * 256 * 4), use_qk_merged ? 4 : (n_head_kv * 256)),
            arg_v32(s->attn_v_buf, (int64_t)j * n_head_kv * 256 * 4, n_head_kv * 256),
            arg_v32(s->f32_weights_buf, L->attn_q_norm.f32_off, 256),
            arg_v32(s->f32_weights_buf, L->attn_k_norm.f32_off, 256),
            arg_v32(use_ikq_merged ? s->dummy_buf : s->idx_k_raw, use_ikq_merged ? 0 : ((int64_t)j * 128 * 4), use_ikq_merged ? 4 : 128),
            arg_v32(s->idx_q_raw, (int64_t)j * ikq_stride * 4, ikq_stride),
            arg_v32(s->f32_weights_buf, L->indexer_q_norm.f32_off, 128),
            arg_v32(s->mrope_buf, (int64_t)j * 3 * 4, 3),
            arg_v32(s->attn_q_rot, (int64_t)j * n_head * 256 * 4, n_head * 256),
            arg_v16(qsj->k_cache_bf16, 0, kv_cap_u16),
            arg_v16(qsj->v_cache_bf16, 0, kv_cap_u16),
            arg_v32(qsj->k_raw_ring, 0, 4096 * 128),
            arg_v32(qsj->pos_ring, 0, 4096 * 3),
            arg_v32(s->idx_q_rot, (int64_t)j * 512 * 4, 512)
        };
        if (sj->kv_mode <= 1) {
            st = q4_launch(s, b, s->kernels[K_QSA_PREP_BF16], n_head + 2 * n_head_kv + 8, 32, 32, a_p, 28);
        } else {
            int64_t pf_tgs = (n_head + 2 * n_head_kv + 8 + 3) / 4;
            st = q4_launch(s, b, s->kernels[K_QSA_PREP_FUSED], pf_tgs, 128, 128, a_p, 28);
        }
        if (st != PM_OK) return st;
    }
    pm_barrier(b);

    int any_sparse = 0;
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        Q4QsaSlot *qsj = &sj->qsa[L->qsa_slot];
        int b_start = sj->pos / 4;
        int b_end = (sj->pos + 1) / 4;
        int64_t kp_cnt = (int64_t)sj->kv_cap_blocks * 128;
        if (b_end > b_start) {
            PmArg a_pool[12] = {
                arg_i(b_start), arg_i(b_end - b_start), arg_i(s1), arg_i(s2), arg_i(sj->kpool_fp16), arg_f(theta), arg_f(eps),
                arg_v32(qsj->k_raw_ring, 0, 4096 * 128),
                arg_v32(qsj->pos_ring, 0, 4096 * 3),
                arg_v32(s->f32_weights_buf, L->indexer_k_norm.f32_off, 128),
                arg_v32(sj->kpool_fp16 ? s->dummy_buf : qsj->k_pool_f32, 0, sj->kpool_fp16 ? 4 : kp_cnt),
                arg_v16(sj->kpool_fp16 ? qsj->k_pool_f32 : s->dummy_buf, 0, sj->kpool_fp16 ? kp_cnt : 4)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_POOL], b_end - b_start, 128, 128, a_pool, 12);
            if (st != PM_OK) return st;
        }
        if (!sj->disable_qsa && b_end > 512) any_sparse = 1;
    }
    if (any_sparse) {
        pm_barrier(b);
        for (int j = 0; j < n_slots; j++) {
            Qwen4Session *sj = slots[j];
            Q4QsaSlot *qsj = &sj->qsa[L->qsa_slot];
            int max_cb = (sj->pos + 1) / 4;
            if (sj->disable_qsa || max_cb <= 512) continue;
            int b_tiles = (max_cb + 31) / 32;
            int64_t kp_cnt = (int64_t)sj->kv_cap_blocks * 128;
            PmArg a_sc[9] = {
                arg_i(1), arg_i(sj->pos), arg_i(b_tiles), arg_i(sj->kv_cap_blocks), arg_i(sj->kpool_fp16),
                arg_v32(s->idx_q_rot, (int64_t)j * 512 * 4, 512),
                arg_v32(sj->kpool_fp16 ? s->dummy_buf : qsj->k_pool_f32, 0, sj->kpool_fp16 ? 4 : kp_cnt),
                arg_v16(sj->kpool_fp16 ? qsj->k_pool_f32 : s->dummy_buf, 0, sj->kpool_fp16 ? kp_cnt : 4),
                arg_v32(sj->qsa_scores_buf, 0, sj->kv_cap_blocks)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_SCORE], b_tiles, 128, 128, a_sc, 9);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);
        for (int j = 0; j < n_slots; j++) {
            Qwen4Session *sj = slots[j];
            int max_cb = (sj->pos + 1) / 4;
            if (sj->disable_qsa || max_cb <= 512) continue;
            PmArg a_tk[8] = {
                arg_i(1), arg_i(sj->pos), arg_i(sj->disable_qsa), arg_i(sj->kv_cap_blocks), arg_i(QWEN4_SEL_STRIDE),
                arg_v32(sj->qsa_scores_buf, 0, sj->kv_cap_blocks),
                arg_v32(s->qsa_sel_idx, (int64_t)j * QWEN4_SEL_STRIDE * 4, QWEN4_SEL_STRIDE),
                arg_v32(s->qsa_sel_cnt, (int64_t)j * 4, 1)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_TOPK], 1, 256, 256, a_tk, 8);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);
    }

    const int n_splits = QWEN4_GQA_SPLITS;
    const int64_t ml_slot_cnt = 16 * n_splits * 2;
    const int64_t acc_slot_cnt = 16 * n_splits * 256;
    const float kq_scale = 1.0f / sqrtf((float)hp->key_length);
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        Q4QsaSlot *qsj = &sj->qsa[L->qsa_slot];
        int64_t kv_cap_u16 = (int64_t)sj->kv_cap_ctx * n_head_kv * (int64_t)q4_kv_head_u16(sj->kv_mode);
        PmArg a_gqa[19] = {
            arg_i(1), arg_i(sj->pos), arg_i(sj->disable_qsa), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
            arg_i(qg_stride), arg_i(0), arg_i(sj->kv_mode), arg_f(kq_scale),
            arg_v32(s->attn_q_rot, (int64_t)j * 4096 * 4, 4096),
            arg_v32(s->qkv_gate_buf, (int64_t)j * qg_stride * 4, qg_stride),
            arg_v32(qsj->k_cache_bf16, 0, kv_cap_u16 / 2),
            arg_v32(qsj->v_cache_bf16, 0, kv_cap_u16 / 2),
            arg_v32(s->qsa_sel_idx, (int64_t)j * QWEN4_SEL_STRIDE * 4, QWEN4_SEL_STRIDE),
            arg_v32(s->qsa_sel_cnt, (int64_t)j * 4, 1),
            arg_v32(s->dummy_buf, 0, 4),
            arg_v32(s->qsa_split_ml, (int64_t)j * ml_slot_cnt * 4, ml_slot_cnt),
            arg_v32(s->qsa_split_acc, (int64_t)j * acc_slot_cnt * 4, acc_slot_cnt),
            arg_v32(s->attn_cur_buf, (int64_t)j * 4096 * 4, 4096)
        };
        st = q4_launch(s, b, s->kernels[K_QSA_GQA], 2 * n_splits, 256, 256, a_gqa, 19);
        if (st != PM_OK) return st;
    }
    pm_barrier(b);

    s->attn_q8_ntok = 0;
    const int emit_q8 = ((L->attn_output.q4s4_buf != NULL || L->attn_output.q8s4_buf != NULL) &&
                         !(m4_batch_mm_on(s) && n_slots >= 5)) ? 1 : 0;
    if (n_splits > 1) {
        for (int j = 0; j < n_slots; j++) {
            Qwen4Session *sj = slots[j];
            PmArg a_red[11] = {
                arg_i(1), arg_i(n_splits), arg_i(qg_stride), arg_i(sj->kv_mode), arg_i(emit_q8),
                arg_v32(s->qsa_split_ml, (int64_t)j * ml_slot_cnt * 4, ml_slot_cnt),
                arg_v32(s->qsa_split_acc, (int64_t)j * acc_slot_cnt * 4, acc_slot_cnt),
                arg_v32(s->qkv_gate_buf, (int64_t)j * qg_stride * 4, qg_stride),
                arg_v32(s->attn_cur_buf, (int64_t)j * 4096 * 4, 4096),
                arg_v32(emit_q8 ? s->attn_q8_qs : s->dummy_buf, emit_q8 ? ((int64_t)j * 128 * 8 * 4) : 0, emit_q8 ? (128 * 8) : 4),
                arg_v32(emit_q8 ? s->attn_q8_dm : s->dummy_buf, emit_q8 ? ((int64_t)j * 128 * 4)     : 0, emit_q8 ? 128       : 4)
            };
            st = q4_launch(s, b, s->kernels[K_QSA_RED], 16, 256, 256, a_red, 11);
            if (st != PM_OK) return st;
        }
        pm_barrier(b);
        if (emit_q8) s->attn_q8_ntok = n_slots;
    }

    if ((n_slots < 5 || !m4_batch_mm_on(s)) &&
        !has_active_metal_2d_lora(s, &L->attn_output) && hp->n_embd == 2048 && hp->hc_count == 4 &&
        s->hc_q8s4_buf != NULL && L->hc_ffn_norm.present &&
        ((L->attn_output.q4s4_buf != NULL && (L->attn_output.q4s4_byte_off & 15) == 0) ||
         (L->attn_output.q8s4_buf != NULL && (L->attn_output.q8s4_byte_off & 15) == 0) ||
         (L->attn_output.q6s4_buf != NULL && (L->attn_output.q6s4_byte_off & 15) == 0))) {
        const int64_t u_blks = (int64_t)n_slots * 256;
        const int64_t u_blks16 = (int64_t)n_slots * 512;
        if (L->attn_output.q4s4_buf != NULL && (L->attn_output.q4s4_byte_off & 15) == 0) {
            if (s->attn_q8_ntok != n_slots) {
                st = encode_quantize_q8_1(s, b, s->attn_cur_buf, 0, (int64_t)n_slots * 4096, s->attn_q8_qs, s->attn_q8_dm);
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->attn_q8_ntok = n_slots;
            }
            const int64_t x_blks = (int64_t)n_slots * 128;
            PmArg ahc[12] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->attn_output.q4s4_buf, L->attn_output.q4s4_byte_off, L->attn_output.q4s4_nbytes / 4),
                arg_v32(s->attn_q8_qs, 0, x_blks * 8),
                arg_v32(s->attn_q8_dm, 0, x_blks),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q4S4_Q8_HC], (int64_t)128 * ((n_slots + 1) / 2), 128, 128, ahc, 12);
        } else if (L->attn_output.q8s4_buf != NULL && (L->attn_output.q8s4_byte_off & 15) == 0) {
            if (s->attn_q8_ntok != n_slots) {
                st = encode_quantize_q8_1(s, b, s->attn_cur_buf, 0, (int64_t)n_slots * 4096, s->attn_q8_qs, s->attn_q8_dm);
                if (st != PM_OK) return st;
                pm_barrier(b);
                s->attn_q8_ntok = n_slots;
            }
            const int64_t x_blks = (int64_t)n_slots * 128;
            PmArg ahc[12] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->attn_output.q8s4_buf, L->attn_output.q8s4_byte_off, L->attn_output.q8s4_nbytes / 4),
                arg_v32(s->attn_q8_qs, 0, x_blks * 8),
                arg_v32(s->attn_q8_dm, 0, x_blks),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q8S4_Q8_HC], (int64_t)128 * ((n_slots + 1) / 2), 128, 128, ahc, 12);
        } else {
            PmArg ahc[11] = {
                arg_i(4096), arg_i(n_slots),
                arg_v32(L->attn_output.q6s4_buf, L->attn_output.q6s4_byte_off, L->attn_output.q6s4_nbytes / 4),
                arg_v32(s->attn_cur_buf, 0, (int64_t)n_slots * 4096),
                arg_v32(s->hc_inj_buf, 0, (int64_t)n_slots * 4),
                arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->f32_weights_buf, L->hc_ffn_norm.f32_off, 8192),
                arg_v32(s->hc_ss_part, 0, u_blks16),
                arg_v32(s->hc_u_buf, 0, (int64_t)n_slots * 8192),
                arg_v32(s->hc_u_qs, 0, u_blks * 8),
                arg_v32(s->hc_u_dm, 0, u_blks16)
            };
            st = q4_launch(s, b, s->kernels[K_P32_Q6S4_HC], 128, 128, 128, ahc, 11);
        }
        if (st != PM_OK) return st;
        pm_barrier(b);
        s->hc_u_q8_ntok = n_slots;
        s->hc_u_norm_off = L->hc_ffn_norm.f32_off;
        s->hc_u_res_off = 0;
        return PM_OK;
    }

    st = encode_linear(s, b, &L->attn_output, s->attn_cur_buf, 0, s->block_out_buf, 0, n_slots, 0);
    if (st != PM_OK) return st;
    pm_barrier(b);
    return PM_OK;
}

int qwen4_step_slots(Qwen4Session **slots, const int32_t *tokens, int n_slots) {
    if (!slots || !tokens || n_slots < 1 || n_slots > QWEN4_MTP_RING_SLOTS) return -1;
    if (n_slots == 1) return qwen4_step(slots[0], tokens[0], 1);

    Qwen4Session *s = slots[0];
    if (!s) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int hc_dim = dim * hc;
    const int V = (int)hp->n_vocab;

    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        if (!sj || sj->pos + 1 > sj->max_ctx || tokens[j] < 0 || tokens[j] >= V) return -1;
        if (sj->mtp_pend_a > 0 && flush_mtp_pending(sj) != 0) return -1;
        if (sj->gdn_pend_fold_a > 0 && flush_gdn_lazy_fold(sj) != 0) return -1;
        if (ensure_kv_capacity(sj, sj->pos + 1) != 0) return -1;
    }

    s->cur_x_bf16_ntok = 0;
    s->cur_x_q8_ntok = 0;
    s->gdn_q8_ntok = 0;
    s->attn_q8_ntok = 0;
    s->shexp_q8_ntok = 0;
    s->ple_q8_ntok = 0;
    s->hc_u_q8_ntok = 0;
    s->trunk_has_tree = 0;
    s->qsa_has_tree_mask = 0;
    s->in_multi_slot_batch = 1;
    if (s->hc_inj_a_buf) s->hc_inj_buf = s->hc_inj_a_buf;

    uint32_t *t_dst = (uint32_t *)pm_contents(s->toks_buf);
    uint32_t *m_dst = (uint32_t *)pm_contents(s->mrope_buf);
    for (int j = 0; j < n_slots; j++) {
        t_dst[j] = (uint32_t)tokens[j];
        uint32_t p = (uint32_t)slots[j]->mrope_pos;
        m_dst[j * 3 + 0] = p;
        m_dst[j * 3 + 1] = p;
        m_dst[j * 3 + 2] = p;
    }

    const int has_ple = (hp->n_ple == 1 && hp->ple_layer >= 0);
    const int async_ple = (has_ple && hp->ple_layer >= 1 && (int)hp->n_layer > hp->ple_layer &&
                           pm_is_m4() && !getenv("PM_PASS_PROF"));
    const int skip_all_hc_q8 = (m4_batch_mm_on(s) && n_slots >= 5);
    const int fold_ok = (dim == 2048 && hc == 4);

    uint64_t t_b0 = 0;
    int sl_b0 = 0;
    int start_il = 0;
    int xn_ready = 0;

    if (async_ple) {
        PmBatch b0 = NULL;
        if (pm_begin_concurrent_slot(&b0, s->m4_slot++ & 1) != PM_OK) {
            s->in_multi_slot_batch = 0;
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "pm_begin b0 failed in qwen4_step_slots: %s", pm_log());
            return -1;
        }
        PmArg a_emb0[12] = {
            arg_i(n_slots), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
            arg_v32(s->toks_buf, 0, n_slots),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (n_slots + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)n_slots * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_slots * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * hc_dim)
        };
        PmStatus st0 = pm_launch(b0, s->kernels[K_EMBED_HC], n_slots, 256, 256, a_emb0, 12);
        if (st0 == PM_OK) pm_barrier(b0);

        for (int il = 0; il < hp->ple_layer && st0 == PM_OK; il++) {
            const Q4LayerGpu *L = &s->layers[il];
            if (skip_all_hc_q8) s->skip_next_hc_q8 = 1;
            st0 = encode_hc_mix(s, b0, n_slots, s->res_hc_buf, 0,
                                &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                                1, 0, xn_ready, s->cur_x_buf, 0);
            if (st0 != PM_OK) break;
            if (L->is_recurrent) st0 = encode_gdn_layer_slots(s, b0, L, slots, n_slots);
            else st0 = encode_qsa_layer_slots(s, b0, L, slots, n_slots);
            if (st0 != PM_OK) break;
            if (skip_all_hc_q8) s->skip_next_hc_q8 = 1;
            st0 = encode_hc_mix(s, b0, n_slots, s->res_hc_buf, 0,
                                &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                                1, 1, 0, s->cur_x_buf, 0);
            if (st0 != PM_OK) break;
            const Q4F32Vec *next_norm = (fold_ok && !s->layers[il + 1].is_ple) ? &s->layers[il + 1].hc_attn_norm : NULL;
            st0 = encode_moe_layer(s, b0, L, il, n_slots, s->res_hc_buf, 0, next_norm, 0, 0, NULL, 0);
            if (st0 != PM_OK) break;
            xn_ready = (next_norm != NULL) ? 1 : 0;
        }
        if (st0 != PM_OK) {
            pm_abort(b0);
            s->in_multi_slot_batch = 0;
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "qwen4_step_slots b0 encode failed: %s", pm_log());
            return -1;
        }
        if (pm_submit_async(b0, &t_b0, &sl_b0) != PM_OK) {
            s->in_multi_slot_batch = 0;
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "qwen4_step_slots b0 submit failed: %s", pm_log());
            return -1;
        }
        start_il = hp->ple_layer;
    }

    if (has_ple) {
        for (int j = 0; j < n_slots; j++) {
            s->ple_prev_scr[j * 2 + 0] = slots[j]->ple_prev[0];
            s->ple_prev_scr[j * 2 + 1] = slots[j]->ple_prev[1];
        }
        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, NULL, (size_t)n_slots,
                                      s->ple_prev_scr, s->ple_rows_scr) != QWEN4_ADMIT_OK) {
            if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
            s->in_multi_slot_batch = 0;
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "batched PLE n-gram hash failed");
            return -1;
        }
        char gerr[256] = {0};
        if (qwen4_ple_gather_f32(&s->gguf, s->ple_rows_scr, (size_t)n_slots * (size_t)hp->ple_n_heads,
                                 1, (float *)pm_contents(s->ple_emb_buf), gerr, sizeof(gerr)) != QWEN4_ADMIT_OK) {
            if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
            s->in_multi_slot_batch = 0;
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "batched PLE mmap gather failed: %s", gerr);
            return -1;
        }
    }

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        if (t_b0 > 0) (void)pm_wait_ticket(t_b0, sl_b0, NULL);
        s->in_multi_slot_batch = 0;
        (void)q4_drain_load_fence(s);
        for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
        sess_err(s, "pm_begin_concurrent_slot failed in qwen4_step_slots: %s", pm_log());
        return -1;
    }
    PmStatus st = PM_OK;
    if (!async_ple) {
        PmArg a_emb[12] = {
            arg_i(n_slots), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
            arg_v32(s->toks_buf, 0, n_slots),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (n_slots + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)n_slots * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)n_slots * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)n_slots * hc_dim)
        };
        st = pm_launch(b, s->kernels[K_EMBED_HC], n_slots, 256, 256, a_emb, 12);
        if (st == PM_OK && !s->m5_mode && has_ple && !skip_all_hc_q8 && (dim & 255) == 0) {
            st = encode_quantize_q8_1(s, b, s->ple_emb_buf, 0, (int64_t)n_slots * dim, s->ple_q8_qs, s->ple_q8_dm);
            if (st == PM_OK) s->ple_q8_ntok = n_slots;
        }
        if (st == PM_OK) pm_barrier(b);
    }

    int head_xn_ready = 0;
    for (int il = start_il; il < (int)hp->n_layer && st == PM_OK; il++) {
        const Q4LayerGpu *L = &s->layers[il];
        const int is_last_il = (il + 1 == (int)hp->n_layer);

        if (L->is_ple) {
            st = encode_ple_subblock_slots(s, b, L, slots, n_slots, s->res_hc_buf);
            if (st != PM_OK) break;
            xn_ready = 0;
        }
        if (skip_all_hc_q8) s->skip_next_hc_q8 = 1;
        st = encode_hc_mix(s, b, n_slots, s->res_hc_buf, 0,
                           &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                           1, 0, xn_ready, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        if (L->is_recurrent) {
            st = encode_gdn_layer_slots(s, b, L, slots, n_slots);
        } else {
            st = encode_qsa_layer_slots(s, b, L, slots, n_slots);
        }
        if (st != PM_OK) break;

        if (skip_all_hc_q8) s->skip_next_hc_q8 = 1;
        st = encode_hc_mix(s, b, n_slots, s->res_hc_buf, 0,
                           &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                           1, 1, 0, s->cur_x_buf, 0);
        if (st != PM_OK) break;

        const Q4F32Vec *next_norm = NULL;
        if (fold_ok) {
            if (!is_last_il) {
                if (!s->layers[il + 1].is_ple) next_norm = &s->layers[il + 1].hc_attn_norm;
            } else {
                next_norm = &s->w_output_hc_norm;
            }
        }
        st = encode_moe_layer(s, b, L, il, n_slots, s->res_hc_buf, 0, next_norm, 0, 0, NULL, 0);
        if (st != PM_OK) break;
        if (!is_last_il) xn_ready = (next_norm != NULL) ? 1 : 0;
        else head_xn_ready = (next_norm != NULL) ? 1 : 0;
    }

    if (st == PM_OK) {
        if (skip_all_hc_q8) s->skip_next_hc_q8 = 1;
        st = encode_hc_mix(s, b, n_slots, s->res_hc_buf, 0,
                           &s->w_output_hc_norm, NULL, &s->w_output_hc_down, NULL, &s->w_output_hc_up,
                           0, 0, head_xn_ready, s->cur_x_buf, 0);
    }
    if (st == PM_OK) {
        st = encode_linear(s, b, &s->w_output, s->cur_x_buf, 0, s->verify_logits, 0, n_slots, 0);
    }
    if (st == PM_OK) {
        pm_barrier(b);
        st = encode_argmax_rows(s, b, s->verify_logits, 0, n_slots);
    }
    s->in_multi_slot_batch = 0;

    double gs = 0.0;
    if (async_ple && t_b0 > 0) {
        uint64_t t_b1 = 0;
        int sl_b1 = 0;
        PmStatus sub_st = (st == PM_OK) ? pm_submit_async_after(b, t_b0, &t_b1, &sl_b1) : st;
        if (st != PM_OK) pm_abort(b);
        double gs0 = 0.0;
        PmStatus w0 = pm_wait_ticket(t_b0, sl_b0, &gs0);
        PmStatus w1 = (sub_st == PM_OK) ? pm_wait_ticket(t_b1, sl_b1, &gs) : sub_st;
        if (st != PM_OK || sub_st != PM_OK || w0 != PM_OK || w1 != PM_OK) {
            (void)q4_drain_load_fence(s);
            for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
            sess_err(s, "qwen4_step_slots async forward failed (n_slots=%d): %s", n_slots, pm_log());
            return -1;
        }
    } else if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        (void)q4_drain_load_fence(s);
        for (int j = 0; j < n_slots; j++) (void)q4_drain_load_fence(slots[j]);
        sess_err(s, "qwen4_step_slots forward failed (n_slots=%d): %s", n_slots, pm_log());
        return -1;
    }
    if (q4_drain_load_fence(s) != 0) return -1;
    for (int j = 0; j < n_slots; j++) {
        if (q4_drain_load_fence(slots[j]) != 0) return -1;
    }

    const float *vlg = (const float *)pm_contents(s->verify_logits);
    const uint32_t *garg = (const uint32_t *)pm_contents(s->argmax_out);
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        if (sj->n_gdn > 0) {
            PmBuffer tmp_c = sj->gdn_conv_buf;
            sj->gdn_conv_buf = sj->gdn_conv_alt;
            sj->gdn_conv_alt = tmp_c;
        }
        if (has_ple) {
            sj->ple_prev[0] = sj->ple_prev[1];
            sj->ple_prev[1] = tokens[j];
        }
        (void)record_live_tokens(sj, sj->pos, &tokens[j], 1);
        sj->pos += 1;
        sj->mrope_pos += 1;
        sj->mtp_pos = 0;
        sj->logits_valid_at = sj->pos;
        sj->topk_valid_at = -1;
        sj->batch_logits_ptr = vlg + (size_t)j * (size_t)V;
        sj->batch_logits_at = sj->pos;
        sj->batch_argmax_id = (int32_t)garg[j];
        for (int qi = 0; qi < sj->n_qsa_trunk; qi++) sj->qsa[qi].has_last_q = 1;
    }
    return 0;
}

/* ---- Sampling & Filtered Distribution Builder ---- */

static inline uint64_t xorshift64s(uint64_t *state) {
    uint64_t x = (*state != 0) ? *state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline double rand_u01(uint64_t *state) {
    double u = (double)(xorshift64s(state) >> 11) * (1.0 / 9007199254740992.0);
    if (u >= 1.0) u = 0.9999999999999999;
    return u;
}

static int is_greedy_params(const Qwen4SampleParams *p) {
    if (!p) return 1;
    return (p->temperature <= 1e-6f) || (p->top_k == 1);
}

/* Builds exact penalized + top-k + top-p normalized probability vector out_probs[0..V-1]. */
static void build_filtered_probs(const float *raw_logits, int V, const Qwen4SampleParams *p,
                                 const int32_t *extra_recent, int n_extra_recent,
                                 float *out_probs, int32_t *work_idx) {
    const float temp = (p && p->temperature > 1e-6f) ? p->temperature : 1.0f;
    const float inv_t = 1.0f / temp;
    const float pres_p = p ? p->presence_penalty : 0.0f;
    const float freq_p = p ? p->frequency_penalty : 0.0f;

    memcpy(out_probs, raw_logits, (size_t)V * sizeof(float));

    /* Additive in-decoder harness logit shaping (close bias, decaying rollback bias, indent mask) */
    if (p) {
        if (p->close_bias_val != 0.0f && p->close_bias_tok >= 0 && p->close_bias_tok < V) {
            out_probs[p->close_bias_tok] += p->close_bias_val;
        }
        if (p->n_neg_bias > 0 && p->neg_bias_toks && p->neg_bias_vals) {
            for (int i = 0; i < p->n_neg_bias; i++) {
                int32_t tid = p->neg_bias_toks[i];
                if (tid >= 0 && tid < V) out_probs[tid] += p->neg_bias_vals[i];
            }
        }
        if (p->mask_indent && p->space_only_mask) {
            for (int v = 0; v < V; v++) {
                if (p->space_only_mask[v]) out_probs[v] = -3.0e38f;
            }
        }
    }

    if ((pres_p != 0.0f || freq_p != 0.0f) && ((p && p->n_recent_tokens > 0) || n_extra_recent > 0)) {
        int n_u = 0;
        if (p && p->recent_tokens && p->n_recent_tokens > 0) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) work_idx[tid] = 0;
            }
        }
        for (int i = 0; i < n_extra_recent; i++) {
            int32_t tid = extra_recent[i];
            if (tid >= 0 && tid < V) work_idx[tid] = 0;
        }
        int32_t stack_uniq[4096];
        int use_stack = 1;
        if (p && p->recent_tokens && p->n_recent_tokens > 0) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) {
                    if (work_idx[tid] == 0) {
                        if (n_u < 4096) stack_uniq[n_u++] = tid;
                        else use_stack = 0;
                    }
                    work_idx[tid]++;
                }
            }
        }
        for (int i = 0; i < n_extra_recent; i++) {
            int32_t tid = extra_recent[i];
            if (tid >= 0 && tid < V) {
                if (work_idx[tid] == 0) {
                    if (n_u < 4096) stack_uniq[n_u++] = tid;
                    else use_stack = 0;
                }
                work_idx[tid]++;
            }
        }
        if (use_stack) {
            for (int u = 0; u < n_u; u++) {
                int32_t tid = stack_uniq[u];
                out_probs[tid] -= pres_p + freq_p * (float)work_idx[tid];
                work_idx[tid] = 0;
            }
        } else {
            for (int v = 0; v < V; v++) {
                if (work_idx[v] > 0) {
                    out_probs[v] -= pres_p + freq_p * (float)work_idx[v];
                    work_idx[v] = 0;
                }
            }
        }
    }

    int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
    float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    float min_p = (p && p->min_p > 0.0f && p->min_p < 1.0f) ? p->min_p : 0.0f;

    if (top_k == 0 && top_p >= 1.0f && min_p <= 0.0f) {
        float mx = -FLT_MAX;
        int has_mx = 0;
        for (int v = 0; v < V; v++) {
            float lv = out_probs[v];
            if (q4_logit_is_unmasked_f32(lv) && (!has_mx || lv > mx)) {
                mx = lv;
                has_mx = 1;
            }
        }
        if (!has_mx) {
            memset(out_probs, 0, (size_t)V * sizeof(float));
            return;
        }
        double sum = 0.0;
        for (int v = 0; v < V; v++) {
            float lv = out_probs[v];
            if (!q4_logit_is_unmasked_f32(lv)) {
                out_probs[v] = 0.0f;
                continue;
            }
            float d = (lv - mx) * inv_t;
            float e = (d > -20.0f) ? expf(d) : 0.0f;
            out_probs[v] = e;
            sum += (double)e;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        for (int v = 0; v < V; v++) out_probs[v] *= inv_s;
        return;
    }

    /* Select candidate set (if top_k == 0 with top_p < 1, pre-filter to top 1024 unless mass < top_p) */
    int k_cap = top_k > 0 ? top_k : (V < 1024 ? V : 1024);
    float mx = -FLT_MAX;
    int has_mx = 0;
    for (int v = 0; v < V; v++) {
        float lv = out_probs[v];
        if (q4_logit_is_unmasked_f32(lv) && (!has_mx || lv > mx)) {
            mx = lv;
            has_mx = 1;
        }
    }
    if (!has_mx) {
        memset(out_probs, 0, (size_t)V * sizeof(float));
        return;
    }

    /* Partial selection of top k_cap */
    for (int i = 0; i < k_cap; i++) work_idx[i] = -1;
    float kth_val = -FLT_MAX;
    int count = 0;
    for (int v = 0; v < V; v++) {
        float lv = out_probs[v];
        if (!q4_logit_is_unmasked_f32(lv)) continue;
        if (count == k_cap && lv <= kth_val) continue;
        int ins = (count < k_cap) ? count++ : (k_cap - 1);
        while (ins > 0 && lv > out_probs[work_idx[ins - 1]]) {
            work_idx[ins] = work_idx[ins - 1];
            ins--;
        }
        work_idx[ins] = v;
        kth_val = out_probs[work_idx[count - 1]];
    }
    if (count <= 0) {
        memset(out_probs, 0, (size_t)V * sizeof(float));
        return;
    }

    /* Full softmax denominator if top_k == 0 (for exact top_p check), else over top_k */
    double full_sum = 0.0;
    if (top_k == 0) {
        for (int v = 0; v < V; v++) {
            float lv = out_probs[v];
            if (!q4_logit_is_unmasked_f32(lv)) continue;
            float d = (lv - mx) * inv_t;
            if (d > -20.0f) full_sum += (double)expf(d);
        }
    }

    double top_sum = 0.0;
    int keep = count;
    const float min_p_cut = (min_p > 0.0f) ? (mx + temp * logf(min_p)) : Q4_MASK_FLOOR;
    for (int i = 0; i < count; i++) {
        if (min_p > 0.0f && (!isfinite(min_p_cut) || out_probs[work_idx[i]] < min_p_cut)) {
            keep = i;
            break;
        }
        double ev = (double)expf((out_probs[work_idx[i]] - mx) * inv_t);
        top_sum += ev;
        if (top_k == 0 && top_p < 1.0f && full_sum > 0.0 && (top_sum / full_sum) >= (double)top_p) {
            keep = i + 1;
            break;
        }
    }
    if (top_k > 0 && top_p < 1.0f && top_sum > 0.0) {
        double cum = 0.0;
        int p_lim = keep;
        for (int i = 0; i < p_lim; i++) {
            cum += (double)expf((out_probs[work_idx[i]] - mx) * inv_t) / top_sum;
            if (cum >= (double)top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    /* Zero out non-kept and normalize kept */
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

static int32_t greedy_argmax_penalized_ex(const float *raw_logits, int V, const Qwen4SampleParams *p,
                                          const int32_t *extra_recent, int n_extra_recent, int32_t *work_idx,
                                          uint32_t fallback_eos_id, int *out_eos_fb) {
    if (out_eos_fb) *out_eos_fb = 0;
    const float pres_p = p ? p->presence_penalty : 0.0f;
    const float freq_p = p ? p->frequency_penalty : 0.0f;
    int has_pen = (pres_p != 0.0f || freq_p != 0.0f) && ((p && p->n_recent_tokens > 0) || n_extra_recent > 0);
    int32_t stack_uniq[4096];
    int n_u = 0;
    int use_stack = 1;
    if (has_pen) {
        if (p && p->recent_tokens) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) work_idx[tid] = 0;
            }
        }
        for (int i = 0; i < n_extra_recent; i++) {
            int32_t tid = extra_recent[i];
            if (tid >= 0 && tid < V) work_idx[tid] = 0;
        }
        if (p && p->recent_tokens) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) {
                    if (work_idx[tid] == 0) {
                        if (n_u < 4096) stack_uniq[n_u++] = tid;
                        else use_stack = 0;
                    }
                    work_idx[tid]++;
                }
            }
        }
        for (int i = 0; i < n_extra_recent; i++) {
            int32_t tid = extra_recent[i];
            if (tid >= 0 && tid < V) {
                if (work_idx[tid] == 0) {
                    if (n_u < 4096) stack_uniq[n_u++] = tid;
                    else use_stack = 0;
                }
                work_idx[tid]++;
            }
        }
        if (!use_stack) {
            memset(work_idx, 0, (size_t)V * sizeof(int32_t));
            if (p && p->recent_tokens) {
                for (int i = 0; i < p->n_recent_tokens; i++) {
                    int32_t tid = p->recent_tokens[i];
                    if (tid >= 0 && tid < V) work_idx[tid]++;
                }
            }
            for (int i = 0; i < n_extra_recent; i++) {
                int32_t tid = extra_recent[i];
                if (tid >= 0 && tid < V) work_idx[tid]++;
            }
        }
    }
    int32_t best = -1;
    float best_v = Q4_MASK_FLOOR;
    const int has_cb = (p && p->close_bias_val != 0.0f && p->close_bias_tok >= 0 && p->close_bias_tok < V);
    const int has_nb = (p && p->n_neg_bias > 0 && p->neg_bias_toks && p->neg_bias_vals);
    const int has_im = (p && p->mask_indent && p->space_only_mask);
    for (int v = 0; v < V; v++) {
        if (has_im && p->space_only_mask[v]) continue;
        float lv = raw_logits[v];
        if (!q4_logit_is_unmasked_f32(lv)) continue;
        if (has_pen && work_idx[v] > 0) lv -= pres_p + freq_p * (float)work_idx[v];
        if (has_cb && v == p->close_bias_tok) lv += p->close_bias_val;
        if (has_nb) {
            for (int nb = 0; nb < p->n_neg_bias; nb++) {
                if (p->neg_bias_toks[nb] == v) { lv += p->neg_bias_vals[nb]; break; }
            }
        }
        if (!q4_logit_is_unmasked_f32(lv)) continue;
        if (best < 0 || lv > best_v) {
            best_v = lv;
            best = v;
        }
    }
    if (has_pen) {
        if (use_stack) {
            for (int u = 0; u < n_u; u++) work_idx[stack_uniq[u]] = 0;
        } else {
            memset(work_idx, 0, (size_t)V * sizeof(int32_t));
        }
    }
    if (best < 0) {
        if (out_eos_fb) *out_eos_fb = 1;
        return (int32_t)fallback_eos_id;
    }
    return best;
}

static int32_t greedy_argmax_penalized(const float *raw_logits, int V, const Qwen4SampleParams *p,
                                       const int32_t *extra_recent, int n_extra_recent, int32_t *work_idx) {
    return greedy_argmax_penalized_ex(raw_logits, V, p, extra_recent, n_extra_recent, work_idx,
                                      (uint32_t)QWEN4_TOK_IM_END, NULL);
}

/* Packs deduplicated `(row << 20) | col_idx` penalty entries in O(n_recent) with 0 `memset(V)`.
   Returns >= 0 entry count on success, or -1 if unique tokens exceed `QWEN4_PEN_CAP` per row. */
static int pack_sparse_penalties_1row(Qwen4Session *s, const Qwen4SampleParams *p,
                                      const int32_t *extra_recent, int n_extra_recent, int use_dv) {
    if (!p) return 0;
    const float pres_p = p->presence_penalty;
    const float freq_p = p->frequency_penalty;
    if (pres_p == 0.0f && freq_p == 0.0f) return 0;
    if (p->n_recent_tokens <= 0 && n_extra_recent <= 0) return 0;

    const int V = (int)s->gguf.hp.n_vocab;
    int32_t *cnts = s->sample_idx;
    int32_t *uniq = s->pen_uniq_scr;
    int n_u = 0;

    if (p->recent_tokens && p->n_recent_tokens > 0) {
        for (int i = 0; i < p->n_recent_tokens; i++) {
            int32_t tid = p->recent_tokens[i];
            if (tid >= 0 && tid < V) {
                if (cnts[tid] == 0) uniq[n_u++] = tid;
                cnts[tid]++;
            }
        }
    }
    for (int i = 0; i < n_extra_recent; i++) {
        int32_t tid = extra_recent[i];
        if (tid >= 0 && tid < V) {
            if (cnts[tid] == 0) uniq[n_u++] = tid;
            cnts[tid]++;
        }
    }

    uint32_t *pk_dst = (uint32_t *)pm_contents(s->pen_packed_buf);
    float    *dl_dst = (float *)pm_contents(s->pen_delta_buf);
    int n_out = 0;
    int overflow = 0;
    for (int u = 0; u < n_u; u++) {
        int32_t tid = uniq[u];
        int c = cnts[tid];
        cnts[tid] = 0;
        int col = use_dv ? (s->dvocab_rev ? s->dvocab_rev[tid] : -1) : tid;
        if (col >= 0) {
            if (n_out >= QWEN4_PEN_CAP) { overflow = 1; continue; }
            pk_dst[n_out] = (uint32_t)col;
            dl_dst[n_out] = pres_p + freq_p * (float)c;
            n_out++;
        }
    }
    return overflow ? -1 : n_out;
}

static int pack_sparse_penalties_verify(Qwen4Session *s, const Qwen4SampleParams *p,
                                        const int32_t *verify_batch, int n_rows) {
    if (!p) return 0;
    const float pres_p = p->presence_penalty;
    const float freq_p = p->frequency_penalty;
    if (pres_p == 0.0f && freq_p == 0.0f) return 0;

    const int V = (int)s->gguf.hp.n_vocab;
    int32_t *cnts = s->sample_idx;
    int32_t *uniq = s->pen_uniq_scr;
    int n_base = 0;

    if (p->recent_tokens && p->n_recent_tokens > 0) {
        for (int i = 0; i < p->n_recent_tokens; i++) {
            int32_t tid = p->recent_tokens[i];
            if (tid >= 0 && tid < V) {
                if (cnts[tid] == 0) uniq[n_base++] = tid;
                cnts[tid]++;
            }
        }
    }

    uint32_t *pk_dst = (uint32_t *)pm_contents(s->pen_packed_buf);
    float    *dl_dst = (float *)pm_contents(s->pen_delta_buf);
    const int cap = QWEN4_MTP_RING_SLOTS * QWEN4_PEN_CAP;
    int n_out = 0;
    int overflow = 0;

    for (int j = 0; j < n_rows; j++) {
        int n_row_u = n_base;
        if (verify_batch) {
            for (int m = 0; m <= j; m++) {
                int32_t tid = verify_batch[m];
                if (tid >= 0 && tid < V) {
                    if (cnts[tid] == 0) uniq[n_row_u++] = tid;
                    cnts[tid]++;
                }
            }
        }
        for (int u = 0; u < n_row_u; u++) {
            int32_t tid = uniq[u];
            int c = cnts[tid];
            if (c > 0) {
                if (n_out < cap) {
                    pk_dst[n_out] = ((uint32_t)j << 20) | (uint32_t)tid;
                    dl_dst[n_out] = pres_p + freq_p * (float)c;
                    n_out++;
                } else {
                    overflow = 1;
                }
            }
        }
        if (verify_batch) {
            for (int m = 0; m <= j; m++) {
                int32_t tid = verify_batch[m];
                if (tid >= 0 && tid < V) cnts[tid]--;
            }
        }
    }

    for (int u = 0; u < n_base; u++) cnts[uniq[u]] = 0;
    return overflow ? -1 : n_out;
}

static void clear_sparse_prob_row(float *row_probs, int V, int32_t *nz_idx, int *nz_cnt) {
    if (*nz_cnt < 0) {
        memset(row_probs, 0, (size_t)V * sizeof(float));
    } else {
        for (int i = 0; i < *nz_cnt; i++) row_probs[nz_idx[i]] = 0.0f;
    }
    *nz_cnt = 0;
}

/* Attempts exact distribution construction + optional sampling over `<= 64` GPU top-k candidates (`< 0.4 us`).
   Returns 1 on exact hit (populating `opt_prob_row` sparsely if non-NULL, plus `*out_chosen` / `*out_chosen_prob` if `rp != NULL`),
   or 0 if >64 candidates are needed (e.g., `top_k > 64`, `top_k == 0 && top_p >= 1.0`, or `top64` mass `< top_p`). */
static int try_gpu_topk64_probs(const float *tk_val, const uint32_t *tk_idx, float full_exp_sum,
                                int V, const Qwen4SampleParams *p,
                                float *opt_prob_row, int32_t *opt_nz_idx, int *opt_nz_cnt,
                                uint64_t *rp, int32_t *out_chosen, float *out_chosen_prob) {
    const float temp = (p && p->temperature > 1e-6f) ? p->temperature : 1.0f;
    const float inv_t = 1.0f / temp;
    const int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
    const float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    const float min_p = (p && p->min_p > 0.0f && p->min_p < 1.0f) ? p->min_p : 0.0f;

    if (top_k > QWEN4_TOPK_K) return 0;
    if (top_k == 0 && top_p >= 1.0f && min_p <= 0.0f) return 0;

    const int cand_n = (top_k > 0) ? top_k : QWEN4_TOPK_K;
    const float mx = tk_val[0];
    if (mx <= -1e30f) return 0;
    const float min_p_cut = (min_p > 0.0f) ? (mx + temp * logf(min_p)) : -1e30f;

    float ev[QWEN4_TOPK_K];
    double top_sum = 0.0;
    int keep = cand_n;

    if (top_k == 0) {
        const double denom = (double)full_exp_sum;
        if (top_p < 1.0f && denom <= 0.0) return 0;
        int hit_p = (top_p >= 1.0f) ? 1 : 0;
        int valid_n = 0;
        for (int i = 0; i < cand_n; i++) {
            if (tk_val[i] <= -1e30f) break;
            if (i > 0 && min_p > 0.0f && tk_val[i] < min_p_cut) {
                hit_p = 1;
                break;
            }
            ev[i] = expf((tk_val[i] - mx) * inv_t);
            top_sum += (double)ev[i];
            valid_n = i + 1;
            if (top_p < 1.0f && (top_sum / denom) >= (double)top_p) {
                keep = i + 1;
                hit_p = 1;
                break;
            }
        }
        if (valid_n == 0) return 0;
        if (keep > valid_n) keep = valid_n;
        if (top_p >= 1.0f && min_p > 0.0f && valid_n == cand_n && tk_val[cand_n - 1] >= min_p_cut) return 0;
        if (!hit_p) return 0;
    } else {
        int valid_n = 0;
        for (int i = 0; i < cand_n; i++) {
            if (tk_val[i] <= -1e30f) break;
            if (i > 0 && min_p > 0.0f && tk_val[i] < min_p_cut) break;
            ev[i] = expf((tk_val[i] - mx) * inv_t);
            top_sum += (double)ev[i];
            valid_n = i + 1;
        }
        if (valid_n == 0 || top_sum <= 0.0) return 0;
        keep = valid_n;
        if (top_p < 1.0f) {
            double cum = 0.0;
            for (int i = 0; i < valid_n; i++) {
                cum += (double)ev[i] / top_sum;
                if (cum >= (double)top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
    }

    double kept_sum = 0.0;
    for (int i = 0; i < keep; i++) kept_sum += (double)ev[i];
    if (kept_sum <= 0.0) return 0;
    const float inv_k = (float)(1.0 / kept_sum);

    if (opt_prob_row && opt_nz_idx && opt_nz_cnt) {
        clear_sparse_prob_row(opt_prob_row, V, opt_nz_idx, opt_nz_cnt);
        for (int i = 0; i < keep; i++) {
            int32_t tid = (int32_t)tk_idx[i];
            if (tid >= 0 && tid < V) {
                opt_prob_row[tid] = ev[i] * inv_k;
                opt_nz_idx[(*opt_nz_cnt)++] = tid;
            }
        }
    }

    if (rp && out_chosen) {
        double u = rand_u01(rp);
        double acc = 0.0;
        int picked = keep - 1;
        for (int i = 0; i < keep - 1; i++) {
            acc += (double)(ev[i] * inv_k);
            if (u < acc) { picked = i; break; }
        }
        *out_chosen = (int32_t)tk_idx[picked];
        if (out_chosen_prob) *out_chosen_prob = ev[picked] * inv_k;
    }
    return 1;
}

int32_t qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng_state) {
    if (!s || !s->logits_buf) return -1;
    Qwen4Session *ms_top = (Qwen4Session *)s;
    ms_top->eos_fallback_latched = 0;
    const uint32_t eos_id = q4_session_eos_id(s);
    const int V = (int)s->gguf.hp.n_vocab;
    const float pres_p = p ? p->presence_penalty : 0.0f;
    const float freq_p = p ? p->frequency_penalty : 0.0f;
    const int has_pen = (pres_p != 0.0f || freq_p != 0.0f) && (p && p->n_recent_tokens > 0);
    const int greedy = is_greedy_params(p);
    const int has_dh_adj = (p && ((p->close_bias_val != 0.0f && p->close_bias_tok >= 0 && p->close_bias_tok < V) ||
                                  (p->n_neg_bias > 0 && p->neg_bias_toks && p->neg_bias_vals) ||
                                  (p->mask_indent && p->space_only_mask)));
    uint64_t local_rng = 0x123456789abcdef0ULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;

    /* Fast `< 0.5 us` path from GPU-extracted `topk64` (zero `248,320`-float CPU scan!) */
    if (s->topk_valid_at == s->pos && s->topk_val && s->topk_idx) {
        const float *tk_v = (const float *)pm_contents(s->topk_val);
        const uint32_t *tk_i = (const uint32_t *)pm_contents(s->topk_idx);
        const float v_floor = tk_v[QWEN4_TOPK_K - 1];

        if (!has_pen && !has_dh_adj) {
            if (!q4_logit_is_unmasked_f32(tk_v[0]) || tk_i[0] >= (uint32_t)V) {
                ms_top->eos_fallback_latched = 1;
                return (int32_t)eos_id;
            }
            if (greedy) return (int32_t)tk_i[0];
            const float temp = (p && p->temperature > 1e-6f) ? p->temperature : 1.0f;
            const float inv_t = 1.0f / temp;
            const int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
            const float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
            const float min_p = (p && p->min_p > 0.0f && p->min_p < 1.0f) ? p->min_p : 0.0f;
            if ((top_k > 0 && top_k <= QWEN4_TOPK_K) || fabsf(s->topk_inv_temp - inv_t) < 1e-5f || min_p > 0.0f) {
                float rsum = ((const float *)pm_contents(s->topk_rsum))[0];
                int32_t chosen = -1;
                if (try_gpu_topk64_probs(tk_v, tk_i, rsum, V, p, NULL, NULL, NULL, rp, &chosen, NULL)) {
                    return chosen;
                }
            } else if (top_p < 1.0f) {
                /* Refresh GPU top-64 rsum at exact `inv_t` without any CPU float scan! */
                Qwen4Session *ms = (Qwen4Session *)s;
                PmBuffer src_lg = (s->batch_logits_ptr && s->batch_logits_at == s->pos && s->logits_valid_at == s->pos)
                                ? s->verify_logits : s->logits_buf;
                int64_t src_off = (src_lg == s->verify_logits)
                                ? (int64_t)(s->batch_logits_ptr - (const float *)pm_contents(s->verify_logits)) * 4
                                : 0;
                PmBatch b = NULL;
                double gs = 0.0;
                if (pm_begin_concurrent_slot(&b, ms->m4_slot++ & 1) == PM_OK) {
                    PmStatus st = encode_topk64_rows(ms, b, src_lg, src_off, 1, V, 0, inv_t, QWEN4_TOPK_K);
                    if (st == PM_OK && pm_wait(b, &gs) == PM_OK) {
                        ms->topk_inv_temp = inv_t;
                        float rsum = ((const float *)pm_contents(s->topk_rsum))[0];
                        int32_t chosen = -1;
                        if (try_gpu_topk64_probs(tk_v, tk_i, rsum, V, p, NULL, NULL, NULL, rp, &chosen, NULL)) {
                            return chosen;
                        }
                    } else if (st != PM_OK) {
                        pm_abort(b);
                    }
                }
            }
            if (top_k == 0) {
                /* Unrestricted categorical / min-p / flat-tail sample on GPU via 2-stage Philox Gumbel-max (`4 B` D2H)! */
                Qwen4Session *ms = (Qwen4Session *)s;
                const float min_p_cut = (min_p > 0.0f) ? (tk_v[0] + temp * logf(min_p)) : Q4_MASK_FLOOR;
                uint64_t seed64 = (uint64_t)(rand_u01(rp) * 18446744073709551615.0) ^ (*rp);
                PmBuffer src_lg = (s->batch_logits_ptr && s->batch_logits_at == s->pos && s->logits_valid_at == s->pos)
                                ? s->verify_logits : s->logits_buf;
                int64_t src_off = (src_lg == s->verify_logits)
                                ? (int64_t)(s->batch_logits_ptr - (const float *)pm_contents(s->verify_logits)) * 4
                                : 0;
                PmBatch b = NULL;
                double gs = 0.0;
                if (pm_begin_concurrent_slot(&b, ms->m4_slot++ & 1) == PM_OK) {
                    PmStatus st = encode_gumbel_sample_one(ms, b, src_lg, src_off, inv_t, min_p_cut,
                                                           seed64, (int)(ms->sample_step_seq++));
                    if (st == PM_OK && pm_wait(b, &gs) == PM_OK) {
                        if (s->argmax_eos_fb && ((const uint32_t *)pm_contents(s->argmax_eos_fb))[0] != 0) {
                            ms->eos_fallback_latched = 1;
                        }
                        return (int32_t)((const uint32_t *)pm_contents(s->argmax_out))[0];
                    } else if (st != PM_OK) {
                        pm_abort(b);
                    }
                }
            }
        } else if (!has_pen && has_dh_adj) {
            float adj_v[QWEN4_TOPK_K];
            uint32_t adj_i[QWEN4_TOPK_K];
            int close_in_top = 0;
            for (int k = 0; k < QWEN4_TOPK_K; k++) {
                uint32_t tid = tk_i[k];
                float lv = tk_v[k];
                if (p->mask_indent && p->space_only_mask && tid < (uint32_t)V && p->space_only_mask[tid]) {
                    lv = -3.0e38f;
                } else {
                    if (p->close_bias_val != 0.0f && (int32_t)tid == p->close_bias_tok) {
                        lv += p->close_bias_val;
                        close_in_top = 1;
                    }
                    if (p->n_neg_bias > 0 && p->neg_bias_toks && p->neg_bias_vals) {
                        for (int nb = 0; nb < p->n_neg_bias; nb++) {
                            if (p->neg_bias_toks[nb] == (int32_t)tid) { lv += p->neg_bias_vals[nb]; break; }
                        }
                    }
                }
                int ins = k;
                while (ins > 0 && (lv > adj_v[ins - 1] || (lv == adj_v[ins - 1] && tid < adj_i[ins - 1]))) {
                    adj_v[ins] = adj_v[ins - 1];
                    adj_i[ins] = adj_i[ins - 1];
                    ins--;
                }
                adj_v[ins] = lv;
                adj_i[ins] = tid;
            }
            if (!close_in_top && p->close_bias_val > 0.0f && p->close_bias_tok >= 0 && p->close_bias_tok < V) {
                const float *lg_c = qwen4_logits_raw_no_cnt(s);
                float clv = lg_c[p->close_bias_tok] + p->close_bias_val;
                if (clv > adj_v[QWEN4_TOPK_K - 1]) {
                    int ins = QWEN4_TOPK_K - 1;
                    while (ins > 0 && clv > adj_v[ins - 1]) {
                        adj_v[ins] = adj_v[ins - 1];
                        adj_i[ins] = adj_i[ins - 1];
                        ins--;
                    }
                    adj_v[ins] = clv;
                    adj_i[ins] = (uint32_t)p->close_bias_tok;
                }
            }
            if (greedy) {
                if (q4_logit_is_unmasked_f32(adj_v[0]) && adj_i[0] < (uint32_t)V && adj_v[0] > v_floor) {
                    return (int32_t)adj_i[0];
                }
            } else {
                const int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
                const float min_p = (p && p->min_p > 0.0f && p->min_p < 1.0f) ? p->min_p : 0.0f;
                if (q4_logit_is_unmasked_f32(adj_v[0]) &&
                    ((top_k > 0 && top_k <= QWEN4_TOPK_K && adj_v[top_k - 1] > v_floor) ||
                     (min_p > 0.0f && adj_v[0] > v_floor))) {
                    int32_t chosen = -1;
                    if (try_gpu_topk64_probs(adj_v, adj_i, 0.0f, V, p, NULL, NULL, NULL, rp, &chosen, NULL)) {
                        return chosen;
                    }
                }
            }
        } else if (!has_dh_adj && pres_p >= 0.0f && freq_p >= 0.0f && p->n_recent_tokens <= 4096) {
            /* Positive penalties can never raise any outside-top64 token above `v_floor = tk_v[63]`! */
            int32_t *cnts = s->sample_idx;
            int32_t *uniq = s->pen_uniq_scr;
            int n_u = 0;
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) {
                    if (cnts[tid] == 0) uniq[n_u++] = tid;
                    cnts[tid]++;
                }
            }
            float adj_v[QWEN4_TOPK_K];
            uint32_t adj_i[QWEN4_TOPK_K];
            for (int k = 0; k < QWEN4_TOPK_K; k++) {
                uint32_t tid = tk_i[k];
                float lv = tk_v[k];
                if (tid < (uint32_t)V && cnts[tid] > 0) lv -= pres_p + freq_p * (float)cnts[tid];
                int ins = k;
                while (ins > 0 && (lv > adj_v[ins - 1] || (lv == adj_v[ins - 1] && tid < adj_i[ins - 1]))) {
                    adj_v[ins] = adj_v[ins - 1];
                    adj_i[ins] = adj_i[ins - 1];
                    ins--;
                }
                adj_v[ins] = lv;
                adj_i[ins] = tid;
            }
            for (int u = 0; u < n_u; u++) cnts[uniq[u]] = 0;

            if (greedy) {
                if (q4_logit_is_unmasked_f32(adj_v[0]) && adj_i[0] < (uint32_t)V && adj_v[0] > v_floor) {
                    return (int32_t)adj_i[0];
                }
            } else {
                const int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
                if (q4_logit_is_unmasked_f32(adj_v[0]) && top_k > 0 && top_k <= QWEN4_TOPK_K && adj_v[top_k - 1] > v_floor) {
                    int32_t chosen = -1;
                    if (try_gpu_topk64_probs(adj_v, adj_i, 0.0f, V, p, NULL, NULL, NULL, rp, &chosen, NULL)) {
                        return chosen;
                    }
                }
            }
        }
    }

    if (!has_dh_adj && (has_pen || s->topk_valid_at != s->pos)) {
        Qwen4Session *ms = (Qwen4Session *)s;
        int n_pen = has_pen ? pack_sparse_penalties_verify(ms, p, NULL, 1) : 0;
        if (n_pen >= 0) {
            PmBuffer src_lg = (s->batch_logits_ptr && s->batch_logits_at == s->pos && s->logits_valid_at == s->pos)
                            ? s->verify_logits : s->logits_buf;
            int64_t src_off = (src_lg == s->verify_logits)
                            ? (int64_t)(s->batch_logits_ptr - (const float *)pm_contents(s->verify_logits)) * 4
                            : 0;
            const float temp = (p && p->temperature > 1e-6f) ? p->temperature : 1.0f;
            const float inv_t = 1.0f / temp;
            const int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
            const float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
            const float min_p = (p && p->min_p > 0.0f && p->min_p < 1.0f) ? p->min_p : 0.0f;
            PmBatch b = NULL;
            double gs = 0.0;
            int gpu_sampled = -1;
            if (pm_begin_concurrent_slot(&b, ms->m4_slot++ & 1) == PM_OK) {
                PmStatus st = (n_pen > 0) ? encode_apply_penalties(ms, b, src_lg, src_off, V, n_pen) : PM_OK;
                if (st == PM_OK && n_pen > 0) pm_barrier(b);
                if (st == PM_OK) {
                    if (greedy) {
                        st = encode_argmax_rows(ms, b, src_lg, src_off, 1);
                    } else if ((top_k > 0 && top_k <= QWEN4_TOPK_K) || top_p < 1.0f || min_p > 0.0f) {
                        st = encode_topk64_rows(ms, b, src_lg, src_off, 1, V, 0, inv_t,
                                                (top_k > 0 && top_k <= QWEN4_TOPK_K) ? top_k : QWEN4_TOPK_K);
                    } else if (top_k == 0) {
                        uint64_t seed64 = (uint64_t)(rand_u01(rp) * 18446744073709551615.0) ^ (*rp);
                        st = encode_gumbel_sample_one(ms, b, src_lg, src_off, inv_t, Q4_MASK_FLOOR,
                                                       seed64, (int)(ms->sample_step_seq++));
                    } else {
                        st = PM_ERR;
                    }
                }
                if (st == PM_OK && pm_wait(b, &gs) == PM_OK) {
                    if (n_pen > 0) {
                        float *lg_mut = (float *)((uint8_t *)pm_contents(src_lg) + src_off);
                        const uint32_t *pk_src = (const uint32_t *)pm_contents(s->pen_packed_buf);
                        const float *dl_src = (const float *)pm_contents(s->pen_delta_buf);
                        for (int i = 0; i < n_pen; i++) {
                            uint32_t col = pk_src[i] & 0xfffffu;
                            if (col < (uint32_t)V) lg_mut[col] += dl_src[i];
                        }
                    }
                    if (greedy || (top_k == 0 && top_p >= 1.0f && min_p <= 0.0f)) {
                        if (s->argmax_eos_fb && ((const uint32_t *)pm_contents(s->argmax_eos_fb))[0] != 0) {
                            ms->eos_fallback_latched = 1;
                        }
                        gpu_sampled = (int32_t)((const uint32_t *)pm_contents(s->argmax_out))[0];
                    } else {
                        const float *tk_vp = (const float *)pm_contents(s->topk_val);
                        const uint32_t *tk_ip = (const uint32_t *)pm_contents(s->topk_idx);
                        if (!q4_logit_is_unmasked_f32(tk_vp[0]) || tk_ip[0] >= (uint32_t)V) {
                            ms->eos_fallback_latched = 1;
                            gpu_sampled = (int32_t)eos_id;
                        } else {
                            Qwen4SampleParams sp_nopen = *p;
                            sp_nopen.presence_penalty = 0.0f;
                            sp_nopen.frequency_penalty = 0.0f;
                            sp_nopen.n_recent_tokens = 0;
                            float rsum = ((const float *)pm_contents(s->topk_rsum))[0];
                            int32_t chosen = -1;
                            if (try_gpu_topk64_probs(tk_vp, tk_ip, rsum, V, &sp_nopen, NULL, NULL, NULL, rp, &chosen, NULL)) {
                                gpu_sampled = chosen;
                            }
                        }
                    }
                } else if (st != PM_OK) {
                    pm_abort(b);
                }
            }
            if (gpu_sampled >= 0) return gpu_sampled;
        }
    }

    ((Qwen4Session *)s)->full_vocab_d2h_count++;
    const float *lg = qwen4_logits_raw_no_cnt(s);
    if (greedy) {
        int eos_fb = 0;
        int32_t tok = greedy_argmax_penalized_ex(lg, V, p, NULL, 0, s->sample_idx, eos_id, &eos_fb);
        if (eos_fb) ms_top->eos_fallback_latched = 1;
        return tok;
    }
    build_filtered_probs(lg, V, p, NULL, 0, s->sample_probs, s->sample_idx);
    double prob_sum = 0.0;
    for (int v = 0; v < V; v++) prob_sum += (double)s->sample_probs[v];
    if (!(prob_sum > 0.0) || !isfinite(prob_sum)) {
        ms_top->eos_fallback_latched = 1;
        return (int32_t)eos_id;
    }
    double u = rand_u01(rp) * prob_sum;
    double acc = 0.0;
    int32_t last_nz = -1;
    for (int v = 0; v < V; v++) {
        float pv = s->sample_probs[v];
        if (pv > 0.0f) {
            last_nz = v;
            acc += (double)pv;
            if (u < acc) return v;
        }
    }
    if (last_nz >= 0) return last_nz;
    ms_top->eos_fallback_latched = 1;
    return (int32_t)eos_id;
}

/* ---- Zero-Weight CPU Context SuffixDrafter + Adaptive Confidence MTP (`qwen4_step_mtp`) ---- */

/* Searches recent live context (`<= 8192` tokens, `< 2 us` in L1/L2) for a >= 4-gram suffix match
   ending at `[live_tokens[P-3], live_tokens[P-2], live_tokens[P-1], current_token]`, returning
   1..max_k continuation tokens with 0 GPU MTP overhead! */
static int suffix_draft_propose(const Qwen4Session *s, int32_t current_token, int max_k, int32_t *out_draft) {
    if (!s->suffix_enabled || s->suffix_cooldown > 0 || max_k <= 0) return 0;
    const int P = s->pos;
    if (!s->live_tokens || s->live_len < P || P < 4) return 0;

    const int32_t *lt = s->live_tokens;
    const int32_t t0 = current_token;
    const int32_t t1 = lt[P - 1];
    const int32_t t2 = lt[P - 2];
    const int32_t t3 = lt[P - 3];
    if (qwen4_tokenizer_is_stop(&s->tok, t0)) return 0;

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
        if (qwen4_tokenizer_is_stop(&s->tok, cand)) break;
    }
    return k;
}

static int should_use_dvocab_head(const Qwen4Session *s, int32_t current_token) {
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

static float bits_to_f32_host(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static int mtp_u_x100_host(int n_verify) {
    static const int tab[9] = { 0, 800, 1503, 2170, 2818, 3460, 4072, 4670, 5248 };
    return (n_verify >= 1 && n_verify <= 8) ? tab[n_verify] : 0;
}

/* Single-Command-Buffer GPU-Chained `blk.40` Drafting (`K_max <= 6`) with Optimal Marginal Stopping:
   Encodes optional deferred catch-up (`mtp_pend_a`) + up to `K_max` autoregressive `blk.40` draft steps
   into ONE Metal 4 command buffer, gating steps `j >= 1` on GPU via `K_MTP_CHAIN_STEP` + indirect dispatch! */
static int run_mtp_chained_gpu(Qwen4Session *s, int32_t current_token, int K_max, int use_dv,
                               float inv_t, int k_req, float min_p_floor,
                               int32_t *out_id1, float *out_p1, int32_t *out_id2, float *out_p2,
                               int *out_k_drafted) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int mtp_il = (int)hp->n_layer;
    const Q4LayerGpu *L = &s->layers[mtp_il];
    const int dim = (int)hp->n_embd;
    const int hc = (int)hp->hc_count;
    const int hc_dim = dim * hc;
    const int P = s->pos;
    const int dv = (use_dv && s->mtp_dvocab_ready && s->w_mtp_dvocab.present &&
                    !has_active_metal_2d_lora(s, &s->w_output)) ? 1 : 0;
    const int v_len = dv ? QWEN4_DVOCAB_SIZE : (int)hp->n_vocab;
    const Q4GpuWeight *w_head = dv ? &s->w_mtp_dvocab : &s->w_output;

    int pa = s->mtp_pend_a;
    if (pa > 256) {
        if (flush_mtp_pending(s) != 0) return -1;
        pa = 0;
    }

    uint32_t *t_dst = (uint32_t *)pm_contents(s->toks_buf);
    uint32_t *m_dst = (uint32_t *)pm_contents(s->mrope_buf);
    memset(t_dst, 0, 32u * sizeof(uint32_t));
    t_dst[0] = (uint32_t)current_token;
    for (int j = 0; j < K_max; j++) {
        uint32_t mr = (uint32_t)((j == 0) ? s->mtp_mrope_pos : (s->mrope_pos + j - 1));
        m_dst[j * 4 + 0] = mr;
        m_dst[j * 4 + 1] = mr;
        m_dst[j * 4 + 2] = mr;
        m_dst[j * 4 + 3] = 0;
    }
    if (pa > 0) {
        for (int m = 0; m < pa; m++) {
            t_dst[64 + m] = (uint32_t)s->mtp_pend_toks[m];
            uint32_t mr = (uint32_t)(s->mtp_pend_mrope + m);
            m_dst[64 + m * 3 + 0] = mr;
            m_dst[64 + m * 3 + 1] = mr;
            m_dst[64 + m * 3 + 2] = mr;
        }
        s->mtp_pend_a = 0;
    }

    uint32_t *dst_st = (uint32_t *)pm_contents(s->draft_state_buf);
    memset(dst_st, 0, 8u * sizeof(uint32_t));
    dst_st[0] = 1u;
    memset(pm_contents(s->draft_out_buf), 0, 32u * sizeof(uint32_t));
    memset(pm_contents(s->draft_ind_buf), 0, 32u * 4u * sizeof(uint32_t));
    s->ind_gate_active = 0;
    s->ind_gate_cnt = 0;
    memset(s->ind_gate_tmpl, 0, sizeof(s->ind_gate_tmpl));
    s->cur_x_bf16_ntok = 0;

    PmBatch b = NULL;
    if (pm_begin_concurrent_slot(&b, s->m4_slot++ & 1) != PM_OK) {
        sess_err(s, "pm_begin MTP chained failed: %s", pm_log());
        return -1;
    }
    PmStatus st = PM_OK;

    /* 0. Optional deferred catch-up (`pa` tokens) inside the SAME command buffer! */
    if (pa > 0) {
        PmArg a_emb_p[12] = {
            arg_i(pa), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
            arg_v32(s->toks_buf, 64 * 4, pa),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, (pa + 1) / 2 + 1),
            arg_v32(s->ov_embd_buf, 0, (int64_t)pa * dim),
            arg_v32(s->tok_embd_buf, 0, (int64_t)pa * dim),
            arg_v32(s->res_hc_buf, 0, (int64_t)pa * hc_dim)
        };
        st = pm_launch(b, s->kernels[K_EMBED_HC], pa, 256, 256, a_emb_p, 12);
        if (st == PM_OK) pm_barrier(b);
        if (st == PM_OK) {
            PmArg a_mp_p[9] = {
                arg_i(pa), arg_i(dim), arg_i(hc), arg_f(hp->rms_eps),
                arg_v32(s->tok_embd_buf, 0, (int64_t)pa * dim),
                arg_v32(s->mtp_pend_h_buf, 0, (int64_t)pa * hc_dim),
                arg_v32(s->f32_weights_buf, L->nextn_enorm.f32_off, dim),
                arg_v32(s->f32_weights_buf, L->nextn_hnorm.f32_off, hc_dim),
                arg_v32(s->moe_slot_out, 0, (int64_t)pa * hc * (2 * dim))
            };
            st = pm_launch(b, s->kernels[K_MTP_PREP], (int64_t)pa * hc, 256, 256, a_mp_p, 9);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_linear(s, b, &L->nextn_eh_proj, s->moe_slot_out, 0, s->res_hc_buf, 0, pa * hc, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_hc_mix(s, b, pa, s->res_hc_buf, 0,
                               &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                               1, 0, 0, s->cur_x_buf, 0);
        }
        if (st == PM_OK) st = encode_qsa_layer_kv_only(s, b, L, s->mtp_pend_pos, pa, s->mrope_buf, 64 * 4);
    }

    /* 1. Chained steps j = 0 .. K_max - 1 (j == 0 unconditional; j >= 1 GPU-gated via indirect_out!) */
    const int mtp_fold_ok = (dim == 2048 && hc == 4);
    const Q4F32Vec *mtp_next_norm = mtp_fold_ok ? &L->nextn_hc_head_norm : NULL;
    const int mtp_copy_mode = mtp_fold_ok ? 2 : 0;

    for (int j = 0; j < K_max && st == PM_OK; j++) {
        s->ind_gate_active = (j >= 1) ? 1 : 0;
        s->cur_x_bf16_ntok = 0;
        s->cur_x_q8_ntok = 0;
        s->attn_q8_ntok = 0;
        s->shexp_q8_ntok = 0;
        s->hc_u_q8_ntok = 0;
        PmBuffer h_in  = (j == 0) ? s->mtp_h_nextn : s->trunk_h_batch;
        int64_t  h_off = (j == 0) ? 0 : ((int64_t)(8 + ((j - 1) & 1)) * hc_dim * 4);
        int64_t  h_out_off = (int64_t)(8 + (j & 1)) * hc_dim * 4;
        int      pos_j = (P - 1) + j;

        PmArg a_emb[12] = {
            arg_i(1), arg_i(dim), arg_i(hc), arg_i(s->w_tok_embd.type), arg_i(0),
            arg_v32(s->toks_buf, (int64_t)j * 16, 1),
            arg_v16(s->w_tok_embd.buf, s->w_tok_embd.byte_off, s->w_tok_embd.nbytes / 2),
            arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
            arg_v16(s->ov_mask_buf, 0, 2),
            arg_v32(s->ov_embd_buf, 0, dim),
            arg_v32(s->tok_embd_buf, 0, dim),
            arg_v32(s->res_hc_buf, 0, hc_dim)
        };
        st = q4_launch(s, b, s->kernels[K_EMBED_HC], 1, 256, 256, a_emb, 12);
        if (st == PM_OK) pm_barrier(b);

        if (st == PM_OK) {
            PmArg a_mp[9] = {
                arg_i(1), arg_i(dim), arg_i(hc), arg_f(hp->rms_eps),
                arg_v32(s->tok_embd_buf, 0, dim),
                arg_v32(h_in, h_off, hc_dim),
                arg_v32(s->f32_weights_buf, L->nextn_enorm.f32_off, dim),
                arg_v32(s->f32_weights_buf, L->nextn_hnorm.f32_off, hc_dim),
                arg_v32(s->moe_slot_out, 0, hc * (2 * dim))
            };
            st = q4_launch(s, b, s->kernels[K_MTP_PREP], hc, 256, 256, a_mp, 9);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_linear(s, b, &L->nextn_eh_proj, s->moe_slot_out, 0, s->res_hc_buf, 0, hc, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_hc_mix(s, b, 1, s->res_hc_buf, 0,
                               &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                               1, 0, 0, s->cur_x_buf, 0);
        }
        if (st == PM_OK) st = encode_qsa_layer(s, b, L, pos_j, 1, s->mrope_buf, (int64_t)j * 16);
        if (st == PM_OK) {
            st = encode_hc_mix(s, b, 1, s->res_hc_buf, 0,
                               &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                               1, 1, 0, s->cur_x_buf, 0);
        }
        if (st == PM_OK) {
            st = encode_moe_layer(s, b, L, mtp_il, 1, s->res_hc_buf, 0,
                                  mtp_next_norm, 1, mtp_copy_mode, s->trunk_h_batch, h_out_off);
        }
        if (st == PM_OK && !mtp_copy_mode) {
            st = encode_copy_f32(s, b, s->res_hc_buf, 0, s->trunk_h_batch, h_out_off, hc_dim);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_hc_mix(s, b, 1, s->res_hc_buf, 0,
                               &L->nextn_hc_head_norm, NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                               0, 0, mtp_next_norm ? 1 : 0, s->cur_x_buf, 0);
        }
        if (st == PM_OK) {
            st = encode_linear(s, b, w_head, s->cur_x_buf, 0, s->logits_buf, 0, 1, 0);
            if (st == PM_OK) pm_barrier(b);
        }
        if (st == PM_OK) {
            st = encode_topk64_rows(s, b, s->logits_buf, 0, 1, v_len, dv, inv_t, k_req);
        }
        if (st == PM_OK) {
            PmArg a_cs[17] = {
                arg_i(j), arg_i(K_max), arg_i(QWEN4_TOK_IM_END), arg_i(QWEN4_TOK_ENDOFTEXT), arg_i(32),
                arg_f(2534.2f), arg_f(60.0f), arg_f(609.5f), arg_f(min_p_floor),
                arg_v32(s->topk_val, 0, QWEN4_TOPK_K),
                arg_v32(s->topk_idx, 0, QWEN4_TOPK_K),
                arg_v32(s->topk_rsum, 0, 1),
                arg_v32(s->draft_ind_tmpl_buf, 0, 32),
                arg_v32(s->toks_buf, 0, 32),
                arg_v32(s->draft_state_buf, 0, 8),
                arg_v32(s->draft_out_buf, 0, 32),
                arg_v32(s->draft_ind_buf, 0, 32 * 4)
            };
            st = q4_launch(s, b, s->kernels[K_MTP_CHAIN_STEP], 1, 32, 32, a_cs, 17);
            if (st == PM_OK) pm_barrier(b);
        }
    }

    s->ind_gate_active = 0;
    s->cur_x_bf16_ntok = 0;
    memcpy(pm_contents(s->draft_ind_tmpl_buf), s->ind_gate_tmpl, 32u * sizeof(uint32_t));

    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        sess_err(s, "MTP chained GPU draft failed: %s", pm_log());
        return -1;
    }

    const uint32_t *st_out = (const uint32_t *)pm_contents(s->draft_state_buf);
    const uint32_t *d_out  = (const uint32_t *)pm_contents(s->draft_out_buf);
    int k_done = (int)st_out[1];
    if (k_done < 1) k_done = 1;
    if (k_done > K_max) k_done = K_max;
    for (int j = 0; j < k_done; j++) {
        out_id1[j] = (int32_t)d_out[j * 4 + 0];
        out_p1[j]  = bits_to_f32_host(d_out[j * 4 + 1]);
        out_id2[j] = (int32_t)d_out[j * 4 + 2];
        out_p2[j]  = bits_to_f32_host(d_out[j * 4 + 3]);
    }
    *out_k_drafted = k_done;
    return 0;
}

typedef int (*Qwen4ExecCloseCheckFn)(void *ctx, int slot_idx,
                                     const int32_t *accepted_toks, int accepted_count,
                                     int32_t bonus_tok);

static int qwen4_step_mtp_dflash(Qwen4Session *s,
                                 int32_t current_token,
                                 int K_max,
                                 const int32_t *ext_draft,
                                 int ext_draft_len,
                                 int ext_is_scaffold,
                                 int allow_gpu_dflash,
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
    if (K_max > 7) K_max = 7;
    if (ext_draft && ext_draft_len > 0) {
        int ec = ext_draft_len > 7 ? 7 : ext_draft_len;
        if (ec > K_max) K_max = ec;
    }
    if (K_max <= 0 || s->pos < 1 || s->pos + K_max + 2 > s->max_ctx ||
        qwen4_tokenizer_is_stop(&s->tok, current_token)) {
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        *out_bonus_token = qwen4_sample(s, sample_params, rng_state);
        return 0;
    }
    if (ensure_kv_capacity(s, s->pos + K_max + 4) != 0) return -1;
    if (s->vision_ready) qwen4_vision_evict_scratch(&s->vision, 120000.0);

    const double t_round0 = q4_now_ms();
    const int V = (int)s->gguf.hp.n_vocab;
    const int P = s->pos;
    const int greedy = is_greedy_params(sample_params);
    const int has_pen = sample_params && (sample_params->presence_penalty != 0.0f || sample_params->frequency_penalty != 0.0f);
    const float temp = (sample_params && sample_params->temperature > 1e-6f) ? sample_params->temperature : 1.0f;
    const float inv_t = 1.0f / temp;
    const int req_topk = (sample_params && sample_params->top_k > 0 && sample_params->top_k <= QWEN4_TOPK_K)
                         ? sample_params->top_k : QWEN4_TOPK_K;
    const int can_gpu_topk = (!greedy && sample_params &&
                              ((sample_params->top_k > 0 && sample_params->top_k <= QWEN4_TOPK_K) ||
                               (sample_params->top_k == 0 && sample_params->top_p > 0.0f && sample_params->top_p < 1.0f) ||
                               (sample_params->top_k == 0 && sample_params->min_p > 0.0f && sample_params->min_p < 1.0f)));
    if (!greedy && !s->mtp_p_target) {
        s->mtp_p_target = (float *)calloc((size_t)QWEN4_MTP_RING_SLOTS * (size_t)V, sizeof(float));
        if (!s->mtp_p_target) return -1;
    }

    uint64_t local_rng = 0xfeedfacecafebeefULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;
    int32_t draft_toks[7] = {0};
    int32_t verify_batch[8] = {0};
    verify_batch[0] = current_token;

    /* 1. External Scaffold/AST -> #authority 3-Tier N-gram (`q4_ngram_propose`) -> PromptLookup -> WorkspaceDrafter -> DFlash2 B=8 */
    int K = 0, used_lookup = 0, lookup_win = 0, has_sel_dist = 0, force_prefix = 0, soft_clamp_df = 0, ext_hit_stop = 0;
    int32_t l_out[8] = {0};
    coax_t_Q4PromptLookupProposal lprop;
    memset(&lprop, 0, sizeof(lprop));
    coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };

    if (ext_draft && ext_draft_len > 0) {
        for (int j = 0; j < ext_draft_len && j < K_max; j++) {
            int32_t ct = ext_draft[j];
            if (ct < 0 || ct >= V) break;
            draft_toks[K++] = ct;
            if (qwen4_tokenizer_is_stop(&s->tok, ct)) { ext_hit_stop = 1; break; }
        }
        if (K > 0) {
            used_lookup = (ext_is_scaffold == 1 || ext_is_scaffold == 2) ? 3 : 4;
            if (ext_is_scaffold == 2) force_prefix = K;
            else if (ext_is_scaffold == 3) soft_clamp_df = 1;
        }
    }
    if (K <= 0 && s->suffix_enabled && s->suffix_cooldown == 0) {
        int ng_n = 0;
        int req_uniq = allow_gpu_dflash ? 1 : 0;
        int ng_k = q4_ng_propose_session(s, P, current_token, K_max, req_uniq, draft_toks, &ng_n);
        if (ng_k > 0 && (!allow_gpu_dflash || ng_n >= 4)) {
            K = ng_k;
            used_lookup = 4;
            lookup_win = ng_n;
        }
    }
    if (K <= 0 && s->lookup_ready && s->suffix_enabled && s->live_tokens && s->live_len >= P && s->live_cap > P) {
        s->live_tokens[P] = current_token;
        coax_v_t_Q4PromptLookupState vls = { &s->lookup_state, 1 };
        coax_v_s32 vctx = { s->live_tokens, P + 1 };
        coax_v_u64 vlk  = { s->lookup_keys, 3 * QWEN4_LOOKUP_CAP };
        coax_v_u32 vle  = { s->lookup_ends, 3 * QWEN4_LOOKUP_CAP };
        coax_v_s32 vlo  = { l_out, 8 };
        lprop = q4_prompt_lookup_propose(vls, vctx, K_max, QWEN4_LOOKUP_CAP, vlk, vle, vlo);
        coax_t_Q4SpecDecision bdec = q4_spec_ctrl_try_lookup_bypass(vsc, lprop, K_max);
        if (bdec.status == 0 && bdec.bypass_gpu_draft && bdec.k > 0) {
            K = (int)bdec.k;
            if (K > K_max) K = K_max;
            for (int j = 0; j < K; j++) draft_toks[j] = l_out[j];
            used_lookup = 1;
            lookup_win = (int)lprop.window;
        }
    }
    if (K <= 0 && s->suffix_enabled && s->suffix_cooldown == 0 && s->ws_drafter &&
        s->live_tokens && s->live_len >= P && P >= 3) {
        K = qwen4_ws_drafter_propose(s->ws_drafter, s->live_tokens, P, current_token, K_max, draft_toks);
        if (K > 0) { used_lookup = 2; lookup_win = 4; }
    }

    double draft_sec = 0.0;
    if (K <= 0 || (allow_gpu_dflash && (force_prefix > 0 || (soft_clamp_df && greedy)) && K < K_max && !ext_hit_stop)) {
        if (soft_clamp_df && greedy && K > 0) used_lookup = 0; /* Hybrid N-gram prefix clamped into DFlash2 B=8 */
        if (K <= 0 && !allow_gpu_dflash) {
            if (qwen4_step(s, current_token, 1) != 0) return -1;
            *out_bonus_token = qwen4_sample(s, sample_params, rng_state);
            return 0;
        }
        if (K <= 0 && s->suffix_cooldown > 0) s->suffix_cooldown--;
        const int n_clamp = K;
        float u_draws[7];
        for (int j = 0; j < 7; j++) {
            float u = (float)rand_u01(rp);
            if (u >= 1.0f) u = 0.99999994f;
            u_draws[j] = u;
        }
        if (run_dflash_draft_block(s, current_token, (n_clamp > 0) ? draft_toks : NULL, n_clamp,
                                   (greedy && !has_pen) ? 0.0f : temp, u_draws, &draft_sec) != 0) {
            return -1;
        }
        (void)q4_spec_ctrl_record_draft(vsc, draft_sec);
        const int32_t *gpu_d = (const int32_t *)pm_contents(s->dflash_drafts_buf);
        K = K_max;
        if (n_clamp == 0 && greedy && !has_pen && K_max > 1) {
            const char *gm_env = getenv("QWEN4_DFLASH_GAMMA");
            double gamma = (gm_env && gm_env[0]) ? atof(gm_env) : 0.0;
            if (gamma > 0.0) {
                coax_v_f32 vconf = { (float *)pm_contents(s->dflash_dist_probs_buf), 7 };
                K = (int)q4_dflash_marginal_k(K_max, vconf, gamma);
            }
        }
        for (int j = n_clamp; j < K; j++) draft_toks[j] = gpu_d[j];
        has_sel_dist = 1;
    }

    for (int j = 0; j < K; j++) {
        verify_batch[j + 1] = draft_toks[j];
        if (qwen4_tokenizer_is_stop(&s->tok, draft_toks[j])) {
            K = j + 1;
            break;
        }
    }

    /* 2. Single (K + 1)-token batched trunk verification + 5-tap feature capture */
    const int n_nodes = K + 1;
    int n_pen_verify = has_pen ? pack_sparse_penalties_verify(s, sample_params, verify_batch, n_nodes) : 0;
    int gpu_vpen_ok = (n_pen_verify >= 0);
    int v_lg_mode = 2;
    if (!greedy && can_gpu_topk && gpu_vpen_ok) {
        v_lg_mode = 4;
        s->verify_pen_cnt = n_pen_verify;
        s->verify_inv_temp = inv_t;
        s->verify_k_req = req_topk;
    } else if (gpu_vpen_ok) {
        s->verify_pen_cnt = n_pen_verify;
    }
    if (q4_dflash_admit_target_verify_vocab(V, V, false) != COAX_Q4DFlashStatus_ok) {
        sess_err(s, "SYB-03 q4_dflash_admit_target_verify_vocab refused verify vocab=%d", V);
        return -1;
    }
    if (s->dflash_pend_n == 0) s->dflash_pend_pos = P;
    const double t_ver0 = q4_now_ms();
    if (run_trunk_chunk(s, verify_batch, NULL, NULL, NULL, P, s->mrope_pos, n_nodes, v_lg_mode, 1, 0) != 0) {
        return -1;
    }
    const double ver_sec = (q4_now_ms() - t_ver0) * 1e-3;

    /* 3. Lossless #authority greedy / sparse-top16 rejection-sampling verification */
    coax_v_s32 v_draft = { draft_toks, K };
    coax_t_Q4DFlashAcceptResult vres;
    if (greedy) {
        int32_t targ32[8] = {0};
        if (gpu_vpen_ok) {
            const uint32_t *gpu_arg = (const uint32_t *)pm_contents(s->argmax_out);
            for (int j = 0; j <= K; j++) targ32[j] = (int32_t)gpu_arg[j];
        } else {
            const float *vlg = (const float *)pm_contents(s->verify_logits);
            for (int j = 0; j <= K; j++) {
                targ32[j] = greedy_argmax_penalized(vlg + (size_t)j * (size_t)V, V,
                                                    sample_params, verify_batch, j + 1, s->sample_idx);
            }
        }
        if (force_prefix > 0) {
            for (int j = 0; j < force_prefix && j < K; j++) targ32[j] = draft_toks[j];
        }
        coax_v_s32 v_targ = { targ32, K + 1 };
        vres = q4_dflash_verify_greedy(K, V, v_draft, v_targ);
    } else {
        const float *vlg = (const float *)pm_contents(s->verify_logits);
        const float *tk_all_v = (const float *)pm_contents(s->topk_val);
        const uint32_t *tk_all_i = (const uint32_t *)pm_contents(s->topk_idx);
        const float *tk_rsum = (const float *)pm_contents(s->topk_rsum);
        Qwen4SampleParams sp_nopen = sample_params ? *sample_params : (Qwen4SampleParams){0};
        sp_nopen.presence_penalty = 0.0f;
        sp_nopen.frequency_penalty = 0.0f;
        sp_nopen.n_recent_tokens = 0;
        for (int j = 0; j <= K; j++) {
            float *pt = s->mtp_p_target + (size_t)j * (size_t)V;
            int handled = 0;
            if (v_lg_mode == 4) {
                handled = try_gpu_topk64_probs(tk_all_v + (size_t)j * QWEN4_TOPK_K,
                                               tk_all_i + (size_t)j * QWEN4_TOPK_K,
                                               tk_rsum[j], V, &sp_nopen,
                                               pt, s->mtp_targ_nz_idx[j], &s->mtp_targ_nz_cnt[j],
                                               NULL, NULL, NULL);
            }
            if (!handled) {
                s->mtp_targ_nz_cnt[j] = -1;
                build_filtered_probs(vlg + (size_t)j * (size_t)V, V,
                                     gpu_vpen_ok ? &sp_nopen : sample_params,
                                     verify_batch, gpu_vpen_ok ? 0 : (j + 1), pt, s->sample_idx);
            }
        }
        double u_acc[7] = {0};
        for (int j = 0; j < K; j++) u_acc[j] = rand_u01(rp);
        double u_smp = rand_u01(rp);
        int32_t *d_ids_ptr = (int32_t *)pm_contents(s->dflash_dist_ids_buf);
        float *d_pr_ptr = (float *)pm_contents(s->dflash_dist_probs_buf);
        if (force_prefix > 0) {
            for (int j = 0; j < force_prefix && j < K; j++) {
                float *pt = s->mtp_p_target + (size_t)j * (size_t)V;
                if (s->mtp_targ_nz_cnt[j] >= 0) {
                    for (int z = 0; z < s->mtp_targ_nz_cnt[j]; z++) pt[s->mtp_targ_nz_idx[j][z]] = 0.0f;
                    s->mtp_targ_nz_cnt[j] = 1;
                    s->mtp_targ_nz_idx[j][0] = draft_toks[j];
                } else {
                    memset(pt, 0, (size_t)V * sizeof(float));
                }
                pt[draft_toks[j]] = 1.0f;
                if (has_sel_dist) {
                    d_ids_ptr[j * 16] = draft_toks[j];
                    d_pr_ptr[j * 16] = 1.0f;
                    for (int c = 1; c < 16; c++) { d_ids_ptr[j * 16 + c] = 0; d_pr_ptr[j * 16 + c] = 0.0f; }
                }
            }
        }
        coax_v_s32 vd_ids   = { d_ids_ptr, has_sel_dist ? (K * 16) : 0 };
        coax_v_f32 vd_probs = { d_pr_ptr, has_sel_dist ? (K * 16) : 0 };
        coax_v_f32 vp_targ  = { s->mtp_p_target, (int64_t)(K + 1) * V };
        coax_v_f64 vu_acc   = { u_acc, K };
        vres = q4_dflash_verify_stochastic(K, 16, V, v_draft, has_sel_dist ? 1 : 0,
                                           vd_ids, vd_probs, vp_targ, vu_acc, u_smp, 1e-12);
    }
    if (vres.status != 0) {
        sess_err(s, "q4_dflash_verify failed with status %u", (unsigned)vres.status);
        return -1;
    }
    int a = (int)vres.accepted_count;
    int32_t bonus = (int32_t)vres.bonus_token;
    if (used_lookup == 2 || used_lookup == 4) s->suffix_cooldown = (a == 0) ? 4 : 0;

    /* Lossless <exec_call> + DFlash2 speculative verification composition (#authority q4_spec_exec_truncate):
       Truncate strictly BEFORE trunk/KV/GDN/DFlash2 commit if token j (0 <= j < a) closes </exec_call>! */
    if (exec_close_cb && a > 0) {
        int close_idx = exec_close_cb(exec_close_ctx, 0, draft_toks, a, bonus);
        if (close_idx >= 0 && close_idx < a) {
            coax_t_Q4ExecTruncPlan tplan = q4_spec_exec_truncate(P, a, true, close_idx);
            if (tplan.status == COAX_Q4NgramStatus_ok && tplan.closed_exec) {
                bonus = draft_toks[close_idx];
                a     = close_idx;
            }
        }
    }

    /* 4. Exact trunk rollback + zero-sync deferred DFlash2 context KV commit */
    if (a < K && s->gguf.hp.n_ple == 1) {
        s->ple_prev[0] = s->ple_prev_ring[a][0];
        s->ple_prev[1] = s->ple_prev_ring[a][1];
    }
    s->gdn_pend_fold_a = a;
    if (gpu_vpen_ok && n_pen_verify > 0) {
        memcpy(pm_contents(s->logits_buf),
               (const float *)pm_contents(s->verify_logits) + (size_t)a * (size_t)V,
               (size_t)V * sizeof(float));
        s->batch_logits_ptr = NULL;
        s->batch_logits_at = -1;
    } else {
        s->batch_logits_ptr = (const float *)pm_contents(s->verify_logits) + (size_t)a * (size_t)V;
    }
    if (a < K) {
        const size_t conv_per = 8192u * 3u;
        float *conv_dst = (float *)pm_contents(s->gdn_conv_buf);
        const float *conv_ring = (const float *)pm_contents(s->gdn_conv_ring);
        for (int gs = 0; gs < s->n_gdn; gs++) {
            memcpy(conv_dst + (size_t)gs * conv_per,
                   conv_ring + ((size_t)gs * QWEN4_MTP_RING_SLOTS + (size_t)a) * conv_per,
                   conv_per * sizeof(float));
        }
        if (s->gguf.hp.n_ple == 1) {
            const size_t ple_per = 8192u * 9u;
            memcpy(pm_contents(s->ple_conv_buf),
                   (const float *)pm_contents(s->ple_conv_ring) + (size_t)a * ple_per,
                   ple_per * sizeof(float));
        }
    }
    if (gpu_vpen_ok && n_pen_verify > 0) {
        float *lg_out = (float *)pm_contents(s->logits_buf);
        const uint32_t *pk_src = (const uint32_t *)pm_contents(s->pen_packed_buf);
        const float *dl_src = (const float *)pm_contents(s->pen_delta_buf);
        for (int i = 0; i < n_pen_verify; i++) {
            uint32_t pk = pk_src[i];
            if ((int)(pk >> 20) == a) {
                uint32_t col = pk & 0xfffffu;
                if (col < (uint32_t)V) lg_out[col] += dl_src[i];
            }
        }
    }

    s->dflash_pend_n += (a + 1);
    int32_t live_seq[8], obs_seq[8];
    live_seq[0] = current_token;
    for (int m = 0; m < a; m++) {
        live_seq[m + 1] = draft_toks[m];
        obs_seq[m] = draft_toks[m];
    }
    obs_seq[a] = bonus;
    if (s->lookup_ready) {
        coax_v_t_Q4PromptLookupState vls = { &s->lookup_state, 1 };
        coax_v_s32 vobs = { obs_seq, a + 1 };
        (void)q4_prompt_lookup_observe(vls, vobs);
        double tot_s = (q4_now_ms() - t_round0) * 1e-3;
        double cpu_s = tot_s - draft_sec - ver_sec;
        if (cpu_s < 0.0) cpu_s = 0.0;
        (void)q4_spec_ctrl_record_step(vsc, n_nodes, ver_sec, cpu_s);
        if (used_lookup == 1) (void)q4_spec_ctrl_record_lookup(vsc, lookup_win, K, a);
        else                  (void)q4_spec_ctrl_record_mtp(vsc, K, a);
    }
    (void)record_live_tokens(s, P, live_seq, a + 1);
    s->pos = P + a + 1;
    s->mrope_pos += a + 1;
    s->logits_valid_at = s->pos;
    if (s->batch_logits_ptr) {
        s->batch_logits_at = s->pos;
        s->batch_argmax_id = bonus;
    }
    if ((v_lg_mode == 2 || v_lg_mode == 4) && s->topk_val && s->topk_idx && s->topk_rsum) {
        if (a > 0) {
            memmove(pm_contents(s->topk_val),
                    (const float *)pm_contents(s->topk_val) + (size_t)a * QWEN4_TOPK_K,
                    QWEN4_TOPK_K * sizeof(float));
            memmove(pm_contents(s->topk_idx),
                    (const uint32_t *)pm_contents(s->topk_idx) + (size_t)a * QWEN4_TOPK_K,
                    QWEN4_TOPK_K * sizeof(uint32_t));
            ((float *)pm_contents(s->topk_rsum))[0] = ((const float *)pm_contents(s->topk_rsum))[a];
        }
        s->topk_valid_at = s->pos;
    }
    if (out_accepted_tokens) {
        for (int j = 0; j < a; j++) out_accepted_tokens[j] = draft_toks[j];
    }
    if (out_drafted_k) *out_drafted_k = K;
    if (out_used_drafter) {
        if (used_lookup == 3)      *out_used_drafter = 1;
        else if (used_lookup != 0) *out_used_drafter = 2;
        else                       *out_used_drafter = 3;
    }
    *out_bonus_token = bonus;
    return a;
}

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

    if (drafter_mode == 4 || draft_k == 0) {
        s->spec_bypass_drafter = 1;
        if (flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        *out_bonus_token = qwen4_sample(s, sample_params, rng_state);
        return 0;
    }
    s->spec_bypass_drafter = 0;

    int K_max = (draft_k > 0) ? draft_k : (s->draft_k > 0 ? s->draft_k : 6);
    int has_ext = (ext_draft != NULL && ext_draft_len > 0) ? 1 : 0;
    if (s->dflash_ready && !s->is_slot_clone && s->gdn_rank1_log[0] != NULL && drafter_mode != 1) {
        int allow_df = (drafter_mode == 0 || drafter_mode == 2) ? 1 : 0;
        return qwen4_step_mtp_dflash(s, current_token, K_max,
                                     has_ext ? ext_draft : NULL, has_ext ? ext_draft_len : 0, ext_is_scaffold,
                                     allow_df, exec_close_cb, exec_close_ctx,
                                     sample_params, rng_state, out_accepted_tokens, out_bonus_token,
                                     out_drafted_k, out_used_drafter);
    }
    if (K_max > 7) K_max = 7;
    if (!has_ext && drafter_mode != 3 && K_max > 6) K_max = 6;
    if (has_ext && ext_draft_len > 7) ext_draft_len = 7;
    if (has_ext && ext_draft_len > K_max) K_max = ext_draft_len;

    const int can_mtp = (s->mtp_ready && s->mtp_pos == s->pos - 1 && drafter_mode != 3 && drafter_mode != 2) ? 1 : 0;
    const int can_ng  = (drafter_mode != 1 && drafter_mode != 2 &&
                         (has_ext || s->suffix_enabled || drafter_mode == 3) &&
                         !s->is_slot_clone && s->gdn_rank1_log[0] != NULL) ? 1 : 0;

    if ((!can_mtp && !can_ng) || K_max <= 0 || s->pos < 1 || s->pos + K_max + 2 > s->max_ctx) {
        if (flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        *out_bonus_token = qwen4_sample(s, sample_params, rng_state);
        return 0;
    }
    if (ensure_kv_capacity(s, s->pos + K_max + 4) != 0) return -1;
    if (s->vision_ready) qwen4_vision_evict_scratch(&s->vision, 120000.0);

    const int V = (int)s->gguf.hp.n_vocab;
    const int hc_dim = (int)(s->gguf.hp.n_embd * s->gguf.hp.hc_count);
    const int P = s->pos;
    const int greedy = is_greedy_params(sample_params);
    const int has_pen = sample_params && (sample_params->presence_penalty != 0.0f || sample_params->frequency_penalty != 0.0f);
    const float temp = (sample_params && sample_params->temperature > 1e-6f) ? sample_params->temperature : 1.0f;
    const float inv_t = 1.0f / temp;
    const int req_topk = (sample_params && sample_params->top_k > 0 && sample_params->top_k <= QWEN4_TOPK_K)
                         ? sample_params->top_k : QWEN4_TOPK_K;
    const int can_gpu_topk = (!greedy && sample_params &&
                              ((sample_params->top_k > 0 && sample_params->top_k <= QWEN4_TOPK_K) ||
                               (sample_params->top_k == 0 && sample_params->top_p > 0.0f && sample_params->top_p < 1.0f) ||
                               (sample_params->top_k == 0 && sample_params->min_p > 0.0f && sample_params->min_p < 1.0f)));

    if (!greedy && !s->mtp_p_draft) {
        s->mtp_p_draft  = (float *)calloc((size_t)QWEN4_MTP_RING_SLOTS * (size_t)V, sizeof(float));
        s->mtp_p_target = (float *)calloc((size_t)QWEN4_MTP_RING_SLOTS * (size_t)V, sizeof(float));
        if (!s->mtp_p_draft || !s->mtp_p_target) return -1;
        for (int r = 0; r < QWEN4_MTP_RING_SLOTS; r++) {
            s->mtp_draft_nz_cnt[r] = 0;
            s->mtp_targ_nz_cnt[r] = 0;
        }
    }

    uint64_t local_rng = 0xfeedfacecafebeefULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;

    int32_t draft_toks[7] = {0};
    float   draft_p1[7]   = {0};
    int32_t draft_id2[7]  = {-1, -1, -1, -1, -1, -1, -1};
    float   draft_p2[7]   = {0};
    int32_t verify_batch[QWEN4_MTP_RING_SLOTS] = {0};
    verify_batch[0] = current_token;

    /* 1A. External `<tool_call>`/`<exec_call>` scaffold -> #authority 3-tier N-gram (`q4_ngram_propose`) -> Workspace/Suffix! */
    int used_suffix = 0;
    int used_ext = 0;
    int K = 0;
    if (has_ext) {
        for (int j = 0; j < ext_draft_len && j < K_max; j++) {
            int32_t ct = ext_draft[j];
            if (ct < 0 || ct >= V) break;
            draft_toks[K++] = ct;
            if (qwen4_tokenizer_is_stop(&s->tok, ct)) break;
        }
        if (K > 0) used_ext = 1;
    }
    if (K <= 0 && drafter_mode != 1 && (s->suffix_enabled || drafter_mode == 3) &&
        (drafter_mode == 3 || s->suffix_cooldown == 0) && !qwen4_tokenizer_is_stop(&s->tok, current_token)) {
        int ng_n = 0;
        K = q4_ng_propose_session(s, P, current_token, K_max, can_mtp ? 1 : 0, draft_toks, &ng_n);
    }
    if (K <= 0 && drafter_mode != 1 && s->suffix_enabled && s->suffix_cooldown == 0 && s->ws_drafter &&
        s->live_tokens && s->live_len >= P && P >= 3 && !qwen4_tokenizer_is_stop(&s->tok, current_token)) {
        K = qwen4_ws_drafter_propose(s->ws_drafter, s->live_tokens, P, current_token, K_max, draft_toks);
    }
    if (K <= 0 && drafter_mode != 1) {
        K = suffix_draft_propose(s, current_token, K_max, draft_toks);
    }

    int mtp_tentative_kv_len = P;
    int have_runner_up = 0;

    if (K > 0) {
        used_suffix = 1;
        for (int j = 0; j < K; j++) {
            verify_batch[j + 1] = draft_toks[j];
            if (qwen4_tokenizer_is_stop(&s->tok, draft_toks[j])) {
                K = j + 1;
                break;
            }
        }
        for (int j = 0; j < K; j++) {
            if (!greedy) {
                float *pd = s->mtp_p_draft + (size_t)j * (size_t)V;
                clear_sparse_prob_row(pd, V, s->mtp_draft_nz_idx[j], &s->mtp_draft_nz_cnt[j]);
                pd[draft_toks[j]] = 1.0f;
                s->mtp_draft_nz_idx[j][0] = draft_toks[j];
                s->mtp_draft_nz_cnt[j] = 1;
            }
        }
        if (s->mtp_ready) {
            if (append_mtp_pending(s, P - 1, s->mtp_mrope_pos,
                                   &current_token, (const float *)pm_contents(s->mtp_h_nextn), 1) != 0) {
                return -1;
            }
        }
        mtp_tentative_kv_len = P - 1;
    } else if (!can_mtp) {
        if (flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        *out_bonus_token = qwen4_sample(s, sample_params, rng_state);
        return 0;
    } else {
        if (s->suffix_cooldown > 0) s->suffix_cooldown--;

        int use_dv = should_use_dvocab_head(s, current_token);
        const Q4LayerGpu *Lm = &s->layers[s->gguf.hp.n_layer];
        const int mtp_has_moe_lora = (find_metal_moe_lora_bind(s, &Lm->ffn_gate_exps) != NULL ||
                                      find_metal_moe_lora_bind(s, &Lm->ffn_up_exps) != NULL ||
                                      find_metal_moe_lora_bind(s, &Lm->ffn_down_exps) != NULL);
        const int can_chain_gpu = (greedy && !has_pen && !mtp_has_moe_lora &&
                                   !has_active_metal_2d_lora(s, &Lm->ffn_gate_inp) &&
                                   !has_active_metal_2d_lora(s, &Lm->ffn_gate_inp_bf16) &&
                                   Lm->ffn_gate_inp_merged.present &&
                                   Lm->ffn_gate_exps.type == QWEN4_GGML_Q4_K &&
                                   Lm->ffn_up_exps.type == QWEN4_GGML_Q4_K &&
                                   !getenv("QWEN4_NO_MTP_CHAIN"));

        if (can_chain_gpu) {
            /* 1B-fast: Single-Command-Buffer GPU-Chained `blk.40` Drafting (`0` blocking intermediate CPU waits!) */
            int k_gpu = 0;
            float mp_floor = s->spec_min_p < 0.20f ? s->spec_min_p : 0.20f;
            if (run_mtp_chained_gpu(s, current_token, K_max, use_dv, 1.0f, 2, mp_floor,
                                    draft_toks, draft_p1, draft_id2, draft_p2, &k_gpu) != 0) {
                return -1;
            }
            K = k_gpu;
            for (int j = 0; j < K; j++) {
                verify_batch[j + 1] = draft_toks[j];
                if (qwen4_tokenizer_is_stop(&s->tok, draft_toks[j])) {
                    K = j + 1;
                    break;
                }
            }
            mtp_tentative_kv_len = P + k_gpu - 1;
            have_runner_up = 1;
        } else {
            /* 1B-general: Host-orchestrated `blk.40` loop (stochastic / penalties / LoRA) with #authority optimal stopping! */
            const uint32_t *dv_ids = use_dv ? (const uint32_t *)pm_contents(s->dvocab_ids_buf) : NULL;
            int64_t draft_h_scratch_off = (int64_t)8 * hc_dim * 4;
            float p_surv_prev = 1.0f;
            float exp_tok_prev = 1.0f;
            float b_prev_cur = 2534.2f;

            for (int j = 0; j < K_max; j++) {
                int32_t in_tok = (j == 0) ? current_token : draft_toks[j - 1];
                int n_pen = has_pen ? pack_sparse_penalties_1row(s, sample_params, verify_batch, j + 1, use_dv) : 0;
                int gpu_pen_ok = (n_pen >= 0);
                int lg_mode = 1;
                if (greedy && gpu_pen_ok) {
                    lg_mode = 4; /* topk64 k=2 gives BOTH argmax (id1, p1) AND runner-up (id2, p2)! */
                    s->mtp_pen_cnt = n_pen;
                    s->mtp_inv_temp = 1.0f;
                    s->mtp_k_req = 2;
                } else if (can_gpu_topk && gpu_pen_ok) {
                    lg_mode = 4;
                    s->mtp_pen_cnt = n_pen;
                    s->mtp_inv_temp = inv_t;
                    s->mtp_k_req = req_topk;
                } else if (gpu_pen_ok && n_pen > 0) {
                    s->mtp_pen_cnt = n_pen;
                }

                if (j == 0 && s->mtp_pend_a > 0) {
                    int pa = s->mtp_pend_a;
                    if (s->mtp_pend_pos + pa == (P - 1) && s->mtp_pend_mrope + pa == s->mtp_mrope_pos &&
                        pa + 1 <= QWEN4_MTP_PEND_CAP) {
                        s->mtp_pend_a = 0;
                        int32_t fused_toks[QWEN4_MTP_PEND_CAP + 1];
                        for (int m = 0; m < pa; m++) fused_toks[m] = s->mtp_pend_toks[m];
                        fused_toks[pa] = in_tok;
                        memcpy((float *)pm_contents(s->mtp_pend_h_buf) + (size_t)pa * (size_t)hc_dim,
                               pm_contents(s->mtp_h_nextn), (size_t)hc_dim * sizeof(float));
                        if (run_mtp_chunk(s, fused_toks, NULL, s->mtp_pend_h_buf, 0,
                                          s->mtp_pend_pos, s->mtp_pend_mrope, pa + 1,
                                          lg_mode, use_dv, s->logits_buf, 0,
                                          s->trunk_h_batch, draft_h_scratch_off) != 0) {
                            return -1;
                        }
                    } else {
                        int saved_pen = s->mtp_pen_cnt;
                        float saved_inv = s->mtp_inv_temp;
                        int saved_k = s->mtp_k_req;
                        s->mtp_pen_cnt = 0;
                        if (flush_mtp_pending(s) != 0) return -1;
                        s->mtp_pen_cnt = saved_pen;
                        s->mtp_inv_temp = saved_inv;
                        s->mtp_k_req = saved_k;
                        if (run_mtp_chunk(s, &in_tok, NULL, s->mtp_h_nextn, 0, (P - 1), s->mtp_mrope_pos, 1,
                                          lg_mode, use_dv, s->logits_buf, 0,
                                          s->trunk_h_batch, draft_h_scratch_off) != 0) {
                            return -1;
                        }
                    }
                } else {
                    PmBuffer h_src = (j == 0) ? s->mtp_h_nextn : s->trunk_h_batch;
                    int64_t  h_off = (j == 0) ? 0 : draft_h_scratch_off;
                    int mtp_mr_j = (j == 0) ? s->mtp_mrope_pos : (s->mrope_pos + j - 1);
                    if (run_mtp_chunk(s, &in_tok, NULL, h_src, h_off, (P - 1) + j, mtp_mr_j, 1,
                                      lg_mode, use_dv, s->logits_buf, 0,
                                      s->trunk_h_batch, draft_h_scratch_off) != 0) {
                        return -1;
                    }
                }

                float dprob = 1.0f;
                if (greedy && lg_mode == 4) {
                    const float *tk_v = (const float *)pm_contents(s->topk_val);
                    const uint32_t *tk_i = (const uint32_t *)pm_contents(s->topk_idx);
                    float rsum = ((const float *)pm_contents(s->topk_rsum))[0];
                    draft_toks[j] = (int32_t)tk_i[0];
                    dprob = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
                    draft_p1[j] = dprob;
                    draft_id2[j] = (int32_t)tk_i[1];
                    draft_p2[j] = (rsum > 0.0f && tk_v[1] > -1e20f) ? (expf(tk_v[1] - tk_v[0]) / rsum) : 0.0f;
                } else if (greedy) {
                    if (use_dv) {
                        const float *dlg = (const float *)pm_contents(s->logits_buf);
                        int best_di = 0;
                        float best_v = -FLT_MAX;
                        for (int di = 0; di < QWEN4_DVOCAB_SIZE; di++) {
                            int32_t tid = (int32_t)dv_ids[di];
                            float lv = dlg[di];
                            if (!gpu_pen_ok && has_pen) {
                                int c = 0;
                                if (sample_params->recent_tokens) {
                                    for (int i = 0; i < sample_params->n_recent_tokens; i++) if (sample_params->recent_tokens[i] == tid) c++;
                                }
                                for (int i = 0; i <= j; i++) if (verify_batch[i] == tid) c++;
                                if (c > 0) lv -= sample_params->presence_penalty + sample_params->frequency_penalty * (float)c;
                            }
                            if (lv > best_v) { best_v = lv; best_di = di; }
                        }
                        draft_toks[j] = (int32_t)dv_ids[best_di];
                    } else {
                        draft_toks[j] = greedy_argmax_penalized((const float *)pm_contents(s->logits_buf), V,
                                                                gpu_pen_ok ? NULL : sample_params, verify_batch, gpu_pen_ok ? 0 : (j + 1), s->sample_idx);
                    }
                    draft_p1[j] = 1.0f;
                } else {
                    float *pd = s->mtp_p_draft + (size_t)j * (size_t)V;
                    int handled = 0;
                    if (lg_mode == 4) {
                        const float *tk_v = (const float *)pm_contents(s->topk_val);
                        const uint32_t *tk_i = (const uint32_t *)pm_contents(s->topk_idx);
                        float rsum = ((const float *)pm_contents(s->topk_rsum))[0];
                        Qwen4SampleParams sp_nopen = *sample_params;
                        sp_nopen.presence_penalty = 0.0f;
                        sp_nopen.frequency_penalty = 0.0f;
                        sp_nopen.n_recent_tokens = 0;
                        handled = try_gpu_topk64_probs(tk_v, tk_i, rsum, V, &sp_nopen,
                                                       pd, s->mtp_draft_nz_idx[j], &s->mtp_draft_nz_cnt[j],
                                                       rp, &draft_toks[j], &dprob);
                    }
                    if (!handled) {
                        Qwen4SampleParams sp_eff = sample_params ? *sample_params : (Qwen4SampleParams){0};
                        if (gpu_pen_ok) { sp_eff.presence_penalty = 0.0f; sp_eff.frequency_penalty = 0.0f; sp_eff.n_recent_tokens = 0; }
                        if (use_dv) {
                            build_filtered_probs((const float *)pm_contents(s->logits_buf), QWEN4_DVOCAB_SIZE,
                                                 &sp_eff, NULL, 0, s->sample_probs, s->sample_idx);
                            memset(pd, 0, (size_t)V * sizeof(float));
                            s->mtp_draft_nz_cnt[j] = -1;
                            double u = rand_u01(rp);
                            double acc = 0.0;
                            int dv_chosen = QWEN4_DVOCAB_SIZE - 1;
                            int picked_flag = 0;
                            for (int di = 0; di < QWEN4_DVOCAB_SIZE; di++) {
                                float pv = s->sample_probs[di];
                                if (pv > 0.0f) {
                                    pd[dv_ids[di]] = pv;
                                    if (!picked_flag) {
                                        acc += (double)pv;
                                        if (u < acc || di == QWEN4_DVOCAB_SIZE - 1) {
                                            dv_chosen = di;
                                            picked_flag = 1;
                                        }
                                    }
                                }
                            }
                            draft_toks[j] = (int32_t)dv_ids[dv_chosen];
                            dprob = s->sample_probs[dv_chosen];
                        } else {
                            s->mtp_draft_nz_cnt[j] = -1;
                            build_filtered_probs((const float *)pm_contents(s->logits_buf), V,
                                                 &sp_eff, verify_batch, gpu_pen_ok ? 0 : (j + 1), pd, s->sample_idx);
                            double u = rand_u01(rp);
                            double acc = 0.0;
                            int32_t chosen = V - 1;
                            for (int v = 0; v < V - 1; v++) {
                                acc += (double)pd[v];
                                if (u < acc) { chosen = v; break; }
                            }
                            draft_toks[j] = chosen;
                            dprob = pd[chosen];
                        }
                    }
                    draft_p1[j] = dprob;
                }

                verify_batch[j + 1] = draft_toks[j];
                K = j + 1;
                int j1 = j + 1;
                float delta_b = 60.0f + 609.5f * ((float)(mtp_u_x100_host(j1 + 1) - mtp_u_x100_host(j1)) / 800.0f);
                p_surv_prev *= dprob;
                exp_tok_prev += p_surv_prev;
                b_prev_cur += delta_b;

                if (j + 1 < K_max) {
                    if (qwen4_tokenizer_is_stop(&s->tok, draft_toks[j]) ||
                        !mtp_should_continue_draft((int64_t)(j1 + 1), dprob, p_surv_prev, exp_tok_prev,
                                                   b_prev_cur, 60.0f, 609.5f)) {
                        break;
                    }
                }
            }
            mtp_tentative_kv_len = P + K - 1;
        }
    }

    /* 2. Build Top-2 Hybrid Tree (`K5` / `K7`, up to 8 verify nodes) via #authority `mtp_should_branch_top2`! */
    int n_nodes = K + 1;
    int has_tree = 0;
    int64_t parent64[8] = { -1, 0, 1, 2, 3, 4, 5, 6 };
    int64_t tok64[8]    = { 0 };
    int     node_depth[8] = { 0 };
    uint32_t tmasks[8]  = { 0 };

    tok64[0] = (int64_t)current_token;
    parent64[0] = -1;
    node_depth[0] = 0;
    for (int j = 0; j < K; j++) {
        tok64[j + 1] = (int64_t)draft_toks[j];
        parent64[j + 1] = (int64_t)j;
        node_depth[j + 1] = j + 1;
    }

    const int can_tree = (!exec_close_cb && have_runner_up && greedy && !has_pen &&
                          (s->disable_qsa || ((P + 8) / 4) <= 512) &&
                          (P + 8 <= s->max_ctx) && !getenv("QWEN4_NO_MTP_TREE"));
    if (can_tree) {
        int max_nodes = (K + 3 <= QWEN4_MTP_RING_SLOTS) ? (K + 3) : QWEN4_MTP_RING_SLOTS;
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
                    tok64[u] = (int64_t)sib;
                    parent64[u] = (int64_t)j;
                    node_depth[u] = j + 1;
                    has_tree = 1;
                }
            }
        }
    }

    Qwen4MropePos tree_mrope[8];
    const Qwen4MropePos *verify_mrope = NULL;
    if (has_tree) {
        coax_v_s64 vp = { parent64, n_nodes };
        coax_v_u32 vm = { tmasks, n_nodes };
        if (!mtp_build_tree_masks(vp, n_nodes, vm)) {
            has_tree = 0;
            n_nodes = K + 1;
        } else {
            uint32_t *tm_dst = (uint32_t *)pm_contents(s->tree_masks_buf);
            uint32_t *ps_dst = (uint32_t *)pm_contents(s->parent_slots_buf);
            memset(tm_dst, 0, 16u * sizeof(uint32_t));
            memset(ps_dst, 0, 16u * sizeof(uint32_t));
            for (int i = 0; i < n_nodes; i++) {
                tm_dst[i] = tmasks[i];
                ps_dst[i] = (uint32_t)(parent64[i] >= 0 ? parent64[i] : 0);
                s->trunk_parent_slots[i] = (int32_t)parent64[i];
                int32_t mp = s->mrope_pos + node_depth[i];
                tree_mrope[i].t = mp;
                tree_mrope[i].h = mp;
                tree_mrope[i].w = mp;
            }
            s->qsa_has_tree_mask = 1;
            s->trunk_has_tree = 1;
            verify_mrope = tree_mrope;
        }
    }

    /* 3. Single `n_nodes`-token batched trunk verification at positions P .. P + n_nodes - 1! */
    int n_pen_verify = has_pen ? pack_sparse_penalties_verify(s, sample_params, verify_batch, n_nodes) : 0;
    int gpu_vpen_ok = (n_pen_verify >= 0);
    int v_lg_mode = 2;
    if (greedy) {
        v_lg_mode = 2;
        if (gpu_vpen_ok) s->verify_pen_cnt = n_pen_verify;
    } else if (can_gpu_topk && gpu_vpen_ok) {
        v_lg_mode = 4;
        s->verify_pen_cnt = n_pen_verify;
        s->verify_inv_temp = inv_t;
        s->verify_k_req = req_topk;
    } else {
        v_lg_mode = 2;
        if (gpu_vpen_ok) s->verify_pen_cnt = n_pen_verify;
    }

    int trunk_rc = run_trunk_chunk(s, verify_batch, NULL, NULL, verify_mrope, P, s->mrope_pos, n_nodes, v_lg_mode, 1, s->mtp_ready);
    s->qsa_has_tree_mask = 0;
    s->trunk_has_tree = 0;
    if (trunk_rc != 0) return -1;

    /* 4. Lossless #authority verification (`mtp_verify_tree_greedy` for hybrid trees, `q4_mtp_verify_*` for chains) */
    int a = 0;
    int32_t bonus = 0;
    int term_slot = 0;
    int needs_kv_compact = 0;
    int acc_slots[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t committed_toks[8] = {0};

    if (has_tree) {
        int64_t targ64[8] = {0};
        const uint32_t *gpu_arg = (const uint32_t *)pm_contents(s->argmax_out);
        for (int i = 0; i < n_nodes; i++) targ64[i] = (int64_t)gpu_arg[i];
        coax_v_s64 vp = { parent64, n_nodes };
        coax_v_s64 vt = { tok64, n_nodes };
        coax_v_s64 va = { targ64, n_nodes };
        coax_t_Qwen4MtpTreeVerifyResult tres = mtp_verify_tree_greedy(n_nodes, V, vp, vt, va);
        if (tres.status != 0) {
            sess_err(s, "mtp_verify_tree_greedy failed with status %u", (unsigned)tres.status);
            return -1;
        }
        a = (int)tres.accepted_count;
        bonus = (int32_t)tres.next_tok;
        term_slot = (int)tres.terminal_slot;
        needs_kv_compact = tres.needs_kv_compact ? 1 : 0;
        for (int m = 0; m <= a; m++) acc_slots[m] = (int)tres.accepted_slots.e[m];
        for (int m = 0; m < a; m++) committed_toks[m] = (int32_t)tres.committed_tokens.e[m];
    } else {
        int64_t draft64[7] = {0};
        for (int j = 0; j < K; j++) draft64[j] = draft_toks[j];
        coax_v_s64 v_draft = { draft64, K };
        coax_t_Qwen4MtpVerifyResult vres;

        if (greedy) {
            int64_t targ64[8] = {0};
            if (gpu_vpen_ok) {
                const uint32_t *gpu_arg = (const uint32_t *)pm_contents(s->argmax_out);
                for (int j = 0; j <= K; j++) targ64[j] = (int64_t)gpu_arg[j];
            } else {
                const float *vlg = (const float *)pm_contents(s->verify_logits);
                for (int j = 0; j <= K; j++) {
                    targ64[j] = greedy_argmax_penalized(vlg + (size_t)j * (size_t)V, V,
                                                        sample_params, verify_batch, j + 1, s->sample_idx);
                }
            }
            coax_v_s64 v_targ = { targ64, K + 1 };
            vres = q4_mtp_verify_greedy(K, V, v_draft, v_targ);
        } else {
            const float *vlg = (const float *)pm_contents(s->verify_logits);
            const float *tk_all_v = (const float *)pm_contents(s->topk_val);
            const uint32_t *tk_all_i = (const uint32_t *)pm_contents(s->topk_idx);
            const float *tk_rsum = (const float *)pm_contents(s->topk_rsum);
            Qwen4SampleParams sp_nopen = sample_params ? *sample_params : (Qwen4SampleParams){0};
            sp_nopen.presence_penalty = 0.0f;
            sp_nopen.frequency_penalty = 0.0f;
            sp_nopen.n_recent_tokens = 0;

            for (int j = 0; j <= K; j++) {
                float *pt = s->mtp_p_target + (size_t)j * (size_t)V;
                int handled = 0;
                if (v_lg_mode == 4) {
                    handled = try_gpu_topk64_probs(tk_all_v + (size_t)j * QWEN4_TOPK_K,
                                                   tk_all_i + (size_t)j * QWEN4_TOPK_K,
                                                   tk_rsum[j], V, &sp_nopen,
                                                   pt, s->mtp_targ_nz_idx[j], &s->mtp_targ_nz_cnt[j],
                                                   NULL, NULL, NULL);
                }
                if (!handled) {
                    s->mtp_targ_nz_cnt[j] = -1;
                    build_filtered_probs(vlg + (size_t)j * (size_t)V, V,
                                         gpu_vpen_ok ? &sp_nopen : sample_params,
                                         verify_batch, gpu_vpen_ok ? 0 : (j + 1),
                                         pt, s->sample_idx);
                }
            }
            double u_acc[7] = {0};
            for (int j = 0; j < K; j++) u_acc[j] = rand_u01(rp);
            double u_smp = rand_u01(rp);
            coax_v_f32 vp_draft = { s->mtp_p_draft, (int64_t)K * V };
            coax_v_f32 vp_targ  = { s->mtp_p_target, (int64_t)(K + 1) * V };
            coax_v_f64 vu_acc   = { u_acc, K };
            vres = q4_mtp_verify_stochastic(K, V, v_draft, vp_draft, vp_targ, vu_acc, u_smp, 1e-12);
        }

        if (vres.status != 0) {
            sess_err(s, "q4_mtp_verify failed with status %u", (unsigned)vres.status);
            return -1;
        }
        a = (int)vres.accepted_count;
        bonus = (int32_t)vres.bonus_token;
        term_slot = a;
        for (int m = 0; m < a; m++) committed_toks[m] = draft_toks[m];
    }

    if (used_suffix && !used_ext) {
        s->suffix_cooldown = (a == 0) ? 4 : 0;
    }

    /* Lossless <exec_call> + speculative verification composition (#authority q4_spec_exec_truncate):
       Truncate strictly BEFORE rollback/commit if token j (0 <= j < a) closes </exec_call>! */
    if (exec_close_cb && a > 0 && !has_tree) {
        int close_idx = exec_close_cb(exec_close_ctx, 0, committed_toks, a, bonus);
        if (close_idx >= 0 && close_idx < a) {
            coax_t_Q4ExecTruncPlan tplan = q4_spec_exec_truncate(P, a, true, close_idx);
            if (tplan.status == COAX_Q4NgramStatus_ok && tplan.closed_exec) {
                bonus     = committed_toks[close_idx];
                a         = close_idx;
                term_slot = close_idx;
            }
        }
    }

    /* 5. Consult #authority `q4_mtp_rollback_plan` across all 5 stateful subsystems! */
    coax_t_Qwen4MtpRollbackSpec rspec;
    memset(&rspec, 0, sizeof(rspec));
    rspec.pos = P;
    rspec.context_length = s->max_ctx;
    rspec.k_draft = n_nodes - 1;
    rspec.accepted_count = a;
    rspec.kpool = s->disable_qsa ? 0 : 4;
    rspec.n_attn_layers = s->n_qsa_trunk > 0 ? s->n_qsa_trunk : 1;
    rspec.n_recurrent_layers = s->n_gdn;
    rspec.ssm_conv_history = s->n_gdn > 0 ? 3 : 0;
    rspec.ple_enabled = (s->gguf.hp.n_ple == 1);
    rspec.ple_conv_history = (s->gguf.hp.n_ple == 1) ? 9 : 0;
    rspec.ring_capacity = QWEN4_MTP_RING_SLOTS + 2;
    rspec.ring_cursor = 0;
    rspec.has_verify_ring = 1;
    if (mtp_tentative_kv_len < P + (n_nodes - 1) - 1) {
        mtp_tentative_kv_len = P + (n_nodes - 1) - 1;
    }
    rspec.mtp_tentative_kv_len = mtp_tentative_kv_len;

    coax_t_Qwen4MtpRollbackPlan rplan = q4_mtp_rollback_plan(rspec);
    if (rplan.status != 0) {
        sess_err(s, "q4_mtp_rollback_plan refused status %u", (unsigned)rplan.status);
        return -1;
    }

    /* 6. Compact non-contiguous winning sibling branch KV + GDN rank-1 journal if needed! */
    if (needs_kv_compact && a >= 1) {
        const size_t tok_u16 = 2u * q4_kv_head_u16(s->kv_mode);
        for (int qi = 0; qi < s->n_qsa_trunk; qi++) {
            uint16_t *kc = (uint16_t *)pm_contents(s->qsa[qi].k_cache_bf16);
            uint16_t *vc = (uint16_t *)pm_contents(s->qsa[qi].v_cache_bf16);
            float    *kr = (float *)pm_contents(s->qsa[qi].k_raw_ring);
            uint32_t *pr = (uint32_t *)pm_contents(s->qsa[qi].pos_ring);
            for (int m = 1; m <= a; m++) {
                int src_s = acc_slots[m];
                if (src_s != m) {
                    memcpy(kc + (size_t)(P + m) * tok_u16, kc + (size_t)(P + src_s) * tok_u16, tok_u16 * sizeof(uint16_t));
                    memcpy(vc + (size_t)(P + m) * tok_u16, vc + (size_t)(P + src_s) * tok_u16, tok_u16 * sizeof(uint16_t));
                    int rs_dst = (P + m) & 4095;
                    int rs_src = (P + src_s) & 4095;
                    memcpy(kr + (size_t)rs_dst * 128u, kr + (size_t)rs_src * 128u, 128u * sizeof(float));
                    memcpy(pr + (size_t)rs_dst * 3u,   pr + (size_t)rs_src * 3u,   3u * sizeof(uint32_t));
                }
            }
        }
        int b0_p = P / 4;
        int b1_p = (P + a + 1) / 4;
        if (b1_p > b0_p) {
            s->qsa_repool_b0 = b0_p;
            s->qsa_repool_nb = b1_p - b0_p;
        }
        const size_t r1_per = 32u * 257u;
        float *r1_log = (float *)pm_contents(s->gdn_rank1_log[s->gdn_rank1_parity]);
        for (int gs = 0; gs < s->n_gdn; gs++) {
            float *g_log = r1_log + (size_t)gs * 8u * r1_per;
            for (int m = 1; m <= a; m++) {
                int src_u = acc_slots[m];
                if (src_u != m) {
                    memcpy(g_log + (size_t)(m - 1) * r1_per,
                           g_log + (size_t)(src_u - 1) * r1_per,
                           r1_per * sizeof(float));
                }
            }
        }
    }

    /* 7. Commit terminal_slot: restore conv/PLE rings if `term_slot < n_nodes - 1` + copy logits & handoff h! */
    if (term_slot < n_nodes - 1 && s->gguf.hp.n_ple == 1) {
        s->ple_prev[0] = s->ple_prev_ring[term_slot][0];
        s->ple_prev[1] = s->ple_prev_ring[term_slot][1];
    }

    s->gdn_pend_fold_a = a; /* S_1 was committed at slot 0; fold `a` accepted rank-1 steps lazily on next step! */

    if (qwen4_mtp_admit_target_verify_vocab(V, V, false) != COAX_Qwen4MtpStatus_ok) {
        sess_err(s, "SYB-03 qwen4_mtp_admit_target_verify_vocab refused verify vocab=%d", V);
        return -1;
    }
    if (s->mtp_ready) {
        memcpy(pm_contents(s->mtp_h_nextn),
               (const float *)pm_contents(s->trunk_h_batch) + (size_t)term_slot * (size_t)hc_dim,
               (size_t)hc_dim * sizeof(float));
    }
    if (gpu_vpen_ok && n_pen_verify > 0) {
        memcpy(pm_contents(s->logits_buf),
               (const float *)pm_contents(s->verify_logits) + (size_t)term_slot * (size_t)V,
               (size_t)V * sizeof(float));
        s->batch_logits_ptr = NULL;
        s->batch_logits_at = -1;
    } else {
        s->batch_logits_ptr = (const float *)pm_contents(s->verify_logits) + (size_t)term_slot * (size_t)V;
    }

    if (term_slot < n_nodes - 1) {
        const size_t conv_per = 8192u * 3u;
        float *conv_dst = (float *)pm_contents(s->gdn_conv_buf);
        const float *conv_ring = (const float *)pm_contents(s->gdn_conv_ring);
        for (int gs = 0; gs < s->n_gdn; gs++) {
            memcpy(conv_dst + (size_t)gs * conv_per,
                   conv_ring + ((size_t)gs * QWEN4_MTP_RING_SLOTS + (size_t)term_slot) * conv_per,
                   conv_per * sizeof(float));
        }
        if (s->gguf.hp.n_ple == 1) {
            const size_t ple_per = 8192u * 9u;
            memcpy(pm_contents(s->ple_conv_buf),
                   (const float *)pm_contents(s->ple_conv_ring) + (size_t)term_slot * ple_per,
                   ple_per * sizeof(float));
        }
    }

    /* Restore unpenalized raw logits on `s->logits_buf` if GPU verify subtracted penalties on row `term_slot`! */
    if (gpu_vpen_ok && n_pen_verify > 0) {
        float *lg_out = (float *)pm_contents(s->logits_buf);
        const uint32_t *pk_src = (const uint32_t *)pm_contents(s->pen_packed_buf);
        const float *dl_src = (const float *)pm_contents(s->pen_delta_buf);
        for (int i = 0; i < n_pen_verify; i++) {
            uint32_t pk = pk_src[i];
            if ((int)(pk >> 20) == term_slot) {
                uint32_t col = pk & 0xfffffu;
                if (col < (uint32_t)V) lg_out[col] += dl_src[i];
            }
        }
    }

    /* Defer MTP KV slots P .. P + a - 1 refresh into s->mtp_pend_h_buf! */
    if (s->mtp_ready) {
        if (a >= 1) {
            const float *th_all = (const float *)pm_contents(s->trunk_h_batch);
            if (!needs_kv_compact) {
                if (append_mtp_pending(s, P, s->mrope_pos, committed_toks, th_all, a) != 0) return -1;
            } else {
                for (int m = 0; m < a; m++) {
                    if (append_mtp_pending(s, P + m, s->mrope_pos + m, &committed_toks[m],
                                           th_all + (size_t)acc_slots[m] * (size_t)hc_dim, 1) != 0) {
                        return -1;
                    }
                }
            }
        } else if (!used_suffix) {
            s->mtp_pend_a = 0;
        }
    }

    int32_t live_seq[8];
    live_seq[0] = current_token;
    for (int m = 0; m < a; m++) live_seq[m + 1] = committed_toks[m];
    (void)record_live_tokens(s, P, live_seq, a + 1);

    s->pos = (int)rplan.next_pos; /* == P + a + 1 */
    if (s->mtp_ready) {
        s->mtp_pos = P + a;       /* == s->pos - 1 invariant! */
        s->mtp_mrope_pos = s->mrope_pos + a;
    }
    s->mrope_pos += a + 1;
    s->logits_valid_at = s->pos;
    if ((v_lg_mode == 2 || v_lg_mode == 4) && s->topk_val && s->topk_idx && s->topk_rsum) {
        if (term_slot > 0) {
            memmove(pm_contents(s->topk_val),
                    (const float *)pm_contents(s->topk_val) + (size_t)term_slot * QWEN4_TOPK_K,
                    QWEN4_TOPK_K * sizeof(float));
            memmove(pm_contents(s->topk_idx),
                    (const uint32_t *)pm_contents(s->topk_idx) + (size_t)term_slot * QWEN4_TOPK_K,
                    QWEN4_TOPK_K * sizeof(uint32_t));
            ((float *)pm_contents(s->topk_rsum))[0] = ((const float *)pm_contents(s->topk_rsum))[term_slot];
        }
        s->topk_valid_at = s->pos;
    }
    if (s->batch_logits_ptr) {
        s->batch_logits_at = s->pos;
        s->batch_argmax_id = bonus;
    } else {
        s->batch_logits_at = -1;
    }

    if (out_accepted_tokens) {
        for (int j = 0; j < a; j++) out_accepted_tokens[j] = committed_toks[j];
    }
    if (out_drafted_k) *out_drafted_k = K;
    if (out_used_drafter) {
        if (used_ext)        *out_used_drafter = ext_is_scaffold ? 1 : 2;
        else if (used_suffix) *out_used_drafter = 2;
        else                 *out_used_drafter = 4;
    }
    *out_bonus_token = bonus;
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

int qwen4_calibrate_spec_roofline(Qwen4Session *s, double *out_base_ms, double *out_gamma_ms) {
    if (!s || !out_base_ms || !out_gamma_ms) return -1;
    if (s->pos != 0 || s->max_ctx < 32) return -1;

    int32_t tok0 = 1;
    if (tok0 >= (int)s->gguf.hp.n_vocab) tok0 = 0;
    const int cal_k = s->dflash_ready ? 7 : 2;
    int32_t ext_cal[7] = { tok0, tok0, tok0, tok0, tok0, tok0, tok0 };
    int32_t acc[8];
    int32_t bonus = 0;
    Qwen4SampleParams greedy_sp;
    memset(&greedy_sp, 0, sizeof(greedy_sp));
    greedy_sp.temperature = 0.0f;

    for (int w = 0; w < 2; w++) {
        if (qwen4_step(s, tok0, 1) != 0) { qwen4_session_reset(s); return -1; }
        if (qwen4_step_mtp_ext(s, tok0, cal_k, 3, ext_cal, cal_k, 0, NULL, NULL,
                               &greedy_sp, NULL, acc, &bonus, NULL, NULL) < 0) {
            qwen4_session_reset(s);
            return -1;
        }
    }

    double t0 = q4_now_ms();
    for (int i = 0; i < 2; i++) {
        if (qwen4_step(s, tok0, 1) != 0) { qwen4_session_reset(s); return -1; }
    }
    double base_ms = (q4_now_ms() - t0) * 0.5;

    double t1 = q4_now_ms();
    for (int i = 0; i < 2; i++) {
        if (qwen4_step_mtp_ext(s, tok0, cal_k, 3, ext_cal, cal_k, 0, NULL, NULL,
                               &greedy_sp, NULL, acc, &bonus, NULL, NULL) < 0) {
            qwen4_session_reset(s);
            return -1;
        }
    }
    double ver_ms = (q4_now_ms() - t1) * 0.5;

    double gamma_ms = (ver_ms - base_ms) / (double)cal_k;
    if (gamma_ms < 0.0) gamma_ms = 0.0;
    if (base_ms < 0.05) base_ms = 0.05;

    if (s->lookup_ready) {
        s->spec_ctrl.base_seconds = base_ms * 1e-3;
        double ts = (base_ms > 1e-6) ? (gamma_ms / base_ms) : 0.05;
        if (ts < 0.01) ts = 0.01;
        if (ts > 0.50) ts = 0.50;
        s->spec_ctrl.token_share = ts;
    }

    qwen4_session_reset(s);
    *out_base_ms  = base_ms;
    *out_gamma_ms = gamma_ms;
    return 0;
}

/* ---- QSA Debug / Parity Introspection ---- */

int qwen4_debug_qsa_select(Qwen4Session *s, int qsa_slot, int pos_q, int32_t *out_sel, int max_sel) {
    if (!s || qsa_slot < 0 || qsa_slot >= s->n_qsa_trunk || pos_q < 0 || pos_q >= s->pos || !out_sel) return -1;
    if (q4_drain_load_fence(s) != 0) return -1;
    int il_found = -1;
    for (int il = 0; il < (int)s->gguf.hp.n_layer; il++) {
        if (s->layers[il].qsa_slot == qsa_slot) { il_found = il; break; }
    }
    if (il_found < 0) return -1;
    const Q4LayerGpu *L = &s->layers[il_found];
    Q4QsaSlot *qs = &s->qsa[qsa_slot];
    const Qwen4GGUFHParams *hp = &s->gguf.hp;

    /* Copy last_q_raw to idx_q_raw, run q4k_qsa_query_prep + q4k_qsa_score_blocks + q4k_qsa_topk_select at pos_q */
    memcpy(pm_contents(s->idx_q_raw), qs->last_q_raw, 512u * sizeof(float));
    uint32_t *mp = (uint32_t *)pm_contents(s->mrope_buf);
    mp[0] = mp[1] = mp[2] = (uint32_t)pos_q;

    PmBatch b = NULL;
    if (pm_begin(&b) != PM_OK) return -1;
    PmArg a_qp[9] = {
        arg_i(1), arg_i(hp->rope_sections[1]), arg_i(hp->rope_sections[2]),
        arg_f(hp->rope_freq_base), arg_f(hp->rms_eps),
        arg_v32(s->idx_q_raw, 0, 512),
        arg_v32(s->f32_weights_buf, L->indexer_q_norm.f32_off, 128),
        arg_v32(s->mrope_buf, 0, 3),
        arg_v32(s->idx_q_rot, 0, 512)
    };
    PmStatus st = pm_launch(b, s->kernels[K_QSA_QPREP], 4, 32, 128, a_qp, 9);
    int n_cb = (pos_q + 1) / 4;
    int64_t kp_cnt = (int64_t)s->kv_cap_blocks * 128;
    if (st == PM_OK && !s->disable_qsa && n_cb > 512) {
        int b_tiles = (n_cb + 31) / 32;
        PmArg a_sc[9] = {
            arg_i(1), arg_i(pos_q), arg_i(b_tiles), arg_i(s->kv_cap_blocks), arg_i(s->kpool_fp16),
            arg_v32(s->idx_q_rot, 0, 512),
            arg_v32(s->kpool_fp16 ? s->dummy_buf : qs->k_pool_f32, 0, s->kpool_fp16 ? 4 : kp_cnt),
            arg_v16(s->kpool_fp16 ? qs->k_pool_f32 : s->dummy_buf, 0, s->kpool_fp16 ? kp_cnt : 4),
            arg_v32(s->qsa_scores_buf, 0, s->kv_cap_blocks)
        };
        st = pm_launch(b, s->kernels[K_QSA_SCORE], b_tiles, 128, 128, a_sc, 9);
    }
    if (st == PM_OK) {
        PmArg a_tk[8] = {
            arg_i(1), arg_i(pos_q), arg_i(s->disable_qsa), arg_i(s->kv_cap_blocks), arg_i(QWEN4_SEL_STRIDE),
            arg_v32(s->qsa_scores_buf, 0, s->kv_cap_blocks),
            arg_v32(s->qsa_sel_idx, 0, QWEN4_SEL_STRIDE),
            arg_v32(s->qsa_sel_cnt, 0, 1)
        };
        st = pm_launch(b, s->kernels[K_QSA_TOPK], 1, 256, 256, a_tk, 8);
    }
    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        return -1;
    }

    int cnt = (int)((const uint32_t *)pm_contents(s->qsa_sel_cnt))[0];
    if (cnt > max_sel) cnt = max_sel;
    const uint32_t *sel = (const uint32_t *)pm_contents(s->qsa_sel_idx);
    for (int i = 0; i < cnt; i++) out_sel[i] = (int32_t)sel[i];
    return cnt;
}

const float *qwen4_debug_qsa_kpool(const Qwen4Session *s, int qsa_slot, int *out_n_pool) {
    if (!s || qsa_slot < 0 || qsa_slot >= s->n_qsa_trunk) return NULL;
    if (q4_drain_load_fence((Qwen4Session *)s) != 0) return NULL;
    int nb = s->pos / 4;
    if (out_n_pool) *out_n_pool = nb;
    if (!s->kpool_fp16) return (const float *)pm_contents(s->qsa[qsa_slot].k_pool_f32);
    Qwen4Session *ms = (Qwen4Session *)s;
    size_t need = (size_t)(nb > 0 ? nb : 1) * 128u;
    if (need > ms->debug_kpool_cap) {
        float *np = (float *)realloc(ms->debug_kpool_f32, need * sizeof(float));
        if (!np) return NULL;
        ms->debug_kpool_f32 = np;
        ms->debug_kpool_cap = need;
    }
    const uint16_t *src = (const uint16_t *)pm_contents(s->qsa[qsa_slot].k_pool_f32);
    for (size_t i = 0; i < (size_t)nb * 128u; i++) ms->debug_kpool_f32[i] = q4_fp16_to_f32_host(src[i]);
    return ms->debug_kpool_f32;
}

int qwen4_debug_qsa_last_q(const Qwen4Session *s, int qsa_slot, float *out_q_raw512) {
    if (!s || qsa_slot < 0 || qsa_slot >= s->n_qsa_trunk || !out_q_raw512) return -1;
    memcpy(out_q_raw512, s->qsa[qsa_slot].last_q_raw, 512u * sizeof(float));
    return 0;
}

/* ---- Runtime Inference-Only LoRA Overlay ---- */

static const Q4GpuWeight *resolve_metal_lora_target(const Qwen4Session *s, const char *name) {
    if (strcmp(name, "output.weight") == 0) return &s->w_output;
    if (strcmp(name, "output_hc_down.weight") == 0) return &s->w_output_hc_down;
    if (strcmp(name, "output_hc_up.weight") == 0) return &s->w_output_hc_up;

    if (strncmp(name, "blk.", 4) != 0) return NULL;
    char *ep = NULL;
    long il = strtol(name + 4, &ep, 10);
    if (!ep || *ep != '.' || il < 0 || il >= s->gguf.hp.n_layer_all) return NULL;
    const char *rest = ep + 1;
    const Q4LayerGpu *L = &s->layers[il];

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
    else if (strcmp(rest, "ffn_gate_inp.weight") == 0)        return L->ffn_gate_inp_bf16.present ? &L->ffn_gate_inp_bf16 : &L->ffn_gate_inp;
    else if (strcmp(rest, "ffn_gate_exps.weight") == 0)       return &L->ffn_gate_exps;
    else if (strcmp(rest, "ffn_up_exps.weight") == 0)         return &L->ffn_up_exps;
    else if (strcmp(rest, "ffn_down_exps.weight") == 0)       return &L->ffn_down_exps;
    else if (strcmp(rest, "ffn_gate_shexp.weight") == 0)      return &L->ffn_gate_shexp;
    else if (strcmp(rest, "ffn_up_shexp.weight") == 0)        return &L->ffn_up_shexp;
    else if (strcmp(rest, "ffn_down_shexp.weight") == 0)      return &L->ffn_down_shexp;
    else if (strcmp(rest, "nextn.eh_proj.weight") == 0)       return &L->nextn_eh_proj;
    else if (strcmp(rest, "nextn.hc_head_down.weight") == 0)  return &L->nextn_hc_head_down;
    else if (strcmp(rest, "nextn.hc_head_up.weight") == 0)    return &L->nextn_hc_head_up;
    return NULL;
}

void qwen4_session_unload_lora(Qwen4Session *s) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    int had_lora = (s->n_lora_binds > 0 || s->lora_w_buf != NULL || s->lora_r_buf != NULL);
    s->n_lora_binds = 0;
    s->lora_in_dispatch = 0;
    free(s->lora_binds);
    s->lora_binds = NULL;
    if (s->lora_w_buf) { pm_free(s->lora_w_buf); s->lora_w_buf = NULL; }
    if (s->lora_r_buf) { pm_free(s->lora_r_buf); s->lora_r_buf = NULL; }
    s->active_lora_id[0] = '\0';
    s->active_lora_path[0] = '\0';
    s->active_lora_scale = 0.0f;
    if (had_lora) {
        q4_icb_invalidate(s);
        for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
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

    Qwen4LoraAdapter ad;
    if (qwen4_lora_load_file(lora_path, scale, &s->gguf, &ad, err, err_bytes) != 0) {
        return -1;
    }

    Q4MetalLoraBind *binds = (Q4MetalLoraBind *)calloc((size_t)ad.n_pairs, sizeof(Q4MetalLoraBind));
    if (!binds) {
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "out of memory allocating LoRA bindings");
        return -1;
    }

    size_t total_w_bytes = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        const Qwen4LoraPair *p = &ad.pairs[i];
        const Q4GpuWeight *tgt = resolve_metal_lora_target(s, p->target_name);
        if (!tgt || !tgt->present || tgt->cols != p->in_dim || tgt->rows != p->out_dim ||
            (p->ndims == 3 && p->n_experts != (int)s->gguf.hp.n_expert)) {
            free(binds);
            qwen4_lora_free(&ad);
            if (err && err_bytes > 0) {
                snprintf(err, err_bytes, "LoRA target '%s' could not bind to active Metal weight",
                         p->target_name);
            }
            return -1;
        }
        binds[i].target = tgt;
        binds[i].ndims = p->ndims;
        binds[i].n_experts = p->n_experts;
        binds[i].in_dim = p->in_dim;
        binds[i].out_dim = p->out_dim;
        binds[i].rank_pad = p->rank_pad;
        size_t n_exp = (p->ndims == 3) ? (size_t)p->n_experts : 1u;
        size_t elem_sz = (p->ndims == 2 && (p->rank_pad & 3) == 0 && (p->in_dim & 1) == 0) ? sizeof(uint16_t) : sizeof(float);
        size_t ab = (n_exp * (size_t)p->rank_pad * (size_t)p->in_dim * elem_sz + 255u) & ~(size_t)255u;
        size_t bb = (n_exp * (size_t)p->out_dim * (size_t)p->rank_pad * elem_sz + 255u) & ~(size_t)255u;
        total_w_bytes += ab + bb;
    }

    size_t decode_slots_bytes = (size_t)ad.n_pairs * 8u * (size_t)ad.max_rank_pad * sizeof(float);
    size_t prefill_r_bytes = (size_t)(s->prefill_chunk * 8) * (size_t)ad.max_rank_pad * sizeof(float);
    size_t r_scr_bytes = (decode_slots_bytes > prefill_r_bytes) ? decode_slots_bytes : prefill_r_bytes;
    PmBuffer w_buf = NULL, r_buf = NULL;
    if (pm_alloc(total_w_bytes, &w_buf) != PM_OK || pm_alloc(r_scr_bytes, &r_buf) != PM_OK) {
        if (w_buf) pm_free(w_buf);
        if (r_buf) pm_free(r_buf);
        free(binds);
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "Metal buffer allocation failed for LoRA adapter");
        return -1;
    }

    uint8_t *base = (uint8_t *)pm_contents(w_buf);
    size_t cur = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        const Qwen4LoraPair *p = &ad.pairs[i];
        size_t n_exp = (p->ndims == 3) ? (size_t)p->n_experts : 1u;
        int pack_bf16 = (p->ndims == 2 && (p->rank_pad & 3) == 0 && (p->in_dim & 1) == 0) ? 1 : 0;
        size_t a_elems = n_exp * (size_t)p->rank_pad * (size_t)p->in_dim;
        size_t b_elems = n_exp * (size_t)p->out_dim * (size_t)p->rank_pad;
        size_t a_raw = a_elems * (pack_bf16 ? sizeof(uint16_t) : sizeof(float));
        size_t b_raw = b_elems * (pack_bf16 ? sizeof(uint16_t) : sizeof(float));
        size_t a_al = (a_raw + 255u) & ~(size_t)255u;
        size_t b_al = (b_raw + 255u) & ~(size_t)255u;

        binds[i].r_slot_off = (int64_t)((size_t)i * 8u * (size_t)ad.max_rank_pad * sizeof(float));

        if (pack_bf16) {
            uint16_t *dst_a = (uint16_t *)(base + cur);
            for (size_t ai = 0; ai < a_elems; ai++) {
                uint32_t bits;
                memcpy(&bits, &p->a_pad[ai], sizeof(bits));
                uint32_t lsb = (bits >> 16) & 1u;
                dst_a[ai] = (uint16_t)((bits + 0x7fffu + lsb) >> 16);
            }
        } else {
            memcpy(base + cur, p->a_pad, a_raw);
        }
        binds[i].w_a.buf = w_buf;
        binds[i].w_a.byte_off = (int64_t)cur;
        binds[i].w_a.nbytes = (int64_t)a_raw;
        binds[i].w_a.type = pack_bf16 ? QWEN4_GGML_BF16 : QWEN4_GGML_F32;
        binds[i].w_a.rows = (int)((int64_t)n_exp * p->rank_pad);
        binds[i].w_a.cols = p->in_dim;
        binds[i].w_a.present = 1;
        cur += a_al;

        int b_all_zero = 1;
        for (size_t bi = 0; bi < b_elems; bi++) {
            if (p->b_pad[bi] != 0.0f) { b_all_zero = 0; break; }
        }
        binds[i].is_zero = b_all_zero;
        if (pack_bf16) {
            uint16_t *dst_b = (uint16_t *)(base + cur);
            for (size_t bi = 0; bi < b_elems; bi++) {
                uint32_t bits;
                memcpy(&bits, &p->b_pad[bi], sizeof(bits));
                uint32_t lsb = (bits >> 16) & 1u;
                dst_b[bi] = (uint16_t)((bits + 0x7fffu + lsb) >> 16);
            }
        } else {
            memcpy(base + cur, p->b_pad, b_raw);
        }
        binds[i].w_b.buf = w_buf;
        binds[i].w_b.byte_off = (int64_t)cur;
        binds[i].w_b.nbytes = (int64_t)b_raw;
        binds[i].w_b.type = pack_bf16 ? QWEN4_GGML_BF16 : QWEN4_GGML_F32;
        binds[i].w_b.rows = (int)((int64_t)n_exp * p->out_dim);
        binds[i].w_b.cols = p->rank_pad;
        binds[i].w_b.present = 1;
        cur += b_al;
    }

    qwen4_session_unload_lora(s);
    qwen4_session_unmount_cartridge(s);
    if (s->q4c1_slab_buf)     { pm_free(s->q4c1_slab_buf);     s->q4c1_slab_buf     = NULL; s->q4c1_slab_cap = 0; }
    if (s->q4c1_shexp_buf)    { pm_free(s->q4c1_shexp_buf);    s->q4c1_shexp_buf    = NULL; }
    if (s->q4c1_offsets_buf)  { pm_free(s->q4c1_offsets_buf);  s->q4c1_offsets_buf  = NULL; }
    if (s->q4c1_widths_buf)   { pm_free(s->q4c1_widths_buf);   s->q4c1_widths_buf   = NULL; }
    if (s->q4c1_dropped_buf)  { pm_free(s->q4c1_dropped_buf);  s->q4c1_dropped_buf  = NULL; }
    if (s->q4c1_drop_scr_buf) { pm_free(s->q4c1_drop_scr_buf); s->q4c1_drop_scr_buf = NULL; }
    (void)q4_drain_load_fence(s);
    s->lora_w_buf = w_buf;
    s->lora_r_buf = r_buf;
    s->lora_binds = binds;
    s->n_lora_binds = ad.n_pairs;
    s->active_lora_scale = scale;
    snprintf(s->active_lora_path, sizeof(s->active_lora_path), "%s", lora_path);
    if (lora_id && lora_id[0]) {
        snprintf(s->active_lora_id, sizeof(s->active_lora_id), "%s", lora_id);
    } else {
        const char *sl = strrchr(lora_path, '/');
        snprintf(s->active_lora_id, sizeof(s->active_lora_id), "%s", sl ? (sl + 1) : lora_path);
    }
    for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
    q4_icb_invalidate(s);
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

/* ---- Q4C1 Cartridge Hot-Swap & Zero-FLOP `dropped_route_mass` Telemetry (`psionic#1310`) ---- */

static double q4_metal_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

void qwen4_prewarm_cartridge_dir(const char *cartridge_dir) {
    q4c1_prewarm_cartridge_dir(cartridge_dir);
}

void qwen4_session_unmount_cartridge(Qwen4Session *s) {
    if (!s) return;
    (void)q4_drain_load_fence(s);
    int had = s->cartridge_active;
    for (int il = 0; il < QWEN4_MAX_LAYERS; il++) {
        memset(&s->layers[il].q4c1_down_shexp_fused, 0, sizeof(s->layers[il].q4c1_down_shexp_fused));
    }
    if (s->q4c1_shexp_buf) { pm_free(s->q4c1_shexp_buf); s->q4c1_shexp_buf = NULL; }
    s->cartridge_active = 0;
    memset(&s->cartridge_info, 0, sizeof(s->cartridge_info));
    qwen4_session_reset_dropped_route_telemetry(s);
    if (had) {
        q4_icb_invalidate(s);
        ps_zero_slot_kv_and_act(s);
        for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
        qwen4_session_reset(s);
    }
}

int qwen4_session_mount_cartridge(Qwen4Session *s, const char *cartridge_path,
                                  const char *cartridge_id_opt, char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!s || !cartridge_path || !cartridge_path[0]) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "missing session or cartridge_path");
        return -1;
    }
    (void)q4_drain_load_fence(s);
    double t0 = q4_metal_now_ms();
    Q4C1LoadedCartridge lc;
    if (q4c1_open_and_admit(cartridge_path, cartridge_id_opt, &s->gguf, &lc, err, err_bytes) != 0) {
        return -1;
    }

    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    for (int64_t il = 0; il < lc.n_layers; il++) {
        int64_t n_ff_ex = (hp->n_ff_exp_arr[il] > 0) ? hp->n_ff_exp_arr[il] : hp->n_ff_exp;
        if ((int64_t)lc.layer_max_width[il] > n_ff_ex) {
            if (err && err_bytes > 0) {
                snprintf(err, err_bytes, "Q4C1 layer %lld max expert width %d exceeds session scratchpad n_ff_exp %lld",
                         (long long)il, lc.layer_max_width[il], (long long)n_ff_ex);
            }
            q4c1_loaded_cartridge_close(&lc);
            return -1;
        }
    }

    size_t need_slab = (lc.routed_bytes > 64) ? (size_t)lc.routed_bytes : 64u;
    if (need_slab > s->q4c1_slab_cap || !s->q4c1_slab_buf) {
        PmBuffer nb = NULL;
        if (pm_alloc_unset(need_slab, &nb) != PM_OK) {
            if (err && err_bytes > 0) snprintf(err, err_bytes, "pm_alloc Q4C1 slab (%zu MB) failed", need_slab >> 20);
            q4c1_loaded_cartridge_close(&lc);
            return -1;
        }
        if (s->q4c1_slab_buf) pm_free(s->q4c1_slab_buf);
        s->q4c1_slab_buf = nb;
        s->q4c1_slab_cap = need_slab;
    }

    size_t dir_i32_b = (size_t)QWEN4_MAX_LAYERS * 256u * sizeof(int32_t);
    size_t drop_b    = (size_t)QWEN4_MAX_LAYERS * (size_t)Q4C1_DROP_STRIDE * sizeof(float);
    size_t scr_b     = (size_t)(s->prefill_chunk > 0 ? s->prefill_chunk : QWEN4_PREFILL_CHUNK) * sizeof(float);
    if (!s->q4c1_offsets_buf  && pm_alloc(dir_i32_b, &s->q4c1_offsets_buf)  != PM_OK) { q4c1_loaded_cartridge_close(&lc); return -1; }
    if (!s->q4c1_widths_buf   && pm_alloc(dir_i32_b, &s->q4c1_widths_buf)   != PM_OK) { q4c1_loaded_cartridge_close(&lc); return -1; }
    if (!s->q4c1_dropped_buf  && pm_alloc(drop_b,    &s->q4c1_dropped_buf)  != PM_OK) { q4c1_loaded_cartridge_close(&lc); return -1; }
    if (!s->q4c1_drop_scr_buf && pm_alloc(scr_b,     &s->q4c1_drop_scr_buf) != PM_OK) { q4c1_loaded_cartridge_close(&lc); return -1; }

    for (int il = 0; il < QWEN4_MAX_LAYERS; il++) {
        memset(&s->layers[il].q4c1_down_shexp_fused, 0, sizeof(s->layers[il].q4c1_down_shexp_fused));
    }
    if (s->q4c1_shexp_buf) { pm_free(s->q4c1_shexp_buf); s->q4c1_shexp_buf = NULL; }

    if (lc.routed_bytes > 0) {
        memcpy(pm_contents(s->q4c1_slab_buf), lc.map + (size_t)lc.data_offset, (size_t)lc.routed_bytes);
    }
    memcpy(pm_contents(s->q4c1_offsets_buf), lc.offsets, dir_i32_b);
    memcpy(pm_contents(s->q4c1_widths_buf),  lc.widths,  dir_i32_b);

    if (lc.has_shared_down_delta) {
        int64_t rows = hp->n_embd;
        int64_t cols = hp->n_ff_shexp;
        size_t mat_b = (size_t)(rows * cols) * sizeof(uint16_t);
        size_t tot_b = (size_t)lc.n_layers * mat_b;
        if (pm_alloc_unset(tot_b, &s->q4c1_shexp_buf) != PM_OK) {
            q4c1_loaded_cartridge_close(&lc);
            if (err && err_bytes > 0) snprintf(err, err_bytes, "pm_alloc Q4C1 shared_down_delta failed");
            return -1;
        }
        memcpy(pm_contents(s->q4c1_shexp_buf), lc.map + (size_t)lc.shared_delta_offset, tot_b);
        for (int64_t il = 0; il < lc.n_layers; il++) {
            Q4GpuWeight *fw = &s->layers[il].q4c1_down_shexp_fused;
            memset(fw, 0, sizeof(*fw));
            fw->buf      = s->q4c1_shexp_buf;
            fw->byte_off = (int64_t)il * (int64_t)mat_b;
            fw->nbytes   = (int64_t)mat_b;
            fw->type     = QWEN4_GGML_BF16;
            fw->cols     = (int)cols;
            fw->rows     = (int)rows;
            fw->present  = 1;
        }
    }

    pm_commit_residency();

    s->q4c1_quant_type      = lc.quant_type;
    s->q4c1_row_bytes       = lc.row_bytes;
    s->q4c1_padded_channels = lc.padded_channels;
    memcpy(s->q4c1_layer_slot_start,   lc.layer_slot_start,   sizeof(s->q4c1_layer_slot_start));
    memcpy(s->q4c1_layer_padded_slots, lc.layer_padded_slots, sizeof(s->q4c1_layer_padded_slots));
    memcpy(s->q4c1_layer_max_width,    lc.layer_max_width,    sizeof(s->q4c1_layer_max_width));

    double mount_ms = q4_metal_now_ms() - t0;
    s->cartridge_active = 1;
    memset(&s->cartridge_info, 0, sizeof(s->cartridge_info));
    s->cartridge_info.active                = 1;
    snprintf(s->cartridge_info.cartridge_id,   sizeof(s->cartridge_info.cartridge_id),   "%s", lc.cartridge_id);
    snprintf(s->cartridge_info.cartridge_path, sizeof(s->cartridge_info.cartridge_path), "%s", lc.dir_path);
    snprintf(s->cartridge_info.profile,        sizeof(s->cartridge_info.profile),        "%s", lc.profile_name);
    s->cartridge_info.quant_type            = lc.quant_type;
    s->cartridge_info.logical_channels      = lc.logical_channels;
    s->cartridge_info.padded_channels       = lc.padded_channels;
    s->cartridge_info.pad_ratio             = lc.logical_channels > 0 ? ((double)lc.padded_channels / (double)lc.logical_channels) : 1.0;
    s->cartridge_info.shard_bytes           = (int64_t)lc.map_bytes;
    s->cartridge_info.has_shared_down_delta = lc.has_shared_down_delta;
    s->cartridge_info.last_mount_ms         = mount_ms;

    q4c1_loaded_cartridge_close(&lc);
    qwen4_session_reset_dropped_route_telemetry(s);
    q4_icb_invalidate(s);
    ps_zero_slot_kv_and_act(s);
    for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&s->snaps[i]);
    qwen4_session_reset(s);
    return 0;
}

void qwen4_session_sync_cartridge_slot(Qwen4Session *slot, const Qwen4Session *primary) {
    if (!slot || !primary || slot == primary) return;
    q4_icb_invalidate(slot);
    for (int il = 0; il < QWEN4_MAX_LAYERS; il++) {
        slot->layers[il].q4c1_down_shexp_fused = primary->layers[il].q4c1_down_shexp_fused;
    }
    slot->q4c1_slab_buf     = primary->q4c1_slab_buf;
    slot->q4c1_slab_cap     = primary->q4c1_slab_cap;
    slot->q4c1_shexp_buf    = primary->q4c1_shexp_buf;
    slot->q4c1_offsets_buf  = primary->q4c1_offsets_buf;
    slot->q4c1_widths_buf   = primary->q4c1_widths_buf;
    slot->q4c1_dropped_buf  = primary->q4c1_dropped_buf;
    slot->q4c1_drop_scr_buf = primary->q4c1_drop_scr_buf;
    slot->q4c1_quant_type   = primary->q4c1_quant_type;
    slot->q4c1_row_bytes    = primary->q4c1_row_bytes;
    slot->q4c1_padded_channels = primary->q4c1_padded_channels;
    memcpy(slot->q4c1_layer_slot_start,   primary->q4c1_layer_slot_start,   sizeof(slot->q4c1_layer_slot_start));
    memcpy(slot->q4c1_layer_padded_slots, primary->q4c1_layer_padded_slots, sizeof(slot->q4c1_layer_padded_slots));
    memcpy(slot->q4c1_layer_max_width,    primary->q4c1_layer_max_width,    sizeof(slot->q4c1_layer_max_width));
    slot->cartridge_active  = primary->cartridge_active;
    slot->cartridge_info    = primary->cartridge_info;
    qwen4_session_reset_dropped_route_telemetry(slot);
    ps_zero_slot_kv_and_act(slot);
    for (int i = 0; i < QWEN4_MAX_SNAPS; i++) free_snap(&slot->snaps[i]);
    qwen4_session_reset(slot);
}

const char *qwen4_session_active_cartridge_id(const Qwen4Session *s) {
    return (s && s->cartridge_active && s->cartridge_info.cartridge_id[0]) ? s->cartridge_info.cartridge_id : NULL;
}

const char *qwen4_session_active_cartridge_path(const Qwen4Session *s) {
    return (s && s->cartridge_active && s->cartridge_info.cartridge_path[0]) ? s->cartridge_info.cartridge_path : NULL;
}

int qwen4_session_cartridge_info(const Qwen4Session *s, Qwen4CartridgeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!s || !s->cartridge_active) return 0;
    *out = s->cartridge_info;
    return 1;
}

void qwen4_set_moe_harvest_cb(Qwen4Session *s, Qwen4MoeHarvestFn fn, void *ctx) {
    if (!s) return;
    s->moe_harvest_cb  = fn;
    s->moe_harvest_ctx = fn ? ctx : NULL;
}

void qwen4_session_reset_dropped_route_telemetry(Qwen4Session *s) {
    if (!s) return;
    s->q4c1_drop_in_decode    = 0;
    s->q4c1_drop_prefill_cols = 0;
    s->q4c1_drop_decode_cols  = 0;
}

void qwen4_session_begin_dropped_route_phase(Qwen4Session *s, int is_decode_phase) {
    if (!s) return;
    s->q4c1_drop_in_decode = is_decode_phase ? 1 : 0;
}

void qwen4_session_get_dropped_route_telemetry(Qwen4Session *s, Qwen4DroppedRouteTelemetry *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!s || !s->cartridge_active) return;
    if (!s->q4c1_dropped_buf || (s->q4c1_drop_prefill_cols <= 0 && s->q4c1_drop_decode_cols <= 0)) {
        out->active = 1;
        return;
    }
    const float *h_drop = (const float *)pm_contents(s->q4c1_dropped_buf);
    q4c1_compute_dropped_stats(h_drop, (int)s->gguf.hp.n_layer, Q4C1_DROP_STRIDE,
                               s->q4c1_drop_prefill_cols, s->q4c1_drop_decode_cols, out);
}

/* ---- RC-09 Metal 4 Megagraph, WY GDN, 512-Bit MoE Dedup & Scaffold/N-gram Exports ---- */

uint64_t qwen4_metal_icb_exec_count(const Qwen4Session *s) {
    return s ? s->icb_exec_count : 0;
}

int qwen4_metal_ngram_propose(Qwen4Session *s, int32_t current_token,
                              int max_k, int require_unique,
                              int32_t *out_draft, int *out_matched_n) {
    if (!s) return 0;
    return q4_ng_propose_session(s, s->pos, current_token, max_k, require_unique, out_draft, out_matched_n);
}

static int q4_metal_plan_xml_skip_tokens(const Qwen4StreamParser *sp,
                                         const Qwen4Tokenizer *tok,
                                         const char *tools_json,
                                         size_t tools_len,
                                         int parallel_tool_calls,
                                         const int32_t *gen_ids,
                                         int n_gen,
                                         int32_t *out_inj,
                                         int max_inj) {
    if (!sp || !tok || !tools_json || tools_len == 0 || sp->phase != 3 || sp->utf8.pending_len != 0) return 0;

    size_t jcap = (tools_len + sp->acc_len) / 2u + 256u;
    coax_t_JvNode *jnodes = (coax_t_JvNode *)malloc(jcap * sizeof(coax_t_JvNode));
    if (!jnodes) return 0;

    coax_t_Q4ParseState cst = {
        sp->phase, sp->cursor, sp->content_base, sp->emitted_calls,
        sp->incomplete != 0, sp->no_tools != 0
    };
    coax_v_t_Q4ParseState vst = { &cst, 1 };
    coax_string c_acc = { sp->acc ? sp->acc : "", (int64_t)sp->acc_len };
    coax_string c_tools = { tools_json, (int64_t)tools_len };
    coax_v_t_JvNode vjn = { jnodes, (int64_t)jcap };
    uint8_t plan_buf[512];
    coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };

    int64_t plen = q4_xml_skip_plan(vst, c_acc, c_tools, vjn, vout);
    free(jnodes);
    if (plen <= 0) return 0;

    size_t plan_n = (size_t)plen;
    const char *plan_s = (const char *)plan_buf;
    if (parallel_tool_calls && plan_n >= 10u && memcmp(plan_s + plan_n - 10u, "<|im_end|>", 10u) == 0) {
        plan_n -= 10u;
    }
    if (plan_n > 0 && plan_s[plan_n - 1u] == '=') {
        plan_n -= 1u;
    }
    if (plan_n == 0) return 0;

    if (n_gen >= 1 && gen_ids[n_gen - 1] == QWEN4_TOK_TOOL_CALL_OPEN) {
        size_t n_sub = 0;
        int32_t *sub = NULL;
        if (qwen4_tokenize_segment_alloc(tok, plan_s, plan_n, 0, &sub, &n_sub) != QWEN4_OK || !sub) {
            free(sub);
            return 0;
        }
        int cnt = ((int)n_sub <= max_inj) ? (int)n_sub : 0;
        if (cnt > 0) memcpy(out_inj, sub, (size_t)cnt * sizeof(int32_t));
        free(sub);
        return cnt;
    }

    int tc_tok_idx = -1;
    for (int i = n_gen - 1; i >= 0; i--) {
        if (gen_ids[i] == QWEN4_TOK_TOOL_CALL_OPEN) { tc_tok_idx = i; break; }
        if (gen_ids[i] == QWEN4_TOK_TOOL_CALL_CLOSE) break;
    }
    if (tc_tok_idx < 0 || tc_tok_idx + 1 >= n_gen || gen_ids[tc_tok_idx + 1] != 198) return 0;
    int body_tok_start = tc_tok_idx + 2;
    int emitted_body_toks = n_gen - body_tok_start;

    const char *acc_s = sp->acc ? sp->acc : "";
    size_t body_byte_off = sp->acc_len;
    const char *tc_tag = "<tool_call>\n";
    for (size_t pos = sp->acc_len; pos >= 12u; pos--) {
        if (memcmp(acc_s + pos - 12u, tc_tag, 12u) == 0) {
            body_byte_off = pos;
            break;
        }
        if (pos == 12u) break;
    }
    if (body_byte_off > sp->acc_len) return 0;

    int32_t tail_specials[2];
    int n_tail_spec = 0;
    size_t xml_part_n = plan_n;
    if (xml_part_n >= 22u && memcmp(plan_s + xml_part_n - 22u, "</tool_call><|im_end|>", 22u) == 0) {
        xml_part_n -= 22u;
        tail_specials[n_tail_spec++] = QWEN4_TOK_TOOL_CALL_CLOSE;
        tail_specials[n_tail_spec++] = QWEN4_TOK_IM_END;
    } else if (xml_part_n >= 12u && memcmp(plan_s + xml_part_n - 12u, "</tool_call>", 12u) == 0) {
        xml_part_n -= 12u;
        tail_specials[n_tail_spec++] = QWEN4_TOK_TOOL_CALL_CLOSE;
    }

    size_t cur_body_n = sp->acc_len - body_byte_off;
    size_t comb_n = cur_body_n + xml_part_n;
    char *comb = (char *)malloc(comb_n + 1u);
    if (!comb) return 0;
    if (cur_body_n > 0) memcpy(comb, acc_s + body_byte_off, cur_body_n);
    if (xml_part_n > 0) memcpy(comb + cur_body_n, plan_s, xml_part_n);
    comb[comb_n] = '\0';

    int32_t *canon_ids = NULL;
    size_t n_canon = 0;
    int trc = qwen4_tokenize_segment_alloc(tok, comb, comb_n, 0, &canon_ids, &n_canon);
    free(comb);
    if (trc != QWEN4_OK || !canon_ids) {
        free(canon_ids);
        return 0;
    }

    int ok_prefix = ((int)n_canon >= emitted_body_toks);
    if (ok_prefix && emitted_body_toks > 0) {
        if (memcmp(canon_ids, gen_ids + body_tok_start, (size_t)emitted_body_toks * sizeof(int32_t)) != 0) {
            ok_prefix = 0;
        }
    }
    int n_body_add = ok_prefix ? ((int)n_canon - emitted_body_toks) : 0;
    int total_add = n_body_add + n_tail_spec;
    if (!ok_prefix || total_add <= 0 || total_add > max_inj) {
        free(canon_ids);
        return 0;
    }
    if (n_body_add > 0) {
        memcpy(out_inj, canon_ids + emitted_body_toks, (size_t)n_body_add * sizeof(int32_t));
    }
    for (int s = 0; s < n_tail_spec; s++) out_inj[n_body_add + s] = tail_specials[s];
    free(canon_ids);
    return total_add;
}

int qwen4_metal_plan_scaffold_tokens(const Qwen4StreamParser *sp,
                                     const Qwen4Tokenizer *tok,
                                     const char *tools_json,
                                     size_t tools_len,
                                     int parallel_tool_calls,
                                     int exec_vm_en,
                                     const int32_t *gen_ids,
                                     int n_gen,
                                     int32_t *out_inj,
                                     int max_inj) {
    if (!sp || !tok || !out_inj || max_inj <= 0 || sp->utf8.pending_len != 0) return 0;
    if (tools_json && tools_len > 0 && sp->phase == 3) {
        int n_xml = q4_metal_plan_xml_skip_tokens(sp, tok, tools_json, tools_len,
                                                  parallel_tool_calls, gen_ids, n_gen,
                                                  out_inj, max_inj);
        if (n_xml > 0) return n_xml;

        size_t jcap = (tools_len + sp->acc_len) / 2u + 256u;
        coax_t_JvNode *jnodes = (coax_t_JvNode *)malloc(jcap * sizeof(coax_t_JvNode));
        if (jnodes) {
            coax_string c_acc = { sp->acc ? sp->acc : "", (int64_t)sp->acc_len };
            coax_string c_tools = { tools_json, (int64_t)tools_len };
            coax_v_t_JvNode vjn = { jnodes, (int64_t)jcap };
            uint8_t plan_buf[512];
            coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };
            int64_t jlen = q4_json_tool_skip_plan(c_acc, c_tools, vjn, vout);
            free(jnodes);
            if (jlen > 0 && (size_t)jlen <= sizeof(plan_buf)) {
                size_t n_sub = 0;
                int32_t *sub = NULL;
                if (qwen4_tokenize_segment_alloc(tok, (const char *)plan_buf, (size_t)jlen, 0, &sub, &n_sub) == QWEN4_OK &&
                    sub && n_sub > 0 && (int)n_sub <= max_inj) {
                    memcpy(out_inj, sub, n_sub * sizeof(int32_t));
                    free(sub);
                    return (int)n_sub;
                }
                free(sub);
            }
        }
    }
    if (exec_vm_en && sp->acc && sp->acc_len > 0) {
        coax_string c_acc = { sp->acc, (int64_t)sp->acc_len };
        uint8_t plan_buf[128];
        coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };
        int64_t elen = q4_exec_xml_skip_plan(c_acc, vout);
        if (elen > 0 && (size_t)elen <= sizeof(plan_buf)) {
            size_t n_sub = 0;
            int32_t *sub = NULL;
            if (qwen4_tokenize_segment_alloc(tok, (const char *)plan_buf, (size_t)elen, 0, &sub, &n_sub) == QWEN4_OK &&
                sub && n_sub > 0 && (int)n_sub <= max_inj) {
                memcpy(out_inj, sub, n_sub * sizeof(int32_t));
                free(sub);
                return (int)n_sub;
            }
            free(sub);
        }
    }
    return 0;
}

int qwen4_metal_rc09_test_wy_gdn(const char *kernel_path,
                                 int n_tok,
                                 int use_bf16,
                                 float *out_max_err_vs_wy,
                                 float *out_max_err_vs_seq,
                                 float *out_state_err_vs_seq,
                                 char *err,
                                 size_t err_bytes) {
    if (!kernel_path || n_tok <= 0 || n_tok > 256) {
        set_err_str(err, err_bytes, "invalid WY GDN test args");
        return -1;
    }
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err_str(err, err_bytes, "pm_open failed: %s", pm_log());
        return -1;
    }
    size_t klen = 0;
    char *ksrc = read_text_file(kernel_path, &klen, err, err_bytes);
    if (!ksrc) return -1;
    PmModule mod = NULL;
    double cs = 0.0;
    PmStatus st = pm_compile_fast(ksrc, klen, "qwen4-kernels", &mod, &cs);
    free(ksrc);
    if (st != PM_OK) {
        set_err_str(err, err_bytes, "pm_compile_fast failed: %s", pm_log());
        return -1;
    }
    const int f16_mma = (use_bf16 == 2) ? 1 : 0;
    const int bf16_st = (use_bf16 != 0) ? 1 : 0;
    PmKernel k_prep = NULL, k_scan = NULL;
    const char *knames[2] = {
        f16_mma ? "q4k_gdn_wy_prep64_f16_mma" : "q4k_gdn_wy_prep64_mma",
        f16_mma ? "q4k_gdn_wy_scan64_f16_mma" : "q4k_gdn_wy_scan64_mma"
    };
    PmKernel kout[2] = { NULL, NULL };
    if (pm_kernels_batch(mod, knames, 2, kout) != PM_OK) {
        pm_unload(mod);
        set_err_str(err, err_bytes, "pm_kernels_batch failed: %s", pm_log());
        return -1;
    }
    k_prep = kout[0];
    k_scan = kout[1];

    const int n_kh = 4, n_vh = 8, hd = 128;
    const int qk_dim = n_kh * hd;
    const int v_dim  = n_vh * hd;
    const int state_cnt = n_vh * hd * hd;
    const int n_chunks = (n_tok + 63) / 64;
    const int64_t t_pad = (int64_t)n_chunks * 64;
    const int64_t wy_w_cnt = (int64_t)n_chunks * n_vh * 64 * hd;
    const int64_t wy_u_cnt = (int64_t)n_chunks * n_vh * 64 * hd;
    const int64_t wy_m_cnt = (int64_t)n_chunks * n_vh * 4096;
    const int64_t wy_g_cnt = (int64_t)n_chunks * n_vh * 65;

    PmBuffer b_q = NULL, b_k = NULL, b_v = NULL, b_g = NULL, b_bt = NULL;
    PmBuffer b_st = NULL, b_st16 = NULL, b_out = NULL, b_wy = NULL, b_dum = NULL;
    int rc = -1;
    size_t wy_bytes = (size_t)(wy_w_cnt + wy_u_cnt + wy_m_cnt + wy_g_cnt) * sizeof(float);
    if (pm_alloc((size_t)n_tok * qk_dim * 4u, &b_q) != PM_OK ||
        pm_alloc((size_t)n_tok * qk_dim * 4u, &b_k) != PM_OK ||
        pm_alloc((size_t)n_tok * v_dim * 4u,  &b_v) != PM_OK ||
        pm_alloc((size_t)n_tok * n_vh * 4u,   &b_g) != PM_OK ||
        pm_alloc((size_t)n_tok * n_vh * 4u,   &b_bt) != PM_OK ||
        pm_alloc((size_t)state_cnt * 4u,      &b_st) != PM_OK ||
        pm_alloc((size_t)state_cnt * 2u,      &b_st16) != PM_OK ||
        pm_alloc((size_t)n_tok * v_dim * 4u,  &b_out) != PM_OK ||
        pm_alloc(wy_bytes,                    &b_wy) != PM_OK ||
        pm_alloc(256u,                        &b_dum) != PM_OK) {
        set_err_str(err, err_bytes, "WY GDN test buffer alloc failed");
        goto cleanup;
    }

    float *hq  = (float *)pm_contents(b_q);
    float *hk  = (float *)pm_contents(b_k);
    float *hv  = (float *)pm_contents(b_v);
    float *hg  = (float *)pm_contents(b_g);
    float *hbt = (float *)pm_contents(b_bt);
    float *hst = (float *)pm_contents(b_st);
    uint16_t *hst16 = (uint16_t *)pm_contents(b_st16);

    uint32_t rng = 0x243f6a88u ^ (uint32_t)(n_tok * 131 + use_bf16 * 17);
    #define WY_RND() (rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, ((float)(int)(rng & 2047u) - 1024.0f) / 1024.0f)
    for (int t = 0; t < n_tok; t++) {
        for (int h = 0; h < n_kh; h++) {
            float sq_q = 1e-6f, sq_k = 1e-6f;
            for (int d = 0; d < hd; d++) {
                float qv = WY_RND(), kv = WY_RND();
                hq[(t * n_kh + h) * hd + d] = qv;
                hk[(t * n_kh + h) * hd + d] = kv;
                sq_q += qv * qv;
                sq_k += kv * kv;
            }
            float inv_q = 1.0f / sqrtf(sq_q), inv_k = 1.0f / sqrtf(sq_k);
            for (int d = 0; d < hd; d++) {
                hq[(t * n_kh + h) * hd + d] *= inv_q;
                hk[(t * n_kh + h) * hd + d] *= inv_k;
            }
        }
        for (int i = 0; i < v_dim; i++) hv[t * v_dim + i] = 0.5f * WY_RND();
        for (int h = 0; h < n_vh; h++) {
            hg[t * n_vh + h]  = -0.02f - 0.35f * (0.5f * (WY_RND() + 1.0f));
            hbt[t * n_vh + h] = 0.05f + 0.90f * (0.5f * (WY_RND() + 1.0f));
        }
    }
    for (int i = 0; i < state_cnt; i++) {
        float sv = 0.25f * WY_RND();
        if (bf16_st) sv = q4_gdn_wy_round_bf16(sv);
        hst[i] = sv;
        hst16[i] = q4_df_f32_to_bf16(sv);
    }
    #undef WY_RND

    float *st_wy  = (float *)malloc((size_t)state_cnt * sizeof(float));
    float *st_seq = (float *)malloc((size_t)state_cnt * sizeof(float));
    float *out_wy = (float *)malloc((size_t)n_tok * v_dim * sizeof(float));
    float *out_seq = (float *)malloc((size_t)n_tok * v_dim * sizeof(float));
    coax_t_Q4DeltaWyShape sh = { n_kh, n_vh, hd, true };
    int64_t wcnt = q4_gdn_wy64_work_count(sh, n_tok);
    if (wcnt < hd * 4) wcnt = hd * 4;
    float *work = (float *)calloc((size_t)wcnt, sizeof(float));
    if (!st_wy || !st_seq || !out_wy || !out_seq || !work) {
        free(st_wy); free(st_seq); free(out_wy); free(out_seq); free(work);
        set_err_str(err, err_bytes, "WY GDN host oracle alloc failed");
        goto cleanup;
    }
    memcpy(st_wy, hst, (size_t)state_cnt * sizeof(float));
    memcpy(st_seq, hst, (size_t)state_cnt * sizeof(float));

    coax_rv_f32 vq  = { hq,  (int64_t)n_tok * qk_dim };
    coax_rv_f32 vk  = { hk,  (int64_t)n_tok * qk_dim };
    coax_rv_f32 vv  = { hv,  (int64_t)n_tok * v_dim };
    coax_rv_f32 vg  = { hg,  (int64_t)n_tok * n_vh };
    coax_rv_f32 vbt = { hbt, (int64_t)n_tok * n_vh };
    coax_v_f32 vst_wy  = { st_wy,  state_cnt };
    coax_v_f32 vst_seq = { st_seq, state_cnt };
    coax_v_f32 vout_wy  = { out_wy,  (int64_t)n_tok * v_dim };
    coax_v_f32 vout_seq = { out_seq, (int64_t)n_tok * v_dim };
    coax_v_f32 vwork    = { work, wcnt };

    coax_t_Q4DeltaResult r_wy  = q4_gdn_wy64_scan(sh, n_tok, bf16_st != 0, vq, vk, vv, vg, vbt, vst_wy, vout_wy, vwork, false);
    coax_t_Q4DeltaResult r_seq = q4_deltanet_step_scan(sh, n_tok, vq, vk, vv, vg, vbt, vst_seq, vout_seq, vwork, false);
    if (r_wy.status != COAX_Q4DeltaStatus_ok || r_seq.status != COAX_Q4DeltaStatus_ok) {
        free(st_wy); free(st_seq); free(out_wy); free(out_seq); free(work);
        set_err_str(err, err_bytes, "Coax WY/seq GDN oracle returned error");
        goto cleanup;
    }

    pm_commit_residency();
    PmBatch b = NULL;
    if (pm_begin(&b) != PM_OK) {
        free(st_wy); free(st_seq); free(out_wy); free(out_seq); free(work);
        set_err_str(err, err_bytes, "pm_begin WY GDN failed");
        goto cleanup;
    }
    const int64_t u_off = wy_w_cnt * 4;
    const int64_t m_off = (wy_w_cnt + wy_u_cnt) * 4;
    const int64_t g_off = (wy_w_cnt + wy_u_cnt + wy_m_cnt) * 4;
    (void)t_pad;
    PmArg ap[23] = {
        arg_i(n_tok), arg_i(n_kh), arg_i(n_vh), arg_i(1), arg_i(1), arg_i(bf16_st),
        arg_i(qk_dim), arg_i(0), arg_i(v_dim), arg_i(0), arg_i(n_vh), arg_i(1),
        arg_v32(b_q, 0, (int64_t)n_tok * qk_dim),
        arg_v32(b_k, 0, (int64_t)n_tok * qk_dim),
        arg_v32(b_v, 0, (int64_t)n_tok * v_dim),
        arg_v32(b_g, 0, (int64_t)n_tok * n_vh),
        arg_v32(b_bt, 0, (int64_t)n_tok * n_vh),
        arg_v32(b_dum, 0, 32),
        arg_v32(b_dum, 0, 32),
        arg_v32(b_wy, 0, wy_w_cnt),
        arg_v32(b_wy, u_off, wy_u_cnt),
        arg_v32(b_wy, m_off, wy_m_cnt),
        arg_v32(b_wy, g_off, wy_g_cnt)
    };
    st = pm_launch(b, k_prep, (int64_t)n_chunks * n_vh, 128, 128, ap, 23);
    if (st == PM_OK) pm_barrier(b);
    if (st == PM_OK) {
        PmArg as[17] = {
            arg_i(n_tok), arg_i(n_kh), arg_i(n_vh), arg_i(1),
            arg_i(bf16_st), arg_i(bf16_st),
            arg_i(qk_dim), arg_i(0),
            arg_v32(b_q, 0, (int64_t)n_tok * qk_dim),
            arg_v32(b_k, 0, (int64_t)n_tok * qk_dim),
            arg_v32(b_wy, 0, wy_w_cnt),
            arg_v32(b_wy, u_off, wy_u_cnt),
            arg_v32(b_wy, m_off, wy_m_cnt),
            arg_v32(b_wy, g_off, wy_g_cnt),
            arg_v16(bf16_st ? b_st16 : b_dum, 0, bf16_st ? state_cnt : 4),
            arg_v32(bf16_st ? b_dum  : b_st,  0, bf16_st ? 4 : state_cnt),
            arg_v32(b_out, 0, (int64_t)n_tok * v_dim)
        };
        st = pm_launch(b, k_scan, (int64_t)n_vh * 4, 128, 128, as, 17);
    }
    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        free(st_wy); free(st_seq); free(out_wy); free(out_seq); free(work);
        set_err_str(err, err_bytes, "WY GDN Metal launch failed: %s", pm_log());
        goto cleanup;
    }

    const float *hout = (const float *)pm_contents(b_out);
    float e_wy = 0.0f, e_seq = 0.0f, e_st = 0.0f;
    for (int i = 0; i < n_tok * v_dim; i++) {
        float d1 = fabsf(hout[i] - out_wy[i]);
        float d2 = fabsf(hout[i] - out_seq[i]);
        if (d1 > e_wy)  e_wy  = d1;
        if (d2 > e_seq) e_seq = d2;
    }
    for (int i = 0; i < state_cnt; i++) {
        float gs_v = use_bf16 ? q4_df_bf16_to_f32(hst16[i]) : hst[i];
        float ds = fabsf(gs_v - st_seq[i]);
        if (ds > e_st) e_st = ds;
    }
    if (out_max_err_vs_wy)    *out_max_err_vs_wy    = e_wy;
    if (out_max_err_vs_seq)   *out_max_err_vs_seq   = e_seq;
    if (out_state_err_vs_seq) *out_state_err_vs_seq = e_st;
    free(st_wy); free(st_seq); free(out_wy); free(out_seq); free(work);
    rc = 0;

cleanup:
    if (b_q) pm_free(b_q);
    if (b_k) pm_free(b_k);
    if (b_v) pm_free(b_v);
    if (b_g) pm_free(b_g);
    if (b_bt) pm_free(b_bt);
    if (b_st) pm_free(b_st);
    if (b_st16) pm_free(b_st16);
    if (b_out) pm_free(b_out);
    if (b_wy) pm_free(b_wy);
    if (b_dum) pm_free(b_dum);
    if (k_prep) pm_kernel_free(k_prep);
    if (k_scan) pm_kernel_free(k_scan);
    if (mod) pm_unload(mod);
    return rc;
}

int qwen4_metal_rc09_test_moe_dedup_512(const char *kernel_path,
                                        int n_tok,
                                        int num_experts,
                                        const int32_t *route_ids,
                                        char *err,
                                        size_t err_bytes) {
    if (!kernel_path || !route_ids || n_tok < 1 || n_tok > 8 || num_experts < 8 || num_experts > 512) {
        set_err_str(err, err_bytes, "invalid MoE dedup 512 test args");
        return -1;
    }
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err_str(err, err_bytes, "pm_open failed: %s", pm_log());
        return -1;
    }
    size_t klen = 0;
    char *ksrc = read_text_file(kernel_path, &klen, err, err_bytes);
    if (!ksrc) return -1;
    PmModule mod = NULL;
    double cs = 0.0;
    PmStatus st = pm_compile_fast(ksrc, klen, "qwen4-kernels", &mod, &cs);
    free(ksrc);
    if (st != PM_OK) {
        set_err_str(err, err_bytes, "pm_compile_fast failed: %s", pm_log());
        return -1;
    }
    PmKernel k_dd = NULL;
    if (pm_kernel(mod, "q4k_dflash_moe_dedup_512", &k_dd) != PM_OK) {
        pm_unload(mod);
        set_err_str(err, err_bytes, "pm_kernel q4k_dflash_moe_dedup_512 failed: %s", pm_log());
        return -1;
    }

    int32_t rcopy[64] = {0};
    for (int i = 0; i < n_tok * 8; i++) rcopy[i] = route_ids[i];
    coax_v_s32 vr = { rcopy, n_tok * 8 };
    coax_t_Q4DFlashMoeDedupPlan oracle = q4_dflash_moe_dedup_512(n_tok, 8, num_experts, vr);
    if (oracle.status != 0) {
        pm_kernel_free(k_dd);
        pm_unload(mod);
        set_err_str(err, err_bytes, "q4_dflash_moe_dedup_512 oracle failed");
        return -1;
    }

    PmBuffer b_rids = NULL, b_dd = NULL, b_gt = NULL, b_ss = NULL, b_ae = NULL, b_ind = NULL, b_dum = NULL;
    int rc = -1;
    if (pm_alloc(64u * 4u, &b_rids) != PM_OK ||
        pm_alloc(280u * 4u, &b_dd)  != PM_OK ||
        pm_alloc(64u * 4u, &b_gt)   != PM_OK ||
        pm_alloc(64u * 4u, &b_ss)   != PM_OK ||
        pm_alloc(512u * 4u, &b_ae)  != PM_OK ||
        pm_alloc(16u * 4u, &b_ind)  != PM_OK ||
        pm_alloc(4096u * 4u, &b_dum) != PM_OK) {
        set_err_str(err, err_bytes, "MoE dedup buffer alloc failed");
        goto cleanup_dd;
    }
    memcpy(pm_contents(b_rids), rcopy, (size_t)n_tok * 8u * sizeof(int32_t));
    pm_commit_residency();

    PmBatch b = NULL;
    if (pm_begin(&b) != PM_OK) goto cleanup_dd;
    PmArg add[22] = {
        arg_i(n_tok), arg_i(8), arg_i(num_experts), arg_i(num_experts + 1), arg_i(8),
        arg_i(16), arg_i(128), arg_i(0), arg_f(1.0f),
        arg_v32(b_dum, 0, (int64_t)n_tok * (num_experts + 1)),
        arg_v32(b_rids, 0, n_tok * 8),
        arg_v32(b_dum, 0, n_tok * 8),
        arg_v32(b_dum, 0, n_tok),
        arg_v32(b_dd, 0, 16),
        arg_v32(b_dd, 16 * 4, 64),
        arg_v32(b_dd, 80 * 4, 65),
        arg_v32(b_dd, 148 * 4, 64),
        arg_v32(b_dd, 212 * 4, 64),
        arg_v32(b_gt, 0, n_tok * 8),
        arg_v32(b_ss, 0, n_tok * 8),
        arg_v32(b_ae, 0, 512),
        arg_v32(b_ind, 0, 12)
    };
    st = pm_launch(b, k_dd, 1, 256, 256, add, 22);
    double gs = 0.0;
    if (st != PM_OK || pm_wait(b, &gs) != PM_OK) {
        if (b && st != PM_OK) pm_abort(b);
        set_err_str(err, err_bytes, "MoE dedup Metal launch failed: %s", pm_log());
        goto cleanup_dd;
    }

    const uint32_t *dd  = (const uint32_t *)pm_contents(b_dd);
    const uint32_t *gt  = (const uint32_t *)pm_contents(b_gt);
    const uint32_t *ss  = (const uint32_t *)pm_contents(b_ss);
    const uint32_t *ind = (const uint32_t *)pm_contents(b_ind);
    const uint32_t *g_mask = dd + 0;
    const int32_t  *g_uids = (const int32_t *)(dd + 16);
    const int32_t  *g_offs = (const int32_t *)(dd + 80);
    const int32_t  *g_cnts = (const int32_t *)(dd + 148);
    const uint32_t *g_tmsk = dd + 212;

    if ((int64_t)ind[6] != oracle.unique_experts || (int64_t)ind[7] != oracle.max_expert_fanout) {
        set_err_str(err, err_bytes, "unique_experts/fanout mismatch: gpu=(%u,%u) oracle=(%lld,%lld)",
                    ind[6], ind[7], (long long)oracle.unique_experts, (long long)oracle.max_expert_fanout);
        goto cleanup_dd;
    }
    for (int w = 0; w < 16; w++) {
        if (g_mask[w] != oracle.expert_mask.e[w]) {
            set_err_str(err, err_bytes, "expert_mask[%d] mismatch: 0x%x vs 0x%x", w, g_mask[w], oracle.expert_mask.e[w]);
            goto cleanup_dd;
        }
    }
    int nu = (int)oracle.unique_experts;
    for (int u = 0; u < nu; u++) {
        if (g_uids[u] != oracle.unique_expert_ids.e[u] ||
            g_offs[u] != oracle.expert_offsets.e[u] ||
            g_cnts[u] != oracle.expert_counts.e[u] ||
            g_tmsk[u] != (uint32_t)oracle.expert_tok_mask.e[u]) {
            set_err_str(err, err_bytes, "unique[%d] mismatch", u);
            goto cleanup_dd;
        }
    }
    if (g_offs[nu] != oracle.expert_offsets.e[nu]) {
        set_err_str(err, err_bytes, "final offset mismatch: %d vs %d", g_offs[nu], oracle.expert_offsets.e[nu]);
        goto cleanup_dd;
    }
    for (int i = 0; i < n_tok * 8; i++) {
        if ((int32_t)gt[i] != oracle.gather_tok.e[i] || (int32_t)ss[i] != oracle.scatter_slot.e[i]) {
            set_err_str(err, err_bytes, "gather/scatter[%d] mismatch", i);
            goto cleanup_dd;
        }
    }
    rc = 0;

cleanup_dd:
    if (b_rids) pm_free(b_rids);
    if (b_dd) pm_free(b_dd);
    if (b_gt) pm_free(b_gt);
    if (b_ss) pm_free(b_ss);
    if (b_ae) pm_free(b_ae);
    if (b_ind) pm_free(b_ind);
    if (b_dum) pm_free(b_dum);
    if (k_dd) pm_kernel_free(k_dd);
    if (mod) pm_unload(mod);
    return rc;
}

void qwen4_metal_trunk_quant_stats(const Qwen4Session *s,
                                   int *out_q4s4_tensors,
                                   int *out_q8s4_tensors,
                                   int64_t *out_trunk_bytes) {
    if (out_q4s4_tensors) *out_q4s4_tensors = s ? s->trunk_q4s4_cnt : 0;
    if (out_q8s4_tensors) *out_q8s4_tensors = s ? s->trunk_q8s4_cnt : 0;
    if (out_trunk_bytes)  *out_trunk_bytes  = s ? s->trunk_active_bytes : 0;
}

int qwen4_metal_prefill_chunk(const Qwen4Session *s) {
    return s ? s->prefill_chunk : 0;
}

/* ---- AC-01 (`psionic#1275`) exported runtime state & adversarial M5 `tf32 -> f16` test harness ---- */
int qwen4_metal_ac01_verify_mm_mode(const Qwen4Session *s) {
    return s ? s->use_m4_verify_mm : -1;
}

int qwen4_metal_ac01_m5_mode(const Qwen4Session *s) {
    return s ? s->m5_mode : -1;
}

int qwen4_metal_ac01_tensorops_ok(const Qwen4Session *s) {
    return s ? s->m5_tensorops_ok : -1;
}

int qwen4_metal_ac01_selftest_failed(const Qwen4Session *s) {
    return s ? s->m5_selftest_failed : -1;
}

int qwen4_metal_ac01_run_selftest(int force_rerun, int *out_supported, int *out_skipped,
                                  int *out_verified, int *out_fault_injected,
                                  double *out_exec_ms, double *out_gpu_ms,
                                  size_t *out_scratch_bytes, char *out_log, size_t out_log_cap) {
    PmM5SelfTestReport rep;
    PmStatus st = pm_m5_tensorops_selftest(&rep, force_rerun);
    if (out_supported)      *out_supported      = rep.supported;
    if (out_skipped)        *out_skipped        = rep.skipped;
    if (out_verified)       *out_verified       = rep.verified;
    if (out_fault_injected) *out_fault_injected = rep.fault_injected;
    if (out_exec_ms)        *out_exec_ms        = rep.exec_ms;
    if (out_gpu_ms)         *out_gpu_ms         = rep.gpu_ms;
    if (out_scratch_bytes)  *out_scratch_bytes  = rep.scratch_bytes;
    if (out_log && out_log_cap > 0) {
        snprintf(out_log, out_log_cap, "%s", rep.verified ? rep.detail : pm_log());
    }
    return (st == PM_OK) ? 0 : -1;
}

static uint16_t ac01_f32_to_f16(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16u) & 0x8000u;
    int fexp = (int)((b >> 23u) & 255u);
    uint32_t fmant = b & 0x7FFFFFu;
    if (fexp == 255) return (uint16_t)(sign | (fmant ? 0x7E00u : 0x7C00u));
    int hexp = fexp - 112;
    if (hexp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        uint32_t full = 0x800000u | fmant;
        uint32_t sh = (uint32_t)(14 - hexp);
        uint32_t q = full >> sh;
        uint32_t rem = full & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1u);
        uint32_t inc = (rem > hw || (rem == hw && (q & 1u) != 0u)) ? 1u : 0u;
        return (uint16_t)(sign | (q + inc));
    }
    uint32_t hm = fmant >> 13u, rem = fmant & 0x1FFFu;
    uint32_t inc = (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) ? 1u : 0u;
    return (uint16_t)(sign | (((uint32_t)hexp << 10u) + hm + inc));
}

static float ac01_f16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h, sign = (u & 0x8000u) << 16u, hexp = (u >> 10u) & 31u, hmant = u & 0x3FFu, fb = 0;
    if (hexp == 0u) {
        if (!hmant) fb = sign;
        else { int hb = 31 - __builtin_clz(hmant); uint32_t sh = (uint32_t)(10 - hb); fb = sign | ((uint32_t)(103 + hb) << 23u) | (((hmant << sh) & 0x3FFu) << 13u); }
    } else if (hexp == 31u) fb = sign | (hmant ? 0x7FC00000u : 0x7F800000u);
    else fb = sign | ((hexp + 112u) << 23u) | (hmant << 13u);
    float out = 0.0f; memcpy(&out, &fb, 4); return out;
}

static float ac01_u32_f(uint32_t u) { float f = 0.0f; memcpy(&f, &u, 4); return f; }
static uint32_t ac01_f_u32(float f) { uint32_t u = 0; memcpy(&u, &f, 4); return u; }

int qwen4_metal_ac01_test_adversarial_mm(int *out_cases, char *err, size_t err_bytes) {
    PmM5SelfTestReport rep;
    if (pm_m5_tensorops_selftest(&rep, 0) != PM_OK) {
        set_err_str(err, err_bytes, "pm_m5_tensorops_selftest failed: %s", pm_log());
        return -1;
    }
    if (rep.skipped) {
        if (out_cases) *out_cases = 0;
        return 0;
    }
    if (!rep.verified) {
        set_err_str(err, err_bytes, "M5 TensorOps not verified: %s", pm_log());
        return -1;
    }

    /* Test M = 148 tokens (spans NB=128/64/32/16 tiles + partial tail:
       - Rows 0..127 (Tile 0): pure exact rows (0.0/-0.0, +-2^39, uniform 2^-35, 1.0+2^-29, normal random)
       - Rows 128..143 (Tile 1): finite outlier fallback rows (+2^40, +-2^41, mixed 1.0+2^-35, 2^-101, f32 subnormal) + normal companions
       - Rows 144..147 (separate cvt check): quiet NaN, signaling NaN 0x7F800001, +Inf, -Inf refusal (xf == 1)!) */
    const int M_FIN = 144, M_TOT = 148, N = 76, K = 256;
    PmBuffer b_x = NULL, b_xh = NULL, b_sf = NULL, b_y = NULL, b_y_f32_row = NULL;
    PmBuffer b_wbf = NULL, b_wq8 = NULL, b_wd8 = NULL, b_wiq4 = NULL, b_wdiq4 = NULL;
    PmBuffer b_wq4k = NULL, b_wq6k = NULL, b_wq4s4 = NULL, b_wq6s4 = NULL;
    int rc = -1;

    if (pm_alloc((size_t)M_TOT * K * 4u, &b_x) != PM_OK ||
        pm_alloc((size_t)M_TOT * K * 2u, &b_xh) != PM_OK ||
        pm_alloc((size_t)M_TOT * 8u, &b_sf) != PM_OK ||
        pm_alloc((size_t)M_TOT * N * 4u, &b_y) != PM_OK ||
        pm_alloc((size_t)M_FIN * K * 4u, &b_y_f32_row) != PM_OK ||
        pm_alloc((size_t)N * K * 2u, &b_wbf) != PM_OK ||
        pm_alloc((size_t)N * K, &b_wq8) != PM_OK ||
        pm_alloc((size_t)N * 8u * 2u, &b_wd8) != PM_OK ||
        pm_alloc((size_t)N * (K / 2), &b_wiq4) != PM_OK ||
        pm_alloc((size_t)N * 8u * 2u, &b_wdiq4) != PM_OK ||
        pm_alloc((size_t)N * 72u * 2u, &b_wq4k) != PM_OK ||
        pm_alloc((size_t)N * 105u * 2u, &b_wq6k) != PM_OK ||
        pm_alloc((size_t)((N + 3) / 4) * 148u * 4u, &b_wq4s4) != PM_OK ||
        pm_alloc((size_t)((N + 3) / 4) * 212u * 4u, &b_wq6s4) != PM_OK) {
        set_err_str(err, err_bytes, "alloc failed: %s", pm_log());
        goto cleanup_ac01;
    }

    float *x = (float *)pm_contents(b_x);
    float *x_force = (float *)pm_contents(b_y_f32_row);
    for (int m = 0; m < M_TOT; m++) {
        float *xr = x + m * K;
        if (m == 0) {
            for (int c = 0; c < K; c++) xr[c] = (c & 1) ? ac01_u32_f(0x80000000u) : 0.0f;
        } else if (m == 1) {
            float p39 = ac01_u32_f((127u + 39u) << 23u);
            for (int c = 0; c < K; c++) {
                float v = ((c & 3) == 0) ? p39 : (((c & 3) == 1) ? -p39 : ((float)((c % 7) - 3) * (p39 * 0.0625f)));
                uint32_t ub = ac01_f_u32(v);
                xr[c] = ((ub & 0x7FFFFFFFu) == 0u) ? v : ac01_u32_f(ub | 0x1FFFu);
            }
        } else if (m == 2) {
            float m35 = ac01_u32_f((127u - 35u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (float)(((c * 11) % 17) - 8) * m35;
        } else if (m == 3) {
            float m29 = ac01_u32_f((127u - 29u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 255) ? m29 : 0.0f);
        } else if (m == 128) {
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? ac01_u32_f((127u + 40u) << 23u) : 0.25f;
        } else if (m == 129) {
            for (int c = 0; c < K; c++) xr[c] = (c == 5) ? ac01_u32_f((127u + 41u) << 23u) : -0.5f;
        } else if (m == 130) {
            for (int c = 0; c < K; c++) xr[c] = (c == 9) ? ac01_u32_f(0x80000000u | ((127u + 41u) << 23u)) : 0.125f;
        } else if (m == 131) {
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 250) ? ac01_u32_f((127u - 35u) << 23u) : 0.0f);
        } else if (m == 132) {
            for (int c = 0; c < K; c++) xr[c] = (c == 2) ? ac01_u32_f((127u - 101u) << 23u) : 0.0f;
        } else if (m == 133) {
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 11) ? ac01_u32_f(0x00001000u) : 0.0f);
        } else if (m == 144) {
            for (int c = 0; c < K; c++) xr[c] = (c == 3) ? ac01_u32_f(0x7FC00000u) : 0.5f;
        } else if (m == 145) {
            for (int c = 0; c < K; c++) xr[c] = (c == 17) ? ac01_u32_f(0x7F800001u) : 0.5f;
        } else if (m == 146) {
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? ac01_u32_f(0x7F800000u) : 0.25f;
        } else if (m == 147) {
            for (int c = 0; c < K; c++) xr[c] = (c == 255) ? ac01_u32_f(0xFF800000u) : -0.25f;
        } else {
            for (int c = 0; c < K; c++) {
                float v = (float)(((m * 23 + c * 17 + 7) % 41) - 20) * 0.0625f;
                uint32_t ub = ac01_f_u32(v);
                xr[c] = ((ub & 0x7FFFFFFFu) == 0u) ? v : ac01_u32_f(ub | (uint32_t)((m * 13 + c) & 0x1FFFu));
            }
        }
    }
    memcpy(x_force, x, (size_t)M_FIN * K * 4u);

    uint16_t *wbf = (uint16_t *)pm_contents(b_wbf);
    int8_t   *wq8 = (int8_t *)pm_contents(b_wq8);
    uint16_t *wd8 = (uint16_t *)pm_contents(b_wd8);
    uint32_t *wiq4 = (uint32_t *)pm_contents(b_wiq4);
    uint16_t *wdiq4 = (uint16_t *)pm_contents(b_wdiq4);
    uint16_t *wq4k = (uint16_t *)pm_contents(b_wq4k);
    uint16_t *wq6k = (uint16_t *)pm_contents(b_wq6k);
    uint32_t *wq4s4 = (uint32_t *)pm_contents(b_wq4s4);
    uint32_t *wq6s4 = (uint32_t *)pm_contents(b_wq6s4);

    for (int r = 0; r < N; r++) {
        for (int c = 0; c < K; c++) {
            float fv = (float)(((r * 17 + c * 9 + 5) % 27) - 13) * 0.125f;
            wbf[r * K + c] = (uint16_t)(ac01_f_u32(fv) >> 16u);
            wq8[r * K + c] = (int8_t)(((r * 11 + c * 7 + 3) % 29) - 14);
        }
        for (int b = 0; b < 8; b++) {
            wd8[r * 8 + b] = ac01_f32_to_f16(0.0625f * (float)((b & 3) + 1));
            wdiq4[r * 8 + b] = ac01_f32_to_f16(0.03125f * (float)((b & 3) + 1));
            for (int w = 0; w < 4; w++) {
                wiq4[(r * 8 + b) * 4 + w] = 0x9753ECA8u ^ (uint32_t)(r * 257 + b * 19 + w * 7);
            }
        }
        uint16_t *sb4 = wq4k + r * 72; uint8_t *b4 = (uint8_t *)sb4;
        sb4[0] = ac01_f32_to_f16(0.125f); sb4[1] = ac01_f32_to_f16(0.0625f);
        for (int i = 0; i < 12; i++) b4[4 + i] = (uint8_t)((r + i * 5 + 1) & 15);
        for (int i = 0; i < 128; i++) b4[16 + i] = (uint8_t)(((r * 7 + i * 3) & 15) | (((r * 5 + i * 9) & 15) << 4));

        uint16_t *sb6 = wq6k + r * 105; uint8_t *b6 = (uint8_t *)sb6;
        for (int i = 0; i < 128; i++) b6[i] = (uint8_t)((r * 9 + i * 5) & 255);
        for (int i = 0; i < 64; i++)  b6[128 + i] = (uint8_t)((r * 3 + i * 11) & 255);
        for (int i = 0; i < 16; i++)  ((int8_t *)(b6 + 192))[i] = (int8_t)(((r + i * 3) % 9) - 4);
        sb6[104] = ac01_f32_to_f16(0.0625f);
    }
    for (int rg4 = 0; rg4 < (N + 3) / 4; rg4++) {
        uint32_t *tp4 = wq4s4 + rg4 * 148;
        uint32_t *tp6 = wq6s4 + rg4 * 212;
        for (int l = 0; l < 128; l++) {
            tp4[l] = 0x2468ACE0u ^ (uint32_t)(rg4 * 97 + l * 23);
            tp6[l] = 0x13579BDFu ^ (uint32_t)(rg4 * 71 + l * 19);
        }
        for (int j = 0; j < 8; j++) {
            tp4[128 + j] = 0x02030104u; tp4[136 + j] = 0x01010201u;
        }
        for (int i = 128; i < 192; i++) tp6[i] = 0x55AA33CCu ^ (uint32_t)(i * 11);
        for (int i = 192; i < 208; i++) tp6[i] = 0x02FE03FDu;
        uint32_t dmp = (uint32_t)ac01_f32_to_f16(0.125f) | ((uint32_t)ac01_f32_to_f16(0.0625f) << 16u);
        float df6 = 0.0625f; uint32_t df6_u = ac01_f_u32(df6);
        for (int dr = 0; dr < 4; dr++) { tp4[144 + dr] = dmp; tp6[208 + dr] = df6_u; }
    }

    /* 1. Verify cvt_tf32_f16 row flags across all 148 rows (including NaN/Inf refusal on rows 144..147!). */
    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) { set_err_str(err, err_bytes, "pm_begin failed"); goto cleanup_ac01; }
    if (pm_m5_encode_cvt_tf32_f16(batch, M_TOT, K, b_x, 0, b_xh, 0, b_sf, 0) != PM_OK) {
        pm_abort(batch); set_err_str(err, err_bytes, "cvt failed: %s", pm_log()); goto cleanup_ac01;
    }
    double gs = 0.0;
    if (pm_wait(batch, &gs) != PM_OK) { set_err_str(err, err_bytes, "wait cvt failed: %s", pm_log()); goto cleanup_ac01; }

    const uint32_t *sf_words = (const uint32_t *)pm_contents(b_sf);
    const uint16_t *xh_words = (const uint16_t *)pm_contents(b_xh);
    for (int m = 0; m < M_TOT; m++) {
        uint32_t want_xf = ((m >= 128 && m <= 133) || (m >= 144 && m <= 147)) ? 1u : 0u;
        if (sf_words[m * 2 + 1] != want_xf) {
            set_err_str(err, err_bytes, "row %d xf=%u (expected %u)", m, sf_words[m * 2 + 1], want_xf);
            goto cleanup_ac01;
        }
        if (want_xf == 0u) {
            float xs = ac01_u32_f(sf_words[m * 2 + 0]);
            for (int c = 0; c < K; c++) {
                float rt = ac01_f16_to_f32(xh_words[m * K + c]) * xs;
                uint32_t want_tb = ac01_f_u32(x[m * K + c]) & 0xFFFFE000u;
                if (ac01_f_u32(rt) != want_tb) {
                    set_err_str(err, err_bytes, "row %d col %d roundtrip 0x%08x != 0x%08x", m, c, ac01_f_u32(rt), want_tb);
                    goto cleanup_ac01;
                }
            }
        }
    }

    /* 2. Verify all 7 weight formats x {NB=16 (n_tok=14), NB=32 (n_tok=28), NB=64 (n_tok=60), NB=128 (n_tok=144)}
          match forced-f32 fallback (xf forced to 1) BIT-FOR-BIT (0 ULP)! */
    const PmM5WeightKind all_kinds[7] = {
        PM_M5_WT_BF16, PM_M5_WT_Q8S, PM_M5_WT_IQ4S, PM_M5_WT_Q4_K, PM_M5_WT_Q6_K, PM_M5_WT_Q4S4, PM_M5_WT_Q6S4
    };
    const PmBuffer w1s[7] = { b_wbf, b_wq8, b_wiq4, b_wq4k, b_wq6k, b_wq4s4, b_wq6s4 };
    const int64_t  w1c[7] = { (N * K) / 2, (N * K) / 4, (N * K) / 8, N * 72, N * 105, ((N + 3) / 4) * 148, ((N + 3) / 4) * 212 };
    const PmBuffer w2s[7] = { NULL, b_wd8, b_wdiq4, NULL, NULL, NULL, NULL };
    const int64_t  w2c[7] = { 0, N * 8, N * 8, 0, 0, 0, 0 };
    const int ntok_cases[4] = { 14, 28, 60, M_FIN };
    int total_cases = 0;

    /* Prepare a second sf table with all xf=1 to force hardware f32 matmul2d oracle on identical tiles! */
    PmBuffer b_sf_force = NULL;
    if (pm_alloc((size_t)M_FIN * 8u, &b_sf_force) != PM_OK) { set_err_str(err, err_bytes, "sf_force alloc failed"); goto cleanup_ac01; }
    uint32_t *sff = (uint32_t *)pm_contents(b_sf_force);
    for (int m = 0; m < M_FIN; m++) { sff[m * 2 + 0] = 0x3F800000u; sff[m * 2 + 1] = 1u; }

    PmBuffer b_y_ref = NULL;
    if (pm_alloc((size_t)M_FIN * N * 4u, &b_y_ref) != PM_OK) {
        pm_free(b_sf_force); set_err_str(err, err_bytes, "b_y_ref alloc failed"); goto cleanup_ac01;
    }

    for (int wi = 0; wi < 7; wi++) {
        for (int ti = 0; ti < 4; ti++) {
            int nt = ntok_cases[ti];
            if (pm_begin(&batch) != PM_OK) { pm_free(b_sf_force); pm_free(b_y_ref); goto cleanup_ac01; }
            PmStatus s1 = pm_m5_encode_mm_tf32_f16(batch, all_kinds[wi], N, K, nt,
                                                   w1s[wi], 0, w1c[wi], w2s[wi], 0, w2c[wi],
                                                   b_x, 0, b_xh, 0, b_sf, 0, b_y, 0);
            PmStatus s2 = (s1 == PM_OK) ? pm_m5_encode_mm_tf32_f16(batch, all_kinds[wi], N, K, nt,
                                                                   w1s[wi], 0, w1c[wi], w2s[wi], 0, w2c[wi],
                                                                   b_x, 0, b_xh, 0, b_sf_force, 0, b_y_ref, 0) : s1;
            if (s2 != PM_OK || pm_wait(batch, &gs) != PM_OK) {
                if (s2 != PM_OK) pm_abort(batch);
                pm_free(b_sf_force); pm_free(b_y_ref);
                set_err_str(err, err_bytes, "mm launch/wait failed wkind=%d nt=%d: %s", wi, nt, pm_log());
                goto cleanup_ac01;
            }
            const uint32_t *yg = (const uint32_t *)pm_contents(b_y);
            const uint32_t *yr = (const uint32_t *)pm_contents(b_y_ref);
            for (int i = 0; i < nt * N; i++) {
                if (yg[i] != yr[i]) {
                    pm_free(b_sf_force); pm_free(b_y_ref);
                    set_err_str(err, err_bytes, "0-ULP mismatch wkind=%d nt=%d idx=%d got=0x%08x ref=0x%08x",
                                wi, nt, i, yg[i], yr[i]);
                    goto cleanup_ac01;
                }
            }
            total_cases++;
        }
    }
    pm_free(b_sf_force);
    pm_free(b_y_ref);
    if (out_cases) *out_cases = total_cases;
    rc = 0;

cleanup_ac01:
    if (b_x) pm_free(b_x);
    if (b_xh) pm_free(b_xh);
    if (b_sf) pm_free(b_sf);
    if (b_y) pm_free(b_y);
    if (b_y_f32_row) pm_free(b_y_f32_row);
    if (b_wbf) pm_free(b_wbf);
    if (b_wq8) pm_free(b_wq8);
    if (b_wd8) pm_free(b_wd8);
    if (b_wiq4) pm_free(b_wiq4);
    if (b_wdiq4) pm_free(b_wdiq4);
    if (b_wq4k) pm_free(b_wq4k);
    if (b_wq6k) pm_free(b_wq6k);
    if (b_wq4s4) pm_free(b_wq4s4);
    if (b_wq6s4) pm_free(b_wq6s4);
    return rc;
}

/* ---- AC-07 (`OpenAgentsInc/psionic#1279`) Live Metal GPU Verification Entry Points (<= 128 MiB Synthetic Arena) ---- */

static PmModule g_ac07_cached_mod = NULL;
static char     g_ac07_cached_path[1024];

static PmStatus ac07_get_module(const char *kernel_path, PmModule *out_mod, char *err, size_t err_bytes) {
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err_str(err, err_bytes, "pm_open failed: %s", pm_log());
        return PM_DEVICE;
    }
    if (g_ac07_cached_mod != NULL && strcmp(g_ac07_cached_path, kernel_path) == 0) {
        *out_mod = g_ac07_cached_mod;
        return PM_OK;
    }
    size_t klen = 0;
    char *ksrc = read_text_file(kernel_path, &klen, err, err_bytes);
    if (!ksrc) return PM_ARGUMENT;
    PmModule mod = NULL;
    double cs = 0.0;
    PmStatus st = pm_compile_fast(ksrc, klen, "qwen4-kernels", &mod, &cs);
    free(ksrc);
    if (st != PM_OK) {
        set_err_str(err, err_bytes, "pm_compile_fast(%s) failed: %s", kernel_path, pm_log());
        return st;
    }
    if (g_ac07_cached_mod) pm_unload(g_ac07_cached_mod);
    g_ac07_cached_mod = mod;
    snprintf(g_ac07_cached_path, sizeof(g_ac07_cached_path), "%s", kernel_path);
    *out_mod = mod;
    return PM_OK;
}

int qwen4_metal_ac07_run_multislot_fa(const char *kernel_path,
                                      int n_slots,
                                      int n_kv,
                                      int n_q,
                                      int n_splits,
                                      const int32_t *cell_slot,
                                      const int32_t *cell_pos,
                                      const int32_t *query_slot,
                                      const int32_t *query_pos,
                                      const float *q_rot,
                                      const float *q_gate_in,
                                      const uint32_t *k_cache_u32,
                                      const uint32_t *v_cache_u32,
                                      float *attn_out,
                                      int *out_active_blocks,
                                      int *out_skipped_blocks,
                                      char *err,
                                      size_t err_bytes) {
    if (!kernel_path || n_slots < 1 || n_slots > 64 || n_kv < 1 || n_kv > 262144 ||
        n_q < 1 || n_q > 64 || n_splits < 1 || n_splits > 8 ||
        !cell_slot || !cell_pos || !query_slot || !query_pos ||
        !q_rot || !q_gate_in || !k_cache_u32 || !v_cache_u32 || !attn_out) {
        set_err_str(err, err_bytes, "invalid multi-slot FA args");
        return -1;
    }
    PmModule mod = NULL;
    if (ac07_get_module(kernel_path, &mod, err, err_bytes) != PM_OK) return -1;

    const char *knames[4] = {
        "q4k_scale_f32_to_f16_u32",
        "q4k_fa_multislot_blk_map",
        "q4k_fa_multislot_mma",
        "q4k_qsa_gqa_reduce"
    };
    PmKernel ks[4] = {0};
    if (pm_kernels_batch(mod, knames, 4, ks) != PM_OK) {
        set_err_str(err, err_bytes, "pm_kernels_batch failed: %s", pm_log());
        return -1;
    }

    const int n_blocks = (n_kv + 31) / 32;
    const int words_per_slot = (int)fa_slot_bitmap_words((int64_t)n_blocks);
    const int bm_words = n_slots * words_per_slot;
    const int q_tiles8 = (n_q + 7) / 8;
    const int block_stride = ((n_blocks + 31) & ~31);
    const int blk_part = q4_fa_blk_part_on();

    uint32_t *host_bm = (uint32_t *)calloc((size_t)bm_words, sizeof(uint32_t));
    int32_t  *host_bmin = (int32_t *)malloc((size_t)n_blocks * sizeof(int32_t));
    if (!host_bm || !host_bmin) {
        free(host_bm); free(host_bmin);
        for (int i = 0; i < 4; i++) if (ks[i]) pm_kernel_free(ks[i]);
        set_err_str(err, err_bytes, "host bitmap alloc failed");
        return -1;
    }

    coax_rv_s32 rv_cs = { cell_slot, (int64_t)n_kv };
    coax_v_u32  v_bm  = { host_bm,   (int64_t)bm_words };
    if (fa_build_slot_block_bitmap((int64_t)n_slots, (int64_t)n_kv, 32, rv_cs, v_bm) != COAX_Q4AttnStatus_ok) {
        free(host_bm); free(host_bmin);
        for (int i = 0; i < 4; i++) if (ks[i]) pm_kernel_free(ks[i]);
        set_err_str(err, err_bytes, "fa_build_slot_block_bitmap failed");
        return -1;
    }
    for (int b = 0; b < n_blocks; b++) {
        int32_t mn = 0x7fffffff;
        for (int j = 0; j < 32 && (b * 32 + j) < n_kv; j++) {
            int c = b * 32 + j;
            if (cell_slot[c] >= 0 && cell_pos[c] >= 0 && cell_pos[c] < mn) mn = cell_pos[c];
        }
        host_bmin[b] = mn;
    }

    const int64_t kv_u32_cnt = (int64_t)n_kv * 2LL * 128LL;
    const int64_t q_f32_cnt  = (int64_t)n_q * 4096LL;
    const int64_t q_pairs    = q_f32_cnt / 2LL;
    const int64_t qg_cnt     = (int64_t)n_q * 8192LL;
    const int64_t ml_cnt     = (int64_t)n_q * 16LL * n_splits * 2LL;
    const int64_t acc_cnt    = (int64_t)n_q * 16LL * n_splits * 256LL;

    PmBuffer b_bm = NULL, b_bmin = NULL, b_cs = NULL, b_cp = NULL, b_qs = NULL, b_qp = NULL;
    PmBuffer b_act = NULL, b_acnt = NULL, b_q = NULL, b_q16 = NULL, b_qg = NULL;
    PmBuffer b_k = NULL, b_v = NULL, b_ml = NULL, b_acc = NULL, b_out = NULL, b_dum = NULL;
    int rc = -1;

    if (pm_alloc((size_t)bm_words * 4u, &b_bm) != PM_OK ||
        pm_alloc((size_t)n_blocks * 4u, &b_bmin) != PM_OK ||
        pm_alloc((size_t)n_kv * 4u, &b_cs) != PM_OK ||
        pm_alloc((size_t)n_kv * 4u, &b_cp) != PM_OK ||
        pm_alloc((size_t)n_q * 4u, &b_qs) != PM_OK ||
        pm_alloc((size_t)n_q * 4u, &b_qp) != PM_OK ||
        pm_alloc((size_t)(q_tiles8 * block_stride) * 4u, &b_act) != PM_OK ||
        pm_alloc((size_t)q_tiles8 * 4u, &b_acnt) != PM_OK ||
        pm_alloc((size_t)q_f32_cnt * 4u, &b_q) != PM_OK ||
        pm_alloc((size_t)q_pairs * 4u, &b_q16) != PM_OK ||
        pm_alloc((size_t)qg_cnt * 4u, &b_qg) != PM_OK ||
        pm_alloc((size_t)kv_u32_cnt * 4u, &b_k) != PM_OK ||
        pm_alloc((size_t)kv_u32_cnt * 4u, &b_v) != PM_OK ||
        pm_alloc((size_t)ml_cnt * 4u, &b_ml) != PM_OK ||
        pm_alloc((size_t)acc_cnt * 4u, &b_acc) != PM_OK ||
        pm_alloc((size_t)q_f32_cnt * 4u, &b_out) != PM_OK ||
        pm_alloc(64u, &b_dum) != PM_OK) {
        set_err_str(err, err_bytes, "Metal buffer alloc failed: %s", pm_log());
        goto cleanup_ms;
    }

    memcpy(pm_contents(b_bm),   host_bm,    (size_t)bm_words * 4u);
    memcpy(pm_contents(b_bmin), host_bmin,  (size_t)n_blocks * 4u);
    memcpy(pm_contents(b_cs),   cell_slot,  (size_t)n_kv * 4u);
    memcpy(pm_contents(b_cp),   cell_pos,   (size_t)n_kv * 4u);
    memcpy(pm_contents(b_qs),   query_slot, (size_t)n_q * 4u);
    memcpy(pm_contents(b_qp),   query_pos,  (size_t)n_q * 4u);
    memcpy(pm_contents(b_q),    q_rot,      (size_t)q_f32_cnt * 4u);
    memcpy(pm_contents(b_qg),   q_gate_in,  (size_t)qg_cnt * 4u);
    memcpy(pm_contents(b_k),    k_cache_u32,(size_t)kv_u32_cnt * 4u);
    memcpy(pm_contents(b_v),    v_cache_u32,(size_t)kv_u32_cnt * 4u);
    pm_commit_residency();

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) { set_err_str(err, err_bytes, "pm_begin failed"); goto cleanup_ms; }

    const float kq_scale = 0.0625f; /* 1 / sqrt(256) */
    PmArg a_sc[4] = {
        arg_i((int)q_pairs), arg_f(kq_scale),
        arg_v32(b_q, 0, q_f32_cnt),
        arg_v32(b_q16, 0, q_pairs)
    };
    PmStatus st = pm_launch(batch, ks[0], (q_pairs + 255) / 256, 256, 256, a_sc, 4);

    PmArg a_bm[12] = {
        arg_i(n_q), arg_i(n_blocks), arg_i(n_slots), arg_i(words_per_slot),
        arg_i(block_stride), arg_i(blk_part),
        arg_v32(b_bm, 0, bm_words),
        arg_v32(b_bmin, 0, n_blocks),
        arg_v32(b_qs, 0, n_q),
        arg_v32(b_qp, 0, n_q),
        arg_v32(b_act, 0, (int64_t)q_tiles8 * block_stride),
        arg_v32(b_acnt, 0, q_tiles8)
    };
    if (st == PM_OK) st = pm_launch(batch, ks[1], q_tiles8, 256, 256, a_bm, 12);
    if (st == PM_OK) pm_barrier(batch);

    PmArg a_fa[16] = {
        arg_i(n_q), arg_i(n_kv), arg_i(n_splits), arg_i(block_stride), arg_i(0),
        arg_v32(b_q16, 0, q_pairs),
        arg_v32(b_k, 0, kv_u32_cnt),
        arg_v32(b_v, 0, kv_u32_cnt),
        arg_v32(b_cs, 0, n_kv),
        arg_v32(b_cp, 0, n_kv),
        arg_v32(b_qs, 0, n_q),
        arg_v32(b_qp, 0, n_q),
        arg_v32(b_act, 0, (int64_t)q_tiles8 * block_stride),
        arg_v32(b_acnt, 0, q_tiles8),
        arg_v32(b_ml, 0, ml_cnt),
        arg_v32(b_acc, 0, acc_cnt)
    };
    if (st == PM_OK) st = pm_launch(batch, ks[2], (int64_t)q_tiles8 * 2 * n_splits, 128, 128, a_fa, 16);
    if (st == PM_OK) pm_barrier(batch);

    PmArg a_red[11] = {
        arg_i(n_q), arg_i(n_splits), arg_i(8192), arg_i(0), arg_i(0),
        arg_v32(b_ml, 0, ml_cnt),
        arg_v32(b_acc, 0, acc_cnt),
        arg_v32(b_qg, 0, qg_cnt),
        arg_v32(b_out, 0, q_f32_cnt),
        arg_v32(b_dum, 0, 4),
        arg_v32(b_dum, 0, 4)
    };
    if (st == PM_OK) st = pm_launch(batch, ks[3], (int64_t)n_q * 16, 256, 256, a_red, 11);

    double gs = 0.0;
    if (st != PM_OK || pm_wait(batch, &gs) != PM_OK) {
        if (st != PM_OK) pm_abort(batch);
        set_err_str(err, err_bytes, "multi-slot FA Metal launch/wait failed: %s", pm_log());
        goto cleanup_ms;
    }

    const int32_t *g_acnt = (const int32_t *)pm_contents(b_acnt);
    const int32_t *g_act  = (const int32_t *)pm_contents(b_act);
    coax_rv_u32 rv_bm   = { host_bm,   (int64_t)bm_words };
    coax_rv_s32 rv_bmin = { host_bmin, (int64_t)n_blocks };
    coax_rv_s32 rv_qs   = { query_slot,(int64_t)n_q };
    coax_rv_s32 rv_qp   = { query_pos, (int64_t)n_q };

    int tot_act = 0, tot_skip = 0;
    for (int qt = 0; qt < q_tiles8; qt++) {
        int exp_act = 0;
        for (int b = 0; b < n_blocks; b++) {
            int skip = fa_slot_tile_skip_block(rv_bm, rv_bmin, (int64_t)n_slots, (int64_t)n_blocks,
                                               rv_qs, rv_qp, (int64_t)n_q, (int64_t)(qt * 8), 8,
                                               (int64_t)b, blk_part != 0) ? 1 : 0;
            if (!skip) {
                if (exp_act >= g_acnt[qt] || g_act[qt * block_stride + exp_act] != b) {
                    set_err_str(err, err_bytes, "GPU blk_map mismatch at qt=%d blk=%d", qt, b);
                    goto cleanup_ms;
                }
                exp_act++;
            }
        }
        if (g_acnt[qt] != exp_act) {
            set_err_str(err, err_bytes, "GPU blk_map count %d != expected %d at qt=%d", g_acnt[qt], exp_act, qt);
            goto cleanup_ms;
        }
        tot_act  += exp_act;
        tot_skip += (n_blocks - exp_act);
    }

    memcpy(attn_out, pm_contents(b_out), (size_t)q_f32_cnt * 4u);
    if (out_active_blocks)  *out_active_blocks  = tot_act;
    if (out_skipped_blocks) *out_skipped_blocks = tot_skip;
    rc = 0;

cleanup_ms:
    free(host_bm);
    free(host_bmin);
    if (b_bm) pm_free(b_bm);
    if (b_bmin) pm_free(b_bmin);
    if (b_cs) pm_free(b_cs);
    if (b_cp) pm_free(b_cp);
    if (b_qs) pm_free(b_qs);
    if (b_qp) pm_free(b_qp);
    if (b_act) pm_free(b_act);
    if (b_acnt) pm_free(b_acnt);
    if (b_q) pm_free(b_q);
    if (b_q16) pm_free(b_q16);
    if (b_qg) pm_free(b_qg);
    if (b_k) pm_free(b_k);
    if (b_v) pm_free(b_v);
    if (b_ml) pm_free(b_ml);
    if (b_acc) pm_free(b_acc);
    if (b_out) pm_free(b_out);
    if (b_dum) pm_free(b_dum);
    for (int i = 0; i < 4; i++) if (ks[i]) pm_kernel_free(ks[i]);
    return rc;
}

int qwen4_metal_ac07_run_row_list_fa(const char *kernel_path,
                                     int use_dense_gpu_builder,
                                     int pos_base,
                                     int n_kv,
                                     int n_q,
                                     int n_splits,
                                     int row_stride,
                                     const int32_t *host_row_list,
                                     const int32_t *host_row_counts,
                                     const float *q_rot,
                                     const float *q_gate_in,
                                     const uint32_t *k_cache_u32,
                                     const uint32_t *v_cache_u32,
                                      float *attn_out_row_list,
                                     float *attn_out_strided,
                                     char *err,
                                     size_t err_bytes) {
    if (!kernel_path || n_kv < 1 || n_kv > 65536 || n_q < 1 || n_q > 19 ||
        n_splits < 1 || n_splits > 8 || row_stride < 32 || (row_stride & 31) != 0 ||
        !q_rot || !q_gate_in || !k_cache_u32 || !v_cache_u32 || !attn_out_row_list) {
        set_err_str(err, err_bytes, "invalid row_list FA args");
        return -1;
    }
    PmModule mod = NULL;
    if (ac07_get_module(kernel_path, &mod, err, err_bytes) != PM_OK) return -1;

    const char *knames[4] = {
        "q4k_fa_build_dense_row_list",
        "q4k_fa_vec_row_list_gqa",
        "q4k_qsa_sparse_gqa",
        "q4k_qsa_gqa_reduce"
    };
    PmKernel ks[4] = {0};
    if (pm_kernels_batch(mod, knames, 4, ks) != PM_OK) {
        set_err_str(err, err_bytes, "pm_kernels_batch failed: %s", pm_log());
        return -1;
    }

    const int64_t kv_u32_cnt = (int64_t)n_kv * 2LL * 128LL;
    const int64_t q_f32_cnt  = (int64_t)n_q * 4096LL;
    const int64_t qg_cnt     = (int64_t)n_q * 8192LL;
    const int64_t rl_cnt     = (int64_t)n_q * (int64_t)row_stride;
    const int64_t ml_cnt     = (int64_t)n_q * 16LL * n_splits * 2LL;
    const int64_t acc_cnt    = (int64_t)n_q * 16LL * n_splits * 256LL;

    PmBuffer b_rl = NULL, b_rc = NULL, b_q = NULL, b_qg = NULL, b_k = NULL, b_v = NULL;
    PmBuffer b_ml = NULL, b_acc = NULL, b_out = NULL, b_out_s = NULL, b_dum = NULL;
    int rc = -1;

    if (pm_alloc((size_t)rl_cnt * 4u, &b_rl) != PM_OK ||
        pm_alloc((size_t)n_q * 4u, &b_rc) != PM_OK ||
        pm_alloc((size_t)q_f32_cnt * 4u, &b_q) != PM_OK ||
        pm_alloc((size_t)qg_cnt * 4u, &b_qg) != PM_OK ||
        pm_alloc((size_t)kv_u32_cnt * 4u, &b_k) != PM_OK ||
        pm_alloc((size_t)kv_u32_cnt * 4u, &b_v) != PM_OK ||
        pm_alloc((size_t)ml_cnt * 4u, &b_ml) != PM_OK ||
        pm_alloc((size_t)acc_cnt * 4u, &b_acc) != PM_OK ||
        pm_alloc((size_t)q_f32_cnt * 4u, &b_out) != PM_OK ||
        pm_alloc((size_t)q_f32_cnt * 4u, &b_out_s) != PM_OK ||
        pm_alloc((size_t)(n_q * QWEN4_SEL_STRIDE) * 4u, &b_dum) != PM_OK) {
        set_err_str(err, err_bytes, "row_list buffer alloc failed: %s", pm_log());
        goto cleanup_rl;
    }

    if (!use_dense_gpu_builder) {
        if (!host_row_list || !host_row_counts) {
            set_err_str(err, err_bytes, "missing host_row_list");
            goto cleanup_rl;
        }
        memcpy(pm_contents(b_rl), host_row_list,   (size_t)rl_cnt * 4u);
        memcpy(pm_contents(b_rc), host_row_counts, (size_t)n_q * 4u);
    }
    memcpy(pm_contents(b_q),  q_rot,       (size_t)q_f32_cnt * 4u);
    memcpy(pm_contents(b_qg), q_gate_in,   (size_t)qg_cnt * 4u);
    memcpy(pm_contents(b_k),  k_cache_u32, (size_t)kv_u32_cnt * 4u);
    memcpy(pm_contents(b_v),  v_cache_u32, (size_t)kv_u32_cnt * 4u);
    pm_commit_residency();

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) { set_err_str(err, err_bytes, "pm_begin failed"); goto cleanup_rl; }

    PmStatus st = PM_OK;
    if (use_dense_gpu_builder) {
        PmArg a_bld[5] = {
            arg_i(n_q), arg_i(pos_base), arg_i(row_stride),
            arg_v32(b_rl, 0, rl_cnt),
            arg_v32(b_rc, 0, n_q)
        };
        st = pm_launch(batch, ks[0], n_q, 256, 256, a_bld, 5);
        if (st == PM_OK) pm_barrier(batch);
    }

    const float kq_scale = 0.0625f;
    PmArg a_rl[15] = {
        arg_i(n_q), arg_i(n_splits), arg_i(row_stride), arg_i(8192), arg_i(0), arg_f(kq_scale),
        arg_v32(b_q, 0, q_f32_cnt),
        arg_v32(b_qg, 0, qg_cnt),
        arg_v32(b_k, 0, kv_u32_cnt),
        arg_v32(b_v, 0, kv_u32_cnt),
        arg_v32(b_rl, 0, rl_cnt),
        arg_v32(b_rc, 0, n_q),
        arg_v32(b_ml, 0, ml_cnt),
        arg_v32(b_acc, 0, acc_cnt),
        arg_v32(b_out, 0, q_f32_cnt)
    };
    if (st == PM_OK) st = pm_launch(batch, ks[1], (int64_t)n_q * 2 * n_splits, 256, 256, a_rl, 15);
    if (st == PM_OK && n_splits > 1) {
        pm_barrier(batch);
        PmArg a_red[11] = {
            arg_i(n_q), arg_i(n_splits), arg_i(8192), arg_i(0), arg_i(0),
            arg_v32(b_ml, 0, ml_cnt),
            arg_v32(b_acc, 0, acc_cnt),
            arg_v32(b_qg, 0, qg_cnt),
            arg_v32(b_out, 0, q_f32_cnt),
            arg_v32(b_dum, 0, 4),
            arg_v32(b_dum, 0, 4)
        };
        st = pm_launch(batch, ks[3], (int64_t)n_q * 16, 256, 256, a_red, 11);
    }

    if (st == PM_OK && attn_out_strided != NULL && use_dense_gpu_builder) {
        pm_barrier(batch);
        PmArg a_gqa[19] = {
            arg_i(n_q), arg_i(pos_base), arg_i(1), arg_i(n_splits), arg_i(QWEN4_SEL_STRIDE),
            arg_i(8192), arg_i(0), arg_i(0), arg_f(kq_scale),
            arg_v32(b_q, 0, q_f32_cnt),
            arg_v32(b_qg, 0, qg_cnt),
            arg_v32(b_k, 0, kv_u32_cnt),
            arg_v32(b_v, 0, kv_u32_cnt),
            arg_v32(b_dum, 0, (int64_t)n_q * QWEN4_SEL_STRIDE),
            arg_v32(b_dum, 0, n_q),
            arg_v32(b_dum, 0, 4),
            arg_v32(b_ml, 0, ml_cnt),
            arg_v32(b_acc, 0, acc_cnt),
            arg_v32(b_out_s, 0, q_f32_cnt)
        };
        st = pm_launch(batch, ks[2], (int64_t)n_q * 2 * n_splits, 256, 256, a_gqa, 19);
        if (st == PM_OK && n_splits > 1) {
            pm_barrier(batch);
            PmArg a_red2[11] = {
                arg_i(n_q), arg_i(n_splits), arg_i(8192), arg_i(0), arg_i(0),
                arg_v32(b_ml, 0, ml_cnt),
                arg_v32(b_acc, 0, acc_cnt),
                arg_v32(b_qg, 0, qg_cnt),
                arg_v32(b_out_s, 0, q_f32_cnt),
                arg_v32(b_dum, 0, 4),
                arg_v32(b_dum, 0, 4)
            };
            st = pm_launch(batch, ks[3], (int64_t)n_q * 16, 256, 256, a_red2, 11);
        }
    }

    double gs = 0.0;
    if (st != PM_OK || pm_wait(batch, &gs) != PM_OK) {
        if (st != PM_OK) pm_abort(batch);
        set_err_str(err, err_bytes, "row_list FA Metal launch/wait failed: %s", pm_log());
        goto cleanup_rl;
    }

    memcpy(attn_out_row_list, pm_contents(b_out), (size_t)q_f32_cnt * 4u);
    if (attn_out_strided != NULL && use_dense_gpu_builder) {
        memcpy(attn_out_strided, pm_contents(b_out_s), (size_t)q_f32_cnt * 4u);
    }
    rc = 0;

cleanup_rl:
    if (b_rl) pm_free(b_rl);
    if (b_rc) pm_free(b_rc);
    if (b_q) pm_free(b_q);
    if (b_qg) pm_free(b_qg);
    if (b_k) pm_free(b_k);
    if (b_v) pm_free(b_v);
    if (b_ml) pm_free(b_ml);
    if (b_acc) pm_free(b_acc);
    if (b_out) pm_free(b_out);
    if (b_out_s) pm_free(b_out_s);
    if (b_dum) pm_free(b_dum);
    for (int i = 0; i < 4; i++) if (ks[i]) pm_kernel_free(ks[i]);
    return rc;
}

int qwen4_metal_ac07_test_mma_rows(const char *kernel_path, int *out_cases, char *err, size_t err_bytes) {
    if (!kernel_path) {
        set_err_str(err, err_bytes, "NULL kernel_path");
        return -1;
    }
    PmModule mod = NULL;
    if (ac07_get_module(kernel_path, &mod, err, err_bytes) != PM_OK) return -1;

    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(Qwen4Session));
    if (!s) {
        set_err_str(err, err_bytes, "Qwen4Session calloc failed");
        return -1;
    }
    s->module = mod;
    s->prefill_chunk = 512;
    s->m5_mode = 0;
    s->m5_tensorops_ok = 0;
    s->use_m4_verify_mm = 0;

    /* Load only the kernels exercised by encode_linear_raw + repack helpers */
    const int req_kids[] = {
        K_MMA_FEWROW, K_MMA_Q46, K_MMA_ANY, K_F32_TO_BF16,
        K_MM_Q4K_16, K_MM_Q4K_64, K_MM_Q4K_128,
        K_MM_Q6K_16, K_MM_Q6K_64, K_MM_Q6K_128,
        K_MM_Q4S4_16, K_MM_Q4S4_64, K_MM_Q4S4_128,
        K_MM_Q6S4_16, K_MM_Q6S4_64, K_MM_Q6S4_128,
        K_MM_Q8S_16, K_MM_Q8S, K_MM_Q8S_128,
        K_REPACK_Q4S4, K_REPACK_Q6S4
    };
    const int n_req = (int)(sizeof(req_kids) / sizeof(req_kids[0]));
    for (int i = 0; i < n_req; i++) {
        int kid = req_kids[i];
        if (pm_kernel(mod, g_kernel_names[kid], &s->kernels[kid]) != PM_OK) {
            set_err_str(err, err_bytes, "pm_kernel(%s) failed: %s", g_kernel_names[kid], pm_log());
            goto cleanup_mma;
        }
    }

    const int K = 256;
    const int MAX_M = 68;
    const int MAX_N = 17472; /* Covers Q6_K (>5120 -> 10240) and Q8_0/Q4_K (>17408 -> 17472) in < 40 MiB! */

    PmBuffer b_x = NULL, b_y_got = NULL, b_y_ref = NULL;
    PmBuffer b_wq4k = NULL, b_wq4s4 = NULL, b_wq6k = NULL, b_wq6s4 = NULL;
    PmBuffer b_wq8 = NULL, b_wq8s = NULL, b_wds8 = NULL;
    int rc = -1;
    int cases_done = 0;

    if (pm_alloc(256u, &s->dummy_buf) != PM_OK ||
        pm_alloc((size_t)QWEN4_GRID_TOTAL_U32 * 4u, &s->grids_buf) != PM_OK ||
        pm_alloc((size_t)MAX_M * K * 2u, &s->x_bf16_scr) != PM_OK ||
        pm_alloc((size_t)MAX_M * K * 4u, &b_x) != PM_OK ||
        pm_alloc((size_t)MAX_M * MAX_N * 4u, &b_y_got) != PM_OK ||
        pm_alloc((size_t)MAX_M * MAX_N * 4u, &b_y_ref) != PM_OK ||
        pm_alloc((size_t)MAX_N * 72u * 2u, &b_wq4k) != PM_OK ||
        pm_alloc((size_t)((MAX_N + 3) / 4) * 148u * 4u, &b_wq4s4) != PM_OK ||
        pm_alloc((size_t)10240 * 105u * 2u, &b_wq6k) != PM_OK ||
        pm_alloc((size_t)((10240 + 3) / 4) * 212u * 4u, &b_wq6s4) != PM_OK ||
        pm_alloc((size_t)MAX_N * 8u * 17u * 2u, &b_wq8) != PM_OK ||
        pm_alloc((size_t)MAX_N * K, &b_wq8s) != PM_OK ||
        pm_alloc((size_t)MAX_N * 8u * 2u, &b_wds8) != PM_OK) {
        set_err_str(err, err_bytes, "MMA test buffer alloc failed: %s", pm_log());
        goto cleanup_mma;
    }

    /* Populate deterministic weights & activations */
    float *xp = (float *)pm_contents(b_x);
    for (int i = 0; i < MAX_M * K; i++) xp[i] = (float)(((i * 13 + 5) % 19) - 9) * 0.125f;

    uint16_t *wq4 = (uint16_t *)pm_contents(b_wq4k);
    for (int r = 0; r < MAX_N; r++) {
        uint16_t *rh = wq4 + (size_t)r * 72u;
        rh[0] = ac01_f32_to_f16(0.03125f * (float)((r % 7) + 1));
        rh[1] = ac01_f32_to_f16(0.015625f * (float)((r % 3) + 1));
        for (int j = 0; j < 6; j++)  rh[2 + j] = (uint16_t)(0x0305u + (uint16_t)((r + j) & 3u) * 0x0101u);
        for (int j = 0; j < 64; j++) rh[8 + j] = (uint16_t)(((j * 7 + r) & 15) | ((((j * 5 + r) & 15)) << 4) |
                                                            ((((j * 11 + r) & 15)) << 8) | ((((j * 3 + r) & 15)) << 12));
    }

    uint16_t *wq6 = (uint16_t *)pm_contents(b_wq6k);
    for (int r = 0; r < 10240; r++) {
        uint16_t *rh = wq6 + (size_t)r * 105u;
        rh[104] = ac01_f32_to_f16(0.03125f * (float)((r % 5) + 1));
        for (int j = 0; j < 8; j++)  rh[96 + j] = 0x03FDu;
        for (int j = 0; j < 64; j++) rh[j]      = (uint16_t)(0x294Au ^ (uint16_t)((j * 13 + r) & 0xFFFF));
        for (int j = 0; j < 32; j++) rh[64 + j] = (uint16_t)(0x5A3Cu ^ (uint16_t)((j * 7 + r) & 0xFFFF));
    }

    uint16_t *wq8  = (uint16_t *)pm_contents(b_wq8);
    uint32_t *wq8s = (uint32_t *)pm_contents(b_wq8s);
    uint16_t *wds8 = (uint16_t *)pm_contents(b_wds8);
    for (int r = 0; r < MAX_N; r++) {
        for (int b = 0; b < 8; b++) {
            size_t bi = (size_t)r * 8u + (size_t)b;
            uint16_t sc = ac01_f32_to_f16(0.0625f * (float)((b & 3) + 1));
            wds8[bi] = sc;
            uint16_t *bh = wq8 + bi * 17u;
            bh[0] = sc;
            for (int l = 0; l < 8; l++) {
                uint32_t b0 = (uint32_t)((l * 4 + r + 0) * 7 - 40) & 255u;
                uint32_t b1 = (uint32_t)((l * 4 + r + 1) * 7 - 40) & 255u;
                uint32_t b2 = (uint32_t)((l * 4 + r + 2) * 7 - 40) & 255u;
                uint32_t b3 = (uint32_t)((l * 4 + r + 3) * 7 - 40) & 255u;
                bh[1 + l * 2 + 0] = (uint16_t)(b0 | (b1 << 8));
                bh[1 + l * 2 + 1] = (uint16_t)(b2 | (b3 << 8));
                wq8s[bi * 8u + (size_t)l] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
    pm_commit_residency();

    /* Repack Q4_K -> Q4S4 and Q6_K -> Q6S4 on GPU */
    {
        PmBatch rb = NULL;
        if (pm_begin(&rb) != PM_OK) goto cleanup_mma;
        int rg4_q4 = (MAX_N + 3) / 4;
        PmArg ar4[5] = {
            arg_i(rg4_q4), arg_i(MAX_N), arg_i(1),
            arg_v16(b_wq4k, 0, (int64_t)MAX_N * 72),
            arg_v32(b_wq4s4, 0, (int64_t)rg4_q4 * 148)
        };
        PmStatus st = pm_launch(rb, s->kernels[K_REPACK_Q4S4], rg4_q4, 32, 128, ar4, 5);
        int rg4_q6 = (10240 + 3) / 4;
        PmArg ar6[5] = {
            arg_i(rg4_q6), arg_i(10240), arg_i(1),
            arg_v16(b_wq6k, 0, (int64_t)10240 * 105),
            arg_v32(b_wq6s4, 0, (int64_t)rg4_q6 * 212)
        };
        if (st == PM_OK) st = pm_launch(rb, s->kernels[K_REPACK_Q6S4], rg4_q6, 32, 128, ar6, 5);
        double gs = 0.0;
        if (st != PM_OK || pm_wait(rb, &gs) != PM_OK) {
            if (st != PM_OK) pm_abort(rb);
            set_err_str(err, err_bytes, "repack failed: %s", pm_log());
            goto cleanup_mma;
        }
    }

    char saved_rmax[64] = {0};
    int had_rmax = 0;
    if (getenv("PSIONIC_METAL_MMA_ROWS_MAX")) {
        had_rmax = 1;
        snprintf(saved_rmax, sizeof(saved_rmax), "%s", getenv("PSIONIC_METAL_MMA_ROWS_MAX"));
    }

    /* 1. Parity across M = {17, 24, 32, 48, 64} x 6 weight modes (raw Q4_K, Q6_K, Q8_0 + planar Q4S4, Q6S4, Q8S) */
    const int m_list[5] = { 17, 24, 32, 48, 64 };
    const int N_PAR = 196; /* Non-power-of-two multiple of 4 (`3 * 64 + 4` partial row tile!) */
    Q4GpuWeight w_modes[6];
    memset(w_modes, 0, sizeof(w_modes));
    /* 0: raw Q4_K */
    w_modes[0].present = 1; w_modes[0].type = QWEN4_GGML_Q4_K; w_modes[0].rows = N_PAR; w_modes[0].cols = K;
    w_modes[0].buf = b_wq4k; w_modes[0].nbytes = (int64_t)N_PAR * 72 * 2;
    /* 1: raw Q6_K */
    w_modes[1].present = 1; w_modes[1].type = QWEN4_GGML_Q6_K; w_modes[1].rows = N_PAR; w_modes[1].cols = K;
    w_modes[1].buf = b_wq6k; w_modes[1].nbytes = (int64_t)N_PAR * 105 * 2;
    /* 2: raw Q8_0 */
    w_modes[2].present = 1; w_modes[2].type = QWEN4_GGML_Q8_0; w_modes[2].rows = N_PAR; w_modes[2].cols = K;
    w_modes[2].buf = b_wq8; w_modes[2].nbytes = (int64_t)N_PAR * 8 * 17 * 2;
    /* 3: planar Q4S4 (with raw buf NULL just like clear_tmp_buf_if_repacked!) */
    w_modes[3].present = 1; w_modes[3].type = QWEN4_GGML_Q4_K; w_modes[3].rows = N_PAR; w_modes[3].cols = K;
    w_modes[3].q4s4_buf = b_wq4s4; w_modes[3].q4s4_nbytes = (int64_t)(N_PAR / 4) * 148 * 4;
    /* 4: planar Q6S4 */
    w_modes[4].present = 1; w_modes[4].type = QWEN4_GGML_Q6_K; w_modes[4].rows = N_PAR; w_modes[4].cols = K;
    w_modes[4].q6s4_buf = b_wq6s4; w_modes[4].q6s4_nbytes = (int64_t)(N_PAR / 4) * 212 * 4;
    /* 5: planar Q8S */
    w_modes[5].present = 1; w_modes[5].type = QWEN4_INTERNAL_Q8S; w_modes[5].rows = N_PAR; w_modes[5].cols = K;
    w_modes[5].buf = b_wq8s; w_modes[5].nbytes = (int64_t)N_PAR * K;
    w_modes[5].ds_buf = b_wds8; w_modes[5].ds_nbytes = (int64_t)N_PAR * 8 * 2;

    /* Reference weights using raw buffers for full-tile fallback comparison */
    const Q4GpuWeight *ref_map[6] = { &w_modes[0], &w_modes[1], &w_modes[2], &w_modes[0], &w_modes[1], &w_modes[2] };

    for (int mi = 0; mi < 5; mi++) {
        int M = m_list[mi];
        for (int wi = 0; wi < 6; wi++) {
            uint64_t f_before = s->ac07_mma_fewrow_launches;
            uint64_t m_before = s->ac07_mul_mm_launches;
            setenv("PSIONIC_METAL_MMA_ROWS_MAX", "64", 1);

            PmBatch b1 = NULL;
            if (pm_begin(&b1) != PM_OK) goto restore_mma;
            PmStatus s1 = encode_linear_raw(s, b1, &w_modes[wi], b_x, 0, b_y_got, 0, M, 0);
            double gs = 0.0;
            if (s1 != PM_OK || pm_wait(b1, &gs) != PM_OK) {
                if (s1 != PM_OK) pm_abort(b1);
                set_err_str(err, err_bytes, "fewrow launch failed M=%d wi=%d: %s", M, wi, pm_log());
                goto restore_mma;
            }
            if (s->ac07_mma_fewrow_launches != f_before + 1 || s->ac07_mul_mm_launches != m_before) {
                set_err_str(err, err_bytes, "expected fewrow launch for M=%d wi=%d", M, wi);
                goto restore_mma;
            }

            /* 1a. Exact FP32 simdgroup_float8x8 MMA oracle (`K_MMA_Q46` / `K_MMA_ANY` 64x32 tile) -> < 1e-4f! */
            PmBatch b_fp32 = NULL;
            if (pm_begin(&b_fp32) != PM_OK) goto restore_mma;
            const Q4GpuWeight *rw = ref_map[wi];
            int r_t32 = (N_PAR + 31) / 32;
            int t_t64 = (M + 63) / 64;
            PmStatus s_fp32 = PM_OK;
            if (rw->type == QWEN4_GGML_Q4_K || rw->type == QWEN4_GGML_Q6_K) {
                PmArg a46[8] = {
                    arg_i(rw->type), arg_i(N_PAR), arg_i(K), arg_i(M), arg_i(0),
                    arg_v16(rw->buf, 0, rw->nbytes / 2),
                    arg_v32(b_x, 0, (int64_t)M * K),
                    arg_v32(b_y_ref, 0, (int64_t)M * N_PAR)
                };
                s_fp32 = pm_launch(b_fp32, s->kernels[K_MMA_Q46], (int64_t)t_t64 * r_t32, 128, 128, a46, 8);
            } else {
                PmArg a_any[9] = {
                    arg_i(rw->type), arg_i(N_PAR), arg_i(K), arg_i(M), arg_i(0),
                    arg_v16(rw->buf, 0, rw->nbytes / 2),
                    arg_v32(s->grids_buf, 0, QWEN4_GRID_TOTAL_U32),
                    arg_v32(b_x, 0, (int64_t)M * K),
                    arg_v32(b_y_ref, 0, (int64_t)M * N_PAR)
                };
                s_fp32 = pm_launch(b_fp32, s->kernels[K_MMA_ANY], (int64_t)t_t64 * r_t32, 128, 128, a_any, 9);
            }
            if (s_fp32 != PM_OK || pm_wait(b_fp32, &gs) != PM_OK) {
                if (s_fp32 != PM_OK) pm_abort(b_fp32);
                set_err_str(err, err_bytes, "ref simdgroup_float8x8 launch failed M=%d wi=%d: %s", M, wi, pm_log());
                goto restore_mma;
            }

            const float *yg = (const float *)pm_contents(b_y_got);
            const float *yr = (const float *)pm_contents(b_y_ref);
            for (int i = 0; i < M * N_PAR; i++) {
                float diff = fabsf(yg[i] - yr[i]);
                if (!(diff < 1e-4f)) {
                    set_err_str(err, err_bytes, "FP32 MMA parity mismatch M=%d wi=%d idx=%d got=%g ref=%g diff=%g",
                                M, wi, i, (double)yg[i], (double)yr[i], (double)diff);
                    goto restore_mma;
                }
            }

            /* 1b. Also verify PSIONIC_METAL_MMA_ROWS_MAX=16 routes encode_linear_raw to full-tile mul_mm! */
            setenv("PSIONIC_METAL_MMA_ROWS_MAX", "16", 1);
            uint64_t m_b2 = s->ac07_mul_mm_launches;
            PmBatch b2 = NULL;
            if (pm_begin(&b2) != PM_OK) goto restore_mma;
            PmStatus s2 = encode_linear_raw(s, b2, ref_map[wi], b_x, 0, b_y_ref, 0, M, 0);
            if (s2 != PM_OK || pm_wait(b2, &gs) != PM_OK) {
                if (s2 != PM_OK) pm_abort(b2);
                set_err_str(err, err_bytes, "ref mul_mm launch failed M=%d wi=%d: %s", M, wi, pm_log());
                goto restore_mma;
            }
            if (s->ac07_mul_mm_launches != m_b2 + 1) {
                set_err_str(err, err_bytes, "expected mul_mm launch when ROWS_MAX=16 for M=%d wi=%d", M, wi);
                goto restore_mma;
            }
            for (int i = 0; i < M * N_PAR; i++) {
                float diff = fabsf(yg[i] - yr[i]);
                float tol  = 0.02f * fabsf(yg[i]) + 0.5f;
                if (!(diff < tol)) {
                    set_err_str(err, err_bytes, "BF16 mul_mm parity mismatch M=%d wi=%d idx=%d got=%g ref=%g diff=%g",
                                M, wi, i, (double)yg[i], (double)yr[i], (double)diff);
                    goto restore_mma;
                }
            }
            cases_done++;
        }
    }

    /* 2. Wide-matrix routing gates (`Q6_K <= 5,120` vs `> 5,120`; `Q8_0 <= 17,408` vs `> 17,408`; `Q4_K @ 17,472`; `ROWS_MAX=32` clamp) */
    setenv("PSIONIC_METAL_MMA_ROWS_MAX", "64", 1);
    struct {
        uint32_t qtype;
        PmBuffer buf;
        int      rows;
        int64_t  nbytes;
        int      M;
        const char *rmax_env;
        int      expect_fewrow;
    } gates[] = {
        { QWEN4_GGML_Q6_K, b_wq6k, 5120,  (int64_t)5120  * 105 * 2,   24, "64", 1 },
        { QWEN4_GGML_Q6_K, b_wq6k, 5184,  (int64_t)5184  * 105 * 2,   24, "64", 0 },
        { QWEN4_GGML_Q6_K, b_wq6k, 10240, (int64_t)10240 * 105 * 2,   24, "64", 0 },
        { QWEN4_GGML_Q8_0, b_wq8,  17408, (int64_t)17408 * 8 * 17 * 2,24, "64", 1 },
        { QWEN4_GGML_Q8_0, b_wq8,  17472, (int64_t)17472 * 8 * 17 * 2,24, "64", 0 },
        { QWEN4_GGML_Q4_K, b_wq4k, 17472, (int64_t)17472 * 72 * 2,    24, "64", 1 },
        { QWEN4_GGML_Q4_K, b_wq4k, 2048,  (int64_t)2048  * 72 * 2,    32, "32", 1 },
        { QWEN4_GGML_Q4_K, b_wq4k, 2048,  (int64_t)2048  * 72 * 2,    48, "32", 0 },
        { QWEN4_GGML_Q4_K, b_wq4k, 2048,  (int64_t)2048  * 72 * 2,    65, "64", 0 }
    };
    for (size_t gi = 0; gi < sizeof(gates) / sizeof(gates[0]); gi++) {
        setenv("PSIONIC_METAL_MMA_ROWS_MAX", gates[gi].rmax_env, 1);
        Q4GpuWeight gw;
        memset(&gw, 0, sizeof(gw));
        gw.present = 1;
        gw.type    = gates[gi].qtype;
        gw.rows    = gates[gi].rows;
        gw.cols    = K;
        gw.buf     = gates[gi].buf;
        gw.nbytes  = gates[gi].nbytes;

        uint64_t f0 = s->ac07_mma_fewrow_launches;
        uint64_t m0 = s->ac07_mul_mm_launches;
        PmBatch bg = NULL;
        if (pm_begin(&bg) != PM_OK) goto restore_mma;
        PmStatus st = encode_linear_raw(s, bg, &gw, b_x, 0, b_y_got, 0, gates[gi].M, 0);
        double gs = 0.0;
        if (st != PM_OK || pm_wait(bg, &gs) != PM_OK) {
            if (st != PM_OK) pm_abort(bg);
            set_err_str(err, err_bytes, "gate case %zu launch failed: %s", gi, pm_log());
            goto restore_mma;
        }
        int got_fewrow = (s->ac07_mma_fewrow_launches == f0 + 1 && s->ac07_mul_mm_launches == m0) ? 1 : 0;
        int got_mulmm  = (s->ac07_mma_fewrow_launches == f0 && s->ac07_mul_mm_launches == m0 + 1) ? 1 : 0;
        if (gates[gi].expect_fewrow ? !got_fewrow : !got_mulmm) {
            set_err_str(err, err_bytes, "gate case %zu (qtype=%u rows=%d M=%d rmax=%s) got_fewrow=%d expect=%d",
                        gi, gates[gi].qtype, gates[gi].rows, gates[gi].M, gates[gi].rmax_env,
                        got_fewrow, gates[gi].expect_fewrow);
            goto restore_mma;
        }
        cases_done++;
    }

    if (out_cases) *out_cases = cases_done;
    rc = 0;

restore_mma:
    if (had_rmax) setenv("PSIONIC_METAL_MMA_ROWS_MAX", saved_rmax, 1);
    else          unsetenv("PSIONIC_METAL_MMA_ROWS_MAX");
cleanup_mma:
    if (s) {
        if (s->dummy_buf) pm_free(s->dummy_buf);
        if (s->grids_buf) pm_free(s->grids_buf);
        if (s->x_bf16_scr) pm_free(s->x_bf16_scr);
        for (int i = 0; i < K_COUNT; i++) if (s->kernels[i]) pm_kernel_free(s->kernels[i]);
        free(s);
    }
    if (b_x) pm_free(b_x);
    if (b_y_got) pm_free(b_y_got);
    if (b_y_ref) pm_free(b_y_ref);
    if (b_wq4k) pm_free(b_wq4k);
    if (b_wq4s4) pm_free(b_wq4s4);
    if (b_wq6k) pm_free(b_wq6k);
    if (b_wq6s4) pm_free(b_wq6s4);
    if (b_wq8) pm_free(b_wq8);
    if (b_wq8s) pm_free(b_wq8s);
    if (b_wds8) pm_free(b_wds8);
    return rc;
}
