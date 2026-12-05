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
#include "cuda-host.h"
#include "qwen4-coax-bundle.h"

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
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#endif
#endif

#define Q4_MAX_BATCH       16
#define Q4_MAX_DRAFT       8
#define Q4_VERIFY_SLOTS    (Q4_MAX_DRAFT + 1)
#define Q4_ATTN_SPLITS     16
#define Q4_ARGMAX_CHUNKS   256
#define Q4_MAX_SNAPS       4
#define Q4_SNAP_KV_MAX_TOK 8192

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
    "q4_argmax_s2"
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
    256  /* q4_argmax_s2 */
};

typedef struct {
    PcBuffer       dev;          /* 0 when host_offloaded == 1 */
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
    Q4GpuTensor ffn_gate_shexp;
    Q4GpuTensor ffn_up_shexp;
    Q4GpuTensor ffn_down_shexp;
    Q4GpuTensor ffn_gate;
    Q4GpuTensor ffn_up;
    Q4GpuTensor ffn_down;

    Q4GpuTensor nextn_eh_proj;
    Q4GpuTensor nextn_hc_head_down;
    Q4GpuTensor nextn_hc_head_up;
} Q4CudaLayer;

typedef struct {
    int       valid;
    uint64_t  last_used;
    int       pos;
    int       mrope_pos;
    int       mtp_pos;
    int       mtp_mrope_pos;
    int32_t  *tokens;
    int32_t   ple_prev[QWEN4_MAX_PLE_NGRAM];
    float    *gdn_state;     /* [n_recr * gdn_layer_elems] */
    float    *gdn_conv_hist; /* [n_recr * conv_dim * 3] */
    float    *ple_conv_hist; /* [hc_dim * 9] */
    float    *mtp_h_nextn;   /* [hc_dim] */
    int32_t  *cell_pos3d;    /* [pos * 3] */
    int       has_kv_backup;
    uint16_t *kv_backup;     /* Optional host backup of [0..pos-1] FP16 KV + raw/pool indexer */
    size_t    kv_backup_bytes;
    int       has_logits;
    float    *logits;
} Q4PrefixSnap;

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
    PcStream          ple_stream;
    PcEvent           ple_event;

    int               max_ctx;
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
    PcBuffer          d_debug_qsa_cur;   /* [n_attn_trunk * n_embd] last token input per QSA slot */
    float            *debug_kpool_f32;   /* Host FP32 conversion scratch for qwen4_debug_qsa_kpool */
    uint16_t         *debug_kpool_u16;   /* Host FP16 download scratch for qwen4_debug_qsa_kpool */

    /* Lookup tables & F32 1D weight arena on GPU */
    PcBuffer          d_grids;
    PcBuffer          d_f32_arena;
    size_t            f32_arena_bytes;
    PcBuffer          output_hc_norm;

    /* Root trunk & optional mmproj GPU weights */
    Q4GpuTensor       tok_embd;
    Q4GpuTensor       output;
    Q4GpuTensor       output_hc_down;
    Q4GpuTensor       output_hc_up;
    Q4CudaLayer       layers[QWEN4_MAX_LAYERS];
    PcBuffer          d_mmproj_blob;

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

    /* Zero-VRAM Layer-1 PLE host-pinned buffer + GPU receive buffer */
    float            *ple_host_pinned;    /* [Q4_MAX_BATCH * n_embd] pinned host floats */
    PcBuffer          d_ple_emb;          /* [Q4_MAX_BATCH * n_embd] device floats */

    /* Persistent stateful GPU caches */
    PcBuffer          d_kv_k[QWEN4_MAX_LAYERS];       /* FP16 [max_ctx * n_head_kv * head_dim] per QSA/MTP slot */
    PcBuffer          d_kv_v[QWEN4_MAX_LAYERS];       /* FP16 [max_ctx * n_head_kv * head_dim] */
    PcBuffer          d_idx_k_raw[QWEN4_MAX_LAYERS];  /* FP16 [max_ctx * idx_dim] */
    PcBuffer          d_idx_k_pool[QWEN4_MAX_LAYERS]; /* FP16 [(max_ctx/4 + 1) * idx_dim] */
    PcBuffer          d_cell_pos3d;                   /* int32 [(max_ctx + Q4_MAX_BATCH) * 3] trunk M-RoPE coords */
    PcBuffer          d_mtp_cell_pos3d;               /* int32 [(max_ctx + Q4_MAX_BATCH) * 3] MTP M-RoPE coords */
    PcBuffer          d_gdn_state;                    /* FP32 [n_recr_trunk * 32 * 128 * 128] */
    PcBuffer          d_gdn_conv_hist;                /* FP32 [n_recr_trunk * 8192 * 3] */
    PcBuffer          d_ple_conv_hist;                /* FP32 [8192 * 9] */
    PcBuffer          d_mtp_h_nextn;                  /* FP32 [8192] */

    /* MTP speculative verification ring (`Q4_VERIFY_SLOTS = 9` steps) */
    PcBuffer          d_ring_gdn_state;     /* [n_recr_trunk * Q4_VERIFY_SLOTS * 32 * 128 * 128] */
    PcBuffer          d_ring_gdn_conv_hist; /* [n_recr_trunk * Q4_VERIFY_SLOTS * 8192 * 3] */
    PcBuffer          d_ring_ple_conv_hist; /* [Q4_VERIFY_SLOTS * 8192 * 9] */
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

    PcBuffer          d_moe_logits;    /* float [Q4_MAX_BATCH * 256] */
    PcBuffer          d_moe_ids;       /* int32 [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_wts;       /* float [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_hidden;    /* float [Q4_MAX_BATCH * 8 * n_ff_exp] */
    PcBuffer          d_shexp_gate;    /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_up;      /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_mid;     /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_out;     /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_shexp_inpg;    /* float [Q4_MAX_BATCH] */

    PcBuffer          d_mtp_enorm;     /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_mtp_hnorm;     /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_mtp_eh_cat;    /* float [Q4_MAX_BATCH * hc * 2 * n_embd] */

    PcBuffer          d_logits;        /* float [Q4_VERIFY_SLOTS * vocab_size] */
    PcBuffer          d_argmax_vals;   /* float [Q4_ARGMAX_CHUNKS] */
    PcBuffer          d_argmax_ids;    /* int32 [Q4_ARGMAX_CHUNKS] */
    PcBuffer          d_argmax_out;    /* int32 [1] */

    float            *h_logits;        /* Pinned [Q4_VERIFY_SLOTS * vocab_size] */
    int32_t          *h_step_meta;     /* Pinned [8] int32 (tok_id + pos3d[4]) */
    int               logits_valid;
    int               logits_synced;
    int               logits_slot;     /* Active slot in d_logits / h_logits (0 normally, 0..K after verify) */

    /* Optional CUDA Graph single-token decode tail (`blk.1..39 + head`) */
    int               use_cuda_graph;
    PcGraph           decode_graph;
    int               graph_dense_mode;
    int               graph_btiles;

    /* Prefix cache snapshots */
    uint64_t          snap_clock;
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
    int                    lora_in_dispatch;
    char                   active_lora_id[128];
    char                   active_lora_path[1024];
    float                  active_lora_scale;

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

static int q4_call_s(Qwen4Session *s, Q4KId kid, int64_t items, int nargs, const PcArg *args, PcStream st_override) {
    if (items <= 0) return 0;
    PcStream st = st_override ? st_override : s->stream;
    int th = g_q4_kthreads[kid];
    PcStatus rc = (th > 1)
        ? pc_launch_groups(s->kernels[kid], items, th, args, nargs, st)
        : pc_launch(s->kernels[kid], items, 256, args, nargs, st);
    if (rc != PC_OK) {
        q4_sess_err(s, "CUDA kernel %s failed: %s", g_q4_knames[kid], pc_log());
        return 1;
    }
    return 0;
}

static int q4_call(Qwen4Session *s, Q4KId kid, int64_t items, int nargs, const PcArg *args) {
    return q4_call_s(s, kid, items, nargs, args, s->stream);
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
        snprintf(lbl[idx].pci_id, sizeof(lbl[idx].pci_id), "0x%04llx", (unsigned long long)(dev > 0 ? dev : 0));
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
        snprintf(dv->name, sizeof dv->name, "%s", labels[r].name[0] ? labels[r].name : "GPU");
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
    if (pc_kernel(mod, "q4_dequant_row", &k_deq) != PC_OK ||
        pc_kernel(mod, "q4_mmvq", &k_mmvq) != PC_OK ||
        pc_kernel(mod, "q4_mmvq_1r", &k_mmvq_1r) != PC_OK ||
        pc_kernel(mod, "q4_mmvq_nb8", &k_mmvq_nb8) != PC_OK) {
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

    const int ROWS = 19, COLS = 512, NB = 5;
    size_t grid_u32 = 0;
    const uint32_t *grids = qwen4_type_grid_table(&grid_u32);
    PcBuffer d_grids = 0, d_w = 0, d_deq = 0, d_x = 0, d_y1 = 0, d_y1r = 0, d_ynb = 0;
    uint8_t *raw = (uint8_t *)malloc((size_t)ROWS * (size_t)COLS * 4);
    float *cpu_deq = (float *)malloc((size_t)ROWS * (size_t)COLS * sizeof(float));
    float *gpu_deq = (float *)malloc((size_t)ROWS * (size_t)COLS * sizeof(float));
    float *h_x     = (float *)malloc((size_t)NB * (size_t)COLS * sizeof(float));
    float *h_y1    = (float *)malloc((size_t)ROWS * sizeof(float));
    float *h_y1r   = (float *)malloc((size_t)ROWS * sizeof(float));
    float *h_ynb   = (float *)malloc((size_t)NB * (size_t)ROWS * sizeof(float));
    int rc = 1;

    if (!raw || !cpu_deq || !gpu_deq || !h_x || !h_y1 || !h_y1r || !h_ynb) {
        q4_set_err(err, err_bytes, "out of host memory in selftest");
        goto done;
    }
    if (pc_alloc(grid_u32 * sizeof(uint32_t), &d_grids) != PC_OK ||
        pc_alloc((size_t)ROWS * (size_t)COLS * 4, &d_w) != PC_OK ||
        pc_alloc((size_t)ROWS * (size_t)COLS * sizeof(float), &d_deq) != PC_OK ||
        pc_alloc((size_t)NB * (size_t)COLS * sizeof(float), &d_x) != PC_OK ||
        pc_alloc((size_t)ROWS * sizeof(float), &d_y1) != PC_OK ||
        pc_alloc((size_t)ROWS * sizeof(float), &d_y1r) != PC_OK ||
        pc_alloc((size_t)NB * (size_t)ROWS * sizeof(float), &d_ynb) != PC_OK ||
        pc_upload(d_grids, grids, grid_u32 * sizeof(uint32_t), st) != PC_OK) {
        q4_set_err(err, err_bytes, "CUDA alloc/upload failed in selftest: %s", pc_log());
        goto done;
    }

    for (int i = 0; i < NB * COLS; i++) {
        h_x[i] = sinf((float)(i + 1) * 0.137f) * 0.5f;
    }
    if (pc_upload(d_x, h_x, (size_t)NB * (size_t)COLS * sizeof(float), st) != PC_OK) goto done;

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
            pc_launch_groups(k_mmvq, (ROWS + 15) / 16, 128, a_m1, 10, st) != PC_OK ||
            pc_launch_groups(k_mmvq_1r, ROWS, 128, a_m1r, 10, st) != PC_OK ||
            pc_launch_groups(k_mmvq_nb8, ((ROWS + 7) / 8) * ((NB + 7) / 8), 128, a_mnb, 11, st) != PC_OK ||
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
    }
    rc = 0;

done:
    if (d_ynb)   pc_free(d_ynb);
    if (d_y1r)   pc_free(d_y1r);
    if (d_y1)    pc_free(d_y1);
    if (d_x)     pc_free(d_x);
    if (d_deq)   pc_free(d_deq);
    if (d_w)     pc_free(d_w);
    if (d_grids) pc_free(d_grids);
    free(h_ynb); free(h_y1r); free(h_y1); free(h_x);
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
    if (t && t->dev && !t->aliased) {
        pc_free(t->dev);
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

static void q4_destroy_decode_graph(Qwen4Session *s) {
    if (s && s->decode_graph) {
        pc_graph_free(s->decode_graph);
        s->decode_graph = NULL;
    }
    if (s) {
        s->graph_dense_mode = -1;
        s->graph_btiles = -1;
    }
}

static void q4_free_snap(Q4PrefixSnap *sn) {
    if (!sn) return;
    free(sn->tokens);
    free(sn->gdn_state);
    free(sn->gdn_conv_hist);
    free(sn->ple_conv_hist);
    free(sn->mtp_h_nextn);
    free(sn->cell_pos3d);
    free(sn->kv_backup);
    free(sn->logits);
    memset(sn, 0, sizeof *sn);
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    qwen4_session_unload_lora(s);
    q4_destroy_decode_graph(s);
    if (s->stream) pc_sync_stream(s->stream);
    if (s->ple_stream) pc_sync_stream(s->ple_stream);

    for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap(&s->snaps[i]);
    free(s->live_tokens);
    free(s->debug_kpool_f32);
    free(s->debug_kpool_u16);

    q4_free_gpu_tensor(&s->tok_embd);
    q4_free_gpu_tensor(&s->output);
    q4_free_gpu_tensor(&s->output_hc_down);
    q4_free_gpu_tensor(&s->output_hc_up);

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
    Q4_FREE_DEV(d_mmproj_blob);
    Q4_FREE_DEV(d_exp_stage_gu);
    Q4_FREE_DEV(d_exp_stage_up);
    Q4_FREE_DEV(d_exp_stage_down);
    Q4_FREE_DEV(d_exp_remap_ids);
    Q4_FREE_DEV(d_moe_full_stage);
    Q4_FREE_DEV(d_ple_emb);
    for (int i = 0; i < QWEN4_MAX_LAYERS; i++) {
        Q4_FREE_DEV(d_kv_k[i]);
        Q4_FREE_DEV(d_kv_v[i]);
        Q4_FREE_DEV(d_idx_k_raw[i]);
        Q4_FREE_DEV(d_idx_k_pool[i]);
    }
    Q4_FREE_DEV(d_cell_pos3d);
    Q4_FREE_DEV(d_mtp_cell_pos3d);
    Q4_FREE_DEV(d_gdn_state);
    Q4_FREE_DEV(d_gdn_conv_hist);
    Q4_FREE_DEV(d_ple_conv_hist);
    Q4_FREE_DEV(d_mtp_h_nextn);
    Q4_FREE_DEV(d_ring_gdn_state);
    Q4_FREE_DEV(d_ring_gdn_conv_hist);
    Q4_FREE_DEV(d_ring_ple_conv_hist);
    Q4_FREE_DEV(d_ring_trunk_hc);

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
    Q4_FREE_DEV(d_moe_hidden);
    Q4_FREE_DEV(d_shexp_gate);
    Q4_FREE_DEV(d_shexp_up);
    Q4_FREE_DEV(d_shexp_mid);
    Q4_FREE_DEV(d_shexp_out);
    Q4_FREE_DEV(d_shexp_inpg);
    Q4_FREE_DEV(d_mtp_enorm);
    Q4_FREE_DEV(d_mtp_hnorm);
    Q4_FREE_DEV(d_mtp_eh_cat);
    Q4_FREE_DEV(d_logits);
    Q4_FREE_DEV(d_argmax_vals);
    Q4_FREE_DEV(d_argmax_ids);
    Q4_FREE_DEV(d_argmax_out);
    Q4_FREE_DEV(d_debug_qsa_cur);
#undef Q4_FREE_DEV

    if (s->ple_host_pinned)    pc_host_free(s->ple_host_pinned);
    if (s->h_logits)           pc_host_free(s->h_logits);
    if (s->h_step_meta)        pc_host_free(s->h_step_meta);
    if (s->h_exp_stage_pinned) pc_host_free(s->h_exp_stage_pinned);
    if (s->h_exp_ids_pinned)   pc_host_free(s->h_exp_ids_pinned);

    if (s->ple_event)  pc_destroy_event(s->ple_event);
    if (s->ple_stream) pc_destroy_stream(s->ple_stream);
    if (s->stream)     pc_destroy_stream(s->stream);
    if (s->module)     pc_unload(s->module);

    if (s->vision_ready) qwen4_vision_free(&s->vision);
    if (s->tok_ready) qwen4_tokenizer_free(&s->tok);
    qwen4_gguf_close(&s->gguf);
    free(s);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    s->pos = 0;
    s->mrope_pos = 0;
    s->mtp_pos = 0;
    s->mtp_mrope_pos = 0;
    s->live_len = 0;
    s->logits_valid = 0;
    s->logits_synced = 0;
    s->logits_slot = 0;
    for (int i = 0; i < QWEN4_MAX_PLE_NGRAM; i++) s->ple_prev[i] = -1;

    size_t gdn_st_words = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_words = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_words = (size_t)hp->hc_dim * 9ULL;
    if (s->d_gdn_state && gdn_st_words)     pc_fill(s->d_gdn_state, 0, gdn_st_words, s->stream);
    if (s->d_gdn_conv_hist && gdn_ch_words) pc_fill(s->d_gdn_conv_hist, 0, gdn_ch_words, s->stream);
    if (s->d_ple_conv_hist && ple_ch_words) pc_fill(s->d_ple_conv_hist, 0, ple_ch_words, s->stream);
    if (s->d_mtp_h_nextn)                   pc_fill(s->d_mtp_h_nextn, 0, (size_t)hp->hc_dim, s->stream);
    pc_sync_stream(s->stream);
}

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    if (out) *out = NULL;
    if (!opts || !opts->gguf_path || !opts->gguf_path[0] || !out) {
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

    q4_emit_startup_status("Opening CUDA GPU…", "Initializing NVIDIA CUDA driver");
    if (pc_open(&s->dev_info) != PC_OK) {
        q4_set_err(err, err_bytes, "CUDA device unavailable: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    q4_emit_startup_status("Loading Qwen4 weights…", "%s · mapping GGUF shards & PLE table",
                           s->dev_info.name[0] ? s->dev_info.name : "NVIDIA CUDA");
    int admit = qwen4_gguf_open(opts->gguf_path, &s->gguf, err, err_bytes);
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
        pc_stream(&s->ple_stream) != PC_OK ||
        pc_event(&s->ple_event) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to create CUDA streams/events: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    s->disable_qsa = opts->disable_qsa ? 1 : 0;
    s->draft_k_default = (opts->draft_k > 0) ? (opts->draft_k > Q4_MAX_DRAFT ? Q4_MAX_DRAFT : opts->draft_k) : 0;
    const char *no_mtp_env = getenv("QWEN4_CUDA_NO_MTP");
    s->mtp_loaded = (hp->n_layer_nextn > 0 && !(no_mtp_env && atoi(no_mtp_env) != 0)) ? 1 : 0;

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

    /* Compute KV, recurrent, ring, and scratchpad VRAM bytes */
    size_t kv_per_layer = (size_t)(s->max_ctx + Q4_MAX_BATCH) * (size_t)hp->n_head_kv * (size_t)hp->key_length * 2ULL;
    size_t idx_raw_per_layer = (size_t)(s->max_ctx + Q4_MAX_BATCH) * (size_t)hp->indexer_key_length * 2ULL;
    size_t idx_pool_per_layer = (size_t)((s->max_ctx + Q4_MAX_BATCH) / 4 + 4) * (size_t)hp->indexer_key_length * 2ULL;
    size_t total_kv_qsa_bytes = (size_t)s->n_attn_all * (2ULL * kv_per_layer + idx_raw_per_layer + idx_pool_per_layer) +
                                2ULL * (size_t)(s->max_ctx + Q4_MAX_BATCH) * 3ULL * sizeof(int32_t);

    size_t gdn_state_bytes = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                             (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * sizeof(float);
    size_t gdn_conv_bytes  = (size_t)s->n_recr_trunk * 8192ULL * 3ULL * sizeof(float);
    size_t ple_conv_bytes  = (size_t)hp->hc_dim * 9ULL * sizeof(float);
    size_t ring_bytes = 0;
    if (s->mtp_loaded) {
        ring_bytes = (size_t)Q4_VERIFY_SLOTS * (gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + (size_t)hp->hc_dim * sizeof(float));
    }
    size_t total_recr_bytes = gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + (size_t)hp->hc_dim * sizeof(float) + ring_bytes;
    size_t est_scratch_bytes = 128ULL * 1024ULL * 1024ULL;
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

    size_t non_moe_need = (size_t)fixed_gpu_weights + total_kv_qsa_bytes + total_recr_bytes + est_scratch_bytes + safety_margin;
    uint8_t offload_layer[QWEN4_MAX_LAYERS];
    memset(offload_layer, 0, sizeof offload_layer);
    uint64_t total_moe_all = 0;
    for (int il = 0; il < n_layers_load; il++) total_moe_all += layer_moe_bytes[il];

    uint64_t resident_moe_bytes = 0;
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

    uint64_t mmproj_vram_bytes = 0;
    if (s->mmproj_loaded && s->gguf.mmproj_gpu_bytes > 0) {
        size_t cur_free = 0, cur_tot = 0;
        pc_memory(&cur_free, &cur_tot);
        if (cur_free > total_kv_qsa_bytes + total_recr_bytes + est_scratch_bytes + safety_margin + (size_t)s->gguf.mmproj_gpu_bytes) {
            if (pc_alloc((size_t)s->gguf.mmproj_gpu_bytes, &s->d_mmproj_blob) == PC_OK) {
                mmproj_vram_bytes = s->gguf.mmproj_gpu_bytes;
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
            pc_host_alloc(Q4_MAX_BATCH * 32 * sizeof(int32_t), (void **)&s->h_exp_ids_pinned) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate hybrid MoE staging buffers: %s", pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }

    /* Allocate zero-VRAM PLE pinned host gather buffer + tiny GPU receive slice */
    size_t ple_batch_bytes = (size_t)Q4_MAX_BATCH * (size_t)hp->n_embd * sizeof(float);
    if (pc_host_alloc(ple_batch_bytes, (void **)&s->ple_host_pinned) != PC_OK ||
        pc_alloc(ple_batch_bytes, &s->d_ple_emb) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate pinned PLE gather buffers: %s", pc_log());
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
    if (pc_alloc((size_t)(s->max_ctx + Q4_MAX_BATCH) * 3ULL * sizeof(int32_t), &s->d_cell_pos3d) != PC_OK ||
        pc_alloc((size_t)(s->max_ctx + Q4_MAX_BATCH) * 3ULL * sizeof(int32_t), &s->d_mtp_cell_pos3d) != PC_OK ||
        (gdn_state_bytes && pc_alloc(gdn_state_bytes, &s->d_gdn_state) != PC_OK) ||
        (gdn_conv_bytes && pc_alloc(gdn_conv_bytes, &s->d_gdn_conv_hist) != PC_OK) ||
        (ple_conv_bytes && pc_alloc(ple_conv_bytes, &s->d_ple_conv_hist) != PC_OK) ||
        pc_alloc((size_t)hp->hc_dim * sizeof(float), &s->d_mtp_h_nextn) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate recurrent/PLE state buffers: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }
    if (s->mtp_loaded) {
        if ((gdn_state_bytes && pc_alloc((size_t)Q4_VERIFY_SLOTS * gdn_state_bytes, &s->d_ring_gdn_state) != PC_OK) ||
            (gdn_conv_bytes && pc_alloc((size_t)Q4_VERIFY_SLOTS * gdn_conv_bytes, &s->d_ring_gdn_conv_hist) != PC_OK) ||
            (ple_conv_bytes && pc_alloc((size_t)Q4_VERIFY_SLOTS * ple_conv_bytes, &s->d_ring_ple_conv_hist) != PC_OK) ||
            pc_alloc((size_t)Q4_VERIFY_SLOTS * (size_t)hp->hc_dim * sizeof(float), &s->d_ring_trunk_hc) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate MTP verify ring: %s", pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }

    /* Allocate scratchpad buffers (`Q4_MAX_BATCH = 16`) */
    size_t B = Q4_MAX_BATCH;
    size_t n_embd = (size_t)hp->n_embd;
    size_t hc = (size_t)hp->hc_count;
    size_t hc_dim = (size_t)hp->hc_dim;
    size_t hc_lr = (size_t)hp->hc_lowrank;
    size_t n_ff_exp = (size_t)(hp->n_ff_exp > 0 ? hp->n_ff_exp : 512);
    size_t n_ff_sh  = (hp->n_ff_shexp > 0) ? (size_t)hp->n_ff_shexp : n_ff_exp;
    s->score_stride = ((s->max_ctx + Q4_MAX_BATCH) / 4) + 16;
    s->sel_stride   = (s->disable_qsa ? (s->max_ctx + Q4_MAX_BATCH) : ((int)hp->indexer_top_k + 16));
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

    Q4_ALLOC_SCR(d_attn_k_in,     B * (size_t)(hp->n_head_kv * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_v_in,     B * (size_t)(hp->n_head_kv * hp->value_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_q,        B * (size_t)(hp->n_head * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_gate,     B * (size_t)(hp->n_head * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_idx_k_raw_in,  B * (size_t)hp->indexer_key_length * sizeof(float));
    Q4_ALLOC_SCR(d_idx_q_raw,     B * (size_t)(hp->indexer_head_count * hp->indexer_key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_idx_q_rot,     B * (size_t)(hp->indexer_head_count * hp->indexer_key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_qsa_scores,    B * (size_t)s->score_stride * sizeof(float));
    Q4_ALLOC_SCR(d_sel_indices,   B * (size_t)s->sel_stride * sizeof(int32_t));
    Q4_ALLOC_SCR(d_sel_counts,    B * sizeof(int32_t));
    Q4_ALLOC_SCR(d_sk_max,        B * (size_t)hp->n_head * Q4_ATTN_SPLITS * sizeof(float));
    Q4_ALLOC_SCR(d_sk_sum,        B * (size_t)hp->n_head * Q4_ATTN_SPLITS * sizeof(float));
    Q4_ALLOC_SCR(d_sk_out,        B * (size_t)(hp->n_head * Q4_ATTN_SPLITS * hp->value_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_cur,      B * (size_t)(hp->n_head * hp->value_length) * sizeof(float));

    Q4_ALLOC_SCR(d_moe_logits,    B * (size_t)(hp->n_expert > 0 ? hp->n_expert : 16) * sizeof(float));
    Q4_ALLOC_SCR(d_moe_ids,       B * 32ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_moe_wts,       B * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_moe_hidden,    B * (size_t)(hp->n_expert_used > 0 ? hp->n_expert_used : 1) * n_ff_exp * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_gate,    B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_up,      B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_mid,     B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_out,     B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_inpg,    B * sizeof(float));

    Q4_ALLOC_SCR(d_mtp_enorm,     B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_hnorm,     B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_eh_cat,    B * hc * 2ULL * n_embd * sizeof(float));

    Q4_ALLOC_SCR(d_logits,        (size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab * sizeof(float));
    Q4_ALLOC_SCR(d_argmax_vals,   Q4_ARGMAX_CHUNKS * sizeof(float));
    Q4_ALLOC_SCR(d_argmax_ids,    Q4_ARGMAX_CHUNKS * sizeof(int32_t));
    Q4_ALLOC_SCR(d_argmax_out,    4 * sizeof(int32_t));
    Q4_ALLOC_SCR(d_debug_qsa_cur, (size_t)(s->n_attn_trunk > 0 ? s->n_attn_trunk : 1) * n_embd * sizeof(float));
#undef Q4_ALLOC_SCR

    if (pc_host_alloc((size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab * sizeof(float), (void **)&s->h_logits) != PC_OK ||
        pc_host_alloc(16 * sizeof(int32_t), (void **)&s->h_step_meta) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate pinned logits/meta buffers: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    s->live_tokens = (int32_t *)calloc((size_t)(s->max_ctx + Q4_MAX_BATCH), sizeof(int32_t));
    if (!s->live_tokens) {
        q4_set_err(err, err_bytes, "out of host memory for token tracker");
        qwen4_session_close(s);
        return 1;
    }

    const char *graph_env = getenv("QWEN4_CUDA_GRAPH");
    s->use_cuda_graph = (s->offloaded_moe_layers == 0 && (!graph_env || atoi(graph_env) != 0)) ? 1 : 0;

    /* Populate truthful Qwen4EngineBudget (ple_mmap_mb stays on host: 0 MB on GPU!) */
    uint64_t gpu_weights_actual = fixed_gpu_weights + resident_moe_bytes + (uint64_t)s->f32_arena_bytes + mmproj_vram_bytes;
    size_t stage_gpu = s->offloaded_moe_layers > 0 ? (3ULL * s->exp_stage_cap_bytes + s->moe_full_stage_bytes) : 0;
    size_t after_free = 0, after_total = 0;
    pc_memory(&after_free, &after_total);

    s->budget.device_ram_mb      = (int64_t)(total_vram >> 20);
    s->budget.os_reserve_mb      = (int64_t)((total_vram > free_vram ? (total_vram - free_vram) : 0) >> 20);
    s->budget.gpu_weights_mb     = (int64_t)((gpu_weights_actual + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.ple_mmap_mb        = (int64_t)((s->gguf.ple_mmap_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.kv_qsa_cache_mb    = (int64_t)((total_kv_qsa_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.recurrent_state_mb = (int64_t)((total_recr_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.scratchpad_mb      = (int64_t)(((scratch_actual + stage_gpu + ple_batch_bytes) + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.total_gpu_mb       = s->budget.gpu_weights_mb + s->budget.kv_qsa_cache_mb +
                                   s->budget.recurrent_state_mb + s->budget.scratchpad_mb;
    s->budget.headroom_mb        = (int64_t)(after_free >> 20);
    s->budget.max_context_len    = s->max_ctx;
    s->budget.mtp_loaded         = s->mtp_loaded;
    s->budget.mmproj_loaded      = s->mmproj_loaded;
    s->allocated_gpu_bytes       = gpu_weights_actual + (uint64_t)total_kv_qsa_bytes +
                                   (uint64_t)total_recr_bytes + (uint64_t)(scratch_actual + stage_gpu + ple_batch_bytes);

    qwen4_session_reset(s);
    q4_emit_startup_status("Qwen4 35B-A3B ready", "%lld MB GPU · %lld MB host PLE · %d ctx · MTP K=%d",
                           (long long)s->budget.total_gpu_mb, (long long)s->budget.ple_mmap_mb,
                           s->max_ctx, s->mtp_loaded ? s->draft_k_default : 0);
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
int                       qwen4_session_mtp_ready(const Qwen4Session *s)   { return s ? s->mtp_loaded : 0; }
int                       qwen4_session_vision_ready(const Qwen4Session *s){ return s ? s->vision_ready : 0; }
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s)     { return s ? (int64_t)s->allocated_gpu_bytes : 0; }

/* ---- Core CUDA forward subroutines ---- */

typedef struct {
    const Q4GpuTensor *target;
    Q4GpuTensor        w_a;
    Q4GpuTensor        w_b;
} Q4CudaLoraBind;

static int q4_launch_mm_raw(Qwen4Session *s, const Q4GpuTensor *W, PcBuffer d_x, uint64_t x_byte_off,
                            PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out, int add_out) {
    if (!W || !W->present || n_tokens <= 0) return 0;
    int64_t rows = W->rows;
    int64_t cols = W->cols;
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
            return q4_call(s, Q4K_MMVQ, (rows + 15) / 16, 10, args);
        }
    }

    if (rows <= 64) {
        PcArg args[10] = {
            a_int(rows), a_int(cols), a_int((int64_t)W->qtype), a_int(W->row_bytes),
            a_f32(scale_out), a_int(add_out),
            a_view(W->dev, 0, W->u16_count), a_view(s->d_grids, 0, grid_cnt),
            a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
            a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
        };
        return q4_call(s, Q4K_MMVQ_1R, (int64_t)n_tokens * rows, 10, args);
    }

    int64_t rtiles = (rows + 7) / 8;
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

static int q4_launch_mm(Qwen4Session *s, const Q4GpuTensor *W, PcBuffer d_x, uint64_t x_byte_off,
                        PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out, int add_out) {
    int rc = q4_launch_mm_raw(s, W, d_x, x_byte_off, d_out, out_byte_off, n_tokens, scale_out, add_out);
    if (rc != 0 || s->n_lora_binds <= 0 || s->lora_in_dispatch || !s->d_lora_r) return rc;

    const Q4CudaLoraBind *binds = (const Q4CudaLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if (binds[i].target == W) {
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

    PcArg anorm[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_res_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(d_w_norm, 0, hc_dim),
        a_view(s->d_hc_xn, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, anorm)) return 1;

    if (has_inject && w_down_inj && w_down_inj->present) {
        int64_t stride = lr + hc;
        if (q4_launch_mm(s, w_down_inj, s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, inv_hc, 0)) return 1;
        int64_t tot = (int64_t)n_tokens * stride;
        PcArg asplit[8] = {
            a_int(tot), a_int(stride), a_int(lr), a_int(hc), a_int(1),
            a_view(s->d_hc_down_buf, 0, tot),
            a_view(s->d_hc_lo, 0, (int64_t)n_tokens * lr),
            a_view(d_inj_out, 0, (int64_t)n_tokens * hc)
        };
        if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
    } else {
        if (q4_launch_mm(s, w_down, s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, inv_hc, 0)) return 1;
        int64_t tot = (int64_t)n_tokens * lr;
        PcArg asplit[8] = {
            a_int(tot), a_int(lr), a_int(lr), a_int(hc), a_int(0),
            a_view(s->d_hc_down_buf, 0, tot),
            a_view(s->d_hc_lo, 0, tot),
            a_view(s->d_hc_inject, 0, (int64_t)n_tokens * hc)
        };
        if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
        if (has_inject && w_inj && w_inj->present) {
            if (q4_launch_mm(s, w_inj, s->d_hc_xn, 0, d_inj_out, 0, n_tokens, inv_hc, 0)) return 1;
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
    return q4_call(s, Q4K_HC_MIX_GATE, mix_tot, 6, amix);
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

    PcBuffer ring_buf = save_ring ? s->d_ring_ple_conv_hist : s->d_ple_conv_hist;
    int64_t ring_cnt  = save_ring ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim * 9) : (hc_dim * 9);
    PcArg aconv[10] = {
        a_int(hc_dim), a_int(n_tokens), a_int(save_ring),
        a_view(s->d_ple_conv_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->ple_conv1d, 0, hc_dim * 4),
        a_view(s->d_ple_conv_hist, 0, hc_dim * 9),
        a_view(ring_buf, 0, ring_cnt),
        a_view(d_res_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_ple_gated, 0, (int64_t)n_tokens * hc_dim),
        a_view(d_res_out, 0, (int64_t)n_tokens * hc_dim)
    };
    return q4_call(s, Q4K_PLE_CONV_RESIDUAL, hc_dim, 10, aconv);
}

static int q4_run_gdn_layer(Qwen4Session *s, const Q4CudaLayer *L, int n_tokens, int save_ring,
                            PcBuffer d_cur_in, PcBuffer d_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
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

    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv_gate, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
    } else {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->attn_gate, d_cur_in, 0, s->d_z_buf, 0, n_tokens, 1.0f, 0)) return 1;
    }

    int ba_merged = L->ssm_beta_alpha.present;
    int64_t ba_stride = ba_merged ? (2 * n_vh) : n_vh;
    int64_t alpha_off = ba_merged ? n_vh : 0;
    if (ba_merged) {
        if (q4_launch_mm(s, &L->ssm_beta_alpha, d_cur_in, 0, s->d_ba_buf, 0, n_tokens, 1.0f, 0)) return 1;
    } else {
        if (q4_launch_mm(s, &L->ssm_beta, d_cur_in, 0, s->d_ba_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ssm_alpha, d_cur_in, 0, s->d_alpha_buf, 0, n_tokens, 1.0f, 0)) return 1;
    }

    int rs = L->recr_slot;
    uint64_t ch_elems = (uint64_t)conv_dim * 3ULL;
    uint64_t st_elems = (uint64_t)n_vh * (uint64_t)hd * (uint64_t)hd;
    PcBuffer d_hist = s->d_gdn_conv_hist + (uint64_t)rs * ch_elems * sizeof(float);
    PcBuffer d_rhist = save_ring
        ? (s->d_ring_gdn_conv_hist + (uint64_t)rs * (uint64_t)Q4_VERIFY_SLOTS * ch_elems * sizeof(float))
        : d_hist;
    int64_t rhist_cnt = save_ring ? ((int64_t)Q4_VERIFY_SLOTS * (int64_t)ch_elems) : (int64_t)ch_elems;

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

    PcBuffer d_state = s->d_gdn_state + (uint64_t)rs * st_elems * sizeof(float);
    PcBuffer d_rstate = save_ring
        ? (s->d_ring_gdn_state + (uint64_t)rs * (uint64_t)Q4_VERIFY_SLOTS * st_elems * sizeof(float))
        : d_state;
    int64_t rstate_cnt = save_ring ? ((int64_t)Q4_VERIFY_SLOTS * (int64_t)st_elems) : (int64_t)st_elems;

    PcArg arec[22] = {
        a_int(n_kh), a_int(n_vh), a_int(hd), a_int(n_tokens),
        a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
        a_int(z_stride), a_int(z_off), a_f32(hp->rms_eps), a_int(save_ring),
        a_view(s->d_conv_out, 0, (int64_t)n_tokens * conv_dim),
        a_view(s->d_ba_buf, 0, (int64_t)n_tokens * ba_stride),
        a_view(s->d_alpha_buf, 0, (int64_t)n_tokens * n_vh),
        a_int(ba_merged ? 0 : 1),
        a_view(z_buf, 0, (int64_t)n_tokens * z_stride),
        a_view(L->ssm_a, 0, n_vh),
        a_view(L->ssm_dt_bias, 0, n_vh),
        a_view(L->ssm_norm, 0, hd),
        a_view(d_state, 0, (int64_t)st_elems),
        a_view(d_rstate, 0, rstate_cnt),
        a_view(s->d_gdn_out, 0, (int64_t)n_tokens * val_dim)
    };
    if (q4_call(s, Q4K_GDN_RECURRENCE, n_vh, 22, arec)) return 1;

    return q4_launch_mm(s, &L->ssm_out, s->d_gdn_out, 0, d_out, 0, n_tokens, 1.0f, 0);
}

static int q4_run_qsa_layer(Qwen4Session *s, const Q4CudaLayer *L, int il, int n_tokens,
                            int past_len, int dyn_graph_mode, int graph_btiles,
                            PcBuffer d_cell_pos, PcBuffer d_cur_in, PcBuffer d_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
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

    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
    } else {
        if (q4_launch_mm(s, &L->attn_q, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->attn_k, d_cur_in, 0, s->d_attn_k_in, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->attn_v, d_cur_in, 0, s->d_attn_v_in, 0, n_tokens, 1.0f, 0)) return 1;
    }

    int as = L->attn_slot;
    if (as >= 0 && as < s->n_attn_trunk && s->d_debug_qsa_cur) {
        PcArg adbg[5] = {
            a_int(hp->n_embd),
            a_int((int64_t)(n_tokens - 1) * hp->n_embd),
            a_int((int64_t)as * hp->n_embd),
            a_view(d_cur_in, 0, (int64_t)n_tokens * hp->n_embd),
            a_view(s->d_debug_qsa_cur, 0, (int64_t)s->n_attn_trunk * hp->n_embd)
        };
        if (q4_call(s, Q4K_COPY_F32, hp->n_embd, 5, adbg)) return 1;
    }
    int64_t kv_cap_elems   = (int64_t)(s->max_ctx + Q4_MAX_BATCH) * kv_dim;
    int64_t iraw_cap_elems = (int64_t)(s->max_ctx + Q4_MAX_BATCH) * idx_dim;
    int64_t ipool_cap_elems = (int64_t)((s->max_ctx + Q4_MAX_BATCH) / 4 + 4) * idx_dim;
    int64_t cpos_cap_elems = (int64_t)(s->max_ctx + Q4_MAX_BATCH) * 3;
    int64_t past_arg = dyn_graph_mode ? -1 : past_len;

    PcArg aprep[24] = {
        a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(rope_dim), a_int(s1), a_int(s2),
        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
        a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off),
        a_int(past_arg),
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
    if (q4_call(s, Q4K_ATTN_PREP_QKV, (int64_t)n_tokens * (n_head + n_head_kv), 24, aprep)) return 1;

    /* QSA Lightning Indexer: always maintain k_raw + k_pool caches so context > 2048 is exact */
    int compress_ratio = (int)hp->compress_ratios[il];
    int force_dense = (s->disable_qsa || compress_ratio <= 1) ? 1 : 0;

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
            PcArg apool[12] = {
                a_int(-1), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(L->indexer_k_norm, 0, idx_dim),
                a_view(s->d_pos3d, 0, 8),
                a_view(d_cell_pos, 0, cpos_cap_elems),
                a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems)
            };
            if (q4_call(s, Q4K_QSA_POOL_BLOCKS, 1, 12, apool)) return 1;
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

    int max_keep_blocks = (int)(hp->indexer_top_k / 4); /* 512 */
    int max_seq_in_batch = past_len + n_tokens;
    int need_sparse = (!force_dense && L->indexer_q_proj.present &&
                       (dyn_graph_mode ? (graph_btiles > 0) : ((max_seq_in_batch / 4) > max_keep_blocks)));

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

        int max_blocks = max_seq_in_batch / 4;
        int btiles = dyn_graph_mode ? graph_btiles : ((max_blocks + 3) / 4);
        if (btiles < 1) btiles = 1;
        PcArg ascore[9] = {
            a_int(btiles), a_int(s->score_stride), a_int(past_arg), a_int(idx_heads), a_int(idx_dim),
            a_view(s->d_idx_q_rot, 0, (int64_t)n_tokens * idx_heads * idx_dim),
            a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
            a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems),
            a_view(s->d_qsa_scores, 0, (int64_t)n_tokens * s->score_stride)
        };
        if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, (int64_t)n_tokens * btiles, 9, ascore)) return 1;
    }

    PcArg asel[9] = {
        a_int(past_arg), a_int(force_dense || !need_sparse ? 1 : 0), a_int(max_keep_blocks),
        a_int(s->score_stride), a_int(s->sel_stride),
        a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
        a_view(s->d_qsa_scores, 0, (int64_t)n_tokens * s->score_stride),
        a_view(s->d_sel_indices, 0, (int64_t)n_tokens * s->sel_stride),
        a_view(s->d_sel_counts, 0, n_tokens)
    };
    if (q4_call(s, Q4K_QSA_SELECT_TOPK, n_tokens, 9, asel)) return 1;

    int n_splits = (n_tokens == 1) ? Q4_ATTN_SPLITS : 4;
    PcArg ask[13] = {
        a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(n_splits), a_int(s->sel_stride),
        a_view(s->d_attn_q, 0, (int64_t)n_tokens * n_head * hd),
        a_view(s->d_kv_k[as], 0, kv_cap_elems),
        a_view(s->d_kv_v[as], 0, kv_cap_elems),
        a_view(s->d_sel_indices, 0, (int64_t)n_tokens * s->sel_stride),
        a_view(s->d_sel_counts, 0, n_tokens),
        a_view(s->d_sk_max, 0, (int64_t)n_tokens * n_head * n_splits),
        a_view(s->d_sk_sum, 0, (int64_t)n_tokens * n_head * n_splits),
        a_view(s->d_sk_out, 0, (int64_t)n_tokens * n_head * n_splits * hd)
    };
    if (q4_call(s, Q4K_ATTN_GQA_SK, (int64_t)n_tokens * n_head * n_splits, 13, ask)) return 1;

    PcArg ared[7] = {
        a_int(hd), a_int(n_splits),
        a_view(s->d_sk_max, 0, (int64_t)n_tokens * n_head * n_splits),
        a_view(s->d_sk_sum, 0, (int64_t)n_tokens * n_head * n_splits),
        a_view(s->d_sk_out, 0, (int64_t)n_tokens * n_head * n_splits * hd),
        a_view(s->d_attn_gate, 0, (int64_t)n_tokens * n_head * hd),
        a_view(s->d_attn_cur, 0, (int64_t)n_tokens * n_head * hd)
    };
    if (q4_call(s, Q4K_ATTN_SK_REDUCE, (int64_t)n_tokens * n_head, 7, ared)) return 1;

    return q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, d_out, 0, n_tokens, 1.0f, 0);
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

    if (!d_ten->host_offload) {
        /* 100% GPU-resident MoE fast path */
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
        return q4_call(s, Q4K_MOE_DOWN_ACCUM, down_groups, 14, adown);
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

static int q4_run_single_trunk_layer(Qwen4Session *s, int il, int n_tokens, int past_len,
                                     int save_ring, int dyn_graph_mode, int graph_btiles,
                                     PcBuffer *io_res_cur, PcBuffer *io_res_alt) {
    const Q4CudaLayer *L = &s->layers[il];
    PcBuffer res_in  = *io_res_cur;
    PcBuffer res_tmp = *io_res_alt;

    if (L->is_ple) {
        if (q4_run_ple_block(s, L, n_tokens, save_ring, res_in, res_tmp)) return 1;
        PcBuffer sw = res_in; res_in = res_tmp; res_tmp = sw;
    }

    if (q4_run_hc_mix(s, n_tokens, res_in, L->hc_attn_norm,
                      &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                      &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return 1;

    if (L->is_recurrent) {
        if (q4_run_gdn_layer(s, L, n_tokens, save_ring, s->d_cur, s->d_sub_out)) return 1;
    } else {
        if (q4_run_qsa_layer(s, L, il, n_tokens, past_len, dyn_graph_mode, graph_btiles,
                             s->d_cell_pos3d, s->d_cur, s->d_sub_out)) return 1;
    }

    if (q4_run_hc_combine(s, n_tokens, res_in, s->d_hc_inject, s->d_sub_out, res_tmp)) return 1;
    res_in = res_tmp;
    res_tmp = (res_in == s->d_res_a) ? s->d_res_b : s->d_res_a;

    if (q4_run_hc_mix(s, n_tokens, res_in, L->hc_ffn_norm,
                      &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                      &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject)) return 1;

    if (q4_run_moe_layer(s, L, il, n_tokens, s->d_cur, s->d_sub_out)) return 1;

    if (q4_run_hc_combine(s, n_tokens, res_in, s->d_hc_inject, s->d_sub_out, res_tmp)) return 1;
    *io_res_cur = res_tmp;
    *io_res_alt = res_in;
    return 0;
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
    for (int i = 0; i < n_tokens; i++) {
        if ((!has_mask || !has_mask[i]) && (tokens[i] < 0 || tokens[i] >= (int32_t)hp->n_vocab)) {
            q4_sess_err(s, "token ID %d out of range [0, %lld)", (int)tokens[i], (long long)hp->n_vocab);
            return 1;
        }
    }

    int32_t pos_host[Q4_MAX_BATCH * 3 + 4];
    memset(pos_host, 0, sizeof pos_host);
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
    if (n_tokens == 1) {
        /* Dynamic past_len slot at pos3d[3] for CUDA Graph replay! */
        pos_host[3] = (int32_t)s->pos;
    }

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

    /* Step 1: Launch fused Embedding + HC init AND Layer 0 (`blk.0`) on GPU `s->stream` FIRST! */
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

    int can_graph = (s->use_cuda_graph && n_tokens == 1 && !has_ov && !save_ring &&
                     logits_mode == 1 && hp->n_layer > 1 && hp->ple_layer == 1);
    int g_max_keep = (int)(hp->indexer_top_k / 4);
    int g_n_blocks = (s->pos + 1) / 4;
    int g_dense    = (s->disable_qsa || g_n_blocks <= g_max_keep) ? 1 : 0;
    int g_btiles   = g_dense ? 0 : (((g_n_blocks + 255) & ~255) / 4);

    if (hp->n_layer > 0 && hp->ple_layer != 0) {
        if (q4_run_single_trunk_layer(s, 0, n_tokens, s->pos, save_ring,
                                      can_graph ? 1 : 0, g_btiles, &res_cur, &res_alt)) return 1;
    }

    /* Step 2: While `blk.0` executes on the GPU, host hashes PLE n-gram rows,
       gathers `[2048, n_tokens]` from OS-mmap'd 20B table into pinned host memory,
       and uploads asynchronously on `ple_stream` + `ple_event`! */
    if (hp->n_ple > 0 && hp->ple_layer >= 0) {
        int32_t prev_flat[Q4_MAX_BATCH * QWEN4_MAX_PLE_NGRAM];
        int32_t row_idxs[Q4_MAX_BATCH * QWEN4_MAX_PLE_HEADS];
        int hist_len = (int)hp->ple_ngram_size - 1;

        if (save_ring && out_ring_ple_prev) {
            int32_t tmp_roll[QWEN4_MAX_PLE_NGRAM];
            memcpy(tmp_roll, s->ple_prev, sizeof tmp_roll);
            for (int t = 0; t < n_tokens; t++) {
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
        if (qwen4_ple_gather_f32(&s->gguf, row_idxs, n_rows, n_tokens > 1 ? 1 : 0,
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

    /* Step 3: Execute remaining trunk layers (`blk.1 .. blk.39`) + output HC head (+ CUDA Graph for T=1!) */
    int start_il = (hp->n_layer > 0 && hp->ple_layer != 0) ? 1 : 0;

    if (can_graph) {
        if (!s->decode_graph || s->graph_dense_mode != g_dense || s->graph_btiles != g_btiles) {
            q4_destroy_decode_graph(s);
            if (pc_capture_begin(s->stream) == PC_OK) {
                PcBuffer g_cur = res_cur;
                PcBuffer g_alt = res_alt;
                int cap_err = 0;
                for (int il = start_il; il < (int)hp->n_layer && !cap_err; il++) {
                    cap_err = q4_run_single_trunk_layer(s, il, 1, s->pos, 0, 1, g_btiles, &g_cur, &g_alt);
                }
                if (!cap_err) {
                    cap_err = q4_run_hc_mix(s, 1, g_cur, s->output_hc_norm,
                                            NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                                            0, s->d_cur, s->d_hc_inject);
                }
                if (!cap_err) {
                    cap_err = q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0);
                }
                if (!cap_err && pc_capture_end(s->stream, &s->decode_graph) == PC_OK) {
                    s->graph_dense_mode = g_dense;
                    s->graph_btiles     = g_btiles;
                    res_cur = g_cur;
                    res_alt = g_alt;
                } else {
                    PcGraph dummy = NULL;
                    pc_capture_end(s->stream, &dummy);
                    if (dummy) pc_graph_free(dummy);
                    s->decode_graph = NULL;
                    s->use_cuda_graph = 0;
                    can_graph = 0;
                }
            } else {
                s->use_cuda_graph = 0;
                can_graph = 0;
            }
        }
        if (can_graph && s->decode_graph) {
            if (pc_replay(s->decode_graph, s->stream) != PC_OK) {
                q4_sess_err(s, "CUDA Graph replay failed: %s", pc_log());
                return 1;
            }
            /* Note: parity of 39 layers * 2 HC combines + 1 PLE swap = 79 swaps -> res_cur flips once! */
            PcBuffer final_hc = res_alt;
            if (out_final_res_hc) *out_final_res_hc = final_hc;
            s->logits_valid  = 1;
            s->logits_synced = 0;
            s->logits_slot   = 0;
            if (s->live_tokens) {
                s->live_tokens[s->pos] = tokens[0];
                if (s->pos + 1 > s->live_len) s->live_len = s->pos + 1;
            }
            s->pos += 1;
            s->mrope_pos = next_mr;
            return 0;
        }
    }

    for (int il = start_il; il < (int)hp->n_layer; il++) {
        if (q4_run_single_trunk_layer(s, il, n_tokens, s->pos, save_ring, 0, 0, &res_cur, &res_alt)) return 1;
    }

    if (save_ring && s->d_ring_trunk_hc) {
        int64_t tot_hc = (int64_t)n_tokens * hc_dim;
        PcArg acp[5] = {
            a_int(tot_hc), a_int(0), a_int(0),
            a_view(res_cur, 0, tot_hc),
            a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, tot_hc, 5, acp)) return 1;
    }

    if (out_final_res_hc) *out_final_res_hc = res_cur;

    if (logits_mode == 1) {
        /* Compute logits ONLY for the last token (`n_tokens - 1`) into slot 0! */
        uint64_t last_hc_off = (uint64_t)(n_tokens - 1) * (uint64_t)hc_dim * sizeof(float);
        if (q4_run_hc_mix(s, 1, res_cur + last_hc_off, s->output_hc_norm,
                          NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                          0, s->d_cur, s->d_hc_inject)) return 1;
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0)) return 1;
        s->logits_valid  = 1;
        s->logits_synced = 0;
        s->logits_slot   = 0;
    } else if (logits_mode == 2) {
        /* Compute logits for ALL `n_tokens` (`0..K`) into `d_logits[0..n_tokens-1]`! */
        if (q4_run_hc_mix(s, n_tokens, res_cur, s->output_hc_norm,
                          NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                          0, s->d_cur, s->d_hc_inject)) return 1;
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, n_tokens, 1.0f, 0)) return 1;
        s->logits_valid  = 1;
        s->logits_synced = 0;
        s->logits_slot   = n_tokens - 1;
    }

    if (s->live_tokens) {
        memcpy(s->live_tokens + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
        s->live_len = s->pos + n_tokens;
    }
    s->pos += n_tokens;
    s->mrope_pos = next_mr;
    return 0;
}

/* Runs `n_tokens` through `blk.40` NextN MTP block starting at `s->mtp_pos`:
   `d_tok_embd` holds `[n_tokens, n_embd]` embeddings of the shifted tokens `t_{p+1}`,
   `d_h_in` holds `[n_tokens, hc_dim]` hidden states `h_trunk[p]` (or drafted `h_mtp`).
   Updates `s->d_mtp_h_nextn` with the last token's post-MTP `res_hc` and advances `s->mtp_pos`. */
static int q4_run_mtp_batch(Qwen4Session *s, PcBuffer d_tok_embd_in, PcBuffer d_h_in,
                            const Qwen4MropePos *mrope_pos, int n_tokens,
                            int compute_logits, int logits_slot) {
    if (!s->mtp_loaded || n_tokens <= 0) return 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int ml = (int)hp->n_layer;
    const Q4CudaLayer *L = &s->layers[ml];
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;

    int32_t pos_host[Q4_MAX_BATCH * 3 + 4];
    memset(pos_host, 0, sizeof pos_host);
    int next_mtp_mr = s->mtp_mrope_pos + n_tokens;
    if (mrope_pos) {
        int max_c = s->mtp_mrope_pos;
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
            int32_t p = (int32_t)(s->mtp_mrope_pos + i);
            pos_host[i * 3 + 0] = p;
            pos_host[i * 3 + 1] = p;
            pos_host[i * 3 + 2] = p;
        }
    }
    if (pc_upload(s->d_pos3d, pos_host, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t), s->stream) != PC_OK) return 1;

    /* 1. e_norm = rmsnorm(tok_embd, nextn.enorm) (`hc = 1`), h_norm = hc_norm(h_in, nextn.hnorm) */
    PcArg aen[6] = {
        a_int(n_embd), a_int(1), a_f32(hp->rms_eps),
        a_view(d_tok_embd_in, 0, (int64_t)n_tokens * n_embd),
        a_view(L->nextn_enorm, 0, n_embd),
        a_view(s->d_mtp_enorm, 0, (int64_t)n_tokens * n_embd)
    };
    PcArg ahn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_h_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->nextn_hnorm, 0, hc_dim),
        a_view(s->d_mtp_hnorm, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, n_tokens, 6, aen)) return 1;
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, ahn)) return 1;

    /* 2. Per-stream concat `[e_norm ; h_norm_s]` -> `nextn.eh_proj` (`[4096 -> 2048]` x `n_tokens * hc`) */
    int64_t cat_tot = (int64_t)n_tokens * hc * (2 * n_embd);
    PcArg acat[6] = {
        a_int(cat_tot), a_int(n_embd), a_int(hc),
        a_view(s->d_mtp_enorm, 0, (int64_t)n_tokens * n_embd),
        a_view(s->d_mtp_hnorm, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_mtp_eh_cat, 0, cat_tot)
    };
    if (q4_call(s, Q4K_MTP_CONCAT_EH, cat_tot, 6, acat)) return 1;

    if (q4_launch_mm(s, &L->nextn_eh_proj, s->d_mtp_eh_cat, 0, s->d_res_a, 0,
                     n_tokens * (int)hc, 1.0f, 0)) return 1;

    /* 3. Run `blk.40` QSA + MoE */
    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;

    if (q4_run_hc_mix(s, n_tokens, res_cur, L->hc_attn_norm,
                      &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                      &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return 1;
    if (q4_run_qsa_layer(s, L, ml, n_tokens, s->mtp_pos, 0, 0,
                         s->d_mtp_cell_pos3d, s->d_cur, s->d_sub_out)) return 1;
    if (q4_run_hc_combine(s, n_tokens, res_cur, s->d_hc_inject, s->d_sub_out, res_alt)) return 1;
    res_cur = res_alt;
    res_alt = s->d_res_a;

    if (q4_run_hc_mix(s, n_tokens, res_cur, L->hc_ffn_norm,
                      &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                      &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject)) return 1;
    if (q4_run_moe_layer(s, L, ml, n_tokens, s->d_cur, s->d_sub_out)) return 1;
    if (q4_run_hc_combine(s, n_tokens, res_cur, s->d_hc_inject, s->d_sub_out, res_alt)) return 1;
    res_cur = res_alt;

    /* Save last token's MTP `res_hc` as next draft step's `d_mtp_h_nextn` */
    PcArg acp[5] = {
        a_int(hc_dim), a_int((int64_t)(n_tokens - 1) * hc_dim), a_int(0),
        a_view(res_cur, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_mtp_h_nextn, 0, hc_dim)
    };
    if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp)) return 1;

    if (compute_logits) {
        uint64_t last_off = (uint64_t)(n_tokens - 1) * (uint64_t)hc_dim * sizeof(float);
        uint64_t lg_off   = (uint64_t)logits_slot * (uint64_t)hp->n_vocab * sizeof(float);
        if (q4_run_hc_mix(s, 1, res_cur + last_off, L->nextn_hc_head_norm,
                          NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                          0, s->d_cur, s->d_hc_inject)) return 1;
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, lg_off, 1, 1.0f, 0)) return 1;
    }

    s->mtp_pos += n_tokens;
    s->mtp_mrope_pos = next_mtp_mr;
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

/* ---- Prefix Cache Save & Restore across ALL 5 Stateful Subsystems ---- */

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos) return;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;

    int slot = -1;
    for (int i = 0; i < Q4_MAX_SNAPS; i++) {
        if (s->snaps[i].valid && s->snaps[i].pos == n_tokens &&
            memcmp(s->snaps[i].tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        for (int i = 0; i < Q4_MAX_SNAPS; i++) {
            if (!s->snaps[i].valid) { slot = i; break; }
        }
    }
    if (slot < 0) {
        slot = 0;
        for (int i = 1; i < Q4_MAX_SNAPS; i++) {
            if (s->snaps[i].last_used < s->snaps[slot].last_used) slot = i;
        }
    }

    Q4PrefixSnap *sn = &s->snaps[slot];
    q4_free_snap(sn);

    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_elems = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_elems = (size_t)hp->hc_dim * 9ULL;

    sn->tokens        = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    sn->gdn_state     = gdn_st_elems ? (float *)malloc(gdn_st_elems * sizeof(float)) : NULL;
    sn->gdn_conv_hist = gdn_ch_elems ? (float *)malloc(gdn_ch_elems * sizeof(float)) : NULL;
    sn->ple_conv_hist = ple_ch_elems ? (float *)malloc(ple_ch_elems * sizeof(float)) : NULL;
    sn->mtp_h_nextn   = (float *)malloc((size_t)hp->hc_dim * sizeof(float));
    sn->cell_pos3d    = (int32_t *)malloc((size_t)n_tokens * 3ULL * sizeof(int32_t));
    if (s->logits_valid) {
        sn->logits = (float *)malloc((size_t)hp->n_vocab * sizeof(float));
    }

    if (!sn->tokens || (gdn_st_elems && !sn->gdn_state) ||
        (gdn_ch_elems && !sn->gdn_conv_hist) || !sn->mtp_h_nextn || !sn->cell_pos3d) {
        q4_free_snap(sn);
        return;
    }

    memcpy(sn->tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(sn->ple_prev, s->ple_prev, sizeof sn->ple_prev);

    PcStatus rc = PC_OK;
    if (rc == PC_OK && gdn_st_elems) rc = pc_download(sn->gdn_state, s->d_gdn_state, gdn_st_elems * 4, s->stream);
    if (rc == PC_OK && gdn_ch_elems) rc = pc_download(sn->gdn_conv_hist, s->d_gdn_conv_hist, gdn_ch_elems * 4, s->stream);
    if (rc == PC_OK && ple_ch_elems && s->d_ple_conv_hist)
        rc = pc_download(sn->ple_conv_hist, s->d_ple_conv_hist, ple_ch_elems * 4, s->stream);
    if (rc == PC_OK) rc = pc_download(sn->mtp_h_nextn, s->d_mtp_h_nextn, (size_t)hp->hc_dim * 4, s->stream);
    if (rc == PC_OK) rc = pc_download(sn->cell_pos3d, s->d_cell_pos3d, (size_t)n_tokens * 3 * 4, s->stream);

    if (rc == PC_OK && n_tokens <= Q4_SNAP_KV_MAX_TOK) {
        size_t kv_elem = (size_t)hp->n_head_kv * (size_t)hp->key_length;
        size_t idx_dim = (size_t)hp->indexer_key_length;
        size_t n_pool  = (size_t)(n_tokens / 4);
        size_t per_attn_u16 = 2ULL * (size_t)n_tokens * kv_elem + (size_t)n_tokens * idx_dim + n_pool * idx_dim;
        size_t total_b = (size_t)s->n_attn_all * per_attn_u16 * sizeof(uint16_t);
        sn->kv_backup = (uint16_t *)malloc(total_b ? total_b : 16);
        if (sn->kv_backup) {
            uint8_t *p = (uint8_t *)sn->kv_backup;
            for (int a = 0; a < s->n_attn_all && rc == PC_OK; a++) {
                int len_a = (a == s->n_attn_trunk) ? s->mtp_pos : n_tokens;
                if (len_a < 0) len_a = 0;
                size_t bk = (size_t)len_a * kv_elem * 2ULL;
                size_t br = (size_t)len_a * idx_dim * 2ULL;
                size_t bp = (size_t)(len_a / 4) * idx_dim * 2ULL;
                if (bk) { rc = pc_download(p, s->d_kv_k[a], bk, s->stream); p += (size_t)n_tokens * kv_elem * 2ULL; }
                if (rc == PC_OK && bk) { rc = pc_download(p, s->d_kv_v[a], bk, s->stream); p += (size_t)n_tokens * kv_elem * 2ULL; }
                if (rc == PC_OK && br) { rc = pc_download(p, s->d_idx_k_raw[a], br, s->stream); p += (size_t)n_tokens * idx_dim * 2ULL; }
                if (rc == PC_OK && bp) { rc = pc_download(p, s->d_idx_k_pool[a], bp, s->stream); }
                p += n_pool * idx_dim * 2ULL;
            }
            if (rc == PC_OK) {
                sn->has_kv_backup = 1;
                sn->kv_backup_bytes = total_b;
            }
        }
    }

    if (rc == PC_OK && sn->logits && s->logits_valid) {
        const float *lg = qwen4_logits(s);
        if (lg) {
            memcpy(sn->logits, lg, (size_t)hp->n_vocab * sizeof(float));
            sn->has_logits = 1;
        }
    }
    if (rc == PC_OK) rc = pc_sync_stream(s->stream);
    if (rc != PC_OK) { q4_free_snap(sn); return; }

    sn->pos           = n_tokens;
    sn->mrope_pos     = s->mrope_pos;
    sn->mtp_pos       = s->mtp_pos;
    sn->mtp_mrope_pos = s->mtp_mrope_pos;
    sn->last_used     = ++s->snap_clock;
    sn->valid         = 1;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) {
        qwen4_session_reset(s);
        return 0;
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;

    int best = -1;
    int need_kv_upload = 0;
    for (int i = 0; i < Q4_MAX_SNAPS; i++) {
        const Q4PrefixSnap *sn = &s->snaps[i];
        if (!sn->valid || sn->pos <= 0 || sn->pos > n_tokens) continue;
        if (sn->pos == n_tokens && !sn->has_logits) continue;
        if (memcmp(sn->tokens, tokens, (size_t)sn->pos * sizeof(int32_t)) != 0) continue;
        int kv_in_vram = (s->live_tokens && s->live_len >= sn->pos &&
                          memcmp(s->live_tokens, sn->tokens, (size_t)sn->pos * sizeof(int32_t)) == 0);
        if (!kv_in_vram && !sn->has_kv_backup) continue;
        if (best < 0 || sn->pos > s->snaps[best].pos) {
            best = i;
            need_kv_upload = !kv_in_vram;
        }
    }
    if (best < 0) {
        qwen4_session_reset(s);
        return 0;
    }

    Q4PrefixSnap *sn = &s->snaps[best];
    int sp = sn->pos;
    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_elems = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_elems = (size_t)hp->hc_dim * 9ULL;

    PcStatus rc = PC_OK;
    if (rc == PC_OK && gdn_st_elems) rc = pc_upload(s->d_gdn_state, sn->gdn_state, gdn_st_elems * 4, s->stream);
    if (rc == PC_OK && gdn_ch_elems) rc = pc_upload(s->d_gdn_conv_hist, sn->gdn_conv_hist, gdn_ch_elems * 4, s->stream);
    if (rc == PC_OK && ple_ch_elems && s->d_ple_conv_hist)
        rc = pc_upload(s->d_ple_conv_hist, sn->ple_conv_hist, ple_ch_elems * 4, s->stream);
    if (rc == PC_OK) rc = pc_upload(s->d_mtp_h_nextn, sn->mtp_h_nextn, (size_t)hp->hc_dim * 4, s->stream);
    if (rc == PC_OK) rc = pc_upload(s->d_cell_pos3d, sn->cell_pos3d, (size_t)sp * 3 * 4, s->stream);
    if (rc == PC_OK && s->mtp_loaded && sn->mtp_pos > 0) {
        rc = pc_upload(s->d_mtp_cell_pos3d, sn->cell_pos3d, (size_t)sn->mtp_pos * 3 * 4, s->stream);
    }

    if (rc == PC_OK && need_kv_upload && sn->has_kv_backup) {
        size_t kv_elem = (size_t)hp->n_head_kv * (size_t)hp->key_length;
        size_t idx_dim = (size_t)hp->indexer_key_length;
        size_t n_pool  = (size_t)(sp / 4);
        const uint8_t *p = (const uint8_t *)sn->kv_backup;
        for (int a = 0; a < s->n_attn_all && rc == PC_OK; a++) {
            int len_a = (a == s->n_attn_trunk) ? sn->mtp_pos : sp;
            if (len_a < 0) len_a = 0;
            size_t bk = (size_t)len_a * kv_elem * 2ULL;
            size_t br = (size_t)len_a * idx_dim * 2ULL;
            size_t bp = (size_t)(len_a / 4) * idx_dim * 2ULL;
            if (bk) { rc = pc_upload(s->d_kv_k[a], p, bk, s->stream); p += (size_t)sp * kv_elem * 2ULL; }
            if (rc == PC_OK && bk) { rc = pc_upload(s->d_kv_v[a], p, bk, s->stream); p += (size_t)sp * kv_elem * 2ULL; }
            if (rc == PC_OK && br) { rc = pc_upload(s->d_idx_k_raw[a], p, br, s->stream); p += (size_t)sp * idx_dim * 2ULL; }
            if (rc == PC_OK && bp) { rc = pc_upload(s->d_idx_k_pool[a], p, bp, s->stream); }
            p += n_pool * idx_dim * 2ULL;
        }
    }
    if (rc == PC_OK) rc = pc_sync_stream(s->stream);
    if (rc != PC_OK) {
        qwen4_session_reset(s);
        return 0;
    }

    memcpy(s->ple_prev, sn->ple_prev, sizeof s->ple_prev);
    if (s->live_tokens) {
        memcpy(s->live_tokens, sn->tokens, (size_t)sp * sizeof(int32_t));
        s->live_len = sp;
    }
    s->pos           = sp;
    s->mrope_pos     = sn->mrope_pos;
    s->mtp_pos       = sn->mtp_pos;
    s->mtp_mrope_pos = sn->mtp_mrope_pos;
    sn->last_used    = ++s->snap_clock;

    if (sp == n_tokens && sn->has_logits && sn->logits) {
        memcpy(s->h_logits, sn->logits, (size_t)hp->n_vocab * sizeof(float));
        pc_upload(s->d_logits, sn->logits, (size_t)hp->n_vocab * sizeof(float), s->stream);
        pc_sync_stream(s->stream);
        s->logits_valid  = 1;
        s->logits_synced = 1;
        s->logits_slot   = 0;
    } else {
        s->logits_valid  = 0;
        s->logits_synced = 0;
        s->logits_slot   = 0;
    }
    return sp;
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
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc_dim = hp->hc_dim;

    size_t masked_cursor = 0;
    float *dense_ov = NULL;
    if (has_embd_mask && embd_overrides) {
        dense_ov = (float *)calloc((size_t)Q4_MAX_BATCH * (size_t)n_embd, sizeof(float));
        if (!dense_ov) {
            q4_sess_err(s, "out of host memory in multimodal prefill");
            return 1;
        }
    }

    const double t_pf0 = s->prefill_progress_cb ? q4_now_ms() : 0.0;
    int rc = 0;
    for (int i = 0; i < n_tokens && !rc; ) {
        int chunk = n_tokens - i;
        if (chunk > Q4_MAX_BATCH) chunk = Q4_MAX_BATCH;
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
        if (s->mtp_loaded && s->pos > 0 && s->mtp_pos == s->pos - 1) {
            Qwen4MropePos mp0;
            const Qwen4MropePos *mp_ptr = NULL;
            if (mrope_pos && i > 0) { mp0 = mrope_pos[i - 1]; mp_ptr = &mp0; }
            if (has_embd_mask && has_embd_mask[i] && dense_ov) {
                if (pc_upload(s->d_inp_embd, dense_ov, (size_t)n_embd * sizeof(float), s->stream) != PC_OK) { rc = 1; break; }
            } else {
                if (q4_embed_only(s, &tokens[i], 1)) { rc = 1; break; }
            }
            if (q4_run_mtp_batch(s, s->d_inp_embd, s->d_mtp_h_nextn, mp_ptr, 1, 0, 0)) { rc = 1; break; }
        }

        PcBuffer final_hc = 0;
        rc = q4_run_trunk_batch(s, tokens + i, has_embd_mask ? (has_embd_mask + i) : NULL,
                                dense_ov, mrope_pos ? (mrope_pos + i) : NULL,
                                chunk, lg_mode, 0, NULL, &final_hc);
        if (rc) break;

        if (s->mtp_loaded && final_hc) {
            /* Prime MTP KV for intra-chunk pairs `(tokens[i+1..i+chunk-1], final_hc[0..chunk-2])` */
            if (chunk > 1) {
                int m_cnt = chunk - 1;
                if (has_embd_mask && dense_ov) {
                    /* Embed tokens[i+1..i+m_cnt] then overlay masked entries */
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
                /* Copy `final_hc[0..m_cnt-1]` into `d_res_b` if `final_hc == d_res_a` so `q4_run_mtp_batch` doesn't alias `d_res_a`! */
                PcBuffer h_src = final_hc;
                if (h_src == s->d_res_a) {
                    int64_t cp_n = (int64_t)m_cnt * hc_dim;
                    PcArg acp[5] = { a_int(cp_n), a_int(0), a_int(0), a_view(s->d_res_a, 0, cp_n), a_view(s->d_res_b, 0, cp_n) };
                    if (q4_call(s, Q4K_COPY_F32, cp_n, 5, acp)) { rc = 1; break; }
                    h_src = s->d_res_b;
                }
                /* Stash `final_hc[chunk-1]` FIRST before `q4_run_mtp_batch` uses `d_res_a`/`d_res_b`! */
                PcBuffer d_stash = s->d_ring_trunk_hc;
                PcArg astash[5] = {
                    a_int(hc_dim), a_int((int64_t)(chunk - 1) * hc_dim), a_int(0),
                    a_view(final_hc, 0, (int64_t)chunk * hc_dim),
                    a_view(d_stash, 0, hc_dim)
                };
                if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, astash)) { rc = 1; break; }

                if (q4_run_mtp_batch(s, s->d_inp_embd, h_src, mrope_pos ? (mrope_pos + i) : NULL, m_cnt, 0, 0)) {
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
            s->prefill_progress_cb(s->prefill_progress_ctx, i, n_tokens, q4_now_ms() - t_pf0);
        }
    }

    free(dense_ov);
    if (!rc && pc_sync_stream(s->stream) != PC_OK) {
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

    /* Keep MTP KV synchronized when `draft_k_default > 0` */
    if (s->mtp_loaded && s->draft_k_default > 0 && s->pos > 0 && s->mtp_pos == s->pos - 1) {
        if (q4_embed_only(s, &token_id, 1)) return 1;
        if (q4_run_mtp_batch(s, s->d_inp_embd, s->d_mtp_h_nextn, NULL, 1, 0, 0)) return 1;
    }

    PcBuffer final_hc = 0;
    int rc = q4_run_trunk_batch(s, &token_id, NULL, NULL, NULL, 1,
                                compute_logits ? 1 : 0, 0, NULL, &final_hc);
    if (!rc && s->mtp_loaded && final_hc) {
        PcArg acp[5] = {
            a_int(hp->hc_dim), a_int(0), a_int(0),
            a_view(final_hc, 0, hp->hc_dim),
            a_view(s->d_mtp_h_nextn, 0, hp->hc_dim)
        };
        rc = q4_call(s, Q4K_COPY_F32, hp->hc_dim, 5, acp);
        s->mtp_mrope_pos = s->mrope_pos - 1;
    }
    return rc;
}

/* ---- Sampling & Lossless Speculative Rejection Verification ---- */

static double q4_rng_u01(uint64_t *rng_state) {
    uint64_t x = (rng_state && *rng_state) ? *rng_state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    if (rng_state) *rng_state = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

static int q4_has_penalties(const Qwen4SampleParams *p) {
    if (!p || p->n_recent_tokens <= 0 || !p->recent_tokens) return 0;
    return (fabsf(p->presence_penalty) > 1e-7f || fabsf(p->frequency_penalty) > 1e-7f) ? 1 : 0;
}

typedef struct {
    int32_t id;
    float   val;
} Q4TokProb;

static int q4_cmp_tokprob_desc(const void *a, const void *b) {
    const Q4TokProb *pa = (const Q4TokProb *)a;
    const Q4TokProb *pb = (const Q4TokProb *)b;
    if (pa->val > pb->val) return -1;
    if (pa->val < pb->val) return 1;
    return (pa->id < pb->id) ? -1 : (pa->id > pb->id ? 1 : 0);
}

/* Builds normalized target/draft probability vector `out_probs[vocab]` (or returns greedy argmax when temp <= 1e-6). */
static int32_t q4_build_dist_or_sample(const float *logits, int vocab, const Qwen4SampleParams *p,
                                       const int32_t *extra_toks, int n_extra,
                                       double *out_probs, uint64_t *rng_state) {
    float temp = p ? p->temperature : 0.0f;
    int use_pen = q4_has_penalties(p) || (n_extra > 0 && p && (fabsf(p->presence_penalty) > 1e-7f || fabsf(p->frequency_penalty) > 1e-7f));

    int32_t *counts = NULL;
    if (use_pen) {
        counts = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
        if (counts) {
            if (p && p->recent_tokens) {
                for (int i = 0; i < p->n_recent_tokens; i++) {
                    int32_t tid = p->recent_tokens[i];
                    if (tid >= 0 && tid < vocab) counts[tid]++;
                }
            }
            for (int i = 0; i < n_extra; i++) {
                int32_t tid = extra_toks[i];
                if (tid >= 0 && tid < vocab) counts[tid]++;
            }
        }
    }

    if (temp <= 1e-6f) {
        float best_v = -1e38f;
        int32_t best_i = 0;
        for (int v = 0; v < vocab; v++) {
            float lv = logits[v];
            if (counts && counts[v] > 0) {
                lv -= p->presence_penalty + (float)counts[v] * p->frequency_penalty;
            }
            if (lv > best_v) { best_v = lv; best_i = v; }
        }
        if (out_probs) {
            memset(out_probs, 0, (size_t)vocab * sizeof(double));
            out_probs[best_i] = 1.0;
        }
        free(counts);
        return best_i;
    }

    int top_k = (p && p->top_k > 0 && p->top_k < vocab) ? p->top_k : vocab;
    float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    float inv_temp = 1.0f / temp;

    if (top_k == vocab && top_p >= 1.0f) {
        float mx = -1e38f;
        for (int v = 0; v < vocab; v++) {
            float lv = logits[v];
            if (counts && counts[v] > 0) lv -= p->presence_penalty + (float)counts[v] * p->frequency_penalty;
            lv *= inv_temp;
            if (lv > mx) mx = lv;
        }
        double sum = 0.0;
        double *pr = out_probs ? out_probs : (double *)malloc((size_t)vocab * sizeof(double));
        if (!pr) { free(counts); return 0; }
        for (int v = 0; v < vocab; v++) {
            float lv = logits[v];
            if (counts && counts[v] > 0) lv -= p->presence_penalty + (float)counts[v] * p->frequency_penalty;
            double e = exp((double)(lv * inv_temp - mx));
            pr[v] = e;
            sum += e;
        }
        double inv_s = 1.0 / sum;
        double u = q4_rng_u01(rng_state);
        double c = 0.0;
        int32_t chosen = vocab - 1;
        for (int v = 0; v < vocab; v++) {
            pr[v] *= inv_s;
            c += pr[v];
            if (u <= c && chosen == vocab - 1) chosen = v;
        }
        if (!out_probs) free(pr);
        free(counts);
        return chosen;
    }

    Q4TokProb *arr = (Q4TokProb *)malloc((size_t)vocab * sizeof(Q4TokProb));
    if (!arr) { free(counts); return 0; }
    for (int v = 0; v < vocab; v++) {
        float lv = logits[v];
        if (counts && counts[v] > 0) lv -= p->presence_penalty + (float)counts[v] * p->frequency_penalty;
        arr[v].id  = v;
        arr[v].val = lv * inv_temp;
    }
    qsort(arr, (size_t)vocab, sizeof(Q4TokProb), q4_cmp_tokprob_desc);

    float mx = arr[0].val;
    double ksum = 0.0;
    for (int i = 0; i < top_k; i++) {
        double e = exp((double)(arr[i].val - mx));
        arr[i].val = (float)e;
        ksum += e;
    }
    int cut = top_k;
    double psum = 0.0;
    if (top_p < 1.0f) {
        for (int i = 0; i < top_k; i++) {
            psum += (double)arr[i].val / ksum;
            if (psum >= (double)top_p) { cut = i + 1; break; }
        }
    }
    double fsum = 0.0;
    for (int i = 0; i < cut; i++) fsum += (double)arr[i].val;
    if (out_probs) memset(out_probs, 0, (size_t)vocab * sizeof(double));

    double u = q4_rng_u01(rng_state);
    double acc = 0.0;
    int32_t chosen = arr[0].id;
    int picked = 0;
    for (int i = 0; i < cut; i++) {
        double pv = (double)arr[i].val / fsum;
        if (out_probs) out_probs[arr[i].id] = pv;
        acc += pv;
        if (!picked && u <= acc) { chosen = arr[i].id; picked = 1; }
    }
    free(arr);
    free(counts);
    return chosen;
}

const float *qwen4_logits(const Qwen4Session *cs) {
    if (!cs || !cs->logits_valid) return NULL;
    Qwen4Session *s = (Qwen4Session *)cs;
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

int32_t qwen4_sample(const Qwen4Session *cs, const Qwen4SampleParams *p, uint64_t *rng_state) {
    if (!cs || !cs->logits_valid) return -1;
    Qwen4Session *s = (Qwen4Session *)cs;
    int vocab = (int)s->gguf.hp.n_vocab;
    float temp = p ? p->temperature : 0.0f;

    /* Ultra-fast GPU greedy argmax: downloads 4 bytes instead of 1 MB! */
    if (temp <= 1e-6f && !q4_has_penalties(p) && !s->logits_synced) {
        int64_t off_elems = (int64_t)s->logits_slot * vocab;
        PcArg as1[6] = {
            a_int(vocab), a_int(Q4_ARGMAX_CHUNKS), a_int(off_elems),
            a_view(s->d_logits, 0, (int64_t)Q4_VERIFY_SLOTS * vocab),
            a_view(s->d_argmax_vals, 0, Q4_ARGMAX_CHUNKS),
            a_view(s->d_argmax_ids, 0, Q4_ARGMAX_CHUNKS)
        };
        PcArg as2[4] = {
            a_int(Q4_ARGMAX_CHUNKS),
            a_view(s->d_argmax_vals, 0, Q4_ARGMAX_CHUNKS),
            a_view(s->d_argmax_ids, 0, Q4_ARGMAX_CHUNKS),
            a_view(s->d_argmax_out, 0, 1)
        };
        int32_t best = 0;
        if (q4_call(s, Q4K_ARGMAX_S1, Q4_ARGMAX_CHUNKS, 6, as1) == 0 &&
            q4_call(s, Q4K_ARGMAX_S2, 1, 4, as2) == 0 &&
            pc_download(&best, s->d_argmax_out, sizeof(int32_t), s->stream) == PC_OK &&
            pc_sync_stream(s->stream) == PC_OK) {
            return best;
        }
    }

    const float *lg = qwen4_logits(s);
    if (!lg) return -1;
    return q4_build_dist_or_sample(lg, vocab, p, NULL, 0, NULL, rng_state);
}

int qwen4_step_mtp(Qwen4Session *s,
                   int32_t current_token,
                   int draft_k,
                   const Qwen4SampleParams *sample_params,
                   uint64_t *rng_state,
                   int32_t *out_accepted_tokens,
                   int32_t *out_bonus_token) {
    if (!s || !out_bonus_token) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int vocab = (int)hp->n_vocab;

    int K = (draft_k > 0) ? draft_k : s->draft_k_default;
    if (K > Q4_MAX_DRAFT) K = Q4_MAX_DRAFT;

    /* Fallback to single lossless trunk step when MTP disabled, unloaded, or at pos == 0 */
    if (!s->mtp_loaded || K <= 0 || s->pos <= 0 || s->mtp_pos != s->pos - 1 ||
        s->pos + K + 1 > s->max_ctx) {
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        *out_bonus_token = nxt;
        return 0;
    }

    int pos0 = s->pos; /* MTP is currently at s->mtp_pos == pos0 - 1 */
    int mr0  = s->mrope_pos;
    float temp = sample_params ? sample_params->temperature : 0.0f;
    int greedy = (temp <= 1e-6f && !q4_has_penalties(sample_params)) ? 1 : 0;

    int32_t drafts[Q4_MAX_DRAFT];
    int32_t verify_batch[Q4_VERIFY_SLOTS];
    verify_batch[0] = current_token;

    double *draft_probs = NULL;
    double *target_probs = NULL;
    if (!greedy) {
        draft_probs  = (double *)malloc((size_t)K * (size_t)vocab * sizeof(double));
        target_probs = (double *)malloc((size_t)vocab * sizeof(double));
        if (!draft_probs || !target_probs) {
            free(draft_probs);
            free(target_probs);
            return -1;
        }
    }

    /* Phase 1: Draft `K` tokens via `blk.40.nextn` starting at MTP cell `pos0 - 1`! */
    for (int j = 0; j < K; j++) {
        int32_t in_tok = (j == 0) ? current_token : drafts[j - 1];
        if (q4_embed_only(s, &in_tok, 1) != 0 ||
            q4_run_mtp_batch(s, s->d_inp_embd, s->d_mtp_h_nextn, NULL, 1, 1, 0) != 0) {
            free(draft_probs); free(target_probs);
            return -1;
        }
        if (greedy) {
            s->logits_valid  = 1;
            s->logits_synced = 0;
            s->logits_slot   = 0;
            drafts[j] = qwen4_sample(s, NULL, NULL);
        } else {
            if (pc_download(s->h_logits, s->d_logits, (size_t)vocab * sizeof(float), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) {
                free(draft_probs); free(target_probs);
                return -1;
            }
            drafts[j] = q4_build_dist_or_sample(s->h_logits, vocab, sample_params,
                                                verify_batch, j + 1,
                                                draft_probs + (size_t)j * (size_t)vocab, rng_state);
        }
        if (drafts[j] < 0) { free(draft_probs); free(target_probs); return -1; }
        verify_batch[j + 1] = drafts[j];
    }

    /* Phase 2: Verify `[current_token, draft_0 .. draft_{K-1}]` (`K + 1` tokens) in ONE batched trunk pass! */
    int32_t ring_ple_prev[Q4_VERIFY_SLOTS][QWEN4_MAX_PLE_NGRAM];
    if (q4_run_trunk_batch(s, verify_batch, NULL, NULL, NULL, K + 1,
                           2, 1, ring_ple_prev, NULL) != 0) {
        free(draft_probs); free(target_probs);
        return -1;
    }

    /* Phase 3: Lossless greedy or stochastic rejection-sampling verification (`0..K`) */
    int accepted = 0;
    int32_t bonus_tok = 0;

    if (greedy && !q4_has_penalties(sample_params)) {
        int32_t target_argmax[Q4_VERIFY_SLOTS];
        for (int m = 0; m <= K; m++) {
            int64_t off_e = (int64_t)m * vocab;
            PcArg as1[6] = {
                a_int(vocab), a_int(Q4_ARGMAX_CHUNKS), a_int(off_e),
                a_view(s->d_logits, 0, (int64_t)Q4_VERIFY_SLOTS * vocab),
                a_view(s->d_argmax_vals, 0, Q4_ARGMAX_CHUNKS),
                a_view(s->d_argmax_ids, 0, Q4_ARGMAX_CHUNKS)
            };
            PcArg as2[4] = {
                a_int(Q4_ARGMAX_CHUNKS),
                a_view(s->d_argmax_vals, 0, Q4_ARGMAX_CHUNKS),
                a_view(s->d_argmax_ids, 0, Q4_ARGMAX_CHUNKS),
                a_view(s->d_argmax_out, 0, 1)
            };
            if (q4_call(s, Q4K_ARGMAX_S1, Q4_ARGMAX_CHUNKS, 6, as1) != 0 ||
                q4_call(s, Q4K_ARGMAX_S2, 1, 4, as2) != 0 ||
                pc_download(&target_argmax[m], s->d_argmax_out, sizeof(int32_t), s->stream) != PC_OK) {
                return -1;
            }
        }
        if (pc_sync_stream(s->stream) != PC_OK) return -1;

        for (int j = 0; j < K; j++) {
            if (drafts[j] == target_argmax[j]) {
                if (out_accepted_tokens) out_accepted_tokens[accepted] = drafts[j];
                accepted++;
            } else {
                bonus_tok = target_argmax[j];
                break;
            }
        }
        if (accepted == K) bonus_tok = target_argmax[K];
    } else {
        if (pc_download(s->h_logits, s->d_logits, (size_t)(K + 1) * (size_t)vocab * sizeof(float), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            free(draft_probs); free(target_probs);
            return -1;
        }
        for (int j = 0; j < K; j++) {
            const float *tlog = s->h_logits + (size_t)j * (size_t)vocab;
            int32_t g_tok = q4_build_dist_or_sample(tlog, vocab, sample_params,
                                                    verify_batch, j + 1, target_probs, rng_state);
            if (temp <= 1e-6f) {
                if (drafts[j] == g_tok) {
                    if (out_accepted_tokens) out_accepted_tokens[accepted] = drafts[j];
                    accepted++;
                } else {
                    bonus_tok = g_tok;
                    break;
                }
            } else {
                const double *q_p = draft_probs + (size_t)j * (size_t)vocab;
                double pd = q_p[drafts[j]];
                double pt = target_probs[drafts[j]];
                double ratio = (pd <= 0.0) ? (pt > 0.0 ? 1.0 : 0.0) : (pt / pd);
                if (ratio > 1.0) ratio = 1.0;
                double u = q4_rng_u01(rng_state);
                if (u < ratio) {
                    if (out_accepted_tokens) out_accepted_tokens[accepted] = drafts[j];
                    accepted++;
                } else {
                    /* Residual distribution `(p_target - p_draft)_+` */
                    double rsum = 0.0;
                    for (int v = 0; v < vocab; v++) {
                        double dv = target_probs[v] - q_p[v];
                        target_probs[v] = (dv > 0.0) ? dv : 0.0;
                        rsum += target_probs[v];
                    }
                    if (rsum <= 1e-12) {
                        bonus_tok = g_tok;
                    } else {
                        double ur = q4_rng_u01(rng_state) * rsum;
                        double acc = 0.0;
                        bonus_tok = 0;
                        for (int v = 0; v < vocab; v++) {
                            acc += target_probs[v];
                            if (ur <= acc) { bonus_tok = v; break; }
                        }
                    }
                    break;
                }
            }
        }
        if (accepted == K) {
            const float *tlog_k = s->h_logits + (size_t)K * (size_t)vocab;
            bonus_tok = q4_build_dist_or_sample(tlog_k, vocab, sample_params,
                                                verify_batch, K + 1, NULL, rng_state);
        }
    }

    free(draft_probs);
    free(target_probs);

    /* Phase 4: Exact 5-Subsystem Rollback (`a = accepted`, committed = `a + 1`, `next_pos = pos0 + a + 1`) */
    int next_pos = pos0 + accepted + 1;

    /* 1 & 2. Trunk QSA KV & 4-token k-pool cursor rewind */
    s->pos = next_pos;
    s->mrope_pos = mr0 + accepted + 1;
    if (s->live_tokens) s->live_len = next_pos;

    /* 3 & 4. Rollback 30 GDN FP32 states + 30 conv histories + Layer-1 PLE conv history + PLE n-gram window
       when `accepted < K` (when `accepted == K`, live GPU states are ALREADY at slot `K`!) */
    memcpy(s->ple_prev, ring_ple_prev[accepted], sizeof s->ple_prev);

    if (accepted < K) {
        int64_t st_elems = hp->ssm_dt_rank * hp->ssm_state_size * hp->ssm_state_size;
        int64_t ch_elems = 8192LL * 3LL;
        for (int rs = 0; rs < s->n_recr_trunk; rs++) {
            PcBuffer dst_s = s->d_gdn_state + (uint64_t)rs * (uint64_t)st_elems * 4ULL;
            PcBuffer src_s = s->d_ring_gdn_state + ((uint64_t)rs * Q4_VERIFY_SLOTS + (uint64_t)accepted) * (uint64_t)st_elems * 4ULL;
            PcArg acs[5] = { a_int(st_elems), a_int(0), a_int(0), a_view(src_s, 0, st_elems), a_view(dst_s, 0, st_elems) };
            if (q4_call(s, Q4K_COPY_F32, st_elems, 5, acs)) return -1;

            PcBuffer dst_c = s->d_gdn_conv_hist + (uint64_t)rs * (uint64_t)ch_elems * 4ULL;
            PcBuffer src_c = s->d_ring_gdn_conv_hist + ((uint64_t)rs * Q4_VERIFY_SLOTS + (uint64_t)accepted) * (uint64_t)ch_elems * 4ULL;
            PcArg acc[5] = { a_int(ch_elems), a_int(0), a_int(0), a_view(src_c, 0, ch_elems), a_view(dst_c, 0, ch_elems) };
            if (q4_call(s, Q4K_COPY_F32, ch_elems, 5, acc)) return -1;
        }
        if (hp->n_ple > 0 && s->d_ple_conv_hist) {
            int64_t ple_elems = hp->hc_dim * 9LL;
            PcArg acp[5] = {
                a_int(ple_elems), a_int((int64_t)accepted * ple_elems), a_int(0),
                a_view(s->d_ring_ple_conv_hist, 0, (int64_t)Q4_VERIFY_SLOTS * ple_elems),
                a_view(s->d_ple_conv_hist, 0, ple_elems)
            };
            if (q4_call(s, Q4K_COPY_F32, ple_elems, 5, acp)) return -1;
        }
    }

    /* 5. Rewind MTP KV to `pos0` (cell `pos0 - 1` ALREADY used exact `(current_token, h_trunk[pos0-1])`!),
       prime `accepted` exact trunk cells `pos0 .. pos0 + accepted - 1` using `(drafts[0..accepted-1], ring_trunk_hc[0..accepted-1])`,
       and set `s->d_mtp_h_nextn = ring_trunk_hc[accepted]` so `s->mtp_pos == next_pos - 1`! */
    s->mtp_pos = pos0;
    s->mtp_mrope_pos = mr0;
    if (accepted > 0) {
        if (q4_embed_only(s, drafts, accepted) != 0) return -1;
        if (q4_run_mtp_batch(s, s->d_inp_embd, s->d_ring_trunk_hc, NULL, accepted, 0, 0) != 0) return -1;
    }
    PcArg ah[5] = {
        a_int(hp->hc_dim), a_int((int64_t)accepted * hp->hc_dim), a_int(0),
        a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hp->hc_dim),
        a_view(s->d_mtp_h_nextn, 0, hp->hc_dim)
    };
    if (q4_call(s, Q4K_COPY_F32, hp->hc_dim, 5, ah)) return -1;
    s->mtp_mrope_pos = mr0 + accepted;

    s->logits_valid  = 1;
    s->logits_synced = 0;
    s->logits_slot   = accepted;
    *out_bonus_token = bonus_tok;
    return accepted;
}

/* ---- QSA Debug / Parity Introspection ---- */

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
    int64_t ipool_cap = (int64_t)((s->max_ctx + Q4_MAX_BATCH) / 4 + 4) * idx_dim;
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

void qwen4_session_unload_lora(Qwen4Session *s) {
    if (!s) return;
    int had_lora = (s->n_lora_binds > 0 || s->d_lora_w != 0 || s->d_lora_r != 0);
    if (had_lora) {
        q4_destroy_decode_graph(s);
        if (s->stream) pc_sync_stream(s->stream);
    }
    s->n_lora_binds = 0;
    s->lora_in_dispatch = 0;
    free(s->lora_binds);
    s->lora_binds = NULL;
    if (s->d_lora_w) { pc_free(s->d_lora_w); s->d_lora_w = 0; }
    if (s->d_lora_r) { pc_free(s->d_lora_r); s->d_lora_r = 0; }
    if (s->allocated_gpu_bytes >= s->lora_gpu_bytes) s->allocated_gpu_bytes -= s->lora_gpu_bytes;
    s->lora_gpu_bytes = 0;
    s->active_lora_id[0] = '\0';
    s->active_lora_path[0] = '\0';
    s->active_lora_scale = 0.0f;
    if (had_lora) {
        for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap(&s->snaps[i]);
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

    Q4CudaLoraBind *binds = (Q4CudaLoraBind *)calloc((size_t)ad.n_pairs, sizeof(Q4CudaLoraBind));
    if (!binds) {
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "out of memory allocating LoRA bindings");
        return -1;
    }

    size_t total_w_bytes = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        const Q4GpuTensor *tgt = resolve_cuda_lora_target(s, ad.pairs[i].target_name);
        if (!tgt || !tgt->present || tgt->cols != ad.pairs[i].in_dim || tgt->rows != ad.pairs[i].out_dim) {
            free(binds);
            qwen4_lora_free(&ad);
            if (err && err_bytes > 0) {
                snprintf(err, err_bytes, "LoRA target '%s' could not bind to active CUDA weight",
                         ad.pairs[i].target_name);
            }
            return -1;
        }
        binds[i].target = tgt;
        size_t ab = ((size_t)ad.pairs[i].rank_pad * (size_t)ad.pairs[i].in_dim * sizeof(float) + 255u) & ~(size_t)255u;
        size_t bb = ((size_t)ad.pairs[i].out_dim * (size_t)ad.pairs[i].rank_pad * sizeof(float) + 255u) & ~(size_t)255u;
        total_w_bytes += ab + bb;
    }

    size_t r_scr_bytes = (size_t)(Q4_MAX_BATCH * 4) * (size_t)ad.max_rank_pad * sizeof(float);
    PcBuffer d_w = 0, d_r = 0;
    if (pc_alloc(total_w_bytes, &d_w) != PC_OK || pc_alloc(r_scr_bytes, &d_r) != PC_OK) {
        if (d_w) pc_free(d_w);
        if (d_r) pc_free(d_r);
        free(binds);
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA buffer allocation failed for LoRA adapter");
        return -1;
    }

    size_t cur = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        const Qwen4LoraPair *p = &ad.pairs[i];
        size_t a_raw = (size_t)p->rank_pad * (size_t)p->in_dim * sizeof(float);
        size_t b_raw = (size_t)p->out_dim * (size_t)p->rank_pad * sizeof(float);
        size_t a_al = (a_raw + 255u) & ~(size_t)255u;
        size_t b_al = (b_raw + 255u) & ~(size_t)255u;

        if (pc_upload(d_w + cur, p->a_pad, a_raw, s->stream) != PC_OK) {
            pc_free(d_w); pc_free(d_r); free(binds); qwen4_lora_free(&ad);
            if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA upload failed for LoRA A");
            return -1;
        }
        binds[i].w_a.dev = d_w + cur;
        binds[i].w_a.nbytes = a_raw;
        binds[i].w_a.u16_count = (int64_t)(a_raw / 2u);
        binds[i].w_a.qtype = QWEN4_GGML_F32;
        binds[i].w_a.cols = p->in_dim;
        binds[i].w_a.rows = p->rank_pad;
        binds[i].w_a.depth = 1;
        binds[i].w_a.row_bytes = (int64_t)p->in_dim * 4;
        binds[i].w_a.present = 1;
        binds[i].w_a.aliased = 1;
        cur += a_al;

        if (pc_upload(d_w + cur, p->b_pad, b_raw, s->stream) != PC_OK) {
            pc_free(d_w); pc_free(d_r); free(binds); qwen4_lora_free(&ad);
            if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA upload failed for LoRA B");
            return -1;
        }
        binds[i].w_b.dev = d_w + cur;
        binds[i].w_b.nbytes = b_raw;
        binds[i].w_b.u16_count = (int64_t)(b_raw / 2u);
        binds[i].w_b.qtype = QWEN4_GGML_F32;
        binds[i].w_b.cols = p->rank_pad;
        binds[i].w_b.rows = p->out_dim;
        binds[i].w_b.depth = 1;
        binds[i].w_b.row_bytes = (int64_t)p->rank_pad * 4;
        binds[i].w_b.present = 1;
        binds[i].w_b.aliased = 1;
        cur += b_al;
    }
    (void)pc_sync_stream(s->stream);

    qwen4_session_unload_lora(s);
    q4_destroy_decode_graph(s);
    s->d_lora_w = d_w;
    s->d_lora_r = d_r;
    s->lora_gpu_bytes = (uint64_t)(total_w_bytes + r_scr_bytes);
    s->allocated_gpu_bytes += s->lora_gpu_bytes;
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
    for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap(&s->snaps[i]);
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
