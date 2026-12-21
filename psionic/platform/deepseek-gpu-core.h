/* Firm reason: 5 (shared backend-neutral GPU execution core for DeepSeek-V4.1 Metal 4 and CUDA .ptxb runtimes; all kernels, #authority admission, Ch 96 hot-cache, and prompt-skip logic come from psionic/lib/deepseek/) */
#ifndef PSIONIC_DEEPSEEK_GPU_CORE_H
#define PSIONIC_DEEPSEEK_GPU_CORE_H

#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"
#include "deepseek-cpu-moe-avx512.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#endif

enum {
    DSK_EMBED_HC_INIT = 0,
    DSK_HC_PREPARE,
    DSK_HC_FINISH,
    DSK_HC_COLLAPSE,
    DSK_RMSNORM_BF16,
    DSK_ENGRAM_DECODE_ROWS,
    DSK_ENGRAM_GATE_ADD,
    DSK_QUANTIZE_ACT_FP8,
    DSK_MATVEC_ANY,
    DSK_ROPE_KV_STAGE,
    DSK_KV_COMMIT_RING,
    DSK_COMPRESSOR_POOL_CHUNK,
    DSK_COMPRESSOR_SAVE_CARRY,
    DSK_INDEXER_SCORE,
    DSK_INDEXER_SELECT,
    DSK_MLA_SPARSE_ATTEND_UNROT,
    DSK_ROUTER_V41,
    DSK_MOE_GU_SWIGLU,
    DSK_MOE_DOWN_PROJ,
    DSK_MOE_COMBINE,
    DSK_CLAMPED_SWIGLU,
    DSK_MATVEC_TILE8,
    DSK_GROUPED_WO_A,
    DSK_MOE_DIRECT_DISPATCH,
    DSK_CAPTURE_DSPARK_TAP,
    DSK_BF16_TO_F32_VEC,
    DSK_DSPARK_KV_SEED,
    DSK_DSPARK_PREP_QKV,
    DSK_DSPARK_ATTN_STEP,
    DSK_EMBED_BF16_ROW,
    DSK_ADD_ARGMAX_F32,
    DSK_DSPARK_CONF_DOT,
    DSK_QUANT_MAYA_SUPERBLOCK,
    DSK_INDEXER_SCORE_GROUPED,
    DSK_COUNT
};

static const char *const G_DSK_NAMES[DSK_COUNT] = {
    "ds_embed_hc_init",
    "ds_hc_prepare",
    "ds_hc_finish",
    "ds_hc_collapse",
    "ds_rmsnorm_bf16",
    "ds_engram_decode_rows",
    "ds_engram_gate_add",
    "ds_quantize_act_fp8",
    "ds_matvec_any",
    "ds_rope_kv_stage",
    "ds_kv_commit_ring",
    "ds_compressor_pool_chunk",
    "ds_compressor_save_carry",
    "ds_indexer_score",
    "ds_indexer_select",
    "ds_mla_sparse_attend_unrot",
    "ds_router_v41",
    "ds_moe_gu_swiglu",
    "ds_moe_down_proj",
    "ds_moe_combine",
    "ds_clamped_swiglu",
    "ds_matvec_tile8",
    "ds_grouped_wo_a",
    "ds_moe_direct_dispatch",
    "ds_capture_dspark_tap",
    "ds_bf16_to_f32_vec",
    "ds_dspark_kv_seed",
    "ds_dspark_prep_qkv",
    "ds_dspark_attn_step",
    "ds_embed_bf16_row",
    "ds_add_argmax_f32",
    "ds_dspark_conf_dot",
    "ds_quant_maya_superblock",
    "ds_indexer_score_grouped"
};

static const int G_DSK_THREADS[DSK_COUNT] = {
    256, /* ds_embed_hc_init */
    256, /* ds_hc_prepare */
    256, /* ds_hc_finish */
    256, /* ds_hc_collapse */
    256, /* ds_rmsnorm_bf16 */
    256, /* ds_engram_decode_rows */
    256, /* ds_engram_gate_add */
    32,  /* ds_quantize_act_fp8 */
    128, /* ds_matvec_any */
    256, /* ds_rope_kv_stage */
    256, /* ds_kv_commit_ring */
    256, /* ds_compressor_pool_chunk */
    256, /* ds_compressor_save_carry */
    256, /* ds_indexer_score */
    32,  /* ds_indexer_select */
    128, /* ds_mla_sparse_attend_unrot */
    256, /* ds_router_v41 */
    128, /* ds_moe_gu_swiglu */
    128, /* ds_moe_down_proj */
    256, /* ds_moe_combine */
    256, /* ds_clamped_swiglu */
    128, /* ds_matvec_tile8 */
    128, /* ds_grouped_wo_a */
    256, /* ds_moe_direct_dispatch */
    256, /* ds_capture_dspark_tap */
    256, /* ds_bf16_to_f32_vec */
    256, /* ds_dspark_kv_seed */
    256, /* ds_dspark_prep_qkv */
    128, /* ds_dspark_attn_step */
    256, /* ds_embed_bf16_row */
    256, /* ds_add_argmax_f32 */
    256, /* ds_dspark_conf_dot */
    256, /* ds_quant_maya_superblock */
    256  /* ds_indexer_score_grouped */
};

static char g_ds_err[512];
static int  g_ds_1271_disable_grouped_idx = 0;
static int  g_ds_1271_disable_grouped_woa = 0;

void ds_set_1271_bench_mode(int disable_grouped_idx, int disable_grouped_woa);
void ds_set_1271_bench_mode(int disable_grouped_idx, int disable_grouped_woa) {
    g_ds_1271_disable_grouped_idx = disable_grouped_idx ? 1 : 0;
    g_ds_1271_disable_grouped_woa = disable_grouped_woa ? 1 : 0;
}

static void ds_set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_ds_err, sizeof(g_ds_err), fmt, ap);
    va_end(ap);
}

const char *ds_last_error(void) {
    return g_ds_err;
}

void ds_default_v41_topology(DsModelConfig *cfg) {
    int l;
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->layers = 40;
    cfg->dim = 4096;
    cfg->q_heads = 64;
    cfg->head_dim = 512;
    cfg->rope_dim = 64;
    cfg->idx_heads = 32;
    cfg->idx_dim = 128;
    cfg->win_cap = 128;
    cfg->block_size = 64;
    cfg->keep_blocks = 32;
    cfg->topk = 512;
    cfg->n_experts = 384;
    cfg->top_k = 8;
    cfg->inter = 1536;
    cfg->shared_inter = 1536;
    cfg->vocab = 129280;
    cfg->max_seq = 4096;
    cfg->max_chunk = 256;
    cfg->route_scale = 2.5f;
    cfg->swiglu_clamp = 10.0f;

    cfg->kv_sources[0] = 2;
    cfg->kv_sources[1] = 8;
    cfg->kv_sources[2] = 14;
    cfg->kv_sources[3] = 20;
    cfg->candidate_source = 20;

    for (l = 0; l < 40; l++) {
        if (l < 2) {
            cfg->ratios[l] = 0;
            cfg->kv_owner_of_layer[l] = -1;
        } else if (l < 8) {
            cfg->ratios[l] = 2;
            cfg->kv_owner_of_layer[l] = 0;
        } else if (l < 14) {
            cfg->ratios[l] = 2;
            cfg->kv_owner_of_layer[l] = 1;
        } else if (l < 20) {
            cfg->ratios[l] = 1;
            cfg->kv_owner_of_layer[l] = 2;
        } else {
            cfg->ratios[l] = 1;
            cfg->kv_owner_of_layer[l] = 3;
        }
    }
    cfg->engram_layers[0] = 1;
    cfg->engram_layers[1] = 11;
    cfg->engram_layers[2] = 21;
    cfg->engram_layers[3] = 31;
    cfg->engram_rows_total = 0;
    cfg->engram_qtype = DS_QT_Q6_K;
    cfg->vram_slots_per_layer = 32;
    cfg->role = DS_ROLE_COLOCATED;
    cfg->layer_start = 0;
    cfg->layer_end = 40;
    cfg->has_embed = 1;
    cfg->has_readout = 1;
}

void ds_default_v41_1214_topology(DsModelConfig *cfg) {
    static const int k_idx_src[DS_INDEX_OWNERS] = { 2, 8, 14, 20, 24, 28, 32, 36 };
    int l, k;
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->layers = 40;
    cfg->dim = 5120;
    cfg->q_heads = 64;
    cfg->head_dim = 512;
    cfg->rope_dim = 64;
    cfg->idx_heads = 32;
    cfg->idx_dim = 128;
    cfg->win_cap = 128;
    cfg->block_size = 8;
    cfg->keep_blocks = 2048;
    cfg->topk = 512;
    cfg->n_experts = 384;
    cfg->top_k = 6;
    cfg->inter = 2304;
    cfg->shared_inter = 2304;
    cfg->vocab = 129280;
    cfg->max_seq = 8192;
    cfg->max_chunk = 64;
    cfg->route_scale = 1.5f;
    cfg->swiglu_clamp = 10.0f;

    cfg->kv_sources[0] = 2;
    cfg->kv_sources[1] = 8;
    cfg->kv_sources[2] = 14;
    cfg->kv_sources[3] = 20;
    cfg->candidate_source = 20;

    cfg->use_shared_idx_owners = 1;
    for (k = 0; k < DS_INDEX_OWNERS; k++) cfg->index_sources[k] = k_idx_src[k];

    for (l = 0; l < 40; l++) {
        int32_t links[7] = { 0 };
        coax_v_s32 vl = { links, 7 };
        (void)ds_coax_flash_links(l, vl);
        cfg->ratios[l] = (int)links[0];
        cfg->kv_owner_of_layer[l] = -1;
        cfg->index_owner_of_layer[l] = -1;
        for (k = 0; k < DS_KV_OWNERS; k++) {
            if (cfg->kv_sources[k] == (int)links[1]) { cfg->kv_owner_of_layer[l] = k; break; }
        }
        for (k = 0; k < DS_INDEX_OWNERS; k++) {
            if (cfg->index_sources[k] == (int)links[2]) { cfg->index_owner_of_layer[l] = k; break; }
        }
    }

    cfg->engram_layers[0] = 1;
    cfg->engram_layers[1] = 14;
    cfg->engram_layers[2] = -1;
    cfg->engram_layers[3] = -1;
    cfg->engram_rows_per_slot[0] = 384006168;
    cfg->engram_rows_per_slot[1] = 384016682;
    cfg->engram_rows_total = 384006168;
    cfg->engram_qtype = DS_QT_FP8_UE8M0;

    cfg->q_lora_rank = 1280;
    cfg->has_kv_norm = 1;
    cfg->o_groups = 8;
    cfg->o_lora_rank = 1024;
    cfg->idx_uses_qrn = 1;

    cfg->layer_start = 0;
    cfg->layer_end = 40;
    cfg->has_embed = 1;
    cfg->has_readout = 1;
    cfg->dspark_layers = 0;
    cfg->dspark_block_size = 5;
    cfg->dspark_noise_token = 128799;
    cfg->dspark_n_experts = 128;
    cfg->dspark_top_k = 3;
    cfg->dspark_markov_rank = 256;

    cfg->vram_slots_per_layer = 384;
    cfg->role = DS_ROLE_COLOCATED;
}

const char *ds_role_name(int role) {
    switch (role) {
        case DS_ROLE_COLOCATED:   return "colocated";
        case DS_ROLE_PREFILL_L20: return "prefill_l20";
        case DS_ROLE_DECODE:      return "decode";
        case DS_ROLE_PP_STAGE:    return "pp_stage";
        default:                  return "invalid";
    }
}

int ds_parse_role(const char *s, int *out_role) {
    if (!s || !out_role) return 0;
    if (strcmp(s, "colocated") == 0)   { *out_role = DS_ROLE_COLOCATED;   return 1; }
    if (strcmp(s, "prefill_l20") == 0) { *out_role = DS_ROLE_PREFILL_L20; return 1; }
    if (strcmp(s, "decode") == 0)      { *out_role = DS_ROLE_DECODE;      return 1; }
    if (strcmp(s, "pp_stage") == 0)    { *out_role = DS_ROLE_PP_STAGE;    return 1; }
    return 0;
}

size_t ds_quant_row_bytes(int qtype, int cols) {
    if (cols <= 0) return 0;
    switch (qtype) {
        case DS_QT_F32:       return (size_t)cols * 4u;
        case DS_QT_BF16:      return (size_t)cols * 2u;
        case DS_QT_Q8_0:      return ((size_t)cols / 32u) * 34u;
        case DS_QT_Q6_K:      return ((size_t)cols / 256u) * 210u;
        case DS_QT_IQ2_XXS:   return ((size_t)cols / 256u) * 66u;
        case DS_QT_IQ2_XS:    return ((size_t)cols / 256u) * 74u;
        case DS_QT_IQ2_S:     return ((size_t)cols / 256u) * 82u;
        case DS_QT_IQ3_XXS:   return ((size_t)cols / 256u) * 98u;
        case DS_QT_IQ3_S:     return ((size_t)cols / 256u) * 110u;
        case DS_QT_FP4_UE8M0: return (size_t)cols / 2u;
        case DS_QT_FP8_UE8M0: return (size_t)cols;
        default:              return 0;
    }
}

void ds_fill_iq_grids_u32(uint32_t out_words[4384]) {
    coax_v_u32 v;
    v.data = out_words;
    v.count = 4384;
    (void)ds_coax_fill_iq_grids(v);
}

/* ---- Backend-Provided Primitive Hooks (implemented before including this core) ----
   Types:
     DsGpuBuf, DsGpuModule, DsGpuKernel, DsGpuStream, DsGpuArg
   Functions:
     DsStatus dsg_open_device(size_t *total_bytes_out, int *unified_out);
     DsStatus dsg_compile(const void *img, size_t len, DsGpuModule *mod_out, DsGpuKernel kernels_out[DSK_COUNT]);
     void     dsg_unload(DsGpuModule mod, DsGpuKernel kernels[DSK_COUNT]);
     DsStatus dsg_stream_create(DsGpuStream *st_out);
     void     dsg_stream_destroy(DsGpuStream st);
     DsStatus dsg_alloc(size_t bytes, DsGpuBuf *buf_out);
     void     dsg_free(DsGpuBuf buf);
     DsStatus dsg_upload(DsGpuBuf dst, size_t dst_off, const void *src, size_t bytes, DsGpuStream st);
     DsStatus dsg_download(void *dst, DsGpuBuf src, size_t src_off, size_t bytes, DsGpuStream st);
     DsStatus dsg_sync(DsGpuStream st);
     DsGpuArg dsg_arg_int(int64_t v);
     DsGpuArg dsg_arg_f32(float v);
     DsGpuArg dsg_arg_view(DsGpuBuf buf, size_t byte_off, int64_t elem_count);
     DsStatus dsg_launch(DsGpuStream st, DsGpuKernel k, int64_t items, int threads, const DsGpuArg *args, int nargs);
*/

typedef struct {
    int qtype;
    DsGpuBuf w_buf;
    int64_t w_u16_count;
    DsGpuBuf sc_buf;
    int64_t sc_u8_count;
    int owns_sc;
} DsGpuMat;

typedef struct {
    DsGpuBuf hc_attn_fn, hc_attn_scale, hc_attn_base;
    DsGpuBuf hc_ffn_fn, hc_ffn_scale, hc_ffn_base;

    int has_engram;
    int engram_slot_pair; /* 0 for early layers, 1 for later layers */
    int engram_rows;
    const uint8_t *host_engram_table;
    size_t host_engram_bytes;
    const uint8_t *host_engram_scales;
    size_t host_engram_scales_bytes;
    const int32_t *override_engram_rows24; /* non-NULL when received over PP=4 wire */
    DsGpuBuf engram_q, engram_k;
    DsGpuMat engram_wkv;

    DsGpuBuf attn_norm;
    DsGpuMat wq, wkv, wo;
    DsGpuMat wq_a, wq_b;
    DsGpuBuf q_norm, kv_norm;
    DsGpuMat wo_a, wo_b;
    DsGpuBuf attn_sink;

    int is_kv_owner;
    int kv_owner_slot;
    DsGpuMat comp_wkv, comp_wgate;
    DsGpuBuf comp_norm, idx_wk, idx_knorm;

    int has_indexer;
    DsGpuMat idx_wq, idx_ww;

    DsGpuBuf ffn_norm;
    DsGpuMat shared_w1, shared_w3, shared_w2;

    int has_moe;
    int moe_n_experts;
    int moe_top_k;
    int all_experts_in_vram;
    DsGpuMat router_gate;
    DsGpuBuf router_bias;
    int qtype_routed_gu;
    int qtype_routed_dn;
    size_t expert_stride_bytes;
    size_t expert_scale_stride;
    size_t w3_byte_off, w3_scale_off;
    size_t w2_byte_off, w2_scale_off;
    const uint8_t *host_experts_w;
    const uint8_t *host_experts_sc;
    const float *host_router_bias;
    DsGpuBuf vram_experts_w;
    DsGpuBuf vram_experts_sc;
    int has_vram_w, has_vram_sc;
    int vram_slots;
    int victim_cursor;
    int vram_slot_eids[384];
    uint8_t *cold_experts_w;
    size_t cold_stride_bytes;
    size_t cold_mmap_bytes;
    int has_cold2;
#define DS_COLD_RING_SLOTS 8
#define DS_MAX_TRANS_MISS  55
    int16_t cold_idx_of_eid[384];
    int cold_ring_eids[DS_COLD_RING_SLOTS];
    uint32_t cold_ring_tick[DS_COLD_RING_SLOTS];
    uint32_t ring_step_clock;
    int cold_ring_cursor;
    uint8_t *pin_cold_w;
    int16_t pin_cold_idx[384];

    /* Persistent per-layer circular FP8 window KV cache [win_cap, head_dim]. */
    DsGpuBuf win_data;
    DsGpuBuf win_scales;
    DsGpuGraph pre_moe_graphs[DS_MAX_SPEC_TOK + 1];
    DsGpuGraph shared_ffn_graphs[DS_MAX_SPEC_TOK + 1];
    DsGpuGraph post_moe_hit_graphs[DS_MAX_SPEC_TOK + 1];

    /* #1271 Adaptive TP <-> EP MoE dual views derived from contiguous EP shards. */
    int tp_ep_active;
    int ep_start_eid, ep_end_eid;
    int tp_inter;
    size_t tp_expert_stride_bytes, tp_expert_scale_stride;
    size_t tp_w3_byte_off, tp_w3_scale_off, tp_w2_byte_off, tp_w2_scale_off;
    DsGpuBuf tp_vram_w, tp_vram_sc;
    DsGpuBuf ep_vram_w, ep_vram_sc;
} DsGpuLayer;

typedef struct {
    int ratio;
    int comp_cap;
    DsGpuBuf old_kv;      /* [head_dim] f32 */
    DsGpuBuf old_gate;    /* [head_dim] f32 */
    DsGpuBuf comp_data;   /* [comp_cap * (head_dim / 2)] u8 */
    DsGpuBuf comp_scales; /* [comp_cap * (head_dim / 16)] u8 */
    DsGpuBuf key_data;    /* [comp_cap * (idx_dim / 2)] u8 */
    DsGpuBuf key_scales;  /* [comp_cap * (idx_dim / 32)] u8 */
} DsGpuKvOwner;

typedef struct {
    DsGpuBuf picks_buf;   /* [max_chunk * topk] s32 */
    DsGpuBuf counts_buf;  /* [max_chunk] s32 */
} DsGpuIdxOwner;

typedef struct {
    int active;
    DsGpuMat main_proj;
    DsGpuBuf main_norm;
    DsGpuBuf final_norm;
    DsGpuBuf markov_embed;
    DsGpuMat markov_head;
    DsGpuBuf conf_proj;
    DsGpuLayer layers[DS_DSPARK_LAYERS];

    DsGpuBuf mtp_win_kv;       /* [3 * win_cap * head_dim] u16 */
    DsGpuBuf taps_bf16;        /* [max_chunk * 3 * dim] u16 */
    DsGpuBuf taps_f32;         /* [max_chunk * 3 * dim] f32 */
    DsGpuBuf last_taps_bf16;   /* [3 * dim] u16 */
    DsGpuBuf main_x_buf;       /* [max_chunk * dim] f32 */
    DsGpuBuf q_rot_f32_buf;    /* [5 * q_heads * head_dim] f32 */
    DsGpuBuf dkv_rot_bf16_buf; /* [5 * head_dim] u16 */
    DsGpuBuf base_logits_buf;  /* [6 * vocab] f32 */
    DsGpuBuf mbias_buf;        /* [vocab] f32 */
    DsGpuBuf memb_buf;         /* [256] f32 */
    DsGpuBuf greedy_ids_buf;   /* [max_chunk] s32 */
    DsGpuBuf conf_out_buf;     /* [5] f32 */
    DsGpuGraph draft_graph;
} DsGpuDspark;

struct DsEngine {
    DsModelConfig cfg;
    int layer_start;
    int layer_end;
    int active_layers;
    int has_embed;
    int has_readout;
    size_t gpu_weight_bytes;
    size_t gpu_total_alloc_bytes;
    DsGpuModule module;
    DsGpuKernel kernels[DSK_COUNT];
    DsGpuStream stream;
    DsGpuStream aux_stream;
    DsGpuEvent ev_pre_moe;
    DsGpuEvent ev_shared_done;
    int shared_deferred;

    DsGpuBuf zero_buf;
    DsGpuBuf step_pos_buf;
    int32_t *h_step_pos; int pin_step_pos;
    int all_layers_vram;
    int moe_layers_count;
    DsGpuGraph stage_graphs[DS_MAX_SPEC_TOK + 1];
    DsGpuBuf grids_buf;
    DsGpuBuf rope_win_buf;
    DsGpuBuf rope_comp_buf;
    float *owned_rope_win;
    float *owned_rope_comp;
    uint32_t *owned_engram_map;

    DsGpuMat embed;
    DsGpuBuf final_norm;
    DsGpuMat lm_head;
    DsGpuLayer layers[DS_MAX_LAYERS];
    DsGpuKvOwner kv_owners[DS_KV_OWNERS];
    DsGpuIdxOwner idx_owners[DS_INDEX_OWNERS];
    DsGpuDspark dspark;

    /* Chunk-scoped device workspace (sized for max_chunk tokens). */
    DsGpuBuf tok_ids_buf;
    DsGpuBuf x_hc_a, x_hc_b;
    DsGpuBuf carry_a, carry_b;
    DsGpuBuf sub_buf, mix_buf, norm_buf, norm_q_buf, act_q_buf;
    DsGpuBuf q_lora_buf, q_lora_norm_buf, wo_mid_buf;
    DsGpuBuf q_in_buf, kv_in_buf, q_rot_buf;
    DsGpuBuf stage_data_buf, stage_scales_buf;
    DsGpuBuf ckv_in_buf, cgate_in_buf;
    DsGpuBuf iq_buf, iw_buf;
    DsGpuBuf scores_buf, cand_mask_buf, block_work_buf, heap_work_buf;
    DsGpuBuf picks_buf, counts_buf;
    DsGpuBuf attn_scores_work_buf, attn_out_buf, branch_buf;
    DsGpuBuf engram_pkt_buf, engram_rows_f32_buf, engram_kv_buf;
    DsGpuBuf shared_g_buf, shared_u_buf, shared_act_buf, shared_out_buf;
    DsGpuBuf rlogits_buf, rused_buf, rids_buf, rwts_buf;
    DsGpuBuf disp_tok_buf, disp_wt_buf, disp_slot_buf, tok_map_buf;
    DsGpuBuf miss_w_buf, miss_sc_buf;
    DsGpuBuf moe_act_buf, moe_part_buf;
    DsGpuBuf readout_buf, logits_buf;

    /* Tracked byte sizes for fast --zdr device zeroing. */
    size_t act_q_bytes;
    size_t max_comp_cap;
    size_t max_miss_w_bytes;
    size_t max_miss_sc_bytes;

    /* Host staging buffers for Ch 96 MoE routing, Engram gather, PP=4 wire & speculative rollback. */
    int32_t *h_rids;      int pin_rids;
    float *h_rwts;        int pin_rwts;
    float *h_rlogits;     int pin_rlogits;
    int32_t *h_disp_tok;  int pin_disp_tok;
    float *h_disp_wt;     int pin_disp_wt;
    int32_t *h_disp_slot; int pin_disp_slot;
    int32_t *h_tok_map;   int pin_tok_map;
    uint8_t *h_miss_w;    int pin_miss_w;
    size_t h_miss_w_cap;
    uint8_t *h_miss_sc;   int pin_miss_sc;
    uint8_t *h_engram_pkt;int pin_engram_pkt;
    uint32_t iq3s_grid[512];
    uint64_t iq2s_grid[1024];
    float *h_cpu_norm;    int pin_cpu_norm;
    float *h_cpu_part;    int pin_cpu_part;
    float *h_cpu_act;
    int use_cpu_cold;

    int32_t *h_pp_engram_rows; /* [max_chunk * 24] */
    uint8_t *h_pp_scratch;     /* reusable pinned host staging for PP=4 pack/unpack */
    int pin_pp_scratch;
    size_t h_pp_scratch_cap;
    DsGpuKernel pp_sg_kernel;
    DsGpuKernel ring_rs_kernel;
    DsGpuKernel fused_k[8];
    int ffn_prep_done;
    int disp_ready;
    DsGpuBuf pp_io_buf;
    size_t pp_io_cap;
    int moe_world_size;
    int moe_rank;
    int ep_switch_tokens;
    uint64_t tp_moe_dispatches;
    uint64_t ep_moe_dispatches;

    /* Speculative V<=6 on-GPU state backup for exact 0-ULP partial-acceptance rollback (zero SPDM PCIe). */
    int spec_pending_pos;
    int spec_pending_ntok;
    int32_t spec_prev_last_tok[3];
    DsGpuBuf spec_win_data_buf;    /* [DS_MAX_LAYERS * DS_MAX_SPEC_TOK * head_dim] */
    DsGpuBuf spec_win_scales_buf;  /* [DS_MAX_LAYERS * DS_MAX_SPEC_TOK * (head_dim / 32)] */
    DsGpuBuf spec_ckv_buf;         /* [DS_KV_OWNERS * DS_MAX_SPEC_TOK * head_dim * sizeof(float)] */
    DsGpuBuf spec_cgate_buf;       /* [DS_KV_OWNERS * DS_MAX_SPEC_TOK * head_dim * sizeof(float)] */
    DsGpuBuf spec_prev_old_kv_buf; /* [DS_KV_OWNERS * head_dim * sizeof(float)] */
    DsGpuBuf spec_prev_old_gate_buf;/* [DS_KV_OWNERS * head_dim * sizeof(float)] */

    /* Ch 96 #authority hot-cache state (`hot-cache.coax` / `hot-swap.coax`). */
    coax_t_DcConfig hot_cfg;
    coax_t_DcHeader hot_head;
    int hot_seeded;
    int64_t *hot_heat;
    int64_t *hot_slots;
    int64_t *hot_work_h;
    int64_t *hot_work_s;
    coax_t_DcMove *hot_moves;
    coax_t_DcMove *hot_moves_w;
    int64_t *hot_init_profile;
    int32_t *req_heat;

    /* Sequence position & 4-gram Engram token lookback state. */
    int seq_len;
    int max_seq_touched;
    int last_tok[3]; /* [t-1, t-2, t-3], -1 when absent */
    DsEngineStats stats;
};

struct DsSnapshot {
    int seq_len;
    int last_tok[3];
    uint8_t *win_data_all;
    uint8_t *win_scales_all;
    float *old_kv_all;
    float *old_gate_all;
    uint8_t *comp_data_all;
    uint8_t *comp_scales_all;
    uint8_t *key_data_all;
    uint8_t *key_scales_all;
    uint16_t *mtp_win_kv_all;
    uint16_t *last_taps_bf16;
};

static int ds_matrix_needs_act_fp8(int qtype) {
    return qtype == DS_QT_FP8_UE8M0 || qtype == DS_QT_FP4_UE8M0;
}

static DsStatus ds_alloc_tracked(DsEngine *eng, size_t bytes, int is_weight, DsGpuBuf *out) {
    DsStatus st = dsg_alloc(bytes, out);
    if (st == DS_OK && eng) {
        eng->gpu_total_alloc_bytes += bytes;
        if (is_weight) eng->gpu_weight_bytes += bytes;
    }
    return st;
}

static DsStatus ds_upload_mat(
    DsEngine *eng, const DsQuantMatrix *src, int rows, int cols, int enforce_trunk_8bit, const char *label, DsGpuMat *dst
) {
    size_t row_b, expected_w;
    DsStatus st;
    memset(dst, 0, sizeof(*dst));
    dst->qtype = src->qtype;
    if (enforce_trunk_8bit && !dq_qtype_at_least_8bit((int64_t)src->qtype)) {
        ds_set_err("trunk tensor '%s' qtype=%d violates >= 8-bit Maya-S invariant", label, src->qtype);
        return DS_ERR_ADMIT;
    }
    row_b = ds_quant_row_bytes(src->qtype, cols);
    expected_w = (size_t)rows * row_b;
    if (!src->weights || row_b == 0 || src->weight_bytes < expected_w || (expected_w & 1u) != 0u) {
        ds_set_err("invalid weight bytes for '%s' (got %zu, need %zu)", label, src->weight_bytes, expected_w);
        return DS_ERR_ARG;
    }
    st = ds_alloc_tracked(eng, expected_w, 1, &dst->w_buf);
    if (st != DS_OK) return st;
    st = dsg_upload(dst->w_buf, 0, src->weights, expected_w, eng->stream);
    if (st != DS_OK) return st;
    dst->w_u16_count = (int64_t)(expected_w / 2u);

    if (src->qtype == DS_QT_FP8_UE8M0 || src->qtype == DS_QT_FP4_UE8M0) {
        size_t need_sc = (src->qtype == DS_QT_FP8_UE8M0)
            ? (((size_t)rows + 31u) / 32u) * ((size_t)cols / 32u)
            : (size_t)rows * ((size_t)cols / 32u);
        if (!src->scales || src->scale_bytes < need_sc) {
            ds_set_err("missing UE8M0 scales for '%s' (got %zu, need %zu)", label, src->scale_bytes, need_sc);
            return DS_ERR_ARG;
        }
        st = ds_alloc_tracked(eng, need_sc, 1, &dst->sc_buf);
        if (st != DS_OK) return st;
        st = dsg_upload(dst->sc_buf, 0, src->scales, need_sc, eng->stream);
        if (st != DS_OK) return st;
        dst->sc_u8_count = (int64_t)need_sc;
        dst->owns_sc = 1;
    } else {
        dst->sc_buf = eng->zero_buf;
        dst->sc_u8_count = 1;
        dst->owns_sc = 0;
    }
    return DS_OK;
}


static void ds_free_mat(DsGpuMat *m) {
    if (!m) return;
    dsg_free(m->w_buf);
    if (m->owns_sc) dsg_free(m->sc_buf);
    memset(m, 0, sizeof(*m));
}

static DsStatus ds_upload_vec(DsEngine *eng, const void *src, size_t bytes, const char *label, DsGpuBuf *out) {
    DsStatus st;
    if (!src || bytes == 0) {
        ds_set_err("null vector '%s'", label);
        return DS_ERR_ARG;
    }
    st = ds_alloc_tracked(eng, bytes, 1, out);
    if (st != DS_OK) return st;
    return dsg_upload(*out, 0, src, bytes, eng->stream);
}

static void ds_host_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    {
        volatile uint8_t *vp = (volatile uint8_t *)ptr;
        size_t i;
        for (i = 0; i < len; i++) vp[i] = 0u;
    }
}

static DsStatus ds_launch_multi_matvec2(
    DsEngine *eng, const DsGpuMat *mA, int rowsA, DsGpuBuf xA, DsGpuBuf outA,
    const DsGpuMat *mB, int rowsB, DsGpuBuf xB, DsGpuBuf outB, int cols, int n_tok
) {
    int64_t rgA = (rowsA + 15) / 16, rgB = (rowsB + 15) / 16;
    int64_t tiles = (n_tok + 7) / 8;
    DsGpuArg a[14];
    a[0] = dsg_arg_int(rowsA); a[1] = dsg_arg_int(rowsB);
    a[2] = dsg_arg_int(cols);  a[3] = dsg_arg_int(n_tok);
    a[4] = dsg_arg_int(mA->qtype); a[5] = dsg_arg_int(mB->qtype);
    a[6] = dsg_arg_view(mA->w_buf, 0, mA->w_u16_count);
    a[7] = dsg_arg_view(mA->sc_buf, 0, mA->sc_u8_count);
    a[8] = dsg_arg_view(xA, 0, (int64_t)n_tok * cols);
    a[9] = dsg_arg_view(outA, 0, (int64_t)n_tok * rowsA);
    a[10] = dsg_arg_view(mB->w_buf, 0, mB->w_u16_count);
    a[11] = dsg_arg_view(mB->sc_buf, 0, mB->sc_u8_count);
    a[12] = dsg_arg_view(xB, 0, (int64_t)n_tok * cols);
    a[13] = dsg_arg_view(outB, 0, (int64_t)n_tok * rowsB);
    return dsg_launch(eng->stream, eng->fused_k[3], (rgA + rgB) * tiles, 128, a, 14);
}

static DsStatus ds_launch_quantize_act_fp8(
    DsEngine *eng, int64_t n_blocks, DsGpuBuf x_f32_buf, size_t x_byte_off, int64_t elem_cnt
) {
    DsGpuArg qargs[3];
    int64_t items = dsg_cuda_fast_tiling() ? ((n_blocks + 7) / 8) : n_blocks;
    int thr = dsg_cuda_fast_tiling() ? 256 : G_DSK_THREADS[DSK_QUANTIZE_ACT_FP8];
    qargs[0] = dsg_arg_int(n_blocks);
    qargs[1] = dsg_arg_view(x_f32_buf, x_byte_off, elem_cnt);
    qargs[2] = dsg_arg_view(eng->act_q_buf, 0, elem_cnt);
    return dsg_launch(eng->stream, eng->kernels[DSK_QUANTIZE_ACT_FP8], items, thr, qargs, 3);
}

static DsStatus ds_launch_matvec_ex(
    DsEngine *eng, const DsGpuMat *mat, int rows, int cols, int n_tok,
    DsGpuBuf x_f32_buf, size_t x_byte_off, DsGpuBuf out_buf, size_t out_byte_off, int act_q_ready
) {
    DsGpuBuf xin = x_f32_buf;
    size_t xin_off = x_byte_off;
    DsStatus st;
    if (ds_matrix_needs_act_fp8(mat->qtype)) {
        if (!act_q_ready) {
            int64_t n_blocks = (int64_t)n_tok * (int64_t)(cols / 32);
            st = ds_launch_quantize_act_fp8(eng, n_blocks, x_f32_buf, x_byte_off, (int64_t)n_tok * cols);
            if (st != DS_OK) return st;
        }
        xin = eng->act_q_buf;
        xin_off = 0;
    }
    if (n_tok >= 1 &&
        (mat->qtype == DS_QT_FP4_UE8M0 || mat->qtype == DS_QT_FP8_UE8M0 ||
         mat->qtype == DS_QT_Q8_0 || mat->qtype == DS_QT_BF16)) {
        int r_div = dsg_cuda_fast_tiling() ? 16 : 4;
        int64_t row_groups = (rows + r_div - 1) / r_div;
        int64_t tiles = (n_tok + 7) / 8;
        int64_t items = row_groups * tiles;
        DsGpuArg args[9];
        args[0] = dsg_arg_int(rows);
        args[1] = dsg_arg_int(cols);
        args[2] = dsg_arg_int(n_tok);
        args[3] = dsg_arg_int(mat->qtype);
        args[4] = dsg_arg_view(mat->w_buf, 0, mat->w_u16_count);
        args[5] = dsg_arg_view(mat->sc_buf, 0, mat->sc_u8_count);
        args[6] = dsg_arg_view(eng->grids_buf, 0, 4384);
        args[7] = dsg_arg_view(xin, xin_off, (int64_t)n_tok * cols);
        args[8] = dsg_arg_view(out_buf, out_byte_off, (int64_t)n_tok * rows);
        return dsg_launch(eng->stream, eng->kernels[DSK_MATVEC_TILE8], items,
                          G_DSK_THREADS[DSK_MATVEC_TILE8], args, 9);
    }
    {
        int64_t row_groups = (rows + 3) / 4;
        int64_t items = row_groups * (int64_t)n_tok;
        DsGpuArg args[9];
        args[0] = dsg_arg_int(rows);
        args[1] = dsg_arg_int(cols);
        args[2] = dsg_arg_int(n_tok);
        args[3] = dsg_arg_int(mat->qtype);
        args[4] = dsg_arg_view(mat->w_buf, 0, mat->w_u16_count);
        args[5] = dsg_arg_view(mat->sc_buf, 0, mat->sc_u8_count);
        args[6] = dsg_arg_view(eng->grids_buf, 0, 4384);
        args[7] = dsg_arg_view(xin, xin_off, (int64_t)n_tok * cols);
        args[8] = dsg_arg_view(out_buf, out_byte_off, (int64_t)n_tok * rows);
        return dsg_launch(eng->stream, eng->kernels[DSK_MATVEC_ANY], items,
                          G_DSK_THREADS[DSK_MATVEC_ANY], args, 9);
    }
}

static DsStatus ds_launch_matvec(
    DsEngine *eng, const DsGpuMat *mat, int rows, int cols, int n_tok,
    DsGpuBuf x_f32_buf, size_t x_byte_off, DsGpuBuf out_buf, size_t out_byte_off
) {
    return ds_launch_matvec_ex(eng, mat, rows, cols, n_tok, x_f32_buf, x_byte_off, out_buf, out_byte_off, 0);
}

static DsStatus ds_launch_grouped_wo_a_strided(
    DsEngine *eng, const DsGpuMat *wo_a, int o_groups, int o_lora, int g_dim, int n_tok,
    int out_stride, DsGpuBuf x_f32_buf, DsGpuBuf out_buf, int act_q_ready
) {
    DsGpuBuf xin = x_f32_buf;
    int rows = o_groups * o_lora;
    int eff_out_stride = (out_stride > 0) ? out_stride : rows;
    int in_stride = o_groups * g_dim;
    DsStatus st;
    if (ds_matrix_needs_act_fp8(wo_a->qtype)) {
        if (!act_q_ready) {
            int64_t n_blocks = (int64_t)n_tok * (int64_t)(in_stride / 32);
            st = ds_launch_quantize_act_fp8(eng, n_blocks, x_f32_buf, 0, (int64_t)n_tok * in_stride);
            if (st != DS_OK) return st;
        }
        xin = eng->act_q_buf;
    }
    {
        int r_div = dsg_cuda_fast_tiling() ? 16 : 4;
        int64_t rg_per_grp = (o_lora + r_div - 1) / r_div;
        int64_t row_groups = (int64_t)o_groups * rg_per_grp;
        int64_t tiles = (n_tok + 7) / 8;
        int64_t items = row_groups * tiles;
        int use_unstrided_stage = (g_ds_1271_disable_grouped_woa && n_tok >= 2 &&
                                   eng->q_in_buf != (DsGpuBuf)0 && out_buf != eng->q_in_buf &&
                                   (size_t)n_tok * (size_t)rows <=
                                       (size_t)eng->cfg.max_chunk * (size_t)(eng->cfg.q_heads * eng->cfg.head_dim)) ? 1 : 0;
        DsGpuBuf k_out = use_unstrided_stage ? eng->q_in_buf : out_buf;
        int k_stride = use_unstrided_stage ? rows : eff_out_stride;
        DsGpuArg args[11];
        args[0]  = dsg_arg_int(o_groups);
        args[1]  = dsg_arg_int(o_lora);
        args[2]  = dsg_arg_int(g_dim);
        args[3]  = dsg_arg_int(n_tok);
        args[4]  = dsg_arg_int(k_stride);
        args[5]  = dsg_arg_int(wo_a->qtype);
        args[6]  = dsg_arg_view(wo_a->w_buf, 0, wo_a->w_u16_count);
        args[7]  = dsg_arg_view(wo_a->sc_buf, 0, wo_a->sc_u8_count);
        args[8]  = dsg_arg_view(eng->grids_buf, 0, 4384);
        args[9]  = dsg_arg_view(xin, 0, (int64_t)n_tok * in_stride);
        args[10] = dsg_arg_view(k_out, 0, (int64_t)n_tok * k_stride);
        st = dsg_launch(eng->stream, eng->kernels[DSK_GROUPED_WO_A], items,
                        G_DSK_THREADS[DSK_GROUPED_WO_A], args, 11);
        if (st != DS_OK || !use_unstrided_stage) return st;
        if (eff_out_stride == rows) {
            return dsg_copy_d2d(out_buf, 0, k_out, 0, (size_t)n_tok * (size_t)rows * sizeof(float), eng->stream);
        }
        for (int t = 0; t < n_tok; t++) {
            st = dsg_copy_d2d(out_buf, (size_t)t * (size_t)eff_out_stride * sizeof(float),
                              k_out, (size_t)t * (size_t)rows * sizeof(float),
                              (size_t)rows * sizeof(float), eng->stream);
            if (st != DS_OK) return st;
        }
        return DS_OK;
    }
}

static DsStatus ds_launch_grouped_wo_a_ex(
    DsEngine *eng, const DsGpuMat *wo_a, int o_groups, int o_lora, int g_dim, int n_tok,
    DsGpuBuf x_f32_buf, DsGpuBuf out_buf, int act_q_ready
) {
    return ds_launch_grouped_wo_a_strided(
        eng, wo_a, o_groups, o_lora, g_dim, n_tok, o_groups * o_lora, x_f32_buf, out_buf, act_q_ready
    );
}

static DsStatus ds_launch_grouped_wo_a(
    DsEngine *eng, const DsGpuMat *wo_a, int o_groups, int o_lora, int g_dim, int n_tok,
    DsGpuBuf x_f32_buf, DsGpuBuf out_buf
) {
    return ds_launch_grouped_wo_a_ex(eng, wo_a, o_groups, o_lora, g_dim, n_tok, x_f32_buf, out_buf, 0);
}

static void ds_promote_hot_slots_now(DsEngine *eng);

#if defined(__linux__)
typedef struct { DsEngine *eng; int tid; int nthreads; } DsColdPrefaultTask;
static void *ds_prefault_cold_worker(void *arg) {
    DsColdPrefaultTask *t = (DsColdPrefaultTask *)arg;
    DsEngine *eng = t->eng;
    int do_prefault = (eng->cfg.max_seq >= 1024) ? 1 : 0;
    for (int local_l = t->tid; local_l < eng->active_layers; local_l += t->nthreads) {
        DsGpuLayer *gl = &eng->layers[eng->layer_start + local_l];
        uint8_t pinned[384] = {0};
        volatile uint8_t sink = 0;
        if (!gl->has_moe || !gl->host_experts_w || gl->all_experts_in_vram) continue;
        for (int s = 0; s < gl->vram_slots && s < 384; s++) {
            int pe = gl->vram_slot_eids[s];
            if (pe >= 0 && pe < 384) pinned[pe] = 1;
        }
        if (gl->pin_cold_w) {
            for (int e = 0; e < 384; e++) if (gl->pin_cold_idx[e] >= 0) pinned[e] = 1;
        }
        for (int e = 0; e < eng->cfg.n_experts && e < 384; e++) {
            const uint8_t *p = gl->host_experts_w + (size_t)e * gl->expert_stride_bytes;
            if (pinned[e]) {
                uintptr_t ps = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
                uintptr_t pe = ((uintptr_t)p + gl->expert_stride_bytes) & ~(uintptr_t)4095u;
                if (pe > ps) (void)madvise((void *)ps, (size_t)(pe - ps), MADV_DONTNEED);
            } else if (do_prefault) {
                for (size_t off = 0; off < gl->expert_stride_bytes; off += 4096u) sink ^= p[off];
            }
        }
        (void)sink;
    }
    return NULL;
}
#endif

/* Re-seeds Ch 96 hot-expert residency and uploads only changed resident slots to VRAM. */
static DsStatus ds_seed_hot_cache(DsEngine *eng) {
    const DsModelConfig *c = &eng->cfg;
    int64_t total_exp = (int64_t)eng->active_layers * c->n_experts;
    int64_t slot_stride = eng->hot_cfg.slots > 0 ? eng->hot_cfg.slots : c->vram_slots_per_layer;
    int64_t total_slots = (int64_t)eng->active_layers * slot_stride;
    coax_v_s64 v_prof = { eng->hot_init_profile, total_exp };
    coax_v_s64 v_heat = { eng->hot_heat, total_exp };
    coax_v_s64 v_slots = { eng->hot_slots, total_slots };
    coax_v_s64 v_wh = { eng->hot_work_h, total_exp };
    coax_v_s64 v_ws = { eng->hot_work_s, total_slots > 0 ? total_slots : 1 };
    coax_t_DcResult r = dc_seed(eng->hot_cfg, v_prof, v_heat, v_slots, v_wh, v_ws, 0);
    if (r.status != COAX_DsStatus_ok) {
        ds_set_err("dc_seed failed with status %u", (unsigned)r.status);
        return DS_ERR_ADMIT;
    }
    eng->hot_head = r.head;
    ds_promote_hot_slots_now(eng);
    if (c->maya_tail_miss_thresh > 0.0f) {
        eng->hot_cfg.frozen = 1;
    }
    if (c->vram_slots_per_layer > 0 && c->vram_slots_per_layer < c->n_experts) {
        int local_l, s;
        for (local_l = 0; local_l < eng->active_layers; local_l++) {
            int l = eng->layer_start + local_l;
            DsGpuLayer *gl = &eng->layers[l];
            if (!gl->has_moe || !gl->has_vram_w) continue;
            int top_eids[384];
            int use_top_hp = ((int)slot_stride != c->vram_slots_per_layer && c->n_experts <= 384) ? 1 : 0;
            if (use_top_hp) {
                uint8_t picked_e[384] = {0};
                const int64_t *hp = eng->hot_init_profile + (size_t)local_l * (size_t)c->n_experts;
                for (s = 0; s < gl->vram_slots; s++) {
                    int best_e = -1;
                    for (int e = 0; e < c->n_experts; e++) {
                        if (!picked_e[e] && (best_e < 0 || hp[e] > hp[best_e])) best_e = e;
                    }
                    top_eids[s] = best_e;
                    if (best_e >= 0) picked_e[best_e] = 1;
                }
            }
            for (s = 0; s < gl->vram_slots; s++) {
                int eid;
                if (use_top_hp) {
                    eid = top_eids[s];
                } else {
                    int64_t key = eng->hot_slots[(size_t)local_l * (size_t)slot_stride + (size_t)s];
                    if (key < 0) continue;
                    eid = (int)(key % c->n_experts);
                }
                if (eid >= 0 && eid < c->n_experts && gl->vram_slot_eids[s] != eid) {
                    DsStatus st = dsg_upload(gl->vram_experts_w, (size_t)s * gl->expert_stride_bytes,
                                             gl->host_experts_w + (size_t)eid * gl->expert_stride_bytes,
                                             gl->expert_stride_bytes, eng->stream);
                    if (st != DS_OK) return st;
                    if (gl->has_vram_sc && gl->expert_scale_stride > 0) {
                        st = dsg_upload(gl->vram_experts_sc, (size_t)s * gl->expert_scale_stride,
                                         gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                         gl->expert_scale_stride, eng->stream);
                        if (st != DS_OK) return st;
                    }
                    gl->vram_slot_eids[s] = eid;
                }
            }
        }
#if defined(__linux__)
        if (!eng->hot_seeded && c->n_experts == 384 && c->dim == 5120 && c->maya_tail_miss_thresh > 0.0f) {
            if (dsg_sync(eng->stream) != DS_OK) return DS_ERR_DEVICE;
            for (local_l = 0; local_l < eng->active_layers; local_l++) {
                DsGpuLayer *egl = &eng->layers[eng->layer_start + local_l];
                for (int e = 0; e < 384; e++) egl->pin_cold_idx[e] = -1;
            }
            if (dsg_cuda_fast_tiling() && eng->dspark.active && !eng->use_cpu_cold && !getenv("PSIONIC_NO_PIN_POOL")) {
                for (local_l = 0; local_l < eng->active_layers; local_l++) {
                    DsGpuLayer *pgl = &eng->layers[eng->layer_start + local_l];
                    const int64_t *hp = eng->hot_init_profile + (size_t)local_l * 384u;
                    uint8_t used_e[384] = {0};
                    int pick_e[144], n_p = 0;
                    size_t esz = pgl->expert_stride_bytes;
                    if (!pgl->has_moe || !pgl->host_experts_w || pgl->all_experts_in_vram || esz == 0) continue;
                    for (s = 0; s < pgl->vram_slots && s < 384; s++) {
                        int pe = pgl->vram_slot_eids[s];
                        if (pe >= 0 && pe < 384) used_e[pe] = 1;
                    }
                    while (n_p < 140) {
                        int best_e = -1;
                        for (int e = 0; e < 384; e++) if (!used_e[e] && (best_e < 0 || hp[e] > hp[best_e])) best_e = e;
                        if (best_e < 0) break;
                        used_e[best_e] = 1; pick_e[n_p++] = best_e;
                    }
                    pgl->pin_cold_w = (uint8_t *)dsg_host_alloc_pinned_only((size_t)n_p * esz);
                    if (!pgl->pin_cold_w) break;
#if defined(_OPENMP)
                    #pragma omp parallel for schedule(static) num_threads(8)
#endif
                    for (int pi = 0; pi < n_p; pi++) {
                        memcpy(pgl->pin_cold_w + (size_t)pi * esz, pgl->host_experts_w + (size_t)pick_e[pi] * esz, esz);
                    }
                    for (int pi = 0; pi < n_p; pi++) pgl->pin_cold_idx[pick_e[pi]] = (int16_t)pi;
                }
            }
            if (!getenv("PSIONIC_NO_PREFAULT")) {
                pthread_t th[8];
                DsColdPrefaultTask tasks[8];
                for (int ti = 0; ti < 8; ti++) {
                    tasks[ti].eng = eng; tasks[ti].tid = ti; tasks[ti].nthreads = 8;
                    (void)pthread_create(&th[ti], NULL, ds_prefault_cold_worker, &tasks[ti]);
                }
                for (int ti = 0; ti < 8; ti++) (void)pthread_join(th[ti], NULL);
            }
        }
#endif
    }
    return DS_OK;
}


DsStatus ds_engine_reset(DsEngine *eng) {
    const DsModelConfig *c;
    uint8_t *init_scales = NULL;
    float *zeros_f = NULL;
    size_t sc_bytes;
    int l, ow;
    DsStatus st;
    if (!eng) return DS_ERR_ARG;
    c = &eng->cfg;
    eng->seq_len = 0;
    eng->spec_pending_pos = -1;
    eng->spec_pending_ntok = 0;
    eng->last_tok[0] = -1;
    eng->last_tok[1] = -1;
    eng->last_tok[2] = -1;
    {
        uint64_t prev_hits = eng->stats.hot_cache_hits;
        uint64_t prev_misses = eng->stats.hot_cache_misses;
        memset(&eng->stats, 0, sizeof(eng->stats));
        eng->stats.hot_cache_hits = prev_hits;
        eng->stats.hot_cache_misses = prev_misses;
    }
    eng->stats.gpu_weight_bytes = eng->gpu_weight_bytes;
    eng->stats.gpu_total_alloc_bytes = eng->gpu_total_alloc_bytes;

    /* Initialize circular window_scales to valid UE8M0 = 127 (1.0f) and window_data to 0
       so straddling prompt-skip positions never encounter scale=255 NaN bytes. */
    sc_bytes = (size_t)c->win_cap * (size_t)(c->head_dim / 32);
    init_scales = (uint8_t *)malloc((size_t)c->win_cap * (size_t)c->head_dim);
    zeros_f = (float *)calloc((size_t)c->head_dim, sizeof(float));
    if (!init_scales || !zeros_f) {
        free(init_scales);
        free(zeros_f);
        return DS_ERR_MEMORY;
    }
    memset(init_scales, 0, (size_t)c->win_cap * (size_t)c->head_dim);
    for (l = eng->layer_start; l < eng->layer_end; l++) {
        st = dsg_upload(eng->layers[l].win_data, 0, init_scales, (size_t)c->win_cap * (size_t)c->head_dim, eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    memset(init_scales, 127, sc_bytes);
    for (l = eng->layer_start; l < eng->layer_end; l++) {
        st = dsg_upload(eng->layers[l].win_scales, 0, init_scales, sc_bytes, eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        st = dsg_upload(eng->kv_owners[ow].old_kv, 0, zeros_f, (size_t)c->head_dim * sizeof(float), eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
        st = dsg_upload(eng->kv_owners[ow].old_gate, 0, zeros_f, (size_t)c->head_dim * sizeof(float), eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    if (eng->dspark.active) {
        size_t mtp_kv_b = (size_t)DS_DSPARK_LAYERS * (size_t)c->win_cap * (size_t)c->head_dim * sizeof(uint16_t);
        st = dsg_zero_buf(eng->dspark.mtp_win_kv, mtp_kv_b, eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
        st = dsg_zero_buf(eng->dspark.last_taps_bf16, 3u * (size_t)c->dim * sizeof(uint16_t), eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    free(init_scales);
    free(zeros_f);

    eng->hot_head.busy = 0;
    eng->shared_deferred = 0;
    if (!eng->hot_seeded || !eng->dspark.active) {
        if (!eng->hot_seeded) {
            st = ds_seed_hot_cache(eng);
            if (st != DS_OK) return st;
            eng->hot_seeded = 1;
        }
        for (l = eng->layer_start; l < eng->layer_end; l++) {
            for (int r = 0; r < DS_COLD_RING_SLOTS; r++) {
                eng->layers[l].cold_ring_eids[r] = -1;
                eng->layers[l].cold_ring_tick[r] = 0;
            }
            eng->layers[l].ring_step_clock = 0;
            eng->layers[l].cold_ring_cursor = 0;
        }
    }
    return dsg_sync(eng->stream);
}

DsStatus ds_engine_zero_zdr(DsEngine *eng) {
    const DsModelConfig *c;
    size_t mc, dim, max_disp, max_attend, blocks_per_tok;
    int ow, io;
    DsStatus st;
    if (!eng) return DS_ERR_ARG;
    c = &eng->cfg;
    mc = (size_t)c->max_chunk;
    dim = (size_t)c->dim;
    max_disp = mc * (size_t)c->top_k;
    size_t max_cand = mc * (size_t)(c->top_k > 16 ? c->top_k : 16);
    max_attend = (size_t)c->win_cap + (size_t)c->topk;
    blocks_per_tok = (eng->max_comp_cap + (size_t)c->block_size - 1u) / (size_t)c->block_size;
    if (blocks_per_tok < 1u) blocks_per_tok = 1u;

    /* 1. Zero compressed MLA KV & Indexer key rings up to max_seq_touched (+ margin). */
    {
        int touched = eng->max_seq_touched > eng->seq_len ? eng->max_seq_touched : eng->seq_len;
        int margin = touched + DS_MAX_SPEC_TOK + 64;
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            int r = eng->kv_owners[ow].ratio > 0 ? eng->kv_owners[ow].ratio : 1;
            int rows = (margin + r - 1) / r;
            if (rows > eng->kv_owners[ow].comp_cap || touched == 0) rows = eng->kv_owners[ow].comp_cap;
            if (rows < 1) rows = 1;
            if (dsg_zero_buf(eng->kv_owners[ow].comp_data, (size_t)rows * (size_t)(c->head_dim / 2), eng->stream) != DS_OK ||
                dsg_zero_buf(eng->kv_owners[ow].comp_scales, (size_t)rows * (size_t)(c->head_dim / 16), eng->stream) != DS_OK ||
                dsg_zero_buf(eng->kv_owners[ow].key_data, (size_t)rows * (size_t)(c->idx_dim / 2), eng->stream) != DS_OK ||
                dsg_zero_buf(eng->kv_owners[ow].key_scales, (size_t)rows * (size_t)(c->idx_dim / 32), eng->stream) != DS_OK) {
                return DS_ERR_DEVICE;
            }
        }
    }

    /* 2. Zero all chunk activation, attention, router, Engram & readout device buffers. */
    if (dsg_zero_buf(eng->tok_ids_buf, mc * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->x_hc_a, mc * 4u * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->x_hc_b, mc * 4u * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->carry_a, mc * 4u * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->carry_b, mc * 4u * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->sub_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->mix_buf, mc * 24u * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->norm_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->norm_q_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->act_q_buf, eng->act_q_bytes, eng->stream) != DS_OK ||
        (c->q_lora_rank > 0 &&
         (dsg_zero_buf(eng->q_lora_buf, mc * (size_t)c->q_lora_rank * sizeof(float), eng->stream) != DS_OK ||
          dsg_zero_buf(eng->q_lora_norm_buf, mc * (size_t)c->q_lora_rank * sizeof(float), eng->stream) != DS_OK)) ||
        (c->o_groups > 0 &&
         dsg_zero_buf(eng->wo_mid_buf, mc * (size_t)(c->o_groups * c->o_lora_rank) * sizeof(float), eng->stream) != DS_OK) ||
        dsg_zero_buf(eng->q_in_buf, mc * (size_t)c->q_heads * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->kv_in_buf, mc * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->q_rot_buf, mc * (size_t)c->q_heads * (size_t)c->head_dim * sizeof(uint16_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->stage_data_buf, mc * (size_t)c->head_dim, eng->stream) != DS_OK ||
        dsg_zero_buf(eng->stage_scales_buf, mc * (size_t)(c->head_dim / 32), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->ckv_in_buf, mc * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->cgate_in_buf, mc * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->iq_buf, mc * (size_t)c->idx_heads * (size_t)c->idx_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->iw_buf, mc * (size_t)c->idx_heads * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->scores_buf, mc * eng->max_comp_cap * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->cand_mask_buf, mc * eng->max_comp_cap, eng->stream) != DS_OK ||
        dsg_zero_buf(eng->block_work_buf, mc * blocks_per_tok * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->heap_work_buf, mc * 2048u * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->picks_buf, mc * (size_t)c->topk * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->counts_buf, mc * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->attn_scores_work_buf, mc * (size_t)c->q_heads * max_attend * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->attn_out_buf, mc * (size_t)c->q_heads * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->branch_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->engram_pkt_buf, 4u * mc * 24u * 264u, eng->stream) != DS_OK ||
        dsg_zero_buf(eng->engram_rows_f32_buf, mc * 6144u * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->engram_kv_buf, mc * 5u * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->shared_g_buf, mc * (size_t)c->shared_inter * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->shared_u_buf, mc * (size_t)c->shared_inter * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->shared_act_buf, mc * (size_t)c->shared_inter * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->shared_out_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->rlogits_buf, mc * (size_t)c->n_experts * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->rused_buf, mc * (size_t)c->n_experts, eng->stream) != DS_OK ||
        dsg_zero_buf(eng->rids_buf, 2u * max_cand * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->rwts_buf, max_cand * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->disp_tok_buf, 4u * max_disp * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->disp_wt_buf, max_disp * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->disp_slot_buf, max_disp * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->tok_map_buf, max_disp * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->moe_act_buf, max_disp * (size_t)c->inter * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->moe_part_buf, (max_disp + 1u) * dim * sizeof(float), eng->stream) != DS_OK) {
        return DS_ERR_DEVICE;
    }
    if (eng->has_readout) {
        if (dsg_zero_buf(eng->readout_buf, dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->logits_buf, (size_t)c->vocab * sizeof(float), eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
    }
    if (c->use_shared_idx_owners) {
        for (io = 0; io < DS_INDEX_OWNERS; io++) {
            if (dsg_zero_buf(eng->idx_owners[io].picks_buf, mc * (size_t)c->topk * sizeof(int32_t), eng->stream) != DS_OK ||
                dsg_zero_buf(eng->idx_owners[io].counts_buf, mc * sizeof(int32_t), eng->stream) != DS_OK) {
                return DS_ERR_DEVICE;
            }
        }
    }
    if (eng->dspark.active) {
        if (dsg_zero_buf(eng->dspark.taps_bf16, mc * 3u * dim * sizeof(uint16_t), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.taps_f32, mc * 3u * dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.main_x_buf, mc * dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.q_rot_f32_buf, 5u * (size_t)c->q_heads * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.dkv_rot_bf16_buf, 5u * (size_t)c->head_dim * sizeof(uint16_t), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.base_logits_buf, (size_t)DS_MAX_SPEC_TOK * (size_t)c->vocab * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.mbias_buf, (size_t)c->vocab * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.memb_buf, 256u * sizeof(float), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.greedy_ids_buf, mc * sizeof(int32_t), eng->stream) != DS_OK ||
            dsg_zero_buf(eng->dspark.conf_out_buf, 5u * sizeof(float), eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
    }

    /* 3. Volatile-wipe all host staging & speculative backup buffers. */
    ds_host_secure_zero(eng->h_rids, 2u * max_cand * sizeof(int32_t));
    ds_host_secure_zero(eng->h_rwts, max_cand * sizeof(float));
    if (eng->req_heat) ds_host_secure_zero(eng->req_heat, (size_t)eng->active_layers * 384u * sizeof(int32_t));
    if (eng->h_rlogits) ds_host_secure_zero(eng->h_rlogits, mc * (size_t)c->n_experts * sizeof(float));
    ds_host_secure_zero(eng->h_disp_tok, 4u * max_disp * sizeof(int32_t));
    ds_host_secure_zero(eng->h_disp_wt, max_disp * sizeof(float));
    ds_host_secure_zero(eng->h_disp_slot, max_disp * sizeof(int32_t));
    ds_host_secure_zero(eng->h_tok_map, max_disp * sizeof(int32_t));
    ds_host_secure_zero(eng->h_engram_pkt, 4u * mc * 24u * 264u);
    ds_host_secure_zero(eng->h_pp_engram_rows, mc * 24u * sizeof(int32_t));
    if (eng->h_cpu_norm) ds_host_secure_zero(eng->h_cpu_norm, mc * dim * sizeof(float));
    if (eng->h_cpu_part) ds_host_secure_zero(eng->h_cpu_part, max_disp * dim * sizeof(float));
    if (eng->h_cpu_act) ds_host_secure_zero(eng->h_cpu_act, max_disp * (size_t)c->inter * sizeof(float));
    if (eng->h_pp_scratch && eng->h_pp_scratch_cap > 0) {
        ds_host_secure_zero(eng->h_pp_scratch, eng->h_pp_scratch_cap);
    }
    if (eng->pp_io_buf && eng->pp_io_cap > 0) {
        if (dsg_zero_buf(eng->pp_io_buf, eng->pp_io_cap, eng->stream) != DS_OK) return DS_ERR_DEVICE;
    }
    if (dsg_zero_buf(eng->spec_win_data_buf, (size_t)DS_MAX_LAYERS * DS_MAX_SPEC_TOK * (size_t)c->head_dim, eng->stream) != DS_OK ||
        dsg_zero_buf(eng->spec_win_scales_buf, (size_t)DS_MAX_LAYERS * DS_MAX_SPEC_TOK * (size_t)(c->head_dim / 32), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->spec_ckv_buf, (size_t)DS_KV_OWNERS * DS_MAX_SPEC_TOK * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->spec_cgate_buf, (size_t)DS_KV_OWNERS * DS_MAX_SPEC_TOK * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->spec_prev_old_kv_buf, (size_t)DS_KV_OWNERS * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
        dsg_zero_buf(eng->spec_prev_old_gate_buf, (size_t)DS_KV_OWNERS * (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK) {
        return DS_ERR_DEVICE;
    }

    eng->max_seq_touched = 0;
    st = ds_engine_reset(eng);
    return st;
}

DsStatus ds_engine_verify_zdr_clean(DsEngine *eng) {
    const DsModelConfig *c;
    size_t wd_b, ws_b, x_b, cd_b;
    uint8_t *buf = NULL;
    size_t max_b, i;
    int l, ow;
    if (!eng) return DS_ERR_ARG;
    c = &eng->cfg;
    wd_b = (size_t)c->win_cap * (size_t)c->head_dim;
    ws_b = (size_t)c->win_cap * (size_t)(c->head_dim / 32);
    x_b  = 4u * (size_t)c->dim * sizeof(float);
    cd_b = 16u * (size_t)(c->head_dim / 2);
    max_b = wd_b > x_b ? wd_b : x_b;
    if (cd_b > max_b) max_b = cd_b;
    buf = (uint8_t *)malloc(max_b);
    if (!buf) return DS_ERR_MEMORY;

    for (l = eng->layer_start; l < eng->layer_end; l++) {
        if (dsg_download(buf, eng->layers[l].win_data, 0, wd_b, eng->stream) != DS_OK ||
            dsg_sync(eng->stream) != DS_OK) { free(buf); return DS_ERR_DEVICE; }
        for (i = 0; i < wd_b; i++) {
            if (buf[i] != 0u) { free(buf); ds_set_err("ZDR audit: win_data nonzero on layer %d", l); return DS_ERR_ADMIT; }
        }
        if (dsg_download(buf, eng->layers[l].win_scales, 0, ws_b, eng->stream) != DS_OK ||
            dsg_sync(eng->stream) != DS_OK) { free(buf); return DS_ERR_DEVICE; }
        for (i = 0; i < ws_b; i++) {
            if (buf[i] != 127u) { free(buf); ds_set_err("ZDR audit: win_scales != 127 on layer %d", l); return DS_ERR_ADMIT; }
        }
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        size_t chk = (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->head_dim / 2);
        if (chk > cd_b) chk = cd_b;
        if (dsg_download(buf, eng->kv_owners[ow].comp_data, 0, chk, eng->stream) != DS_OK ||
            dsg_sync(eng->stream) != DS_OK) { free(buf); return DS_ERR_DEVICE; }
        for (i = 0; i < chk; i++) {
            if (buf[i] != 0u) { free(buf); ds_set_err("ZDR audit: comp_data nonzero on owner %d", ow); return DS_ERR_ADMIT; }
        }
    }
    if (dsg_download(buf, eng->x_hc_a, 0, x_b, eng->stream) != DS_OK ||
        dsg_sync(eng->stream) != DS_OK) { free(buf); return DS_ERR_DEVICE; }
    for (i = 0; i < x_b; i++) {
        if (buf[i] != 0u) { free(buf); ds_set_err("ZDR audit: x_hc_a activation nonzero"); return DS_ERR_ADMIT; }
    }
    free(buf);
    return (eng->seq_len == 0 && eng->last_tok[0] == -1) ? DS_OK : DS_ERR_ADMIT;
}


static void ds_free_layer_gpu(DsGpuLayer *gl) {
    if (!gl) return;
    dsg_free(gl->hc_attn_fn); dsg_free(gl->hc_attn_scale); dsg_free(gl->hc_attn_base);
    dsg_free(gl->hc_ffn_fn);  dsg_free(gl->hc_ffn_scale);  dsg_free(gl->hc_ffn_base);
    if (gl->has_engram) {
        dsg_free(gl->engram_q); dsg_free(gl->engram_k); ds_free_mat(&gl->engram_wkv);
    }
    dsg_free(gl->attn_norm);
    ds_free_mat(&gl->wq); ds_free_mat(&gl->wkv); ds_free_mat(&gl->wo);
    ds_free_mat(&gl->wq_a); ds_free_mat(&gl->wq_b);
    dsg_free(gl->q_norm); dsg_free(gl->kv_norm);
    ds_free_mat(&gl->wo_a); ds_free_mat(&gl->wo_b);
    dsg_free(gl->attn_sink);
    if (gl->is_kv_owner) {
        ds_free_mat(&gl->comp_wkv); ds_free_mat(&gl->comp_wgate);
        dsg_free(gl->comp_norm); dsg_free(gl->idx_wk); dsg_free(gl->idx_knorm);
    }
    if (gl->has_indexer) {
        ds_free_mat(&gl->idx_wq); ds_free_mat(&gl->idx_ww);
    }
    dsg_free(gl->ffn_norm);
    ds_free_mat(&gl->shared_w1); ds_free_mat(&gl->shared_w3); ds_free_mat(&gl->shared_w2);
    if (gl->has_moe) {
        ds_free_mat(&gl->router_gate); dsg_free(gl->router_bias);
        if (gl->has_vram_w) dsg_free(gl->vram_experts_w);
        if (gl->has_vram_sc) dsg_free(gl->vram_experts_sc);
        dsg_free(gl->tp_vram_w); dsg_free(gl->tp_vram_sc);
        dsg_free(gl->ep_vram_w); dsg_free(gl->ep_vram_sc);
        if (gl->pin_cold_w) { dsg_host_free(gl->pin_cold_w, 1); gl->pin_cold_w = NULL; }
#if !defined(_WIN32)
        if (gl->cold_experts_w && gl->cold_mmap_bytes > 0) {
            (void)munmap((void *)((uintptr_t)gl->cold_experts_w & ~(uintptr_t)4095u), gl->cold_mmap_bytes);
        }
#endif
    }
    dsg_free(gl->win_data); dsg_free(gl->win_scales);
    {
        int gi;
        for (gi = 0; gi <= DS_MAX_SPEC_TOK; gi++) {
            dsg_graph_free(gl->pre_moe_graphs[gi]);
            dsg_graph_free(gl->shared_ffn_graphs[gi]);
            dsg_graph_free(gl->post_moe_hit_graphs[gi]);
            gl->pre_moe_graphs[gi] = NULL;
            gl->shared_ffn_graphs[gi] = NULL;
            gl->post_moe_hit_graphs[gi] = NULL;
        }
    }
}

static DsStatus ds_upload_layer_common(
    DsEngine *eng, const DsModelConfig *cfg, const DsLayerWeights *lw,
    int l_idx, int is_mtp, int n_exp_layer, int top_k_layer, int vram_slots, DsGpuLayer *gl
) {
    size_t hc_fn_bytes = 24u * 4u * (size_t)cfg->dim * sizeof(float);
    int ow, s;

    for (s = 0; s < 384; s++) gl->vram_slot_eids[s] = -1;

    if (ds_upload_vec(eng, lw->hc_attn_fn, hc_fn_bytes, "hc_attn_fn", &gl->hc_attn_fn) != DS_OK ||
        ds_upload_vec(eng, lw->hc_attn_scale, 3u * sizeof(float), "hc_attn_scale", &gl->hc_attn_scale) != DS_OK ||
        ds_upload_vec(eng, lw->hc_attn_base, 24u * sizeof(float), "hc_attn_base", &gl->hc_attn_base) != DS_OK ||
        ds_upload_vec(eng, lw->hc_ffn_fn, hc_fn_bytes, "hc_ffn_fn", &gl->hc_ffn_fn) != DS_OK ||
        ds_upload_vec(eng, lw->hc_ffn_scale, 3u * sizeof(float), "hc_ffn_scale", &gl->hc_ffn_scale) != DS_OK ||
        ds_upload_vec(eng, lw->hc_ffn_base, 24u * sizeof(float), "hc_ffn_base", &gl->hc_ffn_base) != DS_OK) {
        return DS_ERR_ARG;
    }

    gl->has_engram = (!is_mtp) ? lw->has_engram : 0;
    if (gl->has_engram) {
        int sp = (cfg->engram_layers[2] < 0)
            ? ((l_idx == cfg->engram_layers[1]) ? 1 : 0)
            : ((l_idx >= 20) ? 1 : 0);
        int erows = (cfg->engram_rows_per_slot[sp] > 0) ? cfg->engram_rows_per_slot[sp] : cfg->engram_rows_total;
        size_t need_tbl = (cfg->engram_qtype == DS_QT_Q6_K)
            ? ((size_t)erows * 210u)
            : (lw->host_engram_scales ? ((size_t)erows * 256u) : ((size_t)erows * 264u));
        if (!lw->host_engram_table || erows < 24 || lw->host_engram_bytes < need_tbl) {
            ds_set_err("invalid host_engram_table on layer %d", l_idx);
            return DS_ERR_ARG;
        }
        if (lw->host_engram_scales && lw->host_engram_scales_bytes < (size_t)erows * 8u) {
            ds_set_err("invalid host_engram_scales on layer %d", l_idx);
            return DS_ERR_ARG;
        }
        gl->engram_slot_pair = sp;
        gl->engram_rows = erows;
        gl->host_engram_table = lw->host_engram_table;
        gl->host_engram_bytes = lw->host_engram_bytes;
        gl->host_engram_scales = lw->host_engram_scales;
        gl->host_engram_scales_bytes = lw->host_engram_scales_bytes;
        if (ds_upload_vec(eng, lw->engram_q_bf16, 4u * (size_t)cfg->dim * 2u, "engram_q", &gl->engram_q) != DS_OK ||
            ds_upload_vec(eng, lw->engram_k_bf16, 4u * (size_t)cfg->dim * 2u, "engram_k", &gl->engram_k) != DS_OK ||
            ds_upload_mat(eng, &lw->engram_wkv, 5 * cfg->dim, 6144, 1, "engram.wkv", &gl->engram_wkv) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    }

    if (ds_upload_vec(eng, lw->attn_norm_bf16, (size_t)cfg->dim * 2u, "attn_norm", &gl->attn_norm) != DS_OK ||
        ds_upload_mat(eng, &lw->wkv, cfg->head_dim, cfg->dim, 1, "attn.wkv", &gl->wkv) != DS_OK ||
        ds_upload_vec(eng, lw->attn_sink_f32, (size_t)cfg->q_heads * sizeof(float), "attn_sink", &gl->attn_sink) != DS_OK) {
        return DS_ERR_ADMIT;
    }
    if (cfg->q_lora_rank > 0) {
        if (ds_upload_mat(eng, &lw->wq_a, cfg->q_lora_rank, cfg->dim, 1, "attn.wq_a", &gl->wq_a) != DS_OK ||
            ds_upload_vec(eng, lw->q_norm_bf16, (size_t)cfg->q_lora_rank * 2u, "attn.q_norm", &gl->q_norm) != DS_OK ||
            ds_upload_mat(eng, &lw->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, 1, "attn.wq_b", &gl->wq_b) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    } else {
        if (ds_upload_mat(eng, &lw->wq, cfg->q_heads * cfg->head_dim, cfg->dim, 1, "attn.wq", &gl->wq) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    }
    if (cfg->has_kv_norm) {
        if (ds_upload_vec(eng, lw->kv_norm_bf16, (size_t)cfg->head_dim * 2u, "attn.kv_norm", &gl->kv_norm) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    }
    if (cfg->o_groups > 0) {
        int g_dim = (cfg->q_heads * cfg->head_dim) / cfg->o_groups;
        int o_mid = cfg->o_groups * cfg->o_lora_rank;
        if (ds_upload_mat(eng, &lw->wo_a, o_mid, g_dim, 1, "attn.wo_a", &gl->wo_a) != DS_OK ||
            ds_upload_mat(eng, &lw->wo_b, cfg->dim, o_mid, 1, "attn.wo_b", &gl->wo_b) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    } else {
        if (ds_upload_mat(eng, &lw->wo, cfg->dim, cfg->q_heads * cfg->head_dim, 1, "attn.wo", &gl->wo) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    }

    gl->is_kv_owner = (!is_mtp) ? lw->is_kv_owner : 0;
    gl->kv_owner_slot = -1;
    if (gl->is_kv_owner) {
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            if (cfg->kv_sources[ow] == l_idx) { gl->kv_owner_slot = ow; break; }
        }
        if (gl->kv_owner_slot < 0) {
            ds_set_err("layer %d marked is_kv_owner but not in kv_sources", l_idx);
            return DS_ERR_ARG;
        }
        if (ds_upload_mat(eng, &lw->comp_wkv, cfg->head_dim, cfg->dim, 1, "compressor.wkv", &gl->comp_wkv) != DS_OK ||
            ds_upload_vec(eng, lw->comp_norm_bf16, (size_t)cfg->head_dim * 2u, "compressor.norm", &gl->comp_norm) != DS_OK ||
            ds_upload_vec(eng, lw->idx_wk_bf16, (size_t)cfg->idx_dim * (size_t)cfg->head_dim * 2u, "indexer.wk", &gl->idx_wk) != DS_OK ||
            ds_upload_vec(eng, lw->idx_knorm_bf16, (size_t)cfg->idx_dim * 2u, "indexer.k_norm", &gl->idx_knorm) != DS_OK) {
            return DS_ERR_ADMIT;
        }
        if (cfg->ratios[l_idx] == 2) {
            if (ds_upload_mat(eng, &lw->comp_wgate, cfg->head_dim, cfg->dim, 1, "compressor.wgate", &gl->comp_wgate) != DS_OK) {
                return DS_ERR_ADMIT;
            }
        }
    }

    gl->has_indexer = (!is_mtp) ? lw->has_indexer : 0;
    if (gl->has_indexer) {
        int iwq_cols = cfg->idx_uses_qrn ? cfg->q_lora_rank : cfg->dim;
        if (ds_upload_mat(eng, &lw->idx_wq, cfg->idx_heads * cfg->idx_dim, iwq_cols, 1, "indexer.wq", &gl->idx_wq) != DS_OK ||
            ds_upload_mat(eng, &lw->idx_ww, cfg->idx_heads, cfg->dim, 1, "indexer.weights_proj", &gl->idx_ww) != DS_OK) {
            return DS_ERR_ADMIT;
        }
    }

    if (ds_upload_vec(eng, lw->ffn_norm_bf16, (size_t)cfg->dim * 2u, "ffn_norm", &gl->ffn_norm) != DS_OK ||
        ds_upload_mat(eng, &lw->shared_w1, cfg->shared_inter, cfg->dim, 1, "shared.w1", &gl->shared_w1) != DS_OK ||
        ds_upload_mat(eng, &lw->shared_w3, cfg->shared_inter, cfg->dim, 1, "shared.w3", &gl->shared_w3) != DS_OK ||
        ds_upload_mat(eng, &lw->shared_w2, cfg->dim, cfg->shared_inter, 1, "shared.w2", &gl->shared_w2) != DS_OK) {
        return DS_ERR_ADMIT;
    }

    gl->has_moe = lw->has_moe;
    gl->moe_n_experts = n_exp_layer;
    gl->moe_top_k = top_k_layer;
    gl->all_experts_in_vram = (vram_slots >= n_exp_layer) ? 1 : 0;
    if (lw->has_moe) {
        if (lw->router_gate.qtype != DS_QT_BF16 && lw->router_gate.qtype != DS_QT_F32) {
            ds_set_err("layer %d router_gate qtype=%d must stay >= BF16", l_idx, lw->router_gate.qtype);
            return DS_ERR_ADMIT;
        }
        if (!lw->host_experts_w || lw->expert_stride_bytes == 0 || (lw->expert_stride_bytes & 1u) != 0u) {
            ds_set_err("layer %d missing host_experts_w", l_idx);
            return DS_ERR_ARG;
        }
        if (ds_upload_mat(eng, &lw->router_gate, n_exp_layer, cfg->dim, 1, "ffn.gate.weight", &gl->router_gate) != DS_OK ||
            ds_upload_vec(eng, lw->router_bias_f32, (size_t)n_exp_layer * sizeof(float), "ffn.gate.bias", &gl->router_bias) != DS_OK) {
            return DS_ERR_ADMIT;
        }
        gl->qtype_routed_gu = lw->qtype_routed_gu;
        gl->qtype_routed_dn = lw->qtype_routed_dn;
        gl->expert_stride_bytes = lw->expert_stride_bytes;
        gl->expert_scale_stride = lw->expert_scale_stride;
        gl->w3_byte_off = lw->w3_byte_off;
        gl->w3_scale_off = lw->w3_scale_off;
        gl->w2_byte_off = lw->w2_byte_off;
        gl->w2_scale_off = lw->w2_scale_off;
        gl->host_experts_w = lw->host_experts_w;
        gl->host_experts_sc = lw->host_experts_sc;
        gl->host_router_bias = lw->router_bias_f32;
        if (vram_slots > 0) {
            int eff_slots = vram_slots > n_exp_layer ? n_exp_layer : vram_slots;
            gl->vram_slots = eff_slots;
            if (ds_alloc_tracked(eng, (size_t)eff_slots * lw->expert_stride_bytes, 1, &gl->vram_experts_w) != DS_OK) {
                return DS_ERR_MEMORY;
            }
            gl->has_vram_w = 1;
            if (lw->expert_scale_stride > 0) {
                if (ds_alloc_tracked(eng, (size_t)eff_slots * lw->expert_scale_stride, 1, &gl->vram_experts_sc) != DS_OK) {
                    return DS_ERR_MEMORY;
                }
                gl->has_vram_sc = 1;
            } else {
                gl->vram_experts_sc = eng->zero_buf;
            }
            if (gl->all_experts_in_vram) {
                if (dsg_upload(gl->vram_experts_w, 0, lw->host_experts_w,
                               (size_t)n_exp_layer * lw->expert_stride_bytes, eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
                if (gl->has_vram_sc && lw->expert_scale_stride > 0) {
                    if (dsg_upload(gl->vram_experts_sc, 0, lw->host_experts_sc,
                                   (size_t)n_exp_layer * lw->expert_scale_stride, eng->stream) != DS_OK) {
                        return DS_ERR_DEVICE;
                    }
                }
                for (s = 0; s < n_exp_layer; s++) gl->vram_slot_eids[s] = s;
            } else {
                for (s = 0; s < 384; s++) gl->vram_slot_eids[s] = -1;
            }
        } else {
            gl->vram_experts_w = eng->zero_buf;
            gl->vram_experts_sc = eng->zero_buf;
        }
    }

    if (!is_mtp) {
        if (ds_alloc_tracked(eng, (size_t)cfg->win_cap * (size_t)cfg->head_dim, 0, &gl->win_data) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)cfg->win_cap * (size_t)(cfg->head_dim / 32), 0, &gl->win_scales) != DS_OK) {
            return DS_ERR_MEMORY;
        }
    }
    return DS_OK;
}


DsStatus ds_engine_open(
    const DsModelConfig *cfg,
    const DsModelWeights *weights,
    const void *kernel_image,
    size_t kernel_image_bytes,
    DsEngine **out_engine
) {
    DsEngine *eng = NULL;
    size_t gpu_total = 0;
    int gpu_unified = 0;
    uint32_t grids[4384];
    int l_start, l_end, need_embed, need_readout;
    DsStatus st;
    int l, ow, io;

    if (!cfg || !weights || !kernel_image || kernel_image_bytes == 0 || !out_engine) {
        ds_set_err("null argument to ds_engine_open");
        return DS_ERR_ARG;
    }
    *out_engine = NULL;

    if (cfg->layers < 2 || cfg->layers > DS_MAX_LAYERS ||
        cfg->dim < 256 || (cfg->dim % 256) != 0 ||
        cfg->q_heads < 1 || cfg->q_heads > 128 ||
        cfg->head_dim < 64 || cfg->head_dim > 512 || (cfg->head_dim % 32) != 0 ||
        cfg->rope_dim < 2 || cfg->rope_dim > 64 || (cfg->rope_dim % 2) != 0 || cfg->rope_dim > cfg->idx_dim ||
        cfg->idx_heads < 1 || cfg->idx_heads > 32 ||
        cfg->idx_dim < 32 || cfg->idx_dim > 256 || (cfg->idx_dim % 32) != 0 || cfg->idx_heads * cfg->idx_dim > 4096 ||
        cfg->win_cap < 2 || cfg->win_cap > 1024 ||
        cfg->n_experts < 1 || cfg->n_experts > 384 ||
        cfg->top_k < 1 || cfg->top_k > cfg->n_experts || cfg->top_k > 8 ||
        cfg->inter < 32 || (cfg->inter % 32) != 0 ||
        cfg->shared_inter < 32 || (cfg->shared_inter % 32) != 0 ||
        cfg->vocab < 2 || cfg->max_seq < 4 || cfg->max_chunk < 1 ||
        cfg->vram_slots_per_layer < 0 || cfg->vram_slots_per_layer > cfg->n_experts ||
        (cfg->q_lora_rank != 0 && (cfg->q_lora_rank < 64 || (cfg->q_lora_rank % 64) != 0)) ||
        (cfg->o_groups != 0 && (cfg->o_groups < 1 || cfg->o_lora_rank < 64 || (cfg->o_lora_rank % 32) != 0 ||
                                ((cfg->q_heads * cfg->head_dim) % cfg->o_groups) != 0)) ||
        (cfg->role != DS_ROLE_COLOCATED && cfg->role != DS_ROLE_PREFILL_L20 &&
         cfg->role != DS_ROLE_DECODE && cfg->role != DS_ROLE_PP_STAGE)) {
        ds_set_err("invalid DsModelConfig dimensions or role");
        return DS_ERR_ARG;
    }
    if (cfg->role == DS_ROLE_PREFILL_L20 &&
        (cfg->candidate_source < 20 || cfg->candidate_source + 1 >= cfg->layers)) {
        ds_set_err("DS_ROLE_PREFILL_L20 requires candidate_source >= 20 and < layers - 1");
        return DS_ERR_ARG;
    }

    if (cfg->role == DS_ROLE_PP_STAGE) {
        l_start = cfg->layer_start;
        l_end = cfg->layer_end > 0 ? cfg->layer_end : cfg->layers;
        if (l_start < 0 || l_end <= l_start || l_end > cfg->layers) {
            ds_set_err("invalid PP stage layer_start=%d layer_end=%d", l_start, l_end);
            return DS_ERR_ARG;
        }
        need_embed = (l_start == 0 || cfg->dspark_layers > 0 || cfg->has_embed) ? 1 : 0;
        need_readout = (l_end == cfg->layers) ? 1 : 0;
    } else if (cfg->role == DS_ROLE_PREFILL_L20) {
        l_start = 0;
        l_end = cfg->candidate_source + 1;
        need_embed = 1;
        need_readout = 0;
    } else {
        l_start = 0;
        l_end = cfg->layers;
        need_embed = 1;
        need_readout = 1;
    }

    st = dsg_open_device(&gpu_total, &gpu_unified);
    if (st != DS_OK) return st;
    (void)gpu_unified;

    /* Enforce #authority < 16 GB GPU hardware floor (`DQ_MIN_GPU_BYTES = 16,000,000,000`). */
    if (gpu_total < 16000000000ULL) {
        ds_set_err("GPU memory %zu bytes < 16 GB Maya-S minimum floor", gpu_total);
        return DS_ERR_ADMIT;
    }

    eng = (DsEngine *)calloc(1, sizeof(*eng));
    if (!eng) return DS_ERR_MEMORY;
    eng->cfg = *cfg;
    eng->layer_start = l_start;
    eng->layer_end = l_end;
    eng->active_layers = l_end - l_start;
    eng->has_embed = need_embed;
    eng->has_readout = need_readout;
    eng->spec_pending_pos = -1;

    if (weights->engram_token_map) {
        eng->owned_engram_map = (uint32_t *)malloc((size_t)cfg->vocab * sizeof(uint32_t));
        if (!eng->owned_engram_map) { ds_engine_close(eng); return DS_ERR_MEMORY; }
        memcpy(eng->owned_engram_map, weights->engram_token_map, (size_t)cfg->vocab * sizeof(uint32_t));
    }

    st = dsg_stream_create(&eng->stream);
    if (st != DS_OK) { ds_engine_close(eng); return st; }
    if (dsg_cuda_fast_tiling()) {
        (void)dsg_stream_create(&eng->aux_stream);
        (void)dsg_event_create(&eng->ev_pre_moe);
        (void)dsg_event_create(&eng->ev_shared_done);
    }

    st = dsg_compile(kernel_image, kernel_image_bytes, &eng->module, eng->kernels);
    if (st != DS_OK) { ds_engine_close(eng); return st; }
    dsg_try_load_pp_sg(eng->module, &eng->pp_sg_kernel);
    dsg_try_load_ring_rs(eng->module, &eng->ring_rs_kernel);
    dsg_try_load_fused(eng->module, eng->fused_k);
    eng->ep_switch_tokens = 8;

    st = ds_alloc_tracked(eng, 64, 0, &eng->zero_buf);
    if (st != DS_OK) { ds_engine_close(eng); return st; }
    (void)dsg_zero_buf(eng->zero_buf, 64, eng->stream);

    ds_fill_iq_grids_u32(grids);
    memcpy(eng->iq3s_grid, grids + 3840, 512u * sizeof(uint32_t));
    for (int gi = 0; gi < 1024; gi++) {
        eng->iq2s_grid[gi] = ((uint64_t)grids[1536 + gi * 2]) | (((uint64_t)grids[1536 + gi * 2 + 1]) << 32);
    }
    eng->use_cpu_cold = (dsg_cuda_fast_tiling() && ds_cpu_moe_has_avx512_vnni() &&
                         cfg->n_experts == 384 && cfg->dim == 5120 && cfg->inter == 2304 &&
                         cfg->maya_tail_miss_thresh > 0.0f && !getenv("PSIONIC_NO_CPU_COLD")) ? 1 : 0;
    st = ds_upload_vec(eng, grids, sizeof(grids), "iq_grids", &eng->grids_buf);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    /* Upload or synthesize #authority sparse-rope.coax [max_seq * rope_dim] [cos, sin] tables. */
    {
        size_t rope_elems = (size_t)cfg->max_seq * (size_t)cfg->rope_dim;
        const float *rw = weights->rope_win_cs;
        const float *rc = weights->rope_comp_cs;
        if (!rw || !rc) {
            coax_v_f32 vw, vc;
            eng->owned_rope_win = (float *)malloc(rope_elems * sizeof(float));
            eng->owned_rope_comp = (float *)malloc(rope_elems * sizeof(float));
            if (!eng->owned_rope_win || !eng->owned_rope_comp) {
                ds_engine_close(eng);
                return DS_ERR_MEMORY;
            }
            vw.data = eng->owned_rope_win; vw.count = (int64_t)rope_elems;
            vc.data = eng->owned_rope_comp; vc.count = (int64_t)rope_elems;
            if (ds_coax_build_rope_tables(cfg->max_seq, cfg->rope_dim, vw, vc) != 0) {
                ds_set_err("ds_coax_build_rope_tables failed");
                ds_engine_close(eng);
                return DS_ERR_ARG;
            }
            rw = eng->owned_rope_win;
            rc = eng->owned_rope_comp;
        }
        st = ds_upload_vec(eng, rw, rope_elems * sizeof(float), "rope_win_cs", &eng->rope_win_buf);
        if (st != DS_OK) { ds_engine_close(eng); return st; }
        st = ds_upload_vec(eng, rc, rope_elems * sizeof(float), "rope_comp_cs", &eng->rope_comp_buf);
        if (st != DS_OK) { ds_engine_close(eng); return st; }
    }

    if (need_embed) {
        st = ds_upload_mat(eng, &weights->embed, cfg->vocab, cfg->dim, 1, "embed.weight", &eng->embed);
        if (st != DS_OK) { ds_engine_close(eng); return st; }
    }
    if (need_readout) {
        st = ds_upload_vec(eng, weights->final_norm_bf16, (size_t)cfg->dim * 2u, "norm.weight", &eng->final_norm);
        if (st != DS_OK) { ds_engine_close(eng); return st; }
        st = ds_upload_mat(eng, &weights->lm_head, cfg->vocab, cfg->dim, 1, "head.weight", &eng->lm_head);
        if (st != DS_OK) { ds_engine_close(eng); return st; }
    }

    /* Allocate 4 shared compressed KV owners. */
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        int owner_l = cfg->kv_sources[ow];
        int ratio = (owner_l >= 0 && owner_l < cfg->layers) ? cfg->ratios[owner_l] : 1;
        int ccap = (ratio > 0) ? ((cfg->max_seq + ratio - 1) / ratio) : 1;
        if (ccap < 1) ccap = 1;
        eng->kv_owners[ow].ratio = ratio;
        eng->kv_owners[ow].comp_cap = ccap;
        if (ds_alloc_tracked(eng, (size_t)cfg->head_dim * sizeof(float), 0, &eng->kv_owners[ow].old_kv) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)cfg->head_dim * sizeof(float), 0, &eng->kv_owners[ow].old_gate) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)ccap * (size_t)(cfg->head_dim / 2), 0, &eng->kv_owners[ow].comp_data) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)ccap * (size_t)(cfg->head_dim / 16), 0, &eng->kv_owners[ow].comp_scales) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)ccap * (size_t)(cfg->idx_dim / 2), 0, &eng->kv_owners[ow].key_data) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)ccap * (size_t)(cfg->idx_dim / 32), 0, &eng->kv_owners[ow].key_scales) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
    }

    /* Upload per-layer trunk tensors and allocate window KV + Ch 96 VRAM hot-expert buffers for [l_start ..< l_end). */
    eng->all_layers_vram = 1;
    eng->moe_layers_count = 0;
    for (l = l_start; l < l_end; l++) {
        int l_slots = cfg->vram_slots_per_layer;
        if (cfg->n_experts == 384 && cfg->dim == 5120 && cfg->maya_tail_miss_thresh > 0.0f &&
            l_start == 0 && l_end == 40 && l_slots >= 80 && l_slots <= 240 && !getenv("PSIONIC_UNIFORM_SLOTS")) {
            uint64_t sum_early = 0, sum_late = 0;
            for (int k = 0; k < 40; k++) {
                if (k >= 32) sum_late += weights->layers[k].expert_stride_bytes;
                else sum_early += weights->layers[k].expert_stride_bytes;
            }
            uint64_t tot_b = (uint64_t)l_slots * (sum_early + sum_late);
            int late_s = l_slots + 24;
            if (late_s > 384) late_s = 384;
            uint64_t late_b = (uint64_t)late_s * sum_late;
            int early_s = (sum_early > 0 && tot_b > late_b) ? (int)((tot_b - late_b) / sum_early) : l_slots;
            l_slots = (l >= 32) ? late_s : early_s;
        }
        st = ds_upload_layer_common(
            eng, cfg, &weights->layers[l], l, 0,
            cfg->n_experts, cfg->top_k, l_slots, &eng->layers[l]
        );
        if (st != DS_OK) { ds_engine_close(eng); return st; }
        if (eng->layers[l].has_moe) {
            eng->moe_layers_count++;
            if (!eng->layers[l].all_experts_in_vram) eng->all_layers_vram = 0;
        }
    }

    /* Optional 3-layer DSpark MTP (`mtp.0..2`) on colocated or PP=4 Stage 3. */
    if (cfg->dspark_layers == DS_DSPARK_LAYERS && need_readout && need_embed) {
        int dl;
        int n_dexp = cfg->dspark_n_experts > 0 ? cfg->dspark_n_experts : 128;
        int d_topk = cfg->dspark_top_k > 0 ? cfg->dspark_top_k : 3;
        int m_rank = cfg->dspark_markov_rank > 0 ? cfg->dspark_markov_rank : 256;
        size_t mc = (size_t)(cfg->max_chunk > DS_MAX_SPEC_TOK ? cfg->max_chunk : DS_MAX_SPEC_TOK);

        if (ds_upload_mat(eng, &weights->dspark_main_proj, cfg->dim, 3 * cfg->dim, 1, "mtp.0.main_proj", &eng->dspark.main_proj) != DS_OK ||
            ds_upload_vec(eng, weights->dspark_main_norm_bf16, (size_t)cfg->dim * 2u, "mtp.0.main_norm", &eng->dspark.main_norm) != DS_OK ||
            ds_upload_vec(eng, weights->dspark_final_norm_bf16, (size_t)cfg->dim * 2u, "mtp.2.norm", &eng->dspark.final_norm) != DS_OK ||
            ds_upload_vec(eng, weights->dspark_markov_embed_bf16, (size_t)cfg->vocab * (size_t)m_rank * 2u, "mtp.2.markov_head.embed", &eng->dspark.markov_embed) != DS_OK ||
            ds_upload_mat(eng, &weights->dspark_markov_head, cfg->vocab, m_rank, 1, "mtp.2.markov_head.head", &eng->dspark.markov_head) != DS_OK ||
            ds_upload_vec(eng, weights->dspark_conf_proj_bf16, (size_t)(cfg->dim + m_rank) * 2u, "mtp.2.confidence_head.proj", &eng->dspark.conf_proj) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_ADMIT;
        }
        for (dl = 0; dl < DS_DSPARK_LAYERS; dl++) {
            st = ds_upload_layer_common(
                eng, cfg, &weights->dspark_layers[dl], 40 + dl, 1,
                n_dexp, d_topk, n_dexp, &eng->dspark.layers[dl]
            );
            if (st != DS_OK) { ds_engine_close(eng); return st; }
        }
        if (ds_alloc_tracked(eng, (size_t)DS_DSPARK_LAYERS * (size_t)cfg->win_cap * (size_t)cfg->head_dim * sizeof(uint16_t), 0, &eng->dspark.mtp_win_kv) != DS_OK ||
            ds_alloc_tracked(eng, mc * 3u * (size_t)cfg->dim * sizeof(uint16_t), 0, &eng->dspark.taps_bf16) != DS_OK ||
            ds_alloc_tracked(eng, mc * 3u * (size_t)cfg->dim * sizeof(float), 0, &eng->dspark.taps_f32) != DS_OK ||
            ds_alloc_tracked(eng, 3u * (size_t)cfg->dim * sizeof(uint16_t), 0, &eng->dspark.last_taps_bf16) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->dim * sizeof(float), 0, &eng->dspark.main_x_buf) != DS_OK ||
            ds_alloc_tracked(eng, 5u * (size_t)cfg->q_heads * (size_t)cfg->head_dim * sizeof(float), 0, &eng->dspark.q_rot_f32_buf) != DS_OK ||
            ds_alloc_tracked(eng, 5u * (size_t)cfg->head_dim * sizeof(uint16_t), 0, &eng->dspark.dkv_rot_bf16_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_MAX_SPEC_TOK * (size_t)cfg->vocab * sizeof(float), 0, &eng->dspark.base_logits_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)cfg->vocab * sizeof(float), 0, &eng->dspark.mbias_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)m_rank * sizeof(float), 0, &eng->dspark.memb_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * sizeof(int32_t), 0, &eng->dspark.greedy_ids_buf) != DS_OK ||
            ds_alloc_tracked(eng, 5u * sizeof(float), 0, &eng->dspark.conf_out_buf) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
        eng->dspark.active = 1;
    }

    /* Allocate chunk-scoped GPU workspace & host Ch 96 / Engram / PP=4 / speculative staging buffers. */
    {
        size_t mc = (size_t)(cfg->max_chunk >= DS_MAX_SPEC_TOK ? cfg->max_chunk : DS_MAX_SPEC_TOK);
        size_t dim = (size_t)cfg->dim;
        size_t max_in_cols = dim;
        size_t max_comp = 1;
        size_t max_exp_stride = 2;
        size_t max_exp_sc = 1;
        size_t max_disp = mc * (size_t)cfg->top_k;
        size_t max_cand = mc * (size_t)(cfg->top_k > 16 ? cfg->top_k : 16);
        size_t max_miss = (size_t)cfg->n_experts < max_disp ? (size_t)cfg->n_experts : max_disp;
        size_t max_attend;
        size_t blocks_per_tok;

        eng->cfg.max_chunk = (int)mc;
        if ((size_t)(cfg->q_heads * cfg->head_dim) > max_in_cols) max_in_cols = (size_t)(cfg->q_heads * cfg->head_dim);
        if ((size_t)cfg->shared_inter > max_in_cols) max_in_cols = (size_t)cfg->shared_inter;
        if (cfg->o_groups > 0 && (size_t)(cfg->o_groups * cfg->o_lora_rank) > max_in_cols) {
            max_in_cols = (size_t)(cfg->o_groups * cfg->o_lora_rank);
        }
        if (3u * dim > max_in_cols) max_in_cols = 3u * dim;
        if (6144u > max_in_cols) max_in_cols = 6144u;
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            if ((size_t)eng->kv_owners[ow].comp_cap > max_comp) max_comp = (size_t)eng->kv_owners[ow].comp_cap;
        }
        for (l = l_start; l < l_end; l++) {
            if (eng->layers[l].has_moe) {
                if (eng->layers[l].expert_stride_bytes > max_exp_stride) max_exp_stride = eng->layers[l].expert_stride_bytes;
                if (eng->layers[l].expert_scale_stride > max_exp_sc) max_exp_sc = eng->layers[l].expert_scale_stride;
            }
        }
        size_t act_q_elems = mc * max_in_cols;
        if (max_disp * (size_t)cfg->inter > act_q_elems) act_q_elems = max_disp * (size_t)cfg->inter;
        if (max_disp * dim > act_q_elems) act_q_elems = max_disp * dim;
        max_attend = (size_t)cfg->win_cap + (size_t)cfg->topk;
        blocks_per_tok = (max_comp + (size_t)cfg->block_size - 1u) / (size_t)cfg->block_size;
        if (blocks_per_tok < 1u) blocks_per_tok = 1u;
        if (max_miss < 1u) max_miss = 1u;

        int all_layers_cpu_cold_ok = (eng->use_cpu_cold && mc <= 8u) ? 1 : 0;
        if (all_layers_cpu_cold_ok) {
            for (l = l_start; l < l_end; l++) {
                const DsGpuLayer *gl = &eng->layers[l];
                if (!gl->has_moe || gl->all_experts_in_vram) continue;
                int gu_ok = (gl->qtype_routed_gu == DS_QT_IQ3_S || gl->qtype_routed_gu == DS_QT_IQ2_S);
                int dn_ok = (gl->qtype_routed_dn == DS_QT_IQ3_S || gl->qtype_routed_dn == DS_QT_IQ2_S);
                if (!gl->host_experts_w || !gu_ok || !dn_ok || gl->has_cold2 || gl->expert_scale_stride != 0) {
                    all_layers_cpu_cold_ok = 0;
                    break;
                }
            }
        }
        eng->act_q_bytes = act_q_elems * sizeof(float);
        eng->max_comp_cap = max_comp;
        if (cfg->vram_slots_per_layer < cfg->n_experts && !all_layers_cpu_cold_ok) {
            if (dsg_cuda_fast_tiling() && cfg->n_experts == 384 && cfg->dim == 5120 &&
                cfg->maya_tail_miss_thresh > 0.0f && !getenv("PSIONIC_NO_COLD_RING")) {
                eng->max_miss_w_bytes = ((size_t)eng->active_layers * (size_t)DS_COLD_RING_SLOTS + (size_t)DS_MAX_TRANS_MISS) * max_exp_stride;
            } else {
                eng->max_miss_w_bytes = max_miss * max_exp_stride;
            }
            eng->max_miss_sc_bytes = max_miss * max_exp_sc;
        } else {
            eng->max_miss_w_bytes = 64u;
            eng->max_miss_sc_bytes = 64u;
        }
        if (eng->max_miss_w_bytes < 64u) eng->max_miss_w_bytes = 64u;
        if (eng->max_miss_sc_bytes < 64u) eng->max_miss_sc_bytes = 64u;

        if (ds_alloc_tracked(eng, mc * sizeof(int32_t), 0, &eng->tok_ids_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * dim * sizeof(float), 0, &eng->x_hc_a) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * dim * sizeof(float), 0, &eng->x_hc_b) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * sizeof(float), 0, &eng->carry_a) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * sizeof(float), 0, &eng->carry_b) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->sub_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 24u * sizeof(float), 0, &eng->mix_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->norm_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->norm_q_buf) != DS_OK ||
            ds_alloc_tracked(eng, eng->act_q_bytes, 0, &eng->act_q_buf) != DS_OK ||
            (cfg->q_lora_rank > 0 &&
             (ds_alloc_tracked(eng, mc * (size_t)cfg->q_lora_rank * sizeof(float), 0, &eng->q_lora_buf) != DS_OK ||
              ds_alloc_tracked(eng, mc * (size_t)cfg->q_lora_rank * sizeof(float), 0, &eng->q_lora_norm_buf) != DS_OK)) ||
            (cfg->o_groups > 0 &&
             ds_alloc_tracked(eng, mc * (size_t)(cfg->o_groups * cfg->o_lora_rank) * sizeof(float), 0, &eng->wo_mid_buf) != DS_OK) ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->q_heads * (size_t)cfg->head_dim * sizeof(float), 0, &eng->q_in_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->head_dim * sizeof(float), 0, &eng->kv_in_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->q_heads * (size_t)cfg->head_dim * sizeof(uint16_t), 0, &eng->q_rot_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->head_dim, 0, &eng->stage_data_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)(cfg->head_dim / 32), 0, &eng->stage_scales_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->head_dim * sizeof(float), 0, &eng->ckv_in_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->head_dim * sizeof(float), 0, &eng->cgate_in_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->idx_heads * (size_t)cfg->idx_dim * sizeof(float), 0, &eng->iq_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->idx_heads * sizeof(float), 0, &eng->iw_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * max_comp * sizeof(float), 0, &eng->scores_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * max_comp, 0, &eng->cand_mask_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * blocks_per_tok * sizeof(float), 0, &eng->block_work_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 2048u * sizeof(int32_t), 0, &eng->heap_work_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->topk * sizeof(int32_t), 0, &eng->picks_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * sizeof(int32_t), 0, &eng->counts_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->q_heads * max_attend * sizeof(float), 0, &eng->attn_scores_work_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->q_heads * (size_t)cfg->head_dim * sizeof(float), 0, &eng->attn_out_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->branch_buf) != DS_OK ||
            ds_alloc_tracked(eng, 16u, 0, &eng->step_pos_buf) != DS_OK ||
            ds_alloc_tracked(eng, 4u * mc * 24u * 264u, 0, &eng->engram_pkt_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 6144u * sizeof(float), 0, &eng->engram_rows_f32_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 5u * dim * sizeof(float), 0, &eng->engram_kv_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_g_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_u_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_act_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->shared_out_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->n_experts * sizeof(float), 0, &eng->rlogits_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->n_experts, 0, &eng->rused_buf) != DS_OK ||
            ds_alloc_tracked(eng, 2u * max_cand * sizeof(int32_t), 0, &eng->rids_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_cand * sizeof(float), 0, &eng->rwts_buf) != DS_OK ||
            ds_alloc_tracked(eng, 4u * max_disp * sizeof(int32_t), 0, &eng->disp_tok_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(float), 0, &eng->disp_wt_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->disp_slot_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->tok_map_buf) != DS_OK ||
            ds_alloc_tracked(eng, eng->max_miss_w_bytes, 0, &eng->miss_w_buf) != DS_OK ||
            ds_alloc_tracked(eng, eng->max_miss_sc_bytes, 0, &eng->miss_sc_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * (size_t)cfg->inter * sizeof(float), 0, &eng->moe_act_buf) != DS_OK ||
            ds_alloc_tracked(eng, (max_disp + 1u) * dim * sizeof(float), 0, &eng->moe_part_buf) != DS_OK ||
            dsg_zero_buf(eng->moe_part_buf, (max_disp + 1u) * dim * sizeof(float), eng->stream) != DS_OK ||
            (need_readout &&
             (ds_alloc_tracked(eng, (size_t)DS_MAX_SPEC_TOK * dim * sizeof(float), 0, &eng->readout_buf) != DS_OK ||
              ds_alloc_tracked(eng, (size_t)DS_MAX_SPEC_TOK * (size_t)cfg->vocab * sizeof(float), 0, &eng->logits_buf) != DS_OK))) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
        if (cfg->use_shared_idx_owners) {
            for (io = 0; io < DS_INDEX_OWNERS; io++) {
                if (ds_alloc_tracked(eng, mc * (size_t)cfg->topk * sizeof(int32_t), 0, &eng->idx_owners[io].picks_buf) != DS_OK ||
                    ds_alloc_tracked(eng, mc * sizeof(int32_t), 0, &eng->idx_owners[io].counts_buf) != DS_OK) {
                    ds_engine_close(eng);
                    return DS_ERR_MEMORY;
                }
            }
        }

        eng->h_rids      = (int32_t *)dsg_host_alloc(2u * max_cand * sizeof(int32_t), &eng->pin_rids);
        eng->h_rwts      = (float *)dsg_host_alloc(max_cand * sizeof(float), &eng->pin_rwts);
        eng->h_rlogits   = (float *)dsg_host_alloc(mc * (size_t)cfg->n_experts * sizeof(float), &eng->pin_rlogits);
        eng->h_disp_tok  = (int32_t *)dsg_host_alloc(4u * max_disp * sizeof(int32_t), &eng->pin_disp_tok);
        eng->h_disp_wt   = (float *)dsg_host_alloc(max_disp * sizeof(float), &eng->pin_disp_wt);
        eng->h_disp_slot = (int32_t *)dsg_host_alloc(max_disp * sizeof(int32_t), &eng->pin_disp_slot);
        eng->h_tok_map   = (int32_t *)dsg_host_alloc(max_disp * sizeof(int32_t), &eng->pin_tok_map);
        /* Pinned host staging buffer coalesces cold-expert uploads into 1 SPDM DMA per layer on CUDA. */
        eng->h_miss_w_cap = (dsg_cuda_fast_tiling() && cfg->vram_slots_per_layer < cfg->n_experts && !getenv("PSIONIC_NO_PIN_STAGE"))
                            ? ((max_miss < 16u ? max_miss : 16u) * max_exp_stride) : 64u;
        if (eng->h_miss_w_cap < 64u) eng->h_miss_w_cap = 64u;
        eng->h_miss_w  = (uint8_t *)dsg_host_alloc(eng->h_miss_w_cap, &eng->pin_miss_w);
        eng->h_miss_sc = (uint8_t *)dsg_host_alloc(64u, &eng->pin_miss_sc);
        eng->h_engram_pkt = (uint8_t *)dsg_host_alloc(4u * mc * 24u * 264u, &eng->pin_engram_pkt);
        eng->h_step_pos = (int32_t *)dsg_host_alloc(512u, &eng->pin_step_pos);
        eng->h_pp_engram_rows = (int32_t *)calloc(mc * 24u, sizeof(int32_t));
        eng->h_cpu_norm = (float *)dsg_host_alloc(mc * dim * sizeof(float), &eng->pin_cpu_norm);
        eng->h_cpu_part = (float *)dsg_host_alloc(max_disp * dim * sizeof(float), &eng->pin_cpu_part);
        eng->h_cpu_act  = (float *)calloc(max_disp * (size_t)cfg->inter, sizeof(float));
        if (ds_alloc_tracked(eng, (size_t)DS_MAX_LAYERS * DS_MAX_SPEC_TOK * (size_t)cfg->head_dim, 0, &eng->spec_win_data_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_MAX_LAYERS * DS_MAX_SPEC_TOK * (size_t)(cfg->head_dim / 32), 0, &eng->spec_win_scales_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_KV_OWNERS * DS_MAX_SPEC_TOK * (size_t)cfg->head_dim * sizeof(float), 0, &eng->spec_ckv_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_KV_OWNERS * DS_MAX_SPEC_TOK * (size_t)cfg->head_dim * sizeof(float), 0, &eng->spec_cgate_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_KV_OWNERS * (size_t)cfg->head_dim * sizeof(float), 0, &eng->spec_prev_old_kv_buf) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)DS_KV_OWNERS * (size_t)cfg->head_dim * sizeof(float), 0, &eng->spec_prev_old_gate_buf) != DS_OK ||
            !eng->h_rids || !eng->h_rwts || !eng->h_disp_tok || !eng->h_disp_wt ||
            !eng->h_disp_slot || !eng->h_tok_map || !eng->h_miss_w || !eng->h_miss_sc ||
            !eng->h_engram_pkt || !eng->h_step_pos || !eng->h_pp_engram_rows ||
            !eng->h_cpu_norm || !eng->h_cpu_part || !eng->h_cpu_act) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
    }

    /* Initialize Ch 96 #authority hot-cache arrays & initial heat profile. */
    {
        int max_lslots = cfg->vram_slots_per_layer;
        for (l = l_start; l < l_end; l++) {
            if (eng->layers[l].vram_slots > max_lslots) max_lslots = eng->layers[l].vram_slots;
        }
        int64_t total_exp = (int64_t)eng->active_layers * cfg->n_experts;
        int64_t total_slots = (int64_t)eng->active_layers * max_lslots;
        int64_t slot_alloc = total_slots > 0 ? total_slots : 1;
        int64_t work_alloc = total_exp > slot_alloc ? total_exp : slot_alloc;
        eng->hot_cfg.layers = eng->active_layers;
        eng->hot_cfg.experts = cfg->n_experts;
        eng->hot_cfg.slots = max_lslots;
        eng->hot_cfg.stride = 1;
        eng->hot_cfg.budget = total_slots > 0 ? total_slots : 0;
        eng->hot_cfg.frozen = 0;
        eng->hot_cfg.identity.data = "deepseek-v41-ds5";
        eng->hot_cfg.identity.count = 16;

        eng->hot_heat = (int64_t *)calloc((size_t)total_exp, sizeof(int64_t));
        eng->hot_slots = (int64_t *)calloc((size_t)slot_alloc, sizeof(int64_t));
        eng->hot_work_h = (int64_t *)calloc((size_t)work_alloc, sizeof(int64_t));
        eng->hot_work_s = (int64_t *)calloc((size_t)slot_alloc, sizeof(int64_t));
        eng->hot_moves = (coax_t_DcMove *)calloc((size_t)slot_alloc, sizeof(coax_t_DcMove));
        eng->hot_moves_w = (coax_t_DcMove *)calloc((size_t)slot_alloc, sizeof(coax_t_DcMove));
        eng->hot_init_profile = (int64_t *)calloc((size_t)total_exp, sizeof(int64_t));
        eng->req_heat = (int32_t *)calloc((size_t)eng->active_layers * 384u, sizeof(int32_t));
        if (!eng->hot_heat || !eng->hot_slots || !eng->hot_work_h || !eng->hot_work_s ||
            !eng->hot_moves || !eng->hot_moves_w || !eng->hot_init_profile || !eng->req_heat) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
        for (l = l_start; l < l_end; l++) {
            int local_l = l - l_start;
            int e;
            const uint16_t *ih = weights->layers[l].initial_heat;
            for (e = 0; e < cfg->n_experts; e++) {
                eng->hot_init_profile[local_l * cfg->n_experts + e] = ih ? (int64_t)ih[e] : (int64_t)(cfg->n_experts - e);
            }
        }
    }

    st = ds_engine_reset(eng);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    *out_engine = eng;
    return DS_OK;
}

void ds_engine_close(DsEngine *eng) {
    int l, ow, io, dl;
    if (!eng) return;
    ds_free_mat(&eng->embed);
    dsg_free(eng->final_norm);
    ds_free_mat(&eng->lm_head);
    for (l = 0; l < DS_MAX_LAYERS; l++) {
        ds_free_layer_gpu(&eng->layers[l]);
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        dsg_free(eng->kv_owners[ow].old_kv); dsg_free(eng->kv_owners[ow].old_gate);
        dsg_free(eng->kv_owners[ow].comp_data); dsg_free(eng->kv_owners[ow].comp_scales);
        dsg_free(eng->kv_owners[ow].key_data); dsg_free(eng->kv_owners[ow].key_scales);
    }
    for (io = 0; io < DS_INDEX_OWNERS; io++) {
        dsg_free(eng->idx_owners[io].picks_buf);
        dsg_free(eng->idx_owners[io].counts_buf);
    }
    if (eng->dspark.active || eng->dspark.main_proj.w_buf) {
        ds_free_mat(&eng->dspark.main_proj);
        dsg_free(eng->dspark.main_norm);
        dsg_free(eng->dspark.final_norm);
        dsg_free(eng->dspark.markov_embed);
        ds_free_mat(&eng->dspark.markov_head);
        dsg_free(eng->dspark.conf_proj);
        for (dl = 0; dl < DS_DSPARK_LAYERS; dl++) {
            ds_free_layer_gpu(&eng->dspark.layers[dl]);
        }
        dsg_free(eng->dspark.mtp_win_kv);
        dsg_free(eng->dspark.taps_bf16);
        dsg_free(eng->dspark.taps_f32);
        dsg_free(eng->dspark.last_taps_bf16);
        dsg_free(eng->dspark.main_x_buf);
        dsg_free(eng->dspark.q_rot_f32_buf);
        dsg_free(eng->dspark.dkv_rot_bf16_buf);
        dsg_free(eng->dspark.base_logits_buf);
        dsg_free(eng->dspark.mbias_buf);
        dsg_free(eng->dspark.memb_buf);
        dsg_free(eng->dspark.greedy_ids_buf);
        dsg_free(eng->dspark.conf_out_buf);
        dsg_graph_free(eng->dspark.draft_graph);
    }
    for (l = 0; l <= DS_MAX_SPEC_TOK; l++) {
        dsg_graph_free(eng->stage_graphs[l]);
    }
    dsg_free(eng->step_pos_buf);
    dsg_free(eng->tok_ids_buf);
    dsg_free(eng->x_hc_a); dsg_free(eng->x_hc_b);
    dsg_free(eng->carry_a); dsg_free(eng->carry_b);
    dsg_free(eng->sub_buf); dsg_free(eng->mix_buf); dsg_free(eng->norm_buf); dsg_free(eng->norm_q_buf); dsg_free(eng->act_q_buf);
    dsg_free(eng->q_lora_buf); dsg_free(eng->q_lora_norm_buf); dsg_free(eng->wo_mid_buf);
    dsg_free(eng->q_in_buf); dsg_free(eng->kv_in_buf); dsg_free(eng->q_rot_buf);
    dsg_free(eng->stage_data_buf); dsg_free(eng->stage_scales_buf);
    dsg_free(eng->ckv_in_buf); dsg_free(eng->cgate_in_buf);
    dsg_free(eng->iq_buf); dsg_free(eng->iw_buf);
    dsg_free(eng->scores_buf); dsg_free(eng->cand_mask_buf); dsg_free(eng->block_work_buf); dsg_free(eng->heap_work_buf);
    dsg_free(eng->picks_buf); dsg_free(eng->counts_buf);
    dsg_free(eng->attn_scores_work_buf); dsg_free(eng->attn_out_buf); dsg_free(eng->branch_buf);
    dsg_free(eng->engram_pkt_buf); dsg_free(eng->engram_rows_f32_buf); dsg_free(eng->engram_kv_buf);
    dsg_free(eng->shared_g_buf); dsg_free(eng->shared_u_buf); dsg_free(eng->shared_act_buf); dsg_free(eng->shared_out_buf);
    dsg_free(eng->rlogits_buf); dsg_free(eng->rused_buf); dsg_free(eng->rids_buf); dsg_free(eng->rwts_buf);
    dsg_free(eng->disp_tok_buf); dsg_free(eng->disp_wt_buf); dsg_free(eng->disp_slot_buf); dsg_free(eng->tok_map_buf);
    dsg_free(eng->miss_w_buf); dsg_free(eng->miss_sc_buf);
    dsg_free(eng->moe_act_buf); dsg_free(eng->moe_part_buf);
    dsg_free(eng->readout_buf); dsg_free(eng->logits_buf);
    dsg_free(eng->grids_buf); dsg_free(eng->rope_win_buf); dsg_free(eng->rope_comp_buf);
    dsg_free(eng->spec_win_data_buf); dsg_free(eng->spec_win_scales_buf);
    dsg_free(eng->spec_ckv_buf); dsg_free(eng->spec_cgate_buf);
    dsg_free(eng->spec_prev_old_kv_buf); dsg_free(eng->spec_prev_old_gate_buf);
    dsg_free(eng->pp_io_buf);
    dsg_free(eng->zero_buf);

    dsg_unload(eng->module, eng->kernels);
    dsg_event_destroy(eng->ev_pre_moe);
    dsg_event_destroy(eng->ev_shared_done);
    dsg_stream_destroy(eng->aux_stream);
    dsg_stream_destroy(eng->stream);

    free(eng->owned_rope_win); free(eng->owned_rope_comp); free(eng->owned_engram_map);
    dsg_host_free(eng->h_rids, eng->pin_rids);
    dsg_host_free(eng->h_rwts, eng->pin_rwts);
    dsg_host_free(eng->h_rlogits, eng->pin_rlogits);
    dsg_host_free(eng->h_disp_tok, eng->pin_disp_tok);
    dsg_host_free(eng->h_disp_wt, eng->pin_disp_wt);
    dsg_host_free(eng->h_disp_slot, eng->pin_disp_slot);
    dsg_host_free(eng->h_tok_map, eng->pin_tok_map);
    dsg_host_free(eng->h_miss_w, eng->pin_miss_w);
    dsg_host_free(eng->h_miss_sc, eng->pin_miss_sc);
    dsg_host_free(eng->h_engram_pkt, eng->pin_engram_pkt);
    dsg_host_free(eng->h_step_pos, eng->pin_step_pos);
    dsg_host_free(eng->h_cpu_norm, eng->pin_cpu_norm);
    dsg_host_free(eng->h_cpu_part, eng->pin_cpu_part);
    free(eng->h_cpu_act);
    free(eng->h_pp_engram_rows);
    dsg_host_free(eng->h_pp_scratch, eng->pin_pp_scratch);
    free(eng->hot_heat); free(eng->hot_slots); free(eng->hot_work_h); free(eng->hot_work_s);
    free(eng->hot_moves); free(eng->hot_moves_w); free(eng->hot_init_profile); free(eng->req_heat);
    free(eng);
}

int ds_engine_seq_len(const DsEngine *eng) {
    return eng ? eng->seq_len : 0;
}

int ds_engine_role(const DsEngine *eng) {
    return eng ? eng->cfg.role : DS_ROLE_COLOCATED;
}

void ds_engine_export_layer_heat(const DsEngine *eng, int layer, uint16_t out_heat[384]) {
    int e, a, b;
    int order[384];
    int64_t counts[384];
    if (!out_heat) return;
    for (e = 0; e < 384; e++) { out_heat[e] = 0; order[e] = e; counts[e] = 0; }
    if (!eng || !eng->hot_heat || layer < eng->layer_start || layer >= eng->layer_end) return;
    for (e = 0; e < eng->cfg.n_experts && e < 384; e++) {
        counts[e] = eng->hot_heat[(layer - eng->layer_start) * eng->cfg.n_experts + e];
    }
    for (a = 0; a < eng->cfg.n_experts && a < 384; a++) {
        int best = a;
        for (b = a + 1; b < eng->cfg.n_experts && b < 384; b++) {
            if (counts[order[b]] > counts[order[best]]) best = b;
        }
        int tmp = order[a]; order[a] = order[best]; order[best] = tmp;
        out_heat[order[a]] = (uint16_t)(400 - a);
    }
}

void ds_engine_memory_bytes(const DsEngine *eng, size_t *out_weight_bytes, size_t *out_total_alloc_bytes) {
    if (out_weight_bytes) *out_weight_bytes = eng ? eng->gpu_weight_bytes : 0u;
    if (out_total_alloc_bytes) *out_total_alloc_bytes = eng ? eng->gpu_total_alloc_bytes : 0u;
}

void ds_engine_stats(const DsEngine *eng, DsEngineStats *out_stats) {
    if (!eng || !out_stats) return;
    *out_stats = eng->stats;
    out_stats->gpu_weight_bytes = eng->gpu_weight_bytes;
    out_stats->gpu_total_alloc_bytes = eng->gpu_total_alloc_bytes;
}

static int ds_map_engram_tok(const DsEngine *eng, int raw_t) {
    if (raw_t < 0) return 2;
    if (eng->owned_engram_map && raw_t < eng->cfg.vocab) {
        return (int)eng->owned_engram_map[raw_t];
    }
    return raw_t % 99092;
}

static void ds_compute_engram_rows24_span(
    const DsEngine *eng,
    const int32_t *chunk_tokens,
    int chunk_start_pos,
    const int32_t *all_prompt_tokens,
    int active_off,
    int n_sub,
    int slot_pair,
    int total_rows,
    int32_t *out_rows /* [n_sub * 24] */
) {
    int pos_base = chunk_start_pos + active_off;
    int t, b;
    for (t = 0; t < n_sub; t++) {
        int gpos = pos_base + t;
        int look[4];
        coax_v_s32 v_r24 = { out_rows + t * 24, 24 };
        int blocked = 0;
        for (b = 0; b < 4; b++) {
            int p = gpos - b;
            int raw_t = -1;
            if (all_prompt_tokens && p >= 0) {
                raw_t = (int)all_prompt_tokens[p];
            } else if (chunk_tokens && chunk_start_pos == eng->seq_len) {
                int rel = (active_off + t) - b;
                if (rel >= 0) raw_t = (int)chunk_tokens[rel];
                else if (-rel - 1 < 3) raw_t = eng->last_tok[-rel - 1];
            }
            if (raw_t < 0) blocked = 1;
            look[b] = blocked ? 2 : ds_map_engram_tok(eng, raw_t);
        }
        (void)ds_coax_engram_rows24(look[0], look[1], look[2], look[3], slot_pair, total_rows, v_r24);
    }
}

static inline size_t ds_engram_slot_off(const DsEngine *eng, int l) {
    size_t ord = 0u;
    for (int el = 0; el < l && el < eng->cfg.layers; el++) {
        if (eng->layers[el].has_engram) ord++;
    }
    return (ord % 4u) * (size_t)eng->cfg.max_chunk * 24u * 264u;
}

static DsStatus ds_upload_engram_packet_for_layer(
    DsEngine *eng,
    int l,
    const int32_t *chunk_tokens,
    int chunk_start_pos,
    const int32_t *all_prompt_tokens,
    int active_off,
    int n_sub
) {
    const DsModelConfig *cfg = &eng->cfg;
    DsGpuLayer *gl = &eng->layers[l];
    size_t row_b = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
    size_t slot_off = ds_engram_slot_off(eng, l);
    int32_t local_rows[64 * 24];
    const int32_t *rows_ptr = gl->override_engram_rows24;
    int t, b;
    if (!gl->has_engram) return DS_OK;
    if (!rows_ptr) {
        int32_t *dst_r = (n_sub <= 64) ? local_rows : eng->h_pp_engram_rows;
        ds_compute_engram_rows24_span(
            eng, chunk_tokens, chunk_start_pos, all_prompt_tokens,
            active_off, n_sub, gl->engram_slot_pair, gl->engram_rows, dst_r
        );
        rows_ptr = dst_r;
    }
    {
        int total_er = n_sub * 24;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(total_er >= 24) num_threads(24)
#endif
        for (int idx = 0; idx < total_er; idx++) {
            size_t ridx = (size_t)rows_ptr[idx];
            uint8_t *dst_p = eng->h_engram_pkt + slot_off + (size_t)idx * row_b;
            if (gl->host_engram_scales && cfg->engram_qtype == DS_QT_FP8_UE8M0) {
                memcpy(dst_p, gl->host_engram_table + ridx * 256u, 256u);
                memcpy(dst_p + 256u, gl->host_engram_scales + ridx * 8u, 8u);
            } else {
                memcpy(dst_p, gl->host_engram_table + ridx * row_b, row_b);
            }
        }
        (void)t; (void)b;
    }
    return dsg_upload(eng->engram_pkt_buf, slot_off, eng->h_engram_pkt + slot_off, (size_t)n_sub * 24u * row_b, eng->stream);
}

static int ds_can_defer_shared_ffn(const DsEngine *eng, const DsGpuLayer *gl) {
    return (eng->aux_stream && eng->ev_pre_moe && eng->ev_shared_done &&
            gl->has_moe && !gl->all_experts_in_vram && dsg_cuda_fast_tiling() && !getenv("PSIONIC_NO_AUX_STREAM") &&
            !ds_matrix_needs_act_fp8(gl->shared_w1.qtype) &&
            !ds_matrix_needs_act_fp8(gl->shared_w2.qtype)) ? 1 : 0;
}

static DsStatus ds_launch_shared_ffn_body(DsEngine *eng, DsGpuLayer *gl, int n_sub, int allow_graph) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    DsStatus st;
    (void)allow_graph;
    st = ds_launch_matvec_ex(eng, &gl->shared_w1, cfg->shared_inter, dim, n_sub, eng->norm_buf, 0, eng->shared_g_buf, 0, 0);
    if (st != DS_OK) return st;
    st = ds_launch_matvec_ex(eng, &gl->shared_w3, cfg->shared_inter, dim, n_sub, eng->norm_buf, 0, eng->shared_u_buf, 0,
                             ds_matrix_needs_act_fp8(gl->shared_w1.qtype));
    if (st != DS_OK) return st;
    {
        int64_t total_elems = (int64_t)n_sub * cfg->shared_inter;
        DsGpuArg args[5] = { dsg_arg_int(total_elems), dsg_arg_f32(cfg->swiglu_clamp),
            dsg_arg_view(eng->shared_g_buf, 0, total_elems), dsg_arg_view(eng->shared_u_buf, 0, total_elems),
            dsg_arg_view(eng->shared_act_buf, 0, total_elems) };
        st = dsg_launch(eng->stream, eng->kernels[DSK_CLAMPED_SWIGLU], (total_elems + 255) / 256,
                        G_DSK_THREADS[DSK_CLAMPED_SWIGLU], args, 5);
        if (st != DS_OK) return st;
    }
    return ds_launch_matvec(eng, &gl->shared_w2, dim, cfg->shared_inter, n_sub,
                            eng->shared_act_buf, 0, gl->has_moe ? eng->shared_out_buf : eng->branch_buf, 0);
}

static DsStatus ds_run_ffn_prefix(
    DsEngine *eng,
    DsGpuLayer *gl,
    int active_off,
    int n_sub,
    DsGpuBuf x_in, DsGpuBuf c_in
) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    size_t x_off = (size_t)active_off * 4u * (size_t)dim * sizeof(float);
    size_t c_off = (size_t)active_off * 4u * sizeof(float);
    int64_t x_cnt = (int64_t)n_sub * 4 * dim;
    int64_t c_cnt = (int64_t)n_sub * 4;
    DsStatus st;

    eng->disp_ready = 0;
    if (eng->ffn_prep_done) {
        eng->ffn_prep_done = 0;
    } else if (eng->fused_k[0]) {
        int want_q = (ds_matrix_needs_act_fp8(gl->shared_w1.qtype) ||
                      (gl->has_moe && ds_matrix_needs_act_fp8(gl->qtype_routed_gu))) ? 1 : 0;
        DsGpuArg args[12];
        args[0]  = dsg_arg_int(dim);
        args[1]  = dsg_arg_int(want_q);
        args[2]  = dsg_arg_view(x_in, x_off, x_cnt);
        args[3]  = dsg_arg_view(c_in, c_off, c_cnt);
        args[4]  = dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim);
        args[5]  = dsg_arg_view(gl->hc_ffn_scale, 0, 3);
        args[6]  = dsg_arg_view(gl->hc_ffn_base, 0, 24);
        args[7]  = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[8]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        args[9]  = dsg_arg_view(gl->ffn_norm, 0, dim);
        args[10] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        args[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)n_sub * dim);
        if (n_sub <= 8 && dim >= 512 && (dim & 15) == 0) {
            args[0] = dsg_arg_int(((int64_t)n_sub << 16) | dim);
            args[1] = dsg_arg_int(2);
            st = dsg_launch(eng->stream, eng->fused_k[0], 128, 256, args, 12);
            if (st != DS_OK) return st;
            args[0] = dsg_arg_int(dim);
            args[1] = dsg_arg_int(4 | want_q);
        }
        st = dsg_launch(eng->stream, eng->fused_k[0], n_sub, 256, args, 12);
        if (st != DS_OK) return st;
    } else {
        DsGpuArg args[8];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_in, x_off, x_cnt);
        args[2] = dsg_arg_view(c_in, c_off, c_cnt);
        args[3] = dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim);
        args[4] = dsg_arg_view(gl->hc_ffn_scale, 0, 3);
        args[5] = dsg_arg_view(gl->hc_ffn_base, 0, 24);
        args[6] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[7] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_PREPARE], n_sub,
                        G_DSK_THREADS[DSK_HC_PREPARE], args, 8);
        if (st != DS_OK) return st;
        {
            DsGpuArg n_a[4];
            n_a[0] = dsg_arg_int(dim);
            n_a[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
            n_a[2] = dsg_arg_view(gl->ffn_norm, 0, dim);
            n_a[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], n_a, 4);
            if (st != DS_OK) return st;
        }
    }

    if (eng->fused_k[4] && eng->fused_k[5] && gl->has_moe && gl->all_experts_in_vram &&
        gl->shared_w1.qtype == DS_QT_FP8_UE8M0 && gl->shared_w3.qtype == DS_QT_FP8_UE8M0) {
        int n_exp = gl->moe_n_experts, top_k = gl->moe_top_k, n_disp = n_sub * top_k;
        int64_t rg_sh = (cfg->shared_inter + 15) / 16, rg_rt = (n_exp + 15) / 16;
        int64_t tiles = (n_sub + 7) / 8;
        DsGpuArg sga[17];
        sga[0]  = dsg_arg_int(cfg->shared_inter); sga[1] = dsg_arg_int(n_exp);
        sga[2]  = dsg_arg_int(dim);               sga[3] = dsg_arg_int(n_sub);
        sga[4]  = dsg_arg_int(gl->shared_w1.qtype); sga[5] = dsg_arg_int(gl->router_gate.qtype);
        sga[6]  = dsg_arg_f32(cfg->swiglu_clamp);
        sga[7]  = dsg_arg_view(gl->shared_w1.w_buf, 0, gl->shared_w1.w_u16_count);
        sga[8]  = dsg_arg_view(gl->shared_w1.sc_buf, 0, gl->shared_w1.sc_u8_count);
        sga[9]  = dsg_arg_view(gl->shared_w3.w_buf, 0, gl->shared_w3.w_u16_count);
        sga[10] = dsg_arg_view(gl->shared_w3.sc_buf, 0, gl->shared_w3.sc_u8_count);
        sga[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)n_sub * dim);
        sga[12] = dsg_arg_view(eng->shared_act_buf, 0, (int64_t)n_sub * cfg->shared_inter);
        sga[13] = dsg_arg_view(gl->router_gate.w_buf, 0, gl->router_gate.w_u16_count);
        sga[14] = dsg_arg_view(gl->router_gate.sc_buf, 0, gl->router_gate.sc_u8_count);
        sga[15] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        sga[16] = dsg_arg_view(eng->rlogits_buf, 0, (int64_t)n_sub * n_exp);
        st = dsg_launch(eng->stream, eng->fused_k[4], (rg_sh + rg_rt) * tiles, 128, sga, 17);
        if (st != DS_OK) return st;

        int want_w2q = ds_matrix_needs_act_fp8(gl->shared_w2.qtype) ? 1 : 0;
        DsGpuArg rda[16];
        rda[0]  = dsg_arg_int(n_sub); rda[1] = dsg_arg_int(n_exp);
        rda[2]  = dsg_arg_int(top_k); rda[3] = dsg_arg_int(cfg->shared_inter);
        rda[4]  = dsg_arg_int(want_w2q); rda[5] = dsg_arg_f32(cfg->route_scale);
        rda[6]  = dsg_arg_view(eng->rlogits_buf, 0, (int64_t)n_sub * n_exp);
        rda[7]  = dsg_arg_view(gl->router_bias, 0, n_exp);
        rda[8]  = dsg_arg_view(eng->rids_buf, 0, n_disp);
        rda[9]  = dsg_arg_view(eng->rwts_buf, 0, n_disp);
        rda[10] = dsg_arg_view(eng->disp_tok_buf, 0, n_disp);
        rda[11] = dsg_arg_view(eng->disp_wt_buf, 0, n_disp);
        rda[12] = dsg_arg_view(eng->disp_slot_buf, 0, n_disp);
        rda[13] = dsg_arg_view(eng->tok_map_buf, 0, n_disp);
        rda[14] = dsg_arg_view(eng->shared_act_buf, 0, (int64_t)n_sub * cfg->shared_inter);
        rda[15] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_sub * cfg->shared_inter);
        st = dsg_launch(eng->stream, eng->fused_k[5], n_sub, 256, rda, 16);
        if (st != DS_OK) return st;
        eng->disp_ready = 1;

        return ds_launch_matvec_ex(eng, &gl->shared_w2, dim, cfg->shared_inter, n_sub,
                                   eng->shared_act_buf, 0, eng->shared_out_buf, 0, want_w2q);
    }

    if (ds_can_defer_shared_ffn(eng, gl)) {
        eng->shared_deferred = 1;
    } else {
        eng->shared_deferred = 0;
        st = ds_launch_shared_ffn_body(eng, gl, n_sub, 0);
        if (st != DS_OK) return st;
    }

    if (gl->has_moe) {
        int n_exp = gl->moe_n_experts;
        int top_k = gl->moe_top_k;
        int cand_k = (!gl->all_experts_in_vram && cfg->maya_tail_miss_thresh > 0.0f && n_exp >= 16) ? 16 : top_k;
        int n_cand = n_sub * cand_k;
        st = ds_launch_matvec(eng, &gl->router_gate, n_exp, dim, n_sub, eng->norm_buf, 0, eng->rlogits_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg args[9];
            args[0] = dsg_arg_int(n_sub);
            args[1] = dsg_arg_int(n_exp);
            args[2] = dsg_arg_int(cand_k);
            args[3] = dsg_arg_f32(cfg->route_scale);
            args[4] = dsg_arg_view(eng->rlogits_buf, 0, (int64_t)n_sub * n_exp);
            args[5] = dsg_arg_view(gl->router_bias, 0, n_exp);
            args[6] = dsg_arg_view(eng->rused_buf, 0, (int64_t)n_sub * n_exp);
            args[7] = dsg_arg_view(eng->rids_buf, 0, n_cand);
            args[8] = dsg_arg_view(gl->all_experts_in_vram ? eng->rwts_buf : eng->rids_buf,
                                   gl->all_experts_in_vram ? 0u : ((size_t)n_cand * sizeof(int32_t)), n_cand);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ROUTER_V41], n_sub,
                            G_DSK_THREADS[DSK_ROUTER_V41], args, 9);
            if (st != DS_OK) return st;
        }
    }
    return DS_OK;
}

static DsStatus ds_maya_route_affinity_sub(
    DsEngine *eng, DsGpuLayer *gl, int global_l, int local_l, int n_sub, int allow_graph,
    int *miss_of_eid, int *miss_eids, int *miss_dst, int *out_n_miss, int *out_exec_disp,
    int *out_n_cpu, int *out_cpu_eid, int *out_cpu_tok, float *out_cpu_wt,
    int *used_decode_ids, int *n_used_decode
) {
    const DsModelConfig *cfg = &eng->cfg;
    int n_exp = gl->moe_n_experts, top_k = gl->moe_top_k, cand_k = 16, n_cand = n_sub * cand_k;
    int n_miss = 0, n_ring_added = 0, n_trans = 0, exec_disp = 0, n_cpu = 0, zero_di = cfg->max_chunk * top_k;
    int cpu_cold_ok = (eng->use_cpu_cold && n_sub <= 8 && gl->host_experts_w &&
                       (gl->qtype_routed_gu == DS_QT_IQ3_S || gl->qtype_routed_gu == DS_QT_IQ2_S) &&
                       (gl->qtype_routed_dn == DS_QT_IQ3_S || gl->qtype_routed_dn == DS_QT_IQ2_S) &&
                       !gl->has_cold2 && gl->expert_scale_stride == 0) ? 1 : 0;
    float eff_th = (global_l >= 32 && cfg->maya_tail_miss_thresh < 0.85f) ? 0.85f : cfg->maya_tail_miss_thresh;
    float dom_th = 0.20f, sub_mul = 0.42f;
    int slot_of_eid[384], ring_of_eid[384];
    uint8_t ring_busy[DS_COLD_RING_SLOTS] = {0};
    DsStatus st;
    if (eng->shared_deferred) {
        st = dsg_event_record(eng->ev_pre_moe, eng->stream);
        if (st != DS_OK) return st;
    }
    st = dsg_download(eng->h_rids, eng->rids_buf, 0, 2u * (size_t)n_cand * sizeof(int32_t), eng->stream);
    if (st != DS_OK) return st;
    if (cpu_cold_ok) {
        st = dsg_download(eng->h_cpu_norm, eng->norm_buf, 0, (size_t)n_sub * (size_t)cfg->dim * sizeof(float), eng->stream);
        if (st != DS_OK) return st;
    }
    if (eng->shared_deferred) {
        DsGpuStream orig_s = eng->stream;
        st = dsg_stream_wait_event(eng->aux_stream, eng->ev_pre_moe);
        if (st != DS_OK) return st;
        eng->stream = eng->aux_stream;
        st = ds_launch_shared_ffn_body(eng, gl, n_sub, allow_graph);
        eng->stream = orig_s;
        if (st != DS_OK) return st;
        st = dsg_event_record(eng->ev_shared_done, eng->aux_stream);
        if (st != DS_OK) return st;
    }
    st = dsg_sync(eng->stream);
    if (st != DS_OK) return st;
    for (int e = 0; e < 384; e++) { slot_of_eid[e] = -1; ring_of_eid[e] = -1; miss_of_eid[e] = -1; }
    for (int s = 0; s < gl->vram_slots; s++) {
        int pe = gl->vram_slot_eids[s];
        if (pe >= 0 && pe < 384) slot_of_eid[pe] = s;
    }
    size_t cring_need_b = ((size_t)eng->active_layers * (size_t)DS_COLD_RING_SLOTS + (size_t)DS_MAX_TRANS_MISS) * gl->expert_stride_bytes;
    int use_cring = (!cpu_cold_ok && dsg_cuda_fast_tiling() && cfg->n_experts == 384 && cfg->dim == 5120 &&
                     cfg->maya_tail_miss_thresh > 0.0f && eng->max_miss_w_bytes >= cring_need_b &&
                     !getenv("PSIONIC_NO_COLD_RING")) ? 1 : 0;
    uint8_t eid_req_cnt[384] = {0};
    for (int ci = 0; ci < n_cand; ci++) {
        int ceid = (int)eng->h_rids[ci];
        if (ceid >= 0 && ceid < 384 && (ci % cand_k) < top_k && eid_req_cnt[ceid] < 250) eid_req_cnt[ceid]++;
    }
    if (use_cring) {
        gl->ring_step_clock++;
        for (int r = 0; r < DS_COLD_RING_SLOTS; r++) {
            int re = gl->cold_ring_eids[r];
            if (re >= 0 && re < 384 && slot_of_eid[re] < 0) ring_of_eid[re] = local_l * DS_COLD_RING_SLOTS + r;
        }
        for (int ci = 0; ci < n_cand; ci++) {
            int ceid = (int)eng->h_rids[ci];
            if (ceid >= 0 && ceid < 384 && ring_of_eid[ceid] >= 0) {
                int rs = ring_of_eid[ceid] - local_l * DS_COLD_RING_SLOTS;
                if (rs >= 0 && rs < DS_COLD_RING_SLOTS) { ring_busy[rs] = 1; gl->cold_ring_tick[rs] = gl->ring_step_clock; }
            }
        }
    }
    for (int tok = 0; tok < n_sub; tok++) {
        const int32_t *ce = eng->h_rids + tok * cand_k;
        const float *cw = (const float *)(eng->h_rids + n_cand) + tok * cand_k;
        float w_orig = 0.0f, w_cur = 0.0f, c_wt_raw[8] = {0.0f};
        uint8_t u_pick[16] = {0};
        int c_ids[8] = {0}, n_c = 0;
        for (int k = 0; k < top_k; k++) {
            int eid = (int)ce[k];
            float w = cw[k];
            w_orig += w;
            if (n_sub == 1 && used_decode_ids && n_used_decode) used_decode_ids[(*n_used_decode)++] = local_l * n_exp + eid;
            if (eid >= 0 && eid < 384 && (slot_of_eid[eid] >= 0 || ring_of_eid[eid] >= 0 || miss_of_eid[eid] != -1)) {
                u_pick[k] = 1; c_ids[n_c] = eid; c_wt_raw[n_c++] = w; w_cur += w;
            }
        }
        for (int k = 0; k < top_k; k++) {
            if (!u_pick[k] && cw[k] >= dom_th * w_orig) {
                u_pick[k] = 1; c_ids[n_c] = (int)ce[k]; c_wt_raw[n_c++] = cw[k]; w_cur += cw[k];
            }
        }
        {
            float min_sub_w = sub_mul * cw[top_k - 1];
            for (int k = top_k; k < cand_k && n_c < top_k; k++) {
                int eid = (int)ce[k];
                if (eid >= 0 && eid < 384 && (slot_of_eid[eid] >= 0 || ring_of_eid[eid] >= 0 || miss_of_eid[eid] != -1) && cw[k] >= min_sub_w) {
                    c_ids[n_c] = eid; c_wt_raw[n_c++] = cw[k]; w_cur += cw[k];
                }
            }
        }
        for (int k = 0; k < top_k && n_c < top_k && w_cur + 1e-9f < eff_th * w_orig; k++) {
            int eid = (int)ce[k];
            if (!u_pick[k] && eid >= 0 && eid < 384 && eid_req_cnt[eid] >= 2) {
                u_pick[k] = 1; c_ids[n_c] = eid; c_wt_raw[n_c++] = cw[k]; w_cur += cw[k];
            }
        }
        for (int k = 0; k < top_k && n_c < top_k && w_cur + 1e-9f < eff_th * w_orig; k++) {
            if (!u_pick[k]) {
                u_pick[k] = 1; c_ids[n_c] = (int)ce[k]; c_wt_raw[n_c++] = cw[k]; w_cur += cw[k];
            }
        }
        {
            float inv_w = (w_cur > 1e-20f) ? (cfg->route_scale / w_cur) : 0.0f;
            for (int k = 0; k < top_k; k++) {
                int map_i = tok * top_k + k;
                if (k < n_c) {
                    int eid = c_ids[k];
                    float wt = (top_k > 1) ? (c_wt_raw[k] * inv_w) : cfg->route_scale;
                    if (slot_of_eid[eid] >= 0) {
                        int d = exec_disp++;
                        eng->h_disp_tok[d] = tok; eng->h_tok_map[map_i] = d; eng->h_disp_wt[d] = wt;
                        eng->h_disp_slot[d] = slot_of_eid[eid];
                        eng->stats.hot_cache_hits++;
                    } else if (ring_of_eid[eid] >= 0) {
                        int d = exec_disp++, rs = ring_of_eid[eid] - local_l * DS_COLD_RING_SLOTS;
                        if (rs >= 0 && rs < DS_COLD_RING_SLOTS) gl->cold_ring_tick[rs] = gl->ring_step_clock;
                        eng->h_disp_tok[d] = tok; eng->h_tok_map[map_i] = d; eng->h_disp_wt[d] = wt;
                        eng->h_disp_slot[d] = -1 - ring_of_eid[eid];
                        eng->stats.hot_cache_hits++;
                    } else {
                        eng->stats.hot_cache_misses++;
                        if (miss_of_eid[eid] == -2) {
                            int c = n_cpu++;
                            out_cpu_eid[c] = eid; out_cpu_tok[c] = tok; out_cpu_wt[c] = wt;
                            eng->h_tok_map[map_i] = -1000 - c;
                        } else if (miss_of_eid[eid] >= 0) {
                            int d = exec_disp++;
                            eng->h_disp_tok[d] = tok; eng->h_tok_map[map_i] = d; eng->h_disp_wt[d] = wt;
                            eng->h_disp_slot[d] = -1 - miss_of_eid[eid];
                        } else {
                            int dst_i = -1;
                            if (use_cring) {
                                int chosen_r = -1;
                                uint32_t min_tick = 0xFFFFFFFFu;
                                int want_ring = ((eng->spec_pending_pos < 0 && tok == n_sub - 1) ||
                                                 (eng->spec_pending_pos >= 0 && (tok == 0 || eid_req_cnt[eid] >= 2))) ? 1 : 0;
                                if (want_ring && n_ring_added < (cpu_cold_ok ? 1 : 3)) {
                                    for (int cr = 0; cr < DS_COLD_RING_SLOTS; cr++) {
                                        if (!ring_busy[cr] && gl->cold_ring_tick[cr] < min_tick) { min_tick = gl->cold_ring_tick[cr]; chosen_r = cr; }
                                    }
                                }
                                if (chosen_r >= 0) {
                                    int old_e = gl->cold_ring_eids[chosen_r];
                                    if (old_e >= 0 && old_e < 384) ring_of_eid[old_e] = -1;
                                    gl->cold_ring_eids[chosen_r] = eid;
                                    gl->cold_ring_tick[chosen_r] = gl->ring_step_clock;
                                    ring_busy[chosen_r] = 1;
                                    dst_i = local_l * DS_COLD_RING_SLOTS + chosen_r;
                                    ring_of_eid[eid] = dst_i;
                                    n_ring_added++;
                                } else if (!cpu_cold_ok && n_trans < DS_MAX_TRANS_MISS) {
                                    dst_i = eng->active_layers * DS_COLD_RING_SLOTS + (n_trans++);
                                }
                            } else if (!cpu_cold_ok) {
                                dst_i = n_miss;
                            }
                            if (dst_i >= 0) {
                                int d = exec_disp++;
                                miss_of_eid[eid] = dst_i; miss_eids[n_miss] = eid; miss_dst[n_miss] = dst_i; n_miss++;
                                eng->h_disp_tok[d] = tok; eng->h_tok_map[map_i] = d; eng->h_disp_wt[d] = wt;
                                eng->h_disp_slot[d] = -1 - dst_i;
                            } else if (cpu_cold_ok) {
                                int c = n_cpu++;
                                miss_of_eid[eid] = -2;
                                out_cpu_eid[c] = eid; out_cpu_tok[c] = tok; out_cpu_wt[c] = wt;
                                eng->h_tok_map[map_i] = -1000 - c;
                            } else {
                                eng->h_tok_map[map_i] = zero_di;
                            }
                        }
                    }
                } else {
                    eng->h_tok_map[map_i] = zero_di;
                }
            }
        }
    }
    if (n_cpu > 0) {
        int tot_m = n_sub * top_k;
        for (int mi = 0; mi < tot_m; mi++) {
            if (eng->h_tok_map[mi] <= -1000) eng->h_tok_map[mi] = exec_disp + (-1000 - eng->h_tok_map[mi]);
        }
    } else if (exec_disp < 1) {
        eng->h_disp_tok[0] = 0; eng->h_disp_wt[0] = 0.0f; eng->h_disp_slot[0] = 0; exec_disp = 1;
    }
    *out_n_miss = n_miss;
    *out_exec_disp = exec_disp;
    *out_n_cpu = n_cpu;
    return DS_OK;
}

/* Shared FFN + MoE tail (`x_in, c_in -> x_out, c_out`) after `ds_run_ffn_prefix`. */
static DsStatus ds_run_ffn_tail(
    DsEngine *eng,
    DsGpuLayer *gl,
    int global_l,
    int active_off,
    int n_sub,
    int allow_layer_graph,
    DsGpuBuf x_in,
    DsGpuBuf x_out, DsGpuBuf c_out,
    int *used_decode_ids, int *n_used_decode
) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    size_t x_off = (size_t)active_off * 4u * (size_t)dim * sizeof(float);
    size_t c_off = (size_t)active_off * 4u * sizeof(float);
    int64_t x_cnt = (int64_t)n_sub * 4 * dim;
    int64_t c_cnt = (int64_t)n_sub * 4;
    DsStatus st;

    if (gl->has_moe) {
        int n_exp = gl->moe_n_experts;
        int top_k = gl->moe_top_k;
        int n_disp = n_sub * top_k;
        int exec_disp = n_disp;
        int n_miss = 0, n_cpu_disp = 0;
        int miss_eids[384], miss_dst[384], cpu_eid[64], cpu_tok[64];
        float cpu_wt[64];

        int use_tp_mode = (gl->tp_ep_active && n_sub <= eng->ep_switch_tokens) ? 1 : 0;
        int use_ep_mode = (gl->tp_ep_active && !use_tp_mode) ? 1 : 0;
        if (use_ep_mode) {
            eng->ep_moe_dispatches++;
            eng->disp_ready = 0;
            if (eng->shared_deferred) {
                eng->shared_deferred = 0;
                st = ds_launch_shared_ffn_body(eng, gl, n_sub, 0);
                if (st != DS_OK) return st;
            }
            /* Note: rids_buf and rwts_buf are separate device buffers! */
            st = dsg_download(eng->h_rids, eng->rids_buf, 0, (size_t)n_disp * sizeof(int32_t), eng->stream);
            if (st != DS_OK) return st;
            st = dsg_download(eng->h_rwts, eng->rwts_buf, 0, (size_t)n_disp * sizeof(float), eng->stream);
            if (st != DS_OK) return st;
            st = dsg_sync(eng->stream);
            if (st != DS_OK) return st;
            exec_disp = 0;
            for (int tok = 0; tok < n_sub; tok++) {
                for (int k = 0; k < top_k; k++) {
                    int d = tok * top_k + k;
                    int eid = (int)eng->h_rids[d];
                    if (eid >= gl->ep_start_eid && eid < gl->ep_end_eid) {
                        int di = exec_disp++;
                        eng->h_disp_tok[di] = tok;
                        eng->h_disp_wt[di] = eng->h_rwts[d];
                        eng->h_disp_slot[di] = eid - gl->ep_start_eid;
                        eng->h_tok_map[d] = di;
                    } else {
                        eng->h_tok_map[d] = -1;
                    }
                }
            }
            for (int d = 0; d < n_disp; d++) {
                if (eng->h_tok_map[d] < 0) eng->h_tok_map[d] = exec_disp;
            }
            if (exec_disp > 0) {
                if (dsg_upload(eng->disp_tok_buf, 0, eng->h_disp_tok, (size_t)exec_disp * sizeof(int32_t), eng->stream) != DS_OK ||
                    dsg_upload(eng->disp_wt_buf, 0, eng->h_disp_wt, (size_t)exec_disp * sizeof(float), eng->stream) != DS_OK ||
                    dsg_upload(eng->disp_slot_buf, 0, eng->h_disp_slot, (size_t)exec_disp * sizeof(int32_t), eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
            }
            if (dsg_upload(eng->tok_map_buf, 0, eng->h_tok_map, (size_t)n_disp * sizeof(int32_t), eng->stream) != DS_OK) {
                return DS_ERR_DEVICE;
            }
            /* Zero sentinel partial row `exec_disp` for non-local EP experts (`di == exec_disp`). */
            {
                DsGpuArg zcheck; (void)zcheck;
                static const float zero_row_f32[8192] = {0.0f};
                st = dsg_upload(eng->moe_part_buf, (size_t)exec_disp * (size_t)dim * sizeof(float),
                                zero_row_f32, (size_t)dim * sizeof(float), eng->stream);
                if (st != DS_OK) return st;
            }
        } else if (gl->all_experts_in_vram || use_tp_mode) {
            if (use_tp_mode) eng->tp_moe_dispatches++;
            if (eng->disp_ready) {
                eng->disp_ready = 0;
            } else {
                /* Zero-host-sync GPU direct dispatch (PP=4 Exact FP4, Adaptive TP<=ep_switch_tokens & DSpark MTP)! */
                int64_t items_dd = (n_disp + 255) / 256;
                DsGpuArg dargs[8];
                dargs[0] = dsg_arg_int(n_disp);
                dargs[1] = dsg_arg_int(top_k);
                dargs[2] = dsg_arg_view(eng->rids_buf, 0, n_disp);
                dargs[3] = dsg_arg_view(eng->rwts_buf, 0, n_disp);
                dargs[4] = dsg_arg_view(eng->disp_tok_buf, 0, n_disp);
                dargs[5] = dsg_arg_view(eng->disp_wt_buf, 0, n_disp);
                dargs[6] = dsg_arg_view(eng->disp_slot_buf, 0, n_disp);
                dargs[7] = dsg_arg_view(eng->tok_map_buf, 0, n_disp);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_DIRECT_DISPATCH], items_dd,
                                G_DSK_THREADS[DSK_MOE_DIRECT_DISPATCH], dargs, 8);
                if (st != DS_OK) return st;
            }
            if (global_l >= 0) eng->stats.hot_cache_hits += (uint64_t)n_disp;
        } else {
            int local_l = global_l - eng->layer_start;
            int miss_of_eid[384];
            int d, s;

            if (cfg->maya_tail_miss_thresh > 0.0f && cfg->vram_slots_per_layer >= top_k && n_exp >= 16) {
                st = ds_maya_route_affinity_sub(eng, gl, global_l, local_l, n_sub, allow_layer_graph,
                                                miss_of_eid, miss_eids, miss_dst, &n_miss, &exec_disp,
                                                &n_cpu_disp, cpu_eid, cpu_tok, cpu_wt, used_decode_ids, n_used_decode);
                if (st != DS_OK) return st;
                goto maya_pack_disp;
            }
            for (d = 0; d < 384; d++) miss_dst[d] = d;
            if (eng->shared_deferred) {
                eng->shared_deferred = 0;
                st = ds_launch_shared_ffn_body(eng, gl, n_sub, 0);
                if (st != DS_OK) return st;
            }

            st = dsg_download(eng->h_rids, eng->rids_buf, 0, 2u * (size_t)n_disp * sizeof(int32_t), eng->stream);
            if (st != DS_OK) return st;
            st = dsg_sync(eng->stream);
            if (st != DS_OK) return st;
            memcpy(eng->h_rwts, eng->h_rids + n_disp, (size_t)n_disp * sizeof(float));

            for (d = 0; d < 384; d++) miss_of_eid[d] = -1;

            if (n_sub == 1 && used_decode_ids && n_used_decode) {
                int64_t ids64[8];
                coax_t_DcLane lanes[8], stage_lanes[8];
                coax_t_DcState st_coax;
                coax_v_s64 v_ids = { ids64, top_k };
                coax_v_t_DcLane v_out = { lanes, top_k };
                coax_v_t_DcLane v_stg = { stage_lanes, top_k };
                coax_t_DcResult dr;
                for (d = 0; d < top_k; d++) {
                    ids64[d] = (int64_t)eng->h_rids[d];
                    used_decode_ids[(*n_used_decode)++] = local_l * n_exp + (int)eng->h_rids[d];
                }
                st_coax.head = eng->hot_head;
                st_coax.heat.data = eng->hot_heat;
                st_coax.heat.count = (int64_t)eng->active_layers * n_exp;
                st_coax.slots.data = eng->hot_slots;
                st_coax.slots.count = (int64_t)eng->active_layers * cfg->vram_slots_per_layer;
                dr = dc_dispatch(eng->hot_cfg, st_coax, local_l, v_ids, v_out, v_stg, 0);
                if (dr.status != COAX_DsStatus_ok) {
                    ds_set_err("dc_dispatch failed on layer %d status %u", global_l, (unsigned)dr.status);
                    return DS_ERR_ADMIT;
                }
                {
                    int keep[8] = {0};
                    float w_orig = 0.0f, w_kept = 0.0f;
                    for (d = 0; d < top_k; d++) {
                        w_orig += eng->h_rwts[d];
                        if (lanes[d].slot >= 0) { keep[d] = 1; w_kept += eng->h_rwts[d]; }
                    }
                    if (cfg->maya_tail_miss_thresh <= 0.0f || cfg->vram_slots_per_layer <= 0) {
                        for (d = 0; d < top_k; d++) keep[d] = 1;
                        w_kept = w_orig;
                    } else {
                        float eff_th = (global_l >= 36 && cfg->maya_tail_miss_thresh < 0.80f) ? 0.80f : cfg->maya_tail_miss_thresh;
                        float target_w = eff_th * w_orig;
                        for (d = 0; d < top_k; d++) {
                            if (!keep[d] && eng->h_rwts[d] >= 0.28f * w_orig) { keep[d] = 1; w_kept += eng->h_rwts[d]; }
                        }
                        while (w_kept + 1e-9f < target_w) {
                            int bk = -1;
                            for (d = 0; d < top_k; d++) {
                                if (!keep[d] && (bk < 0 || eng->h_rwts[d] > eng->h_rwts[bk])) bk = d;
                            }
                            if (bk < 0) break;
                            keep[bk] = 1;
                            w_kept += eng->h_rwts[bk];
                        }
                    }
                    for (d = 0; d < top_k; d++) {
                        int eid = (int)eng->h_rids[d];
                        eng->h_disp_tok[d] = 0;
                        eng->h_tok_map[d] = d;
                        if (lanes[d].slot >= 0) {
                            int local_slot = (int)(lanes[d].slot - (int64_t)local_l * cfg->vram_slots_per_layer);
                            eng->h_disp_slot[d] = local_slot;
                            eng->h_disp_wt[d] = eng->h_rwts[d];
                            eng->stats.hot_cache_hits++;
                        } else {
                            eng->stats.hot_cache_misses++;
                            if (!keep[d] && miss_of_eid[eid] >= 0) { keep[d] = 1; w_kept += eng->h_rwts[d]; }
                            if (!keep[d]) {
                                eng->h_disp_slot[d] = 0;
                                eng->h_disp_wt[d] = 0.0f;
                            } else {
                                int mi = miss_of_eid[eid];
                                if (mi < 0) {
                                    mi = n_miss++;
                                    miss_of_eid[eid] = mi;
                                    miss_eids[mi] = eid;
                                }
                                eng->h_disp_slot[d] = -1 - mi;
                                eng->h_disp_wt[d] = eng->h_rwts[d];
                            }
                        }
                    }
                    if (w_kept > 1e-12f && w_kept < w_orig) {
                        float wsc = w_orig / w_kept;
                        for (d = 0; d < top_k; d++) eng->h_disp_wt[d] *= wsc;
                    }
                }
            } else {
                for (int tok = 0; tok < n_sub; tok++) {
                    int base = tok * top_k;
                    int hit_slots[8], keep[8] = {0};
                    float w_orig = 0.0f, w_kept = 0.0f;
                    int k;
                    for (k = 0; k < top_k; k++) {
                        int eid = (int)eng->h_rids[base + k];
                        int hs = -1;
                        for (s = 0; s < cfg->vram_slots_per_layer; s++) {
                            if (gl->vram_slot_eids[s] == eid) { hs = s; break; }
                        }
                        hit_slots[k] = hs;
                        w_orig += eng->h_rwts[base + k];
                        if (hs >= 0) { keep[k] = 1; w_kept += eng->h_rwts[base + k]; }
                        if (!eng->hot_cfg.frozen && eng->hot_heat) {
                            int64_t hv = eng->hot_heat[local_l * n_exp + eid];
                            if (hv < 1000000000000LL) eng->hot_heat[local_l * n_exp + eid] = hv + 1024LL;
                        }
                    }
                    if (cfg->maya_tail_miss_thresh <= 0.0f || cfg->vram_slots_per_layer <= 0) {
                        for (k = 0; k < top_k; k++) keep[k] = 1;
                        w_kept = w_orig;
                    } else {
                        float eff_th = (global_l >= 36 && cfg->maya_tail_miss_thresh < 0.80f) ? 0.80f : cfg->maya_tail_miss_thresh;
                        float target_w = eff_th * w_orig;
                        for (k = 0; k < top_k; k++) {
                            if (!keep[k] && eng->h_rwts[base + k] >= 0.28f * w_orig) { keep[k] = 1; w_kept += eng->h_rwts[base + k]; }
                        }
                        while (w_kept + 1e-9f < target_w) {
                            int bk = -1;
                            for (k = 0; k < top_k; k++) {
                                if (!keep[k] && (bk < 0 || eng->h_rwts[base + k] > eng->h_rwts[base + bk])) bk = k;
                            }
                            if (bk < 0) break;
                            keep[bk] = 1;
                            w_kept += eng->h_rwts[base + bk];
                        }
                    }
                    for (k = 0; k < top_k; k++) {
                        d = base + k;
                        int eid = (int)eng->h_rids[d];
                        eng->h_disp_tok[d] = tok;
                        eng->h_tok_map[d] = d;
                        if (hit_slots[k] >= 0) {
                            eng->h_disp_slot[d] = hit_slots[k];
                            eng->h_disp_wt[d] = eng->h_rwts[d];
                            eng->stats.hot_cache_hits++;
                        } else {
                            eng->stats.hot_cache_misses++;
                            if (!keep[k] && miss_of_eid[eid] >= 0) { keep[k] = 1; w_kept += eng->h_rwts[d]; }
                            if (!keep[k]) {
                                eng->h_disp_slot[d] = 0;
                                eng->h_disp_wt[d] = 0.0f;
                            } else {
                                int mi = miss_of_eid[eid];
                                if (mi < 0) {
                                    mi = n_miss++;
                                    miss_of_eid[eid] = mi;
                                    miss_eids[mi] = eid;
                                }
                                eng->h_disp_slot[d] = -1 - mi;
                                eng->h_disp_wt[d] = eng->h_rwts[d];
                            }
                        }
                    }
                    if (w_kept > 1e-12f && w_kept < w_orig) {
                        float wsc = w_orig / w_kept;
                        for (k = 0; k < top_k; k++) eng->h_disp_wt[base + k] *= wsc;
                    }
                }
            }

        maya_pack_disp:
            {
                size_t db = (size_t)n_disp * sizeof(int32_t);
                memcpy(eng->h_disp_tok + n_disp, eng->h_disp_wt, db);
                memcpy(eng->h_disp_tok + 2 * n_disp, eng->h_disp_slot, db);
                memcpy(eng->h_disp_tok + 3 * n_disp, eng->h_tok_map, db);
                if (dsg_upload(eng->disp_tok_buf, 0, eng->h_disp_tok, 4u * db, eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
            }
            if (n_miss > 0) {
                size_t esz = gl->expert_stride_bytes;
                int use_pin = (!getenv("PSIONIC_NO_PIN_STAGE") && eng->pin_miss_w && !gl->has_cold2 &&
                               gl->expert_scale_stride == 0 && (size_t)n_miss * esz <= eng->h_miss_w_cap) ? 1 : 0;
                if (use_pin) {
                    int unp_mi[64], unp_slot_of_mi[64], n_unp = 0;
                    for (int mi = 0; mi < n_miss; mi++) {
                        int eid = miss_eids[mi];
                        if (gl->pin_cold_w && eid >= 0 && eid < 384 && gl->pin_cold_idx[eid] >= 0) {
                            unp_slot_of_mi[mi] = -1;
                        } else {
                            unp_slot_of_mi[mi] = n_unp;
                            unp_mi[n_unp++] = mi;
                        }
                    }
                    if (n_unp > 0) {
                        size_t cb_unit = 262144u, cpe = (esz + cb_unit - 1u) / cb_unit;
                        int tot_c = (int)((size_t)n_unp * cpe);
#if defined(_OPENMP)
                        #pragma omp parallel for schedule(static) num_threads(20)
#endif
                        for (int ci = 0; ci < tot_c; ci++) {
                            int ui = ci / (int)cpe, mi = unp_mi[ui];
                            size_t off = (size_t)(ci % (int)cpe) * cb_unit;
                            size_t nb = (off + cb_unit <= esz) ? cb_unit : (esz - off);
                            memcpy(eng->h_miss_w + (size_t)ui * esz + off, gl->host_experts_w + (size_t)miss_eids[mi] * esz + off, nb);
                        }
                    }
                    for (int mi = 0; mi < n_miss; mi++) {
                        int eid = miss_eids[mi];
                        const void *src_p = (unp_slot_of_mi[mi] < 0)
                            ? (const void *)(gl->pin_cold_w + (size_t)gl->pin_cold_idx[eid] * esz)
                            : (const void *)(eng->h_miss_w + (size_t)unp_slot_of_mi[mi] * esz);
                        st = dsg_upload(eng->miss_w_buf, (size_t)miss_dst[mi] * esz, src_p, esz, eng->stream);
                        if (st != DS_OK) return st;
                    }
                } else {
                    for (int mi = 0; mi < n_miss; mi++) {
                        int eid = miss_eids[mi];
                        st = dsg_upload(eng->miss_w_buf, (size_t)miss_dst[mi] * esz,
                                        gl->host_experts_w + (size_t)eid * esz, esz, eng->stream);
                        if (st != DS_OK) return st;
                        if (gl->expert_scale_stride > 0) {
                            st = dsg_upload(eng->miss_sc_buf, (size_t)miss_dst[mi] * gl->expert_scale_stride,
                                            gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                            gl->expert_scale_stride, eng->stream);
                            if (st != DS_OK) return st;
                        }
                    }
                }
            }
        }

        {
            int use_hit_graph = (allow_layer_graph && !gl->all_experts_in_vram && gl->expert_scale_stride == 0 &&
                                 n_miss == 0 && n_cpu_disp == 0 && exec_disp == n_disp &&
                                 active_off == 0 && n_sub >= 1 && n_sub <= DS_MAX_SPEC_TOK) ? 1 : 0;
            int cap_hit = 0;
            if (use_hit_graph) {
                if (eng->shared_deferred) {
                    eng->shared_deferred = 0;
                    st = dsg_stream_wait_event(eng->stream, eng->ev_shared_done);
                    if (st != DS_OK) return st;
                }
                if (gl->post_moe_hit_graphs[n_sub]) {
                    return dsg_graph_replay(gl->post_moe_hit_graphs[n_sub], eng->stream);
                }
                st = dsg_capture_begin(eng->stream);
                if (st != DS_OK) return st;
                cap_hit = 1;
            }
            int use_direct_vecs = (gl->all_experts_in_vram || gl->tp_ep_active) ? 1 : 0;
            int eff_inter = use_tp_mode ? gl->tp_inter : cfg->inter;
            size_t eff_estride = use_tp_mode ? gl->tp_expert_stride_bytes : gl->expert_stride_bytes;
            size_t eff_sstride = use_tp_mode ? gl->tp_expert_scale_stride : gl->expert_scale_stride;
            size_t eff_w3_bo = use_tp_mode ? gl->tp_w3_byte_off : gl->w3_byte_off;
            size_t eff_w3_so = use_tp_mode ? gl->tp_w3_scale_off : gl->w3_scale_off;
            size_t eff_w2_bo = use_tp_mode ? gl->tp_w2_byte_off : gl->w2_byte_off;
            size_t eff_w2_so = use_tp_mode ? gl->tp_w2_scale_off : gl->w2_scale_off;
            DsGpuBuf eff_vw = use_tp_mode ? gl->tp_vram_w : (use_ep_mode ? gl->ep_vram_w : gl->vram_experts_w);
            DsGpuBuf eff_vs = use_tp_mode ? gl->tp_vram_sc : (use_ep_mode ? gl->ep_vram_sc : gl->vram_experts_sc);
            int eff_slots = use_tp_mode ? n_exp : (use_ep_mode ? (gl->ep_end_eid - gl->ep_start_eid) : (gl->all_experts_in_vram ? n_exp : gl->vram_slots));
            int gu_div = 4;
            if (dsg_cuda_fast_tiling()) {
                if (gl->qtype_routed_gu == DS_QT_FP4_UE8M0) gu_div = ((dim & 511) == 0 && (eff_inter & 15) == 0) ? 16 : 8;
                else if ((gl->qtype_routed_gu == DS_QT_IQ3_S || gl->qtype_routed_gu == DS_QT_IQ2_S) && (dim & 255) == 0) gu_div = 8;
            }
            int64_t inter_groups = (eff_inter + gu_div - 1) / gu_div;
            int64_t items_gu = (int64_t)exec_disp * inter_groups;
            int64_t part_cnt = (int64_t)(cfg->max_chunk * top_k + 1) * dim;
            int64_t vram_w_u16 = (gl->has_vram_w || gl->tp_ep_active) ? (int64_t)((size_t)eff_slots * eff_estride / 2u) : 1;
            int64_t vram_sc_u8 = ((gl->has_vram_sc || gl->tp_ep_active) && eff_sstride > 0) ? (int64_t)((size_t)eff_slots * eff_sstride) : 1;
            int64_t miss_w_u16 = (eng->max_miss_w_bytes >= 2u) ? (int64_t)(eng->max_miss_w_bytes / 2u) : 1;
            int64_t miss_sc_u8 = (n_miss > 0 && eff_sstride > 0) ? (int64_t)((size_t)n_miss * eff_sstride) : 1;
            DsGpuBuf gu_xin = eng->norm_buf;
            if (ds_matrix_needs_act_fp8(gl->qtype_routed_gu)) {
                if (eng->fused_k[0]) {
                    gu_xin = eng->norm_q_buf;
                } else {
                    int64_t qblks = (int64_t)n_sub * (int64_t)(dim / 32);
                    st = ds_launch_quantize_act_fp8(eng, qblks, eng->norm_buf, 0, (int64_t)n_sub * dim);
                    if (st != DS_OK) return st;
                    gu_xin = eng->act_q_buf;
                }
            }
            if (exec_disp > 0) {
                size_t pk_b = use_direct_vecs ? 0u : ((size_t)n_disp * sizeof(int32_t));
                DsGpuArg args[19];
                args[0]  = dsg_arg_int(exec_disp);
                args[1]  = dsg_arg_int(dim);
                args[2]  = dsg_arg_int(eff_inter);
                args[3]  = dsg_arg_int(gl->qtype_routed_gu | (gl->has_cold2 ? 256 : 0));
                args[4]  = dsg_arg_f32(cfg->swiglu_clamp);
                args[5]  = dsg_arg_view(eng->disp_tok_buf, 0, exec_disp);
                args[6]  = dsg_arg_view(use_direct_vecs ? eng->disp_wt_buf : eng->disp_tok_buf, pk_b, exec_disp);
                args[7]  = dsg_arg_view(use_direct_vecs ? eng->disp_slot_buf : eng->disp_tok_buf, 2u * pk_b, exec_disp);
                args[8]  = dsg_arg_view(eff_vw, 0, vram_w_u16);
                args[9]  = dsg_arg_view(eff_vs, 0, vram_sc_u8);
                args[10] = dsg_arg_view(eng->miss_w_buf, 0, miss_w_u16);
                args[11] = dsg_arg_view(eng->miss_sc_buf, 0, miss_sc_u8);
                args[12] = dsg_arg_view(eng->grids_buf, 0, 4384);
                args[13] = dsg_arg_int((int64_t)eff_estride);
                args[14] = dsg_arg_int((int64_t)eff_sstride);
                args[15] = dsg_arg_int((int64_t)eff_w3_bo);
                args[16] = dsg_arg_int((int64_t)eff_w3_so);
                args[17] = dsg_arg_view(gu_xin, 0, (int64_t)n_sub * dim);
                args[18] = dsg_arg_view(eng->moe_act_buf, 0, (int64_t)exec_disp * eff_inter);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_GU_SWIGLU], items_gu,
                                G_DSK_THREADS[DSK_MOE_GU_SWIGLU], args, 19);
                if (st != DS_OK) return st;
            }
            if (exec_disp > 0) {
                DsGpuBuf dn_xin = eng->moe_act_buf;
                int dn_div = 4;
                if (dsg_cuda_fast_tiling()) {
                    if (gl->qtype_routed_dn == DS_QT_FP4_UE8M0) dn_div = ((eff_inter & 255) == 0 && (dim & 63) == 0) ? 64 : 16;
                    else if ((gl->qtype_routed_dn == DS_QT_IQ3_S || gl->qtype_routed_dn == DS_QT_IQ2_S) && (eff_inter & 255) == 0) dn_div = 16;
                }
                int64_t dim_groups = (dim + dn_div - 1) / dn_div;
                int64_t items_dn = (int64_t)exec_disp * dim_groups;
                DsGpuArg dargs[16];
                if (ds_matrix_needs_act_fp8(gl->qtype_routed_dn)) {
                    int64_t qblks = (int64_t)exec_disp * (int64_t)(eff_inter / 32);
                    st = ds_launch_quantize_act_fp8(eng, qblks, eng->moe_act_buf, 0, (int64_t)exec_disp * eff_inter);
                    if (st != DS_OK) return st;
                    dn_xin = eng->act_q_buf;
                }
                dargs[0]  = dsg_arg_int(exec_disp);
                dargs[1]  = dsg_arg_int(dim);
                dargs[2]  = dsg_arg_int(eff_inter);
                dargs[3]  = dsg_arg_int(gl->qtype_routed_dn | (gl->has_cold2 ? 256 : 0));
                dargs[4]  = dsg_arg_view(use_direct_vecs ? eng->disp_slot_buf : eng->disp_tok_buf,
                                         use_direct_vecs ? 0u : (2u * (size_t)n_disp * sizeof(int32_t)), exec_disp);
                dargs[5]  = dsg_arg_view(eff_vw, 0, vram_w_u16);
                dargs[6]  = dsg_arg_view(eff_vs, 0, vram_sc_u8);
                dargs[7]  = dsg_arg_view(eng->miss_w_buf, 0, miss_w_u16);
                dargs[8]  = dsg_arg_view(eng->miss_sc_buf, 0, miss_sc_u8);
                dargs[9]  = dsg_arg_view(eng->grids_buf, 0, 4384);
                dargs[10] = dsg_arg_int((int64_t)eff_estride);
                dargs[11] = dsg_arg_int((int64_t)eff_sstride);
                dargs[12] = dsg_arg_int((int64_t)eff_w2_bo);
                dargs[13] = dsg_arg_int((int64_t)eff_w2_so);
                dargs[14] = dsg_arg_view(dn_xin, 0, (int64_t)exec_disp * eff_inter);
                dargs[15] = dsg_arg_view(eng->moe_part_buf, 0, (int64_t)exec_disp * dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_DOWN_PROJ], items_dn,
                                G_DSK_THREADS[DSK_MOE_DOWN_PROJ], dargs, 16);
                if (st != DS_OK) return st;
            }
            if (n_cpu_disp > 0) {
                ds_cpu_moe_run_iq(
                    gl->host_experts_w, gl->expert_stride_bytes, gl->w2_byte_off,
                    gl->qtype_routed_gu, gl->qtype_routed_dn,
                    eng->iq3s_grid, eng->iq2s_grid, dim, cfg->inter, cfg->swiglu_clamp, n_sub,
                    eng->h_cpu_norm, n_cpu_disp, cpu_eid, cpu_tok, cpu_wt,
                    eng->h_cpu_act, eng->h_cpu_part
                );
                st = dsg_upload(eng->moe_part_buf, (size_t)exec_disp * (size_t)dim * sizeof(float),
                                eng->h_cpu_part, (size_t)n_cpu_disp * (size_t)dim * sizeof(float), eng->stream);
                if (st != DS_OK) return st;
            }
            if (eng->shared_deferred) {
                eng->shared_deferred = 0;
                st = dsg_stream_wait_event(eng->stream, eng->ev_shared_done);
                if (st != DS_OK) return st;
            }
            if (gl->tp_ep_active && eng->moe_rank > 0) {
                st = dsg_zero_buf(eng->shared_out_buf, (size_t)n_sub * (size_t)dim * sizeof(float), eng->stream);
                if (st != DS_OK) return st;
            }
            if (eng->fused_k[6]) {
                DsGpuArg mfa[10];
                mfa[0] = dsg_arg_int(n_sub); mfa[1] = dsg_arg_int(dim); mfa[2] = dsg_arg_int(top_k);
                mfa[3] = dsg_arg_view(use_direct_vecs ? eng->tok_map_buf : eng->disp_tok_buf,
                                      use_direct_vecs ? 0u : (3u * (size_t)n_disp * sizeof(int32_t)), n_disp);
                mfa[4] = dsg_arg_view(eng->moe_part_buf, 0, part_cnt);
                mfa[5] = dsg_arg_view(eng->shared_out_buf, 0, (int64_t)n_sub * dim);
                mfa[6] = dsg_arg_view(x_in, x_off, x_cnt);
                mfa[7] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
                mfa[8] = dsg_arg_view(c_out, c_off, c_cnt);
                mfa[9] = dsg_arg_view(x_out, x_off, x_cnt);
                st = dsg_launch(eng->stream, eng->fused_k[6], (int64_t)n_sub * ((dim + 255) / 256), 256, mfa, 10);
                if (st != DS_OK || !cap_hit) return st;
                st = dsg_capture_end(eng->stream, &gl->post_moe_hit_graphs[n_sub]);
                return (st == DS_OK) ? dsg_graph_replay(gl->post_moe_hit_graphs[n_sub], eng->stream) : st;
            }
            {
                DsGpuArg cargs[7];
                cargs[0] = dsg_arg_int(n_sub);
                cargs[1] = dsg_arg_int(dim);
                cargs[2] = dsg_arg_int(top_k);
                cargs[3] = dsg_arg_view(use_direct_vecs ? eng->tok_map_buf : eng->disp_tok_buf,
                                        use_direct_vecs ? 0u : (3u * (size_t)n_disp * sizeof(int32_t)), n_disp);
                cargs[4] = dsg_arg_view(eng->moe_part_buf, 0, part_cnt);
                cargs[5] = dsg_arg_view(eng->shared_out_buf, 0, (int64_t)n_sub * dim);
                cargs[6] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_COMBINE], n_sub,
                                G_DSK_THREADS[DSK_MOE_COMBINE], cargs, 7);
                if (st != DS_OK) return st;
            }
            if (cap_hit) {
                DsGpuArg fargs[6];
                fargs[0] = dsg_arg_int(dim);
                fargs[1] = dsg_arg_view(x_in, x_off, x_cnt);
                fargs[2] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
                fargs[3] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
                fargs[4] = dsg_arg_view(c_out, c_off, c_cnt);
                fargs[5] = dsg_arg_view(x_out, x_off, x_cnt);
                st = dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], n_sub,
                                G_DSK_THREADS[DSK_HC_FINISH], fargs, 6);
                if (st != DS_OK) return st;
                st = dsg_capture_end(eng->stream, &gl->post_moe_hit_graphs[n_sub]);
                if (st != DS_OK) return st;
                return dsg_graph_replay(gl->post_moe_hit_graphs[n_sub], eng->stream);
            }
        }
    }

    {
        DsGpuArg args[6];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_in, x_off, x_cnt);
        args[2] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
        args[3] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        args[4] = dsg_arg_view(c_out, c_off, c_cnt);
        args[5] = dsg_arg_view(x_out, x_off, x_cnt);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], n_sub,
                        G_DSK_THREADS[DSK_HC_FINISH], args, 6);
        if (st != DS_OK) return st;
    }
    return DS_OK;
}


static DsStatus ds_run_ffn_sublayer(
    DsEngine *eng,
    DsGpuLayer *gl,
    int global_l,
    int active_off,
    int n_sub,
    DsGpuBuf x_in, DsGpuBuf c_in,
    DsGpuBuf x_out, DsGpuBuf c_out,
    int *used_decode_ids, int *n_used_decode
) {
    DsStatus st = ds_run_ffn_prefix(eng, gl, active_off, n_sub, x_in, c_in);
    if (st != DS_OK) return st;
    return ds_run_ffn_tail(eng, gl, global_l, active_off, n_sub, 0, x_in, x_out, c_out, used_decode_ids, n_used_decode);
}

/* Executes one layer `l` on `n_sub` active tokens starting at `pos_base` (`active_off` inside chunk). */
static DsStatus ds_run_layer_span_ex(
    DsEngine *eng,
    int l,
    const int32_t *chunk_tokens,
    int chunk_start_pos,
    const int32_t *all_prompt_tokens,
    int active_off,
    int n_sub,
    DsGpuBuf x_cur, DsGpuBuf c_cur,
    DsGpuBuf x_tmp, DsGpuBuf c_tmp,
    int *used_decode_ids, int *n_used_decode,
    int engram_preuploaded,
    int use_graph_pos,
    int allow_layer_graph
) {
    const DsModelConfig *cfg = &eng->cfg;
    DsGpuLayer *gl = &eng->layers[l];
    int dim = cfg->dim;
    int pos_base = chunk_start_pos + active_off;
    int pos_arg = use_graph_pos ? -1 : pos_base;
    size_t x_off = (size_t)active_off * 4u * (size_t)dim * sizeof(float);
    size_t c_off = (size_t)active_off * 4u * sizeof(float);
    int64_t x_cnt = (int64_t)n_sub * 4 * dim;
    int64_t c_cnt = (int64_t)n_sub * 4;
    int cap_pre_moe = 0;
    DsStatus st;

    if (gl->has_engram && !engram_preuploaded) {
        st = ds_upload_engram_packet_for_layer(eng, l, chunk_tokens, chunk_start_pos, all_prompt_tokens, active_off, n_sub);
        if (st != DS_OK) return st;
    }

    if (allow_layer_graph && active_off == 0 && n_sub >= 1 && n_sub <= DS_MAX_SPEC_TOK) {
        if (gl->pre_moe_graphs[n_sub]) {
            st = dsg_graph_replay(gl->pre_moe_graphs[n_sub], eng->stream);
            if (st != DS_OK) return st;
            eng->shared_deferred = ds_can_defer_shared_ffn(eng, gl);
            st = ds_run_ffn_tail(eng, gl, l, active_off, n_sub, 1, x_tmp, x_cur, c_cur, used_decode_ids, n_used_decode);
            if (st != DS_OK) return st;
            eng->stats.executed_layer_tokens += (uint64_t)n_sub;
            return DS_OK;
        }
        st = dsg_capture_begin(eng->stream);
        if (st != DS_OK) return st;
        cap_pre_moe = 1;
    }

    /* 1. Optional Host-Mmap 24-Row Engram Gather + Decode + Signed-Sqrt 4-Stream Gate! */
    if (gl->has_engram) {
        size_t row_b = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
        size_t slot_off = ds_engram_slot_off(eng, l);
        {
            int64_t total_rows = (int64_t)n_sub * 24;
            DsGpuArg args[5];
            args[0] = dsg_arg_int(total_rows);
            args[1] = dsg_arg_int(cfg->engram_qtype);
            args[2] = dsg_arg_view(eng->engram_pkt_buf, slot_off, (int64_t)((size_t)n_sub * 24u * row_b));
            args[3] = dsg_arg_view(eng->grids_buf, 0, 4384);
            args[4] = dsg_arg_view(eng->engram_rows_f32_buf, 0, total_rows * 256);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ENGRAM_DECODE_ROWS], total_rows,
                            G_DSK_THREADS[DSK_ENGRAM_DECODE_ROWS], args, 5);
            if (st != DS_OK) return st;
        }
        st = ds_launch_matvec(eng, &gl->engram_wkv, 5 * dim, 6144, n_sub,
                              eng->engram_rows_f32_buf, 0, eng->engram_kv_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg args[5];
            args[0] = dsg_arg_int(dim);
            args[1] = dsg_arg_view(eng->engram_kv_buf, 0, (int64_t)n_sub * 5 * dim);
            args[2] = dsg_arg_view(gl->engram_q, 0, 4 * dim);
            args[3] = dsg_arg_view(gl->engram_k, 0, 4 * dim);
            args[4] = dsg_arg_view(x_cur, x_off, x_cnt);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ENGRAM_GATE_ADD], n_sub,
                            G_DSK_THREADS[DSK_ENGRAM_GATE_ADD], args, 5);
            if (st != DS_OK) return st;
        }
    }

    /* 1b. Capture DSpark target taps at layers 37, 38, 39 BEFORE attention! */
    if (eng->dspark.active && l >= 37 && l <= 39) {
        DsGpuArg targs[5];
        targs[0] = dsg_arg_int(n_sub);
        targs[1] = dsg_arg_int(dim);
        targs[2] = dsg_arg_int(l - 37);
        targs[3] = dsg_arg_view(x_cur, x_off, x_cnt);
        targs[4] = dsg_arg_view(eng->dspark.taps_bf16, 0, (int64_t)n_sub * 3 * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_CAPTURE_DSPARK_TAP], n_sub,
                        G_DSK_THREADS[DSK_CAPTURE_DSPARK_TAP], targs, 5);
        if (st != DS_OK) return st;
    }

    /* 2. Attention Sinkhorn-20 `hc_prepare` + BF16 RMSNorm (+ FP8 norm_q_buf). */
    int attn_norm_q_ready = 0;
    if (eng->fused_k[0]) {
        attn_norm_q_ready = (ds_matrix_needs_act_fp8(gl->wq_a.qtype) || ds_matrix_needs_act_fp8(gl->wkv.qtype) ||
                             ds_matrix_needs_act_fp8(gl->wq.qtype)) ? 1 : 0;
        DsGpuArg args[12];
        args[0]  = dsg_arg_int(dim);
        args[1]  = dsg_arg_int(attn_norm_q_ready);
        args[2]  = dsg_arg_view(x_cur, x_off, x_cnt);
        args[3]  = dsg_arg_view(c_cur, c_off, c_cnt);
        args[4]  = dsg_arg_view(gl->hc_attn_fn, 0, 24 * 4 * dim);
        args[5]  = dsg_arg_view(gl->hc_attn_scale, 0, 3);
        args[6]  = dsg_arg_view(gl->hc_attn_base, 0, 24);
        args[7]  = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[8]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        args[9]  = dsg_arg_view(gl->attn_norm, 0, dim);
        args[10] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        args[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)n_sub * dim);
        if (n_sub <= 8 && dim >= 512 && (dim & 15) == 0) {
            args[0] = dsg_arg_int(((int64_t)n_sub << 16) | dim);
            args[1] = dsg_arg_int(2);
            st = dsg_launch(eng->stream, eng->fused_k[0], 128, 256, args, 12);
            if (st != DS_OK) return st;
            args[0] = dsg_arg_int(dim);
            args[1] = dsg_arg_int(4 | attn_norm_q_ready);
        }
        st = dsg_launch(eng->stream, eng->fused_k[0], n_sub, 256, args, 12);
        if (st != DS_OK) return st;
    } else {
        DsGpuArg args[8];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_cur, x_off, x_cnt);
        args[2] = dsg_arg_view(c_cur, c_off, c_cnt);
        args[3] = dsg_arg_view(gl->hc_attn_fn, 0, 24 * 4 * dim);
        args[4] = dsg_arg_view(gl->hc_attn_scale, 0, 3);
        args[5] = dsg_arg_view(gl->hc_attn_base, 0, 24);
        args[6] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[7] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_PREPARE], n_sub,
                        G_DSK_THREADS[DSK_HC_PREPARE], args, 8);
        if (st != DS_OK) return st;
        {
            DsGpuArg n_a[4];
            n_a[0] = dsg_arg_int(dim);
            n_a[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
            n_a[2] = dsg_arg_view(gl->attn_norm, 0, dim);
            n_a[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], n_a, 4);
            if (st != DS_OK) return st;
        }
    }

    /* 3. MLA Q/KV Projections (supporting both unsplit 1017 and LoRA+Norm 1214) + RoPE + Stage. */
    int qrn_q_ready = 0;
    if (cfg->q_lora_rank > 0 && cfg->has_kv_norm && eng->fused_k[2] && eng->fused_k[3]) {
        DsGpuBuf x_wqa = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->wq_a.qtype)) ? eng->norm_q_buf : eng->norm_buf;
        DsGpuBuf x_wkv = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->wkv.qtype)) ? eng->norm_q_buf : eng->norm_buf;
        st = ds_launch_multi_matvec2(eng, &gl->wq_a, cfg->q_lora_rank, x_wqa, eng->q_lora_buf,
                                     &gl->wkv, cfg->head_dim, x_wkv, eng->ckv_in_buf, dim, n_sub);
        if (st != DS_OK) return st;
        qrn_q_ready = ds_matrix_needs_act_fp8(gl->wq_b.qtype) ? 1 : 0;
        {
            DsGpuArg qka[10];
            qka[0] = dsg_arg_int(cfg->q_lora_rank); qka[1] = dsg_arg_int(cfg->head_dim);
            qka[2] = dsg_arg_int(qrn_q_ready);
            qka[3] = dsg_arg_view(eng->q_lora_buf, 0, (int64_t)n_sub * cfg->q_lora_rank);
            qka[4] = dsg_arg_view(gl->q_norm, 0, cfg->q_lora_rank);
            qka[5] = dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)n_sub * cfg->q_lora_rank);
            qka[6] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_sub * cfg->q_lora_rank);
            qka[7] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            qka[8] = dsg_arg_view(gl->kv_norm, 0, cfg->head_dim);
            qka[9] = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            st = dsg_launch(eng->stream, eng->fused_k[2], n_sub, 256, qka, 10);
            if (st != DS_OK) return st;
        }
        st = ds_launch_matvec_ex(eng, &gl->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, n_sub,
                                 eng->q_lora_norm_buf, 0, eng->q_in_buf, 0, qrn_q_ready);
        if (st != DS_OK) return st;
    } else {
        if (cfg->q_lora_rank > 0) {
        st = ds_launch_matvec(eng, &gl->wq_a, cfg->q_lora_rank, dim, n_sub, eng->norm_buf, 0, eng->q_lora_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg qn[4];
            qn[0] = dsg_arg_int(cfg->q_lora_rank);
            qn[1] = dsg_arg_view(eng->q_lora_buf, 0, (int64_t)n_sub * cfg->q_lora_rank);
            qn[2] = dsg_arg_view(gl->q_norm, 0, cfg->q_lora_rank);
            qn[3] = dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)n_sub * cfg->q_lora_rank);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], qn, 4);
            if (st != DS_OK) return st;
        }
        st = ds_launch_matvec(eng, &gl->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, n_sub,
                              eng->q_lora_norm_buf, 0, eng->q_in_buf, 0);
        if (st != DS_OK) return st;
    } else {
        st = ds_launch_matvec(eng, &gl->wq, cfg->q_heads * cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->q_in_buf, 0);
        if (st != DS_OK) return st;
    }

    if (cfg->has_kv_norm) {
        st = ds_launch_matvec(eng, &gl->wkv, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->ckv_in_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg kvn[4];
            kvn[0] = dsg_arg_int(cfg->head_dim);
            kvn[1] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            kvn[2] = dsg_arg_view(gl->kv_norm, 0, cfg->head_dim);
            kvn[3] = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], kvn, 4);
            if (st != DS_OK) return st;
        }
        } else {
            st = ds_launch_matvec(eng, &gl->wkv, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->kv_in_buf, 0);
            if (st != DS_OK) return st;
        }
    }

    {
        DsGpuBuf layer_rope_buf = (cfg->ratios[l] > 0) ? eng->rope_comp_buf : eng->rope_win_buf;
        DsGpuArg args[12];
        args[0]  = dsg_arg_int(n_sub);
        args[1]  = dsg_arg_int(pos_arg);
        args[2]  = dsg_arg_int(cfg->q_heads);
        args[3]  = dsg_arg_int(cfg->head_dim);
        args[4]  = dsg_arg_int(cfg->rope_dim);
        args[5]  = dsg_arg_view(layer_rope_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
        args[6]  = dsg_arg_view(eng->q_in_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim);
        args[7]  = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
        args[8]  = dsg_arg_view(eng->q_rot_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim);
        args[9]  = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
        args[10] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
        args[11] = dsg_arg_view(eng->step_pos_buf, 0, 4);
        int64_t rkv_items = (dsg_cuda_fast_tiling() && cfg->q_heads * cfg->head_dim >= 4096) ? ((int64_t)n_sub * 8) : (int64_t)n_sub;
        st = dsg_launch(eng->stream, eng->kernels[DSK_ROPE_KV_STAGE], rkv_items,
                        G_DSK_THREADS[DSK_ROPE_KV_STAGE], args, 12);
        if (st != DS_OK) return st;
    }

    /* 4. Optional Shared KV Compressor Owner (`kv_sources = {2, 8, 14, 20}`). */
    if (gl->is_kv_owner) {
        DsGpuKvOwner *ko = &eng->kv_owners[gl->kv_owner_slot];
        int ratio = cfg->ratios[l];
        if (ratio == 2 && eng->fused_k[3]) {
            DsGpuBuf x_ckv = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->comp_wkv.qtype)) ? eng->norm_q_buf : eng->norm_buf;
            DsGpuBuf x_cgt = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->comp_wgate.qtype)) ? eng->norm_q_buf : eng->norm_buf;
            st = ds_launch_multi_matvec2(eng, &gl->comp_wkv, cfg->head_dim, x_ckv, eng->ckv_in_buf,
                                         &gl->comp_wgate, cfg->head_dim, x_cgt, eng->cgate_in_buf, dim, n_sub);
            if (st != DS_OK) return st;
            if ((eng->spec_pending_pos >= 0 || use_graph_pos) && n_sub <= DS_MAX_SPEC_TOK) {
                size_t cb = (size_t)n_sub * (size_t)cfg->head_dim * sizeof(float);
                size_t doff = (size_t)gl->kv_owner_slot * DS_MAX_SPEC_TOK * (size_t)cfg->head_dim * sizeof(float);
                if (dsg_copy_d2d(eng->spec_ckv_buf, doff, eng->ckv_in_buf, 0, cb, eng->stream) != DS_OK ||
                    dsg_copy_d2d(eng->spec_cgate_buf, doff, eng->cgate_in_buf, 0, cb, eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
            }
        } else {
            st = ds_launch_matvec(eng, &gl->comp_wkv, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->ckv_in_buf, 0);
            if (st != DS_OK) return st;
            if (ratio == 2) {
                st = ds_launch_matvec_ex(eng, &gl->comp_wgate, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->cgate_in_buf, 0,
                                         ds_matrix_needs_act_fp8(gl->comp_wkv.qtype));
                if (st != DS_OK) return st;
                if ((eng->spec_pending_pos >= 0 || use_graph_pos) && n_sub <= DS_MAX_SPEC_TOK) {
                    size_t cb = (size_t)n_sub * (size_t)cfg->head_dim * sizeof(float);
                    size_t doff = (size_t)gl->kv_owner_slot * DS_MAX_SPEC_TOK * (size_t)cfg->head_dim * sizeof(float);
                    if (dsg_copy_d2d(eng->spec_ckv_buf, doff, eng->ckv_in_buf, 0, cb, eng->stream) != DS_OK ||
                        dsg_copy_d2d(eng->spec_cgate_buf, doff, eng->cgate_in_buf, 0, cb, eng->stream) != DS_OK) {
                        return DS_ERR_DEVICE;
                    }
                }
            }
        }
        {
            DsGpuArg args[20];
            args[0]  = dsg_arg_int(n_sub);
            args[1]  = dsg_arg_int(pos_arg);
            args[2]  = dsg_arg_int(ratio);
            args[3]  = dsg_arg_int(cfg->head_dim);
            args[4]  = dsg_arg_int(cfg->rope_dim);
            args[5]  = dsg_arg_int(cfg->idx_dim);
            args[6]  = dsg_arg_int(ko->comp_cap);
            args[7]  = dsg_arg_view(eng->rope_comp_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
            args[8]  = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[9]  = dsg_arg_view(eng->cgate_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[10] = dsg_arg_view(gl->comp_norm, 0, cfg->head_dim);
            args[11] = dsg_arg_view(gl->idx_knorm, 0, cfg->idx_dim);
            args[12] = dsg_arg_view(gl->idx_wk, 0, (int64_t)cfg->idx_dim * cfg->head_dim);
            args[13] = dsg_arg_view(ko->old_kv, 0, cfg->head_dim);
            args[14] = dsg_arg_view(ko->old_gate, 0, cfg->head_dim);
            args[15] = dsg_arg_view(ko->comp_data, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 2));
            args[16] = dsg_arg_view(ko->comp_scales, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 16));
            args[17] = dsg_arg_view(ko->key_data, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 2));
            args[18] = dsg_arg_view(ko->key_scales, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 32));
            args[19] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_POOL_CHUNK], n_sub,
                            G_DSK_THREADS[DSK_COMPRESSOR_POOL_CHUNK], args, 20);
            if (st != DS_OK) return st;
        }
        if (ratio == 2) {
            DsGpuArg args[9];
            args[0] = dsg_arg_int(n_sub);
            args[1] = dsg_arg_int(pos_arg);
            args[2] = dsg_arg_int(ratio);
            args[3] = dsg_arg_int(cfg->head_dim);
            args[4] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[5] = dsg_arg_view(eng->cgate_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[6] = dsg_arg_view(ko->old_kv, 0, cfg->head_dim);
            args[7] = dsg_arg_view(ko->old_gate, 0, cfg->head_dim);
            args[8] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_SAVE_CARRY], 1,
                            G_DSK_THREADS[DSK_COMPRESSOR_SAVE_CARRY], args, 9);
            if (st != DS_OK) return st;
        }
    }

    /* 5. Optional 2-Level FP4 32-Head Sparse Indexer + Layer-20 Candidate Mask + Top-K Selection. */
    {
        int ratio = cfg->ratios[l];
        int ko_idx = cfg->kv_owner_of_layer[l];
        DsGpuKvOwner *ko = (ratio > 0 && ko_idx >= 0) ? &eng->kv_owners[ko_idx] : &eng->kv_owners[0];
        DsGpuBuf picks_cur = eng->picks_buf;
        DsGpuBuf counts_cur = eng->counts_buf;
        size_t picks_off = 0u;
        size_t counts_off = 0u;
        if (cfg->use_shared_idx_owners && ratio > 0) {
            int io_slot = cfg->index_owner_of_layer[l];
            if (io_slot >= 0 && io_slot < DS_INDEX_OWNERS) {
                picks_cur = eng->idx_owners[io_slot].picks_buf;
                counts_cur = eng->idx_owners[io_slot].counts_buf;
                /* Offset when prompt-skip narrows active_off on a downstream consumer of an earlier owner (e.g. L21..23 reading L20). */
                if (!gl->has_indexer && active_off > 0 && cfg->index_sources[io_slot] <= cfg->candidate_source) {
                    picks_off = (size_t)active_off * (size_t)cfg->topk * sizeof(int32_t);
                    counts_off = (size_t)active_off * sizeof(int32_t);
                }
            }
        }
        if (ratio > 0 && gl->has_indexer) {
            int prod_cand = (l == cfg->candidate_source) ? 1 : 0;
            int use_cand = (l >= cfg->candidate_source) ? 1 : 0;
            size_t cand_off = (l > cfg->candidate_source) ? ((size_t)active_off * (size_t)ko->comp_cap) : 0u;
            int64_t n_blks = (ko->comp_cap + cfg->block_size - 1) / cfg->block_size;
            DsGpuBuf iwq_in = cfg->idx_uses_qrn ? eng->q_lora_norm_buf : eng->norm_buf;
            int iwq_cols = cfg->idx_uses_qrn ? cfg->q_lora_rank : dim;

            st = ds_launch_matvec_ex(eng, &gl->idx_wq, cfg->idx_heads * cfg->idx_dim, iwq_cols, n_sub, iwq_in, 0, eng->iq_buf, 0,
                                     cfg->idx_uses_qrn ? qrn_q_ready : 0);
            if (st != DS_OK) return st;
            st = ds_launch_matvec(eng, &gl->idx_ww, cfg->idx_heads, dim, n_sub, eng->norm_buf, 0, eng->iw_buf, 0);
            if (st != DS_OK) return st;
            {
                DsGpuArg args[14];
                args[0]  = dsg_arg_int(n_sub);
                args[1]  = dsg_arg_int(pos_arg);
                args[2]  = dsg_arg_int(ratio);
                args[3]  = dsg_arg_int(cfg->idx_heads);
                args[4]  = dsg_arg_int(cfg->idx_dim);
                args[5]  = dsg_arg_int(cfg->rope_dim);
                args[6]  = dsg_arg_int(ko->comp_cap);
                args[7]  = dsg_arg_view(eng->rope_comp_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
                args[8]  = dsg_arg_view(eng->iq_buf, 0, (int64_t)n_sub * cfg->idx_heads * cfg->idx_dim);
                args[9]  = dsg_arg_view(eng->iw_buf, 0, (int64_t)n_sub * cfg->idx_heads);
                args[10] = dsg_arg_view(ko->key_data, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 2));
                args[11] = dsg_arg_view(ko->key_scales, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 32));
                args[12] = dsg_arg_view(eng->scores_buf, 0, (int64_t)n_sub * ko->comp_cap);
                args[13] = dsg_arg_view(eng->step_pos_buf, 0, 4);
                if (!g_ds_1271_disable_grouped_idx && n_sub >= 2 && cfg->idx_heads <= 32 &&
                    cfg->idx_heads * cfg->idx_dim <= 4096 && (cfg->idx_dim & 31) == 0 && cfg->idx_dim <= 128 &&
                    (dsg_cuda_fast_tiling() || n_sub >= 128)) {
                    int64_t n_grp = ((int64_t)n_sub + 7) / 8;
                    int64_t chunks_per_grp = (n_grp <= 1) ? 128 : ((n_grp <= 2) ? 64 : 32);
                    int64_t idx_items = dsg_cuda_fast_tiling() ? (n_grp * chunks_per_grp) : n_grp;
                    st = dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE_GROUPED], idx_items,
                                    G_DSK_THREADS[DSK_INDEXER_SCORE_GROUPED], args, 14);
                } else {
                    int64_t idx_items = dsg_cuda_fast_tiling() ? ((int64_t)n_sub * 16) : (int64_t)n_sub;
                    st = dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], idx_items,
                                    G_DSK_THREADS[DSK_INDEXER_SCORE], args, 14);
                }
                if (st != DS_OK) return st;
            }
            {
                DsGpuArg args[16];
                args[0]  = dsg_arg_int(n_sub);
                args[1]  = dsg_arg_int(pos_arg);
                args[2]  = dsg_arg_int(ratio);
                args[3]  = dsg_arg_int(prod_cand);
                args[4]  = dsg_arg_int(use_cand);
                args[5]  = dsg_arg_int(ko->comp_cap);
                args[6]  = dsg_arg_int(cfg->block_size);
                args[7]  = dsg_arg_int(cfg->keep_blocks);
                args[8]  = dsg_arg_int(cfg->topk);
                args[9]  = dsg_arg_view(eng->scores_buf, 0, (int64_t)n_sub * ko->comp_cap);
                args[10] = dsg_arg_view(eng->cand_mask_buf, cand_off, (int64_t)n_sub * ko->comp_cap);
                args[11] = dsg_arg_view(eng->block_work_buf, 0, (int64_t)n_sub * n_blks);
                args[12] = dsg_arg_view(eng->heap_work_buf, 0, (int64_t)n_sub * 2048);
                args[13] = dsg_arg_view(picks_cur, 0, (int64_t)n_sub * cfg->topk);
                args[14] = dsg_arg_view(counts_cur, 0, n_sub);
                args[15] = dsg_arg_view(eng->step_pos_buf, 0, 4);
                st = dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SELECT], n_sub,
                                G_DSK_THREADS[DSK_INDEXER_SELECT], args, 16);
                if (st != DS_OK) return st;
            }
        }

        /* 6. MLA + `attn_sink` + FP8 Window + FP4 Sparse Compressed KV + Inverse RoPE + Ring Commit. */
        {
            DsGpuBuf attn_rope_buf = (ratio > 0) ? eng->rope_comp_buf : eng->rope_win_buf;
            int max_attend = cfg->win_cap + cfg->topk;
            int64_t items = (int64_t)n_sub * cfg->q_heads;
            DsGpuArg args[23];
            args[0]  = dsg_arg_int(n_sub);
            args[1]  = dsg_arg_int(pos_arg);
            args[2]  = dsg_arg_int(ratio);
            args[3]  = dsg_arg_int(cfg->q_heads);
            args[4]  = dsg_arg_int(cfg->head_dim);
            args[5]  = dsg_arg_int(cfg->rope_dim);
            args[6]  = dsg_arg_int(cfg->win_cap);
            args[7]  = dsg_arg_int(max_attend);
            args[8]  = dsg_arg_int(cfg->topk);
            args[9]  = dsg_arg_view(attn_rope_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
            args[10] = dsg_arg_view(eng->q_rot_buf, 0, items * cfg->head_dim);
            args[11] = dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim);
            args[12] = dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32));
            args[13] = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[14] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
            args[15] = dsg_arg_view(ko->comp_data, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 2));
            args[16] = dsg_arg_view(ko->comp_scales, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 16));
            args[17] = dsg_arg_view(picks_cur, picks_off, (int64_t)n_sub * cfg->topk);
            args[18] = dsg_arg_view(counts_cur, counts_off, n_sub);
            args[19] = dsg_arg_view(gl->attn_sink, 0, cfg->q_heads);
            args[20] = dsg_arg_view(eng->attn_scores_work_buf, 0, items * max_attend);
            args[21] = dsg_arg_view(eng->attn_out_buf, 0, items * cfg->head_dim);
            args[22] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_MLA_SPARSE_ATTEND_UNROT], items,
                            G_DSK_THREADS[DSK_MLA_SPARSE_ATTEND_UNROT], args, 23);
            if (st != DS_OK) return st;
        }
        int woa_q_ready = 0;
        {
            int n_commit = n_sub < cfg->win_cap ? n_sub : cfg->win_cap;
            int commit_start = n_sub - n_commit;
            if (eng->fused_k[7] && cfg->o_groups > 0) {
                int in_str = cfg->q_heads * cfg->head_dim;
                int64_t qblks = ds_matrix_needs_act_fp8(gl->wo_a.qtype) ? ((int64_t)n_sub * (int64_t)(in_str / 32)) : 0;
                int64_t qctas = (qblks + 7) / 8;
                DsGpuArg cqa[13];
                cqa[0] = dsg_arg_int(n_commit); cqa[1] = dsg_arg_int(commit_start);
                cqa[2] = dsg_arg_int(pos_arg);  cqa[3] = dsg_arg_int(cfg->head_dim);
                cqa[4] = dsg_arg_int(cfg->win_cap); cqa[5] = dsg_arg_int(qblks);
                cqa[6] = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
                cqa[7] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
                cqa[8] = dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim);
                cqa[9] = dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32));
                cqa[10] = dsg_arg_view(eng->step_pos_buf, 0, 4);
                cqa[11] = dsg_arg_view(eng->attn_out_buf, 0, (int64_t)n_sub * in_str);
                cqa[12] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_sub * in_str);
                st = dsg_launch(eng->stream, eng->fused_k[7], n_commit + qctas, 256, cqa, 13);
                if (st != DS_OK) return st;
                woa_q_ready = (qblks > 0) ? 1 : 0;
            } else {
                DsGpuArg args[10];
                args[0] = dsg_arg_int(n_commit);
                args[1] = dsg_arg_int(commit_start);
                args[2] = dsg_arg_int(pos_arg);
                args[3] = dsg_arg_int(cfg->head_dim);
                args[4] = dsg_arg_int(cfg->win_cap);
                args[5] = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
                args[6] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
                args[7] = dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim);
                args[8] = dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32));
                args[9] = dsg_arg_view(eng->step_pos_buf, 0, 4);
                st = dsg_launch(eng->stream, eng->kernels[DSK_KV_COMMIT_RING], n_commit,
                                G_DSK_THREADS[DSK_KV_COMMIT_RING], args, 10);
                if (st != DS_OK) return st;
            }
        }

    /* 7. Output Projection (`wo_a -> wo_b` in 1214, or `wo` in 1017) + Attention `hc_finish` (`x_cur -> x_tmp`). */
    if (cfg->o_groups > 0) {
        int g_dim = (cfg->q_heads * cfg->head_dim) / cfg->o_groups;
        int o_mid = cfg->o_groups * cfg->o_lora_rank;
        st = ds_launch_grouped_wo_a_ex(eng, &gl->wo_a, cfg->o_groups, cfg->o_lora_rank, g_dim, n_sub,
                                        eng->attn_out_buf, eng->wo_mid_buf, woa_q_ready);
        if (st != DS_OK) return st;
        st = ds_launch_matvec(eng, &gl->wo_b, dim, o_mid, n_sub, eng->wo_mid_buf, 0, eng->branch_buf, 0);
        if (st != DS_OK) return st;
    } else {
        st = ds_launch_matvec(eng, &gl->wo, dim, cfg->q_heads * cfg->head_dim, n_sub, eng->attn_out_buf, 0, eng->branch_buf, 0);
        if (st != DS_OK) return st;
    }
    }
    if (eng->fused_k[1]) {
        int want_fq = (ds_matrix_needs_act_fp8(gl->shared_w1.qtype) ||
                       (gl->has_moe && ds_matrix_needs_act_fp8(gl->qtype_routed_gu))) ? 1 : 0;
        DsGpuArg fpa[15];
        fpa[0]  = dsg_arg_int(dim); fpa[1] = dsg_arg_int(want_fq);
        fpa[2]  = dsg_arg_view(x_cur, x_off, x_cnt);
        fpa[3]  = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
        fpa[4]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        fpa[5]  = dsg_arg_view(c_tmp, c_off, c_cnt);
        fpa[6]  = dsg_arg_view(x_tmp, x_off, x_cnt);
        fpa[7]  = dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim);
        fpa[8]  = dsg_arg_view(gl->hc_ffn_scale, 0, 3);
        fpa[9]  = dsg_arg_view(gl->hc_ffn_base, 0, 24);
        fpa[10] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        fpa[11] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        fpa[12] = dsg_arg_view(gl->ffn_norm, 0, dim);
        fpa[13] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        fpa[14] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)n_sub * dim);
        if (eng->fused_k[0] && n_sub <= 8 && dim >= 512 && (dim & 15) == 0) {
            fpa[1] = dsg_arg_int(2);
            st = dsg_launch(eng->stream, eng->fused_k[1], (int64_t)n_sub * ((dim + 255) / 256), 256, fpa, 15);
            if (st != DS_OK) return st;
            DsGpuArg ha[12];
            ha[0]  = dsg_arg_int(((int64_t)n_sub << 16) | dim); ha[1] = dsg_arg_int(2);
            ha[2]  = dsg_arg_view(x_tmp, x_off, x_cnt);
            ha[3]  = dsg_arg_view(c_tmp, c_off, c_cnt);
            ha[4]  = dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim);
            ha[5]  = dsg_arg_view(gl->hc_ffn_scale, 0, 3);
            ha[6]  = dsg_arg_view(gl->hc_ffn_base, 0, 24);
            ha[7]  = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
            ha[8]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
            ha[9]  = dsg_arg_view(gl->ffn_norm, 0, dim);
            ha[10] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
            ha[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)n_sub * dim);
            st = dsg_launch(eng->stream, eng->fused_k[0], 128, 256, ha, 12);
            if (st != DS_OK) return st;
            ha[0] = dsg_arg_int(dim); ha[1] = dsg_arg_int(4 | want_fq);
            st = dsg_launch(eng->stream, eng->fused_k[0], n_sub, 256, ha, 12);
        } else {
            st = dsg_launch(eng->stream, eng->fused_k[1], n_sub, 256, fpa, 15);
        }
        if (st != DS_OK) return st;
        eng->ffn_prep_done = 1;
    } else {
        DsGpuArg args[6];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_cur, x_off, x_cnt);
        args[2] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
        args[3] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        args[4] = dsg_arg_view(c_tmp, c_off, c_cnt);
        args[5] = dsg_arg_view(x_tmp, x_off, x_cnt);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], n_sub,
                        G_DSK_THREADS[DSK_HC_FINISH], args, 6);
        if (st != DS_OK) return st;
    }

    /* 8–11. FFN Sinkhorn-20 + Shared SwiGLU + Routed MoE + `hc_finish` (`x_tmp -> x_cur`). */
    st = ds_run_ffn_prefix(eng, gl, active_off, n_sub, x_tmp, c_tmp);
    if (st != DS_OK) return st;
    if (cap_pre_moe) {
        st = dsg_capture_end(eng->stream, &gl->pre_moe_graphs[n_sub]);
        if (st != DS_OK) return st;
        st = dsg_graph_replay(gl->pre_moe_graphs[n_sub], eng->stream);
        if (st != DS_OK) return st;
    }
    st = ds_run_ffn_tail(eng, gl, l, active_off, n_sub, allow_layer_graph, x_tmp, x_cur, c_cur, used_decode_ids, n_used_decode);
    if (st != DS_OK) return st;

    eng->stats.executed_layer_tokens += (uint64_t)n_sub;
    return DS_OK;
}

static DsStatus ds_run_layer_span(
    DsEngine *eng,
    int l,
    const int32_t *chunk_tokens,
    int chunk_start_pos,
    const int32_t *all_prompt_tokens,
    int active_off,
    int n_sub,
    DsGpuBuf x_cur, DsGpuBuf c_cur,
    DsGpuBuf x_tmp, DsGpuBuf c_tmp,
    int *used_decode_ids, int *n_used_decode
) {
    return ds_run_layer_span_ex(
        eng, l, chunk_tokens, chunk_start_pos, all_prompt_tokens, active_off, n_sub,
        x_cur, c_cur, x_tmp, c_tmp, used_decode_ids, n_used_decode, 0, 0, 0
    );
}

static DsStatus ds_run_layers_fast(
    DsEngine *eng,
    const int32_t *token_ids,
    int start_pos,
    int n_tokens,
    int *used_decode_ids,
    int *n_used_decode
) {
    const DsModelConfig *cfg = &eng->cfg;
    int engram_cnt = 0;
    for (int el = eng->layer_start; el < eng->layer_end; el++) {
        if (eng->layers[el].has_engram) engram_cnt++;
    }
    int can_graph = (dsg_supports_graph_capture() && eng->all_layers_vram && engram_cnt <= 4 &&
                     n_tokens >= 1 && n_tokens <= DS_MAX_SPEC_TOK) ? 1 : 0;
    int l;
    DsStatus st;

    if (can_graph) {
        eng->h_step_pos[0] = (int32_t)start_pos;
        st = dsg_upload(eng->step_pos_buf, 0, eng->h_step_pos, sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;
        for (l = eng->layer_start; l < eng->layer_end; l++) {
            if (eng->layers[l].has_engram) {
                st = ds_upload_engram_packet_for_layer(eng, l, token_ids, start_pos, NULL, 0, n_tokens);
                eng->layers[l].override_engram_rows24 = NULL;
                if (st != DS_OK) return st;
            }
        }
        if (eng->all_layers_vram) {
            if (eng->stage_graphs[n_tokens]) {
                st = dsg_graph_replay(eng->stage_graphs[n_tokens], eng->stream);
                if (st != DS_OK) return st;
                eng->stats.executed_layer_tokens += (uint64_t)eng->active_layers * (uint64_t)n_tokens;
                eng->stats.hot_cache_hits += (uint64_t)eng->moe_layers_count * (uint64_t)(n_tokens * cfg->top_k);
                return DS_OK;
            }
            st = dsg_capture_begin(eng->stream);
            if (st != DS_OK) return st;
            for (l = eng->layer_start; l < eng->layer_end; l++) {
                st = ds_run_layer_span_ex(
                    eng, l, token_ids, start_pos, NULL, 0, n_tokens,
                    eng->x_hc_a, eng->carry_a, eng->x_hc_b, eng->carry_b,
                    NULL, NULL, 1, 1, 0
                );
                if (st != DS_OK) return st;
            }
            st = dsg_capture_end(eng->stream, &eng->stage_graphs[n_tokens]);
            if (st != DS_OK) return st;
            return dsg_graph_replay(eng->stage_graphs[n_tokens], eng->stream);
        }
        for (l = eng->layer_start; l < eng->layer_end; l++) {
            st = ds_run_layer_span_ex(
                eng, l, token_ids, start_pos, NULL, 0, n_tokens,
                eng->x_hc_a, eng->carry_a, eng->x_hc_b, eng->carry_b,
                used_decode_ids, n_used_decode, 1, 1, 1
            );
            eng->layers[l].override_engram_rows24 = NULL;
            if (st != DS_OK) return st;
        }
        return DS_OK;
    }

#if defined(__linux__)
    if (n_tokens <= 64) {
        size_t row_b = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
        int32_t adv_rows[64 * 24];
        for (l = eng->layer_start; l < eng->layer_end; l++) {
            DsGpuLayer *egl = &eng->layers[l];
            if (!egl->has_engram || !egl->host_engram_table || egl->override_engram_rows24) continue;
            ds_compute_engram_rows24_span(eng, token_ids, start_pos, NULL, 0, n_tokens, egl->engram_slot_pair, egl->engram_rows, adv_rows);
            for (int ri = 0; ri < n_tokens * 24; ri++) {
                uintptr_t ra = (uintptr_t)(egl->host_engram_table + (size_t)adv_rows[ri] * row_b) & ~(uintptr_t)4095u;
                (void)madvise((void *)ra, 8192u, MADV_WILLNEED);
            }
        }
    }
#endif
    for (l = eng->layer_start; l < eng->layer_end; l++) {
        st = ds_run_layer_span_ex(
            eng, l, token_ids, start_pos, NULL, 0, n_tokens,
            eng->x_hc_a, eng->carry_a, eng->x_hc_b, eng->carry_b,
            used_decode_ids, n_used_decode, 0, 0, 0
        );
        eng->layers[l].override_engram_rows24 = NULL;
        if (st != DS_OK) return st;
    }
    return DS_OK;
}


static DsStatus ds_readout_slot(
    DsEngine *eng, int tok_slot, DsGpuBuf x_cur, DsGpuBuf c_cur, float *out_logits
) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    size_t x_off = (size_t)tok_slot * 4u * (size_t)dim * sizeof(float);
    size_t c_off = (size_t)tok_slot * 4u * sizeof(float);
    DsStatus st;
    {
        DsGpuArg args[4];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_cur, x_off, 4 * dim);
        args[2] = dsg_arg_view(c_cur, c_off, 4);
        args[3] = dsg_arg_view(eng->readout_buf, 0, dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_COLLAPSE], 1,
                        G_DSK_THREADS[DSK_HC_COLLAPSE], args, 4);
        if (st != DS_OK) return st;
    }
    {
        DsGpuArg args[4];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(eng->readout_buf, 0, dim);
        args[2] = dsg_arg_view(eng->final_norm, 0, dim);
        args[3] = dsg_arg_view(eng->norm_buf, 0, dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], 1,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], args, 4);
        if (st != DS_OK) return st;
    }
    st = ds_launch_matvec(eng, &eng->lm_head, cfg->vocab, dim, 1, eng->norm_buf, 0, eng->logits_buf, 0);
    if (st != DS_OK) return st;
    st = dsg_download(out_logits, eng->logits_buf, 0, (size_t)cfg->vocab * sizeof(float), eng->stream);
    if (st != DS_OK) return st;
    return dsg_sync(eng->stream);
}


static DsStatus ds_dspark_seed_taps_span(DsEngine *eng, int pos_start, int n_active, int save_final_tap) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    int n_seed = save_final_tap ? (n_active - 1) : n_active;
    int li;
    DsStatus st;
    if (!eng->dspark.active || n_active <= 0) return DS_OK;

    if (n_seed > 0) {
        int64_t tot_el = (int64_t)n_seed * 3 * dim;
        {
            DsGpuArg bargs[3];
            bargs[0] = dsg_arg_int(tot_el);
            bargs[1] = dsg_arg_view(eng->dspark.taps_bf16, 0, tot_el);
            bargs[2] = dsg_arg_view(eng->dspark.taps_f32, 0, tot_el);
            st = dsg_launch(eng->stream, eng->kernels[DSK_BF16_TO_F32_VEC], (tot_el + 255) / 256,
                            G_DSK_THREADS[DSK_BF16_TO_F32_VEC], bargs, 3);
            if (st != DS_OK) return st;
        }
        st = ds_launch_matvec(eng, &eng->dspark.main_proj, dim, 3 * dim, n_seed,
                              eng->dspark.taps_f32, 0, eng->sub_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg nargs[4];
            nargs[0] = dsg_arg_int(dim);
            nargs[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_seed * dim);
            nargs[2] = dsg_arg_view(eng->dspark.main_norm, 0, dim);
            nargs[3] = dsg_arg_view(eng->dspark.main_x_buf, 0, (int64_t)n_seed * dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_seed,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4);
            if (st != DS_OK) return st;
        }
        for (li = 0; li < DS_DSPARK_LAYERS; li++) {
            DsGpuLayer *ml = &eng->dspark.layers[li];
            size_t woff = (size_t)li * (size_t)cfg->win_cap * (size_t)cfg->head_dim * sizeof(uint16_t);
            st = ds_launch_matvec(eng, &ml->wkv, cfg->head_dim, dim, n_seed,
                                  eng->dspark.main_x_buf, 0, eng->ckv_in_buf, 0);
            if (st != DS_OK) return st;
            if (cfg->has_kv_norm) {
                DsGpuArg kvn[4];
                kvn[0] = dsg_arg_int(cfg->head_dim);
                kvn[1] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_seed * cfg->head_dim);
                kvn[2] = dsg_arg_view(ml->kv_norm, 0, cfg->head_dim);
                kvn[3] = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_seed * cfg->head_dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_seed,
                                G_DSK_THREADS[DSK_RMSNORM_BF16], kvn, 4);
                if (st != DS_OK) return st;
            }
            {
                DsGpuBuf src_kv = cfg->has_kv_norm ? eng->kv_in_buf : eng->ckv_in_buf;
                DsGpuArg sargs[9];
                sargs[0] = dsg_arg_int(n_seed);
                sargs[1] = dsg_arg_int(1);
                sargs[2] = dsg_arg_int(pos_start);
                sargs[3] = dsg_arg_int(cfg->win_cap);
                sargs[4] = dsg_arg_int(cfg->head_dim);
                sargs[5] = dsg_arg_int(cfg->rope_dim);
                sargs[6] = dsg_arg_view(eng->rope_win_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
                sargs[7] = dsg_arg_view(src_kv, 0, (int64_t)n_seed * cfg->head_dim);
                sargs[8] = dsg_arg_view(eng->dspark.mtp_win_kv, woff, (int64_t)cfg->win_cap * cfg->head_dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_DSPARK_KV_SEED], n_seed,
                                G_DSK_THREADS[DSK_DSPARK_KV_SEED], sargs, 9);
                if (st != DS_OK) return st;
            }
        }
    }

    if (save_final_tap) {
        size_t tap_b = 3u * (size_t)dim * sizeof(uint16_t);
        size_t src_off = (size_t)(n_active - 1) * tap_b;
        if (dsg_copy_d2d(eng->dspark.last_taps_bf16, 0, eng->dspark.taps_bf16, src_off, tap_b, eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
    }
    return DS_OK;
}


static void ds_promote_hot_slots_now(DsEngine *eng) {
    const DsModelConfig *cfg = &eng->cfg;
    if (cfg->vram_slots_per_layer <= 0 || cfg->vram_slots_per_layer >= cfg->n_experts ||
        eng->hot_cfg.frozen || eng->hot_head.busy) {
        return;
    }
    {
        int64_t slot_stride = eng->hot_cfg.slots > 0 ? eng->hot_cfg.slots : cfg->vram_slots_per_layer;
        int64_t total_exp = (int64_t)eng->active_layers * cfg->n_experts;
        int64_t total_slots = (int64_t)eng->active_layers * slot_stride;
        coax_t_DcState st_coax;
        coax_v_s64 v_prop = { eng->hot_work_s, total_slots };
        coax_v_t_DcMove v_mv = { eng->hot_moves, total_slots };
        coax_v_s64 v_sw = { eng->hot_work_h, total_slots };
        coax_v_t_DcMove v_mw = { eng->hot_moves_w, total_slots };
        coax_t_DcPlan pl;
        st_coax.head = eng->hot_head;
        st_coax.heat.data = eng->hot_heat;
        st_coax.heat.count = total_exp;
        st_coax.slots.data = eng->hot_slots;
        st_coax.slots.count = total_slots;
        pl = dc_plan(eng->hot_cfg, st_coax, v_prop, v_mv, v_sw, v_mw, 0);
        if (pl.status == COAX_DsStatus_ok && pl.ticket.count > 0) {
            int64_t m;
            for (m = 0; m < pl.ticket.count; m++) {
                int64_t slot_g = eng->hot_moves[m].slot;
                int64_t key = eng->hot_moves[m].key;
                int local_l = (int)(slot_g / slot_stride);
                int ml = eng->layer_start + local_l;
                int ms = (int)(slot_g % slot_stride);
                if (key < 0) continue;
                int eid = (int)(key % cfg->n_experts);
                DsGpuLayer *gl = &eng->layers[ml];
                if (ms < gl->vram_slots && eid >= 0 && eid < cfg->n_experts && gl->has_moe && gl->has_vram_w && gl->vram_slot_eids[ms] != eid) {
                    (void)dsg_upload(gl->vram_experts_w, (size_t)ms * gl->expert_stride_bytes,
                                     gl->host_experts_w + (size_t)eid * gl->expert_stride_bytes,
                                     gl->expert_stride_bytes, eng->stream);
                    if (gl->has_vram_sc && gl->expert_scale_stride > 0) {
                        (void)dsg_upload(gl->vram_experts_sc, (size_t)ms * gl->expert_scale_stride,
                                         gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                         gl->expert_scale_stride, eng->stream);
                    }
                    gl->vram_slot_eids[ms] = eid;
                }
            }
            memcpy(eng->hot_slots, eng->hot_work_s, (size_t)total_slots * sizeof(int64_t));
            eng->hot_head.revision += 1;
        }
    }
}

static void ds_advance_engram_history(DsEngine *eng, const int32_t *token_ids, int n_tokens) {
    int i;
    for (i = 0; i < n_tokens; i++) {
        eng->last_tok[2] = eng->last_tok[1];
        eng->last_tok[1] = eng->last_tok[0];
        eng->last_tok[0] = (int)token_ids[i];
    }
    eng->seq_len += n_tokens;
    if (eng->seq_len > eng->max_seq_touched) eng->max_seq_touched = eng->seq_len;
}

DsStatus ds_engine_prefill(
    DsEngine *eng,
    const int32_t *token_ids,
    int n_tokens,
    int enable_prompt_skip,
    float *out_last_logits
) {
    const DsModelConfig *cfg;
    coax_t_DqSkipPlan skip_plan;
    int use_skip = 0;
    int c_off_tok = 0;
    int last_chunk_len = 1;
    int i;
    DsStatus st;

    if (!eng || !token_ids || n_tokens < 1 || !out_last_logits) return DS_ERR_ARG;
    if (eng->cfg.role == DS_ROLE_PREFILL_L20 || eng->cfg.role == DS_ROLE_PP_STAGE) {
        ds_set_err("role %s cannot call colocated ds_engine_prefill", ds_role_name(eng->cfg.role));
        return DS_ERR_ADMIT;
    }
    cfg = &eng->cfg;
    if (eng->seq_len + n_tokens > cfg->max_seq) {
        ds_set_err("sequence length %d + %d exceeds max_seq %d", eng->seq_len, n_tokens, cfg->max_seq);
        return DS_ERR_ARG;
    }
    for (i = 0; i < n_tokens; i++) {
        if (token_ids[i] < 0 || token_ids[i] >= cfg->vocab) {
            ds_set_err("token_id[%d]=%d out of vocab [0..%d)", i, (int)token_ids[i], cfg->vocab);
            return DS_ERR_ARG;
        }
    }

    memset(&skip_plan, 0, sizeof(skip_plan));
    if (enable_prompt_skip && eng->seq_len == 0) {
        coax_t_DvConfig dv_cfg;
        int k;
        memset(&dv_cfg, 0, sizeof(dv_cfg));
        dv_cfg.layers = cfg->layers;
        dv_cfg.window = cfg->win_cap;
        for (k = 0; k < DS_KV_OWNERS; k++) dv_cfg.kv_sources.e[k] = cfg->kv_sources[k];
        dv_cfg.candidate_source = cfg->candidate_source;
        for (k = 0; k < cfg->layers; k++) dv_cfg.ratios.e[k] = cfg->ratios[k];
        skip_plan = dq_prompt_skip_plan(dv_cfg, n_tokens, cfg->max_chunk);
        if (skip_plan.status == COAX_DqStatus_ok) {
            use_skip = skip_plan.skip_active ? 1 : 0;
            eng->stats.last_prompt_skip_active = use_skip;
            eng->stats.last_tail_start = (int)skip_plan.tail_start;
            eng->stats.skipped_layer_tokens += (uint64_t)skip_plan.skipped_layer_tokens;
        }
    } else {
        eng->stats.last_prompt_skip_active = 0;
        eng->stats.last_tail_start = 0;
    }

    while (c_off_tok < n_tokens) {
        int c_len = n_tokens - c_off_tok;
        int start_pos = eng->seq_len;
        int tail_active_off = 0, tail_active_len = 0;
        int l;
        if (c_len > cfg->max_chunk) c_len = cfg->max_chunk;
        last_chunk_len = c_len;
        if (c_off_tok > 0 && eng->pin_engram_pkt) {
            st = dsg_sync(eng->stream);
            if (st != DS_OK) return st;
        }

        st = dsg_upload(eng->tok_ids_buf, 0, token_ids + c_off_tok, (size_t)c_len * sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;

        /* Embed chunk + initialize 4-stream HC carry `[1, 0, 0, 0]`. */
        {
            DsGpuArg args[8];
            args[0] = dsg_arg_int(c_len);
            args[1] = dsg_arg_int(cfg->dim);
            args[2] = dsg_arg_int(eng->embed.qtype);
            args[3] = dsg_arg_view(eng->tok_ids_buf, 0, c_len);
            args[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
            args[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
            args[6] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)c_len * 4 * cfg->dim);
            args[7] = dsg_arg_view(eng->carry_a, 0, (int64_t)c_len * 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], c_len,
                            G_DSK_THREADS[DSK_EMBED_HC_INIT], args, 8);
            if (st != DS_OK) return st;
        }

        for (l = 0; l < cfg->layers; l++) {
            int active_off = 0;
            int active_len = c_len;
            if (use_skip) {
                coax_t_DqChunkSpan sp = dq_layer_chunk_span(skip_plan, l, c_off_tok, c_len);
                if (sp.status != COAX_DqStatus_ok) {
                    ds_set_err("dq_layer_chunk_span failed status=%u", (unsigned)sp.status);
                    return DS_ERR_ADMIT;
                }
                if (sp.skip_entire_chunk) continue;
                active_off = (int)sp.active_offset;
                active_len = (int)sp.active_len;
            }
            if (l == 39) {
                tail_active_off = active_off;
                tail_active_len = active_len;
            }
            st = ds_run_layer_span(
                eng, l,
                token_ids + c_off_tok,
                start_pos,
                (use_skip || c_off_tok > 0) && (start_pos == c_off_tok) ? token_ids : NULL,
                active_off, active_len,
                eng->x_hc_a, eng->carry_a,
                eng->x_hc_b, eng->carry_b,
                NULL, NULL
            );
            if (st != DS_OK) return st;
        }

        if (eng->dspark.active && tail_active_len > 0) {
            int is_final = (c_off_tok + c_len >= n_tokens) ? 1 : 0;
            st = ds_dspark_seed_taps_span(eng, start_pos + tail_active_off, tail_active_len, is_final);
            if (st != DS_OK) return st;
        }

        ds_advance_engram_history(eng, token_ids + c_off_tok, c_len);
        c_off_tok += c_len;
    }

    /* Promote prompt-warmed experts into VRAM slots before decode starts! */
    if (cfg->use_shared_idx_owners && !getenv("DS_NO_PREFILL_PROMOTE")) {
        ds_promote_hot_slots_now(eng);
    }

    eng->stats.prefill_tokens_total += (uint64_t)n_tokens;
    return ds_readout_slot(eng, last_chunk_len - 1, eng->x_hc_a, eng->carry_a, out_last_logits);
}

DsStatus ds_engine_decode_step(
    DsEngine *eng,
    int32_t token_id,
    float *out_logits
) {
    const DsModelConfig *cfg;
    int used_ids[DS_MAX_LAYERS * 8];
    int n_used = 0;
    int start_pos;
    DsStatus st;

    if (!eng || !out_logits) return DS_ERR_ARG;
    if (eng->cfg.role == DS_ROLE_PREFILL_L20 || eng->cfg.role == DS_ROLE_PP_STAGE) {
        ds_set_err("role %s cannot execute colocated decode_step", ds_role_name(eng->cfg.role));
        return DS_ERR_ADMIT;
    }
    cfg = &eng->cfg;
    if (eng->seq_len + 1 > cfg->max_seq || token_id < 0 || token_id >= cfg->vocab) {
        ds_set_err("decode step invalid seq_len=%d or token_id=%d", eng->seq_len, (int)token_id);
        return DS_ERR_ARG;
    }
    start_pos = eng->seq_len;

    /* Begin Ch 96 hot-cache decode epoch (`dc_begin`) when hot cache is active (`slots < n_experts`). */
    if (cfg->vram_slots_per_layer < cfg->n_experts) {
        coax_t_DcState st_coax;
        coax_t_DcResult br;
        st_coax.head = eng->hot_head;
        st_coax.heat.data = eng->hot_heat;
        st_coax.heat.count = (int64_t)eng->active_layers * cfg->n_experts;
        st_coax.slots.data = eng->hot_slots;
        st_coax.slots.count = (int64_t)eng->active_layers * cfg->vram_slots_per_layer;
        br = dc_begin(eng->hot_cfg, st_coax);
        if (br.status == COAX_DsStatus_ok) {
            eng->hot_head = br.head;
        }
    }

    st = dsg_upload(eng->tok_ids_buf, 0, &token_id, sizeof(int32_t), eng->stream);
    if (st != DS_OK) return st;
    {
        DsGpuArg args[8];
        args[0] = dsg_arg_int(1);
        args[1] = dsg_arg_int(cfg->dim);
        args[2] = dsg_arg_int(eng->embed.qtype);
        args[3] = dsg_arg_view(eng->tok_ids_buf, 0, 1);
        args[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
        args[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
        args[6] = dsg_arg_view(eng->x_hc_a, 0, 4 * cfg->dim);
        args[7] = dsg_arg_view(eng->carry_a, 0, 4);
        st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], 1,
                        G_DSK_THREADS[DSK_EMBED_HC_INIT], args, 8);
        if (st != DS_OK) return st;
    }

    /* Seed mtp_win_kv at start_pos - 1 with previous step's last_taps_bf16 before overwriting taps_bf16! */
    if (eng->dspark.active && start_pos > 0) {
        size_t tap_b = 3u * (size_t)cfg->dim * sizeof(uint16_t);
        if (dsg_copy_d2d(eng->dspark.taps_bf16, 0, eng->dspark.last_taps_bf16, 0, tap_b, eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
        st = ds_dspark_seed_taps_span(eng, start_pos - 1, 1, 0);
        if (st != DS_OK) return st;
    }

    st = ds_run_layers_fast(
        eng, &token_id, start_pos, 1,
        eng->hot_head.busy ? used_ids : NULL,
        eng->hot_head.busy ? &n_used : NULL
    );
    if (st != DS_OK) return st;

    if (eng->dspark.active) {
        st = ds_dspark_seed_taps_span(eng, start_pos, 1, 1);
        if (st != DS_OK) return st;
    }

    /* Commit Ch 96 heat update (`dc_finish`) + background hot-slot promotion (`dc_plan`). */
    if (eng->hot_head.busy) {
        int64_t used64[DS_MAX_LAYERS * 8];
        int64_t total_exp = (int64_t)eng->active_layers * cfg->n_experts;
        int64_t total_slots = (int64_t)eng->active_layers * cfg->vram_slots_per_layer;
        coax_t_DcState st_coax;
        coax_v_s64 v_used = { used64, n_used };
        coax_v_s64 v_out = { eng->hot_heat, total_exp };
        coax_v_s64 v_stg = { eng->hot_work_h, total_exp };
        coax_t_DcResult fr;
        int k;
        for (k = 0; k < n_used; k++) used64[k] = (int64_t)used_ids[k];
        st_coax.head = eng->hot_head;
        st_coax.heat = v_out;
        st_coax.slots.data = eng->hot_slots;
        st_coax.slots.count = total_slots;
        fr = dc_finish(eng->hot_cfg, st_coax, v_used, v_out, v_stg, 0);
        if (fr.status == COAX_DsStatus_ok) {
            eng->hot_head = fr.head;
            ds_promote_hot_slots_now(eng);
        }
    }

    ds_advance_engram_history(eng, &token_id, 1);
    return ds_readout_slot(eng, 0, eng->x_hc_a, eng->carry_a, out_logits);
}

/* ---- 4-Slot LRU Prefix Cache Snapshot Save/Restore ---- */

DsStatus ds_snapshot_create(const DsEngine *eng, DsSnapshot **out_snap) {
    DsSnapshot *s;
    const DsModelConfig *c;
    size_t comp_d_tot = 0, comp_s_tot = 0, key_d_tot = 0, key_s_tot = 0;
    int ow;
    if (!eng || !out_snap) return DS_ERR_ARG;
    c = &eng->cfg;
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        size_t cc = (size_t)eng->kv_owners[ow].comp_cap;
        comp_d_tot += cc * (size_t)(c->head_dim / 2);
        comp_s_tot += cc * (size_t)(c->head_dim / 16);
        key_d_tot  += cc * (size_t)(c->idx_dim / 2);
        key_s_tot  += cc * (size_t)(c->idx_dim / 32);
    }
    s = (DsSnapshot *)calloc(1, sizeof(*s));
    if (!s) return DS_ERR_MEMORY;
    s->win_data_all   = (uint8_t *)malloc((size_t)eng->active_layers * (size_t)c->win_cap * (size_t)c->head_dim);
    s->win_scales_all = (uint8_t *)malloc((size_t)eng->active_layers * (size_t)c->win_cap * (size_t)(c->head_dim / 32));
    s->old_kv_all     = (float *)malloc((size_t)DS_KV_OWNERS * (size_t)c->head_dim * sizeof(float));
    s->old_gate_all   = (float *)malloc((size_t)DS_KV_OWNERS * (size_t)c->head_dim * sizeof(float));
    s->comp_data_all  = (uint8_t *)malloc(comp_d_tot);
    s->comp_scales_all= (uint8_t *)malloc(comp_s_tot);
    s->key_data_all   = (uint8_t *)malloc(key_d_tot);
    s->key_scales_all = (uint8_t *)malloc(key_s_tot);
    if (eng->dspark.active) {
        s->mtp_win_kv_all = (uint16_t *)malloc((size_t)DS_DSPARK_LAYERS * (size_t)c->win_cap * (size_t)c->head_dim * sizeof(uint16_t));
        s->last_taps_bf16 = (uint16_t *)malloc(3u * (size_t)c->dim * sizeof(uint16_t));
        if (!s->mtp_win_kv_all || !s->last_taps_bf16) {
            ds_snapshot_free(s);
            return DS_ERR_MEMORY;
        }
    }
    if (!s->win_data_all || !s->win_scales_all || !s->old_kv_all || !s->old_gate_all ||
        !s->comp_data_all || !s->comp_scales_all || !s->key_data_all || !s->key_scales_all) {
        ds_snapshot_free(s);
        return DS_ERR_MEMORY;
    }
    *out_snap = s;
    return DS_OK;
}

void ds_snapshot_free(DsSnapshot *snap) {
    if (!snap) return;
    free(snap->win_data_all); free(snap->win_scales_all);
    free(snap->old_kv_all);   free(snap->old_gate_all);
    free(snap->comp_data_all);free(snap->comp_scales_all);
    free(snap->key_data_all); free(snap->key_scales_all);
    free(snap->mtp_win_kv_all); free(snap->last_taps_bf16);
    free(snap);
}

DsStatus ds_engine_save_snapshot(const DsEngine *eng, DsSnapshot *snap) {
    const DsModelConfig *c;
    size_t wd_one, ws_one;
    size_t cd_off = 0, cs_off = 0, kd_off = 0, ks_off = 0;
    int l, ow;
    if (!eng || !snap) return DS_ERR_ARG;
    c = &eng->cfg;
    snap->seq_len = eng->seq_len;
    snap->last_tok[0] = eng->last_tok[0];
    snap->last_tok[1] = eng->last_tok[1];
    snap->last_tok[2] = eng->last_tok[2];
    wd_one = (size_t)c->win_cap * (size_t)c->head_dim;
    ws_one = (size_t)c->win_cap * (size_t)(c->head_dim / 32);
    for (l = eng->layer_start; l < eng->layer_end; l++) {
        size_t ll = (size_t)(l - eng->layer_start);
        if (dsg_download(snap->win_data_all + ll * wd_one, eng->layers[l].win_data, 0, wd_one, eng->stream) != DS_OK ||
            dsg_download(snap->win_scales_all + ll * ws_one, eng->layers[l].win_scales, 0, ws_one, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        int rows_vis = (eng->kv_owners[ow].ratio > 0) ? (eng->seq_len / eng->kv_owners[ow].ratio + 1) : 1;
        size_t cc, cd_b, cs_b, kd_b, ks_b;
        if (rows_vis > eng->kv_owners[ow].comp_cap) rows_vis = eng->kv_owners[ow].comp_cap;
        cc = (size_t)(rows_vis > 0 ? rows_vis : 1);
        cd_b = cc * (size_t)(c->head_dim / 2);
        cs_b = cc * (size_t)(c->head_dim / 16);
        kd_b = cc * (size_t)(c->idx_dim / 2);
        ks_b = cc * (size_t)(c->idx_dim / 32);
        if (dsg_download(snap->old_kv_all + (size_t)ow * (size_t)c->head_dim, eng->kv_owners[ow].old_kv, 0, (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_download(snap->old_gate_all + (size_t)ow * (size_t)c->head_dim, eng->kv_owners[ow].old_gate, 0, (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_download(snap->comp_data_all + cd_off, eng->kv_owners[ow].comp_data, 0, cd_b, eng->stream) != DS_OK ||
            dsg_download(snap->comp_scales_all + cs_off, eng->kv_owners[ow].comp_scales, 0, cs_b, eng->stream) != DS_OK ||
            dsg_download(snap->key_data_all + kd_off, eng->kv_owners[ow].key_data, 0, kd_b, eng->stream) != DS_OK ||
            dsg_download(snap->key_scales_all + ks_off, eng->kv_owners[ow].key_scales, 0, ks_b, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
        cd_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->head_dim / 2);
        cs_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->head_dim / 16);
        kd_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->idx_dim / 2);
        ks_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->idx_dim / 32);
    }
    if (eng->dspark.active && snap->mtp_win_kv_all && snap->last_taps_bf16) {
        size_t m_b = (size_t)DS_DSPARK_LAYERS * (size_t)c->win_cap * (size_t)c->head_dim * sizeof(uint16_t);
        size_t t_b = 3u * (size_t)c->dim * sizeof(uint16_t);
        if (dsg_download(snap->mtp_win_kv_all, eng->dspark.mtp_win_kv, 0, m_b, eng->stream) != DS_OK ||
            dsg_download(snap->last_taps_bf16, eng->dspark.last_taps_bf16, 0, t_b, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
    }
    return dsg_sync(eng->stream);
}


DsStatus ds_engine_restore_snapshot(DsEngine *eng, const DsSnapshot *snap) {
    const DsModelConfig *c;
    size_t wd_one, ws_one;
    size_t cd_off = 0, cs_off = 0, kd_off = 0, ks_off = 0;
    int l, ow;
    if (!eng || !snap) return DS_ERR_ARG;
    c = &eng->cfg;
    eng->seq_len = snap->seq_len;
    if (eng->seq_len > eng->max_seq_touched) eng->max_seq_touched = eng->seq_len;
    eng->spec_pending_pos = -1;
    eng->spec_pending_ntok = 0;
    eng->last_tok[0] = snap->last_tok[0];
    eng->last_tok[1] = snap->last_tok[1];
    eng->last_tok[2] = snap->last_tok[2];
    wd_one = (size_t)c->win_cap * (size_t)c->head_dim;
    ws_one = (size_t)c->win_cap * (size_t)(c->head_dim / 32);
    for (l = eng->layer_start; l < eng->layer_end; l++) {
        size_t ll = (size_t)(l - eng->layer_start);
        if (dsg_upload(eng->layers[l].win_data, 0, snap->win_data_all + ll * wd_one, wd_one, eng->stream) != DS_OK ||
            dsg_upload(eng->layers[l].win_scales, 0, snap->win_scales_all + ll * ws_one, ws_one, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        int rows_vis = (eng->kv_owners[ow].ratio > 0) ? (eng->seq_len / eng->kv_owners[ow].ratio + 1) : 1;
        size_t cc, cd_b, cs_b, kd_b, ks_b;
        if (rows_vis > eng->kv_owners[ow].comp_cap) rows_vis = eng->kv_owners[ow].comp_cap;
        cc = (size_t)(rows_vis > 0 ? rows_vis : 1);
        cd_b = cc * (size_t)(c->head_dim / 2);
        cs_b = cc * (size_t)(c->head_dim / 16);
        kd_b = cc * (size_t)(c->idx_dim / 2);
        ks_b = cc * (size_t)(c->idx_dim / 32);
        if (dsg_upload(eng->kv_owners[ow].old_kv, 0, snap->old_kv_all + (size_t)ow * (size_t)c->head_dim, (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_upload(eng->kv_owners[ow].old_gate, 0, snap->old_gate_all + (size_t)ow * (size_t)c->head_dim, (size_t)c->head_dim * sizeof(float), eng->stream) != DS_OK ||
            dsg_upload(eng->kv_owners[ow].comp_data, 0, snap->comp_data_all + cd_off, cd_b, eng->stream) != DS_OK ||
            dsg_upload(eng->kv_owners[ow].comp_scales, 0, snap->comp_scales_all + cs_off, cs_b, eng->stream) != DS_OK ||
            dsg_upload(eng->kv_owners[ow].key_data, 0, snap->key_data_all + kd_off, kd_b, eng->stream) != DS_OK ||
            dsg_upload(eng->kv_owners[ow].key_scales, 0, snap->key_scales_all + ks_off, ks_b, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
        cd_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->head_dim / 2);
        cs_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->head_dim / 16);
        kd_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->idx_dim / 2);
        ks_off += (size_t)eng->kv_owners[ow].comp_cap * (size_t)(c->idx_dim / 32);
    }
    if (eng->dspark.active && snap->mtp_win_kv_all && snap->last_taps_bf16) {
        size_t m_b = (size_t)DS_DSPARK_LAYERS * (size_t)c->win_cap * (size_t)c->head_dim * sizeof(uint16_t);
        size_t t_b = 3u * (size_t)c->dim * sizeof(uint16_t);
        if (dsg_upload(eng->dspark.mtp_win_kv, 0, snap->mtp_win_kv_all, m_b, eng->stream) != DS_OK ||
            dsg_upload(eng->dspark.last_taps_bf16, 0, snap->last_taps_bf16, t_b, eng->stream) != DS_OK)
            return DS_ERR_DEVICE;
    }
    return dsg_sync(eng->stream);
}

/* ---- Asymmetric L0..20 (`dg-split-v2`) Prefix Handoff Pack & Receive (#1199) ---- */

static coax_t_DgV2Geom ds_make_v2_geom(const DsModelConfig *cfg, int dspark_layers) {
    coax_t_DgV2Geom g;
    memset(&g, 0, sizeof(g));
    g.total_layers = cfg->layers;
    g.prefill_layers = cfg->candidate_source + 1;
    g.dspark_layers = dspark_layers;
    g.win_cap = cfg->win_cap;
    g.head_dim = cfg->head_dim;
    g.idx_dim = cfg->idx_dim;
    g.vocab = cfg->vocab;
    return g;
}

size_t ds_engine_prefill_v2_wire_bytes(const DsEngine *eng, int n_tokens) {
    coax_t_DgV2Layout lay;
    if (!eng || n_tokens < 1) return 0u;
    lay = dg_v2_layout(ds_make_v2_geom(&eng->cfg, 0), (int64_t)n_tokens);
    return lay.ok ? (size_t)lay.total_bytes : 0u;
}

DsStatus ds_engine_prefill_pack_v2(
    DsEngine *eng,
    const int32_t *token_ids,
    int n_tokens,
    int dspark_layers,
    const uint64_t weights_sha256[4],
    uint64_t salt_id,
    uint64_t request_id,
    uint8_t *out_wire,
    size_t out_wire_cap,
    size_t *out_wire_len
) {
    const DsModelConfig *cfg;
    coax_t_DgV2Geom g;
    coax_t_DgV2Layout lay;
    coax_t_DgV2Expect expect;
    uint8_t *mla_buf = NULL, *carry_buf = NULL, *win_buf = NULL;
    int pref_layers, cutoff, c_off_tok = 0, i, l, ow;
    size_t m_off = 0, c_off = 0, w_off = 0, wd_one, ws_one;
    int64_t packed;
    DsStatus st;

    if (out_wire_len) *out_wire_len = 0u;
    if (!eng || !token_ids || !weights_sha256 || !out_wire || n_tokens < 1) return DS_ERR_ARG;
    cfg = &eng->cfg;
    if (cfg->role == DS_ROLE_DECODE) {
        ds_set_err("DS_ROLE_DECODE worker does not emit prefill_l20 wire snapshots");
        return DS_ERR_ADMIT;
    }
    if (n_tokens > cfg->max_seq) {
        ds_set_err("prompt length %d exceeds max_seq %d", n_tokens, cfg->max_seq);
        return DS_ERR_ARG;
    }
    for (i = 0; i < n_tokens; i++) {
        if (token_ids[i] < 0 || token_ids[i] >= cfg->vocab) {
            ds_set_err("token_id[%d]=%d out of vocab [0..%d)", i, (int)token_ids[i], cfg->vocab);
            return DS_ERR_ARG;
        }
    }

    g = ds_make_v2_geom(cfg, dspark_layers);
    lay = dg_v2_layout(g, (int64_t)n_tokens);
    if (!lay.ok) {
        ds_set_err("dg_v2_layout refused prompt_tokens=%d (suffix_tokens=%lld)",
                   n_tokens, (long long)dg_v2_suffix_tokens(g));
        return DS_ERR_ADMIT;
    }
    if (out_wire_cap < (size_t)lay.total_bytes) {
        ds_set_err("out_wire_cap %zu < required dg-split-v2 %lld bytes",
                   out_wire_cap, (long long)lay.total_bytes);
        return DS_ERR_ARG;
    }

    st = ds_engine_reset(eng);
    if (st != DS_OK) return st;

    pref_layers = (int)g.prefill_layers;
    cutoff = (int)lay.prefix_cutoff;
    while (c_off_tok < cutoff) {
        int c_len = cutoff - c_off_tok;
        int start_pos = eng->seq_len;
        if (c_len > cfg->max_chunk) c_len = cfg->max_chunk;

        st = dsg_upload(eng->tok_ids_buf, 0, token_ids + c_off_tok, (size_t)c_len * sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;
        {
            DsGpuArg args[8];
            args[0] = dsg_arg_int(c_len);
            args[1] = dsg_arg_int(cfg->dim);
            args[2] = dsg_arg_int(eng->embed.qtype);
            args[3] = dsg_arg_view(eng->tok_ids_buf, 0, c_len);
            args[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
            args[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
            args[6] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)c_len * 4 * cfg->dim);
            args[7] = dsg_arg_view(eng->carry_a, 0, (int64_t)c_len * 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], c_len,
                            G_DSK_THREADS[DSK_EMBED_HC_INIT], args, 8);
            if (st != DS_OK) return st;
        }
        for (l = 0; l < pref_layers; l++) {
            st = ds_run_layer_span(
                eng, l,
                token_ids + c_off_tok,
                start_pos,
                token_ids,
                0, c_len,
                eng->x_hc_a, eng->carry_a,
                eng->x_hc_b, eng->carry_b,
                NULL, NULL
            );
            if (st != DS_OK) return st;
        }
        ds_advance_engram_history(eng, token_ids + c_off_tok, c_len);
        c_off_tok += c_len;
    }
    eng->stats.prefill_tokens_total += (uint64_t)cutoff;
    eng->stats.last_prompt_skip_active = 1;
    eng->stats.last_tail_start = cutoff;
    eng->stats.skipped_layer_tokens += (uint64_t)(cfg->layers - pref_layers) * (uint64_t)cutoff;

    mla_buf = (uint8_t *)malloc(lay.mla_bytes > 0 ? (size_t)lay.mla_bytes : 1u);
    carry_buf = (uint8_t *)malloc((size_t)lay.carry_bytes);
    win_buf = (uint8_t *)malloc((size_t)lay.win_bytes);
    if (!mla_buf || !carry_buf || !win_buf) {
        free(mla_buf); free(carry_buf); free(win_buf);
        return DS_ERR_MEMORY;
    }

    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        size_t nf = (eng->kv_owners[ow].ratio == 2) ? (size_t)lay.frames_r2 : (size_t)lay.frames_r1;
        size_t cd_b = nf * (size_t)(cfg->head_dim / 2);
        size_t cs_b = nf * (size_t)(cfg->head_dim / 16);
        size_t kd_b = nf * (size_t)(cfg->idx_dim / 2);
        size_t ks_b = nf * (size_t)(cfg->idx_dim / 32);
        if (nf > 0) {
            if (dsg_download(mla_buf + m_off, eng->kv_owners[ow].comp_data, 0, cd_b, eng->stream) != DS_OK) goto dev_err;
            m_off += cd_b;
            if (dsg_download(mla_buf + m_off, eng->kv_owners[ow].comp_scales, 0, cs_b, eng->stream) != DS_OK) goto dev_err;
            m_off += cs_b;
            if (dsg_download(mla_buf + m_off, eng->kv_owners[ow].key_data, 0, kd_b, eng->stream) != DS_OK) goto dev_err;
            m_off += kd_b;
            if (dsg_download(mla_buf + m_off, eng->kv_owners[ow].key_scales, 0, ks_b, eng->stream) != DS_OK) goto dev_err;
            m_off += ks_b;
        }
        if (eng->kv_owners[ow].ratio == 2) {
            size_t vec_b = (size_t)cfg->head_dim * sizeof(float);
            if (dsg_download(carry_buf + c_off, eng->kv_owners[ow].old_kv, 0, vec_b, eng->stream) != DS_OK) goto dev_err;
            c_off += vec_b;
            if (dsg_download(carry_buf + c_off, eng->kv_owners[ow].old_gate, 0, vec_b, eng->stream) != DS_OK) goto dev_err;
            c_off += vec_b;
        }
    }

    wd_one = (size_t)cfg->win_cap * (size_t)cfg->head_dim;
    ws_one = (size_t)cfg->win_cap * (size_t)(cfg->head_dim / 32);
    for (l = 0; l < pref_layers; l++) {
        if (dsg_download(win_buf + w_off, eng->layers[l].win_data, 0, wd_one, eng->stream) != DS_OK) goto dev_err;
        w_off += wd_one;
        if (dsg_download(win_buf + w_off, eng->layers[l].win_scales, 0, ws_one, eng->stream) != DS_OK) goto dev_err;
        w_off += ws_one;
    }
    if (dsg_sync(eng->stream) != DS_OK) goto dev_err;

    memset(&expect, 0, sizeof(expect));
    expect.weights_sha256.e[0] = weights_sha256[0];
    expect.weights_sha256.e[1] = weights_sha256[1];
    expect.weights_sha256.e[2] = weights_sha256[2];
    expect.weights_sha256.e[3] = weights_sha256[3];
    expect.salt_id = salt_id;
    expect.request_id = request_id;
    expect.prompt_tokens = (int64_t)n_tokens;

    packed = dg_v2_pack(
        g, expect,
        (int64_t)eng->last_tok[0], (int64_t)eng->last_tok[1], (int64_t)eng->last_tok[2],
        (coax_v_u8){ mla_buf, (int64_t)lay.mla_bytes },
        (coax_v_u8){ carry_buf, (int64_t)lay.carry_bytes },
        (coax_v_u8){ win_buf, (int64_t)lay.win_bytes },
        (coax_v_s32){ (int32_t *)(uintptr_t)(token_ids + cutoff), (int64_t)lay.suffix_tokens },
        (coax_v_u8){ out_wire, (int64_t)out_wire_cap }
    );
    free(mla_buf); free(carry_buf); free(win_buf);
    if (packed < 0) {
        ds_set_err("dg_v2_pack refused snapshot");
        return DS_ERR_ADMIT;
    }
    if (out_wire_len) *out_wire_len = (size_t)packed;
    return DS_OK;

dev_err:
    free(mla_buf); free(carry_buf); free(win_buf);
    return DS_ERR_DEVICE;
}

DsStatus ds_engine_receive_prefill_v2(
    DsEngine *eng,
    int dspark_layers,
    const uint64_t weights_sha256[4],
    uint64_t salt_id,
    uint64_t request_id,
    int expected_prompt_tokens,
    const uint8_t *wire,
    size_t wire_len,
    float *out_last_logits
) {
    const DsModelConfig *cfg;
    coax_t_DgV2Geom g;
    coax_t_DgV2Layout lay;
    coax_t_DgV2Expect expect;
    coax_t_DgV2Received rec;
    uint8_t *mla_buf = NULL, *carry_buf = NULL, *win_buf = NULL;
    int32_t *suffix_ids = NULL;
    int32_t eg_ids[3] = { -1, -1, -1 };
    int pref_layers, l, ow;
    size_t m_off = 0, c_off = 0, w_off = 0, wd_one, ws_one;
    DsStatus st;

    if (!eng || !weights_sha256 || !wire || !out_last_logits || expected_prompt_tokens < 1) {
        return DS_ERR_ARG;
    }
    cfg = &eng->cfg;
    if (cfg->role == DS_ROLE_PREFILL_L20) {
        ds_set_err("DS_ROLE_PREFILL_L20 worker cannot receive decode handoff");
        return DS_ERR_ADMIT;
    }
    if (expected_prompt_tokens > cfg->max_seq) {
        ds_set_err("expected_prompt_tokens %d exceeds max_seq %d", expected_prompt_tokens, cfg->max_seq);
        return DS_ERR_ARG;
    }

    g = ds_make_v2_geom(cfg, dspark_layers);
    memset(&expect, 0, sizeof(expect));
    expect.weights_sha256.e[0] = weights_sha256[0];
    expect.weights_sha256.e[1] = weights_sha256[1];
    expect.weights_sha256.e[2] = weights_sha256[2];
    expect.weights_sha256.e[3] = weights_sha256[3];
    expect.salt_id = salt_id;
    expect.request_id = request_id;
    expect.prompt_tokens = (int64_t)expected_prompt_tokens;

    /* Run #authority dg_v2_check first so invalid wire payloads fail before allocating or mutating state. */
    {
        coax_t_DgV2Refusal rf = dg_v2_check(g, expect, (coax_v_u8){ (uint8_t *)(uintptr_t)wire, (int64_t)wire_len });
        if (rf != COAX_DgV2Refusal_none) {
            ds_set_err("dg_v2_check refused wire payload (refusal=%u)", (unsigned)rf);
            return DS_ERR_ADMIT;
        }
    }

    lay = dg_v2_layout(g, (int64_t)expected_prompt_tokens);
    mla_buf = (uint8_t *)malloc(lay.mla_bytes > 0 ? (size_t)lay.mla_bytes : 1u);
    carry_buf = (uint8_t *)malloc((size_t)lay.carry_bytes);
    win_buf = (uint8_t *)malloc((size_t)lay.win_bytes);
    suffix_ids = (int32_t *)malloc((size_t)lay.suffix_tokens * sizeof(int32_t));
    if (!mla_buf || !carry_buf || !win_buf || !suffix_ids) {
        free(mla_buf); free(carry_buf); free(win_buf); free(suffix_ids);
        return DS_ERR_MEMORY;
    }

    rec = dg_v2_receive(
        g, expect,
        (coax_v_u8){ (uint8_t *)(uintptr_t)wire, (int64_t)wire_len },
        (coax_v_u8){ mla_buf, (int64_t)lay.mla_bytes },
        (coax_v_u8){ carry_buf, (int64_t)lay.carry_bytes },
        (coax_v_u8){ win_buf, (int64_t)lay.win_bytes },
        (coax_v_s32){ suffix_ids, (int64_t)lay.suffix_tokens },
        (coax_v_s32){ eg_ids, 3 }
    );
    if (rec.refusal != COAX_DgV2Refusal_none) {
        free(mla_buf); free(carry_buf); free(win_buf); free(suffix_ids);
        ds_set_err("dg_v2_receive refused wire payload (refusal=%u)", (unsigned)rec.refusal);
        return DS_ERR_ADMIT;
    }

    /* Reset all 40 layers (setting L21..39 windows to clean data=0, scale=127 & seeding Ch 96 hot_slots). */
    st = ds_engine_reset(eng);
    if (st != DS_OK) {
        free(mla_buf); free(carry_buf); free(win_buf); free(suffix_ids);
        return st;
    }

    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        size_t nf = (eng->kv_owners[ow].ratio == 2) ? (size_t)lay.frames_r2 : (size_t)lay.frames_r1;
        size_t cd_b = nf * (size_t)(cfg->head_dim / 2);
        size_t cs_b = nf * (size_t)(cfg->head_dim / 16);
        size_t kd_b = nf * (size_t)(cfg->idx_dim / 2);
        size_t ks_b = nf * (size_t)(cfg->idx_dim / 32);
        if (nf > 0) {
            if (dsg_upload(eng->kv_owners[ow].comp_data, 0, mla_buf + m_off, cd_b, eng->stream) != DS_OK) goto up_err;
            m_off += cd_b;
            if (dsg_upload(eng->kv_owners[ow].comp_scales, 0, mla_buf + m_off, cs_b, eng->stream) != DS_OK) goto up_err;
            m_off += cs_b;
            if (dsg_upload(eng->kv_owners[ow].key_data, 0, mla_buf + m_off, kd_b, eng->stream) != DS_OK) goto up_err;
            m_off += kd_b;
            if (dsg_upload(eng->kv_owners[ow].key_scales, 0, mla_buf + m_off, ks_b, eng->stream) != DS_OK) goto up_err;
            m_off += ks_b;
        }
        if (eng->kv_owners[ow].ratio == 2) {
            size_t vec_b = (size_t)cfg->head_dim * sizeof(float);
            if (dsg_upload(eng->kv_owners[ow].old_kv, 0, carry_buf + c_off, vec_b, eng->stream) != DS_OK) goto up_err;
            c_off += vec_b;
            if (dsg_upload(eng->kv_owners[ow].old_gate, 0, carry_buf + c_off, vec_b, eng->stream) != DS_OK) goto up_err;
            c_off += vec_b;
        }
    }

    pref_layers = (int)g.prefill_layers;
    wd_one = (size_t)cfg->win_cap * (size_t)cfg->head_dim;
    ws_one = (size_t)cfg->win_cap * (size_t)(cfg->head_dim / 32);
    for (l = 0; l < pref_layers; l++) {
        if (dsg_upload(eng->layers[l].win_data, 0, win_buf + w_off, wd_one, eng->stream) != DS_OK) goto up_err;
        w_off += wd_one;
        if (dsg_upload(eng->layers[l].win_scales, 0, win_buf + w_off, ws_one, eng->stream) != DS_OK) goto up_err;
        w_off += ws_one;
    }
    if (dsg_sync(eng->stream) != DS_OK) goto up_err;

    eng->seq_len = (int)rec.prefix_cutoff;
    eng->last_tok[0] = (int)eg_ids[0];
    eng->last_tok[1] = (int)eg_ids[1];
    eng->last_tok[2] = (int)eg_ids[2];

    free(mla_buf); free(carry_buf); free(win_buf);

    /* Run all 40 layers across the 2,414 suffix tokens (`[prefix_cutoff ..< expected_prompt_tokens]`). */
    st = ds_engine_prefill(eng, suffix_ids, (int)lay.suffix_tokens, 0, out_last_logits);
    free(suffix_ids);
    return st;

up_err:
    free(mla_buf); free(carry_buf); free(win_buf); free(suffix_ids);
    return DS_ERR_DEVICE;
}

/* ---- 3-Layer DSpark MTP Block-5 Drafter, Speculative Verify & PP=4 Boundary Framing ---- */

static DsStatus ds_seed_prev_tap_if_needed(DsEngine *eng, int start_pos) {
    if (!eng->dspark.active || start_pos <= 0) return DS_OK;
    {
        size_t tap_b = 3u * (size_t)eng->cfg.dim * sizeof(uint16_t);
        if (dsg_copy_d2d(eng->dspark.taps_bf16, 0, eng->dspark.last_taps_bf16, 0, tap_b, eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
        return ds_dspark_seed_taps_span(eng, start_pos - 1, 1, 0);
    }
}

typedef struct {
    uint64_t dst_ptr;
    uint64_t src_ptr;
    uint32_t byte_len;
    uint32_t pad;
} DsPpD2dOp;

static DsStatus ds_ensure_pp_io(DsEngine *eng, size_t need_bytes) {
    if (eng->pp_io_cap >= need_bytes) return DS_OK;
    dsg_free(eng->pp_io_buf);
    eng->pp_io_buf = 0;
    if (dsg_alloc(need_bytes, &eng->pp_io_buf) != DS_OK) { eng->pp_io_cap = 0; return DS_ERR_MEMORY; }
    eng->pp_io_cap = need_bytes;
    return DS_OK;
}

static DsStatus ds_ensure_pp_scratch(DsEngine *eng, size_t need_bytes) {
    if (eng->h_pp_scratch_cap >= need_bytes) return DS_OK;
    dsg_host_free(eng->h_pp_scratch, eng->pin_pp_scratch);
    eng->pin_pp_scratch = 0;
    eng->h_pp_scratch = (uint8_t *)dsg_host_alloc(need_bytes, &eng->pin_pp_scratch);
    if (!eng->h_pp_scratch) { eng->h_pp_scratch_cap = 0; return DS_ERR_MEMORY; }
    eng->h_pp_scratch_cap = need_bytes;
    return DS_OK;
}

static DsStatus ds_exec_d2d_ops(DsEngine *eng, const DsPpD2dOp *ops, int n_ops) {
    size_t op_b = (size_t)n_ops * sizeof(DsPpD2dOp);
    DsGpuArg sga[2];
    if (n_ops <= 0) return DS_OK;
    if (ds_ensure_pp_scratch(eng, op_b) != DS_OK || ds_ensure_pp_io(eng, op_b) != DS_OK) return DS_ERR_MEMORY;
    memcpy(eng->h_pp_scratch, ops, op_b);
    if (dsg_upload(eng->pp_io_buf, 0, eng->h_pp_scratch, op_b, eng->stream) != DS_OK) return DS_ERR_DEVICE;
    sga[0] = dsg_arg_int(2);
    sga[1] = dsg_arg_view(eng->pp_io_buf, 0, (int64_t)op_b);
    return dsg_launch(eng->stream, eng->pp_sg_kernel, n_ops, 256, sga, 2);
}

static DsStatus ds_save_speculative_backup(DsEngine *eng, int start_pos, int n_tok) {
    const DsModelConfig *cfg = &eng->cfg;
    size_t wd_row = (size_t)cfg->head_dim;
    size_t ws_row = (size_t)(cfg->head_dim / 32);
    int l, t, ow;
    if (n_tok < 1 || n_tok > DS_MAX_SPEC_TOK) return DS_ERR_ARG;

    eng->spec_pending_pos = start_pos;
    eng->spec_pending_ntok = n_tok;
    eng->spec_prev_last_tok[0] = eng->last_tok[0];
    eng->spec_prev_last_tok[1] = eng->last_tok[1];
    eng->spec_prev_last_tok[2] = eng->last_tok[2];

    if (eng->pp_sg_kernel) {
        DsPpD2dOp ops[512];
        int n_ops = 0;
        if (start_pos + n_tok > cfg->win_cap) {
            for (l = eng->layer_start; l < eng->layer_end; l++) {
                for (t = 0; t < n_tok; t++) {
                    if (start_pos + t < cfg->win_cap) continue;
                    int slot = (start_pos + t) % cfg->win_cap;
                    size_t hd_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * wd_row;
                    size_t hs_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * ws_row;
                    ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->spec_win_data_buf, hd_off), dsg_buf_u64(eng->layers[l].win_data, (size_t)slot * wd_row), (uint32_t)wd_row, 0u };
                    ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->spec_win_scales_buf, hs_off), dsg_buf_u64(eng->layers[l].win_scales, (size_t)slot * ws_row), (uint32_t)ws_row, 0u };
                }
            }
        }
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            int src_l = cfg->kv_sources[ow];
            if (src_l >= eng->layer_start && src_l < eng->layer_end && eng->kv_owners[ow].ratio == 2) {
                size_t vb = (size_t)cfg->head_dim * sizeof(float), doff = (size_t)ow * vb;
                ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->spec_prev_old_kv_buf, doff), dsg_buf_u64(eng->kv_owners[ow].old_kv, 0), (uint32_t)vb, 0u };
                ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->spec_prev_old_gate_buf, doff), dsg_buf_u64(eng->kv_owners[ow].old_gate, 0), (uint32_t)vb, 0u };
            }
        }
        return ds_exec_d2d_ops(eng, ops, n_ops);
    }

    /* Only ring slots that have already wrapped (`start_pos + t >= win_cap`) contain prior state! */
    if (start_pos + n_tok > cfg->win_cap) {
        for (l = eng->layer_start; l < eng->layer_end; l++) {
            for (t = 0; t < n_tok; t++) {
                if (start_pos + t < cfg->win_cap) continue;
                int slot = (start_pos + t) % cfg->win_cap;
                size_t hd_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * wd_row;
                size_t hs_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * ws_row;
                if (dsg_copy_d2d(eng->spec_win_data_buf, hd_off, eng->layers[l].win_data, (size_t)slot * wd_row, wd_row, eng->stream) != DS_OK ||
                    dsg_copy_d2d(eng->spec_win_scales_buf, hs_off, eng->layers[l].win_scales, (size_t)slot * ws_row, ws_row, eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
            }
        }
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        int src_l = cfg->kv_sources[ow];
        if (src_l >= eng->layer_start && src_l < eng->layer_end && eng->kv_owners[ow].ratio == 2) {
            size_t vb = (size_t)cfg->head_dim * sizeof(float);
            size_t doff = (size_t)ow * vb;
            if (dsg_copy_d2d(eng->spec_prev_old_kv_buf, doff, eng->kv_owners[ow].old_kv, 0, vb, eng->stream) != DS_OK ||
                dsg_copy_d2d(eng->spec_prev_old_gate_buf, doff, eng->kv_owners[ow].old_gate, 0, vb, eng->stream) != DS_OK) {
                return DS_ERR_DEVICE;
            }
        }
    }
    return DS_OK;
}


static DsStatus ds_readout_batch(
    DsEngine *eng,
    int n_tok,
    DsGpuBuf x_cur,
    DsGpuBuf c_cur,
    int32_t *out_greedy_ids,
    int bonus_slot,
    float *out_bonus_logits
) {
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    DsStatus st;
    if (n_tok < 1) return DS_ERR_ARG;

    {
        DsGpuArg cargs[4];
        cargs[0] = dsg_arg_int(dim);
        cargs[1] = dsg_arg_view(x_cur, 0, (int64_t)n_tok * 4 * dim);
        cargs[2] = dsg_arg_view(c_cur, 0, (int64_t)n_tok * 4);
        cargs[3] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_tok * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_COLLAPSE], n_tok,
                        G_DSK_THREADS[DSK_HC_COLLAPSE], cargs, 4);
        if (st != DS_OK) return st;
    }
    {
        DsGpuArg nargs[4];
        nargs[0] = dsg_arg_int(dim);
        nargs[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_tok * dim);
        nargs[2] = dsg_arg_view(eng->final_norm, 0, dim);
        nargs[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_tok * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_tok,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4);
        if (st != DS_OK) return st;
    }

    if (eng->dspark.active && n_tok <= DS_MAX_SPEC_TOK) {
        st = ds_launch_matvec(eng, &eng->lm_head, cfg->vocab, dim, n_tok,
                              eng->norm_buf, 0, eng->dspark.base_logits_buf, 0);
        if (st != DS_OK) return st;
        if (out_greedy_ids) {
            DsGpuArg aargs[6];
            aargs[0] = dsg_arg_int(n_tok);
            aargs[1] = dsg_arg_int(cfg->vocab);
            aargs[2] = dsg_arg_int(0);
            aargs[3] = dsg_arg_view(eng->dspark.base_logits_buf, 0, (int64_t)n_tok * cfg->vocab);
            aargs[4] = dsg_arg_view(eng->zero_buf, 0, 1);
            aargs[5] = dsg_arg_view(eng->dspark.greedy_ids_buf, 0, n_tok);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ADD_ARGMAX_F32], n_tok,
                            G_DSK_THREADS[DSK_ADD_ARGMAX_F32], aargs, 6);
            if (st != DS_OK) return st;
            st = dsg_download(eng->h_step_pos + 16, eng->dspark.greedy_ids_buf, 0,
                              (size_t)n_tok * sizeof(int32_t), eng->stream);
            if (st != DS_OK) return st;
        }
        if (out_bonus_logits && bonus_slot >= 0 && bonus_slot < n_tok) {
            st = dsg_download(out_bonus_logits, eng->dspark.base_logits_buf,
                              (size_t)bonus_slot * (size_t)cfg->vocab * sizeof(float),
                              (size_t)cfg->vocab * sizeof(float), eng->stream);
            if (st != DS_OK) return st;
        }
        st = dsg_sync(eng->stream);
        if (st == DS_OK && out_greedy_ids) memcpy(out_greedy_ids, eng->h_step_pos + 16, (size_t)n_tok * sizeof(int32_t));
        return st;
    }

    /* Fallback when DSpark workspace is inactive or n_tok > 6 (e.g. chunk prefill). */
    if (out_greedy_ids) {
        int t;
        for (t = 0; t < n_tok; t++) {
            st = ds_launch_matvec(eng, &eng->lm_head, cfg->vocab, dim, 1,
                                  eng->norm_buf, (size_t)t * (size_t)dim * sizeof(float),
                                  eng->logits_buf, 0);
            if (st != DS_OK) return st;
            {
                DsGpuArg aargs[6];
                aargs[0] = dsg_arg_int(1);
                aargs[1] = dsg_arg_int(cfg->vocab);
                aargs[2] = dsg_arg_int(0);
                aargs[3] = dsg_arg_view(eng->logits_buf, 0, cfg->vocab);
                aargs[4] = dsg_arg_view(eng->zero_buf, 0, 1);
                aargs[5] = dsg_arg_view(eng->tok_ids_buf, (size_t)t * sizeof(int32_t), 1);
                st = dsg_launch(eng->stream, eng->kernels[DSK_ADD_ARGMAX_F32], 1,
                                G_DSK_THREADS[DSK_ADD_ARGMAX_F32], aargs, 6);
                if (st != DS_OK) return st;
            }
            if (out_bonus_logits && t == bonus_slot) {
                st = dsg_download(out_bonus_logits, eng->logits_buf, 0,
                                  (size_t)cfg->vocab * sizeof(float), eng->stream);
                if (st != DS_OK) return st;
            }
        }
        st = dsg_download(out_greedy_ids, eng->tok_ids_buf, 0, (size_t)n_tok * sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;
        return dsg_sync(eng->stream);
    }

    if (out_bonus_logits && bonus_slot >= 0 && bonus_slot < n_tok) {
        st = ds_launch_matvec(eng, &eng->lm_head, cfg->vocab, dim, 1,
                              eng->norm_buf, (size_t)bonus_slot * (size_t)dim * sizeof(float),
                              eng->logits_buf, 0);
        if (st != DS_OK) return st;
        st = dsg_download(out_bonus_logits, eng->logits_buf, 0,
                          (size_t)cfg->vocab * sizeof(float), eng->stream);
        if (st != DS_OK) return st;
        return dsg_sync(eng->stream);
    }
    return dsg_sync(eng->stream);
}

DsStatus ds_engine_dspark_draft(
    DsEngine *eng,
    int32_t cur_tok,
    float conf_threshold,
    int32_t out_draft_ids[5],
    float out_conf[5],
    int *out_draft_k
) {
    const DsModelConfig *cfg;
    int32_t din[5];
    float raw_conf[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int blk, pos_main, dim, mr, li, step_i, eff_k;
    DsStatus st;

    if (!eng || !out_draft_ids || !out_conf || !out_draft_k) return DS_ERR_ARG;
    cfg = &eng->cfg;
    if (!eng->dspark.active || !eng->has_embed || !eng->has_readout ||
        eng->seq_len < 1 || cur_tok < 0 || cur_tok >= cfg->vocab ||
        eng->seq_len + 1 + cfg->dspark_block_size > cfg->max_seq) {
        *out_draft_k = 0;
        return DS_OK;
    }

    blk = cfg->dspark_block_size;
    pos_main = eng->seq_len - 1;
    dim = cfg->dim;
    mr = cfg->dspark_markov_rank;

    /* Upload block-5 draft input `[cur_tok, 128799, ...]` + `step_pos_buf[1] = pos_main` before graph capture/replay. */
    eng->h_step_pos[8] = cur_tok;
    for (step_i = 1; step_i < blk; step_i++) eng->h_step_pos[8 + step_i] = (int32_t)cfg->dspark_noise_token;
    st = dsg_upload(eng->tok_ids_buf, 0, eng->h_step_pos + 8, (size_t)blk * sizeof(int32_t), eng->stream);
    if (st != DS_OK) return st;

    {
        int use_dg = dsg_supports_graph_capture();
        int cap_dg = 0;
        int dpos_arg = use_dg ? -2 : pos_main;
        if (use_dg) {
            eng->h_step_pos[1] = (int32_t)pos_main;
            st = dsg_upload(eng->step_pos_buf, sizeof(int32_t), eng->h_step_pos + 1, sizeof(int32_t), eng->stream);
            if (st != DS_OK) return st;
            if (eng->dspark.draft_graph) {
                st = dsg_graph_replay(eng->dspark.draft_graph, eng->stream);
                if (st != DS_OK) return st;
                goto download_draft_out;
            }
            st = dsg_capture_begin(eng->stream);
            if (st != DS_OK) return st;
            cap_dg = 1;
        }

    /* 1. Project saved [L37, L38, L39] BF16 taps at `pos_main` -> `main_x_buf` [dim]. */
    {
        int64_t tap_el = 3 * (int64_t)dim;
        DsGpuArg bargs[3];
        bargs[0] = dsg_arg_int(tap_el);
        bargs[1] = dsg_arg_view(eng->dspark.last_taps_bf16, 0, tap_el);
        bargs[2] = dsg_arg_view(eng->dspark.taps_f32, 0, tap_el);
        st = dsg_launch(eng->stream, eng->kernels[DSK_BF16_TO_F32_VEC], (tap_el + 255) / 256,
                        G_DSK_THREADS[DSK_BF16_TO_F32_VEC], bargs, 3);
        if (st != DS_OK) return st;
    }
    st = ds_launch_matvec(eng, &eng->dspark.main_proj, dim, 3 * dim, 1,
                          eng->dspark.taps_f32, 0, eng->sub_buf, 0);
    if (st != DS_OK) return st;
    {
        DsGpuArg nargs[4];
        nargs[0] = dsg_arg_int(dim);
        nargs[1] = dsg_arg_view(eng->sub_buf, 0, dim);
        nargs[2] = dsg_arg_view(eng->dspark.main_norm, 0, dim);
        nargs[3] = dsg_arg_view(eng->dspark.main_x_buf, 0, dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], 1,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4);
        if (st != DS_OK) return st;
    }

    /* 2. Embed block-5 draft input + 4-stream HC init. */
    {
        DsGpuArg eargs[8];
        eargs[0] = dsg_arg_int(blk);
        eargs[1] = dsg_arg_int(dim);
        eargs[2] = dsg_arg_int(eng->embed.qtype);
        eargs[3] = dsg_arg_view(eng->tok_ids_buf, 0, blk);
        eargs[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
        eargs[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
        eargs[6] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
        eargs[7] = dsg_arg_view(eng->carry_a, 0, (int64_t)blk * 4);
        st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], blk,
                        G_DSK_THREADS[DSK_EMBED_HC_INIT], eargs, 8);
        if (st != DS_OK) return st;
    }

    /* 3. Run 3-layer DSpark MTP scan (bidirectional block-5 + 128-slot sliding window + 128-expert Top-3 MoE). */
    for (li = 0; li < DS_DSPARK_LAYERS; li++) {
        DsGpuLayer *ml = &eng->dspark.layers[li];
        DsGpuBuf main_kv_src;
        DsGpuBuf dkv_src;

        if (eng->fused_k[0] && blk <= 8 && dim >= 512 && (dim & 15) == 0) {
            DsGpuArg ha[12];
            ha[0]  = dsg_arg_int(((int64_t)blk << 16) | dim); ha[1] = dsg_arg_int(2);
            ha[2]  = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
            ha[3]  = dsg_arg_view(eng->carry_a, 0, (int64_t)blk * 4);
            ha[4]  = dsg_arg_view(ml->hc_attn_fn, 0, 24 * 4 * dim);
            ha[5]  = dsg_arg_view(ml->hc_attn_scale, 0, 3);
            ha[6]  = dsg_arg_view(ml->hc_attn_base, 0, 24);
            ha[7]  = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            ha[8]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            ha[9]  = dsg_arg_view(ml->attn_norm, 0, dim);
            ha[10] = dsg_arg_view(eng->norm_buf, 0, (int64_t)blk * dim);
            ha[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)blk * dim);
            st = dsg_launch(eng->stream, eng->fused_k[0], 128, 256, ha, 12);
            if (st != DS_OK) return st;
            ha[0] = dsg_arg_int(dim); ha[1] = dsg_arg_int(4);
            st = dsg_launch(eng->stream, eng->fused_k[0], blk, 256, ha, 12);
            if (st != DS_OK) return st;
        } else {
            DsGpuArg pargs[8];
            pargs[0] = dsg_arg_int(dim);
            pargs[1] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
            pargs[2] = dsg_arg_view(eng->carry_a, 0, (int64_t)blk * 4);
            pargs[3] = dsg_arg_view(ml->hc_attn_fn, 0, 24 * 4 * dim);
            pargs[4] = dsg_arg_view(ml->hc_attn_scale, 0, 3);
            pargs[5] = dsg_arg_view(ml->hc_attn_base, 0, 24);
            pargs[6] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            pargs[7] = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            st = dsg_launch(eng->stream, eng->kernels[DSK_HC_PREPARE], blk,
                            G_DSK_THREADS[DSK_HC_PREPARE], pargs, 8);
            if (st != DS_OK) return st;
            DsGpuArg nargs[4];
            nargs[0] = dsg_arg_int(dim);
            nargs[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            nargs[2] = dsg_arg_view(ml->attn_norm, 0, dim);
            nargs[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)blk * dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], blk,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4);
            if (st != DS_OK) return st;
        }

        /* Main KV at `pos_main` -> `cgate_in_buf` (after kv_norm). */
        st = ds_launch_matvec(eng, &ml->wkv, cfg->head_dim, dim, 1,
                              eng->dspark.main_x_buf, 0, eng->ckv_in_buf, 0);
        if (st != DS_OK) return st;
        if (cfg->has_kv_norm) {
            DsGpuArg kvn[4];
            kvn[0] = dsg_arg_int(cfg->head_dim);
            kvn[1] = dsg_arg_view(eng->ckv_in_buf, 0, cfg->head_dim);
            kvn[2] = dsg_arg_view(ml->kv_norm, 0, cfg->head_dim);
            kvn[3] = dsg_arg_view(eng->cgate_in_buf, 0, cfg->head_dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], 1,
                            G_DSK_THREADS[DSK_RMSNORM_BF16], kvn, 4);
            if (st != DS_OK) return st;
            main_kv_src = eng->cgate_in_buf;
        } else {
            main_kv_src = eng->ckv_in_buf;
        }

        /* Draft block Q & KV on `blk = 5` tokens. */
        if (cfg->has_kv_norm && eng->fused_k[2] && eng->fused_k[3]) {
            int qrn_q = ds_matrix_needs_act_fp8(ml->wq_b.qtype) ? 1 : 0;
            st = ds_launch_multi_matvec2(eng, &ml->wq_a, cfg->q_lora_rank, eng->norm_buf, eng->q_lora_buf,
                                         &ml->wkv, cfg->head_dim, eng->norm_buf, eng->ckv_in_buf, dim, blk);
            if (st != DS_OK) return st;
            DsGpuArg qka[10];
            qka[0] = dsg_arg_int(cfg->q_lora_rank); qka[1] = dsg_arg_int(cfg->head_dim);
            qka[2] = dsg_arg_int(qrn_q);
            qka[3] = dsg_arg_view(eng->q_lora_buf, 0, (int64_t)blk * cfg->q_lora_rank);
            qka[4] = dsg_arg_view(ml->q_norm, 0, cfg->q_lora_rank);
            qka[5] = dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)blk * cfg->q_lora_rank);
            qka[6] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)blk * cfg->q_lora_rank);
            qka[7] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)blk * cfg->head_dim);
            qka[8] = dsg_arg_view(ml->kv_norm, 0, cfg->head_dim);
            qka[9] = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)blk * cfg->head_dim);
            st = dsg_launch(eng->stream, eng->fused_k[2], blk, 256, qka, 10);
            if (st != DS_OK) return st;
            st = ds_launch_matvec_ex(eng, &ml->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, blk,
                                     eng->q_lora_norm_buf, 0, eng->q_in_buf, 0, qrn_q);
            if (st != DS_OK) return st;
            dkv_src = eng->kv_in_buf;
        } else {
            st = ds_launch_matvec(eng, &ml->wq_a, cfg->q_lora_rank, dim, blk,
                                  eng->norm_buf, 0, eng->q_lora_buf, 0);
            if (st != DS_OK) return st;
            {
                DsGpuArg qn[4];
                qn[0] = dsg_arg_int(cfg->q_lora_rank);
                qn[1] = dsg_arg_view(eng->q_lora_buf, 0, (int64_t)blk * cfg->q_lora_rank);
                qn[2] = dsg_arg_view(ml->q_norm, 0, cfg->q_lora_rank);
                qn[3] = dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)blk * cfg->q_lora_rank);
                st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], blk,
                                G_DSK_THREADS[DSK_RMSNORM_BF16], qn, 4);
                if (st != DS_OK) return st;
            }
            st = ds_launch_matvec(eng, &ml->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, blk,
                                  eng->q_lora_norm_buf, 0, eng->q_in_buf, 0);
            if (st != DS_OK) return st;

            st = ds_launch_matvec(eng, &ml->wkv, cfg->head_dim, dim, blk,
                                  eng->norm_buf, 0, eng->ckv_in_buf, 0);
            if (st != DS_OK) return st;
            if (cfg->has_kv_norm) {
                DsGpuArg kvn[4];
                kvn[0] = dsg_arg_int(cfg->head_dim);
                kvn[1] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)blk * cfg->head_dim);
                kvn[2] = dsg_arg_view(ml->kv_norm, 0, cfg->head_dim);
                kvn[3] = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)blk * cfg->head_dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], blk,
                                G_DSK_THREADS[DSK_RMSNORM_BF16], kvn, 4);
                if (st != DS_OK) return st;
                dkv_src = eng->kv_in_buf;
            } else {
                dkv_src = eng->ckv_in_buf;
            }
        }

        {
            int64_t mtp_kv_cnt = (int64_t)DS_DSPARK_LAYERS * cfg->win_cap * cfg->head_dim;
            DsGpuArg qkv_args[15];
            qkv_args[0]  = dsg_arg_int(blk);
            qkv_args[1]  = dsg_arg_int(li);
            qkv_args[2]  = dsg_arg_int(dpos_arg);
            qkv_args[3]  = dsg_arg_int(cfg->win_cap);
            qkv_args[4]  = dsg_arg_int(cfg->q_heads);
            qkv_args[5]  = dsg_arg_int(cfg->head_dim);
            qkv_args[6]  = dsg_arg_int(cfg->rope_dim);
            qkv_args[7]  = dsg_arg_view(eng->rope_win_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
            qkv_args[8]  = dsg_arg_view(main_kv_src, 0, cfg->head_dim);
            qkv_args[9]  = dsg_arg_view(eng->q_in_buf, 0, (int64_t)blk * cfg->q_heads * cfg->head_dim);
            qkv_args[10] = dsg_arg_view(dkv_src, 0, (int64_t)blk * cfg->head_dim);
            qkv_args[11] = dsg_arg_view(eng->dspark.mtp_win_kv, 0, mtp_kv_cnt);
            qkv_args[12] = dsg_arg_view(eng->dspark.q_rot_f32_buf, 0, (int64_t)blk * cfg->q_heads * cfg->head_dim);
            qkv_args[13] = dsg_arg_view(eng->dspark.dkv_rot_bf16_buf, 0, (int64_t)blk * cfg->head_dim);
            qkv_args[14] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_DSPARK_PREP_QKV], blk,
                            G_DSK_THREADS[DSK_DSPARK_PREP_QKV], qkv_args, 15);
            if (st != DS_OK) return st;
        }

        {
            int64_t items = (int64_t)blk * cfg->q_heads;
            int64_t mtp_kv_cnt = (int64_t)DS_DSPARK_LAYERS * cfg->win_cap * cfg->head_dim;
            DsGpuArg aargs[14];
            aargs[0]  = dsg_arg_int(blk);
            aargs[1]  = dsg_arg_int(li);
            aargs[2]  = dsg_arg_int(dpos_arg);
            aargs[3]  = dsg_arg_int(cfg->win_cap);
            aargs[4]  = dsg_arg_int(cfg->q_heads);
            aargs[5]  = dsg_arg_int(cfg->head_dim);
            aargs[6]  = dsg_arg_int(cfg->rope_dim);
            aargs[7]  = dsg_arg_view(eng->rope_win_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
            aargs[8]  = dsg_arg_view(eng->dspark.q_rot_f32_buf, 0, items * cfg->head_dim);
            aargs[9]  = dsg_arg_view(eng->dspark.mtp_win_kv, 0, mtp_kv_cnt);
            aargs[10] = dsg_arg_view(eng->dspark.dkv_rot_bf16_buf, 0, (int64_t)blk * cfg->head_dim);
            aargs[11] = dsg_arg_view(ml->attn_sink, 0, cfg->q_heads);
            aargs[12] = dsg_arg_view(eng->attn_out_buf, 0, items * cfg->head_dim);
            aargs[13] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_DSPARK_ATTN_STEP], items,
                            G_DSK_THREADS[DSK_DSPARK_ATTN_STEP], aargs, 14);
            if (st != DS_OK) return st;
        }

        {
            int g_dim = (cfg->q_heads * cfg->head_dim) / cfg->o_groups;
            int o_mid = cfg->o_groups * cfg->o_lora_rank;
            st = ds_launch_grouped_wo_a(eng, &ml->wo_a, cfg->o_groups, cfg->o_lora_rank, g_dim, blk,
                                        eng->attn_out_buf, eng->wo_mid_buf);
            if (st != DS_OK) return st;
            st = ds_launch_matvec(eng, &ml->wo_b, dim, o_mid, blk,
                                  eng->wo_mid_buf, 0, eng->branch_buf, 0);
            if (st != DS_OK) return st;
        }
        if (eng->fused_k[0] && eng->fused_k[1] && blk <= 8 && dim >= 512 && (dim & 15) == 0) {
            int want_fq = (ds_matrix_needs_act_fp8(ml->shared_w1.qtype) ||
                           (ml->has_moe && ds_matrix_needs_act_fp8(ml->qtype_routed_gu))) ? 1 : 0;
            DsGpuArg fpa[15];
            fpa[0]  = dsg_arg_int(dim); fpa[1] = dsg_arg_int(2);
            fpa[2]  = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
            fpa[3]  = dsg_arg_view(eng->branch_buf, 0, (int64_t)blk * dim);
            fpa[4]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            fpa[5]  = dsg_arg_view(eng->carry_b, 0, (int64_t)blk * 4);
            fpa[6]  = dsg_arg_view(eng->x_hc_b, 0, (int64_t)blk * 4 * dim);
            fpa[7]  = dsg_arg_view(ml->hc_ffn_fn, 0, 24 * 4 * dim);
            fpa[8]  = dsg_arg_view(ml->hc_ffn_scale, 0, 3);
            fpa[9]  = dsg_arg_view(ml->hc_ffn_base, 0, 24);
            fpa[10] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            fpa[11] = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            fpa[12] = dsg_arg_view(ml->ffn_norm, 0, dim);
            fpa[13] = dsg_arg_view(eng->norm_buf, 0, (int64_t)blk * dim);
            fpa[14] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)blk * dim);
            st = dsg_launch(eng->stream, eng->fused_k[1], (int64_t)blk * ((dim + 255) / 256), 256, fpa, 15);
            if (st != DS_OK) return st;
            DsGpuArg ha[12];
            ha[0]  = dsg_arg_int(((int64_t)blk << 16) | dim); ha[1] = dsg_arg_int(2);
            ha[2]  = dsg_arg_view(eng->x_hc_b, 0, (int64_t)blk * 4 * dim);
            ha[3]  = dsg_arg_view(eng->carry_b, 0, (int64_t)blk * 4);
            ha[4]  = dsg_arg_view(ml->hc_ffn_fn, 0, 24 * 4 * dim);
            ha[5]  = dsg_arg_view(ml->hc_ffn_scale, 0, 3);
            ha[6]  = dsg_arg_view(ml->hc_ffn_base, 0, 24);
            ha[7]  = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            ha[8]  = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            ha[9]  = dsg_arg_view(ml->ffn_norm, 0, dim);
            ha[10] = dsg_arg_view(eng->norm_buf, 0, (int64_t)blk * dim);
            ha[11] = dsg_arg_view(eng->norm_q_buf, 0, (int64_t)blk * dim);
            st = dsg_launch(eng->stream, eng->fused_k[0], 128, 256, ha, 12);
            if (st != DS_OK) return st;
            ha[0] = dsg_arg_int(dim); ha[1] = dsg_arg_int(4 | want_fq);
            st = dsg_launch(eng->stream, eng->fused_k[0], blk, 256, ha, 12);
            if (st != DS_OK) return st;
            eng->ffn_prep_done = 1;
        } else {
            DsGpuArg fargs[6];
            fargs[0] = dsg_arg_int(dim);
            fargs[1] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
            fargs[2] = dsg_arg_view(eng->branch_buf, 0, (int64_t)blk * dim);
            fargs[3] = dsg_arg_view(eng->mix_buf, 0, (int64_t)blk * 24);
            fargs[4] = dsg_arg_view(eng->carry_b, 0, (int64_t)blk * 4);
            fargs[5] = dsg_arg_view(eng->x_hc_b, 0, (int64_t)blk * 4 * dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], blk,
                            G_DSK_THREADS[DSK_HC_FINISH], fargs, 6);
            if (st != DS_OK) return st;
        }

        /* 128-expert Top-3 MoE + Shared SwiGLU (`global_l = -1` -> zero-sync direct VRAM dispatch). */
        st = ds_run_ffn_sublayer(eng, ml, -1, 0, blk,
                                 eng->x_hc_b, eng->carry_b, eng->x_hc_a, eng->carry_a,
                                 NULL, NULL);
        if (st != DS_OK) return st;
    }

    /* 4. Final HC collapse (`sub_buf = dh_fin [5, dim]`) + `mtp.norm` + `lm_head` + 5-step Markov chain. */
    {
        DsGpuArg cargs[4];
        cargs[0] = dsg_arg_int(dim);
        cargs[1] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)blk * 4 * dim);
        cargs[2] = dsg_arg_view(eng->carry_a, 0, (int64_t)blk * 4);
        cargs[3] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_COLLAPSE], blk,
                        G_DSK_THREADS[DSK_HC_COLLAPSE], cargs, 4);
        if (st != DS_OK) return st;
    }
    {
        DsGpuArg nargs[4];
        nargs[0] = dsg_arg_int(dim);
        nargs[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
        nargs[2] = dsg_arg_view(eng->dspark.final_norm, 0, dim);
        nargs[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)blk * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], blk,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4);
        if (st != DS_OK) return st;
    }
    st = ds_launch_matvec(eng, &eng->lm_head, cfg->vocab, dim, blk,
                          eng->norm_buf, 0, eng->dspark.base_logits_buf, 0);
    if (st != DS_OK) return st;

    for (step_i = 0; step_i < blk; step_i++) {
        DsGpuBuf tok_src = (step_i == 0) ? eng->tok_ids_buf : eng->dspark.greedy_ids_buf;
        size_t tok_off = (step_i == 0) ? 0u : (size_t)(step_i - 1) * sizeof(int32_t);
        {
            DsGpuArg margs[5];
            margs[0] = dsg_arg_int(1);
            margs[1] = dsg_arg_int(mr);
            margs[2] = dsg_arg_view(tok_src, tok_off, 1);
            margs[3] = dsg_arg_view(eng->dspark.markov_embed, 0, (int64_t)cfg->vocab * mr);
            margs[4] = dsg_arg_view(eng->dspark.memb_buf, 0, mr);
            st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_BF16_ROW], 1,
                            G_DSK_THREADS[DSK_EMBED_BF16_ROW], margs, 5);
            if (st != DS_OK) return st;
        }
        st = ds_launch_matvec(eng, &eng->dspark.markov_head, cfg->vocab, mr, 1,
                              eng->dspark.memb_buf, 0, eng->dspark.mbias_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg aargs[6];
            aargs[0] = dsg_arg_int(1);
            aargs[1] = dsg_arg_int(cfg->vocab);
            aargs[2] = dsg_arg_int(1);
            aargs[3] = dsg_arg_view(eng->dspark.base_logits_buf,
                                    (size_t)step_i * (size_t)cfg->vocab * sizeof(float), cfg->vocab);
            aargs[4] = dsg_arg_view(eng->dspark.mbias_buf, 0, cfg->vocab);
            aargs[5] = dsg_arg_view(eng->dspark.greedy_ids_buf, (size_t)step_i * sizeof(int32_t), 1);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ADD_ARGMAX_F32], 1,
                            G_DSK_THREADS[DSK_ADD_ARGMAX_F32], aargs, 6);
            if (st != DS_OK) return st;
        }
        {
            DsGpuArg cfargs[7];
            cfargs[0] = dsg_arg_int(step_i);
            cfargs[1] = dsg_arg_int(dim);
            cfargs[2] = dsg_arg_int(mr);
            cfargs[3] = dsg_arg_view(eng->sub_buf, 0, (int64_t)blk * dim);
            cfargs[4] = dsg_arg_view(eng->dspark.memb_buf, 0, mr);
            cfargs[5] = dsg_arg_view(eng->dspark.conf_proj, 0, dim + mr);
            cfargs[6] = dsg_arg_view(eng->dspark.conf_out_buf, 0, blk);
            st = dsg_launch(eng->stream, eng->kernels[DSK_DSPARK_CONF_DOT], 1,
                            G_DSK_THREADS[DSK_DSPARK_CONF_DOT], cfargs, 7);
            if (st != DS_OK) return st;
        }
    }
    if (cap_dg) {
        st = dsg_capture_end(eng->stream, &eng->dspark.draft_graph);
        if (st != DS_OK) return st;
        st = dsg_graph_replay(eng->dspark.draft_graph, eng->stream);
        if (st != DS_OK) return st;
    }
    }

download_draft_out:
    if (dsg_download(eng->h_step_pos + 32, eng->dspark.greedy_ids_buf, 0, (size_t)blk * sizeof(int32_t), eng->stream) != DS_OK ||
        dsg_download(eng->h_step_pos + 40, eng->dspark.conf_out_buf, 0, (size_t)blk * sizeof(float), eng->stream) != DS_OK ||
        dsg_sync(eng->stream) != DS_OK) {
        return DS_ERR_DEVICE;
    }
    memcpy(out_draft_ids, eng->h_step_pos + 32, (size_t)blk * sizeof(int32_t));
    memcpy(raw_conf, eng->h_step_pos + 40, (size_t)blk * sizeof(float));
    (void)din;

    eff_k = blk;
    for (step_i = 0; step_i < blk; step_i++) {
        float pc = 1.0f / (1.0f + expf(-raw_conf[step_i]));
        out_conf[step_i] = pc;
        if (step_i >= 1 && conf_threshold > 0.0f && pc < conf_threshold && eff_k == blk) {
            eff_k = step_i;
        }
    }
    *out_draft_k = eff_k;
    return DS_OK;
}

DsStatus ds_engine_pp_commit_speculative(
    DsEngine *eng,
    const int32_t *accepted_tokens,
    int n_accepted,
    int total_spec_tokens
) {
    const DsModelConfig *cfg;
    size_t wd_row, ws_row;
    int start_pos, l, t, ow;
    DsStatus st;

    if (!eng) return DS_ERR_ARG;
    cfg = &eng->cfg;
    if (eng->spec_pending_pos < 0 || total_spec_tokens != eng->spec_pending_ntok ||
        n_accepted < 0 || n_accepted > total_spec_tokens) {
        ds_set_err("invalid speculative commit (pending_pos=%d pending_ntok=%d n_acc=%d total=%d)",
                   eng->spec_pending_pos, eng->spec_pending_ntok, n_accepted, total_spec_tokens);
        return DS_ERR_ARG;
    }

    start_pos = eng->spec_pending_pos;
    wd_row = (size_t)cfg->head_dim;
    ws_row = (size_t)(cfg->head_dim / 32);

    /* 1. Restore rejected sliding-window ring slots `(start_pos + t) % win_cap` for `t >= n_accepted` on GPU! */
    if (n_accepted < total_spec_tokens) {
        if (eng->pp_sg_kernel) {
            DsPpD2dOp ops[512];
            int n_ops = 0;
            if (start_pos + total_spec_tokens > cfg->win_cap) {
                for (l = eng->layer_start; l < eng->layer_end; l++) {
                    for (t = n_accepted; t < total_spec_tokens; t++) {
                        if (start_pos + t < cfg->win_cap) continue;
                        int slot = (start_pos + t) % cfg->win_cap;
                        size_t hd_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * wd_row;
                        size_t hs_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * ws_row;
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->layers[l].win_data, (size_t)slot * wd_row), dsg_buf_u64(eng->spec_win_data_buf, hd_off), (uint32_t)wd_row, 0u };
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->layers[l].win_scales, (size_t)slot * ws_row), dsg_buf_u64(eng->spec_win_scales_buf, hs_off), (uint32_t)ws_row, 0u };
                    }
                }
            }
            for (ow = 0; ow < DS_KV_OWNERS; ow++) {
                int src_l = cfg->kv_sources[ow];
                if (src_l >= eng->layer_start && src_l < eng->layer_end && eng->kv_owners[ow].ratio == 2) {
                    size_t vb = (size_t)cfg->head_dim * sizeof(float);
                    if (n_accepted == 0) {
                        size_t soff = (size_t)ow * vb;
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_kv, 0), dsg_buf_u64(eng->spec_prev_old_kv_buf, soff), (uint32_t)vb, 0u };
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_gate, 0), dsg_buf_u64(eng->spec_prev_old_gate_buf, soff), (uint32_t)vb, 0u };
                    } else if (((start_pos + n_accepted - 1) & 1) == 0) {
                        size_t soff = ((size_t)ow * DS_MAX_SPEC_TOK + (size_t)(n_accepted - 1)) * vb;
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_kv, 0), dsg_buf_u64(eng->spec_ckv_buf, soff), (uint32_t)vb, 0u };
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_gate, 0), dsg_buf_u64(eng->spec_cgate_buf, soff), (uint32_t)vb, 0u };
                    } else {
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_kv, 0), 0u, (uint32_t)vb, 0u };
                        ops[n_ops++] = (DsPpD2dOp){ dsg_buf_u64(eng->kv_owners[ow].old_gate, 0), 0u, (uint32_t)vb, 0u };
                    }
                }
            }
            st = ds_exec_d2d_ops(eng, ops, n_ops);
            if (st != DS_OK) return st;
        } else {
        if (start_pos + total_spec_tokens > cfg->win_cap) {
            for (l = eng->layer_start; l < eng->layer_end; l++) {
                for (t = n_accepted; t < total_spec_tokens; t++) {
                    if (start_pos + t < cfg->win_cap) continue;
                    int slot = (start_pos + t) % cfg->win_cap;
                    size_t hd_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * wd_row;
                    size_t hs_off = ((size_t)l * DS_MAX_SPEC_TOK + (size_t)t) * ws_row;
                    if (dsg_copy_d2d(eng->layers[l].win_data, (size_t)slot * wd_row, eng->spec_win_data_buf, hd_off, wd_row, eng->stream) != DS_OK ||
                        dsg_copy_d2d(eng->layers[l].win_scales, (size_t)slot * ws_row, eng->spec_win_scales_buf, hs_off, ws_row, eng->stream) != DS_OK) {
                        return DS_ERR_DEVICE;
                    }
                }
            }
        }

        /* 2. Restore exact `ratio == 2` compressor carry (`old_kv`, `old_gate`) at `start_pos + n_accepted - 1` on GPU! */
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            int src_l = cfg->kv_sources[ow];
            if (src_l >= eng->layer_start && src_l < eng->layer_end && eng->kv_owners[ow].ratio == 2) {
                size_t vb = (size_t)cfg->head_dim * sizeof(float);
                if (n_accepted == 0) {
                    size_t soff = (size_t)ow * vb;
                    if (dsg_copy_d2d(eng->kv_owners[ow].old_kv, 0, eng->spec_prev_old_kv_buf, soff, vb, eng->stream) != DS_OK ||
                        dsg_copy_d2d(eng->kv_owners[ow].old_gate, 0, eng->spec_prev_old_gate_buf, soff, vb, eng->stream) != DS_OK) {
                        return DS_ERR_DEVICE;
                    }
                } else {
                    int last_t = n_accepted - 1;
                    int last_pos = start_pos + last_t;
                    if ((last_pos & 1) == 0) {
                        size_t soff = ((size_t)ow * DS_MAX_SPEC_TOK + (size_t)last_t) * vb;
                        if (dsg_copy_d2d(eng->kv_owners[ow].old_kv, 0, eng->spec_ckv_buf, soff, vb, eng->stream) != DS_OK ||
                            dsg_copy_d2d(eng->kv_owners[ow].old_gate, 0, eng->spec_cgate_buf, soff, vb, eng->stream) != DS_OK) {
                            return DS_ERR_DEVICE;
                        }
                    } else {
                        if (dsg_zero_buf(eng->kv_owners[ow].old_kv, vb, eng->stream) != DS_OK ||
                            dsg_zero_buf(eng->kv_owners[ow].old_gate, vb, eng->stream) != DS_OK) {
                            return DS_ERR_DEVICE;
                        }
                    }
                }
            }
        }
        }
    }

    /* 3. Seed DSpark MTP window for accepted prefix `[0 .. n_accepted - 2]` and save `n_accepted - 1` into `last_taps_bf16`. */
    if (eng->dspark.active && n_accepted >= 1) {
        st = ds_dspark_seed_taps_span(eng, start_pos, n_accepted, 1);
        if (st != DS_OK) return st;
    }

    /* 4. Commit sequence & 4-gram Engram history for accepted tokens only. */
    eng->last_tok[0] = eng->spec_prev_last_tok[0];
    eng->last_tok[1] = eng->spec_prev_last_tok[1];
    eng->last_tok[2] = eng->spec_prev_last_tok[2];
    if (accepted_tokens && n_accepted > 0) {
        ds_advance_engram_history(eng, accepted_tokens, n_accepted);
    } else {
        eng->seq_len += n_accepted;
        if (eng->seq_len > eng->max_seq_touched) eng->max_seq_touched = eng->seq_len;
    }
    eng->spec_pending_pos = -1;
    eng->spec_pending_ntok = 0;

    /* 5. Promote hot experts warmed during speculative verify on Maya-S. */
    if (cfg->vram_slots_per_layer > 0 && cfg->vram_slots_per_layer < cfg->n_experts) {
        ds_promote_hot_slots_now(eng);
        return dsg_sync(eng->stream);
    }

    return DS_OK;
}

DsStatus ds_engine_speculative_step(
    DsEngine *eng,
    int32_t cur_tok,
    const int32_t *draft_ids,
    int draft_k,
    int32_t out_emitted[DS_MAX_SPEC_TOK],
    int *out_n_emitted,
    float *out_bonus_logits
) {
    const DsModelConfig *cfg;
    int32_t verify_toks[DS_MAX_SPEC_TOK];
    int32_t greedy_ids[DS_MAX_SPEC_TOK];
    int v_len, start_pos, k, m;
    DsStatus st;

    if (!eng || !out_emitted || !out_n_emitted || draft_k < 0 || draft_k >= DS_MAX_SPEC_TOK) {
        return DS_ERR_ARG;
    }
    if (draft_k > 0 && !draft_ids) return DS_ERR_ARG;
    if (eng->cfg.role == DS_ROLE_PREFILL_L20 || eng->cfg.role == DS_ROLE_PP_STAGE) {
        ds_set_err("role %s cannot call colocated speculative_step", ds_role_name(eng->cfg.role));
        return DS_ERR_ADMIT;
    }
    cfg = &eng->cfg;
    if (draft_k == 0) {
        float *logits_dst = out_bonus_logits ? out_bonus_logits : (float *)malloc((size_t)cfg->vocab * sizeof(float));
        if (!logits_dst) return DS_ERR_MEMORY;
        st = ds_engine_decode_step(eng, cur_tok, logits_dst);
        if (st == DS_OK) {
            float bv = logits_dst[0];
            int32_t bi = 0;
            int v;
            for (v = 1; v < cfg->vocab; v++) {
                if (logits_dst[v] > bv) { bv = logits_dst[v]; bi = (int32_t)v; }
            }
            out_emitted[0] = bi;
            *out_n_emitted = 1;
        }
        if (!out_bonus_logits) free(logits_dst);
        return st;
    }

    v_len = 1 + draft_k;
    if (eng->seq_len + v_len > cfg->max_seq || v_len > cfg->max_chunk || cur_tok < 0 || cur_tok >= cfg->vocab) {
        return DS_ERR_ARG;
    }
    verify_toks[0] = cur_tok;
    for (k = 0; k < draft_k; k++) {
        if (draft_ids[k] < 0 || draft_ids[k] >= cfg->vocab) return DS_ERR_ARG;
        verify_toks[1 + k] = draft_ids[k];
    }
    start_pos = eng->seq_len;

    st = ds_save_speculative_backup(eng, start_pos, v_len);
    if (st != DS_OK) return st;

    st = ds_seed_prev_tap_if_needed(eng, start_pos);
    if (st != DS_OK) return st;

    st = dsg_upload(eng->tok_ids_buf, 0, verify_toks, (size_t)v_len * sizeof(int32_t), eng->stream);
    if (st != DS_OK) return st;
    {
        DsGpuArg eargs[8];
        eargs[0] = dsg_arg_int(v_len);
        eargs[1] = dsg_arg_int(cfg->dim);
        eargs[2] = dsg_arg_int(eng->embed.qtype);
        eargs[3] = dsg_arg_view(eng->tok_ids_buf, 0, v_len);
        eargs[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
        eargs[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
        eargs[6] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)v_len * 4 * cfg->dim);
        eargs[7] = dsg_arg_view(eng->carry_a, 0, (int64_t)v_len * 4);
        st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], v_len,
                        G_DSK_THREADS[DSK_EMBED_HC_INIT], eargs, 8);
        if (st != DS_OK) return st;
    }

    st = ds_run_layers_fast(eng, verify_toks, start_pos, v_len, NULL, NULL);
    if (st != DS_OK) return st;
    st = ds_readout_batch(eng, v_len, eng->x_hc_a, eng->carry_a, greedy_ids, -1, NULL);
    if (st != DS_OK) return st;
    m = 0;
    while (m < draft_k && greedy_ids[m] == draft_ids[m]) {
        out_emitted[m] = greedy_ids[m];
        m++;
    }
    out_emitted[m] = greedy_ids[m];
    *out_n_emitted = m + 1;
    if (out_bonus_logits) {
        st = ds_readout_slot(eng, m, eng->x_hc_a, eng->carry_a, out_bonus_logits);
        if (st != DS_OK) return st;
    }
    return ds_engine_pp_commit_speculative(eng, verify_toks, 1 + m, v_len);
}

static int ds_find_kv_owner_slot(const DsModelConfig *cfg, int source_layer) {
    int k;
    for (k = 0; k < DS_KV_OWNERS; k++) {
        if (cfg->kv_sources[k] == source_layer) return k;
    }
    return -1;
}

static int ds_find_idx_owner_slot(const DsModelConfig *cfg, int source_layer) {
    int k;
    for (k = 0; k < DS_INDEX_OWNERS; k++) {
        if (cfg->index_sources[k] == source_layer) return k;
    }
    return -1;
}

typedef struct {
    uint64_t dev_ptr;
    uint32_t pack_off;
    uint32_t byte_len;
} DsPpSgOp;

size_t ds_engine_pp_max_frame_bytes(const DsEngine *eng, int max_batch_tokens) {
    int max_w = 0, c;
    if (!eng || max_batch_tokens < 1) return 0;
    for (c = 1; c < eng->cfg.layers; c++) {
        int w = (int)ds_coax_split_message_words(eng->cfg.max_seq, c);
        if (w > max_w) max_w = w;
    }
    return (size_t)max_batch_tokens * (size_t)max_w * sizeof(uint32_t);
}

DsStatus ds_engine_pp_forward(
    DsEngine *eng,
    uint64_t model_tag,
    const int32_t *token_ids,
    int n_tokens,
    int is_speculative,
    const uint8_t *in_wire,
    size_t in_wire_len,
    uint8_t *out_wire,
    size_t out_wire_cap,
    size_t *out_wire_len,
    int32_t *out_greedy_ids,
    float *out_last_logits
) {
    const DsModelConfig *cfg;
    int start_pos, t, p;
    DsStatus st;

    if (!eng || n_tokens < 1 || n_tokens > eng->cfg.max_chunk) return DS_ERR_ARG;
    cfg = &eng->cfg;
    if (eng->seq_len + n_tokens > cfg->max_seq) {
        ds_set_err("pp_forward seq_len %d + %d exceeds max_seq %d", eng->seq_len, n_tokens, cfg->max_seq);
        return DS_ERR_ARG;
    }
    if (is_speculative && n_tokens > DS_MAX_SPEC_TOK) return DS_ERR_ARG;
    start_pos = eng->seq_len;

    /* 1. Validate incoming #authority flash-split.coax frames BEFORE mutating any stage state! */
    if (eng->layer_start > 0) {
        int in_words = (int)ds_coax_split_message_words(cfg->max_seq, eng->layer_start);
        int32_t kinds[8], sources[8], pwords[8], offsets[8];
        int n_parts;
        size_t need_in_b;
        const uint32_t *w32;
        if (in_words <= 0 || !in_wire) {
            ds_set_err("invalid incoming PP cut=%d or null in_wire", eng->layer_start);
            return DS_ERR_ADMIT;
        }
        need_in_b = (size_t)n_tokens * (size_t)in_words * sizeof(uint32_t);
        if (in_wire_len != need_in_b || ((uintptr_t)in_wire & 3u) != 0u) {
            ds_set_err("PP cut=%d wire size/alignment mismatch (got %zu, expected %zu)",
                       eng->layer_start, in_wire_len, need_in_b);
            return DS_ERR_ADMIT;
        }
        w32 = (const uint32_t *)in_wire;
        for (t = 0; t < n_tokens; t++) {
            coax_v_u32 vw = { (uint32_t *)(uintptr_t)(w32 + (size_t)t * (size_t)in_words), in_words };
            int rf = (int)ds_coax_split_check(cfg->max_seq, model_tag, eng->layer_start, start_pos + t, vw);
            if (rf != 0) {
                ds_set_err("ds_coax_split_check refused PP cut=%d step=%d refusal=%d",
                           eng->layer_start, start_pos + t, rf);
                return DS_ERR_ADMIT;
            }
        }
        n_parts = (int)ds_coax_split_layout_info(
            cfg->max_seq, eng->layer_start,
            (coax_v_s32){ kinds, 8 }, (coax_v_s32){ sources, 8 },
            (coax_v_s32){ pwords, 8 }, (coax_v_s32){ offsets, 8 }
        );
        if (n_parts <= 0) return DS_ERR_ADMIT;

        /* Save speculative backup only AFTER #authority wire check passes! */
        if (is_speculative) {
            st = ds_save_speculative_backup(eng, start_pos, n_tokens);
            if (st != DS_OK) return st;
        } else {
            eng->spec_pending_pos = -1;
            eng->spec_pending_ntok = 0;
        }

        /* Unpack all parts across `n_tokens` and upload in a single coalesced SPDM DMA when `pp_sg_kernel` is available! */
        if (eng->pp_sg_kernel && n_tokens <= 16) {
            size_t max_pk = 4096u + in_wire_len + 4096u;
            DsPpSgOp *ops;
            int n_ops = 0;
            uint32_t pk_cur = 0;
            st = ds_ensure_pp_scratch(eng, max_pk);
            if (st != DS_OK) return st;
            st = ds_ensure_pp_io(eng, max_pk);
            if (st != DS_OK) return st;
            ops = (DsPpSgOp *)eng->h_pp_scratch;

            #define DS_PP_IN_ADD(DPTR, SRC, BLEN) do { \
                uint32_t bl_ = (uint32_t)(BLEN); \
                if (bl_ > 0u) { \
                    pk_cur = (pk_cur + 3u) & ~3u; \
                    memcpy(eng->h_pp_scratch + 4096u + pk_cur, (SRC), bl_); \
                    ops[n_ops].dev_ptr = (DPTR); \
                    ops[n_ops].pack_off = pk_cur; \
                    ops[n_ops].byte_len = bl_; \
                    n_ops++; \
                    pk_cur += bl_; \
                } \
            } while (0)

            for (p = 0; p < n_parts; p++) {
                int kind = (int)kinds[p], src_l = (int)sources[p], off_w = (int)offsets[p];
                if (kind == 0) {
                    size_t one_b = 4u * (size_t)cfg->dim * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_IN_ADD(dsg_buf_u64(eng->x_hc_a, (size_t)t * one_b),
                                     w32 + (size_t)t * (size_t)in_words + off_w, one_b);
                    }
                } else if (kind == 1) {
                    size_t one_b = 4u * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_IN_ADD(dsg_buf_u64(eng->carry_a, (size_t)t * one_b),
                                     w32 + (size_t)t * (size_t)in_words + off_w, one_b);
                    }
                } else if (kind == 2) {
                    if (src_l >= eng->layer_start && src_l < eng->layer_end) {
                        for (t = 0; t < n_tokens; t++) {
                            memcpy(eng->h_pp_engram_rows + (size_t)t * 24u,
                                   w32 + (size_t)t * (size_t)in_words + off_w, 24u * sizeof(int32_t));
                        }
                        eng->layers[src_l].override_engram_rows24 = eng->h_pp_engram_rows;
                    }
                } else if (kind == 3 || kind == 4) {
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        size_t d_row = (kind == 3) ? (size_t)(cfg->head_dim / 2) : (size_t)(cfg->idx_dim / 2);
                        size_t s_row = (kind == 3) ? (size_t)(cfg->head_dim / 16) : (size_t)(cfg->idx_dim / 32);
                        DsGpuBuf dbuf = (kind == 3) ? eng->kv_owners[ow].comp_data : eng->kv_owners[ow].key_data;
                        DsGpuBuf sbuf = (kind == 3) ? eng->kv_owners[ow].comp_scales : eng->kv_owners[ow].key_scales;
                        for (t = 0; t < n_tokens; t++) {
                            const uint32_t *pw = w32 + (size_t)t * (size_t)in_words + off_w;
                            if (pw[0] > 0u) {
                                size_t row = (size_t)(pw[0] - 1u);
                                const uint8_t *pb = (const uint8_t *)(pw + 1);
                                if (row < (size_t)eng->kv_owners[ow].comp_cap) {
                                    DS_PP_IN_ADD(dsg_buf_u64(dbuf, row * d_row), pb, d_row);
                                    DS_PP_IN_ADD(dsg_buf_u64(sbuf, row * s_row), pb + d_row, s_row);
                                }
                            }
                        }
                    }
                } else if (kind == 5) {
                    int io = ds_find_idx_owner_slot(cfg, src_l);
                    if (io >= 0) {
                        size_t pick_one = (size_t)cfg->topk * sizeof(int32_t);
                        for (t = 0; t < n_tokens; t++) {
                            const uint32_t *pw = w32 + (size_t)t * (size_t)in_words + off_w;
                            DS_PP_IN_ADD(dsg_buf_u64(eng->idx_owners[io].counts_buf, (size_t)t * 4u), pw, 4u);
                            DS_PP_IN_ADD(dsg_buf_u64(eng->idx_owners[io].picks_buf, (size_t)t * pick_one), pw + 1, pick_one);
                        }
                    }
                } else if (kind == 6) {
                    int ow20 = ds_find_kv_owner_slot(cfg, 20);
                    size_t cap20 = (ow20 >= 0) ? (size_t)eng->kv_owners[ow20].comp_cap : (size_t)cfg->max_seq;
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_IN_ADD(dsg_buf_u64(eng->cand_mask_buf, (size_t)t * cap20),
                                     w32 + (size_t)t * (size_t)in_words + off_w, cap20);
                    }
                }
            }
            #undef DS_PP_IN_ADD
            if (n_ops > 0) {
                DsGpuArg sga[2];
                size_t up_b = 4096u + (size_t)pk_cur;
                if (dsg_upload(eng->pp_io_buf, 0, eng->h_pp_scratch, up_b, eng->stream) != DS_OK) return DS_ERR_DEVICE;
                sga[0] = dsg_arg_int(0);
                sga[1] = dsg_arg_view(eng->pp_io_buf, 0, (int64_t)up_b);
                if (dsg_launch(eng->stream, eng->pp_sg_kernel, n_ops, 256, sga, 2) != DS_OK) return DS_ERR_DEVICE;
            }
        } else {
            size_t res_b = (size_t)n_tokens * 4u * (size_t)cfg->dim * sizeof(float);
            size_t car_b = (size_t)n_tokens * 4u * sizeof(float);
            size_t pick_b = (size_t)n_tokens * (size_t)cfg->topk * sizeof(int32_t);
            size_t cnt_b = (size_t)n_tokens * sizeof(int32_t);
            size_t mask_b = (size_t)n_tokens * (size_t)cfg->max_seq;
            size_t idx_stride = ((cnt_b + pick_b) + 15u) & ~(size_t)15u;
            size_t idx_base = res_b + car_b;
            size_t mask_base = idx_base + 8u * idx_stride;
            size_t ck_tok_b = 512u;
            size_t ck_base_in = mask_base + mask_b;
            size_t need_sc = ck_base_in + 8u * (size_t)n_tokens * ck_tok_b + 4096u;
            st = ds_ensure_pp_scratch(eng, need_sc);
            if (st != DS_OK) return st;

            for (p = 0; p < n_parts; p++) {
                int kind = (int)kinds[p];
                int src_l = (int)sources[p];
                int off_w = (int)offsets[p];
                if (kind == 0) { /* DstKind.residual */
                    size_t one_b = 4u * (size_t)cfg->dim * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(eng->h_pp_scratch + (size_t)t * one_b,
                               w32 + (size_t)t * (size_t)in_words + off_w, one_b);
                    }
                    st = dsg_upload(eng->x_hc_a, 0, eng->h_pp_scratch, res_b, eng->stream);
                    if (st != DS_OK) return st;
                } else if (kind == 1) { /* DstKind.carry */
                    size_t one_b = 4u * sizeof(float);
                    uint8_t *car_dst = eng->h_pp_scratch + res_b;
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(car_dst + (size_t)t * one_b,
                               w32 + (size_t)t * (size_t)in_words + off_w, one_b);
                    }
                    st = dsg_upload(eng->carry_a, 0, car_dst, car_b, eng->stream);
                    if (st != DS_OK) return st;
                } else if (kind == 2) { /* DstKind.engram */
                    if (src_l >= eng->layer_start && src_l < eng->layer_end) {
                        for (t = 0; t < n_tokens; t++) {
                            memcpy(eng->h_pp_engram_rows + (size_t)t * 24u,
                                   w32 + (size_t)t * (size_t)in_words + off_w, 24u * sizeof(int32_t));
                        }
                        eng->layers[src_l].override_engram_rows24 = eng->h_pp_engram_rows;
                    }
                } else if (kind == 3) { /* DstKind.comp */
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        size_t cd_row = (size_t)(cfg->head_dim / 2);
                        size_t cs_row = (size_t)(cfg->head_dim / 16);
                        for (t = 0; t < n_tokens; t++) {
                            const uint32_t *pw = w32 + (size_t)t * (size_t)in_words + off_w;
                            if (pw[0] > 0u) {
                                size_t row = (size_t)(pw[0] - 1u);
                                const uint8_t *pb = (const uint8_t *)(pw + 1);
                                if (row < (size_t)eng->kv_owners[ow].comp_cap) {
                                    uint8_t *pin = eng->h_pp_scratch + ck_base_in + ((size_t)p * (size_t)n_tokens + (size_t)t) * ck_tok_b;
                                    memcpy(pin, pb, cd_row + cs_row);
                                    if (dsg_upload(eng->kv_owners[ow].comp_data, row * cd_row, pin, cd_row, eng->stream) != DS_OK ||
                                        dsg_upload(eng->kv_owners[ow].comp_scales, row * cs_row, pin + cd_row, cs_row, eng->stream) != DS_OK) {
                                        return DS_ERR_DEVICE;
                                    }
                                }
                            }
                        }
                    }
                } else if (kind == 4) { /* DstKind.keys */
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        size_t kd_row = (size_t)(cfg->idx_dim / 2);
                        size_t ks_row = (size_t)(cfg->idx_dim / 32);
                        for (t = 0; t < n_tokens; t++) {
                            const uint32_t *pw = w32 + (size_t)t * (size_t)in_words + off_w;
                            if (pw[0] > 0u) {
                                size_t row = (size_t)(pw[0] - 1u);
                                const uint8_t *pb = (const uint8_t *)(pw + 1);
                                if (row < (size_t)eng->kv_owners[ow].comp_cap) {
                                    uint8_t *pin = eng->h_pp_scratch + ck_base_in + ((size_t)p * (size_t)n_tokens + (size_t)t) * ck_tok_b;
                                    memcpy(pin, pb, kd_row + ks_row);
                                    if (dsg_upload(eng->kv_owners[ow].key_data, row * kd_row, pin, kd_row, eng->stream) != DS_OK ||
                                        dsg_upload(eng->kv_owners[ow].key_scales, row * ks_row, pin + kd_row, ks_row, eng->stream) != DS_OK) {
                                        return DS_ERR_DEVICE;
                                    }
                                }
                            }
                        }
                    }
                } else if (kind == 5) { /* DstKind.index */
                    int io = ds_find_idx_owner_slot(cfg, src_l);
                    if (io >= 0) {
                        uint8_t *slot_p = eng->h_pp_scratch + idx_base + (size_t)p * idx_stride;
                        int32_t *h_cnt = (int32_t *)slot_p;
                        int32_t *h_pck = (int32_t *)(slot_p + cnt_b);
                        for (t = 0; t < n_tokens; t++) {
                            const uint32_t *pw = w32 + (size_t)t * (size_t)in_words + off_w;
                            h_cnt[t] = (int32_t)pw[0];
                            memcpy(h_pck + (size_t)t * (size_t)cfg->topk, pw + 1,
                                   (size_t)cfg->topk * sizeof(int32_t));
                        }
                        if (dsg_upload(eng->idx_owners[io].counts_buf, 0, h_cnt, cnt_b, eng->stream) != DS_OK ||
                            dsg_upload(eng->idx_owners[io].picks_buf, 0, h_pck, pick_b, eng->stream) != DS_OK) {
                            return DS_ERR_DEVICE;
                        }
                    }
                } else if (kind == 6) { /* DstKind.mask */
                    int ow20 = ds_find_kv_owner_slot(cfg, 20);
                    size_t cap20 = (ow20 >= 0) ? (size_t)eng->kv_owners[ow20].comp_cap : (size_t)cfg->max_seq;
                    uint8_t *mdst = eng->h_pp_scratch + mask_base;
                    for (t = 0; t < n_tokens; t++) {
                        const uint8_t *pb = (const uint8_t *)(w32 + (size_t)t * (size_t)in_words + off_w);
                        memcpy(mdst + (size_t)t * cap20, pb, cap20);
                    }
                    st = dsg_upload(eng->cand_mask_buf, 0, mdst, (size_t)n_tokens * cap20, eng->stream);
                    if (st != DS_OK) return st;
                }
            }
            if (dsg_sync(eng->stream) != DS_OK) return DS_ERR_DEVICE;
        }
    } else {
        /* First stage (`layer_start == 0`): validate `token_ids` and embed! */
        if (!token_ids || !eng->has_embed) return DS_ERR_ARG;
        for (t = 0; t < n_tokens; t++) {
            if (token_ids[t] < 0 || token_ids[t] >= cfg->vocab) return DS_ERR_ARG;
        }
        if (is_speculative) {
            st = ds_save_speculative_backup(eng, start_pos, n_tokens);
            if (st != DS_OK) return st;
        } else {
            eng->spec_pending_pos = -1;
            eng->spec_pending_ntok = 0;
        }
        st = dsg_upload(eng->tok_ids_buf, 0, token_ids, (size_t)n_tokens * sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;
        {
            DsGpuArg eargs[8];
            eargs[0] = dsg_arg_int(n_tokens);
            eargs[1] = dsg_arg_int(cfg->dim);
            eargs[2] = dsg_arg_int(eng->embed.qtype);
            eargs[3] = dsg_arg_view(eng->tok_ids_buf, 0, n_tokens);
            eargs[4] = dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count);
            eargs[5] = dsg_arg_view(eng->grids_buf, 0, 4384);
            eargs[6] = dsg_arg_view(eng->x_hc_a, 0, (int64_t)n_tokens * 4 * cfg->dim);
            eargs[7] = dsg_arg_view(eng->carry_a, 0, (int64_t)n_tokens * 4);
            st = dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], n_tokens,
                            G_DSK_THREADS[DSK_EMBED_HC_INIT], eargs, 8);
            if (st != DS_OK) return st;
        }
    }

    /* 2. Seed `start_pos - 1` into `mtp_win_kv` before `L37..L39` overwrite `taps_bf16`. */
    if (eng->dspark.active && start_pos > 0) {
        st = ds_seed_prev_tap_if_needed(eng, start_pos);
        if (st != DS_OK) return st;
    }

    /* 3. Execute `[layer_start .. layer_end)` on GPU! */
    st = ds_run_layers_fast(eng, token_ids, start_pos, n_tokens, NULL, NULL);
    if (st != DS_OK) return st;

    /* 4. Pack outgoing #authority flash-split.coax frames when `layer_end < cfg->layers`. */
    if (eng->layer_end < cfg->layers) {
        int out_words = (int)ds_coax_split_message_words(cfg->max_seq, eng->layer_end);
        int32_t kinds[8], sources[8], pwords[8], offsets[8];
        int n_parts;
        size_t need_out_b;
        uint32_t *w32;
        if (out_words <= 0 || !out_wire || !out_wire_len) return DS_ERR_ARG;
        need_out_b = (size_t)n_tokens * (size_t)out_words * sizeof(uint32_t);
        if (out_wire_cap < need_out_b || ((uintptr_t)out_wire & 3u) != 0u) {
            ds_set_err("out_wire_cap %zu too small for %zu or unaligned", out_wire_cap, need_out_b);
            return DS_ERR_ARG;
        }
        w32 = (uint32_t *)out_wire;
        n_parts = (int)ds_coax_split_layout_info(
            cfg->max_seq, eng->layer_end,
            (coax_v_s32){ kinds, 8 }, (coax_v_s32){ sources, 8 },
            (coax_v_s32){ pwords, 8 }, (coax_v_s32){ offsets, 8 }
        );
        if (n_parts <= 0) return DS_ERR_ADMIT;

        for (t = 0; t < n_tokens; t++) {
            coax_v_u32 vw = { w32 + (size_t)t * (size_t)out_words, out_words };
            if (ds_coax_split_frame(cfg->max_seq, model_tag, eng->layer_end, start_pos + t, vw) != out_words) {
                return DS_ERR_ADMIT;
            }
        }

        if (eng->pp_sg_kernel && n_tokens <= 16) {
            size_t max_pk = 4096u + need_out_b + 4096u;
            DsPpSgOp *ops;
            uint32_t host_woff[256];
            int n_ops = 0, i;
            uint32_t pk_cur = 0;
            st = ds_ensure_pp_scratch(eng, max_pk);
            if (st != DS_OK) return st;
            st = ds_ensure_pp_io(eng, max_pk);
            if (st != DS_OK) return st;
            ops = (DsPpSgOp *)eng->h_pp_scratch;

            #define DS_PP_OUT_ADD(DPTR, DST_PTR, BLEN) do { \
                uint32_t bl_ = (uint32_t)(BLEN); \
                if (bl_ > 0u) { \
                    pk_cur = (pk_cur + 3u) & ~3u; \
                    ops[n_ops].dev_ptr = (DPTR); \
                    ops[n_ops].pack_off = pk_cur; \
                    ops[n_ops].byte_len = bl_; \
                    host_woff[n_ops] = (uint32_t)((const uint8_t *)(DST_PTR) - out_wire); \
                    n_ops++; \
                    pk_cur += bl_; \
                } \
            } while (0)

            for (p = 0; p < n_parts; p++) {
                int kind = (int)kinds[p], src_l = (int)sources[p], off_w = (int)offsets[p];
                if (kind == 0) {
                    size_t one_b = 4u * (size_t)cfg->dim * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_OUT_ADD(dsg_buf_u64(eng->x_hc_a, (size_t)t * one_b),
                                      w32 + (size_t)t * (size_t)out_words + off_w, one_b);
                    }
                } else if (kind == 1) {
                    size_t one_b = 4u * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_OUT_ADD(dsg_buf_u64(eng->carry_a, (size_t)t * one_b),
                                      w32 + (size_t)t * (size_t)out_words + off_w, one_b);
                    }
                } else if (kind == 2) {
                    int sp = (src_l >= 10) ? 1 : 0;
                    int tot_r = (cfg->engram_rows_per_slot[sp] > 0) ? cfg->engram_rows_per_slot[sp] : cfg->engram_rows_total;
                    if (!token_ids) return DS_ERR_ARG;
                    ds_compute_engram_rows24_span(eng, token_ids, start_pos, NULL, 0, n_tokens, sp, tot_r, eng->h_pp_engram_rows);
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(w32 + (size_t)t * (size_t)out_words + off_w,
                               eng->h_pp_engram_rows + (size_t)t * 24u, 24u * sizeof(int32_t));
                    }
                } else if (kind == 3 || kind == 4) {
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        int r = eng->kv_owners[ow].ratio > 0 ? eng->kv_owners[ow].ratio : 1;
                        size_t d_row = (kind == 3) ? (size_t)(cfg->head_dim / 2) : (size_t)(cfg->idx_dim / 2);
                        size_t s_row = (kind == 3) ? (size_t)(cfg->head_dim / 16) : (size_t)(cfg->idx_dim / 32);
                        DsGpuBuf dbuf = (kind == 3) ? eng->kv_owners[ow].comp_data : eng->kv_owners[ow].key_data;
                        DsGpuBuf sbuf = (kind == 3) ? eng->kv_owners[ow].comp_scales : eng->kv_owners[ow].key_scales;
                        for (t = 0; t < n_tokens; t++) {
                            int pos = start_pos + t;
                            int ready = (r == 1) || ((pos & 1) == 1);
                            uint32_t *pw = w32 + (size_t)t * (size_t)out_words + off_w;
                            if (ready) {
                                size_t row = (size_t)(pos / r);
                                uint8_t *pb = (uint8_t *)(pw + 1);
                                pw[0] = (uint32_t)(row + 1u);
                                DS_PP_OUT_ADD(dsg_buf_u64(dbuf, row * d_row), pb, d_row);
                                DS_PP_OUT_ADD(dsg_buf_u64(sbuf, row * s_row), pb + d_row, s_row);
                            } else {
                                pw[0] = 0u;
                            }
                        }
                    }
                } else if (kind == 5) {
                    int io = ds_find_idx_owner_slot(cfg, src_l);
                    if (io >= 0) {
                        size_t pick_one = (size_t)cfg->topk * sizeof(int32_t);
                        for (t = 0; t < n_tokens; t++) {
                            uint32_t *pw = w32 + (size_t)t * (size_t)out_words + off_w;
                            DS_PP_OUT_ADD(dsg_buf_u64(eng->idx_owners[io].counts_buf, (size_t)t * 4u), pw, 4u);
                            DS_PP_OUT_ADD(dsg_buf_u64(eng->idx_owners[io].picks_buf, (size_t)t * pick_one), pw + 1, pick_one);
                        }
                    }
                } else if (kind == 6) {
                    int ow20 = ds_find_kv_owner_slot(cfg, 20);
                    size_t cap20 = (ow20 >= 0) ? (size_t)eng->kv_owners[ow20].comp_cap : (size_t)cfg->max_seq;
                    for (t = 0; t < n_tokens; t++) {
                        DS_PP_OUT_ADD(dsg_buf_u64(eng->cand_mask_buf, (size_t)t * cap20),
                                      w32 + (size_t)t * (size_t)out_words + off_w, cap20);
                    }
                }
            }
            #undef DS_PP_OUT_ADD
            if (n_ops > 0) {
                DsGpuArg sga[2];
                size_t op_b = (size_t)n_ops * sizeof(DsPpSgOp);
                size_t tot_io = 4096u + (size_t)pk_cur;
                if (dsg_upload(eng->pp_io_buf, 0, eng->h_pp_scratch, op_b, eng->stream) != DS_OK) return DS_ERR_DEVICE;
                sga[0] = dsg_arg_int(1);
                sga[1] = dsg_arg_view(eng->pp_io_buf, 0, (int64_t)tot_io);
                if (dsg_launch(eng->stream, eng->pp_sg_kernel, n_ops, 256, sga, 2) != DS_OK ||
                    dsg_download(eng->h_pp_scratch + 4096u, eng->pp_io_buf, 4096u, pk_cur, eng->stream) != DS_OK ||
                    dsg_sync(eng->stream) != DS_OK) {
                    return DS_ERR_DEVICE;
                }
                for (i = 0; i < n_ops; i++) {
                    memcpy(out_wire + host_woff[i], eng->h_pp_scratch + 4096u + ops[i].pack_off, ops[i].byte_len);
                }
            }
        } else {
            size_t res_b = (size_t)n_tokens * 4u * (size_t)cfg->dim * sizeof(float);
            size_t car_b = (size_t)n_tokens * 4u * sizeof(float);
            size_t pick_b = (size_t)n_tokens * (size_t)cfg->topk * sizeof(int32_t);
            size_t cnt_b = (size_t)n_tokens * sizeof(int32_t);
            size_t mask_b = (size_t)n_tokens * (size_t)cfg->max_seq;
            size_t idx_stride = ((cnt_b + pick_b) + 15u) & ~(size_t)15u;
            size_t idx_base = res_b + car_b;
            size_t mask_base = idx_base + 8u * idx_stride;
            size_t ck_tok_b = 512u;
            size_t ck_base = mask_base + mask_b;
            st = ds_ensure_pp_scratch(eng, ck_base + 8u * (size_t)n_tokens * ck_tok_b + 4096u);
            if (st != DS_OK) return st;

            /* Queue ALL outbound cut downloads asynchronously into pinned `h_pp_scratch` first, then sync ONCE! */
            if (dsg_download(eng->h_pp_scratch, eng->x_hc_a, 0, res_b, eng->stream) != DS_OK ||
                dsg_download(eng->h_pp_scratch + res_b, eng->carry_a, 0, car_b, eng->stream) != DS_OK) {
                return DS_ERR_DEVICE;
            }
            for (p = 0; p < n_parts; p++) {
                int kind = (int)kinds[p];
                int src_l = (int)sources[p];
                int off_w = (int)offsets[p];
                if (kind == 3 || kind == 4) {
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        int r = eng->kv_owners[ow].ratio > 0 ? eng->kv_owners[ow].ratio : 1;
                        size_t d_row = (kind == 3) ? (size_t)(cfg->head_dim / 2) : (size_t)(cfg->idx_dim / 2);
                        size_t s_row = (kind == 3) ? (size_t)(cfg->head_dim / 16) : (size_t)(cfg->idx_dim / 32);
                        DsGpuBuf dbuf = (kind == 3) ? eng->kv_owners[ow].comp_data : eng->kv_owners[ow].key_data;
                        DsGpuBuf sbuf = (kind == 3) ? eng->kv_owners[ow].comp_scales : eng->kv_owners[ow].key_scales;
                        for (t = 0; t < n_tokens; t++) {
                            int pos = start_pos + t;
                            int ready = (r == 1) || ((pos & 1) == 1);
                            uint32_t *pw = w32 + (size_t)t * (size_t)out_words + off_w;
                            if (ready) {
                                size_t row = (size_t)(pos / r);
                                uint8_t *pin = eng->h_pp_scratch + ck_base + ((size_t)p * (size_t)n_tokens + (size_t)t) * ck_tok_b;
                                pw[0] = (uint32_t)(row + 1u);
                                if (dsg_download(pin, dbuf, row * d_row, d_row, eng->stream) != DS_OK ||
                                    dsg_download(pin + d_row, sbuf, row * s_row, s_row, eng->stream) != DS_OK) {
                                    return DS_ERR_DEVICE;
                                }
                            } else {
                                pw[0] = 0u;
                            }
                        }
                    }
                } else if (kind == 5) {
                    int io = ds_find_idx_owner_slot(cfg, src_l);
                    if (io >= 0) {
                        uint8_t *slot_p = eng->h_pp_scratch + idx_base + (size_t)p * idx_stride;
                        if (dsg_download(slot_p, eng->idx_owners[io].counts_buf, 0, cnt_b, eng->stream) != DS_OK ||
                            dsg_download(slot_p + cnt_b, eng->idx_owners[io].picks_buf, 0, pick_b, eng->stream) != DS_OK) {
                            return DS_ERR_DEVICE;
                        }
                    }
                } else if (kind == 6) {
                    int ow20 = ds_find_kv_owner_slot(cfg, 20);
                    size_t cap20 = (ow20 >= 0) ? (size_t)eng->kv_owners[ow20].comp_cap : (size_t)cfg->max_seq;
                    if (dsg_download(eng->h_pp_scratch + mask_base, eng->cand_mask_buf, 0, (size_t)n_tokens * cap20, eng->stream) != DS_OK) {
                        return DS_ERR_DEVICE;
                    }
                }
            }
            if (dsg_sync(eng->stream) != DS_OK) return DS_ERR_DEVICE;

            for (p = 0; p < n_parts; p++) {
                int kind = (int)kinds[p];
                int src_l = (int)sources[p];
                int off_w = (int)offsets[p];
                if (kind == 0) {
                    size_t one_b = 4u * (size_t)cfg->dim * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(w32 + (size_t)t * (size_t)out_words + off_w,
                               eng->h_pp_scratch + (size_t)t * one_b, one_b);
                    }
                } else if (kind == 1) {
                    size_t one_b = 4u * sizeof(float);
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(w32 + (size_t)t * (size_t)out_words + off_w,
                               eng->h_pp_scratch + res_b + (size_t)t * one_b, one_b);
                    }
                } else if (kind == 2) {
                    int sp = (src_l >= 10) ? 1 : 0;
                    int tot_r = (cfg->engram_rows_per_slot[sp] > 0) ? cfg->engram_rows_per_slot[sp] : cfg->engram_rows_total;
                    if (!token_ids) return DS_ERR_ARG;
                    ds_compute_engram_rows24_span(eng, token_ids, start_pos, NULL, 0, n_tokens, sp, tot_r, eng->h_pp_engram_rows);
                    for (t = 0; t < n_tokens; t++) {
                        memcpy(w32 + (size_t)t * (size_t)out_words + off_w,
                               eng->h_pp_engram_rows + (size_t)t * 24u, 24u * sizeof(int32_t));
                    }
                } else if (kind == 3 || kind == 4) {
                    int ow = ds_find_kv_owner_slot(cfg, src_l);
                    if (ow >= 0) {
                        size_t d_row = (kind == 3) ? (size_t)(cfg->head_dim / 2) : (size_t)(cfg->idx_dim / 2);
                        size_t s_row = (kind == 3) ? (size_t)(cfg->head_dim / 16) : (size_t)(cfg->idx_dim / 32);
                        for (t = 0; t < n_tokens; t++) {
                            uint32_t *pw = w32 + (size_t)t * (size_t)out_words + off_w;
                            if (pw[0] > 0u) {
                                const uint8_t *pin = eng->h_pp_scratch + ck_base + ((size_t)p * (size_t)n_tokens + (size_t)t) * ck_tok_b;
                                memcpy(pw + 1, pin, d_row + s_row);
                            }
                        }
                    }
                } else if (kind == 5) {
                    int io = ds_find_idx_owner_slot(cfg, src_l);
                    if (io >= 0) {
                        uint8_t *slot_p = eng->h_pp_scratch + idx_base + (size_t)p * idx_stride;
                        const int32_t *h_cnt = (const int32_t *)slot_p;
                        const int32_t *h_pck = (const int32_t *)(slot_p + cnt_b);
                        for (t = 0; t < n_tokens; t++) {
                            uint32_t *pw = w32 + (size_t)t * (size_t)out_words + off_w;
                            pw[0] = (uint32_t)h_cnt[t];
                            memcpy(pw + 1, h_pck + (size_t)t * (size_t)cfg->topk,
                                   (size_t)cfg->topk * sizeof(int32_t));
                        }
                    }
                } else if (kind == 6) {
                    int ow20 = ds_find_kv_owner_slot(cfg, 20);
                    size_t cap20 = (ow20 >= 0) ? (size_t)eng->kv_owners[ow20].comp_cap : (size_t)cfg->max_seq;
                    for (t = 0; t < n_tokens; t++) {
                        uint8_t *pb = (uint8_t *)(w32 + (size_t)t * (size_t)out_words + off_w);
                        memcpy(pb, eng->h_pp_scratch + mask_base + (size_t)t * cap20, cap20);
                    }
                }
            }
        }

        for (t = 0; t < n_tokens; t++) {
            coax_v_u32 vw = { w32 + (size_t)t * (size_t)out_words, out_words };
            (void)ds_coax_split_seal(vw);
        }
        *out_wire_len = need_out_b;
    } else if (out_wire_len) {
        *out_wire_len = 0u;
    }

    /* 5. Final-stage readout (`layer_end == cfg->layers && has_readout`). */
    if (eng->layer_end == cfg->layers && eng->has_readout && (out_greedy_ids || out_last_logits)) {
        st = ds_readout_batch(eng, n_tokens, eng->x_hc_a, eng->carry_a,
                              out_greedy_ids, n_tokens - 1, out_last_logits);
        if (st != DS_OK) return st;
    }

    /* 6. Commit non-speculative step state (`is_speculative == 0`). */
    if (!is_speculative) {
        if (eng->dspark.active) {
            st = ds_dspark_seed_taps_span(eng, start_pos, n_tokens, 1);
            if (st != DS_OK) return st;
        }
        if (eng->has_embed && token_ids) {
            ds_advance_engram_history(eng, token_ids, n_tokens);
        } else {
            eng->seq_len += n_tokens;
            if (eng->seq_len > eng->max_seq_touched) eng->max_seq_touched = eng->seq_len;
        }
        if (n_tokens > 1) eng->stats.prefill_tokens_total += (uint64_t)n_tokens;
        return dsg_sync(eng->stream);
    }

    return DS_OK;
}

/* ---- Device VRAM Query & Reusable GPU Maya-S Superblock Quantizer ---- */

DsStatus ds_query_device_vram_bytes(size_t *out_total_bytes, int *out_unified) {
    size_t tot = 0;
    int uni = 0;
    DsStatus st = dsg_open_device(&tot, &uni);
    if (st != DS_OK) return st;
    if (out_total_bytes) *out_total_bytes = tot;
    if (out_unified) *out_unified = uni;
    return DS_OK;
}

struct DsGpuQuantizer {
    DsGpuModule module;
    DsGpuKernel kernels[DSK_COUNT];
    DsGpuStream stream;
    DsGpuBuf grids_buf;
    DsGpuBuf src_w_buf;
    DsGpuBuf src_sc_buf;
    DsGpuBuf imp_buf;
    DsGpuBuf dst_w_buf;
    size_t max_src_w;
    size_t max_src_sc;
    size_t max_dst_w;
};

void ds_quantizer_close(DsGpuQuantizer *q) {
    if (!q) return;
    if (q->stream) (void)dsg_sync(q->stream);
    dsg_free(q->grids_buf);
    dsg_free(q->src_w_buf);
    dsg_free(q->src_sc_buf);
    dsg_free(q->imp_buf);
    dsg_free(q->dst_w_buf);
    dsg_unload(q->module, q->kernels);
    dsg_stream_destroy(q->stream);
    free(q);
}

DsStatus ds_quantizer_open(
    const void *kernel_image,
    size_t kernel_image_bytes,
    size_t max_src_w_bytes,
    size_t max_src_sc_bytes,
    size_t max_dst_w_bytes,
    DsGpuQuantizer **out_q
) {
    DsGpuQuantizer *q;
    uint32_t grids[4384];
    size_t vram = 0;
    int uni = 0;
    DsStatus st;

    if (!kernel_image || kernel_image_bytes == 0 || !out_q) return DS_ERR_ARG;
    st = dsg_open_device(&vram, &uni);
    if (st != DS_OK) return st;

    q = (DsGpuQuantizer *)calloc(1, sizeof(*q));
    if (!q) return DS_ERR_MEMORY;
    q->max_src_w = max_src_w_bytes > 64u ? max_src_w_bytes : 64u;
    q->max_src_sc = max_src_sc_bytes > 64u ? max_src_sc_bytes : 64u;
    q->max_dst_w = max_dst_w_bytes > 64u ? max_dst_w_bytes : 64u;

    st = dsg_stream_create(&q->stream);
    if (st != DS_OK) { ds_quantizer_close(q); return st; }
    st = dsg_compile(kernel_image, kernel_image_bytes, &q->module, q->kernels);
    if (st != DS_OK) { ds_quantizer_close(q); return st; }

    if (dsg_alloc(4384u * sizeof(uint32_t), &q->grids_buf) != DS_OK ||
        dsg_alloc(q->max_src_w, &q->src_w_buf) != DS_OK ||
        dsg_alloc(q->max_src_sc, &q->src_sc_buf) != DS_OK ||
        dsg_alloc(16384u * sizeof(float), &q->imp_buf) != DS_OK ||
        dsg_alloc(q->max_dst_w, &q->dst_w_buf) != DS_OK) {
        ds_quantizer_close(q);
        return DS_ERR_MEMORY;
    }

    ds_fill_iq_grids_u32(grids);
    st = dsg_upload(q->grids_buf, 0, grids, sizeof(grids), q->stream);
    if (st != DS_OK) { ds_quantizer_close(q); return st; }
    st = dsg_sync(q->stream);
    if (st != DS_OK) { ds_quantizer_close(q); return st; }

    *out_q = q;
    return DS_OK;
}

DsStatus ds_quantizer_run(
    DsGpuQuantizer *q,
    int rows,
    int cols,
    int src_qtype,
    int dst_qtype,
    const void *src_w,
    size_t src_w_bytes,
    const uint8_t *src_scales,
    size_t src_sc_bytes,
    const float *imp_f32,
    void *dst_w,
    size_t dst_w_bytes
) {
    int64_t items;
    int use_imp = imp_f32 != NULL ? 1 : 0;
    DsGpuArg args[10];
    DsStatus st;

    if (!q || rows < 1 || (cols % 256) != 0 || !src_w || !dst_w) return DS_ERR_ARG;
    if (src_w_bytes > q->max_src_w || src_sc_bytes > q->max_src_sc || dst_w_bytes > q->max_dst_w) {
        ds_set_err("ds_quantizer_run buffer overflow (src_w=%zu/%zu src_sc=%zu/%zu dst_w=%zu/%zu)",
                   src_w_bytes, q->max_src_w, src_sc_bytes, q->max_src_sc, dst_w_bytes, q->max_dst_w);
        return DS_ERR_ARG;
    }

    st = dsg_upload(q->src_w_buf, 0, src_w, src_w_bytes, q->stream);
    if (st != DS_OK) return st;
    if (src_scales && src_sc_bytes > 0) {
        st = dsg_upload(q->src_sc_buf, 0, src_scales, src_sc_bytes, q->stream);
        if (st != DS_OK) return st;
    }
    if (use_imp) {
        st = dsg_upload(q->imp_buf, 0, imp_f32, (size_t)cols * sizeof(float), q->stream);
        if (st != DS_OK) return st;
    }

    items = (int64_t)rows * (int64_t)(cols / 256);
    args[0] = dsg_arg_int(rows);
    args[1] = dsg_arg_int(cols);
    args[2] = dsg_arg_int(src_qtype);
    args[3] = dsg_arg_int(dst_qtype);
    args[4] = dsg_arg_int(use_imp);
    args[5] = dsg_arg_view(q->src_w_buf, 0, (int64_t)((src_w_bytes + 1u) / 2u));
    args[6] = dsg_arg_view(q->src_sc_buf, 0, (int64_t)(src_sc_bytes > 0 ? src_sc_bytes : 1u));
    args[7] = dsg_arg_view(q->imp_buf, 0, cols);
    args[8] = dsg_arg_view(q->grids_buf, 0, 4384);
    args[9] = dsg_arg_view(q->dst_w_buf, 0, (int64_t)((dst_w_bytes + 1u) / 2u));

    st = dsg_launch(q->stream, q->kernels[DSK_QUANT_MAYA_SUPERBLOCK], items,
                    G_DSK_THREADS[DSK_QUANT_MAYA_SUPERBLOCK], args, 10);
    if (st != DS_OK) return st;

    st = dsg_download(dst_w, q->dst_w_buf, 0, dst_w_bytes, q->stream);
    if (st != DS_OK) return st;
    return dsg_sync(q->stream);
}

/* =========================================================================
   #1271 Adaptive TP <-> EP MoE Sharding, Grouped Verify / Strided `wo_a`
   GPU Parity Self-Test & Startup NCCL Ring Reduce-Scatter Parity Probe
   ========================================================================= */

typedef int (*DsRingReduceScatterFn)(
    void *ctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
);
typedef int (*DsRingAllReduceMaxFn)(void *ctx, int rank, int world_size, int local_val, int *out_max);

typedef struct {
    int custom_ring_enabled;
    int custom_ring_max_rows;
    int fallback_to_nccl;
    int mismatches_1row;
    int mismatches_max_slot;
    int global_max_mismatches;
} DsRingParityResult;

static uint16_t ds_ring_f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float ds_ring_bf16_to_f32_exact(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

void ds_fill_ring_parity_probe_bf16(uint16_t *out_bf16, int rank, int world_size, int rows, int cols);
DsStatus ds_derive_tp_moe_shard_from_ep(
    int n_experts, int dim, int inter, int world_size, int tp_rank,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc,
    uint8_t *out_tp_w, size_t out_tp_w_bytes, uint8_t *out_tp_sc, size_t out_tp_sc_bytes,
    size_t *out_tp_estride, size_t *out_tp_sstride,
    size_t *out_w3_bo, size_t *out_w3_so, size_t *out_w2_bo, size_t *out_w2_so
);
DsStatus ds_engine_configure_moe_tp_ep(
    DsEngine *eng, int layer_idx, int world_size, int rank, int ep_switch_tokens,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc
);
void ds_engine_get_moe_tp_ep_counts(const DsEngine *eng, uint64_t *out_tp, uint64_t *out_ep);
void ds_engine_set_ep_switch_tokens(DsEngine *eng, int ep_switch_tokens);
DsStatus ds_verify_ring_reduce_scatter_parity(
    int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *cb_ctx, DsRingReduceScatterFn custom_ring_fn, DsRingReduceScatterFn nccl_fn,
    DsRingAllReduceMaxFn all_reduce_max_fn, DsRingParityResult *out_res
);
DsStatus ds_engine_verify_startup_ring_parity(
    DsEngine *eng, int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *nccl_comm, const uint64_t *peer_send_dev_ptrs, uint64_t local_send_dev_ptr,
    DsRingParityResult *out_res
);
DsStatus ds_engine_self_test_1271_gpu(DsEngine *eng);
DsStatus ds_engine_bench_1271_micro(DsEngine *eng, int reps);
DsStatus ds_engine_eval_moe_ffn_sublayer(
    DsEngine *eng, int layer_idx, const float *sub_in_f32, int n_tok, float *branch_out_f32
);

/* Deterministic order-sensitive mixed-magnitude BF16 probe generator:
   Places +512.0 on rank `c0`, -512.0 on rank `(c0 + 1) % W`, and fine sub-ULP residuals
   (`+0.75`, `+0.50`, `-0.375`, ...) on remaining ranks so any difference in reduction tree
   permutation or FP32 vs hop-by-hop BF16 rounding deterministically changes output bits! */
void ds_fill_ring_parity_probe_bf16(uint16_t *out_bf16, int rank, int world_size, int rows, int cols) {
    size_t total_rows = (size_t)world_size * (size_t)rows;
    if (!out_bf16 || world_size < 1 || rows < 1 || cols < 1) return;
    for (size_t r = 0; r < total_rows; r++) {
        for (int c = 0; c < cols; c++) {
            int anchor = (int)((r * 7u + (size_t)c) % (size_t)world_size);
            int cancel = (anchor + 1) % world_size;
            float mag = ((c & 1) == 0) ? 512.0f : 1024.0f;
            float val;
            if (rank == anchor) {
                val = mag;
            } else if (rank == cancel) {
                val = -mag;
            } else {
                float base_fine = 0.25f * (float)(1 + ((rank + c + (int)r) % 5));
                val = (((rank + c) & 1) == 0) ? base_fine : -0.375f * (float)(1 + (rank % 3));
            }
            if (world_size == 2) {
                /* Even at W=2, mix sub-ULP tie-breaking values across columns. */
                if ((c & 3) == 2) val = (rank == 0) ? 256.0f : -255.625f;
            }
            out_bf16[r * (size_t)cols + (size_t)c] = ds_ring_f32_to_bf16_rn(val);
        }
    }
}

/* Losslessly derives rank `tp_rank`'s TP MXFP4 expert shard (`[n_experts]`, `inter_tp = inter / world_size`)
   directly from `world_size` contiguous EP shards (`[n_experts / world_size]`, full `inter`).
   Requires `(n_experts % world_size) == 0` and `(inter_tp % 32) == 0` so every 32-element UE8M0 scale block
   in `w1`, `w3`, and `w2` aligns on an exact byte boundary with zero requantization! */
DsStatus ds_derive_tp_moe_shard_from_ep(
    int n_experts, int dim, int inter, int world_size, int tp_rank,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc,
    uint8_t *out_tp_w, size_t out_tp_w_bytes, uint8_t *out_tp_sc, size_t out_tp_sc_bytes,
    size_t *out_tp_estride, size_t *out_tp_sstride,
    size_t *out_w3_bo, size_t *out_w3_so, size_t *out_w2_bo, size_t *out_w2_so
) {
    if (world_size < 2 || tp_rank < 0 || tp_rank >= world_size || n_experts < world_size ||
        (n_experts % world_size) != 0 || (dim % 32) != 0 || (inter % (world_size * 32)) != 0 ||
        !ep_shard_w || !ep_shard_sc || !out_tp_w || !out_tp_sc) {
        return DS_ERR_ARG;
    }
    int ep_per_rank = n_experts / world_size;
    int inter_tp = inter / world_size;
    size_t gu_rb = (size_t)(dim / 2);
    size_t gu_sb = (size_t)(dim / 32);
    size_t ep_w1_b = (size_t)inter * gu_rb, ep_w3_b = ep_w1_b;
    size_t ep_w2_rb = (size_t)(inter / 2), ep_w2_b = (size_t)dim * ep_w2_rb;
    size_t ep_estride = ep_w1_b + ep_w3_b + ep_w2_b;
    size_t ep_w1_s = (size_t)inter * gu_sb, ep_w3_s = ep_w1_s;
    size_t ep_w2_rs = (size_t)(inter / 32), ep_w2_s = (size_t)dim * ep_w2_rs;
    size_t ep_sstride = ep_w1_s + ep_w3_s + ep_w2_s;

    size_t tp_w1_b = (size_t)inter_tp * gu_rb, tp_w3_b = tp_w1_b;
    size_t tp_w2_rb = (size_t)(inter_tp / 2), tp_w2_b = (size_t)dim * tp_w2_rb;
    size_t tp_estride = tp_w1_b + tp_w3_b + tp_w2_b;
    size_t tp_w1_s = (size_t)inter_tp * gu_sb, tp_w3_s = tp_w1_s;
    size_t tp_w2_rs = (size_t)(inter_tp / 32), tp_w2_s = (size_t)dim * tp_w2_rs;
    size_t tp_sstride = tp_w1_s + tp_w3_s + tp_w2_s;

    if (out_tp_w_bytes < (size_t)n_experts * tp_estride ||
        out_tp_sc_bytes < (size_t)n_experts * tp_sstride) {
        return DS_ERR_ARG;
    }

    size_t slice_r0 = (size_t)tp_rank * (size_t)inter_tp;
    size_t w2_col_bo = (size_t)tp_rank * tp_w2_rb;
    size_t w2_col_so = (size_t)tp_rank * tp_w2_rs;

    for (int eid = 0; eid < n_experts; eid++) {
        int owner = eid / ep_per_rank;
        int loc_e = eid % ep_per_rank;
        const uint8_t *sw = ep_shard_w[owner] + (size_t)loc_e * ep_estride;
        const uint8_t *ss = ep_shard_sc[owner] + (size_t)loc_e * ep_sstride;
        uint8_t *dw = out_tp_w + (size_t)eid * tp_estride;
        uint8_t *ds = out_tp_sc + (size_t)eid * tp_sstride;

        /* w1 rows [slice_r0 ..< slice_r0 + inter_tp] */
        memcpy(dw, sw + slice_r0 * gu_rb, tp_w1_b);
        memcpy(ds, ss + slice_r0 * gu_sb, tp_w1_s);
        /* w3 rows [slice_r0 ..< slice_r0 + inter_tp] */
        memcpy(dw + tp_w1_b, sw + ep_w1_b + slice_r0 * gu_rb, tp_w3_b);
        memcpy(ds + tp_w1_s, ss + ep_w1_s + slice_r0 * gu_sb, tp_w3_s);
        /* w2 cols [slice_r0 ..< slice_r0 + inter_tp] for each of the `dim` output rows */
        const uint8_t *sw2 = sw + ep_w1_b + ep_w3_b;
        const uint8_t *ss2 = ss + ep_w1_s + ep_w3_s;
        uint8_t *dw2 = dw + tp_w1_b + tp_w3_b;
        uint8_t *ds2 = ds + tp_w1_s + tp_w3_s;
        for (int r = 0; r < dim; r++) {
            memcpy(dw2 + (size_t)r * tp_w2_rb, sw2 + (size_t)r * ep_w2_rb + w2_col_bo, tp_w2_rb);
            memcpy(ds2 + (size_t)r * tp_w2_rs, ss2 + (size_t)r * ep_w2_rs + w2_col_so, tp_w2_rs);
        }
    }

    if (out_tp_estride) *out_tp_estride = tp_estride;
    if (out_tp_sstride) *out_tp_sstride = tp_sstride;
    if (out_w3_bo) *out_w3_bo = tp_w1_b;
    if (out_w3_so) *out_w3_so = tp_w1_s;
    if (out_w2_bo) *out_w2_bo = tp_w1_b + tp_w3_b;
    if (out_w2_so) *out_w2_so = tp_w1_s + tp_w3_s;
    return DS_OK;
}

DsStatus ds_engine_configure_moe_tp_ep(
    DsEngine *eng, int layer_idx, int world_size, int rank, int ep_switch_tokens,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc
) {
    if (!eng || layer_idx < 0 || layer_idx >= DS_MAX_LAYERS || world_size < 2 ||
        rank < 0 || rank >= world_size || !ep_shard_w || !ep_shard_sc) {
        return DS_ERR_ARG;
    }
    DsGpuLayer *gl = &eng->layers[layer_idx];
    if (!gl->has_moe || gl->qtype_routed_gu != DS_QT_FP4_UE8M0 || gl->qtype_routed_dn != DS_QT_FP4_UE8M0) {
        return DS_ERR_ARG;
    }
    int n_exp = gl->moe_n_experts;
    int dim = eng->cfg.dim;
    int inter = eng->cfg.inter;
    if ((n_exp % world_size) != 0 || (inter % (world_size * 32)) != 0) return DS_ERR_ARG;

    int ep_cnt = n_exp / world_size;
    int inter_tp = inter / world_size;
    size_t tp_w_bytes = (size_t)n_exp * (((size_t)inter_tp * (size_t)dim) + ((size_t)dim * (size_t)(inter_tp / 2)));
    size_t tp_s_bytes = (size_t)n_exp * (((size_t)inter_tp * (size_t)(dim / 16)) + ((size_t)dim * (size_t)(inter_tp / 32)));
    uint8_t *h_tp_w = (uint8_t *)malloc(tp_w_bytes);
    uint8_t *h_tp_s = (uint8_t *)malloc(tp_s_bytes);
    if (!h_tp_w || !h_tp_s) { free(h_tp_w); free(h_tp_s); return DS_ERR_MEMORY; }

    DsStatus st = ds_derive_tp_moe_shard_from_ep(
        n_exp, dim, inter, world_size, rank, ep_shard_w, ep_shard_sc,
        h_tp_w, tp_w_bytes, h_tp_s, tp_s_bytes,
        &gl->tp_expert_stride_bytes, &gl->tp_expert_scale_stride,
        &gl->tp_w3_byte_off, &gl->tp_w3_scale_off, &gl->tp_w2_byte_off, &gl->tp_w2_scale_off
    );
    if (st != DS_OK) { free(h_tp_w); free(h_tp_s); return st; }

    dsg_free(gl->tp_vram_w); dsg_free(gl->tp_vram_sc);
    dsg_free(gl->ep_vram_w); dsg_free(gl->ep_vram_sc);
    gl->tp_vram_w = (DsGpuBuf)0; gl->tp_vram_sc = (DsGpuBuf)0;
    gl->ep_vram_w = (DsGpuBuf)0; gl->ep_vram_sc = (DsGpuBuf)0;

    size_t ep_w_bytes = (size_t)ep_cnt * gl->expert_stride_bytes;
    size_t ep_s_bytes = (size_t)ep_cnt * gl->expert_scale_stride;
    if (ds_alloc_tracked(eng, tp_w_bytes, 1, &gl->tp_vram_w) != DS_OK ||
        ds_alloc_tracked(eng, tp_s_bytes, 1, &gl->tp_vram_sc) != DS_OK ||
        ds_alloc_tracked(eng, ep_w_bytes, 1, &gl->ep_vram_w) != DS_OK ||
        ds_alloc_tracked(eng, ep_s_bytes, 1, &gl->ep_vram_sc) != DS_OK ||
        dsg_upload(gl->tp_vram_w, 0, h_tp_w, tp_w_bytes, eng->stream) != DS_OK ||
        dsg_upload(gl->tp_vram_sc, 0, h_tp_s, tp_s_bytes, eng->stream) != DS_OK ||
        dsg_upload(gl->ep_vram_w, 0, ep_shard_w[rank], ep_w_bytes, eng->stream) != DS_OK ||
        dsg_upload(gl->ep_vram_sc, 0, ep_shard_sc[rank], ep_s_bytes, eng->stream) != DS_OK ||
        dsg_sync(eng->stream) != DS_OK) {
        free(h_tp_w); free(h_tp_s);
        return DS_ERR_DEVICE;
    }
    free(h_tp_w);
    free(h_tp_s);

    gl->tp_inter = inter_tp;
    gl->ep_start_eid = rank * ep_cnt;
    gl->ep_end_eid = (rank + 1) * ep_cnt;
    gl->tp_ep_active = 1;
    eng->moe_world_size = world_size;
    eng->moe_rank = rank;
    eng->ep_switch_tokens = (ep_switch_tokens >= 0) ? ep_switch_tokens : 8;
    return DS_OK;
}

void ds_engine_get_moe_tp_ep_counts(const DsEngine *eng, uint64_t *out_tp, uint64_t *out_ep) {
    if (out_tp) *out_tp = eng ? eng->tp_moe_dispatches : 0ULL;
    if (out_ep) *out_ep = eng ? eng->ep_moe_dispatches : 0ULL;
}

void ds_engine_set_ep_switch_tokens(DsEngine *eng, int ep_switch_tokens) {
    if (!eng) return;
    eng->ep_switch_tokens = (ep_switch_tokens >= 0) ? ep_switch_tokens : 8;
}

static int ds_verify_ring_one_shape(
    int rank, int world_size, int rows, int cols,
    void *cb_ctx, DsRingReduceScatterFn custom_ring_fn, DsRingReduceScatterFn nccl_fn,
    int *out_mismatches
) {
    size_t send_cnt = (size_t)world_size * (size_t)rows * (size_t)cols;
    size_t recv_cnt = (size_t)rows * (size_t)cols;
    uint16_t *send_buf = (uint16_t *)malloc(send_cnt * sizeof(uint16_t));
    uint16_t *out_custom = (uint16_t *)calloc(recv_cnt, sizeof(uint16_t));
    uint16_t *out_nccl = (uint16_t *)calloc(recv_cnt, sizeof(uint16_t));
    if (!send_buf || !out_custom || !out_nccl) {
        free(send_buf); free(out_custom); free(out_nccl);
        return -1;
    }
    ds_fill_ring_parity_probe_bf16(send_buf, rank, world_size, rows, cols);
    int rc_c = custom_ring_fn(cb_ctx, rank, world_size, rows, cols, send_buf, out_custom);
    int rc_n = nccl_fn(cb_ctx, rank, world_size, rows, cols, send_buf, out_nccl);
    if (rc_c != 0 || rc_n != 0) {
        free(send_buf); free(out_custom); free(out_nccl);
        return -1;
    }
    int mism = 0;
    for (size_t i = 0; i < recv_cnt; i++) {
        if (out_custom[i] != out_nccl[i]) mism++;
    }
    free(send_buf);
    free(out_custom);
    free(out_nccl);
    *out_mismatches = mism;
    return 0;
}

/* Startup parity probe comparing custom NVLink ring reduce-scatter against NCCL on order-sensitive
   BF16 inputs at BOTH `1` row and `max_slot`, synchronizing mismatches across all ranks via
   `all_reduce_max_fn` and unanimously falling back to NCCL on any byte mismatch. */
DsStatus ds_verify_ring_reduce_scatter_parity(
    int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *cb_ctx, DsRingReduceScatterFn custom_ring_fn, DsRingReduceScatterFn nccl_fn,
    DsRingAllReduceMaxFn all_reduce_max_fn, DsRingParityResult *out_res
) {
    DsRingParityResult res;
    memset(&res, 0, sizeof(res));
    if (!out_res || max_slot < 1 || cols < 1) return DS_ERR_ARG;

    if (disable_custom_ring || world_size < 2 || rank < 0 || rank >= world_size ||
        !custom_ring_fn || !nccl_fn) {
        res.fallback_to_nccl = 1;
        *out_res = res;
        return DS_OK;
    }

    int m1 = 0, mm = 0;
    int err1 = ds_verify_ring_one_shape(rank, world_size, 1, cols, cb_ctx, custom_ring_fn, nccl_fn, &m1);
    int errm = ds_verify_ring_one_shape(rank, world_size, max_slot, cols, cb_ctx, custom_ring_fn, nccl_fn, &mm);
    int local_bad = (err1 != 0 || errm != 0) ? 1000000 : (m1 + mm);
    int global_bad = local_bad;
    if (all_reduce_max_fn) {
        if (all_reduce_max_fn(cb_ctx, rank, world_size, local_bad, &global_bad) != 0) {
            global_bad = 1000000;
        }
    }

    res.mismatches_1row = (err1 == 0) ? m1 : -1;
    res.mismatches_max_slot = (errm == 0) ? mm : -1;
    res.global_max_mismatches = global_bad;
    if (global_bad == 0) {
        res.custom_ring_enabled = 1;
        res.custom_ring_max_rows = max_slot;
        res.fallback_to_nccl = 0;
    } else {
        res.custom_ring_enabled = 0;
        res.custom_ring_max_rows = 0;
        res.fallback_to_nccl = 1;
    }
    *out_res = res;
    return DS_OK;
}

typedef struct {
    DsEngine *eng;
    void *nccl_comm;
    DsGpuBuf send_buf;
    DsGpuBuf recv_custom_buf;
    DsGpuBuf recv_nccl_buf;
    DsGpuBuf peer_ptrs_buf;
    DsGpuBuf ar_i32_buf;
} DsLiveRingProbeCtx;

static int ds_live_custom_ring_cb(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    DsLiveRingProbeCtx *c = (DsLiveRingProbeCtx *)vctx;
    size_t send_b = (size_t)world_size * (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t recv_el = (size_t)rows * (size_t)cols;
    if (!c || !c->eng || !c->eng->ring_rs_kernel) return -1;
    if (dsg_upload(c->send_buf, 0, send_bf16, send_b, c->eng->stream) != DS_OK ||
        dsg_sync(c->eng->stream) != DS_OK) return -1;
    /* Synchronize peer uploads across ranks via a 1-int NCCL barrier before P2P ring reads. */
    if (c->nccl_comm) {
        int32_t zero_i = 0;
        if (dsg_upload(c->ar_i32_buf, 0, &zero_i, sizeof(zero_i), c->eng->stream) != DS_OK ||
            dsg_nccl_all_reduce_max_i32(c->nccl_comm, c->ar_i32_buf, c->eng->stream) != DS_OK ||
            dsg_sync(c->eng->stream) != DS_OK) return -1;
    }
    int64_t items = (int64_t)((recv_el + 2047u) / 2048u);
    if (items < 1) items = 1;
    if (items > 128) items = 128;
    DsGpuArg args[6];
    args[0] = dsg_arg_int((int64_t)recv_el);
    args[1] = dsg_arg_int(rank);
    args[2] = dsg_arg_int(world_size);
    args[3] = dsg_arg_int(1); /* hop-by-hop BF16 ring rounding */
    args[4] = dsg_arg_view(c->peer_ptrs_buf, 0, (int64_t)((size_t)world_size * sizeof(uint64_t)));
    args[5] = dsg_arg_view(c->recv_custom_buf, 0, (int64_t)recv_el);
    if (dsg_launch(c->eng->stream, c->eng->ring_rs_kernel, items, 256, args, 6) != DS_OK ||
        dsg_download(recv_bf16, c->recv_custom_buf, 0, recv_el * sizeof(uint16_t), c->eng->stream) != DS_OK ||
        dsg_sync(c->eng->stream) != DS_OK) return -1;
    /* Post-barrier so no peer overwrites `send_buf` before all ranks finish NVLink ring reads. */
    if (c->nccl_comm) {
        int32_t zero_i = 0;
        if (dsg_upload(c->ar_i32_buf, 0, &zero_i, sizeof(zero_i), c->eng->stream) != DS_OK ||
            dsg_nccl_all_reduce_max_i32(c->nccl_comm, c->ar_i32_buf, c->eng->stream) != DS_OK ||
            dsg_sync(c->eng->stream) != DS_OK) return -1;
    }
    return 0;
}

static int ds_live_nccl_ring_cb(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    (void)rank;
    DsLiveRingProbeCtx *c = (DsLiveRingProbeCtx *)vctx;
    size_t send_b = (size_t)world_size * (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t recv_el = (size_t)rows * (size_t)cols;
    if (!c || !c->eng || !c->nccl_comm) return -1;
    if (dsg_upload(c->send_buf, 0, send_bf16, send_b, c->eng->stream) != DS_OK ||
        dsg_nccl_reduce_scatter_bf16(c->nccl_comm, c->send_buf, c->recv_nccl_buf, recv_el, c->eng->stream) != DS_OK ||
        dsg_download(recv_bf16, c->recv_nccl_buf, 0, recv_el * sizeof(uint16_t), c->eng->stream) != DS_OK ||
        dsg_sync(c->eng->stream) != DS_OK) return -1;
    return 0;
}

static int ds_live_allreduce_max_cb(void *vctx, int rank, int world_size, int local_val, int *out_max) {
    (void)rank; (void)world_size;
    DsLiveRingProbeCtx *c = (DsLiveRingProbeCtx *)vctx;
    int32_t v = (int32_t)local_val;
    if (!c || !c->eng || !c->nccl_comm) return -1;
    if (dsg_upload(c->ar_i32_buf, 0, &v, sizeof(v), c->eng->stream) != DS_OK ||
        dsg_nccl_all_reduce_max_i32(c->nccl_comm, c->ar_i32_buf, c->eng->stream) != DS_OK ||
        dsg_download(&v, c->ar_i32_buf, 0, sizeof(v), c->eng->stream) != DS_OK ||
        dsg_sync(c->eng->stream) != DS_OK) return -1;
    *out_max = (int)v;
    return 0;
}

DsStatus ds_engine_verify_startup_ring_parity(
    DsEngine *eng, int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *nccl_comm, const uint64_t *peer_send_dev_ptrs, uint64_t local_send_dev_ptr,
    DsRingParityResult *out_res
) {
    if (!out_res || max_slot < 1 || cols < 1) return DS_ERR_ARG;
    if (!eng || disable_custom_ring || world_size < 2 || !nccl_comm || !peer_send_dev_ptrs ||
        local_send_dev_ptr == 0ULL || !eng->ring_rs_kernel) {
        return ds_verify_ring_reduce_scatter_parity(
            rank, world_size, max_slot, cols, 1, NULL, NULL, NULL, NULL, out_res
        );
    }
    DsLiveRingProbeCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eng = eng;
    ctx.nccl_comm = nccl_comm;
    ctx.send_buf = (DsGpuBuf)(uintptr_t)local_send_dev_ptr;
    size_t max_recv_b = (size_t)max_slot * (size_t)cols * sizeof(uint16_t);
    size_t ptrs_b = (size_t)world_size * sizeof(uint64_t);
    if (dsg_alloc(max_recv_b, &ctx.recv_custom_buf) != DS_OK ||
        dsg_alloc(max_recv_b, &ctx.recv_nccl_buf) != DS_OK ||
        dsg_alloc(ptrs_b, &ctx.peer_ptrs_buf) != DS_OK ||
        dsg_alloc(16u, &ctx.ar_i32_buf) != DS_OK ||
        dsg_upload(ctx.peer_ptrs_buf, 0, peer_send_dev_ptrs, ptrs_b, eng->stream) != DS_OK) {
        dsg_free(ctx.recv_custom_buf); dsg_free(ctx.recv_nccl_buf);
        dsg_free(ctx.peer_ptrs_buf); dsg_free(ctx.ar_i32_buf);
        return ds_verify_ring_reduce_scatter_parity(
            rank, world_size, max_slot, cols, 1, NULL, NULL, NULL, NULL, out_res
        );
    }
    DsStatus st = ds_verify_ring_reduce_scatter_parity(
        rank, world_size, max_slot, cols, 0, &ctx,
        ds_live_custom_ring_cb, ds_live_nccl_ring_cb, ds_live_allreduce_max_cb, out_res
    );
    dsg_free(ctx.recv_custom_buf); dsg_free(ctx.recv_nccl_buf);
    dsg_free(ctx.peer_ptrs_buf); dsg_free(ctx.ar_i32_buf);
    return st;
}

/* Executes end-to-end GPU kernel self-tests for #1271 on the active backend (Metal 4 or CUDA .ptxb):
   1. `ds_indexer_score_grouped` vs single-query `ds_indexer_score` (`idx_heads=32, idx_dim=128, n_tok=2,5,8`) -> 0-ULP!
   2. `ds_grouped_wo_a` strided token-major `[T, out_stride]` vs packed `[T, G*R]` across `FP4_UE8M0`, `FP8_UE8M0`,
      and `BF16` (both `o_lora=64` and non-16 `o_lora=20`) -> 0-ULP!
   3. When `eng->ring_rs_kernel` is present (CUDA), runs `ds_cuda_ring_reduce_scatter_bf16` across 4 simulated
      peer device buffers at `1` row and `max_slot=16`, verifying 0-ULP match on hop-rounded ring and deterministic
      mismatch detection vs FP32-accumulated mode! */
DsStatus ds_engine_self_test_1271_gpu(DsEngine *eng) {
    if (!eng) return DS_ERR_ARG;

    /* --- 1. Multi-query grouped verify indexer (`idx_heads=32, idx_dim=128, rope_dim=64`) 0-ULP GPU parity --- */
    {
        const int idx_heads = 32, idx_dim = 128, rope_dim = 64, comp_cap = 96, max_nt = 8, pos_base = 45, ratio = 4;
        size_t cs_cnt = 128u * (size_t)rope_dim;
        size_t iq_cnt = (size_t)max_nt * (size_t)(idx_heads * idx_dim);
        size_t iw_cnt = (size_t)max_nt * (size_t)idx_heads;
        size_t kd_cnt = (size_t)comp_cap * (size_t)(idx_dim / 2);
        size_t ks_cnt = (size_t)comp_cap * (size_t)(idx_dim / 32);
        size_t sc_cnt = (size_t)max_nt * (size_t)comp_cap;

        float *h_cs = (float *)malloc(cs_cnt * sizeof(float));
        float *h_iq = (float *)malloc(iq_cnt * sizeof(float));
        float *h_iw = (float *)malloc(iw_cnt * sizeof(float));
        uint8_t *h_kd = (uint8_t *)malloc(kd_cnt);
        uint8_t *h_ks = (uint8_t *)malloc(ks_cnt);
        float *h_ref = (float *)malloc(sc_cnt * sizeof(float));
        float *h_grp = (float *)malloc(sc_cnt * sizeof(float));
        for (size_t i = 0; i < cs_cnt; i++) {
            float ang = (float)((i >> 1) + 1u) * 0.031f;
            h_cs[i] = ((i & 1u) == 0u) ? cosf(ang) : sinf(ang);
        }
        for (size_t i = 0; i < iq_cnt; i++) h_iq[i] = 1.6f * sinf((float)(i + 3u) * 0.071f);
        for (size_t i = 0; i < iw_cnt; i++) h_iw[i] = 0.2f + 0.15f * (float)(i % 9u);
        for (size_t i = 0; i < kd_cnt; i++) h_kd[i] = (uint8_t)((i * 53u + 17u) & 255u);
        for (size_t i = 0; i < ks_cnt; i++) h_ks[i] = (uint8_t)(124u + (i % 6u));

        DsGpuBuf d_cs = (DsGpuBuf)0, d_iq = (DsGpuBuf)0, d_iw = (DsGpuBuf)0;
        DsGpuBuf d_kd = (DsGpuBuf)0, d_ks = (DsGpuBuf)0, d_ref = (DsGpuBuf)0, d_grp = (DsGpuBuf)0;
        int ok = (dsg_alloc(cs_cnt * sizeof(float), &d_cs) == DS_OK &&
                  dsg_alloc(iq_cnt * sizeof(float), &d_iq) == DS_OK &&
                  dsg_alloc(iw_cnt * sizeof(float), &d_iw) == DS_OK &&
                  dsg_alloc(kd_cnt, &d_kd) == DS_OK &&
                  dsg_alloc(ks_cnt, &d_ks) == DS_OK &&
                  dsg_alloc(sc_cnt * sizeof(float), &d_ref) == DS_OK &&
                  dsg_alloc(sc_cnt * sizeof(float), &d_grp) == DS_OK &&
                  dsg_upload(d_cs, 0, h_cs, cs_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_iq, 0, h_iq, iq_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_iw, 0, h_iw, iw_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_kd, 0, h_kd, kd_cnt, eng->stream) == DS_OK &&
                  dsg_upload(d_ks, 0, h_ks, ks_cnt, eng->stream) == DS_OK);

        const int nts[3] = { 2, 5, 8 };
        for (int ti = 0; ok && ti < 3; ti++) {
            int nt = nts[ti];
            for (size_t i = 0; i < sc_cnt; i++) { h_ref[i] = -55.0f; h_grp[i] = -55.0f; }
            (void)dsg_upload(d_ref, 0, h_ref, sc_cnt * sizeof(float), eng->stream);
            (void)dsg_upload(d_grp, 0, h_grp, sc_cnt * sizeof(float), eng->stream);

            DsGpuArg a1[14], ag[14];
            a1[0] = dsg_arg_int(nt); a1[1] = dsg_arg_int(pos_base); a1[2] = dsg_arg_int(ratio);
            a1[3] = dsg_arg_int(idx_heads); a1[4] = dsg_arg_int(idx_dim); a1[5] = dsg_arg_int(rope_dim);
            a1[6] = dsg_arg_int(comp_cap);
            a1[7] = dsg_arg_view(d_cs, 0, (int64_t)cs_cnt);
            a1[8] = dsg_arg_view(d_iq, 0, (int64_t)nt * idx_heads * idx_dim);
            a1[9] = dsg_arg_view(d_iw, 0, (int64_t)nt * idx_heads);
            a1[10] = dsg_arg_view(d_kd, 0, (int64_t)kd_cnt);
            a1[11] = dsg_arg_view(d_ks, 0, (int64_t)ks_cnt);
            a1[12] = dsg_arg_view(d_ref, 0, (int64_t)nt * comp_cap);
            a1[13] = dsg_arg_view(eng->step_pos_buf, 0, 4);
            memcpy(ag, a1, sizeof(a1));
            ag[12] = dsg_arg_view(d_grp, 0, (int64_t)nt * comp_cap);

            int64_t it1 = dsg_cuda_fast_tiling() ? ((int64_t)nt * 16) : (int64_t)nt;
            int64_t n_grp = ((int64_t)nt + 7) / 8;
            int64_t itg = dsg_cuda_fast_tiling() ? (n_grp * 32) : n_grp;
            if (dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], it1, 256, a1, 14) != DS_OK ||
                dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE_GROUPED], itg, 256, ag, 14) != DS_OK ||
                dsg_download(h_ref, d_ref, 0, sc_cnt * sizeof(float), eng->stream) != DS_OK ||
                dsg_download(h_grp, d_grp, 0, sc_cnt * sizeof(float), eng->stream) != DS_OK ||
                dsg_sync(eng->stream) != DS_OK) {
                ok = 0; break;
            }
            if (memcmp(h_ref, h_grp, sc_cnt * sizeof(float)) != 0) {
                ds_set_err("ds_indexer_score_grouped 0-ULP mismatch at n_tok=%d", nt);
                ok = 0; break;
            }
        }
        dsg_free(d_cs); dsg_free(d_iq); dsg_free(d_iw); dsg_free(d_kd); dsg_free(d_ks); dsg_free(d_ref); dsg_free(d_grp);
        free(h_cs); free(h_iq); free(h_iw); free(h_kd); free(h_ks); free(h_ref); free(h_grp);
        if (!ok) return DS_ERR_ADMIT;
    }

    /* --- 2. Strided token-major `ds_grouped_wo_a` GPU 0-ULP parity across FP4, FP8, BF16 & non-16 o_lora --- */
    {
        const int qts[3] = { DS_QT_FP4_UE8M0, DS_QT_FP8_UE8M0, DS_QT_BF16 };
        const int loras[2] = { 64, 20 };
        for (int li = 0; li < 2; li++) {
            int o_groups = 4, o_lora = loras[li], g_dim = 256, n_tok = 5;
            int rows = o_groups * o_lora;
            int out_stride = rows + 32;
            int in_stride = o_groups * g_dim;
            size_t x_cnt = (size_t)n_tok * (size_t)in_stride;
            size_t w_u16_cnt = (size_t)rows * (size_t)g_dim;
            size_t sc_cnt = (size_t)rows * (size_t)(g_dim / 32);
            float *h_x = (float *)malloc(x_cnt * sizeof(float));
            uint16_t *h_w = (uint16_t *)malloc(w_u16_cnt * sizeof(uint16_t));
            uint8_t *h_s = (uint8_t *)malloc(sc_cnt);
            float *h_pk = (float *)malloc((size_t)n_tok * (size_t)rows * sizeof(float));
            float *h_st = (float *)malloc((size_t)n_tok * (size_t)out_stride * sizeof(float));
            for (size_t i = 0; i < x_cnt; i++) h_x[i] = ds_ring_bf16_to_f32_exact(ds_ring_f32_to_bf16_rn(0.7f * cosf((float)(i + 5u) * 0.05f)));
            for (size_t i = 0; i < w_u16_cnt; i++) h_w[i] = ds_ring_f32_to_bf16_rn(0.5f * sinf((float)(i + 11u) * 0.09f));
            for (size_t i = 0; i < sc_cnt; i++) h_s[i] = (uint8_t)(125u + (i % 4u));

            DsGpuBuf d_x = (DsGpuBuf)0, d_pk = (DsGpuBuf)0, d_st = (DsGpuBuf)0;
            DsGpuMat mw; memset(&mw, 0, sizeof(mw));
            int ok = (dsg_alloc(x_cnt * sizeof(float), &d_x) == DS_OK &&
                      dsg_alloc(w_u16_cnt * sizeof(uint16_t), &mw.w_buf) == DS_OK &&
                      dsg_alloc(sc_cnt, &mw.sc_buf) == DS_OK &&
                      dsg_alloc((size_t)n_tok * (size_t)rows * sizeof(float), &d_pk) == DS_OK &&
                      dsg_alloc((size_t)n_tok * (size_t)out_stride * sizeof(float), &d_st) == DS_OK &&
                      dsg_upload(d_x, 0, h_x, x_cnt * sizeof(float), eng->stream) == DS_OK &&
                      dsg_upload(mw.w_buf, 0, h_w, w_u16_cnt * sizeof(uint16_t), eng->stream) == DS_OK &&
                      dsg_upload(mw.sc_buf, 0, h_s, sc_cnt, eng->stream) == DS_OK);
            mw.w_u16_count = (int64_t)w_u16_cnt;
            mw.sc_u8_count = (int64_t)sc_cnt;

            for (int qi = 0; ok && qi < 3; qi++) {
                mw.qtype = qts[qi];
                for (int i = 0; i < n_tok * out_stride; i++) h_st[i] = -33.0f;
                (void)dsg_upload(d_st, 0, h_st, (size_t)n_tok * (size_t)out_stride * sizeof(float), eng->stream);
                if (ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, n_tok, 0, d_x, d_pk, 0) != DS_OK ||
                    ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, n_tok, out_stride, d_x, d_st, 0) != DS_OK ||
                    dsg_download(h_pk, d_pk, 0, (size_t)n_tok * (size_t)rows * sizeof(float), eng->stream) != DS_OK ||
                    dsg_download(h_st, d_st, 0, (size_t)n_tok * (size_t)out_stride * sizeof(float), eng->stream) != DS_OK ||
                    dsg_sync(eng->stream) != DS_OK) {
                    ok = 0; break;
                }
                for (int t = 0; t < n_tok; t++) {
                    if (memcmp(h_pk + (size_t)t * rows, h_st + (size_t)t * out_stride, (size_t)rows * sizeof(float)) != 0) {
                        ds_set_err("ds_grouped_wo_a strided vs packed 0-ULP mismatch (qtype=%d, o_lora=%d)", mw.qtype, o_lora);
                        ok = 0; break;
                    }
                    for (int p = rows; p < out_stride; p++) {
                        if (h_st[t * out_stride + p] != -33.0f) { ok = 0; break; }
                    }
                }
            }
            dsg_free(d_x); dsg_free(mw.w_buf); dsg_free(mw.sc_buf); dsg_free(d_pk); dsg_free(d_st);
            free(h_x); free(h_w); free(h_s); free(h_pk); free(h_st);
            if (!ok) return DS_ERR_ADMIT;
        }
    }

    /* --- 3. Custom CUDA `ds_cuda_ring_reduce_scatter_bf16` device kernel verification when loaded --- */
    if (eng->ring_rs_kernel) {
        const int W = 4, max_s = 16, cols = 256;
        size_t per_rank_el = (size_t)W * (size_t)max_s * (size_t)cols;
        size_t recv_el = (size_t)max_s * (size_t)cols;
        DsGpuBuf d_peers[4] = {0, 0, 0, 0}, d_ptrs = 0, d_out_hop = 0, d_out_f32 = 0;
        uint64_t ptrs_u64[4] = {0, 0, 0, 0};
        uint16_t *h_in = (uint16_t *)malloc(per_rank_el * sizeof(uint16_t));
        uint16_t *h_peers[4] = {NULL, NULL, NULL, NULL};
        uint16_t *h_hop = (uint16_t *)malloc(recv_el * sizeof(uint16_t));
        uint16_t *h_f32 = (uint16_t *)malloc(recv_el * sizeof(uint16_t));
        int ok = 1;
        for (int r = 0; r < W; r++) {
            h_peers[r] = (uint16_t *)malloc(per_rank_el * sizeof(uint16_t));
            ds_fill_ring_parity_probe_bf16(h_peers[r], r, W, max_s, cols);
            if (dsg_alloc(per_rank_el * sizeof(uint16_t), &d_peers[r]) != DS_OK ||
                dsg_upload(d_peers[r], 0, h_peers[r], per_rank_el * sizeof(uint16_t), eng->stream) != DS_OK) ok = 0;
            ptrs_u64[r] = dsg_buf_u64(d_peers[r], 0);
        }
        if (dsg_alloc(sizeof(ptrs_u64), &d_ptrs) != DS_OK ||
            dsg_alloc(recv_el * sizeof(uint16_t), &d_out_hop) != DS_OK ||
            dsg_alloc(recv_el * sizeof(uint16_t), &d_out_f32) != DS_OK ||
            dsg_upload(d_ptrs, 0, ptrs_u64, sizeof(ptrs_u64), eng->stream) != DS_OK) ok = 0;

        for (int r = 0; ok && r < W; r++) {
            DsGpuArg ah[6], af[6];
            ah[0] = dsg_arg_int((int64_t)recv_el); ah[1] = dsg_arg_int(r); ah[2] = dsg_arg_int(W);
            ah[3] = dsg_arg_int(1);
            ah[4] = dsg_arg_view(d_ptrs, 0, (int64_t)sizeof(ptrs_u64));
            ah[5] = dsg_arg_view(d_out_hop, 0, (int64_t)recv_el);
            memcpy(af, ah, sizeof(ah));
            af[3] = dsg_arg_int(0);
            af[5] = dsg_arg_view(d_out_f32, 0, (int64_t)recv_el);
            if (dsg_launch(eng->stream, eng->ring_rs_kernel, 8, 256, ah, 6) != DS_OK ||
                dsg_launch(eng->stream, eng->ring_rs_kernel, 8, 256, af, 6) != DS_OK ||
                dsg_download(h_hop, d_out_hop, 0, recv_el * sizeof(uint16_t), eng->stream) != DS_OK ||
                dsg_download(h_f32, d_out_f32, 0, recv_el * sizeof(uint16_t), eng->stream) != DS_OK ||
                dsg_sync(eng->stream) != DS_OK) { ok = 0; break; }
            int diff_cnt = 0;
            size_t sl = (size_t)r * recv_el;
            for (size_t i = 0; i < recv_el; i++) {
                uint16_t exp_bf = 0;
                for (int s = 0; s < W; s++) {
                    int p = (r + 1 + s) % W;
                    uint16_t pv = h_peers[p][sl + i];
                    exp_bf = (s == 0) ? pv : ds_ring_f32_to_bf16_rn(ds_ring_bf16_to_f32_exact(exp_bf) + ds_ring_bf16_to_f32_exact(pv));
                }
                if (h_hop[i] != exp_bf) { ok = 0; break; }
                if (h_hop[i] != h_f32[i]) diff_cnt++;
            }
            if (diff_cnt == 0) ok = 0; /* order-sensitive probe MUST distinguish hop-rounded vs FP32! */
        }
        for (int r = 0; r < W; r++) { dsg_free(d_peers[r]); free(h_peers[r]); }
        dsg_free(d_ptrs); dsg_free(d_out_hop); dsg_free(d_out_f32);
        free(h_in); free(h_hop); free(h_f32);
        if (!ok) { ds_set_err("ds_cuda_ring_reduce_scatter_bf16 device check failed"); return DS_ERR_ADMIT; }
    }

    return DS_OK;
}

/* Evaluates a single MoE FFN sublayer (`ffn_norm -> shared_ffn + router + adaptive TP/EP routed MoE -> branch_buf`)
   on GPU so multi-rank TP (`n_tok <= ep_switch_tokens`) and EP (`n_tok > ep_switch_tokens`) partial sums
   can be reduced across ranks and verified directly against an unsharded single-GPU reference. */
DsStatus ds_engine_eval_moe_ffn_sublayer(
    DsEngine *eng, int layer_idx, const float *sub_in_f32, int n_tok, float *branch_out_f32
) {
    if (!eng || !sub_in_f32 || !branch_out_f32 || layer_idx < 0 || layer_idx >= DS_MAX_LAYERS ||
        n_tok < 1 || n_tok > eng->cfg.max_chunk) {
        return DS_ERR_ARG;
    }
    DsGpuLayer *gl = &eng->layers[layer_idx];
    if (!gl->has_moe) return DS_ERR_ARG;
    const DsModelConfig *cfg = &eng->cfg;
    int dim = cfg->dim;
    int n_exp = gl->moe_n_experts;
    int top_k = gl->moe_top_k;
    int n_disp = n_tok * top_k;
    DsStatus st;

    st = dsg_upload(eng->sub_buf, 0, sub_in_f32, (size_t)n_tok * (size_t)dim * sizeof(float), eng->stream);
    if (st != DS_OK) return st;

    {
        DsGpuArg na[4];
        na[0] = dsg_arg_int(dim);
        na[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_tok * dim);
        na[2] = dsg_arg_view(gl->ffn_norm, 0, dim);
        na[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_tok * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_tok,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], na, 4);
        if (st != DS_OK) return st;
    }
    if (ds_matrix_needs_act_fp8(gl->qtype_routed_gu)) {
        int64_t qblks = (int64_t)n_tok * (int64_t)(dim / 32);
        st = ds_launch_quantize_act_fp8(eng, qblks, eng->norm_buf, 0, (int64_t)n_tok * dim);
        if (st != DS_OK) return st;
        if (eng->fused_k[0]) {
            st = dsg_copy_d2d(eng->norm_q_buf, 0, eng->act_q_buf, 0, (size_t)n_tok * (size_t)dim * sizeof(float), eng->stream);
            if (st != DS_OK) return st;
        }
    }

    st = ds_launch_shared_ffn_body(eng, gl, n_tok, 0);
    if (st != DS_OK) return st;

    st = ds_launch_matvec(eng, &gl->router_gate, n_exp, dim, n_tok, eng->norm_buf, 0, eng->rlogits_buf, 0);
    if (st != DS_OK) return st;
    {
        DsGpuArg ra[9];
        ra[0] = dsg_arg_int(n_tok);
        ra[1] = dsg_arg_int(n_exp);
        ra[2] = dsg_arg_int(top_k);
        ra[3] = dsg_arg_f32(cfg->route_scale);
        ra[4] = dsg_arg_view(eng->rlogits_buf, 0, (int64_t)n_tok * n_exp);
        ra[5] = dsg_arg_view(gl->router_bias, 0, n_exp);
        ra[6] = dsg_arg_view(eng->rused_buf, 0, (int64_t)n_tok * n_exp);
        ra[7] = dsg_arg_view(eng->rids_buf, 0, n_disp);
        ra[8] = dsg_arg_view(eng->rwts_buf, 0, n_disp);
        st = dsg_launch(eng->stream, eng->kernels[DSK_ROUTER_V41], n_tok,
                        G_DSK_THREADS[DSK_ROUTER_V41], ra, 9);
        if (st != DS_OK) return st;
    }

    /* Zero HC carry/residual scratch and temporarily disable fused_k[6] so `ds_run_moe_and_hc_finish`
       writes the exact combined FFN output cleanly into `eng->branch_buf`! */
    (void)dsg_zero_buf(eng->x_hc_a, (size_t)n_tok * 4u * (size_t)dim * sizeof(float), eng->stream);
    (void)dsg_zero_buf(eng->carry_a, (size_t)n_tok * 4u * sizeof(float), eng->stream);
    (void)dsg_zero_buf(eng->mix_buf, (size_t)n_tok * 24u * sizeof(float), eng->stream);
    DsGpuKernel saved_fk6 = eng->fused_k[6];
    eng->fused_k[6] = (DsGpuKernel)0;
    eng->disp_ready = 0;
    eng->shared_deferred = 0;
    st = ds_run_ffn_tail(
        eng, gl, layer_idx, 0, n_tok, 0,
        eng->x_hc_a, eng->x_hc_b, eng->carry_a,
        NULL, NULL
    );
    eng->fused_k[6] = saved_fk6;
    if (st != DS_OK) return st;

    st = dsg_download(branch_out_f32, eng->branch_buf, 0, (size_t)n_tok * (size_t)dim * sizeof(float), eng->stream);
    if (st != DS_OK) return st;
    return dsg_sync(eng->stream);
}

static double ds_core_mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static double ds_core_median_us(double *vals, int n) {
    if (n <= 0) return 0.0;
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (vals[j] < vals[i]) {
                double t = vals[i];
                vals[i] = vals[j];
                vals[j] = t;
            }
        }
    }
    return (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

/* Runs serialized interleaved `ctl -> cand -> ctl` (`reps >= 6`, warmup discarded, P50 medians)
   microbenchmarks on full DeepSeek-V4.1 1214 shapes (`idx_heads=32, idx_dim=128` and
   `o_groups=8, o_lora=1024, g_dim=4096, FP8_UE8M0`), verifying 0-ULP parity before every row. */
DsStatus ds_engine_bench_1271_micro(DsEngine *eng, int reps) {
    if (!eng) return DS_ERR_ARG;
    if (reps < 6) reps = 7;
    if (reps > 15) reps = 15;

    printf("\n=== [Bench 1271-A] Grouped Multi-Query Verify Indexer (`idx_heads=32, idx_dim=128, rope_dim=64`) ===\n");
    printf("shape                          | parity | ctl_pre_us | cand_us    | ctl_post_us | speedup\n");
    printf("-------------------------------+--------+------------+------------+-------------+--------\n");
    {
        const int idx_heads = 32, idx_dim = 128, rope_dim = 64, max_nt = 64, max_cap = 4096;
        size_t cs_cnt = 4224u * (size_t)rope_dim;
        size_t iq_cnt = (size_t)max_nt * (size_t)(idx_heads * idx_dim);
        size_t iw_cnt = (size_t)max_nt * (size_t)idx_heads;
        size_t kd_cnt = (size_t)max_cap * (size_t)(idx_dim / 2);
        size_t ks_cnt = (size_t)max_cap * (size_t)(idx_dim / 32);
        size_t sc_cnt = (size_t)max_nt * (size_t)max_cap;

        float *h_cs = (float *)malloc(cs_cnt * sizeof(float));
        float *h_iq = (float *)malloc(iq_cnt * sizeof(float));
        float *h_iw = (float *)malloc(iw_cnt * sizeof(float));
        uint8_t *h_kd = (uint8_t *)malloc(kd_cnt);
        uint8_t *h_ks = (uint8_t *)malloc(ks_cnt);
        float *h_ref = (float *)malloc(sc_cnt * sizeof(float));
        float *h_grp = (float *)malloc(sc_cnt * sizeof(float));
        if (!h_cs || !h_iq || !h_iw || !h_kd || !h_ks || !h_ref || !h_grp) {
            free(h_cs); free(h_iq); free(h_iw); free(h_kd); free(h_ks); free(h_ref); free(h_grp);
            return DS_ERR_MEMORY;
        }
        for (size_t i = 0; i < cs_cnt; i++) {
            float ang = (float)((i >> 1) + 1u) * 0.017f;
            h_cs[i] = ((i & 1u) == 0u) ? cosf(ang) : sinf(ang);
        }
        for (size_t i = 0; i < iq_cnt; i++) h_iq[i] = 1.4f * sinf((float)(i + 3u) * 0.053f);
        for (size_t i = 0; i < iw_cnt; i++) h_iw[i] = 0.2f + 0.12f * (float)(i % 9u);
        for (size_t i = 0; i < kd_cnt; i++) h_kd[i] = (uint8_t)((i * 53u + 17u) & 255u);
        for (size_t i = 0; i < ks_cnt; i++) h_ks[i] = (uint8_t)(124u + (i % 6u));

        DsGpuBuf d_cs = (DsGpuBuf)0, d_iq = (DsGpuBuf)0, d_iw = (DsGpuBuf)0;
        DsGpuBuf d_kd = (DsGpuBuf)0, d_ks = (DsGpuBuf)0, d_ref = (DsGpuBuf)0, d_grp = (DsGpuBuf)0;
        int ok = (dsg_alloc(cs_cnt * sizeof(float), &d_cs) == DS_OK &&
                  dsg_alloc(iq_cnt * sizeof(float), &d_iq) == DS_OK &&
                  dsg_alloc(iw_cnt * sizeof(float), &d_iw) == DS_OK &&
                  dsg_alloc(kd_cnt, &d_kd) == DS_OK &&
                  dsg_alloc(ks_cnt, &d_ks) == DS_OK &&
                  dsg_alloc(sc_cnt * sizeof(float), &d_ref) == DS_OK &&
                  dsg_alloc(sc_cnt * sizeof(float), &d_grp) == DS_OK &&
                  dsg_upload(d_cs, 0, h_cs, cs_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_iq, 0, h_iq, iq_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_iw, 0, h_iw, iw_cnt * sizeof(float), eng->stream) == DS_OK &&
                  dsg_upload(d_kd, 0, h_kd, kd_cnt, eng->stream) == DS_OK &&
                  dsg_upload(d_ks, 0, h_ks, ks_cnt, eng->stream) == DS_OK &&
                  dsg_sync(eng->stream) == DS_OK);

        const int caps[2]   = { 2048, 4096 };
        const int ratios[2] = { 2, 1 };
        const int nts[3]    = { 4, 8, 64 };
        for (int ci = 0; ok && ci < 2; ci++) {
            int comp_cap = caps[ci];
            int ratio = ratios[ci];
            for (int ti = 0; ok && ti < 3; ti++) {
                int nt = nts[ti];
                int pos_base = 4096 - nt;
                size_t cur_sc = (size_t)nt * (size_t)comp_cap;
                (void)dsg_zero_buf(d_ref, cur_sc * sizeof(float), eng->stream);
                (void)dsg_zero_buf(d_grp, cur_sc * sizeof(float), eng->stream);

                DsGpuArg a1[14], ag[14];
                a1[0] = dsg_arg_int(nt); a1[1] = dsg_arg_int(pos_base); a1[2] = dsg_arg_int(ratio);
                a1[3] = dsg_arg_int(idx_heads); a1[4] = dsg_arg_int(idx_dim); a1[5] = dsg_arg_int(rope_dim);
                a1[6] = dsg_arg_int(comp_cap);
                a1[7] = dsg_arg_view(d_cs, 0, (int64_t)cs_cnt);
                a1[8] = dsg_arg_view(d_iq, 0, (int64_t)nt * idx_heads * idx_dim);
                a1[9] = dsg_arg_view(d_iw, 0, (int64_t)nt * idx_heads);
                a1[10] = dsg_arg_view(d_kd, 0, (int64_t)((size_t)comp_cap * (size_t)(idx_dim / 2)));
                a1[11] = dsg_arg_view(d_ks, 0, (int64_t)((size_t)comp_cap * (size_t)(idx_dim / 32)));
                a1[12] = dsg_arg_view(d_ref, 0, (int64_t)cur_sc);
                a1[13] = dsg_arg_view(eng->step_pos_buf, 0, 4);
                memcpy(ag, a1, sizeof(a1));
                ag[12] = dsg_arg_view(d_grp, 0, (int64_t)cur_sc);

                int64_t it1 = dsg_cuda_fast_tiling() ? ((int64_t)nt * 16) : (int64_t)nt;
                int64_t n_grp = ((int64_t)nt + 7) / 8;
                int64_t chunks_per_grp = (n_grp <= 1) ? 128 : ((n_grp <= 2) ? 64 : 32);
                int64_t itg = dsg_cuda_fast_tiling() ? (n_grp * chunks_per_grp) : n_grp;

                if (dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], it1, 256, a1, 14) != DS_OK ||
                    dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE_GROUPED], itg, 256, ag, 14) != DS_OK ||
                    dsg_download(h_ref, d_ref, 0, cur_sc * sizeof(float), eng->stream) != DS_OK ||
                    dsg_download(h_grp, d_grp, 0, cur_sc * sizeof(float), eng->stream) != DS_OK ||
                    dsg_sync(eng->stream) != DS_OK) {
                    ok = 0; break;
                }
                if (memcmp(h_ref, h_grp, cur_sc * sizeof(float)) != 0) {
                    ds_set_err("bench-1271 indexer 0-ULP mismatch at comp_cap=%d n_sub=%d", comp_cap, nt);
                    ok = 0; break;
                }

                int iters = dsg_cuda_fast_tiling() ? ((nt <= 8) ? 50 : 20) : 4;
                double t_pre[16], t_cnd[16], t_pst[16];
                for (int w = -1; w < reps; w++) {
                    double t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        (void)dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], it1, 256, a1, 14);
                    }
                    (void)dsg_sync(eng->stream);
                    double dt_pre = (ds_core_mono_us() - t0) / (double)iters;

                    t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        (void)dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE_GROUPED], itg, 256, ag, 14);
                    }
                    (void)dsg_sync(eng->stream);
                    double dt_cnd = (ds_core_mono_us() - t0) / (double)iters;

                    t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        (void)dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], it1, 256, a1, 14);
                    }
                    (void)dsg_sync(eng->stream);
                    double dt_pst = (ds_core_mono_us() - t0) / (double)iters;

                    if (w >= 0) { t_pre[w] = dt_pre; t_cnd[w] = dt_cnd; t_pst[w] = dt_pst; }
                }
                double m_pre = ds_core_median_us(t_pre, reps);
                double m_cnd = ds_core_median_us(t_cnd, reps);
                double m_pst = ds_core_median_us(t_pst, reps);
                double ctl_ref = (m_pre > m_pst) ? m_pre : m_pst;
                char lbl[48];
                snprintf(lbl, sizeof(lbl), "kv_cap=%-4d ratio=%d n_sub=%-2d", comp_cap, ratio, nt);
                printf("%-30s | 0-ULP  | %10.2f | %10.2f | %11.2f | %5.2fx\n",
                       lbl, m_pre, m_cnd, m_pst, (m_cnd > 0.0) ? (ctl_ref / m_cnd) : 0.0);
            }
        }
        dsg_free(d_cs); dsg_free(d_iq); dsg_free(d_iw); dsg_free(d_kd); dsg_free(d_ks); dsg_free(d_ref); dsg_free(d_grp);
        free(h_cs); free(h_iq); free(h_iw); free(h_kd); free(h_ks); free(h_ref); free(h_grp);
        if (!ok) return DS_ERR_ADMIT;
    }

    printf("\n=== [Bench 1271-B] Strided Token-Major `wo_a` (`o_groups=8, o_lora=1024, g_dim=4096, FP8_UE8M0`) ===\n");
    printf("shape                          | parity | ctl_pre_us | cand_us    | ctl_post_us | speedup\n");
    printf("-------------------------------+--------+------------+------------+-------------+--------\n");
    {
        const int o_groups = 8, o_lora = 1024, g_dim = 4096, max_nt = 64;
        const int rows = o_groups * o_lora;         /* 8192 */
        const int out_stride = rows + 256;          /* 8448 strided token-major */
        const int in_stride = o_groups * g_dim;     /* 32768 */
        size_t w_bytes = (size_t)rows * (size_t)g_dim;
        size_t sc_cnt  = ((size_t)rows / 32u) * ((size_t)g_dim / 32u);
        size_t x_cnt   = (size_t)max_nt * (size_t)in_stride;
        size_t pk_cnt  = (size_t)max_nt * (size_t)rows;
        size_t st_cnt  = (size_t)max_nt * (size_t)out_stride;

        uint8_t *h_w = (uint8_t *)malloc(w_bytes);
        uint8_t *h_s = (uint8_t *)malloc(sc_cnt);
        float   *h_x = (float *)malloc(x_cnt * sizeof(float));
        float   *h_ctl = (float *)malloc(st_cnt * sizeof(float));
        float   *h_cnd = (float *)malloc(st_cnt * sizeof(float));
        if (!h_w || !h_s || !h_x || !h_ctl || !h_cnd) {
            free(h_w); free(h_s); free(h_x); free(h_ctl); free(h_cnd);
            return DS_ERR_MEMORY;
        }
        for (size_t i = 0; i < w_bytes; i++) h_w[i] = (uint8_t)((i * 37u + 13u) & 127u);
        for (size_t i = 0; i < sc_cnt; i++) h_s[i] = (uint8_t)(123u + (i % 4u));
        for (size_t i = 0; i < x_cnt; i++) h_x[i] = 0.5f * cosf((float)((i % 4093u) + 3u) * 0.019f);

        DsGpuMat mw;
        memset(&mw, 0, sizeof(mw));
        mw.qtype = DS_QT_FP8_UE8M0;
        mw.w_u16_count = (int64_t)(w_bytes / 2u);
        mw.sc_u8_count = (int64_t)sc_cnt;
        DsGpuBuf d_x = (DsGpuBuf)0, d_pk = (DsGpuBuf)0, d_ctl = (DsGpuBuf)0, d_cnd = (DsGpuBuf)0;
        DsGpuBuf saved_act_q = eng->act_q_buf;
        DsGpuBuf bench_act_q = (DsGpuBuf)0;
        int ok = (dsg_alloc(w_bytes, &mw.w_buf) == DS_OK &&
                  dsg_alloc(sc_cnt, &mw.sc_buf) == DS_OK &&
                  dsg_alloc(x_cnt * sizeof(float), &d_x) == DS_OK &&
                  dsg_alloc(x_cnt * sizeof(float), &bench_act_q) == DS_OK &&
                  dsg_alloc(pk_cnt * sizeof(float), &d_pk) == DS_OK &&
                  dsg_alloc(st_cnt * sizeof(float), &d_ctl) == DS_OK &&
                  dsg_alloc(st_cnt * sizeof(float), &d_cnd) == DS_OK &&
                  dsg_upload(mw.w_buf, 0, h_w, w_bytes, eng->stream) == DS_OK &&
                  dsg_upload(mw.sc_buf, 0, h_s, sc_cnt, eng->stream) == DS_OK &&
                  dsg_upload(d_x, 0, h_x, x_cnt * sizeof(float), eng->stream) == DS_OK);
        if (ok) {
            eng->act_q_buf = bench_act_q;
            int64_t qblks = (int64_t)max_nt * (int64_t)(in_stride / 32);
            ok = (ds_launch_quantize_act_fp8(eng, qblks, d_x, 0, (int64_t)x_cnt) == DS_OK &&
                  dsg_sync(eng->stream) == DS_OK);
        }

        const int nts[3] = { 4, 8, 64 };
        for (int ti = 0; ok && ti < 3; ti++) {
            int nt = nts[ti];
            size_t cur_st_b = (size_t)nt * (size_t)out_stride * sizeof(float);
            (void)dsg_zero_buf(d_ctl, cur_st_b, eng->stream);
            (void)dsg_zero_buf(d_cnd, cur_st_b, eng->stream);

            /* Verify 0-ULP parity between packed + strided scatter (`ctl`) and direct strided (`cand`). */
            ds_set_1271_bench_mode(0, 0);
            if (ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, nt, rows, d_x, d_pk, 1) != DS_OK) { ok = 0; break; }
            for (int t = 0; t < nt; t++) {
                if (dsg_copy_d2d(d_ctl, (size_t)t * (size_t)out_stride * sizeof(float),
                                 d_pk, (size_t)t * (size_t)rows * sizeof(float),
                                 (size_t)rows * sizeof(float), eng->stream) != DS_OK) { ok = 0; break; }
            }
            if (!ok ||
                ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, nt, out_stride, d_x, d_cnd, 1) != DS_OK ||
                dsg_download(h_ctl, d_ctl, 0, cur_st_b, eng->stream) != DS_OK ||
                dsg_download(h_cnd, d_cnd, 0, cur_st_b, eng->stream) != DS_OK ||
                dsg_sync(eng->stream) != DS_OK) { ok = 0; break; }
            if (memcmp(h_ctl, h_cnd, cur_st_b) != 0) {
                ds_set_err("bench-1271 strided wo_a 0-ULP mismatch at n_sub=%d", nt);
                ok = 0; break;
            }

            int iters = (nt <= 8) ? 40 : 20;
            double t_pre[16], t_cnd[16], t_pst[16];
            for (int w = -1; w < reps; w++) {
                double t0 = ds_core_mono_us();
                for (int it = 0; it < iters; it++) {
                    (void)ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, nt, rows, d_x, d_pk, 1);
                    for (int t = 0; t < nt; t++) {
                        (void)dsg_copy_d2d(d_ctl, (size_t)t * (size_t)out_stride * sizeof(float),
                                           d_pk, (size_t)t * (size_t)rows * sizeof(float),
                                           (size_t)rows * sizeof(float), eng->stream);
                    }
                }
                (void)dsg_sync(eng->stream);
                double dt_pre = (ds_core_mono_us() - t0) / (double)iters;

                t0 = ds_core_mono_us();
                for (int it = 0; it < iters; it++) {
                    (void)ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, nt, out_stride, d_x, d_cnd, 1);
                }
                (void)dsg_sync(eng->stream);
                double dt_cnd = (ds_core_mono_us() - t0) / (double)iters;

                t0 = ds_core_mono_us();
                for (int it = 0; it < iters; it++) {
                    (void)ds_launch_grouped_wo_a_strided(eng, &mw, o_groups, o_lora, g_dim, nt, rows, d_x, d_pk, 1);
                    for (int t = 0; t < nt; t++) {
                        (void)dsg_copy_d2d(d_ctl, (size_t)t * (size_t)out_stride * sizeof(float),
                                           d_pk, (size_t)t * (size_t)rows * sizeof(float),
                                           (size_t)rows * sizeof(float), eng->stream);
                    }
                }
                (void)dsg_sync(eng->stream);
                double dt_pst = (ds_core_mono_us() - t0) / (double)iters;

                if (w >= 0) { t_pre[w] = dt_pre; t_cnd[w] = dt_cnd; t_pst[w] = dt_pst; }
            }
            double m_pre = ds_core_median_us(t_pre, reps);
            double m_cnd = ds_core_median_us(t_cnd, reps);
            double m_pst = ds_core_median_us(t_pst, reps);
            double ctl_ref = (m_pre > m_pst) ? m_pre : m_pst;
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "wo_a[8x1024x4096] n_sub=%-2d", nt);
            printf("%-30s | 0-ULP  | %10.2f | %10.2f | %11.2f | %5.2fx\n",
                   lbl, m_pre, m_cnd, m_pst, (m_cnd > 0.0) ? (ctl_ref / m_cnd) : 0.0);
        }
        eng->act_q_buf = saved_act_q;
        dsg_free(mw.w_buf); dsg_free(mw.sc_buf); dsg_free(d_x); dsg_free(bench_act_q);
        dsg_free(d_pk); dsg_free(d_ctl); dsg_free(d_cnd);
        free(h_w); free(h_s); free(h_x); free(h_ctl); free(h_cnd);
        if (!ok) return DS_ERR_ADMIT;
    }
    fflush(stdout);
    return DS_OK;
}

#endif /* PSIONIC_DEEPSEEK_GPU_CORE_H */
