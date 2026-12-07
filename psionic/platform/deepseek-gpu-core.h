/* Firm reason: 5 (shared backend-neutral GPU execution core for DeepSeek-V4.1 Metal 4 and CUDA .ptxb runtimes; all kernels, #authority admission, Ch 96 hot-cache, and prompt-skip logic come from psionic/lib/deepseek/) */
#ifndef PSIONIC_DEEPSEEK_GPU_CORE_H
#define PSIONIC_DEEPSEEK_GPU_CORE_H

#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    "ds_clamped_swiglu"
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
    256  /* ds_clamped_swiglu */
};

static char g_ds_err[512];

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
}

const char *ds_role_name(int role) {
    switch (role) {
        case DS_ROLE_COLOCATED:   return "colocated";
        case DS_ROLE_PREFILL_L20: return "prefill_l20";
        case DS_ROLE_DECODE:      return "decode";
        default:                  return "invalid";
    }
}

int ds_parse_role(const char *s, int *out_role) {
    if (!s || !out_role) return 0;
    if (strcmp(s, "colocated") == 0)   { *out_role = DS_ROLE_COLOCATED;   return 1; }
    if (strcmp(s, "prefill_l20") == 0) { *out_role = DS_ROLE_PREFILL_L20; return 1; }
    if (strcmp(s, "decode") == 0)      { *out_role = DS_ROLE_DECODE;      return 1; }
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
    const uint8_t *host_engram_table;
    size_t host_engram_bytes;
    DsGpuBuf engram_q, engram_k;
    DsGpuMat engram_wkv;

    DsGpuBuf attn_norm;
    DsGpuMat wq, wkv, wo;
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
    DsGpuBuf vram_experts_w;
    DsGpuBuf vram_experts_sc;
    int has_vram_w, has_vram_sc;

    /* Persistent per-layer circular FP8 window KV cache [win_cap, head_dim]. */
    DsGpuBuf win_data;
    DsGpuBuf win_scales;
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

struct DsEngine {
    DsModelConfig cfg;
    int active_layers;
    size_t gpu_weight_bytes;
    size_t gpu_total_alloc_bytes;
    DsGpuModule module;
    DsGpuKernel kernels[DSK_COUNT];
    DsGpuStream stream;

    DsGpuBuf zero_buf;
    DsGpuBuf grids_buf;
    DsGpuBuf rope_win_buf;
    DsGpuBuf rope_comp_buf;
    float *owned_rope_win;
    float *owned_rope_comp;

    DsGpuMat embed;
    DsGpuBuf final_norm;
    DsGpuMat lm_head;
    DsGpuLayer layers[DS_MAX_LAYERS];
    DsGpuKvOwner kv_owners[DS_KV_OWNERS];

    /* Chunk-scoped device workspace (sized for max_chunk tokens). */
    DsGpuBuf tok_ids_buf;
    DsGpuBuf x_hc_a, x_hc_b;
    DsGpuBuf carry_a, carry_b;
    DsGpuBuf sub_buf, mix_buf, norm_buf, act_q_buf;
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

    /* Host staging buffers for Ch 96 MoE routing & Engram row gather. */
    int32_t *h_rids;
    float *h_rwts;
    int32_t *h_disp_tok;
    float *h_disp_wt;
    int32_t *h_disp_slot;
    int32_t *h_tok_map;
    uint8_t *h_miss_w;
    uint8_t *h_miss_sc;
    uint8_t *h_engram_pkt;

    /* Ch 96 #authority hot-cache state (`hot-cache.coax` / `hot-swap.coax`). */
    coax_t_DcConfig hot_cfg;
    coax_t_DcHeader hot_head;
    int64_t *hot_heat;
    int64_t *hot_slots;
    int64_t *hot_work_h;
    int64_t *hot_work_s;
    coax_t_DcMove *hot_moves;
    coax_t_DcMove *hot_moves_w;
    int64_t *hot_init_profile;

    /* Sequence position & 4-gram Engram token lookback state. */
    int seq_len;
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

static DsStatus ds_launch_matvec(
    DsEngine *eng, const DsGpuMat *mat, int rows, int cols, int n_tok,
    DsGpuBuf x_f32_buf, size_t x_byte_off, DsGpuBuf out_buf, size_t out_byte_off
) {
    DsGpuBuf xin = x_f32_buf;
    size_t xin_off = x_byte_off;
    DsStatus st;
    if (ds_matrix_needs_act_fp8(mat->qtype)) {
        int64_t n_blocks = (int64_t)n_tok * (int64_t)(cols / 32);
        DsGpuArg qargs[3];
        qargs[0] = dsg_arg_int(n_blocks);
        qargs[1] = dsg_arg_view(x_f32_buf, x_byte_off, (int64_t)n_tok * cols);
        qargs[2] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_tok * cols);
        st = dsg_launch(eng->stream, eng->kernels[DSK_QUANTIZE_ACT_FP8], n_blocks,
                        G_DSK_THREADS[DSK_QUANTIZE_ACT_FP8], qargs, 3);
        if (st != DS_OK) return st;
        xin = eng->act_q_buf;
        xin_off = 0;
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

/* Re-seeds Ch 96 hot-expert residency and uploads initial resident slots to VRAM. */
static DsStatus ds_seed_hot_cache(DsEngine *eng) {
    const DsModelConfig *c = &eng->cfg;
    int64_t total_exp = (int64_t)eng->active_layers * c->n_experts;
    int64_t total_slots = (int64_t)eng->active_layers * c->vram_slots_per_layer;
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
    if (c->vram_slots_per_layer > 0) {
        coax_t_DcState st_coax;
        coax_v_s64 v_prop = { eng->hot_work_s, total_slots };
        coax_v_t_DcMove v_mv = { eng->hot_moves, total_slots };
        coax_v_s64 v_sw = { eng->hot_work_h, total_slots };
        coax_v_t_DcMove v_mw = { eng->hot_moves_w, total_slots };
        coax_t_DcPlan pl;
        int64_t m;
        st_coax.head = eng->hot_head;
        st_coax.heat = v_heat;
        st_coax.slots = v_slots;
        pl = dc_plan(eng->hot_cfg, st_coax, v_prop, v_mv, v_sw, v_mw, 0);
        if (pl.status != COAX_DsStatus_ok) {
            ds_set_err("dc_plan initial seed failed with status %u", (unsigned)pl.status);
            return DS_ERR_ADMIT;
        }
        for (m = 0; m < pl.ticket.count; m++) {
            int64_t slot_global = eng->hot_moves[m].slot;
            int64_t key = eng->hot_moves[m].key;
            int l = (int)(slot_global / c->vram_slots_per_layer);
            int s = (int)(slot_global % c->vram_slots_per_layer);
            int eid = (int)(key % c->n_experts);
            DsGpuLayer *gl = &eng->layers[l];
            if (gl->has_moe && gl->has_vram_w) {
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
            }
        }
        memcpy(eng->hot_slots, eng->hot_work_s, (size_t)total_slots * sizeof(int64_t));
        eng->hot_head.revision += 1;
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
    eng->last_tok[0] = -1;
    eng->last_tok[1] = -1;
    eng->last_tok[2] = -1;
    memset(&eng->stats, 0, sizeof(eng->stats));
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
    for (l = 0; l < eng->active_layers; l++) {
        st = dsg_upload(eng->layers[l].win_data, 0, init_scales, (size_t)c->win_cap * (size_t)c->head_dim, eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    memset(init_scales, 127, sc_bytes);
    for (l = 0; l < eng->active_layers; l++) {
        st = dsg_upload(eng->layers[l].win_scales, 0, init_scales, sc_bytes, eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        st = dsg_upload(eng->kv_owners[ow].old_kv, 0, zeros_f, (size_t)c->head_dim * sizeof(float), eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
        st = dsg_upload(eng->kv_owners[ow].old_gate, 0, zeros_f, (size_t)c->head_dim * sizeof(float), eng->stream);
        if (st != DS_OK) { free(init_scales); free(zeros_f); return st; }
    }
    free(init_scales);
    free(zeros_f);

    st = ds_seed_hot_cache(eng);
    if (st != DS_OK) return st;
    return dsg_sync(eng->stream);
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
    DsStatus st;
    int l, ow;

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
        (cfg->role != DS_ROLE_COLOCATED && cfg->role != DS_ROLE_PREFILL_L20 && cfg->role != DS_ROLE_DECODE)) {
        ds_set_err("invalid DsModelConfig dimensions or role");
        return DS_ERR_ARG;
    }
    if (cfg->role == DS_ROLE_PREFILL_L20 &&
        (cfg->candidate_source < 20 || cfg->candidate_source + 1 >= cfg->layers)) {
        ds_set_err("DS_ROLE_PREFILL_L20 requires candidate_source >= 20 and < layers - 1");
        return DS_ERR_ARG;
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
    eng->active_layers = (cfg->role == DS_ROLE_PREFILL_L20) ? (cfg->candidate_source + 1) : cfg->layers;

    st = dsg_stream_create(&eng->stream);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    st = dsg_compile(kernel_image, kernel_image_bytes, &eng->module, eng->kernels);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    st = ds_alloc_tracked(eng, 64, 0, &eng->zero_buf);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    ds_fill_iq_grids_u32(grids);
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

    /* Upload >= 8-bit embed; skip final_norm & lm_head on DS_ROLE_PREFILL_L20! */
    st = ds_upload_mat(eng, &weights->embed, cfg->vocab, cfg->dim, 1, "embed.weight", &eng->embed);
    if (st != DS_OK) { ds_engine_close(eng); return st; }
    if (cfg->role != DS_ROLE_PREFILL_L20) {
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

    /* Upload per-layer trunk tensors and allocate window KV + Ch 96 VRAM hot-expert buffers for active_layers. */
    for (l = 0; l < eng->active_layers; l++) {
        const DsLayerWeights *lw = &weights->layers[l];
        DsGpuLayer *gl = &eng->layers[l];
        size_t hc_fn_bytes = 24u * 4u * (size_t)cfg->dim * sizeof(float);

        if (ds_upload_vec(eng, lw->hc_attn_fn, hc_fn_bytes, "hc_attn_fn", &gl->hc_attn_fn) != DS_OK ||
            ds_upload_vec(eng, lw->hc_attn_scale, 3u * sizeof(float), "hc_attn_scale", &gl->hc_attn_scale) != DS_OK ||
            ds_upload_vec(eng, lw->hc_attn_base, 24u * sizeof(float), "hc_attn_base", &gl->hc_attn_base) != DS_OK ||
            ds_upload_vec(eng, lw->hc_ffn_fn, hc_fn_bytes, "hc_ffn_fn", &gl->hc_ffn_fn) != DS_OK ||
            ds_upload_vec(eng, lw->hc_ffn_scale, 3u * sizeof(float), "hc_ffn_scale", &gl->hc_ffn_scale) != DS_OK ||
            ds_upload_vec(eng, lw->hc_ffn_base, 24u * sizeof(float), "hc_ffn_base", &gl->hc_ffn_base) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_ARG;
        }

        gl->has_engram = lw->has_engram;
        if (lw->has_engram) {
            int sp = (l >= 20) ? 1 : 0;
            size_t row_b = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
            if (!lw->host_engram_table || cfg->engram_rows_total < 24 ||
                lw->host_engram_bytes < (size_t)cfg->engram_rows_total * row_b) {
                ds_set_err("invalid host_engram_table on layer %d", l);
                ds_engine_close(eng);
                return DS_ERR_ARG;
            }
            gl->engram_slot_pair = sp;
            gl->host_engram_table = lw->host_engram_table;
            gl->host_engram_bytes = lw->host_engram_bytes;
            if (ds_upload_vec(eng, lw->engram_q_bf16, 4u * (size_t)cfg->dim * 2u, "engram_q", &gl->engram_q) != DS_OK ||
                ds_upload_vec(eng, lw->engram_k_bf16, 4u * (size_t)cfg->dim * 2u, "engram_k", &gl->engram_k) != DS_OK ||
                ds_upload_mat(eng, &lw->engram_wkv, 5 * cfg->dim, 6144, 1, "engram.wkv", &gl->engram_wkv) != DS_OK) {
                ds_engine_close(eng);
                return DS_ERR_ADMIT;
            }
        }

        if (ds_upload_vec(eng, lw->attn_norm_bf16, (size_t)cfg->dim * 2u, "attn_norm", &gl->attn_norm) != DS_OK ||
            ds_upload_mat(eng, &lw->wq, cfg->q_heads * cfg->head_dim, cfg->dim, 1, "attn.wq", &gl->wq) != DS_OK ||
            ds_upload_mat(eng, &lw->wkv, cfg->head_dim, cfg->dim, 1, "attn.wkv", &gl->wkv) != DS_OK ||
            ds_upload_mat(eng, &lw->wo, cfg->dim, cfg->q_heads * cfg->head_dim, 1, "attn.wo", &gl->wo) != DS_OK ||
            ds_upload_vec(eng, lw->attn_sink_f32, (size_t)cfg->q_heads * sizeof(float), "attn_sink", &gl->attn_sink) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_ADMIT;
        }

        gl->is_kv_owner = lw->is_kv_owner;
        gl->kv_owner_slot = -1;
        if (lw->is_kv_owner) {
            for (ow = 0; ow < DS_KV_OWNERS; ow++) {
                if (cfg->kv_sources[ow] == l) { gl->kv_owner_slot = ow; break; }
            }
            if (gl->kv_owner_slot < 0) {
                ds_set_err("layer %d marked is_kv_owner but not in kv_sources", l);
                ds_engine_close(eng);
                return DS_ERR_ARG;
            }
            if (ds_upload_mat(eng, &lw->comp_wkv, cfg->head_dim, cfg->dim, 1, "compressor.wkv", &gl->comp_wkv) != DS_OK ||
                ds_upload_vec(eng, lw->comp_norm_bf16, (size_t)cfg->head_dim * 2u, "compressor.norm", &gl->comp_norm) != DS_OK ||
                ds_upload_vec(eng, lw->idx_wk_bf16, (size_t)cfg->idx_dim * (size_t)cfg->head_dim * 2u, "indexer.wk", &gl->idx_wk) != DS_OK ||
                ds_upload_vec(eng, lw->idx_knorm_bf16, (size_t)cfg->idx_dim * 2u, "indexer.k_norm", &gl->idx_knorm) != DS_OK) {
                ds_engine_close(eng);
                return DS_ERR_ADMIT;
            }
            if (cfg->ratios[l] == 2) {
                if (ds_upload_mat(eng, &lw->comp_wgate, cfg->head_dim, cfg->dim, 1, "compressor.wgate", &gl->comp_wgate) != DS_OK) {
                    ds_engine_close(eng);
                    return DS_ERR_ADMIT;
                }
            }
        }

        gl->has_indexer = lw->has_indexer;
        if (lw->has_indexer) {
            if (ds_upload_mat(eng, &lw->idx_wq, cfg->idx_heads * cfg->idx_dim, cfg->dim, 1, "indexer.wq", &gl->idx_wq) != DS_OK ||
                ds_upload_mat(eng, &lw->idx_ww, cfg->idx_heads, cfg->dim, 1, "indexer.weights_proj", &gl->idx_ww) != DS_OK) {
                ds_engine_close(eng);
                return DS_ERR_ADMIT;
            }
        }

        if (ds_upload_vec(eng, lw->ffn_norm_bf16, (size_t)cfg->dim * 2u, "ffn_norm", &gl->ffn_norm) != DS_OK ||
            ds_upload_mat(eng, &lw->shared_w1, cfg->shared_inter, cfg->dim, 1, "shared.w1", &gl->shared_w1) != DS_OK ||
            ds_upload_mat(eng, &lw->shared_w3, cfg->shared_inter, cfg->dim, 1, "shared.w3", &gl->shared_w3) != DS_OK ||
            ds_upload_mat(eng, &lw->shared_w2, cfg->dim, cfg->shared_inter, 1, "shared.w2", &gl->shared_w2) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_ADMIT;
        }

        gl->has_moe = lw->has_moe;
        if (lw->has_moe) {
            if (lw->router_gate.qtype != DS_QT_BF16 && lw->router_gate.qtype != DS_QT_F32) {
                ds_set_err("layer %d router_gate qtype=%d must stay >= BF16", l, lw->router_gate.qtype);
                ds_engine_close(eng);
                return DS_ERR_ADMIT;
            }
            if (!lw->host_experts_w || lw->expert_stride_bytes == 0 || (lw->expert_stride_bytes & 1u) != 0u) {
                ds_set_err("layer %d missing host_experts_w", l);
                ds_engine_close(eng);
                return DS_ERR_ARG;
            }
            if (ds_upload_mat(eng, &lw->router_gate, cfg->n_experts, cfg->dim, 1, "ffn.gate.weight", &gl->router_gate) != DS_OK ||
                ds_upload_vec(eng, lw->router_bias_f32, (size_t)cfg->n_experts * sizeof(float), "ffn.gate.bias", &gl->router_bias) != DS_OK) {
                ds_engine_close(eng);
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
            if (cfg->vram_slots_per_layer > 0) {
                if (ds_alloc_tracked(eng, (size_t)cfg->vram_slots_per_layer * lw->expert_stride_bytes, 1, &gl->vram_experts_w) != DS_OK) {
                    ds_engine_close(eng);
                    return DS_ERR_MEMORY;
                }
                gl->has_vram_w = 1;
                if (lw->expert_scale_stride > 0) {
                    if (ds_alloc_tracked(eng, (size_t)cfg->vram_slots_per_layer * lw->expert_scale_stride, 1, &gl->vram_experts_sc) != DS_OK) {
                        ds_engine_close(eng);
                        return DS_ERR_MEMORY;
                    }
                    gl->has_vram_sc = 1;
                } else {
                    gl->vram_experts_sc = eng->zero_buf;
                }
            } else {
                gl->vram_experts_w = eng->zero_buf;
                gl->vram_experts_sc = eng->zero_buf;
            }
        }

        if (ds_alloc_tracked(eng, (size_t)cfg->win_cap * (size_t)cfg->head_dim, 0, &gl->win_data) != DS_OK ||
            ds_alloc_tracked(eng, (size_t)cfg->win_cap * (size_t)(cfg->head_dim / 32), 0, &gl->win_scales) != DS_OK) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
    }

    /* Allocate chunk-scoped GPU workspace & host Ch 96 / Engram staging buffers. */
    {
        size_t mc = (size_t)cfg->max_chunk;
        size_t dim = (size_t)cfg->dim;
        size_t max_in_cols = dim;
        size_t max_comp = 1;
        size_t max_exp_stride = 2;
        size_t max_exp_sc = 1;
        size_t max_disp = mc * (size_t)cfg->top_k;
        size_t max_miss = (size_t)cfg->n_experts < max_disp ? (size_t)cfg->n_experts : max_disp;
        size_t max_attend;
        size_t blocks_per_tok;

        if ((size_t)(cfg->q_heads * cfg->head_dim) > max_in_cols) max_in_cols = (size_t)(cfg->q_heads * cfg->head_dim);
        if ((size_t)cfg->shared_inter > max_in_cols) max_in_cols = (size_t)cfg->shared_inter;
        if (6144u > max_in_cols) max_in_cols = 6144u;
        for (ow = 0; ow < DS_KV_OWNERS; ow++) {
            if ((size_t)eng->kv_owners[ow].comp_cap > max_comp) max_comp = (size_t)eng->kv_owners[ow].comp_cap;
        }
        for (l = 0; l < eng->active_layers; l++) {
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

        if (ds_alloc_tracked(eng, mc * sizeof(int32_t), 0, &eng->tok_ids_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * dim * sizeof(float), 0, &eng->x_hc_a) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * dim * sizeof(float), 0, &eng->x_hc_b) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * sizeof(float), 0, &eng->carry_a) != DS_OK ||
            ds_alloc_tracked(eng, mc * 4u * sizeof(float), 0, &eng->carry_b) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->sub_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 24u * sizeof(float), 0, &eng->mix_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->norm_buf) != DS_OK ||
            ds_alloc_tracked(eng, act_q_elems * sizeof(float), 0, &eng->act_q_buf) != DS_OK ||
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
            ds_alloc_tracked(eng, mc * 24u * 264u, 0, &eng->engram_pkt_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 6144u * sizeof(float), 0, &eng->engram_rows_f32_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * 5u * dim * sizeof(float), 0, &eng->engram_kv_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_g_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_u_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->shared_inter * sizeof(float), 0, &eng->shared_act_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * dim * sizeof(float), 0, &eng->shared_out_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->n_experts * sizeof(float), 0, &eng->rlogits_buf) != DS_OK ||
            ds_alloc_tracked(eng, mc * (size_t)cfg->n_experts, 0, &eng->rused_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->rids_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(float), 0, &eng->rwts_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->disp_tok_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(float), 0, &eng->disp_wt_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->disp_slot_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * sizeof(int32_t), 0, &eng->tok_map_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_miss * max_exp_stride, 0, &eng->miss_w_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_miss * max_exp_sc, 0, &eng->miss_sc_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * (size_t)cfg->inter * sizeof(float), 0, &eng->moe_act_buf) != DS_OK ||
            ds_alloc_tracked(eng, max_disp * dim * sizeof(float), 0, &eng->moe_part_buf) != DS_OK ||
            (cfg->role != DS_ROLE_PREFILL_L20 &&
             (ds_alloc_tracked(eng, dim * sizeof(float), 0, &eng->readout_buf) != DS_OK ||
              ds_alloc_tracked(eng, (size_t)cfg->vocab * sizeof(float), 0, &eng->logits_buf) != DS_OK))) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }

        eng->h_rids = (int32_t *)malloc(max_disp * sizeof(int32_t));
        eng->h_rwts = (float *)malloc(max_disp * sizeof(float));
        eng->h_disp_tok = (int32_t *)malloc(max_disp * sizeof(int32_t));
        eng->h_disp_wt = (float *)malloc(max_disp * sizeof(float));
        eng->h_disp_slot = (int32_t *)malloc(max_disp * sizeof(int32_t));
        eng->h_tok_map = (int32_t *)malloc(max_disp * sizeof(int32_t));
        eng->h_miss_w = (uint8_t *)malloc(max_miss * max_exp_stride);
        eng->h_miss_sc = (uint8_t *)malloc(max_miss * max_exp_sc);
        eng->h_engram_pkt = (uint8_t *)malloc(mc * 24u * 264u);
        if (!eng->h_rids || !eng->h_rwts || !eng->h_disp_tok || !eng->h_disp_wt ||
            !eng->h_disp_slot || !eng->h_tok_map || !eng->h_miss_w || !eng->h_miss_sc || !eng->h_engram_pkt) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
    }

    /* Initialize Ch 96 #authority hot-cache arrays & initial heat profile. */
    {
        int64_t total_exp = (int64_t)eng->active_layers * cfg->n_experts;
        int64_t total_slots = (int64_t)eng->active_layers * cfg->vram_slots_per_layer;
        int64_t slot_alloc = total_slots > 0 ? total_slots : 1;
        int64_t work_alloc = total_exp > slot_alloc ? total_exp : slot_alloc;
        eng->hot_cfg.layers = eng->active_layers;
        eng->hot_cfg.experts = cfg->n_experts;
        eng->hot_cfg.slots = cfg->vram_slots_per_layer;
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
        if (!eng->hot_heat || !eng->hot_slots || !eng->hot_work_h || !eng->hot_work_s ||
            !eng->hot_moves || !eng->hot_moves_w || !eng->hot_init_profile) {
            ds_engine_close(eng);
            return DS_ERR_MEMORY;
        }
        for (l = 0; l < eng->active_layers; l++) {
            int e;
            const uint16_t *ih = weights->layers[l].initial_heat;
            for (e = 0; e < cfg->n_experts; e++) {
                eng->hot_init_profile[l * cfg->n_experts + e] = ih ? (int64_t)ih[e] : (int64_t)(cfg->n_experts - e);
            }
        }
    }

    st = ds_engine_reset(eng);
    if (st != DS_OK) { ds_engine_close(eng); return st; }

    *out_engine = eng;
    return DS_OK;
}

void ds_engine_close(DsEngine *eng) {
    int l, ow;
    if (!eng) return;
    ds_free_mat(&eng->embed);
    dsg_free(eng->final_norm);
    ds_free_mat(&eng->lm_head);
    for (l = 0; l < eng->active_layers; l++) {
        DsGpuLayer *gl = &eng->layers[l];
        dsg_free(gl->hc_attn_fn); dsg_free(gl->hc_attn_scale); dsg_free(gl->hc_attn_base);
        dsg_free(gl->hc_ffn_fn);  dsg_free(gl->hc_ffn_scale);  dsg_free(gl->hc_ffn_base);
        if (gl->has_engram) {
            dsg_free(gl->engram_q); dsg_free(gl->engram_k); ds_free_mat(&gl->engram_wkv);
        }
        dsg_free(gl->attn_norm);
        ds_free_mat(&gl->wq); ds_free_mat(&gl->wkv); ds_free_mat(&gl->wo);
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
        }
        dsg_free(gl->win_data); dsg_free(gl->win_scales);
    }
    for (ow = 0; ow < DS_KV_OWNERS; ow++) {
        dsg_free(eng->kv_owners[ow].old_kv); dsg_free(eng->kv_owners[ow].old_gate);
        dsg_free(eng->kv_owners[ow].comp_data); dsg_free(eng->kv_owners[ow].comp_scales);
        dsg_free(eng->kv_owners[ow].key_data); dsg_free(eng->kv_owners[ow].key_scales);
    }
    dsg_free(eng->tok_ids_buf);
    dsg_free(eng->x_hc_a); dsg_free(eng->x_hc_b);
    dsg_free(eng->carry_a); dsg_free(eng->carry_b);
    dsg_free(eng->sub_buf); dsg_free(eng->mix_buf); dsg_free(eng->norm_buf); dsg_free(eng->act_q_buf);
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
    dsg_free(eng->zero_buf);

    dsg_unload(eng->module, eng->kernels);
    dsg_stream_destroy(eng->stream);

    free(eng->owned_rope_win); free(eng->owned_rope_comp);
    free(eng->h_rids); free(eng->h_rwts);
    free(eng->h_disp_tok); free(eng->h_disp_wt); free(eng->h_disp_slot); free(eng->h_tok_map);
    free(eng->h_miss_w); free(eng->h_miss_sc); free(eng->h_engram_pkt);
    free(eng->hot_heat); free(eng->hot_slots); free(eng->hot_work_h); free(eng->hot_work_s);
    free(eng->hot_moves); free(eng->hot_moves_w); free(eng->hot_init_profile);
    free(eng);
}

int ds_engine_seq_len(const DsEngine *eng) {
    return eng ? eng->seq_len : 0;
}

int ds_engine_role(const DsEngine *eng) {
    return eng ? eng->cfg.role : DS_ROLE_COLOCATED;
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

/* Executes one layer `l` on `n_sub` active tokens starting at `pos_base` (`active_off` inside chunk). */
static DsStatus ds_run_layer_span(
    DsEngine *eng,
    int l,
    const int32_t *chunk_tokens,
    int chunk_start_pos,
    const int32_t *all_prompt_tokens, /* non-NULL during prefill from 0 */
    int active_off,
    int n_sub,
    DsGpuBuf x_cur, DsGpuBuf c_cur,
    DsGpuBuf x_tmp, DsGpuBuf c_tmp,
    int *used_decode_ids, int *n_used_decode
) {
    const DsModelConfig *cfg = &eng->cfg;
    DsGpuLayer *gl = &eng->layers[l];
    int dim = cfg->dim;
    int pos_base = chunk_start_pos + active_off;
    size_t x_off = (size_t)active_off * 4u * (size_t)dim * sizeof(float);
    size_t c_off = (size_t)active_off * 4u * sizeof(float);
    int64_t x_cnt = (int64_t)n_sub * 4 * dim;
    int64_t c_cnt = (int64_t)n_sub * 4;
    DsStatus st;

    /* 1. Optional Host-Mmap 24-Row Engram Gather + Decode + Signed-Sqrt 4-Stream Gate! */
    if (gl->has_engram) {
        size_t row_b = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
        int t;
        for (t = 0; t < n_sub; t++) {
            int gpos = pos_base + t;
            int look[4];
            int32_t rows24[24];
            coax_v_s32 v_r24 = { rows24, 24 };
            int b, blocked = 0;
            for (b = 0; b < 4; b++) {
                int p = gpos - b;
                int raw_t = -1;
                if (all_prompt_tokens && p >= 0) {
                    raw_t = (int)all_prompt_tokens[p];
                } else if (chunk_start_pos == eng->seq_len) {
                    int rel = (active_off + t) - b;
                    if (rel >= 0) raw_t = (int)chunk_tokens[rel];
                    else if (-rel - 1 < 3) raw_t = eng->last_tok[-rel - 1];
                }
                if (raw_t < 0) blocked = 1;
                look[b] = blocked ? 2 : (raw_t % 99092);
            }
            (void)ds_coax_engram_rows24(look[0], look[1], look[2], look[3],
                                        gl->engram_slot_pair, cfg->engram_rows_total, v_r24);
            for (b = 0; b < 24; b++) {
                memcpy(eng->h_engram_pkt + ((size_t)t * 24u + (size_t)b) * row_b,
                       gl->host_engram_table + (size_t)rows24[b] * row_b, row_b);
            }
        }
        st = dsg_upload(eng->engram_pkt_buf, 0, eng->h_engram_pkt, (size_t)n_sub * 24u * row_b, eng->stream);
        if (st != DS_OK) return st;
        {
            int64_t total_rows = (int64_t)n_sub * 24;
            DsGpuArg args[5];
            args[0] = dsg_arg_int(total_rows);
            args[1] = dsg_arg_int(cfg->engram_qtype);
            args[2] = dsg_arg_view(eng->engram_pkt_buf, 0, (int64_t)((size_t)n_sub * 24u * row_b));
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

    /* 2. Attention Sinkhorn-20 `hc_prepare` + BF16 RMSNorm. */
    {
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
    }
    {
        DsGpuArg args[4];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[2] = dsg_arg_view(gl->attn_norm, 0, dim);
        args[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], args, 4);
        if (st != DS_OK) return st;
    }

    /* 3. MLA Q/KV Projections + RoPE + Race-Free Chunk Stage. */
    st = ds_launch_matvec(eng, &gl->wq, cfg->q_heads * cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->q_in_buf, 0);
    if (st != DS_OK) return st;
    st = ds_launch_matvec(eng, &gl->wkv, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->kv_in_buf, 0);
    if (st != DS_OK) return st;
    {
        DsGpuArg args[11];
        args[0]  = dsg_arg_int(n_sub);
        args[1]  = dsg_arg_int(pos_base);
        args[2]  = dsg_arg_int(cfg->q_heads);
        args[3]  = dsg_arg_int(cfg->head_dim);
        args[4]  = dsg_arg_int(cfg->rope_dim);
        args[5]  = dsg_arg_view(eng->rope_win_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
        args[6]  = dsg_arg_view(eng->q_in_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim);
        args[7]  = dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
        args[8]  = dsg_arg_view(eng->q_rot_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim);
        args[9]  = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
        args[10] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
        st = dsg_launch(eng->stream, eng->kernels[DSK_ROPE_KV_STAGE], n_sub,
                        G_DSK_THREADS[DSK_ROPE_KV_STAGE], args, 11);
        if (st != DS_OK) return st;
    }

    /* 4. Optional Shared KV Compressor Owner (`kv_sources = {2, 8, 14, 20}`). */
    if (gl->is_kv_owner) {
        DsGpuKvOwner *ko = &eng->kv_owners[gl->kv_owner_slot];
        int ratio = cfg->ratios[l];
        st = ds_launch_matvec(eng, &gl->comp_wkv, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->ckv_in_buf, 0);
        if (st != DS_OK) return st;
        if (ratio == 2) {
            st = ds_launch_matvec(eng, &gl->comp_wgate, cfg->head_dim, dim, n_sub, eng->norm_buf, 0, eng->cgate_in_buf, 0);
            if (st != DS_OK) return st;
        }
        {
            DsGpuArg args[19];
            args[0]  = dsg_arg_int(n_sub);
            args[1]  = dsg_arg_int(pos_base);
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
            st = dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_POOL_CHUNK], n_sub,
                            G_DSK_THREADS[DSK_COMPRESSOR_POOL_CHUNK], args, 19);
            if (st != DS_OK) return st;
        }
        if (ratio == 2) {
            DsGpuArg args[8];
            args[0] = dsg_arg_int(n_sub);
            args[1] = dsg_arg_int(pos_base);
            args[2] = dsg_arg_int(ratio);
            args[3] = dsg_arg_int(cfg->head_dim);
            args[4] = dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[5] = dsg_arg_view(eng->cgate_in_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[6] = dsg_arg_view(ko->old_kv, 0, cfg->head_dim);
            args[7] = dsg_arg_view(ko->old_gate, 0, cfg->head_dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_SAVE_CARRY], 1,
                            G_DSK_THREADS[DSK_COMPRESSOR_SAVE_CARRY], args, 8);
            if (st != DS_OK) return st;
        }
    }

    /* 5. Optional 2-Level FP4 32-Head Sparse Indexer + Layer-20 Candidate Mask + Top-K Selection. */
    {
        int ratio = cfg->ratios[l];
        int ko_idx = cfg->kv_owner_of_layer[l];
        DsGpuKvOwner *ko = (ratio > 0 && ko_idx >= 0) ? &eng->kv_owners[ko_idx] : &eng->kv_owners[0];
        if (ratio > 0 && gl->has_indexer) {
            int prod_cand = (l == cfg->candidate_source) ? 1 : 0;
            int use_cand = (l >= cfg->candidate_source) ? 1 : 0;
            size_t cand_off = (l > cfg->candidate_source) ? ((size_t)active_off * (size_t)ko->comp_cap) : 0u;
            int64_t n_blks = (ko->comp_cap + cfg->block_size - 1) / cfg->block_size;

            st = ds_launch_matvec(eng, &gl->idx_wq, cfg->idx_heads * cfg->idx_dim, dim, n_sub, eng->norm_buf, 0, eng->iq_buf, 0);
            if (st != DS_OK) return st;
            st = ds_launch_matvec(eng, &gl->idx_ww, cfg->idx_heads, dim, n_sub, eng->norm_buf, 0, eng->iw_buf, 0);
            if (st != DS_OK) return st;
            {
                DsGpuArg args[13];
                args[0]  = dsg_arg_int(n_sub);
                args[1]  = dsg_arg_int(pos_base);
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
                st = dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], n_sub,
                                G_DSK_THREADS[DSK_INDEXER_SCORE], args, 13);
                if (st != DS_OK) return st;
            }
            {
                DsGpuArg args[15];
                args[0]  = dsg_arg_int(n_sub);
                args[1]  = dsg_arg_int(pos_base);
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
                args[13] = dsg_arg_view(eng->picks_buf, 0, (int64_t)n_sub * cfg->topk);
                args[14] = dsg_arg_view(eng->counts_buf, 0, n_sub);
                st = dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SELECT], n_sub,
                                G_DSK_THREADS[DSK_INDEXER_SELECT], args, 15);
                if (st != DS_OK) return st;
            }
        }

        /* 6. MLA + `attn_sink` + FP8 Window + FP4 Sparse Compressed KV + Inverse RoPE + Ring Commit. */
        {
            int max_attend = cfg->win_cap + cfg->topk;
            int64_t items = (int64_t)n_sub * cfg->q_heads;
            DsGpuArg args[22];
            args[0]  = dsg_arg_int(n_sub);
            args[1]  = dsg_arg_int(pos_base);
            args[2]  = dsg_arg_int(ratio);
            args[3]  = dsg_arg_int(cfg->q_heads);
            args[4]  = dsg_arg_int(cfg->head_dim);
            args[5]  = dsg_arg_int(cfg->rope_dim);
            args[6]  = dsg_arg_int(cfg->win_cap);
            args[7]  = dsg_arg_int(max_attend);
            args[8]  = dsg_arg_int(cfg->topk);
            args[9]  = dsg_arg_view(eng->rope_win_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim);
            args[10] = dsg_arg_view(eng->q_rot_buf, 0, items * cfg->head_dim);
            args[11] = dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim);
            args[12] = dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32));
            args[13] = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[14] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
            args[15] = dsg_arg_view(ko->comp_data, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 2));
            args[16] = dsg_arg_view(ko->comp_scales, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 16));
            args[17] = dsg_arg_view(eng->picks_buf, 0, (int64_t)n_sub * cfg->topk);
            args[18] = dsg_arg_view(eng->counts_buf, 0, n_sub);
            args[19] = dsg_arg_view(gl->attn_sink, 0, cfg->q_heads);
            args[20] = dsg_arg_view(eng->attn_scores_work_buf, 0, items * max_attend);
            args[21] = dsg_arg_view(eng->attn_out_buf, 0, items * cfg->head_dim);
            st = dsg_launch(eng->stream, eng->kernels[DSK_MLA_SPARSE_ATTEND_UNROT], items,
                            G_DSK_THREADS[DSK_MLA_SPARSE_ATTEND_UNROT], args, 22);
            if (st != DS_OK) return st;
        }
        {
            int n_commit = n_sub < cfg->win_cap ? n_sub : cfg->win_cap;
            int commit_start = n_sub - n_commit;
            DsGpuArg args[9];
            args[0] = dsg_arg_int(n_commit);
            args[1] = dsg_arg_int(commit_start);
            args[2] = dsg_arg_int(pos_base);
            args[3] = dsg_arg_int(cfg->head_dim);
            args[4] = dsg_arg_int(cfg->win_cap);
            args[5] = dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim);
            args[6] = dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32));
            args[7] = dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim);
            args[8] = dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32));
            st = dsg_launch(eng->stream, eng->kernels[DSK_KV_COMMIT_RING], n_commit,
                            G_DSK_THREADS[DSK_KV_COMMIT_RING], args, 9);
            if (st != DS_OK) return st;
        }
    }

    /* 7. Output Projection `wo` + Attention `hc_finish` (`x_cur -> x_tmp`). */
    st = ds_launch_matvec(eng, &gl->wo, dim, cfg->q_heads * cfg->head_dim, n_sub, eng->attn_out_buf, 0, eng->branch_buf, 0);
    if (st != DS_OK) return st;
    {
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

    /* 8. FFN Sinkhorn-20 `hc_prepare` + BF16 RMSNorm. */
    {
        DsGpuArg args[8];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_tmp, x_off, x_cnt);
        args[2] = dsg_arg_view(c_tmp, c_off, c_cnt);
        args[3] = dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim);
        args[4] = dsg_arg_view(gl->hc_ffn_scale, 0, 3);
        args[5] = dsg_arg_view(gl->hc_ffn_base, 0, 24);
        args[6] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[7] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_PREPARE], n_sub,
                        G_DSK_THREADS[DSK_HC_PREPARE], args, 8);
        if (st != DS_OK) return st;
    }
    {
        DsGpuArg args[4];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(eng->sub_buf, 0, (int64_t)n_sub * dim);
        args[2] = dsg_arg_view(gl->ffn_norm, 0, dim);
        args[3] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
        st = dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], n_sub,
                        G_DSK_THREADS[DSK_RMSNORM_BF16], args, 4);
        if (st != DS_OK) return st;
    }

    /* 9. Shared/Dense Clamped SwiGLU Expert (`[-10,+10]` / `+10`, 100% on GPU). */
    st = ds_launch_matvec(eng, &gl->shared_w1, cfg->shared_inter, dim, n_sub, eng->norm_buf, 0, eng->shared_g_buf, 0);
    if (st != DS_OK) return st;
    st = ds_launch_matvec(eng, &gl->shared_w3, cfg->shared_inter, dim, n_sub, eng->norm_buf, 0, eng->shared_u_buf, 0);
    if (st != DS_OK) return st;
    {
        int64_t total_elems = (int64_t)n_sub * cfg->shared_inter;
        int64_t items = (total_elems + 255) / 256;
        DsGpuArg args[5];
        args[0] = dsg_arg_int(total_elems);
        args[1] = dsg_arg_f32(cfg->swiglu_clamp);
        args[2] = dsg_arg_view(eng->shared_g_buf, 0, total_elems);
        args[3] = dsg_arg_view(eng->shared_u_buf, 0, total_elems);
        args[4] = dsg_arg_view(eng->shared_act_buf, 0, total_elems);
        st = dsg_launch(eng->stream, eng->kernels[DSK_CLAMPED_SWIGLU], items,
                        G_DSK_THREADS[DSK_CLAMPED_SWIGLU], args, 5);
        if (st != DS_OK) return st;
    }
    st = ds_launch_matvec(eng, &gl->shared_w2, dim, cfg->shared_inter, n_sub,
                          eng->shared_act_buf, 0, gl->has_moe ? eng->shared_out_buf : eng->branch_buf, 0);
    if (st != DS_OK) return st;

    /* 10. 384-Expert V4.1 sqrt-softplus Router + Ch 96 Hot-Expert Cache Swap + Grouped SwiGLU MoE! */
    if (gl->has_moe) {
        int n_disp = n_sub * cfg->top_k;
        int n_miss = 0;
        int miss_of_eid[384];
        int d, s;

        st = ds_launch_matvec(eng, &gl->router_gate, cfg->n_experts, dim, n_sub, eng->norm_buf, 0, eng->rlogits_buf, 0);
        if (st != DS_OK) return st;
        {
            DsGpuArg args[9];
            args[0] = dsg_arg_int(n_sub);
            args[1] = dsg_arg_int(cfg->n_experts);
            args[2] = dsg_arg_int(cfg->top_k);
            args[3] = dsg_arg_f32(cfg->route_scale);
            args[4] = dsg_arg_view(eng->rlogits_buf, 0, (int64_t)n_sub * cfg->n_experts);
            args[5] = dsg_arg_view(gl->router_bias, 0, cfg->n_experts);
            args[6] = dsg_arg_view(eng->rused_buf, 0, (int64_t)n_sub * cfg->n_experts);
            args[7] = dsg_arg_view(eng->rids_buf, 0, n_disp);
            args[8] = dsg_arg_view(eng->rwts_buf, 0, n_disp);
            st = dsg_launch(eng->stream, eng->kernels[DSK_ROUTER_V41], n_sub,
                            G_DSK_THREADS[DSK_ROUTER_V41], args, 9);
            if (st != DS_OK) return st;
        }
        st = dsg_download(eng->h_rids, eng->rids_buf, 0, (size_t)n_disp * sizeof(int32_t), eng->stream);
        if (st != DS_OK) return st;
        st = dsg_download(eng->h_rwts, eng->rwts_buf, 0, (size_t)n_disp * sizeof(float), eng->stream);
        if (st != DS_OK) return st;
        st = dsg_sync(eng->stream);
        if (st != DS_OK) return st;

        for (d = 0; d < 384; d++) miss_of_eid[d] = -1;

        /* Map each (tok, k_slot) against Ch 96 VRAM hot-expert residency (`dc_dispatch` semantics). */
        if (n_sub == 1 && used_decode_ids && n_used_decode) {
            int64_t ids64[8];
            coax_t_DcLane lanes[8], stage_lanes[8];
            coax_t_DcState st_coax;
            coax_v_s64 v_ids = { ids64, cfg->top_k };
            coax_v_t_DcLane v_out = { lanes, cfg->top_k };
            coax_v_t_DcLane v_stg = { stage_lanes, cfg->top_k };
            coax_t_DcResult dr;
            for (d = 0; d < cfg->top_k; d++) {
                ids64[d] = (int64_t)eng->h_rids[d];
                used_decode_ids[(*n_used_decode)++] = l * cfg->n_experts + (int)eng->h_rids[d];
            }
            st_coax.head = eng->hot_head;
            st_coax.heat.data = eng->hot_heat;
            st_coax.heat.count = (int64_t)cfg->layers * cfg->n_experts;
            st_coax.slots.data = eng->hot_slots;
            st_coax.slots.count = (int64_t)cfg->layers * cfg->vram_slots_per_layer;
            dr = dc_dispatch(eng->hot_cfg, st_coax, l, v_ids, v_out, v_stg, 0);
            if (dr.status != COAX_DsStatus_ok) {
                ds_set_err("dc_dispatch failed on layer %d status %u", l, (unsigned)dr.status);
                return DS_ERR_ADMIT;
            }
            for (d = 0; d < cfg->top_k; d++) {
                int eid = (int)eng->h_rids[d];
                eng->h_disp_tok[d] = 0;
                eng->h_disp_wt[d] = eng->h_rwts[d];
                eng->h_tok_map[d] = d;
                if (lanes[d].slot >= 0) {
                    int local_slot = (int)(lanes[d].slot - (int64_t)l * cfg->vram_slots_per_layer);
                    eng->h_disp_slot[d] = local_slot;
                    eng->stats.hot_cache_hits++;
                } else {
                    int mi = miss_of_eid[eid];
                    if (mi < 0) {
                        mi = n_miss++;
                        miss_of_eid[eid] = mi;
                        memcpy(eng->h_miss_w + (size_t)mi * gl->expert_stride_bytes,
                               gl->host_experts_w + (size_t)eid * gl->expert_stride_bytes,
                               gl->expert_stride_bytes);
                        if (gl->expert_scale_stride > 0) {
                            memcpy(eng->h_miss_sc + (size_t)mi * gl->expert_scale_stride,
                                   gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                   gl->expert_scale_stride);
                        }
                    }
                    eng->h_disp_slot[d] = -1 - mi;
                    eng->stats.hot_cache_misses++;
                }
            }
        } else {
            for (d = 0; d < n_disp; d++) {
                int tok = d / cfg->top_k;
                int eid = (int)eng->h_rids[d];
                int hit_slot = -1;
                for (s = 0; s < cfg->vram_slots_per_layer; s++) {
                    if (eng->hot_slots[l * cfg->vram_slots_per_layer + s] == (int64_t)eid) {
                        hit_slot = s;
                        break;
                    }
                }
                eng->h_disp_tok[d] = tok;
                eng->h_disp_wt[d] = eng->h_rwts[d];
                eng->h_tok_map[d] = d;
                if (hit_slot >= 0) {
                    eng->h_disp_slot[d] = hit_slot;
                    eng->stats.hot_cache_hits++;
                } else {
                    int mi = miss_of_eid[eid];
                    if (mi < 0) {
                        mi = n_miss++;
                        miss_of_eid[eid] = mi;
                        memcpy(eng->h_miss_w + (size_t)mi * gl->expert_stride_bytes,
                               gl->host_experts_w + (size_t)eid * gl->expert_stride_bytes,
                               gl->expert_stride_bytes);
                        if (gl->expert_scale_stride > 0) {
                            memcpy(eng->h_miss_sc + (size_t)mi * gl->expert_scale_stride,
                                   gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                   gl->expert_scale_stride);
                        }
                    }
                    eng->h_disp_slot[d] = -1 - mi;
                    eng->stats.hot_cache_misses++;
                }
            }
        }

        if (dsg_upload(eng->disp_tok_buf, 0, eng->h_disp_tok, (size_t)n_disp * sizeof(int32_t), eng->stream) != DS_OK ||
            dsg_upload(eng->disp_wt_buf, 0, eng->h_disp_wt, (size_t)n_disp * sizeof(float), eng->stream) != DS_OK ||
            dsg_upload(eng->disp_slot_buf, 0, eng->h_disp_slot, (size_t)n_disp * sizeof(int32_t), eng->stream) != DS_OK ||
            dsg_upload(eng->tok_map_buf, 0, eng->h_tok_map, (size_t)n_disp * sizeof(int32_t), eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
        if (n_miss > 0) {
            st = dsg_upload(eng->miss_w_buf, 0, eng->h_miss_w, (size_t)n_miss * gl->expert_stride_bytes, eng->stream);
            if (st != DS_OK) return st;
            if (gl->expert_scale_stride > 0) {
                st = dsg_upload(eng->miss_sc_buf, 0, eng->h_miss_sc, (size_t)n_miss * gl->expert_scale_stride, eng->stream);
                if (st != DS_OK) return st;
            }
        }

        {
            int64_t inter_groups = (cfg->inter + 3) / 4;
            int64_t items_gu = (int64_t)n_disp * inter_groups;
            int64_t vram_w_u16 = gl->has_vram_w ? (int64_t)((size_t)cfg->vram_slots_per_layer * gl->expert_stride_bytes / 2u) : 1;
            int64_t vram_sc_u8 = gl->has_vram_sc ? (int64_t)((size_t)cfg->vram_slots_per_layer * gl->expert_scale_stride) : 1;
            int64_t miss_w_u16 = n_miss > 0 ? (int64_t)((size_t)n_miss * gl->expert_stride_bytes / 2u) : 1;
            int64_t miss_sc_u8 = (n_miss > 0 && gl->expert_scale_stride > 0) ? (int64_t)((size_t)n_miss * gl->expert_scale_stride) : 1;
            DsGpuBuf gu_xin = eng->norm_buf;
            if (ds_matrix_needs_act_fp8(gl->qtype_routed_gu)) {
                int64_t qblks = (int64_t)n_sub * (int64_t)(dim / 32);
                DsGpuArg qargs[3];
                qargs[0] = dsg_arg_int(qblks);
                qargs[1] = dsg_arg_view(eng->norm_buf, 0, (int64_t)n_sub * dim);
                qargs[2] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_sub * dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_QUANTIZE_ACT_FP8], qblks,
                                G_DSK_THREADS[DSK_QUANTIZE_ACT_FP8], qargs, 3);
                if (st != DS_OK) return st;
                gu_xin = eng->act_q_buf;
            }
            DsGpuArg args[19];
            args[0]  = dsg_arg_int(n_disp);
            args[1]  = dsg_arg_int(dim);
            args[2]  = dsg_arg_int(cfg->inter);
            args[3]  = dsg_arg_int(gl->qtype_routed_gu);
            args[4]  = dsg_arg_f32(cfg->swiglu_clamp);
            args[5]  = dsg_arg_view(eng->disp_tok_buf, 0, n_disp);
            args[6]  = dsg_arg_view(eng->disp_wt_buf, 0, n_disp);
            args[7]  = dsg_arg_view(eng->disp_slot_buf, 0, n_disp);
            args[8]  = dsg_arg_view(gl->vram_experts_w, 0, vram_w_u16);
            args[9]  = dsg_arg_view(gl->vram_experts_sc, 0, vram_sc_u8);
            args[10] = dsg_arg_view(eng->miss_w_buf, 0, miss_w_u16);
            args[11] = dsg_arg_view(eng->miss_sc_buf, 0, miss_sc_u8);
            args[12] = dsg_arg_view(eng->grids_buf, 0, 4384);
            args[13] = dsg_arg_int((int64_t)gl->expert_stride_bytes);
            args[14] = dsg_arg_int((int64_t)gl->expert_scale_stride);
            args[15] = dsg_arg_int((int64_t)gl->w3_byte_off);
            args[16] = dsg_arg_int((int64_t)gl->w3_scale_off);
            args[17] = dsg_arg_view(gu_xin, 0, (int64_t)n_sub * dim);
            args[18] = dsg_arg_view(eng->moe_act_buf, 0, (int64_t)n_disp * cfg->inter);
            st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_GU_SWIGLU], items_gu,
                            G_DSK_THREADS[DSK_MOE_GU_SWIGLU], args, 19);
            if (st != DS_OK) return st;

            {
                DsGpuBuf dn_xin = eng->moe_act_buf;
                int64_t dim_groups = (dim + 3) / 4;
                int64_t items_dn = (int64_t)n_disp * dim_groups;
                DsGpuArg dargs[16];
                if (ds_matrix_needs_act_fp8(gl->qtype_routed_dn)) {
                    int64_t qblks = (int64_t)n_disp * (int64_t)(cfg->inter / 32);
                    DsGpuArg qargs[3];
                    qargs[0] = dsg_arg_int(qblks);
                    qargs[1] = dsg_arg_view(eng->moe_act_buf, 0, (int64_t)n_disp * cfg->inter);
                    qargs[2] = dsg_arg_view(eng->act_q_buf, 0, (int64_t)n_disp * cfg->inter);
                    st = dsg_launch(eng->stream, eng->kernels[DSK_QUANTIZE_ACT_FP8], qblks,
                                    G_DSK_THREADS[DSK_QUANTIZE_ACT_FP8], qargs, 3);
                    if (st != DS_OK) return st;
                    dn_xin = eng->act_q_buf;
                }
                dargs[0]  = dsg_arg_int(n_disp);
                dargs[1]  = dsg_arg_int(dim);
                dargs[2]  = dsg_arg_int(cfg->inter);
                dargs[3]  = dsg_arg_int(gl->qtype_routed_dn);
                dargs[4]  = dsg_arg_view(eng->disp_slot_buf, 0, n_disp);
                dargs[5]  = dsg_arg_view(gl->vram_experts_w, 0, vram_w_u16);
                dargs[6]  = dsg_arg_view(gl->vram_experts_sc, 0, vram_sc_u8);
                dargs[7]  = dsg_arg_view(eng->miss_w_buf, 0, miss_w_u16);
                dargs[8]  = dsg_arg_view(eng->miss_sc_buf, 0, miss_sc_u8);
                dargs[9]  = dsg_arg_view(eng->grids_buf, 0, 4384);
                dargs[10] = dsg_arg_int((int64_t)gl->expert_stride_bytes);
                dargs[11] = dsg_arg_int((int64_t)gl->expert_scale_stride);
                dargs[12] = dsg_arg_int((int64_t)gl->w2_byte_off);
                dargs[13] = dsg_arg_int((int64_t)gl->w2_scale_off);
                dargs[14] = dsg_arg_view(dn_xin, 0, (int64_t)n_disp * cfg->inter);
                dargs[15] = dsg_arg_view(eng->moe_part_buf, 0, (int64_t)n_disp * dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_DOWN_PROJ], items_dn,
                                G_DSK_THREADS[DSK_MOE_DOWN_PROJ], dargs, 16);
                if (st != DS_OK) return st;
            }
            {
                DsGpuArg cargs[7];
                cargs[0] = dsg_arg_int(n_sub);
                cargs[1] = dsg_arg_int(dim);
                cargs[2] = dsg_arg_int(cfg->top_k);
                cargs[3] = dsg_arg_view(eng->tok_map_buf, 0, n_disp);
                cargs[4] = dsg_arg_view(eng->moe_part_buf, 0, (int64_t)n_disp * dim);
                cargs[5] = dsg_arg_view(eng->shared_out_buf, 0, (int64_t)n_sub * dim);
                cargs[6] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
                st = dsg_launch(eng->stream, eng->kernels[DSK_MOE_COMBINE], n_sub,
                                G_DSK_THREADS[DSK_MOE_COMBINE], cargs, 7);
                if (st != DS_OK) return st;
            }
        }
    }

    /* 11. FFN `hc_finish` (`x_tmp -> x_cur`). */
    {
        DsGpuArg args[6];
        args[0] = dsg_arg_int(dim);
        args[1] = dsg_arg_view(x_tmp, x_off, x_cnt);
        args[2] = dsg_arg_view(eng->branch_buf, 0, (int64_t)n_sub * dim);
        args[3] = dsg_arg_view(eng->mix_buf, 0, (int64_t)n_sub * 24);
        args[4] = dsg_arg_view(c_cur, c_off, c_cnt);
        args[5] = dsg_arg_view(x_cur, x_off, x_cnt);
        st = dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], n_sub,
                        G_DSK_THREADS[DSK_HC_FINISH], args, 6);
        if (st != DS_OK) return st;
    }

    eng->stats.executed_layer_tokens += (uint64_t)n_sub;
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


static void ds_advance_engram_history(DsEngine *eng, const int32_t *token_ids, int n_tokens) {
    int i;
    for (i = 0; i < n_tokens; i++) {
        eng->last_tok[2] = eng->last_tok[1];
        eng->last_tok[1] = eng->last_tok[0];
        eng->last_tok[0] = (int)token_ids[i];
    }
    eng->seq_len += n_tokens;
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
    if (eng->cfg.role == DS_ROLE_PREFILL_L20) {
        ds_set_err("DS_ROLE_PREFILL_L20 holds L0..%d only; call ds_engine_prefill_pack_v2", eng->active_layers - 1);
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
        int l;
        if (c_len > cfg->max_chunk) c_len = cfg->max_chunk;
        last_chunk_len = c_len;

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

        ds_advance_engram_history(eng, token_ids + c_off_tok, c_len);
        c_off_tok += c_len;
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
    int l;
    DsStatus st;

    if (!eng || !out_logits) return DS_ERR_ARG;
    if (eng->cfg.role == DS_ROLE_PREFILL_L20) {
        ds_set_err("DS_ROLE_PREFILL_L20 cannot execute full-layer decode_step");
        return DS_ERR_ADMIT;
    }
    cfg = &eng->cfg;
    if (eng->seq_len + 1 > cfg->max_seq || token_id < 0 || token_id >= cfg->vocab) {
        ds_set_err("decode step invalid seq_len=%d or token_id=%d", eng->seq_len, (int)token_id);
        return DS_ERR_ARG;
    }

    /* Begin Ch 96 hot-cache decode epoch (`dc_begin`). */
    {
        coax_t_DcState st_coax;
        coax_t_DcResult br;
        st_coax.head = eng->hot_head;
        st_coax.heat.data = eng->hot_heat;
        st_coax.heat.count = (int64_t)cfg->layers * cfg->n_experts;
        st_coax.slots.data = eng->hot_slots;
        st_coax.slots.count = (int64_t)cfg->layers * cfg->vram_slots_per_layer;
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

    for (l = 0; l < cfg->layers; l++) {
        st = ds_run_layer_span(
            eng, l,
            &token_id, eng->seq_len, NULL,
            0, 1,
            eng->x_hc_a, eng->carry_a,
            eng->x_hc_b, eng->carry_b,
            eng->hot_head.busy ? used_ids : NULL,
            eng->hot_head.busy ? &n_used : NULL
        );
        if (st != DS_OK) return st;
    }

    /* Commit Ch 96 heat update (`dc_finish`) + background hot-slot promotion (`dc_plan`). */
    if (eng->hot_head.busy) {
        int64_t used64[DS_MAX_LAYERS * 8];
        int64_t total_exp = (int64_t)cfg->layers * cfg->n_experts;
        int64_t total_slots = (int64_t)cfg->layers * cfg->vram_slots_per_layer;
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
            if (cfg->vram_slots_per_layer > 0) {
                coax_v_s64 v_prop = { eng->hot_work_s, total_slots };
                coax_v_t_DcMove v_mv = { eng->hot_moves, total_slots };
                coax_v_s64 v_sw = { eng->hot_work_h, total_slots };
                coax_v_t_DcMove v_mw = { eng->hot_moves_w, total_slots };
                coax_t_DcPlan pl;
                st_coax.head = eng->hot_head;
                pl = dc_plan(eng->hot_cfg, st_coax, v_prop, v_mv, v_sw, v_mw, 0);
                if (pl.status == COAX_DsStatus_ok && pl.ticket.count > 0) {
                    int64_t m;
                    for (m = 0; m < pl.ticket.count; m++) {
                        int64_t slot_g = eng->hot_moves[m].slot;
                        int64_t key = eng->hot_moves[m].key;
                        int ml = (int)(slot_g / cfg->vram_slots_per_layer);
                        int ms = (int)(slot_g % cfg->vram_slots_per_layer);
                        int eid = (int)(key % cfg->n_experts);
                        DsGpuLayer *gl = &eng->layers[ml];
                        if (gl->has_moe && gl->has_vram_w) {
                            (void)dsg_upload(gl->vram_experts_w, (size_t)ms * gl->expert_stride_bytes,
                                             gl->host_experts_w + (size_t)eid * gl->expert_stride_bytes,
                                             gl->expert_stride_bytes, eng->stream);
                            if (gl->has_vram_sc && gl->expert_scale_stride > 0) {
                                (void)dsg_upload(gl->vram_experts_sc, (size_t)ms * gl->expert_scale_stride,
                                                 gl->host_experts_sc + (size_t)eid * gl->expert_scale_stride,
                                                 gl->expert_scale_stride, eng->stream);
                            }
                        }
                    }
                    memcpy(eng->hot_slots, eng->hot_work_s, (size_t)total_slots * sizeof(int64_t));
                    eng->hot_head.revision += 1;
                }
            }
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
    for (l = 0; l < eng->active_layers; l++) {
        if (dsg_download(snap->win_data_all + (size_t)l * wd_one, eng->layers[l].win_data, 0, wd_one, eng->stream) != DS_OK ||
            dsg_download(snap->win_scales_all + (size_t)l * ws_one, eng->layers[l].win_scales, 0, ws_one, eng->stream) != DS_OK)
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
    eng->last_tok[0] = snap->last_tok[0];
    eng->last_tok[1] = snap->last_tok[1];
    eng->last_tok[2] = snap->last_tok[2];
    wd_one = (size_t)c->win_cap * (size_t)c->head_dim;
    ws_one = (size_t)c->win_cap * (size_t)(c->head_dim / 32);
    for (l = 0; l < eng->active_layers; l++) {
        if (dsg_upload(eng->layers[l].win_data, 0, snap->win_data_all + (size_t)l * wd_one, wd_one, eng->stream) != DS_OK ||
            dsg_upload(eng->layers[l].win_scales, 0, snap->win_scales_all + (size_t)l * ws_one, ws_one, eng->stream) != DS_OK)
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

#endif /* PSIONIC_DEEPSEEK_GPU_CORE_H */
