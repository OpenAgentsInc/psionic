/* Firm reason: 5 (pure C11 CUDA Driver API host glue over Coax-lowered CUDA kernels via cuda-host.h for Perplexity Decider v1.3 PD-02 & PD-03; 0 .cu files). */
#define _POSIX_C_SOURCE 200809L

#include "pplx-decider-cuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PD_CU_TRY(call) do { \
    PcStatus st_ = (call); \
    if (st_ != PC_OK) { \
        fprintf(stderr, "pplx-decider-cuda: %s failed (status=%d): %s\n", #call, (int)st_, pc_log()); \
        return -1; \
    } \
} while (0)

static inline PcArg arg_int(int64_t v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_INT; a.i = v; return a;
}

static inline PcArg arg_f32(float v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_F32; a.f = (double)v; return a;
}

static inline PcArg arg_view(PcBuffer buf, size_t byte_off, int64_t elem_count) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_VIEW; a.data = buf + (PcBuffer)byte_off; a.count = elem_count; return a;
}

static inline float pd_bf16_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int pd_bit_reverse(int layers, int i) {
    int r = 0, x = i, n = 1;
    while (n < layers) {
        r = (r << 1) | (x & 1);
        x >>= 1;
        n *= 2;
    }
    return r;
}

static int pd_mma_slices(int rows, int cols, int partial_rows_cap) {
    int s = 1;
    int steps = cols / 16;
    while (s < 32 && (rows / 16) * s < 4096 && steps % (2 * s) == 0 && steps / (2 * s) >= 8 && 2 * s * rows <= partial_rows_cap) {
        s *= 2;
    }
    return s;
}

static int pd_alloc_upload(PcBuffer *dst, const void *src, size_t bytes, PcStream s, size_t *acc_bytes) {
    if (bytes == 0) { *dst = 0; return 0; }
    PD_CU_TRY(pc_alloc(bytes, dst));
    if (src) PD_CU_TRY(pc_upload(*dst, src, bytes, s));
    if (acc_bytes) *acc_bytes += bytes;
    return 0;
}

static int pd_setup_matrix(
    PdCudaMatrix *m,
    const uint16_t *host_bf16,
    int rows,
    int cols,
    int stream_it,
    PcStream s,
    size_t *res_bytes,
    size_t *str_bytes
) {
    memset(m, 0, sizeof(*m));
    if (!host_bf16 || rows <= 0 || cols <= 0) return 0;
    m->rows = rows;
    m->cols = cols;
    m->bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
    m->streamed = stream_it ? 1 : 0;
    if (stream_it) {
        PD_CU_TRY(pc_host_alloc(m->bytes, &m->pinned_host));
        memcpy(m->pinned_host, host_bf16, m->bytes);
        if (str_bytes) *str_bytes += m->bytes;
    } else {
        PD_CU_TRY(pd_alloc_upload(&m->dev_buf, host_bf16, m->bytes, s, res_bytes));
    }
    return 0;
}

int pd_cuda_open(
    PdCudaEngine *g,
    const PdGpuShape *sh,
    const uint16_t *embed_bf16,
    const float *final_norm_f32,
    const uint16_t *readout_bf16,
    const PdGpuLayerHost *host_layers,
    const char *cuda_src,
    size_t cuda_src_len,
    size_t vram_budget_override
) {
    memset(g, 0, sizeof(*g));
    if (!sh || sh->layers <= 0 || sh->layers > PD_CUDA_MAX_LAYERS) return -1;
    g->sh = *sh;
    g->embed_host_fallback = embed_bf16;

    PcStatus st = pc_open(&g->dev);
    if (st != PC_OK) {
        fprintf(stderr, "pplx-decider-cuda: pc_open failed (%d): %s\n", (int)st, pc_log());
        return -1;
    }
    st = pc_compile(cuda_src, cuda_src_len, "pplx-decider-cuda", &g->mod, &g->compile_sec);
    if (st != PC_OK) {
        fprintf(stderr, "pplx-decider-cuda: pc_compile failed (%d): %s\n", (int)st, pc_log());
        return -1;
    }
    pc_get_spill_summary(&g->spills);
    if (g->spills.unwaived_spilling_kernels > 0) {
        fprintf(stderr, "pplx-decider-cuda: spill gate tripped on %s (%d stores, %d loads)\n",
                g->spills.first_bad_kernel, g->spills.first_bad_spill_stores, g->spills.first_bad_spill_loads);
        return -1;
    }

    PD_CU_TRY(pc_kernel(g->mod, "dw_split", &g->k_dw_split));
    PD_CU_TRY(pc_kernel(g->mod, "dw_project", &g->k_dw_project));
    PD_CU_TRY(pc_kernel(g->mod, "dv_reduce", &g->k_dv_reduce));
    PD_CU_TRY(pc_kernel(g->mod, "dl_squares", &g->k_squares));
    PD_CU_TRY(pc_kernel(g->mod, "dl_add_squares", &g->k_add_squares));
    PD_CU_TRY(pc_kernel(g->mod, "dl_scale", &g->k_scale));
    PD_CU_TRY(pc_kernel(g->mod, "dl_add", &g->k_add));
    PD_CU_TRY(pc_kernel(g->mod, "dl_swiglu", &g->k_swiglu));
    PD_CU_TRY(pc_kernel(g->mod, "dl_conv", &g->k_conv));
    PD_CU_TRY(pc_kernel(g->mod, "dl_gates", &g->k_gates));
    PD_CU_TRY(pc_kernel(g->mod, "dl_qk", &g->k_qk));
    PD_CU_TRY(pc_kernel(g->mod, "dl_scan", &g->k_scan));
    PD_CU_TRY(pc_kernel(g->mod, "dl_gate_norm", &g->k_gate_norm));
    PD_CU_TRY(pc_kernel(g->mod, "dl_embed_pplx", &g->k_embed_pplx));
    PD_CU_TRY(pc_kernel(g->mod, "dl_gather_rows", &g->k_gather_rows));
    PD_CU_TRY(pc_kernel(g->mod, "dl_splice_rows", &g->k_splice_rows));
    PD_CU_TRY(pc_kernel(g->mod, "dl_f32_proj", &g->k_f32_proj));
    PD_CU_TRY(pc_kernel(g->mod, "dl_lora_up_add", &g->k_lora_up_add));
    PD_CU_TRY(pc_kernel(g->mod, "dl_bf16_rows", &g->k_bf16_rows));
    PD_CU_TRY(pc_kernel(g->mod, "dl_conv_isolated", &g->k_conv_isolated));
    PD_CU_TRY(pc_kernel(g->mod, "dl_scan_isolated", &g->k_scan_isolated));
    PD_CU_TRY(pc_kernel(g->mod, "dl_prepare_q_pplx", &g->k_prepare_q));
    PD_CU_TRY(pc_kernel(g->mod, "dl_prepare_k_pplx", &g->k_prepare_k));
    PD_CU_TRY(pc_kernel(g->mod, "dl_scores_noncausal", &g->k_scores_nc));
    PD_CU_TRY(pc_kernel(g->mod, "dl_scores_isolated", &g->k_scores_iso));
    PD_CU_TRY(pc_kernel(g->mod, "dl_flash_pplx", &g->k_flash_pplx));
    PD_CU_TRY(pc_kernel(g->mod, "dl_span_unary", &g->k_span_unary));
    PD_CU_TRY(pc_kernel(g->mod, "dl_span_pairs", &g->k_span_pairs));

    PD_CU_TRY(pc_stream(&g->compute_stream));
    PD_CU_TRY(pc_stream(&g->copy_stream));
    for (int i = 0; i < 2; i++) {
        PD_CU_TRY(pc_event(&g->slot_ready[i]));
        PD_CU_TRY(pc_event(&g->slot_free[i]));
    }

    int T = sh->max_tokens;
    int M = sh->max_markers > 0 ? sh->max_markers : 256;
    int D = sh->width, FF = sh->hidden;
    int KH = sh->linear_k_heads, VH = sh->linear_v_heads;
    int KD = sh->linear_k_dim, VD = sh->linear_v_dim;
    int C = 2 * KH * KD + VH * VD;
    int V_dim = VH * VD;
    int NH = sh->heads, KVH = sh->kv_heads, HD = sh->head_dim;
    int Q_out = NH * 2 * HD;
    int KV_out = KVH * HD;
    int Att_out = NH * HD;

    int rows_a = C > Q_out ? C : Q_out;
    if (FF > rows_a) rows_a = FF;
    int rows_b = C > (Att_out + KV_out) ? C : (Att_out + KV_out);
    if (FF > rows_b) rows_b = FF;
    int rows_c = 2 * V_dim + 2 * KH * KD;
    if (Att_out + KV_out > rows_c) rows_c = Att_out + KV_out;
    if (FF > rows_c) rows_c = FF;

    size_t ws = 0;
    PD_CU_TRY(pd_alloc_upload(&g->ws_x0, NULL, (size_t)T * D * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_x1, NULL, (size_t)T * D * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_norm, NULL, (size_t)T * D * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_res, NULL, (size_t)T * D * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_out, NULL, (size_t)T * D * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_stage_a, NULL, (size_t)T * rows_a * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_stage_b, NULL, (size_t)T * rows_b * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_stage_c, NULL, (size_t)T * rows_c * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_gates_ab, NULL, (size_t)T * 4 * VH * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_ctx_state, NULL, (size_t)VH * 128 * 128 * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_squares, NULL, (size_t)T * 16 * 8, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_rope, NULL, (size_t)T * sh->rotary_dim * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_ids, NULL, (size_t)T * 8, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_segs, NULL, (size_t)T * 8, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_sel, NULL, (size_t)M * 8, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_lora_mid, NULL, (size_t)T * 64 * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_logits, NULL, (size_t)M * sh->readout_rows * 4, g->compute_stream, &ws));

    int pad_t = ((T + 87) / 88) * 88;
    if (pad_t > 1056) pad_t = 1056;
    g->mma_chunk_tokens = pad_t;
    int max_mma_cols = D > FF ? D : FF;
    if (V_dim > max_mma_cols) max_mma_cols = V_dim;
    if (Att_out > max_mma_cols) max_mma_cols = Att_out;
    g->mma_partial_rows = 8 * rows_a;
    PD_CU_TRY(pd_alloc_upload(&g->ws_mma_hi, NULL, (size_t)pad_t * (max_mma_cols / 2) * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_mma_lo, NULL, (size_t)pad_t * (max_mma_cols / 2) * 4, g->compute_stream, &ws));
    PD_CU_TRY(pd_alloc_upload(&g->ws_mma_partial, NULL, (size_t)pad_t * g->mma_partial_rows * 4, g->compute_stream, &ws));
    g->workspace_bytes = ws;

    /* Upload small norms / readout first */
    PD_CU_TRY(pd_alloc_upload(&g->final_norm, final_norm_f32, (size_t)D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->readout_w, readout_bf16, (size_t)sh->readout_rows * D * 2, g->compute_stream, &g->resident_bytes));

    for (int l = 0; l < sh->layers; l++) {
        const PdGpuLayerHost *hl = &host_layers[l];
        PdCudaLayer *cl = &g->layers[l];
        cl->is_full = hl->is_full;
        PD_CU_TRY(pd_alloc_upload(&cl->input_norm, hl->input_norm, (size_t)D * 4, g->compute_stream, &g->resident_bytes));
        PD_CU_TRY(pd_alloc_upload(&cl->post_norm, hl->post_norm, (size_t)D * 4, g->compute_stream, &g->resident_bytes));
        if (hl->is_full) {
            PD_CU_TRY(pd_alloc_upload(&cl->q_norm, hl->q_norm, (size_t)HD * 4, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_alloc_upload(&cl->k_norm, hl->k_norm, (size_t)HD * 4, g->compute_stream, &g->resident_bytes));
        } else {
            PD_CU_TRY(pd_alloc_upload(&cl->conv1d, hl->conv1d, (size_t)C * 4 * 4, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_alloc_upload(&cl->a_log, hl->a_log, (size_t)VH * 4, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_alloc_upload(&cl->dt_bias, hl->dt_bias, (size_t)VH * 4, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_alloc_upload(&cl->gdn_norm, hl->gdn_norm, (size_t)VD * 4, g->compute_stream, &g->resident_bytes));
        }
    }

    /* Check remaining free VRAM to decide full residency vs double-buffered host streaming */
    size_t free_now = 0, total_now = 0;
    PD_CU_TRY(pc_memory(&free_now, &total_now));
    /* Reserve 3.75 GiB headroom for optional 993-tensor Locate LoRA/SpanHead + allocator alignment */
    size_t reserve = (size_t)3840 * 1024 * 1024;
    if (free_now <= reserve) reserve = free_now / 4;
    size_t avail = free_now - reserve;
    if (vram_budget_override > 0 && vram_budget_override < avail) avail = vram_budget_override;

    size_t embed_bytes = (size_t)sh->vocab * (size_t)D * sizeof(uint16_t);
    size_t max_mat_bytes = (size_t)FF * (size_t)D * sizeof(uint16_t);
    if ((size_t)Q_out * D * 2 > max_mat_bytes) max_mat_bytes = (size_t)Q_out * D * 2;
    if ((size_t)C * D * 2 > max_mat_bytes) max_mat_bytes = (size_t)C * D * 2;

    /* Compute total bytes of all layer 2D BF16 matrices */
    size_t mat_bytes_each[PD_MAX_MAT_SLOTS];
    memset(mat_bytes_each, 0, sizeof(mat_bytes_each));
    size_t total_mat_bytes = 0;
    for (int l = 0; l < sh->layers; l++) {
        const PdGpuLayerHost *hl = &host_layers[l];
        int base = l * PD_MAT_SLOTS_PER_LAYER;
        if (hl->is_full) {
            mat_bytes_each[base + 0] = (size_t)Q_out * D * 2;
            mat_bytes_each[base + 1] = (size_t)KV_out * D * 2;
            mat_bytes_each[base + 2] = (size_t)KV_out * D * 2;
            mat_bytes_each[base + 3] = (size_t)D * Att_out * 2;
        } else {
            mat_bytes_each[base + 0] = (size_t)C * D * 2;
            mat_bytes_each[base + 1] = (size_t)V_dim * D * 2;
            mat_bytes_each[base + 2] = (size_t)VH * D * 2;
            mat_bytes_each[base + 3] = (size_t)VH * D * 2;
            mat_bytes_each[base + 4] = (size_t)D * V_dim * 2;
        }
        mat_bytes_each[base + 5] = (size_t)FF * D * 2;
        mat_bytes_each[base + 6] = (size_t)FF * D * 2;
        mat_bytes_each[base + 7] = (size_t)D * FF * 2;
        for (int m = 0; m < PD_MAT_SLOTS_PER_LAYER; m++) total_mat_bytes += mat_bytes_each[base + m];
    }

    if (embed_bf16 && avail >= embed_bytes + 4 * max_mat_bytes) {
        PD_CU_TRY(pd_alloc_upload(&g->embed_dev, embed_bf16, embed_bytes, g->compute_stream, &g->resident_bytes));
        avail -= embed_bytes;
    }

    uint8_t do_stream[PD_MAX_MAT_SLOTS];
    memset(do_stream, 0, sizeof(do_stream));
    if (total_mat_bytes > avail) {
        g->slot_bytes = max_mat_bytes;
        PD_CU_TRY(pc_alloc(g->slot_bytes, &g->stream_slot[0]));
        PD_CU_TRY(pc_alloc(g->slot_bytes, &g->stream_slot[1]));
        if (avail > 2 * g->slot_bytes) avail -= 2 * g->slot_bytes;
        else avail = 0;
        size_t need_save = total_mat_bytes - avail;
        size_t saved = 0;
        int L = sh->layers;
        /* Spread FFN down, up, gate first (matching dp_residency_of in device/plan.coax), then mixers */
        static const int ffn_order[3] = { 7, 6, 5 };
        for (int k = 0; k < 3 && saved < need_save; k++) {
            for (int i = 0; i < L && saved < need_save; i++) {
                int l = (L & (L - 1)) == 0 ? pd_bit_reverse(L, i) : i;
                int id = l * PD_MAT_SLOTS_PER_LAYER + ffn_order[k];
                if (!do_stream[id] && mat_bytes_each[id] > 0) {
                    do_stream[id] = 1;
                    saved += mat_bytes_each[id];
                    g->streamed_count++;
                }
            }
        }
        for (int i = 0; i < L && saved < need_save; i++) {
            int l = (L & (L - 1)) == 0 ? pd_bit_reverse(L, i) : i;
            for (int m = 0; m < 5 && saved < need_save; m++) {
                int id = l * PD_MAT_SLOTS_PER_LAYER + m;
                if (!do_stream[id] && mat_bytes_each[id] > 0) {
                    do_stream[id] = 1;
                    saved += mat_bytes_each[id];
                    g->streamed_count++;
                }
            }
        }
    }

    g->stream_order_len = 0;
    for (int l = 0; l < sh->layers; l++) {
        const PdGpuLayerHost *hl = &host_layers[l];
        PdCudaLayer *cl = &g->layers[l];
        int base = l * PD_MAT_SLOTS_PER_LAYER;
        if (hl->is_full) {
            PD_CU_TRY(pd_setup_matrix(&cl->mat[0], hl->q_proj, Q_out, D, do_stream[base + 0], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[1], hl->k_proj, KV_out, D, do_stream[base + 1], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[2], hl->v_proj, KV_out, D, do_stream[base + 2], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[3], hl->o_proj, D, Att_out, do_stream[base + 3], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
        } else {
            PD_CU_TRY(pd_setup_matrix(&cl->mat[0], hl->in_proj_qkv, C, D, do_stream[base + 0], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[1], hl->in_proj_z, V_dim, D, do_stream[base + 1], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[2], hl->in_proj_a, VH, D, do_stream[base + 2], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[3], hl->in_proj_b, VH, D, do_stream[base + 3], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
            PD_CU_TRY(pd_setup_matrix(&cl->mat[4], hl->out_proj, D, V_dim, do_stream[base + 4], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
        }
        PD_CU_TRY(pd_setup_matrix(&cl->mat[5], hl->gate_proj, FF, D, do_stream[base + 5], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
        PD_CU_TRY(pd_setup_matrix(&cl->mat[6], hl->up_proj, FF, D, do_stream[base + 6], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
        PD_CU_TRY(pd_setup_matrix(&cl->mat[7], hl->down_proj, D, FF, do_stream[base + 7], g->compute_stream, &g->resident_bytes, &g->streamed_bytes));
        for (int m = 0; m < PD_MAT_SLOTS_PER_LAYER; m++) {
            if (cl->mat[m].streamed) g->stream_order[g->stream_order_len++] = base + m;
        }
    }

    PD_CU_TRY(pc_sync_stream(g->compute_stream));
    g->ready = 1;
    fprintf(stderr, "pplx-decider-cuda: ready on %s (sm_%d%d, compile=%.2fs, regs<=%d, spills=0, resident=%.2f GiB, streamed=%.2f GiB [%d mats], ws=%.2f GiB)\n",
            g->dev.name, g->dev.major, g->dev.minor, g->compile_sec, g->spills.max_regs,
            (double)g->resident_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)g->streamed_bytes / (1024.0 * 1024.0 * 1024.0),
            g->streamed_count,
            (double)g->workspace_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

static int pd_upload_lora_pair(PdCudaMatrix *m, const PdGpuLoraHost *lh, int rank, PcStream s, size_t *res) {
    if (!lh || !lh->a || !lh->b || m->rows <= 0 || m->cols <= 0) return 0;
    PD_CU_TRY(pd_alloc_upload(&m->lora_a, lh->a, (size_t)rank * m->cols * 4, s, res));
    PD_CU_TRY(pd_alloc_upload(&m->lora_b, lh->b, (size_t)m->rows * rank * 4, s, res));
    return 0;
}

int pd_cuda_load_locate(
    PdCudaEngine *g,
    int rank,
    float scale,
    int head_width,
    int max_span,
    int proposals,
    const PdGpuLayerHost *host_layers,
    const PdGpuLocateHost *loc
) {
    if (!g || !g->ready || !loc) return -1;
    if (g->locate_loaded) return 0;
    int D = g->sh.width;
    g->lora_rank = rank;
    g->lora_scale = scale;
    g->head_width = head_width;
    g->max_span = max_span;
    g->proposals = proposals;
    g->start_bias = loc->start_bias;
    g->end_bias = loc->end_bias;

    PD_CU_TRY(pd_alloc_upload(&g->embed_locate, loc->embed_locate, (size_t)D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_ts_w, loc->ts_w, (size_t)head_width * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_ts_b, loc->ts_b, (size_t)head_width * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_te_w, loc->te_w, (size_t)head_width * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_te_b, loc->te_b, (size_t)head_width * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qs_w, loc->qs_w, (size_t)head_width * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qs_b, loc->qs_b, (size_t)head_width * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qe_w, loc->qe_w, (size_t)head_width * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qe_b, loc->qe_b, (size_t)head_width * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qp_w, loc->qp_w, (size_t)head_width * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_qp_b, loc->qp_b, (size_t)head_width * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_th_w, loc->thresh_w, (size_t)3 * D * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_th_b, loc->thresh_b, (size_t)3 * 4, g->compute_stream, &g->resident_bytes));
    PD_CU_TRY(pd_alloc_upload(&g->sh_width_bias, loc->width_bias, (size_t)32 * 4, g->compute_stream, &g->resident_bytes));

    for (int l = 0; l < g->sh.layers; l++) {
        const PdGpuLayerHost *hl = &host_layers[l];
        PdCudaLayer *cl = &g->layers[l];
        if (hl->is_full) {
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[0], &hl->l_q, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[1], &hl->l_k, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[2], &hl->l_v, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[3], &hl->l_o, rank, g->compute_stream, &g->resident_bytes));
        } else {
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[0], &hl->l_in_qkv, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[1], &hl->l_in_z, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[2], &hl->l_in_a, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[3], &hl->l_in_b, rank, g->compute_stream, &g->resident_bytes));
            PD_CU_TRY(pd_upload_lora_pair(&cl->mat[4], &hl->l_out_proj, rank, g->compute_stream, &g->resident_bytes));
        }
        PD_CU_TRY(pd_upload_lora_pair(&cl->mat[5], &hl->l_gate, rank, g->compute_stream, &g->resident_bytes));
        PD_CU_TRY(pd_upload_lora_pair(&cl->mat[6], &hl->l_up, rank, g->compute_stream, &g->resident_bytes));
        PD_CU_TRY(pd_upload_lora_pair(&cl->mat[7], &hl->l_down, rank, g->compute_stream, &g->resident_bytes));
    }

    PD_CU_TRY(pc_sync_stream(g->compute_stream));
    g->locate_loaded = 1;
    return 0;
}

static int pd_cuda_rmsnorm(PdCudaEngine *g, PcBuffer x, size_t x_off, PcBuffer scale, PcBuffer out, size_t out_off, int rows, int D) {
    PcArg a1[3] = { arg_int(D), arg_view(x, x_off, (int64_t)rows * D), arg_view(g->ws_squares, 0, (int64_t)rows * 16) };
    PD_CU_TRY(pc_launch(g->k_squares, (int64_t)rows * 16, 128, a1, 3, g->compute_stream));
    PcArg a2[6] = {
        arg_int(D), arg_f32(1e-6f), arg_view(x, x_off, (int64_t)rows * D),
        arg_view(scale, 0, D), arg_view(g->ws_squares, 0, (int64_t)rows * 16),
        arg_view(out, out_off, (int64_t)rows * D)
    };
    PD_CU_TRY(pc_launch(g->k_scale, (int64_t)rows * D, 128, a2, 6, g->compute_stream));
    return 0;
}

static int pd_cuda_bf16_gemm(PdCudaEngine *g, PcBuffer w_buf, int rows, int cols, int T, PcBuffer x_buf, size_t x_off, PcBuffer out_buf, size_t out_off) {
    if (T >= 16 && (rows % 16) == 0 && cols >= 128 && (cols % 32) == 0) {
        int s = pd_mma_slices(rows, cols, g->mma_partial_rows);
        for (int t0 = 0; t0 < T; t0 += g->mma_chunk_tokens) {
            int ct = T - t0;
            if (ct > g->mma_chunk_tokens) ct = g->mma_chunk_tokens;
            int pad = ((ct + 87) / 88) * 88;
            int half = cols / 2;
            PcArg as[5] = {
                arg_int(cols), arg_int(ct),
                arg_view(x_buf, x_off + (size_t)t0 * cols * 4, (int64_t)ct * cols),
                arg_view(g->ws_mma_hi, 0, (int64_t)pad * half),
                arg_view(g->ws_mma_lo, 0, (int64_t)pad * half)
            };
            PD_CU_TRY(pc_launch(g->k_dw_split, (int64_t)pad * half, 128, as, 5, g->compute_stream));

            PcArg ap[8] = {
                arg_int(rows), arg_int(cols), arg_int(ct), arg_int(s),
                arg_view(w_buf, 0, (int64_t)rows * half),
                arg_view(g->ws_mma_hi, 0, (int64_t)pad * half),
                arg_view(g->ws_mma_lo, 0, (int64_t)pad * half),
                arg_view(g->ws_mma_partial, 0, (int64_t)s * ct * rows)
            };
            int64_t warps = (int64_t)(rows / 16) * (pad / 88) * s;
            PD_CU_TRY(pc_launch_warps(g->k_dw_project, warps, 128, ap, 8, g->compute_stream));

            PcArg ar[4] = {
                arg_int((int64_t)ct * rows), arg_int(s),
                arg_view(g->ws_mma_partial, 0, (int64_t)s * ct * rows),
                arg_view(out_buf, out_off + (size_t)t0 * rows * 4, (int64_t)ct * rows)
            };
            PD_CU_TRY(pc_launch(g->k_dv_reduce, (int64_t)ct * rows, 128, ar, 4, g->compute_stream));
        }
        return 0;
    }
    PcArg ab[5] = {
        arg_int(rows), arg_int(cols),
        arg_view(w_buf, 0, (int64_t)rows * (cols / 2)),
        arg_view(x_buf, x_off, (int64_t)T * cols),
        arg_view(out_buf, out_off, (int64_t)T * rows)
    };
    PD_CU_TRY(pc_launch_groups(g->k_bf16_rows, (int64_t)T * rows, 32, ab, 5, g->compute_stream));
    return 0;
}

static int pd_cuda_proj_matrix(
    PdCudaEngine *g,
    const PdCudaMatrix *m,
    int *stream_cur,
    int T,
    PcBuffer x_buf, size_t x_off,
    PcBuffer out_buf, size_t out_off,
    int lora_on
) {
    PcBuffer w_buf = m->dev_buf;
    int slot = -1;
    if (m->streamed) {
        slot = (*stream_cur) % 2;
        PD_CU_TRY(pc_wait(g->compute_stream, g->slot_ready[slot]));
        w_buf = g->stream_slot[slot];
    }
    PD_CU_TRY(pd_cuda_bf16_gemm(g, w_buf, m->rows, m->cols, T, x_buf, x_off, out_buf, out_off));
    if (m->streamed) {
        PD_CU_TRY(pc_record(g->slot_free[slot], g->compute_stream));
        int next_idx = (*stream_cur) + 2;
        if (next_idx < g->stream_order_len) {
            int next_id = g->stream_order[next_idx];
            const PdCudaMatrix *nm = &g->layers[next_id / PD_MAT_SLOTS_PER_LAYER].mat[next_id % PD_MAT_SLOTS_PER_LAYER];
            PD_CU_TRY(pc_wait(g->copy_stream, g->slot_free[slot]));
            PD_CU_TRY(pc_upload(g->stream_slot[slot], nm->pinned_host, nm->bytes, g->copy_stream));
            PD_CU_TRY(pc_record(g->slot_ready[slot], g->copy_stream));
        }
        (*stream_cur)++;
    }
    /* Toggleable rank-64 Locate LoRA: 0 launches when lora_on == 0! */
    if (lora_on && g->locate_loaded && m->lora_a && m->lora_b) {
        int R = g->lora_rank;
        PcArg ad[6] = {
            arg_int(R), arg_int(m->cols),
            arg_view(x_buf, x_off, (int64_t)T * m->cols),
            arg_view(m->lora_a, 0, (int64_t)R * m->cols),
            arg_view(g->ws_x0, 0, 0),
            arg_view(g->ws_lora_mid, 0, (int64_t)T * R)
        };
        PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)T * R, 32, ad, 6, g->compute_stream));
        PcArg au[6] = {
            arg_int(m->rows), arg_int(R), arg_f32(g->lora_scale),
            arg_view(g->ws_lora_mid, 0, (int64_t)T * R),
            arg_view(m->lora_b, 0, (int64_t)m->rows * R),
            arg_view(out_buf, out_off, (int64_t)T * m->rows)
        };
        PD_CU_TRY(pc_launch(g->k_lora_up_add, (int64_t)T * m->rows, 128, au, 6, g->compute_stream));
    }
    return 0;
}

int pd_cuda_forward(
    PdCudaEngine *g,
    const int *ids,
    int T,
    uint8_t mode,
    const int *segs,
    const float *rope_cos_sin,
    const int *vis_pos,
    const float *vis_emb,
    int n_vis,
    int lora_on,
    const int *sel_idx,
    int n_sel,
    float *out_hidden,
    float *out_logits
) {
    if (!g || !g->ready || T < 1 || T > g->sh.max_tokens) return -1;
    const PdGpuShape *sh = &g->sh;
    int D = sh->width, FF = sh->hidden, L = sh->layers;
    int KH = sh->linear_k_heads, VH = sh->linear_v_heads;
    int KD = sh->linear_k_dim, VD = sh->linear_v_dim;
    int C = 2 * KH * KD + VH * VD, V_dim = VH * VD;
    int NH = sh->heads, KVH = sh->kv_heads, HD = sh->head_dim, RD = sh->rotary_dim;
    int Q_out = NH * 2 * HD, KV_out = KVH * HD, Att_out = NH * HD;

    int64_t *ids64 = (int64_t *)malloc((size_t)T * sizeof(int64_t));
    int64_t *segs64 = (int64_t *)malloc((size_t)T * sizeof(int64_t));
    if (!ids64 || !segs64) { free(ids64); free(segs64); return -1; }
    for (int t = 0; t < T; t++) { ids64[t] = ids[t]; segs64[t] = segs[t]; }
    PD_CU_TRY(pc_upload(g->ws_ids, ids64, (size_t)T * 8, g->compute_stream));
    PD_CU_TRY(pc_upload(g->ws_segs, segs64, (size_t)T * 8, g->compute_stream));
    PD_CU_TRY(pc_upload(g->ws_rope, rope_cos_sin, (size_t)T * RD * 4, g->compute_stream));
    free(ids64);
    free(segs64);

    if (sel_idx && n_sel > 0) {
        int64_t *sel64 = (int64_t *)malloc((size_t)n_sel * sizeof(int64_t));
        if (!sel64) return -1;
        for (int i = 0; i < n_sel; i++) sel64[i] = sel_idx[i];
        PD_CU_TRY(pc_upload(g->ws_sel, sel64, (size_t)n_sel * 8, g->compute_stream));
        free(sel64);
    }

    /* Embedding lookup + optional <|locate|> (248077) override + optional vision row splice */
    if (g->embed_dev) {
        int use_loc = (lora_on && g->locate_loaded && g->embed_locate) ? 1 : 0;
        PcBuffer loc_b = use_loc ? g->embed_locate : g->final_norm;
        PcArg ae[7] = {
            arg_int(D), arg_int(use_loc), arg_int(248077),
            arg_view(g->ws_ids, 0, T),
            arg_view(g->embed_dev, 0, (int64_t)sh->vocab * (D / 2)),
            arg_view(loc_b, 0, D),
            arg_view(g->ws_x0, 0, (int64_t)T * D)
        };
        PD_CU_TRY(pc_launch(g->k_embed_pplx, (int64_t)T * D, 128, ae, 7, g->compute_stream));
    } else {
        float *h_host = (float *)malloc((size_t)T * D * sizeof(float));
        if (!h_host) return -1;
        for (int t = 0; t < T; t++) {
            const uint16_t *row = g->embed_host_fallback + (size_t)ids[t] * D;
            for (int d = 0; d < D; d++) h_host[(size_t)t * D + d] = pd_bf16_f32(row[d]);
        }
        PD_CU_TRY(pc_upload(g->ws_x0, h_host, (size_t)T * D * 4, g->compute_stream));
        free(h_host);
        if (lora_on && g->locate_loaded && g->embed_locate) {
            for (int t = 0; t < T; t++) {
                if (ids[t] == 248077) {
                    PD_CU_TRY(pc_copy_d2d(g->ws_x0 + (PcBuffer)((size_t)t * D * 4), g->embed_locate, (size_t)D * 4, g->compute_stream));
                }
            }
        }
    }

    if (vis_pos && vis_emb && n_vis > 0) {
        if (n_vis > g->vis_cap) {
            if (g->ws_vis_pos) pc_free(g->ws_vis_pos);
            if (g->ws_vis_emb) pc_free(g->ws_vis_emb);
            PD_CU_TRY(pc_alloc((size_t)n_vis * 8, &g->ws_vis_pos));
            PD_CU_TRY(pc_alloc((size_t)n_vis * D * 4, &g->ws_vis_emb));
            g->vis_cap = n_vis;
        }
        int64_t *vp64 = (int64_t *)malloc((size_t)n_vis * sizeof(int64_t));
        if (!vp64) return -1;
        for (int i = 0; i < n_vis; i++) vp64[i] = vis_pos[i];
        PD_CU_TRY(pc_upload(g->ws_vis_pos, vp64, (size_t)n_vis * 8, g->compute_stream));
        PD_CU_TRY(pc_upload(g->ws_vis_emb, vis_emb, (size_t)n_vis * D * 4, g->compute_stream));
        free(vp64);
        PcArg av[4] = {
            arg_int(D), arg_view(g->ws_vis_pos, 0, n_vis),
            arg_view(g->ws_vis_emb, 0, (int64_t)n_vis * D),
            arg_view(g->ws_x0, 0, (int64_t)T * D)
        };
        PD_CU_TRY(pc_launch(g->k_splice_rows, (int64_t)n_vis * D, 128, av, 4, g->compute_stream));
    }

    /* Prefetch first two streamed matrices onto stream_slot[0..1] on copy_stream */
    int stream_cur = 0;
    for (int s = 0; s < 2 && s < g->stream_order_len; s++) {
        int id = g->stream_order[s];
        const PdCudaMatrix *m = &g->layers[id / PD_MAT_SLOTS_PER_LAYER].mat[id % PD_MAT_SLOTS_PER_LAYER];
        PD_CU_TRY(pc_upload(g->stream_slot[s], m->pinned_host, m->bytes, g->copy_stream));
        PD_CU_TRY(pc_record(g->slot_ready[s], g->copy_stream));
    }

    int prune_last = (sel_idx != NULL && n_sel > 0 && g->layers[L - 1].is_full);
    int main_layers = prune_last ? (L - 1) : L;
    PcBuffer cur_x = g->ws_x0;
    PcBuffer nxt_x = g->ws_x1;

    for (int l = 0; l < main_layers; l++) {
        const PdCudaLayer *cl = &g->layers[l];
        PD_CU_TRY(pd_cuda_rmsnorm(g, cur_x, 0, cl->input_norm, g->ws_norm, 0, T, D));
        if (cl->is_full) {
            /* stage_a: qproj [T, Q_out]; stage_b: kproj/att [T, Att_out] | ak [T, KV_out]; stage_c: v [T, KV_out] | aq [T, Att_out] */
            size_t ak_off = (size_t)T * Att_out * 4;
            size_t aq_off = (size_t)T * KV_out * 4;
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[0], &stream_cur, T, g->ws_norm, 0, g->ws_stage_a, 0, lora_on));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[1], &stream_cur, T, g->ws_norm, 0, g->ws_stage_b, 0, lora_on));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[2], &stream_cur, T, g->ws_norm, 0, g->ws_stage_c, 0, lora_on));

            PcArg aq_args[9] = {
                arg_int(NH), arg_int(HD), arg_int(RD), arg_view(g->ws_sel, 0, 0),
                arg_view(g->ws_stage_a, 0, (int64_t)T * Q_out), arg_view(cl->q_norm, 0, HD),
                arg_view(g->ws_rope, 0, (int64_t)T * RD), arg_view(g->ws_stage_c, aq_off, (int64_t)T * Att_out),
                arg_f32(1e-6f)
            };
            PD_CU_TRY(pc_launch(g->k_prepare_q, (int64_t)T * NH, 128, aq_args, 9, g->compute_stream));

            PcArg ak_args[8] = {
                arg_int(KVH), arg_int(HD), arg_int(RD),
                arg_view(g->ws_stage_b, 0, (int64_t)T * KV_out), arg_view(cl->k_norm, 0, HD),
                arg_view(g->ws_rope, 0, (int64_t)T * RD), arg_view(g->ws_stage_b, ak_off, (int64_t)T * KV_out),
                arg_f32(1e-6f)
            };
            PD_CU_TRY(pc_launch(g->k_prepare_k, (int64_t)T * KVH, 128, ak_args, 8, g->compute_stream));

            /* Write gated flash attention output into ws_stage_b[0] (kproj no longer needed) */
            PcArg af[11] = {
                arg_int(T), arg_int(NH), arg_int(KVH), arg_int(mode),
                arg_view(g->ws_sel, 0, 0), arg_view(g->ws_segs, 0, T),
                arg_view(g->ws_stage_c, aq_off, (int64_t)T * Att_out),
                arg_view(g->ws_stage_b, ak_off, (int64_t)T * KV_out),
                arg_view(g->ws_stage_c, 0, (int64_t)T * KV_out),
                arg_view(g->ws_stage_a, 0, (int64_t)T * Q_out),
                arg_view(g->ws_stage_b, 0, (int64_t)T * Att_out)
            };
            PD_CU_TRY(pc_launch_groups(g->k_flash_pplx, (int64_t)T * NH, 32, af, 11, g->compute_stream));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[3], &stream_cur, T, g->ws_stage_b, 0, g->ws_out, 0, lora_on));
        } else {
            /* GDN layer: stage_a = qkv [T, C], stage_b = conv [T, C], stage_c = z [T, V] | draft [T, V] | qn [T, KH*128] | kn [T, KH*128] */
            size_t draft_off = (size_t)T * V_dim * 4;
            size_t qn_off = draft_off + (size_t)T * V_dim * 4;
            size_t kn_off = qn_off + (size_t)T * KH * 128 * 4;
            size_t a_off = 0, b_off = (size_t)T * VH * 4, beta_off = 2 * b_off, decay_off = 3 * b_off;

            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[0], &stream_cur, T, g->ws_norm, 0, g->ws_stage_a, 0, lora_on));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[1], &stream_cur, T, g->ws_norm, 0, g->ws_stage_c, 0, lora_on));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[2], &stream_cur, T, g->ws_norm, 0, g->ws_gates_ab, a_off, lora_on));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[3], &stream_cur, T, g->ws_norm, 0, g->ws_gates_ab, b_off, lora_on));

            PcArg ac[7] = {
                arg_int(C), arg_int(T), arg_int(mode), arg_view(g->ws_segs, 0, T),
                arg_view(g->ws_stage_a, 0, (int64_t)T * C), arg_view(cl->conv1d, 0, (int64_t)4 * C),
                arg_view(g->ws_stage_b, 0, (int64_t)T * C)
            };
            PD_CU_TRY(pc_launch(g->k_conv_isolated, C, 128, ac, 7, g->compute_stream));

            PcArg ag[7] = {
                arg_int(VH), arg_view(g->ws_gates_ab, a_off, (int64_t)T * VH),
                arg_view(g->ws_gates_ab, b_off, (int64_t)T * VH),
                arg_view(cl->a_log, 0, VH), arg_view(cl->dt_bias, 0, VH),
                arg_view(g->ws_gates_ab, beta_off, (int64_t)T * VH),
                arg_view(g->ws_gates_ab, decay_off, (int64_t)T * VH)
            };
            PD_CU_TRY(pc_launch(g->k_gates, (int64_t)T * VH, 128, ag, 7, g->compute_stream));

            PcArg aqk[6] = {
                arg_int(KH), arg_int(128), arg_int(C),
                arg_view(g->ws_stage_b, 0, (int64_t)T * C),
                arg_view(g->ws_stage_c, qn_off, (int64_t)T * KH * 128),
                arg_view(g->ws_stage_c, kn_off, (int64_t)T * KH * 128)
            };
            PD_CU_TRY(pc_launch(g->k_qk, (int64_t)T * KH, 128, aqk, 6, g->compute_stream));

            PcArg ascan[13] = {
                arg_int(T), arg_int(VH), arg_int(KH), arg_int(C), arg_int(mode),
                arg_view(g->ws_segs, 0, T), arg_view(g->ws_stage_b, 0, (int64_t)T * C),
                arg_view(g->ws_stage_c, qn_off, (int64_t)T * KH * 128),
                arg_view(g->ws_stage_c, kn_off, (int64_t)T * KH * 128),
                arg_view(g->ws_gates_ab, beta_off, (int64_t)T * VH),
                arg_view(g->ws_gates_ab, decay_off, (int64_t)T * VH),
                arg_view(g->ws_ctx_state, 0, (int64_t)VH * 128 * 128),
                arg_view(g->ws_stage_c, draft_off, (int64_t)T * V_dim)
            };
            PD_CU_TRY(pc_launch_groups(g->k_scan_isolated, V_dim, 32, ascan, 13, g->compute_stream));

            /* Write gated norm into ws_stage_a[0] */
            PcArg agn[5] = {
                arg_f32(1e-6f), arg_view(g->ws_stage_c, draft_off, (int64_t)T * V_dim),
                arg_view(cl->gdn_norm, 0, 128), arg_view(g->ws_stage_c, 0, (int64_t)T * V_dim),
                arg_view(g->ws_stage_a, 0, (int64_t)T * V_dim)
            };
            PD_CU_TRY(pc_launch(g->k_gate_norm, (int64_t)T * VH, 128, agn, 5, g->compute_stream));
            PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[4], &stream_cur, T, g->ws_stage_a, 0, g->ws_out, 0, lora_on));
        }

        /* Residual + Post-Norm + SwiGLU MLP */
        PcArg ars[5] = {
            arg_int(D), arg_view(cur_x, 0, (int64_t)T * D), arg_view(g->ws_out, 0, (int64_t)T * D),
            arg_view(g->ws_res, 0, (int64_t)T * D), arg_view(g->ws_squares, 0, (int64_t)T * 16)
        };
        PD_CU_TRY(pc_launch(g->k_add_squares, (int64_t)T * 16, 128, ars, 5, g->compute_stream));
        PcArg asc[6] = {
            arg_int(D), arg_f32(1e-6f), arg_view(g->ws_res, 0, (int64_t)T * D),
            arg_view(cl->post_norm, 0, D), arg_view(g->ws_squares, 0, (int64_t)T * 16),
            arg_view(g->ws_norm, 0, (int64_t)T * D)
        };
        PD_CU_TRY(pc_launch(g->k_scale, (int64_t)T * D, 128, asc, 6, g->compute_stream));

        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[5], &stream_cur, T, g->ws_norm, 0, g->ws_stage_a, 0, lora_on));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[6], &stream_cur, T, g->ws_norm, 0, g->ws_stage_b, 0, lora_on));
        PcArg asw[3] = {
            arg_view(g->ws_stage_a, 0, (int64_t)T * FF),
            arg_view(g->ws_stage_b, 0, (int64_t)T * FF),
            arg_view(g->ws_stage_c, 0, (int64_t)T * FF)
        };
        PD_CU_TRY(pc_launch(g->k_swiglu, (int64_t)T * FF, 128, asw, 3, g->compute_stream));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[7], &stream_cur, T, g->ws_stage_c, 0, g->ws_out, 0, lora_on));

        PcArg aadd[3] = { arg_view(g->ws_res, 0, (int64_t)T * D), arg_view(g->ws_out, 0, (int64_t)T * D), arg_view(nxt_x, 0, (int64_t)T * D) };
        PD_CU_TRY(pc_launch(g->k_add, (int64_t)T * D, 128, aadd, 3, g->compute_stream));
        PcBuffer tmp = cur_x; cur_x = nxt_x; nxt_x = tmp;
    }

    int out_rows = T;
    if (prune_last) {
        const PdCudaLayer *cl = &g->layers[L - 1];
        int Tq = n_sel;
        out_rows = Tq;
        PD_CU_TRY(pd_cuda_rmsnorm(g, cur_x, 0, cl->input_norm, g->ws_norm, 0, T, D));
        /* Gather x_norm[sel_idx] -> nxt_x[0..<Tq*D] and cur_x[sel_idx] -> ws_res[0..<Tq*D] */
        PcArg agx[4] = { arg_int(D), arg_view(g->ws_sel, 0, Tq), arg_view(g->ws_norm, 0, (int64_t)T * D), arg_view(nxt_x, 0, (int64_t)Tq * D) };
        PD_CU_TRY(pc_launch(g->k_gather_rows, (int64_t)Tq * D, 128, agx, 4, g->compute_stream));
        PcArg agh[4] = { arg_int(D), arg_view(g->ws_sel, 0, Tq), arg_view(cur_x, 0, (int64_t)T * D), arg_view(g->ws_res, 0, (int64_t)Tq * D) };
        PD_CU_TRY(pc_launch(g->k_gather_rows, (int64_t)Tq * D, 128, agh, 4, g->compute_stream));

        size_t ak_off = (size_t)T * Att_out * 4;
        size_t aq_off = (size_t)T * KV_out * 4;
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[0], &stream_cur, Tq, nxt_x, 0, g->ws_stage_a, 0, lora_on));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[1], &stream_cur, T, g->ws_norm, 0, g->ws_stage_b, 0, lora_on));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[2], &stream_cur, T, g->ws_norm, 0, g->ws_stage_c, 0, lora_on));

        PcArg aq_args[9] = {
            arg_int(NH), arg_int(HD), arg_int(RD), arg_view(g->ws_sel, 0, Tq),
            arg_view(g->ws_stage_a, 0, (int64_t)Tq * Q_out), arg_view(cl->q_norm, 0, HD),
            arg_view(g->ws_rope, 0, (int64_t)T * RD), arg_view(g->ws_stage_c, aq_off, (int64_t)Tq * Att_out),
            arg_f32(1e-6f)
        };
        PD_CU_TRY(pc_launch(g->k_prepare_q, (int64_t)Tq * NH, 128, aq_args, 9, g->compute_stream));

        PcArg ak_args[8] = {
            arg_int(KVH), arg_int(HD), arg_int(RD),
            arg_view(g->ws_stage_b, 0, (int64_t)T * KV_out), arg_view(cl->k_norm, 0, HD),
            arg_view(g->ws_rope, 0, (int64_t)T * RD), arg_view(g->ws_stage_b, ak_off, (int64_t)T * KV_out),
            arg_f32(1e-6f)
        };
        PD_CU_TRY(pc_launch(g->k_prepare_k, (int64_t)T * KVH, 128, ak_args, 8, g->compute_stream));

        PcArg af[11] = {
            arg_int(T), arg_int(NH), arg_int(KVH), arg_int(mode),
            arg_view(g->ws_sel, 0, Tq), arg_view(g->ws_segs, 0, T),
            arg_view(g->ws_stage_c, aq_off, (int64_t)Tq * Att_out),
            arg_view(g->ws_stage_b, ak_off, (int64_t)T * KV_out),
            arg_view(g->ws_stage_c, 0, (int64_t)T * KV_out),
            arg_view(g->ws_stage_a, 0, (int64_t)Tq * Q_out),
            arg_view(g->ws_stage_b, 0, (int64_t)Tq * Att_out)
        };
        PD_CU_TRY(pc_launch_groups(g->k_flash_pplx, (int64_t)Tq * NH, 32, af, 11, g->compute_stream));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[3], &stream_cur, Tq, g->ws_stage_b, 0, g->ws_out, 0, lora_on));

        PcArg ars[5] = {
            arg_int(D), arg_view(g->ws_res, 0, (int64_t)Tq * D), arg_view(g->ws_out, 0, (int64_t)Tq * D),
            arg_view(cur_x, 0, (int64_t)Tq * D), arg_view(g->ws_squares, 0, (int64_t)Tq * 16)
        };
        PD_CU_TRY(pc_launch(g->k_add_squares, (int64_t)Tq * 16, 128, ars, 5, g->compute_stream));
        PcArg asc[6] = {
            arg_int(D), arg_f32(1e-6f), arg_view(cur_x, 0, (int64_t)Tq * D),
            arg_view(cl->post_norm, 0, D), arg_view(g->ws_squares, 0, (int64_t)Tq * 16),
            arg_view(g->ws_norm, 0, (int64_t)Tq * D)
        };
        PD_CU_TRY(pc_launch(g->k_scale, (int64_t)Tq * D, 128, asc, 6, g->compute_stream));

        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[5], &stream_cur, Tq, g->ws_norm, 0, g->ws_stage_a, 0, lora_on));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[6], &stream_cur, Tq, g->ws_norm, 0, g->ws_stage_b, 0, lora_on));
        PcArg asw[3] = {
            arg_view(g->ws_stage_a, 0, (int64_t)Tq * FF),
            arg_view(g->ws_stage_b, 0, (int64_t)Tq * FF),
            arg_view(g->ws_stage_c, 0, (int64_t)Tq * FF)
        };
        PD_CU_TRY(pc_launch(g->k_swiglu, (int64_t)Tq * FF, 128, asw, 3, g->compute_stream));
        PD_CU_TRY(pd_cuda_proj_matrix(g, &cl->mat[7], &stream_cur, Tq, g->ws_stage_c, 0, g->ws_out, 0, lora_on));

        PcArg aadd[3] = { arg_view(cur_x, 0, (int64_t)Tq * D), arg_view(g->ws_out, 0, (int64_t)Tq * D), arg_view(nxt_x, 0, (int64_t)Tq * D) };
        PD_CU_TRY(pc_launch(g->k_add, (int64_t)Tq * D, 128, aadd, 3, g->compute_stream));
        cur_x = nxt_x;
    }

    /* Final RMSNorm into ws_norm[0 ..< out_rows * D] */
    PD_CU_TRY(pd_cuda_rmsnorm(g, cur_x, 0, g->final_norm, g->ws_norm, 0, out_rows, D));

    if (out_logits) {
        PcArg aro[5] = {
            arg_int(sh->readout_rows), arg_int(D),
            arg_view(g->readout_w, 0, (int64_t)sh->readout_rows * (D / 2)),
            arg_view(g->ws_norm, 0, (int64_t)out_rows * D),
            arg_view(g->ws_logits, 0, (int64_t)out_rows * sh->readout_rows)
        };
        PD_CU_TRY(pc_launch_groups(g->k_bf16_rows, (int64_t)out_rows * sh->readout_rows, 32, aro, 5, g->compute_stream));
        PD_CU_TRY(pc_download(out_logits, g->ws_logits, (size_t)out_rows * sh->readout_rows * 4, g->compute_stream));
    }
    if (out_hidden) {
        PD_CU_TRY(pc_download(out_hidden, g->ws_norm, (size_t)out_rows * D * 4, g->compute_stream));
    }
    PD_CU_TRY(pc_sync_stream(g->compute_stream));
    if (g->stream_order_len > 0) PD_CU_TRY(pc_sync_stream(g->copy_stream));
    return 0;
}

int pd_cuda_span_head(
    PdCudaEngine *g,
    int t_doc,
    const int *state_pos,
    int n_q,
    const int *markers,
    float *out_ts,
    float *out_te,
    float *out_start_sc,
    float *out_end_sc,
    float *out_qp,
    float *out_thresh
) {
    if (!g || !g->ready || !g->locate_loaded || t_doc < 1 || n_q < 1) return -1;
    int D = g->sh.width, HW = g->head_width;
    if (t_doc > g->sh_doc_cap || n_q > g->sh_q_cap) {
        int dc = t_doc > g->sh_doc_cap ? t_doc : g->sh_doc_cap;
        int qc = n_q > g->sh_q_cap ? n_q : g->sh_q_cap;
        if (g->sh_doc_h) pc_free(g->sh_doc_h);
        if (g->sh_fld_h) pc_free(g->sh_fld_h);
        if (g->sh_ts) pc_free(g->sh_ts);
        if (g->sh_te) pc_free(g->sh_te);
        if (g->sh_qs) pc_free(g->sh_qs);
        if (g->sh_qe) pc_free(g->sh_qe);
        if (g->sh_qp) pc_free(g->sh_qp);
        if (g->sh_th) pc_free(g->sh_th);
        if (g->sh_start_sc) pc_free(g->sh_start_sc);
        if (g->sh_end_sc) pc_free(g->sh_end_sc);
        if (g->sh_si) pc_free(g->sh_si);
        if (g->sh_ei) pc_free(g->sh_ei);
        if (g->sh_pair_probs) pc_free(g->sh_pair_probs);
        PD_CU_TRY(pc_alloc((size_t)dc * D * 4, &g->sh_doc_h));
        PD_CU_TRY(pc_alloc((size_t)qc * D * 4, &g->sh_fld_h));
        PD_CU_TRY(pc_alloc((size_t)dc * HW * 4, &g->sh_ts));
        PD_CU_TRY(pc_alloc((size_t)dc * HW * 4, &g->sh_te));
        PD_CU_TRY(pc_alloc((size_t)qc * HW * 4, &g->sh_qs));
        PD_CU_TRY(pc_alloc((size_t)qc * HW * 4, &g->sh_qe));
        PD_CU_TRY(pc_alloc((size_t)qc * HW * 4, &g->sh_qp));
        PD_CU_TRY(pc_alloc((size_t)qc * 3 * 4, &g->sh_th));
        PD_CU_TRY(pc_alloc((size_t)qc * dc * 4, &g->sh_start_sc));
        PD_CU_TRY(pc_alloc((size_t)qc * dc * 4, &g->sh_end_sc));
        int kp = g->proposals;
        PD_CU_TRY(pc_alloc((size_t)qc * kp * 8, &g->sh_si));
        PD_CU_TRY(pc_alloc((size_t)qc * kp * 8, &g->sh_ei));
        PD_CU_TRY(pc_alloc((size_t)qc * kp * kp * 4, &g->sh_pair_probs));
        g->sh_doc_cap = dc;
        g->sh_q_cap = qc;
    }

    int64_t *sp64 = (int64_t *)malloc((size_t)t_doc * sizeof(int64_t));
    int64_t *mk64 = (int64_t *)malloc((size_t)n_q * sizeof(int64_t));
    if (!sp64 || !mk64) { free(sp64); free(mk64); return -1; }
    for (int i = 0; i < t_doc; i++) sp64[i] = state_pos[i];
    for (int i = 0; i < n_q; i++) mk64[i] = markers[i];
    /* Reuse ws_ids for state_pos and ws_sel for markers (ws_norm still holds final h_all from pd_cuda_forward!) */
    PD_CU_TRY(pc_upload(g->ws_ids, sp64, (size_t)t_doc * 8, g->compute_stream));
    PD_CU_TRY(pc_upload(g->ws_sel, mk64, (size_t)n_q * 8, g->compute_stream));
    free(sp64);
    free(mk64);

    int T_full = g->sh.max_tokens;
    PcArg gd[4] = { arg_int(D), arg_view(g->ws_ids, 0, t_doc), arg_view(g->ws_norm, 0, (int64_t)T_full * D), arg_view(g->sh_doc_h, 0, (int64_t)t_doc * D) };
    PD_CU_TRY(pc_launch(g->k_gather_rows, (int64_t)t_doc * D, 128, gd, 4, g->compute_stream));
    PcArg gf[4] = { arg_int(D), arg_view(g->ws_sel, 0, n_q), arg_view(g->ws_norm, 0, (int64_t)T_full * D), arg_view(g->sh_fld_h, 0, (int64_t)n_q * D) };
    PD_CU_TRY(pc_launch(g->k_gather_rows, (int64_t)n_q * D, 128, gf, 4, g->compute_stream));

    PcArg p_ts[6] = { arg_int(HW), arg_int(D), arg_view(g->sh_doc_h, 0, (int64_t)t_doc * D), arg_view(g->sh_ts_w, 0, (int64_t)HW * D), arg_view(g->sh_ts_b, 0, HW), arg_view(g->sh_ts, 0, (int64_t)t_doc * HW) };
    PcArg p_te[6] = { arg_int(HW), arg_int(D), arg_view(g->sh_doc_h, 0, (int64_t)t_doc * D), arg_view(g->sh_te_w, 0, (int64_t)HW * D), arg_view(g->sh_te_b, 0, HW), arg_view(g->sh_te, 0, (int64_t)t_doc * HW) };
    PcArg p_qs[6] = { arg_int(HW), arg_int(D), arg_view(g->sh_fld_h, 0, (int64_t)n_q * D), arg_view(g->sh_qs_w, 0, (int64_t)HW * D), arg_view(g->sh_qs_b, 0, HW), arg_view(g->sh_qs, 0, (int64_t)n_q * HW) };
    PcArg p_qe[6] = { arg_int(HW), arg_int(D), arg_view(g->sh_fld_h, 0, (int64_t)n_q * D), arg_view(g->sh_qe_w, 0, (int64_t)HW * D), arg_view(g->sh_qe_b, 0, HW), arg_view(g->sh_qe, 0, (int64_t)n_q * HW) };
    PcArg p_qp[6] = { arg_int(HW), arg_int(D), arg_view(g->sh_fld_h, 0, (int64_t)n_q * D), arg_view(g->sh_qp_w, 0, (int64_t)HW * D), arg_view(g->sh_qp_b, 0, HW), arg_view(g->sh_qp, 0, (int64_t)n_q * HW) };
    PcArg p_th[6] = { arg_int(3), arg_int(D), arg_view(g->sh_fld_h, 0, (int64_t)n_q * D), arg_view(g->sh_th_w, 0, (int64_t)3 * D), arg_view(g->sh_th_b, 0, 3), arg_view(g->sh_th, 0, (int64_t)n_q * 3) };

    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)t_doc * HW, 32, p_ts, 6, g->compute_stream));
    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)t_doc * HW, 32, p_te, 6, g->compute_stream));
    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)n_q * HW, 32, p_qs, 6, g->compute_stream));
    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)n_q * HW, 32, p_qe, 6, g->compute_stream));
    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)n_q * HW, 32, p_qp, 6, g->compute_stream));
    PD_CU_TRY(pc_launch_groups(g->k_f32_proj, (int64_t)n_q * 3, 32, p_th, 6, g->compute_stream));

    PcArg au[10] = {
        arg_int(t_doc), arg_int(HW), arg_f32(g->start_bias), arg_f32(g->end_bias),
        arg_view(g->sh_ts, 0, (int64_t)t_doc * HW), arg_view(g->sh_te, 0, (int64_t)t_doc * HW),
        arg_view(g->sh_qs, 0, (int64_t)n_q * HW), arg_view(g->sh_qe, 0, (int64_t)n_q * HW),
        arg_view(g->sh_start_sc, 0, (int64_t)n_q * t_doc), arg_view(g->sh_end_sc, 0, (int64_t)n_q * t_doc)
    };
    PD_CU_TRY(pc_launch(g->k_span_unary, (int64_t)n_q * t_doc, 128, au, 10, g->compute_stream));

    if (out_ts) PD_CU_TRY(pc_download(out_ts, g->sh_ts, (size_t)t_doc * HW * 4, g->compute_stream));
    if (out_te) PD_CU_TRY(pc_download(out_te, g->sh_te, (size_t)t_doc * HW * 4, g->compute_stream));
    if (out_start_sc) PD_CU_TRY(pc_download(out_start_sc, g->sh_start_sc, (size_t)n_q * t_doc * 4, g->compute_stream));
    if (out_end_sc) PD_CU_TRY(pc_download(out_end_sc, g->sh_end_sc, (size_t)n_q * t_doc * 4, g->compute_stream));
    if (out_qp) PD_CU_TRY(pc_download(out_qp, g->sh_qp, (size_t)n_q * HW * 4, g->compute_stream));
    if (out_thresh) PD_CU_TRY(pc_download(out_thresh, g->sh_th, (size_t)n_q * 3 * 4, g->compute_stream));
    PD_CU_TRY(pc_sync_stream(g->compute_stream));
    return 0;
}

int pd_cuda_span_pairs(
    PdCudaEngine *g,
    int t_doc,
    int n_q,
    int k,
    const int64_t *si,
    const int64_t *ei,
    float *out_pair_probs
) {
    if (!g || !g->ready || !g->locate_loaded || k < 1) return -1;
    int HW = g->head_width;
    PD_CU_TRY(pc_upload(g->sh_si, si, (size_t)n_q * k * 8, g->compute_stream));
    PD_CU_TRY(pc_upload(g->sh_ei, ei, (size_t)n_q * k * 8, g->compute_stream));
    PcArg ap[14] = {
        arg_int(t_doc), arg_int(HW), arg_int(g->max_span), arg_int(k),
        arg_view(g->sh_ts, 0, (int64_t)t_doc * HW), arg_view(g->sh_te, 0, (int64_t)t_doc * HW),
        arg_view(g->sh_start_sc, 0, (int64_t)n_q * t_doc), arg_view(g->sh_end_sc, 0, (int64_t)n_q * t_doc),
        arg_view(g->sh_qp, 0, (int64_t)n_q * HW), arg_view(g->sh_width_bias, 0, 32),
        arg_view(g->sh_th, 0, (int64_t)n_q * 3),
        arg_view(g->sh_si, 0, (int64_t)n_q * k), arg_view(g->sh_ei, 0, (int64_t)n_q * k),
        arg_view(g->sh_pair_probs, 0, (int64_t)n_q * k * k)
    };
    PD_CU_TRY(pc_launch(g->k_span_pairs, (int64_t)n_q * k * k, 128, ap, 14, g->compute_stream));
    PD_CU_TRY(pc_download(out_pair_probs, g->sh_pair_probs, (size_t)n_q * k * k * 4, g->compute_stream));
    PD_CU_TRY(pc_sync_stream(g->compute_stream));
    return 0;
}

void pd_cuda_close(PdCudaEngine *g) {
    if (!g || !g->ready) return;
    pc_sync();
    for (int l = 0; l < g->sh.layers; l++) {
        PdCudaLayer *cl = &g->layers[l];
        if (cl->input_norm) pc_free(cl->input_norm);
        if (cl->post_norm) pc_free(cl->post_norm);
        if (cl->conv1d) pc_free(cl->conv1d);
        if (cl->a_log) pc_free(cl->a_log);
        if (cl->dt_bias) pc_free(cl->dt_bias);
        if (cl->gdn_norm) pc_free(cl->gdn_norm);
        if (cl->q_norm) pc_free(cl->q_norm);
        if (cl->k_norm) pc_free(cl->k_norm);
        for (int m = 0; m < PD_MAT_SLOTS_PER_LAYER; m++) {
            if (cl->mat[m].dev_buf) pc_free(cl->mat[m].dev_buf);
            if (cl->mat[m].pinned_host) pc_host_free(cl->mat[m].pinned_host);
            if (cl->mat[m].lora_a) pc_free(cl->mat[m].lora_a);
            if (cl->mat[m].lora_b) pc_free(cl->mat[m].lora_b);
        }
    }
    if (g->embed_dev) pc_free(g->embed_dev);
    if (g->final_norm) pc_free(g->final_norm);
    if (g->readout_w) pc_free(g->readout_w);
    if (g->stream_slot[0]) pc_free(g->stream_slot[0]);
    if (g->stream_slot[1]) pc_free(g->stream_slot[1]);
    if (g->ws_x0) pc_free(g->ws_x0);
    if (g->ws_x1) pc_free(g->ws_x1);
    if (g->ws_norm) pc_free(g->ws_norm);
    if (g->ws_res) pc_free(g->ws_res);
    if (g->ws_out) pc_free(g->ws_out);
    if (g->ws_stage_a) pc_free(g->ws_stage_a);
    if (g->ws_stage_b) pc_free(g->ws_stage_b);
    if (g->ws_stage_c) pc_free(g->ws_stage_c);
    if (g->ws_gates_ab) pc_free(g->ws_gates_ab);
    if (g->ws_ctx_state) pc_free(g->ws_ctx_state);
    if (g->ws_squares) pc_free(g->ws_squares);
    if (g->ws_rope) pc_free(g->ws_rope);
    if (g->ws_ids) pc_free(g->ws_ids);
    if (g->ws_segs) pc_free(g->ws_segs);
    if (g->ws_sel) pc_free(g->ws_sel);
    if (g->ws_lora_mid) pc_free(g->ws_lora_mid);
    if (g->ws_logits) pc_free(g->ws_logits);
    if (g->ws_mma_hi) pc_free(g->ws_mma_hi);
    if (g->ws_mma_lo) pc_free(g->ws_mma_lo);
    if (g->ws_mma_partial) pc_free(g->ws_mma_partial);
    if (g->ws_vis_pos) pc_free(g->ws_vis_pos);
    if (g->ws_vis_emb) pc_free(g->ws_vis_emb);
    if (g->embed_locate) pc_free(g->embed_locate);
    if (g->sh_ts_w) pc_free(g->sh_ts_w);
    if (g->sh_ts_b) pc_free(g->sh_ts_b);
    if (g->sh_te_w) pc_free(g->sh_te_w);
    if (g->sh_te_b) pc_free(g->sh_te_b);
    if (g->sh_qs_w) pc_free(g->sh_qs_w);
    if (g->sh_qs_b) pc_free(g->sh_qs_b);
    if (g->sh_qe_w) pc_free(g->sh_qe_w);
    if (g->sh_qe_b) pc_free(g->sh_qe_b);
    if (g->sh_qp_w) pc_free(g->sh_qp_w);
    if (g->sh_qp_b) pc_free(g->sh_qp_b);
    if (g->sh_th_w) pc_free(g->sh_th_w);
    if (g->sh_th_b) pc_free(g->sh_th_b);
    if (g->sh_width_bias) pc_free(g->sh_width_bias);
    if (g->sh_doc_h) pc_free(g->sh_doc_h);
    if (g->sh_fld_h) pc_free(g->sh_fld_h);
    if (g->sh_ts) pc_free(g->sh_ts);
    if (g->sh_te) pc_free(g->sh_te);
    if (g->sh_qs) pc_free(g->sh_qs);
    if (g->sh_qe) pc_free(g->sh_qe);
    if (g->sh_qp) pc_free(g->sh_qp);
    if (g->sh_th) pc_free(g->sh_th);
    if (g->sh_start_sc) pc_free(g->sh_start_sc);
    if (g->sh_end_sc) pc_free(g->sh_end_sc);
    if (g->sh_si) pc_free(g->sh_si);
    if (g->sh_ei) pc_free(g->sh_ei);
    if (g->sh_pair_probs) pc_free(g->sh_pair_probs);
    for (int i = 0; i < 2; i++) {
        if (g->slot_ready[i]) pc_destroy_event(g->slot_ready[i]);
        if (g->slot_free[i]) pc_destroy_event(g->slot_free[i]);
    }
    if (g->compute_stream) pc_destroy_stream(g->compute_stream);
    if (g->copy_stream) pc_destroy_stream(g->copy_stream);
    if (g->mod) pc_unload(g->mod);
    memset(g, 0, sizeof(*g));
}
