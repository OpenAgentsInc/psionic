/* Firm reason: 5 (standalone C11/CUDA host + NVRTC warp-ballot 512-bit MoE expert dedup module for DFlash2 B=8; all mathematical invariants and admission rules live in #authority psionic/lib/qwen4/dflash.coax) */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "psionic-dflash2.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void ps_df2_set_err(char *err, size_t err_bytes, const char *fmt, ...) {
    if (!err || err_bytes == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_bytes, fmt, ap);
    va_end(ap);
}

static double ps_df2_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline PcArg ps_a_int(int64_t v) {
    PcArg a;
    memset(&a, 0, sizeof a);
    a.kind = PC_ARG_INT;
    a.i = v;
    return a;
}

static inline PcArg ps_a_view(PcBuffer buf, int64_t count) {
    PcArg a;
    memset(&a, 0, sizeof a);
    a.kind = PC_ARG_VIEW;
    a.data = buf;
    a.count = count;
    return a;
}

/* ============================================================================
 * 1. Standalone DFlash2 Checkpoint Inspection & Session Wrapper
 * ============================================================================ */

int psionic_dflash2_inspect_checkpoint(const char *dflash_dir,
                                       int trunk_layers,
                                       int vocab_size,
                                       PsionicDFlash2CheckpointInfo *out_info,
                                       char *err,
                                       size_t err_bytes) {
    if (!dflash_dir || !dflash_dir[0] || !out_info) {
        ps_df2_set_err(err, err_bytes, "psionic_dflash2_inspect_checkpoint: invalid arguments");
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    Qwen4DFlashCheckpoint ck;
    memset(&ck, 0, sizeof ck);
    if (qwen4_dflash_open(dflash_dir, trunk_layers, vocab_size, &ck, err, err_bytes) != 0) {
        return -1;
    }
    out_info->ok                = 1;
    out_info->hidden_size       = ck.hidden_size;
    out_info->num_layers        = ck.num_layers;
    out_info->intermediate_size = ck.intermediate_size;
    out_info->sliding_window    = ck.sliding_window;
    out_info->block_size        = ck.block_size;
    out_info->mask_token_id     = ck.mask_token_id;
    out_info->conv_kernel_size  = ck.conv_kernel_size;
    out_info->conv_group_size   = ck.conv_group_size;
    out_info->selector_rank     = ck.selector_rank;
    out_info->selector_top_k    = ck.selector_top_k;
    out_info->is_causal         = ck.is_causal;
    out_info->rms_norm_eps      = ck.rms_norm_eps;
    out_info->rope_theta        = ck.rope_theta;
    out_info->safetensors_bytes = ck.mapped_bytes;
    for (int i = 0; i < QWEN4_DFLASH_NUM_TAPS; i++) {
        out_info->target_layer_ids[i] = ck.target_layer_ids[i];
        out_info->tap_trunk_layers[i] = ck.tap_trunk_layers[i];
    }
    qwen4_dflash_close(&ck);
    return 0;
}

int psionic_dflash2_open(const PsionicDFlash2Opts *opts,
                         PsionicDFlash2Session **out,
                         char *err,
                         size_t err_bytes) {
    if (!opts || !out || !opts->model_gguf || !opts->kernel_path) {
        ps_df2_set_err(err, err_bytes, "psionic_dflash2_open: missing required opts");
        return -1;
    }
    *out = NULL;
    PsionicDFlash2Session *ds = (PsionicDFlash2Session *)calloc(1, sizeof(*ds));
    if (!ds) {
        ps_df2_set_err(err, err_bytes, "psionic_dflash2_open: OOM");
        return -1;
    }

    Qwen4SessionOpts so;
    memset(&so, 0, sizeof so);
    so.gguf_path         = opts->model_gguf;
    so.kernel_path       = opts->kernel_path;
    so.mtp_path          = opts->mtp_path;
    so.dflash_dir        = opts->dflash_dir;
    so.no_dflash         = opts->no_dflash;
    so.max_ctx           = (opts->max_ctx > 0) ? opts->max_ctx : 4096;
    so.draft_k           = opts->draft_k;
    so.disable_qsa       = opts->disable_qsa;
    so.prefix_slots      = (opts->prefix_slots > 0) ? opts->prefix_slots : 1;
    so.prefix_vram_mb    = opts->prefix_vram_mb;
    so.prefix_ram_mb     = opts->prefix_ram_mb;

    if (qwen4_session_open(&so, &ds->session, err, err_bytes) != 0) {
        free(ds);
        return -1;
    }

    ds->dflash_active  = qwen4_session_dflash_ready(ds->session);
    ds->mtp_active     = qwen4_session_mtp_ready(ds->session);
    ds->draft_k        = opts->draft_k;
    ds->marginal_gamma = opts->marginal_gamma;
    ds->vocab_size     = qwen4_session_vocab_size(ds->session);

    if (ds->vocab_size > 0) {
        ds->in_dvocab  = (uint8_t *)calloc((size_t)ds->vocab_size, 1u);
        ds->supp_stamp = (uint32_t *)calloc((size_t)ds->vocab_size, sizeof(uint32_t));
        if (ds->in_dvocab && ds->supp_stamp) {
            /* Mark canonical top-32K common vocab tokens as in-draft-vocab for supplement telemetry. */
            int dv_lim = (ds->vocab_size < 32768) ? ds->vocab_size : 32768;
            for (int v = 0; v < dv_lim; v++) ds->in_dvocab[v] = 1u;
            coax_v_t_DfSupplement vs = { &ds->supp, 1 };
            coax_v_u32 vst = { ds->supp_stamp, ds->vocab_size };
            (void)q4_dflash_supp_reset(vs, ds->vocab_size, vst);
        }
    }

    *out = ds;
    return 0;
}

void psionic_dflash2_close(PsionicDFlash2Session *ds) {
    if (!ds) return;
    if (ds->session) qwen4_session_close(ds->session);
    free(ds->in_dvocab);
    free(ds->supp_stamp);
    free(ds);
}

void psionic_dflash2_reset(PsionicDFlash2Session *ds) {
    if (!ds) return;
    if (ds->session) qwen4_session_reset(ds->session);
    if (ds->supp_stamp && ds->vocab_size > 0) {
        coax_v_t_DfSupplement vs = { &ds->supp, 1 };
        coax_v_u32 vst = { ds->supp_stamp, ds->vocab_size };
        (void)q4_dflash_supp_reset(vs, ds->vocab_size, vst);
    }
}

static void ps_df2_note_supp(PsionicDFlash2Session *ds, const int32_t *tokens, int n_tokens) {
    if (!ds || !tokens || n_tokens <= 0 || !ds->in_dvocab || !ds->supp_stamp || ds->vocab_size <= 0) return;
    coax_v_t_DfSupplement vs = { &ds->supp, 1 };
    coax_v_u8  vdv = { ds->in_dvocab, ds->vocab_size };
    coax_v_u32 vst = { ds->supp_stamp, ds->vocab_size };
    coax_v_s32 vt  = { (int32_t *)tokens, n_tokens };
    (void)q4_dflash_supp_note_tokens(vs, ds->vocab_size, QWEN4_DFLASH_MAX_SUPP, vdv, vst, vt);
}

int psionic_dflash2_prefill(PsionicDFlash2Session *ds,
                            const int32_t *tokens,
                            int n_tokens,
                            int compute_last_logits) {
    if (!ds || !ds->session || !tokens || n_tokens <= 0) return -1;
    ps_df2_note_supp(ds, tokens, n_tokens);
    return qwen4_prefill(ds->session, tokens, n_tokens, compute_last_logits);
}

int psionic_dflash2_step(PsionicDFlash2Session *ds,
                         int32_t current_token,
                         int draft_k_override,
                         const Qwen4SampleParams *sample_params,
                         uint64_t *rng_state,
                         PsionicDFlash2StepResult *out_res) {
    if (!ds || !ds->session || !out_res) return -1;
    memset(out_res, 0, sizeof(*out_res));
    int k = (draft_k_override >= 0) ? draft_k_override : ds->draft_k;
    ps_df2_note_supp(ds, &current_token, 1);

    const double t0 = ps_df2_now_ms();
    if (k <= 0 || (!ds->dflash_active && !ds->mtp_active)) {
        if (qwen4_step(ds->session, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(ds->session, sample_params, rng_state);
        if (nxt < 0) return -1;
        const double ms = ps_df2_now_ms() - t0;
        out_res->accepted_count      = 0;
        out_res->committed_count     = 1;
        out_res->bonus_token         = nxt;
        out_res->committed_tokens[0] = nxt;
        out_res->step_ms             = ms;
        ds->steps_total             += 1;
        ds->committed_total         += 1;
        ds->total_step_ms           += ms;
        return 0;
    }

    int32_t acc[PS_DFLASH2_MAX_DRAFT] = {0};
    int32_t bonus = 0;
    int a = qwen4_step_mtp(ds->session, current_token, k, sample_params, rng_state, acc, &bonus);
    const double ms = ps_df2_now_ms() - t0;
    if (a < 0) return -1;
    if (a > PS_DFLASH2_MAX_DRAFT) a = PS_DFLASH2_MAX_DRAFT;
    for (int i = 0; i < a; i++) out_res->committed_tokens[i] = acc[i];
    out_res->committed_tokens[a] = bonus;
    out_res->accepted_count      = a;
    out_res->committed_count     = a + 1;
    out_res->bonus_token         = bonus;
    out_res->step_ms             = ms;
    if (a > 0) ps_df2_note_supp(ds, acc, a);

    ds->steps_total     += 1;
    ds->drafted_total   += (uint64_t)k;
    ds->accepted_total  += (uint64_t)a;
    ds->committed_total += (uint64_t)(a + 1);
    ds->total_step_ms   += ms;
    return a;
}

int psionic_dflash2_recommend_k(int concurrency,
                                double mean_accept_rate,
                                float temperature,
                                int dflash_ready,
                                int mtp_ready,
                                int c_max_dflash,
                                int c_max_mtp) {
    if (concurrency < 1) concurrency = 1;
    if (c_max_dflash <= 0) c_max_dflash = 2;
    if (c_max_mtp <= 0)    c_max_mtp    = 4;
    if (temperature >= 0.85f && mean_accept_rate < 0.35) return 0;

    if (dflash_ready && concurrency <= c_max_dflash) {
        if (mean_accept_rate >= 0.50) return 7;
        if (mean_accept_rate >= 0.35) return 4;
    }
    if ((mtp_ready || dflash_ready) && concurrency <= c_max_mtp) {
        if (mean_accept_rate >= 0.55) return 3;
        if (mean_accept_rate >= 0.40) return 2;
    }
    return 0;
}

/* ============================================================================
 * 2. Standalone CUDA Warp-Ballot 512-Bit T=1..8 MoE Expert Deduplication Engine
 * ============================================================================ */

/* Pure-NVRTC CUDA C kernels matching cuda-host.c's (int64_t n_items, PcArg...) ABI.
   Uses __ballot_sync + 16 x uint32_t (512-bit) shared-memory bitmask to deduplicate
   target MoE expert assignments across B = 1..8 verification tokens, loading each
   activated expert's FP8 E4M3FN weight matrices ONCE from HBM and multiplying against
   all sharing tokens in registers, with canonical slot-order combine for 0-ULP parity. */
static const char ps_dflash2_wb_moe_cu_src[] =
"extern \"C\" {\n"
"struct PsViewS32 { int *data; long long count; };\n"
"struct PsViewU32 { unsigned int *data; long long count; };\n"
"struct PsViewU8  { unsigned char *data; long long count; };\n"
"struct PsViewF32 { float *data; long long count; };\n"
"\n"
"static __device__ __forceinline__ float ps_decode_e4m3fn(unsigned int b) {\n"
"    unsigned int sign = (b >> 7) & 1u;\n"
"    unsigned int exp  = (b >> 3) & 15u;\n"
"    unsigned int mant = b & 7u;\n"
"    float val;\n"
"    if (exp == 0u) {\n"
"        val = (float)mant * 0.001953125f; /* 2^-9 */\n"
"    } else if (exp == 15u && mant == 7u) {\n"
"        val = 0.0f;\n"
"    } else {\n"
"        unsigned int fbits = ((exp + 120u) << 23) | (mant << 20);\n"
"        val = __uint_as_float(fbits);\n"
"    }\n"
"    return sign ? -val : val;\n"
"}\n"
"\n"
"static __device__ __forceinline__ void ps_decode_e4m3x4(unsigned int w32, float sc, float &f0, float &f1, float &f2, float &f3) {\n"
"#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n"
"    unsigned int h01, h23;\n"
"    unsigned short lo16 = (unsigned short)(w32 & 0xffffu);\n"
"    unsigned short hi16 = (unsigned short)(w32 >> 16);\n"
"    asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h01) : \"h\"(lo16));\n"
"    asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h23) : \"h\"(hi16));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f0) : \"h\"((unsigned short)(h01 & 0xffffu)));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f1) : \"h\"((unsigned short)(h01 >> 16)));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f2) : \"h\"((unsigned short)(h23 & 0xffffu)));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f3) : \"h\"((unsigned short)(h23 >> 16)));\n"
"    f0 *= sc; f1 *= sc; f2 *= sc; f3 *= sc;\n"
"#else\n"
"    f0 = ps_decode_e4m3fn((w32 >>  0) & 255u) * sc;\n"
"    f1 = ps_decode_e4m3fn((w32 >>  8) & 255u) * sc;\n"
"    f2 = ps_decode_e4m3fn((w32 >> 16) & 255u) * sc;\n"
"    f3 = ps_decode_e4m3fn((w32 >> 24) & 255u) * sc;\n"
"#endif\n"
"}\n"
"\n"
"/* Kernel 1: 1 CTA x 256 threads (8 warps) Warp-Ballot 512-Bit Expert Deduplicator.\n"
"   Matches #authority q4_dflash_moe_dedup_512 bit-for-bit across E=1..512, B=1..8, K=1..8. */\n"
"__global__ void ps_wb_moe_dedup_512(\n"
"    long long n_items,\n"
"    long long n_tokens,\n"
"    long long top_k,\n"
"    long long num_experts,\n"
"    PsViewS32 route_ids,\n"
"    PsViewS32 plan_meta,\n"
"    PsViewU32 expert_mask,\n"
"    PsViewS32 unique_ids,\n"
"    PsViewS32 offsets,\n"
"    PsViewS32 counts,\n"
"    PsViewU8  tok_mask,\n"
"    PsViewS32 gather_tok,\n"
"    PsViewS32 scatter_slot)\n"
"{\n"
"    (void)n_items;\n"
"    if (blockIdx.x != 0) return;\n"
"    const int tid  = (int)threadIdx.x;\n"
"    const int warp = tid >> 5;\n"
"    const int lane = tid & 31;\n"
"    const int total = (int)(n_tokens * top_k);\n"
"\n"
"    __shared__ unsigned int sm_mask[16];\n"
"    __shared__ int          sm_rids[64];\n"
"    __shared__ int          sm_word_cnt[16];\n"
"    __shared__ int          sm_word_off[16];\n"
"    __shared__ int          sm_uniq_ids[64];\n"
"    __shared__ int          sm_counts[64];\n"
"    __shared__ int          sm_offsets[65];\n"
"    __shared__ unsigned char sm_tmask[64];\n"
"    __shared__ int          sm_n_unique;\n"
"\n"
"    if (tid < 16) sm_mask[tid] = 0u;\n"
"    if (tid < 64) sm_rids[tid] = -1;\n"
"    __syncthreads();\n"
"\n"
"    /* Phase 1: Populate 512-bit active-expert bitmask (16 x uint32_t) in shared memory. */\n"
"    if (tid < total) {\n"
"        int eid = route_ids.data[tid];\n"
"        sm_rids[tid] = eid;\n"
"        if (eid >= 0 && eid < (int)num_experts && eid < 512) {\n"
"            atomicOr(&sm_mask[eid >> 5], 1u << (eid & 31));\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    /* Phase 2: Warp-ballot compaction over all 16 x 32 = 512 bits (2 passes x 8 warps). */\n"
"    for (int pass = 0; pass < 2; pass++) {\n"
"        int widx = pass * 8 + warp;\n"
"        unsigned int wbits = sm_mask[widx];\n"
"        int is_act = ((wbits >> lane) & 1u) ? 1 : 0;\n"
"        unsigned int bmask = __ballot_sync(0xffffffffu, is_act);\n"
"        if (lane == 0) sm_word_cnt[widx] = __popc(bmask);\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    if (warp == 0 && lane == 0) {\n"
"        int acc = 0;\n"
"        for (int w = 0; w < 16; w++) {\n"
"            sm_word_off[w] = acc;\n"
"            acc += sm_word_cnt[w];\n"
"        }\n"
"        sm_n_unique = acc;\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    for (int pass = 0; pass < 2; pass++) {\n"
"        int widx = pass * 8 + warp;\n"
"        unsigned int wbits = sm_mask[widx];\n"
"        int is_act = ((wbits >> lane) & 1u) ? 1 : 0;\n"
"        unsigned int bmask = __ballot_sync(0xffffffffu, is_act);\n"
"        if (is_act) {\n"
"            unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);\n"
"            int u = sm_word_off[widx] + __popc(bmask & lower_mask);\n"
"            if (u < 64) sm_uniq_ids[u] = widx * 32 + lane;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    const int n_uniq = sm_n_unique;\n"
"\n"
"    /* Phase 3: Per-unique-expert warp-ballot scan across all <= 64 slots to count & build token masks. */\n"
"    for (int u = warp; u < n_uniq; u += 8) {\n"
"        int eid = sm_uniq_ids[u];\n"
"        int m0_hit = (lane < total && sm_rids[lane] == eid) ? 1 : 0;\n"
"        int m1_hit = ((lane + 32) < total && sm_rids[lane + 32] == eid) ? 1 : 0;\n"
"        unsigned int b0 = __ballot_sync(0xffffffffu, m0_hit);\n"
"        unsigned int b1 = __ballot_sync(0xffffffffu, m1_hit);\n"
"        if (lane == 0) {\n"
"            int cnt = __popc(b0) + __popc(b1);\n"
"            sm_counts[u] = cnt;\n"
"            unsigned int tm = 0u;\n"
"            unsigned int tmp = b0;\n"
"            while (tmp) {\n"
"                int s = __ffs((int)tmp) - 1;\n"
"                tm |= (1u << (s / (int)top_k));\n"
"                tmp &= tmp - 1u;\n"
"            }\n"
"            tmp = b1;\n"
"            while (tmp) {\n"
"                int s = 32 + (__ffs((int)tmp) - 1);\n"
"                tm |= (1u << (s / (int)top_k));\n"
"                tmp &= tmp - 1u;\n"
"            }\n"
"            sm_tmask[u] = (unsigned char)tm;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    if (warp == 0 && lane == 0) {\n"
"        int cur = 0;\n"
"        int mfo = 0;\n"
"        for (int u = 0; u < n_uniq; u++) {\n"
"            sm_offsets[u] = cur;\n"
"            int c = sm_counts[u];\n"
"            cur += c;\n"
"            if (c > mfo) mfo = c;\n"
"        }\n"
"        sm_offsets[n_uniq] = cur;\n"
"        plan_meta.data[0] = n_uniq;\n"
"        plan_meta.data[1] = mfo;\n"
"        plan_meta.data[2] = (int)n_tokens;\n"
"        plan_meta.data[3] = (int)top_k;\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    /* Phase 4: Populate CSR gather_tok / scatter_slot in exact ascending (eid, tok, k) order. */\n"
"    for (int u = warp; u < n_uniq; u += 8) {\n"
"        int eid = sm_uniq_ids[u];\n"
"        int base_off = sm_offsets[u];\n"
"        int m0_hit = (lane < total && sm_rids[lane] == eid) ? 1 : 0;\n"
"        int m1_hit = ((lane + 32) < total && sm_rids[lane + 32] == eid) ? 1 : 0;\n"
"        unsigned int b0 = __ballot_sync(0xffffffffu, m0_hit);\n"
"        unsigned int b1 = __ballot_sync(0xffffffffu, m1_hit);\n"
"        unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);\n"
"        int c0 = __popc(b0);\n"
"        if (m0_hit) {\n"
"            int idx = base_off + __popc(b0 & lower_mask);\n"
"            gather_tok.data[idx]   = lane / (int)top_k;\n"
"            scatter_slot.data[idx] = lane;\n"
"        }\n"
"        if (m1_hit) {\n"
"            int idx = base_off + c0 + __popc(b1 & lower_mask);\n"
"            int s = lane + 32;\n"
"            gather_tok.data[idx]   = s / (int)top_k;\n"
"            scatter_slot.data[idx] = s;\n"
"        }\n"
"    }\n"
"\n"
"    if (tid < 16) expert_mask.data[tid] = sm_mask[tid];\n"
"    if (tid < n_uniq) {\n"
"        unique_ids.data[tid] = sm_uniq_ids[tid];\n"
"        counts.data[tid]     = sm_counts[tid];\n"
"        tok_mask.data[tid]   = sm_tmask[tid];\n"
"    }\n"
"    if (tid <= n_uniq) {\n"
"        offsets.data[tid] = sm_offsets[tid];\n"
"    }\n"
"}\n"
"\n"
"/* Kernel 2: High-occupancy Warp-Ballot Deduplicated FP8 MoE Gate+Up+SwiGLU (loads each unique expert ONCE!).\n"
"   Uses __launch_bounds__(128, 4), shared gtok/sslot (0 pointer registers!), and specialized cnt==1 / cnt<=4 / cnt<=8 paths. */\n"
"#define PS_ACC4_GU(ag, au, xbase, ko) do { \\\n"
"    const float4 xv = *reinterpret_cast<const float4 *>((xbase) + (ko)); \\\n"
"    (ag) += g0 * xv.x + g1 * xv.y + g2 * xv.z + g3 * xv.w; \\\n"
"    (au) += u0 * xv.x + u1 * xv.y + u2 * xv.z + u3 * xv.w; \\\n"
"} while (0)\n"
"\n"
"__global__ void __launch_bounds__(128, 8) ps_wb_moe_gu_dedup(\n"
"    long long n_items,\n"
"    long long n_embd,\n"
"    long long n_ff_exp,\n"
"    PsViewS32 plan_meta,\n"
"    PsViewS32 unique_ids,\n"
"    PsViewS32 offsets,\n"
"    PsViewS32 gather_tok,\n"
"    PsViewS32 scatter_slot,\n"
"    PsViewU8  w_gate_fp8,\n"
"    PsViewF32 s_gate,\n"
"    PsViewU8  w_up_fp8,\n"
"    PsViewF32 s_up,\n"
"    PsViewF32 x_in,\n"
"    PsViewF32 slot_hid)\n"
"{\n"
"    (void)n_items;\n"
"    const int row_tiles = (int)(n_ff_exp >> 2);\n"
"    const int u = (int)blockIdx.x / row_tiles;\n"
"    const int n_uniq = plan_meta.data[0];\n"
"    if (u >= n_uniq) return;\n"
"\n"
"    const int tid  = (int)threadIdx.x;\n"
"    const int warp = tid >> 5;\n"
"    const int lane = tid & 31;\n"
"    const int row  = ((int)blockIdx.x % row_tiles) * 4 + warp;\n"
"    if (row >= (int)n_ff_exp) return;\n"
"\n"
"    const int eid = unique_ids.data[u];\n"
"    const int lo  = offsets.data[u];\n"
"    const int cnt = offsets.data[u + 1] - lo;\n"
"    const long long row_idx = (long long)eid * n_ff_exp + (long long)row;\n"
"    const unsigned char *wg = w_gate_fp8.data + row_idx * n_embd;\n"
"    const unsigned char *wu = w_up_fp8.data   + row_idx * n_embd;\n"
"    const float         *sg = s_gate.data     + row_idx * (n_embd >> 7);\n"
"    const float         *su = s_up.data       + row_idx * (n_embd >> 7);\n"
"    const float         *xb = x_in.data;\n"
"\n"
"    if (cnt == 1) {\n"
"        const float *xp = xb + (long long)gather_tok.data[lo] * n_embd;\n"
"        float ag0 = 0.0f, au0 = 0.0f;\n"
"        const unsigned int *wg32 = reinterpret_cast<const unsigned int *>(wg);\n"
"        const unsigned int *wu32 = reinterpret_cast<const unsigned int *>(wu);\n"
"        for (int k0 = lane * 4; k0 < (int)n_embd; k0 += 128) {\n"
"            const unsigned int gq = wg32[k0 >> 2];\n"
"            const unsigned int uq = wu32[k0 >> 2];\n"
"            const float scg = sg[k0 >> 7];\n"
"            const float scu = su[k0 >> 7];\n"
"            float g0, g1, g2, g3, u0, u1, u2, u3;\n"
"            ps_decode_e4m3x4(gq, scg, g0, g1, g2, g3);\n"
"            ps_decode_e4m3x4(uq, scu, u0, u1, u2, u3);\n"
"            PS_ACC4_GU(ag0, au0, xp, k0);\n"
"        }\n"
"        for (int off = 16; off > 0; off >>= 1) {\n"
"            ag0 += __shfl_down_sync(0xffffffffu, ag0, off);\n"
"            au0 += __shfl_down_sync(0xffffffffu, au0, off);\n"
"        }\n"
"        if (lane == 0) {\n"
"            float silu = ag0 / (1.0f + expf(-ag0));\n"
"            slot_hid.data[(long long)scatter_slot.data[lo] * n_ff_exp + (long long)row] = silu * au0;\n"
"        }\n"
"        return;\n"
"    }\n"
"\n"
"    /* Single HBM read of W_gate + W_up across ALL cnt <= 8 tokens (128B-coalesced u32 loads, 0 spills!). */\n"
"    const int o0 = gather_tok.data[lo + 0] * (int)n_embd;\n"
"    const int o1 = (cnt > 1) ? (gather_tok.data[lo + 1] * (int)n_embd) : o0;\n"
"    const int o2 = (cnt > 2) ? (gather_tok.data[lo + 2] * (int)n_embd) : o0;\n"
"    const int o3 = (cnt > 3) ? (gather_tok.data[lo + 3] * (int)n_embd) : o0;\n"
"    const int o4 = (cnt > 4) ? (gather_tok.data[lo + 4] * (int)n_embd) : o0;\n"
"    const int o5 = (cnt > 5) ? (gather_tok.data[lo + 5] * (int)n_embd) : o0;\n"
"    const int o6 = (cnt > 6) ? (gather_tok.data[lo + 6] * (int)n_embd) : o0;\n"
"    const int o7 = (cnt > 7) ? (gather_tok.data[lo + 7] * (int)n_embd) : o0;\n"
"    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;\n"
"    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;\n"
"    const unsigned int *wg32 = reinterpret_cast<const unsigned int *>(wg);\n"
"    const unsigned int *wu32 = reinterpret_cast<const unsigned int *>(wu);\n"
"    for (int k0 = lane * 4; k0 < (int)n_embd; k0 += 128) {\n"
"        const unsigned int gq = wg32[k0 >> 2];\n"
"        const unsigned int uq = wu32[k0 >> 2];\n"
"        const float scg = sg[k0 >> 7];\n"
"        const float scu = su[k0 >> 7];\n"
"        float g0, g1, g2, g3, u0, u1, u2, u3;\n"
"        ps_decode_e4m3x4(gq, scg, g0, g1, g2, g3);\n"
"        ps_decode_e4m3x4(uq, scu, u0, u1, u2, u3);\n"
"        PS_ACC4_GU(ag0, au0, xb, o0 + k0);\n"
"        if (cnt > 1) PS_ACC4_GU(ag1, au1, xb, o1 + k0);\n"
"        if (cnt > 2) PS_ACC4_GU(ag2, au2, xb, o2 + k0);\n"
"        if (cnt > 3) PS_ACC4_GU(ag3, au3, xb, o3 + k0);\n"
"        if (cnt > 4) PS_ACC4_GU(ag4, au4, xb, o4 + k0);\n"
"        if (cnt > 5) PS_ACC4_GU(ag5, au5, xb, o5 + k0);\n"
"        if (cnt > 6) PS_ACC4_GU(ag6, au6, xb, o6 + k0);\n"
"        if (cnt > 7) PS_ACC4_GU(ag7, au7, xb, o7 + k0);\n"
"    }\n"
"#define PS_RED8_GU(idx, ag, au) do { \\\n"
"    if (cnt > (idx)) { \\\n"
"        float gs = (ag), us = (au); \\\n"
"        for (int off = 16; off > 0; off >>= 1) { \\\n"
"            gs += __shfl_down_sync(0xffffffffu, gs, off); \\\n"
"            us += __shfl_down_sync(0xffffffffu, us, off); \\\n"
"        } \\\n"
"        if (lane == 0) { \\\n"
"            float silu = gs / (1.0f + expf(-gs)); \\\n"
"            slot_hid.data[(long long)scatter_slot.data[lo + (idx)] * n_ff_exp + (long long)row] = silu * us; \\\n"
"        } \\\n"
"    } \\\n"
"} while (0)\n"
"    PS_RED8_GU(0, ag0, au0); PS_RED8_GU(1, ag1, au1); PS_RED8_GU(2, ag2, au2); PS_RED8_GU(3, ag3, au3);\n"
"    PS_RED8_GU(4, ag4, au4); PS_RED8_GU(5, ag5, au5); PS_RED8_GU(6, ag6, au6); PS_RED8_GU(7, ag7, au7);\n"
"#undef PS_RED8_GU\n"
"#undef PS_ACC4_GU\n"
"}\n"
"\n"
"/* Kernel 3: High-occupancy Warp-Ballot Deduplicated FP8 MoE Down Projection (loads each unique expert ONCE!). */\n"
"#define PS_ACC4_DN(a, hbase, ko) do { \\\n"
"    const float4 hv = *reinterpret_cast<const float4 *>((hbase) + (ko)); \\\n"
"    (a) += d0 * hv.x + d1 * hv.y + d2 * hv.z + d3 * hv.w; \\\n"
"} while (0)\n"
"\n"
"__global__ void __launch_bounds__(128, 8) ps_wb_moe_dn_dedup(\n"
"    long long n_items,\n"
"    long long n_embd,\n"
"    long long n_ff_exp,\n"
"    PsViewS32 plan_meta,\n"
"    PsViewS32 unique_ids,\n"
"    PsViewS32 offsets,\n"
"    PsViewS32 scatter_slot,\n"
"    PsViewU8  w_down_fp8,\n"
"    PsViewF32 s_down,\n"
"    PsViewF32 slot_hid,\n"
"    PsViewF32 slot_out)\n"
"{\n"
"    (void)n_items;\n"
"    const int row_tiles = (int)(n_embd >> 2);\n"
"    const int u = (int)blockIdx.x / row_tiles;\n"
"    const int n_uniq = plan_meta.data[0];\n"
"    if (u >= n_uniq) return;\n"
"\n"
"    const int tid  = (int)threadIdx.x;\n"
"    const int warp = tid >> 5;\n"
"    const int lane = tid & 31;\n"
"    const int row  = ((int)blockIdx.x % row_tiles) * 4 + warp;\n"
"    if (row >= (int)n_embd) return;\n"
"\n"
"    const int eid = unique_ids.data[u];\n"
"    const int lo  = offsets.data[u];\n"
"    const int cnt = offsets.data[u + 1] - lo;\n"
"    const long long row_idx = (long long)eid * n_embd + (long long)row;\n"
"    const unsigned char *wd = w_down_fp8.data + row_idx * n_ff_exp;\n"
"    const float         *sd = s_down.data     + row_idx * (n_ff_exp >> 7);\n"
"    const float         *hb = slot_hid.data;\n"
"\n"
"    if (cnt == 1) {\n"
"        const int s0 = scatter_slot.data[lo];\n"
"        const float *hp = hb + (long long)s0 * n_ff_exp;\n"
"        float a0 = 0.0f;\n"
"        const unsigned int *wd32 = reinterpret_cast<const unsigned int *>(wd);\n"
"        for (int k0 = lane * 4; k0 < (int)n_ff_exp; k0 += 128) {\n"
"            const unsigned int dq = wd32[k0 >> 2];\n"
"            const float scd = sd[k0 >> 7];\n"
"            float d0, d1, d2, d3;\n"
"            ps_decode_e4m3x4(dq, scd, d0, d1, d2, d3);\n"
"            PS_ACC4_DN(a0, hp, k0);\n"
"        }\n"
"        for (int off = 16; off > 0; off >>= 1) a0 += __shfl_down_sync(0xffffffffu, a0, off);\n"
"        if (lane == 0) slot_out.data[(long long)s0 * n_embd + (long long)row] = a0;\n"
"        return;\n"
"    }\n"
"\n"
"    const int s0 = scatter_slot.data[lo + 0];\n"
"    const int s1 = (cnt > 1) ? scatter_slot.data[lo + 1] : s0;\n"
"    const int s2 = (cnt > 2) ? scatter_slot.data[lo + 2] : s0;\n"
"    const int s3 = (cnt > 3) ? scatter_slot.data[lo + 3] : s0;\n"
"    const int s4 = (cnt > 4) ? scatter_slot.data[lo + 4] : s0;\n"
"    const int s5 = (cnt > 5) ? scatter_slot.data[lo + 5] : s0;\n"
"    const int s6 = (cnt > 6) ? scatter_slot.data[lo + 6] : s0;\n"
"    const int s7 = (cnt > 7) ? scatter_slot.data[lo + 7] : s0;\n"
"    const int f = (int)n_ff_exp;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
"    const unsigned int *wd32 = reinterpret_cast<const unsigned int *>(wd);\n"
"    for (int k0 = lane * 4; k0 < f; k0 += 128) {\n"
"        const unsigned int dq = wd32[k0 >> 2];\n"
"        const float scd = sd[k0 >> 7];\n"
"        float d0, d1, d2, d3;\n"
"        ps_decode_e4m3x4(dq, scd, d0, d1, d2, d3);\n"
"        PS_ACC4_DN(a0, hb, s0 * f + k0);\n"
"        if (cnt > 1) PS_ACC4_DN(a1, hb, s1 * f + k0);\n"
"        if (cnt > 2) PS_ACC4_DN(a2, hb, s2 * f + k0);\n"
"        if (cnt > 3) PS_ACC4_DN(a3, hb, s3 * f + k0);\n"
"        if (cnt > 4) PS_ACC4_DN(a4, hb, s4 * f + k0);\n"
"        if (cnt > 5) PS_ACC4_DN(a5, hb, s5 * f + k0);\n"
"        if (cnt > 6) PS_ACC4_DN(a6, hb, s6 * f + k0);\n"
"        if (cnt > 7) PS_ACC4_DN(a7, hb, s7 * f + k0);\n"
"    }\n"
"#define PS_RED8_DN(idx, av, sc_id) do { \\\n"
"    if (cnt > (idx)) { \\\n"
"        float sum = (av); \\\n"
"        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off); \\\n"
"        if (lane == 0) slot_out.data[(long long)(sc_id) * n_embd + (long long)row] = sum; \\\n"
"    } \\\n"
"} while (0)\n"
"    PS_RED8_DN(0, a0, s0); PS_RED8_DN(1, a1, s1); PS_RED8_DN(2, a2, s2); PS_RED8_DN(3, a3, s3);\n"
"    PS_RED8_DN(4, a4, s4); PS_RED8_DN(5, a5, s5); PS_RED8_DN(6, a6, s6); PS_RED8_DN(7, a7, s7);\n"
"#undef PS_RED8_DN\n"
"#undef PS_ACC4_DN\n"
"}\n"
"\n"
"/* Kernel 4: Un-deduplicated reference Gate+Up+SwiGLU (loads expert weights independently per slot!).\n"
"   Uses identical lane/warp arithmetic order as ps_wb_moe_gu_dedup -> 0-ULP bit-exact output! */\n"
"__global__ void ps_wb_moe_gu_undedup(\n"
"    long long n_items,\n"
"    long long n_tokens,\n"
"    long long top_k,\n"
"    long long n_embd,\n"
"    long long n_ff_exp,\n"
"    PsViewS32 route_ids,\n"
"    PsViewU8  w_gate_fp8,\n"
"    PsViewF32 s_gate,\n"
"    PsViewU8  w_up_fp8,\n"
"    PsViewF32 s_up,\n"
"    PsViewF32 x_in,\n"
"    PsViewF32 slot_hid)\n"
"{\n"
"    (void)n_items;\n"
"    const int row_tiles = (int)(n_ff_exp >> 2);\n"
"    const int slot = (int)blockIdx.x / row_tiles;\n"
"    if (slot >= (int)(n_tokens * top_k)) return;\n"
"\n"
"    const int tid  = (int)threadIdx.x;\n"
"    const int warp = tid >> 5;\n"
"    const int lane = tid & 31;\n"
"    const int row  = ((int)blockIdx.x % row_tiles) * 4 + warp;\n"
"    if (row >= (int)n_ff_exp) return;\n"
"\n"
"    const int eid = route_ids.data[slot];\n"
"    const int tok = slot / (int)top_k;\n"
"    float acc_g = 0.0f, acc_u = 0.0f;\n"
"    const long long row_idx = (long long)eid * n_ff_exp + (long long)row;\n"
"    const unsigned char *wg = w_gate_fp8.data + row_idx * n_embd;\n"
"    const unsigned char *wu = w_up_fp8.data   + row_idx * n_embd;\n"
"    const float         *sg = s_gate.data     + row_idx * (n_embd >> 7);\n"
"    const float         *su = s_up.data       + row_idx * (n_embd >> 7);\n"
"    const float         *xb = x_in.data       + (long long)tok * n_embd;\n"
"\n"
"    const unsigned int *wg32 = reinterpret_cast<const unsigned int *>(wg);\n"
"    const unsigned int *wu32 = reinterpret_cast<const unsigned int *>(wu);\n"
"    for (int k0 = lane * 4; k0 < (int)n_embd; k0 += 128) {\n"
"        const unsigned int gq = wg32[k0 >> 2];\n"
"        const unsigned int uq = wu32[k0 >> 2];\n"
"        const float scg = sg[k0 >> 7];\n"
"        const float scu = su[k0 >> 7];\n"
"        float g0, g1, g2, g3, u0, u1, u2, u3;\n"
"        ps_decode_e4m3x4(gq, scg, g0, g1, g2, g3);\n"
"        ps_decode_e4m3x4(uq, scu, u0, u1, u2, u3);\n"
"        const float4 xv = *reinterpret_cast<const float4 *>(xb + k0);\n"
"        acc_g += g0 * xv.x + g1 * xv.y + g2 * xv.z + g3 * xv.w;\n"
"        acc_u += u0 * xv.x + u1 * xv.y + u2 * xv.z + u3 * xv.w;\n"
"    }\n"
"    #pragma unroll\n"
"    for (int off = 16; off > 0; off >>= 1) {\n"
"        acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);\n"
"        acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);\n"
"    }\n"
"    if (lane == 0) {\n"
"        float silu = acc_g / (1.0f + expf(-acc_g));\n"
"        slot_hid.data[(long long)slot * n_ff_exp + (long long)row] = silu * acc_u;\n"
"    }\n"
"}\n"
"\n"
"/* Kernel 5: Un-deduplicated reference Down Projection. */\n"
"__global__ void ps_wb_moe_dn_undedup(\n"
"    long long n_items,\n"
"    long long n_tokens,\n"
"    long long top_k,\n"
"    long long n_embd,\n"
"    long long n_ff_exp,\n"
"    PsViewS32 route_ids,\n"
"    PsViewU8  w_down_fp8,\n"
"    PsViewF32 s_down,\n"
"    PsViewF32 slot_hid,\n"
"    PsViewF32 slot_out)\n"
"{\n"
"    (void)n_items;\n"
"    const int row_tiles = (int)(n_embd >> 2);\n"
"    const int slot = (int)blockIdx.x / row_tiles;\n"
"    if (slot >= (int)(n_tokens * top_k)) return;\n"
"\n"
"    const int tid  = (int)threadIdx.x;\n"
"    const int warp = tid >> 5;\n"
"    const int lane = tid & 31;\n"
"    const int row  = ((int)blockIdx.x % row_tiles) * 4 + warp;\n"
"    if (row >= (int)n_embd) return;\n"
"\n"
"    const int eid = route_ids.data[slot];\n"
"    float acc = 0.0f;\n"
"    const long long row_idx = (long long)eid * n_embd + (long long)row;\n"
"    const unsigned char *wd = w_down_fp8.data + row_idx * n_ff_exp;\n"
"    const float         *sd = s_down.data     + row_idx * (n_ff_exp >> 7);\n"
"    const float         *hb = slot_hid.data   + (long long)slot * n_ff_exp;\n"
"\n"
"    const unsigned int *wd32 = reinterpret_cast<const unsigned int *>(wd);\n"
"    for (int k0 = lane * 4; k0 < (int)n_ff_exp; k0 += 128) {\n"
"        const unsigned int dq = wd32[k0 >> 2];\n"
"        const float scd = sd[k0 >> 7];\n"
"        float d0, d1, d2, d3;\n"
"        ps_decode_e4m3x4(dq, scd, d0, d1, d2, d3);\n"
"        const float4 hv = *reinterpret_cast<const float4 *>(hb + k0);\n"
"        acc += d0 * hv.x + d1 * hv.y + d2 * hv.z + d3 * hv.w;\n"
"    }\n"
"    #pragma unroll\n"
"    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
"    if (lane == 0) slot_out.data[(long long)slot * n_embd + (long long)row] = acc;\n"
"}\n"
"\n"
"/* Kernel 6: Canonical slot-order weighted combine across k = 0..top_k-1 (guarantees 0-ULP parity). */\n"
"__global__ void ps_wb_moe_combine(\n"
"    long long n_items,\n"
"    long long n_tokens,\n"
"    long long top_k,\n"
"    long long n_embd,\n"
"    PsViewF32 route_wts,\n"
"    PsViewF32 slot_out,\n"
"    PsViewF32 y_out)\n"
"{\n"
"    (void)n_items;\n"
"    const int d_tiles = (int)((n_embd + 255) >> 8);\n"
"    const int tok = (int)blockIdx.x / d_tiles;\n"
"    const int d   = ((int)blockIdx.x % d_tiles) * 256 + (int)threadIdx.x;\n"
"    if (tok >= (int)n_tokens || d >= (int)n_embd) return;\n"
"    float acc = 0.0f;\n"
"    const int base = tok * (int)top_k;\n"
"    for (int k = 0; k < (int)top_k; k++) {\n"
"        acc += route_wts.data[base + k] * slot_out.data[(long long)(base + k) * n_embd + (long long)d];\n"
"    }\n"
"    y_out.data[(long long)tok * n_embd + (long long)d] = acc;\n"
"}\n"
"} /* extern C */\n";

int psionic_moe_dedup_gpu_init(PsionicMoeDedupGpu *ctx,
                               int max_experts,
                               int n_embd,
                               int n_ff_exp,
                               char *err,
                               size_t err_bytes) {
    if (!ctx || max_experts < 1 || max_experts > PS_DFLASH2_MOE_MAX_EXPERTS ||
        (n_embd & 127) != 0 || (n_ff_exp & 127) != 0 || n_embd < 128 || n_ff_exp < 128) {
        ps_df2_set_err(err, err_bytes, "psionic_moe_dedup_gpu_init: invalid dimensions");
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->max_experts = max_experts;
    ctx->n_embd      = n_embd;
    ctx->n_ff_exp    = n_ff_exp;

    PcDeviceInfo info;
    if (pc_open(&info) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "pc_open failed: %s", pc_log());
        return -1;
    }
    double compile_sec = 0.0;
    if (pc_compile(ps_dflash2_wb_moe_cu_src, strlen(ps_dflash2_wb_moe_cu_src),
                   "ps_dflash2_wb_moe", &ctx->mod, &compile_sec) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "pc_compile warp-ballot MoE failed: %s", pc_log());
        return -1;
    }

    if (pc_kernel(ctx->mod, "ps_wb_moe_dedup_512",  &ctx->k_dedup_512) != PC_OK ||
        pc_kernel(ctx->mod, "ps_wb_moe_gu_dedup",   &ctx->k_gu_dedup) != PC_OK ||
        pc_kernel(ctx->mod, "ps_wb_moe_dn_dedup",   &ctx->k_dn_dedup) != PC_OK ||
        pc_kernel(ctx->mod, "ps_wb_moe_gu_undedup", &ctx->k_gu_undedup) != PC_OK ||
        pc_kernel(ctx->mod, "ps_wb_moe_dn_undedup", &ctx->k_dn_undedup) != PC_OK ||
        pc_kernel(ctx->mod, "ps_wb_moe_combine",    &ctx->k_combine) != PC_OK ||
        pc_stream(&ctx->stream) != PC_OK ||
        pc_event(&ctx->ev_start) != PC_OK ||
        pc_event(&ctx->ev_stop) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "failed to load warp-ballot CUDA kernels/stream: %s", pc_log());
        psionic_moe_dedup_gpu_free(ctx);
        return -1;
    }

    const size_t e = (size_t)max_experts;
    const size_t H = (size_t)n_embd;
    const size_t F = (size_t)n_ff_exp;
    const size_t wg_bytes = e * F * H;
    const size_t sg_bytes = e * F * (H / 128u) * sizeof(float);
    const size_t wd_bytes = e * H * F;
    const size_t sd_bytes = e * H * (F / 128u) * sizeof(float);

    if (pc_alloc(64u * sizeof(int32_t), &ctx->d_route_ids) != PC_OK ||
        pc_alloc(64u * sizeof(float),   &ctx->d_route_wts) != PC_OK ||
        pc_alloc(4u  * sizeof(int32_t), &ctx->d_plan_meta) != PC_OK ||
        pc_alloc(16u * sizeof(uint32_t),&ctx->d_expert_mask) != PC_OK ||
        pc_alloc(64u * sizeof(int32_t), &ctx->d_unique_ids) != PC_OK ||
        pc_alloc(65u * sizeof(int32_t), &ctx->d_offsets) != PC_OK ||
        pc_alloc(64u * sizeof(int32_t), &ctx->d_counts) != PC_OK ||
        pc_alloc(64u * sizeof(uint8_t), &ctx->d_tok_mask) != PC_OK ||
        pc_alloc(64u * sizeof(int32_t), &ctx->d_gather_tok) != PC_OK ||
        pc_alloc(64u * sizeof(int32_t), &ctx->d_scatter_slot) != PC_OK ||
        pc_alloc(8u * H * sizeof(float),&ctx->d_x_in) != PC_OK ||
        pc_alloc(wg_bytes, &ctx->d_w_gate_fp8) != PC_OK ||
        pc_alloc(sg_bytes, &ctx->d_s_gate) != PC_OK ||
        pc_alloc(wg_bytes, &ctx->d_w_up_fp8) != PC_OK ||
        pc_alloc(sg_bytes, &ctx->d_s_up) != PC_OK ||
        pc_alloc(wd_bytes, &ctx->d_w_down_fp8) != PC_OK ||
        pc_alloc(sd_bytes, &ctx->d_s_down) != PC_OK ||
        pc_alloc(64u * F * sizeof(float), &ctx->d_slot_hid) != PC_OK ||
        pc_alloc(64u * H * sizeof(float), &ctx->d_slot_out) != PC_OK ||
        pc_alloc(8u * H * sizeof(float),  &ctx->d_y_dedup) != PC_OK ||
        pc_alloc(8u * H * sizeof(float),  &ctx->d_y_undedup) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "GPU alloc failed for warp-ballot MoE benchmark: %s", pc_log());
        psionic_moe_dedup_gpu_free(ctx);
        return -1;
    }

    /* Deterministic non-trivial FP8 E4M3FN weights & activations (bounded magnitudes, zero NaN/Inf). */
    size_t chunk_b = 4u * 1024u * 1024u;
    uint8_t *h_u8 = (uint8_t *)malloc(chunk_b);
    float   *h_f32 = (float *)malloc(chunk_b);
    if (!h_u8 || !h_f32) {
        free(h_u8); free(h_f32);
        ps_df2_set_err(err, err_bytes, "host staging OOM");
        psionic_moe_dedup_gpu_free(ctx);
        return -1;
    }
    /* Valid small E4M3FN encodings in +/- [0.125 .. 1.875] (exp 4..7, sign bit 0/1) */
    for (size_t i = 0; i < chunk_b; i++) {
        uint32_t h = (uint32_t)(i * 2654435761u) ^ (uint32_t)(i >> 7);
        uint32_t sign = (h & 1u) << 7;
        uint32_t exp  = (4u + ((h >> 1) & 3u)) << 3;
        uint32_t mant = (h >> 3) & 7u;
        h_u8[i] = (uint8_t)(sign | exp | mant);
    }
    /* Clean bounded uploads for gate/up/down */
    for (size_t off = 0; off < wg_bytes; off += chunk_b) {
        size_t n = (wg_bytes - off < chunk_b) ? (wg_bytes - off) : chunk_b;
        if (pc_upload(ctx->d_w_gate_fp8 + off, h_u8, n, ctx->stream) != PC_OK) { free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1; }
    }
    for (size_t i = 0; i < chunk_b; i++) h_u8[i] ^= 0x88u;
    for (size_t off = 0; off < wg_bytes; off += chunk_b) {
        size_t n = (wg_bytes - off < chunk_b) ? (wg_bytes - off) : chunk_b;
        if (pc_upload(ctx->d_w_up_fp8 + off, h_u8, n, ctx->stream) != PC_OK) { free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1; }
    }
    for (size_t i = 0; i < chunk_b; i++) h_u8[i] ^= 0x05u;
    for (size_t off = 0; off < wd_bytes; off += chunk_b) {
        size_t n = (wd_bytes - off < chunk_b) ? (wd_bytes - off) : chunk_b;
        if (pc_upload(ctx->d_w_down_fp8 + off, h_u8, n, ctx->stream) != PC_OK) { free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1; }
    }

    size_t nf = chunk_b / sizeof(float);
    for (size_t i = 0; i < nf; i++) h_f32[i] = 0.03125f + 0.0078125f * (float)(i & 7u);
    for (size_t off = 0; off < sg_bytes; off += chunk_b) {
        size_t n = (sg_bytes - off < chunk_b) ? (sg_bytes - off) : chunk_b;
        if (pc_upload(ctx->d_s_gate + off, h_f32, n, ctx->stream) != PC_OK ||
            pc_upload(ctx->d_s_up   + off, h_f32, n, ctx->stream) != PC_OK) {
            free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1;
        }
    }
    for (size_t off = 0; off < sd_bytes; off += chunk_b) {
        size_t n = (sd_bytes - off < chunk_b) ? (sd_bytes - off) : chunk_b;
        if (pc_upload(ctx->d_s_down + off, h_f32, n, ctx->stream) != PC_OK) {
            free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1;
        }
    }
    for (size_t i = 0; i < 8u * H; i++) {
        h_f32[i] = 0.0625f * (float)(((int)(i % 17u)) - 8);
    }
    if (pc_upload(ctx->d_x_in, h_f32, 8u * H * sizeof(float), ctx->stream) != PC_OK ||
        pc_sync_stream(ctx->stream) != PC_OK) {
        free(h_u8); free(h_f32); psionic_moe_dedup_gpu_free(ctx); return -1;
    }

    free(h_u8);
    free(h_f32);
    ctx->ready = 1;
    return 0;
}

void psionic_moe_dedup_gpu_free(PsionicMoeDedupGpu *ctx) {
    if (!ctx) return;
    if (ctx->d_route_ids)    pc_free(ctx->d_route_ids);
    if (ctx->d_route_wts)    pc_free(ctx->d_route_wts);
    if (ctx->d_plan_meta)    pc_free(ctx->d_plan_meta);
    if (ctx->d_expert_mask)  pc_free(ctx->d_expert_mask);
    if (ctx->d_unique_ids)   pc_free(ctx->d_unique_ids);
    if (ctx->d_offsets)      pc_free(ctx->d_offsets);
    if (ctx->d_counts)       pc_free(ctx->d_counts);
    if (ctx->d_tok_mask)     pc_free(ctx->d_tok_mask);
    if (ctx->d_gather_tok)   pc_free(ctx->d_gather_tok);
    if (ctx->d_scatter_slot) pc_free(ctx->d_scatter_slot);
    if (ctx->d_x_in)         pc_free(ctx->d_x_in);
    if (ctx->d_w_gate_fp8)   pc_free(ctx->d_w_gate_fp8);
    if (ctx->d_s_gate)       pc_free(ctx->d_s_gate);
    if (ctx->d_w_up_fp8)     pc_free(ctx->d_w_up_fp8);
    if (ctx->d_s_up)         pc_free(ctx->d_s_up);
    if (ctx->d_w_down_fp8)   pc_free(ctx->d_w_down_fp8);
    if (ctx->d_s_down)       pc_free(ctx->d_s_down);
    if (ctx->d_slot_hid)     pc_free(ctx->d_slot_hid);
    if (ctx->d_slot_out)     pc_free(ctx->d_slot_out);
    if (ctx->d_y_dedup)      pc_free(ctx->d_y_dedup);
    if (ctx->d_y_undedup)    pc_free(ctx->d_y_undedup);
    if (ctx->ev_start)       pc_destroy_event(ctx->ev_start);
    if (ctx->ev_stop)        pc_destroy_event(ctx->ev_stop);
    if (ctx->stream)         pc_destroy_stream(ctx->stream);
    if (ctx->mod)            pc_unload(ctx->mod);
    memset(ctx, 0, sizeof(*ctx));
}

static int ps_launch_dedup_plan(PsionicMoeDedupGpu *ctx, int n_tokens, int top_k, int num_experts) {
    const int64_t total = (int64_t)n_tokens * (int64_t)top_k;
    PcArg args[12] = {
        ps_a_int(n_tokens),
        ps_a_int(top_k),
        ps_a_int(num_experts),
        ps_a_view(ctx->d_route_ids,    total),
        ps_a_view(ctx->d_plan_meta,    4),
        ps_a_view(ctx->d_expert_mask,  16),
        ps_a_view(ctx->d_unique_ids,   64),
        ps_a_view(ctx->d_offsets,      65),
        ps_a_view(ctx->d_counts,       64),
        ps_a_view(ctx->d_tok_mask,     64),
        ps_a_view(ctx->d_gather_tok,   64),
        ps_a_view(ctx->d_scatter_slot, 64)
    };
    return (pc_launch_groups(ctx->k_dedup_512, 1, 256, args, 12, ctx->stream) == PC_OK) ? 0 : -1;
}

int psionic_moe_dedup_gpu_run_plan(PsionicMoeDedupGpu *ctx,
                                   int n_tokens,
                                   int top_k,
                                   int num_experts,
                                   const int32_t *h_route_ids,
                                   PsionicMoeDedupGpuPlan *out_plan,
                                   double *out_kernel_us,
                                   int *out_oracle_exact) {
    if (!ctx || !ctx->ready || !h_route_ids || !out_plan ||
        n_tokens < 1 || n_tokens > PS_DFLASH2_BLOCK_SIZE ||
        top_k < 1 || top_k > PS_DFLASH2_MOE_MAX_TOPK ||
        num_experts < 1 || num_experts > ctx->max_experts) {
        return -1;
    }
    const int total = n_tokens * top_k;
    if (pc_upload(ctx->d_route_ids, h_route_ids, (size_t)total * sizeof(int32_t), ctx->stream) != PC_OK) return -1;

    /* Warmup + timed run */
    if (ps_launch_dedup_plan(ctx, n_tokens, top_k, num_experts) != 0) return -1;
    if (pc_record(ctx->ev_start, ctx->stream) != PC_OK) return -1;
    for (int it = 0; it < 50; it++) {
        if (ps_launch_dedup_plan(ctx, n_tokens, top_k, num_experts) != 0) return -1;
    }
    if (pc_record(ctx->ev_stop, ctx->stream) != PC_OK ||
        pc_sync_stream(ctx->stream) != PC_OK) return -1;
    double sec = 0.0;
    if (pc_event_seconds(ctx->ev_start, ctx->ev_stop, &sec) == PC_OK && out_kernel_us) {
        *out_kernel_us = (sec * 1e6) / 50.0;
    }

    int32_t meta[4] = {0};
    memset(out_plan, 0, sizeof(*out_plan));
    if (pc_download(meta,                     ctx->d_plan_meta,    sizeof meta,                   ctx->stream) != PC_OK ||
        pc_download(out_plan->expert_mask,    ctx->d_expert_mask,  16u * sizeof(uint32_t),        ctx->stream) != PC_OK ||
        pc_download(out_plan->unique_expert_ids, ctx->d_unique_ids, 64u * sizeof(int32_t),        ctx->stream) != PC_OK ||
        pc_download(out_plan->expert_offsets, ctx->d_offsets,      65u * sizeof(int32_t),         ctx->stream) != PC_OK ||
        pc_download(out_plan->expert_counts,  ctx->d_counts,       64u * sizeof(int32_t),         ctx->stream) != PC_OK ||
        pc_download(out_plan->expert_tok_mask,ctx->d_tok_mask,     64u * sizeof(uint8_t),         ctx->stream) != PC_OK ||
        pc_download(out_plan->gather_tok,     ctx->d_gather_tok,   (size_t)total * sizeof(int32_t), ctx->stream) != PC_OK ||
        pc_download(out_plan->scatter_slot,   ctx->d_scatter_slot, (size_t)total * sizeof(int32_t), ctx->stream) != PC_OK ||
        pc_sync_stream(ctx->stream) != PC_OK) {
        return -1;
    }

    out_plan->n_tokens          = n_tokens;
    out_plan->top_k             = top_k;
    out_plan->num_experts       = num_experts;
    out_plan->total_assignments = total;
    out_plan->unique_experts    = meta[0];
    out_plan->max_expert_fanout = meta[1];

    /* Verify exact parity against #authority psionic/lib/qwen4/dflash.coax */
    coax_v_s32 v_rids = { (int32_t *)h_route_ids, total };
    coax_t_Q4DFlashMoeDedupPlan oracle = q4_dflash_moe_dedup_512(n_tokens, top_k, num_experts, v_rids);
    int exact = (oracle.status == 0 &&
                 oracle.unique_experts == out_plan->unique_experts &&
                 oracle.max_expert_fanout == out_plan->max_expert_fanout) ? 1 : 0;
    if (exact) {
        for (int w = 0; w < 16; w++) {
            if (oracle.expert_mask.e[w] != out_plan->expert_mask[w]) exact = 0;
        }
        for (int u = 0; u < out_plan->unique_experts; u++) {
            if (oracle.unique_expert_ids.e[u] != out_plan->unique_expert_ids[u] ||
                oracle.expert_counts.e[u]     != out_plan->expert_counts[u] ||
                oracle.expert_offsets.e[u]    != out_plan->expert_offsets[u] ||
                oracle.expert_tok_mask.e[u]   != out_plan->expert_tok_mask[u]) {
                exact = 0;
            }
        }
        if (oracle.expert_offsets.e[out_plan->unique_experts] != out_plan->expert_offsets[out_plan->unique_experts]) {
            exact = 0;
        }
        for (int s = 0; s < total; s++) {
            if (oracle.gather_tok.e[s]   != out_plan->gather_tok[s] ||
                oracle.scatter_slot.e[s] != out_plan->scatter_slot[s]) {
                exact = 0;
            }
        }
    }
    if (out_oracle_exact) *out_oracle_exact = exact;
    return 0;
}

static int ps_emit_moe_dedup_pass(PsionicMoeDedupGpu *ctx, int n_tokens, int top_k, int num_experts, int grid_slots) {
    const int64_t H = ctx->n_embd;
    const int64_t F = ctx->n_ff_exp;
    const int64_t E = ctx->max_experts;
    const int64_t total = (int64_t)n_tokens * (int64_t)top_k;
    if (ps_launch_dedup_plan(ctx, n_tokens, top_k, num_experts) != 0) return -1;

    PcArg agu[13] = {
        ps_a_int(H), ps_a_int(F),
        ps_a_view(ctx->d_plan_meta,    4),
        ps_a_view(ctx->d_unique_ids,   64),
        ps_a_view(ctx->d_offsets,      65),
        ps_a_view(ctx->d_gather_tok,   64),
        ps_a_view(ctx->d_scatter_slot, 64),
        ps_a_view(ctx->d_w_gate_fp8,   E * F * H),
        ps_a_view(ctx->d_s_gate,       E * F * (H >> 7)),
        ps_a_view(ctx->d_w_up_fp8,     E * F * H),
        ps_a_view(ctx->d_s_up,         E * F * (H >> 7)),
        ps_a_view(ctx->d_x_in,         8 * H),
        ps_a_view(ctx->d_slot_hid,     64 * F)
    };
    if (pc_launch_groups(ctx->k_gu_dedup, (int64_t)grid_slots * (F >> 2), 128, agu, 13, ctx->stream) != PC_OK) return -1;

    PcArg adn[10] = {
        ps_a_int(H), ps_a_int(F),
        ps_a_view(ctx->d_plan_meta,    4),
        ps_a_view(ctx->d_unique_ids,   64),
        ps_a_view(ctx->d_offsets,      65),
        ps_a_view(ctx->d_scatter_slot, 64),
        ps_a_view(ctx->d_w_down_fp8,   E * H * F),
        ps_a_view(ctx->d_s_down,       E * H * (F >> 7)),
        ps_a_view(ctx->d_slot_hid,     64 * F),
        ps_a_view(ctx->d_slot_out,     64 * H)
    };
    if (pc_launch_groups(ctx->k_dn_dedup, (int64_t)grid_slots * (H >> 2), 128, adn, 10, ctx->stream) != PC_OK) return -1;

    PcArg acomb[6] = {
        ps_a_int(n_tokens), ps_a_int(top_k), ps_a_int(H),
        ps_a_view(ctx->d_route_wts, total),
        ps_a_view(ctx->d_slot_out,  64 * H),
        ps_a_view(ctx->d_y_dedup,   8 * H)
    };
    if (pc_launch_groups(ctx->k_combine, (int64_t)n_tokens * ((H + 255) >> 8), 256, acomb, 6, ctx->stream) != PC_OK) return -1;
    return 0;
}

static int ps_emit_moe_undedup_pass(PsionicMoeDedupGpu *ctx, int n_tokens, int top_k) {
    const int64_t H = ctx->n_embd;
    const int64_t F = ctx->n_ff_exp;
    const int64_t E = ctx->max_experts;
    const int64_t total = (int64_t)n_tokens * (int64_t)top_k;

    PcArg agu[11] = {
        ps_a_int(n_tokens), ps_a_int(top_k), ps_a_int(H), ps_a_int(F),
        ps_a_view(ctx->d_route_ids,  total),
        ps_a_view(ctx->d_w_gate_fp8, E * F * H),
        ps_a_view(ctx->d_s_gate,     E * F * (H >> 7)),
        ps_a_view(ctx->d_w_up_fp8,   E * F * H),
        ps_a_view(ctx->d_s_up,       E * F * (H >> 7)),
        ps_a_view(ctx->d_x_in,       8 * H),
        ps_a_view(ctx->d_slot_hid,   64 * F)
    };
    if (pc_launch_groups(ctx->k_gu_undedup, total * (F >> 2), 128, agu, 11, ctx->stream) != PC_OK) return -1;

    PcArg adn[9] = {
        ps_a_int(n_tokens), ps_a_int(top_k), ps_a_int(H), ps_a_int(F),
        ps_a_view(ctx->d_route_ids,  total),
        ps_a_view(ctx->d_w_down_fp8, E * H * F),
        ps_a_view(ctx->d_s_down,     E * H * (F >> 7)),
        ps_a_view(ctx->d_slot_hid,   64 * F),
        ps_a_view(ctx->d_slot_out,   64 * H)
    };
    if (pc_launch_groups(ctx->k_dn_undedup, total * (H >> 2), 128, adn, 9, ctx->stream) != PC_OK) return -1;

    PcArg acomb[6] = {
        ps_a_int(n_tokens), ps_a_int(top_k), ps_a_int(H),
        ps_a_view(ctx->d_route_wts, total),
        ps_a_view(ctx->d_slot_out,  64 * H),
        ps_a_view(ctx->d_y_undedup, 8 * H)
    };
    if (pc_launch_groups(ctx->k_combine, (int64_t)n_tokens * ((H + 255) >> 8), 256, acomb, 6, ctx->stream) != PC_OK) return -1;
    return 0;
}

int psionic_moe_dedup_gpu_bench(PsionicMoeDedupGpu *ctx,
                                int n_tokens,
                                int top_k,
                                int num_experts,
                                const int32_t *h_route_ids,
                                const float *h_route_wts,
                                int n_warmup,
                                int n_iters,
                                PsionicMoeDedupBenchResult *out_res,
                                char *err,
                                size_t err_bytes) {
    if (!ctx || !ctx->ready || !h_route_ids || !h_route_wts || !out_res) {
        ps_df2_set_err(err, err_bytes, "psionic_moe_dedup_gpu_bench: invalid arguments");
        return -1;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (n_warmup < 2) n_warmup = 2;
    if (n_iters  < 5) n_iters  = 5;

    const int total = n_tokens * top_k;
    PsionicMoeDedupGpuPlan plan;
    double plan_us = 0.0;
    int oracle_ok = 0;
    if (psionic_moe_dedup_gpu_run_plan(ctx, n_tokens, top_k, num_experts, h_route_ids,
                                       &plan, &plan_us, &oracle_ok) != 0) {
        ps_df2_set_err(err, err_bytes, "warp-ballot plan kernel failed: %s", pc_log());
        return -1;
    }

    if (pc_upload(ctx->d_route_wts, h_route_wts, (size_t)total * sizeof(float), ctx->stream) != PC_OK ||
        pc_sync_stream(ctx->stream) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "failed uploading route_wts: %s", pc_log());
        return -1;
    }

    /* Run once each to verify 0-ULP bit-exact output equality between dedup and un-dedup */
    if (ps_emit_moe_undedup_pass(ctx, n_tokens, top_k) != 0 ||
        ps_emit_moe_dedup_pass(ctx, n_tokens, top_k, num_experts, total) != 0 ||
        pc_sync_stream(ctx->stream) != PC_OK) {
        ps_df2_set_err(err, err_bytes, "MoE parity pass failed: %s", pc_log());
        return -1;
    }

    const int out_elems = n_tokens * ctx->n_embd;
    float *h_yd = (float *)malloc((size_t)out_elems * sizeof(float));
    float *h_yu = (float *)malloc((size_t)out_elems * sizeof(float));
    if (!h_yd || !h_yu) {
        free(h_yd); free(h_yu);
        ps_df2_set_err(err, err_bytes, "OOM allocating output parity buffers");
        return -1;
    }
    if (pc_download(h_yd, ctx->d_y_dedup,   (size_t)out_elems * sizeof(float), ctx->stream) != PC_OK ||
        pc_download(h_yu, ctx->d_y_undedup, (size_t)out_elems * sizeof(float), ctx->stream) != PC_OK ||
        pc_sync_stream(ctx->stream) != PC_OK) {
        free(h_yd); free(h_yu);
        ps_df2_set_err(err, err_bytes, "failed downloading MoE outputs: %s", pc_log());
        return -1;
    }
    double max_err = 0.0;
    int bit_exact = 0;
    for (int i = 0; i < out_elems; i++) {
        double diff = fabs((double)h_yd[i] - (double)h_yu[i]);
        if (diff > max_err) max_err = diff;
        uint32_t bd = 0, bu = 0;
        memcpy(&bd, &h_yd[i], 4);
        memcpy(&bu, &h_yu[i], 4);
        if (bd == bu) bit_exact++;
    }
    free(h_yd);
    free(h_yu);

    /* Capture CUDA Graphs for T=1 baseline, T=B un-dedup, and T=B warp-ballot dedup */
    PcGraph g_t1 = NULL, g_und = NULL, g_ded = NULL;
    if (pc_capture_begin(ctx->stream) == PC_OK) {
        if (ps_emit_moe_undedup_pass(ctx, 1, top_k) == 0) pc_capture_end(ctx->stream, &g_t1);
        else { PcGraph d = NULL; pc_capture_end(ctx->stream, &d); if (d) pc_graph_free(d); }
    }
    if (pc_capture_begin(ctx->stream) == PC_OK) {
        if (ps_emit_moe_undedup_pass(ctx, n_tokens, top_k) == 0) pc_capture_end(ctx->stream, &g_und);
        else { PcGraph d = NULL; pc_capture_end(ctx->stream, &d); if (d) pc_graph_free(d); }
    }
    if (pc_capture_begin(ctx->stream) == PC_OK) {
        if (ps_emit_moe_dedup_pass(ctx, n_tokens, top_k, num_experts, plan.unique_experts) == 0) pc_capture_end(ctx->stream, &g_ded);
        else { PcGraph d = NULL; pc_capture_end(ctx->stream, &d); if (d) pc_graph_free(d); }
    }

    double t1_sec = 0.0, und_sec = 0.0, ded_sec = 0.0;
    for (int i = 0; i < n_warmup; i++) {
        if (g_t1) pc_replay(g_t1, ctx->stream); else ps_emit_moe_undedup_pass(ctx, 1, top_k);
    }
    pc_sync_stream(ctx->stream);
    pc_record(ctx->ev_start, ctx->stream);
    for (int i = 0; i < n_iters; i++) {
        if (g_t1) pc_replay(g_t1, ctx->stream); else ps_emit_moe_undedup_pass(ctx, 1, top_k);
    }
    pc_record(ctx->ev_stop, ctx->stream);
    pc_sync_stream(ctx->stream);
    pc_event_seconds(ctx->ev_start, ctx->ev_stop, &t1_sec);

    for (int i = 0; i < n_warmup; i++) {
        if (g_und) pc_replay(g_und, ctx->stream); else ps_emit_moe_undedup_pass(ctx, n_tokens, top_k);
    }
    pc_sync_stream(ctx->stream);
    pc_record(ctx->ev_start, ctx->stream);
    for (int i = 0; i < n_iters; i++) {
        if (g_und) pc_replay(g_und, ctx->stream); else ps_emit_moe_undedup_pass(ctx, n_tokens, top_k);
    }
    pc_record(ctx->ev_stop, ctx->stream);
    pc_sync_stream(ctx->stream);
    pc_event_seconds(ctx->ev_start, ctx->ev_stop, &und_sec);

    for (int i = 0; i < n_warmup; i++) {
        if (g_ded) pc_replay(g_ded, ctx->stream); else ps_emit_moe_dedup_pass(ctx, n_tokens, top_k, num_experts, plan.unique_experts);
    }
    pc_sync_stream(ctx->stream);
    pc_record(ctx->ev_start, ctx->stream);
    for (int i = 0; i < n_iters; i++) {
        if (g_ded) pc_replay(g_ded, ctx->stream); else ps_emit_moe_dedup_pass(ctx, n_tokens, top_k, num_experts, plan.unique_experts);
    }
    pc_record(ctx->ev_stop, ctx->stream);
    pc_sync_stream(ctx->stream);
    pc_event_seconds(ctx->ev_start, ctx->ev_stop, &ded_sec);

    if (g_t1)  pc_graph_free(g_t1);
    if (g_und) pc_graph_free(g_und);
    if (g_ded) pc_graph_free(g_ded);

    const double t1_us  = (t1_sec  * 1e6) / (double)n_iters;
    const double und_us = (und_sec * 1e6) / (double)n_iters;
    const double ded_us = (ded_sec * 1e6) / (double)n_iters;

    out_res->n_tokens           = n_tokens;
    out_res->top_k              = top_k;
    out_res->num_experts        = num_experts;
    out_res->total_assignments  = total;
    out_res->unique_experts     = plan.unique_experts;
    out_res->max_expert_fanout  = plan.max_expert_fanout;
    out_res->dedup_ratio        = (double)plan.unique_experts / (double)total;
    out_res->hbm_reduction_x    = (plan.unique_experts > 0) ? ((double)total / (double)plan.unique_experts) : 1.0;
    out_res->plan_kernel_us     = plan_us;
    out_res->t1_moe_us          = t1_us;
    out_res->undedup_moe_us     = und_us;
    out_res->dedup_moe_us       = ded_us;
    out_res->dedup_vs_undedup_x = (ded_us > 0.0) ? (und_us / ded_us) : 0.0;
    out_res->dedup_vs_t1_x      = (t1_us  > 0.0) ? (ded_us / t1_us)  : 0.0;
    out_res->max_abs_err        = max_err;
    out_res->exact_bit_matches  = bit_exact;
    out_res->total_out_elems    = out_elems;
    out_res->oracle_plan_exact  = oracle_ok;
    return 0;
}
