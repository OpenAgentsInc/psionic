/* Firm reason: 5 (thin CUDA host launch wrapper over Coax-generated pq-sha256-kernels.cu and pq-sha256-plan.coax; zero arithmetic or policy logic) */
#include "pq-hash-cuda.h"
#include "pq-sha256-plan.h"
#include <stdlib.h>
#include <string.h>

enum {
    PQC_FORS_TREES = 14,
    PQC_FORS_HEIGHT = 12,
    PQC_FORS_LEAVES = 4096,
    PQC_FORS_TOTAL_NODES = 114674,
    PQC_HT_LAYERS = 7,
    PQC_HT_HEIGHT = 9,
    PQC_HT_LEAVES = 512,
    PQC_HT_TOTAL_NODES = 7161,
    PQC_HT_TOTAL_CHAINS = 125440,
    PQC_TOP128_REC_WORDS = 192,
    PQC_TOP128_TOTAL_NODES = 511,
    PQC_ADRS_TREE = 2,
    PQC_ADRS_FORS_TREE = 3
};

static PcArg carg_i(int64_t v) { return (PcArg){PC_ARG_INT, v, 0.0, 0, 0}; }
static PcArg carg_u32(uint32_t v) { return (PcArg){PC_ARG_U32, (int64_t)v, 0.0, 0, 0}; }
static PcArg carg_v(PcBuffer b, int64_t word_off, int64_t word_cnt) {
    return (PcArg){PC_ARG_VIEW, 0, 0.0, b + (uint64_t)(word_off * 4), word_cnt};
}

PcStatus pq_hash_cuda_open(PqHashCudaCtx *ctx, const char *cuda_src, size_t cuda_len, PcDeviceInfo *info_out) {
    if (!ctx || !cuda_src || cuda_len == 0) return PC_ARGUMENT;
    memset(ctx, 0, sizeof(*ctx));
    PcDeviceInfo info;
    PcStatus st = pc_open(&info);
    if (st != PC_OK) return st;
    if (info_out) *info_out = info;

    double comp_s = 0.0;
    st = pc_compile(cuda_src, cuda_len, "pq-sha256-kernels", &ctx->module, &comp_s);
    if (st != PC_OK) return st;

    if ((st = pc_stream(&ctx->stream)) != PC_OK ||
        (st = pc_event(&ctx->ev_start)) != PC_OK ||
        (st = pc_event(&ctx->ev_end)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_fors_leaves", &ctx->k_fors_leaves)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_fors_secrets", &ctx->k_fors_secrets)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_wots_chains_sign", &ctx->k_wots_chains)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_wots_pk_compress", &ctx->k_wots_pk)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_merkle_level", &ctx->k_merkle_level)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_batch_wots_verify", &ctx->k_batch_wots_verify)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_batch_wots_pk_compress", &ctx->k_batch_wots_pk)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_top128_leaves", &ctx->k_top128_leaves)) != PC_OK ||
        (st = pc_kernel(ctx->module, "pqs_sha256_merkle_level", &ctx->k_sha256_merkle)) != PC_OK ||
        (st = pc_alloc(8 * 4, &ctx->d_pk_h)) != PC_OK ||
        (st = pc_alloc(4 * 4, &ctx->d_sk_seed)) != PC_OK ||
        (st = pc_alloc(14 * 4, &ctx->d_fors_idx)) != PC_OK ||
        (st = pc_alloc(70 * 4, &ctx->d_fors_descs)) != PC_OK ||
        (st = pc_alloc(56 * 4, &ctx->d_fors_secrets)) != PC_OK ||
        (st = pc_alloc((size_t)PQC_FORS_TOTAL_NODES * 16, &ctx->d_fors_nodes)) != PC_OK ||
        (st = pc_alloc(21 * 4, &ctx->d_ht_lt)) != PC_OK ||
        (st = pc_alloc(35 * 4, &ctx->d_ht_descs)) != PC_OK ||
        (st = pc_alloc((size_t)PQC_HT_TOTAL_CHAINS * 16, &ctx->d_wots_ep)) != PC_OK ||
        (st = pc_alloc((size_t)PQC_HT_TOTAL_NODES * 16, &ctx->d_ht_nodes)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 8 * 4, &ctx->d_batch_pk_h)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 4 * 4, &ctx->d_batch_adrs)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 35 * 4, &ctx->d_batch_digits)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 140 * 4, &ctx->d_batch_sigs)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 140 * 4, &ctx->d_batch_ep)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * 4 * 4, &ctx->d_batch_pks)) != PC_OK ||
        (st = pc_alloc(8 * 4, &ctx->d_top128_ctx)) != PC_OK ||
        (st = pc_alloc((size_t)PQH_CUDA_MAX_BATCH * PQC_TOP128_REC_WORDS * 4, &ctx->d_top128_recs)) != PC_OK ||
        (st = pc_alloc((size_t)PQC_TOP128_TOTAL_NODES * 8 * 4, &ctx->d_top128_nodes)) != PC_OK) {
        pq_hash_cuda_close(ctx);
        return st;
    }
    return PC_OK;
}

void pq_hash_cuda_close(PqHashCudaCtx *ctx) {
    if (!ctx) return;
    if (ctx->d_sk_seed && ctx->stream) {
        pc_fill(ctx->d_sk_seed, 0, 4, ctx->stream);
        pc_sync_stream(ctx->stream);
    }
    PcBuffer *bufs[] = {
        &ctx->d_pk_h, &ctx->d_sk_seed, &ctx->d_fors_idx, &ctx->d_fors_descs,
        &ctx->d_fors_secrets, &ctx->d_fors_nodes, &ctx->d_ht_lt, &ctx->d_ht_descs,
        &ctx->d_wots_ep, &ctx->d_ht_nodes, &ctx->d_batch_pk_h, &ctx->d_batch_adrs,
        &ctx->d_batch_digits, &ctx->d_batch_sigs, &ctx->d_batch_ep, &ctx->d_batch_pks,
        &ctx->d_top128_ctx, &ctx->d_top128_recs, &ctx->d_top128_nodes
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (*bufs[i]) { pc_free(*bufs[i]); *bufs[i] = 0; }
    }
    if (ctx->ev_start) { pc_destroy_event(ctx->ev_start); ctx->ev_start = NULL; }
    if (ctx->ev_end) { pc_destroy_event(ctx->ev_end); ctx->ev_end = NULL; }
    if (ctx->stream) { pc_destroy_stream(ctx->stream); ctx->stream = NULL; }
    if (ctx->module) { pc_unload(ctx->module); ctx->module = NULL; }
}

PcStatus pq_hash_cuda_sign_slh128s(
    PqHashCudaCtx *ctx,
    const uint8_t sk64[64],
    const uint8_t *msg,
    size_t msg_len,
    const uint8_t *ctx_bytes,
    size_t ctx_len,
    uint8_t sig_out[7856],
    double *gpu_seconds_out
) {
    if (!ctx || !sk64 || (!msg && msg_len > 0) || (!ctx_bytes && ctx_len > 0) || ctx_len > 255 || !sig_out) {
        return PC_ARGUMENT;
    }
    coax_t_SlhDsaWork *ws = calloc(1, sizeof(coax_t_SlhDsaWork));
    uint32_t *fors_nodes = malloc((size_t)PQC_FORS_TOTAL_NODES * 16);
    uint32_t *ht_nodes = malloc((size_t)PQC_HT_TOTAL_NODES * 16);
    if (!ws || !fors_nodes || !ht_nodes) {
        free(ws); free(fors_nodes); free(ht_nodes);
        return PC_MEMORY;
    }

    uint32_t pk_h[8], sk_seed[4], thl[3], fors_idx[14], fors_descs[70], ht_lt[21], ht_descs[35], ht_leaf_idx[7];
    uint8_t dummy = 0;
    _Bool ok = pqp_slh128s_sign_prepare(
        (coax_v_t_SlhDsaWork){ws, 1},
        (coax_v_u8){(uint8_t *)(uintptr_t)sk64, 64},
        (coax_v_u8){(uint8_t *)(uintptr_t)(msg ? msg : &dummy), (int64_t)msg_len},
        (coax_v_u8){(uint8_t *)(uintptr_t)(ctx_bytes ? ctx_bytes : &dummy), (int64_t)ctx_len},
        (coax_v_u8){&dummy, 0},
        (coax_v_u8){sig_out, 7856},
        (coax_v_u32){pk_h, 8},
        (coax_v_u32){sk_seed, 4},
        (coax_v_u32){thl, 3},
        (coax_v_u32){fors_idx, 14},
        (coax_v_u32){fors_descs, 70},
        (coax_v_u32){ht_lt, 21},
        (coax_v_u32){ht_descs, 35},
        (coax_v_u32){ht_leaf_idx, 7}
    );
    if (!ok) {
        memset(sk_seed, 0, sizeof(sk_seed));
        free(ws); free(fors_nodes); free(ht_nodes);
        return PC_ARGUMENT;
    }

    int64_t fors_lvl_off[PQC_FORS_HEIGHT + 1];
    int64_t cur_f_off = 0, cur_f_nodes = PQC_FORS_LEAVES;
    for (int lvl = 0; lvl <= PQC_FORS_HEIGHT; lvl++) {
        fors_lvl_off[lvl] = cur_f_off;
        cur_f_off += PQC_FORS_TREES * cur_f_nodes * 4;
        cur_f_nodes >>= 1;
    }
    int64_t ht_lvl_off[PQC_HT_HEIGHT + 1];
    int64_t cur_h_off = 0, cur_h_nodes = PQC_HT_LEAVES;
    for (int lvl = 0; lvl <= PQC_HT_HEIGHT; lvl++) {
        ht_lvl_off[lvl] = cur_h_off;
        cur_h_off += PQC_HT_LAYERS * cur_h_nodes * 4;
        cur_h_nodes >>= 1;
    }

    PcStatus st = pc_upload(ctx->d_pk_h, pk_h, sizeof(pk_h), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_sk_seed, sk_seed, sizeof(sk_seed), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_fors_idx, fors_idx, sizeof(fors_idx), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_fors_descs, fors_descs, sizeof(fors_descs), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_ht_lt, ht_lt, sizeof(ht_lt), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_ht_descs, ht_descs, sizeof(ht_descs), ctx->stream);
    memset(sk_seed, 0, sizeof(sk_seed));

    if (st == PC_OK) st = pc_record(ctx->ev_start, ctx->stream);

    PcArg a_fl[7] = {
        carg_u32(0), carg_u32(thl[0]), carg_u32(thl[1]), carg_u32(thl[2]),
        carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_sk_seed, 0, 4),
        carg_v(ctx->d_fors_nodes, fors_lvl_off[0], PQC_FORS_TREES * PQC_FORS_LEAVES * 4)
    };
    if (st == PC_OK) st = pc_launch(ctx->k_fors_leaves, PQC_FORS_TREES * PQC_FORS_LEAVES, 256, a_fl, 7, ctx->stream);

    PcArg a_fs[8] = {
        carg_u32(PQC_FORS_LEAVES), carg_u32(thl[0]), carg_u32(thl[1]), carg_u32(thl[2]),
        carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_sk_seed, 0, 4),
        carg_v(ctx->d_fors_idx, 0, 14), carg_v(ctx->d_fors_secrets, 0, 56)
    };
    if (st == PC_OK) st = pc_launch(ctx->k_fors_secrets, PQC_FORS_TREES, 32, a_fs, 8, ctx->stream);

    PcArg a_wc[5] = {
        carg_i(PQC_HT_LEAVES), carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_sk_seed, 0, 4),
        carg_v(ctx->d_ht_lt, 0, 21), carg_v(ctx->d_wots_ep, 0, (int64_t)PQC_HT_TOTAL_CHAINS * 4)
    };
    if (st == PC_OK) st = pc_launch(ctx->k_wots_chains, PQC_HT_TOTAL_CHAINS, 256, a_wc, 5, ctx->stream);

    PcArg a_wp[5] = {
        carg_i(PQC_HT_LEAVES), carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_ht_lt, 0, 21),
        carg_v(ctx->d_wots_ep, 0, (int64_t)PQC_HT_TOTAL_CHAINS * 4),
        carg_v(ctx->d_ht_nodes, ht_lvl_off[0], PQC_HT_LAYERS * PQC_HT_LEAVES * 4)
    };
    if (st == PC_OK) st = pc_launch(ctx->k_wots_pk, PQC_HT_LAYERS * PQC_HT_LEAVES, 256, a_wp, 5, ctx->stream);

    int64_t pairs = PQC_FORS_LEAVES / 2;
    for (int lvl = 1; lvl <= PQC_FORS_HEIGHT && st == PC_OK; lvl++) {
        PcArg a_fm[7] = {
            carg_i(pairs), carg_u32(PQC_ADRS_FORS_TREE), carg_u32((uint32_t)lvl),
            carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_fors_descs, 0, 70),
            carg_v(ctx->d_fors_nodes, fors_lvl_off[lvl - 1], PQC_FORS_TREES * pairs * 8),
            carg_v(ctx->d_fors_nodes, fors_lvl_off[lvl], PQC_FORS_TREES * pairs * 4)
        };
        int blk = (PQC_FORS_TREES * pairs >= 256) ? 256 : 32;
        st = pc_launch(ctx->k_merkle_level, PQC_FORS_TREES * pairs, blk, a_fm, 7, ctx->stream);
        pairs >>= 1;
    }

    pairs = PQC_HT_LEAVES / 2;
    for (int lvl = 1; lvl <= PQC_HT_HEIGHT && st == PC_OK; lvl++) {
        PcArg a_hm[7] = {
            carg_i(pairs), carg_u32(PQC_ADRS_TREE), carg_u32((uint32_t)lvl),
            carg_v(ctx->d_pk_h, 0, 8), carg_v(ctx->d_ht_descs, 0, 35),
            carg_v(ctx->d_ht_nodes, ht_lvl_off[lvl - 1], PQC_HT_LAYERS * pairs * 8),
            carg_v(ctx->d_ht_nodes, ht_lvl_off[lvl], PQC_HT_LAYERS * pairs * 4)
        };
        int blk = (PQC_HT_LAYERS * pairs >= 256) ? 256 : 32;
        st = pc_launch(ctx->k_merkle_level, PQC_HT_LAYERS * pairs, blk, a_hm, 7, ctx->stream);
        pairs >>= 1;
    }

    if (st == PC_OK) st = pc_record(ctx->ev_end, ctx->stream);
    if (st == PC_OK) st = pc_fill(ctx->d_sk_seed, 0, 4, ctx->stream);

    uint32_t fors_secrets[56];
    if (st == PC_OK) st = pc_download(fors_secrets, ctx->d_fors_secrets, sizeof(fors_secrets), ctx->stream);
    if (st == PC_OK) st = pc_download(fors_nodes, ctx->d_fors_nodes, (size_t)PQC_FORS_TOTAL_NODES * 16, ctx->stream);
    if (st == PC_OK) st = pc_download(ht_nodes, ctx->d_ht_nodes, (size_t)PQC_HT_TOTAL_NODES * 16, ctx->stream);
    if (st == PC_OK) st = pc_sync_stream(ctx->stream);
    if (st != PC_OK) { free(ws); free(fors_nodes); free(ht_nodes); return st; }

    if (gpu_seconds_out) {
        double gs = 0.0;
        if (pc_event_seconds(ctx->ev_start, ctx->ev_end, &gs) == PC_OK) *gpu_seconds_out = gs;
    }

    uint32_t fors_auth[672], ht_auth[252];
    int64_t f_npt = PQC_FORS_LEAVES;
    for (int lvl = 0; lvl < PQC_FORS_HEIGHT; lvl++) {
        if (!pqp_extract_merkle_auth(
                (coax_v_u32){fors_nodes + fors_lvl_off[lvl], PQC_FORS_TREES * f_npt * 4},
                PQC_FORS_TREES, f_npt, (coax_v_u32){fors_idx, 14}, lvl, PQC_FORS_HEIGHT,
                (coax_v_u32){fors_auth, 672})) {
            free(ws); free(fors_nodes); free(ht_nodes);
            return PC_DRIVER;
        }
        f_npt >>= 1;
    }
    int64_t h_npt = PQC_HT_LEAVES;
    for (int lvl = 0; lvl < PQC_HT_HEIGHT; lvl++) {
        if (!pqp_extract_merkle_auth(
                (coax_v_u32){ht_nodes + ht_lvl_off[lvl], PQC_HT_LAYERS * h_npt * 4},
                PQC_HT_LAYERS, h_npt, (coax_v_u32){ht_leaf_idx, 7}, lvl, PQC_HT_HEIGHT,
                (coax_v_u32){ht_auth, 252})) {
            free(ws); free(fors_nodes); free(ht_nodes);
            return PC_DRIVER;
        }
        h_npt >>= 1;
    }

    ok = pqp_slh128s_sign_finalize(
        (coax_v_t_SlhDsaWork){ws, 1},
        (coax_v_u8){(uint8_t *)(uintptr_t)sk64, 64},
        (coax_v_u32){thl, 3},
        (coax_v_u32){ht_lt, 21},
        (coax_v_u32){ht_leaf_idx, 7},
        (coax_v_u32){fors_secrets, 56},
        (coax_v_u32){fors_auth, 672},
        (coax_v_u32){fors_nodes + fors_lvl_off[PQC_FORS_HEIGHT], 56},
        (coax_v_u32){ht_auth, 252},
        (coax_v_u32){ht_nodes + ht_lvl_off[PQC_HT_HEIGHT], 28},
        (coax_v_u8){sig_out, 7856}
    );
    free(ws); free(fors_nodes); free(ht_nodes);
    return ok ? PC_OK : PC_DRIVER;
}

PcStatus pq_hash_cuda_verify_shrincs_batch(
    PqHashCudaCtx *ctx,
    int count,
    const uint8_t *pks32,
    const uint8_t *msgs32,
    const uint8_t *ctx_bytes,
    size_t ctx_len,
    const uint8_t *sigs659,
    int *valid_out,
    double *gpu_seconds_out
) {
    if (valid_out) *valid_out = 0;
    if (!ctx || count < 1 || count > PQH_CUDA_MAX_BATCH || !pks32 || !msgs32 || (!ctx_bytes && ctx_len > 0) || !sigs659 || !valid_out) {
        return PC_ARGUMENT;
    }
    uint32_t *b_pkh = malloc((size_t)count * 8 * 4);
    uint32_t *b_adrs = malloc((size_t)count * 4 * 4);
    uint32_t *b_dig = malloc((size_t)count * 35 * 4);
    uint32_t *b_sigs = malloc((size_t)count * 140 * 4);
    uint32_t *wots_pks = malloc((size_t)count * 4 * 4);
    if (!b_pkh || !b_adrs || !b_dig || !b_sigs || !wots_pks) {
        free(b_pkh); free(b_adrs); free(b_dig); free(b_sigs); free(wots_pks);
        return PC_MEMORY;
    }
    uint8_t dummy = 0;
    if (!pqp_shrincs_batch_prepare(
            count,
            (coax_v_u8){(uint8_t *)(uintptr_t)pks32, (int64_t)count * 32},
            (coax_v_u8){(uint8_t *)(uintptr_t)msgs32, (int64_t)count * 32},
            (coax_v_u8){(uint8_t *)(uintptr_t)(ctx_bytes ? ctx_bytes : &dummy), (int64_t)ctx_len},
            (coax_v_u8){(uint8_t *)(uintptr_t)sigs659, (int64_t)count * 659},
            (coax_v_u32){b_pkh, (int64_t)count * 8},
            (coax_v_u32){b_adrs, (int64_t)count * 4},
            (coax_v_u32){b_dig, (int64_t)count * 35},
            (coax_v_u32){b_sigs, (int64_t)count * 140})) {
        free(b_pkh); free(b_adrs); free(b_dig); free(b_sigs); free(wots_pks);
        return PC_OK;
    }

    PcStatus st = pc_upload(ctx->d_batch_pk_h, b_pkh, (size_t)count * 8 * 4, ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_batch_adrs, b_adrs, (size_t)count * 4 * 4, ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_batch_digits, b_dig, (size_t)count * 35 * 4, ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_batch_sigs, b_sigs, (size_t)count * 140 * 4, ctx->stream);
    if (st == PC_OK) st = pc_record(ctx->ev_start, ctx->stream);

    PcArg a_wv[5] = {
        carg_v(ctx->d_batch_pk_h, 0, (int64_t)count * 8),
        carg_v(ctx->d_batch_adrs, 0, (int64_t)count * 4),
        carg_v(ctx->d_batch_digits, 0, (int64_t)count * 35),
        carg_v(ctx->d_batch_sigs, 0, (int64_t)count * 140),
        carg_v(ctx->d_batch_ep, 0, (int64_t)count * 140)
    };
    if (st == PC_OK) st = pc_launch(ctx->k_batch_wots_verify, (int64_t)count * 35, 256, a_wv, 5, ctx->stream);

    PcArg a_wp[4] = {
        carg_v(ctx->d_batch_pk_h, 0, (int64_t)count * 8),
        carg_v(ctx->d_batch_adrs, 0, (int64_t)count * 4),
        carg_v(ctx->d_batch_ep, 0, (int64_t)count * 140),
        carg_v(ctx->d_batch_pks, 0, (int64_t)count * 4)
    };
    int blk = (count >= 64) ? 64 : 32;
    if (st == PC_OK) st = pc_launch(ctx->k_batch_wots_pk, count, blk, a_wp, 4, ctx->stream);
    if (st == PC_OK) st = pc_record(ctx->ev_end, ctx->stream);
    if (st == PC_OK) st = pc_download(wots_pks, ctx->d_batch_pks, (size_t)count * 4 * 4, ctx->stream);
    if (st == PC_OK) st = pc_sync_stream(ctx->stream);
    free(b_pkh); free(b_adrs); free(b_dig); free(b_sigs);
    if (st != PC_OK) { free(wots_pks); return st; }

    if (gpu_seconds_out) {
        double gs = 0.0;
        if (pc_event_seconds(ctx->ev_start, ctx->ev_end, &gs) == PC_OK) *gpu_seconds_out = gs;
    }

    coax_t_SlhDsaWork *ws = calloc(1, sizeof(coax_t_SlhDsaWork));
    if (!ws) { free(wots_pks); return PC_MEMORY; }
    _Bool v = pqp_shrincs_batch_finalize(
        (coax_v_t_SlhDsaWork){ws, 1},
        count,
        (coax_v_u8){(uint8_t *)(uintptr_t)pks32, (int64_t)count * 32},
        (coax_v_u8){(uint8_t *)(uintptr_t)sigs659, (int64_t)count * 659},
        (coax_v_u32){wots_pks, (int64_t)count * 4}
    );
    free(ws);
    free(wots_pks);
    *valid_out = v ? 1 : 0;
    return PC_OK;
}

PcStatus pq_hash_cuda_commit_top128(
    PqHashCudaCtx *ctx,
    int count,
    uint32_t base_pos,
    const uint8_t job_ctx32[32],
    const uint8_t *recs768,
    uint8_t root_out32[32],
    uint8_t *leaves_out32,
    double *gpu_seconds_out
) {
    if (!ctx || count < 1 || count > PQH_CUDA_MAX_BATCH || !job_ctx32 || !recs768 || !root_out32) {
        return PC_ARGUMENT;
    }
    uint32_t jctx[8];
    uint32_t *recs_be = malloc((size_t)count * PQC_TOP128_REC_WORDS * 4);
    uint32_t *pad_leaves = malloc((size_t)PQH_CUDA_MAX_BATCH * 8 * 4);
    if (!recs_be || !pad_leaves) {
        free(recs_be);
        free(pad_leaves);
        return PC_MEMORY;
    }
    int32_t ph[2] = {0, 0};
    if (!pqp_top128_commit_prepare(
            count,
            (coax_v_u8){(uint8_t *)(uintptr_t)job_ctx32, 32},
            (coax_v_u8){(uint8_t *)(uintptr_t)recs768, (int64_t)count * 768},
            (coax_v_u32){jctx, 8},
            (coax_v_u32){recs_be, (int64_t)count * PQC_TOP128_REC_WORDS},
            (coax_v_u32){pad_leaves, (int64_t)PQH_CUDA_MAX_BATCH * 8},
            (coax_v_s32){ph, 2})) {
        free(recs_be);
        free(pad_leaves);
        return PC_ARGUMENT;
    }

    int64_t pow2 = ph[0];
    int height = (int)ph[1];
    int64_t lvl_off[9];
    int64_t cur_off = 0, cur_n = pow2;
    for (int lvl = 0; lvl <= height; lvl++) {
        lvl_off[lvl] = cur_off;
        cur_off += cur_n * 8;
        cur_n >>= 1;
    }

    PcStatus st = pc_upload(ctx->d_top128_ctx, jctx, sizeof(jctx), ctx->stream);
    if (st == PC_OK) st = pc_upload(ctx->d_top128_recs, recs_be, (size_t)count * PQC_TOP128_REC_WORDS * 4, ctx->stream);
    if (st == PC_OK && pow2 > count) {
        st = pc_upload(ctx->d_top128_nodes + (uint64_t)(count * 8 * 4),
                       pad_leaves + count * 8,
                       (size_t)(pow2 - count) * 8 * 4,
                       ctx->stream);
    }
    if (st == PC_OK) st = pc_record(ctx->ev_start, ctx->stream);

    PcArg a_lf[4] = {
        carg_u32(base_pos),
        carg_v(ctx->d_top128_ctx, 0, 8),
        carg_v(ctx->d_top128_recs, 0, (int64_t)count * PQC_TOP128_REC_WORDS),
        carg_v(ctx->d_top128_nodes, 0, pow2 * 8)
    };
    int lf_blk = (count >= 64) ? 64 : 32;
    if (st == PC_OK) st = pc_launch(ctx->k_top128_leaves, count, lf_blk, a_lf, 4, ctx->stream);

    for (int lvl = 1; lvl <= height && st == PC_OK; lvl++) {
        int64_t pairs = pow2 >> lvl;
        PcArg a_mk[3] = {
            carg_u32((uint32_t)lvl),
            carg_v(ctx->d_top128_nodes, lvl_off[lvl - 1], pairs * 16),
            carg_v(ctx->d_top128_nodes, lvl_off[lvl], pairs * 8)
        };
        int mk_blk = (pairs >= 64) ? 64 : 32;
        st = pc_launch(ctx->k_sha256_merkle, pairs, mk_blk, a_mk, 3, ctx->stream);
    }

    uint32_t root_words[8] = {0};
    uint32_t *leaf_words = leaves_out32 ? malloc((size_t)count * 8 * 4) : NULL;
    if (leaves_out32 && !leaf_words) st = PC_MEMORY;
    if (st == PC_OK) st = pc_record(ctx->ev_end, ctx->stream);
    if (st == PC_OK) st = pc_download(root_words, ctx->d_top128_nodes + (uint64_t)(lvl_off[height] * 4), sizeof(root_words), ctx->stream);
    if (st == PC_OK && leaf_words) st = pc_download(leaf_words, ctx->d_top128_nodes, (size_t)count * 8 * 4, ctx->stream);
    if (st == PC_OK) st = pc_sync_stream(ctx->stream);

    free(recs_be);
    free(pad_leaves);
    if (st != PC_OK) { free(leaf_words); return st; }

    if (gpu_seconds_out) {
        double gs = 0.0;
        if (pc_event_seconds(ctx->ev_start, ctx->ev_end, &gs) == PC_OK) *gpu_seconds_out = gs;
    }
    if (!pqp_u32_be_to_bytes((coax_v_u32){root_words, 8}, (coax_v_u8){root_out32, 32}, 8)) {
        free(leaf_words);
        return PC_DRIVER;
    }
    if (leaves_out32) {
        if (!pqp_u32_be_to_bytes((coax_v_u32){leaf_words, (int64_t)count * 8},
                                 (coax_v_u8){leaves_out32, (int64_t)count * 32},
                                 (int64_t)count * 8)) {
            free(leaf_words);
            return PC_DRIVER;
        }
    }
    free(leaf_words);
    return PC_OK;
}
