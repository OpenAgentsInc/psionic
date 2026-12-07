/* Firm reason: 5 (thin Metal 4 host launch wrapper over Coax-generated pq-sha256-kernels.metal and pq-sha256-plan.coax; zero arithmetic or policy logic) */
#include "pq-hash-metal.h"
#include "pq-sha256-plan.h"
#include <stdlib.h>
#include <string.h>

enum {
    PQH_FORS_TREES = 14,
    PQH_FORS_HEIGHT = 12,
    PQH_FORS_LEAVES = 4096,
    PQH_FORS_TOTAL_NODES = 114674, /* 14 * (8192 - 1) */
    PQH_HT_LAYERS = 7,
    PQH_HT_HEIGHT = 9,
    PQH_HT_LEAVES = 512,
    PQH_HT_TOTAL_NODES = 7161,     /* 7 * (1024 - 1) */
    PQH_HT_TOTAL_CHAINS = 125440,  /* 7 * 512 * 35 */
    PQH_TOP128_REC_WORDS = 192,    /* 768 B / 4 */
    PQH_TOP128_TOTAL_NODES = 511,  /* 256 + 128 + ... + 1 */
    PQH_ADRS_TREE = 2,
    PQH_ADRS_FORS_TREE = 3
};

static PmArg arg_i(int64_t v) { return (PmArg){PM_ARG_INT, v, 0.0, NULL, 0, 0}; }
static PmArg arg_u32(uint32_t v) { return (PmArg){PM_ARG_U32, (int64_t)v, 0.0, NULL, 0, 0}; }
static PmArg arg_v(PmBuffer b, int64_t word_off, int64_t word_cnt) {
    return (PmArg){PM_ARG_VIEW, 0, 0.0, b, word_off * 4, word_cnt};
}

PmStatus pq_hash_metal_open(PqHashMetalCtx *ctx, const char *metal_src, size_t metal_len, PmDeviceInfo *info_out) {
    if (!ctx || !metal_src || metal_len == 0) return PM_ARGUMENT;
    memset(ctx, 0, sizeof(*ctx));
    PmDeviceInfo info;
    PmStatus st = pm_open(&info);
    if (st != PM_OK) return st;
    if (info_out) *info_out = info;

    double comp_s = 0.0;
    st = pm_compile(metal_src, metal_len, "pq-sha256-kernels", &ctx->module, &comp_s);
    if (st != PM_OK) return st;

    const char *names[9] = {
        "pqs_fors_leaves",
        "pqs_fors_secrets",
        "pqs_wots_chains_sign",
        "pqs_wots_pk_compress",
        "pqs_merkle_level",
        "pqs_batch_wots_verify",
        "pqs_batch_wots_pk_compress",
        "pqs_top128_leaves",
        "pqs_sha256_merkle_level"
    };
    PmKernel ks[9] = {0};
    st = pm_kernels_batch(ctx->module, names, 9, ks);
    if (st != PM_OK) { pq_hash_metal_close(ctx); return st; }
    ctx->k_fors_leaves = ks[0];
    ctx->k_fors_secrets = ks[1];
    ctx->k_wots_chains = ks[2];
    ctx->k_wots_pk = ks[3];
    ctx->k_merkle_level = ks[4];
    ctx->k_batch_wots_verify = ks[5];
    ctx->k_batch_wots_pk = ks[6];
    ctx->k_top128_leaves = ks[7];
    ctx->k_sha256_merkle = ks[8];

    if ((st = pm_alloc(8 * 4, &ctx->b_pk_h)) != PM_OK ||
        (st = pm_alloc(4 * 4, &ctx->b_sk_seed)) != PM_OK ||
        (st = pm_alloc(14 * 4, &ctx->b_fors_idx)) != PM_OK ||
        (st = pm_alloc(70 * 4, &ctx->b_fors_descs)) != PM_OK ||
        (st = pm_alloc(56 * 4, &ctx->b_fors_secrets)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_FORS_TOTAL_NODES * 16, &ctx->b_fors_nodes)) != PM_OK ||
        (st = pm_alloc(21 * 4, &ctx->b_ht_lt)) != PM_OK ||
        (st = pm_alloc(35 * 4, &ctx->b_ht_descs)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_HT_TOTAL_CHAINS * 16, &ctx->b_wots_ep)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_HT_TOTAL_NODES * 16, &ctx->b_ht_nodes)) != PM_OK ||
        (st = pm_alloc((size_t)PQH_MAX_BATCH * 8 * 4, &ctx->b_batch_pk_h)) != PM_OK ||
        (st = pm_alloc((size_t)PQH_MAX_BATCH * 4 * 4, &ctx->b_batch_adrs)) != PM_OK ||
        (st = pm_alloc((size_t)PQH_MAX_BATCH * 35 * 4, &ctx->b_batch_digits)) != PM_OK ||
        (st = pm_alloc((size_t)PQH_MAX_BATCH * 140 * 4, &ctx->b_batch_sigs)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_MAX_BATCH * 140 * 4, &ctx->b_batch_ep)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_MAX_BATCH * 4 * 4, &ctx->b_batch_pks)) != PM_OK ||
        (st = pm_alloc(8 * 4, &ctx->b_top128_ctx)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_MAX_BATCH * PQH_TOP128_REC_WORDS * 4, &ctx->b_top128_recs)) != PM_OK ||
        (st = pm_alloc_unset((size_t)PQH_TOP128_TOTAL_NODES * 8 * 4, &ctx->b_top128_nodes)) != PM_OK) {
        pq_hash_metal_close(ctx);
        return st;
    }
    pm_commit_residency();
    return PM_OK;
}

void pq_hash_metal_close(PqHashMetalCtx *ctx) {
    if (!ctx) return;
    PmBuffer *bufs[] = {
        &ctx->b_pk_h, &ctx->b_sk_seed, &ctx->b_fors_idx, &ctx->b_fors_descs,
        &ctx->b_fors_secrets, &ctx->b_fors_nodes, &ctx->b_ht_lt, &ctx->b_ht_descs,
        &ctx->b_wots_ep, &ctx->b_ht_nodes, &ctx->b_batch_pk_h, &ctx->b_batch_adrs,
        &ctx->b_batch_digits, &ctx->b_batch_sigs, &ctx->b_batch_ep, &ctx->b_batch_pks,
        &ctx->b_top128_ctx, &ctx->b_top128_recs, &ctx->b_top128_nodes
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (*bufs[i]) {
            if (i == 1) memset(pm_contents(*bufs[i]), 0, 16);
            pm_free(*bufs[i]);
            *bufs[i] = NULL;
        }
    }
    PmKernel *ks[] = {
        &ctx->k_fors_leaves, &ctx->k_fors_secrets, &ctx->k_wots_chains,
        &ctx->k_wots_pk, &ctx->k_merkle_level, &ctx->k_batch_wots_verify, &ctx->k_batch_wots_pk,
        &ctx->k_top128_leaves, &ctx->k_sha256_merkle
    };
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
        if (*ks[i]) { pm_kernel_free(*ks[i]); *ks[i] = NULL; }
    }
    if (ctx->module) { pm_unload(ctx->module); ctx->module = NULL; }
}

PmStatus pq_hash_metal_sign_slh128s(
    PqHashMetalCtx *ctx,
    const uint8_t sk64[64],
    const uint8_t *msg,
    size_t msg_len,
    const uint8_t *ctx_bytes,
    size_t ctx_len,
    uint8_t sig_out[7856],
    double *gpu_seconds_out
) {
    if (!ctx || !sk64 || (!msg && msg_len > 0) || (!ctx_bytes && ctx_len > 0) || ctx_len > 255 || !sig_out) {
        return PM_ARGUMENT;
    }
    coax_t_SlhDsaWork *ws = calloc(1, sizeof(coax_t_SlhDsaWork));
    if (!ws) return PM_MEMORY;

    uint32_t *pk_h = (uint32_t *)pm_contents(ctx->b_pk_h);
    uint32_t *sk_seed = (uint32_t *)pm_contents(ctx->b_sk_seed);
    uint32_t *fors_idx = (uint32_t *)pm_contents(ctx->b_fors_idx);
    uint32_t *fors_descs = (uint32_t *)pm_contents(ctx->b_fors_descs);
    uint32_t *ht_lt = (uint32_t *)pm_contents(ctx->b_ht_lt);
    uint32_t *ht_descs = (uint32_t *)pm_contents(ctx->b_ht_descs);
    uint32_t thl[3] = {0};
    uint32_t ht_leaf_idx[7] = {0};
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
    if (!ok) { free(ws); return PM_ARGUMENT; }

    PmBatch batch = NULL;
    PmStatus st = pm_begin(&batch);
    if (st != PM_OK) { memset(sk_seed, 0, 16); free(ws); return st; }

    int64_t fors_lvl_off[PQH_FORS_HEIGHT + 1];
    int64_t cur_f_off = 0, cur_f_nodes = PQH_FORS_LEAVES;
    for (int lvl = 0; lvl <= PQH_FORS_HEIGHT; lvl++) {
        fors_lvl_off[lvl] = cur_f_off;
        cur_f_off += PQH_FORS_TREES * cur_f_nodes * 4;
        cur_f_nodes >>= 1;
    }

    int64_t ht_lvl_off[PQH_HT_HEIGHT + 1];
    int64_t cur_h_off = 0, cur_h_nodes = PQH_HT_LEAVES;
    for (int lvl = 0; lvl <= PQH_HT_HEIGHT; lvl++) {
        ht_lvl_off[lvl] = cur_h_off;
        cur_h_off += PQH_HT_LAYERS * cur_h_nodes * 4;
        cur_h_nodes >>= 1;
    }

    /* 1. 57,344 FORS leaves + 14 FORS revealed secrets */
    PmArg a_fl[7] = {
        arg_u32(0), arg_u32(thl[0]), arg_u32(thl[1]), arg_u32(thl[2]),
        arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_sk_seed, 0, 4),
        arg_v(ctx->b_fors_nodes, fors_lvl_off[0], PQH_FORS_TREES * PQH_FORS_LEAVES * 4)
    };
    st = pm_launch(batch, ctx->k_fors_leaves, PQH_FORS_TREES * PQH_FORS_LEAVES, 1, 256, a_fl, 7);

    PmArg a_fs[8] = {
        arg_u32(PQH_FORS_LEAVES), arg_u32(thl[0]), arg_u32(thl[1]), arg_u32(thl[2]),
        arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_sk_seed, 0, 4),
        arg_v(ctx->b_fors_idx, 0, 14), arg_v(ctx->b_fors_secrets, 0, 56)
    };
    if (st == PM_OK) st = pm_launch(batch, ctx->k_fors_secrets, PQH_FORS_TREES, 1, 32, a_fs, 8);

    /* 2. 125,440 WOTS+ full chains + 3,584 WOTS+ T_35 public key compressions */
    PmArg a_wc[5] = {
        arg_i(PQH_HT_LEAVES), arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_sk_seed, 0, 4),
        arg_v(ctx->b_ht_lt, 0, 21), arg_v(ctx->b_wots_ep, 0, (int64_t)PQH_HT_TOTAL_CHAINS * 4)
    };
    if (st == PM_OK) st = pm_launch(batch, ctx->k_wots_chains, PQH_HT_TOTAL_CHAINS, 1, 256, a_wc, 5);

    PmArg a_wp[5] = {
        arg_i(PQH_HT_LEAVES), arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_ht_lt, 0, 21),
        arg_v(ctx->b_wots_ep, 0, (int64_t)PQH_HT_TOTAL_CHAINS * 4),
        arg_v(ctx->b_ht_nodes, ht_lvl_off[0], PQH_HT_LAYERS * PQH_HT_LEAVES * 4)
    };
    if (st == PM_OK) st = pm_launch(batch, ctx->k_wots_pk, PQH_HT_LAYERS * PQH_HT_LEAVES, 1, 256, a_wp, 5);

    /* 3. All 12 FORS binary Merkle levels */
    int64_t pairs = PQH_FORS_LEAVES / 2;
    for (int lvl = 1; lvl <= PQH_FORS_HEIGHT && st == PM_OK; lvl++) {
        PmArg a_fm[7] = {
            arg_i(pairs), arg_u32(PQH_ADRS_FORS_TREE), arg_u32((uint32_t)lvl),
            arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_fors_descs, 0, 70),
            arg_v(ctx->b_fors_nodes, fors_lvl_off[lvl - 1], PQH_FORS_TREES * pairs * 8),
            arg_v(ctx->b_fors_nodes, fors_lvl_off[lvl], PQH_FORS_TREES * pairs * 4)
        };
        int blk = (PQH_FORS_TREES * pairs >= 256) ? 256 : 32;
        st = pm_launch(batch, ctx->k_merkle_level, PQH_FORS_TREES * pairs, 1, blk, a_fm, 7);
        pairs >>= 1;
    }

    /* 4. All 9 XMSS hypertree binary Merkle levels */
    pairs = PQH_HT_LEAVES / 2;
    for (int lvl = 1; lvl <= PQH_HT_HEIGHT && st == PM_OK; lvl++) {
        PmArg a_hm[7] = {
            arg_i(pairs), arg_u32(PQH_ADRS_TREE), arg_u32((uint32_t)lvl),
            arg_v(ctx->b_pk_h, 0, 8), arg_v(ctx->b_ht_descs, 0, 35),
            arg_v(ctx->b_ht_nodes, ht_lvl_off[lvl - 1], PQH_HT_LAYERS * pairs * 8),
            arg_v(ctx->b_ht_nodes, ht_lvl_off[lvl], PQH_HT_LAYERS * pairs * 4)
        };
        int blk = (PQH_HT_LAYERS * pairs >= 256) ? 256 : 32;
        st = pm_launch(batch, ctx->k_merkle_level, PQH_HT_LAYERS * pairs, 1, blk, a_hm, 7);
        pairs >>= 1;
    }

    if (st != PM_OK) {
        pm_abort(batch);
        memset(sk_seed, 0, 16);
        free(ws);
        return st;
    }

    double gpu_s = 0.0;
    st = pm_wait(batch, &gpu_s);
    memset(sk_seed, 0, 16);
    if (gpu_seconds_out) *gpu_seconds_out = gpu_s;
    if (st != PM_OK) { free(ws); return st; }

    /* Extract auth paths from unified memory and finalize + fault-check via Coax #authority planner */
    uint32_t *fors_nodes = (uint32_t *)pm_contents(ctx->b_fors_nodes);
    uint32_t *fors_secrets = (uint32_t *)pm_contents(ctx->b_fors_secrets);
    uint32_t *ht_nodes = (uint32_t *)pm_contents(ctx->b_ht_nodes);
    uint32_t fors_auth[672];
    uint32_t ht_auth[252];

    int64_t f_npt = PQH_FORS_LEAVES;
    for (int lvl = 0; lvl < PQH_FORS_HEIGHT; lvl++) {
        if (!pqp_extract_merkle_auth(
                (coax_v_u32){fors_nodes + fors_lvl_off[lvl], PQH_FORS_TREES * f_npt * 4},
                PQH_FORS_TREES, f_npt, (coax_v_u32){fors_idx, 14}, lvl, PQH_FORS_HEIGHT,
                (coax_v_u32){fors_auth, 672})) {
            free(ws);
            return PM_CHECK;
        }
        f_npt >>= 1;
    }

    int64_t h_npt = PQH_HT_LEAVES;
    for (int lvl = 0; lvl < PQH_HT_HEIGHT; lvl++) {
        if (!pqp_extract_merkle_auth(
                (coax_v_u32){ht_nodes + ht_lvl_off[lvl], PQH_HT_LAYERS * h_npt * 4},
                PQH_HT_LAYERS, h_npt, (coax_v_u32){ht_leaf_idx, 7}, lvl, PQH_HT_HEIGHT,
                (coax_v_u32){ht_auth, 252})) {
            free(ws);
            return PM_CHECK;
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
        (coax_v_u32){fors_nodes + fors_lvl_off[PQH_FORS_HEIGHT], 56},
        (coax_v_u32){ht_auth, 252},
        (coax_v_u32){ht_nodes + ht_lvl_off[PQH_HT_HEIGHT], 28},
        (coax_v_u8){sig_out, 7856}
    );
    free(ws);
    return ok ? PM_OK : PM_CHECK;
}

PmStatus pq_hash_metal_verify_shrincs_batch(
    PqHashMetalCtx *ctx,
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
    if (!ctx || count < 1 || count > PQH_MAX_BATCH || !pks32 || !msgs32 || (!ctx_bytes && ctx_len > 0) || !sigs659 || !valid_out) {
        return PM_ARGUMENT;
    }
    uint8_t dummy = 0;
    uint32_t *b_pkh = (uint32_t *)pm_contents(ctx->b_batch_pk_h);
    uint32_t *b_adrs = (uint32_t *)pm_contents(ctx->b_batch_adrs);
    uint32_t *b_dig = (uint32_t *)pm_contents(ctx->b_batch_digits);
    uint32_t *b_sigs = (uint32_t *)pm_contents(ctx->b_batch_sigs);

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
        return PM_OK; /* malformed signature envelope cleanly rejected (*valid_out == 0) */
    }

    PmBatch batch = NULL;
    PmStatus st = pm_begin(&batch);
    if (st != PM_OK) return st;

    PmArg a_wv[5] = {
        arg_v(ctx->b_batch_pk_h, 0, (int64_t)count * 8),
        arg_v(ctx->b_batch_adrs, 0, (int64_t)count * 4),
        arg_v(ctx->b_batch_digits, 0, (int64_t)count * 35),
        arg_v(ctx->b_batch_sigs, 0, (int64_t)count * 140),
        arg_v(ctx->b_batch_ep, 0, (int64_t)count * 140)
    };
    st = pm_launch(batch, ctx->k_batch_wots_verify, (int64_t)count * 35, 1, 256, a_wv, 5);

    PmArg a_wp[4] = {
        arg_v(ctx->b_batch_pk_h, 0, (int64_t)count * 8),
        arg_v(ctx->b_batch_adrs, 0, (int64_t)count * 4),
        arg_v(ctx->b_batch_ep, 0, (int64_t)count * 140),
        arg_v(ctx->b_batch_pks, 0, (int64_t)count * 4)
    };
    int blk = (count >= 64) ? 64 : 32;
    if (st == PM_OK) st = pm_launch(batch, ctx->k_batch_wots_pk, count, 1, blk, a_wp, 4);
    if (st != PM_OK) { pm_abort(batch); return st; }

    double gpu_s = 0.0;
    st = pm_wait(batch, &gpu_s);
    if (gpu_seconds_out) *gpu_seconds_out = gpu_s;
    if (st != PM_OK) return st;

    coax_t_SlhDsaWork *ws = calloc(1, sizeof(coax_t_SlhDsaWork));
    if (!ws) return PM_MEMORY;
    uint32_t *wots_pks = (uint32_t *)pm_contents(ctx->b_batch_pks);
    _Bool v = pqp_shrincs_batch_finalize(
        (coax_v_t_SlhDsaWork){ws, 1},
        count,
        (coax_v_u8){(uint8_t *)(uintptr_t)pks32, (int64_t)count * 32},
        (coax_v_u8){(uint8_t *)(uintptr_t)sigs659, (int64_t)count * 659},
        (coax_v_u32){wots_pks, (int64_t)count * 4}
    );
    free(ws);
    *valid_out = v ? 1 : 0;
    return PM_OK;
}

PmStatus pq_hash_metal_commit_top128(
    PqHashMetalCtx *ctx,
    int count,
    uint32_t base_pos,
    const uint8_t job_ctx32[32],
    const uint8_t *recs768,
    uint8_t root_out32[32],
    uint8_t *leaves_out32,
    double *gpu_seconds_out
) {
    if (!ctx || count < 1 || count > PQH_MAX_BATCH || !job_ctx32 || !recs768 || !root_out32) {
        return PM_ARGUMENT;
    }
    uint32_t *jctx = (uint32_t *)pm_contents(ctx->b_top128_ctx);
    uint32_t *recs_be = (uint32_t *)pm_contents(ctx->b_top128_recs);
    uint32_t *nodes = (uint32_t *)pm_contents(ctx->b_top128_nodes);
    int32_t ph[2] = {0, 0};

    if (!pqp_top128_commit_prepare(
            count,
            (coax_v_u8){(uint8_t *)(uintptr_t)job_ctx32, 32},
            (coax_v_u8){(uint8_t *)(uintptr_t)recs768, (int64_t)count * 768},
            (coax_v_u32){jctx, 8},
            (coax_v_u32){recs_be, (int64_t)count * PQH_TOP128_REC_WORDS},
            (coax_v_u32){nodes, (int64_t)PQH_MAX_BATCH * 8},
            (coax_v_s32){ph, 2})) {
        return PM_ARGUMENT;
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

    PmBatch batch = NULL;
    PmStatus st = pm_begin(&batch);
    if (st != PM_OK) return st;

    PmArg a_lf[4] = {
        arg_u32(base_pos),
        arg_v(ctx->b_top128_ctx, 0, 8),
        arg_v(ctx->b_top128_recs, 0, (int64_t)count * PQH_TOP128_REC_WORDS),
        arg_v(ctx->b_top128_nodes, 0, pow2 * 8)
    };
    int lf_blk = (count >= 64) ? 64 : 32;
    st = pm_launch(batch, ctx->k_top128_leaves, count, 1, lf_blk, a_lf, 4);

    for (int lvl = 1; lvl <= height && st == PM_OK; lvl++) {
        int64_t pairs = pow2 >> lvl;
        PmArg a_mk[3] = {
            arg_u32((uint32_t)lvl),
            arg_v(ctx->b_top128_nodes, lvl_off[lvl - 1], pairs * 16),
            arg_v(ctx->b_top128_nodes, lvl_off[lvl], pairs * 8)
        };
        int mk_blk = (pairs >= 64) ? 64 : 32;
        st = pm_launch(batch, ctx->k_sha256_merkle, pairs, 1, mk_blk, a_mk, 3);
    }
    if (st != PM_OK) { pm_abort(batch); return st; }

    double gpu_s = 0.0;
    st = pm_wait(batch, &gpu_s);
    if (gpu_seconds_out) *gpu_seconds_out = gpu_s;
    if (st != PM_OK) return st;

    if (!pqp_u32_be_to_bytes((coax_v_u32){nodes + lvl_off[height], 8}, (coax_v_u8){root_out32, 32}, 8)) {
        return PM_CHECK;
    }
    if (leaves_out32) {
        if (!pqp_u32_be_to_bytes((coax_v_u32){nodes, (int64_t)count * 8},
                                 (coax_v_u8){leaves_out32, (int64_t)count * 32},
                                 (int64_t)count * 8)) {
            return PM_CHECK;
        }
    }
    return PM_OK;
}
