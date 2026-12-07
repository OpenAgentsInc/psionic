/* Firm reason: 5 (thin Metal 4 host launch header for Coax-generated pq-sha256-kernels.coax and pq-sha256-plan.coax; holds no logic) */
#ifndef PSIONIC_PQ_HASH_METAL_H
#define PSIONIC_PQ_HASH_METAL_H

#include "metal-host.h"
#include <stddef.h>
#include <stdint.h>

enum {
    PQH_MAX_BATCH = 256
};

typedef struct {
    PmModule module;
    PmKernel k_fors_leaves;
    PmKernel k_fors_secrets;
    PmKernel k_wots_chains;
    PmKernel k_wots_pk;
    PmKernel k_merkle_level;
    PmKernel k_batch_wots_verify;
    PmKernel k_batch_wots_pk;
    PmKernel k_top128_leaves;
    PmKernel k_sha256_merkle;

    PmBuffer b_pk_h;          /* 8 u32 */
    PmBuffer b_sk_seed;       /* 4 u32 */
    PmBuffer b_fors_idx;      /* 14 u32 */
    PmBuffer b_fors_descs;    /* 70 u32 */
    PmBuffer b_fors_secrets;  /* 56 u32 */
    PmBuffer b_fors_nodes;    /* 114,674 * 4 u32 (all 13 levels of 14 FORS trees) */
    PmBuffer b_ht_lt;         /* 21 u32 */
    PmBuffer b_ht_descs;      /* 35 u32 */
    PmBuffer b_wots_ep;       /* 125,440 * 4 u32 */
    PmBuffer b_ht_nodes;      /* 7,161 * 4 u32 (all 10 levels of 7 XMSS trees) */

    PmBuffer b_batch_pk_h;    /* PQH_MAX_BATCH * 8 u32 */
    PmBuffer b_batch_adrs;    /* PQH_MAX_BATCH * 4 u32 */
    PmBuffer b_batch_digits;  /* PQH_MAX_BATCH * 35 u32 */
    PmBuffer b_batch_sigs;    /* PQH_MAX_BATCH * 140 u32 */
    PmBuffer b_batch_ep;      /* PQH_MAX_BATCH * 140 u32 */
    PmBuffer b_batch_pks;     /* PQH_MAX_BATCH * 4 u32 */

    PmBuffer b_top128_ctx;    /* 8 u32 */
    PmBuffer b_top128_recs;   /* PQH_MAX_BATCH * 192 u32 */
    PmBuffer b_top128_nodes;  /* 511 * 8 u32 */
} PqHashMetalCtx;

PmStatus pq_hash_metal_open(PqHashMetalCtx *ctx, const char *metal_src, size_t metal_len, PmDeviceInfo *info_out);
void pq_hash_metal_close(PqHashMetalCtx *ctx);

/* Deterministic FIPS 205 SLH-DSA-SHA2-128s signing on Apple Metal 4 GPU (single command buffer). */
PmStatus pq_hash_metal_sign_slh128s(
    PqHashMetalCtx *ctx,
    const uint8_t sk64[64],
    const uint8_t *msg,
    size_t msg_len,
    const uint8_t *ctx_bytes,
    size_t ctx_len,
    uint8_t sig_out[7856],
    double *gpu_seconds_out
);

/* Block-wide ConnectBlock batch verification of `count` (1..PQH_MAX_BATCH) SHRINCS stateful (659 B) witnesses. */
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
);

/* Batch GPU FIPS 180-4 SHA-256 leaf + binary Merkle root commitment over `count` (1..PQH_MAX_BATCH)
   768 B/tok top-128 Pylon logprob witness records (#1199). */
PmStatus pq_hash_metal_commit_top128(
    PqHashMetalCtx *ctx,
    int count,
    uint32_t base_pos,
    const uint8_t job_ctx32[32],
    const uint8_t *recs768,
    uint8_t root_out32[32],
    uint8_t *leaves_out32,
    double *gpu_seconds_out
);

#endif
