/* Firm reason: 5 (thin CUDA host launch header for Coax-generated pq-sha256-kernels.coax and pq-sha256-plan.coax; holds no logic) */
#ifndef PSIONIC_PQ_HASH_CUDA_H
#define PSIONIC_PQ_HASH_CUDA_H

#include "cuda-host.h"
#include <stddef.h>
#include <stdint.h>

enum {
    PQH_CUDA_MAX_BATCH = 256
};

typedef struct {
    PcModule module;
    PcStream stream;
    PcEvent ev_start;
    PcEvent ev_end;
    PcKernel k_fors_leaves;
    PcKernel k_fors_secrets;
    PcKernel k_wots_chains;
    PcKernel k_wots_pk;
    PcKernel k_merkle_level;
    PcKernel k_batch_wots_verify;
    PcKernel k_batch_wots_pk;
    PcKernel k_top128_leaves;
    PcKernel k_sha256_merkle;

    PcBuffer d_pk_h;
    PcBuffer d_sk_seed;
    PcBuffer d_fors_idx;
    PcBuffer d_fors_descs;
    PcBuffer d_fors_secrets;
    PcBuffer d_fors_nodes;
    PcBuffer d_ht_lt;
    PcBuffer d_ht_descs;
    PcBuffer d_wots_ep;
    PcBuffer d_ht_nodes;

    PcBuffer d_batch_pk_h;
    PcBuffer d_batch_adrs;
    PcBuffer d_batch_digits;
    PcBuffer d_batch_sigs;
    PcBuffer d_batch_ep;
    PcBuffer d_batch_pks;

    PcBuffer d_top128_ctx;
    PcBuffer d_top128_recs;
    PcBuffer d_top128_nodes;
} PqHashCudaCtx;

PcStatus pq_hash_cuda_open(PqHashCudaCtx *ctx, const char *cuda_src, size_t cuda_len, PcDeviceInfo *info_out);
void pq_hash_cuda_close(PqHashCudaCtx *ctx);

PcStatus pq_hash_cuda_sign_slh128s(
    PqHashCudaCtx *ctx,
    const uint8_t sk64[64],
    const uint8_t *msg,
    size_t msg_len,
    const uint8_t *ctx_bytes,
    size_t ctx_len,
    uint8_t sig_out[7856],
    double *gpu_seconds_out
);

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
);

PcStatus pq_hash_cuda_commit_top128(
    PqHashCudaCtx *ctx,
    int count,
    uint32_t base_pos,
    const uint8_t job_ctx32[32],
    const uint8_t *recs768,
    uint8_t root_out32[32],
    uint8_t *leaves_out32,
    double *gpu_seconds_out
);

#endif
