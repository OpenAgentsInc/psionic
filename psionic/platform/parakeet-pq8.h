/* Internal .pq8 (PQ8V0001) mobile FastConformer + TDT runtime hooks. */
#ifndef PSIONIC_PARAKEET_PQ8_H
#define PSIONIC_PARAKEET_PQ8_H
#include "parakeet-runtime.h"
#include <stddef.h>
#include <stdint.h>

typedef struct pk_pq8_engine pk_pq8_engine;

pk_pq8_engine *pk_pq8_open(const char *path, int preferred_backend, char *err, size_t errcap);
void pk_pq8_close(pk_pq8_engine *e);
void pk_pq8_clear(pk_pq8_engine *e);

int pk_pq8_device(pk_pq8_engine *e);
int pk_pq8_threads(pk_pq8_engine *e);
coax_t_Pq8Arch pk_pq8_arch(pk_pq8_engine *e);
coax_v_string pk_pq8_pieces(pk_pq8_engine *e);
int64_t pk_pq8_clean_mmap_bytes(pk_pq8_engine *e);
int64_t pk_pq8_dirty_arena_bytes(pk_pq8_engine *e);

int pk_pq8_drain_background(pk_pq8_engine *e, double max_wait_ms);
int pk_pq8_resume_foreground(pk_pq8_engine *e);
int64_t pk_pq8_bg_drain_count(pk_pq8_engine *e);

/* Full audio -> mel -> FastConformer -> greedy TDT -> SentencePiece text. */
int pk_pq8_transcribe(
    pk_pq8_engine *e,
    const float *samples, int64_t n_samples,
    float *out_features, int64_t *out_feat_frames,
    float *out_encoded, int64_t *out_enc_frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
);

int pk_pq8_transcribe_features(
    pk_pq8_engine *e,
    const float *features, int64_t feat_frames,
    float *out_encoded, int64_t *out_enc_frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
);

/* Decode precomputed [frames, enc_dim] encoded frames. */
int pk_pq8_decode_frames(
    pk_pq8_engine *e,
    const float *encoded, int64_t frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
);

/* 4-nat TDT forward-sum rescoring over .pq8 weights. */
int pk_pq8_rescore(
    pk_pq8_engine *e,
    const float *encoded, int64_t frames,
    coax_t_PkvList *vocab,
    const int64_t *in_tokens, const int64_t *in_frames, int64_t in_count,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int64_t out_info[6]
);

#ifdef PSIONIC_PARAKEET_METAL
typedef struct pk_pq8_metal pk_pq8_metal;
pk_pq8_metal *pk_pq8_metal_open(
    coax_t_Pq8Header hdr,
    uint8_t *mapped_file,
    char *err, size_t errcap
);
void pk_pq8_metal_close(pk_pq8_metal *m);
void pk_pq8_metal_clear_scratch(pk_pq8_metal *m);
void pk_pq8_metal_release_scratch(pk_pq8_metal *m);
int64_t pk_pq8_metal_scratch_bytes(pk_pq8_metal *m);
int pk_pq8_metal_encode_proj(
    pk_pq8_metal *m,
    const float *features, int64_t feat_frames,
    float *out_encoded,
    float *out_proj,
    char *err, size_t errcap
);
int pk_pq8_metal_encode_and_decode(
    pk_pq8_metal *m,
    const float *features, int64_t feat_frames,
    float *out_encoded,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
);
int pk_pq8_metal_decode_only(
    pk_pq8_metal *m,
    const float *encoded, int64_t enc_frames,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
);
int pk_pq8_metal_project_enc(
    pk_pq8_metal *m,
    const float *encoded, int64_t enc_frames,
    float *out_proj
);
#endif

#endif
