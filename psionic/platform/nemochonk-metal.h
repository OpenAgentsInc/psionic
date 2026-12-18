/* Native Apple Metal 4 runtime header for Mistral 5 (NemoChonk). */
#ifndef PSIONIC_NEMOCHONK_METAL_H
#define PSIONIC_NEMOCHONK_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NcMetalEngine NcMetalEngine;

typedef struct {
    const char *model_dir;      /* directory containing params.json + consolidated-*.safetensors */
    const char *kernels_path;   /* optional path to nemochonk-kernels.metal (auto-discovered if NULL) */
    int max_seq;                /* max context length for MQA KV cache (default 32768) */
    int prefill_chunk;          /* max tokens per prefill Metal batch (default 512) */
    int mtp_depth;              /* speculative MTP draft depth: -1 = auto (3 if present), 0 = off, 1..7 */
    int verbose;                /* log load/timing diagnostics to stderr */
} NcMetalConfig;

typedef struct {
    int dim;
    int n_blocks;
    int n_gdp;
    int n_mqa;
    int n_dense;
    int n_moe;
    int vocab_size;
    int max_seq;
    int pos;
    int dsa_topk;
    int mtp_ready;
    int mtp_depth;
    int64_t weights_bytes;
    int64_t state_bytes;
} NcMetalInfo;

NcMetalEngine *nc_metal_open(const NcMetalConfig *cfg, char *err, size_t err_cap);
void           nc_metal_close(NcMetalEngine *eng);
void           nc_metal_info(const NcMetalEngine *eng, NcMetalInfo *out);
void           nc_metal_reset(NcMetalEngine *eng);

/* Lightweight recurrent-state snapshot (GDP + conv states + MTP handoff + KV pos; ~30 MiB for Nano).
   Allows instant (<5 ms) restoration to any cached prompt prefix (e.g. system+tools). */
typedef struct NcStateSnap NcStateSnap;
NcStateSnap   *nc_metal_snap_save(NcMetalEngine *eng);
int            nc_metal_snap_restore(NcMetalEngine *eng, const NcStateSnap *snap);
void           nc_metal_snap_free(NcStateSnap *snap);
int            nc_metal_pos(const NcMetalEngine *eng);

/* Optional per-chunk progress callback during prefill. Return non-zero to abort. */
typedef int (*NcProgressCb)(int done_tokens, int total_tokens, void *user_ctx);

/* Run forward pass on `n_tok` token IDs starting at current `pos`.
   Advances `pos` by `n_tok`. When `want_logits != 0`, computes FP32 logits for
   the LAST token in the batch into `nc_metal_logits(eng)` (length `vocab_size`).
   Returns 0 on success, -1 on failure, -2 if cancelled by progress_cb. */
int            nc_metal_forward(NcMetalEngine *eng, const uint32_t *toks, int n_tok,
                                int want_logits, double *gpu_sec_out, char *err, size_t err_cap);
int            nc_metal_forward_cb(NcMetalEngine *eng, const uint32_t *toks, int n_tok,
                                   int want_logits, NcProgressCb cb, void *cb_ctx,
                                   double *gpu_sec_out, char *err, size_t err_cap);

/* Pointer to shared FP32 logits buffer (`vocab_size` floats) populated by the last
   `nc_metal_forward(..., want_logits=1)` call. */
const float   *nc_metal_logits(const NcMetalEngine *eng);

/* Sample next token ID from `nc_metal_logits(eng)` with temperature, top_p, min_p.
   temperature <= 0 returns exact greedy argmax (computed on GPU when available). */
uint32_t       nc_metal_sample(const NcMetalEngine *eng, float temperature, float top_p,
                               float min_p, uint64_t *rng_state);

/* Speculative Multi-Token Prediction (`mtp_layers.0`) decode step (`depth = 1..7`, `B <= 8` verify).
   `in_tok` is the already-emitted token sitting at `nc_metal_pos(eng)`.
   Executes `depth` draft steps + `B`-token trunk verification in 1 Metal 4 command buffer,
   applies lossless greedy or stochastic rejection sampling, advances `pos` by `1 + accepted`,
   and writes `1 .. 1 + depth` newly generated tokens into `out_toks` (up to `max_new_toks`).
   Returns count of newly generated tokens (`>= 1`), or `-1` on error. */
int            nc_metal_step_spec(NcMetalEngine *eng, uint32_t in_tok, int max_new_toks,
                                  float temperature, float top_p, float min_p, uint64_t *rng_state,
                                  uint32_t *out_toks, int *accepted_out,
                                  double *gpu_sec_out, char *err, size_t err_cap);

/* Trim speculative state from the most recent `nc_metal_step_spec` when an early EOS/stop token
   appears at index `keep_accepted` (`0 <= keep_accepted < accepted`) before `bonus_tok`. */
void           nc_metal_trim_spec(NcMetalEngine *eng, int keep_accepted);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_NEMOCHONK_METAL_H */
