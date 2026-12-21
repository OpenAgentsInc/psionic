/* Native Apple Metal 4 GGUF + DFlash-2 B=16 runtime header for Meta Muse Glimmer 1.5 (30B). */
#ifndef PSIONIC_GLIMMER_METAL_H
#define PSIONIC_GLIMMER_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlMetalEngine GlMetalEngine;

typedef struct {
    const char *model_path;     /* path to GGUF or Safetensors checkpoint file/directory */
    const char *dflash_path;    /* optional path to DFlash-2 GGUF or Safetensors file/directory */
    const char *mmproj_path;    /* optional path to mmproj-*.gguf or Safetensors directory */
    const char *lora_path;      /* optional path to PG15A surgical LoRA safetensors file/directory */
    const char *kernels_path;   /* optional path to glimmer-kernels.metal / .ptxb (auto-discovered if NULL) */
    int max_seq;                /* max context length for Global KV cache (default 32768) */
    int prefill_chunk;          /* max tokens per prefill batch (default 512) */
    int draft_k;                /* DFlash-2 draft tokens per step: -1 = auto (15 if dflash loaded), 0 = off, 1..15 */
    int global_kv_mode;         /* 0 = auto (bf16/f16 on Q4_K/BF16, nvfp4 on NVFP4, fq4 on INT4), 1 = bf16/f16, 2 = nvfp4, 3 = fq4 */
    int verbose;                /* log load/timing diagnostics to stderr */
} GlMetalConfig;

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_swa_layers;
    int n_global_layers;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int swa_window;
    int max_seq;
    int pos;
    int dflash_ready;
    int draft_k;
    int vision_ready;
    int lora_ready;
    int weight_mode;            /* 0 = gguf_q4k, 1 = nvfp4, 2 = fq4, 3 = bf16 */
    int global_kv_mode;         /* 0 = bf16/f16, 1 = nvfp4, 2 = fq4_gs32 */
    int64_t weights_bytes;
    int64_t state_bytes;
} GlMetalInfo;

GlMetalEngine *gl_metal_open(const GlMetalConfig *cfg, char *err, size_t err_cap);
void           gl_metal_close(GlMetalEngine *eng);
void           gl_metal_info(const GlMetalEngine *eng, GlMetalInfo *out);
void           gl_metal_reset(GlMetalEngine *eng);

/* Lightweight SWA + DFlash-2 ring snapshot (~118 MiB) + global KV position cursor.
   Allows <2 ms restoration to any cached system+tools prefix or turn boundary. */
typedef struct GlStateSnap GlStateSnap;
GlStateSnap   *gl_metal_snap_save(GlMetalEngine *eng);
int            gl_metal_snap_restore(GlMetalEngine *eng, const GlStateSnap *snap);
void           gl_metal_snap_free(GlStateSnap *snap);
int            gl_metal_pos(const GlMetalEngine *eng);
void           gl_metal_rewind_within_swa(GlMetalEngine *eng, int new_pos);

/* Tokenizer exposed from loaded base GGUF (`o200k` / `inkling2` 200K BPE + 2048 specials). */
int64_t        gl_metal_tokenize(const GlMetalEngine *eng, const char *text, size_t len,
                                 uint32_t *out_ids, int64_t max_ids);
size_t         gl_metal_decode_token(const GlMetalEngine *eng, uint32_t id,
                                     char *out, size_t max_out);
int            gl_metal_is_special_token(const GlMetalEngine *eng, uint32_t id);

/* Optional per-chunk progress callback during prefill. Return non-zero to abort. */
typedef int (*GlProgressCb)(int done_tokens, int total_tokens, void *user_ctx);

/* Run forward pass on `n_tok` token IDs starting at current `pos` (and inject into DFlash-2 KV).
   Advances `pos` by `n_tok`. When `want_logits != 0`, computes softcapped FP32 logits + argmax
   for the LAST token in the batch. Returns 0 on success, -1 on failure, -2 if cancelled. */
int            gl_metal_forward(GlMetalEngine *eng, const uint32_t *toks, int n_tok,
                                int want_logits, double *gpu_sec_out, char *err, size_t err_cap);
int            gl_metal_forward_cb(GlMetalEngine *eng, const uint32_t *toks, int n_tok,
                                   int want_logits, GlProgressCb cb, void *cb_ctx,
                                   double *gpu_sec_out, char *err, size_t err_cap);
int            gl_metal_forward_vision_cb(GlMetalEngine *eng, const uint32_t *toks, int n_tok,
                                          const int32_t *vis_pos_map, const float *vis_embeds_f32,
                                          int n_vis_toks, int want_logits,
                                          GlProgressCb cb, void *cb_ctx,
                                          double *gpu_sec_out, char *err, size_t err_cap);
int            gl_metal_encode_image_uri(GlMetalEngine *eng, const char *uri, size_t uri_len,
                                         float **out_embeds_f32, int *out_n_tokens,
                                         char *err, size_t err_cap);
int            gl_metal_encode_video_uri(GlMetalEngine *eng, const char *uri, size_t uri_len,
                                         float **out_embeds_f32, int *out_n_groups, int *out_toks_per_group,
                                         double *out_group_times_sec, int max_groups,
                                         char *err, size_t err_cap);

const float   *gl_metal_logits(const GlMetalEngine *eng);

/* Sample next token ID from `gl_metal_logits(eng)` with temperature, top_k, top_p, min_p.
   temperature <= 0 returns exact GPU greedy argmax. */
uint32_t       gl_metal_sample(const GlMetalEngine *eng, float temperature, int top_k,
                               float top_p, float min_p, uint64_t *rng_state);

/* Speculative DFlash-2 (`B = 1 + draft_k <= 16`) decode step (falls back to `T = 1` trunk step when draft_k == 0).
   `in_tok` is the already-emitted token sitting at `gl_metal_pos(eng)`.
   Executes 5-layer DFlash-2 block diffusion + bilinear rank-256 selector walk + `B`-token trunk
   verification + lossless greedy or rejection sampling + DFlash-2 KV injection for accepted tokens,
   advances `pos` by `1 + accepted`, and writes `1 .. 1 + draft_k` newly generated tokens into `out_toks`.
   Returns count of newly generated tokens (`>= 1`), or `-1` on error. */
int            gl_metal_step_spec(GlMetalEngine *eng, uint32_t in_tok, int max_new_toks,
                                  float temperature, int top_k, float top_p, float min_p,
                                  uint64_t *rng_state, uint32_t *out_toks, int *accepted_out,
                                  double *gpu_sec_out, char *err, size_t err_cap);

/* Hybrid external-draft (`SuffixDrafter`) speculative step (`B = 1 + n_ext <= 128`):
   Skips the 5-layer DFlash-2 draft pass entirely while still flushing/recording DFlash-2 trunk taps
   so subsequent steps can seamlessly switch back to `gl_metal_step_spec` (`DFlash-2`) with zero KV gap! */
int            gl_metal_step_ext_drafts(GlMetalEngine *eng, uint32_t in_tok,
                                        const uint32_t *ext_drafts, int n_ext,
                                        float temperature, int top_k, float top_p, float min_p,
                                        uint64_t *rng_state, uint32_t *out_toks, int *accepted_out,
                                        double *gpu_sec_out, char *err, size_t err_cap);

/* Trim speculative state from the most recent `gl_metal_step_spec` when an early EOS/EOT token
   appears at index `keep_accepted` (`0 <= keep_accepted < accepted`) before `bonus_tok`. */
void           gl_metal_trim_spec(GlMetalEngine *eng, int keep_accepted);

/* Optional surgical layer-activation probe (`PG15A` `#14850` harvest/solver; NULL during normal serving). */
typedef void (*GlLayerProbeCb)(
    int il,
    const float *u_in_6656,
    const float *qkvg_8704,
    const float *attn_gated_4096,
    const float *wo_6656,
    const float *post_attn_w_6656,
    void *user_ctx);

void           gl_metal_set_layer_probe(GlMetalEngine *eng, GlLayerProbeCb cb, void *user_ctx);

/* Optional GPU forward-progress callback invoked after each completed ViT-G/14 GEMM so
   `/health_generate` tracks genuine GPU forward steps during multi-second vision/video encoding. */
typedef void (*GlVisionProgressCb)(void *user_ctx);
void           gl_metal_set_vision_progress_cb(GlMetalEngine *eng, GlVisionProgressCb cb, void *user_ctx);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_GLIMMER_METAL_H */
