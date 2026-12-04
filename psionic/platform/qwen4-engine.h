/* The Psionic engine contract for Qwen4-35B-A3B (qwen4exp GGUF).
   One server (qwen4-serve.c) and one command-line runner (qwen4-cli.c)
   are written against this header; each GPU backend implements it:
     qwen4-metal.c  Apple Silicon GPUs (psionic/lib/qwen4/kernels.coax -> qwen4-kernels.metal + metal-host.m).
     qwen4-cuda.c   NVIDIA CUDA GPUs on Linux & Windows (psionic/lib/qwen4/kernels-cuda.coax -> qwen4-kernels-cuda.cu/.ptxb + cuda-host.c). */
#ifndef PSIONIC_QWEN4_ENGINE_H
#define PSIONIC_QWEN4_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "qwen4-gguf.h"
#include "qwen4-tokenizer.h"
#include "qwen4-vision.h"

typedef struct Qwen4Session Qwen4Session;

typedef struct {
    const char *gguf_path;        /* Primary .gguf or shard-00001-of-0000N.gguf */
    const char *kernel_path;      /* qwen4-kernels.metal or qwen4-kernels-cuda.cu/.ptxb */
    const char *mtp_path;         /* Optional companion mtp-*.gguf (NULL/empty to use embedded blk.40 or disable) */
    const char *mmproj_path;      /* Optional companion mmproj-*.gguf (NULL/empty for text-only) */
    int         max_ctx;          /* Max context tokens (e.g. 32768, 65536, 262144; <=0 -> auto) */
    int         draft_k;          /* MTP draft steps K (0 disables MTP, 1..4 enables when MTP block loaded) */
    int         disable_qsa;      /* 0 = enable QSA sparse indexer (default), 1 = force dense GQA */
} Qwen4SessionOpts;

typedef struct {
    float          temperature;
    float          top_p;
    int            top_k;
    float          presence_penalty;
    float          frequency_penalty;
    const int32_t *recent_tokens;
    int            n_recent_tokens;
} Qwen4SampleParams;

typedef struct {
    int32_t t;
    int32_t h;
    int32_t w;
} Qwen4MropePos;

typedef struct {
    int64_t device_ram_mb;
    int64_t os_reserve_mb;
    int64_t gpu_weights_mb;       /* Trunk + optional MTP weights resident on GPU */
    int64_t ple_mmap_mb;          /* 20B PLE table host-mmap'd (0 MB on GPU!) */
    int64_t kv_qsa_cache_mb;      /* 10-layer QSA KV + raw/pooled indexer cache */
    int64_t recurrent_state_mb;   /* 30-layer FP32 DeltaNet + 31 conv states + MTP ring */
    int64_t scratchpad_mb;
    int64_t total_gpu_mb;
    int64_t headroom_mb;
    int64_t max_context_len;
    int     mtp_loaded;
    int     mmproj_loaded;
} Qwen4EngineBudget;

typedef struct {
    int     ok;
    char    backend[32];          /* "psionic-metal", "psionic-cuda", or "none" */
    char    device_name[128];
    int     unified_memory;
    int64_t system_ram_mb;
    int64_t working_set_mb;
    int     apple_family;
    int64_t gpu_vram_total_mb;
    int64_t gpu_vram_free_mb;
    int     sm_major;
    int     sm_minor;
    int     has_nvrtc;
    int     has_ptx;
    int     recommended_ctx;
    char    error[256];
} Qwen4HwProbe;

typedef struct {
    double  prefill_ms;
    double  decode_ms;
    int     prompt_tokens;
    int     cached_tokens;
    int     completion_tokens;
    int     mtp_active;
    int     mtp_drafted_total;
    int     mtp_accepted_total;
    int     mtp_verify_calls;
    int     vision_tokens;
} Qwen4TurnStats;

const char *qwen4_backend_name(const Qwen4Session *s);
int         qwen4_probe_hw(Qwen4HwProbe *out);

int  qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes);
void qwen4_session_close(Qwen4Session *s);
void qwen4_session_reset(Qwen4Session *s);

const Qwen4EngineBudget *qwen4_session_budget(const Qwen4Session *s);
const Qwen4GGUF         *qwen4_session_gguf(const Qwen4Session *s);
const Qwen4Tokenizer    *qwen4_session_tokenizer(const Qwen4Session *s);
const char              *qwen4_session_error(const Qwen4Session *s);
int                      qwen4_session_pos(const Qwen4Session *s);
int                      qwen4_session_max_ctx(const Qwen4Session *s);
int                      qwen4_session_vocab_size(const Qwen4Session *s);
int                      qwen4_session_mtp_ready(const Qwen4Session *s);
int                      qwen4_session_vision_ready(const Qwen4Session *s);

/* Prefix cache snapshot/restore across ALL stateful Qwen4 subsystems:
   10 QSA KV + 10 QSA raw/pooled indexer + 30 FP32 Gated DeltaNet + 30 conv + blk.1 PLE 9-step conv (+ MTP KV/h_nextn). */
void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens);
int  qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens);

/* Standard 1D text prefill & single-token decode (M-RoPE pos = (pos, pos, pos)). */
typedef void (*Qwen4PrefillProgressFn)(void *ctx, int done_tokens, int total_tokens, double elapsed_ms);
void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx);

int  qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits);
int  qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits);

/* Multimodal prefill: tokens[i] carries token ID (e.g. 248056 <|image_pad|> for PLE stand-in hash!),
   opt_embd_override (if non-NULL and has_embd_mask[i] != 0) overrides tok_embd with [n_embd] float32 vision vector,
   and opt_mrope_pos (if non-NULL) supplies explicit 3D [t, h, w] M-RoPE coordinates per token! */
int  qwen4_prefill_multimodal(Qwen4Session *s,
                              const int32_t *tokens,
                              const uint8_t *has_embd_mask,
                              const float   *embd_overrides, /* packed [n_embd] per masked token or [n_tokens * n_embd] */
                              const Qwen4MropePos *mrope_pos,
                              int n_tokens,
                              int compute_last_logits);

/* MTP self-speculative step: given already-sampled current_token at s->pos,
   drafts up to draft_k tokens via blk.40.nextn MTP head, verifies [current_token, draft_0..draft_{K-1}]
   through the 40-layer trunk in a single (K+1)-token microbatch, performs lossless greedy/rejection
   verification + exact 5-subsystem rollback (KV, k-pool, 30 GDN, PLE conv, MTP KV/h_nextn),
   writes accepted tokens (0..K) into out_accepted_tokens[0..accepted-1] and bonus next token into *out_bonus_token,
   and returns accepted count [0..K] (total new tokens emitted = accepted + 1), or -1 on error. */
int  qwen4_step_mtp(Qwen4Session *s,
                    int32_t current_token,
                    int draft_k,
                    const Qwen4SampleParams *sample_params,
                    uint64_t *rng_state,
                    int32_t *out_accepted_tokens,
                    int32_t *out_bonus_token);

const float *qwen4_logits(const Qwen4Session *s);
int32_t      qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng_state);

/* Additive backend diagnostics, quantization unit verification, and multimodal vision accessors. */
int                       qwen4_test_quant_kernels(const char *kernel_path, char *err, size_t err_bytes);
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s);
int                       qwen4_session_mrope_pos(const Qwen4Session *s);
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s);
int                       qwen4_debug_qsa_select(Qwen4Session *s, int qsa_slot, int pos_q, int32_t *out_sel, int max_sel);
const float              *qwen4_debug_qsa_kpool(const Qwen4Session *s, int qsa_slot, int *out_n_pool);
int                       qwen4_debug_qsa_last_q(const Qwen4Session *s, int qsa_slot, float *out_q_raw512);

#endif /* PSIONIC_QWEN4_ENGINE_H */
