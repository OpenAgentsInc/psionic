/* The Psionic engine contract for Qwen4-35B-A3B (qwen4exp GGUF).
   One server (qwen4-serve.c) and one command-line runner (qwen4-cli.c)
   are written against this header; each GPU backend implements it:
     qwen4-metal.c  Apple Silicon GPUs (psionic/lib/qwen4/kernels.coax -> qwen4-kernels.metal + metal-host.m).
     qwen4-cuda.c   NVIDIA CUDA GPUs on Linux & Windows (psionic/lib/qwen4/kernels-cuda.coax -> qwen4-kernels-cuda.cu/.ptxb + cuda-host.c). */
#ifndef PSIONIC_QWEN4_ENGINE_H
#define PSIONIC_QWEN4_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "l3-cache.h"
#include <stdlib.h>
#include <string.h>
#include "qwen4-gguf.h"
#include "qwen4-tokenizer.h"
#include "qwen4-vision.h"
#include "qwen4-dflash.h"

typedef struct Qwen4Session Qwen4Session;

typedef struct {
    const char *gguf_path;        /* Primary .gguf or shard-00001-of-0000N.gguf */
    const char *kernel_path;      /* qwen4-kernels.metal or qwen4-kernels-cuda.cu/.ptxb */
    const char *mtp_path;         /* Optional companion mtp-*.gguf (NULL/empty to use embedded blk.40 or disable) */
    const char *mmproj_path;      /* Optional companion mmproj-*.gguf (NULL/empty for text-only) */
    int         max_ctx;          /* Max context tokens (e.g. 32768, 65536, 262144; <=0 -> auto) */
    int         draft_k;          /* MTP/DFlash2 draft steps K (0 disables, 1..4 MTP, 1..7 DFlash2) */
    int         disable_qsa;      /* 0 = enable QSA sparse indexer (default), 1 = force dense GQA */
    int         prefix_slots;     /* LRU prefix snapshot slots (<=0 -> default 4, clamped to 1..8) */
    const char *dflash_dir;       /* Optional DFlash2 safetensors directory (NULL -> auto <model_dir>/dflash2) */
    int         no_dflash;        /* 1 = disable DFlash2 auto-discovery / fall back to blk.40 MTP */
    int         prefix_max_tokens;/* Max tokens per KV prefix snapshot (<=0 -> auto up to 262144) */
    int         prefix_vram_mb;   /* G1 VRAM prefix pool budget in MiB (0 = auto, <0 = disable G1) */
    int         prefix_ram_mb;    /* G2 pinned host-RAM prefix pool budget in MiB (0 = auto, <0 = disable G2) */
    int         layer_start;      /* Mode S2 partial-layer split start [0..n_layer), 0 = start */
    int         layer_end;        /* Mode S2 partial-layer split end (0 = full n_layer) */
    const char *safetensors_bundle_dir; /* RC-06 pre-swizzled Hopper-FP8 / Blackwell-NVFP4 bundle dir */
    int         prefill_profile;  /* SYB-08: 0 = exact ("exact-qualification"), 1 = fast-int8 ("workstation-lossy-prefill-int8") */
    const char *cartridge_path;   /* Q4C1 (`psionic#1310`): optionalragged MoE cartridge mounted at open (skips dense 35B MoE VRAM upload) */
    int         cartridge_only;   /* Q4C1: 1 = skip uploading dense 35B MoE experts to GPU VRAM so 16 GB devices stay <= 7.5 GiB */
} Qwen4SessionOpts;

typedef struct {
    float          temperature;
    float          top_p;
    int            top_k;
    float          presence_penalty;
    float          frequency_penalty;
    const int32_t *recent_tokens;
    int            n_recent_tokens;
    /* Additive in-decoder harness controls (psionic#1263 / #1264; all zero = stock decoding) */
    float          min_p;              /* Log-space Min-P floor (0.0 disables) */
    int32_t        close_bias_tok;     /* Optional token ID receiving close_bias_val (e.g. </think>) */
    float          close_bias_val;     /* Additive positive logit bias for close_bias_tok */
    const int32_t *neg_bias_toks;      /* Optional Tier-3 decaying negative bias token IDs */
    const float   *neg_bias_vals;      /* Negative logit deltas matching neg_bias_toks */
    int            n_neg_bias;         /* Number of entries in neg_bias_toks/vals */
    const uint8_t *space_only_mask;    /* Optional [n_vocab] mask of pure-space tokens */
    int            mask_indent;        /* 1 = suppress tokens where space_only_mask[tid] != 0 */
} Qwen4SampleParams;

typedef struct {
    float margin_12;                   /* top1_logit - top2_logit */
    float entropy;                     /* Truncated top-64 Shannon entropy (nats) */
    float p_close;                     /* Exact softmax probability of close_tok_id */
    int   valid;                       /* 1 if signals were populated from live logits */
} Qwen4StepSignals;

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
    int     dflash_loaded;
} Qwen4EngineBudget;

#define QWEN4_HW_MAX_DEVICES 16

typedef struct {
    int     index;
    char    vendor[16];           /* "apple", "nvidia", "amd", "intel", "unknown" */
    char    name[128];
    char    pci_device_id[16];    /* e.g. "0x0000" or "0x2684" */
    char    memory_type[16];      /* "unified" or "discrete" */
    int64_t vram_total_mb;
    int64_t vram_free_mb;
    int64_t vram_used_by_others_mb;
    int     contention_warning;
    int     sm_major;
    int     sm_minor;
    int     apple_family;
    int     integrated_igpu;
    char    interconnect[16];     /* "uma", "nvlink", "pcie_p2p", "pcie", "none" */
    int     interconnect_rank;
    int     supported_by_engine;
    char    diagnostic_code[48];
} Qwen4HwDevice;

typedef struct {
    int           ok;
    char          backend[32];          /* "psionic-metal", "psionic-cuda", or "none" */
    char          device_name[128];
    int           unified_memory;
    int64_t       system_ram_mb;
    int64_t       working_set_mb;
    int           apple_family;
    int64_t       gpu_vram_total_mb;
    int64_t       gpu_vram_free_mb;
    int           sm_major;
    int           sm_minor;
    int           has_nvrtc;
    int           has_ptx;
    int           recommended_ctx;
    char          error[256];

    /* Schema v2 multi-GPU topology, contention, & driver readiness */
    int           schema_version;       /* 2 */
    char          platform[16];         /* "macos", "linux", "wsl2", "windows" */
    char          arch[16];             /* "arm64", "x86_64" */
    char          driver_version[64];
    int           cuda_driver_floor_ok;
    int           n_devices;
    Qwen4HwDevice devices[QWEN4_HW_MAX_DEVICES];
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

/* SYB-01 (`psionic#1282`): Measured D2D copy bandwidth & 4096^3 / 8192^3 FP16 GEMM microprobe. */
typedef struct {
    int     ok;
    char    backend[32];
    char    device_name[128];
    char    gemm_source[32];
    int64_t copy_bytes;
    int64_t usable_gpu_bytes;
    double  bandwidth_gbs;
    double  peak_tflops_4k;
    double  sustained_tflops_8k;
    double  probe_ms;
    char    error[256];
} Qwen4RooflineProbe;

int qwen4_probe_roofline(Qwen4RooflineProbe *out);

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
int                      qwen4_session_hc_dim(const Qwen4Session *s);
int                      qwen4_session_n_layers(const Qwen4Session *s);
int                      qwen4_session_mtp_ready(const Qwen4Session *s);
int                      qwen4_session_dflash_ready(const Qwen4Session *s);
int                      qwen4_session_vision_ready(const Qwen4Session *s);
uint64_t                 qwen4_session_full_vocab_d2h_count(const Qwen4Session *s);

/* SYB-04 (`psionic#1284`) & SYB-08 (`psionic#1287`) backend hooks:
   - qwen4_session_set_spec_bypass(s, 1) enforces 0.0 ms drafter GPU/host bypass when k == 0.
   - qwen4_session_verify_prefill_attn_fallbacks(s) reports any T=2..8 verify fallback to prefill attention (must be 0).
   - qwen4_session_set_prefill_profile(s, profile) selects 0=exact ("exact-qualification") or 1=fast-int8 ("workstation-lossy-prefill-int8").
   - qwen4_session_kernel_cache_telemetry(s, ...) exposes SYB-07 persistent binary-cache hit, compile_ms, and compile_workers. */
void                     qwen4_session_set_spec_bypass(Qwen4Session *s, int bypass_drafter);
uint64_t                 qwen4_session_verify_prefill_attn_fallbacks(const Qwen4Session *s);
void                     qwen4_session_set_prefill_profile(Qwen4Session *s, int prefill_profile);
int                      qwen4_session_get_prefill_profile(const Qwen4Session *s);
void                     qwen4_session_kernel_cache_telemetry(const Qwen4Session *s,
                                                              int *out_cache_hit,
                                                              double *out_compile_ms,
                                                              int *out_compile_workers);

typedef struct {
    int      max_tokens;
    int      active_slots;
    int      g1_slots;
    int      g2_slots;
    int64_t  g1_budget_mb;
    int64_t  g2_budget_mb;
    int64_t  g1_used_mb;
    int64_t  g2_used_mb;
    uint64_t g1_hits;
    uint64_t g2_hits;
    uint64_t misses;
    uint64_t g1_demotions;
    uint64_t g2_promotions;
    uint64_t evictions;
    uint64_t ttl_sweeps;
    uint64_t zdr_zeroings;
    double   last_g1_restore_ms;
    double   last_g2_restore_ms;
} Qwen4PrefixPoolStats;

/* Prefix cache snapshot/restore across ALL stateful Qwen4 subsystems:
   10 QSA KV + 10 QSA raw/pooled indexer + 30 FP32 Gated DeltaNet + 30 conv + blk.1 PLE 9-step conv (+ MTP KV/h_nextn). */
void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens);
int  qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens);
void qwen4_prefix_save_from(Qwen4Session *cache_owner, Qwen4Session *src, const int32_t *tokens, int n_tokens);
int  qwen4_prefix_restore_into(Qwen4Session *cache_owner, Qwen4Session *dst, const int32_t *tokens, int n_tokens);
int  qwen4_prefix_query_match(Qwen4Session *s, const int32_t *tokens, int n_tokens);
void qwen4_prefix_pool_stats(const Qwen4Session *s, Qwen4PrefixPoolStats *out);
void qwen4_prefix_preserve_resident(Qwen4Session *s);
int  qwen4_prefix_slot_count(const Qwen4Session *s);

/* Standard 1D text prefill & single-token decode (M-RoPE pos = (pos, pos, pos)).
   Progress callback returns 0 to continue or non-zero to abort after the completed chunk (returning QWEN4_PREFILL_ABORTED). */
#define QWEN4_PREFILL_ABORTED (-2)
typedef int (*Qwen4PrefillProgressFn)(void *ctx, int done_tokens, int total_tokens, double elapsed_ms);
void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx);

int  qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits);
int  qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits);
int  qwen4_forward_stage(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                         int seq_pos, int n_tokens, int compute_last_logits, float *out_res_hc);
int  qwen4_set_external_logits(Qwen4Session *s, const float *logits, int n_vocab);

/* IR3 (#1195) multi-slot continuous batching (B = 1..8) over shared trunk weights:
   - qwen4_session_open_slot allocates a lightweight per-slot state replica borrowing primary's
     read-only GPU weights, kernels, GGUF/tokenizer, and single-worker execution scratchpad.
   - qwen4_session_fork_state clones hybrid GDN/conv/PLE + QSA KV state from src -> dst for >=64-token prefix fork.
   - qwen4_step_slots steps 1..32 active decode slots in a single 40-layer multi-token GPU pass
     reading all dense, shared-expert, grouped-MoE, and LM-head weights once per iteration. */
int  qwen4_session_open_slot(Qwen4Session *primary, int slot_max_ctx,
                             Qwen4Session **out_slot, char *err, size_t err_bytes);
int  qwen4_session_fork_state(Qwen4Session *dst, const Qwen4Session *src);
int  qwen4_step_slots(Qwen4Session **slots, const int32_t *tokens, int n_slots);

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
int          qwen4_peek_argmax(const Qwen4Session *s, int32_t *out_tok);
int32_t      qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng_state);

/* In-decoder harness zero-sync telemetry & Tier-3 transactional rollback hooks (psionic#1263 / #1264).
   Backends provide strong definitions; qwen4-serve provides weak no-op fallbacks. */
int  qwen4_peek_step_signals(const Qwen4Session *s, int32_t close_tok_id, Qwen4StepSignals *out);
int  qwen4_peek_gdn_anatomy(Qwen4Session *s, int reset_history, float *out_eff_rank, float *out_osc_ratio);
int  qwen4_harness_ckpt_save(Qwen4Session *s, int slot, int seq_pos);
int  qwen4_harness_ckpt_restore(Qwen4Session *s, int slot, int *out_seq_pos);
void qwen4_harness_ckpt_clear(Qwen4Session *s);

/* Runtime inference-only low-rank LoRA overlay (attaches/detaches without reloading base GGUF). */
int         qwen4_session_load_lora(Qwen4Session *s, const char *lora_path, const char *lora_id,
                                    float scale, char *err, size_t err_bytes);
void        qwen4_session_unload_lora(Qwen4Session *s);
const char *qwen4_session_active_lora_id(const Qwen4Session *s);
const char *qwen4_session_active_lora_path(const Qwen4Session *s);
float       qwen4_session_active_lora_scale(const Qwen4Session *s);

/* Q4C1 (`psionic#1310` / `#1311`): Ragged-width 16-channel-tiled sparse MoE cartridge hot-swap,
   zero-FLOP dropped_route_mass telemetry, and zero-SGD activation harvest callback. */
typedef void (*Qwen4MoeHarvestFn)(void *ctx, int il, int n_tokens,
                                  const float *x_ffn_norm, const float *inj_ffn);
void qwen4_set_moe_harvest_cb(Qwen4Session *s, Qwen4MoeHarvestFn fn, void *ctx);

typedef struct {
    float prefill_mean;
    float prefill_p95;
    float early_think_mean;
    float max_layer;
    int   prefill_tokens;
    int   early_think_tokens;
    int   active;
} Qwen4DroppedRouteTelemetry;

typedef struct {
    int      active;
    char     cartridge_id[128];
    char     cartridge_path[1024];
    char     profile[32];
    uint32_t quant_type;
    int64_t  logical_channels;
    int64_t  padded_channels;
    double   pad_ratio;
    int64_t  shard_bytes;
    int      has_shared_down_delta;
    double   last_mount_ms;
} Qwen4CartridgeInfo;

int         qwen4_session_mount_cartridge(Qwen4Session *s, const char *cartridge_path,
                                          const char *cartridge_id_opt, char *err, size_t err_bytes);
void        qwen4_prewarm_cartridge_dir(const char *cartridge_dir);
void        qwen4_session_unmount_cartridge(Qwen4Session *s);
void        qwen4_session_sync_cartridge_slot(Qwen4Session *slot, const Qwen4Session *primary);
const char *qwen4_session_active_cartridge_id(const Qwen4Session *s);
const char *qwen4_session_active_cartridge_path(const Qwen4Session *s);
int         qwen4_session_cartridge_info(const Qwen4Session *s, Qwen4CartridgeInfo *out);
void        qwen4_session_reset_dropped_route_telemetry(Qwen4Session *s);
void        qwen4_session_begin_dropped_route_phase(Qwen4Session *s, int is_decode_phase);
void        qwen4_session_get_dropped_route_telemetry(Qwen4Session *s, Qwen4DroppedRouteTelemetry *out);

/* Additive backend diagnostics, quantization unit verification, and multimodal vision accessors. */
int                       qwen4_test_quant_kernels(const char *kernel_path, char *err, size_t err_bytes);
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s);
int                       qwen4_session_mrope_pos(const Qwen4Session *s);
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s);
int                       qwen4_debug_qsa_select(Qwen4Session *s, int qsa_slot, int pos_q, int32_t *out_sel, int max_sel);
const float              *qwen4_debug_qsa_kpool(const Qwen4Session *s, int qsa_slot, int *out_n_pool);
int                       qwen4_debug_qsa_last_q(const Qwen4Session *s, int qsa_slot, float *out_q_raw512);

/* ---- O(1) 64K-Bucket 3-Gram + 4-Gram Session + Workspace File-Context Drafter (#1177) ---- */

#define QWEN4_WS_DRAFTER_BUCKETS     65536u
#define QWEN4_WS_DRAFTER_MASK        (QWEN4_WS_DRAFTER_BUCKETS - 1u)
#define QWEN4_WS_DRAFTER_PROBES      8u
#define QWEN4_WS_DRAFTER_MAX_TOKENS  262144
#define QWEN4_WS_DRAFTER_MAX_K       12
#define QWEN4_WS_REF_WORKSPACE_BIT   0x80000000u
#define QWEN4_WS_REF_POS_MASK        0x7FFFFFFFu

typedef struct {
    uint32_t tag; /* 0 = empty; non-zero = (uint32_t)(hash >> 32) | 1u */
    uint32_t ref; /* bit 31: 1 = ws_tokens, 0 = session_tokens; bits 0..30: end index of n-gram */
} Qwen4WsHashSlot;

typedef struct {
    Qwen4WsHashSlot *tab4;           /* [65536] open-addressed 4-gram hash table */
    Qwen4WsHashSlot *tab3;           /* [65536] open-addressed 3-gram hash table */
    int32_t         *session_tokens; /* [262144] rolling session token buffer */
    int              session_len;
    int32_t         *ws_tokens;      /* [262144] tokenized workspace file snippets (-1 = file boundary) */
    int              ws_len;
    int              ws_files;
} Qwen4WorkspaceDrafter;

static inline uint64_t qwen4_ws_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t qwen4_ws_hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)(uint32_t)b * 0xc2b2ae3d27d4eb4fULL;
    h ^= (uint64_t)(uint32_t)c * 0x165667b19e3779f9ULL;
    return qwen4_ws_mix64(h);
}

static inline uint64_t qwen4_ws_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)(uint32_t)b * 0xc2b2ae3d27d4eb4fULL;
    h ^= (uint64_t)(uint32_t)c * 0x165667b19e3779f9ULL;
    h ^= (uint64_t)(uint32_t)d * 0x27d4eb2f165667c5ULL;
    return qwen4_ws_mix64(h);
}

static inline void qwen4_ws_slot_put(Qwen4WsHashSlot *tab, uint64_t h, uint32_t ref) {
    uint32_t base = (uint32_t)h & QWEN4_WS_DRAFTER_MASK;
    uint32_t tag = ((uint32_t)(h >> 32)) | 1u;
    /* Insert at most-recent front or overwrite matching tag within bounded O(1) probe window */
    for (uint32_t p = 0; p < QWEN4_WS_DRAFTER_PROBES; p++) {
        uint32_t idx = (base + p) & QWEN4_WS_DRAFTER_MASK;
        if (tab[idx].tag == 0 || tab[idx].tag == tag) {
            tab[idx].tag = tag;
            tab[idx].ref = ref;
            return;
        }
    }
    uint32_t evict = (base + (ref & (QWEN4_WS_DRAFTER_PROBES - 1u))) & QWEN4_WS_DRAFTER_MASK;
    tab[evict].tag = tag;
    tab[evict].ref = ref;
}

static inline void qwen4_ws_index_span(Qwen4WorkspaceDrafter *d, const int32_t *buf,
                                       int start_end_pos, int len, uint32_t ref_flag) {
    if (!d || !buf || len < 3) return;
    int s3 = start_end_pos < 2 ? 2 : start_end_pos;
    for (int i = s3; i + 1 < len; i++) {
        int32_t t0 = buf[i], t1 = buf[i - 1], t2 = buf[i - 2];
        if (t0 < 0 || t1 < 0 || t2 < 0 || buf[i + 1] < 0) continue;
        uint32_t ref = ref_flag | (uint32_t)i;
        qwen4_ws_slot_put(d->tab3, qwen4_ws_hash3(t2, t1, t0), ref);
        if (i >= 3 && buf[i - 3] >= 0) {
            qwen4_ws_slot_put(d->tab4, qwen4_ws_hash4(buf[i - 3], t2, t1, t0), ref);
        }
    }
}

static inline int qwen4_ws_drafter_init(Qwen4WorkspaceDrafter *d) {
    if (!d) return -1;
    memset(d, 0, sizeof(*d));
    d->tab4 = (Qwen4WsHashSlot *)calloc(QWEN4_WS_DRAFTER_BUCKETS, sizeof(Qwen4WsHashSlot));
    d->tab3 = (Qwen4WsHashSlot *)calloc(QWEN4_WS_DRAFTER_BUCKETS, sizeof(Qwen4WsHashSlot));
    d->session_tokens = (int32_t *)malloc((size_t)QWEN4_WS_DRAFTER_MAX_TOKENS * sizeof(int32_t));
    d->ws_tokens = (int32_t *)malloc((size_t)QWEN4_WS_DRAFTER_MAX_TOKENS * sizeof(int32_t));
    if (!d->tab4 || !d->tab3 || !d->session_tokens || !d->ws_tokens) {
        free(d->tab4); free(d->tab3); free(d->session_tokens); free(d->ws_tokens);
        memset(d, 0, sizeof(*d));
        return -1;
    }
    return 0;
}

static inline void qwen4_ws_drafter_free(Qwen4WorkspaceDrafter *d) {
    if (!d) return;
    free(d->tab4);
    free(d->tab3);
    free(d->session_tokens);
    free(d->ws_tokens);
    memset(d, 0, sizeof(*d));
}

static inline void qwen4_ws_drafter_rebuild_all(Qwen4WorkspaceDrafter *d) {
    if (!d || !d->tab4 || !d->tab3) return;
    memset(d->tab4, 0, QWEN4_WS_DRAFTER_BUCKETS * sizeof(Qwen4WsHashSlot));
    memset(d->tab3, 0, QWEN4_WS_DRAFTER_BUCKETS * sizeof(Qwen4WsHashSlot));
    if (d->ws_len >= 4) {
        qwen4_ws_index_span(d, d->ws_tokens, 2, d->ws_len, QWEN4_WS_REF_WORKSPACE_BIT);
    }
    if (d->session_len >= 4) {
        qwen4_ws_index_span(d, d->session_tokens, 2, d->session_len, 0u);
    }
}

static inline void qwen4_ws_drafter_clear_workspace(Qwen4WorkspaceDrafter *d) {
    if (!d || !d->tab4) return;
    d->ws_len = 0;
    d->ws_files = 0;
    qwen4_ws_drafter_rebuild_all(d);
}

static inline void qwen4_ws_drafter_clear_session_secure(Qwen4WorkspaceDrafter *d) {
    if (!d || !d->tab4) return;
    if (d->session_tokens && d->session_len > 0) {
        volatile uint8_t *vp = (volatile uint8_t *)d->session_tokens;
        size_t nb = (size_t)d->session_len * sizeof(int32_t);
        for (size_t i = 0; i < nb; i++) vp[i] = 0u;
    }
    d->session_len = 0;
    qwen4_ws_drafter_rebuild_all(d);
}

static inline void qwen4_ws_drafter_ingest_workspace_tokens(Qwen4WorkspaceDrafter *d,
                                                            const int32_t *tokens, int n_tokens) {
    if (!d || !d->ws_tokens || !tokens || n_tokens <= 0) return;
    if (n_tokens > QWEN4_WS_DRAFTER_MAX_TOKENS - 2) {
        tokens += n_tokens - (QWEN4_WS_DRAFTER_MAX_TOKENS - 2);
        n_tokens = QWEN4_WS_DRAFTER_MAX_TOKENS - 2;
    }
    if (d->ws_len + n_tokens + 1 > QWEN4_WS_DRAFTER_MAX_TOKENS) {
        int keep = QWEN4_WS_DRAFTER_MAX_TOKENS / 2;
        if (keep + n_tokens + 1 > QWEN4_WS_DRAFTER_MAX_TOKENS) {
            keep = QWEN4_WS_DRAFTER_MAX_TOKENS - n_tokens - 1;
        }
        if (keep > 0 && d->ws_len > keep) {
            memmove(d->ws_tokens, d->ws_tokens + (d->ws_len - keep), (size_t)keep * sizeof(int32_t));
            d->ws_len = keep;
        } else {
            d->ws_len = 0;
        }
        memcpy(d->ws_tokens + d->ws_len, tokens, (size_t)n_tokens * sizeof(int32_t));
        d->ws_len += n_tokens;
        d->ws_tokens[d->ws_len++] = -1;
        d->ws_files++;
        qwen4_ws_drafter_rebuild_all(d);
        return;
    }
    int prev_len = d->ws_len;
    memcpy(d->ws_tokens + prev_len, tokens, (size_t)n_tokens * sizeof(int32_t));
    d->ws_len = prev_len + n_tokens;
    d->ws_tokens[d->ws_len++] = -1;
    d->ws_files++;
    qwen4_ws_index_span(d, d->ws_tokens, prev_len + 2, d->ws_len - 1, QWEN4_WS_REF_WORKSPACE_BIT);
}

static inline void qwen4_ws_drafter_ingest_session(Qwen4WorkspaceDrafter *d,
                                                   const int32_t *tokens, int n_tokens) {
    if (!d || !d->session_tokens || !tokens || n_tokens <= 0) return;
    if (n_tokens > QWEN4_WS_DRAFTER_MAX_TOKENS) {
        tokens += n_tokens - QWEN4_WS_DRAFTER_MAX_TOKENS;
        n_tokens = QWEN4_WS_DRAFTER_MAX_TOKENS;
    }
    if (d->session_len > 0 && d->session_len <= n_tokens &&
        memcmp(d->session_tokens, tokens, (size_t)d->session_len * sizeof(int32_t)) == 0) {
        if (d->session_len == n_tokens) return;
        int prev = d->session_len;
        memcpy(d->session_tokens + prev, tokens + prev, (size_t)(n_tokens - prev) * sizeof(int32_t));
        d->session_len = n_tokens;
        qwen4_ws_index_span(d, d->session_tokens, prev > 0 ? (prev - 1) : 2, n_tokens, 0u);
        return;
    }
    for (uint32_t i = 0; i < QWEN4_WS_DRAFTER_BUCKETS; i++) {
        if (d->tab4[i].tag && !(d->tab4[i].ref & QWEN4_WS_REF_WORKSPACE_BIT)) d->tab4[i].tag = 0;
        if (d->tab3[i].tag && !(d->tab3[i].ref & QWEN4_WS_REF_WORKSPACE_BIT)) d->tab3[i].tag = 0;
    }
    memcpy(d->session_tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    d->session_len = n_tokens;
    qwen4_ws_index_span(d, d->session_tokens, 2, n_tokens, 0u);
}

/* O(1) open-addressed 4-gram -> 3-gram lookup returning up to K <= 8 continuation draft tokens. */
static inline int qwen4_ws_drafter_propose(const Qwen4WorkspaceDrafter *d,
                                           const int32_t *ctx_tokens,
                                           int n_ctx,
                                           int32_t current_token,
                                           int max_k,
                                           int32_t *out_draft) {
    if (!d || !d->tab4 || !d->tab3 || !ctx_tokens || n_ctx < 2 || !out_draft || max_k <= 0) return 0;
    if (current_token < 0 || current_token == QWEN4_TOK_IM_END || current_token == QWEN4_TOK_ENDOFTEXT) return 0;
    if (max_k > QWEN4_WS_DRAFTER_MAX_K) max_k = QWEN4_WS_DRAFTER_MAX_K;

    int32_t t0 = current_token;
    int32_t t1 = ctx_tokens[n_ctx - 1];
    int32_t t2 = ctx_tokens[n_ctx - 2];
    if (t1 < 0 || t2 < 0) return 0;

    const int32_t *best_buf = NULL;
    int best_buf_len = 0;
    int best_pos = -1;
    int best_mlen = 0;

    /* 1. Probe 4-gram table first when >= 3 prior context tokens exist */
    if (n_ctx >= 3 && ctx_tokens[n_ctx - 3] >= 0) {
        int32_t t3 = ctx_tokens[n_ctx - 3];
        uint64_t h4 = qwen4_ws_hash4(t3, t2, t1, t0);
        uint32_t b4 = (uint32_t)h4 & QWEN4_WS_DRAFTER_MASK;
        uint32_t tag4 = ((uint32_t)(h4 >> 32)) | 1u;
        for (uint32_t p = 0; p < QWEN4_WS_DRAFTER_PROBES; p++) {
            const Qwen4WsHashSlot *sl = &d->tab4[(b4 + p) & QWEN4_WS_DRAFTER_MASK];
            if (sl->tag != tag4) continue;
            int is_ws = (sl->ref & QWEN4_WS_REF_WORKSPACE_BIT) != 0;
            const int32_t *buf = is_ws ? d->ws_tokens : d->session_tokens;
            int blen = is_ws ? d->ws_len : d->session_len;
            int pos = (int)(sl->ref & QWEN4_WS_REF_POS_MASK);
            if (!is_ws && buf == ctx_tokens && pos >= n_ctx) continue;
            if (pos < 3 || pos + 1 >= blen || buf[pos + 1] < 0) continue;
            if (buf[pos] != t0 || buf[pos - 1] != t1 || buf[pos - 2] != t2 || buf[pos - 3] != t3) continue;
            int mlen = 4;
            while (mlen < 24 && pos >= mlen && n_ctx >= mlen &&
                   buf[pos - mlen] >= 0 && buf[pos - mlen] == ctx_tokens[n_ctx - mlen]) {
                mlen++;
            }
            if (mlen > best_mlen || (mlen == best_mlen && !is_ws && pos > best_pos)) {
                best_mlen = mlen;
                best_buf = buf;
                best_buf_len = blen;
                best_pos = pos;
            }
        }
    }

    /* 2. Fall back to O(1) 3-gram probe when no 4-gram matched */
    if (!best_buf) {
        uint64_t h3 = qwen4_ws_hash3(t2, t1, t0);
        uint32_t b3 = (uint32_t)h3 & QWEN4_WS_DRAFTER_MASK;
        uint32_t tag3 = ((uint32_t)(h3 >> 32)) | 1u;
        for (uint32_t p = 0; p < QWEN4_WS_DRAFTER_PROBES; p++) {
            const Qwen4WsHashSlot *sl = &d->tab3[(b3 + p) & QWEN4_WS_DRAFTER_MASK];
            if (sl->tag != tag3) continue;
            int is_ws = (sl->ref & QWEN4_WS_REF_WORKSPACE_BIT) != 0;
            const int32_t *buf = is_ws ? d->ws_tokens : d->session_tokens;
            int blen = is_ws ? d->ws_len : d->session_len;
            int pos = (int)(sl->ref & QWEN4_WS_REF_POS_MASK);
            if (!is_ws && buf == ctx_tokens && pos >= n_ctx) continue;
            if (pos < 2 || pos + 1 >= blen || buf[pos + 1] < 0) continue;
            if (buf[pos] != t0 || buf[pos - 1] != t1 || buf[pos - 2] != t2) continue;
            best_mlen = 3;
            best_buf = buf;
            best_buf_len = blen;
            best_pos = pos;
            break;
        }
    }

    if (!best_buf || best_pos < 0) return 0;

    int k = 0;
    while (k < max_k && best_pos + 1 + k < best_buf_len) {
        int32_t cand = best_buf[best_pos + 1 + k];
        if (cand < 0 || cand >= QWEN4_VOCAB_SIZE) break;
        out_draft[k++] = cand;
        if (cand == QWEN4_TOK_IM_END || cand == QWEN4_TOK_ENDOFTEXT) break;
    }
    return k;
}

/* Optional backend hooks for raw prefix state serialization & workspace-drafter attachment.
   Backends may provide strong definitions; qwen4-serve provides weak default fallbacks so
   unmodified qwen4-metal.c / qwen4-cuda.c link cleanly across macOS, Linux, and Windows. */
void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d);
void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode);
void qwen4_session_set_request_tier(Qwen4Session *s, int request_tier, int local_kv_reserve_percent);
/* Mandatory slot-retirement GPU zeroization epilogue (RFC-002 §6.2 / #1213):
   overwrites retired KV pages, recurrent states (gdn_ssm/gdn_conv/ple_conv/mtp_h_nextn),
   and scratch activation/logit slabs on completion, error, or cancellation. */
void ps_zero_slot_kv_and_act(Qwen4Session *s);
int  qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms);
int  qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path);
int  qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *data, size_t len, int32_t **out_tokens, int *out_n_tokens);
int  qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens);
void     qwen4_session_set_l3_skip_dram(Qwen4Session *s, int skip_dram_kv);
uint64_t qwen4_session_l3_quant_profile(const Qwen4Session *s);
int      qwen4_l3_commit_session(Qwen4Session *s, PsionicL3Store *store,
                                 const uint8_t model_sha32[32], uint64_t salt_id,
                                 const uint8_t enc_key32[32], int cache_prompt,
                                 const int32_t *tokens, int n_tokens,
                                 int prev_ckpt_tokens, int is_sys_prefix);
int      qwen4_l3_restore_session(Qwen4Session *s, PsionicL3Store *store,
                                  const uint8_t model_sha32[32], uint64_t salt_id,
                                  const uint8_t enc_key32[32], int cache_prompt,
                                  const int32_t *req_tokens, int req_n_tokens,
                                  int *out_restored_tokens);

typedef struct {
    int valid;
    int anchor_slot;
    int full_kv_delta;
    int swa_delta;
    int gdn_slot_delta;
    int swa_floor;
} Qwen4PrefixLockReceipt;

void     qwen4_session_set_hybrid_ckpt_level(Qwen4Session *s, int level);
void     qwen4_session_set_next_save_kind(Qwen4Session *s, int is_fork, int is_endpoint);
void     qwen4_session_set_load_fence(Qwen4Session *s, PsionicLayerDoneCounter *fence);
int      qwen4_session_drain_load_fence(Qwen4Session *s);
Qwen4PrefixLockReceipt qwen4_prefix_lock_matched(Qwen4Session *s, uint64_t salt_id, int cached_tokens);
int      qwen4_prefix_unlock(Qwen4Session *s, Qwen4PrefixLockReceipt receipt);

#endif /* PSIONIC_QWEN4_ENGINE_H */
