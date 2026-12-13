/* Firm reason: 5 (C11 public host API for native Psionic Metal CSM-1B + Mimi 24 kHz + Smart Turn v3.2). */
#ifndef PSIONIC_CSM_ENGINE_H
#define PSIONIC_CSM_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int speaker_id;
    const char *text;           /* UTF-8 transcript of the context turn */
    const float *audio_24k;     /* optional 24 kHz mono f32 audio samples */
    size_t audio_len;
    const int32_t *codes;       /* optional pre-encoded Mimi codes [n_frames * 32] (frame-major) */
    int n_frames;
} CsmSegment;

#define CSM_PERSONA_COUNT 4
#define CSM_BACKBONE_LAYERS 16
#define CSM_BACKBONE_DIM 2048
#define CSM_AUDIO_VOCAB 2051

typedef enum {
    CSM_QUANT_Q8_0     = 0,
    CSM_QUANT_FP8_E4M3 = 1,
    CSM_QUANT_BF16     = 2
} CsmQuantMode;

typedef struct {
    int quant_mode;       /* CsmQuantMode: CSM_QUANT_FP8_E4M3 (1), CSM_QUANT_BF16 (2), CSM_QUANT_Q8_0 (0) */
    int kv_fp8;           /* 1 = FP8 E4M3 KV cache (~2x VRAM savings vs BF16, ~4x vs F32), 0 = F32/BF16 KV */
    int max_slots;        /* concurrent stream KV slots (1..32; 0 = auto: 16 for FP8 KV, 8 for non-FP8 KV) */
    int synthetic_layers; /* >0 = fast in-memory CSM+Mimi fixture for offline unit tests */
} CsmOpenOptions;

typedef struct {
    int speaker_id;             /* 0 (conversational_a / female) or 1 (conversational_b / male) */
    const char *voice;          /* optional voice alias ("sarah", "conversational_a", "conversational_b", "none", ...) */
    const CsmSegment *segments; /* optional explicit multi-turn context segments */
    int num_segments;
    int use_default_prompt;     /* 1 = prepend built-in voice prompt when num_segments == 0 (default 1) */
    float temperature;          /* default 0.9f */
    int topk;                   /* default 50 */
    int max_audio_length_ms;    /* default 15000, max 90000 */
    int stream_chunk_frames;    /* frames per streaming callback (default 4 = 320 ms) */
    uint64_t seed;              /* 0 = random */
    const volatile int *abort_flag;          /* optional non-zero flag for <5 ms barge-in cancel */
    int (*should_abort_fn)(void *abort_ctx); /* optional poll callback; non-zero aborts within <2 ms */
    void *abort_ctx;
    int has_persona_scales;                  /* 1 = apply per-request persona_scales[4] without mutating defaults */
    float persona_scales[CSM_PERSONA_COUNT]; /* [v_deadpan_wit, v_late_night_warmth, v_conviction, v_energy] in [-1.5, +1.5] */
} CsmSpeakOptions;

/* Streaming callback invoked as 24 kHz f32 PCM chunks are decoded by Mimi.
   Return 0 to continue, non-zero to abort generation early. */
typedef int (*CsmAudioChunkFn)(const float *pcm_24k, size_t sample_count, int frame_idx, void *ctx);

typedef struct {
    float *pcm_24k;             /* heap-allocated 24 kHz mono f32 audio (NULL if streamed-only without capture) */
    size_t sample_count;
    int num_frames;
    double ttfa_ms;             /* time to first audio chunk (ms) */
    double prefill_ms;
    double decode_ms;
    double mimi_ms;
    double total_ms;
    double rtf;                 /* total_ms / (audio_duration_ms) */
    int hit_eos;
    int aborted;                /* 1 if cancelled early via barge-in / client disconnect */
    int evicted_segments;       /* oldest Segment[] turns evicted by #authority ring policy */
    int underruns;              /* 0 when every streamed audio chunk met its real-time playback deadline */
    int slot_id;                /* concurrent KV cache slot assigned to this utterance */
} CsmSpeakResult;

typedef struct {
    int prediction;             /* 1 = complete (EOU), 0 = incomplete */
    float probability;          /* sigmoid probability in [0, 1] */
    double mel_ms;
    double infer_ms;
    double total_ms;
} CsmSmartTurnResult;

typedef struct {
    char model[32];             /* "csm-1b" */
    char backend[32];           /* "metal" */
    char device_name[128];
    int loaded;
    int mimi_loaded;
    int smart_turn_loaded;
    size_t weight_bytes;
    size_t resident_bytes;
    double mem_mb;
    double ttfa_ms;
    double rtf;
    uint64_t completed_speaks;
    uint64_t aborted_speaks;
    char active_lora_id[128];
    char active_lora_path[512];
    float active_lora_scale;
    int lora_pairs;
    int cached_prompts;
    float persona_scales[CSM_PERSONA_COUNT];
    int persona_loaded_mask;
    float abliterate_scale;
    int abliterate_loaded;
    char steering_bundle_id[128];
    char weight_dtype[16];      /* "fp8_e4m3", "bf16", or "q8_0" */
    char kv_dtype[16];          /* "fp8_e4m3", "bf16", or "f32" */
    int max_slots;
    int active_slots;
    size_t kv_slot_bytes;
    uint64_t underruns_total;
} CsmEngineInfo;

typedef struct CsmEngine CsmEngine;

/* Open and initialize CSM-1B + Mimi + optional Smart Turn v3.2 on Apple Metal or Linux CUDA. */
CsmEngine *csm_engine_open(
    const char *csm_dir,
    const char *mimi_dir,
    const char *smart_turn_path,  /* optional ONNX file or dir; NULL disables Smart Turn */
    const char *tokenizer_path,   /* optional explicit tokenizer.json; NULL auto-discovers */
    const char *kernel_path,      /* path to csm-kernels.metal (unused on Linux CUDA) */
    char *err,
    size_t errcap
);

CsmEngine *csm_engine_open_ex(
    const char *csm_dir,
    const char *mimi_dir,
    const char *smart_turn_path,
    const char *tokenizer_path,
    const char *kernel_path,
    const CsmOpenOptions *open_opts,
    char *err,
    size_t errcap
);

void csm_engine_close(CsmEngine *eng);
void csm_engine_get_info(CsmEngine *eng, CsmEngineInfo *out_info);
int csm_engine_warmup_prompt(CsmEngine *eng, const char *voice, char *err, size_t errcap);
void csm_engine_request_cancel(CsmEngine *eng);

/* Synthesize speech from text + optional multi-turn Segment[] context.
   If `chunk_cb` is non-NULL, streams 24 kHz PCM chunks as Mimi decodes them.
   Always populates `out_result` (and `pcm_24k` if `capture_pcm != 0`). Thread-safe. */
int csm_engine_speak(
    CsmEngine *eng,
    const char *text,
    const CsmSpeakOptions *opts,
    CsmAudioChunkFn chunk_cb,
    void *chunk_ctx,
    int capture_pcm,
    CsmSpeakResult *out_result,
    char *err,
    size_t errcap
);

void csm_speak_result_free(CsmSpeakResult *res);

/* Mimi standalone roundtrip helpers (for verification and prompt encoding). */
int csm_engine_mimi_encode(
    CsmEngine *eng,
    const float *pcm_24k,
    size_t sample_count,
    int32_t **out_codes,   /* [n_frames * 32], caller frees */
    int *out_frames,
    char *err,
    size_t errcap
);

int csm_engine_mimi_decode(
    CsmEngine *eng,
    const int32_t *codes,  /* [n_frames * 32] */
    int n_frames,
    float **out_pcm_24k,   /* [n_frames * 1920], caller frees */
    size_t *out_samples,
    char *err,
    size_t errcap
);

/* Attention-only (Q/K/V/O) LoRA hot-swap (`gguf_lora_v3` or `.safetensors`) & continuous `scale`. */
int csm_engine_lora_load(
    CsmEngine *eng,
    const char *path,
    const char *id,
    float scale,
    char *err,
    size_t errcap
);

int csm_engine_lora_set_scale(CsmEngine *eng, float scale, char *err, size_t errcap);
void csm_engine_lora_unload(CsmEngine *eng);

/* Zero-reload residual-stream steering vector injection (layer 0..15, dim 2048). */
int csm_engine_set_steering(
    CsmEngine *eng,
    int layer_idx,
    const float *vec_2048,
    float scale,
    char *err,
    size_t errcap
);
void csm_engine_clear_steering(CsmEngine *eng);

/* 4-axis contrast persona steering + Speech Null-Space directional abliteration (middle layers 40%..65%). */
int csm_engine_set_persona_vector(
    CsmEngine *eng,
    int persona_idx,   /* 0..3: deadpan_wit, late_night_warmth, conviction, energy */
    int layer_idx,     /* 0..15 */
    const float *vec_2048,
    char *err,
    size_t errcap
);
int csm_engine_set_persona_scales(
    CsmEngine *eng,
    const float scales[CSM_PERSONA_COUNT],
    char *err,
    size_t errcap
);
int csm_engine_set_abliteration(
    CsmEngine *eng,
    int layer_idx,     /* 0..15, or -1 to only update scale */
    const float *vec_2048,
    float scale,       /* clamped [0.0, 1.5], rejects NaN/Inf */
    char *err,
    size_t errcap
);
int csm_engine_load_steering_bundle(
    CsmEngine *eng,
    const char *path,
    char *err,
    size_t errcap
);
void csm_engine_clear_persona_steering(CsmEngine *eng, int unload_vectors);

/* Extract mean-pooled backbone hidden states [16][2048] and first-frame cb0 logits [2051] on Metal. */
int csm_engine_extract_hidden(
    CsmEngine *eng,
    const char *text,
    const CsmSpeakOptions *opts,
    float out_layer_h[CSM_BACKBONE_LAYERS][CSM_BACKBONE_DIM],
    float out_cb0_logits[CSM_AUDIO_VOCAB],
    char *err,
    size_t errcap
);

/* Smart Turn v3.2 EOU inference on 16 kHz mono f32 audio (<= 25 ms). */
int csm_engine_smart_turn(
    CsmEngine *eng,
    const float *pcm_16k,
    size_t sample_count,
    CsmSmartTurnResult *out_res,
    char *err,
    size_t errcap
);

/* WAV utilities (zero external dependencies):
   Decode PCM 8/16/24/32 or IEEE f32 WAV at any sample rate -> mono f32 at `target_sr`. */
int csm_wav_decode(
    const uint8_t *wav_bytes,
    size_t wav_len,
    int target_sr,
    float **out_samples,
    size_t *out_count,
    char *err,
    size_t errcap
);

/* Encode mono f32 [-1, 1] -> 16-bit PCM RIFF WAV bytes. Caller frees `*out_wav`. */
int csm_wav_encode_pcm16(
    const float *samples,
    size_t sample_count,
    int sample_rate,
    uint8_t **out_wav,
    size_t *out_len
);

/* Write a streaming RIFF WAV header (with `0xFFFFFFFF` unknown length for chunked streaming). */
void csm_wav_write_header(uint8_t hdr[44], uint32_t data_bytes, int sample_rate);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_CSM_ENGINE_H */
