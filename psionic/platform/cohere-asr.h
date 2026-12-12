/* Firm reason: 5 (thin C11 host API for pure-Coax Cohere Transcribe 2 engine and Metal/CUDA kernels). */
#ifndef PSIONIC_COHERE_ASR_H
#define PSIONIC_COHERE_ASR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    COHERE_ASR_QUANT_BF16 = 0,
    COHERE_ASR_QUANT_Q8_0 = 1,
    COHERE_ASR_QUANT_FP8  = 2
} CohereAsrQuant;

typedef struct {
    int clean_mode;           /* 1 = <|clean|>, 0 = <|verbatim|> */
    int punctuation;          /* 1 = <|pnc|>, 0 = <|nopnc|> */
    const char *language;     /* NULL / "" / "auto" -> <|unklang|>, else 2-letter code */
    int word_timestamps;      /* 1 = compute aux_ctc + boundary_head word timestamps */
    int max_tokens;           /* 0 -> default 512 */
} CohereAsrOptions;

typedef struct {
    char *word;               /* UTF-8 word text */
    double start_s;           /* word start in seconds */
    double end_s;             /* word end in seconds */
} CohereAsrWord;

typedef struct {
    char *text;               /* UTF-8 transcript (heap-allocated; free with cohere_asr_result_free) */
    CohereAsrWord *words;     /* optional array of timed words */
    size_t word_count;
    int token_count;
    double audio_seconds;
    double mel_ms;
    double encode_ms;
    double decode_ms;
    double align_ms;
    double total_ms;
} CohereAsrResult;

typedef struct {
    char model_variant[32];   /* "cohere-transcribe-2.0-nano" or "cohere-transcribe-2.0" */
    char backend[32];         /* "metal" or "cuda" */
    char quant[16];           /* "bf16", "q8_0", or "fp8" */
    int loaded;
    int enc_dim;
    int enc_layers;
    int dec_layers;
    size_t weight_bytes;
    size_t resident_bytes;
    int has_alignment_head;
    int has_fp8_scales;
} CohereAsrInfo;

typedef struct CohereAsrEngine CohereAsrEngine;

/* Create an engine handle bound to `model_dir` (containing model.safetensors, tokenizer.json, etc.).
   If `load_immediately != 0`, loads weights and GPU pipelines immediately. */
CohereAsrEngine *cohere_asr_open(
    const char *model_dir,
    const char *kernel_path,
    CohereAsrQuant quant,
    int load_immediately,
    char *err,
    size_t errcap
);

/* Ensure weights & GPU buffers are loaded (thread-safe; no-op if already loaded). */
int cohere_asr_ensure_loaded(CohereAsrEngine *eng, char *err, size_t errcap);

/* Release resident model weights & GPU scratch while keeping handle/path ready for reload. */
void cohere_asr_unload(CohereAsrEngine *eng);

/* Destroy engine handle and free all resources. */
void cohere_asr_close(CohereAsrEngine *eng);

/* Query current model metadata, backend, and loaded/memory state. */
void cohere_asr_get_info(CohereAsrEngine *eng, CohereAsrInfo *out_info);

/* Transcribe mono 16 kHz float32 samples in [-1, 1]. Thread-safe (serialized internally). */
int cohere_asr_transcribe(
    CohereAsrEngine *eng,
    const float *samples,
    size_t sample_count,
    const CohereAsrOptions *opts,
    CohereAsrResult *out_result,
    char *err,
    size_t errcap
);

/* Decode a WAV buffer (PCM 8/16/24/32 or IEEE f32, mono or multi-channel, any sample rate -> 16 kHz mono f32).
   Caller frees `*out_samples`. */
int cohere_asr_decode_wav(
    const uint8_t *wav_bytes,
    size_t wav_len,
    float **out_samples,
    size_t *out_count,
    char *err,
    size_t errcap
);

/* Free buffers owned by `res`. */
void cohere_asr_result_free(CohereAsrResult *res);

/* ---- Live Streaming Chunk Prefixing & Long-File Hallucination Guard (IE-15 / Ch. 6.3) ---- */

typedef struct {
    int    is_hallucination;      /* 1 if WPM > 320 or compression_ratio_x100 > 240 */
    int    wpm;                   /* estimated words per minute */
    int    compression_ratio_x100;/* gzip-free trigram/repeat compression proxy * 100 */
    int    recommended_retry;     /* 1 = re-chunk / higher temperature retry */
} CohereAsrQualityMetrics;

/* Evaluate transcript quality for runaway WPM (> 320) or repetitive hallucination loops
   (compression_ratio_x100 > 240, matching runtime/gateway/voice-cluster-policy.coax). */
int cohere_asr_check_hallucination(
    const char *text,
    double audio_seconds,
    int attempt,
    int max_attempts,
    CohereAsrQualityMetrics *out_metrics
);

/* Transcribe a single live VAD chunk with optional sequential prefix context carry-over
   (target < 200 ms single-chunk RTT over WebSocket). */
int cohere_asr_transcribe_live_chunk(
    CohereAsrEngine *eng,
    const float *samples_16k,
    size_t sample_count,
    const char *prev_prefix_text,
    const CohereAsrOptions *opts,
    CohereAsrResult *out_result,
    CohereAsrQualityMetrics *out_quality,
    char *err,
    size_t errcap
);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_COHERE_ASR_H */
