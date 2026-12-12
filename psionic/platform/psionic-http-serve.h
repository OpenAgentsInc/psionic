/* Firm reason: 5 (shared C11 OpenAI /v1/completions, /v1/lora, and health JSON helpers for qwen4-serve and inkling-serve). */
#ifndef PSIONIC_HTTP_SERVE_H
#define PSIONIC_HTTP_SERVE_H

#include <stddef.h>
#include <stdint.h>
#include "psionic-prefix-pool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PS_COMP_MAX_STOPS     8
#define PS_COMP_MAX_LOGPROBS  20
#define PS_LOGPROB_TEXT_CAP   128

/* Growable NUL-terminated UTF-8 / JSON string builder. */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} PsJsonBuf;

int  ps_jbuf_reserve(PsJsonBuf *b, size_t extra);
int  ps_jbuf_append(PsJsonBuf *b, const char *s, size_t n);
int  ps_jbuf_adds(PsJsonBuf *b, const char *s);
int  ps_jbuf_addc(PsJsonBuf *b, char c);
int  ps_jbuf_addf(PsJsonBuf *b, const char *fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
;
/* Appends a JSON string literal including surrounding quotes, escaping control/invalid UTF-8 bytes. */
int  ps_jbuf_add_json_str(PsJsonBuf *b, const char *s, size_t n);
void ps_jbuf_free(PsJsonBuf *b);

/* Extract "<id>" from a "ckpt:<id>" model string. Returns 1 if extracted, 0 otherwise. */
int  ps_extract_ckpt_lora_id(const char *model, char *out_id, size_t out_cap);

/* ---- OpenAI POST /v1/completions Request ---- */

typedef struct {
    char    *model;
    char    *lora_id;
    char    *prompt_text;
    size_t   prompt_text_len;
    int32_t *prompt_ids;
    int      prompt_ids_len;
    int      has_prompt_text;
    int      has_prompt_ids;
    int      max_tokens;
    float    temperature;
    float    top_p;
    int      top_k;
    float    presence_penalty;
    float    frequency_penalty;
    int      stream;
    int      echo;
    int      has_logprobs; /* 1 if logprobs was explicitly requested (0..20) */
    int      logprobs;     /* 0..PS_COMP_MAX_LOGPROBS */
    char    *stops[PS_COMP_MAX_STOPS];
    size_t   stop_lens[PS_COMP_MAX_STOPS];
    int      n_stops;
    int      cache_prompt;
    int      has_seed;
    uint64_t seed;
    char    *cache_salt;
} PsCompletionsReq;

/* Parse an OpenAI /v1/completions JSON body into *out. Returns 0 on success, -1 on error. */
int  ps_parse_completions_req(const char *json, size_t json_len,
                              PsCompletionsReq *out, char *err, size_t err_cap);
void ps_completions_req_free(PsCompletionsReq *req);

/* ---- Token Logprobs Computation & OpenAI /v1/completions Formatting ---- */

typedef struct {
    int32_t token_id;
    float   logprob;
    char    text[PS_LOGPROB_TEXT_CAP];
} PsLogprobEntry;

typedef struct {
    int32_t        chosen_id;
    int            has_logprob; /* 0 => emit null for token_logprobs & top_logprobs (e.g. echo tok 0) */
    float          chosen_logprob;
    char           chosen_text[PS_LOGPROB_TEXT_CAP];
    int            text_offset;
    int            n_top;
    PsLogprobEntry top[PS_COMP_MAX_LOGPROBS];
} PsTokenLogprob;

typedef struct {
    int prompt_tokens;
    int completion_tokens;
    int cached_tokens;
} PsCompUsage;

/* Callback to decode a single token ID into UTF-8 piece text (returns byte length >= 0). */
typedef int (*PsDecodeTokenFn)(const void *ctx, int32_t tok_id, char *out, int cap);

/* Compute exact log-softmax logprob for chosen_id and top-K (0..20) highest-logprob tokens.
   Returns 0 on success, -1 on invalid arguments. */
int ps_compute_token_logprobs(const float *logits,
                              int vocab_size,
                              int32_t chosen_id,
                              int top_k,
                              int text_offset,
                              PsDecodeTokenFn decode_fn,
                              const void *decode_ctx,
                              PsTokenLogprob *out);

/* Format one OpenAI /v1/completions SSE data payload JSON (object: "text_completion").
   Does NOT prepend "data: " or trailing "\n\n"; caller frames the SSE event. */
int ps_format_completions_sse_chunk(PsJsonBuf *out,
                                    const char *req_id,
                                    int64_t created,
                                    const char *model,
                                    const char *text,
                                    size_t text_len,
                                    const PsTokenLogprob *opt_lp,
                                    const char *finish_reason,
                                    const PsCompUsage *opt_usage);

/* Format a complete non-streaming OpenAI /v1/completions JSON response (object: "text_completion"). */
int ps_format_completions_json(PsJsonBuf *out,
                               const char *req_id,
                               int64_t created,
                               const char *model,
                               const char *text,
                               size_t text_len,
                               const PsTokenLogprob *lps,
                               int n_lps,
                               const char *finish_reason,
                               const PsCompUsage *usage);

/* ---- Stop Sequence Helpers ---- */

/* Find the earliest match of any stop string in text[0..text_len).
   Returns 1 if found (setting *out_match_pos to byte offset), 0 otherwise. */
int ps_find_stop_sequence(const char *text, size_t text_len,
                          const char *const *stops, const size_t *stop_lens, int n_stops,
                          size_t *out_match_pos);

/* Return number of trailing bytes in text[0..text_len) that could be a prefix of a stop string. */
size_t ps_max_stop_prefix_holdback(const char *text, size_t text_len,
                                   const char *const *stops, const size_t *stop_lens, int n_stops);

/* ---- POST /v1/lora Admin Request ---- */

typedef enum {
    PS_LORA_ACTION_NONE     = 0,
    PS_LORA_ACTION_LOAD     = 1,
    PS_LORA_ACTION_UNLOAD   = 2,
    PS_LORA_ACTION_LIST     = 3,
    PS_LORA_ACTION_PREFETCH = 4
} PsLoraAdminAction;

typedef struct {
    PsLoraAdminAction action;
    char             *lora_id;
    char             *path;
    char             *manifest_path;
    float             scale;
} PsLoraAdminReq;

/* Parse POST /v1/lora JSON body ("load" | "unload" | "list" | "prefetch"). Returns 0 on success, -1 on error. */
int  ps_parse_lora_admin_req(const char *json, size_t json_len,
                             PsLoraAdminReq *out, char *err, size_t err_cap);
void ps_lora_admin_req_free(PsLoraAdminReq *req);

/* ---- Shared GET /health Capability Extension Helper ---- */

typedef struct {
    const char              *model_family;          /* "qwen4" | "inkling2_mini" | "inkling2_mini_base" */
    const char              *base_model;            /* optional base model identifier */
    int                      supports_completions;  /* 1 */
    int                      supports_vision;       /* 0 or 1 */
    int                      supports_dynamic_lora; /* 1 */
    const char *const       *warm_loras;            /* resident/warm LoRA IDs */
    int                      n_warm_loras;
    const PsPrefixPoolStats *prefix_pool_stats;     /* optional; NULL omits prefix_pool_stats object */
} PsHealthCapabilities;

/* Appends leading-comma capability fields (",\"model_family\":...,\"supports_completions\":...")
   suitable for splicing right before the closing '}' of a GET /health JSON payload. */
int ps_format_health_capabilities_fields(PsJsonBuf *out, const PsHealthCapabilities *cap);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_HTTP_SERVE_H */
