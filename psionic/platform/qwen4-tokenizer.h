/* Exact Qwen4 BPE tokenizer (248,320), segment-gated chat encoder, and
   streaming <think> / XML <tool_call> parser for Psionic Qwen4 serving. */
#ifndef PSIONIC_QWEN4_TOKENIZER_H
#define PSIONIC_QWEN4_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Vocabulary geometry & canonical Qwen4 control token IDs. */
#define QWEN4_VOCAB_SIZE            248320
#define QWEN4_NUM_BASE_TOKENS       248044
#define QWEN4_NUM_SPECIAL_TOKENS    276
#define QWEN4_FIRST_RESERVED_TOKEN  248077

#define QWEN4_TOK_ENDOFTEXT         248044 /* <|endoftext|> */
#define QWEN4_TOK_IM_START          248045 /* <|im_start|> */
#define QWEN4_TOK_IM_END            248046 /* <|im_end|> */
#define QWEN4_TOK_OBJECT_REF_START  248047 /* <|object_ref_start|> */
#define QWEN4_TOK_OBJECT_REF_END    248048 /* <|object_ref_end|> */
#define QWEN4_TOK_BOX_START         248049 /* <|box_start|> */
#define QWEN4_TOK_BOX_END           248050 /* <|box_end|> */
#define QWEN4_TOK_QUAD_START        248051 /* <|quad_start|> */
#define QWEN4_TOK_QUAD_END          248052 /* <|quad_end|> */
#define QWEN4_TOK_VISION_START      248053 /* <|vision_start|> */
#define QWEN4_TOK_VISION_END        248054 /* <|vision_end|> */
#define QWEN4_TOK_VISION_PAD        248055 /* <|vision_pad|> */
#define QWEN4_TOK_IMAGE_PAD         248056 /* <|image_pad|> */
#define QWEN4_TOK_VIDEO_PAD         248057 /* <|video_pad|> */
#define QWEN4_TOK_TOOL_CALL_OPEN    248058 /* <tool_call> */
#define QWEN4_TOK_TOOL_CALL_CLOSE   248059 /* </tool_call> */
#define QWEN4_TOK_FIM_PREFIX        248060 /* <|fim_prefix|> */
#define QWEN4_TOK_FIM_MIDDLE        248061 /* <|fim_middle|> */
#define QWEN4_TOK_FIM_SUFFIX        248062 /* <|fim_suffix|> */
#define QWEN4_TOK_FIM_PAD           248063 /* <|fim_pad|> */
#define QWEN4_TOK_REPO_NAME         248064 /* <|repo_name|> */
#define QWEN4_TOK_FILE_SEP          248065 /* <|file_sep|> */
#define QWEN4_TOK_TOOL_RESP_OPEN    248066 /* <tool_response> */
#define QWEN4_TOK_TOOL_RESP_CLOSE   248067 /* </tool_response> */
#define QWEN4_TOK_THINK_OPEN        248068 /* <think> */
#define QWEN4_TOK_THINK_CLOSE       248069 /* </think> */
#define QWEN4_TOK_AUDIO_START       248070 /* <|audio_start|> */
#define QWEN4_TOK_AUDIO_END         248071 /* <|audio_end|> */
#define QWEN4_TOK_TTS_PAD           248072 /* <tts_pad> */
#define QWEN4_TOK_TTS_TEXT_BOS      248073 /* <tts_text_bos> */
#define QWEN4_TOK_TTS_TEXT_EOD      248074 /* <tts_text_eod> */
#define QWEN4_TOK_TTS_TEXT_BOS_SGL  248075 /* <tts_text_bos_single> */
#define QWEN4_TOK_AUDIO_PAD         248076 /* <|audio_pad|> */
#define QWEN4_TOK_EXEC_CALL_OPEN    248078 /* <exec_call> */
#define QWEN4_TOK_EXEC_CALL_CLOSE   248079 /* </exec_call> */

#define QWEN4_IGNORE_INDEX          (-100)

/* Tri-state option values matching psionic/lib/qwen4/chat-encode.coax. */
#define QWEN4_TRI_NONE              (-1)
#define QWEN4_TRI_FALSE             0
#define QWEN4_TRI_TRUE              1

/* Normalized reasoning_effort codes matching chat-encode.coax. */
#define QWEN4_EFFORT_OFF            0
#define QWEN4_EFFORT_LOW            1
#define QWEN4_EFFORT_HIGH           2
#define QWEN4_EFFORT_XHIGH          3

/* Streaming assistant parser modes matching psionic/lib/qwen4/tool-parse.coax. */
#define QWEN4_PARSE_ADAPTIVE        0 /* <think> was prefilled in generation prompt */
#define QWEN4_PARSE_OFF             1 /* <think></think> was prefilled in generation prompt */
#define QWEN4_PARSE_RAW             2 /* unprefilled assistant body (decides whether <think> starts) */
#define QWEN4_PARSE_NO_TOOLS        4 /* flag: keep literal <tool_call> in content (no tool extraction) */

/* Token-ID-authenticated streaming phase codes matching tool-parse.coax (PBD-01a). */
#define QWEN4_PHASE_RAW_START       0
#define QWEN4_PHASE_THINK           1
#define QWEN4_PHASE_CONTENT         2
#define QWEN4_PHASE_TOOL_CALL       3
#define QWEN4_PHASE_EXEC_CALL       4
#define QWEN4_PHASE_STOP            5

/* Return codes (0 = success, negative = error). */
#define QWEN4_OK                    0
#define QWEN4_ERR_ARG               (-1)
#define QWEN4_ERR_IO                (-2)
#define QWEN4_ERR_FORMAT            (-3)
#define QWEN4_ERR_OOM               (-4)
#define QWEN4_ERR_NOSPC             (-5)
#define QWEN4_ERR_THINKING          (-6)
#define QWEN4_ERR_ROLE              (-7)
#define QWEN4_ERR_CONTENT           (-8)
#define QWEN4_ERR_TOOL              (-9)
#define QWEN4_ERR_JSON              (-10)
#define QWEN4_ERR_INCOMPLETE        (-11)

/* 64-bit FNV-1a GGUF vocabulary+attr+merge fingerprint constants (#authority gguf-admit.coax). */
#define QWEN4_FNV1A_BASIS                0xcbf29ce484222325ULL
#define QWEN4_FNV1A_PRIME                0x00000100000001b3ULL
#define QWEN4_VERIFIED_GGUF_FINGERPRINT  0x858fa09a695c91cfULL
#define QWEN35_VERIFIED_GGUF_FINGERPRINT 0xc2803fa7246573efULL

typedef struct {
    uint64_t hash;
    int32_t  id; /* -1 = empty slot */
} Qwen4HashSlot;

typedef struct {
    uint8_t       *arena;             /* contiguous raw bytes for all 248,320 tokens */
    size_t         arena_size;
    uint32_t      *tok_off;           /* [QWEN4_VOCAB_SIZE] byte offset into arena */
    uint16_t      *tok_len;           /* [QWEN4_VOCAB_SIZE] byte length */
    uint8_t       *tok_type;          /* [QWEN4_VOCAB_SIZE] 1=base, 3=special, 5=reserved */
    Qwen4HashSlot *bpe_table;         /* open-addressed raw_bytes -> id=rank for 0..248043 */
    uint32_t       bpe_mask;          /* power-of-two capacity - 1 */
    Qwen4HashSlot *special_table;     /* open-addressed literal -> id for 248044..248319 */
    uint32_t       special_mask;
    uint32_t       vocab_size;        /* 248320 */
    uint32_t       num_base_tokens;   /* 248044 */
    uint32_t       n_merges;          /* 247587 when loaded from GGUF, else 0 */
    uint16_t       max_tok_bytes;     /* max raw byte length among base tokens (128) */
    uint16_t       max_special_bytes; /* max literal byte length among special tokens */
    int32_t        eos_id;            /* 248046 (<|im_end|>) */
    int32_t        pad_id;            /* 248044 (<|endoftext|>) */
    uint64_t       vocab_fingerprint; /* 64-bit FNV-1a over (pre, tokens, canonical attrs, merges) */
    uint64_t       canary_elapsed_ns; /* load-time HF canary verification wall time in nanoseconds */
    uint8_t        fingerprint_verified; /* 1 when vocab_fingerprint matches pinned Qwen4/Qwen3.5 GGUF */
    uint8_t        canary_verified;   /* 1 when all 8 load-time HF golden canary probes matched */
    char           pre_name[32];      /* GGUF tokenizer.ggml.pre (e.g. "qwen4" or "qwen35") */
} Qwen4Tokenizer;

/* Streaming UTF-8 decoder holding up to 3 incomplete multi-byte prefix bytes across token steps. */
typedef struct {
    uint8_t pending[4];
    uint8_t pending_len;
} Qwen4Utf8Decoder;

typedef struct {
    int         add_generation_prompt; /* 0 or 1 */
    int         enable_thinking;       /* QWEN4_TRI_NONE / FALSE / TRUE */
    const char *reasoning_effort;      /* NULL or "" or "off" | "low" | "high" | "xhigh" */
    int         preserve_thinking;     /* QWEN4_TRI_NONE (default true) / FALSE / TRUE */
} Qwen4ChatOptions;

typedef struct {
    size_t off;
    size_t len;
    int    allow_special;
    int    trainable;
} Qwen4EncodedSegment;

typedef struct {
    char   *name;
    char   *arguments_json;
    int32_t open_token_id;
    int32_t close_token_id;
} Qwen4ToolCall;

/* Non-owning view into Qwen4StreamParser's internal buffers valid until the next push/finish/free. */
typedef struct {
    const char          *reasoning;
    size_t               reasoning_len;
    const char          *content;
    size_t               content_len;
    const Qwen4ToolCall *calls;
    size_t               n_calls;
    int                  incomplete;
    int                  phase_changed;
    int                  from_phase;
    int                  to_phase;
    int32_t              phase_token_id;
    int64_t              phase_seq;
    int                  exec_closed;
    int32_t              exec_open_token_id;
    int32_t              exec_close_token_id;
} Qwen4ParseDelta;

typedef struct {
    int64_t          phase;
    int64_t          cursor;
    int64_t          content_base;
    int64_t          emitted_calls;
    int              incomplete;
    int              no_tools;
    Qwen4Utf8Decoder utf8;
    char            *acc;
    size_t           acc_len;
    size_t           acc_cap;
    char            *tools_json;
    size_t           tools_len;
    void            *jnodes_buf;
    size_t           jnodes_cap;
    Qwen4ToolCall   *delta_calls;
    size_t           delta_calls_len;
    size_t           delta_calls_cap;
    int64_t          tok_seq;
    int              tok_in_tool_span;
    int              tok_mode_active;
    size_t           tok_span_start;
} Qwen4StreamParser;

typedef struct {
    int            has_reasoning;
    char          *reasoning_content; /* NUL-terminated when has_reasoning != 0, else NULL */
    int            has_content;
    char          *content;           /* NUL-terminated when has_content != 0, else NULL */
    Qwen4ToolCall *tool_calls;
    size_t         n_tool_calls;
} Qwen4ParsedMessage;

/* --- Loader & lifecycle --- */
uint8_t qwen4_gguf_token_attr_class(int32_t gguf_token_type);
int  qwen4_tokenizer_verify_hf_canary(const Qwen4Tokenizer *tok, char *err, size_t err_cap);
int  qwen4_tokenizer_load_gguf_mem(Qwen4Tokenizer *tok, const uint8_t *data, size_t size,
                                   char *err, size_t err_cap);
int  qwen4_tokenizer_load_gguf(Qwen4Tokenizer *tok, const char *gguf_path,
                               char *err, size_t err_cap);
int  qwen4_tokenizer_load_tiktoken(Qwen4Tokenizer *tok, const char *tiktoken_path,
                                   char *err, size_t err_cap);
void qwen4_tokenizer_free(Qwen4Tokenizer *tok);
void qwen4_tokenizer_tls_scratch_stats(uint64_t *out_grow_allocs,
                                       uint64_t *out_reuse_hits,
                                       uint64_t *out_transient_allocs);
void qwen4_tokenizer_tls_scratch_free(void);

/* --- Segment tokenization & UTF-8 detokenization --- */
int  qwen4_tokenize_segment(const Qwen4Tokenizer *tok, const char *text, size_t text_len,
                            int allow_special, int32_t *out_ids, size_t out_cap, size_t *out_len);
int  qwen4_tokenize_segment_alloc(const Qwen4Tokenizer *tok, const char *text, size_t text_len,
                                  int allow_special, int32_t **out_ids, size_t *out_len);

int  qwen4_tokenizer_token_bytes(const Qwen4Tokenizer *tok, int32_t id,
                                 const uint8_t **out_bytes, size_t *out_len);
int  qwen4_tokenizer_is_stop(const Qwen4Tokenizer *tok, int32_t id);

void   qwen4_utf8_decoder_init(Qwen4Utf8Decoder *dec);
size_t qwen4_utf8_decoder_push(Qwen4Utf8Decoder *dec, const uint8_t *bytes, size_t len,
                               int is_final, char *out, size_t out_cap);

int  qwen4_tokenizer_decode_step(const Qwen4Tokenizer *tok, Qwen4Utf8Decoder *dec,
                                 int32_t id, int skip_special,
                                 char *out, size_t out_cap, size_t *out_len);
int  qwen4_tokenizer_decode_flush(Qwen4Utf8Decoder *dec,
                                  char *out, size_t out_cap, size_t *out_len);
int  qwen4_tokenizer_decode(const Qwen4Tokenizer *tok, const int32_t *ids, size_t n_ids,
                            int skip_special, char *out, size_t out_cap, size_t *out_len);
int  qwen4_tokenizer_decode_alloc(const Qwen4Tokenizer *tok, const int32_t *ids, size_t n_ids,
                                  int skip_special, char **out_str, size_t *out_len);

/* --- Chat encoding (backed by #authority psionic/lib/qwen4/chat-encode.coax) --- */
Qwen4ChatOptions qwen4_chat_options_default(void);
const char      *qwen4_effort_name(int effort_code);
int              qwen4_parse_mode_for_effort(int effort_code);

int  qwen4_normalize_thinking_controls(int enable_thinking, const char *reasoning_effort,
                                       int *out_effort);

int  qwen4_encode_chat_segments(const char *messages_json, size_t messages_len,
                                const char *tools_json, size_t tools_len,
                                const Qwen4ChatOptions *opts,
                                Qwen4EncodedSegment **out_segs, size_t *out_seg_count,
                                char **out_render_buf, size_t *out_render_len,
                                int *out_effort, char *err, size_t err_cap);

int  qwen4_encode_chat_tokens(const Qwen4Tokenizer *tok,
                              const char *messages_json, size_t messages_len,
                              const char *tools_json, size_t tools_len,
                              const Qwen4ChatOptions *opts,
                              int32_t **out_ids, int32_t **out_labels, size_t *out_len,
                              int *out_effort, char *err, size_t err_cap);

/* --- Streaming think + XML <tool_call> parser (backed by #authority tool-parse.coax) --- */
const char *qwen4_phase_name(int phase);
size_t qwen4_partial_open_suffix(const char *s, size_t len, size_t from, const char *tag);

int  qwen4_stream_parser_init(Qwen4StreamParser *sp, int parse_mode,
                              const char *tools_json, size_t tools_len);
int  qwen4_stream_parser_push_text(Qwen4StreamParser *sp, const char *text, size_t text_len,
                                   Qwen4ParseDelta *out_delta, char *err, size_t err_cap);
int  qwen4_stream_parser_push_token(Qwen4StreamParser *sp, const Qwen4Tokenizer *tok,
                                    int32_t token_id, Qwen4ParseDelta *out_delta,
                                    char *err, size_t err_cap);
int  qwen4_stream_parser_finish(Qwen4StreamParser *sp, Qwen4ParseDelta *out_delta,
                                char *err, size_t err_cap);
void qwen4_stream_parser_free(Qwen4StreamParser *sp);

/* --- Token-ID assistant response parser matching encoding_qwen4.py parse_assistant_response_ids --- */
int  qwen4_parse_assistant_ids(const Qwen4Tokenizer *tok,
                               const int32_t *ids, size_t n_ids,
                               const char *tools_json, size_t tools_len,
                               Qwen4ParsedMessage *out_msg,
                               char *err, size_t err_cap);
int  qwen4_parse_assistant_tokens(const Qwen4Tokenizer *tok,
                                  const int32_t *ids, size_t n_ids,
                                  const char *tools_json, size_t tools_len,
                                  Qwen4ParsedMessage *out_msg,
                                  char *err, size_t err_cap);
void qwen4_parsed_message_free(Qwen4ParsedMessage *msg);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_QWEN4_TOKENIZER_H */
