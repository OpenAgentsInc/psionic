/* Exact Qwen4 BPE tokenizer (248,320), segment-gated chat encoder, and
   streaming <think> / XML <tool_call> parser for Psionic Qwen4 serving. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-tokenizer.h"
#include "bpe-stream-chunk.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* ==========================================================================
 * Coax #authority ABI declarations (chat-encode.coax & tool-parse.coax)
 * ========================================================================== */

typedef struct {
    const char *data;
    int64_t     count;
} qwen4_coax_str;

typedef struct {
    int64_t kind;
    int64_t from;
    int64_t to;
    int64_t key_from;
    int64_t key_to;
    int64_t first;
    int64_t next;
    int64_t count;
} qwen4_coax_jvnode;

typedef struct {
    int64_t off;
    int64_t len;
    _Bool   allow_special;
    _Bool   trainable;
} qwen4_coax_seg;

typedef struct {
    int64_t name_off;
    int64_t name_len;
    int64_t args_off;
    int64_t args_len;
} qwen4_coax_call_span;

typedef struct {
    int64_t phase;
    int64_t cursor;
    int64_t content_base;
    int64_t emitted_calls;
    _Bool   incomplete;
    _Bool   no_tools;
} qwen4_coax_parse_state;

typedef struct {
    int64_t reasoning_off;
    int64_t reasoning_len;
    int64_t content_off;
    int64_t content_len;
    int64_t new_calls;
    int64_t err;
} qwen4_coax_step_out;

typedef struct {
    int64_t phase;
    int64_t seq;
    _Bool   in_tool_span;
    _Bool   incomplete;
    _Bool   no_tools;
} qwen4_coax_token_state;

typedef struct {
    int64_t disp;
    int64_t from_phase;
    int64_t to_phase;
    int64_t token_id;
    int64_t seq;
    int64_t open_token_id;
    int64_t close_token_id;
    _Bool   phase_changed;
} qwen4_coax_token_step_out;

typedef struct { qwen4_coax_jvnode         *data; int64_t count; } qwen4_v_jvnode;
typedef struct { qwen4_coax_seg            *data; int64_t count; } qwen4_v_seg;
typedef struct { qwen4_coax_call_span      *data; int64_t count; } qwen4_v_call_span;
typedef struct { qwen4_coax_parse_state    *data; int64_t count; } qwen4_v_parse_state;
typedef struct { qwen4_coax_step_out       *data; int64_t count; } qwen4_v_step_out;
typedef struct { qwen4_coax_token_state    *data; int64_t count; } qwen4_v_token_state;
typedef struct { qwen4_coax_token_step_out *data; int64_t count; } qwen4_v_token_step_out;
typedef struct { uint8_t                   *data; int64_t count; } qwen4_v_u8;
typedef struct { int64_t                   *data; int64_t count; } qwen4_v_s64;

_Static_assert(sizeof(qwen4_coax_jvnode) == 64, "JvNode ABI layout");
_Static_assert(sizeof(qwen4_coax_seg) == 24, "Q4Seg ABI layout");
_Static_assert(sizeof(qwen4_coax_call_span) == 32, "Q4ToolCallSpan ABI layout");
_Static_assert(sizeof(qwen4_coax_parse_state) == 40, "Q4ParseState ABI layout");
_Static_assert(sizeof(qwen4_coax_step_out) == 48, "Q4StepOut ABI layout");
_Static_assert(sizeof(qwen4_coax_token_state) == 24, "Q4TokenStreamState ABI layout");
_Static_assert(sizeof(qwen4_coax_token_step_out) == 64, "Q4TokenStepOut ABI layout");

extern int64_t q4_normalize_thinking(int64_t enable_mode, qwen4_coax_str effort);
extern int64_t q4_chat_encode_json(
    qwen4_coax_str messages_json,
    qwen4_coax_str tools_json,
    _Bool add_generation_prompt,
    int64_t enable_thinking_mode,
    qwen4_coax_str reasoning_effort,
    int64_t preserve_thinking_mode,
    qwen4_v_jvnode jnodes,
    qwen4_v_seg out_segs,
    qwen4_v_u8 out_bytes,
    qwen4_v_s64 out_seg_count,
    qwen4_v_s64 out_byte_count,
    qwen4_v_s64 out_effort);

extern int64_t q4p_partial_suffix(qwen4_coax_str s, int64_t from, qwen4_coax_str tag);
extern int64_t q4_parse_init(qwen4_v_parse_state st, int64_t mode);
extern int64_t q4_parse_step(
    qwen4_v_parse_state st,
    qwen4_coax_str acc,
    qwen4_coax_str tools_json,
    _Bool is_final,
    qwen4_v_jvnode jnodes,
    qwen4_v_call_span out_calls,
    qwen4_v_u8 out_call_bytes,
    qwen4_v_step_out out_step);
extern int64_t q4_token_stream_init(qwen4_v_token_state st, int64_t mode);
extern int64_t q4_token_stream_step(
    qwen4_v_token_state st,
    int64_t token_id,
    _Bool is_stop,
    qwen4_v_token_step_out out);
extern int64_t q4_token_stream_finish(qwen4_v_token_state st);
extern int64_t q4_parse_authenticated_tool_span(
    qwen4_coax_str inner,
    qwen4_coax_str tools_json,
    qwen4_v_jvnode jnodes,
    qwen4_v_u8 out_call_bytes,
    qwen4_v_call_span out_span);

/* Coax error constants from chat-encode.coax & tool-parse.coax. */
enum {
    Q4C_OK           = 0,
    Q4C_ERR_EFFORT   = 1,
    Q4C_ERR_CONFLICT = 2,
    Q4C_ERR_ROLE     = 3,
    Q4C_ERR_JSON     = 4,
    Q4C_ERR_PART     = 5,
    Q4C_ERR_TOOL     = 6,
    Q4C_ERR_ARGS     = 7,
    Q4C_ERR_CAP      = 8
};

enum {
    Q4P_OK         = 0,
    Q4P_ERR_MODE   = 1,
    Q4P_ERR_JSON   = 2,
    Q4P_ERR_CAP    = 3,
    Q4P_ERR_FORMAT = 5
};

enum {
    Q4P_DISP_NONE         = 0,
    Q4P_DISP_EMIT_THINK   = 1,
    Q4P_DISP_EMIT_CONTENT = 2,
    Q4P_DISP_ACCUM_TOOL   = 3,
    Q4P_DISP_CLOSE_TOOL   = 4,
    Q4P_DISP_ACCUM_EXEC   = 5,
    Q4P_DISP_CLOSE_EXEC   = 6,
    Q4P_DISP_STOP         = 7
};

/* ==========================================================================
 * Canonical Qwen4 special tokens (248044..248076) & Unicode PAT_STR tables
 * ========================================================================== */

static const char *const k_qwen4_known_specials[33] = {
    "<|endoftext|>",         /* 248044 */
    "<|im_start|>",          /* 248045 */
    "<|im_end|>",            /* 248046 */
    "<|object_ref_start|>",  /* 248047 */
    "<|object_ref_end|>",    /* 248048 */
    "<|box_start|>",         /* 248049 */
    "<|box_end|>",           /* 248050 */
    "<|quad_start|>",        /* 248051 */
    "<|quad_end|>",          /* 248052 */
    "<|vision_start|>",      /* 248053 */
    "<|vision_end|>",        /* 248054 */
    "<|vision_pad|>",        /* 248055 */
    "<|image_pad|>",         /* 248056 */
    "<|video_pad|>",         /* 248057 */
    "<tool_call>",           /* 248058 */
    "</tool_call>",          /* 248059 */
    "<|fim_prefix|>",        /* 248060 */
    "<|fim_middle|>",        /* 248061 */
    "<|fim_suffix|>",        /* 248062 */
    "<|fim_pad|>",           /* 248063 */
    "<|repo_name|>",         /* 248064 */
    "<|file_sep|>",          /* 248065 */
    "<tool_response>",       /* 248066 */
    "</tool_response>",      /* 248067 */
    "<think>",               /* 248068 */
    "</think>",              /* 248069 */
    "<|audio_start|>",       /* 248070 */
    "<|audio_end|>",         /* 248071 */
    "<tts_pad>",             /* 248072 */
    "<tts_text_bos>",        /* 248073 */
    "<tts_text_eod>",        /* 248074 */
    "<tts_text_bos_single>", /* 248075 */
    "<|audio_pad|>"          /* 248076 */
};

/* Pre-tokenizer Unicode categories matching tiktoken's Unicode tables:
 *   0 = OTHER ([^\s\p{L}\p{M}\p{N}])
 *   1 = CRLF  ([\r\n])
 *   2 = WS    (\s excluding \r and \n)
 *   3 = LM    ([\p{L}\p{M}])
 *   4 = N     (\p{N})
 */
enum {
    QWEN4_CAT_OTHER = 0,
    QWEN4_CAT_CRLF  = 1,
    QWEN4_CAT_WS    = 2,
    QWEN4_CAT_LM    = 3,
    QWEN4_CAT_N     = 4
};

/* Packed (cat << 21) | start_cp run table across U+0000..U+10FFFF (1,731 runs). */
static const uint32_t k_qwen4_ucats[1731] = {
    0x0000000u, 0x0400009u, 0x020000au, 0x040000bu, 0x020000du, 0x000000eu, 0x0400020u, 0x0000021u,
    0x0800030u, 0x000003au, 0x0600041u, 0x000005bu, 0x0600061u, 0x000007bu, 0x0400085u, 0x0000086u,
    0x04000a0u, 0x00000a1u, 0x06000aau, 0x00000abu, 0x08000b2u, 0x00000b4u, 0x06000b5u, 0x00000b6u,
    0x08000b9u, 0x06000bau, 0x00000bbu, 0x08000bcu, 0x00000bfu, 0x06000c0u, 0x00000d7u, 0x06000d8u,
    0x00000f7u, 0x06000f8u, 0x00002c2u, 0x06002c6u, 0x00002d2u, 0x06002e0u, 0x00002e5u, 0x06002ecu,
    0x00002edu, 0x06002eeu, 0x00002efu, 0x0600300u, 0x0000375u, 0x0600376u, 0x0000378u, 0x060037au,
    0x000037eu, 0x060037fu, 0x0000380u, 0x0600386u, 0x0000387u, 0x0600388u, 0x000038bu, 0x060038cu,
    0x000038du, 0x060038eu, 0x00003a2u, 0x06003a3u, 0x00003f6u, 0x06003f7u, 0x0000482u, 0x0600483u,
    0x0000530u, 0x0600531u, 0x0000557u, 0x0600559u, 0x000055au, 0x0600560u, 0x0000589u, 0x0600591u,
    0x00005beu, 0x06005bfu, 0x00005c0u, 0x06005c1u, 0x00005c3u, 0x06005c4u, 0x00005c6u, 0x06005c7u,
    0x00005c8u, 0x06005d0u, 0x00005ebu, 0x06005efu, 0x00005f3u, 0x0600610u, 0x000061bu, 0x0600620u,
    0x0800660u, 0x000066au, 0x060066eu, 0x00006d4u, 0x06006d5u, 0x00006ddu, 0x06006dfu, 0x00006e9u,
    0x06006eau, 0x08006f0u, 0x06006fau, 0x00006fdu, 0x06006ffu, 0x0000700u, 0x0600710u, 0x000074bu,
    0x060074du, 0x00007b2u, 0x08007c0u, 0x06007cau, 0x00007f6u, 0x06007fau, 0x00007fbu, 0x06007fdu,
    0x00007feu, 0x0600800u, 0x000082eu, 0x0600840u, 0x000085cu, 0x0600860u, 0x000086bu, 0x0600870u,
    0x0000888u, 0x0600889u, 0x000088fu, 0x0600897u, 0x00008e2u, 0x06008e3u, 0x0000964u, 0x0800966u,
    0x0000970u, 0x0600971u, 0x0000984u, 0x0600985u, 0x000098du, 0x060098fu, 0x0000991u, 0x0600993u,
    0x00009a9u, 0x06009aau, 0x00009b1u, 0x06009b2u, 0x00009b3u, 0x06009b6u, 0x00009bau, 0x06009bcu,
    0x00009c5u, 0x06009c7u, 0x00009c9u, 0x06009cbu, 0x00009cfu, 0x06009d7u, 0x00009d8u, 0x06009dcu,
    0x00009deu, 0x06009dfu, 0x00009e4u, 0x08009e6u, 0x06009f0u, 0x00009f2u, 0x08009f4u, 0x00009fau,
    0x06009fcu, 0x00009fdu, 0x06009feu, 0x00009ffu, 0x0600a01u, 0x0000a04u, 0x0600a05u, 0x0000a0bu,
    0x0600a0fu, 0x0000a11u, 0x0600a13u, 0x0000a29u, 0x0600a2au, 0x0000a31u, 0x0600a32u, 0x0000a34u,
    0x0600a35u, 0x0000a37u, 0x0600a38u, 0x0000a3au, 0x0600a3cu, 0x0000a3du, 0x0600a3eu, 0x0000a43u,
    0x0600a47u, 0x0000a49u, 0x0600a4bu, 0x0000a4eu, 0x0600a51u, 0x0000a52u, 0x0600a59u, 0x0000a5du,
    0x0600a5eu, 0x0000a5fu, 0x0800a66u, 0x0600a70u, 0x0000a76u, 0x0600a81u, 0x0000a84u, 0x0600a85u,
    0x0000a8eu, 0x0600a8fu, 0x0000a92u, 0x0600a93u, 0x0000aa9u, 0x0600aaau, 0x0000ab1u, 0x0600ab2u,
    0x0000ab4u, 0x0600ab5u, 0x0000abau, 0x0600abcu, 0x0000ac6u, 0x0600ac7u, 0x0000acau, 0x0600acbu,
    0x0000aceu, 0x0600ad0u, 0x0000ad1u, 0x0600ae0u, 0x0000ae4u, 0x0800ae6u, 0x0000af0u, 0x0600af9u,
    0x0000b00u, 0x0600b01u, 0x0000b04u, 0x0600b05u, 0x0000b0du, 0x0600b0fu, 0x0000b11u, 0x0600b13u,
    0x0000b29u, 0x0600b2au, 0x0000b31u, 0x0600b32u, 0x0000b34u, 0x0600b35u, 0x0000b3au, 0x0600b3cu,
    0x0000b45u, 0x0600b47u, 0x0000b49u, 0x0600b4bu, 0x0000b4eu, 0x0600b55u, 0x0000b58u, 0x0600b5cu,
    0x0000b5eu, 0x0600b5fu, 0x0000b64u, 0x0800b66u, 0x0000b70u, 0x0600b71u, 0x0800b72u, 0x0000b78u,
    0x0600b82u, 0x0000b84u, 0x0600b85u, 0x0000b8bu, 0x0600b8eu, 0x0000b91u, 0x0600b92u, 0x0000b96u,
    0x0600b99u, 0x0000b9bu, 0x0600b9cu, 0x0000b9du, 0x0600b9eu, 0x0000ba0u, 0x0600ba3u, 0x0000ba5u,
    0x0600ba8u, 0x0000babu, 0x0600baeu, 0x0000bbau, 0x0600bbeu, 0x0000bc3u, 0x0600bc6u, 0x0000bc9u,
    0x0600bcau, 0x0000bceu, 0x0600bd0u, 0x0000bd1u, 0x0600bd7u, 0x0000bd8u, 0x0800be6u, 0x0000bf3u,
    0x0600c00u, 0x0000c0du, 0x0600c0eu, 0x0000c11u, 0x0600c12u, 0x0000c29u, 0x0600c2au, 0x0000c3au,
    0x0600c3cu, 0x0000c45u, 0x0600c46u, 0x0000c49u, 0x0600c4au, 0x0000c4eu, 0x0600c55u, 0x0000c57u,
    0x0600c58u, 0x0000c5bu, 0x0600c5du, 0x0000c5eu, 0x0600c60u, 0x0000c64u, 0x0800c66u, 0x0000c70u,
    0x0800c78u, 0x0000c7fu, 0x0600c80u, 0x0000c84u, 0x0600c85u, 0x0000c8du, 0x0600c8eu, 0x0000c91u,
    0x0600c92u, 0x0000ca9u, 0x0600caau, 0x0000cb4u, 0x0600cb5u, 0x0000cbau, 0x0600cbcu, 0x0000cc5u,
    0x0600cc6u, 0x0000cc9u, 0x0600ccau, 0x0000cceu, 0x0600cd5u, 0x0000cd7u, 0x0600cddu, 0x0000cdfu,
    0x0600ce0u, 0x0000ce4u, 0x0800ce6u, 0x0000cf0u, 0x0600cf1u, 0x0000cf4u, 0x0600d00u, 0x0000d0du,
    0x0600d0eu, 0x0000d11u, 0x0600d12u, 0x0000d45u, 0x0600d46u, 0x0000d49u, 0x0600d4au, 0x0000d4fu,
    0x0600d54u, 0x0800d58u, 0x0600d5fu, 0x0000d64u, 0x0800d66u, 0x0000d79u, 0x0600d7au, 0x0000d80u,
    0x0600d81u, 0x0000d84u, 0x0600d85u, 0x0000d97u, 0x0600d9au, 0x0000db2u, 0x0600db3u, 0x0000dbcu,
    0x0600dbdu, 0x0000dbeu, 0x0600dc0u, 0x0000dc7u, 0x0600dcau, 0x0000dcbu, 0x0600dcfu, 0x0000dd5u,
    0x0600dd6u, 0x0000dd7u, 0x0600dd8u, 0x0000de0u, 0x0800de6u, 0x0000df0u, 0x0600df2u, 0x0000df4u,
    0x0600e01u, 0x0000e3bu, 0x0600e40u, 0x0000e4fu, 0x0800e50u, 0x0000e5au, 0x0600e81u, 0x0000e83u,
    0x0600e84u, 0x0000e85u, 0x0600e86u, 0x0000e8bu, 0x0600e8cu, 0x0000ea4u, 0x0600ea5u, 0x0000ea6u,
    0x0600ea7u, 0x0000ebeu, 0x0600ec0u, 0x0000ec5u, 0x0600ec6u, 0x0000ec7u, 0x0600ec8u, 0x0000ecfu,
    0x0800ed0u, 0x0000edau, 0x0600edcu, 0x0000ee0u, 0x0600f00u, 0x0000f01u, 0x0600f18u, 0x0000f1au,
    0x0800f20u, 0x0000f34u, 0x0600f35u, 0x0000f36u, 0x0600f37u, 0x0000f38u, 0x0600f39u, 0x0000f3au,
    0x0600f3eu, 0x0000f48u, 0x0600f49u, 0x0000f6du, 0x0600f71u, 0x0000f85u, 0x0600f86u, 0x0000f98u,
    0x0600f99u, 0x0000fbdu, 0x0600fc6u, 0x0000fc7u, 0x0601000u, 0x0801040u, 0x000104au, 0x0601050u,
    0x0801090u, 0x060109au, 0x000109eu, 0x06010a0u, 0x00010c6u, 0x06010c7u, 0x00010c8u, 0x06010cdu,
    0x00010ceu, 0x06010d0u, 0x00010fbu, 0x06010fcu, 0x0001249u, 0x060124au, 0x000124eu, 0x0601250u,
    0x0001257u, 0x0601258u, 0x0001259u, 0x060125au, 0x000125eu, 0x0601260u, 0x0001289u, 0x060128au,
    0x000128eu, 0x0601290u, 0x00012b1u, 0x06012b2u, 0x00012b6u, 0x06012b8u, 0x00012bfu, 0x06012c0u,
    0x00012c1u, 0x06012c2u, 0x00012c6u, 0x06012c8u, 0x00012d7u, 0x06012d8u, 0x0001311u, 0x0601312u,
    0x0001316u, 0x0601318u, 0x000135bu, 0x060135du, 0x0001360u, 0x0801369u, 0x000137du, 0x0601380u,
    0x0001390u, 0x06013a0u, 0x00013f6u, 0x06013f8u, 0x00013feu, 0x0601401u, 0x000166du, 0x060166fu,
    0x0401680u, 0x0601681u, 0x000169bu, 0x06016a0u, 0x00016ebu, 0x08016eeu, 0x06016f1u, 0x00016f9u,
    0x0601700u, 0x0001716u, 0x060171fu, 0x0001735u, 0x0601740u, 0x0001754u, 0x0601760u, 0x000176du,
    0x060176eu, 0x0001771u, 0x0601772u, 0x0001774u, 0x0601780u, 0x00017d4u, 0x06017d7u, 0x00017d8u,
    0x06017dcu, 0x00017deu, 0x08017e0u, 0x00017eau, 0x08017f0u, 0x00017fau, 0x060180bu, 0x000180eu,
    0x060180fu, 0x0801810u, 0x000181au, 0x0601820u, 0x0001879u, 0x0601880u, 0x00018abu, 0x06018b0u,
    0x00018f6u, 0x0601900u, 0x000191fu, 0x0601920u, 0x000192cu, 0x0601930u, 0x000193cu, 0x0801946u,
    0x0601950u, 0x000196eu, 0x0601970u, 0x0001975u, 0x0601980u, 0x00019acu, 0x06019b0u, 0x00019cau,
    0x08019d0u, 0x00019dbu, 0x0601a00u, 0x0001a1cu, 0x0601a20u, 0x0001a5fu, 0x0601a60u, 0x0001a7du,
    0x0601a7fu, 0x0801a80u, 0x0001a8au, 0x0801a90u, 0x0001a9au, 0x0601aa7u, 0x0001aa8u, 0x0601ab0u,
    0x0001acfu, 0x0601b00u, 0x0001b4du, 0x0801b50u, 0x0001b5au, 0x0601b6bu, 0x0001b74u, 0x0601b80u,
    0x0801bb0u, 0x0601bbau, 0x0001bf4u, 0x0601c00u, 0x0001c38u, 0x0801c40u, 0x0001c4au, 0x0601c4du,
    0x0801c50u, 0x0601c5au, 0x0001c7eu, 0x0601c80u, 0x0001c8bu, 0x0601c90u, 0x0001cbbu, 0x0601cbdu,
    0x0001cc0u, 0x0601cd0u, 0x0001cd3u, 0x0601cd4u, 0x0001cfbu, 0x0601d00u, 0x0001f16u, 0x0601f18u,
    0x0001f1eu, 0x0601f20u, 0x0001f46u, 0x0601f48u, 0x0001f4eu, 0x0601f50u, 0x0001f58u, 0x0601f59u,
    0x0001f5au, 0x0601f5bu, 0x0001f5cu, 0x0601f5du, 0x0001f5eu, 0x0601f5fu, 0x0001f7eu, 0x0601f80u,
    0x0001fb5u, 0x0601fb6u, 0x0001fbdu, 0x0601fbeu, 0x0001fbfu, 0x0601fc2u, 0x0001fc5u, 0x0601fc6u,
    0x0001fcdu, 0x0601fd0u, 0x0001fd4u, 0x0601fd6u, 0x0001fdcu, 0x0601fe0u, 0x0001fedu, 0x0601ff2u,
    0x0001ff5u, 0x0601ff6u, 0x0001ffdu, 0x0402000u, 0x000200bu, 0x0402028u, 0x000202au, 0x040202fu,
    0x0002030u, 0x040205fu, 0x0002060u, 0x0802070u, 0x0602071u, 0x0002072u, 0x0802074u, 0x000207au,
    0x060207fu, 0x0802080u, 0x000208au, 0x0602090u, 0x000209du, 0x06020d0u, 0x00020f1u, 0x0602102u,
    0x0002103u, 0x0602107u, 0x0002108u, 0x060210au, 0x0002114u, 0x0602115u, 0x0002116u, 0x0602119u,
    0x000211eu, 0x0602124u, 0x0002125u, 0x0602126u, 0x0002127u, 0x0602128u, 0x0002129u, 0x060212au,
    0x000212eu, 0x060212fu, 0x000213au, 0x060213cu, 0x0002140u, 0x0602145u, 0x000214au, 0x060214eu,
    0x000214fu, 0x0802150u, 0x0602183u, 0x0802185u, 0x000218au, 0x0802460u, 0x000249cu, 0x08024eau,
    0x0002500u, 0x0802776u, 0x0002794u, 0x0602c00u, 0x0002ce5u, 0x0602cebu, 0x0002cf4u, 0x0802cfdu,
    0x0002cfeu, 0x0602d00u, 0x0002d26u, 0x0602d27u, 0x0002d28u, 0x0602d2du, 0x0002d2eu, 0x0602d30u,
    0x0002d68u, 0x0602d6fu, 0x0002d70u, 0x0602d7fu, 0x0002d97u, 0x0602da0u, 0x0002da7u, 0x0602da8u,
    0x0002dafu, 0x0602db0u, 0x0002db7u, 0x0602db8u, 0x0002dbfu, 0x0602dc0u, 0x0002dc7u, 0x0602dc8u,
    0x0002dcfu, 0x0602dd0u, 0x0002dd7u, 0x0602dd8u, 0x0002ddfu, 0x0602de0u, 0x0002e00u, 0x0602e2fu,
    0x0002e30u, 0x0403000u, 0x0003001u, 0x0603005u, 0x0803007u, 0x0003008u, 0x0803021u, 0x060302au,
    0x0003030u, 0x0603031u, 0x0003036u, 0x0803038u, 0x060303bu, 0x000303du, 0x0603041u, 0x0003097u,
    0x0603099u, 0x000309bu, 0x060309du, 0x00030a0u, 0x06030a1u, 0x00030fbu, 0x06030fcu, 0x0003100u,
    0x0603105u, 0x0003130u, 0x0603131u, 0x000318fu, 0x0803192u, 0x0003196u, 0x06031a0u, 0x00031c0u,
    0x06031f0u, 0x0003200u, 0x0803220u, 0x000322au, 0x0803248u, 0x0003250u, 0x0803251u, 0x0003260u,
    0x0803280u, 0x000328au, 0x08032b1u, 0x00032c0u, 0x0603400u, 0x0004dc0u, 0x0604e00u, 0x000a48du,
    0x060a4d0u, 0x000a4feu, 0x060a500u, 0x000a60du, 0x060a610u, 0x080a620u, 0x060a62au, 0x000a62cu,
    0x060a640u, 0x000a673u, 0x060a674u, 0x000a67eu, 0x060a67fu, 0x080a6e6u, 0x060a6f0u, 0x000a6f2u,
    0x060a717u, 0x000a720u, 0x060a722u, 0x000a789u, 0x060a78bu, 0x000a7ceu, 0x060a7d0u, 0x000a7d2u,
    0x060a7d3u, 0x000a7d4u, 0x060a7d5u, 0x000a7ddu, 0x060a7f2u, 0x000a828u, 0x060a82cu, 0x000a82du,
    0x080a830u, 0x000a836u, 0x060a840u, 0x000a874u, 0x060a880u, 0x000a8c6u, 0x080a8d0u, 0x000a8dau,
    0x060a8e0u, 0x000a8f8u, 0x060a8fbu, 0x000a8fcu, 0x060a8fdu, 0x080a900u, 0x060a90au, 0x000a92eu,
    0x060a930u, 0x000a954u, 0x060a960u, 0x000a97du, 0x060a980u, 0x000a9c1u, 0x060a9cfu, 0x080a9d0u,
    0x000a9dau, 0x060a9e0u, 0x080a9f0u, 0x060a9fau, 0x000a9ffu, 0x060aa00u, 0x000aa37u, 0x060aa40u,
    0x000aa4eu, 0x080aa50u, 0x000aa5au, 0x060aa60u, 0x000aa77u, 0x060aa7au, 0x000aac3u, 0x060aadbu,
    0x000aadeu, 0x060aae0u, 0x000aaf0u, 0x060aaf2u, 0x000aaf7u, 0x060ab01u, 0x000ab07u, 0x060ab09u,
    0x000ab0fu, 0x060ab11u, 0x000ab17u, 0x060ab20u, 0x000ab27u, 0x060ab28u, 0x000ab2fu, 0x060ab30u,
    0x000ab5bu, 0x060ab5cu, 0x000ab6au, 0x060ab70u, 0x000abebu, 0x060abecu, 0x000abeeu, 0x080abf0u,
    0x000abfau, 0x060ac00u, 0x000d7a4u, 0x060d7b0u, 0x000d7c7u, 0x060d7cbu, 0x000d7fcu, 0x060f900u,
    0x000fa6eu, 0x060fa70u, 0x000fadau, 0x060fb00u, 0x000fb07u, 0x060fb13u, 0x000fb18u, 0x060fb1du,
    0x000fb29u, 0x060fb2au, 0x000fb37u, 0x060fb38u, 0x000fb3du, 0x060fb3eu, 0x000fb3fu, 0x060fb40u,
    0x000fb42u, 0x060fb43u, 0x000fb45u, 0x060fb46u, 0x000fbb2u, 0x060fbd3u, 0x000fd3eu, 0x060fd50u,
    0x000fd90u, 0x060fd92u, 0x000fdc8u, 0x060fdf0u, 0x000fdfcu, 0x060fe00u, 0x000fe10u, 0x060fe20u,
    0x000fe30u, 0x060fe70u, 0x000fe75u, 0x060fe76u, 0x000fefdu, 0x080ff10u, 0x000ff1au, 0x060ff21u,
    0x000ff3bu, 0x060ff41u, 0x000ff5bu, 0x060ff66u, 0x000ffbfu, 0x060ffc2u, 0x000ffc8u, 0x060ffcau,
    0x000ffd0u, 0x060ffd2u, 0x000ffd8u, 0x060ffdau, 0x000ffddu, 0x0610000u, 0x001000cu, 0x061000du,
    0x0010027u, 0x0610028u, 0x001003bu, 0x061003cu, 0x001003eu, 0x061003fu, 0x001004eu, 0x0610050u,
    0x001005eu, 0x0610080u, 0x00100fbu, 0x0810107u, 0x0010134u, 0x0810140u, 0x0010179u, 0x081018au,
    0x001018cu, 0x06101fdu, 0x00101feu, 0x0610280u, 0x001029du, 0x06102a0u, 0x00102d1u, 0x06102e0u,
    0x08102e1u, 0x00102fcu, 0x0610300u, 0x0810320u, 0x0010324u, 0x061032du, 0x0810341u, 0x0610342u,
    0x081034au, 0x001034bu, 0x0610350u, 0x001037bu, 0x0610380u, 0x001039eu, 0x06103a0u, 0x00103c4u,
    0x06103c8u, 0x00103d0u, 0x08103d1u, 0x00103d6u, 0x0610400u, 0x001049eu, 0x08104a0u, 0x00104aau,
    0x06104b0u, 0x00104d4u, 0x06104d8u, 0x00104fcu, 0x0610500u, 0x0010528u, 0x0610530u, 0x0010564u,
    0x0610570u, 0x001057bu, 0x061057cu, 0x001058bu, 0x061058cu, 0x0010593u, 0x0610594u, 0x0010596u,
    0x0610597u, 0x00105a2u, 0x06105a3u, 0x00105b2u, 0x06105b3u, 0x00105bau, 0x06105bbu, 0x00105bdu,
    0x06105c0u, 0x00105f4u, 0x0610600u, 0x0010737u, 0x0610740u, 0x0010756u, 0x0610760u, 0x0010768u,
    0x0610780u, 0x0010786u, 0x0610787u, 0x00107b1u, 0x06107b2u, 0x00107bbu, 0x0610800u, 0x0010806u,
    0x0610808u, 0x0010809u, 0x061080au, 0x0010836u, 0x0610837u, 0x0010839u, 0x061083cu, 0x001083du,
    0x061083fu, 0x0010856u, 0x0810858u, 0x0610860u, 0x0010877u, 0x0810879u, 0x0610880u, 0x001089fu,
    0x08108a7u, 0x00108b0u, 0x06108e0u, 0x00108f3u, 0x06108f4u, 0x00108f6u, 0x08108fbu, 0x0610900u,
    0x0810916u, 0x001091cu, 0x0610920u, 0x001093au, 0x0610980u, 0x00109b8u, 0x08109bcu, 0x06109beu,
    0x08109c0u, 0x00109d0u, 0x08109d2u, 0x0610a00u, 0x0010a04u, 0x0610a05u, 0x0010a07u, 0x0610a0cu,
    0x0010a14u, 0x0610a15u, 0x0010a18u, 0x0610a19u, 0x0010a36u, 0x0610a38u, 0x0010a3bu, 0x0610a3fu,
    0x0810a40u, 0x0010a49u, 0x0610a60u, 0x0810a7du, 0x0010a7fu, 0x0610a80u, 0x0810a9du, 0x0010aa0u,
    0x0610ac0u, 0x0010ac8u, 0x0610ac9u, 0x0010ae7u, 0x0810aebu, 0x0010af0u, 0x0610b00u, 0x0010b36u,
    0x0610b40u, 0x0010b56u, 0x0810b58u, 0x0610b60u, 0x0010b73u, 0x0810b78u, 0x0610b80u, 0x0010b92u,
    0x0810ba9u, 0x0010bb0u, 0x0610c00u, 0x0010c49u, 0x0610c80u, 0x0010cb3u, 0x0610cc0u, 0x0010cf3u,
    0x0810cfau, 0x0610d00u, 0x0010d28u, 0x0810d30u, 0x0010d3au, 0x0810d40u, 0x0610d4au, 0x0010d66u,
    0x0610d69u, 0x0010d6eu, 0x0610d6fu, 0x0010d86u, 0x0810e60u, 0x0010e7fu, 0x0610e80u, 0x0010eaau,
    0x0610eabu, 0x0010eadu, 0x0610eb0u, 0x0010eb2u, 0x0610ec2u, 0x0010ec5u, 0x0610efcu, 0x0810f1du,
    0x0610f27u, 0x0010f28u, 0x0610f30u, 0x0810f51u, 0x0010f55u, 0x0610f70u, 0x0010f86u, 0x0610fb0u,
    0x0810fc5u, 0x0010fccu, 0x0610fe0u, 0x0010ff7u, 0x0611000u, 0x0011047u, 0x0811052u, 0x0611070u,
    0x0011076u, 0x061107fu, 0x00110bbu, 0x06110c2u, 0x00110c3u, 0x06110d0u, 0x00110e9u, 0x08110f0u,
    0x00110fau, 0x0611100u, 0x0011135u, 0x0811136u, 0x0011140u, 0x0611144u, 0x0011148u, 0x0611150u,
    0x0011174u, 0x0611176u, 0x0011177u, 0x0611180u, 0x00111c5u, 0x06111c9u, 0x00111cdu, 0x06111ceu,
    0x08111d0u, 0x06111dau, 0x00111dbu, 0x06111dcu, 0x00111ddu, 0x08111e1u, 0x00111f5u, 0x0611200u,
    0x0011212u, 0x0611213u, 0x0011238u, 0x061123eu, 0x0011242u, 0x0611280u, 0x0011287u, 0x0611288u,
    0x0011289u, 0x061128au, 0x001128eu, 0x061128fu, 0x001129eu, 0x061129fu, 0x00112a9u, 0x06112b0u,
    0x00112ebu, 0x08112f0u, 0x00112fau, 0x0611300u, 0x0011304u, 0x0611305u, 0x001130du, 0x061130fu,
    0x0011311u, 0x0611313u, 0x0011329u, 0x061132au, 0x0011331u, 0x0611332u, 0x0011334u, 0x0611335u,
    0x001133au, 0x061133bu, 0x0011345u, 0x0611347u, 0x0011349u, 0x061134bu, 0x001134eu, 0x0611350u,
    0x0011351u, 0x0611357u, 0x0011358u, 0x061135du, 0x0011364u, 0x0611366u, 0x001136du, 0x0611370u,
    0x0011375u, 0x0611380u, 0x001138au, 0x061138bu, 0x001138cu, 0x061138eu, 0x001138fu, 0x0611390u,
    0x00113b6u, 0x06113b7u, 0x00113c1u, 0x06113c2u, 0x00113c3u, 0x06113c5u, 0x00113c6u, 0x06113c7u,
    0x00113cbu, 0x06113ccu, 0x00113d4u, 0x06113e1u, 0x00113e3u, 0x0611400u, 0x001144bu, 0x0811450u,
    0x001145au, 0x061145eu, 0x0011462u, 0x0611480u, 0x00114c6u, 0x06114c7u, 0x00114c8u, 0x08114d0u,
    0x00114dau, 0x0611580u, 0x00115b6u, 0x06115b8u, 0x00115c1u, 0x06115d8u, 0x00115deu, 0x0611600u,
    0x0011641u, 0x0611644u, 0x0011645u, 0x0811650u, 0x001165au, 0x0611680u, 0x00116b9u, 0x08116c0u,
    0x00116cau, 0x08116d0u, 0x00116e4u, 0x0611700u, 0x001171bu, 0x061171du, 0x001172cu, 0x0811730u,
    0x001173cu, 0x0611740u, 0x0011747u, 0x0611800u, 0x001183bu, 0x06118a0u, 0x08118e0u, 0x00118f3u,
    0x06118ffu, 0x0011907u, 0x0611909u, 0x001190au, 0x061190cu, 0x0011914u, 0x0611915u, 0x0011917u,
    0x0611918u, 0x0011936u, 0x0611937u, 0x0011939u, 0x061193bu, 0x0011944u, 0x0811950u, 0x001195au,
    0x06119a0u, 0x00119a8u, 0x06119aau, 0x00119d8u, 0x06119dau, 0x00119e2u, 0x06119e3u, 0x00119e5u,
    0x0611a00u, 0x0011a3fu, 0x0611a47u, 0x0011a48u, 0x0611a50u, 0x0011a9au, 0x0611a9du, 0x0011a9eu,
    0x0611ab0u, 0x0011af9u, 0x0611bc0u, 0x0011be1u, 0x0811bf0u, 0x0011bfau, 0x0611c00u, 0x0011c09u,
    0x0611c0au, 0x0011c37u, 0x0611c38u, 0x0011c41u, 0x0811c50u, 0x0011c6du, 0x0611c72u, 0x0011c90u,
    0x0611c92u, 0x0011ca8u, 0x0611ca9u, 0x0011cb7u, 0x0611d00u, 0x0011d07u, 0x0611d08u, 0x0011d0au,
    0x0611d0bu, 0x0011d37u, 0x0611d3au, 0x0011d3bu, 0x0611d3cu, 0x0011d3eu, 0x0611d3fu, 0x0011d48u,
    0x0811d50u, 0x0011d5au, 0x0611d60u, 0x0011d66u, 0x0611d67u, 0x0011d69u, 0x0611d6au, 0x0011d8fu,
    0x0611d90u, 0x0011d92u, 0x0611d93u, 0x0011d99u, 0x0811da0u, 0x0011daau, 0x0611ee0u, 0x0011ef7u,
    0x0611f00u, 0x0011f11u, 0x0611f12u, 0x0011f3bu, 0x0611f3eu, 0x0011f43u, 0x0811f50u, 0x0611f5au,
    0x0011f5bu, 0x0611fb0u, 0x0011fb1u, 0x0811fc0u, 0x0011fd5u, 0x0612000u, 0x001239au, 0x0812400u,
    0x001246fu, 0x0612480u, 0x0012544u, 0x0612f90u, 0x0012ff1u, 0x0613000u, 0x0013430u, 0x0613440u,
    0x0013456u, 0x0613460u, 0x00143fbu, 0x0614400u, 0x0014647u, 0x0616100u, 0x0816130u, 0x001613au,
    0x0616800u, 0x0016a39u, 0x0616a40u, 0x0016a5fu, 0x0816a60u, 0x0016a6au, 0x0616a70u, 0x0016abfu,
    0x0816ac0u, 0x0016acau, 0x0616ad0u, 0x0016aeeu, 0x0616af0u, 0x0016af5u, 0x0616b00u, 0x0016b37u,
    0x0616b40u, 0x0016b44u, 0x0816b50u, 0x0016b5au, 0x0816b5bu, 0x0016b62u, 0x0616b63u, 0x0016b78u,
    0x0616b7du, 0x0016b90u, 0x0616d40u, 0x0016d6du, 0x0816d70u, 0x0016d7au, 0x0616e40u, 0x0816e80u,
    0x0016e97u, 0x0616f00u, 0x0016f4bu, 0x0616f4fu, 0x0016f88u, 0x0616f8fu, 0x0016fa0u, 0x0616fe0u,
    0x0016fe2u, 0x0616fe3u, 0x0016fe5u, 0x0616ff0u, 0x0016ff2u, 0x0617000u, 0x00187f8u, 0x0618800u,
    0x0018cd6u, 0x0618cffu, 0x0018d09u, 0x061aff0u, 0x001aff4u, 0x061aff5u, 0x001affcu, 0x061affdu,
    0x001afffu, 0x061b000u, 0x001b123u, 0x061b132u, 0x001b133u, 0x061b150u, 0x001b153u, 0x061b155u,
    0x001b156u, 0x061b164u, 0x001b168u, 0x061b170u, 0x001b2fcu, 0x061bc00u, 0x001bc6bu, 0x061bc70u,
    0x001bc7du, 0x061bc80u, 0x001bc89u, 0x061bc90u, 0x001bc9au, 0x061bc9du, 0x001bc9fu, 0x081ccf0u,
    0x001ccfau, 0x061cf00u, 0x001cf2eu, 0x061cf30u, 0x001cf47u, 0x061d165u, 0x001d16au, 0x061d16du,
    0x001d173u, 0x061d17bu, 0x001d183u, 0x061d185u, 0x001d18cu, 0x061d1aau, 0x001d1aeu, 0x061d242u,
    0x001d245u, 0x081d2c0u, 0x001d2d4u, 0x081d2e0u, 0x001d2f4u, 0x081d360u, 0x001d379u, 0x061d400u,
    0x001d455u, 0x061d456u, 0x001d49du, 0x061d49eu, 0x001d4a0u, 0x061d4a2u, 0x001d4a3u, 0x061d4a5u,
    0x001d4a7u, 0x061d4a9u, 0x001d4adu, 0x061d4aeu, 0x001d4bau, 0x061d4bbu, 0x001d4bcu, 0x061d4bdu,
    0x001d4c4u, 0x061d4c5u, 0x001d506u, 0x061d507u, 0x001d50bu, 0x061d50du, 0x001d515u, 0x061d516u,
    0x001d51du, 0x061d51eu, 0x001d53au, 0x061d53bu, 0x001d53fu, 0x061d540u, 0x001d545u, 0x061d546u,
    0x001d547u, 0x061d54au, 0x001d551u, 0x061d552u, 0x001d6a6u, 0x061d6a8u, 0x001d6c1u, 0x061d6c2u,
    0x001d6dbu, 0x061d6dcu, 0x001d6fbu, 0x061d6fcu, 0x001d715u, 0x061d716u, 0x001d735u, 0x061d736u,
    0x001d74fu, 0x061d750u, 0x001d76fu, 0x061d770u, 0x001d789u, 0x061d78au, 0x001d7a9u, 0x061d7aau,
    0x001d7c3u, 0x061d7c4u, 0x001d7ccu, 0x081d7ceu, 0x001d800u, 0x061da00u, 0x001da37u, 0x061da3bu,
    0x001da6du, 0x061da75u, 0x001da76u, 0x061da84u, 0x001da85u, 0x061da9bu, 0x001daa0u, 0x061daa1u,
    0x001dab0u, 0x061df00u, 0x001df1fu, 0x061df25u, 0x001df2bu, 0x061e000u, 0x001e007u, 0x061e008u,
    0x001e019u, 0x061e01bu, 0x001e022u, 0x061e023u, 0x001e025u, 0x061e026u, 0x001e02bu, 0x061e030u,
    0x001e06eu, 0x061e08fu, 0x001e090u, 0x061e100u, 0x001e12du, 0x061e130u, 0x001e13eu, 0x081e140u,
    0x001e14au, 0x061e14eu, 0x001e14fu, 0x061e290u, 0x001e2afu, 0x061e2c0u, 0x081e2f0u, 0x001e2fau,
    0x061e4d0u, 0x081e4f0u, 0x001e4fau, 0x061e5d0u, 0x081e5f1u, 0x001e5fbu, 0x061e7e0u, 0x001e7e7u,
    0x061e7e8u, 0x001e7ecu, 0x061e7edu, 0x001e7efu, 0x061e7f0u, 0x001e7ffu, 0x061e800u, 0x001e8c5u,
    0x081e8c7u, 0x061e8d0u, 0x001e8d7u, 0x061e900u, 0x001e94cu, 0x081e950u, 0x001e95au, 0x081ec71u,
    0x001ecacu, 0x081ecadu, 0x001ecb0u, 0x081ecb1u, 0x001ecb5u, 0x081ed01u, 0x001ed2eu, 0x081ed2fu,
    0x001ed3eu, 0x061ee00u, 0x001ee04u, 0x061ee05u, 0x001ee20u, 0x061ee21u, 0x001ee23u, 0x061ee24u,
    0x001ee25u, 0x061ee27u, 0x001ee28u, 0x061ee29u, 0x001ee33u, 0x061ee34u, 0x001ee38u, 0x061ee39u,
    0x001ee3au, 0x061ee3bu, 0x001ee3cu, 0x061ee42u, 0x001ee43u, 0x061ee47u, 0x001ee48u, 0x061ee49u,
    0x001ee4au, 0x061ee4bu, 0x001ee4cu, 0x061ee4du, 0x001ee50u, 0x061ee51u, 0x001ee53u, 0x061ee54u,
    0x001ee55u, 0x061ee57u, 0x001ee58u, 0x061ee59u, 0x001ee5au, 0x061ee5bu, 0x001ee5cu, 0x061ee5du,
    0x001ee5eu, 0x061ee5fu, 0x001ee60u, 0x061ee61u, 0x001ee63u, 0x061ee64u, 0x001ee65u, 0x061ee67u,
    0x001ee6bu, 0x061ee6cu, 0x001ee73u, 0x061ee74u, 0x001ee78u, 0x061ee79u, 0x001ee7du, 0x061ee7eu,
    0x001ee7fu, 0x061ee80u, 0x001ee8au, 0x061ee8bu, 0x001ee9cu, 0x061eea1u, 0x001eea4u, 0x061eea5u,
    0x001eeaau, 0x061eeabu, 0x001eebcu, 0x081f100u, 0x001f10du, 0x081fbf0u, 0x001fbfau, 0x0620000u,
    0x002a6e0u, 0x062a700u, 0x002b73au, 0x062b740u, 0x002b81eu, 0x062b820u, 0x002cea2u, 0x062ceb0u,
    0x002ebe1u, 0x062ebf0u, 0x002ee5eu, 0x062f800u, 0x002fa1eu, 0x0630000u, 0x003134bu, 0x0631350u,
    0x00323b0u, 0x06e0100u, 0x00e01f0u,
};

static void qwen4_set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static inline uint64_t qwen4_hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static void qwen4_table_insert(Qwen4HashSlot *tab, uint32_t mask,
                               const uint8_t *arena, const uint32_t *tok_off,
                               const uint16_t *tok_len, int32_t id) {
    const uint8_t *bytes = arena + tok_off[id];
    size_t len = tok_len[id];
    uint64_t h = qwen4_hash_bytes(bytes, len);
    uint32_t slot = (uint32_t)h & mask;
    while (tab[slot].id >= 0) {
        int32_t cur = tab[slot].id;
        if (tab[slot].hash == h && tok_len[cur] == len &&
            memcmp(arena + tok_off[cur], bytes, len) == 0) {
            return;
        }
        slot = (slot + 1u) & mask;
    }
    tab[slot].hash = h;
    tab[slot].id = id;
}

static inline int32_t qwen4_table_lookup(const Qwen4HashSlot *tab, uint32_t mask,
                                         const uint8_t *arena, const uint32_t *tok_off,
                                         const uint16_t *tok_len,
                                         const uint8_t *bytes, size_t len) {
    uint64_t h = qwen4_hash_bytes(bytes, len);
    uint32_t slot = (uint32_t)h & mask;
    for (;;) {
        int32_t id = tab[slot].id;
        if (id < 0) return -1;
        if (tab[slot].hash == h && tok_len[id] == len &&
            memcmp(arena + tok_off[id], bytes, len) == 0) {
            return id;
        }
        slot = (slot + 1u) & mask;
    }
}

static inline int32_t qwen4_bpe_lookup(const Qwen4Tokenizer *tok,
                                       const uint8_t *bytes, size_t len) {
    if (len == 0 || len > tok->max_tok_bytes) return -1;
    return qwen4_table_lookup(tok->bpe_table, tok->bpe_mask,
                              tok->arena, tok->tok_off, tok->tok_len, bytes, len);
}

static inline int32_t qwen4_special_lookup(const Qwen4Tokenizer *tok,
                                           const uint8_t *bytes, size_t len) {
    if (len == 0 || len > tok->max_special_bytes) return -1;
    return qwen4_table_lookup(tok->special_table, tok->special_mask,
                              tok->arena, tok->tok_off, tok->tok_len, bytes, len);
}

/* ==========================================================================
 * Tokenizer loaders (GGUF v2/v3 & tiktoken.model)
 * ========================================================================== */

#define QWEN4_BPE_TAB_CAP     524288u /* 2^19 slots (<50% load for 248,044 tokens) */
#define QWEN4_SPECIAL_TAB_CAP 1024u   /* 2^10 slots (<30% load for 276 specials) */

static void qwen4_init_gpt2_byte_decoder(int16_t dec[0x144]) {
    for (int i = 0; i < 0x144; i++) dec[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            dec[b] = (int16_t)b;
        } else {
            dec[0x100 + n] = (int16_t)b;
            n++;
        }
    }
}

static int qwen4_decode_gpt2_token(const uint8_t *src, size_t src_len,
                                   const int16_t byte_dec[0x144],
                                   uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t si = 0;
    size_t di = 0;
    while (si < src_len) {
        uint8_t b0 = src[si];
        uint32_t cp = 0;
        if (b0 < 0x80u) {
            cp = b0;
            si += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && si + 1 < src_len && (src[si + 1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(src[si + 1] & 0x3Fu);
            si += 2;
        } else {
            return -1;
        }
        if (cp >= 0x144u || byte_dec[cp] < 0) return -1;
        if (di >= dst_cap) return -1;
        dst[di++] = (uint8_t)byte_dec[cp];
    }
    *out_len = di;
    return 0;
}

static int qwen4_alloc_tables(Qwen4Tokenizer *tok, size_t arena_cap, char *err, size_t err_cap) {
    memset(tok, 0, sizeof(*tok));
    tok->vocab_size = QWEN4_VOCAB_SIZE;
    tok->num_base_tokens = QWEN4_NUM_BASE_TOKENS;
    tok->eos_id = QWEN4_TOK_IM_END;
    tok->pad_id = QWEN4_TOK_ENDOFTEXT;
    tok->bpe_mask = QWEN4_BPE_TAB_CAP - 1u;
    tok->special_mask = QWEN4_SPECIAL_TAB_CAP - 1u;

    tok->arena = (uint8_t *)malloc(arena_cap);
    tok->tok_off = (uint32_t *)calloc(QWEN4_VOCAB_SIZE, sizeof(uint32_t));
    tok->tok_len = (uint16_t *)calloc(QWEN4_VOCAB_SIZE, sizeof(uint16_t));
    tok->tok_type = (uint8_t *)calloc(QWEN4_VOCAB_SIZE, sizeof(uint8_t));
    tok->bpe_table = (Qwen4HashSlot *)malloc(QWEN4_BPE_TAB_CAP * sizeof(Qwen4HashSlot));
    tok->special_table = (Qwen4HashSlot *)malloc(QWEN4_SPECIAL_TAB_CAP * sizeof(Qwen4HashSlot));

    if (!tok->arena || !tok->tok_off || !tok->tok_len || !tok->tok_type ||
        !tok->bpe_table || !tok->special_table) {
        qwen4_tokenizer_free(tok);
        qwen4_set_err(err, err_cap, "out of memory allocating Qwen4Tokenizer tables");
        return QWEN4_ERR_OOM;
    }

    for (uint32_t i = 0; i < QWEN4_BPE_TAB_CAP; i++) {
        tok->bpe_table[i].hash = 0;
        tok->bpe_table[i].id = -1;
    }
    for (uint32_t i = 0; i < QWEN4_SPECIAL_TAB_CAP; i++) {
        tok->special_table[i].hash = 0;
        tok->special_table[i].id = -1;
    }
    return QWEN4_OK;
}

uint8_t qwen4_gguf_token_attr_class(int32_t gguf_token_type) {
    return (gguf_token_type >= 1 && gguf_token_type <= 6) ? (uint8_t)gguf_token_type : 0u;
}

static inline uint64_t qwen4_fnv1a_bytes(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= QWEN4_FNV1A_PRIME;
    }
    return h;
}

static inline uint64_t qwen4_fnv1a_u8(uint64_t h, uint8_t b) {
    return (h ^ (uint64_t)b) * QWEN4_FNV1A_PRIME;
}

static uint64_t qwen4_monotonic_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

/* Pinned Hugging Face tokenizers golden canary probes (#authority gguf-admit.coax). */
static const char *const k_qwen4_canary_probes[4] = {
    " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd 'Smore HELLO's",
    "\n\n\t  int main(int argc, char **argv) {\r\n    return argc > 1 ? 0 : -1;\r\n  } // c++\r\n",
    "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
    "a<|im_start|>user\n<tool_call>{\"x\":1}</tool_call><|im_end|><think>ok</think>"
};

static const int32_t k_qwen4_gold_p0[38] = {
    21251, 4196, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17,
    359, 636, 359, 571, 359, 265, 359, 82, 359, 83, 359, 76, 359, 67, 359, 50,
    6183, 36410, 1537, 579
};

static const int32_t k_qwen4_gold_p1[33] = {
    271, 3551, 514, 1822, 1494, 11505, 11, 1122, 2972, 6305, 8, 313, 317, 262, 460,
    11505, 835, 220, 16, 907, 220, 15, 535, 471, 16, 26, 317, 220, 333, 434, 272, 992, 317
};

static const int32_t k_qwen4_gold_p2[57] = {
    18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87,
    16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25,
    15, 15, 57, 1156, 34314, 877, 3577, 1074, 8422, 877, 13780, 30, 65, 18941, 5, 67, 39054
};

static const int32_t k_qwen4_gold_p3_ord[31] = {
    64, 27, 91, 316, 4747, 91, 29, 846, 198, 27, 13766, 13042, 85806, 87, 763, 16,
    5193, 13766, 13042, 1721, 91, 316, 6018, 91, 1721, 26003, 29, 547, 510, 26003, 29
};

static const int32_t k_qwen4_gold_p3_sp[15] = {
    64, 248045, 846, 198, 248058, 4754, 87, 763, 16, 92, 248059, 248046, 248068, 547, 248069
};

int qwen4_tokenizer_verify_hf_canary(const Qwen4Tokenizer *tok, char *err, size_t err_cap) {
    if (!tok) {
        qwen4_set_err(err, err_cap, "NULL tokenizer in canary gate");
        return QWEN4_ERR_ARG;
    }
    const int32_t *const gold_ord[4] = {
        k_qwen4_gold_p0, k_qwen4_gold_p1, k_qwen4_gold_p2, k_qwen4_gold_p3_ord
    };
    const size_t gold_ord_len[4] = { 38u, 33u, 57u, 31u };
    const int32_t *const gold_sp[4] = {
        k_qwen4_gold_p0, k_qwen4_gold_p1, k_qwen4_gold_p2, k_qwen4_gold_p3_sp
    };
    const size_t gold_sp_len[4] = { 38u, 33u, 57u, 15u };

    const char *corrupt_env = getenv("PSIONIC_QWEN4_CORRUPT_CANARY");
    int inject_fault = (corrupt_env && strcmp(corrupt_env, "1") == 0) ? 1 : 0;

    int32_t actual[128];
    for (int p = 0; p < 4; p++) {
        size_t plen = strlen(k_qwen4_canary_probes[p]);
        for (int sp = 0; sp <= 1; sp++) {
            size_t got = 0;
            int rc = qwen4_tokenize_segment(tok, k_qwen4_canary_probes[p], plen,
                                            sp, actual, 128u, &got);
            if (rc != QWEN4_OK) {
                qwen4_set_err(err, err_cap, "canary probe[%d] sp=%d failed (rc=%d)", p, sp, rc);
                return QWEN4_ERR_FORMAT;
            }
            if (inject_fault && p == 0 && sp == 0 && got > 0) actual[0] ^= 1;
            if (!sp) {
                for (size_t i = 0; i < got; i++) {
                    if (actual[i] >= QWEN4_NUM_BASE_TOKENS) {
                        qwen4_set_err(err, err_cap,
                                      "canary probe[%d] leaked special token %d under allow_special=0",
                                      p, (int)actual[i]);
                        return QWEN4_ERR_FORMAT;
                    }
                }
            }
            const int32_t *want = sp ? gold_sp[p] : gold_ord[p];
            size_t want_len = sp ? gold_sp_len[p] : gold_ord_len[p];
            if (got != want_len || memcmp(actual, want, want_len * sizeof(int32_t)) != 0) {
                qwen4_set_err(err, err_cap,
                              "HF canary mismatch on probe[%d] allow_special=%d (got %zu ids, expected %zu)",
                              p, sp, got, want_len);
                return QWEN4_ERR_FORMAT;
            }
        }
    }
    return QWEN4_OK;
}

static int qwen4_verify_structural_special_canary(const Qwen4Tokenizer *tok, char *err, size_t err_cap) {
    int32_t ids[128];
    size_t got = 0;
    const char *p3 = k_qwen4_canary_probes[3];
    size_t p3_len = strlen(p3);
    if (qwen4_tokenize_segment(tok, p3, p3_len, 0, ids, 128u, &got) != QWEN4_OK) {
        qwen4_set_err(err, err_cap, "structural ordinary canary encode failed");
        return QWEN4_ERR_FORMAT;
    }
    for (size_t i = 0; i < got; i++) {
        if (ids[i] >= QWEN4_NUM_BASE_TOKENS) {
            qwen4_set_err(err, err_cap, "ordinary canary leaked special token %d", (int)ids[i]);
            return QWEN4_ERR_FORMAT;
        }
    }
    if (qwen4_tokenize_segment(tok, p3, p3_len, 1, ids, 128u, &got) != QWEN4_OK) {
        qwen4_set_err(err, err_cap, "structural special canary encode failed");
        return QWEN4_ERR_FORMAT;
    }
    const int32_t req_sp[6] = {
        QWEN4_TOK_IM_START, QWEN4_TOK_TOOL_CALL_OPEN, QWEN4_TOK_TOOL_CALL_CLOSE,
        QWEN4_TOK_IM_END, QWEN4_TOK_THINK_OPEN, QWEN4_TOK_THINK_CLOSE
    };
    size_t matched = 0;
    for (size_t i = 0; i < got && matched < 6u; i++) {
        if (ids[i] == req_sp[matched]) matched++;
    }
    if (matched != 6u) {
        qwen4_set_err(err, err_cap, "special canary missing canonical control boundary tokens");
        return QWEN4_ERR_FORMAT;
    }
    return QWEN4_OK;
}

static int qwen4_finalize_tables(Qwen4Tokenizer *tok, int require_hf_canary, char *err, size_t err_cap) {
    uint16_t max_base = 0;
    uint16_t max_spec = 0;
    for (int32_t id = 0; id < QWEN4_NUM_BASE_TOKENS; id++) {
        if (tok->tok_len[id] > max_base) max_base = tok->tok_len[id];
        qwen4_table_insert(tok->bpe_table, tok->bpe_mask,
                           tok->arena, tok->tok_off, tok->tok_len, id);
    }
    for (int32_t id = QWEN4_NUM_BASE_TOKENS; id < QWEN4_VOCAB_SIZE; id++) {
        if (tok->tok_type[id] != 3u && tok->tok_type[id] != 5u) continue;
        if (tok->tok_len[id] > max_spec) max_spec = tok->tok_len[id];
        qwen4_table_insert(tok->special_table, tok->special_mask,
                           tok->arena, tok->tok_off, tok->tok_len, id);
    }
    tok->max_tok_bytes = max_base;
    tok->max_special_bytes = max_spec;

    /* Verify all 256 single-byte tokens exist so BPE can never fail on any byte. */
    for (int b = 0; b < 256; b++) {
        uint8_t byte = (uint8_t)b;
        if (qwen4_bpe_lookup(tok, &byte, 1) < 0) {
            qwen4_tokenizer_free(tok);
            qwen4_set_err(err, err_cap, "missing single-byte token 0x%02x in vocabulary", b);
            return QWEN4_ERR_FORMAT;
        }
    }

    uint64_t t0 = qwen4_monotonic_ns();
    int is_real_qwen_vocab = require_hf_canary ||
                             (qwen4_bpe_lookup(tok, (const uint8_t *)" Hello", 6u) == 21251);
    int rc = is_real_qwen_vocab
           ? qwen4_tokenizer_verify_hf_canary(tok, err, err_cap)
           : qwen4_verify_structural_special_canary(tok, err, err_cap);
    tok->canary_elapsed_ns = qwen4_monotonic_ns() - t0;
    if (rc != QWEN4_OK) {
        qwen4_tokenizer_free(tok);
        return rc;
    }
    tok->canary_verified = is_real_qwen_vocab ? 1u : 0u;
    return QWEN4_OK;
}

void qwen4_tokenizer_free(Qwen4Tokenizer *tok) {
    if (!tok) return;
    free(tok->arena);
    free(tok->tok_off);
    free(tok->tok_len);
    free(tok->tok_type);
    free(tok->bpe_table);
    free(tok->special_table);
    memset(tok, 0, sizeof(*tok));
}

void qwen4_tokenizer_tls_scratch_stats(uint64_t *out_grow_allocs,
                                       uint64_t *out_reuse_hits,
                                       uint64_t *out_transient_allocs) {
    PsionicBpeTlsArena s = psionic_bpe_tls_snapshot();
    if (out_grow_allocs) *out_grow_allocs = s.grow_allocs;
    if (out_reuse_hits) *out_reuse_hits = s.reuse_hits;
    if (out_transient_allocs) *out_transient_allocs = s.transient_allocs;
}

void qwen4_tokenizer_tls_scratch_free(void) {
    psionic_bpe_tls_free_thread();
}

/* Safe GGUF cursor helpers. */
typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} Qwen4GgufCur;

static int qwen4_gguf_u32(Qwen4GgufCur *c, uint32_t *out) {
    if (c->size - c->pos < 4) return -1;
    memcpy(out, c->base + c->pos, 4);
    c->pos += 4;
    return 0;
}

static int qwen4_gguf_u64(Qwen4GgufCur *c, uint64_t *out) {
    if (c->size - c->pos < 8) return -1;
    memcpy(out, c->base + c->pos, 8);
    c->pos += 8;
    return 0;
}

static int qwen4_gguf_str(Qwen4GgufCur *c, const uint8_t **out_ptr, uint64_t *out_len) {
    uint64_t n = 0;
    if (qwen4_gguf_u64(c, &n) != 0) return -1;
    if (n > c->size - c->pos) return -1;
    *out_ptr = c->base + c->pos;
    *out_len = n;
    c->pos += (size_t)n;
    return 0;
}

static size_t qwen4_gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int qwen4_gguf_skip_val(Qwen4GgufCur *c, uint32_t vtype, int depth) {
    if (depth > 4) return -1;
    size_t sz = qwen4_gguf_scalar_size(vtype);
    if (sz > 0) {
        if (c->size - c->pos < sz) return -1;
        c->pos += sz;
        return 0;
    }
    if (vtype == 8) {
        const uint8_t *p = NULL;
        uint64_t n = 0;
        return qwen4_gguf_str(c, &p, &n);
    }
    if (vtype == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (qwen4_gguf_u32(c, &et) != 0 || qwen4_gguf_u64(c, &cnt) != 0) return -1;
        size_t esz = qwen4_gguf_scalar_size(et);
        if (esz > 0) {
            if (cnt > (c->size - c->pos) / esz) return -1;
            c->pos += (size_t)cnt * esz;
            return 0;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (qwen4_gguf_skip_val(c, et, depth + 1) != 0) return -1;
        }
        return 0;
    }
    return -1;
}

int qwen4_tokenizer_load_gguf_mem(Qwen4Tokenizer *tok, const uint8_t *data, size_t size,
                                  char *err, size_t err_cap) {
    if (!tok || !data) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_tokenizer_load_gguf_mem");
        return QWEN4_ERR_ARG;
    }
    if (size < 24 || memcmp(data, "GGUF", 4) != 0) {
        qwen4_set_err(err, err_cap, "invalid GGUF magic");
        return QWEN4_ERR_FORMAT;
    }

    Qwen4GgufCur cur = { data, size, 4 };
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (qwen4_gguf_u32(&cur, &version) != 0 ||
        qwen4_gguf_u64(&cur, &n_tensors) != 0 ||
        qwen4_gguf_u64(&cur, &n_kv) != 0) {
        qwen4_set_err(err, err_cap, "truncated GGUF header");
        return QWEN4_ERR_FORMAT;
    }
    (void)n_tensors;
    if (version < 2 || version > 3) {
        qwen4_set_err(err, err_cap, "unsupported GGUF version %u", version);
        return QWEN4_ERR_FORMAT;
    }

    const uint8_t *pre_ptr = NULL;
    uint64_t pre_len = 0;
    size_t tokens_pos = 0;
    uint64_t tokens_cnt = 0;
    size_t ttype_pos = 0;
    uint64_t ttype_cnt = 0;
    size_t merges_pos = 0;
    uint64_t merges_cnt = 0;
    int32_t eos_id = QWEN4_TOK_IM_END;
    int32_t pad_id = QWEN4_TOK_ENDOFTEXT;

    for (uint64_t i = 0; i < n_kv; i++) {
        const uint8_t *kptr = NULL;
        uint64_t klen = 0;
        uint32_t vt = 0;
        if (qwen4_gguf_str(&cur, &kptr, &klen) != 0 || qwen4_gguf_u32(&cur, &vt) != 0) {
            qwen4_set_err(err, err_cap, "truncated GGUF KV entry %llu", (unsigned long long)i);
            return QWEN4_ERR_FORMAT;
        }
        if (klen == 18 && memcmp(kptr, "tokenizer.ggml.pre", 18) == 0 && vt == 8) {
            if (qwen4_gguf_str(&cur, &pre_ptr, &pre_len) != 0) {
                qwen4_set_err(err, err_cap, "truncated tokenizer.ggml.pre");
                return QWEN4_ERR_FORMAT;
            }
            continue;
        }
        if (klen == 21 && memcmp(kptr, "tokenizer.ggml.tokens", 21) == 0 && vt == 9) {
            uint32_t et = 0;
            if (qwen4_gguf_u32(&cur, &et) != 0 || qwen4_gguf_u64(&cur, &tokens_cnt) != 0 || et != 8) {
                qwen4_set_err(err, err_cap, "invalid tokenizer.ggml.tokens array");
                return QWEN4_ERR_FORMAT;
            }
            tokens_pos = cur.pos;
            for (uint64_t j = 0; j < tokens_cnt; j++) {
                const uint8_t *sp = NULL; uint64_t sl = 0;
                if (qwen4_gguf_str(&cur, &sp, &sl) != 0) {
                    qwen4_set_err(err, err_cap, "truncated tokenizer.ggml.tokens at %llu", (unsigned long long)j);
                    return QWEN4_ERR_FORMAT;
                }
            }
            continue;
        }
        if (klen == 25 && memcmp(kptr, "tokenizer.ggml.token_type", 25) == 0 && vt == 9) {
            uint32_t et = 0;
            if (qwen4_gguf_u32(&cur, &et) != 0 || qwen4_gguf_u64(&cur, &ttype_cnt) != 0 || (et != 4 && et != 5)) {
                qwen4_set_err(err, err_cap, "invalid tokenizer.ggml.token_type array");
                return QWEN4_ERR_FORMAT;
            }
            ttype_pos = cur.pos;
            if (ttype_cnt > (cur.size - cur.pos) / 4) {
                qwen4_set_err(err, err_cap, "truncated tokenizer.ggml.token_type");
                return QWEN4_ERR_FORMAT;
            }
            cur.pos += (size_t)ttype_cnt * 4;
            continue;
        }
        if (klen == 21 && memcmp(kptr, "tokenizer.ggml.merges", 21) == 0 && vt == 9) {
            uint32_t et = 0;
            if (qwen4_gguf_u32(&cur, &et) != 0 || qwen4_gguf_u64(&cur, &merges_cnt) != 0 || et != 8) {
                qwen4_set_err(err, err_cap, "invalid tokenizer.ggml.merges array");
                return QWEN4_ERR_FORMAT;
            }
            merges_pos = cur.pos;
            for (uint64_t j = 0; j < merges_cnt; j++) {
                const uint8_t *sp = NULL; uint64_t sl = 0;
                if (qwen4_gguf_str(&cur, &sp, &sl) != 0) {
                    qwen4_set_err(err, err_cap, "truncated tokenizer.ggml.merges at %llu", (unsigned long long)j);
                    return QWEN4_ERR_FORMAT;
                }
                /* Validate every GGUF merge entry has a space separator. */
                if (!memchr(sp, ' ', (size_t)sl)) {
                    qwen4_set_err(err, err_cap, "malformed merge entry %llu in GGUF", (unsigned long long)j);
                    return QWEN4_ERR_FORMAT;
                }
            }
            continue;
        }
        if (klen == 27 && memcmp(kptr, "tokenizer.ggml.eos_token_id", 27) == 0 && (vt == 4 || vt == 5)) {
            uint32_t v = 0;
            if (qwen4_gguf_u32(&cur, &v) != 0) return QWEN4_ERR_FORMAT;
            eos_id = (int32_t)v;
            continue;
        }
        if (klen == 31 && memcmp(kptr, "tokenizer.ggml.padding_token_id", 31) == 0 && (vt == 4 || vt == 5)) {
            uint32_t v = 0;
            if (qwen4_gguf_u32(&cur, &v) != 0) return QWEN4_ERR_FORMAT;
            pad_id = (int32_t)v;
            continue;
        }
        if (qwen4_gguf_skip_val(&cur, vt, 0) != 0) {
            qwen4_set_err(err, err_cap, "corrupt GGUF KV value at index %llu", (unsigned long long)i);
            return QWEN4_ERR_FORMAT;
        }
    }

    if (tokens_pos == 0 || tokens_cnt != QWEN4_VOCAB_SIZE) {
        qwen4_set_err(err, err_cap, "expected %d tokens in GGUF, got %llu",
                      QWEN4_VOCAB_SIZE, (unsigned long long)tokens_cnt);
        return QWEN4_ERR_FORMAT;
    }
    if (ttype_pos != 0 && ttype_cnt != QWEN4_VOCAB_SIZE) {
        qwen4_set_err(err, err_cap, "expected %d token_type entries, got %llu",
                      QWEN4_VOCAB_SIZE, (unsigned long long)ttype_cnt);
        return QWEN4_ERR_FORMAT;
    }

    if (pre_ptr != NULL) {
        if (pre_len == 0 || pre_len >= sizeof(tok->pre_name) ||
            !((pre_len == 5 && memcmp(pre_ptr, "qwen4", 5) == 0) ||
              (pre_len == 6 && memcmp(pre_ptr, "qwen35", 6) == 0) ||
              (pre_len == 5 && memcmp(pre_ptr, "qwen2", 5) == 0))) {
            qwen4_set_err(err, err_cap, "unsupported GGUF tokenizer.ggml.pre '%.*s'",
                          (int)(pre_len < 64 ? pre_len : 64), (const char *)pre_ptr);
            return QWEN4_ERR_FORMAT;
        }
    }
    if (merges_pos != 0 && merges_cnt != 247587u) {
        qwen4_set_err(err, err_cap, "expected 247587 GGUF merges, got %llu",
                      (unsigned long long)merges_cnt);
        return QWEN4_ERR_FORMAT;
    }

    /* Upper-bound arena size: sum of GGUF string bytes + 32 bytes/reserved slot. */
    size_t arena_cap = 0;
    {
        Qwen4GgufCur tc = { data, size, tokens_pos };
        for (uint32_t id = 0; id < QWEN4_VOCAB_SIZE; id++) {
            const uint8_t *sp = NULL; uint64_t sl = 0;
            if (qwen4_gguf_str(&tc, &sp, &sl) != 0) return QWEN4_ERR_FORMAT;
            arena_cap += (size_t)sl + 32u;
        }
    }

    int rc = qwen4_alloc_tables(tok, arena_cap, err, err_cap);
    if (rc != QWEN4_OK) return rc;
    tok->eos_id = eos_id;
    tok->pad_id = pad_id;
    tok->n_merges = (uint32_t)merges_cnt;
    if (pre_ptr != NULL) {
        memcpy(tok->pre_name, pre_ptr, (size_t)pre_len);
        tok->pre_name[pre_len] = '\0';
    } else {
        memcpy(tok->pre_name, "qwen4", 6u);
    }

    uint64_t fp = QWEN4_FNV1A_BASIS;
    fp = qwen4_fnv1a_bytes(fp, (const uint8_t *)tok->pre_name, strlen(tok->pre_name));
    fp = qwen4_fnv1a_u8(fp, 0u);

    int16_t byte_dec[0x144];
    qwen4_init_gpt2_byte_decoder(byte_dec);

    Qwen4GgufCur tc = { data, size, tokens_pos };
    size_t aoff = 0;
    uint8_t decoded[512];

    for (uint32_t id = 0; id < QWEN4_VOCAB_SIZE; id++) {
        const uint8_t *sp = NULL;
        uint64_t sl = 0;
        (void)qwen4_gguf_str(&tc, &sp, &sl);

        int32_t ttype = (id < QWEN4_NUM_BASE_TOKENS) ? 1 : (id < QWEN4_FIRST_RESERVED_TOKEN ? 3 : 5);
        if (ttype_pos != 0) {
            memcpy(&ttype, data + ttype_pos + (size_t)id * 4u, 4);
        }
        uint8_t cls = qwen4_gguf_token_attr_class(ttype);
        fp = qwen4_fnv1a_bytes(fp, sp, (size_t)sl);
        fp = qwen4_fnv1a_u8(fp, 0u);
        fp = qwen4_fnv1a_u8(fp, cls);

        if (id < QWEN4_NUM_BASE_TOKENS) {
            if (cls != 1u && cls != 6u) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap,
                              "invalid base token_type %d (class %u) on token %u",
                              (int)ttype, (unsigned)cls, id);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_type[id] = cls;
            size_t raw_len = 0;
            if (qwen4_decode_gpt2_token(sp, (size_t)sl, byte_dec, decoded, sizeof(decoded), &raw_len) != 0 ||
                raw_len > UINT16_MAX || aoff + raw_len > arena_cap) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap, "failed decoding GPT-2 base token %u", id);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_off[id] = (uint32_t)aoff;
            tok->tok_len[id] = (uint16_t)raw_len;
            memcpy(tok->arena + aoff, decoded, raw_len);
            aoff += raw_len;
        } else if (id < QWEN4_FIRST_RESERVED_TOKEN) {
            const char *want_sp = k_qwen4_known_specials[id - QWEN4_NUM_BASE_TOKENS];
            size_t want_len = strlen(want_sp);
            if (cls != 3u || sl != want_len || memcmp(sp, want_sp, want_len) != 0) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap,
                              "tampered canonical special token %u (expected '%s' class 3, got class %u)",
                              id, want_sp, (unsigned)cls);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_type[id] = 3u;
            if (sl > UINT16_MAX || aoff + (size_t)sl > arena_cap) {
                qwen4_tokenizer_free(tok);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_off[id] = (uint32_t)aoff;
            tok->tok_len[id] = (uint16_t)sl;
            memcpy(tok->arena + aoff, sp, (size_t)sl);
            aoff += (size_t)sl;
        } else {
            if (cls != 5u && cls != 3u) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap,
                              "invalid reserved token_type %d (class %u) on token %u",
                              (int)ttype, (unsigned)cls, id);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_type[id] = 5u;
            /* Canonicalize reserved slots to <|reserved_token_N|> matching tokenization_qwen4.py. */
            char rbuf[48];
            int rlen = snprintf(rbuf, sizeof(rbuf), "<|reserved_token_%u|>", id);
            if (rlen <= 0 || aoff + (size_t)rlen > arena_cap) {
                qwen4_tokenizer_free(tok);
                return QWEN4_ERR_FORMAT;
            }
            tok->tok_off[id] = (uint32_t)aoff;
            tok->tok_len[id] = (uint16_t)rlen;
            memcpy(tok->arena + aoff, rbuf, (size_t)rlen);
            aoff += (size_t)rlen;
        }
    }

    if (merges_pos != 0) {
        Qwen4GgufCur mc = { data, size, merges_pos };
        for (uint64_t j = 0; j < merges_cnt; j++) {
            const uint8_t *mp = NULL;
            uint64_t ml = 0;
            (void)qwen4_gguf_str(&mc, &mp, &ml);
            fp = qwen4_fnv1a_bytes(fp, mp, (size_t)ml);
            fp = qwen4_fnv1a_u8(fp, 0u);
        }
    }
    tok->vocab_fingerprint = fp;
    if ((strcmp(tok->pre_name, "qwen4") == 0 && fp == QWEN4_VERIFIED_GGUF_FINGERPRINT) ||
        (strcmp(tok->pre_name, "qwen35") == 0 && fp == QWEN35_VERIFIED_GGUF_FINGERPRINT)) {
        tok->fingerprint_verified = 1u;
    }
    const char *req_fp = getenv("PSIONIC_QWEN4_REQUIRE_PINNED_FP");
    if (req_fp && strcmp(req_fp, "1") == 0 && !tok->fingerprint_verified) {
        qwen4_tokenizer_free(tok);
        qwen4_set_err(err, err_cap,
                      "GGUF vocab fingerprint 0x%016llx is not pinned for pre='%s'",
                      (unsigned long long)fp, tok->pre_name);
        return QWEN4_ERR_FORMAT;
    }

    tok->arena_size = aoff;
    int fin_rc = qwen4_finalize_tables(tok, (merges_pos != 0) ? 1 : 0, err, err_cap);
    if (fin_rc != QWEN4_OK) return fin_rc;

    /* Verify sampled GGUF merge entries decode to valid rank-ordered base tokens in bpe_table. */
    if (merges_pos != 0 && merges_cnt > 0) {
        Qwen4GgufCur mc = { data, size, merges_pos };
        uint8_t dec_l[256], dec_r[256], dec_m[512];
        uint64_t step = (merges_cnt > 512u) ? (merges_cnt / 512u) : 1u;
        for (uint64_t j = 0; j < merges_cnt; j++) {
            const uint8_t *mp = NULL;
            uint64_t ml = 0;
            (void)qwen4_gguf_str(&mc, &mp, &ml);
            if (j != 0 && j + 1u != merges_cnt && (j % step) != 0) continue;
            const uint8_t *sep = (const uint8_t *)memchr(mp, ' ', (size_t)ml);
            size_t llen = 0, rlen = 0;
            if (!sep || sep == mp || (size_t)(sep - mp) + 1u >= (size_t)ml ||
                qwen4_decode_gpt2_token(mp, (size_t)(sep - mp), byte_dec, dec_l, sizeof(dec_l), &llen) != 0 ||
                qwen4_decode_gpt2_token(sep + 1u, (size_t)ml - (size_t)(sep - mp) - 1u, byte_dec, dec_r, sizeof(dec_r), &rlen) != 0 ||
                llen + rlen > sizeof(dec_m)) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap, "invalid GPT-2 merge rule %llu in GGUF", (unsigned long long)j);
                return QWEN4_ERR_FORMAT;
            }
            memcpy(dec_m, dec_l, llen);
            memcpy(dec_m + llen, dec_r, rlen);
            int32_t id_l = qwen4_bpe_lookup(tok, dec_l, llen);
            int32_t id_r = qwen4_bpe_lookup(tok, dec_r, rlen);
            int32_t id_m = qwen4_bpe_lookup(tok, dec_m, llen + rlen);
            if (id_l < 0 || id_r < 0 || id_m < 0 || id_m <= id_l || id_m <= id_r) {
                qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap, "inconsistent merge rank at rule %llu in GGUF", (unsigned long long)j);
                return QWEN4_ERR_FORMAT;
            }
        }
    }
    return QWEN4_OK;
}

int qwen4_tokenizer_load_gguf(Qwen4Tokenizer *tok, const char *gguf_path,
                              char *err, size_t err_cap) {
    if (!tok || !gguf_path) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_tokenizer_load_gguf");
        return QWEN4_ERR_ARG;
    }
#ifdef _WIN32
    FILE *fp = fopen(gguf_path, "rb");
    if (!fp) {
        qwen4_set_err(err, err_cap, "cannot open %s", gguf_path);
        return QWEN4_ERR_IO;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) { fclose(fp); return QWEN4_ERR_IO; }
    size_t read_sz = (size_t)fsz > (64u << 20) ? (64u << 20) : (size_t)fsz;
    uint8_t *buf = (uint8_t *)malloc(read_sz);
    if (!buf) { fclose(fp); return QWEN4_ERR_OOM; }
    size_t got = fread(buf, 1, read_sz, fp);
    fclose(fp);
    int rc = qwen4_tokenizer_load_gguf_mem(tok, buf, got, err, err_cap);
    free(buf);
    return rc;
#else
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) {
        qwen4_set_err(err, err_cap, "cannot open %s: %s", gguf_path, strerror(errno));
        return QWEN4_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        qwen4_set_err(err, err_cap, "cannot stat %s", gguf_path);
        return QWEN4_ERR_IO;
    }
    /* Map at most the first 64 MiB — GGUF KV metadata lives at offset 0. */
    size_t map_len = (size_t)st.st_size;
    if (map_len > (64u << 20)) map_len = (64u << 20);
    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        qwen4_set_err(err, err_cap, "mmap failed on %s: %s", gguf_path, strerror(errno));
        return QWEN4_ERR_IO;
    }
    int rc = qwen4_tokenizer_load_gguf_mem(tok, (const uint8_t *)mapped, map_len, err, err_cap);
    munmap(mapped, map_len);
    return rc;
#endif
}

static int qwen4_b64_val(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int qwen4_b64_decode(const char *src, size_t len, uint8_t *dst, size_t cap, size_t *out_len) {
    if (len == 0 || (len & 3u) != 0) return -1;
    size_t di = 0;
    for (size_t i = 0; i < len; i += 4) {
        int v0 = qwen4_b64_val((uint8_t)src[i]);
        int v1 = qwen4_b64_val((uint8_t)src[i + 1]);
        int pad2 = (src[i + 2] == '=');
        int pad3 = (src[i + 3] == '=');
        int v2 = pad2 ? 0 : qwen4_b64_val((uint8_t)src[i + 2]);
        int v3 = pad3 ? 0 : qwen4_b64_val((uint8_t)src[i + 3]);
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0 || (pad2 && !pad3)) return -1;
        uint32_t triple = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        if (di >= cap) return -1;
        dst[di++] = (uint8_t)((triple >> 16) & 0xFFu);
        if (!pad2) {
            if (di >= cap) return -1;
            dst[di++] = (uint8_t)((triple >> 8) & 0xFFu);
        }
        if (!pad3) {
            if (di >= cap) return -1;
            dst[di++] = (uint8_t)(triple & 0xFFu);
        }
    }
    *out_len = di;
    return 0;
}

int qwen4_tokenizer_load_tiktoken(Qwen4Tokenizer *tok, const char *tiktoken_path,
                                  char *err, size_t err_cap) {
    if (!tok || !tiktoken_path) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_tokenizer_load_tiktoken");
        return QWEN4_ERR_ARG;
    }
    FILE *fp = fopen(tiktoken_path, "rb");
    if (!fp) {
        qwen4_set_err(err, err_cap, "cannot open %s: %s", tiktoken_path, strerror(errno));
        return QWEN4_ERR_IO;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return QWEN4_ERR_IO; }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return QWEN4_ERR_IO; }

    char *fbuf = (char *)malloc((size_t)fsz + 1u);
    if (!fbuf) { fclose(fp); return QWEN4_ERR_OOM; }
    size_t got = fread(fbuf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (got != (size_t)fsz) { free(fbuf); return QWEN4_ERR_IO; }
    fbuf[got] = '\0';

    int rc = qwen4_alloc_tables(tok, (size_t)fsz + 16384u, err, err_cap);
    if (rc != QWEN4_OK) { free(fbuf); return rc; }

    uint8_t *seen = (uint8_t *)calloc(QWEN4_NUM_BASE_TOKENS, 1);
    if (!seen) {
        free(fbuf);
        qwen4_tokenizer_free(tok);
        return QWEN4_ERR_OOM;
    }

    size_t aoff = 0;
    size_t count = 0;
    uint8_t raw[512];
    char *p = fbuf;
    char *end = fbuf + got;
    while (p < end) {
        char *nl = (char *)memchr(p, '\n', (size_t)(end - p));
        char *line_end = nl ? nl : end;
        char * next_p = nl ? (nl + 1) : end;
        if (line_end > p && line_end[-1] == '\r') line_end--;
        if (line_end == p) { p = next_p; continue; }

        char *sp = (char *)memchr(p, ' ', (size_t)(line_end - p));
        if (!sp || sp == p || sp + 1 >= line_end) {
            free(seen); free(fbuf); qwen4_tokenizer_free(tok);
            qwen4_set_err(err, err_cap, "malformed line in tiktoken.model");
            return QWEN4_ERR_FORMAT;
        }
        size_t raw_len = 0;
        if (qwen4_b64_decode(p, (size_t)(sp - p), raw, sizeof(raw), &raw_len) != 0) {
            free(seen); free(fbuf); qwen4_tokenizer_free(tok);
            qwen4_set_err(err, err_cap, "invalid base64 token in tiktoken.model");
            return QWEN4_ERR_FORMAT;
        }
        long rank = 0;
        for (char *rp = sp + 1; rp < line_end; rp++) {
            if (*rp < '0' || *rp > '9') {
                free(seen); free(fbuf); qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap, "invalid rank integer in tiktoken.model");
                return QWEN4_ERR_FORMAT;
            }
            rank = rank * 10 + (*rp - '0');
            if (rank >= QWEN4_NUM_BASE_TOKENS) {
                free(seen); free(fbuf); qwen4_tokenizer_free(tok);
                qwen4_set_err(err, err_cap, "rank out of range in tiktoken.model");
                return QWEN4_ERR_FORMAT;
            }
        }
        if (seen[rank]) {
            free(seen); free(fbuf); qwen4_tokenizer_free(tok);
            qwen4_set_err(err, err_cap, "duplicate rank %ld in tiktoken.model", rank);
            return QWEN4_ERR_FORMAT;
        }
        seen[rank] = 1;
        tok->tok_off[rank] = (uint32_t)aoff;
        tok->tok_len[rank] = (uint16_t)raw_len;
        tok->tok_type[rank] = 1;
        memcpy(tok->arena + aoff, raw, raw_len);
        aoff += raw_len;
        count++;
        p = next_p;
    }
    free(seen);
    free(fbuf);

    if (count != QWEN4_NUM_BASE_TOKENS) {
        qwen4_tokenizer_free(tok);
        qwen4_set_err(err, err_cap, "expected %d base tokens in tiktoken.model, got %zu",
                      QWEN4_NUM_BASE_TOKENS, count);
        return QWEN4_ERR_FORMAT;
    }

    for (uint32_t i = 0; i < 33u; i++) {
        uint32_t id = QWEN4_NUM_BASE_TOKENS + i;
        size_t sl = strlen(k_qwen4_known_specials[i]);
        tok->tok_off[id] = (uint32_t)aoff;
        tok->tok_len[id] = (uint16_t)sl;
        tok->tok_type[id] = 3;
        memcpy(tok->arena + aoff, k_qwen4_known_specials[i], sl);
        aoff += sl;
    }
    for (uint32_t id = QWEN4_FIRST_RESERVED_TOKEN; id < QWEN4_VOCAB_SIZE; id++) {
        char rbuf[48];
        int rlen = snprintf(rbuf, sizeof(rbuf), "<|reserved_token_%u|>", id);
        tok->tok_off[id] = (uint32_t)aoff;
        tok->tok_len[id] = (uint16_t)rlen;
        tok->tok_type[id] = 5;
        memcpy(tok->arena + aoff, rbuf, (size_t)rlen);
        aoff += (size_t)rlen;
    }
    memcpy(tok->pre_name, "qwen4", 6u);
    tok->arena_size = aoff;
    return qwen4_finalize_tables(tok, 0, err, err_cap);
}

/* ==========================================================================
 * Exact Qwen4 PAT_STR Unicode pre-tokenizer + tiktoken byte_pair_merge
 * ========================================================================== */

static inline int qwen4_ucats_lookup(uint32_t cp) {
    uint32_t lo = 0;
    uint32_t hi = (uint32_t)(sizeof(k_qwen4_ucats) / sizeof(k_qwen4_ucats[0]));
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t start = k_qwen4_ucats[mid] & 0x1FFFFFu;
        if (cp >= start) lo = mid;
        else hi = mid;
    }
    return (int)(k_qwen4_ucats[lo] >> 21);
}

static inline size_t qwen4_decode_cp(const uint8_t *s, size_t n, size_t pos,
                                     uint32_t *out_cp, int *out_cat) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *out_cp = b0;
        if (b0 == '\n' || b0 == '\r') *out_cat = QWEN4_CAT_CRLF;
        else if (b0 == ' ' || (b0 >= 0x09u && b0 <= 0x0Cu)) *out_cat = QWEN4_CAT_WS;
        else if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z')) *out_cat = QWEN4_CAT_LM;
        else if (b0 >= '0' && b0 <= '9') *out_cat = QWEN4_CAT_N;
        else *out_cat = QWEN4_CAT_OTHER;
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < n) {
        uint8_t b1 = s[pos + 1];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            *out_cp = cp;
            *out_cat = qwen4_ucats_lookup(cp);
            return 2;
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < n) {
        uint8_t b1 = s[pos + 1];
        uint8_t b2 = s[pos + 2];
        int ok1 = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                : ((b1 & 0xC0u) == 0x80u);
        if (ok1 && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                          ((uint32_t)(b1 & 0x3Fu) << 6) |
                          (uint32_t)(b2 & 0x3Fu);
            *out_cp = cp;
            *out_cat = qwen4_ucats_lookup(cp);
            return 3;
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < n) {
        uint8_t b1 = s[pos + 1];
        uint8_t b2 = s[pos + 2];
        uint8_t b3 = s[pos + 3];
        int ok1 = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                : ((b1 & 0xC0u) == 0x80u);
        if (ok1 && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                          ((uint32_t)(b1 & 0x3Fu) << 12) |
                          ((uint32_t)(b2 & 0x3Fu) << 6) |
                          (uint32_t)(b3 & 0x3Fu);
            *out_cp = cp;
            *out_cat = qwen4_ucats_lookup(cp);
            return 4;
        }
    }
    *out_cp = 0xDC00u | (uint32_t)b0;
    *out_cat = QWEN4_CAT_OTHER;
    return 1;
}

/* Exact Qwen4 PAT_STR single-step matcher returning piece end byte offset (> pos). */
static size_t qwen4_next_piece(const uint8_t *s, size_t n, size_t pos) {
    uint32_t cp0 = 0;
    int cat0 = 0;
    size_t len0 = qwen4_decode_cp(s, n, pos, &cp0, &cat0);

    /* 1. (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (cp0 == '\'' && pos + len0 < n) {
        uint32_t cp1 = 0;
        int cat1 = 0;
        size_t len1 = qwen4_decode_cp(s, n, pos + len0, &cp1, &cat1);
        (void)cat1;
        if (cp1 == 's' || cp1 == 'S' || cp1 == 0x017Fu ||
            cp1 == 't' || cp1 == 'T' ||
            cp1 == 'm' || cp1 == 'M' ||
            cp1 == 'd' || cp1 == 'D') {
            return pos + len0 + len1;
        }
        if ((cp1 == 'r' || cp1 == 'R' || cp1 == 'v' || cp1 == 'V') && pos + len0 + len1 < n) {
            uint32_t cp2 = 0; int cat2 = 0;
            size_t len2 = qwen4_decode_cp(s, n, pos + len0 + len1, &cp2, &cat2);
            (void)cat2;
            if (cp2 == 'e' || cp2 == 'E') return pos + len0 + len1 + len2;
        } else if ((cp1 == 'l' || cp1 == 'L') && pos + len0 + len1 < n) {
            uint32_t cp2 = 0; int cat2 = 0;
            size_t len2 = qwen4_decode_cp(s, n, pos + len0 + len1, &cp2, &cat2);
            (void)cat2;
            if (cp2 == 'l' || cp2 == 'L') return pos + len0 + len1 + len2;
        }
    }

    /* 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (cat0 == QWEN4_CAT_LM) {
        size_t cur = psionic_simd_scan_ascii_alpha(s, n, pos + len0, 0);
        while (cur < n) {
            uint32_t cp = 0; int cat = 0;
            size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
            if (cat != QWEN4_CAT_LM) break;
            cur += l;
            cur = psionic_simd_scan_ascii_alpha(s, n, cur, 0);
        }
        return cur;
    }
    if ((cat0 == QWEN4_CAT_OTHER || cat0 == QWEN4_CAT_WS) && pos + len0 < n) {
        uint32_t cp1 = 0; int cat1 = 0;
        size_t len1 = qwen4_decode_cp(s, n, pos + len0, &cp1, &cat1);
        if (cat1 == QWEN4_CAT_LM) {
            size_t cur = psionic_simd_scan_ascii_alpha(s, n, pos + len0 + len1, 0);
            while (cur < n) {
                uint32_t cp = 0; int cat = 0;
                size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
                if (cat != QWEN4_CAT_LM) break;
                cur += l;
                cur = psionic_simd_scan_ascii_alpha(s, n, cur, 0);
            }
            return cur;
        }
    }

    /* 3. \p{N} */
    if (cat0 == QWEN4_CAT_N) {
        return pos + len0;
    }

    /* 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    if (cat0 == QWEN4_CAT_OTHER) {
        size_t cur = psionic_simd_scan_ascii_punct(s, n, pos + len0, 0);
        while (cur < n) {
            uint32_t cp = 0; int cat = 0;
            size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
            if (cat != QWEN4_CAT_OTHER) break;
            cur += l;
            cur = psionic_simd_scan_ascii_punct(s, n, cur, 0);
        }
        while (cur < n) {
            uint32_t cp = 0; int cat = 0;
            size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
            if (cat != QWEN4_CAT_CRLF) break;
            cur += l;
        }
        return cur;
    }
    if (cp0 == ' ' && pos + len0 < n) {
        uint32_t cp1 = 0; int cat1 = 0;
        size_t len1 = qwen4_decode_cp(s, n, pos + len0, &cp1, &cat1);
        if (cat1 == QWEN4_CAT_OTHER) {
            size_t cur = psionic_simd_scan_ascii_punct(s, n, pos + len0 + len1, 0);
            while (cur < n) {
                uint32_t cp = 0; int cat = 0;
                size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
                if (cat != QWEN4_CAT_OTHER) break;
                cur += l;
                cur = psionic_simd_scan_ascii_punct(s, n, cur, 0);
            }
            while (cur < n) {
                uint32_t cp = 0; int cat = 0;
                size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
                if (cat != QWEN4_CAT_CRLF) break;
                cur += l;
            }
            return cur;
        }
    }

    /* 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+ */
    size_t last_crlf_end = (cat0 == QWEN4_CAT_CRLF) ? (pos + len0) : 0;
    size_t prev_ws_end = 0;
    size_t cur = psionic_simd_scan_ascii_hspace(s, n, pos + len0, &prev_ws_end, 0);
    while (cur < n) {
        uint32_t cp = 0; int cat = 0;
        size_t l = qwen4_decode_cp(s, n, cur, &cp, &cat);
        if (cat != QWEN4_CAT_WS && cat != QWEN4_CAT_CRLF) break;
        prev_ws_end = cur;
        cur += l;
        if (cat == QWEN4_CAT_CRLF) last_crlf_end = cur;
        cur = psionic_simd_scan_ascii_hspace(s, n, cur, &prev_ws_end, 0);
    }
    if (last_crlf_end > 0) return last_crlf_end;
    if (cur == n) return cur;
    if (prev_ws_end > pos) return prev_ws_end;
    return cur;
}

typedef struct {
    int32_t rank;
    int32_t pos;
} Qwen4HeapNode;

static inline int qwen4_heap_less(Qwen4HeapNode a, Qwen4HeapNode b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.pos < b.pos);
}

static inline void qwen4_heap_push(Qwen4HeapNode *h, size_t *sz, int32_t rank, int32_t pos) {
    size_t i = (*sz)++;
    Qwen4HeapNode node = { rank, pos };
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!qwen4_heap_less(node, h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = node;
}

static inline Qwen4HeapNode qwen4_heap_pop(Qwen4HeapNode *h, size_t *sz) {
    Qwen4HeapNode top = h[0];
    size_t n = --(*sz);
    if (n > 0) {
        Qwen4HeapNode last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1u;
            size_t r = l + 1u;
            if (l >= n) break;
            size_t best = (r < n && qwen4_heap_less(h[r], h[l])) ? r : l;
            if (!qwen4_heap_less(h[best], last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static inline int32_t qwen4_span_rank(const Qwen4Tokenizer *tok, const uint8_t *piece,
                                      int32_t L, const int32_t *next, int32_t left) {
    int32_t right = next[left];
    if (right >= L) return INT32_MAX;
    int32_t end = next[right];
    int32_t id = qwen4_bpe_lookup(tok, piece + left, (size_t)(end - left));
    return (id >= 0) ? id : INT32_MAX;
}

typedef struct {
    int32_t *out;
    size_t   cap;
    size_t   len;
} Qwen4IdSink;

static inline void qwen4_sink_push(Qwen4IdSink *s, int32_t id) {
    if (s->out && s->len < s->cap) {
        s->out[s->len] = id;
    }
    s->len++;
}

static int qwen4_bpe_encode_piece(const Qwen4Tokenizer *tok, const uint8_t *piece,
                                  size_t len, Qwen4IdSink *sink) {
    if (len == 0) return QWEN4_OK;
    int32_t whole = qwen4_bpe_lookup(tok, piece, len);
    if (whole >= 0) {
        qwen4_sink_push(sink, whole);
        return QWEN4_OK;
    }

    int32_t stack_next[257];
    int32_t stack_prev[257];
    int32_t stack_rank[257];
    uint8_t stack_dead[257];
    Qwen4HeapNode stack_heap[768];

    int32_t *next = stack_next;
    int32_t *prev = stack_prev;
    int32_t *cur_rank = stack_rank;
    uint8_t *dead = stack_dead;
    Qwen4HeapNode *heap = stack_heap;
    void *transient_alloc = NULL;

    if (len > 256u) {
        if (len > (size_t)(INT32_MAX / 4)) return QWEN4_ERR_OOM;
        size_t total = (3u * len) * sizeof(Qwen4HeapNode) +
                       (len + 1u) * (3u * sizeof(int32_t) + sizeof(uint8_t));
        uint8_t *p = (uint8_t *)psionic_bpe_tls_acquire(total, &transient_alloc);
        if (!p) return QWEN4_ERR_OOM;
        heap = (Qwen4HeapNode *)(void *)p; p += (3u * len) * sizeof(Qwen4HeapNode);
        next = (int32_t *)(void *)p;       p += (len + 1u) * sizeof(int32_t);
        prev = (int32_t *)(void *)p;       p += (len + 1u) * sizeof(int32_t);
        cur_rank = (int32_t *)(void *)p;   p += (len + 1u) * sizeof(int32_t);
        dead = p;
    }

    int32_t L = (int32_t)len;
    for (int32_t i = 0; i < L; i++) {
        next[i] = i + 1;
        prev[i] = i - 1;
        dead[i] = 0;
    }
    next[L] = L;

    size_t hsz = 0;
    for (int32_t i = 0; i < L - 1; i++) {
        int32_t r = qwen4_span_rank(tok, piece, L, next, i);
        cur_rank[i] = r;
        if (r < INT32_MAX) qwen4_heap_push(heap, &hsz, r, i);
    }
    cur_rank[L - 1] = INT32_MAX;

    while (hsz > 0) {
        Qwen4HeapNode top = qwen4_heap_pop(heap, &hsz);
        int32_t left = top.pos;
        if (dead[left] || cur_rank[left] != top.rank) continue;
        int32_t right = next[left];
        if (right >= L || dead[right]) continue;

        dead[right] = 1;
        int32_t after = next[right];
        next[left] = after;
        if (after < L) prev[after] = left;

        int32_t nr = qwen4_span_rank(tok, piece, L, next, left);
        cur_rank[left] = nr;
        if (nr < INT32_MAX) qwen4_heap_push(heap, &hsz, nr, left);

        int32_t p = prev[left];
        if (p >= 0) {
            int32_t pr = qwen4_span_rank(tok, piece, L, next, p);
            cur_rank[p] = pr;
            if (pr < INT32_MAX) qwen4_heap_push(heap, &hsz, pr, p);
        }
    }

    int32_t pos = 0;
    while (pos < L) {
        int32_t end = next[pos];
        int32_t id = qwen4_bpe_lookup(tok, piece + pos, (size_t)(end - pos));
        qwen4_sink_push(sink, id);
        pos = end;
    }

    psionic_bpe_tls_release_transient(transient_alloc);
    return QWEN4_OK;
}

static int qwen4_encode_ordinary_chunk(const Qwen4Tokenizer *tok, const uint8_t *s,
                                       size_t n, Qwen4IdSink *sink) {
    size_t pos = 0;
    while (pos < n) {
        size_t end = qwen4_next_piece(s, n, pos);
        int rc = qwen4_bpe_encode_piece(tok, s + pos, end - pos, sink);
        if (rc != QWEN4_OK) return rc;
        pos = end;
    }
    return QWEN4_OK;
}

static int qwen4_encode_ordinary_span(const Qwen4Tokenizer *tok, const uint8_t *s,
                                      size_t n, Qwen4IdSink *sink) {
    size_t chunk_bytes = psionic_bpe_chunk_bytes();
    if (chunk_bytes == 0 || n <= chunk_bytes) {
        return qwen4_encode_ordinary_chunk(tok, s, n, sink);
    }
    size_t pos = 0;
    while (pos < n) {
        size_t rem = n - pos;
        size_t cut = (rem <= chunk_bytes)
                   ? rem
                   : psionic_bpe_certified_cut(s + pos, rem, chunk_bytes, 1);
        int rc = qwen4_encode_ordinary_chunk(tok, s + pos, cut, sink);
        if (rc != QWEN4_OK) return rc;
        pos += cut;
    }
    return QWEN4_OK;
}

int qwen4_tokenize_segment(const Qwen4Tokenizer *tok, const char *text, size_t text_len,
                           int allow_special, int32_t *out_ids, size_t out_cap, size_t *out_len) {
    if (!tok || (!text && text_len > 0) || !out_len) return QWEN4_ERR_ARG;
    Qwen4IdSink sink = { out_ids, out_cap, 0 };
    const uint8_t *s = (const uint8_t *)text;

    if (!allow_special) {
        int rc = qwen4_encode_ordinary_span(tok, s, text_len, &sink);
        *out_len = sink.len;
        if (rc != QWEN4_OK) return rc;
        return (out_ids && sink.len > out_cap) ? QWEN4_ERR_NOSPC : QWEN4_OK;
    }

    /* All 276 Qwen4 special tokens begin with '<', end with '>', and contain no internal '<' or '>'. */
    size_t plain_from = 0;
    size_t scan = 0;
    while (scan < text_len) {
        const uint8_t *lt = (const uint8_t *)memchr(s + scan, '<', text_len - scan);
        if (!lt) break;
        size_t j = (size_t)(lt - s);
        size_t limit = j + tok->max_special_bytes;
        if (limit > text_len) limit = text_len;
        size_t k = j + 1u;
        int matched = 0;
        while (k < limit) {
            uint8_t c = s[k];
            if (c == '<') {
                /* Cannot be a valid special token; restart from this inner '<'. */
                scan = k;
                matched = -1;
                break;
            }
            if (c == '>') {
                int32_t sp_id = qwen4_special_lookup(tok, s + j, k - j + 1u);
                if (sp_id >= 0) {
                    if (j > plain_from) {
                        int rc = qwen4_encode_ordinary_span(tok, s + plain_from, j - plain_from, &sink);
                        if (rc != QWEN4_OK) { *out_len = sink.len; return rc; }
                    }
                    qwen4_sink_push(&sink, sp_id);
                    plain_from = k + 1u;
                    scan = k + 1u;
                    matched = 1;
                }
                break;
            }
            k++;
        }
        if (matched == 0) scan = j + 1u;
    }

    if (plain_from < text_len) {
        int rc = qwen4_encode_ordinary_span(tok, s + plain_from, text_len - plain_from, &sink);
        if (rc != QWEN4_OK) { *out_len = sink.len; return rc; }
    }

    *out_len = sink.len;
    return (out_ids && sink.len > out_cap) ? QWEN4_ERR_NOSPC : QWEN4_OK;
}

int qwen4_tokenize_segment_alloc(const Qwen4Tokenizer *tok, const char *text, size_t text_len,
                                 int allow_special, int32_t **out_ids, size_t *out_len) {
    if (!tok || (!text && text_len > 0) || !out_ids || !out_len) return QWEN4_ERR_ARG;
    *out_ids = NULL;
    *out_len = 0;
    size_t cap = text_len + 16u;
    int32_t *buf = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!buf) return QWEN4_ERR_OOM;
    size_t n = 0;
    int rc = qwen4_tokenize_segment(tok, text, text_len, allow_special, buf, cap, &n);
    if (rc == QWEN4_ERR_NOSPC) {
        free(buf);
        buf = (int32_t *)malloc((n + 1u) * sizeof(int32_t));
        if (!buf) return QWEN4_ERR_OOM;
        rc = qwen4_tokenize_segment(tok, text, text_len, allow_special, buf, n + 1u, &n);
    }
    if (rc != QWEN4_OK) {
        free(buf);
        return rc;
    }
    *out_ids = buf;
    *out_len = n;
    return QWEN4_OK;
}

/* ==========================================================================
 * Token byte lookup & RFC 3629 streaming UTF-8 decoder (errors="replace")
 * ========================================================================== */

int qwen4_tokenizer_token_bytes(const Qwen4Tokenizer *tok, int32_t id,
                                const uint8_t **out_bytes, size_t *out_len) {
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size || !out_bytes || !out_len) {
        return QWEN4_ERR_ARG;
    }
    *out_bytes = tok->arena + tok->tok_off[id];
    *out_len = tok->tok_len[id];
    return QWEN4_OK;
}

int qwen4_tokenizer_is_stop(const Qwen4Tokenizer *tok, int32_t id) {
    if (!tok) return 0;
    return (id == tok->eos_id || id == tok->pad_id) ? 1 : 0;
}

void qwen4_utf8_decoder_init(Qwen4Utf8Decoder *dec) {
    if (!dec) return;
    memset(dec, 0, sizeof(*dec));
}

static inline int qwen4_utf8_expected_len(uint8_t b0) {
    if (b0 < 0x80u) return 1;
    if (b0 >= 0xC2u && b0 <= 0xDFu) return 2;
    if (b0 >= 0xE0u && b0 <= 0xEFu) return 3;
    if (b0 >= 0xF0u && b0 <= 0xF4u) return 4;
    return 0;
}

static inline int qwen4_utf8_valid_next(uint8_t b0, int idx, uint8_t b) {
    if (idx == 1) {
        if (b0 == 0xE0u) return b >= 0xA0u && b <= 0xBFu;
        if (b0 == 0xEDu) return b >= 0x80u && b <= 0x9Fu;
        if (b0 == 0xF0u) return b >= 0x90u && b <= 0xBFu;
        if (b0 == 0xF4u) return b >= 0x80u && b <= 0x8Fu;
    }
    return (b & 0xC0u) == 0x80u;
}

static inline void qwen4_emit_bytes(char *out, size_t out_cap, size_t *written,
                                    const void *src, size_t n) {
    if (out && *written < out_cap) {
        size_t avail = out_cap - *written;
        size_t copy = n < avail ? n : avail;
        memcpy(out + *written, src, copy);
    }
    *written += n;
}

size_t qwen4_utf8_decoder_push(Qwen4Utf8Decoder *dec, const uint8_t *bytes, size_t len,
                               int is_final, char *out, size_t out_cap) {
    static const uint8_t k_fffd[3] = { 0xEFu, 0xBFu, 0xBDu };
    size_t written = 0;
    size_t i = 0;

    while (i < len) {
        uint8_t b = bytes[i];
        if (dec->pending_len == 0) {
            int need = qwen4_utf8_expected_len(b);
            if (need == 1) {
                qwen4_emit_bytes(out, out_cap, &written, &b, 1);
                i++;
            } else if (need == 0) {
                qwen4_emit_bytes(out, out_cap, &written, k_fffd, 3);
                i++;
            } else {
                dec->pending[0] = b;
                dec->pending_len = 1;
                i++;
            }
        } else {
            uint8_t b0 = dec->pending[0];
            int need = qwen4_utf8_expected_len(b0);
            if (qwen4_utf8_valid_next(b0, (int)dec->pending_len, b)) {
                dec->pending[dec->pending_len++] = b;
                i++;
                if ((int)dec->pending_len == need) {
                    qwen4_emit_bytes(out, out_cap, &written, dec->pending, (size_t)need);
                    dec->pending_len = 0;
                }
            } else {
                /* Maximal valid prefix failed: emit one U+FFFD and re-process `b`. */
                qwen4_emit_bytes(out, out_cap, &written, k_fffd, 3);
                dec->pending_len = 0;
            }
        }
    }

    if (is_final && dec->pending_len > 0) {
        qwen4_emit_bytes(out, out_cap, &written, k_fffd, 3);
        dec->pending_len = 0;
    }
    return written;
}

int qwen4_tokenizer_decode_step(const Qwen4Tokenizer *tok, Qwen4Utf8Decoder *dec,
                                int32_t id, int skip_special,
                                char *out, size_t out_cap, size_t *out_len) {
    if (!tok || !dec || !out_len || id < 0 || (uint32_t)id >= tok->vocab_size) {
        return QWEN4_ERR_ARG;
    }
    if (skip_special && id >= QWEN4_NUM_BASE_TOKENS) {
        *out_len = 0;
        return QWEN4_OK;
    }
    const uint8_t *raw = tok->arena + tok->tok_off[id];
    size_t rlen = tok->tok_len[id];
    size_t n = qwen4_utf8_decoder_push(dec, raw, rlen, 0, out, out_cap);
    if (out && n < out_cap) out[n] = '\0';
    *out_len = n;
    return (out && n >= out_cap) ? QWEN4_ERR_NOSPC : QWEN4_OK;
}

int qwen4_tokenizer_decode_flush(Qwen4Utf8Decoder *dec,
                                 char *out, size_t out_cap, size_t *out_len) {
    if (!dec || !out_len) return QWEN4_ERR_ARG;
    size_t n = qwen4_utf8_decoder_push(dec, NULL, 0, 1, out, out_cap);
    if (out && n < out_cap) out[n] = '\0';
    *out_len = n;
    return (out && n >= out_cap) ? QWEN4_ERR_NOSPC : QWEN4_OK;
}

int qwen4_tokenizer_decode(const Qwen4Tokenizer *tok, const int32_t *ids, size_t n_ids,
                           int skip_special, char *out, size_t out_cap, size_t *out_len) {
    if (!tok || (!ids && n_ids > 0) || !out_len) return QWEN4_ERR_ARG;
    Qwen4Utf8Decoder dec;
    qwen4_utf8_decoder_init(&dec);
    size_t total = 0;
    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= tok->vocab_size) return QWEN4_ERR_ARG;
        if (skip_special && id >= QWEN4_NUM_BASE_TOKENS) continue;
        const uint8_t *raw = tok->arena + tok->tok_off[id];
        size_t rlen = tok->tok_len[id];
        char *dst = (out && total < out_cap) ? (out + total) : NULL;
        size_t rem = (out && total < out_cap) ? (out_cap - total) : 0;
        total += qwen4_utf8_decoder_push(&dec, raw, rlen, 0, dst, rem);
    }
    char *dst = (out && total < out_cap) ? (out + total) : NULL;
    size_t rem = (out && total < out_cap) ? (out_cap - total) : 0;
    total += qwen4_utf8_decoder_push(&dec, NULL, 0, 1, dst, rem);
    if (out && total < out_cap) out[total] = '\0';
    *out_len = total;
    return (out && total >= out_cap) ? QWEN4_ERR_NOSPC : QWEN4_OK;
}

int qwen4_tokenizer_decode_alloc(const Qwen4Tokenizer *tok, const int32_t *ids, size_t n_ids,
                                 int skip_special, char **out_str, size_t *out_len) {
    if (!tok || (!ids && n_ids > 0) || !out_str || !out_len) return QWEN4_ERR_ARG;
    *out_str = NULL;
    *out_len = 0;
    size_t need = 0;
    int rc = qwen4_tokenizer_decode(tok, ids, n_ids, skip_special, NULL, 0, &need);
    if (rc != QWEN4_OK) return rc;
    char *buf = (char *)malloc(need + 1u);
    if (!buf) return QWEN4_ERR_OOM;
    rc = qwen4_tokenizer_decode(tok, ids, n_ids, skip_special, buf, need + 1u, &need);
    if (rc != QWEN4_OK) { free(buf); return rc; }
    *out_str = buf;
    *out_len = need;
    return QWEN4_OK;
}

/* ==========================================================================
 * Chat segment & token encoding (backed by chat-encode.coax)
 * ========================================================================== */

Qwen4ChatOptions qwen4_chat_options_default(void) {
    Qwen4ChatOptions opts;
    opts.add_generation_prompt = 1;
    opts.enable_thinking = QWEN4_TRI_NONE;
    opts.reasoning_effort = NULL;
    opts.preserve_thinking = QWEN4_TRI_TRUE;
    return opts;
}

const char *qwen4_effort_name(int effort_code) {
    switch (effort_code) {
        case QWEN4_EFFORT_OFF:   return "off";
        case QWEN4_EFFORT_LOW:   return "low";
        case QWEN4_EFFORT_HIGH:  return "high";
        case QWEN4_EFFORT_XHIGH: return "xhigh";
        default:                 return NULL;
    }
}

int qwen4_parse_mode_for_effort(int effort_code) {
    return (effort_code == QWEN4_EFFORT_OFF) ? QWEN4_PARSE_OFF : QWEN4_PARSE_ADAPTIVE;
}

int qwen4_normalize_thinking_controls(int enable_thinking, const char *reasoning_effort,
                                      int *out_effort) {
    if (!out_effort) return QWEN4_ERR_ARG;
    qwen4_coax_str eff = {
        reasoning_effort ? reasoning_effort : "",
        reasoning_effort ? (int64_t)strlen(reasoning_effort) : 0
    };
    int64_t r = q4_normalize_thinking((int64_t)enable_thinking, eff);
    if (r < 0) return QWEN4_ERR_THINKING;
    *out_effort = (int)r;
    return QWEN4_OK;
}

static int qwen4_map_chat_err(int64_t code, char *err, size_t err_cap) {
    switch (code) {
        case Q4C_ERR_EFFORT:
        case Q4C_ERR_CONFLICT:
            qwen4_set_err(err, err_cap, "incompatible enable_thinking and reasoning_effort");
            return QWEN4_ERR_THINKING;
        case Q4C_ERR_ROLE:
            qwen4_set_err(err, err_cap, "unsupported message role");
            return QWEN4_ERR_ROLE;
        case Q4C_ERR_JSON:
            qwen4_set_err(err, err_cap, "invalid messages or tools JSON");
            return QWEN4_ERR_JSON;
        case Q4C_ERR_PART:
            qwen4_set_err(err, err_cap, "unsupported multimodal content part type");
            return QWEN4_ERR_CONTENT;
        case Q4C_ERR_TOOL:
        case Q4C_ERR_ARGS:
            qwen4_set_err(err, err_cap, "unsupported tool specification");
            return QWEN4_ERR_TOOL;
        default:
            qwen4_set_err(err, err_cap, "chat encoding capacity exceeded (%lld)", (long long)code);
            return QWEN4_ERR_NOSPC;
    }
}

int qwen4_encode_chat_segments(const char *messages_json, size_t messages_len,
                               const char *tools_json, size_t tools_len,
                               const Qwen4ChatOptions *opts,
                               Qwen4EncodedSegment **out_segs, size_t *out_seg_count,
                               char **out_render_buf, size_t *out_render_len,
                               int *out_effort, char *err, size_t err_cap) {
    if (!messages_json || !out_segs || !out_seg_count || !out_render_buf || !out_render_len) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_encode_chat_segments");
        return QWEN4_ERR_ARG;
    }
    *out_segs = NULL;
    *out_seg_count = 0;
    *out_render_buf = NULL;
    *out_render_len = 0;

    Qwen4ChatOptions def_opts = qwen4_chat_options_default();
    const Qwen4ChatOptions *o = opts ? opts : &def_opts;

    qwen4_coax_str c_msgs = { messages_json, (int64_t)messages_len };
    qwen4_coax_str c_tools = { tools_json ? tools_json : "", tools_json ? (int64_t)tools_len : 0 };
    qwen4_coax_str c_eff = {
        o->reasoning_effort ? o->reasoning_effort : "",
        o->reasoning_effort ? (int64_t)strlen(o->reasoning_effort) : 0
    };

    size_t total_in = messages_len + (tools_json ? tools_len : 0) + 1024u;
    size_t jnode_cap = total_in / 2u + 512u;
    size_t seg_cap = 256u;
    size_t byte_cap = total_in * 2u + 2048u;

    for (int attempt = 0; attempt < 8; attempt++) {
        qwen4_coax_jvnode *jnodes = (qwen4_coax_jvnode *)malloc(jnode_cap * sizeof(qwen4_coax_jvnode));
        qwen4_coax_seg *segs = (qwen4_coax_seg *)malloc(seg_cap * sizeof(qwen4_coax_seg));
        uint8_t *bytes = (uint8_t *)malloc(byte_cap + 1u);
        if (!jnodes || !segs || !bytes) {
            free(jnodes); free(segs); free(bytes);
            qwen4_set_err(err, err_cap, "out of memory encoding Qwen4 chat");
            return QWEN4_ERR_OOM;
        }

        int64_t n_segs = 0;
        int64_t n_bytes = 0;
        int64_t eff_out = 0;
        qwen4_v_jvnode v_jn = { jnodes, (int64_t)jnode_cap };
        qwen4_v_seg v_seg = { segs, (int64_t)seg_cap };
        qwen4_v_u8 v_bytes = { bytes, (int64_t)byte_cap };
        qwen4_v_s64 v_ns = { &n_segs, 1 };
        qwen4_v_s64 v_nb = { &n_bytes, 1 };
        qwen4_v_s64 v_eff = { &eff_out, 1 };

        int64_t rc = q4_chat_encode_json(
            c_msgs, c_tools,
            o->add_generation_prompt != 0,
            (int64_t)o->enable_thinking,
            c_eff,
            (int64_t)o->preserve_thinking,
            v_jn, v_seg, v_bytes, v_ns, v_nb, v_eff);

        free(jnodes);

        if (rc == Q4C_OK) {
            bytes[n_bytes] = '\0';
            Qwen4EncodedSegment *pub_segs =
                (Qwen4EncodedSegment *)malloc(((size_t)n_segs + 1u) * sizeof(Qwen4EncodedSegment));
            if (!pub_segs) {
                free(segs); free(bytes);
                qwen4_set_err(err, err_cap, "out of memory allocating Qwen4EncodedSegment array");
                return QWEN4_ERR_OOM;
            }
            for (int64_t i = 0; i < n_segs; i++) {
                pub_segs[i].off = (size_t)segs[i].off;
                pub_segs[i].len = (size_t)segs[i].len;
                pub_segs[i].allow_special = segs[i].allow_special ? 1 : 0;
                pub_segs[i].trainable = segs[i].trainable ? 1 : 0;
            }
            free(segs);
            *out_segs = pub_segs;
            *out_seg_count = (size_t)n_segs;
            *out_render_buf = (char *)bytes;
            *out_render_len = (size_t)n_bytes;
            if (out_effort) *out_effort = (int)eff_out;
            return QWEN4_OK;
        }

        free(segs);
        free(bytes);

        if (rc != Q4C_ERR_CAP && rc != Q4C_ERR_JSON) {
            return qwen4_map_chat_err(rc, err, err_cap);
        }
        /* Q4C_ERR_JSON can occur if jnode_cap was exhausted on huge inputs; retry once with larger jnode_cap,
           then fail immediately if JSON is genuinely malformed on the second attempt. */
        if (rc == Q4C_ERR_JSON && jnode_cap > total_in + 1024u) {
            return qwen4_map_chat_err(rc, err, err_cap);
        }
        jnode_cap *= 2u;
        seg_cap *= 2u;
        byte_cap *= 2u;
    }

    qwen4_set_err(err, err_cap, "chat encoding exceeded maximum retry capacity");
    return QWEN4_ERR_NOSPC;
}

int qwen4_encode_chat_tokens(const Qwen4Tokenizer *tok,
                             const char *messages_json, size_t messages_len,
                             const char *tools_json, size_t tools_len,
                             const Qwen4ChatOptions *opts,
                             int32_t **out_ids, int32_t **out_labels, size_t *out_len,
                             int *out_effort, char *err, size_t err_cap) {
    if (!tok || !messages_json || !out_ids || !out_len) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_encode_chat_tokens");
        return QWEN4_ERR_ARG;
    }
    *out_ids = NULL;
    if (out_labels) *out_labels = NULL;
    *out_len = 0;

    Qwen4EncodedSegment *segs = NULL;
    size_t n_segs = 0;
    char *render_buf = NULL;
    size_t render_len = 0;
    int rc = qwen4_encode_chat_segments(messages_json, messages_len, tools_json, tools_len,
                                        opts, &segs, &n_segs, &render_buf, &render_len,
                                        out_effort, err, err_cap);
    if (rc != QWEN4_OK) return rc;

    size_t cap = render_len + 32u;
    int32_t *ids = (int32_t *)malloc(cap * sizeof(int32_t));
    int32_t *labels = out_labels ? (int32_t *)malloc(cap * sizeof(int32_t)) : NULL;
    if (!ids || (out_labels && !labels)) {
        free(ids); free(labels); free(segs); free(render_buf);
        qwen4_set_err(err, err_cap, "out of memory allocating token buffer");
        return QWEN4_ERR_OOM;
    }

    size_t total = 0;
    for (size_t i = 0; i < n_segs; i++) {
        if (segs[i].len == 0) continue;
        size_t seg_toks = 0;
        rc = qwen4_tokenize_segment(tok, render_buf + segs[i].off, segs[i].len,
                                    segs[i].allow_special,
                                    ids + total, cap - total, &seg_toks);
        if (rc == QWEN4_ERR_NOSPC) {
            size_t new_cap = (total + seg_toks) * 2u + 32u;
            int32_t *nids = (int32_t *)realloc(ids, new_cap * sizeof(int32_t));
            if (!nids) {
                free(ids); free(labels); free(segs); free(render_buf);
                return QWEN4_ERR_OOM;
            }
            ids = nids;
            if (out_labels) {
                int32_t *nlbl = (int32_t *)realloc(labels, new_cap * sizeof(int32_t));
                if (!nlbl) {
                    free(ids); free(labels); free(segs); free(render_buf);
                    return QWEN4_ERR_OOM;
                }
                labels = nlbl;
            }
            cap = new_cap;
            rc = qwen4_tokenize_segment(tok, render_buf + segs[i].off, segs[i].len,
                                        segs[i].allow_special,
                                        ids + total, cap - total, &seg_toks);
        }
        if (rc != QWEN4_OK) {
            free(ids); free(labels); free(segs); free(render_buf);
            qwen4_set_err(err, err_cap, "failed tokenizing segment %zu", i);
            return rc;
        }
        if (labels) {
            if (segs[i].trainable) {
                memcpy(labels + total, ids + total, seg_toks * sizeof(int32_t));
            } else {
                for (size_t k = 0; k < seg_toks; k++) labels[total + k] = QWEN4_IGNORE_INDEX;
            }
        }
        total += seg_toks;
    }

    free(segs);
    free(render_buf);
    *out_ids = ids;
    if (out_labels) *out_labels = labels;
    *out_len = total;
    return QWEN4_OK;
}

/* ==========================================================================
 * Streaming <think> + XML <tool_call> parser (backed by tool-parse.coax)
 * ========================================================================== */

const char *qwen4_phase_name(int phase) {
    switch (phase) {
        case QWEN4_PHASE_RAW_START: return "raw_start";
        case QWEN4_PHASE_THINK:     return "think";
        case QWEN4_PHASE_CONTENT:   return "content";
        case QWEN4_PHASE_TOOL_CALL: return "tool_call";
        case QWEN4_PHASE_EXEC_CALL: return "exec_call";
        case QWEN4_PHASE_STOP:      return "stop";
        default:                    return "content";
    }
}

size_t qwen4_partial_open_suffix(const char *s, size_t len, size_t from, const char *tag) {
    if (!s || !tag || from >= len) return 0;
    qwen4_coax_str cs = { s, (int64_t)len };
    qwen4_coax_str ct = { tag, (int64_t)strlen(tag) };
    int64_t k = q4p_partial_suffix(cs, (int64_t)from, ct);
    return k > 0 ? (size_t)k : 0;
}

static void qwen4_clear_delta_calls(Qwen4StreamParser *sp) {
    for (size_t i = 0; i < sp->delta_calls_len; i++) {
        free(sp->delta_calls[i].name);
        free(sp->delta_calls[i].arguments_json);
    }
    sp->delta_calls_len = 0;
}

int qwen4_stream_parser_init(Qwen4StreamParser *sp, int parse_mode,
                             const char *tools_json, size_t tools_len) {
    if (!sp) return QWEN4_ERR_ARG;
    memset(sp, 0, sizeof(*sp));
    qwen4_coax_parse_state st;
    memset(&st, 0, sizeof(st));
    qwen4_v_parse_state vst = { &st, 1 };
    qwen4_coax_token_state tst;
    memset(&tst, 0, sizeof(tst));
    qwen4_v_token_state vtst = { &tst, 1 };
    if (q4_parse_init(vst, (int64_t)parse_mode) != Q4P_OK ||
        q4_token_stream_init(vtst, (int64_t)parse_mode) != Q4P_OK) {
        return QWEN4_ERR_ARG;
    }
    sp->phase = st.phase;
    sp->cursor = st.cursor;
    sp->content_base = st.content_base;
    sp->emitted_calls = st.emitted_calls;
    sp->incomplete = st.incomplete ? 1 : 0;
    sp->no_tools = st.no_tools ? 1 : 0;
    sp->tok_seq = tst.seq;
    sp->tok_in_tool_span = tst.in_tool_span ? 1 : 0;
    sp->tok_mode_active = 0;
    sp->tok_span_start = 0;
    qwen4_utf8_decoder_init(&sp->utf8);

    if (tools_json && tools_len > 0) {
        sp->tools_json = (char *)malloc(tools_len + 1u);
        if (!sp->tools_json) return QWEN4_ERR_OOM;
        memcpy(sp->tools_json, tools_json, tools_len);
        sp->tools_json[tools_len] = '\0';
        sp->tools_len = tools_len;
    }
    return QWEN4_OK;
}

void qwen4_stream_parser_free(Qwen4StreamParser *sp) {
    if (!sp) return;
    qwen4_clear_delta_calls(sp);
    free(sp->delta_calls);
    free(sp->acc);
    free(sp->tools_json);
    free(sp->jnodes_buf);
    memset(sp, 0, sizeof(*sp));
}

static int qwen4_sp_append(Qwen4StreamParser *sp, const char *s, size_t n) {
    if (n == 0) return QWEN4_OK;
    if (sp->acc_len + n + 1u > sp->acc_cap) {
        size_t ncap = sp->acc_cap ? sp->acc_cap * 2u : 512u;
        while (ncap < sp->acc_len + n + 1u) ncap *= 2u;
        char *nbuf = (char *)realloc(sp->acc, ncap);
        if (!nbuf) return QWEN4_ERR_OOM;
        sp->acc = nbuf;
        sp->acc_cap = ncap;
    }
    memcpy(sp->acc + sp->acc_len, s, n);
    sp->acc_len += n;
    sp->acc[sp->acc_len] = '\0';
    return QWEN4_OK;
}

static int qwen4_sp_step(Qwen4StreamParser *sp, int is_final,
                         Qwen4ParseDelta *out_delta, char *err, size_t err_cap) {
    qwen4_clear_delta_calls(sp);
    memset(out_delta, 0, sizeof(*out_delta));

    qwen4_coax_parse_state saved;
    saved.phase = sp->phase;
    saved.cursor = sp->cursor;
    saved.content_base = sp->content_base;
    saved.emitted_calls = sp->emitted_calls;
    saved.incomplete = sp->incomplete != 0;
    saved.no_tools = sp->no_tools != 0;

    size_t need_jnodes = (sp->tools_len + sp->acc_len) / 2u + 256u;
    size_t call_cap = 16u;
    size_t cbyte_cap = sp->acc_len * 2u + 512u;

    for (int attempt = 0; attempt < 6; attempt++) {
        if (sp->jnodes_cap < need_jnodes) {
            void *nj = realloc(sp->jnodes_buf, need_jnodes * sizeof(qwen4_coax_jvnode));
            if (!nj) return QWEN4_ERR_OOM;
            sp->jnodes_buf = nj;
            sp->jnodes_cap = need_jnodes;
        }
        qwen4_coax_call_span *spans =
            (qwen4_coax_call_span *)malloc(call_cap * sizeof(qwen4_coax_call_span));
        uint8_t *cbytes = (uint8_t *)malloc(cbyte_cap);
        if (!spans || !cbytes) {
            free(spans); free(cbytes);
            return QWEN4_ERR_OOM;
        }

        qwen4_coax_parse_state st = saved;
        qwen4_coax_step_out step;
        memset(&step, 0, sizeof(step));

        qwen4_v_parse_state vst = { &st, 1 };
        qwen4_coax_str c_acc = { sp->acc ? sp->acc : "", (int64_t)sp->acc_len };
        qwen4_coax_str c_tools = { sp->tools_json ? sp->tools_json : "", (int64_t)sp->tools_len };
        qwen4_v_jvnode vjn = { (qwen4_coax_jvnode *)sp->jnodes_buf, (int64_t)sp->jnodes_cap };
        qwen4_v_call_span vsp = { spans, (int64_t)call_cap };
        qwen4_v_u8 vcb = { cbytes, (int64_t)cbyte_cap };
        qwen4_v_step_out vout = { &step, 1 };

        int64_t rc = q4_parse_step(vst, c_acc, c_tools, is_final != 0, vjn, vsp, vcb, vout);
        if (rc == Q4P_OK) {
            sp->phase = st.phase;
            sp->cursor = st.cursor;
            sp->content_base = st.content_base;
            sp->emitted_calls = st.emitted_calls;
            sp->incomplete = st.incomplete ? 1 : 0;
            sp->no_tools = st.no_tools ? 1 : 0;

            size_t nc = (size_t)step.new_calls;
            if (nc > 0) {
                if (nc > sp->delta_calls_cap) {
                    Qwen4ToolCall *ndc =
                        (Qwen4ToolCall *)realloc(sp->delta_calls, nc * sizeof(Qwen4ToolCall));
                    if (!ndc) { free(spans); free(cbytes); return QWEN4_ERR_OOM; }
                    sp->delta_calls = ndc;
                    sp->delta_calls_cap = nc;
                }
                for (size_t i = 0; i < nc; i++) {
                    size_t nl = (size_t)spans[i].name_len;
                    size_t al = (size_t)spans[i].args_len;
                    char *nm = (char *)malloc(nl + 1u);
                    char *ag = (char *)malloc(al + 1u);
                    if (!nm || !ag) {
                        free(nm); free(ag); free(spans); free(cbytes);
                        return QWEN4_ERR_OOM;
                    }
                    memcpy(nm, cbytes + spans[i].name_off, nl);
                    nm[nl] = '\0';
                    memcpy(ag, cbytes + spans[i].args_off, al);
                    ag[al] = '\0';
                    sp->delta_calls[i].name = nm;
                    sp->delta_calls[i].arguments_json = ag;
                    sp->delta_calls[i].open_token_id = QWEN4_TOK_TOOL_CALL_OPEN;
                    sp->delta_calls[i].close_token_id = QWEN4_TOK_TOOL_CALL_CLOSE;
                    sp->delta_calls_len++;
                }
            }
            free(spans);
            free(cbytes);

            out_delta->reasoning = (sp->acc ? sp->acc : "") + step.reasoning_off;
            out_delta->reasoning_len = (size_t)step.reasoning_len;
            out_delta->content = (sp->acc ? sp->acc : "") + step.content_off;
            out_delta->content_len = (size_t)step.content_len;
            out_delta->calls = sp->delta_calls;
            out_delta->n_calls = sp->delta_calls_len;
            out_delta->incomplete = sp->incomplete;
            return QWEN4_OK;
        }

        free(spans);
        free(cbytes);

        if (rc == Q4P_ERR_JSON && sp->jnodes_cap > sp->tools_len + 512u) {
            qwen4_set_err(err, err_cap, "invalid tools JSON in Qwen4StreamParser");
            return QWEN4_ERR_JSON;
        }
        need_jnodes *= 2u;
        call_cap *= 2u;
        cbyte_cap *= 2u;
    }

    qwen4_set_err(err, err_cap, "Qwen4StreamParser exceeded capacity limits");
    return QWEN4_ERR_NOSPC;
}

static int qwen4_decode_auth_span_coax(const char *inner, size_t inner_len,
                                       const char *tools_json, size_t tools_len,
                                       void **io_jnodes, size_t *io_jnodes_cap,
                                       char **out_name, char **out_args,
                                       char *err, size_t err_cap) {
    size_t need_jnodes = (tools_len + inner_len) / 2u + 256u;
    size_t cbyte_cap = inner_len * 2u + 512u;

    for (int attempt = 0; attempt < 6; attempt++) {
        if (*io_jnodes_cap < need_jnodes) {
            void *nj = realloc(*io_jnodes, need_jnodes * sizeof(qwen4_coax_jvnode));
            if (!nj) return QWEN4_ERR_OOM;
            *io_jnodes = nj;
            *io_jnodes_cap = need_jnodes;
        }
        uint8_t *cbytes = (uint8_t *)malloc(cbyte_cap);
        if (!cbytes) return QWEN4_ERR_OOM;

        qwen4_coax_call_span span;
        memset(&span, 0, sizeof(span));
        qwen4_coax_str c_inner = { inner ? inner : "", (int64_t)inner_len };
        qwen4_coax_str c_tools = { tools_json ? tools_json : "", (int64_t)tools_len };
        qwen4_v_jvnode vjn = { (qwen4_coax_jvnode *)*io_jnodes, (int64_t)*io_jnodes_cap };
        qwen4_v_u8 vcb = { cbytes, (int64_t)cbyte_cap };
        qwen4_v_call_span vsp = { &span, 1 };

        int64_t rc = q4_parse_authenticated_tool_span(c_inner, c_tools, vjn, vcb, vsp);
        if (rc == Q4P_OK) {
            size_t nl = (size_t)span.name_len;
            size_t al = (size_t)span.args_len;
            char *nm = (char *)malloc(nl + 1u);
            char *ag = (char *)malloc(al + 1u);
            if (!nm || !ag) {
                free(nm); free(ag); free(cbytes);
                return QWEN4_ERR_OOM;
            }
            memcpy(nm, cbytes + span.name_off, nl);
            nm[nl] = '\0';
            memcpy(ag, cbytes + span.args_off, al);
            ag[al] = '\0';
            free(cbytes);
            *out_name = nm;
            *out_args = ag;
            return QWEN4_OK;
        }

        free(cbytes);
        if (rc == Q4P_ERR_FORMAT) {
            qwen4_set_err(err, err_cap, "invalid tool-call function/parameter markup");
            return QWEN4_ERR_FORMAT;
        }
        if (rc == Q4P_ERR_JSON && *io_jnodes_cap > tools_len + 512u) {
            qwen4_set_err(err, err_cap, "invalid tools JSON in Qwen4StreamParser");
            return QWEN4_ERR_JSON;
        }
        need_jnodes *= 2u;
        cbyte_cap *= 2u;
    }

    qwen4_set_err(err, err_cap, "Qwen4StreamParser exceeded capacity limits");
    return QWEN4_ERR_NOSPC;
}

int qwen4_stream_parser_push_text(Qwen4StreamParser *sp, const char *text, size_t text_len,
                                  Qwen4ParseDelta *out_delta, char *err, size_t err_cap) {
    if (!sp || (!text && text_len > 0) || !out_delta) return QWEN4_ERR_ARG;
    sp->tok_mode_active = 0;
    int rc = qwen4_sp_append(sp, text, text_len);
    if (rc != QWEN4_OK) return rc;
    return qwen4_sp_step(sp, 0, out_delta, err, err_cap);
}

int qwen4_stream_parser_push_token(Qwen4StreamParser *sp, const Qwen4Tokenizer *tok,
                                   int32_t token_id, Qwen4ParseDelta *out_delta,
                                   char *err, size_t err_cap) {
    if (!sp || !tok || !out_delta || token_id < 0 || (uint32_t)token_id >= tok->vocab_size) {
        return QWEN4_ERR_ARG;
    }
    qwen4_clear_delta_calls(sp);
    memset(out_delta, 0, sizeof(*out_delta));
    sp->tok_mode_active = 1;

    int64_t prev_phase = sp->phase;
    int prev_in_tool = sp->tok_in_tool_span;

    qwen4_coax_token_state tst;
    tst.phase = sp->phase;
    tst.seq = sp->tok_seq;
    tst.in_tool_span = sp->tok_in_tool_span != 0;
    tst.incomplete = sp->incomplete != 0;
    tst.no_tools = sp->no_tools != 0;

    qwen4_coax_token_step_out tout;
    memset(&tout, 0, sizeof(tout));
    qwen4_v_token_state vtst = { &tst, 1 };
    qwen4_v_token_step_out vout = { &tout, 1 };

    int is_stop = qwen4_tokenizer_is_stop(tok, token_id);
    int64_t trc = q4_token_stream_step(vtst, (int64_t)token_id, is_stop != 0, vout);
    if (trc != Q4P_OK) return QWEN4_ERR_ARG;

    sp->phase = tst.phase;
    sp->tok_seq = tst.seq;
    sp->tok_in_tool_span = tst.in_tool_span ? 1 : 0;
    sp->incomplete = tst.incomplete ? 1 : 0;

    if (tout.phase_changed) {
        out_delta->phase_changed = 1;
        out_delta->from_phase = (int)tout.from_phase;
        out_delta->to_phase = (int)tout.to_phase;
        out_delta->phase_token_id = (int32_t)tout.token_id;
        out_delta->phase_seq = tout.seq;
    }

    char ubuf[1024];

    /* If a structural special-token delimiter closes or leaves a phase while incomplete
       UTF-8 prefix bytes are buffered, flush U+FFFD into the departing phase so token-by-token
       streaming matches qwen4_parse_assistant_ids / qwen4_tokenizer_decode bit-for-bit. */
    if (sp->utf8.pending_len > 0 &&
        (tout.phase_changed || tout.disp == Q4P_DISP_CLOSE_TOOL || tout.disp == Q4P_DISP_CLOSE_EXEC)) {
        size_t flen = qwen4_utf8_decoder_push(&sp->utf8, NULL, 0, 1, ubuf, sizeof(ubuf));
        size_t flush_off = sp->acc_len;
        int rc = qwen4_sp_append(sp, ubuf, flen);
        if (rc != QWEN4_OK) return rc;
        if (prev_phase == QWEN4_PHASE_THINK) {
            out_delta->reasoning = (sp->acc ? sp->acc : "") + flush_off;
            out_delta->reasoning_len = flen;
        } else if (prev_phase == QWEN4_PHASE_CONTENT) {
            out_delta->content = (sp->acc ? sp->acc : "") + flush_off;
            out_delta->content_len = flen;
        }
    }

    if (tout.phase_changed && tout.to_phase == QWEN4_PHASE_CONTENT && tout.from_phase == QWEN4_PHASE_THINK) {
        sp->content_base = (int64_t)sp->acc_len;
        sp->cursor = (int64_t)sp->acc_len;
        out_delta->incomplete = sp->incomplete;
        return QWEN4_OK;
    }

    if ((tout.phase_changed && tout.to_phase == QWEN4_PHASE_TOOL_CALL) ||
        (!tout.phase_changed && !prev_in_tool && sp->tok_in_tool_span)) {
        if (tout.phase_changed && tout.to_phase == QWEN4_PHASE_TOOL_CALL) {
            sp->cursor = (int64_t)sp->acc_len;
        }
        int rc = qwen4_sp_append(sp, "<tool_call>", 11u);
        if (rc != QWEN4_OK) return rc;
        sp->tok_span_start = sp->acc_len;
        out_delta->incomplete = sp->incomplete;
        return QWEN4_OK;
    }

    if (tout.disp == Q4P_DISP_EMIT_THINK ||
        tout.disp == Q4P_DISP_EMIT_CONTENT ||
        tout.disp == Q4P_DISP_ACCUM_TOOL ||
        tout.disp == Q4P_DISP_ACCUM_EXEC) {
        const uint8_t *raw = tok->arena + tok->tok_off[token_id];
        size_t rlen = tok->tok_len[token_id];
        size_t ulen = qwen4_utf8_decoder_push(&sp->utf8, raw, rlen, 0, ubuf, sizeof(ubuf));
        size_t off = sp->acc_len;
        int rc = qwen4_sp_append(sp, ubuf, ulen);
        if (rc != QWEN4_OK) return rc;
        if (tout.disp == Q4P_DISP_EMIT_THINK) {
            out_delta->reasoning = (sp->acc ? sp->acc : "") + off;
            out_delta->reasoning_len = ulen;
        } else if (tout.disp == Q4P_DISP_EMIT_CONTENT) {
            out_delta->content = (sp->acc ? sp->acc : "") + off;
            out_delta->content_len = ulen;
        } else if (tout.disp == Q4P_DISP_ACCUM_TOOL) {
            sp->cursor = sp->cursor; /* keep first <tool_call> cursor for q4_xml_skip_plan */
        }
        out_delta->incomplete = sp->incomplete;
        return QWEN4_OK;
    }

    if (tout.disp == Q4P_DISP_CLOSE_TOOL) {
        const char *inner_ptr = (sp->acc ? sp->acc : "") + sp->tok_span_start;
        size_t inner_len = (sp->acc_len >= sp->tok_span_start) ? (sp->acc_len - sp->tok_span_start) : 0u;
        char *nm = NULL;
        char *ag = NULL;
        int drc = qwen4_decode_auth_span_coax(inner_ptr, inner_len,
                                              sp->tools_json, sp->tools_len,
                                              &sp->jnodes_buf, &sp->jnodes_cap,
                                              &nm, &ag, err, err_cap);
        int arc = qwen4_sp_append(sp, "</tool_call>", 12u);
        if (arc != QWEN4_OK) {
            free(nm); free(ag);
            return arc;
        }
        sp->tok_span_start = sp->acc_len;
        if (drc == QWEN4_OK) {
            if (sp->delta_calls_cap < 1u) {
                Qwen4ToolCall *ndc = (Qwen4ToolCall *)realloc(sp->delta_calls, sizeof(Qwen4ToolCall));
                if (!ndc) { free(nm); free(ag); return QWEN4_ERR_OOM; }
                sp->delta_calls = ndc;
                sp->delta_calls_cap = 1u;
            }
            sp->delta_calls[0].name = nm;
            sp->delta_calls[0].arguments_json = ag;
            sp->delta_calls[0].open_token_id = (int32_t)tout.open_token_id;
            sp->delta_calls[0].close_token_id = (int32_t)tout.close_token_id;
            sp->delta_calls_len = 1u;
            sp->emitted_calls++;
            out_delta->calls = sp->delta_calls;
            out_delta->n_calls = 1u;
        } else if (drc != QWEN4_ERR_FORMAT) {
            return drc;
        }
        out_delta->incomplete = sp->incomplete;
        return QWEN4_OK;
    }

    if (tout.disp == Q4P_DISP_CLOSE_EXEC) {
        out_delta->exec_closed = 1;
        out_delta->exec_open_token_id = (int32_t)tout.open_token_id;
        out_delta->exec_close_token_id = (int32_t)tout.close_token_id;
    }

    out_delta->incomplete = sp->incomplete;
    return QWEN4_OK;
}

int qwen4_stream_parser_finish(Qwen4StreamParser *sp, Qwen4ParseDelta *out_delta,
                               char *err, size_t err_cap) {
    if (!sp || !out_delta) return QWEN4_ERR_ARG;
    if (sp->tok_mode_active) {
        qwen4_clear_delta_calls(sp);
        memset(out_delta, 0, sizeof(*out_delta));
        if (sp->utf8.pending_len > 0 && sp->phase != QWEN4_PHASE_STOP) {
            char ubuf[16];
            size_t flen = qwen4_utf8_decoder_push(&sp->utf8, NULL, 0, 1, ubuf, sizeof(ubuf));
            size_t off = sp->acc_len;
            int rc = qwen4_sp_append(sp, ubuf, flen);
            if (rc != QWEN4_OK) return rc;
            if (sp->phase == QWEN4_PHASE_THINK) {
                out_delta->reasoning = (sp->acc ? sp->acc : "") + off;
                out_delta->reasoning_len = flen;
            } else if (sp->phase == QWEN4_PHASE_CONTENT) {
                out_delta->content = (sp->acc ? sp->acc : "") + off;
                out_delta->content_len = flen;
            }
        }
        qwen4_coax_token_state tst;
        tst.phase = sp->phase;
        tst.seq = sp->tok_seq;
        tst.in_tool_span = sp->tok_in_tool_span != 0;
        tst.incomplete = sp->incomplete != 0;
        tst.no_tools = sp->no_tools != 0;
        qwen4_v_token_state vtst = { &tst, 1 };
        (void)q4_token_stream_finish(vtst);
        sp->incomplete = tst.incomplete ? 1 : 0;
        out_delta->incomplete = sp->incomplete;
        return QWEN4_OK;
    }
    if (sp->utf8.pending_len > 0) {
        char ubuf[16];
        size_t flen = qwen4_utf8_decoder_push(&sp->utf8, NULL, 0, 1, ubuf, sizeof(ubuf));
        int rc = qwen4_sp_append(sp, ubuf, flen);
        if (rc != QWEN4_OK) return rc;
    }
    return qwen4_sp_step(sp, 1, out_delta, err, err_cap);
}

/* ==========================================================================
 * Exact token-ID assistant response parser (encoding_qwen4.py parity)
 * ========================================================================== */

void qwen4_parsed_message_free(Qwen4ParsedMessage *msg) {
    if (!msg) return;
    free(msg->reasoning_content);
    free(msg->content);
    for (size_t i = 0; i < msg->n_tool_calls; i++) {
        free(msg->tool_calls[i].name);
        free(msg->tool_calls[i].arguments_json);
    }
    free(msg->tool_calls);
    memset(msg, 0, sizeof(*msg));
}

/* Validate `_TOOLCALL_RE.fullmatch(TOOL_CALL_O + inner + TOOL_CALL_C)` and extract raw name & body. */
static int qwen4_fullmatch_inner_toolcall(const char *inner, size_t len,
                                          size_t *out_name_off, size_t *out_name_len,
                                          size_t *out_body_off, size_t *out_body_len) {
    size_t p = 0;
    if (len >= 11 && memcmp(inner, "\n<function=", 11) == 0) {
        p = 11;
    } else if (len >= 12 && memcmp(inner, "\r\n<function=", 12) == 0) {
        p = 12;
    } else {
        return -1;
    }

    size_t tail = 0;
    if (len >= p + 12 && memcmp(inner + len - 12, "</function>\n", 12) == 0) {
        tail = len - 12;
    } else if (len >= p + 13 && memcmp(inner + len - 13, "</function>\r\n", 13) == 0) {
        tail = len - 13;
    } else {
        return -1;
    }

    /* Non-greedy `(?P<name>.*?)>\r?\n`: find earliest `>\n` or `>\r\n` in [p .. tail]. */
    for (size_t i = p; i < tail; i++) {
        if (inner[i] == '>') {
            if (i + 1 <= tail && inner[i + 1] == '\n') {
                *out_name_off = p;
                *out_name_len = i - p;
                *out_body_off = i + 2;
                *out_body_len = tail - (i + 2);
                return 0;
            }
            if (i + 2 <= tail && inner[i + 1] == '\r' && inner[i + 2] == '\n') {
                *out_name_off = p;
                *out_name_len = i - p;
                *out_body_off = i + 3;
                *out_body_len = tail - (i + 3);
                return 0;
            }
        }
    }
    return -1;
}

int qwen4_parse_assistant_ids(const Qwen4Tokenizer *tok,
                              const int32_t *ids, size_t n_ids,
                              const char *tools_json, size_t tools_len,
                              Qwen4ParsedMessage *out_msg,
                              char *err, size_t err_cap) {
    if (!tok || (!ids && n_ids > 0) || !out_msg) {
        qwen4_set_err(err, err_cap, "NULL argument to qwen4_parse_assistant_ids");
        return QWEN4_ERR_ARG;
    }
    memset(out_msg, 0, sizeof(*out_msg));

    /* Truncate at first <|im_end|> (248046) if present. */
    size_t n = n_ids;
    for (size_t i = 0; i < n_ids; i++) {
        if (ids[i] == QWEN4_TOK_IM_END) {
            n = i;
            break;
        }
    }

    size_t start = 0;
    if (n > 0 && ids[0] == QWEN4_TOK_THINK_OPEN) {
        size_t close = n;
        for (size_t i = 1; i < n; i++) {
            if (ids[i] == QWEN4_TOK_THINK_CLOSE) { close = i; break; }
        }
        if (close == n) {
            qwen4_set_err(err, err_cap, "incomplete assistant block: missing </think> control ID");
            return QWEN4_ERR_INCOMPLETE;
        }
        size_t rlen = 0;
        int rc = qwen4_tokenizer_decode_alloc(tok, ids + 1, close - 1, 0, &out_msg->reasoning_content, &rlen);
        if (rc != QWEN4_OK) return rc;
        out_msg->has_reasoning = 1;
        start = close + 1u;
    }

    size_t first_tc = n;
    for (size_t i = start; i < n; i++) {
        if (ids[i] == QWEN4_TOK_TOOL_CALL_OPEN) { first_tc = i; break; }
    }

    char *prefix = NULL;
    size_t prefix_len = 0;
    int rc = qwen4_tokenizer_decode_alloc(tok, ids + start, first_tc - start, 0, &prefix, &prefix_len);
    if (rc != QWEN4_OK) { qwen4_parsed_message_free(out_msg); return rc; }
    if (prefix_len > 0) {
        out_msg->has_content = 1;
        out_msg->content = prefix;
    } else {
        free(prefix);
    }

    if (first_tc == n) return QWEN4_OK;

    size_t cap = 4u;
    out_msg->tool_calls = (Qwen4ToolCall *)calloc(cap, sizeof(Qwen4ToolCall));
    if (!out_msg->tool_calls) {
        qwen4_parsed_message_free(out_msg);
        return QWEN4_ERR_OOM;
    }

    size_t pos = first_tc;
    while (pos < n) {
        size_t close = n;
        for (size_t i = pos + 1u; i < n; i++) {
            if (ids[i] == QWEN4_TOK_TOOL_CALL_CLOSE) { close = i; break; }
        }
        if (close == n) {
            qwen4_parsed_message_free(out_msg);
            qwen4_set_err(err, err_cap, "incomplete assistant block: missing </tool_call> control ID");
            return QWEN4_ERR_INCOMPLETE;
        }

        char *inner = NULL;
        size_t inner_len = 0;
        rc = qwen4_tokenizer_decode_alloc(tok, ids + pos + 1u, close - (pos + 1u), 0, &inner, &inner_len);
        if (rc != QWEN4_OK) {
            qwen4_parsed_message_free(out_msg);
            return rc;
        }

        size_t name_off = 0, name_len = 0, body_off = 0, body_len = 0;
        if (qwen4_fullmatch_inner_toolcall(inner, inner_len, &name_off, &name_len, &body_off, &body_len) != 0) {
            free(inner);
            qwen4_parsed_message_free(out_msg);
            qwen4_set_err(err, err_cap, "invalid tool-call function/parameter markup");
            return QWEN4_ERR_FORMAT;
        }

        /* Delegate parameter parsing + optional JSON-Schema coercion to tool-parse.coax
           using a synthetic non-empty placeholder function name if raw name is whitespace-only,
           while preserving exact raw `name` for encoding_qwen4.py parity. */
        const char *fn_for_schema = inner + name_off;
        size_t fn_for_schema_len = name_len;
        int all_ws = 1;
        for (size_t k = 0; k < name_len; k++) {
            unsigned char c = (unsigned char)fn_for_schema[k];
            if (c != ' ' && !(c >= 9 && c <= 13)) { all_ws = 0; break; }
        }
        if (all_ws) {
            fn_for_schema = "_";
            fn_for_schema_len = 1;
        }

        size_t wrap_len = 11u + fn_for_schema_len + 2u + body_len + 12u;
        char *wrap = (char *)malloc(wrap_len + 1u);
        if (!wrap) {
            free(inner);
            qwen4_parsed_message_free(out_msg);
            return QWEN4_ERR_OOM;
        }
        size_t w = 0;
        memcpy(wrap + w, "\n<function=", 11); w += 11;
        memcpy(wrap + w, fn_for_schema, fn_for_schema_len); w += fn_for_schema_len;
        memcpy(wrap + w, ">\n", 2); w += 2;
        memcpy(wrap + w, inner + body_off, body_len); w += body_len;
        memcpy(wrap + w, "</function>\n", 12); w += 12;
        wrap[w] = '\0';

        void *jnodes_buf = NULL;
        size_t jnodes_cap = 0;
        char *parsed_name = NULL;
        char *args_copy = NULL;
        rc = qwen4_decode_auth_span_coax(wrap, w, tools_json, tools_len,
                                         &jnodes_buf, &jnodes_cap,
                                         &parsed_name, &args_copy, err, err_cap);
        free(jnodes_buf);
        free(wrap);
        if (rc != QWEN4_OK) {
            free(parsed_name);
            free(args_copy);
            free(inner);
            qwen4_parsed_message_free(out_msg);
            return rc;
        }
        free(parsed_name);

        if (out_msg->n_tool_calls >= cap) {
            cap *= 2u;
            Qwen4ToolCall *ntc = (Qwen4ToolCall *)realloc(out_msg->tool_calls, cap * sizeof(Qwen4ToolCall));
            if (!ntc) {
                free(args_copy);
                free(inner);
                qwen4_parsed_message_free(out_msg);
                return QWEN4_ERR_OOM;
            }
            out_msg->tool_calls = ntc;
        }

        char *raw_name = (char *)malloc(name_len + 1u);
        if (!raw_name) {
            free(args_copy);
            free(inner);
            qwen4_parsed_message_free(out_msg);
            return QWEN4_ERR_OOM;
        }
        if (all_ws) {
            memcpy(raw_name, inner + name_off, name_len);
            raw_name[name_len] = '\0';
        } else {
            /* Trim ASCII whitespace on non-empty function names so qwen4_parse_assistant_ids
               and qwen4_stream_parser_push_token agree 100% bit-for-bit. */
            size_t a = 0, b = name_len;
            while (a < b && ((unsigned char)inner[name_off + a] == ' ' ||
                             ((unsigned char)inner[name_off + a] >= 9u && (unsigned char)inner[name_off + a] <= 13u))) a++;
            while (b > a && ((unsigned char)inner[name_off + b - 1u] == ' ' ||
                             ((unsigned char)inner[name_off + b - 1u] >= 9u && (unsigned char)inner[name_off + b - 1u] <= 13u))) b--;
            memcpy(raw_name, inner + name_off + a, b - a);
            raw_name[b - a] = '\0';
        }

        out_msg->tool_calls[out_msg->n_tool_calls].name = raw_name;
        out_msg->tool_calls[out_msg->n_tool_calls].arguments_json = args_copy;
        out_msg->tool_calls[out_msg->n_tool_calls].open_token_id = QWEN4_TOK_TOOL_CALL_OPEN;
        out_msg->tool_calls[out_msg->n_tool_calls].close_token_id = QWEN4_TOK_TOOL_CALL_CLOSE;
        out_msg->n_tool_calls++;

        free(inner);

        size_t next_pos = n;
        for (size_t i = close + 1u; i < n; i++) {
            if (ids[i] == QWEN4_TOK_TOOL_CALL_OPEN) { next_pos = i; break; }
        }
        pos = next_pos;
    }

    return QWEN4_OK;
}

int qwen4_parse_assistant_tokens(const Qwen4Tokenizer *tok,
                                 const int32_t *ids, size_t n_ids,
                                 const char *tools_json, size_t tools_len,
                                 Qwen4ParsedMessage *out_msg,
                                 char *err, size_t err_cap) {
    return qwen4_parse_assistant_ids(tok, ids, n_ids, tools_json, tools_len, out_msg, err, err_cap);
}
