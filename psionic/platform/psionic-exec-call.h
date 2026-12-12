/* Firm reason: 5 (backend-agnostic C11/C++ extern "C" host driver, non-blocking worker pool,
   streaming <exec_call> slot scanner, exec-vm-v1 evaluator, and Ch 234 exec_spans[] JSON
   serializer for qwen4-serve.c and qwen4-tpu-serve.cc — OO-06 / psionic#1241). */
#ifndef PSIONIC_EXEC_CALL_H
#define PSIONIC_EXEC_CALL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PS_EXEC_MAX_CALLS_PER_TURN   8
#define PS_EXEC_DEFAULT_FUEL_MAX     4096
#define PS_EXEC_HARD_FUEL_MAX        65536
#define PS_EXEC_DEFAULT_MEM_PAGES    1
#define PS_EXEC_HARD_MEM_PAGES       16
#define PS_EXEC_DEFAULT_CALL_BYTES   4096
#define PS_EXEC_HARD_CALL_BYTES      16384
#define PS_EXEC_DEFAULT_OUTPUT_BYTES 4096
#define PS_EXEC_HARD_OUTPUT_BYTES    16384
#define PS_EXEC_MIN_BUF_BYTES        16
#define PS_EXEC_MAX_RESULT_XML       5120
#define PS_EXEC_MAX_MODULE_NAME      96

/* Mirror of #authority EcScanState (psionic/lib/exec-call-decode-policy.coax). */
typedef enum {
    PS_EXEC_SCAN_NORMAL        = 0,
    PS_EXEC_SCAN_IN_THINK      = 1,
    PS_EXEC_SCAN_IN_EXEC_CALL  = 2,
    PS_EXEC_SCAN_AWAIT_VM      = 3,
    PS_EXEC_SCAN_INJECT_RESULT = 4
} PsExecScanState;

/* Mirror of #authority EcScanEvent. */
typedef enum {
    PS_EXEC_EV_NONE             = 0,
    PS_EXEC_EV_ENTERED_THINK    = 1,
    PS_EXEC_EV_EXITED_THINK     = 2,
    PS_EXEC_EV_EXEC_CALL_OPENED = 3,
    PS_EXEC_EV_EXEC_CALL_READY  = 4,
    PS_EXEC_EV_CALL_OVERFLOW    = 5,
    PS_EXEC_EV_CALL_LIMIT_HIT   = 6
} PsExecScanEvent;

/* Mirror of #authority EcTrapKind. */
typedef enum {
    PS_EXEC_TRAP_OK              = 0,
    PS_EXEC_TRAP_DISABLED        = 1,
    PS_EXEC_TRAP_OUT_OF_FUEL     = 2,
    PS_EXEC_TRAP_MEM_LIMIT       = 3,
    PS_EXEC_TRAP_CALL_LIMIT      = 4,
    PS_EXEC_TRAP_PAYLOAD_LIMIT   = 5,
    PS_EXEC_TRAP_OUTPUT_LIMIT    = 6,
    PS_EXEC_TRAP_STACK_UNDERFLOW = 7,
    PS_EXEC_TRAP_STACK_OVERFLOW  = 8,
    PS_EXEC_TRAP_ARITHMETIC      = 9,
    PS_EXEC_TRAP_ADDRESS         = 10,
    PS_EXEC_TRAP_BRANCH          = 11,
    PS_EXEC_TRAP_BAD_OPCODE      = 12,
    PS_EXEC_TRAP_FELL            = 13,
    PS_EXEC_TRAP_MALFORMED       = 14,
    PS_EXEC_TRAP_DIGEST_MISMATCH = 15,
    PS_EXEC_TRAP_UNKNOWN_MODULE  = 16,
    PS_EXEC_TRAP_ARITY_MISMATCH  = 17
} PsExecTrapKind;

/* Non-blocking per-slot lifecycle state for continuous batching. */
typedef enum {
    PS_EXEC_SLOT_IDLE         = 0,
    PS_EXEC_SLOT_WAIT         = 1,
    PS_EXEC_SLOT_RESULT_READY = 2
} PsExecSlotStatus;

typedef struct {
    bool enable_exec_vm;
    int  fuel_max;
    int  mem_pages_max;
    int  max_calls_per_turn;
    int  max_call_bytes;
    int  max_output_bytes;
    const char *modules_dir; /* Optional Class-E F64 safetensors dir; NULL => env/$HOME fallback */
} PsExecPolicy;

typedef struct {
    PsExecScanState state;
    bool in_think;
    int  calls_used;
    int  open_match;
    int  close_match;
    int  think_open_match;
    int  think_close_match;
    int  payload_len;
    bool payload_overflow;
    bool open_tag_closed;
} PsExecScanner;

/* Ch 234 deterministic receipt span record (loss_mask is ALWAYS 0 for injected <exec_result> tokens). */
typedef struct {
    bool           valid;
    int            call_index;
    int            start_tok;
    int            end_tok;
    int            loss_mask;
    int            exit_code;
    int            fuel_used;
    PsExecTrapKind trap;
    double         exec_ms;
    char           module_name[PS_EXEC_MAX_MODULE_NAME];
    uint8_t        core_module_sha32[32];
    uint8_t        span_sha256[32];      /* pa_compute_exec_span_digest(core_module_sha32, call_payload, replay_output) */
    uint8_t        vm_commit_sha256[32]; /* SHA-256(bytecode || stdin || stdout || le32(exit_code) || le64(fuel_used)) */
} PsExecSpan;

typedef struct {
    PsExecTrapKind trap;
    int            exit_code;
    int            fuel_used;
    double         exec_ms;
    char           module_name[PS_EXEC_MAX_MODULE_NAME];
    uint8_t        core_module_sha32[32];
    uint8_t        span_sha256[32];
    uint8_t        vm_commit_sha256[32];
    char           result_xml[PS_EXEC_MAX_RESULT_XML];
    size_t         result_xml_len;
} PsExecEvalResult;

/* Per-slot context owned by each active decode slot in qwen4-serve.c / qwen4-tpu-serve.cc. */
typedef struct {
    PsExecPolicy     policy;
    PsExecScanner    scanner;
    int              slot_status; /* PsExecSlotStatus accessed atomically / under pool lock */
    int              slot_id;
    int64_t          req_id;
    uint64_t         job_gen;
    char             call_buf[PS_EXEC_HARD_CALL_BYTES + 1];
    size_t           call_len;
    int              pending_start_tok;
    int32_t          pending_last_tok; /* Last sampled token before entering SLOT_EXEC_WAIT */
    PsExecEvalResult last_result;
    PsExecSpan       spans[PS_EXEC_MAX_CALLS_PER_TURN];
    int              n_spans;
} PsExecSlotCtx;

typedef struct PsExecCallPool PsExecCallPool;

/* ---- Policy & Scanner API ---- */

PsExecPolicy ps_exec_default_policy(bool enable_exec_vm, const char *modules_dir);
bool         ps_exec_policy_valid(const PsExecPolicy *policy);
const char  *ps_exec_trap_label(PsExecTrapKind trap);

void ps_exec_slot_init(PsExecSlotCtx *ctx, int slot_id, int64_t req_id, const PsExecPolicy *policy);
void ps_exec_slot_reset(PsExecSlotCtx *ctx);

/* Feed UTF-8 bytes from one decoded token piece into slot scanner.
   When `</exec_call>` closes, transitions scanner to `PS_EXEC_SCAN_AWAIT_VM` and copies
   the exact `<exec_call ...>...</exec_call>` bytes into `ctx->call_buf[0..ctx->call_len)`. */
PsExecScanEvent ps_exec_slot_feed(PsExecSlotCtx *ctx, const char *bytes, size_t len);

/* Complete injection after tokenized `<exec_result>...</exec_result>` has been prefilled
   into the slot's KV/GDN state, recording a Ch 234 `PsExecSpan` with `loss_mask = 0`. */
bool ps_exec_slot_finish_inject(PsExecSlotCtx *ctx, int start_tok, int end_tok);

/* ---- Synchronous & Cryptographic Verification Helpers ---- */

/* Evaluate one `<exec_call ...>...</exec_call>` payload deterministically on CPU under `policy`.
   Supports:
     1. Inline Ch 226 `exec-vm-v1` programs (`push`, `get`, `set`, `add`, `sub`, `mul`, `load`,
        `store`, `brif`, `out`, `ret`, or `hex:...`) executed via compiled dense F64 weights.
     2. Installed Class-E `exec-vm-v1` F64 safetensors modules (`module="oa-exec-..."` / `name="..."`).
     3. Built-in `msat-conserve` compiled directly to Ch 226 `exec-vm-v1` bytecode. */
void ps_exec_eval_call_sync(const PsExecPolicy *policy,
                            const char *call_payload,
                            size_t call_len,
                            PsExecTrapKind forced_trap,
                            PsExecEvalResult *out);

/* Compute exact `pa_compute_exec_span_digest`-compatible SHA-256 commitment:
   SHA-256("PSIONIC_CH234_EXEC_SPAN_V1:" || core_sha32 || le64(call_len) || call || le64(out_len) || out). */
bool ps_exec_compute_span_digest(const uint8_t core_module_sha32[32],
                                 const uint8_t *call_payload, size_t call_len,
                                 const uint8_t *replay_output, size_t replay_len,
                                 uint8_t out_digest32[32]);

/* Verify a `PsExecSpan` against `(call_payload, replay_output)`.
   Returns 1 (`B52_VERDICT_PASS`) on bit-exact match (with `loss_mask == 0`), 3 (`B52_VERDICT_STRIKE`) otherwise. */
int ps_exec_verify_span(const PsExecSpan *span,
                        const uint8_t *call_payload, size_t call_len,
                        const uint8_t *replay_output, size_t replay_len);

/* ---- Non-Blocking Bounded Worker Pool API ---- */

/* Create a bounded background worker pool (`n_workers` clamped to 1..4). Returns 0 on success. */
int  ps_exec_pool_create(int n_workers, PsExecCallPool **out_pool);
void ps_exec_pool_destroy(PsExecCallPool *pool);

/* Enqueue slot `ctx`'s buffered `<exec_call>` payload onto the worker pool without blocking.
   Marks `ctx->slot_status = PS_EXEC_SLOT_WAIT` so the decode loop skips ONLY this slot while
   sibling slots continue decoding with 0.0 ms stall. Returns 0 on success, -1 on error. */
int ps_exec_pool_submit(PsExecCallPool *pool,
                        PsExecSlotCtx *ctx,
                        int32_t last_tok,
                        int start_tok,
                        PsExecTrapKind forced_trap);

/* O(1) non-blocking poll of `ctx->slot_status` (`PS_EXEC_SLOT_IDLE` / `WAIT` / `RESULT_READY`). */
PsExecSlotStatus ps_exec_slot_poll(PsExecCallPool *pool, PsExecSlotCtx *ctx);

/* Wait until any in-flight job for `ctx` completes (used on slot abort/reclaim before freeing `ctx`). */
void ps_exec_pool_drain_slot(PsExecCallPool *pool, PsExecSlotCtx *ctx);

/* ---- Receipt JSON Serialization ---- */

/* Format `spans[0..n_spans)` as a JSON array `[{...},...]` into `out_buf`.
   Returns bytes written (excluding NUL) on success, or -1 if `out_buf` is too small. */
int ps_exec_format_spans_json(const PsExecSpan *spans, int n_spans, char *out_buf, size_t out_cap);

/* Format 32 raw bytes as 64 lowercase hex chars + NUL. */
void ps_exec_hex32(const uint8_t in[32], char out_hex[65]);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_EXEC_CALL_H */
