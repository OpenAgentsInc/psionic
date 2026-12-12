/* Firm reason: 5 (backend-agnostic C11 host driver, non-blocking worker pool, streaming
   <exec_call> scanner, exec-vm-v1 Ch 226 & Class-E F64 safetensors evaluator, and Ch 234
   exec_spans[] JSON serializer for qwen4-serve.c & qwen4-tpu-serve.cc — OO-06 / psionic#1241). */
#ifndef _WIN32
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "psionic-exec-call.h"

#ifdef PSIONIC_HAS_EXEC_CALL_COAX
#  ifdef PSIONIC_EXEC_CALL_STANDALONE_HDR
#    include "exec_call_decode_policy.h"
#  else
#    include "qwen4-coax-bundle.h"
#  endif
#endif

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <pthread.h>
#include <strings.h>
#endif

#define PSEC_EV_VALUE_MAX    67108864LL       /* 2^26 binary64 exactness operand bound */
#define PSEC_EV_EXACT_BOUND  1125899906842624.0 /* 2^50 exact IEEE-754 integer bound */
#define PSEC_TM_PROGRAM_MAX  256
#define PSEC_TM_STACK_MAX    32
#define PSEC_TM_LOCALS       8
#define PSEC_TM_CELLS        64
#define PSEC_TM_OUTPUTS      64
#define PSEC_QUEUE_CAP       32
#define PSEC_MAX_WORKERS     4

/* ---- Minimal FIPS 180-4 SHA-256 (self-contained, prefix-isolated) ---- */

typedef struct {
    uint32_t h[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} PsecSha256;

static const uint32_t psec_sha_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t psec_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void psec_sha_block(PsecSha256 *s, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = psec_rotr32(w[i - 15], 7) ^ psec_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = psec_rotr32(w[i - 2], 17) ^ psec_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = psec_rotr32(e, 6) ^ psec_rotr32(e, 11) ^ psec_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + psec_sha_k[i] + w[i];
        uint32_t S0 = psec_rotr32(a, 2) ^ psec_rotr32(a, 13) ^ psec_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void psec_sha_init(PsecSha256 *s) {
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void psec_sha_update(PsecSha256 *s, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    s->total_bits += (uint64_t)len * 8ULL;
    while (len > 0) {
        size_t take = 64u - s->buf_len;
        if (take > len) take = len;
        memcpy(s->buf + s->buf_len, p, take);
        s->buf_len += take;
        p += take;
        len -= take;
        if (s->buf_len == 64u) {
            psec_sha_block(s, s->buf);
            s->buf_len = 0;
        }
    }
}

static void psec_sha_final(PsecSha256 *s, uint8_t out32[32]) {
    s->buf[s->buf_len++] = 0x80u;
    if (s->buf_len > 56u) {
        memset(s->buf + s->buf_len, 0, 64u - s->buf_len);
        psec_sha_block(s, s->buf);
        s->buf_len = 0;
    }
    memset(s->buf + s->buf_len, 0, 56u - s->buf_len);
    for (int i = 0; i < 8; i++) {
        s->buf[56 + i] = (uint8_t)(s->total_bits >> (56 - i * 8));
    }
    psec_sha_block(s, s->buf);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)((s->h[i] >> 24) & 0xffu);
        out32[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xffu);
        out32[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xffu);
        out32[i * 4 + 3] = (uint8_t)(s->h[i] & 0xffu);
    }
}

static void psec_sha_bytes(const void *data, size_t len, uint8_t out32[32]) {
    PsecSha256 s;
    psec_sha_init(&s);
    if (data && len > 0) psec_sha_update(&s, data, len);
    psec_sha_final(&s, out32);
}

static double psec_now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

void ps_exec_hex32(const uint8_t in[32], char out_hex[65]) {
    static const char k_hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2 + 0] = k_hex[(in[i] >> 4) & 0xfu];
        out_hex[i * 2 + 1] = k_hex[in[i] & 0xfu];
    }
    out_hex[64] = '\0';
}

/* ---- Policy, Labels & Scanner ---- */

PsExecPolicy ps_exec_default_policy(bool enable_exec_vm, const char *modules_dir) {
    PsExecPolicy p;
    p.enable_exec_vm     = enable_exec_vm;
    p.fuel_max           = PS_EXEC_DEFAULT_FUEL_MAX;
    p.mem_pages_max      = PS_EXEC_DEFAULT_MEM_PAGES;
    p.max_calls_per_turn = PS_EXEC_MAX_CALLS_PER_TURN;
    p.max_call_bytes     = PS_EXEC_DEFAULT_CALL_BYTES;
    p.max_output_bytes   = PS_EXEC_DEFAULT_OUTPUT_BYTES;
    p.modules_dir        = modules_dir;
    return p;
}

bool ps_exec_policy_valid(const PsExecPolicy *p) {
    if (!p) return false;
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    coax_t_EcPolicy cp = {
        p->enable_exec_vm,
        (int64_t)p->fuel_max,
        (int64_t)p->mem_pages_max,
        (int64_t)p->max_calls_per_turn,
        (int64_t)p->max_call_bytes,
        (int64_t)p->max_output_bytes
    };
    return ec_policy_valid(cp);
#else
    if (p->fuel_max < 1 || p->fuel_max > PS_EXEC_HARD_FUEL_MAX) return false;
    if (p->mem_pages_max < 1 || p->mem_pages_max > PS_EXEC_HARD_MEM_PAGES) return false;
    if (p->max_calls_per_turn < 1 || p->max_calls_per_turn > PS_EXEC_MAX_CALLS_PER_TURN) return false;
    if (p->max_call_bytes < PS_EXEC_MIN_BUF_BYTES || p->max_call_bytes > PS_EXEC_HARD_CALL_BYTES) return false;
    if (p->max_output_bytes < PS_EXEC_MIN_BUF_BYTES || p->max_output_bytes > PS_EXEC_HARD_OUTPUT_BYTES) return false;
    return true;
#endif
}

const char *ps_exec_trap_label(PsExecTrapKind trap) {
    switch (trap) {
        case PS_EXEC_TRAP_OK:              return "ok";
        case PS_EXEC_TRAP_DISABLED:        return "trap:disabled";
        case PS_EXEC_TRAP_OUT_OF_FUEL:     return "trap:out_of_fuel";
        case PS_EXEC_TRAP_MEM_LIMIT:       return "trap:mem_limit";
        case PS_EXEC_TRAP_CALL_LIMIT:      return "trap:call_limit";
        case PS_EXEC_TRAP_PAYLOAD_LIMIT:   return "trap:payload_limit";
        case PS_EXEC_TRAP_OUTPUT_LIMIT:    return "trap:output_limit";
        case PS_EXEC_TRAP_STACK_UNDERFLOW: return "trap:stack_underflow";
        case PS_EXEC_TRAP_STACK_OVERFLOW:  return "trap:stack_overflow";
        case PS_EXEC_TRAP_ARITHMETIC:      return "trap:arithmetic";
        case PS_EXEC_TRAP_ADDRESS:         return "trap:address";
        case PS_EXEC_TRAP_BRANCH:          return "trap:branch";
        case PS_EXEC_TRAP_BAD_OPCODE:      return "trap:bad_opcode";
        case PS_EXEC_TRAP_FELL:            return "trap:fell";
        case PS_EXEC_TRAP_MALFORMED:       return "trap:malformed";
        case PS_EXEC_TRAP_DIGEST_MISMATCH: return "trap:digest_mismatch";
        case PS_EXEC_TRAP_UNKNOWN_MODULE:  return "trap:unknown_module";
        case PS_EXEC_TRAP_ARITY_MISMATCH:  return "trap:arity_mismatch";
        default:                           return "trap:malformed";
    }
}

void ps_exec_slot_init(PsExecSlotCtx *ctx, int slot_id, int64_t req_id, const PsExecPolicy *policy) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->slot_id = slot_id;
    ctx->req_id = req_id;
    ctx->policy = policy ? *policy : ps_exec_default_policy(false, NULL);
    ctx->scanner.state = PS_EXEC_SCAN_NORMAL;
    ctx->slot_status = PS_EXEC_SLOT_IDLE;
}

void ps_exec_slot_reset(PsExecSlotCtx *ctx) {
    if (!ctx) return;
    PsExecPolicy saved_pol = ctx->policy;
    int saved_slot = ctx->slot_id;
    memset(ctx, 0, sizeof(*ctx));
    ctx->policy = saved_pol;
    ctx->slot_id = saved_slot;
    ctx->scanner.state = PS_EXEC_SCAN_NORMAL;
    ctx->slot_status = PS_EXEC_SLOT_IDLE;
}

#ifndef PSIONIC_HAS_EXEC_CALL_COAX
static int psec_advance_tag(int matched, const char *tag, int tag_len, uint8_t b) {
    if (matched < tag_len && b == (uint8_t)tag[matched]) return matched + 1;
    if (b == (uint8_t)tag[0]) return 1;
    return 0;
}

static bool psec_is_open_delim(uint8_t b) {
    return b == '>' || b == ' ' || b == '\t' || b == '\n' || b == '\r';
}
#endif

PsExecScanEvent ps_exec_slot_feed(PsExecSlotCtx *ctx, const char *bytes, size_t len) {
    if (!ctx || !bytes || len == 0) return PS_EXEC_EV_NONE;
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    coax_t_EcScanner cs = {
        (uint8_t)ctx->scanner.state,
        ctx->scanner.in_think,
        (int64_t)ctx->scanner.calls_used,
        (int64_t)ctx->scanner.open_match,
        (int64_t)ctx->scanner.close_match,
        (int64_t)ctx->scanner.think_open_match,
        (int64_t)ctx->scanner.think_close_match,
        (int64_t)ctx->scanner.payload_len,
        ctx->scanner.payload_overflow,
        ctx->scanner.open_tag_closed
    };
    coax_t_EcPolicy cp = {
        ctx->policy.enable_exec_vm,
        (int64_t)ctx->policy.fuel_max,
        (int64_t)ctx->policy.mem_pages_max,
        (int64_t)ctx->policy.max_calls_per_turn,
        (int64_t)ctx->policy.max_call_bytes,
        (int64_t)ctx->policy.max_output_bytes
    };
    coax_v_t_EcScanner vst = { &cs, 1 };
    coax_v_u8 vchunk = { (uint8_t *)(void *)bytes, (int64_t)len };
    coax_v_u8 vpay = { (uint8_t *)ctx->call_buf, (int64_t)PS_EXEC_HARD_CALL_BYTES };
    uint8_t ev = ec_scanner_feed_bytes(vst, cp, vchunk, vpay);
    ctx->scanner.state             = (PsExecScanState)cs.state;
    ctx->scanner.in_think          = cs.in_think;
    ctx->scanner.calls_used        = (int)cs.calls_used;
    ctx->scanner.open_match        = (int)cs.open_match;
    ctx->scanner.close_match       = (int)cs.close_match;
    ctx->scanner.think_open_match  = (int)cs.think_open_match;
    ctx->scanner.think_close_match = (int)cs.think_close_match;
    ctx->scanner.payload_len       = (int)cs.payload_len;
    ctx->scanner.payload_overflow  = cs.payload_overflow;
    ctx->scanner.open_tag_closed   = cs.open_tag_closed;
    if (ctx->scanner.payload_len >= 0 && ctx->scanner.payload_len <= PS_EXEC_HARD_CALL_BYTES) {
        ctx->call_len = (size_t)ctx->scanner.payload_len;
        ctx->call_buf[ctx->call_len] = '\0';
    }
    return (PsExecScanEvent)ev;
#else
    PsExecScanner *s = &ctx->scanner;
    if (s->state == PS_EXEC_SCAN_AWAIT_VM || s->state == PS_EXEC_SCAN_INJECT_RESULT) {
        return PS_EXEC_EV_NONE;
    }
    bool exec_on = ctx->policy.enable_exec_vm && ps_exec_policy_valid(&ctx->policy);
    int cap = PS_EXEC_HARD_CALL_BYTES;
    if (exec_on && ctx->policy.max_call_bytes < cap) cap = ctx->policy.max_call_bytes;
    PsExecScanEvent ev = PS_EXEC_EV_NONE;
    static const char k_open[]  = "<exec_call";
    static const char k_close[] = "</exec_call>";
    static const char k_to[]    = "<think>";
    static const char k_tc[]    = "</think>";

    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)bytes[i];
        if (s->state == PS_EXEC_SCAN_IN_EXEC_CALL) {
            if (!s->open_tag_closed && b == '>') s->open_tag_closed = true;
            if (s->payload_len < cap) {
                ctx->call_buf[s->payload_len++] = (char)b;
            } else {
                s->payload_overflow = true;
            }
            s->close_match = psec_advance_tag(s->close_match, k_close, 12, b);
            if (s->close_match == 12) {
                s->state = PS_EXEC_SCAN_AWAIT_VM;
                s->open_match = 0;
                s->close_match = 0;
                if (s->calls_used >= ctx->policy.max_calls_per_turn) ev = PS_EXEC_EV_CALL_LIMIT_HIT;
                else if (s->payload_overflow) ev = PS_EXEC_EV_CALL_OVERFLOW;
                else ev = PS_EXEC_EV_EXEC_CALL_READY;
                break;
            }
            continue;
        }
        if (s->state == PS_EXEC_SCAN_NORMAL) {
            s->think_open_match = psec_advance_tag(s->think_open_match, k_to, 7, b);
            if (s->think_open_match == 7) {
                s->state = PS_EXEC_SCAN_IN_THINK;
                s->in_think = true;
                s->think_open_match = 0;
                s->think_close_match = 0;
                ev = PS_EXEC_EV_ENTERED_THINK;
            }
        } else {
            s->think_close_match = psec_advance_tag(s->think_close_match, k_tc, 8, b);
            if (s->think_close_match == 8) {
                s->state = PS_EXEC_SCAN_NORMAL;
                s->in_think = false;
                s->think_open_match = 0;
                s->think_close_match = 0;
                ev = PS_EXEC_EV_EXITED_THINK;
            }
        }
        if (!exec_on) continue;
        if (s->open_match == 10) {
            if (psec_is_open_delim(b)) {
                s->state = PS_EXEC_SCAN_IN_EXEC_CALL;
                s->open_match = 0;
                s->close_match = 0;
                s->payload_len = 0;
                s->payload_overflow = false;
                s->open_tag_closed = (b == '>');
                for (int k = 0; k < 10; k++) {
                    if (s->payload_len < cap) ctx->call_buf[s->payload_len++] = k_open[k];
                    else s->payload_overflow = true;
                }
                if (s->payload_len < cap) ctx->call_buf[s->payload_len++] = (char)b;
                else s->payload_overflow = true;
                ev = PS_EXEC_EV_EXEC_CALL_OPENED;
                continue;
            }
            s->open_match = (b == '<') ? 1 : 0;
        } else {
            s->open_match = psec_advance_tag(s->open_match, k_open, 10, b);
        }
    }
    ctx->call_len = (size_t)s->payload_len;
    ctx->call_buf[ctx->call_len] = '\0';
    return ev;
#endif
}

bool ps_exec_slot_finish_inject(PsExecSlotCtx *ctx, int start_tok, int end_tok) {
    if (!ctx || start_tok < 0 || end_tok <= start_tok) return false;
    if (ctx->scanner.state == PS_EXEC_SCAN_AWAIT_VM) {
        ctx->scanner.state = PS_EXEC_SCAN_INJECT_RESULT;
    }
    if (ctx->scanner.state != PS_EXEC_SCAN_INJECT_RESULT) return false;

    if (ctx->n_spans < PS_EXEC_MAX_CALLS_PER_TURN) {
        PsExecSpan *sp = &ctx->spans[ctx->n_spans];
        memset(sp, 0, sizeof(*sp));
        sp->valid      = true;
        sp->call_index = ctx->n_spans;
        sp->start_tok  = start_tok;
        sp->end_tok    = end_tok;
        sp->loss_mask  = 0; /* Ch 234 invariant: injected <exec_result> tokens carry loss_mask = 0 */
        sp->exit_code  = ctx->last_result.exit_code;
        sp->fuel_used  = ctx->last_result.fuel_used;
        sp->trap       = ctx->last_result.trap;
        sp->exec_ms    = ctx->last_result.exec_ms;
        snprintf(sp->module_name, sizeof(sp->module_name), "%s",
                 ctx->last_result.module_name[0] ? ctx->last_result.module_name : "exec-vm-v1");
        memcpy(sp->core_module_sha32, ctx->last_result.core_module_sha32, 32u);
        memcpy(sp->span_sha256,       ctx->last_result.span_sha256, 32u);
        memcpy(sp->vm_commit_sha256,  ctx->last_result.vm_commit_sha256, 32u);
        ctx->n_spans++;
    }

    ctx->scanner.state             = ctx->scanner.in_think ? PS_EXEC_SCAN_IN_THINK : PS_EXEC_SCAN_NORMAL;
    ctx->scanner.calls_used       += 1;
    ctx->scanner.open_match        = 0;
    ctx->scanner.close_match       = 0;
    ctx->scanner.think_open_match  = 0;
    ctx->scanner.think_close_match = 0;
    ctx->scanner.payload_len       = 0;
    ctx->scanner.payload_overflow  = false;
    ctx->scanner.open_tag_closed   = false;
    ctx->call_len                  = 0;
    ctx->call_buf[0]               = '\0';
    ctx->slot_status               = PS_EXEC_SLOT_IDLE;
    return true;
}

/* ---- Ch 234 Span & VM Commit Digests (bit-exact with bep52-row-audit.coax) ---- */

bool ps_exec_compute_span_digest(const uint8_t core_module_sha32[32],
                                 const uint8_t *call_payload, size_t call_len,
                                 const uint8_t *replay_output, size_t replay_len,
                                 uint8_t out_digest32[32]) {
    if (!core_module_sha32 || !call_payload || call_len == 0 ||
        !replay_output || replay_len == 0 || !out_digest32) {
        return false;
    }
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    coax_v_u8 vc = { (uint8_t *)(void *)core_module_sha32, 32 };
    coax_v_u8 vp = { (uint8_t *)(void *)call_payload, (int64_t)call_len };
    coax_v_u8 vr = { (uint8_t *)(void *)replay_output, (int64_t)replay_len };
    coax_v_u8 vo = { out_digest32, 32 };
    return pa_compute_exec_span_digest(vc, vp, vr, vo);
#else
    static const char k_dom[] = "PSIONIC_CH234_EXEC_SPAN_V1:";
    uint8_t lc[8], lo[8];
    uint64_t cl = (uint64_t)call_len;
    uint64_t rl = (uint64_t)replay_len;
    for (int i = 0; i < 8; i++) {
        lc[i] = (uint8_t)((cl >> (i * 8)) & 0xffu);
        lo[i] = (uint8_t)((rl >> (i * 8)) & 0xffu);
    }
    PsecSha256 st;
    psec_sha_init(&st);
    psec_sha_update(&st, k_dom, 27u);
    psec_sha_update(&st, core_module_sha32, 32u);
    psec_sha_update(&st, lc, 8u);
    psec_sha_update(&st, call_payload, call_len);
    psec_sha_update(&st, lo, 8u);
    psec_sha_update(&st, replay_output, replay_len);
    psec_sha_final(&st, out_digest32);
    return true;
#endif
}

static bool psec_compute_vm_commit(const uint8_t *bc, size_t bc_len,
                                   const uint8_t *si, size_t si_len,
                                   const uint8_t *so, size_t so_len,
                                   int exit_code, int fuel_used,
                                   uint8_t out32[32]) {
    if (!out32 || fuel_used < 0) return false;
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    uint8_t dummy = 0;
    coax_v_u8 vbc = { bc && bc_len ? (uint8_t *)(void *)bc : &dummy, (int64_t)bc_len };
    coax_v_u8 vsi = { si && si_len ? (uint8_t *)(void *)si : &dummy, (int64_t)si_len };
    coax_v_u8 vso = { so && so_len ? (uint8_t *)(void *)so : &dummy, (int64_t)so_len };
    coax_v_u8 vo  = { out32, 32 };
    return ec_compute_vm_commit_digest(vbc, vsi, vso, (int64_t)exit_code, (int64_t)fuel_used, vo);
#else
    PsecSha256 st;
    psec_sha_init(&st);
    if (bc && bc_len > 0) psec_sha_update(&st, bc, bc_len);
    if (si && si_len > 0) psec_sha_update(&st, si, si_len);
    if (so && so_len > 0) psec_sha_update(&st, so, so_len);
    uint8_t tail[12];
    uint32_t ec = (uint32_t)exit_code;
    uint64_t fu = (uint64_t)fuel_used;
    tail[0] = (uint8_t)(ec & 0xffu);
    tail[1] = (uint8_t)((ec >> 8) & 0xffu);
    tail[2] = (uint8_t)((ec >> 16) & 0xffu);
    tail[3] = (uint8_t)((ec >> 24) & 0xffu);
    for (int i = 0; i < 8; i++) tail[4 + i] = (uint8_t)((fu >> (i * 8)) & 0xffu);
    psec_sha_update(&st, tail, 12u);
    psec_sha_final(&st, out32);
    return true;
#endif
}

int ps_exec_verify_span(const PsExecSpan *span,
                        const uint8_t *call_payload, size_t call_len,
                        const uint8_t *replay_output, size_t replay_len) {
    if (!span || !span->valid || span->loss_mask != 0 ||
        span->start_tok < 0 || span->end_tok <= span->start_tok ||
        !call_payload || call_len == 0 || !replay_output || replay_len == 0) {
        return 3; /* B52_VERDICT_STRIKE */
    }
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    coax_v_u8 vc = { (uint8_t *)(void *)span->core_module_sha32, 32 };
    coax_v_u8 vp = { (uint8_t *)(void *)call_payload, (int64_t)call_len };
    coax_v_u8 vr = { (uint8_t *)(void *)replay_output, (int64_t)replay_len };
    coax_v_u8 vd = { (uint8_t *)(void *)span->span_sha256, 32 };
    return (int)pa_verify_exec_span_digest(vc, vp, vr, vd);
#else
    uint8_t want[32];
    if (!ps_exec_compute_span_digest(span->core_module_sha32, call_payload, call_len,
                                     replay_output, replay_len, want)) {
        return 3;
    }
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) diff |= (uint8_t)(want[i] ^ span->span_sha256[i]);
    return (diff == 0) ? 1 : 3;
#endif
}

/* ---- Compiled Ch 226 `exec-vm-v1` Dense-Weight Singleton (when Coax-backed) ---- */

#ifdef PSIONIC_HAS_EXEC_CALL_COAX
typedef struct {
    bool              initialized;
    bool              ok;
    coax_t_EvLayerDesc layers[24];
    coax_t_EvHeadDesc  heads[16];
    double             weights[131072];
    coax_t_EvModel     model;
} PsecCompiledCh226;

static PsecCompiledCh226 g_psec_ch226;
#ifdef _WIN32
static INIT_ONCE g_psec_ch226_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK psec_init_ch226_win(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    coax_v_t_EvLayerDesc vl = { g_psec_ch226.layers, 24 };
    coax_v_t_EvHeadDesc  vh = { g_psec_ch226.heads, 16 };
    coax_v_f64           vw = { g_psec_ch226.weights, 131072 };
    g_psec_ch226.model = ev_ch226_compile(64, vl, vh, vw);
    g_psec_ch226.ok = (g_psec_ch226.model.status == 0);
    g_psec_ch226.initialized = true;
    return TRUE;
}
#else
static pthread_once_t g_psec_ch226_once = PTHREAD_ONCE_INIT;
static void psec_init_ch226_posix(void) {
    coax_v_t_EvLayerDesc vl = { g_psec_ch226.layers, 24 };
    coax_v_t_EvHeadDesc  vh = { g_psec_ch226.heads, 16 };
    coax_v_f64           vw = { g_psec_ch226.weights, 131072 };
    g_psec_ch226.model = ev_ch226_compile(64, vl, vh, vw);
    g_psec_ch226.ok = (g_psec_ch226.model.status == 0);
    g_psec_ch226.initialized = true;
}
#endif

static const coax_t_EvModel *psec_get_ch226_model(void) {
#ifdef _WIN32
    InitOnceExecuteOnce(&g_psec_ch226_once, psec_init_ch226_win, NULL, NULL);
#else
    pthread_once(&g_psec_ch226_once, psec_init_ch226_posix);
#endif
    return g_psec_ch226.ok ? &g_psec_ch226.model : NULL;
}
#endif /* PSIONIC_HAS_EXEC_CALL_COAX */

/* ---- Ch 226 Program Representation & Parser ---- */

typedef struct {
    uint8_t code; /* 0..10: push,get,set,add,sub,mul,load,store,brif,out,ret */
    int64_t arg;
} PsecTmOp;

static int psec_parse_opcode_name(const char *s, size_t n) {
    if (n == 4 && strncasecmp(s, "push", 4) == 0)  return 0;
    if (n == 3 && strncasecmp(s, "get", 3) == 0)   return 1;
    if (n == 3 && strncasecmp(s, "set", 3) == 0)   return 2;
    if (n == 3 && strncasecmp(s, "add", 3) == 0)   return 3;
    if (n == 3 && strncasecmp(s, "sub", 3) == 0)   return 4;
    if (n == 3 && strncasecmp(s, "mul", 3) == 0)   return 5;
    if (n == 4 && strncasecmp(s, "load", 4) == 0)  return 6;
    if (n == 5 && strncasecmp(s, "store", 5) == 0) return 7;
    if (n == 4 && strncasecmp(s, "brif", 4) == 0)  return 8;
    if (n == 3 && strncasecmp(s, "out", 3) == 0)   return 9;
    if (n == 3 && strncasecmp(s, "ret", 3) == 0)   return 10;
    return -1;
}

static int psec_hex_nib(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Parse Ch 226 bytecode (either `hex:<5-byte-op-records>` or textual `push 12; push 30; add; out; ret`).
   Returns instruction count >= 1 on success, or -1 on malformed input. */
static int psec_parse_ch226_program(const char *body, size_t body_len,
                                    PsecTmOp *out_ops, int max_ops,
                                    uint8_t *out_bc, size_t bc_cap, size_t *out_bc_len) {
    if (!body || body_len == 0 || !out_ops || max_ops < 1) return -1;
    const char *p = body;
    const char *end = body + body_len;
    while (p < end && isspace((unsigned char)*p)) p++;
    while (end > p && isspace((unsigned char)end[-1])) end--;
    if (p >= end) return -1;

    int count = 0;
    if ((size_t)(end - p) >= 4u && strncasecmp(p, "hex:", 4) == 0) {
        p += 4;
        uint8_t raw[PSEC_TM_PROGRAM_MAX * 5];
        size_t rn = 0;
        while (p < end) {
            while (p < end && isspace((unsigned char)*p)) p++;
            if (p >= end) break;
            if (p + 1 >= end) return -1;
            int hi = psec_hex_nib(p[0]);
            int lo = psec_hex_nib(p[1]);
            if (hi < 0 || lo < 0 || rn >= sizeof(raw)) return -1;
            raw[rn++] = (uint8_t)((hi << 4) | lo);
            p += 2;
        }
        if (rn == 0 || (rn % 5u) != 0u) return -1;
        count = (int)(rn / 5u);
        if (count > max_ops) return -1;
        for (int i = 0; i < count; i++) {
            out_ops[i].code = raw[i * 5];
            uint32_t u = ((uint32_t)raw[i * 5 + 1]) | ((uint32_t)raw[i * 5 + 2] << 8) |
                         ((uint32_t)raw[i * 5 + 3] << 16) | ((uint32_t)raw[i * 5 + 4] << 24);
            out_ops[i].arg = (int64_t)(int32_t)u;
        }
    } else {
        while (p < end) {
            while (p < end && (isspace((unsigned char)*p) || *p == ';' || *p == ',')) p++;
            if (p >= end) break;
            if (count >= max_ops) return -1;
            const char *tok0 = p;
            while (p < end && isalpha((unsigned char)*p)) p++;
            int code = psec_parse_opcode_name(tok0, (size_t)(p - tok0));
            if (code < 0) return -1;
            int64_t arg = 0;
            if (code == 0 || code == 1 || code == 2 || code == 8) { /* push, get, set, brif take integer arg */
                while (p < end && (*p == ' ' || *p == '\t')) p++;
                if (p >= end) return -1;
                char numbuf[32];
                size_t nl = 0;
                if (*p == '-' || *p == '+') numbuf[nl++] = *p++;
                while (p < end && isdigit((unsigned char)*p) && nl + 1u < sizeof(numbuf)) numbuf[nl++] = *p++;
                if (nl == 0 || (nl == 1 && (numbuf[0] == '-' || numbuf[0] == '+'))) return -1;
                numbuf[nl] = '\0';
                errno = 0;
                char *ep = NULL;
                long long v = strtoll(numbuf, &ep, 10);
                if (errno == ERANGE || !ep || *ep != '\0') return -1;
                arg = (int64_t)v;
            }
            out_ops[count].code = (uint8_t)code;
            out_ops[count].arg = arg;
            count++;
        }
    }
    if (count < 1) return -1;

    /* Canonical little-endian 5-byte/op bytecode serialization for deterministic SHA-256 commitment. */
    size_t need = (size_t)count * 5u;
    if (out_bc && bc_cap >= need) {
        for (int i = 0; i < count; i++) {
            out_bc[i * 5 + 0] = out_ops[i].code;
            uint32_t u = (uint32_t)(int32_t)out_ops[i].arg;
            out_bc[i * 5 + 1] = (uint8_t)(u & 0xffu);
            out_bc[i * 5 + 2] = (uint8_t)((u >> 8) & 0xffu);
            out_bc[i * 5 + 3] = (uint8_t)((u >> 16) & 0xffu);
            out_bc[i * 5 + 4] = (uint8_t)((u >> 24) & 0xffu);
        }
        if (out_bc_len) *out_bc_len = need;
    } else if (out_bc_len) {
        *out_bc_len = 0;
    }
    return count;
}

static PsExecTrapKind psec_run_ch226_vm(const PsExecPolicy *policy,
                                        const PsecTmOp *ops, int n_ops,
                                        int fuel_req, int mem_pages_req,
                                        int64_t out_vals[PSEC_TM_OUTPUTS],
                                        int *out_n_vals,
                                        int *out_fuel_used) {
    *out_n_vals = 0;
    *out_fuel_used = 0;
    if (!ps_exec_policy_valid(policy) || !policy->enable_exec_vm) return PS_EXEC_TRAP_DISABLED;
    if (fuel_req < 1 || fuel_req > policy->fuel_max) return PS_EXEC_TRAP_OUT_OF_FUEL;
    if (mem_pages_req < 1 || mem_pages_req > policy->mem_pages_max) return PS_EXEC_TRAP_MEM_LIMIT;
    if (!ops || n_ops < 1 || n_ops > PSEC_TM_PROGRAM_MAX) return PS_EXEC_TRAP_MALFORMED;

#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    const coax_t_EvModel *vm = (mem_pages_req == 1) ? psec_get_ch226_model() : NULL;
    if (vm != NULL) {
        coax_t_TmOp cops[PSEC_TM_PROGRAM_MAX];
        for (int i = 0; i < n_ops; i++) {
            cops[i].code = ops[i].code;
            cops[i].arg  = ops[i].arg;
        }
        coax_t_EcPolicy cpol = {
            policy->enable_exec_vm,
            (int64_t)policy->fuel_max,
            (int64_t)policy->mem_pages_max,
            (int64_t)policy->max_calls_per_turn,
            (int64_t)policy->max_call_bytes,
            (int64_t)policy->max_output_bytes
        };
        int D = (int)vm->width;
        size_t kv_elems = (size_t)(n_ops + fuel_req + 2) * (size_t)D;
        size_t tr_elems = (size_t)(fuel_req + 2) * 4u;
        double  *kv_ctx = (double *)calloc(kv_elems, sizeof(double));
        int64_t *trace  = (int64_t *)calloc(tr_elems, sizeof(int64_t));
        int64_t  outs64[PSEC_TM_OUTPUTS];
        double   ex_x[128], ex_st[128], ex_h[256];
        if (!kv_ctx || !trace) {
            free(kv_ctx);
            free(trace);
            return PS_EXEC_TRAP_MEM_LIMIT;
        }
        coax_t_EvExecArena ea = {
            { ex_x, 128 },
            { ex_st, 128 },
            { ex_h, 256 }
        };
        coax_v_t_TmOp vp = { cops, (int64_t)n_ops };
        coax_v_s64    vt = { trace, (int64_t)tr_elems };
        coax_v_s64    vo = { outs64, PSEC_TM_OUTPUTS };
        coax_v_f64    vk = { kv_ctx, (int64_t)kv_elems };
        coax_t_EcVmExecOutcome r = ec_execute_ch226_program(*vm, cpol, vp, (int64_t)fuel_req, vt, vo, vk, ea);
        free(kv_ctx);
        free(trace);
        *out_fuel_used = (int)r.fuel_used;
        if (r.trap == 0) {
            int no = (int)r.n_outputs;
            if (no > PSEC_TM_OUTPUTS) no = PSEC_TM_OUTPUTS;
            for (int i = 0; i < no; i++) out_vals[i] = outs64[i];
            *out_n_vals = no;
        }
        return (PsExecTrapKind)r.trap;
    }
#endif

    /* Exact Ch 226 binary64-envelope semantics (matches exec-vm.coax / trace-machine.coax 1:1). */
    for (int i = 0; i < n_ops; i++) {
        if (ops[i].code > 10u) return PS_EXEC_TRAP_BAD_OPCODE;
        if (ops[i].code == 0u && (ops[i].arg < -PSEC_EV_VALUE_MAX || ops[i].arg > PSEC_EV_VALUE_MAX)) {
            return PS_EXEC_TRAP_MALFORMED;
        }
        if ((ops[i].code == 1u || ops[i].code == 2u) && (ops[i].arg < 0 || ops[i].arg >= PSEC_TM_LOCALS)) {
            return PS_EXEC_TRAP_MALFORMED;
        }
        if (ops[i].code == 8u && (ops[i].arg < 0 || ops[i].arg >= n_ops)) {
            return PS_EXEC_TRAP_BRANCH;
        }
    }
    int mem_cells = mem_pages_req * PSEC_TM_CELLS;
    int64_t *cells = (int64_t *)calloc((size_t)mem_cells, sizeof(int64_t));
    if (!cells) return PS_EXEC_TRAP_MEM_LIMIT;

    int64_t stack[PSEC_TM_STACK_MAX];
    int64_t locals[PSEC_TM_LOCALS];
    int64_t stage_out[PSEC_TM_OUTPUTS];
    memset(stack, 0, sizeof(stack));
    memset(locals, 0, sizeof(locals));
    int depth = 0, outs = 0, ip = 0, steps = 0;
    PsExecTrapKind trap = PS_EXEC_TRAP_OK;

    while (1) {
        if (ip == n_ops) { trap = PS_EXEC_TRAP_FELL; break; }
        if (steps >= fuel_req) { trap = PS_EXEC_TRAP_OUT_OF_FUEL; break; }
        PsecTmOp op = ops[ip];
        int need = (op.code == 3u || op.code == 4u || op.code == 5u || op.code == 7u) ? 2 :
                   (op.code == 2u || op.code == 6u || op.code == 8u || op.code == 9u) ? 1 : 0;
        if (depth < need) { trap = PS_EXEC_TRAP_STACK_UNDERFLOW; break; }
        bool pushes = (op.code == 0u || op.code == 1u);
        if (pushes && depth >= PSEC_TM_STACK_MAX) { trap = PS_EXEC_TRAP_STACK_OVERFLOW; break; }
        int next_ip = ip + 1;
        if (op.code == 0u) { stack[depth++] = op.arg; }
        else if (op.code == 1u) { stack[depth++] = locals[op.arg]; }
        else if (op.code == 2u) { locals[op.arg] = stack[--depth]; }
        else if (op.code == 3u || op.code == 4u || op.code == 5u) {
            int64_t a = stack[depth - 2], b = stack[depth - 1];
            int64_t v = (op.code == 3u) ? (a + b) : (op.code == 4u) ? (a - b) : (a * b);
            if (v < -PSEC_EV_VALUE_MAX || v > PSEC_EV_VALUE_MAX) { trap = PS_EXEC_TRAP_ARITHMETIC; break; }
            stack[depth - 2] = v;
            depth -= 1;
        } else if (op.code == 6u) {
            int64_t addr = stack[depth - 1];
            if (addr < 0 || addr >= mem_cells) { trap = PS_EXEC_TRAP_ADDRESS; break; }
            stack[depth - 1] = cells[addr];
        } else if (op.code == 7u) {
            int64_t addr = stack[depth - 2], val = stack[depth - 1];
            if (addr < 0 || addr >= mem_cells) { trap = PS_EXEC_TRAP_ADDRESS; break; }
            cells[addr] = val;
            depth -= 2;
        } else if (op.code == 8u) {
            int64_t cond = stack[--depth];
            if (cond != 0) next_ip = (int)op.arg;
        } else if (op.code == 9u) {
            if (outs >= PSEC_TM_OUTPUTS) { trap = PS_EXEC_TRAP_OUTPUT_LIMIT; break; }
            stage_out[outs++] = stack[--depth];
        } else {
            steps++;
            break;
        }
        steps++;
        ip = next_ip;
    }
    free(cells);
    *out_fuel_used = steps;
    if (trap == PS_EXEC_TRAP_OK) {
        for (int i = 0; i < outs; i++) out_vals[i] = stage_out[i];
        *out_n_vals = outs;
    }
    return trap;
}

/* ---- Class-E `exec-vm-v1` F64 Safetensors Module Evaluator ---- */

static int psec_json_find_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
    if (*p != '"') return -1;
    p++;
    size_t k = 0;
    while (*p && *p != '"' && k + 1u < cap) {
        if (*p == '\\' && p[1]) p++;
        out[k++] = *p++;
    }
    out[k] = '\0';
    return (*p == '"') ? 0 : -1;
}

static int psec_st_tensor_slice(const char *hdr, const uint8_t *data_base, size_t data_len,
                                const char *tname, const double **out_ptr, int *out_rows, int *out_cols) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", tname);
    const char *p = strstr(hdr, pat);
    if (!p) return -1;
    const char *sh = strstr(p, "\"shape\"");
    const char *of = strstr(p, "\"data_offsets\"");
    if (!sh || !of) return -1;
    const char *sb = strchr(sh, '[');
    const char *ob = strchr(of, '[');
    if (!sb || !ob) return -1;
    long r = strtol(sb + 1, (char **)&sb, 10);
    long c = 1;
    while (*sb == ' ' || *sb == ',') sb++;
    if (*sb >= '0' && *sb <= '9') c = strtol(sb, NULL, 10);
    char *oe = NULL;
    unsigned long long s_off = strtoull(ob + 1, &oe, 10);
    if (!oe) return -1;
    while (*oe == ' ' || *oe == ',') oe++;
    unsigned long long e_off = strtoull(oe, NULL, 10);
    if (e_off < s_off || e_off > data_len || ((e_off - s_off) % 8ULL) != 0ULL) return -1;
    if ((unsigned long long)(r * c) * 8ULL != (e_off - s_off)) return -1;
    *out_ptr = (const double *)(const void *)(data_base + (size_t)s_off);
    *out_rows = (int)r;
    *out_cols = (int)c;
    return 0;
}

/* Evaluates an installed Class-E `exec-vm-v1` F64 safetensors module from `modules_dir/<subid>/`.
   Returns PS_EXEC_TRAP_OK on success (populating `out_vals`, `*out_n_out`, `out_core_sha32`, `*out_fuel`). */
static PsExecTrapKind psec_eval_safetensors_module(const char *modules_dir, const char *mod_name,
                                                   const int64_t *inp, int n_inp,
                                                   int64_t out_vals[3], int *out_n_out,
                                                   uint8_t out_core_sha32[32], int *out_fuel) {
    *out_n_out = 0;
    *out_fuel = 0;
    memset(out_core_sha32, 0, 32u);
#ifdef _WIN32
    (void)modules_dir; (void)mod_name; (void)inp; (void)n_inp; (void)out_vals;
    return PS_EXEC_TRAP_UNKNOWN_MODULE;
#else
    char default_dir[1024] = {0};
    const char *mdir = (modules_dir && modules_dir[0]) ? modules_dir : getenv("OPENAGENTS_MODULES_DIR");
    if (!mdir || !mdir[0]) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            snprintf(default_dir, sizeof(default_dir), "%s/.openagents/modules", home);
            mdir = default_dir;
        }
    }
    if (!mdir || !mdir[0]) return PS_EXEC_TRAP_UNKNOWN_MODULE;
    DIR *dp = opendir(mdir);
    if (!dp) return PS_EXEC_TRAP_UNKNOWN_MODULE;

    PsExecTrapKind result = PS_EXEC_TRAP_UNKNOWN_MODULE;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char mf_path[1024], wt_path[1024];
        snprintf(mf_path, sizeof(mf_path), "%s/%s/manifest.json", mdir, de->d_name);
        FILE *mf = fopen(mf_path, "rb");
        if (!mf) continue;
        char mf_buf[4096];
        size_t mfn = fread(mf_buf, 1, sizeof(mf_buf) - 1u, mf);
        fclose(mf);
        mf_buf[mfn] = '\0';
        char found_name[128] = {0}, expected_hex[128] = {0};
        if (psec_json_find_str(mf_buf, "name", found_name, sizeof(found_name)) != 0) continue;
        if (strcmp(found_name, mod_name) != 0) continue;
        (void)psec_json_find_str(mf_buf, "weight_digest", expected_hex, sizeof(expected_hex));

        snprintf(wt_path, sizeof(wt_path), "%s/%s/weights.safetensors", mdir, de->d_name);
        FILE *wf = fopen(wt_path, "rb");
        if (!wf) { result = PS_EXEC_TRAP_DIGEST_MISMATCH; break; }
        fseek(wf, 0, SEEK_END);
        long wsz = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        if (wsz < 24 || wsz > 16 * 1024 * 1024) { fclose(wf); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break; }
        uint8_t *raw = (uint8_t *)malloc((size_t)wsz);
        if (!raw || fread(raw, 1, (size_t)wsz, wf) != (size_t)wsz) {
            free(raw); fclose(wf); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break;
        }
        fclose(wf);

        uint8_t actual_sha[32];
        psec_sha_bytes(raw, (size_t)wsz, actual_sha);
        char actual_hex[65];
        ps_exec_hex32(actual_sha, actual_hex);
        memcpy(out_core_sha32, actual_sha, 32u);
        if (!expected_hex[0] || strcasecmp(actual_hex, expected_hex) != 0) {
            free(raw); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break;
        }

        uint64_t hdr_len = 0;
        for (int b = 0; b < 8; b++) hdr_len |= ((uint64_t)raw[b]) << (b * 8);
        if (hdr_len == 0 || 8ULL + hdr_len > (uint64_t)wsz) { free(raw); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break; }
        char *hdr = (char *)malloc((size_t)hdr_len + 1u);
        if (!hdr) { free(raw); result = PS_EXEC_TRAP_MEM_LIMIT; break; }
        memcpy(hdr, raw + 8, (size_t)hdr_len);
        hdr[hdr_len] = '\0';

        char s_width[32] = {0}, s_layers[32] = {0}, s_in[32] = {0}, s_out[32] = {0};
        if (psec_json_find_str(hdr, "width", s_width, sizeof(s_width)) != 0 ||
            psec_json_find_str(hdr, "layers", s_layers, sizeof(s_layers)) != 0 ||
            psec_json_find_str(hdr, "inputs", s_in, sizeof(s_in)) != 0 ||
            psec_json_find_str(hdr, "outputs", s_out, sizeof(s_out)) != 0) {
            free(hdr); free(raw); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break;
        }
        int D = atoi(s_width), L = atoi(s_layers), req_in = atoi(s_in), req_out = atoi(s_out);
        if (D <= 0 || D > 1024 || L < 0 || L > 64 || req_out <= 0 || req_out > 3) {
            free(hdr); free(raw); result = PS_EXEC_TRAP_DIGEST_MISMATCH; break;
        }
        if (n_inp != req_in) {
            free(hdr); free(raw); result = PS_EXEC_TRAP_ARITY_MISMATCH; break;
        }

        const uint8_t *data_base = raw + 8u + (size_t)hdr_len;
        size_t data_len = (size_t)wsz - (8u + (size_t)hdr_len);
        double x[1024], stage[1024];
        for (int i = 0; i < D; i++) x[i] = 0.0;
        x[0] = 1.0;
        for (int k = 0; k < req_in; k++) x[1 + k] = (double)inp[k];

        int layer_err = 0;
        for (int l = 0; l < L; l++) {
            char ku[64], kg[64], kd[64];
            snprintf(ku, sizeof(ku), "L%d.ffn.W_up", l);
            snprintf(kg, sizeof(kg), "L%d.ffn.W_gate", l);
            snprintf(kd, sizeof(kd), "L%d.ffn.W_down", l);
            const double *w_up = NULL, *w_gate = NULL, *w_down = NULL;
            int u_r = 0, u_c = 0, g_r = 0, g_c = 0, d_r = 0, d_c = 0;
            if (psec_st_tensor_slice(hdr, data_base, data_len, ku, &w_up, &u_r, &u_c) != 0 ||
                psec_st_tensor_slice(hdr, data_base, data_len, kg, &w_gate, &g_r, &g_c) != 0 ||
                psec_st_tensor_slice(hdr, data_base, data_len, kd, &w_down, &d_r, &d_c) != 0 ||
                u_c != D || g_r != u_r || g_c != D || d_r != D || d_c != u_r) {
                layer_err = 1; break;
            }
            for (int i = 0; i < D; i++) stage[i] = 0.0;
            for (int u = 0; u < u_r; u++) {
                double val = 0.0, gate = 0.0;
                for (int j = 0; j < D; j++) {
                    double wu = 0.0, wg = 0.0;
                    memcpy(&wu, (const uint8_t *)w_up + (size_t)(u * D + j) * sizeof(double), sizeof(double));
                    memcpy(&wg, (const uint8_t *)w_gate + (size_t)(u * D + j) * sizeof(double), sizeof(double));
                    val  += wu * x[j];
                    gate += wg * x[j];
                }
                double h = val * (gate > 0.0 ? gate : 0.0);
                if (!isfinite(h) || fabs(h) > PSEC_EV_EXACT_BOUND) { layer_err = 2; break; }
                for (int i = 0; i < D; i++) {
                    double wd = 0.0;
                    memcpy(&wd, (const uint8_t *)w_down + (size_t)(i * u_r + u) * sizeof(double), sizeof(double));
                    stage[i] += wd * h;
                }
            }
            if (layer_err) break;
            for (int i = 0; i < D; i++) {
                x[i] += stage[i];
                if (!isfinite(x[i]) || fabs(x[i]) > PSEC_EV_EXACT_BOUND) { layer_err = 2; break; }
            }
            if (layer_err) break;
        }

        const double *w_out = NULL;
        int o_r = 0, o_c = 0;
        if (!layer_err && psec_st_tensor_slice(hdr, data_base, data_len, "readout.W_out", &w_out, &o_r, &o_c) == 0 &&
            o_r == req_out && o_c == D) {
            for (int o = 0; o < req_out; o++) {
                double s = 0.0;
                for (int j = 0; j < D; j++) {
                    double wo = 0.0;
                    memcpy(&wo, (const uint8_t *)w_out + (size_t)(o * D + j) * sizeof(double), sizeof(double));
                    s += wo * x[j];
                }
                out_vals[o] = (int64_t)llround(s);
            }
            *out_n_out = req_out;
            *out_fuel = (L > 0) ? L : 1;
            result = PS_EXEC_TRAP_OK;
        } else {
            result = (layer_err == 2) ? PS_EXEC_TRAP_ARITHMETIC : PS_EXEC_TRAP_DIGEST_MISMATCH;
        }
        free(hdr);
        free(raw);
        break;
    }
    closedir(dp);
    return result;
#endif
}

/* ---- Attribute Extraction & Synchronous Evaluation Entrypoint ---- */

static bool psec_extract_attr(const char *tag_start, const char *gt, const char *attr_name,
                              char *out, size_t out_cap) {
    size_t an = strlen(attr_name);
    const char *p = tag_start;
    while (p < gt) {
        const char *hit = strstr(p, attr_name);
        if (!hit || hit >= gt) return false;
        bool boundary_ok = (hit > tag_start) && isspace((unsigned char)hit[-1]);
        const char *q = hit + an;
        if (boundary_ok && q + 2 <= gt && q[0] == '=' && q[1] == '"') {
            q += 2;
            size_t k = 0;
            while (q < gt && *q != '"' && k + 1u < out_cap) out[k++] = *q++;
            out[k] = '\0';
            return (q < gt && *q == '"');
        }
        p = hit + 1;
    }
    return false;
}

static bool psec_parse_int_list(const char *s, const char *end, int64_t *out, int max_n, int *out_n) {
    *out_n = 0;
    while (s < end && isspace((unsigned char)*s)) s++;
    while (end > s && isspace((unsigned char)end[-1])) end--;
    if (s < end && *s == '[' && end[-1] == ']') { s++; end--; }
    while (s < end && isspace((unsigned char)*s)) s++;
    if (s >= end) return false;
    while (s < end) {
        if (*out_n >= max_n) return false;
        errno = 0;
        char *next = NULL;
        long long v = strtoll(s, &next, 10);
        if (next == s || errno == ERANGE || next > end) return false;
        if (fabs((double)v) > PSEC_EV_EXACT_BOUND) return false;
        out[(*out_n)++] = (int64_t)v;
        s = next;
        while (s < end && isspace((unsigned char)*s)) s++;
        if (s < end) {
            if (*s != ',') return false;
            s++;
            while (s < end && isspace((unsigned char)*s)) s++;
            if (s == end) return false;
        }
    }
    return (*out_n > 0);
}

static size_t psec_format_result_xml(PsExecTrapKind trap, const char *stdout_s, size_t stdout_len,
                                     int fuel_used, int exit_code, char *out_buf, size_t out_cap) {
    if (fuel_used < 0) fuel_used = 0;
    if (exit_code < 0) exit_code = (int)trap;
#ifdef PSIONIC_HAS_EXEC_CALL_COAX
    uint8_t dummy = 0;
    coax_v_u8 vso = { stdout_s && stdout_len ? (uint8_t *)(void *)stdout_s : &dummy, (int64_t)stdout_len };
    coax_v_u8 vob = { (uint8_t *)out_buf, (int64_t)(out_cap > 0 ? out_cap - 1u : 0u) };
    int64_t n = ec_format_result_tag((uint8_t)trap, vso, (int64_t)fuel_used, (int64_t)exit_code, vob);
    if (n > 0 && (size_t)n < out_cap) {
        out_buf[n] = '\0';
        return (size_t)n;
    }
    return 0;
#else
    int n = snprintf(out_buf, out_cap,
                     "<exec_result status=\"%s\" fuel=\"%d\" exit_code=\"%d\">%.*s</exec_result>",
                     ps_exec_trap_label(trap), fuel_used, exit_code,
                     (int)stdout_len, stdout_s ? stdout_s : "");
    return (n > 0 && (size_t)n < out_cap) ? (size_t)n : 0u;
#endif
}

void ps_exec_eval_call_sync(const PsExecPolicy *policy,
                            const char *call_payload,
                            size_t call_len,
                            PsExecTrapKind forced_trap,
                            PsExecEvalResult *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    double t0 = psec_now_ms();

    const char *safe_call = (call_payload && call_len > 0) ? call_payload : "<exec_call/>";
    size_t safe_call_len  = (call_payload && call_len > 0) ? call_len : 12u;

    PsExecPolicy def_pol = ps_exec_default_policy(false, NULL);
    const PsExecPolicy *pol = policy ? policy : &def_pol;

    PsExecTrapKind trap = forced_trap;
    int fuel_used = 0;
    char stdout_buf[PS_EXEC_HARD_OUTPUT_BYTES + 1];
    size_t stdout_len = 0;
    stdout_buf[0] = '\0';

    uint8_t bc_buf[PSEC_TM_PROGRAM_MAX * 5];
    size_t  bc_len = 0;
    const uint8_t *stdin_ptr = (const uint8_t *)safe_call;
    size_t stdin_len = safe_call_len;
    snprintf(out->module_name, sizeof(out->module_name), "exec-vm-v1");
    psec_sha_bytes(safe_call, safe_call_len, out->core_module_sha32);

    if (trap == PS_EXEC_TRAP_OK) {
        if (!ps_exec_policy_valid(pol) || !pol->enable_exec_vm) {
            trap = PS_EXEC_TRAP_DISABLED;
        } else if (call_len == 0 || call_len > (size_t)pol->max_call_bytes) {
            trap = PS_EXEC_TRAP_PAYLOAD_LIMIT;
        } else {
            const char *open_p = call_payload;
            const char *end_p  = call_payload + call_len;
            if (call_len >= 12u && memcmp(end_p - 12u, "</exec_call>", 12u) == 0) {
                end_p -= 12u;
            }
            const char *gt = (const char *)memchr(open_p, '>', (size_t)(end_p - open_p));
            if (!gt) {
                trap = PS_EXEC_TRAP_MALFORMED;
            } else {
                char mod_name[PS_EXEC_MAX_MODULE_NAME] = {0};
                bool has_mod = psec_extract_attr(open_p, gt, "module", mod_name, sizeof(mod_name)) ||
                               psec_extract_attr(open_p, gt, "name", mod_name, sizeof(mod_name)) ||
                               psec_extract_attr(open_p, gt, "mod", mod_name, sizeof(mod_name));

                char fuel_s[32] = {0}, mem_s[32] = {0};
                int fuel_req = pol->fuel_max;
                int mem_req  = pol->mem_pages_max;
                if (psec_extract_attr(open_p, gt, "fuel", fuel_s, sizeof(fuel_s))) {
                    fuel_req = atoi(fuel_s);
                }
                if (psec_extract_attr(open_p, gt, "mem_pages", mem_s, sizeof(mem_s))) {
                    mem_req = atoi(mem_s);
                }

                const char *body = gt + 1;
                const char *body_end = end_p;
                /* Support nested <exec_module>NAME</exec_module><exec_arg>...</exec_arg> form. */
                if (!has_mod) {
                    const char *em0 = strstr(body, "<exec_module>");
                    const char *em1 = em0 ? strstr(em0 + 13, "</exec_module>") : NULL;
                    if (em0 && em1 && em1 < body_end) {
                        size_t mn = (size_t)(em1 - (em0 + 13));
                        if (mn >= sizeof(mod_name)) mn = sizeof(mod_name) - 1u;
                        memcpy(mod_name, em0 + 13, mn);
                        mod_name[mn] = '\0';
                        has_mod = (mn > 0);
                        const char *ea0 = strstr(em1 + 14, "<exec_arg>");
                        const char *ea1 = ea0 ? strstr(ea0 + 10, "</exec_arg>") : NULL;
                        if (ea0 && ea1 && ea1 <= body_end) {
                            body = ea0 + 10;
                            body_end = ea1;
                        }
                    }
                }
                stdin_ptr = (const uint8_t *)body;
                stdin_len = (size_t)(body_end - body);

                if (fuel_req < 1 || fuel_req > pol->fuel_max) {
                    trap = PS_EXEC_TRAP_OUT_OF_FUEL;
                } else if (mem_req < 1 || mem_req > pol->mem_pages_max) {
                    trap = PS_EXEC_TRAP_MEM_LIMIT;
                } else if (!has_mod || strcmp(mod_name, "exec-vm-v1") == 0 || strcmp(mod_name, "ch226") == 0) {
                    /* Inline Ch 226 exec-vm-v1 bytecode / assembly executed via dense F64 weights. */
                    snprintf(out->module_name, sizeof(out->module_name), "exec-vm-v1");
                    PsecTmOp ops[PSEC_TM_PROGRAM_MAX];
                    int n_ops = psec_parse_ch226_program(body, (size_t)(body_end - body),
                                                         ops, PSEC_TM_PROGRAM_MAX,
                                                         bc_buf, sizeof(bc_buf), &bc_len);
                    if (n_ops < 1) {
                        trap = PS_EXEC_TRAP_MALFORMED;
                    } else {
                        psec_sha_bytes(bc_buf, bc_len, out->core_module_sha32);
                        int64_t vals[PSEC_TM_OUTPUTS];
                        int n_vals = 0;
                        trap = psec_run_ch226_vm(pol, ops, n_ops, fuel_req, mem_req, vals, &n_vals, &fuel_used);
                        if (trap == PS_EXEC_TRAP_OK) {
                            size_t pos = 0;
                            for (int i = 0; i < n_vals; i++) {
                                int w = snprintf(stdout_buf + pos, sizeof(stdout_buf) - pos,
                                                 "%s%" PRId64, (i > 0) ? "," : "", vals[i]);
                                if (w < 0 || pos + (size_t)w >= sizeof(stdout_buf)) {
                                    trap = PS_EXEC_TRAP_OUTPUT_LIMIT;
                                    break;
                                }
                                pos += (size_t)w;
                            }
                            stdout_len = pos;
                        }
                    }
                } else if (strcmp(mod_name, "msat-conserve") == 0) {
                    /* Compile exact msat conservation check [in_msat, out_msat, fee_msat] -> Ch 226 exec-vm-v1 bytecode. */
                    snprintf(out->module_name, sizeof(out->module_name), "msat-conserve");
                    int64_t args[16];
                    int n_args = 0;
                    if (!psec_parse_int_list(body, body_end, args, 16, &n_args) || n_args < 2) {
                        trap = PS_EXEC_TRAP_MALFORMED;
                    } else {
                        /* Program computes: args[0] - args[1] - ... - args[n-1]; out delta; ret */
                        PsecTmOp ops[PSEC_TM_PROGRAM_MAX];
                        int no = 0;
                        ops[no++] = (PsecTmOp){ 0u, args[0] }; /* push in_msat */
                        for (int k = 1; k < n_args && no + 4 < PSEC_TM_PROGRAM_MAX; k++) {
                            ops[no++] = (PsecTmOp){ 0u, args[k] }; /* push out_k */
                            ops[no++] = (PsecTmOp){ 4u, 0 };       /* sub */
                        }
                        ops[no++] = (PsecTmOp){ 9u, 0 };  /* out */
                        ops[no++] = (PsecTmOp){ 10u, 0 }; /* ret */
                        for (int i = 0; i < no; i++) {
                            bc_buf[i * 5 + 0] = ops[i].code;
                            uint32_t u = (uint32_t)(int32_t)ops[i].arg;
                            bc_buf[i * 5 + 1] = (uint8_t)(u & 0xffu);
                            bc_buf[i * 5 + 2] = (uint8_t)((u >> 8) & 0xffu);
                            bc_buf[i * 5 + 3] = (uint8_t)((u >> 16) & 0xffu);
                            bc_buf[i * 5 + 4] = (uint8_t)((u >> 24) & 0xffu);
                        }
                        bc_len = (size_t)no * 5u;
                        psec_sha_bytes(bc_buf, bc_len, out->core_module_sha32);
                        int64_t vals[PSEC_TM_OUTPUTS];
                        int n_vals = 0;
                        trap = psec_run_ch226_vm(pol, ops, no, fuel_req, 1, vals, &n_vals, &fuel_used);
                        if (trap == PS_EXEC_TRAP_OK && n_vals >= 1) {
                            int w = snprintf(stdout_buf, sizeof(stdout_buf),
                                             "{\"conserved\":%s,\"delta_msat\":%" PRId64 "}",
                                             (vals[0] == 0) ? "true" : "false", vals[0]);
                            stdout_len = (w > 0) ? (size_t)w : 0u;
                        }
                    }
                } else {
                    /* Installed Class-E F64 safetensors module (e.g. oa-exec-diff-verify). */
                    snprintf(out->module_name, sizeof(out->module_name), "%s", mod_name);
                    int64_t args[16];
                    int n_args = 0;
                    if (!psec_parse_int_list(body, body_end, args, 16, &n_args)) {
                        trap = PS_EXEC_TRAP_MALFORMED;
                    } else {
                        int64_t outs[3] = {0, 0, 0};
                        int n_out = 0;
                        uint8_t mod_sha[32];
                        trap = psec_eval_safetensors_module(pol->modules_dir, mod_name,
                                                            args, n_args, outs, &n_out, mod_sha, &fuel_used);
                        bool has_sha = false;
                        for (int i = 0; i < 32; i++) if (mod_sha[i] != 0) has_sha = true;
                        if (has_sha) memcpy(out->core_module_sha32, mod_sha, 32u);
                        if (trap == PS_EXEC_TRAP_OK) {
                            int w = snprintf(stdout_buf, sizeof(stdout_buf), "[%" PRId64, outs[0]);
                            size_t pos = (w > 0) ? (size_t)w : 0u;
                            for (int o = 1; o < n_out && pos + 24u < sizeof(stdout_buf); o++) {
                                w = snprintf(stdout_buf + pos, sizeof(stdout_buf) - pos, ",%" PRId64, outs[o]);
                                if (w > 0) pos += (size_t)w;
                            }
                            if (pos + 2u < sizeof(stdout_buf)) {
                                stdout_buf[pos++] = ']';
                                stdout_buf[pos] = '\0';
                            }
                            stdout_len = pos;
                        }
                    }
                }
            }
        }
    }

    if (trap == PS_EXEC_TRAP_OK && stdout_len > (size_t)pol->max_output_bytes) {
        trap = PS_EXEC_TRAP_OUTPUT_LIMIT;
        stdout_len = 0;
        stdout_buf[0] = '\0';
    }

    out->trap      = trap;
    out->exit_code = (int)trap;
    out->fuel_used = fuel_used;
    out->result_xml_len = psec_format_result_xml(trap, stdout_buf, stdout_len,
                                                 fuel_used, out->exit_code,
                                                 out->result_xml, sizeof(out->result_xml));
    if (out->result_xml_len == 0) {
        out->trap = PS_EXEC_TRAP_OUTPUT_LIMIT;
        out->exit_code = (int)PS_EXEC_TRAP_OUTPUT_LIMIT;
        out->result_xml_len = psec_format_result_xml(out->trap, "", 0, fuel_used, out->exit_code,
                                                     out->result_xml, sizeof(out->result_xml));
    }

    (void)ps_exec_compute_span_digest(out->core_module_sha32,
                                      (const uint8_t *)safe_call, safe_call_len,
                                      (const uint8_t *)out->result_xml, out->result_xml_len,
                                      out->span_sha256);
    (void)psec_compute_vm_commit(bc_len > 0 ? bc_buf : out->core_module_sha32,
                                 bc_len > 0 ? bc_len : 32u,
                                 stdin_ptr, stdin_len,
                                 (const uint8_t *)stdout_buf, stdout_len,
                                 out->exit_code, out->fuel_used,
                                 out->vm_commit_sha256);
    out->exec_ms = psec_now_ms() - t0;
}

/* ---- Bounded Non-Blocking Background Worker Pool ---- */

typedef struct {
    PsExecSlotCtx  *ctx;
    uint64_t        job_gen;
    PsExecTrapKind  forced_trap;
    PsExecPolicy    policy;
    char           *payload_copy;
    size_t          payload_len;
} PsecJob;

struct PsExecCallPool {
#ifdef _WIN32
    CRITICAL_SECTION   mu;
    CONDITION_VARIABLE cv;
    CONDITION_VARIABLE done_cv;
    HANDLE             threads[PSEC_MAX_WORKERS];
#else
    pthread_mutex_t    mu;
    pthread_cond_t     cv;
    pthread_cond_t     done_cv;
    pthread_t          threads[PSEC_MAX_WORKERS];
#endif
    int     n_workers;
    bool    stop;
    PsecJob queue[PSEC_QUEUE_CAP];
    int     q_head;
    int     q_count;
    int     inflight;
};

static void psec_pool_lock(PsExecCallPool *p) {
#ifdef _WIN32
    EnterCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
}

static void psec_pool_unlock(PsExecCallPool *p) {
#ifdef _WIN32
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
}

static void psec_worker_loop(PsExecCallPool *p) {
    while (1) {
        psec_pool_lock(p);
        while (!p->stop && p->q_count == 0) {
#ifdef _WIN32
            SleepConditionVariableCS(&p->cv, &p->mu, INFINITE);
#else
            pthread_cond_wait(&p->cv, &p->mu);
#endif
        }
        if (p->stop && p->q_count == 0) {
            psec_pool_unlock(p);
            break;
        }
        PsecJob job = p->queue[p->q_head];
        p->q_head = (p->q_head + 1) % PSEC_QUEUE_CAP;
        p->q_count--;
        p->inflight++;
        psec_pool_unlock(p);

        PsExecEvalResult res;
        ps_exec_eval_call_sync(&job.policy, job.payload_copy, job.payload_len, job.forced_trap, &res);
        free(job.payload_copy);

        psec_pool_lock(p);
        if (job.ctx && job.ctx->job_gen == job.job_gen && job.ctx->slot_status == PS_EXEC_SLOT_WAIT) {
            job.ctx->last_result = res;
            job.ctx->slot_status = PS_EXEC_SLOT_RESULT_READY;
        }
        p->inflight--;
#ifdef _WIN32
        WakeAllConditionVariable(&p->done_cv);
#else
        pthread_cond_broadcast(&p->done_cv);
#endif
        psec_pool_unlock(p);
    }
}

#ifdef _WIN32
static DWORD WINAPI psec_worker_entry(LPVOID arg) {
    psec_worker_loop((PsExecCallPool *)arg);
    return 0;
}
#else
static void *psec_worker_entry(void *arg) {
    psec_worker_loop((PsExecCallPool *)arg);
    return NULL;
}
#endif

int ps_exec_pool_create(int n_workers, PsExecCallPool **out_pool) {
    if (!out_pool) return -1;
    *out_pool = NULL;
    if (n_workers < 1) n_workers = 1;
    if (n_workers > PSEC_MAX_WORKERS) n_workers = PSEC_MAX_WORKERS;

    PsExecCallPool *p = (PsExecCallPool *)calloc(1, sizeof(*p));
    if (!p) return -1;
#ifdef _WIN32
    InitializeCriticalSection(&p->mu);
    InitializeConditionVariable(&p->cv);
    InitializeConditionVariable(&p->done_cv);
#else
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    pthread_cond_init(&p->done_cv, NULL);
#endif
    p->n_workers = n_workers;
    for (int i = 0; i < n_workers; i++) {
#ifdef _WIN32
        p->threads[i] = CreateThread(NULL, 0, psec_worker_entry, p, 0, NULL);
        if (!p->threads[i]) { p->n_workers = i; ps_exec_pool_destroy(p); return -1; }
#else
        if (pthread_create(&p->threads[i], NULL, psec_worker_entry, p) != 0) {
            p->n_workers = i;
            ps_exec_pool_destroy(p);
            return -1;
        }
#endif
    }
    *out_pool = p;
    return 0;
}

void ps_exec_pool_destroy(PsExecCallPool *p) {
    if (!p) return;
    psec_pool_lock(p);
    p->stop = true;
#ifdef _WIN32
    WakeAllConditionVariable(&p->cv);
#else
    pthread_cond_broadcast(&p->cv);
#endif
    psec_pool_unlock(p);
    for (int i = 0; i < p->n_workers; i++) {
#ifdef _WIN32
        WaitForSingleObject(p->threads[i], INFINITE);
        CloseHandle(p->threads[i]);
#else
        pthread_join(p->threads[i], NULL);
#endif
    }
    for (int k = 0; k < p->q_count; k++) {
        free(p->queue[(p->q_head + k) % PSEC_QUEUE_CAP].payload_copy);
    }
#ifdef _WIN32
    DeleteCriticalSection(&p->mu);
#else
    pthread_cond_destroy(&p->cv);
    pthread_cond_destroy(&p->done_cv);
    pthread_mutex_destroy(&p->mu);
#endif
    free(p);
}

int ps_exec_pool_submit(PsExecCallPool *pool,
                        PsExecSlotCtx *ctx,
                        int32_t last_tok,
                        int start_tok,
                        PsExecTrapKind forced_trap) {
    if (!pool || !ctx) return -1;
    char *copy = (char *)malloc(ctx->call_len + 1u);
    if (!copy) return -1;
    if (ctx->call_len > 0) memcpy(copy, ctx->call_buf, ctx->call_len);
    copy[ctx->call_len] = '\0';

    psec_pool_lock(pool);
    if (pool->stop || pool->q_count >= PSEC_QUEUE_CAP) {
        psec_pool_unlock(pool);
        free(copy);
        return -1;
    }
    ctx->job_gen++;
    ctx->pending_last_tok  = last_tok;
    ctx->pending_start_tok = start_tok;
    ctx->slot_status       = PS_EXEC_SLOT_WAIT;

    int tail = (pool->q_head + pool->q_count) % PSEC_QUEUE_CAP;
    pool->queue[tail].ctx          = ctx;
    pool->queue[tail].job_gen      = ctx->job_gen;
    pool->queue[tail].forced_trap  = forced_trap;
    pool->queue[tail].policy       = ctx->policy;
    pool->queue[tail].payload_copy = copy;
    pool->queue[tail].payload_len  = ctx->call_len;
    pool->q_count++;
#ifdef _WIN32
    WakeConditionVariable(&pool->cv);
#else
    pthread_cond_signal(&pool->cv);
#endif
    psec_pool_unlock(pool);
    return 0;
}

PsExecSlotStatus ps_exec_slot_poll(PsExecCallPool *pool, PsExecSlotCtx *ctx) {
    if (!ctx) return PS_EXEC_SLOT_IDLE;
    if (!pool) return (PsExecSlotStatus)ctx->slot_status;
    psec_pool_lock(pool);
    PsExecSlotStatus st = (PsExecSlotStatus)ctx->slot_status;
    psec_pool_unlock(pool);
    return st;
}

void ps_exec_pool_drain_slot(PsExecCallPool *pool, PsExecSlotCtx *ctx) {
    if (!pool || !ctx) return;
    psec_pool_lock(pool);
    ctx->job_gen++; /* Invalidate any pending completion writeback */
    ctx->slot_status = PS_EXEC_SLOT_IDLE;
    while (pool->inflight > 0) {
        bool queued_match = false;
        for (int k = 0; k < pool->q_count; k++) {
            if (pool->queue[(pool->q_head + k) % PSEC_QUEUE_CAP].ctx == ctx) {
                pool->queue[(pool->q_head + k) % PSEC_QUEUE_CAP].ctx = NULL;
                queued_match = true;
            }
        }
        (void)queued_match;
#ifdef _WIN32
        SleepConditionVariableCS(&pool->done_cv, &pool->mu, 5);
#else
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
        (void)pthread_cond_timedwait(&pool->done_cv, &pool->mu, &ts);
#endif
    }
    psec_pool_unlock(pool);
}

/* ---- Ch 234 `exec_spans[]` JSON Serializer ---- */

int ps_exec_format_spans_json(const PsExecSpan *spans, int n_spans, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap < 3u || n_spans < 0) return -1;
    if (n_spans == 0 || !spans) {
        out_buf[0] = '[';
        out_buf[1] = ']';
        out_buf[2] = '\0';
        return 2;
    }
    size_t pos = 0;
    out_buf[pos++] = '[';
    for (int i = 0; i < n_spans; i++) {
        const PsExecSpan *sp = &spans[i];
        char core_hex[65], span_hex[65], vm_hex[65];
        ps_exec_hex32(sp->core_module_sha32, core_hex);
        ps_exec_hex32(sp->span_sha256, span_hex);
        ps_exec_hex32(sp->vm_commit_sha256, vm_hex);
        const char *mod = sp->module_name[0] ? sp->module_name : "exec-vm-v1";
        int n = snprintf(out_buf + pos, out_cap - pos,
                         "%s{\"call_index\":%d,\"start_tok\":%d,\"end_tok\":%d,\"loss_mask\":%d,"
                         "\"status\":\"%s\",\"exit_code\":%d,\"fuel_used\":%d,\"exec_ms\":%.3f,"
                         "\"module\":\"%s\",\"core_module_sha256\":\"%s\","
                         "\"span_sha256\":\"%s\",\"vm_commit_sha256\":\"%s\"}",
                         (i > 0) ? "," : "",
                         sp->call_index, sp->start_tok, sp->end_tok, sp->loss_mask,
                         ps_exec_trap_label(sp->trap), sp->exit_code, sp->fuel_used, sp->exec_ms,
                         mod, core_hex, span_hex, vm_hex);
        if (n < 0 || pos + (size_t)n + 2u >= out_cap) return -1;
        pos += (size_t)n;
    }
    out_buf[pos++] = ']';
    out_buf[pos] = '\0';
    return (int)pos;
}
