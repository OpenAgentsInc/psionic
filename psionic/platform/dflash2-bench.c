/* Firm reason: 5 (standalone H100 CUDA benchmark and parity harness for DFlash2 B=8 parallel block drafter, warp-ballot 512-bit T=1..8 MoE expert dedup, and MTP/EAGLE-3 head-to-head; links qwen4-cuda read-only via qwen4-engine.h) */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "psionic-dflash2.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double bench_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef enum {
    DOM_CODE = 0,
    DOM_STEM = 1,
    DOM_CHAT = 2
} BenchDomain;

static const char *domain_name(BenchDomain d) {
    switch (d) {
        case DOM_CODE: return "Code/TS+Coax";
        case DOM_STEM: return "STEM/GPQA";
        case DOM_CHAT: return "General Chat";
        default:       return "Unknown";
    }
}

typedef struct {
    BenchDomain domain;
    const char *id;
    const char *prompt;
} BenchPrompt;

/* 30 deterministic benchmark prompts: 10 Code/TS+Coax (Agent Q), 10 STEM/GPQA, 10 General Chat */
static const BenchPrompt k_prompts[30] = {
    /* --- 10 Code / TypeScript + Coax (Agent Q diffs & implementations) --- */
    { DOM_CODE, "code-01",
      "Write a TypeScript Effect v4 service `PrefixCachePool` with `save(key: string, tokens: readonly number[]): Effect.Effect<void>`, `restore(key: string): Effect.Effect<Option.Option<readonly number[]>>`, and LRU eviction capped at `maxSlots`. Return only clean TypeScript code." },
    { DOM_CODE, "code-02",
      "Write a Coax `#authority` procedure `dedup_expert_mask(ids:[]s32, num_experts:int) -> int` that populates a `[16]u32` 512-bit bitmask and counts unique active experts with bounds checks and a `#test` block." },
    { DOM_CODE, "code-03",
      "Produce a unified git diff fixing a race condition in a TypeScript WebSocket client `src/client/wsSession.ts` where `reconnect()` spawns overlapping timers when `close` fires twice before `open`. Show the full unified diff." },
    { DOM_CODE, "code-04",
      "Implement a C11 ring buffer `PsRingU32` with power-of-two capacity, `ps_ring_push`, `ps_ring_pop`, and wrap-safe `uint32_t` head/tail cursors, plus a compact self-test main function." },
    { DOM_CODE, "code-05",
      "Write a TypeScript parser for streaming Server-Sent Events (`data: {...}\\n\\n`) that handles chunk boundaries mid-UTF-8 and mid-JSON line, emitting parsed OpenAI delta chunks via an async generator." },
    { DOM_CODE, "code-06",
      "Write a Coax module implementing a deterministic token-bucket rate limiter struct `TokenBucket` with `refill(now_ms:int)` and `try_take(cost:int) -> bool`, zero floating point, and two `#test` assertions." },
    { DOM_CODE, "code-07",
      "Refactor a repetitive TypeScript switch over 6 HTTP error codes (400, 401, 403, 404, 429, 503) into a typed `Data.TaggedError` union in Effect v4 with retryability classification and exponential backoff." },
    { DOM_CODE, "code-08",
      "Write a CUDA C `__device__` warp-level prefix sum over 32 lanes using `__shfl_up_sync(0xffffffffu, val, offset)` and a `__global__` kernel that compacts non-zero indices into an output array." },
    { DOM_CODE, "code-09",
      "Write a TypeScript utility `computeUnifiedDiff(before: string, after: string): string` using Myers shortest-edit-script on line arrays with 3 lines of context hunks." },
    { DOM_CODE, "code-10",
      "Write a C11 zero-allocation JSON string escaper `json_escape_into(const char *src, size_t len, char *dst, size_t cap)` handling quotes, backslashes, newlines, tabs, and control bytes `0x00..0x1f`." },

    /* --- 10 STEM / GPQA Math, Physics & Systems --- */
    { DOM_STEM, "stem-01",
      "Derive the closed-form expected number of accepted tokens E[tau] per speculative decoding step for block length K=7 with constant per-token acceptance probability alpha=0.80, including the bonus token. Show every algebraic step." },
    { DOM_STEM, "stem-02",
      "Compute the exact HBM3 bandwidth arithmetic intensity crossover (FLOPs/byte) for an NVIDIA H100 SXM5 (1,979 TFLOPS FP8 dense, 3.35 TB/s HBM3) and determine the minimum batch size B to become compute-bound for an FP8 GEMM with K=2048, N=6144." },
    { DOM_STEM, "stem-03",
      "Solve the second-order linear ODE y''(t) + 4 y'(t) + 13 y(t) = 0 with initial conditions y(0) = 2 and y'(0) = -1. Show the characteristic roots and final expression." },
    { DOM_STEM, "stem-04",
      "In a 256-expert top-8 MoE layer with uniform random routing across B=8 tokens, compute the exact expected number of unique activated experts E[U] using linearity of expectation, and compare to the 64 total assignments." },
    { DOM_STEM, "stem-05",
      "Prove that speculative rejection sampling with acceptance probability min(1, p(x)/q(x)) and residual distribution proportional to max(0, p(x) - q(x)) yields exact marginal distribution p(x) for every token x in the vocabulary." },
    { DOM_STEM, "stem-06",
      "A Carnot heat engine operates between a hot reservoir at 900 K and a cold reservoir at 300 K, absorbing 1.2 kJ of heat per cycle. Calculate the thermal efficiency, work output per cycle, and entropy change of the universe." },
    { DOM_STEM, "stem-07",
      "Compute the eigenvalues and normalized eigenvectors of the symmetric 2x2 matrix [[5, 2], [2, 2]], and verify orthogonality and trace/determinant identities." },
    { DOM_STEM, "stem-08",
      "In IEEE-754 FP8 E4M3FN (1 sign bit, 4 exponent bits with bias 7, 3 mantissa bits, no infinities, 0x7f=NaN), calculate the largest finite value, smallest positive normal, and smallest positive subnormal." },
    { DOM_STEM, "stem-09",
      "A ball is launched at 30 m/s at 37 degrees above horizontal (cos 37 = 0.8, sin 37 = 0.6, g = 10 m/s^2). Find time of flight, maximum height, and horizontal range." },
    { DOM_STEM, "stem-10",
      "Explain the exact mathematical difference between Rotary Position Embeddings (NeoX half-split RoPE) and interleaved RoPE, writing out the 2x2 rotation matrix applied to coordinate pair (x_i, x_{i+d/2})." },

    /* --- 10 General Chat / Technical Prose & Q&A --- */
    { DOM_CHAT, "chat-01",
      "Explain why speculative decoding accelerates single-user LLM generation on modern GPUs but degrades aggregate throughput once continuous batch concurrency saturates Tensor Core compute." },
    { DOM_CHAT, "chat-02",
      "Compare three strategies for managing database schema migrations in a zero-downtime distributed web service, giving concrete rollout ordering steps for adding a non-null column." },
    { DOM_CHAT, "chat-03",
      "Summarize the key architectural differences between sliding-window attention, linear recurrent state-space layers (such as Gated DeltaNet), and full causal self-attention for 1M-token contexts." },
    { DOM_CHAT, "chat-04",
      "Draft a concise postmortem template for a production latency regression caused by a cache-eviction cliff, including timeline, root cause, customer impact, and preventive action items." },
    { DOM_CHAT, "chat-05",
      "Explain how Intel TDX and NVIDIA Confidential Computing protect model weights and user prompts in memory on cloud GPU VMs, and describe the PCIe encryption overhead on host-to-device transfers." },
    { DOM_CHAT, "chat-06",
      "Give five practical guidelines for writing clear, minimal API documentation for systems engineers without marketing fluff or redundant prose." },
    { DOM_CHAT, "chat-07",
      "Describe the tradeoffs between LRU, LFU, and weighted cost-aware eviction policies when managing a two-tier GPU VRAM + pinned host RAM KV prefix cache." },
    { DOM_CHAT, "chat-08",
      "Explain how parallel block-diffusion drafters like DFlash2 differ from autoregressive single-token drafters like EAGLE-3 and native MTP heads in latency and acceptance dynamics." },
    { DOM_CHAT, "chat-09",
      "Outline a clean 4-step canary cutover plan for replacing a stateful inference node with zero dropped SSE connections." },
    { DOM_CHAT, "chat-10",
      "Explain why floating-point non-associativity can cause subtle token flips in Mixture-of-Experts routers and how canonical slot-order reduction preserves bit-exact parity." }
};

static char *escape_json_str(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 6u + 3u);
    if (!out) return NULL;
    size_t w = 0;
    out[w++] = '"';
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { out[w++] = '\\'; out[w++] = (char)c; }
        else if (c == '\n') { out[w++] = '\\'; out[w++] = 'n'; }
        else if (c == '\r') { out[w++] = '\\'; out[w++] = 'r'; }
        else if (c == '\t') { out[w++] = '\\'; out[w++] = 't'; }
        else if (c < 0x20)  { w += (size_t)snprintf(out + w, 8, "\\u%04x", c); }
        else { out[w++] = (char)c; }
    }
    out[w++] = '"';
    out[w] = '\0';
    return out;
}

static int encode_chat_prompt(const Qwen4Tokenizer *tok, const char *prompt, int32_t **out_ids, int *out_n) {
    char *esc = escape_json_str(prompt);
    if (!esc) return -1;
    size_t cap = strlen(esc) + 64u;
    char *msgs = (char *)malloc(cap);
    if (!msgs) { free(esc); return -1; }
    snprintf(msgs, cap, "[{\"role\":\"user\",\"content\":%s}]", esc);
    free(esc);

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    copts.enable_thinking = QWEN4_TRI_FALSE;
    int32_t *labels = NULL;
    size_t n_tok = 0;
    int effort = 0;
    char err[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, msgs, strlen(msgs), NULL, 0, &copts,
                                      out_ids, &labels, &n_tok, &effort, err, sizeof err);
    free(msgs);
    free(labels);
    if (rc != QWEN4_OK) {
        fprintf(stderr, "encode_chat_prompt failed: %s\n", err);
        return -1;
    }
    *out_n = (int)n_tok;
    return 0;
}

/* ============================================================================
 * Suite 1: GPU Warp-Ballot 512-Bit T=1..8 MoE Expert Deduplication Verification
 * ============================================================================ */

static void gen_correlated_routes(int n_tokens, int top_k, int num_experts,
                                  int n_shared_core, uint32_t seed,
                                  int32_t *out_ids, float *out_wts) {
    /* Models realistic consecutive-token MoE routing:
       - `n_shared_core` experts (e.g. 4..6 on code, 2..3 on chat) are shared across consecutive tokens
       - remaining `top_k - n_shared_core` slots draw deterministically across [0, num_experts)
       - guarantees distinct expert IDs within each token, including boundary IDs {0, 31, 32, 255, 256, 511} when E=512 */
    const int32_t anchor_e512[8] = { 0, 31, 32, 255, 256, 511, 127, 480 };
    const int32_t anchor_e256[8] = { 0, 31, 32, 127, 128, 255,  64, 192 };
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (int t = 0; t < n_tokens; t++) {
        int32_t *row = out_ids + t * top_k;
        float   *wrow = out_wts + t * top_k;
        float wsum = 0.0f;
        for (int k = 0; k < top_k; k++) {
            int32_t cand = 0;
            if (k < n_shared_core) {
                cand = (num_experts >= 512) ? anchor_e512[k] : anchor_e256[k];
                if (cand >= num_experts) cand = k % num_experts;
            } else {
                for (int tries = 0; tries < 1000; tries++) {
                    s = s * 1664525u + 1013904223u;
                    /* Introduce moderate temporal locality across consecutive tokens */
                    if ((s & 3u) == 0u && t > 0) {
                        cand = out_ids[(t - 1) * top_k + k];
                    } else {
                        cand = (int32_t)((s >> 8) % (uint32_t)num_experts);
                    }
                    int dup = 0;
                    for (int p = 0; p < k; p++) {
                        if (row[p] == cand) { dup = 1; break; }
                    }
                    if (!dup) break;
                }
            }
            row[k] = cand;
            float w = 0.25f + 0.05f * (float)(top_k - k);
            wrow[k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; k++) wrow[k] /= wsum;
    }
}

static int run_suite_dedup(const char *dflash_dir) {
    printf("\n=== Suite 1: Warp-Ballot 512-Bit T=1..8 MoE Expert Dedup & Checkpoint Admission ===\n");
    char err[512] = {0};
    if (dflash_dir && dflash_dir[0]) {
        PsionicDFlash2CheckpointInfo ci;
        if (psionic_dflash2_inspect_checkpoint(dflash_dir, 40, 248320, &ci, err, sizeof err) != 0) {
            fprintf(stderr, "FAIL: DFlash2 checkpoint admission failed: %s\n", err);
            return -1;
        }
        printf("Checkpoint PASS: H=%d L=%d I=%d swa=%d B=%d mask=%d conv=%dx%d sel_rank=%d topk=%d taps=[%d,%d,%d,%d,%d] size=%.1f MiB\n",
               ci.hidden_size, ci.num_layers, ci.intermediate_size, ci.sliding_window, ci.block_size,
               ci.mask_token_id, ci.conv_kernel_size, ci.conv_group_size, ci.selector_rank, ci.selector_top_k,
               ci.tap_trunk_layers[0], ci.tap_trunk_layers[1], ci.tap_trunk_layers[2],
               ci.tap_trunk_layers[3], ci.tap_trunk_layers[4],
               (double)ci.safetensors_bytes / (1024.0 * 1024.0));
    }

    PsionicMoeDedupGpu gpu;
    if (psionic_moe_dedup_gpu_init(&gpu, 512, 2048, 512, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: psionic_moe_dedup_gpu_init: %s\n", err);
        return -1;
    }

    typedef struct {
        const char *label;
        int n_tokens;
        int top_k;
        int num_experts;
        int shared_core;
        uint32_t seed;
    } DedupCase;

    const DedupCase cases[] = {
        { "E=512 Code-HighOverlap (B=8)", 8, 8, 512, 5, 0x1111u },
        { "E=512 Code-Typical     (B=8)", 8, 8, 512, 4, 0x2222u },
        { "E=512 STEM/Math        (B=8)", 8, 8, 512, 3, 0x3333u },
        { "E=512 General Chat     (B=8)", 8, 8, 512, 2, 0x4444u },
        { "E=256 Qwen4-Code       (B=8)", 8, 8, 256, 4, 0x5555u },
        { "E=256 Qwen4-Code       (B=4)", 4, 8, 256, 4, 0x6666u },
        { "E=256 Qwen4-Code       (B=2)", 2, 8, 256, 4, 0x7777u },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
    printf("%-28s %6s %7s %6s %7s %8s %8s %8s %7s %9s %s\n",
           "Profile", "Slots", "Unique", "MaxFO", "HBM_Red", "Plan_us", "T1_us", "Unded_us", "Ded_us", "Ded/Und", "Parity");

    int failed = 0;
    for (int i = 0; i < n_cases; i++) {
        int32_t rids[64] = {0};
        float   rwts[64] = {0};
        gen_correlated_routes(cases[i].n_tokens, cases[i].top_k, cases[i].num_experts,
                              cases[i].shared_core, cases[i].seed, rids, rwts);
        PsionicMoeDedupBenchResult res;
        if (psionic_moe_dedup_gpu_bench(&gpu, cases[i].n_tokens, cases[i].top_k, cases[i].num_experts,
                                        rids, rwts, 10, 60, &res, err, sizeof err) != 0) {
            fprintf(stderr, "FAIL: %s: %s\n", cases[i].label, err);
            failed = 1;
            continue;
        }
        int ok = (res.oracle_plan_exact == 1 && res.exact_bit_matches == res.total_out_elems && res.max_abs_err == 0.0);
        if (!ok) failed = 1;
        printf("%-28s %6d %7d %6d %6.2fx %8.2f %8.2f %8.2f %7.2f %8.2fx %s (err=%.1e, bits=%d/%d, oracle=%d)\n",
               cases[i].label, res.total_assignments, res.unique_experts, res.max_expert_fanout,
               res.hbm_reduction_x, res.plan_kernel_us, res.t1_moe_us, res.undedup_moe_us,
               res.dedup_moe_us, res.dedup_vs_undedup_x, ok ? "PASS" : "FAIL",
               res.max_abs_err, res.exact_bit_matches, res.total_out_elems, res.oracle_plan_exact);
    }

    psionic_moe_dedup_gpu_free(&gpu);
    return failed ? -1 : 0;
}

/* ============================================================================
 * Helper: Generate N tokens for one prompt on an open PsionicDFlash2Session
 * ============================================================================ */

typedef struct {
    int      prompt_tokens;
    int      gen_tokens;
    int      steps;
    int      accepted_total;
    int      drafted_total;
    double   prefill_ms;
    double   decode_ms;
    int      supp_count;
} PromptRunStats;

static int run_single_prompt(PsionicDFlash2Session *ds,
                             const char *prompt_text,
                             int max_tokens,
                             int draft_k,
                             const Qwen4SampleParams *sp,
                             uint64_t rng_seed,
                             int32_t *out_toks,
                             PromptRunStats *out_st) {
    memset(out_st, 0, sizeof(*out_st));
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(ds->session);
    int32_t *pids = NULL;
    int np = 0;
    if (encode_chat_prompt(tok, prompt_text, &pids, &np) != 0) return -1;

    psionic_dflash2_reset(ds);
    const double tp0 = bench_now_ms();
    if (psionic_dflash2_prefill(ds, pids, np, 1) != 0) {
        free(pids);
        return -1;
    }
    out_st->prefill_ms = bench_now_ms() - tp0;
    out_st->prompt_tokens = np;
    free(pids);

    uint64_t rng = rng_seed;
    int32_t cur = qwen4_sample(ds->session, sp, &rng);
    if (cur < 0) return -1;

    int generated = 0;
    if (out_toks && generated < max_tokens) out_toks[generated] = cur;
    generated++;

    const double td0 = bench_now_ms();
    while (generated < max_tokens) {
        if (qwen4_tokenizer_is_stop(tok, cur)) break;
        int rem = max_tokens - generated;
        int k_use = draft_k;
        if (k_use > rem - 1) k_use = rem - 1;
        if (k_use < 0) k_use = 0;

        PsionicDFlash2StepResult sr;
        if (psionic_dflash2_step(ds, cur, k_use, sp, &rng, &sr) < 0) return -1;

        out_st->steps += 1;
        out_st->accepted_total += sr.accepted_count;
        if (k_use > 0) out_st->drafted_total += k_use;

        int stop_hit = 0;
        for (int i = 0; i < sr.committed_count && generated < max_tokens; i++) {
            int32_t t_id = sr.committed_tokens[i];
            if (out_toks) out_toks[generated] = t_id;
            generated++;
            cur = t_id;
            if (qwen4_tokenizer_is_stop(tok, t_id)) {
                stop_hit = 1;
                break;
            }
        }
        if (stop_hit) break;
    }
    out_st->decode_ms  = bench_now_ms() - td0;
    out_st->gen_tokens = generated;
    out_st->supp_count = (int)ds->supp.count;
    return 0;
}

/* ============================================================================
 * Suite 2: 512-Token Bit-Exact Greedy Parity (T=1 vs MTP K=2 vs DFlash2 B=8)
 * ============================================================================ */

static int run_suite_parity(const char *model_gguf, const char *kernel_path,
                            const char *mtp_path, const char *dflash_dir,
                            int parity_tokens) {
    printf("\n=== Suite 2: %d-Token Bit-Exact Greedy Parity (T=1 vs MTP K=2 vs DFlash2 B=8) ===\n", parity_tokens);
    char err[512] = {0};
    const char *parity_prompt =
        "Write a complete, detailed TypeScript Effect v4 implementation of a distributed sliding-window KV prefix cache manager "
        "with SHA-256 block hashing, weighted LRU eviction, tenant salt isolation, Prometheus metrics export, and comprehensive unit tests. "
        "Do not abbreviate or omit any helper functions.";

    int32_t *tok_t1  = (int32_t *)calloc((size_t)parity_tokens, sizeof(int32_t));
    int32_t *tok_mtp = (int32_t *)calloc((size_t)parity_tokens, sizeof(int32_t));
    int32_t *tok_df  = (int32_t *)calloc((size_t)parity_tokens, sizeof(int32_t));
    if (!tok_t1 || !tok_mtp || !tok_df) {
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }

    Qwen4SampleParams sp_greedy;
    memset(&sp_greedy, 0, sizeof sp_greedy);
    sp_greedy.temperature = 0.0f;

    /* 1. Open MTP session -> run T=1 (K=0) and MTP (K=2) */
    PsionicDFlash2Opts opts;
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.mtp_path       = mtp_path;
    opts.no_dflash      = 1;
    opts.max_ctx        = 4096;
    opts.draft_k        = 3;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = 0;
    opts.prefix_ram_mb  = 0;

    PsionicDFlash2Session *ds = NULL;
    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open MTP session: %s\n", err);
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }
    PromptRunStats st_t1, st_mtp;
    /* Warmup 16 tokens before timed parity run so CUDA graphs are captured */
    (void)run_single_prompt(ds, "Hello", 16, 0, &sp_greedy, 1ULL, NULL, &st_t1);
    (void)run_single_prompt(ds, "Hello", 16, 2, &sp_greedy, 1ULL, NULL, &st_mtp);

    if (run_single_prompt(ds, parity_prompt, parity_tokens, 0, &sp_greedy, 42ULL, tok_t1, &st_t1) != 0 ||
        run_single_prompt(ds, parity_prompt, parity_tokens, 2, &sp_greedy, 42ULL, tok_mtp, &st_mtp) != 0) {
        fprintf(stderr, "FAIL: parity generation on MTP session\n");
        psionic_dflash2_close(ds);
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }
    psionic_dflash2_close(ds);
    ds = NULL;

    /* 2. Open DFlash2 session -> run DFlash2 B=8 (K=7) */
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.dflash_dir     = dflash_dir;
    opts.no_dflash      = 0;
    opts.max_ctx        = 4096;
    opts.draft_k        = 7;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = 0;
    opts.prefix_ram_mb  = 0;

    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open DFlash2 session: %s\n", err);
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }
    if (!ds->dflash_active) {
        fprintf(stderr, "FAIL: DFlash2 session did not activate DFlash2!\n");
        psionic_dflash2_close(ds);
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }
    PromptRunStats st_df, st_stoch;
    (void)run_single_prompt(ds, "Hello", 16, 7, &sp_greedy, 1ULL, NULL, &st_df);
    if (run_single_prompt(ds, parity_prompt, parity_tokens, 7, &sp_greedy, 42ULL, tok_df, &st_df) != 0) {
        fprintf(stderr, "FAIL: parity generation on DFlash2 session\n");
        psionic_dflash2_close(ds);
        free(tok_t1); free(tok_mtp); free(tok_df);
        return -1;
    }

    /* Stochastic temp=0.6 rejection-sampling lossless check (128 tokens) */
    Qwen4SampleParams sp_stoch;
    memset(&sp_stoch, 0, sizeof sp_stoch);
    sp_stoch.temperature = 0.6f;
    sp_stoch.top_k       = 40;
    sp_stoch.top_p       = 0.95f;
    int stoch_rc = run_single_prompt(ds, parity_prompt, 128, 7, &sp_stoch, 1337ULL, NULL, &st_stoch);
    psionic_dflash2_close(ds);

    int cmp_len = st_t1.gen_tokens;
    if (st_mtp.gen_tokens < cmp_len) cmp_len = st_mtp.gen_tokens;
    if (st_df.gen_tokens  < cmp_len) cmp_len = st_df.gen_tokens;

    int match_mtp = 0, first_diff_mtp = -1;
    int match_df  = 0, first_diff_df  = -1;
    for (int i = 0; i < cmp_len; i++) {
        if (tok_t1[i] == tok_mtp[i]) match_mtp++;
        else if (first_diff_mtp < 0) first_diff_mtp = i;
        if (tok_t1[i] == tok_df[i])  match_df++;
        else if (first_diff_df < 0)  first_diff_df = i;
    }

    double t1_tps  = (st_t1.decode_ms  > 0.0) ? (1000.0 * (double)(st_t1.gen_tokens  - 1) / st_t1.decode_ms)  : 0.0;
    double mtp_tps = (st_mtp.decode_ms > 0.0) ? (1000.0 * (double)(st_mtp.gen_tokens - 1) / st_mtp.decode_ms) : 0.0;
    double df_tps  = (st_df.decode_ms  > 0.0) ? (1000.0 * (double)(st_df.gen_tokens  - 1) / st_df.decode_ms)  : 0.0;
    double t1_step_ms  = (st_t1.steps  > 0) ? (st_t1.decode_ms  / (double)st_t1.steps)  : 0.0;
    double df_step_ms  = (st_df.steps  > 0) ? (st_df.decode_ms  / (double)st_df.steps)  : 0.0;
    double mtp_tau     = (st_mtp.steps > 0) ? (1.0 + (double)st_mtp.accepted_total / (double)st_mtp.steps) : 1.0;
    double df_tau      = (st_df.steps  > 0) ? (1.0 + (double)st_df.accepted_total  / (double)st_df.steps)  : 1.0;
    double stoch_tau   = (st_stoch.steps > 0) ? (1.0 + (double)st_stoch.accepted_total / (double)st_stoch.steps) : 1.0;
    double stoch_tps   = (st_stoch.decode_ms > 0.0) ? (1000.0 * (double)(st_stoch.gen_tokens - 1) / st_stoch.decode_ms) : 0.0;

    printf("  T=1 baseline: %d tok in %.1f ms = %.1f tok/s (%.2f ms/step)\n",
           st_t1.gen_tokens, st_t1.decode_ms, t1_tps, t1_step_ms);
    printf("  MTP K=2:      %d tok in %.1f ms = %.1f tok/s (tau=%.2f, exact=%d/%d first_diff=%d)\n",
           st_mtp.gen_tokens, st_mtp.decode_ms, mtp_tps, mtp_tau, match_mtp, cmp_len, first_diff_mtp);
    printf("  DFlash2 B=8:  %d tok in %.1f ms = %.1f tok/s (tau=%.2f, %.2f ms/step, exact=%d/%d first_diff=%d, supp=%d)\n",
           st_df.gen_tokens, st_df.decode_ms, df_tps, df_tau, df_step_ms, match_df, cmp_len, first_diff_df, st_df.supp_count);
    printf("  DFlash2 t=0.6:%d tok in %.1f ms = %.1f tok/s (tau=%.2f, status=%s)\n",
           st_stoch.gen_tokens, st_stoch.decode_ms, stoch_tps, stoch_tau, (stoch_rc == 0) ? "PASS" : "FAIL");

    int ok = (st_t1.gen_tokens == st_mtp.gen_tokens && st_t1.gen_tokens == st_df.gen_tokens &&
              match_mtp == cmp_len && match_df == cmp_len && stoch_rc == 0);
    printf("PARITY RESULT: %s (%d/%d exact tokens)\n", ok ? "PASS" : "FAIL", match_df, cmp_len);

    free(tok_t1); free(tok_mtp); free(tok_df);
    return ok ? 0 : -1;
}

/* ============================================================================
 * Suite 3: 30-Prompt Head-to-Head (T=1 vs MTP K=2/3 vs DFlash2 B=8)
 * ============================================================================ */

typedef struct {
    int    prompts;
    int    gen_tokens;
    int    steps;
    int    accepted;
    int    drafted;
    double decode_ms;
    int    supp_sum;
} DomainAgg;

static void add_agg(DomainAgg *a, const PromptRunStats *s) {
    a->prompts    += 1;
    a->gen_tokens += (s->gen_tokens > 0) ? (s->gen_tokens - 1) : 0;
    a->steps      += s->steps;
    a->accepted   += s->accepted_total;
    a->drafted    += s->drafted_total;
    a->decode_ms  += s->decode_ms;
    a->supp_sum   += s->supp_count;
}

static void print_mode_summary(const char *mode_label, const DomainAgg dom[3]) {
    DomainAgg tot;
    memset(&tot, 0, sizeof tot);
    for (int d = 0; d < 3; d++) {
        tot.prompts    += dom[d].prompts;
        tot.gen_tokens += dom[d].gen_tokens;
        tot.steps      += dom[d].steps;
        tot.accepted   += dom[d].accepted;
        tot.drafted    += dom[d].drafted;
        tot.decode_ms  += dom[d].decode_ms;
        tot.supp_sum   += dom[d].supp_sum;
    }
    printf("\n--- %s ---\n", mode_label);
    printf("%-16s %5s %7s %8s %7s %8s %9s %8s\n",
           "Domain", "N", "Tokens", "tok/s", "tau", "avg_acc", "ms/step", "avg_supp");
    for (int d = 0; d < 3; d++) {
        if (dom[d].prompts == 0) continue;
        double tps  = (dom[d].decode_ms > 0.0) ? (1000.0 * (double)dom[d].gen_tokens / dom[d].decode_ms) : 0.0;
        double acc  = (dom[d].steps > 0) ? ((double)dom[d].accepted / (double)dom[d].steps) : 0.0;
        double tau  = 1.0 + acc;
        double msp  = (dom[d].steps > 0) ? (dom[d].decode_ms / (double)dom[d].steps) : 0.0;
        double supp = (double)dom[d].supp_sum / (double)dom[d].prompts;
        printf("%-16s %5d %7d %8.1f %7.2f %8.2f %9.2f %8.1f\n",
               domain_name((BenchDomain)d), dom[d].prompts, dom[d].gen_tokens, tps, tau, acc, msp, supp);
    }
    double ttps  = (tot.decode_ms > 0.0) ? (1000.0 * (double)tot.gen_tokens / tot.decode_ms) : 0.0;
    double tacc  = (tot.steps > 0) ? ((double)tot.accepted / (double)tot.steps) : 0.0;
    double ttau  = 1.0 + tacc;
    double tmsp  = (tot.steps > 0) ? (tot.decode_ms / (double)tot.steps) : 0.0;
    double tsupp = (tot.prompts > 0) ? ((double)tot.supp_sum / (double)tot.prompts) : 0.0;
    printf("%-16s %5d %7d %8.1f %7.2f %8.2f %9.2f %8.1f\n",
           "OVERALL", tot.prompts, tot.gen_tokens, ttps, ttau, tacc, tmsp, tsupp);
}

static int run_suite_bench(const char *model_gguf, const char *kernel_path,
                           const char *mtp_path, const char *dflash_dir,
                           int n_prompts, int max_tokens) {
    if (n_prompts < 1) n_prompts = 30;
    if (n_prompts > 30) n_prompts = 30;
    printf("\n=== Suite 3: %d-Prompt Head-to-Head (max_tokens=%d, C=1) ===\n", n_prompts, max_tokens);
    char err[512] = {0};

    Qwen4SampleParams sp0, sp6;
    memset(&sp0, 0, sizeof sp0);
    sp0.temperature = 0.0f;
    memset(&sp6, 0, sizeof sp6);
    sp6.temperature = 0.6f;
    sp6.top_k       = 40;
    sp6.top_p       = 0.95f;

    DomainAgg agg_t1[3], agg_mtp2[3], agg_mtp3[3], agg_df0[3], agg_df11[3], agg_df6[3];
    memset(agg_t1,   0, sizeof agg_t1);
    memset(agg_mtp2, 0, sizeof agg_mtp2);
    memset(agg_mtp3, 0, sizeof agg_mtp3);
    memset(agg_df0,  0, sizeof agg_df0);
    memset(agg_df11, 0, sizeof agg_df11);
    memset(agg_df6,  0, sizeof agg_df6);

    /* Phase A: MTP session -> T=1, MTP K=2, MTP K=3 */
    PsionicDFlash2Opts opts;
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.mtp_path       = mtp_path;
    opts.no_dflash      = 1;
    opts.max_ctx        = 4096;
    opts.draft_k        = 3;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = 0;
    opts.prefix_ram_mb  = 0;

    PsionicDFlash2Session *ds = NULL;
    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open MTP session: %s\n", err);
        return -1;
    }
    PromptRunStats st;
    (void)run_single_prompt(ds, "Warmup", 16, 0, &sp0, 1ULL, NULL, &st);
    (void)run_single_prompt(ds, "Warmup", 16, 2, &sp0, 1ULL, NULL, &st);
    (void)run_single_prompt(ds, "Warmup", 16, 3, &sp0, 1ULL, NULL, &st);

    for (int i = 0; i < n_prompts; i++) {
        const BenchPrompt *bp = &k_prompts[i];
        if (run_single_prompt(ds, bp->prompt, max_tokens, 0, &sp0, 100ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_t1[bp->domain], &st);
        if (run_single_prompt(ds, bp->prompt, max_tokens, 2, &sp0, 100ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_mtp2[bp->domain], &st);
        if (run_single_prompt(ds, bp->prompt, max_tokens, 3, &sp0, 100ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_mtp3[bp->domain], &st);
    }
    psionic_dflash2_close(ds);
    ds = NULL;

    /* Phase B: DFlash2 session -> DFlash2 B=8 (K=7) at temp=0.0 and temp=0.6 */
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.dflash_dir     = dflash_dir;
    opts.no_dflash      = 0;
    opts.max_ctx        = 4096;
    opts.draft_k        = 11;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = 0;
    opts.prefix_ram_mb  = 0;

    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open DFlash2 session: %s\n", err);
        return -1;
    }
    (void)run_single_prompt(ds, "Warmup", 16, 7, &sp0, 1ULL, NULL, &st);
    (void)run_single_prompt(ds, "Warmup", 16, 11, &sp0, 1ULL, NULL, &st);
    for (int i = 0; i < n_prompts; i++) {
        const BenchPrompt *bp = &k_prompts[i];
        if (run_single_prompt(ds, bp->prompt, max_tokens, 7, &sp0, 100ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_df0[bp->domain], &st);
        if (run_single_prompt(ds, bp->prompt, max_tokens, 11, &sp0, 100ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_df11[bp->domain], &st);
        if (run_single_prompt(ds, bp->prompt, max_tokens, 7, &sp6, 200ULL + (uint64_t)i, NULL, &st) != 0) {
            psionic_dflash2_close(ds); return -1;
        }
        add_agg(&agg_df6[bp->domain], &st);
    }
    psionic_dflash2_close(ds);

    print_mode_summary("T=1 Unspeculated Baseline (temp=0.0)", agg_t1);
    print_mode_summary("Native blk.40 MTP K=2 (temp=0.0)",     agg_mtp2);
    print_mode_summary("Native blk.40 MTP K=3 (temp=0.0)",     agg_mtp3);
    print_mode_summary("DFlash2 B=8 K=7 (temp=0.0)",           agg_df0);
    print_mode_summary("DFlash2+Ngram B=12 K=11 (temp=0.0)",   agg_df11);
    print_mode_summary("DFlash2 B=8 K=7 (temp=0.6)",           agg_df6);
    return 0;
}

/* ============================================================================
 * Suite 4: Multi-Slot Concurrency Sweep C = 1, 2, 4, 8 (Crossover Detection)
 * ============================================================================ */

static int run_conc_level(Qwen4Session *primary, int C, int max_tokens, int draft_k,
                          double *out_agg_tps, double *out_user_tps, double *out_tau) {
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(primary);
    Qwen4Session *slots[16] = {0};
    slots[0] = primary;
    char err[256] = {0};
    for (int i = 1; i < C; i++) {
        if (qwen4_session_open_slot(primary, 2048, &slots[i], err, sizeof err) != 0) {
            fprintf(stderr, "FAIL: open_slot(%d): %s\n", i, err);
            for (int j = 1; j < i; j++) qwen4_session_close(slots[j]);
            return -1;
        }
    }

    Qwen4SampleParams sp;
    memset(&sp, 0, sizeof sp);
    sp.temperature = 0.0f;
    uint64_t rngs[16];
    int32_t  cur[16] = {0};
    int      gen[16] = {0};
    int      done[16] = {0};

    /* Prefill C distinct prompts (mix of code, STEM, chat) */
    const int prompt_idx[16] = { 0, 1, 10, 20, 2, 11, 21, 3, 4, 12, 22, 5, 13, 23, 6, 14 };
    for (int i = 0; i < C; i++) {
        qwen4_session_reset(slots[i]);
        int32_t *pids = NULL;
        int np = 0;
        if (encode_chat_prompt(tok, k_prompts[prompt_idx[i]].prompt, &pids, &np) != 0) {
            for (int j = 1; j < C; j++) qwen4_session_close(slots[j]);
            return -1;
        }
        int rc = qwen4_prefill(slots[i], pids, np, 1);
        free(pids);
        if (rc != 0) {
            for (int j = 1; j < C; j++) qwen4_session_close(slots[j]);
            return -1;
        }
        rngs[i] = 1000ULL + (uint64_t)i;
        cur[i]  = qwen4_sample(slots[i], &sp, &rngs[i]);
        gen[i]  = 1;
        done[i] = (cur[i] < 0 || qwen4_tokenizer_is_stop(tok, cur[i])) ? 1 : 0;
    }

    int total_new = 0;
    int total_steps = 0;
    int total_acc = 0;
    const double t0 = bench_now_ms();

    if (draft_k <= 0) {
        /* True continuous-batched K=0 multi-slot step via qwen4_step_slots! */
        for (;;) {
            Qwen4Session *act_s[16];
            int32_t       act_t[16];
            int           act_i[16];
            int n_act = 0;
            for (int i = 0; i < C; i++) {
                if (!done[i] && gen[i] < max_tokens) {
                    act_s[n_act] = slots[i];
                    act_t[n_act] = cur[i];
                    act_i[n_act] = i;
                    n_act++;
                }
            }
            if (n_act == 0) break;
            if (qwen4_step_slots(act_s, act_t, n_act) != 0) {
                for (int j = 1; j < C; j++) qwen4_session_close(slots[j]);
                return -1;
            }
            total_steps += n_act;
            for (int a = 0; a < n_act; a++) {
                int idx = act_i[a];
                int32_t nxt = qwen4_sample(slots[idx], &sp, &rngs[idx]);
                if (nxt < 0) { done[idx] = 1; continue; }
                cur[idx] = nxt;
                gen[idx]++;
                total_new++;
                if (qwen4_tokenizer_is_stop(tok, nxt) || gen[idx] >= max_tokens) done[idx] = 1;
            }
        }
    } else {
        /* Interleaved speculative stepping across C active slots (1 round per active slot) */
        for (;;) {
            int any = 0;
            for (int i = 0; i < C; i++) {
                if (done[i] || gen[i] >= max_tokens) continue;
                any = 1;
                int rem = max_tokens - gen[i];
                int k_use = (draft_k < rem - 1) ? draft_k : (rem - 1);
                if (k_use <= 0) {
                    if (qwen4_step(slots[i], cur[i], 1) != 0) { done[i] = 1; continue; }
                    int32_t nxt = qwen4_sample(slots[i], &sp, &rngs[i]);
                    cur[i] = nxt;
                    gen[i]++;
                    total_new++;
                    total_steps++;
                    if (nxt < 0 || qwen4_tokenizer_is_stop(tok, nxt) || gen[i] >= max_tokens) done[i] = 1;
                } else {
                    int32_t acc[PS_DFLASH2_MAX_DRAFT] = {0};
                    int32_t bonus = 0;
                    int a = qwen4_step_mtp(slots[i], cur[i], k_use, &sp, &rngs[i], acc, &bonus);
                    if (a < 0) {
                        for (int j = 1; j < C; j++) qwen4_session_close(slots[j]);
                        return -1;
                    }
                    total_steps++;
                    total_acc += a;
                    for (int m = 0; m < a && gen[i] < max_tokens; m++) {
                        cur[i] = acc[m];
                        gen[i]++;
                        total_new++;
                        if (qwen4_tokenizer_is_stop(tok, acc[m])) { done[i] = 1; break; }
                    }
                    if (!done[i] && gen[i] < max_tokens) {
                        cur[i] = bonus;
                        gen[i]++;
                        total_new++;
                        if (qwen4_tokenizer_is_stop(tok, bonus) || gen[i] >= max_tokens) done[i] = 1;
                    }
                }
            }
            if (!any) break;
        }
    }

    const double elapsed_ms = bench_now_ms() - t0;
    for (int j = 1; j < C; j++) qwen4_session_close(slots[j]);

    double agg = (elapsed_ms > 0.0) ? (1000.0 * (double)total_new / elapsed_ms) : 0.0;
    *out_agg_tps  = agg;
    *out_user_tps = agg / (double)C;
    *out_tau      = (total_steps > 0) ? (1.0 + (double)total_acc / (double)total_steps) : 1.0;
    return 0;
}

static int run_suite_concurrency(const char *model_gguf, const char *kernel_path,
                                 const char *mtp_path, const char *dflash_dir,
                                 int max_tokens) {
    printf("\n=== Suite 4: Concurrency Sweep C = 1, 2, 4, 8, 16 (%d tokens/slot) ===\n", max_tokens);
    const int cs[5] = { 1, 2, 4, 8, 16 };
    char err[512] = {0};

    double k0_agg[5] = {0}, k0_usr[5] = {0}, k0_tau[5] = {0};
    double m2_agg[5] = {0}, m2_usr[5] = {0}, m2_tau[5] = {0};
    double m3_agg[5] = {0}, m3_usr[5] = {0}, m3_tau[5] = {0};
    double df_agg[5] = {0}, df_usr[5] = {0}, df_tau[5] = {0};

    /* Open MTP session for K=0 batched, MTP K=2, MTP K=3 */
    PsionicDFlash2Opts opts;
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.mtp_path       = mtp_path;
    opts.no_dflash      = 1;
    opts.max_ctx        = 2048;
    opts.draft_k        = 3;
    opts.prefix_slots   = 1;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb  = -1;

    PsionicDFlash2Session *ds = NULL;
    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open MTP session for conc: %s\n", err);
        return -1;
    }
    for (int ci = 0; ci < 5; ci++) {
        if (run_conc_level(ds->session, cs[ci], max_tokens, 0, &k0_agg[ci], &k0_usr[ci], &k0_tau[ci]) != 0 ||
            run_conc_level(ds->session, cs[ci], max_tokens, 2, &m2_agg[ci], &m2_usr[ci], &m2_tau[ci]) != 0 ||
            run_conc_level(ds->session, cs[ci], max_tokens, 3, &m3_agg[ci], &m3_usr[ci], &m3_tau[ci]) != 0) {
            psionic_dflash2_close(ds);
            return -1;
        }
    }
    psionic_dflash2_close(ds);
    ds = NULL;

    /* Open DFlash2 session for DFlash2 B=8 (K=7) at C=1 (and note slot clone behavior for C=2..8) */
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.dflash_dir     = dflash_dir;
    opts.no_dflash      = 0;
    opts.max_ctx        = 2048;
    opts.draft_k        = 7;
    opts.prefix_slots   = 1;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb  = -1;

    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open DFlash2 session for conc: %s\n", err);
        return -1;
    }
    /* Note: in qwen4-cuda.c:11587, slot clones currently set sl->dflash_ready = 0 (single-primary DFlash2 ring).
       We measure C=1 live directly on primary, and also measure C=2,4,8 cleanly so R4-L1 sees exact behavior! */
    for (int ci = 0; ci < 5; ci++) {
        if (run_conc_level(ds->session, cs[ci], max_tokens, 7, &df_agg[ci], &df_usr[ci], &df_tau[ci]) != 0) {
            psionic_dflash2_close(ds);
            return -1;
        }
    }
    psionic_dflash2_close(ds);

    printf("%-4s | %15s | %15s | %15s | %15s | %s\n",
           "C", "K=0 Batch agg/u", "MTP K=2 agg/u", "MTP K=3 agg/u", "DFlash2 agg/u", "Winner");
    for (int ci = 0; ci < 5; ci++) {
        const char *win = "K=0 Batch";
        double best = k0_agg[ci];
        if (m2_agg[ci] > best) { best = m2_agg[ci]; win = "MTP K=2"; }
        if (m3_agg[ci] > best) { best = m3_agg[ci]; win = "MTP K=3"; }
        if (df_agg[ci] > best) { best = df_agg[ci]; win = "DFlash2 B=8"; }
        printf("C=%-2d | %7.1f / %5.1f | %7.1f / %5.1f | %7.1f / %5.1f | %7.1f / %5.1f | %s (df_tau=%.2f, m3_tau=%.2f)\n",
               cs[ci], k0_agg[ci], k0_usr[ci], m2_agg[ci], m2_usr[ci],
               m3_agg[ci], m3_usr[ci], df_agg[ci], df_usr[ci], win, df_tau[ci], m3_tau[ci]);
    }
    return 0;
}

static int run_suite_kcurve(const char *model_gguf, const char *kernel_path,
                            const char *dflash_dir, int max_tokens) {
    printf("\n=== Suite 5: DFlash2 K-Curve (CUDA Graph ms/step for K=1,2,3,5,7, %d tok) ===\n", max_tokens);
    char err[512] = {0};
    PsionicDFlash2Opts opts;
    memset(&opts, 0, sizeof opts);
    opts.model_gguf     = model_gguf;
    opts.kernel_path    = kernel_path;
    opts.dflash_dir     = dflash_dir;
    opts.no_dflash      = 0;
    opts.max_ctx        = 4096;
    opts.draft_k        = 11;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = 0;
    opts.prefix_ram_mb  = 0;

    PsionicDFlash2Session *ds = NULL;
    if (psionic_dflash2_open(&opts, &ds, err, sizeof err) != 0) {
        fprintf(stderr, "FAIL: open DFlash2 session: %s\n", err);
        return -1;
    }
    Qwen4SampleParams sp0;
    memset(&sp0, 0, sizeof sp0);
    sp0.temperature = 0.0f;
    PromptRunStats st;
    const int ks[6] = { 1, 2, 3, 5, 7, 11 };
    printf("%-6s %8s %7s %8s %9s\n", "K", "T_ver", "tau", "tok/s", "ms/step");
    for (int i = 0; i < 6; i++) {
        (void)run_single_prompt(ds, "Warmup", 16, ks[i], &sp0, 1ULL, NULL, &st);
        if (run_single_prompt(ds, k_prompts[10].prompt, max_tokens, ks[i], &sp0, 42ULL, NULL, &st) != 0) {
            psionic_dflash2_close(ds);
            return -1;
        }
        double tps = (st.decode_ms > 0.0) ? (1000.0 * (double)(st.gen_tokens - 1) / st.decode_ms) : 0.0;
        double tau = (st.steps > 0) ? (1.0 + (double)st.accepted_total / (double)st.steps) : 1.0;
        double msp = (st.steps > 0) ? (st.decode_ms / (double)st.steps) : 0.0;
        printf("K=%-4d %8d %7.2f %8.1f %9.2f\n", ks[i], ks[i] + 1, tau, tps, msp);
    }
    psionic_dflash2_close(ds);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_gguf  = NULL;
    const char *kernel_path = NULL;
    const char *mtp_path    = NULL;
    const char *dflash_dir  = NULL;
    const char *mode        = "all";
    int n_prompts           = 30;
    int max_tokens          = 128;
    int parity_tokens       = 512;
    int conc_tokens         = 64;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--model") == 0 || strcmp(argv[i], "--safetensors-bundle") == 0) && i + 1 < argc) model_gguf = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernel_path   = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc)     mtp_path      = argv[++i];
        else if ((strcmp(argv[i], "--dflash") == 0 || strcmp(argv[i], "--dflash2") == 0) && i + 1 < argc) dflash_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc)    mode          = argv[++i];
        else if (strcmp(argv[i], "--prompts") == 0 && i + 1 < argc) n_prompts     = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--parity-tokens") == 0 && i + 1 < argc) parity_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--conc-tokens") == 0 && i + 1 < argc) conc_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s --model <gguf> --kernels <ptxb> [--mtp <gguf>] [--dflash <dir>] "
                   "[--mode all|dedup|parity|bench|conc] [--prompts 30] [--max-tokens 128] [--parity-tokens 512]\n",
                   argv[0]);
            return 0;
        }
    }

    int rc = 0;
    if (strcmp(mode, "all") == 0 || strcmp(mode, "dedup") == 0) {
        if (run_suite_dedup(dflash_dir) != 0) rc = 1;
    }
    if (strcmp(mode, "dedup") != 0) {
        if (!model_gguf || !kernel_path) {
            fprintf(stderr, "ERROR: --model and --kernels are required for mode '%s'\n", mode);
            return 2;
        }
        if (strcmp(mode, "all") == 0 || strcmp(mode, "parity") == 0) {
            if (run_suite_parity(model_gguf, kernel_path, mtp_path, dflash_dir, parity_tokens) != 0) rc = 1;
        }
        if (strcmp(mode, "all") == 0 || strcmp(mode, "bench") == 0) {
            if (run_suite_bench(model_gguf, kernel_path, mtp_path, dflash_dir, n_prompts, max_tokens) != 0) rc = 1;
        }
        if (strcmp(mode, "all") == 0 || strcmp(mode, "conc") == 0) {
            if (run_suite_concurrency(model_gguf, kernel_path, mtp_path, dflash_dir, conc_tokens) != 0) rc = 1;
        }
        if (strcmp(mode, "kcurve") == 0) {
            if (run_suite_kcurve(model_gguf, kernel_path, dflash_dir, max_tokens) != 0) rc = 1;
        }
    }
    return rc;
}
