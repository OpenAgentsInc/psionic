# 328. Deterministic Wasm execution in weights and clean-room training provenance

> **Status: unimplemented — design draft.**

## 1. Motivation: Standardizing Compiled Weight Execution and Provable Corpus Lineage

Two questions sit at the frontier of verifiable machine learning:
1. **During inference:** In Part XXIII ([Chapters 226–238](ch226-a-machine-whose-state-is-a-trace.md)), we compiled a bespoke 5-instruction register/stack machine into transformer weights so any peer on a Pylon mesh could verify execution by replaying its trace. Can we compile a **real, industry-standard portable instruction set—WebAssembly (`Wasm`)**—into deterministic transformer execution with bounded trap semantics so ordinary compiled programs run inside verified weight cores?
2. **During pretraining and post-training:** When training open-weight tokenizers, drafters, and foundation models from scratch ([Part XXXI](ch288-pretraining-corpora-deduplication-and-filtering.md), [Chapter 320](ch320-end-to-end-frontier-pretraining-blueprint-from-100m-proxy-to-flagship.md)), how do we prove **cryptographically and deterministically** that zero restricted third-party model outputs, zero benchmark test items, and zero lossy tokenizer byte corruptions ever entered the run?

Psionic implements the `#authority` foundations for both in [`psionic/lib/wasm-{isa,core,exec,transformer,trap-policy}.coax`](../../psionic/lib/wasm-exec.coax) (see [`psionic/docs/verification/executor-w12-wasm-exec.md`](../../psionic/docs/verification/executor-w12-wasm-exec.md)) and [`psionic/lib/zealot-bpe.coax`](../../psionic/lib/zealot-bpe.coax).

---

## 2. Deterministic WebAssembly (`Wasm`) Execution in Transformer Weights

Unlike ad-hoc toy VMs, WebAssembly 1.0's core integer subset (`i32`/`i64` arithmetic, structured `block`/`loop`/`br_if` control flow, bounded linear memory `i32.load`/`i32.store`, and local variables) is already specified to be **100% deterministic across architectures**—with no undefined signed overflow, no uninitialized memory reads, and explicit trap conditions (`div_by_zero`, `int_overflow` on `i32.div_s(-2^31, -1)`, `out_of_bounds_memory`, `call_stack_exhaustion`).

### 2.1 Lowering Structured Wasm Control Flow to Trace-Token Transitions

In [`wasm-isa.coax`](../../psionic/lib/wasm-isa.coax) and [`wasm-transformer.coax`](../../psionic/lib/wasm-transformer.coax), a validated bounded Wasm module is pre-resolved so structured `block`/`loop`/`if`/`br`/`br_if` labels compile to explicit `(target_pc, arity, drop_count)` tuples—eliminating dynamic label-stack scanning during token decode:

1. **Canonical step trace record:** Each executed Wasm instruction at step $t$ emits a fixed-schema trace tuple:
   $$\tau_t = \big(\text{op}_t,\; \text{pc}_{t+1},\; \text{sp}_{t+1},\; \text{top\_val}_t,\; \text{addr}_t,\; \text{trap\_code}_t\big)$$
2. **Parabolic / hull exact attention lookup ([Chapter 227](ch227-attention-as-exact-memory.md), [Chapter 232](ch232-decode-in-logarithmic-time.md)):**
   - **Operand stack & locals:** Indexed by composite address key $k = (\text{kind}, \text{frame\_base} + \text{slot})$ with monotonic step tie-breaking so the latest write to stack depth `sp` or local `idx` wins in a single hard-max / hull-accelerated attention head.
   - **Bounded linear memory:** Word/byte stores emit `(MEM_TAG, aligned_word_addr)` keys; sub-word `i32.load8_u` / `i32.store16` shifts and masks execute inside the exact ReLU/gated feed-forward arithmetic block ([Chapter 228](ch228-arithmetic-and-branches-from-relu.md)).
3. **`#authority` Trap Policy (`wasm-trap-policy.coax`):** A trap never crashes the host or produces garbage tokens; it transitions the trace state atomically to a terminal `TRAP(code)` token (`div_zero`, `sdiv_overflow`, `oob_mem`, `stack_underflow`, `step_budget_exceeded`) whose digest matches the native reference Wasm interpreter bit for bit!

### Honest Cost Accounting (`wasm-benchmarks.coax`)

Following Psionic's non-negotiable honesty rule ([Part XXIII](ch226-a-machine-whose-state-is-a-trace.md)), every Wasm-in-weights benchmark reports native CPU execution speed right beside transformer-weight execution speed:
- Native CPU Wasm interpreter/C11: hundreds of millions of instructions/s.
- Exact transformer weight execution: thousands of instructions/s, used **strictly inside hybrid learned-routing + exact-core architectures** ([Chapter 236](ch236-a-frozen-exact-core-with-a-learned-interface.md)) where an LLM delegates checksums, byte parsers, financial ledger invariants, or combinatorial subproblems to an in-weight Wasm core whose output trace carries a cryptographic replay proof ([Chapter 234](ch234-exact-replay-as-a-verification-class.md)).

---

## 3. Three-Layer Clean-Room `ExposureLedger` and Lossless 32k Byte-BPE (`Zealot`)

When building clean-room foundation models (`Zealot` track, `aa3bb223`, [`psionic/lib/zealot-bpe.coax`](../../psionic/lib/zealot-bpe.coax)), data and tokenizer provenance cannot rely on informal README claims. Every shard and vocabulary table must pass two `#authority` gates before step 0 of pretraining:

### 3.1 Three-Layer `ExposureLedger` Gate

Extending [Chapter 247](ch247-outcomes-become-training-rows.md)'s single-split ledger, the 3-layer clean-room gate enforces fail-closed admission at **source**, **document**, and **evaluation-canary** levels:

```jai
// Illustrative 3-layer clean-room provenance gate
CleanRoomVerdict :: enum u8 { admitted; forbidden_provider_origin; unverified_license; eval_canary_collision; timestamp_violation; }

verify_clean_room_shard :: (
    origin_provider_clean: bool,
    spdx_license_admitted: bool,
    canary_hits: int,
    shard_cutoff_ts: int,
    eval_split_ts: int
) -> CleanRoomVerdict {
    // Layer 1: Zero restricted model/API synthetic outputs (e.g. forbidden ToS/vendor origins)
    if !origin_provider_clean { return CleanRoomVerdict.forbidden_provider_origin; }
    // Layer 2: Permissive / owned source license attestation per repository/corpus archive
    if !spdx_license_admitted { return CleanRoomVerdict.unverified_license; }
    // Layer 3: Exact + n-gram + MinHash benchmark canary & temporal split non-crossing
    if canary_hits > 0 { return CleanRoomVerdict.eval_canary_collision; }
    if shard_cutoff_ts >= eval_split_ts { return CleanRoomVerdict.timestamp_violation; }
    return CleanRoomVerdict.admitted;
}
```

Any shard failing Layer 1, Layer 2, or Layer 3 is quarantined before tokenization—so **even the BPE merge table** never absorbs subword statistics from contaminated benchmarks or restricted synthetic corpora!

### 3.2 Lossless `32,768` Byte-Level BPE (`zealot-bpe.coax`)

Unlike bloated `128k–256k` vocabularies when training small-to-mid-scale clean-room proxies (`30M–3B`, see vocabulary compute-scaling laws in [Chapter 296](ch296-bpe-unigram-superbpe-and-byte-latent-patching.md)), `zealot-bpe.coax` pins a compact, hardware-aligned **`V = 32,768` (`256 × 128`)** byte-level BPE contract:
- **Base `0..255` raw byte identity:** Every arbitrary `[N]u8` byte slice—valid UTF-8 prose, non-ASCII scripts, raw git diffs, or binary hex fixtures— satisfies **`decode(encode(bytes)) == bytes` bit for bit** with zero `<unk>` replacement and zero silent NFKC character mutation.
- **Single-digit & whitespace-boundary discipline:** Enforces individual ASCII digit tokens `'0'..'9'` ([Chapter 295](ch295-modern-tokenizers-superwords-and-ngram-embeddings.md)) and prevents merges across structural control tokens, while keeping $V = 32,768$ an exact multiple of `256` for Hopper/Blackwell/TPU MXU tensor-parallel LM-head sharding ([Chapter 314](ch314-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md)).

---

## 4. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Bit-exact trace agreement between native CPU Wasm evaluation and compiled gate/attention execution on a loop-bearing integer program (e.g., `gcd` or `crc32` byte loop), plus exact trap-token parity on `i32.div_s(-2147483648, -1)` and OOB `i32.load`.
2. Exhaustive round-trip property check (`decode(encode(b)) == b`) across invalid UTF-8 sequences, NUL bytes, and multi-digit arithmetic on `zealot-bpe.coax`.
3. Fail-closed refusal on planted Layer-1, Layer-2, and Layer-3 `ExposureLedger` violations.
