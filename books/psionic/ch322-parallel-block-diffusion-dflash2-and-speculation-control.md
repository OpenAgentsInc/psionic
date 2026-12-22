# 322. Parallel block-diffusion speculative decoding: DFlash-2, SuffixDrafter and 2D speculation control

> **Status: unimplemented — design draft.**

## 1. Motivation: Breaking the Serial Draft Bottleneck

In [Chapter 75](ch075-let-the-small-model-guess.md), [Chapter 76](ch076-verify-a-draft-block-in-parallel.md), [Chapter 87](ch087-the-models-own-draft-head.md), and [Chapter 102](ch102-verify-drafts-by-expected-gain.md), we saw both the promise and the trap of classic speculative decoding:

- **Target verification is parallel, but autoregressive drafting is serial.** To propose $K = 8$ or $K = 16$ candidate tokens with a traditional small draft model or sequential EAGLE/MTP head, the drafter must execute $K$ sequential autoregressive forward passes—paying $K$ kernel-launch waves and $K$ weight reads before the target model even begins verifying!
- **MoE target verification is not free in batch width $B$.** On a 256-expert top-8 MoE ([Chapter 324](ch324-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md)), verifying $B$ tokens activates up to $\min(256, 8B)$ distinct experts per layer, inflating HBM weight traffic monotonically with $B$.

Psionic closes both halves of this bottleneck across its `Qwen4`, `Muse-Glimmer-1.5`, and `Inkling` engines (`psionic/lib/qwen4/dflash.coax`, `spec-k2d.coax`, `dvocab-policy.coax`, and `spec-control.coax`; see [`psionic/docs/serving/dflash2-vs-eagle3-h2h.md`](../../psionic/docs/serving/dflash2-vs-eagle3-h2h.md)) by combining **parallel block-diffusion drafting (`DFlash-2`)**, **zero-weight AST/suffix trie drafting (`SuffixDrafter`)**, **compacted draft vocabularies (`dvocab`)**, and **online 2D speculation control**.

---

## 2. Parallel Block-Diffusion Drafting (`DFlash-2`) vs. Autoregressive `EAGLE-3`

Instead of generating draft tokens $y_{t+1}, y_{t+2}, \dots, y_{t+B}$ one token at a time, a **block-diffusion drafter (`DFlash-2`)** predicts an entire block of $B = 16$ future tokens **simultaneously in 1–2 bidirectional passes** conditioned on multi-layer target hidden features:

1. **Multi-depth target feature fusion:** During the target model's verification pass over accepted prefix $x_{\le t}$, we tap hidden states from $M$ spaced trunk layers (e.g., shallow, mid-early, mid-late, and penultimate layers) and fuse them via a single linear projection $f_t = W_{\text{fuse}} [h_t^{(\ell_1)}; \dots; h_t^{(\ell_M)}] \in \mathbb{R}^d$.
2. **Bidirectional block-query conditioning:** Let $E_{\text{slot}} \in \mathbb{R}^{B \times d}$ denote learned relative-offset query embeddings for future slots $+1, +2, \dots, +B$, initialized with $f_t$ (or masked/noisy token embeddings in step 2). A compact $L_d$-layer ($L_d \in \{2, 4, 5\}$) block-diffusion transformer attends **causally** into the target/drafter KV cache for positions $\le t$ and **bidirectionally** across the $B$ draft slots $[t+1 \dots t+B]$ in a single $[B, d]$ GEMM tile!
3. **Hardware arithmetic intensity jump:** On Apple M5 Max Metal 4 (`MPPTensorOpsMatMul2d`) and NVIDIA Tensor Cores (`mma.sync`), a $[16, d] \times [d, d']$ matrix-matrix tile executes in virtually the **same wall-clock time** as a $[1, d] \times [d, d']$ matrix-vector decode step because both are HBM-bandwidth-bound on weight loads! Thus `DFlash-2` proposes $B = 16$ tokens for the latency of **one** drafter step rather than sixteen.

### Worked Speedup Comparison (`B = 16`, Target Step $T_{\text{tgt}}(1) = 16\text{ ms}$, $T_{\text{tgt}}(17) = 21\text{ ms}$)

Suppose each single-step drafter pass takes $T_d = 1.2\text{ ms}$ and the expected accepted prefix length (including the target's bonus token) is $\mathbb{E}[\tau] = 5.4$ tokens:

- **No speculation (`T = 1`):** $16.0\text{ ms} / 1.0\text{ tok} = 16.0\text{ ms/tok}$ (**`62.5 tok/s`**).
- **16-step serial autoregressive drafter:** $(16 \times 1.2 + 21.0)\text{ ms} / 5.4\text{ tok} = 40.2 / 5.4 = 7.44\text{ ms/tok}$ (**`134.3 tok/s`**; drafter consumes `47.8%` of wall time!).
- **1-step `DFlash-2` (`B = 16` parallel block):** $(1 \times 1.2 + 21.0)\text{ ms} / 5.4\text{ tok} = 22.2 / 5.4 = 4.11\text{ ms/tok}$ (**`243.2 tok/s`**; drafter overhead drops to `5.4%`!).

---

## 3. Compacted Draft Vocabularies (`DraftVocabHead`) and Zero-D2H Sampling

On large-vocabulary models ($V = 202,048$ in `Muse-Glimmer-1.5` or $V = 248,320$ in `Qwen4`), computing a full $[B, V]$ drafter LM head projection costs $2 B d V \approx 16 \times 2 \times 2048 \times 248320 \approx 16.3\text{ GFLOPs}$ and reads `~1 GB` of BF16 head weights—dwarfing the entire drafter body!

Psionic's `#authority` `dvocab-policy.coax` (`DraftVocabHead`) eliminates this bottleneck:
- **Frequency-and-ATIF-pinned subset $V_d \ll V$:** Retaining the top $V_d = 16,384$ or $32,768$ tokens ranked over clean-room coding/agentic trajectories (`ATIF`) covers **`99.75%`** of real coding/tool-call emissions while shrinking the drafter head by **`7.6×–15.2×`**!
- **Monotonic injective ID remap `dvocab_to_full[0..<V_d]`:** Draft argmax/sampling runs entirely on GPU over $[0, V_d)$, maps winning indices through `dvocab_to_full` in device registers with **zero device-to-host (`0-D2H`) synchronization**, and verifies against the target's full-$V$ distribution so target output remains **100% lossless** (`0` vocabulary truncation in the final stream—if the true next token lies outside $V_d$, target rejection sampling emits it on the bonus/correction slot!).

---

## 4. `SuffixDrafter` and Dynamic 2D `(K, B)` Speculation Control

In agentic coding (`Psionic Code`), prompts contain massive verbatim overlap with upcoming edits (file paths, identifiers, JSON tool schemas, Surrounding code). `SuffixDrafter` (`ngram-ast-draft.coax`) maintains a bounded rolling suffix index over the active context and tool definitions, proposing zero-FLOP continuation chains up to $B = 128$ tokens whenever an exact $n$-gram anchor hits.

Because optimal draft depth $K$ and verification tree width $B$ shift dramatically across phases (high acceptance $\alpha \approx 0.85$ during structured JSON/code edits vs. low acceptance $\alpha \approx 0.15$ during high-entropy `<think>` exploration), Psionic's `#authority` 2D controller (`spec-k2d.coax` / `spec-control.coax`) maximizes committed tokens per millisecond online:

```jai
// Illustrative 2D speculation controller (modeled on psionic/lib/qwen4/spec-k2d.coax)
SpecRegime :: enum u8 { off; suffix_fast; dflash_narrow; dflash_wide; }

Spec2DChoice :: struct {
    regime: SpecRegime;
    draft_len: int;     // K in {0, 4, 8, 16}
    verify_budget: int; // B in {1, 8, 16, 32}
}

choose_spec_2d :: (ema_accept_q10: int, suffix_match_len: int, active_slots: int) -> Spec2DChoice {
    // Under multi-slot batch pressure, disable speculation to preserve MoE HBM bandwidth.
    if active_slots >= 4 {
        return Spec2DChoice.{ regime = SpecRegime.off, draft_len = 0, verify_budget = 1 };
    }
    if suffix_match_len >= 6 {
        return Spec2DChoice.{ regime = SpecRegime.suffix_fast, draft_len = 16, verify_budget = 16 };
    }
    if ema_accept_q10 < 220 { // < 21.5% acceptance: speculation loses to T=1
        return Spec2DChoice.{ regime = SpecRegime.off, draft_len = 0, verify_budget = 1 };
    }
    if ema_accept_q10 >= 600 {
        return Spec2DChoice.{ regime = SpecRegime.dflash_wide, draft_len = 16, verify_budget = 16 };
    }
    return Spec2DChoice.{ regime = SpecRegime.dflash_narrow, draft_len = 8, verify_budget = 8 };
}
```

###Lossless Verification Invariants
1. **Greedy (`temp == 0`) bit-identity:** For every step, `tokens(T=1) == tokens(DFlash-2, B=16)` across `400+` token trajectories, verified under strict `Q1.31` fixed-point or deterministic Philox counter RNGs (`PBD-02`) with deterministic all-masked EOS fallback.
2. **Sampled (`temp > 0`) exactness:** Sequential residual rejection sampling $p_{\text{res}}(v) = \max(0, p_{\text{tgt}}(v) - p_{\text{draft}}(v)) / Z$ guarantees the exact target distribution over the full vocabulary $V$ even when $p_{\text{draft}}$ has support restricted to $V_d \subset V$ ($p_{\text{draft}}(v) = 0$ for $v \notin V_d$).

---

## 5. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Exact distribution equivalence (total variation $= 0$ within binary64 precision) of residual rejection sampling when $V_d = 3 < V = 6$ by exhaustive probability-tree enumeration.
2. Bit-identical greedy rollout between `T = 1` and simulated `B = 8` parallel block drafting with planted mid-block rejections and state rollback.
3. Deliberate refusal of non-injective or out-of-range `dvocab_to_full` tables before device execution.
