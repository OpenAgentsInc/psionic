# 310. BPB harnesses, SAE circuits, speculative drafters and autonomous ML R&D

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 294](ch294-pretraining-evaluation-interpretability-and-automated-rd.md)
> into exact tokenizer-invariant bits-per-byte (BPB) evaluation harnesses,
> permutation/Min-K%++ contamination forensics, TopK and JumpReLU Sparse
> Autoencoder (SAE) training and cross-checkpoint circuit tracing, Medusa /
> EAGLE-3 / DFlash speculative drafter co-training and KV-cache compression
> co-design, IRT-calibrated procedural benchmarks, reward-hacking and
> weak-to-strong oversight audits, and roofline-gated autonomous ML and GPU
> kernel evolutionary research loops. No live multi-agent autonomous frontier
> campaign is qualified here.

The final link in an open frontier pretraining stack is turning every training
checkpoint into **falsifiable diagnostics, faster serving artifacts, and
verified next-generation improvements** — closing the research loop without
falling prey to benchmark overfitting, silent contamination, or noisy single-run
illusion.

## 1. Tokenizer-invariant BPB harness and live contamination forensics

Every pretraining checkpoint (every `10B–50B` tokens) runs a frozen,
deterministic evaluation suite reporting **bits-per-byte (BPB)** across 8
orthogonal validation buckets (*web-prose*, *code-algorithms*, *code-systems*,
*math-proofs*, *scientific-papers*, *multilingual-parallel*, *long-context-64k*,
and *post-cutoff-canaries*):

$$\text{BPB}(\mathcal{D}) = \frac{\sum_{x \in \mathcal{D}} \sum_{t=1}^{T(x)} \left(-\log_2 p_\theta(x_t \mid x_{<t})\right)}{\sum_{x \in \mathcal{D}} \text{bytes}_{\text{utf8}}(x)}$$

*(Implementation invariant: count every UTF-8 byte of every scored document
exactly once, handle BOS/EOS boundary probability cleanly, and verify on a
trivial uniform byte baseline that $\text{BPB} = 8.000000$!)*

Pair BPB with automated **post-hoc contamination auditing**
([chapter 296](ch296-quality-classifiers-perplexity-filtering-and-decontamination.md)):
run option-order exchangeability permutation tests ($p < 0.01$ flags leakage)
and track the BPB gap between historical benchmarks and freshly authored
post-cutoff canaries at every checkpoint.

## 2. Sparse Autoencoders (SAEs) and developmental circuit tracing

Training **Sparse Autoencoders** across a ladder of pretraining checkpoints
turns black-box weights into interpretable developmental telemetry:

1. **TopK & JumpReLU SAE formulations:** Given residual or MLP activation
   $h \in \mathbb{R}^d$ with expansion factor $F \in \{16, 32, 64\}$
   ($M = F \cdot d$ dictionary features) and unit-norm decoder columns
   $\|W_{\text{dec}, j}\|_2 = 1$:
   - **TopK SAE:** $z = \text{TopK}(W_{\text{enc}}(h - b_{\text{pre}}),\; k)$
     — directly fixes exact sparsity $L_0 = k$ without L1 shrinkage bias! Add a
     tiny auxiliary dead-latent loss ($\mathcal{L}_{\text{aux}} = \|e - \hat{e}_{\text{top-}k_{\text{aux}}}\|_2^2$)
     recycling latents inactive for `> 10M` tokens so dead-feature fraction
     stays `< 2%`.
   - **JumpReLU SAE:** $z = \text{ReLU}(W_{\text{enc}}(h - b_{\text{pre}})) \odot \mathbf{1}[W_{\text{enc}}(h - b_{\text{pre}}) > \theta]$
     with learnable per-feature thresholds $\theta$ trained via straight-through
     KDE gradients, allowing dynamic per-token $L_0$ (simple tokens activate
     fewer features than dense code/math tokens!).
2. **Developmental circuit tracing:** Across checkpoints $t_1 < t_2 < \dots < t_m$,
   run causal activation patching ([chapter 119](ch119-change-an-activation-change-the-answer.md))
   with paired control patches to detect the exact token step where induction
   heads, long-range retrieval heads, syntactic bracket-matching circuits, and
   multi-digit carry circuits crystallize — catching stalled emergence early!

## 3. Serving co-design: EAGLE-3, DFlash block drafters and KV quantization

1. **EAGLE-3 (multi-layer feature-fusion autoregressive drafter):**
   Instead of drafting solely from the final hidden layer, fuse low-, mid-, and
   high-layer target hidden states $g_t = W_{\text{fuse}}[h_t^{(\ell_1)} \| h_t^{(\ell_2)} \| h_t^{(\ell_3)}]$
   concatenated with shifted next-token embedding $E[x_{t+1}]$ into a single
   lightweight Transformer draft layer trained via **training-time test**
   (unrolling $K = 7$ draft steps using the drafter's *own* predicted features
   during training to eliminate train/inference exposure bias!) minimizing KL
   divergence against target logits $p_{\text{target}}$.
2. **DFlash (parallel block-diffusion speculative drafter):**
   Replace $K$ sequential draft forward passes with **one single parallel
   forward pass** of a tiny 5–8 layer bidirectional block-diffusion drafter
   conditioned on the target model's cached prefix KV features! DFlash emits
   $K = 16$ candidate tokens simultaneously, which the target verifies in one
   exact batched forward pass — achieving lossless `3x–6x` wall-clock decode
   speedups with **100% bit-identical greedy / exact rejection-sampled output
   distributions**!
3. **KV-cache quantization & eviction co-design:** Test asymmetric per-channel
   key / per-token value `INT4`/`FP8` quantization and sink-preserving dynamic
   eviction (`H2O`, `SnapKV`) on mid-training checkpoints, adding light KV-noise
   injection if needed so serving at `4-bit` KV stays within `< 0.5%` recall
   loss at `128k` context.

## 4. Capability elicitation, procedural IRT evals, reward hacking and weak-to-strong oversight

- **Standardized capability elicitation:** Report base checkpoints across a
  fixed elicitation ladder (`0-shot` → `5-shot` → `tool/sandbox pass@1` →
  `pass@16`) so real architectural progress is separated cleanly from prompt
  sensitivity.
- **Procedural IRT-calibrated synthetic benchmarks:** Generate fresh parametric
  coding, graph-algorithm, compiler, and symbolic-math problems with calibrated
  Item Response Theory (IRT) difficulty parameters $b_j$ and discrimination
  slopes $a_j$, solving benchmark saturation permanently without hand-labeling
  leakage.
- **Reward-hacking & Goodhart audits:** Whenever RL or synthetic verifiers
  optimize a proxy score $R_{\text{proxy}}$, evaluate on a **strictly hidden
  gold verifier** $R_{\text{gold}}$ plus KL divergence
  $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ and length/format drift alarms
  — halting immediately if $R_{\text{proxy}}$ rises while $R_{\text{gold}}$
  falls!
- **Weak-to-strong generalization:** Measure Performance Gap Recovered
  $\text{PGR} = (\text{Acc}_{\text{w2s}} - \text{Acc}_{\text{weak}}) / (\text{Acc}_{\text{strong}} - \text{Acc}_{\text{weak}})$
  when a stronger pretrained student learns from noisy labels of a weaker
  teacher with auxiliary confidence loss
  $\mathcal{L}_{\text{aux}} = (1 - \alpha)\text{CE}(f_s, f_w) + \alpha \text{CE}(f_s, \hat{f}_s^{\text{hard}})$.

## 5. Verifier-gated autonomous ML research and GPU kernel search loops

Autonomous ML agents and evolutionary kernel optimizers
([chapter 248](ch248-is-the-loop-improving.md),
[chapter 249](ch249-an-agent-optimizes-a-psionic-kernel.md)) fail in two
predictable ways when unguarded: **benchmark overfitting** (hill-climbing noise
on one validation seed) and **numerical cheating** (speeding up a kernel by
silently dropping precision or skipping edge masks). Enforce a strict 4-gate
scientific harness:

1. **Roofline-first hypothesis admission:** Every kernel or architecture
   proposal states its theoretical memory-bandwidth or compute roofline ceiling
   and predicted gain *before* executing.
2. **4-level lossless verification gate (for GPU kernels):**
   - *Level 1:* Exact scalar / binary64 oracle parity on tiny edge-case shapes
     (prime lengths, unaligned tiles, zeros, subnormals, masks).
   - *Level 2:* Full-shape random tensor parity across `max_abs_err`, `rel_err`,
     and `ULP` bounds (`<= 1e-5` FP32 / `<= 1e-2` BF16).
   - *Level 3:* Full backward gradient finite-difference and NaN/Inf refusal check.
   - *Level 4:* **Interleaved `ctl → cand → ctl` wall-clock benchmark** on
     isolated hardware (rejecting thermal-drift or clock-boost illusions whenever
     `ctl_1` and `ctl_2` drift `> 1%`).
3. **Multi-seed proxy promotion + negative-result ledger:** Every pretraining
   architecture/optimizer/data hypothesis must beat baseline across `>= 3`
   independent seeds on a frozen held-out BPB suite (`p < 0.01`), and **every
   failed hypothesis is appended permanently to a negative-result ledger** so
   agents stop re-discovering dead ends!

```jai
ExperimentLedgerEntry :: struct {
    trial_id:           u64;
    hypothesis_sha256:  [32]u8;
    domain_kind:        enum u8 { DATA; TOKENIZER; ARCH; OPTIM; PRECISION; KERNEL; };
    ctl_bpb_mean:       f64;
    cand_bpb_mean:      f64;
    ctl_recheck_ms:     f32;
    cand_ms:            f32;
    parity_max_ulp:     f32;
    seeds_tested:       u8;
    verdict:            enum u8 { PROMOTED; REJECTED_PARITY; REJECTED_NOISE; REJECTED_SLOW; };
}
```

## 6. Exact lossless speculative rejection sampling & TopK SAE Coax routines

Why does speculative decoding (Medusa, EAGLE-3, and Psionic's shipped `DFlash2`
parallel block-diffusion drafter) preserve the **exact mathematical output
distribution** $p(x)$ of the target model even at non-zero sampling temperature
$T > 0$?

Given draft distribution $q(x)$ and target distribution $p(x)$ at a drafted
position where $x_{\text{draft}} \sim q(\cdot)$:
1. Accept $x_{\text{draft}}$ with probability $\min\!\left(1,\; \frac{p(x_{\text{draft}})}{q(x_{\text{draft}})}\right)$.
2. On the first rejected position, sample a replacement token $x'$ strictly from
   the **normalized positive residual distribution** $p_{\text{res}}(x) = \frac{\max(0,\; p(x) - q(x))}{\sum_v \max(0,\; p(v) - q(v))}$!

**One-line exactness proof:** Total probability of emitting any token $x$ is:
$$\Pr(\text{emit } x) = q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) + \left(1 - \sum_v \min(q(v), p(v))\right) \frac{\max(0, p(x) - q(x))}{\sum_v \max(0, p(v) - q(v))} = \min(q(x), p(x)) + \max(0, p(x) - q(x)) = p(x)$$
*(Because $\sum_v (p(v) - \min(q(v), p(v))) = 1 - \sum_v \min(q(v), p(v))$, the
two denominators cancel identically!)*

```jai
// Exact lossless speculative verification step for 1 drafted token x_draft ~ q:
// returns accepted=true if kept, else samples exact replacement from max(0, p - q).
speculative_verify_one :: (
    p: []f32, q: []f32, x_draft: int, u_accept: f32, u_resample: f32, out_tok: *int
) -> bool {
    vocab := p.count;
    qd := q[x_draft];
    pd := p[x_draft];
    if qd > 0.0 && u_accept * qd <= pd {
        <<out_tok = x_draft;
        return true;
    }
    res_sum: f32 = 0.0;
    for v: 0..<vocab {
        diff := p[v] - q[v];
        if diff > 0.0 { res_sum += diff; }
    }
    target_cdf := u_resample * res_sum;
    acc: f32 = 0.0;
    chosen := vocab - 1;
    for v: 0..<vocab {
        diff := p[v] - q[v];
        if diff > 0.0 {
            acc += diff;
            if acc >= target_cdf { chosen = v; break; }
        }
    }
    <<out_tok = chosen;
    return false;
}
```

## Acceptance checks and independent evidence

- **BPB cross-tokenizer invariance:** Uniform random byte predictor scores
  `8.000000 ± 1e-6` BPB under both `32k` BPE and `128k` SuperBPE; independent
  Python oracle matches Coax BPB evaluator to `< 1e-6`.
- **TopK SAE reconstruction & liveness:** On a small trained decoder's mid-layer
  residuals, TopK SAE (`F = 16, k = 32`) recovers `>= 90%` of clean cross-entropy
  with `< 3%` dead features.
- **EAGLE-3 / DFlash exact lossless decoding:** Speculative greedy tokens match
  base-model greedy tokens `100.0%` identically across 500 prompts while
  achieving mean accepted length $\tau \ge 3.0$ tokens per target step.
- **Autonomous loop anti-cheat verification:** Injecting a deliberately
  buggy fast kernel (skipping 1% of mask entries) and a noisy single-seed
  hyperparameter fluke are both `100%` rejected by Level 1–4 parity and
  interleaved `ctl → cand → ctl` multi-seed gates.
