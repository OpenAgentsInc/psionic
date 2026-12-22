# 323. Pretraining evaluation, interpretability and automated ML research

> **Status: unimplemented — design draft.** This chapter completes Psionic's
> pretraining loop with measurement, diagnostic transparency, serving co-design,
> and closed-loop experimentation: pretraining validation-loss and bits-per-byte
> (BPB) harnesses, statistical benchmark contamination detection, Sparse
> Autoencoders (SAEs) and mechanistic circuit tracing across checkpoints,
> capability elicitation, speculative draft-model co-training (Medusa / EAGLE /
> DFlash) and KV-cache eviction/quantization co-design, autonomous ML research
> agents, autonomous GPU kernel evolutionary search, synthetic benchmark
> generation, reward-hacking audits, and weak-to-strong generalization. No new
> multi-checkpoint SAE or autonomous frontier research loop is qualified here.

Training a model without continuous, leak-free measurement is flying blind.
This final chapter binds [chapters 285–315](ch315-five-dimensional-parallelism-and-training-kernels.md)
together into a **closed scientific loop**: tokenizer-independent loss
measurement, contamination forensics, internal feature diagnostics, serving-aware
co-training, and verifier-gated autonomous experimentation.

## 1. Pretraining validation loss, bits-per-byte (BPB) and contamination audits

Raw cross-entropy per token $\mathcal{L}_{\text{tok}}$ **cannot compare models
with different tokenizers**: a coarser vocabulary inflates per-token loss even
when predicting raw text better! Every Psionic pretraining evaluation harness
reports **bits-per-byte (BPB)** on fixed, decontaminated validation suites
(code, math, Wikipedia, scientific papers, multilingual prose, long-context
books):

$$\text{BPB} = \frac{1}{\ln 2} \cdot \frac{\sum_{t=1}^{T_{\text{tok}}} \mathcal{L}_{\text{CE}}(x_t \mid x_{<t})}{B_{\text{utf8}}}$$

Because $B_{\text{utf8}}$ is fixed strictly by the raw byte stream, BPB is
**100% invariant to tokenizer algorithm, vocabulary size $V$, SuperBPE merges,
and byte-latent patching** ([chapter 297](ch297-modern-tokenizers-superwords-and-ngram-embeddings.md)).

**Statistical benchmark contamination detection:** Even after corpus scrubbing
([chapter 288](ch288-pretraining-corpora-deduplication-and-filtering.md)),
audit trained checkpoints directly using three complementary tests:
1. **Exchangeability / permutation test:** Measure log-likelihood gap between
   the canonical benchmark item order and randomly permuted multiple-choice
   options or benchmark-row orders (memorized test files exhibit anomalous
   order-sensitive perplexity drops).
2. **Min-K%++ / verbatim prefix completion:** Test whether the model completes
   held-out problem statements verbatim at unusually high probability on rare
   low-probability tokens compared to fresh post-cutoff equivalents.
3. **Rolling post-cutoff canary suites:** Maintain live, newly authored
   coding/math evaluation splits generated *after* the corpus freeze timestamp so
   memorization is physically impossible.

## 2. Mechanistic interpretability: SAEs and circuit tracing over training

Extending [chapter 119](ch119-change-an-activation-change-the-answer.md) and
[chapter 283](ch283-exact-cores-and-weight-space-surgery-on-olmicro.md),
interpretability during pretraining moves from post-hoc forensics to **live
developmental diagnostics**:

- **Sparse Autoencoders (SAEs) & Transcoders:** Train TopK or JumpReLU SAEs
  ($z = \text{TopK}(W_{\text{enc}}(h - b_{\text{pre}}))$, $\hat{h} = W_{\text{dec}} z + b_{\text{pre}}$)
  on residual-stream and MLP activations across periodic pretraining
  checkpoints, tracking dead-feature fraction, reconstruction $L_0$/CE-recovered
  Pareto curves, and feature splitting as width and tokens grow.
- **Cross-checkpoint circuit tracing:** Measure emergence of induction heads,
  copy/retrieval circuits, and arithmetic carry circuits via causal activation
  patching ([chapter 119](ch119-change-an-activation-change-the-answer.md))
  with mandatory control patches — detecting representation collapse or
  shortcut memorization hundreds of billions of tokens before final evals.

## 3. Serving co-design: speculative draft co-training and KV-cache compression

Pretraining choices lock in serving latency for the lifetime of a model family.
Co-design two high-payoff serving primitives directly alongside pretraining:

1. **Speculative draft-model co-training (Medusa, EAGLE-3, DFlash):**
   - **Medusa:** Attach parallel multi-step heads directly to final hidden
     states (tree-attention verification; simple, weaker inter-step coherence).
   - **EAGLE / EAGLE-3:** Feed fused multi-layer hidden states *plus* the
     shifted next-token embedding into a lightweight autoregressive 1-layer
     draft Transformer trained via feature-alignment + KL-distillation loss on
     the base model's outputs.
   - **DFlash (block-diffusion drafter):** Train a lightweight parallel
     block-diffusion draft head conditioned on target KV features to propose
     $K = 8$–$16$ draft tokens in a **single forward pass** rather than $K$
     sequential draft steps, verified losslessly by the target model
     ([chapter 75](ch075-let-the-small-model-guess.md),
     [chapter 102](ch102-verify-drafts-by-expected-gain.md)).
2. **KV-cache quantization & eviction co-design:** Measure sensitivity of
   pretraining checkpoints to asymmetric per-channel/per-token `INT4`/`FP8` KV
   quantization and sink-preserving dynamic eviction (`H2O`, `SnapKV`,
   sliding-window + attention sinks) during mid-training so serving compression
   stays lossless instead of breaking long-context retrieval.

## 4. Capability elicitation, synthetic evals, reward hacking and weak-to-strong oversight

- **Capability elicitation & scaffolding:** Raw zero-shot accuracy drastically
  underestimates base-model capabilities. Evaluate checkpoints with standardized
  few-shot prompts, tool-use harnesses, pass@k sampling curves, and controlled
  inference-time compute budgets so apples-to-apples progress is never confused
  with prompt-engineering luck.
- **Synthetic evaluation benchmark generation & difficulty calibration:**
  Generate parameterized, procedurally verified math/algorithmic/compiler eval
  suites with graded Item Response Theory (IRT) difficulty curves — preventing
  ceiling saturation as models improve.
- **Reward-hacking & specification-gaming audits:** Whenever optimizing against
  learned reward models or synthetic verifiers, monitor KL divergence against
  the reference base policy, hold out an **unseen gold verifier** never exposed
  to the RL loop, and run adversarial unit-test / grader-exploit probes to catch
  Goodhart divergence immediately.
- **Weak-to-strong generalization:** Measure how much of a strong pretrained
  student's ceiling capability is recovered when supervised solely by noisy
  labels from a weaker teacher (using auxiliary confidence losses or
  bootstrapped intermediate teachers), tracking scalable oversight margins as
  model scale climbs.

## 5. Verifier-gated autonomous ML research and GPU kernel search

Extending [chapter 248](ch248-is-the-loop-improving.md) and
[chapter 249](ch249-an-agent-optimizes-a-psionic-kernel.md), autonomous
experimentation accelerates pretraining R&D **only when bound to hard
roofline, parity, and anti-overfitting gates**:

```jai
AutoExperimentProposal :: struct {
    proposal_id:        u64;
    parent_commit:      [20]u8;
    hypothesis_kind:    enum u8 { ARCH; OPTIM; DATA_MIX; KERNEL; SCHEDULE; };
    budget_flops:       f64;
    baseline_bpb:       f64;
    candidate_bpb:      f64;
    control_recheck_bpb: f64;   // interleaved ctl -> cand -> ctl thermal/drift guard
    numerical_ulp_max:  f32;    // kernel proposals must pass exact parity first
    promoted:           bool;
}
```

1. **Autonomous ML research loop (hyperparameters, schedules, architectures):**
   Restrict each agent iteration to a single falsifiable hypothesis on a fixed
   proxy compute budget (e.g. `1e18` FLOPs), scored strictly on a **frozen
   held-out BPB + downstream suite** with mandatory multi-seed confirmation and
   an append-only negative-result ledger so dead ends are never re-tested.
2. **Autonomous GPU kernel evolutionary search:** Evolve tiled Triton/CUDA/Metal
   kernels (FlashAttention variants, fused RMSNorm+SwiGLU, FP4/FP8 quantized
   GEMMs, `AllToAll` MoE dispatch) under a **4-level lossless verification
   gate** (scalar oracle parity → full-shape random parity → edge-case/NaN/mask
   parity → interleaved `ctl → cand → ctl` wall-clock benchmark against hardware
   roofline ceilings), rejecting any kernel that trades accuracy for speed.

## Acceptance checks and independent evidence

- **BPB tokenizer invariance:** Scoring the exact same held-out UTF-8 corpus
  with two models trained on `32k` BPE vs. `128k` SuperBPE produces comparable
  BPB numbers bounded by raw byte entropy, verified against an independent
  Python reference evaluator to `< 1e-6`.
- **Contamination & SAE diagnostics:** Exchangeability permutation test detects
  a deliberately duplicated 200-item benchmark injected into a toy pretraining
  run at $p < 10^{-4}$; TopK SAE recovers `>= 90%` of clean cross-entropy at
  `L0 <= 64` with `< 5%` dead features.
- **Speculative drafter exactness:** EAGLE/DFlash block-draft decoding matches
  greedy target-model token IDs 100% identically while delivering verified
  mean accepted length $\tau \ge 2.5$ tokens per target forward pass.
- **Autonomous loop promotion gate:** An evolutionary kernel/hyperparameter
  search loop rejects `100%` of planted parity-breaking or noisy single-run
  false improvements under interleaved `ctl → cand → ctl` confirmation and
  records every trial in an immutable experiment ledger.
