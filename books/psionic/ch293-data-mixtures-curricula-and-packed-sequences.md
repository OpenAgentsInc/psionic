# 293. Data mixtures, curricula and packed sequences

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> pretraining data-mixing, curriculum, and sequence-packing contracts:
> automated domain mixture optimization (DoReMi / RegMix), mid-training and
> cooldown annealing mixtures, synthetic rephrasing and textbook generation,
> Fill-in-the-Middle (FIM) packing, cross-document boundary attention masking,
> progressive context-length curricula, multi-epoch repetition, repository-level
> code packing, math/reasoning upsampling, multilingual temperature scheduling,
> continual-pretraining replay buffers, and online active batch selection
> (RHO-LOSS). No multi-trillion-token mixture run is qualified here.

Once [chapter 288](ch288-pretraining-corpora-deduplication-and-filtering.md)
produces clean, deduplicated, decontaminated domain pools, the next major
lever on pretraining loss per FLOP is **what order and proportion** the model
sees those tokens in, and **how documents are packed into fixed-length device
tensors**.

## 1. Automated domain mixture optimization (DoReMi and RegMix)

Setting domain weights $\alpha = (\alpha_1, \dots, \alpha_K)$ across web
prose, code, math, scientific papers, books, and multilingual pools by gut
feeling wastes 15–30% of pretraining compute. Two principled proxy methods
solve for $\alpha^*$ using small models before committing to the target run:

1. **DoReMi (Domain Reweighting with Minimax Optimization):**
   Train a small reference model $\theta_{\text{ref}}$ on a uniform or baseline
   mixture, then train a same-sized proxy model $\theta_{\text{proxy}}$ with
   group-DRO updates on domain weights $\alpha^{(t)}$. At step $t$, compute
   excess per-domain cross-entropy loss
   $\ell_k^{\text{excess}} = \max(0, \mathcal{L}_k(\theta_{\text{proxy}}) - \mathcal{L}_k(\theta_{\text{ref}}))$
   and update $\alpha_k^{(t+1)} \propto \alpha_k^{(t)} \exp(\eta_\alpha \ell_k^{\text{excess}})$
   with a minimum smoothing floor $c / K$. Average $\alpha^{(t)}$ over training
   to obtain the production mixture weights.
2. **RegMix (Regression-based Mixture Prediction):**
   Sample $M$ candidate simplex mixtures (e.g. $M = 256$–$512$ Dirichlet draws)
   and train tiny proxy models (e.g. 1M–30M parameters) for a fixed token
   budget on each mixture. Fit a gradient-boosted tree or quadratic surrogate
   mapping $\alpha \mapsto \mathcal{L}_{\text{val}}(\alpha)$ on held-out
   reference validation suites, then optimize $\alpha^*$ under the surrogate
   subject to token-availability and epoch-cap constraints.

```jai
DomainMixSpec :: struct {
    domain_count:      u16;
    weights_bps:       [64]u16;   // must sum to 10000
    max_epochs_x100:   [64]u16;   // e.g. 400 = 4.00 epochs cap
    stage_start_tok:   u64;
    stage_end_tok:     u64;
    proxy_digest:      [32]u8;    // pins the DoReMi/RegMix run that justified weights
}
```

## 2. Mid-training, cooldown annealing and math/reasoning upsampling

Optimal pretraining is **not stationary**. Early training benefits from broad
lexical and factual diversity; late training — especially during the final
learning-rate decay (WSD cooldown in [chapter 304](ch304-optimizers-hyperparameter-transfer-and-lr-schedules.md)) —
responds dramatically to sharp quality and capability concentration:

- **Stage 1 (Broad pretraining, ~80–85% of tokens):** Balanced high-volume web,
  code, books, multilingual, and STEM pools under the DoReMi/RegMix weights,
  respecting multi-epoch caps.
- **Stage 2 (Mid-training & long-context extension, ~10–15% of tokens):**
  Increase long documents (books, full code repositories, academic papers),
  upsample math and step-by-step reasoning traces (`3x–8x` relative to Stage 1),
  and introduce structured instruction/tool-trace pretraining mixtures while
  extending sequence length.
- **Stage 3 (Cooldown / annealing, final ~2–5% of tokens):** Concentrate
  heavily on top-decile classifier-scored prose, curated textbooks, verified
  math/code derivations, and synthetic rephrasings while decaying the learning
  rate linearly or via `1 - sqrt(t)` to near zero. Always keep a **stability
  anchor** (15–30% Stage 1 distribution) so narrow cooldown does not collapse
  general calibration or trigger catastrophic forgetting.

## 3. Synthetic web rephrasing and textbook corpus generation

High-quality human tokens are finite. Controlled synthetic augmentation
expands effective unique token supply when bounded against model collapse
([chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md)):

- **Grounded web rephrasing (WRAP / Nemotron-style):** Condition an open
  generator on a real cleaned source document with diverse style prompts
  (*encyclopedic summary*, *textbook explanation*, *worked Q&A*, *code
  walkthrough*). Because every output is grounded in real source facts,
  hallucination drift is far lower than ungrounded synthesis.
- **Verification-filtered STEM & code synthesis:** For math and programming
  problems, retain synthetic derivations only when an external symbolic
  checker, compiler, or unit-test runner verifies the final answer.
- **Provenance tagging:** Every synthetic shard carries `origin = SYNTHETIC`
  and its generator model digest so recursive multi-generation training loops
  can enforce a hard cap on synthetic fraction.

## 4. Multi-epoch repetition, multilingual temperature and continual replay

- **Multi-epoch repetition & decay schedules:** Repeating a high-quality token
  up to ~4 epochs yields near-fresh utility, after which marginal value decays
  exponentially ([chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md)).
  Track per-document epoch counters deterministically; never repeat a low-tier
  web bucket when high-tier STEM/code pools still have unused epoch budget,
  and decay repeated-bucket sampling weights smoothly across epochs.
- **Multilingual temperature sampling:** Given raw language sizes $n_l$ with
  empirical proportions $p_l = n_l / \sum_j n_j$, sample language $l$ with
  temperature-smoothed probability:

  $$q_l(\tau) = \frac{p_l^{1/\tau}}{\sum_j p_j^{1/\tau}}, \qquad \tau \in [1.0, 3.0]$$

  Values near $\tau = 1$ maximize high-resource English performance; values
  around $\tau \approx 1.5$–$2.0$ lift low-resource languages while bounding
  overfitting on small pools via explicit per-language epoch ceilings.
- **Continual pretraining replay buffers:** When adapting a pretrained
  checkpoint to a new domain (fresh codebases, post-cutoff news, domain
  manuals), mix **10–25% stratified replay tokens** sampled from the original
  pretraining stages (preserving exact Stage 1–3 proportions) alongside a
  re-warmed, lower-peak learning-rate schedule.

## 5. Fill-in-the-Middle (FIM) and repository-level code packing

Standard left-to-right causal pretraining teaches suffix completion but leaves
infilling weak. Two code-specific packing transforms close the gap at zero
extra parameter cost:

1. **Fill-in-the-Middle (FIM) packing:** With probability $p_{\text{FIM}}$
   (typically `0.5` on code documents during pretraining, `0.8` during
   mid-training), split a document at character or line boundaries into
   `(prefix, middle, suffix)` and serialize in both PSM
   (`<fim_prefix> prefix <fim_suffix> suffix <fim_middle> middle <eos>`) and
   SPM (`<fim_prefix> <fim_suffix> suffix <fim_middle> prefix middle <eos>`)
   formats. Never split mid-UTF-8-codepoint or inside a multi-byte escape.
2. **Repository-level dependency-sorted packing:** Rather than shuffling files
   independently across a repo, parse import/include graphs (`#load`, `import`,
   `#include`) and topologically sort files within each repository (breaking
   cycles deterministically by path), concatenating file-path headers
   (`<repo> <file path="..."> ...`) up to the context window. Models learn
   cross-file API signatures, type definitions, and call-site consistency
   natively.

## 6. Cross-document boundary attention masking and context curricula

Packing multiple short documents into one `8,192`- or `65,536`-token training
sequence eliminates padding waste (approaching 99.5% token utilization) via
first-fit-decreasing or best-fit bin packing, **but naive concatenation creates
spurious cross-document attention** where tokens in document $B$ attend to
unrelated keys in document $A$:

- **Intra-document causal masking (document-boundary masking):** Emit a
  per-sequence `doc_id[t]` array (or cumulative `cu_seqlens` offsets for
  FlashAttention varlen kernels) alongside packed token IDs. Mask attention
  entry $(i, j)$ unless $j \le i$ **and** `doc_id[i] == doc_id[j]`. Reset
  positional indices (`pos[t] = t - doc_start[t]`) at every document boundary
  so RoPE phases match single-document inference exactly.
- **Progressive context-length curriculum (`4k → 32k → 128k → 1M`):**
  Training at `128k` from step 0 wastes quadratic attention FLOPs while the
  model is still learning local grammar and factual associations. Keep
  **tokens per global batch constant** while stepping sequence length up in
  stages (e.g. `4,096` for Stage 1, `32,768` and `131,072` in mid-training,
  `262,144`–`1,048,576` in long-context extension), simultaneously scaling the
  RoPE base frequency $\theta_{\text{base}}$ (ABF / YaRN in
  [chapter 298](ch298-attention-variants-ssm-hybrids-and-long-context.md)) and
  shifting document length sampling toward genuinely long documents rather than
  merely packing more short ones.

## 7. Online active batch selection (RHO-LOSS and Matryoshka selection)

Even within a clean domain pool, individual tokens and batches vary enormously
in learning signal — some are already memorized, others are irreducible noise
(random UUIDs, unguessable hashes). Online data selection extends
[chapter 108](ch108-choose-the-next-example-to-learn-from.md) to pretraining:

- **RHO-LOSS (Reducible Holdout Loss Selection):** Maintain a frozen small
  irreducible-loss reference model $\theta_{\text{irr}}$ trained on a held-out
  reference split. For each candidate example $x$ in an over-sampled macro-batch
  (e.g. `4x` target batch size), score:

  $$\text{RHO}(x) = \mathcal{L}(x; \theta_t) - \mathcal{L}(x; \theta_{\text{irr}})$$

  High current loss *minus* high irreducible loss isolates tokens that are
  **learnable yet not yet learned**, automatically rejecting both already-mastered
  boilerplate and unlearnable noise. Select the top-$B$ examples (or top-scoring
  tokens via token-level loss masking) for the backward pass, amortizing the
  forward-only scoring cost via small-proxy or low-precision forward passes.

## Acceptance checks and independent evidence

- **Packing & boundary isolation:** On a synthetic packed batch with 4
  concatenated documents, changing arbitrary tokens in document 1 produces
  `0.0` (exact bit-for-bit) change in logits and parameter gradients for
  documents 2–4 under intra-document attention masking and per-document RoPE
  position reset.
- **FIM & repo-graph determinism:** Re-running FIM transformation and
  topological repository packing on a pinned multi-file fixture yields
  identical token streams and SHA-256 shard digests across repeated runs;
  cyclic imports terminate deterministically without hanging.
- **Mixture & curriculum accounting:** Cumulative per-domain token counts match
  `DomainMixSpec` within `±0.1%` over 10,000 steps, never exceed
  `max_epochs_x100`, and resume bit-for-bit across mid-training stage
  boundaries and sequence-length transitions.
- **RHO-LOSS sanity test:** On a synthetic mixture containing 25% random-byte
  noise, 25% trivial repeats, and 50% learnable structured text, RHO-LOSS
  selection concentrates $\ge 85\%$ of backward updates onto the learnable
  slice and reaches target validation loss in fewer backward FLOPs than uniform
  sampling.
