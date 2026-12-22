# 287. Downstream benchmark predictability and pretraining vs. test-time compute

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md) into
> the two-stage cross-entropy-to-accuracy bridge that predicts downstream
> benchmark scores before a large run finishes, task-family BPB calibration,
> Pareto frontier fitting across model families, and joint compute-optimal
> allocation between pretraining FLOPs ($N, D$) and test-time compute
> (Best-of-$N$, verifier-guided search, and chain-of-thought token scaling).
> No multi-model frontier evaluation campaign is qualified here.

Leadership and researchers do not buy pretraining cross-entropy for its own
sake — they care about **coding pass rates, mathematical reasoning, tool use,
and scientific accuracy**. Early scaling literature claimed downstream tasks
exhibited unpredictable "discontinuous emergence." Careful measurement proves
that apparent discontinuities are mostly artifacts of **nonlinear exact-match
scoring** applied to smooth underlying log-likelihood curves.

## 1. The two-stage BPB → accuracy predictability bridge

Rather than regressing noisy binary `0/1` benchmark accuracy directly against
training FLOPs $C$, split prediction into two clean, smooth stages:

1. **Stage 1 — Task-family BPB power law ($C \to L_{\text{task}}$):**
   For each target capability family $f$ (e.g. *Python algorithms*, *competition
   math*, *systems debugging*, *multi-hop factual QA*), evaluate validation
   **bits-per-byte** $L_f(C)$ strictly on the *ground-truth solution/answer
   tokens* conditioned on the prompt. Unlike binary accuracy, $L_f(C)$ decreases
   smoothly from the very smallest proxy models (`10M` → `300M` → `3B`) as a
   clean shifted power law:
   $$L_f(C) = E_f + A_f C^{-\gamma_f}$$
2. **Stage 2 — Monotone sigmoid link ($L_{\text{task}} \to \text{Acc}_f$):**
   Suppose a benchmark requires getting $m$ sequential reasoning or syntax
   decisions right in a row (each with average log-probability $-L_f$). Exact
   match probability scales as $\exp(-m L_f)$ — which stays near random chance
   $c_0$ while $m L_f \gg 1$, then shoots upward steeply once $L_f$ crosses the
   critical threshold $L_{0,f} \approx 1 / m$! Model this exact transition with
   a 3-parameter calibrated logistic/sigmoid curve fitted across small-to-medium
   open checkpoints:
   $$\widehat{\text{Acc}}_f(L_f) = c_{0,f} + \frac{1 - c_{0,f}}{1 + \exp\!\left(k_f (L_f - L_{0,f})\right)}$$

**Operational payoff:** Before launching a multi-million-dollar `70B` run, a
small ladder (`100M`, `300M`, `1B`, `3B`) fits Stage 1 (`C → L_f`) while
existing open checkpoints fit Stage 2 (`L_f → Acc_f`), forecasting target
benchmark scores within `±2–4` percentage points *before burning step 1*!

## 2. Cross-family Pareto frontier fitting (loss-per-FLOP & accuracy-per-dollar)

When comparing heterogeneous architectures (dense Transformer vs. Gated DeltaNet
hybrid vs. fine-grained MoE vs. Engram-augmented MoE), raw parameter count $N$
is meaningless. Compare every candidate strictly on **two orthogonal Pareto
frontiers**:

1. **Training Compute Frontier (`BPB` vs. total training FLOPs $C$):** Fit the
   lower convex hull of `(log C, BPB)` across architectures. Express any new
   method (e.g. Muon + MLA + Engram) as its **effective compute multiplier**
   $M_{\text{eff}} = C_{\text{baseline}}(L) / C_{\text{candidate}}(L)$ — e.g.
   *"achieves the same held-out code BPB at `2.4x` less training compute"*.
2. **Serving Economics Frontier (`Accuracy` vs. `$ / 1M` decode tokens at fixed
   latency SLA):** Account explicitly for active parameters $N_{\text{act}}$,
   KV-cache bytes/token (where MLA and SSM hybrids win `5x–20x`), quantization
   precision (`NVFP4`/`INT4`), and native MTP/DFlash speculative acceptance
   length $\tau$!

```jai
ParetoPoint :: struct {
    family_id:          u32;
    train_flops:        f64;
    active_params:      u64;
    total_params:       u64;
    kv_bytes_per_tok:   u32;
    heldout_bpb:        f64;
    downstream_acc:     f64;
    serve_usd_per_mtok: f64;
    p95_ttft_ms:        f32;
}
```

## 3. Joint compute-optimal allocation: pretraining vs. test-time compute

Traditional scaling laws assume `1` greedy generation per query. With
verifiable domains (math, code, formal proofs, tool-use sandboxes), **test-time
compute** $C_{\text{test}}$ becomes a first-class scaling axis alongside
pretraining FLOPs $C_{\text{train}}$:

- **Parallel test-time scaling (`pass@k` / Best-of-$N$ / majority vote):**
  Given per-attempt success rate $p(N, D)$ and a verifier (exact compiler/unit
  tests or a learned PRM), probability of solving a problem within $K$ samples
  is $1 - (1 - p)^K$ (saturating below `1.0` when problem difficulty exceeds
  base coverage; modeled via beta-binomial heterogeneity across prompts).
- **Sequential test-time scaling (long Chain-of-Thought / iterative refinement):**
  Letting the model spend $T_{\text{think}}$ reasoning tokens (or $R$ looped
  recurrent passes, [chapter 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md))
  follows a log-linear accuracy gain $\text{Acc}(T_{\text{think}}) \approx a + b \log T_{\text{think}}$
  up to the model's context/verification ceiling.
- **Joint optimization theorem (when small + search beats giant + greedy):**
  For a fixed total serving budget per query $B_{\text{query}} = 2 N_{\text{act}} T_{\text{out}} K$
  and verifiable tasks of moderate difficulty, a **`5x–14x` smaller model**
  spending its saved FLOPs on verifier-guided search / multi-step CoT frequently
  beats a monolithic giant model running `K = 1` greedy decode! Conversely, on
  **hard out-of-distribution problems** where the small model's base pass rate
  $p \to 0$, parallel sampling cannot amplify zero — **pretraining capacity
  ($N, D$) remains irreplaceable** for expanding the solvable support!

## 4. Decision matrix for budget splits

| Task Regime | Verifier Available? | Bottleneck | Optimal Budget Bias |
| :--- | :---: | :--- | :--- |
| Knowledge recall / low-latency chat | No | Parametric capacity + TTFT | Larger $N_{\text{tot}}$ (MoE + Engram), over-trained small $N_{\text{act}}$, `K = 1` |
| Coding / math / formal verification | **Yes (exact)** | Search depth + base support | Medium-large pretrained base (`30B–100B` MoE) + heavy RLVR & test-time search |
| Long-document synthesis (`128k–1M`) | Partial | KV bandwidth & retrieval | Hybrid SSM+MLA base + mid-training long-ctx curriculum |

## 5. Worked emergence calculation & unbiased Chen `pass@k` estimator

**Why smooth BPB looks like "sudden emergence" on exact-match benchmarks:**
Suppose 5-digit multiplication requires predicting $m = 6$ answer digits
correctly in sequence, and a family of models improves per-digit bits-per-token
smoothly by `0.35` bits every `10x` in compute:

| Compute $C$ | Per-digit NLL (nats) | Per-digit prob $e^{-\text{NLL}}$ | Exact 6-digit accuracy $e^{-6 \cdot \text{NLL}}$ | Naive conclusion vs. reality |
| :---: | :---: | :---: | :---: | :--- |
| $10^{19}$ | `1.20` | `30.1%` | **`0.07%`** | Looks "completely flat at zero" |
| $10^{20}$ | `0.95` | `38.7%` | **`0.33%`** | Still looks "zero" on a 200-item test! |
| $10^{21}$ | `0.70` | `49.7%` | **`1.50%`** | Faint stirrings |
| $10^{22}$ | `0.45` | `63.8%` | **`6.72%`** | "Inflection point!" |
| $10^{23}$ | `0.20` | `81.9%` | **`30.12%`** | "Sudden emergent jump!" |
| $10^{24}$ | `0.08` | `92.3%` | **`61.88%`** | Smooth exponential of linear NLL all along! |

Measuring continuous solution NLL/BPB sees the exact `-0.25` nat/decade slope
already at $10^{19}$–$10^{20}$ FLOPs — 4 orders of magnitude before exact match
visibly moves!

**Unbiased `pass@k` estimator in Coax (never compute $1 - (1 - c/n)^k$!):**
Given $n \ge k$ independent rollout samples on a problem of which $c$ pass the
verifier, the plug-in estimate $1 - (1 - c/n)^k$ has severe positive finite-sample
bias. Use the exact unbiased hypergeometric estimator
$1 - \binom{n - c}{k} / \binom{n}{k}$ computed in overflow-free product form:

```jai
pass_at_k_unbiased :: (n: int, c: int, k: int) -> f64 {
    if n < k || k <= 0 || c < 0 || c > n { return 0.0; }
    if n - c < k { return 1.0; }
    prod: f64 = 1.0;
    for i: 0..<k {
        prod *= f64(n - c - i) / f64(n - i);
    }
    return 1.0 - prod;
}
```

## Acceptance checks and independent evidence

- **Two-stage prediction error:** Fitting Stage 1 (`C → L_f`) on `10M–300M`
  checkpoints and Stage 2 (`L_f → Acc`) on held-out calibration points predicts
  empirical accuracy of a `10x` larger held-out checkpoint within `RMSE <= 0.03`.
- **Compute-multiplier consistency:** Effective compute multiplier $M_{\text{eff}}$
  computed from iso-BPB horizontal shift matches direct matched-FLOP vertical
  BPB gain converted via the local power-law slope within `±10%`.
- **Pretrain vs. test-time trade-off verification:** On a verifiable coding
  suite, plotting `Accuracy` vs. total inference FLOPs across `(small + Best-of-K)`
  vs. `(large + greedy)` empirically identifies the exact difficulty crossover
  where base-model scaling beats parallel sampling.
