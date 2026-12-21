# 292. Scaling laws, isoFLOP curves and compute allocation

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> quantitative scaling-law fitting and compute-allocation toolkit: Kaplan vs.
> Chinchilla compute-optimal scaling, isoFLOP parabola extrapolation, broken
> neural scaling laws, inference-optimal over-training laws, MoE sparsity and
> granularity scaling laws, data-constrained multi-epoch laws, vocabulary-size
> and precision-aware scaling laws, downstream benchmark predictability,
> optimal LR and critical batch-size ($B_{\text{crit}}$) scaling, proxy-to-target
> transfer, synthetic-data model-collapse bounds, pretraining vs. test-time
> compute trade-offs, long-context scaling laws, and Pareto frontier fitting.
> No multi-million-GPU-hour scaling sweep is qualified here.

A frontier pretraining run commits millions of dollars of compute before seeing
its final validation loss. **Scaling laws** turn pretraining from blind trial
and error into a falsifiable engineering discipline: run cheap, controlled
small-scale sweeps (`10M`–`1B`), fit parametric curves with held-out
extrapolation checks, and predict optimal model size, token count, sparsity,
vocabulary size, precision, learning rate, and batch size at target compute $C$.

## 1. Kaplan vs. Chinchilla and isoFLOP parabola fitting

For dense decoder Transformers, training compute is $C \approx 6 N D$ FLOPs
(parameters $N$, tokens $D$). Validation cross-entropy loss follows the
Chinchilla irreducible-plus-power-law form:

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

Minimizing $L(N, D)$ subject to $6 N D = C$ yields compute-optimal allocations
$N^*(C) \propto C^a$ and $D^*(C) \propto C^b$ where $a = \frac{\beta}{\alpha+\beta}$
and $b = \frac{\alpha}{\alpha+\beta}$. While Kaplan et al. (2020) estimated
$a \approx 0.73, b \approx 0.27$ (using unadjusted cosine horizons and
counting non-embedding params inconsistently), Hoffmann et al. (Chinchilla,
2022) measured roughly symmetric scaling **$a \approx 0.50, b \approx 0.50$**
($D^* \approx 20 N^*$).

**IsoFLOP curve fitting (preferred practical method):**
Rather than fitting $(E, A, B, \alpha, \beta)$ directly on noisy unaligned runs
(which is notoriously ill-conditioned), choose $5$–$7$ fixed compute budgets
$C_1 < C_2 < \dots < C_m$ (e.g. $10^{18}$ to $10^{21}$ FLOPs). At each fixed
$C_i$, train $7$–$9$ models spanning different $(N, D)$ aspect ratios with
$6 N D = C_i$ (using matched WSD cooldowns so every run finishes cleanly!).
Fit a smooth quadratic parabola to $L$ vs. $\log N$ at each $C_i$, extract the
empirical minimum $N^*(C_i)$ and $L^*(C_i)$, then fit linear log-log power laws
to $(C_i, N^*(C_i))$ and $(C_i, D^*(C_i))$ with bootstrap confidence bands.

```jai
IsoFlopPoint :: struct {
    compute_flops: f64;
    active_params: f64;
    total_params:  f64;
    tokens:        f64;
    val_loss:      f64;
    bpb:           f64;    // bits-per-byte for cross-tokenizer comparison
    seed:          u64;
}
```

## 2. Inference-optimal over-training and broken neural scaling laws

- **Inference-optimal over-training (beyond Chinchilla):** Chinchilla minimizes
  *training* FLOPs alone, ignoring serving cost over billions of inference
  tokens $D_{\text{inf}}$. Minimizing total lifecycle cost
  $C_{\text{total}} = 6 N D_{\text{train}} + 2 N D_{\text{inf}}$ shifts the
  optimum sharply toward **smaller models trained on far more tokens** —
  `100x` to `500x` Chinchilla (`2,000–10,000` tokens per parameter, as in
  Olmicro's `2,000` tok/param Stage 1 in [chapter 278](ch278-pretrain-olmicro-from-scratch-to-parity.md)).
  Beyond extreme over-training, quantization degradation increases (capacity
  saturation), creating an explicit **over-training vs. quantization floor**
  trade-off.
- **Broken Neural Scaling Laws (BNSL):** Real curves frequently exhibit
  smoothly connected regimes (initial flat plateau → power-law descent →
  saturation or phase transition) modeled by:

  $$y(x) = a + b x^{-c_0} \prod_{i=1}^k \left(1 + \left(\frac{x}{d_i}\right)^{1/f_i}\right)^{-c_i f_i}$$

  Using BNSL detects slope breaks early instead of naively extrapolating a
  single power law through a data or precision wall.

## 3. Architecture, data, vocabulary and precision scaling laws

Modern pretraining extends $(N, D)$ into a multi-dimensional Pareto frontier:

1. **MoE sparsity & expert-granularity scaling laws:** Parameterize MoE by
   active parameters $N_{\text{act}}$, total parameters $N_{\text{tot}}$,
   active-to-total ratio $\hat{N} = N_{\text{act}} / N_{\text{tot}}$, and
   expert granularity $G = d_{\text{ff,dense}} / d_{\text{ff,expert}}$. Holding
   FLOPs $C \approx 6 N_{\text{act}} D$ fixed, loss improves monotonically with
   higher granularity $G$ and larger $N_{\text{tot}}$ (up to memory/EP
   communication limits), yielding `2x–5x` effective compute multipliers over
   dense models at matched active FLOPs.
2. **Data-constrained multi-epoch scaling laws:** When unique human tokens
   $U$ are bounded and repeated $R_D = D / U$ times, effective fresh token
   count saturates with half-life $R_D^* \approx 15$ epochs:

   $$D' = U + U R_D^* \left(1 - e^{-(D - U)/(U R_D^*)}\right)$$

   Up to ~4 epochs, repeated tokens retain `~90%` of fresh value; past `10`
   epochs, marginal returns collapse unless mitigated by aggressive augmentation
   or regularized dropout.
3. **Vocabulary-size & precision-aware scaling laws:**
   - Optimal vocabulary size grows sub-linearly with compute,
     $V^*(C) \propto C^{\gamma_V}$ ($\gamma_V \approx 0.15$–$0.20$), balancing
     shorter sequences against unembedding FLOPs.
   - **Precision-aware scaling:** Quantizing weights/activations to $P$ bits
     reduces effective parameter count $N_{\text{eff}}(N, P) = N \cdot (1 - e^{-P / \gamma_P})$,
     showing that low-precision training (`FP8`/`FP4`) wins on FLOPs-per-dollar
     for large $N$ up to the point where over-training $D/N$ pushes precision
     degradation above the hardware speedup ratio.
4. **Long-context & synthetic-data model-collapse bounds:**
   - Effective context utilization scales with the fraction of truly long
     coherent documents in mid-training, not merely sequence packing length.
   - **Synthetic-data collapse:** Replacing real data recursively across
     generations collapses tail probability mass unless real human data is
     **accumulated** (mixed alongside synthetic data at fixed floor $\ge 20\%$)
     and synthetic samples are filtered by an external ground-truth verifier
     (compiler/math checker), which shifts effective scaling upward instead of
     collapsing.

## 4. Optimal learning rate, critical batch size $B_{\text{crit}}$ and downstream predictability

- **Optimal LR & $B_{\text{crit}}(C)$:** Across compute budgets, optimal batch
  size scales as $B^*(C) \propto C^{\beta_B}$ ($\beta_B \approx 0.25$–$0.35$)
  and optimal AdamW learning rate scales as $\eta^*(N, D) \propto N^{-a_\eta} D^{-b_\eta}$
  (or remains width/depth-invariant under $\mu$P/CompleteP in
  [chapter 290](ch290-optimizers-hyperparameter-transfer-and-lr-schedules.md)
  while decaying modestly with horizon $D$).
- **Predicting downstream benchmarks from pretraining loss:** Fit a two-step
  bridge: (1) predict target-task **bits-per-byte (BPB)** on curated task-family
  validation sets (code, math, multi-hop QA) from compute $C$ via smooth
  power laws, then (2) map task-family BPB to discrete accuracy via a calibrated
  sigmoid $\text{Acc}(L) = c_0 + \frac{1 - c_0}{1 + \exp(k (L - L_0))}$.
  Tasks that look "suddenly emergent" on exact-match accuracy turn out to be
  smooth, predictable functions of cross-entropy BPB!
- **Pretraining vs. test-time compute allocation:** Given a total inference +
  training compute budget, compare investing extra FLOPs into a larger/longer
  pretrained base model vs. allocating test-time search/CoT/verifier rollouts
  ($K$-sample Best-of-$N$, PRM tree search, RLVR reasoning tokens). For
  verifiable math/code tasks, smaller models plus test-time compute frequently
  outperform `5x–10x` larger base models at fixed total latency/cost, whereas
  knowledge-dense recall tasks remain pretraining-capacity bound.

## Acceptance checks and independent evidence

- **IsoFLOP held-out extrapolation test:** Fitting isoFLOP parabolas on 4 lower
  compute tiers ($C_1..C_4$) predicts the empirical optimal $N^*(C_5)$ and
  minimum validation loss $L^*(C_5)$ at a `10x` larger held-out compute tier
  $C_5$ within `±15%` in $N^*$ and `±0.02` nats in $L^*$.
- **Data-constrained & MoE law consistency:** Fitted $D'(U, D)$ reproduces
  measured multi-epoch degradation across `1x`, `2x`, `4x`, and `16x` epoch
  runs on a fixed tiny corpus with $R^2 \ge 0.98$; MoE vs. dense Pareto curve
  fitting cleanly identifies the active/total iso-loss multiplier.
- **Downstream sigmoid calibration:** Predicting held-out coding/math exact
  match from validation BPB achieves Brier / RMSE error `< 0.03` on the largest
  held-out checkpoint.
