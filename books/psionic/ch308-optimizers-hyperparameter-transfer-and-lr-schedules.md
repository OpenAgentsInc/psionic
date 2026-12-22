# 308. Optimizers, hyperparameter transfer and learning-rate schedules

> **Status: unimplemented — design draft.** This chapter extends
> [chapter 124](ch124-adamw-and-explicit-precision.md) across modern
> pretraining optimization, zero-shot hyperparameter transfer, and schedule
> engineering: decoupled AdamW, Lion, Sophia, Muon (Newton-Schulz
> orthogonalized momentum), Distributed Shampoo and SOAP, Adafactor,
> Schedule-Free AdamW, K-FAC / Gauss-Newton preconditioning, Warmup-Stable-Decay
> (WSD) schedules, Maximal Update Parameterization ($\mu$P) and CompleteP,
> independent weight decay, critical batch-size warmup, EMA/SWA/model soups,
> and spectral-norm regularization. No new full-scale optimizer benchmark is
> qualified here.

[Chapter 124](ch124-adamw-and-explicit-precision.md) ships bounded CPU
implementations of AdamW and Muon. At multi-billion-parameter pretraining
scale, optimizer choice and hyperparameter scaling govern both **compute
efficiency** (`1.3x–2.0x` fewer tokens to the same validation loss) and
**whether a 100M proxy run predicts the exact learning rate of a 70B target**.

## 1. First-order, matrix-orthogonalized and second-order optimizers

| Optimizer | State / param (FP32) | Geometry / Preconditioner | Best target parameters |
| :--- | :---: | :--- | :--- |
| **AdamW** | `8 B` ($m, v$) | Diagonal adaptive $\hat{m} / (\sqrt{\hat{v}} + \epsilon)$ | Embeddings, norms, biases, 1D/head weights, universal baseline |
| **Lion** | `4 B` ($m$) | Sign momentum $\text{sign}(\beta_1 m + (1-\beta_1) g)$ | Memory-constrained runs; requires ~`3x–10x` smaller LR & larger WD |
| **Adafactor** | `~0.5 B` | Row/col factored $v \approx r c^\top$ | Extreme optimizer-memory compression |
| **Muon** | `4 B` ($m$) | Polar orthogonalization $\text{NS}_5(M)$ via 5-step Newton-Schulz | 2D hidden weight matrices ($W^Q, W^K, W^V, W^O, W_1, W_2, W_3$) |
| **Sophia** | `8 B` ($m, h$) | Clipped diagonal Gauss-Newton / Hutchinson Hessian | Second-order diagonal curvature steps |
| **Shampoo / SOAP** | Kronecker $L, R$ | Two-sided Kronecker preconditioner $L^{-1/4} G R^{-1/4}$ (SOAP runs Adam in Shampoo's eigenbasis) | High-curvature 2D layers; amortize eigen-update every $10$–$100$ steps |
| **K-FAC** | Layer $A, G$ | Kronecker-factored Fisher $A^{-1} \nabla W G^{-1}$ | Research/medium-scale curvature-aware pretraining |

1. **Decoupled AdamW & beta tuning:** Never couple weight decay into adaptive
   variance scaling (`L2 != WD`). For large-batch pretraining, tighten
   $\beta_2$ from `0.999` to `0.95` (faster second-moment adaptation to
   non-stationary curricula), tune $\epsilon \in [10^{-8}, 10^{-15}]$ carefully
   when gradients are small, and use **independent weight decay**
   ($W \leftarrow (1 - \lambda_{\text{indep}}) W - \eta \Delta$, decoupling
   effective decay timescale from peak LR $\eta$).
2. **Muon (MomentUm Orthogonalized by Newton-Schulz):** For any 2D matrix
   parameter $W \in \mathbb{R}^{m \times n}$, standard SGD/Adam steps are
   dominated by a few top singular directions. Muon maintains Nesterov momentum
   $B_t = \mu B_{t-1} + G_t$ and replaces $B_t$ with its nearest semi-orthogonal
   matrix $U V^\top$ via 5 BF16-safe odd-polynomial Newton-Schulz iterations:

   $$X_0 = \frac{B_t}{\|B_t\|_F + \epsilon}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$

   with tuned coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ and
   RMS-matched step scaling $\eta \cdot \sqrt{\max(1, m / n)}$ (or Moonlight's
   $0.2 \sqrt{\max(m, n)}$ match to AdamW update RMS) plus decoupled weight
   decay. Apply Muon strictly to hidden 2D matrices while keeping AdamW on
   embeddings, LM head, norms, and 1D scalars.
3. **Distributed Shampoo & SOAP:** Shampoo maintains left and right Kronecker
   second-moment factors $L_t = \beta_2 L_{t-1} + (1 - \beta_2) G_t G_t^\top$
   and $R_t = \beta_2 R_{t-1} + (1 - \beta_2) G_t^\top G_t$. **SOAP** rotates
   gradients into Shampoo's eigenbasis $(Q_L^\top G_t Q_R)$, applies standard
   AdamW in that rotated basis, and rotates back — cutting sensitivity to
   preconditioner staleness and frequently achieving `~35–40%` fewer steps than
   AdamW at matched wall-clock cost when eigen-recomputations run asynchronously.
4. **Schedule-Free AdamW:** Replaces explicit LR decay schedules with
   Primal-Dual iterate interpolation ($y_t = (1 - \beta) z_t + \beta x_t$,
   evaluating gradients at $y_t$ and maintaining Polyak-Ruppert average $x_t$
   for evaluation), enabling anytime stopping without a preset token horizon.

## 2. Learning-rate schedules: Cosine vs. WSD and batch-size warmup

- **Cosine decay:** Smoothly decays from $\eta_{\max}$ to $0.1\,\eta_{\max}$
  over a **pre-committed** token horizon $T$. Changing $T$ mid-run breaks
  optimality; early checkpoints before 80% of $T$ sit at suboptimal high LR.
- **Warmup-Stable-Decay (WSD / Trapezoidal):**
  1. *Warmup:* Linear ramp `0 → η_max` over `1,000–2,000` steps.
  2. *Stable plateau:* Hold constant `η_max` indefinitely while saving
     periodic checkpoints. Any plateau checkpoint can branch into a fast
     cooldown at any moment without restarting Stage 1!
  3. *Decay / Cooldown:* Over the final `10–20%` of tokens (paired with
     [chapter 295](ch295-data-mixtures-curricula-and-packed-sequences.md)'s
     high-quality annealing mix), decay linearly or via $1 - \sqrt{t}$ to `0`.
  Empirically WSD matches or beats cosine decay at every horizon while
  unlocking continual pretraining and mid-run branching.
- **Batch-size warmup & critical batch size $B_{\text{crit}}$:** Early in
  pretraining, gradient noise scale is low, so huge global batches waste
  samples; later in training, $B_{\text{crit}}(C)$ grows with compute
  ([chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md)). Ramp
  global batch size in `2x` powers over the first `2%–5%` of tokens (e.g.
  `0.5M → 1M → 2M → 4M` tokens/step) while keeping $\eta$ scaled appropriately
  ($\eta \propto \sqrt{B}$ under AdamW up to $B_{\text{crit}}$).

## 3. Hyperparameter transfer: $\mu$P and CompleteP

Tuning learning rates and initialization scales directly on a 70B model is
financially impossible. **Maximal Update Parameterization ($\mu$P)** scales
initial variance, output multipliers, and per-layer learning rates with width
$d$ (relative to a small base width $d_0$, multiplier $m = d / d_0$) so that
feature updates $\|\Delta h_\ell\|_{\text{RMS}}$ remain $\Theta(1)$ at every
width:

| Layer group | Init std ($\mu$P) | AdamW LR ($\mu$P) | CompleteP depth factor ($L / L_0$, $\alpha \in [0.5, 1]$) |
| :--- | :---: | :---: | :---: |
| Input embedding | $\Theta(1)$ | $\Theta(1)$ | $\Theta(1)$ |
| Hidden weights ($W$) | $\Theta(1 / \sqrt{m})$ | $\Theta(1 / m)$ | Residual branch $\times (L / L_0)^{-\alpha}$, LR $\times (L / L_0)^{\alpha - 1}$ |
| Output unembedding ($W_{\text{out}}$) | $\Theta(1 / m)$ or `0` | $\Theta(1 / m)$ | $\Theta(1)$ |
| Attention logits | Scale by $1 / d_h$ (not $1 / \sqrt{d_h}$) | — | Keeps attention entropy width-invariant |

**CompleteP** extends $\mu$P from width-only transfer to **joint width-and-depth
transfer** across residual depth $L$, ensuring that the optimal learning rate
$\eta^*$ found on a `50M` proxy model transfers **zero-shot** to a `7B`–`70B`
target model with identical optimal $\eta^*$ peak.

```jai
ParamTransferRule :: struct {
    width_mult:      f64;   // d / d_base
    depth_mult:      f64;   // L / L_base
    completep_alpha: f64;   // 0.5..1.0 (1.0 = full depth-muP)
    base_lr:         f64;
    base_init_std:   f64;
    base_indep_wd:   f64;
}
```

## 4. Checkpoint averaging (EMA / SWA / model soups) and spectral regularization

- **EMA, SWA & Checkpoint Soups:** Maintain an Exponential Moving Average
  $\theta_{\text{EMA}} \leftarrow \gamma \theta_{\text{EMA}} + (1 - \gamma) \theta_t$
  (often tracked in CPU/pinned memory or averaged across the last $K = 5..10$
  checkpoints during WSD decay). Weight averaging smooths mini-batch noise and
  routinely saves `0.01–0.03` nats of validation loss at near-zero compute.
- **Spectral-norm & MaxNorm regularization:** Constraining the largest singular
  value $\sigma_{\max}(W)$ (or capping column norms via periodic MaxNorm
  projection / spectral weight decay) keeps Lipschitz constants bounded,
  preventing late-stage attention-logit and activation-norm drift when training
  at aggressive learning rates or in FP8/FP4.

## Acceptance checks and independent evidence

- **Muon / SOAP numerical checks:** 5-step Newton-Schulz singular values of a
  random ill-conditioned `128×128` matrix land within `[0.65, 1.35]` (mean
  `~1.0`) with zero NaNs; SOAP rotated AdamW reduces quadratic ill-conditioned
  objective loss faster than diagonal AdamW on the same step budget.
- **$\mu$P / CompleteP coordinate check:** Sweeping width $d \in \{64, 128, 256, 512\}$
  and depth $L \in \{4, 8, 16\}$ on a tiny synthetic LM produces flat
  $\Theta(1)$ activation update norms $\|\Delta h_\ell\|_{\text{RMS}}$ and
  identical optimal $\eta^*$ peak within `±15%` across all scales.
- **WSD & EMA resume parity:** Stopping a WSD run at step 1,000, resuming on
  a different micro-batch accumulation count, and branching into a 200-step
  linear cooldown produces bit-exact weights and strictly lower validation loss
  than the plateau checkpoint.
