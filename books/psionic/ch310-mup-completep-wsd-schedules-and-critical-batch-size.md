# 310. μP, CompleteP, WSD schedules and critical batch-size transfer

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 308](ch308-optimizers-hyperparameter-transfer-and-lr-schedules.md)
> into exact Tensor Programs scaling derivations for Maximal Update
> Parameterization ($\mu$P) and CompleteP (joint width-and-depth transfer),
> independent weight decay scaling across widths, Warmup-Stable-Decay (WSD)
> decay-shape dynamics, gradient noise scale and critical batch-size
> ($B_{\text{crit}}$) estimation, and EMA/SWA/model-soup weight averaging.
> No multi-billion-parameter transfer sweep is qualified here.

Under Standard Parameterization (SP), the optimal learning rate $\eta^*$ drops
unpredictably as model width $d$ and depth $L$ grow — forcing teams either to
guess hyperparameters blindly at 70B scale (risking catastrophic divergence or
suboptimal loss) or waste millions of dollars sweeping large models. **$\mu$P**
and **CompleteP** eliminate target-scale LR sweeps completely by guaranteeing
that **internal feature-learning dynamics remain mathematically invariant across
scale**.

## 1. Maximal Update Parameterization ($\mu$P): exact width-transfer rules

Let base proxy width be $d_0$ (e.g. $d_0 = 256$) and target width be $d = m \cdot d_0$
(width multiplier $m = d / d_0$, with fixed head dimension $d_h$ so number of
heads scales as $n_h \propto m$). In the infinite-width limit $m \to \infty$,
feature learning requires two simultaneous invariants at every layer $\ell$:
1. **Forward activations stay $\Theta(1)$:** $\|h_\ell\|_{\text{RMS}} = \Theta(1)$
   at initialization and throughout training.
2. **Per-step feature updates stay $\Theta(1)$:** $\|\Delta h_\ell\|_{\text{RMS}} = \Theta(1)$
   — neither vanishing (`O(1/√m)` = lazy NTK kernel regime) nor exploding
   (`O(√m)` = immediate NaN divergence)!

Because a matrix-vector product $y = W x$ over $d$ inputs sums $d$ correlated
terms after step 1 ($\|\Delta W x\| \propto d \cdot \|\Delta W\|$), keeping
$\|\Delta h_\ell\| = \Theta(1)$ under **AdamW** (where $\|\Delta W_{ij}\| \propto \eta$)
forces **exact per-group scaling**:

| Tensor Group | Fan-in $\to$ Fan-out | Init Std $\sigma$ | AdamW LR $\eta$ | Forward Multiplier |
| :--- | :---: | :---: | :---: | :---: |
| Input embedding $E$ | $V \to d$ | $\sigma_{\text{base}}$ (`Θ(1)`) | $\eta_{\text{base}}$ (`Θ(1)`) | $\alpha_{\text{in}}$ (`Θ(1)`) |
| Hidden weights ($W^Q, W^K, W^V, W^O, W_1, W_2, W_3$) | $d \to d$ | $\sigma_{\text{base}} / \sqrt{m}$ | $\eta_{\text{base}} / m$ | `1` |
| LayerNorm / RMSNorm gains $\gamma$ | $d$ | `1.0` | $\eta_{\text{base}}$ (`Θ(1)`) | `1` |
| Output LM head $W_{\text{out}}$ | $d \to V$ | `0.0` (or $\sigma_{\text{base}} / m$) | $\eta_{\text{base}} / m$ | $\alpha_{\text{out}} / m$ (if init `Θ(1/√m)`) |
| Attention logits $Q K^\top$ | $d_h$ | — | — | **$1 / d_h$** (not $1 / \sqrt{d_h}$!) |

**Why $1 / d_h$ attention scaling?** Once $Q$ and $K$ become correlated during
training, $q^\top k$ grows as $\Theta(d_h)$ rather than $\Theta(\sqrt{d_h})$;
scaling by $1 / d_h$ (or `sqrt(d_h_base) / d_h` to match standard init magnitude
at $d_h = d_{h,\text{base}}$) keeps attention logits $\Theta(1)$ even when
head dimension scales!

**Under Muon ([chapter 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md)):**
Because $\operatorname{NS}_5(\tilde{B}_t)$ already normalizes spectral norm to
`1`, its RMS naturally scales as $1/\sqrt{\max(m_{\text{rows}}, m_{\text{cols}})}$,
so multiplying by $\sqrt{m_{\text{out}} / m_{\text{in}}}$ automatically satisfies
the $\mu$P feature-update condition across arbitrary aspect ratios!

## 2. CompleteP: extending transfer to arbitrary depth $L$

Standard $\mu$P transfers across width $d$ only — if you also scale depth from
$L_0 = 8$ to $L = 64$, residual additions accumulate $L$ times and hidden
activations drift! **CompleteP** introduces depth multiplier $\ell_m = L / L_0$
and parameterizes every residual branch with exponent $\alpha \in [0.5, 1.0]$
(typically $\alpha = 1.0$ for full feature-learning depth transfer):

$$x_{\ell+1} = x_\ell + \ell_m^{-\alpha}\, \mathcal{F}_\ell(x_\ell)$$

To keep total depth-integrated feature change $\sum_{\ell=1}^L \ell_m^{-\alpha} \Delta \mathcal{F}_\ell = \Theta(1)$
and preserve exact hyperparameter transfer across **both** $(d, L)$ simultaneously:

- **Hidden matrix init std:** $\sigma = \sigma_{\text{base}} \cdot m^{-1/2}$
  *(unchanged in $L$, because $\ell_m^{-\alpha}$ already scales the residual branch!)*.
- **Hidden matrix AdamW LR:** $\eta = \eta_{\text{base}} \cdot m^{-1} \cdot \ell_m^{\alpha - 1}$
  *(at $\alpha = 1.0$, $\eta$ stays completely invariant in depth $L$!)*.
- **RMSNorm / bias / 1D AdamW LR:** $\eta_{1D} = \eta_{\text{base}} \cdot \ell_m^{\alpha - 1}$
  *(crucial: under $\alpha = 1.0$, AdamW $\epsilon$ must also scale down as $\epsilon \propto m^{-1} \ell_m^{-1}$ so small-gradient layers never get damped by a fixed $10^{-8}$ floor!)*.

## 3. Independent weight decay scaling across widths and horizons

In PyTorch's default `AdamW(lr=η, weight_decay=λ)`, each step shrinks weights
by $(1 - \eta \lambda) W$. Under $\mu$P, hidden LR scales down by $1 / m$, so
coupled `η · λ` accidentally weakens weight decay by **$m\times$** at wide
scales — breaking transfer!

**Fix — Independent Weight Decay (and token-horizon timescale):**
Decouple decay strictly from LR width scaling:
$$W_{t+1} = \left(1 - \frac{\eta_t}{\eta_{\max}}\, \lambda_{\text{indep}}\right) W_t - \eta_t \Delta_t$$
where $\lambda_{\text{indep}} = \eta_{\text{base}} \lambda_{\text{base}}$ is
held **invariant** across width $m$ (or scaled as $\lambda_{\text{indep}} \propto B / D_{\text{total}}$
so the exponential averaging timescale $\tau_{\text{epoch}} = 1 / \lambda_{\text{indep}}$
stays fixed as a fraction of total training steps — typically `~0.1–0.2` of
total steps, the *EMA interpretation of weight decay*!).

## 4. Warmup-Stable-Decay (WSD) schedules and decay-shape physics

Cosine decay hard-codes total step count $T$ from step `0`. **WSD** decouples
exploration from convergence:

1. **Warmup ($0 \to T_w$, `1–2%` of steps):** Linear ramp `0 → η_max`.
2. **Stable plateau ($T_w \to T_s$):** Constant `η_max`. In loss-landscape
   geometry, the plateau travels rapidly down the flat valley floor while
   bouncing across steep valley walls (keeping validation loss elevated by
   `~0.10–0.20` nats above the valley minimum — do **not** misread high plateau
   loss as poor convergence!).
3. **Cooldown decay ($T_s \to T$, `10–20%` of tokens):** Dropping $\eta_t \to 0$
   lets iterates descend straight down the steep walls into the valley floor,
   producing an immediate dramatic drop in validation loss.
   - **Decay shape:** Empirically, **`1 - sqrt(u)`** ($u \in [0, 1]$ across the
     cooldown fraction) or **linear decay** consistently beats cosine tail decay
     by `0.005–0.015` nats because spending slightly more steps at intermediate
     LRs (`0.3–0.6 × η_max`) refines medium-curvature directions before freezing.
   - **Multi-horizon branching:** Any saved plateau checkpoint can fork into a
     cheap cooldown at `100B`, `500B`, `2T`, or `10T` tokens — yielding true
     isoFLOP points from a single backbone run!

## 5. Gradient noise scale, critical batch size $B_{\text{crit}}$ and EMA/SWA soups

Increasing global batch size $B$ (tokens/step) shrinks wall-clock steps until
$B$ exceeds the **critical batch size** $B_{\text{crit}}$ — the point where
gradient variance drops below gradient signal squared:

$$B_{\text{crit}} = \frac{\operatorname{tr}(\Sigma)}{\|\nabla \mathcal{L}\|^2}$$

**Measuring $B_{\text{crit}}$ cheaply during training (McCandlish et al. exact
two-batch estimator):** At any checkpoint, compare the squared norm of a
single micro-batch gradient $G_{\text{small}}$ (batch $B_s$) against the
accumulated large-batch gradient $G_{\text{big}}$ (batch $B_b = k B_s$):

$$\hat{\mathcal{S}} = \frac{1}{B_b - B_s}\left(B_b \|G_{\text{big}}\|^2 - B_s \|G_{\text{small}}\|^2\right), \qquad \hat{\mathcal{G}} = \frac{1}{B_b - B_s}\left(B_b B_s \left(\|G_{\text{small}}\|^2 - \|G_{\text{big}}\|^2\right)\right), \qquad \hat{B}_{\text{crit}} = \frac{\hat{\mathcal{G}}}{\hat{\mathcal{S}}}$$

Operate at $B \approx 0.5\, B_{\text{crit}}$ to $1.0\, B_{\text{crit}}$ (ramping
$B$ via 2x batch-size warmup early when $B_{\text{crit}}$ is small, and scaling
$\eta \propto \sqrt{B}$ under AdamW while $B \le B_{\text{crit}}$).

**EMA / SWA / Checkpoint Soups:** Maintain a power-law or fixed-decay EMA
($\gamma \in \{0.999, 0.9995\}$) — or average the last `5–10` checkpoints
spaced across cooldown (**model soup**) — to cancel mini-batch stochastic
oscillations at zero extra training FLOPs.

## 6. Worked proxy-to-flagship CompleteP table and Coax coordinate check

Suppose our proxy model has base width $d_0 = 256$, base depth $L_0 = 8$, head
dim $d_h = 64$, tuned base values $\eta_{\text{base}} = 4 \times 10^{-3}$,
$\sigma_{\text{base}} = 0.02$, $\epsilon_{\text{base}} = 10^{-8}$, and
independent decay $\lambda_{\text{indep}} = 4 \times 10^{-4}$. Transferring
zero-shot (`α = 1.0` CompleteP) to a **`32x` wider, `8x` deeper** flagship
($d = 8{,}192, m = 32$; $L = 64, \ell_m = 8$):

| Parameter / Rule | Proxy (`256d, 8L`) | Target (`8192d, 64L`) | Formula (`m = 32, l_m = 8, α = 1.0`) |
| :--- | :---: | :---: | :--- |
| Embedding init $\sigma_E$ & LR $\eta_E$ | `0.02` / `4.0e-3` | **`0.02` / `4.0e-3`** | Invariant (`Θ(1)`) |
| Hidden matrix init $\sigma_W$ | `0.02` | **`0.003536`** | $\sigma_{\text{base}} / \sqrt{32}$ |
| Hidden matrix AdamW LR $\eta_W$ | `4.0e-3` | **`1.25e-4`** | $\eta_{\text{base}} / 32 \cdot 8^0$ |
| Residual branch multiplier | `1.0` | **`0.125`** | $\ell_m^{-1} = 1 / 8$ |
| RMSNorm gain LR $\eta_{\text{LN}}$ | `4.0e-3` | **`4.0e-3`** | $\eta_{\text{base}} \cdot \ell_m^{0}$ |
| Output head $W_{\text{out}}$ init & LR | `0.0` / `4.0e-3` | **`0.0` / `1.25e-4`** | Zero init + $\eta_{\text{base}} / 32$ |
| AdamW denominator $\epsilon$ | `1.0e-8` | **`3.91e-11`** | $\epsilon_{\text{base}} / (32 \times 8)$ |
| Independent decay $\lambda_{\text{indep}}$ | `4.0e-4` | **`4.0e-4`** | Strictly decoupled from $1/m$ LR! |

```jai
// Automated Coordinate Check gate: refuses a model config if per-layer feature
// update RMS ||h_step1 - h_step0||_RMS drifts > tol_ratio across widths m_1 vs m_2.
verify_coordinate_invariance :: (
    rms_delta_narrow: []f32,   // [num_probe_layers] at width d_0
    rms_delta_wide:   []f32,   // [num_probe_layers] at width m * d_0
    max_ratio:        f32      // e.g. 1.25
) -> bool {
    if rms_delta_narrow.count != rms_delta_wide.count { return false; }
    for l: 0..<rms_delta_narrow.count {
        a := rms_delta_narrow[l];
        b := rms_delta_wide[l];
        if a <= 0.0 || b <= 0.0 { return false; }
        ratio := ifx a > b then a / b else b / a;
        if ratio > max_ratio { return false; }
    }
    return true;
}
```

## Acceptance checks and independent evidence

- **Coordinate check (the gold-standard $\mu$P/CompleteP unit test):** Log
  `||Δh_l||_RMS` at steps `1..10` across widths $d \in \{64, 128, 256, 512\}$
  and depths $L \in \{4, 8, 16, 32\}$. Under SP, norms diverge by `> 10x`;
  under CompleteP ($\alpha = 1.0$) + independent WD + $1/d_h$ attention, every
  layer's update RMS stays flat within `±20%` across a `64x` parameter span!
- **Zero-shot $\eta^*$ transfer:** Sweeping $\eta_{\text{base}}$ on a `10M`
  proxy predicts the exact argmin $\eta^*$ on a `300M` model (`8x` wider, `4x`
  deeper) within `±15%`.
- **Two-batch $B_{\text{crit}}$ & WSD cooldown proof:** On a synthetic noisy
  quadratic, the two-batch estimator recovers true $\operatorname{tr}(\Sigma)/\|g\|^2$
  within `10%`; a `1 - sqrt(u)` WSD cooldown beats cosine decay at matched
  total tokens and produces strictly lower loss after 5-checkpoint SWA averaging.
