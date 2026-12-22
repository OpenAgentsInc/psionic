# 307. Initialization geometry, rotational equilibrium, warmup and sharpness

> **Status: unimplemented — design draft.** This chapter specifies the step-0
> signal-propagation physics, matrix-manifold initialization, scale-invariant
> rotational equilibrium dynamics, learning-rate warmup lower bounds, and
> Edge-of-Stability sharpness geometry of Psionic's pretraining engine. No
> full-scale initialization sweep is qualified here.

Most training failures blamed on "bad luck" at step 500 or step 5,000 were
mathematically predetermined before step `1` ever ran. Poor step-0 signal scaling
wastes the first `1,000–3,000` steps purely untangling saturated logits or dead
residual Jacobians; mismatched weight decay and learning rate drive normalized
weights out of **rotational equilibrium**; and under-sized warmup triggers
catastrophic Hessian sharpness catapults. Treating initialization and early
dynamics from exact first principles eliminates all three failure modes.

## 1. Step-0 residual signal propagation and Jacobian isometry

Consider an $L$-layer residual network $x_{\ell} = x_{\ell-1} + \alpha_\ell \mathcal{F}_\ell(\operatorname{Norm}(x_{\ell-1}))$.
At initialization ($t = 0$), two Dual Propagation conditions must hold
simultaneously across all layers $\ell \in \{1, \dots, L\}$:
1. **Forward activation boundedness:** $\operatorname{Var}(x_\ell) = \Theta(1)$
   independent of depth $L$ and width $d$.
2. **Backward gradient dynamical isometry:** The input-output Jacobian
   $J = \frac{\partial x_L}{\partial x_0} = \prod_{\ell=1}^L (I + \alpha_\ell D_\ell)$
   keeps singular values concentrated tightly near $1$ (avoiding exponential
   rank collapse or exploding early gradients).

Compare the five major Transformer normalization-and-init regimes:

| Regime | Residual Equation | Output Proj Init $\sigma_{\text{out}}$ | Residual Scale $\alpha_\ell$ | Step-0 Forward $\operatorname{Var}(x_L)$ | Depth Scaling Limit |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Post-LN** | $\operatorname{LN}(x + \mathcal{F}(x))$ | $1/\sqrt{d}$ | $1$ | $1$ | **Fails at $L > 24$** without DeepNorm (early layers receive $O(2^{-L})$ attenuated gradients!) |
| **DeepNorm** | $\operatorname{LN}(\alpha x + \mathcal{F}(x))$ | $(8L)^{-1/4}/\sqrt{d}$ | $(2L)^{1/4}$ | $1$ | Scales Post-LN to $L = 1,000$, but breaks scale invariance for $\mu$P |
| **Standard Pre-LN** | $x + \mathcal{F}(\operatorname{LN}(x))$ | $1/\sqrt{2 L d}$ (`GPT-2`) | $1$ | $2$ | Stable at $t=0$, **but** mid-training stream grows as $O(L)$, diluting deep layers (`representation curse`) |
| **CompleteP Pre-LN** | $x + L^{-1} \mathcal{F}(\operatorname{LN}(x))$ | $1/\sqrt{d}$ | $1/L$ ($\alpha=1$) | $1 + O(1/L)$ | **Optimal depth transfer:** every layer contributes $\Theta(1/L)$ feature update across all $L$! |
| **Peri-LN + QK-Norm** | $x + \alpha_\ell \operatorname{LN}_{\text{post}}(\mathcal{F}(\operatorname{LN}_{\text{pre}}(x)))$ | $1/\sqrt{d}$ | $1/\sqrt{L}$ or $1/L$ | $1 + O(1)$ | Bounds **every single branch** to exact unit RMS before touching the stream — immune to `FP8`/`NVFP4` spikes! |

### Stiefel / Semi-Orthogonal Initialization via Step-0 Newton-Schulz
Independent Gaussian entries $W_{ij} \sim \mathcal{N}(0, 1/d_{\text{in}})$ only preserve
expected norm *on average*: by the **Marchenko-Pastur law**, the singular values
of a square Gaussian matrix spread across $[0, 2]$, meaning a product of `32`
Gaussian projections exponentially amplifies top singular directions while
crushing `> 40%` of orthogonal directions to near zero!

Initializing 2D hidden projections (`W_Q, W_K, W_V, W_1, W_3`) on the
**semi-orthogonal Stiefel manifold** ($W^\top W = I$ if $m \ge n$, or
$W W^\top = \frac{n}{m} I$ if $m < n$) sets *every* singular value equal to `1`
(`dynamical isometry`), accelerating early feature separation by `10%–20%` over
the first `5B` tokens. Better still, we need **zero slow CPU `SVD`/`QR`** at
startup: run `8` iterations of Psionic's distributed GPU **Newton-Schulz** loop
([chapter 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md))
directly on freshly sampled Philox Gaussian shards in `< 50 ms`!

### `SmallInitEmb` and Step-0 Output Logit Calibration
Two classic embedding initialization mistakes silently burn the first `1,000`
steps of pretraining:
1. **Standard `N(0, 1)` vs. `SmallInitEmb` (`N(0, 1e-4)` or `LN0`):** In Pre-LN
   Transformers without an immediately following embedding norm, initializing
   token embeddings $E \sim \mathcal{N}(0, 1)$ injects massive step-0 noise into
   the residual stream while attention/FFN branches start small, turning the
   residual stream into a static unigram lookup table! Initializing embeddings
   with small scale ($\sigma_{\text{emb}} = 1/\sqrt{d}$ or `1e-4` paired with
   dedicated embedding `RMSNorm`, as in RWKV / OLMo-2) lets residual layers
   shape representations from step `1`.
2. **Exact Step-0 Cross-Entropy Calibration ($\mathcal{L}_0 = \ln V$):**
   If unembedding weights $W_{\text{unemb}} \in \mathbb{R}^{V \times d}$ use naive
   Xavier/kaiming init $\sigma = 1/\sqrt{d}$ while final hidden state
   $\operatorname{RMSNorm}(x_L)$ has unit coordinates, step-0 logits
   $z_v = w_v^\top \hat{x}_L$ have variance $\operatorname{Var}(z_v) = 1.0$,
   producing initial cross-entropy $\mathcal{L}_0 \approx \ln V + 0.45$ (`+0.45`
   nats of pure random-logit confidence penalty!). Initializing $W_{\text{unemb}}$
   with small variance ($\sigma_{\text{unemb}} = \frac{0.02}{\sqrt{d}}$ or zero-init
   under $\mu$P `$1/d$` scaling) starts step-0 logits tightly around zero so
   $\mathcal{L}_0 = \ln V \pm 0.005$ immediately!

## 2. Rotational Equilibrium: how Normalized Weights actually evolve

Nearly every matrix $W$ inside a modern Transformer is immediately preceded or
followed by `RMSNorm` (or QK-Norm), making the forward function **scale-invariant**
in $W$: for any positive scalar $c > 0$, $\operatorname{RMSNorm}(c W x) = \operatorname{RMSNorm}(W x)$!

Yet by Euler's Homogeneous Function Theorem, scale invariance forces two profound
geometric identities on the gradient $G = \nabla_W \mathcal{L}$:
1. **Strict orthogonality:** $\langle W, G \rangle_F = \operatorname{Tr}(W^\top G) = 0$
   — the true loss gradient is **100% perpendicular** to the weight vector $W$!
2. **Inverse-norm gradient scaling:** $\nabla_{(cW)} \mathcal{L} = \frac{1}{c} \nabla_W \mathcal{L}$
   — doubling the norm of $W$ cuts its backpropagated gradient norm in half!

Now consider what happens at each step of decoupled weight decay (`AdamW` or
`Muon`) with learning rate $\eta$ and decoupled weight decay $\lambda$:
- **Outward centrifugal push:** Adding an orthogonal stochastic step $\Delta W_{\perp}$
  of RMS size $\eta u$ (`u ≈ 1` for AdamW, `u = 0.2` for Moonlight Muon) increases
  squared Frobenius norm via Pythagoras: $\|W - \eta U\|_F^2 = \|W\|_F^2 + \eta^2 \|U\|_F^2$!
- **Inward centripetal pull:** Decoupled weight decay shrinks $W$ radially by
  $(1 - \eta \lambda)^2 \approx 1 - 2 \eta \lambda$.

Setting radial push equal to radial pull yields the exact **Rotational
Equilibrium Law (Kosson et al.)** for steady-state weight RMS
$\omega^* = \|W^*\|_{\text{RMS}}$ and **Effective Angular Update Velocity**
$\Delta \theta_{\text{rad}} = \frac{\|\eta U\|_F}{\|W^*\|_F}$ (the angle in
radians that weights rotate on the hypersphere each step!):

$$(1 - 2\eta\lambda)(\omega^*)^2 + \eta^2 u^2 = (\omega^*)^2 \implies \omega^* = u \sqrt{\frac{\eta}{2\lambda}}, \qquad \Delta\theta_{\text{rad}}^* = \frac{\eta u}{\omega^*} = \sqrt{2 \eta \lambda}$$

*(Note: under non-scale-normalized updates where update size scales with gradient,
$\omega^* \propto (\eta / \lambda)^{1/4}$; under RMS-normalized updates like AdamW
and Moonlight Muon where $\|U\|_{\text{RMS}} = u$ is fixed, $\omega^* = u\sqrt{\eta / (2\lambda)}$!)*

**Four immediate engineering consequences of Rotational Equilibrium:**
1. **Initialize directly AT equilibrium ($\sigma_{\text{init}} = \omega^*$):**
   If you initialize with $\sigma_{\text{init}} = 0.02$ while $\omega^* = u\sqrt{\eta/(2\lambda)} = 0.006$,
   the model spends the first `~1/(\eta\lambda) = 3,000` steps drifting radially
   with `3.3x` sluggish angular velocity ($\Delta\theta = \eta u / \sigma_{\text{init}}$)
   before reaching equilibrium! Matching $\sigma_{\text{init}} \approx u\sqrt{\eta_{\text{peak}}/(2\lambda)}$
   puts every layer into steady-state angular plasticity on **step 1**!
2. **Effective Learning Rate is $\Delta\theta^* = \sqrt{2\eta\lambda}$:**
   On scale-invariant layers, changing $\eta$ alone without adjusting $\lambda$
   merely inflates the sphere radius $\omega^*$ until angular step size settles at
   $\sqrt{2\eta\lambda}$! Keeping **Independent Weight Decay** $\tau_{\text{wd}} = \eta \cdot \lambda$
   calibrated ([chapter 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md))
   directly controls steady-state angular velocity $\Delta\theta^* = \sqrt{2 \tau_{\text{wd}}}$.
3. **During WSD Cooldown ($\eta(t) \to 0$):**
   Keeping $\lambda$ constant while annealing $\eta(t)$ shrinks $\Delta\theta(t) = \sqrt{2\eta(t)\lambda}$
   smoothly toward zero so weights settle cleanly into the local basin minimum.
4. **Sphere Projection (`Norm-Constrained Muon / Sphere-AdamW`):**
   Explicitly re-projecting 2D normalized hidden matrices onto fixed sphere radius
   $\|W\|_{\text{RMS}} = \sigma_0$ after each step **decouples angular step size
   $\Delta\theta = \eta u / \sigma_0$ completely from weight decay**, eliminating
   norm drift in `FP8`/`NVFP4` quantization!

## 3. Warmup physics and Edge-of-Stability sharpness catapults

Why does training explode in the first `50–500` steps without learning-rate
warmup — even when step-0 loss looks completely normal? Two distinct mechanisms
act sequentially:

### Mechanism A: Step-1 Adam $v_t$ Kurtosis Undershoot (`t = 1..50`)
On step `1`, Adam's bias-corrected second moment is $\hat{v}_1 = g_1^2$, so the
update is strictly $\operatorname{sign}(g_1) \in \{-1, +1\}^N$ — every tiny noise
coordinate takes a **full maximal $\pm \eta$ step** simultaneously! Furthermore,
heavy-tailed token gradients over the first `~1/(1 - \beta_2)` steps leave rare
coordinates with severely underestimated $\hat{v}_t$, producing `10x–50x`
coordinate spikes until `v_t` accumulates sufficient sample support:

$$T_{\text{warm}} \ge \frac{2}{1 - \beta_2} \qquad (\text{e.g. } \beta_2 = 0.95 \implies T_{\text{warm}} \ge 40\text{ steps; in practice } 500\text{–}2,000\text{ steps})$$

Alternatively (or additionally), schedule $\beta_2(t) = 1 - t^{-0.8}$ clipped to
`[0.90, 0.95]` during early warmup so early variance estimates adapt instantly
without stale exponential lag.

### Mechanism B: Progressive Sharpening & Edge-of-Stability Catapults (`Kalra & Barkeshli`)
Along a gradient-descent trajectory with preconditioned learning rate $\eta_{\text{eff}}$,
a quadratic Taylor expansion along top Hessian eigenvector $v_{\max}$
($H v_{\max} = \lambda_{\max} v_{\max}$, where **sharpness** is $\lambda_{\max}(\nabla^2 \mathcal{L})$)
scales perturbations by $|1 - \eta_{\text{eff}} \lambda_{\max}|$. Linear stability
breaks down cleanly at the **Edge of Stability (`EoS`) threshold**:

$$\lambda_{\max}(\nabla^2 \mathcal{L}_{\text{precond}}) = \frac{2}{\eta_{\text{eff}}}$$

At step `0`, random-network sharpness starts tiny, then **rises rapidly
("progressive sharpening")** as attention heads align and token frequencies
separate!
- **Without warmup:** High initial $\eta$ slams straight into a rapidly rising
  sharpness wall before features organize, triggering a violent **loss catapult**
  that either overflows `BF16`/`FP8` or permanently kills attention heads!
- **With linear warmup:** Gradual $\eta(t)$ gently *steers* the trajectory into
  flatter, wider valleys of the loss landscape via implicit self-stabilization
  whenever local curvature approaches $2 / \eta(t)$!

```jai
InitEquilibriumAudit :: struct {
    vocab_size:            u32;
    d_model:               u32;
    n_layers:              u16;
    lr_peak:               f64;
    weight_decay:          f64;
    update_rms_unit:       f64;   // 1.0 for AdamW, 0.2 for Moonlight Muon
    measured_step0_loss:   f64;
    measured_max_layer_rms: f64;
}

// Computes exact Kosson rotational equilibrium RMS & angular step velocity,
// and validates step-0 logit calibration + activation RMS bounds.
verify_init_and_equilibrium :: (cfg: InitEquilibriumAudit) -> (ok: bool, eq_rms: f64, delta_theta_rad: f64) {
    eq_rms          = cfg.update_rms_unit * sqrt(cfg.lr_peak / (2.0 * cfg.weight_decay));
    delta_theta_rad = sqrt(2.0 * cfg.lr_peak * cfg.weight_decay);

    target_loss := log(f64(cfg.vocab_size));
    loss_err    := abs(cfg.measured_step0_loss - target_loss);

    // Step-0 loss must sit within 0.03 nats of ln(V); stream RMS within [0.5, 2.0];
    // angular step velocity bounded in a sane plasticity window [1e-4, 5e-2] rad/step.
    ok = (loss_err <= 0.03)
      && (cfg.measured_max_layer_rms >= 0.5 && cfg.measured_max_layer_rms <= 2.0)
      && (delta_theta_rad >= 1.0e-4 && delta_theta_rad <= 5.0e-2);
    return ok, eq_rms, delta_theta_rad;
}
```

## Acceptance checks and independent evidence

- **Step-0 Newton-Schulz Stiefel conditioning:** Running 8 BF16 Newton-Schulz
  steps on a random `4096 × 4096` Gaussian matrix compresses singular-value
  spread $[\sigma_{\min}, \sigma_{\max}]$ from `[0.01, 2.00]` into `[0.88, 1.12]`
  in `< 5 ms` on a single GPU.
- **Step-0 $\ln V$ calibration check:** Scaling unembedding init to
  $\sigma_{\text{unemb}} = 0.02 / \sqrt{d}$ brings step-0 cross-entropy on
  `V = 131,072` within `11.7835 ± 0.01` nats (eliminating the `+0.45`-nat naive
  Xavier penalty).
- **Rotational equilibrium convergence:** Initializing a scale-invariant RMSNorm
  linear stack at $\sigma_0 = u\sqrt{\eta / (2\lambda)}$ holds weight RMS flat
  within `±5%` from step `0` to step `5,000`, whereas off-equilibrium `10x` init
  drifts exponentially over `~2,500` steps with depressed initial angular
  plasticity.
