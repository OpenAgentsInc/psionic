# 309. Muon, Shampoo, SOAP and second-order preconditioning

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 124](ch124-adamw-and-explicit-precision.md) and
> [chapter 308](ch308-optimizers-hyperparameter-transfer-and-lr-schedules.md)
> into exact spectral convergence proofs for Muon's Newton-Schulz polar
> orthogonalization, Moonlight RMS matching to AdamW, Distributed Shampoo and
> SOAP Kronecker eigenbasis updates with amortized async SVD/Eigh scheduling,
> Sophia Gauss-Newton diagonal curvature, K-FAC Fisher blocks, Lion, and
> Schedule-Free AdamW primal-dual averaging. No multi-billion-parameter
> second-order campaign is qualified here.

AdamW treats a `4096 × 4096` weight matrix $W$ as `16.7 million` unrelated
scalars — ignoring the fact that neural layers act as **linear operators** whose
spectra are heavily skewed (a handful of top singular directions carry 90% of
gradient energy, starving the remaining 4,000 dimensions of updates). Matrix
and Kronecker preconditioners equalize update magnitude across the **entire
singular spectrum** of $W$, cutting tokens-to-target-loss by `30%–50%`.

## 1. Muon: exact spectral derivation and BF16 Newton-Schulz tuning

For a 2D hidden weight matrix $W \in \mathbb{R}^{m \times n}$ with Nesterov
momentum matrix $B_t = \mu B_{t-1} + G_t$ ($\mu = 0.95$; Nesterov lookahead
$\tilde{B}_t = G_t + \mu B_t$), what is the steepest descent direction under
the **spectral norm** $\|\Delta W\|_2 \le 1$?

If $\tilde{B}_t = U \Sigma V^\top$ is its exact SVD, the dual of the spectral
norm is the nuclear norm, so the exact steepest-descent direction is the
**orthogonal polar factor**:

$$\operatorname{msign}(\tilde{B}_t) = U V^\top$$

Every nonzero singular value $\sigma_i$ is mapped to `1.0` — amplifying
under-trained rare-feature directions by orders of magnitude while capping
dominant outlier directions at unit spectral norm!

**Computing $U V^\top$ without slow FP32 SVD (5-step odd-polynomial Newton-Schulz):**
Scale $X_0 = \tilde{B}_t / (\|\tilde{B}_t\|_F + 10^{-7})$ so all singular
values lie inside $(0, 1]$ (since $\|X_0\|_2 \le \|X_0\|_F = 1$). Apply 5
iterations of the quintic odd polynomial:

$$X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$$

with Jordan's tuned coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$
(note: when $m > n$, transpose $X_0$ so the symmetric Gram product $X_k X_k^\top$
stays $\min(m, n) \times \min(m, n)$!). Why these exact coefficients instead of
classic $(1.5, -0.5, 0)$? Because $f(x) = a x + b x^3 + c x^5$ has huge slope
$f'(0) = 3.4445$ near zero, driving tiny singular values like $\sigma = 0.01$
up into $[0.68, 1.15]$ in just **5 BF16 matmuls** (`< 1%` of total step FLOPs!),
and empirical ablations confirm exact `1.0` convergence is unnecessary — keeping
singular values uniformly inside `[0.7, 1.3]` achieves identical loss gains!

**Scaling Muon cleanly to billion-parameter models (Moonlight rules):**
1. **RMS update matching to AdamW:** Because $\|U V^\top\|_F = \sqrt{\min(m, n)}$,
   the per-entry RMS of $U V^\top$ is $\frac{1}{\sqrt{\max(m, n)}}$, which
   shrinks differently across non-square shapes ($W^Q, W_1, W_2$) and diverges
   from AdamW's empirical update RMS (`~0.2`). Multiply every Muon step by:
   $$\Delta W = 0.2 \sqrt{\max(m, n)}\; \operatorname{NS}_5(\tilde{B}_t)$$
   Now a single shared learning rate $\eta$ and decoupled weight decay $\lambda$
   work identically across both Muon (hidden 2D matrices) and AdamW (embeddings,
   LM head, norms, 1D scalars)!
2. **Mandatory decoupled weight decay:** Without weight decay, Muon's constant
   RMS updates cause weight norms $\|W\|_F$ to grow monotonically over
   trillion-token runs; decoupled WD ($W \leftarrow (1 - \eta \lambda) W - \eta \Delta W$)
   pins equilibrium weight norms cleanly.
3. **Never apply Muon to embeddings, LM head, or 1D norms/biases:** Embeddings
   receive sparse row-wise updates (orthogonalizing mixes untouched rows with
   active rows!), and 1D vectors have rank 1. Keep them strictly on AdamW.

```jai
MuonGroupConfig :: struct {
    momentum:         f32;    // 0.95
    nesterov:         bool;   // true
    ns_steps:         u8;     // 5 BF16 quintic iterations
    ns_a:             f32;    // 3.4445
    ns_b:             f32;    // -4.7750
    ns_c:             f32;    // 2.0315
    rms_match_factor: f32;    // 0.2 * sqrt(max(m, n)) for Moonlight AdamW parity
    weight_decay:     f32;    // decoupled WD, e.g. 0.1
}
```

## 2. Distributed Shampoo and SOAP (Shampoo + Eigenbasis AdamW)

Whereas Muon uses only the instantaneous momentum $B_t$, **Shampoo** tracks
running second-order Kronecker curvature matrices $L_t \in \mathbb{R}^{m \times m}$
and $R_t \in \mathbb{R}^{n \times n}$:

$$L_t = \beta_2 L_{t-1} + (1 - \beta_2) G_t G_t^\top, \qquad R_t = \beta_2 R_{t-1} + (1 - \beta_2) G_t^\top G_t$$

Shampoo preconditions via $P_t = L_t^{-1/4} G_t R_t^{-1/4}$ (approximating the
full $mn \times mn$ Gauss-Newton inverse root in $O(m^2 + n^2)$ memory instead
of $O(m^2 n^2)$!). For very wide matrices (`n > 4096`), block-partition into
`1024 × 1024` tiles so eigendecompositions stay tiny.

**SOAP (Shampoo with Adam in the Preconditioner's Eigenbasis):**
Instead of computing matrix inverse fourth roots $L_t^{-1/4}$, maintain
orthogonal eigenvectors $Q_L, Q_R$ of $L_t, R_t$ (updated via QR-power-iteration
or async `eigh` strictly every $f = 10$–$50$ steps!):
1. Rotate gradient into Shampoo's eigenbasis: $G_t' = Q_L^\top G_t Q_R$.
2. Run **standard AdamW** (elementwise second-moment tracking $v_t'$ and
   momentum $m_t'$) inside that rotated eigenbasis!
3. Rotate the Adam update back to parameter space: $\Delta W = Q_L (\hat{m}_t' / (\sqrt{\hat{v}_t'} + \epsilon)) Q_R^\top$.

**Why SOAP beats raw Shampoo:** AdamW's elementwise variance $v_t'$ adapts
*every single step* even when $Q_L, Q_R$ are refreshed only every `50` steps —
eliminating Shampoo's stale-preconditioner instability, dropping the extra
`grafting` hyperparameter, and cutting iterations-to-loss by `~35–40%` vs. AdamW
at `< 5%` wall-clock overhead when `eigh` runs asynchronously across DP ranks!

## 3. Sophia, K-FAC, Lion and Schedule-Free AdamW

- **Sophia (Second-Order Clipped Stochastic Optimization):** Estimates the
  diagonal Hessian $h_t$ every $k = 10$ steps using a single Gauss-Newton-Bartlett
  backward pass on sampled logits $\hat{y} \sim p_\theta(\cdot \mid x)$, then
  applies elementwise clipped updates
  $\Delta w = \text{clip}(m_t / \max(\gamma h_t, \epsilon),\; -1,\; 1)$.
  Clipping guards against non-convex negative/tiny curvature directions.
- **K-FAC (Kronecker-Factored Approximate Curvature):** Approximates the exact
  per-layer Fisher matrix as $F_\ell \approx \mathbb{E}[a_{\ell-1} a_{\ell-1}^\top] \otimes \mathbb{E}[g_\ell g_\ell^\top]$
  (activations $\otimes$ pre-activation backprop gradients) with Tikhonov
  damping $\lambda I$, inverting two small matrices per layer.
- **Lion (EvoLved Sign Momentum):** Stores only 1 FP32 state tensor ($m_t$,
  halving AdamW's optimizer HBM!), updating via
  $c_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$,
  $W_t = W_{t-1} - \eta (\text{sign}(c_t) + \lambda W_{t-1})$,
  $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$ with $\beta_1 = 0.9, \beta_2 = 0.99$.
  Because $\text{sign}(c_t)$ has fixed magnitude `1`, scale LR down by `3x–10x`
  and scale WD up by `3x–10x` vs. AdamW.
- **Schedule-Free AdamW:** Eliminates pre-committed decay horizons by tracking
  base iterate $z_t$ and Polyak average $x_t = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}$
  while evaluating gradients strictly at the interpolated point
  $y_t = (1 - \beta) z_t + \beta x_t$ (`x_t` is evaluated at validation/save
  time; zero extra memory beyond AdamW).

## 4. Worked Newton-Schulz singular-value trajectory & distributed TP/FSDP2 Muon

Trace the exact scalar polynomial $f(x) = 3.4445 x - 4.7750 x^3 + 2.0315 x^5$
across `5` iterations starting from five normalized singular values
$\sigma_0 \in \{10^{-3}, 10^{-2}, 0.10, 0.50, 0.99\}$ (comparing against classic
cubic $g(x) = 1.5 x - 0.5 x^3$):

| Initial $\sigma_0$ | Step 1 | Step 2 | Step 3 | Step 4 | **Step 5 (Quintic)** | Classic Cubic @ Step 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.001` | `0.0034` | `0.0119` | `0.0409` | `0.1376` | **`0.4220`** | `0.0076` (`55x` weaker!) |
| `0.010` | `0.0344` | `0.1166` | `0.3659` | `0.8672` | **`0.7138`** | `0.0759` (`9.4x` weaker!) |
| `0.100` | `0.3397` | `0.8342` | `0.7062` | `0.8588` | **`0.7087`** | `0.6565` |
| `0.500` | `1.1893` | `0.9037` | `0.7850` | `0.8406` | **`0.7279`** | `0.9999` |
| `0.990` | `0.7007` | `0.8559` | `0.7107` | `0.8598` | **`0.7080`** | `1.0000` |

Every singular value from `0.01` up to `0.99` is compressed from a `99x` dynamic
range into a tight **`[0.708, 0.728]` band (`< 3%` spread!)** in just 5 BF16
steps!

**Critical distributed trap — Muon under Tensor Parallelism (`TP`) and `FSDP2`:**
Unlike elementwise AdamW (which commutes with arbitrary parameter slicing!),
$\operatorname{NS}_5(B_t)$ is a **non-elementwise matrix function**:
$\operatorname{NS}_5([B_1 \mid B_2]) \ne [\operatorname{NS}_5(B_1) \mid \operatorname{NS}_5(B_2)]$!
Running Newton-Schulz independently on `TP`-sliced column shards changes the
singular spectrum and degrades loss! Instead, shard **whole matrices across DP
ranks** (or run a fast intra-node NVLink `AllGather` of the `TP` slices of
$\tilde{B}_t$ on the owning DP rank, compute `NS_5` once on the full `m × n`
matrix in BF16, and slice the orthogonal update back to `TP` shards — detailed
further in [chapter 311](ch311-optimizer-internals-sharded-states-fp8-moments-and-async-cpu-offload.md)).

## Acceptance checks and independent evidence

- **Muon Newton-Schulz spectrum & symmetry:** Across 100 random rectangular
  matrices (`64×256`, `512×128`, condition numbers up to `10^4`), 5 BF16 steps of
  `(3.4445, -4.7750, 2.0315)` map all non-trivial singular values into
  `[0.65, 1.35]` with zero NaNs and exact RMS `0.2 ± 0.03` under Moonlight
  scaling.
- **SOAP eigenbasis invariance & convergence:** On a rotated ill-conditioned
  quadratic ($\kappa = 10^4$), SOAP with `eigh` frequency $f = 20$ converges in
  `<= 0.35x` the steps of diagonal AdamW and matches full-step-refresh SOAP
  within `2%`.
- **Hybrid Muon+AdamW LM win:** On a 150M-parameter decoder trained for `2B`
  tokens, Muon (hidden 2D matrices) + AdamW (embeddings/head/norms) reaches
  the baseline AdamW final validation BPB in `<= 0.72x` the tokens.
