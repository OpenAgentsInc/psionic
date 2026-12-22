# 305. Latent-thought recurrence, patch autoregression, JEPAs and denoising

> **Status: unimplemented — design draft.** This chapter specifies frontier
> pretraining objectives and computation graphs beyond flat token-space causal
> cross-entropy: looped continuous latent-thought pretraining (`Huginn` /
> `Coconut` / `Quiet-STaR`), hierarchical byte/concept patch autoregression
> (`Patch-Level Training`, `SpaceByte`, `Large Concept Models`), collapse-free
> Joint-Embedding Predictive Architectures (`I-JEPA` / `V-JEPA 2`), masked
> autoregressive continuous diffusion heads (`MAR`), Energy-Based Transformers
> (`EBT`), and `UL2` multi-denoiser causal/bidirectional objectives. No
> multi-node latent-pretraining run is qualified here.

Standard autoregressive next-token prediction (`NTP`) forces two severe
structural couplings onto intelligence:

1. **Fixed compute per surface token:** Predicting `" Paris"` after `"The capital
   of France is"` and predicting the decisive lemma step of a hard mathematical
   proof both receive **identical $2 N_{\text{act}}$ FLOPs** during pretraining,
   and every intermediate reasoning thought in post-training must be projected
   through a discrete softmax bottleneck into English subwords!
2. **Uniform fine-grained reconstruction tax:** Every predictable byte of
   boilerplate syntax or background video texture consumes full backbone depth,
   and pixel/token cross-entropy penalizes perceptually/semantically equivalent
   phrasings unless probability mass is split across every surface realization.

Five frontier pretraining paradigms break those couplings cleanly.

---

## 1. Looped Latent-Thought Pretraining (`Huginn` / Recurrent-Depth Pretraining)

In [chapter 267](ch267-a-looped-moe-transformer.md) (`Inkling 2 Mini`) and
[chapter 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md), we
examined fixed-pass weight sharing ($K = 3$) primarily for parameter-memory
efficiency. **Variable-Depth Latent-Thought Pretraining** (`Geiping et al. / Huginn`,
`Coconut`, `Quiet-STaR`) turns recurrence into an **adaptive continuous reasoning
space trained end-to-end from step 0**:

### 1.1 Prelude $\to$ Variable-$K$ Recurrent Core $\to$ Coda Architecture

Partition the network into three distinct modules:
1. **Prelude $E_\theta$ ($L_p$ layers, run once):** Encodes input tokens $x_{1..T}$
   into static context embeddings $e_t = E_\theta(x_{\le t}) \in \mathbb{R}^d$.
2. **Recurrent Reasoning Core $R_\theta$ ($L_r$ layers, unrolled $K$ steps in
   continuous latent space!):** Initialize latent thought state
   $z_t^{(0)} \sim \mathcal{N}(0, \sigma_0^2 I)$ (or learned init vector). At
   each silent recurrent iteration $k = 1, \dots, K$, fuse the persistent input
   anchor $e_t$ with the evolving latent state $z_t^{(k-1)}$ via an **input-injection
   adapter** $A_\theta([z_t^{(k-1)}; e_t])$ (crucial so deep $K \to 32$ steps
   never forget $e_t$ and converge toward a path-independent fixed point $z_t^*$!):
   $$z_t^{(k)} = R_\theta\!\big(\operatorname{RMSNorm}(W_{\text{inj}}[z_t^{(k-1)}; e_t]),\; \text{KV}_{\le t}^{(k)}\big)$$
3. **Coda / Head $C_\theta$ ($L_c$ layers, run once):** Projects final latent
   thought $z_t^{(K)}$ to next-token logits $\hat{y}_t = C_\theta(z_t^{(K)})$.

```text
  x_t ──► Prelude E_theta (L_p) ──► Anchor e_t ───────────────────────┐
                                        │  (injected every step!)     │
                                        ▼                             │
          z_t^(0) ──► [ Core R_theta (L_r) ] ──► z_t^(1) ──► ... ──► z_t^(K) ──► Coda C_theta ──► p(x_{t+1})
                       ▲__________________|  (K ~ Poisson/LogNormal during pretraining!)
```

### 1.2 Training Without $K\times$ Activation Memory or Fixed-$K$ Overfitting

If you pretrain with a constant loop count $K = 8$, the model treats the 8 loops
as an **unrolled 8-stage pipeline**—running $K = 16$ at test time diverges wildly!
Two training mechanisms enforce genuine **anytime iterative refinement** where
validation BPB improves monotonically for $K \in \{1, 2, 4, 8, 16, 32, 64\}$:

1. **Randomized Log-Normal Loop Sampling:** On every pretraining step, sample the
   unroll count randomly from a heavy-tailed integer distribution centered at mean
   $\bar{K}$:
   $$\tau \sim \mathcal{N}\!\left(\ln \bar{K} - \tfrac{1}{2}\sigma_K^2,\; \sigma_K^2\right), \qquad K = \min\!\big(K_{\max},\; \max(1, \lfloor e^\tau \rceil)\big)$$
   Because the coda $C_\theta$ never knows which iteration $K$ will be read out,
   $R_\theta$ is forced to maintain a **valid, progressively refined solution** in
   $z_t^{(k)}$ at *every* iteration $k$!
2. **Truncated Backprop Through Depth (`k_bptt` Steps) / 1-Step Phantom Gradient:**
   Run the first $K - k_{\text{bptt}}$ recurrent passes under `stop_gradient`
   (`0 B` saved intermediate activations!) and backpropagate exact gradients only
   through the final $k_{\text{bptt}} \in \{4, 8\}$ iterations! Under contractive
   fixed-point Jacobian spectral radius $\rho(\partial R_\theta / \partial z) < 1$
   (enforced via Peri-LN / Sinkhorn mHC norms), truncated `k_bptt = 8` matches
   full-$K$ gradients exponentially closely while capping activation HBM cleanly.
3. **Cross-Position KV Sharing Across Loops:** In causal attention inside $R_\theta$,
   iteration $k$ at position $t$ attends to the **latest converged KV cache** of
   past positions $< t$ (using a 2-pass Jacobi/Gauss-Seidel KV refresh during
   parallel training so inference requires storing only **1** final KV state per
   core layer rather than $K$ copies!).

---

## 2. Hierarchical Patch-Level Training (`PLT`) and Concept Autoregression (`LCM`)

### 2.1 **Patch-Level Training (`PLT`)**: `2×` Pretraining Speedup With Zero Final Loss Gap

During the first `60%–75%` of pretraining (`Stage 1A`), adjacent tokens contain
high local redundancy. **Patch-Level Training (`Pagnoni / Byte-Patch / Kimi-PLT`)**
trains the heavy $L$-layer trunk at **$P\times$ coarser sequence resolution**
($P = 2$ or $4$) and anneals cleanly to $P = 1$ token resolution in `Stage 1B`:

1. **Local Patch Encoder ($1\text{–}2$ lightweight layers):** Groups every $P = 4$
   tokens $(x_{4j}, \dots, x_{4j+3})$ (or entropy-delimited byte patches as in
   `BLT`, [chapter 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md))
   into one $d$-dim patch vector $u_j \in \mathbb{R}^d$.
2. **Heavy Trunk on $T/P$ Patches:** Executes `90%` of model parameters on sequence
   length $T / 4$—cutting trunk FLOPs by **$4\times$** and quadratic attention
   FLOPs by **$16\times$**!
3. **Local Autoregressive Patch Decoder ($1\text{–}2$ layers):** Conditioned on
   previous patch trunk state $h_{j-1}^{\text{trunk}}$, autoregressively predicts
   the 4 exact fine-grained tokens $(x_{4j}, \dots, x_{4j+3})$ under exact
   token-level cross-entropy!
4. **Resolution Annealing (`P = 4 → P = 1`):** For the final `25%–30%` of tokens,
   set patch size $P = 1$ (identity pooling) so every trunk layer sharpens full
   token-by-token resolution—matching a `100%` $P=1$ model at **`~50%–60%` of the
   total pretraining FLOPs**!

### 2.2 Sentence / Concept-Space Diffusion Autoregression (`LCM` & `MAR`)

Instead of predicting discrete tokens at all inside the trunk, **Large Concept
Models (`LCM`)** and **Masked Autoregressive (`MAR`)** heads predict **continuous
semantic or perceptual latents** $c_j \in \mathbb{R}^{d_c}$ (such as multilingual
`SONAR` sentence embeddings across `200` languages/speech, or continuous image/audio
latents) via a lightweight **per-slot conditional flow-matching / diffusion MLP**:

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t_{\text{fm}} \sim \mathcal{U}(0,1),\; \epsilon \sim \mathcal{N}(0,I)} \Big\| v_\theta\!\big((1 - t_{\text{fm}})\epsilon + t_{\text{fm}} c_j,\; t_{\text{fm}},\; h_{j-1}^{\text{trunk}}\big) - (c_j - \epsilon) \Big\|_2^2$$

Eliminating the massive $[d, V]$ softmax head removes quantization artifacts on
continuous modalities and lets a `7B` trunk plan entire `2,048`-sentence documents
(`~50,000` words!) in `2,048` concept steps.

---

## 3. Joint-Embedding Predictive Architectures (`I-JEPA` / `V-JEPA 2`) & Collapse Math

For high-bandwidth physical world models (video, robotics sensors, 3D geometry in
[Parts XVI–XVIII](ch156-a-spectral-neural-operator.md)), reconstructing raw pixels
or noisy lidar points wastes `80%` of model capacity predicting stochastic leaf
motion, camera grain, and compression artifacts.

**Joint-Embedding Predictive Architectures (`LeCun / Assran / Bardes`)** predict
the **latent representation of masked target spatio-temporal blocks** $y_b = f_{\bar{\theta}}(x_{\text{target}, b})$
from visible context blocks $z_{\text{ctx}} = f_\theta(x_{\text{ctx}})$ plus
positional mask queries $m_b$ via a narrow predictor $g_\phi$:

$$\mathcal{L}_{\text{JEPA}}(\theta, \phi) = \frac{1}{|B|} \sum_{b \in B} \Big\| \operatorname{L2Norm}\!\big(g_\phi(z_{\text{ctx}}, m_b)\big) - \operatorname{stop\_grad}\!\Big(\operatorname{L2Norm}\!\big(f_{\bar{\theta}}(x_{\text{target}, b})\big)\Big) \Big\|_1$$

where target encoder weights $\bar{\theta}$ track context encoder $\theta$ via
exponential moving average $\bar{\theta}_{t+1} \leftarrow \tau_t \bar{\theta}_t + (1 - \tau_t)\theta_{t+1}$
($\tau_t$ annealed `0.996 → 1.0`).

### Preventing Constant Collapse Without Contrastive Negative Pairs (`VICReg` Guard)

Why doesn't $f_\theta(x) \equiv \mathbf{c}$ collapse to a trivial constant vector
giving $\mathcal{L}_{\text{JEPA}} = 0$?
1. **Asymmetric predictor + EMA dynamics (`BYOL` / `JEPA`):** When $\phi$ adapts
   faster than $\bar{\theta}$ with `stop_grad` + `LayerNorm`, constant collapse is
   dynamically unstable—*unless* LR spikes or masking is too easy (`single-patch`
   masks allow trivial local boundary interpolation!). **Multi-block large-aspect
   spatio-temporal tube masking (`75%–90%` masked in video!)** is mandatory.
2. **Explicit Variance-Covariance (`VICReg` / `SIGReg`) Safety Term:** Adding two
   tiny batch-statistics regularizers on unnormalized representations $Z \in \mathbb{R}^{B \times d}$
   makes dimensional collapse **mathematically impossible**:
   $$\mathcal{R}_{\text{var}}(Z) = \frac{1}{d}\sum_{j=1}^d \max\!\big(0,\; \gamma_{\min} - \sqrt{\operatorname{Var}(Z_{:,j}) + \epsilon}\big), \qquad \mathcal{R}_{\text{cov}}(Z) = \frac{1}{d}\sum_{i \ne j} \operatorname{Cov}(Z)_{ij}^2$$
   $\mathcal{R}_{\text{var}}$ forces every feature dimension's std above $\gamma_{\min} = 1$,
   and $\mathcal{R}_{\text{cov}}$ decorrelates off-diagonal feature pairs so the
   representation spans the full $d$-dimensional subspace!

```jai
// Exact VICReg variance hinge regularizer preventing latent representation collapse
vicreg_variance_loss :: (z_col_var: []f64, gamma_floor: f64, eps: f64) -> f64 {
    if z_col_var.count == 0 { return 0.0; }
    acc: f64 = 0.0;
    for j: 0..<z_col_var.count {
        std_j := sqrt(z_col_var[j] + eps);
        if std_j < gamma_floor {
            acc += (gamma_floor - std_j);
        }
    }
    return acc / f64(z_col_var.count);
}
```

---

## 4. `UL2` Mixture-of-Denoisers and Dual Causal / Prefix-LM Pretraining

Pure causal decoders (`[1..T]` lower-triangular mask) have one structural weakness
on encoder-heavy tasks (bidirectional embedding retrieval in [chapter 54](ch054-search-the-coax-book.md),
reranking, and masked block-diffusion initialization in [chapter 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)):
token $x_1$ never sees token $x_{50}$!

Mixing **`UL2` Mode-Switched Denoising (`5%–15%` of pretraining rows)** into a
single decoder backbone unlocks native bidirectional + infill + causal capability
from one set of weights:
- **`[S]` Causal / Prefix-LM Mode (`85%`–`90%`):** Standard causal mask (or
  bidirectional attention over prompt prefix $[1..P]$ followed by causal decode on
  $[P+1..T]$, directly matching Psionic's `System One` decision mask in
  [chapter 12](ch012-decisions-have-a-different-mask.md)!).
- **`[R]` Regular Span Corruption (`5%`):** Mask `15%` of tokens with short spans
  (`mean = 3` tokens), predicting `[sentinel_k] span_k` at the tail.
- **`[X]` Extreme Denoising (`5%`):** Mask `50%` of tokens or long `>= 32`-token
  blocks, bridging smooth transition into `DFlash-2` block-diffusion drafting
  ([chapter 328](ch328-parallel-block-diffusion-dflash2-and-speculation-control.md))
  and FIM code editing!

---

## Acceptance checks and independent evidence

- **Anytime looped-depth monotonicity:** Training a 6-layer (`1 + 4×K + 1`) toy
  recurrent-depth model with Log-Normal $K \in [1, 16]$ ($\bar{K} = 4$) and
  `k_bptt = 4` achieves monotonically decreasing validation loss across test-time
  $K = 1 \to 2 \to 4 \to 8 \to 12$, whereas a fixed-$K=4$-trained baseline
  diverges (`loss +1.5` nats) when evaluated at $K = 8$.
- **`PLT` (`P=4 → P=1`) isoFLOP win:** At fixed total training FLOPs, a `70%`
  $P=4$ + `30%` $P=1$ schedule processes `1.9x` more tokens and beats pure $P=1$
  pretraining by `>= 0.03` BPB on held-out prose.
- **`JEPA` + `VICReg` rank preservation:** `vicreg_variance_loss` + off-diagonal
  covariance penalty keeps effective representation rank (`exp(entropy of singular
  values)`) above `0.75 * d` across `5,000` steps while an unregularized predictor
  with `1`-patch masks collapses to rank `< 3`.
