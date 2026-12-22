# 291. Data attribution, influence functions, memorization physics and grokking

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> pretraining data attribution, memorization-control, differential-privacy, and
> circuit-emergence mechanics: Kronecker-factored and Johnson-Lindenstrauss
> sketched influence functions (`EK-FAC` / `TRAK`), gradient-aligned online data
> valuation (`LESS` / `MATES`), exact $k$-eidetic verbatim memorization scaling
> laws, **Goldfish Loss** deterministic token masking, `O(1)`-memory **Ghost
> Clipping** for `DP-SGD`, and **grokking / induction-head** phase-transition
> telemetry. No trillion-token attribution index is qualified here.

Deduplication ([chapter 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md))
and static rubric classifiers ([chapter 290](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md))
answer *"does this document look clean in isolation?"* They cannot answer the
three deeper questions that govern frontier pretraining runs:

1. **Causal data attribution:** *Which specific pretraining shards caused this
   validation loss improvement—or caused this factual hallucination, backdoor,
   or step-42,000 gradient spike?*
2. **Memorization vs. generalization:** *When does repeating or training on a
   sequence cause verbatim regurgitation of copyrighted/private text, and how do
   we mathematically suppress verbatim memorization without hurting downstream
   reasoning?*
3. **Phase transitions & grokking:** *Why do in-context learning (`ICL`), modular
   algorithmic composition, and multi-hop reasoning emerge abruptly after
   billions of seemingly flat-loss tokens—and how can telemetry tell at `2%` of
   training whether a new architecture's circuits are forming or permanently
   stalled?*

---

## 1. Scalable Pretraining Data Attribution (`EK-FAC` Influence, `TRAK` & `LESS`)

### 1.1 Exact Counterfactual Leave-One-Out Influence and the Gauss-Newton Hessian

Let $\theta^* = \arg\min_\theta \frac{1}{N_{\text{doc}}} \sum_{i=1}^{N_{\text{doc}}} \ell(z_i; \theta)$
denote parameters converged (or evolved across a training window) on corpus
$\mathcal{D}$. Upweighting training document $z_i$ by infinitesimal $\epsilon$
shifts the optimum at first order by the classic Cook-Weisberg / Koh-Liang
**influence vector**:

$$\frac{d\theta^*}{d\epsilon}\bigg|_{\epsilon=0} = -H_{\theta^*}^{-1} \nabla_\theta \ell(z_i; \theta^*)$$

Applying the chain rule to a target validation example (or failure canary)
$z_{\text{val}}$ gives the first-order counterfactual loss change from *removing*
$z_i$:

$$\mathcal{I}(z_i \to z_{\text{val}}) \;\approx\; \nabla_\theta \ell(z_{\text{val}}; \theta^*)^\top \big(G + \lambda I\big)^{-1} \nabla_\theta \ell(z_i; \theta^*)$$

where $H_{\theta^*}$ is replaced on non-convex neural networks by the positive
semi-definite **Generalized Gauss-Newton (`GGN`) / Fisher matrix**
$G = \mathbb{E}_{x, y \sim p_\theta}[\nabla_\theta \log p_\theta(y\mid x)\nabla_\theta \log p_\theta(y\mid x)^\top]$
with damping $\lambda > 0$ controlling trust-region curvature.

### 1.2 Why Naive Influence Fails at `70B`—and How `EK-FAC` + `JL` Sketching Solves It

For $P = 7 \times 10^{10}$ parameters, $G \in \mathbb{R}^{P \times P}$ has
$4.9 \times 10^{21}$ entries (`impossible`), and storing raw gradients for $10^9$
documents is equally impossible. Two orthogonal reductions make pretraining
attribution tractable on real clusters:

1. **Eigenvalue-Corrected Kronecker-Factored Approximate Curvature (`EK-FAC`):**
   For linear layer $Y = X W^\top$ ($W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$,
   per-token activation $a_t \in \mathbb{R}^{d_{\text{in}}}$ and pre-activation
   gradient $s_t = \nabla_{y_t} \ell \in \mathbb{R}^{d_{\text{out}}}$), the
   per-token weight gradient factors as an outer product $\nabla_W \ell_t = s_t a_t^\top$.
   Approximating activations and backprop sensitivities as statistically
   independent factors the layer's $d_{\text{out}} d_{\text{in}} \times d_{\text{out}} d_{\text{in}}$
   Fisher block into two small Kronecker factors:
   $$G_W \approx A \otimes S, \qquad A = \mathbb{E}[a a^\top] = Q_A \Lambda_A Q_A^\top, \qquad S = \mathbb{E}[s s^\top] = Q_S \Lambda_S Q_S^\top$$
   Rather than using $\Lambda_A \otimes \Lambda_S$ directly (which misestimates
   diagonal variance inside the eigenbasis), **`EK-FAC`** computes the **exact
   second-moment diagonal $\Sigma_{ij} = \mathbb{E}\big[((Q_S^\top s)_i (Q_A^\top a)_j)^2\big]$**
   in the Kronecker eigenbasis $(Q_A \otimes Q_S)$! Inverting $(G_W + \lambda I)$
   now costs only two small matrix multiplies of size $d_{\text{in}}^2$ and
   $d_{\text{out}}^2$:
   $$(G_W + \lambda I)^{-1} \operatorname{vec}(\nabla_W \ell) \;\approx\; Q_S \left( \frac{(Q_S^\top (\nabla_W \ell) Q_A)_{ij}}{\Sigma_{ij} + \lambda} \right) Q_A^\top$$

2. **Fast Johnson-Lindenstrauss (`JL`) CountSketch / Rademacher Projection (`TRAK` / `LESS`):**
   Even preconditioned gradients cannot be stored at $P = 70\text{B}$ per
   document. By the **Johnson-Lindenstrauss Lemma**, projecting gradients with a
   seeded sparse CountSketch + Walsh-Hadamard operator
   $\Pi \in \mathbb{R}^{k \times P}$ ($k \in \{4096, 8192\}$, generated on the
   fly from Philox counters with **zero projection matrix in HBM**!) preserves
   all pairwise inner products within $(1 \pm \varepsilon)$ for
   $k = \mathcal{O}(\varepsilon^{-2} \log N_{\text{doc}})$:
   $$\phi(z_i) = \Pi\,(G + \lambda I)^{-1/2} \nabla_\theta \ell(z_i) \;\in\; \mathbb{R}^{4096} \quad (\text{`8 KiB` per shard/chunk in `FP16`!})$$
   - **Adam-Trajectory Attribution (`LESS`):** During an actual AdamW/Muon
     pretraining trajectory, the effective step update across checkpoint interval
     $[t_a, t_b]$ uses the **optimizer's own preconditioner** $P_{\text{opt}}(g_i)$
     (e.g., $g_i / (\sqrt{v_t} + \epsilon)$ or $\operatorname{NS}_5(g_i)$) weighted
     by $\eta_t$! Scoring candidate shards by cosine/dot alignment
     $\langle \Pi P_{\text{opt}}(\nabla \ell(z_i)),\; \Pi \nabla \ell(\mathcal{D}_{\text{val}}^{\text{target}})\rangle$
     selects domain-optimal pretraining subsets that beat static classifiers by
     `1.5x–2.5x` data efficiency (`MATES` / `PDS` distill these oracle scores
     into a tiny `100M` BERT scorer so all `10T` tokens can be scored in one pass!).

### Worked `JL` Index Storage Calculation (`10T` Tokens = `5B` Chunks of `2,048` Tokens)

- Full per-chunk `4096`-dim `PQ8` (product-quantized `512 B/chunk`) index over
  `5B` chunks: `2.5 TB` on NVMe (searchable in `< 80 ms` via IVF-PQ to trace exact
  training sources of any hallucination or toxic behavior!).
- Coarse **per-micro-shard** (`1M` tokens = `10M` micro-shards across `10T`
  tokens) exact `FP16` `4096`-dim sketches: `10^7 × 8 KiB = 80 GB`—fits in a
  **single CPU server's RAM**!

---

## 2. Physics of Verbatim Memorization, **Goldfish Loss**, and `DP-SGD` Ghost Clipping

### 2.1 Carlini $(k, p, \ell)$-Eidetic Memorization Scaling Law

A length-$\ell$ suffix $s$ is **extractably memorized** given length-$p$ prefix
$c$ if greedy decoding $\hat{s} = \arg\max p_\theta(\cdot \mid c)$ reproduces $s$
verbatim. Empirically across three orders of magnitude in model size $N$,
duplication count $k_{\text{dup}}$, and prefix length $p$ (`50` to `500` tokens),
extraction probability follows a log-linear logistic law:

$$\operatorname{logit}\big(\mathbb{P}[\text{extract}(c, s)]\big) \;\approx\; \beta_0 + \beta_N \log N + \beta_k \log k_{\text{dup}} + \beta_p \log p - \beta_H H_{\text{intrinsic}}(s \mid c)$$

**Three crucial consequences for pretraining:**
1. **Larger models memorize exponentially faster at `k_dup = 1`:** A `70B` model
   extracts sequences seen **only twice** more often than a `1B` model extracts
   sequences seen **twenty times**! Deduplication (`k_dup -> 1`) is necessary
   but *not sufficient* to prevent verbatim regurgitation of long boilerplate,
   licenses, or sensitive passages.
2. **Late cooldown repetition trap:** Repeating a small high-quality literary or
   news shard `5×` during the low-LR WSD cooldown ([chapter 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md))
   locks verbatim continuations directly into final weights because gradient
   noise $\eta_t \to 0$ no longer blurs sharp sequence minima!

### 2.2 **Goldfish Loss**: Deterministic Hashed Token Dropping (`0%` Verbatim Extraction)

How can a model read a high-value document to learn its **concepts, facts, and
syntax** while becoming mathematically incapable of reproducing `100`-token spans
verbatim?

**Goldfish Loss** (`Hans et al.`) modifies cross-entropy target masking using a
**content-keyed cryptographic hash** over a sliding context window of width
$h_{\text{ctx}}$ (typically $h_{\text{ctx}} = 13$ tokens) with drop modulus
$k_{\text{gf}}$ (typically $k_{\text{gf}} = 4$, dropping `25%` of loss targets):

1. Every token $x_t$ STILL enters the **forward input context** unmodified (so
   attention KV states and semantic representations see intact prose!).
2. However, position $t$ is **excluded from the cross-entropy loss**
   (`loss_mask[t] = 0`) whenever:
   $$\operatorname{SipHash64}\big(\text{key},\; x_{t - h_{\text{ctx}} \,..\, t - 1}\big) \bmod k_{\text{gf}} == 0$$

**Why content-keyed hashing (NOT random dropout!) is essential:**
- If you drop a *fresh random* `25%` of tokens each epoch, seeing a duplicated
  passage `4` times exposes `1 - (3/4)^4 = 68.4%` of every transition, and after
  `10` duplicates the model memorizes `100%` of the sequence!
- Because Goldfish hashes the **local 13-token prefix $x_{t-13..t-1}$**, the
  **exact same `25%` positions** are masked out *every single time* that passage
  appears anywhere on the internet (even inside quoted blocks or shifted offsets!).
- Thus during greedy generation of a memorized span, every $\sim 4$ tokens the
  model hits an **untrained transition** whose conditional entropy forces it to
  paraphrase rather than regurgitate—driving `50`-token verbatim extraction
  rates down to **near-zero (`< 0.1%`)** at only a `+1/(k_gf - 1) = +33%` raw
  token-exposure adjustment and negligible downstream reasoning impact!
- *Selectivity upgrade:* Apply Goldfish masking selectively to **prose/narrative/PII-adjacent
  domains** while leaving formal code syntax and mathematical equations unmasked
  (`domain_apply_goldfish == true`).

```jai
// Deterministic content-addressed Goldfish target mask (zero cross-duplicate leakage)
goldfish_keep_target :: (tokens: []u32, pos: int, ctx_width: int, k_modulus: u64, salt: u64) -> bool {
    if k_modulus <= 1 || pos < ctx_width { return true; }
    // FNV-1a / SipHash-style mixing over the exact preceding ctx_width tokens
    h: u64 = 0xcbf29ce484222325 ^ salt;
    for i: (pos - ctx_width)..<pos {
        h = (h ^ u64(tokens[i])) * 0x100000001b3;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccd;
    h ^= h >> 33;
    return (h % k_modulus) != 0;
}
```

### 2.3 Differentially Private Pretraining / Mid-Training: `O(1)`-Memory **Ghost Clipping**

When pretraining or mid-training on regulated private corpora under $(\varepsilon, \delta)$-Differential
Privacy (`DP-SGD`), every individual sequence $b \in \{1, \dots, B\}$ must have
its parameter gradient clipped to $L_2$ norm $C_{\text{clip}}$ *before* adding
calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C_{\text{clip}}^2 I)$:

$$\tilde{G} = \frac{1}{B}\left(\sum_{b=1}^B \operatorname{clip}\!\big(\nabla_\theta \ell_b,\; C_{\text{clip}}\big) + \mathcal{N}\big(0, \sigma^2 C_{\text{clip}}^2 I\big)\right)$$

Materializing $B$ separate `[d_out, d_in]` weight gradients would multiply HBM
by $B\times$ (`OOM` immediately!). **Ghost Clipping (`Li et al.`)** computes exact
per-sequence Frobenius norms $\|\nabla_W \ell_b\|_F$ in **two lightweight passes
without ever instantiating per-sample weight gradients**:
- For sequence $b$ with activations $A_b \in \mathbb{R}^{T \times d_{\text{in}}}$
  and output sensitivities $S_b \in \mathbb{R}^{T \times d_{\text{out}}}$, note
  the trace identity:
  $$\|\nabla_W \ell_b\|_F^2 = \|S_b^\top A_b\|_F^2 = \operatorname{tr}\!\big((A_b A_b^\top)(S_b S_b^\top)\big) = \sum_{t=1}^T \sum_{t'=1}^T (a_{b,t}^\top a_{b,t'})(s_{b,t}^\top s_{b,t'})$$
- At $T \le 2048 \ll d_{\text{in}}, d_{\text{out}}$ (or via Flash-tiled inner
  products `GhostClip-v2`), computing $[T, T]$ Gram matrices costs negligible
  memory, yields the exact global norm $\|\nabla_\theta \ell_b\|_2$, rescales
  upstream loss $\tilde{\ell}_b = \min(1, C_{\text{clip}} / \|\nabla_\theta \ell_b\|_2) \ell_b$,
  and executes **one standard batched backward GEMM** for `dW`!

---

## 3. Grokking, Simplicity Bias, and Induction-Head Phase Transitions

### 3.1 Why Grokking Happens—and Why Weight Decay + Noise Govern Circuit Speed

In **grokking** (`Power et al.`, `Nanda et al.`, `Liu / OmniGrok`), a network
drives training loss to `~0` quickly via a high-parameter-norm **lookup/memorization
circuit** $\mathcal{C}_{\text{mem}}$, sits at random validation accuracy for
thousands of steps, and then abruptly transitions to `100%` validation accuracy
as a lower-norm **algorithmic circuit** $\mathcal{C}_{\text{alg}}$ (e.g., modular
Fourier multiplication + trigonometric identity) overtakes $\mathcal{C}_{\text{mem}}$
under decoupled weight decay $\lambda$:

- **The norm-efficiency mechanism:** Suppose both $\mathcal{C}_{\text{mem}}(\theta)$
  and $\mathcal{C}_{\text{alg}}(\theta)$ achieve near-zero data loss $\mathcal{L}_{\text{CE}} \approx 0$,
  but $\mathcal{C}_{\text{mem}}$ requires parameter norm $\|\theta_{\text{mem}}\|_2 \propto \sqrt{|\mathcal{D}_{\text{train}}|}$
  whereas $\mathcal{C}_{\text{alg}}$ requires constant norm $\|\theta_{\text{alg}}\|_2 = \mathcal{O}(1)$.
- On the zero-loss manifold, gradient descent follows $-\lambda \theta$, sliding
  parameters off the high-norm memorization shell onto the low-norm algorithmic
  attractor on timescale $T_{\text{grok}} \propto \frac{1}{\eta \lambda}$!
- **Pretraining implication:** Setting weight decay $\lambda = 0$ (or decaying
  $\eta_t \to 0$ too early while $\|\theta\|$ is bloated) **freezes the model in
  memorization regimes** and delays compositional multi-step circuit formation!

### 3.2 Tracking the **Induction-Head Phase Transition** Live (`Step 500 → 5,000`)

The single most predictive mechanistic canary during the first `5B–15B` tokens
of pretraining (`Olsson et al.`) is the **two-layer Induction Circuit**:
1. **Layer $\ell_1$ (*Previous-Token Head*):** Position $t'$ attends to $t' - 1$,
   writing token identity $x_{t'-1} = A$ into the residual stream of $x_{t'} = B$.
2. **Layer $\ell_2 > \ell_1$ (*Induction Head*):** When $A$ reappears later at
   position $t$, its query $q_t(A)$ matches key $k_{t'}(\text{prev} = A)$ via
   K-composition $W_Q^{(\ell_2)\top} W_K^{(\ell_2)} W_{OV}^{(\ell_1)}$ and copies
   value $v_{t'}(B) \implies$ predicting $[A][B] \dots [A] \to [B]$ for
   **completely unseen random token sequences**!

**Mandatory Canary Telemetry (`icl_induction_score` every `250` steps):**
- **Macroscopic `ICL` Slope:** Evaluate cross-entropy at token `500` minus token
  `50` on held-out natural documents:
  $$\Delta_{\text{ICL}}(t) = \mathbb{E}\big[\ell_{50}(t) - \ell_{500}(t)\big]$$
  Healthy architectures exhibit a sharp upward **inflection jump** in
  $\Delta_{\text{ICL}}(t)$ around `2B–6B` tokens (`~1,000–3,000` steps).
- **Microscopic Repeated-Random-Block Prefix Score:** Feed `[BOS] r_1 r_2 ... r_64 r_1 r_2 ... r_64`
  where $r_i \sim \text{Uniform}(0, V-1)$ are random tokens *never seen together
  in language*. Measure mean attention weight from position $64 + i$ onto
  position $i + 1$ (`induction_attn_mass`) and mean target probability on the
  second half (`random_copy_acc`).
- **Architectural failure diagnostic:** A depth-1 model, a broken rotary phase
  kernel, or excessive attention logit soft-capping (`cap < 10`) **prevents
  induction heads from forming**, flatlining `random_copy_acc < 5%` at step
  `4,000`—catching a crippled architecture days before downstream benchmarks are
  even runnable!

---

## Acceptance checks and independent evidence

- **`EK-FAC` + `JL` attribution fidelity:** On a 20M-parameter toy transformer
  trained on `10,000` synthetic fact documents + `50` planted contradictory
  poison documents, `4096`-dim `JL`-sketched `EK-FAC` scores rank `>= 45 / 50`
  planted poison documents in the bottom `1%` of influence on clean validation
  facts (Spearman $\rho \ge 0.85$ vs. exact leave-group-out retraining).
- **Goldfish Loss verbatim suppression:** Planting a unique 128-token canary
  string `20` times in a toy pretraining corpus yields `100%` greedy suffix
  extraction under standard cross-entropy vs. `0%` exact 64-token extraction
  under `goldfish_keep_target(..., ctx_width=13, k_modulus=4)`, while held-out
  validation BPB differs by `< 0.015` bits/byte.
- **Ghost Clipping exactness:** Per-sample gradient norms computed via `Ghost
  Clipping` Gram traces $[T, T]$ match brute-force loop-over-batch backward
  norms to `< 1e-6` relative error at `O(1)` extra parameter memory.
- **Induction-head phase canary:** On a 4-layer rotary decoder, `random_copy_acc`
  crosses `> 80%` within `2,500` steps, whereas corrupting RoPE pair striding
  trips the step-`3,000` `induction_stalled` alarm automatically.
