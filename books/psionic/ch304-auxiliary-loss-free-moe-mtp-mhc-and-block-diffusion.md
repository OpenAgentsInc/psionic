# 304. Auxiliary-loss-free MoE, Multi-Token Prediction, mHC and block diffusion

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 303](ch303-sparse-moe-routing-multi-token-and-recurrent-depth.md)
> into exact failure modes of classic MoE auxiliary losses vs. bias-updated
> aux-loss-free routing, fine-grained + shared MoE capacity equations,
> Mixture-of-Depths static routing, sequential Multi-Token Prediction (MTP)
> gradient flows, Manifold Hyper-Connections (mHC) Birkhoff Sinkhorn-Knopp
> projection proofs, Peri-LN/QK-Norm/z-loss stability, and masked discrete /
> block-diffusion language model ELBOs. No live multi-hundred-billion MoE run
> is qualified here.

Scaling dense Transformers hits an economic wall because FLOPs per token scale
linearly with knowledge capacity. This chapter specifies the exact mechanisms
that decouple **parameter capacity, layer depth, supervision density, and
generation order** from dense per-token FLOPs — without sacrificing training
stability.

## 1. Auxiliary-loss-free MoE routing and fine-grained shared experts

Given $E$ routed experts (e.g. $E = 256$, each with fine-grained hidden width
$d_{\text{exp}} = \frac{1}{8} d_{\text{dense}}$) plus $E_s = 1$ or $2$
always-active **shared experts**, let $K = 8$ be the active routed count per
token. Classic Switch/Mixtral MoE adds a differentiable balance penalty:

$$\mathcal{L}_{\text{aux}} = \alpha_{\text{aux}} E \sum_{i=1}^E f_i P_i$$

**Why $\mathcal{L}_{\text{aux}}$ hurts quality:** Its gradient pushes router
logits away from semantically optimal specialization on *every single token*,
creating a destructive interference floor between cross-entropy and load
balance.

**Auxiliary-loss-free bias balancing (DeepSeek-V3):** Remove the batch-level
gradient term entirely and decouple **selection affinity** from **combining
weight**:

1. Compute raw affinity scores using sigmoid (not softmax, preventing zero-sum
   competition between co-active experts!): $s_{t,i} = \sigma(u_t^\top e_i)$.
2. Select top-$K$ experts using a **non-differentiable dynamic bias** $b_i$:
   $$\mathcal{T}_t = \text{TopK}_i\!\left(s_{t,i} + b_i,\; K\right)$$
3. Compute output strictly from the **unbiased** normalized affinities:
   $$g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}}, \qquad y_t = \sum_{s=1}^{E_s} \text{FFN}_s^{\text{shared}}(u_t) + \sum_{i \in \mathcal{T}_t} g_{t,i}\,\text{FFN}_i^{\text{routed}}(u_t)$$
4. After each optimizer step, compute actual expert token counts $c_i$ across
   the global batch ($\bar{c} = \frac{B T K}{E}$) and update biases out-of-band:
   $$b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{c} - c_i)$$
   with $\gamma = 10^{-3}$ during Stage 1 and $\gamma = 0$ during Stage 3
   cooldown (freezing routing boundaries cleanly). Add only a tiny
   *sequence-level* balance guard ($\alpha_{\text{seq}} = 10^{-4}$) so no
   individual sequence collapses onto a single expert during inference.

**Node-limited routing (for Expert Parallelism, [chapter 316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md)):**
Group the $E$ experts across $N_{\text{nodes}}$ nodes; select only the top-$M$
nodes (e.g. $M = 4$) by sum of top-2 expert affinities per node, then pick
top-$K$ experts strictly within those $M$ nodes — putting a hard mathematical
cap on cross-node InfiniBand `AllToAll` traffic per token!

## 2. Mixture-of-Depths (MoD) and looped recurrent depth

- **Mixture-of-Depths (MoD):** For alternating layers, compute a scalar per-token
  router weight $r_t = w_r^\top h_t$, take the top-$C$ quantile across the
  sequence (exact capacity $k = \lfloor C \cdot T \rfloor$, guaranteeing **static
  contiguous tensor shapes** with zero dynamic padding waste!), run the heavy
  attention + FFN block strictly on those $k$ gathered tokens, and scatter-add
  them back scaled by $\sigma(r_t)$ (`h_t' = h_t + σ(r_t) Block(h_t)`). Note:
  causal inference cannot peek ahead at sequence quantiles, so add an auxiliary
  binary classifier predicting whether $r_t$ exceeds the running quantile
  threshold for $O(1)$ autoregressive decode routing.
- **Looped / latent-depth recurrence:** Tie a core stack of $L_B$ layers and
  iterate $R$ loops per token ([chapter 267](ch267-a-looped-moe-transformer.md),
  [chapter 282](ch282-extend-olmicro-beyond-its-baseline.md)), injecting pass
  embedding $p_r$ and original input skip $x_0$ via zero-initialized residual
  gates (`h^{(r+1)} = h^{(r)} + gate_r * Core(h^{(r)} + p_r + proj(x_0))`).
  Compute scales as $R \cdot L_B$ while weight HBM stays fixed at $L_B$,
  enabling dynamic test-time depth allocation on hard reasoning tokens!

## 3. Sequential Multi-Token Prediction (MTP) heads

Rather than independent parallel heads (which cannot condition token $t+2$ on
token $t+1$ cleanly), chain $D$ sequential lightweight prediction blocks
($D = 1..4$) on top of trunk hidden state $h_t^{(0)}$:

$$h_t^{(k)} = \text{TransformerBlock}_k\!\left(W_k^{\text{proj}}\!\left[\text{RMSNorm}(h_t^{(k-1)}) \;\|\; \text{RMSNorm}(E[x_{t+k}])\right]\right)$$

Every depth $k \in \{1, \dots, D\}$ **shares** the trunk embedding matrix $E$
and output LM head $W_{\text{out}}$, minimizing parameter overhead, and adds
$\frac{\lambda_{\text{MTP}}}{D}\sum_{k=1}^D \mathcal{L}_{\text{CE}}(W_{\text{out}} h_t^{(k)},\; x_{t+k+1})$
to the training loss. During training, MTP forces trunk state $h_t^{(0)}$ to
encode multi-step lookahead structure; during serving, the MTP modules operate
out-of-the-box as a native `K = D`-step speculative drafter achieving `75–85%`
acceptance rates!

## 4. Manifold Hyper-Connections (mHC) and Birkhoff stability proof

Unconstrained Hyper-Connections widen the single residual stream $x \in \mathbb{R}^d$
into $n$ parallel lanes $X \in \mathbb{R}^{n \times d}$ (`n = 4`) mixed by
learned matrices $H_\ell^{\text{res}} \in \mathbb{R}^{n \times n}$,
$H_\ell^{\text{pre}}, H_\ell^{\text{post}} \in \mathbb{R}^{1 \times n}$:

$$X_{\ell+1} = H_\ell^{\text{res}} X_\ell + (H_\ell^{\text{post}})^\top \mathcal{F}_\ell\!\left(H_\ell^{\text{pre}} X_\ell\right)$$

**The stability bug of raw Hyper-Connections:** Multiplying $L = 64$
unconstrained matrices $\prod_{\ell=1}^L H_\ell^{\text{res}}$ causes
exponential signal gain explosion (spectral radius `> 1`, triggering severe
loss spikes above 3B scale).

**Manifold Hyper-Connections (mHC) fix:** Project $H_\ell^{\text{res}}$ onto
the **Birkhoff polytope** $\mathcal{B}_n$ of **doubly stochastic matrices**
(all entries $\ge 0$, every row sums to `1`, every column sums to `1`) via
$M = 20$ fast Sinkhorn-Knopp alternating row/column normalizations on
$\exp(\tilde{H}_\ell^{\text{res}})$, and constrain $H_\ell^{\text{pre}}, H_\ell^{\text{post}} \ge 0$
via sigmoid!

**Why this guarantees stability:** By the Birkhoff–von Neumann theorem, every
doubly stochastic matrix is a convex combination of permutation matrices and
has **spectral norm $\|H_\ell^{\text{res}}\|_2 \le 1$** — and the product of
any number of doubly stochastic matrices remains doubly stochastic! Thus
composite residual propagation across `100+` layers is **strictly
non-expansive** (`max singular value <= 1.0`) while preserving rich multi-lane
feature mixing!

```jai
MhcLayerContract :: struct {
    lanes:             u8;     // n = 4 parallel residual streams
    sinkhorn_iters:    u8;     // M = 20 alternating row/col normalizations
    pre_gate_nonneg:   bool;   // sigmoid(H_pre) >= 0
    post_gate_nonneg:  bool;   // 2 * sigmoid(H_post) >= 0
    use_qk_norm:       bool;   // mandatory per-head RMSNorm on Q and K
    use_peri_ln:       bool;   // RMSNorm before AND after sub-block
    logit_softcap:     f32;    // 0.0 = off, 30.0 = output tanh cap
    z_loss_alpha:      f32;    // 1e-4 output, 1e-3 router
}
```

## 5. Masked discrete and block-diffusion language models

Autoregressive decoding generates strictly 1 token per forward pass. **Masked
discrete diffusion LMs** (MDLM / LLaDA) and **Block Diffusion LMs (BD3-LM)**
enable parallel multi-token generation and arbitrary-order infilling:

1. **Absorbing-state masked diffusion ELBO:** Sample noise level $t \sim U(0, 1)$,
   independently replace each token with `<MASK>` with probability $t$, run a
   bidirectional Transformer to predict clean tokens at masked positions, and
   minimize the exact continuous-time negative ELBO:
   $$\mathcal{L}_{\text{MDLM}} = \mathbb{E}_{t \sim U(0,1)}\!\left[-\frac{1}{t} \sum_{i : x_t^{(i)} = \text{MASK}} \log p_\theta\!\left(x_0^{(i)} \mid x_t\right)\right]$$
2. **Block diffusion (bridging AR + diffusion):** Partition sequence $x$ into
   blocks of length $B$ (`B = 16` or `32`). Apply **causal masking across
   blocks** (enabling exact prefix KV caching and arbitrary-length generation!)
   and **bidirectional absorbing diffusion inside each block** (allowing parallel
   unmasking of `4–8` high-confidence tokens per forward step via confidence-ordered
   remasking!).

## 6. Worked aux-loss failure example, mHC Sinkhorn Coax kernel & block-diffusion sampler

**Concrete 2-expert counterexample showing why classic $\mathcal{L}_{\text{aux}}$ corrupts specialization:**
Suppose a corpus is `80%` English prose and `20%` formal math, and a 2-expert
`top-1` layer has cleanly specialized Expert 1 to prose and Expert 2 to math.
- Optimal semantic routing assigns $f_1 = 0.80, P_1 = 0.80$ and
  $f_2 = 0.20, P_2 = 0.20$.
- Classic auxiliary loss evaluates $2 \cdot (0.80^2 + 0.20^2) = 2 \cdot 0.68 = \mathbf{1.36}$
  (vs. minimum `1.00` at `50/50`), applying a perpetual nonzero gradient
  $\frac{\partial \mathcal{L}_{\text{aux}}}{\partial z_1} > 0$ that **forces
  30% of English prose tokens into the math expert** on every step!
- Under **aux-loss-free bias routing**, only the non-differentiable selection
  threshold $b_2 - b_1$ shifts gently until Expert 2 handles rarer literary/structured
  prose alongside math (`50/50` hardware load), while the **combining gate
  $g_{t,i}$ and router weights $e_i$ suffer zero auxiliary gradient distortion**!

**4-lane Manifold Hyper-Connection (mHC) Sinkhorn-Knopp projection in Coax:**

```jai
// Projects unconstrained 4x4 logits onto the Birkhoff polytope of doubly
// stochastic matrices (row sums == 1, col sums == 1, ||P||_2 <= 1).
sinkhorn_birkhoff_4x4 :: (logits: [16]f32, iters: int, out_p: *[16]f32) {
    m_max: f32 = logits[0];
    for i: 1..<16 { if logits[i] > m_max { m_max = logits[i]; } }
    p: [16]f32;
    for i: 0..<16 { p[i] = exp(logits[i] - m_max) + 1.0e-12; }
    for step: 0..<iters {
        // Row normalization
        for r: 0..<4 {
            rs := p[r*4+0] + p[r*4+1] + p[r*4+2] + p[r*4+3];
            inv := 1.0 / rs;
            for c: 0..<4 { p[r*4+c] *= inv; }
        }
        // Column normalization
        for c: 0..<4 {
            cs := p[0*4+c] + p[1*4+c] + p[2*4+c] + p[3*4+c];
            inv := 1.0 / cs;
            for r: 0..<4 { p[r*4+c] *= inv; }
        }
    }
    <<out_p = p;
}
```

**Confidence-ordered parallel unmasking for Block Diffusion (`B = 16`):**
Within block $b$ initialized to `16` `<MASK>` tokens (conditioning on exact
cached KV from blocks `< b`):
1. Run 1 bidirectional forward pass over the `16`-token block to obtain
   predictive distributions $p_\theta(x^{(i)} \mid x_{\text{masked}})$ and
   top-1 confidences $c_i = \max_v p_\theta(v \mid x_{\text{masked}})$ at all
   remaining masked positions.
2. Unmask **all** positions with $c_i \ge \tau_{\text{conf}}$ (e.g. `0.90`), or
   at least the top-$k$ (`k = 2..4`) highest-confidence positions if none exceed
   $\tau_{\text{conf}}$ — resolving easy syntax tokens in parallel (`3–5` steps
   total for a `16`-token block!) before committing the finished block into the
   causal KV cache.

## Acceptance checks and independent evidence

- **Aux-loss-free MoE balance & zero-gradient bias:** Verify `∂L / ∂b_i == 0`
  identically, max/mean load ratio stays `< 1.15` over 5,000 steps on 64
  experts, and node-limited top-$M$ routing never sends any token to `> M`
  nodes.
- **mHC Birkhoff invariant:** After 20 Sinkhorn-Knopp steps, every row sum,
  column sum, and the composite product $\prod_{\ell=1}^{64} H_\ell^{\text{res}}$
  satisfies `|sum - 1.0| < 1e-5` and spectral norm `<= 1.0 + 1e-5`.
- **MTP & Block Diffusion exactness:** Sequential MTP (`D = 2`) matches
  finite-difference gradients to `1e-6`; block-diffusion training attention
  mask isolates block $b$ strictly from clean tokens in blocks $> b$ while
  allowing full bidirectional conditioning within noisy block $b$ and clean
  prefix blocks `< b`.
