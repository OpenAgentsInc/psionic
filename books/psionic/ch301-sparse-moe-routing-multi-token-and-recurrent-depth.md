# 301. Sparse MoE routing, multi-token prediction and depth architectures

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> sparse-capacity, depth-scaling, normalization, and non-autoregressive
> pretraining architectures: top-$k$ Mixture-of-Experts (MoE), auxiliary-loss-free
> load balancing, fine-grained routed plus shared experts, Mixture-of-Depths
> (MoD), Multi-Token Prediction (MTP) auxiliary heads, looped/recurrent-depth
> Transformers, masked discrete and block-diffusion LMs, QK-Norm, Peri-LN and
> Manifold Hyper-Connections (mHC), SwiGLU/GeGLU, logit soft-capping, z-loss,
> depth-scaled initialization, parallel attention+MLP blocks, native
> early-fusion multimodal Transformers, and low-rank bottleneck projections.
> No new multi-billion-parameter MoE or diffusion training run is qualified here.

Dense Transformers couple parameter count $N$ linearly to FLOPs per token
($C \approx 6 N D$). Breaking that coupling — via conditional sparsity across
width (MoE), conditional sparsity across depth (MoD / looped recurrence), and
denser training supervision per forward pass (MTP) — is the defining
architectural axis of modern pretraining.

## 1. Sparse Mixture-of-Experts: fine-grained, shared and aux-loss-free routing

In a sparse MoE FFN layer ([chapter 61](ch061-a-few-experts-then-a-router.md)),
a lightweight router $g(h) = \text{route}(W_r h)$ dispatches each token to
$K$ out of $E$ expert FFNs, multiplying total knowledge capacity while keeping
active FLOPs proportional to $K \cdot d_{\text{ff}}$:

1. **Fine-grained routed + always-active shared experts (DeepSeekMoE / Qwen):**
   Instead of `8` huge experts with `top-2` routing, partition the same active
   FFN budget into `64`–`256` smaller experts (`top-6` or `top-8` active) plus
   `1`–`2` **always-active shared experts**. Shared experts absorb ubiquitous
   syntactic/common knowledge so routed experts stop duplicating shared features
   and specialize cleanly; fine-grained splitting dramatically increases
   combinatorial expert diversity at identical active FLOPs.
2. **Auxiliary-loss-free bias-based load balancing:**
   Classic MoE adds a differentiable load-balancing loss
   $\alpha_{\text{aux}} E \sum_i f_i P_i$ to prevent router collapse, creating
   an inherent tug-of-war: large $\alpha_{\text{aux}}$ degrades validation
   perplexity, while small $\alpha_{\text{aux}}$ causes hot-expert collapse and
   all-to-all stragglers. **Auxiliary-loss-free balancing** removes the
   interfering gradient term completely and introduces a non-differentiable
   per-expert bias $b_i$ used *only* for top-$k$ selection (never added to the
   combining gate weight):

   $$s_i = \text{sigmoid}(w_i^\top h), \qquad \mathcal{T} = \text{TopK}_i(s_i + b_i), \qquad y = \sum_{i \in \mathcal{T}} \frac{s_i}{\sum_{j \in \mathcal{T}} s_j} E_i(h)$$

   After each micro-batch or step, update $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{c} - c_i)$
   where $c_i$ is expert $i$'s token load and $\bar{c}$ is target uniform load
   (with small $\gamma \approx 10^{-3}$ decayed to `0` during cooldown), plus a
   tiny sequence-level balance guard to avoid single-sequence collapse.

```jai
AuxFreeRouterState :: struct {
    num_experts:    u16;
    top_k:          u8;
    bias:           [256]f32;   // updated out-of-band by sign(target_load - load)
    gamma:          f32;        // e.g. 1e-3 in Stage 1, 0.0 in cooldown
    seq_aux_alpha:  f32;        // tiny sequence-level guard (e.g. 1e-4)
    z_loss_alpha:   f32;        // router logit z-loss stabilization
}
```

## 2. Multi-Token Prediction (MTP) auxiliary heads

Standard next-token cross-entropy extracts only one prediction signal per token
and encourages myopic local planning. **Multi-Token Prediction (MTP)** attaches
$D$ lightweight sequential prediction modules ($D = 1..4$) on top of the final
trunk hidden state $h_t^{(0)}$:

- Module $k$ concatenates $\text{RMSNorm}(h_t^{(k-1)})$ with the embedding
  $\text{RMSNorm}(E[x_{t+k}])$, applies a linear projection plus a single
  shared-width Transformer block, and shares the main output LM head
  $W_{\text{out}}$ to predict token $x_{t+k+1}$.
- Total loss adds $\frac{\lambda_{\text{MTP}}}{D} \sum_{k=1}^D \mathcal{L}_{\text{CE}}^{(k)}$
  (typically $\lambda_{\text{MTP}} = 0.3$ decaying to `0.1` late in training).
- **Double payoff:** MTP consistently improves pretraining representations on
  planning/code/math benchmarks *and* ships a built-in native speculative
  drafting head ([chapter 87](ch087-the-models-own-draft-head.md),
  [chapter 317](ch317-pretraining-evaluation-interpretability-and-automated-rd.md))
  giving `1.6x–2.5x` lossless decode speedup with zero external draft model.

## 3. Depth architectures: Mixture-of-Depths, looped recurrence and diffusion LMs

- **Mixture-of-Depths (MoD):** Flips MoE's routing axis from width to depth.
  At designated layers, a scalar router selects only the top-$C$ fraction of
  tokens in the sequence (e.g. $C = 0.125..0.5$) to pass through the
  attention+MLP block; unchosen tokens bypass the layer along the residual
  stream at zero FLOPs, keeping static tensor shapes for hardware efficiency.
- **Looped / latent-depth recurrent Transformers:** Instead of allocating
  unique weights to every layer, tie a core block of $L_B$ layers and execute
  it $R$ recurrent passes per token (as in Inkling 2 Mini,
  [chapter 267](ch267-a-looped-moe-transformer.md), and Olmicro looping,
  [chapter 282](ch282-extend-olmicro-beyond-its-baseline.md)), injecting
  original input embeddings and pass-index embeddings with zero-initialized
  residual gates so deeper reasoning scales **test-time compute** without
  multiplying weight footprint.
- **Masked discrete & block-diffusion language models:** Replace strictly
  left-to-right causal masking with bidirectional denoising of randomly masked
  spans (discrete absorbing diffusion, $t \in [0, 1]$ masking rate) or **block
  diffusion** (autoregressive across blocks of $B = 16..64$ tokens,
  parallel iterative unmasking within each block). Block diffusion preserves
  exact KV-cache prefix reuse across blocks while enabling parallel multi-token
  decoding and native arbitrary-order infilling.

## 4. Normalization, residual topologies and stabilization primitives

Large-scale pretraining stability lives in five small, high-leverage
architectural choices:

1. **QK-Norm:** Apply `RMSNorm` independently to per-head queries and keys
   before computing $Q K^\top / \sqrt{d_h}$. Prevents attention logit growth
   from overflowing softmax entropy and eliminates the #1 cause of mid-run
   attention collapse at high learning rates.
2. **Pre-Norm, Peri-LN & Manifold Hyper-Connections (mHC):** Pure Pre-Norm
   stabilizes early gradients but lets residual-stream variance grow unchecked
   with depth. **Peri-LN** places `RMSNorm` both before and after each sub-block
   (bounding residual growth); **Manifold Hyper-Connections (mHC)** widen the
   residual stream from $1$ lane to $n$ parallel lanes ($n = 4$) mixed by
   learned doubly stochastic matrices (projected onto the Birkhoff polytope via
   Sinkhorn-Knopp iterations) so residual signal norm stays strictly non-expansive
   while unlocking richer cross-layer feature routing.
3. **SwiGLU / GeGLU & Parallel Attention+MLP blocks:** Gated MLPs
   $W_2(\text{SiLU}(W_1 x) \odot W_3 x)$ with hidden width $\frac{8}{3} d$
   (rounded to `128`) consistently beat ReLU/GELU at matched FLOPs; **parallel
   attention + MLP** ($x + \text{Attn}(\text{LN}(x)) + \text{MLP}(\text{LN}(x))$)
   fuses input projections and cuts Tensor-Parallel all-reduce count in half per
   layer at minor perplexity cost.
4. **Logit soft-capping & z-loss:** Bound attention and output logits via
   $c \cdot \tanh(z / c)$ (e.g. $c = 50$ for attention, $c = 30$ for output)
   and add softmax **z-loss** $\lambda_z \log^2\!\left(\sum_j e^{z_j}\right)$
   (typically $\lambda_z = 10^{-4}$ on output logits and $10^{-3}$ on MoE router
   logits) to pin log-partition drift near `0` across trillion-token runs.
5. **Depth-scaled residual init & low-rank bottlenecks:** Initialize output
   projections ($W^O, W_2$) with $\sigma = \sigma_0 / \sqrt{2 L}$ so initial
   residual variance stays $O(1)$ independent of depth $L$; optionally insert
   low-rank bottleneck projections ($U V$ with rank $r < d$) on non-critical
   projections to trade parameter count for cache bandwidth.

## 5. Native early-fusion multimodal Transformers

Rather than bolting a frozen vision encoder onto an already-pretrained text
model late in post-training, **native early-fusion multimodal pretraining**
projects image patches (via a lightweight ViT stem or patch-conv tokenizer),
audio frames, and text tokens into the **same residual stream** from Stage 1,
using modality-specific `RMSNorm` / QK-Norm or Mixture-of-Transformers (MoT)
modality-routed FFN weights with full shared self-attention across interleaved
sequences.

## Acceptance checks and independent evidence

- **Aux-loss-free MoE balance & non-collapse:** On a 16-expert `top-2` small
  MoE trained for 5,000 steps, max-to-mean expert load stays below `1.15x`
  with zero gradient flowing into `bias`, and router collapse detection trips
  immediately if any expert exceeds `> 90%` share on a planted skew fixture.
- **mHC Birkhoff stability:** Sinkhorn-Knopp projection produces row and column
  sums within `1e-5` of `1.0`, bounding spectral norm $\le 1.0$ across 64
  stacked layers with zero variance explosion.
- **MTP head & block-diffusion parity:** MTP heads (`D = 2`) produce finite
  gradients matching finite differences within `1e-6` and strictly reduce
  held-out 2-token continuation cross-entropy over an identical non-MTP baseline;
  block-diffusion masking preserves exact causal isolation between blocks.
