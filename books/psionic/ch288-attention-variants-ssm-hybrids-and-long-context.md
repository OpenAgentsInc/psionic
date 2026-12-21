# 288. Attention variants, SSM hybrids and long-context positioning

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> pretraining sequence-mixer and long-context architectural catalog: dense
> decoder-only baselines, GQA/MQA, Multi-Head Latent Attention (MLA), hybrid
> sliding-window + global attention, Native Sparse Attention (NSA) and
> block-sparse kernels, linear attention and SSM hybrids (Gated DeltaNet,
> Mamba-2, RWKV), RoPE with YaRN/NTK scaling, ALiBi and NoPE, cross-layer KV
> sharing (YOCO / CLA), Differential Attention, value residual connections
> (ResFormer), learnable attention sinks, Test-Time Training (TTT) layers, and
> Titans neural long-term memory modules. No new full-scale pretraining run is
> qualified here.

Standard multi-head softmax attention (`MHA`) scales $O(T^2)$ in prefill
compute and $O(L \cdot T \cdot n_{\text{kv}} \cdot d_h)$ in decode KV-cache
memory traffic. Every modern frontier architecture is an explicit engineering
trade-off between **exact associative recall over arbitrary distance** and
**bounded KV-cache bandwidth and $O(T)$ long-context throughput**.

## 1. KV-cache compression: GQA, MQA, MLA and cross-layer sharing (YOCO / CLA)

| Mixer | KV bytes / token / layer (BF16) | Exact recall | Key mechanism |
| :--- | :--- | :---: | :--- |
| Dense MHA | $4 \cdot n_h d_h$ | Full | Dedicated $K, V$ per query head |
| MQA / GQA ($g$ groups) | $4 \cdot n_{\text{kv}} d_h$ | Full | Share $K, V$ across $n_h / n_{\text{kv}}$ query heads |
| **MLA** (latent $d_c$, rope $d_r$) | $2 \cdot (d_c + d_r)$ | Full | Joint low-rank KV latent + decoupled RoPE key |
| **CLA / YOCO** | $\frac{1}{k}$ or $\frac{1}{2}$ of above | Full | Reuse KV tensors across adjacent or upper half of layers |

1. **Multi-Head Latent Attention (MLA):** Project hidden state $h_t$ down into
   a single compressed KV latent $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$
   (with $d_c \ll n_h d_h$, e.g. $d_c = 512$), plus a tiny decoupled
   RoPE key vector $k_t^R = \text{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_r}$.
   During training, up-project $k_t^C = W^{UK} c_t^{KV}$ and $v_t^C = W^{UV} c_t^{KV}$;
   during decode, **absorb** $W^{UK}$ into $W^Q$ and $W^{UV}$ into $W^O$ so
   only the tiny vector $(c_t^{KV}, k_t^R)$ is ever cached or read from HBM —
   achieving `5x–15x` KV compression while *matching or beating* full MHA
   perplexity.
2. **Cross-Layer Attention (CLA) & You Only Cache Once (YOCO):** Share the
   computed $K, V$ projections across groups of 2–4 adjacent layers (CLA), or
   split the network into a self-decoder lower half (sliding-window or linear
   recurrent layers) that emits a single final KV cache consumed by all upper
   cross-attention layers (YOCO), cutting total KV memory by `2x–8x` with
   minimal retrieval degradation.

## 2. Sparse attention: sliding-window hybrids, attention sinks and NSA

- **Hybrid local + global interleaving:** Alternate `3:1` or `5:1` ratios of
  short sliding-window attention (e.g. $W = 4{,}096$, constant KV footprint)
  with full global attention layers. Global layers handle arbitrary long-range
  retrieval while local layers keep compute and KV traffic bounded.
- **Learnable attention sinks:** Softmax weights must sum to `1` even when no
  past token is relevant, causing heads to dump excess probability mass onto
  token `0` and collapsing quality when token `0` scrolls out of a sliding
  window. Adding a small set of **learnable per-head sink logits** (as in
  [chapter 62](ch062-attention-with-sinks-and-a-window.md)) absorbs unused
  attention mass cleanly without pinning token `0` in the cache.
- **Native Sparse Attention (NSA) & hardware-aligned block sparsity:** Rather
  than post-hoc token dropping that breaks training/inference parity, NSA
  trains end-to-end with three parallel, hardware-aligned branches summed via
  learned per-head gates:
  1. *Coarse compressed block attention* (pooling contiguous $B$-token blocks
     into summary KV tokens for global gist),
  2. *Fine-grained block selection* (selecting the top-$k$ contiguous blocks
     using the coarse attention scores so Tensor Cores execute dense
     `64×64`–`128×128` tiles at near-peak utilization), and
  3. *Local sliding-window attention* for exact recent syntax.

## 3. Linear attention and SSM hybrids (Gated DeltaNet, Mamba-2, RWKV)

Recurrent sequence mixers replace the growing KV cache with a **fixed-size
matrix state** $S_t \in \mathbb{R}^{d_k \times d_v}$ updated in $O(1)$ per
decode token and parallelized over chunks of length $C$ (`64`–`128`) during
prefill/training via the WY representation (cf. [chapter 42](ch042-deltanet-in-chunks.md)
and [chapter 277](ch277-differentiate-gated-deltanet-and-nope-blocks.md)):

- **Gated DeltaNet:** Combines exponential decay $\alpha_t \in (0, 1)$ (erasing
  stale memory like Mamba-2 / GLA) with the **delta-rule error-correcting
  update** $\beta_t \in (0, 1)$ (overwriting the specific key direction $k_t$
  instead of blindly accumulating colliding outer products):

  $$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = S_t^\top q_t$$

  Chunked parallel form computes intra-chunk interactions with causal dense
  GEMMs and inter-chunk state transitions in $O(T d^2 / C)$ FLOPs, matching
  FlashAttention hardware efficiency while keeping decode state strictly $O(1)$
  in sequence length.
- **Mamba-2 (Structured State Space Duality) & RWKV-7:** Mamba-2 shows that
  scalar-diagonal selective SSMs are mathematically dual to semiseparable
  masked linear attention, enabling Tensor-Core chunked matmuls; RWKV-7
  generalizes channel-wise decay to rank-1 state transition matrices with
  separate removal and replacement keys.
- **Hybrid stacking (`3:1` or `7:1` SSM-to-attention):** Pure fixed-state
  recurrent layers struggle with exact verbatim needle-in-a-haystack copying
  over `100k+` tokens when state capacity saturates. Interleaving 1 full
  attention layer (often **NoPE** — no positional encoding — because the
  preceding recurrent/conv layers already inject relative position) every 3–7
  Gated DeltaNet/Mamba-2 layers recovers exact long-range copying while cutting
  KV cache by `4x–8x`.

## 4. Positional encoding and ultra-long-context extension

- **RoPE + ABF / NTK-aware / YaRN scaling:** Rotary Position Embeddings rotate
  query/key pairs by angle $m \theta_i$ with $\theta_i = b^{-2i/d}$. Extending
  context from $L_{\text{train}}$ to $s \cdot L_{\text{train}}$ via naive
  linear position interpolation compresses high-frequency dimensions and blurs
  local token order. **ABF (Adjusted Base Frequency)** raises $b$ (e.g. from
  `10,000` to `500,000`–`10,000,000`) during mid-training; **YaRN (Yet another
  RoPE extensioN)** partitions frequencies by wavelength ratio $r(i)$ into
  untouched high-frequency dims, linearly interpolated low-frequency dims, and
  a smooth ramp between them, paired with attention temperature rescaling
  $1/\sqrt{t} = 0.1 \ln(s) + 1$ to preserve softmax entropy.
- **ALiBi & NoPE:** ALiBi adds fixed linear head-specific slopes $-m_h |i - j|$
  to attention logits (zero parameters, smooth extrapolation, weaker distant
  retrieval than scaled RoPE). **NoPE** omits explicit positional encodings on
  attention layers entirely — relying on causal masking and/or hybrid
  short-conv/SSM layers — eliminating out-of-distribution rotary angle drift at
  `1M` tokens.

## 5. Attention refinements: Differential Attention, ResFormer, TTT and Titans

- **Differential Attention:** Splits query/key heads into paired halves
  $(Q_1, K_1)$ and $(Q_2, K_2)$ and **subtracts** the two softmax maps with a
  learnable per-head scalar $\lambda$:

  $$\text{DiffAttn}(X) = \left(\text{softmax}\!\left(\frac{Q_1 K_1^\top}{\sqrt{d}}\right) - \lambda\,\text{softmax}\!\left(\frac{Q_2 K_2^\top}{\sqrt{d}}\right)\right) V$$

  Like a differential amplifier, common-mode attention noise cancels out,
  sharpening key retrieval in noisy long contexts and reducing hallucinated
  attributions.
- **Value Residual Learning (ResFormer):** Adds a learned residual skip from
  layer 1's value tensor $V^{(1)}$ directly into every deeper layer's values
  ($V^{(\ell)} \leftarrow (1 - \alpha_\ell) V^{(\ell)} + \alpha_\ell V^{(1)}$),
  preventing progressive token-representation oversmoothing in deep decoders.
- **Test-Time Training (TTT) layers & Titans neural memory:** Generalize the
  linear-attention matrix state $S_t$ into a **nonlinear fast-weight MLP**
  $f(k; W_t)$ updated *during the forward pass* by inner-loop gradient descent
  (with momentum and forgetting gate in **Titans**) on a self-supervised
  key-to-value reconstruction loss $\ell(W_t; k_t, v_t) = \|f(k_t; W_t) - v_t\|_2^2$.
  Inner-loop updates are batched over mini-batches (chunks) of size $b$ so
  training remains Tensor-Core parallel while giving the recurrent state
  substantially higher associative capacity than a linear matrix.

## Acceptance checks and independent evidence

- **MLA weight-absorption bit-parity:** Training-mode expanded MLA and
  decode-mode absorbed MLA agree within `1e-5` (FP32) / `1e-2` (BF16) on
  identical sequences while cutting KV-cache byte footprint by `>= 5x`.
- **Gated DeltaNet / TTT chunk-vs-recurrent equivalence:** Parallel chunked
  prefill (`C = 64`) and sequential step-by-step decode produce outputs and
  parameter gradients matching a naive binary64 loop within `1e-6`.
- **YaRN & Differential Attention numerics:** YaRN frequency ramp is strictly
  monotone in dimension index and preserves identity at scale factor $s = 1$;
  Differential Attention backward gradients match central finite differences
  within `1e-6` including $\partial \mathcal{L} / \partial \lambda$.
- **Long-context needle gate:** A hybrid `3:1` Gated DeltaNet + NoPE/YaRN
  checkpoint trained on a synthetic `32k` associative-recall curriculum
  maintains `>= 95%` recall at `4x` extrapolated context length (`128k`).
