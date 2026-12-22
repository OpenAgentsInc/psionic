# 297. Hashed n-gram embeddings and Engram conditional memory

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 94](ch094-memory-by-lookup.md) and
> [chapter 295](ch295-modern-tokenizers-superwords-and-ngram-embeddings.md)
> into the complete mathematical, algorithmic, and systems design of hashed
> $n$-gram embeddings and Engram conditional memory tables: multi-order
> canonicalization, $K$-head universal hash collision bounds, context-aware
> RMSNorm gating and causal depthwise convolution, sparse gradient routing,
> host-DRAM asynchronous prefetch pipelining, and the U-shaped capacity-allocation
> scaling law between MoE experts and Engram memory. No live multi-billion-parameter
> Engram pretraining run is qualified here.

Transformers possess only two native compute mechanisms: global dynamic routing
via self-attention and dense/sparse nonlinear transformation via FFNs. As a
result, early Transformer layers waste a huge share of depth and GEMM FLOPs
acting as a **slow, expensive static lookup table** — reconstructing fixed
multi-token entities (`"Alexander the Great"`, `"std::unordered_map"`,
`"2026-12-21"`) from single subword tokens over and over on every forward pass.

**Hashed $n$-gram embeddings** (Over-Tokenized Transformers; DeepSeek's
**Engram** conditional memory) add a dedicated **$O(1)$ static lookup axis**
orthogonal to MoE conditional computation — multiplying total memorization
capacity by tens of billions of parameters at near-zero active FLOPs.

## 1. Tokenizer canonical compression and multi-order $n$-gram extraction

Raw BPE vocabularies assign distinct token IDs to lexically equivalent surface
forms (`"Apple"`, `" apple"`, `"APPLE"`), fragmenting $n$-gram statistics and
diluting table utilization. Before hashing, apply a deterministic **surjective
canonicalizer** $\mathcal{P}: \{0, \dots, V-1\} \to \{0, \dots, V'-1\}$:

1. Decode each vocabulary token ID $v$ to UTF-8, apply NFKC + ASCII lowercasing
   + leading-space stripping, and map identical canonical strings to a shared
   canonical ID $\tilde{v} = \mathcal{P}(v)$ (typically shrinking effective
   vocabulary size by `20%–25%` — e.g. `128,000 → ~98,000` — with a single
   `O(1)` lookup table stored in L1 cache).
2. At every sequence position $t$ (strictly respecting document boundaries from
   [chapter 294](ch294-doremi-regmix-annealing-and-online-batch-selection.md) so
   $n$-grams **never** cross a `doc_id` boundary!), extract suffix $n$-grams of
   orders $n \in \{2, \dots, N\}$ (typically bigrams $n = 2$ and trigrams $n = 3$):

   $$g_{t,n} = \left(\tilde{x}_{t-n+1}, \dots, \tilde{x}_t\right)$$

   When $t - \text{doc\_start} < n - 1$, pad missing left context with a
   reserved `<BOS_NGRAM>` sentinel ID.

## 2. Multi-head prime-modulus hashing and collision variance bounds

Explicitly indexing all $(V')^3 \approx 10^{15}$ trigrams is impossible.
Instead, hash each $n$-gram $g_{t,n}$ into a fixed table $E_{n,k} \in \mathbb{R}^{P_{n,k} \times d_{\text{head}}}$
using **$K$ independent hash heads** ($K = 4$ or $8$) with distinct odd
multiplicative mixing keys and distinct prime table sizes $P_{n,k}$:

$$h_{n,k}(g_{t,n}) = \left(\bigoplus_{j=1}^n \left(c_{n,k,j} \cdot \tilde{x}_{t-n+j}\right)\right) \bmod P_{n,k}$$

**Why $K$ heads matter mathematically:** Suppose $M$ distinct active $n$-grams
hash uniformly into a single table of size $P$ (load factor $\lambda = M / P$).
With $K = 1$ head, any colliding $n$-gram suffers 100% vector contamination.
With $K$ independent heads each of size $P$ and width $d_{\text{ng}} / K$
concatenated into $e_t \in \mathbb{R}^{d_{\text{ng}}}$:
- The probability that two distinct $n$-grams collide on **all $K$ heads**
  drops exponentially to $P^{-K}$ (effectively zero for $P \ge 10^6, K \ge 4$).
- Expected collision noise variance in the inner product scales as
  $O(\lambda / K)$ while total memory stays identical to a single wide table of
  width $d_{\text{ng}}$!

```jai
EngramLayerConfig :: struct {
    layer_idx:        u16;
    orders:           [4]u8;      // e.g. [2, 3, 0, 0]
    order_count:      u8;
    heads_per_order:  u8;         // K = 8
    prime_sizes:      [32]u64;    // distinct primes P_{n,k}
    head_dim:         u16;        // e.g. 32 -> 2 orders * 8 heads * 32 = 512 total
    conv_kernel_size: u8;         // e.g. 4 (causal depthwise conv)
    conv_dilation:    u8;         // matches max order N
    offload_host_ram: bool;       // true -> pinned host DRAM + async PCIe prefetch
}
```

## 3. Context-aware RMSNorm gating and causal depthwise fusion

Raw retrieved $n$-gram vectors $e_t$ are **context-free** — they cannot tell
whether `"bank"` means river or finance, nor filter out residual hash collisions.
Engram resolves both ambiguity and collisions via a lightweight **context-aware
gate** driven by the layer's live hidden state $h_t \in \mathbb{R}^{d}$:

1. **Key/Value projection & scalar gate:**
   $$k_t = W_K e_t, \qquad v_t = W_V e_t, \qquad \alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^\top \text{RMSNorm}(k_t)}{\sqrt{d}}\right)$$
   Because $\alpha_t \in (0, 1)$ compares the *contextualized* hidden state $h_t$
   against the retrieved key $k_t$, mismatched hash collisions or wrong senses
   produce near-zero dot products and are suppressed cleanly (`α_t → 0`)!
2. **Receptive-field expansion via causal depthwise `Conv1D`:**
   Apply a zero-initialized causal depthwise 1D convolution with kernel size
   $w = 4$, dilation $\delta = N$, and `SiLU` nonlinearity over the gated value
   stream $\tilde{v}_t = \alpha_t v_t$:
   $$y_t = \text{SiLU}\!\left(\text{DepthwiseConv1D}(\text{RMSNorm}(\tilde{v}_{1:T}))\right)_t + \tilde{v}_t, \qquad h_t' = h_t + y_t$$
   Initializing the final projection / conv weights to `0` guarantees identity
   preservation at step `0` when grafting Engram into an existing checkpoint.

## 4. Layer placement, sparse optimizer routing and host-DRAM prefetch

Where should Engram tables sit inside an $L$-layer Transformer?
- **Placement:** Inject at **early-to-mid layers** (e.g. layers `2` and `15` of
  a 30–60 layer model) rather than layer `0`. Placing the first Engram at layer
  `2` gives $h_t$ two rounds of self-attention to disambiguate context before
  computing $\alpha_t$, while offloading local entity memorization early enough
  to free layers `3..L` for compositional reasoning!
- **Sparse optimizer decoupling:** Never apply Muon ([chapter 305](ch305-muon-shampoo-soap-and-second-order-preconditioning.md))
  or dense weight decay to massive Engram tables! Update only the $O(B T K)$
  touched buckets per step via **sparse AdamW** (zero weight decay on untouched
  buckets, higher embedding LR `~5x` trunk LR) sharded via Model-Parallel
  `AllToAll` during training.
- **Deterministic host-DRAM offloading & PCIe prefetch:** Unlike MoE experts
  (whose routing depends on live hidden states at layer $\ell$), Engram bucket
  indices $h_{n,k}(g_{t,n})$ depend **solely on input token IDs** — known
  *before layer `0` even starts*! During inference (and optionally host-offloaded
  training), a `100B`-parameter Engram table can live entirely in cheap host
  DDR5 DRAM, asynchronously DMA-prefetching only the tiny `~64 KB` per-token
  slices over PCIe two layers ahead of layer $\ell$ with `< 3%` end-to-end
  latency overhead!

## 5. The U-shaped scaling law: allocating capacity between MoE and Engram

Hold total sparse parameter budget $P_{\text{sparse}} = P_{\text{MoE}} + P_{\text{Engram}}$
and active FLOPs strictly constant, and sweep allocation ratio
$\rho = P_{\text{MoE}} / P_{\text{sparse}} \in [0, 1]$:

- At $\rho = 1.0$ (pure MoE, zero Engram): early MoE experts burn depth
  reconstructing static lexical lookups.
- At $\rho = 0.0$ (pure Engram, zero MoE): static lookup cannot perform
  dynamic conditional computation.
- **Optimum ($\rho^* \approx 0.75$–$0.80$, i.e. `20%–25%` Engram):** Validation
  loss forms a crisp **U-shaped minimum** beating pure MoE at identical total
  parameters and active FLOPs — with the largest gains on factual recall,
  long-context retrieval (because attention heads stop spending capacity on
  local entity stitching), and code/API symbol accuracy.

## 6. Grounding in Psionic's `deepseek-engram-lookup-v1` and exact backward pass

Psionic already ships the verified inference lookup half of Engram in
[chapter 94](ch094-memory-by-lookup.md) (`deepseek-engram-lookup-v1` on
DeepSeek V4.1 Flash):
- **Canonical map:** Compresses `129,280` raw BPE IDs via NFKC → NFD → mark
  stripping → lowercasing into **exact `99,092` equivalence classes** (authenticated
  by SHA-256 `c60a8632...`).
- **24-head prime layout:** `8` heads × `{2, 3, 4}`-grams = `24` bucket ranges
  per Engram layer (layers `1` and `14`), using 48 distinct primes starting
  above `16,000,000` (`384,006,168` rows at layer 1; `384,016,682` rows at
  layer 14).
- **Row storage (`101.38 GB` per layer, `6,336 B` read per token):** Each row
  stores `256` FP8 codes + `8` `UE8M0` scales (`1` scale per `32` elements =
  `264` bytes/row). One token touches only `24 × 264 = 6,336` bytes per layer!
- **Dead-position history masking (`EgHistory`):** Masked or pre-BOS positions
  emit compressed pad ID `2` for itself and all older lookback slots so padding
  and document boundaries never contaminate hash buckets.

**Deriving the exact training backward pass for gated Engram:**
During pretraining, store master Engram tables in BF16 (or FP8+UE8M0 forward
shadow synced from sharded FP32/BF16 master shards on touched rows). Given
upstream residual gradient $g_y = \partial \mathcal{L} / \partial h_t' \in \mathbb{R}^d$:

1. Backprop through causal depthwise `Conv1D` + `SiLU` skip to obtain
   $g_{\tilde{v}, t} = \partial \mathcal{L} / \partial \tilde{v}_t \in \mathbb{R}^d$,
   where $\tilde{v}_t = \alpha_t v_t$ and
   $\alpha_t = \sigma(s_t)$ with $s_t = \frac{\hat{h}_t^\top \hat{k}_t}{\sqrt{d}}$
   ($\hat{h}_t = \text{RMSNorm}(h_t)$, $\hat{k}_t = \text{RMSNorm}(k_t)$).
2. **Value & gate scalar gradients:**
   $$g_{v,t} = \alpha_t\, g_{\tilde{v}, t}, \qquad g_{\alpha, t} = g_{\tilde{v}, t}^\top v_t, \qquad g_{s, t} = g_{\alpha, t}\, \alpha_t (1 - \alpha_t)$$
3. **Trunk hidden-state & key gradients (via `RMSNorm_bwd`):**
   $$g_{\hat{h}, t} = \frac{g_{s,t}}{\sqrt{d}}\, \hat{k}_t, \qquad g_{\hat{k}, t} = \frac{g_{s,t}}{\sqrt{d}}\, \hat{h}_t$$
   $$\frac{\partial \mathcal{L}}{\partial h_t} = g_y + \text{RMSNormBwd}(h_t, g_{\hat{h}, t}), \qquad g_{k, t} = \text{RMSNormBwd}(k_t, g_{\hat{k}, t})$$
4. **Projection & sparse bucket scatter-add:**
   $$dW_V \mathrel{+}= \sum_t g_{v,t} e_t^\top, \qquad dW_K \mathrel{+}= \sum_t g_{k,t} e_t^\top, \qquad g_{e, t} = W_V^\top g_{v,t} + W_K^\top g_{k,t}$$
   Partition $g_{e, t} \in \mathbb{R}^{24 \cdot d_{\text{head}}}$ into its 24
   head slices $g_{e, t, m} \in \mathbb{R}^{d_{\text{head}}}$ ($m = 0..23$),
   deduplicate touched `(bucket_id)` keys across the micro-batch via GPU radix
   sort + segmented sum, and apply **sparse AdamW** strictly to the unique
   touched row IDs!

```jai
// Exact RMSNorm backward helper used on both h_t and k_t branches of Engram gate:
// y = x * rrms * weight  =>  dx = rrms * (dy*w - y_unweighted * mean(dy*w * y_unweighted))
rmsnorm_bwd :: (x: []f32, weight: []f32, dy: []f32, eps: f32, dx: []f32, dw: []f32) {
    d := x.count;
    ms: f32 = 0.0;
    for i: 0..<d { ms += x[i] * x[i]; }
    rrms := 1.0 / sqrt(ms / f32(d) + eps);
    dot: f32 = 0.0;
    for i: 0..<d {
        x_hat := x[i] * rrms;
        dw[i] += dy[i] * x_hat;
        dot   += (dy[i] * weight[i]) * x_hat;
    }
    mean_dot := dot / f32(d);
    for i: 0..<d {
        x_hat := x[i] * rrms;
        dx[i] = rrms * (dy[i] * weight[i] - x_hat * mean_dot);
    }
}
```

## Acceptance checks and independent evidence

- **Document-boundary & canonicalizer exactness:** On a packed multi-document
  batch, bigrams/trigrams at position `0` of document 2 use `<BOS_NGRAM>` and
  show `0.0` gradient leakage into document 1's final tokens.
- **Multi-head collision & gate suppression test:** Deliberately forcing a
  100% hash collision on head `0` while heads `1..7` remain distinct produces
  learned gate suppression (`α_t < 0.15` on mismatched contexts) and matches
  analytical forward/backward finite differences within `1e-6`.
- **Iso-parameter U-shape sanity check:** On a small `300M`-total / `80M`-active
  iso-FLOP sweep across $\rho \in \{1.0, 0.8, 0.6, 0.4\}$, $\rho = 0.8$
  (`20%` Engram) achieves lower held-out BPB than pure MoE ($\rho = 1.0$) with
  zero increase in active GEMM FLOPs.
- **Host-DRAM prefetch parity:** Offloaded pinned-DRAM asynchronous gather
  matches on-GPU table lookup bit-for-bit (`0.0` max diff) while hiding PCIe
  transfer behind layers `0..1`.
