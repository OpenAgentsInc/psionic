# 299. Multi-Head Latent Attention (MLA) and Native Sparse Attention (NSA)

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 298](ch298-attention-variants-ssm-hybrids-and-long-context.md) into
> exact matrix-absorption derivations for Multi-Head Latent Attention (MLA),
> decoupled RoPE key splits, KV-cache roofline comparisons across MHA/GQA/MLA/YOCO/CLA,
> Native Sparse Attention (NSA) 3-branch hardware-aligned block tiling,
> Differential Attention noise cancellation, and ResFormer value residuals.
> No new multi-GPU MLA/NSA pretraining run is qualified here.

During autoregressive decoding at batch size $B$ and context length $T$,
standard softmax attention is **100% HBM-bandwidth bound**: every decode step
reads the entire KV cache from HBM just to perform a tiny rank-1 dot product.
Two orthogonal breakthroughs attack this wall from opposite ends: **MLA**
compresses *what is stored per token* by `5x–15x` while preserving full dense
recall, and **NSA** reduces *how many tokens are attended* using hardware-aligned
sparse blocks trained end-to-end.

## 1. Multi-Head Latent Attention (MLA): exact derivation and weight absorption

Standard MHA computes per-head keys and values $k_{t,i} = W_i^K h_t$ and
$v_{t,i} = W_i^V h_t$ and caches $2 n_h d_h$ elements per token. MLA replaces
independent key/value matrices with a **joint low-rank latent bottleneck**
$c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll n_h d_h$, e.g. $d_c = 512$ for
$n_h = 128, d_h = 128$) plus a tiny **decoupled RoPE key** $k_t^R \in \mathbb{R}^{d_r}$
($d_r = 64$, shared across heads):

1. **Down-projection (cached):**
   $$c_t^{KV} = \text{RMSNorm}\!\left(W^{DKV} h_t\right) \in \mathbb{R}^{d_c}, \qquad k_t^R = \text{RoPE}\!\left(W^{KR} h_t\right) \in \mathbb{R}^{d_r}$$
   *(Query side may optionally use low-rank compression $c_t^Q = \text{RMSNorm}(W^{DQ} h_t)$ to slash activation HBM during training.)*
2. **Training-mode expansion (standard FlashAttention compatible):**
   $$q_{t,i} = \left[W_i^{UQ} c_t^Q \;\|\; \text{RoPE}(W_i^{QR} c_t^Q)\right], \qquad k_{t,i} = \left[W_i^{UK} c_t^{KV} \;\|\; k_t^R\right], \qquad v_{t,i} = W_i^{UV} c_t^{KV}$$
3. **Decode-mode matrix absorption (the magic step):**
   Why did we decouple RoPE into $k_t^R$ instead of applying RoPE to $W_i^{UK} c_t^{KV}$?
   Because RoPE inserts a position-dependent rotation matrix $R_m$ between
   $W_i^{UQ}$ and $W_i^{UK}$, blocking algebraic associativity! By isolating RoPE
   into the tiny $d_r$-dimensional slice, the content dot product becomes
   strictly linear in $c_s^{KV}$:

   $$(q_{t,i}^C)^\top (k_{s,i}^C) = \left(q_{t,i}^C\right)^\top \left(W_i^{UK} c_s^{KV}\right) = \underbrace{\left((W_i^{UK})^\top q_{t,i}^C\right)^\top}_{\tilde{q}_{t,i} \in \mathbb{R}^{d_c}} c_s^{KV}$$

   And on the value side, summing attention-weighted latents first and absorbing
   $W_i^{UV}$ into the output projection $W_i^O$:

   $$o_t = \sum_{i=1}^{n_h} W_i^O \sum_{s \le t} p_{t,s,i} \left(W_i^{UV} c_s^{KV}\right) = \sum_{i=1}^{n_h} \underbrace{\left(W_i^O W_i^{UV}\right)}_{\tilde{W}_i^O} \left(\sum_{s \le t} p_{t,s,i}\, c_s^{KV}\right)$$

   **Result:** During decode, the GPU **never** materializes $K$ or $V$! Every
   head attends directly against the single cached vector
   $[c_s^{KV} \| k_s^R] \in \mathbb{R}^{d_c + d_r}$ — identical to MQA's
   1-head memory footprint (`576` BF16 elements = `1.125 KB/tok/layer` vs.
   `65.5 KB/tok/layer` for 128-head MHA: **`58x` smaller KV cache!**) while
   retaining full multi-head expressivity!

## 2. Quantitative KV-cache & arithmetic intensity comparison

For a 60-layer model with $n_h = 64, d_h = 128$ (`d = 8192`) at $T = 131{,}072$
context in BF16:

| Architecture | Cached elements / tok / layer | Total KV @ 128k (60L) | Relative KV | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Dense MHA (`n_kv = 64`) | `16,384` | `256.0 GiB` | `1.0x` | Exceeds single H200 for batch 1 |
| GQA-8 (`n_kv = 8`) | `2,048` | `32.0 GiB` | `8.0x` | Standard Llama-3 / Qwen baseline |
| GQA-8 + CLA-2 (2-layer share) | `1,024` | `16.0 GiB` | `16.0x` | Shares KV across adjacent layer pairs |
| YOCO (30L local + 30L cross) | `~1,024` eff. | `1.0–4.0 GiB` | `64x+` | Only final self-decoder layer cached |
| **MLA (`d_c = 512, d_r = 64`)** | **`576`** | **`9.0 GiB`** | **`28.4x`** | Full per-layer recall, absorbs into MQA kernel |

## 3. Native Sparse Attention (NSA): hardware-aligned 3-branch end-to-end sparsity

Post-hoc KV-eviction heuristics break train/inference parity and fail on
unanticipated long-range queries. **NSA** trains sparse attention end-to-end
while keeping every inner loop aligned to Tensor Core `64×64` / `128×128`
dense GEMM tiles so wall-clock speedup matches theoretical FLOP reduction:

```jai
NsaLayerConfig :: struct {
    compress_block_len:  u16;   // l = 32 tokens per compressed summary block
    compress_stride:     u16;   // d = 16 sliding stride across sequence
    select_block_len:    u16;   // l' = 64 tokens per fine-grained selected block
    select_top_n:        u16;   // n = 16 selected blocks (+ initial sink + 2 local)
    window_len:          u16;   // w = 512 local sliding window
    gqa_group_size:      u8;    // all heads in a GQA group share selected blocks!
}
```

For each query position $t$, NSA computes three parallel attention outputs and
combines them with a learned per-head sigmoid gate $g_t^{\text{cmp}}, g_t^{\text{slc}}, g_t^{\text{win}} \in [0, 1]$:

1. **Branch 1 — Coarse compressed attention (`cmp`):** Map overlapping blocks
   of $l = 32$ keys/values (stride $d = 16$) via a lightweight learned MLP
   $\phi(K_{i:i+l})$ with intra-block positional embeddings into compressed
   summary keys $\tilde{K}, \tilde{V}$ (`16x` shorter sequence). Run dense
   FlashAttention over $(\tilde{K}, \tilde{V})$ to capture global gist *and*
   emit coarse block importance scores $p^{\text{cmp}}$ for free!
2. **Branch 2 — Hardware-aligned top-$n$ block selection (`slc`):** Aggregate
   $p^{\text{cmp}}$ onto contiguous fine-grained blocks of length $l' = 64$ and
   **sum scores across all query heads inside the same GQA group** (crucial
   hardware trick: sharing the top-$n$ block indices across the entire GQA
   group lets Tensor Cores load each selected `64 × d_h` KV tile **once** from
   HBM and reuse it across all $g$ query heads in SRAM!).
3. **Branch 3 — Dedicated local sliding window (`win`):** Attend densely over
   the most recent $w = 512$ tokens with separate learned projections so local
   syntax never crowds out long-range selection scores.

**Speedup:** At `64k` context with `l' = 64, n = 16, w = 512`, each query reads
only `~1,536` fine KV tokens + `~4,096` coarse tokens (`> 9x` forward / `> 6x`
backward wall-clock speedup over dense FlashAttention-2, while matching or
beating dense perplexity!).

## 4. Differential Attention and ResFormer value residuals

- **Differential Attention (common-mode noise cancellation):** Split each
  attention head into two sub-queries/keys $(Q_1, K_1), (Q_2, K_2) \in \mathbb{R}^{T \times d_h/2}$
  and compute:
  $$\text{DiffAttn}(Q, K, V) = \left(\text{softmax}\!\left(\frac{Q_1 K_1^\top}{\sqrt{d_h/2}}\right) - \lambda\,\text{softmax}\!\left(\frac{Q_2 K_2^\top}{\sqrt{d_h/2}}\right)\right) V$$
  Parameterize $\lambda = \exp(\lambda_{q1} \cdot \lambda_{k1}) - \exp(\lambda_{q2} \cdot \lambda_{k2}) + \lambda_{\text{init}}(\ell)$
  where $\lambda_{\text{init}}(\ell) = 0.8 - 0.6 \exp(-0.3 (\ell - 1))$, followed
  by per-head `GroupNorm`/`RMSNorm` scaled by $(1 - \lambda_{\text{init}})$ to
  keep gradient variance matched to standard MHA. Canceling background
  attention mass yields markedly sharper multi-needle retrieval and lower
  activation outliers (making FP8/FP4 quantization noticeably easier!).
- **Value Residual Learning (ResFormer):** In deep decoders (`L >= 32`), later
  layers' value projections progressively lose sharp token-identity detail.
  Add a simple skip connection from layer 1's value tensor $V^{(1)}$ into every
  deeper layer $\ell \ge 2$:
  $$V^{(\ell)} \leftarrow (1 - \alpha_\ell) V^{(\ell)} + \alpha_\ell V^{(1)}$$
  with learnable per-head scalar $\alpha_\ell$ (initialized near `0.5`). Costs
  nearly zero FLOPs and `1` extra cached tensor (or zero in MLA by skipping
  $c_t^{KV,(1)}$ directly!), consistently cutting validation loss by `~0.01–0.02`
  nats.

## 5. Hardware roofline analysis: why MLA and NSA unlock Tensor Cores in decode

On an NVIDIA H100 SXM (`989 TFLOPS` BF16 Tensor Core, `3.35 TB/s` HBM3), the
**machine ridge point** is $989 / 3.35 \approx \mathbf{295\text{ FLOPs/byte}}$.
Any attention kernel whose arithmetic intensity falls below `295 FLOPs/byte` is
starved on HBM bandwidth!

In autoregressive decode (1 query token per sequence, $T$ cached KV tokens):
- **Standard MHA (`n_kv = n_h`):** Reads $4 n_h d_h T$ bytes of KV cache to
  perform $4 n_h d_h T$ FLOPs ($Q K^\top$ + $P V$). Arithmetic intensity =
  **`1.0 FLOP/byte` (`0.34%` of H100 Tensor Core peak!)** regardless of batch
  size $B$ because every sequence has its own distinct KV history!
- **GQA-8 (`n_kv = n_h / 8`):** Shares each KV head across $g = 8$ query heads
  in registers → intensity rises `8x` to **`8.0 FLOP/byte`** (`2.7%` peak).
- **Absorbed MLA (`d_c = 512, d_r = 64, n_h = 128`):** All `128` query heads
  share the **single** `576`-element latent vector $[c_s^{KV} \| k_s^R]$ in
  shared memory! Each `1,152`-byte latent read fuels $4 \times 128 \times 576 = 294{,}912$
  FLOPs → arithmetic intensity jumps to **`256 FLOPs/byte` (`~87%` of the H100
  ridge point — `256x` higher Tensor Core utilization than MHA!)**!
- **NSA in long prefill/decode (`GQA group g = 16`):** Sharing selected
  `64`-token blocks across all `16` query heads inside a GQA group yields a
  dense `[16, 64] × [64, 128]` Tensor Core MMA tile per selected block while
  skipping `95%+` of unchosen HBM blocks.

```jai
// Absorbed MLA single-token decode kernel sketch (per sequence, shared c_kv across n_h heads):
// q_nope: [n_h, d_c] (already pre-multiplied by W_UK^T!), q_rope: [n_h, d_r]
// kv_cache_c: [T, d_c], kv_cache_r: [T, d_r]
mla_absorbed_decode_ref :: (
    q_nope: []f32, q_rope: []f32,
    kv_c: []f32,   kv_r: []f32,
    n_h: int, d_c: int, d_r: int, seq_len: int, scale: f32,
    out_latent: []f32 // [n_h, d_c], then multiplied once by absorbed W_O * W_UV
) {
    for h: 0..<n_h {
        m_max: f32 = -1.0e30;
        l_sum: f32 = 0.0;
        for c: 0..<d_c { out_latent[h * d_c + c] = 0.0; }
        for s: 0..<seq_len {
            dot: f32 = 0.0;
            for c: 0..<d_c { dot += q_nope[h * d_c + c] * kv_c[s * d_c + c]; }
            for r: 0..<d_r { dot += q_rope[h * d_r + r] * kv_r[s * d_r + r]; }
            score := dot * scale;
            m_new := ifx score > m_max then score else m_max;
            alpha := exp(m_max - m_new);
            p     := exp(score - m_new);
            l_sum = alpha * l_sum + p;
            for c: 0..<d_c {
                out_latent[h * d_c + c] = alpha * out_latent[h * d_c + c] + p * kv_c[s * d_c + c];
            }
            m_max = m_new;
        }
        inv_l := 1.0 / l_sum;
        for c: 0..<d_c { out_latent[h * d_c + c] *= inv_l; }
    }
}
```

## Acceptance checks and independent evidence

- **MLA train-vs-absorbed exact equivalence:** On random weights and length-512
  sequences, expanded training MLA and absorbed decode MLA match within `1e-5`
  (FP32) and `2e-2` (BF16) across all heads while reducing KV cache bytes by
  `>= 20x` vs. MHA.
- **NSA GQA-shared block selection & gradient check:** NSA backward pass
  propagates exact gradients through all 3 branches (`cmp`, `slc`, `win`) and
  their sigmoid gates $g_t$, matching binary64 finite differences within `1e-6`,
  and sustains `>= 4x` lower HBM read traffic at `T = 16,384`.
- **Differential Attention & ResFormer numerical parity:** Per-head RMSNorm
  scaling keeps backward gradient norms within `1.2x` of standard MHA at init;
  ResFormer value skip improves synthetic multi-hop copy loss on a 16-layer
  small decoder at zero measurable throughput loss.
