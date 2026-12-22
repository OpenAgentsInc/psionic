# 314. Ternary 1.58-bit BitNet, Matryoshka elastic and subspace pretraining

> **Status: unimplemented — design draft.** This chapter specifies three radical
> structural-efficiency pretraining paradigms beyond standard dense/FP8 training:
> native `1.58-bit` ternary (`{-1, 0, +1}`) quantization-aware pretraining from
> scratch (`BitNet b1.58`), nested elastic **Matryoshka** pretraining (`MRL` /
> `MatFormer` / `Flextron`) that extracts multiple deployable model sizes from a
> single training run, and low-rank gradient-subspace pretraining (`GaLore` /
> `ReLoRA` / `Apollo`). No full-scale ternary or elastic run is qualified here.

Post-training quantization (`PTQ`) breaks down catastrophically below `3–4` bits
per weight because dense continuous weights develop high-kurtosis coordinate
dependencies that cannot be rounded onto three values after the fact. Conversely,
training a *separate* `3B`, `8B`, `14B`, and `32B` model family from scratch
multiplies pretraining compute by `2x+`. Both limits disappear when quantization
grids and elastic subnetwork slices are baked directly into the **forward pass of
Stage 1 pretraining**.

## 1. Native `1.58-bit` Ternary Pretraining from Scratch (`BitNet b1.58`)

Why `1.58` bits? A symmetric ternary weight $w_{ij} \in \{-1, 0, +1\}$ carries
$\log_2(3) \approx 1.58496$ bits of information per parameter — and replaces
**every floating-point multiplication** in $Y = W X$ with pure **integer addition,
subtraction, and zero-skipping**!

### Exact `absmean` Ternary Quantizer + `SubLN` + `INT8` Activations
Maintain latent continuous master weights $W \in \mathbb{R}^{m \times n}$ (`BF16`
with Philox stochastic rounding or `FP32` master shards) during training, and map
them dynamically on every forward pass onto scaled ternary trits $\tilde{W} \in \{-1, 0, +1\}^{m \times n}$:

$$\gamma(W) = \frac{1}{m n} \sum_{i=1}^m \sum_{j=1}^n |W_{ij}|, \qquad \tilde{W}_{ij} = \operatorname{Clip}\!\left(\operatorname{Round}\!\left(\frac{W_{ij}}{\gamma(W) + \epsilon}\right),\, -1,\, +1\right)$$

Pair ternary weights with **Sub-Layer `RMSNorm` (`SubLN`)** immediately before
each quantized linear projection (`W_Q, W_K, W_V, W_O, W_1, W_2, W_3` — keeping
embeddings and LM head in `BF16`/`FP8`!) and per-token symmetric `absmax` `INT8`
activation quantization:

$$\eta(x_t) = \frac{127}{\max_j |x_{t,j}| + \epsilon}, \qquad \tilde{x}_t = \operatorname{Clip}(\operatorname{Round}(\eta(x_t) x_t), -128, 127), \qquad y_t = \frac{\gamma(W)}{\eta(x_t)} (\tilde{W} \tilde{x}_t)$$

Notice that the inner matmul $\tilde{W} \tilde{x}_t$ accumulates exact signed
`INT8` additions into `INT32` registers (`zero` multiplications, `4x–8x` lower
silicon MAC energy, and **`8.5x` smaller weight footprint** than BF16 — a `70B`
ternary model occupies just **`13.9 GB`**, fitting comfortably on a laptop or
single consumer GPU!).

### The STE Latent Weight-Decay Trap (and Two-Stage Ternary Schedule)
Backpropagation through $\operatorname{Round}(\cdot)$ uses the **Straight-Through
Estimator (`STE`)**: $\frac{\partial \tilde{W}}{\partial W} = I$ inside the
clipping range. **Critical optimization trap:**
- A latent weight $W_{ij}$ flips from `0` to `+1` at threshold $+0.5 \gamma(W)$.
- Under standard high late-stage weight decay $\lambda > 0$, radial shrinkage
  $-\eta \lambda W_{ij}$ continuously pulls latent weights sitting at
  $0.51 \gamma$ back across the threshold to `0.49 \gamma`, causing violent
  **trit chatter (`0 <-> +1` oscillation)** as $\eta$ decays, or trapping weights
  inside a dead zone!
- **Proven BitNet Two-Stage Recipe (`BitNet b1.58 2B4T`):**
  1. **Stage 1 (`0% -> 50%` tokens):** Use **`1.5x–2.0x` higher peak learning
     rate** than BF16 models (latent weights need larger steps to cross the
     $\pm 0.5\gamma$ quantization thresholds cleanly!) with standard decoupled
     weight decay $\lambda = 0.1$ to regularize latent norms.
  2. **Stage 2 (`50% -> 100%` tokens):** Step down LR smoothly **and set latent
     weight decay $\lambda \to 0.0$ completely!** Once latent weights have
     settled into their ternary basins, disabling weight decay stops threshold
     chatter and lets fine-grained flip timing converge cleanly, matching
     full-precision BF16 perplexity above `3B` parameters!

### Lossless `5-Trits-Per-Byte` (`1.60 bpw`) Hardware Packing
Naive `2-bit` packing (`4` trits/byte) wastes `25%` of codepoints (`0b11` unused)
and adds `+26%` memory overhead (`2.00` vs. `1.585` bits/weight). Base-3 radix
packing packs **5 ternary values** $t_0, \dots, t_4 \in \{0, 1, 2\}$ (shifted via
$u_k = \tilde{w}_k + 1$) into a single `u8` byte since $3^5 = 243 \le 255$,
achieving **`8 / 5 = 1.600` bits/weight** (`99.1%` Shannon efficiency!) with
fast SIMD `pshufb` / LUT decode in registers!

```jai
// Lossless 5-trits-per-byte (3^5 = 243 <= 255 -> 1.60 bits/weight!) base-3 codec
// for shipping BitNet b1.58 weights with 99.1% information-theoretic density.
pack_5_trits_u8 :: (trits: [5]s8) -> u8 {
    // Each trit in {-1, 0, +1} -> shifted {0, 1, 2}
    acc: u16 = 0;
    radix: u16 = 1;
    for k: 0..<5 {
        digit := u16(trits[k] + 1); // 0, 1, or 2
        acc += digit * radix;
        radix *= 3;
    }
    return u8(acc); // strictly in [0, 242]
}

unpack_5_trits_u8 :: (packed: u8) -> [5]s8 {
    out: [5]s8;
    rem := packed;
    for k: 0..<5 {
        out[k] = s8(rem % 3) - 1;
        rem /= 3;
    }
    return out;
}
```

## 2. Elastic & Matryoshka Nested Pretraining (`MatFormer` / `Flextron`)

Why train four separate dense/MoE models when you can structure **one** model so
its leading prefixes form clean, self-contained smaller models?

### Matryoshka Representation & FFN Slicing (`MatFormer` + Elastic Width/Depth)
Order hidden dimensions and FFN intermediate neurons from coarsest-to-finest
importance across $G = 4$ nested granularity prefixes:
- **FFN Nested Slicing (`MatFormer`):** Partition each SwiGLU block's $d_{\text{ff}}$
  neurons into nested prefixes $m_1 < m_2 < m_3 < m_4 = d_{\text{ff}}$ (e.g.
  $\{\frac{1}{4}, \frac{1}{2}, \frac{3}{4}, 1\} d_{\text{ff}}$, aligned to `256`-wide
  GPU tiles!). Sub-model $g$ simply slices the first $m_g$ rows of $W_1, W_3$ and
  first $m_g$ columns of $W_2$:

  $$\operatorname{FFN}^{(g)}(x) = W_{2,[:, :m_g]} \!\left(\operatorname{SiLU}(W_{1,[:m_g, :]} x) \odot W_{3,[:m_g, :]} x\right)$$

- **Full Elastic Width + Heads + MoE Top-$k$ (`Flextron`):** Also nest residual
  width $d^{(g)}$ (applying `RMSNorm` cleanly on the active prefix $x_{[:d^{(g)}]}$
  rescaled by $\sqrt{d^{(g)}}$!) and attention head subsets $n_h^{(g)}$, or train
  MoE routers under randomly sampled $k \in \{1, 2, 4, 8\}$ active experts per
  step (**Elastic MoE**) so serving engines can dynamically trade latency vs. IQ
  under live traffic spikes!

### Joint Multi-Granularity + Self-Distillation Objective
Evaluating all 4 subnetworks on every step would cost `~2.5x` FLOPs. Instead, use
**stochastic sandwich / cyclic subnetwork sampling** (`1` full network forward +
`1` randomly sampled subnetwork $g \in \{1, 2, 3\}$ per step = only **`~1.4x`
FLOPs** vs. `2.2x` for training 4 independent models!), and supervise the sampled
subnetwork with **in-place forward-KL self-distillation** from the detached full
network's logits $z^{(G)}$:

$$\mathcal{L}_{\text{step}} = \mathcal{L}_{\text{CE}}(z^{(G)}, y) + \alpha \mathcal{L}_{\text{CE}}(z^{(g)}, y) + (1 - \alpha)\, D_{\text{KL}}\!\left(\operatorname{stopgrad}(p^{(G)}) \;\|\; p^{(g)}\right)$$

Self-distillation from the live parent network (`α = 0.5`) boosts extracted
quarter- and half-size sub-models by **`+0.04` to `+0.08` BPB** over standalone
models trained from scratch at the same size — **and** gives an instant zero-cost
speculative decoding draft model (`g = 1` drafts for `g = 4` using shared prefix
weights already in SRAM/HBM!).

## 3. Low-Rank Gradient-Subspace Pretraining (`GaLore` / `ReLoRA` / `Apollo`)

When pretraining or mid-training large models on memory-constrained workstation
clusters (`RTX PRO 6000` / consumer nodes where optimizer states + full gradients
pinch VRAM), parameter weights *must* stay full-rank (`LoRA` alone $W_0 + BA$ has
rank $\le r$ and drastically underperforms full-rank pretraining!), **yet single-step
gradients $G_t \in \mathbb{R}^{m \times n}$ ($m \le n$) have rapidly decaying
singular spectra!**

1. **Gradient Low-Rank Projection (`GaLore`):**
   Keep $W_t \in \mathbb{R}^{m \times n}$ **100% full-rank**, but project gradients
   into a slowly rotating rank-$r$ subspace ($r \ll m$, e.g. $r = 256$ or $512$):
   - Every $T_{\text{svd}} = 200$ steps, compute truncated left singular vectors
     $P_t \in \mathbb{R}^{m \times r}$ of $G_t$ (`randomized SVD` in `< 2 ms`).
   - On steps $t \dots t + 199$, project $R_t = P_t^\top G_t \in \mathbb{R}^{r \times n}$,
     update miniature AdamW moments $(M_t, V_t) \in \mathbb{R}^{r \times n}$
     (**cutting optimizer state by `m / r = 16x`!**), and project the preconditioned
     step $\tilde{N}_t$ back to full weight space: $W_{t+1} = W_t - \eta \alpha P_t \tilde{N}_t$!
   - Because $P_t$ rotates every `200` steps, the cumulative sum $\sum_k \Delta W_k$
     spans the **entire full-rank $\mathbb{R}^{m \times n}$ space**!
2. **`Apollo` (SVD-Free Random-Sketch Channel Scaling):** Replaces the periodic
   SVD completely with a cheap fixed/seeded random Gaussian sketch $S \in \mathbb{R}^{r \times m}$
   computing per-column adaptive step scales from the low-rank sketch norm ratio
   $\|\operatorname{Adam}(S G_t)\|_{:,j} / \|S G_t\|_{:,j}$ — matching full AdamW
   at **`1/8`th** of rank-1 Adafactor overhead!

## Acceptance checks and independent evidence

- **Base-3 `5-trits-per-byte` bijection:** Exhaustively testing all $3^5 = 243$
  ternary 5-tuples verifies `unpack_5_trits_u8(pack_5_trits_u8(t)) == t` (`100%`
  lossless at `1.600` bits/weight).
- **BitNet Stage-2 zero-WD ablation:** On a toy ternary Transformer, disabling
  latent weight decay at `50%` training horizon reduces late-stage trit-flip
  chatter by `> 70%` and improves final validation loss by `>= 0.03` nats over
  constant $\lambda = 0.1$.
- **MatFormer prefix slicing + self-distillation:** A single nested `4`-rung
  `MatFormer` run produces 4 clean standalone checkpoints (`25%`, `50%`, `75%`,
  `100%` FFN width) whose `25%` sub-model outperforms a standalone `25%`-FFN
  baseline trained for equal wall-clock FLOPs.
