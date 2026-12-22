# 312. Low-precision pretraining and training stability

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> narrow-format pretraining and stability engineering stack: FP8 (E4M3 / E5M2)
> delayed and block-wise scaling, FP4 / NVFP4 / MXFP4 pretraining with Hadamard
> transforms, BF16 and FP8 stochastic rounding for master weights, adaptive
> gradient clipping, spike-skip and automatic EMA rollback, loss-spike
> root-cause instrumentation, Quantization-Aware Training (QAT) for INT4/FP4
> deployment, and 2:4 structured sparsity. No multi-GPU FP8/FP4 pretraining
> campaign is qualified here.

Tensor Cores on Hopper and Blackwell deliver `2x` throughput in FP8 and `4x`
throughput in FP4 relative to BF16, while halving activation and communication
bandwidth. Naive casting, however, destroys gradient signal on outlier channels
and causes catastrophic loss spikes thousands of steps into a run. Narrow-format
pretraining succeeds only when **scaling granularity, outlier rotation,
rounding bias, and stability telemetry** are engineered as first-class contracts.

## 1. FP8 mixed-precision training: delayed vs. block-wise scaling

IEEE/OCP FP8 defines two formats: **`E4M3`** (1 sign, 4 exponent, 3 mantissa,
max `448`, higher precision — used for forward weights $W$ and activations $X$)
and **`E5M2`** (1 sign, 5 exponent, 2 mantissa, max `57,344`, wider dynamic
range — used for backward gradients $dY$, though block-wise scaling allows
`E4M3` everywhere):

1. **Per-tensor delayed scaling (Transformer Engine classic):** Maintain a
   history window of recent tensor `amax` values and compute a single FP32
   scale factor $s = \text{FP8\_MAX} / \max(\text{amax}_{\text{history}})$ for
   the whole matrix. Fast, but **one single outlier activation channel** forces
   the scale down across the entire tensor, underflowing 99% of normal elements
   to zero.
2. **Fine-grained tile / block-wise scaling (DeepSeek-V3 / MXFP8):**
   Partition activations into `1 × 128` micro-tiles along the inner dimension
   and weights into `128 × 128` blocks, storing one E8M0 (power-of-two) or FP32
   scale per tile and computing **online** `amax` right inside the quantizing
   kernel before GEMM accumulation into FP32 registers (with periodic promotion
   from low-bit Tensor Core accumulators every `4` WGMMA tiles to eliminate
   14-bit Hopper FP8 accumulator truncation bias). Block-wise FP8 closes the
   perplexity gap to BF16 to `< 0.002` nats while retaining nearly full FP8
   throughput.
3. **High-precision islands:** Keep embeddings, output LM head, `RMSNorm`,
   attention softmax, MoE router logits, and optimizer master weights/moments
   in BF16/FP32.

## 2. FP4 / NVFP4 / MXFP4 pretraining with Hadamard transforms

Dropping from 8 bits to 4 bits (`E2M1`: only 16 representable values
$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$) collapses naive
training because activation and gradient outliers overwhelm the 3-bit dynamic
range. Four techniques make FP4 pretraining converge cleanly:

1. **Micro-block scaling (`MXFP4` / `NVFP4`):** Share an `E8M0` scale across
   every `32` elements (`MXFP4`) or an `E4M3` scale across every `16` elements
   plus a per-tensor FP32 global scale (`NVFP4`, [chapter 60](ch060-original-mxfp4-weights.md),
   [chapter 266](ch266-original-nvfp4-and-mxfp8-weights.md)).
2. **Random Hadamard Transforms (RHT):** Multiply inputs and weights by a fast
   orthogonal Walsh-Hadamard block matrix $H_B$ ($B = 16$ or $32$, costing
   $O(\log B)$ additions, $H_B^\top H_B = I$) before FP4 quantization:
   $(X H_B)(H_B^\top W) = X W$. Orthogonal rotation spreads sharp channel
   outliers evenly across all $B$ elements, turning heavy-tailed distributions
   into near-Gaussian vectors whose quantization MSE drops by `3x–6x`.
3. **2D weight block quantization & SR on backward:** Keep weights quantized on
   `16 × 16` 2D blocks (consistent between forward $X W^\top$ and backward
   $dY W$) and apply **stochastic rounding** strictly on backward gradient
   tensors ($dY, dX, dW$) so small gradient updates remain unbiased in
   expectation instead of rounding systematically to zero!
4. **BF16 precision transition at cooldown:** Switch the final `5%–15%` of
   tokens (cooldown stage) from FP4 back to BF16/FP8 so final weight geometry
   settles without 4-bit quantization floor noise.

## 3. Stochastic rounding for BF16 and FP8 master weights

When parameter updates $|\eta \Delta w| < \frac{1}{2}\text{ULP}(w)$ (common
with BF16 weights where mantissa is only 7 bits, $\text{ULP} \approx 2^{-7}|w|$),
round-to-nearest-even silently **drops** updates (`swamping`), stalling late
training unless full FP32 master weights are kept. **Stochastic rounding**
rounds $x \in [x_{\text{lo}}, x_{\text{hi}}]$ to $x_{\text{hi}}$ with
probability $(x - x_{\text{lo}}) / (x_{\text{hi}} - x_{\text{lo}})$ and to
$x_{\text{lo}}$ otherwise, using a deterministic counter-based PRNG (Philox /
Threefry keyed by `(step, param_id, elem_idx)` so resume stays bit-exact):

$$\mathbb{E}[\text{SR}(x)] = x$$

Unbiased rounding eliminates the need for FP32 master copies on BF16 weights
(saving `2 B/param` of HBM) and removes bias in FP8/FP4 backward passes.

## 4. Loss-spike root-cause instrumentation, spike-skip and EMA rollback

Loss spikes in multi-week pretraining runs are almost always **preceded** by
measurable internal pathologies 50–500 steps earlier. Every trainer must log a
compact per-step telemetry header:

```jai
StabilityTelemetry :: struct {
    step:               u64;
    loss:               f32;
    global_grad_norm:   f32;
    max_param_norm:     f32;
    max_logit_abs:      f32;    // catches output logit explosion before NaN
    max_attn_logit_abs: f32;    // catches QK collapse / attention entropy drop
    min_attn_entropy:   f32;
    max_update_rms:     f32;    // ||delta W||_RMS / ||W||_RMS per layer
    fp8_overflow_count: u32;
    skipped_step:       bool;
}
```

When a spike occurs, apply an ordered, deterministic **3-tier mitigation policy**
(extending Olmicro's `#authority` SkipStep contract in
[chapter 278](ch278-pretrain-olmicro-from-scratch-to-parity.md)):

1. **Adaptive gradient clipping (AGC / ZClip):** Track an exponential moving
   average $\mu_g$ and variance $\sigma_g^2$ of global gradient norms; clip at
   $\min(c_{\max}, \mu_g + z \sigma_g)$ (e.g. $z = 3.0$) rather than a single
   static clip threshold that becomes too loose once norms shrink.
2. **Deterministic spike-skip:** If a step produces non-finite loss/gradients
   **or** loss exceeds $\mu_{\mathcal{L}} + k \sigma_{\mathcal{L}}$ (e.g.
   $k = 6$), skip the optimizer commit cleanly (recording the exact skipped
   data batch range so post-mortem forensics can inspect the culprit shard).
3. **Automatic EMA / checkpoint rollback:** If $\ge 3$ spikes happen within a
   50-step window, automatically roll weights and optimizer moments back to the
   last healthy checkpoint (or EMA shadow weights), skip the toxic data window,
   temporarily drop LR by `0.8x` with a short 200-step re-warmup, and resume.

## 5. Quantization-Aware Training (QAT) and 2:4 structured sparsity

Post-training quantization (PTQ: AWQ, GPTQ, SmoothQuant, SpinQuant) degrades
sharply at INT4/FP4 on models over-trained far past Chinchilla
([chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md)). Running
**QAT** during the final `2%–5%` cooldown tokens — inserting Straight-Through
Estimator (STE) fake-quantization matching the exact target deployment kernel
(e.g. `NVFP4`, `Q4_K_M`, or `INT4` group-128 weights + FP8 KV cache) —
recovers `60%–90%` of PTQ accuracy loss at a tiny fraction of pretraining cost.

Similarly, **2:4 semi-structured sparsity** (retaining the 2 largest-magnitude
weights in every contiguous group of 4 via STE masking + SR-STE sparse decay
during cooldown) unlocks `2x` Tensor Core sparse MMA throughput while keeping
hardware alignment exact.

## Acceptance checks and independent evidence

- **FP8/FP4 quantization error & Hadamard bound:** On a heavy-tailed synthetic
  activation matrix with `100x` channel outliers, block-wise `1×128` FP8 cuts
  GEMM relative error by `>= 10x` vs. per-tensor delayed scaling, and 16-wide
  RHT cuts MXFP4/NVFP4 quantization MSE by `>= 3x`.
- **Stochastic rounding unbiasedness & determinism:** Over `10,000` tiny
  sub-ULP increments of `1e-5` added to `1.0` in BF16, round-to-nearest drifts
  by `100%` (stays `1.0`), whereas counter-based Philox SR tracks exact FP64
  accumulation within `±2%` and replays bit-identically across restarts.
- **Planted spike & NaN recovery:** Injecting a synthetic `NaN` gradient at
  step 50 and a `100x` toxic batch at step 100 triggers exact `SkipStep` and
  automatic checkpoint rollback without corrupting optimizer moments, leaving
  final validation loss within `0.005` nats of a clean control run.
- **QAT vs. PTQ recovery gate:** A small over-trained model quantized to INT4
  via cooldown QAT recovers `>= 50%` of the perplexity gap between BF16 and
  round-to-nearest PTQ.
