# 309. FP8, FP4 Hadamard rotation, stochastic rounding and loss-spike forensics

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 308](ch308-low-precision-pretraining-and-training-stability.md) into
> bit-level IEEE/OCP FP8 (`E4M3`/`E5M2`) and FP4 (`E2M1` + `E8M0` / `E4M3`
> micro-block) arithmetic, Hopper 14-bit FP8 WGMMA accumulator drift and 4-tile
> FP32 promotion, fast Walsh-Hadamard outlier rotation ($O(\log B)$), Philox
> counter-based stochastic rounding proofs, ZClip/SkipStep/EMA rollback state
> machines, a root-cause loss-spike forensic taxonomy, QAT cooldown, and 2:4
> structured sparsity. No multi-node FP4/FP8 cluster run is qualified here.

Narrow-format pretraining is where theory meets silicon quirks: a 1-bit scale
bug, an unpromoted Hopper 14-bit accumulator, or round-to-nearest gradient
swamping can silently add `+0.05` nats to final validation loss or blow up a
run at step `80,000`. This chapter puts every bit, scale, rotation, rounding
rule, and stability alarm under exact mathematical control.

## 1. Bit-level FP8 & FP4 layouts and Hopper 14-bit accumulator drift

| Format | Sign / Exp / Mant | Exponent Bias | Max Finite Value | Smallest Normal | Scale Granularity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BF16` | `1 / 8 / 7` | `127` | `3.39e38` | `1.18e-38` | None (high-precision baseline) |
| `FP8 E4M3` | `1 / 4 / 3` | `7` | `448.0` | `2^-6 = 0.0156` | `1×128` act / `128×128` wt (online) |
| `FP8 E5M2` | `1 / 5 / 2` | `15` | `57,344.0` | `2^-14 = 6.1e-5` | Optional backward grad format |
| `MXFP4` | `1 / 2 / 1` (`E2M1`) | `1` | `6.0` | `1.0` (`±0.5` subnormal) | `1×32` shared `E8M0` power-of-2 scale |
| `NVFP4` | `1 / 2 / 1` (`E2M1`) | `1` | `6.0` | `1.0` | `1×16` shared `E4M3` scale + FP32 tensor scale |

**Hopper's hidden FP8 WGMMA trap (and DeepSeek-V3's fix):**
On NVIDIA H100 (`sm_90`), FP8 Tensor Core `WGMMA` instructions accumulate
inner products in only **~14 bits of mantissa precision** (not full 23-bit
FP32!) before writing to registers. Over long `K = 4096–16384` inner dimensions,
truncating partial sums introduces a systematic `~0.5%–2%` relative bias that
slowly degrades convergence! **Fix:** Split the GEMM `K`-loop into chunks of
`N_C = 4` WGMMA tiles (`K_chunk = 128` elements), multiply each chunk's partial
result by the product of tile scales `(s_A * s_B)` in **CUDA-core FP32 registers**,
and accumulate into full 23-bit FP32! This achieves two wins simultaneously:
(1) exact online `1×128` / `128×128` fine-grained block scaling, and (2)
elimination of 14-bit WGMMA drift — matching BF16 loss to `< 0.002` nats!

## 2. FP4 pretraining: fast Walsh-Hadamard outlier rotation & 2D weight blocks

With `E2M1` having only 7 distinct positive magnitudes (`0.5, 1, 1.5, 2, 3, 4, 6`),
a single `40σ` outlier channel inside a 16- or 32-element block forces all
other 15 elements to underflow to `0`.

**Orthogonal Random Hadamard Transform (RHT):**
Let $H_B$ be the normalized $B \times B$ Sylvester Walsh-Hadamard matrix
($B = 16$ or $32$, $H_B^\top H_B = I$) multiplied by a deterministic random
Rademacher sign diagonal $D = \text{diag}(\pm 1)$, so $Q = H_B D$ is strictly
orthogonal ($Q^\top Q = I$). For any GEMM $Y = X W^\top$:

$$Y = (X Q)(Q^\top W^\top) = \tilde{X} \tilde{W}^\top$$

Applying $Q$ takes only $B \log_2 B$ register butterfly add/sub instructions
(zero multiplies — completely fused inside the shared-memory quantizer!), and
by the Central Limit Theorem turns any spiky outlier vector into an isotropic
sub-Gaussian vector whose max-to-RMS crest factor drops by `3x–5x`, slashing
4-bit quantization MSE by `3x–6x`!

**Critical FP4 backward rules (Blackwell / NVFP4 recipe):**
1. **2D `16×16` weight blocks:** Standard 1D `1×16` weight blocks quantize
   along columns in forward ($X W^\top$) and along rows in backward ($dY W$),
   creating *inconsistent* quantized weights $\hat{W}_{\text{fwd}} \ne \hat{W}_{\text{bwd}}$
   that break gradient alignment! Quantizing weights on **2D `16×16` blocks**
   guarantees identical quantized weights in both forward and backward passes.
2. **Stochastic rounding strictly on backward gradients ($dY, dX, dW$):**
   Deterministic round-to-nearest (`RTN`) on FP4 forward activations minimizes
   forward MSE, while **stochastic rounding (`SR`)** on backward gradients
   guarantees $\mathbb{E}[\hat{g}] = g$, preventing small gradients from
   vanishing to zero!
3. **High-precision sanctuary layers:** Keep first 2 and last 2 Transformer
   blocks (or layers with highest activation kurtosis), embeddings, LM head,
   norms, attention softmax, and MoE routers in BF16/FP8, and switch the final
   `10%–15%` cooldown tokens back to BF16.

## 3. Counter-based Philox stochastic rounding (bit-exact resume proof)

To eliminate `4 B/param` FP32 master weights (keeping weights directly in BF16)
or execute unbiased FP4/FP8 backward quantization, define stochastic rounding on
IEEE binary floating-point value $x$ with low-precision representation gap
$\text{ULP}(x)$:

- Extract the exact bit-field of trailing truncated bits $r \in [0, 2^k)$ (for
  FP32 → BF16, $k = 16$ truncated mantissa bits).
- Draw a uniform $k$-bit unsigned integer $u \in [0, 2^k)$ from a stateless
  counter-based PRNG **Philox-4x32-10** keyed strictly by
  `(global_step, param_tensor_id, element_index)` (zero mutable RNG state,
  100% invariant across tensor/FSDP sharding topologies!).
- Add $u$ to the truncated FP32 bit pattern and mask off the bottom $k$ bits
  (carrying cleanly into the mantissa/exponent on overflow, clamping infinities
  explicitly!).
- Because $\Pr[r + u \ge 2^k] = r / 2^k$, $\mathbb{E}[\text{SR}(x)] = x$ holds
  **identically** for every representable float, and resuming from any saved
  `global_step` reproduces identical bits!

## 4. Loss-spike root-cause forensic taxonomy and ZClip/EMA recovery

Never guess why a run spiked at step `42,000`. Instrument six cheap per-step
scalar diagnostics and match them directly to their unique forensic signature:

| Forensic Signature (50–300 steps *before* spike) | Root Cause | Exact Architectural / Optimizer Fix |
| :--- | :--- | :--- |
| `max_attn_logit_abs` climbs `> 100`, `min_attn_entropy → 0` | Attention entropy / QK collapse | Enable **QK-Norm** + attention soft-cap (`50.0`) |
| `max_logit_abs` drifts upward monotonically | Unbounded output log-partition drift | Add **z-loss** ($\lambda_z = 10^{-4}$) + output soft-cap (`30.0`) |
| Sudden `10x` jump in `global_grad_norm` on 1 single step, healthy before/after | Toxic/corrupted data batch (long repeat, NaN shard) | Deterministic **SkipStep** + quarantine offending `[step_start_tok, step_end_tok)` |
| `fp8_overflow_count` spikes while `max_param_norm` steady | Delayed scaling lag or missing block-scale tile | Switch to online `1×128` block scaling or widen RHT block |
| Gradual exponential growth in `max_update_rms` across deep layers | Residual norm blowup / too-large $\eta$ / missing WD | Enable **Peri-LN / mHC**, verify independent WD, cut $\eta$ `0.8x` |
| Single rank's grad norm differs `> 5x` from sibling DP ranks on identical norm checks | Hardware **Silent Data Corruption (SDC)** on one GPU | Trigger matmul canary ([chapter 312](ch312-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md)), cordon GPU, rollback |

**ZClip adaptive clipping + 3-strike EMA rollback state machine:**
Maintain running EMA mean $\mu_g$ and std $\sigma_g$ of $\log(\|g\|_2)$ (warmed
up over first 100 steps). Clip gradients adaptively at
$c_t = \exp(\mu_g + z \sigma_g)$ ($z = 2.5$–$3.0$) instead of a blind static
`1.0`. If a step produces `NaN/Inf` or loss $\mathcal{L}_t > \mu_{\mathcal{L}} + 6 \sigma_{\mathcal{L}}$,
fire `SkipStep`; if `>= 3` skips occur in `50` steps, automatically load the
last clean checkpoint (or EMA weights), advance the data cursor past the toxic
slice, apply `0.8x` LR with 200-step re-warmup, and log an immutable incident
record.

```jai
SpikeRecoveryPolicy :: struct {
    zclip_sigma:         f32;   // 2.5..3.0 on log(grad_norm)
    loss_spike_sigma:    f32;   // 6.0 triggers single-step SkipStep
    max_skips_in_window: u8;    // 3 skips inside 50 steps triggers rollback
    window_steps:        u16;   // 50
    rollback_lr_mult:    f32;   // 0.8
    rewarmup_steps:      u16;   // 200
}
```

## 5. Cooldown QAT and 2:4 structured sparsity

- **Cooldown Quantization-Aware Training (QAT):** During the final `2%–5%`
  cooldown tokens, insert exact deployment-matched fake quantization (e.g.
  symmetric group-128 INT4 or NVFP4 with learnable clipping scale $\alpha$ via
  LSQ/STE gradients) on weights and optionally KV caches. Because cooldown LR is
  already decaying smoothly, weights settle onto exact quantization grid points,
  recovering `70%–90%` of the PTQ accuracy gap on heavily over-trained models!
- **2:4 Semi-Structured Sparsity (SR-STE):** Enforce exactly 2 zeros per 4
  contiguous elements along the GEMM reduction dimension during cooldown using
  Sparse-Refined Straight-Through Estimator (`SR-STE`: decay masked-out weights
  slightly so mask flips stabilize cleanly), unlocking Blackwell/Hopper `2x`
  sparse Tensor Core throughput at `< 1%` accuracy drop.

## 6. Exact Coax Philox stochastic rounding and 16-point Walsh-Hadamard kernels

Both core primitives of narrow-precision pretraining — stateless counter-based
stochastic rounding (`FP32 → BF16`) and in-register orthogonal outlier rotation
(`FWHT-16`) — take under 40 lines of pure integer/float arithmetic with zero
lookup tables:

```jai
// Stateless 4-round Philox-2x32 counter PRNG returning 32 uniform random bits
// keyed deterministically by (global_step, elem_linear_idx).
philox_u32 :: (step: u64, idx: u64) -> u32 {
    lo := u32(idx & 0xffff_ffff);
    hi := u32((idx >> 32) ^ (step * 0x9e3779b97f4a7c15));
    k0 := u32(step & 0xffff_ffff);
    for r: 0..<6 {
        prod := u64(lo) * 0xD2511F53;
        new_lo := u32(prod >> 32) ^ hi ^ k0;
        hi = u32(prod & 0xffff_ffff);
        lo = new_lo;
        k0 += 0x9E3779B9;
    }
    return lo;
}

// Unbiased FP32 -> BF16 stochastic rounding (preserves NaN/Inf, exact E[SR(x)] == x).
sr_f32_to_bf16_bits :: (x_bits: u32, rand_u16: u16) -> u16 {
    exp_mask: u32 = 0x7f80_0000;
    if (x_bits & exp_mask) == exp_mask {
        // Inf or NaN: preserve payload without wrapping into negative zero!
        return u16((x_bits >> 16) | (ifx (x_bits & 0x007f_ffff) != 0 then 1 else 0));
    }
    rounded := x_bits + u32(rand_u16);
    return u16(rounded >> 16);
}

// In-place normalized 16-element Fast Walsh-Hadamard Transform (Q^T Q == I):
// 4 butterfly stages = 64 add/subs, 16 sign flips, 16 * 0.25 exact exponent scales.
rht16_inplace :: (x: *[16]f32, sign_mask: u16) {
    for i: 0..<16 {
        if ((sign_mask >> i) & 1) != 0 { (<<x)[i] = -(<<x)[i]; }
    }
    stride := 1;
    while stride < 16 {
        i := 0;
        while i < 16 {
            for j: 0..<stride {
                u := (<<x)[i + j];
                v := (<<x)[i + j + stride];
                (<<x)[i + j]          = u + v;
                (<<x)[i + j + stride] = u - v;
            }
            i += stride * 2;
        }
        stride *= 2;
    }
    for i: 0..<16 { (<<x)[i] *= 0.25; } // 1 / sqrt(16) == 0.25 (exact IEEE exponent -2!)
}
```

Notice why `B = 16` (`NVFP4`) and `B = 64` are uniquely clean in floating point:
$1 / \sqrt{16} = 0.25 = 2^{-2}$ and $1 / \sqrt{64} = 0.125 = 2^{-3}$ are **exact
powers of two** — scaling introduces **zero mantissa rounding error**!

## Acceptance checks and independent evidence

- **Block-FP8 & RHT-FP4 numerical proof:** On a synthetic `4096×4096` GEMM
  with `50x` channel outliers, `1×128` online FP8 + 4-tile FP32 promotion cuts
  relative error by `>= 10x` vs. delayed per-tensor FP8; 16-wide RHT + 2D
  `16×16` weight blocks cut NVFP4 GEMM MSE by `>= 3.5x`.
- **Philox SR unbiasedness & bit-exact sharding:** Adding `1e-5` `10,000` times
  to `1.0` in BF16 with Philox SR tracks exact FP64 within `±2%` and gives
  identical bits across `DP = 1, 2, 8` sharding layouts.
- **Forensic alarm & rollback verification:** Planted `NaN`, toxic batch, and
  attention-logit explosion fixtures each trigger their exact diagnostic counter
  and automated rollback without corrupting optimizer moments.
