# Appendix A. Floating-Point, Block-Scaled and Quantized Formats

Psionic operates directly on IEEE floating-point words, OCP/NVIDIA microscaled
formats, and GGUF block/lattice quantizations without delegating bit decoding to
third-party libraries. Every format in Psionic carries an explicit **storage
layout**, **scale hierarchy**, **NaN/Inf refusal rule**, and **accumulator
profile**.

## 1. Scalar IEEE and Narrow Floating-Point Formats

| Format | Bits `(S, E, M)` | Exponent Bias | Normal Dynamic Range | Max Exact Integer | NaN / Inf Convention | Primary Psionic Use |
| --- | --- | --- | --- | --- | --- | --- |
| **`FP64` (`f64`)** | `64` `(1, 11, 52)` | `1023` | $\approx 2.22 \times 10^{-308} \dots 1.80 \times 10^{308}$ | $2^{53} = 9.007 \times 10^{15}$ | IEEE 754 | CPU wide reductions (`CPU-f32-wide-v1`), exact ReLU/attention weight compilers ([Ch. 227–233](ch227-attention-as-exact-memory.md)), AdamW reference master copies ([Ch. 124](ch124-adamw-and-explicit-precision.md)). |
| **`FP32` (`f32`)** | `32` `(1, 8, 23)` | `127` | $\approx 1.18 \times 10^{-38} \dots 3.40 \times 10^{38}$ | $2^{24} = 16,777,216$ | IEEE 754 | GPU/TPU master weights, Gated DeltaNet recurrent states $S_t$ ([Ch. 276](ch276-execute-olmicro-on-cpu-metal-and-cuda.md)), RoPE phase angles, cross-entropy logits & `z-loss`, Sinkhorn mHC mixes. |
| **`TF32`** | `19` `(1, 8, 10)` | `127` | `FP32` exponent range | $2^{11} = 2,048$ | Tensor Core internal | Optional Hopper/Ada Tensor Core F32 input mode (never assumed exact). |
| **`BF16`** | `16` `(1, 8, 7)` | `127` | $\approx 1.18 \times 10^{-38} \dots 3.39 \times 10^{38}$ | $2^8 = 256$ | IEEE upper 16 bits of `f32` | Standard open-weight Safetensors storage ([Ch. 7](ch007-reading-original-weights.md)), activations, attention QKV, Muon Newton-Schulz iterations ([Ch. 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md)). Warning: integers $> 256$ lose unit spacing (fatal for raw RoPE positions!). |
| **`FP16`** | `16` `(1, 5, 10)` | `15` | $6.10 \times 10^{-5} \dots 65,504$ | $2^{11} = 2,048$ | IEEE 754 | Metal/CUDA KV caches, tensor-core fragments; requires dynamic loss scaling in backward ([Ch. 116](ch116-train-within-a-memory-budget.md)). |
| **`FP8 E4M3FN`** | `8` `(1, 4, 3)` | `7` | $2^{-6} \dots \pm 448.0$ (subnormal $2^{-9}$) | `16` | **No Inf**; only `0x7f`/`0xff` = NaN | Forward weights & activations ([Ch. 82](ch082-original-fp8-weights.md), [Ch. 95](ch095-v41s-expert-weights.md), [Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)), NVFP4 per-16 scales, quantized AdamW $m_t$ moments ([Ch. 311](ch311-optimizer-internals-sharded-states-fp8-moments-and-async-cpu-offload.md)). |
| **`FP8 E5M2`** | `8` `(1, 5, 2)` | `15` | $2^{-14} \dots \pm 57,344$ | `8` | IEEE (`exp=31`: Inf/NaN) | High-dynamic-range backward activation gradients `dY` in hybrid FP8 training ([Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)). |
| **`FP4 E2M1`** | `4` `(1, 2, 1)` | `1` | $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ | `4` | **No NaN, No Inf** (`8 = -0.0`) | `MXFP4` ([Ch. 60](ch060-original-mxfp4-weights.md)) and `NVFP4` ([Ch. 266](ch266-original-nvfp4-and-mxfp8-weights.md), [Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)) packed nibble elements. |
| **`UE8M0`** | `8` `(0, 8, 0)` | `127` | Pure powers of two $2^{s - 127}$ | — | `0xff` = NaN; Psionic caps $s$ so scaled max stays finite in `f32` | Shared micro-block exponent scale in OCP `MXFP4`, `MXFP8`, Mistral/DeepSeek block-FP8 ([Ch. 60](ch060-original-mxfp4-weights.md), [Ch. 82](ch082-original-fp8-weights.md), [Ch. 266](ch266-original-nvfp4-and-mxfp8-weights.md)). |

---

## 2. Microscaled Formats (`MXFP4`, `NVFP4`, `MXFP8`)

```text
  MXFP4 (32 values = 17 bytes = 4.25 bits/weight):
    [ 16 bytes: 32 x 4-bit E2M1 nibbles ] + [ 1 byte: UE8M0 scale 2^(s - 127) ]

  NVFP4 (16 values = 9 bytes + per-tensor f32 = ~4.50 bits/weight):
    [  8 bytes: 16 x 4-bit E2M1 nibbles ] + [ 1 byte: unsigned E4M3FN block scale ]
    * [ 4-byte positive finite f32 per-tensor global_scale ]

  MXFP8 (32 values = 33 bytes = 8.25 bits/weight):
    [ 32 bytes: 32 x 8-bit E4M3FN codes ] + [ 1 byte: UE8M0 scale 2^(s - 127) ]
```

- **Why `NVFP4` beats `MXFP4` under outliers:** `MXFP4` rounds block scales to coarse powers of two (`UE8M0`, up to $2\times$ quantization step jump over `32` elements), whereas `NVFP4` uses **fractional `E4M3` scales every `16` elements** plus a global `FP32` tensor scale—cutting quantization MSE by $\sim 2.4\times$ and enabling stable FP4 pretraining when paired with $16\times 16$ Random Hadamard Transforms ([Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)).

---

## 3. GGUF Block, K-Quant, and Lattice Formats ([Chapters 49–51](ch049-read-a-gguf-file.md))

| Format | Block Size | Bytes / Block | Effective Bits / Weight | Structure & Psionic Notes |
| --- | --- | --- | --- | --- |
| **`Q8_0`** | `32` | `34 B` | `8.50 bpw` | `1 × FP16` scale + `32 × int8`; near-lossless trunk & KV cache format ([Ch. 50](ch050-quantized-weights-and-caches.md), [Ch. 101](ch101-mayas-recipe-v41-flash-on-one-card.md)). |
| **`Q4_0`** | `32` | `18 B` | `4.50 bpw` | `1 × FP16` symmetric scale + `16 B` nibbles (`q - 8`). |
| **`Q4_K` / `Q4_K_M`** | `256` | `144 B` | `4.50 bpw` (`~4.8` mixed) | Super-block (`FP16 d, dmin`) + `8` sub-blocks of `32` weights with 6-bit packed sub-scales/mins; primary local Metal 4 / CUDA format (`Qwen4`, `Muse-Glimmer-1.5`). |
| **`Q5_0` / `Q6_K`** | `32` / `256` | `22 B` / `210 B` | `5.50` / `6.56 bpw` | Used on sensitive attention/router/PLE tensors (`Qwen4` `blk.1` PLE in `Q5_0`, output heads in `Q6_K`). |
| **`IQ4_NL` / `IQ4_XS`** | `32` / `256` | `18 B` / `136 B` | `4.50` / `4.25 bpw` | Non-linear 16-entry Gaussian-matched lookup grid (`kvalues_iq4nl`); standard for `Inkling 2 Mini` (`17.63 GB` GGUF, [Ch. 271](ch271-run-inkling-2-mini-in-openagents-desktop.md)). |
| **`IQ3_XXS` / `IQ2_XS`** | `256` | `98 B` / `74 B` | `3.06` / `2.31 bpw` | `E8`-inspired vector lattice codebooks (SHA-256-pinned grids in [Ch. 51](ch051-k-quants-and-lattice-quants.md)) weighted by activation `imatrix`; restricted strictly to routed MoE experts in `Maya-S` ([Ch. 101](ch101-mayas-recipe-v41-flash-on-one-card.md)) while trunk stays $\ge 8$-bit! |
| **`fractional_q4` (`W4A8`)** | `32` / `128` | Group-scaled | `~4.25 bpw` | 4-bit weights paired with fast dynamic `INT8` / `E4M3` activations on Apple M5 TensorOps and NVIDIA `dp4a`/Tensor Cores ([Ch. 48](ch048-integer-matrix-products.md), [Ch. 329](ch329-glimmer-and-pg15a-surgical-null-space-lora.md)). |
| **`BitNet b1.58` Ternary** | `5` trits (`1 B`) | `1 B` + tensor `f32` $\gamma$ | **`1.60 bpw`** (`log2(3) = 1.585`) | Base-3 radix packing ($3^5 = 243 \le 255$) of `absmean`-quantized $\{-1, 0, +1\}$ weights trained natively from scratch with `SubLN` + `INT8` activations (`zero` FP multiplies; [Ch. 314](ch314-ternary-bitnet-matryoshka-elastic-and-subspace-pretraining.md)). |
| **`FSQ` / `LFQ` Visual Grids** | `6–18` dims | Implicit integer index | `13–16 bits/patch` | Parameter-free Finite Scalar / Lookup-Free Quantization onto bounded hypercube levels (e.g. `[8,8,8,5,5,5] = 64,000` codes) with `> 99%` codebook utilization ([Ch. 306](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md)). |

---

## 4. Psionic Numerical Accumulation Invariants

1. **Never inherit original-weight qualification onto quantized profiles:** Every quantized format (`Q8_0`, `Q4_K`, `NVFP4`, `Maya-S`, `fq4`) must pass its own `QzCard` or `GLQZ` full-vocabulary `KL` and `Top-1` parity gate ([Ch. 50](ch050-quantized-weights-and-caches.md), [Ch. 101](ch101-mayas-recipe-v41-flash-on-one-card.md), [Ch. 329](ch329-glimmer-and-pg15a-surgical-null-space-lora.md)).
2. **Apple Metal subnormal & `f64` boundary ([Ch. 47](ch047-elephant-on-metal.md)):** Apple GPUs lack native `f64` ALUs and flush `f32` subnormals; Metal profiles state compensated float-float (`dd`) or wide `f32` tile reductions explicitly rather than claiming IEEE `binary64` identity.
3. **Hopper `FP8` WGMMA promotion ([Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)):** Hopper's internal WGMMA accumulator carries ~14 fractional mantissa bits before promotion; promote to `FP32` registers every $N_{\text{acc}} = 4$ tiles (`K = 128`) so long inner dimensions never drift.
4. **Stochastic rounding (`SR`) on low-precision master updates:** Updating a `BF16` or `FP8` weight directly with round-to-nearest-even stalls whenever $|\eta \Delta w| < \frac{1}{2}\text{ULP}(w)$; counter-based Philox stochastic rounding (`psionic/lib/optim/adamw-bf16-sr.coax`) restores unbiased expectation $\mathbb{E}[\text{SR}(x)] = x$.
