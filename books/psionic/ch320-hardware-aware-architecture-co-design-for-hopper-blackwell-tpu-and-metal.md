# 320. Hardware-aware architecture co-design across Hopper, Blackwell, Cloud TPU and Apple Metal

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> silicon-first model architecture rules: aligning hidden dimensions, head
> sizes, vocabulary padding, GQA ratios, MoE expert tile granularities, and
> quantization formats directly to Hopper (`sm_90a` WGMMA), Blackwell
> (`sm_100a`/`sm_120a` TCGen05 + NVFP4), Cloud TPU (`v5p`/`v6e` MXU systolic
> arrays + ICI torus), and Apple Silicon (`M4/M5 Max` Metal 4 unified memory).
> No new multi-platform hardware benchmark is qualified here.

Two models with **identical parameter counts $N$ and identical mathematical
FLOPs $6 N D$** regularly differ by **`1.8x–3.0x` in wall-clock training speed
and serving throughput** solely because one model's dimensions straddle Tensor
Core / MXU tile boundaries, trigger uncoalesced L2 cache misses, or starve
inter-chip links! Architecture co-design fixes every shape invariant *before*
step `0` is ever launched.

## 1. Silicon capability and roofline reference table

| Accelerator | Peak Dense Tensor | Peak FP8 / FP4 | HBM Capacity & BW | Ridge Point (BF16 / FP8) | Native Matrix Tile / Interconnect |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA H100 / H200 (`sm_90a`)** | `989 TFLOPS` (BF16) | `1,979 TFLOPS` (FP8) | `80–141 GB` @ `3.35–4.8 TB/s` | `295 / 412 FLOP/B` | `WGMMA 64×N×16` (`N<=256`); `900 GB/s` NVLink4 |
| **NVIDIA B200 (`sm_100a`)** | `2,250 TFLOPS` (BF16) | `4,500` (FP8) / **`9,000` (NVFP4)** | `192 GB` @ `8.0 TB/s` | `281 / 562 FLOP/B` | `TCGen05 128×256×K` + TMEM; `1.8 TB/s` NVLink5 |
| **RTX PRO 6000 Blackwell (`sm_120a`)** | `~504 TFLOPS` (BF16) | `1,008` (FP8) / `2,016` (NVFP4) | `96 GB` GDDR7 @ `1.8 TB/s` | `280 / 560 FLOP/B` | Workstation MMA + `.ptxb` native kernels |
| **Cloud TPU `v6e` (Trillium)** | `918 TFLOPS` (BF16) | `1,836 TFLOPS` (INT8/FP8) | `32 GB` @ `1.6 TB/s` | **`574 FLOP/B`!** | **`256×256` MXU systolic!** 2D ICI torus |
| **Apple M5 Max (Metal 4)** | `~65–80 TFLOPS` (FP16/BF16) | INT4/PQ4A dequant-MMA | `128 GB` Unified @ `546+ GB/s` | `~130 FLOP/B` | `simdgroup_matrix 8×8` / Metal 4 TensorOps |

## 2. Ten mandatory dimension-alignment invariants (never violate!)

1. **Head dimension $d_h = 128$ (or `64` / `256`, NEVER `80`, `96`, or `112`!):**
   FlashAttention-3/4, Metal 4 register-resident GQA, and TPU Pallas splash-attention
   tile SRAM buffers strictly on powers of two (`64`, `128`, `256`). Non-power-of-two
   $d_h$ forces predicated tail loads, register spilling, and `25%–40%` kernel
   slowdown!
2. **Hidden width $d$ and FFN width $d_{\text{ff}}$ divisible by `256` (ideally `512`):**
   - On Hopper/Blackwell FP8/NVFP4, block quantization uses `128`-element (`FP8`)
     or `16`/`32`-element (`FP4`) tiles, and `TCGen05` / `WGMMA` achieves peak
     efficiency at `M, N` multiples of `128` or `256`.
   - **On Cloud TPU `v6e`, the MXU systolic array grew from `128×128` (`v5e/v5p`)
     to `256×256`!** Any matrix dimension (after `TP` sharding!) not divisible by
     **`256`** leaves systolic lanes masked off with zeros! Always enforce
     $(d / TP) \bmod 256 == 0$ and $(d_{\text{ff}} / TP) \bmod 256 == 0$!
   - When computing SwiGLU width $\lfloor \frac{8}{3} d \rfloor$, **always round
     UP to the nearest multiple of `256` · `TP`** (never `64` or odd numbers!).
3. **Vocabulary size $V$ padded to a multiple of `128 · TP` (e.g. `256` or `1024`):**
   Adding 37 special tokens (`V = 128,037` instead of `128,256`) forces the
   massive `[B·T, V]` LM-head GEMM off aligned `16`-byte TMA vector loads and
   drops GEMM throughput by **`20%–35%`**. Pad $V$ cleanly with unused unreachable
   token rows (initialized so logits stay masked/ignored at zero serving cost).
4. **GQA ratio $g = n_h / n_{\text{kv}} \in \{4, 8, 16\}$ with $n_{\text{kv}} \ge TP$:**
   Ensure $n_{\text{kv}}$ divides cleanly by maximum target `TP` (`n_kv = 8`
   supports `TP ∈ {1, 2, 4, 8}` with zero KV head replication!). If targeting
   `TP = 8` on small models, use **MLA** (`1` shared latent vector replicated
   cheaply while $n_h$ query heads shard `8`-way cleanly!).
5. **MoE routed token-per-expert tile floor (`>= 64` or `128` tokens/expert):**
   Grouped MoE GEMMs stall if average tokens routed per local expert
   $\bar{m}_{\text{exp}} = \frac{B_{\text{EP}} \cdot T \cdot K}{E}$ falls below
   the Tensor Core `M = 64` / `128` tile height! Size global batch × `EP` group
   so $\bar{m}_{\text{exp}} \ge 128$ during pretraining!

## 3. Target-specific co-design insights (Blackwell, TPU v6e, Apple Metal 4)

- **Blackwell (`B200` / `RTX PRO 6000 sm_120a`):**
  - Dedicated **Tensor Memory (`TMEM`, `256 KB/SM`)** decouples accumulator
    registers from `TCGen05` MMA execution, allowing larger `128×256` persistent
    tiles and fused epilogue dequantization/quantization without register pressure.
  - Design pretraining checkpoints natively for **`NVFP4` (`1×16` `E4M3` micro-scales)**
    with `16`-wide Hadamard friendliness ([chapter 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)).
- **Cloud TPU `v5p` / `v6e` (PJRT / XLA / Pallas):**
  - Notice `v6e`'s high ridge point (**`574 FLOP/B`** — nearly `2x` H100's!):
    memory-bound elementwise ops (un-fused norms, soft-caps, small activations)
    hurt `v6e` twice as badly unless fused via **Pallas** VMEM kernels!
  - `v6e` has `32 GB` HBM per chip joined in high-bandwidth **2D `16×16` ICI
    torus slices (`256` chips)**: co-design layer count $L$ and `d_ff` for clean
    2D `FSDP × Tensor` ICI ring overlap (`TP = 4` or `8` along torus rows,
    `FSDP` along torus columns).
- **Apple Silicon `M4/M5 Max` & Ultra (Local Edge / Desktop Targets):**
  - Unified LPDDR5X (`128–512 GB` at `546–819 GB/s`) has **huge capacity** relative
    to compute (`~130 FLOP/B` ridge): **fine-grained sparse MoE** (e.g. `35B`
    total / `3B` active, or looped MoE like Inkling 2 Mini in
    [chapter 269](ch269-inkling-2-mini-on-metal.md)) is the ultimate Apple
    Silicon architecture — `35B`-class knowledge sits completely resident in
    unified RAM while each token reads and computes only `3B` weights (`~1.7 GB`
    in 4-bit `PQ4A` → **`> 250 tok/s` local decode on a laptop**)!

```jai
SiliconAlignmentAudit :: struct {
    d_model:          u32;
    d_head:           u16;    // must be 64, 128, or 256
    d_ff:             u32;    // must be multiple of 256 * max_tp
    vocab_padded:     u32;    // must be multiple of 128 * max_tp
    n_heads:          u16;
    n_kv_heads:       u16;    // must be divisible by max_tp (unless MLA)
    max_tp:           u8;
    tpu_mxu_256_ok:   bool;
    nvfp4_tile16_ok:  bool;
}

audit_silicon_shapes :: (cfg: SiliconAlignmentAudit) -> bool {
    tp := u32(cfg.max_tp);
    if cfg.d_head != 64 && cfg.d_head != 128 && cfg.d_head != 256 { return false; }
    if (cfg.d_model % (256 * tp)) != 0 { return false; }
    if (cfg.d_ff    % (256 * tp)) != 0 { return false; }
    if (cfg.vocab_padded % (128 * tp)) != 0 { return false; }
    if (u32(cfg.n_kv_heads) % tp) != 0 { return false; }
    return true;
}
```

## 4. SM wave-quantization tail cliffs & exact Tensor-Parallel overlap floor

Aligning matrix dimensions to multiples of `256` solves *tile-internal* waste,
but two higher-level silicon cliffs routinely ambush otherwise well-aligned models:

### Cliff 1: GPU SM Wave Quantization (`132` SMs on H100, `148` SMs on B200!)
Notice that GPU Streaming Multiprocessor counts are **almost never powers of two**
(because silicon dies disable `4–12` SMs for manufacturing yield!): `A100 = 108 SMs`,
`H100 SXM = 132 SMs`, `B200 = 148 SMs`.

Suppose a GEMM launches $G = \lceil M / B_M \rceil \times \lceil N / B_N \rceil$
thread-block CTAs across $S$ SMs (`S = 132`):
- If $G = 132$, **all 132 SMs finish in `1` wave** (`100.0%` SM occupancy!).
- If $G = 133$ (`just 1 extra tile!`), wave `1` runs `132` tiles in parallel, and
  **wave `2` runs `1` lone CTA on `1` SM while `131` SMs (`99.2%` of the GPU!!)
  sit completely idle** — slashing effective TFLOPS by **`49.6%` (`~2x` slower!)**!
- **Cure — Persistent Stream-K / Tile-Swizzled Kernels:** Never rely on naive 2D
  grid-per-output-tile scheduling when $G \notin k \cdot S$! Launch a **Persistent
  Grid of exactly $S$ CTAs (`1` persistent CTA per physical SM)** and partition
  the total $G \times K_{\text{iters}}$ MAC work-units evenly across all $S$ SMs
  (**Stream-K** decomposition), eliminating wave-quantization cliffs completely
  across all batch sizes and vocabulary dimensions!

### Cliff 2: Over-Sharding Tensor Parallelism (`TP` Compute-Communication Overlap Floor)
During a `TP`-sharded column-parallel GEMM (`[B·T, d] × [d, d_out / TP]`),
pipelined `Async-TP` overlaps the intra-node NVLink `AllGather` of input
activations (`b_act · B · T · d` bytes, $b_{\text{act}} = 1$ for FP8, `2` for BF16)
with the local GEMM (`2 · B · T · d · (d_out / TP)` FLOPs). Notice that `B · T`
**cancels out completely**, imposing a strict **minimum per-rank output column
width**:

$$\frac{2 B T d (d_{\text{out}} / TP)}{\text{MFU} \cdot \text{PeakFLOPS}} \ge \frac{b_{\text{act}} B T d}{\text{BW}_{\text{NVLink}}} \iff \frac{d_{\text{out}}}{TP} \ge \frac{b_{\text{act}} \cdot \text{MFU} \cdot \text{PeakFLOPS}}{2 \cdot \text{BW}_{\text{NVLink}}}$$

On **H100** (`FP8 Peak = 1,979 TFLOPS` @ `60%` kernel util, `NVLink4 = 450 GB/s`
unidirectional, $b_{\text{act}} = 1\text{ B}$ FP8):

$$\frac{d_{\text{out}}}{TP} \ge \frac{1 \times 1,187 \times 10^{12}}{2 \times 450 \times 10^9} \approx \mathbf{1,319\text{ columns/GPU}}$$

**Concrete design rule:** If a model has $d = 4,096$, setting `TP = 8` shrinks
local column width to $4096 / 8 = 512 < 1,319$ — **mathematically impossible to
hide NVLink `AllGather` behind GEMM compute (`> 2.5x` communication-bound!!)**!
Always keep `TP = 1` or `2` (`TP = 4` max at $d \ge 6,144$, `TP = 8` strictly for
giant $d \ge 12,288$ dense layers!) and scale out via `FSDP2 + DualPipe + EP` instead!

## Acceptance checks and independent evidence

- **Shape admission gate:** `audit_silicon_shapes` rejects unaligned dimensions
  (`V = 128,005`, `d_h = 96`, `d_ff = 11,008` at `TP = 8` on `256×256` MXU) and
  passes aligned production shapes (`V = 129,024`, `d_h = 128`, `d_ff = 22,528`).
- **Stream-K wave-cliff elimination:** On a `133`-tile GEMM over `132` Hopper SMs,
  Stream-K persistent decomposition recovers `>= 90%` of `132`-tile throughput
  (vs. `~51%` under static 1-CTA-per-tile grid launch).
- **Padding speedup benchmark:** Padding an unaligned `[8192, 128005]` FP8/BF16
  LM-head GEMM to `[8192, 128256]` increases measured TFLOPS by `>= 15%` while
  keeping masked output cross-entropy bit-identical.
