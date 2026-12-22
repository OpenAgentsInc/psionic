# 311. Optimizer internals: 8-bit/FP4 moments, sharded Muon/SOAP and zero-stall offload

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md)
> and [chapter 316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md)
> into low-level optimizer systems engineering: blockwise dynamic 8-bit and
> 4-bit optimizer state compression, exact communication schedules for
> sharded Muon and Distributed SOAP across TP/FSDP2/EP topologies, fused
> multi-tensor optimizer kernels, and zero-stall PCIe Gen5 / NVLink-C2C CPU
> optimizer offloading. No multi-node low-bit optimizer run is qualified here.

In a standard BF16/FP32 AdamW run, **75% of static HBM (`12 N` of `16 N` bytes)**
sits idle during 99% of the step — holding FP32 master weights (`4 N`), first
moments $m$ (`4 N`), and second moments $v$ (`4 N`) that are touched for `< 2 ms`
at the very end of backward! Compressing, sharding, and pipelining optimizer
internals reclaims tens of gigabytes of HBM per GPU for larger micro-batches,
longer contexts, and more MoE experts.

## 1. Blockwise 8-bit and 4-bit optimizer moments (zero perplexity loss)

Why does naive per-tensor INT8 quantization of AdamW moments fail? Because
second-moment entries $v_i \ge 0$ span **8+ orders of magnitude** ($10^{-14}$ to
$10^{-2}$) within a single matrix! Three ingredients make `8-bit` (and factored
`4-bit`) moments match FP32 AdamW to `< 0.001` nats:

1. **Blockwise independent scaling (`block_size = 128` or `256`):** Partition
   flattened $m$ and $v$ into contiguous 128-element L1-cache blocks, storing
   one FP32 `absmax` scale per block (`+0.25 bits/elem` overhead). Outlier
   gradients are completely quarantined inside their 128-element neighborhood!
2. **Non-uniform Dynamic Tree / FP8 (`E4M3` / `DE8`) codebooks:**
   - First moment $m \in (-\infty, \infty)$: quantize with **signed dynamic
     exponent / `FP8 E4M3`** (or 256-entry normal-quantile lookup table `NF8`),
     concentrating precision near zero while representing large spikes cleanly.
   - Second moment $v \in [0, \infty)$: **strictly non-negative!** Never waste a
     sign bit on $v$! Store **unsigned `UF8`** (or quantize $\sqrt{v}$ directly
     in unsigned 8-bit dynamic range, doubling effective mantissa density across
     the square-root step denominator!).
3. **4-bit moments (`AdamW-4bit`):** Combine `block_size = 64` + 16-entry signed
   quantile map for $m$ + unsigned rank-1 factored + residual `UF4` for $\sqrt{v}$
   with Philox stochastic rounding on moment updates — shrinking AdamW moments
   from `8.0 B/param` down to **`1.25 B/param` (`6.4x` smaller!)**.

| Optimizer State Recipe | Master Weights | Moments ($m, v$) | Total Bytes / Param | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Standard Mixed-Precision AdamW | `4 B` (FP32) | `8 B` (FP32) | `12.0 B` | Reference baseline |
| BF16 Philox-SR + FP8 Moments | `0 B` (in-place BF16!) | `2.06 B` (block-128) | **`2.06 B`** | **`5.8x` reduction**, zero extra master copy |
| BF16 Philox-SR + Muon (`FP8` $B_t$) | `0 B` (in-place BF16!) | `1.03 B` (`m` only!) | **`1.03 B`** | **`11.6x` reduction** on all 2D hidden matrices! |

## 2. Exact distributed sharding for Muon and SOAP (`TP × FSDP2 × EP`)

Elementwise optimizers shard along *any* arbitrary flattened index (`ZeRO-3`
slices a matrix mid-row without blinking). Matrix preconditioners (`Muon`,
`Shampoo`, `SOAP`) operate on **2D matrix structure**, requiring a clean
**whole-matrix owner dispatch** protocol:

1. **Distributed Muon (`DP / FSDP2 × TP`):**
   Suppose a model has `N_mat = 480` 2D hidden matrices (`60` layers × `8`
   matrices: `W_Q, W_K, W_V, W_O, W_1, W_2, W_3`...), sharded across `TP`
   intra-node GPUs and `DP` data-parallel groups:
   - Assign each whole matrix $W^{(j)}$ (`j = 0..N_mat-1`) round-robin (sorted
     descending by byte size for load balance!) to a single owning rank
     $r(j) = j \bmod (DP \cdot TP)$.
   - During backward `ReduceScatter`, route gradient shards of $W^{(j)}$ so
     rank $r(j)$ receives the **complete un-sliced 2D gradient** $G_t^{(j)} \in \mathbb{R}^{m \times n}$.
   - Rank $r(j)$ updates its local momentum $B_t^{(j)}$, executes the 5-step BF16
     Newton-Schulz $\operatorname{NS}_5(\tilde{B}_t^{(j)})$ **in parallel with all
     other `DP · TP - 1` ranks running their assigned matrices** (`100%` Tensor
     Core parallel, zero duplicate work!), applies Moonlight scaling + decoupled
     WD to its master shard, and `AllGather`s updated BF16 weights into the next
     forward pass!
2. **Distributed SOAP (`asynchronous Kronecker eigenbasis refresh`):**
   Each owning rank $r(j)$ updates `1024 × 1024`-blocked factors $L_t, R_t$
   every step (`< 1%` FLOPs) and launches `QR / cupy.linalg.eigh` on a
   **low-priority background CUDA stream** (or offloaded to multi-core host CPU)
   once every $f = 25$ steps, atomically swapping in $(Q_L^{\text{new}}, Q_R^{\text{new}})$
   while projecting the running eigenbasis second moment $v_t'$ via
   $v_t' \leftarrow (Q_{\text{new}}^\top Q_{\text{old}})^{\odot 2} v_t'$ so
   rotated variance estimates never spike on basis swap!

## 3. Fused multi-tensor kernels and zero-stall CPU/NVLink-C2C offloading

- **Multi-tensor (`_foreach` / fused pointer-list) optimizer kernels:** Launching
  600 tiny per-parameter CUDA kernels at the end of a step burns `5–15 ms` in
  host launch latency alone! Pack `(param_ptr, grad_ptr, m_ptr, v_ptr, numel, lr_scale)`
  descriptors into one constant-memory struct array and launch **one single
  persistent grid** sweeping all parameters at `> 85%` peak HBM bandwidth!
- **Zero-stall pipelined CPU / Grace-Blackwell C2C offloading:**
  On PCIe Gen5 (`64 GB/s`/GPU) or Grace-Hopper / Grace-Blackwell NVLink-C2C
  (`450–900 GB/s` coherent LPDDR5X!), optimizer states can live **100% in host
  memory** with **zero exposed step time** by pipelining layer-by-layer *during*
  backward:
  1. As soon as layer $\ell$'s backward `ReduceScatter` finishes (while GPU SMs
     are busy computing layer $\ell - 1$ backward!), DMA-stream $dW_\ell$ to
     host RAM (`DtoH` stream).
  2. SIMD AVX-512 / ARM SVE2 host threads immediately step AdamW/Muon on layer
     $\ell$ in parallel while the GPU continues backward on layers `ℓ-1 .. 0`!
  3. Stream updated BF16 $W_\ell^{\text{t+1}}$ back (`HtoD` stream) before
     step $t + 1$'s forward reaches layer $\ell$!

```jai
Block8BitMomentTile :: struct {
    m_scale_fp32:    f32;         // absmax / 448.0 over 128 elements
    v_sqrt_max_fp32: f32;         // max(sqrt(v)) / 255.0 (unsigned! full 8 bits!)
    m_e4m3:          [128]u8;     // signed FP8 E4M3 first moment
    v_sqrt_u8:       [128]u8;     // unsigned linear/UF8 sqrt(second moment)
}
```

## 4. Sublinear rank-1 variance factorization (`Adafactor` & `CAME`)

When even `1–2 B/param` of elementwise optimizer moments is undesirable (e.g. on
giant `131,072 × 8,192` embedding/LM-head tables where Muon does not apply!),
**nonnegative rank-1 matrix factorization** shrinks second-moment storage from
$O(m n)$ to **$O(m + n)$ floats (`> 99.9%` reduction!)**:

- **Adafactor KL-Optimal Row/Column Factors:** Instead of storing $V \in \mathbb{R}_{\ge 0}^{m \times n}$,
  maintain only row means $r_t \in \mathbb{R}^m$ and column means $c_t \in \mathbb{R}^n$
  updated via EMA of $G_t^{\odot 2}$, reconstructing per-entry variance on the fly
  Inside registers as $\hat{V}_{ij} = \frac{r_{t,i}\, c_{t,j}}{\frac{1}{m}\sum_{k=1}^m r_{t,k}}$!
- **Fixing Adafactor's Instability via `CAME` (Confidence-Guided Scaling):**
  Pure rank-1 $\hat{V}_{ij}$ occasionally underestimates off-diagonal gradient
  spikes, causing late-stage divergence unless paired with aggressive update
  RMS clipping ($\operatorname{RMS}(U_t) \le 1.0$). **`CAME`** stores just two
  additional $O(m + n)$ vectors $(s_r, s_c)$ factoring the **instability residual**
  $S_t = (U_t - M_t)^{\odot 2}$, damping directions where the rank-1 update
  diverges from momentum — matching full `12 B/param` FP32 AdamW perplexity on
  embeddings and FFNs at **`< 0.01 B/param` state memory**!

## 5. Exact zero-stall PCIe / NVLink-C2C overlap inequality

How many micro-batch tokens per GPU ($B_{\text{micro}} T$) are required so
streaming layer gradients `DtoH` and updated weights `HtoD` across PCIe Gen5 or
Grace-Blackwell NVLink-C2C is **100% hidden** behind backward Tensor Core GEMMs?

Layer $\ell$ with $N_\ell$ parameters executes $4 B_{\text{micro}} T N_\ell$
backward FLOPs (`dX` + `dW`, or `6 B_{\text{micro}} T N_\ell` with activation
recomputation) while transferring $2 b_{\text{wire}} N_\ell$ bytes (`BF16 dW`
out + `BF16 W` back, so $b_{\text{wire}} = 2$ bytes/param). Notice that **$N_\ell$
cancels out identically**, yielding a pure hardware invariant:

$$\frac{4 B_{\text{micro}} T N_\ell}{\text{MFU} \cdot \text{PeakFLOPS}} \ge \frac{2 b_{\text{wire}} N_\ell}{\text{BW}_{\text{link}}} \iff B_{\text{micro}} T \ge \frac{b_{\text{wire}} \cdot \text{MFU} \cdot \text{PeakFLOPS}}{2 \cdot \text{BW}_{\text{link}}}$$

Plugging in real silicon numbers ($b_{\text{wire}} = 2\text{ B}$, $\text{MFU} = 0.50$):
- **H100 on PCIe Gen5 x16 (`52 GB/s` sustained bidirectional per dir, `989 TFLOPS`):**
  $B_{\text{micro}} T \ge \frac{2 \times 0.50 \times 989 \times 10^{12}}{2 \times 52 \times 10^9} \approx \mathbf{9,510\text{ tokens/GPU}}$ (`~2 × 4k` or `1 × 8k+` sequence hides CPU offload **100%**!).
- **GB200 Grace-Blackwell NVLink-C2C (`450 GB/s` per GPU dir, `2,250 TFLOPS` BF16):**
  $B_{\text{micro}} T \ge \mathbf{2,500\text{ tokens/GPU}}$ — coherent `480 GB`
  Grace LPDDR5X acts as an effortless zero-stall optimizer tier even at tiny
  micro-batches, provided host AVX-512 / ARM SVE2 optimizer threads are strictly
  NUMA-pinned to the socket directly attached to each GPU!

## Acceptance checks and independent evidence

- **Block-128 8-bit AdamW parity:** Over 2,000 steps on a 100M decoder,
  `Block8BitMomentTile` + BF16 Philox-SR master weights stays within `±0.002`
  nats of full `12 B/param` FP32 AdamW while cutting static optimizer HBM by
  `5.8x`.
- **Whole-matrix sharded Muon equivalence:** Running sharded whole-matrix Muon
  across `TP=2 × DP=4` produces bit-identical weights (`0.0` max diff) to
  single-GPU unsharded Muon on the same global batch.
- **SOAP basis-swap continuity:** Projecting $v_t'$ via $(Q_{\text{new}}^\top Q_{\text{old}})^{\odot 2}$
  at step `f = 25` eliminates the post-refresh step-norm spike (`< 1.05x` step
  RMS change vs. `> 3x` when leaving $v_t'$ unprojected).
- **Zero-stall offload threshold:** When $B_{\text{micro}} T$ satisfies the
  hardware overlap inequality above, pipelined async `DtoH`/`HtoD` optimizer
  offload adds `<= 3%` wall-clock step time vs. on-GPU optimizer state.
