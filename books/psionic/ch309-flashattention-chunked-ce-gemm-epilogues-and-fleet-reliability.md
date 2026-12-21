# 309. FlashAttention-3/4, chunked cross-entropy, GEMM epilogues and fleet reliability

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 41](ch041-attention-in-tiles.md),
> [chapter 122](ch122-a-checkpoint-holds-the-whole-experiment.md),
> [chapter 272](ch272-bounded-training-windows-and-diloco.md), and
> [chapter 293](ch293-five-dimensional-parallelism-and-training-kernels.md)
> into exact online-softmax forward/backward tiling for FlashAttention-3/4,
> chunked fused linear cross-entropy derivations, selective activation
> checkpointing optimization, Triton/CUTLASS epilogue fusion, NCCL collective
> tuning, `< 2s` host-DRAM async checkpointing, straggler histograms,
> deterministic matmul Silent Data Corruption (SDC) canaries, and DiLoCo
> multi-site WAN islands. No live multi-thousand-GPU cluster run is qualified
> here.

Even with an optimal 5D parallelism layout ([chapter 308](ch308-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md)),
two low-level realities decide whether a pretraining run achieves `55%` MFU or
limps along at `20%` MFU: **memory-bandwidth kernel fusion** on each GPU and
**automated fault/SDC recovery** across the fleet.

## 1. FlashAttention-3 / 4: exact online softmax and warp-group ping-pong

Materializing the $T \times T$ attention score matrix $S = Q K^\top / \sqrt{d_h}$
and probabilities $P = \text{softmax}(S)$ in HBM costs $O(T^2)$ HBM bandwidth —
completely saturating memory buses at $T \ge 4{,}096$. **FlashAttention** keeps
$S$ and $P$ strictly in on-chip SRAM (`~228 KB/SM` on Hopper/Blackwell) via
**online softmax** tiling over $B_r \times B_c$ blocks (e.g. `128 × 128`):

1. **Forward online rescaling (per $Q$-tile $i$, looping over $K, V$-tiles $j$):**
   Maintain running row-wise max $m_i$, running denominator $\ell_i$, and
   unnormalized output accumulator $\tilde{O}_i$:
   $$m_i^{\text{new}} = \max(m_i, \operatorname{rowmax}(S_{ij})), \qquad \alpha = e^{m_i - m_i^{\text{new}}}, \qquad \tilde{P}_{ij} = e^{S_{ij} - m_i^{\text{new}}}$$
   $$\ell_i \leftarrow \alpha \ell_i + \operatorname{rowsum}(\tilde{P}_{ij}), \qquad \tilde{O}_i \leftarrow \operatorname{diag}(\alpha)\,\tilde{O}_i + \tilde{P}_{ij} V_j$$
   At the end of the $j$-loop, normalize once $O_i = \operatorname{diag}(\ell_i)^{-1} \tilde{O}_i$
   and store **only** $O_i$ plus the tiny scalar log-sum-exp vector
   $L_i = m_i + \log \ell_i$ (`O(T)` bytes total!).
2. **Backward pass (zero $T \times T$ HBM storage):**
   Precompute row-wise scalar $D_i = \operatorname{rowsum}(dO_i \odot O_i)$.
   Recompute $P_{ij} = \exp(Q_i K_j^\top / \sqrt{d_h} - L_i)$ in SRAM directly
   from saved $L_i$, then compute $dV_j += P_{ij}^\top dO_i$,
   $dP_{ij} = dO_i V_j^\top$, $dS_{ij} = P_{ij} \odot (dP_{ij} - D_i)$,
   $dQ_i += dS_{ij} K_j / \sqrt{d_h}$, and $dK_j += dS_{ij}^\top Q_i / \sqrt{d_h}$.
3. **Hopper/Blackwell FlashAttention-3 / 4 hardware specialization:**
   - **Producer/consumer warp groups:** Dedicate 1 warp group solely to TMA
     asynchronous global→shared memory tile loads while 2 consumer warp groups
     run `WGMMA` / `TCGen05` Tensor Core matmuls.
   - **Ping-pong softmax/GEMM overlap:** Special Function Unit (`MUFU.EX2`)
     exponentials run on warp group 1 *simultaneously* while warp group 2 holds
     the Tensor Core pipeline, hiding softmax latency almost completely!
   - **FP8 incoherent processing:** Apply cheap block-diagonal Hadamard rotation
     to $Q, K$ before FP8 attention GEMMs to cut FP8 attention quantization error
     by `~2.6x`.

## 2. Chunked fused linear cross-entropy (eliminating the `[B, T, V]` wall)

At $V = 128{,}000$–$256{,}000$ ([chapter 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md)),
`B * T = 32,768` tokens × `V = 256,000` × `4 B` (FP32 logits) = **`33.5 GiB`
for ONE tensor** (plus another `33.5 GiB` for `dLogits` = `67 GiB` wasted!).

**Exact chunked fused linear CE algorithm (Liger / Cut Cross-Entropy):**
Partition the $N = B \cdot T$ token hidden states $H \in \mathbb{R}^{N \times d}$
into tiny chunks $H_c \in \mathbb{R}^{C \times d}$ ($C = 1{,}024$ tokens;
logits $Z_c = H_c W_{\text{out}}^\top$ occupy only `1.0 GiB`, or tile over $V$
too in SRAM so HBM allocation is literally **zero**!):
- **Forward + fused backward per chunk $c$:**
  1. Compute $Z_c = H_c W_{\text{out}}^\top$ and exact FP32 log-sum-exp
     $\text{lse}_c = \log \sum_v e^{Z_{c,v}}$ plus loss
     $\mathcal{L}_c = \frac{1}{N}\sum_{t \in c} (\text{lse}_{c,t} - Z_{c,t,y_t})$
     (optionally adding z-loss $\lambda_z \text{lse}_{c,t}^2$ and tanh soft-cap
     right inside the fused kernel!).
  2. Immediately form $dZ_{c,t,v} = \frac{1}{N}\left(\text{softmax}(Z_{c,t})_v - \mathbf{1}[v = y_t]\right)$
     **in place** inside the tiny chunk buffer!
  3. Compute $dH_c = dZ_c W_{\text{out}}$ and accumulate $dW_{\text{out}} += dZ_c^\top H_c$,
     then discard $Z_c$ and $dZ_c$ immediately!

**Payoff:** Identical FP32 math (`0` approximation!) while slashing peak
training HBM by `20–60 GiB` and increasing step throughput by `10%–20%` via
reduced HBM traffic!

## 3. Selective activation checkpointing and GEMM epilogue fusion

- **Selective Activation Checkpointing (SAC):** Instead of full layer
  checkpointing (which recomputes every heavy GEMM in backward — costing a
  full `+33%` extra FLOPs!), sort ops by `bytes_saved / recompute_flops`.
  **Recompute** cheap memory-bound ops (`RMSNorm`, `SiLU`, SwiGLU elementwise
  multiply, RoPE, softmax/dropout, FP8 casts); **save** compute-heavy GEMM
  outputs (`QKV`, `W_O`, `W_1/W_3`, `W_2`, FlashAttention $O, L$). Result:
  `~70%` of full checkpointing's HBM reduction for only `~7%–9%` extra FLOPs!
- **Triton / CUTLASS GEMM epilogue fusion:** Fuse post-GEMM residual add,
  `RMSNorm`, `SwiGLU`, online `1×128` `amax` reduction, FP8/FP4 quantization,
  and Philox stochastic rounding directly into the GEMM register epilogue so
  intermediate activations never leave SRAM!
- **NCCL topology tuning:** Enable NVLS (NVLink SHARP in-network multicast
  reduction on NVSwitch), tune `NCCL_MIN_NCHANNELS` / `NCCL_BUFFSIZE` per
  message size (tree for small latency-bound `AllReduce`, ring for large
  bandwidth-bound `ReduceScatter`), and bind collectives to high-priority CUDA
  streams overlapped with compute.

## 4. Fleet reliability: async checkpoints, stragglers, SDC canaries and DiLoCo

At `1,000+` GPUs, hardware faults are routine operations, not rare incidents:

1. **Non-blocking `< 2s` host-DRAM async checkpointing:** Copy sharded GPU
   weights, optimizer moments, RNG states, and data-loader byte cursors into
   pinned host DDR5 via DMA (`~1–2 s` over PCIe Gen5 at `50 GB/s`), resume GPU
   step `t + 1` immediately, and let background host threads compress and stream
   versioned shards (`step_N.tmp → atomic manifest rename`) to object storage.
2. **Automated straggler isolation:** Log per-rank compute time *before* every
   synchronization barrier. If any GPU's rolling median exceeds `1.15x` cluster
   median (thermal throttle, PCIe link downgrade, bad fan) for `3` consecutive
   windows, drain at the next async checkpoint, cordon the node, and substitute
   a hot spare elastically.
3. **Deterministic matmul Silent Data Corruption (SDC) canaries:**
   Faulty tensor cores or HBM bits occasionally corrupt floating-point bits
   *without* triggering ECC interrupts! Every `N = 250` steps (during async
   checkpoint commit, costing `< 50 ms`), run a deterministic fixed-seed BF16 +
   FP8 GEMM stress canary (`4096×4096`, `K = 8192`) on every GPU and compare
   its exact SHA-256 output digest across all identical-architecture GPUs in the
   fleet. Any GPU whose digest differs from the fleet majority is **instantly
   quarantined** before its corrupted gradients can enter an `AllReduce`!
4. **Heterogeneous multi-site clusters via DiLoCo:** When pooling GPUs across
   multiple data centers (or mixed Hopper/Blackwell islands), run tightly
   coupled 5D parallelism inside each island and connect islands via
   **DiLoCo** ([chapter 272](ch272-bounded-training-windows-and-diloco.md))
   outer Nesterov sync every $H = 50$–$500$ inner steps with FP8/Top-K
   pseudo-gradient compression — cutting WAN bandwidth by `200x+`!

```jai
SdcCanaryReceipt :: struct {
    step:              u64;
    rank_id:           u32;
    gpu_uuid_hash:     u64;
    bf16_gemm_sha256:  [32]u8;
    fp8_gemm_sha256:   [32]u8;
    matches_quorum:    bool;
    step_compute_ms:   f32;
    straggler_flagged: bool;
}
```

## Acceptance checks and independent evidence

- **FlashAttention-3 online softmax parity:** Tiled `B_r=128, B_c=128` forward
  and backward outputs (`O, L, dQ, dK, dV`) match explicit binary64 attention
  within `1e-5` (FP32) / `1e-2` (BF16) across causal and varlen packed masks.
- **Chunked linear CE exactness & memory proof:** Matches full materialized
  `[B, T, V]` FP32 CE loss, z-loss, and `(dH, dW_out)` within `1e-6` while
  cutting peak logit HBM by `>= 95%`.
- **SDC canary & async checkpoint recovery:** Flipping 1 bit in a simulated
  GPU's GEMM output triggers immediate quorum mismatch and quarantine; killing
  the training process mid-upload leaves the previous committed manifest intact
  and resumes bit-identically from the last atomic checkpoint.
