# 293. Five-dimensional parallelism and fused training kernels

> **Status: unimplemented — design draft.** This chapter extends
> [chapters 132–135](ch135-fully-sharded-training.md) and
> [chapter 272](ch272-bounded-training-windows-and-diloco.md) to production
> multi-node pretraining systems: ZeRO-1/2/3 and FSDP2 sharding, Megatron
> Tensor and Sequence Parallelism (TP/SP), Pipeline Parallelism (1F1B,
> Interleaved, DualPipe, ZeroBubble), Context Parallelism (Ring Attention,
> DeepSpeed Ulysses), Expert Parallelism (EP) and fused all-to-all token
> dispatch, FlashAttention-3/4 kernels, chunked fused linear cross-entropy,
> selective activation checkpointing, async communication-computation overlap,
> Triton/CUTLASS GEMM epilogues, NCCL topology-aware collective tuning, elastic
> fault-tolerant async checkpointing, straggler/SDC detection, and
> heterogeneous cluster / DiLoCo scheduling. No live multi-node H100/B200
> training cluster run is qualified here.

When a model's weights, gradients, optimizer moments, and long-context
activations exceed one GPU's HBM (`80–192 GiB`), scaling cleanly across
`8` to `10,000+` accelerators requires mapping **five orthogonal parallelism
axes** onto the physical interconnect hierarchy (intra-node NVLink/NVSwitch
at `900–1,800 GB/s` vs. inter-node InfiniBand/RoCE at `50–100 GB/s` vs. WAN
Ethernet at `1–10 Gbps`) while overlapping collectives with fused device kernels.

## 1. The 5D parallelism grid and memory/communication budgets

| Axis | Shards what | Collective & frequency | Interconnect tier |
| :--- | :--- | :--- | :--- |
| **DP / ZeRO-1,2,3 / FSDP2** | Batch + (opt / grad / params) | `AllGather` (fwd+bwd) + `ReduceScatter` (bwd) | Inter-node IB/RoCE (or HSDP: shard intra-node, replicate inter-node) |
| **TP + SP (Megatron)** | Attention heads & MLP hidden width; LayerNorm/dropout along seq | `AllReduce` (or `AllGather`+`ReduceScatter` w/ SP) **every layer** | **Strictly intra-node NVLink** ($TP \le 8$) |
| **PP (1F1B / DualPipe / ZeroBubble)** | Contiguous layer stages across pipeline ranks | Point-to-point `Send`/`Recv` activations + grads | Inter-node IB/RoCE |
| **CP (Ring / Ulysses)** | Long sequence length $T$ (`32k`–`1M`) | Ring KV P2P overlap **or** `AllToAll` head-to-seq transpose | Intra-node NVLink or high-bisection IB |
| **EP (Expert Parallelism)** | MoE routed experts across ranks | `AllToAll` token dispatch + combine per MoE layer | NVLink (`EP <= 8`) or node-limited group routing over IB |

1. **ZeRO-1/2/3 & FSDP2:** Shard optimizer state (`ZeRO-1`: `4x` savings),
   gradients (`ZeRO-2`: `8x`), and parameters (`ZeRO-3`/`FSDP2`: linear in
   $DP$). **FSDP2** uses per-parameter `DTensor` views on contiguous shard
   buffers (zero flat-parameter view aliasing bugs), enabling exact
   layer-$(\ell+1)$ `AllGather` prefetching overlapped with layer-$\ell$ compute
   and layer-$(\ell-1)$ `ReduceScatter` gradient reduction.
2. **Pipeline Parallelism: 1F1B, ZeroBubble & DualPipe:**
   Standard GPipe wastes $(P - 1) / (M + P - 1)$ bubble time. **1F1B** caps
   in-flight activations at $P$ stages; **Interleaved 1F1B** assigns $v$
   virtual chunks per GPU to cut bubble by $v\times$. **ZeroBubble (ZB-H1/H2)**
   splits every backward pass into activation gradient $B$ (on the critical
   path for the upstream stage) and weight gradient $W$ (off the critical path,
   freely scheduled to fill pipeline bubbles to near `0%`). **DualPipe**
   (DeepSeek-V3) runs bidirectional pipelines from both ends simultaneously so
   forward/backward GEMMs completely hide `AllToAll` EP dispatch communication!
3. **Context Parallelism: Ring Attention vs. DeepSpeed Ulysses:**
   - **Ring Attention:** Splits $Q, K, V$ across $CP$ ranks along sequence
     length $T$; each rank streams remote $(K, V)$ blocks around a ring while
     computing FlashAttention tiles locally, with **zigzag load balancing**
     (pairing early + late causal chunks per rank so causal triangle work is
     equal across every GPU).
   - **DeepSpeed Ulysses:** Runs a single `AllToAll` transposing sequence-sharded
     tokens into head-sharded tensors (`T/CP × H → T × H/CP`), runs standard
     local FlashAttention over full length $T$, then `AllToAll`s back — lower
     communication volume at moderate $CP \le n_{\text{kv}}$, combinable with
     Ring Attention (`USP`: Unified Sequence Parallelism) for `1M`-token runs.
4. **Expert Parallelism (EP) & fused all-to-all dispatch:** Route tokens to
   expert-owning ranks via fused **DeepEP-style** NVLink/RDMA kernels using
   asymmetric SM allocation (dedicating a handful of SMs to async dispatch/combine
   while the remaining SMs execute grouped FP8/BF16 expert GEMMs), paired with
   node-limited top-$M$ routing so each token crosses at most `M` IB nodes.

## 2. Fused training kernels and memory-wall elimination

- **FlashAttention-3 / 4 (forward + backward):** Exploits Hopper/Blackwell
  TMA async tensor copies, warp-group specialization (producer warps prefetch
  tiles while consumer warps run WGMMA/TCGen05), ping-pong softmax/GEMM overlap,
  and FP8 block-wise incoherent processing — sustaining `75%–85%` of peak
  device FLOPs with strictly $O(T)$ HBM footprint (zero $T \times T$ materialization).
- **Chunked fused linear cross-entropy:** With $V = 128{,}000$–$256{,}000$,
  materializing the FP32 logit tensor $[B, T, V]$ consumes `32–64 GiB` of HBM
  in a single layer! **Chunked fused linear CE** slices the hidden states along
  $B \cdot T$ into tiny blocks (e.g. `1,024` tokens), computes logits, online
  log-sum-exp, cross-entropy loss, and `dH` / `dW_out` accumulation on the fly
  without ever allocating the full `[B, T, V]` buffer — slashing peak training
  memory by `> 20 GiB` with exact numerical equivalence.
- **Selective activation checkpointing (SAC):** Recompute cheap memory-bound
  ops (norms, activations, SwiGLU intermediates, softmax) while **saving**
  expensive compute-bound matmul outputs (attention projections, FlashAttention
  $O, L$), cutting activation HBM by `~70%` for only `~8%` extra FLOPs instead
  of full checkpointing's `33%` FLOP tax.
- **Custom Triton / CUTLASS GEMM epilogues & NCCL tuning:** Fuse bias,
  residual add, RMSNorm, SwiGLU, FP8/FP4 block-scale quantization, and
  stochastic rounding directly into GEMM epilogues to eliminate HBM round-trips;
  pin **NCCL** ring/tree algorithms, NVLS SHARP in-network reductions, and
  IB adaptive routing per topology, keeping collectives on dedicated high-priority
  CUDA streams overlapped with compute.

## 3. Fleet reliability: elastic checkpoints, stragglers, SDC and DiLoCo

On a 1,024-GPU run, mean time between hardware failures (NVLink drop, Xid
error, HBM ECC uncorrectable, NIC flap) is measured in **hours, not weeks**:

1. **Asynchronous non-blocking checkpointing:** Snapshot GPU tensors into
   pinned host DRAM in `< 2` seconds (blocking training only for the PCIe
   copy), then stream compressed shards to parallel object storage in the
   background; support elastic world-size restart via distributed shard
   re-mapping ([chapter 122](ch122-a-checkpoint-holds-the-whole-experiment.md)).
2. **Straggler & Silent Data Corruption (SDC) detection:**
   - Track per-rank kernel step-time histograms before `AllReduce` barriers to
     flag thermally throttled or degraded-clock GPUs automatically and cordon
     them out of the active elastic mesh.
   - **Silent Data Corruption (SDC):** Faulty ALUs occasionally flip bits
     without raising ECC errors, injecting silent NaNs or subtle gradient drift.
     Run lightweight periodic **checksum matmul canaries** (`A · B` on fixed
     random matrices compared against golden digest during checkpoint windows)
     and cross-replica gradient-norm outlier guards to isolate corrupt silicon
     before it poisons weeks of weights.
3. **Heterogeneous clusters & DiLoCo outer optimization:** When spanning
   multiple sites or mixed-generation accelerators over WAN links, wrap each
   tightly coupled island as one **DiLoCo** worker ([chapter 272](ch272-bounded-training-windows-and-diloco.md)),
   running $H = 50$–$500$ local inner steps before exchanging compressed pseudo-gradients
   via Nesterov outer updates — cutting inter-site traffic by `100x–500x` while
   preserving convergence quality.

## Acceptance checks and independent evidence

- **5D gradient bit/tolerance parity:** A 16-rank simulated/multi-GPU run
  combining `DP=2 × TP=2 × PP=2 × CP=2` (and `EP=2` on MoE) produces parameter
  updates matching a single-device reference step within `1e-5` (FP32) /
  `1e-2` (BF16), with zigzag CP rank imbalance `< 3%`.
- **Chunked linear CE memory & numerical proof:** Fused chunked linear CE
  matches explicit `[B, T, V]` FP32 cross-entropy forward loss and `(dH, dW)`
  gradients within `1e-6` while keeping peak logit allocation `< 1%` of full
  materialization.
- **Elastic failover & SDC canary:** Killing 1 worker mid-epoch triggers clean
  elastic world-size shrink and bit-exact data-cursor resume from the last
  async checkpoint; injecting a 1-bit flip into a canary matrix trips the SDC
  detector on the very next check window with `0` false positives on healthy
  devices.
