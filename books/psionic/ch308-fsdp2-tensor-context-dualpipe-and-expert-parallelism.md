# 308. FSDP2, Tensor, Context, DualPipe and Expert Parallelism

> **Status: unimplemented — design draft.** This chapter deepens
> [chapters 132–135](ch135-fully-sharded-training.md) and
> [chapter 293](ch293-five-dimensional-parallelism-and-training-kernels.md)
> into exact analytical HBM memory and collective-volume equations across all
> five parallelism dimensions — FSDP2/ZeRO, Megatron TP+SP, Pipeline
> Parallelism (1F1B, ZeroBubble $B+W$ split, DualPipe bidirectional overlap),
> Context Parallelism (Zigzag Ring Attention, DeepSpeed Ulysses, USP), and
> Expert Parallelism (DeepEP asymmetric-SM all-to-all + node-limited routing) —
> plus a concrete 5D cluster placement solver. No live 1,024-GPU cluster run is
> qualified here.

Training a `70B` dense or `671B` MoE model on `64` to `8,192` GPUs is a
**communication-hiding geometry problem**. A 2x error in parallelism placement
leaves 60% of your GPUs stalled on InfiniBand `AllReduce` barriers. Every axis
below carries exact HBM and bandwidth formulas so cluster placement is solved
analytically before touching hardware.

## 1. Exact per-GPU HBM memory accounting (baseline before sharding)

For a dense model with $N$ parameters trained in BF16 weights/activations with
FP32 AdamW master weights and moments (`m, v`):
- **Static model state:** `2 B` (BF16 params) + `2 B` (BF16 grads) + `4 B`
  (FP32 master) + `8 B` (FP32 `m, v`) = **`16 N` bytes** (`1.12 TB` for `70B`!).
  *(With Philox BF16 SR master weights from [chapter 305](ch305-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)
  or Muon 1-moment state, static state drops to `10–12 N` bytes.)*
- **Activation memory (per layer, micro-batch $b$, seq len $T$, width $d$):**
  Without checkpointing, `~b T d (34 + 5 n_h T / d)` bytes per layer; with
  **selective activation checkpointing** ([chapter 309](ch309-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md)),
  drops to `~10–14 b T d` bytes per layer (`~1.5 GiB` per layer at `b=1, T=8192, d=8192`).

## 2. FSDP2 / ZeRO-3 and Megatron Tensor + Sequence Parallelism (TP + SP)

1. **FSDP2 (Per-Parameter DTensor ZeRO-3 / HSDP):**
   Shards all `16 N` bytes evenly across $DP$ ranks (`16 N / DP` per GPU!).
   Communication volume per step is `3 N` parameters (`AllGather` fwd `N` +
   `AllGather` bwd `N` + `ReduceScatter` grads `N`, i.e. `6 N` bytes in BF16).
   To hide `AllGather` behind compute on layer $\ell$, we require:
   $$\frac{2 N_\ell}{\text{BW}_{\text{DP}}} \le \frac{6 b T N_\ell}{\text{FLOPS}_{\text{eff}}} \iff b T \ge \frac{\text{FLOPS}_{\text{eff}}}{3\, \text{BW}_{\text{DP}}}$$
   On H100 (`~500 TFLOPS` eff., `50 GB/s` IB), hiding ZeRO-3 over IB needs
   $b T \ge 3{,}333$ tokens per GPU per micro-batch! When IB is slower, switch to
   **HSDP (Hybrid Sharded Data Parallel)**: shard across `8` intra-node NVLink
   GPUs (`900 GB/s`), replicate across nodes via single gradient `AllReduce`!
2. **Megatron Tensor Parallelism (TP) + Sequence Parallelism (SP):**
   Splits attention heads and SwiGLU FFN columns (`ColumnParallel` → `RowParallel`)
   across $TP$ GPUs, requiring **2 `AllReduce`s per layer** (`4` total in fwd+bwd)
   of size $2 b T d$ bytes each. Adding **Sequence Parallelism (SP)** shards
   LayerNorm/RMSNorm, residual adds, and dropout along $T$, replacing each
   `AllReduce` with exact-volume `AllGather` + `ReduceScatter` while cutting
   activation memory by $TP\times$!
   **Hard hardware rule:** Because TP sits on the critical path of *every single
   layer*, keep **$TP \le 8$ strictly inside one NVLink domain** — never cross
   InfiniBand with TP!

## 3. Pipeline Parallelism: 1F1B, ZeroBubble ($B+W$ split) and DualPipe

Pipeline Parallelism partitions $L$ layers across $P$ stages (communication is
tiny point-to-point activation transfers `2 b T d` strictly at stage boundaries —
ideal for slow inter-node links!). Its enemy is the **pipeline bubble**:

| Schedule | Bubble Fraction ($M$ micro-batches, $P$ stages) | Peak Activation Memory | Key Trick |
| :--- | :---: | :---: | :--- |
| GPipe | $(P - 1) / (M + P - 1)$ | $M$ micro-batches | All forward first, then all backward |
| **1F1B** | $(P - 1) / (M + P - 1)$ | $P$ micro-batches | Interleave 1 fwd + 1 bwd in steady state |
| **Interleaved 1F1B ($v$ chunks)** | $(P - 1) / (v M + P - 1)$ | $P$ (slightly higher) | Assign $v$ non-contiguous chunks/GPU (`v×` more P2P) |
| **ZeroBubble (ZB-H1/H2)** | **`≈ 0%`** (when $M \ge 2P$) | $P$ to $2P$ | Split backward into input-grad $B$ + weight-grad $W$; slide $W$ into bubbles! |
| **DualPipe (Bidirectional)** | **`(P/2 - 1) / (2M + P/2 - 1)`** | $P + 1$ | Run two opposite-direction pipelines simultaneously to **overlap EP `AllToAll` 100% with GEMMs**! |

**Why ZeroBubble works:** Every linear layer backward computes two independent
GEMMs: $dX = dY W$ ($B$, strictly needed by the upstream pipeline stage *now*)
and $dW = X^\top dY$ ($W$, needed *only* before the final optimizer step!).
Scheduling $B$ immediately unblocks upstream stages while queuing $W$ to fill
every idle tail bubble to **near-zero waste**!

**Why DualPipe dominates huge MoE runs:** In MoE, every layer has a heavy
`AllToAll` Expert-Parallel communication phase (`dispatch` + `combine`). By
pairing one forward chunk from the left pipeline with one backward chunk from
the right pipeline inside the same time slot, GPU SMs execute backward/forward
GEMMs while the NIC/NVLink runs the partner chunk's `AllToAll` — hiding
communication almost completely!

## 4. Context Parallelism: Zigzag Ring Attention, Ulysses and USP

At $T = 128\text{k}$–$1\text{M}$ tokens, even `b = 1` activations overflow HBM.
Context Parallelism shards sequence length $T$ across $CP$ GPUs:

1. **Zigzag Ring Attention:** Naive contiguous sharding (`rank 0` gets tokens
   `0..T/CP`, `rank CP-1` gets the tail) suffers massive causal load imbalance:
   the last rank attends to $CP\times$ more keys than rank `0`! **Zigzag
   sharding** splits the sequence into `2 · CP` chunks and gives rank $r$
   **paired symmetric chunks** `(r, 2·CP - 1 - r)` so every rank computes the
   **exact same causal triangle FLOPs** (`0%` imbalance!) while streaming remote
   `(K, V)` blocks around a P2P ring overlapped with FlashAttention tiles.
2. **DeepSpeed Ulysses:** Runs a single `AllToAll` transposing
   `[b, T/CP, n_h, d_h] → [b, T, n_h/CP, d_h]`, executes local full-length
   FlashAttention with zero ring steps, then `AllToAll`s back. Communication
   volume is `4 b T d / CP` (independent of $CP$!), winning whenever
   $CP \le n_{\text{kv}}$; beyond $n_{\text{kv}}$, compose **USP (Unified
   Sequence Parallelism)** with Ulysses intra-node and Zigzag Ring inter-node!

## 5. Expert Parallelism (EP) and the 5D cluster placement solver

In sparse MoE ([chapter 302](ch302-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)),
Expert Parallelism places $E / EP$ distinct experts on each GPU. Every MoE
layer executes:
1. `AllToAll` **dispatch** (sending top-$K$ routed tokens in FP8/BF16 to expert
   owners),
2. Local **grouped GEMM** across assigned experts,
3. `AllToAll` **combine** (returning weighted outputs to original token owners).

With **node-limited top-$M$ routing** ($M = 4$) and **asymmetric SM kernels
(DeepEP)** — dedicating e.g. `20` SMs to RDMA/NVLink IBGDA async dispatch/combine
while `112` SMs run grouped FP8 GEMMs — `EP = 32` or `64` scales across InfiniBand
with near-zero exposed communication!

```jai
ParallelismPlan5D :: struct {
    world_size:       u32;   // DP * TP * PP * CP * EP_orth
    dp:               u16;
    tp:               u8;    // constrained <= gpus_per_node (e.g. 8)
    pp:               u16;
    cp:               u16;   // Ulysses intra-node * Ring inter-node
    ep:               u16;   // overlaps DP axis for MoE expert weights
    micro_batch_size: u16;
    grad_accum_steps: u16;
    use_dualpipe:     bool;
    est_hbm_gib:      f32;
    est_mfu_pct:      f32;
}
```

## 6. Two worked production cluster placements (`70B` Dense & `671B` MoE)

### Case A — `70B` Dense (`80L, d=8192, GQA-8, T=8192`) on `256 × H100 80GB` (`32` nodes × `8` NVLink GPUs)
- **Static state (`16 N`):** `1,120 GB` total.
- **Bad placement (`TP = 8, PP = 1, FSDP = 32` across IB):** `TP = 8` eats intra-node
  NVLink on every layer while `FSDP = 32` streams `420 GB` per step over
  inter-node IB — workable only at large micro-batch accumulation.
- **Clean 3D/HSDP placement (`TP = 4` intra-node, `PP = 4` ZeroBubble across
  nodes, `DP/ZeRO-1 = 16`, `b = 1`, `M = 32` micro-batches, global batch `4.2M` tok):**
  - Model params per stage (`70B / 16` = `4.38B`): `8.75 GB` BF16 weights +
    `8.75 GB` grads + `(12 × 4.38B / 16) = 3.28 GB` ZeRO-1 sharded FP32 master/moments
    = **`20.8 GB` static HBM/GPU**.
  - Activations (`20` layers/stage, `TP+SP = 4`, SAC `~12 b T d / TP` = `0.20 GB/layer`,
    `P = 4` in-flight 1F1B micro-batches): `4 × 20 × 0.20 GB` = **`16.0 GB` activation HBM/GPU**.
  - **Total peak HBM:** **`~39 GB / 80 GB`** (plenty of headroom for chunked CE & NCCL buffers; `ZeroBubble` keeps pipeline waste `< 3%`, sustaining **`52%–56%` MFU**!).

### Case B — `671B` MoE (`37B` active, `61L`, MLA `d_c=512`, `256` routed + `1` shared, `top-8`) on `2,048 × H800/H100`
- **Placement (`TP = 1`, `PP = 16` DualPipe, `EP = 64` across 8 nodes w/ `M = 4` node-limited routing, `DP = 128` ZeRO-1):**
  - Why **`TP = 1`**?! Because MLA shrinks KV projections and fine-grained
    `EP = 64` already shards the massive MoE FFN (`256 / 64 = 4` experts/GPU!),
    eliminating intra-layer `TP` `AllReduce` stalls completely!
  - **DualPipe (`PP = 16`):** Overlaps `EP = 64` InfiniBand `AllToAll` dispatch/combine
    100% behind the opposite-direction micro-batch's attention + MLA GEMMs,
    cutting exposed communication to near zero!

## Acceptance checks and independent evidence

- **Analytical HBM & comm solver accuracy:** Predicted peak HBM and exposed
  communication ratio match empirical profiled memory (`torch`/`cuda` memory
  snapshots) within `±8%` across `8`-GPU and `64`-GPU configurations.
- **Zigzag Ring & Ulysses bit/tolerance parity:** Both CP modes match single-GPU
  causal FlashAttention forward and backward gradients within `1e-5` (FP32) /
  `1e-2` (BF16) with `< 2%` inter-rank FLOP skew.
- **ZeroBubble & 5D numerical equivalence:** Splitting backward into `B` and
  `W` on a 4-stage pipeline produces bit-identical accumulated `dW` gradients to
  standard 1F1B (`0.0` diff in FP32) while shrinking bubble fraction by `>= 60%`.
