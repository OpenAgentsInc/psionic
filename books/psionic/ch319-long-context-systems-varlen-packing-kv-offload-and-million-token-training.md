# 319. Million-token training systems: varlen load balancing, activation offload and CP+PP

> **Status: unimplemented — design draft.** This chapter specifies the systems
> engineering required to pretrain and mid-train cleanly at `128k` to `2M`
> token sequence lengths: quadratic-cost-aware varlen micro-batch balancing
> across DP ranks, hierarchical Unified Sequence Parallelism (`USP`), selective
> host-DRAM activation offloading overlapped with backward tiles, and valid-token
> global denominator reduction. No live million-token multi-node training run is
> qualified here.

Extending sequence length $T$ from `8,192` to `1,048,576` (`128x` longer) breaks
standard pretraining infrastructure in three ways simultaneously:
1. **Severe DP stragglers from heterogeneous document lengths:** One rank gets a
   single `512k`-token book (`O(512k^2)` quadratic attention FLOPs!) while a
   sibling rank gets sixty-four packed `8k` articles (`64 × O(8k^2)` — **`64x`
   fewer attention FLOPs!**), leaving 63 GPUs completely idle at the `AllReduce`
   barrier!
2. **Activation HBM explosion:** Even `b = 1` at `T = 1M` produces `> 1 TB` of
   layer activations across depth.
3. **Gradient denominator skew:** Variable padding or loss-masked spans across
   ranks bias stochastic gradients if losses are averaged per rank instead of per
   global valid token!

## 1. Quadratic-FLOP-aware varlen load balancing across DP groups

In a mixed-length mid-training batch ([chapter 321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md))
where packed row $r$ holds $m_r$ documents of lengths $\ell_{r,1}, \dots, \ell_{r,m_r}$
($\sum_j \ell_{r,j} \le T$), linear FFN/projection FLOPs depend only on
$\sum_j \ell_{r,j} \approx T$ (equal across ranks), whereas **varlen causal
attention FLOPs** vary by up to $100\times$:

$$C_{\text{attn}}(r) = 2 L n_h d_h \sum_{j=1}^{m_r} \ell_{r,j}^2$$

**Exact two-level load-balancing scheduler (DistFlashAttn / Megatron-CP style):**
1. **Global macro-batch cost sorting:** Across all $DP$ packed sequences in the
   global step (`DP` rows total), compute each row's exact hardware cost weight
   $W(r) = \alpha_{\text{lin}} \sum_j \ell_{r,j} + \alpha_{\text{quad}} \sum_j \ell_{r,j}^2$
   (calibrated once per GPU SKU in microseconds!).
2. **Longest-Processing-Time (LPT) bin assignment across micro-batches & DP ranks:**
   When `grad_accum > 1`, partition documents across `(dp_rank, micro_step)`
   slots by greedily assigning each document (sorted descending by $\ell^2$) to
   the `(dp_rank)` with lowest cumulative total step cost $\sum_{m} W(r_{\text{dp}, m})$!
3. **Document-sharded Context Parallelism (Per-Doc Zigzag Splitting):**
   Even better: when a single row contains one `512k` document and another row
   contains thirty-two `16k` documents, **shard every individual document**
   across the $CP$ group using symmetric Zigzag chunks `(chunk c, chunk 2·CP - 1 - c)`!
   Now every rank inside the $CP$ group *and* across $DP$ groups executes
   near-identical causal attention tiles (`< 4%` straggler skew at `1M` context!).

## 2. Hierarchical Unified Sequence Parallelism (`USP = Ulysses × Ring`)

Neither DeepSpeed Ulysses nor Ring Attention alone scales cleanly to `CP = 64`
or `128` GPUs (`T = 1M–2M` tokens):
- **Pure Ulysses (`AllToAll` on heads)** hits a hard ceiling at $CP \le n_{\text{kv}}$
  (for `GQA-8`, $n_{\text{kv}} = 8$ — cannot exceed `8` GPUs without duplicating
  KV heads!).
- **Pure Ring Attention (`P2P` KV ring)** can scale to `CP = 128`, but `128`
  sequential P2P hops across multi-switch InfiniBand suffer latency jitter and
  shrinking per-rank tile sizes (`1M / 128 = 8k` tokens/rank becomes latency-bound).

**Unified Sequence Parallelism (`USP`, 2D `CP = CP_ulysses × CP_ring`):**
Map the 2D sequence mesh directly onto physical cluster topology:
- **Inner axis (`CP_ulysses = 8`, intra-node NVLink `900 GB/s`):** Transpose the
  `8` GQA KV heads across the 8 GPUs inside each node via blazing-fast NVLink
  `AllToAll`.
- **Outer axis (`CP_ring = 8` or `16`, inter-node InfiniBand):** Connect
  corresponding GPUs across `8–16` nodes (rail-optimized same-NIC index!) in a
  short `8`-hop Zigzag Ring!
- **Result:** Cleanly shards a `2,097,152`-token sequence across `64–128` GPUs
  (`16k–32k` tokens/GPU — ideal Tensor Core tile size!) with **zero KV-head
  duplication** and **8x fewer inter-node ring hops**!

## 3. Zero-overhead selective host-DRAM activation offloading

At `T = 1M` (`CP = 64` → `16,384` tokens/GPU, `d = 8192`), saving selective
activations across `80` layers still takes `~80 × 1.6 GiB = 128 GiB` — overflowing
80GB HBM! Rather than falling back to full layer recomputation (`+33%` FLOP tax),
**ping-pong stream activations to pinned host DDR5 DRAM**:

- **Forward pass:** As layer $\ell$ finishes computing its saved checkpoint
  boundary $x_\ell$ (`256 MiB` for `16k × 8192` BF16), launch an async `DtoH`
  copy on a dedicated PCIe/C2C stream (`256 MiB / 50 GB/s = 5.1 ms` on PCIe
  Gen5, `< 0.4 ms` on Grace-Blackwell NVLink-C2C!) while Tensor Cores execute
  layer $\ell + 1$ (`~35 ms` compute — **`7x` margin hiding the transfer
  100%!**). Keep only the final `2–3` layers resident on GPU HBM for the
  turnaround into backward.
- **Backward pass:** Prefetch $x_{\ell-1}$ (`HtoD` stream) while computing
  backward on layer $\ell$, freeing HBM slots in strict LIFO ring-buffer order!

```jai
MillionTokenStepPlan :: struct {
    seq_len_global:     u32;    // e.g. 1_048_576
    cp_ulysses:         u8;     // <= n_kv_heads, intra-node NVLink
    cp_ring:            u8;     // inter-node rail-aligned IB ring
    offload_layers:     u16;    // layers streamed asynchronously to pinned DDR5
    gpu_ring_slots:     u8;     // 3 double/triple-buffered HBM staging slots
    lpt_max_skew_bps:   u16;    // gate: max/mean DP step FLOP skew <= 10500 (5%)
}
```

## 4. Exact global valid-token gradient reduction (fixing variable-mask bias)

When different `DP` or `CP` ranks hold different numbers of valid (unmasked)
loss tokens $n_r$ (from FIM, tool-response masking, or tail padding), computing
$\bar{\mathcal{L}}_r = \frac{1}{n_r}\sum_{t} \ell_{r,t}$ per rank and averaging
gradients equally across $DP$ ranks computes:

$$\frac{1}{DP}\sum_{r=1}^{DP} \frac{1}{n_r}\sum_t \nabla \ell_{r,t} \;\ne\; \frac{1}{\sum_r n_r}\sum_{r=1}^{DP}\sum_t \nabla \ell_{r,t}$$

Ranks with few valid tokens get **artificially amplified gradients** (up to
`10x–50x` on heavily masked instruction/trajectory rows!), causing subtle
perplexity degradation and gradient spikes!

**Mandatory invariant:** Sum **unnormalized** token losses $S_r = \sum_t \ell_{r,t}$
locally, run one tiny `AllReduce(SUM)` on the 2-element scalar `[local_valid_tokens, ...]`
across `DP × CP` (`< 20 µs`), and scale every rank's backward seed by
$`DP / N_{\text{valid,global}}`$ so the standard `AllReduce(AVG)` produces the
**exact mathematical global token mean**!

## 5. Composing `CP × PP` (`Seq1F1B`) & FP8 Ring-KV collective compression

Combining Context Parallelism (`CP`) with Pipeline Parallelism (`PP = P` stages)
at `T = 1M` creates a nasty trap: standard `1F1B` keeps $P$ distinct `1M`-token
micro-batches live in activation memory at stage `0`, multiplying activation HBM
by $P$! Two co-designed systems primitives eliminate both the `PP` memory blowup
and inter-node `Ring Attention` network stalls:

1. **Sequence-Chunked Pipeline Parallelism (`Seq1F1B` / `TeraPipe`):**
   Exploit **strict causal triangularity**: token chunk $c_0 = [0 \dots 64\text{k})$
   at layer $\ell + 1$ depends *only* on $c_0$ from layer $\ell$ (`zero` dependence
   on future tokens $64\text{k} \dots 1\text{M}$!). Slice **one single `1M`
   sequence** into $C = 16$ causal `64k` token micro-chunks and pipeline those
   *chunks* across the $P$ stages (retaining KV cache chunks across the sequence
   sweep while freeing transient FFN/norm activations as soon as each `64k` chunk's
   backward tile completes!). Peak transient activation memory drops by **`C / P`**
   while cutting the pipeline warm-up bubble by $C\times$!
2. **FP8 (`E4M3` per-head block) Ring-KV Collective Compression + Overlap Bound:**
   In `USP` (`Ulysses × Ring`), the outer inter-node `Ring` hop ships local
   $(K_{\text{blk}}, V_{\text{blk}})$ across InfiniBand (`50 GB/s`/NIC on NDR400)
   while FlashAttention computes causal attention tiles of length $T_{\text{local}} = T / CP$:
   - Quantizing outbound $(K_{\text{blk}}, V_{\text{blk}})$ on the wire to **`FP8 E4M3`**
     with per-head `128`-token `FP32` scales cuts inter-node RDMA bytes **in half**
     while keeping online softmax accumulators $(m_i, \ell_i, O_i)$ in exact `FP32`
     (`< 0.001` nat difference vs. BF16 wire)!
   - Comparing per-hop attention compute $2 n_h d_h T_{\text{local}}^2$ against
     compressed `K+V` wire bytes $2 b_{\text{kv}} n_{\text{kv}} d_h T_{\text{local}}$
     ($b_{\text{kv}} = 1$ byte for FP8, `2` for BF16) cancels $d_h$ and yields the
     exact **Zero-Exposed Ring-Attention Sequence Floor**:

     $$T_{\text{local}} \ge \frac{b_{\text{kv}} \cdot \text{PeakFLOPS}_{\text{attn}}}{g \cdot \text{BW}_{\text{IB}}}, \qquad g = \frac{n_h}{n_{\text{kv}}} \text{ (GQA group size!)}$$

     Notice the huge architectural synergy with **`GQA-8` ($g = 8$) + `FP8` KV**:
     on H100 + NDR400 (`~500 TFLOPS` sustained FA3, `50 GB/s` IB), naive `MHA` in
     BF16 ($g = 1, b_{\text{kv}} = 2$) requires $T_{\text{local}} \ge 20,000$
     tokens/GPU to hide ring communication, whereas **`GQA-8` + `FP8` wire
     ($g = 8, b_{\text{kv}} = 1$) hides inter-node InfiniBand 100% down to just
     $T_{\text{local}} \ge 1,250$ tokens/GPU**!

## Acceptance checks and independent evidence

- **LPT quadratic balancer efficiency:** On a Zipf-distributed mix of `4k` to
  `256k` documents across `16` DP ranks, LPT + per-doc Zigzag splitting cuts
  max-to-mean per-rank step time from `> 3.2x` (random assignment) down to
  `<= 1.05x`.
- **`USP` (`Ulysses=4 × Ring=4`) + FP8 Ring-KV exactness:** Forward loss on a
  `128k` varlen multi-document sequence stays within `1e-3` nats of `CP = 1`
  BF16 reference while halving inter-node RDMA bytes.
- **Host-DRAM offload overlap & zero-leakage:** Lifo ring-buffer offload caps
  activation HBM to `3` layer slots regardless of model depth $L$ with `< 2%`
  step-time overhead when `compute_ms >= 1.5 * pcie_ms`.
- **Global valid-token denominator proof:** Skewing rank 0 to `10` valid tokens
  and rank 1 to `8,190` valid tokens produces **bit-identical** global gradients
  to a single-GPU batch containing all `8,200` valid tokens.
