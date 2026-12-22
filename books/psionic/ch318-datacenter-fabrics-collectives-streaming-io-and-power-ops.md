# 318. Datacenter fabrics, collectives, streaming shuffle and thermal/power ops

> **Status: unimplemented — design draft.** This chapter specifies the physical
> cluster, network-fabric, collective-communication, petabyte data-streaming,
> straggler, and datacenter power/thermal engineering beneath Psionic's
> distributed trainer ([chapters 315–317](ch315-five-dimensional-parallelism-and-training-kernels.md)):
> Rail-Optimized Clos vs. 3D ICI Torus topologies, exact $\alpha\text{–}\beta$
> latency-bandwidth switchover bounds (`Ring` vs. `Rabenseifner Tree` vs. `NVLS`),
> RoCEv2 `PFC`/`ECN` MoE incast mitigation, $O(1)$-RAM **Feistel network**
> streaming shuffles, straggler order statistics, and `50 MW` synchronous
> power-ramp smoothing. No live multi-thousand-GPU fabric run is qualified here.

Above `512` accelerators, a pretraining run stops behaving like a PyTorch script
and starts behaving like a coupled **electromagnetic, optical, fluid-thermal, and
queuing-theory machine**. One dirty `800G OSFP` optical transceiver flapping at
`10^-7` BER, one un-tuned RoCEv2 `PFC` pause storm during MoE `AllToAll`, or one
un-shuffled petabyte storage boundary can silently slash cluster MFU in half — or
trip a datacenter substation breaker!

## 1. Cluster interconnect topologies: Rail-Optimized Clos vs. 3D ICI Torus

Every GPU/TPU cluster pairs an ultra-fast **scale-up domain** (intra-node /
intra-rack NVLink or copper ICI) with a **scale-out fabric**:

1. **Rail-Optimized 2/3-Tier Clos Fat-Tree (NVIDIA H100/H200/GB200 InfiniBand NDR/XDR & Spectrum-X RoCEv2):**
   - Each 8-GPU node (`HGX`) or 72-GPU rack (`GB200 NVL72`) exposes 1 dedicated
     `400G/800G` NIC per GPU (`8` NICs/node = `400–800 GB/s` aggregate injection).
   - Instead of wiring all 8 NICs of node $A$ into a single Top-of-Rack (`ToR`)
     leaf switch, **Rail Optimization** wires `GPU i` (`i = 0..7`) of *every*
     node in a `32`- or `64`-node **Scalable Unit (`SU`)** into **Rail Leaf Switch
     `i`**!
   - **Why Rail Optimization + `PXN` (`PCIe × NVLink`) wins:** Any `FSDP` or `CP`
     collective linking `GPU i` of node $A$ with `GPU i` of node $B$ inside the
     same SU traverses **1 single leaf switch (`1` hop, zero spine traversal!)**.
     Even cross-rail `EP AllToAll` (`GPU i` on node $A$ $\to$ `GPU j` on node $B$)
     hops first over **intra-node NVLink** (`900–1800 GB/s`) from `GPU i` to
     sibling `GPU j` inside node $A$, then exits `NIC j` across **1 leaf hop** to
     node $B$ (`NCCL PXN`), eliminating spine congestion!
   - **Spine oversubscription trap (`1:1` vs. `2:1`):** Pure `FSDP` (`AllReduce`
     only across aligned rails) tolerates `2:1` or `4:1` spine oversubscription
     easily when `TP/EP` stays inside an SU. **Wide MoE `EP = 64–256` spanning
     multiple SUs** hammers spine switches with bisection `AllToAll` — requiring
      either `1:1` non-blocking fat-trees **or** node-limited `M=4` routing
     ([chapter 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md))!
2. **Direct 3D Inter-Chip Interconnect (`ICI`) Twisted Torus (Cloud TPU `v5p` `16×16×24` = `8,960` chips):**
   - Zero external InfiniBand switches inside a pod! Each TPU routes directly to
     its `6` nearest $\pm X, \pm Y, \pm Z$ neighbors over optical/copper ICI
     links with wraparound torus links.
   - **Mandatory placement rule:** Map parallelism axes strictly onto contiguous
     3D sub-tori (`TP` along $X$, `FSDP` along $Y \times Z$) — an unaligned rank
     permutation turns $O(P^{1/3})$ nearest-neighbor hops into torus-wide link
     contention!

## 2. Exact collective $\alpha\text{–}\beta$ models and RoCEv2 MoE incast storms

Let $P$ be group world size, $V$ the message tensor size in bytes, $\alpha$ the
per-hop startup/switch latency (`~1.5–4 µs` RDMA), and $\beta = 1 / \text{BW}_{\text{link}}$
the inverse per-GPU injection bandwidth (`s/byte`). Three `AllReduce` algorithms
dominate completely different `(P, V)` regimes:

| Algorithm | Latency Term | Bandwidth Term | Optimal Regime |
| :--- | :---: | :---: | :--- |
| **Ring `AllReduce`** | $2(P - 1)\alpha$ | $2\frac{P - 1}{P} \beta V$ | **Large $V$, moderate $P \le 64$:** Bandwidth-optimal (`100%` link utilization), **but** linear $2P\alpha$ latency kills small payloads at $P = 1,024$ (`2,048 × 3µs = 6.1 ms` pure latency per call!!). |
| **Rabenseifner Halving-Doubling Tree** | $2 \lceil \log_2 P \rceil \alpha$ | $2\frac{P - 1}{P} \beta V$ (or $2\beta V$ binary tree) | **Large $P \ge 128$, small/medium $V$:** Logarithmic `20` hops at $P = 1,024$ (`60 µs` vs. `6.1 ms`!), cutting small-bucket tail latency by **`100x`**! |
| **`NVLS` / `IB SHARP` (In-Switch Reduction)** | $O(1)\alpha$ | **`1.0 · \beta V` (`2x` faster!)** | **Blackwell/Hopper NVSwitch & Quantum-2 IB switches:** Switch ASICs perform hardware FP16/BF16/FP32 vector addition + multicast inside the switch silicon, halving wire bytes from $2\beta V$ down to **$1\beta V$**! |

The exact **Ring-to-Tree latency crossover** occurs when message size $V$ drops
below $V_{\text{cross}} \approx \frac{2(P - \log_2 P)\alpha}{\delta\beta}$
(typically **`V < 4–16 MiB`** at $P = 512$): always bucket small `RMSNorm`/router
gradients into `>= 64 MiB` contiguous buffers *and* switch small global reductions
(like valid-token counts and global grad norms) to **Tree / SHARP**!

### Curing RoCEv2 `PFC` Pause Storms and MoE `AllToAll` Incast
On Ethernet (`RoCEv2`), `EP = 64` `AllToAll` creates classic **many-to-one
synchronous incast**: `63` senders burst RDMA writes into `1` receiver NIC
simultaneously, filling switch ingress buffers:
1. Un-tuned **Priority Flow Control (`PFC`)** fires hop-by-hop pause frames
   upstream, causing **Head-of-Line (`HoL`) blocking** ("PFC spreading / lossless
   deadlock") that freezes unrelated `FSDP` traffic across the entire pod!
2. **Mandatory Ethernet AI-Fabric Controls:**
   - Enable **ECN (`Explicit Congestion Notification`) + DCQCN** with early
     marking thresholds (`K_min` well below the `PFC` headroom trigger so senders
     throttle cleanly *before* a single `PFC` pause frame fires!), paired with a
     hard **PFC Watchdog (`100 ms` auto-drop)** to break deadlocks instantly.
   - **Randomized Latin-Square Peer Phase Staggering** inside `AllToAll`: on step
     $s \in \{0, \dots, P-1\}$, rank $r$ transmits to destination $(r \oplus s)$
     (XOR butterfly schedule) so every receiver NIC sees **at most `1` active
     sender per phase** — eliminating switch buffer incast by construction!
   - **Optical Flap Quarantine:** Monitor NIC `symbol_errors`, `link_downed_counter`,
     and `retransmit_timeouts` every 10 seconds; auto-cordon any port exceeding
     `3` link flaps/hour or BER `> 10^-9` before degraded FEC retries stall `16,000`
     GPUs!

## 3. Petabyte streaming data engines & $O(1)$-RAM Feistel permutations

A `15T`-token corpus (`~30 TB` tokenized `u32`/`u16` IDs, or `> 200 TB` multimodal
tubes) contains **~4 billion variable-length sequences**. How do you:
1. Shuffle all `4,000,000,000` examples **globally and uniformly** every epoch
   *without* allocating a `32 GB` index array in every worker's RAM (`8 × 32 GB =
   256 GB/node` wasted!),
2. Read from NVMe / GCS / S3 at **sequential multi-megabyte chunk bandwidth**
   (`zero` random `4 KB` IOPS bottlenecks!), *and*
3. Support **instant `O(1)` deterministic resume & mid-epoch elastic `DP`
   resizing** without re-sharding `30 TB` on disk?

### Two-Level Bijective Feistel Network + Ring-Buffer Shuffle (`MosaicML / Streaming` physics)
Partition the tokenized corpus into $S \approx 262,144$ immutable `128 MiB` object
shards (each containing `~32,000` packed sequences + a compact `u32` byte-offset
header). To permute $N$ items (`N` shards globally, and `M` sequences within a
window) in **$O(1)$ bytes of memory** with exact bijective `1-to-1` coverage
(`zero` collisions, `zero` missed items!):

Construct a **4-round Generalized Feistel Cipher** on $\lceil \log_2 N \rceil$
bits, combined with **Cycle-Walking** (if $N$ is not a power of two, immediately
re-apply the cipher whenever the output lands in $[N, 2^b)$, terminating in `< 2`
expected evaluations because $2^b < 2N$!):

```jai
// Exact O(1)-memory bijective permutation of {0, 1, ..., n - 1} using a 4-round
// balanced/unbalanced Feistel network + Cycle-Walking!
// Requires ZERO array storage even for n = 10_000_000_000 sequences, and supports
// O(1) random access at any global_sample_idx for instant mid-epoch resume!
feistel_permute_u64 :: (idx: u64, n: u64, epoch_seed: u64) -> u64 {
    if n <= 1 { return 0; }
    // Smallest even bit width 2*half_bits >= ceil(log2(n))
    half_bits: u64 = 1;
    while (u64(1) << (2 * half_bits)) < n { half_bits += 1; }
    mask := (u64(1) << half_bits) - 1;

    x := idx;
    while true {
        lo := x & mask;
        hi := (x >> half_bits) & mask;
        // 4 Feistel rounds: bijective for ANY round function F!
        for r: 0..<4 {
            k := epoch_seed + u64(r) * 0x9e3779b97f4a7c15;
            // SplitMix64-style mixing round function F(hi, k)
            z := (hi ^ k) * 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 30)) * 0x94d049bb133111eb;
            f := (z ^ (z >> 31)) & mask;
            next_lo := hi;
            next_hi := lo ^ f;
            lo = next_lo;
            hi = next_hi;
        }
        x = (hi << half_bits) | lo;
        if x < n { return x; } // Cycle-walking: guaranteed bijection on [0, n)!
    }
    return 0;
}
```

Combine `feistel_permute_u64` across two hierarchy levels:
- **Macro level:** Permute shard IDs `0..S-1` via `feistel_permute_u64(s, S, seed)`,
  prefetching `4` contiguous `128 MiB` shards asynchronously per node (`100%`
  sequential cloud/NVMe throughput!).
- **Micro level:** Interleave `K = 8` active local shards in a tiny `1 GB` NVMe/RAM
  ring buffer per rank and permute local slot indices via Feistel — achieving
  indistinguishable loss curves from true global IID shuffling while resuming at
  *any* `global_token_offset` in **`< 10 milliseconds`** even if `DP` world size
  changed from `512` to `480` after a node failure!

## 4. Straggler order statistics & `50 MW` datacenter power/thermal ops

### Synchronous Straggler Amplification ($\mu + \sigma \sqrt{2 \ln P}$)
In synchronous `AllReduce`, step time equals the **slowest** of $P$ workers:
$T_{\text{step}}(P) = \max_{i=1}^P T_i$. Even if each GPU's step time is nicely
Gaussian $T_i \sim \mathcal{N}(\mu, \sigma^2)$ with tiny `3%` jitter ($\sigma = 0.03 \mu$):

$$\mathbb{E}\!\left[\max_{1 \le i \le P} T_i\right] \approx \mu + \sigma \sqrt{2 \ln P}$$

At $P = 16,384$ GPUs, $\sqrt{2 \ln(16384)} = 4.40$, turning a tiny `3%` single-GPU
jitter into a permanent **`13.2%` cluster slowdown** — and under heavy-tailed OS
daemon / GC / thermal-throttling spikes, **`25%–40%` slowdown**!
- **Eliminate host jitter:** Isolate CPU cores (`isolcpus`), disable Python GC
  during steady-state steps (`gc.disable()`, running manual `gc.collect()` strictly
  every `500` steps synchronously across **all** ranks at the exact same step!),
  and enable **CUDA Graphs** on static forward/backward trunk segments.
- **Detect silent thermal clock throttling:** Log per-GPU SM clock `sm_clock_mhz`
  and HBM temperature `hbm_temp_c` (`alert if >= 82°C` — HBM3e throttles refresh
  timings and drops GPU boost clocks by `15%–30%` if a liquid-cooling coldplate
  develops micro-fouling or trapped air!).

### Datacenter Power Transients (`dP/dt` Step-Load Protection!)
A `16,384 × B200` cluster draws **`~20–25 MW`** during active Tensor Core GEMMs
and drops to **`~4 MW`** within **milliseconds** if all `16,384` GPUs hit an
uncaught exception, barrier stall, or synchronous checkpoint pause simultaneously!
Instantaneous `20 MW` load-shedding (`dP/dt > 50 MW/s`) induces severe **utility
substation voltage spikes** and trips medium-voltage breakers or UPS racks!

**Mandatory Fleet Power-Ramp Governor:**
1. **Staggered startup & graceful ramp-down:** Ramp Tensor Core duty cycle linearly
   over `15–30 seconds` (`0% -> 100%`) at job start and before planned pauses
   using a lightweight background **dummy GEMM / thermal ballast kernel** whenever
   collective barriers stall for `> 100 ms`!
2. **Pre-allocated Standby Hot-Spares (`N + K` warm pool):** Keep `1%–2%` pre-warmed
   standby nodes running hardware health loops inside the same job allocation so
   swapping out a degraded GPU or flapping NIC takes `< 15 seconds` via rank
   remapping without tearing down Slurm/Kubernetes allocations.

## Acceptance checks and independent evidence

- **Feistel permutation exact bijection check:** Across non-power-of-two sizes
  $N \in \{1, 17, 1000, 100003\}$, mapping `0..N-1` through `feistel_permute_u64`
  hits every integer in `[0, N)` **exactly once** (`0` collisions, `0` out-of-range
  values) in `O(1)` stack memory.
- **Latin-square `AllToAll` contention bound:** XOR butterfly scheduling `(r ^ s)`
  across any power-of-two `P` guarantees each destination rank receives from
  exactly `1` sender per phase across all `P - 1` phases.
- **Synchronized GC straggler elimination:** Disabling asynchronous per-rank GC
  and synchronizing collection every `500` steps eliminates async GC tail-latency
  spikes in multi-rank step-time histograms.
