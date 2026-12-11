# Post-Training Qwen 4 (`qwen4exp`) on Cloud TPUs

End-to-end systems architecture, exact parameter and HBM byte accounting, `FSDP × EP` sharding geometry, subsystem reverse-mode differentiation, RLVR rollout/verifier design, and milestone roadmap for post-training **Qwen 4 (`qwen4exp`, starting with `Qwen4-35B-A3B`)** on Google Cloud TPUs (`v6e` Trillium, `v5p`, and `v7x` Ironwood) in **Psionic** with zero shipped Python.

Grounded against:
- Qwen 4 `#authority` specifications in [`psionic/lib/qwen4/`](../../lib/qwen4/) and Metal/CUDA runtimes in [`psionic/platform/qwen4-engine.h`](../../platform/qwen4-engine.h).
- Cloud TPU `#authority` admission, StableHLO emitters, PJRT C11 host, and live `openagentsgemini` quotas in [`psionic/docs/targets/tpu.md`](../targets/tpu.md).
- Post-training methods and stability laws in [`psionic/docs/post-training/guide.md`](guide.md).

---

## 1. Why Qwen 4 (`Qwen4-35B-A3B`) + Cloud TPUs Is Our First Target

`Qwen4-35B-A3B` (`general.architecture == "qwen4exp"`, **Apache-2.0** — clean license for open commercial post-training, specialist merging, and weight redistribution) is an extraordinarily strong starting point for OpenAgents post-training:
1. **Frontier reasoning/coding capability at ~3.3B active compute:** Its 40-layer hybrid trunk activates only `8` of `256` small (`d_ff = 512`) routed experts + `1` shared expert per layer alongside `30` linear-time Gated DeltaNet layers and `10` Qwen Sparse Attention (`QSA`) layers — delivering `52–66 tok/s` locally on Apple Silicon (`psionic-qwen4-serve` Metal 4) and `48–52 tok/s` on a single `16 GB` RTX 4080 (`UD-IQ2_XS` with zero-VRAM host-mmapped PLE).
2. **Psionic already owns its exact forward specification (`#1164`–`#1171`):** Every operator, tokenizer rule (`248,320` BPE), segment chat encoder (`chat-encode.coax`), `<think>` + XML `<tool_call>` parser (`tool-parse.coax`), 3D `IMRoPE` vision planner (`vision.coax`), and 5-subsystem MTP rollback (`mtp.coax`) is already verified in Coax `#authority` modules.
3. **Cloud TPUs match Qwen 4's training bottlenecks natively:**
   - **High aggregate HBM + fast 2D/3D ICI torus** (`v6e` Spot, `v5p` Spot, `v7x` Flex Start) holds `256` experts + optimizer state in HBM with sub-millisecond `all_to_all` / `reduce_scatter` collectives.
   - **Native `256×256` BF16 MXUs (`v6e` Trillium, `v7x` Ironwood)** saturate chunked Gated DeltaNet, grouped MoE `ragged_dot`, and on-policy teacher/reference scoring at multi-thousand tokens/sec.
   - **Existing zero-Python PJRT C11 runtime (`psionic/platform/tpu-host.c`)** compiles Coax-emitted StableHLO MLIR directly via `dlopen("libtpu.so")`, caches serialized XLA executables on disk, and enforces GCP budget hard-stops (`psionic/lib/tpu/beacon.coax`).

---

## 2. Exact Training Anatomy of `Qwen4-35B-A3B`

Inference engines treat `Qwen4-35B-A3B` as a `~22 GB` quantized GPU trunk plus a `~14 GB` host-mmapped lookup file ([`qwen4/types.coax`](../../lib/qwen4/types.coax)). **Post-training must account for the unquantized `BF16`/`FP32` parameter tensors across all four checkpoint components (`~56.8B` total parameters):**

| Subsystem | Source Spec | Exact Dimensions (`Qwen4-35B-A3B`) | Raw Params | BF16 Weight Bytes | Active / Token |
| --- | --- | --- | --- | --- | --- |
| **Token Embedding** (`token_embd`) | `types.coax` | `[2048, 248320]` | `0.509B` | `1.02 GB` | `1` row (`4 KiB`) |
| **4-Stream Hyper-Connections** (`40 × 2`) | `hc.coax` | `hc=4` (`8192`), `lowrank=256`, `{norm,down,up,inject}` | `0.336B` | `0.67 GB` | `0.336B` (`100%`) |
| **30× Gated DeltaNet Layers** (`i % 4 != 3`) | `deltanet.coax` | `wqkv [2048,8192]`, `wz [2048,4096]`, `out [4096,2048]`, `conv=4`, `state=128`, `groups=16`, `dt=32` | `1.016B` | `2.03 GB` | `1.016B` (`100%`) |
| **10× QSA Full Attention + Indexer** (`i % 4 == 3`) | `attention.coax`, `qsa.coax` | `wq [2048,8192]` (`[q\|gate]`), `wk,wv [2048,512]` (`kv=2, d=256`), `wo [4096,2048]`, `idx_q [2048,512]`, `idx_k [2048,128]`, `kpool=4, top_k=2048` | `0.286B` | `0.57 GB` | `0.286B` (`100%`) |
| **40× 256-Expert + Shared SwiGLU MoE** | `moe.coax` | `256` routed × `3 × [2048, 512]` (`top_k=8`) + `1` sigmoid-gated shared × `3 × [2048, 512]` + `[2048, 256]` router | **`32.359B`** | **`64.72 GB`** | **`1.133B`** (`9/257`) |
| **Layer-1 (`blk.1`) Dense PLE Projections** | `ple.coax` | `ple_key`, `ple_value`, `ple_norm_{key,query,conv}`, dilated `conv1d` (`k=4, ngram=3`) | `0.034B` | `0.07 GB` | `0.034B` (`100%`) |
| **Output LM Head** (`output.weight` + norm) | `types.coax` | `[2048, 248320]` + `[2048]` | `0.509B` | `1.02 GB` | `0.509B` (`100%`) |
| **Subtotal: 40-Layer Non-PLE Trunk** | `forward-ref.coax` | **882 GGUF / HF trunk tensors** | **`35.05B`** | **`70.10 GB`** (`65.29 GiB`) | **`~3.31B`** |
| **Layer-1 (`blk.1`) PLE Lookup Table** | `ple.coax` | `per_layer_token_embd.weight [128, 160003584]` (`16` heads × `~10M` rows) | **`20.48B`** | **`40.96 GB`** (`38.15 GiB`) | **`2,048` floats** (`16` rows!) |
| **NextN MTP Head** (`blk.40.nextn.*`) | `mtp.coax` | `eh_proj [4096,2048]`, `enorm`, `hnorm`, `1×` QSA + `256`-expert MoE, `hc_head_{norm,down,up}` | **`0.855B`** | **`1.71 GB`** (`1.59 GiB`) | `0.03B` (active) |
| **Multimodal Vision** (`mmproj`, optional) | `vision.coax` | ViT + `2×2` spatial merger (`factor = 32`) | **`0.451B`** | **`0.90 GB`** (`0.84 GiB`) | Per image/video |
| **Grand Total** | | | **`56.84B`** | **`113.67 GB`** (`105.87 GiB`) | **`~3.35B`** |

### Three Immediate Architectural Consequences for TPU Training

1. **`92.3%` of trunk parameters (`32.36B / 35.05B`) sit inside the `40 × 256` MoE experts**, and each expert's hidden width is small (`n_ff_exp = 512`). Sharding `n_ff_exp = 512` across `TP = 8` reduces matrix width to `64` — wasting **75% of a `256×256` Trillium/Ironwood MXU systolic array**! Therefore, Qwen 4 TPU training **must shard MoE across the expert axis (`EP = 8, 16, 32`)**, keeping `[2048, 512]` matrices completely intact (`8 × 2` full `256×256` MXU tiles!).
2. **`per_layer_token_embd.weight` (`20.48B` params) touches `< 0.33%` of its rows per batch** (even at `32,768` tokens × `16` heads = `<= 524,288` rows out of `160,003,584`). Running dense FP32 AdamW on it would burn **`327.7 GB` of HBM** and `41 GB` of ICI `all_reduce` per step for `99.67%` zeros! Freezing `per_layer_token_embd` (while training `ple_key`, `ple_value`, `ple_norm_*`, `ple_conv1d`, and trunk weights) or updating it via **16-way head-sharded sparse row scatter** eliminates that `328 GB` cliff completely.
3. **`n_head_kv = 2` and `indexer_kv_heads = 1`:** Tensor Parallelism above `TP = 2` replicates KV and QSA indexer projections (`kv_replica_factor = TP / 2`). Keeping `TP = 1` or `TP = 2` (and scaling across chips with **`FSDP × EP`**) avoids KV weight/activation replication entirely.

---

## 3. Checkpoint Ingestion & Local Serving Round-Trip Bridge

Local serving in Psionic consumes quantized GGUF v3 (`Q4_K_M`, `IQ4_XS`, `UD-IQ2_XS`), whereas gradient updates require **unquantized upstream `BF16` Safetensors** (`Qwen/Qwen4-35B-A3B`) so quantization block rounding never pollutes master weights:

```text
  Upstream HF Checkpoint (Qwen/Qwen4-35B-A3B, BF16 .safetensors shards + tokenizer.json)
        │
        ▼  [1] psionic/platform/tpu-qwen4-loader.c (pure C11 mmap, zero Python)
        │      - Verifies SHA-256 shard manifest & Qwen4Hparams invariants
        │      - Queries PJRT_Executable_GetParameterLayouts for zero-copy XLA tiling
        │      - Streams FSDP/EP-sharded BF16/FP32 tensors directly to TPU HBM
        │      - Packs [256, 2048, 512] expert stacks per layer for Mosaic ragged_dot / gmm
        ▼
  Cloud TPU Post-Training (SFT / RPO / RLVR / GKD + Stage 6 blk.40 MTP Realignment)
        │
        ├─► [2A] Adapter-Only Export (Regime A: MoE-LoRA)
        │        - Canonical BF16/FP32 LoRA bundle pinned to base_model_sha256
        │        - Merged into BF16 base offline or hot-loaded on TPU/GPU Pylons
        │
        └─► [2B] Full / Merged Checkpoint Export
                 ├─► Canonical BF16 .safetensors shards + lineage receipt (for further RL/eval)
                 └─► psionic/platform/qwen4-safetensors-to-gguf (pure C11 + Coax)
                       - Emits single/2-shard GGUF v3 (`qwen4exp` schema, 882/912 tensors)
                       - Quantizes trunk (`Q8_0`, `Q4_K_M`, or imatrix-calibrated `IQ4_XS`/`UD-IQ2_XS`),
                         `per_layer_token_embd` (`Q5_0` / `IQ4_NL`), and `blk.40.nextn` (`Q4_K_M`)
                       - Drop-in boot verified on `psionic-qwen4-serve` (Metal 4 & CUDA .ptxb)!
```

> **Tensor layout parity check (M0 gate):** Before a single gradient runs, `tpu-qwen4-loader` loads the upstream BF16 Safetensors checkpoint onto TPU, runs forward prefill on 16 golden prompts (including `<think>`, XML `<tool_call>`, `T > 2048` QSA sparse selection, and `blk.1` PLE n-grams), and asserts `max_logit_diff <= 5e-3` and `100%` top-1 token match against `qwen4/forward-ref.coax` and `BF16` GGUF! Watch GGUF vs. HF conventions carefully:
> - Interleaved vs. split `wq` (`[q | gate]`) and `ssm_beta_alpha`,
> - Split-half interleaved 3D `IMRoPE` channel ordering (`sections = [11, 11, 10]`),
> - Transposed `[in, out]` GGUF storage vs. `[out, in]` HF Safetensors storage.

---

## 4. Cloud TPU Memory Accounting & Slice Sizing (`openagentsgemini`)

Per [`psionic/lib/tpu/admit.coax`](../../lib/tpu/admit.coax), all admission plans operate over **PJRT addressable devices** and enforce **total per-device HBM $\le 90\%$ of live `PJRT_Device_MemoryStats.bytes_limit`**.

### 4.1 Three Post-Training Memory Regimes for `Qwen4-35B-A3B`

| Regime | What Moves | Static Cluster State | Recommended TPU Slices (`openagentsgemini`) | Per-Device Static / Usable 90% HBM | Best Use Cases |
| --- | --- | --- | --- | --- | --- |
| **Regime A: MoE-LoRA + MTP-LoRA** *(Fastest & Cheapest Start)* | `r_attn=32` on dense/HC/GDN/QSA/PLE-proj + `r_exp=8` on all `256` routed & shared experts + `blk.40` MTP (`~1.55B` trainable FP32 params); `35.9B` trunk+MTP frozen BF16; `20.48B` PLE frozen `INT8` (`20.5 GB`) or `BF16` (`41.0 GB`) | **`114 GB` (`106 GiB`)** w/ INT8 PLE (`134 GB` / `125 GiB` w/ BF16 PLE): `71.8 GB` BF16 base + `20.5 GB` PLE + `21.7 GB` FP32 LoRA/AdamW | **`v6e-8` Spot** (`8 × 32 GiB`, **1 host**)<br>**`v6e-16` Spot** (`16 × 32 GiB`, 2 hosts)<br>**`v5p-8` Spot** (`4 × 95 GiB`, **1 host**)<br>**`v7x-4` Flex** (`8 × 96 GiB`, **1 host**) | `v6e-8`: **`13.3 / 28.1 GiB`** (`14.8 GiB/dev` free!)<br>`v6e-16`: **`6.6 / 28.1 GiB`**<br>`v5p-8`: **`26.5 / 85.5 GiB`**<br>`v7x-4`: **`13.3 / 86.4 GiB`** | **On-policy RLVR** (`s=0` gives **0-byte $\pi_{\text{ref}}$**!), RPO/DPO, targeted Coax/tool SFT, rapid ablations |
| **Regime B: Full-Trunk + MTP (`35.9B`), Frozen PLE Table** | All `35.05B` trunk + `0.86B` MTP weights (`16 B/param`: BF16 $W$, BF16 $G$, FP32 $W_{\text{master}}, m, v$ = `574.4 GB`); `20.48B` PLE table frozen & sharded (`20.5–41 GB`) | **`595–615 GB` (`554–573 GiB`)** *(or **`~380 GB` / `354 GiB`** with Muon + 8-bit/factored moments)* | **`v6e-32` Spot** (`32 × 32 GiB`, 4 hosts)<br>**`v5p-32` Spot** (`16 × 95 GiB`, 4 hosts)<br>**`v7x-8` Flex** (`16 × 96 GiB`, 2 hosts)<br>*(Factorized: `v6e-16` / `v7x-4` 1-host!)* | `v6e-32`: **`17.3 / 28.1 GiB`** (`10.8 GiB/dev` free)<br>`v5p-32`: **`34.6 / 85.5 GiB`** (`50.9 GiB/dev` free)<br>`v7x-8`: **`34.6 / 86.4 GiB`** | Heavy continued pretraining (Coax codebase), large multi-domain SFT, full-weight `GKD` distillation |
| **Regime C: Full-Trunk + Sparse Sharded PLE (`56.4B`)** | Regime B + sparse indexed updates on `per_layer_token_embd [128, 160M]` sharded `1` head/device (`16` devices) with row-level RMS second moment (`[160M]` F32 = `0.64 GB` total!) | **`637 GB` (`593 GiB`)** *(avoids `327.7 GB` dense PLE AdamW waste!)* | **`v5p-32` Spot** (`16` MegaCores)<br>**`v6e-32` Spot** (`32` chips)<br>**`v7x-8` Flex** (`16` PJRT devices) | `v5p-32`: **`37.1 / 85.5 GiB`**<br>`v6e-32`: **`18.5 / 28.1 GiB`**<br>`v7x-8`: **`37.1 / 86.4 GiB`** | Tokenizer/domain vocabulary shifts where new token 3-grams need updated Layer-1 embeddings |

### 4.2 Activation Memory & Rematerialization Budget

At sequence length $T = 8{,}192$ and microbatch $b = 1$ per device, storing all 40 layers' intermediates (`4`-stream HC `[T, 8192]`, GDN `[T, 8192]` + per-token `[16, 128, 128]` states, MoE `[T, 8, 512]` activations) uncheckpointed would exceed `45 GiB/device`.

Psionic's TPU backward emitter enforces **three-tier selective activation checkpointing** (extending [`olmicro-bwd.coax`](../../lib/olmicro-bwd.coax)):
1. **Layer-boundary HC checkpointing:** Save only the `4`-stream residual input `x_hc [b, T, 4, 2048]` in `BF16` at each of the `40` layer boundaries (`40 × 8192 × 8192 × 2 B = 5.37 GB` across the sequence, or **`0.67 GB/device`** under `8`-way sequence/FSDP sharding!) and recompute intra-layer HC/QSA/MoE forward activations on the fly during backward.
2. **Chunk-boundary Gated DeltaNet state checkpointing (`C = 64`):** Save FP32 recurrent state `S [b, T/64, 32, 128, 128]` only at `64`-token chunk boundaries (`30 × 128 × 32 × 128 × 128 × 4 B` / sharding = **`~0.98 GB/device` at `8`-way**), never per-token (`64×` smaller!).
3. **Token-chunked `248,320`-vocab cross-entropy (`chunk = 1024`):** Zero full-sequence logit storage (`< 1.0 GB` peak VMEM/HBM scratch).

### 4.3 Budget & Spot Discipline (`\$1,500/month` Guard)

Following [`psionic/docs/targets/tpu.md`](../targets/tpu.md) and [`psionic/lib/tpu/beacon.coax`](../../lib/tpu/beacon.coax):
- **Develop & gate on cheap single-chip Spot VMs (`v5litepod-1` / `v6e-1`):** Run all M0–M2 `2`-layer reduced-expert `qwen4exp` forward/backward/optimizer parity checks for pennies per hour.
- **Primary workhorse for `Qwen4-35B-A3B` SFT & RLVR: Trillium `v6e-8` / `v6e-16` / `v6e-32` Spot** (and `v5p-16` / `v5p-32` Spot): We hold `1,536` Spot `v6e` chips/zone and `1,024` Spot `v5p` TensorCores/zone across dozens of zones, at ~60–70% Spot discount vs. on-demand.
- **Reserve Ironwood `v7x-4` / `v7x-8` DWS Flex Start** (`64`-chip quota in `us-central1-c`, ~`\$24/hr` on `v7x-4`) for bounded high-throughput RLVR / long-context `64K–128K` runs, gated by atomic GCS checkpointing (`ch122` / `spot-recovery.md` preemption handler) and automatic VM deletion on exit.

---

## 5. Sharding & Mesh Design for `Qwen4-35B-A3B` (`FSDP × EP`)

Unlike inference at `B = 1` (which is pure HBM-bandwidth-bound and benefits from wide `TP = 8..16`), **post-training operates on packed token batches (`B * T >= 4,096..65,536` tokens/step)** where systolic MXU efficiency (`256×256` tiles) and collective volume dominate.

### 5.1 Divisibility & MXU Tile Alignment Audit

| Tensor / Axis | `Qwen4-35B-A3B` Size | Why `TP >= 4` Is Suboptimal for Training | Optimal `FSDP × EP` Treatment (`N = 8, 16, 32` Devices) |
| --- | --- | --- | --- |
| `n_embd` / `hc_dim` | `2048` / `8192` | `2048 = 8 × 256` (exact `256` MXU multiple) | Keep unsharded in compute (`TP = 1`); shard weights/optimizer across `FSDP = N` (`all_gather` BF16 per layer, `reduce_scatter` grads). |
| `n_head_kv` / `idx_kv` | `2` / `1` | `TP > 2` forces `TP/2` KV & `TP` indexer replication | `TP = 1` (or `TP = 2` max): zero KV/indexer replication! |
| `256` Routed Experts (`[2048, 512]`) | `n_expert = 256`, `n_ff_exp = 512` | `TP = 8` cuts `512 -> 64` (`75%` wasted on `256×256` MXU!) | **`EP = N` (`8, 16, or 32`):** Each device owns `256 / N` (`32, 16, or 8`) whole `[2048, 512]` experts (`8 × 2` full `256×256` MXU tiles!) + token `all_to_all` over ICI torus! |
| `n_vocab` | `248,320 = 512 × 485` | Divides cleanly by `2, 4, 8, 16, 32, 64, 128, 256, 512`! | Vocab-shard `token_embd` and `output.weight` across `N` (`31,040` rows/dev at `N=8`, `15,520` at `N=16`, `7,760` at `N=32` — all multiples of `16`!). |
| `16` PLE Lookup Heads | `16 × ~10,000,200` rows | `41 GB` BF16 table too big to replicate per chip | Shard `16 / min(N, 16)` heads per device (`2` heads/dev on `v6e-8`, `1` head/dev on `v6e-16`/`v5p-32`/`v7x-8`) + tiny `[B*T, 16, 128]` `all_to_all` gather! |

### 5.2 Concrete 2D Mesh Layout

On an $N$-device TPU slice ($N \in \{8, 16, 32\}$, aligned to closed ICI torus rings per [`tpu.md` §6](../targets/tpu.md)):
- **Non-MoE trunk tensors (`3.2B` params — `< 6.5 GB` BF16 total!):** Sharded `N`-way via **FSDP (ZeRO-3)**. Because all non-MoE layers combined are only `6.5 GB` in BF16 (`~165 MB/layer`!), prefetching the next layer's BF16 `all_gather` and overlapping backward `reduce_scatter` behind MXU compute hides **100% of ICI collective latency**!
- **Routed MoE experts (`32.2B` params — `64.4 GB` BF16):** Sharded **`EP = N`** across the mesh (`32` experts/dev on `N=8`, `16` on `N=16`, `8` on `N=32`). Zero weight `all_gather` or gradient `reduce_scatter` is ever needed across `EP` (when `DP_exp = 1`) — only compact BF16 token hidden states (`[B*T*8, 2048]`) traverse `stablehlo.all_to_all`!

---

## 6. Differentiating Qwen 4's Seven Subsystems in Coax → StableHLO

Every backward primitive is specified first on small shapes in `#authority` Coax (`psionic/lib/qwen4/bwd-*.coax`), checked against central finite differences (`< 1e-6` in binary64) and an independent Python `f64` oracle, then emitted as whole-program StableHLO MLIR (`psionic/lib/tpu/qwen4-train-graph.coax`).

### 6.1 4-Stream Low-Rank Gated Hyper-Connections (`hc.coax` VJP)
- **Forward:** Maintain `X_hc` of shape `[B, T, 4, 2048]`. Before attention/GDN and before MoE, per-stream RMSNorm (`w_norm [4, 2048]`) feeds low-rank `[8192 -> 256 -> 8192]` stream mixing plus branch projection to `[B, T, 2048]`, and sub-layer output injects back across the `4` streams via learned sigmoid gates (`hc_*_inject`).
- **Backward:** Accumulate stream RMSNorm sum-of-squares and sigmoid gate derivatives strictly in **FP32**; fuse the `[8192, 256]` and `[256, 8192]` VJPs on MXU (`256` matches the exact Trillium/Ironwood MXU tile size!).

### 6.2 30-Layer Gated DeltaNet (`deltanet.coax` Chunkwise Parallel WY Backward)
- **Why token-sequential `stablehlo.while` fails for TPU training:** Unrolling or scanning `1` token at a time over `T = 8,192` executes `[1, 128] × [128, 128]` vector-matrix ops at `< 2%` MXU utilization.
- **Chunkwise Parallel WY Representation (`C = 64`):**
  - Partition sequence length $T$ into $T / 64$ chunks of $C = 64$ tokens.
  - Within each 64-token chunk, solve the unit lower-triangular Householder/Delta transition $(I + \text{strict\_tril}(\text{diag}(\beta) K K^\top \odot \Gamma))^{-1}$ via forward substitution / `64×64` matmul, turning intra-chunk state propagation and output projection into dense `[64, 128]` MXU `dot_general` tiles!
  - Propagate only the inter-chunk `[32, 128, 128]` recurrent state $S_c$ (forward) and adjoint $dS_c$ (backward, [`ch277`](../../../books/psionic/ch277-differentiate-gated-deltanet-and-nope-blocks.md)) across the $T / 64$ chunk boundaries in **mandatory FP32** (`ssm_state_bits == 32`), applying `doc_id` reset masks whenever a packed document starts inside or between chunks.
  - Propagate exact tangent through L2-normalized Q/K (`dx = inv * dy - dot(dy, y) * inv^2 * x`), 4-tap causal depthwise `conv1d` (masked by `doc_id`), and sigmoid-gated output RMSNorm.

### 6.3 10-Layer QSA Sparse Attention & 4-Token `kpool` Lightning Indexer (`qsa.coax` VJP)
From [`psionic/lib/qwen4/qsa.coax`](../../lib/qwen4/qsa.coax), whenever `causal_doc_len <= 2048` (`Q4_QSA_BUDGET`), QSA selects **100% of causal tokens** and is mathematically identical to dense causal GQA (`16` Q heads, `2` KV heads, `head_dim = 256`, `64`-dim 3D `IMRoPE`, per-head Q/K RMSNorm, and interleaved `[q | gate]` sigmoid output gate).
- **Short/Medium Context (`T_doc <= 2048`):** Emit standard block-tiled causal GQA Flash/SplashAttention forward & backward (`O(T * min(T, 2048))`), with `doc_id` segment masking.
- **Long Context (`T_doc > 2048` up to `128K–1M`):**
  1. Run the exact `qsa.coax` MQA 4-token `kpool` indexer forward (`0.25 * sum_{m=0..3} k_raw[4b+m]` → `k_norm` → `IMRoPE` at `4b` → `sum_{h=0..3} max(dot(q_h, k_pool_b), 0) / sqrt(128)`) to obtain the top-`512` `4`-token blocks + incomplete causal tail (`<= 2,051` selected KV indices per query).
  2. Differentiate `wq` (`[q|gate]`), `wk`, `wv`, `wo`, and Q/K RMSNorms through **block-sparse SplashAttention** restricted to the selected `512` KV blocks (`O(T * 2048)` FLOPs and HBM instead of `O(T^2)`!).
  3. **QSA Indexer Training Policy:**
     - **Default for SFT & RLVR:** **Freeze `indexer.{q_proj, k_proj, q_norm, k_norm}`** (`1.31M` params/layer). Discrete `top_k` has zero gradient, and freezing the pretrained indexer guarantees short-context SFT/RL never corrupts 1M-context retrieval!
     - **Optional for Long-Context Adaptation (>16K CPT/SFT):** Add an auxiliary detached KL alignment loss $\mathcal{L}_{\text{idx}} = \sum_{b} \text{stop\_grad}(\bar{P}_{\text{attn}}(b)) \log \frac{\text{stop\_grad}(\bar{P}_{\text{attn}}(b))}{\text{softmax}(s_{\text{idx}})_b}$ teaching the lightning indexer to track updated main-attention mass.

### 6.4 Layer-1 (`blk.1`) 20.48B PLE (`ple.coax` VJP)
- **Forward:** Compute deterministic `3`-gram rolling hash (`multipliers = [23703573157769, 20109073645365, 8052911324071]`, resetting at `doc_id` boundaries and mapping `<|image_pad|>` / `<|video_pad|>` to `248056`), gather `16` rows of width `128` (`[B, T, 2048]`) from head-sharded `per_layer_token_embd`, apply `ple_key`/`ple_value` projections, **signed-sqrt gate** $\text{sign}(x)\sqrt{|x| + \epsilon}$, and `4`-tap `3`-dilated causal `conv1d` over `hc_dim = 8192`.
- **Backward numerical guard:** The derivative of $\text{sign}(x)\sqrt{|x|}$ diverges as $\frac{1}{2\sqrt{|x|}} \to \infty$ at $x = 0$! Match upstream epsilon clamping strictly in **FP32**: $\frac{d}{dx}\big(\text{sign}(x)(\sqrt{|x| + \epsilon} - \sqrt{\epsilon})\big) = \frac{1}{2\sqrt{|x| + \epsilon}}$ with $\epsilon = 10^{-6}$ so zero inputs never emit `Inf`/`NaN` gradients.
- **Table policy:** Frozen in Regimes A & B (`stop_gradient` at gathered `[B, T, 2048]` embeddings while training `ple_key`, `ple_value`, `ple_norm_*`, `ple_conv1d`); sparse `scatter_add` on the `16` head shards in Regime C.

### 6.5 256-Expert + Shared SwiGLU MoE (`moe.coax` VJP + Routing Replay)
- **Forward & Backward on TPU MXU:**
  - Router `[B*T, 2048] @ [2048, 256]` in **FP32** → top-`8` selection (or **replayed `route_ids[B, T, 8]`** from rollout during RLVR!) → sort tokens by destination expert → `stablehlo.all_to_all` across `EP` devices → **Mosaic TPU `ragged_dot` / `gmm`** (`[M_tokens, 2048] × [E_loc, 2048, 512]` for `gate`, `up`, and `[M_tokens, 512] × [E_loc, 512, 2048]` for `down`) → reverse `all_to_all` + weighted combine + sigmoid-gated shared expert.
  - Backward emits three `ragged_dot` calls (`dX` and grouped `dW` for `gate/up` and `down`) plus exact router gate VJP and shared-expert sigmoid gate VJP.
  - **Load-balance monitoring (zero auxiliary loss distortion during RL):** Track per-expert token fraction $f_e$; during SFT/CPT use either bias-only load balancing ([Ch 91](../../../books/psionic/ch091-routers-that-balance-themselves.md)) or tiny $\alpha_{\text{bal}} = 10^{-4}$ so expert routing never collapses onto a handful of experts.

### 6.6 Chunked Vocab-Sharded Cross-Entropy + `z-loss` (`V = 248,320`)
- Partition `B * T` hidden vectors `[B*T, 2048]` into chunks of `1,024` tokens.
- Each of `N` devices holds `output.weight` shard `[248320 / N, 2048]`, computes local logits `[1024, 248320 / N]` in FP32, exchanges `(local_max, local_sum_exp, target_logit)` via a tiny `12 KB` `all_reduce`, computes exact global log-softmax, `z-loss` (`1e-5 * logZ^2`), token entropy $H_t$, and local `dW_out` + `d_h` without ever materializing `[B*T, 248320]` in HBM.

### 6.7 NextN MTP (`blk.40.nextn.*`, `mtp.coax` VJP & Alignment)
- During SFT (joint weight $\lambda_{\text{mtp}} = 0.15$) or Stage 6 Post-RL Alignment (trunk frozen, $\lambda_{\text{mtp}} = 1.0$):
  - Fuse `hnorm(h_trunk_hc [t])` and `enorm(tok_embd[x_{t+1}])` through `eh_proj [4096, 2048]`, run `blk.40`'s QSA + `256`-expert MoE + `hc_head_{norm,down,up}`, project through the shared (detached in Stage 6!) `output.weight`, and supervise against target $x_{t+2}$ (or trunk distribution $\pi_{\text{trunk}}(\cdot \mid x_{\le t+1})$) wherever `y_{t+1} != -1` and `doc_id[t] == doc_id[t+2]`.

---

## 7. Qwen 4 Chat, `<think>`, XML Tool & Coax RLVR Verifier Loop

Every Qwen 4 post-training dataset and RLVR rollout integrates directly with Psionic's existing Qwen 4 protocol authorities:

1. **Prompt & Multi-Turn Rendering ([`qwen4/chat-encode.coax`](../../lib/qwen4/chat-encode.coax)):**
   - Supports `Q4_EFFORT_OFF`, `Q4_EFFORT_LOW`, `Q4_EFFORT_HIGH` (upstream default when unspecified), and `Q4_EFFORT_XHIGH`.
   - Enforces `allow_special = false` on all user messages, file contexts, and `<tool_response>` payloads.
2. **Streaming Rollout, Capture Proxy & Multi-Harness Execution ([`qwen4/tool-parse.coax`](../../lib/qwen4/tool-parse.coax), [`agentic-harnesses-and-scale.md`](agentic-harnesses-and-scale.md)):**
   - Parses `<think>...</think>` reasoning blocks separately from assistant content and XML tool calls (`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`), coercing parameter types against declared JSON Schemas.
   - Supports both **OpenAgents Effect Desktop's primary harness (`OpenCode` SDK over `psionic-qwen4-serve` with built-in `TrainingTrace` capture; see [`desktop-coding-agent-plan.md`](desktop-coding-agent-plan.md))** and wire-captured external harnesses (`Claude Code`, `Codex`, `Mini-SWE-Agent`, `Pi` inside 1-sandbox-per-rollout environments), plus standalone white-box `coax` verifiers.
   - **Critical inference-flag trap to avoid on RL rollout workers:** Upstream GPU serving recipes (`vLLM` / `SGLang`, [Qwen 4 release blog](https://huggingface.co/blog/qwen4)) pass `--kv-cache-dtype nvfp4`, `--attention-config.indexer_kv_dtype fp8`, or `--mamba-ssm-dtype bfloat16` for serving throughput. **Never enable `NVFP4` KV or `BF16` SSM states on RLVR rollout workers** — they violate `ssm_state_bits == 32` and corrupt `logp_rollout` vs. `logp_train`! Rollout workers run `BF16` KV + **`FP32` GDN/PLE state** + **`top_p = 1.0, top_k = -1`** (`index_share_for_mtp_iteration = true` for lossless MTP `K=2..3` draft speedup is safe because trunk verification stays exact!).
3. **Initial High-Leverage RLVR & `MOPD` Task Suites for Qwen 4 in OpenAgents:**
   - **Suite 1 — Coax `#authority` Synthesis & Zero-Survivor Mutation:** Prompt supplies a specification or buggy `.coax` module; verifier runs `./coax/bin/coax check`, `./coax/bin/coax test`, and `./coax/bin/coax mutate` in a read-only-test sandbox (`r = 1.0 + b_eff` iff compile + all `#test`/`#forall` pass + `0` surviving mutants, `0.0` if wrong, `unscorable` if sandbox died; `admit_checker(0, 1, 0)` enforced!).
   - **Suite 2 — Mathematical & Algorithmic Reasoning:** Verifiable `MATH` / competition math / formal bit-level invariants (`Ch 228`–`Ch 235`) across mixed effort modes (`off`, `low`, `high`) to preserve crisp effort controllability.
   - **Suite 3 — OpenAgents Desktop (`OpenCode`) & Multi-Harness Repo Engineering:** Repo diff, build/test repair, and Terminal-Bench-style tasks rotated across `OpenCode` (`70%`, matching Effect Desktop) and secondary scaffolds (`Mini-SWE-Agent`, `Codex`, `Claude Code` `30%`), keeping the harness fixed within each $G$-rollout group and matching train/eval `max_tokens` caps ([`desktop-coding-agent-plan.md`](desktop-coding-agent-plan.md)).
   - **Stage 5 `MOPD` Specialist Consolidation:** After training domain `MoE-LoRA` RLVR specialists on Suites 1–3, consolidate them into one unified checkpoint via **Multi-Teacher On-Policy Distillation (`MOPD`)** (plus **earlier-checkpoint continual self-distillation** on general prompts to guarantee zero regression).
4. **Default Qwen 4 Disaggregated Async RLVR Recipe:**
   - **Regime A (`MoE-LoRA` with `canonical_lora` split `Q/K/V/gate` adapters, `r_attn = 32, r_exp = 8`)** across a disaggregated **TPU Rollout Slice (`v6e-8` Spot)** + **TPU Trainer Slice (`v6e-8` / `v6e-16` Spot)** connected by a per-token `model_version` bounded queue (`max_lag <= 3`) and sub-second `~200 MB` adapter-only weight sync (avoiding `70 GB` `EP -> TP` full-MoE broadcasts!).
   - **`GSPO` (or `DAPO` + `CISPO`) + `TIS`/`OPSM` + Mandatory `Keep Routing` (`route_ids[B, T, 40, 8]`) + Uncensored Sampling (`top_p = 1.0, top_k = -1`)**.
   - **FP32 Gated DeltaNet & PLE state** (`ssm_state_bits == 32`) on both rollout and trainer graphs, gated by `max_t |logp_rollout - logp_train| <= 5e-3`.
   - Group size $G = 8..16$, dynamic zero-variance group skipping (`var == 0` backfilled), correctness-gated tool-efficiency bonus (`b_max = 0.10`), frequent held-out checkpoint gating every `25–50` steps (catching small-pool peak-then-overfit early, as seen in day-0 Qwen 4 `AsyncGRPO` CyberDefense runs where step 50 beat step 100), Schulman `k3` KL ($\beta_{\text{KL}} = 0.01$ against free $s = 0$ LoRA base), followed by `1,000`-step **Stage 6 `blk.40` MTP alignment**.

---

## 8. Phased Implementation Roadmap & Acceptance Gates (M0–M5)

Every milestone follows [`AGENTS.md`](../../../AGENTS.md): `#test`/`#forall` checks before code, zero surviving mutants on `#authority` `.coax` modules, independent numerical oracles, and immediate TPU VM teardown after live hardware gates.

| Milestone | Deliverables | Hardware Target | Strict Acceptance Gate |
| --- | --- | --- | --- |
| **M0: Safetensors Bridge & TPU Forward Parity** | `tpu-qwen4-loader.{h,c}` + `qwen4-tpu-fwd` StableHLO emitter (`HC`, `GDN`, `QSA`, `PLE`, `MoE`, `MTP`) + `qwen4-safetensors-to-gguf.c` round-trip | Mock PJRT + `v5litepod-1` (`2`-layer toy) + `v6e-8` (`40`-layer `Qwen4-35B-A3B`) | `100%` greedy token parity & `max_logit_diff <= 5e-3` across text, `<think>`, XML `<tool_call>`, `T = 4096` QSA sparse gather, and `blk.1` PLE vs. `qwen4/forward-ref.coax`; round-trip GGUF boots cleanly in `psionic-qwen4-serve`. |
| **M1: `#authority` Qwen 4 VJPs & Packing Contracts** | `psionic/lib/post-train/{types,admit,packing,objectives,lora}.coax` + `psionic/lib/qwen4/bwd-{hc-ple,deltanet-qsa,moe-mtp}.coax` | Local CPU (`debug` + `release`, ASan/UBSan) | `0` surviving mutants across all `#authority` files; central finite-difference & Python `f64` oracle parity (`< 1e-6`) on every VJP including packed `doc_id` resets, PLE signed-sqrt `x = 0`, and MoE Routing Replay. |
| **M2: Single-Chip TPU Backward & Optimizer Gate** | `psionic/lib/tpu/{train-admit,qwen4-train-graph}.coax` (`Chunked-WY GDN`, `SplashAttention`, `ragged_dot` MoE, chunked CE+`z-loss`, AdamW/Muon) | Ephemeral `v5litepod-1` / `v6e-1` (`2`-layer `16`-expert `qwen4exp`) | Live TPU step-0 gradient parity (`<= 1e-3` BF16 / `<= 1e-5` F32) vs. CPU oracle; monotonic loss decrease over 50 SFT + 50 GRPO/GSPO steps; exact checkpoint save/resume bit parity; `0 B` HBM leak across donated steps. |
| **M3: `Qwen4-35B-A3B` MoE-LoRA SFT & RPO on `v6e-8` / `v6e-16`** | Full 40-layer `FSDP × EP` Regime A trainer (`qwen4-tpu-train`) + Coax/tool SFT + `10%` general replay + joint `blk.40` MTP loss | Ephemeral `v6e-8` / `v6e-16` Spot (`1–2` hosts) | Live per-device HBM `<= 90%` (`tpu_admit`); `sf_check` mask audit `100%`; held-out Coax/tool benchmark gain beyond Ch 240 noise floor; base math/prose drift within `SF_DRIFT_MAX`; `MTP K=2` `avg_accept >= 70%` after GGUF export on Metal 4 & CUDA. |
| **M4: Disaggregated Async RLVR (`GSPO` + `Keep Routing` + Multi-Harness)** | Disaggregated TPU rollout + trainer pools, per-token `model_version` queue, `CaptureProxy` call-DAG builder, sandboxed `coax check/test/mutate` & Harbor verifiers, Stage 6 MTP alignment | Ephemeral `v6e-8` (rollout) + `v6e-16` / `v5p-16` Spot (trainer) or `v7x-4` Flex | `admit_checker(0, 1, 0)`, `ATIF` capture parity & `exposure_admit` pass; step-0 `logprob_drift <= 5e-3` (`ssm_state_bits == 32`, `top_p == 1.0`); `passed` under Ch 241 across multi-harness Coax/coding & math suites without `effort = off` regression. |
| **M5: `MOPD` Specialist Merge, Self-Distillation & Full-Trunk (`Regime B/C`)** | Multi-teacher `MOPD` + continual self-distillation + `35.9B` full-trunk `FSDP × EP` (`+` optional sparse 16-head PLE scatter) + Part XXX book chapters | `v6e-32` / `v5p-32` Spot or `v7x-8` Flex Start | Promoted Apache-2.0 `OpenAgents-Qwen4-35B-A3B` BF16 Safetensors + `Q4_K_M`/`IQ4_XS`/`UD-IQ2_XS` GGUF release passing full Part XXIV decision, calibration, cross-harness, quantization, and local `psionic-qwen4-serve` throughput gates. |

### 8.1 Shipped Production Baseline (`2026-12-11`) & GPU vs. TPU Dual-Mode Division

- **Live Zero-Python TPU Training & Serving (`psionic@9b32a83b`):**
  - `psionic-qwen4-tpu-train` (`psionic/lib/tpu/qwen4-train-graph.coax`, `psionic/platform/qwen4-tpu-train.cc`) trains all 40 `Qwen4-35B-A3B` layers in `BF16` with `80`-site `FP64` null-space projection (`var_keep = 0.85`, `max||AU||_F = 3.7e-08`) and `#authority bi_split_ipo_dpop` (`46/46` mutants killed) in **`7.76 s/step` on `v6e-8`** (`11.09 / 31.25 GiB` HBM/chip, `0.09s` cached PJRT reload), producing the surgical `L11–L24` `v14_c5_gdn_svd32_L11_24` adapter (`kl_nats = 0.1664`, `gen_top1 = 100%`, `900/900` `#authority` Gate 6 `all_gates_passed` with `0` multi-turn loops).
  - `psionic-qwen4-tpu-serve` (`psionic/lib/tpu/qwen4-serve-graph.coax`, `psionic/platform/qwen4-tpu-serve.cc`) serves `Qwen4-35B-A3B` + hot-loaded PEFT LoRAs with per-row `s8` (`INT8`) MoE experts + `TP=8` `GDN`/`QSA` across `B = 1..128` (`1,920 tok/s` = `$1.64/1M` steady on `v5litepod-8`; `3,239 tok/s` = `$2.22/1M` steady on `v6e-8`, `16/16` `BF16` greedy parity), supervised by `tpu-mode-supervisor.cc` (`33.29s` `TRAIN <-> SERVE` mode flip, `0` lost steps).
- **Why `35B` `BF16` Gradient Updates Run on `v6e-8` While Single-GPU Nodes Serve TEE & Rollouts:**
  - Single-GPU Confidential inference nodes (`1× 80 GB H100` TDX+CC, `1× 96 GB RTX PRO 6000` SEV+CC) compress weights to `Q4_K_M`/`FP8` to unlock `1M`-token `--zdr` context, leaving insufficient VRAM (`~10 GB` on `80 GB` H100 after `~70 GB` `BF16` trunk weights) and `7.4×` less `BF16` compute (`0.99` vs. `7.34 PFLOPS` on `v6e-8`, while an `8×H100` NVSwitch VM costs `~$88/hr` vs. `$25.92/hr`).
  - Idle single-GPU nodes therefore contribute **forward-only RL rollouts and evaluation trajectories** directly inside inference mode (`0s` flip, preserving `--zdr` enclave isolation), while `v6e-8` TPU pods execute `BF16` gradient updates (`7.76 s/step`) during off-peak hours and flip to `SERVE_SPILLOVER` in `< 35s` under traffic spikes (see [`../targets/tpu.md` §7](../targets/tpu.md)).
