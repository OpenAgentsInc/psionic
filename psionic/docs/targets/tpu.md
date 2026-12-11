# Psionic Cloud TPU Backend — `Qwen4-35B-A3B` & `Amazon-FMR/Ergo` 1.1T Target Spec

Architecture, hardware sizing, Coax-first compiler/host boundary, PJRT C API runtime contract, GPU-vs-TPU workload division, and milestone receipts for executing Psionic models — including production `Qwen4-35B-A3B` (`INT8` MoE + `TP=8` `B=1..128` serving, 40-layer `BF16` post-training, and `< 35s` dual-mode `TRAIN <-> SERVE` scheduling) alongside `Amazon-FMR/Ergo` (1.1T total / 55B active MoE) + `Amazon-FMR/Ergo-dspark` (3.24B speculative drafter) and smaller models (`Inkling 2 Mini`, `Clef`, `gpt-oss-20b`) — natively on Google Cloud TPUs with zero shipped Python.

Date: 2026-12-01. Grounded against `origin/main`, live GCP quota/accelerator queries in project `openagentsgemini` (`157437760789`), and [docs/googlecloud/2026-11-11-capacity-update.md](../../../docs/googlecloud/2026-11-11-capacity-update.md).

---

## 1. Repository Baseline & Milestone 1 Status

Psionic's TPU backend extends the existing `{cpu, cuda, metal}` placement and capability model without altering imperative CUDA/Metal paths:

- **Backend & placement enums (Milestone 1 landed):**
  - `TdDevice :: {cpu; cuda; metal; tpu}` ([psionic/lib/tensor-placement.coax](../../lib/tensor-placement.coax))
  - `TiPlacement :: {target; cpu; cuda; metal; tpu}` ([psionic/lib/tensor-ir.coax](../../lib/tensor-ir.coax))
  - `CpBackend :: {none; cpu; cuda; metal; tpu}` ([psionic/lib/serve-capability.coax](../../lib/serve-capability.coax))
  - Legacy imperative CUDA/Metal C runtimes explicitly refuse `tpu` with `absent` rather than silently falling back to CPU.
  - Fleet & Pylon hooks (Milestone 4 landed): `PaDevice.tpu` in [psionic/lib/pytorch-audit.coax](../../lib/pytorch-audit.coax), `"tpu"` family & tier bands (`[32, 96, 512]` GiB) in [psionic/lib/pylon/beacon.coax](../../lib/pylon/beacon.coax), and `#authority` TPU beacon + GCP spend-guard module [psionic/lib/tpu/beacon.coax](../../lib/tpu/beacon.coax).
- **Coax TPU stack (Milestones 1–2):**
  - [psionic/lib/tpu/types.coax](../../lib/tpu/types.coax): per-PJRT-device hardware specs (`v5e`, `v5p`, `v6e`, `v7x`), topology/mesh, dtype, and sharding types.
  - [psionic/lib/tpu/admit.coax](../../lib/tpu/admit.coax): `#authority` per-device 90% HBM & Ergo TP divisibility admission checker (zero surviving mutants).
  - [psionic/lib/tpu/stablehlo.coax](../../lib/tpu/stablehlo.coax): deterministic pmap-style textual StableHLO MLIR primitives & 1-layer bring-up emitters.
  - [psionic/lib/tpu/ergo-graph.coax](../../lib/tpu/ergo-graph.coax): whole-program 2..64-layer Amazon Ergo 1.1T pmap StableHLO emitter (`decode_step_b1` + `prefill_chunk` + ICI collective gate, `stablehlo.while` layer scan, `tf.aliasing_output` KV donation, full attention/QK-Norm/RoPE/NoPE/ring KV, 256/8 router, 8-expert MXFP4 MoE + 36 B F32 `all_reduce`, sharded 262k LM head + distributed global `argmax`).
  - [psionic/platform/tpu-host.h](../../platform/tpu-host.h) & [psionic/platform/tpu-host.c](../../platform/tpu-host.c): thin C11 `dlopen("libtpu.so")` PJRT runtime host compiled directly against the vendored official OpenXLA [pjrt_c_api.h](../../platform/third_party/pjrt_c_api.h) (single- and multi-device replicated/sharded upload, in-place donated execution, canonical row-major multi-dim `ToHostBuffer`).
  - [psionic/platform/tpu-ergo-loader.h](../../platform/tpu-ergo-loader.h) & [psionic/platform/tpu-ergo-loader.c](../../platform/tpu-ergo-loader.c): pure-C11 streaming `mmap` safetensors shard reader & TP-sharded PJRT uploader with precomputed `ErgoResidualGate` & `f64`-derived RoPE tables (zero Python).
- **Ergo reference & live CUDA baseline:**
  - `#authority` math, shard planner, PP wire codec, and GPU kernels live in [psionic/lib/ergo/](../../lib/ergo/) and [psionic/docs/targets/ergo.md](ergo.md).
  - Live 64-layer 1.1T inference baseline on 16× A100-SXM4-40GB (`a2-megagpu-16g`, 640 GB HBM2e @ 24.88 TB/s): `0.51 tok/s` (128-vCPU CPU) → `2.70 tok/s` (PP=16) → `9.77 tok/s` (NCCL TP=16/EP=16) → `15.73 tok/s` (NCCL TP=8/EP=8×PP=2) → `77.4 tok/s` (single-process NV12 direct-P2P TP=16) → `125.9 tok/s` (Tensor Core BF16 + DSpark).

---

## 2. Live GCP TPU Quota & Hardware Sizing (`openagentsgemini`)

`tpu.googleapis.com` is enabled in project `openagentsgemini` (`157437760789`). **Critical modeling contract:** XLA/PJRT meshes, collectives (`replica_groups`), admission budgets, and TP sharding operate over **PJRT addressable devices**, not raw physical chips. In particular, **TPU v7x (Ironwood)** exposes **2 independent PJRT addressable devices per physical chip** (`96 GiB` HBM3E and `3.69 TB/s` per device, totaling `192 GiB` and `7.38 TB/s` per chip), whereas TPU v5p combines 2 TensorCores into 1 MegaCore PJRT device per chip (`95 GiB`).

| TPU Family | Live Quota (`openagentsgemini`) | PJRT Devices / Chip | HBM / PJRT Device (Nominal) | HBM BW / Device (Chip) | MXU Dim | Native Matrix Precision | Interconnect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TPU v7x (Ironwood)** | **64 chips** (`us-central1-c`, **DWS Flex Start**; see [2026-11-11-capacity-update.md](../../../docs/googlecloud/2026-11-11-capacity-update.md)) | **2** (`cores_per_chip=2`) | **96 GiB** HBM3E (`192 GiB`/chip) | **3.69 TB/s** (`7.38 TB/s`/chip) | **256×256** | BF16, **FP8** (see §4 Problem A for UE8M0 range caveat) | 3D ICI torus |
| **TPU v5p** | **384 on-demand / 1,024 Spot** TensorCores per zone (10 zones) | **1** MegaCore (`cores_per_chip=2`) | **95 GiB** HBM2e (`96 GiB` raw − 1 GiB sys) | **2.76 TB/s** | **128×128** | BF16 / INT8 | 3D ICI torus (4,800 Gbps/chip) |
| **TPU v6e (Trillium)** | **512 on-demand / 1,536 Spot** chips per zone (37 zones; some zones permission-gated) | **1** (`cores_per_chip=1`) | **32 GiB** HBM2e (~31.25 GiB allocatable) | **1.64 TB/s** | **256×256** | BF16 / INT8 | 2D ICI torus |
| **TPU v5e (`v5litepod`)** | **512 on-demand / 1,536 Spot** chips per zone (44 zones) | **1** (`cores_per_chip=1`) | **16 GiB** HBM2e | **0.82 TB/s** | **128×128** | BF16 / INT8 | 2D ICI torus |

### Sizing for `Amazon-FMR/Ergo` (1.1T Total / 55B Active)

Checkpoint footprint ([psionic/docs/targets/ergo.md](ergo.md)):
- **Base checkpoint (`Amazon-FMR/Ergo`):** `625,993,710,592` B (**626 GB** / **583 GiB**) — MXFP4 routed experts + BF16/F32 attention, dense layer 0, shared experts, router, norms, embeddings, and 262k LM head.
- **Active weights read per single token (`B=1`):** `~55.5 GB` across 64 layers (`~18.1 GB` routed MXFP4 experts ≈ **30%** of decode bytes + `~37.4 GB` attention/shared/dense/router) + `4.3 GB` LM head = **`~59.8 GB/token`**.
- **Speculative drafter (`Amazon-FMR/Ergo-dspark`):** `6.48 GB` BF16 (5-layer Qwen3, `block_size = 8`, taps layers `[1, 16, 31, 46, 61]`, rank-256 vanilla Markov head + confidence head).

#### Honest DSpark (`block_size = 8`) Speedup Model (~2×, Not 3–5×)

Speculative verification of `B=8` draft tokens amortizes the ~70% non-routed weights (attention, shared expert, dense layer 0, LM head) completely, **but does not amortize sparse routed MoE experts 8×**:
- At `B=1`, each MoE layer reads 8 active experts (`~287 MB/layer`, `~18.1 GB` across 63 layers ≈ 30% of decode bytes).
- At `B=8`, 8 tokens independently pick `top_k=8` out of 256 experts, activating **~30–55 distinct experts per layer** (`~4–6.5×` more routed bytes, `~70–115 GB` across 63 layers).
- Total HBM weight bytes per 8-token verify step jump from `~60 GB` to **`~135 GB` (~2.3× verify byte amplification)**, plus the `6.5 GB` drafter forward overhead.
- With ~4.5–5.5 accepted tokens per verify step, net realized speedup over `B=1` is realistically **`~1.8–2.2×` (~2×)** rather than 3–5×.

| Recommended Slice | PJRT Devices / Chips / Hosts | Total HBM (Per-Device) | Agg. HBM BW | Safe KV Budget (90% Ceiling, Sharded DSpark) | `B=1` BW Ceiling | Realistic Projected `B=1` / With DSpark (~2×) |
| --- | --- | --- | --- | --- | --- | --- |
| **TPU v7x-4 (Ironwood)** *(single-host burst/bench)* | **8 devices** (`TP=8`) / 4 chips / **1 host** | **768 GiB** (`96 GiB`/dev) | **29.5 TB/s** | **~40 GB total** (`~5 GB`/dev ≈ **~1 full 1M seq** FP8 KV) | ~493 tok/s | **140–220 tok/s** / **~280–420 tok/s** |
| **TPU v7x-8 (Ironwood)** *(multi-user 1M KV)* | **16 devices** (`TP=16`) / 8 chips / 2 hosts | **1.54 TiB** (`96 GiB`/dev) | **59.0 TB/s** | **~700+ GB total** | ~986 tok/s | **250–380 tok/s** / **~480–720 tok/s** |
| **TPU v5p-16** *(smallest on-demand/Spot slice)* | **8 devices** (`TP=8`) / 8 chips / 2 hosts | **760 GiB** (`95 GiB`/dev) | **22.1 TB/s** | **~32–40 GB total** (`~4–5 GB`/dev) | ~370 tok/s | **100–160 tok/s** / **~200–310 tok/s** |
| **TPU v5p-32** | **16 devices** (`TP=16`) / 16 chips / 4 hosts | **1,520 GiB** (`95 GiB`/dev) | **44.2 TB/s** | **~700+ GB total** | ~739 tok/s | **180–280 tok/s** / **~350–540 tok/s** |
| **TPU v6e-32 (Trillium)** | **32 devices** (`TP=32`) / 32 chips / 4 hosts | **1,024 GiB** (`32 GiB`/dev) | **52.5 TB/s** | **~160–240 GB total** (4× KV head replication) | ~876 tok/s | **180–280 tok/s** / **~350–540 tok/s** |

#### Honest Per-Device KV Headroom on `v7x-4`
- Each of the **8 PJRT addressable devices** on `v7x-4` has `96 GiB` (`103.1 GB`) nominal HBM, with a slightly lower user-allocatable ceiling reported live by `PJRT_Device_MemoryStats` (`bytes_limit`, typically ~92–94 GiB after `libtpu` system reserve).
- At the 90% admission ceiling (`~86.4 GiB` / `~92.8 GB` nominal per device): sharded Ergo weights take `78.25 GB` (`72.88 GiB`), sharded DSpark takes `0.81 GB` (replicated DSpark `6.48 GB`/dev would exceed 90% with 40 GB KV + 4 GB scratch), and XLA scratch reserves `~4–6 GB`/dev — leaving **`~5 GB/device` (`~40 GB` total across 8 devices)** for KV cache.
- Because Ergo has 16 global NoPE layers (`16 × 2 × 8 × 128` elements/token = `32 KiB/token` in FP8 KV, `64 KiB/token` in BF16 KV) plus 48 local `W=512` layers (`~96 MiB`), `~40 GB` total KV cache holds **~1 full 1M-token sequence** (in FP8 KV; ~600K tokens in BF16 KV), not large multi-user 1M concurrency. Always query live allocatable HBM via `PJRT_Device_MemoryStats` and pass it into `tpu_admit` (`hbm_per_device_bytes`).

#### Honest DWS Flex Start Pricing & Capacity Reality
- Our **64-chip Ironwood (`v7x`) quota** in `us-central1-c` is **DWS Flex Start** — queued, finite-duration capacity designed for **burst, benchmark, and batch workloads**, not guaranteed always-on production serving (always-on production requires reserved capacity commitments).
- At ~$6/chip-hr (`~$24/hr` for a 4-chip `v7x-4` slice), the standing `$1,500/month` budget in [docs/googlecloud/2026-11-11-capacity-update.md](../../../docs/googlecloud/2026-11-11-capacity-update.md) funds **~62 hours/month** of `v7x-4` (~2 hr/day), whereas 24/7 continuous `v7x-4` operation would cost `~$17,500/month`. Develop and verify Milestone 1 on cheap single-chip `v6e-1` / `v5litepod-1` VMs and stop/delete TPU VMs immediately after every measurement.

---

## 3. Architectural Design: Coax-First Native TPU Stack (Zero Shipped Python)

Cloud TPUs are **whole-program XLA machines** accessed via `libtpu.so`'s **OpenXLA PJRT C API** (`pjrt_c_api.h`), which compiles **StableHLO MLIR** (with optional **Mosaic TPU** custom calls) into compiled TPU executables and runs them over ICI.

This maps cleanly onto Psionic's Coax-first rule (`AGENTS.md`): **Coax owns the IR, sharding plan, admission policy, and StableHLO emission; a thin C11 host owns only `dlopen("libtpu.so")`, `CompileOptionsProto` serialization, and PJRT buffer/execute calls.** Zero Python or JAX is shipped in production.

```text
  psionic/lib/ergo/*.coax        (#authority model math, sharding plan, KV layout)
            │
            ▼
  psionic/lib/tpu/
    ├── types.coax               (TpChipSpec per PJRT device, TpuTopology, TpuMesh, TpuBudget)
    ├── admit.coax               (#authority per-device 90% HBM & TP divisibility admission)
    ├── stablehlo.coax           (deterministic pmap-style textual StableHLO MLIR emitter)
    └── ergo-graph.coax          (Milestone 2: whole-program 64-layer B=1 & B=8 verify + DSpark)
            │   emits pure pmap StableHLO MLIR (+ Milestone 3 Mosaic custom_call ops)
            ▼
  psionic/platform/tpu-host.{h,c}  (Firm reason: 5 — thin C11 dlopen("libtpu.so") PJRT wrapper)
            │   includes vendored psionic/platform/third_party/pjrt_c_api.h (Apache-2.0)
            │   GetPjrtApi() -> PJRT_Client_Create -> MemoryStats -> Compile -> ExecuteAsync
            ▼
  libtpu.so  ──►  XLA / pmap / Mosaic TPU compiler  ──►  TPU HBM + 256×256 MXU/VPU + ICI Torus
```

### 3.1 Coax & Psionic Type / Placement Extensions

1. **Backend enums** (explicit refusal when `libtpu.so` is absent — no silent CPU fallback, matching `PC_ABSENT`/`PM_ABSENT` in [psionic/INVARIANTS.md](../../INVARIANTS.md)):
   - `TdDevice.tpu`, `TiPlacement.tpu`, `CpBackend.tpu`.
2. **Admission (`psionic/lib/tpu/admit.coax`, `#authority`):**
   - Models `TpuTopology` in **PJRT addressable devices** (`devices`, `hosts`, `mesh`), enforces whole-chip alignment (`devices % devices_per_chip == 0`) and `devices / hosts <= devices_per_host`.
   - Accepts live allocatable HBM from `PJRT_Device_MemoryStats` (`hbm_per_device_bytes > 0`) or falls back to nominal per-device HBM (`16 GiB` v5e, `95 GiB` v5p, `32 GiB` v6e, `96 GiB` v7x).
   - Proves per-device `weights + kv + dspark + scratch <= 90%` of per-device HBM and proves `tp_ways` divides `q_heads=64`, `hidden=8192`, `moe_inter=4096`, `vocab=262144` (plus clean KV head sharding/replication on `kv_heads=8`). All Ergo dimensions divide cleanly by `TP=8` (`v7x-4`, `v5p-16`) and `TP=1` (`v6e-1`, `v5e-1`).

### 3.2 Thin C11 PJRT Host (`psionic/platform/tpu-host.{h,c}`)

Directly mirrors `psionic/platform/cuda-host.{h,c}` (`dlopen` driver, zero build-time vendor SDK link requirement):

- **Vendored official ABI header:** Includes `psionic/platform/third_party/pjrt_c_api.h` verbatim from OpenXLA (`openxla/xla`, Apache-2.0) — zero hand-transcribed PJRT struct layouts. Always sets `struct_size = *_STRUCT_SIZE` and validates `api->struct_size >= PT_API_MIN_STRUCT_SIZE` + `major_version == 0`.
- **Library discovery:** `dlopen` order: `OA_LIBTPU_PATH` → `TPU_LIBRARY_PATH` → `/lib/libtpu.so` → `libtpu.so`. Missing library, symbol, or addressable devices returns `PT_ABSENT` cleanly.
- **Live memory discovery:** Calls `PJRT_Device_MemoryStats` (`pt_device_memory_stats_full`) during `pt_open` to capture real user-allocatable HBM (`bytes_limit`), gracefully returning `PT_UNIMPLEMENTED` if a runtime does not implement memory stats.
- **Real `CompileOptionsProto` protobuf serialization:** `pt_serialize_compile_options` emits valid proto3 wire bytes for `xla::CompileOptionsProto` (`executable_build_options { device_ordinal: -1, num_replicas: N, num_partitions: 1, use_spmd_partitioning: false, device_assignment: ... }`) so `libtpu.so`'s `PJRT_Client_Compile` receives a consistent pmap configuration rather than empty/default options.
- **Serialization disk cache:** `pt_executable_serialize` / `pt_executable_deserialize_and_load` cache compiled executables under `~/.openagents/cache/tpu-xla/` for warm restarts (gracefully handling `PT_UNIMPLEMENTED` if unsupported by a plugin).
- **Non-blocking & synchronous execution:** `pt_execute_async` returns immediately with optional per-device `PtEvent` handles (`pt_event_is_ready`, `pt_event_await`, `pt_event_destroy`) so multi-step decode loops pipeline host prep with TPU execution without stalling on every step; `pt_execute` provides a synchronous wrapper for single-step calls.

### 3.3 Whole-Program pmap-Style StableHLO Graph (`psionic/lib/tpu/stablehlo.coax`)

Because our TP sharding layout is explicit per addressable device (identical program on each replica with local weight shards and explicit ICI collectives), Milestone 1–2 emit **clean pmap-style StableHLO**:
- `mhlo.num_replicas = N`, `mhlo.num_partitions = 1`, `use_spmd_partitioning = false` (no conflicting `mhlo.num_partitions` without `mhlo.sharding`).
- Cross-replica collectives use plain `replica_groups = dense<[[0, 1, ..., N-1]]> : tensor<1xNxi64>` with no `channel_handle` and no `use_global_device_ids`.
- When `N == 1` (`v6e-1`, `v5e-1`), cross-device collectives are omitted completely.

Emit **three compiled executables** for Milestone 2–3 (sharing persistent HBM weight & KV buffers via buffer donation):
1. **`prefill_chunk` (`B = 128` or `256` tokens):** Fills all 64 layers' KV caches + captures the 5 DSpark tap tensors (`layers [1, 16, 31, 46, 61]`) at high MXU utilization.
2. **`decode_step_b1` (`B = 1` token):** Single-token lossless decode across all 64 layers + sharded 262k LM head + global `argmax` in one PJRT execute call.
3. **`verify_step_b8` (`B = 8` tokens) + `dspark_draft_b8`:** Batched 8-token Ergo verification pass paired with the 5-layer `Ergo-dspark` draft + rank-256 Markov head executable.

#### Exact Sharding Layout (Full TP across All PJRT Devices — Zero EP Straggler Imbalance)

- **Mesh:** 1D pmap replica mesh `["tp": N]` (`N = 8` on `v7x-4` and `v5p-16`, `N = 16` on `v7x-8` and `v5p-32`, `N = 32` on `v6e-32`, `N = 1` on `v6e-1`/`v5e-1`).
- **Attention:** `wqkv` row-sharded by Q/KV heads (`64/N` Q heads + `8/N` KV heads for `N <= 8`, 1 KV head replicated `N/8`× for `N > 8`), `wo` column-sharded → cross-replica `stablehlo.all_reduce` (16 KB BF16 over ICI).
- **Norms & `ErgoResidualGate`:** Precompute `branch_gate = sigmoid(w)` and `residual_gate = sqrt(1 + bg) * exp(-0.5 * softplus(w))` at weight-load time (`float32` constants) so XLA lowers the gate to a fused VPU FMA (`bg * post + rg * x`).
- **Hybrid NoPE / Local RoPE Attention:** 16 global NoPE layers (`(l + 1) % 4 == 0`) + 48 local sliding-window (`W = 512`) interleaved RoPE layers (`f32` table precomputed from `f64` `theta = 1e6`).
- **MoE (`256` experts, `top_k = 8`, `moe_inter = 4096`):**
  - Router: `gate_kernel` (`[256, 8192]` BF16) + `router_bias` (`[256]` F32) → `sigmoid` + bias-only `top_k=8` + normalized weights × `sqrt(8)`.
  - **`up_proj` (`[256, 4096/N, 8192]` MXFP4):** Dynamic-slice active experts → `ReLU²` → `stablehlo.all_gather`.
  - **`down_proj` (`[256, 8192/N, 4096]` MXFP4):** Row-sharded alongside `expert_output_norm [256, 8192/N]` → local partial sum-of-squares → `stablehlo.all_reduce` of `[b]` F32 → exact distributed per-expert RMSNorm + weighted combine → `stablehlo.all_gather` into `post_ffn_norm` + `ErgoResidualGate`.
- **LM Head:** `output.weight [262144/N, 8192]` BF16 → local `argmax` → cross-replica `all_gather` of `N` `(val, idx)` pairs → global `argmax`.

---

## 4. The Two Hard TPU Kernel Problems (and Concrete Solutions)

### Problem A: MXFP4 (`E2M1` + `UE8M0` block=32) on TPUs Without Native FP4 MXUs

- **Hardware reality:** TPU v5e, v5p, v6e (Trillium), and v7x (Ironwood) do **not** have native FP4 MXU instructions (v5e/v5p/v6e have BF16/INT8 MXUs; v7x Ironwood adds native FP8 MXUs).
- **Why storing unpacked BF16 in HBM does not work:** Unpacking `626 GB` MXFP4 to BF16 expands the checkpoint to `~2.22 TB` (3.5× larger, 3.5× slower decode). Weights **must stay packed as `U8` (`[256, rows, cols/2]`) + `UE8M0` `U8` scales (`[256, rows, cols/32]`) in HBM**.
- **FP8 `E4M3FN` range limitation vs `UE8M0` scales (critical Ironwood caveat):**
  - `UE8M0` block scales span `2^-127 .. 2^+127` (an 8-bit exponent matching F32 and BF16), whereas Ironwood's native FP8 `E4M3FN` format has only a 4-bit exponent (max finite `448.0`, min normal `2^-6`, min subnormal `2^-9`).
  - **FP8 is NOT a free drop-in fold for `E2M1 × UE8M0`:** folding `UE8M0` scales directly into `E4M3FN` weights before an FP8 MXU multiply overflows or underflows whenever a block's scale lies outside `~2^-6 .. 2^+6`.
  - Consequently, Milestone 1–3 decode uses **BF16 unpack in VMEM/VPU → BF16 MXU** (BF16 shares the exact 8-bit exponent range of `UE8M0`, and `B=1` / `B=8` decode is HBM-bandwidth-bound, not MXU-FLOPS-bound). Using Ironwood's FP8 MXU for compute-bound prefill requires keeping unscaled `E2M1` values (`±0..6`, exact in `E4M3FN`) and performing **per-32 block-scaled FP8 accumulation** in Mosaic TPU (multiplying each 32-element sub-tile accumulator by its `UE8M0` scale in F32 on the VPU).
- **Two-stage implementation path:**
  1. **Stage 1 — Pure StableHLO VPU Unpack (Milestone 1–2 Bring-up & Bit-Exact Oracle):**
     - Unpack nibbles via `stablehlo.and` / `stablehlo.shift_right_logical` + 16-entry F32 LUT `stablehlo.gather`, decode `UE8M0` via `bitcast_convert(u32(scale) << 23)`, multiply in F32, cast to `bf16`, and feed `stablehlo.dot_general` (`bf16 × bf16 → f32`).
  2. **Stage 2 — Mosaic TPU Fused MXFP4-to-BF16 (or Block-Scaled FP8) Kernel (`tpu.custom_call`, Milestone 3):**
     - Async DMA (`tpu.enqueue_dma`) double-buffers packed `U8` + `UE8M0` tiles into VMEM, unpacks nibbles on the VPU directly into MXU operand registers (`bf16`, or unscaled `f8E4M3FN` with per-32 F32 block scaling), and accumulates `f32` in MXU tiles without ever writing dequantized weights to HBM — targeting >75% of HBM3E bandwidth on `v7x-4`.

### Problem B: Sparse MoE (`256` Experts, `top_k = 8`) & Systolic Array (`128×128` / `256×256`) Efficiency

- Iterating over 256 experts with masks wastes 32× HBM bandwidth. The graph indexes only the active expert IDs (`stablehlo.dynamic_slice` on expert axis 0 for `B=1`, or sorted token-grouped `gmm` / `ragged_dot` Mosaic kernel for `B=8` DSpark verification and multi-user batching).
- TPU v5e/v5p use `128×128` MXUs; **TPU v6e (Trillium) and TPU v7x (Ironwood) use `256×256` MXUs**. A single `256×256` MXU takes the same systolic cycle count for `B=8` as for `B=1`, so `verify_step_b8` gets attention/shared/LM-head compute essentially for free, while routed MoE bytes grow ~2.3× overall — yielding the honest **~2×** net DSpark speedup above.

---

## 5. Phased Implementation Plan & Acceptance Gates

### Milestone 0 — Capacity & Oracle Check (Done / Ongoing)
- Verified live GCP quotas in `openagentsgemini` (64-chip Ironwood `v7x` DWS Flex Start in `us-central1-c`, 384/1,024 v5p, 512/1,536 v6e, 512/1,536 v5e).
- Confirm DWS Flex Start reservation window and chip-hour rate before scheduling bounded `v7x-4` Milestone 2 benchmarks.

### Milestone 1 — Coax Placement + Thin PJRT C Host + Live TPU Bring-Up Gate (**PASSED 2026-12-01**)
- Extended `TdDevice`, `TiPlacement`, `CpBackend` with `tpu`; implemented `psionic/lib/tpu/{types,admit,stablehlo}.coax` with per-PJRT-device sizing, pmap-style StableHLO emission, and zero surviving mutants on `admit.coax`.
- Vendored official OpenXLA `psionic/platform/third_party/pjrt_c_api.h` (`openxla/xla@7569bb963f90`, PJRT C API `0.120`) and implemented `psionic/platform/tpu-host.{h,c}` (`dlopen("libtpu.so")`, real `CompileOptionsProto` protobuf serialization, `PJRT_Device_MemoryStats` with graceful `UNIMPLEMENTED` fallback, non-blocking `pt_execute_async` + `pt_event_await`, serialize/deserialize cache).
- **Live Cloud TPU Gate Receipt (`psionic/tests/tpu_live_m1_gate.c`, pure C11 + Coax, zero Python, executed on `v5litepod-1` / `TPU v5 lite` in `europe-west4-b` with `libtpu 0.0.21`, PJRT API `0.75`, `cl/795515814`):**
  - `PJRT_Device_MemoryStats`: `16,909,336,064 B` (`15.75 GiB`) live user-allocatable HBM (out of `16.00 GiB` physical); admitted via Coax `tpu_admit`.
  - **Gate 1 (F32 `smoke_add` + `pt_execute_async` + `PJRT_Executable_Serialize`/`DeserializeAndLoad`):** `compile=0.023s`, `exec=0.537ms`, `max_abs_diff=0.00e+00`, serialized `39,901 B`, deserialize `<1ms`, `deser_diff=0.00e+00`.
  - **Gate 2 (F32 Ergo `RMSNorm + ResidualGate`, `H=8192`):** `compile=0.036s`, `exec=0.633ms`, `max_abs_diff=4.77e-07` (threshold `<= 1e-4`).
  - **Gate 3 (MXFP4 `E2M1` + `UE8M0` unpack `[512x8192] -> bf16`):** `compile=0.266s`, `exec=2.827ms`, `max_abs_diff=0.00e+00`, `0` bit mismatches across 4,194,304 elements.
  - **Gate 4 (Ergo Layer 0 Dense, exact 1.1T dims `H=8192, D=32768`, `1.25 GiB` BF16):** `compile=0.212s`, `cold=40.687ms`, `median=1.898ms` (~707 GB/s ≈ 86% of v5e 820 GB/s HBM peak), `max_abs_diff=4.29e-03` vs CPU F32 oracle (threshold `<= 1e-2`).
  - **Gate 5 (Ergo Layer 1 MoE, exact 1.1T dims `E=256, H=8192, M=4096, S=8192`, `8.75 GiB` packed MXFP4 + BF16 shared):** host upload `0.97s` (`9.66 GB/s`), `compile=1.127s`, `median=3.335ms`, `max_abs_diff=1.94e-06` vs CPU F32 oracle (negative control switching `active_e` 7→0: `max_abs_diff=1.5899`).
  - Note on `v6e-1` availability during bring-up: existing `v6e-1` VMs in `asia-northeast1-b` and probed `v6e-1` zones (`us-east5-a/b`, `us-south1-a`, `us-west1-c`, `europe-west4-a`, `us-central1-a`) returned `RESOURCE_EXHAUSTED` (and `us-east1-d`/`us-central1-b` returned `PERMISSION_DENIED`), so the live M1 gate ran on an ephemeral `v5litepod-1` in `europe-west4-b`, which was deleted immediately after verification.

### Milestone 2 — Full 64-Layer Amazon Ergo 1.1T Whole-Program Engine + Live Multi-Chip TPU Gate (**ENGINE & LIVE `TP=4` GATE PASSED 2026-12-01; 626 GB 64-layer `v7x-4`/`v5p-16` checkpoint run pending capacity**)
- Implemented `psionic/lib/tpu/ergo-graph.coax` (22/22 Coax `#test`/`#forall` checks): whole-program pmap StableHLO emitters (`decode_step_b1`, `prefill_chunk`, standalone ICI collective test) with constant 47-arg / 6-output `@main` ABI, `tf.aliasing_output` buffer donation on all 4 KV caches (`k_local`, `v_local`, `k_global`, `v_global`), `stablehlo.while` scan over MoE layers `1..n_layers-1`, `stablehlo.if` local-RoPE (`W=512` ring cache) / global-NoPE dispatch, 256/8 sigmoid+bias router (`stablehlo.sort` + `gather` + `sqrt(8)`), statically unrolled active-expert MXFP4 helpers (`@ergo_moe_up_one`, `@ergo_moe_dn_one`, `@ergo_moe_routed_tok`), single `(K+1)*4B` (`36 B` at `B=1, K=8`) F32 `all_reduce` distributed per-expert + shared RMSNorm, sharded 262k LM head + distributed global `argmax`, `HIGHEST` precision on F32 attention/combine `dot_general`, and `stablehlo.optimization_barrier` separating MXFP4 `down_proj` from the vectorized sum-of-squares reduction.
- Extended `psionic/platform/tpu-host.{h,c}` with multi-device replicated/sharded upload, `pt_execute_replicated` in-place donated KV handle swapping, `pt_buffer_is_deleted`, and explicit canonical row-major `PJRT_Buffer_MemoryLayout` on multi-dim `pt_download_buffer` (verified under `-Wall -Wextra -Werror` + ASan/UBSan against `tpu_mock_pjrt.c`).
- Implemented `psionic/platform/tpu-ergo-loader.{h,c}` (pure-C11 streaming `mmap` safetensors shard reader & TP-sharded PJRT uploader streaming large MXFP4 tensors one device at a time; verified bit-exact across 8 mock PJRT devices in `psionic/tests/tpu_ergo_loader_test.c` under ASan/UBSan).
- **Live Multi-Chip Cloud TPU Gate Receipt (`psionic/tests/tpu_live_m2_gate.c`, pure C11 + Coax, zero Python, executed on ephemeral `v5litepod-4` 2×2 = 4 chips = `TP=4` in `us-south1-a`, `libtpu` PJRT API `0.75`, `TFRT TPU v5 lite`, `cl/795515814`, `15.75 GiB/dev`; VM deleted immediately after verification):**
  - **Gate 1 (Live `TP=4` ICI `all_reduce` + `all_gather` + `replica_id` + serialize/deserialize):** `compile=0.045s`, `ser=133,961 B`, `deser=0.001s`, `exec=1.412ms`, `ar_diff=4.77e-07`, `ag_diff=0.00e+00`, exact `replica_id == 0..3`.
  - **Gate 2 (End-to-End 4-Layer `TP=4` Ergo Decode `t=0..5`, `W=4` ring wraparound + Layer 3 Global NoPE + 256/8 Router + 8-Expert MXFP4 MoE + 36 B F32 `all_reduce` + Sharded LM Head + Global `argmax` + Donated KV):** streamed 4-layer 256-expert safetensors checkpoint (`38.76 MiB/dev` in `0.11s`), `compile=2.596s`, `ser=11,228,784 B`, `deser=0.057s`, `cold=31.04ms`, `warm median=7.23ms`, **6/6 exact greedy token parity** vs pure C11/Coax CPU F32 oracle (`max_logit_diff=2.29e-03`), **zero HBM growth across donated steps (`t0=50,457,088 B == t5=50,457,088 B`)**.
  - **Gate 3 (Chunked `prefill_chunk` `B=3` + Donated KV Handoff → Decode `t=3..5`):** `compile=2.686s`, `prefill=40.50ms`, **6/6 exact greedy token parity** (`max_logit_diff=7.18e-03`).
  - **Gate 4 (Exact 1.1T Dimensions `H=8192, Q=64, KV=8, D=128, dense=32768, moe=4096, shared=8192, E=256, K=8, V=262144, W=512, L=2` Scanned `TP=4` XLA Compile + Cache):** `mlir=67,691 B`, `compile=2.439s`, `ser=6,694,462 B`, `deser=0.075s`.
  - **Live TPU Compiler & Runtime Findings Resolved in M2:**
    1. `libtpu cl/795515814` miscompiled multi-output MXFP4-unpack `dot_general` + `reduce(x*x)` fusion on 128-wide MXU tiles (corrupting both `ed` and `sq` when fused). Isolating `@ergo_moe_dn_one` and emitting `stablehlo.optimization_barrier` before vectorized `[K, h_loc]` norm/sq eliminated the bug completely (dropping logit diff from `3.76e-1` to `3.33e-4`).
    2. `PJRT_Buffer_ToHostBuffer` with `host_layout == NULL` returns multi-dim buffers in TPU device layout (e.g., transposing `U8[3,256,128,8]` to `[3,256,8,128]`). `pt_download_buffer` now queries `PJRT_Buffer_Dimensions` and passes explicit row-major `PJRT_Buffer_MemoryLayout_Tiled`.
    3. XLA inserted `{2,3,1,0}` layout copies (`copy(Arg_36)`, `copy(Arg_38)`) for 4D `U8` MXFP4 arguments on `v5litepod-4` (limiting Gate 4 to `L=2` inside 15.75 GiB/dev HBM). Milestone 3 will query compiled argument layouts via PJRT so weights upload directly in XLA's preferred device layout with zero HBM copy overhead.
- **Remaining M2 Checkpoint Run (Requires `v7x-4` / `v5p-16` ≥95 GiB/dev):** Generate 150 tokens on the full 64-layer 626 GB `Amazon-FMR/Ergo` checkpoint live on `v7x-4` or `v5p-16` with exact token-for-token greedy parity against `psionic/platform/ergo-tp16-fast.cu` and record live `tok/s`.

### Milestone 3 — Full 64-Layer Amazon Ergo 1.1T Live Inference + Compiled-Layout Upload + Hybrid `TP_attn × EP_moe` + TPU DSpark + OpenAI SSE `--serve` (**PASSED LIVE 2026-12-03 on `v5p-256` & Trillium `v6e-128`, ZERO PYTHON**)
- **Whole-Program Hybrid `TP_attn × EP_moe` + DSpark Dynamic Beam Speculative Tree (`psionic/lib/tpu/ergo-ep.coax`, 24/24 Coax `#test`/`#forall` checks):**
  - Hybrid `TP_attn × EP_moe` sharding across `ep_ways` global PJRT replicas (`E_loc = 256 / ep_ways` lossless `2^6`-biased `f8E5M2` NN experts with complete local F32 per-expert RMSNorm over full `H=8192`, `f8_ovf=0`, overlapped shared-expert `AR_tp_attn`, and a single global `AR_ep`).
  - Unrolled straight-line 63-layer static Ergo EP tree verifier + static MoE weight slicing (`up_f8`/`dn_f8`) + unrolled 5-layer static DSpark drafter — eliminating `stablehlo.while`, `stablehlo.if(is_glob)`, `stablehlo.if(is_tap)`, and 4D KV `dynamic_update_slice` so XLA's Latency-Hiding Scheduler prefetches next-layer weights behind ICI collectives.
  - Native 32-bit `F32+I32` sharded top-K + exact global log-softmax (zero `ui64` emulation) and dynamic beam speculative trees (`8:1`, `32:1`, `32:2`, `64:1`, **2-leaf batched Block-2 `64:2`**, `64:3`, `128:1`, `128:2`).
  - Compiled-layout zero-copy weight upload via vendored `psionic/platform/third_party/pjrt_c_api_layouts_extension.h` (`PJRT_Executable_GetParameterLayouts`), pinning all companion executables (`decode_b1`, `prefill_b64`, `prefill_b8`) to the exact compiled MoE device layout (`{3,2,1,0:T(32,128)(4,1)}`).
  - 2D/3D snake-torus device-order remapping in `psionic/platform/tpu-host.c` (`pt_exec_slot_to_client_map` via `PJRT_LoadedExecutable_AddressableDevices`), fixing multi-host row-reversed snake torus execution on Trillium `v6e-128` and `v6e-256`.
  - Zero-Python serving binary `psionic/platform/ergo-tpu-serve.cc` (pure C++14 + C11 + Coax, sharing `psionic/platform/ergo-serve.h` HF BPE tokenizer, exact Ergo `chat_template.jinja`, `<ctrl1>/<ctrl2>` reasoning, `<ctrl3>/<ctrl4>` tool calls, `GET /health`, `GET /v1/models`, streaming `POST /v1/chat/completions` with `usage` + `psionic_metrics`).
- **Live Cloud TPU Receipt A — `v5p-256` (`us-central1-a`, 128 MegaCores / 32 hosts, `4×4×8` 3D torus, `TP=16, EP=128, F32 AR`, full 64-layer `Amazon-FMR/Ergo` rev `5700ec7df58ec686f71aff5705e640c03aa530f9` + 5-layer `Ergo-dspark`, ZERO PYTHON; slice deleted immediately after verification):**
  - Live HBM: `11.93 / 95.73 GiB` per MegaCore (`f8_ovf=0`, 0 B KV growth).
  - **Peak F32 Exact-Parity Throughput:** **`335.23 tok/s`** (`fib_150`, `32:2`, `20.20 ms/cyc`, `avg_accept=5.77`, `avg_emit=6.77`, **`150/150` exact greedy match vs `B=1` PASS**); **`326.21 tok/s`** (`fib_150`, `64:2`, `22.84 ms/cyc`, `avg_emit=7.45`, **`150/150` PASS**); **`224.41 tok/s`** (`c11_200`, `64:2`); **`211.32 tok/s`** (`fib_150_think`, `64:2`); **`303.98 tok/s`** (`fib_150`, `8:1`, `15.81 ms/cyc`, **`150/150` PASS**); `B=1` reference **`80.77 tok/s`** (`12.38 ms/cyc`).
  - **4K / 8K / 16K Long-Context + Turn-2 KV Prefix Reuse (`64:3`, F32 AR):** 4K (`4,751` tok): `1,515 tok/s` prefill, `120.45 tok/s` gen, Turn-2 `85.7 ms` TTFT (`4,744/4,763` cached); 8K (`9,438` tok): `1,509 tok/s` prefill, `170.01 tok/s` gen, Turn-2 `93.5 ms` TTFT; 16K (`18,855` tok): `1,452 tok/s` prefill, `97.21 tok/s` gen, Turn-2 `136.1 ms` TTFT (`18,848/18,867` cached).
  - **Gate C Live OpenAI HTTP SSE (`--serve`):** `[gateC] LIVE_HTTP_SSE_PASS` (`ttft_ms: 85.55`, `dspark_active: true`, real `reasoning_content`, `usage`, `psionic_metrics`, `[DONE]`).
- **Live Cloud TPU Receipt B — Trillium `v6e-128` (`us-east1-d`, 128 chips / 32 hosts, `8×16` 2D torus, `256×256` MXU, `libtpu cl/1032394111`, PJRT `v0.119`, `TP=16, EP=128`, full 64-layer `Amazon-FMR/Ergo` + 5-layer `Ergo-dspark`, ZERO PYTHON; slice deleted immediately after verification):**
  - Live HBM: `11.93 / 31.24 GiB` per chip (`f8_ovf=0`, `15.45s` RAM reload). (Also compiled & loaded live on 256-chip `v6e-256` at `7.99 / 31.24 GiB` HBM with `E_loc=1` in `14.14s`.)
  - **Peak Live TPU Throughput (2-Leaf Batched Block-2 `64:2`, `BF16 AR`):** **`337.19 tok/s`** (`fib_150`, `23.26 ms/cyc`, `avg_accept=6.84`, **`avg_emit=7.84`**), **`229.39 tok/s`** (`fib_150_think`), **`204.45 tok/s`** (`c11_200`); `128:2` hit **`235.52 tok/s`** (`fib_150_think`) and **`207.24 tok/s`** (`c11_200`) at `25.27 ms/cyc`.
  - **4K / 8K / 16K Long-Context + Turn-2 KV Prefix Reuse (`2-leaf 64:2`):** 4K (`4,751` tok): **`2,401 tok/s`** prefill, **`178.02 tok/s`** gen, Turn-2 **`82.1 ms` TTFT**; 8K (`9,438` tok): **`2,438 tok/s`** prefill, **`173.76 tok/s`** gen, Turn-2 **`83.8 ms` TTFT**; 16K (`18,855` tok): **`2,435 tok/s`** prefill, **`165.60 tok/s`** gen (`25.56 ms/cyc`), Turn-2 **`88.0 ms` TTFT** (`18,848/18,867` cached).
  - **Gate C Live OpenAI HTTP SSE (`--serve`):** `[gateC] LIVE_HTTP_SSE_PASS` (**`ttft_ms: 26.08`**, `dspark_active: true`, real `reasoning_content`, `usage`, `psionic_metrics`, `[DONE]`).
  - **Ironwood `tpu7x` Capacity & `> 1,000 tok/s` Readiness (Post-M3 Hardening, 2026-12-03):**
    - **Rounds 4–6 + Ironwood `v7x` Compiler/Host Optimizations (`psionic/lib/tpu/ergo-ep.coax` 28/28 Coax checks, strict `-Werror` + ASan/UBSan zero leaks):**
      - Deep 3..6-block 2-leaf speculative trees (`128:3`, `128:4`, `256:4` depth 28, `256:5` depth 35, `256:6` depth 42) + compact deep trees (`32:3`, `32:4`, `64:4`, `64:5`).
      - Zero-broadcast GQA + native BF16 `P@V` (`tpu_ep_gqa_two_block_bf16`, `tpu_ep_online_flash_gqa_bf16`), optional fused MoE routed+shared `AR_ep` (`--fuse-moe-ar`, saving 63 serial collectives/cycle), and Round-6 **1-shot contiguous KV commits** eliminating per-token `while` loops for DSpark context KV, Ergo global KV, and Ergo local ring KV (fast path active when `--local-kv-cap >= 512 + max_win`, e.g. `--local-kv-cap 640`).
      - **Ironwood `v7x` (`tpu7x`) specific hardening:** host-major physical torus ordering (`pt_build_topology_device_ids`) keeping `TP=8` attention + DSpark + Markov 100% intra-host on a single 4-chip `tpu7x-standard-4t` VM (zero inter-host hops); live `--ep-ways 0` auto-detection + atomic `.ep_ways` + `.local_replicas` handoff so sparse MoE prefetching handles both Dual-Core (`8 devs/VM`, `96 GiB/dev`) and MegaCore (`4 devs/VM`, `192 GiB/dev`) seamlessly; straight-line unrolled MoE for `e_loc <= 16` at `B >= 64` (`2x2x2` Dual-Core, `2x2x4`, `2x4x4`, `4x4x4`) and branchless pipelined `while` MoE for `B >= 128` (`2x2x2` MegaCore `e_loc=32`) eliminating scalar `stablehlo.if` stalls across HBM3E (`7.37 TB/s/chip`).
    - **Empirical Ablation Lessons (Live `v5p-256` & `v5p-512` Runs, 2026-12-03):**
      - `v5p-512` (`us-east5-a`, `EP=256, E_loc=1, TP=8`, `--fuse-moe-ar`): `B=1` floor dropped to **`12.10 ms/cyc`** (`82.66 tok/s`), `64:5` cycle time dropped to **`23.91 ms/cyc`** (vs `27.17 ms/cyc` on `v5p-256`).
      - **Keep clean exact BF16 (`fp8_ds=0, fp8_dn=0, mshort=0`):** `--fp8-dspark` (unbiased `f8E4M3FN`) degraded DSpark `avg_accept` by ~50% (now deprecated with stderr warning), `--fp8-dense` saved only `0.60 ms` (`2.1%`) while cutting `fib_150_think` `avg_accept` by `-43%` (`3.97 -> 2.24`), and `--markov-shortlist 512` saved only `0.73 ms` while losing `-0.21` to `-0.59` tok/cyc vs exact full-vocab Markov (`mshort=0`).
    - **Ironwood `tpu7x` Capacity Gate:** All Ironwood `tpu7x` DWS Flex Start topologies (`2x2x1`..`4x4x4` in `us-central1-c`) returned `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS` throughout 2026-12-03. Further `v5p`/`v6e` sweeps are paused pending live Ironwood `v7x` capacity (reserved/calendar/on-demand or Flex Start slot) to execute the clean exact-BF16 `256:4..6` `> 1,000 tok/s` benchmark directly on `tpu7x`.

### Milestone 4 — Fleet & Pylon Integration (Beacon & Spend-Guard Wired; Live Relay Publication Hardware-Gated)
- Landed `PaDevice.tpu` (`psionic/lib/pytorch-audit.coax`), `"tpu"` hardware family & tier bands (`psionic/lib/pylon/beacon.coax`, 75/75 mutants killed), and `#authority` TPU beacon builder + GCP spend-guard contract (`psionic/lib/tpu/beacon.coax`, 267/267 non-equivalent mutants killed, 0 survived; unified C ABI via `psionic/lib/tpu/serve-coax.coax` + `tpu_sha256_hex`).
- Wired Pylon beacon & spend-guard telemetry into `psionic/platform/ergo-tpu-serve.cc` (`psionic/platform/tpu-pylon-beacon.h`): enriched `GET /health`, added `GET /v1/pylon/beacon` emitting Coax-validated JCS kind-30200 payloads + SHA-256 `x` digests, and enforced HTTP `503` hard-stop admission on `POST /v1/chat/completions` when budget hits 100% (`drain` at 85% sets `status="draining"` and `free=0`). Verified under `-std=c++14 -Wall -Wextra -Werror` + ASan/UBSan (`psionic/tests/tpu_beacon_test.cc`, zero leaks).
- Remaining hardware-gated work tracked in `OpenAgentsInc/psionic#1163`: live Nostr relay (`kind:30200`) publication from an active Cloud TPU slice and reserved single/dual-host Ironwood `tpu7x` (`> 1,000 tok/s` stretch target).

### Milestone 5 — `Qwen4-35B-A3B` Production Serving (`B=1..128`), Surgical `BF16` Post-Training & `< 35s` Dual-Mode Supervisor (**PASSED 2026-12-11**)
- **Whole-program `Qwen4-35B-A3B` serving (`psionic/lib/tpu/qwen4-serve-graph.coax`, `psionic/platform/qwen4-tpu-serve.cc`):** Symmetric per-row `s8` (`INT8`) MoE expert weights (`7.50 -> 3.76 GiB/chip`) + `TP=8`-sharded `GDN`/`QSA` layers (`11.04 -> 5.26 GiB/chip` total static weights), overlapping all 40 MoE `all_reduce` collectives with Shared SwiGLU compute, short/long prefill buckets (`T=16, 64`), and continuous batching across `B in {1, 4, 8, 16, 32, 64, 128}` (`16/16` greedy token parity vs. pure `BF16`, `+0.0000 GiB` HBM leak across 25+ requests).
  - **`v5litepod-8` (`128 GiB` HBM, `$11.33/hr` On-Demand):** `105.6 tok/s` `B=1` (`19.4 ms` short TTFT), `3,332.6 tok/s` prefill, **`1,919.8 agg tok/s` (`$1.639 / 1M` steady) / `1,696.0 agg tok/s` (`$1.856 / 1M` E2E HTTP)** at `B=128` (`max_ctx=4096`).
  - **`v6e-8` Trillium (`256 GiB` HBM, `$25.92/hr` On-Demand):** `142.8 tok/s` `B=1` (`13.3 ms` short TTFT), `4,893.9 tok/s` prefill, **`3,238.5 agg tok/s` (`$2.223 / 1M` steady) / `2,180.4 agg tok/s` (`$3.302 / 1M` E2E HTTP)** at `B=128` (`max_ctx=32768` at `B=64`).
- **40-Layer Zero-Python Post-Training & Dual-Mode `TRAIN <-> SERVE` Supervisor (`psionic/lib/tpu/qwen4-train-graph.coax`, `psionic/platform/qwen4-tpu-train.cc`, `psionic/platform/tpu-mode-supervisor.cc`):** `7.76 s/step` on `v6e-8` (`80`-site `FP64` null-space + `#authority bi_split_ipo_dpop`), `SIGTERM` step-boundary `resume_state.bin` flush (`1.17s` write, `_exit(143)` immediate VFIO release), and `#authority` `mode-supervisor-policy.coax` (`103/103` mutants killed) completing live `TRAIN_PRIMARY -> SERVE_SPILLOVER` mode flips in **`33.286s` (`< 35s` SLA)** with `0` lost steps.

---

## 6. Key Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| XLA fails to fuse naive StableHLO MXFP4 nibble-unpack into VPU registers, spilling BF16 to HBM | Decode bandwidth drops ~3.5× | Milestone 3 Mosaic TPU `tpu.custom_call` keeps packed U8 in HBM and unpacks exclusively in VMEM/VPU |
| Folding MXFP4 `UE8M0` scales (`2^±127`) into Ironwood FP8 `E4M3FN` (`max 448`) | Silent overflow/underflow | Default to BF16 VMEM unpack for decode; use per-32 F32 block scaling if using FP8 MXU for prefill |
| XLA compilation time for 64 unrolled layers | 2–5 min cold start | Use `stablehlo.while` scanned layers + `PJRT_Executable_Serialize` disk cache |
| DWS Flex Start capacity queuing & `$24/hr` `v7x-4` cost vs `$1,500/mo` cap | ~62 hr/mo ceiling; unsuitable for 24/7 unreserved serving | Treat DWS Flex Start strictly as burst/benchmark/batch; develop M1 on `v6e-1`/`v5litepod-1`, enforce hard auto-stop/delete after every run |
| PJRT C API minor-version drift across `libtpu.so` releases | ABI mismatch on new TPU VM images | Vendor official OpenXLA `pjrt_c_api.h`, check `api->struct_size` + per-field `PT_API_HAS`, handle `PT_UNIMPLEMENTED` gracefully |
| XLA TPU multi-output MXFP4-dot + sum-of-squares reduce fusion miscompile on 128-wide MXU tiles (`libtpu cl/795515814`) | Corrupted MoE `down_proj` outputs and RMSNorm variances | Keep `@ergo_moe_dn_one` pure and insert `stablehlo.optimization_barrier` before vectorized `[K, h_loc]` norm/sq reduction |
| XLA layout copies on 4D `U8` MXFP4 arguments (`{3,2,1,0}` → `{2,3,1,0}`) | Temporary HBM spike during compile/execution on small-HBM chips | **Resolved in M3:** `pt_executable_get_parameter_layouts` (`PJRT_Layouts_Extension`) queries XLA's compiled device layout (`{3,2,1,0:T(32,128)(4,1)}`) and pins all companion executables so `tpu-ergo-loader` uploads directly with zero copy spike |
| 2D/3D snake-torus `PJRT_LoadedExecutable_AddressableDevices` order vs `PJRT_Client_AddressableDevices` | `PJRT_LoadedExecutable_Execute` device mismatch on odd rows of `v6e-128` / `v6e-256` (`8×16`, `16×16`) | **Resolved in M3:** `pt_exec_slot_to_client_map` in `tpu-host.c` remaps every executable slot and `pt_executable_replica_map` entry by matching exact `PJRT_Device*` pointers |
| Unaligned `TP` groups crossing open torus axes (e.g. `TP=8`/`32`/`64` on `v5p-256` `4×4×8`, `TP=4` on `v6e-128` `8×16`) | 1.5–3× collective latency penalty | Always align `TP` with a closed wraparound sub-torus (`TP=16` on `v5p-256` `4×4×8` and `v6e-128`/`256`, `TP=8` single-host on `tpu7x`) |

---

## 7. GPU vs. Cloud TPU Architecture, Efficiency & Workload Division

Psionic targets **both** datacenter CUDA GPUs (`H100`, `RTX PRO 6000 Blackwell`, `B200`) and Google Cloud TPUs (`v5e`, `v6e` Trillium, `tpu7x` Ironwood) without Python because the two accelerators solve complementary halves of production serving and post-training:

### 7.1 Architectural Relationship: Dynamic SIMT (GPU) vs. Static Systolic Arrays (TPU)
- **Datacenter GPUs (`H100 SXM`, `RTX PRO 6000`, `B200`):** Many-core SIMT processors (`132 SMs` on H100) with per-SM warp schedulers, L1 caches, dynamic branching, and `16×16` Tensor Cores. GPUs excel at irregular dynamic control flow (variable-length ragged batches, paged KV block tables, dynamic sparse routing) and uniquely provide **hardware-attested Confidential Compute (Intel TDX / AMD SEV-SNP + NVIDIA H100/Blackwell CC memory encryption)** for `--zdr` enclaves. The tradeoff is die area/power spent on caches and dynamic dispatch, plus expensive NVSwitch chassis (`a3-highgpu-8g`) for multi-chip `TP`.
- **Cloud TPUs (`v5e`, `v6e`, `tpu7x`):** Domain-specific neural ASICs built around giant **Systolic Arrays (`MXU`, `128×128` on `v5e`, `256×256` on `v6e`/`v7x`)**, wide **Vector Units (`VPU`)**, **compiler-managed scratchpad SRAM (`VMEM`)**, and **built-in optical/torus Inter-Chip Interconnect (`ICI`)** on every chip. Eliminating hardware cache/scheduler silicon yields higher matrix FLOPS and aggregate HBM bandwidth per dollar plus microsecond `TP=8..256` `all_reduce`, in exchange for static XLA bucket shapes (`B in {1, 4, 8, 16, 32, 64, 128}`, `T in {16, 64}`) and **no hardware TEE / Confidential Compute**.

### 7.2 Measured `Qwen4-35B-A3B` Hardware & Unit Economics Comparison

| Hardware Target | Silicon | VRAM / HBM | Aggregate HBM BW | BF16 / INT8(FP8) Compute | Reference Price | Measured Psionic `Qwen4-35B-A3B` Envelope |
|---|---|---:|---:|---:|---:|---|
| **Confidential H100** | `1× H100 SXM` (TDX+CC) | `80 GB` | `3.0 TB/s` (meas.) | `0.99 / 1.98 PFLOPS` | `$5.23/hr` Flex (`~$11` OD) | `125 tok/s` (`B=1`), `221 tok/s` (`$6.57/1M` Flex pre-W2; `<$1.50/1M` target), **`1M` ctx + TEE** |
| **Confidential G4** | `1× RTX PRO 6000` (SEV+CC) | `96 GB` | `1.46 TB/s` (meas.) | Blackwell FP8/FP4 | `$2.55/hr` Flex | Best low-cost **Confidential** single-GPU node (`96 GB` VRAM + `128 MB` L2) |
| **Cloud TPU `v5litepod-8`** | `8× TPU v5e` (`TP=8`) | `128 GiB` | **`6.55 TB/s`** (`2.2×` H100) | `1.58 / 3.15 PFLOPS` | `$11.33/hr` On-Demand | `106 tok/s` (`B=1`), **`1,920 tok/s` (`$1.64/1M` steady, `$1.86/1M` HTTP)** |
| **Cloud TPU `v6e-8`** | `8× Trillium` (`TP=8`) | `256 GiB` | **`13.1 TB/s`** (`4.4×` H100) | **`7.34 / 14.7 PFLOPS`** (`7.4×` H100) | `$25.92/hr` On-Demand | `143 tok/s` (`B=1`), **`3,239 tok/s` (`$2.22/1M`)** + `7.76 s/step` `BF16` LoRA train |

### 7.3 Why Run Cloud TPU Inference Alongside Confidential GPUs — and Why `SERVE <-> TRAIN` Lives on TPU Pods
1. **Lowest `$/1M` on Standard Non-TEE Traffic:** Public-repo coding, standard chat, background CI agents, and benchmark runs do not need TDX memory encryption; serving them at `$1.64–$2.22 / 1M` On-Demand (`< $0.80 / 1M` Spot/CUD) preserves scarce Confidential GPU VRAM for `--zdr` and `>32K–1M` long-context sessions.
2. **Dual-Mode `SERVE <-> TRAIN` Physics (`256 GiB` `v6e-8` vs. Single `80 GB` Inference GPUs):**
   - Unquantized `Qwen4-35B-A3B` `BF16` trunk weights alone occupy `~70 GB`. A single `80 GB` H100 serves `1M` context by compressing weights to 4-bit `Q4_K_M` (`~20 GB`), leaving only `~10 GB` if loaded in `BF16` — too tight for 40-layer forward activations, `248,320`-vocab reference/policy log-probs, `FP32` AdamW states, and `80` null-space projectors without slow PCIe offloading or lossy 4-bit QLoRA, while offering `7.4×` less `BF16` compute (`0.99` vs. `7.34 PFLOPS`, `~60 s/step` vs. `7.76 s/step`; matching `v6e-8` on GPUs requires an `~$88/hr` `8×H100` NVSwitch VM).
   - Conversely, `v6e-8` holds sharded `BF16` weights + optimizer + null-space projectors in `11.1 / 31.25 GiB/chip` (`160+ GiB` free HBM), trains during off-peak hours at `7.76 s/step`, and flips to `SERVE_SPILLOVER` in `33.3s`. Meanwhile, **idle single-GPU inference nodes dual-use cleanly for the rollout half of RL/self-play** (generating trajectories and evals in forward-only inference mode with `0s` flip latency, without mixing R&D checkpoints into `--zdr` enclaves).
3. **First-Party Cloud Supply Resilience:** Multi-region On-Demand TPU pods (`v5e`, `v6e`) avoid single-vendor Confidential `H100`/`B200` `ZONE_RESOURCE_POOL_EXHAUSTED` bottlenecks.
4. **Native `BF16` Backbone & Multi-Chip Scaling (`70B–400B+`):** `TP=8` TPU pods run attention, routers, shared experts, and `GDN` recurrence in exact `BF16` (with `16/16` greedy-parity `s8` MoE) and scale seamlessly to `70B–1.1T` models over built-in `ICI`.
5. **High-Batch (`B=64..128`) Rollouts & Safety/Parity Gates:** Internal trajectory generation and full-N gates saturate `B=128` (`3,239 tok/s` on `v6e-8`), turning multi-hour eval sweeps into minutes.

| Workload Class | Target Hardware | Architectural Reason |
|---|---|---|
| **`--zdr` / Attested Confidential TEE** or **`> 32K–1M` Single-Stream Context** | **Confidential GPU** (`H100 TDX+CC`, `RTX PRO 6000 SEV+CC`) | Hardware memory encryption + attestation; unsharded `80–96 GB` VRAM holds `1M` hybrid `GDN`/`QSA` context on 1 chip. |
| **Standard Inference, Subagent Swarms, `B=64..128` Evals/Rollouts & `BF16` `SERVE <-> TRAIN`** | **Cloud TPU** (`v5litepod-8` primary + `v6e-8` `< 35s` spillover/trainer) | `$1.64–$2.22/1M` On-Demand (`6.55–13.1 TB/s` HBM BW), native `BF16` trunk, and `7.76 s/step` spare-capacity post-training. |
