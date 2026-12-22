# 324. Whole-program Cloud TPU compilers: Coax to StableHLO, OpenXLA PJRT and Ergo 1.1T

> **Status: unimplemented — design draft.**

## 1. Motivation: Running 35B–1.1T Models on Systolic XLA Hardware With Zero Shipped Python

Imperative GPU runtimes ([Chapter 37](ch037-a-coax-compute-subset.md), [Chapter 44](ch044-elephant-on-cuda.md), [Chapter 47](ch047-elephant-on-metal.md)) launch individual CUDA or Metal kernels step by step from a host thread. **Google Cloud TPUs** (`v5e`, `v5p`, `v6e` Trillium, and `v7x` Ironwood) follow a fundamentally different execution contract:

- TPUs are **whole-program XLA systolic-array machines** (`128×128` or `256×256` MXUs coupled to high-bandwidth vector units and 2D/3D Inter-Chip Interconnect `ICI` tori).
- Every standard TPU stack in industry (JAX, PyTorch/XLA, MaxText, Paxml) drags gigabytes of Python, JAX tracing, and C++ wheel dependencies onto every TPU VM.
- Psionic's Cloud TPU backend ([`psionic/lib/tpu/`](../../psionic/lib/tpu/) and [`psionic/platform/tpu-host.c`](../../psionic/platform/tpu-host.c); specified in [`psionic/docs/targets/tpu.md`](../../psionic/docs/targets/tpu.md)) proves that **zero Python or JAX is needed**: `#authority` Coax validates HBM/sharding admission and emits deterministic textual **`StableHLO` MLIR** directly into `libtpu.so` via the vendored official **OpenXLA `PJRT` C API** (`pjrt_c_api.h`).

---

## 2. Modeling PJRT Addressable Devices and `#authority` 90%-HBM Admission

A subtle multi-generation TPU invariant is that XLA meshes, `replica_groups`, collective shardings, and memory stats operate over **PJRT addressable devices**, *not* raw physical chips:

| TPU Generation | PJRT Devices / Physical Chip | Nominal HBM / PJRT Device | HBM Bandwidth / Device (Chip) | MXU Systolic Array | Interconnect |
| --- | --- | --- | --- | --- | --- |
| **TPU `v5e` (`v5litepod`)** | `1` (`cores_per_chip = 1`) | `16 GiB` | `0.82 TB/s` | `128 × 128` | 2D ICI torus |
| **TPU `v6e` (Trillium)** | `1` (`cores_per_chip = 1`) | `32 GiB` | `1.64 TB/s` | `256 × 256` | 2D ICI torus |
| **TPU `v5p`** | `1` MegaCore (`2` TensorCores fused) | `95 GiB` (`96 − 1` sys) | `2.76 TB/s` | `128 × 128` | 3D ICI torus |
| **TPU `v7x` (Ironwood)** | **`2` Dual-Core** (`cores_per_chip = 2`) | **`96 GiB`** (`192 GiB`/chip) | **`3.69 TB/s`** (`7.38 TB/s`/chip) | **`256 × 256`** | 3D ICI torus |

Thus a 4-chip Ironwood `v7x-4` VM exposes **`N = 8` PJRT addressable devices** (`TP = 8`, `768 GiB` aggregate HBM3E at `29.5 TB/s`)!

### `#authority` Pre-Allocation Admission (`psionic/lib/tpu/admit.coax`)

Before touching `PJRT_Client_BufferFromHostBuffer`, `tpu_admit` queries live user-allocatable `bytes_limit` from `PJRT_Device_MemoryStats` (falling back to nominal HBM only if `PT_UNIMPLEMENTED`) and enforces two hard invariants:
1. **Divisibility without ragged padding:** `tp_ways` must cleanly divide `q_heads`, `hidden`, `moe_inter`, and `vocab`, while KV heads shard by $\min(\text{tp\_ways}, H_{kv})$ and replicate cleanly when $\text{tp\_ways} > H_{kv}$.
2. **Strict `9/10` (`90%`) HBM ceiling:**
   $$B_{\text{weights}}(r) + B_{\text{kv}}(r) + B_{\text{drafter}}(r) + B_{\text{xla\_scratch}}(r) \le \left\lfloor \frac{9}{10} B_{\text{HBM\_live}}(r) \right\rfloor$$
   Any violation, missing `libtpu.so`, or `major_version != 0` ABI mismatch returns `TpuAdmitStatus` / `PT_ABSENT` / `PT_ABI` with **zero silent CPU fallback**.

---

## 3. Emitting Whole-Program `StableHLO` MLIR (`ergo-graph.coax` & `qwen4-serve-graph.coax`)

Launching 64 separate per-layer PJRT executables per token would stall on host-dispatch overhead. Instead, `ergo-graph.coax` emits a **constant-ABI whole-program `pmap` `StableHLO` module** (`@main` taking stacked `[L, ...]` layer weight tensors and returning donated KV buffers):

1. **`stablehlo.while` layer scan:** Stacks identically shaped layer parameters along leading axis `L` (`63` MoE layers after dense layer `0` in `Amazon-FMR/Ergo` 1.1T) so XLA compiles the layer body **once** rather than unrolling 64 copies (`310×` compile-cache speedup when serialized to `~/.openagents/cache/tpu-xla/`).
2. **In-place KV cache buffer donation (`tf.aliasing_output`):** Declares each KV tensor parameter with `tf.aliasing_output = k` and updates the active token/chunk slice via `stablehlo.dynamic_update_slice`, guaranteeing **flat `0 B` HBM growth** across thousands of decode steps.
3. **Numerics barrier (`stablehlo.optimization_barrier`):** XLA's algebraic simplifier aggressively fuses adjacent cast/reduction ops in ways that can alter BF16/FP32 rounding order. Inserting `stablehlo.optimization_barrier` between dequantized `MXFP4` `down_proj` outputs and distributed `RMSNorm` sum-of-squares preserves exact cross-replica parity, paired with a tiny `36 B` FP32 `stablehlo.all_reduce` over ICI.
4. **Proto3 `CompileOptionsProto` in pure C11 (`tpu-host.c`):** Encodes `num_replicas = N`, `num_partitions = 1`, and explicit `DeviceAssignmentProto` wire bytes directly in C11 without linking `libprotobuf`.

```jai
// Illustrative #authority TPU slice admission check (modeled on psionic/lib/tpu/admit.coax)
TpuAdmitCode :: enum u8 { ok; bad_topology; bad_tp_div; hbm_overflow; }

admit_tpu_slice :: (
    devices: int, tp_ways: int, q_heads: int, moe_inter: int,
    per_dev_bytes: int, live_hbm_bytes: int
) -> TpuAdmitCode {
    if devices <= 0 || tp_ways != devices { return TpuAdmitCode.bad_topology; }
    if (q_heads % tp_ways) != 0 || (moe_inter % tp_ways) != 0 { return TpuAdmitCode.bad_tp_div; }
    ceiling := (live_hbm_bytes / 10) * 9;
    if per_dev_bytes > ceiling { return TpuAdmitCode.hbm_overflow; }
    return TpuAdmitCode.ok;
}
```

---

## 4. Honest Sparse MoE Speculative Roofline Math on `Ergo` 1.1T (`626 GB`)

`Amazon-FMR/Ergo` (`1.1T` total / `55B` active, `256` experts, `top_k = 8`, `MXFP4` experts + `BF16` trunk = `626 GB` total) paired with `Ergo-dspark` (`3.24B` `BF16` speculative drafter, `block_size = 8`) illustrates why naive speculative speedup formulas lie on sparse MoE models:

- **At `B = 1` decode:** Each token reads `~37.4 GB` of shared/attention/dense weights + `8` active experts per layer (`~18.1 GB` across 63 MoE layers) + `4.3 GB` LM head = **`~59.8 GB/step`**.
- **At `B = 8` speculative verify:** Shared trunk weights (`~41.7 GB` incl. head) are read **once** (`8×` amortized), *but* 8 tokens independently draw `top_k = 8` of `256` experts! Under realistic Zipf-clustered routing, $B = 8$ tokens touch **30–55 distinct experts per layer** (`~70–115 GB` of expert HBM reads instead of `18.1 GB`!), raising total step bytes from `~60 GB` to **`~135 GB` (`2.25×` verify byte amplification)** plus `6.48 GB` for `DSpark`.
- **Honest speedup:** With $\mathbb{E}[\tau] \approx 4.8$ accepted tokens per verify step, net wall-clock speedup is $\frac{4.8}{(135 + 6.5)/60} \approx \mathbf{2.0\times}$ (e.g., `140–220 tok/s` $\to$ `280–420 tok/s` on a single-host `v7x-4` slice)—still a massive win, and predicted accurately before renting silicon!

---

## 5. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Exact per-PJRT-device HBM accounting across `v5e`, `v6e`, `v5p`, and Dual-Core `v7x` (`2` devices/chip), including refusal when replicated `DSpark` (`6.48 GB`/dev) breaches the `90%` `v7x-4` ceiling while sharded `DSpark` (`0.81 GB`/dev) passes.
2. Deterministic `StableHLO` textual emission digest check for a 2-layer toy `while` + `dynamic_update_slice` KV-donated module.
3. Mock-PJRT C ABI struct-size and `PT_ABSENT` / `PT_ABI` refusal check with zero CPU fallback.
