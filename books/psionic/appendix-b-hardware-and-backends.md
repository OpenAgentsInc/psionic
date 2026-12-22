# Appendix B. Hardware Roofline and Backend Reference

Psionic compiles and executes models across five hardware backend families from
one checked Coax codebase. Use this reference alongside [Chapter 33](ch033-measure-the-work-and-plan-the-memory.md),
[Chapter 37](ch037-a-coax-compute-subset.md), [Chapter 314](ch314-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md),
and [Chapter 324](ch324-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md).

## 1. Compiler Lowering and Host Boundary Matrix

| Backend Tag | Coax Lowering Command / Emitter | Thin Host Shim (`psionic/platform/`) | Matrix Hardware Primitive | Missing-Device Contract |
| --- | --- | --- | --- | --- |
| **`cpu`** | `coax c` → C11 (`-ffp-contract=off -fno-fast-math`) | Direct C11 ABI + optional disjoint worker pool | Scalar / explicit wide `f64` reductions | Always available; reference oracle |
| **`metal`** | `coax metal-compute` → MSL / `.metallib` | `metal-host.m`, `*-metal.c` (`MTLDevice`) | Apple Silicon SIMD-group + Metal 4 `MPPTensorOpsMatMul2d` (`bf16`, `int8 × int4b`) | Returns `PM_ABSENT` (zero silent CPU fallback) |
| **`cuda`** | `coax cuda` → PTX / multi-arch `.ptxb` (`sm_75..sm_120`) | `cuda-host.c` (`dlopen("libcuda.so")`, `CUDA_DISABLE_PTX_JIT=1` in TEE) | `mma.sync` (`m16n8k16`), Hopper `wgmma`, Blackwell `tcgen05` (`NVFP4`), `dp4a` | Returns `PC_ABSENT` (zero silent CPU fallback) |
| **`tpu`** | `psionic/lib/tpu/*.coax` → deterministic `StableHLO` MLIR | `tpu-host.c` (`dlopen("libtpu.so")`, OpenXLA `pjrt_c_api.h`) | `128×128` (`v5e`/`v5p`) & `256×256` (`v6e`/`v7x`) systolic MXUs + ICI torus | Returns `PT_ABSENT` / `PT_ABI` (zero silent CPU fallback) |
| **`wasm`** | `coax wasm` (`coax/web/wasm.sh`) | Browser JS / headless Chrome harness ([Ch. 59](ch059-run-in-the-browser.md)) | Deterministic `Wasm32` linear memory | Refuses stale bundle digests |

---

## 2. Silicon Roofline Specifications (Peak Compute, Bandwidth & Ridge Points)

Let $\mathcal{R} = \text{Peak TFLOP/s} \div \text{HBM Bandwidth (TB/s)}$ denote the **arithmetic intensity ridge point** in `FLOPs/byte`. Any kernel with operational intensity $\mathcal{I} < \mathcal{R}$ (such as $B = 1$ token decode where $\mathcal{I} \approx 1\text{–}2\text{ FLOPs/B}$) is strictly **memory-bandwidth-bound**; prefill and training GEMMs with $\mathcal{I} > \mathcal{R}$ are **compute-bound**.

| Accelerator | Memory Capacity | Peak Memory BW | Dense `BF16` Peak | `FP8` Peak | `NVFP4` / `INT4` Peak | `BF16` Ridge $\mathcal{R}$ | `FP8` Ridge $\mathcal{R}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Apple M5 Max (`40-core GPU`)** | Up to `128 GiB` UMA | `~0.55–0.61 TB/s` | `~35–42 TFLOP/s` | — | Cooperative `int4b` TensorOps | `~68 FLOPs/B` | — |
| **NVIDIA L4 (`Ada sm_89`)** | `24 GiB` GDDR6 | `0.30 TB/s` | `121 TFLOP/s` | `242 TFLOP/s` | — | `403 FLOPs/B` | `807 FLOPs/B` |
| **NVIDIA RTX 4080 (`Ada sm_89`)** | `16 GiB` GDDR6X | `0.717 TB/s` | `195 TFLOP/s` | `390 TFLOP/s` | — | `272 FLOPs/B` | `544 FLOPs/B` |
| **NVIDIA RTX PRO 6000 (`Blackwell sm_120`)** | `96 GiB` GDDR7 ECC | `1.80 TB/s` | `~500 TFLOP/s` | `~1,000 TFLOP/s` | `~2,000 TFLOP/s` (`NVFP4`) | `~278 FLOPs/B` | `~556 FLOPs/B` |
| **NVIDIA H100 SXM (`Hopper sm_90`)** | `80 GiB` HBM3 | `3.35 TB/s` | `989 TFLOP/s` | `1,979 TFLOP/s` | — | `295 FLOPs/B` | `591 FLOPs/B` |
| **NVIDIA B200 SXM (`Blackwell sm_100`)** | `192 GiB` HBM3e | `8.00 TB/s` | `2,250 TFLOP/s` | `4,500 TFLOP/s` | `9,000 TFLOP/s` (`NVFP4`) | `281 FLOPs/B` | `563 FLOPs/B` |
| **Cloud TPU `v6e` (`Trillium`, per chip)** | `32 GiB` HBM2e | `1.64 TB/s` | `918 TFLOP/s` | `1,836 TOP/s` (`INT8`) | — | `560 FLOPs/B` | — |
| **Cloud TPU `v7x` (`Ironwood`, per PJRT dev / chip)** | `96 GiB` (`192 GiB`/chip) | `3.69 TB/s` (`7.38`/chip) | `~1,154` (`2,307`/chip) | `~2,307` (`4,614`/chip) | — | `~313 FLOPs/B` | `~625 FLOPs/B` |

---

## 3. Ten Non-Negotiable Shape & Kernel Hygiene Rules ([Chapter 314](ch314-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md))

1. **Head dimension $d_h \in \{128, 256\}$:** Matches FlashAttention-3/4 TMA shared-memory bank widths, Hopper WGMMA, Blackwell TMEM, and TPU `256×256` MXU lanes without masked register waste.
2. **Hidden & FFN dimensions divisible by `256 × TP`:** Prevents unaligned Tensor Core / MXU tail tiles and `128 B` HBM cache-line splits.
3. **Vocabulary padded to a multiple of `256 × TP`:** Eliminates slow scalar boundary peel loops on the highest-FLOP single matrix in the model (`lm_head`).
4. **MoE routed expert token buckets padded to `64` or `128`:** Grouped GEMMs (`DeepEP`, `wgmma`, `tcgen05`) require tile-aligned token counts per active expert.
5. **`#ref_of` scalar twin verification (`psionic/tests/check_ref_of_*.sh`):** Every nontrivial GPU/SIMD kernel pairs with an `#effects(computes)` scalar reference twin verified differentially across awkward boundary shapes.
6. **Zero register spills on hot GPU kernels (`psionic/lib/kernel-spill-policy.coax`, `PBD-07`):** `ptxas -v` local-memory (`STL`/`LDL`) spills turn register arithmetic into L2/HBM traffic; CI enforces `0` unplanned spills and explicit `launch_bounds` (`<= 64` local slots).
7. **Target-ABI stack bounds (`#stack_bound`, `psionic/tests/check_stack_bounds.sh`):** `#foreign` shims, server worker threads, and 500 Hz robotics loops prove bounded call-DAG stack bytes at compile time.
8. **Identity-keyed binary caches (`SYB-07`):** Compiled NVRTC `.ptxb`, Metal `.metallib`, and PJRT `.pjrt` artifacts hash compiler version, source digest, target arch, and flags, with a bounded `120 s` `PSKCACH1` lock watchdog and `< 8 GiB` RAM compile throttling.
9. **macOS Metal serialization lock (`/tmp/psionic-metal-heavy.lock`):** Heavy local Metal tests serialize cleanly and keep `>= 80 GiB` free disk so unified memory never swap-thrashes macOS.
10. **Strict production vs. benchmark isolation:** Never compile or benchmark on live production TEE/TPU units; run interleaved `ctl → cand → ctl` roofline benchmarks on dedicated benchmark hosts or ephemeral Spot/Flex-Start slices ([Chapter 34](ch034-benchmark-against-llama-cpp-and-cublas.md), [Chapter 71](ch071-throughput-is-a-gate.md)).
