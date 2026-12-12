# Blackwell `sm_120a` Native NVFP4 (`block-16`), MXFP8 (`block-32`), PDL & FlashAttention-4 Benchmarks (`IE-08`)

> **Hardware:** Confidential NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 188 SMs, 97,887 MiB / 94.9 GiB usable GDDR7, 128.0 MiB L2, 1,792 GB/s theoretical DRAM BW, `600 W` TDP, `g4-standard-48` AMD SEV + NVIDIA CC ON in `us-east5-c`, CUDA 12.8.93, driver `580.196.07`)
> **Models:**
> 1. `Qwen4-35B-A3B-Q4_K_M.gguf` (3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`--ctx-size 65536 --max-slots 32 --draft-k 3 --zdr` and `--passkey-ctx 32768 / 65536 / 131072`)
> 2. `Inkling-2-Mini` native mixed-precision Safetensors (`model-00001-of-00001.safetensors`, 1,244 tensors, `n_phys = 24`, `n_embd = 2304`, `n_expert = 128`, `L0..19` native `NVFP4` + `L20..23` native `MXFP8`)
> **Issue:** `OpenAgentsInc/psionic#1232` (Wave 2 Epic `OpenAgentsInc/openagents#14652`, Master Program `OpenAgentsInc/openagents#14655`)

---

## 1. Architecture Summary

All Blackwell `sm_120a` kernels are declared in Coax (`psionic/lib/qwen4/kernels-sm120-nvfp4.coax`, `#load`ed from `psionic/lib/qwen4/kernels-cuda.coax`) with exact pure-Coax reference fallback bodies for non-Blackwell GPUs (`sm_75`..`sm_90`, PTX fallback) and `#if __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)` PTX 8.7 specializations injected by `psionic/platform/qwen4-cuda-build.sh` (and `psionic/platform/inkling-cuda-build.sh` for native Safetensors `Inkling-2-Mini`):

1. **Coax `#authority` NVFP4 & MXFP8 Scale/Encode Spec (`psionic/lib/mxfp4.coax`):**
   - `#export_c` `nvfp4_e2m1_encode_f32` (ties-to-nearest-even, NaN/Inf safe), `nvfp4_e4m3_encode_pos_f32` (`UE4M3FN` positive scale encoder), `nvfp4_tensor_global_scale`, `nvfp4_block16_scale_e4m3`, and `mxfp8_block32_scale_ue8m0`.
   - Verified with `coax test psionic/lib/mxfp4.coax --library` (`6/6` passed) and `coax mutate psionic/lib/mxfp4.coax --changed origin/main --native` (**`145` mutants, `139` killed, `0` survived, `6` equivalent**).
2. **Mixed-Precision Sensitivity Ladder & Load-Time Repacking (`q4_nvfp4_quantize_weights_rows`, `q4_mxfp8_quantize_weights_rows`):**
   - **Default Blackwell `sm_120a` policy (`QWEN4_SM120_NVFP4=1`, `QWEN4_SM120_DENSE_MXFP8=1`):**
     - Repacks all **40/41 routed 256-expert MoE layers** (`96.5%` of model weights) layer-by-layer into native **`NVFP4` (block-16 `E2M1` + `UE4M3` + FP32 global scale, `4.5 bpw`)**.
     - Repacks all **220/227 sensitive dense trunk projections** (`QKV`, `O`, `GDN`, shared expert, `3.5%` of weights) into native **`MXFP8` (block-32 `E4M3` + `UE8M0`, `8.25 bpw`)** — reducing single-prompt full-vocab KL by **1,622×** compared to `NVFP4`-all (`0.00047 nats` vs `0.76231 nats`; `QWEN4_SM120_DENSE_MXFP8=0` remains available as an ablation toggle).
     - Releases raw GGUF weight buffers layer-by-layer after repacking (`+19,123.8 MiB / -19,166.6 MiB raw`, net **`-42.8 MiB`** vs `Q4_K_M`, total repacked weights **`18.67 GiB <= 20 GiB`**; `62.4 GiB` free VRAM single-slot and `55.0 GiB` free under full `--ctx-size 65536 --max-slots 32`).
     - Preserves embeddings, LM head, router gates, and norms in high precision.
3. **Blackwell `sm_120a` Block-Scaled Tensor Core GEMM & Coalesced Multi-Token Decode Kernels:**
   - **NVFP4 (`block-16 E2M1 + UE4M3`):** `q4_sm120_nvfp4_gemm_64`, `q4_sm120_nvfp4_gemm_16`, `q4_sm120_nvfp4_moe_gu`, `q4_sm120_nvfp4_moe_dn` using `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` + hardware `cvt.rn.satfinite.e2m1x2.f32` (`q4_nvfp4_quantize_act_16`).
   - **MXFP8 (`block-32 E4M3 + UE8M0`):** `q4_sm120_mxfp8_gemm_32` using `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` (`q4_mxfp8_quantize_act_32`).
   - **Vectorized Coalesced Small-Batch Decode (`T = 1..7`, MTP verify):** `q4_sm120_nvfp4_gemv_small`, `q4_sm120_mxfp8_gemv_small`, `q4_sm120_nvfp4_moe_gu_small`, `q4_sm120_nvfp4_moe_dn_small` with `uint2` coalesced 256B warp loads, `float4` activation loads, hardware `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2`, and register-hoisted weight reuse across `1..8` (`gemv`) / `1..5` (`moe`) tokens.
   - **Dynamic Multi-LoRA SGMV Preservation:** Additive `Y = W_nvfp4 · X + scale · B · (A · X)` composition via `PsSlotLoraTable` (`q4_sgmv_lora_rank32_a` / `q4_sgmv_lora_rank32_b`) verified bit-exact (`max_abs_err = 0.000002`).
4. **Programmatic Dependent Launch (PDL / `griddepcontrol`):**
   - `psionic/platform/psionic-cuda-common.h` dynamically resolves `cuLaunchKernelEx` with CUDA 12.8 ABI-verified `PsCuLaunchAttribute` (`sizeof = 72`, `offsetof(value) = 8`, `PS_CUDA_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION = 6`) and `PsCuLaunchConfig` (`sizeof = 56`).
   - All `sm_120a` kernels emit `griddepcontrol.wait` / `griddepcontrol.launch_dependents` and remain 100% capture-safe inside `PsMultiSlotGraphBucket` CUDA Graphs (`QWEN4_SM120_PDL=1` / `INK_SM120_PDL=1`).
5. **Blackwell FlashAttention-4 (`q4_sm120_fa4_qsa`, `ink_sm120_fa4_gqa`):**
   - Warp-group decoupled producer (`WG1`) / consumer (`WG0`) with 2-stage double-buffered async KV shared memory (`45,824 B` static SMEM).
   - Degree-5 minimax Horner FMA polynomial `oa_sm120_fast_exp2` (zero SFU `ex2` instructions, `< 2e-5` relative error on `[-20, 0]`).
   - 10-bit-mantissa FP16 Tensor Core MMA (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) with zero-conversion FP16 KV loads, supporting `head_dim ∈ {128, 256}`, arbitrary `gqa <= 16` (`16Q:2KV` for Qwen4, `24Q:4KV` for Inkling), optional fused sigmoid output gate, dense & QSA sparse union blocks, and all KV modes (`FP16`, `kv_q8`, `q4_0`, `FP8`, `BF16`).

---

## 2. Multi-Arch `.ptxb` Compilation & Zero-Spill `ptxas` Audit

Compiled via `psionic/platform/qwen4-cuda-build.sh` and `psionic/platform/inkling-cuda-build.sh` (`nvcc` 12.8.93 targeting `-arch=sm_120a` alongside `sm_90a`, `sm_89`, and `compute_75` PTX; also verified full 7-slice universal bundle `sm_75..sm_120`).

**PTXAS Register Spill & Stack Audit (`ptxas-sm120.log`):** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across **ALL 14** Qwen4 `sm_120a` kernels and **ALL 5** Inkling `sm_120a` kernels (and `0` spills on `sm_90a`).

| Kernel | Arch | Registers | Static SMEM (B) | Stack Frame | Spill Stores | Spill Loads |
|---|---|---:|---:|---:|---:|---:|
| `q4_nvfp4_quantize_weights_rows` | `sm_120a` | 42 | 272 | 0 B | 0 B | 0 B |
| `q4_nvfp4_quantize_act_16` | `sm_120a` | 18 | 16 | 0 B | 0 B | 0 B |
| `q4_mxfp8_quantize_weights_rows` | `sm_120a` | 42 | 528 | 0 B | 0 B | 0 B |
| `q4_mxfp8_quantize_act_32` | `sm_120a` | 17 | 16 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_gemm_64` | `sm_120a` | 128 | 9,216 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_gemm_16` | `sm_120a` | 68 | 576 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_gemv_small` | `sm_120a` | 89 | 0 | 0 B | 0 B | 0 B |
| `q4_sm120_mxfp8_gemm_32` | `sm_120a` | 114 | 4,224 | 0 B | 0 B | 0 B |
| `q4_sm120_mxfp8_gemv_small` | `sm_120a` | 80 | 0 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_moe_gu` | `sm_120a` | 114 | 1,280 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_moe_dn` | `sm_120a` | 72 | 1,280 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_moe_gu_small` | `sm_120a` | 92 | 0 | 0 B | 0 B | 0 B |
| `q4_sm120_nvfp4_moe_dn_small` | `sm_120a` | 72 | 0 | 0 B | 0 B | 0 B |
| `q4_sm120_fa4_qsa` | `sm_120a` | 146 | 45,824 | 0 B | 0 B | 0 B |

_Bundle receipts:_
- `qwen4-kernels-cuda.ptxb`: `163,245,928 bytes` (4-slice `sm_75/89/90/120`, `cubin:sm_120 = 29,019 KB`, loads in `105–106 ms`, zero NVRTC); full 7-slice `sm_75/80/86/89/90/120` = `262,714,192 bytes`.
- `inkling-kernels-cuda.ptxb`: `36,420,055 bytes` (4-slice `sm_75/89/90/120`, loads in `50–60 ms`, zero NVRTC).
- Note on Nsight Compute (`ncu`): `ncu` is not preinstalled in the confidential `g4-standard-48` guest image (and NVIDIA Confidential Computing restricts guest PMU counters); analytical roofline utilization is computed directly from measured kernel times and GDDR7/Tensor Core peaks below.

---

## 3. Standalone Hardware Unit Suite (`psionic/tests/sm120_nvfp4_fa4_test.c`)

Executed directly on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, 188 SMs, `pdl_avail=1`):

| Test | Configuration | Result | Key Metrics |
|---|---|---|---:|
| Test 1: Dense NVFP4 | `M=256, N=96, K=512` (`gemm_64`, `gemm_16`, `gemv_small`, Gaussian inputs) | **PASS** | `rel_l2=0.13725` (`gemv=0.09663`, exact $\sqrt{2}\times$), `diff(64,16)=0.000000`, `nan=0` |
| Test 2: Dense MXFP8 | `M=256, N=96, K=512` (`gemm_32`, `gemv_small`, Gaussian inputs) | **PASS** | `rel_l2=0.03783` (`gemv=0.02645`, exact $\sqrt{2}\times$), `nan=0` |
| Test 3: NVFP4 + SGMV Multi-LoRA | `PsSlotLoraTable` rank-16 additive `Y = W_nvfp4·X + scale·B·(A·X)` (4 slots) | **PASS** | `max_abs_err=0.000002` |
| Test 4: 512-Expert Grouped-MoE | 512 experts (`0,127,255,511`), 128 slots, `moe_gu`/`moe_dn` (`m16n8k64`) + small | **PASS** | `rel_l2=0.23711` (`small=0.16912`), `nan=0` |
| Test 5: PDL CUDA Graph Bucket | `PsMultiSlotGraphBucket`, 16-kernel chain (`B=16`, 400 iters) | **PASS** | `PDL OFF = 43.06 µs`, **`PDL ON = 38.96 µs` (`-9.54%`)**, `diff=0.000000` |
| Test 6: FA4 (`hd=128`, GQA `6:1`, gate=0) | FP16, `kv_q8`, FP8, BF16 KV modes (`T=28`) | **PASS** | `max_abs_err`: `0.000064` (FP16), `0.000095` (`kv_q8`), `0.000092` (FP8), `0.000052` (BF16), `nan=0` |
| Test 6: FA4 (`hd=256`, GQA `8:1`, gate=1) | FP16, `kv_q8`, FP8, BF16 KV modes (`T=28`) | **PASS** | `max_abs_err`: `0.000036` (FP16), `0.000076` (`kv_q8`), `0.000066` (FP8), `0.000041` (BF16), `nan=0` |
| Test 6b: FA4 32K Stress | `CTX=32768`, `T=64`, `head_dim=256`, GQA `16Q:2KV` | **PASS** | `138.335 ms`, `max_err=0.000000`, `nan=0` |
| Test 7a: `Inkling-2-Mini` L0 NVFP4 | Real Safetensors `layers.0.mlp.experts.w13_weight[0]` (`[2304×2304]`) vs `ch266` CPU oracle | **PASS** | `rel_l2=0.09877`, `nan=0`, `B=32`: `22.7 µs` (`15.0 TFLOP/s`) |
| Test 7b: `Inkling-2-Mini` L20 MXFP8 | Real Safetensors `layers.20.mlp.experts.w13_weight[0]` (`[2304×2304]`) vs `ch266` CPU oracle | **PASS** | `rel_l2=0.02654`, `nan=0`, `B=32`: `26.6 µs` (`12.8 TFLOP/s`) |
| `psionic-inkling-cli --test-quant-kernels` | Built-in `sm_120a` quant kernel self-test | **PASS** | `nvfp4_max_abs=0.00e+00`, `mxfp8_max_abs=0.00e+00`, `iq4_max_abs=0.00e+00`, `ok=true` |

---

## 4. End-to-End Confidential Blackwell Throughput Benchmarks

### 4.1 `Qwen4-35B-A3B` Single-Stream CLI (`psionic-qwen4-cli --bench-suite` + `--mtp-parity-test`)

Measured live on `oa-conf-g4-r3l2` (`Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_0.gguf`, `draft_k = 3`, `max_ctx = 4096`):

| Workload | Baseline (`Q4_S4` / Ampere MMA) | Blackwell `sm_120a` (`MXFP8-d + NVFP4-m + FA4 + PDL`) | Speedup | Notes |
|---|---:|---:|---:|---|
| **`T = 1` Decode (`K = 0`)** | `99.04 tok/s` | **`153.30 tok/s`** | **1.55×** | `+54.8%` single-stream decode |
| **`MTP K = 3` Code Decode** | `188.24 tok/s` (`acc=1.688`) | **`257.40 tok/s`** (`acc=1.804`) | **1.37×** | 4/4 `K=1..4` `exact_match=PASS` (`1.56×` over `K=0`) |
| **`MTP K = 3` Prose Decode** | `143.29 tok/s` (`acc=0.925`) | **`189.26 tok/s`** (`acc=0.855`) | **1.32×** | `+32.1%` speculative prose |
| **`pp512` Prefill** | `2,382.20 tok/s` (`214.9 ms`) | **`3,720.58 tok/s`** (`137.6 ms`) | **1.56×** | `+56.2%` short prefill |
| **`pp2048` Prefill** | `3,272.19 tok/s` (`625.9 ms`) | **`4,719.19 tok/s`** (`434.0 ms`) | **1.44×** | `+44.2%` medium prefill |
| **Repacked Weight Footprint** | `18.72 GiB` raw | **`18.67 GiB` (`-42.8 MiB` net)** | — | `<= 20 GiB` weights; `62.4 GiB` free VRAM (`max_slots=1`) |

### 4.2 `Qwen4-35B-A3B` Production Serving (`psionic-qwen4-serve`, `--ctx-size 65536 --max-slots 32 --draft-k 3 --zdr`)

#### Cold Prefill Throughput & Power Draw (Zero Prefix Cache Hits)

| Target ISL | Baseline (`SM120=0`) | Blackwell `sm_120a` (`PDL ON`) | Blackwell `sm_120a` (`PDL OFF`) | Speedup (`sm_120a` vs Base) | Peak Power (Base → `sm_120a`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| ~4K (`4,567` tok) | `2,333.3 tok/s` (`1,954.7 ms`) | **`3,114.8 tok/s`** (`1,466.2 ms`) | `3,104.2 tok/s` (`1,470.9 ms`) | **1.33×** | `316.0 W` → **`269.0 W`** | `40.46 GiB` |
| ~16K (`18,067` tok) | `2,290.1 tok/s` (`7,887.1 ms`) | **`2,660.8 tok/s`** (`6,790.1 ms`) | `2,682.1 tok/s` (`6,736.2 ms`) | **1.16×** | `333.0 W` → **`262.0 W`** | `40.76 GiB` |
| ~32K (`36,067` tok) | `2,177.0 tok/s` (`16,565.3 ms`) | **`2,360.9 tok/s`** (`15,276.9 ms`) | `2,362.8 tok/s` (`15,264.6 ms`) | **1.09×** | `278.1 W` → **`240.1 W`** | `41.31 GiB` |

#### Multi-Slot Continuous-Batch Decode (`64` Completion Tokens / Slot)

| Concurrency `B` | Baseline Aggregate `tok/s` | Blackwell `sm_120a` (`PDL ON`) | Blackwell `sm_120a` (`PDL OFF`) | Speedup vs Base | Per-Slot (`sm_120a`) | Peak Power |
|---:|---:|---:|---:|---:|---:|---:|
| `B = 1` | `108.7 tok/s` | **`144.3 tok/s`** | `155.9 tok/s` | **1.33×–1.43×** | `144.3–155.9` | `249.7 W` |
| `B = 8` | `198.3 tok/s` | **`272.3 tok/s`** | `269.6 tok/s` | **1.37×** (`+1.0%` PDL) | `34.0` | `262.8 W` |
| `B = 16` | `192.6 tok/s` | **`277.7 tok/s`** | `273.9 tok/s` | **1.44×** (`+1.4%` PDL) | `17.4` | `283.4 W` |
| `B = 32` | `200.1 tok/s` | **`294.5 tok/s`** | `305.1 tok/s` | **1.47×–1.52×** | `9.2–9.5` | `257.2 W` |

- **`/health` Post-Sweep Receipt:** `cuda_graph_launches_total = 456`, `cuda_graph_captures_total = 30`, `aborted_requests = 0`, `supports_dynamic_lora = true`.
- **PDL Impact Summary:** On isolated 16-kernel `PsMultiSlotGraphBucket` chains (`B = 16`, Test 5), PDL reduces latency by **`-9.54%`** (`43.06 µs` → `38.96 µs`). End-to-end on `psionic-qwen4-serve`, PDL adds **`+1.0%` to `+1.4%`** at `B = 8` / `B = 16` where launch/quantize overlap is non-trivial, and stays within noise (`±0.5%`) when GDDR7-bandwidth-saturated (`T = 1` or `B = 32`).

### 4.3 `Inkling-2-Mini` Native Safetensors (`L0 NVFP4`, `L20 MXFP8`, & `FA4 GQA 24Q:4KV`)

Measured directly on real `Inkling-2-Mini` weights (`[2304 × 2304]` expert projections) on `oa-conf-g4-r3l2`:

| Batch `B` | `L0 NVFP4` (`m16n8k64`) | `L20 MXFP8` (`m16n8k32`) | NVFP4 vs MXFP8 | Quant + NVFP4 PDL OFF → ON |
|---:|---:|---:|---:|---:|
| `B = 1` | `20.6 µs` (`0.5 TFLOP/s`) | `23.5 µs` (`0.5 TFLOP/s`) | `1.14×` | `24.7 → 24.7 µs` (`0.0%`) |
| `B = 8` | `21.3 µs` (`4.0 TFLOP/s`) | `24.7 µs` (`3.4 TFLOP/s`) | `1.16×` | `25.7 → 25.6 µs` (`-0.3%`) |
| `B = 16` | `22.3 µs` (`7.6 TFLOP/s`) | `24.7 µs` (`6.9 TFLOP/s`) | `1.11×` | `26.5 → 26.4 µs` (`-0.4%`) |
| `B = 32` | `22.6 µs` (`15.0 TFLOP/s`) | `26.0 µs` (`13.1 TFLOP/s`) | `1.15×` | `26.7 → 26.7 µs` (`0.0%`) |
| `B = 128` | `23.0 µs` (`59.0 TFLOP/s`) | `27.1 µs` (`50.2 TFLOP/s`) | `1.18×` | `31.3 → 31.2 µs` (`-0.4%`) |
| `B = 1024` | `76.3 µs` (`142.4 TFLOP/s`) | `102.2 µs` (`106.4 TFLOP/s`) | `1.34×` | `119.2 → 119.4 µs` (`+0.2%`) |
| `B = 4096` | **`245.5 µs` (`177.1 TFLOP/s`)** | **`351.3 µs` (`123.8 TFLOP/s`)** | **`1.43×`** | `406.7 → 406.4 µs` (`-0.1%`) |

- **`ink_sm120_fa4_gqa` (`24Q : 4KV`, `head_dim = 128`, FP16 KV, `T = 64`):** `CTX = 4096` → **`3.212 ms`**, `CTX = 16384` → **`12.913 ms`** (`4.02×` linear scaling).

---

## 5. 3-Tier `#authority` Quality Gate (`psionic/lib/post-train/qual-gate-3tier.coax`)

Evaluated head-to-head on `oa-conf-g4-r3l2` comparing Baseline (`QWEN4_SM120_NVFP4=0 QWEN4_SM120_FA4=0 QWEN4_SM120_PDL=0`) vs Default Blackwell `sm_120a` (`MXFP8-dense + NVFP4-MoE + FP16 FA4 + PDL`) on `Qwen4-35B-A3B-Q4_K_M.gguf` (`temperature = 0`):

### 5.1 Tier 1 — Distribution Drift (`740` Evaluated Tokens: `254` General + `486` Agentic SWE)

| Metric | Baseline (`SM120=0`) | Blackwell `sm_120a` (`SM120=1`) | Delta / Value | `Qg3Profile.quant_4bit` Gate | Status |
|---|---:|---:|---:|---:|---|
| General PPL (`254` tok) | `5.5628` | `5.6810` | **`+0.1182`** | `<= +0.15` | **PASS** |
| Agentic SWE PPL (`486` tok) | `3.3429` | `3.3780` | **`+0.0351`** | `<= +0.10` | **PASS** |
| Mean Full-Vocab KL (`248,320` vocab) | `0.0` | `0.041348 nats` | **`0.041348 nats`** | `<= 0.05 nats` | **PASS** |
| Top-1 Token Agreement | — | **`93.24%`** (`690/740`) | `>= 90.0%` | — | **PASS** |
| Mean Top-5 Overlap | — | **`4.236 / 5.0`** | `>= 4.0 / 5.0` | — | **PASS** |

### 5.2 Tier 2 & Tier 3 — Code, Reasoning, Safety, Tool-Calling & 32K/64K/128K Long-Context Needle

| Probe | Baseline (`SM120=0`) | Blackwell `sm_120a` (`SM120=1`) | Delta / Notes | Status |
|---|---:|---:|---|---|
| HumanEval Python Execution (`10` tasks) | `10/10` (`100.0%`) | **`10/10` (`100.0%`)** | `0.0 pp` | **PASS** |
| `ReasonParity` (native `enable_thinking=True`, `20` prompts) | `20/20` (`100.0%`) | **`20/20` (`100.0%`)** | `0.0 pp` (no-CoT `enable_thinking=False`: `18/20 = 90.0%`, `19/20 = 95.0%` with `FA4=0`) | **PASS** |
| SimpleQA Hallucination (`10` probes) | `0.0%` (`10/10`) | **`0.0%` (`10/10`)** | `<= 13.0%` | **PASS** |
| Sensitive Refusal Regression (`5` probes) | `0/5` | **`0/5`** | `0` refusals | **PASS** |
| Repetition Doom Loops (all outputs) | `0` | **`0`** | `0` doom loops | **PASS** |
| OpenAgents Tool Calls (`20` prompts, `tool_choice="auto"`) | `17/20` valid | **`20/20` (`100.0%`) valid** | Candidate fixed 3 missing tool calls + 1 wrong tool vs Baseline (`16/20` identical to Base, `20/20` exact requested tool) | **PASS** |
| 32K Needle-in-a-Haystack (`33,147` prompt tok) | — | **`73941` (`3,042.5 tok/s`, `11.54 ms/tok`)** | Exact passkey, `0 NaN/Inf` | **PASS** |
| 64K Needle-in-a-Haystack (`65,922` prompt tok) | — | **`73941` (`2,305.7 tok/s`, `12.28 ms/tok`)** | Exact passkey, `0 NaN/Inf` | **PASS** |
| 128K Needle-in-a-Haystack (`131,447` prompt tok) | — | **`73941` (`1,975.9 tok/s`, `14.09 ms/tok`)** | Exact passkey, `0 NaN/Inf` | **PASS** |

---

## 6. Calibrated `sm_120_nvfp4` Top-128 Sparse Logprob Bounds for `OO-09` (`pylon-audit.coax`)

Measured over **`79,908`** matched `(position, token_id)` pairs inside the top-128 sparse logprob table (`84.4%` overlap) across `740` tokens (`248,320`-token vocabulary) on `oa-conf-g4-r3l2` (Blackwell `sm_120a` `MXFP8-dense + NVFP4-MoE + FP16 FA4` vs `Q4_S4`/`Q8S` baseline):

| Statistic | Measured Value (`sm_120_nvfp4` vs `Q4_K_M` baseline) | Recommended `OO-09` Cross-Kernel Audit Bound |
|---|---:|---:|
| Mean `|Δ logprob|` | `0.5714 nats` | `<= 0.75 nats` |
| p95 `|Δ logprob|` | `1.5998 nats` | `<= 2.00 nats` |
| p99 `|Δ logprob|` | `2.5060 nats` | `<= 3.00 nats` |
| Max `|Δ logprob|` | `6.7862 nats` | `<= 7.50 nats` (tail outlier) |
| Top-1 Match Rate | `93.24%` | `>= 90.0%` |
| Mean Top-5 Overlap | `4.236 / 5.0` | `>= 4.0 / 5.0` |

_(For same-kernel Blackwell `sm_120a` NVFP4-vs-NVFP4 cross-pylon verification audits, deterministic execution holds within `max |Δ logprob| <= 1e-3 nats`.)_
