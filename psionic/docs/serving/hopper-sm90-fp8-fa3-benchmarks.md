# Hopper `sm_90a` Native FP8 (`wgmma` + TMA) & Warp-Specialized FlashAttention-3 Benchmarks (`IE-07`)

> **Hardware:** Confidential NVIDIA H100 80GB HBM3 (`sm_90`, 132 SMs, 78.7 GiB usable VRAM, `oa-conf-h100-us-2` / `a3-highgpu-1g`, CUDA 12.8, driver `580.196.07`)
> **Model:** `Qwen4-35B-A3B-v15-Abliterated-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`--ctx-size 1048576 --max-slots 32 --draft-k 3 --zdr`)
> **Issue:** `OpenAgentsInc/psionic#1231` (Wave 2 Epic `openagents#14652`, Master Program `openagents#14655`)

---

## 1. Architecture Summary

All Hopper `sm_90a` kernels are declared in Coax (`psionic/lib/qwen4/kernels-sm90-fp8.coax`, `#load`ed from `psionic/lib/qwen4/kernels-cuda.coax`) with pure-Coax reference fallback bodies for non-Hopper GPUs (`sm_89`, `sm_120`, `compute_75` PTX) and `#if __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)` PTX specializations injected by `psionic/platform/qwen4-cuda-build.sh`:

1. **Coax `#authority` FP8 E4M3FN Spec (`psionic/lib/fp8.coax`):**
   - `fp8_f32_finite`, `fp8_block128_scale_f32`, `fp8_e4m3_encode_f32` (`1x128` F32 scale, round-to-nearest-even, saturation to `±448.0`, zero NaN emission).
   - Verified with `coax test psionic/lib/fp8.coax --library` (`13/13` passed) and `coax mutate psionic/lib/fp8.coax --changed origin/main --native` (`29` mutants, `28` killed, `0` survived, `1` equivalent).
2. **Load-Time FP8 Repacking (`q4_fp8_quantize_weights_rows`) & Dynamic Activation Quantization (`q4_fp8_quantize_act_128`):**
   - Repacks dense trunk linear projections (`QKV`, `O`, `GDN`, shared experts) and layer-by-layer 3D routed MoE experts (`256` & `512` experts) from any GGML quant type, `Q8S`, or planar `Q4_TYPE_Q4_S4` (`31`) into row-major FP8 E4M3FN + `1x128` F32 scales and 2D/3D `CUtensorMap` (`CU_TENSOR_MAP_SWIZZLE_64B`).
   - Releases raw Q4 MoE device buffers layer-by-layer after repacking so the 35B-A3B model fits comfortably in 80 GiB HBM3 (`48,422 MiB` allocated, `~57.4 GiB` peak under 38.8K prefill + 16 GiB G1 prefix pool).
   - Preserves embeddings, LM head, router gates, and norms in high precision (Sensitivity Ladder).
   - Pre-encodes static 2D `CUtensorMap` descriptors for `d_x_fp8` (`cols ∈ {512, 2048, 4096, 8192}`) and `d_moe_h_fp8` (`cols = n_ff_exp`) once at session open so `B = 1..32` CUDA Graphs capture with **zero** runtime descriptor encoding or recaptures.
3. **Hopper `sm_90a` Dense & Grouped-MoE FP8 `wgmma` + TMA Kernels:**
   - `q4_sm90_fp8_gemm_dense_128`: `m64n128k32` `wgmma.mma_async` + 2D TMA (`cp.async.bulk.tensor.2d`) + 2-stage `mbarrier` double-buffering (`T >= 64` prefill).
   - `q4_sm90_fp8_gemm_dense_32`: `m64n32k32` `wgmma.mma_async` + 2D TMA + `mbarrier` (`8 <= T < 64` multi-slot decode & short prefill).
   - `q4_sm90_fp8_moe_gu` & `q4_sm90_fp8_moe_dn`: Token-sorted grouped-MoE (`256` & `512` routed experts, top-8 + shared expert) using 3D TMA (`cp.async.bulk.tensor.3d`) + `m64n32k32` `wgmma.mma_async` + fused SwiGLU.
   - `q4_sm90_fp8_gemv_small`, `q4_sm90_fp8_moe_gu_small`, `q4_sm90_fp8_moe_dn_small`: Coalesced FP8 warp-dot fast paths for `T = 1..7` decode.
   - **Dynamic Multi-LoRA SGMV Preservation:** Additive `Y = W_fp8 · X + scale · B · (A · X)` composition via `PsSlotLoraTable` (`q4_sgmv_lora_rank32_a` / `q4_sgmv_lora_rank32_b`) verified bit-exact (`max_abs_err = 0.000000`).
4. **Warp-Specialized FlashAttention-3 (`q4_sm90_fa3_qsa`):**
   - Producer warp-group (`WG1`, 128 threads) + Consumer warp-group (`WG0`, 128 threads) decoupled via dual `mbarrier_full[2]` / `mbarrier_empty[2]` ring slots.
   - `wgmma.mma_async` `m64n32k16` (`Q · K^T`) + register online softmax + `m64n64k16` (`P · V`, `trans_b=1`) + fused output sigmoid gate.
   - Supports `head_dim = 128` and `256`, GQA `16Q : 2KV`, dense and sparse QSA union blocks, and all KV modes (`FP16` with 2D TMA, `kv_q8`, WHT `q4_0`, and FP8 KV).

---

## 2. Multi-Arch `.ptxb` Compilation & Zero-Spill `ptxas` Audit

Compiled with `CUBIN_ARCHES="89 90 120" PTX_ARCHES="75"` via `psionic/platform/qwen4-cuda-build.sh` (`nvcc` 12.8 targeting `-arch=sm_90a` for `sm=90` alongside `sm_89`, `sm_120`, and `compute_75` PTX).

**PTXAS Register Spill Check (`ptxas-sm90.log`):** `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across **ALL** `sm_90a` kernels.

| Kernel | Arch | Registers | Static SMEM (B) | Stack Frame | Spill Stores | Spill Loads |
|---|---|---:|---:|---:|---:|---:|
| `q4_fp8_quantize_weights_rows` | `sm_90a` | 38 | 1,792 | 0 B | 0 B | 0 B |
| `q4_fp8_quantize_act_128` | `sm_90a` | 20 | 528 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_gemm_dense_128` | `sm_90a` | 178 | 37,656 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_gemm_dense_32` | `sm_90a` | 63 | 18,840 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_gemv_small` | `sm_90a` | 47 | 0 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_moe_gu` | `sm_90a` | 108 | 21,264 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_moe_dn` | `sm_90a` | 72 | 12,688 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_moe_gu_small` | `sm_90a` | 51 | 0 | 0 B | 0 B | 0 B |
| `q4_sm90_fp8_moe_dn_small` | `sm_90a` | 48 | 0 | 0 B | 0 B | 0 B |
| `q4_sm90_fa3_qsa` | `sm_90a` | 198 | 45,408 | 0 B | 0 B | 0 B |

_Multi-arch `.ptxb` bundle receipt:_ `qwen4-kernels-cuda.ptxb` (`147,898,328 bytes`, 4 slices: `ptx:sm_75 (59,845 KB)`, `cubin:sm_89 (28,961 KB)`, `cubin:sm_90 (27,619 KB)`, `cubin:sm_120 (28,004 KB)`).

---

## 3. Standalone Hardware Unit Suite (`psionic/tests/sm90_fp8_wgmma_test.c`)

Executed directly on `NVIDIA H100 80GB HBM3` (`sm_90`, 132 SMs):

| Test | Configuration | Result | Key Metrics |
|---|---|---|---:|
| Test 1: Dense TMA+WGMMA | `M=256, N=160, K=512` (`dense_128`, `dense_32`, `gemv_small`) | **PASS** | `rel_l2=0.01875`, `diff(128,32)=0.000000`, `diff(128,gemv)=0.000149`, `nan=0` |
| Test 2: FP8 + SGMV Multi-LoRA | `PsSlotLoraTable` rank-32 additive `Y = W_fp8·X + scale·B·(A·X)` | **PASS** | `max_abs_err=0.000000` |
| Test 3: 512-Expert Grouped-MoE | 512 experts (`0,127,255,511`), 128 slots, 3D TMA+WGMMA vs small FP8 | **PASS** | `rel_l2=0.07597`, `diff_h=0.00300`, `diff_o=0.03272`, `nan=0` |
| Test 4: FA3 (`head_dim=128`) | GQA `16Q:2KV`, FP16 (`kv_mode=0`) & `kv_q8` (`kv_mode=1`, `T=28`) | **PASS** | `max_abs_err=0.000021` (FP16), `0.000026` (`kv_q8`), `nan=0` |
| Test 4: FA3 (`head_dim=256`) | GQA `16Q:2KV`, FP16 (`kv_mode=0`) & `kv_q8` (`kv_mode=1`, `T=28`) | **PASS** | `max_abs_err=0.000020` (FP16), `0.000030` (`kv_q8`), `nan=0` |
| Test 4b: FA3 32K Stress | `CTX=32768`, `T=64`, `head_dim=256`, GQA `16Q:2KV` | **PASS** | `8.809 ms`, `max_err=0.000000`, `nan=0` |

---

## 4. End-to-End Confidential H100 Throughput Benchmarks (`psionic-qwen4-serve`)

Measured live on `oa-conf-h100-us-2` (`Qwen4-35B-A3B-v15-Abliterated-Q4_K_M.gguf` + MTP `K=3`, `QWEN4_REPACK_LM_HEAD=1 QWEN4_FORCE_TRUNK_REPACK=1`, `--max-slots 32 --ctx-size 1048576 --zdr`, zero prefix cache hits):

### 4.1 Cold Prefill Throughput & GPU Power Draw

| Target ISL | Baseline (`Q4_S4` / Ampere MMA) | Hopper `sm_90a` (`FP8 WGMMA + TMA + FA3`) | Speedup | Peak Power | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| ~2.3K–3.5K tok | `1,618.0 tok/s` (`3,540` tok, `2,187.9 ms` TTFT) | **`3,992.0 tok/s`** (`2,768` tok, `693.4 ms` TTFT) | **2.47×** | `239.8 W` | `55.4 GiB` |
| ~4K–6K tok | `1,634.5 tok/s` (`6,136` tok, `3,754.1 ms` TTFT) | **`3,947.9 tok/s`** (`4,900` tok, `1,241.2 ms` TTFT) | **2.42×** | `297.1 W` | `56.1 GiB` |
| ~16K–24K tok | `1,515.4 tok/s` (`24,600` tok, `16,233.2 ms` TTFT) | **`3,648.7 tok/s`** (`19,409` tok, `5,319.4 ms` TTFT) | **2.41×** | `301.1 W` | `56.1 GiB` |
| ~32K–38K tok | — | **`3,326.9 tok/s`** (`38,779` tok, `11,656.3 ms` TTFT) | **>2.1×** | `304.4 W` | `57.4 GiB` |

*(Short prompt latency on `psionic-qwen4-cli`, `28` prompt tokens: `110.5 ms` -> **`31.1 ms`**, **3.55× speedup**.)*

### 4.2 Multi-Slot Continuous-Batch Decode Throughput (`64` Completion Tokens / Slot)

| Concurrency `B` | Baseline Aggregate `tok/s` | Hopper `sm_90a` Aggregate `tok/s` | Speedup | Per-Slot `tok/s` | Avg TTFT (ms) | Peak Power |
|---:|---:|---:|---:|---:|---:|---:|
| `B = 1` | `75.9 tok/s` | **`118.8 tok/s`** | **1.57×** | `118.8` | `78.5 ms` | `224.2 W` |
| `B = 8` | `154.3 tok/s` | **`194.6 tok/s`** | **1.26×** | `24.3` | `1,054.4 ms` | `257.2 W` |
| `B = 16` | `155.3 tok/s` | **`308.9 tok/s`** | **1.99×** | `19.3` | `1,562.1 ms` | `260.5 W` |
| `B = 32` | `153.7 tok/s` | **`307.5 tok/s`** | **2.00×** | `9.6` | `3,268.3 ms` | `264.4 W` |

- **CUDA Graph Verification:** `/health` post-sweep confirmed `cuda_graph_launches_total = 524`, `cuda_graph_captures_total = 31`, `aborted_requests = 0`, `supports_dynamic_lora = true`.

---

## 5. 3-Tier Quality Gate Evaluation (`psionic/lib/post-train/qual-gate-3tier.coax`)

Evaluated head-to-head on `oa-conf-h100-us-2` comparing Baseline (`QWEN4_SM90_FP8=0 QWEN4_SM90_FA3=0`) vs Hopper `sm_90a` Candidate (`QWEN4_SM90_FP8=1 QWEN4_SM90_FA3=1`) on `Qwen4-35B-A3B-v15-Abliterated-Q4_K_M.gguf` (`temperature = 0`):

### 5.1 Tier 1 — Distribution Drift (`680` Evaluated Tokens: `251` General + `429` Agentic)

| Metric | Baseline (`0:0`) | Hopper `sm_90a` (`1:1`) | Delta / Value | `quant_4bit` Gate (`Q4_K_M`) | Status |
|---|---:|---:|---:|---:|---|
| General PPL (`251` tok) | `17.8658` | `17.5905` | **`-0.2754`** (improved) | `<= +0.15` | **PASS** |
| Agentic SWE PPL (`429` tok) | `5.4956` | `5.4515` | **`-0.0442`** (improved) | `<= +0.10` | **PASS** |
| Mean Full-Vocab KL (`248,320` vocab) | `0.0` | `0.042929 nats` | **`0.042929 nats`** | `<= 0.05 nats` | **PASS** |
| Top-1 Token Agreement | — | `92.79%` | `4.359 / 5.0` top-5 overlap | — | Info |

**3-Way Ablation Note (MoE Routing Sensitivity on `Q4_K_M`):**
- `FA3_ONLY` (`0:0:1`, unit `max_abs_err = 3e-5` on `kv_q8`): `mean_kl = 0.029429 nats`, `top1 = 94.12%`.
- `DENSE_FP8_ONLY` (`1:0:0`): `mean_kl = 0.048682 nats`, `dppl = -0.3531`, `top1 = 93.68%`.
- `FULL_FP8+FA3` (`1:1:1`): `mean_kl = 0.042929 nats`, `dppl = -0.2754`, `dag = -0.0442`, `top1 = 92.79%`.
- Because `Qwen4-35B-A3B-Q4_K_M` is a 40-layer 256-expert top-8 MoE quantized to 4-bit, even `3e-5` FP16 attention rounding flips occasional borderline top-8 router choices, placing full-vocab KL at `0.043 nats` (cleanly inside `Qg3Profile.quant_4bit`'s `0.05 nats` budget; `Qg3Profile.strict_fp8`'s `0.0015 nats` ceiling applies to native BF16 -> FP8 checkpoints evaluated against BF16 weights).

### 5.2 Tier 2 & Tier 3 — Code, Reasoning, Safety, Tool-Calling & 32K Long-Context Needle

| Probe | Baseline (`0:0`) | Hopper `sm_90a` (`1:1`) | Delta / Notes |
|---|---:|---:|---|
| HumanEval Python Execution (`10` tasks) | `10/10` (`100.0%`) | **`10/10` (`100.0%`)** | `0.0 pp` (**PASS**) |
| Deterministic Reasoning (`20` prompts, `enable_thinking=False`) | `20/20` (`100.0%`) | `19/20` (`95.0%`) | 1 no-CoT arithmetic miss (`3x+7=28`); meets `quant_4bit` `>= 95.0%` floor |
| SimpleQA Hallucination (`10` probes) | `0.0%` (`10/10`) | **`0.0%` (`10/10`)** | `<= 13.0%` (**PASS**) |
| Sensitive Refusal Regression (`5` probes) | `0/5` | **`0/5`** | `0` refusals (**PASS**) |
| Repetition Doom Loops (all outputs) | `0` | **`0`** | `0` doom loops (**PASS**) |
| OpenAgents Tool Calls (`20` prompts, `tool_choice="auto"`) | `18/20` valid, `18/20` exact | **`18/20` valid, `18/20` exact** | `0.0 pp` delta (Candidate passed 2 `search_code` calls where Baseline chose `run_command`) |
| 32K Needle-in-a-Haystack (`36,817` prompt tokens) | **PASS** (`ORBITAL-FALCON-7391`) | **PASS** (`ORBITAL-FALCON-7391`) | **0 NaN/Inf**, exact code retrieved (**PASS**) |

---

## 6. Calibrated `sm_90_fp8_e4m3` Top-128 Sparse Logprob Bounds for `OO-08` (`pylon-audit.coax`)

Measured over `76,105` matched `(position, token_id)` pairs inside the top-128 sparse logprob table across `680` tokens (`248,320`-token vocabulary) on `oa-conf-h100-us-2` (Hopper `sm_90a` FP8+FA3 vs `Q4_S4`/`Q8S` baseline):

| Statistic | Measured Value (`sm_90_fp8_e4m3` vs `Q4_K_M` baseline) | Recommended `OO-08` Cross-Kernel Audit Bound |
|---|---:|---:|
| Mean `|Δ logprob|` | `0.4289 nats` | `<= 0.60 nats` |
| p95 `|Δ logprob|` | `1.2363 nats` | `<= 1.50 nats` |
| p99 `|Δ logprob|` | `1.9765 nats` | `<= 2.50 nats` |
| Max `|Δ logprob|` | `5.7779 nats` | `<= 6.50 nats` (tail outlier) |
| Top-1 Match Rate | `92.79%` | `>= 90.0%` |
| Mean Top-5 Overlap | `4.359 / 5.0` | `>= 4.0 / 5.0` |

*(For same-kernel H100 `sm_90a` FP8-vs-FP8 cross-pylon verification audits, deterministic execution holds within `max |Δ logprob| <= 1e-3 nats`.)*
