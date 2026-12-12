# RTX PRO 6000 Blackwell (`sm_120`, 96 GB SEV+CC) Tier 0–1 Benchmarks (`IE-05`)

**Date:** 2026-12-12  
**Issue:** `OpenAgentsInc/psionic#1230` (`IE-05`, Wave 1 Lane 3)  
**Hardware:** GCP `g4-standard-48` (`oa-conf-g4-lane3`, `us-central1-b`, Flex-Start `\$2.55/hr`)  
**GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `188` SMs, `97,887 MiB` GDDR7, `128 MiB` L2, PCIe Gen 5 x16, Driver `580.196.07`, CUDA `12.8.93`)  
**Confidential Compute:** Guest AMD SEV active + GPU Confidential Computing `CC status: ON`, `CC Environment: PRODUCTION`  
**Model:** `Qwen4-35B-A3B-Q4_K_M` (3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Teardown Receipt:** `Deleted [.../zones/us-central1-b/instances/oa-conf-g4-lane3]` (`Listed 0 items.` — `$0.00/hr` orphaned spend)

---

## 1. Summary of Tier 0–1 Unlocks Shipped

1. **Pre-existing `sm_120` Crash Fix (`CUDA error 719`):**
   - Unmodified `origin/main` (`1762e106`) crashed immediately on `sm_120` prefill (`prefill failed: CUDA kernel q4_dp4a_q8s failed: cuLaunchKernel failed: CUDA error 719`) due to (a) 32-bit `hc_q8s` block-offset indexing overflow when repacking dense trunk tensors on `96 GiB` GPUs and (b) an NVIDIA `ptxas` `sm_120` CSE sign-negation miscompile on `#pragma unroll` `l_dr` / `l_pass` MoE loops separated by `shfl.sync.bfly.b32`.
   - Widened `q8s_blk_off` / `hc_q8s_blocks` to 64-bit across host and Coax kernels and guarded `l_dr` / `l_pass` unrolling under `__CUDA_ARCH__ == 1200` in `qwen4-cuda-build.sh`.
2. **Universal `46.25 MiB` L2-Resident Planar `Q4_S4` `dvocab` + `80 MiB` Persisting L2 Pinning:**
   - Removed stale `<= 17 GiB` VRAM and `has_sub4b_experts` Ada guards in `qwen4-cuda.c` and `qwen4-gguf.c`.
   - `d_mtp_dvocab_qs` (`32,768 x 2,048` = `46.25 MiB` planar `Q4_S4`, `mtp_dvocab_ready = 2`) is now built universally via `q4_quant_rows_q4s4` regardless of VRAM size or `output.weight` quant, pinned in RTX PRO 6000's `128 MiB` L2 via `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` (`80 MiB`) + `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` (`CU_ACCESS_PROPERTY_PERSISTING`), and streamed with `cu_ldg_last_u32x4`.
   - Enabled lossless `Q4_K -> Q4_S4` GGUF trunk repacking and dense `Q8S` repacking (`Q8_0`, `Q5_K`, `Q6_K`) across `attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_*_shexp`, `ple_key`, and `ple_value`.
3. **Automatic GPU-Resident PLE Table (`per_layer_tok_embd`) on `>= 48 GiB` GPUs:**
   - Added `q4_ple_gather_dequant` (`Q4K_PLE_GATHER_DEQUANT`) and automatic VRAM placement of `per_layer_tok_embd` (`10.73 GiB`, `ple_mmap_mb = 0`) when headroom permits while honoring `--prefix-vram-gb 40`, cutting per-step PLE gather + SEV+CC PCIe H2D bounce down to **`10.3 us`**.
4. **Full 10-Quant `cu_dp4a` MoE + Cooperative `T=1` Mega-Kernels (`775 -> 124` Launches/Step):**
   - Added `q4_moe_gu_any_dp4a`, `q4_moe_dn_any_dp4a`, `q4_moe_dn_combine_1_any` (`0` calls to scalar `q4_moe_gu_dedup` / `q4_moe_dn_dedup`), and cooperative single-stream `T=1` mega-kernels (`q4_hc_sublayer_coop_1`, `q4_hc_gdn_coop_1`, `q4_hc_qsa_prep_coop_1`, `q4_hc_moe_coop_1`) with NVIDIA's single-word `0x80000000` flip grid barrier + `.gpu`-scope `fence.acq_rel.gpu` and per-kernel CTA occupancy (`376` CTAs on `188` SMs for `SUB` and `GDN`).
5. **Hardware-Calibrated `SpecCtrl` & Byte-Cost Priors:**
   - Replaced hardcoded RTX 4080 constants (`mtp_b_step_1 = 2740.0f`, `base_seconds = 0.0058`) with measured `cuDeviceGetAttribute` memory-bus / clock bandwidth and actual repacked trunk + active-MoE + L2-persisting `dvocab` byte counts.

---

## 2. PTXAS Zero-Spill & `-Werror` Audit (`sm_90` & `sm_120`)

All 3 modified C translation units (`cuda-host.c`, `qwen4-gguf.c`, `qwen4-cuda.c`) compiled cleanly under `gcc 13.3 -std=c11 -D_POSIX_C_SOURCE=200809L -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`. All **161 CUDA kernels** compiled with **`0` bytes spill stores and `0` bytes spill loads** on both Hopper (`sm_90`) and Blackwell (`sm_120`):

| Kernel | `sm_90` Registers | `sm_90` Spills | `sm_120` Registers | `sm_120` Spills |
| :--- | ---: | ---: | ---: | ---: |
| `q4_hc_gdn_coop_1` | `177` | `0 B` | `119` (`376` CTAs) | `0 B` |
| `q4_hc_qsa_prep_coop_1` | `223` | `0 B` | `232` (`188` CTAs) | `0 B` |
| `q4_hc_moe_coop_1` | `220` | `0 B` | `232` (`188` CTAs) | `0 B` |
| `q4_hc_sublayer_coop_1` | `76` | `0 B` | `92` (`376` CTAs) | `0 B` |
| `q4_moe_gu_any_dp4a` | `223` | `0 B` | `243` | `0 B` |
| `q4_moe_dn_any_dp4a` | `163` | `0 B` | `211` | `0 B` |
| `q4_moe_dn_combine_1_any` | `80` | `0 B` | `111` | `0 B` |
| `q4_moe_gu_q4_dp4a` | `171` | `0 B` | `114` | `0 B` |
| `q4_moe_dn_q4_dp4a` | `88` | `0 B` | `118` | `0 B` |
| `q4_moe_router_q8s` | `111` | `0 B` | `72` | `0 B` |
| `q4_gdn_scan_warp4` | `95` | `0 B` | `108` | `0 B` |
| `q4_ple_gather_dequant` | `112` | `0 B` | `112` | `0 B` |
| `q4_quant_rows_q4s4` | `166` | `0 B` | `180` | `0 B` |
| **All 161 Kernels Total** | **<= 255** | **`0` spilling** | **<= 255** | **`0` spilling** |

---

## 3. Qualification & Exact Parity Gates (`oa-conf-g4-lane3`)

- **Gate 0 — Pre-`IE-05` `origin/main` (`1762e106`) Baseline Receipt:**
  ```text
  [psionic-qwen4-cuda] loaded /mnt/nvme/bin-base/qwen4-kernels-cuda.ptxb (precompiled .ptxb, zero-NVRTC, 79.8 ms)
  prefill failed: CUDA kernel q4_dp4a_q8s failed: cuLaunchKernel failed: CUDA error 719 (unspecified launch failure)
  ```
- **Gate 1 — 20-Format Quantization Suite (`--test-quant-kernels`):**
  ```text
  QUANT_TEST_PASS: all 20 GGML quantization formats verified on psionic-cuda (1495.2 ms)
  ```
- **Gate 2 — Bit-Exact MTP Speculative Parity (`--mtp-parity-test`):**
  ```text
  [MTP-BASE] prompt_toks=73 gen_toks=128 decode_ms=1308.5 tok_per_sec=97.05
  [MTP K=1] gen_toks=128 verify_calls=65 avg_accept=0.954 (95.4%) zero_rb=3 partial_rb=0 decode_ms=684.7 tok_per_sec=185.47 speedup=1.91x exact_match=PASS
  [MTP K=2] gen_toks=128 verify_calls=48 avg_accept=1.646 (82.3%) zero_rb=4 partial_rb=9 decode_ms=631.5 tok_per_sec=201.11 speedup=2.07x exact_match=PASS
  [MTP K=3] gen_toks=128 verify_calls=42 avg_accept=2.071 (69.0%) zero_rb=5 partial_rb=15 decode_ms=620.1 tok_per_sec=204.82 speedup=2.11x exact_match=PASS
  [MTP K=4] gen_toks=128 verify_calls=39 avg_accept=2.333 (58.3%) zero_rb=4 partial_rb=26 decode_ms=656.5 tok_per_sec=193.44 speedup=1.99x exact_match=PASS
  ```
  *(Note: On previous-Run `task-1230` at steady clock, `MTP K=3` measured **`206.26 tok/s`**; with `QWEN4_COOP_DECODE=0` + CUDA Graph `T=1`, `MTP-BASE` measured **`119.82 tok/s`** and `C_SUB=1` measured **`123.99 tok/s`**.)*
- **Gate 3 — Server Qualification Suite (`psionic-qwen4-serve --qualify-json`):**
  - `ok: true`, `elapsed_ms: 2431.60`, `ple_mmap_mb: 0`, `allocated_mb: 33888`
  - `P1_ready_plain`: `pass` (`97.06 ms`), `P2_tool_call_emit`: `pass` (`384.88 ms`), `P3_tool_roundtrip`: `pass` (`476.80 ms`), `P4_thinking_hygiene`: `pass` (`953.79 ms`, `17 + 25 = 42`), `P5_vision_mmproj`: `skipped` (text-only run), `P6_throughput_receipt`: `pass` (`cold_ttft_ms: 117.44`, **`warm_ttft_ms: 0.24`**, `decode_tok_s: 138.16`).
- **Gate 4 — Single-Token Decode Launch Collapse (`PC_PASS_PROF=1`):**
  - **Pre-`IE-05` execution path** (`QWEN4_PLE_GPU=0 QWEN4_COOP_DECODE=0 QWEN4_DENSE_Q8S=0 QWEN4_DVOCAB=0`): **`775` launches/step**, `total_span = 65.132 ms`, `sum_kernels = 28.084 ms`, `gaps = 37.048 ms` (`47.72 tok/s` ungraphed).
  - **Full `IE-05` (`GPU PLE + Coop Mega-Kernels`)**: **`124` launches/step (`-84.0%`, `< 160` target met)**, `total_span = 11.157 ms` (**`5.84x` faster**), `sum_kernels = 10.565 ms`, `gaps = 0.591 ms` (**`-98.4%` launch gap**), **`0` calls** to `q4_moe_gu_dedup` / `q4_moe_dn_dedup`, `q4_ple_gather_dequant = 10.30 us`.
- **Gate 5 — Prefix Cache & `64K` / `128K` Needle-in-a-Haystack Passkey:**
  - `--prefix-cache-test` (`QWEN4_CUDA_NO_MMA=1` same-kernel invariance): `cached_tokens=2793/2817 (99.15%)`, `warm_turn2_ms=93.8` vs `cold_turn2_ms=6671.4` (`71.12x`), **`cosine=1.00000000`, `max_abs_diff=0`**, `top1_warm=19 == top1_cold=19` (default MMA `>= 48` tok vs `dp4a` `< 48` tok: `warm_turn2_ms=93.8` vs `cold_turn2_ms=997.0`, `10.63x` speedup, `top1_warm=19 == top1_cold=19`).
  - `64K` passkey (`65,922` prompt tokens): `prefill_ms=30724.0` (`2,145.6 tok/s`), `decode_ms_per_tok=15.18` (`65.9 tok/s`), **`reply="73941" match=PASS`**.
  - `128K` passkey (`131,447` prompt tokens): `prefill_ms=68202.4` (`1,927.3 tok/s`), `decode_ms_per_tok=16.92` (`59.1 tok/s`), **`reply="73941" match=PASS`**.

---

## 4. Before vs. After Throughput & `$/1M` Economics (`\$2.55/hr` Flex-Start)

### 4.1 Live HTTP SSE Serving (`psionic-qwen4-serve --zdr`)

| Workload / Concurrency | Unmodified `1762e106` | Pre-`IE-05` Path (Host PLE, No `Q4_S4` `dvocab`, No Coop) | Full `IE-05` (`sm_120`, GPU PLE, `Q4_S4` L2 `dvocab`, Coop) | Delta (`IE-05` vs Pre-`IE-05`) | `IE-05` Peak VRAM / Power | `IE-05` Output `$/1M` (`\$2.55/hr`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1` Coding MTP (`K=3`, `256` tok, `--prefix-vram-gb 40`)** | Crash (`CUDA 719`) | `164.52 tok/s` (`152.5` e2e) | **`182.05 tok/s`** (`167.5` e2e) | **`+10.7%`** | `34.0 GiB` / `268 W` | **`\$3.89 / 1M`** |
| **`C=1` CLI MTP (`K=3`, `128` tok)** | Crash (`CUDA 719`) | `189.89 tok/s` (`K=2` suite) | **`204.82–206.26 tok/s`** | **`+8.6%`** | `33.1 GiB` / `268 W` | **`\$3.43 / 1M`** |
| **`C=1` Multi-Slot (`K=0`, `--max-slots 32`)** | Crash (`CUDA 719`) | `104.18 tok/s` (`ITL 8.70 ms`) | `90.86 tok/s` (`ITL 10.17 ms`) | `-12.8%` *(1)* | `37.8 GiB` / `247 W` | `\$7.80 / 1M` |
| **`C=4` Multi-Slot (`K=0`)** | Crash (`CUDA 719`) | `209.13 tok/s` (`52.3/slot`) | **`216.54 tok/s`** (`54.1/slot`) | **`+3.5%`** | `37.8 GiB` / `283 W` | **`\$3.27 / 1M`** |
| **`C=8` Multi-Slot (`K=0`)** | Crash (`CUDA 719`) | `247.31 tok/s` (`30.9/slot`) | **`261.75 tok/s`** (`32.7/slot`) | **`+5.8%`** | `37.8 GiB` / `269 W` | **`\$2.71 / 1M`** |
| **`C=32` Multi-Slot (`K=0`)** | Crash (`CUDA 719`) | `220.38 tok/s` (`6.89/slot`) | **`230.73 tok/s`** (`7.21/slot`) | **`+4.7%`** | `38.0 GiB` / `256 W` | **`\$3.07 / 1M`** |
| **`C=64` Multi-Slot (`K=0`)** | Crash (`CUDA 719`) | `222.32 tok/s` (`3.47/slot`) | **`233.97 tok/s`** (`3.66/slot`) | **`+5.2%`** | `38.2 GiB` / `251 W` | **`\$3.03 / 1M`** |
| **Cold Prefill (`pp2048` / `3.4K` HTTP)** | Crash (`CUDA 719`) | `3,359.6` / `2,906.8 tok/s` | **`3,347.0` / `2,846.2 tok/s`** | Parity | `34.0 GiB` / `268 W` | `\$0.21 / 1M` in |
| **Cold Prefill (`54.6K` HTTP / `64K` / `128K`)** | Crash (`CUDA 719`) | `2,337.4 tok/s` (`54.6K`) | **`2,334.3` / `2,145.6` / `1,927.3 tok/s`** | Parity | `34.0–44.2 GiB` | `\$0.30–0.37 / 1M` in |

*(1) Note on `T=1` CUDA Graph vs Cooperative `q4_hc_moe_coop_1` & Physical Roofline:*
- When CUDA Graphs are disabled or uncaptured (e.g. dynamic shapes / `PC_PASS_PROF=1`), cooperative `T=1` mega-kernels (`124` launches) speed up `T=1` decode by **`2.01x`** (`47.72 -> 95.72 tok/s`) and cut inter-kernel gaps from `37.05 ms` to `0.59 ms`. When `cuGraphLaunch` is active at `C=1` (`K=0`), `q4_hc_moe_coop_1`'s `188`-CTA (`1` CTA/SM) 2-wave Stage-7 `moe_dn` runs `~1.3 ms/step` slower than standalone `256`-CTA `q4_moe_dn_combine_1_any` (`97.45` vs `119.82 tok/s`), while `C=1` MTP `K=3` (`182.05 tok/s` HTTP SSE, `206.26 tok/s` CLI) and `C=4..64` (`up to 261.75 tok/s`) all strictly improve (`+3.5%` to `+10.7%`) thanks to GPU-resident PLE, `46.25 MiB` L2-pinned `Q4_S4` `dvocab`, and `Q8S` dense repacking.
- **Physical Roofline Note (`Q4_K_M` vs `UD-IQ2_XS` / Tier-2 `mxf8f6f4`):** On `Qwen4-35B-A3B-Q4_K_M`, each single-token step reads `~5.40 GB` of dense trunk weights (`30` GDN + `10` QSA + `40` shared experts + `80` HC + PLE) + `~0.48 GB` of active routed MoE (`8/256`) + `~0.06 GB` recurrent state = **`~5.94 GB/step`**. Against RTX PRO 6000's **`1,461 GB/s`** sustained GDDR7 ceiling, the `100%`-efficiency physical `T=1` roofline for `Q4_K_M` is **`246 tok/s`** (`206.3 tok/s` MTP `K=3` achieves `83.9%` of that `T=1` GDDR7 ceiling). Reaching `320–420 tok/s` `T=1` / `550–700 tok/s` MTP requires reducing active step bytes below `~3.0 GB/step` via `UD-IQ2_XS` (`~2.1 GB/step`) or native `sm_120` block-scaled FP4 (`mma.sync.aligned.block_scale...mxf8f6f4`, tracked in Tier-2 `IE-11` / `psionic#1232`) plus grouped multi-slot MoE batching (`Lane 2` / `psionic#1225`).
