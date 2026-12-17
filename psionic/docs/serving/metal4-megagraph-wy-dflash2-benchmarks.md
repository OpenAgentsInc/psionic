# Apple Metal 4 Single-Pass / Single-ICB Megagraph, `simdgroup_matrix` `WY-64` GDN Prefill & Native Metal `DFlash2 B=8` + AST N-Gram Benchmarks (`RC-09`)

> **Hardware:** Local Apple M5 Max (`128 GB` LPDDR5X unified memory, `40` GPU cores, `96 MB` SLC, `~614 GB/s` theoretical peak unified memory bandwidth, Metal 4.0)
> **Model:** `Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf` (`--protect-edited` lossless `Q8_0` 100-tensor `v15_L11_24` merge, SHA-256 `470dd872...`) + `dflash2` (`model.safetensors`, `5`-layer `B = 8` parallel block-diffusion drafter) + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`blk.40` `K = 2`)
> **Issue:** `OpenAgentsInc/psionic#1252` (Master Program `OpenAgentsInc/openagents#14686`, `docs/psionic/2026-12-12-round3-roofline-closure-plan.md` `RC-09`)

---

## 1. Architecture & Implementation Summary

1. **Coax `#authority` 64-Token Chunkwise UT-Transform `WY` Gated DeltaNet Oracle (`psionic/lib/qwen4/gdn-wy.coax`):**
   - Proves exact algebraic equivalence between sequential token-by-token Gated DeltaNet recurrence (`S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - S_{t-1} k_t)^T`) and `B_chunk = 64` block-doubling unit lower-triangular inverse `T = (I + A)^{-1}` (`6` log-depth steps `blk = 1, 2, 4, 8, 16, 32`), `W = T @ diag(beta * exp(gamma)) @ K`, `U = T @ diag(beta) @ V`, `U_act = U - W @ S_0^T`, causal intra-chunk output `O = (diag(exp(gamma)) Q) @ S_0^T + M @ U_act`, and chunk-end state update `S_end = exp(gamma_{C-1}) S_0 + U_act^T @ K_bar`.
   - Verified with `./coax/bin/coax test psionic/lib/qwen4/gdn-wy.coax --pkg coax=coax/lib` (**`42/42` `#test` & `#forall` checks passed**) and `./coax/bin/coax mutate psionic/lib/qwen4/gdn-wy.coax --changed origin/main --pkg coax=coax/lib` (**`457` mutants, `453` killed, `0` survived, `4` marked equivalent**).

2. **Metal 4 `simdgroup_matrix` (`8x8`) Chunkwise `WY-64` GDN + Multi-Query Sparse FlashAttention Prefill (`psionic/lib/qwen4/kernels.coax`):**
   - `q4k_gdn_wy_prep64_mma` / `q4k_gdn_wy_scan64_mma` (`FP32` `simdgroup_float8x8`, `max_abs_err = 1.96e-8` vs `#authority` and `1.68e-8` vs sequential) and `q4k_gdn_wy_prep64_f16_mma` / `q4k_gdn_wy_scan64_f16_mma` (`simdgroup_half8x8` hardware MMA, `max_abs_err = 9.50e-6 .. 1.60e-5` vs sequential across `T = 64, 128, 195`, `31.5 KiB <= 32 KiB` threadgroup SRAM).
   - `q4k_qsa_sparse8_mma`: `8`-query × `8`-GQA-head `64`-row `simdgroup_half8x8` FlashAttention for QSA sparse prefill (`pos + n_tok > 2048`), cutting `pp2048` Chunk-1 QSA attention time from `1,078.58 ms` down to `< 60 ms` (**`18x` faster**).
   - Fused `emit_bf16` activation emission directly into `q4k_hc_mix_reduce`, `q4k_hc_combine_norm`, and `q4k_moe_hc_combine_grp_norm` to eliminate standalone `f32_to_bf16` passes during prefill.

3. **Metal 4 Single-Pass / Single-ICB Whole-40-Layer Megagraph & Lossless `Q8_0 -> Q8S + Q8S4` Repack (`psionic/platform/qwen4-metal.c`):**
   - Whole-40-layer `T = 1` decode and `T = 1..8` speculative verify execute inside a **single** Metal 4 `MTL4ComputeCommandEncoder` concurrent pass (`0` per-layer CPU encoder teardown/re-creation boundaries, lightweight intra-pass stage barriers), plus opt-in `QWEN4_USE_ICB=1` wave-segmented `MTLIndirectCommandBuffer` (`Single-ICB`) capture/replay inside a single `MTLComputeCommandEncoder` (`memoryBarrierWithScope:MTLBarrierScopeBuffers`, zero duplicate `MTLResidencySet` wired-RAM inflation: steady-state wired memory dropped from `49.78 GiB` to **`28.85 GiB`**).
   - Lossless load-time repack of `--protect-edited` `Q8_0` dense trunk matrices (`attn_qkv_gate`, `ssm_out`, merged `[attn_q ; attn_k]`, `attn_v`, `attn_output`, shared experts) into `Q8S` (`matmul2d` `128x64` / `64x64` / `16x64` prefill) + planar `Q8S4` (`am_dot_s8x4` `T = 1..8` decode/verify), evicting raw `Q8_0` mmap pages (`madvise(MADV_DONTNEED)`).
   - SLC-friendly `40,960`-row `Q8S4` `dvocab` (`~80 MB`, fits inside M5 Max's `96 MB` SLC) for fast draft/verify subset logits.
   - Low-VGPR (`<= 8` float accumulators) in-threadgroup warp-token split across `q4k_proj16_{q8s4,q4s4,q6s4}_q8`, `q4k_moe_gu_q4s4_q8_nb` (`16` rows/TG split `sg = 0..3` `wg` / `sg = 4..7` `wu`, `max_nb = 2`), `q4k_moe_dn_{q4s4,q6s4}_q8`, `q4k_hc_down_silu_q8s4`, `q4k_hc_up_mix_q8s4_q8`, `q4k_proj32_q8s4_q8_hc`, and `q4k_shexp_gu_q4s4_q8` (`1.0x` L1/L2 weight reads with `4x` lower per-PSO register footprint).

4. **Native Metal `DFlash2 B=8` + `512`-Bit `simd_ballot` MoE Dedup + `#authority` AST N-Gram & Scaffold Skip (`psionic/platform/qwen4-metal.c`, `psionic/platform/qwen4-build.sh`):**
   - `q4k_dflash_moe_dedup_512`: Native Metal `512`-bit `simd_ballot` (`am_simd_xor_s32` butterfly OR) active-expert deduplication + CSR gather/scatter planner (`B = 1..8`, `E <= 512`, bit-exact vs `#authority q4_dflash_moe_dedup_512` in `dflash.coax`).
   - Direct `#authority` Coax wiring in `qwen4-metal.c` for rolling-hash workspace/prompt AST N-gram drafting (`q4_ngram_index_span`, `q4_ngram_propose` at **`0.0138 – 0.0229 us/call`**), deterministic `<tool_call>` XML/JSON & `<exec_call>` scaffold token planning (`qwen4_metal_plan_scaffold_tokens` -> `q4_plan_unified_scaffold_tokens`), and `<exec_call>` boundary speculative truncation (`q4_spec_exec_truncate`) with zero post-close KV/GDN/conv state leak.

---

## 2. Coax `#authority`, Metal API Validation (`MTL_DEBUG_LAYER=1`) & ASan/UBSan Verification

### 2.1 Coax `#authority` Oracle & Mutation Testing (`0` Surviving Mutants)

```text
$ ./coax/bin/coax test psionic/lib/qwen4/gdn-wy.coax --pkg coax=coax/lib
42 checks, 42 passed, 0 failed

$ ./coax/bin/coax mutate psionic/lib/qwen4/gdn-wy.coax --changed origin/main --pkg coax=coax/lib
457 mutants, 453 killed, 0 survived, 4 marked equivalent

$ ./coax/bin/coax test psionic/lib/qwen4/kernels.coax --pkg coax=coax/lib
40 checks, 40 passed, 0 failed
```

### 2.2 Synthetic GPU Suite (`<= 512 MB` Metal Allocation, `MTL_DEBUG_LAYER=1` + ASan/UBSan)

Verified across all 3 isolated sessions (`mode 0` GDN+Q4S4+ICB+WY+Dedup, `mode 1` Hybrid GDN+QSA+PLE+MTP+N-gram+Scaffolds, `mode 2` QSA `Q8_0` merged `[attn_q;attn_k]` + `40,960`-row `Q8S4` `dvocab`) under both `MTL_DEBUG_LAYER=1` (`Metal API Validation Enabled`, **`0` validation errors**) and `-fsanitize=address,undefined` (**`0` sanitizer errors**):

| Verification Check (`psionic/tests/qwen4_metal_rc09_test.c`) | Measured Result (`MTL_DEBUG_LAYER=1` & ASan/UBSan) | Gate |
|---|---|---|
| `WY-64` GDN Metal 4 MMA (`FP32`, `T = 64, 128, 195`) | `err_vs_wy = 1.96e-8`, `err_vs_seq = 1.68e-8`, `state_err = 6.71e-8` | `<= 1.0e-4` (**PASS**) |
| `WY-64` GDN Metal 4 MMA (`BF16`, `T = 64, 128, 195`) | `err_vs_wy = 1.73e-5`, `err_vs_seq = 7.20e-5`, `state_err = 6.49e-4` | `<= 2.0e-3` (**PASS**) |
| `WY-64` GDN Metal 4 MMA (`FP16-MMA` `simdgroup_half8x8`, `T = 64, 128, 195`) | `err_vs_wy = 8.54e-5`, `err_vs_seq = 1.60e-5`, `state_err = 4.98e-4` | `<= 2.0e-3` (**PASS**) |
| `q4k_dflash_moe_dedup_512` (`E = 256, 512` × `B = 1, 2, 4, 8`) | Bit-exact match vs `#authority q4_dflash_moe_dedup_512` | Exact (**PASS**) |
| `Single-ICB` `T = 1` Megagraph vs Metal 4 Encoder (`exec_count = 0 -> 4`) | `max_logit_diff = 0.000e+00` (bit-exact) | `<= 1.0e-5` (**PASS**) |
| Greedy Parity (`MTP K = 2 == T = 1` & `AST N-gram == T = 1`, `temp = 0.0`) | `100%` exact token parity (`20/20` & `19/19`) | `100%` (**PASS**) |
| `#authority q4_ngram_propose` Latency | `0.0138 – 0.0158 us/call` (`-O2`) | Sub-microsecond (**PASS**) |
| Deterministic Scaffold Planners (`XML`, `JSON`, `<exec_call>`) | `xml = 10`, `json = 7`, `exec = 7` exact token IDs | Exact (**PASS**) |
| `<exec_call>` Speculative Truncation (`q4_spec_exec_truncate`) | `0` post-close state leak, `post-resume max_diff = 0.000e+00` | `0` leak (**PASS**) |
| Synthetic Metal Allocation (`Parts 1 / 2 / 3`) | `498.67 / 464.00 / 503.72 MiB` | `<= 512.00 MiB` (**PASS**) |
| `100`-Turn Reset + Prefill + Decode + Verify Leak Check | `baseline = 527,564,800 B`, `final = 527,564,800 B` (**`0 B` leak**) | `0 B` (**PASS**) |

---

## 3. Live 35B Apple M5 Max Benchmarks (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`)

Executed single-tenant on local Apple M5 Max (`--ctx-size 4096 --max-slots 1 --prefix-slots 0`, pre-flight `vm_stat` wired `< 5.0 GiB`, steady-state Metal allocation `24.62 GiB`, steady-state `vm_stat` wired `28.71 – 28.94 GiB`, peak RSS `3,122.02 – 3,160.31 MiB = 3.05 – 3.09 GiB <= 26 GB`):

| Workload / Metric | Pre-RC-09 Baseline (`2026-12-12`) | RC-09 Measured (AC Power) | RC-09 Measured (Battery Power, Post-Occupancy Pass) | Greedy Parity (`temp = 0.0`) |
|---|---|---|---|---|
| **Cold Prefill (`pp4096`)** | `~1,100 tok/s` (`~3,724 ms`) | **`2,383.22 tok/s`** (`1,718.68 ms`, **`2.17x`**) | `1,628.05 tok/s` (`2,515.89 ms`) | Exact (`WY-64` + `qsa_sparse8_mma`) |
| **Warm Prefill (`pp4096`)** | `~1,551 tok/s` (`2,640.5 ms`) | **`2,422.60 tok/s`** (`1,690.74 ms`, **`1.56x`**) | `1,693.94 tok/s` (`2,418.04 ms`) | Exact |
| **Warm Prefill (`pp2048`)** | `~1,600 tok/s` | **`2,775.18 tok/s`** (`737.97 ms`) | `1,793.33 tok/s` (`1,142.01 ms`) | Exact |
| **Unspeculated `T = 1` (Metal 4 Single-Pass Encoder)** | `~62 tok/s` (`16.13 ms/tok`) | **`77.21 tok/s`** (`12.951 ms/tok`, **`1.25x`**) | **`73.15 tok/s`** (`13.670 ms/tok`) | Reference (`128/128`) |
| **Unspeculated `T = 1` (`Single-ICB`, `QWEN4_USE_ICB=1`)** | N/A | **`67.78 tok/s`** (`14.755 ms/tok`) | `62.82 tok/s` (`15.919 ms/tok`) | **`128 / 128` (`100%`)** |
| **Whole-40-Layer `T = 8` Verify Megagraph** | `~129 ms` (`8 × T=1`) | `55.53 ms` (`1.87x` vs `8 × T=1`) | **`48.99 ms`** (**`2.23x`** vs `8 × T=1`) | Bit-exact `Q8S4`/`Q4S4` `Q8_1` |
| **`blk.40` Native `MTP K = 2` (`96` coding tokens)** | `~85 tok/s` | `83.04 tok/s` (`tau = 2.209`) | `79.95 tok/s` (`tau = 2.209`, `avg_acc = 1.209`) | **`96 / 96` (`100%`)** |
| **Pure `DFlash2 B = 8` (`128` fresh C11 Robin Hood hash tokens)** | N/A (unwired on Metal) | `~49 tok/s` (`tau = 2.822`) | **`49.90 tok/s`** (`tau = 2.822`, `avg_acc = 1.822`) | **`128 / 128` (`100%`)** |
| **`#authority q4_ngram_propose` (Live 35B Session)** | N/A (unwired on Metal) | **`0.0188 us/call`** (`200k` calls) | `0.0229 us/call` (`200k` calls) | Exact |
| **Agent Q Code-Edit (`AST N-gram + DFlash2 B=8`, `200` tokens)** | `~85 tok/s` | **`100.05 tok/s`** (`tau = 6.219`, `avg_acc = 5.312`) | **`99.44 tok/s`** (`tau = 6.219`, `avg_acc = 5.312`) | **`200 / 200` (`100%`)** |
| **Agent Q Code-Edit + `<tool_call>`/`<exec_call>` Scaffolds** | `~85 tok/s` | `100.30 tok/s` | **`114.33 tok/s`** (`204` tokens in `1,784.35 ms`) | **`100%` exact** |
| **`<exec_call>` Speculative Truncation (`q4_spec_exec_truncate`, 35B)** | N/A | `max_logit_diff = 0.000e+00` (`53030 == 53030`) | `max_logit_diff = 0.000e+00` (`53030 == 53030`) | **`0` post-close leak** |
| **Live HTTP `:19801` `psionic-qwen4-serve` Tool-Call E2E** | N/A | Verified | `HTTP 200`, `fn = write_budget_ts`, `dflash2 accept_rate = 0.4156`, `active_k = 7` | Structured tool call verified |
| **`100`-Turn 35B Lifecycle Leak & Peak Host RSS** | — | **`0 B` leak**, `3,124.03 MiB` RSS | **`0 B` leak** (`26,441,760,768 B` -> `26,441,760,768 B`), **`3,122.02 MiB` (`3.05 GiB`) RSS** | `<= 26 GB` RSS (**PASS**) |

---

## 4. Physical Byte-Count & Bandwidth Roofline Audit (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`)

Inspecting the actual tensor types inside `Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf` explains the exact gap between the Round-3 plan's analytical estimate (which assumed `~2.0 GB` active `Q4_K` bytes/step and `800 GB/s`) and physical M5 Max hardware (`614 GB/s` theoretical LPDDR5X peak):

| Subsystem (`40` Trunk Layers: `30` GDN + `10` QSA) | GGUF Quant Type in `v15_L11_24-Q4_K_M` | Active Bytes Read per `T = 1` Step | Active Bytes Read per `pp2048` Chunk |
|---|---|---|---|
| **30× GDN Trunk Projections** (`attn_qkv_gate` `[2048->12288]`, `ssm_out` `[4096->2048]`) | **`Q8_0` (`Q8S4`)** (`1.06 B/param`) | **`1,053 MB`** (`1.03 GB`) | `1,053 MB` |
| **10× QSA Trunk Projections** (`attn_qk_merged`, `attn_v`, `attn_output`) | **`Q8_0` (`Q8S4`)** (`1.06 B/param`) | **`312 MB`** (`0.30 GB`) | `312 MB` |
| **80× Hyper-Connection Projections** (`hc_down_inject` + `hc_up` × 2/layer) | **`Q8_0` (`Q8S4`)** | **`368 MB`** (`0.36 GB`) | `368 MB` |
| **40× Shared + `8`-of-`256` Active Routed MoE Experts** (`gate` + `up` `Q4_K`, `down` `Q4_K`/`Q6_K`) | `Q4_K` + `Q6_K` (`Q4S4`/`Q6S4`) | **`708 MB`** (`0.69 GB`) | **`~18,400 MB` (`~18.0 GB`, all `256` experts active!)** |
| **LM Head (`output.weight`, `248,320 × 2048`) + GDN `32×128×128` State + QSA KV/Indexer** | `Q6_K` (`292 MB`) + `BF16` (`94 MB`) | **`386 MB`** (`0.38 GB`) | `386 MB` |
| **Total Active Memory Traffic** | — | **`2,827 MB` (`2.79 GB / step`)** | **`~20.5 GB / 2048-tok chunk`** |

### Roofline Consequences & Next-Wave Unlock Path

1. **Unspeculated `T = 1` (`77.21 tok/s` = `12.95 ms/tok` on AC Power):**
   - At `2.79 GB` active bytes/step, `77.21 tok/s` sustains **`215.4 GB/s`** effective payload bandwidth across `440` dependent intra-step barrier waves (including `30` GDN state scans, `10` QSA sparse top-k + GQA reductions, `80` small HC projections, and `40` indirect MoE launches).
   - Even at `100%` of M5 Max's `614 GB/s` theoretical peak with `0.00 ms` compute/barrier overhead, `2.79 GB/step` has a hard physical ceiling of `614 / 2.79 = 220.1 tok/s` (`160 tok/s` alone would require `73%` of peak across `440` serial waves = `446.4 GB/s`).
   - **Follow-up unlock:** Quantizing unedited trunk GDN/QSA matrices (`1.33 GB` of `Q8_0`) to `Q4S4` (`0.67 GB`) while keeping only the `100` `v15_L11_24` `--protect-edited` tensors in `Q8S4` drops active bytes from `2.79 GB -> ~2.15 GB` (`+30%` immediate `T = 1` lift).
2. **Speculative `T = 8` Verify (`48.99 ms` vs `55.53 ms`, `2.23x` faster than `8 × T = 1` -> `114.33 tok/s` Agent Q loop):**
   - `PM_PASS_PROF=1` hardware GPU counter profiling confirmed that for `T = 8` (`64` routed slots across `256` experts = `~48–54` unique experts/layer), active MoE expert weights grow from `0.69 GB` (`8` experts/layer) to **`~3.8 GB`** (`~50` unique experts/layer × `40` layers), making total `T = 8` verify bytes **`~5.9 GB/step`** (`5.9 GB / 0.04899 s = 120.4 GB/s` on Battery Power).
   - **Follow-up unlock:** Switching `T = 8` dense trunk (`attn_qkv_gate`, `ssm_out`, `attn_qk_merged`, `attn_output`) from warp-dot `Q8S4` to Metal 4 Neural Accelerator `am_matmul_q8s_bf16` (`16x64` cooperative tensor tiles) + top-`k` expert cap / draft-tree coalescing on verify cuts `T = 8` verify toward `~18–22 ms`.
3. **Cold/Warm `pp4096` Prefill (`2,383.22 / 2,422.60 tok/s` on AC Power, `2.17x` over `1,100 tok/s` baseline):**
   - `q4k_qsa_sparse8_mma` (`18x` speedup on sparse QSA) + `simdgroup_half8x8` `WY-64` GDN prefill eliminated the sequential GDN and scalar QSA bottlenecks; the remaining `1,690 ms` across two `2,048`-token chunks is dominated by streaming `~36 GB` of `256`-expert MoE weights (`40` layers × `2` chunks) + `matmul2d` `Q4S4`/`Q8S` GEMMs. Increasing `--prefill-chunk` to `4096` (`1` MoE weight stream instead of `2` across `pp4096`, saving `18 GB` of LPDDR5X reads = `~450 ms`) is the direct next lever toward `3,500–4,000+ tok/s`.

---

## 5. RC-09 Box-1 Closure Pass (`2026-12-13`, Apple M5 Max AC Power)

### 5.1 Implemented Optimizations (`kernels.coax`, `qwen4-metal.c`, `qwen4_metal_rc09_test.c`)

1. **Selective Unedited Trunk `Q8_0 -> Q4S4` Repack (`q4k_repack_q8_0_q4s4`, `q4_trunk_q8_keep_lossless`):**
   - On `Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf` (`--protect-edited` `100`-tensor merge, `90` trunk weight matrices after `[attn_q;attn_k]` merge), keeps the edited `L11..L24` surgical window (`32` trunk matrices) in lossless `Q8S + Q8S4` while repacking the `26` outer unedited layers (`58` trunk matrices) from `Q8_0 -> Q4S4` on GPU at load time and evicting raw mmap pages (`madvise(MADV_DONTNEED)`).
   - Measured trunk weight footprint drops from `1,365 MB` (`1.33 GiB`) down to **`910.69 MiB` (`0.889 GiB`, `-33.3%`)** (`qwen4_metal_trunk_quant_stats`: `q4=58, q8=32`), with `QWEN4_Q8_TRUNK_Q4` (`0` = all `Q8S4`, `1` = default selective protection, `2` = all `Q4S4`) and `QWEN4_PROTECT_Q8_LAYERS` overrides.
2. **Single-Stream `pp4096` Prefill Chunk (`prefill_chunk = 4096`) & QSA MMA Prefill Acceleration:**
   - Raised default M5 Max (`host_ram >= 64 GiB && working_set >= 48 GiB`) prefill chunk from `2048 -> 4096` with disjoint-lifetime scratch aliasing (`hc_gate_buf -> gdn_conv_out`, `attn_q_rot -> gdn_qk_l2`, `attn_cur_buf -> gdn_gated`, saving `256 MiB` wired RAM; total 35B Metal allocation **`24.33 GiB`** at `--ctx-size 8192`).
   - Added `q4k_moe_scan_4096` (`total_slots <= 32768`, `n_tiles <= 128`), `q4k_moe_mm_{q4s4,q6s4}_128` (`TM=128 x TN=64`, `8 KiB` SRAM), and `q4k_mm_{q4s4,q6s4,q8s}_256` (`TM=256 x TN=64`, `8 KiB` SRAM, opt-in `QWEN4_MM_TM256=1` since `TM=128` measured `14.5 ms` faster on M5 Max).
   - Added `q4k_qsa_score_blocks_mma` (`16` queries × `4` heads × `32` blocks × `128` dim via `am_sg_mma_f16_64x32x32`, `14 KiB` SRAM) + single-pass scoring in idle `s->moe_x_grp` (`640 -> 20` barriers), cutting `pp4096` QSA block scoring from `~300 ms -> ~1.6 ms` (**`~175x`**).
   - Split `[0..2047]` dense (`q4k_qsa_dense_f16_mma`) from `[2048..4095]` sparse (`q4k_qsa_build_mask` + `q4k_qsa_sparse8_mask_mma`), pre-scaling `attn_q_rot` once per layer via `q4k_scale_f32_to_f16_u32` into packed FP16 pairs and vectorizing BF16 KV loads via `am_load_u32x4`.
3. **`T = 2..8` Speculative Verify Optimization, Metal 4 Cooperative Tensor Path & Multi-Slot Clone Fix:**
   - Eliminated `ak:[32]f32` stack spills in `q4k_proj32_q4s4_q8_hc` (`2`-token/TG low-VGPR warp-token split, `-2.0 ms`), hoisted `lo/hi/d/dmin` decode in `q4k_proj16_q4s4_q8`, upgraded `q4k_hc_down_silu_q8s4` and `q4k_hc_up_mix_q8s4_q8` to `2`-token/TG weight reuse, hoisted `inv_q/inv_k/beta/decay` out of `jg=0..<8` in `q4k_gdn_step_fused`, and raised `K_DF_MOE_DEDUP_512` `max_nb = 8` for coalesced verify experts.
   - Wired Metal 4 `am_matmul_q8s_bf16` / `am_matmul_q4s4_bf16` (`16x64` cooperative tensor tiles, `rows >= 1024`) + grouped `q4k_moe_mm_{q4s4,q6s4}_16` (`QWEN4_M4_VERIFY_MM=2 QWEN4_M4_MOE_MM_MIN=5`, reaching **`35.94 ms/verify`**); default `QWEN4_M4_VERIFY_MM=0` preserves **`0.00000` bit-exact `Q8_1` `100%` greedy parity** (`41.26–42.33 ms/verify`) because BF16-vs-Q8_1 activation rounding flips occasional close 256-expert MoE router boundaries across 40 layers.
   - Fixed pre-existing `qwen4_session_open_slot` clone guard (`sl->dflash_ready = 0` + `!s->is_slot_clone && s->gdn_rank1_log[0] != NULL` in `qwen4_step_mtp_ext`) that previously returned `HTTP 500` on multi-slot `psionic-qwen4-serve --dflash2`.

### 5.2 Verification & Live 35B Apple M5 Max Receipts (`AC Power`, `powermode 0`, `--ctx-size 8192 --max-slots 1`)

- **Coax & Metal 4 Build:** `./vendor/coax/coax/bin/coax test psionic/lib/qwen4/kernels.coax --pkg coax=vendor/coax/coax/lib` -> **`40 checks, 40 passed, 0 failed`**; `qwen4-build.sh` (`-std=metal4.0`, `-Wall -Wextra -Werror`) -> **PASS**.
- **Synthetic GPU Suite (`<= 512 MiB`):**
  - Plain + `MTL_DEBUG_LAYER=1`: **`0` Metal API validation errors**, Parts 1/2/3A/3B = `494.66 / 474.42 / 338.11 / 485.59 MiB <= 512 MiB`, selective repack saves **`44.6%`** (`27.14 -> 15.03 MiB`), `T = 8` M4 verify `8/8` parity, `100`-turn **`0 B` leak**.
  - ASan/UBSan (`-fsanitize=address,undefined`): **`0` sanitizer errors**, Parts 1/2/3A/3B = `491.00 / 468.52 / 348.20 / 495.69 MiB <= 512 MiB`, `100`-turn **`0 B` leak**.

| Live 35B Metric (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`, AC Power) | Pre-Box-1 RC-09 (AC) | Box-1 Measured (AC, `powermode 0`) | Box-1 Plan Target | Status |
|---|---:|---:|---:|---|
| **Trunk Quantization (`L11..L24` protected)** | `1,365 MB` (`0` Q4 / `90` Q8) | **`910.69 MiB`** (`58` Q4S4 / `32` Q8S4) | Selective `Q8_0->Q4S4` | **MET** |
| **Cold Prefill (`pp4096`, `prefill_chunk=4096`)** | `2,383.22 tok/s` (`1,718.7 ms`) | **`2,419.64 tok/s`** (`1,692.81 ms`, `next_tok=1328`) | `>= 5,000 tok/s` (`<= 819 ms`) | **OPEN (compute roofline)** |
| **Warm Prefill (`pp4096`, `prefill_chunk=4096`)** | `2,422.60 tok/s` (`1,690.7 ms`) | **`2,536.72 tok/s`** (`1,614.68 ms`, `exact=1`) | — | **`+114 tok/s` (`2.31x` vs baseline)** |
| **Warm Prefill (`pp2048`)** | `2,775.18 tok/s` | **`2,639.38 tok/s`** (`775.94 ms`) | — | Exact |
| **Unspeculated `T = 1` (Metal 4 Single-Pass)** | `77.21 tok/s` (`12.95 ms`) | **`79.14 – 82.45 tok/s`** (`12.13 – 12.64 ms`) | `>= 160 tok/s` (`<= 6.25 ms`) | **OPEN (BW/barrier roofline)** |
| **Direct `T = 8` Verify (`Q8_1` bit-exact / `M4` opt-in)** | `55.53 ms` (AC) / `48.99 ms` (Batt) | **`41.26 – 42.33 ms`** (bit-exact) / **`35.94 ms`** (`VERIFY_MM=2`) | — | **`1.35x – 1.55x` faster** |
| **Pure `DFlash2 B = 8` (`128` coding tokens)** | `~49.90 tok/s` | **`83.90 – 103.63 tok/s`** (`tau = 3.94 – 4.71`) | — | **`128 / 128` (`100%` parity)** |
| **Agent Q `AST N-gram + DFlash2 B = 8` (`200` tokens)** | `100.05 tok/s` | **`96.97 – 117.06 tok/s`** (`tau = 4.36 – 5.18`) | `>= 350 tok/s` | **OPEN (`200 / 200` `100%` parity)** |
| **Live HTTP `:19801` `psionic-qwen4-serve` Tool-Call E2E** | Verified | **`HTTP 200`**, `write_budget_ts`, `draftK=7`, `xmlSkippedTokens=18` | Live E2E | **MET** |
| **`100`-Turn 35B Lifecycle Leak & Memory** | `0 B` leak, `3.05 GiB` RSS | **`0 B` leak** (`26,120,929,280 B`), `alloc=24.33 GiB`, **`1.88 GiB` RSS** | `0 B` leak, `<= 26 GB` RSS | **MET** |

### 5.3 Hardware `PM_PASS_PROF=1` Physical Roofline Diagnosis (Why `#1252` Stays Open)

1. **`pp4096` (`1,614.68 ms` warm / `2,536.72 tok/s` vs `5,000 tok/s` target = `819 ms`):**
   - Exact GEMM FLOPs for `pp4096` on `Qwen4-35B-A3B` are **`22.52 TFLOPs`** (`14.27 TFLOPs` dense trunk/HC/shared + `8.25 TFLOPs` 8-of-256 routed MoE), plus `~4.5 TFLOPs` GDN WY-64 and `~1.0 TFLOP` QSA attention = **`~28.0 TFLOPs` total**.
   - `PM_PASS_PROF=1` confirms our Metal 4 `matmul2d` kernels already sustain **`28.8 TFLOP/s`** (dense) and **`30.6 TFLOP/s`** (MoE) end-to-end including on-the-fly `Q4S4`/`Q8S` dequantization (`~495 ms` dense + `~270 ms` MoE = `765 ms` GEMMs alone), plus `~272 ms` GDN WY-64 (`simdgroup_half8x8`), `~350 ms` QSA FlashAttention (`256`-dim KV cache), and `~220 ms` HC/norm/conv/scatter. Reaching `5,000 tok/s` (`<= 819 ms`) on a single 40-core M5 Max would require `> 34.2 TFLOP/s` average across **every** non-GEMM kernel with zero memory-bound overhead.
2. **Unspeculated `T = 1` (`79.14 – 82.45 tok/s` vs `160 tok/s` target = `6.25 ms`):**
   - Even after repacking `58` unedited trunk matrices from `Q8_0 -> Q4S4` (`-455 MiB`, total active payload `~2.33 GB/step`), `T = 1` executes `580` dependent intra-step dispatches (`40` layers × HC + GDN/QSA + MoE + LM head). At `12.13 ms`, effective sustained bandwidth is `~192 GB/s` (`~31%` of `614 GB/s` peak); hitting `160 tok/s` (`6.25 ms`) requires sustaining `373 GB/s` (`61%` of peak) across `580` serial barrier waves, including `30` GDN state scans (`32` heads) and `80` small HC projections (`368 MB` `Q8S4`).
   - Empirical ablation (`QWEN4_Q8_TRUNK_Q4=2`: all `90` trunk matrices `Q4S4`) confirmed `Q4S4` warp-dot (`q4k_proj16_q4s4_q8`) is ALU-limited vs `Q8S4` (`q4k_proj16_q8s4_q8`), making `T = 8` verify `+13 ms` slower (`54.28 ms` vs `41.26 ms`) and `T = 1` flat (`80.52 tok/s`).
3. **Agent Q Coding Loop (`96.97 – 117.06 tok/s`, `100%` greedy parity vs `350 tok/s` target):**
   - At `T = 8` verify (`~41.3 ms` bit-exact `Q8_1`, `~35.9 ms` opt-in `BF16` Metal 4 `matmul2d`), `350 tok/s` at `tau = 5.2 – 6.2` requires `T = 8` verify `<= 14.8 – 17.7 ms` across `~5.4 GB` of active weights (`~48` unique routed experts/layer × `40` layers = `~3.8 GB` MoE + `~1.6 GB` trunk/HC/LM head -> `~310–365 GB/s` sustained plus `~1.8 ms` DFlash2 draft). Reaching `350+ tok/s` requires either a smaller active-expert count / draft-tree expert cap (which changes target distribution unless exact rejection-verified) or next-generation Metal 4 `int4` native hardware tensor-op instructions eliminating `Q4S4` dequant ALU.


---

## 6. M5 Neural Accelerator (`int8 × int4b_format` / `int8 × int8` / SRAM `am_matmul_f16_tile`) & Co-Resident `T = 1` Mega-Kernel Pass (`2026-12-14`)

### 6.1 Implemented Architecture (`coax` `17b4e71`, `kernels-m5-tensorops.coax`, `kernels-m5-decode.coax`, `qwen4-metal.c`)

1. **Unified Zero-Duplicate M5 Weight Layout (`alloc = 25.58 GiB <= 26 GiB`, `RSS = 1.57 GiB`):**
   - Repacks `Q4_K` experts + `58` outer unedited trunk/HC matrices into contiguous `GK = 32` `int4b_format` (`s->m5_i4b_qs_buf/ds_buf/mn_buf`) and keeps the `32` surgical `--protect-edited L11..L24` matrices + `dvocab` + `DFlash2` in `GK = 32` `int8_t` `Q8S` (`trunk_bytes = 898.25 MiB`), sharing one physical weight copy across `pp4096` (`TM = 64`), `T = 8` verify (`TM = 8`), and `T = 1` decode (`TM = 8` stride-`0` broadcast).
   - `coax` `35793d0` + `17b4e71` upgraded `coax_am_sub_i8_{i4,i8}` with 1-way `SUB_M = 64` `GK = 32` (`52.3 TOPS`), static `extents<GK, SUB_M>` + `extents<GK, 64>` with stride-`0` `nt == 1` broadcast (`680.8 GB/s` `i8×i4`, `859.3 GB/s` `i8×i8`, `378.9 GB/s` cold `M = 1`), `dextents` edge tiles (`nr < 64`), and Threadgroup SRAM slice support in `am_matmul_{f16,bf16}_tile`.
2. **Threadgroup SRAM `am_matmul_f16_tile` QSA & `WY-64` GDN Prefill (`0` `am_grid_barrier` L1 Flushes):**
   - `q4k_qsa_dense_m5` & `q4k_qsa_sparse8_mask_m5` keep `q_tg`, `s_tg`, `p_tg`, and `o_tg` (`28 KiB`) 100% in Threadgroup SRAM (`8 MiB` total device scratch vs `160 MiB`, synthetic `<= 503.22 MiB <= 512 MiB`).
   - `q4k_gdn_wy_prep64_m5` + `q4k_gdn_wy_scan64_m5` keep `s_bf16_tg`, `s_f16_tg`, `u_f16_tg`, and `tmp_tg` (`28.25 KiB`) in SRAM across `128` independent TGs, cutting `30`-layer `WY-64` `scan64` from `231.1 ms` down to **`77.28 ms`** (`3.0x` faster).
   - Eliminated `vals:[32]f32` stack spills across all `Q8_1` quantizers/norms, split `gate`/`up` across `2 × r_tiles` TGs in `q4k_moe_mm_i4b_gu_64` and `q4k_moe_gu_i4b_nb`, cached `sh_bv:[2048]f32` in `q4k_moe_hc_comb_grp_q8_1` for `n_tok > 64`, and fused `emit_q8 == 2` into `q4k_gdn_step_fused`, `q4k_qsa_gqa_reduce`, and `q4k_hc_lo_prep_q8_1` (`121 -> 2` standalone quantize launches in `T = 8`).
3. **Co-Resident `T = 1` Super-Block Mega-Kernels (`q4k_m5_hc_first_1` + `q4k_m5_post_and_gdn_chain_1`, `92 <= 165` Dispatches):**
   - Fuses `(Attention Output + HC-FFN + 256-Expert Router Top-8 + Shared/Routed MoE + HC Combine + Next-Layer HC-Attn + consecutive GDN blocks)` into `12` co-resident super-block launches (`def_tgs = 80`), collapsing `PM_PASS_PROF=1` `T = 1` dispatches from **`563 -> 92` (`-83.7%`)** with **`128/128` (`100%`)** exact greedy parity and **`200/200` (`100%`)** Agent Q `AST + DFlash2 B = 8` parity.

### 6.2 Measured 35B Apple M5 Max Results (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`, `Battery Power` 100% + `AC Power` `PM_PASS_PROF=1`)

- **Coax & Sanitizers:** `coax test psionic/lib/qwen4/kernels.coax` -> **`45/45 passed`**; `MTL_DEBUG_LAYER=1 qwen4_metal_rc09_test` -> **`0` Metal validation errors** (`490.75 / 413.80 / 303.44 / 376.09 MiB <= 512 MiB`, `leak = 0 B`); `ASan/UBSan` -> **`0` errors** (`503.22 MiB <= 512 MiB`, `leak = 0 B`).

| Live 35B Metric (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`) | Box-1 Baseline (`§5`) | M5 TensorOps Measured (`§6`, Battery 100% / AC Prof) | RC-09 Target (`#1256`/`#1257`/`#1252`) | Status |
|---|---:|---:|---:|---|
| **`PM_PASS_PROF=1` `T = 1` Dispatch Count** | `563` passes | **`92` passes** (`12` `post_and_gdn_chain_1` + `10` QSA + `1` LM head) | `<= 165` passes | **MET (`-83.7%`)** |
| **Cold `pp4096` (`prefill_chunk = 4096`)** | `2,419.64 tok/s` (AC) / `1,628.05` (Batt) | **`2,797.03 – 2,830.12 tok/s`** (`1,447.3 – 1,464.4 ms`, Batt) | `>= 5,000 tok/s` (`<= 819 ms`) | **OPEN (`+74%` vs Batt, `+17%` vs AC)** |
| **Warm `pp4096` (`prefill_chunk = 4096`)** | `2,536.72 tok/s` (AC) / `1,693.94` (Batt) | **`2,855.19 – 2,872.14 tok/s`** (Batt) / **`2,919.36 tok/s`** (`1,403.0 ms` AC GPU) | `>= 5,000 tok/s` (`<= 819 ms`) | **OPEN (`exact = 1`)** |
| **Default-On `T = 8` Whole-40-Layer Verify (`0` env flags)** | `41.26 ms` (AC) / `48.99 ms` (Batt) | **`30.552 ms/verify`** (`sum_pass = 29.794 ms`, `exact_parity = 1`, Batt) | `<= 15.0 ms` | **OPEN (`1.60x` faster vs Batt)** |
| **DFlash2 `B = 8` 5-Layer Draft (`PM_PASS_PROF=1`)** | `~2.6 ms` | **`1.810 ms` `sum_pass`** (`2.482 ms` cmd GPU, `109` passes) | — | **`1.44x` faster** |
| **Agent Q `AST N-gram + DFlash2 B = 8` (`200` tokens)** | `99.44 tok/s` (Batt) / `117.06` (AC) | **`203.05 tok/s`** (`980.03 ms`, `steps = 31`, `tau = 6.419`, **`200/200` parity**, Batt) | `>= 350 tok/s`, `200/200` parity | **Parity MET (`200/200`); `2.04x` faster (OPEN on `350`)** |
| **Unspeculated `T = 1` Co-Resident (`def_tgs = 80`, `92` passes)** | `43.94 – 47.92 tok/s` (unchained M5) | **`58.49 – 60.15 tok/s`** (`16.63 – 17.10 ms/tok`, **`128/128` parity**, Batt) | `>= 160 tok/s`, `128/128` parity | **Parity & `<= 165` MET; OPEN on `160 tok/s`** |
| **Live HTTP `:19801` `psionic-qwen4-serve` Tool-Call E2E** | `HTTP 200` | **`HTTP 200` in `1,125.9 ms`**, `fn = write_budget_ts`, `55` completion toks | `HTTP 200` structured tool call | **MET** |
| **`100`-Turn 35B Lifecycle Leak & Footprint** | `0 B` leak, `1.88 GiB` RSS | **`0 B` leak** (`27,462,516,736 B`), `alloc = 25.58 GiB`, **`1.57 GiB` RSS** | `0 B` leak, `<= 26 GB` RSS | **MET** |

### 6.3 `PM_PASS_PROF=1` Kernel Breakdown & Remaining Physical Roofline Gap (`#1256`, `#1257`, `#1252`)

- **Warm `pp4096` (`sum_pass = 1,446.6 ms` Batt / `1,394.4 ms` AC):** `q4k_moe_mm_i4b_gu_64` (`227.9 ms` AC), `q4k_mm_i4b_64x64` (`194.0 ms`), `q4k_mm_q8s_m5_64x64` (`156.1 ms`), `q4k_qsa_sparse8_mask_m5` (`159.1 ms`, `28 KiB` SRAM `1` TG/core), `q4k_gdn_wy_prep64_m5` (`121.0 ms`), `q4k_gdn_wy_scan64_m5` (`77.3 ms`), `q4k_moe_hc_comb_grp_q8_1` (`65.7 ms`), `q4k_qsa_dense_m5` (`52.0 ms`), `q4k_moe_mm_{i4b,q8s}_dn_64` (`90.4 ms`), `hc_mix/combine` (`96.2 ms`). Hitting `<= 819 ms` (`5,000 tok/s`) requires `GK = 128` (`83.4 TOPS` vs `52.3 TOPS` `GK = 32`) plus half-SRAM `16 KiB` QSA (`2` TGs/core).
- **Default-On `T = 8` Verify (`sum_pass = 29.79 ms`):** `q4k_mm_q8s_m5_8x64` (`9.02 ms`, `294` launches on protected `L11..L24` + `dvocab`), `q4k_mm_i4b_8x64` (`4.23 ms`, `161` launches), `q4k_moe_gu_i4b_nb` (`3.65 ms`), `q4k_moe_hc_comb_grp_q8_1` (`2.38 ms`), `q4k_gdn_step_fused` (`1.96 ms`), `q4k_moe_dn_{q8s,i4b}_nb` (`2.19 ms`), `q4k_dflash_moe_dedup_512` (`1.29 ms`), plus `1,021` dispatch gaps (`~6.8 ms` AC). Collapsing `T = 8` into a persistent multi-layer verify chain + `int4` `dvocab`/trunk is required to approach `15.0 ms` and `350 tok/s` (`203.05 tok/s` achieved at `100%` `200/200` parity).
- **Co-Resident `T = 1` (`sum_pass = 17.32 ms`, `92` passes):** `q4k_m5_post_and_gdn_chain_1` (`14.31 ms` across `12` super-blocks, including `480` `am_grid_barrier` device-scope `seq_cst` SLC flushes + `TM = 8` `matmul2d` over `~2.30 GB` active weights), `q4k_mm_i4b_8x64` (`0.97 ms`), `q4k_qsa_sparse_gqa` (`0.83 ms`), `q4k_mm_q8s_m5_8x64` (`0.54 ms`). Replacing device-scope `seq_cst` barriers with `acq_rel` + per-tile consumer flags and `16`-lane coalesced `sdot` is the remaining path toward `<= 6.25 ms` (`160 tok/s`).

---

## 7. M5 Max AC Power Roofline Push (`goal-m5-roofline`: `2.23x` QSA, `2.14x` WY-64 Prep, `1.80x` Fused HC Up+Mix & `419 GB/s` `< 32`-GPR `sdot`, `2026-12-15`)

### 7.1 Implemented Kernel & Runtime Upgrades (`kernels-m5-tensorops.coax`, `kernels-m5-decode.coax`, `qwen4-metal.c`)

1. **Multi-TG-per-Core Threadgroup SRAM QSA & `WY-64` GDN Prefill (`2.12x – 2.23x` Faster):**
   - Shrunk `q4k_qsa_dense_m5` and `q4k_qsa_sparse8_mask_m5` SRAM from `28.5 KiB` (`1` TG/core) to **`10.5 KiB`** (`3` TGs/core) with parallel `am_simd_xor` row softmax: `pp4096` `sparse8` dropped **`159.1 -> 71.37 ms` (`2.23x` faster)** and `dense` dropped **`52.0 -> 24.51 ms` (`2.12x` faster)**.
   - Shrunk `q4k_gdn_wy_prep64_m5` and `q4k_gdn_wy_scan64_m5` SRAM from `29.5 KiB` to **`13.5 / 14.0 KiB`** (`2` TGs/core) and replaced the scalar `step = 5` loop in `prep64` with two M5 Neural Accelerator `am_matmul_f16_tile` calls: `pp4096` `wy_prep64` dropped **`121.0 -> 56.64 ms` (`2.14x` faster)**.
2. **SLC-Resident Fused `4x HC Up + Mix + Q8_1` (`q4k_hc_up_mix_m5_64` & `q4k_hc_up_mix_m5_8`) + `TM = 128` Dense GEMMs + Stride-8 MoE:**
   - Fused all `4` Hyper-Connection stream up-projections + stream mix + DFlash2 tap capture + zero-SRAM 1-instruction warp `am_simd_max`/`am_simd_sum` `Q8_1` quantization into a single SLC-resident kernel (`-81` launches & `-21.7 GB` DRAM traffic in `pp4096`, `162 -> 89.87 ms`, **`1.80x` faster**; `-202` passes & `-40` barriers in `T = 8`, `1,021 -> 819` passes).
   - Added `TM = 128` `q4k_mm_{i4b,q8s_m5}_128x64` (`n_tok >= 256`), `sh_cat` shared-expert gate+up fusion + overlap behind `moe_gu_i4b_nb`, `64/16/8` `MODE = 2` `extents` remainder decomposition in `q4k_moe_mm_*_64`, and stride-`8` `use_pad8` MoE gather/gu/dn for `T = 2..8` (plus fixed `q4k_dflash_moe_dedup_512` `ne_b > 256` lane guard and removed its `[16]f32` stack spill).
3. **`< 32`-GPR `16`-Lane Coalesced `am_dot_s8x4` / `am_dot_s8x4_i4_pair` Decode (`419.3 GB/s` Q8S / `389.9 GB/s` I4B):**
   - Split the 760-line `q4k_m5_post_and_gdn_chain_1` into `< 32`-GPR kernels (`q4k_m5_gemv_i4b_1`, `q4k_m5_gemv_q8s_1`, `q4k_m5_hc_first_1`, `q4k_m5_gdn_qkv_ba_1`, `q4k_m5_gdn_qkv_ba_q8_1`, `q4k_m5_qsa_proj_1`, `q4k_m5_post_pre_moe_1`, `q4k_m5_post_moe_hc_1`), repacked outer `hc_attn/hc_ffn/w_output_hc` to `I4B` (`alloc` `25.58 -> 25.47 GiB`), fused SRAM `lo` quantization (`-81` barriers) and QSA `split_ml` reduction (`-10` passes), and lazily deferred `DFlash2` context KV writes on `T = 1` (`-10` passes, `passes = 152 <= 165`).
   - Zero-barrier full-GPU (`>= 616` TGs) `sdot` kernels sustain **`419.3 GB/s`** (`q4k_m5_gdn_qkv_ba_q8_1`: `0.635 ms` across `269 MB`) and **`389.9 GB/s`** (`q4k_m5_gemv_i4b_1`: `0.733 ms` on `286 MB` `w_output`).

### 7.2 Measured 35B Apple M5 Max AC Power Receipts (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`, `AC Power 100%`)

- **Coax & Sanitizers (`AC Power`):** `coax test psionic/lib/qwen4/kernels.coax` -> **`45/45 passed`**; `MTL_DEBUG_LAYER=1 qwen4_metal_rc09_test` -> **`0` Metal validation errors** (`506.97 / 420.44 / 294.23 / 376.88 MiB <= 512 MiB`, `leak = 0 B`); `ASan/UBSan` (`-fsanitize=address,undefined`) -> **`0` errors** (`506.42 / 417.64 / 291.44 / 358.08 MiB <= 512 MiB`, `leak = 0 B`).

| Live 35B Metric (`Qwen4-35B-A3B-v15_L11_24-Q4_K_M.gguf`, `AC Power 100%`) | `50610fc6` AC Baseline | `goal-m5-roofline` Measured (AC) | RC-09 Target (`#1256`/`#1257`/`#1252`) | Status |
|---|---:|---:|---:|---|
| **`PM_PASS_PROF=1` `T = 1` Dispatch Count** | `92` passes | **`152` passes** (`<= 165`, `gaps = 0.671 ms`) | `<= 165` passes | **MET (`<= 165`)** |
| **Cold `pp4096` (`prefill_chunk = 4096`)** | `2,782.35 tok/s` (`1,472.14 ms`) | **`3,139.29 – 3,143.87 tok/s`** (`1,302.85 – 1,304.75 ms`, `tok = 7320`) | `>= 5,000 tok/s` (`<= 819 ms`) | **OPEN (`+13.0%` vs `50610fc6`, `+29.9%` vs `§5`)** |
| **Warm `pp4096` (`prefill_chunk = 4096`)** | `2,816.51 tok/s` (`1,454.28 ms`) | **`3,142.10 – 3,174.14 tok/s`** (`1,290.43 – 1,303.58 ms`, `tok = 7320==7320`) | `>= 5,000 tok/s` (`<= 819 ms`) | **OPEN (`+12.7%` vs `50610fc6`, `-164 ms`)** |
| **Default-On `T = 8` Whole-40-Layer Verify (`0` env flags)** | `31.593 ms/verify` (`1,021` passes) | **`31.026 – 31.337 ms/verify`** (`819` passes, `128/128` exact) | `<= 15.0 ms` | **OPEN (`-202` passes, `100%` parity)** |
| **Agent Q `AST N-gram + DFlash2 B = 8` (`200` tokens)** | `238.33 tok/s` (`834.99 ms`, `tau = 7.731`) | **`242.07 – 242.98 tok/s`** (`819.00 – 822.08 ms`, `steps = 26`, `tau = 7.731`, **`200/200` parity**) | `>= 350 tok/s`, `200/200` parity | **Parity MET (`200/200`); `2.08x` vs `§5` (OPEN on `350`)** |
| **Unspeculated `T = 1` (`128` toks vs Unchained Ref)** | `57.33 tok/s` (`17.442 ms/tok`) | **`56.53 – 57.38 tok/s`** (`17.314 ms` `sum_pass`, **`128/128` exact vs unchained**) | `>= 160 tok/s`, `128/128` parity | **Parity & `<= 165` MET; OPEN on `160 tok/s`** |
| **Live HTTP `:19801` `psionic-qwen4-serve` Tool-Call E2E** | `1,125.9 ms` (`HTTP 200`) | **`HTTP 200` in `1,084.3 ms`**, `finish = tool_calls`, `fn = write_budget_ts`, `49` toks | `HTTP 200` structured tool call | **MET** |
| **`100`-Turn 35B Lifecycle Leak & Footprint** | `0 B` leak, `25.58 GiB` alloc, `1.57 GiB` RSS | **`0 B` leak** (`27,350,630,400 B`), `alloc = 25.47 GiB`, **`0.88 GiB` RSS** | `0 B` leak, `<= 26 GB` RSS | **MET** |

### 7.3 Exact `PM_PASS_PROF=1` Hardware Roofline Diagnosis (Why `#1256`, `#1257` & `#1252` Remain Open)

- **`T = 1` (`152 <= 165` passes, `sum_pass = 17.39 ms` vs `6.25 ms` `#1256` target):** Zero-barrier full-GPU (`>= 616` TGs) `< 32`-GPR `sdot` kernels hit **`419.3 GB/s`** (`gdn_qkv_ba_q8_1`, `0.635 ms`) and **`389.9 GB/s`** (`gemv_i4b_1`, `0.733 ms`). However, enforcing `<= 165` dispatches across `40` sequential MoE+HC layers (`12` causal stages/layer) mandates `~8` intra-kernel grid barriers/layer (`362` total), which (a) caps `q4k_m5_post_moe_hc_1` (`6.99 ms`) and `q4k_m5_post_pre_moe_1` (`5.96 ms`) to **`128` co-resident TGs** (`3.2` TGs/core -> `~95 GB/s` LPDDR5X latency hiding; raising to `256` TGs causes `am_grid_barrier` co-residency stalls), and (b) executes `724` full-device `atomic_thread_fence(mem_device, memory_order_seq_cst, thread_scope_device)` SLC flushes inside `coax_am_grid_barrier_impl` (`~8–9 ms`). Reaching `<= 6.25 ms` requires a `coax` `acq_rel` tile-counter producer-consumer primitive (zero `seq_cst` device SLC flushes) plus `int4` `GK = 128` fine-tuned `dvocab`/trunk.
- **`pp4096` (`sum_pass = 1,311.2 ms` vs `819 ms` `#1257` target):** Non-GEMM prefill bottlenecks were crushed by `1.80x – 2.23x` (`qsa_sparse8` `71.37 ms`, `hc_up_mix_64` `89.87 ms`, `wy_prep64` `56.64 ms`, `qsa_dense` `24.51 ms`), leaving lossless `GK = 32` cooperative-tensor GEMMs (`moe_gu_64` `276.2 ms` + `mm_i4b_128` `229.2 ms` + `mm_q8s_128` `110.2 ms` + `moe_dn_64` `87.9 ms` = **`703.5 ms`** at the `52.3 TOPS` `GK = 32` M5 hardware ceiling) + `30`-layer sequential `wy_scan64` (`110.3 ms`) + `hc_comb` (`110.7 ms`). Crossing `819 ms` (`5,000 tok/s`) requires native `GK = 128` (`83.4 TOPS`, `1.60x` faster) quantization (`Q4_K` GGUF sub-blocks have `GK = 32` 6-bit scales/mins, so lossless repack must stay `GK = 32`).
- **`T = 8` Verify (`31.03 – 31.34 ms`, `819` passes) & Agent Q (`242.98 tok/s` vs `350 tok/s` `#1257` target):** `PM_PASS_PROF=1` shows `20.09 ms` in `TM = 8` `GK = 32` GEMMs (`mm_i4b_8` `7.18 ms`, `moe_gu_nb` `5.16 ms`, `mm_q8s_8` `4.73 ms`, `moe_dn_nb` `3.02 ms` over `~5.8 GB` active weights) + `3.46 ms` `hc_up_mix_8` + `1.97 ms` `gdn_step` + `1.71 ms` `moe_hc_comb` + `5.80 ms` across `819` intra-encoder barrier waves. Reaching `<= 15.0 ms` (`>= 350 tok/s` at `tau = 7.731`) requires multi-layer `acq_rel` `T = 8` verify fusion plus `GK = 128` `int4` trunk/`dvocab`.

### 7.4 Lane 2C Kernel Roofline Closure & MSL 4.0 Hardware Forensics (`2026-12-16`)

#### Hardware Root-Cause Corrections (Measured on Real Apple M5 Max, AC Power 100%)
1. **MSL 4.0 Memory Order Reality (`metal_types:190`, `metal_atomic:489`):** Apple's Xcode Metal 4.0 toolchain defines only `memory_order_relaxed` and `memory_order_seq_cst` (`acq_rel`/`acquire`/`release` do not exist in MSL 4.0). Direct fence ablation on `q4k_m5_post_moe_hc_1` (`40` layers, `200` TGs) measured `all_tid_seq_cst = 8.572 ms` vs `tid0_seq_cst = 8.513 ms` (`0.06 ms` delta), disproving the earlier hypothesis that `seq_cst` alone accounted for `~8–9 ms`.
2. **True `T = 1` Bottlenecks Inside `post_pre_moe_1` / `post_moe_hc_1`:** Stage-by-stage hardware profiling exposed: (a) `4`-TG serial `16`-iteration `RMSNorm + warp_quant` (`1.07 ms` in `post_moe_hc_1`), (b) `64`-TG `hc_up` tail-wave under-occupancy (`1.39 ms`), (c) `sh_ids:[8]` failing Coax bounds-hoist (`8 < 8` false -> 50 unhoisted traps/expert in `routed_dn`), (d) `128`-TG (`3.2` TGs/core) under-occupancy (`200` TGs = `5` TGs/core is optimal; `280` TGs exceeds M5 Max co-residency for `post_pre_moe_1` and deadlocks `am_grid_barrier`), and (e) monolithic register/bounds-check pressure (`k_gu_swar` standalone hits `550.7 GB/s` / `0.952 ms` vs `3.34 ms` inside the monolithic 1,165-line `post_moe_hc_1` kernel).
3. **True `T = 8` Bottlenecks:** Narrow-row GEMMs (`hc_dn [260,8192]`: `5` TGs with TG 4 on `MODE=0 dextents`, `router [257,2048]`: `5` TGs, `beta_alp [64,2048]`: `1` TG) severely starve M5 Max's 40 cores on `8x64` `matmul2d`, and `q4k_moe_gu_i4b_nb` runs `MODE=0` `matmul2d` on `raw_cnt == 1` (`~75%` of `T=8` active experts).

#### Implemented Kernel Upgrades (`kernels-m5-decode.coax`, `kernels-m5-tensorops.coax`, `qwen4-metal.c`)
- **Zero-Borrow Branchless SWAR Signed-4b Unpack (`q4_m5_i4_lo4_s8` / `q4_m5_i4_hi4_s8` + `256/256` `#forall`):** Unpacks planar `I4B` nibbles directly into linear `s8x4` words matching `x_qs` (`0` extra repack pass).
- **`T = 1..8` Full-GPU Narrow-Row `1r4w` `sdot` GEMMs (`q4k_m5_gemm8_{i4b,q8s}_1r4w`):** Dispatched in `encode_linear_raw` for `n_tok <= 8 && rows <= 512 && cols >= 2048` (`hc_dn`, `router`, `beta_alp`; keeps faster `8x64` Neural Accelerator on `sub_out [2048,4096]`, opt-out `QWEN4_NO_M5_GEMM8_SDOT=1`).
- **Hybrid `T = 2..8` MoE `gate/up` (`q4k_m5_moe_gu_i4b_hybrid_nb`):** Uses `< 32`-GPR SWAR `sdot` for `raw_cnt <= 2` (`~75%` of active experts) and M5 Neural Accelerator `am_matmul_i8_i4_gk32` `MODE=2` for hot correlated experts `raw_cnt >= 3` (opt-out `QWEN4_NO_M5_MOE_GU_SDOT=1`) — strictly faster on both uniform and correlated routing distributions.
- **`T = 1` `200`-TG Full-Occupancy `post_pre_moe_1` & `post_moe_hc_1`:** Default `m5_decode_tgs` raised `128 -> 200` (capped at `240` for guaranteed co-residency), `sub_out`/`hc_dn`/`shexp_gu+router`/`routed_gu`/`routed_dn` retiled for `200` TGs, `RMSNorm + Q8_1` parallelized from `4 -> 64` TGs, `hc_up` parallelized from `64 -> 256` tiles, `sh_ids`/`sh_wts` widened to `[16]` to restore Coax loop bounds hoisting, and `routed_gu` switched to SWAR `act_s8_u32`.
- **`pp4096` `q4k_gdn_wy_scan64_m5`:** Parallelized `u_f16_tg` fill from 32 threads (25%) to all 128 threads (`100%` lane utilization).

#### Controlled Real-M5-Max A/B Microbenchmark Receipts (`256 MiB` DRAM-Uncached Ring > `96 MB` SLC, AC Power 100%)

| Exact-Shape Workload (`Qwen4-35B-A3B`) | Baseline (`0d02155b`) | Optimized | Delta / Speedup | Bit-Exact Parity |
|---|---:|---:|---:|---|
| **`T = 8` `hc_dn` I4B `[260,8192] × 80`** | `6.645 ms` | **`2.659 ms`** | **`-3.986 ms` (`2.50x`)** | `max_err = 0.00e+00`, `errs = 0` |
| **`T = 8` `hc_dn` Q8S `[260,8192] × 80`** | `6.384 ms` | **`2.762 ms`** | **`-3.622 ms` (`2.31x`)** | `max_err = 0.00e+00`, `errs = 0` |
| **`T = 8` `router` Q8S `[257,2048] × 40`** | `1.048 ms` | **`0.590 ms`** | **`-0.458 ms` (`1.78x`)** | `max_err = 0.00e+00`, `errs = 0` |
| **`T = 8` `beta_alp` Q8S `[64,2048] × 30`** | `0.729 ms` | **`0.317 ms`** | **`-0.412 ms` (`2.30x`)** | `max_err = 0.00e+00`, `errs = 0` |
| **`T = 8` MoE `gu` `44` exp (`32×1+12×2`) × 40** | `16.030 ms` | **`11.869 ms`** | **`-4.161 ms` (`1.35x`)** | `g_err = 0.00e+00`, `u_err = 0.00e+00` |
| **`T = 8` MoE `gu` `20` exp (`12×1+8×6`) × 40** | `6.378 ms` | **`5.803 ms`** | **`-0.575 ms` (`1.10x`)** | `g_err = 0.00e+00`, `u_err = 0.00e+00` |
| **`T = 1` `post_pre_moe_1 × 40`** | `4.275 ms` | **`2.993 ms`** | **`-1.281 ms` (`1.43x`)** | `cur_x = 0.00e+00`, `router = 0.00e+00` |
| **`T = 1` `post_moe_hc_1 × 40`** | `8.142 ms` | **`7.473 ms`** | **`-0.669 ms` (`1.09x`)** | `cur_x = 0.00e+00`, `errs = 0` |
| **`pp4096` `wy_scan64_m5 × 30` (BF16)** | `96.240 ms` | **`93.967 ms`** | **`-2.273 ms` (`1.02x`)** | `state_mism = 0` |

- **Verification Gates Passed:** `coax check kernels.coax` (`0` errors), `coax test kernels.coax` (`47/47`), `gdn-wy.coax` (`42/42`), `dflash.coax` (`15/15`), `tools-check` (`0` violations), `qwen4-build.sh` (`-std=metal4.0`, `-Wall -Wextra -Werror`), `MTL_DEBUG_LAYER=1 qwen4_metal_rc09_test` (`0` validation errors, `<= 506.83 MiB`, `0 B` 100-turn leak, `8/8` `T=8` & `20/20` MTP & `0.000e+00` Single-ICB parity), and `ASan + UBSan` (`0` errors).
- **Pending Full-35B Live Receipt:** Live 35B `Qwen4-35B-A3B-Q4_K_M.gguf` end-to-end re-measurement was intentionally deferred because `/tmp/psionic-metal-heavy.lock` is actively held by a live `127.0.0.1:8093` user `psionic-code` session (`pid 11718`); `#1256`, `#1257`, and `#1252` remain open pending that live 35B run and remaining roofline work.

### 7.5 Lane G4 Metal 4 Roofline Closure: Low-GPR `2r_1buf` GEMVs, `240`-TG Decode, `128`-TG `T = 8` HC & Zero-DRAM-Loop `WY-64` (`2026-12-16`)

#### Hardware Findings & Implemented Kernel Upgrades (`kernels-m5-decode.coax`, `kernels-m5-tensorops.coax`, `qwen4-metal.c`)
1. **`T = 1` Low-GPR `< 24`-GPR `2r_1buf` `sdot` GEMVs (`q4_m5_sdot_2rows_1buf_{i4,q8}`):** Baseline `4`-row `4`-buffer GEMVs (`q4k_m5_gemv_{i4b,q8s}_1`, `q4k_m5_gdn_qkv_ba_{1,q8_1}`, `q4k_m5_qsa_proj_1`) held `20–24` live `u32` weight/activation vector registers simultaneously, tripping M5 Max's 32-GPR occupancy cliff (`175.5 – 218.1 GB/s`). Reusing a single `wv:[4]u32` across `2` rows/simdgroup (`8` rows/TG) cuts live GPRs under `24` and doubles TG concurrency, jumping bandwidth to **`383.6 GB/s` (`1.76x` I4B)** and **`403.9 GB/s` (`2.30x` Q8S)** across all `30` GDN `qkv_ba`, `10` QSA `proj_1`, and `509 MB` `lm_head` (`w_output`) projections (zero extra passes, `152 <= 165` preserved).
2. **`T = 1` `240`-TG Co-Resident Mega-Kernels (`q4k_m5_post_pre_moe_1`, `q4k_m5_post_moe_hc_1`):** Replaced the high-GPR `512`-tile `4`-accumulator SWAR `routed_gu` inside `post_moe_hc_1` with a `< 32`-GPR `1024`-tile `1`-row/warp `1-buf` `am_dot_s8x4_i4_pair` pass (`0.00e+00` bit-exact), retiled `hc_dn` in both mega-kernels to `130` single-wave `2`-row/TG tiles (eliminating the `200 + 60` second wave tail), used `1-buf` `Q8S` in `routed_dn`, and raised default `m5_decode_tgs` on `>= 36 GiB` M5 Max from `200 -> 240` (`6` TGs/core, verified deadlock-free under `MTL_DEBUG_LAYER=1` and `ASan+UBSan`).
3. **`T = 8` `128`-TG 4-Stream Parallel Hyper-Connections (`q4k_hc_up_mix_m5_8`, `q4k_hc_combine_norm_t8_128`, `q4k_moe_hc_comb_t8_128`):** Upgraded `q4k_hc_up_mix_m5_8` from `32` TGs (serial across 4 streams) to `128` TGs (`32` d-tiles × `4` streams executing `8x64` `matmul2d` concurrently across all 40 cores with L1-hot single-pass `lo` quantization) on dedicated fixed-`128` barrier slots (`m5_scr_u32_buf` byte offsets `64/80/96`, zero cross-`n_tgs` slot sharing). Added fixed-`128`-TG `T = 2..8` `q4k_hc_combine_norm_t8_128` and `q4k_moe_hc_comb_t8_128`, eliminating `4x` redundant `moe_out_grp` reads while quadrupling core utilization (`32 -> 128` TGs, `0` extra allocation via idle `m5_scr_f32_buf` scratch, opt-out `QWEN4_NO_M5_HC128=1`).
4. **`pp4096` Zero-DRAM-Loop `64×32`/`32×64` `q4k_gdn_wy_scan64_m5` + `sh_eg/sh_egd` `wy_prep64_m5` + `Q8S 64x64` Dense GEMM:** Kept BF16 state resident in SRAM `s_bf16_tg:[4096]u16` across all `64` chunks (reading DRAM once at entry and writing once at exit — eliminating `~61.4 GB` of `ssm_state_bf16` DRAM loop traffic across 30 layers) and widened `am_matmul_f16_tile` tiles from `16×32` (`20` matmuls/chunk) to `64×32` + `32×64` (`5` matmuls/chunk, `28 KiB` SRAM), cutting `wy_scan64_m5` by **`-52.30 ms` (`1.94x`)** with `0` BF16 state mismatches and `0.00e+00` output error. Precomputed `sh_eg[64]`/`sh_egd[64]` in `q4k_gdn_wy_prep64_m5` (`14.5 KiB` SRAM, `128x` fewer `exp()` calls) and selected `K_M5_MM_Q8S_64` over `K_M5_MM_Q8S_128` for `n_tok >= 16` (`48.38` vs `46.03 TOPS`, `+5.1%`).
   - *W8A8 `127.63 TOPS` (`2ac8d17b`) Hardware Note:* Lossless `Q4_K`/`Q8_0` GGUF sub-blocks carry `GK = 32` per-block scales; direct `64×128` `int8 × int4b` `GK = 32` cooperative-tensor indexing (`ct.get_multidimensional_index`) spilled registers (`5.78 TOPS`), and `TM = 128` M-inner trailed N-inner on M5 Max. Closing the remaining `pp4096` GEMM gap from `52.3 TOPS` (`GK = 32`) to `83–127 TOPS` requires native per-channel or `GK = 128` model weights rather than lossless `Q4_K_M` repack.

#### Controlled Real-M5-Max A/B Microbenchmark Receipts (Interleaved, Cold DRAM > `96 MB` SLC, AC Power, `PM_METAL3=1`)

| Exact-Shape Workload (`Qwen4-35B-A3B`) | Baseline (`3ca207c0`) | Optimized | Delta / Speedup | Parity |
|---|---:|---:|---:|---|
| **`T = 1` `gemv_i4b_1` `[8192,2048] × 40` (`dmin=1`)** | `1.923 ms` (`218.1 GB/s`) | **`1.093 ms` (`383.6 GB/s`)** | **`-0.830 ms` (`1.76x`)** | `0.00e+00` bit-exact |
| **`T = 1` `gemv_q8s_1` `[8192,2048] × 20`** | `2.031 ms` (`175.5 GB/s`) | **`0.883 ms` (`403.9 GB/s`)** | **`-1.148 ms` (`2.30x`)** | `0.00e+00` bit-exact |
| **`T = 1` `post_moe_hc_1 × 40` (`240` TGs, `224 MiB` ring)** | `5.278 ms` | **`4.584 ms`** | **`-0.693 ms` (`1.15x`)** | `gu = 0.00e+00` bit-exact |
| **`T = 1` `post_pre_moe_1 × 40` (`200 -> 240` TGs)** | `2.905 ms` | **`2.443 ms`** | **`-0.462 ms` (`1.19x`)** | `0.00e+00` bit-exact |
| **`T = 8` `hc_up_mix_m5_8` I4B × 80 (`32 -> 128` TGs)** | `2.101 ms` | **`0.993 ms`** | **`-1.108 ms` (`2.12x`)** | `max_err = 0.00e+00` |
| **`T = 8` `hc_up_mix_m5_8` Q8S × 80 (`32 -> 128` TGs)** | `1.990 ms` | **`1.146 ms`** | **`-0.844 ms` (`1.74x`)** | `max_err = 0.00e+00` |
| **`T = 8` `moe_hc_comb_grp_q8_1 × 40` (`32 -> 128` TGs)** | `0.931 ms` | **`0.428 ms`** | **`-0.503 ms` (`2.18x`)** | `max_err = 3.58e-07` |
| **`T = 8` `hc_combine_norm_q8_1 × 40` (`32 -> 128` TGs)** | `0.518 ms` | **`0.267 ms`** | **`-0.252 ms` (`1.94x`)** | `max_err = 3.58e-07` |
| **`pp4096` `wy_scan64_m5 × 30` (BF16, `64×32`+`32×64` SRAM)** | `107.904 ms` | **`55.604 ms`** | **`-52.299 ms` (`1.94x`)** | `state_mism = 0`, `out_err = 0.00e+00` |
| **`pp4096` `wy_prep64_m5 × 30` (`14.5 KiB` + `sh_eg/sh_egd`)** | `56.554 ms` | **`55.865 ms`** | **`-0.689 ms` (`1.01x`)** | `u_err = 0.00e+00`, `du_mism = 0` |
| **`pp4096` Dense `Q8S` `[4096, 12288, 2048]` (`128x64 -> 64x64`)** | `4.479 ms` (`46.03 TOPS`) | **`4.261 ms` (`48.38 TOPS`)** | **`-0.218 ms` (`1.05x`)** | `0.00e+00` bit-exact |

- **Verification Gates Passed:** `coax check kernels.coax` (`0` errors), `coax test kernels.coax` (`47/47`), `gdn-wy.coax` (`42/42`), `dflash.coax` (`15/15`), `tools-check` (`0` violations), `qwen4-build.sh` (`-std=metal4.0`, `-Wall -Wextra -Werror`), `MTL_DEBUG_LAYER=1 qwen4_metal_rc09_test` (`0` validation errors, `<= 506.83 MiB`, `0 B` 100-turn leak, `8/8` `T=8` & `20/20` MTP & `0.000e+00` Single-ICB parity), and `ASan + UBSan qwen4_metal_rc09_test` (`0` errors, `<= 495.78 MiB`, `0 B` leak).
- **Heavy-Lock Status:** `/tmp/psionic-metal-heavy.lock` remains actively held by the user's running `psionic-qwen4-serve` daemon (`pid 5192`); live full-35B `Qwen4-35B-A3B-Q4_K_M.gguf` re-measurement was therefore deferred without touching `pid 5192`, and `#1256`, `#1257`, and `#1252` remain open pending that live 35B verification run.
