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
37 checks, 37 passed, 0 failed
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
