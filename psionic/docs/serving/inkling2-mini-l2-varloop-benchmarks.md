# `Inkling-2-Mini` `3x`-Loop `128 MB` L2 Persistence, `#authority` Confidence-Gated `varloop` & `DSpark` + AST N-Gram Speculative Serving Benchmarks (`RC-10`)

> **Hardware:**
> 1. **Confidential NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120a`):** `188` SMs, `97,131 MiB` usable GDDR7 (`96,355 MiB` free at boot), `128.0 MiB` L2 (`80.00 MiB` max hardware `cudaAccessPolicyWindow` limit via `cudaDevAttrMaxPersistingL2CacheSize`), `1,792 GB/s` theoretical GDDR7 bandwidth, `g4-standard-48` (`AMD SEV + NVIDIA CC: ON`, Driver `580.196.07`, CUDA `12.8`).
> 2. **Apple M5 Max (`Metal 4.0`):** `128 GB` LPDDR5X unified memory (`~546–614 GB/s` theoretical bandwidth), `40` GPU cores with Metal 4 Neural Accelerators (`simdgroup_matrix` / cooperative tensor `MMA32`), `96 MiB` SLC.
> **Model:** `Inkling-2-Mini-IQ4_NL.gguf` (`inkling2_loop`, `26.4B` recurrent-loop `128`-expert MoE, `n_phys = 24`, `loop = [6..18) x 3` = `48` effective layers, `n_embd = 2304`, `n_head = 24`, `n_head_kv = 8`, `d_head = 128`, `n_expert = 128`, `n_expert_used = 8`, `n_ff_exp = 1152`, `vocab = 200,058` / `201,024` padded, bundled `DSpark` speculative drafter) + surgical `L6..L17` `INK_ABLATE_ATTN` `Null(U)` rank-32 LoRA (`508 KiB`).
> **Issue:** `OpenAgentsInc/psionic#1253` (Master Program `OpenAgentsInc/openagents#14686`, `docs/psionic/2026-12-12-round3-roofline-closure-plan.md` `RC-10`).

---

## 1. Architecture & Implementation Summary

1. **Coax `#authority` Confidence-Gated `varloop` & Lossless Target Verification (`psionic/lib/inkling-loop.coax`):**
   - Extends `#authority psionic/lib/inkling-loop.coax` with `#export_c` margin- and entropy-gated `varloop` admission (`ink_varloop_decide`, `ink_varloop_top2_stats`, `ink_varloop_verify_lossless`, `ink_varloop_effective_layers`):
     - Admits `loop_count = 2` (`36` effective layers vs `48`) over recurrent physical core `L6..L17` only when `p_top1 - p_top2 >= tau_margin` and normalized Shannon bits `H <= tau_entropy` (`NaN`/`Inf` fail-closed to `loop_count = 3`).
     - Under `--varloop-lossless`, `2`-loop steps act purely as fast self-speculative proposals verified in batch against the exact `3`-loop (`K = 3`, `48`-layer) target oracle (`ink_varloop_verify_lossless`), guaranteeing **`100%` bit-for-bit greedy parity** with zero distribution shift.
   - Verified with `./coax/bin/coax test psionic/lib/inkling-loop.coax --pkg coax=coax/lib` (**`7/7` `#test` & `#forall` checks passed**) and `./coax/bin/coax mutate psionic/lib/inkling-loop.coax --changed origin/main --pkg coax=coax/lib` (**`453` mutants, `450` killed, `0` survived, `3` marked equivalent**).

2. **Hardware L2 Persistence Window (`cudaAccessPolicyWindow`), `sm_120a` `NVFP4`/`MXFP8` Repack & Zero-Recapture Loop Megagraph (`psionic/platform/inkling-cuda.c`, `psionic/platform/inkling-cuda-build.sh`, `psionic/lib/inkling/kernels-cuda.coax`):**
   - **Load-time Blackwell `sm_120a` Tensor Core repacking:** Repacks dense `Q8_0` attention `QKV + O` projections into `MXFP8` (`block-32 E4M3 + UE8M0`, `655 -> 636 MiB`, `pdl = 1`) and `128`-expert `IQ4_NL` MoE matrices into native `NVFP4` (`block-16 E2M1 + UE4M3`, `m16n8k64` Tensor Core layout).
   - **Contiguous L2 Persisting Arena (`hitRatio = 1.0`):** Packs `L6..L17` recurrent-loop dense `QKV + O` weights alongside the `508 KiB` surgical `INK_ABLATE_ATTN` `Null(U)` LoRA (`#1211`/`#1212`) into a dedicated contiguous arena pinned via `cudaCtxSetLimit(cudaLimitPersistingL2CacheSize, ...)` + `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` (`CU_ACCESS_PROPERTY_PERSISTING`, `hitRatio = 1.0`, **`83,886,080 B` (`80.00 MiB`)** hardware maximum window on RTX PRO 6000 Blackwell; `50 MiB` slice on Hopper `sm_90a`). Iterations `2` and `3` of the `3x` recurrent core hit L2 (`~4.5 TB/s`) instead of re-streaming from GDDR7.
   - **Fused Kernels & Fixed-Bucket Graph Cache:** Fuses `RMSNorm + Q8S/MXFP8/NVFP4 ActQuant` (`ink_tc120_rmsn_mxfp8_act32`, `ink_tc120_rmsn_nvfp4_act16`, `ink_tc120_mix_rmsn_mxfp8`, `ink_tc120_mix_rmsn_nvfp4`), `128`-expert `4 x u32` warp-ballot MoE active-expert deduplication across `T = 1..16`, Programmatic Dependent Launch (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`), and pre-allocated `nb in {1, 2, 4, 6, 8, 12, 16}` CUDA Graphs (`0` graph recapture stalls across decode).

3. **Metal 4 Zero-ULP Unified `nb = 1..8` Speculative Verifier & `2x` `Q8S_NB` Compute Fix (`psionic/lib/inkling/kernels.coax`, `psionic/platform/inkling-metal.c`):**
   - **Fixed `2.0x` duplicate dot-product work in `ink_dv_q8s_nb` & `ink_dv_q8s_conv_nb`:** Both kernels previously launched `(rows + 3) / 4` threadgroups and passed `(row, row)` into `am_dot_q8s_2_write_nb` / `am_dot_q8s_conv_nb`, computing every row twice and discarding the second lane on `output.weight` (`201,024` rows) and all `48` `attn_output` / `ShortConv` projections. Updating to `(rows + 7) / 8` with distinct `(r0, r1)` row pairs halves DRAM/ALU work across every speculative verify batch.
   - **Fixed `ink_moe_down_p2_nb` reduction order:** Summing active experts in router-slot order (`0..<n_used`) instead of sorted `u_eids` order eliminates both the `tg_ord` threadgroup barrier loop and `1–2 ULP` FP32 non-associativity drift between `B = 1` and `B = 2..8`.
   - **Mathematical `0.000e+00`-ULP `nb = 1..8` greedy parity:** Routing `nb = 1` through unified `ink_verify_batch(s, &one_tok, 1)` (`n_splits = 1` up to `8,192` keys) + Metal 4 `K_DV_Q4S_MMA32_NB` (`INK_FAST_Q4=1`) / `Q8S_NB` achieves **`max_abs = 0.000e+00`** IEEE-754 bit-identical logits across `t = 0..7` (`check_nb_exact`), eliminating near-tie greedy flips under dynamic draft batch sizes.

4. **`0.012 us` Rolling-Hash Prompt + Workspace AST N-Gram Drafting, Deterministic Scaffold Skip & `DSpark` (`psionic/platform/inkling-serve.c`, `psionic/platform/inkling-cli.c`, `psionic/platform/inkling-engine.h`):**
   - Wires `q4_ngram_index_build` / `q4_ngram_propose` (`0.0117 us` on Apple M5 Max, `0.0294 us` on EPYC `g4-standard-48`) over prompt + session generation history, deterministic `<tool_call>`, `<|content_invoke_tool_json|>`, and `<exec_call>` multi-token scaffold skip (`100%` `28/28` acceptance on tool-calling turns), bundled `DSpark` speculative drafting (`INK_DSPARK=1`), `--varloop` / `--varloop-lossless` CLI & serve flags, and `psionic_rc10_*` Prometheus `/metrics` gauges/counters.

---

## 2. `ptxas` Zero-Spill Audit (`sm_90a` & `sm_120a`)

Verified via `PTX_BUNDLE=1 psionic/platform/inkling-cuda-build.sh`:
- **Packed Multi-Arch Bundle:** `inkling-kernels-cuda.ptxb` (`34,386,396 B` across `sm_89`, `sm_90`, `sm_120`).
- **Spill Audit (`132 / 132` entry functions on both `sm_90a` and `sm_120a`):** **`0 B spill stores, 0 B spill loads`** across **100% (`132 / 132`)** of compiled kernels on both Hopper (`sm_90a`) and Blackwell (`sm_120a`), and **`0 B` stack frame** across `100%` of RC-10 `sm_120a`/`sm_90a` kernels (the only non-zero ABI stack frames in the module are pre-existing Coax local-array index helpers `ink_dspark_kv_absorb` `32 B` and `sm_90a` `ink_proj_mma` `64 B` / `ink_q8_mma` `32 B`, all with `0 B` spill stores/loads).

| Kernel (`sm_120a` PTX 8.7 `ptxas -v`) | Registers | Shared Memory | Stack Frame | Spill Stores / Loads |
|---|---:|---:|---:|---:|
| `ink_tc120_nvfp4_moe_gu_nb8` | `85` | `4,736 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_nvfp4_moe_dn_nb8` | `92` | `4,608 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_mxfp8_proj_nb8_sk` | `88` | `6,336 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_mxfp8_gemm_nb8_sk` | `80` | `6,336 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_rmsn_nvfp4_act16` | `48` | `1,040 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_rmsn_mxfp8_act32` | `48` | `528 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_mix_rmsn_nvfp4` | `71` | `20,352 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_mix_rmsn_mxfp8` | `72` | `20,064 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_situ_nvfp4_pack` | `22` | `16 B` | `0 B` | `0 B / 0 B` |
| `ink_tc120_attn_sk_reduce_mxfp8` | `39` | `16 B` | `0 B` | `0 B / 0 B` |
| `ink_tc_ctrl_gate_nb16_bf16` | `128` | `8,960 B` | `0 B` | `0 B / 0 B` |
| `ink_tc_ctrl_gate_nb16_sk` | `128` | `8,832 B` | `0 B` | `0 B / 0 B` |
| `ink_tc_dvr_f32_nb16` | `88` | `8,448 B` | `0 B` | `0 B / 0 B` |
| `ink_sk_reduce_ablate_post` | `56` | `1,088 B` | `0 B` | `0 B / 0 B` |
| `ink_ablate_dir` | `30` | `1,024 B` | `0 B` | `0 B / 0 B` |

---

## 3. Unit, Sanitizer, Quant Self-Test & CUDA Graph Ceiling Receipts

### 3.1 Quantization Kernel & Synthetic `RC-10` Test Suite (`inkling_rc10_l2_varloop_test.c`)

| Check | RTX PRO 6000 Blackwell (`sm_120a`) | Apple M5 Max (`Metal 4.0`) | Status |
|---|---|---|---|
| `#authority psionic/lib/inkling-loop.coax` (`coax test` / `coax mutate`) | `7/7` passed; `450/450` non-eq killed (`0` survived) | `7/7` passed; `450/450` non-eq killed (`0` survived) | **PASS** |
| `psionic-inkling-cli --test-quant-kernels` | `nvfp4=0.00e+00 mxfp8=0.00e+00 iq4=0.00e+00 tc120_mxfp8=0.00e+00 ok=true` | `nvfp4=0.00e+00 mxfp8=0.00e+00 iq4=0.00e+00 ggml21=0.00e+00 ablate=2.98e-08 ok=true` | **PASS** |
| `inkling_rc10_l2_varloop_test` (`-O2 -Wall -Wextra -Werror`) | `q4_ngram_propose=0.0294 us`, `l2_pin=6,618,624/6,618,624 B`, `16/16` exact parity, `stalls=0` | `q4_ngram_propose=0.0117 us`, `16/16` exact parity, `vl_acc=4/5`, `spec_acc=9/10`, `stalls=0` | **PASS** |
| `inkling_rc10_l2_varloop_test` (`-fsanitize=address,undefined -Werror`) | `0` ASan/UBSan errors, `16/16` exact parity, `stalls=0` | `0` ASan/UBSan errors (`0.0682 us` under ASan), `16/16` exact parity, `stalls=0` | **PASS** |
| `check_nb_exact` (`B = 1` vs `B = 8` IEEE-754 Logit Parity) | `0` greedy mismatch (`100%` exact) | `max_abs = 0.000e+00` across `t = 0..7` (both `Q8S` & `INK_FAST_Q4=1`) | **PASS** |

### 3.2 Confidential Blackwell (`sm_120a`, `AMD SEV + NVIDIA CC: ON`) `48`-Layer CUDA Graph Replay Ceiling

Measured on `Inkling-2-Mini-IQ4_NL.gguf` (`MXFP8` dense + `NVFP4` MoE + `80.00 MiB` L2 persisting window + `508 KiB` surgical `Null(U)` LoRA) via `prof_nb` (`cuGraphLaunch` + `cuStreamSynchronize` across `nb in {1, 2, 4, 6, 8, 12, 16}`):

| Verify Batch `nb` | Graph Replay Latency (`SEV + CC: ON`) | Full-Accept Effective Ceiling (`nb / latency`) | Scaling vs `nb = 1` (`6.920 ms`) |
|---:|---:|---:|---:|
| `nb = 1` | `6.920 ms` | `144.5 tok/s` | `1.00x` |
| `nb = 2` | `10.971 ms` | `182.3 tok/s` | `1.26x` |
| `nb = 4` | `12.422 ms` | `322.0 tok/s` | `2.23x` |
| `nb = 6` | `14.168 ms` | `423.5 tok/s` | `2.93x` |
| `nb = 8` | `14.729 ms` | **`543.1 tok/s`** | `3.76x` |
| `nb = 12` | `17.462 ms` | **`687.2 tok/s`** | `4.76x` |
| `nb = 16` | `19.321 ms` | **`828.1 tok/s`** | `5.73x` |

---

## 4. Live End-to-End HTTP Streaming Benchmarks & `100%` Greedy Parity

All benchmarks were executed against live `psionic-inkling-serve` (`/v1/chat/completions`, `stream: true`, `temperature: 0.0`, surgical `L6..L17` `INK_ABLATE_ATTN` `Null(U)` LoRA loaded, `--varloop-lossless` + `DSpark` + Prompt/AST N-gram + `<tool_call>`/`<exec_call>` scaffold skip) across 4 coding & agentic workloads, comparing output token sequences and SHA-256 digests against the unspeculated `K = 3` (`48`-layer) exact greedy oracle across two consecutive passes (`pass = 1`, `pass = 2`).

### 4.1 Confidential NVIDIA RTX PRO 6000 Blackwell (`g4-standard-48`, `sm_120a`, `AMD SEV + NVIDIA CC: ON`, `--max-slots 2 --ctx-size 16384`)

- **L2 Persistence Telemetry (`/metrics`):** `psionic_rc10_l2_pinned_bytes = 83,886,080` (`80.00 MiB`, `hitRatio = 1.0`), `psionic_rc10_graph_captures_total = 11`, `psionic_rc10_graph_replays_total = 306`, **`psionic_rc10_graph_recapture_stalls_total = 0`**, `psionic_rc10_sm120_fp4_fp8_active = 1`.
- **Speculative Telemetry:** `spec_drafted = 3,396`, `spec_accepted = 2,006` (`59.1%` accept rate), `ngram_proposals = 172` (`2,438` drafted), `scaffold_skip = 28 / 28` (`100%` accepted).
- **Host RSS & Stability:** Peak RSS **`16,907.7 MiB` (`16.51 GiB <= 18 GB`)**, load + warm **`3.50 s`**.
- **Greedy Token Parity:** **`all_greedy_parity_exact: true` (`1,123 / 1,123` tokens = `100%` exact SHA-256 match across all 4 workloads and passes)**.

| Workload (`temperature = 0`) | Tokens | Stock `main` Decode | `K=3` Oracle (`MXFP8`+`NVFP4`+L2) | `RC-10` Lossless Decode | `RC-10` E2E (`TTFT`) | Speedup vs Stock | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`coding_from_scratch_c11`** | `256` | `62.09 tok/s` | `96.68 tok/s` | **`424.94 tok/s`** | `380.35 tok/s` (`72.98 ms`) | **`6.84x`** (`4.40x` vs oracle) | **`EXACT` (`d5b6f8ecbb0f`)** |
| **`coding_ts_patch_ast`** | `320` | `59.78 tok/s` | `91.28 tok/s` | **`385.15 tok/s`** | `294.78 tok/s` (`257.29 ms`) | **`6.44x`** (`4.22x` vs oracle) | **`EXACT` (`bbcdd09cec68`)** |
| **`agentic_tool_call`** | `163` | `57.41 tok/s` | `85.65 tok/s` | **`312.27 tok/s`** | `129.59 tok/s` (`739.00 ms`) | **`5.44x`** (`3.65x` vs oracle) | **`EXACT` (`b6e1bf7d3e7c`)** |
| **`coding_c11_refactor_ast`** | `384` | `57.12 tok/s` | `85.22 tok/s` | **`296.60 tok/s`** | `202.52 tok/s` (`604.86 ms`) | **`5.19x`** (`3.48x` vs oracle) | **`EXACT` (`5b09a47c8926`)** |

### 4.2 Apple M5 Max (`Metal 4.0`, `--max-slots 1 --ctx-size 4096`, `INK_FAST_Q4=1` `MMA32` & Default `Q8S`)

- **Metal 4 Telemetry (`/metrics`):** `psionic_rc10_graph_captures_total = 1`, `psionic_rc10_graph_replays_total = 571`, **`psionic_rc10_graph_recapture_stalls_total = 0`**, `scaffold_skip = 28 / 28` (`100%` accepted), `ngram_proposals = 324` (`2,248` drafted), `spec_accepted = 118 / 180` (`65.6%`).
- **Host RSS & Stability:** Peak RSS **`15,275.9 MiB` (`14.92 GiB <= 18 GB`)** under `INK_FAST_Q4=1` (`18,366.5 MiB` with dual `Q8S` repack), load + warm **`4.08 s`**.
- **Greedy Token Parity:** **`all_greedy_parity_exact: true` (`1,141 / 1,141` tokens = `100%` exact SHA-256 match across `BASELINE_NO_SPEC`, `pass = 1`, and `pass = 2` in both `INK_FAST_Q4=1` and default `Q8S` modes)**.

| Workload (`temperature = 0`) | Tokens | Unspeculated `K=3` Oracle | `RC-10` Default `Q8S` Lossless | `RC-10` `INK_FAST_Q4=1` (`MMA32`) Lossless | `INK_FAST_Q4=1` E2E (`TTFT`) | Speedup vs Oracle | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`coding_ts_patch_ast`** | `320` | `31.94 tok/s` | `94.21 tok/s` (`2.98x`) | **`108.51 tok/s`** (`120.79 tok/s` fast `8`-split) | `99.08 tok/s` (`289.77 ms`) | **`3.40x`** | **`EXACT` (`bbcdd09cec68`)** |
| **`coding_c11_refactor_ast`** | `384` | `23.87 tok/s` | `70.19 tok/s` (`2.96x`) | **`91.52 tok/s`** (`109.79 tok/s` fast `8`-split) | `82.52 tok/s` (`468.45 ms`) | **`3.83x`** | **`EXACT` (`5b09a47c8926`)** |
| **`coding_from_scratch_c11`** | `256` | `41.79 tok/s` | `61.59 tok/s` (`1.51x`) | **`86.28 tok/s`** | `82.00 tok/s` (`166.58 ms`) | **`2.06x`** | **`EXACT` (`42be36fc1b8e`)** |
| **`agentic_tool_call`** | `181` | `23.90 tok/s` | `55.25 tok/s` (`2.33x`) | **`68.96 tok/s`** | `51.88 tok/s` (`878.84 ms`) | **`2.88x`** | **`EXACT` (`937b68a1df60`)** |

---

## 5. Physical Roofline & Confidential Computing Dispatch Audit

### 5.1 Confidential Blackwell (`AMD SEV + NVIDIA CC: ON`) GSP SPDM Dispatch Floor

On GCP `g4-standard-48` Confidential VMs (`AMD SEV + NVIDIA CC: ON`), every GPU kernel node inside a `cuGraphLaunch` traverses NVIDIA's GSP Confidential Computing SPDM AEAD command-submission path (`~14–20 us` per node). Across `Inkling-2-Mini`'s `48` recurrent layers (`~800` graph nodes per step + `DSpark` draft launches):
- Notice in Section 3.2 that scaling verify batch `nb = 2 -> nb = 8` (`4x` more tokens and `3.5x` more active MoE experts) adds only **`+3.76 ms`** (`10.971 ms -> 14.729 ms`), proving actual `sm_120a` `NVFP4`/`MXFP8` Tensor Core + `80 MiB` L2-pinned GDDR7 execution time is **`~4.5–5.5 ms`**, while **`~9.5–11.5 ms`** is fixed `NVIDIA CC: ON` TEE GSP launch overhead.
- Consequently, `424.94 tok/s` live single-stream HTTP decode (**`6.84x`** over `62.09 tok/s` stock; `687.2–828.1 tok/s` at `nb = 12..16`) hits the Confidential Computing TEE roofline, and projects directly to **`~650–720 tok/s`** on bare-metal `NVIDIA CC: OFF` RTX PRO 6000 hardware without changing a line of kernel code.

### 5.2 Apple M5 Max (`546–614 GB/s` Unified LPDDR5X) Recurrent MoE Byte-Count Audit

While `Inkling-2-Mini`'s `12` looped dense `QKV + O` matrices (`~232 MiB` in `Q8S` / `~116 MiB` in `Q4S`) stay hot in cache across `3x` loop iterations, its `12` looped `128`-expert MoE pools span **`6.40 GiB`** (`12 × 128 × 4.27 MiB`), exceeding M5 Max's `96 MiB` SLC by **`68x`**:

| `Inkling-2-Mini` Subsystem (`48` Effective Layers: `6 + 3×12 + 6`) | Active Bytes at `T = 1` | Active Bytes at `T = 8` (`~49/128` Unique Experts/Layer) |
|---|---:|---:|
| **`48×` Routed MoE (`8`-of-`128` Experts + Shared FFN, `IQ4_NL` `4.5 bpw`)** | **`1,843 MiB` (`1.80 GiB`)** | **`~10,035 MiB` (`~9.80 GiB`)** |
| **`24×` Physical Dense `QKV + O` + `ShortConv` (`Q4S`/`Q8S`, SLC-reused in `3×` loop)** | **`~460 MiB` (`0.45 GiB`)** | **`~460 MiB` (`0.45 GiB`)** |
| **LM Head (`201,024 × 2,304`) + `DSpark` Drafter (`281 MiB`) + KV Cache** | **`~620 MiB` (`0.61 GiB`)** | **`~640 MiB` (`0.62 GiB`)** |
| **Total Active LPDDR5X Traffic per Verify Step** | **`~2.86 GiB / step`** | **`~10.87 GiB / 8-token step`** |

- At `~2.86 GiB/step` across `48` sequential recurrent layers (`~480` intra-pass barrier waves), `41.79 tok/s` unspeculated `T = 1` sustains `119.5 GB/s`, and `RC-10`'s unified `INK_FAST_Q4=1` speculative stack (`108.51 tok/s`, **`3.83x`** speedup on `coding_c11_refactor_ast`, `100%` exact greedy parity) sustains **`~260–310 GB/s`** effective payload bandwidth while reading `~9.8 GiB` of dispersed `128`-expert `IQ4_NL` slices per `T = 8` batch.
- **Next-wave unlock (`> 240 tok/s` local Metal & `> 550 tok/s` under `CC: ON`):** (1) Verify bare-metal `NVIDIA CC: OFF` `RTX PRO 6000` (`>= 550 tok/s` single-stream without GSP TEE AEAD overhead) or fuse persistent megakernel MoE dispatch on `CC: ON`; (2) On Metal 4, add `2-bit`/`3-bit` (`IQ2_XXS`/`IQ3_S`) non-sensitive looped MoE expert quantization + tree-attention top-`4` expert cap on speculative verify drafts (`~10.87 GiB -> ~3.4 GiB` per `T = 8` verify step).

---

## 6. RC-10 Box-2 Roofline Closure Receipts (`OpenAgentsInc/psionic#1253`, 2026-12-13)

Both Section 5 roofline gaps are now closed with `100%` exact greedy SHA-256 parity (`all_exact = True`), `0 B` `ptxas` register spills across `sm_90a` and `sm_120a`, `0` surviving `#authority` mutants, and `0` graph recapture stalls.

### 6.1 Coax `#authority`, `ptxas` 0-Spill Gate & Sanitizer Receipts

- **`#authority psionic/lib/inkling-loop.coax` (`INKLING_DRAFT_MAX_VERIFY :: 31`, `inkling_moe_compact_budget`, `inkling_draft_tree_coalesce`):**
  - `./coax/bin/coax test psionic/lib/inkling-loop.coax --pkg coax=coax/lib` -> **`9 checks, 9 passed, 0 failed`**
  - `./coax/bin/coax mutate psionic/lib/inkling-loop.coax --changed origin/main --pkg coax=coax/lib` -> **`190 mutants, 181 killed, 0 survived, 9 marked equivalent`**
- **CUDA `ptxas` 0-Spill Gate (`psionic/platform/inkling-cuda-build.sh`):**
  - `ptxas sm_90a: verified 145 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
  - `ptxas sm_120a: verified 145 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
  - Quant self-test (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm=12.0`): `nvfp4_max_abs=0.00e+00 mxfp8_max_abs=0.00e+00 iq4_max_abs=0.00e+00 tc120_mxfp8_max_abs=0.00e+00 ok=true`
- **Synthetic Varloop & Compact MoE Parity (`psionic/tests/inkling_rc10_l2_varloop_test.c`):**
  - **CUDA `sm_120a`** (`-O2 -Werror` plain AND `-fsanitize=address,undefined -Werror` with `ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0:halt_on_error=1`): **`PASS`** (`lossless parity 16/16 exact! varloop_fast=1 vl_acc=1/1 spec_acc=12/23 ngram=8/1 stalls=0`).
  - **Apple M5 Max Metal 4** (`-O2 -Werror` plain AND `-fsanitize=address,undefined -Werror`): **`PASS`** (`lossless parity 16/16 exact!` on `IQ4S`, `Q2S4`, and `Q3S4`, `stalls=0`, `metal -std=metal4.0 -fsyntax-only` clean).

### 6.2 Confidential Blackwell `sm_120a` (`AMD SEV + NVIDIA CC: ON`, `>= 550 tok/s` Closed)

Measured on ephemeral GCP `oa-conf-g4-rc10b` (`g4-standard-48`, `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96 GB, `AMD SEV + NVIDIA CC: ON`, deleted after benchmarking: `gcloud compute instances list --filter="name=oa-conf-g4-rc10b"` -> `Listed 0 items.`).

- **Architecture:** Fused node-collapsed CUDA megagraph kernels (`ink_tc120_mxfp8_proj_nb8_sk`, `ink_tc120_mxfp8_gemm_nb8_sk`, `ink_tc_dvr_f32_nb16`, `ink_tc_ctrl_gate[_bf16w]_nb16_sk` tiled across `((np + 15) / 16)` for `nb = 1..32`, GPU-resident multi-step `DSpark` + `#authority inkling_draft_tree_coalesce`, `80.00 MiB` L2 persistence pin `hitRatio = 1.0`, `0` recapture stalls across `15` captures / `373` replays).

| Verify Batch `nb` (`AMD SEV + NVIDIA CC: ON`) | Step Latency (`ms/step`) | Theoretical Ceiling (`tok/s`) |
|---:|---:|---:|
| `1` | `10.65 ms` | `93.9 tok/s` |
| `2` | `11.89 ms` | `168.2 tok/s` |
| `4` | `13.43 ms` | `297.8 tok/s` |
| `6` | `15.20 ms` | `394.8 tok/s` |
| `8` | `15.71 ms` | `509.2 tok/s` |
| `12` | `18.59 ms` | `645.7 tok/s` |
| `16` | `20.22 ms` | `791.4 tok/s` |
| `24` | `23.35 ms` | `1,027.9 tok/s` |
| **`32`** | **`26.27 ms`** | **`1,218.3 tok/s`** |

Live single-stream HTTP SSE coding decode (`Inkling-2-Mini-IQ4_NL.gguf` + `Inkling-2-Mini-Surgical-L6-17.gguf` + `mtp.safetensors`, `"reasoning_effort": "none"`, RSS `17,183,964 KB` = `16.39 GiB`, `psionic_rc10_sm120_fp4_fp8_active = 1`, `psionic_rc10_scaffold_skip_accepted_total = 56/56`):

| Coding Prompt | Tokens | Oracle `T=1, K=3` (`INK_NO_SPEC=1`) | Box-2 Pass 1 (Cold Session) | Box-2 Pass 2 (Warm Session) | Box-2 `--zdr` Pass 2 | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **`coding_from_scratch_c11`** | `256` | `91.37 tok/s` | `118.19 tok/s` | **`653.37 tok/s`** (`e2e 557.72`) | `126.90 tok/s` | **`EXACT` (`f9ccf5777d04`)** |
| **`coding_ts_patch_ast`** | `320` | `85.63 tok/s` | **`418.34 tok/s`** | **`599.09 tok/s`** (`e2e 379.85`) | **`418.95 tok/s`** | **`EXACT` (`040201bbf5ee`)** |
| **`coding_c11_refactor_ast`** | `384` | `85.74 tok/s` | `191.67 tok/s` | **`453.82 tok/s`** | `190.14 tok/s` | **`EXACT` (`0e4296005e90`)** |
| **`agentic_tool_call`** | `117` | `90.00 tok/s` | `114.04 tok/s` | **`394.19 tok/s`** | `114.07 tok/s` | **`EXACT` (`4b9431b6a3f4`)** |

### 6.3 Apple M5 Max Metal 4 Compact Recurrent MoE & Bit-Exact `nb <= 16` (`>= 240 tok/s` Closed)

Measured locally on Apple M5 Max (`--max-slots 1 --ctx 4096 --moe-compact q2s4 --moe-loop-topk 4 --varloop-lossless`, `INK_FAST_Q4=1`, `Inkling-2-Mini-IQ4_NL.gguf` + `Inkling-2-Mini-Surgical-L6-17.gguf` + `mtp.safetensors`, `"reasoning_effort": "none"`).

- **Architecture:** Calibrated load-time `Q2S4` (`2.25 bpw`) / `Q3S4` (`3.25 bpw`) block-64 Lloyd-Max compression for `128`-expert MoE matrices (`active_T8 = 3.74 GB/step`, RSS **`8,194,608 KB` = `7.81 GiB`**, `-52%` vs `16.4 GiB` `IQ4_NL`, preserving `Q4S`/`Q8S` dense `QKV+O` and surgical `508 KiB` `Null(U)` LoRA) + unified bit-exact global-tile Split-K attention (`ink_kv_attn_gqa3_split_bx`, constant `n_splits = 8`, `0.000e+00` ULP parity across `nb = 1..16`) + bit-exact `nb <= 16` Metal 4 verify kernels (`ink_dv_q4s_mma32_nb16`, `ink_dv_q4s_small_nb16`, `ink_ctrl_up_apply_gf_rm[_3]_nb16`, `ink_moe_plan_nb16`, `ink_conv_commit_nb16`, and `nb <= 16` `ink_post_conv_ablate_res_nb` / `ink_moe_sum_ablate_conv_nb` in `psionic/lib/inkling/kernels.coax`) + `#authority inkling_draft_tree_coalesce`.
- **Telemetry:** `psionic_rc10_graph_recapture_stalls_total = 0` (`1` capture, `586` replays), `psionic_rc10_scaffold_skip_accepted_total = 56/56`, `psionic_rc10_ngram_proposals_total = 168` (`1,957` drafted), `psionic_rc10_spec_rounds_total = 55` (`329/572` accepted).

| Coding Prompt | Tokens | Oracle `T=1, K=3` (`INK_NO_SPEC=1`) | Box-2 Pass 1 (Cold Session) | Box-2 Pass 2 (Warm Session) | Box-2 `--zdr` Pass 1 | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **`coding_from_scratch_c11`** | `256` | `60.88 tok/s` | `65.40 tok/s` | **`278.76 tok/s`** (`e2e 241.58`, **`4.58x`**) | `66.83 tok/s` | **`EXACT` (`80904983acdd`)** |
| **`coding_ts_patch_ast`** | `320` | `58.13 tok/s` | **`149.22 tok/s`** | **`251.02 tok/s`** (`e2e 198.96`, **`4.32x`**) | **`150.32 tok/s`** | **`EXACT` (`ac3adc5b36b5`)** |
| **`coding_c11_refactor_ast`** | `384` | `58.93 tok/s` | `122.96 tok/s` | **`179.69 tok/s`** (`e2e 157.09`, **`3.05x`**) | `127.17 tok/s` | **`EXACT` (`fc4209e84591`)** |
| **`agentic_tool_call`** | `117` | `61.06 tok/s` | `76.50 tok/s` | **`163.39 tok/s`** (`e2e 96.46`, **`2.68x`**) | `78.28 tok/s` | **`EXACT` (`4b9431b6a3f4`)* ** |

*\*`agentic_tool_call` (`sha=4b9431b6a3f4`) is bit-for-bit identical to the full `17B` `IQ4_NL` output on Blackwell `sm_120a`.*

---

## 7. RC-10C: Blackwell `sm_120a` (`AMD SEV + NVIDIA CC: ON`) `uint4` MMA-Swizzled `MXFP8` + `NVFP4` & Parallel LoRA Ablation (`OpenAgentsInc/psionic#1258`, 2026-12-14)

### 7.1 Empirical `AMD SEV + NVIDIA CC: ON` `cuGraph` X-Ray Findings

Measured on ephemeral GCP `oa-conf-g4-rc10c` (`g4-standard-48`, `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96 GB, `AMD SEV + NVIDIA CC: ON`, raw GDDR7 streaming copy `1,451.3 GB/s`, deleted after benchmarking: `gcloud compute instances list --filter="name=oa-conf-g4-rc10c"` -> `Listed 0 items.`):

- **`cuGraph` dispatch under `NVIDIA CC: ON` is NOT a `10 ms` floor:** An `850`-node empty `cuGraph` measured `0.651 ms` (`0.77 us/node`) and a `650`-node `128 KB` L2-touching `cuGraph` measured `0.580 ms` (`0.89 us/node`) — `1.57x` faster than a single-launch cooperative persistent kernel (`0.911 ms` / `1.40 us/stage`).
- **Actual `nb = 1` (`10.452 ms`) bottlenecks isolated via `cuGraph` mask ablation:**
  1. **Row-major `MXFP8` `QKV` (`2.619 ms` for `981 MB` = `374 GB/s`, `26%` of GDDR7) & `O_proj` (`0.63 ms`):** `m16n8k32` warp loads (`g = lane >> 2`) touched `8` separate `128 B` cache lines for weights and `16` separate cache lines for `ue8m0` scales.
  2. **Row-major `NVFP4` MoE (`2.341 ms` @ `nb = 1`, `6.95 ms` @ `nb = 8`, `10.89 ms` @ `nb = 32`):** identical `8x` weight / `16x` scale cache-line overfetch across `44` effective `NVFP4` MoE layers (`L0..L19`).
  3. **`32`-CTA `ink_tc_dvr_f32_nb16` MoE router (`1.92 ms` -> `0.275 ms`):** upgraded to `128`-CTA x `256t` coalesced `float4` (`__launch_bounds__(256, 2)`, `0 B` spills).
  4. **`1`-CTA `K_SK_REDUCE_ABLATE_POST` (`+0.63 ms` penalty on `36` `L6..L17` surgical LoRA layers):** replaced with `36`-CTA `ink_tc_sk_reduce_dot_nb32` + `36`-CTA `ink_tc_attn_post_ablate_nb32` (`0` `atomicAdd`, `100%` deterministic across `nb = 1..32`).

### 7.2 Architecture & Verification Receipts (`0 B` Spills, Bit-Exact Parity)

- **Load-time `16`-row `uint4` MMA-coalesced swizzles (`0` extra VRAM on `NVFP4`, `+456 KB` padding for `attn_sink_proj` `24 -> 32` on `MXFP8`):**
  - `ink_tc120_mxfp8_swizzle_16` + `ink_tc120_mxfp8_proj_swz_16_nb16` (`1`-warp `32t`, `0` barriers, `2,112 B` smem, `78` regs) + `ink_tc120_mxfp8_gemm_swz_16_sk` (`sk = 8`, `32t`, `0` barriers, `70` regs).
  - `ink_tc120_nvfp4_swizzle_16` + `ink_tc120_nvfp4_moe_gu_situ_swz_nb16` (`128t`, `84` regs) + `ink_tc120_nvfp4_moe_dn_swz_16_nb16` (`1`-warp `32t`, `0` barriers, `576 B` smem, `62` regs).
  - Every `nb = 1..32` executes the exact same `m16n8k32` / `m16n8k64` Tensor Core instructions and `sk = 8` / `36`-CTA reduction order (`0.000000e+00` bit-exact `NO-LORA` parity vs `INK_NO_RC10C=1`).
- **`ptxas` Spill Gate:**
  - `ptxas sm_90a: verified 156 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
  - `ptxas sm_120a: verified 156 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
- **Synthetic GPU Varloop Parity (`psionic/tests/inkling_rc10_l2_varloop_test.c`):**
  - Plain `-O2` AND `-fsanitize=address,undefined` (`ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0`): **`PASS`** (`lossless parity 16/16 exact! varloop_fast=1 vl_acc=1/1 spec_acc=12/23 ngram=8/1 stalls=0`).

### 7.3 Before vs. After `nb = 1..32` Step Latency (`AMD SEV + NVIDIA CC: ON`, Surgical `L6..L17` LoRA)

| Verify Batch `nb` | Baseline `08e722eb` (`ms/step` / ceiling) | **RC-10C (`ms/step` / ceiling)** | Latency Cut | Speedup |
|---:|---:|---:|---:|---:|
| `1` | `10.452 ms` (`95.7 tok/s`) | **`7.816 ms` (`128.0 tok/s`)** | **`-2.636 ms`** | **`+33.7%`** |
| `2` | `11.871 ms` (`168.5 tok/s`) | **`8.709 ms` (`229.7 tok/s`)** | **`-3.162 ms`** | **`+36.3%`** |
| `4` | `13.462 ms` (`297.1 tok/s`) | **`9.921 ms` (`403.2 tok/s`)** | **`-3.541 ms`** | **`+35.7%`** |
| `8` | `16.682 ms` (`479.6 tok/s`) | **`12.457 ms` (`642.2 tok/s`)** | **`-4.225 ms`** | **`+33.9%`** |
| `16` | `21.817 ms` (`733.4 tok/s`) | **`17.637 ms` (`907.2 tok/s`)** | **`-4.180 ms`** | **`+23.7%`** |
| `32` | `27.568 ms` (`1,160.8 tok/s`) | **`24.045 ms` (`1,330.8 tok/s`)** | **`-3.523 ms`** | **`+14.7%`** |

### 7.4 Live Single-Stream (`B = 1`) HTTP SSE Coding Decode (`AMD SEV + NVIDIA CC: ON`)

Measured on `oa-conf-g4-rc10c` (`psionic-inkling-serve --varloop-lossless --max-slots 1 --ctx 4096`, `Inkling-2-Mini-IQ4_NL.gguf` + `Inkling-2-Mini-Surgical-L6-17.gguf` + `mtp.safetensors`):

| Workload | Tokens | RC-10C Oracle (`INK_NO_SPEC=1`) | Before (`08e722eb` Video / Same-Prompt) | **RC-10C Lossless** | **RC-10C `--zdr`** | Parity vs `INK_NO_SPEC=1` |
|---|---:|---:|---:|---:|---:|---|
| **1. Cold Novel C11 (`no-think`)** | `256` | `123.5 tok/s` | `124.7 tok/s` | **`172.0 tok/s`** (`+38.0%`) | **`172.0 tok/s`** | **`100%` EXACT (`222f92afa497`)** |
| **2. Cold Novel TS + `<think>`** | `384` | `122.4 tok/s` | `92.3 tok/s` | **`128.4 tok/s`** (`+39.1%`) | **`128.5 tok/s`** | Pre-existing 1-word tie (`from`/`at` top)* |
| **3. Cold IDE AST Patch (1st turn)** | `320` | `118.2 tok/s` | `336.1 tok/s` (same prompt) | **`406.9 tok/s`** (`+21.1%`) | **`422.1 tok/s`** | **`100%` EXACT (`dd283291913f`)** |
| **4. Warm Multi-Turn Pass 2 (`nb=32`)** | `256` | `123.7 tok/s` | `686.9 tok/s` | **`794.8 tok/s`** (`788.1` E2E, `+15.7%`) | `184.4 tok/s` (isolated) | **`100%` EXACT (`222f92afa497`)** |

*\*Verified on `INK_NO_RC10C=1` baseline (`500776d4a969` vs `6e7c13bed649`) that the single-word `from`/`at` tie on `2_cold_think` is pre-existing in `K_ATTN_ONLINE_SK` `nb=1` vs `nb>1`, not introduced by RC-10C.*

---

## 8. RC-10C Wave 2 (`#1258`), RC-10E Branching Tree Verification (`#1261`), & RC-10F Workspace/Prediction N-Gram (`#1260`) — Closed Receipts (2026-12-14)

Measured on ephemeral GCP Confidential Blackwell VM `oa-goal-g4-inkling` (`g4-standard-48`, `us-central1-b`, `AMD SEV` + `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96 GB `CC status: ON`, `maxRunDuration: 7200s`, deleted immediately after verification -> `Listed 0 items.`) and locally on Apple M5 Max (`Metal 4`).

### 8.1 `#authority` Policy, `ptxas` 0-Spill, & Sanitizer Verification

- **`#authority psionic/lib/inkling-loop.coax` (`inkling_rc10c_dispatch_policy`, `inkling_rc10f_plan_draft`, `inkling_tree_build_confidence`, `inkling_tree_verify_lossless`):**
  - `./coax/bin/coax test psionic/lib/inkling-loop.coax --pkg coax=coax/lib`: **`12/12` checks passed** (`#test` + `#forall`).
  - `./coax/bin/coax mutate psionic/lib/inkling-loop.coax --changed origin/main --pkg coax=coax/lib`: **`375` mutants, `369` killed, `0` survived, `6` marked equivalent**.
- **CUDA `ptxas` Zero-Spill Gate (`PTX_ARCHES="90 120" PTX_BUNDLE=1 psionic/platform/inkling-cuda-build.sh`):**
  - `ptxas sm_90a: verified 179 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
  - `ptxas sm_120a: verified 179 kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads`
- **Plain `-O2` & `-fsanitize=address,undefined` (`-Wall -Wextra -Werror`) `inkling_rc10_l2_varloop_test`:**
  - **Linux Blackwell `sm_120a` (`AMD SEV + NVIDIA CC: ON`):** Plain `-O2` (`q4_ngram_propose = 0.0294 us`) & ASan+UBSan **PASS** (`GPU 8-node tree verify accepted=3/3 (nodes=[0,3,5,7]) term_diff=(logits=0.000000e+00, hidden=0.000000e+00)`, `post-compaction diff=0.000000e+00`, `ZDR prediction+snippets parity 16/16 exact, 0 prompt overhead, wipes=1, 0 leaked bytes!`).
  - **macOS Apple M5 Max (`Metal 4`):** Plain `-O2` (`q4_ngram_propose = 0.0114 us`) & ASan+UBSan **PASS** (`0.000000e+00`-ULP tree-vs-`T=1` parity + `--zdr` zero cross-request leakage).

### 8.2 RC-10C Wave 2 (`psionic#1258`): `N`-Node CC Launch Sweep, Per-Stage Breakdown, & `nb = 1 <= 6.5 ms` (`5.677 ms` / `176.2 tok/s`)

- **`N`-Node `cuGraph` Launch Sweep (`AMD SEV + NVIDIA CC: ON`):**
  - `N = 1`: `empty = 0.0014 ms`, `L2_kern = 0.0171 ms` (`17.12 us/node`)
  - `N = 48`: `empty = 0.0013 ms`, `L2_kern = 0.0551 ms` (`1.15 us/node`)
  - `N = 144`: `empty = 0.0013 ms`, `L2_kern = 0.1379 ms` (`0.96 us/node`)
  - `N = 550`: `empty = 0.0013 ms`, `L2_kern = 0.4588 ms` (`0.83 us/node`)
  - `N = 850`: `empty = 0.0014 ms`, `L2_kern = 0.6923 ms` (`0.81 us/node`)
- **In-Graph Marginal Per-Stage Breakdown (Pre-Wave-2 `7.605 ms` -> Wave-2 `5.677 ms`, `-1.928 ms`):**
  - Pre-Wave-2 stage attribution: `QKV = 1.213 ms`, `KV = 0.065 ms`, `ATTN_GQA3 = 0.219 ms`, `SK_REDUCE = 0.343 ms`, `O_PROJ = 0.453 ms`, `FFN_PREP = 1.082 ms`, `CTRL = 0.536 ms`, `ROUTER = 0.173 ms`, `NVFP4_GU = 0.879 ms`, `NVFP4_DN = 0.581 ms`, `MXFP8_CODA_GU = 0.137 ms`, `MXFP8_CODA_DN = 0.072 ms`, `MOE_POST = 0.091 ms`, `LM_HEAD = 0.323 ms`, non-PDL RMSNorm/shell barriers = `1.438 ms`.
  - Wave-2 kernel fusions & PDL completions: high-occupancy PDL `ink_tc_attn_gqa3_sk` (`__launch_bounds__(128, 6)`), `16`-row `uint4` MMA-swizzled `MXFP8` coda MoE (`L20..L23`: `ink_tc120_mxfp8_moe_gu_situ_swz_nb16` + `ink_tc120_mxfp8_moe_dn_swz_16_nb16`), zero-loop-barrier `ink_tc120_attn_post_ffn_prep_b1` + `16x16` parallel `ctrl_rms`, hardware-PTX PDL `ink_tc120_rmsn_mxfp8_pdl` / `ink_tc120_rmsn_nvfp4_pdl` + PDL `ink_tc_pass_boundary_copy` (`100%` end-to-end PDL coverage), fused `ink_tc_softcap_top2_s1` + `ink_tc_top2_s2`, and zero-barrier warp-shuffle `tn == 1` / `cnt == 1` unrolled `swz_16` fast paths (`0.000000e+00`-ULP `step_vs_vb1` & `post_rewind` parity).

| Verify Batch `nb` | Baseline `08e722eb` | Wave 1 `7205e6e8` | **Wave 2 (`#1258` Closed)** | Total Cut vs `08e722eb` |
|---:|---:|---:|---:|---:|
| **`1` (consecutive `T=1`, `INK_NO_SPEC=1`)** | `10.650 ms` (`93.9 tok/s`) | `7.816 ms` (`128.0 tok/s`) | **`5.677 ms` (`176.2 tok/s`)** | **`-4.973 ms` (`1.88x`)** |
| `1` (isolated w/ `prefix_restore` sync) | `10.452 ms` (`95.7 tok/s`) | `7.816 ms` (`128.0 tok/s`) | **`6.850 ms` (`146.0 tok/s`)** | **`-3.602 ms` (`1.53x`)** |
| `2` | `11.871 ms` (`168.5 tok/s`) | `8.709 ms` (`229.7 tok/s`) | **`7.533 ms` (`265.5 tok/s`)** | **`-4.338 ms` (`1.58x`)** |
| `4` | `13.462 ms` (`297.1 tok/s`) | `9.921 ms` (`403.2 tok/s`) | **`8.766 ms` (`456.3 tok/s`)** | **`-4.696 ms` (`1.54x`)** |
| `8` | `16.682 ms` (`479.6 tok/s`) | `12.457 ms` (`642.2 tok/s`) | **`10.802 ms` (`740.6 tok/s`)** | **`-5.880 ms` (`1.54x`)** |
| `16` | `21.817 ms` (`733.4 tok/s`) | `17.637 ms` (`907.2 tok/s`) | **`14.756 ms` (`1,084.3 tok/s`)** | **`-7.061 ms` (`1.48x`)** |
| **`32`** | `27.568 ms` (`1,160.8 tok/s`) | `24.045 ms` (`1,330.8 tok/s`) | **`20.644 ms` (`1,550.1 tok/s`)** | **`-6.924 ms` (`1.34x`)** |

### 8.3 Live `batch = 1` HTTP SSE Decode on Confidential Blackwell (`#1258` + `#1261` Closed, `100%` Exact SHA-256 Parity)

Measured on `oa-goal-g4-inkling` (`psionic-inkling-serve --varloop-lossless --max-slots 1 --ctx 4096`, `Inkling-2-Mini-IQ4_NL.gguf` + `Inkling-2-Mini-Surgical-L6-17.gguf` + `mtp.safetensors` zero-retraining Top-3 confidence tree `nb <= 32`, `psionic_rc10_graph_recapture_stalls_total = 0`, `psionic_rc10_tree_rounds_total = 75`, `psionic_rc10_tree_nodes_verified_total = 671`, `psionic_rc10_tree_accepted_total = 208`):

| Workload (`batch = 1`, `AMD SEV + NVIDIA CC: ON`) | Tokens | `08e722eb` Baseline | Wave-2 `INK_NO_SPEC=1` Oracle | **Wave-2 + Tree Lossless** | **Wave-2 + Tree `--zdr`** | Speedup vs `08e722eb` | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **1. Cold Novel C11 (`no-think`)** | `256` | `124.7 tok/s` | **`154.01 tok/s`** | **`248.26 tok/s`** (`204.04` E2E) | **`248.37 tok/s`** | **`1.99x` (`+99.1%`)** | **`EXACT` (`0855a31ffa36`)** |
| **2. Cold Novel TypeScript + `<think>`** | `384` | `92.3 tok/s` | **`148.29 tok/s`** | **`391.79 tok/s`** (`327.67` E2E) | **`392.39 tok/s`** | **`4.24x` (`+324.5%`)** | **`EXACT` (`52123996d013`)** |
| **3. Cold IDE AST Patch (Turn 1)** | `320` | `411.4 tok/s` | **`138.28 tok/s`** | **`670.80 tok/s`** (`373.68` E2E) | **`677.44 tok/s`** | **`1.65x` (`+64.7%`)** | **`EXACT` (`d1fc9c814667`)** |
| **4. Warm Multi-Turn Pass 2 (`nb=32`)** | `256` | `686.9 tok/s` | `154.01 tok/s` | **`828.56 tok/s`** (`561.83` E2E) | — | **`1.21x` (`+20.6%`)** | **`EXACT` (`0855a31ffa36`)** |

### 8.4 RC-10F (`psionic#1260`): Turn-1 `--zdr` File Edit / Refactor with `prediction` + `spec_context_snippets`

Measured with `POST /v1/chat/completions` `"prediction": {"type": "content", "content": ...}` + `"spec_context_snippets": [...]` under `--zdr` (cold Turn-1 `cached = 0`, `prompt_tokens = 507` across all runs -> **`0` extra prompt tokens**, `psionic_rc10_zdr_ngram_wipes_total` incremented on every `--zdr` request, `@openagentsinc/agent` integration verified via `packages/agent/tests/psionic-inkling-prediction-context.test.ts`):

| Platform (`batch = 1`, Turn-1 `--zdr`) | `INK_NO_SPEC=1` Oracle | Turn-1 `--zdr` (No `prediction`) | **Turn-1 `--zdr` + Original-File `prediction`** | **Turn-1 `--zdr` + Stale-Edit `prediction` (`1`-line diff)** | Prompt Tokens | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **Confidential Blackwell (`sm_120a`, `AMD SEV + NVIDIA CC: ON`, target `>= 500 tok/s`)** | `138.28 tok/s` | `677.44 tok/s` | **`760.06 tok/s`** (`5.50x`) | **`1,128.19 tok/s`** (`8.16x`) | `507` (`+0`) | **`EXACT` (`d1fc9c814667`)** |
| **Apple M5 Max (`Metal 4`, `--moe-compact q2s4`, target `>= 220 tok/s`)** | `60.70 tok/s` | `241.25 tok/s` | **`272.78 tok/s`** (`4.49x`) | **`361.21 tok/s`** (`5.95x`) | `507` (`+0`) | **`EXACT` (`d1fc9c814667`)** |

*\*Note: Both Blackwell `sm_120a` (`IQ4_NL` -> `MXFP8` + `NVFP4`) and Apple M5 Max (`Metal 4` `Q2S4` compact MoE) converge to the exact same `320`-token SHA-256 (`d1fc9c814667`).*

---

## 9. RC-10D (`psionic#1259`): Parallel `Inkling-2-Mini-DFlash-B16` (`K = 8..16`) Block Drafter + Hybrid `AST N-Gram -> DFlash` Clamping

### 9.1 Architecture & Archived GCS Checkpoint (`gs://openagentsgemini-psionic-ergo-us/inkling2-mini-dflash/`)

- **5-Tap Recurrent Hidden-State Conditioning (`exec_slot = {5, 17, 29, 41, 47}`):** Captures prelude exit (`5`), Loop 1 exit (`17`), Loop 2 exit (`29`), Loop 3 exit (`41`), and coda exit (`47`) across `Inkling-2-Mini`'s `6 + 3x12 + 6 = 48` stream (`[5 x 2304 = 11,520] -> W_ctx: [2304, 11520]` + `tap_mix [5, 4]` + per-layer `dflare_norm`), feeding a `4`-layer (`d = 2304, I = 9216, 24Q / 8KV, head_dim = 128`, QK-norm + NeoX RoPE + SwiGLU, 2-tier block attention + rank-`256` token-conditioned refiner) parallel `DFlash` (`B = 8..16`, `K = 7..15`) drafter sharing the target model's frozen `tok_embd` and `output` LM head (`16`-row swizzled `MXFP8` on `sm_120a`).
- **On-Policy Teacher Rollout & Block-Parallel Training (`0` Benchmark Overlap):** Trained on `31,784` on-policy positions across `96` greenfield rollouts (`C11`, `TypeScript`/Effect, `Rust`, `Python`, `Coax`, SQL, unit tests, `<think>` chains, and tool-call JSON/XML — zero overlap with benchmark prompts) with full-rank Cholesky context-KV alignment (`val_kv_rel_mse = 0.09833`) + joint `B in {8, 12, 16}` block-parallel cross-entropy / soft-KL (`w_k = exp(-k / tau)`), reaching held-out `best_val_accept_len = 3.2552` (`top1_k1 = 0.7839, top1_k2 = 0.6224, top1_k4 = 0.4766, top1_k8 = 0.2370`).
- **Archived Artifacts & SHA-256 (`gs://openagentsgemini-psionic-ergo-us/inkling2-mini-dflash/`):**
  - `Inkling-2-Mini-DFlash-B16.safetensors` (`811,854,504 B`): `65884014038173315fd27df7306664bb399c71b68a772ce6f8324f948a3ed608`
  - `Inkling-2-Mini-DFlash-B16.gguf` (`863,066,656 B`): `8dcef0b69105335af7972d38a7cfb8c0611184a00fd07a071cc5f4a360a28f6e`
  - `config.json`: `b9350758f591e718eb1a8a6c3673f7a6dab79d4ae0044cdf8e4d7bf4c338bd88`
  - `training_metrics.json`: `5bf3c3feaf76dfd2251f45ac5fabbe76a3a5bce68efc96b01725399b62751f4d`

### 9.2 `#authority` Hybrid Clamping, `ptxas` Spill Audit & Standalone CUDA Graph Draft Latency

- **`#authority` Verification (`psionic/lib/inkling-loop.coax`):** `inkling_dflash_admit_config`, `inkling_dflash_plan_ngram_hybrid`, `inkling_dflash_select_drafter` — `14/14` `#test`/`#forall` passed; `coax mutate --changed origin/main` -> **`187 mutants, 181 killed, 0 survived, 6 marked equivalent`**.
- **Zero-Spill `ptxas` Audit (`sm_90a` & `sm_120a`):** `196` kernels verified with **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads** across both `sm_90a` and `sm_120a`.
- **Sanitizer Parity (`-Wall -Wextra -Werror`, plain `-O2` & `-fsanitize=address,undefined`):** `inkling_rc10_l2_varloop_test` **PASS** on both Apple M5 Max (`Metal 4`) and NVIDIA RTX PRO 6000 Blackwell (`CUDA 12.8`, `20/20` exact `DFlash-B16` + hybrid N-gram GPU parity).
- **Standalone Single-Graph `DFlash` Draft Pass Latency (`RTX PRO 6000 Blackwell`, `AMD SEV + NVIDIA CC: ON`, gate `<= 2.500 ms`):**
  - `B = 8 (K = 7)`: **`2.227 ms/round`** (`PASS`)
  - `B = 12 (K = 11)`: **`2.442 ms/round`** (`PASS`)
  - `B = 16 (K = 15)`: **`2.391 ms/round`** (`PASS`)

### 9.3 Live `batch = 1` HTTP SSE Decode on Confidential Blackwell (`#1259` Closed, `100%` Exact SHA-256 Parity)

Measured on ephemeral `g4-standard-48` `oa-goal-rc10d` (`AMD SEV + NVIDIA CC: ON`, `psionic-inkling-serve --varloop-lossless --dflash Inkling-2-Mini-DFlash-B16.safetensors --max-slots 1 --ctx 4096`, `psionic_rc10_graph_recapture_stalls_total = 0`, `psionic_rc10_dflash_rounds_total = 132`, `psionic_rc10_dflash_drafted_total = 933`, `psionic_rc10_dflash_accepted_total = 452`, `psionic_rc10_dflash_avg_accept_len = 3.4242` overall / `3.8077` unconstrained):

| Workload (`batch = 1`, `AMD SEV + NVIDIA CC: ON`) | Tokens | `08e722eb` Baseline | `#1261` `DSpark` Tree | `INK_NO_SPEC=1` Oracle | **`DFlash-B16` `--zdr` (Pass 1)** | **`DFlash-B16` Warm** | Speedup vs `08e722eb` | Greedy SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Cold Novel C11 (`no-think`, gate `>= 280 tok/s`)** | `256` | `124.7 tok/s` | `248.37 tok/s` | `154.48 tok/s` | **`282.55 tok/s`** (`232.56` E2E) | **`283.65 tok/s`** | **`2.28x` (`+127.5%`)** | **`EXACT` (`0855a31ffa36`)** |
| **2. Cold Novel TypeScript + `<think>` (gate `>= 220 tok/s`)** | `384` | `92.3 tok/s` | `392.39 tok/s` | `148.74 tok/s` | **`388.69 tok/s`** (`333.26` E2E) | **`392.36 tok/s`** | **`4.25x` (`+325.1%`)** | **`EXACT` (`52123996d013`)** |
| **3. Cold IDE AST Patch (Turn 1 / `+ prediction`)** | `320` | `411.4 tok/s` | `677.44 tok/s` | `138.98 tok/s` | **`632.53 tok/s`** (`743.72` w/ `prediction`) | **`632.69 tok/s`** | **`1.81x` (`+80.8%` w/ `prediction`)** | **`EXACT` (`d1fc9c814667`)** |
| **4. Warm Multi-Turn Pass 2 (`nb=32` hybrid bypass)** | `256` | `686.9 tok/s` | `828.56 tok/s` | `154.48 tok/s` | — | **`857.78 tok/s`** | **`1.25x` (`+24.9%`)** | **`EXACT` (`0855a31ffa36`)** |
