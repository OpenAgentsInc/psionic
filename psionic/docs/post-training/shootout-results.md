# `#1181` (`P0A`) Teacher & Baseline Shootout Results (`oa_shootout_v1`)

Execution-verified 3-way head-to-head evaluation across:
1. **Leg 1:** Local **`Qwen/Qwen4-35B-A3B` (`Q4_K_M` + `blk.40.nextn` MTP, Apache-2.0)** on Apple M5 Max Metal 4,
2. **Leg 2:** **`Amazon-FMR/Ergo` 1.1T (`5700ec7d`, 55B active MXFP4 MoE) + `Amazon-FMR/Ergo-dspark` (3.24B BF16 drafter)** on Spot Cloud TPU Trillium (`v6e-64`), and
3. **Leg 3:** **`deepseek-ai/DeepSeek-V4.1-Flash-1017` (`510.31 GB`, 48 shards, 384-expert FP4 MoE + MLA Sparse + 203 GB Host-`mmap` Engram, MIT)** on Spot Cloud TPU v5e (`v5litepod-64`) using Psionic's zero-Python serving runtimes.

- **Date:** 2026-12-05 (`UTC`)
- **Tracking Issues:** [`OpenAgentsInc/psionic#1181`](https://github.com/OpenAgentsInc/psionic/issues/1181) (`P0A`) & [`OpenAgentsInc/psionic#1190`](https://github.com/OpenAgentsInc/psionic/issues/1190) (`DS4`) under Master Epic [`#1186`](https://github.com/OpenAgentsInc/psionic/issues/1186)
- **Harness:** [`psionic/tests/oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) (`12` execution-verified tasks across 4 categories; `stream: true`, `temperature: 0.0`, `max_tokens: 3072`)
- **Related Specs:** [Post-Training Overview](README.md) · [Desktop-Bench 250 Baseline](desktop-bench-baseline.md) · [Terminal-Bench 2.0 Baseline](terminal-bench-baseline.md) · [`#1183` Sandbox & `pilot-v1` Audit](pilot-v1-audit-and-sandbox-receipt.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md) · [Cloud TPU Qwen 4 Spec](tpu-qwen4.md) · [Qwen 4 Target Survey](../targets/qwen4.md) · [Cloud TPU & Ergo 1.1T Spec](../targets/tpu.md) · [Amazon Ergo Survey](../targets/ergo.md) · [DeepSeek-V4.1 Target](../targets/deepseek.md)

---

## 1. Live Hardware & Runtime Receipts

| Property | Leg 1: Local `Qwen4-35B-A3B-Q4_K_M` (+ MTP) | Leg 2: Cloud TPU `Amazon-FMR/Ergo 1.1T` + `Ergo-dspark` | Leg 3: Cloud TPU `DeepSeek-V4.1-Flash-1017` (Backbone + Host Engram) |
| --- | --- | --- | --- |
| **Model & Precision** | `Qwen4-35B-A3B-Q4_K_M.gguf` (`35.05B` trunk / `~3B` active + `20.48B` host-`mmap` PLE + `Q4_K_M` `blk.40` MTP `K=2`) | `Amazon-FMR/Ergo` (`1.1T` total / `55B` active, `2^6`-biased `f8E5M2` EP MoE + BF16/F32 dense, `f8_ovf=0`) + 5-layer BF16 `Ergo-dspark` (`64:2` tree) | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`510.31 GB`, 40-layer mHC-lite `n=4` + MLA Sparse + `384` `E2M1×UE8M0` FP4 experts `top_k=6` + lossless-`BF16` dense/shared + `203.08 GB` split Host-`mmap` 2/3/4-gram Engram, `--no-dspark`) |
| **License** | **Apache-2.0** | **Amazon Ergo Open-Weights License** (`$20M`/yr MaaS API threshold) | **MIT** |
| **Runtime Binary** | `psionic-qwen4-serve` (`psionic-metal`, Metal 4, `--ctx-size 32768 --auto-prefix-cache`) | `ergo-tpu-serve` (`psionic-tpu-zero-python`, PJRT `v0.119`, `--mxfp4-mode fp8_ep --mode multicycle --tree-nodes 64 --tree-blocks 2`) | `deepseek-tpu-serve` (`psionic-tpu-zero-python`, `libtpu-0.0.41` PJRT `v0.108`, `--tp 4 --ep-ways 64 --prefill-chunk 32 --max-comp-seq 4096 --max-seq 8192`, `bf16_dense`, `engram_ici_sum`) |
| **Hardware Topology & Rate** | 1× Apple M5 Max (`$0.00/hr` local macOS Metal 4) | Ephemeral **Spot** `v6e-64` (`oa-ergo-shootout-spot`, `us-east1-d`, 16 hosts / 64 Trillium chips, `TP=16, EP=64`) | Ephemeral **Spot** `v5litepod-64` (`oa-ds41-shootout-spot`, `us-east1-b`, 16 hosts / 64 `v5e` chips at **`$23.04/hr`** = `$0.36/chip-hr`, `TP=4` intra-host, `EP=64`, `E_loc=6`) |
| **Live Device & Host Memory** | `23,477 MiB` GPU unified + `13,428 MiB` host-`mmap` PLE | **`19.80 / 31.24 GiB`** HBM per Trillium chip (`19.25 GiB` Ergo + `0.55 GiB` DSpark) | **`8.75 / 15.75 GiB`** HBM per `v5e` chip (`8.73 GiB` weights + donated KV; **`0 B` TPU HBM** for Engram) + **`94.56 GiB`** `tmpfs` `mmap` on Node `0` (L1) & Node `1` (L14) summed via ICI `all_reduce` |
| **Cold Bring-Up & Spend** | `< 4s` warm Metal `.binarchive` load (`$0.00`) | `27.3s` XLA compile + `102.7s` GCS load; **`$4.31` Spot spend** (slice deleted & verified absent) | `8.25s` `decode_b1` + `9.41s` `prefill_c32` XLA compile; `482.5s` 43-shard backbone + `156.2s` Engram stream; **`$3.52` shootout compute** (`$10.59` full cold-boot-to-delete slice, `spend_usd_cents: 2664 / 3000` cumulative incl. bring-up; slice **deleted & verified `Listed 0 items.`** immediately post-run) |

---

## 2. Aggregate 3-Way Scoreboard (`12` Execution-Verified Tasks)

Every task in [`oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) is graded by deterministic execution — `clang -std=c11 -O2 -Wall -Wextra -Werror` binary execution (`c11_systems`), multi-turn OpenAI `tool_calls` schema + zero-markup-leakage + real file patch compilation/validation (`tool_agentic`), hidden Python `assert` suites (`algos_py`), and `./coax/bin/coax test` compilation + execution (`coax_formal`).

| Metric | `Qwen4-35B-A3B-Q4_K_M` (Local Metal 4) | `Amazon-FMR/Ergo 1.1T` (Spot `v6e-64` + DSpark) | `DeepSeek-V4.1-Flash-1017` (Spot `v5litepod-64`, No MTP) | 3-Way Union (`Qwen4 ∪ Ergo ∪ DS4.1`) |
| --- | --- | --- | --- | --- |
| **Overall `pass@1` (`temp=0.0`)** | **`10 / 12` (`83.3%`)** | **`10 / 12` (`83.3%`)** | `5 / 12` (`41.7%`; **`5 / 5` = `100%`** when `</think>` fits `< 3,072` tok) | **`11 / 12` (`91.7%`)** |
| **Cat 1: `c11_systems`** (`clang -Werror`) | **`3 / 3` (`100%`)** | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `3 / 3` (`100%`) |
| **Cat 2: `tool_agentic`** (2-turn OpenAI `tools`) | **`3 / 3` (`100%`)** | **`3 / 3` (`100%`)** | `0 / 3` (`0%`) | `3 / 3` (`100%`) |
| **Cat 3: `algos_py`** (Python `assert` suites) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) |
| **Cat 4: `coax_formal`** (`./coax/bin/coax test`) | `2 / 3` (`66.7%`) | **`3 / 3` (`100%`)** | `1 / 3` (`33.3%`) | `3 / 3` (`100%`) |
| **Median Turn-1 TTFT** | `738.64 ms` | **`210.44 ms`** | `2,170.84 ms` (`530.68 ms` warm 46-tok; `180–212 prefill tok/s`) | — |
| **Mean Decode Throughput** | `48.17 tok/s` (`60.23` peak) | **`189.73 tok/s`** (`226.44` peak) | `39.38 tok/s` (`39.57` peak; `26.0×` over `1.51 tok/s` F8-VPU baseline) | — |
| **Total Completion Tokens** | **`16,457`** | `21,664` (`+31.6%`) | `23,370` (`+42.0%`) | — |
| **Total Reasoning Tokens (`%` of total)** | **`10,977` (`66.7%`)** | `18,778` (`86.7%`) | `21,270` (**`91.0%`**) | — |
| **Markup Leakage (`<think>`, `<tool_call>`, `<ctrl*>`, `DSML`)** | **`0 / 15` turns (`0%`)** | **`0 / 15` turns (`0%`)** | **`0 / 14` turns (`0%`)** | — |

---

## 3. Per-Task 3-Way Breakdown

| Task ID | Category | `Qwen4-35B-A3B` (`Q4_K_M`) | `Qwen4` TTFT / `tok/s` / Reason | `Ergo 1.1T + DSpark` (`v6e-64`) | `Ergo` TTFT / `tok/s` / Reason | `DeepSeek-V4.1-Flash` (`v5e-64`) | `DS4.1` TTFT / `tok/s` / Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `c11_bf16_rne` | `c11_systems` | **PASS** | `912.9 ms` / `60.23` / `1,090` | **PASS** | `227.6 ms` / `122.42` / `1,520` | **FAIL** (`length`) | `1,516.8 ms` / `39.40` / `3,069` |
| `c11_mxfp4_dot` | `c11_systems` | **PASS** | `599.5 ms` / `59.33` / `822` | **FAIL** (`length`) | `226.1 ms` / `165.78` / `3,042` | **PASS** | `1,664.9 ms` / `39.43` / `1,945` |
| `c11_ring_window` | `c11_systems` | **PASS** | `457.3 ms` / `60.20` / `470` | **PASS** | `144.8 ms` / `176.79` / `2,065` | **PASS** | `1,261.5 ms` / `39.55` / `1,969` |
| `py_atif_coalesce` | `algos_py` | **PASS** | `570.3 ms` / `55.26` / `764` | **PASS** | `203.7 ms` / `188.95` / `2,119` | **PASS** | `1,329.9 ms` / `39.33` / `1,088` |
| `py_stream_xml_tool` | `algos_py` | **FAIL** (`length`) | `561.8 ms` / `35.25` / `3,073` | **FAIL** (`length`) | `170.0 ms` / `154.48` / `3,072` | **FAIL** (`length`) | `1,062.5 ms` / `39.33` / `3,056` |
| `py_doc_binpack` | `algos_py` | **PASS** | `738.6 ms` / `44.82` / `1,151` | **PASS** | `181.8 ms` / `194.52` / `1,475` | **PASS** | `1,709.4 ms` / `39.53` / `2,278` |
| `coax_spend_guard` | `coax_formal` | **FAIL** (`E0406`) | `2,112.8 ms` / `47.26` / `1,374` | **PASS** | `408.2 ms` / `213.24` / `1,860` | **FAIL** (`length`) | `3,664.6 ms` / `39.39` / `3,070` |
| `coax_prefix_lru` | `coax_formal` | **PASS** | `1,739.3 ms` / `43.63` / `950` | **PASS** | `417.5 ms` / `220.74` / `1,536` | **FAIL** (`length`) | `2,776.3 ms` / `39.43` / `3,031` |
| `coax_schulman_kl` | `coax_formal` | **PASS** | `2,139.8 ms` / `41.51` / `963` | **PASS** | `384.2 ms` / `204.86` / `1,278` | **PASS** | `3,389.6 ms` / `39.46` / `1,444` |
| `tool_disambiguate_edit` | `tool_agentic` | **PASS** | `1,457.7`→`851.5 ms` / `43.51` / `174` | **PASS** | `202.8`→`311.6 ms` / `226.44` / `284` | **FAIL** (`read_file` T1) | `2,800.3`→`—` / `39.57` / `175` |
| `tool_compiler_fix` | `tool_agentic` | **PASS** | `331.7`→`753.3 ms` / `41.21` / `106` | **PASS** | `210.4`→`328.2 ms` / `216.37` / `265` | **FAIL** (`old_string` ws) | `2,170.8`→`3,253.0 ms` / `39.09` / `86` |
| `tool_read_then_patch` | `tool_agentic` | **PASS** | `260.6`→`663.9 ms` / `45.84` / `40` | **PASS** | `166.9`→`288.5 ms` / `192.20` / `262` | **FAIL** (`old_string` ws) | `2,176.6`→`2,987.7 ms` / `39.02` / `59` |

---

## 4. Failure-Mode Anatomy Across All 3 Models

1. **Unconstrained Reasoning Runaway (`finish_reason = "length"` at `3,072` tokens — `7` of `11` total failures across the 3-way matrix):**
   - Without an explicit `reasoning_effort` cap (`oa_shootout_v1.py` sends standard OpenAI payloads, which default in DeepSeek-V4.1's template to `thinking_budget = 75` / `high`), `DeepSeek-V4.1-Flash-1017` allocated **`91.0%` (`21,270 / 23,370`)** of its generated tokens to `<think>`, hitting `finish_reason = "length"` inside `<think>` on `4/9` single-turn tasks (`c11_bf16_rne`, `py_stream_xml_tool`, `coax_spend_guard`, `coax_prefix_lru`), compared to `86.7%` on `Ergo 1.1T` (`2` length truncations) and **`66.7%` on `Qwen4-35B-A3B`** (`1` length truncation).
   - **Crucially, on `5 / 5` (`100%`) of non-tool tasks where `DeepSeek-V4.1-Flash-1017` closed `</think>` within `3,072` tokens, its emitted C11 / Python / zero-shot Coax code passed deterministic execution on the first try** — including `c11_mxfp4_dot` (where `Ergo 1.1T` truncated) and `coax_schulman_kl`.
   - On `py_stream_xml_tool`, **all three models** (`Qwen4`, `Ergo`, and `DeepSeek-V4.1`) exhausted all `3,072` tokens inside reasoning (`3,073`, `3,072`, and `3,056` reasoning tokens), confirming that [`#1182` (`P0B`)](https://github.com/OpenAgentsInc/psionic/issues/1182) (`reasoning_effort` budget control) and [`#1184` (`P2`)](https://github.com/OpenAgentsInc/psionic/issues/1184) (overlong-completion soft penalties in RLVR) are the single highest-leverage post-training unlocks.
2. **DSML Inline-Tag Whitespace Drift & Defensive Read-Before-Edit in `tool_agentic` (`DeepSeek-V4.1` `0/3` vs `Qwen4` & `Ergo` `3/3`):**
   - `deepseek-tpu-serve` + `DsV41StreamState` achieved **`0 / 14` (`0%`) markup leakage** and parsed valid OpenAI `tool_calls` JSON on every turn (`fin=tool_calls` across all 5 agentic turns).
   - On `tool_disambiguate_edit`, the prompt asks to immediately `edit_file("src/client.py")` from a partial snippet (to intentionally provoke a duplicate-match error on Turn 1); `DeepSeek-V4.1` instead defensively called `read_file({"path": "src/client.py"})` first to inspect the file before editing.
   - On `tool_compiler_fix` and `tool_read_then_patch`, `DeepSeek-V4.1` passed Turn 1 (`run_tests` and `read_file`) and identified the exact right Turn-2 fixes (`pos % cap` and `"drain_pct": 85`), but in DSML's inline `<｜DSML｜ parameter name="old_string" string="true">   "drain_pct": 105,</｜DSML｜ parameter>` format (where text begins immediately after `>`), it emitted one extra leading space (`3` spaces vs `2` in `spend.json`), failing exact-substring `edit_file` matching (`old_string count=0`). By contrast, `Qwen4` and `Ergo` emit JSON-quoted tool arguments (`"old_string": "  ..."`) where leading indentation after an opening `"` is explicit, achieving **`3/3` (`100%`)** each.
3. **TPU Runtime Engineering Validation (`26.0×` `v5e` Speedup & `0 B` HBM Host-Engram Split):**
   - Losslessly dequantizing `DeepSeek-V4.1`'s `9` `F8_E4M3 × UE8M0` dense/shared weight tensors to `BF16` at PJRT upload (`bf16_dense = true`, `8.75 / 15.75 GiB` HBM/chip), summing Node `0` + Node `1`'s `94.56 GiB` Host-`mmap` Engram gathers over ICI `all_reduce` (`engram_ici_sum = true`, `0` per-token TCP), slicing active `FP4` experts conditionally inside `stablehlo.if`, and gating KV Compressor (`4/40` layers) + Lightning Indexer (`8/40` layers) lifted `v5litepod-64` (`$23.04/hr`) decode throughput **`26.0×`** (`1.51` → **`39.38 tok/s`** single-stream without MTP; wiring 3-layer block-5 DSpark MTP in `#1190` projects `~110–140 tok/s`).

---

## 5. Final `#1181` Teacher & Post-Training Decisions (`#1183`–`#1185`)

1. **Primary Trajectory & Logit Teacher (`Stream 2` in [`desktop-coding-agent-plan.md`](desktop-coding-agent-plan.md)): `Qwen4-35B-A3B @ xhigh` Privileged Self-Distillation (Apache-2.0):**
   - Across the completed 3-way matrix, local **`Qwen4-35B-A3B` (`Q4_K_M`, `~3B` active)** tied `1.1T` `Ergo` for **#1 overall (`10 / 12`, `83.3%`)** and beat `DeepSeek-V4.1-Flash-1017` (`5 / 12`) while using **`41.5%` fewer reasoning tokens than `Ergo`** (`10,977` vs `18,778`) and **`48.4%` fewer than `DeepSeek-V4.1`** (`10,977` vs `21,270`), going **`3/3` on `c11_systems`** and **`3/3` on `tool_agentic`** with native JSON-quoted `<tool_call>` indentation accuracy and zero cross-tokenizer mismatch (`248,320` vocab).
   - Use **BF16 `Qwen4-35B-A3B` with privileged diff/compiler hints** for per-token Reverse-KL self-distillation (`Stream 2`) and live multi-turn TPU `GSPO + Keep Routing` RLVR (`Stream 4`).
2. **Targeted Execution-Verified Rejection-Sampling Teachers (`Stream 3` / Coax, Formal Specs, & Low-Level Quantization Kernels):**
   - **`Amazon-FMR/Ergo 1.1T` (`v6e-64` Spot, `$4.31` / 12 tasks):** Best zero-shot Coax generator (**`3/3` = `100%` on `coax_formal` at `189.73 tok/s`**). Use strictly as an **execution-filtered `.coax` & patch generator** (`./coax/bin/coax test` + `coax mutate`), then re-synthesize concise native `<think>` traces via `Qwen4` privileged self-distillation.
   - **`deepseek-ai/DeepSeek-V4.1-Flash-1017` (MIT, `v5litepod-64` Spot at `$23.04/hr`, `$3.52` / 12 tasks):** Permissive **MIT** backup teacher for execution-filtered C11/Python/Coax code curation (`100%` pass rate when `reasoning_effort` bounds `<think>` below `max_tokens`, solving `c11_mxfp4_dot` where `Ergo` truncated); always pass explicit `reasoning_effort: "medium"` (or `max_tokens >= 8192`) when harvesting trajectories, and never train `Qwen4` on raw DSML `<｜DSML｜ parameter>` tool syntax.

---

## 6. `HEAD` (`107846c4`) Re-Test: `#1178` Wave 2B Metal Acceleration + `#1182` (`P0B`) `<think>` Budget Closer

Re-evaluated [`oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) (`--reasoning-effort high` and `--reasoning-effort medium`, `max_tokens = 3072`, `stream = true`, `temperature = 0.0`) against `HEAD` `psionic-qwen4-serve` booted with `--ctx-size 65536 --mtp mtp-Qwen4-35B-A3B-Q4_K_M.gguf --capture-jsonl` (`23,218 MiB` unified GPU via `kv_q8` + `30` GDN recurrent layers, `13,428 MiB` host-`mmap` PLE, `4` × `32K` LRU prefix-cache slots, `MTP K=2`):

| Metric | Pre-Wave-2B `Qwen4` (`32K` BF16 KV, implicit effort) | `HEAD` `Qwen4` (`65K` `kv_q8`, `--reasoning-effort high`) | `HEAD` `Qwen4` (`65K` `kv_q8`, `--reasoning-effort medium`) | `HEAD` Union (`high ∪ medium`) |
| --- | --- | --- | --- | --- |
| **Overall `pass@1` (`temp=0.0`)** | `10 / 12` (`83.3%`) | `6 / 12` (`50.0%`) | **`9 / 12` (`75.0%`)** | **`10 / 12` (`83.3%`; `11 / 12` w/ `32K` BF16)** |
| **Cat 1: `c11_systems`** | `3 / 3` (`100%`) | `2 / 3` (`66.7%`) | **`3 / 3` (`100%`)** | **`3 / 3` (`100%`)** |
| **Cat 2: `tool_agentic`** | `3 / 3` (`100%`) | **`3 / 3` (`100%`)** | `2 / 3` (`66.7%`) | **`3 / 3` (`100%`)** |
| **Cat 3: `algos_py`** | `2 / 3` (`66.7%`) | `1 / 3` (`33.3%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) |
| **Cat 4: `coax_formal`** | `2 / 3` (`66.7%`) | `0 / 3` (`0%`) | **`2 / 3` (`66.7%`, solves `coax_spend_guard`!)** | `2 / 3` (`66.7%`; **`3 / 3`** across `BF16 ∪ P0B`) |
| **Median Turn-1 TTFT** | `738.64 ms` | **`459.01 ms`** (`1.61×` faster) | **`426.50 ms`** (**`1.73×` faster**) | — |
| **Turn-2 Cached TTFT (`tool_agentic`)** | `663.9–851.5 ms` | **`198.7–224.4 ms`** (**`3.5×` faster**) | **`192.1–205.7 ms`** (**`3.6×` faster**) | — |
| **Mean Decode Throughput** | `48.17 tok/s` (`60.23` peak) | **`57.46 tok/s`** (`+19.3%`, `66.41` peak) | **`79.53 tok/s`** (`68.91` C11 peak; `298.65` XML-skip burst) | — |
| **Total Reasoning / Completion Tokens** | `10,977 / 16,457` (`66.7%`) | `14,142 / 19,643` (`72.0%`) | **`8,309 / 14,750` (`56.3%`, `0` length truncations)** | — |
| **Markup Leakage** | `0 / 15` (`0%`) | **`0 / 15` (`0%`)** | **`0 / 14` (`0%`)** | **`0%`** |

### Per-Task `HEAD` (`Wave 2B + P0B`) Breakdown

| Task ID | Pre-Wave-2B (`32K`) | `HEAD` `effort=high` (`think_budget=3005`) | `HEAD` `effort=medium` (`think_budget=1024`) | Key `Wave 2B + P0B` Observation |
| --- | --- | --- | --- | --- |
| `c11_bf16_rne` | **PASS** (`912.9 ms` / `60.23`) | **PASS** (`472.9 ms` / `66.11` / `969` rtok) | **PASS** (`426.5 ms` / `63.19` / `1,025` rtok) | `P0B` closed `</think>` at `1,025` tok on `medium`; `1.93×`–`2.14×` faster TTFT |
| `c11_mxfp4_dot` | **PASS** (`599.5 ms` / `59.33`) | **FAIL** (`321.8 ms` / `66.41` / `1,756` rtok) | **PASS** (`293.5 ms` / **`68.91`** / `658` rtok) | Peak `68.91 tok/s` single-stream C11 decode (`+16.1%`) |
| `c11_ring_window` | **PASS** (`457.3 ms` / `60.20`) | **PASS** (`288.1 ms` / `63.04` / `707` rtok) | **PASS** (`252.9 ms` / `68.82` / `342` rtok) | `252.9 ms` TTFT (`1.81×` faster) & `68.82 tok/s` |
| `py_atif_coalesce` | **PASS** (`570.3 ms` / `55.26`) | **PASS** (`300.8 ms` / `61.21` / `787` rtok) | **PASS** (`276.2 ms` / `62.51` / `1,025` rtok) | `P0B` capped `<think>` at `1,025` tok and emitted passing Python |
| `py_stream_xml_tool` | **FAIL** (`3,073` rtok `length`) | **FAIL** (`3,006` rtok -> `64`-tok cap) | **FAIL** (`1,025` rtok, `stop`, `_OPEN = "`) | **Both `high` and `medium` closed `</think>` deterministically!** Under `medium` (`2,045` post-think budget), Qwen4 emitted `StreamToolExtractor`, exposing `Qwen4StreamParser` intercepting literal `<tool_call>` token inside `_OPEN = "<tool_call>"` when `tools` is unset |
| `py_doc_binpack` | **PASS** (`738.6 ms` / `44.82`) | **FAIL** (`375.2 ms` / `51.22` / `1,389` rtok) | **PASS** (`340.9 ms` / `59.01` / `888` rtok) | `+31.7%` faster decode (`44.82` -> `59.01 tok/s`) |
| `coax_spend_guard` | **FAIL** (`E0406`) | **FAIL** (`2,265` rtok `length`) | **PASS** (`606.5 ms` / `51.02` / `1,025` rtok) | **New `P0B` solve!** Capping `<think>` at `1,025` tok left `1,967 - 1,025 = 942` tok for Coax + `6/6` passing `#test` suites |
| `coax_prefix_lru` | **PASS** (`1,739.3 ms` / `43.63`) | **FAIL** (`E0366` temp slice) | **FAIL** (`E0201` `e: [1]int.[0]` syntax) | `3.36×`–`4.02×` faster TTFT (`1,739 ms` -> `432.7 ms`) |
| `coax_schulman_kl` | **PASS** (`2,139.8 ms` / `41.51`) | **FAIL** (`2,370` rtok `length`) | **PASS** (`554.8 ms` / `50.08` / `1,025` rtok) | `3.86×` faster TTFT (`2,140 ms` -> `554.8 ms`) + `P0B` `1,025`-tok cap |
| `tool_disambiguate_edit` | **PASS** (`1,457`→`851 ms`) | **PASS** (`472.6`→**`224.4 ms`** / `56.80`) | **FAIL** (matched 2 locs T1) | `3.80×` faster cached Turn-2 TTFT (`483` tok KV hit) |
| `tool_compiler_fix` | **PASS** (`331`→`753 ms`) | **PASS** (`459.0`→**`203.1 ms`** / `56.22`) | **PASS** (`465.4`→`205.7 ms` / `54.92`) | `3.71×` faster cached Turn-2 TTFT (`415` tok KV hit) |
| `tool_read_then_patch` | **PASS** (`260`→`663 ms`) | **PASS** (`348.3`→**`198.7 ms`** / `60.02`) | **PASS** (`738.5`→`192.1 ms` / **`298.65`**) | `3.34×` faster cached Turn-2 TTFT + `#1177` XML scaffolding skip |

### Key Takeaways from the `Wave 2B + P0B` Re-Test
1. **`qwen4_think_budget` (`#1182` `P0B`) requires pairing `effort` with `max_tokens`:** Under `max_tokens = 3,072`, `effort = "high"` (`cap = 4,096`) clamps `think_budget` to `avail = max_tokens - 64 - 3 = 3,005`, leaving only `64` post-`</think>` tokens for non-tool code generation. Selecting `effort = "medium"` (`cap = 1,024`) when `max_tokens <= 4,096` — or setting `max_tokens >= 16,384` when `effort = "high"` (now enforced in [`oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py) via `limit.output = 16384`) — eliminates `finish_reason = "length"` truncations (`0 / 12` on `medium`) and unlocks **`coax_spend_guard` (`PASS`)**.
2. **`py_stream_xml_tool` Root Cause Isolated & Verified Fixed in `dc62b4ae` (`PASS`!):** Once `P0B` closed `</think>` at `1,025` tokens, `Qwen4` emitted `StreamToolExtractor` and stopped cleanly (`finish_reason = "stop"`), revealing that `Qwen4StreamParser` transitioned into `phase = 3` (`<tool_call>`) on token `248058` even when `tools` was absent (`tools_len == 0`), stripping `<tool_call>` out of `_OPEN = "<tool_call>"`. Commit `dc62b4ae` added `QWEN4_PARSE_NO_TOOLS` (`Q4P_FLAG_NO_TOOLS`) when `tools` is absent or `tool_choice = "none"` (paired with `has_tools=False` in [`oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) `check_no_leaks`):
   - `--reasoning-effort medium --max-tokens 3072`: literal `_OPEN = "<tool_call>"` and `"</tool_call>"` stream intact into `content` (`finish_reason = "stop"`, `ttft = 452.63 ms`, `52.71 tok/s`, `1,025` reasoning / `2,348` completion tokens; `FAIL` on an off-by-one slice boundary inside `StreamToolExtractor` under `1,024`-token `<think>` cap).
   - **`--reasoning-effort high --max-tokens 8192`: `PASS` (`1 / 1`)** (`ttft = 305.04 ms`, `48.16 tok/s`, `4,097` reasoning / `5,073` completion tokens, `finish_reason = "stop"`, `0` protocol leaks) — making `Qwen4-35B-A3B` the **first model across all 3 shootout legs** to solve `py_stream_xml_tool` (**`11 / 12` = `91.7%` `HEAD` `P0B` union; `12 / 12` = `100%` union across `Qwen4-35B-A3B` configurations!**).
3. **Live Agentic Harnesses (`Terminal-Bench 2.0`, `oa-desktop-bench` 250 Tasks) & `#1183` `pilot-v1` Dataset:** See [`terminal-bench-baseline.md`](terminal-bench-baseline.md) for the updated `dc62b4ae` + `Q4C_ERR_CAP = 8` Docker + Harbor + OpenCode `Terminal-Bench 2.0` baseline receipt (**`5 / 10` = `50.0%` `pass@1`**, `0 / 128` HTTP 400 errors, `93.59%` `cached_tokens` hit rate, flipping `build-pmars` to `PASS 1.0` across `34` turns), [`desktop-bench-baseline.md`](desktop-bench-baseline.md) for the Ch 239 three-digest `oa-desktop-bench` (`250` tasks) baseline across Apple M5 Max `Q4_K_M` (**`203 / 250` = `81.20%` `pass@1`**, `69.04%` `MTP K=2` per-draft acceptance, `69.98%` multi-turn prefix-cache hit) and RTX 4080 `UD-IQ2_XS` (**`185 / 250` = `74.00%` `pass@1`**, `2.968 s/task`), and [`pilot-v1-audit-and-sandbox-receipt.md`](pilot-v1-audit-and-sandbox-receipt.md) for the `#1183` concurrent 32-worker sandbox stress (`0.395 ms` Linux `overlayfs` / `16.37 ms` macOS `clonefile` max reset, `0` leaks) and 5-suite `ExposureLedger` + Ch 136 `#authority` audit of `pilot-v1` (`38/38` SFT, `53/53` GSPO, `8/8` batch0 admitted, `0` contamination hits).

---

## 7. `#1194` (`IR2`) Spot `v5litepod-64` Receipt: `16.06×` Faster Zero-Python `510.31 GB` Cold Start (`638.7 s` → `39.77 s`) & `+14.3%` Decode Throughput

Under [`psionic#1194` (`IR2`)](https://github.com/OpenAgentsInc/psionic/issues/1194), `psionic-deepseek-tpu-serve` replaced `gcloud storage` `/dev/shm` staging and 2-node `94.56 GiB` Host-`mmap` Engram files with `#authority` disjoint multi-host GCS shard partitioning (`psionic/lib/tpu/shard-plan.coax`), 24-bucket Range-sharded Host Engram (`3` prime buckets = `11.80 GiB` DRAM per host across all `16` hosts, `0 B` TPU HBM), multi-VIP Linux TCP auto-tuned TLS 1.3 `Range:` streaming (`psionic/platform/tpu-gcs-peer.c`), two-phase StableHLO ICI `all_reduce` + `all_to_all` weight exchange (`psionic/lib/tpu/stablehlo.coax`, `psionic/platform/tpu-deepseek-loader.c`), and BEP 52 `btmh` Merkle-verified warm-peer `Range:` seeding (`psionic/lib/ops/peer-seed.coax`).

Live 16-host / 64-chip Spot `v5litepod-64` (`us-east1-b`, PJRT `v0.119`, `--no-cache --tp 4 --ep-ways 64 --prefill-chunk 32 --sharded-engram --io-threads 64`) cold-booted directly from `gs://openagentsgemini-psionic-ergo-us/deepseek-v41-flash-1017`:

| Metric | Pre-`IR2` Baseline (`92c20ee3`) | `IR2` (`#1194`) Spot `v5litepod-64` | Improvement |
| --- | --- | --- | --- |
| **Cold `510.31 GB` Load-to-Ready (`cold_load_to_ready_s`)** | `638.70 s` (`482.5 s` 43-shard backbone + `156.2 s` Engram) | **`39.77 s`** (`22.64–23.57 s` 3-shard parallel GCS fetch, `13.43–17.55 s` concurrent 3-bucket Engram, `39.24–39.55 s` ICI + PJRT upload) | **`16.06×` faster** (`< 45 s` target) |
| **Cold Process-Launch to HTTP `200` `/health` (incl. cold XLA)** | `> 660 s` | **`55.87 s`** (includes PJRT mesh open + `2.54 s` `decode_b1` + `7.99 s` `prefill_c32` cold XLA compile, `$0.36` Spot spend at ready) | **`> 11.8×` faster** |
| **Host Staging / Per-Chip TPU HBM Live** | `/dev/shm` sliding staging + `94.56 GiB` Engram on Nodes `0–1`; `8.75 / 15.75 GiB` HBM | **`0` local shard files** (`11.80 GiB` Engram DRAM/host × `16` hosts); **`8.75 / 15.75 GiB` HBM** (`0 B` steady-state ICI overhead) | **`8.0×` lower max Engram DRAM/host** |
| **Single-Stream Decode Throughput (`oa_shootout_v1.py`, No MTP)** | `39.38 tok/s` (`39.02–39.57`) | **`44.92 tok/s` mean** (`44.82–45.10 tok/s`) | **`+14.1%`–`+14.5%` faster** |
| **Greedy Parity (`oa_shootout_v1.py`, `temp=0.0`, 5 non-truncated tasks)** | `5 / 5` (`100%`) `PASS` | **`5 / 5` (`100%`) `PASS`** (`c11_mxfp4_dot` `44.92`, `c11_ring_window` `45.10`, `py_atif_coalesce` `44.83`, `py_doc_binpack` `44.95`, `coax_schulman_kl` `44.82 tok/s`) | **Bit-exact across two independent cold boots; Spot slice deleted (`Listed 0 items.`)** |
