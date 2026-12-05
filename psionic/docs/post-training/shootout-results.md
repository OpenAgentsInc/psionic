# `#1181` (`P0A`) Teacher & Baseline Shootout Results (`oa_shootout_v1`)

Execution-verified head-to-head evaluation of local **`Qwen/Qwen4-35B-A3B` (`Q4_K_M` + `blk.40.nextn` MTP, Apache-2.0)** on Apple M5 Max Metal 4 versus **`Amazon-FMR/Ergo` 1.1T (`5700ec7d`, 55B active MXFP4 MoE) + `Amazon-FMR/Ergo-dspark` (3.24B BF16 drafter)** on Google Cloud TPU Trillium (`v6e-64` Spot) using Psionic's zero-Python serving runtimes.

- **Date:** 2026-12-05 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1181`](https://github.com/OpenAgentsInc/psionic/issues/1181) (`P0A` under Master Epic [`#1186`](https://github.com/OpenAgentsInc/psionic/issues/1186))
- **Harness:** [`psionic/tests/oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) (`12` execution-verified tasks across 4 categories; `stream: true`, `temperature: 0.0`, `max_tokens: 3072`)
- **Related Specs:** [Post-Training Overview](README.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md) · [Cloud TPU Qwen 4 Spec](tpu-qwen4.md) · [Qwen 4 Target Survey](../targets/qwen4.md) · [Cloud TPU & Ergo 1.1T Spec](../targets/tpu.md) · [Amazon Ergo Survey](../targets/ergo.md) · [DeepSeek-V4.1 Target](../targets/deepseek.md)

---

## 1. Live Hardware & Runtime Receipts

| Property | Leg 1: Local `Qwen4-35B-A3B-Q4_K_M` (+ MTP) | Leg 2: Cloud TPU `Amazon-FMR/Ergo 1.1T` + `Ergo-dspark` |
| --- | --- | --- |
| **Model & Precision** | `Qwen4-35B-A3B-Q4_K_M.gguf` (`35.05B` trunk / `~3B` active + `20.48B` host-`mmap` PLE + `Q4_K_M` `blk.40` MTP `K=2`) | `Amazon-FMR/Ergo` (`1.1T` total / `55B` active, `2^6`-biased `f8E5M2` EP MoE + BF16/F32 dense, `f8_ovf=0`) + 5-layer BF16 `Ergo-dspark` (`64:2` tree) |
| **License** | **Apache-2.0** | **Amazon Ergo Open-Weights License** (commercial/fine-tune/redistribution permitted; `$20M`/yr MaaS API threshold) |
| **Runtime Binary** | `psionic-qwen4-serve` (`psionic-metal`, Metal 4, `--ctx-size 32768 --auto-prefix-cache`) | `ergo-tpu-serve` (`psionic-tpu-zero-python`, `dlopen("libtpu.so")` PJRT `v0.119`, `cl/1032394111`, `--mxfp4-mode fp8_ep --mode multicycle --tree-nodes 64 --tree-blocks 2 --bf16-ar --fuse-moe-ar --local-kv-cap 640`) |
| **Hardware Topology** | 1× Apple M5 Max (local macOS Metal 4) | Ephemeral **Spot** `v6e-64` (`oa-ergo-shootout-spot`, `us-east1-d`, `8×8` torus, 16 hosts / 64 Trillium chips, `TP=16, EP=64`, `E_loc=4`) |
| **Live Device Memory** | `23,477 MiB` GPU unified + `13,428 MiB` host-`mmap` PLE | **`19.80 / 31.24 GiB`** HBM per Trillium chip (`19.25 GiB` Ergo + `0.55 GiB` DSpark; `21.23 / 28.12 GiB` 90% Coax admission gate PASS) |
| **Cold Bring-Up & Spend** | `< 4s` warm Metal `.binarchive` load (`$0.00` local) | `27.3s` primary XLA compile + `102.7s` cold sparse HTTP-Range GCS load; **`$4.31` total Spot spend** (`spend_usd_cents: 431` / `budget_usd_cents: 2000`; slice **deleted & verified absent** immediately post-run) |

---

## 2. Aggregate Scoreboard (`12` Execution-Verified Tasks)

Every task in [`oa_shootout_v1.py`](../../tests/oa_shootout_v1.py) is graded by deterministic execution — `clang -std=c11 -O2 -Wall -Wextra -Werror` binary execution (`c11_systems`), multi-turn OpenAI `tool_calls` schema + zero-markup-leakage + real file patch compilation/validation (`tool_agentic`), hidden Python `assert` suites (`algos_py`), and `./coax/bin/coax test` compilation + execution (`coax_formal`).

| Metric | `Qwen4-35B-A3B-Q4_K_M` (Local Metal 4) | `Amazon-FMR/Ergo 1.1T` (Spot TPU `v6e-64`) | Union (`Qwen4 ∪ Ergo`) |
| --- | --- | --- | --- |
| **Overall `pass@1` (`temp=0.0`)** | **`10 / 12` (`83.3%`)** | **`10 / 12` (`83.3%`)** | **`11 / 12` (`91.7%`)** |
| **Cat 1: `c11_systems`** (`clang -Werror`) | **`3 / 3` (`100%`)** | `2 / 3` (`66.7%`) | `3 / 3` (`100%`) |
| **Cat 2: `tool_agentic`** (2-turn OpenAI `tools`) | **`3 / 3` (`100%`)** | **`3 / 3` (`100%`)** | `3 / 3` (`100%`) |
| **Cat 3: `algos_py`** (Python `assert` suites) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) |
| **Cat 4: `coax_formal`** (`./coax/bin/coax test`) | `2 / 3` (`66.7%`) | **`3 / 3` (`100%`)** | `3 / 3` (`100%`) |
| **Median Turn-1 TTFT** | `738.64 ms` | **`210.44 ms`** (`3.51×` lower) | — |
| **Mean Decode Throughput** | `48.17 tok/s` (`60.23 tok/s` peak) | **`189.73 tok/s`** (`226.44 tok/s` peak, `3.94×` faster) | — |
| **Total Completion Tokens** | **`16,457`** | `21,664` (`+31.6%`) | — |
| **Total Reasoning Tokens (`%` of total)** | **`10,977` (`66.7%`)** | `18,778` (`86.7%`, `+71.1%` more thinking tokens) | — |
| **Markup Leakage (`<think>`, `<tool_call>`, `<ctrl*>`)** | **`0 / 15` turns (`0%`)** | **`0 / 15` turns (`0%`)** | — |

---

## 3. Per-Task Breakdown

| Task ID | Category | Verifier Gate | `Qwen4-35B-A3B` (`Q4_K_M`) | `Qwen4` TTFT / `tok/s` / Reason Tok | `Ergo 1.1T + DSpark` (`v6e-64`) | `Ergo` TTFT / `tok/s` / Reason Tok |
| --- | --- | --- | --- | --- | --- | --- |
| `c11_bf16_rne` | `c11_systems` | IEEE-754 F32→BF16 RNE (`NaN` quiet, `-0.0`, `0x7FFF` carry overflow to `+Inf`) | **PASS** | `912.9 ms` / `60.23` / `1,090` | **PASS** | `227.6 ms` / `122.42` / `1,520` |
| `c11_mxfp4_dot` | `c11_systems` | Pure-C11 `E2M1 × UE8M0` block-32 dot product incl. `scale=0` (`2^-127`) | **PASS** | `599.5 ms` / `59.33` / `822` | **FAIL** (`length`) | `226.1 ms` / `165.78` / `3,042` |
| `c11_ring_window` | `c11_systems` | Bounded causal sliding-window ring slot lookup (`pos`, `win`, `cap`) | **PASS** | `457.3 ms` / `60.20` / `470` | **PASS** | `144.8 ms` / `176.79` / `2,065` |
| `py_atif_coalesce` | `algos_py` | ATIF prefix-extension call-DAG coalescer isolating `parent_call_id` sub-agents | **PASS** | `570.3 ms` / `55.26` / `764` | **PASS** | `203.7 ms` / `188.95` / `2,119` |
| `py_stream_xml_tool` | `algos_py` | 1-byte chunk-safe streaming `<tool_call>` extractor without partial tag leaks | **FAIL** (`length`) | `561.8 ms` / `35.25` / `3,073` | **FAIL** (`length`) | `170.0 ms` / `154.48` / `3,072` |
| `py_doc_binpack` | `algos_py` | Best-fit sequence bin-packer with `pos_in_doc`, `state_reset`, & `loss_mask` | **PASS** | `738.6 ms` / `44.82` / `1,151` | **PASS** | `181.8 ms` / `194.52` / `1,475` |
| `coax_spend_guard` | `coax_formal` | Zero-shot `.coax` ceiling spend guard (`85%` drain, `100%` stop, invalid refusals) | **FAIL** (`E0406`) | `2,112.8 ms` / `47.26` / `1,374` | **PASS** | `408.2 ms` / `213.24` / `1,860` |
| `coax_prefix_lru` | `coax_formal` | Zero-shot `.coax` `common_prefix_len([]u32, []u32)` + `lru_victim_slot([]int)` | **PASS** | `1,739.3 ms` / `43.63` / `950` | **PASS** | `417.5 ms` / `220.74` / `1,536` |
| `coax_schulman_kl` | `coax_formal` | Zero-shot `.coax` clamped non-negative Schulman `k3` KL estimator (`f64`, `exp`) | **PASS** | `2,139.8 ms` / `41.51` / `963` | **PASS** | `384.2 ms` / `204.86` / `1,278` |
| `tool_disambiguate_edit` | `tool_agentic` | Turn-1 `edit_file` → Turn-2 `matched 2 locations` recovery (`ProdClient` only) | **PASS** | `1,457.7`→`851.5 ms` / `43.51` / `174` | **PASS** | `202.8`→`311.6 ms` / `226.44` / `284` |
| `tool_compiler_fix` | `tool_agentic` | Turn-1 `run_tests` → Turn-2 `pos & cap` → `pos % cap` C11 patch compiled & run | **PASS** | `331.7`→`753.3 ms` / `41.21` / `106` | **PASS** | `210.4`→`328.2 ms` / `216.37` / `265` |
| `tool_read_then_patch` | `tool_agentic` | Turn-1 `read_file` → Turn-2 JSON `drain_pct: 105 -> 85` surgical `edit_file` | **PASS** | `260.6`→`663.9 ms` / `45.84` / `40` | **PASS** | `166.9`→`288.5 ms` / `192.20` / `262` |

---

## 4. Failure-Mode Anatomy

1. **Unconstrained Reasoning Runaway (`finish_reason = "length"` at `3,072` tokens — 3 of 4 total failures across both models):**
   - On `py_stream_xml_tool`, **both** `Qwen4-35B-A3B` (`3,073` reasoning tokens) and `Ergo 1.1T` (`3,072` reasoning tokens) spent their entire `3,072`-token budget re-verifying 1-byte false-prefix edge cases (`<tool_cX`) inside `<think>` / `<ctrl1>` without ever closing the reasoning block to emit Python code.
   - On `c11_mxfp4_dot`, `Ergo 1.1T` burned `3,042` reasoning tokens double-checking `E2M1` subnormal bit-hacks vs `ldexpf`, leaving only 30 tokens after `<ctrl2>` (truncating immediately after ```` ```c ````), whereas `Qwen4-35B-A3B` finished reasoning in `822` tokens and passed `clang -Werror` cleanly.
   - **Implication:** Reasoning token discipline — not raw knowledge — is the primary failure mode at `max_tokens <= 3072`. Both [`#1182` (`P0B`)](https://github.com/OpenAgentsInc/psionic/issues/1182) (`reasoning_effort` budget control in `psionic-qwen4-serve`) and [`#1184` (`P2`)](https://github.com/OpenAgentsInc/psionic/issues/1184) (overlong-completion soft penalties / `DAPO` dynamic length shaping in RLVR) directly eliminate this failure mode.
2. **Self-Written Unit-Test Arithmetic Slip in Zero-Shot Coax (`coax_spend_guard` on `Qwen4-35B-A3B`):**
   - `Qwen4-35B-A3B` learned the 25-line Coax syntax mini-spec zero-shot (`enum u8`, `struct`, `.{ ... }`, `ifx ... then ... else`, `[N]T.[...]`, `#test`, `#assert`) and wrote a **correct `eval_spend` implementation** that compiled with zero syntax/type errors, but wrote `#assert eval_spend(85, 100, 1, 100).state == SpendState.drain;` in its own `#test` block (forgetting `elapsed_secs = 1` divides by `3600`, yielding `3` cents instead of `85` cents, triggering `error[E0406]: assertion failed`).
   - `Ergo 1.1T` (`55B` active) went **`3/3` (`100%`)** across all three zero-shot Coax modules (`coax_spend_guard`, `coax_prefix_lru`, `coax_schulman_kl`) at `204–221 tok/s`.
3. **Multi-Turn Tool Hygiene & Recovery (`tool_agentic` — `6/6` combined `100%`):**
   - Both `psionic-qwen4-serve` (Coax `tool-parse.coax` streaming `<tool_call>` state machine) and `ergo-tpu-serve` (`ergo-serve.h` streaming `<ctrl1>`/`<ctrl2>`/`<ctrl3>`/`<ctrl4>` parser) achieved **100% Turn-1 + Turn-2 pass rates** with **zero leaked tags** in `content` and concise reasoning (`40–174` reasoning tokens on `Qwen4`, `262–284` on `Ergo`).

---

## 5. Concrete Teacher & Post-Training Recommendations (`#1183`–`#1185`)

1. **Primary Trajectory & Logit Teacher (`Stream 2` in [`desktop-coding-agent-plan.md`](desktop-coding-agent-plan.md)): `Qwen4-35B-A3B @ xhigh` Privileged Self-Distillation (Apache-2.0):**
   - Even quantized to `Q4_K_M` (`~3B` active parameters), `Qwen4-35B-A3B` **tied `Ergo 1.1T` (`55B` active) at `10/12`** while using **`41.5%` fewer reasoning tokens** (`10,977` vs `18,778`), beating `Ergo` on `c11_systems` (`3/3` vs `2/3`), tying on `tool_agentic` (`3/3`), and sharing the **exact `248,320`-token vocabulary, `<think>` distribution, and XML `<tool_call>` framing** of the student.
   - Cross-tokenizer token-level KL distillation from `Ergo` (`262,144` BPE, `<ctrl*>` tags) into `Qwen4` is **not recommended**: vocabulary/template mismatch discards sparse logit fidelity, and `Qwen4` already matches `Ergo`'s unhinted pass rate. Use **BF16 `Qwen4-35B-A3B` with privileged ground-truth diff/compiler hints** for per-token Reverse-KL self-distillation (`Stream 2`) and live multi-turn TPU `GSPO + Keep Routing` RLVR (`Stream 4`).
2. **Targeted Execution-Verified Rejection-Sampling Teacher (`Stream 3` / Coax & Formal Specs): `Amazon-FMR/Ergo 1.1T` on Spot `v6e-64`:**
   - `Ergo 1.1T` solved `3/3` (`100%`) of `coax_formal` at **`189.73 tok/s`** on a single 16-host Spot `v6e-64` slice (`$4.31` for 12 tasks ≈ **`~$0.36` per verified trajectory**).
   - Use `Ergo 1.1T` strictly as an **execution-filtered code/patch generator** (never copying raw `<ctrl1>` reasoning tokens directly into `Qwen4` `<think>` targets; instead verify generated `.coax` / multi-file patches via `./coax/bin/coax test` + `coax mutate`, then run `Qwen4` privileged self-distillation conditioned on the verified solution so `Qwen4` synthesizes native-distribution concise `<think>` traces). Note Amazon Ergo License §3's `$20M`/yr MaaS clause applies only to hosted Ergo APIs, not offline execution-verified synthetic code curation.
3. **Immediate Next Gate — Leg 3 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, MIT) & Thinking-Budget Guard:**
   - Once [`#1190` (`DS4`)](https://github.com/OpenAgentsInc/psionic/issues/1190) (`psionic-deepseek-tpu-serve` with zero-HBM host-`mmap` Engram on Spot `v6e-32` / `v5p-8`) lands, execute the identical command (`python3 psionic/tests/oa_shootout_v1.py --endpoint http://127.0.0.1:18092/v1 --model deepseek-v4.1-flash --out /tmp/shootout_deepseek_v41.json`) to complete the 3-way MIT/Apache-2.0 matrix before launching full `Harbor` Terminal-Bench 2.0 + `oa-desktop-bench` (`250` tasks).
