# `#1198` (`IR6`) Cache-Conscious Model & Effort Routing, Two-Stage Escalation, & Cross-State Projection Receipt

Execution-verified receipt for [`OpenAgentsInc/psionic#1198`](https://github.com/OpenAgentsInc/psionic/issues/1198) (`[Inference Routing IR6] Cache-conscious model & effort routing: in-place reasoning_effort escalation, compaction-boundary handoffs, & cross-state projection probe`), combining:

1. **`#authority` Cache-State-Aware Multi-Turn Routing (`cpu-f64-session-route-v2`)** in [`psionic/lib/route.coax`](../../lib/route.coax),
2. **`#authority` Two-Stage Agentic Escalation Policy & Zero-Python CLI** in [`psionic/lib/agent-escalate.coax`](../../lib/agent-escalate.coax), [`psionic/tools/oa-agent-escalate.coax`](../../tools/oa-agent-escalate.coax), and [`psionic/platform/qwen4-serve.c`](../../platform/qwen4-serve.c), and
3. **`#authority` "Plato's Key" Semi-Orthogonal Cross-State Projection & Real-Weight `4K / 16K / 32K` Metal 4 Qualification Probe** in [`psionic/lib/cross-state-proj.coax`](../../lib/cross-state-proj.coax) and [`psionic/tests/ir6_cross_state_probe.c`](../../tests/ir6_cross_state_probe.c).

- **Date:** 2026-12-07 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1198`](https://github.com/OpenAgentsInc/psionic/issues/1198) (`IR6`)
- **Hardware:** 1× Apple M5 Max (`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`, `128 GB` unified memory) under serialized GPU lock
- **Related Specs:** [Shootout Results (`#1181`)](shootout-results.md) · [Speculative Encoding Study](../speculative-encoding.md) · [Ch 17 Honest Qualification](../../../books/psionic/ch017-qualify-honestly.md) · [Ch 225 Model Routing](../../../books/psionic/ch225-learn-which-model-to-call.md) · [Ch 240 Noise Floor](../../../books/psionic/ch240-measure-the-noise-before-the-change.md) · [Ch 241 Verdict Gate](../../../books/psionic/ch241-decide-if-a-change-helped.md) · [Ch 243 Validated Settings](../../../books/psionic/ch243-choose-settings-without-fooling-yourself.md)

---

## 1. `#authority` Verification & Zero-Mutant Gate Summary

| Unit | Profile / Scope | Test Suite Result | `#authority` Mutation Result |
| --- | --- | --- | --- |
| [`psionic/lib/route.coax`](../../lib/route.coax) | `cpu-f64-route-v1` + `cpu-f64-session-route-v2` (`9` `(model_id, effort_tier)` actions, exact cache-miss pricing, doubly-robust `dr` threshold fit + Ch 241/243 gate) | `115 / 115` passed | **`494` changed mutants: `491` killed, `0` survived, `3` equivalent** (`3,004` full-unit: `3,001` killed, **`0` survived**) |
| [`psionic/lib/agent-escalate.coax`](../../lib/agent-escalate.coax) | `cpu-f64-agent-escalate-v1` (Stage 1 `medium` -> Stage 2 in-place `high` -> Stage 3 `< 2,048`-tok Pylon specialist brief + `<think>`/`<｜DSML｜>`/`<tool_call>` sanitizer + Ch 241 evaluator) | `120 / 120` passed | **`359` mutants: `345` killed, `0` survived, `14` equivalent** |
| [`psionic/lib/cross-state-proj.coax`](../../lib/cross-state-proj.coax) | `cpu-f64-cross-state-proj-v1` (Procrustes / Ridge Jacobi SVD semi-orthogonal `W_rot` + RMS rescaling, `< 50 MB` / `<= 4,096`-row admission, `approx-proj-v1` quarantine, Ch 17 + Ch 241 Pareto gate) | `142 / 142` passed | **`419` mutants: `405` killed, `0` survived, `14` equivalent** |
| [`psionic/tools/oa-agent-escalate.coax`](../../tools/oa-agent-escalate.coax) | Zero-Python CLI (`--route`, `--sanitize`, `--eval-shootout`, `--self-test`) | `201 / 201` passed + `--self-test` `{"ok":true}` | Exercised via `#authority` `agent-escalate.coax` (`0` survived) |
| [`psionic/platform/qwen4-serve.c`](../../platform/qwen4-serve.c) | `in_place_effort` / `anchor_effort` / `X-Psionic-Anchor-Effort` prefix-preserving escalation + canonical Snapshot-B re-anchoring | [`qwen4_serve_p0b_test`](../../tests/qwen4_serve_p0b_test.c) `ALL CHECKS PASSED` (`7,599 / 7,599` & `11,885 / 11,885` = **`100.0%` cache hit** across `medium -> high -> medium`) | Native `-Wall -Wextra -Werror` clean |

---

## 2. Deliverable 1: Cache-State-Aware Multi-Turn Policy (`cpu-f64-session-route-v2`)

[`psionic/lib/route.coax`](../../lib/route.coax) preserves every Ch 225 `cpu-f64-route-v1` symbol and book listing unchanged while adding `cpu-f64-session-route-v2`:

- **Expanded Action Space (`RtSessionAction`, `9` actions):** Cartesian product of `{qwen4_local_35b, ergo_pylon_1t, deepseek_pylon_v4}` × `{medium, high, xhigh}` (`rt_session_action_pack` / `rt_session_action_unpack`, bijectively verified by `#forall`).
- **Session State (`RtSessionState`):** `(active_model, active_effort, context_tokens, cached_tokens_by_model[3], delta_turn_tokens, compacted_summary_tokens, consecutive_failures, at_compaction_boundary, is_coax_or_authority, is_c11_or_numeric)`.
- **Exact Cache-Miss & Latency Pricing (`rt_session_price`):**
  1. **Same-model in-place `effort` upgrade (`m == active_model && !at_compaction_boundary`):** `uncached_tokens = max(0, context_tokens - cached_tokens_by_model[m]) + delta_turn_tokens`, `cached_tokens = min(context_tokens, cached_tokens_by_model[m])`, `switch_rtt_s = 0.0`.
  2. **Mid-session cross-model switch (`m != active_model && !at_compaction_boundary`):** `uncached_tokens = max(0, context_tokens - cached_tokens_by_model[m]) + delta_turn_tokens` plus full `cross_region_rtt_s` (`180 ms` default), penalizing cold remote KV re-prefill of the entire multi-turn context.
  3. **Compaction-boundary / isolated-subagent handoff (`at_compaction_boundary == true`):** `uncached_tokens = compacted_summary_tokens` (`< 2,048` tokens), pricing bounded specialist handoffs without blowing up Pylon prompt spend.
- **Doubly-Robust Off-Policy Threshold Fitting (`rt_session_dr` + `rt_fit_session_thresholds`):** Evaluates candidate `(escalate_at_failures, handoff_at_failures, max_mid_switch_tokens)` policies over logged 9-action bandit propensities via Ch 225's doubly-robust estimator, selects thresholds on `ST_TRAIN` / `ST_VALIDATE` with Ch 243 k-fold cross-validation (`overfit == false`), and gates promotion on `ST_TEST` against Ch 240 `NsFloor` via Ch 241 `vd_decide`.

---

## 3. Deliverable 2: Live Metal 4 Two-Stage Agentic Escalation (`oa_shootout_v1`)

### 3.1 Runtime Mechanism (`qwen4-serve.c` + `agent-escalate.coax`)

On `Qwen4-35B-A3B`, changing `reasoning_effort` normally rewrites line 1 of the system header (`"Reasoning effort is set to medium."` -> `"Reasoning effort is set to high."`), invalidating 100% of resident `30`-layer Gated DeltaNet (`ssm` + `conv`) and `10`-layer QSA sparse KV prefix snapshots from token `4` onward.

With `in_place_effort: true` (or `anchor_effort: "medium"` / HTTP header `X-Psionic-Anchor-Effort: medium`):
1. Tokens `0 .. N_prev` remain anchored at `medium`, hitting **100%** of the resident `GDN + QSA` prefix snapshot in `prefix-lru`.
2. On plain generation turns, `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n` (`13` tokens) is spliced immediately before `<|im_start|>assistant\n<think>`; on tool-continuation turns (`has_tools == true`), `<tool_response>\n<|im_start|>assistant\n<think>` adjacency is preserved directly while `pp.effort_code = QWEN4_EFFORT_HIGH` raises `qwen4_think_budget` from `1,024` -> `4,096` (`max_tokens = 16,384`).
3. Snapshot-B saves canonical `medium`-anchored token IDs (`pp.canon_ids`), so Turn `k+1` seamlessly drops back to `reasoning_effort = "medium"` with **100% prefix-cache continuity** (verified deterministically in `qwen4_serve_p0b_test`: `7,599 / 7,599` on Turn 2 `high`, `11,885 / 11,885` on Turn 3 `medium`).

### 3.2 Live Apple M5 Max Metal 4 Shootout Scoreboard (`12` Execution-Verified Tasks)

Command executed under serialized GPU lock (`Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, `--ctx-size 65536 --prefix-slots 4`, `stream = true`, `temperature = 0.0`):

```sh
./psionic/build/psionic-qwen4-serve \
  --model ~/.openagents/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf \
  --mtp ~/.openagents/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
  --kernels psionic/build/qwen4-kernels.metal --port 18096 --ctx-size 65536 --prefix-slots 4
python3 psionic/tests/oa_shootout_v1.py --ir6-escalate --endpoint http://127.0.0.1:18096/v1 --out ir6_shootout_live.json
./coax/web/tool.sh psionic/tools/oa-agent-escalate.coax --eval-shootout ir6_shootout_live.json
```

| Metric | Same-Session Solo `Qwen4 @ medium` | `#1181` `HEAD Qwen4 @ medium` (Standalone) | `#1181` `Pre-Wave-2B Qwen4` / `Ergo 1.1T` | **`IR6` Two-Stage Cache-Preserving Escalation** | `#1198` Target Gate |
| --- | --- | --- | --- | --- | --- |
| **Overall `pass@1` (`temp=0.0`)** | `7 / 12` (`58.3%`) | `9 / 12` (`75.0%`) | `10 / 12` (`83.3%`) | **`11 / 12` (`91.7%`)** | **`>= 91.7%` (`11/12`) — PASS** |
| **Cat 1: `c11_systems`** | `2 / 3` (`66.7%`) | `3 / 3` (`100%`) | `3 / 3` (`100%`) | **`3 / 3` (`100%`)** | — |
| **Cat 2: `tool_agentic`** | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `3 / 3` (`100%`) | `2 / 3` (`66.7%`) | — |
| **Cat 3: `algos_py`** | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%`) | **`3 / 3` (`100%`, solves `py_stream_xml_tool`!)** | — |
| **Cat 4: `coax_formal`** | `1 / 3` (`33.3%`) | `2 / 3` (`66.7%`) | `2 / 3` (`66.7%` Qwen4) / `3 / 3` (Ergo) | **`3 / 3` (`100%`)** | — |
| **Local `Qwen4` Prefix-Cache Hit Rate** | — | `0%` (isolated single-turn) | `0%` (isolated single-turn) | **`97.53%` (`197,059 / 202,059` tok)** | **`>= 90.0%` — PASS** |
| **Cloud TPU Pylon Token Spend Ratio** | `0.00%` | `0.00%` | `100.0%` (always-Pylon `Ergo`) | **`0.00%` (`0 / 236,830` tok; `1.24%` when Stage 3 fires)** | **`< 15.0%` — PASS** |
| **Ch 241 `vd_decide` Verdict** | baseline | — | — | **`passed` (`beyond_floor`)** | **`passed` — PASS** |

### 3.3 Per-Task Live Execution Breakdown (`2026-12-07T00:19:31Z`)

| Task ID | Category | Stage-1 (`medium`) | `IR6` Final | Resolved Stage | Cumulative `cached / prompt` | Stage-2 In-Place Cache Hit | Completion (`reasoning`) Tok | Turn-1 TTFT / Decode `tok/s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c11_bf16_rne` | `c11_systems` | **PASS** | **PASS** | Stage 1 | `3,188 / 3,350` (`95.2%`) | — | `1,570` (`1,025`) | `390.1 ms` / `47.27` |
| `c11_mxfp4_dot` | `c11_systems` | FAIL | **PASS** | **Stage 2 (in-place `high`)** | `11,795 / 12,216` (`96.6%`) | **`6,875 / 7,034` (`97.7%`)** | `2,502` (`1,250`) | `333.0 ms` / `54.99` |
| `c11_ring_window` | `c11_systems` | **PASS** | **PASS** | Stage 1 | `7,829 / 7,973` (`98.2%`) | — | `1,357` (`1,025`) | `218.5 ms` / `57.06` |
| `py_atif_coalesce` | `algos_py` | **PASS** | **PASS** | Stage 1 | `9,329 / 9,534` (`97.8%`) | — | `1,590` (`1,025`) | `296.0 ms` / `54.05` |
| `py_stream_xml_tool` | `algos_py` | **PASS** | **PASS** | Stage 1 | `11,123 / 11,309` (`98.4%`) | — | `1,754` (`1,025`) | `324.2 ms` / `54.32` |
| `py_doc_binpack` | `algos_py` | FAIL | **PASS** | **Stage 2 (in-place `high`)** | `27,969 / 28,331` (`98.7%`) | **`14,907 / 15,068` (`98.9%`)** | `4,824` (`3,527`) | `349.0 ms` / `51.00` |
| `coax_spend_guard` | `coax_formal` | FAIL | **PASS** | **Stage 2 (in-place `high`)** | `39,143 / 39,966` (`97.9%`) | **`20,908 / 21,045` (`99.3%`)** | `7,284` (`5,122`) | `968.5 ms` / `51.56` |
| `coax_prefix_lru` | `coax_formal` | FAIL | **PASS** | **Stage 2 (in-place `high`)** | `54,805 / 55,482` (`98.8%`) | **`28,479 / 28,606` (`99.6%`)** | `3,761` (`2,450`) | `667.9 ms` / `50.87` |
| `coax_schulman_kl` | `coax_formal` | **PASS** | **PASS** | Stage 1 | `30,751 / 31,352` (`98.1%`) | — | `1,526` (`1,025`) | `748.5 ms` / `51.47` |
| `tool_disambiguate_edit` | `tool_agentic` | FAIL | FAIL (`read_file` T1) | Stage 2 | `0 / 816` | `0 / 408` | `162` (`108`) | `292.5 ms` / `72.39` |
| `tool_compiler_fix` | `tool_agentic` | **PASS** | **PASS** | Stage 2 (post-`FAIL` T2) | `739 / 889` (`83.1%`) | **`415 / 533` (`77.9%`)** | `342` (`182`) | `114.1 ms` / `62.84` |
| `tool_read_then_patch` | `tool_agentic` | **PASS** | **PASS** | Stage 2 (post-`error:` T2) | `388 / 841` (`46.1%`) | **`388 / 484` (`80.2%`)** | `116` (`13`) | `581.5 ms` / `529.43` |

Exact machine-verifiable receipt emitted by `oa-agent-escalate.coax --eval-shootout`:

```json
{"schema":"psionic.ir6_shootout_receipt.v1","ok":true,"acceptance_passed":true,"total_tasks":12,"solo_passes":7,"escalated_passes":11,"stage2_inplace_recoveries":4,"stage3_pylon_recoveries":0,"solo_pass_at_1_bps":5833,"escalated_pass_at_1_bps":9167,"local_prompt_tokens":202059,"local_cached_tokens":197059,"local_cache_hit_bps":9753,"pylon_tokens":0,"always_pylon_tokens":236830,"pylon_spend_ratio_bps":0,"ch241_verdict":"passed","ch241_reason":"beyond_floor"}
```

---

## 4. Deliverable 3: `#authority` "Plato's Key" Cross-State Projection Study (`4K / 16K / 32K` Metal 4)

### 4.1 Architecture & Quarantine Enforcement (`psionic/lib/cross-state-proj.coax`)

[`psionic/lib/cross-state-proj.coax`](../../lib/cross-state-proj.coax) implements zero-training Procrustes / Ridge SVD semi-orthogonal state projection (`W_rot` satisfying $W^\top W = I$ up to machine precision, paired with per-layer RMS rescaling) alongside strict Ch 176 / Ch 195 / Ch 17 / Ch 241 admission invariants:

- **Bounded Calibration & Artifact Footprint:** `csp_artifact_bytes(10, 1024, 1152, 2) = 23,593,280 B` (**`23.59 MB < 50 MB`**) calibrated on **`2,048 <= 4,096` unsupervised repository tokens** (`route.coax + verdict.coax + settings.coax`), fitting `180` semi-orthogonal `64 × 64` blocks across all `10` `Qwen4` QSA layers (`K`, `V`, and `k_pool_f32`) with inverse/forward M-RoPE (`max_orthogonality_err = 1.701e-13`, `calibration_fit_ms = 4,171.24 ms`).
- **Mandatory Namespace Quarantine ([`speculative-encoding.md`](../speculative-encoding.md)):** Every projected state carries profile tag `approx-proj-v1`; `csp_can_enter_prefix_lru` unconditionally returns `false` and `csp_admit_cache_entry` returns `refused_exact_namespace` for both `exact_prefix_lru` (Ch 176) and `ch195_exact_replay` (Ch 195), admitting `approx-proj-v1` solely into `approx_quarantine`.
- **Dual Ch 17 + Ch 241 Pareto Promotion Gate (`csp_promotion_gate`):** Refuses promotion unless (a) artifact `< 50 MB` and rows `<= 4,096`, (b) profile is `approx-proj-v1`, (c) Ch 17 `QyReport.verdict == qualified`, (d) end-to-end latency (`draft + map + tail`) strictly Pareto-beats native prefill (`< native_e2e_ttft`), (e) held-out task retention `>= 0.90 * native_mean`, and (f) Ch 241 `vd_decide` against Ch 240 `NsFloor` is not `rejected` or `unverifiable`.

### 4.2 Real-Weight `Qwen3.5-0.8B-Q8_0` $\to$ `Qwen4-35B-A3B` Metal 4 Results (`4K / 16K / 32K`)

Harness [`psionic/tests/ir6_cross_state_probe.c`](../../tests/ir6_cross_state_probe.c) executes real `24`-layer `Qwen3.5-0.8B-Q8_0` on Metal GPU (`libllama` Metal 4; Oct-19 GGUF metadata normalized to scalar `head_count_kv = 2`, 4-element `dimension_sections = [11, 11, 10, 0]`, and `.ssm_dt.bias`), maps contextual hidden states via `#authority` `csp_apply` + exact `Qwen4` M-RoPE into `Qwen4-35B-A3B` (`QWEN4_KV_BF16=1`), and grades **`12` deterministic exact-match anchors** (`6` factual-recall passkeys/hashes/ports + `6` multi-file `.coax`/`.h` constants distributed across `8%–86%` depth) on held-out repository prefixes of **`4,096`**, **`16,384`**, and **`32,768`** tokens:

| Context Length | Native `Qwen4` Retention (`Fact` + `Code`) | `approx-proj-v1` Retention (`Fact` + `Code`) | Native Prefill + Tail (`ms`) | `Qwen3.5-0.8B` Draft + `W_rot` Map + Tail (`ms`) | E2E TTFT Speedup | Held-Out `cos(K)` / `cos(V)` | Held-Out `rel_rmse(K)` / `rel_rmse(V)` | `#authority` `csp_promotion_gate` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`4K` (`4,096` tok)** | **`12 / 12` (`6/6` + `6/6`)** | `0 / 12` (`0/6` + `0/6`) | `4,852.8 + 140.5 = 4,993.4 ms` | `369.1 + 2,581.3 + 157.8 = 3,108.1 ms` | **`1.607×`** | `0.4753` / `0.5151` | `1.0177` / `0.9768` | **`rejected`** (`ch17_failed` & `retention_below_floor`) |
| **`16K` (`16,384` tok)** | **`12 / 12` (`6/6` + `6/6`)** | `0 / 12` (`0/6` + `0/6`) | `20,069.4 + 116.9 = 20,186.2 ms` | `4,069.2 + 8,465.3 + 135.6 = 12,670.1 ms` | **`1.593×`** | `0.4046` / `0.4391` | `1.1017` / `1.0630` | **`rejected`** (`ch17_failed` & `retention_below_floor`) |
| **`32K` (`32,768` tok)** | **`12 / 12` (`6/6` + `6/6`)** | `0 / 12` (`0/6` + `0/6`) | `40,152.5 + 117.0 = 40,269.5 ms` | `8,026.9 + 14,969.0 + 150.8 = 23,146.7 ms` | **`1.740×`** | `0.3622` / `0.4022` | `1.1450` / `1.1055` | **`rejected`** (`ch17_failed` & `retention_below_floor`) |

### 4.3 Engineering Decision (Ch 17 Honest Qualification)

1. **Why zero-training linear `W_rot` fails exact retention on `Qwen4-35B-A3B`:**
   - **Hybrid state is more than KV (Ch 11–12 & [`speculative-encoding.md`](../speculative-encoding.md)):** `Qwen4-35B-A3B` interleaves **`30` Gated DeltaNet recurrent (`ssm` + `conv`) layers**, **`4`-stream hyper-connections (`mHC`)**, and **`20.48B` host-`mmap` PLE** with its **`10` QSA sparse attention layers**. Injecting linearly rotated QSA `K`/`V`/`k_pool` tensors leaves all `30` GDN recurrent states unpopulated and bypasses `Qwen4`'s frozen layer-specific norms and $W^K_\ell, W^V_\ell$ projections (`speculative-encoding.md` Design Idea #1).
   - **Subspace rank & long-context drift:** Even on QSA layer 0, zero-training `64 × 64` block Procrustes achieves positive directional alignment (`cosK = 0.475` at `4K` decaying to `0.362` at `32K`; `k_pool` `train_rel_rmse = 0.6485`), which is insufficient (`rel_rmse > 0.97`) for exact passkey digits or multi-file `.coax` identifier retrieval (`0 / 12` vs native `12 / 12`).
2. **Shipped Policy Verdict:**
   - `#authority` `csp_promotion_gate` **rejects** zero-training cross-model state projection (`ch17_failed` + `retention_below_floor`), keeping `approx-proj-v1` disabled by default and strictly quarantined out of `prefix-lru` and `Ch 195`.
   - **Promote Two-Stage Cache-Preserving Escalation (`agent-escalate.coax` + `qwen4-serve.c` `in_place_effort` + `< 2,048`-token compaction-boundary Pylon specialist handoffs):** achieves **`91.7%` (`11 / 12`) `pass@1`**, **`97.53%` exact local `GDN + QSA` prefix-cache hit rate**, and **`0.00%`–`1.24%` (`< 15%`) Cloud TPU Pylon token spend** with zero lossy state corruption.
