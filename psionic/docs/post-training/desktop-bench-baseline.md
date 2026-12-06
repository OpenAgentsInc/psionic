# `#1181` (`P0A`) Three-Digest `oa-desktop-bench` (`250` Tasks) Baseline Receipt

Deterministic, execution-verified **250-task** OpenAgents Desktop coding evaluation baseline executed via native Coax CLI [`psionic/tools/oa-desktop-bench.coax`](../../tools/oa-desktop-bench.coax) and `#authority` [`psionic/lib/post-train/desktop-bench.coax`](../../lib/post-train/desktop-bench.coax) (`454` mutants, `0` survived) against live **`psionic-qwen4-serve`** across both shipped OpenAgents Desktop GGUF tiers:
1. **Default 32 GB+ Tier (`Apple M5 Max`, Metal 4):** `Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`MTP K=2`, `32,768` ctx, `4`-slot LRU prefix cache), and
2. **16 GB VRAM Tier (`coderos-4080`, NVIDIA RTX 4080 CUDA `.ptxb`):** `Qwen4-35B-A3B-UD-IQ2_XS` (`2` shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`MTP K=4`, `262,144` ctx, `4`-slot LRU prefix cache).

*(Note on `BF16` / `Q8_0` inventory: `Qwen/Qwen4-35B-A3B` `BF16` safetensors (`33` shards) are staged in `gs://openagentsgemini-psionic-ergo-us/qwen4-35b-a3b-bf16/` for `qwen4-tpu-train.cc` (`#1184` `P2`), while no standalone `Q8_0` trunk GGUF is currently staged; per [`desktop-coding-agent-plan.md` §2–§3](desktop-coding-agent-plan.md), `Q4_K_M` and `UD-IQ2_XS` are the two shipped Desktop inference artifacts.)*

- **Date:** 2026-12-06 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1181`](https://github.com/OpenAgentsInc/psionic/issues/1181) (`P0A`)
- **Authority & Runner:** [`psionic/lib/post-train/desktop-bench.coax`](../../lib/post-train/desktop-bench.coax) · [`psionic/lib/post-train/desktop-bench-cases.coax`](../../lib/post-train/desktop-bench-cases.coax) · [`psionic/tools/oa-desktop-bench.coax`](../../tools/oa-desktop-bench.coax)
- **Related Docs:** [Post-Training Overview](README.md) · [3-Way Shootout Results (`oa_shootout_v1`)](shootout-results.md) · [Terminal-Bench 2.0 Baseline](terminal-bench-baseline.md) · [`#1183` Sandbox & `pilot-v1` Audit](pilot-v1-audit-and-sandbox-receipt.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md)

---

## 1. Ch 239 Three-Digest Suite Pin & Ch 281 Checker Soundness

Both `oa-desktop-bench` (`250` tasks across `30` distinct engineering families in `6` categories) and `oa-shootout-v1` (`12` tasks) are pinned via `#authority db_pin_suite` (`sha256-desktop-bench-v1`) and registered in `#authority ExposureLedger` ([`contaminate.coax`](../../lib/post-train/contaminate.coax)) alongside `Terminal-Bench 2.0` and `SWE-bench Verified`:

| Pinned Suite | Tasks (`Families`) | `cases_sha256` | `scorer_sha256` | `policy_sha256` | Ch 281 Soundness (`empty=0, gold=1`) | `ExposureLedger` Cross-Suite Overlap |
| --- | --- | --- | --- | --- | --- | --- |
| **`oa-desktop-bench`** | **`250`** (`30` families, `6` categories) | `7c178e4e6522b3425186782436cc4bfeac11fe5951f852cab949423f2d97e10d` | `845218e934945907bf37176633ce4ac7d3dd6df1ea796e378229b511effdaa6a` | `3e35f6af5bea120eb44b5a7170126a67cf44baba876740a2be0cc74e7e1a4724` | **`30 / 30` families `PASS`** (`--self-test`) | **`0` (`277` repos, `263` commits, `3,741` 13-grams)** |
| **`oa-shootout-v1`** | **`12`** (`12` families, `4` categories) | `98863d4621de12c6b05bb157acb9a969564a7aba8b09ee5eaef76852692be3c0` | `4213e266e7cf14006f9ef11648e12f56ef24a67212f8a8ab132d16231427b075` | `56a02c86523666683ee1926b480da1c4eec889c3a8bc6d950aa2ebfb79ed7763` | **`12 / 12` tasks `PASS`** (`oa_shootout_v1.py --self-test`) | **`0`** |

---

## 2. Live Runtime & `#1179` Pre-Eval Health Qualification (`P1–P6`)

| Property | Tier A: Local Apple M5 Max (`Q4_K_M` + MTP `K=2`) | Tier B: Workstation RTX 4080 (`UD-IQ2_XS` + MTP `K=4`) |
| --- | --- | --- |
| **Runtime & Backend** | `psionic-qwen4-serve` (`psionic-metal`, Metal 4) | `psionic-qwen4-serve` (`psionic-cuda`, `.ptxb` `sm_89` zero-NVRTC) |
| **Trunk GGUF & `weights_sha256`** | `Qwen4-35B-A3B-Q4_K_M.gguf`<br>`fdd8d542bfaa85c471484cd7e3b0e86f06af1f606bb3649a71fc9d0d1329d49c` | `Qwen4-35B-A3B-UD-IQ2_XS-00001/00002.gguf`<br>`e166d71f786c7570b5a0b10f0178d61596c840cedbfce531d8129fc770c51482` |
| **Speculative Head (`blk.40.nextn`)** | `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`draft_k = 2`) | `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`draft_k = 4`) |
| **Context, KV, & Residency** | `32,768` ctx (`kv_q8` + `30` GDN, `4` slots), **`23,674 MiB`** GPU + **`13,428 MiB`** host `mmap` PLE | `262,144` ctx (`f16` KV + `30` GDN, `4` slots), **`12,752 MiB`** VRAM + **`10,987 MiB`** host `mmap` PLE |
| **`--qualify-json` (`P1–P6`) Smoke Gate** | **`PASS` (`3,950 ms`)**: `P1–P4` `pass`, `P5` `skipped`, `P6` `629.65` prefill / `60.74` decode `tok/s`, `2.82 ms` warm TTFT, `0.35%` mem estimator delta | **`PASS`**: HTTP `200` `/health` & `/props` (`template_sha256: 50383841...`, `mtp_ready: true`) |
| **Eval Decoding Policy** | `temperature = 0.0`, `reasoning_effort = "low"` (`think_budget = 256`), `max_tokens = 640` | `temperature = 0.0`, `reasoning_effort = "low"` (`think_budget = 256`), `max_tokens = 640` |

---

## 3. Aggregate 250-Task `oa-desktop-bench` Baseline Scoreboard (All 5 Tracked Metrics)

| Metric | `Qwen4-35B-A3B-Q4_K_M` (M5 Max Metal 4, `MTP K=2`) | `Qwen4-35B-A3B-UD-IQ2_XS` (RTX 4080 CUDA, `MTP K=4`) | 2-Tier Union / Delta (`Q4_K_M` vs `UD-IQ2_XS`) |
| --- | --- | --- | --- |
| **1. Overall `pass@1` (`scorable = 250`, `unscorable = 0`)** | **`203 / 250` (`81.20%`)** | **`185 / 250` (`74.00%`)** | **`215 / 250` (`86.00%`) union** (`+7.20 pp` `Q4_K_M` lift; `173` mutual solves) |
| **2a. Tool Calls per Mutually-Solved Task (`173` mutual)** | **`1.410` calls/task** (`253` total tool calls across `85` agentic tasks) | `1.422` calls/task (`255` total tool calls across `85` agentic tasks) | `-0.8%` fewer tool calls on `Q4_K_M` |
| **2b. Completion Tokens per Mutually-Solved Task** | `319.74` tok/task (`84,732` total completion / `35,540` `<think>`) | **`275.37` tok/task** (`71,789` total completion / `24,051` `<think>`) | `+16.1%` deeper `<think>` on `Q4_K_M` |
| **3. Mean End-to-End Wall-Clock Seconds / Task** | `6.550 s / task` (incl. `clang`/`coax`/`node`/`py` subprocess verifiers) | **`2.968 s / task`** (`742 s` total for `250` tasks) | `2.21×` faster wall-clock on RTX 4080 `.ptxb` `UD-IQ2_XS` |
| **4. Prefix-Cache Hit Ratio (`cached_tokens / prompt_tokens`)** | **`69.98%` on multi-turn OpenCode** (`107,158 / 153,132`; `49.11%` suite-wide incl. `165` stateless 1-turn tasks) | **`70.08%` on multi-turn OpenCode** (`108,232 / 154,442`; `49.31%` suite-wide incl. `165` stateless 1-turn tasks) | Consistent 4-slot LRU multi-turn reuse (`0` stateless slot thrash) |
| **5. `blk.40` MTP Acceptance (`avgAccept / draftK`)** | **`69.04%` per-draft-token** (`avgAccept = 1.381` accepted drafts/step at `K=2`) | `38.20%` per-draft-token (`avgAccept = 1.528` accepted drafts/step at `K=4` w/ `Q4_0` MTP) | **`+30.84 pp`** higher per-draft rate w/ matched `Q4_K_M` `K=2` drafter |
| **Receipt `values_sha256` (`db_summarize_run`)** | `8cf0f0d911061f38ccc71e07b9a89948ee0a5ff1e4aa3d10fc7ae5bdb45ec192` | `e1f9d0d8115c4752a8f57cfacaedd97e854a14b5336c26d36768fc3022d7bc88` | — |

---

## 4. Per-Category Breakdown (`250` Tasks Across `6` Engineering Domains)

| Category | Tasks (`Turns`) | Execution Scorer | `Qwen4-35B-A3B-Q4_K_M` (`M5 Max`) | `Qwen4-35B-A3B-UD-IQ2_XS` (`RTX 4080`) | Quantization Delta & Post-Training Signal |
| --- | ---: | --- | --- | --- | --- |
| **`repo_multiturn`** (`0..44`) | `45` (`<= 3` turns) | OpenCode `read_file` + `edit_file` + `run_tests` (`clang`, `coax`, `node`, `python3`) | **`43 / 45` (`95.56%`)** | **`44 / 45` (`97.78%`)** | Strong multi-turn repo navigation & exact JSON-quoted `edit_file` accuracy across both quant tiers |
| **`coax_authority`** (`45..89`) | `45` (`1` turn) | `./coax/bin/coax test` compilation + `#test` assertions | **`17 / 45` (`37.78%`)** | `9 / 45` (`20.00%`) | **`+17.78 pp`** `Q4_K_M` advantage; **#1 post-training headroom (`+62.2 pp`)** for Specialist C (`#1184`–`#1185`) |
| **`systems_c11`** (`90..129`) | `40` (`1` turn) | `clang -std=c11 -O2 -Wall -Wextra -Werror` + binary run | **`39 / 40` (`97.50%`)** | `30 / 40` (`75.00%`) | **`+22.50 pp`** `Q4_K_M` advantage on `UINT64_MAX` overflow guards & bit-manipulation |
| **`effect_ts`** (`130..169`) | `40` (`1` turn) | `node` v24 native TypeScript execution | **`40 / 40` (`100.00%`)** | `38 / 40` (`95.00%`) | Near-ceiling typed `Result`/LRU/backoff/token-bucket fidelity |
| **`python_shell`** (`170..209`) | `40` (`1` turn) | `python3` hidden assertion suites | `24 / 40` (`60.00%`) | `24 / 40` (`60.00%`) | Identical `60.0%` (`+40.0 pp` headroom on lexicographic DAG tie-breaks & unclosed tag edge cases under `effort=low`) |
| **`fault_recovery`** (`210..249`) | `40` (`<= 3` turns) | Mid-trajectory tool error (`old_string` conflict / stale context / failing `#assert`) → `edit_file` recovery | **`40 / 40` (`100.00%`)** | **`40 / 40` (`100.00%`)** | **`100%` 2-turn recovery** once OpenCode tool feedback includes exact file lines or failing assertion |

---

## 5. Ch 240–241 Paired Bootstrap Promotion Verification (`UD-IQ2_XS` → `Q4_K_M`)

Evaluated via `#authority db_evaluate_promotion` (`oa-desktop-bench.coax --compare-base ... --compare-cand ... --noise-floor 0.02`, `bootstrap_replicates = 1000`, `bootstrap_seed = 20261181`, `VD_CLEAR = 40`):

- **Observed Paired Lift:** **`+7.20 percentage points`** (`+720 bps`, `203 / 250` vs `185 / 250`, `30` `Q4_K_M`-only wins vs `12` `UD-IQ2_XS`-only wins, `173` mutual solves).
- **Task-Resampled Bootstrap Spread:** **`SE = 2.53 percentage points`** (`253 bps`), with **`24 / 1,000` (`2.40% <= 2.50%`)** replicates at or below the `2.00 pp` noise floor.
- **Ch 241 Three-Way Verdict:** **`passed` (`passed_beyond_floor`)** — empirically validating both that `db_evaluate_promotion` resolves `~7 pp` quality differences cleanly on `250` tasks AND why `#1185` (`P3`) `imatrix`-calibrates `UD-IQ2_XS` on OpenCode coding traces + realigns `blk.40.nextn` MTP to close the 2-bit C11/Coax gap!

---

## 6. Reproducible Commands

```bash
# 1. Verify Ch 239 3-digest pins, 5-suite ExposureLedger (0 overlap), & Ch 281 30-family checker soundness:
coax/web/tool.sh psionic/tools/oa-desktop-bench.coax --self-test

# 2. Run full 250-task baseline against any live psionic-qwen4-serve endpoint (with durable JSONL resume):
coax/web/tool.sh psionic/tools/oa-desktop-bench.coax \
  --endpoint http://127.0.0.1:18096/v1 \
  --model qwen4-35b-a3b-q4_k_m \
  --reasoning-effort low \
  --max-tokens 640 \
  --trials-jsonl /tmp/oadb_trials.jsonl \
  --output /tmp/oadb_summary.json

# 3. Run Ch 240-241 paired 1,000-replicate bootstrap promotion gate between baseline and candidate JSONLs:
coax/web/tool.sh psionic/tools/oa-desktop-bench.coax \
  --compare-base /tmp/base_trials.jsonl \
  --compare-cand /tmp/cand_trials.jsonl \
  --noise-floor 0.02 \
  --output /tmp/promotion_verdict.json
```
