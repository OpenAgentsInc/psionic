# `#1181` / `#1185` Live `Terminal-Bench 2.0` Baseline Receipt (Harbor + OpenCode + `Qwen4-35B-A3B`)

Execution-verified end-to-end agentic evaluation of local **`Qwen/Qwen4-35B-A3B` (`Q4_K_M` + `blk.40.nextn` MTP, Apache-2.0)** inside isolated **Docker** containers orchestrated by **Harbor `0.27.0`** and **OpenCode `1.x` (`@ai-sdk/openai-compatible`)** via [`psionic/tools/oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py), paired `1:1` with server-side `psionic.training_trace.v1` token/logprob capture (`--capture-jsonl`).

- **Date:** 2026-12-06 (`UTC`)
- **Commit (`HEAD`):** `dc62b4ae` + `Q4C_ERR_CAP = 8` sync (removing `8 KiB` `Q4_MAX_ARG_STR` & `32 KiB` `Q4P_MAX_BODY` stack caps, preserving tool-free `<tool_call>` literals via `QWEN4_PARSE_NO_TOOLS`, and syncing `Q4C_ERR_*` in `qwen4-tokenizer.c` so `seg_cap = 256` grows dynamically past step 18; initial `107846c4` baseline preserved for comparison)
- **Dataset:** `terminal-bench@2.0` (`laude-institute/terminal-bench-2.git @ 69671fbaac6d67a7ef0dfec016cc38a64ef7a77c`, deterministic 10-task cross-category baseline slice)
- **Orchestrator:** [`psionic/tools/oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py) (`--jobs 1 --reasoning-effort high --agent-timeout-multiplier 0.3 --strict-atif-parity`)
- **Related Docs:** [Post-Training Overview](README.md) · [Shootout Results (`oa_shootout_v1`)](shootout-results.md) · [Desktop-Bench 250 Baseline](desktop-bench-baseline.md) · [`#1183` Sandbox & `pilot-v1` Audit](pilot-v1-audit-and-sandbox-receipt.md) · [Live TPU `v6e-8` `MoE-LoRA` Run & Gates `1..5` Verdict (`v1`)](tpu-moe-lora-run-v1.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md) · [Agentic Harnesses & Scale](agentic-harnesses-and-scale.md)

---

## 1. Runtime & Harness Configuration Receipt

| Property | Live Verified Value |
| --- | --- |
| **Server Binary** | `psionic-qwen4-serve` (`engine_build: "psionic-qwen4-v2"`, `backend: "psionic-metal"`, Apple M5 Max Metal 4) |
| **Weights & Digests** | `Qwen4-35B-A3B-Q4_K_M.gguf` (`weights_sha256: fdd8d542...9d49c`) + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`MTP K=2`) |
| **Context & Memory** | `--ctx-size 65536` (`kv_q8` + `30` GDN recurrent layers, `prefix_slots: 4`), **`23,218 MiB`** GPU unified + **`13,428 MiB`** host-`mmap` PLE |
| **Container Bridge** | Host `http://127.0.0.1:18095/v1` (`0.0.0.0:18095`) ↔ Docker `http://host.docker.internal:18095/v1` (`--allow-agent-host host.docker.internal`) |
| **OpenCode Config** | `psionic/qwen4-35b-a3b`, `limit: {context: 65536, output: 16384}`, base `options.reasoningEffort: "auto"`, `variants.high.reasoningEffort: "high"`, `lsp: false`, `autoupdate: false`, `share: "disabled"` |

### Real-World Harness Refinements Verified in [`oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py)
1. **Eliminated Docker Post-Completion Pipe Hangs (`lsp: false`):** OpenCode `1.x` spawns background LSP child processes when editing `.md`/`.html`/`.py` files; inside `docker compose exec ... | tee /logs/agent/opencode.txt`, inherited stdout/stderr descriptors kept `process.communicate()` blocked until `AgentTimeoutError` even after `step_finish` (`reason: "stop"`). Forwarding `"lsp": false, "autoupdate": false, "share": "disabled"` in `opencode_config` enabled clean immediate container exit on `cancel-async-tasks` (`146.4s`), `log-summary-date-ranges` (`88.1s`), and `openssl-selfsigned-cert` (`138.6s`).
2. **Zero-Cost Background Title Generation (`options.reasoningEffort: "auto"`):** OpenCode fires a tool-free background title-generator call (`tools = []`) at session start using the same `x-opencode-session-id` (`ses_...`) without `--variant`. Setting base `options.reasoningEffort = "auto"` (while keeping `"high"` on `variants.high`) routes tool-free side turns through `#authority q4_resolve_auto_effort(has_tools=false)` → `off` (`0` `<think>` tokens) and lets `_load_capture_turns` filter non-agent side calls cleanly.
3. **Explicit `limit: {context: 65536, output: 16384}` + Non-Interactive `-y` + Post-Timeout Orphan Cutoff:** Exposes the `65,536` context budget to OpenCode's compaction loop, gives `effort = "high"` (`cap = 4,096`) `12K+` post-`</think>` tool-call tokens, filters orphaned shared-container turns recorded after `agent_execution.finished_at` (`+ 500 ms`), and passes `-y` so Harbor never blocks on `--allow-agent-host` confirmation.

---

## 2. Aggregate Scoreboard & `#1182` Prefix-Cache / ATIF Capture Stats

| Metric | Initial `107846c4` Run | Updated `dc62b4ae` + `Q4C_ERR_CAP` 10-Task Result |
| --- | --- | --- |
| **Overall `pass@1` (`scorable_trials = 10`, `unscorable = 0`)** | `4 / 10` (`40.0%`) | **`5 / 10` (`50.0%`)** (`5 / 9` = **`55.6%`** excluding `> 65K` repo dump) |
| **`HTTP 400 chat encoding capacity exceeded (8)` Aborts** | `3 / 10` (`build-cython-ext`, `build-pmars`, `git-multibranch`) | **`0 / 10` (`0 / 128` agent turns = `0%`)** |
| **ATIF Trajectory ↔ `TrainingTrace` Parity (`--strict-atif-parity`)** | `10 / 10` (`111 / 111` steps) | **`10 / 10` trajectories, `128 / 128` agent steps matched (`0` parity mismatches)** |
| **Token & Logprob Array Integrity (`traces.jsonl`)** | `111 / 111` (`100%`) | **`128 / 128` (`100%`)** exact `len(prompt_token_ids) == prompt_tokens` & `len(completion_token_ids) == len(behavior_logprobs) == completion_tokens` |
| **Total Prompt Tokens Across Agent Turns** | `1,342,455` (`111` turns) | **`1,745,002`** (`128` turns, `13,633` mean prompt tokens/turn) |
| **Total `#1182` Cached Prefix Tokens (`cached_tokens`)** | `1,216,537 / 1,342,455` (`90.62%`) | **`1,633,128 / 1,745,002` (`93.59%` overall; `96.74%` across `34` turns on `build-pmars`!)** |
| **Total Generated / `<think>` Tokens** | `47,055` (`33,632` `<think>`) | **`48,908` completion tokens (`33,796` `<think>` tokens = `69.10%`)** |
| **Trial Wall Time (`--jobs 1`, incl. Docker pull + `nvm`/OpenCode install)** | `345.8s` median | `410.0s` median (`72.0s`–`270.0s` agent execution; `2.77s`–`54.27s` pytest verifier) |

---

## 3. Per-Task `Terminal-Bench 2.0` Breakdown (`dc62b4ae` + `Q4C_ERR_CAP` Baseline)

| Task (`terminal-bench@2.0`) | Bucket | Outcome (`reward`) | ATIF / Trace Steps | Agent Exec (`s`) | Prompt Tokens | Cached Tokens (`%` Hit) | Output / `<think>` Tokens | Terminal / Verifier Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `build-pmars` | `build` | **PASS (`1.0`)** *(flipped from `0.0`!)* | **`34 / 34`** | `270.0s` | `613,947` | **`593,904` (`96.7%`)** | `8,470 / 5,672` | **`4 passed in 0.30s`** (`test_pmars_works`, `test_headless_no_x11`, `test_debian_source_used`, `test_built_from_source`; `0` HTTP 400!) |
| `fix-code-vulnerability` | `debug` / `other` | **PASS (`1.0`)** | `14 / 14` | `270.0s` | `162,891` | `150,307` (**`92.3%`**) | `1,755 / 660` | **`367 passed, 6 passed`** (diagnosed & patched vulnerability; background test server held shell open to cap) |
| `fix-git` | `git` | **PASS (`1.0`)** | `9 / 9` | `270.0s` | `93,972` | `84,441` (**`89.9%`**) | `4,138 / 3,276` | **`2 passed`** (recovered orphaned reflog commit `650dba4`, resolved merge conflict into `master`) |
| `log-summary-date-ranges` | `cli` / `other` | **PASS (`1.0`)** | `6 / 6` | **`88.1s`** | `53,806` | `44,775` (**`83.2%`**) | `1,516 / 480` | **`2 passed`** (clean exit in `88.1s`) |
| `openssl-selfsigned-cert` | `systems` / `other` | **PASS (`1.0`)** | `15 / 15` | **`138.6s`** | `155,157` | `145,979` (**`94.1%`**) | `4,318 / 1,816` | **`6 passed`** (clean 15-turn OpenSSL X.509 generation & verification in `138.6s`) |
| `cancel-async-tasks` | `python` / `other` | `FAIL (0.0)` | `8 / 8` | `146.4s` | `97,227` | `89,519` (**`92.1%`**) | `6,241 / 4,755` | Clean exit; **`5 / 6` pytest tests passed**, missed `test_tasks_cancel_above_max_concurrent` |
| `build-cython-ext` | `build` | `FAIL (0.0)` | **`20 / 20`** | `270.0s` (`10.39s` ver) | `319,675` | **`301,392` (`94.3%`)** | `8,395 / 5,595` | **`0` HTTP 400** (ran full `270.0s` `0.3×` budget; `2 passed, 9 failed` — cloned repo & audited NumPy 2.3 / Python 3.13 imports before `270s` cap) |
| `git-multibranch` | `git` | `FAIL (0.0)` | **`18 / 18`** | `270.0s` (`54.27s` ver) | `213,093` | **`203,361` (`95.4%`)** | `5,180 / 3,270` | **`0` HTTP 400** (ran full `270.0s` `0.3×` budget; configured SSH + bare git `post-receive` hook deploying `main`/`dev` before Nginx HTTPS finished starting) |
| `regex-log` | `cli` / `other` | `FAIL (0.0)` | `2 / 2` | `270.0s` | `19,543` | `11,861` (`60.7%`) | `8,650 / 8,194` | Over-thought regex edge cases (`8,194` `<think>` tokens across 2 turns = `94.7%` reasoning), hit `270s` cap |
| `sanitize-git-repo` | `git` | `FAIL (0.0)` | `2 / 2` | `72.0s` | `15,691` | `7,589` (`48.4%`) | `245 / 78` | Aborted at step 3 by **`HTTP 400 prompt exceeds max_ctx`** (single unpaginated repo dump `> 65,536` tok) |

---

## 4. Resolved Runtime Bottlenecks & Remaining Post-Training Targets

1. **Resolved Zero-Training Unlock (`+10.0%` `pass@1`, `build-pmars` `0.0 -> 1.0`): Dynamic Tool-Arg Slice (`dc62b4ae`) + `Q4C_ERR_CAP = 8` Segment Retry Sync:**
   - Replacing fixed `Q4_MAX_ARG_STR :: 8192` / `Q4P_MAX_BODY :: 32768` stack buffers with heap tail slices (`dc62b4ae`) AND aligning `Q4C_ERR_*` in [`psionic/platform/qwen4-tokenizer.c`](../../platform/qwen4-tokenizer.c) with [`psionic/lib/qwen4/chat-encode.coax`](../../lib/qwen4/chat-encode.coax) (`Q4_ERR_CAP = 8`, verified by `30`-turn `> 300`-segment regression check `5h` in [`psionic/tests/qwen4_serve_p0b_test.c`](../../tests/qwen4_serve_p0b_test.c)) eliminated **100% (`0 / 128`)** of `HTTP 400 chat encoding capacity exceeded (8)` aborts and immediately unlocked **`build-pmars` (`PASS 1.0`, `34` turns, `96.7%` KV cache hit)**.
2. **Step-Efficiency Under Tight Wall-Clock Caps (`2 / 5` remaining failures — `build-cython-ext`, `git-multibranch`):**
   - Under `--agent-timeout-multiplier 0.3` (`270.0s`), both tasks progressed cleanly with zero HTTP errors (`20` and `18` steps, `94.3%`–`95.4%` KV hit) — `git-multibranch` already had working SSH + `post-receive` deployment (`remote: Deployed branch 'dev' to /var/www/dev`) — but spent too many early turns inspecting files individually before building/starting services.
3. **Single-Turn Unbounded Command Output (`1 / 5` failures — `sanitize-git-repo`):**
   - Dumping raw git blobs/patches across an entire repository in one bash invocation exceeded `65,536` tokens before OpenCode's between-turn compaction could run (`HTTP 400 prompt exceeds max_ctx`). Reinforcing head/tail bounded inspection (`git log --stat`, `grep -l`) in SFT/RLVR (`#1183`–`#1184`) prevents single-turn context blowups.
4. **Reasoning Over-Allocation on Pure Algorithmic CLI Prompts (`1 / 5` failures — `regex-log`) & Subtle Concurrency Edge Case (`1 / 5` failures — `cancel-async-tasks`, `5 / 6` pytest tests passed):**
   - Directly targeted by overlong-`<think>` soft penalties and execution-verified fault-recovery trajectories in `#1183`–`#1184`.

---

## 5. `#1183` Execution-Verified `pilot-v1` Trajectory Dataset & GCS Receipt

Harvested sequentially on the same warm `psionic-qwen4-serve` (`0.0.0.0:18095`) via [`psionic/tools/oa-repo2task.py`](../../tools/oa-repo2task.py) and [`psionic/tools/oa-data-factory.py`](../../tools/oa-data-factory.py), tokenized with exact `Qwen4-35B-A3B` GGUF BPE (`vocab_size = 248,320`, special tokens `248045..248069`), audited by `#authority` [`contaminate.coax`](../../lib/post-train/contaminate.coax) (`0` hits against `Terminal-Bench 2.0`, `SWE-bench Verified`, and `oa_shootout_v1`), verified directly against `qwen4-tpu-train.cc` (`q4_build_packed_dataset`, `seq_cap = 4096`), and uploaded to **`gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/pilot-v1/`**:

| Artifact (`gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/pilot-v1/`) | Bytes | SHA-256 | Trajectories / ATIF Calls | Token & `qwen4-tpu-train` Admission Receipt |
| --- | --- | --- | --- | --- |
| `sft_traces.jsonl` | `1,076,452 B` | `29efdb2df7fc2eec99cf828f81f8cd0c57bd9257d58d85730b8a4bd10764dee5` | **`38` verified `PASS` trajectories** (`186` ATIF calls: `9` `repo2task`, `9` `privileged_self_distill`, `10` `fault_recovery` `<= 4` turns, `10` `coax_formal` `#authority` `0`-mutant) | `25,632` coalesced prompt + `20,065` completion (`8,320` `<think>`, `max_think = 271`); **`38 / 38` admitted (`8` 4K bins, `0` rejected, `0` contam)** |
| `gspo_traces.jsonl` | `1,454,028 B` | `d5b7421f9d227e5a454be9e62b83c4b5a588626291a16d5c881ec3af7aa573ff` | **`53` trajectories** (`38` `verified_pass` + `15` unhinted contrast rollouts = `246` ATIF calls) | `26,367` completion (`11,391` `<think>`); **`53 / 53` admitted (`11` 4K bins, `0` rejected, `0` contam)** |
| `batch0_traces.jsonl` | `229,846 B` | `23ba0bd5...` (see `manifest.json`) | `8` initial 4-stream verified `PASS` trajectories (`40` ATIF calls, uploaded early) | **`8 / 8` admitted (`2` 4K bins, `0` rejected, `0` contam)** |
| `manifest.json` | `32,945 B` | `a8a203b4368b1a5816a99ffb5f50583d67d2fac1e76e211bdaf01f40fd048841` | Full per-batch receipts + `0` `<privileged_hint>` / markup leaks | Verified `vocab_size = 248320` |
| `_DATASET_READY.json` | `987 B` | Ready marker (`2026-12-06T04:23:48Z`) | Signals Cloud TPU `v6e-8` MoE-LoRA trainer readiness | `ready: true`, `contamination_hits: 0` |
