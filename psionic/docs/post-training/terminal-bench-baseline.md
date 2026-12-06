# `#1181` / `#1185` Live `Terminal-Bench 2.0` Baseline Receipt (Harbor + OpenCode + `Qwen4-35B-A3B`)

Execution-verified end-to-end agentic evaluation of local **`Qwen/Qwen4-35B-A3B` (`Q4_K_M` + `blk.40.nextn` MTP, Apache-2.0)** inside isolated **Docker** containers orchestrated by **Harbor `0.27.0`** and **OpenCode `1.x` (`@ai-sdk/openai-compatible`)** via [`psionic/tools/oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py), paired `1:1` with server-side `psionic.training_trace.v1` token/logprob capture (`--capture-jsonl`).

- **Date:** 2026-12-06 (`UTC`)
- **Commit (`HEAD`):** `107846c4` (`#1178` Wave 2B Metal acceleration + `#1179` `/props` + `#1182` `P0B` `<think>` budget closer & `4 × 32K` LRU prefix cache)
- **Dataset:** `terminal-bench@2.0` (`laude-institute/terminal-bench-2.git @ 69671fbaac6d67a7ef0dfec016cc38a64ef7a77c`, deterministic 10-task cross-category baseline slice)
- **Orchestrator:** [`psionic/tools/oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py) (`--jobs 1 --reasoning-effort high --agent-timeout-multiplier 0.3 --strict-atif-parity`)
- **Related Docs:** [Post-Training Overview](README.md) · [Shootout Results (`oa_shootout_v1`)](shootout-results.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md) · [Agentic Harnesses & Scale](agentic-harnesses-and-scale.md)

---

## 1. Runtime & Harness Configuration Receipt

| Property | Live Verified Value |
| --- | --- |
| **Server Binary** | `psionic-qwen4-serve` (`engine_build: "psionic-qwen4-v2"`, `backend: "psionic-metal"`, Apple M5 Max Metal 4) |
| **Weights & Digests** | `Qwen4-35B-A3B-Q4_K_M.gguf` (`weights_sha256: fdd8d542...9d49c`) + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`MTP K=2`) |
| **Context & Memory** | `--ctx-size 65536` (`kv_q8` + `30` GDN recurrent layers, `prefix_slots: 4`), **`23,218 MiB`** GPU unified + **`13,428 MiB`** host-`mmap` PLE |
| **Container Bridge** | Host `http://127.0.0.1:18093/v1` ↔ Docker `http://host.docker.internal:18093/v1` (`--allow-agent-host host.docker.internal`) |
| **OpenCode Config** | `psionic/qwen4-35b-a3b`, `limit: {context: 65536, output: 16384}`, base `options.reasoningEffort: "auto"`, `variants.high.reasoningEffort: "high"`, `lsp: false`, `autoupdate: false`, `share: "disabled"` |

### Real-World Harness Refinements Verified in [`oa-harbor-opencode.py`](../../tools/oa-harbor-opencode.py)
1. **Eliminated Docker Post-Completion Pipe Hangs (`lsp: false`):** OpenCode `1.x` spawns background LSP child processes when editing `.md`/`.html`/`.py` files; inside `docker compose exec ... | tee /logs/agent/opencode.txt`, inherited stdout/stderr descriptors kept `process.communicate()` blocked until `AgentTimeoutError` even after `step_finish` (`reason: "stop"`). Forwarding `"lsp": false, "autoupdate": false, "share": "disabled"` in `opencode_config` enabled clean immediate container exit on `cancel-async-tasks` (`146.4s`), `log-summary-date-ranges` (`88.1s`), and `openssl-selfsigned-cert` (`138.6s`).
2. **Zero-Cost Background Title Generation (`options.reasoningEffort: "auto"`):** OpenCode fires a tool-free background title-generator call (`tools = []`) at session start using the same `x-opencode-session-id` (`ses_...`) without `--variant`. Setting base `options.reasoningEffort = "auto"` (while keeping `"high"` on `variants.high`) routes tool-free side turns through `#authority q4_resolve_auto_effort(has_tools=false)` → `off` (`0` `<think>` tokens) and lets `_load_capture_turns` filter non-agent side calls cleanly.
3. **Explicit `limit: {context: 65536, output: 16384}` + Non-Interactive `-y`:** Exposes the `65,536` context budget to OpenCode's compaction loop, gives `effort = "high"` (`cap = 4,096`) `12K+` post-`</think>` tool-call tokens, accepts directory or file paths for `--capture-jsonl`, and passes `-y` so Harbor never blocks on `--allow-agent-host` confirmation.

---

## 2. Aggregate Scoreboard & `#1182` Prefix-Cache / ATIF Capture Stats

| Metric | Live 10-Task `terminal-bench@2.0` Result |
| --- | --- |
| **Overall `pass@1` (`scorable_trials = 10`, `unscorable = 0`)** | **`4 / 10` (`40.0%`)** (`4 / 6` = **`66.7%`** excluding HTTP 400 server-cap aborts) |
| **ATIF Trajectory ↔ `TrainingTrace` Parity (`--strict-atif-parity`)** | **`10 / 10` trajectories, `111 / 111` agent steps matched (`0` parity mismatches)** |
| **Token & Logprob Array Integrity (`traces.jsonl`)** | **`111 / 111` (`100%`)** exact `len(prompt_token_ids) == prompt_tokens` & `len(completion_token_ids) == len(behavior_logprobs) == completion_tokens` |
| **Total Prompt Tokens Across 111 Agent Turns** | `1,342,455` (`12,094` mean prompt tokens/turn) |
| **Total `#1182` Cached Prefix Tokens (`cached_tokens`)** | **`1,216,537 / 1,342,455` (`90.62%` overall; `97.64%` across all `99` warm turns!)** |
| **Total Generated / `<think>` Tokens** | `47,055` completion tokens (`33,632` `<think>` tokens = `71.47%`) |
| **Trial Wall Time (`--jobs 1`, incl. Docker pull + `nvm`/OpenCode install)** | `345.8s` median (`88.1s`–`270.0s` agent execution; `0.03s`–`54.8s` pytest verifier) |

---

## 3. Per-Task `Terminal-Bench 2.0` Breakdown

| Task (`terminal-bench@2.0`) | Bucket | Outcome (`reward`) | ATIF / Trace Steps | Agent Exec (`s`) | Prompt Tokens | Cached Tokens (`%` Hit) | Output / `<think>` Tokens | Terminal / Verifier Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fix-code-vulnerability` | `debug` / `other` | **PASS (`1.0`)** | `14 / 14` | `270.0s` | `164,410` | `150,307` (**`91.4%`**) | `1,755 / 660` | **`367 passed, 6 passed`** (diagnosed & patched vulnerability; background test server held shell open to cap) |
| `fix-git` | `git` | **PASS (`1.0`)** | `9 / 9` | `270.0s` | `93,972` | `84,441` (**`89.9%`**) | `4,138 / 3,276` | **`2 passed`** (recovered orphaned reflog commit `650dba4`, resolved merge conflict into `master`) |
| `log-summary-date-ranges` | `cli` / `other` | **PASS (`1.0`)** | `6 / 6` | **`88.1s`** | `53,806` | `44,775` (**`83.2%`**) | `1,516 / 480` | **`2 passed`** (clean exit in `88.1s`) |
| `openssl-selfsigned-cert` | `systems` / `other` | **PASS (`1.0`)** | `15 / 15` | **`138.6s`** | `155,157` | `145,979` (**`94.1%`**) | `4,318 / 1,816` | **`6 passed`** (clean 15-turn OpenSSL X.509 generation & verification in `138.6s`) |
| `cancel-async-tasks` | `python` / `other` | `FAIL (0.0)` | `8 / 8` | `146.4s` | `97,227` | `89,519` (**`92.1%`**) | `6,241 / 4,755` | Clean exit; **`5 / 6` pytest tests passed**, missed `test_tasks_cancel_above_max_concurrent` |
| `regex-log` | `cli` / `other` | `FAIL (0.0)` | `2 / 2` | `270.0s` | `19,543` | `11,861` (`60.7%`) | `8,650 / 8,194` | Over-thought regex edge cases (`8,194` `<think>` tokens across 2 turns = `94.7%` reasoning), hit `270s` cap |
| `build-cython-ext` | `build` | `FAIL (0.0)` | `18 / 18` | `207.6s` | `268,483` | `250,490` (**`93.3%`**) | `6,675 / 4,187` | Aborted at step 19 by **`HTTP 400 chat encoding capacity exceeded (8)`** (`Q4_MAX_ARG_STR :: 8192`) |
| `build-pmars` | `build` | `FAIL (0.0)` | `19 / 19` | `193.6s` | `236,888` | `202,288` (**`85.4%`**) | `4,448 / 2,945` | Aborted at step 20 by **`HTTP 400 chat encoding capacity exceeded (8)`** (`Q4_MAX_ARG_STR :: 8192`) |
| `git-multibranch` | `git` | `FAIL (0.0)` | `18 / 18` | `250.9s` | `238,797` | `229,288` (**`96.0%`**) | `9,069 / 7,241` | Aborted at step 19 by **`HTTP 400 chat encoding capacity exceeded (8)`** (`Q4_MAX_ARG_STR :: 8192`) |
| `sanitize-git-repo` | `git` | `FAIL (0.0)` | `2 / 2` | `72.0s` | `15,691` | `7,589` (`48.4%`) | `245 / 78` | Aborted at step 3 by **`HTTP 400 prompt exceeds max_ctx`** (single unpaginated repo dump `> 65,536` tok) |

---

## 4. Failure Taxonomy & High-Leverage Post-Training / Runtime Unlocks

1. **`Q4_MAX_ARG_STR :: 8192` Tool-Argument Echo Cap (`3 / 6` failures — `build-cython-ext`, `build-pmars`, `git-multibranch`):**
   - In `psionic/lib/qwen4/chat-encode.coax` (`line 36`, `q4_w_arg_pairs` at `line 402`), `abuf: [Q4_MAX_ARG_STR] u8` uses a fixed `8,192`-byte stack buffer when decoding `tool_calls[].function.arguments` strings in prior assistant messages, whereas `qwen4-tokenizer.c` (`line 1771`) only grows `jnode_cap`, `seg_cap`, and `byte_cap` on `Q4_ERR_CAP (8)`.
   - Whenever OpenCode emits a `write`, `edit`, or multi-script `bash` tool call whose JSON `arguments` string exceeds `8 KiB` (after `18`–`19` productive steps!), Turn `N` executes the tool, and Turn `N+1` fails immediately with `HTTP 400 chat encoding capacity exceeded (8)`. Widening `Q4_MAX_ARG_STR` (or slicing from caller-allocated scratch memory) is an immediate zero-training accuracy unlock across `build-*` and multi-file `git-*` tasks.
2. **Single-Turn Unbounded Command Output (`1 / 6` failures — `sanitize-git-repo`):**
   - Dumping raw git blobs/patches across an entire repository in one bash invocation exceeded `65,536` tokens before OpenCode's between-turn compaction could run (`HTTP 400 prompt exceeds max_ctx`). Reinforcing head/tail bounded inspection (`git log --stat`, `grep -l`) in SFT/RLVR (`#1183`–`#1184`) prevents single-turn context blowups.
3. **Reasoning Over-Allocation on Pure Algorithmic CLI Prompts (`1 / 6` failures — `regex-log`):**
   - Under `reasoning_effort = "high"`, `regex-log` consumed `8,194 / 8,650` (`94.7%`) completion tokens inside `<think>` across just 2 turns (`~4,096` `<think>` cap per turn) rather than iteratively testing candidate regexes with `python3 -c` in bash. Length-penalized multi-turn RLVR (`#1184`) directly targets this think-vs-execute balance.
4. **Subtle Concurrency Edge Case (`1 / 6` failures — `cancel-async-tasks`):**
   - Passed `5 / 6` verifier tests cleanly in `8` steps (`146.4s`, `92.1%` KV cache hit), missing only `test_tasks_cancel_above_max_concurrent`.
