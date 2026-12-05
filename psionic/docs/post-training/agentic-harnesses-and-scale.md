# Post-Training Agents: Harnesses, Sandboxes, Capture Proxies & Async RL at Scale

Architectural guide for post-training multi-turn coding and tool-use agents in **Psionic**, synthesizing lessons from the 2026 open agentic post-training ecosystem — including Hugging Face's [*Curriculum for Post-Training Agents*](https://huggingface.co/blog/huggingface/train-agents), [*Agent Glossary*](https://huggingface.co/blog/agent-glossary), [*One Sandbox per Rollout*](https://huggingface.co/blog/sergiopaniego/rl-environments-2026), [*Multi-Harness RL*](https://huggingface.co/spaces/FineEnvs/multi-harness-rl), [*Keep the Tokens Flowing* (16-library async RL survey)](https://huggingface.co/blog/async-rl-training-landscape), `OpenEnv` / `Harbor`, and Psionic's own harness, Pylon, and Cloud TPU contracts.

---

## 1. Vocabulary That Actually Separates Responsibilities

Agentic post-training breaks down quickly when "agent", "harness", and "environment" are conflated. Across Psionic ([`docs/harness.md`](../harness.md)) and the broader ecosystem, we keep five boundaries strict:

| Layer | Exact Responsibility | Psionic / OpenAgents Concrete Owner |
| --- | --- | --- |
| **Model** | Stateless function mapping `(tokens, multimodal embeddings, positions)` to next-token logits. Has no memory or loop across calls on its own. | `Qwen4-35B-A3B`, `Ergo 1.1T`, `Inkling 2 Mini`, `Olmicro` (`psionic/lib/qwen4/`, `psionic/lib/ergo/`). |
| **Scaffolding** | The *behavior-defining context contract* presented to the model: system prompt, tool schemas, `<think>` effort controls, `<tool_call>` grammar, skills, and context compaction format. | `qwen4/chat-encode.coax`, `qwen4/tool-parse.coax`, skill prompts, and system templates. |
| **Harness** | The *execution loop* around the model: invokes inference, parses `<tool_call>` blocks, executes tools, handles timeouts/retries, compacts history, and decides when the episode stops. | **OpenAgents Effect Desktop (`@opencode-ai/sdk` / OpenCode over `psionic-qwen4-serve`)**, Claude Code, Codex, Mini-SWE-Agent, Pi, Terminus 2. |
| **Agent & Policy** | **Agent = Model + Scaffolding + Harness.** The **Policy** $\pi(a \mid s)$ is the resulting action distribution induced *jointly* by model weights and the surrounding scaffold/harness. | Changing the harness around fixed weights shifts SWE-bench resolve rates by **13+ points** and can flip model rankings! |
| **Four-Layer "Environment" Stack** | 1. **Task + Verifier** (instruction, repo fixture, sound checker)<br>2. **Interaction Contract** (white-box step API or black-box capture proxy)<br>3. **Sandbox** (isolated container / microVM per rollout)<br>4. **Async Rollout + Trainer Runtime** | Harbor-compatible task bundles + Coax 3-way admitted checkers + ephemeral/resumable sandboxes + disaggregated TPU Rollout & Trainer slices. |

### The Five-Rung Agentic Post-Training Ladder

Moving a model from raw single-turn chat to reliable autonomous engineering follows five rungs of increasing infrastructure complexity and autonomy:

1. **Rung 1 — Trace SFT:** Imitate verified multi-turn agent trajectories from a stronger teacher. Fast and stable for cold-starting tool formats, **but off-policy**: the student never sees its own faulty edits or learns how to recover after a compiler/test error.
2. **Rung 2 — On-Policy / Multi-Teacher / Self-Distillation (`GKD`, `MOPD`):** Student generates trajectories; specialist teachers (or a privileged-context copy of the student itself) provide **dense per-token KL supervision** (`~10×` more sample-efficient than outcome RL, bounded by teacher knowledge).
3. **Rung 3 — Single-Turn Outcome RLVR (`GRPO` / `DAPO` / `GSPO`):** Deterministic checker grades single-turn math, schema, or code synthesis without needing a teacher.
4. **Rung 4 — Stateful Multi-Turn RL Environments (`1` Sandbox per Rollout):** Agent edits files, runs `./coax/bin/coax test`, inspects errors, and iterates across turns inside an isolated container/microVM; verifier grades terminal sandbox state.
5. **Rung 5 — Multi-Harness Async RL at Scale:** Real unmodified coding harnesses run concurrently against a **wire-level Capture Proxy** feeding a disaggregated, staleness-controlled async TPU/GPU trainer.

---

## 2. Multi-Harness RL: Preventing Harness Lock-In

### 2.1 The Three Modes of Single-Harness Overfitting

Training an agent inside a single fixed harness teaches the model *that harness's quirks* rather than general problem-solving (`Orchard`, `KwaiKAT`, `FineEnvs`):
1. **Action-format lock-in:** Calling tools by one harness's hardcoded names/arguments (`bash` vs. `execute_command`, JSON tool objects vs. XML `<tool_call>` vs. prose diff blocks), causing **catastrophic format failure** (`50+` point drops to near `0%`) in unseen harnesses.
2. **Context-structure lock-in:** Relying on one harness's specific file-tree header, error truncation wrapper, or history-compaction summary layout.
3. **Control-flow lock-in:** Leaning on a specific harness's automatic lint-retry hook or turn-limit reminder instead of self-checking before submitting.

### 2.2 Multi-Harness & Randomized-Scaffold Training Rules

Frontier open-weight agent recipes (`Inkling`, `LFM2.5`, `Kimi K3`, `Qwen3-Coder-Next`, `OpenForgeRL`, `FineEnvs`) converge on four concrete rules that Psionic adopts for Qwen 4 agentic post-training:

1. **Rotate harnesses across tasks, NOT inside a GRPO group:**
   - Sample a harness $H \in \{\text{OpenCode (OpenAgents Desktop primary)}, \text{Claude Code}, \text{Codex}, \text{Mini-SWE-Agent}, \text{Pi}\}$ per prompt group, and run all $G$ rollouts of that prompt under the **same harness $H$** (see [`desktop-coding-agent-plan.md`](desktop-coding-agent-plan.md)).
   - Keeping $H$ fixed within the $G$-rollout group ensures group-relative advantages $\hat{A}_i$ compare *better vs. worse actions*, never *easier vs. harder harnesses*!
2. **Randomize tool schemas & scaffold phrasing on white-box tasks (`Inkling` rule):** Vary tool ordering, parameter naming conventions, and system-prompt boilerplate across episodes so adapters generalize zero-shot to custom user scaffolds.
3. **Budget by supervised/processed tokens, NOT optimizer step count:**
   - Different harnesses produce radically different row counts per episode! Append-only harnesses (`OpenCode`, `Mini-SWE-Agent`) preserve a prefix-monotonic conversation (`~1` root-to-leaf training sequence per rollout), whereas context-rewriting/compacting harnesses (`Claude Code`) rewrite history mid-run (`~8` training sequences per rollout, `2.8×` more processed tokens for the same `1,000` steps!).
   - Balance harness sampling weights by **processed/supervised token volume** so context-rewriting harnesses do not silently dominate `75%+` of gradient updates.
4. **Evaluate checkpoints across a held-out matrix of `(seen harnesses × unseen harnesses)`:** Track both `pass@1` and **tool calls / tokens per mutually-solved task** across every harness cell.

---

## 3. White-Box Loops vs. Black-Box Wire Capture Proxies

There are two complementary ways to connect an agent loop to Psionic's RLVR / `GKD` trainer:

### 3.1 White-Box Path (Trainer Owns the Loop)
- The rollout worker calls `qwen4_prefill` / `qwen4_step_mtp` (or TPU batched decode), parses `<tool_call>` via `qwen4/tool-parse.coax`, executes `step(action)` against an HTTP/IPC sandbox server, appends `<tool_response>` tokens directly to the live token buffer (with `loss_mask = 0` and KV/GDN/PLE prefix preserved in memory!), and continues generation.
- **Pros:** Zero re-prefill waste, exact 5-subsystem prefix continuity, simplest debugging. Best for high-throughput math and standalone `coax check/test/mutate` RLVR.

### 3.2 Black-Box Capture Proxy Path (Training Through Unmodified External Harnesses)
When training through external shipped binaries (`Claude Code`, `Codex`, `OpenCode`, `Pi`, `Harbor` agents) whose loop we do not own (`Agent Lightning`, `Polar`, `OpenEnv RFC 006`):

```text
  Sandbox (1 per rollout: OpenCode / Claude Code / Codex / OpenAgents CLI)
     │  API_BASE_URL = http://capture-proxy/v1, API_KEY = <minted_session_id>
     ▼
  Psionic Capture Proxy (speaks Chat Completions, Responses, Anthropic Messages, Gemini)
     │  1. Authenticates session_id (401 otherwise; verifier never sees proxy key)
     │  2. Normalizes dialect -> canonical Qwen4 request (drops illegal empty tools=[])
     │  3. Calls Rollout Inference Engine NON-STREAMING with:
     │       - return_token_ids = true, return_behavior_logprobs = true
     │       - temperature = T_train, top_p = 1.0, top_k = -1 (+ MoE route_ids!)
     │  4. Stores exact (prompt_ids, completion_ids, logprobs, route_ids, model_version)
     │  5. Replays response to harness (synthesizing SSE chunks if stream=true requested)
     ▼
  Call-DAG -> Root-to-Leaf TrainingTrace Builder + Independent Harness Trace Audit (ATIF)
```

#### Five Non-Negotiable Capture Proxy Invariants
1. **Never reconstruct training tokens by re-tokenizing logged text (`Token Drift`):** Re-rendering JSON messages after an episode produces subtle BPE boundary shifts, whitespace differences, or `<think>` formatting mismatches where `logp_train` diverges catastrophically from the behavior policy. Always record the **exact integer `prompt_ids` and `completion_ids`** the inference engine consumed and emitted!
2. **Never stream between the proxy and the inference engine:** Wait for the complete turn from the engine, record clean atomic token IDs + logprobs, and replay SSE chunks to the harness if it requested streaming.
3. **Probe engine capability before training:** On startup, send a synthetic probe to verify the inference engine returns exact token IDs, raw/untruncated behavior logprobs, and (for MoEs) `route_ids`. Mark engines lacking token/logprob capture as **`eval_only`** and refuse training trace export!
4. **Reconstruct a Call-Tree / DAG (Not a Flat List):**
   - Harnesses retry failed calls, compact long contexts, and spawn sub-agents with distinct system prompts.
   - Link each captured model call $C_j$ as a child of the earlier call $C_i$ whose `prompt_ids ++ completion_ids` forms the **longest exact token prefix** of $C_j.\text{prompt\_ids}$.
   - Calls extending nothing (initial turn, sub-agent spawn, or post-compaction turn) become **roots**; abandoned retries remain **short sibling leaves**.
   - Every **root-to-leaf path** exports as one `TrainingTrace` sequence (`loss_mask = 0` on prompt/context/tool-output spans, `loss_mask = 1` on sampled completion spans; any turn with missing/misaligned logprobs is demoted to `loss_mask = 0` context rather than poisoning gradients).
5. **Independent Trajectory Cross-Check (`ATIF` Parity):** Compare the proxy's captured turn count and per-turn completion token counts against the harness's own trajectory log; mark any mismatched episode `unscorable` (never `reward = 0`)! This catches silent `HTTP 400` truncations mid-episode.

---

## 4. One Sandbox Per Rollout & Sound Reward Engineering

### 4.1 Sandbox Isolation Tiers
Agentic coding and tool rollouts mutate filesystems, spawn child processes, and run untrusted generated code:
- **Short/Medium Horizon (`<= 32K` tokens, `1–15` turns):** Ephemeral **one-container / microVM-per-rollout** (`SandboxPool` / Firecracker / rootless container with read-only base image + overlayfs, network disabled, CPU/RAM/PID cgroups, destroyed immediately upon episode completion).
- **Long-Horizon Agentic RL (`64K–1M` tokens, multi-stage repo tasks):** **Snapshot/fork-capable microVMs** (`AgentENV` pattern) so environment filesystem + process state checkpoints alongside the model's hybrid KV/GDN/PLE prefix state — enabling mid-trajectory branching (`DEEP-GRPO` pivot resampling) and preemption recovery without re-running 20 minutes of earlier shell commands.
- **Process-boundary fault isolation:** Never run third-party harness or sandbox code inside the trainer process! An uncaught exception on one distributed worker leaves sibling TPU/GPU ranks deadlocked at the next collective barrier. Failed sandboxes return a typed value `(ok = false, reward = unscorable)`.

### 4.2 Three Hard-Won Agentic Reward Rules

1. **Dead sandboxes and unrun verifiers return `unscorable` (`None`), NEVER `0.0`:** Scoring a container OOM, network blip, or proxy timeout as `reward = 0.0` punishes valid reasoning trajectories with false negative advantages. Drop `unscorable` rollouts cleanly before group normalization.
2. **Never grant ungated partial credit for "submitting" or "compiling":** Adding `+0.2` for calling `submit()` regardless of correctness caused real coding-agent RL runs to collapse from `74.0%` to `17.8%` held-out accuracy as the policy learned to submit immediately on turn 1 while mean training reward climbed!
3. **Break `all-correct` zero-variance groups with a Correctness-Gated Tool-Efficiency Bonus:**
   - Under pure binary `0/1` correctness, `35–58%` of agentic GRPO steps can yield zero gradient on solved tasks while average tool calls per rollout creep `2–3×` higher (`13 -> 41`) because nothing rewards stopping once the answer is verified.
   - Use a small **strictly correctness-gated** efficiency bonus:
     $$r(\tau) = \begin{cases} \texttt{unscorable} & \text{if sandbox/verifier failed}, \\ 0.0 & \text{if verifier failed task}, \\ 1.0 + b_{\max} \cdot \max\!\big(0,\; 1 - \frac{n_{\text{tools}} - 1}{N_{\text{cap}}}\big) & \text{if verifier passed task } (b_{\max} \le 0.10). \end{cases}$$
   - Wrong answers still earn **exact `0.0`** (so giving up early never pays), while `100%`-correct groups (`~18–23%` of retained groups in practice!) gain clean internal advantage contrast favoring concise, decisive tool use (`~30%` fewer tool calls and proportionally smaller prompt-history prefill tokens).
4. **Enforce Train == Eval Output Token Caps:** Training with a `16,384`-token per-turn ceiling while deploying/evaluating with `4,096` causes late-stage accuracy collapse as the policy learns verbose explanations that get truncated before emitting the final tool call or answer.

---

## 5. Disaggregated Async RL Architecture (Lessons from 16 Libraries)

Autoregressive multi-turn generation (`G = 8..16` rollouts × `8K–64K` tokens + sandbox tool execution) dominates `70–90%` of synchronous RL wall-clock time, leaving training TPUs/GPUs idle behind the single slowest straggler trajectory in every group.

Drawing directly from the 7-axis survey of 16 open async RL systems (`verl`, `SLIME`, `MILES`, `PRIME-RL`, `AReaL`, `PipelineRL`, `SkyRL`, `NeMo-RL`, `Tunix`, `TRL AsyncGRPO`), Psionic's Cloud TPU post-training stack adopts a **lightweight, disaggregated, MoE-aware async design**:

```text
  ┌────────────────────────────────────────────┐        MoE-LoRA Adapter Delta (~50–400 MB, ms!)
  │  TPU Rollout Pool (e.g., v6e-8 Spot)       │ ◄───────────────────────────────────────────────┐
  │   - Continuous batched MTP (K=2..4) decode │                                                 │
  │   - Mandatory FP32 GDN/PLE recurrent state │                                                 │
  │   - Full distribution (top_p=1, top_k=-1)  │                                                 │
  │   - Emits: token_ids, behavior_logprobs,   │                                                 │
  │     route_ids[T,40,8], per-token version   │                                                 │
  └─────────────────────┬──────────────────────┘                                                 │
                        │  Async Sandbox Pool (Harbor / Coax check+test+mutate, 1 box/rollout)   │
                        ▼                                                                        │
         ┌─────────────────────────────────────────────────────────────────┐                     │
         │  Bounded Trajectory Queue (tagged with per-token model_version) │                     │
         │   - Drops unscorable / broken captures                          │                     │
         │   - Dynamic Sampling: skips var(r) == 0 groups                  │                     │
         │   - Staleness gate: max_version_lag <= K (e.g., K = 2..4 steps) │                     │
         └──────────────────────────────┬──────────────────────────────────┘                     │
                                        ▼                                                        │
  ┌──────────────────────────────────────────────────────────────────────────────────────────────┴┐
  │  TPU Trainer Pool (e.g., v6e-16 / v6e-32 / v5p-32 Spot, FSDP × EP)                            │
  │   - Pluggable Scorer Interface: Outcome Verifier OR Teacher Prefill (Async On-Policy GKD/MOPD)│
  │   - Enforces Keep Routing (replays rollout route_ids) + Keep Sampling Mask / top_p == 1.0     │
  │   - Computes GSPO / DAPO / CISPO + TIS + OPSM + Schulman k3 KL (free s=0 LoRA ref!)           │
  │   - Steps FP32 Master Weights (AdamW / Muon) -> increments model_version                      │
  └───────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Seven Concrete Architectural Decisions for Psionic Async RL & Distillation

1. **Zero Heavyweight Actor Framework Dependency (Axis 1):** Avoid pulling in Ray or complex Python actor clusters. Mirroring TRL Async, `PRIME-RL`, and Google's TPU-native `Tunix`, a single lightweight Coax/C11 coordinator manages bounded ring queues, HTTP/IPC sandbox workers, and PJRT device meshes.
2. **Bounded Queue with *Per-Token* `model_version` Provenance (Axis 2 & 4):**
   - **Why batch-level staleness tracking fails under dynamic/asymmetric filtering (`GRPO-RoC` / `DAPO`):** Easy prompts solve quickly and survive filtering, while hard prompts retry or get filtered out — so a single "fresh" training batch accumulates surviving trajectories spanning many different policy versions!
   - Tagging **every token** with the exact integer `model_version` that sampled it enables exact per-token staleness drop (`version_cur - token.model_version > max_lag`, typically `max_lag = 2..4`), **Truncated Importance Sampling (`TIS`)**, and **Off-Policy Sequence Masking (`OPSM` — masking stale off-policy tokens when $\hat{A}_i < 0$)**.
3. **Adapter-Only Weight Sync Eliminates the MoE `EP -> TP` Sync Bottleneck (Axis 3, 6 & 7):**
   - Full-weight MoE RL on `Qwen4-35B-A3B` requires gathering all `256` experts across `EP` ranks (`~70 GB` BF16!) on every step before updating rollout workers.
   - With **per-expert `MoE-LoRA`** (and **`canonical_lora`** — splitting merged `wq = [q | gate]` and `attn_qkv_gate` adapters into independent `Q`, `K`, `V`, and `gate` low-rank projections for stability!), only **`50–400 MB` of adapter deltas** cross to the rollout pool — turning weight sync into a sub-second atomic swap between forward steps!
4. **Prefix-Resume Partial Rollouts for Multi-Turn Episodes (Axis 5):**
   - When a new `model_version` adapter lands mid-episode while a sandbox is running `coax mutate`, do **not** abort 5 minutes of completed work! Save the hybrid 5-subsystem prefix (`qwen4_prefix_save`) and continue Turn $k+1$ under the new adapter; Turn $1..k$ tokens carry `model_version = v` (with their recorded $\log \pi_v$), and Turn $k+1..$ tokens carry `model_version = v+1`!
5. **DeepSeek-V3.2's Two Training-Inference Mismatch Fixes (§5.4):**
   - **Fix 1 — `Keep Routing` (MoE Routing Replay):** Rollout engine records and returns `route_ids[T, 40, 8]` alongside `token_ids` and `logprobs`; trainer enforces those exact active expert paths in forward/backward so rounding differences never flip active parameter subspaces!
   - **Fix 2 — Uncensored Sampling (`top_p = 1.0, top_k = -1`) or `Keep Sampling Mask`:** Truncating logits with `top_p < 1.0` or `top_k > 0` during rollout while leaving full `248,320` vocabulary unmasked in training violates the importance-sampling support identity (degrading step-0 ratios from `0.999+` to `0.985` and accelerating entropy collapse). Default strictly to **`top_p = 1.0, top_k = -1`** during RL rollouts; if vocabulary truncation is ever enabled, record the per-token truncation threshold and apply `Keep Sampling Mask` inside the trainer's log-softmax!
6. **Unified Async Pipeline for RLVR, Process Rewards & On-Policy Distillation (§5.2 & §5.5):**
   - Make the **Scoring Stage** a clean pluggable interface between the Rollout Queue and the Trainer:
     - *Outcome RLVR:* Scorer = sandboxed verifier (`coax check/test/mutate`, Harbor test script).
     - *Process / Hybrid Critic:* Scorer = pipelined PRM / verifier-anchored generative rubric judge (`Kimi K2` / `GLM-5` style) on a dedicated scorer slice so critic forward passes never stall the trainer.
     - *Async On-Policy Distillation (`GKD` / `MOPD` / Self-Distillation):* Scorer = parallel teacher prefill pass returning sparse top-K per-token logprobs!
7. **Compare vs. Google `Tunix` / `qwix` on Cloud TPUs:**
   - Google's open-source JAX/XLA async RL library (`google/tunix` + `qwix` LoRA/QLoRA) validates 2D XLA mesh training + adapter-only sync on TPUs, **but** as of 2026 lacks native **Expert Parallelism (`EP`)**, **MoE `Keep Routing`**, **partial rollout resume**, and native hybrid `qwen4exp` (`HC + GDN + QSA + 20B PLE + MTP`) support — all of which Psionic's Coax → StableHLO/Mosaic stack owns directly.
