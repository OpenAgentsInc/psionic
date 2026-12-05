# OpenAgents Desktop Coding Agent Plan (`OpenCode` SDK + `psionic-qwen4-serve`)

Concrete end-to-end engineering specification for upgrading, benchmarking, generating data for, and post-training **`Qwen4-35B-A3B` (`qwen4exp`, Apache-2.0)** to power the built-in coding agent inside **OpenAgents Desktop** (Effect Desktop + **OpenCode SDK** over **`psionic-qwen4-serve`**).

> **GitHub Tracking Roadmap (`OpenAgentsInc/psionic`):**
> - **Master Epic:** [#1186](https://github.com/OpenAgentsInc/psionic/issues/1186) (`[Qwen4 Post-Train] Master Roadmap`)
> - **Phases:** [#1181](https://github.com/OpenAgentsInc/psionic/issues/1181) (`P0A` Teacher Bake-Off & Eval Harness) · [#1182](https://github.com/OpenAgentsInc/psionic/issues/1182) (`P0B` `psionic-qwen4-serve` OpenCode Loop Upgrades) · [#1183](https://github.com/OpenAgentsInc/psionic/issues/1183) (`P1` 4-Stream Execution-Verified Data Factory) · [#1184](https://github.com/OpenAgentsInc/psionic/issues/1184) (`P2` Zero-Python Cloud TPU BF16 Trainer) · [#1185](https://github.com/OpenAgentsInc/psionic/issues/1185) (`P3` 3-Specialist `MOPD`, Stage 6 MTP Realignment, & Desktop Release Gate)
> - **Native `deepseek-ai/DeepSeek-V4.1-Flash-1017` (MIT) Teacher & TPU Stack:** [#1192](https://github.com/OpenAgentsInc/psionic/issues/1192) ([#1187 `DS1`](https://github.com/OpenAgentsInc/psionic/issues/1187) · [#1188 `DS2`](https://github.com/OpenAgentsInc/psionic/issues/1188) · [#1189 `DS3`](https://github.com/OpenAgentsInc/psionic/issues/1189) · [#1190 `DS4`](https://github.com/OpenAgentsInc/psionic/issues/1190) · [#1191 `DS5`](https://github.com/OpenAgentsInc/psionic/issues/1191); see [`../targets/deepseek.md`](../targets/deepseek.md))

---

## 1. System Boundary: What OpenAgents Desktop Actually Runs

OpenAgents Desktop's coding agent does **not** use the legacy Inkling-specific `Inky` loop; it runs the **Effect-based OpenAgents Desktop** driving the **OpenCode SDK (`@opencode-ai/sdk` / OpenCode harness)** against **`psionic-qwen4-serve`** ([`psionic/platform/qwen4-serve.c`](../../platform/qwen4-serve.c)) over local OpenAI-compatible HTTP/SSE (`/v1/chat/completions` and `/v1/responses`).

```text
  OpenAgents Desktop (Effect TS app)
        │  @opencode-ai/sdk (main coding session + title/compaction/subagent calls)
        ▼  HTTP/SSE (/v1/chat/completions, /health, : oa-status prefill progress)
  psionic-qwen4-serve (psionic/platform/qwen4-serve.c)
        │  - Segment chat encoder (qwen4/chat-encode.coax, allow_special isolation)
        │  - Streaming <think> + XML <tool_call> -> OpenAI tool_calls (qwen4/tool-parse.coax)
        │  - 5-subsystem prefix cache (QSA KV, kpool indexer, 30 FP32 GDN, PLE conv, MTP)
        │  - Lossless blk.40 NextN MTP speculative decoding (K=2..4)
        ▼
  qwen4-metal.c (Apple Silicon Metal 4)  /  qwen4-cuda.c (Linux & Windows .ptxb CUDA)
```

**Why this stack is a major strategic advantage for post-training:**
1. **`OpenCode` is already a first-class validated harness in `Harbor` and `OpenEnv`** ([`agentic-harnesses-and-scale.md`](agentic-harnesses-and-scale.md)), meaning we can benchmark on **Terminal-Bench 2.0** and **SWE-bench Verified** and run Cloud TPU multi-turn RLVR inside *the exact same OpenCode harness* our Desktop users run!
2. **We own `psionic-qwen4-serve` end-to-end in C11 + Coax**, so we can add multi-slot prefix caching for OpenCode's background calls, instant abort-on-disconnect, adaptive `reasoning_effort`, runtime `MoE-LoRA` hot-loading, and native bit-exact RL `TrainingTrace` capture directly inside the server.

---

## 2. Phase 0: General Runtime & Harness Upgrades *Before* Touching Weights

Changing harness/server mechanics moves coding benchmark scores by **10–15 points** before a single gradient step runs. Inspection of [`psionic/platform/qwen4-serve.c`](../../platform/qwen4-serve.c) against OpenCode SDK's runtime behavior identifies **six concrete Phase 0 upgrades**:

| # | Upgrade in `psionic-qwen4-serve` / Desktop | Root Cause in Current `qwen4-serve.c` | Impact on Desktop UX & Terminal-Bench |
| --- | --- | --- | --- |
| **0.1** | **Immediate Client-Disconnect / Abort Cancellation** | `handle_inference` (`qwen4-serve.c:1185`) holds `sv->mu` across `while (n_gen < max_tok)` with `SIGPIPE` ignored and `emit_*_sse_delta` unchecked. When Effect Desktop / OpenCode aborts (`Stop` / timeout), the GPU stays locked generating up to `max_tok`. | Check socket write errors + non-blocking `recv(..., MSG_PEEK)` / `poll(POLLHUP)` every prefill chunk and MTP step; break cleanly, save the already-stepped prefix via `qwen4_prefix_save`, and release `sv->mu` in `< 25 ms`. |
| **0.2** | **4-Slot LRU Prefix Cache (Preventing OpenCode Side-Call Thrash)** | OpenCode SDK interleaves the main multi-turn coding loop with short auxiliary requests (session title generation, context compaction summaries, sub-agents). A single-slot `qwen4_prefix_save` gets overwritten by a 100-token title request, forcing a full `20K+` token re-prefill on the next coding turn! | Upgrade `qwen4_prefix_save`/`restore` in `qwen4-metal.c` and `qwen4-cuda.c` to a **4-slot longest-prefix-match LRU ring** (`~263 MiB/slot` at `8K` ctx — `< 1.1 GiB` total!). Keeps `95%+` prefix cache hits across real OpenCode sessions. |
| **0.3** | **Adaptive `reasoning_effort` Routing (`off` / `low` / `high`)** | Upstream `Qwen4` defaults to `reasoning_effort = "high"`, burning `1,500–4,000` `<think>` tokens even on title generation, compaction, or trivial `glob`/`read` turns. | Support `reasoning_effort: "auto"` + Desktop/OpenCode per-call overrides: `"off"` on title/summary helpers, `"low"` on routine file discovery/edits, and `"high"` after non-zero test/build exit codes or architectural planning. Cuts median turn latency `2–4×`. |
| **0.4** | **`tool_choice` Enforcement & Empty-Tools Sanitization** | OpenCode SDK passes `tool_choice` (`"auto"`, `"none"`, `"required"`, or named function) and occasionally `tools: []` on summary turns. | Enforce `tool_choice` cleanly in `chat-encode` / constrained prefix (`<tool_call>\n<function=...>` when required; suppress `<tool_call>` when `"none"`) and strip empty `tools: []` before prompt rendering. |
| **0.5** | **Built-in `TrainingTrace` Capture Flag (`--capture-jsonl` / `psionic_capture`)** | External black-box proxies risk retokenization mismatches (`Token Drift`). | Add opt-in exact capture directly in `qwen4-serve.c` (and TPU rollout servers): emit `prompt_token_ids`, `completion_token_ids`, `behavior_logprobs`, and `moe_route_ids` per turn so OpenCode runs produce ready-to-train `TrainingTrace` DAGs natively. |
| **0.6** | **Runtime `MoE-LoRA` Adapter Hot-Load (`--lora <path>`)** | Shipping every fine-tune as a full `25–36 GB` GGUF forces multi-gigabyte Desktop downloads per iteration. | Support unmerged `canonical_lora` + `MoE-LoRA` sidecar files (`~150–400 MB`) in `qwen4-metal.c` and `qwen4-cuda.c` alongside merged `imatrix`-calibrated GGUFs for major milestones. |

### Target Shipped Model & Quantization Tiers in OpenAgents Desktop

| Desktop Hardware Tier | Shipped Base Artifact (`Qwen4-35B-A3B`, Apache-2.0) | GPU / Unified Memory | Host Lazy `mmap` PLE | Delivery Mode |
| --- | --- | --- | --- | --- |
| **16 GB VRAM GPU / 24 GB Mac** | `Qwen4-35B-A3B-UD-IQ2_XS` (`imatrix`-calibrated on OpenCode coding traces) + `blk.40` MTP | `~14.7 GiB` (`32K` ctx) | `11.52 GB` (`IQ4_NL`, `0 MB` VRAM) | Base downloaded once + `~200 MB` hot-loaded LoRA (or merged GGUF on major releases) |
| **32 GB+ Mac / 24 GB+ GPU** *(Default)* | `Qwen4-35B-A3B-Q4_K_M` + `blk.40` MTP (`Q4_K_M`) | `~23.2 GiB` (`32K–64K` ctx) | `14.08 GB` (`Q5_0`, `0 MB` VRAM) | Base downloaded once + `~200 MB` hot-loaded LoRA (or merged GGUF on major releases) |
| **64 GB+ Mac / Workstation** *(Pro)* | `Qwen4-35B-A3B-Q6_K` or `Q8_0` + `blk.40` MTP | `~30–40 GiB` (`64K–128K` ctx) | `14.08 GB` (`Q5_0`, `0 MB` VRAM) | Near-BF16 reference fidelity at `45–60+ tok/s` |

---

## 3. Benchmarking & Promotion Architecture

Every Phase 0 server/harness change and every TPU post-training checkpoint is gated on a **two-tier benchmark suite** before shipping to Desktop:

1. **Tier 1 — Public Standardized Agentic Coding Suites (via [`Harbor`](https://harborframework.com/) + `OpenCode`):**
   - **Terminal-Bench 2.0** (`--harness opencode` pointed directly at `psionic-qwen4-serve` / TPU serving endpoint): containerized build, debugging, git, shell, CLI, and system repair tasks with deterministic test scripts.
   - **SWE-bench Verified** (`--harness opencode`) + **Multi-Harness Generalization Check** (`--harness mini-swe-agent` and `--harness codex` on a 100-task stratified subset to verify our fine-tunes do not suffer single-harness format lock-in).
2. **Tier 2 — OpenAgents Desktop Native Suite (`oa-desktop-bench`, Three-Digest Pinned per [Ch 239](../../../books/psionic/ch239-a-suite-is-three-digests.md)):**
   - Drives the exact **Effect Desktop + OpenCode SDK** loop against **`psionic-qwen4-serve` running the shipped `Q4_K_M` and `UD-IQ2_XS` GGUFs** (so quantization degradation and MTP acceptance drops are caught before release!).
   - Covers TypeScript / Effect, Rust, Python, C11, and **Coax (`#authority` + zero-survivor mutation)** tasks.
   - **Five tracked promotion metrics:**
     1. `pass@1` (must beat baseline beyond [Ch 240](../../../books/psionic/ch240-how-far-a-metric-moves-by-itself.md)'s bootstrap noise floor under [Ch 241](../../../books/psionic/ch241-gates-that-can-say-unverifiable.md)'s gate),
     2. **Tool calls & tokens per mutually-solved task** (target: `-25%` to `-35%` redundant calls),
     3. **End-to-end wall-clock seconds per task** on reference M-series Mac & RTX 4080,
     4. **Prefix-cache hit ratio** (`cached_tokens / prompt_tokens`, target `>= 92%`),
     5. **MTP speculative acceptance** (`avgAccept` at `draft_k = 2`, target `>= 70%` after Stage 6 realignment).
3. **Phase `P0A` ([#1181](https://github.com/OpenAgentsInc/psionic/issues/1181)) — `oa-shootout-v1` Three-Way Clean-License Teacher Bake-Off (`30–50` Tasks):**
   - Before spending Cloud TPU training budget, evaluate head-to-head inside identical OpenCode sandboxes (`0` `ExposureLedger` overlap with held-out suites):
     1. **`Qwen/Qwen4-35B-A3B` (Apache-2.0)** via `psionic-qwen4-serve` (`@high` / `xhigh` + privileged git-diff hint oracle),
     2. **`Amazon-FMR/Ergo` 1.1T (`Ergo + DSpark`)** via `ergo-tpu-serve` ([#1163](https://github.com/OpenAgentsInc/psionic/issues/1163)) on Spot Cloud TPU, and
     3. **`deepseek-ai/DeepSeek-V4.1-Flash-1017` (`08c8657f02291e11b6f6b63e0e16014f8e748518`, MIT License)** executed natively via Psionic's zero-Python Coax → StableHLO → `libtpu.so` engine & `psionic-deepseek-tpu-serve` ([#1192](https://github.com/OpenAgentsInc/psionic/issues/1192): [#1187 `DS1`](https://github.com/OpenAgentsInc/psionic/issues/1187)–[#1190 `DS4`](https://github.com/OpenAgentsInc/psionic/issues/1190)), keeping the `202.8 GB` layers `[1, 14]` 4-gram Engram tables in zero-HBM host RAM `mmap` so the `510.3 GB` checkpoint runs in `~307.5 GB` TPU HBM on Spot `v6e-16` (`~$8.8/hr`), `v6e-32` (`~$17.6/hr`), or single-host `v5p-8` (`~$8/hr`).

---

## 4. Terms of Service Audit on Gemini & Clean Apache-2.0 Data Policy

Before designing the synthetic data and RL judge pipeline, we audited both governing Google agreements verbatim (as of 2026-12-04):

1. **[Gemini API Additional Terms of Service (`ai.google.dev/gemini-api/terms`)](https://ai.google.dev/gemini-api/terms) — *Use Restrictions*:**
   > *"You may not use the Services to develop models that compete with the Services (e.g., Gemini API or Google AI Studio). You also may not attempt to reverse engineer, extract or replicate any component of the Services, including the underlying data or models (e.g., parameter weights)."*
2. **[Google Cloud Service Specific Terms (`cloud.google.com/terms/service-terms`)](https://cloud.google.com/terms/service-terms) — *Section 17 (Use Restrictions for AI/ML Services)* (governs GCP project `openagentsgemini`):**
   > - **§17.a (Competitive Use):** *"Customer will not, and will not allow End Users to use an AI/ML Service or Generated Output to develop a similar or competing product or service. **Google may immediately suspend or terminate Customer's use of any AI/ML Service based on any suspected violation of the preceding sentence.** This restriction does not apply to Gemini Enterprise Agent Platform (formerly Vertex AI Platform) so long as Customer does not use a Google Pre-Trained Model."*
   > - **§17.b (Model Restrictions):** *"Customer will not, and will not allow End Users to, **use output from an AI/ML Service (including Generated Output) to: (i) substitute, replace, or circumvent the use of a Google Model, directly or indirectly, or (ii) create or improve models similar to a Google Model.**"*

### Binding Operational Rule for `openagentsgemini`

- **Direct Prohibition Found — Do NOT use Gemini API / Vertex Gemini `Generated Output` (synthetic traces, rewritten `<think>` chains, RL judge scores, or Gemini-generated tasks/tests) to train, distill, or RL-score `Qwen4-35B-A3B`.** Beyond tainting Apache-2.0 weight redistribution, §17.a carries immediate GCP account/service suspension risk for `openagentsgemini`!
- **Explicit GCP Carve-Out That Protects Our Cloud TPU Stack:** Under §17.a, training open-weight models on **Google Cloud TPUs (`v6e`, `v5p`, `v7x`) and GCE VMs** is **100% permitted** *"so long as Customer does not use a Google Pre-Trained Model"*. Furthermore, GCP's definition of *"Google Pre-Trained Model"* explicitly **excludes** models *"released as an open model under an open source or other license"* (so permissive open weights such as Apache-2.0 `Qwen4-35B-A3B`, `Gemma 4`, **MIT `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`08c8657f`)**, `GLM-5`, and `Olmicro` are completely unrestricted!).

---

## 5. The Four-Stream Execution-Verified Data Factory (100% Apache-2.0 Clean)

Instead of cross-model distillation from proprietary APIs (which also causes `<think>` distribution mismatch and entropy collapse), Psionic generates all SFT, self-distillation, and RLVR data through **four execution-verified streams** ([#1183 `P1`](https://github.com/OpenAgentsInc/psionic/issues/1183), pairing `Qwen4 @ xhigh` privileged self-distillation with verified multi-turn rollouts & `--dump-top-logprobs 128` sparse teacher logits from the [#1181 `P0A`](https://github.com/OpenAgentsInc/psionic/issues/1181) winner — `Amazon-FMR/Ergo 1.1T` and/or native MIT `deepseek-ai/DeepSeek-V4.1-Flash-1017` via `psionic-deepseek-tpu-serve`, [#1190 `DS4`](https://github.com/OpenAgentsInc/psionic/issues/1190)):

```text
  Real Git Commits / PRs (OpenAgents, Psionic, Coax, Effect/TS, Rust, Python, C11)
  + Opt-In Scrubbed Desktop OpenCode Traces (PII/secret/BIP-39 redacted, exposure-filtered)
        │
        ▼  [Stream 1: Repo2Task Container Extractor]
  Harbor-Format Executable Tasks: (pre-fix repo image + user prompt + deterministic test script)
        │  Enforces Ch 281 admit_checker(empty=0, gold_commit=1, near_miss=0)
        │  Enforces Ch 247 exposure_ledger (0 overlap with Terminal-Bench / SWE-bench / oa-bench!)
        ├───────────────────────────────────────────────────────────┐
        ▼                                                           ▼
  [Stream 2: Privileged Self-Distillation (Qwen4 @ xhigh)]    [Stream 4: Live Multi-Turn TPU RLVR]
  - Teacher = Qwen4-35B-A3B (xhigh) inside OpenCode             - Student = Qwen4-35B-A3B (MoE-LoRA)
    GIVEN ground-truth git diff / root-cause hint               - Runs OpenCode (+ rotated harnesses)
  - Keep ONLY rollouts passing container tests cleanly            against co-zoned GCE CPU SandboxPool
  - Strip hint -> native-Qwen4 <think> + OpenCode SFT           - Graded by real tests + coax mutate
    & per-token Reverse-KL Privileged Self-Distillation!        - GSPO + Keep Routing + <=0.1 tool bonus
        │                                                           │
        ▼                                                           │
  [Stream 3: Mid-Trajectory Fault-Injection & Recovery]             │
  - Inject real OpenCode errors (oldString mismatch, TS/Effect      │
    type error, failing test, coax mutant survivor)                 │
  - Rejection-sample verified 2-turn Qwen4 recoveries ──────────────┘
```

### Why Stream 2 (Privileged-Context Self-Distillation on `Qwen4` Itself) Beats Foreign Teacher Rewriting
1. **Near-100% solve rate on hard real tasks:** Giving `Qwen4-35B-A3B` (`xhigh` effort) the actual git fix diff or post-mortem summary from our commit/trace as a *privileged system hint* lets it navigate the repository via real OpenCode tools (`glob`, `grep`, `read`, `edit`, `bash`), run the tests, and produce a clean verified trajectory even on hard multi-file Effect/TS or Coax changes!
2. **Zero `<think>` distribution shift:** Because `Qwen4-35B-A3B` itself generated every token of `<think>` and `<tool_call>`, stripping the privileged hint and training `Qwen4` (`low`/`high` effort) via SFT or per-token Reverse KL ([`guide.md` §7.1 Mode 3](guide.md)) internalizes expert repo navigation and Coax idioms **in Qwen 4's exact native latent space**!
3. **100% Apache-2.0 clean:** Every weight, prompt, repo snapshot, and generated token belongs to us or permissive open-source repositories.

### Co-Zoned GCE CPU Sandbox Pool (`openagentsgemini`)
- Cloud TPUs (`v6e-8` / `v6e-16`) execute `Qwen4` prefill/decode/backward; they do not run thousands of concurrent `npm test` / `cargo test` / `coax mutate` containers.
- Provision a **same-zone GCE Spot CPU pool (`c3d-standard-60` / `n2d-standard-64` VMs in the exact zone of the active TPU slice)** running rootless container sandboxes (`1` overlayfs container per rollout, network disabled, `4` GB RAM / `2` vCPU cgroup, torn down after every episode).
- **Cost & latency:** Same-zone GCE internal VPC gives `< 0.5 ms` RTT between the TPU rollout worker and the sandbox (zero GCP egress charges and `~10×` lower cost than external commercial sandbox APIs).

---

## 6. Post-Training Specialization Roadmap for `OpenAgents-Qwen4-35B-A3B`

Rather than running one monolithic sequential RL loop where Coax or shell tuning degrades TypeScript/Python skills, we train **three focused `MoE-LoRA` (`r_attn = 32, r_exp = 8`, `canonical_lora` split `Q/K/V/gate`) specialists** from the exact same `Qwen/Qwen4-35B-A3B` BF16 base and merge them via **`MOPD` (Multi-Teacher On-Policy Distillation)**:

1. **Specialist A — OpenCode Desktop Ergonomics & Effort Control (`v6e-8` Spot):**
   - **Data:** `5K–10K` Stream 2 (privileged self-distilled OpenCode trajectories across `off`/`low`/`high` effort) + Stream 3 (fault-injection & recovery traces) + `10%` general replay.
   - **Goal:** Zero malformed XML `<tool_call>` calls, instant recovery on failed `edit` matches, crisp `low`-effort conciseness on routine edits, and `-30%` fewer wasted shell/read turns.
2. **Specialist B — Terminal-Bench & Repo Engineering RLVR (`v6e-8` Rollout + `v6e-16` Trainer Spot):**
   - **Data:** Stream 1 + public permissive Harbor/repo tasks (`3K–8K` containerized CLI, build, git, debugging, and Effect/TS/Rust/Python tasks), rotating `OpenCode` (`70%`) with `Mini-SWE-Agent` / `Codex`-style scaffolds (`30%`) across GRPO groups to prevent single-harness brittle overfitting.
   - **Algorithm:** Disaggregated async **`GSPO` + `Keep Routing` (`route_ids[B, T, 40, 8]`) + `top_p = 1.0, top_k = -1` + `FP32` GDN state + correctness-gated tool-efficiency bonus (`<= 0.10`)**, checkpointed on held-out eval every `25` steps.
3. **Specialist C — Coax & Native GPU/Systems Specialist (`v6e-8` Rollout + `v6e-16` Trainer Spot):**
   - **Data:** Continued pretraining + Stream 2 privileged self-distillation on `OpenAgentsInc/coax` & `OpenAgentsInc/psionic`, followed by RLVR graded directly by `./coax/bin/coax check`, `coax test`, and zero-survivor `coax mutate` (`admit_checker(0, 1, 0)`).
4. **Unified Consolidation (`MOPD` + Continual Self-Distillation + Stage 6 `blk.40` MTP Alignment):**
   - Train one unified student (`MoE-LoRA` for fast `~200 MB` Desktop delivery, and `Regime B` full-trunk `35.9B` on `v6e-32`/`v5p-32` for major flagship releases) on on-policy OpenCode rollouts supervised token-by-token via Reverse KL by Specialists A, B, and C — plus the **original `Qwen4-35B-A3B` base checkpoint** on general chat/math/multimodal prompts so zero upstream capability is lost!
   - Run `1,000` steps of **Stage 6 Frozen-Trunk `blk.40` MTP Distillation** to lock in `>= 75%` `MTP K=2..3` draft acceptance.
   - Export `imatrix`-calibrated `Q4_K_M` and `UD-IQ2_XS` GGUFs (plus unmerged LoRA bundle) and gate promotion on **Terminal-Bench 2.0**, **SWE-bench Verified**, and **`oa-desktop-bench`**.
