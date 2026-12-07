# Post-Training in Psionic

Architecture, repository layout, book audit, mathematical reference, and Cloud TPU execution roadmap for post-training frontier open-weight models in **Psionic** — starting with **Qwen 4 (`qwen4exp`, `Qwen4-35B-A3B`)** on Google Cloud TPUs (`v6e` Trillium, `v5p`, and `v7x` Ironwood) using Psionic's zero-Python Coax → StableHLO → OpenXLA PJRT C stack.

---

## 1. Documents in This Directory

| Document | Scope |
| --- | --- |
| **[README.md](README.md)** *(this file)* | Audit of what *The Psionic Book* and `psionic/lib/` already implement for post-training, what is missing at 35B+ hybrid MoE scale, and the canonical repository layout carved out for post-training code, fixtures, platform hosts, and verification gates. |
| **[guide.md](guide.md)** | **The Complete Field Guide to Modern Post-Training:** end-to-end stage taxonomy (Midtraining/CPT → Cold-Start SFT → Preference/DPO → RLVR → Verifier-Anchored Judges → `GKD`/`MOPD`/Self-Distillation → MTP Realignment → Quantization & Promotion), data/masking/packing rules, `canonical_lora` & `MoE-LoRA`, AdamW vs. Muon, RPO/DPO/IPO/SimPO/KTO, GRPO/Dr.GRPO/DAPO/GSPO/CISPO + `Keep Routing` & `Keep Sampling Mask`, `<think>` effort control, calibration gates, and a 14-mode debugging playbook. |
| **[agentic-harnesses-and-scale.md](agentic-harnesses-and-scale.md)** | **Post-Training Agents, Harnesses, Sandboxes & Async RL at Scale:** 5-rung agentic curriculum (`Model` vs. `Scaffolding` vs. `Harness`), multi-harness rotation to prevent format/context/control-flow lock-in, wire-level black-box `CaptureProxy` + call-DAG `TrainingTrace` reconstruction across context compaction/sub-agents, 1-sandbox-per-rollout isolation, correctness-gated tool-efficiency rewards, and the 7-axis disaggregated async RL architecture (per-token `model_version`, `TIS+OPSM`, sub-ms `MoE-LoRA` sync, Prefix-Resume). |
| **[tpu-qwen4.md](tpu-qwen4.md)** | **Post-Training Qwen 4 (`qwen4exp`) on Cloud TPUs:** exact Apache-2.0 `Qwen4-35B-A3B` `56.8B`-parameter (`~35.05B` trunk + `20.48B` PLE + `0.86B` MTP + `0.45B` vision) memory & byte accounting, Safetensors ↔ PJRT ↔ GGUF v3 round-trip pipeline, `v6e`/`v5p`/`v7x` 90%-HBM slice sizing across LoRA / full-trunk / sparse-PLE regimes, `FSDP × EP` sharding for `256×256` MXUs, subsystem StableHLO/Mosaic VJPs, disaggregated TPU rollout + trainer async RLVR, `MOPD` consolidation, and Milestones M0–M5. |
| **[desktop-coding-agent-plan.md](desktop-coding-agent-plan.md)** | **OpenAgents Desktop Coding Agent Plan (`OpenCode` SDK + `psionic-qwen4-serve`):** Phase 0 server/harness upgrades (abort-on-disconnect, 4-slot LRU prefix cache, adaptive `reasoning_effort`, `tool_choice`, built-in `TrainingTrace` capture, runtime `MoE-LoRA` hot-load), **Terminal-Bench 2.0** + `oa-desktop-bench` promotion gates, verbatim Gemini API / GCP §17.a–b ToS audit, the 4-stream Apache-2.0 data factory (privileged self-distillation on `Qwen4 @ xhigh`), co-zoned GCE CPU sandbox pool, and 3-specialist `MOPD` roadmap. |
| **[shootout-results.md](shootout-results.md)** | **3-Way Clean-License Teacher & Baseline Shootout (`#1181` `P0A`):** Live `oa_shootout_v1` evaluation across local `Qwen4-35B-A3B` (`Q4_K_M` + MTP), Spot TPU `Amazon-FMR/Ergo 1.1T + DSpark`, and Spot TPU MIT `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`#1194` `IR2`). |
| **[terminal-bench-baseline.md](terminal-bench-baseline.md)** | **Harbor + OpenCode `Terminal-Bench 2.0` Baseline (`#1181` / `#1185`):** Containerized Docker + Harbor `0.27.0` + OpenCode `1.x` evaluation (`5 / 10` = `50.0%` `pass@1`, `93.59%` prefix-cache hit, `128 / 128` ATIF ↔ `TrainingTrace` parity). |
| **[desktop-bench-baseline.md](desktop-bench-baseline.md)** | **Three-Digest `oa-desktop-bench` (`250` Tasks) Baseline Receipt (`#1181` `P0A`):** Native Coax `oa-desktop-bench.coax` (`cases_sha256`, `scorer_sha256`, `policy_sha256`) live baseline across Apple M5 Max (`Q4_K_M` + MTP `K=2`) and RTX 4080 (`UD-IQ2_XS` + MTP `K=4`). |
| **[pilot-v1-audit-and-sandbox-receipt.md](pilot-v1-audit-and-sandbox-receipt.md)** | **`#1183` (`P1`) Trajectory Factory, Concurrent Sandbox Pool, & `pilot-v1` `#authority` Audit:** `2,058`-mutant `0`-survivor receipts, 32-worker Linux rootless `overlayfs` (`0.395 ms` max reset) & macOS APFS `clonefile` (`16.37 ms` max reset) stress runs, and 5-suite `ExposureLedger` + Ch 136 audit of `pilot-v1`. |
| **[tpu-moe-lora-run-v1.md](tpu-moe-lora-run-v1.md)** | **Live Spot Cloud TPU `v6e-8` `Qwen4-35B-A3B` `MoE-LoRA` Training Receipt (`v1`):** hardware & `#authority` HBM admission (`13.19 GiB` live vs `12.87 GiB` planned, `0 B` PLE HBM, `0 B` HBM leak), `310x` `.pjrt` cache-hit speedup, Stage-1 `SFT` + Stage-2 `GSPO` (`Keep Routing` + overlong-`<think>` shaping) curves on `pilot-v1`, and BF16 GGUF v3 `--lora` export (`1.37 GiB`, SHA-256 `1ef41ad2...bd71`). |
| **[ir6-escalation-and-projection-receipt.md](ir6-escalation-and-projection-receipt.md)** | **`#1198` (`IR6`) Cache-Conscious Routing, Two-Stage Escalation, & Cross-State Projection Receipt:** `#authority` `cpu-f64-session-route-v2` (`route.coax`), `agent-escalate.coax`, `cross-state-proj.coax` (`0` surviving mutants across all `3`), live Apple M5 Max Metal 4 `oa_shootout_v1` escalation (`11 / 12` = `91.7%` `pass@1`, `97.53%` local prefix-cache hit, `0.00%` Pylon spend), and `4K / 16K / 32K` `Qwen3.5-0.8B` -> `Qwen4-35B-A3B` projection probe. |
| **[p3-mopd-quarantine-receipt.md](p3-mopd-quarantine-receipt.md)** | **`#1185` (`P3`) `distill.coax` (`0` Survivors), 2D `--lora` / `imatrix` Export, & Trillium `v6e-8` 3-Specialist Receipt:** `347`-mutant `0`-survivor `#authority` `distill.coax`, 2D fused GGUF `--lora` + `imatrix` exporter, whole-program `v6e-8` `SFT`/`GSPO`/`MTP-Stage6` fixes, and live `109.7k tok/s` 3-specialist TPU receipts. |

Related target & runtime specifications:
- **[Qwen 4 (`qwen4exp`) Target Survey & Runtime Status](../targets/qwen4.md)** — `psionic/lib/qwen4/` `#authority` specs and `psionic-qwen4-{serve,cli}` Metal 4 / CUDA inference runtimes.
- **[DeepSeek-V4.1-Flash-1017 (`08c8657f`, MIT) Target & Native TPU/GPU Roadmap](../targets/deepseek.md)** — `psionic/lib/deepseek/` (`59` `.coax` / `41` `#authority` files), zero-HBM host-`mmap` layers `[1, 14]` Engram (`510.3 GB` → `~307.5 GB` TPU HBM on Spot `v6e-16` / `v6e-32` / `v5p-8`), whole-program Cloud TPU `DS1`–`DS4` (`psionic-deepseek-tpu-serve`), and Metal 4 / CUDA `Maya-S` `DS5` (**[#1192](https://github.com/OpenAgentsInc/psionic/issues/1192)**).
- **[Psionic Cloud TPU Backend & Ergo 1.1T Spec](../targets/tpu.md)** — `psionic/lib/tpu/` `#authority` admission, StableHLO emitter, `dlopen("libtpu.so")` PJRT C11 host, and live `openagentsgemini` TPU quotas & spend guards (**[#1163](https://github.com/OpenAgentsInc/psionic/issues/1163)**).
- **[Measure, Then Improve](../self-improvement.md)** & **[Decisions in Production](../decisions.md)** — digested evaluation suites, noise floors, three-way promotion gates, exposure ledgers, and probability calibration.

### Active GitHub Tracking Epics (`OpenAgentsInc/psionic`)

- **[#1186](https://github.com/OpenAgentsInc/psionic/issues/1186) — `[Qwen4 Post-Train] Master Roadmap`:** End-to-end `OpenAgents-Qwen4-35B-A3B` coding agent post-training:
  - **[#1181 (`P0A`)](https://github.com/OpenAgentsInc/psionic/issues/1181):** Teacher & baseline quality bake-off (`Qwen4-35B-A3B` vs `Ergo 1.1T` TPU vs MIT `deepseek-ai/DeepSeek-V4.1-Flash-1017` native TPU) + `Harbor` OpenCode Terminal-Bench 2.0 & `oa-desktop-bench` (`250` tasks).
  - **[#1182 (`P0B`)](https://github.com/OpenAgentsInc/psionic/issues/1182):** `psionic-qwen4-serve` OpenCode loop upgrades (`< 50 ms` abort-on-disconnect, 4-slot LRU prefix cache, adaptive `reasoning_effort`, `tool_choice`, & `--capture-jsonl` `ATIF` `TrainingTrace`).
  - **[#1183 (`P1`)](https://github.com/OpenAgentsInc/psionic/issues/1183):** Execution-verified 4-stream coding trajectory factory (`Repo2Task`, `DeepSeek-V4.1-Flash-1017` / `Ergo` / `Qwen4 @ xhigh` privileged self-distill rollouts, fault-recovery injection, & Coax `#authority` filters).
  - **[#1184 (`P2`)](https://github.com/OpenAgentsInc/psionic/issues/1184):** Zero-Python Coax → StableHLO Cloud TPU BF16 Qwen4 trainer (Safetensors ↔ GGUF v3 bridge, 7-subsystem `#authority` VJPs, `FSDP × EP` `MoE-LoRA`, & disaggregated async `GSPO + Keep Routing`).
  - **[#1185 (`P3`)](https://github.com/OpenAgentsInc/psionic/issues/1185):** 3-specialist `MOPD` consolidation, Stage 6 `blk.40.nextn` MTP realignment, `imatrix` GGUF / `MoE-LoRA` export, & `Quarantine` Desktop release gate.
- **[#1192](https://github.com/OpenAgentsInc/psionic/issues/1192) — `[DeepSeek-V4.1] Master Roadmap`:** Full native `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`08c8657f`, MIT) support across Cloud TPU (**[#1187 `DS1`](https://github.com/OpenAgentsInc/psionic/issues/1187)**–**[#1190 `DS4`](https://github.com/OpenAgentsInc/psionic/issues/1190)**, including `--dump-top-logprobs 128` teacher serving & Pylon spend-guard) and Apple Silicon Metal 4 / NVIDIA CUDA (**[#1191 `DS5`](https://github.com/OpenAgentsInc/psionic/issues/1191)**).

---

## 2. Honest Audit: What Already Exists in *The Psionic Book* and `psionic/lib/`

Before building TPU-scale post-training, it is important to separate **principles and `#authority` contracts Psionic already owns** from **what is currently only a small CPU/single-GPU teaching stand-in**.

A full audit of [`books/psionic/`](../../../books/psionic/SUMMARY.md) and [`psionic/lib/`](../../lib/) shows four clusters of existing post-training work:

### 2.1 Part XII (`ch136`–`ch141`): Small-Model CPU Binary64 Post-Training Foundations

| Chapter | Existing `#authority` Code | What Is Already Proven | Current Scale & Missing Pieces |
| --- | --- | --- | --- |
| **[Ch 136: Supervised conversations and tools](../../../books/psionic/ch136-supervised-conversations-and-tools.md)** | [`lib/nanochat/sft.coax`](../../lib/nanochat/sft.coax) | Assistant/tool-call-only target masking (`target = -1` on user, `<\|assistant_start\|>`, and tool outputs), independent token-only mask re-derivation (`sf_check`), problem-key train/held-out split audit (`sf_audit`), base-digest-pinned checkpoint lineage (`sf_plan_id`), exact resume, and frozen base-skill drift gate (`SF_DRIFT_MAX`, catching catastrophic forgetting when equation `bpb` jumped `2.68 -> 18.56`). | `53,290`-param 2-layer CPU `f64` nanochat model, synthetic 2-digit calculator, 1 conversation per 64-token window (no sequence packing, no device execution). |
| **[Ch 137: Continued pretraining and task adaptation](../../../books/psionic/ch137-continued-pretraining-and-task-adaptation.md)** | [`lib/nanochat/continue.coax`](../../lib/nanochat/continue.coax) | Domain + rehearsal batch mixing (`domain` windows + `batch - domain` base rehearsal windows), unified cross-corpus paragraph leak audit (`ct_audit`), and separate reporting of domain gain vs. general prose forgetting. | `48,170`-param CPU `f64` model over `174 KB` of Coax prose/code. |
| **[Ch 138: Preferences and reward models](../../../books/psionic/ch138-preferences-and-reward-models.md)** | [`lib/nanochat/prefer.coax`](../../lib/nanochat/prefer.coax) | Pairwise prompt/difference/ground-truth admission (`pf_admit`), Bradley-Terry scalar reward model, reference-anchored DPO step, held-out pairwise accuracy with 95% confidence intervals, and explicit measurement of out-of-distribution RM failure on unseen error kinds. | `53,290`-param CPU `f64` model on synthetic calculator pairs; no length-bias/human-pair corpora, no RPO/IPO/SimPO/online DPO. |
| **[Ch 139: Learn from rollouts](../../../books/psionic/ch139-learn-from-rollouts.md)** | [`lib/nanochat/rollouts.coax`](../../lib/nanochat/rollouts.coax) | Multi-stream counter-RNG rollout sampling (`cr_bits(seed, turn)`), tool-execution loop inside rollouts with environment output masked out of policy targets, group-baseline REINFORCE + KL shaping against `pi_ref`, and refusal of stale-policy rollouts. | `53,290`-param CPU `f64` model, strictly synchronous `K`-sample REINFORCE (no PPO/DAPO/GSPO clipping, no distributed rollout workers). |
| **[Ch 140: Post-train a decision model](../../../books/psionic/ch140-post-train-a-decision-model.md)** | [`lib/post-train.coax`](../../lib/post-train.coax), [`lib/hybrid-lora.coax`](../../lib/hybrid-lora.coax) | Zero-initialized `B = 0` LoRA (`W + (alpha/r) BA`) guaranteeing bit-exact base passthrough at step 0, SHA-256 base-digest pinning (refusing hot-swap or serving on mismatched bases), cross-entropy + Brier calibration loss, and dual promotion through Ch 241's decision + probability gates (catching accuracy gains that inflate confident errors). | 25-weight 4-input CPU stand-in (`post-train.coax`) and 64-dim pooled 5-class router head (`hybrid-lora.coax`); no full-layer transformer/MoE/DeltaNet LoRA on accelerator hardware yet. |
| **[Ch 141: Distill Mammoth into Elephant](../../../books/psionic/ch141-distill-mammoth-into-elephant.md)** | [`examples/distill-mammoth.coax`](../../examples/distill-mammoth.coax) | GPU-recorded teacher/student probabilities pinned by model inventory digests, family-disjoint train/held-out split, KL distillation, and honest refusal to promote when held-out KL/Brier degrades. | 72-request binary probability distillation into the 4-input stand-in; no full-vocabulary sparse top-K logit or on-policy GKD student backward pass. |

### 2.2 PartXI, XXIV, XXVIII & XXIX: Optimizers, Evaluation Gates, Swarms & Olmicro RLVR

Psionic also owns critical building blocks outside Part XII that directly feed TPU post-training:
- **Optimizers (`ch124`):** [`lib/optim/adamw.coax`](../../lib/optim/adamw.coax) (decoupled decay before moment update, explicit `f64` master / `f32` compute copy, overflow skip/refuse) and [`lib/optim/muon.coax`](../../lib/optim/muon.coax) (Newton-Schulz orthogonalized matrix updates paired with AdamW for embeddings/norms/heads).
- **Evaluation, Verifiers & Anti-Contamination (`ch239`–`ch248`):**
  - [`ch239`](../../../books/psionic/ch239-a-suite-is-three-digests.md): Benchmark suite pinned as `(cases_sha256, scorer_sha256, policy_sha256)`.
  - [`ch240`](../../../books/psionic/ch240-how-far-a-metric-moves-by-itself.md) & [`ch241`](../../../books/psionic/ch241-gates-that-can-say-unverifiable.md): Noise-floor measurement and three-way gates (`passed` / `failed` / `unverifiable`) so random seed jitter is never promoted as model improvement.
  - [`ch242`](../../../books/psionic/ch242-environments-with-checkers.md): Deterministic verifier environments with soundness checks.
  - [`ch247`](../../../books/psionic/ch247-outcomes-become-training-rows.md) ([`lib/training-rows.coax`](../../lib/training-rows.coax)): Monotonic time-cut splits (`train < calibration < development < heldout`), group-level non-crossing invariants, and a shared cross-artifact **exposure ledger**.
- **Decentralized Windowed Training (`ch272`–`ch274`):** [`lib/peer/training-window.coax`](../../lib/peer/training-window.coax) (DiLoCo / Local-SGD lease windows, PII/quarantine/exposure shard admission), Byzantine verification, and Quarantine Optimizer lineage rollback.
- **Hybrid Differentiation & Zero-SFT GRPO RLVR (`ch277`, `ch279`, `ch281`):**
  - [`lib/olmicro-bwd.coax`](../../lib/olmicro-bwd.coax): Reverse-mode differentiation for Gated DeltaNet (`allow_neg_eigval`, 64-token chunk-boundary state checkpointing, L2-norm Q/K, 4-tap causal `conv1d`), gated attention, and token-chunked fused linear cross-entropy + `1e-5` `z-loss`.
  - [`lib/olmicro-midtrain.coax`](../../lib/olmicro-midtrain.coax): 64K best-fit document packing and context-parallel parity rules.
  - [`lib/olmicro-rlvr.coax`](../../lib/olmicro-rlvr.coax): `#authority` GRPO group-relative advantage normalizer (`zero_variance_skipped`), clipped surrogate + non-negative Schulman `k3` KL loss/gradient, **mandatory FP32 recurrent rollout-vs-trainer logprob drift guard** (`logprob_drift_refused`), three-way verifier admission (`empty=0, ref=1, near_miss=0`), and held-out benchmark exposure guard (`eval_leakage`), verified live on CUDA (`288K`-param hybrid toy run).

### 2.3 The Gap We Are Closing Now

What Psionic **does not yet have** — and what this post-training initiative builds — is **production-scale, multi-device accelerator post-training on real 30B–1T+ open-weight checkpoints**:
1. **Whole-program Cloud TPU training & rollout graphs (`StableHLO` + Mosaic TPU via `libtpu.so` PJRT C API)** supporting backward passes, distributed optimizers (`FSDP` / `EP` / `TP`), activation rematerialization, and high-throughput batched RLVR rollouts.
2. **Modern MoE & Hybrid RL/SFT stabilization** (`DAPO` asymmetric clipping & dynamic group sampling, `Dr.GRPO` unbiased token normalization, `GSPO`/`CISPO` + **MoE Routing Replay** so 256-expert top-8 routing flips do not blow up importance ratios, and chunkwise parallel WY Gated DeltaNet backward on `256×256` MXUs).
3. **Qwen 4 (`qwen4exp`) subsystem training support**: 4-stream low-rank Hyper-Connections (`hc.coax`), 30-layer Gated DeltaNet + 10-layer QSA 4-token `kpool` sparse attention (`qsa.coax`), memory-sane handling of the `20.48B` Layer-1 PLE n-gram table (`ple.coax`), `blk.40.nextn.*` MTP speculative head realignment (`mtp.coax`), 3D `IMRoPE` vision tuning (`vision.coax`), and segment-safe `<think>` / XML `<tool_call>` trajectories (`chat-encode.coax`, `tool-parse.coax`).
4. **Lossless Safetensors ↔ TPU PJRT ↔ Quantized GGUF v3 (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `UD-IQ2_XS`) round-trip export** so every post-trained checkpoint runs immediately at `50–66+ tok/s` on local Macs (`psionic-qwen4-serve` Metal 4) and consumer GPUs (CUDA `.ptxb`), as well as Cloud TPU Pylons.

---

## 3. Carving Out Post-Training in the Repository

To keep `OpenAgentsInc/psionic` clean, modular, and strictly compliant with [`AGENTS.md`](../../../AGENTS.md) and [`psionic/INVARIANTS.md`](../../INVARIANTS.md) (standalone `coax`-only boundary, `#authority` zero-survivor mutation gates on all training/admission/math rules, zero shipped Python, and `Firm reason` headers on any thin C/shell host wrappers), post-training lives across five well-defined locations:

```text
psionic/
├── docs/
│   ├── post-training/                 # ◄── Post-training architecture, field guide & target playbooks
│   │   ├── README.md                  #     Master index, book audit & repository layout contract
│   │   ├── guide.md                   #     Comprehensive reference on modern post-training methods
│   │   ├── agentic-harnesses-and-scale.md # Multi-harness RL, CaptureProxy, sandboxes & async RL
│   │   ├── tpu-qwen4.md               #     Cloud TPU post-training spec & roadmap for Qwen 4 (qwen4exp)
│   │   └── desktop-coding-agent-plan.md #   Effect Desktop (OpenCode + qwen4-serve), eval & data factory
│   └── targets/
│       ├── qwen4.md                   # ◄── Qwen 4 (qwen4exp) architecture & runtime target survey
│       └── tpu.md                     #     Cloud TPU PJRT runtime, quotas & Ergo 1.1T inference spec
│
├── lib/
│   ├── post-train.coax                #     Retained Ch 140 CPU binary64 teaching authority (untouched)
│   ├── post-train/                    # ◄── Production #authority post-training library modules (Coax)
│   │   ├── types.coax                 #     Shared stages, precision policies, lineage digests & status enums
│   │   ├── admit.coax                 #     Dataset, split, exposure-ledger, mask & TPU HBM training admission
│   │   ├── packing.coax               #     Best-fit sequence packing, doc_id masks, M-RoPE & SSM reset maps
│   │   ├── objectives.coax            #     Chunked CE+z-loss, DPO/RPO/IPO/SimPO/KTO, GRPO/Dr.GRPO/DAPO/GSPO/CISPO
│   │   ├── lora.coax                  #     Canonical split-QKV + grouped 256-expert MoE LoRA/DoRA & pins
│   │   ├── distill.coax               #     Top-K+tail sparse KL/JSD, GKD, MOPD & self-distillation
│   │   ├── capture-trace.coax         #     Call-DAG prefix linker, ATIF audit & per-token model_version queue
│   │   ├── mtp-align.coax             #     NextN MTP / drafter hidden+logit alignment loss & acceptance gate
│   │   ├── verifiers.coax             #     3-way admitted math, JSON/XML tool-schema & Coax compiler checkers
│   │   └── checkpoint.coax            #     Atomic distributed shard manifest, RNG/step/moment state & rollback
│   │
│   ├── qwen4/                         #     Qwen 4 #authority forward specs + new backward/LoRA extensions:
│   │   ├── bwd-hc-ple.coax            #     (Planned) 4-stream HC, signed-sqrt PLE & dilated conv1d VJPs
│   │   ├── bwd-deltanet-qsa.coax      #     (Planned) Chunked-WY FP32 GDN & dense/sparse QSA + indexer VJPs
│   │   └── bwd-moe-mtp.coax           #     (Planned) 256-expert SwiGLU + Routing Replay & blk.40 MTP VJPs
│   │
│   └── tpu/                           #     Cloud TPU hardware, admission & StableHLO emitters:
│       ├── train-admit.coax           #     (Planned) 90%-HBM training state (weights+master+m+v+act+rollout) gate
│       └── qwen4-train-graph.coax     #     (Planned) SPMD/pmap FSDP×EP forward, backward, AdamW/Muon & rollout MLIR
│
├── platform/                          #     Thin C11/C++14 PJRT & checkpoint I/O shims (zero numerical logic):
│   ├── tpu-host.{h,c}                 #     Existing dlopen("libtpu.so") OpenXLA PJRT C API wrapper
│   ├── tpu-qwen4-loader.{h,c}         #     (Planned) Streaming mmap BF16 Safetensors <-> PJRT shard loader/saver
│   ├── qwen4-safetensors-to-gguf.c    #     (Planned) Post-train BF16 Safetensors -> GGUF v3 re-quantizer
│   └── qwen4-tpu-train.c              #     (Planned) Zero-Python SFT / DPO / RLVR TPU driver & verifier loop
│
├── fixtures/post-train/               #     Small deterministic golden trajectories, finite-diff vectors & ledgers
└── tests/                             #     CPU/Python-f64 gradient oracles, mock-PJRT & live TPU M0–M5 gates
```

### Design Invariants for All Post-Training Code

1. **Coax `#authority` owns every training decision:** Loss masks, packing boundaries, SSM/PLE state resets, advantage normalization, importance-ratio clipping, KL penalties, MoE routing replay indices, TPU HBM admission, checkpoint digests, and promotion verdicts live in `#authority` `.coax` files with **zero surviving mutants** (`./coax/bin/coax mutate FILE --changed origin/main`).
2. **Zero shipped Python on TPU VMs or local trainers:** Just like `ergo-tpu-serve` and `psionic-qwen4-serve`, Cloud TPU training and RLVR rollout binaries link `coax`-emitted C against `psionic/platform/tpu-host.c` (`dlopen("libtpu.so")`) and stream `.safetensors` / `.jsonl` shards directly via `mmap`. Offline Python scripts are permitted strictly as **independent numerical/test oracles** (e.g., `psionic/tests/*_oracle.py`) with explicit `Firm reason` headers.
3. **No silent precision or fallback degradation:** Missing `libtpu.so` returns `PT_ABSENT`; HBM overcommit above `90%` of live `PJRT_Device_MemoryStats` refuses before buffer allocation; recurrent Gated DeltaNet states (`ssm_state_bits < 32`) or rollout-vs-trainer logprob drift above `max_drift` fail closed (`logprob_drift_refused`); and every adapter or tuned checkpoint cryptographically binds its parent `base_model_sha256` and `exposure_ledger_sha256`.
4. **Book chapters follow working, verified implementations:** Architectural exploration and multi-slice TPU runbooks live here in `psionic/docs/post-training/`. Once each `#authority` module and live TPU milestone gate passes, its runnable teaching slice graduates into a new **Part XXX (*Post-Training Open Models at Scale*)** of [`books/psionic/`](../../../books/psionic/SUMMARY.md), keeping `python3 psionic/tests/book.py` green at every commit.

---

## 4. Recommended Reading Order

1. Read **[guide.md](guide.md)** for the full landscape of modern post-training stages, objectives, data hygiene, MoE/hybrid RL stability tricks (`DAPO`, `Dr.GRPO`, `GSPO`/`CISPO`, `Keep Routing`, `Keep Sampling Mask`), `GKD`/`MOPD`/self-distillation, MTP alignment, evaluation gates, and failure-mode diagnostics.
2. Read **[agentic-harnesses-and-scale.md](agentic-harnesses-and-scale.md)** for multi-turn agentic RL, preventing single-harness lock-in, wire-level `CaptureProxy` call-DAG trace reconstruction, 1-sandbox-per-rollout isolation, and disaggregated async RL systems design.
3. Read **[../targets/qwen4.md](../targets/qwen4.md)** for a concise reference on Apache-2.0 `Qwen4-35B-A3B` (`qwen4exp`) as implemented in `psionic/lib/qwen4/` and `psionic/platform/qwen4-*`.
4. Read **[tpu-qwen4.md](tpu-qwen4.md)** for the concrete Cloud TPU memory budgets, `FSDP × EP` sharding topology, subsystem backward graphs, PLE/QSA/MTP training treatments, and Milestones M0–M5 to execute our first Qwen 4 post-training runs on `v6e`, `v5p`, and `v7x`.
5. Read **[desktop-coding-agent-plan.md](desktop-coding-agent-plan.md)** for the concrete OpenAgents Effect Desktop (`OpenCode` SDK + `psionic-qwen4-serve`) Phase 0 upgrades, Terminal-Bench 2.0 + `oa-desktop-bench` evaluation harness, verbatim Gemini/GCP ToS audit, and 4-stream Apache-2.0 data factory.
