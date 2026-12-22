# Appendix E. Specifications, Verification Records and Sources

## 1. Core Repository Documents (`OpenAgentsInc/psionic`)

- **[`psionic/INVARIANTS.md`](../../psionic/INVARIANTS.md):** The authoritative
  92+ engineering invariants governing Psionic's numerical profiles, memory
  ownership, model pins, GPU/TPU admission, post-quantum manifests, and
  robotics dynamics.
- **[`psionic/README.md`](../../psionic/README.md) & [`psionic/check.sh`](../../psionic/check.sh):**
  Library module index and the unified debug/release, `#authority` mutation,
  pure-verifier trust (`coax deps --trust`), `#stack_bound`, `#ref_of`,
  zero-spill, and ASan/UBSan verification gate.
- **[`books/psionic/chapters.json`](chapters.json) & [`books/psionic/examples.json`](examples.json):**
  Machine-checked chapter status/dependency/source/adoption registry and closed
  runnable example + native-library inventory, verified by
  [`psionic/tests/book.py`](../../psionic/tests/book.py) and
  [`psionic/tests/pytorch_matrix.py`](../../psionic/tests/pytorch_matrix.py).
- **[`psionic/docs/roadmap.md`](../../psionic/docs/roadmap.md) & [`psionic/docs/architecture.md`](../../psionic/docs/architecture.md):**
  Milestone sequencing (`M0`–`M9`, `RB-00`–`RB-13`, `DS1`–`DS5`, `P0`–`P3`) and
  what target qualification requires.

## 2. Model Target, Serving, Post-Training & Security Specifications

- **Model Targets (`psionic/docs/targets/`):**
  - [Elephant, Mammoth & Decision Targets](../../psionic/docs/targets/model-targets.md)
  - [`gpt-oss` Target](../../psionic/docs/targets/gpt-oss.md),
    [Mistral Ladder](../../psionic/docs/targets/mistral.md), and
    [DeepSeek V2 / V4.1 Flash](../../psionic/docs/targets/deepseek.md)
  - [Qwen 4 (`qwen4exp`, `Qwen4-35B-A3B`)](../../psionic/docs/targets/qwen4.md)
    and [3×–8× Performance Master Plan](../../psionic/docs/targets/qwen4-performance-master-plan.md)
  - [Cloud TPU Backend (`StableHLO` + `PJRT`) & `Ergo` 1.1T](../../psionic/docs/targets/tpu.md),
    [`Ergo`](../../psionic/docs/targets/ergo.md), and
    [`Ergo-Small`](../../psionic/docs/targets/ergo-small.md)
  - [Inkling 2 Mini](../../psionic/docs/targets/inkling.md),
    [Olmicro (`275M`–`2.7B`)](../../psionic/docs/targets/olmicro.md),
    [`nanochat`](../../psionic/docs/targets/nanochat.md), and
    [NVIDIA Breadth Survey](../../psionic/docs/targets/nvidia-breadth.md)
- **Scale Post-Training (`psionic/docs/post-training/`):**
  - [Post-Training Master Index](../../psionic/docs/post-training/README.md) and
    [Complete Field Guide to Modern Post-Training](../../psionic/docs/post-training/guide.md)
  - [Agentic Harnesses, Sandboxes & Async RL at Scale](../../psionic/docs/post-training/agentic-harnesses-and-scale.md)
  - [Post-Training Qwen 4 on Cloud TPUs](../../psionic/docs/post-training/tpu-qwen4.md)
  - [Muse-Glimmer-1.5 `BF16` Parity & `PG15A` Surgical LoRA Receipt](../../psionic/docs/post-training/glimmer-1-5-pg15a-parity.md)
- **Serving, Security, Mesh & Exact Execution (`psionic/docs/`):**
  - [Signed Per-Tensor Manifests (`psionic-tensor-manifest-v1`)](../../psionic/docs/tensor-manifest.md)
  - [Inference Engineering & Roofline Receipts](../../psionic/docs/serving/inference-engineering.md),
    [`DFlash-2` vs. `EAGLE-3`](../../psionic/docs/serving/dflash2-vs-eagle3-h2h.md),
    [Hopper `sm_90` `FP8` + `FA3`](../../psionic/docs/serving/hopper-sm90-fp8-fa3-benchmarks.md),
    [Blackwell `sm_120` `NVFP4` + `FA4`](../../psionic/docs/serving/blackwell-sm120-nvfp4-fa4-benchmarks.md),
    and [Metal 4 MegaGraph + WY + `DFlash-2`](../../psionic/docs/serving/metal4-megagraph-wy-dflash2-benchmarks.md)
  - [OpenAgents Executor Network Master Specification](../../psionic/docs/executor-network-master-spec.md),
    [Exact Computation in Weights](../../psionic/docs/exact-computation.md), and
    [Measure, Then Improve](../../psionic/docs/self-improvement.md)
  - [Microduck Robotics Implementation Roadmap](../../psionic/docs/robotics/microduck-implementation-roadmap.md)

## 3. Companion OpenAgents Books

- **[The Coax Programming Language](https://openagents.gitbook.io/the-coax-programming-language)**
  ([source in `vendor/coax/books/coax/`](../../vendor/coax/books/coax/README.md)):
  the systems and GPU programming language in which all of Psionic is written.
- **[Coder: Coding Agents From Scratch](https://openagents.gitbook.io/coder-coding-agents-from-scratch):**
  agent loops, session logs, prefix-stable caching, typed tools, sandboxes, and
  multi-agent harnesses (home of former Psionic Part XXI chapters `200–214` and
  `251–252`).
- **[Nostr From Scratch](https://openagents.gitbook.io/nostr-from-scratch)** and
  **[Bitcoin From Scratch](https://openagents.gitbook.io/bitcoin-from-scratch):**
  cryptographic event transports, `NIP-42`/`NIP-44`/`NIP-PYLON` beacons, and
  settlement rails consumed by Psionic Pylons.
- **[Building Aethyr, World Engine](https://openagents.gitbook.io/building-aethyr-world-engine):**
  deterministic rigid-body/articulated simulation, spatial frames, and GPU
  rendering paired with Psionic's physical and robotics tracks.
