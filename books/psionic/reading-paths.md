# Reading Paths and Track Guide

At **334 chapters across 37 parts**, *Psionic: ML From Scratch* is designed as
both a cumulative textbook and a modular engineering reference. You do **not**
need to read chapters 1 through 334 sequentially before building a training
run, writing a GPU kernel, or deploying a model. Every chapter's minimum
prerequisites form a machine-checked directed acyclic graph in
[`chapters.json`](chapters.json).

Use the seven curated tracks below to jump directly to your goal.

---

## Track 1: First-Principles ML & Framework Spine (~22 chapters)

**Goal:** Build tensors, strided views, matrix operations, reverse-mode
autodiff, a causal transformer decoder, checkpoints, AdamW/Muon, and a unified
trainer from zero external ML dependencies.

1. **Tensors & Numerical Contracts (Part I):** [Ch. 1](ch001-learning-a-number.md)
   (scalar SGD by hand) → [Ch. 2](ch002-shapes-and-storage.md) (shapes & bounds)
   → [Ch. 3](ch003-a-tensor-is-a-view-of-memory.md) (strided views & mutation
   guards) → [Ch. 4](ch004-numbers-and-matrices.md) (`CPU-f32-wide-v1` matmul,
   softmax & norms) → [Ch. 5](ch005-a-standard-library-of-tensor-operators.md)
   (27 operators + analytical VJPs) → [Ch. 6](ch006-one-tensor-several-devices-and-dtypes.md)
   (CPU/CUDA/Metal placement).
2. **Tensor IR & Compilation (Part V):** [Ch. 38](ch038-a-tensor-program-becomes-an-execution-plan.md)
   → [Ch. 39](ch039-compile-a-general-tensor-program.md) → [Ch. 40](ch040-add-your-own-operator.md).
3. **Autodiff & Tiny Language Model (Part X):** [Ch. 103](ch103-learning-with-arrays.md)
   → [Ch. 104](ch104-gradients-as-a-program.md) → [Ch. 105](ch105-make-a-model-fail-then-find-out-why.md)
   (six deliberate training failures) → [Ch. 106](ch106-differentiate-any-tensor-program.md)
   → [Ch. 107](ch107-transform-functions-not-just-tensors.md) →
   [Ch. 112](ch112-bytes-and-a-small-language-model.md)–[Ch. 118](ch118-one-trainer-for-every-model.md).
4. **Data, Tokenizers, Optimizers & PyTorch Parity (Parts XI, XXIV):**
   [Ch. 120](ch120-data-and-resumable-state.md), [Ch. 122](ch122-a-checkpoint-holds-the-whole-experiment.md)–[Ch. 124](ch124-adamw-and-explicit-precision.md),
   and [Ch. 250](ch250-can-someone-use-psionic-instead-of-pytorch.md).

---

## Track 2: Complete Frontier Pretraining Handbook (Parts XI–XII, XXVIII–XXXVI)

**Goal:** Master every mathematical, algorithmic, data, numerical, distributed-
systems, and forensic discipline required to pretrain a modern frontier model
from scratch—reordered into one continuous pipeline from compute sizing to
flagship launch.

1. **Runnable Small-Scale Foundations (Parts XI–XII, XXVIII–XXIX):**
   - Resumable data packing, BPE training, AdamW/Muon, and `nanochat` single-GPU
     & FSDP foundations: [Ch. 120](ch120-data-and-resumable-state.md)–[Ch. 135](ch135-fully-sharded-training.md).
   - Decentralized DiLoCo windows, 6-tier Byzantine verification, and the
     Quarantine Optimizer: [Ch. 272](ch272-bounded-training-windows-and-diloco.md)–[Ch. 274](ch274-the-quarantine-optimizer.md).
   - Open hybrid Gated DeltaNet + NoPE pretraining (`Olmicro`):
     [Ch. 275](ch275-olmicro-architecture-and-pinning.md)–[Ch. 280](ch280-split-olmicro-across-a-pylon-swarm.md).
2. **Stage A — Scaling Laws & Compute Economics (Part XXX):**
   - [Ch. 285](ch285-scaling-laws-isoflop-and-compute-allocation.md) (overview) →
     [Ch. 286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md) (isoFLOP
     Huber parabolas, inference-optimal over-training Lagrangian, MoE/vocab/data
     laws) → [Ch. 287](ch287-downstream-predictability-and-pretraining-vs-test-time-compute.md)
     (BPB-to-accuracy sigmoids & pretrain vs. test-time compute allocation).
3. **Stage B — Trillion-Token Data, Attribution, Multilingual & Curricula (Part XXXI):**
   - [Ch. 288](ch288-pretraining-corpora-deduplication-and-filtering.md) (overview) →
     [Ch. 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md) (MinHash/LSH,
     suffix arrays & SemDeDup) → [Ch. 290](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md)
     (rubric classifiers, KenLM band-pass & decontamination forensics) →
     [Ch. 291](ch291-data-attribution-influence-memorization-and-grokking.md)
     (`EK-FAC`/TRAK influence attribution, Goldfish loss, Ghost DP-SGD & grokking) →
     [Ch. 292](ch292-multilingual-cross-script-structured-and-temporal-pretraining.md)
     (`UniMax` multilingual allocation, cross-script bridges, tables & temporal tags) →
     [Ch. 293](ch293-synthetic-pretraining-corpora-verifiers-and-collapse-free-loops.md)
     (verifier-gated synthetic corpora, back-translation & `ICP` similarity walks) →
     [Ch. 294](ch294-code-and-math-pretraining-execution-traces-and-formal-corpora.md)
     (repo call graphs, execution traces, mutant repairs, `FIM` & Lean/arXiv math) →
     [Ch. 295](ch295-data-mixtures-curricula-and-packed-sequences.md) →
     [Ch. 296](ch296-doremi-regmix-annealing-and-online-batch-selection.md) (DoReMi,
     RegMix, 3-stage annealing & RHO-LOSS).
4. **Stage C — Tokenization & Conditional Memory (Part XXXII):**
   - [Ch. 297](ch297-modern-tokenizers-superwords-and-ngram-embeddings.md) →
     [Ch. 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md) (BPE, Unigram,
     SuperBPE, BLT byte patching & FOCUS surgery) →
     [Ch. 299](ch299-hashed-ngram-embeddings-and-engram-conditional-memory.md)
     (hashed $n$-grams, Engram conditional memory & U-shaped MoE capacity splits).
5. **Stage D — Frontier Backbone, Hybrid, Latent-Thought, MoE & Multimodal Architectures (Part XXXIII):**
   - [Ch. 300](ch300-attention-variants-ssm-hybrids-and-long-context.md) →
     [Ch. 301](ch301-multi-head-latent-attention-and-native-sparse-attention.md)
     (MLA weight absorption & Native Sparse Attention) →
     [Ch. 302](ch302-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md) (chunkwise
     WY Gated DeltaNet, Mamba-2 SSD, TTT & Titans) →
     [Ch. 303](ch303-sparse-moe-routing-multi-token-and-recurrent-depth.md) →
     [Ch. 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)
     (aux-loss-free MoE, MTP, mHC Birkhoff streams & block diffusion) →
     [Ch. 305](ch305-latent-thought-patch-autoregression-jepas-and-objectives.md)
     (latent-thought recurrence, `PLT` patch autoregression, `I-JEPA`/`V-JEPA 2` & `UL2`) →
     [Ch. 306](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md)
     (native multimodal early-fusion, `FSQ`/`NaViT`, 3D M-RoPE, RVQ audio & `FAST` actions).
6. **Stage E — Initialization, Optimizers, $\mu$P/CompleteP, FP8/FP4 & BitNet/MatFormer (Part XXXIV):**
   - [Ch. 307](ch307-initialization-rotational-equilibrium-warmup-and-sharpness.md)
     (step-0 Jacobian/Stiefel init, Kosson rotational equilibrium, warmup & EoS sharpness) →
     [Ch. 308](ch308-optimizers-hyperparameter-transfer-and-lr-schedules.md) →
     [Ch. 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md) (Muon
     Newton-Schulz, Distributed Shampoo & SOAP) →
     [Ch. 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md) ($\mu$P,
     CompleteP, WSD `1 - sqrt(u)` cooldown & $B_{\text{crit}}$) →
     [Ch. 311](ch311-optimizer-internals-sharded-states-fp8-moments-and-async-cpu-offload.md)
     (8-bit/4-bit moments, `CAME`, sharded Muon/SOAP & zero-stall CPU offload) →
     [Ch. 312](ch312-low-precision-pretraining-and-training-stability.md) →
     [Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)
     (FP8/NVFP4 Hadamard transforms, Philox stochastic rounding & 6-signature
     loss-spike forensics) →
     [Ch. 314](ch314-ternary-bitnet-matryoshka-elastic-and-subspace-pretraining.md)
     (`1.58-bit` ternary `BitNet`, nested `MatFormer`/`Flextron` & `GaLore`/`Apollo`).
7. **Stage F — 5D Parallelism, Fabrics, Streaming Shuffle, 1M Context & Silicon Co-Design (Part XXXV):**
   - [Ch. 315](ch315-five-dimensional-parallelism-and-training-kernels.md) →
     [Ch. 316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md) (FSDP2,
     TP/SP, ZeroBubble, DualPipe & DeepEP) →
     [Ch. 317](ch317-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md)
     (FlashAttention-3/4, chunked fused CE & SDC matmul canaries) →
     [Ch. 318](ch318-datacenter-fabrics-collectives-streaming-io-and-power-ops.md)
     (Rail-Optimized Clos vs. ICI Torus, `NVLS`/RoCEv2 incast, `O(1)` Feistel
     streaming shuffle & `50 MW` thermal/power ops) →
     [Ch. 319](ch319-long-context-systems-varlen-packing-kv-offload-and-million-token-training.md)
     (2D `USP = Ulysses × Ring`, `Seq1F1B`, FP8 Ring-KV & LIFO activation offload) →
     [Ch. 320](ch320-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md)
     (Hopper, Blackwell, Cloud TPU `v6e`/`v7x`, Apple Metal 4 & Stream-K wave cliffs).
8. **Stage G — Mid-Training, Minitron/NAS, Forensics & Flagship Runbook (Part XXXVI):**
   - [Ch. 321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md)
     (`8k→1M` ABF/YaRN/`PoSE` & TIES/SLERP/Fisher/`RegMean` model soups) →
     [Ch. 322](ch322-model-upcycling-width-depth-growth-and-architecture-distillation.md)
     (dense-to-MoE upcycling, `Minitron` pruning, `Puzzle` NAS & `MOHAWK` distillation) →
     [Ch. 323](ch323-pretraining-evaluation-interpretability-and-automated-rd.md) →
     [Ch. 324](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md)
     (BPB harnesses, TopK/JumpReLU SAEs, EAGLE-3/DFlash & autonomous ML loops) →
     [Ch. 325](ch325-pretraining-forensics-silent-bugs-determinism-and-reproducibility-audits.md)
     (25 silent pretraining bugs, live telemetry triage & bitwise determinism) →
     [Ch. 326](ch326-end-to-end-frontier-pretraining-blueprint-from-100m-proxy-to-flagship.md)
     (`G0`–`G6` end-to-end flagship runbook & `240B-A22B` Bill of Materials).

---

## Track 3: GPU, Metal 4 & Cloud TPU Kernel / Inference Engineer

**Goal:** Write roofline-optimal GPU/TPU kernels, quantized decoders, and
speculative inference engines across CUDA, Metal 4, and OpenXLA PJRT.

- **Roofline, Coax Compute & Quantization:** [Ch. 33](ch033-measure-the-work-and-plan-the-memory.md)–[Ch. 51](ch051-k-quants-and-lattice-quants.md),
  [Appendix A](appendix-a-formats-and-numerics.md), and [Appendix B](appendix-b-hardware-and-backends.md).
- **Resident GPU Decoders, Tensor Cores & Graph Replay:** [Ch. 65](ch065-original-weights-stay-on-the-gpu.md)–[Ch. 72](ch072-gpt-oss-on-metal.md)
  and [Ch. 95](ch095-v41s-expert-weights.md)–[Ch. 102](ch102-verify-drafts-by-expected-gain.md) (including `Maya-S` 16 GB workstation planning in [Ch. 101](ch101-mayas-recipe-v41-flash-on-one-card.md) and agentic kernel optimization in [Ch. 249](ch249-an-agent-optimizes-a-psionic-kernel.md)).
- **Next-Gen Production Engines & Cloud TPUs (Part XXXVII):**
  [Ch. 327](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md) (`Qwen4-35B-A3B`
  zero-VRAM PLE + QSA + 5-subsystem rollback),
  [Ch. 328](ch328-parallel-block-diffusion-dflash2-and-speculation-control.md)
  (`DFlash-2` parallel block-diffusion speculation & SuffixDrafter), and
  [Ch. 330](ch330-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md) (Coax → `StableHLO` →
  `libtpu.so` `PJRT` for `Ergo` 1.1T and `Qwen4`).

---

## Track 4: Post-Training, RLVR, Evaluation Science & Weight Surgery

**Goal:** Adapt open-weight models via SFT, DPO, RLVR, multi-teacher
distillation, and null-space surgical LoRA without reward hacking or benchmark
contamination.

- **Foundations:** [Ch. 136](ch136-supervised-conversations-and-tools.md)–[Ch. 141](ch141-distill-mammoth-into-elephant.md).
- **Evaluation Suites, Noise Floors & Exposure Ledgers (Part XXIV):**
  [Ch. 239](ch239-a-suite-is-three-digests.md)–[Ch. 248](ch248-is-the-loop-improving.md).
- **Weight-Space Programming & Null-Space Surgery:** [Ch. 119](ch119-change-an-activation-change-the-answer.md),
  [Ch. 253](ch253-read-and-repair-a-models-weights.md)–[Ch. 255](ch255-edit-an-original-language-model.md),
  [Ch. 281](ch281-zero-sft-rlvr-and-compiler-guided-post-training.md),
  [Ch. 283](ch283-exact-cores-and-weight-space-surgery-on-olmicro.md),
  [Ch. 329](ch329-glimmer-and-pg15a-surgical-null-space-lora.md) (`Muse-Glimmer-1.5` &
  `PG15A` `Null(U)` surgical LoRA), and
  [Ch. 331](ch331-post-training-at-scale-gspo-routing-replay-and-mopd.md) (`GSPO` +
  MoE Routing Replay, `ATIF` sandboxes & `MOPD` distillation).

---

## Track 5: Production Serving, Typed Decisions, Pylon Meshes & Security

**Goal:** Deploy low-latency, calibrated, cryptographically verified inference
services across single hosts, Confidential GPU TEEs, and decentralized Nostr
Pylon swarms.

- **Typed Decisions & Live `/v1/systemone` API:** [Ch. 7](ch007-reading-original-weights.md),
  [Ch. 9](ch009-text-becomes-a-model-request.md)–[Ch. 23](ch023-make-the-numbers-move.md),
  and [Ch. 215](ch215-fit-our-own-calibration.md)–[Ch. 225](ch225-learn-which-model-to-call.md).
- **Production Scheduling, Paged KV & Disaggregation:** [Ch. 172](ch172-benchmark-a-service-not-a-kernel.md)–[Ch. 185](ch185-a-decision-model-steers-voice.md).
- **Pylon Mesh, Stage Splits & Sovereign Security:** [Ch. 24](ch024-a-pylon-answers-decisions.md)–[Ch. 28](ch028-a-decision-arrives-while-play-continues.md),
  [Ch. 186](ch186-split-a-model-into-stages.md)–[Ch. 199](ch199-le-chonk-across-a-mesh.md),
  [Ch. 238](ch238-pay-for-verified-work.md), and
  [Ch. 333](ch333-signed-tensor-manifests-post-quantum-and-tee-serving.md)
  (`psionic-tensor-manifest-v1`, post-quantum `ML-DSA-65`/`SLH-DSA`, delta sync
  & Confidential H100 TEE confinement).

---

## Track 6: Exact Programs Compiled Into Weights & Verifiable Execution

**Goal:** Compile deterministic algorithms, virtual machines, and WebAssembly
modules directly into transformer attention and feed-forward weights with
cryptographic replay verification.

- [Ch. 226](ch226-a-machine-whose-state-is-a-trace.md)–[Ch. 238](ch238-pay-for-verified-work.md)
  (parabolic hard-max/softmax lookup, ReLU gate compilation, differential
  compiler bug harness, Futamura projections, hull-accelerated $\mathcal{O}(\log T)$
  decode, frozen exact cores with learned interfaces, and Bitcoin-settled
  verified replay) → [Ch. 254](ch254-write-a-network-from-a-specification.md) →
  [Ch. 283](ch283-exact-cores-and-weight-space-surgery-on-olmicro.md) →
  [Ch. 334](ch334-deterministic-wasm-in-weights-and-clean-room-provenance.md)
  (deterministic `Wasm` ISA execution in transformer weights & 3-layer
  clean-room `ExposureLedger`).

---

## Track 7: Multimodal, Voice, Scientific ML & Embodied Robotics

**Goal:** Extend beyond text into vision, diffusion/flow, skeletal motion,
streaming speech/ASR/TTS, PDE neural operators, and closed-loop robot policies.

- **Vision, Diffusion & Motion:** [Ch. 142](ch142-pixels-convolutions-and-patches.md)–[Ch. 149](ch149-execute-motionbricks.md)
  and [Ch. 306](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md).
- **Audio, Streaming ASR & Conversational Speech:** [Ch. 151](ch151-waveforms-and-spectral-features.md)–[Ch. 155](ch155-speak-the-answer.md),
  [Ch. 184](ch184-a-pipeline-of-models.md)–[Ch. 185](ch185-a-decision-model-steers-voice.md),
  and [Ch. 332](ch332-conversational-audio-csm-rvq-and-multilingual-asr.md)
  (`CSM` dual-AR `Mimi` RVQ synthesis & `Cohere-ASR`).
- **Physics, Neural Operators & Embodied Robotics:** [Ch. 109](ch109-learn-a-physical-system.md)–[Ch. 111](ch111-recover-the-physics-from-the-motion.md),
  [Ch. 156](ch156-a-spectral-neural-operator.md)–[Ch. 161](ch161-forecast-on-a-sphere.md),
  [Ch. 165](ch165-sequences-of-observations.md)–[Ch. 171](ch171-learn-a-gait-in-many-worlds.md)
  (`Cosmos3-Edge`, `Panda` kinematics/dynamics & `GR00T`), and
  [Ch. 256](ch256-build-and-teach-a-small-robot.md)–[Ch. 265](ch265-a-course-a-flock-and-a-repeatable-result.md)
  (end-to-end bipedal robot capstone).
