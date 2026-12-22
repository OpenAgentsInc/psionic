# Introduction: Architecture of Psionic

Welcome to *Psionic: ML From Scratch*. Before we derive our first gradient in
[Chapter 1](ch001-learning-a-number.md), this chapter maps what Psionic is, how
its thirty-seven parts fit together, how a Coax ML program is verified from
hand calculation to GPU/TPU silicon, and how Psionic compares to the ML
frameworks you may already know. Nothing here requires running the compiler; if
you want to write and run code immediately, jump straight to
[Chapter 1](ch001-learning-a-number.md) or choose a tailored curriculum in
[Reading Paths and Track Guide](reading-paths.md).

## Why build an ML framework and pretraining stack from scratch?

Most machine-learning books teach one of two disconnected halves: either toy
NumPy loops that stop at a tiny character-level transformer and hand everything
real to PyTorch, or high-level survey prose that treats tokenizers, CUDA/Metal
kernels, distributed collectives, quantized formats, and serving schedulers as
opaque vendor black boxes.

Psionic rejects that division. Every production capability we ship in
[`OpenAgentsInc/psionic`](https://github.com/OpenAgentsInc/psionic)—from native
`Qwen4-35B-A3B`, `Muse-Glimmer-1.5`, `DeepSeek-V4.1`, `Inkling 2 Mini`, `gpt-oss`,
and `Olmicro` engines on Apple Metal 4 and NVIDIA Hopper/Blackwell GPUs, to
`1.1T` `Amazon-FMR/Ergo` and `Qwen4` training/serving graphs on Google Cloud
TPUs, to conversational RVQ audio, robot kinematics, exact programs compiled
into transformer weights, and decentralized Byzantine-safe training—is built on
the exact primitives developed step by step in this book.

Two design decisions shape the entire book:

1. **Inference on real open weights comes before automatic differentiation.**
   Parts I–IX run published models (`Elephant`, `Mammoth`, `Llama-3.1-Minitron`,
   `gpt-oss-20b/120b`, `Ministral`/`Mistral`, `DeepSeek R1/V2-Lite/V4.1`) from
   their original authenticated Safetensors and GGUF bytes *before* Part X
   introduces reverse-mode autodiff. Readers see real model behavior, exact
   tokenizers, rotary embeddings, KV caches, MoE routers, and GPU rooflines
   early—and when training arrives in Part X, every forward operator is already
   trusted and independently checked.
2. **Every layer of the stack is inspectable Coax, never hidden behind Python.**
   C11 host shims perform only operating-system and driver effects (`mmap`,
   sockets, `dlopen` of `libcuda.so` or `libtpu.so`, Metal command queues).
   Shapes, strides, numerical reductions, quantization grids, attention masks,
   backward tapes, optimizer updates, shard decontamination ledgers, and
   promotion verdicts live in typed Coax modules.

## The seven architectural layers of Psionic

Across **334 chapters in 37 parts** (plus **five reference appendices**), the
book constructs seven interlocking layers:

```text
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 7. Multimodal, Voice, Scientific ML & Embodied Robotics                 │
  │    Vision/Diffusion (XIII) · Motion (XIV) · Speech/CSM/ASR (XV, 332)    │
  │    Neural PDEs/Geometry (XVI) · World Models, GR00T & Microduck (XVIII, │
  │    XXVI) · Native Early-Fusion Multimodal & FAST Action Tokens (306)    │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 6. Post-Training, Evaluation Science, Weight Surgery & Exact Compilers  │
  │    SFT/CPT/DPO/RLVR/LoRA (XII) · Exact Compiled Weight Programs & Wasm  │
  │    (XXIII, 334) · Three-Digest Suites, Noise Floors & Auto-R&D (XXIV)   │
  │    Weight-Space Surgery & PG15A Null(U) LoRA (XXV, 329) · Scale TPU     │
  │    GSPO + Keep Routing, ATIF Sandboxes & MOPD Distillation (331)        │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 5. Frontier Pretraining Engineering & Decentralized Swarms              │
  │    Autodiff, IR Transforms & Trainers (X–XII) · Byzantine DiLoCo &      │
  │    Quarantine Optimizer (XXVIII) · Olmicro From Scratch (XXIX)          │
  │    Scaling Laws (XXX) · Trillion-Token Data, Attribution, UniMax &      │
  │    DoReMi (XXXI) · SuperBPE, BLT & Engram Memory (XXXII) · MLA, NSA,    │
  │    GDN/TTT, Latent-Thought/JEPA, Aux-Free MoE & mHC (XXXIII) ·Rotational│
  │    Equilibrium, Muon/SOAP, CompleteP, FP8/NVFP4, BitNet & MatFormer     │
  │    (XXXIV) · 5D/USP Parallelism, Fabrics/Feistel & Silicon Co-Design    │
  │    (XXXV) · Mid-Training, Minitron/NAS, 25 Silent-Bug Traps & G0–G6     │
  │    Flagship Runbook (XXXVI)                                             │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 4. Production Serving, Typed Decisions, Pylon Mesh & Sovereign Security │
  │    System One /v1/systemone & Protobuf (III) · Nostr Pylon Mesh (IV)    │
  │    Continuous Batching, Paged KV & Disaggregation (XIX) · Pipeline/MoE  │
  │    Mesh Stages (XX) · Calibration, Cost Thresholds & Routers (XXII)     │
  │    Signed Tensor Manifests, Post-Quantum ML-DSA/SLH-DSA & TEEs (333)    │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 3. Native Open-Weight Model Engines & Speculative Decoders              │
  │    Elephant & Mammoth (II) · Retrieval & Browser Wasm (VI) · gpt-oss    │
  │    MXFP4 (VII) · Mistral FP8/MLA/Sparse (VIII) · DeepSeek V2/V4.1 &     │
  │    Maya-S (IX) · Inkling 2 Mini Looped NVFP4/MXFP8 (XXVII) · Olmicro    │
  │    (XXIX) · Qwen4-35B-A3B PLE/QSA/MTP (327) · DFlash-2 Block Diffusion  │
  │    (328) · Muse-Glimmer-1.5 (329) · Amazon-FMR/Ergo 1.1T (330)          │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 2. Portable Compiler, Kernel & Multi-Silicon Lowering                   │
  │    Roofline & Multi-Core Deterministic Trees (33–35) · Coax Compute     │
  │    Subset, Tensor IR, Specialization & Fusion (37–43) · Apple Metal 4   │
  │    Cooperative TensorOps · NVIDIA CUDA PTX/MMA · Cloud TPU StableHLO +  │
  │    OpenXLA PJRT (330) · GGUF, INT8, K-Quants, IQ Lattices & NVFP4       │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 1. Numerical, Storage & Verification Foundations                        │
  │    Scalar Learning (1) · Bounded Shapes & Strided Views (2–3) ·         │
  │    Compensated f64 Reductions & Matrix Ops (4–5) · Owned CPU/CUDA/Metal │
  │    Placement (6) · Safetensors/DLPack/ONNX Interchange (7–8, 220–221)   │
  └─────────────────────────────────────────────────────────────────────────┘
```

## What Psionic code looks like

Three short idioms recur throughout every part of the book.

### 1. Explicit admission and atomic output publication

Psionic procedures never partially overwrite caller buffers on malformed shapes,
aliased spans, or non-finite inputs, and Coax never inserts silent narrowing
casts between floating-point widths:

```jai
#import "Basic";
#authority;

// Admit a bounded dot-product reduction in explicit binary64, narrowing once.
checked_dot_f32 :: (a: []f32, b: []f32, out: []f32) -> int #export_c #effects(computes) {
  if a.count <= 0 || a.count != b.count || out.count < 1 { return -1; }
  acc: f64 = 0.0;
  for i: 0..<a.count {
    acc += f64(a[i]) * f64(b[i]);
  }
  out[0] = f32(acc);
  return 0;
}
```

Because the module declares `#authority;`, every procedure must be covered by
compile-time checks (`#test` or `#forall`), and `./coax/bin/coax mutate` flips
every relational operator, arithmetic operator, constant, and branch to verify
that no syntactic mutant survives silently.

### 2. One kernel source, multiple verified targets

Rather than maintaining separate hand-written CUDA `.cu` and Metal `.metal`
codebases that drift apart over time, Psionic lowers checked Coax compute
kernels directly via `coax cuda` and `coax metal-compute` (and emits
deterministic `StableHLO` MLIR from Coax for Cloud TPUs), pairing optimized
tiled kernels with `#ref_of` scalar reference twins so boundary and tail bugs
are caught automatically.

### 3. The four-part teaching proof

Every promoted teaching chapter in Psionic satisfies four independent checks
(detailed in [Psionic: ML From Scratch](README.md#promoting-a-draft-to-a-teaching-chapter)):

1. **A worked hand calculation** on small concrete numbers before running code.
2. **Runnable source** in `psionic/examples/` compared byte-for-byte in debug
   and release builds.
3. **A deliberately refused input** verifying exact error diagnostics and
   unchanged output storage.
4. **An independent numerical oracle** (closed-form algebra, binary64/Decimal
   reference, or upstream fixture) verifying the computed values.

## How Psionic compares

If you come from PyTorch, JAX, `llama.cpp`, or Rust/C++ ML runtimes, this table
places Psionic's design choices in context:

| System | Where it shines | How Psionic differs |
| --- | --- | --- |
| **PyTorch + vLLM / Megatron-LM** | Huge operator ecosystem, Python ergonomics, broad third-party model zoo. | Psionic ships **zero Python** at train or serve time, eliminates C++/Python binding seams, snapshots all 5 hybrid recurrent/conv/KV subsystems atomically (where KV-only caches break on Gated DeltaNet + PLE hybrids), and mutation-tests admission/math policies in `#authority` Coax. ([Chapter 250](ch250-can-someone-use-psionic-instead-of-pytorch.md) audits exact operator/workflow parity.) |
| **JAX / Pallas / MaxText** | Whole-program XLA SPMD functional transformations on Cloud TPUs. | Psionic emits deterministic `StableHLO` MLIR directly from `#authority` Coax into `libtpu.so`'s OpenXLA `PJRT` C API ([Chapter 330](ch330-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md)) with zero Python/JAX runtime overhead, while sharing the same Coax model specs with imperative Metal 4 and CUDA engines. |
| **`llama.cpp` / GGML** | Lightweight C/C++ local quantized GGUF inference across consumer hardware. | Psionic reads GGUF v3 ([Chapter 49](ch049-read-a-gguf-file.md)) and benchmarks directly against `llama.cpp` ([Chapter 34](ch034-benchmark-against-llama-cpp-and-cublas.md)), but extends to full reverse-mode autodiff, pretraining, RLVR post-training, Cloud TPUs, post-quantum signed tensor manifests ([Chapter 333](ch333-signed-tensor-manifests-post-quantum-and-tee-serving.md)), and generated Coax GPU kernels (`zero` hand-written `.metal`/`.cu` in pure-Coax engines). |
| **Candle / Burn / Tinygrad** | Minimalist non-C++ tensor graphs and educational readability. | Psionic pairs minimalist from-scratch clarity with production 30B–1.1T serving (`Qwen4-35B-A3B`, `Muse-Glimmer-1.5`, `DeepSeek-V4.1`, `Ergo 1.1T`), `DFlash-2` parallel block-diffusion speculation, `Null(U)` surgical weight editing, and a 42-chapter frontier pretraining handbook. |

## Conventions used in this book

- **Code and transcript fences:** Coax source listings, equations, and short
  structural sketches use `jai` fences; shell commands use `shell` fences; and
  program transcripts and ASCII diagrams use `text` fences.
- **Repository root:** Commands run from the [`OpenAgentsInc/psionic`](https://github.com/OpenAgentsInc/psionic)
  repository root unless noted. Run `./coax/build.sh` once to install the
  matching verified `coax` binary in seconds, `python3 psionic/tests/book.py`
  to verify book structure and registry invariants, and `psionic/check.sh` to
  run the library, native sanitizer, and mutation gates.
- **Explicit status markers:** Chapters with complete runnable teaching slices
  carry no banner; partly implemented chapters open with
  `**Status: partly implemented.**` and state both what runs today and what
  remains open; design drafts open with
  `**Status: unimplemented — design draft.**`. See
  [Appendix C](appendix-c-model-and-engine-catalog.md) and the
  [chapter status table](README.md) for every chapter's exact scope.

Next, pick a route in [Reading Paths and Track Guide](reading-paths.md), scan
the [Full Table of Contents and Prerequisites](PLAN.md), or dive straight into
[Chapter 1: Learning a number](ch001-learning-a-number.md).
