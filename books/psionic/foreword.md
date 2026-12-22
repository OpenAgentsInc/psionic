# Foreword

Psionic began from the same frustration that produced
[the Coax programming language](../../vendor/coax/books/coax/README.md). Modern
machine-learning systems are split down the middle. On top sits a sprawling
Python control plane—orchestrating data loaders, tokenizers, graph capture,
sharding, checkpoint formats, and serving loops—while underneath sits a second,
disconnected world of C++, CUDA, Triton, Metal, and XLA custom calls where all
actual numerical work happens.

That split is expensive when you are running one model; it is fatal when you
want humans and coding agents to build, verify, pretrain, post-train, quantize,
and ship an entire stack from scratch. Important facts disappear across the
boundary: whether an integer stride calculation can overflow at `1M` context,
whether a BF16 reduction accumulates in binary32 or compensated binary64,
whether two speculative verification paths leave a recurrent Gated DeltaNet
state bit-for-bit identical on rollback, whether a quantized checkpoint
actually matches its base model within a declared Kullback-Leibler bound, and
whether a benchmark gain clears the task-clustered noise floor or merely fits a
held-out leak.

Rather than wrap another Python layer around C++ and PyTorch, we built
**Psionic** directly in **Coax**—with zero Python and zero PyTorch on any
runtime, training, or serving path:

- **One checked language across host and silicon.** The same typed Coax subset
  compiles to readable C11 on the CPU, Apple Silicon Metal 4 shaders (including
  cooperative `MPPTensorOpsMatMul2d` matrix tiles), NVIDIA CUDA `.ptxb` PTX and
  Tensor Core MMA kernels (`sm_75` through Hopper `sm_90` and Blackwell
  `sm_120`), textual `StableHLO` MLIR programs executed on Google Cloud TPUs
  (`v5e`, `v5p`, `v6e` Trillium, and `v7x` Ironwood) through OpenXLA's `PJRT` C
  API, and browser WebAssembly.
- **Verification before claims.** Policies, admissions, tokenizers, quantizers,
  training objectives, shard provenance ledgers, and promotion gates live in
  `#authority` Coax modules where every procedure must be exercised by `#test`
  or `#forall` checks and survive `coax mutate` with **zero surviving syntactic
  mutants**. GPU and SIMD kernels pair with `#ref_of` scalar reference twins,
  explicit `#stack_bound` call-DAG proofs, and zero-register-spill CI gates.
- **Open, uncensored frontier science.** As frontier labs increasingly gate
  pretraining internals, data recipes, conditional memory architectures, narrow
  precision stability tricks, and surgical weight-space methods behind closed
  APIs and safety classifiers, independent engineers need a complete, first-
  principles technical reference. Parts XXX through XXXVII of this book
  document the full mathematics, algorithms, systems architectures, and
  forensic failure playbooks of modern pretraining, Cloud TPU compilation,
  scale post-training, and weight-space surgery in the open.

This book is both the specification and the living verification harness of
Psionic. When a chapter is marked *implemented* or *partly implemented*, the
code shown in its pages is extracted directly from [`psionic/lib/`](../../psionic/lib/)
and [`psionic/examples/`](../../psionic/examples/), compiled and executed in both debug
and release modes, and checked against independent numerical oracles. Where a
chapter is written ahead of its standalone teaching transcript as a *design
draft*, its opening line states that boundary plainly so design and delivered
evidence are never confused.

Open a terminal, run `./coax/build.sh`, and build every piece with us from a
single scalar weight to trillion-token pretraining and 1.1-trillion-parameter
accelerator engines.

*OpenAgents, October 2026 (updated December 2026)*
