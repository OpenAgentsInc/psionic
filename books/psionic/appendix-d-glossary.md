# Appendix D. Glossary of ML, Pretraining and Psionic Terms

**`#authority` module.** A Coax source file declaring `#authority;`. Every
procedure in it (except `main` and `#foreign` declarations) must be exercised by
a `#test` or `#forall` check on every build, and `coax mutate` must kill `100%`
of non-equivalent syntactic mutants before push ([Foreword](foreword.md)).

**`ABF` (Adjusted Base Frequency).** Raising RoPE's rotary base wavelength
$\theta_0$ (e.g., $10^4 \to 5 \times 10^5 \to 10^7$) during mid-training context
extension so long-range attention heads extrapolate cleanly ([Ch. 321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md)).

**`ATIF` (Agent Trajectory Interchange Format).** Psionic's wire-captured
call-DAG training trace format recording exact token IDs, `model_version`
stamps, `<think>` spans, tool outputs, and context-compaction edges without
single-harness prompt lock-in ([Ch. 331](ch331-post-training-at-scale-gspo-routing-replay-and-mopd.md)).

**Auxiliary-loss-free MoE.** Balancing sparse expert loads via a gradient-free
per-expert routing bias $b_i \leftarrow b_i + \gamma\,\text{sign}(\bar{f} - f_i)$
applied only during top-$K$ selection, eliminating token-dropping and LM-loss
interference ([Ch. 91](ch091-routers-that-balance-themselves.md), [Ch. 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)).

**`BPB` (Bits Per Byte).** Tokenizer-invariant cross-entropy metric
$\text{BPB} = \frac{\sum_t \ell_t}{B_{\text{UTF-8}} \ln 2}$, allowing fair
comparisons across vocabularies of different sizes (`32k` vs. `256k`) and byte-
latent architectures ([Ch. 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md), [Ch. 324](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md)).

**`BitNet b1.58` Ternary Pretraining.** Native `1.58-bit` quantization-aware
pretraining mapping continuous latent weights onto $\{-1, 0, +1\}$ via `absmean`
scaling + `SubLN` + base-3 `5-trits-per-byte` (`1.60 bpw`) packing ([Ch. 314](ch314-ternary-bitnet-matryoshka-elastic-and-subspace-pretraining.md)).

**`BLT` (Byte Latent Transformer).** Tokenizer-free architecture that segments
raw UTF-8 bytes dynamically into variable-length patches whenever a lightweight
byte model's next-byte entropy spikes ([Ch. 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md)).

**`B_crit` (Critical Batch Size).** Token batch scale $B_{\text{crit}}(L) \approx B_{\text{noise}} = \text{tr}(\Sigma)/\|G\|^2$
beyond which doubling global batch size yields diminishing step-reduction
returns ([Ch. 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md)).

**`CompleteP`.** Joint width-and-depth parameterization scaling residual branch
multipliers as $L^{-\alpha}$ ($\alpha \in [1/2, 1]$) alongside $\mu$P width
rules so optimal learning rates transfer across both width $d$ and depth $L$
([Ch. 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md)).

**`CSM` (Conversational Speech Model).** Dual-autoregressive speech architecture
pairing a `12.5 Hz` semantic/text backbone with a fast depth decoder over `Mimi`
residual vector quantization (`RVQ`) codebooks ([Ch. 332](ch332-conversational-audio-csm-rvq-and-multilingual-asr.md)).

**Decision model (`System One` / `NIP-DEC`).** A calibrated model invocation
returning an explicit probability distribution over a finite typed choice or
score set rather than free-form text, served on `/v1/systemone` ([Ch. 9–23](ch009-text-becomes-a-model-request.md), [Ch. 215–225](ch215-fit-our-own-calibration.md)).

**`DFlash-2`.** Parallel block-diffusion speculative drafter predicting $B = 16$
future tokens simultaneously in one bidirectional forward pass conditioned on
fused multi-layer target features ([Ch. 324](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md), [Ch. 328](ch328-parallel-block-diffusion-dflash2-and-speculation-control.md)).

**`DiLoCo` (Distributed Low-Communication Training).** Outer-Nesterov / inner-
AdamW federated optimization synchronizing pseudo-gradients across WAN islands
or Pylons every $H \in [50, 500]$ local steps ([Ch. 272](ch272-bounded-training-windows-and-diloco.md), [Ch. 280](ch280-split-olmicro-across-a-pylon-swarm.md)).

**`DoReMi` / `RegMix`.** Proxy-model algorithms for optimizing pretraining
domain mixture weights—either via Group-DRO minimax excess loss (`DoReMi`) or
Dirichlet simplex regression onto validation loss (`RegMix`) ([Ch. 296](ch296-doremi-regmix-annealing-and-online-batch-selection.md)).

**`DualPipe` / `ZeroBubble`.** Pipeline-parallel schedules overlapping forward
and backward micro-batches bidirectionally across All-to-All MoE communication
(`DualPipe`) or splitting backward into activation $B$ and weight $W$ passes to
fill pipeline bubbles (`ZeroBubble`) ([Ch. 316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md)).

**`Engram` / `PLE` (Conditional N-Gram Lookup Memory).** $\mathcal{O}(1)$
multi-head prime-hashed token $n$-gram embedding tables gated by context hidden
states and kept host-`mmap`'d (`0 B` GPU VRAM) at inference ([Ch. 94](ch094-memory-by-lookup.md), [Ch. 299](ch299-hashed-ngram-embeddings-and-engram-conditional-memory.md), [Ch. 327](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md)).

**`EK-FAC` / `TRAK` Data Attribution.** Kronecker-factored eigenvalue-corrected
influence functions and random-projection gradient sketches measuring which
pretraining shards causally drive specific validation behaviors ([Ch. 291](ch291-data-attribution-influence-memorization-and-grokking.md)).

**`FAST` (Frequency-space Action Sequence Tokenization).** Compressing high-rate
(`50–200 Hz`) continuous robot motor chunks via Discrete Cosine Transform (`DCT-II`)
+ BPE into compact, jerk-free multimodal tokens ([Ch. 306](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md)).

**Feistel Streaming Shuffle.** Bijective 4-round cipher + cycle-walking that
permutes billions of pretraining sequences in $\mathcal{O}(1)$ RAM with instant
random-access mid-epoch resume ([Ch. 318](ch318-datacenter-fabrics-collectives-streaming-io-and-power-ops.md)).

**`ExposureLedger`.** Append-only cryptographic provenance registry enforcing
temporal split ordering and zero benchmark/canary/restricted-source leakage
across pretraining and post-training ([Ch. 247](ch247-outcomes-become-training-rows.md), [Ch. 334](ch334-deterministic-wasm-in-weights-and-clean-room-provenance.md)).

**Gated DeltaNet (`GDN`) & `WY` Form.** Linear-complexity recurrent mixer
updating matrix state $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$,
parallelized across sequence chunks on Tensor Cores/MXUs via the triangular `WY`
matrix representation ([Ch. 11](ch011-a-hybrid-sequence-model.md), [Ch. 42](ch042-deltanet-in-chunks.md), [Ch. 302](ch302-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md)).

**`GLQZ` / `QzCard`.** Psionic's signed quantization parity artifacts recording
full-vocabulary `KL` divergence, `Top-1` agreement, and router-margin regret
against golden `BF16` / `FP8` weights ([Ch. 101](ch101-mayas-recipe-v41-flash-on-one-card.md), [Ch. 329](ch329-glimmer-and-pg15a-surgical-null-space-lora.md)).

**`GSPO` + `Keep Routing`.** Group Sequence Policy Optimization using length-
normalized geometric sequence likelihood ratios paired with exact MoE routing
replay from rollout traces ([Ch. 331](ch331-post-training-at-scale-gspo-routing-replay-and-mopd.md)).

**Goldfish Loss & Ghost Clipping.** Deterministic context-hashed token masking
that suppresses verbatim passage regurgitation while preserving syntax/facts, and
$\mathcal{O}(1)$-memory two-pass per-sample norm clipping for `DP-SGD` ([Ch. 291](ch291-data-attribution-influence-memorization-and-grokking.md)).

**`ICP` (In-Context Pretraining) & `I-JEPA` / `V-JEPA 2`.** Packing bounded-similarity
`kNN` document walks to teach cross-document reasoning ([Ch. 293](ch293-synthetic-pretraining-corpora-verifiers-and-collapse-free-loops.md)),
and predicting masked target embeddings directly in latent representation space
without pixel reconstruction collapse ([Ch. 305](ch305-latent-thought-patch-autoregression-jepas-and-objectives.md)).

**Latent-Thought Recurrence & Patch-Level Training (`PLT`).** Variable-depth
looped hidden-state reasoning (`Huginn`/`Coconut`) and $P$-token pooled trunk
pretraining (`2x` Stage-1 FLOP savings) before token-level annealing ([Ch. 305](ch305-latent-thought-patch-autoregression-jepas-and-objectives.md)).

**`MatFormer` & `Minitron` / `Puzzle` NAS.** Nested Matryoshka FFN/width slicing
that ships multiple model sizes from one run ([Ch. 314](ch314-ternary-bitnet-matryoshka-elastic-and-subspace-pretraining.md)),
and activation-importance structured pruning + knapsack heterogeneous block-swap
search ([Ch. 322](ch322-model-upcycling-width-depth-growth-and-architecture-distillation.md)).

**IsoFLOP Parabola.** Empirical curve of validation loss vs. $\log N$ at fixed
compute budget $C \approx 6ND$, fitted via Huber regression to extrapolate
compute-optimal or inference-optimal $(N^*(C), D^*(C))$ ([Ch. 286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md)).

**`mHC` (Manifold-Constrained Hyper-Connections).** Multi-stream residual
architecture projecting cross-stream mixing matrices onto the Birkhoff polytope
of doubly stochastic matrices via Sinkhorn-Knopp iterations so spectral norm
stays $\le 1$ at arbitrary depth ([Ch. 93](ch093-many-residual-streams.md), [Ch. 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)).

**`MLA` (Multi-Head Latent Attention).** Compressing KV heads into a shared
low-rank latent $c_t^{KV}$ plus a narrow decoupled RoPE key, absorbing $W^{UK}$
into $W^Q$ and $W^{UV}$ into $W^O$ during inference ([Ch. 84](ch084-attention-through-a-latent.md), [Ch. 92](ch092-compressed-and-shared-attention.md), [Ch. 301](ch301-multi-head-latent-attention-and-native-sparse-attention.md)).

**`MOHAWK` Distillation.** Three-stage matrix-orientation, hidden-state, and
end-to-end KL distillation converting pretrained quadratic attention layers into
sub-quadratic SSM/Gated DeltaNet hybrids in `< 3%` pretraining FLOPs ([Ch. 322](ch322-model-upcycling-width-depth-growth-and-architecture-distillation.md)).

**`MOPD` (Multi-Teacher On-Policy Distillation).** Consolidating multiple domain
RLVR specialists into a single student via sparse `top-K + tail` KL on student-
generated rollouts ([Ch. 331](ch331-post-training-at-scale-gspo-routing-replay-and-mopd.md)).

**`MTP` (Multi-Token Prediction).** Sequential auxiliary causal modules
predicting $t+2, \dots, t+1+D$ during pretraining to densify supervision and
provide native self-speculative draft heads at inference ([Ch. 304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md), [Ch. 327](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md)).

**`Muon` & `SOAP`.** Matrix-aware optimizers orthogonalizing 2D momentum via
5-step BF16 Newton-Schulz polynomials (`Muon`) or running AdamW inside Shampoo's
Kronecker eigenbasis (`SOAP`) ([Ch. 124](ch124-adamw-and-explicit-precision.md), [Ch. 309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md)).

**`NSA` / `QSA` (Native / Qwen Sparse Attention).** Hardware-aligned hierarchical
sparse attention combining compressed-block token pooling, top-$k$ block
selection shared across GQA query groups, and local sliding windows ([Ch. 86](ch086-sparse-attention-and-shared-layers.md), [Ch. 301](ch301-multi-head-latent-attention-and-native-sparse-attention.md), [Ch. 327](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md)).

**`Null(U)` Surgical LoRA (`PG15A`).** Mid-layer attention adapter right-
projected onto the orthogonal complement $I - U^\top U$ of benign + genuine-harm
subspaces so false refusals drop without capability drift or safety regressions
([Ch. 329](ch329-glimmer-and-pg15a-surgical-null-space-lora.md)).

**`PJRT` & `StableHLO`.** OpenXLA's C plugin runtime interface (`libtpu.so`) and
portable MLIR tensor operation set emitted directly from Coax for Cloud TPUs
([Ch. 330](ch330-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md)).

**Pylon.** An opted-in compute provider node advertising cryptographically
pinned model/stage capabilities and serving encrypted jobs over Nostr (`NIP-PYLON`)
with replay verification and settlement ([Ch. 24–27](ch024-a-pylon-answers-decisions.md), [Ch. 186–199](ch186-split-a-model-into-stages.md), [Ch. 238](ch238-pay-for-verified-work.md)).

**Quarantine Optimizer.** Three-slot checkpoint lineage state machine
(`canonical → quarantine → promoted`) requiring multi-gate clearance before any
decentralized or post-trained update replaces the active model ([Ch. 274](ch274-the-quarantine-optimizer.md)).

**`#ref_of` Twin.** A pure `#effects(computes)` scalar Coax procedure paired
with a tiled GPU/SIMD kernel for automated differential boundary verification.

**`RHT` (Random Hadamard Transform).** Multiplying activation/gradient blocks by
$s \cdot H_{16}$ ($s \in \{\pm 1\}^{16}$) before `FP4`/`FP8` quantization to
spread channel outliers into Gaussian-like marginals with exact orthogonality
$(H D_s)^\top (H D_s) = I$ ([Ch. 313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md)).

**Rotational Equilibrium (`Kosson` Law).** Steady-state balance between outward
orthogonal gradient steps and inward weight decay on normalized weights, fixing
equilibrium RMS $\omega^* = u\sqrt{\eta/(2\lambda)}$ and angular step velocity
$\Delta\theta^* = \sqrt{2\eta\lambda}$ ([Ch. 307](ch307-initialization-rotational-equilibrium-warmup-and-sharpness.md)).

**`SuperBPE`.** Two-stage BPE curriculum learning subwords within whitespace
pre-tokens up to $V_1$, then lifting the whitespace constraint up to $V$ to form
multi-word superword tokens that cut sequence length by $20\text{–}33\%$ ([Ch. 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md)).

**Three-Digest Suite & Unverifiable Verdict.** Pinning every benchmark by
`(cases_sha256, scorer_sha256, policy_sha256)` and returning `unverifiable`
whenever a candidate's delta falls inside the task-clustered bootstrap noise
floor ([Ch. 239–241](ch239-a-suite-is-three-digests.md)).

**`TTT` & `Titans` Neural Memory.** Sequence mixers whose hidden state is itself
a fast weight matrix or deep MLP updated via inner-loop gradient descent with
momentum and decay during forward sequence processing ([Ch. 302](ch302-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md)).

**`USP` (Unified Sequence Parallelism).** 2D context parallelism factoring
`CP = Ulysses (intra-node NVLink all-to-all) × Ring (inter-node IB/ICI P2P)` for
million-token training ([Ch. 319](ch319-long-context-systems-varlen-packing-kv-offload-and-million-token-training.md)).

**`UniMax` Multilingual Allocation.** Closed-form water-filling sampler that caps
high-resource language epochs at $E_{\max}$ while maximizing uniform coverage
across low-resource languages without tail memorization ([Ch. 292](ch292-multilingual-cross-script-structured-and-temporal-pretraining.md)).

**`WSD` (Warmup-Stable-Decay).** Horizon-free learning-rate schedule holding peak
LR constant across $80\text{–}90\%$ of pretraining so arbitrary-budget cooldown
branches (`1 - sqrt(u)` decay + high-quality data annealing) can fork at any
checkpoint ([Ch. 310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md), [Ch. 321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md)).
