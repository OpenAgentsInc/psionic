# 326. End-to-end frontier pretraining blueprint: from 100M proxy ladder to flagship

> **Status: unimplemented — design draft.** This capstone chapter synthesizes
> [chapters 285–325](ch285-scaling-laws-isoflop-and-compute-allocation.md)
> into one unified, end-to-end execution runbook for building an open-weight
> frontier foundation model from raw bytes to shipped quantized/speculative
> bundles — specifying the 4-tier proxy ladder, concrete architecture defaults,
> compute/data budget splits, a worked `240B-A22B` cluster/storage/power Bill of
> Materials, and seven hard Go/No-Go gates (`G0`–`G6`). No flagship
> multi-trillion-token run is claimed here.

Every individual mechanism in [Parts XXX–XXXVI](ch285-scaling-laws-isoflop-and-compute-allocation.md)
solves one piece of the puzzle. In practice, frontier pretraining succeeds or
fails on **integration discipline**: locking every decision at the cheapest
possible proxy scale so the flagship run (`88%` of total project budget) is a
boring, deterministic execution of already-proven equations.

## 1. The canonical open-frontier baseline architecture (2026–2027 reference)

Combining our hardware, optimizer, memory, and scaling analyses across
[chapters 297–320](ch297-modern-tokenizers-superwords-and-ngram-embeddings.md)
yields a clean, battle-tested reference architecture for a flagship model (e.g.
`~200B–400B` total / `~20B–32B` active parameters, or scaled down proportionally
to `35B-A3B` local/workstation class):

- **Tokenizer & Conditional Lookup ([298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md), [299](ch299-hashed-ngram-embeddings-and-engram-conditional-memory.md)):**
  `V = 131,072` (`128 × 1024` aligned) two-stage **SuperBPE** with single-digit
  splitting, lossless UTF-8 byte fallback, untied embeddings, and **Engram**
  hashed `(2, 3)`-gram conditional memory (`~15–20%` of sparse parameter budget)
  at early-mid layers (`2` and `14`) with RMSNorm context gating.
- **Sequence Mixer ([301](ch301-multi-head-latent-attention-and-native-sparse-attention.md), [302](ch302-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md)):**
  Either pure **MLA** (`d_c = 512, d_r = 64, d_h = 128` + NSA sparse selection
  for `>= 128k` stages) **or** a **`3:1` Hybrid** (`3` chunkwise WY **Gated
  DeltaNet** layers per `1` full **MLA / GQA-8** layer with NoPE/YaRN), giving
  `25x–60x` smaller KV cache than MHA with exact long-range recall.
- **FFN & Depth Topology ([304](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)):**
  Fine-grained SwiGLU MoE (`128`–`256` routed experts + `1`–`2` always-active
  shared experts, `top-8` sigmoid routing with **auxiliary-loss-free dynamic
  biases** + node-limited routing), **QK-Norm**, **Peri-LN / 4-lane Birkhoff mHC**,
  output z-loss (`1e-4`), and **`D = 2` sequential MTP** heads.
- **Optimization & Parameterization ([309](ch309-muon-shampoo-soap-and-second-order-preconditioning.md), [310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md)):**
  **CompleteP** ($\alpha = 1.0$) + **Moonlight RMS-matched Muon** on all 2D
  hidden trunk/expert matrices + **AdamW** ($\beta_1 = 0.9, \beta_2 = 0.95$) on
  embeddings/LM head/norms + sparse AdamW on Engram tables, under a **WSD**
  schedule (`1 - sqrt(u)` cooldown) with independent weight decay and batch-size
  warmup tracking $B_{\text{crit}}$.
- **Precision & Kernels ([313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md), [316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md), [317](ch317-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md)):**
  Online `1×128` / `128×128` block-scaled **FP8** (or **NVFP4** + 16-wide RHT on
  Blackwell) with 4-tile FP32 promotion, Philox-SR master updates, chunked fused
  linear cross-entropy, **DualPipe + DeepEP** (`TP = 1` or `2` intra-node),
  `< 2s` host-DRAM async checkpoints, ZClip/EMA rollback, and 250-step matmul
  **SDC canaries**.

## 2. Compute & budget allocation across the 4-tier proxy ladder (`100%` total)

Never spend `100%` of compute on one heroic run. Allocate **`~12%` of total
compute** to de-risking every single equation on a strict 4-rung proxy ladder,
reserving **`~88%`** for the flagship Stage 1 → Mid-Train → Multi-Branch Cooldown:

| Ladder Rung | Active / Total Scale | Tokens | Share of Total Compute | Purpose & Locked Decisions |
| :--- | :---: | :---: | :---: | :--- |
| **Rung 0 (Sanity & Ablations)** | `30M / 120M` | `3B–10B` | `~0.2%` | 512-run **RegMix** simplex sweep, tokenizer fertility & SuperBPE BPB check, CompleteP + Rotational Equilibrium check ([307](ch307-initialization-rotational-equilibrium-warmup-and-sharpness.md)), 25-bug pre-flight suite ([325](ch325-pretraining-forensics-silent-bugs-determinism-and-reproducibility-audits.md)). |
| **Rung 1 (Architecture & Mix)** | `150M / 800M` | `30B–100B` | `~1.3%` | Lock DoReMi/RegMix Stage 1 weights, Muon+CompleteP $\eta_{\text{base}}^*$, MoE-vs-Engram $\rho^*$, FP8/NVFP4 parity (`< 0.003` nat gap vs BF16). |
| **Rung 2 (IsoFLOP & Transfer)** | `600M / 4B` | `150B–400B` | `~3.5%` | Fit 5-tier **isoFLOP** parabolas ([286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md)), Stage 1+2 downstream sigmoid forecasts ([287](ch287-downstream-predictability-and-pretraining-vs-test-time-compute.md)), verify zero-shot CompleteP $\eta^*$ transfer! |
| **Rung 3 (Canary Dress Rehearsal)** | `2.5B / 20B` | `500B–1T` | `~7.0%` | Full end-to-end dress rehearsal of Stage 1 → `128k` Mid-Train → Multi-Branch WSD Cooldown + QAT + DFlash drafter; verify held-out BPB hits Rung-2 isoFLOP prediction within `±0.015` nats! |
| **Rung 4 (Flagship Run)** | **Target (`20B–32B` act)** | **`10T–20T`** | **`~88.0%`** | Zero new inventions allowed: execute exact transferred config (`75%` Stage 1, `10%` Mid-Train `64k→1M`, `3%` Multi-Branch Cooldown + QAT + Soup). |

## 3. Seven hard Go / No-Go execution gates (`G0` → `G6`)

Every transition requires a signed machine-generated JSON receipt (`promoted == true`):

1. **`G0` — Corpus & Tokenizer Freeze ([289–298](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md), [293–312](ch293-synthetic-pretraining-corpora-verifiers-and-collapse-free-loops.md)):**
   100% shard SHA-256 manifest pinned; MinHash + SemDeDup + PII + 13-gram/semantic
   decontamination verified; SuperBPE lossless UTF-8 round-trip + cross-lingual
   fertility `<= 1.8x` passed; dimensions pass `audit_silicon_shapes` ([320](ch320-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md)).
2. **`G1` — Pre-Flight & Coordinate Invariance ([307](ch307-initialization-rotational-equilibrium-warmup-and-sharpness.md), [310](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md), [325](ch325-pretraining-forensics-silent-bugs-determinism-and-reproducibility-audits.md)):**
   All 25 silent-bug traps pass; CompleteP feature-update RMS stays flat within
   `±20%` from `256d` to target `d`; deterministic resume diff `== 0.0`.
3. **`G2` — IsoFLOP & Forecast Lock ([286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md), [287](ch287-downstream-predictability-and-pretraining-vs-test-time-compute.md)):**
   Rung 3 empirical BPB lands inside the 95% confidence band predicted from
   Rungs 0–2, locking flagship $(N_{\text{act}}, N_{\text{tot}}, D)$ and forecasted
   downstream accuracy targets *before* Rung 4 begins.
4. **`G3` — 24-Hour Cluster Burn-In, MFU & SDC Audit ([316](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md), [317](ch317-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md)):**
   Full target world size sustains `>= 48%` BF16-equiv MFU (or `>= 40%` FP8/NVFP4
   MFU), `< 2s` async checkpoint stall, clean automated node-kill elastic recovery,
   and `100%` clean matmul SDC canary quorum across all GPUs.
5. **`G4` — Stage 1 WSD Plateau Monitoring ([313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md), [324](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md)):**
   Live 8-bucket BPB tracks the predicted power-law curve within `±0.02` bits/byte;
   expert max/mean load stays `< 1.15x`; `0` unresolved attention-entropy or
   logit-drift alarms; periodic TopK SAE & circuit emergence checks healthy.
6. **`G5` — Mid-Training `64k → 1M` Extension ([321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md), [319](ch319-long-context-systems-varlen-packing-kv-offload-and-million-token-training.md)):**
   RULER / multi-needle retrieval exceeds `95%` across all depth deciles up to
   target context while `4k` code/math BPB shows `<= 0.005` regression.
7. **`G6` — Multi-Branch Cooldown, QAT, DFlash Drafter & Clean Sign-Off ([313](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md), [324](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md), [321](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md)):**
   Fork 3–4 specialized `1 - sqrt(u)` cooldown branches (STEM/Math, Systems/Agentic
   Code, General/Multilingual, Long-Context) + cooldown `NVFP4`/`INT4` QAT, merge
   via SLERP/TIES soup, co-train a lightweight **DFlash / EAGLE-3** speculative
   drafter (`>= 3.0` mean accepted tokens, `0.0` greedy drift), pass post-hoc
   exchangeability + Min-K%++ contamination forensics, and publish deterministic
   content-addressed BEP-52 model-pack torrents!

```jai
FlagshipRunbookManifest :: struct {
    project_slug:        string;
    corpus_manifest_sha: [32]u8;
    tokenizer_sha:       [32]u8;
    gates_passed_mask:   u8;       // bits 0..6 for G0..G6 (0x7f == all 7 passed!)
    predicted_final_bpb: f64;
    measured_final_bpb:  f64;
    qat_bpb_delta:       f64;      // must be <= 0.012 bits/byte vs BF16 soup
    drafter_mean_accept: f32;      // >= 3.0 tokens/step
    decontam_min_p_val:  f64;      // permutation test p >= 0.05 across held-out suites
}

validate_flagship_promotion :: (m: FlagshipRunbookManifest) -> bool {
    if m.gates_passed_mask != 0x7f { return false; }                     // all G0..G6 mandatory
    if m.measured_final_bpb > m.predicted_final_bpb + 0.020 { return false; }
    if m.qat_bpb_delta > 0.012 { return false; }
    if m.drafter_mean_accept < 3.0 { return false; }
    if m.decontam_min_p_val < 0.05 { return false; }
    return true;
}
```

## 4. Worked flagship Bill of Materials (`240B-A22B` on `15T` tokens)

To ground every formula across [Parts XXX–XXXVI](ch285-scaling-laws-isoflop-and-compute-allocation.md)
in concrete physical numbers, here is the complete capacity, network, storage,
wall-clock, and power sizing for a **`240B`-total / `22B`-active** hybrid MoE +
Engram flagship trained on **`D = 15 × 10^12` tokens**:

1. **Compute Budget (`C ≈ 6 N_act D + attention`):**
   - Dense-equivalent trunk + MTP compute: $6 \times (22 \times 10^9) \times (15 \times 10^{12}) = \mathbf{1.98 \times 10^{24}\text{ FLOPs}}$
     (`+ ~0.18 × 10^24` FLOPs for `64k -> 1M` mid-training + proxy ladder = **`2.16 × 10^24` total project FLOPs**).
2. **Cluster Wall-Clock Time:**
   - **On `2,048 × NVIDIA B200` (`4,500 TFLOPS` FP8 peak, conservative `38%` sustained FP8 MFU = `1,710 TFLOPS`/GPU = `3.50 EFLOPS` cluster):**
     $\frac{2.16 \times 10^{24}}{3.50 \times 10^{18}} = 617,140\text{ s} \approx \mathbf{7.14\text{ days}}$ net compute (`~8.0 days` including checkpoints, evals, and `< 3%` failover margin!).
   - **On `4,096 × NVIDIA H100` (`1,979 TFLOPS` FP8 peak, `42%` sustained FP8 MFU = `831 TFLOPS`/GPU = `3.40 EFLOPS` cluster):**
     **`~7.35 days`** net compute (`~8.5 days` wall-clock).
3. **Static HBM Footprint (`240B` total params across `EP = 64 × PP = 8 × DP = 4`):**
   - Weights (`BF16` master w/ Philox-SR = `480 GB`) + `FP8` Muon/AdamW moments (`~320 GB`) = **`800 GB` total model+optimizer state**, sharded across `512` model-parallel ranks = **`only 1.56 GB/GPU`** (plus `~18 GB/GPU` Engram shard or host-pinned table), leaving **`> 160 GB/GPU` on B200** free for large `DualPipe` micro-batches and `1M`-context activations!
4. **Petabyte Storage Bill of Materials:**
   - Raw WARC / PDF / repo / synthetic staging lake (`~180T` raw tokens pre-dedup): **`~420 TB` Zstd-compressed** (`~1.4 PB` uncompressed).
   - Final deduplicated + classified + tokenized `15T` streaming `u32`/`u16` shards (`Feistel` `128 MiB` blocks): **`~32 TB` NVMe/object hot tier**.
   - Rolling checkpoints (`800 GB`/save, keeping every `1,000`-step milestone across `~1,800` global `8M`-token steps = `50` pinned milestones + `5` rolling full snapshots): **`~44 TB` durable object storage**.
5. **Facility Power & Energy:**
   - `2,048 × B200` (`~1.2 kW`/GPU incl. NIC/CPU/cooling @ `PUE = 1.15` = **`~2.83 MW` IT+cooling load**) × `192 hours` = **`~543 MWh` total electrical energy** (`~$43k` raw electricity at `\$0.08/kWh`, with GPU amortization dominating total run cost).

## Acceptance checks and independent evidence

- **Toy end-to-end `G0`–`G6` rehearsal (`5M → 25M → 100M` ladder on single GPU):**
  Executing all 7 automated gates in miniature verifies that Rung 0–1 isoFLOP +
  CompleteP predictions forecast the `100M` Rung-2 final BPB within `±0.025`
  bits/byte, multi-branch SLERP cooldown beats single-branch cooldown, QAT INT4
  stays within `+0.015` BPB of BF16, DFlash speculative verification matches
  greedy tokens `100.0%`, and `validate_flagship_promotion` rejects any manifest
  missing a single gate bit or exceeding BPB/QAT/decontamination tolerances.
  Part XXXVII ([chapters 327–334](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md))
  carries these pretraining primitives directly into Psionic's frontier
  production engines (`Qwen4-35B-A3B`, `DFlash-2`, `Muse-Glimmer-1.5 + PG15A`),
  Cloud TPU `StableHLO`/`PJRT` compilers (`Ergo` 1.1T), scale `GSPO + MOPD`
  post-training, `CSM` dual-AR speech, post-quantum tensor manifests, and
  deterministic `Wasm` in weights.
