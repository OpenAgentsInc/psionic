# `#1185` (`P3`) 3-Specialist `MOPD` Consolidation, Stage 6 `blk.40.nextn` MTP, `imatrix` / `--lora` Export, & Cloud TPU `v6e-8` Receipt

Implementation, zero-survivor `#authority` mutation audit, zero-Python C11/C++ consolidation/export pipeline, and live **Cloud TPU Trillium (`v6e-8`, `TPU v6 lite`)** 3-specialist training & top-128 sparse teacher cache receipts for [`OpenAgentsInc/psionic#1185`](https://github.com/OpenAgentsInc/psionic/issues/1185).

- **Date:** 2026-12-07 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1185`](https://github.com/OpenAgentsInc/psionic/issues/1185) (`P3`, Milestone `M5` & Stage 6)
- **Related Docs:** [Post-Training Overview](README.md) · [Desktop-Bench 250 Baseline](desktop-bench-baseline.md) · [Terminal-Bench 2.0 Baseline](terminal-bench-baseline.md) · [Cloud TPU Qwen4 Spec](tpu-qwen4.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md)

---

## 1. `#authority` `distill.coax` Consolidation, Stage-6 MTP, & `imatrix` Planner (`0` Surviving Mutants)

Implemented [`psionic/lib/post-train/distill.coax`](../../lib/post-train/distill.coax) (`#authority;`) and wired into [`psionic/lib/post-train/mod.coax`](../../lib/post-train/mod.coax) and [`psionic/platform/qwen4-train-coax.coax`](../../platform/qwen4-train-coax.coax):

| Component (`distill.coax`) | Enforced Invariants | Verification Command & Receipt |
| --- | --- | --- |
| **4-Teacher `MOPD` Domain Router & Simplex Planner** (`ds_plan_domain_weights`, `ds_distill_mopd_token`) | Consolidates `Specialist 1` (SWE/fault-recovery), `Specialist 2` (Terminal/DevOps RLVR), `Specialist 3` (Coax/Effect-TS/Systems) + mandatory **`10%–15%` (`[0.10, 0.15]`) base `Qwen4-35B-A3B` replay** across general/math, long-context QSA, and multimodal `IMRoPE`; delegates to `#authority` `gm_mopd_combine_teachers` & `gm_mopd_sparse_kl` | `./coax/bin/coax test psionic/lib/post-train/distill.coax --pkg coax=coax/lib` → **`23 / 23` passed** (`#test` + `#forall`) |
| **Parameter-Space `MoE-LoRA` Consolidation & Student Drift Audit** (`ds_consolidate_lora_params`, `ds_audit_mopd_student`) | Convex 3-specialist parameter initialization (`0.0 <= w1 + w2 + w3 <= 1.0`, implicit `1 - sum` zero-delta base anchor), finite checks, domain noise-floor non-regression vs each specialist, and `<= 0.5%` general/math/vision drift cap | `./coax/bin/coax test psionic/platform/qwen4-train-coax.coax --pkg coax=coax/lib` → **`273 / 273` passed** |
| **Stage 6 `blk.40.nextn` MTP Gate, 2D `--lora` Fusion, & `imatrix` Export Planner** (`ds_eval_mtp_stage6`, `ds_plan_fused_serve_lora`, `ds_compute_imatrix`, `ds_plan_tier_export`) | Enforces `frozen_trunk_intact`, `parity_exact_match`, `draft_k >= 2`, coding `avgAccept / draft_k >= 0.72` (`speedup > 1.0`); prescales per-pair `rsLoRA` `alpha / sqrt(r)` into `lora_b` for 2D `psionic-qwen4-serve --lora` GGUF v3 loading; normalizes per-channel $E[x^2]$ `imatrix` (`>= 64` tokens, coding + Coax + general/multimodal coverage) across `UD-IQ2_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`, and `MoE-LoRA` | `./coax/bin/coax mutate psionic/lib/post-train/distill.coax --pkg coax=coax/lib --changed origin/main` → **`347 mutants, 335 killed, 0 survived, 12 marked equivalent`** |

---

## 2. Zero-Python Consolidation, Stage-6 MTP, 2D `--lora` GGUF, & Whole-Program StableHLO Runtime

Updated [`psionic/lib/tpu/qwen4-train-graph.coax`](../../lib/tpu/qwen4-train-graph.coax), [`psionic/platform/tpu-qwen4-loader.{h,c}`](../../platform/tpu-qwen4-loader.h), [`psionic/platform/qwen4-tpu-train.cc`](../../platform/qwen4-tpu-train.cc), [`psionic/platform/qwen4-cli.c`](../../platform/qwen4-cli.c), and [`psionic/tests/qwen4_tpu_train_test.cc`](../../tests/qwen4_tpu_train_test.cc):

1. **Whole-Program Cloud TPU StableHLO Graph (`qwen4-train-graph.coax`, `33 / 33` checks PASS):**
   - Exact max-stabilized vocab-sharded log-sum-exp cross-entropy + top-128 `MOPD` sparse teacher KL + reverse-mode VJP cotangent (`qwen4_chunked_ce_mopd_fwd_bwd`),
   - Disaggregated `GSPO + Keep Routing (R3)` sequence-ratio objective with StableHLO v1.27.1 `operand_batching_dims = [0]` gather and clamped Schulman `k3` KL (`qwen4_gspo_seq_loss_fwd_bwd`),
   - Live `MoE-LoRA` ragged-dot forward residual + VJP and Stage-6 frozen-trunk `blk.40.nextn` `rsLoRA` VJP (`psionic_qwen4_mtp_stage6_step`).
2. **Zero-Python Checkpoints, 2D `--lora` Fusion, & `imatrix` GGUF Export (`tpu-qwen4-loader.c`, `qwen4-tpu-train.cc`, `qwen4-cli.c`):**
   - `pt_qwen4_consolidate_loras`, `pt_qwen4_export_serve_lora_gguf` (fuses split `attn_qkv_gate` `[q, k, v, z]` & `mtp.layers.0` into exact `428` 2D `.lora_a`/`.lora_b` GGUF pairs = `856` tensors loadable directly by `psionic-qwen4-serve --lora` & `psionic-qwen4-cli --lora` against `Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`), and `pt_qwen4_export_imatrix_gguf`,
   - Added `--lora`, `--lora-ref`, `--lora-scale`, and 64-item full-vocabulary `248,320`-way `--qz-eval` (`KL` + `top1_agreement`) to `psionic-qwen4-cli`,
   - Verified `qwen4_tpu_train_test` (**all 7 suites PASS**: `0 B` HBM leak, bit-identical `SIGTERM` Spot resume, `0`-bit Stage-6 trunk invariance, `2.98e-08` fused 2D `--lora` equivalence).

---

## 3. Live Cloud TPU Trillium (`v6e-8`) 3-Specialist Training Receipts (`gs://.../runs/p3-mopd/`)

Executed live on Spot Cloud TPU `v6e-8` (`TPU v6 lite`, `us-east1-d`, `8` chips, `base_sha256: 8609e10dd3a0223dc589d3b7bec20522882bc3a007af3910163aabeef5ee32cd`, `ple_host_mmap_bytes: 40,960,917,504`, `ple_tpu_hbm_bytes: 0`, `live_hbm_leak_bytes: 0`, `--budget-usd-cents 500`), with receipts archived in `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/runs/p3-mopd/`:

| Stage (`oa-q4-p3-1185-r7`) | Mode & Graph | Steps (`seq_cap = 4096`) | Compile (`exec_cache_hit`) | Steady-State Step / `tok/s` | Loss Trajectory (`step 1 -> 16`) | Trained `lora_sha256` & Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| **Specialist 1 (`SWE & Fault-Recovery`)** | `sft` (`psionic_qwen4_sft_mopd_step`, `19` trajs) | `16 / 16` | `4,301.36 ms` (`false`) | `37.43 ms` (**`109,417 tok/s`**; `78,471 tok/s` mean) | `18.206966 -> 17.715546` (`gnorm: 3.08e6 -> 1.19e6`) | `fd7b1fbb258aa4660315f5a7e5d355c16222f07d074d65489432500f1b81ad5a` (`spec1_receipt.json`) |
| **Specialist 2 (`Terminal / DevOps RLVR`)** | `gspo --keep-routing` (`psionic_qwen4_gspo_step`, `53` trajs) | `16 / 16` | `2,125.19 ms` (`false`) | `39.47 ms` (**`103,778 tok/s`**; `61,500 tok/s` mean) | Per-bin descent (`2,092,248 -> 2,084,663`, `gnorm: 3.14e6 -> 8.38e5`) | `96f746b7c48a4a3980ea03b76ada89c165f26c8dcb59759a70a0fc55f800ef1b` (`spec2_receipt.json`) |
| **Specialist 3 (`Coax #authority & Systems`)** | `sft` (`psionic_qwen4_sft_mopd_step`, `19` trajs) | `16 / 16` | **`15.55 ms` (`true`)** | `37.35 ms` (**`109,670 tok/s`**; `78,538 tok/s` mean) | **`18.353777 -> 16.616385`** (`gnorm: 3.19e6 -> 1.13e6`) | `30ed2882ea2174b95e071815fbc8ef9ba6ff03e44d2d8a1f12831bcd6d74519c` (`spec3_receipt.json`) |
| **4-Teacher Top-128 Sparse Logit Cache (`[4d]`)** | `vocab_proj` (`248,320` vocab sharded across `8` chips + OpenMP top-128) | `4 / 4` teachers (`spec1`, `spec2`, `spec3`, `base` `11.63%` replay) | `true` (`.pjrt` disk cache) | `24 MiB` (`768 B/tok`) per teacher | `ok: true`, `hbm_leak_bytes: 0` across all 4 teachers | Spot `1200s` SSH cap hit during `[4e]` safetensors consolidation load; VM `oa-q4-p3-1185-r7` auto-deleted (`0` active TPU VMs, `$0.00/hr`) |

---

## 4. Remaining Acceptance Items Keeping `#1185` Open

Per [`AGENTS.md`](../../../AGENTS.md) engineering honesty rules, `#1185` remains open for the final end-to-end export and multi-hour benchmark gates:

1. **Finish `[4e]` + `[4f]` Export Window on Spot `v6e-8`:** Skip saving/parsing `8.5 GB` `optimizer_adamw.safetensors` on non-resumed specialist checkpoints (only `adapter_model.safetensors` is needed for `--consolidate-ckpt`) so `[4a]`–`[4f]` (`qwen4-p3-mopd-serve-lora.gguf` + `qwen4-p3-imatrix.gguf`) complete well inside a single `< 10 min` Spot `v6e-8` window.
2. **Full Live Quantized Tier & Benchmark Promotion Gate (`oa-quarantine-gate.coax`):**
   - Run `#1179` `--qualify-json` (`P1–P6` incl. `mmproj`), `--mtp-parity-test`, and `--bench-suite` (`draft_k = 2` coding `avgAccept >= 72%`) against `qwen4-p3-mopd-serve-lora.gguf` on Apple M5 Max (`Q4_K_M`), `coderos-4080` (`UD-IQ2_XS`), and a staged `Q8_0` trunk GGUF,
   - Run 10-task `Harbor` `Terminal-Bench 2.0` (`oa-harbor-opencode.py`, verifying `>= +8.0` abs percentage points over `5 / 10 = 50.0%` stock baseline) and 250-task `oa-desktop-bench.coax` (`Q4_K_M` `203 / 250` & `UD-IQ2_XS` `185 / 250` baselines), and commit the `promoted` verdict from `coax/web/tool.sh psionic/tools/oa-quarantine-gate.coax`.
