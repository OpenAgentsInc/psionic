# `#1185` (`P3`) 3-Specialist `MOPD` Consolidation, Stage 6 `blk.40.nextn` MTP, `imatrix` / `--lora` Export, & Quarantine Release Gate Receipt

Implementation, zero-survivor `#authority` mutation audit, zero-Python C11/C++ consolidation/export pipeline, bounded `< 12 min` **Cloud TPU Trillium (`v6e-8`, `TPU v6 lite`)** end-to-end training & export receipt, and live **250-task `oa-desktop-bench`** + **10-task `Harbor` `Terminal-Bench 2.0`** + **`#authority` `oa-quarantine-gate.coax`** evaluation for [`OpenAgentsInc/psionic#1185`](https://github.com/OpenAgentsInc/psionic/issues/1185).

- **Date:** 2026-12-07 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1185`](https://github.com/OpenAgentsInc/psionic/issues/1185) (`P3`, Milestone `M5` & Stage 6 — **remains open in `Quarantine`** pending Gate 2 `K=2` `>= 72%` MTP acceptance, `N >= 30` Wilson lower-bound power, and standalone `imatrix`-requantized `UD-IQ2_XS` / `Q8_0` trunk export)
- **Related Docs:** [Post-Training Overview](README.md) · [Desktop-Bench 250 Baseline](desktop-bench-baseline.md) · [Terminal-Bench 2.0 Baseline](terminal-bench-baseline.md) · [`v1` MoE-LoRA TPU Receipt](tpu-moe-lora-run-v1.md) · [Cloud TPU Qwen4 Spec](tpu-qwen4.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md)

---

## 1. `#authority` `distill.coax` & `quarantine-gate.coax` (`0` Surviving Mutants) + Signed Lineage Pins

Implemented [`psionic/lib/post-train/distill.coax`](../../lib/post-train/distill.coax) (`#authority;`) and [`psionic/lib/post-train/quarantine-gate.coax`](../../lib/post-train/quarantine-gate.coax) (`#authority;`), wired into [`psionic/tools/oa-quarantine-gate.coax`](../../tools/oa-quarantine-gate.coax):

| Component | Enforced Invariants | Verification Command & Receipt |
| --- | --- | --- |
| **4-Teacher `MOPD` Domain Router & Simplex Planner** (`ds_plan_domain_teachers`, `ds_validate_batch_replay`) | Consolidates `Specialist 1` (SWE/fault-recovery), `Specialist 2` (Terminal/DevOps RLVR), `Specialist 3` (Coax/Effect-TS/Systems) + mandatory **`10%–15%` (`[0.10, 0.15]`) base `Qwen4-35B-A3B` replay** across general/math, long-context QSA, and multimodal `IMRoPE`; delegates to `#authority` `gm_mopd_combine_teachers` & `gm_mopd_sparse_kl` | `./coax/bin/coax test psionic/lib/post-train/distill.coax --pkg coax=coax/lib` → **`23 / 23` passed** (`#test` + `#forall`) |
| **Parameter-Space `MoE-LoRA` Consolidation & Student Drift Audit** (`ds_consolidate_lora_weights`, `ds_audit_student_vs_specialists`) | Convex 3-specialist parameter initialization (`0.0 < w1 + w2 + w3 <= 1.0`, implicit `1 - sum` zero-delta base anchor), finite checks, domain noise-floor non-regression vs each specialist, and `<= 0.5%` general/math/vision drift cap | `./coax/bin/coax test psionic/platform/qwen4-train-coax.coax --pkg coax=coax/lib` → **`273 / 273` passed** |
| **Stage 6 `blk.40.nextn` MTP Gate, 2D `--lora` Fusion, & `imatrix` Export Planner** (`ds_evaluate_stage6_mtp`, `ds_plan_fused_gguf_lora`, `ds_compute_imatrix`, `ds_plan_export_tier`) | Enforces `trunk_frozen && lm_head_frozen && mtp_trainable`, `parity_exact_match`, `draft_k >= 2`, coding `avgAccept / draft_k >= 0.72` (`speedup > 1.0`); prescales per-pair `rsLoRA` `alpha / sqrt(r)` into `lora_b` for 2D `psionic-qwen4-serve --lora` GGUF v3 loading; normalizes per-channel $E[x^2]$ `imatrix` (`>= 64` tokens, SWE + Coax + general/multimodal coverage) | `./coax/bin/coax mutate psionic/lib/post-train/distill.coax --pkg coax=coax/lib --changed origin/main` → **`347 mutants, 335 killed, 0 survived, 12 marked equivalent`** |
| **Ch 241 + Ch 274 `Quarantine` Release Gate** (`qg_evaluate_promotion`, `qg_quarantine_commit`, `oa-quarantine-gate.coax`) | Enforces Gates 1–5 (`P1–P6` smoke + `0` leaked `<think>`/`<tool_call>` markup, Stage-6 MTP `>= 72%` + lossless parity, tiered `QzCard` `KL` & `top1_agreement`, paired McNemar-Wilson gain + category non-regression + unscorable separation, and non-zero SHA-256 provenance + `ExposureLedger` decontamination) | `./coax/web/tool.sh psionic/tools/oa-quarantine-gate.coax --self-test` → **`{"mode":"self-test","ok":true}`** (`4 / 4` `#authority` checks pass) |

### Canonical SHA-256 Provenance & Suite Lineage Manifest

| Lineage Pin | Digest (`SHA-256` / Commit) | Verified Source |
| --- | --- | --- |
| `base_model_sha256` (`BF16` 33-shard master) | `8609e10dd3a0223dc589d3b7bec20522882bc3a007af3910163aabeef5ee32cd` | `gs://openagentsgemini-psionic-ergo-us/qwen4-35b-a3b-bf16/` (`rev 849378c8...`) |
| `base_q4_k_m_sha256` (Desktop 32 GB+ tier) | `fdd8d542bfaa85c471484cd7e3b0e86f06af1f606bb3649a71fc9d0d1329d49c` | `Qwen4-35B-A3B-Q4_K_M.gguf` (`34 GiB`, Apple M5 Max Metal 4) |
| `base_ud_iq2_xs_sha256` (Desktop 16 GB VRAM tier) | `e166d71f786c7570b5a0b10f0178d61596c840cedbfce531d8129fc770c51482` | `Qwen4-35B-A3B-UD-IQ2_XS-00001/00002.gguf` (`coderos-4080` RTX 4080 CUDA) |
| `exposure_ledger_sha256` (`5` protected suites) | `b102c0d197a4ad372e37a91319d9a936d641efbdb7850c033ef1682e106af67f` | `277` repos, `263` commits, `3,741` 13-grams, **`0` cross-suite or `pilot-v1` hits** |
| `cases_sha256` (`oa-desktop-bench`, `250` tasks) | `7c178e4e6522b3425186782436cc4bfeac11fe5951f852cab949423f2d97e10d` | `coax/web/tool.sh psionic/tools/oa-desktop-bench.coax --self-test` (`30/30` Ch 281 pass) |
| `scorer_sha256` (`oa-desktop-bench`) | `845218e934945907bf37176633ce4ac7d3dd6df1ea796e378229b511effdaa6a` | `#authority db_pin_suite` |
| `policy_sha256` (`oa-desktop-bench`, `effort=low`) | `3e35f6af5bea120eb44b5a7170126a67cf44baba876740a2be0cc74e7e1a4724` | `#authority db_pin_suite` |
| `terminal-bench@2.0` (`Harbor` 10-task slice) | `69671fbaac6d67a7ef0dfec016cc38a64ef7a77c` (`f25a5d4b...` suite pin) | `laude-institute/terminal-bench-2.git` |

---

## 2. Runtime & Trainer Fixes Landed in `#1185`

1. **Fast Non-Resumed Checkpoint I/O (`--no-save-optimizer` + `pt_qwen4_load_lora_weights_only`):**
   - Added `has_optimizer` metadata, `pt_qwen4_save_lora_safetensors_ex(..., save_optimizer)`, and `pt_qwen4_load_lora_weights_only` in [`psionic/platform/tpu-qwen4-loader.{h,c}`](../../platform/tpu-qwen4-loader.h) and [`psionic/platform/qwen4-tpu-train.cc`](../../platform/qwen4-tpu-train.cc), skipping serialization/SHA-256/reload of the `8.84 GB` `optimizer_adamw.safetensors` on non-resumed specialist/consolidation checkpoints while failing closed if `--resume` is requested on a weights-only checkpoint (verified in [`psionic/tests/qwen4_tpu_train_test.cc`](../../tests/qwen4_tpu_train_test.cc) Suite 7: **all 7 suites green, `0 B` HBM leak**).
   - Reduced the entire 9-invocation `[4a]`–`[4f]` Spot `v6e-8` pipeline (3 specialists + 4-teacher top-128 sparse cache + `MOPD` consolidation/distillation + Stage-6 frozen-trunk `blk.40.nextn` MTP + GGUF/`imatrix` export) to **`709 s` (`11 min 49 sec` < `12 min`)**.
2. **Lossless Zero-`B` Serve-LoRA Pruning & Fast-Path Preservation (`tpu-qwen4-loader.c`, `qwen4-metal.c`, `qwen4-cuda.c`):**
   - `pt_qwen4_export_serve_lora_gguf` and runtime `qwen4_session_load_lora` (Metal & CUDA) prune identically-zero `lora_b` pairs (`y + 0 * (A * x) == y`, preserving a 1-pair sentinel on all-zero parity adapters so `active_lora_id` stays observable), shrinking compact 2D serve adapters to `1.25 MiB` (`~2.6 MiB` GPU scratch) and keeping `Q8S4` / merged `QKV` / shared-expert `Q4S4` / GPU-chained MTP fast paths active on untouched projections.
3. **Apple Metal 4 Turbo `Q4S4`/`Q6S4` + 2D `--lora` Decode Fix (`qwen4-metal.c`):**
   - Fixed a `PM_ARG_VIEW` crash (`MTP chunk failed: argument 5: a view without a buffer`) in `encode_moe_layer` when Turbo `Q4S4`/`Q6S4` repacking evicted raw `L->ffn_{gate,up,down}_exps.buf` buffers while a 2D `--lora` (`s->n_lora_binds > 0 && !has_moe_lora`) was loaded; 2D `--lora` sessions now stay on `m4_moe_mm`.
4. **NVIDIA CUDA Detached-Pthread `CUcontext` Binding Fix (`cuda-host.c`):**
   - Added thread-local `pc_ensure_ctx()` (`cuCtxSetCurrent(g.context)`) across `pc_alloc`, `pc_free`, `pc_upload`, `pc_download`, `pc_fill`, `pc_stream`, `pc_event`, `pc_sync*`, `pc_memory`, `pc_kernel`, and `launch` so detached `pthread_create` HTTP workers in `psionic-qwen4-serve` (`POST /v1/lora`, `POST /v1/qualify`) never fail with `CUDA_ERROR_INVALID_CONTEXT` (`201`). Verified live on `coderos-4080` (`NVIDIA GeForce RTX 4080`, `sm_89`) via detached-pthread `pc_alloc`/`pc_upload`/`pc_download`/`pc_free` while preserving the live `:8093` daemon.

---

## 3. Complete Spot Cloud TPU Trillium (`v6e-8`) Training & Export Receipt (`709 s < 12 min`)

Executed end-to-end on ephemeral Spot Cloud TPU `v6e-8` (`oa-q4-p3-1185-r10`, `us-east1-d`, `TPU v6 lite`, `8` chips, `ple_host_mmap_bytes: 40,960,917,504`, `ple_tpu_hbm_bytes: 0`, `live_hbm_leak_bytes: 0` across all 9 invocations, `--budget-usd-cents 1500`), uploaded to **`gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/runs/p3-mopd/`**, and torn down immediately via exit `trap`:

| Stage (`oa-q4-p3-1185-r10`) | Mode & Graph | Steps (`seq_cap = 4096`) | Compile (`exec_cache_hit`) | Mean Step / `tok/s` | Loss Trajectory | Trained `lora_sha256` / Artifact `SHA-256` |
| --- | --- | --- | --- | --- | --- | --- |
| **`[4a]` Specialist 1 (`SWE & Fault-Recovery`)** | `sft --no-save-optimizer` (`19` trajs) | `16 / 16` | `4,152.79 ms` (`false`) | `52.45 ms` (`37.46 ms` warm; **`78,088.7 tok/s`**) | `18.206966 -> 17.666645` (`min 17.584747`) | `455690ca421fcb66f4f5a855c6dcde502e2d02e1498513a549a117365f61be53` (`spec1_receipt.json`) |
| **`[4b]` Specialist 2 (`Terminal / DevOps RLVR`)** | `gspo --keep-routing --no-save-optimizer` (`53` trajs, `1` overlong `<think>`) | `16 / 16` | `2,144.56 ms` (`false`) | `70.45 ms` (`42.23 ms` warm; **`58,142.1 tok/s`**) | `2,092,247.88 -> 2,084,829.12` (`gnorm: 3.14e6 -> 6.23e5`) | `d0ec5278a5c870fdd0a9f0503038845f1809dd6b508aca1c37af6ff67db3ad78` (`spec2_receipt.json`) |
| **`[4c]` Specialist 3 (`Coax #authority & Systems`)** | `sft --no-save-optimizer` (`19` trajs) | `16 / 16` | **`13.29 ms` (`true`)** | `51.12 ms` (`37.39 ms` warm; **`80,122.6 tok/s`**) | **`18.353777 -> 16.572924`** (`gnorm: 3.19e6 -> 1.63e6`) | `faa91baff4d98d517805d98086ee30ed1ffd16f8352e1d0dfbf46cf0c3279f30` (`spec3_receipt.json`) |
| **`[4d]` 4-Teacher Top-128 Sparse Cache** | `vocab_proj` (`248,320` vocab / `8` chips + OpenMP top-128) | `4 / 4` teachers (`11.63%` base replay) | `true` (`.pjrt` cache) | `768 B/tok` (`24 MiB`/teacher) | `ok: true`, `live_hbm_leak_bytes: 0` | Cached on `/mnt/ramdisk` for `[4e]` |
| **`[4e]` 4-Teacher `MOPD` Consolidation + Distillation** | `mopd --consolidate-ckpt` (`0.30, 0.30, 0.30` + `0.10` base anchor, `43` trajs) | `16 / 16` | `3,569.03 ms` (`false`) | `72.30 ms` (`45.23 ms` warm; **`56,655.9 tok/s`**) | **`17.601494 -> 12.945756` (min) / `14.446844` (step 16)** | `63e7814d6230acfc6d1054709fed4cfa7dacbe24a2e5d51cb5bd19357249e94d` (`mopd_receipt.json`) |
| **`[4f]` Stage 6 Frozen-Trunk `blk.40.nextn` MTP + Export** | `mtp-stage6 --init-lora-ckpt` (`43` trajs, `lr = 5e-5`) | `32 / 32` | `2,238.94 ms` (`false`) | `149.80 ms` (**`27,342.4 tok/s`**) | `218.3948 -> 180.4369` (step 6), then diverged to `1,068,809.62` (step 32; see §4.2) | `68c0579308196d39c4f5e9e393097c8699fbb4f6abb98c9215c6f857412640af` (`stage6_receipt.json`) |

### Exported GCS Artifacts (`gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/runs/p3-mopd/`) & Spend Receipt

- `qwen4-p3-mopd-moe-lora.gguf` (`1,511,538,816 B` BF16 3D+2D MoE-LoRA): `9089f75e57c5acdb8044ccb5e3b50e7a97ead5736d78c12153c5af73b7a297c1`
- `qwen4-p3-mopd-serve-lora.gguf` (`246,831,968 B` BF16 2D serve LoRA): `505724801dcd4bbab142dadb806c6c7c6b74d591960a43ffc9a496ad0c7b67b2`
- `qwen4-p3-mopd-serve-lora-compact.gguf` (`1,311,584 B` lossless zero-`B`-pruned 2D serve LoRA): `6da96a1242dd37c935bfccc5b184ff67752066ffe7575b0740f8b2f1e2a68d31`
- `qwen4-p3-imatrix.gguf` (`126,912 B`, `31,495` SWE + Coax + general/multimodal tokens): `1e445a8d99992091fc5d4254f974134aa34d4d56c5ee3daf2e766d98a1a42419`
- Specialist 2D serve adapters: `spec1_serve_lora.gguf` (`684348ea02ecbc4c03639f9c0f731569ebc8f08580289d2432dc0c6db4ece17e`), `spec2_serve_lora.gguf` (`786d91b0f99127175d22d23fd730f0011d6209610c5d380b9a466ef4b5ac5d47`), `spec3_serve_lora.gguf` (`52d98d033adeda3d35a7952441a3e92e873cf1e003167472af242f129be02660`)
- **Cloud TPU Spend & Teardown Verification:** Active `v6e-8` compute spend tracked by `tpu_pylon_eval_spend` across `[4a]`–`[4f]`: **`$1.69` (`169 cents`)** (`709 s` total SSH wall-clock `@ $8.80 / hr` = **`$1.73`**, cumulative session Spot spend **`< $2.50` <= `$15.00` ceiling**). Post-run `SSH_CONNECTION=1 gcloud compute tpus tpu-vm list` across `us-east1-d`, `us-central1-b`, `us-east5-b`, and `europe-west4-a`: **`0` active Qwen4 TPUs (`$0.00 / hr`)**.

---

## 4. Live Release Gate & Benchmark Evaluation Receipts

### 4.1 Gate 1 (`#1179` `--qualify-json` `P1–P6` incl. Multimodal `mmproj`) — **PASS**

Evaluated on Apple M5 Max (`psionic-metal`, `Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` + `mmproj-Qwen4-35B-A3B-BF16.gguf` + `--lora qwen4-p3-mopd-serve-lora-compact.gguf`):

- **Overall:** **`ok: true` (`elapsed_ms = 4,699.86 <= 90,000.0`)**, `allocated_mb = 25,864`, `ple_mmap_mb = 13,428` (`0.76%` estimator delta), **`0` leaked `<think>` / `<tool_call>` markup tags**:
  - `P1_ready_plain`: **`pass`** (`98.48 ms`, `"READY"`)
  - `P2_tool_call_emit`: **`pass`** (`930.70 ms`, `read_workspace_file({"path": "README.md", "max_lines": 50})`)
  - `P3_tool_roundtrip`: **`pass`** (`468.43 ms`, exact `PSIONIC_SENTINEL_9472` recovery)
  - `P4_thinking_hygiene`: **`pass`** (`1,375.22 ms`, `217 B` isolated reasoning, `"17 + 25 = 42"`)
  - `P5_vision_mmproj`: **`pass`** (`881.27 ms`, `"Red"` — `0.00%` multimodal `IMRoPE` degradation)
  - `P6_throughput_receipt`: **`pass`** (`785.65` prefill `tok/s`, **`69.55` decode `tok/s`**, `0.76 ms` warm prefix-cache TTFT)

### 4.2 Gate 2 (`Stage 6 blk.40.nextn` MTP Parity & Acceptance) — **FAILS `0.72` Floor (`0.6980`)**

- **`--mtp-parity-test` (`K = 1..4`):** **`exact_match = PASS` across all `K = 1..4`** (`0`-bit greedy target equivalence):
  - `K = 1`: `avg_accept = 0.939` (**`93.90%`**), `45.90 tok/s` (**`1.03×` speedup** over `44.75 tok/s` `K=0` base)
  - `K = 2`: `avg_accept = 1.396` (**`69.80%` per-draft-token**), `42.02 tok/s` (`0.94×` on short 128-tok single prompt; `67.75%` across all `250` `oa-desktop-bench` tasks vs `69.04%` stock `Q4_K_M`, `64.30%` on `--bench-suite` code / `51.60%` prose up from `42.85%` stock)
  - `K = 3`: `avg_accept = 1.646` (`54.87%`), `47.87 tok/s` (**`1.07×` speedup**)
  - `K = 4`: `avg_accept = 1.702` (`42.55%`), `50.47 tok/s` (**`1.13×` speedup**)
- **Root Cause:** Stage 6 `lr = 5e-5` reduced MTP top-128 KL loss on steps `1..6` (`218.39 -> 180.44`) before diverging on steps `7..32` (`-> 1,068,809.62`), and even stock `Q4_K_M` `K=2` measures `69.04%` (`< 72.0%` `QG_MTP_MIN_ACCEPT`). `#authority ds_evaluate_stage6_mtp` and `qg_check_gate2` therefore truthfully reject `K=2` with **`gate2_mtp_accept_low`**.

### 4.3 Specialist 1–3 vs Unified `MOPD` Student Audit & Gate 3 (`--qz-eval`)

Evaluated via `POST /v1/lora` hot-swap (`3.8–110.2 ms` swap latency) on `15`-task `oa-desktop-bench` domain slices plus 64-item full-vocabulary (`248,320`-way) `--qz-eval`:

| Adapter (`Q4_K_M` Trunk) | Domain Slice Score | `MOPD` Student vs Specialist | `--qz-eval` `kl_nats` (`64` items) | `--qz-eval` `top1_agreement` | General `16`-Item `top1` (`KL`) |
| --- | --- | --- | --- | --- | --- |
| **Specialist 1 (`SWE`, `0..14`)** | `13 / 15` (`86.67%`) | Student **`15 / 15` (`100.00%`, `+13.33 pp`)** | `0.040419` | `0.890625` (`57/64`) | `0.875000` (`0.032267`) |
| **Specialist 2 (`Python/Shell`, `170..184`)** | `12 / 15` (`80.00%`) | Student `11 / 15` (`73.33%`, `-6.67 pp`, 1 task; full `40`-task `python_shell` **`+5.00 pp`** over stock) | `0.030759` | `0.921875` (`59/64`) | `0.875000` (`0.034370`) |
| **Specialist 3 (`Coax #authority`, `45..59`)** | `9 / 15` (`60.00%`) | Student **`11 / 15` (`73.33%`, `+13.33 pp`)** | `0.036007` | `0.906250` (`58/64`) | `0.937500` (`0.045923`) |
| **Unified `MOPD` Student (`--lora-scale 1.0`)** | **All `250`: `210 / 250` (`84.00%`)** | **`+2.80 pp` over stock `203 / 250`** | `0.043496` | `0.890625` (`57/64`) | `0.875000` (`0.049469`) |
| **Unified `MOPD` Student (`--lora-scale 0.25`)** | — | Clears `q4_k_m` Gate 3 (`KL <= 0.06`, `top1 >= 0.95`) | **`0.034248`** | **`0.953125` (`61/64`)** | `0.937500` (`0.039555`) |
| **Unified `MOPD` Student (`--lora-scale 0.15`)** | — | **`0.00%` general & vision top-1 drift** | `0.040777` | `0.937500` (`60/64`) | **`1.000000`** (`0.037307`) |

### 4.4 Full `250`-Task `oa-desktop-bench` Scoreboard (`210 / 250 = 84.00%`, `+2.80 pp`, `0` Category Regressions)

Executed end-to-end via `coax/web/tool.sh psionic/tools/oa-desktop-bench.coax` (`effort = "low"`, `max_tokens = 640`, `MTP K=2`) against `psionic-qwen4-serve` (`--lora qwen4-p3-mopd-serve-lora-compact.gguf`):

| Category / Metric | Stock `Qwen4-35B-A3B-Q4_K_M` (`#1181`) | Unified `P3 MOPD` Student (`Q4_K_M` + `--lora`) | Delta (`MOPD` vs Stock) | Stock `UD-IQ2_XS` (`RTX 4080` `:8093` Ref) |
| --- | --- | --- | --- | --- |
| **Overall `pass@1` (`scorable = 250`, `unscorable = 0`)** | `203 / 250` (`81.20%`) | **`210 / 250` (`84.00%`)** | **`+7` tasks (`+2.80 pp`)** | `185 / 250` (`74.00%`; live `:8093` preserved, see §5.3) |
| **`repo_multiturn` (`0..44`)** | `43 / 45` (`95.56%`) | **`44 / 45` (`97.78%`)** | **`+1` (`+2.22 pp`)** | `44 / 45` (`97.78%`) |
| **`coax_authority` (`45..89`)** | `17 / 45` (`37.78%`) | **`20 / 45` (`44.44%`)** | **`+3` (`+6.67 pp`)** | `9 / 45` (`20.00%`) |
| **`systems_c11` (`90..129`)** | `39 / 40` (`97.50%`) | **`40 / 40` (`100.00%`)** | **`+1` (`+2.50 pp`)** | `30 / 40` (`75.00%`) |
| **`effect_ts` (`130..169`)** | `40 / 40` (`100.00%`) | **`40 / 40` (`100.00%`)** | `0` (`0.00 pp`) | `38 / 40` (`95.00%`) |
| **`python_shell` (`170..209`)** | `24 / 40` (`60.00%`) | **`26 / 40` (`65.00%`)** | **`+2` (`+5.00 pp`)** | `24 / 40` (`60.00%`) |
| **`fault_recovery` (`210..249`)** | `40 / 40` (`100.00%`) | **`40 / 40` (`100.00%`)** | `0` (`0.00 pp`) | `40 / 40` (`100.00%`) |
| **Total Completion / `<think>` Tokens** | `84,732` / `35,540` | **`83,683` / `34,633`** | **`-1.24%` / `-2.55%` tighter reasoning** | `71,789` / `24,051` |
| **Suite Prefix-Cache Hit (`cached / prompt`)** | `49.11%` (`107,158` multi-turn) | `48.63%` (`105,132 / 216,186`) | `-0.48 pp` | `49.31%` |
| **Receipt `values_sha256` (`db_summarize_run`)** | `8cf0f0d9...5ec192` | `819ff7ece354b75ecd45b5f905941de6c33bf0846863a3bed95d749b3ddedc88` | — | `e1f9d0d8...2d7bc88` |

### 4.5 Full `10`-Task `Harbor` `Terminal-Bench 2.0` Scoreboard (`6 / 10 = 60.0%`, `+10.0 pp` vs Stock, `+30.0 pp` vs Single-LoRA `v1`)

Executed with strict `--jobs 1 --harness opencode --reasoning-effort high --agent-timeout-multiplier 0.3` inside Rosetta 2 `linux/amd64` Docker containers against `psionic-qwen4-serve` (`--ctx-size 65536 --lora qwen4-p3-mopd-serve-lora-compact.gguf`):

| Task (`terminal-bench@2.0`) | Bucket | Stock `Q4_K_M` (`#1181`) | Single-Adapter `v1` (`#1184`) | Unified `P3 MOPD` Student (`#1185`) | `P3` ATIF / Capture Steps & Cache Hit |
| --- | --- | --- | --- | --- | --- |
| **`cancel-async-tasks`** | `other` (`7`) | `FAIL (0.0)` | `FAIL (0.0)` | **`PASS (1.0)`** *(+1 flip!)* | `6 / 6` steps, `64,188 / 71,787` (**`89.4%`**) |
| **`sanitize-git-repo`** | `git` (`1`) | `FAIL (0.0)` *(HTTP 400 `>65K`)* | `FAIL (0.0)` | **`PASS (1.0)`** *(+1 flip!)* | **`22 / 22` steps**, `369,240 / 414,764` (**`89.0%`**, `0` HTTP 400!) |
| **`fix-code-vulnerability`** | `other` (`7`) | `PASS (1.0)` | `PASS (1.0)` | **`PASS (1.0)`** | `16 / 16` steps, `166,694 / 179,105` (**`93.1%`**) |
| **`fix-git`** | `git` (`1`) | `PASS (1.0)` | `PASS (1.0)` | **`PASS (1.0)`** | `14 / 14` steps, `133,249 / 143,499` (**`92.9%`**) |
| **`log-summary-date-ranges`** | `other` (`7`) | `PASS (1.0)` | `PASS (1.0)` | **`PASS (1.0)`** | `6 / 6` steps (`161.7s`), `44,695 / 53,722` (**`83.2%`**) |
| **`openssl-selfsigned-cert`** | `other` (`7`) | `PASS (1.0)` | `FAIL (0.0)` | **`PASS (1.0)`** *(recovered vs `v1`!)* | `14 / 14` steps (`264.6s`), `136,896 / 146,304` (**`93.6%`**) |
| `build-pmars` | `build` (`2`) | `PASS (1.0)` | `FAIL (0.0)` | `FAIL (0.0)` *(unscorable under `--strict-atif-parity`)* | `23` ATIF / `24` captured at `270s` cap (`368,164 / 416,325` = **`88.4%`**) |
| `build-cython-ext` | `build` (`2`) | `FAIL (0.0)` | `FAIL (0.0)` | `FAIL (0.0)` | `24 / 24` steps, `458,771 / 479,913` (**`95.6%`**) |
| `git-multibranch` | `git` (`1`) | `FAIL (0.0)` | `FAIL (0.0)` | `FAIL (0.0)` | `14 / 14` steps, `174,800 / 184,462` (**`94.8%`**) |
| `regex-log` | `other` (`7`) | `FAIL (0.0)` | `FAIL (0.0)` | `FAIL (0.0)` | `3 / 3` steps, `27,650 / 35,283` (`78.4%`, `12,291` `<think>` tok) |
| **Aggregate (`10 / 10` `reward_valid`)** | — | **`5 / 10` (`50.0%`)** | `3 / 10` (`30.0%`) | **`6 / 10` (`60.0%`)** (**`+10.0 pp >= +8.0 pp`**; **`6 / 9 = 66.7%`** strict ATIF) | `1,944,347 / 2,125,164` (**`91.49%` prefix-cache hit**) |

---

## 5. `#authority` `oa-quarantine-gate.coax` Verdict & Remaining Items Keeping `#1185` Open

Evaluated via `./coax/web/tool.sh psionic/tools/oa-quarantine-gate.coax --input quarantine_input_p3.json`:

- **Primary Verdict (`draft_k = 2`, `moe_lora` `s = 1.0`):** **`verdict: "rejected"`**, `reason: "gate2_mtp_accept_low"`, `failed_gate: 2`, `promoted: false`, `lineage.active_sha256: "8609e10d...ee32cd"` (`generation: 1` preserved cleanly in Ch 274 `Quarantine`).
- **Gate-4 Isolation Probe (`draft_k = 1` `93.9%` accept + `q4_k_m` `s = 0.25` `KL = 0.03425`, `top1 = 0.9531`):** `base_passes: 5`, `cand_passes: 6`, `cand_only_wins: 2`, `base_only_wins: 1`, **`lift_bps: +1000` (`+10.00 pp`)**, `verdict: "rejected"` (`gate4_category_regression` from `1 / 2 -> 0 / 2` in `build` category + `wilson_gain_low_ppm: -175407` on `N = 10` sample size; under `--strict-atif-parity`, `9` scorable `< QG_MIN_SCORABLE_TASKS = 10` → `unverifiable: gate4_too_few_scorable`).

### Remaining Acceptance Items Before Closing `#1185`

1. **Stage 6 `blk.40.nextn` LR Schedule & `K = 2` Acceptance (`>= 72.0%`):** Lower Stage-6 `rsLoRA` learning rate (`<= 1e-5` with cosine decay / step-6 checkpoint selection where loss descended `218.39 -> 180.44`) and bind all `blk.40.nextn.*` projections (`eh_proj`, `hc_head_*`, `ffn_*`) rather than a single attention projection so `draft_k = 2` coding acceptance clears `>= 72.0%` (`speedup > 1.0`).
2. **Statistical Power on Paired `Terminal-Bench 2.0` (`N >= 30`):** Expand the `Harbor` `Terminal-Bench 2.0` evaluation slice from `10` tasks to `>= 30` tasks (with `--agent-timeout-multiplier >= 0.5` on `build-pmars` / `build-cython-ext`) so `+10 pp` lift clears the 95% McNemar-Wilson lower bound (`wilson_gain_low > 0`) and avoids 2-task bucket discretization noise.
3. **Standalone `imatrix`-Requantized `UD-IQ2_XS` / `Q8_0` Trunk GGUFs & `coderos-4080` Daemon Upgrade:** Export standalone `imatrix`-requantized trunk GGUFs from `qwen4-p3-imatrix.gguf` (`31,495` tokens) + merged `MOPD` weights, and redeploy `coderos-4080:8093` (`PID 817140`, preserved untouched during this run with `13,975 / 16,376 MiB` VRAM occupied) with the `cuda-host.c` `pc_ensure_ctx()` fix so `UD-IQ2_XS` hot-swaps `/v1/lora` on detached HTTP worker threads and runs its paired 250-task `oa-desktop-bench` gate.
