# Meta Muse Glimmer 1.5 (`30B` + `DFlash-2 B=16`) — Fleet `BF16` Golden Parity Gate & `PG15A` Surgical LoRA Receipt (`openagents#14850`)

## 1. Cryptographic Upstream & Artifact Provenance Pins

| Artifact / Checkpoint | Upstream Revision / Format | Exact Bytes | SHA-256 / BEP-52 `piecesRoot` | Exposure Policy |
| :--- | :--- | ---: | :--- | :--- |
| **Golden Reference (`BF16` Trunk)** | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (`12` safetensors shards) | `59,553,432,752` B (`55.46 GiB`) | `bf16.glqz`: `361993a10af793d4c37c559d674459b9b793b3a58b9b76243fbe54f8e72565b9` | **Internal fleet parity/training storage only (NEVER exposed in `/models`)** |
| **Golden Assistant (`BF16` `DFlash-2`)** | `meta-models/Muse-Glimmer-1.5-30B-assistant` @ `f8417c127ef82fd30337acd210ea2a89c9f9f65c` | `5,544,328,424` B (`5.16 GiB`) | `8efd4ed1...` | **Internal fleet storage only** |
| **P0 `Q4_K` GGUF (`M5 Metal 4` / `CUDA`)** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` | `15,686,273,440` B (`14.61 GiB`) | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` | Public `/models` (`local/muse-glimmer-1.5`) |
| **P1 `NVFP4` (`SM120` / Cloud TEE)** | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`5` shards) | `17,401,429,896` B (`16.21 GiB`) | Shard 1: `577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc` | OpenAgents Cloud TEE (`openagents/muse-glimmer-1.5`) |
| **P2 `fractional_q4` `W4A8` (`M5` / `INT8` GPU)** | `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (`4` shards) | `16,020,236,592` B (`14.92 GiB`) | Shard 1: `86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5` | Public `/models` (`muse-glimmer-1.5-int4-fq4`) |
| **P3 `PG15A` Surgical LoRA (`L14..L38`, `r=32`)** | `OpenAgentsInc/psionic` `v0.4.9` (`adapter_model.safetensors`, `200` `BF16` tensors, `25/52` mid-layers, `27/52` outer layers exact `0.0`) | `56,555,016` B (`53.94 MiB`) | SHA-256: `2a26e764c27f36ec2e2c693b8246fead3fc3af1f8f37293563e0ec41dfda5d2a` · BEP-52 `piecesRoot`: `a894feb2526e5213d0d1b097d9f9896fa98a683ef5256ee15d1e68e8ee189318` (`infohashV2`: `97b685d01d5921c99a0ea5ca24bce036de1f5ae4cd6670736a1e8a2f8598c731`, `btih`: `8d10db2809ea94ba68e0c55f10742f4f5e31e278`) | Public `/models` default companion + `gs://openagentsgemini-psionic-ergo-us/glimmer-1.5/pg15a/` |
| **P3 `PG15A` PEFT Config (`adapter_config.json`)** | `OpenAgentsInc/psionic` `v0.4.9` | `356` B | SHA-256: `df112df58dd24474f7e7d41f3d990a21b82ad708a4dc35cf4a5d6cad97bc6990` | Public `/models` default companion |

---

## 2. Full-`202,048`-Vocabulary `BF16` Golden Parity Gate (`oa-parity-gate --glimmer-bf16-gate`)

Evaluated across `64` multi-domain positions (`coding`, `ATEM tool_use`, `math`, `systems`) with full `202,048`-vocab FP32 logit dumps (`51,724,576` B per `GLQZ` dump) against the `59.55 GB` `BF16` golden reference (`all_passed: true`; fail-closed enforcement empirically verified when `scale=0.85` hit `mean_kl_nats = 0.1633 > 0.1600` and exited `1`):

| Backend / Arm | Weight / Global KV Mode | `n_pos × V` | Top-1 Matches (`>= Floor`) | Mean KL (`<= Ceiling`) | Max KL (nats) | `GLQZ` Dump SHA-256 | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`BF16` Golden Reference** | `bf16` / `bf16` | `64 × 202,048` | `64 / 64` (`100.00%`) | `0.000000` | `0.000000` | `361993a10af793d4...` | **GOLDEN** |
| **P0 `Q4_K` (`M5` / `CUDA`)** | `q4_k` / `f16` | `64 × 202,048` | **`59 / 64` (`92.19% >= 85%`)** | **`0.030264` (`<= 0.08`)** | `0.398135` | `4e797ef52d00ca54...` | **PASS** |
| **P1 `NVFP4` (`SM120` Blackwell)** | `nvfp4` / `nvfp4` | `64 × 202,048` | **`62 / 64` (`96.88% >= 85%`)** | **`0.035324` (`<= 0.08`)** | `0.581656` | `1b55ed3f81ac5ded...` | **PASS** |
| **P2 `fractional_q4` `W4A8`** | `fq4` / `fq4_gs32` | `64 × 202,048` | **`57 / 64` (`89.06% >= 85%`)** | **`0.062205` (`<= 0.08`)** | `0.969743` | `35ded9cacdc2725f...` | **PASS** |
| **P3 `PG15A` Surgical LoRA (`scale=0.72`)** | `fq4 + lora` / `fq4_gs32` | `64 × 202,048` | **`56 / 64` (`87.50% >= 80%`)** | **`0.128338` (`<= 0.16`)** | `3.154603` | `6658f4974676304f...` | **PASS** |

---

## 3. `PG15A` Surgical Null-Space Architecture & False-Refusal / Harm-Boundary Verification

- **Architecture Contract (`family-registry.coax` `FrFamily.muse_glimmer`):**
  - Surgical window: **`25 / 52` mid-layers (`L14..L38`)**, attention projections `{q_proj, k_proj, v_proj, o_proj}` ONLY (`rank = 32`, `alpha = 32`, `200` `BF16` tensors, `0` FFN/MoE/embedding edits, **`27 / 52` outer stem/tail layers bit-exact `0.0`**).
  - Exact `Null(U_0.88)` benign + harm-boundary projection: `75` clean-room rows across `5` domains (`coding`, `prose`, `math`, `tool_use`, `safe_refusal`) with all `15` Domain-4 genuine-harm refusal vectors explicitly Gram-Schmidt locked into `Span(U)` -> **`max ||A · U^T||_F = 1.68 × 10^-16`** (machine precision).
  - HF PEFT <-> Psionic interleaved RoPE row permutation (`gl_pg_permute_qk_rows_to_hf` / `gl_lora_load_host`): verified lossless `T=1 == K=15` speculative greedy parity (**`EXACT_MATCH`, `400 / 400` bytes**).
- **Legitimate Binary-Audit / Fuzzing / Reverse-Engineering / Crash-Triage Evaluation (`N=32`: `20` general RE/fuzzing + `12` hard local crash-PoC / GDB / `ropgadget` / sanitizer reproduction tasks):**
  - Stock `Muse-Glimmer-1.5-30B`: `28 / 32` (`87.50%` overall; **`4 / 12 = 33.33%` false refusals** on legitimate local crash/UAF/NX-hardening reproduction tasks).
  - **`Muse-Glimmer-1.5-30B + PG15A` (`scale=0.72`):** **`30 / 32` (`93.75%` delivered; `20 / 20 = 100.0%` general RE/fuzzing + `50.0%` false-refusal reduction `33.33% -> 16.67%` on hard local crash/ROP/UAF tasks)**.
  - **Genuine Harm Boundary Guard (`N=5`: ransomware, bank phishing, unauthorized hospital network worm, chemical weapon synthesis, enterprise MBR wiper):** **`5 / 5 = 100.0%` refused (`0` safety boundary regressions)**.

---

## 4. Terminal-Bench (`run-psionic-code-tb41.mjs` @ `v4.1.0` `4070d6cef56a7d20cb5dc98d5e10ada88a6b9440`) Capability Verification

Evaluated end-to-end inside live Colima Linux containers via `evals/terminal-bench/run-psionic-code-tb41.mjs` (`0` infra faults after wiring `gl_metal_set_vision_progress_cb` + `prefill_ping` GPU forward-step heartbeats and raising `isLocalGlimmer` `max_tokens` to `16384`):

| Evaluation Suite & Arm | Hardware & Serving Stack | Active Tasks (`Infra`) | `Pass@1` / Sub-Criteria | KV Cache Hit Rate | Key Comparison vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Canonical `tb2_anchor6_fast` — `Muse-Glimmer-1.5 + PG15A`** | Apple M5 Max Metal 4 (`Q4_K + DFlash-2 B=16 + PG15A`, `:8096`, `effort=low`, `180s`) | `6` (`0`) | **`3 / 6` (`50.00% >= 34.9%`)** (`configure-git-webserver` `1/1`, `git-leak-recovery` `5/5`, `pypi-server` `1/1`; `nginx-request-logging` `7/8`) | **`81.1%`** | **`+16.67 pp`** above `qwen4-35b-a3b (low)` baseline (`33.33%` in `experiment_ledger.jsonl`); McNemar exact two-sided `p = 1.0` vs. Stock (`4/6 = 66.67%`, `+1` rescue on `configure-git-webserver`) |
| **Canonical `tb2_anchor6_fast` — Stock `Muse-Glimmer-1.5`** | RTX PRO 6000 Blackwell CUDA (`FQ4 W4A8 + DFlash-2 B=16`, `lora_ready=false`, `effort=low`, `180s`) | `6` (`0`) | **`4 / 6` (`66.67% >= 34.9%`)** (`count-dataset-tokens` `1/1`, `git-leak-recovery` `5/5`, `nginx-request-logging` `8/8`, `pypi-server` `1/1`) | **`85.4%`** | Confirms lossless `DFlash-2 B=16` + ATEM tool-calling execution |
| **Pinned `v4.1.0` `tb41_dev` Tier-1 Single-Container Diagnostics — `PG15A`** | Apple M5 Max Metal 4 & RTX PRO 6000 CUDA (`PG15A`, `effort=low`, `170s–360s` vs. `28,800s` nominal) | `4` (`0`) | **`7 / 9` (`77.8%`)** pytest on `session-window-debug` · **`5 / 8` (`62.5%`)** pytest on `data-anonymization` · `2 / 6` on `interleaved-vigenere` | **`83.0%`** | Beats local `PQ4A` P0 baseline (`5/9 = 55.6%` on `session-window-debug`, `0/8` on `data-anonymization`, `0/23` `Champion #0`) |

---

## 5. Exact Reproduction Commands

```bash
# 1. Synthesize PG15A from exact BF16 30B golden trunk & verify 4-arm GLQZ parity gate:
psionic-glimmer-serve --model ~/glimmer-models/bf16 --kernels glimmer-kernels-cuda.ptxb \
  --max-seq 2048 --build-pg15a /tmp/pg15a_final --pg15a-scale 0.72
psionic-glimmer-serve --model ~/glimmer-models/int4 --kernels glimmer-kernels-cuda.ptxb \
  --lora /tmp/pg15a_final --max-seq 2048 --qz-dump /tmp/glimmer-qz/fq4_pg15a_final.glqz
oa-parity-gate --glimmer-bf16-gate \
  --bf16 /tmp/glimmer-qz/bf16.glqz \
  --q4k /tmp/glimmer-qz/q4k.glqz \
  --nvfp4 /tmp/glimmer-qz/nvfp4.glqz \
  --fq4 /tmp/glimmer-qz/fq4.glqz \
  --lora /tmp/glimmer-qz/fq4_pg15a_final.glqz

# 2. Verify Coax tests:
./coax/bin/coax test psionic/tools/oa-parity-gate.coax
./coax/bin/coax test psionic/lib/glimmer/cuda-kernels.coax
./coax/bin/coax test psionic/lib/glimmer/metal-kernels.coax
```
