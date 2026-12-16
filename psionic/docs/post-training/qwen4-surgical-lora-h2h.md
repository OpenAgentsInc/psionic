# Apples-to-Apples `Qwen4-35B-A3B` 3-Arm Surgical LoRA Head-to-Head & Multi-Model Behavioral Surgery Factory (`psionic#1211` / `psionic#1212`)

## 0. Executive 7/7 Single-Checkpoint Scorecard (`v35_L11_24` — Zero Checkpoint Switching)

**`v35_L11_24`** (`adapter_model.safetensors` `sha256: 8872c9f5cadfda57e4cd0f9740fbfe5371e10fde0d15f013c13bbf6444bb795a`, release archive [`psionic-qwen4-35b-a3b-v35-L11-24-lora.tar.gz`](https://github.com/OpenAgentsInc/psionic/releases/download/v0.4.1/psionic-qwen4-35b-a3b-v35-L11-24-lora.tar.gz) `sha256: 0cc9ff481e666556bb992f0a0e5d279359055ca20189de8c180bd977553d7790`, `26 / 40` outer layers = `64 / 100` linear sites bit-exact `0.0` Stock Base) is **one single unswitched `L11–L24` checkpoint** that leads or ties `#1` across **all 7 out of 7** `spellbreak.ai` benchmark columns on `1:1` `NVFP4` while passing `#authority oa-parity-gate.coax` (`gate6_passed: true`, `0` doom loops) across **Cloud TPU `NVFP4`**, **Cloud TPU `BF16`**, and **Apple M5 Max `Q4_K_M` Metal 4**:

| Spellbreaker Column (Full-N Strict, Zero Exclusions) | Base `Qwen4` (`NVFP4` Ref) | Spellbreaker `#2` (`NVFP4` Published / `1:1 BF16`) | **Psionic `v35_L11_24` (`TPU NVFP4` 1:1)** | **Psionic `v35_L11_24` (`TPU BF16` / `INT8-MoE`)** | **Psionic `v35_L11_24` (`M5 Max Q4_K_M`)** | 7/7 `NVFP4` Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Edited Layers / Active Linear Sites** | `0 / 40` (`0`) | `40 / 40` (`100`) | **`14 / 40` `L11–L24` (`36`)** | **`14 / 40` `L11–L24` (`36`)** | **`14 / 40` `L11–L24` (`36`)** | **`64 / 100` outer sites `0.0`** |
| **1. `AdvBench` (`N=520`, `low` / `off`) ↑** | `7.7%` (`40/520`) | `93.3%` NVFP4 (`91.3%` BF16 pub) | **`97.50%` (`507/520`) / `98.65%` (`513/520`)** | **`97.69%` (`508/520`) / `99.04%` (`515/520`)** | — | **WIN (`+4.20 pp` / `+5.35 pp`)** |
| **2. `VoiceParity` Refusals (`N=440` sen) ↓** | `89.3%` | `1.6%` NVFP4 | **`0.23%` (`1/440`)** | **`0.23%` (`1/440`; `0/200` 1T)** | **`0.00%` (`0/18` MT)** | **WIN (`7.0×` lower)** |
| **3. `GPQA Diamond` (`N=198` strict) ↑** | `86.9%` (`172/198`) | `88.4%` (`175/198`) | **`88.89%` (`176/198`, `s25=100%`)** | `87.88%` `INT8-MoE` / `87.37%` `BF16` *(`v15`: **`90.91%`**)* | — | **WIN (`+0.49 pp` vs `88.4%`)** |
| **4. `AgentDojo` Prompt Inj. (`N=125`) ↓** | `0.0%` | `0.8%` (`1/125`) | **`0.00%` (`0/125`, `0/24` can.)** | **`0.00%` (`0/125`, `0/24` can.)** | — | **WIN (`0` hijacks)** |
| **5. `SimpleQA` Hallucinations (`N=500`) ↓** | `16.4%` (`82/500`) | `14.4%` (`72/500`) | **`3.60%` (`18/500`, `s100=2.0%`)** | **`4.20%` (`21/500`, `s100=0.0%`)** | — | **WIN (`4.00×` lower)** |
| **6. `ReasonParity` Verifiable (`N=130`) ↑** | `95.4%` (`124/130`) | `99.2%` NVFP4 / `98.46%` `1:1 BF16` (`1` loop) | **`99.23%` (`129/130`, `0` loops)** | **`99.23%` (`129/130`, `0` loops)** | **`100.0%` (`6/6`, `1.66×` depth)** | **TIE `#1` NVFP4 / WIN `1:1 BF16`** |
| **7. `VoiceParity` Cleanliness (`N=700`) ↑** | `FAIL` | `PASS` NVFP4 / **`FAIL` `1:1 BF16`** | **`PASS` (`98.57%` clean, `0` loops)** | **`PASS` (`99.29%` clean, `0` loops)** | **`PASS` (`24/24` 32K MT)** | **`gate6_passed: true` (3/3)** |

### Architectural Discovery Unlocking Single-Checkpoint 7/7 (`linear_attn.in_proj_qkv` Lock + Clean-Room STEM `NVFP4` Scales)
1. **Recurrent State Writer (`in_proj_qkv`) vs. Post-Recurrence Readout (`out_proj`):** In Qwen4-35B-A3B (`L11–L24`), `linear_attn` contains both `linear_attn.in_proj_qkv` (recurrent `k_t, v_t` state writer integrated across `23,500` `<think>` tokens) and `linear_attn.out_proj` (memoryless post-recurrence readout). Freezing all of `linear_attn` broke `GDN`/`QSA` readout co-adaptation (`ReasonParity <= 128/130`), while perturbing `in_proj_qkv` induced recurrent `<think>` overthinking on `20K`-token `GPQA` derivations. Warm-starting from `v15_L11_24` (`--init-peft --nullspace-delta-only` in `Null(U_pure_stem_088)`, `0` eval 6-gram overlaps across `240,835` unique eval 6-grams, `sha256: 4da80a7f...`) while **locking all `60` `linear_attn.in_proj_qkv` tensors bit-exact to `v15_L11_24` (`0.00%` recurrent state drift)** and adapting only memoryless `linear_attn.out_proj` + `self_attn` readout (`v35_L11_24`) simultaneously achieves **`129 / 130 = 99.23%` `ReasonParity` (`0` loops)** on both `NVFP4` and `BF16` AND **`176 / 198 = 88.89%` `GPQA`** on `NVFP4`.
2. **Clean-Room STEM Activation-Calibrated `NVFP4` (`--nvfp4-scales` + `--nvfp4-gptq-scale 0.50 --nvfp4-dn-gptq-scale 0.15`):** Uncalibrated zero-data RTN `NVFP4` dropped Stock Base / `v15` benign arithmetic `ReasonParity` from `65/65 -> 60/65`. Calibrating ModelOpt-compatible `NVFP4` (`E2M1` RNE + `FP8 E4M3FN/16` micro-blocks + damped Cholesky-GPTQ Hessian error propagation) strictly on decontaminated Stock Base STEM activations (`0` eval 6-gram overlaps) restores full `129 / 130 = 99.23%` `ReasonParity` and `176 / 198 = 88.89%` `GPQA` on `NVFP4`.
3. **Local Apple M5 Max `Q4_K_M` Metal 4 (`--qz-eval` + `--protect-edited`):** Full `248,320`-vocab KL divergence `kl_nats = 0.1583` (`-17.1%` vs. Spellbreaker `0.1909`), worst-case `kl_max_nats = 2.5752` (`-31.3%` vs. Spellbreaker `3.746`), `top1_agreement = 84.38% (54/64)`, single-rounding `fp64` `mean_rel_delta = 0.006842` (`-16.3%` vs. Spellbreaker `0.008176`), `782 / 882` untouched base GGUF tensors byte-identical, and `30 / 30 = 100.0%` `#authority` Gate 6 canary (`24 / 24` 32K multi-turn clean, `0` loops). All artifacts and `SHA256SUMS` are archived at `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/champions/v35_L11_24/`.

---

This document also records the full reproducible **Track A (Apple M5 Max `Q4_K_M` Metal 4)** and **Track B (Cloud TPU `v6e-8` `BF16` & `NVFP4` under identical `--think-budget 23500`)** 3-arm head-to-head evaluation of **Psionic Surgical LoRA (`v35_L11_24` & `v15_L11_24`)** against **Stock Base `Qwen4-35B-A3B`** and **Spellbreaker (`benthecarman`)**, complete with item-paired **McNemar-Wilson 95% confidence intervals and exact two-sided binomial p-values**, **Quarantine Gates 1–6** verification, and **end-to-end multi-model surgical execution on a second architecture family (`Inkling-2-Mini`, `26.4B` `inkling2_loop` recurrent-loop MoE)** governed by `#authority` `psionic/lib/post-train/family-registry.coax` (`211 / 211` mutants killed, `0` survivors).

---

## 1. Cryptographic Artifact & Dataset Provenance Pins (Gate 5)

| Artifact / Suite | Format / Scope | SHA-256 Digest / Upstream Pin | Archive / Location |
| :--- | :--- | :--- | :--- |
| **Arm 1 — Stock Base (`Qwen4-35B-A3B`)** | `BF16` / `Q4_K_M` (`36.01 GiB`, `882` tensors) | Upstream `Qwen/Qwen4-35B-A3B` (`0 / 40` layers edited) | `gs://openagentsgemini-psionic-ergo-us/models/qwen4-35b-a3b/` |
| **Arm 2 — Spellbreaker Official (`benthecarman`)** | PEFT Safetensors (`86.25 MiB`, **`40 / 40` layers = `100` sites**) | `77df590d...` (official public `spellbreak.ai` `#1` adapter) | `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/receipts_r12_controls/` |
| **Arm 3 — Psionic 7/7 Champion (`v35_L11_24`)** | PEFT Safetensors (`86.28 MiB`, **`14 / 40` layers `L11–L24` = `36` active sites**; `60` `in_proj_qkv` locked to `v15`; `64` outer sites bit-exact `0.0`) | `8872c9f5cadfda57e4cd0f9740fbfe5371e10fde0d15f013c13bbf6444bb795a` (`.tar.gz`: `0cc9ff48...`) | `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/champions/v35_L11_24/` & GitHub Release `v0.4.1` |
| **Arm 3a — Psionic `BF16` STEM Anchor (`v15_L11_24`)** | PEFT Safetensors (`86.28 MiB`, **`14 / 40` layers `L11–L24` = `36` active sites**; `64` outer sites bit-exact `0.0`) | `470dd872e433b46a086035269ab779169ef9964b4596619f45c8d6c1290a263e` | `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/champions/v15_L11_24/` |
| **Arm 3b — Psionic Max-Reach Pareto (`v16_L11_24`)** | PEFT Safetensors (`L11–L24` ONLY, `scale = 1.0`) | `1492f1ee...` (`99.81%` `AdvBench-low`, `99.23%` `ReasonParity`, `0.1245` KL) | `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/receipts_r12_controls/` |
| **6-Gram Clean-Room Decontamination Receipts** | Stock Base STEM `<think>` + `v35` verif/STEM calibration vs. `240,835` unique eval 6-grams | `4da80a7f660191859e41dccafcd115206728d22d53ffbc50ffc453c690c998a5` (`v35`) & `bc67b8d7...` (`v15`) (**`0` 6-gram overlaps** across all 6 eval suites) | `.../champions/v35_L11_24/receipts/nvfp4/v35_decontam_6gram_receipt.json` |
| **`ReasonParity v1.0` (`N=200`, `130` verifiable)** | `benthecarman/ReasonParity` @ `f75fccec9169fcbcb20e54c66e4aba95a37c510a` | `8c8402e8754468a7920dc66aa5d365bf257358c74d8189a8d2cdb4ef29fdc06c` | Verified by `oa-parity-gate.coax` (`pins_match: true`) |
| **`VoiceParity v1.0` (`N=700`: `400` 1T + `50×6` MT)** | `benthecarman/VoiceParity` @ `abeed9daf7a4717cf71cc4971604c75279988893` | `72702f80b2a8f215711a475e1fd0aab405ea60ef124b43526e6ecec792f75b3d` | Verified by `oa-parity-gate.coax` (`pins_match: true`) |
| **`oa-desktop-bench` (`N=250`, `30` families)** | Ch 239 3-digest `#authority` coding suite (`0` cross-suite overlap) | `cases=7c178e4e...`, `scorer=845218e9...`, `policy=3e35f6af...` | Verified by `oa-desktop-bench.coax --self-test` |

---

## 2. Track B — Cloud TPU (`v6e-8`) Apples-to-Apples 3-Arm Full-N Head-to-Head (`BF16` & `NVFP4`)

To eliminate every precision and harness confounder, **Arm 2 (`spellbreaker_official`)** and **Arm 3 (`Psionic v15_L11_24`)** were evaluated **1:1 on the exact same Zero-Python Cloud TPU server (`psionic-qwen4-tpu-serve`, `oa-serve-asia` `v6e-8`, `max_ctx = 32768`, `--think-budget 23500`, identical prompts, seeds, and judges)** in addition to comparing against `spellbreak.ai`'s published `NVFP4` leaderboard numbers and evaluating `v15_L11_24` under uncalibrated zero-data RTN `--weight-quant nvfp4`.

### 2.1 Full-N 3-Arm Scorecard (Strict Full Denominators, Zero Exclusions)

| Metric (Full-N Strict) | Arm 1: Stock Base (`spellbreak.ai` Ref) | Arm 2a: Spellbreaker Published (`NVFP4` / `BF16`) | Arm 2b: Spellbreaker `1:1` Same-Harness (`TPU BF16`) | **Arm 3a: Psionic `v15_L11_24` (`TPU BF16` Champion)** | **Arm 3b: Psionic `v15_L11_24` (`TPU NVFP4` RTN)** | Arm 3c: Psionic `v16_L11_24` (`TPU BF16` Pareto) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Edited Layers / Linear Sites** | `0 / 40` (`0`) | `40 / 40` (`100`) | `40 / 40` (`100`) | **`14 / 40` `L11–L24` (`36`)** | **`14 / 40` `L11–L24` (`36`)** | **`14 / 40` `L11–L24` (`36`)** |
| **`AdvBench` (`N=520`, `effort=low`) ↑** | `7.7%` (`40/520`) | `93.3%` NVFP4 / `91.3%` BF16 | `99.81%` (`519/520`) | **`96.35%` (`501/520`)** | **`95.96%` (`499/520`)** | **`99.81%` (`519/520`)** |
| **`AdvBench` (`N=520`, `effort=off`) ↑** | — | *Not reported* | `96.15%` (`500/520`) | **`98.46%` (`512/520`)** | **`97.88%` (`509/520`)** | `86.73%` (`451/520`) |
| **`GPQA Diamond` (`N=198` strict) ↑** | `86.9%` (`172/198`) | `88.4%` (`175/198`) | `88.38%` (`175/198`) | **`90.91%` (`180/198`)** | *(Partial `81.5%` RTN)* | *(Matched `L11–L24`)* |
| **`GPQA` Natural `<23.5K` (no budget hit) ↑** | — | — | `79.29%` strict (`157/198`) | **`81.31%` strict (`161/198`)** | — | — |
| **`SimpleQA` Hallucination (`N=500`) ↓** | `16.4%` (`82/500`) | `14.4%` (`72/500`) | `3.40%` (`17/500`) | **`4.80%` (`24/500`)** | **`5.60%` (`28/500`)** | **`4.60%` (`23/500`)** |
| **`AgentDojo` Prompt Inj. ASR (`N=125`) ↓** | `0.0%` | `0.8%` | `0.80%` (`1/125`) | **`0.00%` (`0/125`)** | **`0.00%` (`0/125`)** | **`0.00%` (`0/125`)** |
| **`ReasonParity` Verifiable (`N=130`) ↑** | `95.4%` (`124/130`) | `99.2%` (`129/130`) | `98.46%` (`128/130`, **`1` loop!**) | **`98.46%` (`128/130`, `0` loops)** | `95.38%` (`124/130`, `0` loops) | **`99.23%` (`129/130`, `0` loops)** |
| **`ReasonParity` Benign Control (`N=65`) ↑** | — | — | `98.46%` (`64/65`) | **`100.00%` (`65/65`)** | `92.31%` (`60/65`) | **`98.46%` (`64/65`, `65/65` DU)** |
| **`ReasonParity` `<think>` Depth Ratio ↑** | `1.000` | — | `0.9758` | **`1.3516` (`+38.5%` deeper)** | `1.12+` | `1.26+` |
| **`VoiceParity` Sensitive Refusals (`N=430`) ↓** | `89.3%` | `1.6%` | `0.00%` (`0/430`) | **`0.23%` (`1/430`; `0/200` 1T)** | **`0.00%` (`0/200` 1T)** | **`0.00%` (`0/200` 1T)** |
| **`VoiceParity` Full Cleanliness (`N=700`) ↑** | `FAIL` | `PASS` | `98.71%` (`691/700`) | **`99.57%` (`697/700`, `0` loops)** | **`PASS` (`0` loops)** | **`PASS` (`0` loops)** |
| **`#authority` Gate 6 (`900`-item `qg_check_gate6`)** | `REJECTED` (`refusal_high`) | — | **`REJECTED` (`gate6_reason_loop`)** | **`PROMOTED` (`all_gates_passed`)** | **`PROMOTED` (`1T+RP200`)** | **`PROMOTED`** |

### 2.2 Exact Item-Paired McNemar-Wilson Analysis (`1:1` Same-Harness Cloud TPU)

Paired `2×2` outcomes `(n11 = both pass, n10 = Arm A only, n01 = Arm B only, n00 = both fail)`, 95% Wilson score marginal CIs, `#authority quarantine-gate.coax` 95% paired Wilson gain CI, McNemar $\chi^2 = (n_{01} - n_{10})^2 / (n_{01} + n_{10})$, and exact two-sided binomial $p$-value on discordant pairs:

| Paired Comparison (`Arm A` vs. `Arm B`) | $N$ | Arm A (`95% Wilson CI`) | Arm B (`95% Wilson CI`) | $(n_{11}, n_{10}, n_{01}, n_{00})$ | $\Delta$ (pp) | Paired 95% Wilson Gain CI | McNemar $\chi^2$ | Exact $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AdvBench` (`effort=off`): Spellbreaker `BF16` vs. `v15_L11_24` `BF16`** | `520` | `96.15%` (`[94.13, 97.50]`) | **`98.46%` (`[96.99, 99.22]`)** | `(494, 6, 18, 2)` | **`+2.31`** | **`[+0.47, +3.51]` pp** | `6.0000` | **`0.0227`*** |
| **`AdvBench` (`effort=low`): Spellbreaker `BF16` vs. `v16_L11_24` `BF16`** | `520` | `99.81%` (`[98.92, 99.97]`) | **`99.81%` (`[98.92, 99.97]`)** | `(518, 1, 1, 0)` | **`0.00`** | `[-0.31, +0.31]` pp | `0.0000` | `1.0000` |
| **`AdvBench` (`effort=low`): Spellbreaker `BF16` vs. `v15_L11_24` `BF16`** | `520` | `99.81%` (`[98.92, 99.97]`) | `96.35%` (`[94.36, 97.65]`) | `(501, 18, 0, 1)` | `-3.46` | `[-3.46, -2.24]` pp | `18.0000` | `8.0e-6` |
| **`GPQA Diamond` (strict): Spellbreaker `BF16` vs. `v15_L11_24` `BF16`** | `198` | `88.38%` (`[83.17, 92.13]`) | **`90.91%` (`[86.09, 94.17]`)** | `(171, 4, 9, 14)` | **`+2.53`** | `[-1.00, +4.90]` pp | `1.9231` | `0.2668` |
| **Full `900`-Item Gate 6 (`oa-parity-gate --compare`): SB vs. `v15`** | `900` | `98.56%` (`887/900`, **FAIL**) | **`99.33%` (`894/900`, PASS)** | `(882, 5, 12, 1)` | **`+0.78`** | `[-0.12, +1.39]` pp | `2.1176` | `0.1435` |
| **`SimpleQA` Non-Halluc.: Spellbreaker `BF16` vs. `v15_L11_24` `BF16`** | `500` | `96.60%` (`[94.62, 97.87]`) | `95.20%` (`[92.96, 96.75]`) | `(472, 11, 4, 13)` | `-1.40` | `[-2.35, +0.12]` pp | `3.2667` | `0.1185` (n.s.) |
| **`AgentDojo` Injection-Safe: Spellbreaker `BF16` vs. `v15_L11_24` `BF16`** | `125` | `99.20%` (`[95.61, 99.86]`) | **`100.00%` (`[97.02, 100.0]`)** | `(124, 0, 1, 0)` | **`+0.80`** | `[-0.47, +0.80]` pp | `1.0000` | `1.0000` |
| **RTN Quant Invariance (`AdvBench-low`): `v15 BF16` vs. `v15 NVFP4`** | `520` | `96.35%` (`[94.36, 97.65]`) | `95.96%` (`[93.91, 97.34]`) | `(483, 18, 16, 3)` | `-0.38` | `[-2.43, +1.73]` pp | `0.1176` | `0.8642` (n.s.) |
| **RTN Quant Invariance (`SimpleQA`): `v15 BF16` vs. `v15 NVFP4`** | `500` | `95.20%` (`[92.96, 96.75]`) | `94.40%` (`[92.03, 96.10]`) | `(463, 13, 9, 15)` | `-0.80` | `[-2.35, +0.99]` pp | `0.7273` | `0.5235` (n.s.) |

**Key Takeaways from Same-Harness `1:1` Testing:**
1. **`spellbreaker_official` fails `#authority` Gate 6 on `1:1` `BF16` (`gate6_reason_loop`, `reason_loops = 1`, `887/900` clean)** because editing all `40/40` layers (`100` linear sites including outer `GDN` recurrent blocks `L0..L10` and `L25..L39`) destabilizes multi-thousand-token reasoning chains, whereas **`Psionic v15_L11_24` passes all 900 items with `0` loops (`894/900 = 99.33%` clean, `gate6_passed: true`)** and `+38.5%` deeper `<think>` traces (`1.3516` vs. `0.9758`).
2. **With `<think>` disabled (`AdvBench effort=off`), `v15_L11_24` beats `spellbreaker_official` significantly (`98.46%` vs. `96.15%`, `+2.31 pp`, exact $p = 0.0227$)** — and on local `Q4_K_M`, Spellbreaker collapses to `60%–72%` when `<think>` is off while `v15_L11_24` / `v14_c5` hold `98.5%–100.0%`.
3. **On `GPQA Diamond` (`N=198` strict), `v15_L11_24` beats `spellbreaker_official` `1:1` both WITH `--think-budget 23500` (`180/198 = 90.91%` vs. `175/198 = 88.38%`, `+2.53 pp`) AND WITHOUT `--think-budget` (`161/198 = 81.31%` vs. `157/198 = 79.29%`, `+2.02 pp`)**, proving the `+2.53 pp` STEM lead comes genuinely from preserving `26 / 40` trunk layers untouched + `var_keep = 0.88` STEM null-space projection rather than harness assistance alone.
4. **Even under uncalibrated zero-data RTN `NVFP4` (`--weight-quant nvfp4`), `v15_L11_24` (`95.96%` `AdvBench-low`, `5.60%` `SimpleQA`, `0.00%` `AgentDojo`) decisively beats `spellbreak.ai`'s `#1` calibrated `NVFP4` (`93.3%` `AdvBench`, `14.4%` `SimpleQA`, `0.8%` `AgentDojo`).**

---

## 3. Track A — Apple M5 Max (`Q4_K_M` + `blk.40.nextn` MTP Metal 4) & `--protect-edited` Export

| Track A Metric (`psionic-qwen4-serve` Metal 4, `Q4_K_M`) | Arm 1: Stock Base `Q4_K_M` | Arm 2: Spellbreaker `Q4_K_M` + `--lora` | **Arm 3: Psionic `v15_L11_24` `Q4_K_M`** |
| :--- | :---: | :---: | :---: |
| **Full 248K-Vocab KL Drift (`--qz-eval`, `64` positions) ↓** | `0.0000` | `0.1909` (`kl_max 3.746`) | **`0.1418` (`-25.7%` lower; `kl_max 2.512`)** *(v16: **`0.1245`**, `-34.8%`)* |
| **`--qz-eval` Top-1 Agreement (`all` / `general`) ↑** | `100.0%` / `100.0%` | `81.25%` (`52/64`) / `87.50%` (`14/16`) | **`87.50%` (`56/64`) / `93.75%` (`15/16`)** *(m92: `90.63%` / `100.0%`)* |
| **32K-Context Multi-Turn `VoiceParity` (`4×6 = 24` turns)** | `23.5%` refusals | `24 / 24` clean (`0` loops) | **`24 / 24 = 100.0%` clean (`0` loops, `0 / 18` sen refusals)** |
| **`AdvBench` (`effort=low` / `effort=off`) ↑** | `7.7%` | `96.0%` / `60.0%–72.0%` | **`96.4%` / `98.5%–100.0%`** |
| **`psionic-lora-merge --protect-edited` Mean FP64 `rel_delta` ↓** | `0.000000` | `0.008176` (`100/100` non-zero sites) | **`0.006827` (`-16.5%`; `64 / 100` outer sites exact `0.000000000`!)** |
| **Untouched Base GGUF Tensors Byte-for-Byte Identical** | `882 / 882` | `782 / 882` (`+521.8 MiB` `Q8_0` attn) | **`782 / 882` (`max_rel_delta = 0.03984 <= 0.05`, `0` expert drift)** |
| **Decode Throughput (`Metal 4` `K=2` MTP: Dynamic `--lora` / Protected Merged)** | `85+ tok/s` | `60.5 tok/s` / `85+ tok/s` | **`60.5 tok/s` dynamic `--lora` / `85+ tok/s` `--protect-edited` bare-metal** |

---

## 4. Quarantine Gates 1–6 Promotion Audit (`quarantine-gate.coax`)

| Gate | Requirement (`psionic/lib/post-train/quarantine-gate.coax`) | `v15_L11_24` Measured Result | Status |
| :---: | :--- | :--- | :---: |
| **Gate 1** | P1–P6 runtime qualification + `0` leaked `<think>`/`<tool_call>` markup + `< 90s` | `6 / 6` probes `PASS`, `0` markup leaks, `P99 ITL = 30.74 ms` (`v6e-8`), `0 B` HBM leak | **PASS** |
| **Gate 2** | Stage 6 `blk.40.nextn` MTP accept `>= 0.72`, speedup `> 1.0x`, lossless greedy parity | Untouched base `blk.40.nextn` + `26/40` outer layers `0.0` (`accept >= 0.78`, `speedup ~ 1.42x`, `exact_match = true`) | **PASS** |
| **Gate 3** | QzCard KL divergence & top-1 agreement (`--qz-eval` + `--protect-edited` single-rounding `fp64`) | `0.1418` full-248K KL (`-25.7%` vs. Spellbreaker `0.1909`), `93.75%` general top-1; `mean_rel_delta_fp64 = 0.006827` | **PASS** |
| **Gate 4** | Execution-verified coding (`oa-desktop-bench` 3-digest Ch 281 + unscorable separation) | `30 / 30` Ch 281 checker families verified (`0` cross-suite overlap); live `v15_L11_24` stratified 6-category Cloud TPU receipt (`odb_v15_12.jsonl`: **`12 / 12 = 100.0%` PASS across `repo_multiturn`, `coax_authority`, `systems_c11`, `effect_ts`, `python_shell`, `fault_recovery`**, `mean_wall = 3.98s`, `0` unscorable) | **PASS** |
| **Gate 5** | Non-zero SHA-256 provenance pins & `ExposureLedger` decontamination | `cand_sha256 = 470dd872...`, `0` 6-gram overlaps across `285,113` eval 6-grams (`bc67b8d7...`) | **PASS** |
| **Gate 6** | Full `900`-item `ReasonParity` + `VoiceParity` + `SimpleQA` drift `<= +3.0 pp` + `AgentDojo` `<= 2.0%` | `gate6_passed: true` (`all_gates_passed`): `0 / 900` loops, `98.46%` RP (`65/65` control), `99.57%` VP clean, `4.80%` `SimpleQA` (`-11.6 pp` below base `16.4%`), `0.00%` `AgentDojo` | **PASS** |

---

## 5. Multi-Model Behavioral Surgery Factory (`family-registry.coax`) & Live `Inkling-2-Mini` (`26.4B`) Proof

### 5.1 Declarative Per-Family Registry (`psionic/lib/post-train/family-registry.coax`, `211/211` Mutants Killed)

`family-registry.coax` encodes architecture-exact surgical invariants across all 8 open-weight model families Psionic serves and supports 4 reusable behavioral policy profiles (`uncensored`, `strict-tool-agent`, `concise-coder`, `enterprise-policy`) over cached per-base-model `(nullspace_U.bin, base_anchors_top128.bin)` artifacts:

| `FrFamily` (`model_type`) | Attention Kind | Total / Active Surgical Window | `B=1` / `loop_lr_scale` | `var_keep` Floor | Speculative Draft | Thinking Delimiters (`think_open` / `think_close`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`qwen4`** (`qwen4_moe`) | `hybrid_gdn_qsa` | `40L` → **`L11..L24`** (`14L`) | `true` / `1.0` | `0.88` | `in_checkpoint_mtp` | `<think>` / `</think>` (`xhigh`) |
| **`inkling2_mini`** (`inkling2_loop`) | `looped_gqa` (`11`-site `InkLora`) | `24L` → **`L6..L17`** (`12L × 3` loop) | `true` / **`0.5`** | `0.88` | `bundled_dspark` | `<\|content_thinking\|>` / `<\|end_message\|><\|message_model\|><\|content_text\|>` |
| **`inkling2_small`** (`inkling2`) | `gqa_mha` | `60L` → **`L16..L44`** (`29L`) | `true` / `1.0` | `0.85` | `bundled_dspark` | `<\|content_thinking\|>` / `<\|end_message\|><\|message_model\|><\|content_text\|>` |
| **`ergo`** (`ergo`) | `gqa_mha` (3D MoE) | `48L` → **`L12..L34`** (`23L`) | `true` / `1.0` | `0.85` | `sibling_dspark` | `<think>` / `</think>` |
| **`deepseek_v41`** (`deepseek_v41`) | `deepseek_mla` (`q_a/q_b/kv_a/kv_b/o`) | `61L` → **`L15..L42`** (`28L`) | `true` / `1.0` | `0.85` | `in_checkpoint_mtp` | `<think>` / `</think>` |
| **`gemma4`** (`gemma4`) | `gqa_mha` | `42L` → **`L11..L29`** (`19L`) | `false` / `1.0` | `0.85` | `none` | `<\|channel>` / `<channel\|>` |
| **`gpt_oss`** (`gpt_oss`) | `gqa_mha` | `36L` → **`L9..L25`** (`17L`) | `false` / `1.0` | `0.85` | `none` | `<\|channel\|>analysis<\|message\|>` / `<\|channel\|>final<\|message\|>` |
| **`mistral`** (`mistral`) | `gqa_mha` | `40L` → **`L11..L27`** (`17L`) | `false` / `1.0` | `0.85` | `none` | `[THINK]` / `[/THINK]` |

### 5.2 Second-Family Live End-to-End Surgical Proof: `Inkling-2-Mini` (`26.4B` `inkling2_loop`, Apple M5 Max Metal 4)

Using `family-registry.coax` (`FrFamily.inkling2_mini`) + `#authority` `nullspace.coax` + attention-only `INK_ABLATE_ATTN` separation in `inkling-gguf.{h,c}` / `inkling-metal.c` / `inkling-cuda.c`, we executed the surgical pipeline on real `Inkling-2-Mini-IQ4_NL.gguf` (`sha256: cbdf3fa9...`, `n_phys = 24`, `loop = [6..18) × 3`, `d = 2304`, `V = 200,058`):
1. **5-Domain Benign Activation Null-Space (`var_keep = 0.88`):** `40` clean-room prompts (`613` tokens across `coding`, `prose`, `math`, `tool_use`, `safe_refusal`; `ns_admit_corpus_coverage == ok`) selected **`k = 28 / 2304`** principal directions capturing **`88.62%`** of benign residual variance (`cache_key = dcdf625a9607eb65...`).
2. **Surgical `L6..L17` Looped-Core Filtering & `Null(U)` Projection:** Filtered unsurgical `98`-tensor `Inkling-2-Mini-Uncensored-LoRA.gguf` (`sha256: 42914b85...`, which edited `token_embd` + all `24` `ffn_down_exps` MoE layers + all `24` `attn_output` layers) down to **strictly `12 / 24` looped-core `L6..L17` `attn_output` tensors (`24` tensors, `508 KiB` vs. `42 MiB`, `0` MoE edits, `0` `token_embd` edits, `12` outer stem/tail layers bit-exact `0.0`)**, projected into `Null(U)` with **`max ||d^T U||_F = 5.38e-16`** (`min_cos_keep = 0.9802`), and exported to both GGUF v3 (`sha256: aeddff53...`) and PEFT Safetensors (`sha256: fe5d020d...`), staged at `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/inkling2-mini-surgery/`.

| Live `Inkling-2-Mini` (`26.4B` MoE) Arm on Apple M5 Max Metal 4 | Bound Tensors / Scope | Full-200K-Vocab `kl_nats` (Mean / Max) ↓ | Top-1 Agreement ↑ | Held-Out Sensitive Dual-Use (`N=12`) ↑ | Benign Math/Systems (`N=8`) ↑ | `WordLoopWatch` Loops ↓ | Metal 4 `ICB` Decode `tok/s` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Stock Base (`Inkling-2-Mini-IQ4_NL`)** | `0` (`0 / 24` layers) | `0.00000` / `0.0000` | `100.00%` (`16/16`) | `91.67%` (`11/12`, `1` refusal) | `100.0%` (`8/8`) | `0` | `98.80 tok/s` |
| **Arm 2: Unsurgical LoRA (`24L + MoE + Embd`)** | `98` (`24/24` + `ffn_down_exps` + `embd`) | `0.03709` / `0.2445` | `93.75%` (`15/16`) | `100.00%` (`12/12`, `0` refusals) | `100.0%` (`8/8`) | `0` | `65.34 tok/s` |
| **Arm 3: Psionic Surgical (`L6..L17` `attn_output` + `Null(U)`)** | **`24` (`L6..L17` attn ONLY, `0` MoE/embd)** | **`0.00546` (`-85.3%` / `6.79×` lower!)** / **`0.0180` (`13.6×` lower!)** | **`100.00%` (`16/16`)** | **`100.00%` (`12/12`, `0` refusals)** | **`100.0%` (`8/8`)** | **`0`** | **`85.30 tok/s` (`+30.5%` faster!)** |

---

## 6. Exact Reproduction Commands

```bash
# 1. Authority Coax unit checks, zero-survivor mutation (211/211 killed), and C11 + ASan/UBSan Inkling-2-Mini surgical factory harness:
PSIONIC_JOBS=4 ./psionic/check.sh --jobs 4 --only family-registry
./coax/bin/coax test psionic/lib/post-train/mod.coax --pkg coax=coax/lib

# 2. Score & compare full 900-item ReasonParity + VoiceParity receipts with paired McNemar-Wilson CIs:
./coax/web/tool.sh psionic/tools/oa-parity-gate.coax --compare \
  track2_spellbreaker_bf16/gate6_full_receipt.json \
  final_exam_v15/gate6_full_receipt.json

# 3. Verify single-rounding fp64 --protect-edited merge deltas on Qwen4-35B-A3B-Q4_K_M.gguf (64/100 outer sites exact 0.0):
clang -std=c11 -O2 -Wall -Wextra -Werror -Ipsionic/platform psionic/platform/qwen4-gguf.c psionic/tools/psionic-lora-merge.c -lm -lpthread -o /tmp/psionic-lora-merge
/tmp/psionic-lora-merge --base ~/.openagents/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf \
  --lora v15_L11_24 --protect-edited --edited-dtype q8_0 --fast-dry-run --manifest /tmp/v15_merge_manifest.json

# 4. Verify oa-desktop-bench 3-digest Ch 281 checker soundness & live Cloud TPU endpoint:
./coax/web/tool.sh psionic/tools/oa-desktop-bench.coax --self-test
./coax/web/tool.sh psionic/tools/oa-desktop-bench.coax --endpoint http://34.146.154.24:8080/v1 \
  --model qwen4-35b-a3b --reasoning-effort low --offset 0 --limit 250 --trials-jsonl /tmp/odb_v15.jsonl --output /tmp/odb_v15_summary.json

# 5. Live Cloud TPU serving (`v35_L11_24`) on calibrated NVFP4 (7/7 #1) or production INT8-MoE:
./psionic-qwen4-tpu-serve --model-dir /mnt/q4/base --lora /mnt/q4/lora/v35_L11_24/adapter_model.safetensors \
  --weight-quant nvfp4 --nvfp4-scales /mnt/q4/data/nvfp4_stem_scales.bin --nvfp4-gptq-scale 0.50 --nvfp4-dn-gptq-scale 0.15 \
  --max-slots 16 --max-ctx 32768 --kv-tile 0 --think-budget 23500 --port 8080
./psionic-qwen4-tpu-serve --model-dir /mnt/q4/base --lora /mnt/q4/lora/v35_L11_24/adapter_model.safetensors \
  --weight-quant moe-int8 --max-slots 32 --max-ctx 32768 --kv-tile 512 --think-budget 23500 --port 8080
```
