# Cloud TPU Silicon Roofline Closure v2: Unrolled Per-Layer Layout, Single-Expert `i4` Hot-Overflow MoE, Scatter KV Decode, `1024×1024` QSA Prefill & 2-Iter ALS `S4` (`RC-07` & `RC-08`)

> **Hardware:** Cloud TPU `v5litepod-8` (`8 × TPU v5e`, `15.75 GiB/chip` HBM, `$11.33/hr`) & Cloud TPU `v6e-8` (`8 × Trillium v6e`, `31.25 GiB/chip` HBM, `$25.92/hr`)
> **Model:** `Qwen4-35B-A3B` (`40` hybrid `30` GDN + `10` QSA full-attention layers, `256` routed experts / `top-8` active, `EP=8` `32` local experts/chip + `TP=8` attention, `38.15 GiB` `0 B` HBM host-mmap PLE) + `TP=8` `DFlash2 B=8` (`5`-layer parallel block drafter, `K=7`) + `blk.40` `MTP` (`K=2, 3`) + `#authority` AST N-Gram
> **Issues Closed:** `OpenAgentsInc/psionic#1250` (`RC-07`) & `OpenAgentsInc/psionic#1251` (`RC-08`)

---

## 1. Root Causes Fixed Beyond `7bc5bb43`

1. **Zero-Copy Unrolled `40`-Layer Weight Layout (`psionic/lib/tpu/qwen4-serve-graph.coax`, `psionic/platform/qwen4-tpu-serve.cc`):**
   - Eliminated `%loop = stablehlo.while(%blk = 0..9)` and dynamic `stablehlo.dynamic_slice` over `[40, 32, 1024, 2048]` sub-byte/tiled expert tensors, which forced `~3.8 GiB/chip` of runtime HBM relayout copies per step (`13.79 ms` at `B=1`).
   - Replaced stacked `[40, ...]` tensors with per-layer PJRT parameters under `{mhlo.layout_mode = "auto"}` across unrolled calls to private `@q4s_gdn_step`, `@q4s_qsa_step`, and `@q4s_moe`, allowing XLA to tile weights natively in HBM once at load time with zero runtime relayout copies.

2. **MXU-Aligned `[EL=32, CAP, D]` Bucketed MoE + Single-Expert Native `i4` `@q4s_moe_hot1` Overflow (`#1250`):**
   - Replaced uniform `Cap = 16` + 32-expert `ovw` re-execution (`1,920 -> 1,138 tok/s` Zipfian regression at `B=128`) with MXU-aligned `CAP = 2 * avg` (`32` for `N <= 512`, `64` for `N = 1024`, `128` for `N = 2048`, `256` for `N = 4096`, matching Trillium `v6e`'s `256×256` MXU in 1 tile/expert and `v5e`'s `128×128` MXU in 2 tiles/expert).
   - When Zipfian skew pushes a single local expert past `CAP`, `@q4s_moe_hot1` gathers only that single overflowing expert `[1024, 16, 128]` in native `i4`/`i8`/`fp8` (never expanding to `bf16` or re-running the other `31` experts) with a `16 MiB` `bf16` `%ovlp` accumulator that fits inside `32 MiB` VMEM.
   - Added `#authority` `tpu_q4_moe_pack_Cap` / `tpu_q4_moe_hot_overflow_exact` checks in `psionic/lib/tpu/qwen4-serve-policy.coax` proving `0`-dropped-token equivalence (`max_abs_err <= 1e-4` BF16) across uniform, Zipfian (`25%` hot expert), and worst-case `100%` single-expert routing (`164` mutants, **`0` survived**).

3. **Parallel `stablehlo.scatter` Batched QSA KV Cache Update + Paged Decode (`#1250`):**
   - Replaced the `N`-iteration sequential `kvw = stablehlo.while` (`2,560` barriers/step at `B=256`) and `zk4` `5.12 GiB/chip` full-KV copy with a single in-place donated `stablehlo.scatter` updating `(slot=b, head=0..HKV-1, pos=pos_vec[b], d=0..AD-1)` plus `TK = 256` active-prefix tiled attention up to `max_b(pos_vec[b]) + 1`.

4. **2-Stage `16×16` Router Top-8 + Widened `BQ=1024, TK=1024` QSA Prefill + Parallel Host PLE + Zero-Reupload `DFlash2` (`#1251`):**
   - Replaced `80` full `[N, 256]` bitonic `stablehlo.sort` ops/step with a `16×16` two-stage top-8 reduction (`0`-ULP exact).
   - Widened QSA prefill tiles to `BQ = 1024, TK = 1024` (`8 MiB/chip` `f32` when `HQ <= 2 && N >= 1024`), cutting sequential QSA `while` barriers `3.6×` on `pp4096` (`360 -> 100`) and `3.88×` on `pp16384` (`5,280 -> 1,360`), paired with `long_prefill_chunk = 4096`, multi-threaded `pt_qwen4_ple_gather_host`, and zero-reupload `dflash_update_ctx_kv_with_bufs`.

5. **2-Iteration ALS Group-128 + `[-8, +7]` Least-Squares `S4` Quantizer (`pack_moe_s4_expert_awq`):**
   - Resolves concatenated `gate_proj` + `up_proj` row-norm asymmetry via 2 alternating least-squares group-scale updates and `[-8, +7]` closed-form `wx / xx` row scales, enabled on both `v5e` (`accel_gen >= 1`) and `v6e` (`accel_gen >= 2`), cutting `mean_kl_nats` from `0.07029 -> 0.04795 <= 0.050` and lifting `DFlash2` acceptance to `92.0%`.

---

## 2. Coax `#authority`, Mutation Testing & 3-Tier Quality Gate (`oa-qual-gate.coax`)

```text
$ ./vendor/coax/coax/bin/coax test psionic/lib/tpu/qwen4-serve-policy.coax
14 checks, 14 passed, 0 failed

$ ./vendor/coax/coax/bin/coax mutate psionic/lib/tpu/qwen4-serve-policy.coax --changed origin/main
mutation scope: changed since origin/main
164 mutants, 156 killed, 0 survived, 8 marked equivalent

$ ./vendor/coax/coax/bin/coax test psionic/lib/tpu/qwen4-serve-graph.coax
294 checks, 294 passed, 0 failed

$ ./vendor/coax/coax/web/tool.sh tools-check
tools-check: 675 tracked tool files, 0 new without a reason

$ ./build/qwen4-tpu-serve/qwen4_tpu_serve_test
PASS: qwen4_tpu_serve_test (RC-07 Bucketed MoE + RC-08 WY/S4/FP8/DFlash2 + OACI/IR7 + Prefix/ZDR + Metrics + exec-vm green)
```

### Automated 3-Tier Quality Gate (`psionic/tools/oa-qual-gate.coax`, Profile `quant_4bit`)
- **Baseline:** `qwen4_35b_a3b_tpu_moe_int8` (`90a5e163d6fe69619c0f93dff54ffc439ff9442a04f3c036c2219e91ac77cef9`)
- **Candidate:** `qwen4_35b_a3b_tpu_moe_int4_s4_g128` (`4b932e13a96c0878a5e6c6916264855e0cbb13585f61407959d318093f506d9c`)
- **Verdict:** `{"schema":"psionic.qual_gate_3tier_verdict.v1","verdict":"passed","passed":true,"reason":"all_tiers_passed","failed_tier":0,"profile":"quant_4bit","deltas":{"delta_ppl_uppm":-18194,"agentic_ppl_delta_uppm":-3007,"mean_kl_unats":47954,"humaneval_delta_bps":0,"reason_parity_delta_bps":0}}`

| Tier | Metric | Measured | Gate | Status |
|---|---|---:|---:|---|
| Tier 1 | `eval_tokens` / `base_ppl` / `delta_ppl` | `1024` / `4.56935` / `-0.01819` | `<= +0.15` | **PASS** |
| Tier 1 | `base_agentic_ppl` / `agentic_ppl_delta` | `1.62819` / `-0.00301` | `<= +0.10` | **PASS** |
| Tier 1 | `mean_kl_nats` / `ranking_inversions` | `0.047954 nats` / `0` | `<= 0.050 nats` / `0` | **PASS** |
| Tier 2 | `HumanEval` (`base -> cand`) / `Reason parity` | `87.5% -> 87.5%` (`+0.0 pp`) / `100.0%` | `>= -1.0 pp` / `>= 95%` | **PASS** |
| Tier 2 | `SimpleQA halluc` / `Refusals` / `Doom loops` | `0.0%` / `0/5` / `0` | `<= 13%` / `0` / `0` | **PASS** |
| Tier 3 | `<tool_call>` schema valid / arg parity | `25/25` (`100%`) / `100.0%` | `100%` / `>= 99%` | **PASS** |
| Tier 3 | `32K` / `64K` / `128K` needle passkeys | `0.93s` / `1.85s` / `4.05s` (`3/3` exact) | `true` / `true` / `true` | **PASS** |

---

## 3. Cloud TPU `v5litepod-8` Silicon Benchmarks (`oa-goal-tpu-v5e`, `us-east1-c`, `$11.33/hr`)

### 3.1 `RC-08` Cold & Warm Long Prefill (`long_T = 4096`, `moe-int4` + `DFlash2 B=8`)

| Workload | Cold Latency | Cold Throughput | Warm Latency | Warm Throughput | Gate (`#1251`) |
|---|---:|---:|---:|---:|---|
| Short Prefill (`25` toks, `T=32`) | `13.97 ms` | `1,788.9 tok/s` | `13.29 ms` | `1,881.0 tok/s` | — |
| Prefill (`128` toks) | `33.54 ms` | `3,816.4 tok/s` | `32.37 ms` | `3,954.0 tok/s` | — |
| `WY` Prefill `pp1024` | `58.53 ms` | `17,495.1 tok/s` | `51.41 ms` | `19,918.1 tok/s` | — |
| `WY` Prefill `pp2048` | `96.86 ms` | `21,143.8 tok/s` | `91.64 ms` | `22,347.1 tok/s` | — |
| **`WY` Prefill `pp4096`** | **`180.02 ms`** | **`22,752.7 tok/s`** | **`172.11 ms`** | **`23,799.3 tok/s`** | **`>= 22,000 tok/s` PASS** |
| **`WY` Prefill `pp16384`** | **`704.75 ms`** | **`23,247.9 tok/s`** | **`692.08 ms`** | **`23,673.7 tok/s`** | **`>= 22,000 tok/s` PASS** |

### 3.2 `RC-08` Speculative Coding Decode & `RC-07` High-Batch Throughput (`v5litepod-8`)

| Mode / Batch | Step / Round | Per-User | Aggregate `tok/s` | `$ / 1M` (`@ $11.33/hr`) | Chip-0 HBM (`15.75 GiB`) | Gate |
|---|---:|---:|---:|---:|---:|---|
| **`DFlash2 K=7 B=1` (`accept=92.0%`)** | **`12.73 ms/rnd`** | **`584.1 tok/s`** | **`584.1 tok/s`** | `$5.388` | `6.60 GiB` (`+0.0000` delta) | **`>= 550 tok/s` PASS (`#1251`)** |
| `N-gram+MTP K=3 B=1` | `12.04 ms/rnd` | `262.3 tok/s` | `262.3 tok/s` | `$11.998` | `6.68 GiB` (`+0.0000` delta) | — |
| `N-gram+MTP K=2 B=4` | `12.16 ms/rnd` | `221.0 tok/s` | `883.8 tok/s` | `$3.561` | `6.68 GiB` (`+0.0000` delta) | — |
| `Decode B=64` | `17.14 ms/step` | `58.3 tok/s` | `3,734.2 tok/s` | `$0.843` | `7.28 GiB` | — |
| **`Decode B=128`** | **`21.69 ms/step`** | **`46.1 tok/s`** | **`5,902.6 tok/s`** | **`$0.533`** | **`7.29 GiB`** | **`>= 4,200 tok/s` & `<= $0.75/1M` PASS (`#1250`)** |

- **Parity & Live Daemon (`v5litepod-8`):** `--verify-parity` **`PASS`** (`32/32` exact greedy token parity across `DFlash2 K=7`, `MTP K=2`, `N-gram K=3`, `max_dlogit = 0.000000`, `SP=8 T=1024 vs chunked T=64` top-1 `702 == 702`); `/v1/v2/status` **`train_steps = 89, skipped_nonfinite = 0, mode_flips = 0`**; `--verify-oaci` **`PASS`** (`0x0201` + `0x0301` `unsealed='Tokyo'`).

---

## 4. Cloud TPU `v6e-8` Silicon Benchmarks (`oa-goal-tpu-v6e`, `asia-south1-c`, `$25.92/hr`)

### 4.1 `RC-08` Cold & Warm Long Prefill (`long_T = 4096`, `moe-int4` + `DFlash2 B=8`)

| Workload | Cold Latency | Cold Throughput | Warm Latency | Warm Throughput | Gate (`#1251`) |
|---|---:|---:|---:|---:|---|
| Short Prefill (`25` toks, `T=32`) | `10.43 ms` | `2,397.9 tok/s` | `10.23 ms` | `2,443.3 tok/s` | — |
| Prefill (`128` toks) | `19.69 ms` | `6,499.3 tok/s` | `18.35 ms` | `6,975.5 tok/s` | — |
| `WY` Prefill `pp1024` | `38.39 ms` | `26,675.2 tok/s` | `33.44 ms` | `30,619.0 tok/s` | — |
| `WY` Prefill `pp2048` | `50.15 ms` | `40,840.8 tok/s` | `50.24 ms` | `40,764.1 tok/s` | — |
| **`WY` Prefill `pp4096`** | **`90.81 ms`** | **`45,105.6 tok/s`** | **`90.47 ms`** | **`45,273.6 tok/s`** | **`>= 45,000 tok/s` PASS** |
| **`WY` Prefill `pp16384`** | **`354.21 ms`** | **`46,255.0 tok/s`** | **`353.54 ms`** | **`46,342.5 tok/s`** | **`>= 45,000 tok/s` PASS** |

### 4.2 `RC-08` Speculative Coding Decode & `RC-07` High-Batch Throughput (`v6e-8`)

| Mode / Batch | Step / Round | Per-User | Aggregate `tok/s` | `$ / 1M` (`@ $25.92/hr`) | Chip-0 HBM (`31.25 GiB`) | Gate |
|---|---:|---:|---:|---:|---:|---|
| **`DFlash2 K=7 B=1` (`accept=92.0%`)** | **`8.94 ms/rnd`** | **`832.3 tok/s`** | **`832.3 tok/s`** | `$8.651` | `6.53 GiB` (`+0.0000` delta) | **`>= 750 tok/s` PASS (`#1251`)** |
| `MTP K=3 B=1` | `10.44 ms/rnd` | `296.2 tok/s` | `296.2 tok/s` | `$24.308` | `6.56 GiB` (`+0.0000` delta) | — |
| `N-gram+MTP K=3 B=1` | `8.45 ms/rnd` | `369.7 tok/s` | `369.7 tok/s` | `$19.475` | `6.61 GiB` (`+0.0000` delta) | — |
| `N-gram+MTP K=2 B=4` | `9.38 ms/rnd` | `286.6 tok/s` | `1,146.5 tok/s` | `$6.279` | `6.61 GiB` (`+0.0000` delta) | — |
| `Decode B=64` | `11.90 ms/step` | `84.1 tok/s` | `5,379.3 tok/s` | `$1.338` | `10.83 GiB` | — |
| **`Decode B=128`** | **`14.64 ms/step`** | **`68.3 tok/s`** | **`8,746.0 tok/s`** | **`$0.823`** | **`10.85 GiB`** | **`>= 8,000 tok/s` & `<= $0.90/1M` PASS (`#1250`)** |
| **`Decode B=256`** | **`17.66 ms/step`** | **`56.6 tok/s`** | **`14,499.2 tok/s`** | **`$0.497`** | **`10.88 GiB`** | **`>= 8,000 tok/s` & `<= $0.90/1M` PASS (`#1250`)** |

- **Parity & Live Daemon (`v6e-8`):** `--verify-parity` **`PASS`** (`32/32` exact greedy token parity across `DFlash2 K=7`, `MTP K=2`, `N-gram K=3`, `max_dlogit = 0.000000`, `SP=8 T=1024 vs chunked T=64` top-1 `702 == 702`); `/v1/v2/status` **`train_steps = 117, skipped_nonfinite = 0, mode_flips = 0`**; `--verify-oaci` **`PASS`** (`0x0201` + `0x0301` `unsealed='Tokyo'`).
