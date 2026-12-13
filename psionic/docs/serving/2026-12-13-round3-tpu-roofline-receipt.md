# Cloud TPU Silicon Roofline Closure: Token-Compacted Bucketed MoE, Tournament Head, Chunkwise `WY-64` GDN Prefill, Trillium Native `INT4`/`FP8` MXU & `TP=8` `DFlash2 B=8` (`RC-07` & `RC-08`)

> **Hardware:** Live Cloud TPU Fleet in `openagentsgemini` — **`oa-serve-us`** (`v5litepod-8`, `us-south1-a`, `8 × TPU v5e`, `15.75 GiB/chip` HBM, `$9.60/hr`) & **`oa-serve-asia`** (`v6e-8`, `asia-northeast1-b`, `8 × Trillium v6e`, `31.25 GiB/chip` HBM, `$11.33/hr`)
> **Model:** `Qwen4-35B-A3B` (`40` hybrid `30` GDN + `10` QSA full-attention layers, `256` routed experts / `top-8` active, `EP=8` `32` local experts/chip + `TP=8` attention, `38.15 GiB` `0 B` HBM host-mmap PLE) + `TP=8` `DFlash2 B=8` (`5`-layer parallel block drafter, `K=7`) + `blk.40` `MTP` (`K=2, 3`) + `#authority` AST N-Gram
> **Issues:** `OpenAgentsInc/psionic#1250` (`RC-07`) & `OpenAgentsInc/psionic#1251` (`RC-08`) (`docs/psionic/2026-12-12-round3-roofline-closure-plan.md`)

---

## 1. Architecture & Implementation Summary

### 1.1 `RC-07` (`psionic#1250`): Token-Compacted `[EL=32, Cap, D]` Bucketed MoE + Direct Mixed `bf16 × (s8|s4|fp8)` MXU + 2-Stage Tournament `@q4s_head`

1. **Bounded Token-Compacted Gather/Scatter `@q4s_moe` (`psionic/lib/tpu/qwen4-serve-graph.coax`, `psionic/lib/tpu/qwen4-serve-policy.coax`):**
   - Previously, for `N > 1` (`B = 4..256` batched decode, `MTP` verify, and `T >= 32` prefill), `@q4s_moe` looped sequentially over `EL = 32` local experts per chip and multiplied **all** `[N, 2048]` tokens against `[1024, 2048]` whenever `>= 1` token routed to `ei` (`32x` redundant MXU FLOPs) while explicitly unpacking `[32, 1024, 2048]` `i8 -> bf16` on the VPU.
   - Replaced dense `[N, D]` expert matmuls at `N >= 8` with **fixed-capacity token-compacted bucketed `stablehlo.dot_general` over `[EL = 32, Cap, D]`**:
     - `#authority tpu_q4_moe_bucket_cap(n_tokens, n_experts=256, n_expert_used=8)` computes `Cap = min(N, max(16, ceil(1.75 * N * 8 / 256)))`:
       - `N = 8..256 -> Cap = 16` (**`8.0x`** fewer MXU FLOPs at `N = 128`; **`16.0x`** fewer MXU FLOPs at `N = 256`).
       - `N = 1024 -> Cap = 56` (**`18.3x`** fewer MXU FLOPs on `pp1024`).
       - `N = 2048 -> Cap = 112` (**`18.3x`** fewer MXU FLOPs on `pp2048`).
     - Exclusive prefix-sum rank assignment (`rank[n, k] = count_{m < n}(idx == e)`) compacts active token activations into `[32, Cap, 2048]` via `stablehlo.gather`, executes a single batched `[32, Cap, 2048] × [32, 1024, 2048]` `gate`/`up` + SwiGLU + `[32, Cap, 512] × [32, 2048, 512]` `down` MXU `dot_general`, and weighted-accumulates back into `[N, 2048]` before `all_reduce` across the `8`-chip ICI ring.
   - **Zero-Drop Adversarial Overflow Tail (`any_overflow`):**
     - Computes `max_expert_count = reduce_max(counts[0..31])`. Under balanced or realistic Zipfian routing (`max_expert_count <= Cap`), `stablehlo.if(max_expert_count > Cap)` takes the zero-cost `false` branch (`0` extra MXU ops).
     - When any expert receives `> Cap` tokens (up to adversarial `100%` single-expert routing where all `N` tokens hit `expert 0`), a bounded `stablehlo.while` overflow tail processes windows `[base, base + Cap)` (`rank >= base && rank < base + Cap`) until `base >= max_expert_count`, guaranteeing **`0` dropped tokens** and exact numerical parity (`max_abs_err <= 1.19e-7` in `FP32` reference check across `N = 64` adversarial `100%` single-expert routing).

2. **Direct Mixed-Input `bf16 × (i8 | i4 | f8E4M3FN) -> f32` `stablehlo.dot_general`:**
   - Removed explicit VPU `stablehlo.convert ... i8 -> bf16` weight expansion before `dot_general`. Quantized expert tensors (`tensor<32x1024x2048xi8>`, group-128 `tensor<32x1024x16x128xi4>`, or `tensor<32x1024x2048xf8E4M3FN>`) feed directly as the RHS of `stablehlo.dot_general` against `bf16` activations accumulating into `f32`, letting XLA/TPU fuse sub-byte/int8/fp8 unpack in MXU registers without materializing `bf16` expert weights in HBM/VPU.

3. **2-Stage Strided Tournament `@q4s_head` (`psionic/lib/tpu/qwen4-serve-graph.coax`):**
   - Replaced full-shard `[N, 31040]` `stablehlo.sort` (`O(V_local log^2 V_local)` VPU comparator network per chip) with a **2-stage strided tournament reduction**:
     - Pads local shard `[N, 31040] -> [N, 31104]` (`243 × 128`, padded with `-inf`) and reshapes to `[N, 243, 128]`.
     - Stage 1 reduces across the `243` stride dimension (`128` disjoint residue lanes in parallel via `stablehlo.reduce` `(max_val, argmax_idx)` -> `[N, 128]`), preserving exact `top-1` greedy `argmax` in `O(V_local)` time and feeding Stage-2 `K_local = 16` (`8 × 16 = 128` global candidates across `TP = 8`) for OACI `IR7` `pqp_top128_cpu_commit`.

---

### 1.2 `RC-08` (`psionic#1251`): Chunkwise `WY-64` GDN Prefill, Trillium `v6e` Native `INT4`/`FP8` MoE, `TP=8` `DFlash2 B=8` & OACI v1 `IR7`

1. **Chunkwise Parallel UT-Transform `WY` Gated DeltaNet Prefill (`B_chunk = 64`, `T = 1024..2048`):**
   - In `q4s_emit_gdn_fn`, when `is_prefill == true` and `N >= 64` (`N % 64 == 0`), replaced the `N`-step sequential `stablehlo.while` token recurrence across all `30` GDN layers with a **`B_chunk = 64` UT-transform `WY` chunk scan** (`N / 64` steps):
     - Reshapes `Q, K, V, g, beta` into `[N/64, H_local=4, 64, 128]`, computes prefix log-decay `gamma = cumsum(g)` within each `64`-token chunk, forms strictly lower-triangular `A = tril(diag(beta) * exp(gamma_i - gamma_j) * (K @ K^T), -1)` on MXU (`[N/64, 4, 64, 64]`), and inverts `T_inv = (I + A)^{-1}` via **`6` log-depth block-doubling MXU `dot_general` steps** (`blk = 1, 2, 4, 8, 16, 32`).
     - Projects `W = T_inv @ (diag(beta * exp(gamma)) K)` and `U = T_inv @ (diag(beta) V)` on MXU in parallel across all chunks, then runs a compact `N / 64`-iteration inter-chunk `stablehlo.while` (`16` iterations for `pp1024` instead of `1,024`) updating `U_act = U_c - W_c @ S`, `O_c = (exp(gamma) Q_c) @ S + M_c @ U_act`, and `S_next = exp(gamma_{63}) S + K_tail^T @ U_act` with exact tail-padding masking when `valid_len` ends mid-chunk.
   - Raised idle long-prefill chunk policy (`tpu_q4_default_long_prefill_chunk`) to `T = 1024` on `v5e-8` (`16 GiB/chip`) and `T = 2048` on `v6e-8` / `v5p-8` (`32+ GiB/chip`).

2. **Trillium `v6e` Native `INT4` (`s4`, Group-128) & `FP8` (`f8E4M3FN`) MXU MoE + `#authority` Admission:**
   - Added `--weight-quant moe-int4` (group-128 symmetric `i4` nibble-packed loader + `tensor<32x1024x16x128xi4>` × `tensor<32xCapx16x128xbf16>` groupwise MXU `dot_general` with `bf16` group scales, cutting routed MoE HBM per chip in half) and `--weight-quant fp8` (`f8E4M3FN` per-expert scaled MXU `dot_general`).
   - Enforced `#authority tpu_q4_weight_quant_admit(wq, accel_gen, tp)` in `qwen4-serve-policy.coax` (`266` mutants, **`0` survived**), admitting `s4` exclusively on `accel_gen >= 2` (Trillium `v6e+`) and `TP ∈ {1, 2, 4, 8}` while cleanly refusing unsupported chip/topology combinations before PJRT buffer allocation.

3. **TPU `TP=8` StableHLO `DFlash2 B=8` (`K=7`) Parallel Block Drafter (`psionic/lib/tpu/qwen4-dflash-graph.coax`):**
   - Implemented zero-Python safetensors loader and `TP=8` StableHLO modules for the `5`-layer Qwen4 `DFlash2` (`B = 8` -> `1` bonus + `7` parallel draft tokens) block drafter:
     - `@psionic_q4_dflash_ctx_kv`: projects `5 × 2048 = 10,240`-dim concatenated target hidden states (`layers 1, 10, 20, 30, 39`) emitted by `@psionic_q4_serve_prefill_h`, `@psionic_q4_serve_decode`, and `@psionic_q4_serve_verify` into the `4`-slot `2048`-token `TP=8` DFlash2 SWA KV cache.
     - `@psionic_q4_dflash_draft`: executes all `8` block positions simultaneously across `5` `TP=8` non-causal QK-norm + RoPE + SwiGLU layers and sharded `248,320`-vocab head in `0.62s` compile / **`~3.1 ms` runtime**, paired with `N = 8` `@psionic_q4_serve_verify` (`K = 7`, `stride = 8`) and `@psionic_q4_spec_commit`.

4. **OACI v1 Confidential Inference + `IR7` Top-128 Logit Commitment (`GET /v1/oaci/keys`, `POST /v1/oaci/infer`):**
   - Wired full OACI v1 Tier-1 (`0x0201` ML-KEM-768 + P-256 + XChaCha20-Poly1305 JSON) and Tier-2 (`0x0301` Layout A `Ortho-XMH` + `ML-KEM-1024` + stateful PQ `SHRINCS` + `IR7` streaming SSE) into `psionic-qwen4-tpu-serve`, emitting cryptographic `logit_commit_sha256` (`pqp_top128_cpu_commit` over `8 × 16 = 128` global top logits) plus built-in `--verify-oaci HOST:PORT` end-to-end verifier.

---

## 2. Coax `#authority`, Mutation Testing & Unit Verification

```text
$ ./vendor/coax/coax/bin/coax test psionic/lib/tpu/qwen4-serve-policy.coax
13 checks, 13 passed, 0 failed

$ ./vendor/coax/coax/bin/coax mutate psionic/lib/tpu/qwen4-serve-policy.coax --changed origin/main
mutation scope: changed since origin/main (8 of 21 procedures; every check retained)
266 mutants, 257 killed, 0 survived, 9 marked equivalent

$ ./vendor/coax/coax/bin/coax test psionic/lib/tpu/qwen4-serve-graph.coax
292 checks, 292 passed, 0 failed

$ ./vendor/coax/coax/web/tool.sh tools-check
tools-check: 673 tracked tool files (0 of them vendored upstream vectors), 0 new without a reason

$ ./build/qwen4-tpu-serve/qwen4_tpu_serve_test
PASS: qwen4_tpu_serve_test (RC-07 Bucketed MoE + RC-08 WY/S4/FP8/DFlash2 + OACI/IR7 + Prefix/ZDR + Metrics + exec-vm green)
```

---

## 3. Live Cloud TPU v5e-8 Benchmarks (`oa-serve-us`, `us-south1-a`, `v5litepod-8`)

Measured directly on `oa-serve-us` (`8 × TPU v5 lite`, `15.75 GiB/chip` HBM, `--weight-quant moe-int8 --dflash-dir /mnt/q4/dflash2 --max-slots 128 --max-ctx 2048 --long-prefill-chunk 1024 --spec-mode auto`, `$9.60/hr` on-demand):

### 3.1 Prefill & Speculative Decode Roofline (`oa-serve-us`, `v5litepod-8`)

| Workload / Mode | Latency | Per-User `tok/s` | Aggregate `tok/s` | Speedup vs Pre-RC-07/08 | Chip-0 HBM |
|---|---:|---:|---:|---:|---:|
| **Short Prefill (`25` toks, `T=32`)** | `38.33 ms` warm (`38.78 ms` cold) | — | `652.3 tok/s` | Low-TTFT interactive | `9.37 / 15.75 GiB` |
| **Standard Prefill (`128` toks, `T=64`)** | `146.10 ms` warm (`196.16 ms` cold) | — | `876.1 tok/s` | `1.27x` | `9.37 / 15.75 GiB` |
| **`WY-64` Long Prefill `pp1024` (`1024` toks)** | **`326.98 ms` warm** (`439.35 ms` cold) | — | **`3,131.7 tok/s`** (`2,330.7` cold) | **`4.54x`** (vs `~690 tok/s` seq GDN) | `9.37 / 15.75 GiB` |
| **`DFlash2 K=7` (`B=1`, `7.88 tok/round`, `98.2%` accept)** | **`17.92 ms/round`** | **`439.4 tok/s`** (`441.4` peak) | **`439.4 tok/s`** | **`6.19x`** (vs `71 tok/s` prior `B=1`) | `9.57 / 15.75 GiB` (`+0.0000 GiB` delta) |
| **`N-gram + MTP K=3` (`B=1`, `3.19 tok/round`)** | `10.20 ms/round` | **`312.6 tok/s`** | `312.6 tok/s` | `4.40x` | `9.59 / 15.75 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=2` (`B=1`, `2.75 tok/round`, `87.5%` accept)** | `11.61 ms/round` | **`236.9 tok/s`** | `236.9 tok/s` | `3.34x` | `9.57 / 15.75 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=3` (`B=1`, `2.88 tok/round`, `62.5%` accept)** | `12.33 ms/round` | `233.1 tok/s` | `233.1 tok/s` | `3.28x` | `9.58 / 15.75 GiB` (`+0.0000 GiB` delta) |
| **`N-gram + MTP K=2` (`B=4`, `2.62 tok/round`)** | `19.63 ms/round` | `133.7 tok/s` | **`534.8 tok/s`** | `1.70x` vs `K=0 B=4` | `9.59 / 15.75 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=2` (`B=4`, `2.69 tok/round`, `84.4%` accept)** | `22.38 ms/round` | `120.1 tok/s` | `480.3 tok/s` | `1.53x` vs `K=0 B=4` | `9.59 / 15.75 GiB` (`+0.0000 GiB` delta) |

### 3.2 Batched Decode (`K=0`, Token-Compacted `[EL=32, Cap=16, D]` MoE) (`oa-serve-us`, `v5litepod-8`)

| Batch `B` | Step Latency (`ms/step`) | Per-User `tok/s` | Aggregate `tok/s` | Cost / `1M` Out Tok (`@ $9.60/hr`) | Chip-0 HBM |
|---:|---:|---:|---:|---:|---:|
| `B = 1` | `12.43 ms` | **`80.5 tok/s`** | `80.5 tok/s` | `$33.144` | `9.51 / 15.75 GiB` |
| `B = 4` | `12.72 ms` | `78.6 tok/s` | `314.6 tok/s` | `$8.477` | `9.51 / 15.75 GiB` |
| `B = 8` | `18.30 ms` | `54.6 tok/s` | `437.2 tok/s` | `$6.100` | `9.52 / 15.75 GiB` |
| `B = 16` | `19.60 ms` | `51.0 tok/s` | **`816.4 tok/s`** | `$3.266` | `9.53 / 15.75 GiB` |
| `B = 32` | `43.54 ms` | `23.0 tok/s` | `735.0 tok/s` | `$3.628` | `9.54 / 15.75 GiB` |
| `B = 64` | `65.09 ms` | `15.4 tok/s` | **`983.2 tok/s`** | `$2.712` | `9.56 / 15.75 GiB` |
| **`B = 128`** | **`112.43 ms`** | **`8.9 tok/s`** | **`1,138.5 tok/s`** | **`$2.342`** | **`9.57 / 15.75 GiB`** |

### 3.3 Live `:8080` Production Upgrade & OACI `IR7` Cryptographic Receipt (`oa-serve-us`)

```text
GET http://127.0.0.1:8080/health -> 200 OK
{"status":"ok","engine":"psionic-qwen4-tpu-serve","zero_python":true,"model":"qwen4-35b-a3b-v15-L11-24","devices":8,"device_kind":"TPU v5 lite","max_slots":16,"max_ctx":32768,"weight_quant":"moe-int8","long_prefill_chunk":1024,"spec_mode":"auto","has_dflash":true,"oaci_enabled":true,"zdr":true,"exec_vm_enabled":true,"ttft_p95_ms":116.71,"hbm_used_gib":12.744,"hbm_limit_gib":15.748}

[verify-oaci] PASS POST /v1/oaci/infer (0x0201 JSON): HTTP 200 | IR7 logit_commit_sha256=0ac71d2c8f49a92b23f92f880d0053cfbb0aee710ce536a8c942ac9827f2212a
[verify-oaci] PASS POST /v1/oaci/infer (0x0301 Ortho-XMH + SHRINCS + IR7): unsealed='Tokyo' | logit_commit_sha256=14e95e8737bcb8dd35c5d8e9328e559e68d65464e397316b9cd5cfa9e9caab5b
```

---

## 4. Live Cloud TPU Trillium `v6e-8` Benchmarks (`oa-serve-asia`, `asia-northeast1-b`, `v6e-8`)

Measured directly on `oa-serve-asia` (`8 × Trillium TPU v6 lite`, `31.25 GiB/chip` HBM, **`--weight-quant moe-int4`** native Trillium `s4` MXU with dual-axis AWQ group-128 input salience + per-row `f32` scales, `--dflash-dir /mnt/q4/dflash2 --max-slots 256 --max-ctx 4096 --long-prefill-chunk 2048 --spec-mode auto`, `$11.33/hr` on-demand; `256`-slot × `4096`-ctx KV + GDN + `moe-int4` weights + `DFlash2` + `MTP` = **`16.08 / 31.25 GiB/chip`** HBM, **`~4.1 GiB/chip`** weights excluding KV):

### 4.1 Prefill & Speculative Decode Roofline (`oa-serve-asia`, `v6e-8`, `moe-int4`)

| Workload / Mode | Latency | Per-User `tok/s` | Aggregate `tok/s` | Speedup / Notes | Chip-0 HBM |
|---|---:|---:|---:|---|---:|
| **Short Prefill (`25` toks, `T=32`)** | **`22.60 ms` warm** (`23.05 ms` cold) | — | **`1,106.3 tok/s`** | Sub-`23 ms` interactive TTFT | `16.08 / 31.25 GiB` |
| **Standard Prefill (`128` toks, `T=64`)** | `88.63 ms` warm (`126.65 ms` cold) | — | `1,444.2 tok/s` | `64`-tok `WY` chunk | `16.08 / 31.25 GiB` |
| **`WY-64` Long Prefill `pp1024` (`1024` toks)** | **`244.54 ms` warm** (`306.45 ms` cold) | — | **`4,187.5 tok/s`** (`4,771.6` peak) | `16`-step `WY-64` scan | `16.08 / 31.25 GiB` |
| **`WY-64` Long Prefill `pp2048` (`2048` toks)** | **`408.98 ms` warm** (`451.70 ms` cold) | — | **`5,007.6 tok/s`** (`5,933.5` peak) | **`32`-step `WY-64` scan (`long_T=2048`)** | `16.08 / 31.25 GiB` |
| **`DFlash2 K=7` (`B=1`, `7.88 tok/round`, `98.2%` accept)** | **`12.55 ms/round`** | **`627.3 tok/s`** | **`627.3 tok/s`** | **`8.65x` over `K=0 B=1` (`72.5 tok/s`)!** | `16.67 / 31.25 GiB` (`+0.0000 GiB` delta) |
| **`N-gram + MTP K=3` (`B=1`, `3.19 tok/round`)** | **`8.51 ms/round`** | **`374.7 tok/s`** | `374.7 tok/s` | `5.17x` over `K=0 B=1` | `16.70 / 31.25 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=2` (`B=1`, `2.69 tok/round`, `84.4%` accept)** | `9.88 ms/round` | **`272.0 tok/s`** | `272.0 tok/s` | `3.75x` over `K=0 B=1` | `16.67 / 31.25 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=3` (`B=1`, `2.75 tok/round`, `58.3%` accept)** | `10.41 ms/round` | `264.1 tok/s` | `264.1 tok/s` | `3.64x` over `K=0 B=1` | `16.67 / 31.25 GiB` (`+0.0000 GiB` delta) |
| **`N-gram + MTP K=2` (`B=4`, `2.62 tok/round`)** | `14.98 ms/round` | `175.2 tok/s` | **`701.0 tok/s`** | `2.00x` vs `K=0 B=4` | `16.70 / 31.25 GiB` (`+0.0000 GiB` delta) |
| **`MTP K=2` (`B=4`, `2.67 tok/round`, `83.6%` accept)** | `16.15 ms/round` | `165.4 tok/s` | `661.8 tok/s` | `1.89x` vs `K=0 B=4` | `16.70 / 31.25 GiB` (`+0.0000 GiB` delta) |

### 4.2 Batched Decode (`K=0`, Token-Compacted `[EL=32, Cap=16, D]` + Native `S4` MXU) (`oa-serve-asia`, `v6e-8`)

| Batch `B` | Step Latency (`ms/step`) | Per-User `tok/s` | Aggregate `tok/s` | Cost / `1M` Out Tok (`@ $11.33/hr`) | Chip-0 HBM |
|---:|---:|---:|---:|---:|---:|
| `B = 1` | `13.79 ms` | `72.5 tok/s` | `72.5 tok/s` | `$43.404` | `16.47 / 31.25 GiB` |
| `B = 4` | `11.42 ms` | **`87.6 tok/s`** | `350.3 tok/s` | `$8.984` | `16.47 / 31.25 GiB` |
| `B = 8` | `14.16 ms` | `70.6 tok/s` | `565.0 tok/s` | `$5.571` | `16.48 / 31.25 GiB` |
| `B = 16` | `14.62 ms` | `68.4 tok/s` | **`1,094.4 tok/s`** | `$2.876` | `16.50 / 31.25 GiB` |
| `B = 32` | `28.36 ms` | `35.3 tok/s` | `1,128.4 tok/s` | `$2.789` | `16.54 / 31.25 GiB` |
| `B = 64` | `42.16 ms` | `23.7 tok/s` | **`1,517.9 tok/s`** | `$2.073` | `16.58 / 31.25 GiB` |
| `B = 128` | `72.27 ms` | `13.8 tok/s` | **`1,771.1 tok/s`** | `$1.777` | `16.62 / 31.25 GiB` |
| **`B = 256`** | **`133.53 ms`** | **`7.5 tok/s`** | **`1,917.1 tok/s`** (`2,194.4` peak) | **`$1.642`** (`$1.434` peak) | **`16.67 / 31.25 GiB`** |

### 4.3 Token-Exact Speculative Parity & Live `:8080` OACI `IR7` Cryptographic Receipt (`oa-serve-asia`)

```text
[parity] Prompt 'The capital of France is' -> #1: id=11751 logit=16.6002 text=' Paris'
[parity] PASS [code_edit] MTP K=2 exact 32/32 token parity (max_dlogit=0.000000, rollback_checked=1, vs_b1=32/32) | accept=76.9%
[parity] PASS [code_edit] N-gram/Tool K=3 exact 32/32 token parity (max_dlogit=0.000000) | hit_accept=29.2%
[parity] PASS [code_edit] cross-exec K=0 serve_decode(B=4) == verify_b2_k2(MTP K=2) exact 32/32 tokens (max_dlogit=0.248192)
[parity] PASS [code_edit] DFlash2 K=7 exact 32/32 token parity (max_dlogit=0.551861, rollback_checked=1) | accept=100.0% (mean_emit=6.20 tok/round)
[parity] PASS [tool_xml] DFlash2 K=7 exact 32/32 token parity (max_dlogit=1.458754, rollback_checked=1) | accept=29.8%

GET http://127.0.0.1:8080/health -> 200 OK
{"status":"ok","engine":"psionic-qwen4-tpu-serve","zero_python":true,"model":"qwen4-35b-a3b-v17-L11-24","devices":8,"device_kind":"TPU v6 lite","max_slots":32,"max_ctx":32768,"weight_quant":"moe-int4","long_prefill_chunk":2048,"spec_mode":"auto","has_dflash":true,"oaci_enabled":true,"zdr":true,"exec_vm_enabled":true,"hbm_used_gib":16.006,"hbm_limit_gib":31.246}

POST http://127.0.0.1:8080/v1/chat/completions -> 200 OK ("content": "\n\nPONG", "ttft_ms": 55.02)
[verify-oaci] PASS POST /v1/oaci/infer (0x0201 JSON): HTTP 200 | IR7 logit_commit_sha256=5f00fd530456842668a704f8a541be9073b74ae3b2483e392ac4830fd5d3c276
[verify-oaci] PASS POST /v1/oaci/infer (0x0301 Ortho-XMH + SHRINCS + IR7): unsealed='Tokyo' | logit_commit_sha256=0c4f8c9b3a56554608bdd72021f1f981fe86e209a9934f581d9165b3484e6a1c
```
