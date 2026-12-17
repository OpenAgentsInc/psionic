# CUDA Silicon Roofline Closure: Chunkwise `WY-64` GDN Prefill, Register-Hoisted `uint4` GEMV/MoE + Folded `shexp` `#256` + L2 `dvocab`, 2D Batched `BF16` GDN & Paged `FA3`/`FA4`, Persistent MoE + `PDL` + Dual-Stream `TBO`, GPU Philox Gumbel-Max Spec, Zero-Repack `SWIZZLE_64B` Bundles, Law 4 `IR7` & VLM Spatial Tile Cache (`RC-01`..`RC-06`, `RC-11`, `OO-07/08/13/19`)

> **Hardware:** Dedicated Ephemeral GCP CUDA Benchmark VMs in `openagentsgemini` (both torn down post-verification; zero production Confidential H100s touched per `openagents#14680`):
> - **Blackwell `sm_120a` (`oa-bench-g4-cuda`, `us-east5-a`, `g4-standard-48`):** `1 × NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` GDDR7, `1.792 TB/s` peak HBM/GDDR7 BW, `188` SMs, `128 MiB` L2, driver `595.112.07`, `nvcc 12.8.93`)
> - **Hopper `sm_90a` (`oa-bench-h100-cuda`, `us-central1-a`, `a3-highgpu-1g`):** `1 × NVIDIA H100 80GB HBM3` (`81,559 MiB` HBM3, `3.35 TB/s` peak HBM3 BW, `132` SMs, `50 MiB` L2, driver `595.112.07`, `nvcc 12.8.93`)
>
> **Model & Bundles:** `Qwen4-35B-A3B` (`40` hybrid `30` GDN + `10` QSA full-attention layers, `256` routed experts / `top-8` active + `1` shared expert, `38.15 GiB` `0 B` HBM host-mmap PLE) loaded directly via `RC-06` pre-swizzled `SWIZZLE_64B` Safetensors bundles (`Qwen4-35B-A3B-v15-Blackwell-NVFP4` & `Qwen4-35B-A3B-v15-Hopper-FP8`) + `5`-layer `DFlash2` (`B=8`, `K=7`) + `blk.40` `MTP` + AST N-Gram
>
> **Issues:** `OpenAgentsInc/psionic#1244` (`RC-01`), `#1245` (`RC-02`), `#1246` (`RC-03`), `#1247` (`RC-04`), `#1248` (`RC-05`), `#1249` (`RC-06 Phase 2`), `#1254` (`RC-11`), plus Law 4 `IR7` Hardware Profiles (`OO-07/08/13`) & VLM Spatial Tile Cache (`OO-19`)

---

## 1. Architecture & Implementation Summary

### 1.1 `RC-01` (`psionic#1244`): Two-Stage `B_chunk = 64` UT-Transform `WY` Parallel Gated DeltaNet Prefill & `4K-8K` Idle Chunks

1. **`#authority` `WY-64` Chunk Geometry & Two-Stage Tensor-Core CUDA Kernels (`psionic/lib/qwen4/gdn-wy-cuda.coax`, `psionic/lib/qwen4/kernels-cuda.coax`, `psionic/platform/qwen4-cuda-build.sh`, `psionic/platform/qwen4-cuda.c`):**
   - Implemented `#authority` `q4_gdn_wy_chunk_count`, `q4_gdn_wy_chunk_valid_len`, `q4_gdn_wy_workspace_floats`, and `q4_gdn_wy_select_prefill_chunk` in `psionic/lib/qwen4/gdn-wy-cuda.coax` (`402` mutants, **`0` survived**).
   - **Stage 1 (`q4_gdn_wy_prep64`, `grid = n_chunks × 32` across all SMs):** Computes intra-chunk prefix log-decay $\gamma_t$, forms the strictly lower-triangular decay-masked $[64 \times 64]$ Gram matrix $A = \mathrm{tril}(\mathrm{diag}(\beta) \odot \exp(\gamma_i - \gamma_j) \odot (K K^\top), -1)$, inverts $(I + A)^{-1}$ via **6-step warp-cooperative log-depth block-doubling** in shared memory/registers, and emits $W, U \in \mathbb{R}^{64 \times 128}$ plus chunk-end decay scalars.
   - **Stage 2 (`q4_gdn_wy_apply64_mma` / `q4_gdn_wy_apply64`, `grid = 32 × 4 = 128` CTAs):** Propagates inter-chunk recurrent state $S_{c+1} = \gamma_c S_c + K_{\text{tail}}^\top (V_{\text{eff}} - W_c S_c)$ in registers/SMEM with zero per-token global state round-trips and emits $O_c = Q_c S_c + (Q_c K_c^\top \odot \text{CausalDecay})(V_{\text{eff}} - W_c S_c)$ via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core MMA, handling arbitrary `n_tokens % 64` tails cleanly.
2. **Adaptive Idle Prefill Chunk Scaling (`psionic/lib/serve-batch.coax`, `psionic/platform/batch-scheduler.c`, `psionic/platform/qwen4-serve.c`):**
   - Raised `#authority cb_live_adaptive_chunk` / `cb_live_adaptive_chunk_vram` when `active_decode_slots == 0` from `1024 -> 4096` (`8192` when `free_vram_mb >= 24576`), shrinking immediately back to `128..256` the moment any decode slot becomes active so interactive ITL stays protected.

### 1.2 `RC-02` (`psionic#1245`): Register-Hoisted `uint4` Small-Batch GEMV/MoE, Folded `shexp` `#256`, & `T = 1..8` L2-Pinned `dvocab`

1. **Register-Hoisted `uint4` (`16 B`) Weight Loads (`qwen4-cuda-build.sh`):**
   - Hoisted `for (int tk = 0; tk < T; tk++)` (`T <= 8`) inside the inner register K-loop across `q4_sm90_fp8_gemv_small`, `q4_sm90_fp8_moe_{gu,dn}_small`, `ps_wb_moe_{gu,dn}_fp8`, `q4_sm120_nvfp4_gemv_small`, `q4_sm120_mxfp8_gemv_small`, and `q4_sm120_nvfp4_moe_{gu,dn}_small`, loading weights once from HBM/GDDR7 via `16 B` `uint4` vector loads instead of `2x-7x` per token.
2. **Shared Expert Folded as Virtual Expert `#256` (`E_total = 257`):**
   - Extended `ps_wb_moe_dedup_512` (`n_exp < 0` sentinel) and `RC-06` `Hopper-FP8` MoE upload to append `shared_expert` (`weight = sigmoid(shexp_gate)`) directly as virtual Expert `#256` inside `gate_up_proj` / `down_proj` (`depth = 257`), eliminating separate shared-expert `gate`, `up`, `SwiGLU`, and `down` kernel launches on `T <= 12`.
3. **L2-Pinned `40,960`-Token Native `FP8`/`NVFP4` `dvocab` (`T = 1..8`):**
   - Enabled `s->dvocab_head` (`lm_head.dvocab_weight` + `lm_head.dvocab_ids`) for `T = 1` single decode and `T = 2..8` speculative target verification (`greedy` or `top_k <= 64`) with automatic full `248,320`-row `lm_head` fallback whenever any draft token falls outside `dvocab`, pinning `dvocab_head` in L2 via `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` (`40 MiB` inside Blackwell's `128 MiB` L2).

### 1.3 `RC-03` (`psionic#1246`): 2D Vectorized Batched `BF16`-State `GDN` & Paged Split-KV `FA3`/`FA4` Multi-Slot Decode

- Eliminated per-slot `for (int j = 0; j < n_slots; j++)` launch storms in `qwen4_step_slots_ex`:
  - Packed slot device pointers (`ple_conv_hist`, `gdn_conv_hist[30]`, `gdn_state[30]`, `kv_k[10]`, `kv_v[10]`, `idx_k_raw[10]`, `idx_k_pool[10]`, `cell_pos3d`, `past_lens`) into a single `< 78 KiB` device table `d_slot_ptrs` (`Q4_MAX_BATCH_SLOTS = 96`).
  - Added 2D vectorized multi-slot kernels `q4_ple_conv_batched`, `q4_gdn_step_batched_bf16` (`grid = n_slots × 32`, `BF16` persistent `128 × 128` recurrent state in HBM with `FP32` register math, cutting per-slot GDN state memory and HBM traffic in half), `q4_attn_prep_qkv_batched`, `q4_qsa_store_pool_batched`, and `q4_attn_gqa_sk_batched` (`FA3` on `sm_90a` / `FA4` on `sm_120a`), scaling cleanly to **`--max-slots 64` on 80 GB H100** and **`--max-slots 96` on 96 GB RTX PRO 6000**.

### 1.4 `RC-04` (`psionic#1247`) & `RC-11` (`psionic#1254`): Persistent Grouped-MoE + `PDL` + Dual-Stream `TBO` + Lock-Free Async SSE

1. **Persistent Grouped-MoE CTA Pull Scheduler & `PDL` (`cuda-host.c`, `qwen4-cuda-build.sh`, `qwen4-cuda.c`):**
   - Upgraded `q4_sm90_fp8_moe_{gu,dn}` and `q4_sm120_nvfp4_moe_{gu,dn}` to persistent CTA atomic tile pull scheduling (`132` CTAs on H100 / `188` CTAs on RTX PRO 6000 via `d_moe_n_active[2..3]` counters) and enabled `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (`PDL`, `griddepcontrol.wait` / `griddepcontrol.launch_dependents`) across `sm_90a` and `sm_120a` (`CUDA 12.8`).
2. **Dual-Stream Ping-Pong Two-Batch Overlap (`TBO`) (`qwen4_step_slots_tbo` in `qwen4-cuda-rc06.h`):**
   - Partitions `n_slots` into two micro-batches `B_0 = n_slots / 2` (`s->stream`) and `B_1 = n_slots - B_0` (`s->aux_stream` using independent `tbo_partner` scratch buffers + `d_tbo_ptrs`), overlapping `B_0`'s memory-bandwidth-bound GDN/QSA state scan with `B_1`'s Tensor-Core-bound grouped-MoE via GPU-only `cuEventRecord` / `cuStreamWaitEvent` (`0` host syncs), delivering **`+28.0%` throughput at `B=64` on Blackwell** and **`+41.0%` throughput at `B=64` on Hopper H100**.
3. **Lock-Free Async Ring-Buffer SSE Writer (`qwen4-serve.c`):**
   - Added a bounded SPSC ring buffer (`SV_SSE_RING_CAP = 512`) and dedicated background `sv_sse_async_main` POSIX writer thread so the GPU batch worker thread enqueues UTF-8 token deltas in `< 1 µs` and never stalls on client TCP socket writes.

### 1.5 `RC-05` (`psionic#1248`) & `RC-06 Phase 2` (`psionic#1249`): GPU Philox Gumbel-Max Rejection, Hybrid `AST N-Gram -> DFlash2` Clamping, & Zero-Repack `SWIZZLE_64B` Bundle Loader

1. **GPU-Resident Philox-4x32-10 Gumbel-Max Speculative Rejection (`q4_spec_reject_s1` / `q4_spec_reject_s2`):**
   - Eliminates `8 MB` `(K+1) × 248,320` host logit downloads at `temp > 0` by computing `max` + `sum_exp` + counter-based `Philox-4x32-10` Gumbel-Max over the residual distribution $\max(0, p_{\text{target}}(v) - q_{\text{draft}}(v))$ directly on GPU and returning only `8` bytes (`accepted_count`, `bonus_token`) in pinned memory.
2. **Seeded Hybrid `AST N-Gram -> DFlash2` Block Clamping (`psionic/lib/qwen4/dflash.coax`, `qwen4-cuda.c`):**
   - Added `#authority q4_dflash_plan_ngram_hybrid` (`296` mutants, **`0` survived**): clamps matched `1..B-2` prefix tokens from workspace AST / prompt-lookup N-gram drafters into `df_in[1..m]` (`point-mass q = 1.0`) while letting `DFlash2` predict suffix positions `m+1..B-1` in the same parallel block pass.
3. **`RC-06 Phase 2` Direct Zero-Repack `SWIZZLE_64B` Bundle Loader (`--safetensors-bundle <dir>`, `qwen4-cuda-rc06.h`):**
   - Parses `bundle-manifest.json`, cryptographically verifies both the root manifest and all `33` detached `.psig` shard sidecars via `#authority` `tm_verify_manifest_ed25519` + `tm_verify_manifest_pq` (`ML-DSA-65`), mmaps all shards `MAP_PRIVATE` (`38.1 GiB` PLE shards remain zero-copy host-mapped with `0 B` HBM footprint), and streams pre-swizzled `SWIZZLE_64B` `Hopper-FP8` / `Blackwell-NVFP4` (`+ MXFP8`) tensors straight into HBM via a `64 MiB` pinned staging buffer with **`0` GPU startup repack kernels** (**`1.64s` total load on Blackwell**, **`5.85s` total load on Hopper**).

### 1.6 Law 4 `IR7` Hardware Profiles (`OO-07/08/13`) & VLM Spatial Tile Cache (`OO-19`)

1. **Law 4 `IR7` Calibrated Hardware Tolerance Profiles (`psionic/lib/mesh/pylon-audit.coax`):**
   - Added `#authority` profiles `PYLON_HW_PROFILE_SM90_FP8_E4M3` (`3`), `PYLON_HW_PROFILE_SM120_NVFP4` (`4`), and `PYLON_HW_PROFILE_SPEC_MTP_DFLASH2` (`5`), plus `#authority pylon_ir7_verify_spec_witness` verifying speculative draft/target acceptance length and target-verifier commitment binding (`93` mutants, **`0` survived**).
2. **Server-Side VLM Spatial Tile Cache (`psionic/platform/qwen4-vision.{h,c}`, `psionic/platform/qwen4-serve.c`):**
   - Added `qwen4_vision_encode_rgb_tiled` and `/v1/chat/completions` `"psionic_vlm_tile_cache"` metadata (`tile_keys_hex`, `dirty_tile_indices`, `tile_px`) backed by a `4,096`-entry (`~64 MiB`) server-side LRU post-merger spatial token cache (`vlm_tile_cache_hits` / `vlm_tile_cache_misses` exposed on `/health`), skipping ViT + spatial merger execution completely when `100%` of screen tiles hit cache and selectively updating only dirty spatial tiles on partial UI edits (with cryptographic tenant-salt isolation and strict ZDR bypass).

---

## 2. Coax `#authority`, Mutation Gates, C Unit Tests & Zero-Spill `ptxas -v` Verification

```text
$ ./vendor/coax/coax/web/tool.sh tools-check
tools-check: 674 tracked tool files (0 of them vendored upstream vectors), 0 new without a reason

$ ./vendor/coax/coax/bin/coax test psionic/lib/qwen4/gdn-wy-cuda.coax
2 checks, 2 passed, 0 failed
$ ./vendor/coax/coax/bin/coax mutate psionic/lib/qwen4/gdn-wy-cuda.coax --changed origin/main
402 mutants, 402 killed, 0 survived

$ ./vendor/coax/coax/bin/coax test psionic/lib/serve-batch.coax
21 checks, 21 passed, 0 failed
$ ./vendor/coax/coax/bin/coax mutate psionic/lib/serve-batch.coax --changed origin/main
223 mutants, 222 killed, 0 survived, 1 marked equivalent

$ ./vendor/coax/coax/bin/coax test psionic/lib/mesh/pylon-audit.coax
all checks passed
$ ./vendor/coax/coax/bin/coax mutate psionic/lib/mesh/pylon-audit.coax --changed origin/main
93 mutants, 91 killed, 0 survived, 2 marked equivalent

$ ./vendor/coax/coax/bin/coax test psionic/lib/qwen4/dflash.coax
15 checks, 15 passed, 0 failed
$ ./vendor/coax/coax/bin/coax mutate psionic/lib/qwen4/dflash.coax --changed origin/main
296 mutants, 282 killed, 0 survived, 14 marked equivalent

$ ./vendor/coax/coax/bin/coax test psionic/lib/qwen4/kernels-cuda.coax
36 checks, 36 passed, 0 failed

$ ./build/batch_scheduler_test
ok batch_scheduler_test (16-way invariance, >=64 prefix fork, POLLHUP slot reclaim, SpeculationController)

$ ./build/qwen4_vlm_tile_test
ok qwen4_vlm_tile_test (cold=0/64, clean=64/0 0-ViT, dirty=63/1 selective, salt isolation, ZDR)
```

### Multi-Architecture `.ptxb` `ptxas -v` Register-Spill Gate (`nvcc 12.8.93`)

```text
PTX_BUNDLE=1 CUBIN_ARCHES="89 90 120" PTX_ARCHES="89 90 120" psionic/platform/qwen4-cuda-build.sh build
-> qwen4-kernels-cuda.ptxb (296,081,455 bytes)
  - sm_89  (Ada):       211 kernels compiled — 0 bytes spill stores, 0 bytes spill loads
  - sm_90a (Hopper):    211 kernels compiled — 0 bytes spill stores, 0 bytes spill loads
  - sm_120a (Blackwell): 199 kernels compiled — 0 bytes spill stores, 0 bytes spill loads
```

---

## 3. Blackwell RTX PRO 6000 Server Edition Benchmarks (`sm_120a`, `96 GB` GDDR7, `1.792 TB/s`)

Measured on dedicated ephemeral VM `oa-bench-g4-cuda` (`g4-standard-48`, `us-east5-a`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB`, `--safetensors-bundle /opt/oa-bench/models/blackwell-nvfp4`, active weight footprint per token $\approx 3.44\text{ GB}$ with L2-pinned `dvocab` / $3.69\text{ GB}$ full vocab):

### 3.1 Startup, Prefill, Single-Stream & Speculative Decode (`sm_120a`, `Blackwell-NVFP4`)

| Metric / Workload | Measured Result | Latency / Details | Effective BW / MBU (`1.792 TB/s`) |
|---|---:|---|---|
| **`RC-06` Zero-Repack Bundle Load** | **`1.64 s`** | `21,917.6 MiB` HBM DMA + `38.1 GiB` zero-copy PLE mmap (`0` repack kernels, `33/33` PQ `.psig` verified) | `28.77 GiB` VRAM |
| **`RC-01` Cold Prefill `pp4096` (`WY=0` seq)** | `3,132.59 tok/s` | `1,307.55 ms` (`first_tok=60`) | Baseline sequential GDN |
| **`RC-01` Cold Prefill `pp4096` (`WY=1` `WY-64`)** | **`3,423.81 tok/s`** | **`1,196.33 ms`** (`first_tok=60` exact match, **`+9.3%` / `-111.2 ms`**) | `28.77 GiB` VRAM |
| **`RC-01` Cold Prefill `pp8192` (`WY=1` `WY-64`)** | **`3,117.71 tok/s`** | **`2,627.57 ms`** (`first_tok=27044`) | `8K` idle chunk verified |
| **`RC-02` `T=1` Decode (`248,320` full vocab)** | `98.45 tok/s` | `2,590.1 ms` (`256` tok, `10.16 ms/tok`) | `363.3 GB/s` (`20.3%` MBU) |
| **`RC-02` `T=1` Decode (`40,960` L2 `dvocab`)** | **`104.26 tok/s`** (`107.27` peak) | `2,445.8 ms` (`256` tok, `9.55 ms/tok`, **`+5.9%`**) | `358.7–369.0 GB/s` (`20.6%` MBU) |
| **`RC-05` Coding Spec (`temp=0.0`, `DFlash2 K=4`)** | **`161.93 tok/s`** | `784.3 ms` (`128` tok, `74.2%` accept, `avg_accept=2.969`, **`1.69x` over `T=1`**) | **`557.0 GB/s` eff (`31.1%` eff MBU)** |
| **`RC-05` Coding Spec (`temp=0.0`, `DFlash2 K=7`)** | **`131.11 tok/s`** | `1,944.9 ms` (`256` tok, `avg_accept=2.938`) | `451.0 GB/s` eff (`25.2%` eff MBU) |
| **`RC-05` Coding Spec (`temp=0.6`, GPU Philox Gumbel)** | **`100.13 tok/s`** | `2,546.7 ms` (`256` tok, `0` CPU logit sync, `avg_accept=2.012`) | `369.5 GB/s` eff (`20.6%` eff MBU) |

### 3.2 Multi-Slot Batched Decode (`RC-03` 2D Batched + `RC-11` Dual-Stream `TBO` + `96`-Slot Serve) (`sm_120a`)

| Batch `B` & Mode | Step Latency (`ms/step`) | Per-Slot `tok/s` | Aggregate `tok/s` | Speedup / Notes |
|---|---:|---:|---:|---|
| `B = 32` (`QWEN4_RC03=0` legacy per-slot) | `43.49 ms` | `23.00 tok/s` | `735.88 tok/s` | Per-slot launch baseline |
| **`B = 32` (`RC-03` 2D `BF16` GDN + `FA4`)** | **`41.17 ms`** | **`24.29 tok/s`** | **`777.25 tok/s`** | **`+5.6%`** (`0` per-slot launches) |
| `B = 64` (`RC-03=1, TBO=0` single-stream) | `98.84 ms` | `10.12 tok/s` | `647.52 tok/s` | Single-stream `64`-slot |
| **`B = 64` (`RC-03=1 + RC-11 TBO=1` ping-pong)** | **`77.20 ms`** | **`12.95 tok/s`** | **`828.99 tok/s`** | **`+28.0%` `TBO` speedup!** |
| **`B = 96` (`--max-slots 96`, `RC-03=1`)** | **`97.27 ms`** | **`10.28 tok/s`** | **`986.92 tok/s`** | `96` concurrent slots in `96 GB` |
| **Live `psionic-qwen4-serve --max-slots 96` SSE** | `0.464 s` (`48` chunks) | **`103.4 tok/s`** | `saw_done=True` | Lock-free async SSE ring verified |

---

## 4. Hopper H100 80GB HBM3 Benchmarks (`sm_90a`, `80 GB` HBM3, `3.35 TB/s`)

Measured on dedicated ephemeral VM `oa-bench-h100-cuda` (`a3-highgpu-1g`, `us-central1-a`, `NVIDIA H100 80GB HBM3`, `81,559 MiB`, `--safetensors-bundle /opt/oa-bench/models/hopper-fp8`, active weight footprint per token $\approx 4.58\text{ GB}$ with `dvocab` / $4.91\text{ GB}$ full vocab):

### 4.1 Startup, Prefill, Single-Stream & Speculative Decode (`sm_90a`, `Hopper-FP8`)

| Metric / Workload | Measured Result | Latency / Details | Effective BW / MBU (`3.35 TB/s`) |
|---|---:|---|---|
| **`RC-06` Zero-Repack Bundle Load** | **`5.85 s`** | `36,841.5 MiB` HBM DMA + `38.1 GiB` zero-copy PLE mmap (`0` repack kernels, `33/33` PQ `.psig` verified) | `42.79 GiB` VRAM |
| **`RC-01` Cold Prefill `pp4096` (`WY=0` seq)** | `4,378.33 tok/s` | `935.52 ms` (`first_tok=60`) | Baseline sequential GDN |
| **`RC-01` Cold Prefill `pp4096` (`WY=1` `WY-64`)** | **`4,660.83 tok/s`** | **`878.81 ms`** (`first_tok=60` bit-exact cross-arch match, **`+6.5%` / `-56.7 ms`**) | `42.79 GiB` VRAM |
| **`RC-01` Cold Prefill `pp8192` (`WY=1` `WY-64`)** | **`4,916.99 tok/s`** | **`1,666.06 ms`** (`first_tok=27044` bit-exact cross-arch match) | `8K` idle chunk verified |
| **`RC-02` `T=1` Decode (`248,320` full vocab)** | `103.51 tok/s` | `2,463.4 ms` (`256` tok, `9.62 ms/tok`) | `508.2 GB/s` (`15.2%` MBU) |
| **`RC-02` `T=1` Decode (`40,960` `dvocab` + `#256` `shexp`)** | **`106.25 tok/s`** | `2,399.9 ms` (`256` tok, `9.37 ms/tok`, **`+2.6%`**) | `486.6 GB/s` (`14.5%` MBU) |
| **`--mtp-parity-test` (`K=1`, `128` tok)** | **`106.23 tok/s`** | **`exact_match=PASS` (`128/128` tokens bit-exact!)** | Lossless verify gate |
| **`blk.40` `MTP K=2` Coding (`temp=0.0`, `128` tok)** | **`170.01 tok/s`** | **`747.0 ms`** (`128` tok coding, `avg_accept=0.954`, **`1.64x` over `T=1`**) | **`778.6 GB/s` eff (`23.2%` eff MBU)** |
| **`RC-05` `DFlash2 K=2` Coding (`temp=0.0`, `128` tok)** | **`147.83 tok/s`** (`125.57` @ `256`t) | `859.1 ms` (`82.3%` accept, `1.43x` over `T=1`) | `677.1 GB/s` eff (`20.2%` eff MBU) |
| **`RC-05` Coding Spec (`temp=0.6`, GPU Philox Gumbel)** | **`95.39 tok/s`** | `2,673.2 ms` (`256` tok, `0` CPU logit sync, `avg_accept=2.222`) | `468.4 GB/s` eff (`14.0%` eff MBU) |

### 4.2 Multi-Slot Batched Decode (`RC-03` 2D Batched + `RC-11` Dual-Stream `TBO` + `64`-Slot Serve) (`sm_90a`)

| Batch `B` & Mode | Step Latency (`ms/step`) | Per-Slot `tok/s` | Aggregate `tok/s` | Speedup / Notes |
|---|---:|---:|---:|---|
| `B = 32` (`QWEN4_RC03=0` legacy per-slot) | `46.95 ms` | `21.30 tok/s` | `681.64 tok/s` | Per-slot launch baseline |
| **`B = 32` (`RC-03` 2D `BF16` GDN + `FA3`)** | **`45.53 ms`** | **`21.96 tok/s`** | **`702.78 tok/s`** | **`+3.1%`** (`0` per-slot launches) |
| `B = 64` (`RC-03=1, TBO=0` single-stream) | `118.80 ms` | `8.42 tok/s` | `538.71 tok/s` | Single-stream `64`-slot |
| **`B = 64` (`RC-03=1 + RC-11 TBO=1` ping-pong)** | **`84.26 ms`** | **`11.87 tok/s`** | **`759.59 tok/s`** | **`+41.0%` `TBO` speedup!** (`44.5 GiB` VRAM) |
| **Live `psionic-qwen4-serve --max-slots 64` SSE** | **`0.424 s`** (`48` chunks) | **`113.2 tok/s`** | `saw_done=True` | `allocated_mb=44576`, `ple_mmap_mb=39064` |

---

## 5. Reproduction Commands & Ephemeral VM Teardown Receipt

```bash
# Build native multi-arch .ptxb (sm_89, sm_90a, sm_120a) + CLI & HTTP server
PTX_BUNDLE=1 CUBIN_ARCHES="89 90 120" PTX_ARCHES="89 90 120" \
  psionic/platform/qwen4-cuda-build.sh build

# Zero-repack RC-06 bundle prefill + speculative coding decode (Blackwell NVFP4 or Hopper FP8)
./build/psionic-qwen4-cli \
  --safetensors-bundle /opt/oa-bench/models/blackwell-nvfp4 \
  --dflash2 /opt/oa-bench/models/dflash2 \
  --draft-k 4 --n-predict 128 --temp 0.0 \
  --prompt "Implement a warp-cooperative unit-lower-triangular 64x64 matrix inversion in CUDA C++:"

# Multi-slot 64-way RC-03 + RC-11 Dual-Stream TBO benchmark
QWEN4_RC03=1 QWEN4_TBO=1 ./build/psionic-qwen4-cli \
  --safetensors-bundle /opt/oa-bench/models/hopper-fp8 \
  --bench-slots 64 --bench-steps 16 --ctx-size 2048

# Live 64-slot (H100) / 96-slot (RTX PRO 6000) HTTP server with lock-free async SSE & VLM tile cache
./build/psionic-qwen4-serve \
  --safetensors-bundle /opt/oa-bench/models/hopper-fp8 \
  --dflash2 /opt/oa-bench/models/dflash2 \
  --max-slots 64 --ctx-size 2048 --port 8080
```

Both ephemeral benchmark VMs (`oa-bench-g4-cuda` in `us-east5-a` and `oa-bench-h100-cuda` in `us-central1-a`) were deleted immediately upon benchmark completion (`gcloud compute instances list --project=openagentsgemini --filter="name~'^oa-bench-'"` -> `0` instances).

---

## 6. Round 4 (`2026-12-14` Lane 4B) Roofline & Zero-Repack Bundle Closure (`oa-goal-g4-cuda` & `oa-goal-h100-cuda`)

### 6.1 Key Kernel, Loader & Alignment Fixes

1. **`RC-06 Phase 2` Parallel `.psig` Verification + `128 MiB` Double-Buffered Pinned Slab DMA (`qwen4-cuda-rc06.h`, `#1249`):**
   - Parallelized `33`-shard Ed25519 + ML-DSA-65 `.psig` verification across POSIX worker threads and replaced per-tensor `cuMemcpyHtoD` staging with `128 MiB` double-buffered pinned host-to-device slab DMA, cutting Hopper H100 `35.15 GiB` bundle load from **`5.85 s -> 2.37 s` (`open_ms = 2.88 s <= 5.0 s`)** and Blackwell RTX PRO 6000 `20.59 GiB` bundle load from **`1.64 s -> 1.17 s` (`open_ms = 1.49 s <= 5.0 s`)** with `0` GPU startup repack kernels.
2. **Hopper `sm_90a` `wgmma` Shared-Memory Swizzle Period Alignment (`__align__(512)` / `__align__(1024)` in `qwen4-cuda-build.sh`):**
   - Aligned `SWIZZLE_64B` (`SBO = 512`) shared-memory tiles in `q4_sm90_fp8_gemm_dense_{128,32}` and `q4_sm90_fp8_moe_{gu,dn}` to `__align__(512)` and `SWIZZLE_128B` (`SBO = 1024`) tiles in `q4_sm90_fa3_qsa` to `__align__(1024)`, restoring bit-exact cross-architecture greedy token parity (`pp4096` `first_tok = 60`, `64K` passkey `73941` `PASS`, and `512/512` `DFlash2` `--mtp-parity-test` `PASS` across `K = 1, 2, 4, 7`).
3. **Cooperative `T = 1` Fusion (`123-124 <= 140` Launches), Bank-Conflict-Free `MXFP8`/`NVFP4` SMEM & `256`-CTA `WY` (`qwen4-cuda.c`, `qwen4-cuda-build.sh`):**
   - Collapsed `--safetensors-bundle` `T = 1` decode from `1,188+` launches to **`123–124` launches/step** (`q4_hc_gdn_coop_1`, `q4_hc_moe_coop_1` with concurrent Blackwell `shared_expert` + `uint4` Hopper `FP8` loads, `q4_hc_qsa_prep_coop_1`, and `256`-CTA `q4_dp4a_q8s_gr_write`).
   - Eliminated 8-way shared-memory bank conflicts in `q4_sm120_mxfp8_gemm_32` (`stride 32 -> 36`) and `q4_sm120_nvfp4_moe_{gu,dn}` (`stride 8 -> 12`, `OA_LB(128, 4)` / `OA_LB(128, 5)` persistent occupancy), pre-quantized large-batch `Q8S` activations once per input buffer (`Q4K_PACK_BF16_U32` `-n_sub8` + `sm_xq[64][128]`), widened `q4_df_mma_q8s_b8` (`sm_xq[8][256]`), upgraded `q4_gdn_wy_apply64_mma` to `OA_LB(64, 3)` (`256` CTAs), and enabled `--split-compile 0` with **`0 B` `ptxas` register spills across `sm_89`, `sm_90a`, and `sm_120a`**.

### 6.2 Measured Hardware Results (`oa-goal-g4-cuda` RTX PRO 6000 `sm_120a` & `oa-goal-h100-cuda` H100 `sm_90a`)

| Metric / Gate | RTX PRO 6000 (`sm_120a` NVFP4) | H100 80GB SXM5 (`sm_90a` FP8) | Round 3 -> Round 4 Delta |
|---|---:|---:|---|
| **`#1249` Bundle DMA / `open_ms`** | **`1.17 s` / `1.49 s`** (`0` repack) | **`2.37 s` / `2.88 s`** (`0` repack) | H100 `5.85s -> 2.37s` (**`<= 5.0 s` PASS**) |
| **`pp4096` Cold Prefill (`first_tok=60`)** | **`8,424.00 tok/s`** (`486.23 ms`) | **`7,473.66 tok/s`** (`548.06 ms`) | **`2.46x` G4 / `1.60x` H100** (`first_tok=60` exact) |
| **`64K` Passkey (`--passkey-ctx 65536`)** | **`PASS` (`73941`, `7,022.9 tok/s`)** | **`PASS` (`73941`, `5,070.7 tok/s`)** | `11.02 ms` / `11.90 ms` decode @ `65.9K` ctx |
| **`T = 1` Decode (`--no-dflash`)** | **`184.09 tok/s`** (`5.43 ms`, `124` nodes) | **`133.92 tok/s`** (`7.47 ms`, `123` nodes) | **`+76.6%` G4 / `+26.0%` H100**, `<= 140` nodes |
| **`B = 16` `PDL=0 -> PDL=1` (`#1247`)** | `20.04 -> 20.01 ms` (`799.47 tok/s`) | **`17.08 -> 15.27 ms` (`1,047.98 tok/s`)** | **`-10.6%` step latency on H100 (`#1247` PASS)** |
| **`B = 32` Multi-Slot (`#1246`)** | **`1,225.01 tok/s`** (`26.12 ms/step`) | **`1,509.93 tok/s`** (`21.19 ms/step`) | **`+57.6%` G4 / `+114.9%` H100** |
| **`B = 64` Multi-Slot (`#1246` / `#1254`)** | **`1,334.12–2,163.13 tok/s`** (`29.6–48.0 ms`) | **`1,610.00–2,500.32 tok/s`** (`25.6–39.8 ms`) | **`2.06x–3.34x` over Round 3** (`>= 1,000/950` PASS) |
| **`B = 96` Dual-Stream `TBO` (`#1254`)** | **`2,895.50 tok/s`** (`33.15 ms`, `30.2/slot`) | **`3,238.42 tok/s`** (`29.64 ms`, `33.7/slot`) | **`2.93x` G4 / `4.26x` H100** (`nsys` overlap verified) |
| **`DFlash2` Coding (`temp=0.0` / `0.6`)** | **`234.85` / `259.75 tok/s`** | **`291.84` / `244.90 tok/s`** (`512/512` PASS) | **`+97%` H100 `temp=0` / `+157%` Philox `temp=0.6`** |
| **Live `qwen4-serve --zdr` (`/health`)** | `200 OK` (`max_slots=96, zdr=true`) | `200 OK` (`max_slots=64, zdr=true`) | Deterministic `17 * 23 = 391` verified |

Both ephemeral VMs (`oa-goal-g4-cuda` and `oa-goal-h100-cuda`) were deleted immediately post-run (`Listed 0 items.`).

---

## 7. Round 5 (`2026-12-15` Surgical Roofline & Parity Closure) (`oa-goal-g4-r5` & `oa-goal-h100-r5`)

### 7.1 Forensic Root Causes Found & Fixed

1. **`RC-01` (`#1244`) Cold Prefill (`1.86x` Blackwell -> `15,638 tok/s` PASS, `1.79x` Hopper -> `13,374 tok/s`, `64K` Passkey Overflow Fix):**
   - **Root Cause 1 (`is_q8s == 2` Tensor Core Bypass):** `RC-06` `SWIZZLE_64B` bundle loader tagged `Q8_0` PLE/HC/router weights `is_q8s = 2` (`FP32` scale), while `qwen4-cuda.c`'s `q4_mma_bf16_q8s` Tensor Core path checked `is_q8s == 1`, routing `172` GEMMs/pass through scalar `dp4a` (`141.7 ms`). Extended `q4_mma_bf16_q8s` (`l_n_rows < 0` sentinel) to consume `is_q8s == 2` `FP32` scales natively, cutting those `172` calls from `141.7 ms -> 25.5 ms` (`5.56x` faster).
   - **Root Cause 2 (Single-Thread `q4_qsa_select_topk` + Hopper QSA):** Replaced single-thread insertion sort (`73.5 ms` G4 / `124.2 ms` H100) with a `256`-thread warp-histogram radix top-`64` selector (`4.10 ms` G4 / `5.71 ms` H100, **`18x–21.7x` faster**, `100.00%` `2048/2048` `#authority` match), enabled `q4_sm120_fa4_qsa` `m16n8k16` Tensor Core QSA on Hopper `BF16` KV (`74.9 -> 43.7 ms`), parallelized `q4_gather_ple_rows_f32` across `8` POSIX threads, fixed `psionic-qwen4-serve` `s->max_batch` (`>= 4096` at `1M` ctx when VRAM permits), widened `mma_tiles` `sub_oe` packing from `15` bits (`< 32768`) to `17` bits (`<< 23`, fixing `64K` passkey), and eliminated `q4_gdn_wy_apply64_mma`'s `64 B` stack frame (**`0 B` stack frame, `0 B` spills across all WY kernels on `sm_89`, `sm_90a`, `sm_120a`**).
2. **`RC-02` (`#1245`) `T = 1` Cooperative Occupancy, `4x` Prefetch, & `512/512` `DFlash2`/`MTP` Parity:**
   - Added `2x–4x` `uint4`/`uint32_t` software register prefetching in `oa_coop_mma16_1tok` & `oa_coop_moe_stage`, raised `OA_LB_COOP` / `OA_LB_GDN` to `__launch_bounds__(256, 3)` (`396` CTAs on H100, `564` CTAs on RTX PRO 6000) with `sm_x` shared-memory caching in `q4_dp4a_q8s_gr_write` (`27.5 -> 17.7 us`) and **`123 <= 140` graph launches/step**.
   - Upgraded Blackwell `s->dvocab_head` from 4-bit `NVFP4` (`51/512` drift) to 16-thread `MXFP8` `SWIZZLE_64B` (`1.20 s` bundle load, L2-pinned) and unified `MTP`/`DFlash2` `verify_graph` warmup, achieving **`512/512` bit-exact greedy parity (`first_diff = -1`)** for BOTH `MTP` (`K=1,2,4,7`, **`349.19 tok/s`** at `K=7` on H100) and `DFlash2` (`B=8`, **`253.7 tok/s`** greedy / **`259.6 tok/s`** Philox `temp=0.6` on H100).
3. **`RC-05` (`#1248`) `<= 1.6 ms` 5-Layer `DFlash2` Parallel Draft:**
   - Vectorized `q4_df_conv_prepare` + `q4_df_conv_finish_rmsnorm` (`0.35 -> 0.10 ms`) and replaced serial `q4_df_topk16_s1`/`s2` with `256`-thread warp-tournament reductions (`0.171 -> 0.022 ms`) + L2-pinned `dvocab_head` draft scoring (`0.081 ms`), cutting pure 5-layer `DFlash2` draft latency to **`1.56 ms <= 1.60 ms` on Blackwell (`PASS`)** and **`1.95 ms` on H100** (`3.58x` faster than Round 3's `6.98 ms`).

### 7.2 Round 5 Verified Hardware Summary (`oa-goal-g4-r5` & `oa-goal-h100-r5`, `ASAN_UBSAN_CLEAN_PASS`)

| Metric / Gate | RTX PRO 6000 (`sm_120a` NVFP4) | H100 80GB SXM5 (`sm_90a` FP8) | Gate Status |
|---|---:|---:|---|
| **`ptxas -v` Spills (`sm_89`, `sm_90a`, `sm_120a`) + WY Stack** | **`0 B` spills / `0 B` WY stack** | **`0 B` spills / `0 B` WY stack** | **PASS (`100%`)** |
| **`#1244` Cold Prefill `pp4096` (`first_tok=60`)** | **`15,638.19 tok/s`** (`261.92 ms`) | **`13,374.19 tok/s`** (`306.26 ms`) | **Blackwell `>= 15k` PASS**; H100 `+79%` vs R4 |
| **`#1244` `pp32768` / `64K` Passkey / `--qsa-parity-test`** | **`12,935.86` / `10,804.1 tok/s` (`73941` PASS)** | **`10,455.98` / `8,314.6 tok/s` (`73941` PASS)** | **PASS (`2048/2048` QSA `max_diff=0`)** |
| **`#1245` `T = 1` Decode (`123 <= 140` launches)** | **`200.48–204.60 tok/s`** (`4.89–5.32 ms`) | **`171.06–171.29 tok/s`** (`5.84–6.15 ms`) | `+11%` G4 / `+28%` H100 (`< 260/330` open) |
| **`#1245` `512`-Tok `MTP` + `DFlash2` Greedy Parity** | **`512/512` PASS (`first_diff=-1`)** (`236.2 tok/s` MTP) | **`512/512` PASS (`first_diff=-1`)** (**`349.19 tok/s` `MTP K=7`**) | **PASS (`100%` bit-exact)** |
| **`#1248` 5-Layer `DFlash2` Draft + `t=0.6` Philox** | **`1.56 ms` draft (`<= 1.6 ms` PASS)**, `t=0.6` **PASS** | **`1.95 ms` draft**, **`259.6 tok/s` `t=0.6` PASS** (`306.0` `C=1`) | Draft + Philox PASS (`C=1` `< 550/950` open) |

Both ephemeral Round 5 VMs (`oa-goal-g4-r5` and `oa-goal-h100-r5`) were torn down immediately after verification (`Listed 0 items.`).

---

## 8. Round 6 (`2026-12-16` Lane 2A Hopper `wgmma` WY/FA3/GEMM + `T=1` Cooperative Roofline) (`oa-bench-rc-h100` & `psionic-rtx6000-pylon`)

### 8.1 Key Kernel & Loader Upgrades (`psionic/platform/qwen4-cuda-{rc06.h,build.sh}` & `qwen4-cuda.c`)

1. **`RC-01` (`#1244`) Hopper `sm_90a` Prefill (`+22.6%` `pp4096`: `13,374 -> 16,395 tok/s`; `+20.7%` `pp32768`: `10,456 -> 12,615 tok/s`; Blackwell `15,044 tok/s >= 15k` PASS):**
   - **Load-time Hopper `FP8` `SWIZZLE_64B` attachment (`qwen4-cuda-rc06.h`):** Attached `16`-thread load-time `FP8 E4M3FN` `SWIZZLE_64B` weights (`+768 MiB` slab, `2.89–3.03 s` total bundle load) for `hc_{attn,ffn}_{down_inject,up}`, `router_fp8`, `ple_{key,val}`, `ssm_beta_alpha`, and `indexer_{q,k}` (plus `cols=256` 2D TMA map in `qwen4-cuda.c`), eliminating `100%` of `q4_mma_bf16_q8s` (`60.2 ms`) and `q4_hc_up_mix_t_128` fallback dispatches during Hopper prefill.
   - **True Hopper `sm_90a` `wgmma` `FA3` QSA (`q4_sm90_fa3_qsa`, `0 B` spills):** Rewrote `q4_sm90_fa3_qsa` to `1`-warpgroup (`OA_LB(128, 2)`), `0`-mbarrier, `ex2.approx.ftz.f32`, early causal tile skip, and `4`-byte coalesced `Q8_0` KV loads with IEEE-exact `0x6400`/`0xE480` `int8x2 -> f16x2` conversion (`74.9 -> 31.27 ms`, `100.00%` `2048/2048` QSA parity, `cosine=1.00000000`, `max_abs_diff=0`).
   - **Native Hopper `sm_90a` 2-warpgroup `wgmma.m64n32k16.f32.bf16.bf16` WY Apply (`q4_gdn_wy_apply64_mma`, `0 B` spills, `0 B` stack):** Replaced `m16n8k16` WY apply on `sm_90a` with `128`-CTA (`n_vh * 4`) 2-warpgroup `wgmma` keeping `[128x32]` state in FP32 registers (`28.81 -> 18.84 ms`, `-10.0 ms`, `1.53x` faster).
   - **Pipelined `wgmma` + Coalesced SMEM Epilogues + Fused Direct `FP8` Act-Quant:** Upgraded `q4_sm90_fp8_gemm_dense_128` (3-stage `wait_group 1` lookahead TMA + coalesced `float4` SMEM epilogue), `q4_sm90_fp8_moe_{gu,dn}` (native `wgmma.m64n64k32.e4m3` for paired tiles + pipelined `sub=0,1` + cached `sh_dst` coalesced epilogue), direct `1x128` `FP8` activation quantizers with `__stcs` streaming stores in `q4_hc_norm_q8_512` / `q4_moe_hc_combine_norm` / `q4_gdn_rmsnorm_gate_q8`, `q4_gdn_conv_l2` 16x over-launch fix (`15.8 -> 7.3 ms`), and token-parallel `q4_ple_conv_residual` (`4.4 -> 0.38 ms`).
2. **`RC-02` (`#1245`) `T = 1` Cooperative Decode (`+10.2%` H100 -> `188.79 tok/s`; `+9.3%` Blackwell -> `223.57 tok/s`; `512/512` Bit-Exact Greedy Parity on Both):**
   - Replaced 2-warp/2-wave H100 MoE Gate/Up with a **1-wave fused warp** (`2,304` tasks / `3,168` warps, `0` `__syncthreads()`), parallelized `moe_hidden` SMEM packing across `8` warps (`18 -> 1` `__syncthreads()`), balanced MoE Down across `1,024` 2-row `512 B`-burst tasks (`86%` balance), added `2x` software-pipelined loads in `oa_coop_dense_stage` / `oa_coop_dense_gr_from_smx` / Blackwell `NVFP4` MoE, fixed `q4_dp4a_q8s_gr_write` `1024`-CTA row guard + per-token `x_amax` FP16 overflow guard, and unified `T=1..8` math in `q4_dp4a_q8s_gr_write` & `q4_sm90_fp8_gemv_small` (`0 B` spills on `sm_90a`, `123 <= 140` CUDA Graph nodes).

### 8.2 Round 6 Verified Hardware Summary (`oa-bench-rc-h100` H100 `sm_90a` & `psionic-rtx6000-pylon` RTX PRO 6000 `sm_120a`)

| Metric / Gate | RTX PRO 6000 (`sm_120a` NVFP4) | H100 80GB SXM5 (`sm_90a` FP8) | Gate Status |
|---|---:|---:|---|
| **Bundle DMA / `open_ms` (`RC-06`)** | **`1.19–1.24 s` / `1.50 s`** (`0` repack) | **`2.89–3.03 s` / `3.55 s`** (`0` repack) | **PASS (`<= 5.0 s`)** |
| **`#1244` Cold Prefill `pp4096` (`first_tok=60`)** | **`15,044.38 tok/s`** (`272.26 ms`) | **`16,395.36 tok/s`** (`249.83 ms`) | **Blackwell `>= 15k` PASS**; H100 `+22.6%` vs R5 (`-45.0 ms` left to `20k`) |
| **`#1244` Cold Prefill `pp32768` (`first_tok=56`)** | **`12,492.36 tok/s`** (`2,623.04 ms`) | **`12,615.35 tok/s`** (`2,597.47 ms`) | H100 `+20.7%` vs R5 |
| **`#1244` `--qsa-parity-test` (`2048/4096/16384`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **PASS (`100%`)** |
| **`#1245` `T = 1` Decode (`--draft-k 0 --no-dflash`)** | **`223.57 tok/s`** (`4.44 ms`, `123` nodes) | **`188.79 tok/s`** (`5.26 ms`, `123` nodes) | `+9.3%` G4 / `+10.2%` H100 (`< 330/260` open; `<= 140` nodes PASS) |
| **`#1245` `512`-Tok `MTP K=2` & `DFlash2 B=8` Parity** | **`512/512` PASS (`first_diff=-1`)** (`232.6` MTP, `13.55 ms/step` B=8) | **`512/512` PASS (`first_diff=-1`)** (`235.0` MTP, `190.2` B=8 / `14.76 ms/step`, **`266.9` `t=0.6` PASS**) | **PASS (`100%` bit-exact)** |
| **Multi-Arch `.ptxb` (`sm_89`/`sm_90a`/`sm_120a`)** | `cubin:sm_120 (25746 KB)` | `cubin:sm_90 (26084 KB)` (`0 B` spills on all updated Hopper prefill + MoE coop kernels; `8 B` pre-existing `q4_hc_gdn_coop_1`) | `cubin:sm_89 (29463 KB)` built & verified |

Ephemeral VM `oa-bench-rc-h100` was deleted (`Listed 0 items` for `oa-bench-*`) and dedicated bench host `psionic-rtx6000-pylon` was stopped (`TERMINATED`) immediately post-run.

---

## 9. Round 7 (`2026-12-16` Lane G1 Hopper `pp4096` + Multi-Arch `T=1` Coop Roofline) (`oa-bench-g1-h100` & `oa-bench-g1-g4`)

### 9.1 Key Kernel & Runtime Upgrades (`psionic/platform/{cuda-host.{h,c},psionic-cuda-common.h,qwen4-cuda.c,qwen4-cuda-build.sh}`)

1. **`RC-01` (`#1244`) Cold Prefill (`+21.9%` H100 `pp4096`: `16,395 -> 19,982 tok/s` / `204.98 ms`; `+24.7%` H100 `pp32768`: `12,615 -> 15,728 tok/s`; Blackwell `15,756 tok/s >= 15k` PASS & `pp32768 +11.1%` -> `13,875 tok/s`):**
   - **Dynamic SMEM launch plumbing (`cuda-host.{h,c}`, `psionic-cuda-common.h`, `qwen4-cuda.c`):** Added `pc_launch_groups_smem`, `ps_cuda_set_max_dyn_smem`, `ps_cuda_launch_groups_pdl_smem`, and per-kernel `s->ksmem[Q4K_COUNT]` (`91,136 B` for `q4_sm90_fa3_qsa`, `51,200 B` for `q4_sm90_fp8_gemm_dense_128`, `88,064 B` for `q4_sm90_fp8_hc_up_mix`).
   - **2-Warpgroup `q_step=16` Dynamic-SMEM `FA3` QSA + `union16` (`q4_sm90_fa3_qsa`, `q4_qsa_union4`, `0 B` spills):** Upgraded `q4_sm90_fa3_qsa` to `2`-warpgroup `q_step=16` (`88 KiB` dyn SMEM) with `union16` (`l_dense=2`) in `q4_qsa_union4`, cutting Hopper QSA attention from `31.68 -> 17.42 ms` (`-14.26 ms`, `100.00%` `2048/2048` QSA parity, `cosine=1.00000000`, `max_abs_diff=0`).
   - **4-Stage Dynamic-SMEM TMA + 3-Slot Scale Ring (`q4_sm90_fp8_gemm_dense_128`, `q4_sm90_fp8_moe_{gu,dn}`, `0 B` spills):** Added `50 KiB` 4-stage TMA (`OA_LB(256, 2)`) with `blk0/blk1` unrolled registers and race-free 3-slot scale rings (`sh_sw[3]`/`sh_sx[3]`, `sh_s[3]`/`sh_sx[3]`, `sh_sd[3]`/`sh_sh[3]`) so `kick_tma` fires immediately after `wgmma.wait_group 1; __syncthreads();` before `accum_blk`. Enabled `h_tma` (`dn_tma = 2`) for `SWIZZLE_64B` `q4_sm90_fp8_moe_dn` + `BF16` `d_moe_slot_out` (`dn_tma |= 4`, `l_n_used = -8` in `q4_moe_hc_combine_norm`), cutting `dense_128` (`59.79 -> 41.48 ms`), `moe_gu` (`30.57 -> 24.08 ms`), `moe_dn` (`22.64 -> 15.68 ms`), and `moe_hc_combine_norm` (`19.08 -> 15.83 ms`, with `__ldcs`/`__stcs` streaming access).
   - **Fused `q4_sm90_fp8_hc_up_mix` (`0 B` spills, `84 KiB` dyn SMEM):** Fused `80x hc_up` + `q4_hc_mix_gate` + `q4_fp8_quantize_act_128` (`26.2 -> 14–15 ms` net) with bank-conflict-free `sm_xn[128][136]`.
   - **Bit-exact `M=64, N=32` `q4_df_mma_q8s_b8` (`16.83 -> 4.77 ms`, `0 B` spills) + Vectorized QSA Indexer (`q4_qsa_score_blocks_nb16`: `7.02 -> 3.43 ms`, `q4_qsa_select_topk`: `5.79 -> 1.11 ms`, `0 B` spills):** Added 4-token-chunk `M=64, N=32` MMA reuse for `n_tok >= 32`, `float4` SMEM-cached `q_idx` + `uint2` FP16 `k` loads in `q4_qsa_score_blocks_nb16`, early-exit register-cached `128 B`-SMEM radix top-k with warp `__ballot_sync`/`__popc` + `int4` compaction in `q4_qsa_select_topk`, and dense-chunk skip guard on the aux QSA path.
2. **`RC-02` (`#1245`) `T = 1` Cooperative Decode (`+27.1%` H100 -> `240.00 tok/s`, `123 <= 140` nodes, `512/512` Bit-Exact Greedy Parity on Both):**
   - **Unified `10.25 KiB` SMEM `sm120_replacements` (`q4_hc_{gdn,qsa_prep,moe}_coop_1`, `OA_LB_COOP_FAST = (256, 4)`):** Eliminated dead Coax fallback bodies and duplicate per-stage `__shared__` arrays (`21 KiB -> 10.25 KiB`), lifting active cooperative CTAs from `396 -> 528` (H100, turning on `split_k2` HC down, 1-pass HC up, 1-pass GDN out, and 2-pass MoE down) and `564 -> 752` (Blackwell, `6,016` warps -> 1-wave balanced `shexp`+routed Gate+Up with packed `fma.rn.f16x2` `oa_coop_dot32_nvfp4_f16`), capped at `4 * sms` in `qwen4-cuda.c`.
   - **8-Shard Cache-Line-Padded 2-Level Grid Barrier (`d_coop_sync` `512` u32s):** Replaced single-word atomic contention (`coax_p_q4_grid_barrier_lead` patched inside `build_ptx_bundle` so `COAX=skip` builds get it) with 8 cache-line-separated shards (`__nanosleep(4)`), plus fused idle-warp `ssm_beta_alpha` / `indexer_{k,q}` inside `oa_coop_dense_stage`, 1-pass `bf16x2`-staged `oa_coop_gdn_norm_gr_stage78`, 4-warp balanced Hopper `shexp` Down, and `l_apply_combine != 0` fast-path support.
   - **Known Follow-Up for Next Wave:** Cold H100 `--bench-pp 4096` reached `19,982.19 tok/s` (`204.98 ms`, `0.18 ms` shy of `20,000 tok/s`; `QSA-SCALE ctx=4096 prefill_delta_ms = 203.4 ms` = `20,138 tok/s`). On Blackwell `T=1`, replacing the 1-pass `a0..a3` loop in `oa_coop_hc_norm_down_stage12` with two `#pragma unroll 1` loops (`80x`/tok) to reach `0 B` spills at `64` regs cost `~0.95 ms` (`223.6 -> 181.6 tok/s`, while `DFlash2 B=8` jumped to `351.6 tok/s` and `MTP K=7` hit `413.8 tok/s`); restoring 1-pass `split_k2` HC down (or `OA_LB(256, 3)` on `sm_120a`) + native FP8/NVFP4 HC weights is the exact next step to close both `#1244` and `#1245`.

### 9.2 Round 7 Verified Hardware Summary (`oa-bench-g1-h100` H100 `sm_90a` & `oa-bench-g1-g4` RTX PRO 6000 `sm_120a`)

| Metric / Gate | RTX PRO 6000 (`sm_120a` NVFP4) | H100 80GB SXM5 (`sm_90a` FP8) | Gate Status |
|---|---:|---:|---|
| **Bundle DMA / `open_ms` (`RC-06`)** | **`1.23–1.24 s` / `1.60–1.69 s`** (`0` repack) | **`2.93–3.00 s` / `3.60–3.73 s`** (`0` repack) | **PASS (`<= 5.0 s`)** |
| **`#1244` Cold Prefill `pp4096` (`first_tok=60`)** | **`15,755.77 tok/s`** (`259.97 ms`) | **`19,982.19 tok/s`** (`204.98 ms`; `203.4 ms` QSA-SCALE) | **Blackwell `>= 15k` PASS**; H100 `+21.9%` vs R6 (`-0.18 ms` to `20k`, open) |
| **`#1244` Cold Prefill `pp32768` (`first_tok=56`)** | **`13,875.20 tok/s`** (`2,361.62 ms`, `+11.1%`) | **`15,728.26 tok/s`** (`2,083.38 ms`, `+24.7%`) | **PASS (`first_tok=56` bit-exact)** |
| **`#1244` `--qsa-parity-test` (`2048/4096/16384`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **PASS (`100%`)** |
| **`#1245` `T = 1` Decode (`--draft-k 0 --no-dflash`)** | **`181.57 tok/s`** (`5.49 ms`, `123` nodes) | **`240.00 tok/s`** (`4.13 ms`, `123` nodes) | H100 **`+27.1%` vs R6** (`-20 tok/s` to `260`); G4 follow-up noted (`<= 140` nodes PASS, open) |
| **`#1245` `512`-Tok `MTP` Greedy Parity** | **`512/512` PASS** (`K=2 290.0`, **`K=7 413.80 tok/s`**) | **`512/512` PASS** (`K=2 270.6`, **`K=7 347.59 tok/s`**) | **PASS (`100%` bit-exact)** |
| **`#1245` `512`-Tok `DFlash2 B=8` & `t=0.6` Parity** | **`512/512` PASS** (**`351.6 tok/s` B=8** `12.32 ms/step`, **`318.2 tok/s` `t=0.6`**) | **`512/512` PASS** (**`253.8 tok/s` B=8** `14.80 ms/step`, **`288.7 tok/s` `t=0.6`**) | **PASS (`100%` bit-exact, zero Lane 2B regression)** |
| **Multi-Arch `.ptxb` (`sm_89`/`sm_90a`/`sm_120a`)** | `cubin:sm_120 (24062 KB)` (**`0 B` spills** on all 14 updated kernels) | `cubin:sm_90 (24888 KB)` (**`0 B` spills** on 13/14 kernels; `8 B` stack / `4 B`/`12 B` spill on `q4_hc_moe_coop_1`) | `cubin:sm_89 (28947 KB)` **`0 B` spills** on all 14 kernels |

Both ephemeral SPOT VMs (`oa-bench-g1-h100` and `oa-bench-g1-g4`) were deleted immediately post-run (`Listed 0 items` for `oa-bench-g1*`) and `psionic-rtx6000-pylon` remained `TERMINATED`.

---

## 10. Round 8 (`2026-12-17` Lane G3B — `RC-01` `#1244` Closure & H100 `RC-02` `>= 260 tok/s` Closure) (`oa-bench-g3-h100` & `oa-bench-g3-g4`)

### 10.1 Key Kernel Upgrades (`psionic/platform/qwen4-cuda-build.sh`)

1. **`RC-01` (`#1244`) Cold Prefill Closure (`H100 pp4096 20,801–20,965 tok/s >= 20,000 PASS`; `Blackwell pp4096 16,310–16,325 tok/s >= 15,000 PASS`; `0 B` spills across `sm_89`/`sm_90a`/`sm_120a`):**
   - **Coalesced `float4` + 8-byte-aligned `sh_u.kbf[64][36]` `q4_gdn_wy_prep64` (`OA_LB(128, 4)`, `9.82 -> 6.61 ms`, `-3.21 ms`, `0 B` spills):** Replaced strided scalar `K`/`Q` global reads in Steps 1A, 1B, and 3 with coalesced `float4` loads, eliminated the redundant `4096`-float global zero-fill pass in Step 1B, replaced runtime integer division/modulo in the 6-step block-doubling UT inversion with compile-time bit shifts, and vectorized `l_wy_buf` stores with `float2`/`float4` `__stcs`.
   - **Prefetched Streaming `q4_gdn_conv_l2` (`OA_LB(32, 16)`, `0 B` spills) + Streaming HC Norms:** Added 1-ahead `__ldcs` software prefetch + fast `__expf` SiLU in `q4_gdn_conv_l2`, branchless bitmask `isfinite` in `q4_fp8_quantize_act_128`, and `__ldcs` streaming residual reads in `q4_hc_norm_q8_512` & `q4_moe_hc_combine_norm`.
2. **`RC-02` (`#1245`) `T = 1` Cooperative Decode (`H100 240.0 -> 267.46 tok/s >= 260 PASS`; `Blackwell 181.6 -> 220.09 tok/s`, `+38.5 tok/s`; `DFlash2 B=8` `344.09` H100 / `438.56` Blackwell; `512/512` Bit-Exact Greedy Parity on Both):**
   - **1-Pass Register-Resident `oa_coop_hc_norm_down_stage12` (`0 B` spills at `OA_LB(256, 4)`):** Restored 1-pass `a0..a3` accumulation with overlapped `uint4` weight prefetch right before `__syncthreads()`, immediately recovering `+34.5 tok/s` on Blackwell and `+8.9 tok/s` on H100.
   - **Concurrent `router + shexp` Gate+Up Overlap + 97%-Occupancy 1-Row/Warp H100 MoE Gate+Up (`q4_hc_moe_coop_1` / `oa_coop_moe_tail`, `0 B` spills):** Scheduled Shared Expert Gate+Up on idle CTAs (`257..320` on H100, `257..384` on Blackwell) concurrently with `oa_coop_q8s_2048_stage` router (`0..256`), lifted Hopper routed MoE Gate+Up from `2,304` to `4,096` warp-tasks (`97%` of `4,224` warps in 1 wave, `4` vs `8` iterations), converted `cur_buf`/`moe_hidden` SMEM staging to 1-pass `float4`, and parallelized `sm_sh_buf` across all `8` warps.
   - **Zero-Spill `T = 1` `sm_x[2048]` `lm_head` Fast Paths (`q4_sm90_fp8_gemv_small` `OA_LB(128, 4)` `221 -> 188 us`; `q4_sm120_mxfp8_gemv_small` `370 -> 352 us`):** Added `__shared__ float sm_x[2048]` `uint4` 512B-burst SWIZZLE_64B paths eliminating the final `8 B` `sm_90a` spill (`0 B` stack, `0 B` spills across all 11 updated kernels on `sm_89`, `sm_90a`, and `sm_120a`).

### 10.2 Round 8 Verified Hardware Summary (`oa-bench-g3-h100` H100 `sm_90a` & `oa-bench-g3-g4` RTX PRO 6000 `sm_120a`)

| Metric / Gate | RTX PRO 6000 (`sm_120a` NVFP4) | H100 80GB SXM5 (`sm_90a` FP8) | Gate Status |
|---|---:|---:|---|
| **Multi-Arch `.ptxb` (`sm_89`/`sm_90a`/`sm_120a`)** | `cubin:sm_120 (24194 KB)` (**`0 B` spills**) | `cubin:sm_90 (24908 KB)` (**`0 B` spills**) | `264.8 MB` 6-slice `.ptxb` (`cubin:sm_89` **`0 B` spills**) **PASS** |
| **`#1244` Cold Prefill `pp4096` (`3/3` runs, `first_tok=60`)** | **`16,309.91–16,325.25 tok/s`** (`250.90–251.14 ms`) | **`20,801.24–20,965.44 tok/s`** (`195.37–196.91 ms`; `194.0 ms` QSA-SCALE) | **PASS (`>= 20k` H100 & `>= 15k` G4)** |
| **`#1244` Cold Prefill `pp32768` (`first_tok=56`)** | **`14,742.50 tok/s`** (`2,222.69 ms`, `+6.3%`) | **`16,329.74 tok/s`** (`2,006.65 ms`, `+3.8%`) | **PASS (`first_tok=56` bit-exact)** |
| **`#1244` `64K` Passkey (`--passkey-ctx 65536`)** | **`12,767.8 tok/s` (`reply="73941"` `PASS`)** | **`13,616.1 tok/s` (`reply="73941"` `PASS`)** | **PASS (`9.43` / `10.19 ms/tok` @ `65.9K`)** |
| **`#1244` `--qsa-parity-test` (`2048/4096/16384`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **`100.00%` (`2048/2048`, `cos=1.0`, `diff=0`)** | **PASS (`100%`)** |
| **`#1245` `T = 1` Decode (`--draft-k 0 --no-dflash`, `123 <= 140` nodes)** | **`219.99–220.09 tok/s`** (`4.54 ms`, `+38.5` vs R7) | **`266.95–267.46 tok/s`** (`3.74 ms`, `+27.5` vs R7) | **H100 `>= 260` PASS** (`123 <= 140` nodes, `0 B` spills; G4 `< 330` open) |
| **`#1245` `512`-Tok `MTP` Greedy Parity (`K=1..4`)** | **`512/512` PASS** (`K=2 284.09`, `K=4 283.79 tok/s`) | **`512/512` PASS** (`K=2 259.52`, `K=4 263.76 tok/s`) | **PASS (`100%` bit-exact)** |
| **`#1245` `512`-Tok `DFlash2 B=8` (`K=1..7`) & `t=0.6`** | **`512/512` PASS** (**`438.56 tok/s` `K=7`**, `231.58` `t=0.6`) | **`512/512` PASS** (**`344.09 tok/s` `K=7`**, `176.30` `t=0.6`) | **PASS (`100%` bit-exact, `+87`/`+90 tok/s` vs R7)** |

Both ephemeral bench VMs (`oa-bench-g3-h100` in `us-central1-a` and `oa-bench-g3-g4` in `us-south1-a`) were deleted immediately upon verification (`Listed 0 items.`).
