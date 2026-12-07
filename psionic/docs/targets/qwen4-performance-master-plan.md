# Theory & Master Plan for 3×–8× Qwen4-35B-A3B Performance in Psionic

**Canonical Baseline Audited:** `OpenAgentsInc/psionic` @ `28dc00773a` (initial baseline) → **`9ac213e496` (Waves 1–2B / Phases 1–5 shipped)**, `OpenAgentsInc/coax` @ `07d2f5b` → **`5e67005` (`7f26dc4` + `f2fcb2a` shipped)**, and `OpenAgentsInc/openagents` @ `6299696535` → **`e218e5bf7c` (`#14357` shipped)**.

**Committed Specs & GitHub Tracking Issues:**
- **Wave 1–3 Shipped (`CLOSED`):** `OpenAgentsInc/psionic` [#1178](https://github.com/OpenAgentsInc/psionic/issues/1178) ([#1173](https://github.com/OpenAgentsInc/psionic/issues/1173)–[#1177](https://github.com/OpenAgentsInc/psionic/issues/1177)), `OpenAgentsInc/coax` [#4](https://github.com/OpenAgentsInc/coax/issues/4), `OpenAgentsInc/openagents` [#14357](https://github.com/OpenAgentsInc/openagents/issues/14357) — Canonical doc: `psionic/docs/targets/qwen4-performance-master-plan.md`
- **Post-Wave-1..5 Empirical Audit & Phases 6–8 Roofline Closure Plan:** See **Part VI** and **Part VII** below for the exact `PM_PASS_PROF` / `PC_PASS_PROF` reconciliation of all four terms of the Master Multiplicative Identity and the concrete Phase 6–8 roadmap.

> [!IMPORTANT]
> **Core Thesis:** Qwen4-35B-A3B is **not** a generic Transformer, and treating it like one leaves **3×–4× on Apple Silicon Metal 4** and **5×–8× on NVIDIA CUDA** on the table. Its hybrid geometry — **81 Hyper-Connection (`HC=4`) sublayers** (`0.342B` active params), **30 Gated DeltaNet (`GDN`) linear-recurrence layers** (`1.011B` active params + `60 MiB` state), **10 Sparse GQA (`QSA`) layers** (`0.286B` active params), **40 layers of `256`-expert top-`8` + `1` shared MoE** (`1.154B` active params), **Layer-1 `20B` host-mmap PLE**, **untied `248,320`-vocab LM head** (`0.509B` active params), and **`blk.40` NextN MTP** — activates **`3.322B` parameters (`6.643 GFLOP`) per token**, reading **`2.41 GB` (`Q4_K_M` w/ `Q8S` HC)** to **`2.35 GB` (`UD-IQ2_XS`)** of weights.
>
> Today's gap (`52.4 tok/s` = `21%` peak BW on M5 Max; `48.4 tok/s` = `17%` of current active-byte BW and `<11%` of repacked `IQ3`/`Q4` BW on RTX 4080; `1.26×` / `1.07×` MTP gains) is explained completely by **five coupled physical mechanisms** proven below via hardware counter profiles, compiled `sm_89` PTX/SASS, and `applegpu_g17s` AIR/LLVM inspection — **every one of which is solvable inside Coax + Psionic C + OpenAgents without a single hand-written `.cu` or `.metal` kernel.**

### Locked Architectural Decisions (2026-12-04 Sign-Off)

1. **Upstream Coax GPU Backend First (`OpenAgentsInc/coax`):** Land all 7 general GPU compiler & compute stdlib primitives (`--release` GPU `versioned_for` slice-bounds hoisting, `#pragma METAL fp contract(fast)` + CUDA `--fmad=true` fast-contract math, `cu_dp4a` / `cu_shfl_xor_*` / `cu_f16_to_f32` / `cu_ldg_u32x4` / `am_load_u32x4`, multi-warp `for thread:` admission in `compute.coax`, 32-bit `Narrow` in `emit_cuda` with `NARROW_BOUND = 1<<30`, `const __restrict__` read-only view pointers, and adjacent barrier elision) directly in **`OpenAgentsInc/coax`** upstream first (preserving zero downstream dependencies), then bump `vendor/coax` in `OpenAgentsInc/psionic`.
2. **Default State & KV Precision (`kv_q8` + `BF16` Persistent GDN State):**
   - **QSA KV Cache:** Group-32 `int8` + `f16` scale (`kv_q8`, `26 MB/1K` vs. `100 MB/1K` `BF16`) + `FP16` `k_pool` becomes the **default** once validated against the $\Delta\text{PPL} < 0.005$ / $\text{KL} < 0.0015$ / $\ge 99.5\%$ block-overlap gate (`--kv-bf16` retained as a diagnostic override). On `<= 16 GB` GPUs when context exceeds `64K`, **Walsh-Hadamard `q4_0` KV (`--kv-q4`, `14 MB/1K`)** activates automatically so `256K` context fits in `1,760 MiB` (`k8v4` fallback if any head drops below `99%` passkey accuracy).
   - **Gated DeltaNet Recurrent State:** Persistent `gdn_ssm_buf` defaults to **`BF16` (`30 MiB` across 30L, `-50%` state DRAM traffic)** while keeping intra-step `t = 0..T-1` register evolution and the `0.94 MiB/slot` Rank-1 $(\gamma_t, k_t, d_t)$ journal in exact **`FP32`** ($\text{KL} < 2 \times 10^{-4}$, `--gdn-f32` diagnostic override).
3. **Maximum-Throughput 16 GB Trunk Repack (`B_step = 1.58 GB`):** Ship **both** a canonical fast `16 GB` OpenAgents catalog preset (`IQ2_XS`/`IQ3_XXS` routed experts + `IQ4_XS`/`Q4_K` GDN/QSA/shared-expert trunk + `Q8S` HC + `Q4_0` `blk.40`/`dvocab`) **and** an automatic disk-cached first-load trunk repack (`~/.openagents/cache/psionic/repack-<sha256>.bin`) whenever a stock community `UD-IQ2_XS` GGUF is opened (requantizing oversized `Q8_0`/`Q6_K` GDN/QSA/shexp trunk matrices to 128-bit warp-interleaved `Q4_K`/`IQ4_XS` + `Q8S` HC), unlocking the `285–315 tok/s` `T=1` and `520–640 tok/s` speculative envelope on 16 GB GPUs.
4. **OpenAgents Desktop Local Sampling Defaults (`psionicProviderPlugin.ts`):** Default local Qwen4 coding and agentic tool turns to **`temperature: 0.0`, `repeat_penalty: 1.0`** so `40.9K` `dvocab` + lossless Top-2 tree verification run 100% on GPU with zero `248K` CPU scans/`qsort`s; route explicit creative (`temperature > 0` or `repeatLevel > 0`) turns through the 2-stage GPU `top_k <= 64` + sparse penalty-mask kernel so `dvocab` stays active in all modes.

---

## Part I — Executive Summary & Concrete Target Envelope

### 1.1 Resolution of the Two Baseline Mysteries

1. **Why Apple M5 Max (`40`-core GPU, `614 GB/s` peak / `~520 GB/s` sustained unified DRAM) sits at `52.43 tok/s` `T=1` (`~19.1 ms`) and gets only `1.26×` (`66.2 tok/s`) from MTP `K=4` despite `76085831`:**
   - **`657–677` chip-wide `MTLStageDispatch` barriers across `829` launches per token:** Hardware counter profiling (`PM_PASS_PROF=1`) proves Hyper-Connections alone still consume **`4.90 ms` (`23.2%` of GPU pass time)** for `364 MB` of `Q8S` weights (`74 GB/s` = **12% of peak BW**), while small projections (`90×` `proj4_bf16_v2`, `40×` 1-warp `moe_route_1`, `90×` split GDN kernels) burn another **`3.5 ms`** in barrier-drain and low-occupancy ramp overhead.
   - **Zero `FMA` contraction + zero vectorized loads in Coax MSL codegen:** `metal-host.m` sets `MTLMathModeSafe` without `#pragma METAL fp contract(fast)` (unlike `ergo-metal.c`), emitting **`0` `fma` instructions** and **`0` `float4`/`uint4` vector loads** across all hot kernels (`fmul` + `fadd` doubled, scalar `f32` activation loads guarded by `icmp`+`br`).
   - **MTP `T=5` (`K=4`) verify slows down by `2.28×` (`21.16 ms -> 48.34 ms`):** Two distinct physical causes multiply: (a) **MoE `256`-expert Birthday-Paradox fanout** activates `~34.6` unique experts/layer instead of `8`, inflating MoE DRAM reads `4.33×` (`609 MB -> 2,638 MB`, `4.16 ms -> 15.81 ms`), AND (b) **dense/HC/LM-head ALU & VGPR collapse** (`encode_linear` switches `rows <= 16,384` from `proj16` to `proj4` at `n_tok >= 2`, stalling on `5×` scalar uncontracted FP32 math so constant-weight dense ops slow down **`2.53×`**!). Meanwhile, hardcoded `step_min_p = {0.35, 0.70, 0.85}` clamps `K=4` back to `~1.7` accepted tokens (`47` vs `52` verify calls), synchronous CPU PLE gather blocks `0.5–6.5 ms` before Metal encoding starts, and OpenAgents Desktop's `temperature: 1.0` + post-tool penalties push sampling onto `248K`-float CPU scans and disable `dvocab`.

2. **Why NVIDIA RTX 4080 (`sm_89`, `16,376 MiB`, `716.8 GB/s` peak / `~630 GB/s` sustained) sits at `48.41 tok/s` `T=1` and `51.79 tok/s` (`1.07×`) MTP `K=2` on `UD-IQ2_XS`:**
   - **Surprise GGUF Discovery — `UD-IQ2_XS` reads `2.35 GB` of weights + `0.13 GB` GDN state = `2.48 GB/tok`:** Direct GGUF header audit reveals Unsloth Dynamic (`UD-`) quantizes *only* the `256` routed experts (`332.4 MB` active across `IQ2_S` `[47%]`, `IQ2_XS` `[40%]`, `IQ3_XXS` `[13%]`), while leaving `GDN` (`733.6 MB` in `Q8_0`/`Q6_K`/`Q5_K`), `LM head` (`417.2 MB` `Q6_K`), `HC` (`330.2 MB` `Q8_0`/`Q6_K`), `QSA` (`239.0 MB` `Q6_K`), and `shexp` (`221.8 MB` `Q8_0`) larger than `Q4_K_M`!
   - **Compiled `sm_89` PTX/SASS Pathology (`cuobjdump` verified):** Inlining the 20-way `q4_dequant_chunk8` switch 12× bloats `q4_moe_up_gate` to **`126,029` PTX lines (`7.49 MB` `.ptxb` -> `74.8 s` cold driver JIT!)**, **`137` registers/thread (`25%` SM occupancy)**, **`14,627` branches**, **`0` `dp4a`**, **`0` `ld.global.v4`**, **`0` `FFMA` (`--fmad=false`)**, random global-VRAM `d_grids` gathers, 7 shared-memory zero-fill barriers at entry, and 16-thread serial shared-mem reductions.
   - **MTP `K=2` (`1.07×`) Collapse:** `T > 1` drops 100% out of CUDA Graphs (`~1,380` uncaptured `cuLaunchKernel` calls + `3–4` stream syncs), routes dense GEMMs into `q4_mmvq_nb8` (**`STACK: 64` bytes/thread -> inner-loop `.local` memory accumulator spills!**), performs **zero MoE expert deduplication**, evaluates the full `417 MB` `248K` LM head on every draft step, runs an eager **3rd `blk.40` pass** on commit, and executes `61` `Q4K_COPY_F32` launches on rollback (plus `5×` `248K`-element CPU `qsort`s when `temp > 0`!).

### 1.2 Physics-Grounded Target Envelope (Baseline → Phase 1 → Phase 2 → Phase 3 → Phase 4/5 → Roofline)

> [!NOTE]
> **Roofline Definitions:** `Physical Roofline` = `100%` of hardware peak DRAM bandwidth (`BW_peak / B_opt`) for decode and `100%` BF16/FP8 Tensor/Neural-Accelerator TFLOP/s for prefill; sustained practical ceiling on fused multi-layer graphs is `75–82%` of sustained `memcpy` bandwidth (`~66–72%` of theoretical `BW_peak`). All speculative targets preserve **100% lossless trunk verification** (`--mtp-parity-test exact_match=PASS`).

| Hardware Tier & Checkpoint | Metric | Verified Baseline (`28dc0077`) | Phase 1 (Quick Wins + Desktop Loop) | Phase 2 (Coax Codegen + GDN/HC Core) | Phase 3 (`dp4a`/SIMD + Graph/Spec `K=5`) | Phase 4–5 (Tree + KV `q8`/`q4` + AST/XML) | Physical Hardware Roofline |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max (128 GB)**<br>`614 GB/s` peak (`~520 GB/s` sus)<br>`Q4_K_M` → `UD-IQ4_XS` (`B_opt = 2.02 GB`) | **Decode `T=1` (tok/s)** | `52.4` | `68` | `118` | `168` | **`195–210`** | `304` (`257` sus) |
| | **Decode Coding + Spec (tok/s)** | `62.0` *(Desktop: `~46`)* | `105` | `185` | `285` | **`350–420`** | `580+` |
| | **Decode Prose + MTP (tok/s)** | `66.2` | `92` | `155` | `225` | **`265–295`** | `440` |
| | **Prefill `pp4096` (tok/s)** | `~560` *(w/ MTP)* / `652` | `1,350` | `2,800` | `4,200` | **`5,200–6,400`** | `~11,500` |
| | **Cold / Warm Prefix TTFT (ms)** | `5,600` / `219` | `1,800` / `65` | `950` / `28` | `650` / `16` | **`<120` (disk snap) / `<12`** | `<5` |
| | **Decode @ 32K / 128K / 256K (tok/s)** | `49` / `44` / `38` (`27.2 GiB`) | `64` / `58` / `50` | `114` / `108` / `98` | `162` / `154` / `142` | **`190` / `182` / `170` (`21.8 GiB`)** | `295` / `285` / `270` |
| **Apple M3/M4 Pro/Max (36–48 GB)**<br>`273–410 GB/s` peak<br>`UD-IQ4_XS` (`48G`) / `UD-IQ3_M` (`36G`, `B_opt = 1.72 GB`) | **Decode `T=1` (tok/s)** | `28–36` *(est / swap risk on 36G)* | `44–55` | `78–98` | `108–138` | **`125–160`** | `159–238` |
| | **Decode Coding + Spec (tok/s)** | `34–44` | `68–86` | `125–158` | `185–235` | **`230–300`** | `420+` |
| | **Decode Prose + MTP (tok/s)** | `36–46` | `60–75` | `105–132` | `148–188` | **`175–220`** | `320` |
| | **Prefill `pp4096` (tok/s)** | `320–450` | `850–1,100` | `1,600–2,200` | `2,400–3,300` | **`3,000–4,200`** | `~7,500` |
| | **Cold / Warm Prefix TTFT (ms)** | `8,500` / `340` | `2,600` / `95` | `1,400` / `40` | `950` / `22` | **`<160` / `<18`** | `<8` |
| | **Decode @ 32K / 128K / 256K (tok/s)** | `32` / `OOM` (`36G`) | `48` / `42` / `OOM` | `88` / `82` / `74` | `122` / `115` / `105` | **`142` / `135` / `124` (`22.4 GiB` in `36G`)** | `215` |
| **NVIDIA RTX 4080 (16 GB)**<br>`sm_89`, `716.8 GB/s` peak (`~630 GB/s` sus)<br>`UD-IQ2_XS` → repacked `IQ2_XS`+`Q4` trunk (`B_opt = 1.58 GB`) | **Decode `T=1` (tok/s)** | `48.4` | `72` | `135` | `245` | **`285–315`** | `454` (`399` sus) |
| | **Decode Coding + Spec (tok/s)** | `51.8` *(Desktop: `~28`!)* | `115` | `215` | `420` | **`520–640`** | `850+` |
| | **Decode Prose + MTP (tok/s)** | `~49` | `96` | `175` | `335` | **`395–450`** | `620` |
| | **Prefill `pp4096` (tok/s)** | `~847` | `1,450` | `3,200` | `5,800` | **`7,500–9,500`** | `~18,000` |
| | **Cold JIT+Open / Warm TTFT (ms)** | `76,034` (`1,800` warm) / `263` | `2,200` / `85` | `1,400` / `32` | `950` / `15` | **`<150` (disk snap) / `<10`** | `<5` |
| | **Decode @ 32K / 128K / 256K (tok/s)** | `46` (`14.7 GiB`) / `OOM` / `OOM` | `68` / `OOM` / `OOM` | `130` / `122` (`kv_q8`) / `OOM` | `238` / `225` / `205` (`q4_0` KV) | **`280` / `268` / `248` (`15.1 GiB` @ 256K!)** | `430` |
| **NVIDIA RTX 3090 / 4090 (24 GB)**<br>`sm_86`/`sm_89`, `936–1,008 GB/s`<br>`UD-IQ4_XS` (`B_opt = 1.92 GB`) | **Decode `T=1` (tok/s)** | `~58–68` *(est)* | `90–105` | `165–190` | `270–315` | **`315–360`** *(exceeds Strata `181.4`)* | `488–525` |
| | **Decode Coding + Spec (tok/s)** | `~65–75` | `145–170` | `265–310` | `460–540` | **`560–680`** *(exceeds Strata `319.6`)* | `920+` |
| | **Decode Prose + MTP (tok/s)** | `~62–72` | `120–140` | `215–250` | `370–430` | **`430–495`** *(exceeds Strata `288.8`)* | `680` |
| | **Prefill `pp4096` (tok/s)** | `~1,050–1,350` | `2,000` | `4,500` | `8,500` | **`11,000–15,000`** | `~24,000+` |
| | **Cold / Warm Prefix TTFT (ms)** | `~65,000` / `220` | `2,000` / `70` | `1,200` / `25` | `800` / `12` | **`<120` / `<8`** | `<4` |
| | **Decode @ 32K / 128K / 256K (tok/s)** | `62` / `56` / `OOM` (`26.2 GiB`) | `95` / `88` / `OOM` | `175` / `166` / `152` (`kv_q8`) | `290` / `278` / `260` | **`335` / `322` / `305` (`22.4 GiB` @ 256K)** | `500` |
| **NVIDIA RTX 5090 (32 GB)**<br>`sm_120`, `1,792 GB/s` peak (`~1,520 GB/s` sus)<br>`Q4_K_M` / `UD-IQ4_XS` (`B_opt = 1.98 GB`) | **Decode `T=1` (tok/s)** | `~95–115` *(est)* | `155` | `285` | `465` | **`540–610`** | `905` (`768` sus) |
| | **Decode Coding + Spec (tok/s)** | `~105–125` | `250` | `460` | `810` | **`980–1,180`** | `1,600+` |
| | **Decode Prose + MTP (tok/s)** | `~100–120` | `205` | `375` | `650` | **`760–860`** | `1,200` |
| | **Prefill `pp4096` (tok/s)** | `~1,800` | `3,500` | `8,500` | `16,000` | **`22,000–28,000`** | `~45,000+` |
| | **Cold / Warm Prefix TTFT (ms)** | `~55,000` / `160` | `1,600` / `45` | `900` / `16` | `600` / `8` | **`<90` / `<5`** | `<3` |
| | **Decode @ 32K / 128K / 256K (tok/s)** | `105` / `95` / `82` | `150` / `140` / `125` | `275` / `265` / `248` | `455` / `440` / `415` | **`560` / `545` / `520` (`23.6 GiB` @ 256K)** | `860` |

---

## Part II — Empirical Bottleneck Anatomy (Where Every Millisecond Goes Today)

### 2.1 Ground-Truth Audit of Already-Shipped Optimizations (`f1a4226f`, `76085831`, `28dc0077`)

To guarantee **zero duplicate proposals**, we first verified every optimization already live on `origin/main`:
- **Already in Metal 4 ([qwen4-metal.c](../../platform/qwen4-metal.c), [kernels.coax](../../lib/qwen4/kernels.coax), [metal-host.m](../../platform/metal-host.m)):**
  - `MTL4CommandQueue` + persistent `MTLResidencySet` + double-buffered 8 MiB zero-copy argument ring (`pm_begin_concurrent_slot`, [metal-host.m](../../platform/metal-host.m#L86-L125)).
  - 32-bit `u32` row-sliced `Q4_K` (`q4k_proj4_q4k_u32`, `q4k_proj16_q4k_u32`, [kernels.coax](../../lib/qwen4/kernels.coax#L5174-L5421)) and literal-shift `Q6_K` (`q4k_proj4_q6k_v2`, `q4k_proj16_q6k_v2`, [kernels.coax](../../lib/qwen4/kernels.coax#L5424-L5762)).
  - Session-open GPU `BF16 -> Q8S` (`34 B / 32 elems`) Hyper-Connection quantization (`init_turbo_weights`, [qwen4-metal.c](../../platform/qwen4-metal.c#L2447-L2604)), fused `q4k_hc_up_mix_q8s`, folded `q4k_hc_combine_norm` (on `hc_ffn` only), and fused `q4k_moe_hc_combine`.
  - Pre-packed `[257, 2048]` BF16 merged router (`ffn_gate_inp` + `ffn_gate_inp_shexp`), fused `q4k_shexp_gu_q4k`, 1-warp `q4k_moe_route_1` (`T=1`), indirect-dispatched `q4k_moe_route_nb` + `q4k_moe_gu_q4k_nb` (`T=2..8`), and fused `q4k_gdn_conv_l2`.
  - `40,960`-row `Q8S` `dvocab` draft head (`87.0 MB`), online-softmax confidence argmax (`q4k_argmax_conf_s1/s2`), 4-gram CPU `SuffixDrafter` over `s->live_tokens`, single-launch `q4k_mtp_commit_state`, and deferred `mtp_pend_h_buf` KV catch-up.
- **MISSING in CUDA ([qwen4-cuda.c](../../platform/qwen4-cuda.c), [kernels-cuda.coax](../../lib/qwen4/kernels-cuda.coax)):**
  - **Every single item from `f1a4226f` and `76085831` above is absent in CUDA** — CUDA only received `.ptxb` bundling, Windows Winsock2 portability, and SSE startup/prefill status callbacks in `28dc0077`.

---

### 2.2 Apple M5 Max (`Q4_K_M`) Empirical Decode Breakdown (`T=1` vs `T=5` Verify)

Measured directly on localhost **Apple M5 Max** (`40` GPU cores, `applegpu_g17s`, `128 GB` RAM) via `MTLCounterSampleBuffer` hardware timestamps (`PM_PASS_PROF=1`). Normal concurrent Metal 4 `T=1` step time is **`19.07 ms` (`52.43 tok/s`)**; per-kernel counter mode (`829` passes) sums to **`21.164 ms`** pure kernel execution:

| Subsystem (`T=1`, `Q4_K_M` + `Q8S` HC) | Launches / Barriers | Active DRAM R+W (MB) | Measured GPU (ms) | % of Step | Achieved BW (GB/s) | % of `614 GB/s` | Root Cause & Exact Source Location |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Hyper-Connections (`81` sublayers)**<br>`hc_up_mix_q8s` (`2.171 ms`) + `proj2_q8s` (`1.692 ms`) + `hc_combine_norm` (`1.038 ms`) | `243` / `243` | `385.1` | **`4.901`** | **`23.2%`** | **`78.6`** | `12.8%` | `3` serial launches + `3` full-chip barriers/sublayer ([qwen4-metal.c](../../platform/qwen4-metal.c#L1255-L1298)); `hc_combine_norm` launches only **`4` TGs** on 40 cores; `hc_up` `cols=256` runs `1` loop iter/lane; `7` `threadgroup_barrier`s in `hc_up_mix_q8s`. |
| **MoE Routed Experts (`40 × top-8`)**<br>`moe_gu_q4k_1` (`2.400 ms`) + `moe_dn_q4k` (`0.900 ms`) + `moe_dn_q6k` (`0.857 ms`) | `80` / `80` | `609.5` | **`4.157`** | **`19.6%`** | **`146.6`** | `23.9%` | `0` `fma` (`MTLMathModeSafe` lacks `contract(fast)`), `0` `float4` loads (`180–407` scalar loads w/ bounds branches in LLVM IR), `cols=512` in `moe_dn` gives only `2` superblocks/lane across `1,024` TGs; non-interleaved `gate`/`up` (`16` scattered streams). |
| **MoE Router + Shared Expert + Combine (`40L`)**<br>`w_rt` BF16 (`~0.62 ms`) + `shexp_gu` (`0.715 ms`) + `route_1` (`0.557 ms`) + `shexp_dn` (`~0.58 ms`) + `moe_hc_comb` (`0.461 ms`) | `200` / `120` | `118.2` | **`2.933`** | **`13.9%`** | **`40.3`** | `6.6%` | `moe_route_1` launches **`1` warp (`32` threads)** followed by a full-GPU barrier `40×`/tok ([qwen4-metal.c](../../platform/qwen4-metal.c#L1703)); `moe_hc_combine` (`8` TGs) is NOT folded into next layer's `hc_attn_norm` (`+40` barriers). |
| **30× Gated DeltaNet (`GDN`)**<br>`qkv_gate` + `beta_alpha` + `ssm_out` (`~4.15 ms`) + `conv_l2` (`0.345 ms`) + `recurrence` (`0.458 ms`) + `norm_gate` (`0.230 ms`) | `180` / `150` | `794.7` *(`668.9` wt + `125.8` F32 state)* | **`5.183`** | **`24.5%`** | **`153.3`** | `25.0%` | `ssm_beta_alpha` `[64, 2048]` BF16 runs `16` TGs (`~15 µs` floor × `30`); `conv_l2` -> `recurrence` -> `norm_gate` split across `3` launches & `3` barriers ([qwen4-metal.c](../../platform/qwen4-metal.c#L1538-L1577)); `125.8 MB` F32 state R+W. |
| **10× Sparse GQA (`QSA`, `ctx < 4K`)**<br>5 projs (`~1.88 ms`) + 6 attn/idx kernels (`0.524 ms`) | `120` / `60` | `197.0` | **`2.404`** | **`11.4%`** | **`81.9`** | `13.3%` | `5` separate small matvecs (`q`, `k`, `v`, `idx_k`, `idx_q`) instead of `1` merged `[10368, 2048]` projection; `6` tiny post-proj kernels (`1–20` items each). |
| **Untied `248,320` LM Head (`Q6_K`)** | `1` / `0` | `417.2` | **`1.536`** | **`7.3%`** | **`271.6`** | `44.2%` | Best-utilized kernel, but scalar `u16` `Q6_K` unpacking (`10` `u16` loads/lane, `0` `fma`) + **CPU linear scan over `248,320` floats** (`logits_mode == 1` skips GPU argmax at [qwen4-metal.c](../../platform/qwen4-metal.c#L2300)!). |
| **Embed + `blk.1` PLE (Host + GPU)** | `5` / `4` | `12.5` | **`0.050`** *(GPU)* + **`0.18`** *(CPU)* | `0.2%` | — | — | CPU `qwen4_ple_gather_f32` runs **synchronously before `pm_begin_concurrent_slot`** ([qwen4-metal.c](../../platform/qwen4-metal.c#L2186-L2214)), zero GPU overlap. |
| **TOTAL (`T=1` Pure Trunk)** | **`829` / `657`** | **`2,534.2 MB`** | **`21.164 ms`** *(`19.07 ms` M4 e2e)* | **`100%`** | **`132.9`** *(e2e)* | **`21.6%`** | *Plus when `mtp_ready==1` & `draft_k==0`, `qwen4_step` still runs `blk.40` (`+1.1 ms`, `+1` `pm_wait`)!* |

#### Diagnosis: Why Metal 4 MTP Yields Only `1.26×` (`66.2 tok/s`) on `K=4` and `62.0 tok/s` on Coding

Hardware profiling of a forced **`T=5` (`K=4`) trunk verify pass** (`PM_PASS_PROF=1`, `842` launches) alongside **`blk.40` drafting** (`1.070 ms`/step) and **`q4k_mtp_commit_state`** (`0.284 ms` + `1` `pm_wait`) reveals why `T=5` verify explodes from **`21.16 ms` (`T=1`) to `48.34 ms` (`2.28×` slower)**:

| MTP `K=4` Cycle Component (M5 Max) | `T=1` GPU (ms) | `T=5` (`K=4`) GPU (ms) | Slowdown Ratio | Physical & Code Root Cause |
| :--- | ---: | ---: | ---: | :--- |
| **40× MoE Routed `gate+up` + `down`** | `4.157` | **`15.811`** | **`3.80×`** | **256-Expert Birthday Paradox:** `5 × 8 = 40` slots activate `~34.6` unique experts/layer (`2,638 MB` vs `609 MB` = `4.33×` DRAM bytes; `85%` of TGs have `ce == 1`). |
| **Dense `Q4_K` + `Q6_K` Trunk Projections** | `4.611` | **`11.684`** | **`2.53×`** | **Weight bytes are `1.00×` identical**, yet [qwen4-metal.c](../../platform/qwen4-metal.c#L1141) switches `use_p4 = (rows <= 16384)` at `n_tok >= 2` (`proj16` -> `proj4`, `4×` L1 `x` reads) while `5×` uncontracted scalar FP32 math + `40` checked `x` loads/step make kernels ALU/branch-bound! |
| **81× Hyper-Connections (`Q8S`)** | `4.901` | **`11.034`** | **`2.25×`** | `q4k_hc_up_mix_q8s` slows `3.08×` (`2.17 -> 6.69 ms`) and `q4k_proj2_q8s` slows `1.97×` (`1.69 -> 3.33 ms`) for the **exact same `385 MB` weights** due to scalar multi-token loop & VGPR drop. |
| **`248,320` LM Head (`w_output` `Q6_K`)** | `1.536` | **`3.352`** | **`2.18×`** | Same `417.2 MB` weights, but `q4k_proj16_q6k_v2`'s `nb >= 2` branch holds `20` accumulators + `40` `x` regs, halving occupancy and doubling ALU time (`124 GB/s`). |
| **30× GDN Recurrence + `240 MiB` Ring Write** | `1.033` | **`1.720`** | **`1.67×`** | Streams `F32` state across `t=0..4` AND writes `4 × 60 MiB = 240 MiB` to `gdn_ssm_ring` ([kernels.coax](../../lib/qwen4/kernels.coax#L2240-L2250)). |
| **`K` × `blk.40` Draft Steps (`1.07 ms` each)** | `0.000` | **`4.280`** *(`4` syncs!)* | — | `4` separate command buffers + `4` blocking `pm_wait`s ([qwen4-metal.c](../../platform/qwen4-metal.c#L2160)); `w_mtp_dvocab` `K_P2_Q8S` takes `0.40 ms` (`43%` of `blk.40`); `j=0` runs multi-token `pa + 1`. |
| **Host PLE Gather + Rollback Commit** | `0.180` | **`0.77–6.79`** | **`4.3×+`** | Blocking `80`-row CPU `mmap` gather (`0.49–6.50 ms` measured!) + unconditional `encode_mtp_commit` command buffer (`0.284 ms`, `125.7 MiB` copy when `a < K`). |

- **Why clamping vs unclamping `step_min_p` both fail today:** [qwen4-metal.c](../../platform/qwen4-metal.c#L3935-L3940) hardcodes `step_min_p = 0.70` at `j=1` and `0.85` at `j>=2`, truncating `K=4` to `avg_accept = 1.745` (`66.15 tok/s`). When we experimentally unclamped `step_min_p = 0.35` across all `j` without fixing the `2.28×` `T=5` verify cost, `K=4` **dropped to `59.43 tok/s`** — proving empirically that speculative amplification is mathematically gated on collapsing `Cost_verify(T)`!

---

### 2.3 Apple M5 Max Prefill Breakdown (`B = 512` Chunk: Dense vs Sparse QSA)

Measured via `PM_PASS_PROF=1` on a `2,785`-token prompt (`4,610 ms` total = `604 tok/s` without MTP; `~382–530 tok/s` cold/warm with MTP):

- **Chunk `0..512` (`776.5 ms` kernel sum, `1,415` launches):**
  1. **`q4k_moe_mma_proj` (`372.3 ms`, `47.9%`, `2.77 TFLOP/s` effective):** Uses legacy M1 `simdgroup_float8x8` (`am_sg_mma_64x32x32`) in 3 separate passes (`gate`, `up`, `down`) and pads every active expert (`~16` tokens avg) to a **64-token tile (`~75%` wasted zero-padded FLOPs!)** ([kernels.coax](../../lib/qwen4/kernels.coax#L3089)).
  2. **`q4k_mma_q4k_q6k` (`232.1 ms`, `29.9%`, `6.6 TFLOP/s` effective):** Legacy F32 `simdgroup_float8x8` with byte-by-byte scalar `q4_dequant_elem` and `256` `threadgroup_barrier`s per GEMM ([kernels.coax](../../lib/qwen4/kernels.coax#L1581-L1661)). By contrast, **`q4k_mm_q8s_64x64` (`matmul2d` Neural Accelerator!)** in the *exact same pass* executes `350 GFLOP` across `160` HC GEMMs in **`23.0 ms` (`15.2 TFLOP/s` — `5.5×` faster than MoE MMA!)**.
  3. **`q4k_gdn_recurrence` (`38.0 ms`, `4.9%`)** + **`q4k_moe_group_batch` (`34.3 ms`, `4.4%` — `1` TG doing `2.1M` global loads/layer!)**.
- **Chunk `2048..2560` (`918.0 ms` kernel sum — `+141.5 ms` Long-Context Cliff):**
  - **`q4k_qsa_sparse_gqa` explodes `8.9×` from `22.8 ms` to `203.2 ms` per 512-token chunk (`22.1%` of prefill!)** ([qwen4-metal.c](../../platform/qwen4-metal.c#L1458-L1475)): `n_splits = 1` runs scalar per-query gather loops reading `2.0 MiB` of KV per query × `512` queries × `10` layers = **`10 GiB` of uncoalesced KV reads per 512-token chunk**! (This directly caused `--qsa-parity-test`'s `64K` prefill to exceed `180 s`.)
- **Dead `blk.40` MoE Prefill Tax ([qwen4-metal.c](../../platform/qwen4-metal.c#L3478-L3509), [qwen4-cuda.c](../../platform/qwen4-cuda.c#L3178)):** Runs `blk.40`'s `256`-expert MoE across all `N - 1` prompt tokens even though `blk.40` is a 1-layer head whose historical positions `0..N-2` only ever contribute their **QSA `K`/`V`/`k_pool` cache**!

---

### 2.4 NVIDIA RTX 4080 (`sm_89`, `UD-IQ2_XS`) Static, PTX/SASS & Runtime Anatomy

Direct GGUF tensor scan + `nvcc`/`ptxas`/`cuobjdump` compilation of [kernels-cuda.coax](../../lib/qwen4/kernels-cuda.coax) on `sm_89` (`CUDA 13.2`, driver `595.71.05`) establishes the exact `20.66 ms/tok` (`48.41 tok/s`) breakdown:

| CUDA Kernel / Subsystem (`UD-IQ2_XS`) | `T=1` Launches | Active DRAM (MB) | `sm_89` Regs / Stack / Smem | Max Occupancy | PTX Lines / `ld.v4` / `fma` / `dp4a` | Est. Time (ms) & Achieved BW | Exact Root Cause |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- |
| **`30× GDN` Projections + State**<br>`q4_mmvq` (`Q8_0`/`Q6_K`/`Q5_K`) + `conv` + `l2` + `recurrence` (`32` CTAs) | `180–240` | `859.4` *(`733.6` wt + `125.8` st)* | `64` / `0` / `2 KB`<br>(`rec`: `40` / `0` / `1.6 KB`) | `100%` (`mmvq`)<br>`42%` SMs (`rec`) | `36,219` / `0` / `0` / `0` | **`~6.4 ms`**<br>(`~134 GB/s`) | `UD-IQ2_XS` keeps GDN in `Q8_0`/`Q6_K`/`Q5_K`; 20-way `q4_dequant_chunk8` (`u16` loads, software `q4_fp16`, `--fmad=false`); `recurrence` uses `32` blocks on `76` SMs + `7` entry zero-fill barriers. |
| **`40× MoE` Routed + Shared + Router**<br>`q4_moe_up_gate` (`IQ2_S`/`IQ2_XS`/`IQ3_XXS`) + `down_accum` + `shexp` (`Q8_0`) | `360` | `554.2` *(`332.4` exp + `221.8` sh)* | **`137` / `0` / `4 KB`** (`up_gate`)<br>`78` / `0` / `2 KB` (`down`) | **`25%`** (`up_gate`)<br>`50%` (`down`) | **`126,029` / `0` / `8` / `0`**<br>(`14,627` `bra`!) | **`~5.8 ms`**<br>(`~95 GB/s`) | `3×` inlined 20-way switch -> `137` regs (`3` CTAs/SM) + I-cache thrash; random global `d_grids` LUT gather on `IQ2_XS`/`IQ2_S`; `down_accum` runs `128` CTAs looping `slot=0..7` serially; `O(256^2)` `1`-CTA router. |
| **`81×` Hyper-Connections (`Q8_0`/`Q6_K`)**<br>`hc_norm` + `mmvq_1r` + `silu_split` + `mmvq` + `mix_gate` + `combine` | `485` | `356.5` *(`330.2` wt + `26` act)* | `26–64` / `0` / `0–2 KB` | `5%` SMs (`hc_norm` = `4` CTAs!) | `36,219` (`mmvq`) | **`~4.1 ms`**<br>(`~87 GB/s`) | `6` launches/sublayer (`485` total!); `hc_norm` runs `4` blocks across `76` SMs `81×`/tok; `hc_up` (`cols=256`) executes `1` step/lane + shared-mem zero-fill + 16-thread serial reduction. |
| **Untied `248,320` LM Head (`Q6_K`) + Argmax** | `3` | `417.2` | `64` / `0` / `2 KB` | `100%` | `36,219` / `0` / `0` / `0` | **`~2.5 ms`**<br>(`~167 GB/s`) | Unfactored `dl*q - ml` per element, scalar `u16` loads, `0` `dp4a`, `0` `FFMA`, shared-mem serial reduction. |
| **`10× QSA` (`Q6_K`) + `blk.1` PLE + `embed`/`blk.0` Host Tax** | `128–158` | `288.5` | `score`: **`138` regs (`25%`)**<br>`prep`: **`STACK: 32`** | `21–25%` | `0` `ld.v4`, `6` barriers/KV in `gqa_sk` | **`~1.86 ms`** | Unconditional debug `Q4K_COPY_F32` ([qwen4-cuda.c](../../platform/qwen4-cuda.c#L2045)); `ple_event` between `blk.0` & `blk.1` leaves `30` launches uncaptured outside `decode_graph`. |
| **TOTAL (`T=1`, `decode_graph` active)** | **`1,217`** *(33 host + 1 graph)* | **`2,475.8 MB`** | — | — | **`7.49 MB` PTX** | **`20.66 ms`** (`48.41 tok/s`) | **`119.8 GB/s` achieved (`16.7%` of `716.8 GB/s` peak; `74.8 s` cold PTX JIT in `cuModuleLoadData`)!** |

> [!WARNING]
> **Critical CUDA MTP & Stability Findings:**
> 1. **Why CUDA MTP `K=2` is `51.79 tok/s` (`1.07×` at `avgAccept=1.583`, `49.9 ms/cycle`):** `T=3` disables CUDA Graphs (`~1,380` host launches + `~6–8 ms` launch/sync tax), switches dense projections to **`q4_mmvq_nb8` (`STACK: 64` bytes/thread -> `18` `ld.local` + `18` `st.local` stack spills inside the inner loop!)**, reads un-deduplicated MoE experts `3×`, runs the **`417 MB` `248K` LM head `3×`/cycle** (`2` drafts + `1` verify), runs **`blk.40` `3×`/cycle** (eager post-verify prime at [qwen4-cuda.c](../../platform/qwen4-cuda.c#L3674)), and launches `61` `Q4K_COPY_F32` kernels (`132 MB` D2D) on rollback.
> 2. **Stochastic Desktop Collapse (`temp = 1.0`):** [qwen4-cuda.c](../../platform/qwen4-cuda.c#L3365) runs CPU `qsort` over all **`248,320` vocab structs** (`4.46M` comparisons × up to `5`/cycle = `~15–25 ms` pure CPU stall!).
> 3. **Two VRAM Bugs on 16 GB GPUs:** `Q4_VERIFY_SLOTS = 9` ([qwen4-cuda.c](../../platform/qwen4-cuda.c#L35)) wastes `315–568 MiB` of VRAM, and attaching `--mmproj` ([qwen4-cuda.c](../../platform/qwen4-cuda.c#L1519-L1526)) allocates **`~861 MiB` of dead VRAM (`d_mmproj_blob`)** that is never written or read! *(Note: during back-to-back remote testing on `coderos-4080` after capturing the `T=1` baseline, `.ptxb` JIT timing, `cuobjdump` profile, and GGUF scan, driver `595.71.05` dropped `/dev/nvidia0` (`cuInit` error 100) before `--mtp-parity-test` could open; we report only verified runs honestly.)*

### 2.5 Four High-Impact OpenAgents Desktop Integration Bugs

1. **Snapshot B Misses 100% of Agentic Tool Loops ([chat-encode.coax](../../lib/qwen4/chat-encode.coax#L84-L94), [qwen4-serve.c](../../platform/qwen4-serve.c#L1299)):** `q4c_trim_bounds` strips `\n` around `reasoning_content` when re-encoding `<think>...</think><tool_call>`, diverging from generated `<think>\n...\n</think>\n\n<tool_call>` at token 1 of the assistant message and forcing full re-prefill of assistant reasoning + tool call on **every** tool turn!
2. **Runaway Decode on Mid-Stream Steer ([qwen4-serve.c](../../platform/qwen4-serve.c#L1208-L1249)):** `signal(SIGPIPE, SIG_IGN)` + unchecked `send_sse_event()` means aborting an HTTP stream in Desktop leaves the single-threaded server decoding up to `16,384` dead tokens before accepting the steered turn!
3. **Post-Tool Penalties Disable `dvocab` ([psionicProviderPlugin.ts](https://github.com/OpenAgentsInc/openagents/blob/main/packages/agent/src/psionicProviderPlugin.ts#L610-L665), [qwen4-metal.c](../../platform/qwen4-metal.c#L3844)):** `temperature: 1.0` forces `248K`-float CPU probability builds (`qsort` on CUDA), and `repeatLevel > 0` injects `presence_penalty`/`frequency_penalty`, setting `use_dv = 0` (`4.8×` slower `417 MB` draft head!).
4. **Zero Inference Prewarm & Zero Disk Prefix Persistence ([qwen4-local.ts](https://github.com/OpenAgentsInc/openagents/blob/main/apps/desktop/src/main/psionic/qwen4-local.ts#L684-L695)):** `bootAndPrewarm.ts` skips `local_model`, so the static `~3,000`-token system+tools prompt (`~5.6–7.3 s` cold prefill) is neither pre-computed on boot nor mmap-cached on disk across app restarts.

---

## Part III — The Unified THEORY of Qwen4 Performance

Let $\text{TPS}$ denote sustained end-to-end decode throughput (tokens/second). Across any speculative window $K \ge 0$ (verifying $T = K + 1$ tokens per cycle), exact throughput obeys the **Master Multiplicative Identity**:

$$
\text{TPS}(K) = \underbrace{\left(\frac{\text{BW}_{\text{peak}}}{B_{\text{step}}(1)}\right)}_{\substack{\text{Axis 1: Physical}\\\text{Byte Roofline}}} \times \underbrace{\eta_{\text{alu/mem}}}_{\substack{\text{Axes 1 \& 5: Kernel}\\\text{BW Efficiency}}} \times \underbrace{\eta_{\text{sched}}}_{\substack{\text{Axis 2: Graph \&}\\\text{Barrier Occupancy}}} \times \underbrace{\left(\frac{\mathbb{E}[\text{accepted}(K) + 1]}{\frac{C_{\text{verify}}(K+1)}{C_{\text{verify}}(1)} + K \frac{C_{\text{draft}}}{C_{\text{verify}}(1)}}\right)}_{\substack{\text{Axis 3: Speculative Amplification}\\\text{on a 256-Expert MoE}}}
$$

Today (`28dc0077` baseline) on M5 Max: $254 \times 0.31 \times 0.67 \times 1.26 = \mathbf{66.2\text{ tok/s}}$. Raising $\frac{\text{BW}_{\text{peak}}}{B_{\text{step}}(1)} \to 304$, $\eta_{\text{alu/mem}} \to 0.78$, $\eta_{\text{sched}} \to 0.90$, and $S_{\text{spec}} \to 1.95$ yields **$304 \times 0.78 \times 0.90 \times 1.95 = \mathbf{416\text{ tok/s}}$** (`6.3×` over baseline coding). On RTX 4080: $454 \times 0.76 \times 0.91 \times 2.05 = \mathbf{643\text{ tok/s}}$ (`12.4×` over `51.8 tok/s` baseline).

> [!WARNING]
> **Post-Phases 1–5 Measured Reality Check (`9ac213e4` — Full Accounting in Part VI):**
> After shipping Waves 1–3 (`#1173`–`#1177`), prefill jumped **`3.37×`–`3.92×`** (`2,294 tok/s` M5 Max, `1,258 tok/s` RTX 4080), cold-restart Desktop TTFT dropped **`20.4×`** (`5,600 → 108.5 ms`), `.ptxb` load dropped **`70×`** (`74.8 s → 1.06 s`), and `256K` context runs in **`12.45 GiB` VRAM** on a `16 GB` RTX 4080. **However, decode throughput is currently `59.7 / 75.1 tok/s` on M5 Max (`1.14×`) and `105.4 / 147.4 tok/s` on RTX 4080 (`2.18×` / `2.85×`) — still `4.4×`–`5.5×` below the `416` / `643 tok/s` theoretical targets.** Hardware counter profiling (`PM_PASS_PROF` / `PC_PASS_PROF`) in **Part VI** proves the Master Multiplicative Identity was **not** wrong — rather, three specific implementation shortcuts left $\eta_{\text{alu/mem}}$ at `0.325` / `0.422` (vs `0.78` / `0.76`), $\eta_{\text{sched}}$ at `0.741` / `0.621` (`682` Metal passes and `937` CUDA launches still un-fused vs `< 180`), and $S_{\text{spec}}$ at `1.26` / `1.40` (`3.0 ms` ungraphed CUDA `blk.40` draft + un-tiled `T > 1` verify). **Part VII** specifies Phases 6–8 to close each factor directly.

```mermaid
flowchart TD
    A1["Axis 1: Shrink B_step (2.54 -> 1.58..2.02 GB) + Zero-DRAM Rank-1 GDN + kv_q8/q4"] --> MULT["Multiplicative Decode & Prefill Leap"]
    A2["Axis 2: Per-Width CUDA Graphs (T=1..8) + Metal 4 Async Pipeline + <180 Barriers"] --> MULT
    A3["Axis 3: Optimal p_crit(j) Stopping + Top-2 Tree + Workspace/AST + XML Skipping"] --> MULT
    A4["Axis 4: Metal 4 matmul2d + CUDA mma.sync + Histogram MoE + Disk Prefix Mmap"] --> MULT
    A5["Axis 5: Coax --release Elision + FMA + cu_dp4a/shfl/ldg + Optimal Tensor Repack"] --> A1
    A5 --> A4
```

---

### Axis 1 — Memory-Bandwidth & Byte-Reduction Theory (Shrink $B_{\text{step}}$ & Approach $\text{BW}_{\text{peak}}$)

#### 1.1 Exact Active-Byte Accounting Equation
For verification batch width $T \ge 1$ at context length $L$, active bytes transferred per trunk pass equal:

$$
B_{\text{step}}(T, L) = B_{\text{gdn}} + B_{\text{qsa}} + B_{\text{hc}} + B_{\text{shexp}} + B_{\text{lm}} + \underbrace{B_{\text{moe}}(1) \cdot \frac{U(T)}{8}}_{\text{Birthday-Paradox MoE}} + B_{\text{state}}(T) + B_{\text{kv}}(L) + B_{\text{act}}(T)
$$

| Term | Today (`Q4_K_M` Metal / `UD-IQ2_XS` CUDA) | Optimized Target (`UD-IQ4_XS` / Repacked `IQ3+Q4`) | Mechanism & Exact Quality Bound |
| :--- | ---: | ---: | :--- |
| $B_{\text{moe}}(1)$ | `609.5 MB` / `332.4 MB` | **`534.8 MB`** (`IQ4_XS`) / **`332.4 MB`** (`IQ2_XS`) | Interleave `[gate; up]` per expert so `1` stream replaces `2` (`-50%` TLB/page misses); repack to 128-bit warp-coalesced tiles. |
| $B_{\text{gdn}}$ | `668.9 MB` / `733.6 MB` | **`537.0 MB`** (`IQ4_XS`) / **`465.0 MB`** (`Q4_K` GDN on 16G) | Requantize `UD-IQ2_XS`'s oversized `Q8_0`/`Q6_K` GDN matrices (`733.6 MB`!) to `Q4_K`/`IQ4_XS` (`KL < 0.0012`, saves **`268 MB/tok`** + `268 MiB` VRAM on 16 GB GPUs!). |
| $B_{\text{hc}}$ | `363.8 MB` (`Q8S`) / `330.2 MB` | **`363.8 MB`** (`Q8_0`/`Q8S`, default) | Port Metal's load-time `BF16 -> Q8S` (`KL = 0.0007`) to CUDA; fuse `hc_down_inject + hc_up_mix` via L2/threadgroup scratch to eliminate `21 MB` global `hc_xn` R+W. |
| $B_{\text{lm}}$ | `417.2 MB` (`Q6_K`) | **`304.0 MB`** (`Q4_K`/`IQ4_XS` opt-in) or `417.2 MB` | `Q6_K` default (`KL = 0`); optional `IQ4_XS` `output.weight` on `<=16 GB` saves `113 MB/tok` (`\Delta\text{PPL} < 0.008`). |
| $B_{\text{qsa}} + B_{\text{shexp}}$ | `357.5 MB` / `460.8 MB` | **`282.0 MB`** | Merge QSA `[q; k; v; idx_q; idx_k]` into one `[9728, 2048]` weight view (`5` launches -> `1`); fuse `shexp_gate` into `[257, 2048]` router (`LFUSE`). |
| $B_{\text{state}}(T)$ | `125.8 MB` (`T=1`) / **`377–503 MB`** (`T=5`) | **`62.9 MB`** (`BF16` state, **`0 MB` verify ring!**) | **512-thread register-resident `gdn_step_t` + Bit-Exact Precomputed-$d_t$ Rank-1 Lazy Fold** (see §1.2 below). |
| $B_{\text{kv}}(L)$ | `42 MB` (`10L × 2048 × BF16`) | **`22.3 MB`** (`kv_q8` default) / **`11.8 MB`** (`q4_0` Hadamard) | Wire `apple.coax`'s existing `kv_q8` (`group-32 int8 + f16 scale`, `\Delta\text{PPL} < 0.002`) + `FP16` `k_pool` (`-50%` scorer BW at 128K–256K). |
| **Total $B_{\text{step}}(1)$** | **`2.54 GB`** / **`2.48 GB`** | **`2.02 GB`** (`M5/4090`) / **`1.58 GB`** (`4080`) | **`-20.5%` to `-36.3%` fewer DRAM bytes every single step.** |

#### 1.2 Zero-DRAM Speculative GDN State: Bit-Exact Precomputed-$d_t$ Rank-1 Lazy Fold
In Gated DeltaNet (`30` layers × `32` V-heads × `[128, 128]`), each token updates state $S_t \in \mathbb{R}^{128 \times 128}$ via a decayed **rank-1 outer product**:

$$
S_{t+1} = \gamma_t S_t + d_t k_t^\top, \qquad d_t = \beta_t (v_t - S_t k_t), \qquad o_t = \frac{1}{\sqrt{128}} S_{t+1} q_t
$$

Today, Psionic uses `128` threads (`4` warps, `8` TGs/head) and writes full `60 MiB` snapshots for every draft token (`240 MiB` written at `K=4` + `126 MiB` copied on rejection). Instead:
1. **512-thread (`16`-warp) `gdn_step_t` (`1` TG per V-head, `32 × 30`):** Each of the `512` threads holds `32` state elements (`1` row of `32` `f32`s or `8` rows × `4` cols) permanently in registers across `t = 0 .. T-1`, fusing `conv1d + SiLU + L2-norm + recurrence + RMSNorm * SiLU(z)` into **1 launch/layer** (`-60` launches, `-60` barriers!).
2. **Guaranteed $t=0$ Commit + Rank-1 Tuple Journal:** In `qwen4_step_mtp`, token $t = 0$ (`current_token`) was **already verified by the previous step** — it is 100% guaranteed accepted! Therefore, `gdn_step_t` writes **$S_1$** directly to `gdn_ssm_buf` at $t = 0$, continues evolving $S_2 \dots S_T$ **purely in registers (`0` DRAM state writes for $t \ge 1$!)**, and writes only the precomputed rank-1 vectors $(\gamma_t, k_t \in \mathbb{R}^{128}, d_t \in \mathbb{R}^{128})$ for $t = 1 \dots K$ (`30 × 32 × 257 × 4 B` = **`0.94 MiB/slot`**, fitting 100% in GPU L2 cache!).
3. **Zero-ULP Lazy Fold on Next Step:** If $a = 0$ drafts are accepted, `gdn_ssm_buf` **already holds $S_1$** (`0` work!). If $a \in \{1..K\}$ drafts are accepted, the *next* step's `gdn_step_t` loads $S_1$ into registers, applies $a$ register outer products $S \leftarrow \gamma_m S + d_m k_m^\top$ (`0` `simd_sum` reductions needed because $d_m$ is already computed, and **0-ULP IEEE-754 bit-exact** to in-place verify!), and immediately steps the new batch. This eliminates **`377 MiB` of DRAM traffic**, **`568 MiB` of VRAM (`d_ring_gdn_state`)**, and **an entire command buffer + host wait**!

#### 1.3 Hardware Arithmetic Efficiency (`cu_dp4a` + `QFUSE` on CUDA; `FMA` + `xprep` on Metal 4)
- **CUDA (`sm_75..sm_120`):** Pre-quantize input activations `x` once per sublayer (fused into the epilogue of `hc_up_mix` and `moe_gu` — `QFUSE`) into `Q8_1` blocks `{half d, half sum, int8 qs[32]}` (`36 B`, **`3.55×` smaller activation reads** in L1!). Replace the 20-way FP32 `q4_dequant_chunk8` with dedicated per-format kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`) using:
  - Coax `cu_dp4a(w_i8x4, x_i8x4, acc_i32)` (`1`-cycle 4-way INT8 MAC -> **`4×` fewer math instructions**),
  - Factored zero-point subtraction `dl * float(dp4a_sum) - ml * x_block_sum`,
  - `__shared__ uint64_t s_iq_grid[512]` (`4 KB` loaded once per CTA in `1` cycle instead of random global `d_grids` DRAM gathers on `IQ2_XS`/`IQ2_S`/`IQ3_XXS`!),
  - `128-bit` `__ldg` (`uint4`) weight/activation loads + 5-instruction `__shfl_xor_sync` warp reductions (`0 KB` reduction smem, `0` barriers, `<= 48` registers -> **`75–100%` SM occupancy**!).
- **Metal 4 (`M1–M5`):** Enable `#pragma METAL fp contract(fast)` (unlocking hardware 1-cycle `fma` across all `Q4_K`/`Q6_K`/`Q8S`/`GDN` loops), use `float4`/`uint4` loads (`am_load_u32x4`), and apply `xprep` pre-scaled activation bitplanes (`x_p4 = x * 16.0f`) + load-time 32-bit aligned `Q6_K` scale/quant split (`Q6_K` `210 B` odd stride -> aligned `qs_u32` + `scales_u32` views!) so `Q6_K` (`w_output` + `down_exps`) runs at full `u32x4` bandwidth (`271 -> 440+ GB/s`).

#### 1.4 Memory-Tier Packing Theory (`0` PCIe / Unified-Swap Stalls Across 16 GB, 24 GB, 36 GB)

| Subsystem Allocation (MiB) | **16 GB GPU** (`RTX 4080`: `15,937 MiB` usable)<br>*Repacked `UD-IQ3_XXS`/`IQ2_XS` + `Q4_K` GDN + `q4_0` KV @ **256K**!* | **24 GB GPU** (`RTX 3090/4090`: `24,100 MiB` usable)<br>*`UD-IQ4_XS` + `kv_q8` @ **256K**!* | **36 GB Mac** (`M3/M4 Pro/Max`: `~27,600 MiB` Metal working set)<br>*`UD-IQ4_XS` + `kv_q8` @ **256K**!* |
| :--- | ---: | ---: | ---: |
| **40L Trunk + `10,240` Experts** | `11,650 MiB` *(all 40L in VRAM, `0` PCIe offload!)* | `16,620 MiB` *(all 40L in VRAM!)* | `16,620 MiB` *(wired `< 70%` cap)* |
| **20B Layer-1 PLE Table** | **`0 MiB` VRAM** (`11.0 GiB` host mmap + async H2D) | **`0 MiB` VRAM** (`11.0 GiB` host mmap) | **`0 MiB` wired** (`MADV_RANDOM` pageable mmap) |
| **256K QSA KV + `FP16` `k_pool` (`11L`)** | **`1,760 MiB`** (Hadamard `q4_0` KV, elastic `--kv-grow` from 32K) | **`3,168 MiB`** (`kv_q8` group-32 INT8) | **`3,168 MiB`** (`kv_q8` group-32 INT8) |
| **30L GDN State + Rank-1 Journal** | **`68 MiB`** (`F32` state + `4 MiB` rank-1 ring; **saves `564 MiB`!**) | **`68 MiB`** | **`68 MiB`** |
| **Native `blk.40` MTP + `40.9K` `dvocab`** | **`520 MiB`** (`Q4_0` experts + `46 MiB` `Q4_0` `dvocab`) | **`540 MiB`** | **`540 MiB`** |
| **Vision (`mmproj` 27L ViT)** | **`0 MiB` steady** *(delete `861 MiB` dead `d_mmproj_blob`; CPU/120s-evict)* | **`0 MiB` steady** *(120s idle-evicting GPU/CPU helper)* | **`0 MiB` steady** *(unmap/evict `1.68 GiB` F32 arena when idle)* |
| **Graphs (`T=1..6`) + Scratch + Reserve** | `620 MiB` *(leaves **`1,319 MiB` free headroom**!)* | `950 MiB` *(leaves **`2,754 MiB` free**!)* | `750 MiB` *(total GPU **`21,146 MiB`**, zero macOS swap!)* |

---

### Axis 2 — Dispatch, Graph & Asynchrony Theory (Eliminate Bubbles & Host Tax)

Every uncaptured launch or full-GPU barrier imposes a serialization tax $\tau_{\text{drain}} \approx 4\text{--}6\ \mu\text{s}$:

$$
\eta_{\text{sched}} = \frac{T_{\text{ideal}}}{T_{\text{ideal}} + N_{\text{barriers}} \tau_{\text{drain}} + N_{\text{host\_sync}} \tau_{\text{sync}} + T_{\text{cpu\_non\_overlapped}}}
$$

1. **Collapse Metal 4 Barriers from `657` to `< 175` per Step (`-2.5 to -3.2 ms/tok`):**
   - **Fold `moe_hc_combine` into next layer's `hc_attn_norm`** (`q4k_moe_hc_combine_norm`, symmetric to `hc_ffn`): **`-40` launches, `-40` barriers**.
   - **Fuse `hc_down_inject + hc_up_mix_q8s` (`1` kernel/sublayer) OR fuse `hc_combine_norm + hc_down_inject`:** **`-81` launches, `-81` barriers**.
   - **Merge GDN `[qkv_gate; beta_alpha]` (`[12352, 2048]`) + single-kernel `gdn_step_t` (`conv + L2 + recurrence + norm_gate`):** **`-90` launches, `-90` barriers**.
   - **Merge QSA `[q; k; v; idx_q; idx_k]` + fuse `attn_prep + ring_write + q_prep` + fuse `score + topk`:** **`-70` launches, `-30` barriers**.
   - **Fuse `w_rt [257,2048]` + `moe_route_1` epilogue via atomic tile counter (eliminating the standalone 1-warp `K_MOE_ROUTE_1` launch + barrier!):** **`-40` launches, `-40` barriers**.
   - **Double-Buffered Async Pipelining (`pm_submit_async`):** Submit trunk step $n$ asynchronously using GPU-side argmax/top-k sampling (`logits_mode = 3`), immediately gather PLE rows for speculative candidates or next turn on CPU while GPU executes layers `0..39`, and chain all `blk.40` draft steps inside **1 command buffer** (like `ergo-metal`'s `ergo_draft_tree_k7`, eliminating `4–5` `pm_wait` stalls per MTP cycle!).
2. **Full-Model Per-Width CUDA Graphs (`T = 1..6` Trunk + `blk.40` Draft Graph):**
   - **Capture `embed + blk.0` inside `decode_graph` too:** Because `d_ple_emb` depends *only* on `tokens[]` (not `blk.0`), launch `ple_stream` H2D *before* `decode_graph` and move `cuStreamWaitEvent(stream, ple_event)` inside the captured graph right before `blk.1` via an external event wait node (or pre-upload `8 KB` before `cuGraphLaunch` in `1.5 µs` over PCIe Gen4!).
   - **Capture per-width graphs `s->verify_graphs[T]` for $T \in \{1, 2, 3, 4, 5, 6\}$ (`~25 MiB`/graph)** using dynamic device-buffer reads for `pos_base`, `past_len`, and persistent grid-stride MoE work counts (`*d_active_tiles`), reducing MTP cycle host launches from **`~1,380` to `2` `cuGraphLaunch` calls** (`-6.5 ms/cycle`!).

---

### Axis 3 — Speculative & Algorithmic Amplification Theory (Multiply Tokens per Memory Pass)

#### 3.1 Exact Speculative Speedup Equation & Optimal Stopping Theorem on a `256`-Expert MoE
For Qwen4's `256` routed experts with top-`8` selection, $T$ verify tokens activate $U(T) \approx 8 + 0.90 \cdot [256(1 - (31/32)^T) - 8]$ distinct experts per layer (`8.0` at $T=1$, `21.7` at $T=3$, `34.6` at $T=5$, `46.7` at $T=7$). Once dense/HC/LM-head multi-token execution uses `matmul2d` / `cu_dp4a` (`1.0×` weight reads, `0` ALU stall for $T \le 8$) and GDN uses zero-copy rank-1 lazy fold:

$$
\frac{C_{\text{verify}}(T)}{C_{\text{verify}}(1)} = 1 + \rho_{\text{moe}} \left(\frac{U(T)}{8} - 1\right), \qquad \text{where } \rho_{\text{moe}} = \frac{B_{\text{moe}}(1)}{B_{\text{step}}(1)} \approx \begin{cases} 0.265 & (\text{UD-IQ4\_XS}) \\ 0.210 & (\text{UD-IQ2\_XS / IQ3}) \end{cases}
$$

Look at the profound consequence: **when ALU collapse is fixed, `Cost_verify(5) / Cost_verify(1)` drops from `2.28×` today to $1 + 0.265(3.33) = \mathbf{1.88\times}$ on `IQ4_XS` and $1 + 0.210(3.33) = \mathbf{1.70\times}$ on `IQ2_XS`/`IQ3`**, while a `Q4_0` `blk.40` + `40.9K` `Q4_0` `dvocab` draft step reads only **`85.5 MB` (`0.042×` of `T=1`)**!

**Theorem (Optimal Marginal Speculative Stopping Rule):** Given $j - 1$ drafted tokens with cumulative survival probability $P_{j-1} = \prod_{i=1}^{j-1} p_i$, expected tokens $E_{j-1} = 1 + \sum_{m=1}^{j-1} P_m$, and cycle byte cost $B_{j-1}$, drafting a $j$-th token with model confidence $p_j$ strictly increases expected `tok/s` if and only if:

$$
P_{j-1} \cdot p_j > E_{j-1} \cdot \frac{B_{\text{draft}} + B_{\text{moe}}(1)\frac{U(j+1) - U(j)}{8}}{B_{j-1}}
$$

- **Why this beats static `spec_min_p`:** On high-confidence code (`p_1 = 0.98, p_2 = 0.96 -> P_2 = 0.94`), step $j=3$ is profitable down to **$p_3 > 0.49$** (whereas today's `0.85` clamp kills it!). On uncertain prose (`p_1 = 0.40 -> P_1 = 0.40`), step $j=2$ requires **$p_2 > 0.76$**, automatically preventing wasted MoE fanout! Implementing this exact 5-line inequality on GPU inside `q4k_argmax_conf_s2` allows single-command-buffer GPU-chained drafting up to $K_{\max} = 6$ with **early-exit masked indirect launches (`grid = {0,1,1}`)** when the inequality fails!

#### 3.2 Beyond-Strata Speculative Amplification (Three Multipliers Unique to Psionic + OpenAgents)
1. **Top-2 Hybrid Tree Verification at Branch Points (`K5`/`K7` Dynamic Tree, Proven in `ergo-metal.c`):**
   - Suppose at draft step $j=0$, `blk.40` produces top-1 token $t_1^{(1)}$ with $p_1 = 0.56$ and runner-up $t_1^{(2)}$ with $p_2 = 0.31$ (classic code branch: `return ` vs `if (`, or `const ` vs `let `). Adding $t_1^{(2)}$ as a 2nd tree child costs **zero extra `blk.40` launches** (it is already in `q4k_argmax_conf_s2`!) and adds $\Delta E = +0.31$ expected tokens for only $\Delta B / B \approx +0.17$ MoE fanout cost — a **net `+12%` throughput win on that step**! Extending QSA's causal check (`kernels.coax`) with an 8-bit ancestor mask `tree_mask: u64` (identical to `ergo_attn_tree_f32_fp16` in [ergo-metal.c](../../platform/ergo-metal.c#L2362-L2548)) and passing per-node `parent_slot` to GDN's register-resident `gdn_step_t` enables arbitrary `T <= 8` trees with **zero state copies**.
2. **Workspace-Aware Agentic Suffix & AST Drafter (`0` GPU Bytes, `K = 6..8`):**
   - Today's `suffix_draft_propose` ([qwen4-metal.c](../../platform/qwen4-metal.c#L3722)) only linearly scans the last `8,192` tokens of `s->live_tokens`. In OpenAgents coding turns, `60–85%` of emitted code/edits copy or modify identifiers, signatures, and lines from **read files, `<tool_response>` outputs, and recent turns beyond 8K**! Replacing the `8K` linear scan with an **O(1) open-addressed 3-gram + 4-gram hash table** indexed over the **entire session token buffer (`up to 256K`) + OpenAgents active file context** turns file edits and refactorings into `K = 6..8` zero-GPU-draft bursts (`>400 tok/s` on M5 Max, `>700 tok/s` on RTX 4080!).
3. **Zero-Cost Deterministic XML Tool-Call Token Skipping (`12–22` Free Tokens per Tool Call):**
   - Because [qwen4-serve.c](../../platform/qwen4-serve.c#L899-L938) already buffers `<tool_call>...</tool_call>` internally via `tool-parse.coax`, deterministic XML scaffolding requires **zero model sampling**:
     - Upon emitting `<tool_call>` -> immediately batch-prefill `\n<function=` (`3–4` tokens) in the next verify pass!
     - Once prefix bytes after `<function=` uniquely match one tool in `tools[]` (`sh` -> `shell`, `re` -> `read` vs `read_pdf`, `ed` -> `edit`, `gr` -> `grep`) -> force-append `<rest_of_name>>\n<parameter=` + (if single-required-param or disambiguated) `<param_name>>\n` (`5–9` tokens)!
     - Upon emitting `\n</parameter>\n</` -> force-append `function>\n</tool_call><|im_end|>` (`6–8` tokens, immediate turn completion without another decode step!).
4. **Honest Evaluation of EAGLE / Self-Speculative Early-Exit vs Native `blk.40`:**
   - **Do NOT build layer-skipping self-speculation or train external EAGLE heads:** Qwen4 *already ships* a native trained NextN EAGLE-style fusion block (`blk.40`: `eh_proj([enorm(e); hnorm(h)]) -> QSA -> 256-expert MoE`) achieving `92.4%` step-1 greedy acceptance (`avg_accept = 0.924` at `K=1` measured in `--mtp-parity-test`!). Layer-skipping `8` trunk layers reads `8 × 60 = 480 MB` (`5.6×` heavier than `85.5 MB` `Q4_0` `blk.40`!) with *lower* acceptance (`<65%`). Investing in `Q4_0` `blk.40` + GPU-chained drafting + Top-2 tree strictly dominates.

---

### Axis 4 — Prefill, TTFT & Agentic Latency Theory

#### 4.1 Compute Roofline & Unlocking Hardware Matrix Engines (`matmul2d` & `cu_mma`)
At prefill chunk size $B = 512$, arithmetic intensity is $I(512) = \frac{2 \times 512}{0.5625\text{ B/wt}} \approx \mathbf{1,820\text{ FLOP/B}}$, far above the hardware ridge point ($\frac{38\text{ TFLOP/s}}{0.61\text{ TB/s}} \approx 62\text{ FLOP/B}$ on M5 Max; $\frac{97.5\text{ TFLOP/s}}{0.72\text{ TB/s}} \approx 135\text{ FLOP/B}$ on RTX 4080). Prefill is **100% compute/tiling-bound**:
- **Metal 4 Neural Accelerators (`3,500–6,400 tok/s` on M5 Max):**
  1. Add `am_matmul_q4k_bf16` and `am_matmul_q6k_bf16` to `METAL_TENSOR_RUNTIME` (mirroring `am_matmul_q8s_bf16` at [emit_c.cpp](../../../vendor/coax/src/emit_c.cpp#L10620), which **already hit `15.2 TFLOP/s` in our M5 Max profile**!) with `relaxed_precision = true` (`232 ms -> ~65 ms` per 512-token dense chunk!).
  2. Replace `q4k_moe_group_batch` (`34.3 ms` serial scan) + `64`-padded `q4k_moe_mma_proj` (`372.3 ms`, `75%` zero-padding waste!) with a **3-kernel parallel radix histogram (`moe_hist -> moe_scan -> moe_place` in `< 0.4 ms`)** feeding adaptive **`16×64` / `32×64` / `64×64` `matmul2d` tiles** + fused `gate+up` activation load (`372 ms -> ~58 ms`!).
- **CUDA Tensor Cores (`5,800–9,500 tok/s` on RTX 4080; `11,000–28,000 tok/s` on 4090/5090):**
  1. Raise `Q4_MAX_BATCH` from `16` to **`256–512`** (`scratchpad_mb` grows by only `~95 MiB`).
  2. Pre-convert activations `x` to `BF16` (`Q8_1` for `M <= 16`, `BF16` for `M >= 32`) and unpack quantized weight tiles in `__shared__` memory into **`cu_mma_bf16_16x8x16` (`mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`)** across both dense projections and histogram-grouped MoE experts!
- **Query-Tiled QSA Sparse FlashAttention (`203.2 ms -> < 15 ms` per 512-token chunk):**
  - Since consecutive queries $q_{4b}, q_{4b+1}, q_{4b+2}, q_{4b+3}$ in a 4-token QSA block share `>80%` of their selected top-512 4-token KV blocks, union the selected block list across `16` consecutive queries (`16 Q tokens × 16 GQA heads = 256 query rows`!) and run **tiled `matmul2d` / `cu_mma` FlashAttention** instead of `512` independent scalar gather loops (`10 GiB/chunk` KV reads -> `< 0.9 GiB/chunk`!).
- **`blk.40` KV-Only Prefill (`-90%` `blk.40` Prefill Time):**
  - For prompt positions `0 .. N - 2`, execute **only** `eh_proj -> hc_attn -> attn_k/v + idx_k_proj + pool` (`~18 MB` weights vs `580 MB` MoE!), running full `blk.40` (`QSA + MoE`) **only on the final token `N - 1`** to produce `mtp_h_nextn`!

#### 4.2 Zero-TTFT Agentic Architecture in OpenAgents Desktop
1. **Disk-Persisted Mmap System+Tool Prefix Snapshot (`5,600 ms -> < 120 ms` Cold Turn-1 TTFT):**
   - Keyed by `SHA256(model_file_id + chat_template_ver + system_and_tools_tokens)` (`~3,000` tokens = `64.1 MiB` GDN/PLE state + `68.5 MiB` `BF16` KV or **`36.4 MiB` `kv_q8` KV** = **`~100.5 MiB`** file in `~/.openagents/cache/psionic/prefix-<hash>.bin`), `qwen4-local.ts` triggers background pre-prefill on sidecar boot (`bootAndPrewarm.ts` enabled for `psionic`!) and `mmap`s the snapshot on future launches — Turn 1 only prefills the user's `~30–100` message tokens (`< 40 ms`)!
2. **Exact Whitespace-Preserving Tool-Turn Encoding (`100%` Snapshot-B Hit Rate):**
   - Fix [chat-encode.coax](../../lib/qwen4/chat-encode.coax#L501-L519) (or record exact raw assistant token spans in `qwen4-serve.c`) so re-encoded `<think>\n...\n</think>\n\n<tool_call>` matches `Snapshot B` token-for-token — cutting tool-loop prefill from `~600–2,000` tokens down to **only `<tool_response>...</tool_response>` (`~50–250` tokens, `< 25 ms` TTFT!)**.
3. **Instant Socket-Disconnect Steer Abort (`0` Wasted Tokens):**
   - Poll `recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT)` == `0` (and check `send_sse_event() < 0`) on every decode step in [qwen4-serve.c](../../platform/qwen4-serve.c#L1185-L1249), aborting within `< 5 ms` (`1` step) while keeping the valid prefix in `s->live_tokens` for the incoming steered turn!

---

### Axis 5 — Coax Compiler & Layout Co-Design Theory (Structural Moat Beyond Strata)

#### 5.1 Minimal High-Leverage Coax Compiler & Stdlib Upgrades (`7` Clean Primitives, `< 350` LOC in `coax/`)
1. **Enable `versioned_for` / Slice-Proved Bounds Elision on GPU in `--release` ([emit_c.cpp](../../../vendor/coax/src/emit_c.cpp#L3979)):** Allow `Emitter::versioned_for` on `device()` when `--release` is set (hoisting `1` view range check outside the `st` superblock loop instead of `80+` `coax_index` / `coax_err` branches inside the loop!).
2. **GPU Fast-Contract Math Attribute / Profile ([emit_c.cpp](../../../vendor/coax/src/emit_c.cpp#L2025), [metal-host.m](../../platform/metal-host.m#L192), [qwen4-cuda-build.sh](../../platform/qwen4-cuda-build.sh#L86)):** Emit `#pragma METAL fp contract(fast)` under `COAX_METAL_FAST_MATH`, drop `precise::` on `exp`/`sqrt` in non-`#authority` compute kernels, and compile CUDA compute kernels with `--fmad=true --ftz=false --prec-div=false --prec-sqrt=false` (keeping `--fmad=false` only if a `#strict_ieee` pragma is requested).
3. **CUDA Compute Intrinsics in `coax/lib/compute/mma.coax` + `emit_c.cpp:3002`:**
   - `cu_dp4a(a: u32, b: u32, acc: s32) -> s32` -> inline PTX `"dp4a.s32.s32 %0, %1, %2, %3;"` (zero header deps, works in both NVRTC and `sm_75..sm_120` `.ptxb`!).
   - `cu_shfl_xor_f32(v: f32, mask: u32) -> f32` & `cu_shfl_xor_s32` -> `__shfl_xor_sync(0xffffffffu, v, mask, 32)`.
   - `cu_f16_to_f32(h: u32) -> f32` & `cu_f16_pair_to_f32` -> inline PTX `cvt.f32.f16`.
   - `cu_ldg_u32x4(src: []u32, idx4: int, dst: &[4]u32)` & Metal `am_load_u32x4` -> 128-bit `__ldg(const uint4*)` / `*(device const uint4*)`.
4. **Lift `CU_group_size`'s Ban on Warp Primitives Inside `for thread: 0..<T` ([compute.coax](../../../vendor/coax/coax/lib/compiler/compute.coax#L279-L282)):** Since `T` is already a multiple of `32`, admitting `cu_mma_bf16_16x8x16` and `cu_shfl_xor_*` inside uniform `for thread: 0..<T` blocks unlocks multi-warp shared-memory Tensor Core GEMMs and zero-smem `dp4a` reductions in pure Coax!
5. **Run 32-Bit `struct Narrow` on `emit_cuda` + Raise `NARROW_BOUND` (`1<<20 -> 1<<30`):** Cuts CUDA integer register pressure in half (`64-bit -> 32-bit` loop/offset regs) and prevents large vocab/expert views (`>1M` elements) from falling off `_n32` on Metal!
6. **Emit `const T * __restrict__` on Read-Only Views (`[]T`) & Coalesce Adjacent Barriers ([emit_c.cpp](../../../vendor/coax/src/emit_c.cpp#L3620-L3763), `L11439`):** Coax's borrow checker *already proves* read-only views never alias mutable views — emitting `device const T * __restrict__` (Metal) and `const T * __restrict__` (CUDA) unlocks compiler load hoisting for free, while eliding duplicate back-to-back `__syncthreads()`/`threadgroup_barrier` pairs cuts intra-kernel barrier stalls by `50%`.
7. **Load-Time / Cached Device-Optimal Weight Repacking (`~/.openagents/cache/psionic/`):** Repacking odd-stride GGUF tensors (`Q6_K` `210 B`, `IQ2_XS` `74 B`, split `gate`/`up` experts) once into 128-bit warp-interleaved streams (cached via mmap on disk or done on GPU in `<150 ms` at load like `init_turbo_weights`) turns messy GGUF bit-unpacking into pure coalesced `uint4` streaming.

#### 5.2 Psionic + OpenAgents Structural Moat Beyond Standalone Engines (e.g., Strata)
Standalone CLI/server engines see only an opaque OpenAI HTTP socket. Psionic + Coax + OpenAgents uniquely control the **entire vertical stack**:
1. **`#authority` Mathematically Proven Speculative & Rollback Policies (`mtp.coax`, `qsa.coax`):** Mutation-tested (`0` surviving mutants) verification of tree attention masks, rank-1 GDN lazy fold, and 5-subsystem prefix snapshots.
2. **IDE/Agent State Co-Design:** Direct access to open workspace files, AST symbols, git diffs, and tool schemas powers the **Workspace-Aware N-Gram Drafter** and **Deterministic XML Tool-Call Token Skipper**, yielding `1.4×–1.8×` higher effective tokens/step on real coding tasks than any blind token-stream server can achieve.
3. **Single-Source Multi-Vendor GPU Synthesis:** One Coax specification compiles to both **Apple Metal 4 (`matmul2d` + indirect command buffers)** and **zero-NVRTC 6-arch NVIDIA `.ptxb` (`sm_75..sm_120`)**.

---

## Part IV — Falsifiable Phased Master Plan (Ordered by ROI)

### Phase 0 — Sub-Microsecond Hardware Telemetry & Benchmark Gate (`1–2 days`)
- **Goal & Hypothesis:** Establish deterministic, automated single-command regression harnesses on Metal 4 and CUDA (`T=1`, `MTP K=1..6` code & prose, `pp4096`, `32K/128K` QSA, cold JIT/open, agentic tool-turn TTFT) with built-in per-kernel `PM_PASS_PROF` / `PC_PASS_PROF` (`CUevent`) counters.
- **Exact Scope:**
  - `psionic/platform/cuda-host.c`: Add `PC_PASS_PROF=1` `CUevent` per-kernel profiler (matching `metal-host.m:1011`).
  - `psionic/platform/qwen4-cli.c`: Add `--bench-suite` outputting machine-readable JSON (`tok/s`, `achieved_gbps`, `verify_ms`, `draft_ms`, `ple_ms`, `vram_mib`).
- **Verification & Kill Criteria:** Zero runtime overhead (`< 0.2%`) when `PC_PASS_PROF` is unset; `--test-quant-kernels` and `--mtp-parity-test` `PASS`.

---

### Phase 1 — Zero-Risk Server, Desktop Loop & Compiler Quick Wins (`3–4 days`)
- **Goal & Hypothesis:**
  - **OpenAgents Desktop Real-Turn Coding:** Metal 4 `~46 -> 105+ tok/s` (`2.3×`), RTX 4080 `~28 -> 115+ tok/s` (`4.1×`), Tool-Loop Turn-2+ TTFT `~1,200 ms -> < 65 ms`, CUDA cold `.ptxb` load `74.8 s -> < 2.0 s`, CUDA `--mmproj` VRAM `-861 MiB`.
- **Exact Scope:**
  1. **Coax/Build Math & `---` Shared-Array Cleanup:** Inject `#pragma METAL fp contract(fast)` in `qwen4-metal.c` / `emit_c.cpp`; switch `qwen4-cuda-build.sh` & `cuda-host.c` from `--fmad=false` to `--fmad=true` (verifying `QUANT_TEST_PASS` tolerances); add `= ---` to all temporary shared arrays in `kernels.coax` & `kernels-cuda.coax`.
  2. **Default Greedy Local Coding Preset + GPU Top-K / Penalty-Aware Sampling:** Switch `psionicProviderPlugin.ts` local coding/tool defaults to `temperature: 0.0, repeat_penalty: 1.0`, and replace `248K` CPU `qsort` (`qwen4-cuda.c:3365`) and `248K` CPU float scans (`qwen4-metal.c:3920, 3973`) with a 2-stage GPU `top_k <= 64` + sparse penalty-token mask kernel so explicit creative (`temperature > 0`) + `repeatLevel` turns also run in `< 25 µs` on GPU **with `40.9K dvocab` enabled**!
  3. **Port `76085831` Speculative Primitives to `qwen4-cuda.c`:** Port `40.9K` `dvocab`, `SuffixDrafter`, deferred `mtp_pend` (eliminating the eager 3rd `blk.40` pass), single-launch `q4_mtp_commit_state`, shrink `Q4_VERIFY_SLOTS` `9 -> 5` (`-252 MiB` VRAM), and delete dead `s->d_mmproj_blob` (`-861 MiB` VRAM!).
  4. **Fix All 3 `qwen4-serve.c` / Desktop Agentic Bugs:**
     - Preserve exact `<think>\n...\n</think>\n\n` whitespace in `chat-encode.coax` (`100%` Snapshot-B hits on tool loops!).
     - Check `send_sse_event() < 0` + `recv(..., MSG_PEEK | MSG_DONTWAIT) == 0` in `qwen4-serve.c` decode loop (`< 5 ms` mid-stream steer abort!).
     - Enable `qwen4Local` system+tools prefix prewarm + disk-mmap snapshot (`~/.openagents/cache/psionic/prefix-*.bin`).
- **Verification & Parity Gate:** `--test-quant-kernels`, `--mtp-parity-test` (`exact_match=PASS`), `--prefix-cache-test` (`cosine=1.00000000`), live Desktop multi-turn tool call + mid-stream steer E2E.
- **Kill Criteria:** If `--fmad=true` causes `> 1e-4` logit drift on `--qsa-parity-test` (`T=2048` sparse vs dense), scope `fmad` strictly to dot-product kernels while keeping `precise` on `imrope`/norms.

---

### Phase 2 — Coax GPU Primitives, Zero-DRAM Rank-1 GDN & Fused HC/Barrier Collapse (`1 week`)
- **Goal & Hypothesis:**
  - **Apple M5 Max:** `T=1` `68 -> 118+ tok/s`, Coding MTP `105 -> 185+ tok/s`.
  - **NVIDIA RTX 4080:** `T=1` `72 -> 135+ tok/s`, Coding MTP `115 -> 215+ tok/s`.
- **Exact Scope:**
  1. **Coax Compiler Upgrades (`coax/src/emit_c.cpp`, `coax/src/compute.cpp`, `coax/lib/compiler/compute.coax`, `coax/lib/compute/{mma,apple}.coax`):**
     - Enable `--release` `versioned_for` bounds-check hoisting on `device()`, `32-bit` `Narrow` pass in `emit_cuda` (`NARROW_BOUND = 1<<30`), `const __restrict__` read-only view pointers, adjacent barrier elision, and `cu_dp4a`, `cu_shfl_xor_{f32,s32}`, `cu_f16_to_f32`, `cu_ldg_u32x4` / `am_load_u32x4`.
  2. **512-Thread Register-Resident `gdn_step_t` + Bit-Exact Precomputed-$d_t$ Rank-1 Lazy Fold (`kernels.coax`, `kernels-cuda.coax`, `qwen4-{metal,cuda}.c`):**
     - Fuse `conv1d + SiLU + L2 + recurrence + RMSNorm*SiLU(z)` into 1 kernel (`32` TGs × `512` threads); write $S_1$ at $t=0$, log `FP32` $(\gamma_t, k_t, d_t)$ (`0.94 MiB/slot`) for $t=1..K$, fold `a` accepted outer products on next step (`0 MiB` `gdn_ssm_ring`, `0` commit command buffer, `0` ULP error!). Switch persistent `gdn_ssm_buf` to **`BF16` by default** (`KL < 0.0002`, `-62.9 MB/tok`, `--gdn-f32` override).
  3. **Hyper-Connection & MoE Barrier Fusion:**
     - Fold `moe_hc_combine` into `hc_attn_norm` (`q4k_moe_hc_combine_norm`, `-40` barriers); fuse `hc_down_inject + hc_up_mix_q8s` (`-81` barriers); port `Q8S` HC repack to CUDA (`-321 MB/tok` on BF16 GGUFs); overlap async CPU PLE gather with `blk.0` on Metal via `pm_submit_async`.
- **Dependencies:** Coax stage-1 rebuild + `coax test coax/lib/compute/mma.coax --library` + `coax mutate --changed`.
- **Verification & Parity Gate:** Bit-exact `S_t` parity test between rank-1 lazy fold and eager reference across 1,000 random speculative rejections; `--mtp-parity-test` `PASS`; Metal barrier count verified `< 180` via `PM_PASS_PROF=2`.
- **Kill Criteria:** If 512-thread `gdn_step_t` exceeds `64` VGPRs/thread on `sm_89` or M5 Max (`maxTotalThreadsPerThreadgroup < 512`), tile as `2` TGs/head × `256` threads (`64` rows/TG, `16` regs/thread).

---

### Phase 3 — Per-Format `dp4a` / Vectorized Kernels, Per-Width Graphs & GPU-Chained `K=6` MTP (`1.5 weeks`)
- **Goal & Hypothesis:**
  - **NVIDIA RTX 4080 (`16 GB`):** `T=1` `135 -> 245+ tok/s`, Coding MTP `215 -> 420+ tok/s` (`8×` over `48.4` baseline!), `.ptxb` size `7.5 MB -> < 600 KB` (`< 1.0 s` cold JIT).
  - **NVIDIA RTX 3090/4090 (`24 GB`, `UD-IQ4_XS`):** `T=1` `270–315 tok/s`, Coding MTP `460–540 tok/s` (surpassing Strata's `181.4` / `319.6 tok/s`).
  - **Apple M5 Max:** `T=1` `118 -> 168+ tok/s`, Coding MTP `185 -> 285+ tok/s`.
- **Exact Scope:**
  1. **Specialized `cu_dp4a` + `QFUSE` (`Q8_1`) CUDA Kernel Suite (`kernels-cuda.coax`):**
     - Dedicated zero-branch `dp4a` + `__shfl_xor_sync` + `uint4` kernels for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ4_XS`, `IQ4_NL`, and `__shared__`-LUT `IQ2_XS`, `IQ2_S`, `IQ3_XXS` (retaining `q4_dequant_chunk8` solely for rare fallback types), plus warp-parallel `route_and_plan_256x8` expert deduplication + `LFUSE` shared expert.
     - Ship both a canonical fast 16 GB OpenAgents preset (`IQ2_XS`/`IQ3_XXS` experts + `IQ4_XS`/`Q4_K` trunk) and an automatic disk-cached first-load repack (`~/.openagents/cache/psionic/repack-*.bin`) converting stock `UD-IQ2_XS`'s `Q8_0`/`Q6_K` GDN, QSA, & `shexp` matrices to 128-bit warp-interleaved `Q4_K`/`IQ4_XS` (`B_step: 2.48 -> 1.58 GB` on 16 GB GPUs!).
  2. **Metal 4 Multi-Token Verify Fix & `Q6_K` Aligned Repack (`kernels.coax`, `qwen4-metal.c`):**
     - Fix `qwen4-metal.c:1141` (`proj16` preserved on large matrices), route `T = 4..8` dense & LM-head projections through `8×32` `simdgroup_matrix` / `matmul2d` (`Cost_verify(5)` dense time `11.7 ms -> 4.2 ms`, LM head `3.35 ms -> 1.25 ms`!), interleave `[gate; up]` expert rows, and split `Q6_K` `210 B` blocks into aligned `u32` arrays at load.
  3. **Per-Width CUDA Graphs (`T = 1..6` incl. `embed + blk.0`) + 1-CmdBuf GPU-Chained `blk.40` Drafting + Optimal `p_crit(j)` Gate:**
     - Chain up to `K = 6` `blk.40` draft steps in **1 command buffer / 1 CUDA Graph** with GPU-evaluated $P_{j-1} p_j > E_{j-1} (\Delta C_j / C_{j-1})$ early-exit indirect masks (`0` per-draft host syncs!).
- **Verification & Parity Gate:** Multi-arch `.ptxb` build (`sm_75, 80, 89, 90, 100, 120`), `cuobjdump` check confirming `REG <= 64`, `STACK == 0`, `dp4a > 0` across all hot kernels; `--test-quant-kernels`, `--mtp-parity-test K=1..6` `PASS`; WikiText-2 PPL delta `< 0.015` on repacked 16 GB preset.
- **Kill Criteria:** Any kernel exceeding `64` registers on `sm_89` or `STACK > 0` fails the build gate (`ptxas -v` CI check).

---

### Phase 4 — Neural Accelerator / Tensor Core Prefill (`3,000–15,000+ tok/s`) & 256K `kv_q8`/`q4_0` Tiers (`1 week`)
- **Goal & Hypothesis:**
  - **Prefill `pp4096`:** M5 Max `~600 -> 4,500–6,000+ tok/s`; RTX 4080 `847 -> 7,500+ tok/s`; RTX 4090 `-> 12,000+ tok/s`.
  - **Long-Context 256K:** Fit `35B + 256K KV + MTP` cleanly in **16 GB VRAM** (`Hadamard q4_0`), **24 GB VRAM** (`kv_q8`), and **36 GB Mac** (`kv_q8`), with flat `170–305 tok/s` decode at `256K`.
- **Exact Scope:**
  1. **Metal 4 `matmul2d` (`am_matmul_q4k_bf16`, `am_matmul_q6k_bf16` w/ `relaxed_precision = true`) + CUDA `cu_mma_bf16_16x8x16` (`B = 256..512`)** for all dense projections.
  2. **3-Pass Parallel Histogram MoE Prefill (`moe_hist -> moe_scan -> moe_place`)** with adaptive `16`/`32`/`64` M-tiles (eliminating `75%` padding waste and `34 ms` `q4k_moe_group_batch`).
  3. **Query-Tiled QSA Sparse FlashAttention (`16`-query block union) + Warp-Radix Top-512 Selector + `blk.40` KV-Only Prefill (`0..N-2`).**
  4. **Default `kv_q8` & Auto-16GB Walsh-Hadamard `q4_0` QSA KV Cache + `FP16` `k_pool` + Elastic `--kv-grow` (`32K` pages) + 120s Idle-Evicting `mmproj`:** Enable `kv_q8` (`26 MB/1K`) by default (`--kv-bf16` override) and auto-enable Hadamard `q4_0` KV (`14 MB/1K`) on `<=16 GB` GPUs when `ctx > 64K`.
- **Verification & Parity Gate:** `--qsa-parity-test` (`>= 99.5%` block overlap, `64K` passkey retrieval `PASS` in `< 12 s` total!), `256K` passkey needle-in-a-haystack `PASS`, `kv_q8` KL-divergence `< 0.0015` (`\Delta\text{PPL} < 0.005`), Hadamard `q4_0` KL `< 0.008` (`\Delta\text{PPL} < 0.025`).
- **Kill Criteria:** If `q4_0` KV degrades `256K` passkey accuracy below `99%` on any head, use `k8v4` (`int8` K for exact RoPE dot products + `q4_0` V, `2,464 MiB` at 256K).

---

### Phase 5 — Frontier Beyond-Strata: Top-2 Hybrid Tree, Workspace AST Drafter & XML Token Skipping (`1 week`)
- **Goal & Hypothesis:** Push real OpenAgents coding/editing/tool-call loop throughput past **`350–420 tok/s` on M5 Max**, **`520–640 tok/s` on RTX 4080**, **`560–680 tok/s` on RTX 4090**, and **`1,000+ tok/s` on RTX 5090**.
- **Exact Scope:**
  1. **`#authority` Dynamic Top-2 Tree Speculation (`mtp.coax` + `kernels{,-cuda}.coax`):** Add 64-bit `tree_mask` to QSA + `parent_slot` indexing to register-resident `gdn_step_t`; spawn a 2nd branch from `blk.40` step `j` whenever runner-up $p^{(2)} > \Delta C / C \approx 0.18$ (`T <= 8`).
  2. **O(1) Session + Workspace File-Context N-Gram Hash Drafter (`qwen4-serve.c` + `psionicProviderPlugin.ts`):** Maintain a rolling `64K`-bucket 3/4-gram hash table over all `live_tokens` + recently read workspace files (`0` GPU draft cost, `K = 6..8`).
  3. **Deterministic Qwen4 XML Tool-Call Token Skipping (`tool-parse.coax` + `qwen4-serve.c`):** Auto-inject `\n<function=`, unambiguous tool/parameter name completions from `tools[]` JSON schema, and `</function>\n</tool_call><|im_end|>` inside the verify batch.
- **Verification & Parity Gate:** `#authority` mutation gate (`coax mutate psionic/lib/qwen4/mtp.coax --changed origin/main` = `0` surviving mutants), bit-exact greedy tree-vs-`T=1` parity test, and live OpenAgents Desktop multi-file edit + tool-call benchmark.
- **Kill Criteria:** Tree branching automatically disables on steps where $p^{(1)} > 0.82$ (linear chain optimal) or $p^{(1)} + p^{(2)} < 0.35$ (high-entropy prose).

---

## Part V — "What NOT to Waste Time On" (Quantitative Anti-Roadmap)

1. **Do NOT Hand-Write `.cu` or `.metal` Sidecar Kernels Outside Coax:** Every missing instruction (`dp4a`, `__shfl_xor_sync`, `__ldg` `uint4`, `contract(fast)`, `versioned_for`) requires **`< 350` lines in `coax/src/emit_c.cpp` + `compute.cpp`** and permanently upgrades *every* model in Psionic (`Qwen4`, `Inkling`, `Ergo`) while keeping `#authority` CPU testability intact.
2. **Do NOT Offload/Stream MoE Experts Over PCIe on 16 GB or 24 GB GPUs:** Even PCIe 4.0 ×16 (`~24 GB/s` sustained) streaming `332 MB/tok` of active experts caps `T=1` at `~72 tok/s` (`13.8 ms` PCIe floor!) and breaks CUDA Graph capture via host-pinned ID syncs. Our Axis 1.4 packing table fits **100% of all `10,240` experts in VRAM** even at `256K` context on a 16 GB RTX 4080!
3. **Do NOT Move the `20B` Layer-1 PLE Table into GPU VRAM (Even on 128 GB Macs or 32 GB 5090s):** `per_layer_token_embd` is `11.0–13.4 GiB`, yet a single token reads only `16 × 128 × 4 B = 8 KB` (`0.00006%` of the table!). Overlapped with `blk.0`, async H2D of `8 KB` takes **`< 1.5 µs` (`< 0.05%` of step time)** while saving `11–13.4 GiB` of wired RAM/VRAM!
4. **Do NOT Build Wide (`T = 16..64`) Medusa / Sequoia Speculative Trees:** On a dense model, $T=32$ tree verify is nearly free; on Qwen4's `256`-expert top-`8` MoE, $T = 32$ activates $256(1 - (31/32)^{32}) = \mathbf{163\text{ experts/layer}}$ (**`20.4×` MoE DRAM bytes = `+11 GB` per verify pass!**), making verification `5×–6×` slower than `T=1` and causing a **net slowdown**! Keep $T \le 8$ (`K <= 6` or narrow Top-2 `K5`/`K7` tree).
5. **Do NOT Quantize GDN Recurrent State Below `BF16`/`FP16` (e.g., `INT8`/`INT4` SSM State):** Across `30` layers, `BF16` GDN state is already only **`30 MiB` (`60 MB/tok` R+W = `< 3%` of `B_step`)**. Compressing `30 MiB` to `INT8` saves `< 0.05 ms/tok` (`< 1.2%`) while introducing cumulative rounding drift across 100K+ recurrent steps.
6. **Do NOT Train or Ship External Draft Models (Standalone `0.5B` Drafter or Layer-Skip Self-Speculation):** A standalone `0.5B` `Q4` draft model reads `~300 MB/draft` (`3.5×` heavier than `85.5 MB` `Q4_0` `blk.40`), requires its own 24-layer KV cache, and has *lower* acceptance than Qwen4's co-trained `blk.40` NextN head (`92.4%` step-1 acceptance).
7. **Do NOT Use CUDA Dynamic Parallelism (`cudaLaunchDevice` / `-rdc=true` / `libcudadevrt`) for Indirect MoE Grids:** `-rdc=true` breaks standalone zero-Toolkit `.ptxb` driver JIT loading (`cuModuleLoadData`) and adds `~15–25 µs` device-launch latency per layer (`+0.8 ms/tok`). A **persistent grid-stride CTA loop reading `*d_active_tiles` in global L2** works inside standard CUDA Graphs on every driver (`sm_75..sm_120`) with `0 µs` launch overhead.

---

## Part VI — Post-Wave-1..5 Empirical Audit: Why We Are at `75 tok/s` (Mac) & `147 tok/s` (4080) Instead of `416` & `643 tok/s`

Following the completion of Phases 1–5 (`OpenAgentsInc/coax` `f2fcb2a`, `OpenAgentsInc/psionic` `9ac213e4`, `OpenAgentsInc/openagents` `e218e5bf7c`), we ran fresh per-kernel hardware counter profiles (`PM_PASS_PROF=1` on Apple M5 Max and `PC_PASS_PROF=1` on NVIDIA RTX 4080 `coderos-4080`) to audit **predicted vs. achieved** numbers across every term of the Master Multiplicative Identity.

### 6.1 Exact 4-Term Master Multiplicative Identity Reconciliation

$$
\text{TPS}(K) = \underbrace{\left(\frac{\text{BW}_{\text{peak}}}{B_{\text{step}}(1)}\right)}_{\text{Term 1: Byte Roofline}} \times \underbrace{\eta_{\text{alu/mem}}}_{\text{Term 2: Kernel BW Eff}} \times \underbrace{\eta_{\text{sched}}}_{\text{Term 3: Dispatch/Tail}} \times \underbrace{S_{\text{spec}}(K)}_{\text{Term 4: Speculative Gain}}
$$

| Hardware & Checkpoint | Stage | $\frac{\text{BW}_{\text{peak}}}{B_{\text{step}}(1)}$ (tok/s) | $\eta_{\text{alu/mem}}$ | $\eta_{\text{sched}}$ | `T=1` Decode (tok/s) | $S_{\text{spec}}(K)$ | **Speculative Decode (tok/s)** | Remaining Gap to Target |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max**<br>`614 GB/s` peak (`~530 GB/s` sus)<br>`Q4_K_M` (`2.47 GB`) vs `UD-IQ4_XS` (`2.02 GB`) | Baseline (`28dc0077`) | `242` | `0.326` | `0.665` | `52.4` | `1.26×` | **`66.2`** | `6.28×` |
| | **Actual Post-P1..P5 (`9ac213e4`)** | **`248`** | **`0.325`** | **`0.741`** | **`59.7`** | **`1.26×`** | **`75.1`** *(+35% XML)* | **`5.54×` (`1.23 × 2.40 × 1.21 × 1.55`)** |
| | Target (Part III) | `304` | `0.780` | `0.900` | `213.4` | `1.95×` | **`416.1`** | `1.00×` |
| **NVIDIA RTX 4080 (16 GB)**<br>`716.8 GB/s` peak (`~635 GB/s` sus)<br>`UD-IQ2_XS` + `Q4RP` (`1.78 GB` vs `1.58 GB`) | Baseline (`28dc0077`) | `289` | `0.251` | `0.668` | `48.4` | `1.07×` | **`51.8`** | `12.41×` |
| | **Actual Post-P1..P5 (`9501f271`)** | **`402`** | **`0.422`** | **`0.621`** | **`105.4`** | **`1.40×`** | **`147.4`** | **`4.37×` (`1.13 × 1.80 × 1.47 × 1.47`)** |
| | Target (Part III) | `454` | `0.760` | `0.910` | `314.0` | `2.05×` | **`643.7`** | `1.00×` |

> [!IMPORTANT]
> **Key Takeaway from the Reconciliation Table:**
> Every multiplicative factor accounts to `< 0.5%` for the measured throughput. Phases 1–5 **delivered** on memory-footprint compression (`256K` in `12.45 GiB` VRAM on RTX 4080 and `21.75 GiB` on Mac), cold startup (`74.8 s → 1.06 s`), `.q4p` disk-mmap TTFT (`5.6 s → 108.5 ms`), `Snapshot B` tool-loop caching (`100.0%` hit), and prefill (`3.37×`–`3.92×`), **but left `75–85%` of the decode leap unrealized** because seven concrete kernel-layout, fusion, and draft-graph items in Phases 2–4 were only partially implemented or bypassed on the `n_tok <= 8` path.

---

### 6.2 Measured Post-P1..P5 Kernel Profiles (`9ac213e4`) — The 7 Smoking Guns

#### A. Apple M5 Max `T=1` Decode Profile (`PM_PASS_PROF=1`, `9ac213e4`: `682` Passes, `19.576 ms` Kernel Sum)

| Kernel (`9ac213e4`, M5 Max `T=1`) | Calls | GPU Time (ms) | % Step | Avg TGs (`items`) | Achieved BW | Why It Missed the Target |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`q4k_proj16_q4k_u32`** *(GDN/QSA/shexp Q4_K)* | `88` | **`4.401`** | `22.5%` | `296.0` | **`145 GB/s`** (`24%`) | **No `Q4S4` planar repack & no `Q8_1` dot:** 32 SIMD lanes read `1,152 B`-strided AoS rows (`32` cache lines/load!) + scalar FP32 bitshift unpack instead of coalesced `uint4` + `char4` dot. |
| **`q4k_moe_gu_q4k_1`** *(40L × 8 routed gate+up)* | `40` | **`2.369`** | `12.1%` | `512.0` | **`159 GB/s`** (`26%`) | Same strided `Q4_K` AoS layout + split `gate`/`up` pointers (`16` streams) + scalar FP32 unpack. |
| **`q4k_proj16_q6s4`** *(`w_output` + 34 Q6_K projs)* | `35` | **`1.934`** | `9.9%` | `823.8` | **`340 GB/s`** (`55%`) | **Control proof:** Where we *did* repack to planar `u32x4` (`Q6S4`), BW jumped **`2.34×`** (`145 → 340 GB/s`, `~420 GB/s` on `w_output`!). |
| **`q4k_hc_up_mix_q8s_v2` + `hc_down_silu_q8s` + `hc_combine_norm`** *(81 HC sublayers)* | **`243`** | **`4.441`** | **`22.7%`** | `512` / `260` / **`4.0`!** | **`82 GB/s`** (`13%`) | **Barrier collapse was NOT completed (`682` passes vs `< 180` target!):** `81` `4`-TG `hc_combine_norm` passes alone burn **`1.688 ms` (`8.6%` of step) on 4 of 40 cores (`14.8 GB/s`)**! |
| **`q4k_moe_dn_q6k_nb` + `q4k_moe_dn_q4k_nb`** | `40` | **`1.836`** | `9.4%` | `1024.0` | **`126 GB/s`** (`21%`) | `down_exps` (`Q6_K` on 20 layers) was **not** wired to `q4k_moe_dn_q6s4_nb` on `T=1`, and `1,024` TGs compute `1` row of `cols=512` (`2` superblocks/lane). |
| **`q4k_proj4_bf16_v2` (`80`) + `q4k_moe_route_1` (`40`) + `q4k_shexp_gu_q4k` (`40`)** | **`160`** | **`2.558`** | **`13.1%`** | `58.5` / **`1.0`!** / `128` | **`38 GB/s`** (`6%`) | `q4k_moe_route_1` still launches **1 single warp (`32` threads) + full-GPU barrier `40×`/tok (`0.743 ms`)**; `[64, 2048]` `ssm_ba` and `shexp` remain un-merged. |
| **`q4k_gdn_step_fused` (`30`) + `qsa` (`30`) + misc** | `66` | **`1.756`** | `9.0%` | `32.0` / `16.0` | — | `FP32` GDN state (`120 MB` R+W vs `60 MB` `BF16` because `fold_a` vs in-step rounding differed by `1` ULP before fix). |

#### B. NVIDIA RTX 4080 `T=1`, `T=2` Verify & `blk.40` Draft Profiles (`PC_PASS_PROF=1`, `9501f271`: `937` Trunk Launches + `279` Draft Launches)

| Kernel (`9501f271`, RTX 4080 `sm_89`) | `T=1` Calls | `T=1` Time (ms) | `T=2` Time (ms) | Avg CTAs (`76` SMs) | Achieved BW | Exact Physical Bottleneck Proven by Profile |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`q4_dp4a_q4_k`** *(140 repacked trunk projs)* | `140` | **`2.483`** | **`3.126`** (`+26%`) | `1,115.4` | **`298 GB/s`** (`42%`) | Non-planar `144 B` `Q4_K` AoS stride caps BW at `42%`; `140` fragmented launches (`shexp_dn`, `attn_k/v`); **`T > 1` re-streams weights (`+51%` at `T=3`)** instead of register-tiling `mr=2..6` tokens! |
| **`q4_moe_gu_iq2_*` (`40`) + `q4_moe_dn_iq2_*/iq3_*` (`40`)** | `80` | **`2.057`** | **`3.282`** (`+60%`) | `1,024` / **`4,096`!** | **`161 GB/s`** (`22%`) | **`4,096`-CTA Shared-LUT Thrash:** `moe_dn` launches **`4,096` CTAs (`1` row = `148 B` of weights/warp!)**, each initializing `2–4 KB` `__shared__` codebook LUTs (`335 MB` of redundant LUT writes/tok!). |
| **`q4_hc_up_mix` (`81`) + `dp4a_q8s` (`81`) + `hc_combine_norm` (`81`)** | **`243`** | **`2.561`** | **`2.873`** | `512` / `260` / **`4.0`!** | **`142 GB/s`** (`20%`) | `81` `4`-CTA `hc_combine_norm` launches (`1.111 ms` on `4` of `76` SMs = **`3.1%` BW**!) + `3` launches/sublayer tail drain inside `decode_graph`. |
| **`q4_dp4a_q6_k`** *(`w_output` `248K` LM head)* | `1` | **`1.053`** | **`1.148`** | `62,080` | **`396 GB/s`** (`55%`) | `w_output` (`417 MB`) was left in `Q6_K` by default (`QWEN4_REPACK_LM_HEAD` not default -> `+137 MB/tok`, `+0.45 ms`). |
| **`q4_quantize_q8_1`** *(standalone activation quant)* | **`171`** | **`0.582`** | **`0.579`** | **`4.5`!** | **`5 GB/s`** (`0.7%`) | **`QFUSE` was NOT wired:** `171` standalone `4.5`-CTA launches (`94%` SMs idle) instead of fusing `Q8_1` write into preceding norm/combine/SwiGLU epilogues! |
| **`q4_shexp_gu` (`40`) + `proj_bf16` (`52`) + `moe_route_1` (`40`)** | **`132`** | **`1.371`** | **`1.766`** | `128` / `105` / **`1.0`!** | **`45 GB/s`** (`6%`) | Shared expert (`LFUSE`) not merged as 9th expert slot; router left in `BF16` (`42 MB`); `40` `1`-warp `moe_route_1` launches (`0.359 ms`). |
| **`q4_qsa_flash_tile4` on `T=1` Decode (BUG!)** | `10` | **`0.452`** | `0.492` | **`2.0`!** | — | **Dispatch bug:** `qwen4-cuda.c` calls the heavy Tensor-Core `flash_tile4` prefill kernel (`2` CTAs, `45 µs/call`) during `T=1` decode instead of Split-K `q4_attn_gqa_sk` (`0.05 ms`), wasting **`0.40 ms/tok`**! |
| **`q4_gdn_conv_l2` (`30`) + `step_t` (`30`) + `norm_gate` (`30`) + `ba` (`30`)** | `120` | **`0.756`** | `0.918` | `64` / `256` / **`8.0`!** | — | Split into `4` launches/layer (`120` launches) instead of `1` fused GDN kernel (`0.32 ms`). |
| **Ungraphed `blk.40` Draft Loop (`K=4..6`, `step=8/10`)** | **`279`** | — | **`2.93–3.01 ms`!** | `1`–`2,754` | — | **Biggest MTP bottleneck on CUDA:** `blk.40` drafting (`279` host launches, `Q8S` `dvocab` `0.62 ms`, `Q4_K` `blk.40` `0.42 ms`) is **NOT in a CUDA Graph**, burning **`3.0 ms/cycle` (`31%` of a 40L trunk pass!)** instead of `0.45 ms`! |

#### C. Why Prefill Hit `2,294 tok/s` (M5 Max) & `1,258 tok/s` (RTX 4080) Instead of `5,200` & `7,500 tok/s`
1. **On-the-fly lattice dequantization inside single-buffered CUDA Tensor Core loops (`q4_moe_gu_mma` / `q4_moe_dn_mma`):** On `UD-IQ2_XS`, unpacking `IQ2_XS`/`IQ2_S`/`IQ3_XXS` codebooks in software every `32` K-columns with `2` `__syncthreads()` barriers (`128` barriers per `K=2048` GEMM, `0` `cp.async` double-buffering, `16×32` per-warp tile) stalls `sm_89` Tensor Cores at **`~11 TFLOP/s` (`11%` of `97.5 TFLOP/s` peak)**.
2. **Serial token-by-token GDN recurrence (`for t: 0..<512`) in prefill:** Both `q4k_gdn_rec_fast` and `q4_gdn_step_t` step `512` prompt tokens sequentially (`512` dependent loop iterations × `30` layers = **`15,360` serial recurrent steps**), whereas **Chunkwise-Parallel WY Gated DeltaNet (`chunk = 64`)** converts intra-chunk state evolution into hardware `64×64` `matmul2d` / `mma.sync` matrix multiplies (`8×` fewer serial steps).

---

## Part VII — Phases 6–8 Master Execution Plan: Closing the Remaining `3×–4.4×` Roofline Gap

All proposed work strictly preserves the three core invariants: **100% Coax-generated kernels**, **zero-NVRTC multi-arch `.ptxb`**, and **100% lossless trunk verification (`--mtp-parity-test exact_match=PASS`)**.

### Revised Physics-Grounded Trajectory (`9ac213e4` Current → Phase 6 → Phase 7 → Phase 8)

| Hardware & Checkpoint | Metric | Original (`28dc0077`) | **Current (`9ac213e4`)** | **Phase 6** (Planar `Q4S4` / Multi-Row MoE + `QFUSE`) | **Phase 7** (Mega-HC `<140` Passes + `LFUSE`) | **Phase 8** (Draft Graph + `mr4`/`M8` Verify + WY-GDN) | Physical Roofline |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max (128 GB)**<br>`Q4_K_M` / `UD-IQ4_XS` | **Decode `T=1` (tok/s)** | `52.4` | **`59.7`** | `118–132` | `165–185` | **`190–210`** | `248–304` |
| | **Decode Coding + Spec (tok/s)** | `62.0` | **`75.1`** *(~100 w/ XML)* | `160–185` | `245–285` | **`330–410`** | `550+` |
| | **Prefill `pp2048` (tok/s)** | `~680` | **`2,294`** | `2,900` | `3,400` | **`4,800–6,000`** | `~11,500` |
| **NVIDIA RTX 4080 (16 GB)**<br>`UD-IQ2_XS` + `Q4RP` v2 | **Decode `T=1` (tok/s)** | `48.4` | **`105.4`** | `175–195` | `245–275` | **`285–310`** | `454` |
| | **Decode Coding + Spec (tok/s)** | `51.8` | **`147.4`** | `260–300` | `380–440` | **`500–620`** | `850+` |
| | **Prefill `pp2048` (tok/s)** | `320.6` | **`1,210`** (`1,258` `pp512`) | `2,200` | `2,600` | **`5,800–8,200`** | `~18,000` |

---

### Phase 6 — Unlock $\eta_{\text{alu/mem}}: 0.33\text{--}0.42 \to 0.74+$ (Planar `Q4S4` + `Q8_1` SIMD on Metal; Multi-Row MoE LUT + `QFUSE` on CUDA)

- **Target Gain:** M5 Max `T=1` **`59.7 → 125+ tok/s` (`2.1×`)**; RTX 4080 `T=1` **`105.4 → 185+ tok/s` (`1.75×`)**.
- **Exact Scope:**
  1. **Metal Planar `Q4S4` (`u32x4`) Repack + Sublayer `Q8_1` Integer/Half4 SIMD Matvec (`kernels.coax`, `qwen4-metal.c`):**
     - Apply the exact planar 128-bit `am_load_u32x4` interleaving already proven on `q4k_proj16_q6s4` (`340–420 GB/s`!) to **all `Q4_K` trunk & MoE weights (`Q4S4`)** AND wire `down_exps` (`Q6_K`) to `q4k_moe_dn_q6s4_nb` (replacing the `145 GB/s` strided `q4k_proj16_q4k_u32`, `159 GB/s` `q4k_moe_gu_q4k_1`, and `126 GB/s` `q4k_moe_dn_q6k_nb`, saving **`~5.2 ms/tok`** on M5 Max!).
     - Pre-quantize sublayer input `x` once into `Q8_1` (`int8[32] + f16 d + f16 sum`) so Metal inner loops use packed 4-way integer dot (`dot(char4, char4)` in Coax `apple.coax`) instead of `32` scalar bitshifts + `int->f32` conversions per superblock.
  2. **CUDA Multi-Row Shared-LUT MoE (`16` Rows/CTA) + Planar `Q4RP` v2 + Default `Q4_K` `lm_head` (`kernels-cuda.coax`, `qwen4-gguf.c`):**
     - Refactor `q4_moe_dn_iq2_s/iq2_xs/iq3_xxs_dp4a` and `q4_moe_gu_iq2_*` from `1` row/warp (`4,096` CTAs initializing `335 MB` of `__shared__` LUTs/tok!) to **`16–32` rows per CTA** sharing ONE `__shared__` codebook load across `16–32` output rows (`4,096 → 512` CTAs, `-87.5%` LUT init overhead, `2.06 ms → 0.68 ms` = **`490 GB/s`**!).
     - Upgrade `Q4RP` v2 (`qwen4-gguf.c`) to emit warp-interleaved `uint4` `Q4_K` tiles (`298 → 520+ GB/s`, `2.48 ms → 1.42 ms`) and include `output.weight` (`Q6_K 417 MB → Q4_K/IQ4_XS 280 MB`, `1.05 ms → 0.52 ms`, verified $\Delta\text{PPL} < 0.008$) on `<= 16 GB` GPUs.
  3. **Eliminate All `171` Standalone `q4_quantize_q8_1` Launches (`QFUSE` Epilogues) + Fix `T=1` `q4_qsa_flash_tile4` Dispatch Bug (`qwen4-cuda.c`):**
     - Fuse `Q8_1` output quantization directly into `q4_hc_up_mix_dp4a`, `q4_gdn_rmsnorm_gate_q8`, `q4_qsa_gqa_reduce`, and `q4_moe_gu_*` (`-171` launches, **`-0.58 ms/tok`**).
     - Route `n_tokens <= 4` in `qwen4-cuda.c` back to Split-K `q4_attn_gqa_sk` instead of `2`-CTA `q4_qsa_flash_tile4` (**`-0.40 ms/tok` in 3 lines of C**!).

---

### Phase 7 — Unlock $\eta_{\text{sched}}: 0.62\text{--}0.74 \to 0.90+$ (Collapse `682` / `937` Passes Down to `< 140` Launches/Step)

- **Target Gain:** M5 Max `T=1` **`125 → 175+ tok/s`**; RTX 4080 `T=1` **`185 → 260+ tok/s`**.
- **Exact Scope:**
  1. **Single-Launch Fused Hyper-Connection Sublayer (`243 → 81` Passes on Both Metal & CUDA, `-2.8 ms` Mac / `-1.6 ms` 4080):**
     - Today each of the `81` HC sublayers runs `3` kernels (`hc_combine_norm` `[4 TGs!]` → `hc_down_silu` `[260 TGs]` → `hc_up_mix` `[512 TGs]`). Because `hc_down` has only `lowrank = 64` rows (`[64, 8192]` `Q8S` = `544 KB`, fitting 100% in M5 SLC / RTX 4080 `64 MB` L2!), fuse `combine_norm` into the producer epilogue (`moe_hc_combine` / `ssm_out` / `attn_out` writing normalized `Q8_1` `[4, 2048]` directly!) and fuse `hc_down_silu + hc_up_mix_q8_1` via L2/cooperative reduction — eliminating **`162` launches and `162` full-chip barriers per token** (including all `81` `4`-TG `hc_combine_norm` stalls!).
  2. **`LFUSE` 9-Slot Shared+Routed MoE + Fused Router Top-8 (`-120` Launches/Step, `-1.6 ms` Mac / `-1.0 ms` 4080):**
     - Quantize the `[257, 2048]` merged router to `Q8_0` (`274 KB`, fitting in L2!) and fuse warp-radix `top-8` selection directly into the router CTA epilogue via an atomic completion counter (eliminating all `40` `1`-warp `moe_route_1` launches!).
     - Append the shared expert (`shexp`) as **slot `8` (`9` active experts = `8` routed + `1` shared)** inside `moe_gu` and `moe_dn` (`-80` separate `shexp_gu`/`shexp_dn` launches/tok!).
  3. **Merged Layer Projections & Single-Launch CUDA GDN (`-150` Launches/Step):**
     - Merge GDN `[qkv_gate; beta_alpha]` into `[12352, 2048]` (`-30` launches), merge QSA `[q; k; v; idx_q; idx_k]` (`-40` launches), and fuse CUDA's `gdn_conv_l2 + gdn_step_t + gdn_rmsnorm_gate_q8` into 1 launch/layer (`120 → 30` launches, matching Metal's `q4k_gdn_step_fused` while fixing the 1-ULP `fold_a` `BF16` FMA ordering so Metal also runs `BF16` GDN `30 MiB` with `8/8 exact_match=PASS`).

---

### Phase 8 — Unlock $S_{\text{spec}}: 1.3\times \to 2.0\times+$ & Prefill `3×` (Captured `blk.40` Graph, `mr4`/`M8` Multi-Token Verify & Chunkwise WY-GDN)

- **Target Gain:** M5 Max Speculative **`330–410 tok/s`**, `pp2048` **`4,800–6,000 tok/s`**; RTX 4080 Speculative **`500–620 tok/s`**, `pp2048` **`5,800–8,200 tok/s`**.
- **Exact Scope:**
  1. **Capture the `K=6` `blk.40` Draft Loop in a Single CUDA Graph + `Q4_0` `dvocab`/`blk.40` (`3.01 ms → 0.45 ms`, `6.7×` Faster Drafting!):**
     - Quantize `40.9K` `dvocab` from `Q8S` (`87 MB`) to `Q4_0`/`Q4S4` (`46 MB`, `-47%` bytes) and repack `blk.40` (`UD-IQ2_XS` embedded NextN block) to `Q4_0`, then capture all `K = 6` GPU-chained `blk.40` draft steps (using the existing `d_draft_active` early-exit flag!) into **`s->draft_graph`** (`279` host launches → **`1` `cuGraphLaunch`**!).
  2. **Register-Tiled Multi-Token Verify (`mr = 2..8` `dp4a` on CUDA; `M = 8` `matmul2d` + `T <= 8` Expert Deduplication on Metal & CUDA):**
     - Replace `T = 2..8` loop-over-token `dp4a` / scalar `nb` verify kernels with **register-tiled `mr4`/`mr8` `dp4a` (CUDA) and `M = 8` `matmul2d` (Metal 4)** across all dense, HC, and LM-head layers (`1.00×` weight reads for `T = 1..8`, `0%` multi-token dense slowdown instead of `+51%–120%`!).
     - Enable `moe_hist -> moe_scan -> moe_place` expert deduplication for `n_tok >= 2` (deduplicating shared experts across tree/chain tokens and grouping `ce >= 2` tokens onto one expert weight read), dropping $C_{\text{verify}}(5)/C_{\text{verify}}(1)$ to **`1.30×–1.42×`**.
  3. **Chunkwise-Parallel WY Gated DeltaNet (`chunk = 64`) + Double-Buffered `cp.async` Tensor Core Prefill (`2.5×–5×` Additional Prefill Speedup):**
     - Implement the `#authority`-verified `chunk = 64` WY parallel Gated DeltaNet representation (`psionic/lib/qwen4/deltanet.coax` + `matmul2d`/`mma.sync` kernels), replacing `512` serial recurrent steps/chunk with `8` matrix-parallel chunks.
     - Add 2-stage shared-memory double-buffering + `64×64` warp-tiled `mma.sync` (and load-time / scratch `BF16` tile unpack for active `IQ2` experts when `B >= 256`) to lift RTX 4080 prefill from `11%` to `55%+` Tensor Core utilization (`5,800–8,200 tok/s`).

---

## Part VIII — Comparative Deep-Dive of `satellitedown/qwengine` (`1,193 tok/s` RTX 5090) & Phase 9 Frontier Integration Plan

Static source audit of `https://github.com/satellitedown/qwengine` (`cinference` + `ingine` lineage, Apache-2.0) explains its `1,145–1,449 tok/s` single-stream numbers on an **NVIDIA RTX 5090 (`sm_120a` Blackwell, `32 GB` GDDR7, `1,792 GB/s` DRAM BW, `96 MB` L2, `170` SMs)** and isolates the exact architectural mechanisms we should bring into Psionic's Coax CUDA & Metal 4 engines.

### 8.1 Roofline Normalization: Hardware Bandwidth vs. Speculative Architecture

| Metric / Configuration | `qwengine` on RTX 5090 (`1,792 GB/s`, `32 GB`) | Hardware-Normalized Equivalent on RTX 4080 (`717 GB/s`) | Hardware-Normalized Equivalent on Apple M5 Max (`614 GB/s`) | Key Physical Insight |
| :--- | ---: | ---: | ---: | :--- |
| **`T=1` Plain Decode (`--spec none`)** | **`395.8–402.4 tok/s`** (`3.08 ms`, `~2.45 GB` `FP8`+`NVFP4` = `55%` BW) | `~160 tok/s` (`~225 tok/s` @ `1.58 GB` `UD-IQ2_XS`) | `~137 tok/s` (`~169 tok/s` @ `2.02 GB` `UD-IQ4_XS`) | Matches our Phase 6–7 `T=1` targets; no magic beyond `55–75%` coalesced BW + low launch overhead. |
| **`blk.40` MTP (`--spec mtp`, `k <= 3`)** | **`624.8–765.8 tok/s`** (`1.55×–1.93×`) | `~250–306 tok/s` (`~350–435 tok/s` @ `UD-IQ2_XS`) | `~214–262 tok/s` (`~330 tok/s` w/ Top-2 tree) | Matches our Phase 8 captured-graph + `mr4`/`M8` MTP target (`1.8×–2.0×`). |
| **DFlash2 (`B=8` Parallel 5L Block-Diffusion) + `(8,4,2)` Lookup** | **`1,144.6–1,448.7 tok/s`** (**`2.89×–3.66×` over `T=1`!** `5.57–8.00 tok/round` in `4.54 ms`) | **`~460–580 tok/s`** (`~650–800 tok/s` @ `UD-IQ2_XS`!) | **`~395–500 tok/s`** (`~460–560 tok/s` @ `UD-IQ4_XS`!) | **The real step-change:** `7` drafts in **1 parallel `B=8` dense pass** (`4.57–5.43` accepted/round vs `~1.6` for `blk.40` MTP), using `0.44 GiB` *less* VRAM! |

---

### 8.2 High-Leverage `qwengine` Techniques Directly Upgradeable into Phases 6–8 (Metal 4 & CUDA `sm_89..sm_120`)

1. **`OutGrWrite` & `OutGrMix` Register-Preloaded Producer/Consumer HC Epilogues (`linear_output.cuh`, `gr.cu`):**
   - Instead of launching standalone `hc_combine` or `hc_mix` kernels, `qwengine` fuses **both** into the surrounding GEMVs with **pre-mainloop latency hiding**:
     - **`OutGrWrite` (fused into `ssm_out`, `attn_output`, and `moe_down`):** Before the GEMV K-loop begins, each warp preloads `inj[t, 0..3]` (`float4`) and the `4` residual stream values `X[t, 0..3, row]` into registers; at the end of the K-loop, it writes `X[t, s, row] = fma(inj[t, s], v, X[t, s, row])` directly (`0` `hc_combine` launches!).
     - **`OutGrMix` (fused into `hc_up`):** Preloads `Xn[t, 0..3, d]` before the `hc_up` K-loop and emits `mix[t, d] = bf16(0.25 * sum_s sigmoid(v[4d+s]) * Xn[t, s, d])` (+ optional `Q8_1` sublayer input quant) directly (`0` `hc_mix` launches!).
   - *Action for Phase 7:* Adopt `OutGrWrite` + `OutGrMix` preload epilogues in both `kernels.coax` and `kernels-cuda.coax` — cleaner, race-free, and eliminates `162` launches/token without cross-CTA atomics.

2. **Zero-Histogram In-Kernel Warp-Ballot `T = 1..8` MoE Deduplication (`moe_decode.cu`):**
   - For `M = 1..8`, `M * TOPK <= 64` expert assignments fit in **two 32-lane warp registers (`lo`, `hi`)**!
   - In `moe_up`, launching `grid(tiles, M * 8)`, every warp computes a 64-bit `slot_mask(e, lo, hi)` via `__ballot_sync` (CUDA) / `simd_ballot` (Metal) in ~10 cycles; if `ctz64(mask) != slot`, the duplicate CTA **exits immediately before touching DRAM**! The winning CTA loads the expert's weight tile **once** and dots against all matching tokens (`popcount(mask)`) in registers / `mma.sync` / `matmul2d`.
   - In `moe_down_combine`, `warp 0` compacts all `U <= M * 8` unique experts + 64-bit token-slot bitmasks into `__shared__` / `threadgroup` memory in `< 25` cycles (`0` `moe_hist` / `moe_scan` / `moe_place` launches needed for `T = 1..8`!), streams `4` unique experts in parallel, adds `y_shared`, and applies `OutGrWrite` in one single kernel!

3. **Intra-Layer `aux_stream` Graph DAG + Concurrent `bg_stream` State Fold + Dual-Bank Whole-Round Graphs (`forward.cpp`, `step_graph.cpp`):**
   - Fork an `aux_stream` via `cudaEventRecord` / `cudaStreamWaitEvent` (captured natively inside CUDA Graphs, and mirrored on Metal 4 via non-overlapping pass buffer barriers) at **3 intra-layer fork points**:
     1. **GDN:** Run `ssm_ba` + gating on `aux_stream` parallel to `attn_qkv_gate` + `conv1d`.
     2. **QSA:** Run `indexer_qk` + `indexer_score_topk` on `aux_stream` parallel to `attn_qkv` + `qk_norm_rope_kv_append`.
     3. **MoE:** Run `shexp_gu` + `shexp_dn` on `aux_stream` parallel to `moe_route` + `moe_up`, joining right before `moe_down_combine` adds `y_shared`.
   - Capture the **entire speculative round** (`MappedHostBuffer` H2D → 40L trunk → `lm_head` → verify/accept → **fork `bg_stream` (`sms - 42` CTAs) for `gdn_fold` + `ple_fold` overlapped with drafting** → join → D2H) into **dual pre-warmed graph banks** (`greedy` and `sampled`).

4. **Explicit L2 Eviction Partitioning (`evict_first` Streamed Weights + `evict_last` L2-Resident Draft Head) & `PDL` Pre-Wait Prefetch (`l2.cuh`, `pdl.cuh`):**
   - `OpenAgentsInc/coax` (`a189817`) now provides `cu_ldg_cs_u32x4` (`evict_first` / streaming) and `cu_ldg_last_u32x4` (`evict_last`)!
   - Stream all `1.6–2.5 GB` trunk & MoE weights with `cu_ldg_cs_u32x4` so they never evict activations, KV/GDN state, or the **`32K–40.9K` `Q4S4` draft head (`35–45 MiB`)**, which stays **100% resident inside RTX 4080's `64 MB` L2 (`cu_ldg_last_u32x4`) and M5 Max's SLC** (`~5–7 TB/s` instead of DRAM!).
   - On Hopper/Blackwell (`sm_90+`), emit PTX `griddepcontrol.launch_dependents` / `griddepcontrol.wait` (`cudaLaunchAttributeProgrammaticStreamSerialization = 1`) so immutable weight and `30 MiB` GDN state loads issue *before* the producer kernel finishes.

5. **`6`-Shuffle Pairwise GDN Warp Reduction (`recurrent.cuh`) & Hadamard-Rotated Tensor-Core QSA (`attention.cu`):**
   - Replace `4 × 5 = 20` warp shuffles in GDN state-row dot products with `qwengine`'s commutative pairwise tree (`2` shuffles at offset `16`, `1` at `8`, `1` each at `4, 2, 1` = **`6` shuffles total**, bit-exact!).
   - On QSA decode (`T = 1..8`), unpack `32`-key chunks of Hadamard-rotated `kv_q8` / `k8v4` into shared/threadgroup `FP16` tiles and contract `8` query heads per KV head via `cu_mma_f16` / `matmul2d` instead of scalar lane loops.

---

### 8.3 Phase 9 — Beyond-MTP Frontier: Native DFlash2 Parallel Block-Diffusion Drafter, Online LMS Speculation Controller & Blackwell `NVFP4` (`sm_120`)

- **Target Gain:** M5 Max Speculative **`420–540 tok/s`**; RTX 4080 Speculative **`650–820 tok/s`**; RTX 5090 (`sm_120` `NVFP4`) **`1,200–1,500+ tok/s`**.
- **Exact Scope:**
  1. **Native Coax DFlash2 5-Layer Block-Diffusion Drafter (`psionic/lib/qwen4/dflash.coax` + Metal 4 & CUDA Backends):**
     - Support optional `--dflash-dir` / companion GGUF (`5` dense layers, `H = 2048`, `I = 6144`, `16` Q / `2` KV heads `head_dim = 128`, `sliding_window = 2048` = `10 MiB` KV ring, dynamic 2-tap `G = 128` grouped convs, `block_size = 8` proposing **`7` draft tokens in 1 parallel `B = 8` Tensor Core / `matmul2d` pass**).
     - Tap `attn_gr` `mix` `[T, 2048]` at trunk layers `[20, 24, 28, 32, 36]`, project via `fc` (`[2048, 10240]`), score against the L2/SLC-resident `32K` draft head **plus a dynamic `512`-token per-sequence prompt/workspace supplement** (`dflash_score_supplement` scoring out-of-32K code identifiers directly from `w_output`), and run the `#authority`-verified `rank = 256` top-16 bilinear candidate selector (`predecessor_codebook` / `successor_codebook`) for both greedy and exact lossless speculative sampling (`--mtp-parity-test` `exact_match=PASS`).
  2. **`#authority` Online LMS Cost-Model `SpeculationController` + Multi-Window `(8, 4, 2)` Confidence Bypass (`mtp.coax`):**
     - Track online EMAs of base verify latency $D$, marginal per-token cost $\gamma$ (via `0.4%`-throughput-capped $\pm 1$-width exploration probes every `32–128` rounds), per-position conditional acceptance $a_1 \dots a_7$, and per-window `(8, 4, 2)` N-gram lookup hit probability — selecting optimal `(source, k)` each step and **skipping GPU drafting completely** when N-gram/workspace lookup confidence $\ge 0.96$.
  3. **Blackwell `sm_120` Native `NVFP4` (`cvt.rn.bf16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2`) & Direct Safetensors Loader in Coax/Psionic:**
     - Add `cu_cvt_bf16x2_e2m1x4` and `cu_cvt_f16x2_e4m3x2` to `coax/lib/compute/mma.coax` (`sm_120` `.ptxb` slice, portable software LUT fallback on `sm_75..sm_90`) and wire Psionic's safetensors loader (`#1184`) to run `Integral-Inference/Qwen4-35B-A3B-NVFP4` natively on 32 GB+ Blackwell GPUs with zero NVRTC and full OpenAgents Desktop integration (`.q4p` disk prefix mmap, `mmproj` vision, and `#authority` XML tool-call token skipping).

---

### 8.4 Measured Phase 9A Receipts — Native Coax `DFlash2` (`B=8`) + `(8, 4, 2)` `PromptLookup` (2026-12-07)

- **`#authority` Specification & Mutation Gate (`0` Surviving Mutants):**
  - `psionic/lib/qwen4/dflash.coax` (`RadixArk/Qwen4-35B-A3B-Dflash2` config admission, `[19, 23, 27, 31, 35] -> [20, 24, 28, 32, 36]` trunk `attn_gr` mix taps, `2048`-slot KV ring & SWA mask invariants, dynamic 2-tap `G = 128` grouped conv oracle, `512`-token `DfSupplement` tracker, `rank = 256` bilinear `top-16` candidate walk, and lossless greedy + stochastic rejection-sampling verifier): **`12/12` checks pass; `1,270` mutants, `1,240` killed, `0` survived (`30` marked equivalent)**.
  - `psionic/lib/qwen4/mtp.coax` (`(8, 4, 2)` `PromptLookup` `>= 0.96` GPU-draft bypass + `Q4SpecMode.dflash` `K = 7`): **`21/21` checks pass; `85` changed mutants, `82` killed, `0` survived (`3` marked equivalent)**.
- **100% Coax-Generated Metal 4 & Multi-Arch CUDA `.ptxb` Kernels (`0` Spills, `0` Hand-Written `.metal`/`.cu`):**
  - Added 15 `q4_df_*` Metal 4 (`matmul2d` `B=8` `Q8S`, Split-K SWA, `top-16` + `512`-token `w_output` supplement + `rank=256` bilinear selector) and 15 `q4_df_*` CUDA `.ptxb` kernels (`64x8` `cu_mma_f16` `Q8S` & `Q4S4`, `PcGraph` `dflash_draft_graph` + `dflash_ctx_graphs[1..8]`, zero-Python `qwen4-dflash.{h,c}` safetensors loader, and `10 MiB` `.q4p` / `Q4PrefixSnap` KV ring save/restore).
  - Multi-arch `qwen4-kernels-cuda.ptxb` (`sm_75, ptx:sm_75, sm_80, sm_86, sm_89, sm_90, sm_120`, `64.1–90.6 ms` cold load, zero NVRTC): `cuobjdump -res-usage` confirms **`STACK:0 LOCAL:0` (`0` bytes stack frame, `0` bytes spill stores, `0` bytes spill loads) across 100% of kernels**.

#### 1. Lossless Parity (`--mtp-parity-test --n-predict 128`) & Prefix Cache (`--prefix-cache-test`)

| Hardware & Checkpoint | `T=1` Base | `DFlash2` `K=2` | `DFlash2` `K=4` | `DFlash2` `K=7` (`B=8`) | `--prefix-cache-test` (`2,793 -> 2,817` toks) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Apple M5 Max (`128 GB`, Metal 4)**<br>`Qwen4-35B-A3B-Q4_K_M` + `dflash2` | `80.81 tok/s` | `73.10 tok/s`<br>`avgAccept = 1.633`<br>**`exact_match = PASS`** | `77.77 tok/s`<br>`avgAccept = 2.970`<br>**`exact_match = PASS`** | `58.31 tok/s`<br>**`avgAccept = 3.367`**<br>**`exact_match = PASS`** | `warm = 82.3 ms` vs `cold = 1,919.0 ms` (**`23.32x`**)<br>**`cosine = 1.00000000`**, `max_abs_diff = 0` |
| **NVIDIA RTX 4080 (`16 GB`, CUDA `.ptxb` `sm_89`)**<br>`Qwen4-35B-A3B-UD-IQ2_XS` + `dflash2` | `148.08 tok/s` | `180.80 tok/s` (`1.22x`)<br>`avgAccept = 1.723`<br>**`exact_match = PASS`** | **`204.70 tok/s` (`1.38x`)**<br>`avgAccept = 2.879`<br>**`exact_match = PASS`** | `184.44 tok/s` (`1.25x`)<br>**`avgAccept = 3.607`**<br>**`exact_match = PASS`** | `warm = 101.1 ms` vs `cold = 1,268.7 ms` (**`12.55x`**)<br>**`cosine = 1.00000000`**, `max_abs_diff = 0` |

#### 2. End-to-End Speed, Acceptance & GPU Memory (`T=1` vs `blk.40` MTP vs `DFlash2 + (8, 4, 2) Lookup`)

| Hardware & Checkpoint | Mode | Coding (`--mtp-parity-test` / `--bench-suite`) | Code-Edit Refactor (`212` prompt -> `256` gen, `--temp 0`) | Reasoning / Prose (`--bench-suite`) | GPU / VRAM Footprint |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Apple M5 Max**<br>`Q4_K_M` (`ctx=4096`) | `T=1` (`--draft-k 0`) | `72.29–80.81 tok/s` | `76.61 tok/s` | `72.29 tok/s` | `22,548 MiB` |
| **Apple M5 Max**<br>`Q4_K_M` (`ctx=4096`) | `blk.40` MTP (`K=2`) | `65.50 tok/s` (`avgAccept = 1.286`) | `87.51 tok/s` (`1.14x`, `avgAccept = 1.723`) | `55.68 tok/s` (`avgAccept = 0.857`) | `23,317 MiB` |
| **Apple M5 Max**<br>`Q4_K_M` (`ctx=4096`) | **`DFlash2 + (8,4,2) Lookup`** | `77.77 tok/s` (`K=4`, `avgAccept = 2.970`) / `71.70 tok/s` (`K=3`, `avgAccept = 1.977`) / `55.11 tok/s` (`K=7`, **`avgAccept = 3.094`**) | **`92.30 tok/s` (`1.20x`, `avgAccept = 5.692`)** | `48.74 tok/s` (`K=3`, `avgAccept = 0.955`) | **`23,261 MiB`** (`-56 MiB` vs `blk.40` MTP) |
| **NVIDIA RTX 4080**<br>`UD-IQ2_XS` (`ctx=16384`) | `T=1` (`--draft-k 0`) | `148.08–157.47 tok/s` | `157.98 tok/s` | `157.47 tok/s` | `13,425 MiB` |
| **NVIDIA RTX 4080**<br>`UD-IQ2_XS` (`ctx=16384`) | `blk.40` MTP (`K=4`) | `163.67 tok/s` (`avgAccept = 1.000`) | `224.61 tok/s` (`1.42x`, `avgAccept = 3.048`) | `156.89 tok/s` (`avgAccept = 0.753`) | `13,965 MiB` |
| **NVIDIA RTX 4080**<br>`UD-IQ2_XS` (`ctx=16384`) | **`DFlash2 + (8,4,2) Lookup`** | **`204.70 tok/s` (`K=4` parity, `1.38x`, `avgAccept = 2.879`)** / `184.44 tok/s` (`K=7` parity, **`avgAccept = 3.607`**) / `150.71 tok/s` (`K=4` suite, `avgAccept = 1.844`) | **`238.93 tok/s` (`1.51x`, `avgAccept = 5.119`)** | `108.62 tok/s` (`K=4`, `avgAccept = 1.063`) | **`14,064 MiB`** (`+99 MiB` net; skipping `blk.40` saves `~540 MiB`) |

- **Key Bottleneck Analysis for Phase 9B:** `DFlash2` raises draft acceptance **`1.84x–2.41x` on open-ended coding (`3.09–3.61` accepted drafts/round)** and **`5.12–5.69` accepted drafts/round on code editing** while fitting comfortably in `16 GB` VRAM (`14.06 GiB` at `16K` ctx by skipping `blk.40`). Whole-round `tok/s` on `4.5`-bit `Q4_K_M` (M5 Max) and `UD-IQ2_XS` (RTX 4080) is now bounded by **`T = 8` MoE expert verification fanout** (`~48–54` unique experts = `3.5–3.9 GB`/round on `Q4_K_M`), making §8.2's warp-ballot `T = 1..8` MoE deduplication + `OutGrWrite`/`OutGrMix` fused epilogues the direct multiplier to unlock the full `2.5x–3.5x` `DFlash2` ceiling.


