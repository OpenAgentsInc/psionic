# DeepSeek natively: what the pre-reset work teaches

Planning note, 2026-10-29, for Part IX of the
[book plan](../../book/PLAN.md) and chapter 17's qualification rules.
It condenses the pre-reset DeepSeek V4.1 Flash work, which ran from about
October 12 to 23, 2026, in the old Rust Psionic. Read the sources with
`git show 0b401561a0^:<path>`:

- `docs/psionic/deepseek-v41-native.md`: the architecture, phases and measurements.
- `docs/psionic/deepseek-v41-completion.md`: gates G1–G8 and their evidence.
- `docs/psionic/v41-single-box.md`: one GPU with an expert cache.
- `docs/psionic/deepseek-support-plan.md`: the model ladder and the DS0–DS6 queue.
- `docs/psionic/v41-metal-plan.md`: Apple GPU stages.
- `docs/psionic/deepinfer-lessons.md`: DeepSeek's released engine.
- The research notes in `docs/research/deepseek/`: DeepSeek's serving article, Project Maya, NVIDIA FLARE and the CSF checkpoint.
- The two audits, `docs/audits/2026-10-21-deepseek-six-hour-review.md` and `docs/audits/2026-10-22-deepseek-closed-issues.md`.

None of that code exists any more, and none of it is restored. The numbers
below are historical measurements of a Rust/CUDA implementation, not
Psionic claims.

## The model

`deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe` (**official MIT License**; backward-compatible with `DeepSeek-V4.1-Flash-1017` at `08c8657f…`): 510.3 GB (`510,286,023,000` payload bytes across `96,085` tensors) in 48
shards. It has 40 decoder layers of one block type, plus 3 draft layers (`mtp.0..2`, DSpark).
Width is 5,120 and the vocabulary is 129,280.

> **Active Target Policy:** Psionic's Cloud TPU, Metal 4, CUDA, and post-training teacher stacks strictly target **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`8108c1f477ea07125394e8be834696f6f9b13cfe`, **MIT License**, backward-compatible with `1017`) — **never `DeepSeek-V3.2`**.

- **Attention.** There are 64 query heads and one shared 512-wide KV head
  (64 rotary dimensions), with a sink in the softmax. Layers 0–1 use only a
  128-token window. Layers 2–19 add a gated pooling compressor (ratio 2), and
  layers 20–39 an ungated one (ratio 1).
- **Cross-layer sharing.** KV is reused from layers 2, 8, 14 and 20, and the
  indexer from layers 2, 8, 14, 20, 24, 28, 32 and 36. Layer 20 chooses the
  top 2,048 blocks of 8 tokens, and layers 21–39 read them. Indexer top-k is
  512.
- **Hyper-connections.** Four residual streams of 5,120 values. Each
  sub-block has 24 coefficients, including a 4×4 mix normalized by 20
  Sinkhorn iterations.
- **Experts.** 384 routed experts (6 active) plus one shared expert, with
  square-root-softplus scores. A bias is used for selection only, and the
  route scale is 1.5. SwiGLU is clamped at 10.
- **Engram.** Hashed n-gram tables at layers 1 and 14, over a 99,092-id
  compressed vocabulary. Each table is about 101 GB. A decode token reads 24
  rows (6,336 bytes). The bucket multipliers come from NumPy's random number
  generator and must be reproduced exactly.
- **Weights.** Most dense weights and the shared expert are FP8 E4M3 with
  UE8M0 scales per 32×32 block. Routed experts are packed FP4 E2M1, low
  nibble first at even K, with separate UE8M0 scales per row and 32 K values.
  A 0xFF scale is NaN. The raw header and converter confirm these layouts;
  chapter 95 retains exact code/scale vectors and original MoE qualification.
- **Memory.** Experts take 288.8 GB, Engram 202.8 GB and everything else
  18.7 GB. About 13 GB of weights are read per token.

The rest of the ladder comes from the support plan:

- R1-Distill-Qwen-1.5B: a dense Qwen2 model.
- V2-Lite: latent attention, 64 routed and 2 shared experts, 16B total and
  2.4B active.
- V3/R1: 671B.
- V3.2: adds sparse indexing.

## First rebuilt rung: R1 distill

[Chapter 88](../../book/ch088-execute-a-deepseek-r1-distill.md) now provides
`deepseek-r1-qwen2-cpu-wide-v1`: the original BF16
R1-Distill-Qwen-1.5B at `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`,
with complete file authentication, all 28 Qwen2 layers, its own tokenizer,
a bounded text-history recipe and greedy generation. The tokenizer’s BOS
151646 takes precedence over the config’s conflicting 151643. Reasoning
and final intervals stay separate.

The retained six-token “Hi” prompt matches an owned independent full-prefix
CPU reference on every logit and layer residual, and its greedy greeting
finishes with EOS. This is one numerical reference request, not a quality
corpus, upstream BF16 runtime parity, serving, GPU throughput or V2/V4
support. The [verification record](../../../docs/verification/psionic-ch56-2026-10-29.md)
binds the actual executed builds and later original-shaped slices.
Routine checks use small owned models and recorded arrays; they do not
repeat full original-model CPU execution. [Chapter 89](../../book/ch089-deepseeks-front-door.md) adds a bounded V4.1-style
typed recipe and chunk-safe DSML protocol parser, with a separately named
R1 tokenizer adapter. The separate V4.1 text adapter now qualifies the original
vocabulary, three-stage split, Unicode 16 properties and actual-token streams
on CPU; full recipe options and original V4.1 model execution remain separate.
Chapter 90 is the next execution rung.

[Chapter 91](../../book/ch091-routers-that-balance-themselves.md) supplies the
bounded CPU-wide V2/V3/V4.1 router equations, including grouped V3 selection,
unbiased combination weights, deterministic ties and complete comparison/margin
records. The original V2-Lite BF16 shards are downloaded and SHA-256 checked
outside the repository, with pinned metadata retained for chapter 90. Latent
attention and original full V2 execution remain to be implemented. The
[arc ledger](../../../docs/verification/deepseek-arc-progress.md) keeps every
remaining chapter, including 141, explicit.

## What the old work achieved

- **Oracle capture.** One run on eight rented B200s cost $36.85. It produced
  18,177 dumped tensors; a recapture produced 554,839 and showed same-mode
  repeatability was exact.
- **Loading.** All 96,085 tensors loaded and all 48 shard hashes matched;
  19 of 19 dequantization cases passed.
- **Kernels.** Per-kernel parity passed on several GPU generations, within
  stated summation bounds.
- **Metal.** A tail of layers on Metal matched CUDA bit for bit: 51 of 51
  greedy steps and 19 of 19 seeded steps.
- **Four stages on one machine.** About 30 tokens/s decode at 33.2 ms per
  token. Prefill ran about 120 tokens/s per serial stage. Peak memory was
  about 77 GB per GPU.
- **Across machines.** Four stages across machines ran at 29.7 tokens/s, of
  which links took 0.83–0.87 ms per token. Sending F32 residuals cost
  261 KB/token; BF16 would have halved that.
- **One GPU with an expert cache.** 24.3 tokens/s with a routing profile at
  an 89% hit rate. Layer-major prefill reached 541 tokens/s on a stage, 4.45
  times faster.
- **Packed KV.** FP8 window and FP4 compressed and index keys gave
  bit-identical logits.
- **Recovery.** Kill, freeze, fencing and machine-loss tests passed.

## What failed, and why it matters

- **Numerical parity never passed (gate G1).** The oracle's arithmetic
  depended on the GPUs it ran on and on its tensor-parallel layout. It
  rounded each rank's BF16 partial sums, its row reductions followed a layout
  that depends on batch shape, and its hardware exponential and FP8
  multiply-accumulate units rounded their own way. Emulating that got layer 0
  bit-exact. A one-ulp difference in the hyper-connection mix then flipped
  near-tie expert choices from layer 1 on, and the error grew with depth and
  context. The rules in chapter 17 follow from this: compare like modes only;
  compare distributions with frozen policies; measure on the device that ran;
  record near-tie regret for routers.
- **Policies were changed after the data was read.** One was frozen with
  defects. Its budgets, derived from short prompts, failed at long context.
  A router check measured an F64 stand-in instead of the GPU's values.
- **Evidence was weak in places.**
  - A command printed `passed: true` and exited 0 on a failed report.
  - Forged result lines passed a checker.
  - A missing profile defaulted to "qualified".
  - A rebuild ignored the architecture setting.
  - Launch never checked binary hashes, and one arithmetic flag was silently
    ignored.
  - A receipt overstated a prompt's token count.
- **Spend control failed.** A lost create reply left a billed machine
  untracked, a retry exceeded the spend cap, and billing counted queue time.
- **Resource limits were wrong.** Step buffers sized by context, not chunk,
  hit a codec limit. A parser re-decoded the whole answer every token, which
  was quadratic.
- **Shortcuts failed silently.** The first lossy 2–3-bit profile produced
  unusable text from its first token; the GPTQ rebuild of it worked (see
  below). DeepSeek's own draft layers made single-request decode slower
  (1.17 versus 3.95 tokens/s).

## One card, the way Maya does it

[Project Maya](https://github.com/mw00/project-maya) (`mw00/project-maya` at
`451f9cb6a2`, MIT; notes in `docs/research/deepseek/2026-10-21-project-maya.md`
before the reset) is a C++/CUDA engine that serves V4.1 Flash from one PC. On
2026-10-21/22 we ran Maya itself, then rebuilt its designs in the Rust stage
(issues #12462–#12471, `docs/psionic/v41-single-box.md`). Both ran on one
rented RTX PRO 6000 Blackwell (96 GB) in a spot `g4-standard-48` in
`asia-northeast1-b`, with 176 GiB of RAM, 48 threads and a 900 GB disk. None
of it ran on the RTX 4080.

- **Maya on that machine** (Maya-S, its 2–3-bit GGUF): 35.3 tokens/s decode,
  53.6 with drafting; prefill 214 tokens/s at 2K and 292 at 8K. 48% of the
  routed experts sat in VRAM; the rest ran on CPU threads from the page
  cache.
- **Our stage, exact weights:** a VRAM cache of 30% of the experts, the rest
  read from the mapped shards, Engram rows read from the shards per token.
  24.3 tokens/s with a routing profile (89% hits); prefill 83 tokens/s at 2K
  after the layer-major work. With every expert a hit a token takes about
  33 ms, so exact weights can't pass about 30 tokens/s on this card.
- **Our stage, `consumer-q`:** experts requantized to about 2.6 bits a weight
  (178 GB) by importance-weighted GPTQ from 16 calibration streams. 24.5
  tokens/s; against the reference, 91% top-1 agreement and mean KL 0.117
  (exact weights: 98.8% and 0.011); 5 of 6 G2 answers, as the reference.
  Two Pylons served it to Foreman for real coding work on 2026-10-22, as a
  lossy, unqualified profile.
- **Maya's prompt skip is exact within a bound:** layers 21–39 read earlier
  tokens only through layer 20's compressed state and their own 128-token
  window, so only the last 19 × 127 + 1 = 2,414 prompt tokens need them.

On a 16 GB card such as the 4080, the native model doesn't fit: 289 GB of
routed experts and 203 GB of Engram need that much RAM beside the card, and
with experts in host memory one layer took about 7 ms against 0.8 ms on the
RTX PRO 6000. The 178 GB quant fits only beside about 192 GB of RAM, or
reads its misses from disk. Chapter 101 measures that card as its own
device class, or refuses it.

## Efficiency techniques to rebuild in Coax

| Technique | Source | Chapter |
| --- | --- | --- |
| Expert cache with decayed-frequency heat, routing-profile seeding, host lane for misses, next-layer gate prefetch | Project Maya (MIT, ideas reimplemented); old single-box work | 96 |
| Layer-major chunked prefill, then grouped block-scaled products | Maya; old W17 work | 97 |
| FP8/FP4 packed KV where the reference already rounds | Maya; NVIDIA FLARE's compact records (528/288/68 bytes per entry) | 98 |
| One recorded device sequence per decode step; device-side routing ids and sampling; host one step ahead | Old CUDA-graph stages; DeepSeek's asynchronous scheduler (after SGLang and NanoFlow) | 99 |
| Engram served from mapped files or disk by row | FLARE's direct-I/O Engram; old host-mapped gather (3.2 µs) | 94 |
| Low-bit routed experts by importance-weighted GPTQ, as a separate unqualified profile; exact prompt skip of layers 21–39; per-machine calibration | Maya; old #12465, #12470 | 101 |
| Fixed then variable-length draft verification from a confidence head and a cost curve | DeepSeek's DSpark (+6% at its batch sizes) | 102 |
| Prefix cache of 128-token pages via content-hashed chains, storage independent of compute, per-traffic retention | DeepSeek 3FS cache (96% hit rate on 77K-token average inputs) | 174 |
| Prefill cost model, length buckets, pull scheduling; decode balancing on requests plus cache length | DeepSeek's load balancers | 175 |
| Small prefill groups, large decode groups, separate vision role; scale on unserved tokens and requests in flight | DeepSeek's serving layout (prefill:decode near 1:1) | 180 |
| Expert parallelism only inside a fast domain; data-parallel attention; redundant experts rebalanced from a load window | DeepSeek; busiest/mean 1.03–1.09 reported | 181 |
| Special tokens by boundary, chunk-safe streaming parser | DeepSeek's recipe | 89 |

DeepSeek reported 60K uncached prefill tokens/s and 14K decode tokens/s per
card, with users seeing 230 tokens/s. These show what batching at scale is
worth. They are not targets for a first single-request implementation.

## What we do not adopt

- **DeepSeek's code and libraries as dependencies.** That covers its engine
  (DeepInfer), kernels (FlashMLA, DeepGEMM, TileLang) and communication
  library (DeepEP). They are references only.
- **Bounded sliding-window replay as exact.** DeepSeek's own description
  makes it approximate.
- **The compressed-scale CSF checkpoint.** Its licence forbids reuploading.
- **DFlash2.** Its licence (CC BY-NC-ND) rules it out.
- **`DeepSeek-V3.2` in production or post-training.** Psionic standardizes strictly on **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`08c8657f02291e11b6f6b63e0e16014f8e748518`).

## Official MIT License Resolution (`08c8657f`)

At the October 2026 reset, the redistribution license of V4.1 Flash was still marked as an open owner question. Upstream **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** at commit `08c8657f02291e11b6f6b63e0e16014f8e748518` resolves this unconditionally: both the repository (`README.md` `license: mit`, root `LICENSE`) and all 48 `.safetensors` model weight shards are released under the **MIT License**. This clears `DeepSeek-V4.1-Flash-1017` for:
1. Direct zero-Python Cloud TPU Pylon serving (`psionic-deepseek-tpu-serve`) and single-workstation Metal 4 / CUDA execution (`psionic-deepseek-serve`), and
2. Clean-room trajectory generation and sparse top-128 logit distillation into Apache-2.0 `OpenAgents-Qwen4-35B-A3B` ([`../post-training/desktop-coding-agent-plan.md`](../post-training/desktop-coding-agent-plan.md), [#1186](https://github.com/OpenAgentsInc/psionic/issues/1186), [#1181](https://github.com/OpenAgentsInc/psionic/issues/1181), [#1183](https://github.com/OpenAgentsInc/psionic/issues/1183)) under Google Cloud Service Specific Terms §17.a/b's open-model carve-out.

## Native Execution Roadmap: Cloud TPU (`DS1`–`DS4`), Metal 4, & CUDA (`DS5`) ([#1192](https://github.com/OpenAgentsInc/psionic/issues/1192))

### Why Psionic Native Coax → StableHLO → `libtpu.so` Beats Stock Python Engines

Upstream `DeepSeek-V4.1-Flash-1017/inference/` (`model.py` + `kernel.py`) relies on SM100 Blackwell CUDA / TileLang custom kernels (`fp4_gemm`, `fp8_gemm`, `act_quant`, `fp4_act_quant`, `hc_split_sinkhorn`, `sparse_attn` / `FlashMLA` / `DeepGEMM`) and leaves the 3-layer `DSpark` (`mtp.0..2`) speculative decoding loop uncalled (`forward_spec`), so stock `vLLM-TPU` cannot execute `deepseek_v41` out of the box.

Meanwhile, `OpenAgentsInc/psionic` already owns **59 `.coax` files (`41` `#authority` zero-survivor modules)** in [`psionic/lib/deepseek/`](../../lib/deepseek/) pinning every V4.1 equation and tensor header (`flash-manifest.coax`, `front-v41-token.coax`, `front-recipe.coax`, `front-stream.coax`, `engram-hash.coax`, `engram-rows.coax`, `hyper.coax`, `mla.coax`, `cache.coax`, `sparse-*.coax`, `router.coax`, `expert.coax`, `hot-*.coax`, `prefill-*.coax`, `flash-split.coax`) alongside our production zero-Python Cloud TPU stack ([`tpu.md`](tpu.md): `psionic/lib/tpu/{types,admit,stablehlo,ergo-graph,ergo-ep,beacon}.coax` + `psionic/platform/tpu-host.c`, [#1163](https://github.com/OpenAgentsInc/psionic/issues/1163)).

### Zero-HBM Host-RAM `mmap` Engram Breakthrough (`510.3 GB` → `~307.5 GB` TPU HBM)

Exact byte accounting from `#authority` [`flash-manifest.coax`](../../lib/deepseek/flash-manifest.coax) (`dv_bytes` over `48` shards, `96,085` tensors, `510,286,023,000` B = `510.29 GB` / `475.24 GiB`):
- **40 × 384 Routed Experts (`FP4 E2M1` + per-32 `UE8M0`):** `288,777,830,400` B (`288.78 GB` / `268.95 GiB`)
- **Layers `[1, 14]` 4-Gram Engram Tables (`shards 00047 & 00048`, `[384006168, 256]` & `[384016682, 256]` `FP8` + per-32 `UE8M0`):** `202,758,032,400` B (**`202.76 GB` / `188.83 GiB` — 39.7% of checkpoint**)
- **40 × 1 Shared Experts (`FP8` + `32×32` `UE8M0`):** `1,416,960,000` B (`1.42 GB` / `1.32 GiB`)
- **40-Layer Dense MLA / Compressors / Indexers / `F32` HC / Engram `wkv`:** `5,782,123,968` B (`5.78 GB` / `5.39 GiB`)
- **Embed + Final Norm + Untied LM Head (`[129280, 5120]` `BF16`):** `2,647,664,640` B (`2.65 GB` / `2.47 GiB`)
- **3-Layer `DSpark` Drafter (`mtp.0..2`, `128` `FP4` experts `top_k=3`, `Markov-256`):** `7,932,874,632` B (`7.93 GB` / `7.39 GiB`)
- **32-Layer Vision ViT + Aligner (`BF16`):** `970,536,960` B (`0.97 GB` / `0.90 GiB`)

Because `engram_layer_ids = [1, 14]` hashes **only input token IDs** (`129,280 -> 99,092` compressed classes via `engram-hash.coax`, zero hidden-state dependency), keeping shards `00047` and `00048` in **CPU host RAM `mmap`** on TPU host VMs (analogous to `Qwen4`'s host-`mmap` `20.48B` `blk.1` PLE table) gathers `(4 - 1) × 8 = 24` rows (`3` n-gram orders × `[B, 8, 256]` = `12.7 KB` raw / `24.6 KB` BF16 per token in `< 5 µs`) on CPU and **slashes Cloud TPU HBM from `510.29 GB` down to `306.56 GB` (`285.50 GiB`)** (`307.53 GB` / `286.41 GiB` including Vision):

| Cloud TPU Slice | Hosts / PJRT Devices | Slice HBM (`90%` Admit Limit/Dev) | Sharding (`TP_attn × EP_moe`) | Per-Device Weights (`40L` + `DSpark` + VL) | Per-Device KV + Scratch Headroom | Est. Spot / Flex Rate (`openagentsgemini`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Single-Host `v5p-8` Spot** | `1` host / `4` MegaCores (`95 GiB`/dev) | `380 GiB` (`85.50 GiB`/dev) | `TP=4 × EP=4` | `~71.60 GiB/dev` | `~13.90 GiB/dev` (`~55 GiB` slice) | **`~$8.00/hr` Spot** |
| **Trillium `v6e-16` Spot** | `2` hosts / `16` chips (`32 GiB`/dev) | `512 GiB` (`28.80 GiB`/dev) | `TP=8 × EP=16` | `~18.57 GiB/dev` | `~10.23 GiB/dev` (`~163 GiB` slice) | **`~$8.80/hr` Spot** |
| **Trillium `v6e-32` Spot** | `4` hosts / `32` chips (`32 GiB`/dev) | `1,024 GiB` (`28.80 GiB`/dev) | `TP=8 × EP=32` | `~9.96 GiB/dev` | `~18.84 GiB/dev` (`~600 GiB` slice) | **`~$17.60/hr` Spot** |
| **`v5p-16` Spot** | `2` hosts / `8` MegaCores (`95 GiB`/dev) | `760 GiB` (`85.50 GiB`/dev) | `TP=8 × EP=8` | `~35.80 GiB/dev` | `~49.70 GiB/dev` (`~397 GiB` slice) | **`~$16.00/hr` Spot** |
| **Single-Host `v7x-4` Ironwood** | `1` host / `8` PJRT devs (`96 GiB`/dev) | `768 GiB` (`86.40 GiB`/dev) | `TP=8 × EP=8` | `~35.80 GiB/dev` | `~50.60 GiB/dev` (`~404 GiB` slice) | DWS Flex Start (`us-central1-c`) |

### Tracked GitHub Issue Tree (`OpenAgentsInc/psionic`)

- **[#1192](https://github.com/OpenAgentsInc/psionic/issues/1192) — `[DeepSeek-V4.1] Master Roadmap`:** Full native `deepseek-ai/DeepSeek-V4.1-Flash-1017` support across Cloud TPU, Apple Silicon Metal 4, & NVIDIA CUDA (cross-linked with [#1186](https://github.com/OpenAgentsInc/psionic/issues/1186), [#1181](https://github.com/OpenAgentsInc/psionic/issues/1181), [#1183](https://github.com/OpenAgentsInc/psionic/issues/1183), and [#1163](https://github.com/OpenAgentsInc/psionic/issues/1163)).
  - **[#1187 (`DS1`)](https://github.com/OpenAgentsInc/psionic/issues/1187):** Exact `129,280` BPE + `encoding.py` prompt formatter, numeric `reasoning_effort` (`1..100`, `"low"=50`, `"high"=75`, `"max"=100`, chat `</think>`), `namespace::name` tools, `drop_thinking` rules, mid-conversation `<｜System｜>`, & streaming `<｜DSML｜ calls>` OpenAI tool-call server adapter.
  - **[#1188 (`DS2`)](https://github.com/OpenAgentsInc/psionic/issues/1188):** `#authority` TPU/host-RAM admission planner (`TP_attn × EP_moe`, `90%` HBM + host RAM) + zero-Python streaming 48-shard `.safetensors` PJRT loader (`FP8`/`FP4` `UE8M0`, `wo_a` BF16 block-dequant, compiled-layout upload, & zero-HBM host-`mmap` shards `00047`/`00048` layers `[1, 14]` 4-gram Engram gather).
  - **[#1189 (`DS3`)](https://github.com/OpenAgentsInc/psionic/issues/1189):** Whole-program Coax → StableHLO Cloud TPU 40-layer engine (`4`-stream Sinkhorn-20 HC with 1-subblock delayed `pre_mix` carry, host-gathered Engram signed-sqrt gate, MLA + `attn_sink` + shared compressed KV `[2, 8, 14, 20]` + 2-level FP4 sparse indexer with layer-20 `2,048 × 8` candidate blocks, & `384`-expert top-6 `sqrtsoftplus` FP4 VMEM/VPU-unpacked MoE).
  - **[#1190 (`DS4`)](https://github.com/OpenAgentsInc/psionic/issues/1190):** Native 3-layer `DSpark` MoE (`mtp.0..2`, `block_size=5`, `noise_token_id=128799`, taps `[37, 38, 39]`, `128`-expert top-3, `Markov-256`, confidence-gated adaptive truncation) multicycle + `psionic-deepseek-tpu-serve` OpenAI SSE, 4-slot LRU prefix cache, `--capture-jsonl` `ATIF` traces, `--dump-top-logprobs 128` (`768 B/tok` teacher distillation), & Pylon `beacon.coax` spend-guard.
  - **[#1191 (`DS5`)](https://github.com/OpenAgentsInc/psionic/issues/1191):** Native Apple Silicon Metal 4 & NVIDIA `.ptxb` CUDA `Maya-S` (`IQ2_XS`/`IQ3_XXS` importance-weighted GPTQ experts + `Q8_0`/`FP8` trunk + `QzCard` receipt + host-`mmap` Engram + Ch 96 `hot-cache.coax` VRAM expert residency + exact layers `21–39` `S > 2,414` prompt skip) single-workstation runtime (`psionic-deepseek-serve`).
