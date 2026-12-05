# Qwen 4 (`qwen4exp`) Target Survey & Runtime Status

Architecture, `#authority` Coax specifications, GPU/host memory separation, local Metal 4 & CUDA inference runtimes, and Cloud TPU post-training links for **Qwen 4 (`general.architecture == "qwen4exp"`, `Qwen4-35B-A3B`)** in **Psionic**.

---

## 1. Architecture Summary (`Qwen4-35B-A3B`)

`Qwen4-35B-A3B` (**Apache-2.0**, released 2026-12-04; [announcement](https://huggingface.co/blog/qwen4)) combines a `40`-layer, `1,048,576`-context (`1M`) hybrid linear/sparse-attention Mixture-of-Experts trunk (`~35.05B` text trunk parameters / `~3.8B` active multimodal accounting, `~3.3B` text trunk active/token) with a `20.48B` Layer-1 Per-Layer Embedding (`PLE`) n-gram lookup table, a `blk.40` NextN Multi-Token Prediction (`MTP`) head, and a 3D `M-RoPE` image/video vision encoder (`mmproj`). Upstream publishes `Qwen/Qwen4-35B-A3B` (BF16), `Qwen/Qwen4-35B-A3B-FP8` (FP8), `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, `Q6_K`, `Q8_0`), and Unsloth `UD-IQ2_XS`:

- **Core dimensions ([`psionic/lib/qwen4/types.coax`](../../lib/qwen4/types.coax)):** `n_layer = 40`, `n_embd = 2048`, `n_vocab = 248,320`, `context_length = 1,048,576`.
- **4-Stream Low-Rank Gated Hyper-Connections ([`hc.coax`](../../lib/qwen4/hc.coax)):** `hc_count = 4` residual streams (`hc_dim = 8192`), `hc_lowrank = 256`, per-stream RMSNorm, and sigmoid stream-injection gates before every attention/SSM and MoE sub-block.
- **3:1 Hybrid Sequence Mixer (`30` Gated DeltaNet + `10` QSA Full-Attention Layers):**
  - **Recurrent layers (`i % 4 != 3`, [`deltanet.coax`](../../lib/qwen4/deltanet.coax)):** `4`-tap causal `conv1d` (`8192` channels), L2-normalized Q/K (`16` K-heads, `32` V-heads, `head_dim = 128`, `ssm_dt_rank = 32`), and sigmoid-gated output RMSNorm (`FP32` recurrent state).
  - **QSA layers (`i % 4 == 3`, [`attention.coax`](../../lib/qwen4/attention.coax), [`qsa.coax`](../../lib/qwen4/qsa.coax)):** `16` Q heads (`[q | gate]` interleaved with sigmoid output gate), `2` KV heads, `head_dim = 256`, per-head Q/K RMSNorm, `64`-dim split-half interleaved 3D `IMRoPE` (`sections = [11, 11, 10]`, `theta = 1e7`), and a `4`-head MQA `4`-token `kpool` lightning indexer (`top_k = 2048` budget → `<= 2,051` selected KV cells even at `1M` context; exact `100%` dense causal coverage when `seq_len <= 2048`).
- **256-Expert + Sigmoid-Gated Shared SwiGLU MoE ([`moe.coax`](../../lib/qwen4/moe.coax)):** `256` routed experts (`top_k = 8`, `n_ff_exp = 512`) plus `1` sigmoid-gated shared expert (`n_ff_shexp = 512`).
- **Layer-1 (`blk.1`) 20.48B Per-Layer Embedding ([`ple.coax`](../../lib/qwen4/ple.coax)):** `per_layer_token_embd.weight [128, 160003584]` (`14.08 GB` in `Q5_0`, `11.52 GB` in `IQ4_NL`, `40.96 GB` in `BF16`) indexed by `3`-gram rolling hashes across `16` heads (`8` heads/ngram), gated by signed-sqrt, and mixed through a `4`-tap `3`-dilated causal `conv1d`. Kept **strictly host-lazy `mmap`'d (`0 MB` GPU VRAM)** during local inference so `16–32 GB` GPUs and Macs admit `Qwen4-35B-A3B` cleanly.
- **NextN Multi-Token Prediction (`blk.40.nextn.*`, [`mtp.coax`](../../lib/qwen4/mtp.coax)):** Self-speculative `QSA + 256-expert MoE` draft block (`574.7 MB` in `Q4_K_M`) with lossless greedy/rejection verification and `#authority` 5-subsystem rollback (QSA KV, `kpool` indexer, `30` FP32 GDN states + conv, `blk.1` PLE dilated conv, and MTP KV/`h_nextn`).
- **Chat, `<think>` Effort & XML Tool Protocol ([`chat-encode.coax`](../../lib/qwen4/chat-encode.coax), [`tool-parse.coax`](../../lib/qwen4/tool-parse.coax)):** Exact `248,320` BPE tokenizer, segment-isolated special-token admission (`allow_special`), reasoning effort modes (`off`, `low`, `high`, `xhigh` — **defaults to `high` when unspecified**), and streaming `<think>` + XML `<tool_call>` JSON-Schema parser.
- **Multimodal Image & Video Vision ([`vision.coax`](../../lib/qwen4/vision.coax)):** `mmproj-Qwen4-35B-A3B-BF16.gguf` (`902.8 MB`), `factor = 32` (`16×16` patches + `2×2` spatial merge) smart resize, `2 FPS` consecutive frame-pair video attention, 3D `IMRoPE` coordinate planner, and `248056` (`<|image_pad|>`) PLE hash stand-in.
- **Prefix-cache advantage over generic GPU engines:** External KV-only cache layers (such as `LMCache` in upstream vLLM deployments) must be disabled on `Qwen4-35B-A3B` because they cannot snapshot its `30` Gated DeltaNet + `blk.1` PLE dilated-conv states; Psionic's `qwen4_prefix_save` / `qwen4_prefix_restore` snapshots all **5 stateful subsystems** atomically.

---

## 2. Shipped Runtime Matrix

| Surface | Files | Verified Status |
| --- | --- | --- |
| **`#authority` Spec & Reference** | [`psionic/lib/qwen4/*.coax`](../../lib/qwen4/) | `0` surviving mutants across admission, HC, PLE, GDN, QSA, attention, MoE, MTP rollback, vision, chat encoder, and XML tool parser (`#1164`–`#1171`). |
| **Apple Silicon Metal 4** | [`kernels.coax`](../../lib/qwen4/kernels.coax), [`qwen4-metal.c`](../../platform/qwen4-metal.c), [`qwen4-build.sh`](../../platform/qwen4-build.sh) | `20` GGML quant formats, zero-VRAM PLE `mmap`, `52.4 tok/s` (`T=1`) and **`65.5–66.2 tok/s`** (`MTP K=2..4`, `100%` greedy parity), `21.96×` prefix-cache TTFT speedup. |
| **NVIDIA CUDA (Linux & Windows)** | [`kernels-cuda.coax`](../../lib/qwen4/kernels-cuda.coax), [`qwen4-cuda.c`](../../platform/qwen4-cuda.c), [`qwen4-cuda-build.sh`](../../platform/qwen4-cuda-build.sh) | Precompiled multi-arch `.ptxb` (`sm_75..sm_120`, zero NVRTC required), `0-MB-VRAM` async pinned PLE gather, **`51.8 tok/s`** (`MTP K=2`) in `14.7 GiB` VRAM on RTX 4080 (`UD-IQ2_XS`, `32K` ctx) and GCP L4 (`24 GB`). |
| **HTTP/SSE Server & CLI** | [`qwen4-serve.c`](../../platform/qwen4-serve.c), [`qwen4-cli.c`](../../platform/qwen4-cli.c) | `/v1/chat/completions`, `/v1/responses`, `/health`, `/v1/models`, RFC-8895 `: oa-status` prefill SSE, 5-subsystem prefix cache, `--mmproj` vision, macOS/Linux/Windows x64 builds. |

---

## 3. Cloud TPU Post-Training Roadmap

Qwen 4 is the inaugural target for Psionic's Cloud TPU post-training stack (`StableHLO` + Mosaic TPU via `libtpu.so` PJRT C API):
- **[Qwen4-35B-A3B 3×–8× Performance Master Plan](qwen4-performance-master-plan.md)** — Metal 4 / CUDA kernel bottleneck anatomy, Rank-1 GDN lazy fold, and speculative MoE stopping theory (`#1178`).
- **[Post-Training Overview & Repository Layout](../post-training/README.md)**
- **[Complete Field Guide to Modern Post-Training](../post-training/guide.md)**
- **[Agentic Harnesses, Sandboxes, Capture Proxies & Async RL at Scale](../post-training/agentic-harnesses-and-scale.md)**
- **[Post-Training Qwen 4 (`qwen4exp`) on Cloud TPUs](../post-training/tpu-qwen4.md)** — `FSDP × EP` sharding, `v6e`/`v5p`/`v7x` HBM budgets, `MoE-LoRA` vs. full-trunk vs. sparse-PLE regimes, `GSPO` + MoE Routing Replay RLVR, `blk.40` MTP realignment, and GGUF v3 round-trip export.
- **[OpenAgents Desktop Coding Agent Plan (`OpenCode` + `psionic-qwen4-serve`)](../post-training/desktop-coding-agent-plan.md)** — Phase 0 `qwen4-serve` upgrades, Terminal-Bench 2.0 benchmarking, Apache-2.0 data factory, and 3-specialist `MOPD` consolidation.
