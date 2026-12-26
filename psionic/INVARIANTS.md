# Invariants — psionic/INVARIANTS.md

> Scope: Psionic ML, tensors, kernels, models, serving, Pylon, robotics, ASR (95 invariants). Indexed from root [INVARIANTS.md](../INVARIANTS.md).

## Zero-SGD Coupled MoE OBS + Programmable Neuron Algebra & Recovery-DAgger carver (`carve-algebra.coax` + `psionic-qwen4-carve`) enforces Ch. 247 blindness, prompt+response 6-gram disjointness, and domain-matched `G_pull` (`psionic#1311`)

`psionic/lib/qwen4/carve-algebra.coax` (`#authority`, `#export_c`, 0 surviving mutants) and `psionic/platform/qwen4-carve.c` (`psionic-qwen4-carve`) carve `~2.37 GB` `Q4C1` (`12.5%` `6B`) coding specialists and `<= 6s` `0.5%` `Micro-Jev` feasibility probes directly from promoted `PQ4A` GGUF weights without SGD:
1. **Fail-closed anti-LARP & structural admission (`q4_carve_admit_spec`):** Unconditionally rejects `density_gu != 1.0`, `density_dn != 1.0`, `ple_enabled == false`, `dn_out_compressed == true`, `blind_svd_used == true`, `gpull_is_philosophy == true`, `scale_comp == true` on `<= 1%` cuts, any Ch. 247 holdout/confirm/vault identifier (`tb2_vault10_holdout`, `tb41_confirm`, `tb41_vault`), or any 6-word content n-gram overlap across **both** donor prompts and teacher response bodies against held-out eval suites.
2. **Reusable `32,768`-token INT8-g64 vault + Coupled OBS + Additive Recovery-DAgger (`H_vault + 0.5 H_rec`):** `--build-vault` caches `1-Chol-Rev` upper-Cholesky $U_x$ (`damp_x = 0.05`) in `Q4VH`; `--mode carve` computes 1-pass 4-law (`loudness`, `l2`, domain-matched 4-stream HC `pullback`, depth-ramped `decision`) per-layer L1-normalized Neuron Algebra (`base + lang_A + lang_B - slop`), solves closed-form Coupled OBS + Recovery-DAgger `W_down` ridge refit ($\alpha = 5.0$ base / $10.0$ donor), and emits `SHA256SUMS`-verified `Q4C1` shards with zero stray files.
3. **`<= 6s` `probe_0p5` separability gate & balanced-donor bias calibration:** `--mode probe_0p5` runs stratified 2-fold out-of-fold `0.5%` `adaptive_pow` (`floor=0`, `scale_comp=false`) probing and `q4_carve_calibrate_binary_probe` (`donor_bias = mean(logits)`) to screen System-1 tasks before TPU training.

Check: `./coax/bin/coax test psionic/lib/qwen4/carve-algebra.coax --pkg coax=coax/lib`, `./coax/bin/coax mutate psionic/lib/qwen4/carve-algebra.coax --changed origin/main --pkg coax=coax/lib` (0 surviving mutants), `./psionic/platform/qwen4-build.sh`, and `psionic-qwen4-carve --self-test`.

## `Q4C1` ragged-width sparse MoE cartridge ABI (`safetensors-bridge.coax` + `moe.coax`) enforces 16-channel tiling, non-destructive `shared_down_delta` hot-swap, and zero-sync `dropped_route_mass` telemetry (`psionic#1310`)

`psionic/lib/qwen4/{safetensors-bridge,moe}.coax` (`#authority`, `#export_c`, 0 surviving mutants), `psionic/lib/qwen4/{kernels,kernels-cuda}.coax`, `proto/psionic/q4c1-cartridge-v1.json`, and `psionic/platform/qwen4-{cartridge.h,engine.h,metal.c,cuda.c,serve.c,cli.c}` define and serve `openagents.psionic.q4c1-cartridge.v1` ragged sparse MoE cartridges on Qwen4-35B-A3B (`PQ4A`):
1. **16-channel CSR tiling & fail-closed manifest admission:** Every expert width `widths[l][e] in [0, 512]` is padded to a multiple of `16` channels (`pad_ratio <= 1.08x` on `12.5%` `6B` cuts shrinking `~4.88 GB -> ~2.38 GB`, `<= 1.25x` on `0.5%` diagnostic probes) with `100%` dense surviving rows (`density_gu == density_dn == 1.0`, zero unstructured-zero 4-bit blocks), `ple_enabled == true`, domain-matched `gpull_domain` (`"philosophy"` unconditionally refused), SHA-256-verified `cartridge_manifest.json` + `cartridge.q4c1` against `SHA256SUMS`, and exact `parent_gguf_sha256` match against the loaded parent GGUF header before GPU upload.
2. **Single-dispatch ragged Metal 4 & CUDA execution + zero-FLOP `dropped_route_mass`:** `q4k_q4c1_moe_{router,up_gate,down_slot}` (Metal 4) and `q4_q4c1_moe_{router,up_gate,down_accum}` (CUDA `.ptxb`, `0` register spills) route top-8 experts without live-channel fallback (`widths[l][e] == 0` stays `0`, zero dummy-row fan-out on `M=1..32`, zero host-device syncs during prefill/decode), recording `dropped_route_mass = 1 - (sum_{live in top8} w_k / sum_{all in top8} w_k)` on-device and exposing `{prefill_mean, prefill_p95, early_think_mean, max_layer}`, token-ID-authenticated `token_id_closed_think` (`248069`), and `q4_repeat_ngram_loop_detect` (`stop_reason: "repeat_loop"`) in `psionic_telemetry`.
3. **Non-destructive `< 1s` hot-swap (`POST /v1/qwen4/cartridge/mount`):** Base `blk.{l}.ffn_down_shexp` remains immutable in RAM/VRAM; optional `shared_down_delta` (`[40, 2048, 512]` FP16) fuses into a transient side-buffer per mount so swapping `cart_A -> cart_B -> cart_A` reuses the single contiguous GPU cartridge slab (`d_q4c1_slab` / `q4c1_slab_buf`) in `< 1.0 s` without reloading the 40-layer backbone or PLE mmap and restores bit-exact `cart_A` logits.

Check: `./coax/bin/coax test psionic/lib/qwen4/{safetensors-bridge,moe,kernels,kernels-cuda}.coax --pkg coax=coax/lib`, `./coax/bin/coax mutate psionic/lib/qwen4/{safetensors-bridge,moe}.coax --changed origin/main --pkg coax=coax/lib` (0 surviving mutants), `psionic/platform/qwen4-build.sh`, and `PTX_BUNDLE=1 psionic/platform/qwen4-cuda-build.sh`.

## Dragoon-300M (`dragoon-dq8.coax` + `psionic-dragoon-serve`) enforces fail-closed `DQ8V0001` admission, MatFormer `{1408, 2816}` half-FFN slicing, and anti-hallucination verbatim error grounding

`psionic/lib/dragoon-dq8.coax` (`#authority`, `#export_c`, 0 surviving non-equivalent mutants) coupled with `psionic/platform/dragoon-{coax.coax,model.h,prompt.h,serve.c,build.sh}` implements the zero-Python CPU-only (`AVX-VNNI`/`AVX2` + OpenMP on Linux x86_64, `NEON +dotprod` + GCD on Apple Silicon) Micro-Dragoon server on loopback port `:8095`:
1. **Fail-closed `DQ8V0001` admission & SHA-256 verification:** `dq8_validate_header` and `dq8_validate_tensor_span` reject malformed headers, out-of-range `rms_eps`, non-zero reserved bytes, misaligned `f32`/`scales_off` offsets, and out-of-bounds tensor spans before `mmap` dereference; `dq8_sha256_bytes` verifies the full `.dq8` digest against its companion `.manifest.json`.
2. **MatFormer `{1408, 2816}` zero-copy elasticity & `< 350 MB` active RSS:** `dq8_admit_ffn_width` accepts only `{1408, 2816}` (with fallback on `0`), and transposed `.dq8t` caches split `w_d` into contiguous `[1024, 1408]` lo/hi halves so `ffnWidth=1408` achieves `~1.4–1.5×` decode speedup (`>= 150 tok/s` CPU AVX-VNNI) while evicting inactive model pages via `madvise(MADV_DONTNEED)` to keep active RSS `< 350 MB` and `0` VRAM contention with `:8093`.
3. **Anti-hallucination verbatim error grounding:** `/v1/dragoon/compact` strips any neural-generated line inside `VERBATIM_ERRORS:`/`VERIFIED:` that is not grounded verbatim in raw `toolOutput` (`hallucinatedDropped`) and deterministically preserves every critical tail error line.

Check: `./coax/bin/coax test psionic/lib/dragoon-dq8.coax --library`, `./coax/bin/coax test psionic/platform/dragoon-coax.coax --pkg coax=coax/lib --library`, `./coax/bin/coax mutate psionic/lib/dragoon-dq8.coax --library --jobs 4` (0 surviving mutants), `./psionic/platform/dragoon-build.sh`, and `psionic-dragoon-serve --self-test`.

## NVIDIA Nemotron 3.5 Decision 8B (`nemotron-decision.coax` + `psionic-decision-serve`) enforces pinned checkpoints, exact packed bidirectional isolation, and Metal/CPU parity

`psionic/lib/nemotron-decision.coax` (`#authority`, `#export_c`, 0 surviving mutants), `psionic/lib/nemotron-decision-cpu.coax`, and `psionic/platform/decision-{serve.c,metal.metal,metal-host.m,cuda-kernels.h,build.sh}` implement native `/v1/systemone` and `/v1/decisions` serving for `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` and `NVFP4`:
1. **Pinned artifacts & Tekken labels:** `nd_target` pins both immutable revisions (`23d5cfcfa6df559b92b1d4be81c7d980055f829e` BF16 4-shard / 309 tensors / 16,979,143,792 B and `ef1a265d1bb1cf78685ef48cf249a9e3e0b28535` NVFP4 1-shard / 7,090,089,840 B), and `ND_LABEL_IDS` pins all 256 unique single-token Tekken IDs (`1065..60305`) for `choice`/`score` (`2..256` options) and `noul` (`["A","B"]` -> `["false","true"]`).
2. **Exact Ministral 3 bidirectional & packed math:** YaRN RoPE (`theta=5e6`, `factor=16`, `orig=16384`, `beta_fast=32`, `beta_slow=1`) uses HuggingFace split-half rotation (`nd_rotate_half`) plus Llama 4 query scaling (`1 + 0.1 ln(1 + floor(pos/16384))`). Under `state_sees_no_questions`, each question restarts `position_ids` at `state_len` and attends strictly to `state U own_question` (zero cross-question leakage).
3. **Sparse readout & GPU parity:** `lm_head` projects only at readout rows (`<SPECIAL_100>`) over active candidate token IDs, and `psionic-decision-serve` matches CPU binary64-accumulated probabilities within `< 1e-4` on Apple Silicon Metal across both `state_sees_own_question` and `state_sees_no_questions` modes.

Check: `./coax/bin/coax test psionic/lib/nemotron-decision.coax --library`, `./coax/bin/coax test psionic/lib/nemotron-decision-cpu.coax --library`, `./coax/bin/coax mutate psionic/lib/nemotron-decision.coax --library` (0 surviving mutants), `psionic/platform/decision-build.sh /tmp/psionic-decision-build`, and `python3 psionic/tests/check_nemotron_decision.py /tmp/psionic-decision-build/psionic-decision-serve`.

## Qwen4 / PQ4A in-decoder harness (`decoder-harness.coax`) enforces zero-extra-pass Tier-1/2/3 control, bit-exact 5-subsystem GDN rollback, and strictly passive `OFF` parity

`psionic/lib/qwen4/decoder-harness.coax` (`#authority`, zero-alloc, `#export_c`, zero surviving non-equivalent mutants) coupled with `psionic/platform/qwen4-{engine.h,metal.c,serve.c}` governs live per-request in-decoder steering for Qwen4-35B-A3B / PQ4A:
1. **Strictly passive `OFF` parity:** Under `decoder_harness: "off"` (default when omitted), `q4_dh_plan_step` returns unmodified `base_temp`/`base_min_p`, zero `close_bias`, `mask_indent = false`, `should_save_ckpt = false`, and `qwen4-serve.c` omits `"psionic_harness"` while preserving bit-exact stock decoding.
2. **Tier-1 zero-sync logit shaping:** `qwen4_peek_step_signals` reads `(margin_12, entropy, p_close)` from unified-memory `topk64` + `logits_buf[</think>]` with zero extra forward passes; `qwen4_sample` applies log-space `min_p`, fence-aware unfenced `<think>` indentation capping (`>= 24` spaces, auto-disabled inside ```` ``` ```` fences), ambiguity-gated temperature (preserving greedy `temp == 0`), and convergence-gated `</think>` close bias (strictly suspended while active tool turns are in progress).
3. **Tier-2 streaming loop detection & Tier-3 transactional 5-subsystem rollback:** `q4_dh_observe_token` detects exact verbatim cycles (period `4..48`, `3×` consecutive via 64-bit rolling prefix hash + exact token check) and stagnation 24-grams (`trailing 8-gram novelty <= 0.38`, optionally fused with sampled GDN `32:128` oscillation `>= 0.85`). On rollback inside `<think>`, `qwen4_harness_ckpt_restore` restores all 5 stateful subsystems (30 GDN `gdn_ssm`/`gdn_conv`, 10 QSA tail rings, blk.1 PLE conv, MTP/DFlash2 ring, and logits/topk64) from host RAM at zero extra GPU VRAM, erases the looping suffix, registers up to 16 failed continuation tokens under a decaying `-2.0 → 0.0` (64-step) negative logit bias, and injects a terse recovery cue via `forced_q`.

Check: `./coax/bin/coax test psionic/lib/qwen4/decoder-harness.coax --pkg coax=coax/lib`, `./coax/bin/coax mutate psionic/lib/qwen4/decoder-harness.coax --changed origin/main --pkg coax=coax/lib` (0 surviving mutants), and `psionic/platform/qwen4-build.sh`.

## Signed per-tensor GGUF & Safetensors manifests (`psionic-tensor-manifest-v1`) and tensor-level delta sync enforce fail-closed verification before model load

`psionic/lib/tensor-manifest.coax`, `psionic/lib/tensor-manifest-pq.coax`, and
`psionic/lib/tensor-delta-sync.coax` (all `#authority`, zero surviving
non-equivalent mutants) define canonical per-tensor weight authentication and
tensor-level delta synchronization over both GGUF v3 (reusing `gguf.coax`) and
generalized Safetensors (`F64..BOOL`, ranks `0..8`, arbitrary `__metadata__`):
1. **Canonical detached & embedded equivalence:** `metadata_sha256` hashes
   canonicalized header metadata while excluding `openagents.manifest.v1` and
   `openagents.sig.v1` for GGUF v3, and every tensor entry commits to
   `(name, dtype, rank, dims, offset, bytes, sha256)` sorted lexicographically
   by `name` over `data_offset`-relative offsets. Detached `.psig` sidecars and
   embedded GGUF v3 KV keys produce bit-identical `metadata_sha256` and
   `manifest_root` digests, signed under domain separator
   `"psionic.tensor-manifest.v1\0"` with Ed25519 and optional post-quantum
   `ML-DSA-65` / `SLH-DSA` (`slh-dsa-sha2-128s`, `slh-dsa-sha2-128f`).
2. **Fail-closed delta sync & LoRA overlay deltas:** `tds_plan_signed_delta`
   verifies the target signed manifest before diffing `(name, sha256, bytes)`
   into `unchanged_local[]` and `fetch_ranges[]`. `tds_reconstruct_mem` and
   `psionic-manifest apply-delta` splice unchanged local tensors + fetched
   changed ranges into a staging path and re-verify every tensor SHA-256,
   `metadata_sha256`, `manifest_root`, and signature before atomic rename.
   `tds_verify_lora_overlay` verifies companion signed LoRA Safetensors deltas
   bound to a base `manifest_root`.
3. **Load-time server enforcement & attestation binding:** `qwen4-serve.c` and
   `inkling-serve.c` enforce `--verify-signer` / `PSIONIC_VERIFY_SIGNER` (and
   optional `--verify-pq-signer` / `PSIONIC_VERIFY_PQ_SIGNER`) via streaming
   `psionic_tm_verify_model_file` BEFORE `qwen4_session_open` / `ink_open_lora`
   (refusing any tampered metadata, tampered tensor byte, truncation, or wrong
   signer before `mmap` or GPU upload), expose `manifest_root` and
   `lora_manifest_root` in `/props` and `/v1/oaci/keys`, and bind them via
   `tm_binding_v2_digest` (`openagents.att.v2`).

Check: `./coax/bin/coax test psionic/lib/tensor-manifest{,-pq}.coax` and
`psionic/lib/tensor-delta-sync.coax` (`--library --pkg coax=coax/lib`, debug &
`--release`), `./coax/bin/coax mutate --root-only --native` on all three
modules (zero surviving non-equivalent mutants), and
`psionic/tests/check_tensor_manifest_e2e.sh`.

## DeepSeek-V4.1 Maya-S workstation quantization, S > 2,414 prompt skip, and Metal 4 / CUDA .ptxb serving enforce >= 8-bit trunk, signed QzCard admission, and 0-ULP skip parity

`psionic/lib/deepseek/quant-recipe.coax` (`#authority`) enforces the Ch 101
`Maya-S`, `IQ2_XS`, `IQ3_XXS`, and `Exact FP4/FP8` format, hardware-floor,
importance-weighted `imatrix` / `IQ2_XS` quantization, signed `QzCard`, and
`S > 2,414` prompt-skip contracts on top of `recipe.coax` and `flash-plan.coax`:
1. **Trunk `>= 8-bit` invariant:** All 40 layers of MLA projections, KV
   compressors, 32-head sparse indexers, F32 Sinkhorn-20 HC mixes (`hc_attn_*`,
   `hc_ffn_*`), BF16/F32 routers, shared experts, norms, and the `129,280`
   `embed.weight` / `head.weight` matrices remain `>= 8-bit` (`FP8+UE8M0`,
   `Q8_0`, `BF16`, `F32`); sub-8-bit (`IQ2_*` / `IQ3_*`) quantization is restricted
   exclusively to routed MoE experts, and any `< 16 GB` GPU (`< 16,000,000,000 B`)
   is refused with `DqStatus.gpu_under_16gb`.
2. **Signed `QzCard` & namespace isolation:** Lossy workstation artifacts
   (`maya_s`, `maya_iq2_xs`, `maya_iq3_xxs`) require `>= 16` calibration streams,
   a strictly disjoint held-out evaluation split, `mean_kl <= 0.12` vs exact
   `FP4/FP8`, Ch 91 near-tie router regret validation, a valid SHA-256 receipt
   signature, and the `"workstation-lossy-maya-s"` namespace tag (`dq_qzcard_admit`
   refuses `"exact-qualification"` with `DqStatus.namespace_violation`).
3. **Exact `S > 2,414` prompt-skip (`2,414 = 19 * 127 + 1`):** Because
   `compress_ratios[20..39] == 1` and `kv_source == 20`, skipping layers `21..39`
   on prefix positions `< S - 2,414` preserves the exact causal attention cone of
   the final prompt token (`S - 1`) and every subsequent decode token (`>= S`),
   producing **0-ULP bit-identical** prefill and decode logits to full-prefix
   prefill on both Metal 4 and `.ptxb` CUDA (`SM89`, `STACK: 0, LOCAL: 0`).
4. **Pure-Coax GPU runtime & unified SSE server:** `psionic/lib/deepseek/{gpu-kernels-common,metal-kernels,cuda-kernels}.coax`
   emit all 21 Metal 4 and CUDA kernels from Coax (`zero` hand-written `.metal`
   or `.cu`), paired with `psionic/platform/deepseek-{engine.h,gpu-core.h,metal.c,cuda.c,serve.cc}`
   and `psionic/tools/deepseek-maya-quantize.c` (sharing `deepseek-v41-serve.h`'s
   `129,280` BPE + `<｜DSML｜ calls>` OpenAI tool-call parser, 4-slot GPU
   `DsSnapshot` LRU prefix cache, and `< 50 ms` `poll(POLLHUP)` disconnect abort).

Check: `./coax/bin/coax test psionic/lib/deepseek/quant-recipe.coax --library`,
`./coax/bin/coax mutate psionic/lib/deepseek/quant-recipe.coax --root-only`
(zero surviving mutants), and `psionic/tests/check_deepseek_ds5.sh` (strict
`-Wall -Wextra -Werror` + ASan/UBSan).

## Qwen4 QSA+MTP valid-column compaction and DeepSeek-V4.1 grouped verify indexer, strided `wo_a`, adaptive TP↔EP MoE, and startup ring parity probe (`psionic#1271`)

1. **Qwen4 QSA + MTP valid-column compaction (`psionic/lib/qwen4/{qsa,kernels,kernels-cuda}.coax`, `#authority`, `0` surviving mutants on `qsa.coax`):**
   - `q4_qsa_compact_valid_columns` and `q4_qsa_sparse_gqa_tree` scan the full active column span `col_span <= sel_stride`, compacting all non-negative tree/causal-visible positions (preserving MTP draft positions appended after `-1` / `0xffffffff` padded selection holes) into `0..<valid_cnt` and zero-filling only the unused tail `[valid_cnt..<col_span]`.
   - Metal 4 (`q4k_qsa_sparse_gqa`) and CUDA (`q4_qsa_select_topk`, `q4_attn_gqa_sk`, `q4_qsa_union4`, `q4_qsa_flash_tile4`, `q4_qsa_paged_decode_batched`) skip `-1` (`0xffffffff`) holes across the active span without negative OOB KV indexing or UB bit-shifts.
2. **DeepSeek-V4.1 multi-query grouped verify indexer & strided token-major `wo_a` (`psionic/lib/deepseek/gpu-kernels-common.coax`, `psionic/platform/deepseek-{cuda-fast.cuh,cuda-build.sh,gpu-core.h}`):**
   - `ds_indexer_score_grouped` (`DSK_INDEXER_SCORE_GROUPED`, dispatched when `n_sub >= 2`) scores up to `8` consecutive verify/draft queries together with per-query `iw[q, h]` and causal `visible[q] = (pos_base + q + 1) / ratio`, reading each compressed FP4 KV row (`key_data`, `key_scales`) once from HBM with **0-ULP** parity to single-query `ds_indexer_score`.
   - `ds_grouped_wo_a` (`ds_smem_tc_wo_a_token_major` on Ada/Hopper Tensor Cores) decomposes CTAs per `(tile, grp, rg_loc)` across `FP4_UE8M0`, `FP8_UE8M0`, `Q8_0`, and `BF16` and writes `o [T, G, D] × wo_a [G, R, D]` directly into strided token-major `[T, out_stride]` (`[T, G * R]`) read directly by `wo_b` with zero intermediate transpose (**0-ULP**).
3. **Adaptive TP↔EP MoE & startup NCCL ring reduce-scatter parity probe (`psionic/platform/deepseek-{gpu-core.h,cuda-fast.cuh,cuda.c,metal.c,serve.cc}`):**
   - `ds_derive_tp_moe_shard_from_ep` and `ds_engine_configure_moe_tp_ep` losslessly slice `world_size` contiguous EP MXFP4 shards (`[n_experts / world_size] × inter`) into TP shards (`[n_experts] × (inter / world_size)` when `(inter / world_size) % 32 == 0`), dispatching TP for short decode/verify batches (`n_sub <= ep_switch_tokens`) and EP for wider batches (`n_sub > ep_switch_tokens`).
   - `ds_verify_ring_reduce_scatter_parity` / `ds_engine_verify_startup_ring_parity` probes `ds_cuda_ring_reduce_scatter_bf16` against NCCL at multi-GPU startup on order-sensitive mixed-magnitude BF16 cancellation inputs at both `1` row and `max_slot`, synchronizing mismatches across all ranks and unanimously auto-falling back to NCCL on any byte mismatch (or `--disable-custom-all-reduce`).

Check: `./coax/bin/coax test psionic/lib/qwen4/{qsa,kernels,kernels-cuda}.coax --pkg coax=coax/lib`, `./coax/bin/coax mutate psionic/lib/qwen4/qsa.coax --changed origin/main --pkg coax=coax/lib` (0 surviving mutants), `./coax/bin/coax test psionic/lib/deepseek/{gpu-kernels-common,metal-kernels,cuda-kernels}.coax --pkg coax=coax/lib`, `psionic-deepseek-serve --kernels <metal|.ptxb> --self-test-1271`, and `psionic/tests/check_deepseek_ds5.sh`.

## Post-quantum executor releases, settlement verdicts, mesh witnesses, and GPU SHA-256 kernels refuse classical downgrade and fault mismatch

`openagents.executor-release.v2` (`proto/openagents/executor/v1alpha1/release.proto`,
`psionic/lib/executor-wire.coax`, `psionic/lib/peer/executor-release{,-verify,-sign,-store}.coax`)
requires dual classical `BIP-340` (`secp256k1` Schnorr) and post-quantum
`SLH-DSA-SHA2-128s` (`7,856 B` / `15,712` hex) or `ML-DSA-65` (`3,309 B` / `6,618`
hex) signatures over the canonical domain-separated manifest payload under context
`"openagents.executor-release.v2"`. Under `ER_POLICY_REQUIRE_HYBRID_V2` (and
`executor-release-store` v2 promotion), `v1` single-signature manifests and any
`v2` manifest with either signature missing, malformed, or tampered are refused
without promotion.

`psionic/lib/peer/executor-settlement.coax` (`#authority`) admits 32-byte (`64`
hex) `SHRINCS` and `SLH-DSA-SHA2-128s` validator/payee public keys alongside
widened replay/training verdict signatures (`1,318` hex stateful `SHRINCS`,
`8,642` hex stateless `SHRINCS`, `15,712` hex `SLH-DSA-SHA2-128s`) under context
`"openagents.executor.verdict.v2"`, preserving versioned `v1` compatibility
without mutating existing wire contracts in place. `PrivateReplayWitnessV2`
(`proto/openagents/psionic/mesh/v1alpha1/witness.proto`,
`psionic/lib/mesh/witness{,-encode}.coax`) seals private replay witness payloads in
`pqc_envelope` (`hybrid-x25519-mlkem768-xchacha20poly1305`) bound to the manifest
digest AAD and refuses truncated, classical-only, or wrong-AAD envelopes.

`psionic/lib/device/pq-sha256-kernels.coax` (`#authority`, single Coax source
lowered via `coax metal-compute --release` and `coax cuda --release`) and
`psionic/lib/device/pq-sha256-plan.coax` (`#authority`), paired with thin C11
host wrappers `psionic/platform/pq-hash-{metal,cuda}.{h,c}`, accelerate
`SLH-DSA-SHA2-128s` (`57,344` FORS leaves + `125,440` WOTS+ chains in one
submission) and `ConnectBlock` batch stateful `SHRINCS` WOTS+ verification
bit-for-bit identically to `slh_dsa-kernel.coax` and `shrincs.coax`: missing
Metal/CUDA devices or drivers return `PM_ABSENT` / `PC_ABSENT` with zero silent
CPU fallback, and `pqp_slh128s_sign_finalize` zeroizes `sig_out` and refuses if
the GPU-computed top XMSS root disagrees with `sk[48..<64]`.

Check: `./coax/web/tool.sh psionic/lib/executor-wire-goldens.coax`,
`./coax/web/tool.sh psionic/tools/executor-release-e2e.coax`,
`./coax/web/tool.sh psionic/tools/executor-settle-e2e.coax`,
`psionic/tests/check_pq_hash_device.sh`, and
`./coax/bin/coax mutate` on `executor-wire.coax`, `witness.coax`,
`pq-sha256-kernels.coax`, `pq-sha256-plan.coax`, `executor-settlement.coax`, and
`executor-release.coax` (zero surviving mutants).

## Cloud TPU admission, StableHLO emission, and PJRT host refuse cleanly without CPU fallback

`psionic/lib/tpu/` owns Cloud TPU hardware specs (`v5e`, `v5p`, `v6e`, `v7x`),
`#authority` slice admission (`admit.coax`), deterministic pmap-style textual
StableHLO MLIR primitives (`stablehlo.coax`), and the whole-program 2..64-layer
Amazon Ergo 1.1T pmap StableHLO emitter (`ergo-graph.coax`: constant 47-arg /
6-output `@main` ABI for `decode_step_b1` and `prefill_chunk`, `tf.aliasing_output`
KV cache donation, `stablehlo.while` layer scan, local-RoPE ring / global-NoPE
attention, 256/8 router, unrolled MXFP4 active-expert helpers with
`stablehlo.optimization_barrier` separating MXFP4 `down_proj` from vectorized
distributed RMSNorm sum-of-squares, 36 B F32 `all_reduce`, and sharded 262k LM
head + distributed global `argmax`). All meshes, collectives
(`replica_groups`), sharding, and admission budgets are modeled in terms of
**PJRT addressable devices** (1 device/chip for `v5e`/`v5p`/`v6e`, 2 devices/chip
at 96 GiB/device for Ironwood `v7x` with 256×256 MXU, so `v7x-4` = 8 devices and
`TP=8`). `tpu_admit` accepts live user-allocatable HBM from
`PJRT_Device_MemoryStats` when provided (falling back to nominal per-device HBM:
16 GiB `v5e`, 95 GiB `v5p`, 32 GiB `v6e`, 96 GiB `v7x`), proves before any
device allocation that per-device sharded weights, KV cache (sharded across
`min(tp_ways, kv_heads)` and replicated cleanly when `tp_ways > kv_heads`),
optional DSpark drafter bytes, and per-device XLA scratch fit within 90%
(`9/10`) of per-device HBM, enforces whole-chip alignment and host device limits,
and proves `tp_ways` divides Q heads, hidden width, MoE intermediate width, and
vocabulary cleanly; every refusal returns a typed `TpuAdmitStatus` and a zeroed
plan.

`TdDevice.tpu`, `TiPlacement.tpu`, and `CpBackend.tpu` register TPU explicitly
across placement, IR, and capability enums while keeping legacy imperative
CUDA/Metal C runtimes (`tensor-device-runtime.c`, `tensor-ir-runtime.c`,
`operator-runtime.c`) returning `absent` for TPU until whole-program PJRT
execution is qualified. `psionic/platform/tpu-host.{h,c}` is a thin C11
`dlopen("libtpu.so")` wrapper (`OA_LIBTPU_PATH` -> `TPU_LIBRARY_PATH` ->
`/lib/libtpu.so` -> `libtpu.so`) compiled directly against the vendored official
OpenXLA `psionic/platform/third_party/pjrt_c_api.h` (`major_version == 0`, strict
`struct_size` checks, real protobuf `xla::CompileOptionsProto` pmap encoding,
graceful `PT_UNIMPLEMENTED` handling for `PJRT_Device_MemoryStats`, multi-device
replicated/sharded upload + `pt_execute_replicated` in-place donated KV swapping,
canonical row-major `host_layout` on multi-dim `pt_download_buffer`, and
non-blocking `pt_execute_async` / `pt_event_await`): there is no silent CPU
fallback — missing `libtpu.so`, missing `GetPjrtApi`, or zero addressable
devices returns `PT_ABSENT`, and ABI mismatches return `PT_ABI`.
`psionic/platform/tpu-ergo-loader.{h,c}` streams `Amazon-FMR/Ergo` `.safetensors`
shards directly onto `N` PJRT devices via `mmap` with unaligned-safe header reads
and precomputed F32 `ErgoResidualGate` and `f64`-derived RoPE tables (zero Python).
`psionic/lib/tpu/ergo-ep.coax` emits hybrid `TP_attn × EP_moe` FP8-EP modules with
2-leaf deep dynamic beam speculative trees (`8:1`..`256:6`), zero-broadcast GQA +
native BF16 `P@V`, 1-shot contiguous KV commits (`--local-kv-cap >= 512 + max_win`),
and Ironwood `v7x` straight-line (`e_loc <= 16, B >= 64`) / branchless-`while`
(`B >= 128`) MoE kernels; `psionic/platform/ergo-tpu-serve.cc` auto-detects live
`--ep-ways 0` and atomically publishes `.ep_ways` + `.local_replicas` so sparse MoE
prefetching is invariant to Dual-Core (`8/VM`) vs MegaCore (`4/VM`) `tpu7x` modes,
keeping clean exact BF16 (`fp8_ds=0, fp8_dn=0, mshort=0`) as default.

Check: `./coax/bin/coax test psionic/lib/tpu/{types,admit,stablehlo,ergo-graph,ergo-ep}.coax --library`,
`./coax/bin/coax mutate psionic/lib/tpu/admit.coax --changed origin/main`
(zero surviving mutants), `psionic/tests/tpu_host_test.c` and
`psionic/tests/tpu_ergo_loader_test.c` with `psionic/tests/tpu_mock_pjrt.c`
(strict `-Wall -Wextra -Werror` + ASan/UBSan), and live Cloud TPU execution via
`psionic/tests/tpu_live_m1_gate.c` (`v5litepod-1`) and
`psionic/tests/tpu_live_m2_gate.c` (`v5litepod-4`, `TP=4`, 6/6 exact greedy token
parity + flat donated KV HBM + exact-1.1T-dim XLA compile/cache).

## Inverse physics differentiates the owned solver and exposes ambiguity

`psionic/lib/physics/inverse-*.coax` unrolls chapter 109’s exact left-associated
F64 RK4 transition on chapter 104’s scalar reverse tape, not its learned
surrogate. Mass, step, forces and initial states are known; only spring and
damping are inferred. Sparse observations thin the loss, not the integration.
The frozen experiment keeps optimizer rates, starts, noise streams, sampling,
box constraints and held-out forecasts fixed before fitting.

The 255-update fit plus final objective uses 256 forward/255 reverse passes;
the 16×16 grid uses 256 forward/zero reverse. Equal forward count is not equal
arithmetic cost. Public fit refusal rolls back to admitted parameters.
Equilibrium data admits different damping values at zero loss; empirical clean
recovery does not prove global identifiability or noise robustness. Independent
analytic sensitivities, optimizer/forecast calculations, exact transcript
coverage and all 5,040 serialized state words are qualified separately in
`psionic/fixtures/physics/inverse/qualification.json`.

## Panda clock receipts preserve the old trace and real effect order

The Panda sidecar pairs PlState's action-row cursor with the physical-step
clock. Last-forward state changes only on the actual forward receipt; fresh
sample, control intent and one integration receipt follow. Pl's tick advances
after its 25 trace records, preserving PTR1 field/version identity. Bad or partial
effects return paired halted state. Ordinary admission is atomic, and clock
acceptance is checked before the supervisor publishes an action chunk.

Recorded-command prefixes qualify SDK states and adapter order. Their copied
actuator words/clipping flags and declared unused command tails do not establish
fresh NN replies, controller recomputation or a new episode score. Historical
whole-model artifact hashes remain separate from the updated hook qualification.

## Owned oscillator dynamics and learned surrogates keep their roles distinct

`psionic/lib/physics/oscillator*.coax` owns a fixed-mass F64 damped forced
oscillator, piecewise-constant-force RK4 and atomic bounded rollouts. Parameters,
state, force, step size and horizon are admitted before publication; refusal
preserves the caller’s public state/trajectory. This smooth one-axis plant is
not articulated Panda/contact physics or a compiler bounded-control proof.

Training uses the frozen whole-episode parameter/initial-state/forcing split.
Feature and target scales see training rows only. The affine and MLP heads
predict state increments per unit time; independent learned rollouts feed back
their own predicted state, with refusal and completed length observable.
One-step position error favors the affine model; the MLP improves the held-out
rollout metrics. Neither metric substitutes for the other. The closed-form
physical reference, independent data/SGD oracle and native mode comparisons
are recorded in `psionic/fixtures/physics/oscillator/qualification.json`.


## Owned Panda kinematics preserves the exact model and attitude boundary

The first FK query constructs its immutable twelve-body/seven-hinge profile
from pinned source coefficients. It accepts seven finite radian coordinates
within its declared numerical box, with no soft-limit clamping, and publishes
all poses only after admission. World positions use F64 Point3; Hamilton-wxyz
quaternions and row-major world-from-body matrices remain raw conventions.
The hand BODY and grip SITE attitudes are distinct.

Reference poses are freshly forwarded and paired with their joint coordinates;
cached geometry/current-qpos pairs are not interchangeable FK targets. Scalar
libm host flags qualify cross-mode bytes on the named Darwin target; the prior
default fused-libm byte mismatch is preserved. This is a geometric query, with
no simulation clock, hardware, model import, fingers or articulated dynamics
claim. The historical 281-site FK mutation score predates lowered spatial
operator-token swaps. The later source-token proof is recorded separately;
it does not retroactively broaden that historical score.

## Panda position IK keeps iteration and command meaning separate

The pinned seven-hinge query admits source-range radian seeds and one F64
world/metre grip target. Fixed DLS normalizes columns by one radian, uses the
.05-metre damping basis, globally caps increments at .1 radians and projects
source ranges. The caller update budget is 0..96 and the Euclidean tolerance
is 1e-6 metres. One-step publication is an admitted geometric candidate;
whole-solve publication requires convergence. Every non-OK path, including
exhaustion, preserves the complete output. Nonconvergence is local to the
seed/profile/budget and does not prove global unreachability.

Independent homogeneous-matrix tangents and pivoted Gaussian solves retain
all trajectories under frozen budgets; status/counters and owned-mode bytes
are exact. The original49-case corpus and separate active-limit contract
retain their identities. Trusted coefficient helpers stay source-visible,
with no orientation/collision/physical command/dynamics or compiler-bounded
control claim. Existing FK/Jacobian proofs are carried, not broadened.

## Scalar servo steps preserve complete delay and observation-play state

`psionic/lib/robotics/actuator.coax` owns the illustrative
`scalar-servo-play-f64-v1` CPU map. Requested/limited torque, derivative
feedback and passive loss remain distinct. Its semi-implicit step stages
the complete parameter/state/queue/cursor/counter snapshot before final
admission. Refusal publishes no partial force or consumed target. Output
play is a separately observable, stateful numerical precursor: it applies
no load reaction or feedback and is not a mechanical gearbox model.
The shared finite clamp preserves strict flags and incoming endpoint zero
bits for Panda, the experiment action map and this servo. Numerical boxes
do not authorize physical operating limits. No stored checkpoint, measured
motor, biped/contact or device/timing qualification follows. See
`docs/verification/robotics-actuator-rb02-2026-11-15.md`.

## Running observations retain exact snapshot and transform conventions

`psionic/lib/running-stats.coax` admits the whole finite bounded input and
all active/inactive state fields before publishing an incremental candidate.
Every active count matches; inactive slots and empty moments are zero.
The shared Welford arithmetic retains the benchmark comparator's order,
while observation normalization explicitly uses population variance with
epsilon 1e-8 and identity at zero samples. Candidate admission cannot be
removed: a rounded M2 update can cross its numerical ceiling. Refusals
preserve all state and value outputs. This is an in-memory F64 component;
collector freeze/version fencing, stored checkpoints, neural precision and
learning remain separate work. See
`docs/verification/robotics-running-stats-rb03-2026-11-15.md`.

## Panda finger coordinates preserve the arm contract and rigid branch order

The separate `PffOutput` embeds the unchanged twelve-body `PfkOutput` and four
finger BODY poses. Seven radians and two metre-valued slide coordinates are
admitted by shape, arm index and slide index before atomic publication. The
inclusive +/-1m slide box is numerical admission, not source soft-limit or
normalized-command validity. Each fixed +90-degree BODY rotation precedes its
local +Y slide; the right finger GEOM rotation is not that BODY transform.

Full-F64 reference coordinates and fresh poses describe one generation. No
sensor stamp is inferred. The five new SDK forward queries qualify FK only;
their separately retained mass/bias and compiled inertial facts are future
inputs. Moving finger inertias affect even the arm mass subblock. These are
simplified source simulation parameters, not manufacturer measurements or an
owned articulated/contact/dynamics qualification.

## Panda mass and gravity preserve coordinate dimensions and source scope

The fixed sixteen-body query sums COM translation, principal-frame rotation
and nine source armatures into the full robot9 metric, including moving fingers.
Seven radian and two metre coordinates give separate HH/HS/SH/SS typed blocks:
kg*m^2/rad^2, kg*m/rad, kg*m/rad and kg. Generalized gravity is energy/radian
for hinges and force for slides. Raw source coefficients use an explicit
one-radian generator convention; angles are not silently erased.

The public fixed-source forward entry evaluates owned FK and publishes one
complete result after admission. Source-visible profile/pose arithmetic helpers
have trusted preconditions; their PODs are forgeable and carry no provenance
certificate. Independent COM/rotation kinetic and potential differences keep
their frozen primary step and diagnostic sweep. Five retained zero-rate SDK
biases qualify gravity only, not velocity-dependent bias, passive/actuator forces,
contacts, integration, a simulator replacement or hardware. The earlier failed
sanitizer harness record remains separate from its repaired qualification.

## Panda inverse force preserves moving-axis and armature terms

The fixed-source inverse query propagates physical world velocities and
accelerations, including hinge-axis derivatives and the slide Coriolis factor
two. COM wrenches use world principal inertia, gyroscopic torque and gravity;
all fourteen moving descendants contribute, including the four finger bodies.
The sixteen-body profile retains the two fixed bodies, whose generalized
columns are zero. Nine armatures contribute acceleration force exactly once.

Typed seven/two coordinate, rate and acceleration spans precede atomic output
publication. Hinges return energy per radian and slides return force. Trusted
source-visible pose/profile helpers are unsealed and do not admit arbitrary
caller PODs. SDK mass-times-acceleration plus bias and independent matrix/
Christoffel differences qualify the result. Raw SDK RNE excludes armature and
is compared only with the explicit correction. Passive, actuator, contact,
integration, hardware and whole owned-episode claims remain separate.

## Panda mass solve consumes net generalized force in an explicit basis

The fixed-source public solver owns M(q), admits original force once before
quantity arithmetic and stages all nine accelerations. One-radian/one-metre
bases make the mixed mass blocks homogeneous kg*m² and RHS entries joules;
raw F64 factorization returns inverse-second² coefficients, then the same bases
restore formal Radian/Second² and Metre/Second² quantities. There is no implicit
angle erasure or automatic gravity/velocity-bias subtraction.

Its .25 inclusive Cholesky Schur-pivot floor belongs to the normalized fixed
model profile, supported by the .714286 minimum armature plus PSD body metric;
it is not generic SPD acceptance. Source-visible basis, factor and publication
helpers have trusted preconditions and forgeable PODs. Cached earlier Coax
metric outputs and original SDK matrices retain separate reference provenance.
Independent Gaussian/residual comparisons use complete finite arrays and frozen
per-scalar absolute-plus-relative budgets. The first failed native fault setup
remains recorded. This query supplies no net-force assembly, contacts, integration,
command admission, compiler bounded proof, sensor clock or hardware control.

## Panda applied-force acceleration keeps bias and actuator semantics explicit

The fixed-source forward query admits positions, rates and applied generalized
forces before subtracting owned gravity-plus-velocity bias in matching units.
Applied and net coefficients each have their own inclusive magnitude-10000
numerical cap; a legal applied endpoint may therefore refuse at the net cap.
Refusal preserves all caller output and no force is silently clipped. One
source-bound pose/profile feeds the metric and zero-acceleration inverse query,
then the existing explicit radian/metre basis restores typed acceleration.

Finger applied forces are newtons, whereas controller finger targets are
metres; the query supplies no actuator conversion. Complete finite independent
Gaussian/equation comparisons and original prescribed accelerations qualify
the arithmetic. The 85 emitted zero-survivor sites do not claim complete
Quantity subtraction-token provenance. Native evidence is the named Darwin-arm64
scalar-libm profile, with unsupported targets refused rather than skipped as
passes. Source-visible helpers remain trusted and unsealed. Passive forces,
contacts, integration, complete SDK qacc parity, compiler bounded control and
hardware execution remain separate qualifications.

## Fixed Panda fluid uses COM and principal-inertial frames

The source's zero geom-fluid interaction flags select inertia-box fallback;
they do not disable fluid. Positive-mass robot bodies use COM linear velocity
and principal-inertial angular axes, including the hand without geometry and
artificial fingertip inertias. World wrenches project through those same COM
Jacobians. Explicit one-radian normalization gives angular rate inverse-second
coefficients; physical moments restore hinge energy/radian and slides retain
newtons. Their velocity products are watts.

The fixed source admits shapes, coordinates then rates and publishes fluid,
joint damping and complete passive force atomically. Complete passive relies
on proved absent other passive sources; frictionloss remains a constraint.
Omitted bodies are excluded only after full ancestor/DOF analysis, including
fixed mounts sharing the robot root. Trusted coefficient helpers remain
unsealed. Independent matrix/SDK/virtual-work evidence keeps frozen budgets,
retains the earlier failed omission guard and qualifies no new SDK calls,
physics integration, contact solver, generic models, R14 or hardware.

## Smooth Panda force assembly counts passive sources once

The source-bound smooth query assembles `(actuator + external) + passive`, then
uses the existing applied-force/bias/mass query. Complete passive already
contains joint damping and fluid. Finger control targets remain metres;
external inputs are generalized hinge energy/radian and slide newtons, not
Cartesian force. Every shape precedes numerical admission; the raw adapter can
copy scalars before its delegated output-shape check. External admission comes
before positions/rates and actual controls. Combined applied and net caps
refuse atomically without external/net clipping. Actuator counters still
report the actual controls.

The frozen twenty-target proof distinguishes eighteen cached SDK smooth
accelerations from two derived same-state equal-total-force targets. No new
external-force SDK query is implied. Numerical SDK agreement and exact owned
cross-mode bytes are separate. Typed Quantity token mutation provenance stays
explicitly incomplete. This is unconstrained acceleration, with no contact or
frictionloss solve, implicit-damping integration, robot episode, R14 or hardware
claim.

## Owned Panda Euler keeps implicit damping and reference scopes explicit

`panda-euler*.coax` owns one fixed 2 ms unconstrained robot9 state map.
It solves `(M+hB)*a_eff=((actuator+external)+fullpassive)-bias`, with current
joint damping retained inside passive and no fluid derivative in the metric.
The nine source armatures occur once. Velocity advances before position;
all shapes and external/model/control/applied/net/next-state admission precede
atomic 232-byte publication. Numerical boxes are separate from joint limits.

Three retained-operand Gaussian targets are algebraic references, not observed
SDK steps. Three new SDK observations use constraint/contact-off flags 17 and
a clear EULERDAMP disable bit. Their q/v are direct updated state; effective
acceleration is derived from delta-v/h, not `d.qacc`. Both robot/other-scene
mass cross blocks and all warning/constraint-force fields are zero. The
initial asset-declaration preflight failure and frozen correction remain in
the receipts. Mode byte equality and SDK tolerance parity are separate.

Only actual emitted mutation sites are claimed; scalar Quantity token
coverage remains incomplete. Trusted low-level POD helpers are unsealed.
The normal gate consumes committed fixtures without acquiring SDK data.
This component adds no clock, constrained scene, episode, R13/R14/R15 or
hardware qualification. Evidence: `psionic/fixtures/robotics/panda-euler/`.

## Panda evaluation keeps SDK physics, Coax decisions and clock evidence separate

The chapter 170 profile uses the original LIBERO/Panda scene, selected GR00T
weights and MuJoCo 3.3.1 as an independent evaluation backend. Coax owns
observation conversion, OSC arithmetic, gripper targets, bounded request and
action scheduling, success predicates and canonical trace admission. C performs
SDK, file and GPU effects. This does not implement a Coax rigid-body/contact
solver, differentiable simulation, compiler `#bounded`/typed-clock proofs or
hardware control.

Each source demo's XML stays paired with its own initial state. A fresh SDK
reset clears hidden solver state; the explicit owned controller reset uses
the nominal Panda home and zero internal gripper target. It does not reproduce
unrecorded historical controller state or NVIDIA's ordinary random-reset
distribution. The frozen implementation/evaluation split is not a checkpoint
training holdout. Fixed captured noise does not establish source RNG parity.

State position uses the grip site; quaternion rotation uses the right-hand
body, preserving sign and axis-angle values greater than pi. The controller
uses the grip site's different matrix/Jacobian. Each logical 20 Hz action has
25 SDK steps of 0.002 seconds. Forward/sample precedes each torque evaluation;
after the last step, observation/rendering retains the source's one-step stale
derived poses, while finger qpos is read directly. A zero gripper command holds
the internal target, not necessarily the current physical jaw position.

The actual SDK timestep is admitted before reset. `ps_time` checks finite
clock words against `initial + (25*tick + substep)*0.002`, with initial time
in [0,100] seconds, ticks 0..719, substeps 1..25 and inclusive 2^-26-second
tolerance. This is plain F64/integer logical-clock validation, not a wall
deadline or compiler clock guarantee. Simulation pauses during inference.

Stale/invalid results cannot replace an admitted command chunk. Unexpected
effects or clock failures abort without a completed case ledger; partial SDK
effects are not rolled back. Existing case directories are not overwritten.
Recorded control replay qualifies exact SDK state replay for the recorded
profile; SHA chains detect changes without authenticating remote models or
scenes. Same-input learned-component and action-endpoint comparisons remain
distinct from the independently failed accumulated global hidden diagnostic.
Evidence and limits: `psionic/fixtures/robotics/libero-panda/README.md` and its
clock receipt. The first two episodes' clocks were checked retrospectively;
those executions are not relabeled as having used the later live guard.

## Original GR00T execution qualifies a prepared observation and explicit numerical profile

`psionic/lib/robotics/groot-*` executes the pinned GR00T-N1.7-LIBERO
`libero_10` category-2 learned network through its 16×7 action adapter. The
chapter 169 qualification covers one 140-token prepared-observation profile:
two packed camera streams, normalized state and explicit initial noise.
Coax owns tensor bindings, shapes, numerical operations, masks, every GPU
launch argument/order, completion receipts and finite publication. Native C
performs file, allocation and device effects. The caller supplies authenticated
immutable original files, valid disjoint typed storage and honest effect
receipts; matching metadata alone does not authenticate future payloads.

BF16 stored coefficients feed F32 activations/affine stages and explicitly
wide normalization statistics (Metal float-float). Same-input component
comparisons and unchanged original full-network action endpoints pass their
frozen bounds. The separate global late-hidden diagnostic remains failed;
conditional head comparison does not relabel it or substitute SDK features
into the product path. All 112 adapter outputs match an independent adapter
on actual Coax results; all 16 gripper decisions match the original endpoint.
This is not source-default BF16 identity or a task-success claim.

Raw-image, ASCII request and state normalization operators have separate
qualified boundaries. A raw simulator adapter, quaternion conversion, broader
whole-model request lengths, observation timing, resets and physical control
remain outside chapter 169. Evidence:
`docs/verification/psionic-ch113-2026-10-31.md`.

## Robotics imitation keeps its simulated embodiment and recorded data distinct

`psionic/lib/robotics/` owns `robotics-cartesian-bc-f64-v1`: a two-axis
Cartesian point in a metre-based workspace, per-axis velocity limits, fixed
0.1-second ticks and explicit observation/action scales. Coax validates finite
state, bounded policy and action, time and next workspace before returning a
new state; refusal returns the original state. Four complete owned episodes
train two affine heads through the existing checked SGD. Six different complete
episodes measure teacher-forced action error and independent candidate
rollouts. Neither one-step error nor the finite success count proves transfer
to another embodiment, contact dynamics or hardware.

The separate SingleArm reader admits only the pinned Panda metadata profile
and a bounded inert F32 excerpt: unique semantic fields, exact named 25/8
channels, finite values, increasing frames, bounded capacity and timestamps
within the declared binary tolerance. It stages every sample before publication.
Original-file hashes and the independent Parquet comparison establish this
committed fixture's provenance; declared digest strings cannot authenticate
arbitrary future rows. Panda delta-command scaling, physical units, gripper
semantics, images, GR00T inference and real-robot execution remain unqualified.
The owned gantry's scales are not a Panda adapter. Evidence:
`docs/verification/psionic-ch112-2026-10-31.md`.

## Pylon restarts reserve a durable provider-bound beacon epoch

`psionic/lib/pylon/generation.coax` admits only canonical, provider-bound
counter records and exact JSON integers through 2^53-1. Fresh state begins at
2 for migration from the legacy executable's generation 1; restart advances
the durable counter before any relay publication. A lifetime lock on a separate
sibling inode excludes a second process sharing the state while the counter
itself is atomically replaced. File and parent-directory fsync must both succeed
before Coax permits the epoch. Corrupt, foreign, exhausted, unreadable or
uncommitted state fails closed, without connecting to the relay.

The owner supplies one authoritative persistent state directory per provider;
deleting/restoring an old counter while reusing its key defeats that premise.
The counter is public metadata, not signing-key custody, remote attestation,
durable request deduplication or synchronization across cloned identities.
Host C performs file/lock effects; all parsing, binding, increment, exhaustion
and commit admission are Coax. Checks: the focused generation gate and the
local encrypted task/restart runner in `psionic/tests/pylon/`.

## Psionic layer-major prefill preserves route order and complete chunk publication

`psionic/lib/deepseek/prefill*.coax` owns `deepseek-prefill-cpu-wide-v1`.
Stable expert groups retain original token/route ordinals and their weights.
Each active expert packet is staged once per layer/chunk; gather/expert/scatter
restore those ordinals. Eight-row matrix tiles share decode while every output
keeps chapter 95's increasing-K TwoSum/correction reduction and final F32 cast.
Activation grids, clamp/SiLU and pre-down route weighting remain unchanged.
Combine narrows the routed sum before adding the shared result exactly once.

Grouping/FFN/combine outputs stage before publication. The cursor orders
attention, routing, all expert groups, shared and combine for each layer before
chunk commit; wrong/failed/stale receipts refuse. It does not authenticate
model/history identity or synchronize callers. Intermediate hidden/contribution/
cache state stays private until the integrating engine publishes the chunk.
Native effects observe spans and read files; all arithmetic/decisions are Coax.

Chunk size is the largest count fitting an explicit measured-cost estimate and
workspace inventory. Grouped mode rejects a maximum of one and refuses a
singleton budget while multiple tokens remain. Only a final tail or explicitly
requested serial mode uses one. Cost estimates are not hard deadlines; actual
elapsed time, calibration/context drift and other live memory need accounting.

Caller duties include valid immutable typed allocations/extents and source/model/
recipe identities, successful unmodified plans/borrowed keys, truthful receipts,
correct live-memory/calibration inputs, linear cursor ownership and exclusive
disjoint writes. Whole-model request fencing, cancellation and publication remain
engine work. Owned causal-stack and original layer-0 MoE batch qualify CPU
components, not complete original-model prefill or learned attention.

Generated CUDA products/flags/publication execute on the RTX 4080 with exact
CPU parity: FP4/FP8 ragged tiles, numerical refusal and all three original routed
projection shapes. This qualifies the product primitive, not a complete GPU
expert FFN, model prefill or device performance.
`psionic/tests/run_deepseek_prefill_cuda.sh` is the strict device gate;
`--compile-only` does not imply execution.

Check: `psionic/tests/check_deepseek_prefill.sh` covers independent grouping,
measured-cost chunks, exact serial/layer-major causal state, bounded file reuse,
native debug/release plain/ASan/UBSan and original MoE evidence replay.
`psionic/check.sh --only deepseek/prefill --jobs 8` adds zero-survivor mutation.
Evidence and scope: [chapter 97 record](docs/verification/psionic-ch65-2026-10-29.md).

## Psionic exact hot-expert residency changes only between steps

`psionic/lib/deepseek/hot*.coax` owns `deepseek-hot-exact-cpu-v1`:
profile counts seed fixed-point heat while slots remain empty until copied.
A finished step adds 1,024 units per unique selected key; every 256th step
then floors 9/10 of all heat. Replacement requires `4*hot > 5*cold + 4096`.
Incoming ties choose lowest expert ID; victim ties choose lowest slot.
Each slot changes once per plan; evicted IDs wait until the next plan.
Frozen caches fill holes but retain populated slots. Integer placement heat
is its own deterministic policy, not the old engine's floating heat profile.

Active-step dispatch leases a stable map. Gate-selected next-layer misses can
prefetch into private storage without changing residency. Only idle state
accepts installation, and model/step/revision tickets, old occupants, complete
copy receipts and all proposed bindings validate before any public byte or
slot changes. Late failures preserve all public data/metadata; private work
may change. Finish stages the complete next heat and returns the next header.
This is a single-owner value continuation, not synchronization between callers.

Packets concatenate all six original routed FP4 code/scale spans losslessly.
The native adapter observes addresses and performs mapped/direct I/O; Coax owns
range, placement, arithmetic and publication. Every file read stages before
packet publication. The CPU expert adapter binds unchanged packets and calls
chapter 95's existing arithmetic. No route, route weight or combine order is
altered. Resident coefficient budget excludes private incoming/I/O work and
other model/OS/device allocations; the caller budgets those independently.

Callers own complete source/model/packet authentication, matching immutable
file and packet lifetimes, correct dimensions/identity, successful unmodified
plans and truthful completed-copy receipts, valid typed allocations/extents,
recorded uses, linear header ownership and exclusive disjoint writes.
Device arenas, GPU arithmetic, event fencing, overlap, complete model execution
and measured cache acceleration remain unqualified integration work.

Check: `psionic/tests/check_deepseek_hot.sh` covers independent phase-shift
traces, all heat/maps/plans, file/host/resident FFNs, original expert evidence,
43x384/116 metadata topology and native debug/release plain/ASan/UBSan.
`psionic/check.sh --only deepseek/hot --jobs 8` adds zero-survivor mutation.
Scope and source identities: [chapter 96 record](docs/verification/psionic-ch64-2026-10-29.md).

## Psionic Engram lookup binds the normalized map and reads only planned rows

`psionic/lib/deepseek/engram*.coax` owns `deepseek-engram-lookup-v1`:
original 129,280-ID tokenizer bytes derive 99,092 normalized classes, with the
complete little-endian map authenticated before use. Compressed vocabulary
size determines fixed per-layer multipliers. The original 48 distinct primes,
cumulative ranges and odd multipliers select 24 rows each at layers 1 and 14.
Three compressed history IDs, including dead markers, cross chunk boundaries.
A dead/missing lookback pads itself and every older lookback with ID 2.

Each selected row has 256 E4M3 codes and eight per-row/per-32 UE8M0 scales.
Independent 64-bit tensor extents and whole-file length are checked before
Coax publishes read ranges. C observes actual addresses/file length and performs
lazy read-only mapping or pread; it does not decide hashes, ranges or arithmetic.
Decoded BF16 words and hash IDs publish only after complete success. Late bad
rows or I/O failure preserve all public output and spare tails; private work
may change. The adapter allocates bounded range metadata, never whole tables.

Callers own valid immutable allocations/extents, successful unmodified map
metadata, authenticated immutable files and matching table/model/history
identity, FD lifetime and exclusive disjoint writes. File-size observation is
not authentication; changing/truncating a mapped file violates its lifetime.
Owned sparse files qualify bounded I/O at original shard sizes and offsets.
They do not qualify original embedding payloads, learned lookup projections,
gated residual injection, GPU behavior or complete model execution.

Check: `psionic/tests/check_deepseek_engram.sh` covers independent original
normalization/map, full-prefix hashes/history, range layouts, mmap/pread,
BF16 rows and native debug/release plain/ASan/UBSan failures. The unit
`psionic/check.sh --only deepseek/engram --jobs 8` adds zero-survivor authority
mutation. Actual evidence: [chapter 94 record](docs/verification/psionic-ch62-2026-10-29.md).

## Psionic compressed attention keeps source ownership and causal prefixes explicit

`psionic/lib/deepseek/sparse-*.coax` owns `deepseek-sparse-cpu-wide-v1` at
projected-input boundaries: BF16 query/window vectors, F32 compressor KV/gate
projections and BF16 norm/index weights. Ratio 2 pools per channel and carries
one unfinished F32 pair; ratio 1 is ungated. Completed rows normalize before
rotary placement. Index keys derive from the pre-RoPE latent; compressed KV
and index keys use their distinct chapter 98 grids. V4 keeps adjacent complex
pairs, with pure-window and compressed YaRN profiles and inverse output RoPE.

The pinned 43-layer map distinguishes four KV/index-key owners, eight indexer
sources and candidate source 20. KV receipts may cover a later prefix, but
selected-position/candidate receipts must name this query. Declared receipts
do not authenticate model identity. Visible lengths exclude unfinished groups,
future rows and unfilled ring slots. Unselected compressed values are not read.
Candidate selection pins the newest partial block. CPU score ties use lowest
positions, with selected IDs returned in position order.

The CPU attention profile uses compensated wide reductions and an ideal stable
softmax with sink denominator mass. It does not reproduce the GPU kernel's
FP32/online/BF16 probability-tile rounding. BF16 index operation boundaries,
cache grids and final BF16 publication are explicit. Learned projection
binding, original-device distributions and full-model execution remain in 68.

Every public primitive stages its complete result before publication. Chunk
compression also stages all latents and both canonical tails together; a late
failure preserves them and spare tails. Private work may change. Callers own
valid immutable allocations/extents, matching model/history/projection state,
correct unmodified successful metadata and exclusive disjoint writes. Row
stores are individually atomic; larger cache/model commits need private shadows.
C observes actual span addresses only. The library allocates nothing.

Check: `psionic/tests/check_deepseek_sparse.sh` covers independent prefix
equations, all 43 pinned layer positions, packed caches/candidates/selected
positions, real whole/split compressor chunks, original 32x128 index and
64x512/128-window shapes, native debug/release plain/ASan/UBSan and late
failures. `psionic/check.sh --only deepseek/sparse --jobs 8` adds zero-survivor
authority mutation. Actual scope: [chapter 92 record](docs/verification/psionic-ch60-2026-10-29.md).

## Psionic packed V4.1 caches reconstruct the reference's BF16 grids

`psionic/lib/deepseek/cache*.coax` owns `deepseek-cache-bf16-grid-v1`:
window KV is FP8 E4M3 with per-32 UE8M0 scales; compressed KV is low-first
FP4 E2M1 with per-16 positive E4M3 scales; index keys/queries are low-first
FP4 with per-32 UE8M0 scales. Whole post-RoPE vectors, tails included, round
at the pinned source's quantization sites. F32 scale/division/product and
nearest-even BF16 publication boundaries are explicit. Inputs are BF16 bits.
NaN, invalid scales and overflow refuse rather than changing finite values.

Pack stages both code/scale spans and unpack stages all BF16 words. Public
outputs and spare tails preserve their previous values on any failure; private
work may change. Caller duties include valid immutable allocations/extents,
matching format/model/history identity and exclusive disjoint writes. Native
C observes addresses only. The codec allocates nothing and does not own the
attention ring, rotary operation, compressors or sharing state.

Persistent payload and chunk work have separate enforced limits. A chunk may
exceed the persistent window row count. The pinned Flash inventory counts four
KV/index-key producers, eight query-producing indexers, forty backbone windows
and up to three draft windows. Its reusable codec work includes the larger
32-head index-query row. It excludes other model/device memory and alignment.

Check: `psionic/tests/check_deepseek_cache.sh` covers all BF16 input patterns in
three group forms, every encoded scalar/scale pair, BF16 midpoint neighbors,
native debug/release plain/ASan/UBSan, row-chunk parity, atomic failures and an
independent pinned ownership/work inventory. `psionic/check.sh --only
deepseek/cache --jobs 8` adds zero-survivor authority mutation. This qualifies
CPU source-equation bits, not an original GPU capture or complete attention;
see the [chapter 98 record](docs/verification/psionic-ch66-2026-10-29.md).

## Psionic V4.1 expert formats retain separate scales and pre-down route weights

`psionic/lib/deepseek/expert*.coax` owns `deepseek-expert-cpu-wide-v1`:
original low-first FP4 E2M1 routed bytes with UE8M0 scales per row/32 K,
and shared FP8 E4M3 bytes with UE8M0 scales per 32x32 block. All finite
code/scale pairs decode exactly to binary64, including signed zero and values
above F32 range. Scale 255 and FP8 codes 127/255 refuse. Activations round
to the original per-32 FP8 grid with nearest-even ties and exponent-rounded
UE8M0 scales. Stored projections/activations are F32; products/reductions use
compensated binary64 with checked output narrowing.

Up clamps both sides and gate only from above. The F32 SiLU/up result is
multiplied by the F32 route weight before down-input quantization/projection.
Mixture evaluates selected FP4 experts and adds one shared FP8 expert once.
Every expert's metadata is checked; unselected coefficient values are not
evaluated. Complete output and spare tail preserve their previous values on
any failure, including a late down/shared failure; private work may change.

Caller duties include trustworthy tensor/route identity, consistent shapes,
immutable borrowed bytes, valid typed extents/allocations and exclusive
disjoint writable storage. C observes native addresses and performs effects.
The library owns all format, validation, numerical and publication decisions.

Check: `psionic/tests/check_deepseek_expert.sh` assembles exact bit/grid and
independent FFN fixtures, native debug/release plain/ASan/UBSan, original
expert/6-of-384 MoE evidence replay and book output. The original configuration
selects six of 384; the component admits up to eight unique routed IDs.
`psionic/check.sh --only deepseek/expert --jobs 8` adds zero-survivor mutation.
Actual checks and original component scope: [chapter 95 record](docs/verification/psionic-ch63-2026-10-29.md).

## Psionic hyper-connections carry the previous pre-mix with all four streams

`psionic/lib/deepseek/hyper*.coax` owns `deepseek-hyper-cpu-wide-v1`:
four F32 residual streams, F32 coefficient projections and stored intermediates,
compensated binary64 products/reductions, RMS epsilon 1e-20 and coefficient
epsilon 1e-6. Combination uses source/destination axes, row softmax plus
epsilon, then one column normalization and 19 row/column pairs. Every
normalization denominator includes epsilon; finite iteration sums need only
match the declared equations, not perfect stochasticity.

Prepare computes current coefficients but collapses with the previous
sub-block's pre-mix. Finish expands the sublayer output and returns the current
pre-mix for the next sub-block. Initial pre is one-hot; final readout collapses
using the last returned carry. Boundary state contains both all four streams
and that carry. Outputs publish only after complete success, including late
overflow; private scratch may change. A failed finish returns no valid next
carry. Valid immutable allocations/extents, trustworthy parameter identity,
matching source-major stream layout, unmodified successful mixes, the
initial/returned carry and exclusive disjoint outputs remain caller duties.
C observes borrowed-span addresses only.

Check: `psionic/tests/check_deepseek_hyper.sh` assembles independent Decimal/
scalar fixtures, debug/release, native plain/ASan/UBSan, all seven handoffs
in a six-sub-block chain, final collapse and original-width projections.
`psionic/check.sh --only deepseek/hyper --jobs 8` adds zero-survivor mutation.
Actual checks/source identities and the component scope are in the
[chapter 93 record](docs/verification/psionic-ch61-2026-10-29.md).

## Psionic complete V2-Lite execution commits every layer together

`psionic/lib/deepseek/v2*.coax` owns `deepseek-v2-lite-cpu-wide-v1`:
original BF16 coefficients, F32 activations/caches and compensated binary64
products/reductions, with original V2 YaRN and full-softmax routing. Routed
weights apply after each down projection; the shared FFN is added once.
Compressed and expanded caches have distinct F32 boundaries and references.

Complete SHA-256 admission checks all original files and exact coverage of
the 5,291 tensor intervals before binding. Public model metadata borrows
public block/expert storage and immutable files, never temporary drafts.
Caller-supplied profiles require trustworthy pins. Every token stages all
layer cache rows, residual diagnostics, routes and logits before publication;
failure preserves all public spans. Private work may change. Valid typed
allocations/extents, immutable lifetimes, matching model/cache form,
sequential history and exclusive disjoint writable storage are caller duties.
C observes nested address overlap and performs effects only.

Greedy ties use lowest IDs; EOS, token/context limits and cancellation remain
distinct. Text support is the fixed original Hi prompt and an admitted token
byte table, bounded to 4,096 IDs/65,536 answer bytes. BOS and unmapped IDs
refuse; only a final typed EOS is removed. This is not a general V2 encoder.

Check: `psionic/tests/check_deepseek_v2.sh` covers complete owned prefix
references, admission/ownership, native debug/release plain/ASan/UBSan,
current-source original-answer decoding and lossless original-value replay.
`psionic/check.sh --only deepseek/v2 --jobs 8` adds zero-survivor mutation.
Original execution and arithmetic scope: [chapter 90 record](docs/verification/psionic-ch58-2026-10-29.md).

## Psionic latent attention stages new rows and keeps rotary profiles distinct

`psionic/lib/deepseek/mla*.coax` implements shared latent-attention CPU
equations with F32 activations/caches, BF16 up-projection coefficients and
compensated binary64 products/reductions. Compressed rows store normalized
latent plus one shared rotary key; expanded rows store per-head non-rotary
keys/values plus one shared rotary key. Queries/keys arrive already rotated.
The cache form, shape, model identity and sequential prefix must match.

Attention reads exactly the supplied immutable history prefix and returns a
separate pending row. Public output and pending row publish together only
after all heads/value projections succeed; history is never modified. Caller
work/scores may change on failure. This permits a full decoder to stage every
layer before committing a token. It is not itself a complete model decoder.

`v2-rope.coax` separately owns the original V2-Lite adjacent-pair permutation,
fixed YaRN frequencies (factor 40, original 4,096 positions, beta 32/1), and
the two 0.707 mscale factors in attention scaling. It does not reuse R1's
rotary layout. Rotary query/key outputs also publish together. Valid typed
allocations/extents, immutable inputs and exclusive disjoint writable spans
remain caller duties; C observes addresses only.

Check: `psionic/tests/check_deepseek_v2_math.sh --mutate --jobs 8` covers
independent full-prefix compressed/expanded fixtures and original-parameter
YaRN vectors through position 163,839, native debug/release plain/ASan/UBSan,
atomic failures and zero-survivor mutation. Scope and outstanding complete
V2 execution gates: [component record](docs/verification/psionic-deepseek-v2-math-2026-10-29.md).

## Psionic DeepSeek routers separate selection bias from combination weights

`psionic/lib/deepseek/router*.coax` owns `deepseek-router-cpu-wide-v1`:
F32 logits/biases with binary64 scoring and reduction, bounded to 384 experts
and eight selected experts/groups. V2 retains full-expert softmax mass; V3
uses sigmoid, selection-only bias and top-two group sums; V4.1 uses global
square-root-softplus, selection-only bias, its k>1 epsilon normalization and
route scale. Lowest-ID expert/group ties are explicit. This is a CPU equation
reference; original model/device arithmetic and upstream top-k tie order
require separate qualification. The correction vector is supplied, not trained.

Scores and biased scores publish together only after complete validation and
successful normalization. Failures preserve both public arrays; spare tails
remain untouched. Each result records expert and group cutoff margins and
excluded IDs, with explicit flags when no excluded candidate exists. Comparison
records retain both complete reports and separate ordered-ID agreement, set
replacement and expert-matched weight L1. Comparisons require unmodified
successful results for the same request/model/configuration and authenticate
no identity. The caller owns valid typed allocations/extents, immutable inputs
and exclusive disjoint outputs; native C observes addresses only.

Check: `psionic/tests/check_deepseek_router.sh --mutate --jobs 8` covers an
independent Decimal/sort oracle at all original expert dimensions, tiny
probabilities and near ties, exact boundary checks, native debug/release
plain/ASan/UBSan and exact book output. See the
[chapter 91 record](docs/verification/psionic-ch59-2026-10-29.md).

## Psionic resident decisions have bounded lifecycle and private measurements

`psionic/lib/serve-run.coax` owns Part III's execution-payload admission,
observed-time statistics, private metrics, readiness and bounded restart
policy. C performs file/socket/clock/allocation/process/device effects.
One authenticated session and reserved arenas serve one active request.
Device execution allocates no redundant CPU model-state/work arenas; its
device/pinned/mapped payloads remain separate from the host execution budget.

Verified-file evidence is attached through `fstat` of the same descriptor
that was mapped. Path replacement cannot bind another inode to those bytes.
Local cached records are trusted prior evidence, not signatures. Checkpoint
files must stay immutable for the complete borrowed session lifetime.
`mincore` observes file-page warmth independently of verification-cache reuse.

CPU and device snapshots belong to one request. A hit needs the authenticated
identity and every prefix token to match; the retained prefix is separate
from mutable suffix state. Request boundaries clear metadata. One-question
device requests keep the joint path. No cross-request/tenant cache is implied.
Device safe points refuse busy connections; the bounded socket cleanup pool
never queues model work. Cancellation publishes no answer and the next request
starts fresh. Driver and caller lifetime obligations remain unchanged.

Readiness follows authentication, disjoint buffers and three retained golden
decisions under the pre-existing tolerance. Default restart policy allows five
restarts with 250 ms exponential backoff capped at ten seconds; owner stops
and clean exits do not restart. The native systemd readiness effect follows
the same gate. The first deployment is loopback-only and not boot-enabled.
Private metrics contain identities, outcomes, counts and clocks, never state,
question IDs, option/answer text or probabilities. They authorize no payment;
HTTP usage remains null. Peak process RSS is not aggregate host/GPU usage.

Check: `psionic/check.sh --only live-decision` runs focused Coax checks,
native debug/release plain/ASan/UBSan, transport/lifecycle and descriptor-race
checks and exact book outputs. Actual original Metal operations and managed
CUDA crash/re-warm/restart, paired measurements, producer identities and the
owner-requested omission of full mutation and original CPU inference are in
the [Part III record](docs/verification/psionic-partIII-2026-10-29.md).

## Psionic Responses serving preserves typed state and exclusive GPU access

`psionic/lib/responses/` owns `psionic-gptoss-responses-v1`: bounded HTTP/JSON
admission, bearer authentication, flat tool schemas, stateless Harmony mapping,
response lifecycle and semantic SSE. Original 20b generation uses the existing
resident CUDA profile, one exclusive request, 2048 positions and greedy output
limits. C owns sockets/clocks/threads/device effects; no tool executes here.
The fixture generator is absent from the production import root.

Raw reasoning is transported as a typed reasoning item, separately from final
text. Current tool-turn analysis survives replay; completed prior analysis is
removed. Provisional typed API text is streamable, while the CLI's complete-final
display gate remains unchanged. Argument deltas and incomplete calls grant
nothing. Every well-formed addressed record is a function-call item, whichever
channel carried it (`functions.NAME` and bare `NAME` name `NAME`; a dotted
built-in such as `browser.search` keeps its name and replays verbatim). A call
naming an admitted tool must satisfy its schema; any other name is surfaced
for the client to refuse and is never granted or run here. With function tools
the system message names the commentary channel, as the Harmony reference does.
Unsupported capabilities refuse before model effects; malformed model output
fails rather than fabricating success. This profile is not universal
Open Responses compliance or constrained GPU decoding.

HTTP bytes, item/node/UTF-8 work and event buffers are bounded. Serialization
state commits after a complete batch fits; failed sends cancel rather than
retry partial events. Disconnect/deadline decisions run between tokens and
committed prefill chunks. Earlier chunks remain committed; the next request
resets the cache. A device failure makes the worker unavailable. Immutable
admitted artifact/table lifetime, truthful native extents and exclusive spans
remain caller duties. The listener is loopback-only and logs no request content.

Check: `psionic/tests/check_responses.sh` covers owned HTTP, typed replay, SSE,
debug/release and native plain/ASan/UBSan. The existing device harness additionally
checks prefill cancellation preserves committed state. SDK/schema and actual
original GPU evidence, numerical scope and operational limits are in the
[Responses record](docs/verification/psionic-responses-2026-10-29.md).

## Psionic DeepSeek front-door boundaries survive tokenization and streaming

`psionic/lib/deepseek/front*.coax` owns `deepseek-front-v1`: a bounded
V4.1-style text recipe and DSML stream protocol, plus an explicitly separate
R1 tokenizer adapter. Ordinary message/tool strings never become control IDs.
Adjacent plain fragments join before BPE; only typed specials split runs.
R1 has no system/DSML control mapping and refuses those boundaries. Its
existing chapter 88 history/decoder contract is unchanged.

`front-v41*.coax` adds `deepseek-front-v41-text-v1`: the pinned original
129,280-entry V4.1 vocabulary and ranked byte-BPE merges, three ordered isolated
splits, Unicode 16 properties and no normalization. Only eight explicitly typed
controls map to original IDs; every other added ID refuses. Ordinary marker
spellings remain byte-BPE text. An ordinary run may span borrowed fragments,
including incomplete UTF-8 fragments, but the rejoined run must be valid UTF-8.
Each real control starts a new independently encoded run. Complete tokens/units
publish only after success. Caller-owned work may change on failure. Exported
low-level span probes require a validated UTF-8 slice, an in-range scalar start
and successful unmodified layout; checked text entry points establish these.

Callers must admit immutable derived tokenizer bytes against the committed
source/packed identities before use; the native gate uses Coax `pw_digest`.
Typed allocations/extents, disjoint writes and borrowed text lifetimes remain
caller duties. The original tokenizer and bounded recipe/actual-token stream
path qualify on CPU. Complete upstream recipe options, namespaces, tool schema
rendering/call-ID sorting, media and V4.1 model execution remain separate work.

Streaming consumes typed bytes/controls once, retaining only a fixed delimiter
window and incomplete UTF-8 scalar. It emits reasoning, content, tool names
and escaped string/raw argument fragments separately. Malformed framing and
UTF-8 refuse; raw JSON validity, schema checks and tool grants belong to a
consumer. A closed frame grants nothing. EOS requires a separate normal finish
event; transport EOF and truncated syntax remain incomplete. Failed feeds
preserve public events and return the supplied state; successful prior chunks
remain committed. Caller-owned staging may change. The caller supplies valid
types/extents, admitted immutable tokenizer data, live borrowed strings,
exclusive disjoint writable storage and only initial/returned parser states.

Check: `psionic/tests/check_deepseek_front_v41.sh` covers original V4.1 text,
whole-vocabulary and Unicode digests, bounded recipe IDs, actual-token stream
splits and native debug/release plain/ASan/UBSan. Its focused mutation unit is
`psionic/check.sh --only deepseek/front-v41 --jobs 8`. Evidence:
[CPU V4.1 tokenizer record](docs/verification/psionic-ch57-v41-2026-10-30.md).

Check: `psionic/tests/check_deepseek_front.sh` covers owned protocol oracles,
all 32,896 split pairs, all truncations, original BPE vectors, native
debug/release plain/ASan/UBSan and book output. `psionic/check.sh --only
deepseek/front --jobs 8` also runs zero-survivor authority mutation. Scope
and evidence: [chapter 89 record](docs/verification/psionic-ch57-2026-10-29.md).

## Psionic DeepSeek R1 distill owns a separate dense CPU profile

`psionic/lib/deepseek/` implements `deepseek-r1-qwen2-cpu-wide-v1` for the
pinned original R1-Distill-Qwen-1.5B BF16 artifact. Complete original-byte
SHA-256 admission binds the reviewed 339-tensor header and intervals;
the shared typed binder additionally checks complete payload coverage,
unique names, disjoint ranges and every expected shape before publishing.
Caller-supplied profiles require trustworthy pins. Borrowed immutable files,
model/layer storage and their lifetime remain the caller’s responsibility.

The decoder has learned RMS scales with epsilon 1e-6, biased Q/K/V,
full split-half RoPE at theta 10,000, causal GQA, ordinary SiLU gate/up
products and an independent vocabulary head. Products/reductions use the
wide CPU profile with F32 stored activations. Every token stages all new
KV rows, residual diagnostics and logits; failures preserve every public
cache/output span. Private work may change. The caller owns sequential
history, valid allocations, truthful extents, immutability and exclusive
access; native C observes nested address overlap and performs effects.

The separate original byte-BPE table reuses Unicode-17 NFC DATA and ranked
merging, with the original letter-only split profile. Typed text history
admits an optional first system message, alternating user/assistant turns
and a final user, then inserts tokenizer BOS 151646 once, rather than the
config’s conflicting 151643. Prior assistant reasoning is stripped after
its last closing marker. Ordinary strings cannot insert control IDs.
Public text/token outputs publish atomically. Decoding refuses model IDs
with no tokenizer entry. Reasoning and final intervals remain separate;
EOS, token/context limits and between-step cancellation remain distinct.
There is no tool execution, sampling, GPU, service or V4.1 claim.

Check: `psionic/tests/check_deepseek.sh` covers owned two-/three-layer dense
oracles, original tokenizer/recipe vectors, native debug/release plain and
ASan/UBSan checks, exact replay and book output. `psionic/check.sh --only
deepseek --jobs 8` also runs the authority mutation roots. The retained
original full-model comparison and current-source original slices, their
actual build identities and limitations are in the
[chapter 88 record](docs/verification/psionic-ch56-2026-10-29.md).

## Psionic original gpt-oss GPU sessions retain model state on device

`psionic/lib/gptoss/device-*.coax` owns `gpt-oss-cuda-f32-v1`: original
BF16/MXFP4 coefficient bytes relocate unchanged into aligned resident intervals,
f32 lane products and ordered f64 reductions feed the complete CUDA decoder.
Single-token and batched packed products use admitted tensor-relative u32
offsets with unchanged lane/fold arithmetic and view bounds.
Decode attention reuses the admitted 64-query/8-KV layouts. Decode softmax
keeps its ordered per-head f64 denominator in no-longer-live norm scratch, then
performs each original f64 division independently in the next ordered kernel.
There is no reciprocal substitution or change to sink mass/reduction order.
Coax admits shapes, byte budgets, tensor-relative u32 index bounds, all kernel
views and the ordered launch program; C performs effects. The native session
has no automatic CPU fallback. Authentication and upload happen once.
Synchronous decode may replay an ordered CUDA graph of that admitted program.
Coax compares semantic descriptors and lists dynamic node updates or a topology
rebuild. Each node depends on its predecessor; immutable bindings retain their
session lifetime. CPU emulation, asynchronous submission and per-kernel
instrumentation use ordinary launches. A control download waits for the step
before the next graph update; closing destroys graphs before buffers/modules.

Single-token steps publish cache/logits/diagnostics only after all numeric
flags succeed, then advance position. Batched prefill uses causal per-query
history, stable expert token groups and a private full cache shadow. Each
chunk publishes together, including wrapped window entries; earlier successful
chunks remain committed if a later chunk fails. Caller-supplied sequential
history, immutable admitted files, valid allocations and exclusive session
access remain required. Driver failures poison the session. Greedy device
generation uses Harmony framing and the shared final-only display gate;
sampled device generation, speculation and tools retain separate gates.

Check: `psionic/tests/check_gptoss_device.sh` uses focused owned fixtures,
debug/release, native plain/ASan/UBSan and exact book output. CUDA/original
runs are explicit opt-ins; original answers compare with retained independent
CPU vectors, never routine full-original CPU inference. Full mutation roots
remain excluded by the owner's request. Scope, hardware and measurements:
[device record](docs/verification/psionic-gptoss-device-2026-10-29.md).

The same programs and kernels run on an Apple GPU (chapter 72) under
`gpt-oss-metal-f32-ff-v1`: `coax metal-compute` emits `device-kernels.coax`
unchanged, and `psionic/platform/gptoss-metal.c` implements the same `pg_*`
interface through `psionic/platform/metal-host.m`. It decides nothing. Every
original weight is resident in shared memory, and nothing streams. There is
no CPU fallback: without a device the result is `PC_ABSENT`. A failed command
buffer or a failed in-kernel Coax check poisons the session. The f64
reductions are APPLE-FF-v1 float-float pairs, and the YaRN table is built on
the host in binary64. CUDA graph replay has no Metal counterpart; each program
is one ordered command buffer. Check: `psionic/tests/run_gptoss_metal.sh` runs
the tiny model by default. With the original files it applies chapter 66's
frozen 0.0005 rule and exact routes and top token. `PSIONIC_CPU_GREEDY=1`
requires the GPU's greedy token IDs to equal chapter 64's CPU engine's, and
`PSIONIC_DEVICE_QUALIFY=1` repeats layers 0 and 1 and the readout on the CPU,
launch by launch. [Metal record](docs/verification/psionic-gptoss-metal-2026-10-29.md).

## Psionic original gpt-oss execution and constrained continuations

`psionic/lib/gptoss/` owns `gpt-oss-cpu-wide-v1`: fixed independently pinned
20b/120b original BF16/MXFP4 profiles, complete SHA-256 admission and exact
parameter intervals, compensated f64 products with f32 storage, all-layer
staging and full-vocabulary readout. A model step commits cache and public
diagnostics only after complete success; work may change. Even-layer cache
storage stays window-bounded, while odd layers reserve the chosen full prefix.
The caller supplies model identity, immutable live inputs, sequential history,
truthful extents, valid allocations and exclusive disjoint writable storage.
C observes addresses and performs effects, never model or grant decisions.

Counter-based SplitMix64 sampling has explicit seed/counter progression,
lowest-ID ties, temperature/top-k/top-p and pre-choice masks. Return, call,
limit and between-step cancellation are distinct. Model and emission are
separate transactions. Speculation uses standard acceptance/positive residuals,
an all-match bonus and complete snapshots including overwritten ring entries.
Its serial CPU measurements do not establish acceleration or a batched backend.

`gpt-oss-json-enum-v1` is a finite root-object enum schema profile, not a
universal schema compiler. Vocabulary masks enforce prefix membership before
sampling; only a complete argument may offer call. A named commentary handoff
still needs the host's grant. Tool results are typed messages. Only recipient-free
assistant final turn bodies pass the display gate; analysis never does.
Shared Harmony record/identifier types are independent of tokenizer execution.

Check: `psionic/tests/check_gptoss.sh` runs focused changed-code checks, native
plain/ASan/UBSan and exact book transcripts. Full mutation reruns were stopped
at the owner's request on 2026-10-29; mutation slicing is separate work. Opt-in
original runs and their exact build/scope limits are in the chapter
[64](docs/verification/psionic-ch45-2026-10-29.md),
[73](docs/verification/psionic-ch46-2026-10-29.md),
[75](docs/verification/psionic-ch47-2026-10-29.md) and
[77](docs/verification/psionic-ch48-2026-10-29.md) records.

## Psionic Harmony text separates ordinary bytes from control IDs

`psionic/lib/harmony/` owns `gpt-oss-harmony-text-v1`: the pinned original
o200k byte ranks, a separate case-sensitive split pattern and Unicode-17
properties, without NFC normalization. The original-derived HST7 table is
SHA-256-admitted once and retained immutable; layout parsing is not identity
admission. The existing byte-BPE loop is shared through an independent pair
index and whole-piece lookup. Ordinary text cannot introduce formatting IDs.

Typed messages preserve supplied history. The three reasoning efforts use the
pinned default system template. Complete parsing recognizes all supported
roles/channels and recipients on either side of a channel; completion mode
continues past message ends and consumes the first return/call, leaving trailing
tokens untouched. Only assistant messages may return or call, with a named
recipient required for calls. Unsupported extensions and malformed input refuse.
Public token arrays, decoded bytes and byte-interval records publish atomically;
workspaces may change. No tool execution or display policy is granted.

Bounds are 64 messages, 16,384 IDs, 65,536 logical decoded bytes, 64-byte ASCII
identifiers, 256-byte headers, 1,024-byte pieces and a 16,777,216 sum-of-squares
piece budget. The model profile ends at ID 201,087; generic Harmony
ID 201,088 is outside it. Valid allocation/extents/alignment, input/table
immutability, lifetime and exclusive writable access remain caller duties.
C observes nested overlaps only. Incremental parsing, optional header and
multimodal extensions and whole-model execution remain separate gates.

Check: `psionic/tests/check_harmony.sh` and the main `psionic/check.sh` cover
owned original-rank/regex/heap oracles, debug/release, zero-survivor authority
mutation, native plain/ASan/UBSan and exact book output. See the
[chapter 63 record](docs/verification/psionic-ch44-2026-10-29.md).

## Psionic gpt-oss attention preserves sink mass and visible cache history

`gptoss-attention.coax` and `gptoss-math.coax` implement
`gpt-oss-attention-cpu-wide-v1`: 64-wide heads, 1–64 query/1–8 KV heads,
learned per-query-head sink logits in the denominator with no value, split-half
YaRN and a ring bounded by its sliding window. Sliding capacity equals the
window, at most 128, with absolute positions 0–131,071; full causal capacity
is separately bounded to 128. Only visible old cache entries are read.
Shape, position, exact input spans, writable capacities, address observation
and finite data are checked before publication. Rotation failure preserves
public cache and output; work may change. Success leaves unused public tails
unchanged. Caller duties include valid aligned allocations, truthful extents,
immutable inputs, exclusive access and matching shape/model/sequential history.

Math helpers stage split-half rotation and bounded biased projection; the
interleaved expert activation validates all pairs before writing and uses an
upper-only gate clamp, two-sided linear clamp, alpha 1.702 and a plus-one
linear term. Clamp diagnostics count changed lanes. Wide CPU arithmetic with
f32 storage is separate from original Torch/BF16 parity. Original checkpoint
binding, full-size projections, block composition and generation remain
separate qualification gates.

Check: `psionic/tests/check_gptoss_attention.sh` and the main
`psionic/check.sh` include independent scalar references, debug/release and
zero-survivor mutation plus native plain/ASan/UBSan gates. See the
[chapter 52 record](docs/verification/psionic-ch36-2026-10-29.md).

## Psionic bounded top-k mixtures preserve route and output semantics

`psionic/lib/moe.coax` implements `cpu-topk-affine-v1`: 1–128 finite logits,
1–4 selected experts, descending scores and lowest-ID ties, selected-only
softmax with wide accumulation and f32 coefficients. Tiny affine mixtures
have width 1–16, unique resident IDs and exact row-major matrix/bias extents.
Every resident entry counts against a logical payload budget; only selected
parameter values are numerically evaluated. Missing selected experts refuse
instead of changing the route. Output and the successful route publish only
after every selected expert and the bounded combination succeed; spare output
capacity is unchanged. This is not original BF16 gpt-oss arithmetic, a complete
expert layer, model identity admission or OS memory reservation. The native
adapter observes nested overlap; valid allocations, extents, alignment,
parameter identity, immutable lifetimes and exclusive access are caller duties.

Check: `psionic/tests/check_moe.sh` and the main `psionic/check.sh` include
independent Decimal fixtures, debug/release checks, zero-survivor mutation
and native plain/sanitized gates. See the
[chapter 51 record](docs/verification/psionic-ch35-2026-10-29.md).

## Psionic original MXFP4 decoding admits complete finite windows

`psionic/lib/mxfp4.coax` decodes the gpt-oss original-format low/high nibble
pairs with one scale per 32 values. The `gpt-oss-mxfp4-f32-v1` profile admits
positive complete rows, at most 1,048,576 output values and scale bytes 0–252.
It validates all counts and scales and observed overlap before any output
write. Admitted values are exact finite binary32, preserving signed zero and
subnormals; spare output capacity is unchanged. This decoder does not
inspect or authenticate files. Callers supply the correct tensor pairing,
shape, provenance, valid disjoint storage, alignment, lifetime and exclusive
access; the C adapter only observes addresses. Original checkpoint coverage
and other numerical/back-end profiles require separate evidence.

Check: `psionic/tests/check_mxfp4.sh` and the main `psionic/check.sh` cover
Coax checks, zero-survivor mutation, independent scalar bit fixtures and
native debug/release plus sanitizer checks. See the
[chapter 50 record](docs/verification/psionic-ch34-2026-10-29.md).

## Psionic registered operators retain typed IR semantics and code leases

`psionic/lib/operator-registry.coax` admits bounded unary same-shape f32
schemas, disjoint writes, versioned names, optional input VJPs and pointwise
batching. Registered IR tag 11 requires an attached admitted registry; absent
hooks or unknown IDs refuse before execution. Coax checks shapes, colocated
operands, backward capability and code/schema identities. Native hooks bind
trusted Coax CPU callbacks and generated GPU entries inside the existing
command stream; no operator-specific formula lives in core C dispatch.

Registry fingerprints include name/entry lengths and bytes, versions,
properties, compiler and supplied source/module digests. They are part of
`TiTarget.operators`. Compiled plans freeze registration tables through Coax
leases; derived plans inherit independent registry/module leases, and owners
cannot close early. Operator authors retain their declared memory/numerical
contract obligations; callback provenance is trusted producer metadata, not
sandboxing or attestation. See the focused `operator-registry` gate and
[chapter 40 evidence](docs/verification/psionic-ch26c-2026-10-29.md) for actual
CPU/CUDA/Metal inference, finite-difference VJPs, compiled MLP, batching and
scalar training. `operator-registry.coax` and `examples/operators/squared-relu.coax` are gated by
root-only mutation with zero survivors (#12698).

## Psionic symbolic templates share code and specialize guarded plans

`psionic/lib/tensor-template.coax` resolves up to four guarded integer symbols,
a declared two-way branch and bounded unary unrolling, admitting at most 64
variants including control bindings. Every variant is checked at open. Input
storage/strides/offsets are derived as packed bindings; explicit view nodes own
striding semantics. Cached keys include shape and control bindings inside a
copied template and fixed compiler/backend/module identity. Coax chooses four
LRU slots and aggregate payload-budget evictions, and installs only successful
native specializations. Evictions can survive an allocation failure; outputs
remain unpublished. CUDA/Metal specializations borrow one compiled module;
Coax leases refuse unloading its owner before children close. No new backend
compilation occurs on a shape miss. Synchronous execution and numerical/driver
failure rules remain 38's. See the focused `tensor-template` runner and
[chapter 39 evidence](docs/verification/psionic-ch26b-2026-10-29.md). Full
mutation runs are omitted under the owner's explicit instruction.

## Graph-function transforms preserve formal calculus and atomic outputs

`psionic/lib/function-*.coax` transforms immutable permanent tensor-IR graphs,
not arbitrary Coax procedure values. The fixed profile admits CPU F32 primals
and formal F64 partials through order two; it does not differentiate the literal
rounded floating-point map. ReLU has zero derivative/curvature at zero.
Registered operators, device differentiation and third-order requests are
refused. Input nodes sharing a flat input coordinate contribute to the same
adjoint; strided/view/gather reads keep their exact root mapping.

All public execution admits metadata, caller-declared complete overlap facts,
finite used inputs, capacity and a declared nominal work ceiling before public
publication. A later numerical or batch-row refusal preserves every public
output and spare tail; private scratch may change. Batching reads selected
shared/mapped coordinates only. Raw helpers require an admitted layout and
fitted, disjoint work. Fixed capacities and the nominal 67,108,864-unit ceiling
are not compiler `#bounded`, a hardware deadline or a general ownership proof.
The independent native receipt is `psionic/fixtures/function-native-qualification.json`.

## Psionic tensor IR plans preserve SSA roots and publish whole results

`psionic/lib/tensor-ir*.coax` owns `tensor-ir-f32-v1`: an explicitly authored,
32-node straight-line graph, rank-0–4 f32 values and declared placement. Unknown
operations, non-f32 dtypes, foreign placement, future operands, invalid views,
noncontiguous reshapes, gather indices, scalar work and buffer budgets refuse
before tensor execution. Every materialized node owns a fresh logical root;
views alias read-only root-relative storage. Last-use analysis follows aliases
and pins the chosen output until publication. A slot can be reused only after
its root's last use is strictly before the current command, never over an
operand of that command. The full lowered command stream and persistent
workspace are owned by an opaque native object; there is no hidden CPU fallback.

The CPU reference uses chapter 5's compensated f64 operator procedures and
wide LayerNorm equations. Planned CPU/CUDA/Metal use the same sequential f32
Coax arithmetic and distinct per-command numerical flags. Reused workspace
never erases earlier failures. A final logical gather stages the output;
publication first checks every flag, preserving caller output on all refusals.
Native address observations reject overlap with inputs or owned metadata and
host buffers. Host access is exclusive and synchronous. Transfer failure paths
attempt to drain submitted work; numerical failures permit reuse, driver
failures poison further replays, and an idle poisoned object can be closed.
Coax owns those lifecycle decisions; C performs allocation and driver effects.

Cache matching compares active graph descriptors exactly, including shapes,
strides, bindings, dtype and placement, and target/compiler/backend/module
identities. The trusted caller supplies the qualified compiler digest; Coax
hashes actual module bytes and observed backend descriptions. Objects copy
their graph and never execute a different caller descriptor on a stale plan.
This is process-local identity, not execution attestation or a persistent cache.

Check: `psionic/check.sh --only tensor-ir` and explicit CUDA/Metal runners;
authored debug/release, independent Decimal(100) graph oracles, observed
allocation counts/bytes and native debug/release ASan/UBSan. GPU memory is not
instrumented by host sanitizers. Metal uses the qualified release emission;
the failed checked candidate is recorded in
[chapter 38 verification](docs/verification/psionic-ch26a-2026-10-29.md).
`tensor-ir.coax` and `tensor-ir-host.coax` are gated by root-only mutation with
zero survivors, and `tensor-ir-kernels.coax` has zero under the host's checks
(#12698). Metal requalification of the changed kernels is an owner action.
Automatic graph extraction, dynamic shapes, narrow dtype IR execution, direct
`PtdTensor` binding, fusion and differentiation remain separate work.

## Psionic device kernels and plans own the device arithmetic and schedule

`psionic/lib/device/project.coax`, `layer.coax` and `warp.coax` are `coax cuda` kernels:
each output element belongs to exactly one work item, so a result does not
depend on scheduling, and the same source compiled to C reproduces the device
bit for bit except where the device math library's `exp` or `log` differs
or, in `warp.coax`, the tensor cores round f32 partial sums differently from
the Coax meaning of `cu_mma_bf16_16x8x16`; those are compared within frozen
tolerances.
`plan.coax` decides the workspace layout, which original weights stay resident
and which stream through two slots, and every copy, wait, release and launch;
`psionic/platform/cuda-host.c` executes those effects and decides nothing.
Authentication, the session's borrowed weights and their lifetime remain the
CPU session's (chapter 14); the host must keep a slot's previous launches
complete before refilling it, which the plan's wait and release operations
express. Check: `psionic/tests/check_device.sh` covers debug/release checks,
zero-survivor mutation, CUDA emission and the device projection; the
[chapter 37](docs/verification/psionic-ch26-2026-10-29.md) and
[chapter 44](docs/verification/psionic-ch30-2026-10-29.md) records hold the
device evidence and limits.

The same kernels run on an Apple GPU through `coax metal-compute`
(chapter 47): `psionic/platform/elephant-metal.c` performs the plan's
launches through `psionic/platform/metal-host.m` and decides nothing. On
unified memory every weight is resident; a plan that would stream is refused,
never silently degraded. There is no CPU fallback: no Metal device is
`PM_ABSENT`, and a launch in which any Coax check failed is `PM_CHECK` and its
results are discarded. Apple GPUs have no binary64, so `f64` is a float-float
pair (APPLE-FF-v1) whose arithmetic and `exp`/`log`/`sqrt` are qualified
against binary64 within frozen bounds (`psionic/tests/run_metal_kernels.sh`),
and the whole decision meets chapter 44's frozen 0.0005 rule against the CPU
reference (`psionic/tests/run_elephant_metal.sh`); the
[chapter 47 record](docs/verification/psionic-ch31-2026-10-29.md) holds the
evidence.

## Psionic complete model mapping publishes the layer stack together

`psionic/lib/model-io/model-map.coax` binds the authenticated inventory's
complete hybrid schedule, stages decoded parameter vectors and rebases layer
views onto caller-owned storage. Public layers and parameters publish only
after all layers bind; scratch may change on failure. Authentication, valid
disjoint allocations, immutable file bytes and lifetimes remain caller duties.
Check: `psionic/check.sh` covers authority mutation and native plain/sanitized
checks; the [model-map record](docs/verification/psionic-model-map-2026-10-29.md)
records the scope and original-file evidence.

## Psionic request blocks start fresh and publish atomically

`psionic/lib/qwen-request.coax` executes a caller-specified token stream in
prefix and suffix blocks, with a fresh linear state and deterministic rotary
positions. Live state and probabilities publish only on success; scratch may
change. Authentication, tokenizer and split identity, slots, allocation,
alignment, lifetimes and exclusive access remain caller obligations. Check:
`psionic/check.sh` covers authority mutation and native plain/sanitized checks;
the [request record](docs/verification/psionic-request-blocks-2026-10-29.md)
describes the tested cases and limits.

## Psionic original layer mapping binds validated views

`psionic/lib/model-io/layer-map.coax` maps the fixed hybrid schedule by exact
name, BF16 shape and finite decoded vectors. It stages owned parameters and
borrows matrices from caller-owned immutable files. Authentication of the
inventory, valid disjoint storage and its lifetime remain caller obligations.
Failed mapping does not publish a layer; scratch may change. Check:
`psionic/check.sh` covers Coax authority mutation and native plain/sanitized
checks; the [layer record](docs/verification/psionic-layer-map-2026-10-29.md)
describes original-file evidence and limits.

## Psionic original sessions and typed text decisions

`psionic/lib/decision-session.coax` admits a pinned target, authenticates the
original artifacts and packed tokenizer, binds the exact inventory and maps
the complete text stack. Names, tensor bytes and bound layer storage remain
borrowed and immutable for the session lifetime. `decision-prepare.coax`
turns one typed request into a staged token stream and a safe shared-prefix
boundary; the caller must associate that result, the tokens and option names
with the authenticated session. `decision-answer.coax` uses pinned slot IDs,
resets request state, runs prefix and suffix and maps the chosen index back to
an option. The caller supplies capacity, temperature and valid, disjoint,
live storage; native address checks do not establish allocation validity or
exclusive ownership. Workspace can change on failure, but session, request
output, answer probabilities and live state publish only on success. The text
profile does not admit images or provide a service or calibration.

Check: `psionic/check.sh` covers debug/release checks, authority mutations,
book examples and native plain/sanitized adapters. The chapter 14 verification
record describes the independent original-weight comparisons and limits.

## Psionic decision plans size caller storage for one pinned request

`psionic/lib/decision-plan.coax` derives a pinned target's session workspace,
state and request workspace from its own dimensions and shards, using the same
layouts `ps_open` and `ps_answer` check. It refuses unknown targets, unbounded
capacity and token or prefix counts that the request would refuse. A plan is
arithmetic, not an allocation or an admission of host memory: checkpoint
mapping, page cache and allocator behavior remain the caller's concern. Check:
`psionic/check.sh` covers authority mutation and native plain/sanitized checks;
the chapter 15 verification record gives the measured Mammoth run.

## Psionic token blocks stage model state through full-vocabulary readout

`psionic/lib/qwen-tokens.coax` gathers original-format embedding rows, runs
caller-bound hybrid layers, applies the final offset RMS norm and projects all
vocabulary rows in chunks before reading the requested slots. It stages state
until readout succeeds; errors preserve public state and probabilities. The
caller owns authenticated immutable weights, complete layer mapping, token and
slot identity, rotary positions and state history. `qwen-rope.coax` supplies
the pinned 64-dimensional text-only Qwen rotary coefficients. Native adapters
observe addresses, while valid allocations, extents, alignment, lifetimes and
exclusive access remain caller duties. These primitives alone do not implement
a complete request or a service.

Check: `psionic/check.sh` includes debug/release authority mutation and native
plain/sanitized checks, including a vocabulary larger than one projection
chunk. Original model and independent runtime qualifications are recorded
separately.

## Psionic decision-model targets use pinned original identities

`psionic/lib/decision-models.coax` exposes only the pinned Elephant and Mammoth
text profiles, including exact revisions, sidecar and shard identities,
architecture dimensions and bounded state capacity. The target metadata alone
does not authenticate supplied bytes or qualify execution. Bundle admission
must check every original and callers retain valid immutable storage.

Check: `psionic/check.sh` includes zero-survivor authority mutation and native
plain/sanitized checks; see the [target record](docs/verification/psionic-targets-2026-10-29.md).

## Psionic rank-five bundles bind complete original identities

`psionic/lib/model-io/rank5-bundle.coax` authenticates caller-pinned config,
tokenizer, index and every shard, validates all rank-five inventory metadata
and binds the complete caller-supplied tensor manifest before publishing it.
The sharded index must map each tensor exactly once and its declared total
bytes and optional total parameters must match the scanned originals. The
caller supplies trustworthy pins and keeps borrowed files and names immutable
and alive; C observes address ranges only. The rank-four v1 contract remains
separate.

Check: `psionic/check.sh` includes zero-survivor authority mutation and native
plain/sanitized tests; the [bundle record](docs/verification/psionic-original-bundles-2026-10-29.md)
distinguishes original-file evidence from model execution.

## Psionic rank-five original inventory and tensor access

`psionic/lib/model-io/rank5.coax` validates every BF16/F32 tensor, retaining up
to five dimensions and requiring unique names, disjoint ranges and complete
payload coverage. Public inventory is published only after the entire file is
valid. `access.coax` checks an expected name, dtype, shape, shard and byte range
before returning an original byte view; finite bounded decoding stages output.
Inspection does not authenticate the file. Callers must authenticate and retain
immutable originals and metadata, and provide valid, disjoint writable storage.

Check: `psionic/check.sh` includes authority mutation and native plain/sanitized
checks. See the [rank-five record](docs/verification/psionic-rank5-2026-10-29.md)
for exact evidence and the separate bundle-authentication boundary.

## Psionic text rotary positions are deterministic and staged

`psionic/lib/qwen-rope.coax` generates text-only Qwen rotary coefficients with
64 rotated dimensions and theta 10,000,000. It checks positions and capacities,
requires disjoint writable buffers and stages coefficients before publication.
Caller pointer validity, extent, alignment and exclusive access are obligations.
This does not implement image-position rotary semantics.

Check: `psionic/check.sh` includes zero-survivor authority mutation and native
plain/sanitized reference checks. See the
[hybrid executor record](docs/verification/psionic-hybrid-executor-2026-10-29.md).

## Psionic hybrid execution publishes a complete block

`psionic/lib/qwen-model.coax` runs a caller-supplied ordered layer sequence.
Linear layers process tokens causally and full-attention layers process the
whole block against their live prefix. Coax validates matching state and layer
shapes and stages activations, recurrent/convolution state and KV additions;
a failed layer cannot publish partial output or state. Unused KV tails remain
unchanged. Weight mapping, model identity and rotary positions remain caller
obligations. The C adapter observes nested spans only; valid pointers, extents,
alignment, immutable weights and exclusive access remain caller obligations.

Check: `psionic/check.sh` includes independent nonzero linear and cached
full-attention references, authority mutation and native plain/sanitized tests.
This bounded executor alone does not establish complete model execution.

## Psionic decision blocks fork all live hybrid prefix state

`psionic/lib/qwen-decision.coax` prepares every Q/K/V row in a current block
before full attention. Queries see every prior-prefix and current-block key;
sibling blocks are processed from separate snapshots. DeltaNet remains causal.
The full block stages outputs and new KV entries until the entire block succeeds.

`psionic/lib/qwen-prefix.coax` snapshots all convolution histories and recurrent
matrices plus the live KV prefix of every full-attention layer. It requires an
exact shape and matching nonzero caller-supplied 32-byte model identity; it does
not authenticate that identity or the source history. Destination publication
is atomic on success, scratch may be dirty on refusal, and unused KV tails are
left untouched. Caller pointer, extent, alignment, state identity, lifetime and
exclusive-access obligations remain explicit; C observes address ranges only.

Check: `psionic/check.sh` includes independent nonzero block/fork fixtures,
debug/release zero-survivor mutation and native plain/sanitized checks. See
[chapter 12 verification](docs/verification/psionic-ch08-2026-10-29.md) for the
CoderOS CPU scope and remaining whole-model and upstream-reference gates.

## Psionic Qwen-style causal layers publish complete state transitions

`psionic/lib/qwen-block.coax`, `qwen-linear-layer.coax` and
`qwen-full-layer.coax` compose offset-RMS, original BF16/F32 projections,
convolution/DeltaNet or gated full attention, residuals and SwiGLU. The bounded
CPU profile admits the target Elephant and Mammoth per-layer dimensions;
it does not claim full-checkpoint execution or upstream bitwise parity.

Each linear layer stages its convolution history, recurrent matrix and output
until the full layer succeeds. Each full layer stages its next KV entry and
output. Invalid shape, length, address observation, non-finite input and
arithmetic failures do not publish those outputs or states; workspaces may be
dirty. The full layer's present path is single-token causal. Callers retain
valid allocation/lifetime/alignment, exclusive access and consistency of state,
position, weights and supplied rotary coefficients.

Check: `psionic/check.sh` contains debug/release authority mutation, independent
full-layer fixtures and native plain/ASan+UBSan checks. See the
[chapter 11 record](docs/verification/psionic-ch07-2026-10-29.md) for tested
limits and the separate CoderOS CPU results. Decision masks and full model
execution remain future work.

## Psionic hybrid primitives stage attention and recurrent work

`psionic/lib/delta.coax`, `qwen-attention.coax` and `qwen-matvec.coax` own
bounded Qwen-style convolution/recurrence, split-half rotary and gated grouped
attention, and original BF16/F32 row projections. Bounds include 16 key heads,
48 value heads, 128-wide recurrent dimensions, 32 full-attention query heads,
256-wide full heads, 16,384 visible positions and 32,768 matrix rows/columns.
The delta `A_log` upper bound is 80. Shape admission precedes multiplication.

The delta step stages the next convolution history, recurrent matrix and output
before publishing any of them. Full-attention preparation and matvec publish
only complete outputs; masked attention stages output in scratch. Finite input,
coefficient, mask, capacity and overlap checks are explicit; scratch may change
on arithmetic failure. Callers must keep valid aligned allocations, truthful
extents and exclusive access; native wrappers only observe address ranges.

Check: `psionic/check.sh` includes debug/release authority and mutation gates,
independent scalar fixture generators and native plain/sanitized runs. The
[hybrid verification](docs/verification/psionic-hybrid-2026-10-29.md) defines
the scope; these primitives do not yet run a complete model or establish
upstream numerical parity.

## Psionic causal attention publishes a complete block and cache entry

`psionic/lib/attention.coax` owns a bounded causal dense block with learned RMS
scales, row-major Q/K/V/output and SwiGLU matrices, grouped-query heads,
caller-supplied interleaved rotary coefficients and a position-major KV cache.
Width is at most 16 with an even head width, hidden width at most 32 and cache
capacity at most 16. Shape checks precede multiplication. Each score and
intermediate vector is narrowed to binary32; products and reductions use the
chapter 4 compensated binary64 profile without FMA or reassociation.

Inputs, weights, coefficients and the live cache prefix must be finite; rotary
coefficient magnitudes are at most one. The caller owns the chosen rotary
convention and ensures cache positions are sequential and correspond to the
same immutable shape, weights and table. A step stages output and the new cache
entry; failure preserves both. A full pass stages the entire sequence, and a
failure preserves its public destination. Unused writable tails are unchanged.
The native adapter observes aliases; valid aligned allocations, truthful
extents, lifetimes and exclusive access remain caller obligations.

Check: `psionic/check.sh` includes debug/release Coax and zero-survivor
mutation, independent full-sequence fixtures, native debug/release and
ASan/UBSan checks, causal isolation and book examples. The chapter 10 record
scopes the evidence: this small causal profile does not establish Qwen3.5,
block-bidirectional decision masks or Elephant/Mammoth execution.

## Psionic text requests publish complete bounded byte/token layouts

`psionic/lib/text.coax` and `psionic/lib/text/` own `qwen35-text-v1`: frozen
tagged Base Labs choice/noul/score prompts, original Qwen byte-BPE/added-token
data, Unicode-17 NFC and split classes, and shared token-prefix matching over
complete branch encodings. Original and packed tokenizer identities are pinned;
callers admit the exact table SHA-256 once and keep those bytes immutable and
alive for subsequent calls. Layout parsing is not a fresh identity admission.

State strings preserve whitespace; instructions/descriptions use Python
Unicode stripping. Structured entries preserve insertion order and exact integer,
boolean/null/string values with two-space JSON formatting and a 4,300-digit
integer limit; duplicate keys and
floating/exponent JSON numbers refuse. Choices admit 1–255 options, noul has
yes/no slots, and the pinned score schema admits 1–10 levels. Question IDs never
enter the prompt. The exact disabled-thinking assistant prefix is preserved.

Each input/rendered branch is at most 65,536 UTF-8 bytes, each candidate/full
branch at most 16,384 tokens, and a split has 1–32 branches. BPE pieces are at
most 1,024 bytes, with a sum-of-squared-piece budget of 16,777,216; the encoder
reports this conservative bound as `work`, zero on failure. Combining runs
admit at most 128 nonzero classes. JSON has depth 16 and 256 members per
container. No truncation, option pruning or silently changed template is used.

Public prompt bytes, token IDs and split metadata change only on success;
workspaces may change on refusal. Split intervals refer to flattened complete
encodings; `answer` is the final token position within its complete branch.
Native C observes every writable and nested read-only span; callers retain
pointer/extent/alignment/lifetime/immutability and exclusive-access duties.

Check: `psionic/check.sh` runs debug/release checks and zero-survivor mutation,
original-data token/request fixtures, independent Unicode/regex/BPE oracles and
real native storage in plain and ASan/UBSan builds, plus previous chapters and
the book gate. See `docs/verification/psionic-ch05-2026-10-29.md`. The retained
corpus uses an owned oracle; broader upstream-runtime parity and whole-model
execution remain separate qualification gates.

## Psionic interchange carries inert weights and explicit storage leases

`psionic/lib/interchange.coax` owns `psionic-interchange-v1`: 1–16 uniquely
named nonempty rank 0–4 F32/BF16 tensors, at most 1,048,576 elements per tensor,
4 MiB aggregate payload and 16 KiB header. It writes canonical lexicographic
Safetensors maps without dtype/layout/name conversion and rejects nonfinite
encodings. Inspected names are owned metadata; payload offsets borrow the
file. Refusals preserve public output and report zero written. This separate
profile leaves the original bundle contract below unchanged.

`psionic/platform/interchange.h` exposes fixed-width versioned ABI v1 on LP64
little-endian binary32 hosts, without generated Coax types. DLPack accepts
legacy and versioned 1.0–1.2 CPU:0 contiguous f32, including scalar/empty tensors;
exports are read-only versioned 1.0 with explicit strides. Coax owns layout,
address-observation admission and reference transitions; C performs allocation,
byte copies and managed-deleter effects. Raw transport preserves f32 bits;
weight/numerical admission remains stricter.

A recognized nonnull carrier and empty nonnull output transfer ownership,
including validation refusal; earlier argument errors do not consume it. A
versioned major mismatch reads only its stable prefix and calls its deleter.
Successful imports pin the producer until the last explicit lease; exports
own another lease. Opaque capabilities, truthful pointers/extents, producer
lifetime for null deleters and exclusive coordinated access remain caller
duties. No GPU stream, arbitrary graph or optimizer conversion is claimed.

Check: `psionic/check.sh --only interchange` exercises debug/release Coax,
native plain/ASan/UBSan and real NumPy producer/consumer lifetimes, with an
independent external-weight to Coax-training to portable-inference round trip.
Full mutation is omitted under owner instruction. See
`docs/verification/psionic-ch4a-2026-10-29.md`.

## Psionic original-weight admission binds complete immutable byte inventories

`psionic/lib/model-io/` owns `original-weights-v1`: rank 0–4 BF16/F32
Safetensors inventories with exact positive shape/byte intervals, no overlap
or unindexed payload, unique names, bounded JSON and explicit unsupported
refusals. Limits are 64 GiB per raw weight file, 128 GiB per weight bundle,
16 shards, 4,096 tensors, 1 MiB per header/index and 128-byte printable
unescaped ASCII identifiers. Header metadata has at most 64 string pairs.
These artifact budgets are separate from CPU execution budgets.

Bundle admission binds exact original config/tokenizer/index/shard SHA-256
hashes and shard sizes to caller-provided trusted pins, complete expected
name/dtype/canonical-shape/shard inventory and exact shard-index coverage.
Labels/hashes do not authenticate their source or establish model semantics.
Names borrow immutable original headers; callers retain those bytes unchanged
and alive until the descriptors die. Full inventory is published only on
success; drafts may change on refusal. Config/tokenizer remain opaque bytes.

Decoding reparses the file, validates a named window of at most 1,048,576
values, and checks every selected encoding for finiteness before converting
BF16/F32 to F32 scratch and then destination. Every refusal preserves BOTH
float spans and reports zero written/bytes; metadata workspaces may change.
Success preserves unused writable capacity. Native wrappers observe all
writable spans against each other and every nested read-only view; pointer
validity, truthful extents, alignment, immutability, lifetime and exclusive
access remain caller obligations. There is no concurrent transaction claim.

Check: `psionic/check.sh` runs the authority/import closure in debug/release
with zero-survivor mutation, independent owned original-file/hash fixtures,
all BF16 encodings and F32 representation/alias/truncation cases under native
debug/release and ASan/UBSan, plus earlier chapters and the book gate. See
`docs/verification/psionic-ch04-2026-10-29.md`. These checks do not qualify
full Elephant/Mammoth execution, every Safetensors dtype or a larger backend.

## Psionic CPU numerical operations publish only complete admitted results

`psionic/lib/ops-contract.coax` owns `CPU-f32-wide-v1` operation/resource
admission; `psionic/lib/ops.coax` owns its checked data boundary and kernels.
The profile has contiguous binary32 row/matrix storage, explicit binary64
products and compensated reductions, round-to-nearest arithmetic without
FMA/reassociation, and one narrowing per output. Shapes/typed counts reuse the
1,048,576-element cap; matmul also admits at most 1,048,576 multiply-add pairs
by a division-before-multiplication check. It does not inherit M0's magnitude
cap or silently change that trainer's arithmetic.

All float operands, including masked logits/unselected rows, must be finite.
Masks are bytes 0/1 with an allowed value in every row. Indices, canonical
parameters, exact read-only view counts and disjoint writable capacities are
validated before staging. Unscaled RMSNorm/LayerNorm put positive finite
epsilon inside the root. Add/sum/dot/matmul refuse a computed wide value
outside the finite binary32 interval. Every failure reports zero written;
pre-execution refusal preserves all spans, arithmetic failure may dirty scratch
but leaves destination unchanged. Success preserves read-only storage and
unused writable tails. Typed native adapters only observe ranges; C callers
retain pointer/extent/alignment/lifetime and exclusive-access obligations.

Check: `psionic/check.sh` runs each authority root's debug/release checks and
zero-survivor mutation gate, Decimal(120) fixtures independent of the Coax
algorithms, analytic cancellation/magnitude cases, actual short/aliased typed
storage and a maximum-work matmul in plain/sanitized debug/release builds,
plus all earlier chapters and source-linked book/transcript checks. See
`docs/verification/psionic-ch03-2026-10-28.md`. This qualifies a bounded CPU
profile, not learned affine layers, arbitrary layouts, gradients or devices.

## Psionic owned tensor placement keeps device policy and arithmetic in Coax

`psionic/lib/tensor-placement.coax` and `tensor-device-host.coax` own the
`tensor-device-v1` bounded device/dtype contract. Opaque native sessions and
handles hold authoritative Coax records; metadata snapshots do not retain
allocations. Views retain a root, copies own a new root, and ready storage is
immutable. Host API access is exclusive. Storage/session IDs never repeat.
Pending outputs and borrowed inputs cannot be freed. Explicit wait/cancel
drains work before releasing input reader claims; aliased input roots count
both reads, and independent pending outputs release only their own claims.
Cancellation invalidates its output, numerical failure invalidates only the
result, and a driver error poisons further session execution. Idle references
can still be released; close refuses live allocations. There is no implicit
wait, implicit placement or CPU fallback.

`tensor-device-kernels.coax` supplies the actual CPU/CUDA/Metal finite packed
casts, dtype-grid uniform generator and add/ReLU/dropout program. Integer RNE
preserves finite f16/bf16 encodings, signed zero and subnormal cast bits.
Equal dtypes retain their type; mixed pairs produce f32. Program arithmetic
uses f32 then one output narrowing; numerical flags prevent publication of a
partial/nonfinite result. Counter32-v1 uses explicit seed/stream/logical ranges
without wrap; allocation or scheduling consumes no hidden random state. It is
a reproducibility primitive with no cryptographic/training-quality claim.

Native code allocates Coax-admitted resident/temporary buffers and performs
copy/driver effects. Export stages a complete disjoint logical readback;
GPU copies/programs run the requested generated kernels. CPU work completes
eagerly but waits logically; CUDA queues immediately; Metal commits its batch
at wait. Tensor payload budgets exclude driver/module/allocator overhead and
separately bounded host transport scratch. This small profile does not extend
all 27 CPU operators to GPUs or supply in-place updates/autograd.

Check: `psionic/check.sh --only tensor-device`, with explicit `--metal` and
`--cuda` device harnesses, qualifies independent integer/format references,
every finite half/bfloat16 encoding, RNE boundary vectors, all dtype pairs,
strided transfers, completion/lifetimes, failure preservation and native
ASan/UBSan in debug/release. Numerical bounds/device behavior are recorded in
[chapter 6 verification](docs/verification/psionic-ch03b-2026-10-29.md).
`tensor-placement.coax` is gated by root-only mutation with zero survivors (#12698).

## Psionic tensor operators infer support and publish complete value results

`psionic/lib/tensor-ops*.coax` owns `CPU-f32-wide-views-v1`: 27 bounded CPU
operators with pure shape/dtype inference and explicit analytical value VJPs
for 25 of them. The machine-readable `psionic/fixtures/tensor-ops/operators.json`
records exact ranks/options, f32 values/masks, i64 indices/auxiliaries, CPU
backend and differentiation status. It does not widen chapter 4's old profile.
Operands reuse chapter 3's admitted signed-stride views and allocation epochs.

Forward work and direct VJP traversal pairs have separate 1,048,576-unit
bounds. Products/reductions use f64 and ordered compensation before checked f32
narrowing; FMA/fast-math are disabled. Empty identities, arithmetic domains,
last-update-wins behavior and stable first-index subgradients are explicit.
Only supported convolution stride one is admitted. Every logical operand is
finite, including unselected/overwritten values. Public values/indices or both
gradients publish only after all staging succeeds; arithmetic refusal may dirty
scratch but preserves all public outputs and returns zero counts.

C only observes address ranges, including metadata and integer buffers. Native
caller obligations include truthful aligned/living spans, immutable inputs,
exclusive access and fresh unpublished results. Registered tensors are replaced
through chapter 3's versioned scatter, and saved graphs must validate their
version tokens before a functional VJP. Returned gradients use logical input
coordinates; shared-backing/view accumulation and automatic tape integration
remain separate. No dtype promotion, general operator options, GPU execution or
large-model gradient throughput is inferred from this bounded CPU reference.

Check: `psionic/check.sh --only tensor-ops`; authored debug/release checks,
independent scalar and central-difference references for 38 cases in three
layouts, explicit tie conventions, actual aliases/work/domain/late-publication
refusals, native plain/ASan/UBSan and the exact book transcript. See
[chapter 5](docs/verification/psionic-ch003a-2026-10-29.md).

## Psionic CPU tensor views share one authoritative storage version

`psionic/lib/tensor-view.coax` adds a separate bounded borrowed-f32 view layer;
chapter 2's contiguous/nonempty contract is unchanged. Views have rank 0–4,
nonnegative extents, signed element strides, absolute origins and allocation
identity/epoch. Extents, absolute strides, nonempty logical element counts and
backing counts are bounded by 1,048,576. Empty tensors dereference no element.
Every public boundary re-admits metadata and proves all reachable offsets fit.
Writable layouts require a sufficient injectivity proof; broadcast views are
read-only, and interval alias queries conservatively retain possible overlap.

Gather/scatter validate exact owner/backing extents, capacities, finite selected
or source values and disjoint declared writable/read spans before any writes.
Refusal preserves all spans and returns zero written. Scatter increments the
single authoritative version exactly once on a successful nonempty write;
saved tokens detect any alias write and refuse retired/reused allocation epochs.
Empty writes do not increment; version overflow refuses before staging.
The C adapter only observes ranges, including the owner record. Caller-owned
storage, truthful valid/aligned extents, fresh identities/epochs, one live
record per allocation, mutation through this boundary and exclusive synchronous
access remain obligations. This is not automatic ownership, unforgeable native
handles, concurrency, a backward engine or device placement.

Check: `psionic/check.sh --only tensor-view`; independent native integer address
and uniqueness enumeration, actual aliases, finite-bit copying, short buffers,
zero-element null views and maximum-size transpose, plus debug/release native
ASan/UBSan and the exact book transcript. The dated record is
[chapter 3](docs/verification/psionic-ch002a-2026-10-29.md).

## Psionic tensor storage admits shapes before touching caller data

`psionic/lib/tensor.coax` owns contiguous binary32 shape/index/copy admission:
rank 0–4, positive active dimensions, zero inactive dimensions, a scalar count
of one, and at most 1,048,576 elements / 4,194,304 logical data bytes. Product
limits are checked by division before multiplication. Failed layout/index
results have zero payload fields; callers must inspect status.

The synchronous staged copy requires an exact logical source view and sufficient
disjoint destination/scratch capacities, including their declared tails. Every
source value must be finite; chapter 1's magnitude cap is not inherited. All
refusals precede any write and report zero written elements. Success preserves
source bits and unused writable capacity on the tested Apple LP64 CPU profile.
The shared native `psionic/platform/spans.h` observes address ranges; Coax owns
admission. Native callers still own pointer validity, truthful allocation
extent, alignment, lifetime and exclusive access during the call.

Check: `psionic/check.sh` runs the chapters' Coax debug/release checks and
zero-survivor authority mutation gates, independent native layouts/indices,
short allocations, aliases/non-finite representations and a maximum-size copy
in plain/sanitized debug/release builds, plus source-linked book/transcript
checks. See `docs/verification/psionic-ch02-2026-10-28.md`. Chapter 4 now adds
a separately qualified dense CPU profile. Autodiff and GPU execution remain
planned; these checks are bounded evidence,
not general memory safety or concurrent atomic publication.

## Psionic's first trainer publishes only completed bounded work

`psionic/lib/learn.coax` owns the one-parameter CPU model, its mean squared
loss/analytic gradient, fixed `1/8` updates, prediction and admission. Its
`#authority` checks cover 1–16 paired samples, 1–64 updates, two caller trace
buffers, and finite input/target/weight magnitudes at most 16. The native
adapter only observes span overlap. Input storage and the published loss
trace stay unchanged on refusal; scratch can contain partial work after an
update leaves the weight domain. C callers still own pointer validity and
lifetime. This is a bounded learning example, not tensor, autodiff or GPU
support, nor a claim that arbitrary admitted data has decreasing loss.

Check: `psionic/check.sh` runs authored checks and a zero-survivor mutation
gate, independent native oracles and real alias/non-finite/short-buffer cases
in debug/release under ASan/UBSan, and exact book source/transcript/status
checks. See `docs/verification/psionic-m0-2026-10-28.md` for evidence scope.

## Resident Parakeet binds one original model and publishes whole utterances

`psionic/platform/psionic-parakeet.h` owns one serialized engine per process.
Coax checks the pinned complete checkpoint/tokenizer hashes and all 723 tensor
names, shapes, dtypes and disjoint payload ranges before exposing model state.
Input is 320..327520 finite mono 16 kHz samples in [-1,1]. Model-specific
normalization excludes the centred STFT's extra physical column; the generic
spectral teaching profile is unchanged. Coax owns the frontend, encoder kernels,
schedule and TDT arithmetic; C performs file, memory, mutex and GPU effects.

A GPU request refuses when Metal cannot run; it never silently selects CPU.
Failed recognition leaves caller text and the previous successful token/frame,
feature and encoder snapshots intact. Inspection copies into caller storage;
the next call cannot mutate a borrowed result. Closing releases the model and
device resources. Empty text is valid; microphone consent, VAD, long-clip
segmentation and draft insertion remain the caller's explicit responsibilities.

The exact decoder's persistent pool has at most eight participants, including
the caller. Coax owns complete disjoint rows and preserves each compensated
sum's original bias/input/recurrent order. Every gate finishes before hidden
state changes. Host dispatch is serialized, partial thread startup uses the
observed smaller pool, and close joins workers before freeing their inputs.
The added thread-count query preserves the existing info-struct ABI. Native
O0/O2/ASan/UBSan bitwise and lifecycle checks plus the same 29-recording
reference replay qualify this optimization separately from the baseline.

Checks: focused model/frontend/text/launch-policy mutations, native O0/O2 and
ASan/UBSan API boundaries, and actual full Metal feature/encoder/token/frame/text
comparison against pinned NeMo on 29 frozen recordings. These finite checks
qualify the named offline Metal profile, not population accuracy, a complete
CPU encoder, true streaming or key-release latency. Evidence:
`psionic/docs/verification/parakeet-2026-11-02/README.md`.

## Streaming CLI capture publishes provisional snapshots and one guarded final

`openagents dictate --stream` is explicit Linux CUDA English RNNT adoption.
The default multilingual offline mode and `openagents.dictation.v1` retain
their identities. CPU, macOS, `--json`, terms and code formatting refuse before
capture. A separate helper avoids generated-C symbol collisions; native effects
copy one bounded model job into owned worker storage. The worker never prints
and never borrows the capture controller or caller stack.

`apps/shared/dictation-stream.coax` (`#authority`) copies only a current-ticket,
consented/active/ready held, trailing or frozen clip, at a bounded offset.
`dictate-stream-rules.coax` (`#authority`) owns one in-flight call, exact model
sequence, 2,560-sample batches, the 960,000-sample cap, current-ticket partial
and final eligibility, revocation and the 250 ms output-retry bound. Capture,
resampling/VAD, pre-roll/tail and final speech/ticket admission remain the
unchanged shared controller's. Backlog stays in its fixed clip buffer.

Stop drains that same model state and finalizes once. Partials are display-only;
the existing controller must admit the final before stdout publication.
Cancellation closes capture, revokes publication and ends the process without
waiting on a pending GPU job; its detached worker owns all its buffers and
cannot print a late reply. Output retries poll controls and are bounded; an
interrupted last line may be incomplete. Already published text cannot be
retracted. The new JSONL projection starts in
`proto/openagents/cli/dictation/v1/stream.proto` and
`docs/protocol/dictation-stream-v1.md`.

Checks: 78/78 flow/output and 25/25 live-copy mutants killed; actual CLI recorded
capture/recorder, controls, input/model refusals, no speech and undrained-output
checks; host ASan/UBSan speech and in-flight cancellation; existing offline CLI
regressions and protocol compatibility. Physical microphone/UI acceptance is
separate. Evidence: `docs/verification/dictate-stream-2026-11-03/README.md`.

## File transcription defaults to bounded local Parakeet

The ordinary `openagents transcribe FILE` selects the pinned Parakeet model;
legacy Psionic Whisper and whisper.cpp require explicit backend names. Missing
model/GPU/input failures never download a model or choose another backend.
`psionic/lib/parakeet/file.coax` owns exact 320..327520-sample windows, short-tail
redistribution, global resampling phase, TDT emission bounds and all writers.
At most 4096 windows cover every original resampled sample exactly once; no
model padding is passed off as real audio. Input WAVs must be complete.

File JSON is explicitly `openagents.parakeet.file.v1`; single-window metadata
retains its earlier top-level tokens/frames. Each nonempty independent window
is one subtitle cue. Frame emission is not acoustic word alignment. The input
mapping assumes immutable backing and grows in virtual extent; inference
scratch is fixed. Before final publication, failed/cancelled inference emits no
transcript. Output failure/cancellation during publication may leave partial
bytes and returns nonzero. Inspection dumps are a separate explicit file effect.
The model C ABI and its per-request limit are unchanged; this is not streaming.
Checks and finite original-weight/NeMo evidence:
`docs/verification/parakeet-file-cli-2026-11-02/README.md`.

## The public Pylon board verifies original events and labels live observation

`metaverse/web/pylon.coax` displays read-only Pylon state. Its private
C byte bridge passes the identical original event to the shared Coax
`landing-nostr.coax` reader: beacon projection requires the event ID,
BIP-340 signature, decoded-content SHA-256, provider binding, schema and
freshness checks. Activity requires the same original event verification.
No public Wasm export accepts an admitted flag or a projected machine.
Owner authorization, hardware claims and encrypted outcomes are not proved
by a self-signed beacon. The agent guide states these limits.

Kinds 26910/27010 are ephemeral. The board counts only live observations
from its opening time, for keys with an admitted beacon, with duplicate IDs
suppressed. Its bounded 64-ID window freezes explicitly when full; it never
evicts IDs and silently recounts replays. Expired/non-online beacons are
labelled offline. Newer generations cannot be replaced by older ones.
`pylon-policy.coax` is an authority-marked display-policy unit with a
zero-survivor mutation gate. `coax/web/tests/pylon_page.test.ts` exercises
the actual page Wasm and C bridge with independent signed fixtures, including
tampered signatures/content, invalid beacons, old activity and duplicates.
Desktop/phone page-start and golden checks cover `/pylon`; release smoke
also requires its Markdown guide and the verbatim audience join script.

## GGUF descriptors publish only after bounded structural admission

`gguf-v3-le-v1` (`psionic/lib/gguf.coax`) accepts little-endian v3, pinned
GGML layout IDs and explicit header/file/count/value budgets. Every dimension
product, encoded block size, aligned offset and payload end fits before use;
keys/names are unique, UTF-8 is valid, booleans canonical, ranges disjoint and
header padding zero. Zero-tensor upstream headers may omit final padding.
The immutable header owns borrowed strings. Public descriptor arrays change
only on success; separate scratch may change on refusal. C observes address
spans only. Reading structure does not authenticate or execute tensor bytes.

Check: `psionic/tests/check_gguf.sh --mutate --jobs 8` (CPU only, independent
struct oracle, pinned original headers, debug/release and ASan/UBSan).

## Tokenizer families and bounded Jinja retain their named profiles

`psionic/lib/tokenizer-families.coax` owns bounded ASCII BERT WordPiece and
T5 SentencePiece-style Unigram wrappers, plus normalized UTF-8 Unigram.
Immutable unique sorted pieces have explicit count/byte/ID/finite-score limits.
WordPiece rolls a failed word back to one unknown; Unigram maximizes score,
retains first-encountered ties and fuses adjacent unknown IDs. Original ASCII
normalization DATA is pinned; full Unicode BERT/T5 normalization and added-token
recognition are separate work. `chat-template.coax` admits its entire bounded
Jinja subset before rendering, never interprets message content, bounds loops,
condition depth and output, and refuses unsupported syntax even in inactive
branches. Value results own their storage; errors return zero written payload.

Check: `psionic/tests/check_tokenizer_families.sh --mutate --jobs 8`: CPU-only,
290 full original-vocabulary vectors, 12 independent Jinja outputs including
TinyLlama's actual template, debug/release and native ASan/UBSan.

## The byte bigram trains and generates under an explicit bounded CPU profile

`psionic/lib/byte-lm.coax` admits 2–4096 bytes, 1–64 full-batch SGD updates,
rate (0,64], complete 256x256 f64 tables and disjoint public/scratch/trace spans.
It trains from zero using only the training partition, normalizes gradients by
all transitions, and publishes only the completed table and loss trace.
Evaluation uses the full 256-byte softmax and finite logits in [-4096,4096].
Generation uses `splitmix64-top53-v1`, one seed/counter draw per byte, ascending
strict CDF buckets and a final residual bucket. Length and counter exhaustion
are checked before output writes. Licensed synthetic whole-document splits
are fixed and disjoint; their likelihood does not claim general language quality.
C observes spans only; Coax owns arithmetic and admission. Valid pointer/view
lifetimes and exclusive synchronous output access remain caller duties.

Check: `psionic/tests/check_byte_lm.sh --mutate --jobs 8` (CPU only): independent
full-table SGD/likelihood/sample capture, finite differences, real aliases,
debug/release, native plain/ASan/UBSan and exact book output.

## Learned byte BPE keeps training and inference boundaries identical

`psionic/lib/bpe-train.coax` owns `byte-bpe-nanochat2-u17-v1`: the pinned
nanochat two-digit regex over Unicode-17 properties, no normalization or added
tokens, and 256 byte IDs followed by at most 64 merge IDs. Highest overlapping
pair count wins, ties choose the lowest pair of IDs, and replacements are
disjoint left to right. No pair crosses a piece or document boundary.
Up to 16 documents / 4096 UTF-8 bytes and 64-byte expanded tokens are admitted;
late growth failure returns an empty model. PST5 packing validates rule order,
references and uniqueness, checks capacities/actual aliases before writes and
publishes only a completed table. The new encoder shares chapter 9's layout,
span reader and ranked BPE core, with its own explicit splitting profile.
Inputs/class tables retain immutable valid storage and recorded identities.
C observes spans and performs verification file effects only.

Check: `psionic/tests/check_bpe_train.sh --mutate --jobs 8` (CPU only): full
64-merge independent recount, exact persisted PST5, 147 Unicode/ID/byte round
trips, 20 tiny training traces, debug/release and ASan/UBSan.

## Psionic fleet results retain the selected identity and attempt

`psionic/lib/fleet/` is the chapter 25 opt-in loopback JSON adapter. A verified
fresh v1 beacon routes only an online free slot advertising the configured
exact decision identity and free terms. Held generations do not roll back;
a newer withdrawal removes the old route. Unknown unrelated services never
consume route slots. The bounded 32-coordinate history lives until restart.

A remote result publishes only after relay acceptance and full event
verification, NIP-44 opening, exact provider/buyer/job/request/attempt binding,
matching service identity/door, valid asked answer shapes and a live budget.
An older generation's result cannot replace a current attempt. Local fallback
is explicitly loopback, completely framed HTTP200, and validates the same
exact identity and answer contract. Stop does not start new fallback work.
No timeout or lost ephemeral event is represented as a completed decision.

The signing identity is fresh, random and test-grade, in memory only. Public
beacons remain signed provider declarations, not remote model attestation.
This does not approve production keys, public ingress, owner-auth beacons,
v2 groups, payments, receipts, durable retries or production provider trust.
C owns socket/lifecycle effects only; Coax owns the protocol and routing.
Check scope and actual commands: `docs/verification/psionic-ch20-2026-10-30.md`;
the host has its separate Mac/Linux sanitizer record.

## Global Pylon DLB routing eliminates beacon herds and preserves prefix locality

`psionic/lib/pylon/beacon.coax` and `psionic/lib/tpu/beacon.coax` (`#authority`)
admit and emit optional JCS-ordered slope and queue telemetry inside NIP-PYLON
`kind:30200` `meta` (`decode_tok_per_s`, `marginal_itl_us`, `prefill_queue_toks`,
`prefill_tok_per_s`, and `spend_state`) while preserving full `pb_read` v1
compatibility when absent; out-of-range, non-integer, or duplicate telemetry
fields fail closed with `PbCode.meta`.

`psionic/lib/fleet/dlb-route.coax` (`#authority`, zero allocation) scores
eligible online, spend-admitted, ZDR/trust/geo/price-compliant Pylons by exact
integer-microsecond Google DLB gradient cost plus network RTT and rolling strike
penalties (`ceil((q_j + (P - hit_ij)) * 10^6 / R_prefill_j) + L_est * marginal_itl_j + 2 * tau_ij + Penalty_err_j`),
crediting `hit_ij` from sticky session affinity or valid Chapter 192 salted
block advertisements. Homogeneous pools draw two distinct peers from verified
entropy (`DlbMode.p2c`); heterogeneous pools sample fixed-point Boltzmann
weights (`DlbMode.softmax`) with a nonzero health-recovery probe floor, while
`psionic/lib/fleet/runtime.coax` and `psionic/platform/fleet-host.c` retain
`mf_fallback` exact-identity loopback fallback.
Check: `./coax/bin/coax mutate psionic/lib/fleet/dlb-route.coax`,
`./coax/bin/coax test psionic/tests/dlb-route-checks.coax`, and
`psionic/check.sh --only mesh`.

## AdamW steps are admitted whole over a binary64 master copy

`psionic/lib/optim/adamw.coax` (`cpu-adamw-v1`) keeps parameters and both
moments in binary64. Groups cover the parameters exactly once, in order, at
most 16, each with lr in (0,1], betas in [0,1), eps in (0,1] and decay in [0,1]
with lr*decay < 1. Decay multiplies the incoming value before the moment step;
the step is bias-corrected with eps outside the root. Compute precision is
declared: binary32 compute admits only binary32-valued gradients and writes a
binary32 copy. Every element is computed and checked before any write: a
non-finite gradient or an unrepresentable result refuses, or under the skip
policy returns `skipped` and advances only the skip counter; views and the step
counter are otherwise unchanged. C observes spans only.
Check: `psionic/check.sh --only adamw`: independent oracle, resume at every
step, debug/release, zero surviving mutants, native ASan/UBSan.

## Checkpoints resume only into the experiment they name

`psionic/lib/data/pack.coax`, `psionic/lib/checkpoint/record.coax` and
`psionic/lib/checkpoint/resume.coax` (`psionic-resume-v1`). Only training
documents are packed; every document starts with the boundary token and no
target is a boundary. An epoch's order depends only on (seed, epoch), so the
data position is the cursor alone. A checkpoint is the versioned
little-endian `PSCK` record with its SHA-256; it resumes only when its
model, tokenizer, dataset and optimizer identities equal the run's, its
pointer names its revision and digest, and its cursor fits the dataset.
Every refusal writes nothing. The host publishes a record before its pointer,
each through a temporary file, fsync and rename, so a crash leaves the
previous pointer naming a whole record.
Check: `psionic/check.sh --only resume`: independent oracle, interrupted runs
bit for bit, zero surviving mutants, native crash-and-resume under ASan/UBSan.


## Psionic weight edits name an immutable base and publish a whole value result

`psionic/lib/weight-edit.coax` owns `weight-edit-f64-v1`: 1–4096 binary64
values within ±2^20, 1–32 unique named contiguous rank-0–4 tensors, and at
most 256 distinct expected-old/replacement edits. Shapes cover the complete
input in order. The semantic profile, names, canonical shapes and every
weight bit participate in a versioned SHA-256 encoding. Signed zero retains
its bits. Missing names, bad indices, duplicates, stale old bits, a foreign
base digest and nonfinite/out-of-profile values refuse before publication.

The source is immutable and successful output owns its fixed-capacity value
array. Refusal returns zero count, changed count, digest and payload; exact
inverse edits on the edited base restore the original digest. Names are
borrowed only during the synchronous call; callers retain valid immutable
views and exclusive source ownership for that call. The profile does not
provide in-place concurrency, original-model-sized overlays, GPU edits,
file publication, model provenance or quality/promotion authority.

Checks: chapter 253's focused Coax gate, entry-source zero-survivor mutation,
independent SHA-256/full-prefix decoder oracle and native nonfinite tests
under debug/release plain/ASan/UBSan. Recorded model proposals are exploratory
measurements, never deployment permissions; likelihood gains alone have
counterexamples with zero recovered answers. Evidence is in
`docs/verification/psionic-ch253-2026-11-02.md`.

## Constructed networks publish only complete bounded artifacts

`psionic/lib/construct.coax` owns `construct-relu4-f64-v1`: 1–4 inputs and
outputs, four ReLU units and an affine skip, row-major W,b,V,D,e. Checked
forward admits exact lengths, finite input within ±64 and finite weights
within ±2^20 before publishing owned output. The proposal parser admits only
a complete integer JSON array with coefficients within ±1024. Its five
named tensors use the immutable weight-edit identity. Refusals return zero
count and payload. The arithmetic core requires admitted immutable views.

`construct-program.coax` admits 1–24 postfix tokens per output, with explicit
stack arity and a step-produced bit for select. It returns a complete graph
or no graph. Existing gate lowering owns the compiled arithmetic; chapter
254's study preflights every integer intermediate within ±2^26 before running
actual weights. Readout coefficients count even when there are no hidden
gated layers. Parsing, identity and finite-case success confer no quality or
deployment authority. Evidence: `docs/verification/psionic-ch254-2026-11-02.md`.

## Bounded original-model weight windows

`psionic/lib/original-window.coax` owns `original-window-v1`, separate from
`weight-edit-f64-v1`. A window admits little-endian finite BF16/F32 bytes,
matrix dimensions 1–1048576 and a contained flattened span of 1–16384
coefficients. SHA-256 binds profile, trusted model/shard pins, name, shape,
offset, count, dtype and all source bits. Whole-shard authentication and
trustworthy pins remain caller obligations. Identity alone is not provenance.

Replacement requires the exact source identity/count and finite proposed
values within ±2^20. It rounds F64 to F32, then BF16 ties-to-even where
applicable, and returns owned complete bytes. Count is bytes; changed counts
encoded coefficients. Refusals publish zero payload/count/digests. Source
bytes never mutate; restoration binds the edited identity and original bits.
Decode/encode helpers and the study's matrix arithmetic require admitted
views; the public identity/apply boundary performs admission.

The original-model experiment patches only private idle GPU copies through a
test-only effect hook, restoring both original rows before candidate writes.
Any upload failure aborts before inference. It adds no serving patch API,
quality authority or automatic promotion. Same-digest carried observations
are explicitly identified and never counted as new trials. Scoring, finite
worksheet success and chapter-241 independent qualification stay distinct.
Evidence: `docs/verification/psionic-ch255-2026-11-02.md`.

The later Metaverse-dialogue study uses the same boundary for 32 final-MLP
expert-bias windows, restoring the complete original bias tensor before
each candidate upload. Its recorded dialogue and model-critic preferences
grant no game-state authority or serving promotion. Fixed-prefix numerical
equivalence, original parity, no-op/restoration and failures are recorded in
`docs/verification/verse-villain-2026-11-02.md`.

## Symbolic index and div/mod simplification for TvView, TiLaunch, and TgTemplate

`psionic/lib/tensor-view.coax` classifies admitted rank 0–4 `TvView` layouts and
broadcast-aligned operands (`tv_index_plan`, `tv_broadcast_index_plan`) into
five mutually exclusive index kinds (`TvIndexKind`: `contiguous`,
`broadcast_last`, `broadcast_row`, `pow2_strided`, `general_magic`) after
folding size-1 axes.

- **Exact 40-bit bounded magic division**: Because every admitted `TvView` and
  `TiPlan` bounds element counts and extents to `TV_LIMIT = 2^20`, every linear
  index `0 <= n < 2^20` and divisor `1 <= d <= 2^20` satisfies
  `n * r <= (2^20 - 1)^2 < 2^40` and `n * M < 2^60 < 2^63 - 1` for
  `M = ((1 << 40) + d - 1) / d` (`tv_magic`). Thus `(n * M) >> 40 == n / d` and
  `n - q * d == n % d` are exact with zero signed 64-bit overflow and zero
  runtime integer division or modulo instructions.
- **Precomputed `TiLaunch.meta[52..62]` contract**: `ti_lower` populates
  `meta[52..56]` with the output coordinate mode (`1` = pow2 bit-shifts,
  `2` = 40-bit magic multipliers) and per-axis constants, and populates
  `meta[57..59]` (operand A) and `meta[60..62]` (operand B) with fast-path tags
  (`1` contiguous, `2`/`3` broadcast-last pow2/magic, `4`/`5` broadcast-row
  pow2/magic, `6` pow2 strided, `7` general magic) while keeping `meta[63] = 0`
  and preserving `TiLaunch` C ABI layout.
- **Zero runtime integer div/mod in device kernels**: `tik_run` and
  `tik_run_fused` in `psionic/lib/tensor-ir-kernels.coax` dispatch fast operand
  reads via `tik_read_fast` (skipping coordinate decomposition completely for
  tags `1..5`) and decompose coordinates via `tik_coord` using shifts/masks or
  40-bit magic multiplies only, emitting zero integer `/` or `%` instructions
  in generated C, CUDA PTX, and Metal compute code.
- **Synchronized template index caching**: `TgIndexCache` in
  `psionic/lib/tensor-template.coax` caches precomputed `meta[52..62]` index
  plans per 4-slot LRU `TgCache` specialization (`tg_index_cache_install`,
  `tg_index_cache_get`, `tg_apply_cached_index`), clearing evicted slots via
  `tg_index_cache_evict` using `TgSelect.evict` so cached plans never outlive
  their template binding.

## Bounded rewrite & epilogue-fusion table (#14154)

`psionic/lib/device/fuse.coax` plans device fusion through a fixed-size,
priority-ordered declarative table (`FU_RULES`, `FU_RULE_COUNT = 9`, max chain
length 3) with zero recursion or heap allocation. Admission (`fu_check`)
accepts only unfused kernels (`0..4`, `7..11`), validates every buffer span
against `rows, cols in 1..65536`, and refuses any op that overlaps its own
inputs (`FuStatus.alias`). For every matched rule, `fu_decide_rule` uniformly
proves chain dataflow linkage (`link_slot` and `same_a`), pairwise disjointness
between all spans written by the chain and all inputs of the fused kernel
(`FuWhy.overlap`), and intermediate deadness (`!keep` and no overlap with any
later op input, `FuWhy.live`), emitting a deterministic `FuDecision` audit
record. On refusal, `fu_plan` keeps `ops[i]` and advances by one so shorter
overlapping rules (e.g. `FU_RMS + FU_SCALE` after refused `FU_ADD + FU_RMS +
FU_SCALE`) still apply cleanly.

`psionic/lib/device/fuse-kernels.coax` implements pure-f32 unfused and fused
kernels (`fk_bias_silu_add`, `fk_bias_gelu_add`, `fk_swiglu`,
`fk_transpose_bias_relu`, `fk_broadcast_add`, `fk_broadcast_mul`, and the
single-pass 128-thread cooperative tree reduction `fk_add_norm_scale`) with no
external libm calls so fused and unfused chains agree bit-for-bit on CPU and
CUDA (`--fmad=false`).

`psionic/lib/tensor-ir-fuse.coax` and `psionic/lib/tensor-ir-kernels.coax` preserve
`psionic/lib/tensor-ir.coax` admission, memory-slot reuse, and `ti_lower` unchanged, and add
`ti_fuse_plan` / `ti_lower_fused` / `tik_run_fused` over a 4-rule bounded table
(`TI_FUSED_ADD_RELU_ADD`, `TI_FUSED_ADD_RELU`, `TI_FUSED_MUL_RELU`,
`TI_FUSED_MUL_ADD`). Fusion requires exact single-use intermediate liveness
(`plan.last[mid_id] == next_id`, non-output, and no second read in
`last_node.b`) plus shape invariance across the fused span, lowering zero-copy
strided/transposed/broadcast `TiOp.view` operands directly via precomputed
zero-div/mod index plans (`meta[57..59]`, `meta[60..62]`, and `meta[43..45]`
for operand C) and `tik_read_fast` with bit-exact value and non-finite flag
parity.

## Psionic Cloud TPU Milestone 3 invariants (#14246)

- **Zero-Python runtime & vendored PJRT ABI**: `psionic/platform/tpu-host.{h,c}`,
  `psionic/platform/tpu-ergo-loader.{h,c}`, and `psionic/platform/ergo-tpu-serve.cc`
  speak directly to `libtpu.so` via vendored OpenXLA `pjrt_c_api.h` and
  `pjrt_c_api_layouts_extension.h` with zero Python runtime dependency.
- **Snake-torus physical device slot remapping**: On 2D/3D snake-ordered TPU
  topologies (`v6e-128` `8×16`, `v6e-256` `16×16`), `PJRT_LoadedExecutable_AddressableDevices`
  can reorder local devices relative to `PJRT_Client_AddressableDevices`. Both
  `pt_executable_replica_map` and `pt_execute_replicated_async` (inputs,
  outputs, and donated-buffer swaps) map each executable slot `k` to its exact
  matching `PJRT_Device*` client index via `pt_exec_slot_to_client_map`.
- **Zero-copy compiled-layout pinning**: `ergo-tpu-serve.cc` queries the
  primary executable's compiled MoE parameter layouts via
  `pt_executable_get_parameter_layouts`, uploads weights directly in that
  device layout, and pins all companion executables (`decode_b1`, `prefill_b64`,
  `prefill_b8`) to the identical layout string so zero extra HBM layout copies
  occur.
- **Lossless `2^6`-biased `f8E5M2` FP8-EP & exact F32 collective parity**:
  `psionic/lib/tpu/ergo-ep.coax` keeps MoE experts in lossless `2^6`-biased
  `f8E5M2` (`f8_ovf == 0` verified across all 63 MoE layers of `Amazon-FMR/Ergo`
  1.1T) with exact local F32 per-expert RMSNorm over full `H=8192`, unrolled
  63-layer static target verification + static MoE slicing, unrolled 5-layer
  static DSpark drafting, 2-leaf batched Block-2 `64:2` tree construction, and
  F32 collectives (`--bf16-ar` opt-in only) achieving 150/150 exact greedy
  parity vs `B=1` on live `v5p-256` (`335.23 tok/s`) and `337.19 tok/s` /
  `26.08 ms` live HTTP SSE TTFT on Trillium `v6e-128`.
- **Milestone 4 TPU Pylon Beacon & Spend-Guard (`psionic#1163`)**:
  `psionic/lib/pytorch-audit.coax` (`PaDevice.tpu`), `psionic/lib/pylon/beacon.coax`
  (`"tpu"` family & `[32, 96, 512]` GiB tier bands), and `psionic/lib/tpu/beacon.coax`
  (`#authority`, 0 surviving mutants) enforce conservative ceiling USD-cent
  accounting (`85%` drain -> `status="draining"`, `free=0`; `100%` stop ->
  `status="offline"`, `free=0`, HTTP `503` on `/v1/chat/completions`) and
  self-verify every emitted kind-30200 JCS payload through `pb_read == PbCode.ok`.
- **Complete Track 1 Sub-4-Bit Metal 4 Codec Coverage (`psionic#1163`)**:
  `psionic/lib/ergo/quant-recipe.coax` (`er_recipe_layer_qtypes`,
  `er_select_mac512_recipe`, 0 surviving mutants), `psionic/lib/ergo/metal-kernels.coax`
  (`er_moe_iq2xs`, `er_moe_iq4xs`, plus `qtype` 17 & 23 in `er_any_matvec_nb`,
  `er_mm_prefill_any`, `er_mm_moe_grouped`), and `psionic/platform/ergo-metal.c`
  execute all 8 Track 1 single-512GB-Mac recipes natively on Metal 4, verified
  against `#authority kq_decode` (`rel_l2 < 1e-5`) and 2-layer Ergo+DSpark
  `B=1 == B=8` greedy parity on Apple Silicon under ASan/UBSan.
- **Ergo Metal 4 Batched Prefill Ring Capacity & Dynamic-Range-Centered MMA32 (`#14245`)**:
  `psionic/platform/ergo-metal.c` enforces `local_ring_slots >= local_win + prefill_chunk + 64`
  before allocating local `SWA-512` BF16 KV rings so `er_qkv_prep_store` across a
  `B = prefill_chunk` Metal 4 `am_matmul_bf16` chunk never wraps over earlier
  positions' sliding window prior to `er_attn_gqa`, and `psionic/lib/ergo/metal-kernels.coax`
  centers every token's activation dynamic range at `max |x_t| == 64.0`
  (`er_prescale_fp16_nb` / `er_postscale_fp16_nb`) around `am_dot_q8_mma32_nb`
  (`simdgroup_half8x8`) so outlier RMSNorm / post-`ReLU^2` channels never overflow
  `FP16_MAX` (`65,504`).

## Quantized Olmicro Split-K FlashDecoding & FP32 GDN Recurrent State (#14272)

`psionic/lib/device/olmicro-fast-kernels.coax` (`#authority`) implements
symmetric 32-element block quantization (`om_q8_quantize_block`,
`om_q4_quantize_block`), 16-lane coalesced quantized decode projections
(`om_q8_matvec`, `om_q4_matvec`), 4x8 register-tiled `om_q8_gemm_tiled`
prefill, and two-stage online-softmax Split-K FlashDecoding
(`om_attn_splitk_part`, `om_attn_splitk_reduce`) for Olmicro's NoPE gated
full-attention layers across Metal, CUDA, and C. `psionic/lib/olmicro-sidecar.coax`
(`olmicro_fast_kernel_admit`) and both GPU drivers (`psionic/platform/olmicro-metal.c`,
`psionic/platform/olmicro-cuda.c`) enforce that even when linear weights are
quantized to `Q8_0` (`226.50 MiB` on `275M`) or `Q4_0` (`125.83 MiB` on `275M`),
all 8 Gated DeltaNet `[8, 256, 128]` recurrent state tensors and `conv1d`
histories (`8.38 MiB`) remain strictly 32-bit FP32 (`OlmicroShipStatus.narrow_ssm_state_refused`
for `ssm_state_bits < 32`) and chat mode deterministically refuses raw base
checkpoints lacking `chat_template` (`OlmicroShipStatus.base_model_chat_refused`).

## Qwen4 Hardware Topology, Zero-Tensor GGUF Inspection, Memory Estimator & P1–P6 Runtime Qualification (`psionic#1179`)

- **Multi-GPU topology, contention & driver admission (`psionic/lib/qwen4/hw-policy.coax`, `#authority`)**:
  `psionic-qwen4-serve --probe-hw` (`schema_version: 2`, preserving all v1 fields)
  classifies lone `0`/`N/A`-VRAM `arm64`/SoC NVIDIA devices (`GB10`, `GB200`, Tegra)
  as `memory_type = "unified"` bound to `75%` of `system_ram_mb` (or explicit
  `working_set_mb`), drops `N/A` phantom NPU rows and excludes secondary integrated
  iGPUs (`integrated_igpu = true`) when paired alongside discrete GPUs while
  preserving standalone high-GTT APUs (`gtt_mb >= 32768`), flags external VRAM
  contention (`vram_used > max(4096, vram_total / 10)` MiB) and discrete display
  margin (`max(256, 3% * vram_total)` MiB), and enforces NVIDIA driver floors
  (`>= 570` for Blackwell `sm >= 12.0`, `>= 535` for CUDA 12 `.ptxb` `sm_75..sm_100`).
- **Zero-tensor `< 50 ms` GGUF v3 header inspector (`psionic/lib/gguf-inspect.coax`, `#authority`)**:
  `psionic-qwen4-serve --inspect-gguf <path>` streams only the GGUF v3 KV and
  tensor-info header with `max_array_depth <= 64`, checked 64-bit arithmetic, and
  $O(1)$ fixed-width scalar array `fseeko` skipping (never `mmap`-ing or reading
  tensor payloads), classifying `chat`, `vision_projector`, `lora_adapter`,
  `embedding`, and `reranker` artifacts, mapping all 30 `LlamaFileType` codes, and
  emitting template SHA-256, `supports_tools`, and `thinking_mode`.
- **Inference memory estimator & runtime qualification (`psionic/lib/qwen4/{memory-budget,qualify}.coax`, `#authority`)**:
  `q4_mem_estimate` models hybrid `qwen4exp` (`Device_inf` excluding CPU-`mmap` PLE +
  optional MTP/mmproj + KV/QSA + GDN recurrent state + workspace, matching live
  `/health` `allocated_mb` within `<= 3%`) and dense/SWA GGUFs, distinguishing `fits`,
  `vram_contention_temporary`, and `insufficient_capacity`. `psionic-qwen4-serve`
  exposes content-free `GET /props`, `--chat-template-file`, `--lora` / `POST /v1/lora`
  (32-lane-aligned low-rank delta overlay restoring bit-exact `cosine == 1.000000`
  trunk logits on `unload` in `< 250 ms`), and deterministic `seed=7, temp=0`
  `--qualify-json` / `POST /v1/qualify` (`P1–P6` within a `90 s` monotonic budget).

## Server Security Hardening, Salted Prefix Isolation, `--zdr`, & `PSQ4ENC2` Encrypted Snapshots (`psionic#1193`)

- **Loopback `Host`/`Origin` admission & wildcard-free CORS (`psionic/lib/http-guard.coax`, `#authority`, 0 surviving mutants)**:
  `hg_host_ok` and `hg_origin_ok` enforce strict RFC 9110 `Host` and CORS `Origin`
  checks across `qwen4-serve.c`, `inkling-serve.c`, `ergo-tpu-serve.cc`
  (`ergo-serve.h`), and `deepseek-tpu-serve.cc` (`deepseek-v41-serve.h`). When bound
  to loopback, non-loopback `Host` headers (`Host: evil.example`) and untrusted or
  sandboxed `Origin` headers (`Origin: https://evil.example`, `Origin: null`) fail
  closed with `HTTP 403 Forbidden` before touching `sess_mu` or prefix caches.
  Wildcard `Access-Control-Allow-Origin: *` is forbidden; responses echo only the
  exact `#authority`-admitted `Origin` alongside `Vary: Origin` (with explicit
  comma-separated `--allow-host` and `--allow-origin` allowlists for named tunnels).
- **Per-tenant salted prefix isolation (`psionic/lib/cache-security.coax`, `psionic/lib/qwen4/prefix-lru.coax`, `psionic/lib/serve-pages.coax`, `#authority`, 0 surviving mutants)**:
  `cs_derive_tenant` derives distinct domain-separated HKDF-SHA256 tenant keys
  (`salt_id: u64` + 32-byte `enc_key`) from a 32-byte server master key plus any
  combination of `X-Psionic-Cache-Salt`, `Authorization: Bearer ...` (SHA-256-condensed
  in full when `> 240` bytes so long JWTs differing only in signature suffix never
  collide), and request-JSON `"cache_salt"`. `Q4PrefixSlot` (`q4_prefix_match_salted` /
  `q4_prefix_choose_slot_salted`), `SpPageTable` (`sp_match_salted`), Qwen4 `.q4p`
  disk cache filenames, and Inkling RAM + `.inkp` prompt caches isolate all prefix
  reuse strictly within equal `salt_id`: cross-tenant requests with identical token
  prefixes always observe `cached_tokens == 0` and cannot coalesce into, restore, or
  evict another tenant's snapshot.
- **`PSQ4ENC2` v2 authenticated `.q4p` encryption & `0700`/`0600` filesystem modes**:
  Persistent `.q4p` (`qwen4-serve.c`) and `.inkp` (`inkling-metal.c`) cache directories
  enforce `0700` permissions and `0600` atomic temp-file permissions (`open(..., O_CREAT|O_EXCL, 0600)`
  + `fchmod`). Under `--encrypt-disk-cache` or `--cache-master-key-file <path>`,
  `cs_seal_header` / `cs_seal_chunk` and `cs_open_header` / `cs_open_chunk` wrap `.q4p`
  snapshots in `PSQ4ENC2` (`48`-byte authenticated header + `4,096`-byte streaming
  `XChaCha20-Poly1305` chunks with fresh 24-byte OS CSPRNG base nonces, counter-XOR
  per-chunk nonces, and final-chunk flag `0x80` against truncation), restoring cold KV +
  GDN state bit-identically (`cosine == 1.00000000`) while failing closed atomically on
  wrong tenant key, wrong master key, plaintext v1 downgrade, or 1-bit tamper.
- **`--zdr` Zero-Data-Retention mode, bounded RAM TTL, & `< 50 ms` disconnect cancellation**:
  `--zdr` hard-disables all `.q4p`, `.inkp`, XLA compile-cache, teacher-logit, and
  JSONL capture disk reads/writes (`0` files touched), refuses `--capture-jsonl` /
  `--dump-top128-logits` at startup, enforces `--cache-ttl-sec` (default `3600 s` under
  `--zdr`), and zeroizes (`psionic_secure_zero`) evicted or expired RAM KV/GDN buffers.
  `inkling-serve.c` polls `sock_disconnected(fd)` on every decode step in both streaming
  and non-streaming modes, releasing `sess_mu` in `< 50 ms` on client disconnect.
- **Checks**: `./coax/bin/coax mutate` (`0` surviving mutants across `http-guard.coax`,
  `cache-security.coax`, `prefix-lru.coax`, `serve-pages.coax`), plus ASan/UBSan suites
  `psionic/tests/ir1_qwen4_security_test.c`, `psionic/tests/ir1_inkling_security_test.c`,
  and `psionic/tests/ir1_tpu_security_test.cc`.

## Zero-Python Peer Weight Streaming: Disjoint Multi-Host GCS Partitioning, TPU ICI Exchange, & BEP 52 Swarm Cold-Start (`psionic#1194`, IR2)

- **Disjoint multi-host shard & Engram bucket planner (`psionic/lib/tpu/shard-plan.coax`, `#authority`, 0 surviving mutants)**:
  `sp_plan_shards` (`LPT` greedy balance seeded by optional per-host Engram DRAM load)
  assigns every `SpShardRole.backbone` `.safetensors` shard to **at most one host**
  (`owner_host in 0 .. n_hosts - 1`) while assigning `-1` (`0` bytes read) to
  `SpShardRole.skip` shards (Vision `00001`, MTP `00044..00046`). `sp_plan_engram_buckets`
  partitions each `101.54 GB`, `24`-prime-bucket Host Engram table across up to `24`
  hosts (`3` prime buckets = `11.80 GiB` DRAM per host on `16`-host `v5litepod-64`,
  `0 B` TPU HBM), summed across all hosts via the existing `engram_ici_sum` ICI
  `all_reduce`. `sp_slice_1d` and `sp_expert_owner` define canonical `(tp_rank, ep_rank)`
  tensor slices across arbitrary PJRT snake-torus `replica_map` orderings.
- **BEP 52 `btmh` Range scheduler & corrupt-peer quarantine (`psionic/lib/ops/peer-seed.coax`, `#authority`, 0 surviving mutants)**:
  Reuses `@coax/bittorrent/merkle.coax` (`bt_piece_layer_hashes`, `bt_verify_piece`) to
  verify every downloaded HTTP `Range:` chunk on the fly against a Pylon-signed BEP 52
  `pieces_root` (`16 KiB` SHA-256 leaves) before any bytes enter host staging or PJRT
  upload. Corrupt or truncated peers are bitwise-quarantined (`ps_quarantine_peer`),
  retried cleanly from remaining unquarantined peers or GCS origin, and fail closed
  with zeroed output if no verified source succeeds (`GET /v1/swarm/shard/<name>` in
  `tpu-gcs-peer.c`, `deepseek-tpu-serve.cc`, and `ergo-tpu-serve.cc`).
- **Two-phase StableHLO ICI weight exchange & atomic fail-closed abort (`psionic/lib/tpu/stablehlo.coax`, `psionic/platform/tpu-deepseek-loader.c`)**:
  `tpu_emit_ici_shard_bcast` (`%is_sender` zero-mask + `stablehlo.all_reduce` sum +
  `stablehlo.maximum` error all-reduce) broadcasts replicated dense/router/norm/Engram-proj
  slabs across all replicas, and `tpu_emit_ici_expert_all_to_all` (`stablehlo.all_to_all`
  + `tensor<2xi32>` `[err_code, has_more]` max all-reduce) routes 16-byte self-describing
  `DsDistRecHdr` TP/EP slices across all `64` replicas with parallel per-device PCIe
  transfers (`DsPjrtIciCtx` is destroyed before final weight upload so steady-state HBM
  overhead is **`0 B`**). Any truncated, missing, or corrupt shard on any host propagates
  `global_err > 0` in one ICI collective so all hosts abort atomically without hanging.
- **Zero-Python POSIX/OpenSSL 3 multi-VIP GCS `Range:` client (`psionic/platform/tpu-gcs-peer.c`)**:
  Fetches GCE metadata OAuth2 tokens directly over HTTP and fans parallel TLS 1.3 `Range:`
  streams across up to `16` resolved `storage.googleapis.com` VIPs while preserving Linux
  `tcp_moderate_rcvbuf` (`6 MiB`/stream) auto-tuning (`SO_RCVBUF` override restricted to
  macOS `#ifdef __APPLE__`).
- **Parity & Live `v5litepod-64` Receipt (`psionic/tests/ir2_dist_loader_parity_test.cc`)**:
  - `0` differing bytes across all `96,085` tensors / `48` shards / `54` TPU HBM slots ×
    `64` replicas (`3,456 / 3,456` buffers) under `-Wall -Wextra -Werror -fsanitize=address,undefined`
    for both `bf16_dense = 0` and `bf16_dense = 1`.
  - Live `16`-host / `64`-chip Spot `v5litepod-64` (`us-east1-b`, PJRT `v0.119`) cold
    `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`510.31 GB`, `48` shards) directly from
    `gs://openagentsgemini-psionic-ergo-us/deepseek-v41-flash-1017`: **`cold_load_to_ready_s = 39.77 s`**
    (`55.87 s` total from cold process start including `2.54 s` `decode_b1` + `7.99 s`
    `prefill_c32` XLA compilation to HTTP `200` `/health`, down **`16.06×`** from
    `638.7 s` in `92c20ee3`; `HBM live = 8.75 / 15.75 GiB`), **`5 / 5` (`100%`)**
    `oa_shootout_v1.py` greedy parity tasks `PASS` at **`44.82–45.10 tok/s`** (`+14.3%`
    over `39.38 tok/s`), Spot slice deleted immediately (`Listed 0 items.`).

## Three-Digest `oa-desktop-bench` (`250` Tasks), Concurrent Ephemeral Sandbox Pool, & 5-Suite `ExposureLedger` Audit (`psionic#1181`, `psionic#1183`)

- **Three-digest Desktop coding benchmark authority (`psionic/lib/post-train/desktop-bench.coax`, `psionic/tools/oa-desktop-bench.coax`, `#authority`, 0 surviving mutants)**:
  `db_pin_suite` pins up to `512` coding cases (including `oa-desktop-bench`'s `250`
  tasks across `repo_multiturn`, `coax_authority`, `systems_c11`, `effect_ts`,
  `python_shell`, and `fault_recovery`, plus `oa-shootout-v1`'s `12` tasks) by three
  domain-separated SHA-256 digests `(cases_sha256, scorer_sha256, policy_sha256)`
  matched against independent Python `hashlib` vectors. `db_summarize_run` and
  `db_evaluate_promotion` separate `unscorable` dead-sandbox episodes from `0.0` model
  failures, compute mutually-solved tool-call and token efficiency, enforce per-category
  drop, wall-clock, prefix-cache, and `blk.40` MTP `avgAccept / draftK` floors, and
  delegate statistical promotion to Ch 240–241 (`ns_floor`, `vd_decision`).
- **Concurrent container/sandbox reset SLA & unscorable separation (`psionic/lib/post-train/sandbox-pool.coax`, `psionic/tools/oa-sandbox-pool.coax`, `#authority`, 0 surviving mutants)**:
  `sb_classify_episode` maps timeouts (`PROC_RUNNING`), `SIGKILL` (`137`), OOM, spawn/reset
  failures, and isolation faults strictly to `SbOutcome.unscorable_dead` (`advantage_weight = 0.0`,
  never `fail_0_0`), while `sb_audit_pool_batch` enforces `< 150.0 ms` max reset latency
  and `0` file/process/env/network egress leaks (`0.395 ms` max across `32` concurrent
  Linux rootless `unshare + overlayfs` workers; `16.37 ms` max across `32` concurrent
  macOS APFS `clonefile + sandbox-exec` workers).
- **Five-suite `ExposureLedger` & `pilot-v1` dataset auditor (`psionic/tools/oa-dataset-audit.coax`)**:
  `dbc_register_all_protected_suites` registers `Terminal-Bench 2.0`, `SWE-bench Verified`,
  `oa-shootout-v1` (`12`), and `oa-desktop-bench` (`250`) into a single `ExposureLedger`
  (`277` repos, `263` commits, `3,741` rolling 64-bit Karp-Rabin 13-grams, `0` cross-suite
  overlap) and verifies all `pilot-v1` shards (`38/38` SFT, `53/53` GSPO, `8/8` batch0)
  through `td_coalesce_dag`, Ch 136 token-only `td_audit_token_mask` (`check_proto_mask = true`),
  and `pd_pack_sequences` (`0` benchmark leaks, `0` hygiene or `<privileged_hint>` leaks).

## Skip-DRAM (`L1 <-> L3`) Chunked NVMe/GCS Hybrid State Cache, SSD `P/E` Endurance Guard, & Sticky-Until-Saturated Routing (`psionic#1196`, IR4)

- **Chained `2,048`-token block planner & SSD `P/E` endurance guard (`psionic/lib/l3-cache.coax`, `#authority`, 0 surviving mutants)**:
  `l3_hash_block` / `l3_hash_chain` compute chained salted SHA-256 block digests
  `block_id[k] = SHA256(model_weights_sha256 || quant_profile || tenant_salt || block_id[k-1] || tokens[k*2048 ..< (k+1)*2048])`
  so identical prefixes deduplicate safely within a tenant while isolating cross-tenant,
  cross-model, and cross-quantization states. `l3_admit_write` and the 432-byte
  SHA-256-authenticated 24-hour rolling ring (`PSL3RNG1`, `l3_ring_pack` / `l3_ring_unpack` /
  `l3_ring_record_write`) enforce `--l3-max-gib` (`8 GiB` Desktop, `64 GiB` Pylon) with LRU
  block eviction (`l3_pick_lru_victim`) and `--l3-max-write-gib-per-day` (`32 GiB/day`
  Desktop, `0` = unbounded cloud `tmpfs`/GCS), refusing writes on `--zdr`, `cache_prompt: false`,
  newly stepped tokens `< 2,048` (except shared system/tool prefixes `>= 512` written once),
  or rolling-24h `P/E` cap exhaustion. `l3_pick_sidecar_prune` retains the system-prompt
  sidecar plus the `2` most recent turn sidecars per conversation, automatically pruning
  superseded intermediate recurrent snapshots without rewriting append-only `.l3b` blocks.
  Mutation audit: `508 mutants, 500 killed, 0 survived, 8 marked equivalent`.
- **Skip-DRAM `L1 <-> L3` (`cap[1] = 0`) streaming runtime (`psionic/platform/l3-cache.{h,c}`, `psionic/platform/deepseek-l3-state.h`)**:
  Streams `.l3b` `2,048`-token blocks and `.l3s` recurrent/window boundary sidecars directly
  between `L1` GPU/TPU buffers and `L3` NVMe/`tmpfs`/remote `gs://` (`tpu-gcs-peer.c` parallel
  HTTP `Range:`) with zero host DRAM `L2` cache pool (`cap[1] = 0`) and full `IR1` `PSQ4ENC2`
  4,096-byte streaming XChaCha20-Poly1305 AEAD support (wiping partial `L1` spans to zero on
  any tag mismatch). Wired via `--l3-cache-dir`, `--l3-max-gib`, and `--l3-max-write-gib-per-day`
  across `qwen4-serve`, `inkling-serve`, `deepseek-tpu-serve`, and `ergo-tpu-serve`.
- **Sticky-until-saturated + power-of-two spillover & warm-up routing (`psionic/lib/serve-route.coax`, `#authority`, 0 surviving mutants)**:
  `RrPolicy.sticky_spill` routes requests to the longest-prefix-matching replica while its
  predicted queue delay `< sat_threshold_us` and spills saturated shared-prefix bursts onto
  unsaturated sibling replicas via deterministic power-of-two-choices (`P2C`). `warmup_window_us`
  caps newly joined `RrPhase.ready` replicas (`ready_age_us < warmup_window_us`) at `inflight < 1`
  until warmed. Under 133-request bursty 2-way parallel subagent shared-prefix traffic across
  `6` replicas, `sticky_spill` + `P2C` achieves **`P95 TTFT = 28,006 us`** vs `>= 55,000 us`
  for pure `affinity` and `63,027 us` for pure `least`. Mutation audit (`--changed origin/main`):
  `368 mutants, 368 killed, 0 survived`.
- **32K+ Kill + Cold-Restart `< 1.2 s` Bit-Exactness Receipts (`psionic/tests/ir4_l3_cache_test.cc`, `psionic/tests/ir4_live_metal_32k_gate.py`)**:
  - `psionic-qwen4-serve` (`Qwen4-35B-A3B-Q4_K_M` + MTP `K=2` on Apple M5 Max): `32,945`
    cached tokens (`16 × 2,048` blocks + GDN-30/QSA-11/PLE/MTP sidecar) restored after `kill -9`
    + cold restart in **`125.922 ms`** (`< 1,200 ms`), `248,320` full-vocab `float32` logits
    bit-exact (`memcmp == 0`, `cosine == 1.00000000`, `max_abs_diff == 0.0`).
  - `psionic-inkling-serve` (`Inkling-2-Mini-IQ4_NL` + DSpark on Apple M5 Max): `32,418`
    cached tokens (`15 × 2,048` blocks + SWA-512/DSpark sidecar) restored after `kill -9` +
    cold restart in **`160.107 ms`** (`< 1,200 ms`), `201,024` full-vocab `float32` logits
    bit-exact (`memcmp == 0`, `cosine == 1.00000000`, `max_abs_diff == 0.0`).
  - `deepseek-tpu-serve` (`Ds41L3StateEngine` `[2,8,14,20]` `FP4` `288 B/row` + `68 B/row`
    Indexer + `128`-window `FP8` + `comp_carry` + `EgHistory` + `DSpark` under `-Wall -Wextra -Werror -fsanitize=address,undefined`):
    `32,768` cached tokens (`16 × 2,048` blocks) restored cold in **`221.10 ms`** (local NVMe)
    and **`614.17 ms`** (stateless HTTP `Range:` DPA pull), `129,280` logits bit-exact
    (`memcmp == 0`, `cosine == 1.00000000`, `max_abs_diff == 0.0`).

## Cache-conscious multi-turn routing, in-place effort escalation, & quarantined cross-state projection (`IR6`, `#1198`)

- **Cache-state-aware multi-turn session routing (`psionic/lib/route.coax`, `#authority`, `cpu-f64-session-route-v2`, 0 surviving mutants)**:
  Preserves Ch 225 `cpu-f64-route-v1` unchanged and adds `9` `(model_id, effort_tier)` actions
  over `(context_tokens, cached_tokens_by_model, consecutive_failures, at_compaction_boundary)`.
  `rt_session_price` prices same-model `effort` upgrades at `uncached_tokens = delta_turn_tokens`
  (`0` switch RTT), mid-session cross-model switches at `full_context_tokens - target_cached + delta_turn_tokens`
  plus `cross_region_rtt_s`, and compaction-boundary handoffs (`at_compaction_boundary == true`)
  at `compacted_summary_tokens`. `rt_session_dr` and `rt_fit_session_thresholds` fit escalation
  thresholds by doubly-robust off-policy evaluation gated by Ch 243 k-fold CV and Ch 240/241
  noise-floor promotion (`494` changed mutants: `491` killed, `0` survived, `3` equivalent).
- **Two-stage agentic escalation & prefix-preserving `in_place_effort` (`psionic/lib/agent-escalate.coax`, `psionic/tools/oa-agent-escalate.coax`, `psionic/platform/qwen4-serve.c`, 0 surviving mutants)**:
  Stage 1 runs local `Qwen4-35B-A3B` at `reasoning_effort = "medium"` (`think_budget = 1,024`);
  Stage 2 escalates in-place on `Qwen4-35B-A3B` to `reasoning_effort = "high"` (`think_budget = 4,096`,
  `max_tokens >= 16,384`) on first compiler (`E0xxx`, `clang -Werror`), test, mutant, truncation,
  or duplicate `edit_file` failure while anchoring tokens `0..N_prev` at `anchor_effort`
  (`in_place_effort: true` / `X-Psionic-Anchor-Effort`) and saving canonical Snapshot-B IDs for
  100% resident `GDN + QSA` prefix-cache continuity; Stage 3 (`>= 2` consecutive subtask failures)
  emits a `< 2,048`-token diagnostic brief (`at_compaction_boundary = true`) to `Ergo 1.1T`
  (`.coax`/`#authority`) or `DeepSeek-V4.1-Flash @ medium` (C11/numeric) and strips `<think>`,
  `<｜DSML｜>`, and `<tool_call>` markup before re-entry (`359` mutants: `345` killed, `0` survived,
  `14` equivalent; live Apple M5 Max Metal 4 `oa_shootout_v1`: `11/12 = 91.7%` `pass@1`,
  `97.53%` local prefix-cache hit rate, `0.00%` Pylon spend, Ch 241 `passed / beyond_floor`).
- **Quarantined semi-orthogonal cross-state projection (`psionic/lib/cross-state-proj.coax`, `#authority`, 0 surviving mutants)**:
  `csp_fit` / `csp_apply` fit Procrustes / Ridge Jacobi SVD semi-orthogonal `W_rot` + RMS
  rescaling (`< 50 MB`, `<= 4,096` unsupervised calibration rows). Every projected state carries
  `approx-proj-v1`; `csp_can_enter_prefix_lru` unconditionally returns `false` and
  `csp_admit_cache_entry` refuses both `exact_prefix_lru` and `ch195_exact_replay`.
  `csp_promotion_gate` rejects zero-training `Qwen3.5-0.8B -> Qwen4-35B-A3B` projection across
  `4K`, `16K`, and `32K` Metal 4 runs (`0/12` vs `12/12` native exact retention; `ch17_failed` +
  `retention_below_floor`), keeping `approx-proj-v1` unpromoted and quarantined (`419` mutants:
  `405` killed, `0` survived, `14` equivalent; receipt:
  `psionic/docs/post-training/ir6-escalation-and-projection-receipt.md`).

## Multi-slot continuous batching, `DPA x Wide EP` TPU execution, & batch-aware online LMS `SpeculationController` (`IR3`, `psionic#1195`)

- **Iteration-level continuous batching, chunked prefill, & shared-prefix group fork (`psionic/lib/serve-batch.coax`, `psionic/lib/batch-coax.coax`, `psionic/platform/batch-scheduler.{h,c}`, `#authority`, 0 surviving mutants)**:
  `cb_live_open`, `cb_live_submit`, `cb_live_abort`, `cb_live_plan_prefix_fork`, and `cb_live_step`
  schedule `1..32` resident decode/prefill slots with decode-first TPOT budgeting (`max_step_tokens` +
  `target_tpot_ns`, chunked prefill `256..512` tokens), tenant virtual-time fair share (`vtime_q16`),
  immediate `POLLHUP` socket-disconnect slot & KV reclamation (`retiring_head` ticket isolation in
  `batch-scheduler.c`), and `>= 64`-token shared-prefix group fork (`cb_live_advance_prefix`).
  Mutation audit (`--changed origin/main`): `432 mutants, 430 killed, 0 survived, 2 marked equivalent`;
  `batch_scheduler_test.c` passes 16-client concurrent invariance, `POLLHUP`, and prefix-fork checks
  under `-Wall -Wextra -Werror -fsanitize=address,undefined`.
- **Batch-size-aware online LMS/EMA `SpeculationController` (`psionic/lib/spec-control.coax`, `#authority`, 0 surviving mutants)**:
  `sc_open`, `sc_observe`, and `sc_choose` maintain per-concurrency-bucket (`N = 1..32`) EMAs of base
  verify latency `D(N)`, marginal per-draft-token cost `gamma(N)`, and per-position conditional
  acceptance `a_1..a_K` across `none`, `ngram_lookup`, `mtp`, `dspark`, and `dflash2`, selecting
  `(source, K*)` maximizing `(1 + sum_{j=1}^K prod_{i=1}^j a_i) / (D(N) + K * gamma(N) + T_draft)` and
  throttling model drafters `K* -> 0` (retaining zero-compute `ngram_lookup` when profitable) as active
  batch `N` saturates tiles. Mutation audit (`--root-only`):
  `222 mutants, 219 killed, 0 survived, 3 marked equivalent`.
- **`DPA x Wide EP` (`DEP`) Cloud TPU admission & serving (`psionic/lib/tpu/deepseek-admit.coax`, `psionic/lib/tpu/deepseek-v41-graph.coax`, `psionic/platform/{deepseek,ergo}-tpu-serve.cc`, `#authority`, 0 surviving mutants)**:
  `dsa_admit_hbm_dep` verifies `B = 1..32` `DPA x Wide EP` (`dpa_ways * tp_attn == ep_ways`,
  `b_local = ceil(B / dpa_ways)` local KV/indexer/carry slots per `DPA` replica + pod-wide `EP` MoE
  `all_to_all` / `all_reduce`) against per-chip HBM bounds (`109` changed mutants: `109 killed, 0 survived`);
  `deepseek_v41_graph_test` and `psionic-{deepseek,ergo}-tpu-serve --max-slots 1..32` pass under ASan/UBSan.
- **Local Metal 4 & CUDA (`sm_89`) multi-slot continuous batching receipts (`psionic-{qwen4,inkling}-serve --max-slots 1..8`)**:
  - `psionic-qwen4-serve` (`Qwen4-35B-A3B-Q4_K_M` on Apple M5 Max Metal 4 + `sm_89` CUDA PTX):
    ASan/UBSan `B = 1` vs `B = 4` vs `B = 8` fixed-order profile `4/4` (`100%`) and `8/8` (`100.0%`)
    bit-exact, tiled `BF16` `matmul2d` `4/4` (`100%`) at `B = 4` and `255/256` (`99.61% >= 99.5%`)
    single-step top-1 agreement at `B = 8`, `0` cross-slot canary bleed, `426` prefix-fork saved tokens,
    clean `POLLHUP` slot reclaim; Release `-O2` aggregate decode throughput **`87.36 tok/s` (`B = 1`) ->
    `128.28 tok/s` (`B = 4`, `1.47x`) -> `198.80–200.25 tok/s` (`B = 8`, `2.28x–2.33x >= 2.2x`)**.
  - `psionic-inkling-serve` (`Inkling-2-Mini-IQ4_NL` on Apple M5 Max Metal 4 + `sm_89` CUDA PTX):
    ASan/UBSan `B = 4` `4/4` (`100.0%`) and `B = 8` `8/8` (`100.0%`) bit-exact, `0` cross-slot bleed,
    `147` prefix-fork saved tokens, clean `POLLHUP` slot reclaim; Release `-O2` aggregate decode
    throughput `77.70 tok/s` (`B = 1`) -> `86.75 tok/s` (`B = 4`) -> `100.43 tok/s` (`B = 8`, `1.29x`).

## In-process `OACI v1` Tier 1 confidential inference, GPU slot zeroization, owner-first Request Tiers, & shared-serving cache isolation (`RFC-002`, `psionic#1213`)

- **In-process `OACI v1` (`openagents.oaci.v1`) 14-step fail-closed admission, `OA3E` Tier 1, & signed `blind_usage` (`psionic/lib/oaci.coax`, `psionic/lib/oaci-kem.coax`, `psionic/lib/oaci-sign.coax`, `psionic/platform/psionic-serve-security.h`, `psionic/platform/qwen4-serve.c`, `#authority`, 0 surviving mutants)**:
  - `oaci_admit_pre_decrypt` enforces Steps 1–8 strictly pre-decryption before touching any secret key: schema/version/bucket/policy checks (`bad_envelope` 400), `AtLevel >= min_tier` & intact posture (`posture_insufficient` 503), monotonic `±300s` clock + expiry (`stale_request` 400), bounded 600s anti-replay ring cache (`replay_duplicate`), exact bit-for-bit `model_merkle_root` & `lora_sha256` match (`model_mismatch` 409), `max_tokens`/`prompt_token_bound` bounds (`bound_exceeded` 400), `OA3E` suites `0x0201`/`0x0202` + mandatory `OA3E_FLAG_HW_PSK` (`0x0004`) on Tier `>= 2` + small-order Curve25519 & NIST P-256 on-curve rejection (`invalid_kem` 400), and authenticated `SHA-256(aad)` match (`aad_mismatch` 400).
  - `oaci_seal_request_tier1` / `oaci_open_request_tier1` implement `OA3E` suite `0x0201` (`X25519 + ML-KEM-768 + SHA3-256 transcript + BLAKE3-Keyed combiner + BLAKE3-DeriveKey K_req/K_resp/K_commit/N_resp_prefix + XChaCha20-Poly1305`); `oaci_admit_post_decrypt` collapses all Steps 10–13 content/binding/trait/prompt-bound/isolation failures to opaque `content_unsupported` (400); `oaci_seal_resp_chunk` / `oaci_open_resp_chunk` enforce deterministic `256 B` / `1024 B` / `256 KiB..4 MiB` zero-padded framing with per-chunk nonces `N_resp_prefix(16) || be64(k)`; `oaci_blind_usage_digest` + `oaci_sign_blind_usage` / `oaci_verify_blind_usage` sign and verify canonical `"openagents.oaci.usage.v1"` receipts under P-256 ECDSA (`oaci_binding_v2_digest` computes `"openagents.att.v2"` bindings).
  - `psionic-qwen4-serve` mounts `GET /v1/oaci/keys` and `POST /v1/oaci/chat/completions`, decrypting strictly into a scoped arena volatile-wiped on every exit path and returning padded sealed chunks + `encrypted_usage` + signed `blind_usage`.
  - Mutation audits (`--root-only --native`): `oaci.coax` (`1516` mutants: `1474` killed, `0` survived, `42` equivalent), `oaci-kem.coax` (`257` mutants: `231` killed, `0` survived, `26` equivalent), `oaci-sign.coax` (`29` mutants: `28` killed, `0` survived, `1` equivalent).
- **Mandatory GPU slot-retirement zeroization (`ps_zero_slot_kv_and_act` in `psionic/platform/metal-host.{h,m}`, `psionic/platform/qwen4-metal.c`, `psionic/platform/qwen4-cuda.c`, `psionic/platform/qwen4-engine.h`)**:
  - `ps_zero_slot_kv_and_act` enqueues Metal `MTLBlitCommandEncoder fillBuffer:range:value:0` (`pm_zero_buffer`) on Apple Silicon and `cuMemsetD32Async` + stream sync (`pc_fill` / `pc_sync_stream`) on CUDA across all retired QSA KV/indexer slabs, recurrent states (`gdn_ssm`, `gdn_conv`, `ple_conv`, `mtp_h_nextn`), and scratch activation/logit buffers (plus volatile host wipe) on every confidential completion, error, cancel, or `zdr_mode` reset.
- **Owner-first Request Tiers & shared-serving cache isolation (`psionic/lib/serve-pages.coax`, `psionic/lib/qwen4/prefix-lru.coax`, `psionic/lib/cache-security.coax`, `#authority`, 0 surviving mutants)**:
  - `LOCAL (2) > TRUSTED (1) > MESH (0)` priority with monotone lower-only peer tier capping (`pg_cap_peer_tier`), bounded `16:1` anti-starvation aging (`pg_tier_effective_rank`, never aging behind a peer's own tier), `local_kv_reserve_percent` (`0..90%`, `pg_tier_can_allocate`), and strict tier-ordered KV/prefix eviction `MESH -> TRUSTED -> LOCAL` (`pg_tier_pick_evict_victim`, `q4_prefix_plan_save_tiered`).
  - `cs_derive_scoped_tenant`, `cs_l3_filename_v3`, and `cs_seal_header_v3` / `cs_open_header_v3` (`PSQ4ENC3`, version 3) mix host-assigned non-spoofable `(membership_scope_id, request_tier, private_flag)` into HKDF-SHA256 L1/L3 keys and unlinkable 32-hex `.q4e3` filenames with zero token IDs on disk.
  - Mutation audits (`--changed origin/main --native`): `serve-pages.coax` (`123` mutants: `109` killed, `0` survived, `14` equivalent), `prefix-lru.coax` (`109` mutants: `103` killed, `0` survived, `6` equivalent), `cache-security.coax` (`349` mutants: `327` killed, `0` survived, `22` equivalent).
  - End-to-end C verification: `./psionic/platform/qwen4-build.sh` builds cleanly with `-Wall -Wextra -Werror`, and `psionic/tests/oaci_tier1_and_request_tiers_test.c` passes under `-fsanitize=address,undefined` proving live loopback `OA3E` Tier 1 completion + 14-step rejections, `0` non-zero bytes in all retired KV/recurrent/scratch/logit buffers, Request Tier scheduling/aging/reserve/eviction, and `0` cross-scope/cross-tier/`@private` cache hits.

## Cryptographic `#1216` PQ Worker Manifests, VRF Micro-Batch Proofs & Signed `Ch 274` V2 Promotion Receipts (`psionic#1255`, `SEC-04`)

- **Fail-closed W5 DiLoCo worker verification (`psionic/lib/post-train/diloco-quarantine-policy.coax`, `psionic/lib/post-train/diloco-quarantine-sign.coax`, `psionic/platform/qwen4-tpu-train.cc`, `#authority`, 0 surviving mutants)**:
  - `psionic-qwen4-tpu-train --mode diloco-outer` rejects raw CLI boolean trust flags (`--diloco-worker-sig`, `--diloco-worker-vrf`) and requires trusted Ed25519 + post-quantum (`ML-DSA-65` / `SLH-DSA-SHA2-128s/128f`) public keys plus a 32-byte round `--diloco-vrf-seed`.
  - Every worker `.safetensors` adapter must verify against a detached `#1216` `psionic-tensor-manifest-v1` `.psig` sidecar (`dqs_verify_safetensors_pq`, checking both Ed25519 and PQ signatures plus per-tensor SHA-256 digests) and a 192-byte signed `PSIONIC_W5_VRF1\0` 4-coordinate VRF micro-batch opening (`dqp_vrf_draw_4`, `dqs_verify_vrf_proof`, `dqp_admit_vrf_replay`); missing or tampered proofs fail closed with `PA_VERDICT_STRIKE` (`bad_signature` / `vrf_replay_mismatch`).
- **Signed `Ch 274` V2 Quarantine promotion receipt (`psionic/platform/qwen4-tpu-serve.cc`, `#authority`, 0 surviving mutants)**:
  - `POST /v1/v2/promote` rejects raw caller `"quarantine_passed": true` booleans (`403`) and requires a dual-signed (`Ed25519` + `FIPS-204 ML-DSA-65`) `PSIONIC_CH274_PROMOTE_V1` receipt verified against `--v2-quarantine-ed25519-pk`, `--v2-quarantine-mldsa65-pk`, live `v2_theta_f32` `SHA-256`, `gates_mask == 0x3F`, MoE-LoRA Gate 2/3 thresholds, step window, and TTL (`dqs_verify_v2_promote_receipt`, `dqp_admit_v2_promote`).
  - Mutation audit (`--root-only --native`): `diloco-quarantine-policy.coax` (`208` mutants: `207` killed, `0` survived, `1` equivalent).

## Kernel-Backed macOS Metal & Swap Admission Guard + Mode S2 Layer-Slice Residency (`openagents#14688`)

- **Non-bypassable Metal & APFS swap admission gate (`psionic/lib/metal-guard.coax`, `psionic/platform/metal-guard.{h,generated.c}`, `psionic/platform/metal-host.m`, `#authority`, 0 surviving mutants)**:
  - Every `pm_alloc`, `pm_alloc_unset`, and `pm_wrap` (`>= 64 MiB` cumulative process total) calls `#authority` `mg_admit_alloc` before allocating `MTLBuffer` storage:
    1. **Cross-process heavy slot lock (`>= 4 GiB` cumulative):** Acquires non-blocking kernel `flock` (`LOCK_EX` on `/tmp/psionic-metal-heavy.lock` when `stage_slots == 1`; `LOCK_SH` on `/tmp/psionic-metal-heavy.lock` + `LOCK_EX` on `/tmp/psionic-metal-heavy-slot-{0..N-1}.lock` when `PSIONIC_METAL_STAGE_SLOTS=2..4`), automatically released by XNU on process exit/kill or when `pm_free` drops live process Metal bytes below `4 GiB`.
    2. **APFS swap-disk safety floor:** Refuses allocations with `PM_MEMORY` when `/System/Volumes/Data` has `< 35 GiB` free (`24 GiB` un-bypassable hard floor via `mg_clamp_min_swap_bytes`), preventing XNU `no paging space` / `swap exhaustion` deadlocks.
    3. **Unified RAM watermark & stage-share cap:** Refuses allocations when `(host_wired_bytes + host_compressor_bytes + req_bytes) > 78%` of `hw.memsize` (`82%` un-bypassable hard ceiling via `mg_clamp_ram_pct`) or when `proc_after > ram_limit / stage_slots`.
    4. **`MTLResidencySet` (`m4_res`) pin cap:** Stops pinning buffers into `m4_res` above `60%` of `recommendedMaxWorkingSetSize` (`mg_should_pin_residency`), detaching `m4_res` and falling back to per-batch `useResources` so overflow buffers remain pageable.
  - Mutation audit (`--changed origin/main --native`): `metal-guard.coax` (`175` mutants: `155` killed, `0` survived, `20` equivalent).
- **Mode S2 (`--layer-start` / `--layer-end`) slice-scoped GPU residency (`psionic/platform/qwen4-metal.c`)**:
  - `wrap_gpu_weight_regions()`, `f32_weights_buf`, per-layer tensor binding, `init_turbo_weights()` (`Q4S4`/`Q6S4`/`HC Q8S4` repacking), and `n_qsa_all` / `n_gdn` stateful cache allocations strictly bind active slice layers matching `mg_layer_in_slice(il, layer_start, layer_end, n_layer, n_layer_all)` (plus `tok_embd` only when `layer_start == 0` and `output*` only on the final stage), halving 2-stage Mode S2 GPU memory on Apple Silicon while preserving bit-exact `[0..20)+[20..40) == [0..40)` parity.

## NVIDIA Confidential Computing Runtime Hygiene (`psionic#1267`)

- **Self-contained NVML CC/PPCIE auto-detection, pageable host staging, `%globaltimer`, and `CUDA_DISABLE_PTX_JIT=1` guard (`psionic/platform/cuda-host.{h,c}`)**:
  - `pc_is_confidential_compute()` and `pc_parse_cc_override()` honor `PSIONIC_FORCE_CONFIDENTIAL_COMPUTE` (`1/true/yes/y` vs `0/false/no/n`, failing closed with `PC_ARGUMENT` in `pc_open()` on invalid values) and auto-detect Confidential Computing or Multi-GPU Protected PCIe via `nvmlSystemGetConfComputeSettings` (`nvmlSystemConfComputeSettings_v1`), falling back on `NVML_ERROR_NOT_SUPPORTED` to `nvmlSystemGetConfComputeState`. All `cuda-host.c` CC helpers have zero symbol dependencies on `cuda-cc-worker.c` so standalone `cuda-host.c` builds remain self-contained.
  - When CC is active, `pc_host_alloc()` (and `qwen4-cuda.c`, `deepseek-cuda.c`, `nemochonk-cuda.c` host staging) allocates 64-byte-aligned pageable host memory instead of pinning scarce SWIOTLB bounce pages via `cuMemAllocHost`.
  - `pc_record_globaltimer()` launches an embedded multi-arch `.ptxb` 1-thread `mov.u64 %rd2, %globaltimer` CUBIN (`sm_75/80/86/89/90/100/103/120`), wired into `PC_PASS_PROF` (`cuda-host.c`) and online speculative cost calibration (`qwen4-cuda.c`, `deepseek-cuda.c`) so TEE telemetry never relies on `cuEventElapsedTime`.
  - `{qwen4,dflash2,deepseek,nemochonk}-cuda-build.sh` pack native CUBIN slices across supported TEE SM architectures (`sm_89`, `sm_90`/`sm_90a`, `sm_100`/`sm_103`, `sm_120`), and `pc_verify_no_ptx_jit()` fails closed (`PC_COMPILE`) on any PTX/NVRTC JIT fallback when `CUDA_DISABLE_PTX_JIT=1` is set.
- **Dedicated `PcAsyncD2HWorker` (`psionic/platform/cuda-cc-worker.{h,c}`, `psionic/tests/cuda_cc_worker_test.c`)**:
  - Runs blocking CC bounce-buffer D2H readbacks on a dedicated worker thread and private non-blocking `PcStream` (`src_ready` `CUevent` handoff -> `cuMemcpyDtoHAsync` -> unconditional `cuStreamSynchronize` before cleanup/completion signaling, draining all accepted items on destroy), wired into `qwen4-cuda.c`, `deepseek-cuda.c`, and `nemochonk-cuda.c` (`s_moe` routing/latent D2H overlapped with `s_main` mixer + shared experts).

## Qwen4 Hyper-Connection Carried Next-Gate Fusion (`hc_combine_norm_gate`, `psionic#1268`)

- **`#authority` carried next-gate fusion (`psionic/lib/qwen4/hc.coax`, 0 surviving mutants)**:
  - `q4_hc_combine_norm_gate` fuses previous-sublayer stream combine (`res_hc[t, c] += 2 * sigmoid(gate_in[t, c]) * block_out[t]`, falling back to `normed_prev @ w_inject_prev^T` when `!has_gate_in`), per-stream `RMSNorm(dim = 2048)` into `xn_out`, and next-sublayer `gate_out = (1 / hc) * (xn_out @ next_w_inject^T)` (`[T, 4]` FP32 = `16 B/row`, skipped when `!has_next_inject` on `output_hc`), refusing invalid shapes, insufficient work scratch, NaN/Inf/overflow, or aliasing outputs without partial writes, with 0-ULP bit-identity to unfused `q4_hc_mix` + `q4_hc_combine` + `q4_hc_grouped_norm`.
- **Pure-Coax Metal 4 & CUDA `.ptxb` kernels + `[260, 8192] -> [256, 8192]` wave-tail elimination (`psionic/lib/qwen4/kernels.coax`, `psionic/lib/qwen4/kernels-cuda.coax`, `psionic/platform/qwen4-metal.c`, `psionic/platform/qwen4-cuda.c`)**:
  - `q4k_hc_combine_norm_gate` (`31 KiB <= 32 KiB` threadgroup SRAM), `q4k_hc_combine_norm_gate_t8_128` (`128` TGs, `0.5 KiB` SRAM across all M5 Max cores for `T = 1..8`), and `q4_hc_combine_norm_gate` (`512` threads/CTA, `OA_LB(512, 2)`, `4 * T` multi-CTA stream-parallel dispatch with zero-spin last-arriver L2 reduction, `8,980 B` smem on `sm_89`/`sm_120a` and `8,992 B` on `sm_90a`, `64` regs on `sm_89` / `56` regs on `sm_90a` / `62` regs on `sm_120a`, `0` B stack/spill, `gate_ctrl` CUDA-Graph early exit) compute `gate_out` in-SRAM/warp across `F32`, `BF16`, `Q8S`, and M5 symmetric `I4B` with 0-ULP parity, ping-ponging non-aliasing `[max_batch, 4]` `gate_in` / `gate_out` buffers (`hc_inj_a_buf` / `hc_inj_b_buf` on Metal, `d_hc_inject` / `d_hc_inject_b` on CUDA) and slicing `hc_*_down_inject` from `260` rows to exact power-of-two `256` rows (`0` separate `w_inject` launches on split checkpoints and `4` instead of `5` 64-row GEMM tiles on M4 `verify_mm`), while guarding BF16 HC fusion against `is_mxfp8` / `is_nvfp4` / `is_fp8` repacked tensors and preserving `Q4K_MOE_HC_COMBINE_RING` writes in `q4_flush_pending_moe_combine`.
- **Check**: `./coax/bin/coax test psionic/lib/qwen4/{hc,kernels,kernels-cuda}.coax --pkg coax=coax/lib`, `./coax/bin/coax mutate psionic/lib/qwen4/hc.coax --changed origin/main --pkg coax=coax/lib` (`126` mutants: `126` killed, `0` survived), and `psionic/platform/qwen4-build.sh`.

## Single-CTA Warp-Match MoE `route_permute_prepare` & Warp-Per-Token MoE Finalize (`psionic#1269`)

- **Coax CUDA warp-match, ballot, indexed shuffle, & bit intrinsics (`vendor/coax` `2210cbb757`, `coax/lib/compute/mma.coax` `#authority`, `0` surviving mutants)**:
  - `cu_match_any_sync`, `cu_ballot_sync`, `cu_shfl_sync_f32`, and `cu_shfl_sync_s32` enforce warp convergence (`is_shfl_primitive` / `CU_warp_sync`), with `cu_match_any_sync` typed non-uniform (`false`), `cu_ballot_sync` typed uniform (`true`), and `cu_shfl_sync_{f32,s32}` checking uniformity of `src_lane` (`args[1]`) only while allowing lane-varying `v` (`args[0]`); `cu_ffs` and `cu_popc` preserve argument uniformity (`22` mutants: `22` killed, `0` survived).
- **CUDA-only kernel isolation (`psionic/lib/qwen4/kernels-cuda.coax`, `psionic/lib/deepseek/cuda-kernels.coax`, `psionic/platform/{qwen4,deepseek}-cuda.c`)**:
  - `cu_*` warp intrinsics live strictly in `kernels-cuda.coax` and `deepseek/cuda-kernels.coax` (never in `deepseek/gpu-kernels-common.coax`, which is `#load`ed by `metal-kernels.coax`, and never inside shared `DSK_COUNT` in `deepseek-gpu-core.h`), preserving clean `psionic/platform/deepseek-metal-build.sh` builds on macOS.
- **1-CTA (`1024`-thread) `q4_route_permute_prepare` & `ds_route_permute_prepare` (`<= 14 KiB` shared memory, zero inter-kernel launches)**:
  - Uses `cu_match_any_sync` + `cu_ffs` + `cu_popc` across 32 warps (`4` passes of `1024` slots = up to `4,096` token-expert slots and `<= 510` local experts) with owned threadgroup arrays (`14,336 B <= 16 KiB` smem) and an L2-hot `[]u16` `scratch_before` view for `(chunk, bucket)` counts, producing bit-identical `offsets[num_experts + 1]`, `src2dst[numel]` (preserving `< 0` inactive sentinel ranks), optional `table` gather (`raw < 0 -> raw + table_size`), weight scaling, and grouped MMA tile metadata in a single CTA launch.
- **Warp-per-token `q4_moe_finalize_warp_per_token` & `ds_moe_finalize_warp_per_token` (`256` threads = 8 warps/CTA, dynamic `slice_y` saturation `min_warps = 2048`)**:
  - Normalizes negative or out-of-range `src2dst` entries to `-1`, gathers active `(permuted_idx, weight)` slots via `cu_ballot_sync(permuted_idx != -1)` + `cu_ffs` + `cu_shfl_sync_{s32,f32}` in deterministic LSB-to-MSB lane order using 128-bit `cu_ldg_u32x4` vector loads, writes exact zeros when a token has zero active local experts, and supports both standalone FP32 output (`hc == 0`) and Qwen4 4-stream HC gated residual combine (`hc == 4`).
- **Register, zero-spill, & live RTX 4080 (`sm_89`) + `sm_90a` verification**:
  - `ptxas -v` on `sm_89` and `sm_90a`: `ds_route_permute_prepare` (`36`/`38` regs, `14,336 B` smem, `0` stack, `0` spill), `ds_moe_finalize_warp_per_token` (`62`/`64` regs, `0` stack, `0` spill), `q4_route_permute_prepare` (`36`/`38` regs, `14,336 B` smem, `0` stack, `0` spill), `q4_moe_finalize_warp_per_token` (`60`/`62–64` regs, `3,072 B` smem, `0` stack, `0` spill).
  - CPU `#test` (`18/18` in `deepseek/cuda-kernels.coax`, `42/42` in `qwen4/kernels-cuda.coax`) + live RTX 4080 GPU bit-exact parity (`0` ULP diff across `T ∈ {1, 4, 8, 32, 64, 256, 512}`); live RTX 4080 speedups: **`1.66x–1.69x`** (`20.82 -> 12.33 us` at `T=4`, `25.59 -> 15.13 us` at `T=64`) on Qwen4 (`dim=2048, topK=8, E=256, hc=4`) and **`3.29x–4.56x`** (`39.81 -> 8.74 us` at `T=4`, `-31.08 us/layer`) on DeepSeek (`dim=7168, topK=8, E=256`).

## Declarative `model_defaults` Catalog, Hybrid Prefix-Cache Lock Receipts & `LayerDoneCounter` Fences, Unified `/server_info` + `/health_generate` + `max_new_tokens=0` + Tiered Cache Telemetry, and 10×10 LOO Parity Gate (`psionic#1272`)

- **Declarative hardware-matched `model_defaults` catalog (`psionic/lib/model-defaults.coax`, `psionic/configs/model_defaults/{qwen4_exp,deepseek_v41,nemochonk}.json`, `#authority`, 0 surviving mutants)**:
  - `md_load_catalog_file`, `md_score_entry`, `md_select_entry`, and `#export_c` `md_resolve_catalog_c` enforce `schema_version == 1`, globally unique entry `id`s, mandatory non-empty `reason` strings, flag safety (`--flag` keys with string/number/`true` values only; path/network/auth flags and `false`/`null`/`[]` values refused), non-merging highest-specificity selection (`+1` `model_type`, `+1` `tp_size`, `+1` per `quantization` leaf, `+1` per `gpu` field), fail-loud startup on top-score ties naming both entry IDs and files, and explicit CLI flag precedence (`--model-defaults-dir`, `--disable-model-defaults`).
  - Mutation audit (`--changed origin/main`): `820 mutants, 814 killed, 0 survived, 6 marked equivalent`.
- **Hybrid KV + recurrent prefix cache lock receipts, multi-unit demand eviction, checkpoint levels, & `LayerDoneCounter` load-back fences (`psionic/lib/qwen4/prefix-lru.coax`, `psionic/lib/l3-cache.coax`, `psionic/platform/l3-cache.{h,c}`, `#authority`, 0 surviving mutants)**:
  - `q4_prefix_inc_lock` returns a typed `Q4PrefixLockReceipt` (`anchor_slot`, `full_kv_delta`, `swa_delta`, `gdn_slot_delta`, `swa_floor`) consumed by `q4_prefix_dec_lock` in deterministic release order (`GDN -> SWA -> FULL KV`); `q4_prefix_plan_evict_demand` plans multi-unit `(full_kv, swa, gdn, slots)` eviction honoring owner-first Request Tiers (`MESH -> TRUSTED -> LOCAL`); `--hybrid-cache-checkpoints-level` (default `2`) retains GDN recurrent checkpoints at fork points and request endpoints while pruning shallow interior checkpoints (`q4_should_retain_gdn_checkpoint`, `q4_prune_interior_gdn_checkpoints`).
  - `l3_fence_init`, `l3_fence_complete_layer_block`, `l3_fence_layer_ready`, and `l3_fence_all_ready` (`PsionicLayerDoneCounter` + `psionic_l3_restore_fenced`) signal per-layer readiness as soon as all NVMe/host blocks of layer `l` complete (`ir4_l3_cache_test.cc` passes pipelined Layer-0 wakeup + `PSQ4ENC2` fenced restore under ASan/UBSan).
  - Mutation audits (`--changed origin/main`): `prefix-lru.coax` (`328 mutants, 314 killed, 0 survived, 14 marked equivalent`), `l3-cache.coax` (`53 mutants, 53 killed, 0 survived`).
- **Unified `/server_info` (`/get_server_info`, `/props`), `/health_generate?timeout_ms=`, `max_new_tokens=0`, & tiered cache/retraction telemetry (`psionic/platform/{qwen4-serve.c,deepseek-v41-serve.h,deepseek-serve.cc,deepseek-tpu-serve.cc,nemochonk-serve.h}`)**:
  - `GET /server_info` (`/get_server_info`, `/props`) serves a strict superset of legacy `/props` with `active_backend`, `capacities`, `capabilities` (`strict_tools`/`structural_tag`/`external_corpus` truthful `false` until `#1273`), `model_defaults`, and `cache_stats`.
  - `GET /health_generate?timeout_ms=` preserves query parameters prior to path truncation, returning `200` (`idle` 1-token isolated scratch forward pass or `active` GPU step-heartbeat progression with zero user prefix-cache mutation), `504` (`wedged`), or `503` (`unhealthy`).
  - `max_new_tokens=0` (`max_tokens=0` / `max_completion_tokens=0` / `max_output_tokens=0`; explicit `< 0` -> `400`) runs full prompt prefill and commits reusable prefix cache state while executing `0` decode steps (`finish_reason: "length"`, `/v1/responses` `output: []`), emitting `cached_tokens_details: {device, host, l3}` (`device + host + l3 == cached_tokens`) and `meta_info.num_retractions` across non-stream, SSE usage chunks, and `/v1/responses` `response.completed`.
- **10-run Leave-One-Out statistical parity gate (`psionic/lib/post-train/quarantine-gate.coax`, `psionic/tools/oa-quarantine-gate.coax`, `#authority`, 0 surviving mutants)**:
  - `qg_eval_loo_parity_10x10` (`oa-quarantine-gate.coax --loo-parity`) evaluates 10 candidate vs 10 reference stochastic rollouts per prompt against the exact leave-one-out reference mean pass-rate distribution and `0.05` top-K logprob floor.
  - Mutation audit (`--changed origin/main`): `197 mutants, 192 killed, 0 survived, 5 marked equivalent`.

## Breakable Prefill CUDA Graphs & `PcGraphSharedOutput` Logits Sharing (`psionic#1270`)

- **Segmented `PcBreakableGraph` (`psionic/platform/cuda-breakable-graph.{h,c}`, `psionic/platform/cuda-host.{h,c}`, `psionic/tests/cuda_breakable_graph_test.c`)**:
  - `cuda-host.{h,c}` exposes self-contained low-level graph/pool primitives (`pc_capture_end_ex`, `pc_capture_abort`, `pc_empty_cache` via `cuMemPoolTrimTo`, `pc_trim_graph_mem` via `cuDeviceGraphMemTrim`, `pc_device_ordinal`) with zero symbol references to `cuda-breakable-graph.c`, preserving standalone single-file `cuda-host.c` builds.
  - `PcBreakableGraph` (`linked` into `{qwen4,dflash2,deepseek}-cuda-build.sh`) warms the body twice (`pc_breakable_is_warming()` keeps persistent recurrent/KV caches untouched), trims unused stream-ordered scratch via `pc_empty_cache()` prior to `cuStreamBeginCapture` / `cuGraphInstantiateWithFlags`, records dense/HC/MoE projection waves into `PcGraph` segments sharing a process-wide reference-counted `PcGraphPoolLease` (retiring released pool IDs on `refcount -> 0`), and interleaves eager break callbacks (`pc_breakable_eager`) writing directly into caller-owned stable device buffers (`0` bridge copies) while keeping `#1267` CC `PcAsyncD2HWorker` / `%globaltimer` strictly outside captured segments (`pc_breakable_cc_async_allowed()`).
  - Wired into chunked prefill in `qwen4-cuda.c` (`QWEN4_NO_PREFILL_GRAPH=1` A/B override; `s->prefill_breakable_graph` initialized after `s->use_cuda_graph` resolution on primary sessions as well as slot clones) and `deepseek-cuda.c` (`DS_NO_PREFILL_GRAPH=1` A/B override); verified on ASan/UBSan mock suite (`macOS` + `Linux x86_64`), RTX 4080 (`sm_89`, `1.68x` launch speedup, `0` diff bytes), and AMD SEV + NVIDIA CC RTX PRO 6000 Blackwell (`sm_120`, `8.94x` 4-segment/160-kernel CC launch speedup, `0-ULP` 35B `q4km-v15` `pp6144`/`pp65536` + `--qsa-parity-test` + `MTP`/`DFlash2` `--mtp-parity-test` parity across `42` segments / `1,110` nodes).
- **Single-buffer per-device `PcGraphSharedOutput` logits aliasing (`psionic/platform/cuda-breakable-graph.{h,c}`, `qwen4-cuda.c`, `deepseek-cuda.c`)**:
  - Allocates one reference-counted `[max_verify_rows, max_vocab]` FP32 logits buffer per device and binds leading `[0 .. bucket_rows * vocab)` slice views across Qwen4 (`primary_logits`, `verify_graphs`, `mtp_init_graphs`, `dflash_logits` / `dflash_draft_graph`, `prefill`: `48.31 MiB` saved across `12` `248,320`-vocab buckets on `11.37 MiB` shared buffer) and DeepSeek V4.1 (`verify_logits` / `stage_graphs` + `dspark_draft_logits`: `12.82 MiB` saved across `8` `129,280`-vocab buckets on `2.96 MiB` shared buffer, including `2.47 MiB` `dspark.base_logits_buf` coalescing), deduplicating bucket tags and reporting exact per-bucket and total VRAM saved (`0` diff bytes verified on `sm_89` and `sm_120`).

## Mode-Gated `<tool_call>` `tools[].strict` / `structural_tag` Constrained Decoding & Named External N-Gram Corpora (`psionic#1273`)

- **`Q4ToolTagSchema` / `Q4ToolTagState` mode-gated automaton (`psionic/lib/qwen4/constrained-decode.coax`, `#authority`, 0 surviving mutants)**:
  - `q4_tt_init`, `q4_tt_reset`, `q4_tt_add_tool`, `q4_tt_add_param`, `q4_tt_add_structure`, `q4_tt_add_trigger`, `q4_tt_step`, `q4_tt_can_finish`, and `q4_tt_jump_forward` keep `<think>...</think>` and assistant prose 100% unconstrained under `tool_choice: "auto"` while enforcing Qwen4 native XML `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` (`chat-encode.coax:392` + `tool-parse.coax`) and explicit `structural_tag` `{begin, schema, end, triggers}` inside tagged regions.
  - Composes a shared `JsSchema`/`JsState` graph (`inkling/json-schema.coax`) for typed non-string parameter values (`integer`/`number`/`boolean`/`object`/`array`/`null` + nullable `anyOf`/`oneOf` unions) and string `enum` literals, zero-entropy scaffolding jump-forward (`=` BPE canonical holdback + `<tool_call>`/`</tool_call>` special-token preservation), `tool_choice` (`"auto"`, `"none"`, `"required"`, named), `parallel_tool_calls`, and lossless `DFlash2`/MTP draft-block prefix validation/truncation (`q4_cd_exec_close_cb` across `sp.phase >= 2`).
  - Mutation audit (`--changed origin/main`): `1640 mutants, 1614 killed, 0 survived, 26 marked equivalent`.
- **Request validation & truthful `/server_info` capability flags (`psionic/platform/qwen4-serve.c`)**:
  - Parses `tools[].function.strict` (`/v1/chat/completions`), `tools[].strict` + flat `tool_choice` (`/v1/responses`), `parallel_tool_calls`, and top-level or `response_format` `structural_tag`, returning HTTP `400 Bad Request` (`invalid_request_error`) on conflicting constraints (`strict`/`required`/named tools vs `json_schema`/`json_object`/`grammar`/`structural_tag`), malformed tool JSON Schema, absent `tool_choice` tool name, or empty `tools` with `tool_choice: "required"`.
  - Guards all `#1273` Coax bundle symbols behind `#ifdef QWEN4_HAS_COAX_BUNDLE` with C11 fallbacks so standalone direct-include test suites compile cleanly; flips `/server_info` (`/get_server_info`, `/props`) `capabilities.strict_tools = true` and `capabilities.structural_tag = true` when `cd_n_vocab > 0` under `QWEN4_HAS_COAX_BUNDLE`, and `capabilities.external_corpus = true` when initialized.
- **Named, removable, background-loaded external N-gram corpora (`psionic/lib/qwen4/ngram-ast-draft.coax`, `psionic/platform/qwen4-serve.c`, `#authority`, 0 surviving mutants)**:
  - `q4_corpus_plan_documents` and `q4_corpus_pack_append` (`89 mutants, 86 killed, 0 survived, 3 marked equivalent`) enforce token budgets (`default 262144`, cap `--corpus-max-tokens` `default 2097152`), `file_path` over-budget refusal (`400`), whole-document truncation (`truncated`, `documents_loaded`, `documents_total`), and `-1` document-boundary sentinels.
  - Exposes `POST /v1/corpus/add` (`/add_external_corpus`, returning `409 Conflict` `corpus_load_in_progress` on concurrent loads and refusing `file_path` under `--zdr`), `POST /v1/corpus/remove` (`/remove_external_corpus`), `GET /v1/corpus/list` (`/list_external_corpora`), `POST /v1/cache/flush` (`/flush_cache`), and backward-compatible `POST|GET /v1/workspace-context` (`"corpus_id": "workspace"`). Background loader pthreads tokenize without holding `sv->mu`, commit atomically between engine steps into `ServerState.ext_corpora` independent of `Q4PrefixSlot`/L2/L3 so corpora survive prefix-cache flushes/evictions, feed `SuffixDrafter` + `DFlash2` hybrid speculation, and join cleanly on shutdown.
- **CUDA `Q4_S4` trunk-repack + `sm_90`/`sm_120` raw-buffer release guards & `DFlash2` slot reservation (`psionic/platform/qwen4-cuda.c`, `psionic#1273`)**:
  - Fused `Q4K_QSA_QKV_Q4S4`, `Q4K_SHEXP_GU_*_DP4A`, `Q4K_MMA_BF16_*`, and DP4A dispatches require live `.dev != 0` (and yield to native `sm_120` MXFP8/NVFP4 or `sm_90` FP8 when converted and `q4_release_raw_dev` has freed raw GGUF/`Q4_S4` buffers under `QWEN4_FORCE_TRUNK_REPACK=1`), preventing null-device-pointer MMU faults; `qwen4_session_open_slot` reserves `dflash_slot_claimed` for `slot_max_ctx >= 256` batch slots rather than the `64`-token `/health_generate` scratch probe, and `qwen4_step_mtp_dflash` guards `d_mtp_h_nextn` / `d_ring_trunk_hc` when `--mtp` is absent.
  - Live AMD SEV + NVIDIA CC RTX PRO 6000 Blackwell (`sm_120`, `1435.10 GB/s`, `314.17 TFLOPS`) 35B `q4km-v15` + `DFlash2` E2E: `21/21` HTTP `400` validation checks, `0` malformed tool calls across strict `/v1/chat/completions` & `/v1/responses` SSE + `structural_tag`, `+36.4%` N-gram corpus lift (`195.52 -> 266.62 tok/s`, `ngram_accepted: 4 -> 137`) across `/v1/cache/flush`, and `1.5667x` (`230.47` vs `147.10 tok/s`, `830.9 ms` vs `1163.7 ms` P50 across `6` interleaved `ctl -> cand -> ctl` waves) strict tool-call speedup under `--zdr`.

## Meta Muse Glimmer 1.5 (`muse-glimmer`) 30B Dense + DFlash-2 `B=16` Apple Metal 4 Sidecar (`openagents#14847`)

- **Hybrid SWA/Global topology, RoPE regimes, & KV budget authority (`psionic/lib/glimmer/config.coax`, `#authority`, 0 surviving mutants)**:
  - Enforces the 52-layer `[SWA-2048 × 3, Global × 1] × 13` schedule (`39` SWA layers with `NORM` adjacent-pair RoPE `theta = 10000`, `13` Global layers at `L % 4 == 3` with conditional `NoPE` when `gl_global_nope != 0` or `NEOX` split-half RoPE `theta = 1000000` when `0`), `n_head = 32`, `n_head_kv = 4` (`head_dim = 128`), `rms_eps = 1e-5` (main) / `1e-8` (`Q4_K` DFlash-2), `logits_softcap = 30.0`, and bounded DFlash-2 `B = 16` (`K <= 15`) non-causal block-diffusion masks.
  - Mutation audit (`--changed origin/main`): `231 mutants, 231 killed, 0 survived`.
- **Apple M5 Neural Accelerator `int8 × int4b_format` (`GK = 128`) & NVIDIA CUDA TensorCore Parity, Fused Projections, GQA Flash-Decoding, `PM_M5_WT_I4B` Prefill, & Hybrid `B=128` `SuffixDrafter` + `DFlash-2` (`psionic/lib/glimmer/{metal,cuda}-kernels.coax`, `psionic/platform/{metal-host.{h,m},glimmer-metal.{h,c},glimmer-cuda.c,glimmer-serve.h,glimmer-{,cuda-}build.sh}`, `openagents#14893`–`#14898`)**:
  - Repacks GGUF `Q4_K` weights across 8 worker threads (`~1.9s`, immediate `munmap`, `0` extra disk bytes) into fused row-concatenated Apple M5 `int4b_format` (`GK = 128`, `has_dmin = 1`, `13.83 GiB` Trunk pack vs `16.14 GiB` at `GK = 32`) and CUDA `Q4B` tensors (`[wq;wk;wv;w_gate]` `[8704, 6656]`, `[w1;w3]` `[39936, 6656]`, DFlash-2 `[wq;wk;wv]` `[6144, 6656]` with zero-copy `[wk;wv]` sub-views), dispatching `gl_gemv_i4b` / `gl_q4b_dp4a_1` (`T = 1`), `am_matmul_i8_i4_gk128` / `gl_q4b_dp4a_b8` / `gl_mma_i4b_64x16` (`B <= 16` decode with adaptive `K in {7, 15}`), and double-buffered `PM_M5_WT_I4B` / `gl_mma_bf16_64x64` (`n_tok > 16` prefill & `B <= 128` suffix verification).
  - Fuses post-sublayer RMSNorm + residual add + DFlash-2 `[2, 14, 26, 38, 50]` tap capture + next-layer pre-RMSNorm + dynamic `INT8` quantization (`gl_postnorm_res_prenorm_i8`), interleaved `[w1;w3]` `SwiGLU -> INT8` (`gl_swiglu_f32_i8`), zero-SRAM `gl_attn_trunk_decode_gqa` (`256` threads, `0` barriers, `GL_ATTN_SPLITS = 16/32`) + fused `gl_attn_trunk_reduce -> INT8` for long-context `B <= 16` decode alongside GQA-grouped `gl_attn_trunk_flash_m5` / `gl_attn_trunk_flash_cuda` prefill, zero-initialized SWA & DFlash-2 KV caches with `64`-token-aligned `df_min_pos` (`0` boundary `0.0 * NaN` hazards), 256-lane tournament `gl_logits_softcap_topk` (`write_logits = 0` in greedy/draft), and single-command-buffer GPU `gl_dflash_chain_select`.
  - Bundles `#authority` `psionic/lib/qwen4/ngram-ast-draft.coax` (`0` surviving mutants) into `psionic-glimmer-serve`, exposing `POST /v1/prefix-prewarm` + 4-slot `<= 512 MiB` `GlStateSnap` LRU, `POST /v1/corpus/{add,remove}`, `GET /v1/corpus/list`, `POST /v1/workspace-context`, `POST /v1/cache/flush`, `capabilities.external_corpus = true`, monotonic `: oa-status` SSE prefill/decode heartbeats, and adaptive slow-start (`15 -> 63 -> 127`) `gl_metal_step_ext_drafts` so non-copy prose avoids `B = 128` false-positive stalls while verbatim workspace edits scale up seamlessly.
  - Live Apple M5 Max verification: `774.5–806.3 tok/s` (`49.2 TFLOPS`) cold 3.1K-token prefill, `70.3 ms` (`44,651 tok/s` effective) prewarmed Turn-1 TTFT, `41.9 tok/s` prose decode (`21.18 tok/s` `T=1`), `93.4–124.6 tok/s` ATEM tool-call decode, and **`141.1 tok/s` overall (`214.4 tok/s` code emission, `avg_accept = 14.76`)** multi-turn TypeScript refactor decode (`5.2x–7.9x` over P0 baseline) with `0`-byte greedy diff vs `--no-dflash`.

## Coax `#18`–`#24` Verification Rollout: Gatekeeper Splits, `coax.trust.v1`, Check Cache, `#requires`/`#ensures`/`old(...)`, `#ref_of` Twins, `#stack_bound`, & `--notes --json` (`psionic#1274`)

- **Heuristic (`#effects(computes, reads, traps)`) vs. `#authority;` Gatekeeper separation & Reference-Twin codecs (`coax#18`, `vendor/coax` `65055ad`)**:
  - Tunable scoring curves and continuous thresholds live in non-`#authority` companion modules (`psionic/lib/qwen4/decoder-heuristics.coax`, `psionic/lib/{deepseek,ergo}/quant-heuristics.coax`, `psionic/lib/{draft-length,kernel-search,bpe-train}-heuristics.coax`) while safety invariants (`>= 8-bit` trunk, `>= 16 GB` VRAM admission, signed `QzCard`, Tier-3 5-subsystem rollback, ring bounds) stay in zero-survivor `#authority;` gatekeepers (`decoder-harness.coax`, `{deepseek,ergo}/quant-recipe.coax`, `draft-length.coax`, `kernel-search.coax`, `bpe-train.coax`). `gguf.coax` and `boundary-codec.coax` enforce Reference-Twin `#forall` round-trip, truncation, and head/tail canary checks (`0` surviving mutants).
- **Deterministic `coax.trust.v1` receipts, OACI `openagents.att.v2.trust` binding, cold sidecar releases, & `--notes --json` build gate (`coax#19`, `coax#20`, `coax#24`)**:
  - `psionic/platform/coax-notes-gate.sh` (wired across all 33 `psionic/platform/*-build.sh` scripts) enforces zero error diagnostics under `--notes --json`, honors `PSIONIC_COLD_VERIFY=1` (`COAX_CHECK_CACHE=0` / `--no-check-cache`) for release archives (`psionic/platform/sidecar-release.sh`, `INVARIANTS.md` Rule 3), and emits `<binary>.trust.json` (`coax.trust.v1`). Warm `#authority;` check-cache reuse (`coax.check-verdict.v1`) achieves `9.11x` wall-clock speedup (`3.488s -> 0.383s` across 8 `#authority;` roots).
  - `psionic/lib/{oaci,oaci-sign}.coax` and `psionic/platform/psionic-serve-security.h` bind the `<binary>.trust.json` SHA-256 into `"openagents.att.v2.trust"` (`0` surviving mutants). `psionic/check.sh` (`--only pure-trust`) gates `foreign_count == 0 && unsafe_count == 0 && wrapping_units == 0` across `tensor-manifest.coax`, `tensor-manifest-pq.coax`, `qwen4/gguf-admit.coax`, and `qwen4/constrained-decode.coax`.
- **Single-language `#requires`/`#ensures`/`old(...)`/`#refusal_only` contracts & `E0948` 2-bit non-vacuity (`coax#21`)**:
  - All `#authority;` modules satisfy 2-bit (`executed` + `committed`) commit-path non-vacuity (`E0948`), with dedicated abort/refusal helpers marked `#refusal_only` and machine-checked `#requires`/`#ensures` + `old(...)` conservation/rollback contracts across `tensor-manifest{,-pq}.coax`, `tensor-delta-sync.coax`, `hull-kv.coax`, `exact-memory.coax`, `qwen4/{decoder-harness,gguf-admit}.coax`, `http-guard.coax`, `metal-guard.coax`, and `cache-security.coax` (`0` surviving mutants).
- **`170` `#ref_of` GPU/CPU scalar Reference Twins & narrowed pure `#effects` (`coax#22`, `coax#24`)**:
  - Pure bit-cast/quant/shape helpers across Qwen4, NemoChonk, DeepSeek, Ergo, Inkling, Parakeet, and CSM carry narrow `#effects(computes)` / `#effects(computes, traps)` summaries (`E0715`/`E0947`-admissible), and `170` Metal 4 (`MPPTensorOpsMatMul2d` BF16/Q8S/`i8xi4`/IQ4S/MXFP4), CUDA (`cu_mma`, `cu_dp4a`, SM90 FP8, SM120 NVFP4/MXFP8), and CPU kernels (`57` in `qwen4/*` + `nemochonk/*`; `113` in `deepseek/*` + `ergo/*` + `inkling/*` + `parakeet/*` + `csm/*`) are paired via `#ref_of(..., ulp = ..., abs_tol = ..., rel_tol = ...)` with pure portable scalar twins and `@coax/compute/ref_twin.coax` ragged tail-tile (`1, 7, 8, 65, 195`), `T=1` broadcast, quantization corner, and poisoned canary checks (`psionic/tests/check_ref_of_qwen4_nemochonk.sh`, `psionic/tests/check_ref_of_models.sh`).
- **Enforced `#stack_bound(BYTES)` (`coax.stack.v1`, `E0949`) on `#foreign` shims, `*-serve` workers, & robotics PD loops (`coax#23`)**:
  - `verified-file.{h,c}`, `cuda-host.{h,c}`, `metal-host.{h,m}`, and `tpu-host.{h,c}` carry `-fstack-usage`-verified static frame caps (`0` dynamic frames) mirrored across `226` `#foreign #stack_bound` declarations (`psionic/lib/device/host-shims-stack.coax` + 15 `#foreign` modules). Iterative schema/chat traversal (`inkling/json-schema.coax`, `qwen4/chat-encode.coax`), untrusted-input request parsers (`gguf-inspect`, `qwen4/{safetensors-bridge,coax-grammar}`), `*-serve.c` explicit `pthread_attr_setstacksize` workers, and robotics PD loops (`psionic/tests/robotics/stack-bound-*.coax`, preserving frozen historical SDK `source_sha256` receipts) pass `psionic/tests/check_stack_bounds.sh` (`psionic/check.sh --only stack-bounds`) in debug and `--release` with `recursive_count == 0`, `dynamic_frame_count == 0`, `foreign_unbounded_count == 0`, and `violated_bound_count == 0`.

## `#authority` `roofline-ceiling.coax`, `--probe-roofline` Measured Copy/GEMM Ceilings, `/server_info` `roofline`, & `bn_promote_interleaved` (`psionic#1282`, `openagents#14880`)

- **`#authority` closed-form roofline & practical ceiling calculator (`psionic/lib/roofline-ceiling.coax`, `0` surviving mutants)**:
  - `rc_moe_union_ppb`, `rc_mul_div`, `rc_prefill_flops_per_token`, and `rc_compute_ceilings` compute active MoE expert union `1 - (1 - top_k / E)^((k + 1) * N)`, `verify_bytes` / `draft_bytes` / `step_bytes` strictly from checkpoint tensor byte sizes (never `param_count * nominal_bits`), `c1` and `cN` speculative decode ceilings, `4K` / `32K` prefill ceilings (`0.5x` FP16 or `1.0x` explicit `INT8`/`FP8` tensor-core sustained `8192^3` GEMM FLOPs), short-prompt TTFT floor, warm-cache startup floor, `max_full_ctx_slots` (excluding CPU-`mmap` PLE on `qwen4exp`), and live `pct_of_c1_ceiling_permille`.
  - Mutation audit (`--changed origin/main`): `456` mutants (`441` killed, `0` survived, `15` marked equivalent). Reproduces M5 Max `Q4_K_M` (`2,827 MB/step`, `217.19 tok/s` @ `614 GB/s`) and H100 `FP8` (`3,104 MB/step`, `959.09 tok/s` @ `2,977 GB/s`) published receipt ceilings within `< 0.01%` (and `< 0.5%` directly from live GGUF tensor headers).
- **`#authority` interleaved `ctl -> cand -> ctl` benchmark promotion gate (`psionic/lib/bench.coax`, `0` surviving mutants)**:
  - `bn_promote_interleaved(ctl_pre, cand, ctl_post, max_regress_permille)` enforces `>= 6` clean reps (`failed == 0`), `cand.median_ns < min(ctl_pre.median_ns, ctl_post.median_ns)` (rejecting monotonic thermal drift), and bounded secondary tail regression (`cand.p95_ns <= min(ctl_pre.p95_ns, ctl_post.p95_ns) * (1000 + max_regress_permille) / 1000`).
  - Mutation audit (`--changed origin/main`): `114` mutants (`110` killed, `0` survived, `4` marked equivalent).
- **Runtime `--probe-roofline` microprobe & `/server_info` `roofline` telemetry (`psionic/platform/{metal-host.{h,m},cuda-host.{h,c},psionic-roofline-cache.h,qwen4-*,inkling-*}`)**:
  - `pm_probe_roofline` (under `/tmp/psionic-metal-heavy.lock`, `M5+` `matmul2d` / `simdgroup_matrix` FP16 GEMMs) and `pc_probe_roofline` (`1 GiB` D2D copy + `4096^3` / `8192^3` `cublasGemmEx` / `mma.sync` FP16 GEMMs) persist device-fingerprinted profiles to `~/.openagents/cache/psionic-roofline.json` (`PSIONIC_ROOFLINE_CACHE_PATH` override) and surface `roofline` (`bandwidth_gbs`, `peak_tflops_4k`, `sustained_tflops`, `ceiling_c1_tok_s`, `ceiling_cN_tok_s`, `ceiling_prefill_4k_tok_s`, `ceiling_prefill_32k_tok_s`, `max_full_ctx_slots`, `last_c1_tok_s`, `pct_of_c1_ceiling`) in `GET /server_info` (`/get_server_info`, `/props`) on `psionic-qwen4-serve` and `psionic-inkling-serve`.
