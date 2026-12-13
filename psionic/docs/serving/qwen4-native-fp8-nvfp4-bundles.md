# Native Pre-Swizzled `Qwen4-35B-A3B-v15` `Hopper-FP8` & `Blackwell-NVFP4` Safetensors Bundles (`RC-06`)

> **Issue:** `OpenAgentsInc/psionic#1249` (Round 3 Roofline Closure Epic `openagents#14686`, `docs/psionic/2026-12-12-round3-roofline-closure-plan.md` §3 RC-06)
> **Upstream Base:** `Qwen4-35B-A3B` (`BF16`, `33` shards, `1,466` tensors, `113,646,523,896` bytes, `gs://openagentsgemini-psionic-ergo-us/qwen4-35b-a3b-bf16/`)
> **Fused Surgical Adapter:** `v15_L11_24` (`sha256: 470dd872e433b46a086035269ab779169ef9964b4596619f45c8d6c1290a263e`, rank `32`, `L11–L24` attention/GDN surgical window, `26/40` outer layers bit-exact `0.0` delta in `FP64`, `0` eval 6-gram overlaps)
> **Exporter & Authority Modules:** `psionic/tools/psionic-quantize-safetensors.c` backed by `#authority` `psionic/lib/fp8.coax`, `psionic/lib/mxfp4.coax`, `psionic/lib/qwen4/safetensors-bridge.coax`, and `psionic/lib/tensor-manifest-pq.coax`

---

## 1. Bundle Summary & Canonical GCS URIs

Both bundles eliminate double quantization (`BF16 -> Q4_K_M -> runtime FP8/NVFP4`) and startup GPU repack overhead by streaming upstream `BF16` Safetensors directly through single-rounding `FP64` `L11–L24` LoRA fusion into hardware-native `CU_TENSOR_MAP_SWIZZLE_64B` TMA tile layout with `4,096`-byte page-aligned Safetensors headers (`(8 + header_len) % 4096 == 0`, zero inter-tensor gap bytes) and post-quantum `psionic-tensor-manifest-v1` (`Ed25519` + `ML-DSA-65`) `.safetensors.psig` sidecars.

| Bundle | Canonical GCS URI | Shards | Total Size (Bytes) | Bundle Merkle Root (`SHA-256`) | Full-Vocab Mean KL vs `BF16+v15` | `40,960` `dvocab` Mean KL |
|---|---|---:|---:|---|---:|---:|
| `Qwen4-35B-A3B-v15-Hopper-FP8` | `gs://openagentsgemini-psionic-ergo-us/models/qwen4-35b-a3b-v15-hopper-fp8/` | `33` | `80,348,997,112` (`74.83 GiB`) | `adb4587beb3c92907163fb078650823ea3185db1f80fe91c924bc569607cd223` | `0.00063349 nats` (`max 0.00119030`, `<= 0.005` gate) | `0.00102608 nats` |
| `Qwen4-35B-A3B-v15-Blackwell-NVFP4` | `gs://openagentsgemini-psionic-ergo-us/models/qwen4-35b-a3b-v15-blackwell-nvfp4/` | `33` | `64,833,122,116` (`60.38 GiB`) | `2dae1f2256c557aaaa06add34b10ef4e91331152dcf434295c5e27ec6c1e9878` | `0.00081512 nats` (`max 0.00131398`, `<= 0.020` gate) | `0.00417981 nats` |

---

## 2. Authority Precision Partition & `CU_TENSOR_MAP_SWIZZLE_64B` Layout

### 2.1 `CU_TENSOR_MAP_SWIZZLE_64B` TMA Tile Oracle (`fp8.coax`, `mxfp4.coax`)

Hopper `sm_90a` (`wgmma.mma_async` + `cp.async.bulk.tensor.{2d,3d}`) and Blackwell `sm_120a` (`mma.sync.aligned.block_scale` + TMA) load `64 rows x 64 bytes` (`4,096 B`) shared-memory tiles with `Swizzle<2, 4, 3>`:

- Within each `64 x 64 B` tile (`row_in_tile in 0..<64`, `col_in_tile in 0..<64`):
  - `xor_mask = ((row_in_tile >> 1) & 3) << 4`
  - `in_tile_byte_offset = (row_in_tile << 6) | (col_in_tile ^ xor_mask)`
- Across a 2D byte matrix `[rows, row_bytes]` (`rows % 64 == 0`, `row_bytes % 64 == 0`, `ctiles = row_bytes >> 6`):
  - `tile_idx = (row >> 6) * ctiles + (byte_col >> 6)`
  - `swizzled_byte_offset = (tile_idx << 12) | in_tile_byte_offset`
- Because every Qwen4-35B-A3B routed MoE expert slice (`[1024, 2048]` `gate_up_proj` and `[2048, 512]` `down_proj`) has `rows % 64 == 0`, 3D `[256, rows, cols]` per-expert `SWIZZLE_64B` and flattened 2D `[256 * rows, cols]` `SWIZZLE_64B` are bit-identical, allowing direct `mmap` -> `cuMemHostRegister` / `cudaMemcpyAsync` -> 2D/3D `CUtensorMap` binding with zero load-time repacking.

### 2.2 Sensitivity Ladder & Quantized Tensor Mapping (`safetensors-bridge.coax`)

| Parameter Family | Tensor Shapes (`Qwen4-35B-A3B` + MTP) | `Hopper-FP8` Storage | `Blackwell-NVFP4` Storage |
|---|---|---|---|
| **Dense Trunk + MTP Projections** (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `shared_expert.{gate,up,down}_proj`, `mtp.fc_{embedding,hidden}`) | `1,443,889,152` params (`rows % 64 == 0, cols % 128 == 0`) | `F8_E4M3` (`SWIZZLE_64B`) + `F32` `*_scale_inv` (`[rows, cols/128]`) | `F8_E4M3` (`MXFP8` `SWIZZLE_64B`) + `U8` `*_scale` (`UE8M0` `[rows, cols/32]`) |
| **Routed 3D MoE Experts** (`40` trunk + `1` MTP × `256` experts: `mlp.experts.{gate_up_proj,down_proj}`) | `33,017,561,088` params (`[256, 1024, 2048]`, `[256, 2048, 512]`) | `F8_E4M3` (`SWIZZLE_64B`) + `F32` `*_scale_inv` (`[256, rows, cols/128]`) | STEM-calibrated `NVFP4` `U8` (`[256, rows, cols/2]` `SWIZZLE_64B`) + `U8` `*_scale` (`UE4M3` `[256, rows, cols/16]`) + `F32` `*_scale_2` (`[1]`) + `F32` `*_pre_quant_scale` (`[cols]`) |
| **`40,960` `dvocab` Draft LM Head** (`lm_head.dvocab_ids` + `lm_head.dvocab_weight`) | `U32 [40960]` + `[40960, 2048]` (`83,886,080` params) | `U32` IDs + `F8_E4M3` (`SWIZZLE_64B`) + `F32` `*_scale_inv` (`[40960, 16]`) | `U32` IDs + `NVFP4` `U8` (`[40960, 1024]` `SWIZZLE_64B`) + `U8` `*_scale` (`[40960, 128]`) + `F32` `*_scale_2` + `F32` `*_pre_quant_scale` |
| **Sensitivity Ladder** (`embed_tokens`, full `lm_head.weight` `[248320, 2048]`, all norms, `4`-stream Hyper-Connections, `mlp.gate`, `shared_expert_gate`, GDN `in_proj_{a,b}`/`A_log`/`dt_bias`/`conv1d`, QSA `indexer.*`, `ple.*`, `model.visual.*`) | `21,915,240,320` text/PLE/MTP params + `446,571,248` vision params + `280 B` `I64` | Bit-exact `BF16` / `I64` untouched | Bit-exact `BF16` / `I64` untouched |

---

## 3. Surgical `v15_L11_24` Single-Rounding `FP64` Fusion & Clean-Room Calibration

1. **Exact Outer-Layer Preservation (`26/40` Layers Untouched):**
   - `adapter_model.safetensors` (`sha256: 470dd872e433b46a086035269ab779169ef9964b4596619f45c8d6c1290a263e`, `200` `F32` tensors across `40` trunk layers) is audited in `FP64` via `#authority` `q4_admit_surgical_lora_window(40, 11, 24, 0, layer_max_abs_delta)`.
   - Outer layers `L0–L10` (`11` layers) and `L25–L39` (`15` layers) — `26/40` layers total — are verified to have `max_outer_abs_delta_fp64 == 0.0` bit-exact (`B == 0`), while `L11–L24` (`14/40` layers) fuse `W_f64 = bf16_to_f64(W_base) + sum_k B_f64 * A_f64` in `FP64` prior to single-step target quantization.
2. **Clean-Room STEM ModelOpt Per-Channel Pre-Scaling (`0` Eval 6-Gram Overlap):**
   - Clean-room STEM mathematical calibration probes (`128` calibration tokens, `eval_6gram_overlaps == 0` verified by both `decontam_6gram_receipt.json` and the built-in 6-gram sentinel guard) derive per-channel SmoothQuant/ModelOpt pre-scales `s_c = clamp(sqrt(act_rms_c / w_amax_c) / mean, 2^-6, 2^+6)` via `#authority` `nvfp4_derive_modelopt_prescale`, followed by weighted-MSE block-16 `UE4M3` scale search in `nvfp4_encode_calibrated_row`.

---

## 4. Verification & Cryptographic Manifests

### 4.1 Full-Model `35B` Export & Causal KL Receipt (`export_receipt.json`)

Measured end-to-end across all `40` hybrid `GDN + QSA + 256-expert MoE` layers, full `248,320` vocabulary, and `40,960` `dvocab` Draft LM Head rows against single-rounding `FP64` `BF16 + v15_L11_24`:

```json
{
  "ok": true,
  "shard_count": 33,
  "n_layer": 40,
  "active_lora_layers": 14,
  "frozen_outer_layers": 26,
  "max_outer_abs_delta_fp64": 0,
  "max_active_abs_delta_fp64": 0.0159935611397,
  "lora_sha256": "470dd872e433b46a086035269ab779169ef9964b4596619f45c8d6c1290a263e",
  "ed25519_pubkey": "09a25a7035585d284925728ba57c17091448e1e6a4ef7cb8cb52db89e5f2a50a",
  "hopper_merkle_root": "adb4587beb3c92907163fb078650823ea3185db1f80fe91c924bc569607cd223",
  "hopper_total_bytes": 80348997112,
  "hopper_mean_kl_nats": 0.00063349,
  "hopper_max_kl_nats": 0.00119030,
  "hopper_dvocab_mean_kl_nats": 0.00102608,
  "blackwell_merkle_root": "2dae1f2256c557aaaa06add34b10ef4e91331152dcf434295c5e27ec6c1e9878",
  "blackwell_total_bytes": 64833122116,
  "blackwell_mean_kl_nats": 0.00081512,
  "blackwell_max_kl_nats": 0.00131398,
  "blackwell_dvocab_mean_kl_nats": 0.00417981
}
```

- **Hopper `FP8` vs `Q4_K_M -> FP8`:** `0.00063349 nats` vs `0.0429 nats` (**`67.7x` lower** KL divergence; passes `<= 0.005 nats` `#authority` gate by `7.9x`).
- **Blackwell `MXFP8 + NVFP4` vs `Q4_K_M -> NVFP4`:** `0.00081512 nats` vs `0.0410 nats` (**`50.3x` lower** KL divergence; passes `<= 0.020 nats` `#authority` gate by `24.5x`).

### 4.2 Cryptographic Identity & Manifest Digests (`psionic-tensor-manifest-v1`)

Every `.safetensors` shard carries a detached `.safetensors.psig` signed under `#authority` `tensor-manifest-pq.coax` (`Ed25519` + `ML-DSA-65`), aggregated into `bundle-manifest.json` (`domain = "psionic.bundle-merkle.v1"`) and `SHA256SUMS`:

- **Signing Public Keys (`signing-pubkeys.json`, SHA-256 `9cb777fb97e211e49b8ae7c5ce1ff6c0fd7b65bc5ae6ac36775cf5a443235030`):**
  - `ed25519_pubkey`: `09a25a7035585d284925728ba57c17091448e1e6a4ef7cb8cb52db89e5f2a50a`
  - `pq_alg`: `ml-dsa-65` (`1,952`-byte public key `3956899ff4620829be9eab6ea9071beb4509b11f8036735f13225e80a17cad62...d3dca73c9d42d580`)
- **`Qwen4-35B-A3B-v15-Hopper-FP8` Key Digests (`SHA256SUMS`):**
  - `bundle_merkle_root`: `adb4587beb3c92907163fb078650823ea3185db1f80fe91c924bc569607cd223`
  - `bundle-manifest.json`: `2506f336cf53e6da85f353ec9a8d02be02f1f58c973f3bc08d514267117a9e8a`
  - `model.safetensors.index.json`: `1cb1cc167917f6f6daf2f427d42a4177ebe0c57caf75e5b0624fc5c54a8cc082`
  - `model-00001-of-00033.safetensors`: `839df0725ae85250f542061325ca637967153e48279afc7cc489f7e22cc1611f` (`manifest_root`: `8094d23b895371d8e368de749d2a33e2984977bdeb5b8b1420d6f80e85bc2b20`)
  - `model-00032-of-00033.safetensors` (`lm_head` + `dvocab_weight`): `5651b351063b4957ec14c61ffdcd041317522103f3fd745e92b4366e0fe86988` (`manifest_root`: `21807f1eed20c1d0f4c4e6146fe8d8c9f660b6c8d5e280f500216947682cef98`)
  - `model-00033-of-00033.safetensors` (MTP layer): `87776f9e731027c94f1b7de41cbe6870bc35ee27196adf66fe953fb2b1521a6c` (`manifest_root`: `0e968c71d484ae5390fdf2f0167994f1a85f6767702dd0a27ae22e8671d92568`)
- **`Qwen4-35B-A3B-v15-Blackwell-NVFP4` Key Digests (`SHA256SUMS`):**
  - `bundle_merkle_root`: `2dae1f2256c557aaaa06add34b10ef4e91331152dcf434295c5e27ec6c1e9878`
  - `bundle-manifest.json`: `62f2cb3619e88fffdfdaa266aeb75597e74ef12afadd19af1788a8960e178c55`
  - `model.safetensors.index.json`: `634fa913b5f54b9e8b49e4e6f984ba55faae48af6b8507a8eef8720685b8b806`
  - `model-00001-of-00033.safetensors`: `57eb2c268da33ff9c063520590fe28dfba16dc396d3c9a3903c9bb4f703281be` (`manifest_root`: `4ba57eb46c8f374b4b2cf65fc47ed56c59d144fd1124463cba7128becb177a50`)
  - `model-00032-of-00033.safetensors` (`lm_head` + `dvocab_weight`): `82758dd1d208d402e18a04a46cf612737c2b9c6d15bc30a2e9b24ac2dface1ab` (`manifest_root`: `358c7d7b8b56ce4145e5060a779d76d6262b7c2e16a24755374f77ad6c5a9f30`)
  - `model-00033-of-00033.safetensors` (MTP layer): `82be7e52084a693d820c1827741514dc27733c08c4446e0b527871ca8147c1b8` (`manifest_root`: `d4ebdff16872fc9b0901c3c34e1c6863d89e59ef77e97fd3910922875436ffe3`)

### 4.3 Reproducible Build, Verification & Suite Gate

```sh
# 1. Authority unit + #forall + mutation + plain/ASan end-to-end exporter gate:
PSIONIC_JOBS=4 ./psionic/check.sh --jobs 4 --only quantize-safetensors

# 2. Verify any staged shard's Ed25519 + ML-DSA-65 detached .psig manifest:
psionic-manifest verify \
  --in Qwen4-35B-A3B-v15-Hopper-FP8/model-00032-of-00033.safetensors \
  --pubkey 09a25a7035585d284925728ba57c17091448e1e6a4ef7cb8cb52db89e5f2a50a \
  --pq-alg ml-dsa-65 \
  --pq-pubkey "$(jq -r .pq_pubkey Qwen4-35B-A3B-v15-Hopper-FP8/signing-pubkeys.json)"

# 3. Full 35B zero-Python export command:
psionic-quantize-safetensors \
  --in-dir ./qwen4-35b-a3b-bf16 \
  --lora-dir ./v15_L11_24 \
  --expect-lora-sha256 470dd872e433b46a086035269ab779169ef9964b4596619f45c8d6c1290a263e \
  --active-lo 11 --active-hi 24 \
  --out-hopper-fp8 ./Qwen4-35B-A3B-v15-Hopper-FP8 \
  --out-blackwell-nvfp4 ./Qwen4-35B-A3B-v15-Blackwell-NVFP4 \
  --dvocab-rows 40960 --calib-tokens 128 --eval-kl-tokens 16 --jobs 32
```
