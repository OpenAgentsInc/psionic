# Signed Per-Tensor Manifests (`psionic-tensor-manifest-v1`) & Tensor-Level Delta Sync

> Modules: `#authority psionic/lib/tensor-manifest.coax`, `#authority psionic/lib/tensor-manifest-pq.coax`, `#authority psionic/lib/tensor-delta-sync.coax`  
> Host runtime & CLI: `psionic/platform/psionic-tensor-manifest.h`, `psionic/platform/psionic-manifest.c`, `psionic/platform/{qwen4,inkling}-serve.c`  
> Issue: [OpenAgentsInc/psionic#1216](https://github.com/OpenAgentsInc/psionic/issues/1216)

## 1. Canonical Wire Format (`psionic-tensor-manifest-v1`)

```text
psionic-tensor-manifest-v1
format gguf-v3|safetensors
metadata_sha256 <64-lower-hex>
tensors <N>
tensor <name> <dtype> <rank> <dims_csv|-> <offset> <bytes> <64-lower-hex>
... (N lines sorted strictly lexicographically by tensor name)
manifest_root <64-lower-hex>
sig <alg> <signer_pubkey_hex> <sig_hex>
... (1..2 signature lines: ed25519 + optional ml-dsa-65 | slh-dsa-sha2-128s | slh-dsa-sha2-128f)
```

- **`metadata_sha256`**:
  - **GGUF v3**: `SHA-256("psionic.meta.gguf-v3\0" || u32_le(alignment) || u64_le(n_kept) || for each KV sorted by key excluding openagents.manifest.v1 and openagents.sig.v1: u64_le(key_len) || key || u32_le(kind) || u64_le(val_len) || val_bytes)`.
  - **Safetensors**: `SHA-256("psionic.meta.safetensors\0" || u64_le(header_json_len) || header_json_bytes)`.
- **`tensors[]`**: Ordered strictly lexicographically by `name`. `offset` is relative to the tensor data section start (`data_offset`), so GGUF tensor descriptors and `manifest_root` are invariant between detached `.psig` and embedded GGUF KV modes.
  - GGUF v3 dtypes encode as `ggml_<0..43>` (matching `psionic/lib/gguf.coax` `PgTensor.kind`).
  - Safetensors supports all 15 standard dtypes (`F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I64`, `I32`, `I16`, `I8`, `U64`, `U32`, `U16`, `U8`, `BOOL`) and ranks `0..8` (`-` for scalar rank `0`).
- **`manifest_root`**: `SHA-256` over the exact canonical serialized body bytes from `"psionic-tensor-manifest-v1\n"` through the final `tensor ...` line's `'\n'`.
- **`signatures[]`** (domain separator `"psionic.tensor-manifest.v1\0"`, 27 bytes):
  - `ed25519`: RFC 8032 Ed25519 over `"psionic.tensor-manifest.v1\0" || manifest_root[32]` (32 B pk, 64 B sig).
  - `ml-dsa-65` (optional PQ, FIPS 204): `ML-DSA-65` over `manifest_root[32]` with context `"psionic.tensor-manifest.v1\0"` (1,952 B pk, 3,309 B sig).
  - `slh-dsa-sha2-128s` / `slh-dsa-sha2-128f` (optional PQ, FIPS 205): `SLH-DSA` over `manifest_root[32]` with context `"psionic.tensor-manifest.v1\0"` (32 B pk, 7,856 B / 17,088 B sig).

## 2. Storage Modes & Load-Time Enforcement

1. **Detached `.psig` sidecar (default)**: Preserves exact upstream Hugging Face / PirateFace GGUF and Safetensors whole-file SHA-256 with zero re-encoding.
2. **Embedded GGUF v3 KV metadata (`--embed-gguf`)**: Stores canonical body + `manifest_root` in string KV key `openagents.manifest.v1` and signature line(s) in `openagents.sig.v1`. Because both keys are excluded from `metadata_sha256` and GGUF tensor offsets are relative to `data_offset`, embedded and detached modes produce bit-identical `metadata_sha256` and `manifest_root` and remain readable by standard GGUF parsers.

### Fail-Closed Load-Time Verification

Both `psionic-qwen4-serve` and `psionic-inkling-serve` enforce verification **before** `mmap` or Metal/CUDA weight upload whenever `--verify-signer <ed25519_pubkey_hex>` (or env `PSIONIC_VERIFY_SIGNER`) is set:

```sh
psionic-qwen4-serve --model model.gguf --verify-signer <64-hex-ed25519-pk> \
  [--manifest model.gguf.psig] \
  [--verify-pq-signer ml-dsa-65:<pq-pk-hex>] \
  [--lora adapter.safetensors --lora-manifest adapter.safetensors.psig]
```

If any signature, signer pubkey, metadata byte, tensor digest, offset, padding byte, or file length fails, the server refuses immediately with non-zero exit code without mapping or uploading any weight bytes.

### `openagents.att.v2` Binding

`tm_binding_v2_digest` binds `manifest_root` (and optional `lora_manifest_root`) alongside `model_merkle_root` and `lora_sha256` under domain separator `"openagents.att.v2.manifest\0"`, and `psionic-qwen4-serve` exposes `manifest_root` and `lora_manifest_root` in `/props` and `/v1/oaci/keys`.

## 3. Tensor-Level Delta Sync

```sh
# 1. Sign v1 and v2 checkpoints
psionic-manifest sign --in model-v1.gguf --key signer.seed --out model-v1.gguf.psig
psionic-manifest sign --in model-v2.gguf --key signer.seed --out model-v2.gguf.psig

# 2. Inspect exact tensor diff and byte savings
psionic-manifest diff --old model-v1.gguf.psig --new model-v2.gguf.psig

# 3. Extract compact delta containing ONLY the target header + changed tensors
psionic-manifest extract-delta --source model-v2.gguf \
  --old model-v1.gguf.psig --new model-v2.gguf.psig --out v1-to-v2.pdelta

# 4. Reconstruct v2 locally (verifies v2.psig signature FIRST, splices unchanged tensors
#    from v1, writes fetched changed tensors into a staging file, re-verifies EVERY tensor
#    SHA-256 + metadata_sha256 + signature fail-closed, then atomically renames)
psionic-manifest apply-delta --local model-v1.gguf --local-manifest model-v1.gguf.psig \
  --target-manifest model-v2.gguf.psig --pubkey <ed25519_pk_hex> \
  --delta v1-to-v2.pdelta --out model-v2-reconstructed.gguf
```

## 4. Companion Signed LoRA Overlay Delta Path (Nightly Full-Weight Retrains)

When a nightly training job updates **every** weight matrix slightly (full-parameter SFT / RL), exact per-tensor SHA-256 hashes change across all layers and tensor-level deduplication yields near-zero savings.

For those fleets, Psionic supports the **companion signed LoRA overlay delta path** (`--lora` + `.psig`):
1. Pin a frozen, signed base checkpoint (`base.gguf` + `base.gguf.psig` or embedded GGUF KV) already resident across all fleet nodes.
2. Ship each nightly update as a small LoRA adapter (`nightly-2026-12-09.safetensors` or `.gguf`) signed with the same `psionic-tensor-manifest-v1` format (`nightly-2026-12-09.safetensors.psig`).
3. Validate the `(base.psig, lora.psig)` pair fail-closed via `#authority tds_verify_lora_overlay` (which verifies both Ed25519 signatures against the trusted signer, rejects empty adapters, and computes the domain-separated combined overlay digest `SHA-256("psionic.lora-overlay.v1\0" || base_manifest_root || lora_manifest_root)`).
4. Load both with fail-closed verification in `psionic-qwen4-serve` / `psionic-inkling-serve`:
   ```sh
   psionic-qwen4-serve --model base.gguf --lora nightly.safetensors --verify-signer <ed25519_pk_hex>
   ```
   Both the base model and the LoRA overlay are verified before `mmap`/upload, and both `manifest_root` and `lora_manifest_root` are bound into `tm_binding_v2_digest` / `/props` / `/v1/oaci/keys`.
