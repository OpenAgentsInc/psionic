# 333. Signed tensor manifests, post-quantum model provenance and confidential TEE serving

> **Status: unimplemented — design draft.**

## 1. Motivation: Closing Every Trust Gap Between Disk Bytes, Wire Sync, and GPU Silicon

In [Chapter 7](ch007-reading-original-weights.md) and [Chapter 49](ch049-read-a-gguf-file.md), we built bounded Safetensors and GGUF v3 readers that verify whole-file SHA-256 digests against caller-supplied pins. In production fleet and local deployment (`psionic/lib/tensor-manifest.coax`, `tensor-manifest-pq.coax`, `tensor-delta-sync.coax`, `serve-boundary.coax`, `oaci*.coax`, and `psionic/lib/peer/executor-release*.coax`; see [`psionic/INVARIANTS.md`](../../psionic/INVARIANTS.md) and [`psionic/docs/tensor-manifest.md`](../../psionic/docs/tensor-manifest.md)), whole-file classical SHA-256 pins alone leave four operational and cryptographic gaps:

1. **Multi-tens-of-gigabytes re-downloads on surgical edits:** Updating `25` middle attention layers or swapping a `54 MiB` LoRA overlay on a `16–60 GB` model should transfer **only changed tensors**—without ever writing unverified bytes to a live model path.
2. **Detached vs. embedded GGUF signature drift:** Embedding a signature key inside a GGUF v3 KV header changes the file's raw byte SHA-256! Without a canonical header exclusion rule, embedded GGUF signatures and detached `.psig` sidecars cannot share one root identity.
3. **Quantum harvest-now-decrypt/forge-later risk:** Classical `Ed25519` and `secp256k1` Schnorr (`BIP-340`) are vulnerable to Shor's algorithm; long-lived weight releases, settlement verdicts, and private prompts need **hybrid classical + NIST post-quantum (`ML-DSA-65`, `SLH-DSA-SHA2-128s`, `ML-KEM-768`)** protection.
4. **Runtime JIT & syscall escape on Confidential GPU TEEs:** Inside NVIDIA Hopper/Blackwell Confidential Computing TEEs (`H100`/`B200` `--zdr`), allowing runtime NVRTC PTX JIT compilation or leaving filesystem/exec syscalls open after weight load widens the trusted computing base (`TCB`).

---

## 2. Canonical Per-Tensor Manifests (`psionic-tensor-manifest-v1`) and Fail-Closed Delta Sync

### 2.1 Canonical Detached and Embedded Root Equivalence (`tensor-manifest.coax`)

`psionic-tensor-manifest-v1` defines a format-agnostic cryptographic commitment across both **GGUF v3** and generalized **Safetensors** (`F64..BOOL`, ranks `0..8`):

1. **`metadata_sha256`:** Canonicalizes all header key-value metadata while explicitly **excluding** `openagents.manifest.v1` and `openagents.sig.v1` in GGUF v3.
2. **Sorted per-tensor commitments:** Sorts all $M$ tensor descriptors lexicographically by `name` and commits to each tensor's `(name, dtype, rank, dims[0..<rank], rel_offset, byte_len, tensor_sha256)` where `rel_offset` is relative to `data_offset` (so growing the GGUF header when embedding a signature never shifts `rel_offset`!).
3. **Domain-separated `manifest_root`:**
   $$\text{manifest\_root} = \text{SHA256}\big(\texttt{"psionic.tensor-manifest.v1\textbackslash 0"} \,\|\, \text{format\_tag} \,\|\, \text{metadata\_sha256} \,\|\, \text{entries\_digest}\big)$$

**Equivalence Property:** Whether a GGUF file carries a detached `.psig` sidecar or embeds `openagents.manifest.v1` + `openagents.sig.v1` directly inside its KV header, both representations produce the **exact same bit-for-bit `metadata_sha256` and `manifest_root`**!

### 2.2 Pure-Verifier TCB and Load-Time Enforcement

`psionic/check.sh` enforces a machine-checked **Pure-Verifier Trust Gate (`coax deps --trust`)** on `tensor-manifest.coax`, `tensor-manifest-pq.coax`, `qwen4/gguf-admit.coax`, `constrained-decode.coax`, `cache-security.coax`, and `kernel-spill-policy.coax`:
- **`foreign_count == 0`, `unsafe_count == 0`, `wrapping_units == 0`** across the entire reachable call graph, and **`0` surviving mutants**.
- In `psionic-qwen4-serve` and `psionic-inkling-serve`, streaming `psionic_tm_verify_model_file` runs **before** `mmap` or GPU upload—refusing any tampered header, single-bit tensor flip, file truncation, or wrong signer key, and binding `(manifest_root, lora_manifest_root)` into `/props` and `openagents.att.v2` attestation quotes!

### 2.3 Fail-Closed Tensor-Level Delta Sync (`tensor-delta-sync.coax`)

When upgrading local model $A$ to signed target manifest $B$:
1. **Verify target manifest signature first** (`tds_plan_signed_delta` refuses unsigned or untrusted target manifests before planning a single HTTP/BEP-52 range request).
2. Diff `(name, tensor_sha256, byte_len)` to partition target tensors into `unchanged_local[]` (copied locally via zero-network splice) and `fetch_ranges[]` (downloaded over HTTP range or BEP-52 v2 Merkle piece swarm, `bep52-row-audit.coax`).
3. Reconstruct into a staging file, **re-verify every tensor SHA-256, `metadata_sha256`, `manifest_root`, and signature**, and only then `rename()` atomically into place.

---

## 3. Hybrid Post-Quantum Signatures, Sealed Envelopes, and GPU `SLH-DSA` Kernels

Psionic pairs classical elliptic-curve primitives with stateless/lattice post-quantum algorithms (`tensor-manifest-pq.coax`, `executor-release.coax`, `witness.coax`, `pq-sha256-kernels.coax`):

| Boundary | Classical Primitive | Post-Quantum Primitive(s) | Downgrade Policy |
| --- | --- | --- | --- |
| **Model Manifests (`psionic-tensor-manifest-v1`)** | `Ed25519` (`64 B`) | `ML-DSA-65` (`3,309 B`) or `SLH-DSA-SHA2-128s/128f` (`7,856 B` / `17,088 B`) | `--verify-pq-signer` refuses missing/invalid PQ sig |
| **Executor Releases (`openagents.executor-release.v2`)** | `BIP-340` Schnorr (`64 B`) | `SLH-DSA-SHA2-128s` or `ML-DSA-65` | `ER_POLICY_REQUIRE_HYBRID_V2` refuses `v1` or single-sig |
| **Settlement Verdicts (`openagents.executor.verdict.v2`)** | `BIP-340` (`v1` retained) | Stateful/stateless `SHRINCS` (`659 B` / `4,321 B`) or `SLH-DSA-SHA2-128s` | Versioned schema; zero in-place wire mutation |
| **Private Prompts & Replay Witnesses (`OACI` / `v2`)** | `X25519` ECDH | `ML-KEM-768` + `XChaCha20-Poly1305` bound to manifest digest `AAD` | Refuses classical-only, truncated, or wrong-AAD cells |

**GPU-Accelerated `SLH-DSA-SHA2-128s` With Fault-Injection Protection (`pq-sha256-kernels.coax`):** Stateless hash-based `SLH-DSA-SHA2-128s` requires zero lattice assumptions (relying solely on SHA-256 preimage/second-preimage resistance), at the cost of computing `57,344` FORS leaves + `125,440` WOTS+ hash chains per signature. Psionic compiles a single `#authority` Coax SHA-256 kernel to both `coax metal-compute` and `coax cuda`, and **guards against GPU fault-injection key-recovery attacks**: `pqp_slh128s_sign_finalize` recomputes and compares the top XMSS root against `sk[48..<64]`, **zeroizing `sig_out` and refusing** on any bit mismatch!

---

## 4. Confidential GPU TEE Serving and Post-Load Kernel Self-Confinement

Production zero-data-retention (`--zdr`) inference on Confidential NVIDIA H100/B200 GPUs enforces three runtime lockstep rules (`2d136f9a`, `PBD-08` `198af4e0`):

1. **Zero Runtime PTX JIT (`CUDA_DISABLE_PTX_JIT=1`):** All CUDA kernels ship as precompiled, digest-pinned multi-arch `.ptxb` binaries (`sm_80`/`sm_89`/`sm_90`/`sm_120`); driver JIT compilation is disabled at startup so an attacker cannot coerce runtime compiler codegen inside the enclave.
2. **NVML Confidential Computing (`CC`) Hardware Parity Check:** The server queries NVML CC state + PCIe bounce-buffer encryption before opening listening sockets; if `--confidential` is requested on a non-CC GPU or unlocked prod unit, startup fails closed immediately.
3. **Post-Weight-Load Kernel Self-Confinement (`serve-boundary.coax`):** Immediately after `mmap`/uploading verified model weights and binding the loopback/TLS socket, the sidecar drops filesystem write, `execve`, and outbound socket capabilities via Linux `seccomp-bpf` / `Landlock` or macOS `Seatbelt`—and publishes its active confinement posture in `/server_info`.

```jai
// Illustrative post-load confinement state machine (modeled on psionic/lib/serve-boundary.coax)
ConfinementPhase :: enum u8 { init_unconfined; weights_verified; sandbox_locked; fault_halted; }

advance_to_serving :: (phase: ConfinementPhase, manifest_ok: bool, cc_ok: bool, sandbox_applied: bool) -> ConfinementPhase {
    if phase != ConfinementPhase.init_unconfined { return ConfinementPhase.fault_halted; }
    if !manifest_ok || !cc_ok || !sandbox_applied { return ConfinementPhase.fault_halted; }
    return ConfinementPhase.sandbox_locked;
}
```

---

## 5. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Bit-identical `manifest_root` computation between a detached manifest and a GGUF header with embedded `openagents.sig.v1` metadata, plus 1-bit tamper refusal.
2. Deterministic tensor-delta plan diffing a 4-tensor base manifest against a 1-tensor-modified target manifest (`3` local splices + `1` range fetch) and refusing unsigned target manifests.
3. Fault-injection simulation confirming `sig_out` zeroization when a corrupted device hash chain disagrees with the expected XMSS root.
