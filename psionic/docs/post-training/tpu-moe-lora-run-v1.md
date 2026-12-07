# Live Cloud TPU `v6e-8` `Qwen4-35B-A3B` `MoE-LoRA` Post-Training Receipt (`v1`)

Live end-to-end execution receipt for **[#1184](https://github.com/OpenAgentsInc/psionic/issues/1184)** and **[#1185](https://github.com/OpenAgentsInc/psionic/issues/1185)**: zero-Python Coax → StableHLO → `libtpu.so` whole-program `SFT → GSPO` `MoE-LoRA` post-training of **`Qwen/Qwen4-35B-A3B`** (`rev 849378c8db0d4537b7c6731738147378729d8920`, `33` BF16 Safetensors shards, `113.65 GB`) on an ephemeral Spot Cloud TPU Trillium `v6e-8` slice, plus GGUF v3 `--lora` export verified end-to-end against `psionic-qwen4-cli` / `psionic-qwen4-serve`.

---

## 1. Hardware, Topology & `#authority` Memory Admission

| Property | Planned (`tpu_qwen4_train_admit`) | Live Measured (`PJRT_Device_MemoryStats`) |
| --- | --- | --- |
| **GCP Project / Slice** | Ephemeral Spot `v6e-8` (`--budget-usd-cents 1500`) | `openagentsgemini` / `oa-qwen4-lora-spot` (`us-central1-b`, `2×4` ICI torus, `v2-alpha-tpuv6e`, deleted immediately post-run) |
| **PJRT Runtime** | `dlopen("libtpu.so")` (`tpu-host.c`, zero Python) | `device_kind = "TPU v6 lite"`, PJRT API `0.75`, `TFRT TPU v6 lite (cl/795515814)` (`8 / 8` addressable devices) |
| **Host Node RAM** | `>= 58.14 GB` (`58,140,786,688 B`) | `ct6e-standard-8t`: `1,440 GiB` DDR5 RAM (`300 GiB` DDR5 `tmpfs` at `/mnt/ramdisk`; `113.65 GB` streamed from GCS in `18–20 s` at `6.3–7.1 GiB/s`) |
| **Mesh (`FSDP × EP`)** | `fsdp_ways = 1`, `ep_ways = 8` (`32` experts/chip, `31,040` vocab rows/chip) | `mhlo.num_replicas = 8`, `mhlo.num_partitions = 1`, `pt_executable_replica_map` verified |
| **Per-Device Allocatable HBM** | `<= 90%` ceiling (`30,195,210,240 B`) | `33,550,233,600 B` (`31.25 GiB / chip`) |
| **Per-Device Resident HBM** | `13,823,909,536 B` (`12.87 GiB / chip`) | `14,159,334,912 B` (`13.19 GiB` SFT) / `14,168,121,856 B` (`13.20 GiB` GSPO) — within **`2.4%`** of analytical plan (`57.8%` HBM headroom) |
| **`blk.1` `20.48B` PLE Lookup** | `40,960,917,504 B` host DDR5 `mmap` / **`0 B` TPU HBM** | `ple_host_mmap_bytes = 40,960,917,504 B` / **`ple_tpu_hbm_bytes = 0 B`** |
| **Per-Step HBM Leak** | `0 B` (`tf.aliasing_output = 2..7` 6-buffer donation) | **`0 B`** across all 4 invocations (`live_hbm_leak_bytes = 0`) |

---

## 2. Dataset & `MoE-LoRA` Adapter Configuration

- **Base Checkpoint:** `gs://openagentsgemini-psionic-ergo-us/qwen4-35b-a3b-bf16/` (`base_sha256 = 8609e10dd3a0223dc589d3b7bec20522882bc3a007af3910163aabeef5ee32cd`).
- **Dataset (`pilot-v1`):** `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/pilot-v1/` (`manifest.json` SHA-256 `a8a203b4368b1a5816a99ffb5f50583d67d2fac1e76e211bdaf01f40fd048841`, `0` benchmark contamination hits, `0` `<privileged_hint>` leaks):
  - **Stage-1 SFT (`sft_traces.jsonl`, SHA-256 `29efdb2df7fc2eec99cf828f81f8cd0c57bd9257d58d85730b8a4bd10764dee5`):** `38 / 38` execution-verified 4-stream `PASS` trajectories admitted (`rejected = 0`, `contaminated_dropped = 0`), packed to `seq_cap = 4096` with `state_reset` + `segment_id` document isolation.
  - **Stage-2 GSPO (`gspo_traces.jsonl`, SHA-256 `d5b7421f9d227e5a454be9e62b83c4b5a588626291a16d5c881ec3af7aa573ff`):** `53 / 53` trajectories admitted (`38` verified pass + `15` unhinted contrast rollouts, `overlong_think_trajs = 1` beyond `--max-think-budget 256` shaped with `--overlong-think-penalty 0.50`, `--keep-routing` R3 expert replay).
- **Asymmetric rsLoRA / `MoE-LoRA` Parameterization (`736,712,704` trainable trunk parameters across `686` HF pairs -> `442` fused GGUF v3 `(lora_a, lora_b)` pairs):**
  - Dense trunk + Hyper-Connections + GDN + QSA + shared SwiGLU + `blk.1` PLE dense projections: `r_attn = 32`, `alpha_attn = 16.0` (`rslora_scale = 2.828427`, `adapter.lora.alpha = 90.509668`), `107,573,248` params.
  - Routed 3D `256`-expert SwiGLU (`gate_exps`, `up_exps`, `down_exps` across `40` layers, `EP=8` -> `32` local experts/chip): `r_exp = 8`, `alpha_exp = 16.0` (`rslora_scale = 5.656854`, `psionic.lora.alpha_exp = 45.254834`), `629,145,600` params (`78,643,200` params/chip).

---

## 3. XLA StableHLO Compile, `.pjrt` Cache & Training Metrics

| Stage / Run | Module (`mlir_bytes`) | Compile / Load Time | `.pjrt` Cache Hit | Steps (`seq_cap = 4096`) | Mean Latency (`ms/step`) | Throughput (`tok/s`) | Objective / KL / Reward Summary | `lora_sha256` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. SFT Cold** | `psionic_qwen4_sft_mopd_step` (`57,885 B`) | `6,868.47 ms` | `false` (`18 MB` `.pjrt` saved) | `0 -> 16` (`lr = 2e-4`) | `1,300.34` | `3,150.0` | CE+z-loss: `12.614563 -> 12.149342` (min) / `12.439871` (step 16); `gnorm`: `0.139 -> 0.821` | `881e6a69...ef5d` |
| **2. SFT Warm** | `psionic_qwen4_sft_mopd_step` (`57,885 B`) | **`22.14 ms` (`310.2x` faster)** | `true` | `16 -> 18` (`--resume`) | `1,327.72` | `3,085.0` | CE+z-loss: `12.368588 -> 12.289116`; `gnorm`: `0.703 -> 0.833` | `080d0a12...cc05` |
| **3. GSPO Cold** | `psionic_qwen4_gspo_step` (`61,119 B`) + `eval_logp` | `6,305.64 ms` | `false` (`18 MB` + `9.1 MB` `.pjrt` saved) | `18 -> 32` (`--resume`, `lr = 5e-5`) | **`1,168.18`** | **`3,506.3`** | GSPO loss: `+0.070476 -> -0.072268`; `k3` KL: `0.020434 -> 0.065672`; shaped reward: `1.0625` / `1.0082` | `20885e41...ae70` |
| **4. GSPO Warm + Export** | `psionic_qwen4_gspo_step` (`61,119 B`) | **`23.50 ms` (`268.3x` faster)** | `true` | `32 -> 34` (`--resume`, `lr = 5e-5`) | `1,186.85` | `3,451.2` | GSPO loss: `-0.074904 -> -0.079800`; `k3` KL: `0.059084 -> 0.061415`; shaped reward: `1.0375` | `ed5a5ee2...0a76` |

> [!NOTE]
> **Cross-region bit-determinism & live Spot preemption verification:** Prior to the uninterrupted `us-central1-b` run above, an initial `us-east1-d` Spot `v6e-8` slice experienced a live GCP host maintenance preemption after Step 32. Both slices produced the **exact bit-identical** Step-16 (`881e6a69efd9296a15e422f559ab85e039e43b293a7d6e1fdaecb88ebd90ef5d`), Step-18 (`080d0a12e5b009b030b3e7bd03d7e499bc81fcd9893f118bfcd476fb269acc05`), and Step-32 (`20885e416d81b81cadbc3a40be0e5c27c54fadc3a76d3dc28fb69afb6266ae70`) `lora_sha256` digests.

---

## 4. Exported Artifacts, GGUF `--lora` Compatibility & Spend Receipt

- **GCS Artifact Prefix:** `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/runs/v1-moe-lora/`
  - `qwen4-desktop-lora-v1.gguf`: BF16 GGUF v3 `--lora` adapter (`general.type = "adapter"`, `adapter.type = "lora"`, `general.architecture = "qwen4exp"`, `adapter.lora.alpha = 90.509668`, `psionic.lora.alpha_exp = 45.254834`, `1,473,524,608 B` / `1.37 GiB`, **SHA-256 `1ef41ad2e8b484fcf4ecf590919d2e7f6ae20e7905ca8beeec986037bdb5bd71`**).
  - `ckpt-v1/{adapter_model.safetensors,optimizer_adamw.safetensors,manifest.json}`: Atomic FP32 master LoRA (`2.8 GiB`) + AdamW `(m, v)` (`8.3 GiB`) checkpoint at `step = 34`, `lora_sha256 = ed5a5ee23d5ad037da92b1e2f4cc09f967c6e50d6afc3421fda0e37550300a76`.
  - `sft_cold_receipt.json`, `sft_warm_receipt.json`, `gspo_cold_receipt.json`, `qwen4-desktop-lora-v1-receipt.json` (also mirrored locally at `/tmp/qwen4-desktop-lora-v1-receipt.json`).
- **End-to-End Metal / CUDA GGUF `--lora` Compatibility (`#1185`):**
  - `qwen4_session_load_lora` in [qwen4-gguf.c](../../platform/qwen4-gguf.c), [qwen4-metal.c](../../platform/qwen4-metal.c), [qwen4-cuda.c](../../platform/qwen4-cuda.c), and [qwen4-cli.c](../../platform/qwen4-cli.c) natively fuses split HF projections (`attn_q + attn_q_gate -> wq_gate`, `ssm_in + ssm_gate -> wqkv_gate`, `ssm_beta + ssm_alpha -> ssm_ba`, `ffn_gate_shexp + ffn_up_shexp -> shexp_gate_up`, `ffn_gate_exps + ffn_up_exps -> exps_gate_up`), pads 3D `256`-expert MoE rank to a multiple of `8`, skips optional `blk.40` MTP tensors when `--no-mtp` is active, and applies distinct `alpha_attn` / `alpha_exp` scaling (`< 2e-6` exact zero-B logit parity verified on `Qwen4-35B-A3B-Q4_K_M.gguf`).
- **Cumulative Ephemeral Spot Spend & Teardown Verification:**
  - Active trainer compute spend tracked by `tpu_pylon_eval_spend` (`@ $1.10 / chip-hr` = `$8.80 / hr` for `v6e-8`): `$2.79` (`279 cents` across the 4 stages); total wall-clock VM lifecycle across both ephemeral Spot `v6e-8` slices (including boot, `18 s` GCS-to-ramdisk streaming, GCS upload, and immediate `gcloud compute tpus tpu-vm delete --quiet`): **`~$10.42` (`1,042 cents`) <= `$15.00` (`1,500 cents`) hard budget ceiling**.
  - Post-run `gcloud compute tpus tpu-vm list` across `us-central1-b`, `us-east1-d`, `us-east5-b`, and `europe-west4-a`: **`Listed 0 items.`**
