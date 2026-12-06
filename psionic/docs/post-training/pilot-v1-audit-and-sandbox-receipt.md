# `#1183` (`P1`) Execution-Verified Trajectory Factory, Concurrent Sandbox Pool, & `pilot-v1` `#authority` Audit Receipt

End-to-end verification receipt for [`OpenAgentsInc/psionic#1183`](https://github.com/OpenAgentsInc/psionic/issues/1183) (`[Qwen4 Post-Train P1]`), covering:
1. Zero-surviving-mutant `#authority` verification across all five post-training data, sandbox, and evaluation modules (`2,058` total mutants, `0` survived),
2. Concurrent 32-worker / 128-episode ephemeral container & Copy-on-Write sandbox stress benchmarks on both **Linux `6.18.49` rootless `unshare` + kernel `overlayfs` (`/dev/shm` tmpfs)** and **macOS Apple M5 Max APFS `clonefile` + `sandbox-exec`**, sustaining **`0.108 ms` mean / `0.395 ms` max** reset on Linux and **`7.540 ms` mean / `16.366 ms` max** reset on macOS (`< 150 ms` SLA) with **`0` cross-rollout leaks**, and
3. Deterministic SHA-256, 8-stage `trace-dag.coax` / Ch 136 token-only `assistant_mask`, `pack-doc.coax` 4K sequence packing, and 5-suite `ExposureLedger` decontamination audit of `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/pilot-v1/` (including all `250` `oa-desktop-bench` tasks).

- **Date:** 2026-12-06 (`UTC`)
- **Tracking Issue:** [`OpenAgentsInc/psionic#1183`](https://github.com/OpenAgentsInc/psionic/issues/1183) (coordinates with [`#1181`](https://github.com/OpenAgentsInc/psionic/issues/1181))
- **Native Coax CLIs:** [`psionic/tools/oa-sandbox-pool.coax`](../../tools/oa-sandbox-pool.coax) · [`psionic/tools/oa-dataset-audit.coax`](../../tools/oa-dataset-audit.coax) · [`psionic/tools/oa-desktop-bench.coax`](../../tools/oa-desktop-bench.coax)
- **Related Docs:** [Post-Training Overview](README.md) · [Desktop Coding Agent Plan](desktop-coding-agent-plan.md) · [Shootout Results](shootout-results.md) · [Terminal-Bench 2.0 Baseline](terminal-bench-baseline.md) · [Desktop-Bench 250 Baseline](desktop-bench-baseline.md)

---

## 1. `#authority` Post-Training Module Mutation Receipts (`0` Surviving Mutants)

Verified via `./coax/bin/coax test --pkg coax=coax/lib` and `./coax/bin/coax mutate --pkg coax=coax/lib`:

| `#authority` Coax Module | Responsibility | Total Mutants | Killed | Marked Equivalent | Survived |
| --- | --- | ---: | ---: | ---: | ---: |
| [`psionic/lib/post-train/trace-dag.coax`](../../lib/post-train/trace-dag.coax) | Wire-level ATIF v1.6 call-DAG coalescer, Ch 136 token-only `assistant_mask` auditor, 8-stage markup & dead-sandbox hygiene gate | `615` | `612` | `3` | **`0`** |
| [`psionic/lib/post-train/pack-doc.coax`](../../lib/post-train/pack-doc.coax) | Best-fit `32K`/`64K`/`4K` sequence packer, `doc_id` QSA/MLA isolation, 3D M-RoPE reset, 30-layer GDN + `blk.1` PLE 9-tap `conv1d` resets | `368` | `366` | `2` | **`0`** |
| [`psionic/lib/post-train/contaminate.coax`](../../lib/post-train/contaminate.coax) | Ch 247 `ExposureLedger` 3-tier repo slug, commit SHA prefix, and rolling 64-bit Karp-Rabin 13-gram decontamination gate | `475` | `473` | `2` | **`0`** |
| [`psionic/lib/post-train/desktop-bench.coax`](../../lib/post-train/desktop-bench.coax) | Ch 239 3-digest benchmark pin `(cases_sha256, scorer_sha256, policy_sha256)`, 5-metric aggregator, Ch 240–241 bootstrap promotion gate | `454` | `439` | `15` | **`0`** |
| [`psionic/lib/post-train/sandbox-pool.coax`](../../lib/post-train/sandbox-pool.coax) | Container/sandbox episode classifier (`pass_1_0` / `fail_0_0` / `unscorable_dead`) & `< 150 ms` concurrent reset SLA gate | `146` | `146` | `0` | **`0`** |
| **Total Across `psionic/lib/post-train/`** | **End-to-end verified in [`psionic/lib/post-train/mod.coax`](../../lib/post-train/mod.coax)** | **`2,058`** | **`2,036`** | **`22`** | **`0`** |

---

## 2. Concurrent Container / Sandbox Pool Reset & Non-Leakage Stress Receipt (`#1183` Gate 2)

Executed via [`psionic/tools/oa-sandbox-pool.coax`](../../tools/oa-sandbox-pool.coax) (`--concurrency 32 --episodes 128 --timeout-ms 400`), where every episode inside each concurrent worker slot:
1. Probes for any leaked `OA_SANDBOX_SECRET_CANARY` env var or `LEAK_CANARY.txt` file from a prior wave on the same slot,
2. Attempts outbound TCP egress (`1.1.1.1:80`) to verify network isolation (`deny network*` / isolated `--net` namespace with `lo` down),
3. Writes `LEAK_CANARY.txt`, mutates tracked `src/lib.py`, writes `$TMPDIR/stray.txt`, and forks a detached background sleeper grandchild `(sleep 30 &)` to test process-group / PID-namespace reaping, and
4. Executes a deterministic 3-way mix (`5/8` passing unit tests → `pass_1_0`, `2/8` broken assertion failures → `fail_0_0`, `1/8` `sleep 10` hangs killed at `400 ms` → `unscorable_dead` with `advantage_weight = 0.0`).

| Metric | Linux `coderos-4080` (`Linux 6.18.49 x86_64`, Rootless `unshare -Urpf --mount --uts --ipc --net` + Kernel `overlayfs` on `/dev/shm`) | macOS Apple M5 Max (`Darwin arm64`, APFS `/bin/cp -c -R` `clonefile` + `sandbox-exec (deny network*)` + pgrp `SIGKILL`) | `#1183` Acceptance Gate |
| --- | --- | --- | --- |
| **Concurrent Workers × Total Rollouts** | `32` concurrent workers × `128` rollouts (`4` waves) | `32` concurrent workers × `128` rollouts (`4` waves) | Concurrent load |
| **Mean Snapshot Reset Latency** | **`0.108 ms`** (`108 µs`) | **`7.540 ms`** (`7,540 µs`) | `< 150.0 ms` |
| **`p95` Snapshot Reset Latency** | **`0.327 ms`** (`327 µs`) | **`12.077 ms`** (`12,077 µs`) | `< 150.0 ms` |
| **Max Snapshot Reset Latency** | **`0.395 ms`** (`395 µs` — **`379.7×` below cap**) | **`16.366 ms`** (`16,366 µs` — **`9.16×` below cap**) | **`< 150.0 ms` (`PASS`)** |
| **Outcome Separation (`pass` / `fail` / `unscorable`)** | `80` `pass_1_0` / `32` `fail_0_0` / `16` `unscorable_dead` | `80` `pass_1_0` / `32` `fail_0_0` / `16` `unscorable_dead` | Exact separation (`PASS`) |
| **Cross-Rollout File / Proc / Env / Net Leaks** | **`0` (`0 / 128` episodes + `0 / 32` final sweep)** | **`0` (`0 / 128` episodes + `0 / 32` final sweep)** | **`0` leaks (`PASS`)** |
| **Total 128-Episode Wall Time** | `1,955 ms` (`1.96 s`) | `3,676 ms` (`3.68 s`) | — |

Reproduce locally:
```bash
coax/web/tool.sh psionic/tools/oa-sandbox-pool.coax --concurrency 32 --episodes 128 --timeout-ms 400
```

---

## 3. Deterministic `pilot-v1` Dataset & 5-Suite `ExposureLedger` Audit Receipt (`#1183` Gate 3)

Executed via [`psionic/tools/oa-dataset-audit.coax`](../../tools/oa-dataset-audit.coax) over `gs://openagentsgemini-psionic-ergo-us/qwen4-post-train/pilot-v1/` (`manifest_sha256: a8a203b4368b1a5816a99ffb5f50583d67d2fac1e76e211bdaf01f40fd048841`):

### 3.1 Five-Suite `ExposureLedger` & Three-Digest Benchmark Pinning (`0` Cross-Suite Overlap)

| Registered Protected Suite | Tasks / Entries | `cases_sha256` | `scorer_sha256` | `policy_sha256` | Cross-Suite Overlap |
| --- | --- | --- | --- | --- | --- |
| **`Terminal-Bench 2.0`** | `2` repos + commit `69671fba...` | — | — | — | **`0`** |
| **`SWE-bench Verified`** | `13` canonical repos | — | — | — | **`0`** |
| **`oa-shootout-v1`** | `12` tasks (`4` categories) | `98863d4621de12c6b05bb157acb9a969564a7aba8b09ee5eaef76852692be3c0` | `4213e266e7cf14006f9ef11648e12f56ef24a67212f8a8ab132d16231427b075` | `56a02c86523666683ee1926b480da1c4eec889c3a8bc6d950aa2ebfb79ed7763` | **`0`** |
| **`oa-desktop-bench`** | **`250` tasks (`6` categories)** | `7c178e4e6522b3425186782436cc4bfeac11fe5951f852cab949423f2d97e10d` | `845218e934945907bf37176633ce4ac7d3dd6df1ea796e378229b511effdaa6a` | `3e35f6af5bea120eb44b5a7170126a67cf44baba876740a2be0cc74e7e1a4724` | **`0`** |
| **Combined `ExposureLedger` State** | **`277` repos · `263` commits · `3,741` 13-grams** | — | — | — | **`0` (`PASS`)** |

### 3.2 `pilot-v1` Shards Audited Through All 8 Hygiene Stages, Ch 136 Token Mask, & 4K Sequence Packing

Every ATIF v1.6 call across all three GCS shards was verified against Qwen4's exact `248,320`-vocab BPE special token IDs (`im_start=248045`, `im_end=248046`, `think=248068..248069`, `tool_call=248058..248059`, `tool_response=248066..248067`, `pad=248044`) with `check_proto_mask = true`:

| `pilot-v1` Shard | Bytes & Verified SHA-256 | ATIF Calls → Coalesced Trajectories | Stream Breakdown (`A` / `B` / `C` / `D`) | Coalesced / Dedup-Saved / Ch 136 Supervised Tokens | Packed `4K` Bins | Contam / Hygiene / Hint Leaks |
| --- | --- | --- | --- | --- | ---: | --- |
| **`sft_traces.jsonl`** | `1,076,452 B`<br>`29efdb2df7fc2eec99cf828f81f8cd0c57bd9257d58d85730b8a4bd10764dee5` | `186` calls → **`38 / 38` admitted** (`100%`) | `9` `repo2task` · `9` `privileged_self_distill` · `10` `fault_recovery` · `10` `coax_formal` | `30,580` coalesced · `65,491` saved · **`20,065` supervised** | `8` | **`0` / `0` / `0` (`PASS`)** |
| **`gspo_traces.jsonl`** | `1,454,028 B`<br>`d5b7421f9d227e5a454be9e62b83c4b5a588626291a16d5c881ec3af7aa573ff` | `246` calls → **`53 / 53` admitted** (`38` pass + `15` contrast) | `18` `repo2task` · `9` `privileged_self_distill` · `10` `fault_recovery` · `16` `coax_formal` | `42,498` coalesced · `88,199` saved · **`26,367` supervised** | `11` | **`0` / `0` / `0` (`PASS`)** |
| **`batch0_traces.jsonl`** | `229,846 B`<br>`250b1b8a5b3017ee4d0523f1a23bb2e24e21fe25e171bd3dd66c83fa2c0866ef` | `40` calls → **`8 / 8` admitted** (`100%`) | `2` `repo2task` · `0` `privileged_self_distill` · `3` `fault_recovery` · `3` `coax_formal` | `6,389` coalesced · `14,617` saved · **`4,088` supervised** | `2` | **`0` / `0` / `0` (`PASS`)** |

Reproduce locally:
```bash
coax/web/tool.sh psionic/tools/oa-dataset-audit.coax --dir <local-pilot-v1-dir>
```
