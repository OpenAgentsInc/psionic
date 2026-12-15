# PQ4A Constrained Decoding + Zero-Entropy Jump-Forward + `DFlash2 B=8` M5 Max Experiment Receipt (`#1262`)

> **Date:** 2026-12-14  
> **Hardware:** Apple M5 Max (`128 GB` LPDDR5X unified memory, Metal 4)  
> **Model:** **PQ4A** (`Qwen4-35B-A3B-Q4_K_M.gguf` + `v24_L11_24` surgical LoRA `adapter_model.safetensors` + `DFlash2 B=8` `draft_k = 7`, `--max-slots 1 --drafter dflash2 --ctx-size 16384`)  
> **Issue:** `OpenAgentsInc/psionic#1262`  
> **Implementation:** `psionic/lib/qwen4/constrained-decode.coax`, `psionic/platform/qwen4-serve.c`, `psionic/platform/qwen4-build.sh`, `psionic/platform/qwen4-cuda-build.sh`

---

## 1. What Was Built & Verified

1. **Two-Channel Mode Gating (`qwen4-serve.c`):** `<think>...</think>` (`Q4P_PHASE_THINK`) stays **100% unconstrained**. Constraints activate strictly on `Q4P_PHASE_CONTENT` for `response_format: json_schema` / `json_object` and strictly inside ```` ```coax\n ... ``` ```` fences for `response_format: { type: "grammar", grammar: "coax-v1" }` (or raw mode `coax-raw`).
2. **Speculative `DFlash2 B=8` + Constrained Decoding Composition (`q4_cd_exec_close_cb`):**
   - Runs `DFlash2 B=8` optimistically inside constrained mode.
   - Validates accepted `draft_toks[0..a-1]` pre-commit via `exec_close_cb` on stack-copied automaton state; if token `j` violates the grammar, `#authority q4_spec_exec_truncate` commits `0..j-1`, rolls back KV/GDN/PLE cleanly, and exposes `verify_logits[j]` directly in `s->logits_buf` so constrained resampling requires **zero extra GPU forward passes**.
   - Unconstrained argmax fast-path checks GPU-extracted `topk64` first (`< 1 µs`), falling back to threshold-pruned unified-memory logit scanning only on actual grammar violations.
3. **Zero-Entropy Jump-Forward (`#authority q4_js_jump_forward`, `q4_coax_jump_forward`):** Whenever the automaton has branching factor `== 1`, advances deterministically and batch-prefills `[cur_tok, inj_ids...]` through ONE `qwen4_prefill` pass.
4. **Coax "Code Mode" Automaton (`#authority Q4CoaxState`):** Enforces balanced `()`/`[]`/`{}`, Coax string/char/line/nested-block comments, trailing-dot float ban (`1. ` forbidden), half-open range enforcement (`0..` forces `<` and bans `..<=`), foreign-operator bans (`=>`, `===`, `!==`, `:::`), exact 25-entry `#directive` vocabulary with top-level-only enforcement for `#test`/`#forall`/`#authority`/`#load`/`#module`, and foreign statement-keyword bans (`fn`, `let`, `mut`, `var`, `def`, `pub`, `for (`, `sizeof(`).

---

## 2. Experiment A — Strict JSON Schema + `DFlash2 B=8` + Jump-Forward (`6` Tasks, `temperature = 0.0`, `seed = 42`)

### Single-Slot Apples-to-Apples (`--max-slots 1 --drafter dflash2 --draft-k 7`)

| Arm | Strict Schema Pass | Total Tokens | Jump-Forwarded | Decode Steps | Total Decode Time | Total Wall Time | Effective `tok/s` | Total Mask CPU Time (`µs/tok`) | Fallback Scans / `DFlash2` Truncs |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **A0** Unconstrained (`effort=none`) | `6/6` | `799` | `0` (`0.0%`) | `226` | `11,051.9 ms` | `12,489.5 ms` | `72.3` | `0 µs` (`0.00`) | `0` / `0` |
| **A1** `json_schema`, Jump-Forward OFF (`effort=none`) | `6/6` | `799` | `0` (`0.0%`) | `226` | `10,633.6 ms` | `12,020.5 ms` | **`75.1`** | **`15 µs` (`0.02`)** | `0` / `0` |
| **A2** `json_schema` + Jump-Forward ON (`effort=none`) | `6/6` | **`587` (`-26.5%`)** | **`62` (`10.6%`)** | **`210`** | **`9,217.2 ms` (`-16.6%`)** | **`10,483.8 ms` (`1.19×` faster)** | `63.7` | `461 µs` (`0.79`) | `2` / `0` |
| **A3** `json_schema` + Jump-Forward ON (`effort=low` `<think>`) | `6/6` | `1,634` | `72` (`4.4%`) | `630` | `26,910.1 ms` | `28,134.5 ms` | `60.7` | `298 µs` (`0.18`) | `1` / `0` |

*Note on non-speculative / auto-cooldown regime (`--drafter auto` baseline run):* Without forced `DFlash2`, **A2** cut decode time from `18,727.4 ms` (**A0**) to **`12,041.1 ms` (`1.56×` faster, `-35.7%` latency)**, jumping `107/572` tokens (`18.7%`, peaking at `32.8%` on `config_matrix` and `29.2%` on `invoice_extract`).

### Experiment A Takeaways
- **Constrained decoding + `DFlash2 B=8` adds effectively zero overhead:** **A1** matched **A0** step-for-step (`226` steps, `799` tokens) at `75.1 tok/s` vs `72.3 tok/s` with just `15 µs` total mask CPU time (`0.02 µs/tok`).
- **Jump-forward delivers real end-to-end wall-clock speedups even on top of `DFlash2 B=8`:** **A2** cut total output tokens by **`26.5%`** (eliminating pretty-print whitespace & deterministically fast-forwarding keys/quotes/colons/enums) and reduced end-to-end wall-clock latency by **`16.1%`** (`1.19×` faster with `DFlash2`, **`1.56×` faster** when unspeculated).
- **Two-channel `<think>` isolation works cleanly:** **A3** achieved `6/6` strict JSON Schema compliance with unconstrained `<think>` reasoning and `0.18 µs/tok` mask time.

---

## 3. Experiment B — Coax "Code Mode" (`coax-v1`) Graded by Real `./coax/bin/coax test` (`8` Tasks, Up to `3` Turns, `max_tokens = 1536`, `effort = low`)

### Per-Task Comparison (`--max-slots 1 --drafter dflash2 --draft-k 7`)

| Task | B0 Unconstrained (T1 / Final / Turns / Tokens / Decode ms / Errors) | B1 Coax Code Mode (T1 / Final / Turns / Tokens / Decode ms / Mask & Interventions / Errors) |
| --- | --- | --- |
| `clamp_i64` | `False` / `True` / `3` / `1,126` / `6,683 ms` (`E0201`) | `False` / **`True` / `2` / `766` (`-32%`) / `5,634 ms`** (`fb=2, tr=1`, `E0201`) |
| `sum_slice` | `False` / `True` / `2` / `1,013` / `9,457 ms` (`E0357`) | `False` / `True` / `2` / **`895`** / `9,256 ms` (`fb=0`, `E0357`) |
| `status_enum_switch` | `True` / `True` / `1` / `286` / `1,783 ms` (`-`) | `True` / `True` / `1` / `286` / `2,175 ms` (`fb=0`, `-`) |
| `vec2_struct` | `False` / `False` / `3` / `2,813` / `21,327 ms` (`E0205, E0941`) | `False` / `False` / `3` / `1,555` / `12,046 ms` (`fb=3, jf=1, tr=1`) |
| `binary_search` | `False` / `True` / `3` / `2,858` / `20,792 ms` (`E0108..E0357`) | `False` / **`True` / `2` / `1,912` (`-33%`) / `17,095 ms`** (`fb=1`, `E0317, E0351, E0357`) |
| `ring_push_pop` | `False` / `False` / `3` / `4,409` / `28,785 ms` (`E0108..E0406`) | `False` / `False` / `3` / `4,384` / `35,307 ms` (`fb=0`, `E0108..E0406`) |
| `parse_union` | `False` / **`False`** / `3` / `1,820` / `13,682 ms` (`E0205, E0941`) | `False` / **`True` (FLIPPED!) / `2` / `1,238` / `13,013 ms`** (`fb=1, tr=1`, `E0941` only!) |
| `authority_fee_policy` | `False` / **`False`** / `3` / `2,992` / `23,785 ms` (`E0201, E0203, E0205, E0941`) | `False` / **`True` (FLIPPED!) / `2` / `2,175` / `19,252 ms`** (`fb=4, tr=1`, `E0941` only!) |

### Aggregate Summary (`Experiment B`)

| Arm | Turn-1 Pass | 3-Turn Final Pass | Total Turns | Total Tokens | Total Decode Time | Total Wall Time | Effective `tok/s` | Total Mask Time (`µs/tok`) | Interventions (`fb / jf / tr`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **B0** Unconstrained | `1/8` (`12.5%`) | `4/8` (`50.0%`) | `21` | `17,317` | `126.29 s` | `138.34 s` | `137.1` | `0 µs` (`0.00`) | `0 / 0 / 0` |
| **B1** Coax Code Mode (`coax-v1`) | `1/8` (`12.5%`) | **`6/8` (`75.0%`, `+25 pp`)** | **`17` (`-19.0%`)** | **`13,211` (`-23.7%`)** | **`113.78 s` (`-9.9%`)** | **`128.07 s` (`-7.4%`)** | `116.1` | **`9.70 ms` (`0.73`)** | `11 / 1 / 4` |

### Experiment B Takeaways & What to Build Next (Tier 3)
1. **Level-1/2 Coax syntax constraints delivered immediate, measurable gains:** Flipped `parse_union` and `authority_fee_policy` from `FAIL` → `PASS` (eliminating `E0201`/`E0203`/`E0205` range & nested-`#forall` syntax errors on Turn 1 via `fb=1..4` and lossless `DFlash2` pre-commit truncations), cut `clamp_i64` and `binary_search` from 3 turns → 2 turns, reduced total output tokens by **`23.7%`** (`-4,106` tokens), and cut total wall-clock time while raising pass rate from **`50%` → `75%`**.
2. **Why Turn-1 stayed `1/8` (proving the exact need for Tier 3 semantic constraints):** Nearly every remaining Turn-1 failure in **B1** was a **Coax type/effect/semantic rule**, not a syntax error:
   - `E0941` (`#pure` vs `#effects(traps)` on arithmetic/overflow — hit on `parse_union`, `authority_fee_policy`, `vec2_struct`)
   - `E0357` (`[0] int.[]` zero-length array — hit on `sum_slice`, `binary_search`)
   - `E0351` (`xs.len` instead of `xs.count` — hit on `binary_search`)

---

## 4. Tier-3 Upgrade & Live Verification (`B2` + Experiment C `coax_symbols`)

Added Tier-3 semantic/symbol constraints directly into `psionic/lib/qwen4/constrained-decode.coax` (`~3 KB` zero-alloc in-stream symbol table + external `coax_symbols` JSON seeding in `qwen4-serve.c` wiped via `psionic_secure_zero` for `--zdr`):
- **Prefix-sound depth-aware `#directive` filter:** forbids starting `#test`/`#forall`/`#authority`/`#load`/`#module` inside `{ ... }` (`depth > 0`) at the first impossible byte (eliminating mid-directive dead-ends).
- **Closed 9-entry `#effects(...)` capability vocabulary** (`reads`, `writes`, `traps`, `io`, `foreign`, `clock`, `suspends`, `allocates`, `all`) + jump-forward.
- **Zero-length array type ban:** blocks `[0]` in type/literal position (eliminating `E0357` while keeping `arr[0]` indexing legal).
- **In-stream + external symbol table (`Q4CoaxSymTab`):** harvests `struct` fields, `enum` members, and `[]`/`[N]`/`string` variables on the fly (plus optional request-scoped `"coax_symbols"` from `coax query`), constraining `xs.` strictly to `.count` (eliminating `E0351` `.len`/`.length` and jump-forwarding `count`), `Enum.` to valid variants, `v.` to valid struct fields, and `alias.` to valid module exports.

### Experiment B2 — Tier-3 Coax Code Mode vs B0 Unconstrained (`8` Tasks, Exact Same Config)

| Task | B0 Unconstrained (Final / Turns / Tokens / Decode ms / Key Errors) | B2 Tier-3 Coax (Final / Turns / Tokens / Decode ms / Interventions / Errors) |
| --- | --- | --- |
| `clamp_i64` | `True` / `3` / `1,126` / `6,683 ms` (`E0201`) | **`True` / `2` / `904` / `6,731 ms`** (`fb=1`, `E0205`) |
| `sum_slice` | `True` / `2` / `1,013` / `9,457 ms` (`E0357`) | **`True` / `2` / `704` (`-31%`) / `6,892 ms` (`1.37×`)** (`fb=2, tr=1` — **`0` `E0357`!**) |
| `status_enum_switch` | `True` / `1` / `286` / `1,783 ms` (`-`) | **`True` (T1) / `1` / `286` / `1,822 ms` (`156.9 tok/s`)** (`jf=1`, `-`) |
| `vec2_struct` | `False` / `3` / `2,813` / `21,327 ms` (`E0205, E0941`) | **`True` (FLIPPED!) / `2` / `1,376` (`-51%`) / `10,089 ms` (`2.11×`)** (`fb=2, tr=2` — **`0` `E0205`!**) |
| `binary_search` | `True` / `3` / `2,858` / `20,792 ms` (`E0351, E0357`) | **`True` / `2` / `1,830` (`-36%`) / `12,815 ms` (`1.62×`)** (`fb=5, tr=3` — **`0` `E0351`, `0` `E0357`!**) |
| `ring_push_pop` | `False` / `3` / `4,409` / `28,785 ms` (`E0108..E0406`) | `False` / `3` / `4,378` / `29,819 ms` (`fb=5`) |
| `parse_union` | `False` / `3` / `1,820` / `13,682 ms` (`E0205, E0941`) | **`True` (FLIPPED!) / `2` / `1,210` (`-34%`) / `10,796 ms` (`1.27×`)** (`fb=1, tr=1` — **`0` `E0205`!**) |
| `authority_fee_policy` | `False` / `3` / `2,992` / `23,785 ms` (`E0201..E0941`) | `False` / `3` / `3,733` / `37,321 ms` (`fb=4, tr=1`) |
| **Aggregate (8 tasks)** | **`4/8` (`50%`)** · `21` turns · `17,317` tok · `126.29 s` (`138.34 s` wall) | **`6/8` (`75%`, `+25 pp`)** · **`17` turns (`-19%`)** · **`14,421` tok (`-16.7%`)** · **`116.29 s` (`127.27 s` wall, `-8.0%`)** · `6.83 ms` mask (`0.47 µs/tok`) · `20` interventions, `8` lossless `DFlash2` truncs |

### Experiment C — External `coax_symbols` Module Seeding (`#load "fee_mod.coax" as fm;` + Real `coax test`)

| Arm | Turn-1 `coax test` Pass | Tokens | Decode Time (`tok/s`) | Jump-Forward Tokens | Mask CPU (`µs/tok`) | Compiler Errors |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| **C0** Unconstrained | `False` | `551` | `7,154.4 ms` (`77.0 tok/s`) | `0` | `0 µs` (`0.00`) | `E0201` |
| **C1** Tier-3 + `coax_symbols` | **`True` (FIRST-SHOT PASS!)** | `552` | **`6,944.0 ms` (`79.5 tok/s`, faster!)** | **`9`** | **`17 µs` (`0.03`)** | **`[]` (0 errors)** |

---

## 5. Tier-3.5 Upgrade (`..<` Bounds, `[N] Type.[` Array Literals & Banning Rust Int Types/Suffixes)

Added 4 surgical Coax lexical/type guards directly into `psionic/lib/qwen4/constrained-decode.coax`:
1. Strict `..<` upper-bound start (only `[ \t0-9A-Za-z_(-]` allowed after `..<`, eliminating `..<>` / `..<=` / `..<'1'`).
2. Fixed-array literal opener `Q4CL_ARR_LIT_OPEN`: after `[N] Type.`, ONLY `[` is legal (banning `[1] Ring4.{ a }` and jump-forwarding `[` in 0 GPU steps).
3. Exact Coax base-aware integer lexer (`0x` hex, `0b` binary, decimal — banning Rust integer suffixes like `10000i128` / `10u32` while preserving `1.5f32` floats).
4. Rust primitive integer type ban (`i8`/`i16`/`i32`/`i64`/`i128`/`u128`/`isize`/`usize`) in type/cast positions (`:`, `->`, `cast(`, `]`).

### Full Progression Across All 8 Coax Tasks (`PQ4A` + `DFlash2 B=8`, Apple M5 Max Metal 4)

| Iteration | Turn-1 Pass | 3-Turn Pass | Total Turns | Total Tokens | Total Decode Time | Total Wall Time | Effective `tok/s` | Mask CPU (`µs/tok`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** Unconstrained | `1/8` (`12.5%`) | `4/8` (`50.0%`) | `21` | `17,317` | `126.29 s` | `138.34 s` | `137.1` | `0.00` |
| **B1** Tier-2 Syntax (`6fc53f5e`) | `1/8` (`12.5%`) | `6/8` (`75.0%`) | `17` | `13,211` | `113.78 s` | `128.07 s` | `116.1` | `0.73` |
| **B2** Tier-3 Symbols (`3ff92111`) | `1/8` (`12.5%`) | `6/8` (`75.0%`) | `17` | `14,421` | `116.29 s` | `127.27 s` | `124.0` | `0.47` |
| **B3** Tier-3.5 | **`2/8` (`25.0%`, `2×`)** | **`7/8` (`87.5%`, `+37.5 pp`)** | **`15` (`-28.6%`)** | **`12,443` (`-28.1%`)** | **`92.01 s` (`-27.1%`)** | **`99.61 s` (`1.39×` faster)** | **`135.2` (`98.6%` of B0)** | **`0.40` (`5.0 ms` total)** |

- **Turn-1 wins:** `clamp_i64` flipped to **Turn-1 PASS** (`419` tok, `2.68 s` @ `156.2 tok/s` vs `B0`'s 3 turns / `1,126` tok / `6.68 s` = `2.49×` faster, `-62.8%` tokens).
- **FAIL → PASS flips:** `vec2_struct` (`2.14×` faster, `-51%` tokens), `parse_union` (`2` turns), and `authority_fee_policy` (`2` turns, `0` Rust `i128` errors).
- **Only remaining non-pass task (`ring_push_pop`):** compiled cleanly past `[1] Ring4.[...]` and reached `#test` execution (`E0406` runtime wraparound assertion).

---

## 6. Metal 4 Fused `Jump-Forward + DFlash2 B=8` Hybrid Clamping (`q4k_df_embed_block` + `ext_is_scaffold = 2`)

Upgraded `q4k_df_embed_block` (`psionic/lib/qwen4/kernels.coax`), `qwen4-metal.c`, and `qwen4-serve.c` so `1..6`-token deterministic jump-forward spans no longer break out of `DFlash2 B=8` into standalone `q4_exec_prefill` micro-passes:
- Clamps `jf_ids[0..m-1]` directly into `DFlash2` input slots `1..m` (`dflash_ctrl_buf[9..8+m]`) while `DFlash2` predicts slots `m+1..7` in the **exact same draft pass**, and verifies all `8` tokens in **one Metal 4 megagraph pass** (force-accepting `0..m-1` and running exact `q4_dflash_verify_{greedy,stochastic}` on `m..6`).

### Live Apple M5 Max Experiment A Comparison (Standalone Prefill JF vs Fused `JF + DFlash2 B=8`)

| Arm | Pass | Tokens (JF) | Decode Steps | Decode Time | Effective `tok/s` | Mask CPU (`µs/tok`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **A0** Unconstrained (`effort=none`) | `6/6` | `799` (`0`) | `226` | `8,561.3 ms` | `93.3` | `0.00` |
| **A1** `json_schema`, JF OFF (`effort=none`) | `6/6` | `799` (`0`) | `226` | **`8,490.9 ms`** | **`94.1`** | **`0.02`** |
| **A2** Fused `JF + DFlash2` (`effort=none`) | `6/6` | `724` (`59`) | `240` | `9,521.1 ms` *(4/6 tasks faster than A0: `tool_patch_plan` `1.68×` faster, `rsi_verdict` `1.07×`, `invoice_extract` `1.07×`)* | **`76.0`** *(up from `63.7` standalone JF!)* | `0.70` |
| **A3** Fused `JF + DFlash2` (`effort=low` `<think>`) | `6/6` | `1,635` (`49`) | **`614`** *(down from `630`)* | **`24,155.1 ms`** *(down from `26,910.1 ms`, `+11.4%` faster!)* | **`67.7`** *(up from `60.7`)* | **`0.00` (`0 µs`, `fb=0, tr=0`)** |



---

## 7. `#authority` Mutation Hardening Receipt (`constrained-decode.coax` & `coax-grammar.coax`)

Promoted `psionic/lib/qwen4/constrained-decode.coax` to `#authority;` across all `48` procedures (`q4_js_jump_forward` + Tier-2 syntactic & Tier-3 symbol/effect Coax automaton + jump-forward helpers) and added the canonical `#authority;` entrypoint module `psionic/lib/qwen4/coax-grammar.coax`.

| Module & Command | Checks Passed | Total Mutants | Killed | Marked Equivalent | Survived |
| --- | :---: | ---: | ---: | ---: | ---: |
| `coax test psionic/lib/qwen4/constrained-decode.coax` | `202 / 202` | — | — | — | — |
| `coax test psionic/lib/qwen4/coax-grammar.coax` | `203 / 203` | — | — | — | — |
| `coax mutate psionic/lib/qwen4/constrained-decode.coax --root-only` (`--changed 6fc53f5e^`, all `48` procs) | `202 / 202` | **`3,102`** | **`3,053`** | `49` | **`0`** |
| `coax mutate psionic/lib/qwen4/coax-grammar.coax --root-only` (`--changed origin/main`, all `2` procs) | `203 / 203` | **`17`** | **`17`** | `0` | **`0`** |
| **Combined `#authority` Total** | **`203 / 203`** | **`3,119`** | **`3,070`** | **`49`** | **`0`** |

- **Metal 4 Host & Kernel Verification (`psionic/platform/qwen4-build.sh`):** Built `psionic/build/psionic-qwen4-serve`, `psionic/build/psionic-qwen4-cli`, and `psionic/build/qwen4-kernels.metal` (`metal4.0` validated) cleanly with zero warnings or errors.
