# 319. Pretraining forensics: silent bugs, bitwise determinism and post-mortem playbooks

> **Status: unimplemented — design draft.** This chapter catalogs the 15
> deadliest **silent** pretraining bugs — bugs that never crash, never emit
> `NaN`, and still let loss go down while silently costing `0.03–0.30` nats
> (`20%–60%` of your compute budget!) — alongside step-0/step-100 sanity gates
> and bitwise-deterministic reduction trees. No production post-mortem incident
> is qualified here.

A bug that throws a `CUDA illegal memory access` or `loss = NaN` on step 3 is a
gift: you fix it in an hour. The nightmare of pretraining engineering is the
**silent bug**: neural networks are resilient enough to learn *around* broken
positional phases, leaked masks, wrong weight-decay groups, and skewed gradient
denominators — burning \$500,000 of GPU time to produce a model curiously `1.8x`
worse than its compute budget! Every Psionic trainer must pass mandatory
**automated invariant assertions** against all 15 silent killers below before
burning a single GPU hour.

## 1. The 15 deadliest silent pretraining bugs (and exact automated traps)

| # | Silent Bug (`0` Crashes, Loss Still Drops!) | Typical Damage | Exact Automated Trap / Unit Gate |
| :-: | :--- | :---: | :--- |
| **1** | **Label shift off-by-one or double-shift:** Wrapper shifts `labels = ids[1:]` *and* internal model also shifts `logits[:-1]`, predicting $x_{t+2}$ instead of $x_{t+1}$ (or worse, `x_t` identity copy $\to$ loss `0.001`!). | Catastrophic | Check step-0 loss equals $\ln V \pm 0.08$, **and** verify overfit on a 4-token deterministic sequence `A B C D` predicts exact `B` at slot `0`! |
| **2** | **Applying weight decay to `RMSNorm` gains, `1D` biases, or embeddings/biases improperly:** Decaying `RMSNorm` gain $\gamma \to 0$ shrinks residual branch outputs or forces upstream weights to compensate bizarrely. | `+0.02–0.05` nats | Assert `param_group["weight_decay"] == 0.0` for all `ndim < 2` tensors (`norms`, `biases`, router biases, scalar gates $\alpha_\ell$). |
| **3** | **Cross-document attention bleed in packed rows:** Packing docs `[doc1, doc2]` with `EOS` token between them *without* resetting `pos_ids` to `0` or passing `cu_seqlens` to FlashAttention. | `+0.03` nats + context hallucinations | **Perturbation isolation test:** Flip token `0` of `doc1`; assert max abs logit/grad diff on `doc2` is **`== 0.0` bit-exact**! |
| **4** | **Per-rank `mean()` instead of global valid-token denominator:** Averaging loss per micro-batch/rank when `loss_mask` counts vary across ranks ([chapter 317](ch317-long-context-systems-varlen-packing-kv-offload-and-million-token-training.md)). | `+0.02–0.08` nats + grad spikes | Test `2`-rank split `[10 valid, 990 valid]` vs. `1`-rank `[1000 valid]` — gradients must match to `< 1e-6`! |
| **5** | **Identical RNG seed across `DP` ranks on data/FIM/dropout:** Every `DP` GPU draws the *exact same* data shard or FIM split, turning a `64`-GPU run into `1` GPU's data repeated `64x` per step! | **`8x–64x` wasted compute!** | Assert `hash(batch_tokens[rank=0]) != hash(batch_tokens[rank=1])` at step 0, while model-init seed *does* match across `DP`! |
| **6** | **Broken `TP` RNG synchronization:** Opposite of #5: `TP` ranks inside the *same* tensor-parallel group use *different* seeds on sequence-replicated ops or init without proper shard slicing. | Divergence / silent rank skew | Verify `TP = 4` step-0 forward logits match `TP = 1` reference to `< 1e-5`! |
| **7** | **RoPE interleaved `(2i, 2i+1)` vs. half-split `(i, i + d/2)` mismatch:** Mixing HuggingFace/Llama half-split weights with GPT-J/NeoX adjacent-pair rotary kernels (especially during upcycling or mid-training!). | Destroys attention heads silently | Pin a golden 8-token rotary reference vector against an independent 20-line scalar Python oracle! |
| **8** | **BF16 gradient accumulation in place across `M = 32` micro-batches:** Accumulating small `1/M`-scaled micro-gradients directly into a BF16 buffer swamps updates below `2^-7` ULP! | Stalls late convergence (`+0.04` nats) | **Always** accumulate gradients across micro-batches in **FP32** buffers (or reduce in FP32 before BF16/SR master step)! |
| **9** | **Computing global gradient norm *wrong* under `TP + PP + FSDP + EP`:** Summing `||g_shard||^2` across `TP × DP` double-counts replicated non-TP norms (`RMSNorm`) `TP` times, or forgets `EP` expert shards (`DP_expert != DP_dense`)! | Over-clips by `2x–8x` silently! | Assert distributed `compute_global_grad_norm()` equals `1`-GPU unsharded `||g||_2` to `< 1e-5`! |
| **10** | **Data-loader resume replay or skip bug:** Resuming at step `10,000` resets shard shuffle RNG to epoch 0, silently re-training on the *first* `40B` tokens a second time (creates a fake downward loss cliff followed by severe validation degradation!). | Fake train-loss drop + val regression | [Chapter 120](ch120-data-and-resumable-state.md) / [122](ch122-a-checkpoint-holds-the-whole-experiment.md) gate: step `50→100` uninterrupted vs. resumed at `50` must produce **bit-exact** batch hashes and weights! |
| **11** | **Unmasked `<PAD>` or `<BOS>` in cross-entropy targets:** Training the model to predict `<PAD>` after `<EOS>` (`20%` of loss mass wasted on trivial `0.0` loss pads, distorting gradient norm and BPB!). | Distorts LR / clip & corrupts BPB | Assert `targets[t] == -1` on every pad/BOS slot and `valid_count == sum(mask)`. |
| **12** | **Softmax / RoPE computed in `BF16` instead of `FP32`:** Computing `pos * inv_freq` in BF16 loses integer precision past position **`256`** (`257` rounds to `256` in 7-bit BF16 mantissa!!), freezing positional awareness completely at long context! | **Total failure past pos `256`–`2048`!** | Hard rule: `pos_ids` (`i32/f32`) × `inv_freq` (`f32`), `sin`/`cos`, and attention softmax stats (`m_i, l_i`) are **strictly FP32**! |
| **13** | **Forgetting `model.train()` / fused-kernel eval flag mismatch, or stale EMA shadow buffers during checkpoint save:** Saving un-averaged plateau high-LR weights instead of EMA/cooldown weights (or vice versa). | `+0.02–0.15` nats | Evaluate held-out canary BPB inside the checkpoint-writer hook before marking checkpoint valid! |
| **14** | **Tokenizer inconsistency between pretraining & eval (`add_bos`, trailing space, NFC normalization):** Pretraining without `BOS` then evaluating with `BOS` (or stripping leading spaces in prompts). | `-5` to `-15` benchmark points | Hash exact `(tokenizer_sha256, chat_template_sha256, bos_policy)` into checkpoint metadata! |
| **15** | **MoE router softmax/sigmoid computed in BF16 without FP32 logits or missing `EP` token-drop tracking:** `capacity_factor` silently drops `12%` of tokens during overflow without logging a counter! | Silent token blindness | Use dropless grouped GEMMs (`MegaBlocks` / `DeepEP`) or log `dropped_token_bps` every step and fail if `> 0.1%`! |

Look especially closely at **Bug #12**: in `BF16` (`1` sign, `8` exponent, `7`
mantissa bits = `1` implicit + `7` explicit = `8` bits = `256` integers), the
integer `257` **cannot even be represented** — `bf16(257) == 256.0`! A single
accidental `.to(bfloat16)` on position indices before multiplying `inv_freq`
makes adjacent tokens at positions `256` and `257`, or `4096..4127` (`32`
consecutive tokens!!), share the **exact same RoPE rotation angle** while never
crashing!

## 2. Step-0 and Step-100 mandatory pre-flight checklist

Before launching any multi-day run, an automated pre-flight script (`< 3` minutes)
asserts six mathematical invariants:

```jai
PreflightGateReceipt :: struct {
    step0_loss:              f64;   // must lie inside [ln(V) - 0.15, ln(V) + 0.15]
    expected_ln_vocab:       f64;
    doc_isolation_max_diff:  f64;   // must equal 0.0
    grad_norm_1gpu_vs_5d:    f64;   // relative error must be < 1e-5
    resume_step10_max_diff:  f64;   // bit-exact == 0.0 under deterministic mode
    dp_ranks_distinct_data:  bool;  // must be true
    rope_pos_8192_distinct:  bool;  // cos/sin(8192) != cos/sin(8193) in kernel!
}
```

## 3. Bitwise determinism and binary-tree reductions

Floating-point addition is non-associative: $(a + b) + c \ne a + (b + c)$.
Standard ring `AllReduce` and atomic GPU scatter-adds vary summation order by
network jitter or warp scheduling, making run-to-run debugging impossible when
hunting an elusive bug or verifying untrusted Pylon workers
([chapter 273](ch273-byzantine-verification-for-public-training.md)).

Psionic supports an explicit **Deterministic Verification Mode**
([chapter 132](ch132-train-across-devices.md)):
1. Fixed power-of-two pairwise binary reduction trees for `AllReduce` and
   segmented bucket sums (independent of arrival order).
2. Deterministic split-K workspace reductions (instead of `atomicAdd` races) on
   backward `dW` GEMMs and FlashAttention `dK, dV` tiles.
3. Stateless counter-based Philox PRNGs ([chapter 305](ch305-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md))
   keyed by `(global_step, sequence_uid, layer_id, token_offset)` so `DP/TP/CP`
   sharding changes **never** alter random draws!

## Acceptance checks and independent evidence

- **15-bug planted-mutation suite:** A dedicated test harness injects each of
  the 15 bugs one by one (e.g. BF16 `pos_ids`, per-rank masked loss mean, un-reset
  packed `pos_ids`, `TP`-double-counted grad norm, identical `DP` seeds) and
  verifies that `PreflightGateReceipt` catches **15/15 (`100%`)** at step `<= 2`!
- **Bitwise deterministic replay:** Running 20 steps at `DP=1` vs. `DP=4` under
  Deterministic Verification Mode produces `0` ULP difference across all
  parameters and optimizer moments.
