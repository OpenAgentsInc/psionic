# 315. Model upcycling: dense-to-MoE, depth/width growth and architecture distillation

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 255](ch255-edit-an-original-language-model.md) and
> [chapter 282](ch282-extend-olmicro-beyond-its-baseline.md) into exact
> weight-preserving and cross-architecture pretraining reuse recipes:
> fine-grained + shared sparse MoE upcycling, function-preserving progressive
> width and depth expansion (Net2Net / LiGO / Depth-Up-Scaling), and 3-stage
> cross-architecture distillation (MOHAWK / RADLADS / MHA-to-MLA surgery) that
> converts a pretrained dense Transformer into a sub-quadratic hybrid or latent-attention
> model in `< 3%` of original pretraining FLOPs. No multi-billion-parameter
> upcycling run is qualified here.

Training every new model size and architecture variation from random Gaussian
noise wastes `80%+` of early pretraining compute re-learning basic syntax,
world facts, and subword geometry. **Model surgery, progressive growth, and
cross-architecture distillation** amortize existing checkpoints cleanly into
larger or radically faster architectures.

## 1. Sparse Dense-to-MoE Upcycling (including fine-grained + shared splitting)

Given a pretrained dense checkpoint whose FFN layer computes
$\text{FFN}_{\text{dense}}(x) = W_2(\text{SiLU}(W_1 x) \odot W_3 x)$ with
intermediate dimension $d_{\text{ff}}$:

1. **Classic coarse upcycling ($E$ identical copies):** Copy $(W_1, W_2, W_3)$
   into $E$ experts and initialize router weights $W_r \sim \mathcal{N}(0, \sigma_r^2)$.
   **Trap:** Because all $E$ experts are initially *identical*, gradients are
   nearly identical and symmetry breaks painfully slowly! Adding small
   multiplicative/additive orthogonal perturbation noise ($\epsilon \sim 10^{-2}$
   with zero-sum paired signs `+ε` / `-ε` across expert pairs so the initial
   expected output stays unchanged!) accelerates specialization `3x`.
2. **Fine-grained + shared upcycling (converting `1` dense FFN into `E_s` shared
   + `E` smaller experts of width $d_{\text{ff}} / s$):**
   - Keep `1` copy (scaled by `0.5`) as the **always-active shared expert**.
   - Slice the dense intermediate neurons $\{1, \dots, d_{\text{ff}}\}$ (sorted
     or clustered by weight co-activation similarity!) into $s$ disjoint chunks
     of width $d_{\text{ff}} / s$, and replicate/perturb across $E / s$ groups
     with `top-k` ($k = s$) routing normalized to `0.5` total weight!
   - **Exact step-0 function preservation:** When $k = s$ covers the partitioned
     slices evenly at uniform initial routing, step-0 output is within `< 0.05`
     nats of the dense parent while immediately unlocking `8x–16x` sparse
     capacity growth!
3. **Router warm-start & LR schedule:** Re-warm LR from `0` to `~0.3–0.5 × η_Stage1`
   (warming router + biases `2x` faster over the first `500` steps so load
   balancing settles before FFN weights move far).

## 2. Progressive width and depth growth (Net2Net, LiGO, Depth-Up-Scaling)

Training a target `(d = 4096, L = 48)` model can begin as a cheap `(d = 2048, L = 24)`
seed for the first `30%` of tokens, then **expand width and depth losslessly**:

- **Function-preserving depth stacking / interleave:** Insert new Transformer
  blocks initialized from adjacent parent layers, **zeroing out their residual
  output projections** ($W^O = 0, W_2 = 0$, or zero-init scalar gate $g_\ell = 0$
  as in Olmicro looping [chapter 282](ch282-extend-olmicro-beyond-its-baseline.md)).
  At step `0` after insertion, $x + 0 \cdot \mathcal{F}_{\text{new}}(x) = x$ —
  **100.0% bit-exact loss preservation**, while nonzero $W^Q, W^K, W^V, W_1, W_3$
  ensure immediate non-zero gradients into $W^O, W_2$ on step `1`!
- **Width expansion (`d → 2d`):** Duplicate channels (dividing downstream fan-in
  columns by `2` and adding tiny antisymmetric noise $+\delta / -\delta$ across
  the duplicated halves: $(w/2 + \delta) h + (w/2 - \delta) h = w \cdot h$!).
  Exact forward output is **algebraically unchanged** while the two duplicated
  neurons immediately receive distinct gradients and diverge into independent
  features!

```jai
// Exact antisymmetric width-doubling expansion of a linear layer Y = W * X
// from [d_out, d_in] -> [2*d_out, 2*d_in] preserving exact Y_new == [Y; Y]
// while breaking gradient symmetry via +eps / -eps paired perturbations!
expand_linear_2x_antisym :: (
    w_old: []f32, d_out: int, d_in: int, eps: f32, seed: u64,
    w_new: []f32 // [2*d_out * 2*d_in]
) {
    stride_new := 2 * d_in;
    for r: 0..<d_out {
        for c: 0..<d_in {
            base := 0.5 * w_old[r * d_in + c];
            // Deterministic pseudo-random perturbation in [-eps, +eps]
            h := (u64(r * d_in + c) * 0x9e3779b97f4a7c15) ^ seed;
            delta := eps * (f32(h & 0xffff) / 32768.0 - 1.0);
            // Top-half output row: [base + delta, base - delta] -> sums to 2*base = w_old!
            w_new[r * stride_new + c]        = base + delta;
            w_new[r * stride_new + d_in + c] = base - delta;
            // Bottom-half output row: [base - delta, base + delta] -> distinct symmetry!
            w_new[(r + d_out) * stride_new + c]        = base - delta;
            w_new[(r + d_out) * stride_new + d_in + c] = base + delta;
        }
    }
}
```

## 3. Cross-architecture distillation: converting MHA/GQA into MLA or Gated DeltaNet (`< 3%` FLOPs)

Suppose an open `70B` GQA checkpoint already exists, and we want a `70B`
**3:1 Gated DeltaNet + MLA hybrid** ([chapter 300](ch300-multi-head-latent-attention-and-native-sparse-attention.md),
[chapter 301](ch301-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md))
without spending `15T` tokens from scratch! Two surgical conversion pipelines
recover full parity in just **`10B–50B` tokens (`< 0.5%–3%` of Stage 1 FLOPs)**:

1. **MHA/GQA → MLA via Joint-KV SVD Surgery (`MHA2MLA`):**
   - Stack the pretrained layer's key and value projection matrices vertically
     $[W^K; W^V] \in \mathbb{R}^{2 n_{\text{kv}} d_h \times d}$ (first stripping
     the top-$d_r$ highest-positional-sensitivity RoPE pairs into decoupled
     $W^{KR}$).
   - Compute exact truncated SVD $[W^K_{\text{nope}}; W^V] \approx U_{d_c} \Sigma_{d_c} V_{d_c}^\top$
     (or activation-weighted SVD on `W [H H^T]^{1/2}` using 1,024 calibration
     sequences so frequent activation directions keep near-zero reconstruction
     error!).
   - Initialize $W^{DKV} = \Sigma_{d_c}^{1/2} V_{d_c}^\top$ and
     $[W^{UK}; W^{UV}] = U_{d_c} \Sigma_{d_c}^{1/2}$, then fine-tune for `5B–15B`
     tokens! Cuts KV cache by `4x–8x` with `< 0.02` BPB gap!
2. **MOHAWK / RADLADS 3-Stage Attention → Gated DeltaNet / Mamba-2 Distillation:**
   Keep all pretrained embeddings, norms, and SwiGLU FFNs **frozen** initially
   while replacing `75%` of attention blocks (`3` of every `4` layers) with
   Gated DeltaNet blocks in three cheap, ultra-stable stages:
   - **Stage A — Matrix Orientation (`~1B` tokens, parallel per layer!):**
     Match the student Gated DeltaNet effective causal mixing matrix
     $(L \odot Q_s K_s^\top)$ directly to the teacher attention softmax map
     $\text{softmax}(Q_t K_t^\top / \sqrt{d_h})$ in Frobenius norm!
   - **Stage B — Hidden-State Alignment (`~2B` tokens, parallel per layer!):**
     Feed exact teacher layer inputs $h_{\ell-1}^{\text{teacher}}$ into student
     mixer $\ell$ and minimize $\|o_\ell^{\text{student}} - o_\ell^{\text{teacher}}\|_2^2$
     across all replaced layers simultaneously (zero error accumulation across
     depth!).
   - **Stage C — End-to-End Logit KL Distillation (`~10B–30B` tokens):**
     Unfreeze the full hybrid model and minimize forward KL divergence
     $D_{\text{KL}}(p_{\text{teacher}} \| p_{\text{student}})$ over top-$128$
     teacher logits + exact residual probability tail!

## Acceptance checks and independent evidence

- **Antisymmetric width doubling identity:** `expand_linear_2x_antisym` applied
  to duplicated input `[x; x]` matches `[W*x; W*x]` within FP32 rounding (`< 1e-6`),
  while step-1 gradients on top-half and bottom-half rows differ immediately
  (`||g_top - g_bot|| > 0`).
- **Activation-weighted SVD MHA→MLA init:** Before a single training step,
  `50%` rank compression via activation-weighted SVD retains `>= 92%` explained
  KV output variance on held-out sequences vs. `< 70%` for unweighted SVD.
- **3-stage MOHAWK hybrid conversion:** Converting 3 of 4 layers of a small
  pretrained Transformer into Gated DeltaNet recovers within `0.03` BPB of the
  dense teacher in `<= 3%` of the teacher's original pretraining token budget.
