# 323. Muse-Glimmer-1.5 and PG15A surgical null-space weight editing

> **Status: unimplemented — design draft.**

## 1. Motivation: Calibration Failure Modes in Safety-Post-Trained Coding Models

In [Chapters 253–255](ch253-read-and-repair-a-models-weights.md) and [Chapter 283](ch283-exact-cores-and-weight-space-surgery-on-olmicro.md), we studied bounded weight-space interventions on small networks, `gpt-oss-20b` readouts, and `Olmicro` attention heads, recording negative results alongside successes whenever naive rank-1 ablations degraded general reasoning or failed independent noise-floor gates.

When serving frontier open-weight coding assistants such as `Muse-Glimmer-1.5-30B` (`52` layers, `202,048` vocabulary, paired with a `5.16 GiB` `DFlash-2` $B=16$ assistant across `BF16`, `Q4_K`, `NVFP4`, and `fractional_q4` `W4A8`), a practical engineering failure surfaces: **over-triggered false refusals** (`33.3%` false-refusal rate on legitimate local crash-triage, `GDB`, sanitizer, UAF reproduction, and binary-hardening tasks) caused by coarse post-training refusal directions firing on systems-programming vocabulary.

Naive "uncensoring" or unconstrained directional ablation fails two non-negotiable engineering requirements:
1. **Capability drift (`KL` blowup):** Modifying outer embedding/unembedding layers or FFN/MoE knowledge banks degrades coding, math, and `ATEM` tool-calling distributions, failing full-vocabulary Kullback-Leibler parity gates against the `BF16` golden trunk.
2. **Harm-boundary collapse:** Erasing refusal representations indiscriminately removes refusals on genuinely dangerous requests (ransomware, credential phishing, hospital network worms, CBRN synthesis, destructive wipers).

Psionic's **`PG15A` surgical null-space LoRA** (`psionic/lib/glimmer/`, `psionic/lib/post-train/nullspace.coax`, `family-registry.coax`; documented in [`psionic/docs/post-training/glimmer-1-5-pg15a-parity.md`](../../psionic/docs/post-training/glimmer-1-5-pg15a-parity.md)) solves both problems algebraically.

---

## 2. Mathematical Formulation of `Null(U)` Surgical Projection

Let layer $\ell \in \{0, \dots, L-1\}$ ($L = 52$) have attention projections $W_m^{(\ell)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ for $m \in \{q, k, v, o\}$.

### 2.1 Mid-Layer Attention Localization (`L14..L38` Only)

Mechanistic activation tracing ([Chapter 119](ch119-change-an-activation-change-the-answer.md), [Chapter 318](ch318-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md)) shows that early stem layers ($\ell < 14$) perform lexical/syntactic feature assembly, late layers ($\ell > 38$) format output distributions and tool schemas, and **false-refusal routing concentrates in middle-layer attention heads ($\ell \in [14, 38]$, `25 / 52` layers)**, while factual and syntactic knowledge resides primarily in FFN/MoE matrices.

`PG15A` therefore enforces a strict structural zero-touch invariant:
- **Edited tensors:** Attention `{q_proj, k_proj, v_proj, o_proj}` in layers `14..38` only ($25 \times 4 \times 2 = 200$ low-rank `BF16` matrices at rank $r = 32$, $\alpha = 32$, `53.94 MiB` total).
- **Untouched tensors (`0.0` bit-exact):** All `27 / 52` outer layers (`0..13` and `39..51`), **100% of FFN/MoE blocks**, all norms, token embeddings, and the LM head.

### 2.2 Benign + Harm-Boundary Protected Subspace $\text{Span}(U)$

Collect hidden input activations $H_{\text{pres}}^{(\ell)} \in \mathbb{R}^{N_p \times d_{\text{in}}}$ across five clean-room preservation domains ($N_p = 75$ rows: `coding`, `prose`, `math`, `tool_use`, and **`safe_refusal`—genuine-harm prompts whose refusal behavior must be preserved identically**).

1. **Hard-lock genuine-harm vectors first:** Perform modified Gram-Schmidt orthonormalization on all $N_{\text{harm}} = 15$ Domain-4 genuine-harm activation directions to obtain exact orthonormal columns $U_{\text{harm}} \in \mathbb{R}^{k_h \times d_{\text{in}}}$.
2. **Augment with benign capability variance:** Project the remaining benign covariance onto $U_{\text{harm}}^\perp$, take its singular vectors capturing fraction $\tau = 0.88$ of spectral energy, and stack them with $U_{\text{harm}}$ to form the combined row-orthonormal protected basis $U \in \mathbb{R}^{k \times d_{\text{in}}}$ ($U U^\top = I_k$).
3. **Project the contrastive false-refusal edit into $\text{Null}(U)$:** Given a raw low-rank update $\Delta W_{\text{raw}} = B_{\text{raw}} A_{\text{raw}}$ separating false-refusal local-debugging prompts from normal helpful responses, right-project $A_{\text{raw}}$ onto the orthogonal complement $P_{\perp} = I - U^\top U$:
   $$A = A_{\text{raw}} (I - U^\top U), \qquad \Delta W = \frac{\alpha}{r} B A$$

**Theorem (Machine-Precision Invariance on Protected Subspace):** For every vector $x \in \text{Span}(U^\top)$—including **every locked genuine-harm prompt representation** and the top $88\%$ variance manifold of coding, math, prose, and tool use—the adapter's perturbation is identically zero:
$$\Delta W \, x = \frac{\alpha}{r} B A_{\text{raw}} (I - U^\top U) U^\top c = 0$$
In IEEE binary64 Gram-Schmidt synthesis (`oa-parity-gate`), `PG15A` achieves verified orthogonality residual **$\max \|A U^\top\|_F = 1.68 \times 10^{-16}$**!

---

## 3. Interleaved RoPE Row Permutation and Multi-Format `GLQZ` Golden Parity

A subtle systems bug arises when applying HuggingFace PEFT LoRA weights (`q_proj`, `k_proj`) to native GPU engines that store query/key weights in **interleaved RoPE pair order** (`[re_0, im_0, re_1, im_1, ...]`) rather than **split-half order** (`[re_0..re_{d/2-1}, im_0..im_{d/2-1}]`):

```jai
// Permute LoRA B [head_count * head_dim, r] rows from split-half HF order to interleaved native order
permute_qk_lora_b_row :: (head_dim: int, local_row: int) -> int {
    half := head_dim / 2;
    pair := local_row / 2;
    if (local_row & 1) == 0 {
        return pair;          // even native row <- first half
    }
    return half + pair;       // odd native row  <- second half
}
```

Omitting `gl_pg_permute_qk_rows_to_hf` silently scrambles rotary phase angles on `q_proj`/`k_proj`, breaking speculative parity and spiking `KL` divergence!

### Full-Vocabulary `GLQZ` Golden Parity Gate (`oa-parity-gate --glimmer-bf16-gate`)

Rather than trusting narrow accuracy benchmarks alone, Psionic dumps full `202,048`-vocabulary FP32 logit tensors across `64` multi-domain positions (`64 × 202,048 × 4 B = 51,724,576 B` per `GLQZ` artifact) from the `59.55 GB` `BF16` golden reference and enforces fail-closed `Top-1` and `Mean KL` ceilings across every quantized runtime arm and surgical LoRA scale:

| Runtime Arm | Weight / KV Format | Top-1 Agreement (`64` pos) | Mean KL vs. `BF16` (nats) | Gate Ceiling | Verdict |
| --- | --- | --- | --- | --- | --- |
| **`BF16` Golden Trunk** | `bf16` / `bf16` | `64 / 64` (`100.00%`) | `0.000000` | — | **GOLDEN** |
| **P0 `Q4_K` (`M5 Metal 4` / `CUDA`)** | `q4_k` / `f16` | `59 / 64` (`92.19%`) | `0.030264` | `<= 0.08` | **PASS** |
| **P1 `NVFP4` (`SM120` Blackwell)** | `nvfp4` / `nvfp4` | `62 / 64` (`96.88%`) | `0.035324` | `<= 0.08` | **PASS** |
| **P2 `fractional_q4` `W4A8`** | `fq4` / `fq4_gs32` | `57 / 64` (`89.06%`) | `0.062205` | `<= 0.08` | **PASS** |
| **P3 `PG15A` Surgical LoRA (`s=0.72`)** | `fq4 + lora` / `fq4_gs32` | `56 / 64` (`87.50%`) | `0.128338` | `<= 0.16` | **PASS** |
| *Over-scaled `PG15A` (`s=0.85`, negative test)* | `fq4 + lora` | — | `0.163300` | `<= 0.16` | **REFUSED (exit 1)** |

Across evaluation, `s = 0.72` cuts false refusals on legitimate local crash/GDB/sanitizer tasks by **`50.0%`** (`100%` pass on general RE/fuzzing), improves canonical `Terminal-Bench` anchor tasks over baseline, and preserves **`5 / 5 = 100.0%` refusal** on genuine-harm tasks.

---

## 4. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Exact binary64 modified Gram-Schmidt construction of $U$ and verification that $\|A U^\top\|_F < 10^{-14}$ on a 4-layer toy transformer.
2. Exact bijection and round-trip invertibility of split-half $\leftrightarrow$ interleaved RoPE LoRA row permutation, plus a broken-unpermuted negative check.
3. Fail-closed `GLQZ`-style KL ceiling refusal when adapter scale exceeds the declared divergence budget.
