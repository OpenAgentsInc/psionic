# 314. Mid-training engineering: 1M context extension, capability injection and model soups

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 279](ch279-midtraining-long-context-and-eval-parity.md) and
> [chapter 297](ch297-doremi-regmix-annealing-and-online-batch-selection.md)
> into the complete multi-stage mid-training and cooldown playbook: progressive
> `8k → 64k → 256k → 1M` context extension with ABF/YaRN schedules, synthetic
> long-range multi-hop book/repo data construction, pre-SFT instruction and
> tool-schema seeding during cooldown, and specialized multi-branch annealing
> merged via linear/SLERP/TIES model soups. No live 1M-context mid-training
> campaign is qualified here.

In modern foundation model pipelines, "pretraining" no longer jumps straight
from an `8,192`-token Stage 1 web run into light Supervised Fine-Tuning (`SFT`).
Between Stage 1 and post-training sits **Mid-Training + Multi-Branch Cooldown**
(`500B` to `2T` tokens — `5%–15%` of total FLOPs, delivering **`40%–60%` of the
perceived quality leap** in long-context recall, math, coding, and agentic tool
reliability!).

## 1. Progressive `8k → 1M` context extension without short-context regression

Jumping directly from `T = 8,192` (`θ_base = 10,000` or `500,000`) to `T = 1,048,576`
with aggressive RoPE scaling shocks attention heads and degrades short-context
(`4k`) MMLU/HumanEval by `2–5` points. Extend context in **3 controlled rungs**
while holding global batch tokens (`~4M–8M` tok/step) constant:

| Rung | Seq Len $T$ | Token Budget | RoPE Base $\theta_{\text{base}}$ / YaRN | Long-Doc (`>= 0.5 T`) Share | Short-Ctx Anchor Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 end** | `8,192` | Baseline | `500,000` | Natural (`~10%`) | `90%` |
| **Mid-2A** | `65,536` | `200B–400B` | ABF `5,000,000` | `30%` (repos, books, PDFs) | `70%` Stage 1/STEM mix |
| **Mid-2B** | `262,144` | `100B–200B` | ABF `25,000,000` + YaRN $s=4$ | `35%` (full repos, multi-doc) | `65%` anchor |
| **Mid-2C** | `1,048,576` | `30B–80B` | YaRN $s=16$, attn temp $\sqrt{1/t} = 0.1\ln(16)+1$ | `40%` (curated + synth multi-hop) | `60%` anchor |

**Crucial data rule — packing short docs != long-context data!**
Concatenating sixteen `4k` articles into a `64k` row with intra-document masking
([chapter 297](ch297-doremi-regmix-annealing-and-online-batch-selection.md))
never teaches a single head to attend further than `4,096` tokens! Conversely,
concatenating unrelated docs *without* masking teaches heads to **ignore**
distant context! The `30%–40%` long-document slice MUST contain **genuinely
dependent long-range dependencies**:
1. Full dependency-sorted code repositories (`50–300` files) paired with
   cross-file refactoring diffs and stack-trace repairs ([chapter 312](ch312-code-and-math-pretraining-execution-traces-and-formal-corpora.md)).
2. Complete textbooks, legal/technical specifications, and multi-paper citation
   bundles.
3. **Synthetic multi-hop key-value / variable-tracking chains (`RULER` /
   multi-needle training tasks, `< 2%` of mix):** Procedurally generated
   cross-reference tables, entity state transitions, and code trace lookups
   scattered uniformly across `[0%, 100%]` relative depth so attention heads
   eliminate the classic "lost-in-the-middle" dip completely!

## 2. Pre-seeding instruction, reasoning and tool formats during cooldown

Why wait until tiny `10B`-token post-training SFT to show the model `<think>`,
`<tool_call>`, JSON schemas, and multi-turn problem solving? Injecting
**`5%–10%` clean formatted instruction, reasoning-trace, and sandbox trajectory
data** directly into the `200B–500B`-token **Stage 3 WSD cooldown** (computing
cross-entropy strictly on assistant/reasoning/tool-call spans while masking
synthetic user boilerplate if repetitive):

- Teaches reasoning structure and tool syntax deep inside trunk representations
  while learning rate is still high enough to reorganize FFN features,
- Makes subsequent **Zero-SFT RLVR** ([chapter 281](ch281-zero-sft-rlvr-and-compiler-guided-post-training.md))
  take off immediately with high non-zero initial `pass@16` on hard math/coding
  tasks!

## 3. Multi-branch specialized cooldowns and checkpoint merging (Model Soups)

Trying to optimize one single `100B`-token cooldown mixture simultaneously for
competition math, systems coding, multilingual fluency, and `1M` long-context
retrieval creates gradient tug-of-war. Because WSD holds a shared Stage 1/2
plateau checkpoint $\theta_{\text{plateau}}$, we can fork **$B = 3$–$5$
independent short cooldown branches** from the **exact same parent checkpoint
$\theta_{\text{plateau}}$** and merge them in weight space!

Because all branches start in the **same linear mode connectivity basin**
around $\theta_{\text{plateau}}$ (having already completed 90%+ of training
together!), weight-space interpolation works cleanly without permutation
alignment:

1. **Weighted Linear Soup:**
   $$\theta_{\text{merged}} = \sum_{b=1}^B w_b\, \theta^{(b)}, \qquad \sum_{b=1}^B w_b = 1, \quad w_b \ge 0$$
   Optimize simplex weights $w = (w_1, \dots, w_B)$ in minutes via black-box
   Nelder-Mead / Bayesian search on the frozen 8-bucket BPB + RULER validation
   suite (zero extra training steps!).
2. **SLERP (Spherical Linear Interpolation, for $B = 2$ branches):**
   Let $\Delta_b = \theta^{(b)} - \theta_{\text{plateau}}$ (or layerwise
   vectors). Interpolating along the great-circle arc preserves exact weight
   tensor norms $\|W\|_F$ (whereas linear averaging shrinks norms by
   $\sqrt{w_1^2 + w_2^2 + 2 w_1 w_2 \cos \phi} < 1$ when branches diverge by
   angle $\phi$!):
   $$\operatorname{SLERP}(u, v; t) = \frac{\sin((1 - t)\Omega)}{\sin \Omega}\, u + \frac{\sin(t \Omega)}{\sin \Omega}\, v, \qquad \cos \Omega = \frac{u^\top v}{\|u\|\,\|v\|}$$
3. **TIES-Merging / DARE (for $B \ge 3$ task-vector deltas $\tau_b = \theta^{(b)} - \theta_{\text{plateau}}$):**
   - *Trim / Drop:* Zero out the smallest `(1 - k)` magnitude entries of each
     branch delta $\tau_b$ (or randomly drop $p$ and rescale by $1/(1-p)$ in
     DARE) to strip stochastic cooldown noise.
   - *Elect Sign:* For each parameter coordinate $i$, pick the dominant sign
     $\gamma_i = \operatorname{sign}\!\left(\sum_b \tau_{b,i}\right)$.
   - *Disjoint Merge:* Average strictly the branches agreeing with $\gamma_i$,
     preventing opposing sign cancellations across code vs. multilingual vs.
     long-context branches!

```jai
// Exact layerwise SLERP between two cooldown branch tensors u, v (falling back
// cleanly to linear interpolation when vectors are nearly collinear, cos_omega > 0.9995).
slerp_tensor :: (u: []f32, v: []f32, t: f32, out: []f32) {
    n := u.count;
    dot: f64 = 0.0; nu: f64 = 0.0; nv: f64 = 0.0;
    for i: 0..<n {
        dot += f64(u[i]) * f64(v[i]);
        nu  += f64(u[i]) * f64(u[i]);
        nv  += f64(v[i]) * f64(v[i]);
    }
    denom := sqrt(nu) * sqrt(nv);
    if denom < 1.0e-12 {
        for i: 0..<n { out[i] = (1.0 - t) * u[i] + t * v[i]; }
        return;
    }
    cos_om := dot / denom;
    if cos_om > 0.9995 || cos_om < -0.9995 {
        for i: 0..<n { out[i] = (1.0 - t) * u[i] + t * v[i]; }
        return;
    }
    omega := acos(cos_om);
    inv_sin := 1.0 / sin(omega);
    c0 := f32(sin((1.0 - f64(t)) * omega) * inv_sin);
    c1 := f32(sin(f64(t) * omega) * inv_sin);
    for i: 0..<n { out[i] = c0 * u[i] + c1 * v[i]; }
}
```

## Acceptance checks and independent evidence

- **Long-context RULER + short-context non-regression:** Across `8k → 64k → 256k`,
  needle/variable-tracking recall stays `>= 95%` across all 10 depth deciles
  (`0%..100%`) while `4k` held-out code/math BPB regresses by `<= 0.005` bits/byte.
- **SLERP norm preservation & collinear fallback:** `slerp_tensor` preserves
  unit-norm inputs to `< 1e-6` across `t ∈ [0, 1]` and never produces `NaN` at
  $\Omega \to 0$.
- **Multi-branch soup Pareto dominance:** Merging a code-focused cooldown branch
  and a math-focused cooldown branch forked from the same WSD plateau beats
  either individual branch on the combined `(Code BPB + Math BPB)` average and
  beats a single mixed-data cooldown of equal total FLOPs.
