# 296. DoReMi, RegMix, annealing curricula and online batch selection

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 295](ch295-data-mixtures-curricula-and-packed-sequences.md) into
> exact minimax optimization for DoReMi, Dirichlet surrogate fitting for RegMix,
> Stage 1 → Mid-training → WSD Cooldown annealing dynamics, math and
> reasoning-trace upsampling schedules, FIM and dependency-sorted repository
> code packing, varlen intra-document attention masking, continual replay
> buffers, and RHO-LOSS reducible-loss batch/token selection. No live
> multi-trillion-token curriculum run is qualified here.

Once clean, quality-tiered domain pools exist
([chapter 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md),
[chapter 290](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md)),
three decisions determine how effectively every forward/backward FLOP turns
into capability: **domain proportions $\alpha$**, **stage-by-stage temporal
curriculum**, and **micro-batch / sequence packing mechanics**.

## 1. DoReMi: Group-DRO minimax domain reweighting

Hand-tuning domain weights across `20`–`64` pools (`web-Q5`, `web-Q4`, `code-python`,
`code-systems`, `math-proofs`, `arxiv`, `books`, `multilingual`, etc.) fails
because domains interact nonlinearly (e.g. Python code transfers positively to
logical reasoning, while excess web boilerplate crowds out math capacity).

**DoReMi** solves a two-player minimax game on a small proxy model (e.g.
`150M`–`280M` parameters, `~0.1%` of target compute):

1. **Train reference model $\theta_{\text{ref}}$:** Train on baseline mixture
   $\alpha_0$ (typically uniform or token-proportional) for $T_{\text{proxy}}$
   steps and freeze $\theta_{\text{ref}}$.
2. **Train proxy model $\theta$ with Group-DRO weight updates:** At step $t$,
   sample a batch from current mixture $\alpha^{(t)}$, compute per-domain mean
   token cross-entropy $\mathcal{L}_k(\theta_t)$ and reference loss
   $\mathcal{L}_k(\theta_{\text{ref}})$, and compute **clipped excess loss**:

   $$e_k^{(t)} = \max\!\left(0,\; \mathcal{L}_k(\theta_t) - \mathcal{L}_k(\theta_{\text{ref}})\right)$$

   Subtracting $\mathcal{L}_k(\theta_{\text{ref}})$ cancels out intrinsic
   entropy differences (preventing high-entropy noisy web text from hijacking
   all weight!). Update $\alpha$ via exponentiated gradient ascent with uniform
   smoothing floor $c \in [10^{-3}, 10^{-2}]$:

   $$\tilde{\alpha}_k^{(t+1)} = \alpha_k^{(t)} \exp\!\left(\eta_\alpha\, e_k^{(t)}\right), \qquad \alpha_k^{(t+1)} = (1 - c)\frac{\tilde{\alpha}_k^{(t+1)}}{\sum_j \tilde{\alpha}_j^{(t+1)}} + \frac{c}{K}$$

3. **Extract final weights:** Set $\alpha^* = \frac{1}{T_{\text{proxy}}}\sum_{t=1}^{T_{\text{proxy}}} \alpha^{(t)}$
   and enforce token-supply epoch caps ($\alpha_k^* D_{\text{total}} \le E_{\max, k} U_k$).

## 2. RegMix: Dirichlet simplex regression and rank-transfer verification

DoReMi requires online re-sampling and assumes minimax excess loss aligns with
target downstream metrics. **RegMix** treats mixture selection as direct
black-box surrogate optimization:

1. Draw $M = 256$–$512$ candidate mixtures $\alpha^{(1)}, \dots, \alpha^{(M)}$
   from a scaled Dirichlet prior centered on baseline token ratios, ensuring
   coverage of simplex corners and edges.
2. Train tiny proxy models (`1M`–`30M` parameters, `1B`–`2B` tokens each — cheap
   enough to run all 512 in parallel!) and evaluate held-out validation BPB
   across target reference suites (code, math, STEM, general prose).
3. Fit a LightGBM / Ridge-quadratic surrogate $\hat{f}(\alpha) \approx \text{BPB}_{\text{val}}(\alpha)$,
   verify rank correlation (Spearman $\rho \ge 0.90$) between `10M` and `300M`
   validation checkpoints, and optimize $\alpha^*$ over the feasible simplex
   subject to per-domain epoch caps and minimum diversity floors.

## 3. Three-stage curriculum: Stage 1, mid-training and math/reasoning annealing

Pretraining exhibits strong **recency sensitivity** during learning-rate decay:
tokens seen while $\eta_t$ drops from $\eta_{\max}$ to `0` shape final weight
basins disproportionately. Structure pretraining into three explicitly versioned
stages:

| Stage | Token Share | LR Regime | Seq Len | Mixture Focus |
| :--- | :---: | :--- | :---: | :--- |
| **Stage 1 (Broad Pretrain)** | `80–85%` | Warmup → WSD plateau $\eta_{\max}$ | `4k–8k` | DoReMi/RegMix broad mix (`Q2–Q5` web, code, books, STEM, multilingual) |
| **Stage 2 (Mid-training & Long-Ctx)** | `10–15%` | Plateau or gentle step-down | `32k → 128k → 1M` | Long books/repos/papers, `3x–5x` math & code upsampling, FIM `0.8`, tool/trajectory traces |
| **Stage 3 (Cooldown Annealing)** | `2–5%` | Linear or $1 - \sqrt{t}$ decay to `0` | `8k–64k` mix | `Q5` textbooks, verified math/reasoning traces (`5x–10x`), grounded synthetic rephrasings + `20–30%` Stage 1 stability anchor |

**Math and reasoning-trace upsampling:** Pure web crawls contain `< 1%`
high-rigor multi-step mathematical proofs, formal code derivations, and
chain-of-thought traces. Upsampling verified math/reasoning pools smoothly —
from `3–5%` in Stage 1 to `15–25%` in Stage 2/3 while enforcing strict epoch
ceilings (`<= 4–6` epochs on unique human derivations, supplemented by
verifier-checked synthetic derivations) — dramatically lowers downstream math
and coding BPB without inducing format overfitting when paired with the `20–30%`
Stage 1 anchor.

## 4. FIM packing, repository dependency graphs and intra-document attention masks

1. **Deterministic Fill-in-the-Middle (FIM) transform:**
   Split eligible code/structured documents at line or token boundaries into
   `(prefix, middle, suffix)` with uniform cursor sampling inside `[10%, 90%]`,
   alternating `50/50` between PSM and SPM layouts. Keep document-level FIM
   tokens contiguous inside the same `doc_id` span so attention never crosses
   unrelated files.
2. **Repository-level topological packing:**
   Extract file-level dependency edges (`import`, `from ... import`, `#include`,
   `use`, `#load`) per repository, run Kahn's topological sort (breaking ties
   lexicographically by relative path; breaking import cycles deterministically
   by removing the back-edge with largest path name), and pack dependency-ordered
   files prefixed by `<repo name=...><file path=...>` up to `32k–128k` tokens.
3. **Zero-leakage varlen attention masking & position reset:**
   Pack variable-length documents via First-Fit-Decreasing bin packing to hit
   `> 99%` non-pad utilization, emitting exact `cu_seqlens: [M+1]i32` (cumulative
   document offsets) and `pos_ids: [T]i32` resetting to `0` at every document
   start. Pass `cu_seqlens` directly into FlashAttention varlen kernels
   ([chapter 317](ch317-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md))
   so cross-document attention logits are masked to $-\infty$ in $O(1)$ per tile
   without ever allocating a dense $T \times T$ boolean mask!

```jai
PackedSequenceBatch :: struct {
    tokens:       []u32;   // length B * T
    pos_ids:      []u32;   // resets to 0 at every document boundary
    cu_seqlens:   []u32;   // cumulative offsets [0, len_0, len_0+len_1, ...]
    loss_mask:    []u8;    // 1 = active CE token, 0 = masked (BOS/pad/prompt)
    domain_ids:   []u16;   // per-doc domain tag for live per-domain loss logging
    epoch_nums:   []u8;    // per-doc epoch counter for multi-epoch audit
}
```

## 5. Continual pretraining replay and RHO-LOSS online batch selection

- **Continual pretraining replay buffers:** When extending a finished checkpoint
  with new post-cutoff corpora or specialized domains, mix `15–25%` stratified
  replay sampled across Stage 1–3 archives with a brief LR re-warmup to
  `0.2–0.3 × η_max` followed by WSD cooldown; monitor held-out Stage 1 BPB
  every 250 steps and fail promotion if forgetting exceeds `+0.015` bits/byte.
- **RHO-LOSS (Reducible Holdout Loss) online selection:**
  Within an over-sampled macro-batch of size $k B$ ($k = 2..4$), run a cheap
  forward-only pass (or small proxy score) to compute per-token or per-sequence
  reducible loss:

  $$\text{RHO}(x_t) = \mathcal{L}_{\text{CE}}(x_t; \theta_{\text{train}}) - \mathcal{L}_{\text{CE}}(x_t; \theta_{\text{irr}})$$

  where $\theta_{\text{irr}}$ is a frozen reference model trained strictly on a
  disjoint held-out split. Selecting the top-$1/k$ highest-RHO tokens/sequences
  for gradient computation focuses backward FLOPs strictly on *learnable,
  not-yet-learned* structure — skipping both already-memorized easy tokens
  (low $\mathcal{L}_{\text{train}}$) and irreducible noise (high
  $\mathcal{L}_{\text{irr}}$) — frequently yielding `1.3x–1.8x` faster
  convergence per backward token!

## 6. Worked DoReMi step, RHO-LOSS table and Coax varlen packer

**Worked 3-domain DoReMi update (why subtracting $\mathcal{L}_{\text{ref}}$ is essential):**
Suppose we mix 3 domains at step $t$ with current weights
$\alpha^{(t)} = (0.60, 0.25, 0.15)$ across `(Web, Code, Math)`, step size
$\eta_\alpha = 1.0$, and smoothing floor $c = 0.03$:

| Domain $k$ | $\alpha_k^{(t)}$ | Proxy loss $\mathcal{L}_k(\theta_t)$ | Ref loss $\mathcal{L}_k(\theta_{\text{ref}})$ | Excess $e_k = \max(0, \Delta)$ | $\tilde{\alpha}_k = \alpha_k e^{\eta_\alpha e_k}$ | Normalized $\alpha_k^{(t+1)}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Web` (noisy!) | `0.60` | `3.10` | `3.15` | **`0.00`** | `0.6000` | **`0.464`** ($\downarrow$) |
| `Code` | `0.25` | `1.45` | `1.15` | **`0.30`** | `0.3375` | **`0.265`** ($\uparrow$) |
| `Math` | `0.15` | `2.20` | `1.55` | **`0.65`** | `0.2873` | **`0.271`** ($\uparrow\uparrow$) |

Notice what would have happened *without* $\mathcal{L}_{\text{ref}}$: noisy
`Web` has the highest raw loss (`3.10` vs. `1.45` on `Code`) and would have
captured `> 80%` of the mixture! Subtracting irreducible reference entropy
isolates **excess learnable gap**, automatically shifting weight from saturated
`Web` (`0.60 → 0.464`) into under-learned `Math` (`0.15 → 0.271`).

**Worked 4-token RHO-LOSS selection (`k = 2`, selecting top 2 of 4 tokens):**
- Token A (`"the"`): $\mathcal{L}_{\text{train}} = 0.2$, $\mathcal{L}_{\text{irr}} = 0.2 \implies \text{RHO} = 0.0$ *(already learned — skip)*.
- Token B (random UUID `"f83a"`): $\mathcal{L}_{\text{train}} = 6.8$, $\mathcal{L}_{\text{irr}} = 6.7 \implies \text{RHO} = 0.1$ *(irreducible noise — skip!)*.
- Token C (carry digit `"4"` in `17*8=136` step): $\mathcal{L}_{\text{train}} = 2.9$, $\mathcal{L}_{\text{irr}} = 0.1 \implies \text{RHO} = \mathbf{2.8}$ *(select!)*.
- Token D (API identifier `cu_seqlens`): $\mathcal{L}_{\text{train}} = 3.4$, $\mathcal{L}_{\text{irr}} = 0.5 \implies \text{RHO} = \mathbf{2.9}$ *(select!)*.

**Deterministic First-Fit-Decreasing (FFD) varlen packer in Coax:**

```jai
// Packs documents <= seq_len into fixed-length rows with zero cross-doc bleed,
// emitting exact per-token pos_ids (resetting at 0 per doc) and cu_seqlens.
pack_ffd_row :: (
    docs: [][]u32,       // pre-sorted descending by length, each <= seq_len
    used: []bool,
    seq_len: int,
    pad_id: u32,
    out_tokens: []u32,   // [seq_len]
    out_pos: []u32,      // [seq_len]
    out_mask: []u8,      // [seq_len]
    out_cu: []u32        // [max_docs_per_row + 1], returns doc_count + 1
) -> int {
    cursor := 0;
    n_docs := 0;
    out_cu[0] = 0;
    for i: 0..<docs.count {
        if used[i] { continue; }
        dlen := docs[i].count;
        if dlen == 0 || cursor + dlen > seq_len { continue; }
        used[i] = true;
        for t: 0..<dlen {
            out_tokens[cursor + t] = docs[i][t];
            out_pos[cursor + t]    = u32(t);             // critical: reset RoPE at doc start!
            out_mask[cursor + t]   = u8(ifx t > 0 then 1 else 0); // BOS predicts nothing prior
        }
        cursor += dlen;
        n_docs += 1;
        out_cu[n_docs] = u32(cursor);
        if cursor == seq_len { break; }
    }
    // Pad any tiny tail (< 0.5% with FFD) as a masked dummy span
    if cursor < seq_len {
        for t: cursor..<seq_len {
            out_tokens[t] = pad_id;
            out_pos[t]    = 0;
            out_mask[t]   = 0;
        }
        n_docs += 1;
        out_cu[n_docs] = u32(seq_len);
    }
    return n_docs;
}
```

## Acceptance checks and independent evidence

- **DoReMi & RegMix proxy sanity:** On a 6-domain synthetic mixture containing
  1 pure-noise domain, 1 trivial-repeat domain, and 4 structured domains,
  DoReMi drives the noise and repeat weights down to the smoothing floor $c/K$,
  and RegMix surrogate rank correlation exceeds Spearman $\rho \ge 0.90$ across
  `10x` proxy scale jump.
- **Exact intra-document isolation:** Perturbing any token in document $i$ of a
  packed 8-document sequence changes logits and gradients of every document
  $j \ne i$ by exactly `0.0` (bit-exact under varlen masking + RoPE position
  reset).
- **RHO-LOSS backward-FLOP win:** On a synthetic corpus containing 30% random
  noise + 30% easy repeats + 40% learnable grammar, `k = 2` RHO-LOSS token
  selection reaches target validation BPB in `<= 0.70x` the backward steps of
  uniform sampling.
