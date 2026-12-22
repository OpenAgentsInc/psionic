# 293. Synthetic pretraining corpora, formal verifiers and collapse-free loops

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> synthetic pretraining data factory: grounded web rephrasing (WRAP /
> Nemotron-CC), persona- and topic-graph-seeded textbook generation (Phi-4 /
> Cosmopedia), compiler- and proof-verified STEM synthesis, $n$-gram and
> embedding diversity auditing, exact FLOP break-even economics between
> generating tokens vs. training larger models, and mathematically guaranteed
> collapse-free multi-generation accumulation loops. No multi-trillion-token
> synthesis cluster run is qualified here.

High-rigor human text on the public web (`Q4–Q5` textbooks, multi-step proofs,
clean systems engineering walkthroughs) totals fewer than `~3–5 trillion`
unique tokens worldwide. Frontier models over-trained to `15T–30T` tokens
([chapter 286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md))
hit the **human quality wall** long before compute runs out. Synthetic
pretraining data breaks through that wall — *if and only if* diversity,
grounding, formal verification, and real-data accumulation are engineered to
prevent **mode collapse** and **hallucination amplification**.

## 1. Three distinct synthetic pretraining regimes (and why naive prompting fails)

Asking a language model `"Write 1,000,000 textbook chapters on physics"` fails
within 10,000 documents: outputs collapse onto the same 50 canonical examples,
uniform phrasing (`"Delving into..."`), and subtle unverified algebraic errors.
Production synthetic pretraining relies on three strictly grounded pipelines:

1. **Source-Grounded Multi-Style Web Rephrasing (WRAP / Nemotron-CC):**
   Feed a *real, deduplicated* `Q2–Q4` web document $x_{\text{real}}$ as context
   and rewrite it under 4–6 distinct structural templates:
   - *Dense encyclopedic distillation* (stripping fluff while keeping 100% of
     entities, numbers, and dates — turns noisy `Q2` web prose into dense `Q5`
     tokens!),
   - *Undergraduate textbook exposition* (explicit definitions → intuition →
     worked example),
   - *Multi-turn technical Q&A / Socratic dialogue* (converting passive facts
     into active query-resolution trajectories for Stage 2/3!),
   - *Structured extraction / step-by-step checklist*.
   Because every output is **anchored to a unique real document $x_{\text{real}}$**,
   topic diversity automatically inherits the full long-tail entropy of the
   human web (`billions` of distinct seeds!) while factual drift stays low.
2. **Combinatorial Knowledge-Graph + Persona Seeded Synthesis (Cosmopedia / PersonaHub):**
   Construct an explicit Cartesian product `(syllabus_leaf × real_seed_snippet ×
   target_audience_persona × format_constraint)` across millions of distinct
   nodes before generating a single token, and run online **SemDeDup**
   ([chapter 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md))
   across generated shards to prune redundant completions immediately.
3. **Verifier-Gated Formal & Executable Synthesis (Code, Math, Logic, SQL, Coax):**
   Generate problem + multi-step reasoning + executable artifact, run an
   **exact deterministic external oracle** (Coax/C/Rust/Python compiler +
   property-based test suite, Lean 4 / Isabelle kernel, SymPy symbolic check,
   SAT/SMT solver), and **discard every trace that fails verification**! Unlike
   prose rephrasing (which is bounded by the generator's knowledge), verifier-gated
   synthesis creates **genuinely new ground-truth signal** exceeding the
   generator's 1-shot accuracy (`pass@16 → verified pass@1` amplification).

## 2. Exact FLOP economics: when does generating synthetic tokens beat raw training?

Generating 1 synthetic token with a teacher of $N_{\text{gen}}$ active
parameters costs $\sim 2 N_{\text{gen}}$ FLOPs (or $2 N_{\text{gen}} / p_{\text{pass}}$
when rejection-sampled at verifier pass rate $p_{\text{pass}}$). Consuming that
token once during student pretraining ($N_{\text{stu}}$ active parameters) costs
$6 N_{\text{stu}}$ FLOPs.

Let $M_{\text{data}} > 1$ be the empirical **token-efficiency multiplier** of
verified synthetic tokens vs. marginal `Q2` web tokens (typically
$M_{\text{data}} \in [2.0, 4.0]$ on STEM/code BPB). Synthetic generation wins on
total compute $C_{\text{total}} = C_{\text{gen}} + C_{\text{train}}$ whenever:

$$\frac{2 N_{\text{gen}}}{p_{\text{pass}}} + 6 N_{\text{stu}} < M_{\text{data}} \cdot 6 N_{\text{stu}} \iff \frac{N_{\text{gen}}}{N_{\text{stu}}} < 3\, p_{\text{pass}}\,(M_{\text{data}} - 1)$$

**Concrete implication:**
- Using a giant `70B` dense generator ($N_{\text{gen}} = 70\text{B}$) with `10%`
  pass rate to pretrain a `7B` student (`ratio = 10 > 0.6`) burns `3x` more
  FLOPs generating data than training a larger student directly — **only
  economical when amortizing the dataset across many future runs or shipping a
  tiny edge student**!
- Using a **specialized, quantized `4B–8B` active MoE generator** (`NVFP4` +
  `DFlash` speculative decoding) with $p_{\text{pass}} = 0.5$ to feed a `30B–70B`
  student (`ratio ≈ 0.1–0.25 << 3.0`) is **massively FLOP-positive** even for a
  single run!

## 3. Preventing model collapse: accumulation proofs and diversity gates

Suppose true distribution $P_0$ has covariance $\Sigma_0$. Under **naive
replacement** (training generation $g+1$ purely on samples from generation $g$),
finite-sample estimation noise accumulates as a random walk whose tail variance
collapses as $\Sigma_g \to 0$ at rate $O(1/g)$, erasing rare facts and minority
styles permanently.

Under **strict real-data accumulation** — keeping every prior human shard
$\mathcal{D}_{\text{real}}$ permanently in the pool with mixture weight
$\alpha_{\text{real}} \ge \alpha_{\min}$ (e.g. `>= 25%` in Stage 1–2, `>= 20%`
in Stage 3 cooldown) and tagging every synthetic shard with its lineage depth
`gen_depth`:

1. Asymptotic estimation error stays **strictly bounded** for all $g \to \infty$
   (never diverges to collapse!).
2. Enforce three quantitative **diversity & lexical-collapse gates** on every
   synthetic batch before admitting it to the corpus:
   - *Distinct-$n$ & compression ratio gate:* Gzip / Zstd bytes-per-char and
     distinct 4-gram ratio must stay within `[0.85x, 1.15x]` of `Q5` human
     reference shards.
   - *Slop / template phrase ceiling:* Track top-500 over-represented LLM marker
     phrases (`"delve"`, `"tapestry"`, `"let's break this down"`) and reject or
     re-sample shards exceeding `2x` human baseline frequency.
   - *Cluster coverage entropy:* Project embeddings onto [chapter 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md)'s
     `50,000` spherical $K$-means human centroids and require normalized cluster
     Shannon entropy $H(p_{\text{cluster}}) / \log K \ge 0.90$.

```jai
SyntheticShardReceipt :: struct {
    shard_id:             u64;
    generator_digest:     [32]u8;
    gen_lineage_depth:    u8;      // 1 = grounded directly on human seed; >2 refused without verifier!
    grounded_human_sha:   [32]u8;  // non-zero for WRAP rephrasing shards
    verifier_kind:        enum u8 { NONE_PROSE; COAX_COMPILER; PYTHON_PYTEST; LEAN4_KERNEL; SYMPY_EXACT; };
    verifier_pass_bps:    u16;     // basis points of candidates passing oracle
    cluster_entropy_bps:  u16;     // >= 9000 required
    zstd_ratio_x1000:     u16;     // rejects repetitive template collapse
}
```

## 4. Inverse back-translation and `pass@k` difficulty-band steering

Forward synthesis (`prompt -> solution`) hits an asymmetric ceiling: asking an LLM
to invent *both* a hard problem and its solution biases outputs toward easy,
memorized textbook exercises. **Inverse Back-Translation** reverses causality by
anchoring on rich, complex **human solutions** $y_{\text{real}}$ (production source
files, mathematical derivations, complex SQL queries, compiler patches):

1. **Solution $\to$ Specification ($x \sim p_\theta(x \mid y_{\text{real}})$):**
   Synthesize a clear problem statement, API contract, + unit-test harness $T(y)$
   around the real human artifact $y_{\text{real}}$ (verifying first that
   $y_{\text{real}}$ itself passes $T(y_{\text{real}}) == \text{PASS}$!).
2. **Difficulty-Band Calibration ($p_{\text{pass}} \in [0.05, 0.50]$):**
   Sample $K = 8$ candidate solutions $\hat{y}_1, \dots, \hat{y}_K \sim p_\theta(y \mid x)$
   and measure empirical pass rate $\hat{p}_{\text{pass}}$ against oracle $T$:
   - If $\hat{p}_{\text{pass}} > 0.85$ (*trivial*): compose an additional constraint
     or edge-case invariant onto $x$ (`compositional Evol-synthesis`) until pass
     rate drops into the high-information `[0.10, 0.50]` zone!
   - If $\hat{p}_{\text{pass}} == 0$ (*unverified*): emit `(x, y_real)` directly
     using the already-verified ground-truth human artifact $y_{\text{real}}$
     (or decompose $x$ into intermediate lemmas)!

## 5. In-Context Pretraining (`ICP`) via cross-document similarity graph packing

Standard pretraining data loaders concatenate **completely random** deduplicated
documents `[cooking_blog, kernel_driver, medieval_history]` into each `8k–32k`
context window. While intra-document causal masking ([chapter 296](ch296-doremi-regmix-annealing-and-online-batch-selection.md))
prevents noise bleed across random topics, it throws away the single strongest
mechanism for teaching **multi-document synthesis, cross-reference deduction, and
in-context learning** during Stage 1/2!

**In-Context Pretraining (`ICP`, Shi et al.):** Construct a sparse approximate
`kNN` graph ($k = 16$) over document embeddings (already computed during
[chapter 289](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md)'s
SemDeDup pass — **zero extra embedding compute!**), and pack documents along
**bounded-similarity greedy walks** *without* blocking cross-document attention
inside coherent linked chains:

- **Lower bound ($\cos(e_u, e_v) \ge 0.55$):** Ensures packed neighbors share
  genuine conceptual, API, or mathematical overlap (e.g., an RFC specification
  followed by a parser implementation followed by an edge-case bug report).
- **Strict non-duplicate upper bound ($\cos(e_u, e_v) \le 0.90$):** Crucial trap
  defense! Packing near-identical mirrors ($\cos > 0.92$) teaches trivial
  copy-paste induction instead of reasoning, artificially deflating training loss!
- Empirically, converting just **`20%–35%`** of Stage 1/2 packed windows from
  random packing to bounded `ICP` similarity walks improves multi-hop QA,
  few-shot reasoning, and repository synthesis by **`+5` to `+8` points** at zero
  additional training FLOPs!

```jai
// Greedy unvisited kNN walk packer with [min_cos, max_cos] band enforcement
// for In-Context Pretraining (ICP) document chains.
pack_icp_chain :: (
    start_doc: u32, knn_ids: []u32, knn_cos: []f32, k: int,
    doc_tokens: []u32, visited: []bool, ctx_budget: u32,
    min_cos: f32, max_cos: f32, out_chain: *[..]u32
) -> u32 {
    cur := start_doc;
    used_tokens: u32 = 0;
    while !visited[cur] && used_tokens + doc_tokens[cur] <= ctx_budget {
        visited[cur] = true;
        array_add(out_chain, cur);
        used_tokens += doc_tokens[cur];

        best_next: u32 = 0xffff_ffff;
        best_sim:  f32 = -1.0;
        base := int(cur) * k;
        for j: 0..<k {
            cand := knn_ids[base + j];
            sim  := knn_cos[base + j];
            if !visited[cand] && sim >= min_cos && sim <= max_cos && sim > best_sim {
                if used_tokens + doc_tokens[cand] <= ctx_budget {
                    best_sim  = sim;
                    best_next = cand;
                }
            }
        }
        if best_next == 0xffff_ffff { break; }
        cur = best_next;
    }
    return used_tokens;
}
```

## Acceptance checks and independent evidence

- **Collapse vs. accumulation test:** Across 4 recursive generations on a
  10M-parameter toy grammar/fact benchmark, `100%` synthetic replacement loses
  `> 40%` rare-tail token recall, whereas `30%` human accumulation + verifier
  gating preserves `>= 99%` tail recall while improving reasoning accuracy over
  generation 0.
- **Diversity gate rejection:** Injecting a repetitive 10-template synthetic
  batch trips both the `zstd_ratio` and `cluster_entropy_bps < 9000` admission
  gates automatically.
- **`ICP` bounded-walk invariant:** `pack_icp_chain` visits every admitted
  document at most once (`0` duplicates), respects `ctx_budget`, and rejects
  near-duplicate neighbors (`sim > max_cos`).
- **Decontamination ordering invariant:** Every synthetic shard runs through
  [chapter 290](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md)'s
  full 13-gram + semantic benchmark decontamination *after* generation (because
  a teacher model can accidentally regurgitate memorized benchmark items into
  synthetic prose!).
