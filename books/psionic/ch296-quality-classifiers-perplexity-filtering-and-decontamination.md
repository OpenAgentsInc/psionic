# 296. Quality classifiers, perplexity filtering and decontamination forensics

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 285](ch285-pretraining-corpora-deduplication-and-filtering.md) into
> rubric-distilled web quality classifiers (FineWeb-Edu / DCLM fastText),
> score-stratified bucket calibration, KenLM Kneser-Ney band-pass perplexity
> thresholds, WARC math/code DOM preservation, deterministic PII/toxicity
> scrubbing, and dual-layer $n$-gram + semantic decontamination plus post-hoc
> checkpoint contamination forensics. No live multi-trillion-token filtering
> pipeline is qualified here.

After deduplication removes ~70% of raw web bytes, the remaining ~30% is still
overwhelmingly low-signal: auto-generated weather reports, scraped SEO listicles,
broken navigation dumps, and machine-translated spam. Moving from raw heuristic
web filtering to **calibrated model-based quality scoring** delivers one of the
largest single jumps in pretraining sample efficiency (`2x–4x` fewer tokens to
reach the same MMLU, GSM8K, and HumanEval accuracy).

## 1. Structural WARC extraction and math/code fidelity

Before scoring text quality, extraction must not corrupt the very STEM and code
documents worth keeping:

1. **DOM subtree classification:** Compute per-node link-text ratio
   $r_{\text{link}} = \text{bytes}(\texttt{<a>}) / \text{bytes}(\text{node})$,
   punctuation density, and repeated cross-page template shingle hashes within
   each registered domain. Prune `nav`, `footer`, `aside`, cookie overlays, and
   high-$r_{\text{link}}$ menus while **hard-whitelisting** `<pre>`, `<code>`,
   `<math>`, `<table>`, and KaTeX/MathJax annotation elements.
2. **Canonical math & table serialization:** Parse MathML and LaTeX script tags
   into uniform inline (`$...$`) and display (`$$...$$`) delimiters; convert
   clean `<table>` nodes into aligned Markdown pipe tables instead of collapsing
   cells into space-separated number soup; preserve exact leading whitespace
   and language identifiers inside fenced code blocks.
3. **Heuristic pre-filters (Gopher / C4 / FineWeb rules):** Cheap $O(n)$ gates
   that drop obvious garbage before running neural classifiers:
   - Document length outside `[50, 100_000]` words (unless code/book source).
   - Mean word length outside `[3, 10]` characters (Latin scripts); symbol-to-word
     ratio `> 0.1` for prose (exempting `CODE` and `MATH` spans!).
   - High duplicate-line fraction (`> 30%`) or duplicate 5-gram character fraction
     (`> 20%`), catching scraped logs and SEO keyword stuffing.
   - Fraction of lines ending in terminal punctuation or starting with bullet
     points outside language-calibrated bounds.

## 2. Rubric-distilled web classifiers: fastText vs. neural encoders

Two classifier architectures complement each other at web scale:

1. **Rubric-distilled neural scorers (FineWeb-Edu / Nemotron-CC style):**
   Sample `500k`–`1M` diverse web documents and score each on an explicit
   integer rubric (`0` = spam/boilerplate, `1` = shallow news/blog, `2` = coherent
   factual prose, `3` = clear educational explanation, `4` = university-level
   technical exposition, `5` = textbook/research-paper rigor) using a strong
   open teacher model. Distill those rubric labels into a fast compact encoder
   (`100M`–`300M` parameters, FP8/BF16 inference at `> 50k` docs/sec per GPU)
   predicting continuous regression scores $\hat{s} \in [0, 5]$.
2. **High-throughput hashed $n$-gram classifiers (DCLM fastText):**
   Train a `2`-to-`3`-gram hashed linear classifier (`dim = 64–128`, `2M` hash
   buckets) contrasting curated high-signal positives (e.g. OH-2.5, ELI5,
   textbooks, clean technical Q&A) against random Common Crawl negatives.
   fastText runs at **`> 1M` documents/sec on CPU**, requires zero GPU hours,
   and often beats neural scorers on *diversity* because it avoids overfitting
   to one teacher's stylistic quirks!
3. **Ensemble & score-stratified bucketing (never one brittle cutoff!):**
   A single hard threshold (e.g. `score >= 3.0`) discards 90% of the web,
   causing data starvation and erasing colloquial language, world trivia, and
   non-academic domains. Instead, partition the corpus into **calibrated quality
   tiers** (`Q5` top 5%, `Q4` 5–15%, `Q3` 15–35%, `Q2` 35–65%, `Q1` bottom 35%)
   stored as separate addressable shard pools so
   [chapter 297](ch297-doremi-regmix-annealing-and-online-batch-selection.md)
   can train broadly on `Q2–Q5` in Stage 1 and anneal sharply onto `Q4–Q5`
   during WSD cooldown.

```jai
QualityBucketManifest :: struct {
    scorer_digest:     [32]u8;    // SHA-256 of pinned classifier weights
    tier_edges_q1000:  [5]i32;    // score cutoffs * 1000 for Q1..Q5
    tier_token_counts: [5]u64;
    ppl_band_lo_x100:  u32;       // per-language KenLM lower bound
    ppl_band_hi_x100:  u32;       // per-language KenLM upper bound
    pii_redacted_spans: u64;
    decontam_index_sha: [32]u8;
}
```

## 3. KenLM Kneser-Ney band-pass perplexity filtering

Train a 5-gram modified Kneser-Ney language model per script/language on clean
reference prose (e.g. Wikipedia + curated books). For every document $d$,
compute perplexity $\text{PPL}(d) = \exp\!\left(-\frac{1}{T}\sum_t \log P_{\text{KN}}(w_t \mid w_{t-4:t-1})\right)$:

- **Upper cutoff `ppl_hi` (e.g. 95th percentile):** Rejects garbled OCR,
  base64/hex dumps, corrupted character encodings, and machine-translated word
  salad.
- **Lower cutoff `ppl_lo` (e.g. 2nd–5th percentile):** Rejects degenerate
  repetitive templates (`"Buy cheap shoes online. Buy cheap shoes online."`)
  that achieve artificially tiny perplexity!
- **Domain exemption:** Never apply prose KenLM cutoffs to `CODE` or `MATH`
  shards (where syntax symbols look high-perplexity to a Wikipedia $n$-gram
  model); score code with a dedicated code-trained KenLM or AST-parseability
  gate (`tree-sitter` syntax error rate `< 5%`).

## 4. Deterministic PII scrubbing and toxicity/compliance gates

Run PII redaction *before* deduplication and tokenization so redacted tokens
never poison vocabulary merges:

- **Linear-time DFA + algorithmic validators:** Avoid backtracking regexes
  (ReDoS risk on hostile web pages). Validate candidate credit card numbers
  with Luhn mod-10, IBANs with mod-97, SSN/tax IDs with structural exclusions,
  and IPv4/IPv6 with explicit RFC-1918 / RFC-5737 documentation CIDR exemptions
  (`10.0.0.0/8`, `192.0.2.0/24`, `127.0.0.0/8`, `2001:db8::/32`) so systems
  programming and networking tutorials stay intact!
- **Typed placeholder preservation:** Replace verified PII spans with
  consistent placeholders (`<EMAIL>`, `<PHONE>`, `<IP_ADDR>`, `<CARD_NUM>`)
  and log exact per-category span counts per shard.
- **Toxicity & CSAM/malware exclusion:** Filter against pinned domain
  blocklists, hash lists, and a calibrated lightweight toxicity classifier,
  separating *malicious/abusive spam* from benign medical, legal, and literary
  discussion via multi-label scoring rather than crude single-word banlists.

## 5. Dual-layer benchmark decontamination and post-hoc forensics

Pretraining contamination invalidates every scaling-law fit and downstream
comparison. Enforce both **pre-training scrubbing** and **post-training
checkpoint forensics**:

1. **Pre-training $n$-gram scrubbing (exact + normalized):** Build an immutable
   index of all normalized 8-gram through 13-gram word spans across every pinned
   evaluation suite (MMLU-Pro, GSM8K, MATH, HumanEval, MBPP, SWE-bench, GPQA,
   Terminal-Bench, BBH, IFEval). Remove any training document containing an
   exact 13-gram match or $\ge 80\%$ 8-gram coverage of any test prompt/solution.
2. **Pre-training semantic paraphrase scrubbing:** Embed every held-out eval
   question and search the corpus index for $\cos(e_{\text{doc}}, e_{\text{eval}}) \ge 0.88$,
   quarantining matches (catching translated or reworded leaked test sets).
3. **Post-hoc checkpoint forensics (proving clean training empirically):**
   - *Exchangeability / Shuffled-Option Test:* For a clean model, swapping the
     order of multiple-choice options or benchmark rows does not systematically
     increase log-likelihood; a contaminated checkpoint assigns anomalously
     higher probability to the canonical published file order ($p < 0.01$ via
     paired permutation test).
   - *Min-K%++ Surprisal Audit:* Compute normalized token log-probability
     $z_t = (\log p(x_t \mid x_{<t}) - \mu_t) / \sigma_t$ over the lowest-$K\%$
     tokens (`K = 20%`) of held-out benchmarks vs. freshly authored post-cutoff
     canaries; statistically elevated Min-K%++ scores flag residual leakage.

## 6. Worked Kneser-Ney perplexity and contamination permutation math

**Why Kneser-Ney beats raw MLE $n$-gram counts for perplexity filtering:**
Consider the word `"Francisco"`, which occurs 100 times in a corpus — almost
exclusively inside `"San Francisco"`. Raw unigram MLE assigns `"Francisco"` a
high unigram backoff probability, falsely rewarding broken text like `"the
Francisco"`. **Interpolated Kneser-Ney** backs off not to raw token frequency,
but to **continuation fertility** — how many *distinct left contexts* $N_{1+}(\cdot, w)$
precede $w$:

$$P_{\text{KN}}(w_t \mid w_{t-1}) = \frac{\max(c(w_{t-1}, w_t) - D,\; 0)}{c(w_{t-1})} + \lambda(w_{t-1})\, P_{\text{cont}}(w_t), \qquad P_{\text{cont}}(w_t) = \frac{N_{1+}(\cdot, w_t)}{\sum_{v} N_{1+}(\cdot, v)}$$

Worked 2-gram check ($D = 0.75$, 10 distinct bigram types total):
- Suppose $c(\text{in}) = 20$, $c(\text{in}, \text{Francisco}) = 0$, and
  $N_{1+}(\text{in}, \cdot) = 4$ distinct continuations follow `"in"`, so
  backoff weight $\lambda(\text{in}) = \frac{0.75 \times 4}{20} = 0.15$.
- `"Francisco"` appears 100 times, all after `"San"` ($N_{1+}(\cdot, \text{Francisco}) = 1$),
  so $P_{\text{cont}}(\text{Francisco}) = 1 / 10 = 0.10$ and
  $P_{\text{KN}}(\text{Francisco} \mid \text{in}) = 0 + 0.15 \times 0.10 = 0.015$.
- Contrast `"London"` appearing 20 times across 6 distinct predecessors
  ($N_{1+}(\cdot, \text{London}) = 6$): $P_{\text{cont}}(\text{London}) = 0.60$ and
  $P_{\text{KN}}(\text{London} \mid \text{in}) = 0.090$ — `6x` higher despite
  `5x` lower raw count!

**Fast hashed $n$-gram quality scorer (DCLM fastText inference in Coax):**

```jai
// Score tokenized words + hashed bigrams/trigrams in O(T * d) with zero heap allocs.
fasttext_quality_score :: (
    word_ids: []u32,
    emb: []f32,          // [bucket_count * dim]
    out_w: []f32,        // [dim] linear rubric head
    bucket_count: u64,
    dim: int
) -> f32 {
    avg: [128]f32;
    for k: 0..<dim { avg[k] = 0.0; }
    count := 0;
    for t: 0..<word_ids.count {
        // Unigram + hashed bigram
        b0 := u64(word_ids[t]) % bucket_count;
        row0 := int(b0) * dim;
        for k: 0..<dim { avg[k] += emb[row0 + k]; }
        count += 1;
        if t + 1 < word_ids.count {
            h := (u64(word_ids[t]) * 116049371 + u64(word_ids[t + 1])) % bucket_count;
            row1 := int(h) * dim;
            for k: 0..<dim { avg[k] += emb[row1 + k]; }
            count += 1;
        }
    }
    if count == 0 { return 0.0; }
    inv := 1.0 / f32(count);
    dot: f32 = 0.0;
    for k: 0..<dim { dot += (avg[k] * inv) * out_w[k]; }
    return dot;
}
```

**Exact option-permutation exchangeability test for benchmark leakage:**
Given an $M$-question 4-choice benchmark ($4! = 24$ option permutations per
question), let $\ell_q^{(0)}$ be the checkpoint's log-likelihood of the
published canonical text of question $q$, and $\ell_q^{(1)}, \dots, \ell_q^{(23)}$
be the log-likelihoods of the 23 non-canonical option orderings (holding text
bytes strictly equal!). Under the null hypothesis of **zero verbatim benchmark
file memorization**, the canonical ordering's rank $R_q \in \{1, \dots, 24\}$ is
uniform ($\mathbb{E}[R_q] = 12.5$, $\text{Var}(R_q) = (24^2 - 1)/12 = 47.917$).
Across $M = 200$ questions, standardized statistic
$Z = \frac{\sum_{q=1}^M (12.5 - R_q)}{\sqrt{200 \times 47.917}}$ follows
$\mathcal{N}(0, 1)$: even **15%** leaked items shifts $Z > 4.2$ ($p < 1.3 \times 10^{-5}$)!

## Acceptance checks and independent evidence

- **Classifier calibration & ROC:** On a held-out human-rubric test set of
  2,000 web pages, the distilled quality scorer achieves Spearman $\rho \ge 0.82$
  with ground-truth rubric scores, and `Q5` vs. `Q1` proxy training (`100M` LM,
  `2B` tokens) lowers MMLU/ARC BPB by `>= 0.08` bits/byte.
- **PII precision/recall & networking safety:** 100% recall on planted Luhn
  cards, emails, and public IPs while retaining `100%` of RFC-1918/RFC-5737
  IPs inside planted networking tutorials.
- **Decontamination & forensic verification:** Injecting 100 verbatim and 100
  paraphrased test items into a toy corpus yields `100%` verbatim removal and
  `>= 95%` paraphrase removal; running the exchangeability permutation test on
  an intentionally contaminated toy checkpoint detects leakage at $p < 10^{-4}$
  while passing (`p > 0.1`) on the scrubbed control checkpoint.
