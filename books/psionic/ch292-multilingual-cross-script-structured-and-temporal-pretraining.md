# 292. Multilingual, cross-script, structured-table and temporal pretraining

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> multilingual, cross-script, structured-data, and temporal pretraining recipes:
> `UniMax` epoch-capped language balancing vs. temperature sampling, parallel
> bitext and code-switched alignment bridges preventing cross-lingual knowledge
> siloing, Unicode `NFC` vs. `NFKC` pitfalls across scripts and math, temporal
> `<|doc_date|>` metadata conditioning, relational table/knowledge-graph
> serialization, and scientific numeric / time-series tokenization (`xVal` &
> factored IEEE tokens). No `200`-language corpus build is qualified here.

English web prose accounts for `< 45%` of human written knowledge—and free-form
prose accounts for only a fraction of structured engineering data (relational
tables, financial/telemetry time series, Wikidata entity graphs, versioned API
specifications). A naive English-centric crawl with uniform concatenation fails
on four fronts simultaneously:

1. **Multilingual tail overfitting + head starvation:** Multinomial temperature
   sampling ($p_\ell \propto n_\ell^{1/\tau}$) repeats tiny low-resource corpora
   `80×` (causing severe memorization loss spikes!) while starving English/Chinese/code
   capacity (`curse of multilinguality`).
2. **Cross-lingual representation siloing:** Without explicit alignment bridges,
   a model learns a medical or physics law in English shards yet hallucinates on
   the exact same question in Japanese, Arabic, or Hindi because mid-layer
   language subspaces fail to align!
3. **Silent Unicode & script byte-tax bugs:** Applying `NFKC` normalization
   destroys mathematical notation ($\mathbb{R}^2 \to \text{R2}$, $\frac{1}{2}$
   vulgar fractions, superscripts) and CJK compatibility ideographs, while
   3-byte UTF-8 Indic/Arabic/Cyrillic scripts suffer `2x–4x` sequence-length
   taxes if vocabulary allocation ignores byte fertility.
4. **Temporal & structural blindness:** Undated 2014 and 2026 articles assert
   contradictory facts (`"Current Linux LTS is 3.14"` vs. `"6.12"`), forcing the
   model into high-entropy probability averaging instead of time-indexed world
   knowledge!

---

## 1. `UniMax` Epoch-Capped Language Balancing vs. Temperature Sampling

Suppose language $\ell \in \{1, \dots, L\}$ has $D_\ell$ unique deduplicated
clean tokens, and our total multilingual training budget is $D_{\text{total}}$
tokens. Classic mT5/XLM-R temperature sampling sets mixture weight
$w_\ell = D_\ell^{1/\tau} / \sum_j D_j^{1/\tau}$ ($\tau \approx 3.3$, i.e. exponent
$0.3$).

**Why temperature sampling breaks at `15T`-token frontier scale:**
Look at what happens when $D_{\text{total}} = 15\text{T}$, $D_{\text{en}} = 8\text{T}$,
and a low-resource language $\ell_{\text{low}}$ has $D_{\text{low}} = 500\text{M}$
clean tokens:
- At exponent $0.3$, $w_{\text{low}} / w_{\text{en}} = (5\times 10^8 / 8\times 10^{12})^{0.3} \approx 0.055$.
- If $w_{\text{en}} \approx 0.40$, then $w_{\text{low}} \approx 0.022 \implies$ the
  trainer demands $0.022 \times 15\text{T} = \mathbf{330\text{B}}$ tokens from a
  $500\text{M}$-token pool—**`660` epochs of verbatim repetition**! Beyond $4$–$5$
  epochs ([chapter 286](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md)),
  marginal generalization is near zero and memorizing gradients destabilize
  shared attention heads.

### Exact **`UniMax`** Allocation Algorithm (`Chung et al.`)

Fix a hard **maximum epoch cap $E_{\max}$** (typically $E_{\max} = 4$ epochs for
high-quality unique text, $E_{\max} = 1$ for noisy web):

1. Sort languages ascending by available clean tokens $D_1 \le D_2 \le \dots \le D_L$.
2. Iteratively test whether allocating uniform budget $B_{\text{rem}} / (L - i + 1)$
   to language $i$ exceeds $E_{\max} D_i$:
   - If $E_{\max} D_i < \frac{B_{\text{rem}}}{L - i + 1}$, cap language $i$ at
     exact budget **$B_i = E_{\max} D_i$**, subtract $B_i$ from $B_{\text{rem}}$,
     and advance $i \leftarrow i + 1$.
   - Otherwise, distribute the remaining budget $B_{\text{rem}}$ **uniformly**
     (or temperature-weighted with $\tau \in [1.5, 2.0]$) across all remaining
     data-rich languages $j \ge i$!

```jai
// Exact UniMax epoch-capped multilingual token budget solver
solve_unimax_budgets :: (avail_tokens: []f64, total_budget: f64, max_epochs: f64, out_budget: []f64) {
    // Assumes avail_tokens[0..<n] is sorted ascending.
    n := avail_tokens.count;
    rem := total_budget;
    for i: 0..<n {
        rem_langs := f64(n - i);
        fair_share := rem / rem_langs;
        cap := max_epochs * avail_tokens[i];
        if cap < fair_share {
            out_budget[i] = cap;
            rem -= cap;
        } else {
            for j: i..<n { out_budget[j] = fair_share; }
            return;
        }
    }
}
```

**Byte-Premium & Script-Fertility Correction:** Always measure $D_\ell$ and
$B_\ell$ in **canonical UTF-8 semantic units (or English-equivalent translated
character units)**, *not* raw BPE token counts! If Hindi requires `2.2` tokens
per word while English requires `1.2`, allocating equal *token* budgets gives
Hindi `45%` less semantic content! Multiply target budgets by each language's
measured **fertility ratio** $f_\ell / f_{\text{en}}$ ([chapter 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md)).

---

## 2. Cross-Lingual Knowledge Transfer Bridges & Unicode Script Hygiene

### 2.1 Breaking Cross-Lingual Silos (`Parallel Interleaving` & `Romanized Bridges`)

Monolingual shards alone align shared concepts weakly in middle layers,
especially across disjoint scripts (Latin $\leftrightarrow$ Arabic, Devanagari,
Hangul, Kanji). Dedicating just **`1.5%–3.0%` of pretraining tokens** to
structured cross-lingual bridges dramatically boosts zero-shot factual transfer:

1. **Paragraph- and Sentence-Interleaved Parallel Documents:** Rather than
   separating bilingual corpora into isolated source/target files, interleave
   aligned paragraphs `[lang=en] P_1 [lang=ja] P_1' [lang=en] P_2 [lang=ja] P_2'`
   (and multi-way Wikipedia/scientific abstract alignments across hub languages
   `en, zh, es, fr, de, ar, ru, hi, ja, ko, pt`) so causal attention directly
   attends from target-language tokens onto source-language entity representations!
2. **Code-Switched & Bilingual Technical Glossaries:** Synthesize bilingual STEM
   explanations where technical definitions retain canonical notation alongside
   native-language derivations, locking technical manifolds together across
   languages.
3. **Transliteration / Script-Twin Augmentation for Low-Resource Scripts:** For
   closely related languages split across scripts (e.g., Hindi Devanagari vs.
   Urdu Perso-Arabic, Serbian Cyrillic vs. Latin, Tajik Cyrillic vs. Persian),
   pairing `10%` lossless ISO-15919 / ICU romanized twin passages allows shared
   phonological/lexical roots to pool statistical strength.

### 2.2 Unicode Normalization Invariants (`NFC` Good, `NFKC` Fatal!)

| Unicode Rule | What `NFKC` Does (NEVER Use Globally!) | Psionic Pretraining Rule |
| --- | --- | --- |
| **Math & Physics Symbols** | Collapses $\mathbb{R}, \mathbf{x}, \mathcal{L}, x^2, \text{H}_2\text{O} \to \texttt{R, x, L, x2, H2O}$ — **destroying formulas**! | **Preserve exact codepoints (`NFC` only, or raw UTF-8 on code/LaTeX)!** |
| **CJK Compatibility & Hangul** | Alters Kangxi radicals / enclosed numerals; decomposed Hangul Jamo (`NFD` `U+1100..11FF`) triples token length vs. composed syllables (`U+AC00..D7A3`). | Apply canonical **`NFC` composition** to natural-language web text; **zero normalization** on source code (`git` hashes/tests break!). |
| **Invisible Control / Bidir Spoofing** | Leaves Trojan-Source bidirectional overrides (`U+202E RLO`) and zero-width space watermarks intact while preserving `U+200C ZWNJ` needed in Persian/Indic! | Strip `U+202A..202E` & `U+2066..2069` bidi overrides on code; **preserve `U+200C`/`U+200D` (`ZWNJ`/`ZWJ`)** on Perso-Arabic, Indic & emoji! |

---

## 3. Temporal Grounding, Structured Tables, and Numeric / Time-Series Tokens

### 3.1 Document Timestamp Conditioning (`<|doc_date: YYYY-MM|>`)

On unconditioned web corpora, `"Who is the Prime Minister of Japan?"` or `"What
is the signature of React useOptimistic?"` has conflicting ground-truth answers
across 2015, 2021, and 2026 crawls—forcing the LM head to smear probability mass
across outdated answers (**temporal interference**).

- Extract verified publication/crawl/commit timestamps `(pub_date, crawl_date)`
  during WARC & git ingestion ([chapter 290](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md)).
- Prepend a compact metadata header `<|meta date="2026-09" domain="docs.rs"|>` on
  `50%–70%` of dated documents (**with `30%–50%` header dropout** so unprefixed
  zero-shot prompts still work cleanly, defaulting at inference to the latest
  cutoff date `<|meta date="2026-12"|>`!).
- **Result:** Outdated 2018 tutorials still contribute valuable general language
  and historical knowledge *without* polluting 2026 API/fact predictions, and
  temporal contamination checks (`pub_date < benchmark_release_date`) become
  machine-verifiable!

### 3.2 Relational Tables, Knowledge Graphs, and Dual Row/Column Serialization

Flattening HTML `<table>`, CSV, and Parquet datasets naively into whitespace-separated
text loses column headers after row 20 (`800` tokens down, the model no longer
knows whether `42.7` is column 7 `sodium_mg` or column 8 `potassium_mg`!).
Rotate across four structured table grammars during pretraining:

1. **Key-Value JSON-Lines / Repeating-Header Chunks:** Repeat schema header rows
   every `32` records on wide tables, or serialize `{"patient_id": 14, "sodium": 139.2}`
   so column identity stays local in attention.
2. **Column-Major Transposed Views (`25%` of table shards):** Serialize each
   column vector `col "revenue_musd": [12.4, 15.1, 19.8, ...]` contiguously so
   single attention heads compute column summary statistics, outliers, and growth
   rates directly!
3. **Executable SQL + Table + Query Result Triples:** Pair sampled SQLite/DuckDB
   tables with synthesized `SELECT ... GROUP BY / JOIN` queries and exact engine
   outputs (`100%` execution-verified as in [chapter 293](ch293-synthetic-pretraining-corpora-verifiers-and-collapse-free-loops.md)).
4. **Entity-Linked Knowledge Subgraphs:** Linearize localized 2-hop Wikidata /
   scientific citation neighborhoods via depth-first entity walks interleaved
   with their Wikipedia source paragraphs, grounding multi-hop relational composition.

### 3.3 Scientific Numerics and Time-Series Tokenization (`IEEE-Factored` vs. `xVal`)

Standard single-digit BPE (`'3' '.' '1' '4' '1' '5'`, [chapter 298](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md))
makes scalar arithmetic clean, but long floating-point sensor arrays (`1,024`
telemetry readings = `8,192` digit tokens!) burn context and obscure scale
continuity (`9.999` and `10.001` share zero digit positions!). For scientific/tabular/time-series
modalities, two specialized representations complement digit BPE:

- **Scale-Normalized Discrete Bin Tokens (`Chronos` style):** Normalize each
  window by mean absolute scale $s = \frac{1}{T}\sum_t |x_t| + \epsilon$, emit
  one explicit scale header, and quantize $x_t / s$ onto $B = 4,096$ uniform or
  Gaussian-quantile vocabulary bins (`1 token / sample` = `8x` compression!).
- **Continuous Multiplicative Scalar Scaling (`xVal`) / Sign-Exponent-Mantissa
  Triples:** Map every number to a dedicated `<NUM>` token embedding scaled
  multiplicatively by $\log$-mantissa features $e_{\text{num}}(x) = \text{MLP}(\text{sign}(x), \lfloor\log_{10}|x|\rfloor, x / 10^{\lfloor\log_{10}|x|\rfloor})$
  trained with joint categorical + Huber continuous regression loss!

---

## Acceptance checks and independent evidence

- **`UniMax` budget conservation & cap proof:** `solve_unimax_budgets` satisfies
  $\sum_\ell B_\ell == B_{\text{total}}$ (whenever $\sum_\ell E_{\max} D_\ell \ge B_{\text{total}}$),
  $0 \le B_\ell \le E_{\max} D_\ell$ for every language $\ell$, and monotonic
  non-decreasing allocation $D_a \le D_b \implies B_a \le B_b$.
- **Unicode script & math preservation:** Running the text normalizer over an
  audit suite containing AMS-LaTeX Unicode math ($\forall x \in \mathbb{R}^n$),
  Persian `ZWNJ` (`می‌خواهم`), Korean Hangul, and source code with Trojan-Source
  `U+202E` preserves `100%` of math/Persian/Hangul semantics while stripping
  `100%` of bidi spoofing codepoints.
- **Temporal header isolation:** On a synthetic corpus where `"champion"` changes
  across years `2020..2026`, `<|meta date="YYYY"|>` conditioning with `30%`
  header dropout achieves `> 98%` year-specific recall and defaults cleanly to
  `2026` when unprefixed (vs. `~14%` uniform guessing without timestamps).
