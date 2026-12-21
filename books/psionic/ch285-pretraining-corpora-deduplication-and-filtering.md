# 285. Pretraining corpora, deduplication and quality filtering

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> end-to-end pretraining corpus engineering pipeline: WARC HTML/math/code
> extraction, PII and toxicity filtering, exact and MinHash/LSH fuzzy
> deduplication, semantic embedding clustering deduplication, classifier and
> perplexity quality filtering, benchmark decontamination, and OCR/PDF
> multimodal corpus assembly. No live multi-terabyte corpus pipeline is
> qualified here.

[Chapter 120](ch120-data-and-resumable-state.md) made train/test splitting a
checked, leak-free object on small indexed datasets. At pretraining scale —
hundreds of billions to tens of trillions of tokens harvested from web crawls,
repositories, scientific PDFs, and books — corpus quality governs the
asymptotic floor of validation loss far more than minor architectural tweaks.
This chapter makes every stage between raw bytes and packed token shards an
auditable, deterministic, content-addressed stage.

## 1. WARC HTML, math and code extraction

Raw Common Crawl WARC records mix natural prose with navigation boilerplate,
cookie banners, broken UTF-8, LaTeX math islands (`$...$`, `\[...\]`, MathML),
and fenced `<pre><code>` blocks. Naive boilerplate strippers destroy
indentation in Python, strip mathematical operators, and flatten tables into
unparseable token soup.

A deterministic extractor parses each WARC payload into typed spans (`PROSE`,
`CODE`, `MATH`, `TABLE`, `BOILERPLATE`) and applies explicit structural rules:

1. **Byte-level normalization:** Decode UTF-8 with explicit replacement tracking;
   refuse binary payloads and pages whose replacement-character fraction exceeds
   `0.5%`. Preserve canonical line endings (`\n`) and never collapse leading
   indentation inside `CODE` spans.
2. **Boilerplate scoring:** Score DOM subtrees by link-density, text-to-tag
   ratio, and repeated template shingle frequency across the same registered
   domain. Drop navigation/footer subtrees while exempting `<pre>`, `<code>`,
   `<math>`, and KaTeX/MathJax annotation blocks.
3. **Math and code preservation:** Normalize MathML and MathJax `<script
   type="math/tex">` back to canonical LaTeX delimiters; retain language tags
   from `<code class="language-...">` so downstream code-packing filters see
   verified file types.
4. **Provenance record:** Emit a canonical SHA-256 content hash (`doc_digest`),
   source WARC URI, crawl timestamp, MIME/language tag, and span byte offsets.

```jai
DocSpanKind :: enum u8 { PROSE; CODE; MATH; TABLE; BOILERPLATE; }

CorpusDocMeta :: struct {
    doc_id:          u64;
    content_sha256:  [32]u8;
    domain_hash:     u64;
    crawl_epoch_sec: u64;
    license_code:    u8;     // 0 = unknown (refused by admission)
    lang_code:       u16;
    byte_len:        u32;
    code_ratio_bps:  u16;    // basis points 0..10000
    math_ratio_bps:  u16;
}
```

## 2. PII scrubbing and toxicity filtering

Compliance, memorization safety, and downstream usability require deterministic
scrubbing *before* deduplication and tokenizer counting so redacted sentinels
do not leak into vocabulary statistics:

- **Structured PII detection:** Linear-time DFA regexes plus checksum
  validators (Luhn for payment cards, IBAN mod-97, IPv4/IPv6 CIDR exclusions
  for RFC-1918/documentation ranges so networking tutorials survive, email and
  phone heuristics). Replace verified spans with typed placeholders
  (`<EMAIL>`, `<PHONE>`, `<IP>`) rather than deleting surrounding syntax.
- **Toxicity and spam heuristics:** Combine URL blocklists, adult/gambling
  domain filters, character-repetition ratios, stop-word density, and a pinned
  lightweight linear/fastText toxicity classifier with an explicit score
  threshold recorded in the corpus manifest. Never silently drop documents
  without logging the rejection reason counter per shard.

## 3. Exact and MinHash/LSH fuzzy deduplication

Duplicate web documents cause two distinct pretraining pathologies: wasted
compute on repeated boilerplate and verbatim memorization that degrades
out-of-distribution generalization. Deduplication runs in three tiers:

1. **Exact URL & document-hash dedup:** Collapse identical `content_sha256`
   bytes and canonicalized URLs, retaining the earliest clean crawl timestamp
   plus a `duplicate_count` feature (useful later as a quality signal — pages
   copied moderately often can be high-value references, while 10,000x copies
   are template spam).
2. **Exact substring / paragraph dedup (suffix array / rolling hash):** Remove
   repeated multi-sentence boilerplate blocks (`>= 50` tokens) shared across
   otherwise distinct pages without deleting the unique prose around them.
3. **MinHash + Locality-Sensitive Hashing (LSH) fuzzy dedup:**
   Represent each normalized document as the set $S$ of its $k$-shingles
   (typically 5-word or 13-byte shingles). Compute $m = b \cdot r$ independent
   universal hash permutations (e.g. $b = 20$ bands of $r = 5$ rows, $m = 100$
   or $b = 14, r = 8, m = 112$). Two documents with Jaccard similarity $J$ match
   in at least one band with probability:

   $$P(\text{candidate} \mid J) = 1 - (1 - J^r)^b$$

   At $(b = 20, r = 5)$, the S-curve inflection point sits at
   $t \approx (1/b)^{1/r} \approx 0.55$; at $(b = 14, r = 8)$, it sharpens to
   $t \approx 0.72$. Emit candidate edges into a deterministic union-find
   connected-components pass (ordered by `doc_id` so the surviving cluster
   representative is independent of worker scheduling), optionally verifying
   exact Jaccard $\ge \tau$ on candidates before dropping duplicates.

## 4. Semantic embedding clustering deduplication

Lexical MinHash misses paraphrases, near-identical SEO rewrites, and
cross-site translations of the same article. Semantic deduplication embeds
documents with a pinned encoder (reusing [chapter 54](ch054-search-the-coax-book.md)
and [chapter 55](ch055-search-without-scanning-everything.md)'s normalized vector
index), partitions the embedding space with $K$-means (e.g. $K \approx \sqrt{N}$
to $50{,}000$ centroids on spherical embeddings), and within each cluster
computes pairwise cosine similarity $\cos(e_i, e_j)$.

When $\cos(e_i, e_j) \ge \epsilon$ (typically $\epsilon \in [0.85, 0.92]$),
retain the document closest to the cluster's high-quality centroid or highest
classifier quality score, while dropping near-duplicates. Because $K$-means
clustering depends on initialization, pin the centroid seed and publish the
exact cluster-retention ratio alongside the MinHash retention ratio.

## 5. Quality filtering: fastText classifiers and perplexity bands

Raw deduplicated web text still contains huge volumes of low-information
SEO copy, machine-translated spam, and incoherent lists. Two orthogonal
filters isolate high-signal training documents:

- **Classifier-based quality filtering (fastText / lightweight encoders):**
  Train binary or graded rubric classifiers (e.g. educational value, reasoning
  density, STEM rigor) using hashed word + character $n$-gram features
  (fastText) or distilled small transformer encoders scored on synthetic
  rubric labels (`0..5`). Instead of a single brittle hard threshold, calibrate
  **score-stratified buckets** (top 10%, 10–30%, 30–60%) so
  [chapter 286](ch286-data-mixtures-curricula-and-packed-sequences.md) can
  anneal toward the top decile during cooldown without starving token volume
  during early Stage 1.
- **Perplexity-based filtering (KenLM / small reference LM):**
  Score each document with a pinned 5-gram Kneser-Ney model or small
  100M-parameter language model trained on clean reference prose. **Band-pass
  rather than low-pass:** extremely *high* perplexity catches garbled OCR,
  base64 blobs, and corrupted encodings, while extremely *low* perplexity
  catches repetitive template spam (`"click here click here"`). Retain the
  calibrated middle band `[p_lo, p_hi]` per language family.

## 6. Benchmark decontamination scrubbing

Evaluating a pretrained model on benchmarks that leaked into its pretraining
shards invalidates every scaling curve and promotion gate. Decontamination
runs *against a pinned registry of held-out evaluation suites* (exact hashes
of test prompts, answers, and code problems):

1. **Exact & fuzzy $n$-gram decontamination:** Build a Bloom filter or exact
   hash index of all 8-gram through 13-gram word/token windows from every
   held-out evaluation split. Flag any pretraining document overlapping a test
   item above threshold (e.g. any 13-gram hit, or $\ge 80\%$ 8-gram overlap on
   short prompts) and remove either the entire document or a generous margin
   around the match.
2. **Embedding-based paraphrase decontamination:** Catch translated or
   rephrased test questions via cosine search against held-out eval embeddings
   ($\cos \ge 0.88$), logging every flagged pair to an audit table so human
   reviewers can inspect false positives without exposing test answers inside
   training logs.
3. **Immutable manifest binding:** Record the exact SHA-256 of the eval-suite
   decontamination index inside every packed shard's header so later chapters
   can prove *which* benchmarks the corpus was scrubbed against.

## 7. OCR and PDF interleaved multimodal corpus assembly

High-value scientific papers, textbooks, engineering manuals, and technical
schematics live in PDFs rather than HTML. A unified multimodal corpus builder
processes PDFs into interleaved text-and-image sequences:

- **Layout-aware OCR & reading-order recovery:** Segment multi-column pages,
  headers/footers, equations, tables, and figures using a pinned layout
  detector; convert equations to canonical LaTeX and tables to structured
  Markdown/HTML; drop running page headers and line-wrap hyphenation artifacts.
- **Interleaved image-text serialization:** Keep high-resolution figure crops
  (diagrams, plots, charts) anchored in exact reading order with `<image_id>`
  tokens pointing to content-addressed image tiles, plus bounding-box and DPI
  metadata so [chapter 289](ch289-sparse-moe-routing-multi-token-and-recurrent-depth.md)'s
  early-fusion multimodal models can consume interleaved page sequences natively.

## Acceptance checks and independent evidence

- **Deterministic extraction & PII:** Re-running extraction + PII scrubbing on
  a pinned 10,000-WARC fixture produces identical SHA-256 shard digests across
  1, 4, and 16 worker threads; 100% of synthetic planted emails, credit cards,
  and math/code spans pass precision/recall gates.
- **MinHash/LSH & semantic dedup:** On a planted corpus containing exact
  copies, 15%-edited fuzzy duplicates, and paraphrased pairs, exact + LSH +
  semantic dedup remove $\ge 98\%$ of planted duplicates while keeping false
  merges below `0.2%`, with union-find output bit-identical regardless of shard
  input order.
- **Quality & decontamination audit:** Perplexity band-pass rejects planted
  garbled/repetitive junk; $n$-gram + embedding decontamination achieves
  `100%` recall on planted verbatim and paraphrased held-out benchmark items
  and records the eval-index digest in the output manifest.
