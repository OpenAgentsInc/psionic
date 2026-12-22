# 295. MinHash, LSH and semantic deduplication at trillion-token scale

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 285](ch285-pretraining-corpora-deduplication-and-filtering.md) into
> exact algorithms, probability proofs, distributed union-find determinism,
> streaming suffix-array substring deduplication, spherical $K$-means
> SemDeDup, and explicit RAM/disk/network budgets for deduplicating
> multi-terabyte pretraining corpora. No live 100 TB deduplication cluster run
> is qualified here.

Raw Common Crawl snapshots contain **60%–85% duplicate or near-duplicate
bytes**: syndicated press releases, scraped StackOverflow mirrors, boilerplate
privacy notices, auto-generated e-commerce listings, and repeated crawl
snapshots across monthly dumps. Training on un-deduplicated web text inflates
memorization exponentially with repeat count, wastes FLOPs re-learning identical
templates, and can trigger late-stage double-descent instability when
high-frequency boilerplate dominates mini-batch gradients.

## 1. Exact URL, canonical document-hash and exact substring deduplication

Before computing approximate similarity, eliminate exact and verbatim-block
duplicates cheaply in $O(N)$ streaming passes:

1. **Canonical URL & SHA-256 collapse:** Strip tracking query parameters
   (`utm_*`, `fbclid`, `gclid`), normalize scheme/host case, and collapse
   identical normalized byte digests (`content_sha256`). Record `dup_count` as
   an auxiliary quality feature — moderate natural replication (`2`–`20` copies
   across distinct domains) correlates with canonical technical documentation,
   whereas `10,000+` identical copies indicates boilerplate spam.
2. **Exact substring deduplication via distributed suffix arrays / rolling Rabin-Karp:**
   Two unrelated pages frequently share an identical 100-token footer, license
   header, or cookie disclaimer. Exact document hashing misses this entirely.
   Build a parallel external-memory suffix array (or 64-bit rolling polynomial
   hash over sliding $L$-byte / $50$-token windows with $L = 50$ tokens). Any
   maximal span appearing $\ge 2$ times across distinct documents is marked as
   a duplicate byte interval `[lo, hi)`. Merge overlapping duplicate intervals
   per document and excise them while inserting an explicit `<cut>` boundary so
   non-contiguous sentences are never glued into a hallucinated bigram!

```jai
MinHashLshConfig :: struct {
    shingle_words:     u8;     // typically 5-word or 13-byte shingles
    num_bands:         u16;    // b, e.g. 14 or 20
    rows_per_band:     u16;    // r, e.g. 8 or 5 (total m = b * r)
    prime_modulus:     u64;    // Mersenne prime 2^61 - 1 = 2305843009213693951
    seed:              u64;    // pins universal hash pairs (a_i, b_i)
    verify_jaccard:    bool;   // true = exact Jaccard check on LSH candidates
    jaccard_threshold: f32;    // e.g. 0.75 or 0.80
}
```

## 2. MinHash mathematics and exact $(b, r)$ band-curve design

Represent normalized document $A$ (lowercased, punctuation-stripped, whitespace-collapsed
solely for signature extraction — never mutating the stored training text!) as
its set of $k$-shingles $S(A)$. The exact Jaccard similarity is
$J(A, B) = |S(A) \cap S(B)| / |S(A) \cup S(B)|$.

For a random permutation $\pi$ over the universe of shingle hashes, the
probability that the minimum hash agrees equals the exact Jaccard similarity:

$$\Pr\!\left[\min_{x \in S(A)} \pi(x) = \min_{x \in S(B)} \pi(x)\right] = \frac{|S(A) \cap S(B)|}{|S(A) \cup S(B)|} = J(A, B)$$

In practice, simulate $m = b \cdot r$ independent permutations using universal
linear hashing $h_i(x) = ((a_i \cdot x + b_i) \bmod p) \bmod 2^{32}$ over a
61-bit Mersenne prime $p = 2^{61} - 1$ (avoiding slow 128-bit division via
shift-and-add reduction). Partition the $m$-element signature into $b$ bands of
$r$ contiguous hashes each, and hash each band to a 64-bit bucket key. Two
documents collide into the same bucket in **at least one** band with S-curve
probability:

$$P(\text{candidate} \mid J) = 1 - \left(1 - J^r\right)^b$$

| Regime | $(b, r)$ | Total hashes $m$ | Inflection $t \approx (1/b)^{1/r}$ | $P(J=0.5)$ | $P(J=0.7)$ | $P(J=0.8)$ | $P(J=0.9)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Aggressive web dedup | `(20, 5)` | `100` | `0.55` | `0.470` | `0.974` | `0.999` | `1.000` |
| Standard RefinedWeb/FineWeb | `(14, 8)` | `112` | `0.72` | `0.053` | `0.564` | `0.913` | `0.999` |
| High-precision code/books | `(16, 16)` | `256` | `0.84` | `0.000` | `0.052` | `0.365` | `0.955` |

**Failure mode — false-positive chain collapse:** When LSH edges are merged
blindly via connected components without exact verification, a single noisy
template bridge document ($A \sim B$ and $B \sim C$) can chain thousands of
unrelated documents into one giant component and erase whole domains! Prevent
chain collapse with two hard rules:
1. Cap bucket degree (`max_bucket_size = 10,000`; buckets above cap represent
   ubiquitous boilerplate shingles and are dropped rather than emitting $O(k^2)$
   clique edges).
2. Run **star-graph or exact-Jaccard verification** on candidate pairs (`verify_jaccard = true`)
   and break clusters using **canonical leader selection** (highest quality
   classifier score, tie-broken deterministically by smallest `(crawl_epoch, doc_id)`).

## 3. Deterministic distributed Union-Find and memory budgets

For a `100 TB` raw crawl (`~50B` documents, `~20T` raw tokens), naive in-memory
Python sets blow past terabytes of RAM. A clean external-memory pipeline runs in
four bounded streaming passes:

1. **Pass 1 (Signature emission, embarrassingly parallel):** Each shard worker
   streams documents, computes `m = 112` MinHashes (`448 B/doc` transient), and
   emits `b = 14` `(band_id, band_hash: u64, doc_id: u64)` tuples (`16 B` each,
   `224 B/doc`, `~11 TB` total partitioned into `4,096` hash buckets on NVMe).
2. **Pass 2 (Bucket-local edge generation):** Sort each partition by
   `(band_hash, doc_id)`. Within each equal-hash run `[d_0, d_1, ..., d_{k-1}]`,
   emit strictly star edges `(d_0, d_1), ..., (d_0, d_{k-1})` (only `k - 1`
   edges instead of $\binom{k}{2}$, preserving identical connected components!).
3. **Pass 3 (Deterministic alternating pointer-jumping / Hash-to-Min):** Run
   external-memory `Hash-to-Min` connected components until zero edges change
   (typically `6`–`9` rounds). Because every component collapses to its exact
   minimum `doc_id` (or canonical `(neg_quality_rank, doc_id)` key), the
   surviving representative set is **100% independent of worker count,
   partitioning, or network arrival order**.
4. **Pass 4 (Materialize survivors):** Stream original shards against the
   sorted bitset/ID table of non-representative duplicates (`6.25 GB` bitset
   for `50B` docs!) and drop non-representatives in one sequential scan.

## 4. Semantic embedding deduplication (SemDeDup)

Lexical MinHash cannot detect an article rewritten by an SEO farm, a translated
Wikipedia mirror, or 500 synthetic variations of the same math problem.
**SemDeDup** removes semantic redundancy in embedding space:

1. **Embed & L2-normalize:** Encode each surviving post-MinHash document with a
   pinned lightweight dense encoder (`d = 384` or `768`, truncated/mean-pooled
   over first + middle + final 512-token chunks so long documents are faithfully
   represented), storing FP16/INT8 normalized vectors (`768 B/doc`).
2. **Spherical $K$-means partitioning:** Partition the $N$ embeddings into
   $K$ clusters ($K \approx 50{,}000$ for $1\text{B}$–$10\text{B}$ documents,
   average cluster size $N / K \approx 20\text{k}$–$200\text{k}$) using
   mini-batch spherical $K$-means with a pinned initialization seed and
   L2-renormalized centroids after every update.
3. **Intra-cluster cosine pruning:** Inside each cluster $C_k$ (which fits
   comfortably on a single GPU for exact FP16 GEMM $E_k E_k^\top$), sort
   documents by distance to centroid (or ascending quality rank). Compute upper-triangular
   pairwise cosines $S_{ij} = e_i^\top e_j$. Drop document $j$ if
   $\max_{i < j} S_{ij} \ge 1 - \epsilon$ (typically $\epsilon \in [0.08, 0.14]$,
   removing `15%–25%` additional semantic redundancy while improving downstream
   pretraining perplexity at fixed FLOPs by `~10%–15%` compute-equivalent!).
4. **Soft semantic density reweighting (D4 / SoftDeDup):** Instead of hard
   binary deletion at high $\epsilon$, assign each document a sampling weight
   $w_i \propto \left(\sum_j \exp(S_{ij} / \tau)\right)^{-\gamma}$ so dense
   over-represented topic clusters are down-weighted smoothly without discarding
   rare boundary examples.

## 5. Cross-dump incremental deduplication

Frontier corpora grow across years of Common Crawl dumps. Rather than
re-running global LSH from scratch when a new monthly dump arrives, freeze an
immutable **index of historical band hashes + cluster centroids** per release
epoch, deduplicate the incoming dump *against* the frozen historical index
first, and then deduplicate internally among the surviving fresh documents.
Record the exact parent-index SHA-256 chain in the shard manifest.

## 6. Worked hand example and Coax LSH kernel

Walk a tiny 2-band, 2-row ($b = 2, r = 2, m = 4$) MinHash over prime $p = 31$
on two 4-shingle documents sharing 3 shingles ($|A \cap B| = 3, |A \cup B| = 5$,
true Jaccard $J = 3 / 5 = 0.60$):

- Shingle IDs: $S(A) = \{2, 5, 9, 14\}$, $S(B) = \{2, 5, 9, 20\}$.
- Four hash functions $h_i(x) = (a_i x + b_i) \bmod 31$ with
  $(a, b) \in \{(3, 1), (7, 4), (11, 2), (5, 9)\}$:
  - $h_1$: $S(A) \mapsto \{7, 16, 28, 12\} \implies \min = 7$;
    $S(B) \mapsto \{7, 16, 28, 29\} \implies \min = 7$ (**match**).
  - $h_2$: $S(A) \mapsto \{18, 8, 5, 9\} \implies \min = 5$;
    $S(B) \mapsto \{18, 8, 5, 20\} \implies \min = 5$ (**match**).
  - $h_3$: $S(A) \mapsto \{24, 26, 8, 1\} \implies \min = 1$;
    $S(B) \mapsto \{24, 26, 8, 5\} \implies \min = 5$ (differ: $x = 14$ won in $A$).
  - $h_4$: $S(A) \mapsto \{19, 3, 23, 17\} \implies \min = 3$;
    $S(B) \mapsto \{19, 3, 23, 16\} \implies \min = 3$ (**match**).
- Signatures: $\text{sig}(A) = [7, 5 \mid 1, 3]$ and
  $\text{sig}(B) = [7, 5 \mid 5, 3]$.
  - **Band 0** (`[7, 5]` vs. `[7, 5]`): **collides!** Emits candidate edge $(A, B)$.
  - **Band 1** (`[1, 3]` vs. `[5, 3]`): misses.
  - Analytical candidate probability at $J = 0.6$:
    $1 - (1 - 0.6^2)^2 = 1 - 0.64^2 = 0.5904$. Exact Jaccard verification on the
    emitted pair $(A, B)$ then measures $3 / 5 = 0.60$ directly.

Fast branchless Mersenne-prime $p = 2^{61} - 1$ reduction in Coax avoids hardware
64-bit integer division completely:

```jai
MERSENNE_61 :: 2305843009213693951; // (1 << 61) - 1

// Exact (a * x + b) mod (2^61 - 1) using 128-bit shift-and-add folding.
uhash_m61 :: (a: u64, b: u64, x: u64) -> u64 {
    prod_lo, prod_hi := mul128(a, x);
    // Fold high bits: 2^61 == 1 (mod 2^61 - 1)
    lo := (prod_lo & MERSENNE_61) + ((prod_lo >> 61) | (prod_hi << 3));
    if lo >= MERSENNE_61 { lo -= MERSENNE_61; }
    lo += b;
    if lo >= MERSENNE_61 { lo -= MERSENNE_61; }
    return lo;
}

// Compute b band keys from shingle hashes in one streaming pass.
minhash_bands :: (shingles: []u64, a: []u64, b_off: []u64, bands: int, rows: int, out_bands: []u64) {
    m := bands * rows;
    mins: [256]u64;
    for i: 0..<m { mins[i] = 0xffff_ffff_ffff_ffff; }
    for s_idx: 0..<shingles.count {
        x := shingles[s_idx] & MERSENNE_61;
        for i: 0..<m {
            h := uhash_m61(a[i], b_off[i], x);
            if h < mins[i] { mins[i] = h; }
        }
    }
    for band: 0..<bands {
        // Mix r row minimums into one 64-bit band bucket key
        acc: u64 = 0x9e3779b97f4a7c15 ^ u64(band);
        for r: 0..<rows {
            v := mins[band * rows + r];
            acc ^= v + 0x9e3779b97f4a7c15 + (acc << 6) + (acc >> 2);
        }
        out_bands[band] = acc;
    }
}
```

### Storage and I/O budget for a `100 TB` (`50B`-document) crawl

| Stage | Bytes / doc | Total footprint (`50B` docs) | Peak RAM / worker | Bottleneck |
| :--- | :---: | :---: | :---: | :--- |
| Raw compressed WARC / Parquet | `~2,000 B` | `100 TB` | `2 GB` stream | Sequential NVMe/object read |
| Pass 1 (`14` band tuples `(u64, u64)`) | `224 B` | `11.2 TB` (`4,096` buckets) | `4 GB` write buffers | Hash-partitioned NVMe write |
| Pass 2 (bucket sort + star edges) | `~24 B` | `~1.2 TB` (`2.7 GB`/bucket) | `8 GB` radix sort | Embarrassingly parallel per bucket |
| Pass 3 (`Hash-to-Min` 8 rounds) | `16 B` | `800 GB` active edges | `16 GB` | Sequential shuffle I/O |
| Pass 4 (survivor bitset scan) | `1 bit` | **`6.25 GB` total!** | `6.25 GB` pinned | Pure sequential read/write |

## Acceptance checks and independent evidence

- **MinHash unbiasedness proof check:** Over 10,000 synthetic document pairs
  spanning $J \in [0.1, 0.99]$, empirical LSH collision frequency matches
  $1 - (1 - J^r)^b$ within `±0.015` across every bin.
- **Order-invariant distributed union-find:** Shuffling input shard order and
  running with `1`, `4`, and `16` workers produces bit-for-bit identical
  surviving document IDs and SHA-256 output digests.
- **Chain-collapse guard:** Injecting a synthetic 10,000-doc boilerplate
  bridge does not merge unrelated topic clusters when `max_bucket_size` and
  `verify_jaccard` are enabled (`< 0.1%` false merges).
- **SemDeDup paraphrase recall:** On a planted corpus containing 500
  paraphrased document pairs (zero 5-word shingle overlap, cosine $\ge 0.90$),
  MinHash leaves `100%` intact while SemDeDup removes `>= 95%` at $\epsilon = 0.10$
  with `< 0.5%` false drops on distinct same-topic documents.
