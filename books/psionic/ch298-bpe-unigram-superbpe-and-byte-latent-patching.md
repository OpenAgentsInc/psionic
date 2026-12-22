# 298. BPE, Unigram LM, SuperBPE and byte-latent dynamic patching

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 123](ch123-learn-a-tokenizer.md) and
> [chapter 287](ch287-modern-tokenizers-superwords-and-ngram-embeddings.md)
> into linear-time priority-queue BPE training, SentencePiece Unigram EM and
> Viterbi pruning, BPE-dropout, regex/digit pre-tokenization contracts,
> vocabulary-size compute scaling (`32k→256k`), SuperBPE two-stage superword
> merging, BLT/H-Net entropy-driven byte-latent patching, cross-lingual
> fertility parity, and FOCUS/subword-mean vocabulary surgery. No live
> trillion-token tokenizer campaign is qualified here.

In [chapter 123](ch123-learn-a-tokenizer.md), bounded BPE runs cleanly in Coax
on small fixtures. Scaling tokenizer construction to 100 GB–1 TB training
samples and `V = 128k–256k` vocabularies — or replacing fixed vocabularies
altogether with SuperBPE or byte-latent patching — requires exact algorithms,
tight data structures, and quantitative trade-offs against total model FLOPs.

## 1. Linear-time BPE training with inverted pair indices and max-heaps

Naive BPE recounts every adjacent pair across the entire corpus after each
merge, taking $O(V \cdot N)$ time — unworkable for $V = 256{,}000$. Production
BPE training runs in near-$O(N + U \log U)$ time over unique pre-tokenized word
types $w \in \mathcal{U}$ with corpus multiplicities $c(w)$:

1. **Pre-tokenize & deduplicate pieces:** Stream the training sample through
   the pinned regex splitter and aggregate exact `(piece_bytes -> count)` hash
   maps (`~50M` unique pieces instead of `50B` raw occurrences).
2. **Doubly-linked symbol arrays + inverted pair index:** Represent each unique
   piece as a doubly-linked array of symbol IDs. Maintain a global hash map
   `pair_count[(a, b)]` weighted by $c(w)$, an inverted list
   `pair_positions[(a, b)] -> {word_id}`, and a lazy max-heap keyed by
   `(count, -a, -b)` for deterministic tie-breaking.
3. **Incremental merge update:** Pop the top valid pair $(a, b) \to z$. Touch
   *only* words in `pair_positions[(a, b)]`: replace every disjoint left-to-right
   occurrence `(a, b)` with `z`, decrement counts for broken neighbors `(prev, a)`
   and `(b, next)`, increment counts for new neighbors `(prev, z)` and `(z, next)`,
   and push updated pairs onto the lazy heap.

## 2. Unigram LM (SentencePiece) EM and Viterbi lattice pruning

Unlike greedy bottom-up BPE, **Unigram LM** optimizes global corpus likelihood
top-down:

1. **Seed vocabulary:** Extract all 256 raw bytes plus the top `1M`–`2M`
   frequent substrings (via suffix array / enhanced suffix tree) respecting
   pre-tokenization boundaries.
2. **E-step (Forward-Backward over segmentation lattice):** For each unique
   piece $w$ with current unigram probabilities $\theta_t$, compute expected
   token usage counts $E[n(t)]$ across all valid segmentations $\mathcal{S}(w)$
   using log-sum-exp forward $\alpha_i$ and backward $\beta_i$ passes.
3. **M-step (Digamma variational update):** Update token weights via
   $\log \theta_t \leftarrow \psi(E[n(t)]) - \psi(\sum_j E[n(j)])$ (Dirichlet
   prior smoothing that naturally zeroes redundant subwords).
4. **Prune step:** Compute exact Viterbi segmentation loss increase
   $\Delta \mathcal{L}(t)$ if token $t$ were removed (approximated by replacing
   $t$ with its second-best sub-segmentation). Drop the bottom `20%` lowest-loss
   non-byte tokens per round until $|V|$ hits the target vocabulary size.

**Subword regularization & BPE-dropout:** During training, Unigram samples
segmentations from the $n$-best Viterbi lattice with temperature $\alpha$
(`P(s) ∝ P(s)^α`), while BPE-dropout randomly skips each merge rule with
probability $p \in [0.05, 0.15]$. Both improve robustness on typos, character
counting, and out-of-distribution morphological stems at zero inference cost.

## 3. Vocabulary size scaling (`32k → 256k`) and FLOP accounting

Raising vocabulary size $V$ changes three coupled quantities:
1. **Compression ratio $\rho(V)$ (UTF-8 bytes per token):** Empirically scales
   logarithmically with $V$, $\rho(V) \approx \rho_0 + \kappa \ln(V / V_0)$
   (e.g. `3.7` B/tok at `32k` → `4.3` B/tok at `128k` → `4.6` B/tok at `256k`
   on English + code). Higher $\rho(V)$ reduces sequence length $T = B_{\text{utf8}} / \rho(V)$
   for the exact same document!
2. **Unembedding & embedding parameter/FLOP cost:** Every token executes an
   output logit matmul costing $6 V d$ FLOPs (fwd + bwd) and holds $2 V d$
   untied parameters. For small models ($N_{\text{non-emb}} = 100\text{M}$,
   $d = 768$), $V = 256\text{k}$ adds `393M` embedding parameters (`4x` the
   trunk!) — catastrophically wasteful. For large models ($N = 70\text{B}$,
   $d = 8{,}192$), $2 V d = 4.2\text{B}$ (`6%` of params) while cutting decode
   steps and KV cache by `~20%`!
3. **Compute-optimal $V^*(C)$ rule:** Balance marginal compression gain against
   embedding FLOPs (detailed in [chapter 292](ch292-scaling-laws-isoflop-and-compute-allocation.md)
   and [chapter 306](ch306-isoflop-parabolas-overtraining-and-moe-scaling-laws.md)):
   `V ≈ 32k–50k` for `< 1B` dense, `V ≈ 64k–128k` for `1B–30B`, and
   `V ≈ 128k–256k` for frontier `>= 30B` / large MoE models (always padded to a
   multiple of `128` for Tensor Core alignment).

## 4. Regex pre-tokenization, single-digit alignment and SuperBPE

- **Single-digit vs. 3-digit splitting:** Splitting `[0-9]` individually forces
  every decimal digit to occupy a consistent single token, eliminating the
  left-vs-right digit-grouping asymmetry (`1000` vs `999`) that breaks multi-digit
  addition/multiplication in BPE models. Combine with **explicit code-indentation
  tokens** (`2`, `4`, `8`, `12`, `16` spaces) and **contraction/punctuation
  isolation** while forbidding Unicode NFKC/NFC normalization so exact bytes
  round-trip.
- **SuperBPE (Two-Stage Superword Merging):**
  1. Run standard regex-constrained BPE from `256` up to transition point $V_1$
     (e.g. `V_1 = 160,000` out of `V = 200,000`, `80%` subword budget).
  2. Freeze those `V_1` merges, **remove the whitespace-splitting regex rule**,
     and run `V - V_1` additional BPE merges across word boundaries (capping
     maximum token byte length at e.g. `32` bytes and forbidding merges across
     newlines `\n` or code brackets so syntax structure stays clean).
  3. **Result:** `20%–35%` fewer tokens per byte than standard BPE at identical
     $V$, directly reducing attention FLOPs ($O(T^2)$) and wall-clock decode
     latency! *(Must be evaluated strictly in **bits-per-byte**, never raw
     per-token cross-entropy, because longer tokens naturally carry more bits
     per token!)*

## 5. Byte-Latent Transformers (BLT) and H-Net dynamic patching

Static tokenizers allocate equal trunk compute to `"the"` and `"x86_64_movzx"`.
**BLT (Byte-Latent Transformer)** and **H-Net** operate directly on raw UTF-8
bytes with **dynamic, information-adaptive patch boundaries**:

```jai
BytePatchBoundarySpec :: struct {
    entropy_threshold:   f32;   // global H(b_t | b_<t) > tau_g starts new patch
    entropy_delta:       f32;   // OR local jump H_t - H_{t-1} > tau_d starts patch
    max_patch_bytes:     u8;    // hard ceiling (e.g. 16 bytes) for static batching
    min_patch_bytes:     u8;    // >= 1
    local_encoder_layers: u8;   // e.g. 1-2 lightweight byte Transformer layers
    local_decoder_layers: u8;   // e.g. 4-9 lightweight byte cross-attn layers
}
```

1. **Entropy model patching (BLT):** A tiny 100M byte-level autoregressive
   entropy model computes next-byte entropy $H(b_t \mid b_{<t})$ in a fast
   preprocessing pass. Start a new patch whenever $H_t > \tau_g$ or
   $H_t - H_{t-1} > \tau_d$ (or length hits `max_patch_bytes`). Easy predictable
   bytes coalesce into 6–10 byte patches; surprising transitions get 1–2 byte
   patches.
2. **Differentiable dynamic chunking (H-Net):** Replaces the external entropy
   model with an end-to-end learned routing gate $p_t = \sigma(q_t^\top k_{t-1})$
   using straight-through smoothing and a target-compression ratio loss so the
   model learns optimal hierarchical boundaries (bytes → morphemes → phrases)
   jointly with language modeling loss!
3. **Cross-attention pooling & unpooling:** The local byte encoder uses hash
   $n$-gram byte embeddings ([chapter 299](ch299-hashed-ngram-embeddings-and-engram-conditional-memory.md))
   plus cross-attention to compress each byte patch into one latent vector for
   the heavy global Transformer trunk, then the local byte decoder cross-attends
   back from trunk latents to predict raw next bytes.

## 6. Cross-lingual fertility parity and vocabulary surgery

- **Fertility auditing:** Before freezing a tokenizer, measure per-language
  tokens-per-word and bytes-per-token across a 20-language parallel corpus
  (FLORES-200). Require worst-script relative fertility $\le 1.8\times$ English
  by adjusting tokenizer training corpus temperatures $\tau \in [1.5, 2.5]$.
- **Vocabulary surgery / transplantation (FOCUS):** To migrate an already-pretrained
  checkpoint to a new vocabulary $V_{\text{new}}$:
  1. Copy exact input/output embedding rows for all overlapping tokens
     $V_{\text{old}} \cap V_{\text{new}}$.
  2. For each new token $w \in V_{\text{new}} \setminus V_{\text{old}}$,
     compute sparse convex weights $\alpha_{w, u} \ge 0$ ($\sum_u \alpha_{w,u} = 1$)
     over its top-$k$ nearest overlapping anchor tokens $u$ in auxiliary
     fastText/subword space (or simple mean over its old BPE decomposition
     $w \to (u_1, \dots, u_m)$) and initialize
     $E_{\text{new}}[w] = \sum_u \alpha_{w,u} E_{\text{old}}[u]$ (and similarly
     for $W_{\text{out}}$).
  3. Warm-start embeddings for `1B–5B` tokens (freezing or `0.1x`-scaling trunk
     LR for the first `200` steps) before full continued pretraining.

## 7. Worked vocabulary-FLOP trade-off and doubly-linked BPE merge engine

**Quantitative trade-off across $V \in \{32\text{k}, 128\text{k}, 256\text{k}\}$ at fixed raw byte budget (`1 TB` = $10^{12}$ UTF-8 bytes):**

| Model Scale | $V$ | Bytes/tok $\rho(V)$ | Tokens $D$ (`1 TB`) | Trunk $6 N_{\text{tr}} D$ | Head+Emb $6 V d D$ | Total Train PFLOPs | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Small (`150M`, $d=768$)** | `32k` | `3.70` | `270B` | `243` | `40` | **`283`** | **Optimal** (`256k` wastes `2.0x` FLOPs on head!) |
| **Small (`150M`, $d=768$)** | `256k` | `4.60` | `217B` | `195` | **`256`** | `451` | Head larger than trunk — over-parameterized |
| **Medium (`8B`, $d=4096$)** | `128k` | `4.30` | `233B` | `11,184` | `733` | **`11,917`** | **Sweet spot** (`14%` fewer decode steps vs `32k`) |
| **Frontier (`70B`, $d=8192$)** | `32k` | `3.70` | `270B` | `113,400` | `433` | `113,833` | Leaves `20%` sequence-compression speedup on table |
| **Frontier (`70B`, $d=8192$)** | `256k` | `4.60` | `217B` | **`91,140`** | `2,786` | **`93,926`** | **Saves `17.5%` total training FLOPs + `20%` decode latency!** |

Notice the striking result on the `70B` row: raising $V$ from `32k` to `256k`
adds `2.35 PFLOPs` of output-head compute while **saving `22.26 PFLOPs` of
trunk compute** because `1 TB` of text compresses from `270B` tokens down to
`217B` tokens!

**Core doubly-linked in-place BPE merge update in Coax:**

```jai
WordNode :: struct {
    sym:  u32;
    prev: i32;   // -1 at start of word
    next: i32;   // -1 at end of word
}

// Merge all left-to-right disjoint occurrences of (left_id, right_id) -> new_id
// inside one unique word of multiplicity word_freq, emitting pair-count deltas.
merge_word_nodes :: (
    nodes: []WordNode,
    word_freq: i64,
    left_id: u32,
    right_id: u32,
    new_id: u32,
    on_delta: (a: u32, b: u32, delta: i64) -> void
) {
    cur: i32 = 0;
    while cur >= 0 {
        nxt := nodes[cur].next;
        if nxt >= 0 && nodes[cur].sym == left_id && nodes[nxt].sym == right_id {
            prv := nodes[cur].prev;
            nnx := nodes[nxt].next;
            if prv >= 0 {
                on_delta(nodes[prv].sym, left_id, -word_freq);
                on_delta(nodes[prv].sym, new_id,  +word_freq);
            }
            if nnx >= 0 {
                on_delta(right_id, nodes[nnx].sym, -word_freq);
                on_delta(new_id,   nodes[nnx].sym, +word_freq);
            }
            // Splice cur + nxt -> cur holding new_id
            nodes[cur].sym  = new_id;
            nodes[cur].next = nnx;
            if nnx >= 0 { nodes[nnx].prev = cur; }
            nodes[nxt].prev = -1;
            nodes[nxt].next = -1;
            cur = nnx; // advance past merged pair (disjoint left-to-right rule!)
        } else {
            cur = nxt;
        }
    }
}
```

## Acceptance checks and independent evidence

- **Linear-time BPE bit-parity:** Priority-queue BPE matches a naive $O(V N)$
  reference implementation merge-for-merge (identical merge table and counts)
  on a 10 MB multilingual/code fixture while running `>= 50x` faster.
- **SuperBPE & Unigram BPB validation:** Comparing `32k` BPE, `32k` Unigram,
  and `32k` SuperBPE on identical token budgets shows SuperBPE reduces sequence
  length by `>= 15%` while matching or improving held-out **BPB**.
- **BLT entropy patcher monotonicity & speed:** Raising $\tau_g$ monotonically
  increases mean patch byte length while respecting `[min_patch_bytes, max_patch_bytes]`;
  byte-level cross-attention round-trips arbitrary binary/UTF-8 bytes with zero
  `<unk>` failure.
- **FOCUS surgery loss continuity:** Transplanting `4,096` new code/math tokens
  starts within `+0.15` nats of pre-surgery loss vs. `> +3.5` nats for random
  embedding initialization.
