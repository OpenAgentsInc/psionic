# 297. Modern tokenizers, superwords and n-gram embeddings

> **Status: unimplemented — design draft.** This chapter extends
> [chapter 52](ch052-tokenizers-and-chat-templates.md) and
> [chapter 123](ch123-learn-a-tokenizer.md) across modern tokenization and
> input-representation design: byte-level BPE, Unigram LM / SentencePiece,
> WordPiece, vocabulary-size scaling, regex pre-tokenization and digit
> splitting, SuperBPE multi-word merging, tokenizer-free byte-latent patching
> (BLT / H-Net / MegaByte), hashed n-gram embeddings and Engram over-tokenized
> lookup tables, embedding tying vs. untying, BPE-dropout, UTF-8 byte fallback,
> agentic control-token schemas, cross-lingual fertility balancing, and
> vocabulary surgery / tokenizer transplantation. No new production tokenizer
> training run is qualified here.

[Chapter 123](ch123-learn-a-tokenizer.md) built a checked byte-level BPE trainer
pinned to nanochat's splitting regex. A tokenizer is not merely a text
compressor: it sets the effective context window per byte, determines how much
embedding-matrix compute and memory sit at the input and output layers, fixes
arithmetic and indentation fidelity, and governs cross-lingual fairness.

## 1. Subword algorithms: byte-level BPE, Unigram LM and WordPiece

Three subword training families dominate pretraining, each optimizing a
different objective:

1. **Byte-level BPE (BBPE):** Start from the 256 raw UTF-8 bytes and greedily
   merge the highest-frequency adjacent pair within pre-tokenized chunks until
   reaching vocabulary size $V$. Zero `<unk>` tokens, exact byte round-trip,
   deterministic merge rank order.
2. **Unigram LM (SentencePiece):** Start from a large seed vocabulary (e.g.
   `1M` frequent substrings) and iteratively prune the lowest-impact tokens by
   maximizing corpus log-likelihood under a unigram language model via EM and
   Viterbi decoding:

   $$\mathcal{L}(V) = \sum_{x \in \mathcal{D}} \log \sum_{s \in \mathcal{S}(x; V)} \prod_{t \in s} P(t)$$

   Because decoding searches over multiple segmentations rather than greedy
   left-to-right merges, Unigram LM naturally supports probabilistic
   **subword regularization** (sampling alternate segmentations during
   training) and often achieves better morphological alignment on agglutinative
   languages.
3. **WordPiece:** Greedy merging like BPE, but scores candidate pairs $(a, b)$
   by pointwise mutual information proxy
   $\text{count}(ab) / (\text{count}(a) \cdot \text{count}(b))$ rather than
   raw pair frequency, favoring cohesive rare compounds over frequent
   stop-word pairings.

**BPE-dropout** brings Unigram-style robustness to BPE by randomly dropping
each merge rule with probability $p \in [0.05, 0.15]$ during training, forcing
the model to handle multiple segmentations of the same word and improving
spelling, character manipulation, and out-of-vocabulary generalization.

## 2. Pre-tokenization regexes, digit splitting and UTF-8 byte fallback

Before merges run, the pre-tokenizer splits raw text into atomic pieces that
merges may never cross:

- **Whitespace & code indentation:** Preserve runs of spaces (`2`, `4`, `8`
  spaces) as dedicated code-indentation tokens without swallowing leading
  newlines or merging trailing spaces across punctuation, avoiding the classic
  indentation-drift bug in Python and YAML generation.
- **Digit splitting (`1`-digit vs. `3`-digit):** Grouping digits into arbitrary
  1-to-3-digit chunks (`1234` → `123` + `4` vs. `12` + `34`) breaks positional
  place-value alignment during multi-digit arithmetic. Splitting digits into
  **single digits** (`[0-9]`) slightly increases numeric token count (~1.5–2x
  on tables) while substantially improving exact arithmetic, carry propagation,
  and date/version manipulation.
- **UTF-8 byte fallback:** Guarantee lossless byte round-trip for every
  possible byte sequence `0x00..0xFF` (including malformed UTF-8 in raw logs
  and binary-adjacent source files) without Unicode NFKC/NFC normalization that
  silently mutates math symbols or accented identifiers.

## 3. Vocabulary size scaling and cross-lingual fertility

Increasing vocabulary size $V$ (e.g. from `32,768` to `128,000` or `256,000`)
reduces sequence length $T$ (fewer tokens per megabyte of text, lowering
attention FLOPs and decode latency) at the cost of larger input embedding
tables ($V \cdot d$) and larger output unembedding / cross-entropy matmuls
($2 B T V d$ FLOPs per step). Empirically, optimal $V^*(C)$ scales as a power
law with compute budget $C$ ([chapter 285](ch285-scaling-laws-isoflop-and-compute-allocation.md)):
small models (`< 1B`) pay too high a parameter tax above `V = 50k`, whereas
frontier models (`>= 30B` active or large MoE) benefit from `V = 128k–256k`.

**Cross-lingual fertility** measures average tokens per word (or tokens per
UTF-8 byte, normalized by script entropy) across languages. Training BPE on raw
English-heavy web proportions causes non-Latin scripts (Arabic, Hindi, Korean,
CJK) to suffer `3x–8x` higher fertility, shrinking their effective context
window and slowing inference proportionally. Enforce balanced multilingual
sampling during tokenizer training (temperature $\tau \approx 1.5$–$2.0$) and
verify per-language bytes-per-token parity gates before freezing the vocabulary.

## 4. SuperBPE: multi-word superword merging

Standard BPE forbids merges across whitespace, capping compression at single
words. **SuperBPE** splits BPE training into two stages:

1. **Stage 1 (Subword stage, `0..V_1`):** Run standard pre-tokenized BPE up to
   an intermediate cutoff $V_1$ (e.g. `80%` of target $V$), building a clean
   subword and punctuation backbone.
2. **Stage 2 (Superword stage, `V_1..V`):** Lift the whitespace pre-tokenization
   boundary and continue BPE merges across spaces so high-frequency idioms,
   multi-word phrases (`"in order to"`, `"return None\n"`), and common API
   idioms become single tokens.

SuperBPE reduces token count by **20–35%** at fixed vocabulary size $V$,
translating directly into lower training FLOPs per byte and faster autoregressive
decoding, while keeping Stage 1 subwords intact so compositional generalization
on rare phrases does not collapse.

## 5. Tokenizer-free byte-latent dynamic patching (BLT / H-Net / MegaByte)

Fixed static vocabularies suffer from tokenization boundary fragility, spelling
blindness, and fixed compute per byte regardless of local predictability.
**Byte-latent / dynamic-patching** architectures replace static BPE with a
three-stage hierarchy:

1. **Local byte encoder:** Lightweight causal convolution or small Transformer
   operating directly on raw UTF-8 bytes $b_1, \dots, b_L$.
2. **Dynamic entropy-based patcher (BLT / H-Net):** Group contiguous bytes into
   variable-length patches by placing a patch boundary whenever a lightweight
   byte-level entropy model predicts next-byte entropy $H(b_t \mid b_{<t}) > \tau_H$
   (or via learned differentiable boundary routing in H-Net). Predictable spans
   (common words, whitespace, boilerplate) collapse into long patches; dense
   high-entropy spans (numbers, rare names, syntax transitions) receive shorter
   patches and proportionally more trunk FLOPs.
3. **Latent Transformer trunk + local byte decoder:** Run the main heavy
   backbone on patch latents (matching or beating BPE sequence lengths), then
   cross-attend back to byte positions in a lightweight byte decoder to emit
   raw next-byte logits.

## 6. Hashed n-gram embeddings and over-tokenized lookup tables (Engram)

Even with a large subword vocabulary $V$, a Transformer spends early MLP layers
memorizing static local lexical associations (entity names, idioms, technical
bigrams/trigrams). **Hashed $n$-gram embeddings** (as in Over-Tokenized
Transformers and DeepSeek's Engram conditional memory; compare
[chapter 94](ch094-memory-by-lookup.md)) decouple static $O(1)$ lexical lookup
capacity from active per-token FLOPs:

```jai
NgramTableConfig :: struct {
    max_order:      u8;    // e.g. 2 (bigrams) and 3 (trigrams)
    num_heads:      u8;    // K independent hash heads per order to cut collisions
    table_size:     u64;   // prime bucket count P (e.g. 1_000_003 .. 67_108_859)
    embed_dim:      u16;   // low-rank lookup width d_ng projected into d_model
    target_layers:  u64;   // bitmask of early/mid layers receiving gated injection
    vocab_size:     u32;
}
```

For token position $t$ and $n$-gram window $g_{t,n} = (x_{t-n+1}, \dots, x_t)$:

1. **Canonical compression & multi-head hashing:** Optionally normalize token
   IDs (case/NFKC collapse for lexical equivalence) and compute $K$ independent
   polynomial/xxHash bucket indices $h_{n,k}(g_{t,n}) \bmod P$ for $n \in \{2, 3\}$.
2. **Sparse table lookup & context-aware gating:** Gather embedding rows
   $e_{t,n,k} \in \mathbb{R}^{d_{\text{ng}}}$, concatenate across $(n, k)$,
   project to $d_{\text{model}}$, and modulate with a **context-dependent gate**
   driven by the current hidden state $h_t$:

   $$g_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^\top \text{RMSNorm}(W_K e_t)}{\sqrt{d}}\right), \qquad h_t' = h_t + \text{Conv1D}(g_t \odot W_V e_t)$$

   The gate suppresses hash collisions dynamically whenever the retrieved
   $n$-gram vector disagrees with the surrounding context.
3. **Training & systems properties:** Because table rows are sparse, gradients
   update only touched buckets (`O(B T K)` memory traffic, zero extra dense
   GEMM FLOPs); during training and serving, the massive table can even live in
   pinned host DRAM with asynchronous prefetch pipelined two layers ahead of
   the injection layer.

## 7. Embedding tying, control tokens and vocabulary surgery

- **Embedding tying vs. untying:** Sharing the input embedding $E \in \mathbb{R}^{V \times d}$
  and output LM head $W_{\text{out}}$ saves $V \cdot d$ parameters (crucial for
  small models `< 1B`, where embeddings are 15–30% of parameters). At larger
  scales (`>= 3B`), **untying** consistently improves validation loss because
  input representations benefit from syntactic/semantic clustering while output
  unembeddings must separate competing next-token hypotheses sharply.
- **Agentic & tool control-token schemas:** Reserve a contiguous block of
  special IDs (e.g. `256`–`1,024` slots, padded so $V$ is a multiple of `128`
  for Tensor Core alignment) for chat roles, `<think>`/`</think>` reasoning
  spans, `<tool_call>`/`<tool_response>`, `<fim_prefix>`/`<fim_suffix>`/`<fim_middle>`,
  and multimodal image/audio delimiters. Never overload ordinary text strings
  as control delimiters.
- **Vocabulary surgery & tokenizer transplantation:** When upgrading a pretrained
  checkpoint to a new tokenizer (e.g. adding domain/code tokens or migrating
  from 32k to 128k), preserve exact weights for unchanged tokens and initialize
  each newly added token $w$ as either the **mean of its old subword
  embeddings** (both input $E$ and output $W_{\text{out}}$) or via **FOCUS /
  fastText-anchored convex combinations** of overlapping anchor tokens, then
  run a brief warm-start phase freezing or down-scaling trunk LR while the new
  embedding rows settle.

## Acceptance checks and independent evidence

- **Lossless byte round-trip:** Every tokenizer profile (`BBPE`, `Unigram`,
  `SuperBPE`) round-trips 100% of a pinned UTF-8 + malformed-byte + code +
  math corpus with zero `<unk>` emissions and deterministic token IDs.
- **SuperBPE & fertility verification:** On the pinned multilingual + code
  eval corpus, SuperBPE cuts total token count by $\ge 15\%$ relative to
  single-stage BPE at identical $V$, and worst-script bytes-per-token stays
  within `1.8x` of English.
- **Hashed n-gram embedding parity:** Reference CPU binary64 forward and
  backward gradients for `NgramTableConfig` (including multi-head hash
  collisions, RMSNorm gating, and causal `Conv1D`) match finite differences
  within `1e-6`, with zero cross-example leakage across packed document
  boundaries.
- **Vocabulary surgery continuity:** Transplanting 2,048 new domain tokens into
  a small pretrained checkpoint using subword-mean initialization starts within
  `+0.15` nats of pre-surgery validation loss and surpasses the baseline within
  500 warm-start steps.
