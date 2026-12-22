# 321. Qwen4-35B-A3B: 4-stream Hyper-Connections, zero-VRAM PLE, QSA sparse attention and 5-subsystem rollback

> **Status: unimplemented — design draft.**

## 1. Motivation: When Hybrid Architecture Meets Local and Cloud Memory Ceilings

Early hybrid sequence models ([Chapter 11](ch011-a-hybrid-sequence-model.md), [Chapter 14](ch014-execute-elephant.md), and [Chapter 275](ch275-olmicro-architecture-and-pinning.md)) interleaved Gated DeltaNet recurrent mixers with dense grouped-query attention. Modern frontier open-weight hybrids—exemplified by `Qwen4-35B-A3B` (`qwen4exp`, `56.8B` total parameters across trunk, conditional memory, speculative head, and vision)—push every axis simultaneously:

1. **4-Stream Low-Rank Gated Hyper-Connections (`hc_count = 4`)** replacing the single residual vector with an `8,192`-wide multi-stream state mixed before and after every sub-block ([Chapter 93](ch093-many-residual-streams.md), [Chapter 302](ch302-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md)).
2. **A `20.48B`-Parameter Layer-1 Per-Layer Embedding (`PLE`) Table** (`[128, 160,003,584]`, `40.96 GB` in BF16 or `11.52–14.08 GB` quantized), which blows past `16–24 GB` consumer GPUs and `32 GB` Macs if uploaded naively to device memory.
3. **`3:1` Gated DeltaNet + QSA Lightning-Indexed Sparse Attention (`1,048,576` context)**, bounding attention KV reads to `<= 2,051` selected tokens even at `1M` sequence length.
4. **256-Expert Top-8 + Sigmoid Shared SwiGLU MoE** paired with a **`blk.40` NextN Multi-Token Prediction (`MTP`)** speculative block and an **in-decoder Tier-1/2/3 loop-recovery harness**.

In Psionic, the `#authority` specifications and multi-backend kernels in [`psionic/lib/qwen4/`](../../psionic/lib/qwen4/) (detailed in [`psionic/docs/targets/qwen4.md`](../../psionic/docs/targets/qwen4.md)) demonstrate why a ground-up engine beats retrofitting a KV-only Transformer server: generic KV-cache managers cannot snapshot or roll back 30 recurrent DeltaNet matrices, `blk.1` dilated convolutions, QSA `kpool` rings, and MTP states atomically.

---

## 2. Exact Subsystem Mathematics and Worked Byte Accounting

### 2.1 Four-Stream Low-Rank Gated Hyper-Connections (`hc.coax`)

Let $X^{(\ell)} \in \mathbb{R}^{4 \times d}$ ($d = 2048$, flattened width $4d = 8192$) denote the 4-stream residual state entering sub-block $\ell \in \{0, \dots, 79\}$ (40 layers $\times$ 2 sub-blocks: sequence mixer then MoE). Instead of dense $4 \times 4$ matrices alone, `qwen4exp` computes data-dependent low-rank mixing weights via rank $r_{\text{hc}} = 256$:

1. **Per-stream RMSNorm:** $\hat{X}_s = \text{RMSNorm}_s(X_s) \in \mathbb{R}^d$ for stream $s \in \{0, 1, 2, 3\}$.
2. **Low-rank dynamic coefficients:** Project flattened $\hat{X} \in \mathbb{R}^{4d}$ through $W_{\text{down}} \in \mathbb{R}^{256 \times 4d}$ to obtain $u \in \mathbb{R}^{256}$, producing dynamic pre-mix weights $\alpha \in \mathbb{R}^4$ ( collapsing the 4 streams into the sub-block input $h_{\text{in}} = \sum_{s=0}^3 \alpha_s \hat{X}_s \in \mathbb{R}^d$) and post-injection sigmoid gates $\beta \in (0, 1)^4$:
   $$X_s^{(\ell+1)} = \sum_{j=0}^3 H_{s,j} X_j^{(\ell)} + 2\sigma(\beta_s) \cdot y_{\text{sub}}(h_{\text{in}})$$
3. **Fused 0-ULP GPU reduction:** Rather than materializing $4d$ intermediate normed buffers in HBM, a single 512-thread cooperative kernel (`q4_hc_combine_norm_gate`) computes per-stream sum-of-squares in FP32 warp shuffles, applies dynamic stream weights, and writes $h_{\text{in}}$ in one pass.

### 2.2 Zero-VRAM Host-`mmap` Layer-1 PLE Conditional Memory (`ple.coax`)

At `blk.1`, token history is mapped to `3`-gram rolling hashes across `16` lookup heads (`8` heads per $n$-gram order, embedding dim `128` per row across `160,003,584` rows; compare [Chapter 94](ch094-memory-by-lookup.md) and [Chapter 297](ch297-hashed-ngram-embeddings-and-engram-conditional-memory.md)):

- **Signed-square-root stabilization:** Raw gathered features $e_t \in \mathbb{R}^{2048}$ pass through elementwise signed square-root compression $\psi(z) = \text{sign}(z)\sqrt{|z| + \epsilon}$ before a `4`-tap, `3`-dilated causal `conv1d` (effective receptive window $1 + 3 \times (4 - 1) = 10$ tokens).
- **Multimodal pad hygiene:** Image/video tokens (`<|image_pad|> = 248056`) substitute a deterministic neutral hash stand-in so 2D vision patches never pollute surrounding text $3$-gram windows.
- **Zero GPU VRAM residency (`0 MB` HBM):** Because `16` hash rows at `d_{\text{ple}} = 128` touch only $16 \times 128 = 2,048$ elements ($\le 4\text{ KiB}$) per token, keeping `per_layer_token_embd.weight` host-`mmap`'d (`0 B` GPU VRAM on Metal unified memory via zero-copy host pointers, and async pinned HtoD gather on CUDA/PCIe) saves **`11.52–40.96 GB` of accelerator memory** with negligible latency!

**Worked VRAM Budget (`Qwen4-35B-A3B` `UD-IQ2_XS` on a 16 GiB RTX 4080 at `32K` Context):**
- Trunk (`35.05B` at ~`2.75` bpw mixed `IQ2_XS`/`Q4_K`/`Q8_0`): `12.05 GiB`
- `blk.40` NextN MTP draft block (`Q4_K_M`): `0.54 GiB`
- `10` QSA KV caches (`32,768` tokens $\times$ `2` KV heads $\times$ `256` dim $\times$ `2` K/V): `0.64 GiB` (in Q8 KV) + `kpool` summaries (`0.04 GiB`)
- `30` Gated DeltaNet FP32 recurrent states (`30` $\times$ `32` heads $\times$ `128` $\times$ `128` $\times$ `4` B): **`60.0 MiB`** (constant in sequence length!)
- `blk.1` `20.48B` PLE table in GPU VRAM: **`0.00 GiB`** (host-`mmap`)
- Scratch + CUDA graph workspaces: `1.41 GiB` → **Total = `14.70 GiB`**, fitting comfortably inside a `16 GiB` card!

### 2.3 QSA 4-Token `kpool` Lightning Sparse Attention (`qsa.coax`)

Every fourth layer (`i % 4 == 3`, 10 layers total) runs grouped-query attention (`16` Q heads interleaved `[q | gate]` with sigmoid output gating, `2` KV heads, `head_dim = 256`, per-head QK-RMSNorm, and `64`-dim 3D `IMRoPE` sections `[11, 11, 10]` at $\theta = 10^7$):

- **4-token `kpool` indexer:** A lightweight `4`-head MQA lightning indexer pools consecutive `4`-token key blocks and selects the top $B_{\text{top}}$ blocks capping total attended KV positions at **`top_k = 2,048`** (`<= 2,051` exact positions including the unaligned local tail).
- **Exact dense equivalence below `2,048`:** When `seq_len <= 2048`, `qsa` attends to `100%` of causal positions—matching dense causal GQA bit for bit—while bounding `1M`-token decode bandwidth to $2,051 / 1,048,576 \approx 0.196\%$ of full KV scan cost!
- **Valid-column compaction under MTP tree verify:** When speculative draft tokens sit after `-1` (`0xffffffff`) masked padding holes, `q4_qsa_compact_valid_columns` compacts all causal-visible column indices into `0..<valid_cnt` and zero-fills `[valid_cnt..<col_span]` so GPU Flash tiles never dereference negative KV offsets.

---

## 3. Atomic 5-Subsystem Snapshot, MTP Rollback, and Tier-1/2/3 Harness Control

In standard dense Transformers, prefix caching and speculative rejection require rewinding a single integer cursor `kv_len = accepted_pos`. On `qwen4exp`, rewinding `kv_len` alone **corrupts the model** because rejected draft tokens have already mutated recurrent and convolutional states!

```jai
// Illustrative 5-subsystem atomic state boundary (modeled on psionic/lib/qwen4/)
Qwen4StateSnapshot :: struct {
    seq_pos: int;
    // 1. 30 Gated DeltaNet recurrent FP32 matrices [30, 32, 128, 128] + 4-tap conv1d rings
    gdn_ssm_bytes: int;
    gdn_conv_bytes: int;
    // 2. 10 QSA KV caches + 4-token kpool lightning-indexer rings
    qsa_kv_pos: int;
    qsa_kpool_pos: int;
    // 3. Layer-1 PLE 4-tap 3-dilated causal conv1d ring (last 9 post-sqrt vectors)
    ple_conv_ring_pos: int;
    // 4. blk.40 NextN MTP KV cache + carry hidden vector h_nextn [2048]
    mtp_kv_pos: int;
    has_h_nextn: bool;
    // 5. Last verified top-64 logit summary & RNG/harness state
    logits_digest: u64;
}
```

### The In-Decoder Loop-Recovery Harness (`decoder-harness.coax`)

Reasoning models under quantized local inference occasionally enter degenerate `<think>` repetition spirals. Rather than running a second classifier model, Psionic's `#authority` `decoder-harness.coax` operates at **zero extra forward passes**:

1. **Strictly passive `OFF` default:** When `decoder_harness == "off"`, all parameters pass through untouched with 0-ULP stock parity.
2. **Tier-1 zero-sync logit shaping:** Reads `(margin_12, entropy, p_close)` directly from the already-computed `topk64` buffer + `logits[</think>]`, capping runaway unfenced `<think>` indentation (`>= 24` spaces, automatically disabled inside fenced code blocks) and suspending `</think>` close bias whenever XML `<tool_call>` emission is active.
3. **Tier-2 cycle & stagnation detection + Tier-3 5-subsystem rollback:** Detects exact verbatim token cycles (period `4..48`, `3×` consecutive via 64-bit rolling hash + exact slice check) or 24-gram novelty collapse (`<= 0.38`). Upon trigger inside `<think>`, Tier 3 restores the latest `Qwen4StateSnapshot` across **all 5 subsystems** from host RAM (`0 B` extra GPU VRAM), registers the offending continuation tokens under a 64-step decaying `-2.0 → 0.0` penalty, and injects a concise recovery cue.

---

## 4. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone CPU teaching slice in `psionic/examples/` verifying:
1. Hand-derived 4-stream low-rank Hyper-Connection pre/post mixing against a plain scalar reference.
2. Bit-exact `3`-gram PLE signed-sqrt + `3`-dilated `conv1d` trace confirming `<|image_pad|>` neutrality.
3. Deliberate state-corruption test proving that rewinding QSA `kv_pos` *without* restoring Gated DeltaNet `gdn_ssm` and PLE `ple_conv` diverges on the very next token, while 5-subsystem restore matches fresh prefill to `0.0` ULP.
