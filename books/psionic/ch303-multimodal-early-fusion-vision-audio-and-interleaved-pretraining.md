# 303. Multimodal early-fusion: native vision, audio and interleaved pretraining

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 301](ch301-sparse-moe-routing-multi-token-and-recurrent-depth.md)
> into the complete architecture, tokenization, positional encoding, stability,
> and loss-balancing design of native early-fusion multimodal foundation models:
> continuous patch stems vs. discrete VQ image tokens, native-resolution 2D/3D
> RoPE, Mixture-of-Transformers (MoT) modality-decoupled weights, RVQ neural
> audio codecs (Mimi / SoundStream) for real-time speech+text pretraining, and
> modality-specific QK-Norm and loss weighting. No full-scale multimodal
> pretraining run is qualified here.

Late-fusion "adapter" models bolt a frozen CLIP/SigLIP vision tower onto a
frozen LLM via a 2-layer MLP projector. While cheap, late fusion hits hard
structural limits: CLIP bottlenecks discard fine OCR/diagram geometry, the LLM
cannot interleave multiple images, charts, code, and speech natively in a single
reasoning chain, and the model cannot *emit* images or speech tokens. **Native
early-fusion pretraining** ingests interleaved text, vision patches, video
tubes, and audio frames into one shared causal/block-bidirectional sequence
from Stage 1.

## 1. Continuous patch stems vs. discrete VQ visual tokenizers

Two visual input designs compete in native early fusion, depending on whether
the model needs *visual understanding only* or *unified visual understanding +
generation*:

1. **Native-Resolution Continuous Patch Stem (Pixtral / Qwen2.5-VL / Gemma-3 style):**
   Avoid resizing every image into a distorted `224×224` square! Partition an
   arbitrary $H \times W$ image (rounded to multiples of patch size $p = 14$ or
   $16$) into $(H/p) \times (W/p)$ raw pixel patches, pass through a lightweight
   local ViT stem or `2×2` pixel-shuffle MLP compressor (`28×28` pixels per
   LLM token → a `1024×1024` page takes `~1,300` tokens), and insert `<img_row_break>`
   and `<img_end>` delimiters directly into the residual stream.
2. **Discrete VQ-GAN / FSQ Tokens + Transfusion Hybrid:**
   - *Pure discrete VQ (Chameleon / Emu3):* Quantize `16×16` patches into a
     discrete codebook of `8,192–32,768` visual token IDs appended directly to
     the text vocabulary $V$, training everything with standard cross-entropy!
     Unlocks image generation, **but** hard vector quantization loses fine small
     font/OCR detail compared to continuous patches.
   - *Transfusion / Show-o (best of both):* Train a **single Transformer** on
     discrete causal cross-entropy for text tokens *and* continuous latent
     **flow-matching / diffusion loss** ([chapter 146](ch146-noise-diffusion-and-flow.md))
     with intra-image bidirectional attention on continuous VAE image patches!

## 2. Multidimensional 2D and 3D RoPE (M-RoPE) for variable aspect ratios

Standard 1D RoPE treats an `H × W` image as a flattened 1D snake, causing
vertically adjacent patches `(row, col)` and `(row + 1, col)` to sit `W`
positions apart — a distance that **changes whenever image width `W` changes**!

**Multimodal 3D RoPE (M-RoPE):** Partition the $d_h / 2$ rotary frequency pairs
into three disjoint channel slices `(temporal t, height y, width x)` (e.g.
`16 + 24 + 24 = 64` pairs for $d_h = 128$):
- **On text tokens:** Set $(t, y, x) = (p, p, p)$ identically! Notice the
  algebraic elegance: when all three coordinates equal 1D position $p$, M-RoPE
  **reduces bit-for-bit to standard 1D RoPE**, preserving 100% compatibility
  with text-only kernels!
- **On image patches:** Hold $t$ constant across the frame while incrementing
  $(y, x)$ along 2D grid coordinates (`0..H/p - 1`, `0..W/p - 1`).
- **On video tubes:** Increment $t$ across frames (scaled by real-time FPS Timestamp!)
  and $(y, x)$ spatially, followed by next text token continuing from
  $p_{\text{next}} = \max(t, y, x) + 1$ so downstream text sees a clean monotone
  position offset regardless of image aspect ratio!

## 3. Mixture-of-Transformers (MoT) and early-fusion stability traps

**Why naive early-fusion pretraining spikes violently (Chameleon postmortem):**
Text embeddings (`discrete lookup`) and continuous/VQ image embeddings (`dense
spatial correlations`) have completely different activation norm scales and
spectral distributions! Sharing unconstrained attention and FFN weights causes
the two modalities to **compete for norm scale inside softmax**, exploding
attention logits past `BF16` overflow above `7B` parameters!

Three mandatory architectural stabilizers completely cure multimodal spikes:

1. **Mandatory per-head QK-Norm + Sway/Peri-LN:** Normalize $Q$ and $K$ via
   `RMSNorm` (often with **separate modality-specific `RMSNorm` gain vectors**
   $\gamma_{\text{text}}, \gamma_{\text{vision}}, \gamma_{\text{audio}}$) plus
   post-sublayer `RMSNorm` and output logit z-loss ($\lambda_z = 10^{-5}$).
2. **Mixture-of-Transformers (MoT) modality-routed FFNs & projections:**
   Rather than forcing text and image tokens through identical dense matrices
   (or noisy learned routers), route deterministically by **known token modality
   tag**: separate `QKV/O` and `SwiGLU` weight matrices for `(TEXT, VISION, AUDIO)`
   while **sharing full cross-modal self-attention** over the unified sequence!
   Every modality gets dedicated parameter specialization at **exact `1.0x`
   single-modality FLOPs per token** (zero router overhead, zero load imbalance!).
3. **Intra-image bidirectional + inter-token causal hybrid mask:** Let all
   patches belonging to the *same* input image attend bidirectionally to one
   another while keeping future text/images strictly causal (`cu_img_spans`
   passed into FlashAttention).

```jai
ModalityKind :: enum u8 { TEXT = 0; VISION_PATCH = 1; AUDIO_RVQ = 2; }

MultimodalTokenSpan :: struct {
    start_idx:   u32;
    len:         u32;
    modality:    ModalityKind;
    bidir_inner: bool;         // true on input VISION_PATCH spans, false on TEXT/AUDIO
    mrope_t0:    u32;
    grid_h:      u16;
    grid_w:      u16;
}
```

## 4. Interleaved neural audio codecs (RVQ) for native speech + text

For real-time low-latency voice models (cf. `@openagentsinc/voice`), encode
`24 kHz` waveform audio at `12.5 Hz` frame rate (`80 ms/frame`) via a causal
Residual Vector Quantizer (**Mimi / SoundStream**: $Q = 8$ RVQ codebooks per
frame, where codebook `0` is distilled against semantic WavLM/HuBERT features
and codebooks `1..7` capture acoustic timbre/prosody):

- **Delayed / Dual-AR RVQ unrolling:** Rather than flattening `8` codebooks into
  an `8x`-longer main-trunk sequence (`100` tok/s), sum all 8 embeddings at frame
  $t$ into **1 trunk step per `80 ms`**, and predict the `8` fine acoustic RVQ
  codes via a tiny `4`-layer depth Transformer (`~100M` params) conditioned on
  trunk hidden state $h_t$!
- **Time-aligned text + speech ("Inner Monologue"):** Emit `1` text token (or
  `<PAD_WAIT>`) immediately *before* each `12.5 Hz` audio frame so the model
  reasons in compact text space while speaking naturally with `< 160 ms` latency!

## 5. Modality loss balancing and curriculum ratios

Image patches (`1,000+` tokens per figure) and audio frames carry far lower
semantic entropy per token than dense code/math text: unweighted token-mean loss
causes a single `10`‑figure PDF page to drown out `90%` of text gradients!
Normalize loss per modality with explicit weights
$\mathcal{L} = w_{\text{text}} \mathcal{L}_{\text{text}} + w_{\text{vis}} \mathcal{L}_{\text{vis}} + w_{\text{aud}} \mathcal{L}_{\text{aud}}$,
and keep `>= 50%–65%` pure high-rigor text/code/math batches throughout Stage 1–3
so multimodal pretraining **never regresses** pure text reasoning BPB!

## Acceptance checks and independent evidence

- **M-RoPE 1D identity check:** On pure text sequences where $(t, y, x) = (p, p, p)$,
  M-RoPE outputs match standard 1D RoPE bit-for-bit (`0.0` diff).
- **MoT vs. dense text non-regression:** Training a small `300M`-active MoT on
  `60%` text + `40%` interleaved PDF/image data stays within `±0.005` BPB of a
  text-only `300M` baseline on held-out code/math while unlocking chart/OCR QA.
- **Hybrid causal + intra-image bidirectional mask:** Modifying patch `(0, 0)`
  of image 1 affects patch `(H-1, W-1)` of image 1 and subsequent text, while
  producing `0.0` change in any preceding text token.
