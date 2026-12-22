# 332. Conversational audio and streaming multilingual ASR: CSM dual-AR RVQ and Cohere-ASR

> **Status: unimplemented — design draft.**

## 1. Motivation: Closing the Full-Duplex Voice Loop in Pure Coax

In Part XV ([Chapters 151–155](ch151-waveforms-and-spectral-features.md)) and Part XIX ([Chapters 184–185](ch184-a-pipeline-of-models.md)), we built exact spectral frontends, FastConformer encoders, streaming `Parakeet` TDT transcription, and decision-steered voice turn pipelines. Production real-time conversational voice in Psionic (`psionic/lib/csm/`, `psionic/lib/cohere-asr/`, `psionic/platform/csm-serve.c`, and `psionic/platform/cohere-asr.c`) adds three critical capabilities that complete the speech stack:

1. **Dual-Autoregressive Multi-Codebook RVQ Speech Synthesis (`CSM` + `Mimi`):** Generating natural, context-conditioned conversational audio directly from interleaved text + acoustic tokens at `< 120 ms` first-frame latency without external Python vocoders.
2. **Acoustic End-of-Turn Detection (`SmartTurn`):** Distinguishing a speaker's mid-thought prosodic pause ("Let me check... um...") from a true turn completion in `< 15 ms` before interrupting.
3. **Multilingual Streaming ASR with Cross-Chunk Timestamp Alignment (`Cohere-ASR`):** Extending English `Parakeet` TDT ([Chapter 153](ch153-transcribe-with-parakeet.md)) to multilingual streaming transcription with deterministic chunk-overlap reconciliation.

---

## 2. Dual-AR Residual Vector Quantization (`CSM` + `Mimi` Codec)

A neural audio codec such as **`Mimi`** (`csm-mimi.c`) compresses `24 kHz` mono PCM waveforms at frame rate $f_r = 12.5\text{ Hz}$ ($1,920$ PCM samples $= 80\text{ ms}$ per frame) into $Q = 32$ hierarchical **Residual Vector Quantization (`RVQ`)** codebooks of size $K_c = 2,048$ each:

- **Codebook $q = 0$ (Semantic Anchor):** Distilled against self-supervised speech representations (`WavLM`), capturing phonetic and lexical content.
- **Codebooks $q = 1 \dots 31$ (Acoustic Residuals):** Iteratively quantizing residual waveform detail $r_q = r_{q-1} - \text{lookup}_q(c_q)$ (pitch, timbre, breath, room acoustics).

Flattening all $Q = 32$ codebooks onto one time axis ([Chapter 306](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md)) would inflate sequence length by $32\times$ ($400\text{ tok/s}$), destroying real-time latency! Instead, the **Conversational Speech Model (`CSM`, `psionic/lib/csm/`)** factors generation into two nested autoregressive transformers:

```text
  Temporal Backbone (1B–8B, 12.5 Hz = 1 step per 80 ms audio frame)
  Input at frame t: sum of embedded text token OR sum_{q=0}^{31} Embed_q(c_{t-1, q})
       │
       ├──► Predicts semantic codebook c_{t, 0}  (plus EOS / text-audio mode gate)
       │
       ▼  context vector h_t [d_backbone]
  Fast Acoustic Depth Decoder (100M–300M, Q-1 = 31 micro-steps, KV length <= 32!)
       └──► Autoregressively predicts c_{t, 1} -> c_{t, 2} -> ... -> c_{t, 31}
       │
       ▼
  Streaming Causal Mimi Decoder (conv/transpose-conv + causal transformer)
       └──► Emits 1,920 PCM samples (80 ms @ 24 kHz) immediately!
```

### Worked Real-Time Factor (`RTF`) Budget

Because each frame covers $80\text{ ms}$ of wall-clock audio, real-time streaming requires `frame_compute_ms < 80.0 ms` (`RTF < 1.0`):
- **Backbone step (`1` token at `12.5 Hz`):** `~6.5 ms` on Apple Silicon Metal / L4 CUDA.
- **Depth decoder (`31` micro-steps, tiny hidden dim & tiny `<= 32` KV cache kept entirely in SRAM/L2):** `31 × 0.35 ms ≈ 10.9 ms` (and compute-amortizable during training by sampling only a random $1/16$ subset of frames for depth-decoder backward passes!).
- **Causal `Mimi` RVQ lookup + streaming PCM synthesis:** `~1.8 ms`.
- **Total per `80 ms` frame:** **`~19.2 ms` (`RTF = 0.24`, `4.1×` faster than real time)**, delivering first-packet audio in `< 85 ms` after prompt prefill!

---

## 3. Prosodic Turn-Taking (`SmartTurn`) and Multilingual Overlap Alignment (`Cohere-ASR`)

### 3.1 Acoustic End-of-Turn Gate (`csm-smart-turn.c` & `csm-policy.coax`)

Voice assistants driven purely by silence timers (`VAD` silence $> 500\text{ ms}$) either cut users off mid-sentence or feel sluggish on crisp short commands ("Stop.", "Run tests.").

`SmartTurn` evaluates the final `2–8` seconds of `16 kHz` log-mel frames directly (preserving intonation contour, final-syllable lengthening, and glottal stop cues that ASR text transcripts erase) and outputs calibrated turn-completion probability $p_{\text{eot}} \in [0, 1]$:
- If `vad_silence_ms >= 160` and $p_{\text{eot}} \ge \tau_{\text{fast}}$ ($0.82$), commit turn immediately (`~175 ms` perceived response).
- If $p_{\text{eot}} < \tau_{\text{hold}}$ ($0.35$), extend hold budget up to `1,400 ms` so hesitant speakers are never interrupted.
- Every threshold follows Part XXII's cost-sensitive calibration discipline ([Chapter 216](ch216-thresholds-from-written-costs.md)).

### 3.2 Deterministic Multilingual Chunk Alignment (`psionic/lib/cohere-asr/align.coax`)

Streaming multilingual encoder-decoder / transducer ASR (`cohere-asr`) processes overlapping audio windows of stride $S$ with left/right context collars $(C_L, C_R)$ so word boundaries straddling a chunk cut are never clipped. Merging hypotheses across chunks requires an `#authority` deterministic timestamp-and-token reconciler:

```jai
// Illustrative overlap-collar token commit rule (modeled on psionic/lib/cohere-asr/align.coax)
AsrSpanToken :: struct {
    token_id: int;
    start_ms: int;
    end_ms: int;
}

should_commit_chunk_token :: (tok: AsrSpanToken, window_start_ms: int, collar_left_ms: int, window_end_ms: int, collar_right_ms: int, is_first: bool, is_last: bool) -> bool {
    mid_ms := (tok.start_ms + tok.end_ms) / 2;
    low := window_start_ms + collar_left_ms;
    high := window_end_ms - collar_right_ms;
    if is_first { low = window_start_ms; }
    if is_last  { high = window_end_ms; }
    return mid_ms >= low && mid_ms < high;
}
```

By partitioning global timeline ownership strictly at `window_start_ms + collar_left_ms == prev_window_end_ms - collar_right_ms`, every instant belongs to **exactly one** authoritative window (`[low, high)` half-open intervals), eliminating duplicate boundary words and dropped syllables across arbitrary languages and Unicode scripts.

---

## 4. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Exact hand-derived $Q = 4$ toy RVQ residual quantization and reconstruction round-trip ($\hat{x} = \sum_{q=0}^{Q-1} C_q[c_q]$), proving monotonic quantization-MSE decrease with each added codebook.
2. Partition-of-unity check on `should_commit_chunk_token` across multi-chunk streams proving zero dropped and zero duplicated midpoint timestamps, plus refusal on inverted `end_ms < start_ms` or overlapping negative collars.
3. Frame-level causal masking check confirming that `Mimi` streaming synthesis at frame $t$ is bit-identical to offline batch synthesis at frame $t$.
