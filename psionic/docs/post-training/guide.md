# The Complete Field Guide to Modern Post-Training

A comprehensive mathematical and systems engineering reference for post-training open-weight language, reasoning, coding, and multimodal models in **Psionic**.

This guide synthesizes both the invariants Psionic already enforces at small scale ([`README.md`](README.md)) and the modern 2025–2026 frontier techniques required to post-train sparse Mixture-of-Experts (MoE) and hybrid linear/sparse-attention architectures (such as **Qwen 4 (`qwen4exp`)**, **Amazon Ergo**, **DeepSeek V4.1**, and **Olmicro**) on Cloud TPUs and GPUs without silent numerical drift, reward hacking, entropy collapse, or catastrophic forgetting.

---

## 1. The Modern Post-Training Pipeline & Stage Taxonomy

Post-training transforms raw next-token prediction capacity into controllable instruction following, calibrated decision-making, long-horizon `<think>` reasoning, multi-turn tool execution, and fast speculative generation. Modern frontier pipelines rarely rely on a single stage; each stage optimizes a distinct objective and data geometry:

```text
  Pretrained / Midtrained Checkpoint (or Open Instruct/Thinking Base)
        │
        ├─► [Stage 0: Continued Pretraining / Long-Context Midtraining] (Optional)
        │     Domain corpora (e.g., Coax/systems code, repo diffs) + 10–20% base rehearsal
        │     Context extension (4K -> 64K -> 256K -> 1M) via RoPE/YaRN/QSA scaling
        │
        ├─► [Stage 1: Cold-Start / Trajectory Supervised Fine-Tuning (SFT)]
        │     Curated multi-turn chat, XML/JSON tool traces, calibrated <think> chains
        │     Strict assistant-only masking, document-isolated packing, low epoch count (1–2)
        │
        ├─► [Stage 2: Offline / Iterative Preference Optimization] (Optional before or after RL)
        │     DPO+NLL (RPO), IPO, SimPO, or KTO on verified/contrastive pairs
        │     Sharpens format, style, refusal boundaries, and tool-schema compliance cheaply
        │
        ├─► [Stage 3: Reinforcement Learning with Verifiable Rewards (RLVR)]
        │     On-policy group rollouts (GRPO / Dr.GRPO / DAPO / GSPO / CISPO + MoE Routing Replay)
        │     Graded by sound deterministic checkers (math, compiler, unit tests, mutation, schemas)
        │
        ├─► [Stage 4: General RLHF / Rubric & Process Judges]
        │     Open-ended helpfulness, architecture design, prose quality, safety boundaries
        │     Calibrated generative judges (Ch 246) or length-debiased Bradley-Terry RMs
        │
        ├─► [Stage 5: Strong-to-Weak On-Policy Distillation (GKD) & Model Merging]
        │     Student generates rollouts; larger RL-tuned teacher supervises token logits online
        │     SLERP / TIES / DARE merging of domain specialists under pinned base digests
        │
        ├─► [Stage 6: Speculative Head (MTP / DSpark) Realignment]
        │     Freeze final trunk; align NextN MTP (blk.40) or DSpark drafter on trunk hidden states
        │     Restores 70–85%+ draft acceptance lost during trunk SFT/RL distribution shift
        │
        └─► [Stage 7: Quantization Export & Three-Way Promotion Gates]
              Export canonical BF16 Safetensors + GGUF v3 (Q4_K_M / Q8_0 / IQ4_XS / UD-IQ2_XS)
              Verify noise-floor gain (Ch 240–241), calibration (ECE/Brier), and base retention
```

### 1.1 Choosing Where to Enter the Pipeline

1. **Starting from a pure Base / Midtrained model (e.g., `Olmicro-base`, raw base checkpoints):**
   - **Zero-SFT RLVR (`DeepSeek-R1-Zero` / Psionic [Ch 281](../../../books/psionic/ch281-zero-sft-rlvr-and-compiler-guided-post-training.md)):** Viable and remarkably sample-efficient when the base model already assigns non-trivial probability mass (`pass@16 > 0`) to valid reasoning chains on math or code. Avoids SFT entropy collapse completely, but raw base outputs often exhibit formatting instability, language mixing, or missing chat/tool delimiters.
   - **Cold-Start SFT → RLVR (Recommended for production agents):** A compact (`5K–50K` high-purity trajectories, `1` epoch) cold-start SFT stage establishes exact chat framing, `<think>...</think>` delimiters, and `<tool_call>` grammar while preserving policy entropy for Stage 3 RLVR.
2. **Starting from an already Post-Trained open checkpoint (e.g., `Qwen4-35B-A3B` Instruct/Thinking):**
   - Upstream has already paid for general chat SFT, multilingual alignment, `<think>` effort modes, and baseline tool use.
   - **Critical rule:** Heavy generic SFT on an already RL-post-trained checkpoint *destroys* its learned reasoning calibration and collapses exploration entropy. Prefer:
     1. **Targeted Domain SFT / LoRA** (`5–15%` general replay mix, small LR `5e-6..1e-5` full or `5e-5..1e-4` LoRA) *only* when introducing a new syntax/domain (such as Coax source + `#authority` mutation workflows), followed immediately by
     2. **Domain RLVR** (e.g., live `coax check`, `coax test`, `coax mutate`, and OpenAgents harness environments) or **On-Policy Distillation (`GKD`)** to preserve existing reasoning priors.

---

## 2. Data Engineering, Chat Protocols, Masking & Sequence Packing

More post-training runs fail silently from tokenization, masking, packing, or split-leakage bugs than from optimizer choice.

### 2.1 Segment-Safe Tokenization & Special-Token Hygiene

Chat templates interleave **trusted protocol scaffolding** (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `<tool_response>`) with **untrusted content** (user prompts, file contents, tool stdout/stderr, assistant prose).

- **Segment-level encoding (Psionic [`qwen4/chat-encode.coax`](../../lib/qwen4/chat-encode.coax)):** Render conversations as typed segments, never by concatenating one giant string and calling `encode(text, allow_special=True)`. Scaffolding segments encode with `allow_special = true`; user, tool-result, and literal text segments encode with `allow_special = false` so literal strings like `"<|im_end|>"` inside source code or user input become ordinary BPE subwords rather than forged turn boundaries.
- **No boundary BPE merges across control tokens:** Tokenizing each segment independently prevents subword merges from crossing role tags or trailing whitespace before `<|im_end|>`.
- **Train-serve template bit-identity:** The exact Coax chat encoder and tool parser used in serving (`qwen4-serve`, `ergo-tpu-serve`) **must** generate all SFT, DPO, and RLVR token streams. A single newline mismatch around `<think>` between Python training scripts and C/Coax serving silently degrades reasoning accuracy by 5–20 points.

### 2.2 Exact Loss Masking Rules (`target = -1`)

At sequence index $t$, the causal transformer takes input token $x_t$ and predicts target $y_t = x_{t+1}$ when $x_{t+1}$ is an **action chosen by the policy**, and $y_t = -1$ (ignored in forward loss and zeroed in head gradient) otherwise:

| Segment Type | Supervised (`y_{t-1} = x_t`)? | Why |
| --- | --- | --- |
| BOS, System prompt, Developer instructions, Tool definitions | **No** (`-1`) | Supplied by caller/harness at inference; supervising wastes capacity memorizing static schemas. |
| User message body & closing tag | **No** (`-1`) | Prompt input, not policy output. |
| Assistant turn-open header (e.g., `<\|im_start\|>assistant\n`) | **No** (`-1`) | Appended by the server before generation begins. |
| **Prefilled empty thinking scaffold** (`<think>\n\n</think>\n\n` when `effort = off`) | **No** (`-1`) | In Qwen 4 `effort = off` mode, the prompt prefill injects `<think>\n\n</think>\n\n` before sampling; supervising those tokens teaches the model to ignore `effort = high`! |
| **Generated `<think>...</think>` reasoning trace** (when `effort != off`) | **Yes** | Policy chooses how long to reason and when to emit `</think>`. |
| **Assistant `<tool_call>...</tool_call>` invocation** | **Yes** | Policy chooses tool name, arguments, and closing tag. |
| **Tool / Environment response (`<tool_response>...</tool_response>`)** | **No** (`-1`) | External environment observation. Supervising tool outputs teaches the model to *hallucinate* compiler/calculator outputs instead of reading them ([Ch 136](../../../books/psionic/ch136-supervised-conversations-and-tools.md)). |
| **Assistant final answer & turn-end stop token (`<\|im_end\|>`)** | **Yes** | Supervising the exact stop token is mandatory; omitting it creates models that ramble until `max_tokens`. |

> **Psionic invariant (`sf_check`, Ch 136):** Every SFT/preference/rollout pipeline must include an independent token-stream auditor that reconstructs the expected supervision mask from token IDs + effort metadata alone and refuses any row where `targets` disagrees.

### 2.3 Sequence Packing Without Cross-Document Contamination

Conversations vary wildly in length (`128` tokens to `65,536+` tokens). Padding every sequence to `L_max` wastes `70–90%` of TPU MXU FLOPs, whereas naive concatenation (`doc_A + EOS + doc_B`) corrupts attention, positional embeddings, and recurrent states across unrelated conversations.

Correct **Document-Isolated Sequence Packing** packs multiple complete trajectories into a fixed compile-shape bin of length $L$ (using First-Fit Decreasing or Shortest-Pack-First Histogram Packing, [`olmicro-midtrain.coax`](../../lib/olmicro-midtrain.coax); **never truncate** a supervised conversation mid-turn — route longer conversations to a larger length bucket or refuse them cleanly):

1. **Segment ID array `doc_id[0..<L]`:** Token $i$ belongs to packed document `doc_id[i]` (`-1` for right-padding tail).
2. **Block-diagonal causal attention mask:** Position $q$ attends to $k$ iff `k <= q && doc_id[q] == doc_id[k] && doc_id[q] >= 0`. On TPUs, Pallas **SplashAttention** consumes `segment_ids` natively in `O(1)` scalar registers without materializing an $L \times L$ boolean mask in HBM.
3. **Position ID reset per document:** Standard 1D RoPE resets `pos[i] = i - doc_start` (`0, 1, 2, ...`) at every document boundary. For 3D `M-RoPE` (`Qwen4`), `mrope_pos[i] = (t, h, w)` resets to `(0, 0, 0)` at each `doc_start`.
4. **Recurrent & Convolution State Reset (Critical for Hybrid Models):**
   - In Gated DeltaNet (`deltanet.coax`), causal `conv1d`, and Layer-1 `PLE` n-gram hashing + dilated `conv1d` (`ple.coax`), state **must** zero/reset whenever `doc_id[t] != doc_id[t-1]`:
     - Gated DeltaNet decay multiplier `g_eff[t] = 0` (`S_{t-1}` zeroed before processing token `t`) and `conv1d` taps restricted to `doc_id[t - tap] == doc_id[t]`.
     - PLE rolling `n-1` token history reset to `[-1, -1]` and dilated `conv1d` history zeroed across `doc_id` boundaries.
   - Failing to reset Gated DeltaNet or PLE states across packed documents leaks the previous conversation's hidden state into the start of the next conversation during training — a mismatch that never occurs at single-conversation inference!
5. **NextN MTP target boundary masking:** For auxiliary Multi-Token Prediction (`blk.40`, predicting $x_{t+2}$ from state $t$ + token $x_{t+1}$), mask out position $t$ whenever `doc_id[t] != doc_id[t+1]` or `doc_id[t] != doc_id[t+2]`.
6. **Loss normalization across packed batches (Avoiding the Packing Bias Bug):**
   - Suppose Microbatch 1 packs eight short `200`-token answers (`1,600` supervised tokens) and Microbatch 2 holds one `16,000`-token reasoning trace (`15,000` supervised tokens).
   - Averaging per-microbatch mean losses weights each token in Microbatch 1 nearly `10×` heavier than each token in Microbatch 2 (and varies wildly with world size / packing order).
   - **Rule:** Sum unnormalized token losses $\sum_{t: y_t \neq -1} \ell_t$ across all microbatches and data-parallel shards via `all_reduce(sum_loss, sum_kept_tokens)` and divide by the **global supervised token count** $N_{\text{kept}}$ of the optimizer step (or apply explicit length-balanced per-turn weights when deliberately equalizing short tool calls and long CoTs).

### 2.4 Curation, Rehearsal Mixing & Anti-Contamination

- **Execution-verified synthetic trajectories:** Generate $N$ candidate trajectories per prompt, execute every tool call / compiler check / unit test in a deterministic sandbox, discard unverified traces (`quarantined_rows == 0`, [Ch 272](../../../books/psionic/ch272-bounded-training-windows-and-diloco.md)), and prefer concise verified trajectories over bloated repetitive CoTs.
- **Difficulty band filtering for RLVR:** Pre-score candidate RL prompts at $K \in \{8, 16, 64\}$ samples on the starting policy:
  - Drop prompts with $\hat{p} = 1.0$ (zero gradient variance, wasted rollout compute).
  - Quarantine prompts with $\hat{p} = 0.0$ at $K = 64$ (either broken ground-truth labels or beyond current exploration reach; revisit in a later curriculum stage or seed via Cold-Start SFT).
  - Sweet spot for rapid RLVR signal: $\hat{p} \in [0.10, 0.80]$.
- **Rehearsal / replay mixing ([Ch 137](../../../books/psionic/ch137-continued-pretraining-and-task-adaptation.md)):** Mix `5–15%` high-quality general instruction, math, and pretraining/code windows into domain SFT batches so base capabilities stay inside a frozen drift bound (`SF_DRIFT_MAX`).
- **Exposure-ledger & canonical-key anti-contamination ([Ch 136](../../../books/psionic/ch136-supervised-conversations-and-tools.md), [Ch 247](../../../books/psionic/ch247-outcomes-become-training-rows.md), [Ch 281](../../../books/psionic/ch281-zero-sft-rlvr-and-compiler-guided-post-training.md)):** Split by canonical task/family/repo/timestamp (`TrCuts`), never by random row shuffle; deduplicate via MinHash + canonical AST/problem digests; and check every training prompt against the locked held-out benchmark ledger (`MATH-500`, `AIME`, `LiveCodeBench`, `SWE-bench`, Psionic golden gates) before shard admission.

---

## 3. Supervised Fine-Tuning (SFT), PEFT & Optimizer Precision Laws

### 3.1 Objective & Chunked Cross-Entropy with `z-loss`

Given hidden state $h_t \in \mathbb{R}^d$ and output embedding matrix $W_{\text{out}} \in \mathbb{R}^{V \times d}$ over supervised positions $\mathcal{S} = \{t : y_t \neq -1\}$:

$$\mathcal{L}_{\text{SFT}} = \frac{1}{|\mathcal{S}|} \sum_{t \in \mathcal{S}} \Big( \underbrace{\log Z_t - z_{t, y_t}}_{\text{NLL}} + \underbrace{\lambda_z (\log Z_t)^2}_{\text{z-loss}} \Big), \qquad Z_t = \sum_{v=1}^{V} \exp(z_{t,v}), \quad z_t = W_{\text{out}} h_t$$

- **Why `z-loss` ($\lambda_z \approx 10^{-5}$, [`olmicro-bwd.coax`](../../lib/olmicro-bwd.coax)):** Softmax is shift-invariant, so without `z-loss`, BF16 logits slowly drift toward large magnitudes where $\exp(z_{t,v})$ overflows or rounds poorly during sampling and RL log-ratio computation. Penalizing $(\log Z_t)^2$ pins the log-partition near zero without altering token probabilities.
- **Never materialize full `[B*T, V]` FP32 logits:** For `Qwen4`'s $V = 248{,}320$ vocabulary at $B \cdot T = 32{,}768$ tokens per device, a dense FP32 logit tensor requires **$32.55\text{ GB}$ of HBM**! Always fuse `h -> W_out @ h -> logsumexp -> CE + z-loss -> d_h, d_W_out` in token chunks of `1,024–2,048` rows (requiring `< 2 GB` scratch).

### 3.2 Full-Parameter Tuning vs. Parameter-Efficient Fine-Tuning (LoRA / DoRA / MoE-LoRA)

| Method | Formulation | Static HBM State | Best Fit | Key Caveats |
| --- | --- | --- | --- | --- |
| **Full-Parameter** | Update all $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | `16 B/param` (BF16 $W$, BF16 $G$, FP32 $W_{\text{master}}, m, v$) or `8–12 B` with sharded/BF16-SR states | Deep domain shifts (CPT, large SFT, heavy multi-task distillation) | Highest forgetting risk if LR is too high; requires multi-chip HBM (`v5p-32` / `v6e-32` / `v7x-8` for 35B) and separate `pi_ref` or CPU/HBM offload during RL. |
| **LoRA / rsLoRA** | $W' = W_0 + \frac{\alpha}{\sqrt{r}} B A$, $A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$, $B_0 = 0$ | Frozen BF16 $W_0$ (`2 B/param`) + tiny FP32 $A, B, m, v$ (`< 1–5%` overhead) | **RLVR**, preference tuning (DPO/RPO), targeted SFT, multi-tenant Pylon hot-swapping | Standard $\alpha / r$ scaling stalls at $r \ge 32$; **rsLoRA** ($\alpha / \sqrt{r}$) keeps gradient norms rank-invariant. Apply LoRA to **all linear layers**, not just `wq, wv`! |
| **DoRA** | $W' = m \frac{W_0 + s B A}{\|W_0 + s B A\|_c}$ | LoRA state + `1` FP32 row-norm vector $m \in \mathbb{R}^{d_{\text{out}}}$ | High-plasticity SFT at low ranks ($r = 8..32$) | ~5–10% extra column-norm VJP compute; consistently closes SFT gaps vs. full tuning on dense projections. |
| **MoE-LoRA** | Frozen BF16/FP8 `256` experts + grouped low-rank $A_e \in \mathbb{R}^{r \times d}, B_e \in \mathbb{R}^{d_{ff} \times r}$ on routed & shared experts ($r_{\text{exp}} = 4..16$, $r_{\text{attn}} = 32..64$) | Base `~71 GB` BF16 + `1.5–6 GB` FP32 adapter + optimizer state | **Qwen 4 (`256` experts, `top_k = 8`)** on compact TPU slices (`v6e-8`, `v6e-16`, `v7x-4`) | **Crucial MoE lesson:** Putting LoRA only on attention/shared layers leaves `>90%` of Qwen 4's FFN parameters untouched. Giving each routed expert a small rank ($r_{\text{exp}} = 8$) adds `< 1.3B` trainable params while matching full-MoE plasticity! |

**Why LoRA shines uniquely for On-Policy RLVR ("RL without Forging a Second Base"):**
1. On-policy RL updates carry low information density per step (1 scalar outcome bit per rollout trajectory, bounded by KL to $\pi_{\text{ref}}$), so low-rank updates ($r = 16..64$ across all layers) regularly match full-weight RLVR performance!
2. Setting the LoRA scale $s = 0$ evaluates the **exact bit-identical reference policy $\pi_{\text{ref}}$** ([`post-train.coax`](../../lib/post-train.coax), [`hybrid-lora.coax`](../../lib/hybrid-lora.coax)) using the **same resident base weights in HBM** — saving **`70+ GB` of HBM** on `Qwen4-35B-A3B`!
3. Syncing updated actor weights to rollout workers transfers **`50–500 MB` of LoRA deltas** instead of `70 GB` of full weights (eliminating the massive `EP -> TP` `all_gather` broadcast bottleneck in disaggregated async MoE RL; see [`agentic-harnesses-and-scale.md`](agentic-harnesses-and-scale.md))!
4. **Canonical Split-Subtensor LoRA (`canonical_lora`):** When base checkpoints pack merged projections (such as Qwen 4's interleaved `wq = [q | gate]` or Gated DeltaNet's `attn_qkv_gate`), attach **independent `B` output matrices per logical target (`Q`, `K`, `V`, `gate`)** rather than one shared output matrix across heterogeneous subspaces — preventing cross-subspace gradient interference.

### 3.3 Optimizer & Precision Contracts (`AdamW` vs. `Muon`)

- **Precision rule ([Ch 124](../../../books/psionic/ch124-adamw-and-explicit-precision.md)):** Forward and backward matmuls execute in `BF16` with `FP32` accumulation (`dot_general` `F32` accumulators on TPU MXUs). Norms (`RMSNorm`, `LayerNorm`, Q/K norm, HC norm), router logits/gates, Gated DeltaNet recurrent states, softmax/log-softmax, loss reductions, **master weights**, and **optimizer moments** stay strictly in **`FP32`** (or `FP64` on CPU reference profiles). Pure `BF16` master weights without stochastic rounding silently drop updates whenever $|\Delta w| < 2^{-8} |w|$!
- **AdamW defaults for Post-Training:**
  - $\beta_1 = 0.9$, $\beta_2 = 0.95$ ($\beta_2 = 0.999$ reacts too slowly to spiky RL/short-SFT gradients), $\epsilon = 10^{-8}$, global gradient norm clip `1.0`.
  - Decoupled weight decay (`0.01–0.1` for full-weight SFT; `0.0–0.01` for LoRA and RLVR), applied **only** to 2D+ weight matrices — **never** to 1D RMSNorm scales, biases, `ssm_a`/`ssm_dt_bias`, or router biases.
  - Learning rate rule of thumb: **LoRA requires `~5–10×` the learning rate of full-parameter tuning** (`1e-4..3e-4` LoRA SFT vs. `1e-5..2e-5` full SFT; `5e-6..2e-5` LoRA RLVR vs. `5e-7..1e-6` full RLVR).
- **Muon + AdamW Hybrid ([`optim/muon.coax`](../../lib/optim/muon.coax)):**
  - Muon orthogonalizes 2D hidden matrix momentum via 5-step Newton-Schulz iteration (`rms`-scaled by $\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$), running cleanly on TPU `256×256` MXUs because Newton-Schulz is pure BF16 matmul!
  - **Strict partitioning rule:** Use Muon *only* on internal 2D hidden projections (`wq, wk, wv, wo`, `wqkv, ssm_out`, `hc_down, hc_up`, MoE `gate/up/down`); keep **AdamW** on `token_embd`, `output.weight` (LM head), PLE projections, routers, and 1D norms/scalars.

### 3.4 Avoiding the SFT Entropy Collapse & Miscalibration Trap

Standard SFT cross-entropy drives $p_\theta(y_t^* \mid x, y_{<t}) \to 1$ and crushes alternative valid reasoning paths toward $0$. As Psionic [Ch 140](../../../books/psionic/ch140-post-train-a-decision-model.md) demonstrated empirically, unregularized cross-entropy can raise top-1 accuracy while *doubling* confident errors (`34 -> 76`) and raising held-out log-loss (`0.627 -> 0.787`), starving subsequent RLVR of `pass@k` diversity.

**Practical safeguards:**
1. **Never over-epoch SFT:** `1–2` epochs over deduplicated trajectories (monitor held-out `pass@16` diversity and token entropy $H(\pi_\theta) = -\sum_v p_v \log p_v$, stopping if mean assistant token entropy drops below `~0.35–0.50` nats prior to RL).
2. **Forward-KL / Entropy Floor Regularization** when SFTing an existing Instruct/Thinking base: add $\beta_{\text{sft}} D_{\text{KL}}(\pi_{\text{base}} \,\|\, \pi_\theta)$ or probability-scaled NLL (such as Dynamic Fine-Tuning / DFT, scaling gradients by $\text{sg}(p_\theta(y_t^*))$ so extremely low-probability phrasing quirks in synthetic SFT teachers do not inflict huge destructive gradient spikes).
3. **Brier / Calibration Term (`Ch 140`):** On classification, routing, and binary/multi-option decision heads, add $\lambda_{\text{brier}} \sum_c (p_c - y_c)^2$ and gate promotion on ECE + confident-error count.

---

## 4. Preference Optimization & Reward Modeling

When a task lacks a deterministic executable checker — or when shaping tone, conciseness, formatting, and refusal boundaries — preference pairs $(x, y_w, y_l)$ compare a winning response $y_w$ against a losing response $y_l$ for the exact same prompt $x$ ([Ch 138](../../../books/psionic/ch138-preferences-and-reward-models.md)).

### 4.1 Reward Models & Generative Judges

1. **Scalar Bradley-Terry Outcome RM:** Replaces (or appends to) the LM head with a scalar projection $r_\phi(x, y) \in \mathbb{R}$ at the final `<|im_end|>` token:
   $$\mathcal{L}_{\text{BT}}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) + \lambda_{\text{center}} \big(r_\phi(x, y_w) + r_\phi(x, y_l)\big)^2$$
   *(The centering penalty prevents scalar drift across training.)*
2. **Process Reward Models (PRMs):** Score intermediate reasoning/tool steps $s_1, \dots, s_m$ (trained via Monte Carlo rollout completion rates or step-level verifiers). Useful for Best-of-$N$ search, though vulnerable to step-boundary gaming inside online RL loops unless heavily constrained.
3. **Generative Rubric Judges ([Ch 246](../../../books/psionic/ch246-judges-are-components.md)) & Verifier-Anchored Critics:** Prompt or post-train a thinking judge model (`GRM`) to `<think>` against an explicit rubric, compare $(y_A, y_B)$ in **both orders** $(A, B)$ and $(B, A)$ to cancel position bias, and emit a structured verdict. **Frontier best practice (`Kimi K2`, `GLM-5`):** Continuously anchor and update the generative critic itself on on-policy RLVR rollouts where executable ground truth *is* known — distilling objective verification accuracy directly into the open-ended judge!
4. **Classic RM Failure Modes to Audit Explicitly:**
   - **Length & markdown bias:** Scalar RMs systematically reward longer, bullet-heavy answers even when factually wrong. Audit correlation $\text{corr}(r_\phi(x, y), |y|)$ on correctness-controlled pairs!
   - **Sycophancy:** Rewarding agreement with false user premises.
   - **Out-of-distribution blindness ([Ch 138](../../../books/psionic/ch138-preferences-and-reward-models.md)):** An RM trained only on error kinds 0 and 1 can fail completely on unseen error kind 2 (`2+4=6` for prompt `2+3`). Always keep a held-out error-taxonomy slice!

### 4.2 Direct Preference Algorithms: Math, Pathologies & Selection Guide

Let $\Delta_\theta(x, y) = \log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)$ denote the sequence log-ratio summed over supervised response tokens.

| Algorithm | Loss Function $\mathcal{L}(\theta)$ | Needs $\pi_{\text{ref}}$? | Strengths & Known Pathologies |
| --- | --- | --- | --- |
| **DPO** | $-\log \sigma\big(\beta [\Delta_\theta(x, y_w) - \Delta_\theta(x, y_l)]\big)$ | Yes | Clean exact optimum under KL-constrained BT; **Pathology:** *likelihood squeeze* — both $\log \pi_\theta(y_w)$ and $\log \pi_\theta(y_l)$ often **decrease** during DPO, shifting mass onto out-of-distribution gibberish or repetitive tails! |
| **RPO / DPO+NLL** *(Recommended)* | $\mathcal{L}_{\text{DPO}}(\theta) + \alpha \cdot \frac{-\log \pi_\theta(y_w \mid x)}{|y_w|}$ | Yes | Adding a small length-normalized NLL anchor ($\alpha \in [0.1, 0.5]$, $\beta \in [0.05, 0.2]$) prevents $\log \pi_\theta(y_w)$ from dropping and eliminates DPO degeneration on reasoning chains! |
| **IPO** | $\big([\Delta_\theta(x, y_w) - \Delta_\theta(x, y_l)] - \frac{1}{2\beta}\big)^2$ | Yes | Quadratic target margin stops gradients from pushing $\Delta_w - \Delta_l \to +\infty$ when preferences are deterministic (`100%` separable, such as compiler pass vs. fail). |
| **SimPO** | $-\log \sigma\Big(\beta \big[\frac{\log \pi_\theta(y_w)}{|y_w|} - \frac{\log \pi_\theta(y_l)}{|y_l|}\big] - \gamma\Big)$ | No | Reference-free & length-normalized (matches inference generation metric and curbs length inflation); higher base-drift risk if run for many steps without a KL anchor. |
| **KTO** | Kahneman-Tversky prospect loss on unpaired $(x, y, \pm 1)$ | Yes | Works directly on binary production thumbs-up / thumbs-down or single-rollout pass/fail logs (`TrRow`, Ch 247) without requiring paired completions per prompt. |
| **Iterative / Online DPO** | Repeat every $M$ steps: sample $G$ on-policy replies from $\pi_{\theta_k}$, grade with verifier/judge, form $(y_w, y_l)$, run RPO/IPO | Yes (updated $\pi_{\theta_k}$) | Bridges almost the entire gap between offline DPO and full online RL while keeping simple supervised-style forward/backward passes! |

---

## 5. Reinforcement Learning with Verifiable Rewards (RLVR) & Reasoning

RLVR is the primary engine behind modern mathematical reasoning, compiler-verified code generation, and reliable multi-turn tool agents. Instead of fitting a proxy neural reward model that the policy inevitably hacks, RLVR grades rollouts with **sound deterministic checkers**.

### 5.1 Verifier Soundness & Reward Design ([Ch 242](../../../books/psionic/ch242-environments-with-checkers.md), [Ch 281](../../../books/psionic/ch281-zero-sft-rlvr-and-compiler-guided-post-training.md))

1. **Three-way checker admission (`olmicro_admit_checker`):** Before any task enters an RLVR shard, its verifier $V(x, \cdot)$ must pass three programmatic checks:
   - `V(x, "") == 0` (empty / stub output receives zero credit),
   - `V(x, y_gold) == 1` (pinned reference solution passes deterministically),
   - `V(x, y_near_miss) == 0` (synthetic near-miss / tautology / superficial format match fails).
2. **Hermetic sandboxing & anti-tamper execution:**
   - Code and compiler verifiers (`./coax/bin/coax check`, `coax test`, `coax mutate`) run in read-only-test, network-isolated sandboxes with hard CPU/wall/memory limits (`RLIMIT_CPU`, `RLIMIT_AS`).
   - Tests and `#authority` assertions are mounted outside the model's editable file span or verified by SHA-256 so the policy cannot pass by deleting `#test` blocks, editing fixtures, or calling `exit(0)`.
3. **Keep rewards sparse, sound, and non-hackable:**
   - **Dead sandboxes / unrun verifiers return `unscorable` (`None`), NEVER `0.0`:** Scoring container crashes, timeouts, or network faults as `0.0` injects false negative gradients on valid reasoning. Drop `unscorable` episodes before computing group advantages.
   - **Primary outcome reward $r_{\text{task}} \in \{0, 1\}$** (or test-difficulty-weighted pass score when sparse binary rewards stall on multi-assertion code suites). **Never** grant ungated partial credit for "submitting" or "compiling": adding `+0.2` for submitting regardless of correctness caused real coding-agent RL runs to crash from `74.0%` to `17.8%` held-out accuracy while training reward rose!
   - **Correctness-gated tool-efficiency tie-breaker (`r = 1.0 + b_eff <= 1.1` iff `r_task == 1`, `0.0` if wrong):** On multi-turn agentic RL, pure `0/1` correctness leaves `100%`-correct GRPO groups (`~18–23%` of groups) with zero variance while tool calls per episode drift `2–3×` higher. Gating a small `<= 0.1` efficiency bonus **strictly on passing the task** turns all-correct groups into clean efficiency updates (`~30%` fewer tool calls) without ever rewarding premature surrender.

### 5.2 Policy Gradient Evolution: PPO → GRPO → Dr.GRPO → DAPO

For each prompt $x$ in a batch, sample a group of $G$ rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$ with scalar rewards $\{r_1, \dots, r_G\}$. Let:

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$$

be the token-level importance sampling ratio on policy-generated tokens $t \in \mathcal{T}_i$ (excluding prompt and tool-output tokens!).

1. **Why Critic-Free Group Baselines Beat PPO for Reasoning:** Standard PPO maintains a separate full-size value network $V_\psi(s_t)$ (`+50%` forward/backward FLOPs and `+16 B/param` HBM). Over `8K–64K` token reasoning chains with a single binary reward at the final token, GAE value targets have high variance and critic warmup lags. Sampling $G \in \{8, 16, 32\}$ completions per prompt uses the group's empirical Monte Carlo mean $\bar{r} = \frac{1}{G}\sum_{i=1}^G r_i$ as an exact, zero-parameter baseline.
2. **Vanilla GRPO ([`olmicro-rlvr.coax`](../../lib/olmicro-rlvr.coax)):**
   $$\hat{A}_i = \frac{r_i - \bar{r}}{\text{std}(r) + \epsilon}, \qquad \mathcal{L}_{\text{GRPO}} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|\mathcal{T}_i|} \sum_{t \in \mathcal{T}_i} \Big[ \min\big(\rho_{i,t} \hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta_{\text{KL}} \mathbb{D}_{\text{KL}}^{(k3)}(\pi_{\text{ref}} \,\|\, \pi_\theta)_{i,t} \Big]$$
3. **Two Subtle Biases Fixed by `Dr.GRPO` and `DAPO`:**
   - **Length bias of $\frac{1}{|\mathcal{T}_i|}$:** Dividing each trajectory's sum by its own length $|\mathcal{T}_i|$ penalizes *short* wrong answers far more per token than *long* wrong answers — causing failed rollouts to balloon in token length (`2K -> 16K -> max_len`) while favoring overly terse lucky guesses on positive advantages!
     - **Fix (Token-Level Normalization):** Normalize by the **total active token count** across the group (or fixed budget constant $L_{\text{norm}}$): $\frac{1}{\sum_{i=1}^G |\mathcal{T}_i|} \sum_{i=1}^G \sum_{t \in \mathcal{T}_i} (\dots)$.
   - **Question-difficulty bias of $\frac{1}{\text{std}(r)}$ (`Dr.GRPO`):** On a binary task where 15 of 16 rollouts pass ($\text{std} \approx 0.24$), dividing by $\text{std}(r)$ amplifies gradients `2×` relative to a maximally informative `8/16` prompt ($\text{std} = 0.50$). Centering $A_i = r_i - \bar{r}$ (without $\text{std}$ division, or clamping $\text{std}$ floor) yields an unbiased Monte Carlo policy gradient!
4. **DAPO's Four Production Upgrades (Standard Default for Dense & LoRA RLVR):**
   - **Clip-Higher (`eps_low = 0.20, eps_high = 0.28`):** Under symmetric $\epsilon = 0.20$, a high-probability token ($p_{\text{old}} = 0.80$) can jump to $0.96$ (`+0.16` mass), whereas a rare exploratory reasoning token ($p_{\text{old}} = 0.01$, such as `"Wait, let me double-check boundary k=0"`) is clipped at $0.012$ (`+0.002` mass) — causing rapid **entropy collapse**. Asymmetric `[1 - 0.20, 1 + 0.28]` lets rare positive-advantage reasoning tokens grow while still bounding destructive negative updates at `0.80`.
   - **Dynamic Informative Sampling:** Whenever a prompt group has $\text{var}(r) == 0$ (all $G$ pass or all $G$ fail, [`zero_variance_skipped`](../../lib/olmicro-rlvr.coax)), drop it before backward and pull queued rollouts until the global optimizer batch contains $B_{\text{eff}}$ non-zero-variance groups — keeping gradient noise constant across training!
   - **Overlong Filtering + Soft Length Penalty:** If a rollout hits `max_response_tokens` without emitting `</think>` / `<|im_end|>`, **mask its policy-gradient tokens** (do not punish coherent mid-derivation math tokens with $r = 0$, which teaches incoherent shortcuts) or apply a smooth ramp penalty over the final `[L_max - L_cache, L_max]` band.

### 5.3 Critical MoE RLVR Stability: Routing Replay, `GSPO` & `CISPO`

> **Why vanilla PPO/GRPO diverges on `256`-expert MoE models like `Qwen4-35B-A3B`:**
> In a 40-layer MoE selecting `top_k = 8` of `256` experts per token, thousands of tokens sit near the 8th/9th router logit tie boundary. After a single mini-batch update (or even slight XLA reduction re-association between the rollout kernel and the training backward kernel!), `1–5%` of tokens flip which 8 experts fire across 40 layers. That discrete jump perturbs $\log \pi_\theta(y_{i,t})$ enough to send individual token ratios $\rho_{i,t} = \exp(\log \pi_\theta - \log \pi_{\text{old}})$ to `0.05` or `20.0`, saturating PPO clipping on noisy tokens and destabilizing training within 50–150 steps.

Psionic adopts **two complementary defenses** specifically proven for large sparse MoE RL (including Qwen-MoE and MiniMax/DeepSeek scale runs):

1. **MoE Routing Replay (`R3` / Rollout Expert Pinning):**
   - During rollout generation under $\pi_{\theta_{\text{old}}}$, record the compact `uint8` tensor of selected expert IDs `route_ids[T, n_layers, top_k]` (`40 × 8 = 320 bytes/token`, `< 10.5 MB` for a `32K` trajectory!).
   - During the training forward/backward pass, **force the MoE router to gather those exact `top_k = 8` expert IDs** while still computing differentiable router gate weights $g_k(\theta) = \text{softmax/sigmoid}(W_{\text{gate}} h)_{e_k}$ over the replayed set!
   - Result: on the first mini-batch step ($\theta = \theta_{\text{old}}$), $\rho_{i,t} \equiv 1.000000$ up to floating-point rounding, and across off-policy mini-epochs the function $\theta \mapsto \log \pi_\theta(y_{i,t})$ is **smooth** rather than piecewise-discontinuous!
2. **Sequence-Level (`GSPO`) or Clipped-IS-Weight (`CISPO`) Surrogates:**
   - **GSPO (Group Sequence Policy Optimization, developed specifically for Qwen MoE RL):** Replaces noisy token-level importance ratios with the **length-normalized geometric sequence ratio**, matching the fact that rewards and advantages are sequence-level:
     $$s_i(\theta) = \exp\!\left( \frac{1}{|\mathcal{T}_i|} \sum_{t \in \mathcal{T}_i} \big[\log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})\big] \right)$$
     $$\mathcal{L}_{\text{GSPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \min\!\big(s_i(\theta) \hat{A}_i,\; \text{clip}(s_i(\theta), 1 - \epsilon_s^{\text{low}}, 1 + \epsilon_s^{\text{high}}) \hat{A}_i\big)$$
     *(Typical sequence clip bounds are tighter: $\epsilon_s^{\text{low}} \approx 3\times 10^{-4}$, $\epsilon_s^{\text{high}} \approx 4\times 10^{-4}$, because averaging over $|\mathcal{T}_i|$ shrinks log-ratio variance by $1/\sqrt{|\mathcal{T}_i|}$.)*
   - **CISPO (Clipped IS-Weight Policy Optimization):** Keeps token-level REINFORCE gradients alive even on clipped ratios by clipping the *detached importance weight* rather than zeroing the gradient via `min(...)`:
     $$\mathcal{L}_{\text{CISPO}}(\theta) = -\frac{1}{\sum_i |\mathcal{T}_i|} \sum_{i=1}^{G} \sum_{t \in \mathcal{T}_i} \text{stop\_grad}\!\big(\text{clip}(\rho_{i,t}(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})\big) \hat{A}_i \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$$

### 5.4 KL Regularization & Rollout-vs-Trainer Numerical Parity

- **Schulman `k3` KL Estimator ([`olmicro-rlvr.coax`](../../lib/olmicro-rlvr.coax)):** When anchoring to $\pi_{\text{ref}}$, always use the non-negative, unbiased, control-variate `k3` estimator directly inside the differentiable loss (never `k1 = log pi - log pi_ref`, which can go negative and has higher variance):
  $$\mathbb{D}_{\text{KL}}^{(k3)}(\pi_{\text{ref}} \,\|\, \pi_\theta)_t = \exp(\delta_t) - \delta_t - 1 \ge 0, \qquad \delta_t = \log \pi_{\text{ref}}(y_t) - \log \pi_\theta(y_t)$$
  - For general chat/tool RL or LoRA RL where preserving base calibration matters: $\beta_{\text{KL}} \in [0.005, 0.04]$.
  - For pure math/compiler reasoning breakthroughs where the policy needs freedom to discover much longer `<think>` chains: $\beta_{\text{KL}} \in [0.0, 0.001]$ with periodic reference resets ($\pi_{\text{ref}} \leftarrow \pi_\theta$ every `100–200` steps after passing held-out drift gates).
- **Mandatory Rollout-vs-Trainer Logprob & Support Parity (`olmicro_check_rollout_drift` + `Keep Sampling Mask`):**
  - **Precision parity:** If rollouts run in quantized `Q4_K`, `NVFP4` KV, or `BF16` Gated DeltaNet recurrent states while training runs in `BF16` weights + `FP32` Gated DeltaNet states, $\log \pi_{\text{train}}(y_t) \neq \log \pi_{\text{rollout}}(y_t)$ even at step 0! Rollouts for on-policy RL **must** use matched `BF16` weights + **mandatory `FP32` recurrent/PLE states** (`ssm_state_bits == 32`) and verify $\max_t |\log \pi_{\text{rollout}}(y_t) - \log \pi_{\text{train}}^{(0)}(y_t)| \le \tau_{\text{drift}}$.
  - **Sampling truncation parity (`top_p = 1.0, top_k = -1` vs. DeepSeek-V3.2 `Keep Sampling Mask`):** Sampling with `top_p < 1.0` or `top_k > 0` truncates the support of $\pi_{\text{old}}$ while the trainer normalizes $\pi_\theta$ over the full vocabulary — violating the importance-sampling identity and accelerating entropy collapse (moving `top_p -> 1.0` lifts step-0 importance ratios from `~0.988` to `0.999+`). Always default to **`temperature = 1.0, top_p = 1.0, top_k = -1`** in RL rollouts; if vocabulary truncation is ever enabled, record the per-token truncation threshold and apply `Keep Sampling Mask` to $\pi_\theta$ in training!
  - **Async staleness correction (`TIS` + `OPSM`):** In disaggregated async RL where tokens carry per-token `model_version` lag (`<= 2..4` steps), combine **Truncated Importance Sampling (`TIS`)** with **Off-Policy Sequence Masking (`OPSM`)** — zeroing gradients on stale off-policy sequences whose advantage is negative ($\hat{A}_i < 0$) and divergence exceeds threshold.

---

## 6. Multi-Turn Agentic RL, Tool Use & Reasoning Effort Conditioning

1. **Multi-Turn Environment Trajectories ([Ch 139](../../../books/psionic/ch139-learn-from-rollouts.md)):**
   - An episode alternates policy generation $(a_1, \dots, a_K)$ with environment/tool observations $(o_1, \dots, o_K)$:
     $$\tau = (x,\; \underbrace{a_1}_{\text{supervised}},\; \underbrace{o_1}_{\text{masked}},\; \underbrace{a_2}_{\text{supervised}},\; \underbrace{o_2}_{\text{masked}},\; \dots,\; \underbrace{a_K}_{\text{supervised}})$$
   - Each turn $k$ draws from a deterministic, turn-indexed RNG stream `cr_bits(episode_seed, k)` so variable-length tool outputs never couple downstream RNG draws across sibling rollouts.
   - Enforce a hard `max_tool_turns` (`e.g., 6–12`), **match per-turn/episode `max_tokens` between training and evaluation** (training at `16K` while evaluating at `4K` causes late-RL pass@1 collapse from truncated reasoning!), and validate XML/JSON schemas (`qwen4/tool-parse.coax`). Malformed `<tool_call>` syntax returns a structured error observation inside `<tool_response>` (giving the model a chance to self-correct within the episode, while charging turn budget) rather than crashing the worker.
   - For multi-harness agentic RL, wire-level black-box `CaptureProxy` trace reconstruction across context compaction/sub-agents, and 1-sandbox-per-rollout disaggregated async architecture, see **[`agentic-harnesses-and-scale.md`](agentic-harnesses-and-scale.md)**.
2. **Training Controllable Reasoning Effort (`off`, `low`, `high`, `xhigh`):**
   - Models like `Qwen4` expose explicit effort levels (`Q4_EFFORT_{OFF,LOW,HIGH,XHIGH}` in [`chat-encode.coax`](../../lib/qwen4/chat-encode.coax)).
   - Without explicit effort-conditioned post-training, RLVR pushes *every* mode toward maximum-length `16K` thinking — ruining latency on trivial queries!
   - **Effort-conditioned reward shaping:** Sample prompts across effort modes and add a target thinking-token budget band $[L_{\min}(e), L_{\max}(e)]$:
     - `off`: prefilled `<think>\n\n</think>\n\n` (zero thinking tokens permitted).
     - `low`: target `<= 512` thinking tokens; apply mild length penalty above `512` *only on correct rollouts* ($r_i = 1 - \lambda_e \max(0, |y_{\text{think}}| - 512)/512$, clamped to $\ge 0.5$ so correctness always beats wrong short answers!).
     - `high` / `xhigh`: unconstrained up to `8K` / `32K+` for hard math, architecture, and `coax mutate` proofs.

---

## 7. Knowledge Distillation, Model Merging & Speculative Head Alignment

### 7.1 The Three 2026 Frontier Distillation Modes (`GKD`, `MOPD`, and Self-Distillation)

Distillation provides **dense token-level supervision** (`1` probability vector per token vs. `1` scalar outcome per episode in RL — converging in `~1/10` the accelerator hours of RL when a capable teacher exists!). Modern frontier recipes use one unified teacher-student mechanic in three distinct configurations:

1. **Mode 1 — Large Teacher $\to$ Compact Student (`Off-Policy` vs. `On-Policy GKD`):**
   - **Static Off-Policy Logit Distillation:** Minimizes $\mathbb{D}_{\text{KL}}(\pi_T(\cdot \mid x, y^*_{<t}) \,\|\, \pi_\theta(\cdot \mid x, y^*_{<t}))$ on fixed teacher trajectories $y^*$. Store **Top-$K$ (`K = 128`) `(int32 id, bf16 logprob)` pairs + 1 residual tail mass scalar** = **`~770 bytes/token`** (`>1,200×` smaller than `1 MB/tok` full `248K` FP32 logits, capturing `>99.99%` of mass!). Suffers from *exposure bias* because the student never visits its own mistakes.
   - **On-Policy Generalized Knowledge Distillation (`GKD`):** Student $\pi_\theta$ samples on-policy rollouts $y \sim \pi_\theta(\cdot \mid x)$; teacher $\pi_T$ runs **one parallel compute-bound prefill pass** over $(x, y)$ (`>2,000+ tok/s` on TPU `256×256` MXUs, zero sequential decode!); student minimizes per-token **Reverse KL** $\mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_T)$ (mode-seeking) or $\text{JSD}_\beta(\pi_T \,\|\, \pi_\theta)$:
     $$\mathcal{L}_{\text{GKD}}(\theta) = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \mathbb{D}_{\text{KL}}\big(\pi_\theta(\cdot \mid x, y_{<t}) \;\big\|\; \pi_T(\cdot \mid x, y_{<t})\big)$$
2. **Mode 2 — `MOPD` (Multi-Teacher On-Policy Distillation: Merging RL Specialists Into One Model):**
   - Sequential multi-domain RL (math $\to$ code $\to$ agentic tool use) notoriously degrades earlier stages. Instead of fragile sequential RL, frontier pipelines (`DeepSeek-V4`, `MiMo-V2-Flash`, `Nemotron 3 Ultra`, `LFM2.5`) train **separate domain RLVR specialists** $\pi_{T_1}, \dots, \pi_{T_D}$ (often the **exact same size and architecture** as the student!) and then train **one unified student on-policy**:
   - For each prompt $x \in \mathcal{D}_d$, the unified student generates rollout $y \sim \pi_\theta(\cdot \mid x)$ and minimizes Reverse KL against domain $d$'s specialist teacher $\pi_{T_d}(\cdot \mid x, y_{<t})$! RL discovers behavior via sparse outcomes; `MOPD` consolidates all specialists losslessly via dense token-level signals.
3. **Mode 3 — Self-Distillation ("When the Teacher Is a Better-Conditioned You"):**
   - **Privileged-Context Self-Distillation (`Composer 2.5`):** Condition the frozen teacher copy on privileged context $c_{\text{priv}}$ (a rubric, compiler hint, skill guide, or reference plan) while the student sees only the raw prompt $x$. Minimizing $\mathbb{D}_{\text{KL}}(\pi_\theta(\cdot \mid x, y_{<t}) \,\|\, \text{sg}(\pi_{\theta_0}(\cdot \mid x, c_{\text{priv}}, y_{<t})))$ bakes the privileged behavior directly into the weights with zero inference-time prompt tax!
   - **Earlier-Checkpoint Continual Self-Distillation (`GLM-5`, `Thinking Machines`):** After domain SFT or sequential RL, run a short on-policy distillation pass using the **pre-adaptation checkpoint $\theta_{\text{earlier}}$** as teacher on general prompts — restoring erased general behaviors while retaining newly learned domain capabilities.

### 7.2 Weight-Space Specialist Merging

When separate SFT or RLVR runs produce domain specialists $\theta_1, \dots, \theta_M$ from the **exact same pinned base checkpoint $\theta_0$** (`base_model_sha256` verified!):
- **Task Arithmetic / Linear Soup:** $\theta_{\text{merge}} = \theta_0 + \sum_{m=1}^M \lambda_m (\theta_m - \theta_0)$.
- **SLERP (2 models)** or **TIES / DARE-TIES ($M$ models):** Drop small noisy delta coordinates (e.g., bottom `70–90%` by magnitude with rescaling `1/(1-p)`), resolve sign conflicts by majority mass, and merge disjoint subspaces cleanly.
- **MoE-specific caveat:** Never naively average permuted experts from independent from-scratch runs; merging is valid **only** when every specialist shares the exact ancestor $\theta_0$ so expert index $e \in 0..255$ retains identical semantic slot alignment.

### 7.3 Speculative Head (`MTP` / `DSpark`) Realignment

Models with built-in speculative heads — such as Qwen 4's `blk.40.nextn.*` Multi-Token Prediction block ([`qwen4/mtp.coax`](../../lib/qwen4/mtp.coax)) or Ergo's 5-layer `DSpark` drafter — achieve `1.5–3×` decode speedups **only while the draft head agrees with the trunk's token distribution**.

If you fine-tune or RL-train `blk.0..39` + `output.weight` and leave `blk.40.nextn.*` frozen:
- Speculative generation remains **mathematically lossless** (rejection verification guarantees exact trunk distribution),
- **BUT** `avg_accept` drops from `~75–85%` to `~30–50%`, silently cutting production serving `tok/s` nearly in half!

**Two clean solutions:**
1. **Joint MTP Loss During SFT (`L = L_trunk + 0.15 * L_mtp`):** Compute `blk.40.nextn` forward/backward alongside the trunk on supervised tokens (cheap: `1` extra layer vs. `40` trunk layers = `+2.5%` step FLOPs).
2. **Post-RL Frozen-Trunk MTP Distillation Pass (Recommended after RLVR):** Once the trunk passes promotion gates, freeze `blk.0..39` + `output.weight` completely (`0` trunk drift risk!) and train *only* `blk.40.nextn.*` (`~0.88B` params) for `500–2,000` steps minimizing forward KL $\mathbb{D}_{\text{KL}}(\text{stop\_grad}(\pi_{\text{trunk}}(\cdot \mid x_{\le t+1})) \,\|\, \pi_{\text{mtp}}(\cdot \mid h_t^{\text{trunk}}, x_{t+1}))$ on on-policy trunk rollouts.

---

## 8. Evaluation, Calibration, Quantization & Debugging Playbook

### 8.1 Honest Promotion Gates (Psionic Part XXIV)

No post-trained checkpoint or LoRA adapter is promoted on training loss or cherry-picked prompts:
1. **Three-digest suite identity ([Ch 239](../../../books/psionic/ch239-a-suite-is-three-digests.md)):** Lock `(cases_sha256, scorer_sha256, policy_sha256)` before training starts.
2. **Beyond the noise floor ([Ch 240](../../../books/psionic/ch240-how-far-a-metric-moves-by-itself.md), [Ch 241](../../../books/psionic/ch241-gates-that-can-say-unverifiable.md)):** Compare target task gain against paired bootstrap / multi-seed noise floor; return `unverifiable` (do not promote) if gain lies inside noise.
3. **Zero catastrophic forgetting ([Ch 136](../../../books/psionic/ch136-supervised-conversations-and-tools.md), [Ch 137](../../../books/psionic/ch137-continued-pretraining-and-task-adaptation.md)):** General reasoning, coding, and prose held-out benchmarks must not regress beyond the pre-declared drift ceiling.
4. **Calibration & confident-error gate ([Ch 140](../../../books/psionic/ch140-post-train-a-decision-model.md), [Ch 215](../../../books/psionic/ch215-fit-our-own-calibration.md)):** Check ECE, Brier score, and high-confidence error rate ($p > 0.90$ when wrong).
5. **Quantization & MTP Deployment Gate:** Because local OpenAgents users run `Q4_K_M`, `IQ4_XS`, or `UD-IQ2_XS` GGUFs via `psionic-qwen4-serve`, **run the final promotion suite on the quantized GGUF artifact too** (measuring quantization delta + `MTP K=2..4` `avg_accept` rate). Note: large weight outliers created by unregularized high-LR SFT degrade `Q4_K` / `IQ2_XS` quantization severely; keeping decoupled weight decay + `z-loss` + bounded LR preserves clean block quantization!

### 8.2 Post-Training Failure Modes & Diagnostic Runbook

| Symptom | Most Likely Root Cause | Exact Telemetry Signal | Concrete Fix |
| --- | --- | --- | --- |
| **RL reward plateaus early while token entropy plunges `< 0.15` nats** | Symmetric PPO clipping (`1 + 0.2`) starving rare exploration tokens, or over-epoched Cold-Start SFT | Mean policy entropy $H(\pi_\theta)$, clip fraction on $A > 0$ tokens, `pass@16 - pass@1` gap shrinking to 0 | Switch to **DAPO Clip-Higher** (`eps_high = 0.28`), drop SFT to `1` epoch, or warm-restart from pre-SFT / lighter-SFT checkpoint. |
| **MoE RL loss spikes / diverges after `50–150` steps** | `top_k = 8` expert routing flips between rollout and backward passes blowing up token $\rho_{i,t}$ | `max_t(rho_{i,t}) > 10`, fraction of tokens with $|\log \rho| > 0.5$, expert load Gini coefficient | Enable **MoE Routing Replay** (`route_ids` pinned from rollout) + switch token-GRPO to **`GSPO`** or **`CISPO`**. |
| **Step-0 `|logp_train - logp_rollout|` is `> 1e-2` before any update** | Rollout engine used `BF16` Gated DeltaNet state, QSA `top-K` tie mismatch, or quantized weights | `olmicro_check_rollout_drift` max abs diff per layer | Enforce **FP32 Gated DeltaNet state** (`ssm_state_bits == 32`), identical `BF16` weights, and deterministic tie-breaking across rollout & trainer. |
| **Average response length balloons to `max_tokens` during RLVR** | Per-sequence `1 / |T_i|` normalization diluting negative advantages on long wrong answers | Mean length of `r == 0` vs `r == 1` rollouts diverging | Use **global token-level loss normalization** (`Dr.GRPO` / `DAPO`) + **mask truncated overlong rollouts**. |
| **DPO model starts emitting repetitive loops or broken syntax** | Simultaneous likelihood squeeze ($\log \pi(y_w)$ and $\log \pi(y_l)$ both falling) | Track $\log \pi_\theta(y_w)$ separately from margin $\Delta_w - \Delta_l$! | Add **NLL anchor (`RPO`)** $\alpha \mathcal{L}_{\text{NLL}}(y_w)$ ($\alpha = 0.2$) or switch to **IPO** / **Online DPO**. |
| **Model ignores `effort = off` and emits `<think>` anyway (or never thinks on `high`)** | Prefilled `<think>\n\n</think>\n\n` tokens were supervised (`target != -1`), or dataset lacked mixed effort modes | Token-level loss on positions right after `<\|im_start\|>assistant` | Fix `chat-encode` mask (`target = -1` on prefilled scaffold), audit with `sf_check`, and mix `off`/`low`/`high` rows (`~20/30/50%`). |
| **Model hallucinates `<tool_response>` instead of stopping at `</tool_call>`** | Tool response tokens were left unmasked (`target != -1`) or `</tool_call>` stop token was not configured | Non-zero supervised targets inside `<tool_response>` spans | Mask `<tool_response>...</tool_response>` strictly to `-1` and register `</tool_call>` / `<\|im_end\|>` stop tokens in rollout harness. |
| **High reward in RLVR, zero gain on held-out eval** | Verifier bug / reward hack (near-miss regex, empty test pass, or benchmark contamination) | Inspect 20 highest-reward rollouts manually; check `exposure_ledger` & `admit_checker` | Enforce Ch 281 `admit_checker(0, 1, 0)`, AST/compiler execution checks, and Ch 247 `exposure_admit`. |
| **NaN gradients in hybrid layers (`Gated DeltaNet` / `PLE` / `HC`)** | `BF16` accumulation in recurrent `dS`, `sqrt(|x|)` derivative singularity at `x = 0` in PLE signed-sqrt gate, or missing `z-loss` | Per-module gradient norm & first non-finite tensor index | Keep `S`, `dS`, RMSNorms, and router logits in **FP32**; clamp PLE signed-sqrt denominator $\sqrt{|x| + \epsilon}$ ($\epsilon = 10^{-6}$); enable `z-loss = 1e-5`. |
| **Domain SFT aced new task, general coding/math dropped 15 points** | Catastrophic forgetting from 100%-domain batches or excessive LR | Held-out base-skill `bpb` / accuracy (`SF_DRIFT_MAX`) | Mix `10–15%` general replay windows ([Ch 137](../../../books/psionic/ch137-continued-pretraining-and-task-adaptation.md)), switch to **MoE-LoRA**, or lower full-weight LR `3×`. |
| **Post-trained model works in BF16, degrades badly in `Q4_K_M` GGUF** | Weight outliers from zero weight decay / high LR blowing up 32-element block scales | Max per-channel weight kurtosis / `absmax` before vs. after tuning | Keep decoupled weight decay (`0.01–0.05`) on 2D matrices, merge bounded-norm LoRA, and calibrate importance matrix (`imatrix`) for sub-4-bit (`IQ2_XS`/`IQ4_XS`) exports. |
| **Serving `tok/s` drops 40% after post-training despite identical FLOPs** | `blk.40.nextn` MTP head left frozen while trunk shifted | `Qwen4TurnStats.mtp_accepted_total / mtp_drafted_total` | Run Stage 6 **Frozen-Trunk MTP Distillation** (`500–2,000` steps) or joint `L_trunk + 0.15 L_mtp` during SFT. |
| **Coding agent gains `+20%` in one harness, drops to `<5%` in another** | Single-harness action-format, context-compaction, or control-flow overfitting | Held-out cross-harness matrix (`OpenAgents Coder`, `OpenCode`, `Claude Code`, `Codex`) | Rotate harnesses per GRPO group (fixed within each group) + randomize tool schemas ([`agentic-harnesses-and-scale.md`](agentic-harnesses-and-scale.md)). |
| **Agentic RL peaks at step `50–500`, then held-out `pass@1` falls while train reward rises** | Train `max_tokens` (`16K`) > eval `max_tokens` (`4K`), or small-dataset overfitting | Truncated eval cell count; held-out checkpoint curve (`Qwen4` CyberDefense step 50 vs. 100) | Match train and eval `max_tokens` caps, gate checkpoints on held-out eval every `25–50` steps, and add gated tool-efficiency bonus (`<= 0.1`). |

---

## 9. Primary References & Companion Curriculum

- **Psionic Internal Authorities:** [`books/psionic/`](../../../books/psionic/SUMMARY.md) (`Ch 124`, `Ch 136–141`, `Ch 215`, `Ch 239–248`, `Ch 272–274`, `Ch 277–284`), [`psionic/docs/self-improvement.md`](../self-improvement.md), and [`psionic/docs/decisions.md`](../decisions.md).
- **Agentic Post-Training Curriculum & Surveys (2026):**
  - [A Curriculum for Post-Training Agents](https://huggingface.co/blog/huggingface/train-agents) & [Agent Terms Glossary: Model, Scaffolding, Harness](https://huggingface.co/blog/agent-glossary)
  - [Distillation in 2026: Off-Policy, On-Policy, MOPD, and Self-Distillation](https://huggingface.co/blog/sergiopaniego/distillation-2026)
  - [How Frontier Models Train on Outcomes in 2026 (`GRPO`, `DAPO`, `Dr.GRPO`, `GSPO`, `CISPO`)](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026)
  - [One Sandbox Per Rollout: RL Environments in 2026](https://huggingface.co/blog/sergiopaniego/rl-environments-2026) & [The Ultimate Guide to Multi-Harness RL](https://huggingface.co/spaces/FineEnvs/multi-harness-rl)
  - [Keep the Tokens Flowing: Lessons from 16 Open-Source Async RL Libraries](https://huggingface.co/blog/async-rl-training-landscape)
  - [Welcome Qwen 4: Architecture, Inference & TRL Harness-Adapter RL](https://huggingface.co/blog/qwen4)
