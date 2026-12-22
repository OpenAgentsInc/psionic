# 325. Frontier post-training at scale: GSPO with MoE Routing Replay, ATIF sandboxes and MOPD distillation

> **Status: unimplemented — design draft.**

## 1. Motivation: Why Small-Model Post-Training Breaks on 35B+ Hybrid Sparse MoEs

In [Chapters 136–141](ch136-supervised-conversations-and-tools.md) and [Chapter 281](ch281-zero-sft-rlvr-and-compiler-guided-post-training.md), we built exact CPU and single-GPU post-training loops for small dense and hybrid models: masked SFT, DPO, synchronous REINFORCE/GRPO rollouts, zero-initialized LoRA, and held-out probability distillation.

Scaling post-training to `35B–1T+` hybrid sparse Mixture-of-Experts models (`Qwen4-35B-A3B` on Cloud TPU `v6e`/`v5p`/`v7x` in [`psionic/lib/post-train/`](../../psionic/lib/post-train/); documented in [`psionic/docs/post-training/guide.md`](../../psionic/docs/post-training/guide.md) and [`agentic-harnesses-and-scale.md`](../../psionic/docs/post-training/agentic-harnesses-and-scale.md)) exposes four severe failure modes that never appear in dense 1B models:

1. **MoE Routing Flip Variance Explosion:** In a 40-layer, 256-expert top-8 MoE, a tiny parameter update $\theta_{\text{old}} \to \theta$ or a slight BF16 difference between the rollout engine and the FSDP/EP trainer flips discrete `top_k = 8` expert choices at dozens of layers—causing token-level importance ratios $\rho_t = \pi_\theta(y_t \mid s_t) / \pi_{\text{old}}(y_t \mid s_t)$ to spike by orders of magnitude even at step 1!
2. **Sequence-Length & Token-Level Clipping Bias:** Standard token-level PPO/GRPO normalizes by response length $|y_i|$ (penalizing concise correct proofs and rewarding rambling wrong traces) and clips individual outlier tokens while letting sequence likelihood drift unboundedly.
3. **Multi-Turn Agentic Context Compaction & Harness Lock-In:** Coding agents compact context windows, spawn sub-agents, and execute stateful shell commands inside containers; naive linear chat-transcript scraping produces corrupted, non-Markovian training rows.
4. **Specialist Catastrophic Forgetting:** Training one LoRA adapter sequentially on systems code, frontend UI, and formal math degrades earlier domains, whereas naive weight averaging blurs nonlinear MoE experts.

---

## 2. `GSPO` + MoE Routing Replay + `Keep Sampling Mask`

### 2.1 Group Sequence Policy Optimization (`GSPO`) and `Dr.GRPO`

Given prompt $x$ and a group of $G$ rollouts $\{y^{(1)}, \dots, y^{(G)}\}$ scored by deterministic verifiers $R_i \in \{0, 1\}$ (with correctness-gated efficiency tie-breakers), we first eliminate length bias via **unbiased group advantage centering** (`Dr.GRPO` / `DAPO` dynamic filtering of all-0 and all-1 groups):

$$A_i = R_i - \frac{1}{G}\sum_{j=1}^G R_j \qquad \text{(skip group if } \max_j R_j == \min_j R_j\text{)}$$

Instead of noisy per-token ratios $\rho_{i,t}$, **Group Sequence Policy Optimization (`GSPO`, `gspo-mopd.coax`)** defines the geometric length-normalized **sequence-level importance ratio** over assistant/tool-call action tokens $\mathcal{T}_i$ ($m_{i,t} = 1$, masking out environment/tool stdout $m_{i,t} = 0$):

$$s_i(\theta) = \exp\!\left(\frac{1}{|\mathcal{T}_i|} \sum_{t \in \mathcal{T}_i} \big(\log \pi_\theta(y_{i,t} \mid y_{i,<t}, x) - \log \pi_{\text{old}}(y_{i,t} \mid y_{i,<t}, x)\big)\right)$$

with asymmetric `DAPO`/`GSPO` clipping $(\epsilon_{\text{low}}, \epsilon_{\text{high}}) = (0.20, 0.28)$ and non-negative Schulman $k_3$ KL regularization against $\pi_{\text{ref}}$:

$$\mathcal{L}_{\text{GSPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \min\!\Big(s_i(\theta) A_i,\; \text{clip}\big(s_i(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}\big) A_i\Big) + \beta_{\text{KL}} D_{k_3}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

### 2.2 MoE Routing Replay (`Keep Routing`) and `Keep Sampling Mask`

To prevent discrete top-8 router flips between rollout generation and trainer backward passes from injecting artificial variance:
- **`Keep Routing` (MoE Routing Replay):** Every rollout trace records the exact uint8 expert IDs $E_{i,t}^{(\ell)} \in \{0, \dots, 255\}^8$ selected at every MoE layer $\ell$ under $\pi_{\text{old}}$. During the trainer's forward/backward pass, the router still computes differentiable gating weights $g_\theta(x_{i,t}^{(\ell)})[e]$ over those **exact recorded 8 experts $e \in E_{i,t}^{(\ell)}$** rather than re-running `argtopk`! Thus at $\theta = \theta_{\text{old}}$, rollout and trainer forward passes execute the exact same computational graph (`logprob_drift <= 1e-4`), and router logits still receive clean policy gradients.
- **`Keep Sampling Mask`:** When rollouts sample under `top_p` / `min_p` truncation, the trainer evaluates $\log \pi_\theta$ under the identical truncation support so truncated tail mass never masquerades as policy shift.
- **Mandatory FP32 Gated DeltaNet Recurrent State:** Both rollout worker and TPU backward pass maintain GDN state $S_t \in \mathbb{R}^{128 \times 128}$ in strict FP32 (`olmicro-rlvr.coax` / `tpu-qwen4.md`), refusing any batch whose step-0 rollout-vs-trainer logprob drift exceeds `max_drift`.

---

## 3. Wire-Level `ATIF` Call-DAG Capture and Rootless Sandbox Pools

Training an agent inside a single prompt template locks the model to one harness's system prompt and XML/JSON quirk. Psionic decouples agent rollouts from any single framework via two `#authority` components (`psionic/lib/post-train/trace-dag.coax` and `sandbox-pool.coax`):

1. **Wire-Level `ATIF` Call-DAG Reconstruction:** A transparent HTTP/SSE capture proxy records exact token IDs, per-token `model_version` stamps (for disaggregated async RL with truncated importance sampling `TIS`), reasoning `<think>` spans, and tool calls. When an agent compacts its context or spawns a sub-agent, `trace-dag.coax` splits the trajectory into linked **causal prefix segments** so the trainer never computes gradients across a synthetic compaction boundary as if the model had generated the summary in-place!
2. **Sub-Millisecond Rootless Sandbox Pools (`sandbox-pool.coax`):** Rollout verifiers run real compilers and test suites inside isolated per-rollout filesystems—using Linux rootless `overlayfs` (`<= 0.40 ms` reset across 32 concurrent workers) and macOS APFS `clonefile` (`<= 16.4 ms` reset)—with zero network egress and strict five-suite `ExposureLedger` decontamination ([Chapter 247](ch247-outcomes-become-training-rows.md)).

---

## 4. Multi-Teacher On-Policy Distillation (`MOPD`) and `blk.40` MTP Realignment

Once domain specialists (`systems/Coax`, `TypeScript/Effect`, `math/algorithms`) are trained via RLVR, merging their adapters linearly degrades routing sharpness. **Multi-Teacher On-Policy Distillation (`MOPD`, `distill.coax`)** consolidates $M$ specialist teachers into one student on **student-generated on-policy rollouts** (`GKD`):

$$\mathcal{L}_{\text{MOPD}}(\theta) = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} D_{\text{KL}}^{\text{top-}K+\text{tail}}\!\Big(\pi_{m^*(x)}(\cdot \mid y_{<t}, x) \;\Big\|\; \pi_\theta(\cdot \mid y_{<t}, x)\Big)$$

where only the domain-matched teacher's top-$K$ ($K = 128$) exact log-probabilities plus residual tail mass $p_{\text{tail}} = 1 - \sum_{k=1}^K p_{(k)}$ are transmitted (`~1 KiB/token` instead of `1 MiB/token` over `248,320` vocab!).

```jai
// Exact top-K + tail sparse KL divergence (modeled on psionic/lib/post-train/distill.coax)
sparse_topk_tail_kl :: (t_prob: []f64, s_prob: []f64) -> f64 {
    kl: f64 = 0.0;
    t_sum: f64 = 0.0;
    s_sum: f64 = 0.0;
    for i: 0..<t_prob.count {
        tp := t_prob[i];
        sp := s_prob[i];
        t_sum += tp;
        s_sum += sp;
        if tp > 1e-12 && sp > 1e-12 {
            kl += tp * (log(tp) - log(sp));
        }
    }
    t_tail := 1.0 - t_sum;
    s_tail := 1.0 - s_sum;
    if t_tail > 1e-12 && s_tail > 1e-12 {
        kl += t_tail * (log(t_tail) - log(s_tail));
    }
    return kl;
}
```

**Stage 6 Speculative Head Realignment (`mtp-align.coax`):** Post-training the 40-layer trunk shifts hidden representations $h^{(39)}$, silently dropping `blk.40.nextn` MTP (or `DFlash-2`) draft acceptance from `78%` to `< 45%` if the speculative head is left frozen! Freezing the newly consolidated trunk and running a brief `2%`-FLOP hidden-feature + top-128 KL alignment stage on `blk.40.nextn` restores full `65+ tok/s` local speculative speed before GGUF v3 / `--lora` Quarantine promotion ([Chapter 274](ch274-the-quarantine-optimizer.md)).

---

## 5. Promotion Gates and Verification Contract

Promoting this chapter from *design draft* to *implemented* requires a standalone `psionic/examples/` program verifying:
1. Exact numerical comparison of `GSPO` sequence-ratio gradients vs. finite differences, and proof that all-0 / all-1 reward groups produce exact zero gradient without `NaN` division.
2. Exact zero-divergence (`KL == 0.0`) and strict non-negativity (`KL >= 0.0`) of `sparse_topk_tail_kl` across edge-case tail masses, plus refusal when $\sum p_{\text{top-}K} > 1 + \epsilon$.
3. Toy 2-layer MoE rollout-vs-trainer test demonstrating how unpinned routing flips corrupt $\rho_t$ while `Keep Routing` preserves exact step-0 ratio `1.000000`.
