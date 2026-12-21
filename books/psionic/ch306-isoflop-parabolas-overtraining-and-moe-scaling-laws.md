# 306. IsoFLOP parabolas, over-training and MoE scaling laws

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 292](ch292-scaling-laws-isoflop-and-compute-allocation.md) into
> exact statistical fitting protocols for isoFLOP curves (log-quadratic
> parabolas, Huber regression, bootstrap confidence intervals), reconciling
> Kaplan vs. Chinchilla, lifecycle inference-optimal over-training laws,
> Broken Neural Scaling Laws (BNSL), MoE sparsity and granularity scaling
> surfaces, data-constrained multi-epoch half-lives, vocabulary/precision/context
> scaling laws, and synthetic-data model-collapse bounds. No live
> multi-million-GPU-hour scaling campaign is qualified here.

Extrapolating validation loss across 3–4 orders of magnitude in compute
($10^{19} \to 10^{23}$ FLOPs) is unforgiving: a 0.02 error in a fitted power-law
exponent or a mismatched learning-rate schedule at small scale can misallocate
tens of millions of dollars between model size $N$ and token count $D$. This
chapter turns scaling-law fitting into a strict, falsifiable numerical protocol.

## 1. Exact isoFLOP experimental design and statistical fitting

Direct nonlinear regression on $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$
is strongly non-convex and ill-conditioned: $(E, A, B, \alpha, \beta)$ trade
off along flat ridges, producing wildly unstable extrapolations from small
noise. **IsoFLOP profiling** separates the problem cleanly into two well-posed
1D regressions:

1. **Choose $M = 5$–$7$ log-spaced compute tiers:** e.g.
   $C_i \in \{10^{18}, 3\cdot 10^{18}, 10^{19}, 3\cdot 10^{19}, 10^{20}, 3\cdot 10^{20}\}$
   FLOPs (total sweep cost `< 2%` of a $10^{23}$-FLOP target run!).
2. **Hold every nuisance variable strictly invariant:**
   - Use $\mu$P / CompleteP ([chapter 304](ch304-mup-completep-wsd-schedules-and-critical-batch-size.md))
     so every $(N, D)$ point sits at its true optimal learning rate!
   - Use **exact FLOP accounting** $C = 6 N_{\text{non-emb}} D + 6 V d D + 12 L n_h d_h T D$
     (Kaplan's classic `0.73 / 0.27` vs. Chinchilla's `0.50 / 0.50` gap came
     largely from omitting embedding/head FLOPs and failing to decay cosine LR
     to the end of each horizon!).
   - Run **WSD cooldowns** ending cleanly at every measured token budget $D$
     (never read mid-cosine points!).
3. **Fit per-tier parabolas & bootstrap power laws:**
   At each fixed $C_i$, train `7–9` models spanning $D / N \in [5, 100]$ and fit
   a quadratic in log-parameter space via Huber loss ($\delta = 10^{-3}$):
   $$L(N \mid C_i) \approx a_i (\log N)^2 + b_i (\log N) + c_i \implies \log N^*(C_i) = -\frac{b_i}{2 a_i}$$
   *(Refuse any tier where $a_i \le 0$ or the minimum falls outside the interior
   of tested $N$ values — never extrapolate a parabola minimum outside its data
   bracket!)* Then regress $\log N^*(C_i) = a \log C_i + k_N$ and
   $\log D^*(C_i) = b \log C_i + k_D$ with `1,000` nonparametric bootstrap
   resamples to publish exact 95% confidence bands on target $(N^*, D^*, L^*)$.

```jai
IsoFlopFitReceipt :: struct {
    tier_count:          u8;
    compute_tiers:       [8]f64;
    n_star_per_tier:     [8]f64;
    l_star_per_tier:     [8]f64;
    exponent_a:          f64;    // N*(C) ~ C^a
    exponent_a_ci95_lo:  f64;
    exponent_a_ci95_hi:  f64;
    exponent_b:          f64;    // D*(C) ~ C^b (check a + b == 1.0)
    heldout_tier_err_n:  f64;    // relative error predicting largest held-out tier
    heldout_tier_err_l:  f64;    // absolute nat error predicting largest held-out tier
}
```

## 2. Inference-optimal over-training and lifecycle cost minimization

Chinchilla minimizes **training FLOPs $C_{\text{train}} = 6 N D$** alone. In
production, a model serves $D_{\text{inf}}$ inference tokens (`10T–500T` tokens
over its deployment life), where serving cost scales linearly in active
parameters $N_{\text{act}}$: $C_{\text{inf}} \approx 2 N_{\text{act}} D_{\text{inf}}$
(adjusted by hardware utilization ratio $\rho = \text{MFU}_{\text{train}} / \text{MFU}_{\text{serve}}$
since decode is memory-bandwidth bound!).

Minimize total dollar lifecycle cost subject to achieving target loss $L_0$:

$$\min_{N, D}\; c_{\text{train}} (6 N D) + c_{\text{serve}} (2 N D_{\text{inf}}) \quad \text{s.t.}\quad E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \le L_0$$

Taking the Lagrangian yields the exact optimal over-training shift: as
$D_{\text{inf}}$ grows from $0$ to $100\text{T}$, the economically optimal
token-to-parameter ratio $D / N$ rises from Chinchilla's `20` to **`200–2,000+`**
— trading `2x–3x` higher one-time pretraining spend for `5x–10x` cheaper
serving latency and cluster power for every subsequent user turn!

## 3. Multi-dimensional scaling surfaces: MoE, data limits, vocab, precision and context

1. **MoE sparsity & expert-granularity scaling:**
   Parameterize sparse MoE by active parameters $N_{\text{act}}$, total
   parameters $N_{\text{tot}}$, active fraction $\hat{N} = N_{\text{act}} / N_{\text{tot}}$,
   and granularity $G = d_{\text{ff,dense}} / d_{\text{ff,exp}}$. Loss follows:
   $$L(N_{\text{act}}, N_{\text{tot}}, G, D) = E + \left(\frac{A_0}{N_{\text{act}}^{\alpha_1} N_{\text{tot}}^{\alpha_2} G^{\alpha_3}}\right) + \frac{B}{D^\beta}$$
   Holding $N_{\text{act}}$ and $D$ fixed, increasing $N_{\text{tot}}$ and $G$
   delivers a clean **compute multiplier** of `2.5x–6x` over dense Transformers
   until HBM capacity or Expert-Parallel `AllToAll` latency saturates.
2. **Data-constrained multi-epoch scaling laws:**
   Given finite unique corpus tokens $U$ repeated $R_D = D / U - 1$ extra
   epochs (and parameter decay half-life $R_N^*$), effective unique tokens
   saturate smoothly as:
   $$D' = U + U R_D^* \left(1 - e^{-R_D / R_D^*}\right), \qquad R_D^* \approx 15$$
   Up to `4` epochs, $D' / D \ge 0.88$ (virtually fresh!). Above `16` epochs,
   marginal gain collapses; combine with code/math synthetic augmentation and
   higher weight decay/dropout when $U$ is tight.
3. **Vocabulary-size & precision-aware scaling laws:**
   - Optimal vocabulary $V^*(C)$ solves $\frac{\partial L}{\partial V} = 0$
     jointly with $C = (6 N_{\text{non-emb}} + 6 V d) \cdot (B_{\text{utf8}} / \rho(V))$
     in **bits-per-byte** (not per-token loss!).
   - **Precision-aware scaling:** At training precision $P$ bits (FP16, FP8,
     FP4), finite quantization bit-capacity degrades effective parameter count
     as $N_{\text{eff}}(N, P, D) = N \cdot \left(1 - e^{-P / \gamma_P}\right)$
     while extreme over-training ($D / N \gg 200$) increases weight entropy and
     makes models *more* sensitive to post-training quantization — explaining why
     over-trained models need cooldown QAT ([chapter 305](ch305-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md))!
4. **Broken Neural Scaling Laws (BNSL) & Synthetic Collapse Bounds:**
   - Use BNSL smooth piecewise power laws whenever curves cross a regime
     boundary (vocab saturation, long-context RoPE transition, data wall).
   - **Synthetic-data model collapse:** Pure replacement
     ($\mathcal{D}_{g+1} = \text{Synth}(\theta_g)$) drives variance $\to 0$ and
     causes irreversible tail collapse in `3–5` generations. **Accumulation**
     ($\mathcal{D}_{g+1} = \mathcal{D}_{\text{real}} \cup \bigcup_{k \le g} \mathcal{D}_{\text{synth}, k}$
     with fixed real-data floor $\ge 20\%$) **eliminates collapse** mathematically
     — and filtering synthetic data through an external exact verifier
     (compiler / math proof checker) shifts the irreducible floor $E$ strictly
     *downward*!

## Acceptance checks and independent evidence

- **Held-out 10x compute extrapolation:** Fitting isoFLOP parabolas on tiers
  $C_1..C_4$ predicts empirical $N^*(C_5)$ within `±15%` and $L^*(C_5)$ within
  `±0.02` nats on a held-out `10x` larger compute tier $C_5$, with the empirical
  point lying inside the 95% bootstrap band.
- **Data-constrained multi-epoch fit:** Fitting $R_D^*$ across `1, 2, 4, 8, 16`
  epoch runs on a bounded 50M-token fixture achieves $R^2 \ge 0.98$ on held-out
  BPB.
- **Synthetic accumulation vs. replacement check:** Over 5 recursive small-LM
  generations, pure replacement increases held-out real-data BPB monotonically,
  whereas `>= 25%` real accumulation + verifier filtering stays bounded and
  improves over generation 0.
