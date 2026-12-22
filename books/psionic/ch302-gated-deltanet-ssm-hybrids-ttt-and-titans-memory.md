# 302. Gated DeltaNet, SSM hybrids, TTT layers and Titans neural memory

> **Status: unimplemented — design draft.** This chapter deepens
> [chapter 42](ch042-deltanet-in-chunks.md),
> [chapter 277](ch277-differentiate-gated-deltanet-and-nope-blocks.md), and
> [chapter 300](ch300-attention-variants-ssm-hybrids-and-long-context.md) into
> the complete WY chunkwise parallel derivation for Gated DeltaNet, Mamba-2
> structured state-space duality (SSD), RWKV-7 generalized delta transitions,
> `3:1`/`7:1` hybrid interleaving with NoPE/YaRN full attention, YaRN
> wavelength ramp derivations, and mini-batch parallel Test-Time Training (TTT)
> and Titans neural long-term memory modules. No new multi-billion-parameter
> hybrid pretraining run is qualified here.

Softmax attention remembers every token verbatim at $O(T)$ decode memory cost.
Recurrent linear-attention and SSM layers compress history into a **fixed-size
fast-weight memory** $S_t \in \mathbb{R}^{d_k \times d_v}$ with $O(1)$ decode
memory — but naive additive linear attention ($S_t = S_{t-1} + v_t k_t^\top$)
fails catastrophically on associative recall once more than $d_k$ keys collide!
Modern recurrent layers solve memory interference through two ideas: **selective
erasure + error-correcting delta updates** (Gated DeltaNet / RWKV-7) and
**nonlinear inner-loop gradient memory** (TTT / Titans).

## 1. Gated DeltaNet: recurrent rule and exact WY chunkwise parallelization

At step $t$, Gated DeltaNet receives L2-normalized key $k_t \in \mathbb{R}^{d_k}$,
value $v_t \in \mathbb{R}^{d_v}$, query $q_t \in \mathbb{R}^{d_k}$, scalar
forgetting gate $\alpha_t \in (0, 1)$, and writing step size $\beta_t \in (0, 1)$
(or $(0, 2)$ for negative eigenvalues / Householder reflections!), updating
matrix state $S_t$:

$$S_t = S_{t-1} \underbrace{\left(\alpha_t (I - \beta_t k_t k_t^\top)\right)}_{\text{decay + Householder erase}} + \beta_t v_t k_t^\top, \qquad o_t = S_t^\top q_t$$

Notice the exact intuition: before writing $v_t$ at address $k_t$, it first
**reads** the stale value $S_{t-1}^\top k_t$, computes the prediction error
$(v_t - \alpha_t S_{t-1}^\top k_t)$, and performs one step of online gradient
descent on $\|S^\top k_t - v_t\|_2^2$!

**WY-representation chunkwise parallel form (critical for Tensor Cores):**
Unrolling $C = 64$ sequential Householder updates naively is slow and sequential.
Because a product of $C$ rank-1 updates $\prod_{i=1}^C (I - \beta_i k_i k_i^\top)$
can be rewritten in **compact WY form** as $I - W_C U_C^\top$ via a tiny
$C \times C$ strictly lower-triangular linear solve:

1. Compute cumulative log-decay $\gamma_i = \sum_{j=1}^i \log \alpha_j$ within
   each chunk of length $C = 64$.
2. Form the $C \times C$ unit lower-triangular matrix $T$ with off-diagonal
   entries $T_{ij} = \beta_i \exp(\gamma_i - \gamma_j) (k_i^\top k_j)$ for
   $i > j$, and invert $A = (I + T)^{-1}$ (tiny `64×64` forward substitution in
   registers/SRAM!).
3. Compute chunk pseudo-keys and pseudo-values via dense GEMMs:
   $$W = A (\text{diag}(\beta \cdot e^\gamma) K), \qquad U = A (\text{diag}(\beta) V)$$
4. **Inter-chunk state recurrence** (only $T / C$ matrix steps across the whole
   sequence!):
   $$S_{[r+1]} = e^{\gamma_C} S_{[r]} + \left(U_{[r]} - W_{[r]} S_{[r]}\right)^\top \left(\text{diag}(e^{\gamma_C - \gamma}) K_{[r]}\right)$$
5. **Intra-chunk output** (100% Tensor Core GEMMs, zero state materialization!):
   $$O_{[r]} = \left(\text{diag}(e^\gamma) Q_{[r]}\right) S_{[r]} + \left(\left(Q_{[r]} K_{[r]}^\top\right) \odot M_{\text{causal}} \odot \Gamma\right) \left(U_{[r]} - W_{[r]} S_{[r]}\right)$$

This turns a nonlinear error-correcting recurrence into **dense `64×64` GEMMs**
that saturate Hopper/Blackwell Tensor Cores at `> 70%` MFU while requiring
strictly $O(d_k d_v)$ state per decode token!

## 2. Mamba-2 SSD duality and RWKV-7 generalized state transitions

- **Mamba-2 (Structured State Space Duality):** Proves that a selective SSM
  with scalar-times-identity transition $A_t = a_t I$ is algebraically identical
  to **semiseparable masked linear attention** $Y = (L \odot Q K^\top) V$ where
  $L_{ij} = \prod_{k=j+1}^i a_k$. Partitioning $L$ into diagonal `64×64` dense
  blocks and off-diagonal low-rank inter-chunk state passes yields the exact
  same Tensor-Core chunking efficiency as Gated DeltaNet with slightly simpler
  (non-delta) additive updates.
- **RWKV-7 (Goose):** Replaces scalar decay $\alpha_t$ with a **vector-diagonal
  channel decay** $w_t \in (0, 1)^d$ plus decoupled removal key $a_t$ and
  replacement key $b_t$:
  $S_t = S_{t-1}(\text{diag}(w_t) - a_t^\top b_t) + v_t^\top k_t$,
  allowing independent per-channel forgetting rates and rank-1 state-tracking
  rotations that overcome TC$^0$ regular-language limits of standard attention.

## 3. Hybrid interleaving (`3:1` / `7:1`) and YaRN long-context scaling

Pure fixed-state models suffer a fundamental information-theoretic bottleneck:
a finite $d_k \times d_v$ matrix cannot losslessly store `100,000` arbitrary
random phone numbers. Interleaving **1 full attention layer every 3 to 7
Gated DeltaNet / Mamba-2 layers** (as in Olmicro [chapter 275](ch275-olmicro-architecture-and-pinning.md)
and Qwen/Nemotron hybrids) gives the best of both worlds:
- Recurrent layers compress syntax, local reasoning, and medium-range state at
  $O(1)$ decode cost.
- Sparse global attention layers handle exact arbitrary-distance retrieval
  (cutting total KV cache by `4x–8x` vs. pure attention).
- **NoPE vs. YaRN on the attention layers:** Because preceding short-conv +
  Gated DeltaNet layers already encode rich relative position, the interleaved
  attention layers can use **NoPE** (zero rotary drift to `1M+` tokens) or
  **YaRN** RoPE scaling.

**Exact YaRN wavelength ramp (for RoPE extension factor $s = L_{\text{target}} / L_{\text{orig}}$):**
For rotary pair index $i$ with angular frequency $\theta_i = b^{-2i/d}$ and
wavelength $\lambda_i = 2\pi / \theta_i$, define cycles completed over the
original context $r(i) = L_{\text{orig}} / \lambda_i$:

$$\gamma(r) = \begin{cases} 0 & r < \alpha \;\;(\text{low-freq: full linear interpolation } \theta_i / s) \\ 1 & r > \beta \;\;(\text{high-freq: keep untouched } \theta_i) \\ \dfrac{r - \alpha}{\beta - \alpha} & \alpha \le r \le \beta \;\;(\text{smooth ramp}) \end{cases}, \qquad \theta_i' = \left(1 - \gamma(r)\right)\frac{\theta_i}{s} + \gamma(r)\theta_i$$

with standard thresholds $(\alpha = 1, \beta = 32)$ and attention logit scale
$\sqrt{1/t} = 0.1 \ln(s) + 1$ so softmax entropy remains invariant across `8x–32x`
context extensions.

## 4. Test-Time Training (TTT) layers and Titans neural long-term memory

Gated DeltaNet stores memory in a **linear** matrix $W_t k_t$. **TTT-MLP** and
**Titans** upgrade the hidden state itself to a **nonlinear 2-layer MLP**
$f(k; W_t)$ whose weights $W_t$ are updated **during the forward pass** by
taking inner-loop gradient steps on a self-supervised associative loss:

$$\ell(W; k_t, v_t) = \left\|f(k_t; W) - v_t\right\|_2^2$$

- **Mini-batch parallel TTT (making inner-loop SGD Tensor-Core friendly):**
  Rather than updating $W_t$ sequentially after every single token, group
  tokens into mini-batches of size $b = 16$–$64$, evaluate all $b$ gradients
  in parallel against the chunk-start weights $W_{[r]}$ (using causal prefix
  sums of per-token gradients for intra-chunk outputs), and apply one batched
  dual-form update $W_{[r+1]} = W_{[r]} - \eta \sum_{i \in r} \nabla_W \ell(W_{[r]}; k_i, v_i)$.
- **Titans (Surprise-Driven Momentum + Weight Decay Memory):** Adds two crucial
  stabilizers to TTT's inner loop:
  1. **Momentum ("past surprise"):** $S_t = \eta_t S_{t-1} - \theta_t \nabla_W \ell(W_{t-1}; k_t, v_t)$
     so a surprising entity keeps updating memory across adjacent explanatory tokens.
  2. **Adaptive weight decay (forgetting gate):** $W_t = (1 - \alpha_t) W_{t-1} + S_t$
     preventing memory overflow on multi-million-token streams.
  Combine Titans neural memory with short-window attention as **MAC** (Memory as
  Context), **MAG** (Memory as Gate), or **MAL** (Memory as Layer).

```jai
HybridBlockSchedule :: struct {
    total_layers:      u16;
    layer_kinds:       [128]enum u8 { GATED_DELTANET; MAMBA2; FULL_ATTN_NOPE; FULL_ATTN_YARN; TTT_TITANS; };
    chunk_size:        u16;   // C = 64 for WY / SSD / TTT mini-batch
    state_head_dim:    u16;   // d_k = d_v = 128
    short_conv_kernel: u8;    // causal depthwise conv kernel = 4 before recurrence
    yarn_scale:        f32;   // 1.0 in Stage 1, 8.0..32.0 in long-context Stage 2
}
```

## 5. Exact Coax WY unit-lower-triangular solver and TTT `grad-of-grad` math

Inside every Gated DeltaNet chunk of length $C = 64$, inverting $I + T$ (where
$T_{ij} = \beta_i \exp(\gamma_i - \gamma_j)(k_i^\top k_j)$ for $i > j$ and `0`
for $i \le j$) requires **zero pivots and zero divisions** because the diagonal
of $I + T$ is identically `1.0`! Writing $A = (I + T)^{-1}$, $(I + T) A = I$
gives the exact register/SRAM forward substitution (which on GPU tiles further
into four `16×16` Tensor Core sub-blocks via block-recursive inversion):

$$A_{ii} = 1, \qquad A_{ij} = -\sum_{m=j}^{i-1} T_{im} A_{mj} \quad (i > j)$$

```jai
// Exact C x C unit lower-triangular inverse A = (I + T)^-1 for WY Gated DeltaNet.
wy_invert_unit_tril :: (t_strict_low: []f32, c: int, a_out: []f32) {
    for i: 0..<c {
        for j: 0..<c { a_out[i * c + j] = ifx i == j then 1.0 else 0.0; }
        for j: 0..<i {
            acc: f32 = 0.0;
            for m: j..<i {
                acc += t_strict_low[i * c + m] * a_out[m * c + j];
            }
            a_out[i * c + j] = -acc;
        }
    }
}
```

**Outer-loop backpropagation through TTT / Titans inner-loop SGD (`grad-of-grad`):**
For linear TTT ($f(k; W) = W k$) over a mini-batch chunk $K, V \in \mathbb{R}^{b \times d}$
starting from chunk state $W_0$:
1. Inner residual: $R = K W_0^\top - V \in \mathbb{R}^{b \times d}$ (since
   $\nabla_W \frac{1}{2}\|W k_i - v_i\|_2^2 = (W k_i - v_i) k_i^\top$).
2. Parallel intra-chunk causal output for queries $Q \in \mathbb{R}^{b \times d}$
   with per-token inner step sizes $\eta \in \mathbb{R}^b$:
   $$O = Q W_0^\top - \left(\left(Q K^\top\right) \odot M_{\text{causal}}\right) \operatorname{diag}(\eta) R, \qquad W_1 = W_0 - R^\top \operatorname{diag}(\eta) K$$
   Notice the miracle: **in the dual form, $O$ and $W_1$ are pure matrix
   multiplications** in $(Q, K, V, W_0, \eta)$! Outer-loop backprop requires no
   exotic higher-order autograd engine — standard reverse-mode GEMM derivatives
   with respect to $R, Q, K, V, W_0, \eta$ compute the exact Hessian-vector
   products automatically in `O(b d^2)` FLOPs!

## Acceptance checks and independent evidence

- **WY chunkwise forward & backward exactness:** Gated DeltaNet chunkwise
  (`C = 64`) forward outputs and parameter gradients match naive step-by-step
  binary64 recurrence within `1e-6` across random `α_t ∈ (0.01, 0.99)` and
  `β_t ∈ (0, 2)` (verifying negative-eigenvalue stability).
- **Document-boundary state reset:** In packed multi-document sequences, state
  $S_t$ resets cleanly to `0` at every `doc_id` boundary inside the chunkwise
  kernel with `0.0` leakage across documents.
- **TTT / Titans inner-loop outer-gradient check:** Backpropagating outer-loop
  loss *through* the inner-loop gradient step (`grad-of-grad`) matches finite
  differences on all projection matrices (`W_K, W_V, W_Q, η_t, α_t`) within
  `1e-5`.
- **Hybrid `3:1` retrieval gate:** On a 32k needle-in-a-haystack benchmark, a
  `3:1` Gated DeltaNet + NoPE hybrid matches pure attention recall (`>= 96%`)
  at `4x` smaller KV cache.
