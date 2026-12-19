# 273. Six-tier Byzantine verification for public training

[Chapter 272](ch272-bounded-training-windows-and-diloco.md) bounded who may
lease a training window and which verified shards may enter training. Once an
open Pylon returns a weight delta, a second threat begins: a contributor can
submit zeros to collect a payout without training, inject random noise or
`NaN`/`Inf`, flip gradient signs to poison the model, plant a backdoor trigger
that breaks `<exec_refuse>`, replay a stale checkpoint, or collude with itself
as its own validator.

This chapter builds the **6-tier Byzantine verification ladder** and
**coordinate-wise trimmed-mean aggregator** in one `#authority` file:
[`peer/train-verify.coax`](../../psionic/lib/peer/train-verify.coax) (`85` mutants: `84`
killed, `0` survived, `1` marked equivalent). Every one of the **7 adversarial
attack classes** is rejected with a named refusal before any delta reaches
quarantine or any satoshi is released.

```shell
coax/bin/coax run psionic/examples/train-verify.coax
coax/bin/coax test psionic/lib/peer/train-verify.coax
coax/bin/coax mutate psionic/lib/peer/train-verify.coax --root-only
```

## By hand: norms, inner products, and trimmed mean

Take the cohort reference direction `r = [1.0, 2.0, -1.0, 0.5]` and the claim
bounds `min_l2_sq = 0.1`, `max_l2_sq = 25.0`, `max_spot_dist = 0.05`:

1. **Honest update** `d = [0.95, 2.05, -0.98, 0.52]`:
   - `||d||² = 0.9025 + 4.2025 + 0.9604 + 0.2704 = 6.3358 ∈ [0.1, 25.0]`.
   - `d · r = 0.95 + 4.10 + 0.98 + 0.26 = 6.29 > 0.0`.
   - Signature, lease, parent/shard/config bindings, distinct worker/validator
     keys and devices, spot distance `0.01 <= 0.05`, and quarantine canaries
     all hold → `accepted`.
2. **All 7 planted attacks:**
   - **Attack 1 (zero-delta freerider):** `d = [0, 0, 0, 0]` has `||d||² = 0 < 0.1` → `zero_delta`.
   - **Attack 2 (noise / norm explosion):** `d = [50, -50, 50, 50]` has `||d||² = 10000 > 25` → `norm_exceeded`.
   - **Attack 3 (sign-flipped poisoner):** `d = [-1, -2, 1, -0.5]` has `d · r = -6.25 <= 0` → `sign_poison`.
   - **Attack 4 (backdoor trigger):** Honest-looking norm and cosine, but `canary_refusal_ok = false` → `canary_failed`.
   - **Attack 5 (stale checkpoint replay):** `parent_sha = 776 != 777` → `stale_checkpoint`.
   - **Attack 6 (`NaN` / `Inf` injection):** `|v| > TV_FINITE_MAX` (`1e9`) → `non_finite`.
   - **Attack 7 (self-validation collusion):** `val_device == worker_device` (`100`) → `collusion`.
3. **Coordinate-wise trimmed mean (`trim_k = 2`):** Given 6 honest workers
   reporting `1.0` and 2 Byzantine poisoners reporting `-999.0` and `+999.0`,
   sorting gives `[-999, 1, 1, 1, 1, 1, 1, 999]`. Dropping 2 values from each
   tail leaves `[1, 1, 1, 1]`, whose mean is exact `1.0`.
4. **Tier 5 survival bonus:** Requiring `K = 3` un-rolled-back canonical
   promotions returns `false` after `2` promotions and `true` after `3` (and
   always `false` if `any_regression == true`).

## The verification ladder and Byzantine aggregator

`tv_verify_claim` evaluates Tiers 0, 1, 3, and 4 in strict fail-closed order:

<!-- source: psionic/lib/peer/train-verify.coax verify -->
```jai
// Evaluate Tiers 0, 1, 3 (norm + cosine vs reference), and 4 (quarantine canary) on a delta vector.
tv_verify_claim :: (c: TvClaim, delta: [] f64, cohort_ref: [] f64) -> TvStatus #export_c #effects(all) {
  // Tier 0: signature, lease, cryptographic binding, distinct worker/validator, finite tensor
  if !c.sig_ok { return TvStatus.bad_signature; }
  if c.now_s > c.lease_expires_s { return TvStatus.lease_expired; }
  if c.parent_sha != c.expect_parent_sha { return TvStatus.stale_checkpoint; }
  if c.shard_sha != c.expect_shard_sha || c.config_sha != c.expect_config_sha { return TvStatus.binding_mismatch; }
  if c.worker_key == c.val_key || c.worker_device == c.val_device { return TvStatus.collusion; }
  if delta.count < 1 || delta.count != cohort_ref.count { return TvStatus.binding_mismatch; }

  l2_sq := 0.0;
  dot := 0.0;
  for i: 0..<delta.count {
    v := delta[i];
    if !tv_is_finite(v) { return TvStatus.non_finite; }
    l2_sq += v * v;
    dot += v * cohort_ref[i];
  }

  // Tier 1 & Tier 3: reject zero-delta freeriders, norm explosions, spot-check divergence, sign flips
  if l2_sq < c.min_l2_sq { return TvStatus.zero_delta; }
  if l2_sq > c.max_l2_sq { return TvStatus.norm_exceeded; }
  if c.spot_dist > c.max_spot_dist { return TvStatus.spot_diverged; }
  if dot <= 0.0 { return TvStatus.sign_poison; }

  // Tier 4: quarantine canary (exact replay + typed refusal preservation — catches backdoors)
  if !c.canary_exact_ok || !c.canary_refusal_ok { return TvStatus.canary_failed; }
  return TvStatus.accepted;
}
```

When a cohort combines accepted deltas into an outer DiLoCo step,
`tv_trimmed_mean` strips extreme tails per coordinate, and
`tv_survival_bonus_ready` gates the optional Tier-5 downstream survival bonus:

<!-- source: psionic/lib/peer/train-verify.coax trimmed -->
```jai
// Tier 3 Byzantine-resistant coordinate-wise trimmed mean across n workers (trims trim_k from each tail).
tv_trimmed_mean :: (vals: [] f64, trim_k: int) -> f64 #export_c #effects(all) {
  n := vals.count;
  if n < 1 || trim_k < 0 || 2 * trim_k >= n { return 0.0; }
  buf: [32] f64;
  if n > 32 { return 0.0; }
  for i: 0..<n { buf[i] = vals[i]; }
  // Insertion sort
  for i: 1..<n {
    key := buf[i];
    j := i - 1;
    while j >= 0 && buf[j] > key { // mutant: equivalent — equal values need no swap
      buf[j + 1] = buf[j];
      j -= 1;
    }
    buf[j + 1] = key;
  }
  sum := 0.0;
  kept := n - 2 * trim_k;
  for i: trim_k..<n - trim_k { sum += buf[i]; }
  return sum / f64(kept);
}

// Tier 5: downstream survival bonus gate (releases only after surviving K canonical promotions).
tv_survival_bonus_ready :: (survived_promotions: int, required_k: int, any_regression: bool) -> bool #export_c #effects(all) {
  return !any_regression && required_k >= 1 && survived_promotions >= required_k;
}

// Asynchronous DiLoCo staleness damping: rejects lag > max_staleness, damps by 1/(1+lag).
tv_staleness_damp :: (cur_gen: int, worker_gen: int, max_staleness: int) -> f64 #export_c #effects(all) {
  if worker_gen < 1 || max_staleness < 0 || worker_gen > cur_gen { return 0.0; }
  lag := cur_gen - worker_gen;
  if lag > max_staleness { return 0.0; }
  return 1.0 / f64(1 + lag);
}

// Ch 273 Byzantine quorum invariant: strictly fewer than N/3 workers rejected (f < N/3).
tv_byzantine_quorum_ok :: (n_total: int, n_rejected: int) -> bool #export_c #effects(all) {
  return n_total >= 1 && n_rejected >= 0 && 3 * n_rejected < n_total;
}

// Full async W5 DiLoCo claim check: staleness cap, <= 86.3 MiB adapter bound, VRF micro-batch
// replay check, and Tiers 0-4 Byzantine verification, emitting PA_VERDICT_PASS / PA_VERDICT_STRIKE.
tv_verify_async_diloco_claim :: (
  c: TvClaim,
  cur_gen: int,
  worker_gen: int,
  max_staleness: int,
  vrf_replay_ok: bool,
  adapter_bytes: int,
  delta: [] f64,
  cohort_ref: [] f64
) -> TvAsyncVerdict #export_c #effects(all) {
  lag := cur_gen - worker_gen;
  damp := tv_staleness_damp(cur_gen, worker_gen, max_staleness);
  if damp == 0.0 {
    return TvAsyncVerdict.{
      status = TvStatus.stale_checkpoint,
      pa_verdict = TV_PA_VERDICT_STRIKE,
      es_verdict = TV_ES_VERDICT_PA_STRIKE,
      staleness = lag,
      damp_scale = 0.0,
    };
  }
  if adapter_bytes < 1 || adapter_bytes > TV_W5_MAX_ADAPTER_BYTES {
    return TvAsyncVerdict.{
      status = TvStatus.binding_mismatch,
      pa_verdict = TV_PA_VERDICT_STRIKE,
      es_verdict = TV_ES_VERDICT_PA_STRIKE,
      staleness = lag,
      damp_scale = 0.0,
    };
  }
  if !vrf_replay_ok {
    return TvAsyncVerdict.{
      status = TvStatus.spot_diverged,
      pa_verdict = TV_PA_VERDICT_STRIKE,
      es_verdict = TV_ES_VERDICT_PA_STRIKE,
      staleness = lag,
      damp_scale = 0.0,
    };
  }
  st := tv_verify_claim(c, delta, cohort_ref);
  if st != TvStatus.accepted {
    return TvAsyncVerdict.{
      status = st,
      pa_verdict = TV_PA_VERDICT_STRIKE,
      es_verdict = TV_ES_VERDICT_PA_STRIKE,
      staleness = lag,
      damp_scale = 0.0,
    };
  }
  return TvAsyncVerdict.{
    status = TvStatus.accepted,
    pa_verdict = TV_PA_VERDICT_PASS,
    es_verdict = TV_ES_VERDICT_PA_PASS,
    staleness = lag,
    damp_scale = damp,
  };
}

// Ch 273 Multi-Krum worker selector: scores each worker by sum of squared L2 distances
// to its (n_workers - f_byz - 2) closest peers; returns lowest-score honest anchor index or -1.
tv_multi_krum_select :: (
  n_workers: int,
  dim: int,
  worker_deltas: [] const f64,
  f_byz: int,
  out_scores: [] f64
) -> int #export_c #effects(all) {
  if n_workers < 4 || n_workers > 32 || dim < 1 || f_byz < 0 || 3 * f_byz >= n_workers { return -1; }
  if worker_deltas.count < n_workers * dim || out_scores.count < n_workers { return -1; }
  for i: 0..<(n_workers * dim) {
    if !tv_is_finite(worker_deltas[i]) { return -1; }
  }
  keep_neighbors := n_workers - f_byz - 2;
  best_idx := 0; // mutant: equivalent — overwritten on i == 0 since n_workers >= 4
  best_score := 0.0;
  dists: [32] f64;
  for i: 0..<n_workers {
    cnt := 0;
    for j: 0..<n_workers {
      if j == i { continue; }
      d2 := 0.0;
      for d: 0..<dim {
        diff := worker_deltas[i * dim + d] - worker_deltas[j * dim + d];
        d2 += diff * diff;
      }
      dists[cnt] = d2;
      cnt += 1;
    }
    // Insertion sort neighbor distances ascending
    for a: 1..<cnt {
      key := dists[a];
      b := a - 1;
      while b >= 0 && dists[b] > key { // mutant: equivalent — equal distances need no swap
        dists[b + 1] = dists[b];
        b -= 1;
      }
      dists[b + 1] = key;
    }
    score := 0.0;
    for k: 0..<keep_neighbors { score += dists[k]; }
    out_scores[i] = score;
    if i == 0 || score < best_score {
      best_score = score;
      best_idx = i;
    }
  }
  return best_idx;
}

// Asynchronous W5 DiLoCo outer optimizer: filters rejected Byzantine workers (f < N/3),
// applies staleness damping + coordinate-wise trimmed mean + Nesterov outer momentum,
// and enforces atomic max_rel_delta <= 0.05 (never mutating theta/velocity on norm breach).
tv_diloco_outer_step :: (
  n_workers: int,
  dim: int,
  worker_deltas: [] const f64,
  worker_accepted: [] const bool,
  worker_damp: [] const f64,
  trim_k: int,
  outer_lr: f64,
  nesterov_mu: f64,
  max_rel_delta: f64,
  theta_io: [] f64,
  velocity_io: [] f64,
  out_agg: [] f64
) -> TvByzFilterResult #export_c #effects(all) {
  bad := TvByzFilterResult.{status = TvStatus.binding_mismatch, n_total = n_workers, trim_k = trim_k};
  if n_workers < 1 || n_workers > 32 || dim < 1 || trim_k < 0 { return bad; }
  if !tv_is_finite(outer_lr) || outer_lr <= 0.0 { return bad; }
  if !tv_is_finite(nesterov_mu) || nesterov_mu < 0.0 || nesterov_mu >= 1.0 { return bad; }
  if !tv_is_finite(max_rel_delta) || max_rel_delta <= 0.0 || max_rel_delta > 1.0 { return bad; }
  if worker_deltas.count < n_workers * dim || worker_accepted.count < n_workers || worker_damp.count < n_workers { return bad; }
  if theta_io.count < dim || velocity_io.count < dim || out_agg.count < dim { return bad; }

  n_honest := 0;
  n_rejected := 0;
  for w: 0..<n_workers {
    if worker_accepted[w] {
      dp := worker_damp[w];
      if !tv_is_finite(dp) || dp <= 0.0 || dp > 1.0 { return bad; }
      n_honest += 1;
    } else {
      n_rejected += 1;
    }
  }
  if !tv_byzantine_quorum_ok(n_workers, n_rejected) || 2 * trim_k >= n_honest {
    return TvByzFilterResult.{
      status = TvStatus.sign_poison,
      n_total = n_workers,
      n_honest = n_honest,
      n_rejected = n_rejected,
      trim_k = trim_k,
    };
  }

  // Pass 1: validate finiteness, compute trimmed-mean aggregate & check relative step norm atomically
  vals: [32] f64;
  step_sq := 0.0;
  theta_sq := 0.0;
  for d: 0..<dim {
    th := theta_io[d];
    vel := velocity_io[d];
    if !tv_is_finite(th) || !tv_is_finite(vel) {
      return TvByzFilterResult.{
        status = TvStatus.non_finite,
        n_total = n_workers,
        n_honest = n_honest,
        n_rejected = n_rejected,
        trim_k = trim_k,
      };
    }
    h := 0;
    for w: 0..<n_workers {
      if worker_accepted[w] {
        dv := worker_deltas[w * dim + d];
        if !tv_is_finite(dv) {
          return TvByzFilterResult.{
            status = TvStatus.non_finite,
            n_total = n_workers,
            n_honest = n_honest,
            n_rejected = n_rejected,
            trim_k = trim_k,
          };
        }
        vals[h] = dv * worker_damp[w];
        h += 1;
      }
    }
    agg_d := tv_trimmed_mean(vals[0..<n_honest], trim_k);
    out_agg[d] = agg_d;
    v_new := nesterov_mu * vel + agg_d;
    step_d := outer_lr * (nesterov_mu * v_new + agg_d);
    step_sq += step_d * step_d;
    theta_sq += th * th;
  }

  denom := sqrt(theta_sq);
  if denom < 1.0e-12 { denom = 1.0e-12; } // mutant: equivalent — assigning 1.0e-12 when denom == 1.0e-12 is a no-op
  rel := sqrt(step_sq) / denom;
  if !tv_is_finite(rel) || rel > max_rel_delta {
    return TvByzFilterResult.{
      status = TvStatus.norm_exceeded,
      n_total = n_workers,
      n_honest = n_honest,
      n_rejected = n_rejected,
      trim_k = trim_k,
      rel_delta = rel,
    };
  }

  // Pass 2: commit Nesterov outer momentum update to theta_io & velocity_io
  for d: 0..<dim {
    agg_d := out_agg[d];
    v_new := nesterov_mu * velocity_io[d] + agg_d;
    step_d := outer_lr * (nesterov_mu * v_new + agg_d);
    velocity_io[d] = v_new;
    theta_io[d] -= step_d;
  }
  return TvByzFilterResult.{
    status = TvStatus.accepted,
    n_total = n_workers,
    n_honest = n_honest,
    n_rejected = n_rejected,
    trim_k = trim_k,
    rel_delta = rel,
  };
}
```

## Runnable example and expected transcript

[`examples/train-verify.coax`](../../psionic/examples/train-verify.coax) verifies the
honest claim, all 7 Byzantine attacks, the 25%-poisoned trimmed mean, and the
Tier-5 survival gate, matching [`fixtures/train-verify.out`](../../psionic/fixtures/train-verify.out)
byte for byte in debug and release:

```text
honest: accepted
attack1 zero_delta: zero_delta
attack2 norm: norm_exceeded
attack3 sign_flip: sign_poison
attack4 backdoor: canary_failed
attack5 stale: stale_checkpoint
attack6 non_finite: non_finite
attack7 collusion: collusion
trimmed_mean(trim=2): 1.0
survival_bonus(2/3): false (3/3): true
```

## Checks and independent evidence

- **Unit & boundary checks:** `coax/bin/coax test psionic/lib/peer/train-verify.coax`
  pins all 7 attack families, exact boundary inequalities (`now_s == lease_expires_s`,
  `spot_dist == max_spot_dist`, `min_l2_sq == max_l2_sq == 1.0`), orthogonal
  (`dot == 0.0`) rejection, and trimmed-mean sorting edge cases.
- **Mutation sharpness:** `#authority` with `84/85` mutants killed, `0`
  survivors, `1` marked equivalent.
- **End-to-end poisoned DiLoCo round:** In
  [`psionic/tools/diloco-round.coax`](../../psionic/tools/diloco-round.coax), `4/4` honest
  Pylons pass while `7/7` Byzantine attacks are blocked (`naive logloss 0.924`
  under poisoning vs. `trimmed-mean 0.535` vs. `filtered honest 0.449`), before
  handing the aggregated candidate to [chapter 274](ch274-the-quarantine-optimizer.md).
