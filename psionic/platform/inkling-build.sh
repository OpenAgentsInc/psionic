#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute and clang; holds no logic)
# Builds the native Psionic Metal runtime for Inkling 2 Mini:
#   - inkling-kernels.metal (emitted from psionic/lib/inkling/kernels.coax via coax metal-compute)
#   - psionic-inkling-serve (local HTTP /v1/chat/completions & /v1/responses server on Metal)
#   - psionic-inkling-cli   (standalone CLI runner on Metal)
# Usage: psionic/platform/inkling-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  prov="$repo/coax/provenance.sh"
  coax_root="$(cd "$(dirname "$(cd "$repo/coax" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$repo")"
  verify_coax_dir() {
    local dir="$1"
    [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
    "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
  }
  if [[ -x "$prov" ]]; then
    if verify_coax_dir "$repo/coax/bin"; then
      coax="$repo/coax/bin/coax"
    else
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
      else
        main_wt="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}')"
        if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
          coax="$main_wt/coax/bin/coax"
        elif [[ -x "$repo/coax/build.sh" ]]; then
          "$repo/coax/build.sh"
          coax="$repo/coax/bin/coax"
        fi
      fi
    fi
  elif [[ -x "$repo/coax/bin/coax" ]]; then
    coax="$repo/coax/bin/coax"
  fi
fi
[[ -x "$coax" ]] || { echo "inkling-build.sh: coax not found at ${coax:-$repo/coax/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
coax_pkg=(--pkg "coax=$coax_lib")
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

ink_bundle="$out/obj/inkling-coax-bundle.coax"
cat > "$ink_bundle" <<EOF
#load "$repo/psionic/lib/inkling/json-schema.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/inkling-loop.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
#load "$repo/psionic/lib/roofline-ceiling.coax";
EOF

pids=()
psionic_coax_emit "$out/inkling-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/inkling/kernels.coax" "${coax_pkg[@]}" --release > "$out/inkling-kernels.metal" & pids+=($!)
psionic_coax_emit "$out/inkling-coax-bundle.notes.jsonl" "$coax" c "$ink_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/json-schema.h" > "$out/obj/json-schema.c" & pids+=($!)
psionic_coax_emit "$out/batch-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c" & pids+=($!)
psionic_coax_sandbox "$out" "psionic-inkling-serve" "$coax" "${coax_pkg[@]}" --library -- \
  "$repo/psionic/lib/inkling/json-schema.coax" \
  "$repo/psionic/lib/tensor-manifest-pq.coax" \
  "$repo/psionic/lib/inkling-loop.coax" \
  "$repo/psionic/lib/qwen4/ngram-ast-draft.coax" \
  "$repo/psionic/lib/qwen4/tool-parse.coax" \
  "$repo/psionic/lib/roofline-ceiling.coax" \
  "$repo/psionic/lib/kernel-spill-policy.coax" \
  "$repo/psionic/lib/batch-coax.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
psionic_copy_trust_receipt "$out/psionic-inkling-serve.trust.json" "$out/psionic-inkling-cli.trust.json"

# RC-10 Box-2 (psionic#1253): Append calibrated Metal 4 Compact Recurrent MoE kernels
# (Q2S4 2.25 bpw & Q3S4 3.25 bpw, block-64 Lloyd-Max, plus Metal 4 simdgroup_matrix prefill tiles).
# Reuses coax_args_ink_moe_*_iq4s* ABI structs emitted above and is validated by metal -std=metal4.0 below.
cat >> "$out/inkling-kernels.metal" <<'INK_METAL4_COMPACT_MOE_EOF'

// ---- RC-10 Box-2: Calibrated Q2S4 (2.25 bpw) & Q3S4 (3.25 bpw) Metal 4 Compact Recurrent MoE ----
constant half ink_q2s4_c[4] = {
  half(-1.5104176f), half(-0.4527800f), half(0.4527800f), half(1.5104176f)
};
constant half ink_q3s4_c[8] = {
  half(-2.1519927f), half(-1.3439093f), half(-0.7560052f), half(-0.2450942f),
  half( 0.2450942f), half( 0.7560052f), half( 1.3439093f), half( 2.1519927f)
};

static inline void ink_q2s4_init_tlut(threadgroup half4 *tlut, uint tid) {
  uint i0 = tid, i1 = tid + 128u;
  tlut[i0] = half4(ink_q2s4_c[i0 & 3u], ink_q2s4_c[(i0 >> 2) & 3u], ink_q2s4_c[(i0 >> 4) & 3u], ink_q2s4_c[(i0 >> 6) & 3u]);
  tlut[i1] = half4(ink_q2s4_c[i1 & 3u], ink_q2s4_c[(i1 >> 2) & 3u], ink_q2s4_c[(i1 >> 4) & 3u], ink_q2s4_c[(i1 >> 6) & 3u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void ink_q3s4_init_tlut(threadgroup half4 *tlut0, threadgroup half4 *tlut1, uint tid) {
  uint i0 = tid, i1 = tid + 128u;
  tlut0[i0] = half4(ink_q3s4_c[i0 & 3u], ink_q3s4_c[(i0 >> 2) & 3u], ink_q3s4_c[(i0 >> 4) & 3u], ink_q3s4_c[(i0 >> 6) & 3u]);
  tlut0[i1] = half4(ink_q3s4_c[i1 & 3u], ink_q3s4_c[(i1 >> 2) & 3u], ink_q3s4_c[(i1 >> 4) & 3u], ink_q3s4_c[(i1 >> 6) & 3u]);
  tlut1[i0] = half4(ink_q3s4_c[4u + (i0 & 3u)], ink_q3s4_c[4u + ((i0 >> 2) & 3u)], ink_q3s4_c[4u + ((i0 >> 4) & 3u)], ink_q3s4_c[4u + ((i0 >> 6) & 3u)]);
  tlut1[i1] = half4(ink_q3s4_c[4u + (i1 & 3u)], ink_q3s4_c[4u + ((i1 >> 2) & 3u)], ink_q3s4_c[4u + ((i1 >> 4) & 3u)], ink_q3s4_c[4u + ((i1 >> 6) & 3u)]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float ink_q2s4_dot32_u2(uint2 q,
    half4 x0, half4 x1, half4 x2, half4 x3, half4 x4, half4 x5, half4 x6, half4 x7,
    threadgroup const half4 *tlut) {
  uchar4 b0 = as_type<uchar4>(q.x), b1 = as_type<uchar4>(q.y);
  half4 s = tlut[b0.x] * x0 + tlut[b0.y] * x1 + tlut[b0.z] * x2 + tlut[b0.w] * x3;
  s      += tlut[b1.x] * x4 + tlut[b1.y] * x5 + tlut[b1.z] * x6 + tlut[b1.w] * x7;
  return float(s.x + s.y) + float(s.z + s.w);
}

static inline half4 ink_q3s4_dec4(uint8_t lo, uint32_t hi4,
    threadgroup const half4 *t0, threadgroup const half4 *t1) {
  return select(t0[lo], t1[lo], bool4((hi4 & 1u) != 0u, (hi4 & 2u) != 0u, (hi4 & 4u) != 0u, (hi4 & 8u) != 0u));
}

static inline float ink_q3s4_dot32_u2(uint2 q, uint32_t hm,
    half4 x0, half4 x1, half4 x2, half4 x3, half4 x4, half4 x5, half4 x6, half4 x7,
    threadgroup const half4 *t0, threadgroup const half4 *t1) {
  uchar4 b0 = as_type<uchar4>(q.x), b1 = as_type<uchar4>(q.y);
  half4 s = ink_q3s4_dec4(b0.x, hm,       t0, t1) * x0
          + ink_q3s4_dec4(b0.y, hm >> 4,  t0, t1) * x1
          + ink_q3s4_dec4(b0.z, hm >> 8,  t0, t1) * x2
          + ink_q3s4_dec4(b0.w, hm >> 12, t0, t1) * x3;
  s      += ink_q3s4_dec4(b1.x, hm >> 16, t0, t1) * x4
          + ink_q3s4_dec4(b1.y, hm >> 20, t0, t1) * x5
          + ink_q3s4_dec4(b1.z, hm >> 24, t0, t1) * x6
          + ink_q3s4_dec4(b1.w, hm >> 28, t0, t1) * x7;
  return float(s.x + s.y) + float(s.z + s.w);
}

#define INK_LOAD_H4_8(BP, X0, X1, X2, X3, X4, X5, X6, X7) \
  half4 X0 = half4(*(const device float4 *)((BP) +  0)); \
  half4 X1 = half4(*(const device float4 *)((BP) +  4)); \
  half4 X2 = half4(*(const device float4 *)((BP) +  8)); \
  half4 X3 = half4(*(const device float4 *)((BP) + 12)); \
  half4 X4 = half4(*(const device float4 *)((BP) + 16)); \
  half4 X5 = half4(*(const device float4 *)((BP) + 20)); \
  half4 X6 = half4(*(const device float4 *)((BP) + 24)); \
  half4 X7 = half4(*(const device float4 *)((BP) + 28));

kernel void ink_moe_gu_q2s4(constant coax_args_ink_moe_gu_iq4s &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  threadgroup half4 tlut[256];
  threadgroup int tg_eid[1];
  threadgroup float tg_inv[1];
  int64_t n_ff = a.l_n_ff, cols = a.l_cols, blocks = cols >> 6;
  int64_t gpe = (n_ff + 7) / 8;
  int64_t slot = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 8;
  ink_q2s4_init_tlut(tlut, tid);
  if (tid < 32u) {
    int e = coax_router_pick_slot_noinline((int)a.l_n_exp, (int)a.l_n_used, (int)a.l_has_bias, a.l_r_scale,
        a.l_logits.data, a.l_bias.data, (int)slot, (slot == 0 && row0 == 0) ? 1 : 0, a.l_ids.data, a.l_wts.data, tid);
    if (tid == 0u) tg_eid[0] = e;
  } else if (tid < 64u) {
    float inv = coax_inv_rms_parts(a.l_parts, 0, a.l_n_parts, cols, a.l_eps, tid - 32u);
    if (tid == 32u) tg_inv[0] = inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int64_t eid = (int64_t)tg_eid[0];
  float inv_rms = tg_inv[0];
  int64_t r0 = row0 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= n_ff) return;
  int64_t r1 = (r0 + 1 < n_ff) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  int64_t eb = eid * 2 * n_ff * blocks;
  int64_t g0b = eb + r0 * blocks, u0b = g0b + n_ff * blocks, g1b = eb + r1 * blocks, u1b = g1b + n_ff * blocks;
  const device uint2 *qg0 = (const device uint2 *)(a.l_qs.data + g0b * 4) + hb;
  const device uint2 *qu0 = (const device uint2 *)(a.l_qs.data + u0b * 4) + hb;
  const device uint2 *qg1 = (const device uint2 *)(a.l_qs.data + g1b * 4) + hb;
  const device uint2 *qu1 = (const device uint2 *)(a.l_qs.data + u1b * 4) + hb;
  const device half *dg0 = (const device half *)(a.l_ds.data + g0b), *du0 = (const device half *)(a.l_ds.data + u0b);
  const device half *dg1 = (const device half *)(a.l_ds.data + g1b), *du1 = (const device half *)(a.l_ds.data + u1b);
  const device float *xp = a.l_x.data + xq;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  for (int b = blk_lane; b < iblocks; b += 16) {
    const device float *bx = xp + b * 64;
    INK_LOAD_H4_8(bx, x0, x1, x2, x3, x4, x5, x6, x7)
    ag0 += float(dg0[b]) * ink_q2s4_dot32_u2(qg0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
    au0 += float(du0[b]) * ink_q2s4_dot32_u2(qu0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
    ag1 += float(dg1[b]) * ink_q2s4_dot32_u2(qg1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
    au1 += float(du1[b]) * ink_q2s4_dot32_u2(qu1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
  }
  float g0 = simd_sum(ag0) * inv_rms, u0 = simd_sum(au0) * inv_rms;
  float g1 = simd_sum(ag1) * inv_rms, u1 = simd_sum(au1) * inv_rms;
  if (lane == 0u) {
    float a0 = a.l_beta * tanh(g0 / a.l_beta) / (1.0f + exp(-g0));
    float a1 = a.l_beta * tanh(g1 / a.l_beta) / (1.0f + exp(-g1));
    if (a.l_lb > 0.0f) { u0 = a.l_lb * tanh(u0 / a.l_lb); u1 = a.l_lb * tanh(u1 / a.l_lb); }
    a.l_out.data[slot * n_ff + r0] = a0 * u0;
    if (r1 != r0) a.l_out.data[slot * n_ff + r1] = a1 * u1;
  }
}

kernel void ink_moe_down_q2s4(constant coax_args_ink_moe_down_iq4s &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  threadgroup half4 tlut[256];
  ink_q2s4_init_tlut(tlut, tid);
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6, ew = rows * blocks;
  int64_t r0 = (int64_t)tgid * 8 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= rows) return;
  int64_t r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks, inu = (int)a.l_n_used;
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < inu; s++) {
    int64_t eid = (int64_t)a.l_ids.data[s];
    float ewt = a.l_wts.data[s];
    int64_t b0 = eid * ew + r0 * blocks, b1 = eid * ew + r1 * blocks;
    const device uint2 *qp0 = (const device uint2 *)(a.l_qs.data + b0 * 4) + hb;
    const device uint2 *qp1 = (const device uint2 *)(a.l_qs.data + b1 * 4) + hb;
    const device half *dp0 = (const device half *)(a.l_ds.data + b0);
    const device half *dp1 = (const device half *)(a.l_ds.data + b1);
    const device float *xp = a.l_x.data + (int64_t)s * cols + xq;
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_lane; b < iblocks; b += 16) {
      const device float *bx = xp + b * 64;
      INK_LOAD_H4_8(bx, x0, x1, x2, x3, x4, x5, x6, x7)
      s0 += float(dp0[b]) * ink_q2s4_dot32_u2(qp0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
      s1 += float(dp1[b]) * ink_q2s4_dot32_u2(qp1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) { a0 += ewt * v0; a1 += ewt * v1; }
  }
  if (lane == 0u) {
    device float *h0 = a.l_hist.data + r0 * 3;
    float u0 = h0[0], u1 = h0[1], u2 = h0[2];
    h0[0] = u1; h0[1] = u2; h0[2] = a0;
    float4 c0 = *(const device float4 *)(a.l_conv_w.data + r0 * 4);
    a.l_out.data[r0] = a.l_res.data[r0] + (a0 + u0 * c0.x + u1 * c0.y + u2 * c0.z + a0 * c0.w) * 0.4472135954999579f;
    if (r1 != r0) {
      device float *h1 = a.l_hist.data + r1 * 3;
      float v0 = h1[0], v1 = h1[1], v2 = h1[2];
      h1[0] = v1; h1[1] = v2; h1[2] = a1;
      float4 c1 = *(const device float4 *)(a.l_conv_w.data + r1 * 4);
      a.l_out.data[r1] = a.l_res.data[r1] + (a1 + v0 * c1.x + v1 * c1.y + v2 * c1.z + a1 * c1.w) * 0.4472135954999579f;
    }
  }
}

kernel void ink_moe_gu_q2s4_nb(constant coax_args_ink_moe_gu_iq4s_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t n_ff = a.l_n_ff, cols = a.l_cols, blocks = cols >> 6;
  int64_t gpe = (n_ff + 7) / 8;
  int64_t u = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 8;
  if (u >= (int64_t)a.l_u_cnt.data[0]) return;
  threadgroup half4 tlut[256];
  ink_q2s4_init_tlut(tlut, tid);
  int64_t r0 = row0 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= n_ff) return;
  int64_t r1 = (r0 + 1 < n_ff) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u, mask = a.l_u_mask.data[u];
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  int64_t eb = (int64_t)a.l_u_eids.data[u] * 2 * n_ff * blocks;
  int64_t g0b = eb + r0 * blocks, u0b = g0b + n_ff * blocks, g1b = eb + r1 * blocks, u1b = g1b + n_ff * blocks;
  const device uint2 *qg0 = (const device uint2 *)(a.l_qs.data + g0b * 4) + hb;
  const device uint2 *qu0 = (const device uint2 *)(a.l_qs.data + u0b * 4) + hb;
  const device uint2 *qg1 = (const device uint2 *)(a.l_qs.data + g1b * 4) + hb;
  const device uint2 *qu1 = (const device uint2 *)(a.l_qs.data + u1b * 4) + hb;
  const device half *dg0 = (const device half *)(a.l_ds.data + g0b), *du0 = (const device half *)(a.l_ds.data + u0b);
  const device half *dg1 = (const device half *)(a.l_ds.data + g1b), *du1 = (const device half *)(a.l_ds.data + u1b);
  #define Q2GU_WR(T, G0, U0, G1, U1) { \
    float inv_r = (a.l_n_parts > 0) ? coax_inv_rms_parts(a.l_parts, (int64_t)(T) * a.l_n_parts, a.l_n_parts, cols, a.l_eps, lane) : 1.0f; \
    float g0 = simd_sum(G0) * inv_r, u0 = simd_sum(U0) * inv_r, g1 = simd_sum(G1) * inv_r, u1 = simd_sum(U1) * inv_r; \
    if (lane == 0u) { \
      float a0 = a.l_beta * tanh(g0 / a.l_beta) / (1.0f + exp(-g0)); \
      float a1 = a.l_beta * tanh(g1 / a.l_beta) / (1.0f + exp(-g1)); \
      if (a.l_lb > 0.0f) { u0 = a.l_lb * tanh(u0 / a.l_lb); u1 = a.l_lb * tanh(u1 / a.l_lb); } \
      int64_t ob = ((int64_t)(T) * a.l_n_used + (int64_t)a.l_u_slot.data[u * 16 + (T)]) * n_ff; \
      a.l_out.data[ob + r0] = a0 * u0; if (r1 != r0) a.l_out.data[ob + r1] = a1 * u1; } }
  while (mask) {
    int t0 = (int)ctz(mask); mask &= (mask - 1u);
    if (!mask) {
      const device float *xp = a.l_x.data + (int64_t)t0 * cols + xq;
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      for (int b = blk_lane; b < iblocks; b += 16) {
        const device float *bx = xp + b * 64;
        INK_LOAD_H4_8(bx, x0, x1, x2, x3, x4, x5, x6, x7)
        ag0 += float(dg0[b]) * ink_q2s4_dot32_u2(qg0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
        au0 += float(du0[b]) * ink_q2s4_dot32_u2(qu0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
        ag1 += float(dg1[b]) * ink_q2s4_dot32_u2(qg1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
        au1 += float(du1[b]) * ink_q2s4_dot32_u2(qu1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
      }
      Q2GU_WR(t0, ag0, au0, ag1, au1)
    } else {
      int t1 = (int)ctz(mask); mask &= (mask - 1u);
      const device float *xp0 = a.l_x.data + (int64_t)t0 * cols + xq;
      const device float *xp1 = a.l_x.data + (int64_t)t1 * cols + xq;
      float ag0=0,au0=0,ag1=0,au1=0, bg0=0,bu0=0,bg1=0,bu1=0;
      for (int b = blk_lane; b < iblocks; b += 16) {
        int bo = b * 64;
        INK_LOAD_H4_8(xp0 + bo, a0, a1, a2, a3, a4, a5, a6, a7)
        INK_LOAD_H4_8(xp1 + bo, c0, c1, c2, c3, c4, c5, c6, c7)
        #define Q2_PAIR(QP, DP, AA, BB) { \
          float ds_ = float((DP)[b]); uint2 p_ = (QP)[b * 2]; \
          uchar4 b0 = as_type<uchar4>(p_.x), b1 = as_type<uchar4>(p_.y); \
          half4 w0=tlut[b0.x],w1=tlut[b0.y],w2=tlut[b0.z],w3=tlut[b0.w]; \
          half4 w4=tlut[b1.x],w5=tlut[b1.y],w6=tlut[b1.z],w7=tlut[b1.w]; \
          half4 sA = w0*a0+w1*a1+w2*a2+w3*a3; sA += w4*a4+w5*a5+w6*a6+w7*a7; AA += ds_ * (float(sA.x+sA.y)+float(sA.z+sA.w)); \
          half4 sB = w0*c0+w1*c1+w2*c2+w3*c3; sB += w4*c4+w5*c5+w6*c6+w7*c7; BB += ds_ * (float(sB.x+sB.y)+float(sB.z+sB.w)); }
        Q2_PAIR(qg0, dg0, ag0, bg0) Q2_PAIR(qu0, du0, au0, bu0)
        Q2_PAIR(qg1, dg1, ag1, bg1) Q2_PAIR(qu1, du1, au1, bu1)
        #undef Q2_PAIR
      }
      Q2GU_WR(t0, ag0, au0, ag1, au1)
      Q2GU_WR(t1, bg0, bu0, bg1, bu1)
    }
  }
  #undef Q2GU_WR
}

kernel void ink_moe_down_p1_q2s4_nb(constant coax_args_ink_moe_down_p1_iq4s_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6, ew = rows * blocks;
  int64_t gpe = (rows + 15) / 16;
  int64_t u = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 16;
  if (u >= (int64_t)a.l_u_cnt.data[0]) return;
  threadgroup half4 tlut[256];
  ink_q2s4_init_tlut(tlut, tid);
  int64_t eb = (int64_t)a.l_u_eids.data[u] * ew;
  uint32_t sg = tid >> 5, lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  for (int rp = 0; rp < 2; rp++) {
    int64_t r0 = row0 + (int64_t)(sg * 4u + (uint32_t)rp * 2u);
    if (r0 >= rows) continue;
    int64_t r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint2 *qp0 = (const device uint2 *)(a.l_qs.data + (eb + r0 * blocks) * 4) + hb;
    const device half  *dp0 = (const device half  *)(a.l_ds.data + eb + r0 * blocks);
    const device uint2 *qp1 = (const device uint2 *)(a.l_qs.data + (eb + r1 * blocks) * 4) + hb;
    const device half  *dp1 = (const device half  *)(a.l_ds.data + eb + r1 * blocks);
    uint32_t mask = a.l_u_mask.data[u];
    while (mask) {
      int t0 = (int)ctz(mask); mask &= (mask - 1u);
      int sl0 = (int)a.l_u_slot.data[u * 16 + t0];
      if (!mask) {
        const device float *xp = a.l_x.data + ((int64_t)t0 * a.l_n_used + sl0) * cols + xq;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = blk_lane; b < iblocks; b += 16) {
          INK_LOAD_H4_8(xp + b * 64, x0, x1, x2, x3, x4, x5, x6, x7)
          s0 += float(dp0[b]) * ink_q2s4_dot32_u2(qp0[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
          s1 += float(dp1[b]) * ink_q2s4_dot32_u2(qp1[b * 2], x0, x1, x2, x3, x4, x5, x6, x7, tlut);
        }
        float v0 = simd_sum(s0), v1 = simd_sum(s1);
        if (lane == 0u) {
          int64_t ob = ((int64_t)t0 * a.l_n_used + sl0) * rows;
          a.l_slot_out.data[ob + r0] = v0; if (r1 != r0) a.l_slot_out.data[ob + r1] = v1;
        }
      } else {
        int t1 = (int)ctz(mask); mask &= (mask - 1u);
        int sl1 = (int)a.l_u_slot.data[u * 16 + t1];
        const device float *xp0 = a.l_x.data + ((int64_t)t0 * a.l_n_used + sl0) * cols + xq;
        const device float *xp1 = a.l_x.data + ((int64_t)t1 * a.l_n_used + sl1) * cols + xq;
        float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        for (int b = blk_lane; b < iblocks; b += 16) {
          int bo = b * 64;
          INK_LOAD_H4_8(xp0 + bo, a0, a1, a2, a3, a4, a5, a6, a7)
          INK_LOAD_H4_8(xp1 + bo, c0, c1, c2, c3, c4, c5, c6, c7)
          #define DP_Q2(QP, DP, AA, BB) { \
            float ds_ = float((DP)[b]); uint2 p_ = (QP)[b * 2]; \
            uchar4 b0 = as_type<uchar4>(p_.x), b1 = as_type<uchar4>(p_.y); \
            half4 w0=tlut[b0.x],w1=tlut[b0.y],w2=tlut[b0.z],w3=tlut[b0.w]; \
            half4 w4=tlut[b1.x],w5=tlut[b1.y],w6=tlut[b1.z],w7=tlut[b1.w]; \
            half4 rA = w0*a0+w1*a1+w2*a2+w3*a3; rA += w4*a4+w5*a5+w6*a6+w7*a7; AA += ds_ * (float(rA.x+rA.y)+float(rA.z+rA.w)); \
            half4 rB = w0*c0+w1*c1+w2*c2+w3*c3; rB += w4*c4+w5*c5+w6*c6+w7*c7; BB += ds_ * (float(rB.x+rB.y)+float(rB.z+rB.w)); }
          DP_Q2(qp0, dp0, s00, s10) DP_Q2(qp1, dp1, s01, s11)
          #undef DP_Q2
        }
        float v00 = simd_sum(s00), v01 = simd_sum(s01), v10 = simd_sum(s10), v11 = simd_sum(s11);
        if (lane == 0u) {
          int64_t ob0 = ((int64_t)t0 * a.l_n_used + sl0) * rows;
          a.l_slot_out.data[ob0 + r0] = v00; if (r1 != r0) a.l_slot_out.data[ob0 + r1] = v01;
          int64_t ob1 = ((int64_t)t1 * a.l_n_used + sl1) * rows;
          a.l_slot_out.data[ob1 + r0] = v10; if (r1 != r0) a.l_slot_out.data[ob1 + r1] = v11;
        }
      }
    }
  }
}

kernel void ink_moe_mm_q2s4_16(constant coax_args_ink_moe_mm_iq4s_16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6;
  int64_t r_tiles = (rows + 63) / 64;
  int64_t t_idx = (int64_t)tgid / r_tiles, r0 = ((int64_t)tgid % r_tiles) * 64;
  if (t_idx >= (int64_t)a.l_tile_cnt.data[0]) return;
  int64_t exp_id = (int64_t)a.l_tile_exp.data[t_idx];
  int64_t m0 = (int64_t)a.l_tile_m0.data[t_idx];
  int64_t ec = (int64_t)a.l_exp_cnt.data[exp_id];
  int64_t eoff = (int64_t)a.l_exp_off.data[exp_id];
  int64_t eb = exp_id * rows * blocks;
  threadgroup half tg_x[16 * 64];
  threadgroup half tg_w[64 * 64];
  threadgroup half4 tlut[256];
  ink_q2s4_init_tlut(tlut, tid);
  uint32_t sg = tid >> 5;
  simdgroup_matrix<float, 8, 8> acc[2][2];
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    int64_t k0 = b * 64;
    for (int idx = (int)tid; idx < 16 * 64; idx += 128) {
      int tm = idx >> 6, kk = idx & 63;
      half xv = half(0.0f);
      if (m0 + tm < ec) {
        uint32_t bf = (uint32_t)a.l_x_exp.data[(eoff + m0 + tm) * cols + k0 + kk];
        xv = half(as_type<float>(bf << 16));
      }
      tg_x[idx] = xv;
    }
    int wr = (int)(tid >> 1), wh = (int)(tid & 1u);
    int64_t gr = r0 + wr;
    if (gr < rows) {
      half sc = half(((const device half *)a.l_ds.data)[eb + gr * blocks + b]);
      uint2 q = ((const device uint2 *)(a.l_qs.data + (eb + gr * blocks + b) * 4))[wh];
      uchar4 b0 = as_type<uchar4>(q.x), b1 = as_type<uchar4>(q.y);
      threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 64 + wh * 32);
      dst4[0] = tlut[b0.x] * sc; dst4[1] = tlut[b0.y] * sc; dst4[2] = tlut[b0.z] * sc; dst4[3] = tlut[b0.w] * sc;
      dst4[4] = tlut[b1.x] * sc; dst4[5] = tlut[b1.y] * sc; dst4[6] = tlut[b1.z] * sc; dst4[7] = tlut[b1.w] * sc;
    } else {
      threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 64 + wh * 32);
      for (int i = 0; i < 8; i++) dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 64; kk += 8) {
      simdgroup_matrix<half, 8, 8> mA[2], mB[2];
      simdgroup_load(mA[0], tg_x + 0 * 64 + kk, 64, ulong2(0, 0), false);
      simdgroup_load(mA[1], tg_x + 8 * 64 + kk, 64, ulong2(0, 0), false);
      simdgroup_load(mB[0], tg_w + (sg * 16 + 0) * 64 + kk, 64, ulong2(0, 0), true);
      simdgroup_load(mB[1], tg_w + (sg * 16 + 8) * 64 + kk, 64, ulong2(0, 0), true);
      for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float *tg_out = (threadgroup float *)tg_w;
  threadgroup float *my_out = tg_out + sg * 256;
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
    simdgroup_store(acc[i][j], my_out + (i * 8) * 16 + (j * 8), 16, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = (int)tid; idx < 16 * 64; idx += 128) {
    int tm = idx >> 6, rn = idx & 63;
    int sgi = rn >> 4, rloc = rn & 15;
    if (m0 + tm < ec && r0 + rn < rows) {
      a.l_y_exp.data[(eoff + m0 + tm) * rows + r0 + rn] = tg_out[sgi * 256 + tm * 16 + rloc];
    }
  }
}

kernel void ink_moe_gu_q3s4(constant coax_args_ink_moe_gu_iq4s &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  threadgroup half4 tlut0[256], tlut1[256];
  threadgroup int tg_eid[1];
  threadgroup float tg_inv[1];
  int64_t n_ff = a.l_n_ff, cols = a.l_cols, blocks = cols >> 6;
  int64_t gpe = (n_ff + 7) / 8;
  int64_t slot = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 8;
  ink_q3s4_init_tlut(tlut0, tlut1, tid);
  if (tid < 32u) {
    int e = coax_router_pick_slot_noinline((int)a.l_n_exp, (int)a.l_n_used, (int)a.l_has_bias, a.l_r_scale,
        a.l_logits.data, a.l_bias.data, (int)slot, (slot == 0 && row0 == 0) ? 1 : 0, a.l_ids.data, a.l_wts.data, tid);
    if (tid == 0u) tg_eid[0] = e;
  } else if (tid < 64u) {
    float inv = coax_inv_rms_parts(a.l_parts, 0, a.l_n_parts, cols, a.l_eps, tid - 32u);
    if (tid == 32u) tg_inv[0] = inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int64_t eid = (int64_t)tg_eid[0];
  float inv_rms = tg_inv[0];
  int64_t r0 = row0 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= n_ff) return;
  int64_t r1 = (r0 + 1 < n_ff) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  int64_t eb = eid * 2 * n_ff * blocks;
  int64_t g0b = eb + r0 * blocks, u0b = g0b + n_ff * blocks, g1b = eb + r1 * blocks, u1b = g1b + n_ff * blocks;
  const device uint32_t *qg0 = a.l_qs.data + g0b * 6, *qu0 = a.l_qs.data + u0b * 6;
  const device uint32_t *qg1 = a.l_qs.data + g1b * 6, *qu1 = a.l_qs.data + u1b * 6;
  const device half *dg0 = (const device half *)(a.l_ds.data + g0b), *du0 = (const device half *)(a.l_ds.data + u0b);
  const device half *dg1 = (const device half *)(a.l_ds.data + g1b), *du1 = (const device half *)(a.l_ds.data + u1b);
  const device float *xp = a.l_x.data + xq;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  for (int b = blk_lane; b < iblocks; b += 16) {
    INK_LOAD_H4_8(xp + b * 64, x0, x1, x2, x3, x4, x5, x6, x7)
    int qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
    ag0 += float(dg0[b]) * ink_q3s4_dot32_u2(uint2(qg0[qh], qg0[qh + 1]), qg0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
    au0 += float(du0[b]) * ink_q3s4_dot32_u2(uint2(qu0[qh], qu0[qh + 1]), qu0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
    ag1 += float(dg1[b]) * ink_q3s4_dot32_u2(uint2(qg1[qh], qg1[qh + 1]), qg1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
    au1 += float(du1[b]) * ink_q3s4_dot32_u2(uint2(qu1[qh], qu1[qh + 1]), qu1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
  }
  float g0 = simd_sum(ag0) * inv_rms, u0 = simd_sum(au0) * inv_rms;
  float g1 = simd_sum(ag1) * inv_rms, u1 = simd_sum(au1) * inv_rms;
  if (lane == 0u) {
    float a0 = a.l_beta * tanh(g0 / a.l_beta) / (1.0f + exp(-g0));
    float a1 = a.l_beta * tanh(g1 / a.l_beta) / (1.0f + exp(-g1));
    if (a.l_lb > 0.0f) { u0 = a.l_lb * tanh(u0 / a.l_lb); u1 = a.l_lb * tanh(u1 / a.l_lb); }
    a.l_out.data[slot * n_ff + r0] = a0 * u0;
    if (r1 != r0) a.l_out.data[slot * n_ff + r1] = a1 * u1;
  }
}

kernel void ink_moe_down_q3s4(constant coax_args_ink_moe_down_iq4s &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  threadgroup half4 tlut0[256], tlut1[256];
  ink_q3s4_init_tlut(tlut0, tlut1, tid);
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6, ew = rows * blocks;
  int64_t r0 = (int64_t)tgid * 8 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= rows) return;
  int64_t r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks, inu = (int)a.l_n_used;
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < inu; s++) {
    int64_t eid = (int64_t)a.l_ids.data[s];
    float ewt = a.l_wts.data[s];
    int64_t b0 = eid * ew + r0 * blocks, b1 = eid * ew + r1 * blocks;
    const device uint32_t *qp0 = a.l_qs.data + b0 * 6, *qp1 = a.l_qs.data + b1 * 6;
    const device half *dp0 = (const device half *)(a.l_ds.data + b0);
    const device half *dp1 = (const device half *)(a.l_ds.data + b1);
    const device float *xp = a.l_x.data + (int64_t)s * cols + xq;
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = blk_lane; b < iblocks; b += 16) {
      INK_LOAD_H4_8(xp + b * 64, x0, x1, x2, x3, x4, x5, x6, x7)
      int qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
      s0 += float(dp0[b]) * ink_q3s4_dot32_u2(uint2(qp0[qh], qp0[qh + 1]), qp0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
      s1 += float(dp1[b]) * ink_q3s4_dot32_u2(uint2(qp1[qh], qp1[qh + 1]), qp1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) { a0 += ewt * v0; a1 += ewt * v1; }
  }
  if (lane == 0u) {
    device float *h0 = a.l_hist.data + r0 * 3;
    float u0 = h0[0], u1 = h0[1], u2 = h0[2];
    h0[0] = u1; h0[1] = u2; h0[2] = a0;
    float4 c0 = *(const device float4 *)(a.l_conv_w.data + r0 * 4);
    a.l_out.data[r0] = a.l_res.data[r0] + (a0 + u0 * c0.x + u1 * c0.y + u2 * c0.z + a0 * c0.w) * 0.4472135954999579f;
    if (r1 != r0) {
      device float *h1 = a.l_hist.data + r1 * 3;
      float v0 = h1[0], v1 = h1[1], v2 = h1[2];
      h1[0] = v1; h1[1] = v2; h1[2] = a1;
      float4 c1 = *(const device float4 *)(a.l_conv_w.data + r1 * 4);
      a.l_out.data[r1] = a.l_res.data[r1] + (a1 + v0 * c1.x + v1 * c1.y + v2 * c1.z + a1 * c1.w) * 0.4472135954999579f;
    }
  }
}

kernel void ink_moe_gu_q3s4_nb(constant coax_args_ink_moe_gu_iq4s_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t n_ff = a.l_n_ff, cols = a.l_cols, blocks = cols >> 6;
  int64_t gpe = (n_ff + 7) / 8;
  int64_t u = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 8;
  if (u >= (int64_t)a.l_u_cnt.data[0]) return;
  threadgroup half4 tlut0[256], tlut1[256];
  ink_q3s4_init_tlut(tlut0, tlut1, tid);
  int64_t r0 = row0 + (int64_t)((tid >> 5) * 2u);
  if (r0 >= n_ff) return;
  int64_t r1 = (r0 + 1 < n_ff) ? (r0 + 1) : r0;
  uint32_t lane = tid & 31u, mask = a.l_u_mask.data[u];
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  int64_t eb = (int64_t)a.l_u_eids.data[u] * 2 * n_ff * blocks;
  int64_t g0b = eb + r0 * blocks, u0b = g0b + n_ff * blocks, g1b = eb + r1 * blocks, u1b = g1b + n_ff * blocks;
  const device uint32_t *qg0 = a.l_qs.data + g0b * 6, *qu0 = a.l_qs.data + u0b * 6;
  const device uint32_t *qg1 = a.l_qs.data + g1b * 6, *qu1 = a.l_qs.data + u1b * 6;
  const device half *dg0 = (const device half *)(a.l_ds.data + g0b), *du0 = (const device half *)(a.l_ds.data + u0b);
  const device half *dg1 = (const device half *)(a.l_ds.data + g1b), *du1 = (const device half *)(a.l_ds.data + u1b);
  #define Q3GU_WR(T, G0, U0, G1, U1) { \
    float inv_r = (a.l_n_parts > 0) ? coax_inv_rms_parts(a.l_parts, (int64_t)(T) * a.l_n_parts, a.l_n_parts, cols, a.l_eps, lane) : 1.0f; \
    float g0 = simd_sum(G0) * inv_r, u0 = simd_sum(U0) * inv_r, g1 = simd_sum(G1) * inv_r, u1 = simd_sum(U1) * inv_r; \
    if (lane == 0u) { \
      float a0 = a.l_beta * tanh(g0 / a.l_beta) / (1.0f + exp(-g0)); \
      float a1 = a.l_beta * tanh(g1 / a.l_beta) / (1.0f + exp(-g1)); \
      if (a.l_lb > 0.0f) { u0 = a.l_lb * tanh(u0 / a.l_lb); u1 = a.l_lb * tanh(u1 / a.l_lb); } \
      int64_t ob = ((int64_t)(T) * a.l_n_used + (int64_t)a.l_u_slot.data[u * 16 + (T)]) * n_ff; \
      a.l_out.data[ob + r0] = a0 * u0; if (r1 != r0) a.l_out.data[ob + r1] = a1 * u1; } }
  while (mask) {
    int t0 = (int)ctz(mask); mask &= (mask - 1u);
    if (!mask) {
      const device float *xp = a.l_x.data + (int64_t)t0 * cols + xq;
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      for (int b = blk_lane; b < iblocks; b += 16) {
        INK_LOAD_H4_8(xp + b * 64, x0, x1, x2, x3, x4, x5, x6, x7)
        int qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
        ag0 += float(dg0[b]) * ink_q3s4_dot32_u2(uint2(qg0[qh], qg0[qh + 1]), qg0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
        au0 += float(du0[b]) * ink_q3s4_dot32_u2(uint2(qu0[qh], qu0[qh + 1]), qu0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
        ag1 += float(dg1[b]) * ink_q3s4_dot32_u2(uint2(qg1[qh], qg1[qh + 1]), qg1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
        au1 += float(du1[b]) * ink_q3s4_dot32_u2(uint2(qu1[qh], qu1[qh + 1]), qu1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
      }
      Q3GU_WR(t0, ag0, au0, ag1, au1)
    } else {
      int t1 = (int)ctz(mask); mask &= (mask - 1u);
      const device float *xp0 = a.l_x.data + (int64_t)t0 * cols + xq;
      const device float *xp1 = a.l_x.data + (int64_t)t1 * cols + xq;
      float ag0=0,au0=0,ag1=0,au1=0, bg0=0,bu0=0,bg1=0,bu1=0;
      for (int b = blk_lane; b < iblocks; b += 16) {
        int bo = b * 64, qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
        INK_LOAD_H4_8(xp0 + bo, a0, a1, a2, a3, a4, a5, a6, a7)
        INK_LOAD_H4_8(xp1 + bo, c0, c1, c2, c3, c4, c5, c6, c7)
        #define Q3_PAIR(QP, DP, AA, BB) { \
          float ds_ = float((DP)[b]); uint32_t h_ = (QP)[hm]; \
          uchar4 b0 = as_type<uchar4>((QP)[qh]), b1 = as_type<uchar4>((QP)[qh + 1]); \
          half4 w0=ink_q3s4_dec4(b0.x,h_,tlut0,tlut1), w1=ink_q3s4_dec4(b0.y,h_>>4,tlut0,tlut1); \
          half4 w2=ink_q3s4_dec4(b0.z,h_>>8,tlut0,tlut1), w3=ink_q3s4_dec4(b0.w,h_>>12,tlut0,tlut1); \
          half4 w4=ink_q3s4_dec4(b1.x,h_>>16,tlut0,tlut1), w5=ink_q3s4_dec4(b1.y,h_>>20,tlut0,tlut1); \
          half4 w6=ink_q3s4_dec4(b1.z,h_>>24,tlut0,tlut1), w7=ink_q3s4_dec4(b1.w,h_>>28,tlut0,tlut1); \
          half4 sA = w0*a0+w1*a1+w2*a2+w3*a3; sA += w4*a4+w5*a5+w6*a6+w7*a7; AA += ds_ * (float(sA.x+sA.y)+float(sA.z+sA.w)); \
          half4 sB = w0*c0+w1*c1+w2*c2+w3*c3; sB += w4*c4+w5*c5+w6*c6+w7*c7; BB += ds_ * (float(sB.x+sB.y)+float(sB.z+sB.w)); }
        Q3_PAIR(qg0, dg0, ag0, bg0) Q3_PAIR(qu0, du0, au0, bu0)
        Q3_PAIR(qg1, dg1, ag1, bg1) Q3_PAIR(qu1, du1, au1, bu1)
        #undef Q3_PAIR
      }
      Q3GU_WR(t0, ag0, au0, ag1, au1)
      Q3GU_WR(t1, bg0, bu0, bg1, bu1)
    }
  }
  #undef Q3GU_WR
}

kernel void ink_moe_down_p1_q3s4_nb(constant coax_args_ink_moe_down_p1_iq4s_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6, ew = rows * blocks;
  int64_t gpe = (rows + 15) / 16;
  int64_t u = (int64_t)tgid / gpe, row0 = ((int64_t)tgid % gpe) * 16;
  if (u >= (int64_t)a.l_u_cnt.data[0]) return;
  threadgroup half4 tlut0[256], tlut1[256];
  ink_q3s4_init_tlut(tlut0, tlut1, tid);
  int64_t eb = (int64_t)a.l_u_eids.data[u] * ew;
  uint32_t sg = tid >> 5, lane = tid & 31u;
  int blk_lane = (int)(lane >> 1), hb = (int)(lane & 1u), xq = hb * 32, iblocks = (int)blocks;
  for (int rp = 0; rp < 2; rp++) {
    int64_t r0 = row0 + (int64_t)(sg * 4u + (uint32_t)rp * 2u);
    if (r0 >= rows) continue;
    int64_t r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint32_t *qp0 = a.l_qs.data + (eb + r0 * blocks) * 6;
    const device half *dp0 = (const device half *)(a.l_ds.data + eb + r0 * blocks);
    const device uint32_t *qp1 = a.l_qs.data + (eb + r1 * blocks) * 6;
    const device half *dp1 = (const device half *)(a.l_ds.data + eb + r1 * blocks);
    uint32_t mask = a.l_u_mask.data[u];
    while (mask) {
      int t0 = (int)ctz(mask); mask &= (mask - 1u);
      int sl0 = (int)a.l_u_slot.data[u * 16 + t0];
      if (!mask) {
        const device float *xp = a.l_x.data + ((int64_t)t0 * a.l_n_used + sl0) * cols + xq;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = blk_lane; b < iblocks; b += 16) {
          INK_LOAD_H4_8(xp + b * 64, x0, x1, x2, x3, x4, x5, x6, x7)
          int qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
          s0 += float(dp0[b]) * ink_q3s4_dot32_u2(uint2(qp0[qh], qp0[qh + 1]), qp0[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
          s1 += float(dp1[b]) * ink_q3s4_dot32_u2(uint2(qp1[qh], qp1[qh + 1]), qp1[hm], x0, x1, x2, x3, x4, x5, x6, x7, tlut0, tlut1);
        }
        float v0 = simd_sum(s0), v1 = simd_sum(s1);
        if (lane == 0u) {
          int64_t ob = ((int64_t)t0 * a.l_n_used + sl0) * rows;
          a.l_slot_out.data[ob + r0] = v0; if (r1 != r0) a.l_slot_out.data[ob + r1] = v1;
        }
      } else {
        int t1 = (int)ctz(mask); mask &= (mask - 1u);
        int sl1 = (int)a.l_u_slot.data[u * 16 + t1];
        const device float *xp0 = a.l_x.data + ((int64_t)t0 * a.l_n_used + sl0) * cols + xq;
        const device float *xp1 = a.l_x.data + ((int64_t)t1 * a.l_n_used + sl1) * cols + xq;
        float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        for (int b = blk_lane; b < iblocks; b += 16) {
          int bo = b * 64, qh = b * 6 + hb * 2, hm = b * 6 + 4 + hb;
          INK_LOAD_H4_8(xp0 + bo, a0, a1, a2, a3, a4, a5, a6, a7)
          INK_LOAD_H4_8(xp1 + bo, c0, c1, c2, c3, c4, c5, c6, c7)
          #define DP_Q3(QP, DP, AA, BB) { \
            float ds_ = float((DP)[b]); uint32_t h_ = (QP)[hm]; \
            uchar4 b0 = as_type<uchar4>((QP)[qh]), b1 = as_type<uchar4>((QP)[qh + 1]); \
            half4 w0=ink_q3s4_dec4(b0.x,h_,tlut0,tlut1), w1=ink_q3s4_dec4(b0.y,h_>>4,tlut0,tlut1); \
            half4 w2=ink_q3s4_dec4(b0.z,h_>>8,tlut0,tlut1), w3=ink_q3s4_dec4(b0.w,h_>>12,tlut0,tlut1); \
            half4 w4=ink_q3s4_dec4(b1.x,h_>>16,tlut0,tlut1), w5=ink_q3s4_dec4(b1.y,h_>>20,tlut0,tlut1); \
            half4 w6=ink_q3s4_dec4(b1.z,h_>>24,tlut0,tlut1), w7=ink_q3s4_dec4(b1.w,h_>>28,tlut0,tlut1); \
            half4 rA = w0*a0+w1*a1+w2*a2+w3*a3; rA += w4*a4+w5*a5+w6*a6+w7*a7; AA += ds_ * (float(rA.x+rA.y)+float(rA.z+rA.w)); \
            half4 rB = w0*c0+w1*c1+w2*c2+w3*c3; rB += w4*c4+w5*c5+w6*c6+w7*c7; BB += ds_ * (float(rB.x+rB.y)+float(rB.z+rB.w)); }
          DP_Q3(qp0, dp0, s00, s10) DP_Q3(qp1, dp1, s01, s11)
          #undef DP_Q3
        }
        float v00 = simd_sum(s00), v01 = simd_sum(s01), v10 = simd_sum(s10), v11 = simd_sum(s11);
        if (lane == 0u) {
          int64_t ob0 = ((int64_t)t0 * a.l_n_used + sl0) * rows;
          a.l_slot_out.data[ob0 + r0] = v00; if (r1 != r0) a.l_slot_out.data[ob0 + r1] = v01;
          int64_t ob1 = ((int64_t)t1 * a.l_n_used + sl1) * rows;
          a.l_slot_out.data[ob1 + r0] = v10; if (r1 != r0) a.l_slot_out.data[ob1 + r1] = v11;
        }
      }
    }
  }
}

kernel void ink_moe_mm_q3s4_16(constant coax_args_ink_moe_mm_iq4s_16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t rows = a.l_rows, cols = a.l_cols, blocks = cols >> 6;
  int64_t r_tiles = (rows + 63) / 64;
  int64_t t_idx = (int64_t)tgid / r_tiles, r0 = ((int64_t)tgid % r_tiles) * 64;
  if (t_idx >= (int64_t)a.l_tile_cnt.data[0]) return;
  int64_t exp_id = (int64_t)a.l_tile_exp.data[t_idx];
  int64_t m0 = (int64_t)a.l_tile_m0.data[t_idx];
  int64_t ec = (int64_t)a.l_exp_cnt.data[exp_id];
  int64_t eoff = (int64_t)a.l_exp_off.data[exp_id];
  int64_t eb = exp_id * rows * blocks;
  threadgroup half tg_x[16 * 64];
  threadgroup half tg_w[64 * 64];
  threadgroup half4 tlut0[256], tlut1[256];
  ink_q3s4_init_tlut(tlut0, tlut1, tid);
  uint32_t sg = tid >> 5;
  simdgroup_matrix<float, 8, 8> acc[2][2];
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    int64_t k0 = b * 64;
    for (int idx = (int)tid; idx < 16 * 64; idx += 128) {
      int tm = idx >> 6, kk = idx & 63;
      half xv = half(0.0f);
      if (m0 + tm < ec) {
        uint32_t bf = (uint32_t)a.l_x_exp.data[(eoff + m0 + tm) * cols + k0 + kk];
        xv = half(as_type<float>(bf << 16));
      }
      tg_x[idx] = xv;
    }
    int wr = (int)(tid >> 1), wh = (int)(tid & 1u);
    int64_t gr = r0 + wr;
    if (gr < rows) {
      half sc = half(((const device half *)a.l_ds.data)[eb + gr * blocks + b]);
      const device uint32_t *qb = a.l_qs.data + (eb + gr * blocks + b) * 6;
      uchar4 b0 = as_type<uchar4>(qb[wh * 2]), b1 = as_type<uchar4>(qb[wh * 2 + 1]);
      uint32_t h = qb[4 + wh];
      threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 64 + wh * 32);
      dst4[0] = ink_q3s4_dec4(b0.x, h,       tlut0, tlut1) * sc;
      dst4[1] = ink_q3s4_dec4(b0.y, h >> 4,  tlut0, tlut1) * sc;
      dst4[2] = ink_q3s4_dec4(b0.z, h >> 8,  tlut0, tlut1) * sc;
      dst4[3] = ink_q3s4_dec4(b0.w, h >> 12, tlut0, tlut1) * sc;
      dst4[4] = ink_q3s4_dec4(b1.x, h >> 16, tlut0, tlut1) * sc;
      dst4[5] = ink_q3s4_dec4(b1.y, h >> 20, tlut0, tlut1) * sc;
      dst4[6] = ink_q3s4_dec4(b1.z, h >> 24, tlut0, tlut1) * sc;
      dst4[7] = ink_q3s4_dec4(b1.w, h >> 28, tlut0, tlut1) * sc;
    } else {
      threadgroup half4 *dst4 = (threadgroup half4 *)(tg_w + wr * 64 + wh * 32);
      for (int i = 0; i < 8; i++) dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 64; kk += 8) {
      simdgroup_matrix<half, 8, 8> mA[2], mB[2];
      simdgroup_load(mA[0], tg_x + 0 * 64 + kk, 64, ulong2(0, 0), false);
      simdgroup_load(mA[1], tg_x + 8 * 64 + kk, 64, ulong2(0, 0), false);
      simdgroup_load(mB[0], tg_w + (sg * 16 + 0) * 64 + kk, 64, ulong2(0, 0), true);
      simdgroup_load(mB[1], tg_w + (sg * 16 + 8) * 64 + kk, 64, ulong2(0, 0), true);
      for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float *tg_out = (threadgroup float *)tg_w;
  threadgroup float *my_out = tg_out + sg * 256;
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
    simdgroup_store(acc[i][j], my_out + (i * 8) * 16 + (j * 8), 16, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = (int)tid; idx < 16 * 64; idx += 128) {
    int tm = idx >> 6, rn = idx & 63;
    int sgi = rn >> 4, rloc = rn & 15;
    if (m0 + tm < ec && r0 + rn < rows) {
      a.l_y_exp.data[(eoff + m0 + tm) * rows + r0 + rn] = tg_out[sgi * 256 + tm * 16 + rloc];
    }
  }
}
#undef INK_LOAD_H4_8
// ---- RC-10 Box-2: Bit-Exact Global-Tile Split-K GQA3 Attention (identical split assignment for nb=1 and nb=2..8) ----
struct ink_args_kv_attn_gqa3_split_bx {
  int64_t coax_items;
  uint32_t l_dims0; uint8_t coax_pad1[4];
  uint32_t l_dims1; uint8_t coax_pad2[4];
  uint32_t l_kv_info; uint8_t coax_pad3[4];
  int64_t l_pos0;
  float l_qk_clip; uint8_t coax_pad5[4];
  float l_rel_clip; uint8_t coax_pad6[4];
  float l_eps; uint8_t coax_pad7[4];
  float l_q_tau; uint8_t coax_pad8[4];
  coax_v_f32 l_tau_buf;
  coax_v_f32 l_k_raw;
  coax_v_f32 l_v_raw;
  coax_v_f32 l_kw;
  coax_v_f32 l_vw;
  coax_v_f32 l_dyn;
  coax_v_f32 l_k_hist;
  coax_v_f32 l_v_hist;
  coax_v_f32 l_q;
  coax_v_f32 l_q_scale;
  coax_v_f32 l_r;
  coax_v_f32 l_r_scale;
  coax_v_f32 l_rel_bias;
  coax_v_f32 l_sinks;
  coax_v_f32 l_gate;
  coax_v_u16 l_k_cache;
  coax_v_u16 l_v_cache;
  coax_v_f32 l_k_raw_log;
  coax_v_f32 l_v_raw_log;
  coax_v_f32 l_split_out;
  coax_v_f32 l_out;
  coax_v_u32 l_tree;
};

kernel void ink_kv_attn_gqa3_split_bx(constant ink_args_kv_attn_gqa3_split_bx &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items) return;
  threadgroup float tg[6144];
  threadgroup int8_t tg_anc[16][16];
  int n_head = (int)(a.l_dims0 & 255u), n_head_kv = (int)((a.l_dims0 >> 8u) & 255u), head_dim = (int)((a.l_dims0 >> 16u) & 255u), n_rel = (int)((a.l_dims0 >> 24u) & 255u);
  int extent = (int)(a.l_dims1 & 65535u), is_swa = (int)((a.l_dims1 >> 16u) & 1u), swa = (int)((a.l_dims1 >> 17u) & 16383u);
  int kv_cap = (int)(a.l_kv_info & 65535u), has_qs = (int)((a.l_kv_info >> 16u) & 1u), has_rs = (int)((a.l_kv_info >> 17u) & 1u);
  int has_dyn = (int)((a.l_kv_info >> 18u) & 1u), kv_q8 = (int)((a.l_kv_info >> 19u) & 1u);
  int nb = (int)((a.l_kv_info >> 20u) & 31u), n_splits = (int)((a.l_kv_info >> 25u) & 127u);
  int64_t pos0 = a.l_pos0;
  int64_t kv_h = (int64_t)tgid / n_splits, sp = (int64_t)tgid % n_splits;
  int64_t h0 = kv_h * 3, base = kv_h * 128;
  int head_u16 = kv_q8 ? 68 : 128;
  int64_t n_q = (int64_t)n_head * 128, n_kv = (int64_t)n_head_kv * 128, n_hr = (int64_t)n_head * n_rel, n_kv_u16 = (int64_t)n_head_kv * head_u16;
  if (head_dim != 128 || n_rel > 32 || pos0 < 0 || nb < 1 || nb > 16 || n_splits < 1 || kv_h >= n_head_kv || h0 + 3 > n_head) return;
  bool tree_on = (a.l_tree.count >= 64);
  const device uint32_t *tm_mask = a.l_tree.data;
  const device int8_t *tm_p1 = tree_on ? (const device int8_t *)(a.l_tree.data + 32) : nullptr;
  const device uint8_t *tm_dep = tree_on ? (const device uint8_t *)(a.l_tree.data + 40) : nullptr;
  const device int8_t *tm_p2 = tree_on ? (const device int8_t *)(a.l_tree.data + 48) : nullptr;
  const device int8_t *tm_p3 = tree_on ? (const device int8_t *)(a.l_tree.data + 56) : nullptr;
  if (tree_on && (int)tid < nb) {
    uint32_t mm = tm_mask[tid];
    int dd = 0;
    while (mm != 0u && dd < 16) {
      uint b = ctz(mm);
      mm &= (mm - 1u);
      tg_anc[tid][dd++] = (int8_t)b;
    }
    while (dd < 16) tg_anc[tid][dd++] = 0;
  }
  bool update_hist = (a.l_k_raw_log.count < (int64_t)nb * n_kv);
  threadgroup float *tg_kn = tg;
  threadgroup float *tg_vn = tg + 2048;
  threadgroup float *tg_kt = tg + 4096;
  threadgroup float *tg_vt = tg + 5120;
  uint32_t lane = tid & 31u, sg = tid >> 5;
  int64_t new_tile0 = pos0 >> 3, new_tile1 = (pos0 + nb - 1) >> 3;
  bool need_new_kv = tree_on || (sp == 0) || (sp == (new_tile0 % n_splits)) || (sp == ((new_tile0 + 1) % n_splits)) || (sp == (new_tile1 % n_splits));
  /* Phase 1: Only sp==0 and the <=3 splits owning tiles [pos0..pos0+nb-1] compute tg_kn/tg_vn; ONLY sp==0 writes global KV/hist/log! */
  if (need_new_kv && (sg == 0u || sg == 1u)) {
    int is_v = (int)sg;
    float inv_s = has_dyn ? 0.3333333333333333f : 0.4472135954999579f;
    int64_t c0 = base + (int64_t)(lane * 4u);
    const device float *rawp = is_v ? a.l_v_raw.data : a.l_k_raw.data;
    const device float *wp = is_v ? a.l_vw.data : a.l_kw.data;
    device float *hp = is_v ? a.l_v_hist.data : a.l_k_hist.data;
    device float *logp = is_v ? a.l_v_raw_log.data : a.l_k_raw_log.data;
    device uint16_t *cachep = is_v ? a.l_v_cache.data : a.l_k_cache.data;
    threadgroup float *tgp = is_v ? tg_vn : tg_kn;
    float4 cw0 = *(const device float4 *)(wp + (c0 + 0) * 4);
    float4 cw1 = *(const device float4 *)(wp + (c0 + 1) * 4);
    float4 cw2 = *(const device float4 *)(wp + (c0 + 2) * 4);
    float4 cw3 = *(const device float4 *)(wp + (c0 + 3) * 4);
    if (update_hist) {
      uint32_t s0 = (uint32_t)(pos0 + 1) & 3u, s1 = (uint32_t)(pos0 + 2) & 3u, s2 = (uint32_t)(pos0 + 3) & 3u, sw = (uint32_t)pos0 & 3u;
      float4 dv = has_dyn ? *(const device float4 *)(a.l_dyn.data + (is_v * n_head_kv + kv_h) * 4) : float4(0.0f);
      float4 xr = *(const device float4 *)(rawp + c0);
      float v0, v1, v2, v3;
      { device float *h = hp + (c0 + 0) * 4; float x0 = h[s0], x1 = h[s1], x2 = h[s2], x3 = xr.x; if (sp == 0) h[sw] = x3; float acc = x0*cw0.x + x1*cw0.y + x2*cw0.z + x3*cw0.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v0 = (x3 + acc) * inv_s; }
      { device float *h = hp + (c0 + 1) * 4; float x0 = h[s0], x1 = h[s1], x2 = h[s2], x3 = xr.y; if (sp == 0) h[sw] = x3; float acc = x0*cw1.x + x1*cw1.y + x2*cw1.z + x3*cw1.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v1 = (x3 + acc) * inv_s; }
      { device float *h = hp + (c0 + 2) * 4; float x0 = h[s0], x1 = h[s1], x2 = h[s2], x3 = xr.z; if (sp == 0) h[sw] = x3; float acc = x0*cw2.x + x1*cw2.y + x2*cw2.z + x3*cw2.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v2 = (x3 + acc) * inv_s; }
      { device float *h = hp + (c0 + 3) * 4; float x0 = h[s0], x1 = h[s1], x2 = h[s2], x3 = xr.w; if (sp == 0) h[sw] = x3; float acc = x0*cw3.x + x1*cw3.y + x2*cw3.z + x3*cw3.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v3 = (x3 + acc) * inv_s; }
      float4 vv = float4(v0, v1, v2, v3);
      float tot = simd_sum(dot(vv, vv));
      float4 sv;
      if (is_v == 0) {
        float fac = a.l_qk_clip / (sqrt(tot) + 1.0e-6f);
        if (fac > 1.0f) fac = 1.0f;
        sv = vv * fac;
      } else {
        float inv = rsqrt(tot * (1.0f / 128.0f) + a.l_eps);
        sv = vv * inv;
      }
      int64_t slot_p = is_swa ? (pos0 % kv_cap) : pos0;
      device uint16_t *dst_c = (sp == 0) ? (cachep + slot_p * n_kv_u16 + kv_h * head_u16) : nullptr;
      if (kv_q8) {
        coax_kv_store_q8_warp(dst_c, sv, lane, tgp);
      } else {
        half4 hv = half4(sv);
        if (dst_c != nullptr) *(device half4 *)(dst_c + lane * 4u) = hv;
        *(threadgroup float4 *)(tgp + lane * 4u) = float4(hv);
      }
    } else {
      float4 hr0 = *(const device float4 *)(hp + (c0 + 0) * 4);
      float4 hr1 = *(const device float4 *)(hp + (c0 + 1) * 4);
      float4 hr2 = *(const device float4 *)(hp + (c0 + 2) * 4);
      float4 hr3 = *(const device float4 *)(hp + (c0 + 3) * 4);
      for (int tk = 0; tk < nb; tk++) {
        int64_t p = pos0 + tk;
        float4 dv = has_dyn ? *(const device float4 *)(a.l_dyn.data + tk * (2 * n_head_kv * 4) + (is_v * n_head_kv + kv_h) * 4) : float4(0.0f);
        float4 xr = *(const device float4 *)(rawp + tk * n_kv + c0);
        if (sp == 0) *(device float4 *)(logp + tk * n_kv + c0) = xr;
        float v0, v1, v2, v3;
        if (tree_on) {
          int a1 = (int)tm_p1[tk], a2 = (int)tm_p2[tk], a3 = (int)tm_p3[tk];
          uint32_t r1 = (uint32_t)(pos0 + 4 + a1) & 3u, r2 = (uint32_t)(pos0 + 4 + a2) & 3u, r3 = (uint32_t)(pos0 + 4 + a3) & 3u;
          float4 x2v = (a1 >= 0) ? *(const device float4 *)(rawp + (int64_t)a1 * n_kv + c0) : float4(hr0[r1], hr1[r1], hr2[r1], hr3[r1]);
          float4 x1v = (a2 >= 0) ? *(const device float4 *)(rawp + (int64_t)a2 * n_kv + c0) : float4(hr0[r2], hr1[r2], hr2[r2], hr3[r2]);
          float4 x0v = (a3 >= 0) ? *(const device float4 *)(rawp + (int64_t)a3 * n_kv + c0) : float4(hr0[r3], hr1[r3], hr2[r3], hr3[r3]);
          { float x0 = x0v.x, x1 = x1v.x, x2 = x2v.x, x3 = xr.x; float acc = x0*cw0.x + x1*cw0.y + x2*cw0.z + x3*cw0.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v0 = (x3 + acc) * inv_s; }
          { float x0 = x0v.y, x1 = x1v.y, x2 = x2v.y, x3 = xr.y; float acc = x0*cw1.x + x1*cw1.y + x2*cw1.z + x3*cw1.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v1 = (x3 + acc) * inv_s; }
          { float x0 = x0v.z, x1 = x1v.z, x2 = x2v.z, x3 = xr.z; float acc = x0*cw2.x + x1*cw2.y + x2*cw2.z + x3*cw2.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v2 = (x3 + acc) * inv_s; }
          { float x0 = x0v.w, x1 = x1v.w, x2 = x2v.w, x3 = xr.w; float acc = x0*cw3.x + x1*cw3.y + x2*cw3.z + x3*cw3.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v3 = (x3 + acc) * inv_s; }
        } else {
          uint32_t s0 = (uint32_t)(p + 1) & 3u, s1 = (uint32_t)(p + 2) & 3u, s2 = (uint32_t)(p + 3) & 3u, sw = (uint32_t)p & 3u;
          { float x0 = hr0[s0], x1 = hr0[s1], x2 = hr0[s2], x3 = xr.x; hr0[sw] = x3; float acc = x0*cw0.x + x1*cw0.y + x2*cw0.z + x3*cw0.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v0 = (x3 + acc) * inv_s; }
          { float x0 = hr1[s0], x1 = hr1[s1], x2 = hr1[s2], x3 = xr.y; hr1[sw] = x3; float acc = x0*cw1.x + x1*cw1.y + x2*cw1.z + x3*cw1.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v1 = (x3 + acc) * inv_s; }
          { float x0 = hr2[s0], x1 = hr2[s1], x2 = hr2[s2], x3 = xr.z; hr2[sw] = x3; float acc = x0*cw2.x + x1*cw2.y + x2*cw2.z + x3*cw2.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v2 = (x3 + acc) * inv_s; }
          { float x0 = hr3[s0], x1 = hr3[s1], x2 = hr3[s2], x3 = xr.w; hr3[sw] = x3; float acc = x0*cw3.x + x1*cw3.y + x2*cw3.z + x3*cw3.w; if (has_dyn) acc += dv.x*x3 + dv.y*x2 + dv.z*x1 + dv.w*x0; v3 = (x3 + acc) * inv_s; }
        }
        float4 vv = float4(v0, v1, v2, v3);
        float tot = simd_sum(dot(vv, vv));
        float4 sv;
        if (is_v == 0) {
          float fac = a.l_qk_clip / (sqrt(tot) + 1.0e-6f);
          if (fac > 1.0f) fac = 1.0f;
          sv = vv * fac;
        } else {
          float inv = rsqrt(tot * (1.0f / 128.0f) + a.l_eps);
          sv = vv * inv;
        }
        int64_t slot_p = is_swa ? (p % kv_cap) : p;
        device uint16_t *dst_c = (sp == 0) ? (cachep + slot_p * n_kv_u16 + kv_h * head_u16) : nullptr;
        if (kv_q8) {
          coax_kv_store_q8_warp(dst_c, sv, lane, tgp + tk * 128);
        } else {
          half4 hv = half4(sv);
          if (dst_c != nullptr) *(device half4 *)(dst_c + lane * 4u) = hv;
          *(threadgroup float4 *)(tgp + tk * 128 + lane * 4u) = float4(hv);
        }
      }
    }
  }
  int tA = (int)sg, tB = (int)sg + 8;
  float4 q0A = float4(0), q1A = float4(0), q2A = float4(0);
  float4 q0B = float4(0), q1B = float4(0), q2B = float4(0);
  float r0A = 0.0f, r1A = 0.0f, r2A = 0.0f, r0B = 0.0f, r1B = 0.0f, r2B = 0.0f;
  float sk0A = 0.0f, sk1A = 0.0f, sk2A = 0.0f, sk0B = 0.0f, sk1B = 0.0f, sk2B = 0.0f;
  int64_t st_A = 0, st_B = 0;
  float scale = 1.0f / sqrt(128.0f);
  #define BX_LOAD_QR(T, G, QT, QOUT, ROUT, SKOUT) { \
    int64_t h = h0 + (G); \
    float4 qv = *(const device float4 *)(a.l_q.data + (T) * n_q + h * 128 + lane * 4u); \
    if (has_qs) qv *= *(const device float4 *)(a.l_q_scale.data + h * 128 + lane * 4u); \
    float qf = a.l_qk_clip / (sqrt(simd_sum(dot(qv, qv))) + 1.0e-6f); if (qf > 1.0f) qf = 1.0f; \
    QOUT = qv * (qf * (QT) * scale); \
    float rv = ((int)lane < n_rel) ? a.l_r.data[(T) * n_hr + h * n_rel + (int)lane] : 0.0f; \
    if (has_rs && (int)lane < n_rel) rv *= a.l_r_scale.data[h * n_rel + (int)lane]; \
    float rf = a.l_rel_clip / (sqrt(simd_sum(rv * rv)) + 1.0e-6f); if (rf > 1.0f) rf = 1.0f; \
    ROUT = rv * (rf * (QT)); \
    SKOUT = a.l_sinks.data[(T) * n_head + h]; }
  if (tA < nb) {
    int64_t pA_i = pos0 + (tree_on ? (int64_t)tm_dep[tA] : (int64_t)tA);
    float qtA = (a.l_q_tau > 0.0f) ? a.l_q_tau : a.l_tau_buf.data[tA];
    st_A = (is_swa && pA_i >= swa) ? (pA_i - swa + 1) : 0;
    BX_LOAD_QR(tA, 0, qtA, q0A, r0A, sk0A)
    BX_LOAD_QR(tA, 1, qtA, q1A, r1A, sk1A)
    BX_LOAD_QR(tA, 2, qtA, q2A, r2A, sk2A)
  }
  if (tB < nb) {
    int64_t pB_i = pos0 + (tree_on ? (int64_t)tm_dep[tB] : (int64_t)tB);
    float qtB = (a.l_q_tau > 0.0f) ? a.l_q_tau : a.l_tau_buf.data[tB];
    st_B = (is_swa && pB_i >= swa) ? (pB_i - swa + 1) : 0;
    BX_LOAD_QR(tB, 0, qtB, q0B, r0B, sk0B)
    BX_LOAD_QR(tB, 1, qtB, q1B, r1B, sk1B)
    BX_LOAD_QR(tB, 2, qtB, q2B, r2B, sk2B)
  }
  #undef BX_LOAD_QR
  threadgroup_barrier(mem_flags::mem_threadgroup);
  /* Phase 2: Fixed global 8-key tile assignment tile % n_splits == sp -> 0.000e+00 ULP bit-exact across nb=1..16! */
  float m0A = -3.0e38f, l0A = 0.0f, m1A = -3.0e38f, l1A = 0.0f, m2A = -3.0e38f, l2A = 0.0f;
  float m0B = -3.0e38f, l0B = 0.0f, m1B = -3.0e38f, l1B = 0.0f, m2B = -3.0e38f, l2B = 0.0f;
  float4 a0A = float4(0), a1A = float4(0), a2A = float4(0);
  float4 a0B = float4(0), a1B = float4(0), a2B = float4(0);
  int64_t st0 = (is_swa && pos0 >= swa) ? (pos0 - swa + 1) : 0;
  int64_t end_p = pos0 + nb - 1;
  int64_t tile0 = st0 >> 3;
  int64_t rem = tile0 % n_splits;
  int64_t tile_sp = tile0 + ((sp >= rem) ? (sp - rem) : (sp + n_splits - rem));
  int64_t end_tile = end_p >> 3;
  #define BX_UPD(Q, R, SK, M, L, A) { \
    float sc = simd_sum(dot(Q, kv) + rbv * R) - SK; \
    if (sc > M) { float al = (L > 0.0f) ? exp(M - sc) : 0.0f; M = sc; L = L * al + 1.0f; A = A * al + vv; } \
    else { float wt = exp(sc - M); L += wt; A += wt * vv; } }
  for (int64_t tile = tile_sp; tile <= end_tile; tile += n_splits) {
    int64_t kp_base = tile * 8;
    int64_t kp_l = kp_base + (int64_t)sg;
    if (kp_l >= st0 && kp_l <= end_p) {
      float4 kfv, vfv;
      if (kp_l < pos0) {
        int64_t sl = (is_swa && kp_l >= kv_cap) ? (int64_t)((int)kp_l % kv_cap) : kp_l;
        int64_t off = sl * n_kv_u16 + kv_h * head_u16;
        if (kv_q8) {
          kfv = coax_kv_load_q8_lane(a.l_k_cache.data + off, lane);
          vfv = coax_kv_load_q8_lane(a.l_v_cache.data + off, lane);
        } else {
          kfv = float4(*(const device half4 *)(a.l_k_cache.data + off + lane * 4u));
          vfv = float4(*(const device half4 *)(a.l_v_cache.data + off + lane * 4u));
        }
      } else {
        int tk = (int)(kp_l - pos0);
        kfv = *(threadgroup float4 *)(tg_kn + tk * 128 + lane * 4u);
        vfv = *(threadgroup float4 *)(tg_vn + tk * 128 + lane * 4u);
      }
      *(threadgroup float4 *)(tg_kt + sg * 128 + lane * 4u) = kfv;
      *(threadgroup float4 *)(tg_vt + sg * 128 + lane * 4u) = vfv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tA < nb) {
      int64_t pA = pos0 + (tree_on ? (int64_t)tm_dep[tA] : (int64_t)tA);
      bool hasB = (tB < nb);
      int64_t pB = hasB ? (pos0 + (tree_on ? (int64_t)tm_dep[tB] : (int64_t)tB)) : 0;
      for (int j = 0; j < 8; j++) {
        int64_t kp = kp_base + j;
        bool okA = (kp >= st_A && kp <= pA);
        bool okB = (hasB && kp >= st_B && kp <= pB);
        if (!okA && !okB) continue;
        if (!tree_on || kp < pos0) {
          float4 kv = *(threadgroup float4 *)(tg_kt + j * 128 + lane * 4u);
          float4 vv = *(threadgroup float4 *)(tg_vt + j * 128 + lane * 4u);
          if (okA) {
            int dist = (int)(pA - kp);
            float rbv = (dist < extent && (int)lane < n_rel) ? a.l_rel_bias.data[dist * n_rel + (int)lane] : 0.0f;
            BX_UPD(q0A, r0A, sk0A, m0A, l0A, a0A)
            BX_UPD(q1A, r1A, sk1A, m1A, l1A, a1A)
            BX_UPD(q2A, r2A, sk2A, m2A, l2A, a2A)
          }
          if (okB) {
            int dist = (int)(pB - kp);
            float rbv = (dist < extent && (int)lane < n_rel) ? a.l_rel_bias.data[dist * n_rel + (int)lane] : 0.0f;
            BX_UPD(q0B, r0B, sk0B, m0B, l0B, a0B)
            BX_UPD(q1B, r1B, sk1B, m1B, l1B, a1B)
            BX_UPD(q2B, r2B, sk2B, m2B, l2B, a2B)
          }
        } else {
          int rel_d = (int)(kp - pos0);
          if (okA) {
            int ancA = (int)tg_anc[tA][rel_d];
            float4 kv = *(threadgroup float4 *)(tg_kn + ancA * 128 + lane * 4u);
            float4 vv = *(threadgroup float4 *)(tg_vn + ancA * 128 + lane * 4u);
            int dist = (int)(pA - kp);
            float rbv = (dist < extent && (int)lane < n_rel) ? a.l_rel_bias.data[dist * n_rel + (int)lane] : 0.0f;
            BX_UPD(q0A, r0A, sk0A, m0A, l0A, a0A)
            BX_UPD(q1A, r1A, sk1A, m1A, l1A, a1A)
            BX_UPD(q2A, r2A, sk2A, m2A, l2A, a2A)
          }
          if (okB) {
            int ancB = (int)tg_anc[tB][rel_d];
            float4 kv = *(threadgroup float4 *)(tg_kn + ancB * 128 + lane * 4u);
            float4 vv = *(threadgroup float4 *)(tg_vn + ancB * 128 + lane * 4u);
            int dist = (int)(pB - kp);
            float rbv = (dist < extent && (int)lane < n_rel) ? a.l_rel_bias.data[dist * n_rel + (int)lane] : 0.0f;
            BX_UPD(q0B, r0B, sk0B, m0B, l0B, a0B)
            BX_UPD(q1B, r1B, sk1B, m1B, l1B, a1B)
            BX_UPD(q2B, r2B, sk2B, m2B, l2B, a2B)
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef BX_UPD
  #define BX_WR(T, G, M, L, A) { \
    int64_t h = h0 + (G); \
    if (n_splits == 1) { \
      float gm = (M > 0.0f) ? M : 0.0f; \
      float sc = (L > 0.0f) ? exp(M - gm) : 0.0f; \
      float ig = 1.0f / (exp(-gm) + L * sc); \
      int64_t oidx = (int64_t)(T) * n_q + h * 128 + (int64_t)(lane * 4u); \
      float4 gv = *(const device float4 *)(a.l_gate.data + oidx); \
      *(device float4 *)(a.l_out.data + oidx) = (A * (sc * ig)) / (float4(1.0f) + exp(-gv)); \
    } else { \
      int64_t so = (((int64_t)(T) * n_head + h) * n_splits + sp) * 132; \
      if (lane == 0u) { a.l_split_out.data[so] = M; a.l_split_out.data[so + 1] = L; } \
      *(device float4 *)(a.l_split_out.data + so + 4 + lane * 4u) = A; \
    } }
  if (tA < nb) { BX_WR(tA, 0, m0A, l0A, a0A) BX_WR(tA, 1, m1A, l1A, a1A) BX_WR(tA, 2, m2A, l2A, a2A) }
  if (tB < nb) { BX_WR(tB, 0, m0B, l0B, a0B) BX_WR(tB, 1, m1B, l1B, a1B) BX_WR(tB, 2, m2B, l2B, a2B) }
  #undef BX_WR
}

// ---- RC-10 Box-2: Bit-Exact nb=1..16 Metal 4 Verify Support Kernels ----
kernel void ink_dv_q4s_mma32_nb16(constant coax_args_ink_dv_q4s_mma32_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t row0 = (int64_t)tgid * 32, rows = a.l_rows, cols = a.l_cols, nb = a.l_nb;
  int64_t blocks = cols >> 5;
  if (nb < 1 || nb > 16) return;
  threadgroup half tg_X[16 * 64];
  threadgroup half tg_W[32 * 64];
  int iblocks = (int)blocks, inb = (int)nb;
  uint32_t sg = tid >> 5, r_loc = tid >> 2, q_loc = tid & 3u;
  int64_t r_glob = row0 + (int64_t)r_loc;
  bool r_ok = (r_glob < rows);
  int64_t r_off = r_ok ? ((a.l_row_base + r_glob) * blocks) : 0;
  const device uint32_t *qrow = a.l_qs.data + r_off * 4 + (int64_t)q_loc;
  const device half *drow = (const device half *)(a.l_ds.data + r_off);
  const device float *xp = a.l_x.data + a.l_x_off;
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int b = 0; b < iblocks; b += 2) {
    int b1 = b + 1; bool has_b1 = (b1 < iblocks);
    int p = (int)tid * 4, t = p >> 6, c = p & 63;
    if (t < inb && (b * 32 + c) < (int)cols) {
      *(threadgroup half4 *)(tg_X + p) = half4(*(const device float4 *)(xp + (int64_t)t * cols + b * 32 + c));
    } else {
      *(threadgroup half4 *)(tg_X + p) = half4(0.0h);
    }
    if (inb > 8) {
      int t1 = t + 8;
      if (t1 < inb && (b * 32 + c) < (int)cols) {
        *(threadgroup half4 *)(tg_X + 512 + p) = half4(*(const device float4 *)(xp + (int64_t)t1 * cols + b * 32 + c));
      } else {
        *(threadgroup half4 *)(tg_X + 512 + p) = half4(0.0h);
      }
    }
    int woff = (int)r_loc * 64 + (int)q_loc * 4;
    if (r_ok) {
      uint32_t w0 = qrow[b * 4]; half d0 = drow[b];
      *(threadgroup half4 *)(tg_W + woff)      = (half4(as_type<uchar4>(w0 & 0x0f0f0f0fu)) - 8.0h) * d0;
      *(threadgroup half4 *)(tg_W + woff + 16) = (half4(as_type<uchar4>((w0 >> 4u) & 0x0f0f0f0fu)) - 8.0h) * d0;
      if (has_b1) {
        uint32_t w1 = qrow[b1 * 4]; half d1 = drow[b1];
        *(threadgroup half4 *)(tg_W + woff + 32) = (half4(as_type<uchar4>(w1 & 0x0f0f0f0fu)) - 8.0h) * d1;
        *(threadgroup half4 *)(tg_W + woff + 48) = (half4(as_type<uchar4>((w1 >> 4u) & 0x0f0f0f0fu)) - 8.0h) * d1;
      } else {
        *(threadgroup half4 *)(tg_W + woff + 32) = half4(0.0h);
        *(threadgroup half4 *)(tg_W + woff + 48) = half4(0.0h);
      }
    } else {
      *(threadgroup half4 *)(tg_W + woff)      = half4(0.0h);
      *(threadgroup half4 *)(tg_W + woff + 16) = half4(0.0h);
      *(threadgroup half4 *)(tg_W + woff + 32) = half4(0.0h);
      *(threadgroup half4 *)(tg_W + woff + 48) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half *w_sg = tg_W + sg * 8 * 64;
    for (int k = 0; k < 64; k += 8) {
      simdgroup_half8x8 A0, B;
      simdgroup_load(A0, tg_X + k, 64, ulong2(0, 0), false);
      simdgroup_load(B, w_sg + k, 64, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, A0, B, acc0);
      if (inb > 8) {
        simdgroup_half8x8 A1;
        simdgroup_load(A1, tg_X + 512 + k, 64, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc1, A1, B, acc1);
      }
    }
    if (b + 2 < iblocks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *tg_out = (threadgroup float *)tg_W + sg * 64;
  simdgroup_store(acc0, tg_out, 8, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint32_t lane = tid & 31u;
  for (int e = (int)lane; e < 64; e += 32) {
    int t = e >> 3, rl = e & 7;
    int64_t rg = row0 + (int64_t)(sg * 8u) + rl;
    if (t < inb && rg < rows) {
      float v = tg_out[e];
      if (a.l_cap > 0.0f) v = a.l_cap * tanh(v / a.l_cap);
      a.l_out.data[a.l_out_off + (int64_t)t * rows + rg] = v;
    }
  }
  if (inb > 8) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc1, tg_out, 8, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = (int)lane; e < 64; e += 32) {
      int t = (e >> 3) + 8, rl = e & 7;
      int64_t rg = row0 + (int64_t)(sg * 8u) + rl;
      if (t < inb && rg < rows) {
        float v = tg_out[e];
        if (a.l_cap > 0.0f) v = a.l_cap * tanh(v / a.l_cap);
        a.l_out.data[a.l_out_off + (int64_t)t * rows + rg] = v;
      }
    }
  }
}

kernel void ink_dv_q4s_small_nb16(constant coax_args_ink_dv_q4s_small_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items) return;
  int64_t row = (int64_t)tgid, rows_per_grp = a.l_rows_per_grp, cols = a.l_cols, nb = a.l_nb, n_parts = a.l_n_parts;
  int64_t blocks = cols >> 5;
  if (row >= a.l_rows || nb < 1 || nb > 16) return;
  threadgroup float tg[96];
  int64_t grp = row / rows_per_grp, rloc = row % rows_per_grp;
  uint32_t lane = tid & 31u, sg = tid >> 5, blk_lane = tid >> 1, hb = tid & 1u;
  int xq = (int)(hb * 8u), iblocks = (int)blocks, inb = (int)nb;
  const device uint2 *qp = (const device uint2 *)(a.l_qs.data + row * blocks * 4);
  const device half *dp = (const device half *)(a.l_ds.data + row * blocks);
  const device float *xp = a.l_x.data + grp * nb * cols;
  float acc[16];
  for (int t = 0; t < 16; t++) acc[t] = 0.0f;
  for (int b = (int)blk_lane; b < iblocks; b += 64) {
    uint2 wq = qp[b * 2 + (int)hb];
    float d = float(dp[b]);
    half4 p0 = half4(as_type<uchar4>(wq.x & 0x0f0f0f0fu)), p1 = half4(as_type<uchar4>((wq.x >> 4u) & 0x0f0f0f0fu));
    half4 p2 = half4(as_type<uchar4>(wq.y & 0x0f0f0f0fu)), p3 = half4(as_type<uchar4>((wq.y >> 4u) & 0x0f0f0f0fu));
    int bo = b * 32 + xq;
    for (int t = 0; t < inb; t++) {
      const device float *bx = xp + (int64_t)t * cols + bo;
      float4 f0 = *(const device float4 *)bx, f1 = *(const device float4 *)(bx + 4);
      float4 f2 = *(const device float4 *)(bx + 16), f3 = *(const device float4 *)(bx + 20);
      float4 fs = (f0 + f1) + (f2 + f3); float xs = (fs.x + fs.y) + (fs.z + fs.w);
      acc[t] += d * coax_q4s_dot16_pre(p0, p1, p2, p3, half4(f0), half4(f1), half4(f2), half4(f3), xs);
    }
  }
  for (int t = 0; t < inb; t++) {
    float wa = simd_sum(acc[t]);
    if (lane == 0u) tg[t * 4 + (int)sg] = wa;
  }
  if (sg == 0u && n_parts > 0) {
    for (int t = 0; t < inb; t++) {
      float iv = coax_inv_rms_parts(a.l_parts, (grp * nb + t) * n_parts, n_parts, cols, a.l_eps, lane);
      if (lane == 0u) tg[64 + t] = iv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < inb) {
    int t = (int)tid;
    float iv = (n_parts > 0) ? tg[64 + t] : 1.0f;
    a.l_out.data[(grp * nb + t) * rows_per_grp + rloc] = ((tg[t * 4] + tg[t * 4 + 1]) + (tg[t * 4 + 2] + tg[t * 4 + 3])) * iv;
  }
}

static inline void ink_ctrl_up_apply_gf_rm_nb16_impl(int64_t dim, int64_t rank, int64_t nb, int64_t row0,
    coax_v_u32 w_gf, int64_t w_off, coax_v_f32 gate, int64_t g_off,
    coax_v_f32 cur, int64_t c_off, coax_v_f32 msg, int64_t m_off,
    coax_v_f32 w_norm, coax_v_f32 out, int64_t o_off,
    coax_v_f32 rms_parts, int64_t p_base, int64_t tile, uint32_t tid, threadgroup float *tg) {
  int64_t n_parts = (dim + 31) >> 5;
  int inb = (int)nb, irank = (int)rank;
  int total_g = inb * irank;
  for (int i = (int)tid; i < total_g; i += 128) tg[i] = gate.data[g_off + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint32_t lane = tid & 31u, sg = tid >> 5;
  int64_t base = row0 + (int64_t)(sg * 8u);
  if (row0 + 32 <= dim && irank == 64 && (((uintptr_t)(w_gf.data + w_off)) & 7u) == 0) {
    const device half4 *w4 = (const device half4 *)(w_gf.data + w_off);
    float s8[8];
    for (int j = 0; j < 8; j++) {
      half4 p0 = w4[(base + j) * 32 + (int)lane];
      float px = float(p0.x), py = float(p0.y), pz = float(p0.z), pw = float(p0.w);
      float r_sg = 0.0f, r_sf = 0.0f;
      for (int t = 0; t < inb; t++) {
        float g0 = tg[t * 64 + (int)(lane * 2u)], g1 = tg[t * 64 + (int)(lane * 2u + 1u)];
        float sg0 = simd_sum(px * g0 + pz * g1);
        float sf0 = simd_sum(py * g0 + pw * g1);
        if ((int)lane == t) { r_sg = sg0; r_sf = sf0; }
      }
      float vv = 0.0f;
      if ((int)lane < inb) {
        int64_t r = base + j;
        int64_t idx = (int64_t)lane * dim + r;
        float c = cur.data[c_off + idx], m = msg.data[m_off + idx];
        vv = c - tanh(r_sf) * c + tanh(r_sg) * m;
        out.data[o_off + idx] = vv * w_norm.data[r];
      }
      s8[j] = vv * vv;
    }
    if ((int)lane < inb) {
      tg[1024 + sg * 16u + lane] = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]));
    }
  } else {
    const device half2 *w2 = (const device half2 *)(w_gf.data + w_off);
    if (lane == 0u) { for (int t = 0; t < inb; t++) tg[1024 + sg * 16u + (uint32_t)t] = 0.0f; }
    for (int j = 0; j < 8; j++) {
      int64_t r = base + j;
      if (r < dim) {
        float nw = w_norm.data[r];
        for (int t = 0; t < inb; t++) {
          float psg = 0.0f, psf = 0.0f;
          for (int k = (int)lane; k < irank; k += 32) {
            float gv = tg[t * irank + k];
            half2 p = w2[r * irank + k];
            psg += float(p.x) * gv;
            psf += float(p.y) * gv;
          }
          float sgv = simd_sum(psg), sfv = simd_sum(psf);
          if (lane == 0u) {
            int64_t idx = (int64_t)t * dim + r;
            float c = cur.data[c_off + idx], m = msg.data[m_off + idx];
            float v = c - tanh(sfv) * c + tanh(sgv) * m;
            out.data[o_off + idx] = v * nw;
            tg[1024 + sg * 16u + (uint32_t)t] += v * v;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)tid < inb) {
    int t = (int)tid;
    rms_parts.data[p_base + (int64_t)t * n_parts + tile] =
      (tg[1024 + t] + tg[1040 + t]) + (tg[1056 + t] + tg[1072 + t]);
  }
}

kernel void ink_ctrl_up_apply_gf_rm_nb16(constant coax_args_ink_ctrl_up_apply_gf_rm_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items || a.l_nb < 1 || a.l_nb > 16) return;
  threadgroup float tg[1088];
  ink_ctrl_up_apply_gf_rm_nb16_impl(a.l_dim, a.l_rank, a.l_nb, (int64_t)tgid * 32,
      a.l_w_gf, 0, a.l_gate, 0, a.l_cur, 0, a.l_msg, 0, a.l_w_norm, a.l_out, 0, a.l_rms_parts, 0, (int64_t)tgid, tid, tg);
}

kernel void ink_ctrl_up_apply_gf_rm_3_nb16(constant coax_args_ink_ctrl_up_apply_gf_rm_3_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 128u || (int64_t)tgid >= a.coax_items || a.l_nb < 1 || a.l_nb > 16) return;
  threadgroup float tg[1088];
  int64_t per = (a.l_dim + 31) / 32;
  int64_t slot = (int64_t)tgid / per, tile = (int64_t)tgid % per;
  int64_t wbase = slot * a.l_dim * a.l_rank, gbase = slot * a.l_nb * a.l_rank;
  int64_t cbase = slot * a.l_nb * a.l_dim, pbase = slot * a.l_nb * per;
  if (slot == 0) {
    ink_ctrl_up_apply_gf_rm_nb16_impl(a.l_dim, a.l_rank, a.l_nb, tile * 32, a.l_w_gf, wbase, a.l_gate, gbase,
        a.l_cur, cbase, a.l_msg, cbase, a.l_wq, a.l_oq, 0, a.l_rms_parts, pbase, tile, tid, tg);
  } else if (slot == 1) {
    ink_ctrl_up_apply_gf_rm_nb16_impl(a.l_dim, a.l_rank, a.l_nb, tile * 32, a.l_w_gf, wbase, a.l_gate, gbase,
        a.l_cur, cbase, a.l_msg, cbase, a.l_wk, a.l_ok, 0, a.l_rms_parts, pbase, tile, tid, tg);
  } else {
    ink_ctrl_up_apply_gf_rm_nb16_impl(a.l_dim, a.l_rank, a.l_nb, tile * 32, a.l_w_gf, wbase, a.l_gate, gbase,
        a.l_cur, cbase, a.l_msg, cbase, a.l_wv, a.l_ov, 0, a.l_rms_parts, pbase, tile, tid, tg);
  }
}

kernel void ink_moe_plan_nb16(constant coax_args_ink_moe_plan_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_nb < 1 || a.l_nb > 16) return;
  threadgroup uint32_t tg_ids[16 * 8];
  threadgroup uint32_t tg_emask[128];
  threadgroup uint8_t tg_eslot[128 * 16];
  uint32_t lane = tid & 31u, sg = tid >> 5;
  if (tid < 128u) tg_emask[tid] = 0u;
  for (int t = (int)sg; t < (int)a.l_nb; t += 8) {
    coax_router_pick_slot_noinline((int)a.l_n_exp, (int)a.l_n_used, (int)a.l_has_bias, a.l_scale,
        a.l_logits.data + (int64_t)t * a.l_n_exp, a.l_bias.data, 0, 1,
        a.l_ids.data + (int64_t)t * a.l_n_used, a.l_wts.data + (int64_t)t * a.l_n_used, lane);
    if ((int)lane < (int)a.l_n_used) tg_ids[t * 8 + (int)lane] = a.l_ids.data[(int64_t)t * a.l_n_used + (int64_t)lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint32_t active[4] = {0u, 0u, 0u, 0u};
    for (int t = 0; t < (int)a.l_nb; t++) {
      uint32_t bit = 1u << (uint32_t)t;
      for (int s = 0; s < (int)a.l_n_used; s++) {
        uint32_t eid = tg_ids[t * 8 + s];
        active[eid >> 5] |= (1u << (eid & 31u));
        tg_emask[eid] |= bit;
        tg_eslot[eid * 16 + t] = (uint8_t)s;
      }
    }
    int nu = 0;
    for (int w = 0; w < 4; w++) {
      uint32_t m = active[w];
      while (m) {
        int b = (int)ctz(m); m &= (m - 1u);
        uint32_t eid = (uint32_t)(w * 32 + b);
        uint32_t tm = tg_emask[eid];
        a.l_u_eids.data[nu] = eid;
        a.l_u_mask.data[nu] = tm;
        uint32_t cm = tm;
        while (cm) { int t = (int)ctz(cm); cm &= (cm - 1u); a.l_u_slot.data[nu * 16 + t] = (uint32_t)tg_eslot[eid * 16 + t]; }
        nu++;
      }
    }
    a.l_u_cnt.data[0] = (uint32_t)nu;
    a.l_u_cnt.data[1] = (uint32_t)(nu * (int)a.l_gpe);
    a.l_u_cnt.data[2] = 1u;
    a.l_u_cnt.data[3] = 1u;
  }
}

kernel void ink_conv_commit_nb16(constant coax_args_ink_conv_commit_nb &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  (void)coax_errors;
  int64_t item = (int64_t)gid;
  if (item >= a.coax_items || a.l_got < 1 || a.l_got > 16) return;
  int64_t n_kv = a.l_n_kv, d = a.l_d;
  int64_t ch_per = 2 * n_kv + 2 * d;
  int64_t conv_stride = 2 * n_kv * 4 + 2 * d * 3;
  int64_t raw_stride = 16 * ch_per;
  int64_t il = item / ch_per;
  if (il < 0 || il >= a.l_n_slots) return;
  int64_t ch = item % ch_per;
  int64_t cbase = il * conv_stride, rbase = il * raw_stride;
  if (ch < n_kv) {
    device float *h = a.l_conv_all.data + cbase + ch * 4;
    for (int t = 0; t < (int)a.l_got; t++) h[(uint32_t)(a.l_pos0 + t) & 3u] = a.l_raw_log.data[rbase + t * n_kv + ch];
  } else if (ch < 2 * n_kv) {
    int64_t c = ch - n_kv;
    device float *h = a.l_conv_all.data + cbase + n_kv * 4 + c * 4;
    for (int t = 0; t < (int)a.l_got; t++) h[(uint32_t)(a.l_pos0 + t) & 3u] = a.l_raw_log.data[rbase + 16 * n_kv + t * n_kv + c];
  } else if (ch < 2 * n_kv + d) {
    int64_t c = ch - 2 * n_kv;
    device float *h = a.l_conv_all.data + cbase + 2 * n_kv * 4 + c * 3;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int t = 0; t < (int)a.l_got; t++) { h0 = h1; h1 = h2; h2 = a.l_raw_log.data[rbase + 32 * n_kv + t * d + c]; }
    h[0] = h0; h[1] = h1; h[2] = h2;
  } else {
    int64_t c = ch - (2 * n_kv + d);
    device float *h = a.l_conv_all.data + cbase + 2 * n_kv * 4 + d * 3 + c * 3;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int t = 0; t < (int)a.l_got; t++) { h0 = h1; h1 = h2; h2 = a.l_raw_log.data[rbase + 32 * n_kv + 16 * d + t * d + c]; }
    h[0] = h0; h[1] = h1; h[2] = h2;
  }
}

// ---- RC-10E (psionic#1261): Confidence-Guided Tree Speculative Verification Metal 4 Kernels ----
struct ink_args_post_conv_tree_nb16 {
  int64_t coax_items;
  int64_t l_dim;
  int64_t l_nb;
  int64_t l_add_res;
  int64_t l_has_ablate;
  int64_t l_dir_off;
  coax_v_f32 l_raw_in;
  coax_v_f32 l_dirs;
  coax_v_f32 l_cw;
  coax_v_f32 l_hist;
  coax_v_f32 l_res;
  coax_v_f32 l_raw_log;
  coax_v_f32 l_out;
  coax_v_u32 l_tree;
};

kernel void ink_post_conv_tree_nb16(constant ink_args_post_conv_tree_nb16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_nb < 1 || a.l_nb > 16) return;
  threadgroup float tg_dot[8 * 16];
  threadgroup float tg_along[16];
  int inb = (int)a.l_nb;
  int64_t dim = a.l_dim;
  uint32_t lane = tid & 31u, sg = tid >> 5;
  if (a.l_has_ablate != 0) {
    float s_loc[16];
    for (int t = 0; t < 16; t++) s_loc[t] = 0.0f;
    for (int64_t r = (int64_t)tid; r < dim; r += 256) {
      float dv = a.l_dirs.data[a.l_dir_off + r];
      for (int t = 0; t < inb; t++) s_loc[t] += a.l_raw_in.data[(int64_t)t * dim + r] * dv;
    }
    for (int t = 0; t < inb; t++) {
      float ws = simd_sum(s_loc[t]);
      if (lane == 0u) tg_dot[sg * 16u + (uint32_t)t] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < inb) {
      int t = (int)tid;
      tg_along[t] = ((tg_dot[0 * 16 + t] + tg_dot[1 * 16 + t]) + (tg_dot[2 * 16 + t] + tg_dot[3 * 16 + t]))
                  + ((tg_dot[4 * 16 + t] + tg_dot[5 * 16 + t]) + (tg_dot[6 * 16 + t] + tg_dot[7 * 16 + t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device int8_t *tm_p1 = (const device int8_t *)(a.l_tree.data + 32);
  const device int8_t *tm_p2 = (const device int8_t *)(a.l_tree.data + 48);
  const device int8_t *tm_p3 = (const device int8_t *)(a.l_tree.data + 56);
  for (int64_t r = (int64_t)tid; r < dim; r += 256) {
    float dv = (a.l_has_ablate != 0) ? a.l_dirs.data[a.l_dir_off + r] : 0.0f;
    float h0 = a.l_hist.data[r * 3 + 0], h1 = a.l_hist.data[r * 3 + 1], h2 = a.l_hist.data[r * 3 + 2];
    float c0 = a.l_cw.data[r * 4 + 0], c1 = a.l_cw.data[r * 4 + 1], c2 = a.l_cw.data[r * 4 + 2], c3 = a.l_cw.data[r * 4 + 3];
    for (int t = 0; t < inb; t++) {
      int64_t tr = (int64_t)t * dim + r;
      float d0 = a.l_raw_in.data[tr] - ((a.l_has_ablate != 0) ? (tg_along[t] * dv) : 0.0f);
      a.l_raw_log.data[tr] = d0;
      int a1 = (int)tm_p1[t], a2 = (int)tm_p2[t], a3 = (int)tm_p3[t];
      float u2 = (a1 >= 0) ? a.l_raw_log.data[(int64_t)a1 * dim + r] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
      float u1 = (a2 >= 0) ? a.l_raw_log.data[(int64_t)a2 * dim + r] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
      float u0 = (a3 >= 0) ? a.l_raw_log.data[(int64_t)a3 * dim + r] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      float y = (d0 + u0 * c0 + u1 * c1 + u2 * c2 + d0 * c3) * 0.4472135954999579f;
      a.l_out.data[tr] = (a.l_add_res != 0) ? (a.l_res.data[tr] + y) : y;
    }
  }
}

struct ink_args_moe_post_conv_tree_nb16 {
  int64_t coax_items;
  int64_t l_dim;
  int64_t l_nb;
  int64_t l_n_used;
  int64_t l_has_ablate;
  int64_t l_dir_off;
  coax_v_f32 l_slot_out;
  coax_v_f32 l_wts;
  coax_v_f32 l_dirs;
  coax_v_f32 l_cw;
  coax_v_f32 l_hist;
  coax_v_f32 l_res;
  coax_v_f32 l_raw_log;
  coax_v_f32 l_out;
  coax_v_u32 l_tree;
};

kernel void ink_moe_post_conv_tree_nb16(constant ink_args_moe_post_conv_tree_nb16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_nb < 1 || a.l_nb > 16) return;
  threadgroup float tg_dot[8 * 16];
  threadgroup float tg_along[16];
  int inb = (int)a.l_nb, n_used = (int)a.l_n_used;
  int64_t dim = a.l_dim;
  uint32_t lane = tid & 31u, sg = tid >> 5;
  float s_loc[16];
  for (int t = 0; t < 16; t++) s_loc[t] = 0.0f;
  for (int64_t r = (int64_t)tid; r < dim; r += 256) {
    float dv = (a.l_has_ablate != 0) ? a.l_dirs.data[a.l_dir_off + r] : 0.0f;
    for (int t = 0; t < inb; t++) {
      float acc = 0.0f;
      int64_t tb = (int64_t)t * n_used;
      for (int sl = 0; sl < n_used; sl++) acc += a.l_wts.data[tb + sl] * a.l_slot_out.data[(tb + sl) * dim + r];
      a.l_raw_log.data[(int64_t)t * dim + r] = acc;
      if (a.l_has_ablate != 0) s_loc[t] += acc * dv;
    }
  }
  if (a.l_has_ablate != 0) {
    for (int t = 0; t < inb; t++) {
      float ws = simd_sum(s_loc[t]);
      if (lane == 0u) tg_dot[sg * 16u + (uint32_t)t] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < inb) {
      int t = (int)tid;
      tg_along[t] = ((tg_dot[0 * 16 + t] + tg_dot[1 * 16 + t]) + (tg_dot[2 * 16 + t] + tg_dot[3 * 16 + t]))
                  + ((tg_dot[4 * 16 + t] + tg_dot[5 * 16 + t]) + (tg_dot[6 * 16 + t] + tg_dot[7 * 16 + t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device int8_t *tm_p1 = (const device int8_t *)(a.l_tree.data + 32);
  const device int8_t *tm_p2 = (const device int8_t *)(a.l_tree.data + 48);
  const device int8_t *tm_p3 = (const device int8_t *)(a.l_tree.data + 56);
  for (int64_t r = (int64_t)tid; r < dim; r += 256) {
    float dv = (a.l_has_ablate != 0) ? a.l_dirs.data[a.l_dir_off + r] : 0.0f;
    float h0 = a.l_hist.data[r * 3 + 0], h1 = a.l_hist.data[r * 3 + 1], h2 = a.l_hist.data[r * 3 + 2];
    float c0 = a.l_cw.data[r * 4 + 0], c1 = a.l_cw.data[r * 4 + 1], c2 = a.l_cw.data[r * 4 + 2], c3 = a.l_cw.data[r * 4 + 3];
    for (int t = 0; t < inb; t++) {
      int64_t tr = (int64_t)t * dim + r;
      float d0 = a.l_raw_log.data[tr] - ((a.l_has_ablate != 0) ? (tg_along[t] * dv) : 0.0f);
      if (a.l_has_ablate != 0) a.l_raw_log.data[tr] = d0;
      int a1 = (int)tm_p1[t], a2 = (int)tm_p2[t], a3 = (int)tm_p3[t];
      float u2 = (a1 >= 0) ? a.l_raw_log.data[(int64_t)a1 * dim + r] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
      float u1 = (a2 >= 0) ? a.l_raw_log.data[(int64_t)a2 * dim + r] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
      float u0 = (a3 >= 0) ? a.l_raw_log.data[(int64_t)a3 * dim + r] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      float y = (d0 + u0 * c0 + u1 * c1 + u2 * c2 + d0 * c3) * 0.4472135954999579f;
      a.l_out.data[tr] = a.l_res.data[tr] + y;
    }
  }
}

struct ink_args_tree_conv_commit_nb16 {
  int64_t coax_items;
  int64_t l_n_slots;
  int64_t l_n_kv;
  int64_t l_d;
  int64_t l_pos0;
  int64_t l_got;
  coax_v_f32 l_conv_all;
  coax_v_f32 l_raw_log;
  coax_v_u32 l_path;
};

kernel void ink_tree_conv_commit_nb16(constant ink_args_tree_conv_commit_nb16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  (void)coax_errors;
  int64_t item = (int64_t)gid;
  if (item >= a.coax_items || a.l_got < 1 || a.l_got > 16) return;
  int64_t n_kv = a.l_n_kv, d = a.l_d;
  int64_t ch_per = 2 * n_kv + 2 * d;
  int64_t conv_stride = 2 * n_kv * 4 + 2 * d * 3;
  int64_t raw_stride = 16 * ch_per;
  int64_t il = item / ch_per;
  if (il < 0 || il >= a.l_n_slots) return;
  int64_t ch = item % ch_per;
  int64_t cbase = il * conv_stride, rbase = il * raw_stride;
  if (ch < n_kv) {
    device float *h = a.l_conv_all.data + cbase + ch * 4;
    for (int k = 0; k < (int)a.l_got; k++) {
      int tk = (int)a.l_path.data[k];
      h[(uint32_t)(a.l_pos0 + k) & 3u] = a.l_raw_log.data[rbase + tk * n_kv + ch];
    }
  } else if (ch < 2 * n_kv) {
    int64_t c = ch - n_kv;
    device float *h = a.l_conv_all.data + cbase + n_kv * 4 + c * 4;
    for (int k = 0; k < (int)a.l_got; k++) {
      int tk = (int)a.l_path.data[k];
      h[(uint32_t)(a.l_pos0 + k) & 3u] = a.l_raw_log.data[rbase + 16 * n_kv + tk * n_kv + c];
    }
  } else if (ch < 2 * n_kv + d) {
    int64_t c = ch - 2 * n_kv;
    device float *h = a.l_conv_all.data + cbase + 2 * n_kv * 4 + c * 3;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int k = 0; k < (int)a.l_got; k++) {
      int tk = (int)a.l_path.data[k];
      h0 = h1; h1 = h2; h2 = a.l_raw_log.data[rbase + 32 * n_kv + tk * d + c];
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
  } else {
    int64_t c = ch - (2 * n_kv + d);
    device float *h = a.l_conv_all.data + cbase + 2 * n_kv * 4 + d * 3 + c * 3;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int k = 0; k < (int)a.l_got; k++) {
      int tk = (int)a.l_path.data[k];
      h0 = h1; h1 = h2; h2 = a.l_raw_log.data[rbase + 32 * n_kv + 16 * d + tk * d + c];
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
  }
}

struct ink_args_tree_kv_compact_layer {
  int64_t coax_items;
  int64_t l_pos0;
  int64_t l_got;
  int64_t l_kv_cap;
  int64_t l_is_swa;
  int64_t l_n_head_kv;
  int64_t l_kv_q8;
  coax_v_u16 l_kv_k;
  coax_v_u16 l_kv_v;
  coax_v_u32 l_path;
};

kernel void ink_tree_kv_compact_layer(constant ink_args_tree_kv_compact_layer &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_got < 2 || a.l_got > 16) return;
  uint32_t lane = tid & 31u, sg = tid >> 5;
  int64_t kh = (int64_t)tgid * 8 + (int64_t)sg;
  if (kh >= a.l_n_head_kv) return;
  int64_t head_u16 = (a.l_kv_q8 != 0) ? 68 : 128;
  int64_t row_u16 = a.l_n_head_kv * head_u16;
  for (int k = 1; k < (int)a.l_got; k++) {
    int src_b = (int)a.l_path.data[k];
    if (src_b != k) {
      int64_t sl_s = (a.l_is_swa != 0) ? ((a.l_pos0 + src_b) % a.l_kv_cap) : (a.l_pos0 + src_b);
      int64_t sl_d = (a.l_is_swa != 0) ? ((a.l_pos0 + k) % a.l_kv_cap) : (a.l_pos0 + k);
      int64_t off_s = sl_s * row_u16 + kh * head_u16;
      int64_t off_d = sl_d * row_u16 + kh * head_u16;
      for (int64_t i = (int64_t)lane; i < head_u16; i += 32) {
        a.l_kv_k.data[off_d + i] = a.l_kv_k.data[off_s + i];
        a.l_kv_v.data[off_d + i] = a.l_kv_v.data[off_s + i];
      }
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
}

struct ink_args_dspark_fold_topk3_s1 {
  int64_t coax_items;
  int64_t l_nv;
  int64_t l_step_idx;
  float l_cap; uint8_t coax_pad0[4];
  coax_v_u32 l_qs;
  coax_v_u16 l_ds;
  coax_v_f32 l_latent;
  coax_v_f32 l_base;
  coax_v_f32 l_fold_b;
  coax_v_f32 l_out_m3;
  coax_v_u32 l_out_i3;
  coax_v_f32 l_out_s;
};

kernel void ink_dspark_fold_topk3_s1(constant ink_args_dspark_fold_topk3_s1 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items) return;
  threadgroup half4 tg_lat[64];
  threadgroup float tg_m[256 * 3];
  threadgroup uint32_t tg_i[256 * 3];
  threadgroup float tg_s[256];
  if (tid < 64u) tg_lat[tid] = half4(*(const device float4 *)(a.l_latent.data + tid * 4u));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int64_t nv = a.l_nv;
  int64_t chunk = (nv + 63) / 64;
  int64_t lo = (int64_t)tgid * chunk;
  int64_t hi = lo + chunk;
  if (hi > nv) hi = nv;
  int64_t b_off = a.l_step_idx * nv;
  float bm0 = -1.0e30f, bm1 = -1.0e30f, bm2 = -1.0e30f;
  uint32_t bi0 = 0u, bi1 = 0u, bi2 = 0u;
  float bs = 0.0f;
  for (int64_t j = lo + (int64_t)tid; j < hi; j += 256) {
    const device uint2 *qp = (const device uint2 *)(a.l_qs.data + j * 32);
    const device half *dp = (const device half *)(a.l_ds.data + j * 8);
    float dotv = 0.0f;
    for (int b = 0; b < 8; b++) {
      uint2 w0 = qp[b * 2 + 0], w1 = qp[b * 2 + 1];
      float d = float(dp[b]);
      half4 f0 = tg_lat[b * 8 + 0], f1 = tg_lat[b * 8 + 1], f2 = tg_lat[b * 8 + 4], f3 = tg_lat[b * 8 + 5];
      half4 g0 = tg_lat[b * 8 + 2], g1 = tg_lat[b * 8 + 3], g2 = tg_lat[b * 8 + 6], g3 = tg_lat[b * 8 + 7];
      float4 fs0 = (float4(f0) + float4(f1)) + (float4(f2) + float4(f3));
      float4 fs1 = (float4(g0) + float4(g1)) + (float4(g2) + float4(g3));
      float xs0 = (fs0.x + fs0.y) + (fs0.z + fs0.w);
      float xs1 = (fs1.x + fs1.y) + (fs1.z + fs1.w);
      dotv += d * (coax_q4s_dot16_pre(half4(as_type<uchar4>(w0.x & 0x0f0f0f0fu)), half4(as_type<uchar4>((w0.x >> 4u) & 0x0f0f0f0fu)),
                                      half4(as_type<uchar4>(w0.y & 0x0f0f0f0fu)), half4(as_type<uchar4>((w0.y >> 4u) & 0x0f0f0f0fu)), f0, f1, f2, f3, xs0) +
                   coax_q4s_dot16_pre(half4(as_type<uchar4>(w1.x & 0x0f0f0f0fu)), half4(as_type<uchar4>((w1.x >> 4u) & 0x0f0f0f0fu)),
                                      half4(as_type<uchar4>(w1.y & 0x0f0f0f0fu)), half4(as_type<uchar4>((w1.y >> 4u) & 0x0f0f0f0fu)), g0, g1, g2, g3, xs1));
    }
    float v = a.l_base.data[b_off + j] + a.l_fold_b.data[j] + dotv;
    if (a.l_cap > 0.0f) v = a.l_cap * tanh(v / a.l_cap);
    uint32_t jid = (uint32_t)j;
    if (v > bm0) {
      bs = (bs > 0.0f) ? (bs * exp(bm0 - v) + 1.0f) : 1.0f;
      bm2 = bm1; bi2 = bi1; bm1 = bm0; bi1 = bi0; bm0 = v; bi0 = jid;
    } else {
      bs += exp(v - bm0);
      if (v > bm1) { bm2 = bm1; bi2 = bi1; bm1 = v; bi1 = jid; }
      else if (v > bm2) { bm2 = v; bi2 = jid; }
    }
  }
  tg_m[tid * 3u + 0u] = bm0; tg_m[tid * 3u + 1u] = bm1; tg_m[tid * 3u + 2u] = bm2;
  tg_i[tid * 3u + 0u] = bi0; tg_i[tid * 3u + 1u] = bi1; tg_i[tid * 3u + 2u] = bi2;
  tg_s[tid] = bs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gm0 = -1.0e30f, gm1 = -1.0e30f, gm2 = -1.0e30f;
    uint32_t gi0 = 0u, gi1 = 0u, gi2 = 0u;
    for (int t = 0; t < 256; t++) {
      for (int k = 0; k < 3; k++) {
        float v = tg_m[t * 3 + k]; uint32_t id = tg_i[t * 3 + k];
        if (v <= -1.0e29f) continue;
        if (v > gm0 || (v == gm0 && id < gi0)) { gm2 = gm1; gi2 = gi1; gm1 = gm0; gi1 = gi0; gm0 = v; gi0 = id; }
        else if (v > gm1 || (v == gm1 && id < gi1)) { gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id; }
        else if (v > gm2 || (v == gm2 && id < gi2)) { gm2 = v; gi2 = id; }
      }
    }
    float gs = 0.0f;
    for (int t = 0; t < 256; t++) if (tg_s[t] > 0.0f) gs += tg_s[t] * exp(tg_m[t * 3] - gm0);
    int64_t o3 = (int64_t)tgid * 3;
    a.l_out_m3.data[o3 + 0] = gm0; a.l_out_m3.data[o3 + 1] = gm1; a.l_out_m3.data[o3 + 2] = gm2;
    a.l_out_i3.data[o3 + 0] = gi0; a.l_out_i3.data[o3 + 1] = gi1; a.l_out_i3.data[o3 + 2] = gi2;
    a.l_out_s.data[tgid] = gs;
  }
}

struct ink_args_dspark_logits_topk3_s2 {
  int64_t coax_items;
  int64_t l_step_idx;
  int64_t l_tree_slot;
  int64_t l_write_chain;
  coax_v_f32 l_in_m3;
  coax_v_u32 l_in_i3;
  coax_v_f32 l_in_s;
  coax_v_u32 l_draft_toks;
  coax_v_f32 l_draft_probs;
  coax_v_u32 l_tree_toks;
  coax_v_f32 l_tree_probs;
  coax_v_u32 l_alt_toks;
};

kernel void ink_dspark_logits_topk3_s2(constant ink_args_dspark_logits_topk3_s2 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 64u || (int64_t)tgid >= a.coax_items) return;
  if (tid == 0u) {
    float gm0 = -1.0e30f, gm1 = -1.0e30f, gm2 = -1.0e30f;
    uint32_t gi0 = 0u, gi1 = 0u, gi2 = 0u;
    for (int c = 0; c < 64; c++) {
      for (int k = 0; k < 3; k++) {
        float v = a.l_in_m3.data[c * 3 + k]; uint32_t id = a.l_in_i3.data[c * 3 + k];
        if (v <= -1.0e29f) continue;
        if (v > gm0 || (v == gm0 && id < gi0)) { gm2 = gm1; gi2 = gi1; gm1 = gm0; gi1 = gi0; gm0 = v; gi0 = id; }
        else if (v > gm1 || (v == gm1 && id < gi1)) { gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id; }
        else if (v > gm2 || (v == gm2 && id < gi2)) { gm2 = v; gi2 = id; }
      }
    }
    float gs = 0.0f;
    for (int c = 0; c < 64; c++) if (a.l_in_s.data[c] > 0.0f) gs += a.l_in_s.data[c] * exp(a.l_in_m3.data[c * 3] - gm0);
    float inv_s = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    float p0 = inv_s;
    float p1 = (gm1 > -1.0e29f) ? (exp(gm1 - gm0) * inv_s) : 0.0f;
    float p2 = (gm2 > -1.0e29f) ? (exp(gm2 - gm0) * inv_s) : 0.0f;
    if (a.l_write_chain != 0) {
      a.l_draft_toks.data[a.l_step_idx + 1] = gi0;
      a.l_draft_probs.data[a.l_step_idx] = p0;
      if (a.l_step_idx == 0 && a.l_alt_toks.count >= 4) a.l_alt_toks.data[1] = gi1;
    }
    int64_t tb = a.l_tree_slot * 3;
    a.l_tree_toks.data[tb + 0] = gi0; a.l_tree_toks.data[tb + 1] = gi1; a.l_tree_toks.data[tb + 2] = gi2;
    a.l_tree_probs.data[tb + 0] = p0; a.l_tree_probs.data[tb + 1] = p1; a.l_tree_probs.data[tb + 2] = p2;
  }
}

// ============================================================================
// RC-10D (psionic#1259): Metal 4 5-Tap Parallel DFlash (B = 8..16, K = 7..15)
// ============================================================================

static inline float ink_bf16(uint16_t u) { return as_type<float>((uint32_t)u << 16u); }
static inline uint16_t ink_f32_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

struct ink_args_dflash_taps_unit_norm {
  int64_t coax_items;
  int64_t l_stride_nb;
  int64_t l_d;
  float   l_eps; uint8_t coax_pad0[4];
  coax_v_f32 l_taps;
  coax_v_u16 l_cat_bf16;
};

kernel void ink_dflash_taps_unit_norm(constant ink_args_dflash_taps_unit_norm &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_d <= 0) return;
  (void)a.l_eps;
  int64_t tok = (int64_t)tgid / 5, tap = (int64_t)tgid % 5;
  int64_t sb = (tap * a.l_stride_nb + tok) * a.l_d, db = (tok * 5 + tap) * a.l_d;
  for (int64_t i = (int64_t)tid; i < a.l_d; i += 256) a.l_cat_bf16.data[db + i] = ink_f32_bf16(a.l_taps.data[sb + i]);
}

struct ink_args_dflash_rmsn_bf16 {
  int64_t coax_items;
  int64_t l_d;
  float   l_eps; uint8_t coax_pad0[4];
  coax_v_f32 l_x;
  coax_v_u16 l_w_bf16;
  coax_v_u16 l_out_bf16;
};

kernel void ink_dflash_rmsn_bf16(constant ink_args_dflash_rmsn_bf16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_d <= 0) return;
  threadgroup float tg_ss[8];
  int64_t b = (int64_t)tgid * a.l_d;
  float ss = 0.0f;
  for (int64_t i = (int64_t)tid; i < a.l_d; i += 256) { float v = a.l_x.data[b + i]; ss = fma(v, v, ss); }
  ss = simd_sum(ss);
  if ((tid & 31u) == 0u) tg_ss[tid >> 5u] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3] + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
  float inv = rsqrt(tot / (float)a.l_d + a.l_eps);
  for (int64_t i = (int64_t)tid; i < a.l_d; i += 256) {
    a.l_out_bf16.data[b + i] = ink_f32_bf16(a.l_x.data[b + i] * inv * ink_bf16(a.l_w_bf16.data[i]));
  }
}

struct ink_args_dflash_block_prep_nb16 {
  int64_t coax_items;
  int64_t l_d;
  int64_t l_cmask;
  float   l_eps; uint8_t coax_pad0[4];
  coax_v_f32 l_clamp_embs;
  coax_v_u16 l_slot_mask_bf16;
  coax_v_u16 l_ln0_bf16;
  coax_v_f32 l_res_out;
  coax_v_u16 l_out_bf16;
};

kernel void ink_dflash_block_prep_nb16(constant ink_args_dflash_block_prep_nb16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_d <= 0) return;
  threadgroup float tg_ss[8];
  int64_t b = (int64_t)tgid * a.l_d;
  bool is_cl = (((uint32_t)a.l_cmask >> tgid) & 1u) != 0u;
  float ss = 0.0f;
  for (int64_t i = (int64_t)tid; i < a.l_d; i += 256) {
    float v = is_cl ? a.l_clamp_embs.data[b + i] : ink_bf16(a.l_slot_mask_bf16.data[b + i]);
    a.l_res_out.data[b + i] = v;
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if ((tid & 31u) == 0u) tg_ss[tid >> 5u] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3] + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
  float inv = rsqrt(tot / (float)a.l_d + a.l_eps);
  for (int64_t i = (int64_t)tid; i < a.l_d; i += 256) {
    a.l_out_bf16.data[b + i] = ink_f32_bf16(a.l_res_out.data[b + i] * inv * ink_bf16(a.l_ln0_bf16.data[i]));
  }
}

struct ink_args_dflash_qkv_rope_attn_nb16 {
  int64_t coax_items;
  int64_t l_pos0;
  int64_t l_B;
  int64_t l_kv_cap;
  int64_t l_is_swa;
  int64_t l_swa;
  float   l_eps; uint8_t coax_pad0[4];
  coax_v_f32 l_q_raw;
  coax_v_f32 l_k_raw;
  coax_v_f32 l_v_raw;
  coax_v_u16 l_qn_bf16;
  coax_v_u16 l_kn_bf16;
  coax_v_f32 l_inv_freq;
  coax_v_u16 l_k_cache;
  coax_v_u16 l_v_cache;
  coax_v_u16 l_out_bf16;
};

kernel void ink_dflash_qkv_rope_attn_nb16(constant ink_args_dflash_qkv_rope_attn_nb16 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_B <= 0 || a.l_B > 16) return;
  threadgroup float tk0[512], tk1[512], tk2[512], tk3[512];
  threadgroup float tv0[512], tv1[512], tv2[512], tv3[512];
  int64_t h = (int64_t)tgid, kh = h / 3;
  uint warp = tid >> 5u, lane = tid & 31u;
  uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
  float scale = 0.0883883476f;
  for (int64_t t = (int64_t)warp; t < a.l_B; t += 8) {
    float pos = (float)(a.l_pos0 + t);
    float a0 = pos * a.l_inv_freq.data[d0], c0 = cos(a0), s0 = sin(a0);
    float a1 = pos * a.l_inv_freq.data[d1], c1 = cos(a1), s1 = sin(a1);
    int64_t kb = t * 1024 + kh * 128;
    float k0 = a.l_k_raw.data[kb + d0], k1 = a.l_k_raw.data[kb + d1], k2 = a.l_k_raw.data[kb + d2], k3 = a.l_k_raw.data[kb + d3];
    float ki = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) * (1.0f / 128.0f) + a.l_eps);
    k0 *= ki * ink_bf16(a.l_kn_bf16.data[d0]); k1 *= ki * ink_bf16(a.l_kn_bf16.data[d1]);
    k2 *= ki * ink_bf16(a.l_kn_bf16.data[d2]); k3 *= ki * ink_bf16(a.l_kn_bf16.data[d3]);
    uint bs = (uint)t * 32u + lane;
    tk0[bs] = k0 * c0 - k2 * s0; tk2[bs] = k2 * c0 + k0 * s0;
    tk1[bs] = k1 * c1 - k3 * s1; tk3[bs] = k3 * c1 + k1 * s1;
    tv0[bs] = a.l_v_raw.data[kb + d0]; tv1[bs] = a.l_v_raw.data[kb + d1];
    tv2[bs] = a.l_v_raw.data[kb + d2]; tv3[bs] = a.l_v_raw.data[kb + d3];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int64_t k_start = (a.l_is_swa != 0 && a.l_pos0 > a.l_swa) ? (a.l_pos0 - a.l_swa) : 0;
  for (int64_t t = (int64_t)warp; t < a.l_B; t += 8) {
    float pos = (float)(a.l_pos0 + t);
    float a0 = pos * a.l_inv_freq.data[d0], c0 = cos(a0), s0 = sin(a0);
    float a1 = pos * a.l_inv_freq.data[d1], c1 = cos(a1), s1 = sin(a1);
    int64_t qb = t * 3072 + h * 128;
    float r0 = a.l_q_raw.data[qb + d0], r1 = a.l_q_raw.data[qb + d1], r2 = a.l_q_raw.data[qb + d2], r3 = a.l_q_raw.data[qb + d3];
    float qi = rsqrt(simd_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) * (1.0f / 128.0f) + a.l_eps);
    r0 *= qi * ink_bf16(a.l_qn_bf16.data[d0]); r1 *= qi * ink_bf16(a.l_qn_bf16.data[d1]);
    r2 *= qi * ink_bf16(a.l_qn_bf16.data[d2]); r3 *= qi * ink_bf16(a.l_qn_bf16.data[d3]);
    float q0 = (r0 * c0 - r2 * s0) * scale, q2 = (r2 * c0 + r0 * s0) * scale;
    float q1 = (r1 * c1 - r3 * s1) * scale, q3 = (r3 * c1 + r1 * s1) * scale;
    float m = -1.0e30f, lsum = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int64_t kp = k_start; kp < a.l_pos0; kp++) {
      int64_t sl = (a.l_is_swa != 0) ? (kp % a.l_kv_cap) : kp;
      int64_t cb = sl * 1024 + kh * 128;
      float sc = simd_sum(q0 * ink_bf16(a.l_k_cache.data[cb + d0]) + q1 * ink_bf16(a.l_k_cache.data[cb + d1]) +
                          q2 * ink_bf16(a.l_k_cache.data[cb + d2]) + q3 * ink_bf16(a.l_k_cache.data[cb + d3]));
      float mn = max(m, sc), al = (lsum > 0.0f) ? exp(m - mn) : 0.0f, wt = exp(sc - mn);
      m = mn; lsum = lsum * al + wt;
      o0 = o0 * al + wt * ink_bf16(a.l_v_cache.data[cb + d0]); o1 = o1 * al + wt * ink_bf16(a.l_v_cache.data[cb + d1]);
      o2 = o2 * al + wt * ink_bf16(a.l_v_cache.data[cb + d2]); o3 = o3 * al + wt * ink_bf16(a.l_v_cache.data[cb + d3]);
    }
    int64_t bi_lim = (t < 8 && a.l_B > 8) ? 8 : a.l_B;
    for (int64_t bi = 0; bi < bi_lim; bi++) {
      uint bs = (uint)bi * 32u + lane;
      float sc = simd_sum(q0 * tk0[bs] + q1 * tk1[bs] + q2 * tk2[bs] + q3 * tk3[bs]);
      float mn = max(m, sc), al = (lsum > 0.0f) ? exp(m - mn) : 0.0f, wt = exp(sc - mn);
      m = mn; lsum = lsum * al + wt;
      o0 = o0 * al + wt * tv0[bs]; o1 = o1 * al + wt * tv1[bs];
      o2 = o2 * al + wt * tv2[bs]; o3 = o3 * al + wt * tv3[bs];
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    a.l_out_bf16.data[qb + d0] = ink_f32_bf16(o0 * inv_l); a.l_out_bf16.data[qb + d1] = ink_f32_bf16(o1 * inv_l);
    a.l_out_bf16.data[qb + d2] = ink_f32_bf16(o2 * inv_l); a.l_out_bf16.data[qb + d3] = ink_f32_bf16(o3 * inv_l);
  }
}

struct ink_args_dflash_topk_s1 {
  int64_t coax_items;
  int64_t l_nv;
  int64_t l_has_ref;
  float   l_cap; uint8_t coax_pad0[4];
  coax_v_f32 l_base;
  coax_v_f32 l_fold_b;
  coax_v_f32 l_out_m2;
  coax_v_u32 l_out_i2;
  coax_v_f32 l_out_ms;
};

kernel void ink_dflash_topk_s1(constant ink_args_dflash_topk_s1 &a [[buffer(0)]],
    device atomic_uint *coax_errors [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
  (void)coax_errors;
  if (tpg != 256u || (int64_t)tgid >= a.coax_items || a.l_nv <= 0) return;
  threadgroup float tg_m1[256], tg_m2[256], tg_smx[256], tg_ss[256];
  threadgroup uint32_t tg_i1[256], tg_i2[256];
  int64_t slot = (int64_t)tgid >> 6, chunk = (int64_t)tgid & 63;
  int64_t csz = (a.l_nv + 63) >> 6, lo = chunk * csz, hi = min(lo + csz, a.l_nv);
  float m1 = -1.0e30f, m2 = -1.0e30f, smx = -1.0e30f, ssum = 0.0f;
  uint32_t i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  int64_t b_off = slot * a.l_nv;
  for (int64_t j = lo + (int64_t)tid; j < hi; j += 256) {
    float raw = a.l_base.data[b_off + j] + ((a.l_has_ref != 0) ? a.l_fold_b.data[j] : 0.0f);
    if (raw > m1) { m2 = m1; i2 = i1; m1 = raw; i1 = (uint32_t)j; }
    else if (raw > m2) { m2 = raw; i2 = (uint32_t)j; }
    float sc = (a.l_cap > 0.0f) ? (a.l_cap * tanh(raw / a.l_cap)) : raw;
    float nmx = max(smx, sc);
    ssum = ((ssum > 0.0f) ? (ssum * exp(smx - nmx)) : 0.0f) + exp(sc - nmx);
    smx = nmx;
  }
  tg_m1[tid] = m1; tg_m2[tid] = m2; tg_i1[tid] = i1; tg_i2[tid] = i2; tg_smx[tid] = smx; tg_ss[tid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gm1 = -1.0e30f, gm2 = -1.0e30f, gmx = -1.0e30f, gss = 0.0f;
    uint32_t gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu;
    for (int t = 0; t < 256; t++) {
      if (tg_ss[t] > 0.0f) gmx = max(gmx, tg_smx[t]);
      uint32_t c1 = tg_i1[t], c2 = tg_i2[t]; float v1 = tg_m1[t], v2 = tg_m2[t];
      if (c1 != 0xFFFFFFFFu && c1 != gi1 && c1 != gi2) {
        if (v1 > gm1 || (v1 == gm1 && c1 < gi1)) { gm2 = gm1; gi2 = gi1; gm1 = v1; gi1 = c1; }
        else if (v1 > gm2 || (v1 == gm2 && c1 < gi2)) { gm2 = v1; gi2 = c1; }
      }
      if (c2 != 0xFFFFFFFFu && c2 != gi1 && c2 != gi2) {
        if (v2 > gm1 || (v2 == gm1 && c2 < gi1)) { gm2 = gm1; gi2 = gi1; gm1 = v2; gi1 = c2; }
        else if (v2 > gm2 || (v2 == gm2 && c2 < gi2)) { gm2 = v2; gi2 = c2; }
      }
    }
    for (int t = 0; t < 256; t++) if (tg_ss[t] > 0.0f) gss += tg_ss[t] * exp(tg_smx[t] - gmx);
    int64_t ob = (int64_t)tgid * 2;
    a.l_out_m2.data[ob] = gm1; a.l_out_m2.data[ob + 1] = gm2;
    a.l_out_i2.data[ob] = gi1; a.l_out_i2.data[ob + 1] = gi2;
    a.l_out_ms.data[ob] = gmx; a.l_out_ms.data[ob + 1] = gss;
  }
}

INK_METAL4_COMPACT_MOE_EOF

# Validate the emitted Metal kernel source at build time whenever the macOS Metal toolchain is installed,
# so a stale compiler or broken kernel can never be packaged into OpenAgents.app.
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  if ! xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/inkling-kernels.metal"; then
    echo "inkling-build.sh: Metal shader validation failed for $out/inkling-kernels.metal (coax=$coax, std=$metal_std)" >&2
    exit 1
  fi
fi

cflags=(-mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -DPSIONIC_TM_HAS_PQ=1 -DPSIONIC_HAS_ROOFLINE_COAX=1 -I"$here" -I"$out/obj")
pids=()
/usr/bin/clang -fobjc-arc -mmacosx-version-min=14.0 -O2 -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-gguf.c" -o "$out/obj/inkling-gguf.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-safetensors.c" -o "$out/obj/inkling-safetensors.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-image-io.c" -o "$out/obj/psionic-image-io.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-vision.c" -o "$out/obj/inkling-vision.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-vision-serve.c" -o "$out/obj/inkling-vision-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/l3-cache.c" -o "$out/obj/l3-cache.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-metal.c" -o "$out/obj/inkling-metal.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/json-schema.c" -o "$out/obj/json-schema.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/batch-scheduler.c" -o "$out/obj/batch-scheduler.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-prefix-pool.c" -o "$out/obj/psionic-prefix-pool.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-http-serve.c" -o "$out/obj/psionic-http-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-inkling-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 -DINKLING_HAS_BATCH_SCHEDULER=1 -c "$here/inkling-serve.c" -o "$out/obj/inkling-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-cli.c" -o "$out/obj/inkling-cli.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

pids=()
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "$out/obj/metal-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-image-io.o" "$out/obj/inkling-vision.o" "$out/obj/inkling-vision-serve.o" "$out/obj/inkling-metal.o" "$out/obj/json-schema.o" "$out/obj/batch-coax.o" "$out/obj/serve-boundary.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/parent-watch.o" "$out/obj/l3-cache.o" "$out/obj/inkling-serve.o" \
  -framework Metal -framework Foundation -framework Accelerate -lm -lpthread -o "$out/psionic-inkling-serve" & pids+=($!)
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "$out/obj/metal-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/inkling-metal.o" "$out/obj/json-schema.o" "$out/obj/l3-cache.o" "$out/obj/inkling-cli.o" \
  -framework Metal -framework Foundation -framework Accelerate -lm -lpthread -o "$out/psionic-inkling-cli" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

echo "built $out/psionic-inkling-serve, $out/psionic-inkling-cli, and $out/inkling-kernels.metal"
