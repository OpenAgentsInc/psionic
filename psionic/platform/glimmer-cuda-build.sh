#!/usr/bin/env bash
# Firm reason: 5 (thin build wrapper around coax cuda, coax c, C/C++ compilers, and optional NVRTC/ptxas .ptxb bundle packing; holds no runtime logic)
# Builds the native Psionic NVIDIA CUDA runtime & OpenAI HTTP SSE server for Meta Muse Glimmer 1.5 (30B + DFlash-2 + SuffixDrafter):
#   - glimmer-kernels-cuda.cu   (emitted from psionic/lib/glimmer/cuda-kernels.coax via coax cuda)
#   - glimmer-kernels-cuda.ptxb (precompiled native CUBIN + PTX fallback bundle when NVRTC+ptxas is present)
#   - psionic-glimmer-serve     (local HTTP /v1/chat/completions SSE server + CLI runner on CUDA)
# Usage: psionic/platform/glimmer-cuda-build.sh [OUT_DIR]
#        COAX=skip psionic/platform/glimmer-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
if [[ "$coax" != "skip" && -z "$coax" ]]; then
  wt_main="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
  for cand in "$repo" "$repo/vendor/coax" ${wt_main:+"$wt_main" "$wt_main/vendor/coax"} "$repo/.." "$repo/../.."; do
    [[ -d "$cand/coax" ]] || continue
    cand_abs="$(cd "$cand" && pwd -P)"
    prov="$cand_abs/coax/provenance.sh"
    coax_root="$(cd "$(dirname "$(cd "$cand_abs/coax" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$cand_abs")"
    verify_coax_dir() {
      local dir="$1"
      [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
      "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
    }
    if [[ -x "$prov" ]]; then
      if verify_coax_dir "$cand_abs/coax/bin"; then
        coax="$cand_abs/coax/bin/coax"
        break
      fi
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
        break
      fi
      main_wt="$(git -C "$cand_abs" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}')"
      if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
        coax="$main_wt/coax/bin/coax"
        break
      elif [[ -x "$cand_abs/coax/build.sh" ]]; then
        "$cand_abs/coax/build.sh"
        coax="$cand_abs/coax/bin/coax"
        break
      fi
    elif [[ -x "$cand_abs/coax/bin/coax" ]]; then
      coax="$cand_abs/coax/bin/coax"
      break
    fi
  done
fi

out="${1:-$repo/psionic/build-glimmer}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/glimmer-kernels-cuda.cu" && -s "$out/obj/glimmer-config-gen.c" && -s "$out/obj/glimmer-config-gen.h" && -s "$out/obj/serve-boundary.c" && -s "$out/obj/serve-boundary.h" && -s "$out/psionic-glimmer-serve.seccomp.h" ]] || {
    echo "glimmer-cuda-build.sh: COAX=skip requires pre-emitted $out/glimmer-kernels-cuda.cu, $out/obj/{glimmer-config-gen,serve-boundary}.{c,h}, and $out/psionic-glimmer-serve.seccomp.h" >&2
    exit 1
  }
else
  [[ -x "$coax" ]] || { echo "glimmer-cuda-build.sh: coax not found (run coax/build.sh or set COAX)" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-}"
  if [[ -z "$coax_lib" ]]; then
    for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$repo/../coax/lib" "$repo/../../coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
      if [[ -d "$d" ]]; then
        coax_lib="$(cd "$d" && pwd -P)"
        break
      fi
    done
  fi
  [[ -d "$coax_lib" ]] || { echo "glimmer-cuda-build.sh: coax/lib not found" >&2; exit 1; }
  coax_pkg=(--pkg "coax=$coax_lib")

  gl_bundle="$out/obj/glimmer-coax-bundle.coax"
  cat > "$gl_bundle" <<EOF
#load "$repo/psionic/lib/glimmer/config.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
EOF

  pids=()
  psionic_coax_emit "$out/glimmer-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/glimmer/cuda-kernels.coax" "${coax_pkg[@]}" --release > "$out/glimmer-kernels-cuda.cu" & pids+=($!)
  psionic_coax_emit "$out/glimmer-config.notes.jsonl" "$coax" c "$gl_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/glimmer-config-gen.h" > "$out/obj/glimmer-config-gen.c" & pids+=($!)
  psionic_coax_sandbox "$out" "psionic-glimmer-serve" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/glimmer/config.coax" \
    "$repo/psionic/lib/qwen4/ngram-ast-draft.coax" \
    "$repo/psionic/lib/kernel-spill-policy.coax" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  python3 - "$out/glimmer-kernels-cuda.cu" << 'PY'
import re, sys

cu_file = sys.argv[1]
src = open(cu_file, "r", encoding="utf-8").read()

helpers = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define GL_SM120A_ENABLED 1
#else
#define GL_SM120A_ENABLED 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GL_SM80_INT8_MMA 1
#else
#define GL_SM80_INT8_MMA 0
#endif

#if GL_SM120A_ENABLED
static __device__ __forceinline__ void gl_sm120_mma_nvfp4_m16n8k64(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
    "%10, {0, 0}, %11, {0, 0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
  );
}
#endif

#if GL_SM80_INT8_MMA
static __device__ __forceinline__ float gl_e2m1_dev(uint32_t nib) {
  float mag = (float)((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu) * 0.5f;
  return (nib & 8u) ? -mag : mag;
}
static __device__ __forceinline__ float gl_ue4m3_dev(uint32_t code) {
  uint32_t c = code & 127u;
  if (c == 127u) return 0.0f;
  uint32_t e = (c >> 3) & 15u;
  uint32_t m = c & 7u;
  return e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : ((float)m * 0.001953125f);
}
static __device__ __forceinline__ uint32_t gl_pack2_bf16_dev(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}
static __device__ __forceinline__ void gl_sm80_mma_bf16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}
static __device__ __forceinline__ int32_t gl_dp4a_dev(uint32_t a, uint32_t b, int32_t c) {
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
static __device__ __forceinline__ uint32_t gl_fq4_lo16_s8x4_dev(uint32_t h_in) {
  uint32_t h = h_in & 0xFFFFu;
  uint32_t t = (h | (h << 8)) & 0x00FF00FFu;
  uint32_t u = (t | (t << 4)) & 0x0F0F0F0Fu;
  uint32_t b7 = u & 0x07070707u;
  uint32_t n3 = ((u ^ 0x08080808u) & 0x08080808u) >> 3;
  return b7 | (n3 * 0xF8u);
}
static __device__ __forceinline__ float gl_f16_dev(uint16_t h) {
  float r;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ void gl_sm80_mma_s8_m16n8k32(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}
static __device__ __forceinline__ uint32_t gl_quad_pick_u4_dev(uint4 v, int src, int lt) {
  uint32_t vx = __shfl_sync(0xFFFFFFFFu, v.x, src);
  uint32_t vy = __shfl_sync(0xFFFFFFFFu, v.y, src);
  uint32_t vz = __shfl_sync(0xFFFFFFFFu, v.z, src);
  uint32_t vw = __shfl_sync(0xFFFFFFFFu, v.w, src);
  return (lt < 2) ? ((lt == 0) ? vx : vy) : ((lt == 2) ? vz : vw);
}
static __device__ __forceinline__ uint16_t gl_f32_to_f16_dev(float v) {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h) : "f"(v));
  return h;
}
static __device__ __forceinline__ int32_t gl_rtne_s8_dev(float v) {
  float c = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
  return (int32_t)c;
}
#endif
"""

repls = {
"gl_nvfp4_w4a4_gemm_16": r"""extern "C" __global__ void gl_nvfp4_w4a4_gemm_16(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_out_row_off, int64_t l_out_stride, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_w_row_s2, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_out_f32) {
#if GL_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tok <= 0 || (l_cols & 63) != 0) return;
  const bool split4 = (l_rows <= 8704);
  const int tile_r  = split4 ? 16 : 32;
  const int ksplit  = split4 ? 4  : 2;
  int64_t rtiles = (l_rows + tile_r - 1) / tile_r;
  int64_t r_cta = (item % rtiles) * tile_r;
  int64_t t0    = (item / rtiles) * 16;
  if (r_cta >= l_rows || t0 >= l_n_tok) return;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, quad = lane & 28;
  int wr = split4 ? 0 : (warp >> 1);
  int wk = split4 ? warp : (warp & 1);
  int64_t gr0 = r_cta + wr * 16 + g, gr1 = gr0 + 8, grs = r_cta + wr * 16 + g + ((lt & 1) << 3);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if ((l_cols & 255) == 0) {
    int64_t n_k256 = l_cols >> 8, qw4 = l_cols >> 5;
    const uint4 *w4  = reinterpret_cast<const uint4 *>(l_w_nvfp4.data);
    const uint4 *ws4 = reinterpret_cast<const uint4 *>(l_w_scales.data);
    for (int64_t k256 = wk; k256 < n_k256; k256 += ksplit) {
      uint4 wl_a = (gr0 < l_rows) ? __ldg(&w4[gr0 * qw4 + k256 * 8 + lt])     : make_uint4(0u, 0u, 0u, 0u);
      uint4 wh_a = (gr1 < l_rows) ? __ldg(&w4[gr1 * qw4 + k256 * 8 + lt])     : make_uint4(0u, 0u, 0u, 0u);
      uint4 wl_b = (gr0 < l_rows) ? __ldg(&w4[gr0 * qw4 + k256 * 8 + 4 + lt]) : make_uint4(0u, 0u, 0u, 0u);
      uint4 wh_b = (gr1 < l_rows) ? __ldg(&w4[gr1 * qw4 + k256 * 8 + 4 + lt]) : make_uint4(0u, 0u, 0u, 0u);
      uint4 sfa4 = (grs < l_rows) ? __ldg(&ws4[grs * n_k256 + k256])          : make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int s = 0; s < 4; s++) {
        uint4 wl = (s < 2) ? wl_a : wl_b;
        uint4 wh = (s < 2) ? wh_a : wh_b;
        int sl = (s & 1) * 2;
        uint32_t a0 = gl_quad_pick_u4_dev(wl, quad + sl + 0, lt);
        uint32_t a1 = gl_quad_pick_u4_dev(wh, quad + sl + 0, lt);
        uint32_t a2 = gl_quad_pick_u4_dev(wl, quad + sl + 1, lt);
        uint32_t a3 = gl_quad_pick_u4_dev(wh, quad + sl + 1, lt);
        uint32_t sfa = (s < 2) ? ((s == 0) ? sfa4.x : sfa4.y) : ((s == 2) ? sfa4.z : sfa4.w);
        int64_t k64 = k256 * 4 + s;
        int64_t gt0 = t0 + g, gt1 = t0 + 8 + g;
        uint32_t b0_0  = (gt0 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt0 * qwords + k64 * 8 + lt])     : 0u;
        uint32_t b0_1  = (gt0 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt0 * qwords + k64 * 8 + 4 + lt]) : 0u;
        uint32_t sfb_0 = (gt0 < l_n_tok) ? __ldg(&l_x_scales.data[gt0 * n_k64 + k64])              : 0u;
        gl_sm120_mma_nvfp4_m16n8k64(acc0, a0, a1, a2, a3, b0_0, b0_1, sfa, sfb_0);
        if (t0 + 8 < l_n_tok) {
          uint32_t b1_0  = (gt1 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt1 * qwords + k64 * 8 + lt])     : 0u;
          uint32_t b1_1  = (gt1 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt1 * qwords + k64 * 8 + 4 + lt]) : 0u;
          uint32_t sfb_1 = (gt1 < l_n_tok) ? __ldg(&l_x_scales.data[gt1 * n_k64 + k64])              : 0u;
          gl_sm120_mma_nvfp4_m16n8k64(acc1, a0, a1, a2, a3, b1_0, b1_1, sfa, sfb_1);
        }
      }
    }
  } else {
    for (int64_t k64 = wk; k64 < n_k64; k64 += ksplit) {
      int64_t c0_u32 = k64 * 8 + lt;
      uint32_t a0  = (gr0 < l_rows) ? __ldg(&l_w_nvfp4.data[gr0 * qwords + c0_u32])     : 0u;
      uint32_t a1  = (gr1 < l_rows) ? __ldg(&l_w_nvfp4.data[gr1 * qwords + c0_u32])     : 0u;
      uint32_t a2  = (gr0 < l_rows) ? __ldg(&l_w_nvfp4.data[gr0 * qwords + c0_u32 + 4]) : 0u;
      uint32_t a3  = (gr1 < l_rows) ? __ldg(&l_w_nvfp4.data[gr1 * qwords + c0_u32 + 4]) : 0u;
      uint32_t sfa = (grs < l_rows) ? __ldg(&l_w_scales.data[grs * n_k64 + k64])        : 0u;
      int64_t gt0 = t0 + g, gt1 = t0 + 8 + g;
      uint32_t b0_0  = (gt0 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt0 * qwords + c0_u32])     : 0u;
      uint32_t b0_1  = (gt0 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt0 * qwords + c0_u32 + 4]) : 0u;
      uint32_t sfb_0 = (gt0 < l_n_tok) ? __ldg(&l_x_scales.data[gt0 * n_k64 + k64])        : 0u;
      gl_sm120_mma_nvfp4_m16n8k64(acc0, a0, a1, a2, a3, b0_0, b0_1, sfa, sfb_0);
      if (t0 + 8 < l_n_tok) {
        uint32_t b1_0  = (gt1 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt1 * qwords + c0_u32])     : 0u;
        uint32_t b1_1  = (gt1 < l_n_tok) ? __ldg(&l_x_nvfp4.data[gt1 * qwords + c0_u32 + 4]) : 0u;
        uint32_t sfb_1 = (gt1 < l_n_tok) ? __ldg(&l_x_scales.data[gt1 * n_k64 + k64])        : 0u;
        gl_sm120_mma_nvfp4_m16n8k64(acc1, a0, a1, a2, a3, b1_0, b1_1, sfa, sfb_1);
      }
    }
  }
  __shared__ float sm_red[4][32][8];
  sm_red[warp][lane][0] = acc0[0]; sm_red[warp][lane][1] = acc0[1];
  sm_red[warp][lane][2] = acc0[2]; sm_red[warp][lane][3] = acc0[3];
  sm_red[warp][lane][4] = acc1[0]; sm_red[warp][lane][5] = acc1[1];
  sm_red[warp][lane][6] = acc1[2]; sm_red[warp][lane][7] = acc1[3];
  __syncthreads();
  if (wk == 0) {
    #pragma unroll
    for (int k = 1; k < 4; k++) {
      if (k < ksplit) {
        int sw = split4 ? k : (wr * 2 + k);
        acc0[0] += sm_red[sw][lane][0]; acc0[1] += sm_red[sw][lane][1];
        acc0[2] += sm_red[sw][lane][2]; acc0[3] += sm_red[sw][lane][3];
        acc1[0] += sm_red[sw][lane][4]; acc1[1] += sm_red[sw][lane][5];
        acc1[2] += sm_red[sw][lane][6]; acc1[3] += sm_red[sw][lane][7];
      }
    }
    float s2_0 = (gr0 < l_rows) ? __ldg(&l_w_row_s2.data[gr0]) : 0.0f;
    float s2_1 = (gr1 < l_rows) ? __ldg(&l_w_row_s2.data[gr1]) : 0.0f;
    int64_t gt00 = t0 + lt * 2, gt01 = gt00 + 1, gt10 = gt00 + 8, gt11 = gt00 + 9;
    if (gr0 < l_rows && gt00 < l_n_tok) l_out_f32.data[gt00 * l_out_stride + l_out_row_off + gr0] = acc0[0] * s2_0;
    if (gr0 < l_rows && gt01 < l_n_tok) l_out_f32.data[gt01 * l_out_stride + l_out_row_off + gr0] = acc0[1] * s2_0;
    if (gr1 < l_rows && gt00 < l_n_tok) l_out_f32.data[gt00 * l_out_stride + l_out_row_off + gr1] = acc0[2] * s2_1;
    if (gr1 < l_rows && gt01 < l_n_tok) l_out_f32.data[gt01 * l_out_stride + l_out_row_off + gr1] = acc0[3] * s2_1;
    if (gr0 < l_rows && gt10 < l_n_tok) l_out_f32.data[gt10 * l_out_stride + l_out_row_off + gr0] = acc1[0] * s2_0;
    if (gr0 < l_rows && gt11 < l_n_tok) l_out_f32.data[gt11 * l_out_stride + l_out_row_off + gr0] = acc1[1] * s2_0;
    if (gr1 < l_rows && gt10 < l_n_tok) l_out_f32.data[gt10 * l_out_stride + l_out_row_off + gr1] = acc1[2] * s2_1;
    if (gr1 < l_rows && gt11 < l_n_tok) l_out_f32.data[gt11 * l_out_stride + l_out_row_off + gr1] = acc1[3] * s2_1;
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_nvfp4_w4a4_gemm_64": r"""extern "C" __global__ void gl_nvfp4_w4a4_gemm_64(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_out_row_off, int64_t l_out_stride, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_w_row_s2, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_out_f32) {
#if GL_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tok <= 0 || (l_cols & 63) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 64;
  if (r0 >= l_rows || t0 >= l_n_tok) return;
  int64_t n_k64 = l_cols >> 6;
  int64_t qwords = l_cols >> 3;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5, lane = tid & 31, wr = warp >> 1, wc = warp & 1, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_w[2][64 * 8];
  __shared__ uint32_t sm_x[2][64 * 8];
  __shared__ uint32_t sm_ws[2][64];
  __shared__ uint32_t sm_xs[2][64];
  float acc[2][4][4];
  #pragma unroll
  for (int m = 0; m < 2; m++)
    #pragma unroll
    for (int n = 0; n < 4; n++)
      acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

  auto load_stage = [&](int st, int64_t k64) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128;
      int rl = idx >> 3, w8 = idx & 7;
      int64_t gr = r0 + rl, gt = t0 + rl;
      sm_w[st][idx] = (gr < l_rows)  ? l_w_nvfp4.data[gr * qwords + k64 * 8 + w8] : 0u;
      sm_x[st][idx] = (gt < l_n_tok) ? l_x_nvfp4.data[gt * qwords + k64 * 8 + w8] : 0u;
    }
    if (tid < 64) {
      int64_t gr = r0 + tid, gt = t0 + tid;
      sm_ws[st][tid] = (gr < l_rows)  ? l_w_scales.data[gr * n_k64 + k64] : 0u;
      sm_xs[st][tid] = (gt < l_n_tok) ? l_x_scales.data[gt * n_k64 + k64] : 0u;
    }
  };
  load_stage(0, 0);
  __syncthreads();
  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    int cur = (int)(k64 & 1), nxt = cur ^ 1;
    if (k64 + 1 < n_k64) load_stage(nxt, k64 + 1);
    uint32_t a_reg[2][4], sfa_reg[2];
    #pragma unroll
    for (int m = 0; m < 2; m++) {
      int rb = wr * 32 + m * 16;
      a_reg[m][0] = sm_w[cur][(rb + g) * 8 + lt];
      a_reg[m][1] = sm_w[cur][(rb + g + 8) * 8 + lt];
      a_reg[m][2] = sm_w[cur][(rb + g) * 8 + 4 + lt];
      a_reg[m][3] = sm_w[cur][(rb + g + 8) * 8 + 4 + lt];
      sfa_reg[m]  = sm_ws[cur][rb + g + ((lt & 1) << 3)];
    }
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      int cb = wc * 32 + n * 8;
      uint32_t b0  = sm_x[cur][(cb + g) * 8 + lt];
      uint32_t b1  = sm_x[cur][(cb + g) * 8 + 4 + lt];
      uint32_t sfb = sm_xs[cur][cb + g];
      #pragma unroll
      for (int m = 0; m < 2; m++) {
        gl_sm120_mma_nvfp4_m16n8k64(acc[m][n], a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3], b0, b1, sfa_reg[m], sfb);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int m = 0; m < 2; m++) {
    int64_t gr0 = r0 + wr * 32 + m * 16 + g, gr1 = gr0 + 8;
    float s2_0 = (gr0 < l_rows) ? l_w_row_s2.data[gr0] : 0.0f;
    float s2_1 = (gr1 < l_rows) ? l_w_row_s2.data[gr1] : 0.0f;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      int64_t gt0 = t0 + wc * 32 + n * 8 + lt * 2, gt1 = gt0 + 1;
      if (gr0 < l_rows && gt0 < l_n_tok) l_out_f32.data[gt0 * l_out_stride + l_out_row_off + gr0] = acc[m][n][0] * s2_0;
      if (gr0 < l_rows && gt1 < l_n_tok) l_out_f32.data[gt1 * l_out_stride + l_out_row_off + gr0] = acc[m][n][1] * s2_0;
      if (gr1 < l_rows && gt0 < l_n_tok) l_out_f32.data[gt0 * l_out_stride + l_out_row_off + gr1] = acc[m][n][2] * s2_1;
      if (gr1 < l_rows && gt1 < l_n_tok) l_out_f32.data[gt1 * l_out_stride + l_out_row_off + gr1] = acc[m][n][3] * s2_1;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_fq4_w4a8_mma_16": r"""extern "C" __global__ void gl_fq4_w4a8_mma_16(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_out_row_off, int64_t l_out_stride, coax_v_u32 l_w_packed_u32, coax_v_u32 l_w_so_u32, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc, coax_v_f32 l_out_f32) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tok <= 0 || (l_cols & 255) != 0) return;
  const bool split4 = (l_rows <= 8704);
  const int tile_r  = split4 ? 16 : 32;
  const int ksplit  = split4 ? 4  : 2;
  int64_t rtiles = (l_rows + tile_r - 1) / tile_r;
  int64_t r_cta = (item % rtiles) * tile_r;
  int64_t t0    = (item / rtiles) * 16;
  if (r_cta >= l_rows || t0 >= l_n_tok) return;
  int64_t ng = l_cols >> 8, w_qw4 = l_cols >> 5, x_qw = l_cols >> 2;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, quad = lane & 28;
  int wr = split4 ? 0 : (warp >> 1);
  int wk = split4 ? warp : (warp & 1);
  int64_t gr0 = r_cta + wr * 16 + g, gr1 = gr0 + 8;
  uint32_t h_sh = (uint32_t)((lt & 1) * 16);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(l_w_packed_u32.data);
  float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t grp = wk; grp < ng; grp += ksplit) {
    int32_t d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
    uint4 wl_a = (gr0 < l_rows) ? __ldg(&w4[gr0 * w_qw4 + grp * 8 + lt])     : make_uint4(0u, 0u, 0u, 0u);
    uint4 wh_a = (gr1 < l_rows) ? __ldg(&w4[gr1 * w_qw4 + grp * 8 + lt])     : make_uint4(0u, 0u, 0u, 0u);
    uint4 wl_b = (gr0 < l_rows) ? __ldg(&w4[gr0 * w_qw4 + grp * 8 + 4 + lt]) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wh_b = (gr1 < l_rows) ? __ldg(&w4[gr1 * w_qw4 + grp * 8 + 4 + lt]) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t so0 = (gr0 < l_rows) ? __ldg(&l_w_so_u32.data[gr0 * ng + grp]) : 0u;
    uint32_t so1 = (gr1 < l_rows) ? __ldg(&l_w_so_u32.data[gr1 * ng + grp]) : 0u;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      uint4 wl = (half == 0) ? wl_a : wl_b;
      uint4 wh = (half == 0) ? wh_a : wh_b;
      #pragma unroll
      for (int s = 0; s < 4; s++) {
        int sub = half * 4 + s;
        int src = quad + s;
        uint32_t wlx = __shfl_sync(0xFFFFFFFFu, wl.x, src);
        uint32_t wly = __shfl_sync(0xFFFFFFFFu, wl.y, src);
        uint32_t wlz = __shfl_sync(0xFFFFFFFFu, wl.z, src);
        uint32_t wlw = __shfl_sync(0xFFFFFFFFu, wl.w, src);
        uint32_t whx = __shfl_sync(0xFFFFFFFFu, wh.x, src);
        uint32_t why = __shfl_sync(0xFFFFFFFFu, wh.y, src);
        uint32_t whz = __shfl_sync(0xFFFFFFFFu, wh.z, src);
        uint32_t whw = __shfl_sync(0xFFFFFFFFu, wh.w, src);
        uint32_t a0 = gl_fq4_lo16_s8x4_dev(((lt & 2) ? wly : wlx) >> h_sh);
        uint32_t a1 = gl_fq4_lo16_s8x4_dev(((lt & 2) ? why : whx) >> h_sh);
        uint32_t a2 = gl_fq4_lo16_s8x4_dev(((lt & 2) ? wlw : wlz) >> h_sh);
        uint32_t a3 = gl_fq4_lo16_s8x4_dev(((lt & 2) ? whw : whz) >> h_sh);
        int64_t gt0 = t0 + g, gt1 = t0 + 8 + g;
        int64_t xb0 = gt0 * x_qw + grp * 64 + sub * 8 + lt;
        uint32_t b0_0 = (gt0 < l_n_tok) ? __ldg(&l_x_i8_u32.data[xb0])     : 0u;
        uint32_t b0_1 = (gt0 < l_n_tok) ? __ldg(&l_x_i8_u32.data[xb0 + 4]) : 0u;
        gl_sm80_mma_s8_m16n8k32(d0, a0, a1, a2, a3, b0_0, b0_1);
        if (t0 + 8 < l_n_tok) {
          int64_t xb1 = gt1 * x_qw + grp * 64 + sub * 8 + lt;
          uint32_t b1_0 = (gt1 < l_n_tok) ? __ldg(&l_x_i8_u32.data[xb1])     : 0u;
          uint32_t b1_1 = (gt1 < l_n_tok) ? __ldg(&l_x_i8_u32.data[xb1 + 4]) : 0u;
          gl_sm80_mma_s8_m16n8k32(d1, a0, a1, a2, a3, b1_0, b1_1);
        }
      }
    }
    float sw0 = gl_f16_dev((uint16_t)(so0 & 0xFFFFu)), ow0 = gl_f16_dev((uint16_t)(so0 >> 16)) + 8.0f;
    float sw1 = gl_f16_dev((uint16_t)(so1 & 0xFFFFu)), ow1 = gl_f16_dev((uint16_t)(so1 >> 16)) + 8.0f;
    int64_t gt00 = t0 + lt * 2, gt01 = gt00 + 1, gt10 = gt00 + 8, gt11 = gt00 + 9;
    float xs00 = (gt00 < l_n_tok) ? (float)__ldg(&l_x_sum_s32.data[gt00 * ng + grp]) : 0.0f;
    float xs01 = (gt01 < l_n_tok) ? (float)__ldg(&l_x_sum_s32.data[gt01 * ng + grp]) : 0.0f;
    facc0[0] += sw0 * ((float)d0[0] + ow0 * xs00);
    facc0[1] += sw0 * ((float)d0[1] + ow0 * xs01);
    facc0[2] += sw1 * ((float)d0[2] + ow1 * xs00);
    facc0[3] += sw1 * ((float)d0[3] + ow1 * xs01);
    if (t0 + 8 < l_n_tok) {
      float xs10 = (gt10 < l_n_tok) ? (float)__ldg(&l_x_sum_s32.data[gt10 * ng + grp]) : 0.0f;
      float xs11 = (gt11 < l_n_tok) ? (float)__ldg(&l_x_sum_s32.data[gt11 * ng + grp]) : 0.0f;
      facc1[0] += sw0 * ((float)d1[0] + ow0 * xs10);
      facc1[1] += sw0 * ((float)d1[1] + ow0 * xs11);
      facc1[2] += sw1 * ((float)d1[2] + ow1 * xs10);
      facc1[3] += sw1 * ((float)d1[3] + ow1 * xs11);
    }
  }
  __shared__ float sm_red[4][32][8];
  sm_red[warp][lane][0] = facc0[0]; sm_red[warp][lane][1] = facc0[1];
  sm_red[warp][lane][2] = facc0[2]; sm_red[warp][lane][3] = facc0[3];
  sm_red[warp][lane][4] = facc1[0]; sm_red[warp][lane][5] = facc1[1];
  sm_red[warp][lane][6] = facc1[2]; sm_red[warp][lane][7] = facc1[3];
  __syncthreads();
  if (wk == 0) {
    #pragma unroll
    for (int k = 1; k < 4; k++) {
      if (k < ksplit) {
        int sw = split4 ? k : (wr * 2 + k);
        facc0[0] += sm_red[sw][lane][0]; facc0[1] += sm_red[sw][lane][1];
        facc0[2] += sm_red[sw][lane][2]; facc0[3] += sm_red[sw][lane][3];
        facc1[0] += sm_red[sw][lane][4]; facc1[1] += sm_red[sw][lane][5];
        facc1[2] += sm_red[sw][lane][6]; facc1[3] += sm_red[sw][lane][7];
      }
    }
    int64_t gt00 = t0 + lt * 2, gt01 = gt00 + 1, gt10 = gt00 + 8, gt11 = gt00 + 9;
    float sx00 = (gt00 < l_n_tok) ? gl_f16_dev(__ldg(&l_x_row_sc.data[gt00])) : 0.0f;
    float sx01 = (gt01 < l_n_tok) ? gl_f16_dev(__ldg(&l_x_row_sc.data[gt01])) : 0.0f;
    if (gr0 < l_rows && gt00 < l_n_tok) l_out_f32.data[gt00 * l_out_stride + l_out_row_off + gr0] = facc0[0] * sx00;
    if (gr0 < l_rows && gt01 < l_n_tok) l_out_f32.data[gt01 * l_out_stride + l_out_row_off + gr0] = facc0[1] * sx01;
    if (gr1 < l_rows && gt00 < l_n_tok) l_out_f32.data[gt00 * l_out_stride + l_out_row_off + gr1] = facc0[2] * sx00;
    if (gr1 < l_rows && gt01 < l_n_tok) l_out_f32.data[gt01 * l_out_stride + l_out_row_off + gr1] = facc0[3] * sx01;
    if (t0 + 8 < l_n_tok) {
      float sx10 = (gt10 < l_n_tok) ? gl_f16_dev(__ldg(&l_x_row_sc.data[gt10])) : 0.0f;
      float sx11 = (gt11 < l_n_tok) ? gl_f16_dev(__ldg(&l_x_row_sc.data[gt11])) : 0.0f;
      if (gr0 < l_rows && gt10 < l_n_tok) l_out_f32.data[gt10 * l_out_stride + l_out_row_off + gr0] = facc1[0] * sx10;
      if (gr0 < l_rows && gt11 < l_n_tok) l_out_f32.data[gt11 * l_out_stride + l_out_row_off + gr0] = facc1[1] * sx11;
      if (gr1 < l_rows && gt10 < l_n_tok) l_out_f32.data[gt10 * l_out_stride + l_out_row_off + gr1] = facc1[2] * sx10;
      if (gr1 < l_rows && gt11 < l_n_tok) l_out_f32.data[gt11 * l_out_stride + l_out_row_off + gr1] = facc1[3] * sx11;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_fq4_w4a8_mma_64": r"""extern "C" __global__ void gl_fq4_w4a8_mma_64(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_out_row_off, int64_t l_out_stride, coax_v_u32 l_w_packed_u32, coax_v_u32 l_w_so_u32, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc, coax_v_f32 l_out_f32) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tok <= 0 || (l_cols & 255) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 64;
  if (r0 >= l_rows || t0 >= l_n_tok) return;
  int64_t ng = l_cols >> 8, w_qw = l_cols >> 3, x_qw = l_cols >> 2;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5, lane = tid & 31, wr = warp >> 1, wc = warp & 1, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_w[64 * 16];
  __shared__ uint32_t sm_x[64 * 32];
  __shared__ int32_t  sm_xs[64];
  float facc[2][4][4];
  #pragma unroll
  for (int m = 0; m < 2; m++)
    #pragma unroll
    for (int n = 0; n < 4; n++)
      facc[m][n][0] = facc[m][n][1] = facc[m][n][2] = facc[m][n][3] = 0.0f;

  for (int64_t grp = 0; grp < ng; grp++) {
    int32_t d[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
      #pragma unroll
      for (int n = 0; n < 4; n++)
        d[m][n][0] = d[m][n][1] = d[m][n][2] = d[m][n][3] = 0;
    if (tid < 64) {
      int64_t gt = t0 + tid;
      sm_xs[tid] = (gt < l_n_tok) ? l_x_sum_s32.data[gt * ng + grp] : 0;
    }
    #pragma unroll 1
    for (int stg = 0; stg < 2; stg++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int idx = tid + i * 128;
        int r_l = idx >> 4, c16 = idx & 15;
        int64_t gr = r0 + r_l;
        sm_w[idx] = (gr < l_rows) ? l_w_packed_u32.data[gr * w_qw + grp * 32 + stg * 16 + c16] : 0u;
      }
      #pragma unroll
      for (int i = 0; i < 16; i++) {
        int idx = tid + i * 128;
        int tk_l = idx >> 5, c32 = idx & 31;
        int64_t gt = t0 + tk_l;
        sm_x[idx] = (gt < l_n_tok) ? l_x_i8_u32.data[gt * x_qw + grp * 64 + stg * 32 + c32] : 0u;
      }
      __syncthreads();
      #pragma unroll
      for (int sub = 0; sub < 4; sub++) {
        int w_lo = sub * 4 + (lt >> 1), w_hi = w_lo + 2;
        uint32_t h_sh = (uint32_t)((lt & 1) * 16);
        uint32_t a_reg[2][4];
        #pragma unroll
        for (int m = 0; m < 2; m++) {
          int rb = wr * 32 + m * 16;
          a_reg[m][0] = gl_fq4_lo16_s8x4_dev(sm_w[(rb + g) * 16 + w_lo] >> h_sh);
          a_reg[m][1] = gl_fq4_lo16_s8x4_dev(sm_w[(rb + g + 8) * 16 + w_lo] >> h_sh);
          a_reg[m][2] = gl_fq4_lo16_s8x4_dev(sm_w[(rb + g) * 16 + w_hi] >> h_sh);
          a_reg[m][3] = gl_fq4_lo16_s8x4_dev(sm_w[(rb + g + 8) * 16 + w_hi] >> h_sh);
        }
        #pragma unroll
        for (int n = 0; n < 4; n++) {
          int cb = wc * 32 + n * 8 + g;
          uint32_t b0 = sm_x[cb * 32 + sub * 8 + lt];
          uint32_t b1 = sm_x[cb * 32 + sub * 8 + 4 + lt];
          #pragma unroll
          for (int m = 0; m < 2; m++) {
            gl_sm80_mma_s8_m16n8k32(d[m][n], a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3], b0, b1);
          }
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 2; m++) {
      int64_t gr0 = r0 + wr * 32 + m * 16 + g, gr1 = gr0 + 8;
      uint32_t so0 = (gr0 < l_rows) ? l_w_so_u32.data[gr0 * ng + grp] : 0u;
      uint32_t so1 = (gr1 < l_rows) ? l_w_so_u32.data[gr1 * ng + grp] : 0u;
      float sw0 = gl_f16_dev((uint16_t)(so0 & 0xFFFFu)), ow0 = gl_f16_dev((uint16_t)(so0 >> 16)) + 8.0f;
      float sw1 = gl_f16_dev((uint16_t)(so1 & 0xFFFFu)), ow1 = gl_f16_dev((uint16_t)(so1 >> 16)) + 8.0f;
      #pragma unroll
      for (int n = 0; n < 4; n++) {
        int cb = wc * 32 + n * 8 + lt * 2;
        float xs0 = (float)sm_xs[cb + 0], xs1 = (float)sm_xs[cb + 1];
        facc[m][n][0] += sw0 * ((float)d[m][n][0] + ow0 * xs0);
        facc[m][n][1] += sw0 * ((float)d[m][n][1] + ow0 * xs1);
        facc[m][n][2] += sw1 * ((float)d[m][n][2] + ow1 * xs0);
        facc[m][n][3] += sw1 * ((float)d[m][n][3] + ow1 * xs1);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int m = 0; m < 2; m++) {
    int64_t gr0 = r0 + wr * 32 + m * 16 + g, gr1 = gr0 + 8;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      int64_t gt0 = t0 + wc * 32 + n * 8 + lt * 2, gt1 = gt0 + 1;
      float sx0 = (gt0 < l_n_tok) ? gl_f16_dev(l_x_row_sc.data[gt0]) : 0.0f;
      float sx1 = (gt1 < l_n_tok) ? gl_f16_dev(l_x_row_sc.data[gt1]) : 0.0f;
      if (gr0 < l_rows && gt0 < l_n_tok) l_out_f32.data[gt0 * l_out_stride + l_out_row_off + gr0] = facc[m][n][0] * sx0;
      if (gr0 < l_rows && gt1 < l_n_tok) l_out_f32.data[gt1 * l_out_stride + l_out_row_off + gr0] = facc[m][n][1] * sx1;
      if (gr1 < l_rows && gt0 < l_n_tok) l_out_f32.data[gt0 * l_out_stride + l_out_row_off + gr1] = facc[m][n][2] * sx0;
      if (gr1 < l_rows && gt1 < l_n_tok) l_out_f32.data[gt1 * l_out_stride + l_out_row_off + gr1] = facc[m][n][3] * sx1;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_nvfp4_w4a16_gemv": r"""extern "C" __global__ void gl_nvfp4_w4a16_gemv(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_out_row_off, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_w_row_s2, coax_v_u32 l_x_bf16_u32, coax_v_f32 l_out_f32) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || (l_cols & 63) != 0) return;
  int64_t r_cta = item * 64;
  if (r_cta >= l_rows) return;
  int64_t qwords = l_cols >> 3, n_k64 = l_cols >> 6;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t rb = r_cta + warp * 8;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int64_t w_idx = lane; w_idx < qwords; w_idx += 32) {
    int64_t k64 = w_idx >> 3, xb = w_idx * 4;
    uint32_t sh8 = (uint32_t)(((w_idx >> 1) & 3) << 3);
    uint32_t x0 = l_x_bf16_u32.data[xb + 0], x1 = l_x_bf16_u32.data[xb + 1];
    uint32_t x2 = l_x_bf16_u32.data[xb + 2], x3 = l_x_bf16_u32.data[xb + 3];
    float xf0 = __uint_as_float(x0 << 16), xf1 = __uint_as_float(x0 & 0xFFFF0000u);
    float xf2 = __uint_as_float(x1 << 16), xf3 = __uint_as_float(x1 & 0xFFFF0000u);
    float xf4 = __uint_as_float(x2 << 16), xf5 = __uint_as_float(x2 & 0xFFFF0000u);
    float xf6 = __uint_as_float(x3 << 16), xf7 = __uint_as_float(x3 & 0xFFFF0000u);
    #pragma unroll
    for (int kr = 0; kr < 8; kr++) {
      int64_t r = rb + kr;
      if (r < l_rows) {
        uint32_t qw = l_w_nvfp4.data[r * qwords + w_idx];
        float sw = gl_ue4m3_dev((l_w_scales.data[r * n_k64 + k64] >> sh8) & 0xFFu);
        float d = gl_e2m1_dev(qw & 15u) * xf0 + gl_e2m1_dev((qw >> 4) & 15u) * xf1
                + gl_e2m1_dev((qw >> 8) & 15u) * xf2 + gl_e2m1_dev((qw >> 12) & 15u) * xf3
                + gl_e2m1_dev((qw >> 16) & 15u) * xf4 + gl_e2m1_dev((qw >> 20) & 15u) * xf5
                + gl_e2m1_dev((qw >> 24) & 15u) * xf6 + gl_e2m1_dev((qw >> 28) & 15u) * xf7;
        acc[kr] += sw * d;
      }
    }
  }
  #pragma unroll
  for (int kr = 0; kr < 8; kr++) {
    float v = acc[kr];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    int64_t r = rb + kr;
    if (lane == 0 && r < l_rows) l_out_f32.data[l_out_row_off + r] = v * l_w_row_s2.data[r];
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_nvfp4_w4a16_mma_16": r"""extern "C" __global__ void gl_nvfp4_w4a16_mma_16(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_out_row_off, int64_t l_out_stride, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_w_row_s2, coax_v_u32 l_x_bf16_u32, coax_v_f32 l_out_f32) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tok <= 0 || (l_cols & 63) != 0) return;
  const bool split4 = (l_rows <= 8704);
  const int tile_r  = split4 ? 16 : 32;
  const int ksplit  = split4 ? 4  : 2;
  int64_t rtiles = (l_rows + tile_r - 1) / tile_r;
  int64_t r_cta = (item % rtiles) * tile_r;
  int64_t t0    = (item / rtiles) * 16;
  if (r_cta >= l_rows || t0 >= l_n_tok) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, quad = lane & 28;
  int wr = split4 ? 0 : (warp >> 1);
  int wk = split4 ? warp : (warp & 1);
  int64_t grl = r_cta + wr * 16 + g, grh = grl + 8;
  int64_t half_cols = l_cols >> 1;
  uint32_t sh = (uint32_t)(t * 8);
  float fc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if ((l_cols & 127) == 0) {
    int64_t n_k128 = l_cols >> 7, qw4 = l_cols >> 5, sc2 = l_cols >> 7;
    const uint4 *w4  = reinterpret_cast<const uint4 *>(l_w_nvfp4.data);
    const uint2 *ws2 = reinterpret_cast<const uint2 *>(l_w_scales.data);
    for (int64_t k128 = wk; k128 < n_k128; k128 += ksplit) {
      uint4 wl4  = (grl < l_rows) ? __ldg(&w4[grl * qw4 + k128 * 4 + t]) : make_uint4(0u, 0u, 0u, 0u);
      uint4 wh4  = (grh < l_rows) ? __ldg(&w4[grh * qw4 + k128 * 4 + t]) : make_uint4(0u, 0u, 0u, 0u);
      uint2 wsl2 = (grl < l_rows) ? __ldg(&ws2[grl * sc2 + k128])        : make_uint2(0u, 0u);
      uint2 wsh2 = (grh < l_rows) ? __ldg(&ws2[grh * sc2 + k128])        : make_uint2(0u, 0u);
      #pragma unroll
      for (int s4 = 0; s4 < 4; s4++) {
        int src = quad + s4;
        uint32_t wl0 = __shfl_sync(0xFFFFFFFFu, wl4.x, src), wh0 = __shfl_sync(0xFFFFFFFFu, wh4.x, src);
        uint32_t wl1 = __shfl_sync(0xFFFFFFFFu, wl4.y, src), wh1 = __shfl_sync(0xFFFFFFFFu, wh4.y, src);
        uint32_t wl2 = __shfl_sync(0xFFFFFFFFu, wl4.z, src), wh2 = __shfl_sync(0xFFFFFFFFu, wh4.z, src);
        uint32_t wl3 = __shfl_sync(0xFFFFFFFFu, wl4.w, src), wh3 = __shfl_sync(0xFFFFFFFFu, wh4.w, src);
        uint32_t wsl = (s4 < 2) ? wsl2.x : wsl2.y;
        uint32_t wsh = (s4 < 2) ? wsh2.x : wsh2.y;
        int sub32 = s4 & 1;
        float swl0 = gl_ue4m3_dev((wsl >> ((sub32 * 2 + 0) * 8)) & 0xFFu);
        float swh0 = gl_ue4m3_dev((wsh >> ((sub32 * 2 + 0) * 8)) & 0xFFu);
        float swl1 = gl_ue4m3_dev((wsl >> ((sub32 * 2 + 1) * 8)) & 0xFFu);
        float swh1 = gl_ue4m3_dev((wsh >> ((sub32 * 2 + 1) * 8)) & 0xFFu);
        uint32_t a0_0 = gl_pack2_bf16_dev(gl_e2m1_dev((wl0 >> sh) & 15u) * swl0, gl_e2m1_dev((wl0 >> (sh + 4)) & 15u) * swl0);
        uint32_t a0_1 = gl_pack2_bf16_dev(gl_e2m1_dev((wh0 >> sh) & 15u) * swh0, gl_e2m1_dev((wh0 >> (sh + 4)) & 15u) * swh0);
        uint32_t a0_2 = gl_pack2_bf16_dev(gl_e2m1_dev((wl1 >> sh) & 15u) * swl0, gl_e2m1_dev((wl1 >> (sh + 4)) & 15u) * swl0);
        uint32_t a0_3 = gl_pack2_bf16_dev(gl_e2m1_dev((wh1 >> sh) & 15u) * swh0, gl_e2m1_dev((wh1 >> (sh + 4)) & 15u) * swh0);
        uint32_t a1_0 = gl_pack2_bf16_dev(gl_e2m1_dev((wl2 >> sh) & 15u) * swl1, gl_e2m1_dev((wl2 >> (sh + 4)) & 15u) * swl1);
        uint32_t a1_1 = gl_pack2_bf16_dev(gl_e2m1_dev((wh2 >> sh) & 15u) * swh1, gl_e2m1_dev((wh2 >> (sh + 4)) & 15u) * swh1);
        uint32_t a1_2 = gl_pack2_bf16_dev(gl_e2m1_dev((wl3 >> sh) & 15u) * swl1, gl_e2m1_dev((wl3 >> (sh + 4)) & 15u) * swl1);
        uint32_t a1_3 = gl_pack2_bf16_dev(gl_e2m1_dev((wh3 >> sh) & 15u) * swh1, gl_e2m1_dev((wh3 >> (sh + 4)) & 15u) * swh1);
        int64_t gt0 = t0 + g, gt1 = t0 + 8 + g;
        int64_t xb0 = gt0 * half_cols + k128 * 64 + s4 * 16 + t;
        uint32_t b00 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 0])  : 0u;
        uint32_t b01 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 4])  : 0u;
        uint32_t b02 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 8])  : 0u;
        uint32_t b03 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 12]) : 0u;
        gl_sm80_mma_bf16_m16n8k16(fc0, a0_0, a0_1, a0_2, a0_3, b00, b01);
        gl_sm80_mma_bf16_m16n8k16(fc0, a1_0, a1_1, a1_2, a1_3, b02, b03);
        if (t0 + 8 < l_n_tok) {
          int64_t xb1 = gt1 * half_cols + k128 * 64 + s4 * 16 + t;
          uint32_t b10 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 0])  : 0u;
          uint32_t b11 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 4])  : 0u;
          uint32_t b12 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 8])  : 0u;
          uint32_t b13 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 12]) : 0u;
          gl_sm80_mma_bf16_m16n8k16(fc1, a0_0, a0_1, a0_2, a0_3, b10, b11);
          gl_sm80_mma_bf16_m16n8k16(fc1, a1_0, a1_1, a1_2, a1_3, b12, b13);
        }
      }
    }
  } else {
    int64_t n_k64 = l_cols >> 6, qw4 = l_cols >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(l_w_nvfp4.data);
    for (int64_t k64 = wk; k64 < n_k64; k64 += ksplit) {
      uint4 wl4 = (grl < l_rows && t < 2) ? __ldg(&w4[grl * qw4 + k64 * 2 + t]) : make_uint4(0u, 0u, 0u, 0u);
      uint4 wh4 = (grh < l_rows && t < 2) ? __ldg(&w4[grh * qw4 + k64 * 2 + t]) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t wsl = (grl < l_rows) ? __ldg(&l_w_scales.data[grl * n_k64 + k64]) : 0u;
      uint32_t wsh = (grh < l_rows) ? __ldg(&l_w_scales.data[grh * n_k64 + k64]) : 0u;
      #pragma unroll
      for (int sub32 = 0; sub32 < 2; sub32++) {
        int src = quad + sub32;
        uint32_t wl0 = __shfl_sync(0xFFFFFFFFu, wl4.x, src), wh0 = __shfl_sync(0xFFFFFFFFu, wh4.x, src);
        uint32_t wl1 = __shfl_sync(0xFFFFFFFFu, wl4.y, src), wh1 = __shfl_sync(0xFFFFFFFFu, wh4.y, src);
        uint32_t wl2 = __shfl_sync(0xFFFFFFFFu, wl4.z, src), wh2 = __shfl_sync(0xFFFFFFFFu, wh4.z, src);
        uint32_t wl3 = __shfl_sync(0xFFFFFFFFu, wl4.w, src), wh3 = __shfl_sync(0xFFFFFFFFu, wh4.w, src);
        float swl0 = gl_ue4m3_dev((wsl >> ((sub32 * 2 + 0) * 8)) & 0xFFu);
        float swh0 = gl_ue4m3_dev((wsh >> ((sub32 * 2 + 0) * 8)) & 0xFFu);
        float swl1 = gl_ue4m3_dev((wsl >> ((sub32 * 2 + 1) * 8)) & 0xFFu);
        float swh1 = gl_ue4m3_dev((wsh >> ((sub32 * 2 + 1) * 8)) & 0xFFu);
        uint32_t a0_0 = gl_pack2_bf16_dev(gl_e2m1_dev((wl0 >> sh) & 15u) * swl0, gl_e2m1_dev((wl0 >> (sh + 4)) & 15u) * swl0);
        uint32_t a0_1 = gl_pack2_bf16_dev(gl_e2m1_dev((wh0 >> sh) & 15u) * swh0, gl_e2m1_dev((wh0 >> (sh + 4)) & 15u) * swh0);
        uint32_t a0_2 = gl_pack2_bf16_dev(gl_e2m1_dev((wl1 >> sh) & 15u) * swl0, gl_e2m1_dev((wl1 >> (sh + 4)) & 15u) * swl0);
        uint32_t a0_3 = gl_pack2_bf16_dev(gl_e2m1_dev((wh1 >> sh) & 15u) * swh0, gl_e2m1_dev((wh1 >> (sh + 4)) & 15u) * swh0);
        uint32_t a1_0 = gl_pack2_bf16_dev(gl_e2m1_dev((wl2 >> sh) & 15u) * swl1, gl_e2m1_dev((wl2 >> (sh + 4)) & 15u) * swl1);
        uint32_t a1_1 = gl_pack2_bf16_dev(gl_e2m1_dev((wh2 >> sh) & 15u) * swh1, gl_e2m1_dev((wh2 >> (sh + 4)) & 15u) * swh1);
        uint32_t a1_2 = gl_pack2_bf16_dev(gl_e2m1_dev((wl3 >> sh) & 15u) * swl1, gl_e2m1_dev((wl3 >> (sh + 4)) & 15u) * swl1);
        uint32_t a1_3 = gl_pack2_bf16_dev(gl_e2m1_dev((wh3 >> sh) & 15u) * swh1, gl_e2m1_dev((wh3 >> (sh + 4)) & 15u) * swh1);
        int64_t gt0 = t0 + g, gt1 = t0 + 8 + g;
        int64_t xb0 = gt0 * half_cols + k64 * 32 + sub32 * 16 + t;
        uint32_t b00 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 0])  : 0u;
        uint32_t b01 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 4])  : 0u;
        uint32_t b02 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 8])  : 0u;
        uint32_t b03 = (gt0 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb0 + 12]) : 0u;
        gl_sm80_mma_bf16_m16n8k16(fc0, a0_0, a0_1, a0_2, a0_3, b00, b01);
        gl_sm80_mma_bf16_m16n8k16(fc0, a1_0, a1_1, a1_2, a1_3, b02, b03);
        if (t0 + 8 < l_n_tok) {
          int64_t xb1 = gt1 * half_cols + k64 * 32 + sub32 * 16 + t;
          uint32_t b10 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 0])  : 0u;
          uint32_t b11 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 4])  : 0u;
          uint32_t b12 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 8])  : 0u;
          uint32_t b13 = (gt1 < l_n_tok) ? __ldg(&l_x_bf16_u32.data[xb1 + 12]) : 0u;
          gl_sm80_mma_bf16_m16n8k16(fc1, a0_0, a0_1, a0_2, a0_3, b10, b11);
          gl_sm80_mma_bf16_m16n8k16(fc1, a1_0, a1_1, a1_2, a1_3, b12, b13);
        }
      }
    }
  }
  __shared__ float sm_red[4][32][8];
  sm_red[warp][lane][0] = fc0[0]; sm_red[warp][lane][1] = fc0[1];
  sm_red[warp][lane][2] = fc0[2]; sm_red[warp][lane][3] = fc0[3];
  sm_red[warp][lane][4] = fc1[0]; sm_red[warp][lane][5] = fc1[1];
  sm_red[warp][lane][6] = fc1[2]; sm_red[warp][lane][7] = fc1[3];
  __syncthreads();
  if (wk == 0) {
    #pragma unroll
    for (int k = 1; k < 4; k++) {
      if (k < ksplit) {
        int sw = split4 ? k : (wr * 2 + k);
        fc0[0] += sm_red[sw][lane][0]; fc0[1] += sm_red[sw][lane][1];
        fc0[2] += sm_red[sw][lane][2]; fc0[3] += sm_red[sw][lane][3];
        fc1[0] += sm_red[sw][lane][4]; fc1[1] += sm_red[sw][lane][5];
        fc1[2] += sm_red[sw][lane][6]; fc1[3] += sm_red[sw][lane][7];
      }
    }
    int64_t tk_b0 = t0 + t * 2, tk_b1 = tk_b0 + 8;
    float s2l = (grl < l_rows) ? __ldg(&l_w_row_s2.data[grl]) : 0.0f;
    float s2h = (grh < l_rows) ? __ldg(&l_w_row_s2.data[grh]) : 0.0f;
    if (grl < l_rows && tk_b0 + 0 < l_n_tok) l_out_f32.data[(tk_b0 + 0) * l_out_stride + l_out_row_off + grl] = fc0[0] * s2l;
    if (grl < l_rows && tk_b0 + 1 < l_n_tok) l_out_f32.data[(tk_b0 + 1) * l_out_stride + l_out_row_off + grl] = fc0[1] * s2l;
    if (grh < l_rows && tk_b0 + 0 < l_n_tok) l_out_f32.data[(tk_b0 + 0) * l_out_stride + l_out_row_off + grh] = fc0[2] * s2h;
    if (grh < l_rows && tk_b0 + 1 < l_n_tok) l_out_f32.data[(tk_b0 + 1) * l_out_stride + l_out_row_off + grh] = fc0[3] * s2h;
    if (grl < l_rows && tk_b1 + 0 < l_n_tok) l_out_f32.data[(tk_b1 + 0) * l_out_stride + l_out_row_off + grl] = fc1[0] * s2l;
    if (grl < l_rows && tk_b1 + 1 < l_n_tok) l_out_f32.data[(tk_b1 + 1) * l_out_stride + l_out_row_off + grl] = fc1[1] * s2l;
    if (grh < l_rows && tk_b1 + 0 < l_n_tok) l_out_f32.data[(tk_b1 + 0) * l_out_stride + l_out_row_off + grh] = fc1[2] * s2h;
    if (grh < l_rows && tk_b1 + 1 < l_n_tok) l_out_f32.data[(tk_b1 + 1) * l_out_stride + l_out_row_off + grh] = fc1[3] * s2h;
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_fq4_w4a8_gemv": r"""extern "C" __global__ void gl_fq4_w4a8_gemv(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_out_row_off, coax_v_u32 l_w_packed_u32, coax_v_u32 l_w_so_u32, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc, coax_v_f32 l_out_f32) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || (l_cols & 255) != 0) return;
  int64_t r_cta = item * 64;
  if (r_cta >= l_rows) return;
  int64_t ng = l_cols >> 8, w_qw = l_cols >> 3;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t rb = r_cta + warp * 8;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int64_t g = 0; g < ng; g++) {
    int64_t w_idx = g * 32 + lane;
    uint32_t xp0 = l_x_i8_u32.data[w_idx * 2 + 0], xp1 = l_x_i8_u32.data[w_idx * 2 + 1];
    float xs_g = (lane == 0) ? (float)l_x_sum_s32.data[g] : 0.0f;
    #pragma unroll
    for (int kr = 0; kr < 8; kr++) {
      int64_t r = rb + kr;
      int32_t dp = 0;
      if (r < l_rows) {
        uint32_t wp = l_w_packed_u32.data[r * w_qw + w_idx];
        dp = gl_dp4a_dev(gl_fq4_lo16_s8x4_dev(wp), xp0, 0);
        dp = gl_dp4a_dev(gl_fq4_lo16_s8x4_dev(wp >> 16), xp1, dp);
      }
      dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 16);
      dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 8);
      dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 4);
      dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 2);
      dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 1);
      if (lane == 0 && r < l_rows) {
        uint32_t so = l_w_so_u32.data[r * ng + g];
        float sw = gl_f16_dev((uint16_t)(so & 0xFFFFu));
        float ow = gl_f16_dev((uint16_t)(so >> 16)) + 8.0f;
        acc[kr] += sw * ((float)dp + ow * xs_g);
      }
    }
  }
  if (lane == 0) {
    float sx = gl_f16_dev(l_x_row_sc.data[0]);
    #pragma unroll
    for (int kr = 0; kr < 8; kr++) {
      int64_t r = rb + kr;
      if (r < l_rows) l_out_f32.data[l_out_row_off + r] = acc[kr] * sx;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_swiglu_f32_i8_fq4": r"""extern "C" __global__ void gl_swiglu_f32_i8_fq4(int64_t coax_items, int64_t l_hidden_dim, int64_t l_interleaved, coax_v_f32 l_gate_in, coax_v_f32 l_up_in, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_hidden_dim <= 0 || (l_hidden_dim & 255) != 0) return;
  int64_t ng = l_hidden_dim >> 8, x_qw = l_hidden_dim >> 2;
  if (ng > 256) { __ORIGINAL_BODY__; return; }
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t g_base = l_interleaved ? (item * 2 * l_hidden_dim) : (item * l_hidden_dim);
  int64_t u_base = l_interleaved ? (g_base + l_hidden_dim)    : (item * l_hidden_dim);
  const float *up_ptr = l_interleaved ? l_gate_in.data : l_up_in.data;
  float mx = 0.0f;
  for (int64_t c = tid; c < l_hidden_dim; c += 256) {
    float g = l_gate_in.data[g_base + c];
    float v = (g / (1.0f + __expf(-g))) * up_ptr[u_base + c];
    mx = fmaxf(mx, fabsf(v));
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
  __shared__ float sm_w[8];
  __shared__ float sm_inv_sc;
  __shared__ int32_t sm_s[256][2];
  if (lane == 0) sm_w[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float gmx = sm_w[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) gmx = fmaxf(gmx, sm_w[i]);
    float raw_sc = gmx * (1.0f / 127.0f);
    uint16_t sc_h = gl_f32_to_f16_dev(fmaxf(raw_sc, 5.9604645e-8f));
    l_x_row_sc.data[item] = sc_h;
    float sc = gl_f16_dev(sc_h);
    sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  }
  __syncthreads();
  float inv_sc = sm_inv_sc;
  int64_t n_g4 = (ng + 3) >> 2;
  for (int64_t g4 = 0; g4 < n_g4; g4++) {
    int64_t grp = g4 * 4 + (tid >> 6);
    int64_t c0 = g4 * 1024 + tid * 4;
    int32_t wsum = 0;
    if (grp < ng) {
      int32_t q[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        float g = l_gate_in.data[g_base + c0 + j];
        float v = (g / (1.0f + __expf(-g))) * up_ptr[u_base + c0 + j];
        q[j] = gl_rtne_s8_dev(v * inv_sc);
        wsum += q[j];
      }
      uint32_t pk = ((uint32_t)q[0] & 0xFFu) | (((uint32_t)q[1] & 0xFFu) << 8)
                  | (((uint32_t)q[2] & 0xFFu) << 16) | (((uint32_t)q[3] & 0xFFu) << 24);
      l_x_i8_u32.data[item * x_qw + g4 * 256 + tid] = pk;
    }
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 16);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
    if (lane == 0 && grp < ng) sm_s[grp][warp & 1] = wsum;
  }
  __syncthreads();
  if (tid < ng) l_x_sum_s32.data[item * ng + tid] = sm_s[tid][0] + sm_s[tid][1];
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_quant_f32_i8_fq4": r"""extern "C" __global__ void gl_quant_f32_i8_fq4(int64_t coax_items, int64_t l_cols, coax_v_f32 l_x_f32, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_cols <= 0 || (l_cols & 255) != 0) return;
  int64_t ng = l_cols >> 8, x_qw = l_cols >> 2, base = item * l_cols;
  if (ng > 256) { __ORIGINAL_BODY__; return; }
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float mx = 0.0f;
  for (int64_t c = tid; c < l_cols; c += 256) mx = fmaxf(mx, fabsf(l_x_f32.data[base + c]));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
  __shared__ float sm_w[8];
  __shared__ float sm_inv_sc;
  __shared__ int32_t sm_s[256][2];
  if (lane == 0) sm_w[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float gmx = sm_w[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) gmx = fmaxf(gmx, sm_w[i]);
    uint16_t sc_h = gl_f32_to_f16_dev(fmaxf(gmx * (1.0f / 127.0f), 5.9604645e-8f));
    l_x_row_sc.data[item] = sc_h;
    float sc = gl_f16_dev(sc_h);
    sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  }
  __syncthreads();
  float inv_sc = sm_inv_sc;
  int64_t n_g4 = (ng + 3) >> 2;
  for (int64_t g4 = 0; g4 < n_g4; g4++) {
    int64_t grp = g4 * 4 + (tid >> 6), c0 = g4 * 1024 + tid * 4;
    int32_t wsum = 0;
    if (grp < ng) {
      int32_t q[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        q[j] = gl_rtne_s8_dev(l_x_f32.data[base + c0 + j] * inv_sc);
        wsum += q[j];
      }
      l_x_i8_u32.data[item * x_qw + g4 * 256 + tid] =
        ((uint32_t)q[0] & 0xFFu) | (((uint32_t)q[1] & 0xFFu) << 8) |
        (((uint32_t)q[2] & 0xFFu) << 16) | (((uint32_t)q[3] & 0xFFu) << 24);
    }
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 16);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
    if (lane == 0 && grp < ng) sm_s[grp][warp & 1] = wsum;
  }
  __syncthreads();
  if (tid < ng) l_x_sum_s32.data[item * ng + tid] = sm_s[tid][0] + sm_s[tid][1];
#else
  __ORIGINAL_BODY__
#endif
}""",

"gl_postnorm_res_prenorm_fq4": r"""extern "C" __global__ void gl_postnorm_res_prenorm_fq4(int64_t coax_items, int64_t l_dim, int64_t l_tap_slot, int64_t l_do_prenorm, float l_post_eps, float l_pre_eps, coax_v_f32 l_x_in, coax_v_f32 l_post_w, coax_v_f32 l_res_in, coax_v_f32 l_res_out, coax_v_f32 l_taps_f32, coax_v_f32 l_pre_w, coax_v_u32 l_x_i8_u32, coax_v_s32 l_x_sum_s32, coax_v_u16 l_x_row_sc) {
#if GL_SM80_INT8_MMA
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || (l_dim & 255) != 0) return;
  int64_t ng = l_dim >> 8, x_qw = l_dim >> 2, base = item * l_dim, enc_dim = 5 * l_dim;
  if (ng > 256) { __ORIGINAL_BODY__; return; }
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float ss = 0.0f;
  for (int64_t c = tid; c < l_dim; c += 256) {
    float v = l_x_in.data[base + c];
    ss += v * v;
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  __shared__ float sm_w[8];
  __shared__ float sm_s0, sm_s1;
  __shared__ int32_t sm_sum[256][2];
  if (lane == 0) sm_w[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
    sm_s0 = rsqrtf(tot / (float)l_dim + l_post_eps);
  }
  __syncthreads();
  float inv_post = sm_s0, ss_pre = 0.0f;
  for (int64_t c = tid; c < l_dim; c += 256) {
    float r = l_res_in.data[base + c] + l_x_in.data[base + c] * inv_post * l_post_w.data[c];
    l_res_out.data[base + c] = r;
    if (l_tap_slot >= 0) l_taps_f32.data[item * enc_dim + l_tap_slot * l_dim + c] = r;
    ss_pre += r * r;
  }
  if (!l_do_prenorm) return;
  ss_pre += __shfl_xor_sync(0xFFFFFFFFu, ss_pre, 16);
  ss_pre += __shfl_xor_sync(0xFFFFFFFFu, ss_pre, 8);
  ss_pre += __shfl_xor_sync(0xFFFFFFFFu, ss_pre, 4);
  ss_pre += __shfl_xor_sync(0xFFFFFFFFu, ss_pre, 2);
  ss_pre += __shfl_xor_sync(0xFFFFFFFFu, ss_pre, 1);
  if (lane == 0) sm_w[warp] = ss_pre;
  __syncthreads();
  if (tid == 0) {
    float tot_p = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
    sm_s1 = rsqrtf(tot_p / (float)l_dim + l_pre_eps);
  }
  __syncthreads();
  float inv_pre = sm_s1, mx = 0.0f;
  for (int64_t c = tid; c < l_dim; c += 256) {
    mx = fmaxf(mx, fabsf(l_res_out.data[base + c] * inv_pre * l_pre_w.data[c]));
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
  if (lane == 0) sm_w[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float gmx = sm_w[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) gmx = fmaxf(gmx, sm_w[i]);
    uint16_t sc_h = gl_f32_to_f16_dev(fmaxf(gmx * (1.0f / 127.0f), 5.9604645e-8f));
    l_x_row_sc.data[item] = sc_h;
    float sc = gl_f16_dev(sc_h);
    sm_s0 = (sc > 0.0f) ? (inv_pre / sc) : 0.0f;
  }
  __syncthreads();
  float comb = sm_s0;
  int64_t n_g4 = (ng + 3) >> 2;
  for (int64_t g4 = 0; g4 < n_g4; g4++) {
    int64_t grp = g4 * 4 + (tid >> 6), c0 = g4 * 1024 + tid * 4;
    int32_t wsum = 0;
    if (grp < ng) {
      int32_t q[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        q[j] = gl_rtne_s8_dev(l_res_out.data[base + c0 + j] * l_pre_w.data[c0 + j] * comb);
        wsum += q[j];
      }
      l_x_i8_u32.data[item * x_qw + g4 * 256 + tid] =
        ((uint32_t)q[0] & 0xFFu) | (((uint32_t)q[1] & 0xFFu) << 8) |
        (((uint32_t)q[2] & 0xFFu) << 16) | (((uint32_t)q[3] & 0xFFu) << 24);
    }
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 16);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
    if (lane == 0 && grp < ng) sm_sum[grp][warp & 1] = wsum;
  }
  __syncthreads();
  if (tid < ng) l_x_sum_s32.data[item * ng + tid] = sm_sum[tid][0] + sm_sum[tid][1];
#else
  __ORIGINAL_BODY__
#endif
}""",
}

m_first = re.search(r'extern "C" __global__', src)
if not m_first:
    raise SystemExit("glimmer-cuda-build.sh: no __global__ kernel found in emitted .cu")
src = src[:m_first.start()] + helpers + "\n" + src[m_first.start():]

for kname, repl in repls.items():
    pat = re.compile(r'extern "C" __global__[^\n]*\b' + re.escape(kname) + r'\([^\n]*\)\s*\{\n(.*?)\n\}', re.DOTALL)
    mk = pat.search(src)
    if not mk:
        raise SystemExit(f"glimmer-cuda-build.sh: missing target kernel {kname}")
    src = src[:mk.start()] + repl.replace("__ORIGINAL_BODY__", mk.group(1)) + src[mk.end():]

# Prevent NVRTC sm_120a from over-unrolling 16-iter K/V tile staging loops across live FlashAttention accumulators
def _tune_flash_cuda(m):
    body = m.group(0)
    body = re.sub(r'(\n\s*)(for \(int(?:32|64)_t l_(?:u|kp2) = )', r'\1#pragma unroll 1\1\2', body)
    return body

src = re.sub(
    r'static __device__ void coax_k_gl_attn_trunk_flash_cuda(?:_n32)?\([^\n]*\)\s*\{.*?\n\}',
    _tune_flash_cuda,
    src,
    flags=re.DOTALL,
)
src = src.replace(
    'extern "C" __global__ void gl_attn_trunk_flash_cuda(',
    'extern "C" __global__ __launch_bounds__(128, 2) void gl_attn_trunk_flash_cuda(',
)

open(cu_file, "w", encoding="utf-8").write(src)
PY
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "emitted $out/glimmer-kernels-cuda.cu and $out/obj/glimmer-config-gen.{c,h}"
  exit 0
fi

cc="${CC:-cc}"
cxx="${CXX:-c++}"
cflags=(-std=c11 -O3 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -I"$out/obj" -I"$here")
cxxflags=(-x c++ -std=c++17 -O3 -Wall -Wextra -Werror -DGL_METAL_SERVE_ONLY -I"$out/obj" -I"$here")

compat_objs=()
compat_ldflags=()
if [[ "$(uname -s)" == "Linux" ]]; then
  "$cc" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
  compat_objs+=("$out/obj/linux-glibc-compat.o")
  compat_ldflags+=(-static-libstdc++ -static-libgcc -Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi

pids=()
"$cc" -std=c11 -O3 -Wno-unused-function -Wno-unused-variable -c "$out/obj/glimmer-config-gen.c" -o "$out/obj/glimmer-config.o" & pids+=($!)
"$cc" -std=c11 -O3 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/cuda-host.c" -o "$out/obj/cuda-host.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/psionic-image-io.c" -o "$out/obj/psionic-image-io.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/cuda-cc-worker.c" -o "$out/obj/cuda-cc-worker.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/glimmer-cuda.c" -o "$out/obj/glimmer-cuda.o" & pids+=($!)
"$cxx" "${cxxflags[@]}" -I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-glimmer-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 -c "$here/glimmer-cuda.c" -o "$out/obj/glimmer-serve.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

"$cxx" -O3 "$out/obj/glimmer-serve.o" "$out/obj/glimmer-cuda.o" "$out/obj/psionic-image-io.o" "$out/obj/glimmer-config.o" "$out/obj/serve-boundary.o" "$out/obj/parent-watch.o" "$out/obj/cuda-cc-worker.o" "$out/obj/cuda-host.o" "${compat_objs[@]}" \
  "${compat_ldflags[@]}" -ldl -lpthread -lm -o "$out/psionic-glimmer-serve"

ptx_bundle="${PTX_BUNDLE:-auto}"
if [[ "$ptx_bundle" != "0" ]]; then
  nvrtc_so="${NVRTC_SO:-}"
  ptxas_bin="${PTXAS:-}"
  if [[ -z "$nvrtc_so" ]]; then
    for cand in \
      /usr/local/cuda/lib64/libnvrtc.so \
      /opt/cuda/lib64/libnvrtc.so \
      /usr/lib/x86_64-linux-gnu/libnvrtc.so \
      /usr/lib/libnvrtc.so \
      "$HOME/.openagents/cuda/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"; do
      [[ -f "$cand" ]] && { nvrtc_so="$cand"; break; }
    done
  fi
  if [[ -z "$ptxas_bin" ]]; then
    if command -v ptxas >/dev/null 2>&1; then
      ptxas_bin="$(command -v ptxas)"
    elif [[ -x /usr/local/cuda/bin/ptxas ]]; then
      ptxas_bin=/usr/local/cuda/bin/ptxas
    elif [[ -x /opt/cuda/bin/ptxas ]]; then
      ptxas_bin=/opt/cuda/bin/ptxas
    elif [[ -x "$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas" ]]; then
      ptxas_bin="$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas"
    fi
  fi
  if [[ -n "$nvrtc_so" && -n "$ptxas_bin" ]]; then
    nvrtc_dir="$(dirname "$nvrtc_so")"
    LD_LIBRARY_PATH="${nvrtc_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python3 - "$out/glimmer-kernels-cuda.cu" "$out/glimmer-kernels-cuda.ptxb" "$nvrtc_so" "$ptxas_bin" "${SM_ARCHS:-80,86,89,90,100,103,120}" "${SM_ARCHS:+1}" "$repo/psionic/lib/kernel-spill-policy.coax" << 'PY'
import ctypes, hashlib, os, re, struct, subprocess, sys, tempfile

cu_path, out_path, nvrtc_so, ptxas_bin, sm_csv, explicit_sms, policy_path = sys.argv[1:8]
waivers = {m.group(1): int(m.group(2)) for m in re.finditer(r'allow_spill\("([^"]+)",\s*(\d+),\s*"([^"]+)"\)', open(policy_path, "r", encoding="utf-8").read()) if m.group(3).strip()}
strict_gate = os.environ.get("PSIONIC_STRICT_SPILL_GATE", "") in ("1", "true", "yes", "on") or os.environ.get("PSIONIC_ASSERT_ZERO_SPILL", "") in ("1", "true", "yes", "on")
sms = [int(x.strip()) for x in sm_csv.split(",") if x.strip()]
nvrtc = ctypes.CDLL(nvrtc_so)
src = open(cu_path, "rb").read()

items = []
with tempfile.TemporaryDirectory() as td:
    for sm in sms:
        arch_tag = f"{sm}a" if sm in (90, 100, 103, 120) else f"{sm}"
        prog = ctypes.c_void_p()
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"glimmer.cu", 0, None, None) != 0:
            raise SystemExit("nvrtcCreateProgram failed")
        arch_opt = f"--gpu-architecture=compute_{arch_tag}".encode()
        opts = (ctypes.c_char_p * 2)(arch_opt, b"--std=c++17")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0 and arch_tag.endswith("a"):
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            arch_tag = f"{sm}"
            prog = ctypes.c_void_p()
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"glimmer.cu", 0, None, None)
            arch_opt = f"--gpu-architecture=compute_{arch_tag}".encode()
            opts = (ctypes.c_char_p * 2)(arch_opt, b"--std=c++17")
            rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        if rc != 0:
            if not explicit_sms and items:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                continue
            if log_sz.value > 1:
                log = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, log)
                sys.stderr.write(log.value.decode("utf-8", "replace"))
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if explicit_sms:
                raise SystemExit(f"nvrtcCompileProgram failed for sm_{sm} (rc={rc})")
            continue
        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        ptx_bytes = ptx_buf.raw[:ptx_sz.value].rstrip(b"\x00")
        ptx_file = os.path.join(td, f"sm_{sm}.ptx")
        cubin_file = os.path.join(td, f"sm_{sm}.cubin")
        open(ptx_file, "wb").write(ptx_bytes)
        pr = subprocess.run([ptxas_bin, "-v", f"-arch=sm_{arch_tag}", ptx_file, "-o", cubin_file], capture_output=True)
        if pr.returncode != 0:
            if explicit_sms:
                sys.stderr.write(pr.stderr.decode("utf-8", "replace"))
                raise SystemExit(f"ptxas failed for sm_{sm} (rc={pr.returncode})")
            continue
        log_txt = (pr.stderr + pr.stdout).decode("utf-8", "replace")
        cur_fn, regs, st, ss, sl, bad = None, 0, 0, 0, 0, []
        def flush():
            if cur_fn is None: return
            eff = max(ss, sl, st) if strict_gate else max(ss, sl)
            if eff > 0 and eff > waivers.get(cur_fn, 0):
                bad.append(f"(kernel={cur_fn}, regs={regs}, spill_stores={ss}, spill_loads={sl}, stack_frame={st})")
        for ln in log_txt.splitlines():
            m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
            if m_fn:
                flush()
                cur_fn, regs, st, ss, sl = m_fn.group(1), 0, 0, 0, 0
            elif cur_fn is not None:
                m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
                if m_sp:
                    st += int(m_sp.group(1)); ss += int(m_sp.group(2)); sl += int(m_sp.group(3))
                m_rg = re.search(r"Used\s+(\d+)\s+registers", ln)
                if m_rg:
                    regs = int(m_rg.group(1))
        flush()
        if bad:
            raise SystemExit(f"zero-spill gate failed on sm_{sm}: " + "; ".join(bad))
        cubin_bytes = open(cubin_file, "rb").read()
        items.append((1, sm, cubin_bytes, hashlib.sha256(cubin_bytes).digest()))
        items.append((0, sm, ptx_bytes, hashlib.sha256(ptx_bytes).digest()))
    if not items:
        raise SystemExit(f"glimmer-cuda-build.sh: NVRTC/ptxas supported none of requested arches ({sm_csv})")

items.sort(key=lambda x: (x[1], -x[0]))
header_size, entry_size = 16, 56
offset = ((header_size + len(items) * entry_size) + 7) & ~7
table, payloads = bytearray(), bytearray()
cur = offset
for flags, sm, data, digest in items:
    pad = ((cur + 7) & ~7) - cur
    if pad:
        payloads.extend(b"\x00" * pad)
        cur += pad
    table.extend(struct.pack("<IIQQ32s", sm, flags, cur, len(data), digest))
    payloads.extend(data)
    if flags == 0:
        payloads.append(0)
        cur += len(data) + 1
    else:
        cur += len(data)

head_pad = offset - (header_size + len(table))
tmp = out_path + f".tmp.{os.getpid()}"
with open(tmp, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
os.replace(tmp, out_path)
PY
  elif [[ "$ptx_bundle" == "1" ]]; then
    echo "glimmer-cuda-build.sh: PTX_BUNDLE=1 requested but libnvrtc/ptxas not found" >&2
    exit 1
  fi
fi

echo "built $out/psionic-glimmer-serve"
