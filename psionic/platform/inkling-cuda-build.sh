#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, a C compiler, and optional nvcc --ptx bundle packing; holds no runtime logic)
# Builds the native Psionic CUDA runtime for Inkling 2 Mini on Linux, or
# cross-compiles it for Windows:
#   - inkling-kernels-cuda.cu   (emitted from psionic/lib/inkling/kernels-cuda.coax via coax cuda)
#   - inkling-kernels-cuda.ptxb (optional: when PTX_BUNDLE=1 or PTX_BUNDLE=only, multi-arch PTX bundle via nvcc --ptx)
#   - psionic-inkling-serve     (local HTTP /v1/chat/completions & /v1/responses server on CUDA)
#   - psionic-inkling-cli       (standalone CLI runner on CUDA)
# The default build needs no CUDA toolkit: the driver and NVRTC are opened at run time.
# With PTX_BUNDLE=1, nvcc precompiles multi-arch PTX so consumer NVIDIA drivers run with zero NVRTC.
# Usage: psionic/platform/inkling-cuda-build.sh [OUT_DIR]
#        PTX_BUNDLE=1 psionic/platform/inkling-cuda-build.sh [OUT_DIR]
#        PTX_BUNDLE=only psionic/platform/inkling-cuda-build.sh [OUT_DIR]
#        TARGET=windows CC=x86_64-w64-mingw32-gcc psionic/platform/inkling-cuda-build.sh [OUT_DIR]
# Env:   PTX_ARCHES="75 80 89 90 100 120" (filtered to virtual arches supported by host nvcc)
#        NVCC=/path/to/nvcc
#        LDFLAGS is passed to the link, for a toolchain whose libraries are not on its default path.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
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
[[ -x "$coax" ]] || { echo "inkling-cuda-build.sh: coax not found at ${coax:-$repo/coax/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
coax_pkg=(--pkg "coax=$coax_lib")
target="${TARGET:-linux}"
ptx_bundle="${PTX_BUNDLE:-0}"
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

"$coax" cuda "$repo/psionic/lib/inkling/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/inkling-kernels-cuda.cu"

build_ptx_bundle() {
  local cu_in="$1"
  local bundle_out="$2"
  local nvcc_bin="${NVCC:-}"
  if [ -z "$nvcc_bin" ]; then
    if command -v nvcc >/dev/null 2>&1; then
      nvcc_bin="$(command -v nvcc)"
    elif [ -n "${CUDA_TOOLKIT_PATH:-}" ] && [ -x "${CUDA_TOOLKIT_PATH}/bin/nvcc" ]; then
      nvcc_bin="${CUDA_TOOLKIT_PATH}/bin/nvcc"
    elif [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
      nvcc_bin="${CUDA_HOME}/bin/nvcc"
    elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
      nvcc_bin="/usr/local/cuda/bin/nvcc"
    elif [ -x "$HOME/cuda-13.2/bin/nvcc" ]; then
      nvcc_bin="$HOME/cuda-13.2/bin/nvcc"
    fi
  fi
  if [ -z "$nvcc_bin" ] || [ ! -x "$nvcc_bin" ]; then
    echo "inkling-cuda-build.sh: PTX_BUNDLE=${ptx_bundle} requires nvcc (set NVCC or CUDA_HOME)" >&2
    exit 1
  fi
  # Resolve symlinks (e.g. NixOS /run/current-system/sw/bin/nvcc) so nvcc finds ../nvvm/bin/cicc and ../include.
  if command -v readlink >/dev/null 2>&1; then
    local resolved
    resolved="$(readlink -f "$nvcc_bin" 2>/dev/null || true)"
    [ -n "$resolved" ] && [ -x "$resolved" ] && nvcc_bin="$resolved"
  fi

  local nvcc_flags=(--ptx --fmad=false --prec-div=true --prec-sqrt=true --ftz=false --std=c++17)
  local nvcc_root
  nvcc_root="$(cd "$(dirname "$nvcc_bin")/.." && pwd)"
  if [ ! -f "$nvcc_root/include/cuda_runtime.h" ] && [ -n "${CUDA_TOOLKIT_PATH:-}" ] && [ -f "${CUDA_TOOLKIT_PATH}/include/cuda_runtime.h" ]; then
    nvcc_flags+=(-I"${CUDA_TOOLKIT_PATH}/include")
  fi

  # Adapt Coax's standalone NVRTC CUDA source for nvcc:
  # 1) Replace the standalone stdint typedef/macro preamble with #include <stdint.h>
  #    (nvcc pre-includes cuda_runtime.h -> <stdint.h>, where int64_t is long on LP64).
  # 2) Guard sm_80+ Tensor Core bf16 MMA inline PTX with __CUDA_ARCH__ >= 800 so
  #    compute_75 (Turing fallback, where inkling-cuda.c sets no_mma=1) assembles cleanly.
  # 3) Guard sm_120 ptxas #pragma unroll CSE quirks (96585bea) and inject Blackwell
  #    sm_120a NVFP4 (m16n8k64) + MXFP8 (m16n8k32) + PDL + FA4 kernels (IE-08 / #1232).
  local nvcc_src="$out/obj/inkling-kernels-nvcc.cu"
  python3 - "$cu_in" "$nvcc_src" << 'PY'
import re, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
with open(src_path, "r", encoding="utf-8") as f:
    lines = f.readlines()
out = ["#include <stdint.h>\n"]
for idx, ln in enumerate(lines):
    if (ln.startswith("typedef signed char int8_t;")
        or ln.startswith("typedef unsigned char uint8_t;")
        or ln.startswith("#define INT64_")
        or ln.startswith("#define UINT64_")):
        continue
    if ln.strip() == "#pragma unroll" and idx + 1 < len(lines) and (" l_dr = " in lines[idx + 1] or " l_pass = " in lines[idx + 1]):
        out.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200\n#pragma unroll 1\n#else\n#pragma unroll\n#endif\n")
        continue
    if "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ln:
        out.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n")
        out.append(ln)
        out.append("#else\n__trap();\n#endif\n")
    else:
        out.append(ln)

ink_sm120_extra = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define INK_SM120A_ENABLED 1
#else
#define INK_SM120A_ENABLED 0
#endif

#if INK_SM120A_ENABLED
static __device__ __forceinline__ void ink_sm120_pdl_wait(void) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
static __device__ __forceinline__ void ink_sm120_pdl_launch(void) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
static __device__ __forceinline__ uint32_t ink_sm120_cvt_f32x2_e2m1x2(float a, float b) {
  uint32_t res;
  asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\ncvt.u32.u8 %0, tmp;\n}\n"
               : "=r"(res) : "f"(a), "f"(b));
  return res;
}
static __device__ __forceinline__ uint32_t ink_sm120_cvt_e2m1x2_f16x2(uint32_t e2) {
  uint32_t res;
  asm volatile("{\n.reg .b8 tmp;\ncvt.u8.u32 tmp, %1;\ncvt.rn.f16x2.e2m1x2 %0, tmp;\n}\n"
               : "=r"(res) : "r"(e2));
  return res;
}
static __device__ __forceinline__ uint16_t ink_sm120_cvt_f32x2_e4m3x2(float a, float b) {
  uint16_t res;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(res) : "f"(a), "f"(b));
  return res;
}
static __device__ __forceinline__ uint32_t ink_sm120_cvt_e4m3x2_f16x2(uint16_t e2) {
  uint32_t res;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(res) : "h"(e2));
  return res;
}
static __device__ __forceinline__ float ink_sm120_f16_to_f32(uint16_t h) {
  float r; asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h)); return r;
}
static __device__ __forceinline__ uint16_t ink_sm120_f32_to_f16(float x) {
  uint16_t r; asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(r) : "f"(x)); return r;
}
static __device__ __forceinline__ float ink_sm120_ue4m3_to_f32(uint32_t b) {
  uint32_t h2 = ink_sm120_cvt_e4m3x2_f16x2((uint16_t)(b & 0x7Fu));
  return ink_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
}
static __device__ __forceinline__ uint32_t ink_sm120_f32_to_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  return (uint32_t)(ink_sm120_cvt_f32x2_e4m3x2(x, 0.0f) & 0x7Fu);
}
static __device__ __forceinline__ float ink_sm120_ue8m0_to_f32(uint32_t e) {
  uint32_t c = e & 255u;
  if (c == 0u) return __uint_as_float(0x00400000u);
  if (c > 246u) c = 246u;
  return __uint_as_float(c << 23);
}
static __device__ __forceinline__ uint32_t ink_sm120_f32_to_ue8m0(float amax) {
  if (!(amax > 0.0f)) return 0u;
  uint32_t rb = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t e = (rb >> 23) & 255u;
  if (e == 0u) return 0u;
  uint32_t eu = ((rb & 0x7FFFFFu) != 0u) ? (e + 1u) : e;
  return (eu > 246u) ? 246u : eu;
}
static __device__ __forceinline__ float ink_sm120_fast_exp2(float x) {
  if (x <= -126.0f) return 0.0f;
  float xc = (x > 0.0f) ? 0.0f : x;
  float nf; asm volatile("cvt.rmi.f32.f32 %0, %1;\n" : "=f"(nf) : "f"(xc));
  float f = xc - nf;
  float p = 0.00145789f;
  p = __fmaf_rn(p, f, 0.00968385f);
  p = __fmaf_rn(p, f, 0.05548173f);
  p = __fmaf_rn(p, f, 0.24022982f);
  p = __fmaf_rn(p, f, 0.69314671f);
  p = __fmaf_rn(p, f, 1.0f);
  return __uint_as_float((uint32_t)((int32_t)nf + 127) << 23) * p;
}
static __device__ __forceinline__ void ink_sm120_mma_nvfp4(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb));
}
template<int BID>
static __device__ __forceinline__ void ink_sm120_mma_mxfp8(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb),"n"(BID));
}
static __device__ __forceinline__ void ink_sm120_mma_f16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
#endif

// Inkling-2-Mini Blackwell sm_120a NVFP4 (L0..19) & MXFP8 (L20..23) block-scaled Tensor Core kernels + PDL + FA4
extern "C" __global__ __launch_bounds__(64, 8) void ink_sm120_nvfp4_quant_act_16(
    int64_t coax_n, int64_t n_tokens, int64_t cols, float gscale,
    coax_v_f32 x_f32, coax_v_u32 out_nv, coax_v_u32 out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_n || n_tokens <= 0 || cols <= 0 || (cols & 63) != 0) return;
  if (item >= n_tokens * (cols >> 6)) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x;
  float gs = (gscale > 0.0f) ? gscale : 1.0f;
  ink_sm120_pdl_wait();
  float v = x_f32.data[item * 64 + tid];
  if ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u) v = 0.0f;
  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  uint32_t sb = ink_sm120_f32_to_ue4m3(amax / (6.0f * gs));
  float sc = ink_sm120_ue4m3_to_f32(sb) * gs;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  float vs = v * inv;
  float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  uint32_t e2 = ink_sm120_cvt_f32x2_e2m1x2(vs, vs_hi);
  uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 8);
  uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 4) << 16);
  if ((tid & 7) == 0) out_nv.data[item * 8 + (tid >> 3)] = e8;
  __shared__ uint32_t sm_s[4];
  if ((tid & 15) == 0) sm_s[tid >> 4] = sb;
  __syncthreads();
  if (tid == 0) out_sc.data[item] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  ink_sm120_pdl_launch();
#else
  (void)gscale; (void)x_f32; (void)out_nv; (void)out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_sm120_mxfp8_quant_act_32(
    int64_t coax_n, int64_t n_tokens, int64_t cols,
    coax_v_f32 x_f32, coax_v_u32 out_mx, coax_v_u32 out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_n || n_tokens <= 0 || cols <= 0 || (cols & 127) != 0) return;
  if (item >= n_tokens * (cols >> 7)) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  ink_sm120_pdl_wait();
  float v = x_f32.data[item * 128 + tid];
  if ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u) v = 0.0f;
  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
  float sc = ink_sm120_ue8m0_to_f32(sb);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  float vs = v * inv;
  float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
  uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
  if ((lane & 3) == 0) out_mx.data[item * 32 + (tid >> 2)] = e4;
  __shared__ uint32_t sm_s[4];
  if (lane == 0) sm_s[warp] = sb;
  __syncthreads();
  if (tid == 0) out_sc.data[item] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  ink_sm120_pdl_launch();
#else
  (void)x_f32; (void)out_mx; (void)out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_sm120_nvfp4_gemm_32(
    int64_t coax_n, int64_t rows, int64_t cols, int64_t n_tokens, float eff_scale, int64_t add_out,
    coax_v_u32 w_nv, coax_v_u32 w_sc, coax_v_u32 x_nv, coax_v_u32 x_sc, coax_v_f32 out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_n || rows <= 0 || cols <= 0 || n_tokens <= 0 || (cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 32;
  int64_t n_k64 = cols >> 6, qwords = cols >> 3;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[32 * 8];
  __shared__ uint32_t sm_xs[32];
  float acc[4][4];
  #pragma unroll
  for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  ink_sm120_pdl_wait();
  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 128;
      int64_t gt = t0 + (idx >> 3);
      sm_x[idx] = (gt < n_tokens) ? x_nv.data[gt * qwords + k64 * 8 + (idx & 7)] : 0u;
    }
    if (tid < 32) {
      int64_t gt = t0 + tid;
      sm_xs[tid] = (gt < n_tokens) ? x_sc.data[gt * n_k64 + k64] : 0u;
    }
    uint32_t a0 = (gr0 < rows) ? w_nv.data[gr0 * qwords + k64 * 8 + lt] : 0u;
    uint32_t a1 = (gr1 < rows) ? w_nv.data[gr1 * qwords + k64 * 8 + lt] : 0u;
    uint32_t a2 = (gr0 < rows) ? w_nv.data[gr0 * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t a3 = (gr1 < rows) ? w_nv.data[gr1 * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t sfa = (grs < rows) ? w_sc.data[grs * n_k64 + k64] : 0u;
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      int cb = n * 8;
      ink_sm120_mma_nvfp4(acc[n], a0, a1, a2, a3,
                          sm_x[(cb + g) * 8 + lt], sm_x[(cb + g) * 8 + 4 + lt], sfa, sm_xs[cb + g]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int n = 0; n < 4; n++) {
    int64_t gt0 = t0 + n * 8 + lt * 2, gt1 = gt0 + 1;
    if (gr0 < rows && gt0 < n_tokens) { float v = acc[n][0] * eff_scale; if (add_out) out.data[gt0 * rows + gr0] += v; else out.data[gt0 * rows + gr0] = v; }
    if (gr0 < rows && gt1 < n_tokens) { float v = acc[n][1] * eff_scale; if (add_out) out.data[gt1 * rows + gr0] += v; else out.data[gt1 * rows + gr0] = v; }
    if (gr1 < rows && gt0 < n_tokens) { float v = acc[n][2] * eff_scale; if (add_out) out.data[gt0 * rows + gr1] += v; else out.data[gt0 * rows + gr1] = v; }
    if (gr1 < rows && gt1 < n_tokens) { float v = acc[n][3] * eff_scale; if (add_out) out.data[gt1 * rows + gr1] += v; else out.data[gt1 * rows + gr1] = v; }
  }
  ink_sm120_pdl_launch();
#else
  (void)eff_scale; (void)add_out; (void)w_nv; (void)w_sc; (void)x_nv; (void)x_sc; (void)out;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_sm120_mxfp8_gemm_32(
    int64_t coax_n, int64_t rows, int64_t cols, int64_t n_tokens, float scale_out, int64_t add_out,
    coax_v_u32 w_mx, coax_v_u32 w_sc, coax_v_u32 x_mx, coax_v_u32 x_sc, coax_v_f32 out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_n || rows <= 0 || cols <= 0 || n_tokens <= 0 || (cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 32;
  int64_t n_k128 = cols >> 7, qwords = cols >> 2;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[32 * 32];
  __shared__ uint32_t sm_xs[32];
  float acc[4][4];
  #pragma unroll
  for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  ink_sm120_pdl_wait();
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int idx = tid + i * 128;
      int64_t gt = t0 + (idx >> 5);
      sm_x[idx] = (gt < n_tokens) ? x_mx.data[gt * qwords + k128 * 32 + (idx & 31)] : 0u;
    }
    if (tid < 32) {
      int64_t gt = t0 + tid;
      sm_xs[tid] = (gt < n_tokens) ? x_sc.data[gt * n_k128 + k128] : 0u;
    }
    uint32_t sfa = (grs < rows) ? w_sc.data[grs * n_k128 + k128] : 0u;
    __syncthreads();
    auto step_k32 = [&](int sid) {
      int wo = sid * 8;
      uint32_t a0 = (gr0 < rows) ? w_mx.data[gr0 * qwords + k128 * 32 + wo + lt] : 0u;
      uint32_t a1 = (gr1 < rows) ? w_mx.data[gr1 * qwords + k128 * 32 + wo + lt] : 0u;
      uint32_t a2 = (gr0 < rows) ? w_mx.data[gr0 * qwords + k128 * 32 + wo + 4 + lt] : 0u;
      uint32_t a3 = (gr1 < rows) ? w_mx.data[gr1 * qwords + k128 * 32 + wo + 4 + lt] : 0u;
      #pragma unroll
      for (int n = 0; n < 4; n++) {
        int cb = n * 8;
        uint32_t b0 = sm_x[(cb + g) * 32 + wo + lt], b1 = sm_x[(cb + g) * 32 + wo + 4 + lt], sfb = sm_xs[cb + g];
        if (sid == 0) ink_sm120_mma_mxfp8<0>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else ink_sm120_mma_mxfp8<3>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    };
    step_k32(0); step_k32(1); step_k32(2); step_k32(3);
    __syncthreads();
  }
  #pragma unroll
  for (int n = 0; n < 4; n++) {
    int64_t gt0 = t0 + n * 8 + lt * 2, gt1 = gt0 + 1;
    if (gr0 < rows && gt0 < n_tokens) { float v = acc[n][0] * scale_out; if (add_out) out.data[gt0 * rows + gr0] += v; else out.data[gt0 * rows + gr0] = v; }
    if (gr0 < rows && gt1 < n_tokens) { float v = acc[n][1] * scale_out; if (add_out) out.data[gt1 * rows + gr0] += v; else out.data[gt1 * rows + gr0] = v; }
    if (gr1 < rows && gt0 < n_tokens) { float v = acc[n][2] * scale_out; if (add_out) out.data[gt0 * rows + gr1] += v; else out.data[gt0 * rows + gr1] = v; }
    if (gr1 < rows && gt1 < n_tokens) { float v = acc[n][3] * scale_out; if (add_out) out.data[gt1 * rows + gr1] += v; else out.data[gt1 * rows + gr1] = v; }
  }
  ink_sm120_pdl_launch();
#else
  (void)scale_out; (void)add_out; (void)w_mx; (void)w_sc; (void)x_mx; (void)x_sc; (void)out;
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void ink_sm120_fa4_gqa(
    int64_t coax_n, int64_t n_tokens, int64_t past_len, int64_t kv_mode,
    int64_t head_dim, int64_t n_head_kv, int64_t gqa,
    coax_v_f32 q_in, coax_v_u16 k_cache, coax_v_u16 v_cache, coax_v_f32 attn_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_n || n_tokens <= 0 || n_head_kv <= 0 || gqa <= 0 || gqa > 16 || head_dim != 128) return;
#if INK_SM120A_ENABLED
  int64_t qg = item / n_head_kv, hkv = item % n_head_kv;
  int64_t tok0 = qg * 8;
  if (tok0 >= n_tokens) return;
  int64_t nq = (tok0 + 8 <= n_tokens) ? 8 : (n_tokens - tok0);
  int64_t n_head = n_head_kv * gqa;
  int64_t max_cell = past_len + tok0 + nq;
  int64_t n_tiles = (max_cell + 15) >> 4;
  const float scale = 0.0883883476f, LOG2E = 1.4426950408889634f;
  __shared__ uint16_t sm_q[16 * 128];
  __shared__ uint16_t sm_k[2][16 * 128];
  __shared__ uint16_t sm_v[2][16 * 128];
  __shared__ float    sm_s[4][16 * 16];
  __shared__ uint16_t sm_p[16 * 16];
  int tid = (int)threadIdx.x, wg = tid >> 7, w = (tid >> 5) & 3, ln = tid & 31, g = ln >> 2, lt = ln & 3;
  int total_qrows = (int)(nq * gqa);
  auto dec_kv = [&](const uint16_t *cache, int64_t cell, int d) -> uint16_t {
    if (kv_mode == 0) return cache[(cell * n_head_kv + hkv) * 128 + d];
    if (kv_mode == 3) {
      int64_t bo = (cell * n_head_kv + hkv) * 64 + (d >> 1);
      uint32_t h2 = ink_sm120_cvt_e4m3x2_f16x2((uint16_t)((cache[bo] >> ((d & 1) * 8)) & 255u));
      return (uint16_t)(h2 & 0xFFFFu);
    }
    return ink_sm120_f32_to_f16(__uint_as_float((uint32_t)cache[(cell * n_head_kv + hkv) * 128 + d] << 16));
  };
  auto stage_kv = [&](int st, int64_t ti, int pt) {
    for (int idx = pt; idx < 16 * 128; idx += 128) {
      int64_t cell = ti * 16 + (idx >> 7);
      int d = idx & 127;
      if (cell < max_cell) { sm_k[st][idx] = dec_kv(k_cache.data, cell, d); sm_v[st][idx] = dec_kv(v_cache.data, cell, d); }
      else { sm_k[st][idx] = 0u; sm_v[st][idx] = 0u; }
    }
  };
  ink_sm120_pdl_wait();
  for (int qbase = 0; qbase < total_qrows; qbase += 16) {
    int qcnt = (qbase + 16 <= total_qrows) ? 16 : (total_qrows - qbase);
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      int qr = idx >> 7, d = idx & 127;
      if (qr < qcnt) {
        int qidx = qbase + qr, qt = qidx / (int)gqa, gh = qidx % (int)gqa;
        sm_q[idx] = ink_sm120_f32_to_f16(q_in.data[((tok0 + qt) * n_head + hkv * gqa + gh) * 128 + d] * scale);
      } else sm_q[idx] = 0u;
    }
    __syncthreads();
    float o_acc[4][4];
    float m_lo = -1e30f, l_lo = 0.0f, m_hi = -1e30f, l_hi = 0.0f;
    if (wg == 0) {
      #pragma unroll
      for (int c = 0; c < 4; c++) o_acc[c][0] = o_acc[c][1] = o_acc[c][2] = o_acc[c][3] = 0.0f;
    }
    if (n_tiles > 0 && wg == 1) stage_kv(0, 0, tid - 128);
    __syncthreads();
    for (int64_t ti = 0; ti < n_tiles; ti++) {
      int cur = (int)(ti & 1), nxt = cur ^ 1;
      if (wg == 1) {
        if (ti + 1 < n_tiles) stage_kv(nxt, ti + 1, tid - 128);
      } else {
        float s0[4] = {0.f,0.f,0.f,0.f}, s1[4] = {0.f,0.f,0.f,0.f};
        int d_start = w * 32;
        for (int ks = 0; ks < 2; ks++) {
          int d0 = d_start + ks * 16;
          uint32_t a0 = ((uint32_t)sm_q[g*128+d0+lt*2]) | ((uint32_t)sm_q[g*128+d0+lt*2+1]<<16);
          uint32_t a1 = ((uint32_t)sm_q[(g+8)*128+d0+lt*2]) | ((uint32_t)sm_q[(g+8)*128+d0+lt*2+1]<<16);
          uint32_t a2 = ((uint32_t)sm_q[g*128+d0+8+lt*2]) | ((uint32_t)sm_q[g*128+d0+8+lt*2+1]<<16);
          uint32_t a3 = ((uint32_t)sm_q[(g+8)*128+d0+8+lt*2]) | ((uint32_t)sm_q[(g+8)*128+d0+8+lt*2+1]<<16);
          uint32_t b00 = ((uint32_t)sm_k[cur][g*128+d0+lt*2]) | ((uint32_t)sm_k[cur][g*128+d0+lt*2+1]<<16);
          uint32_t b01 = ((uint32_t)sm_k[cur][g*128+d0+8+lt*2]) | ((uint32_t)sm_k[cur][g*128+d0+8+lt*2+1]<<16);
          ink_sm120_mma_f16(s0, a0, a1, a2, a3, b00, b01);
          uint32_t b10 = ((uint32_t)sm_k[cur][(g+8)*128+d0+lt*2]) | ((uint32_t)sm_k[cur][(g+8)*128+d0+lt*2+1]<<16);
          uint32_t b11 = ((uint32_t)sm_k[cur][(g+8)*128+d0+8+lt*2]) | ((uint32_t)sm_k[cur][(g+8)*128+d0+8+lt*2+1]<<16);
          ink_sm120_mma_f16(s1, a0, a1, a2, a3, b10, b11);
        }
        sm_s[w][g*16+lt*2]=s0[0]; sm_s[w][g*16+lt*2+1]=s0[1];
        sm_s[w][(g+8)*16+lt*2]=s0[2]; sm_s[w][(g+8)*16+lt*2+1]=s0[3];
        sm_s[w][g*16+8+lt*2]=s1[0]; sm_s[w][g*16+8+lt*2+1]=s1[1];
        sm_s[w][(g+8)*16+8+lt*2]=s1[2]; sm_s[w][(g+8)*16+8+lt*2+1]=s1[3];
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
        auto row_sm = [&](int qr, float &mv, float &lv, float &al) {
          float sc[4]; int qt = (qr < qcnt) ? ((qbase + qr) / (int)gqa) : 0;
          int64_t pq = past_len + tok0 + qt; float rmax = mv;
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            int col = lt * 4 + k4; int64_t cell = ti * 16 + col;
            bool ok = (qr < qcnt) && (cell < max_cell) && (cell <= pq);
            float sv = ok ? (sm_s[0][qr*16+col]+sm_s[1][qr*16+col]+sm_s[2][qr*16+col]+sm_s[3][qr*16+col]) : -1e30f;
            sc[k4] = sv; rmax = fmaxf(rmax, sv);
          }
          rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
          rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
          al = (mv <= -1e29f) ? 0.0f : ink_sm120_fast_exp2((mv - rmax) * LOG2E);
          float lsum = 0.0f;
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            float wv = (sc[k4] > -1e29f) ? ink_sm120_fast_exp2((sc[k4] - rmax) * LOG2E) : 0.0f;
            lsum += wv;
            if (w == 0) sm_p[qr * 16 + lt * 4 + k4] = ink_sm120_f32_to_f16(wv);
          }
          lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
          lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
          lv = lv * al + lsum; mv = rmax;
        };
        float a_lo = 1.0f, a_hi = 1.0f;
        row_sm(g, m_lo, l_lo, a_lo); row_sm(g + 8, m_hi, l_hi, a_hi);
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
        uint32_t pa0 = ((uint32_t)sm_p[g*16+lt*2])|((uint32_t)sm_p[g*16+lt*2+1]<<16);
        uint32_t pa1 = ((uint32_t)sm_p[(g+8)*16+lt*2])|((uint32_t)sm_p[(g+8)*16+lt*2+1]<<16);
        uint32_t pa2 = ((uint32_t)sm_p[g*16+8+lt*2])|((uint32_t)sm_p[g*16+8+lt*2+1]<<16);
        uint32_t pa3 = ((uint32_t)sm_p[(g+8)*16+8+lt*2])|((uint32_t)sm_p[(g+8)*16+8+lt*2+1]<<16);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
          o_acc[c][0]*=a_lo; o_acc[c][1]*=a_lo; o_acc[c][2]*=a_hi; o_acc[c][3]*=a_hi;
          int dcol = d_start + c * 8 + g;
          uint32_t vb0 = ((uint32_t)sm_v[cur][(lt*2)*128+dcol])|((uint32_t)sm_v[cur][(lt*2+1)*128+dcol]<<16);
          uint32_t vb1 = ((uint32_t)sm_v[cur][(8+lt*2)*128+dcol])|((uint32_t)sm_v[cur][(8+lt*2+1)*128+dcol]<<16);
          ink_sm120_mma_f16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
        }
      }
      __syncthreads();
    }
    if (wg == 0) {
      float ilo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f, ihi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
      int d_start = w * 32;
      auto st_el = [&](int qr, int d, float v) {
        if (qr >= qcnt) return;
        int qidx = qbase + qr, qt = qidx / (int)gqa, gh = qidx % (int)gqa;
        attn_out.data[((tok0 + qt) * n_head + hkv * gqa + gh) * 128 + d] = v;
      };
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        int d0 = d_start + c * 8 + lt * 2;
        st_el(g, d0, o_acc[c][0]*ilo); st_el(g, d0+1, o_acc[c][1]*ilo);
        st_el(g+8, d0, o_acc[c][2]*ihi); st_el(g+8, d0+1, o_acc[c][3]*ihi);
      }
    }
    __syncthreads();
  }
  ink_sm120_pdl_launch();
#else
  (void)kv_mode; (void)q_in; (void)k_cache; (void)v_cache; (void)attn_out;
#endif
}
"""
out.append(ink_sm120_extra)
with open(dst_path, "w", encoding="utf-8") as f:
    f.writelines(out)
PY

  local supported_list=""
  supported_list="$("$nvcc_bin" --list-gpu-arch 2>/dev/null || true)"
  local requested="${PTX_ARCHES:-75 80 89 90 100 120}"
  local arches=()
  local probe_cu="$out/obj/arch-probe.cu"
  printf '__global__ void oa_probe(void) {}\n' > "$probe_cu"
  for sm in $requested; do
    if [ -n "$supported_list" ]; then
      if printf '%s\n' "$supported_list" | grep -qx "compute_${sm}"; then
        arches+=("$sm")
      fi
    else
      if "$nvcc_bin" --ptx -arch="compute_${sm}" "$probe_cu" -o "$out/obj/arch-probe.ptx" >/dev/null 2>&1; then
        arches+=("$sm")
      fi
    fi
  done
  rm -f "$probe_cu" "$out/obj/arch-probe.ptx"
  if [ "${#arches[@]}" -eq 0 ]; then
    echo "inkling-cuda-build.sh: nvcc ($nvcc_bin) supports none of requested PTX_ARCHES ($requested)" >&2
    exit 1
  fi

  local pids=()
  local ptx_args=()
  for sm in "${arches[@]}"; do
    local ptx_file="$out/obj/inkling-kernels-sm${sm}.ptx"
    local arch_flag="compute_${sm}"
    if [ "$sm" = "120" ]; then
      local p120="$out/obj/ink-probe-120a.cu"
      printf '__global__ void ink_p120(void) {}\n' > "$p120"
      if "$nvcc_bin" "${nvcc_flags[@]}" -arch="compute_120a" "$p120" -o "$out/obj/ink-probe-120a.ptx" >/dev/null 2>&1; then
        arch_flag="compute_120a"
      fi
      rm -f "$p120" "$out/obj/ink-probe-120a.ptx"
    elif [ "$sm" = "90" ]; then
      local p90="$out/obj/ink-probe-90a.cu"
      printf '__global__ void ink_p90(void) {}\n' > "$p90"
      if "$nvcc_bin" "${nvcc_flags[@]}" -arch="compute_90a" "$p90" -o "$out/obj/ink-probe-90a.ptx" >/dev/null 2>&1; then
        arch_flag="compute_90a"
      fi
      rm -f "$p90" "$out/obj/ink-probe-90a.ptx"
    fi
    "$nvcc_bin" "${nvcc_flags[@]}" -Xptxas -v -arch="${arch_flag}" "$nvcc_src" -o "$ptx_file" > "$out/obj/inkling-ptxas-sm${sm}.log" 2>&1 &
    pids+=($!)
    ptx_args+=("${sm}:${ptx_file}")
  done
  local failed=0
  for p in "${pids[@]}"; do
    if ! wait "$p"; then failed=1; fi
  done
  if [ "$failed" -ne 0 ]; then
    echo "inkling-cuda-build.sh: nvcc --ptx compilation failed" >&2
    exit 1
  fi

  # Pack little-endian PSPTX1 v1 multi-arch bundle (see psionic/platform/cuda-host.h).
  python3 - "$bundle_out" "${ptx_args[@]}" << 'PY'
import hashlib, os, struct, sys

out_path = sys.argv[1]
items = []
for spec in sys.argv[2:]:
    sm_str, ptx_path = spec.split(":", 1)
    sm = int(sm_str)
    with open(ptx_path, "rb") as f:
        data = f.read().rstrip(b"\x00")
    if not data:
        raise SystemExit(f"empty PTX image for sm_{sm}: {ptx_path}")
    items.append((sm, data, hashlib.sha256(data).digest()))
items.sort(key=lambda x: x[0])

header_size = 16
entry_size = 56
offset = header_size + len(items) * entry_size
offset = (offset + 7) & ~7

table = bytearray()
payloads = bytearray()
cur = offset
for sm, data, digest in items:
    pad = ((cur + 7) & ~7) - cur
    if pad:
        payloads.extend(b"\x00" * pad)
        cur += pad
    table.extend(struct.pack("<IIQQ32s", sm, 0, cur, len(data), digest))
    payloads.extend(data)
    payloads.append(0)  # mandatory NUL terminator for cuModuleLoadDataEx()
    cur += len(data) + 1

head_pad = offset - (header_size + len(table))
tmp_path = out_path + f".tmp.{os.getpid()}"
with open(tmp_path, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
os.replace(tmp_path, out_path)

arch_summary = ", ".join(f"sm_{sm}({len(d) // 1024}KB)" for sm, d, _ in items)
total_bytes = os.path.getsize(out_path)
print(f"packed {out_path} ({total_bytes} bytes, {len(items)} arches: {arch_summary})")
PY
}

if [ "$ptx_bundle" = "only" ]; then
  build_ptx_bundle "$out/inkling-kernels-cuda.cu" "$out/inkling-kernels-cuda.ptxb"
  echo "built $out/inkling-kernels-cuda.ptxb and $out/inkling-kernels-cuda.cu"
  exit 0
fi

ink_bundle="$out/obj/inkling-coax-bundle.coax"
cat > "$ink_bundle" <<EOF
#load "$repo/psionic/lib/inkling/json-schema.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
EOF
"$coax" c "$ink_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/json-schema.h" > "$out/obj/json-schema.c"
"$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c"

cflags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -DPSIONIC_TM_HAS_PQ=1 -I"$here" -I"$out/obj")
if [ "$target" = windows ]; then
  cc="${CC:-x86_64-w64-mingw32-gcc}"
  exe=.exe
  # The UTF-8 code page manifest, so paths outside the system code page work.
  windres="${WINDRES:-${cc%gcc}windres}"
  (cd "$here" && "$windres" -O coff inkling-utf8.rc -o "$out/obj/inkling-utf8.res")
  libs=("$out/obj/inkling-utf8.res" -lws2_32 -lm)
else
  cc="${CC:-cc}"
  exe=
  cflags+=(-D_POSIX_C_SOURCE=200809L)
  libs=(-ldl -lpthread -lm)
fi

"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/json-schema.c" -o "$out/obj/json-schema.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o"
"$cc" "${cflags[@]}" -c "$here/batch-scheduler.c" -o "$out/obj/batch-scheduler.o"
"$cc" "${cflags[@]}" -c "$here/psionic-prefix-pool.c" -o "$out/obj/psionic-prefix-pool.o"
"$cc" "${cflags[@]}" -c "$here/psionic-http-serve.c" -o "$out/obj/psionic-http-serve.o"
for unit in cuda-host inkling-gguf inkling-safetensors psionic-sgmv-lora l3-cache inkling-cuda inkling-cli; do
  "$cc" "${cflags[@]}" -c "$here/$unit.c" -o "$out/obj/$unit.o"
done
"$cc" "${cflags[@]}" -DINKLING_HAS_BATCH_SCHEDULER=1 -c "$here/inkling-serve.c" -o "$out/obj/inkling-serve.o"

"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/batch-coax.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/l3-cache.o" "$out/obj/inkling-serve.o" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-serve$exe"
"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/l3-cache.o" "$out/obj/inkling-cli.o" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-cli$exe"

if [ "$ptx_bundle" != "0" ]; then
  build_ptx_bundle "$out/inkling-kernels-cuda.cu" "$out/inkling-kernels-cuda.ptxb"
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, $out/inkling-kernels-cuda.ptxb, and $out/inkling-kernels-cuda.cu"
else
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, and $out/inkling-kernels-cuda.cu"
fi
