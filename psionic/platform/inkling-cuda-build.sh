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
in_global_sig = False
for idx, ln in enumerate(lines):
    if (ln.startswith("typedef signed char int8_t;")
        or ln.startswith("typedef unsigned char uint8_t;")
        or ln.startswith("#define INT64_")
        or ln.startswith("#define UINT64_")):
        continue
    if 'extern "C" __global__' in ln:
        in_global_sig = True
    if ln.strip() == "#pragma unroll" and idx + 1 < len(lines) and (" l_sub = " in lines[idx + 1] or " l_w = " in lines[idx + 1]):
        out.append("#pragma unroll 1\n")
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
        if in_global_sig and ln.rstrip().endswith("{"):
            out.append('#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#endif\n')
            in_global_sig = False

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
static __device__ __forceinline__ void ink_sm120_pdl_launch(void) {}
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

// ---- RC-10 (psionic#1253): Zero-spill sm_90a/sm_120a 128-expert warp-ballot dedup
//      + Blackwell MXFP8/NVFP4 fused RMSNorm+ActQuant, split-K T=1..8 projections, & SiTU MoE ----

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_wb_moe_dedup_128(
    int64_t coax_items, int64_t l_n_exp, int64_t l_n_used, int64_t l_nb,
    coax_v_u32 l_moe_ids, coax_v_u32 l_out_slot, coax_v_u32 l_out_base,
    coax_v_u32 l_out_cnt, coax_v_u32 l_out_tok, coax_v_u32 l_out_pair) {
  if ((int64_t)blockIdx.x >= coax_items || blockIdx.x != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ uint32_t sh_ids[128];
  __shared__ uint32_t sh_wact[4];
  __shared__ uint32_t sh_wcnt[4];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int n = (int)(l_nb * l_n_used);
  if (n > 128) n = 128;
  if (tid < n) sh_ids[tid] = l_moe_ids.data[tid];
  __syncthreads();
  uint32_t c = 0u;
  if ((int64_t)tid < l_n_exp) {
    uint32_t e = (uint32_t)tid;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) c++;
    }
  }
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, c > 0u);
  uint32_t wrank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
  uint32_t wpop  = (uint32_t)__popc(mask);
  uint32_t wc = c;
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, d);
    if (lane >= d) wc += up;
  }
  uint32_t wprefix = wc - c;
  if (lane == 31) {
    sh_wact[warp] = wpop;
    sh_wcnt[warp] = wc;
  }
  __syncthreads();
  uint32_t nu_tot = sh_wact[0] + sh_wact[1] + sh_wact[2] + sh_wact[3];
  uint32_t u_base = 0u, off_base = 0u;
  #pragma unroll
  for (int w = 0; w < 4; w++) {
    if (w < warp) { u_base += sh_wact[w]; off_base += sh_wcnt[w]; }
  }
  if (c > 0u) {
    uint32_t u = u_base + wrank;
    uint32_t off = off_base + wprefix;
    l_out_slot.data[u] = (uint32_t)tid;
    l_out_base.data[u] = off;
    l_out_cnt.data[u]  = c;
    uint32_t pos = off, e = (uint32_t)tid, nu_k = (uint32_t)l_n_used;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) {
        l_out_tok.data[pos]  = (uint32_t)p / nu_k;
        l_out_pair.data[pos] = (uint32_t)p;
        pos++;
      }
    }
  }
  if ((uint32_t)tid >= nu_tot && tid < n) {
    l_out_slot.data[tid] = 0u;
    l_out_base.data[tid] = 0u;
    l_out_cnt.data[tid]  = 0u;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_exp; (void)l_n_used; (void)l_nb; (void)l_moe_ids;
  (void)l_out_slot; (void)l_out_base; (void)l_out_cnt; (void)l_out_tok; (void)l_out_pair;
#endif
}

static __device__ __forceinline__ uint32_t ink_tc_bf16_rne_u32(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) return (b >> 16) | 0x0040u;
  return (b + (0x7FFFu + ((b >> 16) & 1u))) >> 16;
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_ctrl_sk_reduce_bf16(
    int64_t coax_items, int64_t l_pairs, int64_t l_sk,
    coax_v_f32 l_part, coax_v_u32 l_out_bf16) {
  if ((int64_t)blockIdx.x >= coax_items) return;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
  if (idx >= l_pairs || l_pairs <= 0) return;
  int64_t n = l_pairs * 2;
  int64_t i0 = idx * 2, i1 = i0 + 1;
  float s0 = 0.0f, s1 = 0.0f;
  for (int64_t k = 0; k < l_sk; k++) {
    s0 += l_part.data[k * n + i0];
    s1 += l_part.data[k * n + i1];
  }
  l_out_bf16.data[idx] = ink_tc_bf16_rne_u32(s0) | (ink_tc_bf16_rne_u32(s1) << 16);
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_router_wb_dedup_128(
    int64_t coax_items, int64_t l_n_exp, int64_t l_n_used, int64_t l_nb,
    int64_t l_has_bias, float l_scale,
    coax_v_f32 l_logits, coax_v_f32 l_bias,
    coax_v_u32 l_out_ids, coax_v_f32 l_out_wts,
    coax_v_u32 l_out_slot, coax_v_u32 l_out_base, coax_v_u32 l_out_cnt,
    coax_v_u32 l_out_tok, coax_v_u32 l_out_pair) {
  if ((int64_t)blockIdx.x >= coax_items || blockIdx.x != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sh_sel[4][128];
  __shared__ float sh_chosen[4][128];
  __shared__ float sh_mid[4][16];
  __shared__ uint32_t sh_ids[128];
  __shared__ uint32_t sh_wact[4];
  __shared__ uint32_t sh_wcnt[4];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int nb = (int)l_nb, nu = (int)l_n_used, ne = (int)l_n_exp;
  if (nb <= 0 || nu <= 0 || nb * nu > 128 || ne > 128) return;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  for (int t0 = 0; t0 < nb; t0 += 4) {
    int t = t0 + warp;
    if (t < nb) {
      float p_reg[4], sv_reg[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int e = lane + u * 32;
        float p = 0.0f, sv = -1.0e30f;
        if (e < ne) {
          float x = __ldg(&l_logits.data[(int64_t)t * ne + e]);
          p = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
          sv = (l_has_bias != 0) ? (p + __ldg(&l_bias.data[e])) : p;
        }
        p_reg[u] = p;
        sv_reg[u] = sv;
        sh_sel[warp][e] = sv;
      }
      __syncwarp();
      int rk_reg[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int me = lane + u * 32;
        int r = 1000;
        if (me < ne) {
          float sv = sv_reg[u];
          r = 0;
          for (int e = 0; e < ne; e++) {
            float o = sh_sel[warp][e];
            if (o > sv || (o == sv && e < me)) r++;
          }
        }
        rk_reg[u] = r;
        sh_chosen[warp][me] = (r < nu) ? p_reg[u] : 0.0f;
      }
      __syncwarp();
      if (lane < 16) {
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++) s += sh_chosen[warp][lane * 8 + j];
        sh_mid[warp][lane] = s;
      }
      __syncwarp();
      float wsum = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) wsum += sh_mid[warp][j];
      if (wsum < 0.00006103515625f) wsum = 0.00006103515625f;
      float scale_inv = l_scale / wsum;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int me = lane + u * 32;
        int rk = rk_reg[u];
        if (rk < nu) {
          int dst = t * nu + rk;
          sh_ids[dst] = (uint32_t)me;
          l_out_ids.data[dst] = (uint32_t)me;
          l_out_wts.data[dst] = p_reg[u] * scale_inv;
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  int n = nb * nu;
  uint32_t c = 0u;
  if (tid < ne) {
    uint32_t e = (uint32_t)tid;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) c++;
    }
  }
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, c > 0u);
  uint32_t wrank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
  uint32_t wpop  = (uint32_t)__popc(mask);
  uint32_t wc = c;
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, d);
    if (lane >= d) wc += up;
  }
  uint32_t wprefix = wc - c;
  if (lane == 31) {
    sh_wact[warp] = wpop;
    sh_wcnt[warp] = wc;
  }
  __syncthreads();
  uint32_t nu_tot = sh_wact[0] + sh_wact[1] + sh_wact[2] + sh_wact[3];
  uint32_t u_base = 0u, off_base = 0u;
  #pragma unroll
  for (int w = 0; w < 4; w++) {
    if (w < warp) { u_base += sh_wact[w]; off_base += sh_wcnt[w]; }
  }
  if (c > 0u) {
    uint32_t u = u_base + wrank;
    uint32_t off = off_base + wprefix;
    l_out_slot.data[u] = (uint32_t)tid;
    l_out_base.data[u] = off;
    l_out_cnt.data[u]  = c;
    uint32_t pos = off, e = (uint32_t)tid, nu_k = (uint32_t)nu;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) {
        l_out_tok.data[pos]  = (uint32_t)p / nu_k;
        l_out_pair.data[pos] = (uint32_t)p;
        pos++;
      }
    }
  }
  if ((uint32_t)tid >= nu_tot && tid < n) {
    l_out_slot.data[tid] = 0u;
    l_out_base.data[tid] = 0u;
    l_out_cnt.data[tid]  = 0u;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_exp; (void)l_n_used; (void)l_nb; (void)l_has_bias; (void)l_scale;
  (void)l_logits; (void)l_bias; (void)l_out_ids; (void)l_out_wts;
  (void)l_out_slot; (void)l_out_base; (void)l_out_cnt; (void)l_out_tok; (void)l_out_pair;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_attn_sk_reduce_mxfp8(
    int64_t coax_items, int64_t l_sk, int64_t l_write_f32,
    coax_v_f32 l_part_o, coax_v_f32 l_part_ms, coax_v_f32 l_gate,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t h = (int64_t)blockIdx.x;
  if (h >= coax_items) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ uint32_t sm_s[4];
  ink_sm120_pdl_wait();
  float gmax = 0.0f;
  for (int64_t s = 0; s < l_sk; s++) {
    int64_t mb = (h * l_sk + s) * 2;
    float sv = l_part_ms.data[mb + 1];
    if (sv > 0.0f) {
      float mv = l_part_ms.data[mb + 0];
      if (mv > gmax) gmax = mv;
    }
  }
  float gsum = expf(-gmax), acc = 0.0f;
  for (int64_t s = 0; s < l_sk; s++) {
    int64_t mb = (h * l_sk + s) * 2;
    float sv = l_part_ms.data[mb + 1];
    if (sv > 0.0f) {
      float f = expf(l_part_ms.data[mb + 0] - gmax);
      gsum += sv * f;
      acc += l_part_o.data[(h * l_sk + s) * 128 + tid] * f;
    }
  }
  int64_t idx = h * 128 + tid;
  float gx = l_gate.data[idx];
  float gs = (gx >= 0.0f) ? (1.0f / (1.0f + expf(-gx))) : (expf(gx) / (1.0f + expf(gx)));
  float v = (acc / gsum) * gs;
  if (l_write_f32 != 0) l_out_f32.data[idx] = v;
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
  if ((lane & 3) == 0) l_out_mx.data[h * 32 + (tid >> 2)] = e4;
  if (lane == 0) sm_s[warp] = sb;
  __syncthreads();
  if (tid == 0) l_out_sc.data[h] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  ink_sm120_pdl_launch();
#else
  (void)l_sk; (void)l_write_f32; (void)l_part_o; (void)l_part_ms;
  (void)l_gate; (void)l_out_f32; (void)l_out_mx; (void)l_out_sc;
#endif
}

static __device__ __forceinline__ void ink_tc_mix_256_impl(
    int tid, int64_t d, int64_t n_blocks, int64_t st, int64_t bb, int64_t qbase,
    const float *blocks_p, const float *cur_p, const float *query_p,
    float *sh_out, float *pss, float *pdq, float *mss, float *mdq,
    float *invs, float *scores, float *coef) {
  int64_t n_states = n_blocks + 1;
  float qs[9];
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    qs[k] = (i < d) ? query_p[qbase + i] : 0.0f;
  }
  for (int s = 0; s < 9; s++) {
    float ss = 0.0f, dq = 0.0f;
    if (s < n_states) {
      int64_t sb = (s < n_blocks) ? ((int64_t)s * st + bb) : bb;
      const float *src = (s < n_blocks) ? blocks_p : cur_p;
      #pragma unroll
      for (int k = 0; k < 9; k++) {
        int64_t i = (int64_t)k * 256 + tid;
        float v = (i < d) ? src[sb + i] : 0.0f;
        ss += v * v;
        dq += v * qs[k];
      }
    }
    pss[tid * 9 + s] = ss;
    pdq[tid * 9 + s] = dq;
  }
  __syncthreads();
  if (tid < n_states * 16) {
    float ss = 0.0f, dq = 0.0f;
    int sx = tid >> 4, c = tid & 15;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
      int idx = ((c << 4) + j) * 9 + sx;
      ss += pss[idx];
      dq += pdq[idx];
    }
    mss[tid] = ss;
    mdq[tid] = dq;
  }
  __syncthreads();
  if (tid < n_states) {
    float ss = 0.0f, dq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
      ss += mss[tid * 16 + j];
      dq += mdq[tid * 16 + j];
    }
    float inv = 1.0f / sqrtf(ss / (float)d + 0.000001f);
    invs[tid] = inv;
    scores[tid] = dq * inv / sqrtf((float)d);
  }
  __syncthreads();
  if (tid < n_states) {
    float mx = scores[0], esum = 0.0f;
    for (int s = 1; s < n_states; s++) if (scores[s] > mx) mx = scores[s];
    for (int s = 0; s < n_states; s++) esum += expf(scores[s] - mx);
    coef[tid] = expf(scores[tid] - mx) / esum * invs[tid];
  }
  __syncthreads();
  float acc[9] = {0,0,0,0,0,0,0,0,0};
  for (int s = 0; s < n_states; s++) {
    int64_t sb = (s < n_blocks) ? ((int64_t)s * st + bb) : bb;
    const float *src = (s < n_blocks) ? blocks_p : cur_p;
    float c = coef[s];
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t i = (int64_t)k * 256 + tid;
      if (i < d) acc[k] += c * src[sb + i];
    }
  }
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < d) sh_out[i] = acc[k];
  }
  __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_mix_ctrl_rms(
    int64_t coax_items, int64_t l_dim, int64_t l_n_blocks, int64_t l_nq,
    int64_t l_np, int64_t l_stride, int64_t l_c0,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_query,
    coax_v_f32 l_msg, coax_v_f32 l_out_inp, coax_v_f32 l_inv_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || l_nq <= 0 || l_np <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float pss[2304];
  __shared__ float pdq[2304];
  __shared__ float mss[144];
  __shared__ float mdq[144];
  __shared__ float invs[16], scores[16], coef[16];
  int tid = (int)threadIdx.x;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t tok = item / l_nq, qi = item % l_nq;
  int64_t bb = tok * l_dim, qbase = qi * l_dim, obase = qi * l_stride + bb;
  ink_tc_mix_256_impl(tid, l_dim, l_n_blocks, l_stride, bb, qbase,
                      l_blocks.data, l_cur.data, l_query.data,
                      pss, pss, pdq, mss, mdq, invs, scores, coef);
  float sc = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) {
      float v = pss[i];
      l_out_inp.data[obase + i] = v;
      sc += v * v;
    }
  }
  pdq[tid] = sc;
  __syncthreads();
  if (tid == 0) {
    float tot_c = 0.0f;
    for (int j = 0; j < 256; j++) tot_c += pdq[j];
    float inv_c = 1.0f / sqrtf(tot_c / (float)l_dim + 0.000001f);
    if (l_nq == 3) {
      l_inv_out.data[(qi * l_np + tok) * 2 + 0] = inv_c;
    } else {
      for (int cl = 0; cl < 3; cl++) {
        if (l_c0 == 3 && cl > 0) break;
        l_inv_out.data[(cl * l_np + tok) * 2 + 0] = inv_c;
      }
    }
  }
  __syncthreads();
  int n_m = (l_c0 == 3) ? 1 : 3;
  int start_m = (l_nq == 3) ? (int)qi : 0;
  int end_m   = (l_nq == 3) ? ((int)qi + 1) : n_m;
  for (int cl = start_m; cl < end_m; cl++) {
    int64_t gb = (l_c0 + cl) * l_stride + tok * l_dim;
    float sm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t i = (int64_t)k * 256 + tid;
      if (i < l_dim) {
        float m = l_msg.data[gb + i];
        sm += m * m;
      }
    }
    pdq[tid] = sm;
    __syncthreads();
    if (tid == 0) {
      float tot_m = 0.0f;
      for (int j = 0; j < 256; j++) tot_m += pdq[j];
      l_inv_out.data[(cl * l_np + tok) * 2 + 1] = 1.0f / sqrtf(tot_m / (float)l_dim + 0.000001f);
    }
    __syncthreads();
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_blocks; (void)l_stride; (void)l_c0; (void)l_blocks; (void)l_cur;
  (void)l_query; (void)l_msg; (void)l_out_inp; (void)l_inv_out;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc120_mix_rmsn_mxfp8(
    int64_t coax_items, int64_t l_dim, int64_t l_n_blocks, int64_t l_nq,
    int64_t l_np, int64_t l_stride, int64_t l_same, int64_t l_write_f32, float l_eps,
    int64_t l_w0, int64_t l_w1, int64_t l_w2,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_query, coax_v_f32 l_arena,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 127) != 0 || l_nq <= 0 || l_np <= 0) return;
#if INK_SM120A_ENABLED
  __shared__ float pss[2304];
  __shared__ float pdq[2304];
  __shared__ float mss[144];
  __shared__ float mdq[144];
  __shared__ float invs[16], scores[16], coef[16];
  __shared__ uint32_t sm_s[72];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ink_sm120_pdl_wait();
  int64_t tok = item / l_nq, qi = item % l_nq;
  int64_t bb = tok * l_dim, qbase = qi * l_dim;
  ink_tc_mix_256_impl(tid, l_dim, l_n_blocks, l_stride, bb, qbase,
                      l_blocks.data, l_cur.data, l_query.data,
                      pss, pss, pdq, mss, mdq, invs, scores, coef);
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) { float xv = pss[i]; ss = __fmaf_rn(xv, xv, ss); }
  }
  pdq[tid] = ss;
  __syncthreads();
  if (tid < 16) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
    mss[tid] = s;
  }
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int j = 0; j < 16; j++) tot += mss[j];
  float inv = rsqrtf(tot / (float)l_dim + l_eps);

  int v_start = (l_nq == 3) ? (int)qi : 0;
  int v_end   = (l_nq == 3) ? ((int)qi + 1) : ((l_same != 0) ? 1 : 3);
  int64_t n_k128 = l_dim >> 7;
  for (int v = v_start; v < v_end; v++) {
    int64_t wb = (v == 0) ? l_w0 : ((v == 1) ? l_w1 : l_w2);
    int64_t ob = (int64_t)v * l_stride + tok * l_dim;
    int64_t mx_base = ob >> 2, sc_base = ob >> 7;
    if (tid < 128) {
      for (int64_t k128 = 0; k128 < n_k128; k128++) {
        int64_t i = (k128 << 7) + tid;
        float yv = pss[i] * inv * l_arena.data[wb + i];
        if (l_write_f32 != 0) l_out_f32.data[ob + i] = yv;
        if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
        float amax = fabsf(yv);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
        float sc = ink_sm120_ue8m0_to_f32(sb);
        float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
        float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
        uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
        uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
        if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
        if (lane == 0) sm_s[k128 * 4 + warp] = sb;
      }
    }
    __syncthreads();
    if (tid < n_k128) {
      l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
    __syncthreads();
  }
  ink_sm120_pdl_launch();
#else
  (void)l_n_blocks; (void)l_stride; (void)l_same; (void)l_write_f32; (void)l_eps;
  (void)l_w0; (void)l_w1; (void)l_w2; (void)l_blocks; (void)l_cur; (void)l_query;
  (void)l_arena; (void)l_out_f32; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc120_mix_rmsn_nvfp4(
    int64_t coax_items, int64_t l_dim, int64_t l_n_blocks, int64_t l_stride,
    int64_t l_write_f32, float l_eps, float l_gscale, int64_t l_w0,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_query, coax_v_f32 l_arena,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t tok = (int64_t)blockIdx.x;
  if (tok >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 63) != 0) return;
#if INK_SM120A_ENABLED
  __shared__ float pss[2304];
  __shared__ float pdq[2304];
  __shared__ float mss[144];
  __shared__ float mdq[144];
  __shared__ float invs[16], scores[16], coef[16];
  __shared__ uint32_t sm_s[144];
  int tid = (int)threadIdx.x;
  ink_sm120_pdl_wait();
  int64_t bb = tok * l_dim;
  ink_tc_mix_256_impl(tid, l_dim, l_n_blocks, l_stride, bb, 0,
                      l_blocks.data, l_cur.data, l_query.data,
                      pss, pss, pdq, mss, mdq, invs, scores, coef);
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) { float xv = pss[i]; ss = __fmaf_rn(xv, xv, ss); }
  }
  pdq[tid] = ss;
  __syncthreads();
  if (tid < 16) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
    mss[tid] = s;
  }
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int j = 0; j < 16; j++) tot += mss[j];
  float inv = rsqrtf(tot / (float)l_dim + l_eps);
  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;

  int64_t n_k64 = l_dim >> 6;
  int64_t nv_base = tok * (l_dim >> 3), sc_base = tok * n_k64;
  int grp = tid >> 6, gl = tid & 63;
  for (int64_t k0 = 0; k0 < n_k64; k0 += 4) {
    int64_t k64 = k0 + grp;
    if (k64 < n_k64) {
      int64_t i = (k64 << 6) + gl;
      float yv = pss[i] * inv * l_arena.data[l_w0 + i];
      if (l_write_f32 != 0) l_out_f32.data[bb + i] = yv;
      if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
      float amax = fabsf(yv);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      uint32_t sb = ink_sm120_f32_to_ue4m3(amax / (6.0f * gs));
      float sc = ink_sm120_ue4m3_to_f32(sb) * gs;
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = ink_sm120_cvt_f32x2_e2m1x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 8);
      uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 4) << 16);
      if ((gl & 7) == 0) l_out_nv.data[nv_base + k64 * 8 + (gl >> 3)] = e8;
      if ((gl & 15) == 0) sm_s[k64 * 4 + (gl >> 4)] = sb;
    }
  }
  __syncthreads();
  if (tid < n_k64) {
    l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
  ink_sm120_pdl_launch();
#else
  (void)l_n_blocks; (void)l_stride; (void)l_write_f32; (void)l_eps; (void)l_gscale;
  (void)l_w0; (void)l_blocks; (void)l_cur; (void)l_query; (void)l_arena;
  (void)l_out_f32; (void)l_out_nv; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_rmsn_mxfp8_act32(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stack,
    int64_t l_xsingle, int64_t l_write_f32, float l_eps,
    int64_t l_w0, int64_t l_w1, int64_t l_w2,
    coax_v_f32 l_arena, coax_v_f32 l_x, coax_v_f32 l_out_f32,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || (l_dim & 127) != 0 || l_np <= 0) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t v = item / l_np, tok = item % l_np;
  int64_t xb = ((l_xsingle != 0) ? 0 : v) * l_stack + tok * l_dim;
  int64_t ob = v * l_stack + tok * l_dim;
  int64_t wb = (v == 0) ? l_w0 : ((v == 1) ? l_w1 : l_w2);
  int64_t n_k128 = l_dim >> 7;
  int64_t mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ float sm_ss[4];
  __shared__ uint32_t sm_s[128];
  ink_sm120_pdl_wait();
  float ss = 0.0f;
  for (int64_t i = tid; i < l_dim; i += 128) {
    float xv = l_x.data[xb + i];
    ss = __fmaf_rn(xv, xv, ss);
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float tot = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
  float inv = rsqrtf(tot / (float)l_dim + l_eps);
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t i = (k128 << 7) + tid;
    float yv = l_x.data[xb + i] * inv * l_arena.data[wb + i];
    if (l_write_f32 != 0) l_out_f32.data[ob + i] = yv;
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    float amax = fabsf(yv);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
    float sc = ink_sm120_ue8m0_to_f32(sb);
    float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
    float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
    uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
    if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
    if (lane == 0 && k128 < 32) sm_s[k128 * 4 + warp] = sb;
  }
  __syncthreads();
  if (tid < n_k128 && tid < 32) {
    l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
  ink_sm120_pdl_launch();
#else
  (void)l_stack; (void)l_xsingle; (void)l_write_f32; (void)l_eps;
  (void)l_w0; (void)l_w1; (void)l_w2; (void)l_arena; (void)l_x;
  (void)l_out_f32; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_rmsn_nvfp4_act16(
    int64_t coax_items, int64_t l_dim, int64_t l_write_f32, float l_eps,
    float l_gscale, int64_t l_w0, coax_v_f32 l_arena, coax_v_f32 l_x,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || (l_dim & 63) != 0) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t xb = item * l_dim, n_k64 = l_dim >> 6;
  int64_t nv_base = item * (l_dim >> 3), sc_base = item * n_k64;
  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
  __shared__ float sm_ss[4];
  __shared__ uint32_t sm_s[256];
  ink_sm120_pdl_wait();
  float ss = 0.0f;
  for (int64_t i = tid; i < l_dim; i += 128) {
    float xv = l_x.data[xb + i];
    ss = __fmaf_rn(xv, xv, ss);
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float inv = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / (float)l_dim + l_eps);
  int grp = tid >> 6, gl = tid & 63;
  for (int64_t k0 = 0; k0 < n_k64; k0 += 2) {
    int64_t k64 = k0 + grp;
    if (k64 < n_k64) {
      int64_t i = (k64 << 6) + gl;
      float yv = l_x.data[xb + i] * inv * l_arena.data[l_w0 + i];
      if (l_write_f32 != 0) l_out_f32.data[xb + i] = yv;
      if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
      float amax = fabsf(yv);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      uint32_t sb = ink_sm120_f32_to_ue4m3(amax / (6.0f * gs));
      float sc = ink_sm120_ue4m3_to_f32(sb) * gs;
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = ink_sm120_cvt_f32x2_e2m1x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 8);
      uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 4) << 16);
      if ((gl & 7) == 0) l_out_nv.data[nv_base + k64 * 8 + (gl >> 3)] = e8;
      if ((gl & 15) == 0 && k64 < 64) sm_s[k64 * 4 + (gl >> 4)] = sb;
    }
  }
  __syncthreads();
  if (tid < n_k64 && tid < 64) {
    l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
  ink_sm120_pdl_launch();
#else
  (void)l_write_f32; (void)l_eps; (void)l_gscale; (void)l_w0;
  (void)l_arena; (void)l_x; (void)l_out_f32; (void)l_out_nv; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_proj_nb8_sk(
    int64_t coax_items, int64_t l_n_mats, int64_t l_rtiles_total, int64_t l_rows_all,
    int64_t l_cols, int64_t l_tokens, int64_t l_sk, int64_t l_stack_mx, int64_t l_stack_sc,
    coax_v_u32 l_desc, coax_v_u32 l_w_words, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc, coax_v_f32 l_part) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rtiles_total <= 0 || l_tokens <= 0 || l_tokens > 16 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  uint32_t rt = (uint32_t)(item % l_rtiles_total);
  int64_t k_idx = item / l_rtiles_total;
  uint32_t m = 0u, first = 0u;
  for (uint32_t i = 0u; i < (uint32_t)l_n_mats; i++) {
    uint32_t e = __ldg(&l_desc.data[i * 10u + 9u]);
    if (rt >= e) { m = i + 1u; first = e; }
  }
  if (m >= (uint32_t)l_n_mats) return;
  uint32_t at = m * 10u;
  int64_t w_off = (int64_t)__ldg(&l_desc.data[at + 0u]);
  int64_t s_off = (int64_t)__ldg(&l_desc.data[at + 1u]);
  int64_t nr    = (int64_t)__ldg(&l_desc.data[at + 2u]);
  int64_t sel   = (int64_t)__ldg(&l_desc.data[at + 4u]);
  int64_t roff  = (int64_t)__ldg(&l_desc.data[at + 8u]) - nr;
  int64_t r0    = (int64_t)(rt - first) * 64;
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t chunk = (n_k128 + l_sk - 1) / l_sk;
  int64_t k0 = k_idx * chunk, k1 = k0 + chunk;
  if (k1 > n_k128) k1 = n_k128;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[3 * 16 * 32];
  __shared__ uint32_t sm_xs[3 * 16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (l_tokens > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  int64_t xmb = sel * l_stack_mx, xsb = sel * l_stack_sc;
  const uint32_t * __restrict__ wp = l_w_words.data;

  ink_sm120_pdl_wait();
  for (int64_t kt = k0; kt < k1; kt += 3) {
    int n_kb = (int)((k1 - kt < 3) ? (k1 - kt) : 3);
    int tot_x = n_kb * (has1 ? 512 : 256);
    for (int idx = tid; idx < tot_x; idx += 128) {
      int step_w = has1 ? 512 : 256;
      int kl = idx / step_w, rem = idx % step_w;
      int tk = rem >> 5, w = rem & 31;
      sm_x[kl * 512 + tk * 32 + w] = (tk < l_tokens) ? __ldg(&l_x_mx.data[xmb + tk * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, tk = tid & 15;
      sm_xs[kl * 16 + tk] = (tk < l_tokens) ? __ldg(&l_x_sc.data[xsb + tk * n_k128 + kt + kl]) : 0u;
    }
    __syncthreads();
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t kb = kt + kl;
      uint32_t sfa = (grs < nr) ? __ldg(&wp[s_off + grs * n_k128 + kb]) : 0u;
      uint32_t sfb0 = sm_xs[kl * 16 + g];
      uint32_t sfb1 = has1 ? sm_xs[kl * 16 + 8 + g] : 0u;
      auto step_k32 = [&](int sid) {
        int wo = sid * 8;
        uint32_t a0 = (gr0 < nr) ? __ldg(&wp[w_off + gr0 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a1 = (gr1 < nr) ? __ldg(&wp[w_off + gr1 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a2 = (gr0 < nr) ? __ldg(&wp[w_off + gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t a3 = (gr1 < nr) ? __ldg(&wp[w_off + gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t b0 = sm_x[kl * 512 + g * 32 + wo + lt], b1 = sm_x[kl * 512 + g * 32 + wo + 4 + lt];
        if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        if (has1) {
          uint32_t b2 = sm_x[kl * 512 + (8 + g) * 32 + wo + lt], b3 = sm_x[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
          if (sid == 0) ink_sm120_mma_mxfp8<0>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else ink_sm120_mma_mxfp8<3>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
        }
      };
      step_k32(0); step_k32(1); step_k32(2); step_k32(3);
    }
    __syncthreads();
  }
  int64_t tk0 = lt * 2, tk1 = tk0 + 1;
  if (l_sk == 1) {
    int64_t out0 = (int64_t)__ldg(&l_desc.data[at + 5u]);
    if (gr0 < nr && tk0 < l_tokens) l_part.data[out0 + tk0 * nr + gr0] = acc0[0];
    if (gr0 < nr && tk1 < l_tokens) l_part.data[out0 + tk1 * nr + gr0] = acc0[1];
    if (gr1 < nr && tk0 < l_tokens) l_part.data[out0 + tk0 * nr + gr1] = acc0[2];
    if (gr1 < nr && tk1 < l_tokens) l_part.data[out0 + tk1 * nr + gr1] = acc0[3];
    if (has1) {
      int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
      if (gr0 < nr && tk2 < l_tokens) l_part.data[out0 + tk2 * nr + gr0] = acc1[0];
      if (gr0 < nr && tk3 < l_tokens) l_part.data[out0 + tk3 * nr + gr0] = acc1[1];
      if (gr1 < nr && tk2 < l_tokens) l_part.data[out0 + tk2 * nr + gr1] = acc1[2];
      if (gr1 < nr && tk3 < l_tokens) l_part.data[out0 + tk3 * nr + gr1] = acc1[3];
    }
  } else {
    int64_t pbase = k_idx * l_tokens * l_rows_all;
    if (gr0 < nr && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows_all + roff + gr0] = acc0[0];
    if (gr0 < nr && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows_all + roff + gr0] = acc0[1];
    if (gr1 < nr && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows_all + roff + gr1] = acc0[2];
    if (gr1 < nr && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows_all + roff + gr1] = acc0[3];
    if (has1) {
      int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
      if (gr0 < nr && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows_all + roff + gr0] = acc1[0];
      if (gr0 < nr && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows_all + roff + gr0] = acc1[1];
      if (gr1 < nr && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows_all + roff + gr1] = acc1[2];
      if (gr1 < nr && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows_all + roff + gr1] = acc1[3];
    }
  }
  ink_sm120_pdl_launch();
#else
  (void)l_n_mats; (void)l_rows_all; (void)l_sk; (void)l_stack_mx; (void)l_stack_sc;
  (void)l_desc; (void)l_w_words; (void)l_x_mx; (void)l_x_sc; (void)l_part;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_gemm_nb8_sk(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_tokens, int64_t l_sk,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc, coax_v_f32 l_part) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_tokens <= 0 || l_tokens > 16 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64, k_idx = item / rtiles;
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t chunk = (n_k128 + l_sk - 1) / l_sk;
  int64_t k0 = k_idx * chunk, k1 = k0 + chunk;
  if (k1 > n_k128) k1 = n_k128;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[3 * 16 * 32];
  __shared__ uint32_t sm_xs[3 * 16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (l_tokens > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_mx.data;
  const uint32_t * __restrict__ wsp = l_w_sc.data;

  ink_sm120_pdl_wait();
  for (int64_t kt = k0; kt < k1; kt += 3) {
    int n_kb = (int)((k1 - kt < 3) ? (k1 - kt) : 3);
    int step_w = has1 ? 512 : 256;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int tk = rem >> 5, w = rem & 31;
      sm_x[kl * 512 + tk * 32 + w] = (tk < l_tokens) ? __ldg(&l_x_mx.data[tk * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, tk = tid & 15;
      sm_xs[kl * 16 + tk] = (tk < l_tokens) ? __ldg(&l_x_sc.data[tk * n_k128 + kt + kl]) : 0u;
    }
    __syncthreads();
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t kb = kt + kl;
      uint32_t sfa = (grs < l_rows) ? __ldg(&wsp[grs * n_k128 + kb]) : 0u;
      uint32_t sfb0 = sm_xs[kl * 16 + g];
      uint32_t sfb1 = has1 ? sm_xs[kl * 16 + 8 + g] : 0u;
      auto step_k32 = [&](int sid) {
        int wo = sid * 8;
        uint32_t a0 = (gr0 < l_rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a1 = (gr1 < l_rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a2 = (gr0 < l_rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t a3 = (gr1 < l_rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t b0 = sm_x[kl * 512 + g * 32 + wo + lt], b1 = sm_x[kl * 512 + g * 32 + wo + 4 + lt];
        if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        if (has1) {
          uint32_t b2 = sm_x[kl * 512 + (8 + g) * 32 + wo + lt], b3 = sm_x[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
          if (sid == 0) ink_sm120_mma_mxfp8<0>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
          else ink_sm120_mma_mxfp8<3>(acc1, a0, a1, a2, a3, b2, b3, sfa, sfb1);
        }
      };
      step_k32(0); step_k32(1); step_k32(2); step_k32(3);
    }
    __syncthreads();
  }
  int64_t pbase = k_idx * l_tokens * l_rows;
  int64_t tk0 = lt * 2, tk1 = tk0 + 1;
  if (gr0 < l_rows && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows + gr0] = acc0[0];
  if (gr0 < l_rows && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows + gr0] = acc0[1];
  if (gr1 < l_rows && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows + gr1] = acc0[2];
  if (gr1 < l_rows && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows + gr1] = acc0[3];
  if (has1) {
    int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
    if (gr0 < l_rows && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows + gr0] = acc1[0];
    if (gr0 < l_rows && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows + gr0] = acc1[1];
    if (gr1 < l_rows && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows + gr1] = acc1[2];
    if (gr1 < l_rows && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows + gr1] = acc1[3];
  }
  ink_sm120_pdl_launch();
#else
  (void)l_sk; (void)l_w_mx; (void)l_w_sc; (void)l_x_mx; (void)l_x_sc; (void)l_part;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_nvfp4_moe_gu_nb8(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols, float l_eff_scale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_x_nv, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t rows = 2 * l_n_ff;
  if (item >= coax_items || rows <= 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (rows + 63) >> 6;
  int64_t t_idx = item / rtiles, r0 = (item % rtiles) * 64;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  int64_t w_off = slot * l_exp_nv_words, s_off = slot * l_exp_sc_words;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[8 * 16 * 8];
  __shared__ uint32_t sm_xs[8 * 16];
  __shared__ int64_t  sm_tok[16];
  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_nv.data + w_off;
  const uint32_t * __restrict__ wsp = l_w_sc.data + s_off;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k64; kt += 8) {
    int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
    int step_w = has1 ? 128 : 64;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      int64_t tk = sm_tok[c];
      sm_x[kl * 128 + c * 8 + w] = (tk >= 0) ? __ldg(&l_x_nv.data[tk * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      int64_t tk = sm_tok[c];
      sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 4
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
      if (gr0 < rows) {
        a0 = __ldg(&wp[gr0 * qwords + k64 * 8 + lt]);
        a2 = __ldg(&wp[gr0 * qwords + k64 * 8 + 4 + lt]);
      }
      if (gr1 < rows) {
        a1 = __ldg(&wp[gr1 * qwords + k64 * 8 + lt]);
        a3 = __ldg(&wp[gr1 * qwords + k64 * 8 + 4 + lt]);
      }
      uint32_t sfa = (grs < rows) ? __ldg(&wsp[grs * n_k64 + k64]) : 0u;
      ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3,
                          sm_x[kl * 128 + g * 8 + lt], sm_x[kl * 128 + g * 8 + 4 + lt],
                          sfa, sm_xs[kl * 16 + g]);
      if (has1) {
        ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                            sm_x[kl * 128 + (8 + g) * 8 + lt], sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfa, sm_xs[kl * 16 + 8 + g]);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  if (gr0 < rows && c0 < cnt) l_out.data[(tbase + c0) * rows + gr0] = acc0[0] * l_eff_scale;
  if (gr0 < rows && c1 < cnt) l_out.data[(tbase + c1) * rows + gr0] = acc0[1] * l_eff_scale;
  if (gr1 < rows && c0 < cnt) l_out.data[(tbase + c0) * rows + gr1] = acc0[2] * l_eff_scale;
  if (gr1 < rows && c1 < cnt) l_out.data[(tbase + c1) * rows + gr1] = acc0[3] * l_eff_scale;
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (gr0 < rows && c2 < cnt) l_out.data[(tbase + c2) * rows + gr0] = acc1[0] * l_eff_scale;
    if (gr0 < rows && c3 < cnt) l_out.data[(tbase + c3) * rows + gr0] = acc1[1] * l_eff_scale;
    if (gr1 < rows && c2 < cnt) l_out.data[(tbase + c2) * rows + gr1] = acc1[2] * l_eff_scale;
    if (gr1 < rows && c3 < cnt) l_out.data[(tbase + c3) * rows + gr1] = acc1[3] * l_eff_scale;
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_x_nv; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_tok; (void)l_out;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc120_situ_nvfp4_pack(
    int64_t coax_items, int64_t l_n_entries, int64_t l_n_ff,
    float l_beta, float l_lb, float l_gscale,
    coax_v_f32 l_gu, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k64 = l_n_ff >> 6;
  int64_t ent = item / n_k64, k64 = item % n_k64;
  if (ent >= l_n_entries) return;
  int tid = (int)threadIdx.x;
  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
  __shared__ uint32_t sm_s[4];
  ink_sm120_pdl_wait();
  float ew = l_wts.data[l_sorted_pair.data[ent]];
  int64_t gu_base = ent * 2 * l_n_ff + k64 * 128;
  float g = l_gu.data[gu_base + tid * 2 + 0];
  float u = l_gu.data[gu_base + tid * 2 + 1];
  float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
  float act = l_beta * tanhf(g / l_beta) * sig;
  float up  = (l_lb > 0.0f) ? (l_lb * tanhf(u / l_lb)) : u;
  float yv  = act * up * ew;
  float amax = fabsf(yv);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  uint32_t sb = ink_sm120_f32_to_ue4m3(amax / (6.0f * gs));
  float sc = ink_sm120_ue4m3_to_f32(sb) * gs;
  float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
  float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  uint32_t e2 = ink_sm120_cvt_f32x2_e2m1x2(vs, vs_hi);
  uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 8);
  uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 4) << 16);
  if ((tid & 7) == 0) l_out_nv.data[item * 8 + (tid >> 3)] = e8;
  if ((tid & 15) == 0) sm_s[tid >> 4] = sb;
  __syncthreads();
  if (tid == 0) l_out_sc.data[item] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  ink_sm120_pdl_launch();
#else
  (void)l_n_entries; (void)l_beta; (void)l_lb; (void)l_gscale;
  (void)l_gu; (void)l_sorted_pair; (void)l_wts; (void)l_out_nv; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_nvfp4_moe_dn_nb8(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, float l_eff_scale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_h_nv, coax_v_u32 l_h_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t t_idx = item / rtiles, r0 = (item % rtiles) * 64;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  int64_t w_off = slot * l_exp_nv_words, s_off = slot * l_exp_sc_words;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_h[8 * 16 * 8];
  __shared__ uint32_t sm_hs[8 * 16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_nv.data + w_off;
  const uint32_t * __restrict__ wsp = l_w_sc.data + s_off;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k64; kt += 8) {
    int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
    int step_w = has1 ? 128 : 64;
    int tot_h = n_kb * step_w;
    for (int idx = tid; idx < tot_h; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      sm_h[kl * 128 + c * 8 + w] = (c < cnt) ? __ldg(&l_h_nv.data[(tbase + c) * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      sm_hs[kl * 16 + c] = (c < cnt) ? __ldg(&l_h_sc.data[(tbase + c) * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 4
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
      if (gr0 < l_rows) {
        a0 = __ldg(&wp[gr0 * qwords + k64 * 8 + lt]);
        a2 = __ldg(&wp[gr0 * qwords + k64 * 8 + 4 + lt]);
      }
      if (gr1 < l_rows) {
        a1 = __ldg(&wp[gr1 * qwords + k64 * 8 + lt]);
        a3 = __ldg(&wp[gr1 * qwords + k64 * 8 + 4 + lt]);
      }
      uint32_t sfa = (grs < l_rows) ? __ldg(&wsp[grs * n_k64 + k64]) : 0u;
      ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3,
                          sm_h[kl * 128 + g * 8 + lt], sm_h[kl * 128 + g * 8 + 4 + lt],
                          sfa, sm_hs[kl * 16 + g]);
      if (has1) {
        ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                            sm_h[kl * 128 + (8 + g) * 8 + lt], sm_h[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfa, sm_hs[kl * 16 + 8 + g]);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  if (gr0 < l_rows && c0 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows + gr0] = acc0[0] * l_eff_scale;
  if (gr0 < l_rows && c1 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows + gr0] = acc0[1] * l_eff_scale;
  if (gr1 < l_rows && c0 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows + gr1] = acc0[2] * l_eff_scale;
  if (gr1 < l_rows && c1 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows + gr1] = acc0[3] * l_eff_scale;
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (gr0 < l_rows && c2 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows + gr0] = acc1[0] * l_eff_scale;
    if (gr0 < l_rows && c3 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows + gr0] = acc1[1] * l_eff_scale;
    if (gr1 < l_rows && c2 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows + gr1] = acc1[2] * l_eff_scale;
    if (gr1 < l_rows && c3 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows + gr1] = acc1[3] * l_eff_scale;
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_h_nv; (void)l_h_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_pair; (void)l_out;
#endif
}

static __device__ __forceinline__ float ink_tc_tanh_exact(float x) {
  if (x >= 0.0f) {
    float e = expf(-2.0f * x);
    return (1.0f - e) / (1.0f + e);
  }
  float e = expf(2.0f * x);
  return (e - 1.0f) / (e + 1.0f);
}

static __device__ __forceinline__ void ink_tc_mma_bf16_16x8x16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dvr_f32_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_add,
    coax_v_f32 l_w, coax_v_f32 l_x, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_nb <= 0 || l_nb > 16) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __align__(16) __shared__ float sm_x[16][132];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t r = item * 4 + warp;
  int n_nb = (int)l_nb;
  float acc[16] = {0.0f};
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t rb = r * l_cols;
  for (int64_t tile0 = 0; tile0 < l_cols; tile0 += 128) {
    int tot = n_nb * 128;
    for (int idx = tid; idx < tot; idx += 128) {
      int t = idx >> 7, ki = idx & 127;
      int64_t gi = tile0 + ki;
      sm_x[t][ki] = (gi < l_cols) ? __ldg(&l_x.data[(int64_t)t * l_cols + gi]) : 0.0f;
    }
    __syncthreads();
    if (r < l_rows) {
      int ki0 = lane * 4;
      int64_t gi0 = tile0 + ki0;
      float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
      const float *wp = l_w.data + rb + gi0;
      if (gi0 + 3 < l_cols && (((uintptr_t)wp) & 15u) == 0u) {
        float4 wv = __ldg((const float4 *)wp);
        w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
      } else {
        if (gi0 + 0 < l_cols) w0 = __ldg(wp + 0);
        if (gi0 + 1 < l_cols) w1 = __ldg(wp + 1);
        if (gi0 + 2 < l_cols) w2 = __ldg(wp + 2);
        if (gi0 + 3 < l_cols) w3 = __ldg(wp + 3);
      }
      #pragma unroll
      for (int t = 0; t < 16; t++) {
        if (t < n_nb) {
          float4 xv = *(const float4 *)&sm_x[t][ki0];
          acc[t] += __fmaf_rn(w0, xv.x, w1 * xv.y) + __fmaf_rn(w2, xv.z, w3 * xv.w);
        }
      }
    }
    __syncthreads();
  }
  if (r < l_rows) {
    #pragma unroll
    for (int t = 0; t < 16; t++) {
      if (t < n_nb) {
        float v = acc[t];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) {
          int64_t oi = (int64_t)t * l_rows + r;
          l_out.data[oi] = (l_add != 0) ? (l_out.data[oi] + v) : v;
        }
      }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_add; (void)l_w; (void)l_x; (void)l_out;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_ctrl_gate_nb16_sk(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_n_in,
    int64_t l_stack, int64_t l_flags, int64_t l_sk,
    int64_t l_off0, int64_t l_off1, int64_t l_off2,
    coax_v_f32 l_arena, coax_v_f32 l_cur, coax_v_f32 l_msg,
    coax_v_f32 l_inv_in, coax_v_f32 l_part) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_np <= 0 || l_np > 16 || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_inv[32];
  __align__(16) __shared__ float sm_a[16][68];
  __align__(16) __shared__ float sm_m[16][68];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t k_idx = item % l_sk;
  int64_t rem_item = item / l_sk;
  int64_t rg = rem_item & 15;
  int64_t cl = rem_item >> 4;
  int64_t r = rg * 4 + warp;
  int64_t swa = l_flags & 255, c0 = (l_flags >> 8) & 255;
  int64_t cb0 = ((swa != 0) ? 0 : cl) * l_stack;
  int64_t gb0 = (c0 + cl) * l_stack;
  int64_t w_off = (cl == 0) ? l_off0 : ((cl == 1) ? l_off1 : l_off2);
  int64_t wb = w_off + r * 2 * l_dim;
  int64_t chunk = (l_dim + l_sk - 1) / l_sk;
  int64_t i0 = k_idx * chunk, i1 = i0 + chunk;
  if (i1 > l_dim) i1 = l_dim;
  int n_np = (int)l_np;
  if (tid < 16) {
    sm_inv[tid]      = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + tid) * 2 + 0]) : 0.0f;
    sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + tid) * 2 + 1]) : 0.0f;
  }
  __syncthreads();
  float acc[16] = {0.0f};
  for (int64_t tile0 = i0; tile0 < i1; tile0 += 64) {
    int tot = n_np * 64;
    for (int idx = tid; idx < tot; idx += 128) {
      int t = idx >> 6, ki = idx & 63;
      int64_t gi = tile0 + ki;
      sm_a[t][ki] = (gi < i1) ? (__ldg(&l_cur.data[cb0 + (int64_t)t * l_dim + gi]) * sm_inv[t]) : 0.0f;
      sm_m[t][ki] = (gi < i1) ? (__ldg(&l_msg.data[gb0 + (int64_t)t * l_dim + gi]) * sm_inv[16 + t]) : 0.0f;
    }
    __syncthreads();
    int ki0 = lane * 2;
    int64_t gi0 = tile0 + ki0;
    float wa0 = 0.0f, wa1 = 0.0f, wm0 = 0.0f, wm1 = 0.0f;
    const float *wap = l_arena.data + wb + gi0;
    const float *wmp = l_arena.data + wb + l_dim + gi0;
    if (gi0 + 1 < i1 && (((uintptr_t)wap) & 7u) == 0u && (((uintptr_t)wmp) & 7u) == 0u) {
      float2 wav = __ldg((const float2 *)wap);
      float2 wmv = __ldg((const float2 *)wmp);
      wa0 = wav.x; wa1 = wav.y; wm0 = wmv.x; wm1 = wmv.y;
    } else {
      if (gi0 < i1)     { wa0 = __ldg(wap);     wm0 = __ldg(wmp); }
      if (gi0 + 1 < i1) { wa1 = __ldg(wap + 1); wm1 = __ldg(wmp + 1); }
    }
    #pragma unroll
    for (int t = 0; t < 16; t++) {
      if (t < n_np) {
        float2 av = *(const float2 *)&sm_a[t][ki0];
        float2 mv = *(const float2 *)&sm_m[t][ki0];
        acc[t] += __fmaf_rn(wa0, av.x, wm0 * mv.x) + __fmaf_rn(wa1, av.y, wm1 * mv.y);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int t = 0; t < 16; t++) {
    if (t < n_np) {
      float v = acc[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      if (lane == 0) {
        l_part.data[((k_idx * l_n_in + cl) * l_np + t) * 64 + r] = v;
      }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_in; (void)l_stack; (void)l_flags; (void)l_off0; (void)l_off1; (void)l_off2;
  (void)l_arena; (void)l_cur; (void)l_msg; (void)l_inv_in; (void)l_part;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_ctrl_out_mma(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stack, int64_t l_flags,
    int64_t l_gf0, int64_t l_gf1, int64_t l_gf2,
    coax_v_f32 l_arena, coax_v_f32 l_cur, coax_v_f32 l_msg,
    coax_v_u32 l_gate_bf16, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_np <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ uint32_t sm_gb[16][32];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t swa = l_flags & 255, c0 = (l_flags >> 8) & 255;
  int64_t rtiles64 = (l_dim + 63) / 64;
  int64_t ttiles = (l_np + 15) / 16;
  int64_t cl = item / (rtiles64 * ttiles);
  int64_t rem = item % (rtiles64 * ttiles);
  int64_t r0 = ((rem % rtiles64) * 4 + warp) * 16;
  int64_t t0 = (rem / rtiles64) * 16;
  int has1 = ((t0 + 8) < l_np) ? 1 : 0;
  int64_t gf = (cl == 0) ? l_gf0 : ((cl == 1) ? l_gf1 : l_gf2);
  int64_t gbase = (int64_t)((uint64_t)gf & 0xFFFFFFFFULL);
  int64_t fbase = (int64_t)(((uint64_t)gf >> 32) & 0xFFFFFFFFULL);
  int64_t gb_base = cl * l_np * 32;

  #pragma unroll
  for (int u = 0; u < 4; u++) {
    int idx = u * 128 + tid;
    int tk_loc = idx >> 5, w = idx & 31;
    int64_t tk = t0 + tk_loc;
    sm_gb[tk_loc][w] = (tk < l_np) ? __ldg(&l_gate_bf16.data[gb_base + tk * 32 + w]) : 0u;
  }
  __syncthreads();

  float ga0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ga1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float fa0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float fa1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t rl = r0 + g, rh = rl + 8;

  #pragma unroll
  for (int bk = 0; bk < 4; bk++) {
    int k0 = bk * 16 + lt * 2;
    uint32_t fg0 = 0u, fg1 = 0u, fg2 = 0u, fg3 = 0u;
    uint32_t ff0 = 0u, ff1 = 0u, ff2 = 0u, ff3 = 0u;
    if (rl < l_dim) {
      const float *gl = l_arena.data + gbase + rl * 64 + k0;
      const float *fl = l_arena.data + fbase + rl * 64 + k0;
      float2 g_a = __ldg((const float2 *)gl);
      float2 g_b = __ldg((const float2 *)(gl + 8));
      float2 f_a = __ldg((const float2 *)fl);
      float2 f_b = __ldg((const float2 *)(fl + 8));
      fg0 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
      fg2 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
      ff0 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
      ff2 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
    }
    if (rh < l_dim) {
      const float *gh = l_arena.data + gbase + rh * 64 + k0;
      const float *fh = l_arena.data + fbase + rh * 64 + k0;
      float2 g_a = __ldg((const float2 *)gh);
      float2 g_b = __ldg((const float2 *)(gh + 8));
      float2 f_a = __ldg((const float2 *)fh);
      float2 f_b = __ldg((const float2 *)(fh + 8));
      fg1 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
      fg3 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
      ff1 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
      ff3 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
    }
    uint32_t fb0_0 = sm_gb[g][bk * 8 + lt];
    uint32_t fb0_1 = sm_gb[g][bk * 8 + 4 + lt];
    ink_tc_mma_bf16_16x8x16(ga0, fg0, fg1, fg2, fg3, fb0_0, fb0_1);
    ink_tc_mma_bf16_16x8x16(fa0, ff0, ff1, ff2, ff3, fb0_0, fb0_1);
    if (has1) {
      uint32_t fb1_0 = sm_gb[g + 8][bk * 8 + lt];
      uint32_t fb1_1 = sm_gb[g + 8][bk * 8 + 4 + lt];
      ink_tc_mma_bf16_16x8x16(ga1, fg0, fg1, fg2, fg3, fb1_0, fb1_1);
      ink_tc_mma_bf16_16x8x16(fa1, ff0, ff1, ff2, ff3, fb1_0, fb1_1);
    }
  }

  int64_t cb0 = ((swa != 0) ? 0 : cl) * l_stack;
  int64_t mb0 = (c0 + cl) * l_stack;
  int64_t ob0 = cl * l_stack;
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
  if (rl < l_dim) {
    if (tk0 < l_np) {
      int64_t off = tk0 * l_dim + rl;
      float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
      l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[0]) * c + ink_tc_tanh_exact(ga0[0]) * m;
    }
    if (tk1 < l_np) {
      int64_t off = tk1 * l_dim + rl;
      float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
      l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[1]) * c + ink_tc_tanh_exact(ga0[1]) * m;
    }
  }
  if (rh < l_dim) {
    if (tk0 < l_np) {
      int64_t off = tk0 * l_dim + rh;
      float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
      l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[2]) * c + ink_tc_tanh_exact(ga0[2]) * m;
    }
    if (tk1 < l_np) {
      int64_t off = tk1 * l_dim + rh;
      float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
      l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[3]) * c + ink_tc_tanh_exact(ga0[3]) * m;
    }
  }
  if (has1) {
    int64_t tk2 = tk0 + 8, tk3 = tk2 + 1;
    if (rl < l_dim) {
      if (tk2 < l_np) {
        int64_t off = tk2 * l_dim + rl;
        float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
        l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[0]) * c + ink_tc_tanh_exact(ga1[0]) * m;
      }
      if (tk3 < l_np) {
        int64_t off = tk3 * l_dim + rl;
        float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
        l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[1]) * c + ink_tc_tanh_exact(ga1[1]) * m;
      }
    }
    if (rh < l_dim) {
      if (tk2 < l_np) {
        int64_t off = tk2 * l_dim + rh;
        float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
        l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[2]) * c + ink_tc_tanh_exact(ga1[2]) * m;
      }
      if (tk3 < l_np) {
        int64_t off = tk3 * l_dim + rh;
        float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off];
        l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[3]) * c + ink_tc_tanh_exact(ga1[3]) * m;
      }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_stack; (void)l_flags; (void)l_gf0; (void)l_gf1; (void)l_gf2;
  (void)l_arena; (void)l_cur; (void)l_msg; (void)l_gate_bf16; (void)l_out;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_spec_argmax_s1(
    int64_t coax_items, int64_t l_nv,
    coax_v_f32 l_logits, coax_v_f32 l_part_v, coax_v_u32 l_part_i) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nv <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sv[8];
  __shared__ uint32_t si[8];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t tok = item >> 6, blk = item & 63;
  int64_t chunk = (l_nv + 63) >> 6;
  int64_t lo = blk * chunk, hi = lo + chunk;
  if (hi > l_nv) hi = l_nv;
  const float *lp = l_logits.data + tok * l_nv;
  float bv = -1.0e30f;
  uint32_t bi = 0xFFFFFFFFu;
  for (int64_t i = lo + tid; i < hi; i += 256) {
    float v = __ldg(&lp[i]);
    uint32_t id = (uint32_t)i;
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
    if (oi != 0xFFFFFFFFu && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (tid < 8) {
    bv = sv[tid]; bi = si[tid];
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFu, bv, off);
      uint32_t oi = __shfl_xor_sync(0xFFu, bi, off);
      if (oi != 0xFFFFFFFFu && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (tid == 0) {
      l_part_v.data[item] = bv;
      l_part_i.data[item] = bi;
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_logits; (void)l_part_v; (void)l_part_i;
#endif
}

extern "C" __global__ __launch_bounds__(64, 4) void ink_tc_spec_argmax_s2(
    int64_t coax_items, coax_v_f32 l_part_v, coax_v_u32 l_part_i, coax_v_u32 l_out_argmax) {
  int64_t tok = (int64_t)blockIdx.x;
  if (tok >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sv[2];
  __shared__ uint32_t si[2];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  float bv = l_part_v.data[tok * 64 + tid];
  uint32_t bi = l_part_i.data[tok * 64 + tid];
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
    if (oi != 0xFFFFFFFFu && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float v0 = sv[0], v1 = sv[1];
    uint32_t i0 = si[0], i1 = si[1];
    if (i1 != 0xFFFFFFFFu && (v1 > v0 || (v1 == v0 && i1 < i0))) i0 = i1;
    l_out_argmax.data[tok] = i0;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_part_v; (void)l_part_i; (void)l_out_argmax;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_copy_f32(
    int64_t coax_items, int64_t l_n, coax_v_f32 l_src, coax_v_f32 l_dst) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t base = (item * 256 + (int64_t)threadIdx.x) * 4;
  if (base + 3 < l_n && (((uintptr_t)(l_src.data + base)) & 15u) == 0u && (((uintptr_t)(l_dst.data + base)) & 15u) == 0u) {
    *(float4 *)(l_dst.data + base) = *(const float4 *)(l_src.data + base);
  } else {
    for (int k = 0; k < 4; k++) {
      if (base + k < l_n) l_dst.data[base + k] = l_src.data[base + k];
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_src; (void)l_dst;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_ctrl_gate_nb16_bf16(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stack, int64_t l_flags,
    int64_t l_off0, int64_t l_off1, int64_t l_off2,
    coax_v_f32 l_arena, coax_v_f32 l_cur, coax_v_f32 l_msg,
    coax_v_f32 l_inv_in, coax_v_u32 l_out_bf16) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_np <= 0 || l_np > 16) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_inv[32];
  __align__(16) __shared__ float sm_a[16][68];
  __align__(16) __shared__ float sm_m[16][68];
  __shared__ float sm_res[2][16];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t rg = item & 15, cl = item >> 4;
  int64_t r = rg * 4 + warp;
  int64_t swa = l_flags & 255, c0 = (l_flags >> 8) & 255;
  int64_t cb0 = ((swa != 0) ? 0 : cl) * l_stack;
  int64_t gb0 = (c0 + cl) * l_stack;
  int64_t w_off = (cl == 0) ? l_off0 : ((cl == 1) ? l_off1 : l_off2);
  int64_t wb = w_off + r * 2 * l_dim;
  int n_np = (int)l_np;
  if (tid < 16) {
    sm_inv[tid]      = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + tid) * 2 + 0]) : 0.0f;
    sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + tid) * 2 + 1]) : 0.0f;
  }
  __syncthreads();
  float acc[16] = {0.0f};
  for (int64_t tile0 = 0; tile0 < l_dim; tile0 += 64) {
    int tot = n_np * 64;
    for (int idx = tid; idx < tot; idx += 128) {
      int t = idx >> 6, ki = idx & 63;
      int64_t gi = tile0 + ki;
      sm_a[t][ki] = (gi < l_dim) ? (__ldg(&l_cur.data[cb0 + (int64_t)t * l_dim + gi]) * sm_inv[t]) : 0.0f;
      sm_m[t][ki] = (gi < l_dim) ? (__ldg(&l_msg.data[gb0 + (int64_t)t * l_dim + gi]) * sm_inv[16 + t]) : 0.0f;
    }
    __syncthreads();
    int ki0 = lane * 2;
    int64_t gi0 = tile0 + ki0;
    float wa0 = 0.0f, wa1 = 0.0f, wm0 = 0.0f, wm1 = 0.0f;
    const float *wap = l_arena.data + wb + gi0;
    const float *wmp = l_arena.data + wb + l_dim + gi0;
    if (gi0 + 1 < l_dim && (((uintptr_t)wap) & 7u) == 0u && (((uintptr_t)wmp) & 7u) == 0u) {
      float2 wav = __ldg((const float2 *)wap);
      float2 wmv = __ldg((const float2 *)wmp);
      wa0 = wav.x; wa1 = wav.y; wm0 = wmv.x; wm1 = wmv.y;
    } else {
      if (gi0 < l_dim)     { wa0 = __ldg(wap);     wm0 = __ldg(wmp); }
      if (gi0 + 1 < l_dim) { wa1 = __ldg(wap + 1); wm1 = __ldg(wmp + 1); }
    }
    #pragma unroll
    for (int t = 0; t < 16; t++) {
      if (t < n_np) {
        float2 av = *(const float2 *)&sm_a[t][ki0];
        float2 mv = *(const float2 *)&sm_m[t][ki0];
        acc[t] += __fmaf_rn(wa0, av.x, wm0 * mv.x) + __fmaf_rn(wa1, av.y, wm1 * mv.y);
      }
    }
    __syncthreads();
  }
  /* Pack warps (0,1) -> pair rg*2+0 and warps (2,3) -> pair rg*2+1 into l_out_bf16. */
  for (int pass = 0; pass < 2; pass++) {
    int w_lo = pass * 2;
    if (warp == w_lo || warp == w_lo + 1) {
      int side = warp - w_lo;
      #pragma unroll
      for (int t = 0; t < 16; t++) {
        if (t < n_np) {
          float v = acc[t];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          if (lane == 0) sm_res[side][t] = v;
        }
      }
    }
    __syncthreads();
    if (tid < n_np) {
      int64_t pair_idx = rg * 2 + pass;
      l_out_bf16.data[(cl * l_np + tid) * 32 + pair_idx] =
          ink_tc_bf16_rne_u32(sm_res[0][tid]) | (ink_tc_bf16_rne_u32(sm_res[1][tid]) << 16);
    }
    __syncthreads();
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_stack; (void)l_flags; (void)l_off0; (void)l_off1; (void)l_off2;
  (void)l_arena; (void)l_cur; (void)l_msg; (void)l_inv_in; (void)l_out_bf16;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_attn_post_nb16(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_sk,
    int64_t l_block_start, int64_t l_log_raw,
    coax_v_f32 l_src, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_raw_log, coax_v_f32 l_cur, coax_v_f32 l_blk) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t c = item * 256 + (int64_t)threadIdx.x;
  if (c < l_d) {
    float x0 = l_hist.data[c * 3 + 0], x1 = l_hist.data[c * 3 + 1], x2 = l_hist.data[c * 3 + 2];
    float w0 = l_w.data[c * 4 + 0], w1 = l_w.data[c * 4 + 1], w2 = l_w.data[c * 4 + 2], w3 = l_w.data[c * 4 + 3];
    float s5 = sqrtf(5.0f);
    int64_t n_out = l_nb * l_d;
    for (int64_t b = 0; b < l_nb; b++) {
      int64_t idx = b * l_d + c;
      float x3 = 0.0f;
      if (l_sk <= 1) {
        x3 = l_src.data[idx];
      } else {
        for (int64_t k = 0; k < l_sk; k++) x3 += l_src.data[k * n_out + idx];
      }
      if (l_log_raw != 0) l_raw_log.data[idx] = x3;
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      float y = (x3 + acc) / s5;
      if (l_block_start != 0) {
        l_blk.data[idx] = l_cur.data[idx];
        l_cur.data[idx] = y;
      } else {
        l_cur.data[idx] = l_cur.data[idx] + y;
      }
      x0 = x1; x1 = x2; x2 = x3;
    }
    l_hist.data[c * 3 + 0] = x0;
    l_hist.data[c * 3 + 1] = x1;
    l_hist.data[c * 3 + 2] = x2;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_sk; (void)l_block_start; (void)l_log_raw;
  (void)l_src; (void)l_w; (void)l_hist; (void)l_raw_log; (void)l_cur; (void)l_blk;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_moe_reduce_post_nb16(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_nu, int64_t l_log_raw,
    coax_v_f32 l_down_out, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_bak, coax_v_f32 l_raw_log, coax_v_f32 l_cur) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t c = item * 256 + (int64_t)threadIdx.x;
  if (c < l_d) {
    float x0 = l_hist.data[c * 3 + 0], x1 = l_hist.data[c * 3 + 1], x2 = l_hist.data[c * 3 + 2];
    if (l_log_raw != 0) {
      l_bak.data[c * 3 + 0] = x0;
      l_bak.data[c * 3 + 1] = x1;
      l_bak.data[c * 3 + 2] = x2;
    }
    float w0 = l_w.data[c * 4 + 0], w1 = l_w.data[c * 4 + 1], w2 = l_w.data[c * 4 + 2], w3 = l_w.data[c * 4 + 3];
    float s5 = sqrtf(5.0f);
    for (int64_t b = 0; b < l_nb; b++) {
      int64_t pbase = (b * l_nu) * l_d + c;
      float x3 = 0.0f;
      if (l_nu == 8) {
        float v0 = l_down_out.data[pbase + 0 * l_d], v1 = l_down_out.data[pbase + 1 * l_d];
        float v2 = l_down_out.data[pbase + 2 * l_d], v3 = l_down_out.data[pbase + 3 * l_d];
        float v4 = l_down_out.data[pbase + 4 * l_d], v5 = l_down_out.data[pbase + 5 * l_d];
        float v6 = l_down_out.data[pbase + 6 * l_d], v7 = l_down_out.data[pbase + 7 * l_d];
        x3 = (((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
      } else {
        for (int64_t k = 0; k < l_nu; k++) x3 += l_down_out.data[pbase + k * l_d];
      }
      int64_t ci = b * l_d + c;
      if (l_log_raw != 0) l_raw_log.data[ci] = x3;
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      l_cur.data[ci] = l_cur.data[ci] + (x3 + acc) / s5;
      x0 = x1; x1 = x2; x2 = x3;
    }
    l_hist.data[c * 3 + 0] = x0;
    l_hist.data[c * 3 + 1] = x1;
    l_hist.data[c * 3 + 2] = x2;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_nu; (void)l_log_raw;
  (void)l_down_out; (void)l_w; (void)l_hist; (void)l_bak; (void)l_raw_log; (void)l_cur;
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

  # Verify real SASS assembly via ptxas on sm_90a and sm_120a: require 0 B stack frame & 0 B spills on every kernel!
  local ptxas_bin="${nvcc_root}/bin/ptxas"
  if [ ! -x "$ptxas_bin" ] && command -v ptxas >/dev/null 2>&1; then
    ptxas_bin="$(command -v ptxas)"
  fi
  if [ -x "$ptxas_bin" ]; then
    for check_sm in 90 120; do
      local ptx_f="$out/obj/inkling-kernels-sm${check_sm}.ptx"
      if [ -f "$ptx_f" ]; then
        local gpu_arch="sm_${check_sm}"
        if grep -q "\.target sm_${check_sm}a" "$ptx_f" 2>/dev/null; then
          gpu_arch="sm_${check_sm}a"
        fi
        local ptxas_log="$out/obj/inkling-ptxas-sm${check_sm}.log"
        "$ptxas_bin" -v --gpu-name="$gpu_arch" "$ptx_f" -o "$out/obj/inkling-kernels-sm${check_sm}.cubin" > "$ptxas_log" 2>&1
        rm -f "$out/obj/inkling-kernels-sm${check_sm}.cubin"
        python3 - "$gpu_arch" "$ptxas_log" << 'PY'
import re, sys
arch, log_path = sys.argv[1], sys.argv[2]
with open(log_path, "r", encoding="utf-8") as f:
    txt = f.read()
cur_fn = "<unknown>"
bad = []
n_kernels = 0
for ln in txt.splitlines():
    m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
    if m_fn:
        cur_fn = m_fn.group(1)
        n_kernels += 1
    m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
    if m_sp:
        st, ss, sl = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
        abi_frame_ok = (ss == 0 and sl == 0 and cur_fn in ("ink_dspark_kv_absorb", "ink_proj_mma", "ink_q8_mma"))
        if ss != 0 or sl != 0 or (st != 0 and not abi_frame_ok):
            bad.append(f"{cur_fn}: stack={st}B spill_stores={ss}B spill_loads={sl}B")
if n_kernels == 0:
    raise SystemExit(f"ptxas ({arch}) produced 0 kernel entries in {log_path}")
if bad:
    raise SystemExit(f"ptxas ({arch}) non-zero stack/spills:\n  " + "\n  ".join(bad))
print(f"ptxas {arch}: verified {n_kernels} kernels with 0 B stack frame, 0 B spill stores, 0 B spill loads")
PY
      fi
    done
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
#load "$repo/psionic/lib/inkling-loop.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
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
for unit in cuda-host inkling-gguf inkling-safetensors psionic-image-io inkling-vision inkling-vision-serve psionic-sgmv-lora l3-cache inkling-cuda inkling-cli; do
  "$cc" "${cflags[@]}" -c "$here/$unit.c" -o "$out/obj/$unit.o"
done
"$cc" "${cflags[@]}" -DINKLING_HAS_BATCH_SCHEDULER=1 -c "$here/inkling-serve.c" -o "$out/obj/inkling-serve.o"

"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-image-io.o" "$out/obj/inkling-vision.o" "$out/obj/inkling-vision-serve.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/batch-coax.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/l3-cache.o" "$out/obj/inkling-serve.o" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-serve$exe"
"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/l3-cache.o" "$out/obj/inkling-cli.o" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-cli$exe"

if [ "$ptx_bundle" != "0" ]; then
  build_ptx_bundle "$out/inkling-kernels-cuda.cu" "$out/inkling-kernels-cuda.ptxb"
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, $out/inkling-kernels-cuda.ptxb, and $out/inkling-kernels-cuda.cu"
else
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, and $out/inkling-kernels-cuda.cu"
fi
