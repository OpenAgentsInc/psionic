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
# Env:   PTX_ARCHES="75 80 86 89 90 100 103 120" (filtered to virtual arches supported by host nvcc)
#        CUBIN_ARCHES="75 80 86 89 90 100 103 120" (native ELF CUBIN slices assembled via ptxas for zero PTX JIT)
#        NVCC=/path/to/nvcc
#        LDFLAGS is passed to the link, for a toolchain whose libraries are not on its default path.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-}"
if [[ "$coax" != "skip" && -z "$coax" ]]; then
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
target="${TARGET:-linux}"
ptx_bundle="${PTX_BUNDLE:-0}"
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/inkling-kernels-cuda.cu" ]] || { echo "inkling-cuda-build.sh: COAX=skip requires pre-emitted $out/inkling-kernels-cuda.cu" >&2; exit 1; }
else
  [[ -x "$coax" ]] || { echo "inkling-cuda-build.sh: coax not found at ${coax:-$repo/coax/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
  if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
  if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
  coax_pkg=(--pkg "coax=$coax_lib")
  psionic_coax_emit "$out/inkling-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/inkling/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/inkling-kernels-cuda.cu"
fi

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

extern "C" __global__ __launch_bounds__(512, 2) void ink_tc_router_wb_dedup_128(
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
  __shared__ uint32_t sh_ids[256];
  __shared__ uint32_t sh_cnt4[4][128];
  __shared__ uint32_t sh_wact[4];
  __shared__ uint32_t sh_wcnt[4];
  const int tid  = (int)threadIdx.x;
  const int grp  = tid >> 7;   // 0..3 (4 parallel tokens)
  const int me   = tid & 127;  // 0..127 (1 thread per expert)
  const int nb   = (int)l_nb, nu = (int)l_n_used, ne = (int)l_n_exp;
  const int n    = nb * nu;
  if (nb <= 0 || nu <= 0 || n > 256 || ne > 128) return;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  for (int t0 = 0; t0 < nb; t0 += 4) {
    int t = t0 + grp;
    float p = 0.0f, sv = -1.0e30f;
    if (t < nb && me < ne) {
      float x = __ldg(&l_logits.data[(int64_t)t * ne + me]);
      p = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
      sv = (l_has_bias != 0) ? (p + __ldg(&l_bias.data[me])) : p;
    }
    sh_sel[grp][me] = sv;
    __syncthreads();
    int rk = 1000;
    if (t < nb && me < ne) {
      rk = 0;
      for (int e = 0; e < ne; e++) {
        float o = sh_sel[grp][e];
        if (o > sv || (o == sv && e < me)) rk++;
      }
    }
    sh_chosen[grp][me] = (t < nb && rk < nu) ? p : 0.0f;
    __syncthreads();
    if (me < 16) {
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; j++) s += sh_chosen[grp][me * 8 + j];
      sh_mid[grp][me] = s;
    }
    __syncthreads();
    if (t < nb && rk < nu) {
      float wsum = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) wsum += sh_mid[grp][j];
      if (wsum < 0.00006103515625f) wsum = 0.00006103515625f;
      int dst = t * nu + rk;
      sh_ids[dst] = (uint32_t)me;
      l_out_ids.data[dst] = (uint32_t)me;
      l_out_wts.data[dst] = p * (l_scale / wsum);
    }
    __syncthreads();
  }

  uint32_t c_part = 0u;
  if (me < ne) {
    uint32_t e = (uint32_t)me;
    for (int p = grp; p < n; p += 4) {
      if (sh_ids[p] == e) c_part++;
    }
  }
  sh_cnt4[grp][me] = c_part;
  __syncthreads();

  if (tid < 128) {
    const int warp = tid >> 5, lane = tid & 31;
    uint32_t c = (tid < ne) ? (sh_cnt4[0][tid] + sh_cnt4[1][tid] + sh_cnt4[2][tid] + sh_cnt4[3][tid]) : 0u;
    uint32_t ch_n = (c + 15u) >> 4;
    uint32_t wch = ch_n;
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wch, d);
      if (lane >= d) wch += up;
    }
    uint32_t wrank = wch - ch_n;
    uint32_t wc = c;
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, d);
      if (lane >= d) wc += up;
    }
    uint32_t wprefix = wc - c;
    if (lane == 31) {
      sh_wact[warp] = wch;
      sh_wcnt[warp] = wc;
    }
    sh_cnt4[0][tid] = wrank;
    sh_cnt4[1][tid] = wprefix;
    sh_cnt4[2][tid] = c;
    sh_cnt4[3][tid] = ch_n;
  }
  __syncthreads();

  const uint32_t nu_tot = sh_wact[0] + sh_wact[1] + sh_wact[2] + sh_wact[3];
  if (tid < 128) {
    const int warp = tid >> 5;
    const uint32_t c = sh_cnt4[2][tid];
    if (c > 0u) {
      uint32_t u_base = 0u, off_base = 0u;
      #pragma unroll
      for (int w = 0; w < 4; w++) {
        if (w < warp) { u_base += sh_wact[w]; off_base += sh_wcnt[w]; }
      }
      uint32_t u    = u_base + sh_cnt4[0][tid];
      uint32_t off  = off_base + sh_cnt4[1][tid];
      uint32_t ch_n = sh_cnt4[3][tid];
      for (uint32_t ch = 0u; ch < ch_n; ch++) {
        uint32_t rem_c = c - ch * 16u;
        l_out_slot.data[u + ch] = (uint32_t)tid;
        l_out_base.data[u + ch] = off + ch * 16u;
        l_out_cnt.data[u + ch]  = (rem_c > 16u) ? 16u : rem_c;
      }
      uint32_t pos = off, e = (uint32_t)tid, nu_k = (uint32_t)nu;
      for (int p = 0; p < n; p++) {
        if (sh_ids[p] == e) {
          l_out_tok.data[pos]  = (uint32_t)p / nu_k;
          l_out_pair.data[pos] = (uint32_t)p;
          pos++;
        }
      }
    }
  }
  if (tid < n && (uint32_t)tid >= nu_tot) {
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
    if (s >= n_states) break;
    float ss = 0.0f, dq = 0.0f;
    int64_t sb = (s < n_blocks) ? ((int64_t)s * st + bb) : bb;
    const float *src = (s < n_blocks) ? blocks_p : cur_p;
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t i = (int64_t)k * 256 + tid;
      float v = (i < d) ? src[sb + i] : 0.0f;
      ss += v * v;
      dq += v * qs[k];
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
      sc = __fmaf_rn(v, v, sc);
    }
  }
  pdq[tid] = sc;
  __syncthreads();
  if (tid < 16) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
    mss[tid] = s;
  }
  __syncthreads();
  if (tid == 0) {
    float tot_c = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) tot_c += mss[j];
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
        sm = __fmaf_rn(m, m, sm);
      }
    }
    pdq[tid] = sm;
    __syncthreads();
    if (tid < 16) {
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
      mss[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      float tot_m = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) tot_m += mss[j];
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
  if (item >= coax_items || l_rtiles_total <= 0 || l_tokens <= 0 || l_tokens > 32 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t per_t = l_rtiles_total * l_sk;
  int64_t t_tile = item / per_t;
  int64_t rem_it = item % per_t;
  uint32_t rt = (uint32_t)(rem_it % l_rtiles_total);
  int64_t k_idx = rem_it / l_rtiles_total;
  int64_t t0 = t_tile * 16;
  int64_t tn = l_tokens - t0;
  if (tn > 16) tn = 16;
  if (tn <= 0) return;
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
  int has1 = (tn > 8) ? 1 : 0;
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
      sm_x[kl * 512 + tk * 32 + w] = (tk < tn) ? __ldg(&l_x_mx.data[xmb + (t0 + tk) * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, tk = tid & 15;
      sm_xs[kl * 16 + tk] = (tk < tn) ? __ldg(&l_x_sc.data[xsb + (t0 + tk) * n_k128 + kt + kl]) : 0u;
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
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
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
  if (item >= coax_items || l_rows <= 0 || l_tokens <= 0 || l_tokens > 32 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t per_t = rtiles * l_sk;
  int64_t t_tile = item / per_t;
  int64_t rem_it = item % per_t;
  int64_t r0 = (rem_it % rtiles) * 64, k_idx = rem_it / rtiles;
  int64_t t0 = t_tile * 16;
  int64_t tn = l_tokens - t0;
  if (tn > 16) tn = 16;
  if (tn <= 0) return;
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t chunk = (n_k128 + l_sk - 1) / l_sk;
  int64_t k0 = k_idx * chunk, k1 = k0 + chunk;
  if (k1 > n_k128) k1 = n_k128;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[3 * 16 * 32];
  __shared__ uint32_t sm_xs[3 * 16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (tn > 8) ? 1 : 0;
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
      sm_x[kl * 512 + tk * 32 + w] = (tk < tn) ? __ldg(&l_x_mx.data[(t0 + tk) * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, tk = tid & 15;
      sm_xs[kl * 16 + tk] = (tk < tn) ? __ldg(&l_x_sc.data[(t0 + tk) * n_k128 + kt + kl]) : 0u;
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
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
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

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dvr_f32_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_add,
    coax_v_f32 l_w, coax_v_f32 l_x, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_nb <= 0 || l_nb > 256) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_red[8][16];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t t_tile = item / l_rows;
  int64_t r = item % l_rows;
  int64_t t0 = t_tile * 16;
  int n_nb = (int)((l_nb - t0 > 16) ? 16 : (l_nb - t0));
  if (n_nb <= 0) return;
  float acc[16] = {0.0f};
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  const float *wp_row = l_w.data + r * l_cols;
  int aligned4 = (((l_cols & 3) == 0) && ((((uintptr_t)wp_row) & 15u) == 0u) && ((((uintptr_t)l_x.data) & 15u) == 0u)) ? 1 : 0;
  for (int64_t gi0 = (int64_t)tid * 4; gi0 < l_cols; gi0 += 1024) {
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (aligned4 && gi0 + 3 < l_cols) {
      float4 wv = __ldg((const float4 *)(wp_row + gi0));
      w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
      #pragma unroll
      for (int t = 0; t < 16; t++) {
        if (t < n_nb) {
          float4 xv = __ldg((const float4 *)(l_x.data + (t0 + (int64_t)t) * l_cols + gi0));
          acc[t] += __fmaf_rn(w0, xv.x, w1 * xv.y) + __fmaf_rn(w2, xv.z, w3 * xv.w);
        }
      }
    } else {
      if (gi0 + 0 < l_cols) w0 = __ldg(wp_row + gi0 + 0);
      if (gi0 + 1 < l_cols) w1 = __ldg(wp_row + gi0 + 1);
      if (gi0 + 2 < l_cols) w2 = __ldg(wp_row + gi0 + 2);
      if (gi0 + 3 < l_cols) w3 = __ldg(wp_row + gi0 + 3);
      #pragma unroll
      for (int t = 0; t < 16; t++) {
        if (t < n_nb) {
          const float *xp = l_x.data + (t0 + (int64_t)t) * l_cols + gi0;
          float s = 0.0f;
          if (gi0 + 0 < l_cols) s = __fmaf_rn(w0, __ldg(xp + 0), s);
          if (gi0 + 1 < l_cols) s = __fmaf_rn(w1, __ldg(xp + 1), s);
          if (gi0 + 2 < l_cols) s = __fmaf_rn(w2, __ldg(xp + 2), s);
          if (gi0 + 3 < l_cols) s = __fmaf_rn(w3, __ldg(xp + 3), s);
          acc[t] += s;
        }
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 16; t++) {
    if (t < n_nb) {
      float v = acc[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      if (lane == 0) sm_red[warp][t] = v;
    }
  }
  __syncthreads();
  if (tid < n_nb) {
    float v = ((sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid])) +
              ((sm_red[4][tid] + sm_red[5][tid]) + (sm_red[6][tid] + sm_red[7][tid]));
    int64_t oi = (t0 + (int64_t)tid) * l_rows + r;
    l_out.data[oi] = (l_add != 0) ? (l_out.data[oi] + v) : v;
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
  if (item >= coax_items || l_dim <= 0 || l_np <= 0 || l_np > 256 || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_inv[32];
  __align__(16) __shared__ float sm_a[16][68];
  __align__(16) __shared__ float sm_m[16][68];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t per_t = l_n_in * 16 * l_sk;
  int64_t t_tile = item / per_t;
  int64_t it_loc = item % per_t;
  int64_t t0 = t_tile * 16;
  int64_t k_idx = it_loc % l_sk;
  int64_t rem_item = it_loc / l_sk;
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
  int n_np = (int)((l_np - t0 > 16) ? 16 : (l_np - t0));
  if (n_np <= 0) return;
  if (tid < 16) {
    sm_inv[tid]      = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + t0 + tid) * 2 + 0]) : 0.0f;
    sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + t0 + tid) * 2 + 1]) : 0.0f;
  }
  __syncthreads();
  float acc[16] = {0.0f};
  for (int64_t tile0 = i0; tile0 < i1; tile0 += 64) {
    int tot = n_np * 64;
    for (int idx = tid; idx < tot; idx += 128) {
      int t = idx >> 6, ki = idx & 63;
      int64_t gi = tile0 + ki;
      sm_a[t][ki] = (gi < i1) ? (__ldg(&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi]) * sm_inv[t]) : 0.0f;
      sm_m[t][ki] = (gi < i1) ? (__ldg(&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi]) * sm_inv[16 + t]) : 0.0f;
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
        l_part.data[((k_idx * l_n_in + cl) * l_np + t0 + t) * 64 + r] = v;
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

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_attn_post_nb16(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_sk,
    int64_t l_block_start, int64_t l_log_raw,
    coax_v_f32 l_src, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_raw_log, coax_v_f32 l_cur, coax_v_f32 l_blk,
    coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int do_log = (int)(l_log_raw & 1);
  int tree_on = (int)((l_log_raw >> 1) & 1);
  int64_t c = item * 64 + (int64_t)threadIdx.x;
  if (c < l_d) {
    float h0 = l_hist.data[c * 3 + 0], h1 = l_hist.data[c * 3 + 1], h2 = l_hist.data[c * 3 + 2];
    float x0 = h0, x1 = h1, x2 = h2;
    float w0 = l_w.data[c * 4 + 0], w1 = l_w.data[c * 4 + 1], w2 = l_w.data[c * 4 + 2], w3 = l_w.data[c * 4 + 3];
    float s5 = sqrtf(5.0f);
    int64_t n_out = l_nb * l_d;
    const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
    const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
    const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
    for (int64_t b = 0; b < l_nb; b++) {
      int64_t idx = b * l_d + c;
      float x3 = 0.0f;
      if (l_sk <= 1) {
        x3 = l_src.data[idx];
      } else {
        for (int64_t k = 0; k < l_sk; k++) x3 += l_src.data[k * n_out + idx];
      }
      if (do_log != 0) l_raw_log.data[idx] = x3;
      if (tree_on != 0) {
        int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
        x2 = (a1 >= 0) ? l_raw_log.data[(int64_t)a1 * l_d + c] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
        x1 = (a2 >= 0) ? l_raw_log.data[(int64_t)a2 * l_d + c] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
        x0 = (a3 >= 0) ? l_raw_log.data[(int64_t)a3 * l_d + c] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      }
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      float y = (x3 + acc) / s5;
      if (l_block_start != 0) {
        l_blk.data[idx] = l_cur.data[idx];
        l_cur.data[idx] = y;
      } else {
        l_cur.data[idx] = l_cur.data[idx] + y;
      }
      if (tree_on == 0) { x0 = x1; x1 = x2; x2 = x3; }
    }
    if (tree_on == 0) {
      l_hist.data[c * 3 + 0] = x0;
      l_hist.data[c * 3 + 1] = x1;
      l_hist.data[c * 3 + 2] = x2;
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_sk; (void)l_block_start; (void)l_log_raw;
  (void)l_src; (void)l_w; (void)l_hist; (void)l_raw_log; (void)l_cur; (void)l_blk; (void)l_tree;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_moe_reduce_post_nb16(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_nu, int64_t l_log_raw,
    coax_v_f32 l_down_out, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_bak, coax_v_f32 l_raw_log, coax_v_f32 l_cur,
    coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int do_log = (int)(l_log_raw & 1);
  int tree_on = (int)((l_log_raw >> 1) & 1);
  int64_t c = item * 64 + (int64_t)threadIdx.x;
  if (c < l_d) {
    float h0 = l_hist.data[c * 3 + 0], h1 = l_hist.data[c * 3 + 1], h2 = l_hist.data[c * 3 + 2];
    float x0 = h0, x1 = h1, x2 = h2;
    if (do_log != 0) {
      l_bak.data[c * 3 + 0] = h0;
      l_bak.data[c * 3 + 1] = h1;
      l_bak.data[c * 3 + 2] = h2;
    }
    float w0 = l_w.data[c * 4 + 0], w1 = l_w.data[c * 4 + 1], w2 = l_w.data[c * 4 + 2], w3 = l_w.data[c * 4 + 3];
    float s5 = sqrtf(5.0f);
    const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
    const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
    const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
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
      if (do_log != 0) l_raw_log.data[ci] = x3;
      if (tree_on != 0) {
        int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
        x2 = (a1 >= 0) ? l_raw_log.data[(int64_t)a1 * l_d + c] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
        x1 = (a2 >= 0) ? l_raw_log.data[(int64_t)a2 * l_d + c] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
        x0 = (a3 >= 0) ? l_raw_log.data[(int64_t)a3 * l_d + c] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      }
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      l_cur.data[ci] = l_cur.data[ci] + (x3 + acc) / s5;
      if (tree_on == 0) { x0 = x1; x1 = x2; x2 = x3; }
    }
    if (tree_on == 0) {
      l_hist.data[c * 3 + 0] = x0;
      l_hist.data[c * 3 + 1] = x1;
      l_hist.data[c * 3 + 2] = x2;
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_nu; (void)l_log_raw;
  (void)l_down_out; (void)l_w; (void)l_hist; (void)l_bak; (void)l_raw_log; (void)l_cur; (void)l_tree;
#endif
}

// ============================================================================
// RC-10 Box-2 (psionic#1253): Blackwell sm_120a Node-Collapsed Cooperative
// Persistent Loop Megagraph (<= 3 kernels / effective layer, 0 B spills) &
// Single-Launch GPU-Resident DSpark Autoregressive Markov Chain
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ float ink_tc_f16_to_f32(uint16_t h) {
  float r;
  asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ uint32_t ink_coop_bar_init(const uint32_t *bar) {
  uint32_t gen = 0u;
  if (threadIdx.x == 0) {
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n" : "=r"(gen) : "l"(&bar[1]) : "memory");
  }
  return gen;
}

static __device__ __forceinline__ void ink_coop_grid_sync(uint32_t *bar, uint32_t grid_n, uint32_t &gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t next_g = gen + 1u;
    uint32_t arrived = 0u;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;\n"
                 : "=r"(arrived) : "l"(&bar[0]) : "memory");
    if (arrived + 1u == grid_n) {
      asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(&bar[0]) : "memory");
      asm volatile("st.global.release.gpu.u32 [%0], %1;\n"
                   :: "l"(&bar[1]), "r"(next_g) : "memory");
    } else {
      uint32_t cur = 0u;
      do {
        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n"
                     : "=r"(cur) : "l"(&bar[1]) : "memory");
        if (cur != next_g) asm volatile("nanosleep.u32 32;\n" ::: "memory");
      } while (cur != next_g);
    }
    gen = next_g;
  }
  __syncthreads();
}

static __device__ __forceinline__ void ink_tc_mix_128_impl(
    int tid, int warp, int lane, int64_t d, int64_t n_blocks, int64_t st, int64_t bb, int64_t qbase,
    const float *blocks_p, const float *cur_p, const float *query_p,
    float *sh_out, float sm_ss[4][16], float sm_dq[4][16], float invs[16], float scores[16], float coef[16]) {
  int64_t n_states = n_blocks + 1;
  for (int s = 0; s < n_states; s++) {
    int64_t sb = (s < n_blocks) ? ((int64_t)s * st + bb) : bb;
    const float *src = (s < n_blocks) ? blocks_p : cur_p;
    float ss = 0.0f, dq = 0.0f;
    for (int64_t i = tid; i < d; i += 128) {
      float v = __ldg(&src[sb + i]);
      float q = __ldg(&query_p[qbase + i]);
      ss = __fmaf_rn(v, v, ss);
      dq = __fmaf_rn(v, q, dq);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
      dq += __shfl_xor_sync(0xFFFFFFFFu, dq, off);
    }
    if (lane == 0) {
      sm_ss[warp][s] = ss;
      sm_dq[warp][s] = dq;
    }
  }
  __syncthreads();
  if (tid < n_states) {
    float ss = (sm_ss[0][tid] + sm_ss[1][tid]) + (sm_ss[2][tid] + sm_ss[3][tid]);
    float dq = (sm_dq[0][tid] + sm_dq[1][tid]) + (sm_dq[2][tid] + sm_dq[3][tid]);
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
  for (int64_t i = tid; i < d; i += 128) sh_out[i] = 0.0f;
  for (int s = 0; s < n_states; s++) {
    int64_t sb = (s < n_blocks) ? ((int64_t)s * st + bb) : bb;
    const float *src = (s < n_blocks) ? blocks_p : cur_p;
    float c = coef[s];
    for (int64_t i = tid; i < d; i += 128) {
      sh_out[i] = __fmaf_rn(c, __ldg(&src[sb + i]), sh_out[i]);
    }
  }
  __syncthreads();
}

static __device__ __forceinline__ float ink_tc_reduce_sum_128(float v, int warp, int lane, float sm4[4]) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  if (lane == 0) sm4[warp] = v;
  __syncthreads();
  return (sm4[0] + sm4[1]) + (sm4[2] + sm4[3]);
}
#endif

// Fused pass-boundary copy: collapses 4 K_COPY launches (blocks->bank_blk, cur->bank_out,
// prelude->cur, prelude_blk->blocks) into 1 launch! Safe because src_off = prelude_n_blocks + 1.
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_pass_boundary_copy(
    int64_t coax_items, int64_t l_nd, int64_t l_bank_n, int64_t l_pre_n, int64_t l_src_off_elems,
    coax_v_f32 l_blocks, coax_v_f32 l_bank_blk,
    coax_v_f32 l_cur, coax_v_f32 l_bank_out,
    coax_v_f32 l_prelude, coax_v_f32 l_prelude_blk) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t i = item * 256 + (int64_t)threadIdx.x;
  if (i < l_nd) {
    float c = l_cur.data[i];
    l_bank_out.data[i] = c;
    l_cur.data[i] = l_prelude.data[i];
  }
  if (i < l_bank_n) {
    l_bank_blk.data[i] = l_blocks.data[l_src_off_elems + i];
  }
  if (i < l_pre_n) {
    l_blocks.data[i] = l_prelude_blk.data[i];
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_nd; (void)l_bank_n; (void)l_pre_n; (void)l_src_off_elems;
  (void)l_blocks; (void)l_bank_blk; (void)l_cur; (void)l_bank_out; (void)l_prelude; (void)l_prelude_blk;
#endif
}

// Fused softcap + spec argmax stage 1: eliminates K_SOFTCAP launch & 12.8 MB DRAM roundtrip!
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_softcap_spec_argmax_s1(
    int64_t coax_items, int64_t l_nv, float l_cap,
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
  float *lp = l_logits.data + tok * l_nv;
  float bv = -1.0e30f;
  uint32_t bi = 0xFFFFFFFFu;
  int do_cap = (l_cap > 0.0f) ? 1 : 0;
  float inv_cap = do_cap ? (1.0f / l_cap) : 0.0f;
  for (int64_t i = lo + tid; i < hi; i += 256) {
    float v = lp[i];
    if (do_cap) {
      v = l_cap * ink_tc_tanh_exact(v * inv_cap);
      lp[i] = v;
    }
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
  (void)l_cap; (void)l_logits; (void)l_part_v; (void)l_part_i;
#endif
}

// Launch 1 of 3 per effective layer (sm_120a cooperative persistent):
//   [pass>0: messages_mix + attn_mix + ctrl_inv -> ctrl_gate_bf16 -> ctrl_out_mma -> rmsn_mxfp8]
//   [pass=0: mix_rmsn_mxfp8 (or rmsn_mxfp8 on L0)]
//   -> mxfp8_proj_nb8_sk(sk=1) -> kv_nb (K+V shortconv + clip + norm + KV cache + spec_raw_log)
extern "C" __global__ __launch_bounds__(128, 2) void ink_tc120_coop_attn_qkv_nb16(
    int64_t coax_items,
    int64_t l_dim, int64_t l_np, int64_t l_stack,
    int64_t l_n_blocks, int64_t l_bank_n_blocks, int64_t l_has_msg,
    int64_t l_n_kv, int64_t l_pos_arg, int64_t l_kv_cap, int64_t l_kv_flags,
    float l_rms_eps, float l_qk_clip,
    coax_v_u32 l_ldesc, coax_v_u32 l_pdesc,
    coax_v_f32 l_arena, coax_v_u32 l_w_words,
    coax_v_f32 l_blocks, coax_v_f32 l_cur,
    coax_v_f32 l_bank_blk, coax_v_f32 l_bank_out,
    coax_v_f32 l_messages, coax_v_f32 l_inp3, coax_v_f32 l_inp3b,
    coax_v_f32 l_ctrl_inv, coax_v_u32 l_ctrl_gate_bf16,
    coax_v_u32 l_x_mx, coax_v_u32 l_x_sc,
    coax_v_f32 l_proj,
    coax_v_f32 l_k_raw, coax_v_f32 l_v_raw, coax_v_f32 l_kdyn, coax_v_f32 l_vdyn,
    coax_v_f32 l_conv_k, coax_v_f32 l_conv_v, coax_v_f32 l_raw_log,
    coax_v_u16 l_kv_k, coax_v_u16 l_kv_v,
    coax_v_u32 l_dev_pos, coax_v_u32 l_bar) {
#if INK_SM120A_ENABLED
  int64_t cta = (int64_t)blockIdx.x;
  int64_t grid_n = coax_items;
  if (cta >= grid_n || l_dim <= 0 || l_dim > 2304 || (l_dim & 127) != 0 || l_np <= 0 || l_np > 16) return;
  __shared__ union {
    struct {
      float sh_out[2304];
      float sm_ss[4][16];
      float sm_dq[4][16];
      float invs[16];
      float scores[16];
      float coef[16];
      float sm4[4];
      uint32_t sm_s[72];
    } mix;
    struct {
      float sm_inv[32];
      float sm_a[16][68];
      float sm_m[16][68];
      float sm_res[2][16];
    } cg;
    struct {
      uint32_t sm_gb[16][32];
    } co;
    struct {
      uint32_t sm_x[3 * 16 * 32];
      uint32_t sm_xs[3 * 16];
    } proj;
    struct {
      float sm4[4];
    } kv;
  } sm;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t gen = ink_coop_bar_init(l_bar.data);
  uint32_t flg = __ldg(&l_ldesc.data[25]);
  int is_swa = (int)(flg & 1u);
  int has_res_q = (int)((flg >> 5) & 1u);
  int64_t nq = is_swa ? 1 : 3;
  int64_t w_nq = (int64_t)__ldg(&l_ldesc.data[1]);
  int64_t w_nk = (int64_t)__ldg(&l_ldesc.data[2]);
  int64_t w_nv = (int64_t)__ldg(&l_ldesc.data[3]);
  int64_t n_k128 = l_dim >> 7;

  if (l_has_msg != 0) {
    // Phase 1a: Concurrent messages[0..3] mix + attn inp3 mix + ctrl_inv computation!
    int64_t q_msg = (int64_t)__ldg(&l_ldesc.data[4]);
    int64_t q_att = (int64_t)__ldg(&l_ldesc.data[0]);
    int64_t tot_1a = (4 + nq) * l_np;
    for (int64_t it = cta; it < tot_1a; it += grid_n) {
      if (it < 4 * l_np) {
        int64_t c = it / l_np, tok = it % l_np;
        int64_t bb = tok * l_dim;
        ink_tc_mix_128_impl(tid, warp, lane, l_dim, l_bank_n_blocks, l_stack, bb, c * l_dim,
                            l_bank_blk.data, l_bank_out.data, l_arena.data + q_msg,
                            sm.mix.sh_out, sm.mix.sm_ss, sm.mix.sm_dq, sm.mix.invs, sm.mix.scores, sm.mix.coef);
        int64_t ob = c * l_stack + bb;
        float sm_v = 0.0f;
        for (int64_t i = tid; i < l_dim; i += 128) {
          float v = sm.mix.sh_out[i];
          l_messages.data[ob + i] = v;
          sm_v = __fmaf_rn(v, v, sm_v);
        }
        if (c < 3) {
          float tot_m = ink_tc_reduce_sum_128(sm_v, warp, lane, sm.mix.sm4);
          if (tid == 0) l_ctrl_inv.data[(c * l_np + tok) * 2 + 1] = 1.0f / sqrtf(tot_m / (float)l_dim + 0.000001f);
        }
        __syncthreads();
      } else {
        int64_t rem = it - 4 * l_np;
        int64_t qi = rem / l_np, tok = rem % l_np;
        int64_t bb = tok * l_dim;
        ink_tc_mix_128_impl(tid, warp, lane, l_dim, l_n_blocks, l_stack, bb, qi * l_dim,
                            l_blocks.data, l_cur.data, l_arena.data + q_att,
                            sm.mix.sh_out, sm.mix.sm_ss, sm.mix.sm_dq, sm.mix.invs, sm.mix.scores, sm.mix.coef);
        int64_t ob = qi * l_stack + bb;
        float sc_v = 0.0f;
        for (int64_t i = tid; i < l_dim; i += 128) {
          float v = sm.mix.sh_out[i];
          l_inp3.data[ob + i] = v;
          sc_v = __fmaf_rn(v, v, sc_v);
        }
        float tot_c = ink_tc_reduce_sum_128(sc_v, warp, lane, sm.mix.sm4);
        if (tid == 0) {
          float inv_c = 1.0f / sqrtf(tot_c / (float)l_dim + 0.000001f);
          if (nq == 3) {
            l_ctrl_inv.data[(qi * l_np + tok) * 2 + 0] = inv_c;
          } else {
            l_ctrl_inv.data[(0 * l_np + tok) * 2 + 0] = inv_c;
            l_ctrl_inv.data[(1 * l_np + tok) * 2 + 0] = inv_c;
            l_ctrl_inv.data[(2 * l_np + tok) * 2 + 0] = inv_c;
          }
        }
        __syncthreads();
      }
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

    // Phase 1b: Control gate down-projection D[64, 2*d] -> bf16 (3 * 16 = 48 items)
    {
      int64_t d0 = (int64_t)__ldg(&l_ldesc.data[5]);
      int64_t d1 = (int64_t)__ldg(&l_ldesc.data[6]);
      int64_t d2 = (int64_t)__ldg(&l_ldesc.data[7]);
      int n_np = (int)l_np;
      for (int64_t it = cta; it < 48; it += grid_n) {
        int64_t rg = it & 15, cl = it >> 4;
        int64_t r = rg * 4 + warp;
        int64_t cb0 = (is_swa ? 0 : cl) * l_stack;
        int64_t gb0 = cl * l_stack;
        int64_t w_off = (cl == 0) ? d0 : ((cl == 1) ? d1 : d2);
        int64_t wb = w_off + r * 2 * l_dim;
        if (tid < 16) {
          sm.cg.sm_inv[tid]      = (tid < n_np) ? __ldg(&l_ctrl_inv.data[(cl * l_np + tid) * 2 + 0]) : 0.0f;
          sm.cg.sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_ctrl_inv.data[(cl * l_np + tid) * 2 + 1]) : 0.0f;
        }
        __syncthreads();
        float acc[16];
        #pragma unroll
        for (int t = 0; t < 16; t++) acc[t] = 0.0f;
        for (int64_t tile0 = 0; tile0 < l_dim; tile0 += 64) {
          int tot = n_np * 64;
          for (int idx = tid; idx < tot; idx += 128) {
            int t = idx >> 6, ki = idx & 63;
            int64_t gi = tile0 + ki;
            sm.cg.sm_a[t][ki] = (gi < l_dim) ? (__ldg(&l_inp3.data[cb0 + (int64_t)t * l_dim + gi]) * sm.cg.sm_inv[t]) : 0.0f;
            sm.cg.sm_m[t][ki] = (gi < l_dim) ? (__ldg(&l_messages.data[gb0 + (int64_t)t * l_dim + gi]) * sm.cg.sm_inv[16 + t]) : 0.0f;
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
              float2 av = *(const float2 *)&sm.cg.sm_a[t][ki0];
              float2 mv = *(const float2 *)&sm.cg.sm_m[t][ki0];
              acc[t] += __fmaf_rn(wa0, av.x, wm0 * mv.x) + __fmaf_rn(wa1, av.y, wm1 * mv.y);
            }
          }
          __syncthreads();
        }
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
                if (lane == 0) sm.cg.sm_res[side][t] = v;
              }
            }
          }
          __syncthreads();
          if (tid < n_np) {
            int64_t pair_idx = rg * 2 + pass;
            l_ctrl_gate_bf16.data[(cl * l_np + tid) * 32 + pair_idx] =
                ink_tc_bf16_rne_u32(sm.cg.sm_res[0][tid]) | (ink_tc_bf16_rne_u32(sm.cg.sm_res[1][tid]) << 16);
          }
          __syncthreads();
        }
      }
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

    // Phase 1c: Control out MMA (3 * rtiles64 = 108 items -> l_inp3b)
    {
      int64_t rtiles64 = (l_dim + 63) >> 6;
      int64_t tot_co = 3 * rtiles64;
      int g = lane >> 2, lt = lane & 3;
      int has1 = (l_np > 8) ? 1 : 0;
      for (int64_t it = cta; it < tot_co; it += grid_n) {
        int64_t rt = it % rtiles64, cl = it / rtiles64;
        int64_t r0 = rt * 64;
        int64_t gbase = (int64_t)__ldg(&l_ldesc.data[9 + cl]);
        int64_t fbase = (int64_t)__ldg(&l_ldesc.data[13 + cl]);
        for (int idx = tid; idx < (int)l_np * 32; idx += 128) {
          int tk = idx >> 5, kw = idx & 31;
          sm.co.sm_gb[tk][kw] = __ldg(&l_ctrl_gate_bf16.data[(cl * l_np + tk) * 32 + kw]);
        }
        for (int idx = tid + (int)l_np * 32; idx < 16 * 32; idx += 128) {
          sm.co.sm_gb[idx >> 5][idx & 31] = 0u;
        }
        __syncthreads();
        int64_t rl = r0 + warp * 16 + g, rh = rl + 8;
        float ga0[4] = {0,0,0,0}, fa0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0}, fa1[4] = {0,0,0,0};
        for (int bk = 0; bk < 4; bk++) {
          int64_t k0 = bk * 16 + lt * 2;
          uint32_t fg0 = 0u, fg1 = 0u, fg2 = 0u, fg3 = 0u;
          uint32_t ff0 = 0u, ff1 = 0u, ff2 = 0u, ff3 = 0u;
          if (rl < l_dim) {
            const float *gl = l_arena.data + gbase + rl * 64 + k0;
            const float *fl = l_arena.data + fbase + rl * 64 + k0;
            float2 g_a = __ldg((const float2 *)gl), g_b = __ldg((const float2 *)(gl + 8));
            float2 f_a = __ldg((const float2 *)fl), f_b = __ldg((const float2 *)(fl + 8));
            fg0 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
            fg2 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
            ff0 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
            ff2 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
          }
          if (rh < l_dim) {
            const float *gh = l_arena.data + gbase + rh * 64 + k0;
            const float *fh = l_arena.data + fbase + rh * 64 + k0;
            float2 g_a = __ldg((const float2 *)gh), g_b = __ldg((const float2 *)(gh + 8));
            float2 f_a = __ldg((const float2 *)fh), f_b = __ldg((const float2 *)(fh + 8));
            fg1 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
            fg3 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
            ff1 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
            ff3 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
          }
          uint32_t fb0_0 = sm.co.sm_gb[g][bk * 8 + lt], fb0_1 = sm.co.sm_gb[g][bk * 8 + 4 + lt];
          ink_tc_mma_bf16_16x8x16(ga0, fg0, fg1, fg2, fg3, fb0_0, fb0_1);
          ink_tc_mma_bf16_16x8x16(fa0, ff0, ff1, ff2, ff3, fb0_0, fb0_1);
          if (has1) {
            uint32_t fb1_0 = sm.co.sm_gb[g + 8][bk * 8 + lt], fb1_1 = sm.co.sm_gb[g + 8][bk * 8 + 4 + lt];
            ink_tc_mma_bf16_16x8x16(ga1, fg0, fg1, fg2, fg3, fb1_0, fb1_1);
            ink_tc_mma_bf16_16x8x16(fa1, ff0, ff1, ff2, ff3, fb1_0, fb1_1);
          }
        }
        int64_t cb0 = (is_swa ? 0 : cl) * l_stack;
        int64_t mb0 = cl * l_stack;
        int64_t ob0 = cl * l_stack;
        int64_t tk0 = lt * 2, tk1 = tk0 + 1;
        if (rl < l_dim) {
          if (tk0 < l_np) { int64_t off = tk0 * l_dim + rl; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[0]) * c + ink_tc_tanh_exact(ga0[0]) * m; }
          if (tk1 < l_np) { int64_t off = tk1 * l_dim + rl; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[1]) * c + ink_tc_tanh_exact(ga0[1]) * m; }
        }
        if (rh < l_dim) {
          if (tk0 < l_np) { int64_t off = tk0 * l_dim + rh; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[2]) * c + ink_tc_tanh_exact(ga0[2]) * m; }
          if (tk1 < l_np) { int64_t off = tk1 * l_dim + rh; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[3]) * c + ink_tc_tanh_exact(ga0[3]) * m; }
        }
        if (has1) {
          int64_t tk2 = tk0 + 8, tk3 = tk2 + 1;
          if (rl < l_dim) {
            if (tk2 < l_np) { int64_t off = tk2 * l_dim + rl; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[0]) * c + ink_tc_tanh_exact(ga1[0]) * m; }
            if (tk3 < l_np) { int64_t off = tk3 * l_dim + rl; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[1]) * c + ink_tc_tanh_exact(ga1[1]) * m; }
          }
          if (rh < l_dim) {
            if (tk2 < l_np) { int64_t off = tk2 * l_dim + rh; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[2]) * c + ink_tc_tanh_exact(ga1[2]) * m; }
            if (tk3 < l_np) { int64_t off = tk3 * l_dim + rh; float c = l_inp3.data[cb0 + off], m = l_messages.data[mb0 + off]; l_inp3b.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[3]) * c + ink_tc_tanh_exact(ga1[3]) * m; }
          }
        }
        __syncthreads();
      }
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

    // Phase 1d: RMSNorm + MXFP8 quant on l_inp3b -> l_x_mx, l_x_sc (3 * np items)
    for (int64_t it = cta; it < 3 * l_np; it += grid_n) {
      int64_t v = it / l_np, tok = it % l_np;
      int64_t wb = (v == 0) ? w_nq : ((v == 1) ? w_nk : w_nv);
      int64_t ob = v * l_stack + tok * l_dim;
      float ss = 0.0f;
      for (int64_t i = tid; i < l_dim; i += 128) {
        float xv = __ldg(&l_inp3b.data[ob + i]);
        ss = __fmaf_rn(xv, xv, ss);
      }
      float tot = ink_tc_reduce_sum_128(ss, warp, lane, sm.mix.sm4);
      float inv = rsqrtf(tot / (float)l_dim + l_rms_eps);
      int64_t mx_base = ob >> 2, sc_base = ob >> 7;
      for (int64_t k128 = 0; k128 < n_k128; k128++) {
        int64_t i = (k128 << 7) + tid;
        float yv = __ldg(&l_inp3b.data[ob + i]) * inv * __ldg(&l_arena.data[wb + i]);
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
        if ((lane & 3) == 0) l_x_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
        if (lane == 0) sm.mix.sm_s[k128 * 4 + warp] = sb;
      }
      __syncthreads();
      if (tid < n_k128) {
        l_x_sc.data[sc_base + tid] = sm.mix.sm_s[tid * 4 + 0] | (sm.mix.sm_s[tid * 4 + 1] << 8) |
                                     (sm.mix.sm_s[tid * 4 + 2] << 16) | (sm.mix.sm_s[tid * 4 + 3] << 24);
      }
      __syncthreads();
    }
  } else {
    // Pass 0 / Prelude / Coda: Fused mix + RMSNorm + MXFP8 (or direct RMSNorm + MXFP8 on L0!)
    int64_t q_att = (int64_t)__ldg(&l_ldesc.data[0]);
    int64_t n_it = has_res_q ? (nq * l_np) : ((is_swa ? 1 : 3) * l_np);
    for (int64_t it = cta; it < n_it; it += grid_n) {
      int64_t tok, v_lo, v_hi;
      if (has_res_q) {
        tok = it / nq;
        int64_t qi = it % nq;
        ink_tc_mix_128_impl(tid, warp, lane, l_dim, l_n_blocks, l_stack, tok * l_dim, qi * l_dim,
                            l_blocks.data, l_cur.data, l_arena.data + q_att,
                            sm.mix.sh_out, sm.mix.sm_ss, sm.mix.sm_dq, sm.mix.invs, sm.mix.scores, sm.mix.coef);
        v_lo = (nq == 3) ? qi : 0;
        v_hi = (nq == 3) ? (qi + 1) : 1;
      } else {
        int64_t vi = it / l_np;
        tok = it % l_np;
        int64_t xb = tok * l_dim;
        for (int64_t i = tid; i < l_dim; i += 128) sm.mix.sh_out[i] = __ldg(&l_cur.data[xb + i]);
        __syncthreads();
        v_lo = vi;
        v_hi = vi + 1;
      }
      float ss = 0.0f;
      for (int64_t i = tid; i < l_dim; i += 128) {
        float xv = sm.mix.sh_out[i];
        ss = __fmaf_rn(xv, xv, ss);
      }
      float tot = ink_tc_reduce_sum_128(ss, warp, lane, sm.mix.sm4);
      float inv = rsqrtf(tot / (float)l_dim + l_rms_eps);
      for (int64_t v = v_lo; v < v_hi; v++) {
        int64_t wb = (v == 0) ? w_nq : ((v == 1) ? w_nk : w_nv);
        int64_t ob = v * l_stack + tok * l_dim;
        int64_t mx_base = ob >> 2, sc_base = ob >> 7;
        for (int64_t k128 = 0; k128 < n_k128; k128++) {
          int64_t i = (k128 << 7) + tid;
          float yv = sm.mix.sh_out[i] * inv * __ldg(&l_arena.data[wb + i]);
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
          if ((lane & 3) == 0) l_x_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
          if (lane == 0) sm.mix.sm_s[k128 * 4 + warp] = sb;
        }
        __syncthreads();
        if (tid < n_k128) {
          l_x_sc.data[sc_base + tid] = sm.mix.sm_s[tid * 4 + 0] | (sm.mix.sm_s[tid * 4 + 1] << 8) |
                                       (sm.mix.sm_s[tid * 4 + 2] << 16) | (sm.mix.sm_s[tid * 4 + 3] << 24);
        }
        __syncthreads();
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 2: MXFP8 multi-projection (Q, K, V, R, S, G, K_dyn, V_dyn) sk=1
  {
    int variant = (l_has_msg == 0 && is_swa) ? 0 : 1;
    uint32_t n_mats = __ldg(&l_ldesc.data[variant ? 28 : 26]);
    int64_t rtiles_tot = (int64_t)__ldg(&l_ldesc.data[variant ? 29 : 27]);
    int64_t stack_mx = l_stack >> 2, stack_sc = l_stack >> 7, qwords = l_dim >> 2;
    int g = lane >> 2, lt = lane & 3;
    int has1 = (l_np > 8) ? 1 : 0;
    const uint32_t * __restrict__ wp = l_w_words.data;
    for (int64_t rt_i = cta; rt_i < rtiles_tot; rt_i += grid_n) {
      uint32_t rt = (uint32_t)rt_i, m = 0u, first = 0u;
      for (uint32_t i = 0u; i < n_mats; i++) {
        uint32_t e = __ldg(&l_pdesc.data[i * 10u + 9u]);
        if (rt >= e) { m = i + 1u; first = e; }
      }
      if (m >= n_mats) continue;
      uint32_t at = m * 10u;
      int64_t w_off = (int64_t)__ldg(&l_pdesc.data[at + 0u]);
      int64_t s_off = (int64_t)__ldg(&l_pdesc.data[at + 1u]);
      int64_t nr    = (int64_t)__ldg(&l_pdesc.data[at + 2u]);
      int64_t sel   = (int64_t)__ldg(&l_pdesc.data[at + 4u]);
      int64_t out0  = (int64_t)__ldg(&l_pdesc.data[at + 5u]);
      int64_t r0    = (int64_t)(rt - first) * 64;
      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
      int64_t xmb = sel * stack_mx, xsb = sel * stack_sc;
      for (int64_t kt = 0; kt < n_k128; kt += 3) {
        int n_kb = (int)((n_k128 - kt < 3) ? (n_k128 - kt) : 3);
        int step_w = has1 ? 512 : 256;
        int tot_x = n_kb * step_w;
        for (int idx = tid; idx < tot_x; idx += 128) {
          int kl = idx / step_w, rem = idx % step_w;
          int tk = rem >> 5, w = rem & 31;
          sm.proj.sm_x[kl * 512 + tk * 32 + w] = (tk < l_np) ? __ldg(&l_x_mx.data[xmb + tk * qwords + (kt + kl) * 32 + w]) : 0u;
        }
        int tot_s = n_kb * 16;
        if (tid < tot_s) {
          int kl = tid >> 4, tk = tid & 15;
          sm.proj.sm_xs[kl * 16 + tk] = (tk < l_np) ? __ldg(&l_x_sc.data[xsb + tk * n_k128 + kt + kl]) : 0u;
        }
        __syncthreads();
        for (int kl = 0; kl < n_kb; kl++) {
          int64_t kb = kt + kl;
          uint32_t sfa = (grs < nr) ? __ldg(&wp[s_off + grs * n_k128 + kb]) : 0u;
          uint32_t sfb0 = sm.proj.sm_xs[kl * 16 + g];
          uint32_t sfb1 = has1 ? sm.proj.sm_xs[kl * 16 + 8 + g] : 0u;
          auto step_k32 = [&](int sid) {
            int wo = sid * 8;
            uint32_t a0 = (gr0 < nr) ? __ldg(&wp[w_off + gr0 * qwords + kb * 32 + wo + lt]) : 0u;
            uint32_t a1 = (gr1 < nr) ? __ldg(&wp[w_off + gr1 * qwords + kb * 32 + wo + lt]) : 0u;
            uint32_t a2 = (gr0 < nr) ? __ldg(&wp[w_off + gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
            uint32_t a3 = (gr1 < nr) ? __ldg(&wp[w_off + gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
            uint32_t b0 = sm.proj.sm_x[kl * 512 + g * 32 + wo + lt], b1 = sm.proj.sm_x[kl * 512 + g * 32 + wo + 4 + lt];
            if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            if (has1) {
              uint32_t b2 = sm.proj.sm_x[kl * 512 + (8 + g) * 32 + wo + lt], b3 = sm.proj.sm_x[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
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
      if (gr0 < nr && tk0 < l_np) l_proj.data[out0 + tk0 * nr + gr0] = acc0[0];
      if (gr0 < nr && tk1 < l_np) l_proj.data[out0 + tk1 * nr + gr0] = acc0[1];
      if (gr1 < nr && tk0 < l_np) l_proj.data[out0 + tk0 * nr + gr1] = acc0[2];
      if (gr1 < nr && tk1 < l_np) l_proj.data[out0 + tk1 * nr + gr1] = acc0[3];
      if (has1) {
        int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
        if (gr0 < nr && tk2 < l_np) l_proj.data[out0 + tk2 * nr + gr0] = acc1[0];
        if (gr0 < nr && tk3 < l_np) l_proj.data[out0 + tk3 * nr + gr0] = acc1[1];
        if (gr1 < nr && tk2 < l_np) l_proj.data[out0 + tk2 * nr + gr1] = acc1[2];
        if (gr1 < nr && tk3 < l_np) l_proj.data[out0 + tk3 * nr + gr1] = acc1[3];
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 3: K & V shortconv + clip/RMSNorm + FP8/FP16 KV store (2 * n_head_kv = 16 items)
  {
    int64_t n_hkv = l_n_kv >> 7;
    int64_t epos = (l_pos_arg < 0) ? (int64_t)l_dev_pos.data[0] : l_pos_arg;
    int dyn = (int)(l_kv_flags & 1);
    int kv_fp8 = (int)((l_kv_flags >> 1) & 1);
    int do_log = (int)((l_kv_flags >> 2) & 1);
    float inv_div = dyn ? (1.0f / sqrtf(9.0f)) : (1.0f / sqrtf(5.0f));
    int64_t kw_off = (int64_t)__ldg(&l_ldesc.data[17]);
    int64_t vw_off = (int64_t)__ldg(&l_ldesc.data[18]);
    for (int64_t it = cta; it < 2 * n_hkv; it += grid_n) {
      int is_v = (it >= n_hkv) ? 1 : 0;
      int64_t kh = is_v ? (it - n_hkv) : it;
      int64_t c = kh * 128 + tid;
      float *hist_p = is_v ? l_conv_v.data : l_conv_k.data;
      const float *cw_p = l_arena.data + (is_v ? vw_off : kw_off);
      const float *raw_p = is_v ? l_v_raw.data : l_k_raw.data;
      const float *dyn_p = is_v ? l_vdyn.data : l_kdyn.data;
      uint16_t *kv_p = is_v ? l_kv_v.data : l_kv_k.data;
      int64_t log_base = is_v ? (16 * l_n_kv) : 0;
      float x0 = hist_p[c * 3 + 0], x1 = hist_p[c * 3 + 1], x2 = hist_p[c * 3 + 2];
      float w0 = cw_p[c * 4 + 0], w1 = cw_p[c * 4 + 1], w2 = cw_p[c * 4 + 2], w3 = cw_p[c * 4 + 3];
      for (int64_t b = 0; b < l_np; b++) {
        float x3 = raw_p[b * l_n_kv + c];
        if (do_log) l_raw_log.data[log_base + b * l_n_kv + c] = x3;
        float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (dyn) {
          int64_t db = (b * n_hkv + kh) * 4;
          acc += dyn_p[db + 0] * x3 + dyn_p[db + 1] * x2 + dyn_p[db + 2] * x1 + dyn_p[db + 3] * x0;
        }
        float y = (x3 + acc) * inv_div;
        x0 = x1; x1 = x2; x2 = x3;
        float tot = ink_tc_reduce_sum_128(y * y, warp, lane, sm.kv.sm4);
        float yv;
        if (!is_v) {
          float fac = l_qk_clip / (sqrtf(tot) + 0.000001f);
          if (fac > 1.0f) fac = 1.0f;
          yv = y * fac;
        } else {
          yv = y / sqrtf(tot / 128.0f + l_rms_eps);
        }
        int64_t slot = (epos + b) % l_kv_cap;
        if (kv_fp8) {
          float yv_hi = __shfl_down_sync(0xFFFFFFFFu, yv, 1);
          if ((tid & 1) == 0) {
            kv_p[slot * (l_n_kv >> 1) + kh * 64 + (tid >> 1)] = ink_sm120_cvt_f32x2_e4m3x2(yv, yv_hi);
          }
        } else {
          kv_p[slot * l_n_kv + c] = ink_sm120_f32_to_f16(yv);
        }
        __syncthreads();
      }
      hist_p[c * 3 + 0] = x0; hist_p[c * 3 + 1] = x1; hist_p[c * 3 + 2] = x2;
    }
  }
#else
  (void)coax_items; (void)l_dim; (void)l_np; (void)l_stack;
  (void)l_n_blocks; (void)l_bank_n_blocks; (void)l_has_msg;
  (void)l_n_kv; (void)l_pos_arg; (void)l_kv_cap; (void)l_kv_flags;
  (void)l_rms_eps; (void)l_qk_clip;
  (void)l_ldesc; (void)l_pdesc; (void)l_arena; (void)l_w_words;
  (void)l_blocks; (void)l_cur; (void)l_bank_blk; (void)l_bank_out;
  (void)l_messages; (void)l_inp3; (void)l_inp3b; (void)l_ctrl_inv; (void)l_ctrl_gate_bf16;
  (void)l_x_mx; (void)l_x_sc; (void)l_proj;
  (void)l_k_raw; (void)l_v_raw; (void)l_kdyn; (void)l_vdyn;
  (void)l_conv_k; (void)l_conv_v; (void)l_raw_log; (void)l_kv_k; (void)l_kv_v;
  (void)l_dev_pos; (void)l_bar;
#endif
}

// Launch 3 of 3 per effective layer (sm_120a cooperative persistent):
//   attn_sk_reduce_mxfp8 -> O_mxfp8_gemm_sk -> ablate+attn_post+block_start
//   -> ffn mix/ctrl+rmsn_nvfp4 -> router_dvr_f32 -> router_wb_dedup_128
//   -> nvfp4_moe_gu (active tasks only!) -> situ_nvfp4_pack -> nvfp4_moe_dn (active tasks only!)
//   -> moe_reduce_post (with optional ablate_moe & spec_raw_log)
extern "C" __global__ __launch_bounds__(128, 2) void ink_tc120_coop_o_moe_nb16(
    int64_t coax_items,
    int64_t l_dim, int64_t l_np, int64_t l_stack, int64_t l_n_head, int64_t l_n_q,
    int64_t l_n_blocks, int64_t l_has_msg, int64_t l_spec_rec,
    int64_t l_n_exp, int64_t l_n_used, int64_t l_n_ff,
    int64_t l_gu_tot_w, int64_t l_dn_tot_w,
    float l_rms_eps, float l_exp_scale, float l_situ_beta, float l_situ_lb,
    float l_nv_gscale_x, float l_nv_eff_sc,
    coax_v_u32 l_ldesc, coax_v_f32 l_arena,
    coax_v_f32 l_attn_sk_o, coax_v_f32 l_attn_sk_ms, coax_v_f32 l_gate,
    coax_v_u32 l_wo_mx, coax_v_u32 l_wo_sc,
    coax_v_f32 l_mv_part, coax_v_f32 l_ablate_dirs, coax_v_f32 l_o_raw,
    coax_v_f32 l_conv_ao, coax_v_f32 l_ao_log,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_messages,
    coax_v_f32 l_norm_b2, coax_v_f32 l_norm_buf,
    coax_v_f32 l_ctrl_inv, coax_v_u32 l_ctrl_gate_bf16,
    coax_v_u32 l_x_act, coax_v_u32 l_x_sc,
    coax_v_f32 l_router_logits, coax_v_u32 l_moe_ids, coax_v_f32 l_moe_wts, coax_v_u32 l_moe_tasks,
    coax_v_u32 l_gu_nv, coax_v_u32 l_gu_sc, coax_v_f32 l_moe_gu_out,
    coax_v_u32 l_hid_nv, coax_v_u32 l_hid_sc,
    coax_v_u32 l_dn_nv, coax_v_u32 l_dn_sc, coax_v_f32 l_moe_dn_out,
    coax_v_f32 l_conv_fo, coax_v_f32 l_fo_bak, coax_v_f32 l_fo_log,
    coax_v_u32 l_bar) {
#if INK_SM120A_ENABLED
  int64_t cta = (int64_t)blockIdx.x;
  int64_t grid_n = coax_items;
  if (cta >= grid_n || l_dim <= 0 || l_dim > 2304 || (l_dim & 127) != 0 || l_np <= 0 || l_np > 16) return;
  __shared__ union {
    struct { uint32_t sm_s[4]; } ar;
    struct { uint32_t sm_x[3 * 16 * 32]; uint32_t sm_xs[3 * 16]; } omm;
    struct { float sm4[4]; } ab;
    struct {
      float sh_out[2304];
      float sm_ss[4][16];
      float sm_dq[4][16];
      float invs[16];
      float scores[16];
      float coef[16];
      float sm4[4];
      uint32_t sm_s[144];
    } mix;
    struct {
      float sm_inv[32];
      float sm_a[16][68];
      float sm_m[16][68];
      float sm_res[2][16];
    } cg;
    struct { uint32_t sm_gb[16][32]; } co;
    struct { float sm_x[16][132]; } dvr;
    struct {
      float sh_sel[4][128];
      float sh_chosen[4][128];
      float sh_mid[4][16];
      uint32_t sh_ids[128];
      uint32_t sh_wact[4];
      uint32_t sh_wcnt[4];
    } rtr;
    struct {
      uint32_t sm_x[8 * 16 * 8];
      uint32_t sm_xs[8 * 16];
      int64_t  sm_tok[16];
    } moe;
    struct { uint32_t sm_s[8]; } situ;
  } sm;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t gen = ink_coop_bar_init(l_bar.data);
  uint32_t flg = __ldg(&l_ldesc.data[25]);
  int ablate_attn = (int)((flg >> 2) & 1u);
  int ablate_moe  = (int)((flg >> 3) & 1u);
  int block_start = (int)((flg >> 4) & 1u);
  int has_bias    = (int)((flg >> 6) & 1u);
  int64_t ip_idx  = (int64_t)__ldg(&l_ldesc.data[30]);

  // Phase 1: attn_sk_reduce_mxfp8 (sk = 16, items = np * n_head)
  {
    int64_t tot_h = l_np * l_n_head;
    for (int64_t h = cta; h < tot_h; h += grid_n) {
      float gmax = 0.0f;
      for (int64_t s = 0; s < 16; s++) {
        int64_t mb = (h * 16 + s) * 2;
        float sv = l_attn_sk_ms.data[mb + 1];
        if (sv > 0.0f) {
          float mv = l_attn_sk_ms.data[mb + 0];
          if (mv > gmax) gmax = mv;
        }
      }
      float gsum = expf(-gmax), acc = 0.0f;
      for (int64_t s = 0; s < 16; s++) {
        int64_t mb = (h * 16 + s) * 2;
        float sv = l_attn_sk_ms.data[mb + 1];
        if (sv > 0.0f) {
          float f = expf(l_attn_sk_ms.data[mb + 0] - gmax);
          gsum += sv * f;
          acc += l_attn_sk_o.data[(h * 16 + s) * 128 + tid] * f;
        }
      }
      int64_t idx = h * 128 + tid;
      float gx = l_gate.data[idx];
      float gs = (gx >= 0.0f) ? (1.0f / (1.0f + expf(-gx))) : (expf(gx) / (1.0f + expf(gx)));
      float v = (acc / gsum) * gs;
      if ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u) v = 0.0f;
      float amax = fabsf(v);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (v / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_x_act.data[h * 32 + (tid >> 2)] = e4;
      if (lane == 0) sm.ar.sm_s[warp] = sb;
      __syncthreads();
      if (tid == 0) l_x_sc.data[h] = sm.ar.sm_s[0] | (sm.ar.sm_s[1] << 8) | (sm.ar.sm_s[2] << 16) | (sm.ar.sm_s[3] << 24);
      __syncthreads();
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 2: O projection MXFP8 split-K=8 (items = rtiles * 8)
  {
    int64_t sk = 8, rtiles = (l_dim + 63) >> 6, n_k128 = l_n_q >> 7, qwords = l_n_q >> 2;
    int64_t chunk = (n_k128 + sk - 1) / sk;
    int g = lane >> 2, lt = lane & 3, has1 = (l_np > 8) ? 1 : 0;
    const uint32_t * __restrict__ wp = l_wo_mx.data;
    const uint32_t * __restrict__ wsp = l_wo_sc.data;
    for (int64_t it = cta; it < rtiles * sk; it += grid_n) {
      int64_t r0 = (it % rtiles) * 64, k_idx = it / rtiles;
      int64_t k0 = k_idx * chunk, k1 = k0 + chunk;
      if (k1 > n_k128) k1 = n_k128;
      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
      for (int64_t kt = k0; kt < k1; kt += 3) {
        int n_kb = (int)((k1 - kt < 3) ? (k1 - kt) : 3);
        int step_w = has1 ? 512 : 256;
        int tot_x = n_kb * step_w;
        for (int idx = tid; idx < tot_x; idx += 128) {
          int kl = idx / step_w, rem = idx % step_w;
          int tk = rem >> 5, w = rem & 31;
          sm.omm.sm_x[kl * 512 + tk * 32 + w] = (tk < l_np) ? __ldg(&l_x_act.data[tk * qwords + (kt + kl) * 32 + w]) : 0u;
        }
        int tot_s = n_kb * 16;
        if (tid < tot_s) {
          int kl = tid >> 4, tk = tid & 15;
          sm.omm.sm_xs[kl * 16 + tk] = (tk < l_np) ? __ldg(&l_x_sc.data[tk * n_k128 + kt + kl]) : 0u;
        }
        __syncthreads();
        for (int kl = 0; kl < n_kb; kl++) {
          int64_t kb = kt + kl;
          uint32_t sfa = (grs < l_dim) ? __ldg(&wsp[grs * n_k128 + kb]) : 0u;
          uint32_t sfb0 = sm.omm.sm_xs[kl * 16 + g];
          uint32_t sfb1 = has1 ? sm.omm.sm_xs[kl * 16 + 8 + g] : 0u;
          auto step_k32 = [&](int sid) {
            int wo = sid * 8;
            uint32_t a0 = (gr0 < l_dim) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + lt]) : 0u;
            uint32_t a1 = (gr1 < l_dim) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + lt]) : 0u;
            uint32_t a2 = (gr0 < l_dim) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
            uint32_t a3 = (gr1 < l_dim) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
            uint32_t b0 = sm.omm.sm_x[kl * 512 + g * 32 + wo + lt], b1 = sm.omm.sm_x[kl * 512 + g * 32 + wo + 4 + lt];
            if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
            if (has1) {
              uint32_t b2 = sm.omm.sm_x[kl * 512 + (8 + g) * 32 + wo + lt], b3 = sm.omm.sm_x[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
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
      int64_t pbase = k_idx * l_np * l_dim;
      int64_t tk0 = lt * 2, tk1 = tk0 + 1;
      if (gr0 < l_dim && tk0 < l_np) l_mv_part.data[pbase + tk0 * l_dim + gr0] = acc0[0];
      if (gr0 < l_dim && tk1 < l_np) l_mv_part.data[pbase + tk1 * l_dim + gr0] = acc0[1];
      if (gr1 < l_dim && tk0 < l_np) l_mv_part.data[pbase + tk0 * l_dim + gr1] = acc0[2];
      if (gr1 < l_dim && tk1 < l_np) l_mv_part.data[pbase + tk1 * l_dim + gr1] = acc0[3];
      if (has1) {
        int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
        if (gr0 < l_dim && tk2 < l_np) l_mv_part.data[pbase + tk2 * l_dim + gr0] = acc1[0];
        if (gr0 < l_dim && tk3 < l_np) l_mv_part.data[pbase + tk3 * l_dim + gr0] = acc1[1];
        if (gr1 < l_dim && tk2 < l_np) l_mv_part.data[pbase + tk2 * l_dim + gr1] = acc1[2];
        if (gr1 < l_dim && tk3 < l_np) l_mv_part.data[pbase + tk3 * l_dim + gr1] = acc1[3];
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 3: O sk-reduce + surgical Null(U) ablate_attn + attn_post_conv + residual + block_start
  {
    int64_t n_out = l_np * l_dim;
    if (ablate_attn) {
      int64_t dir_off = (1 + ip_idx) * l_dim;
      for (int64_t tok = cta; tok < l_np; tok += grid_n) {
        int64_t ob = tok * l_dim;
        float sdot = 0.0f;
        for (int64_t c = tid; c < l_dim; c += 128) {
          float acc = 0.0f;
          for (int64_t k = 0; k < 8; k++) acc += l_mv_part.data[k * n_out + ob + c];
          sdot = __fmaf_rn(acc, __ldg(&l_ablate_dirs.data[dir_off + c]), sdot);
        }
        float along = ink_tc_reduce_sum_128(sdot, warp, lane, sm.ab.sm4);
        for (int64_t c = tid; c < l_dim; c += 128) {
          float acc = 0.0f;
          for (int64_t k = 0; k < 8; k++) acc += l_mv_part.data[k * n_out + ob + c];
          l_o_raw.data[ob + c] = acc - along * __ldg(&l_ablate_dirs.data[dir_off + c]);
        }
        __syncthreads();
      }
      ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);
    }
    int64_t post_w_off = (int64_t)__ldg(&l_ldesc.data[19]);
    int64_t rg_d = (l_dim + 127) >> 7;
    float s5 = sqrtf(5.0f);
    float *blk_dst = l_blocks.data + l_n_blocks * l_stack;
    for (int64_t it = cta; it < rg_d; it += grid_n) {
      int64_t c = it * 128 + tid;
      if (c < l_dim) {
        float x0 = l_conv_ao.data[c * 3 + 0], x1 = l_conv_ao.data[c * 3 + 1], x2 = l_conv_ao.data[c * 3 + 2];
        const float *wp = l_arena.data + post_w_off + c * 4;
        float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        for (int64_t b = 0; b < l_np; b++) {
          int64_t idx = b * l_dim + c;
          float x3 = 0.0f;
          if (ablate_attn) {
            x3 = l_o_raw.data[idx];
          } else {
            for (int64_t k = 0; k < 8; k++) x3 += l_mv_part.data[k * n_out + idx];
          }
          if (l_spec_rec != 0) l_ao_log.data[idx] = x3;
          float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
          float y = (x3 + acc) / s5;
          if (block_start) {
            blk_dst[idx] = l_cur.data[idx];
            l_cur.data[idx] = y;
          } else {
            l_cur.data[idx] = l_cur.data[idx] + y;
          }
          x0 = x1; x1 = x2; x2 = x3;
        }
        l_conv_ao.data[c * 3 + 0] = x0; l_conv_ao.data[c * 3 + 1] = x1; l_conv_ao.data[c * 3 + 2] = x2;
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 4: FFN input mix + optional cross-pass control + RMSNorm + NVFP4 ActQuant
  {
    int64_t nb_ffn = l_n_blocks + (block_start ? 1 : 0);
    int64_t q_ffn = (int64_t)__ldg(&l_ldesc.data[20]);
    int64_t w_ffn = (int64_t)__ldg(&l_ldesc.data[21]);
    int64_t n_k64 = l_dim >> 6;
    float gs = (l_nv_gscale_x > 0.0f) ? l_nv_gscale_x : 1.0f;
    if (l_has_msg != 0) {
      // 4a: mix + ctrl_inv for FFN (c0 = 3, items = np)
      for (int64_t tok = cta; tok < l_np; tok += grid_n) {
        int64_t bb = tok * l_dim;
        ink_tc_mix_128_impl(tid, warp, lane, l_dim, nb_ffn, l_stack, bb, 0,
                            l_blocks.data, l_cur.data, l_arena.data + q_ffn,
                            sm.mix.sh_out, sm.mix.sm_ss, sm.mix.sm_dq, sm.mix.invs, sm.mix.scores, sm.mix.coef);
        float sc_v = 0.0f, sm_v = 0.0f;
        int64_t mb = 3 * l_stack + bb;
        for (int64_t i = tid; i < l_dim; i += 128) {
          float v = sm.mix.sh_out[i];
          l_norm_b2.data[bb + i] = v;
          sc_v = __fmaf_rn(v, v, sc_v);
          float mv = __ldg(&l_messages.data[mb + i]);
          sm_v = __fmaf_rn(mv, mv, sm_v);
        }
        float tot_c = ink_tc_reduce_sum_128(sc_v, warp, lane, sm.mix.sm4);
        __syncthreads();
        float tot_m = ink_tc_reduce_sum_128(sm_v, warp, lane, sm.mix.sm4);
        if (tid == 0) {
          l_ctrl_inv.data[tok * 2 + 0] = 1.0f / sqrtf(tot_c / (float)l_dim + 0.000001f);
          l_ctrl_inv.data[tok * 2 + 1] = 1.0f / sqrtf(tot_m / (float)l_dim + 0.000001f);
        }
        __syncthreads();
      }
      ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

      // 4b: FFN control gate down-proj (16 items)
      {
        int64_t d3 = (int64_t)__ldg(&l_ldesc.data[8]);
        int n_np = (int)l_np;
        for (int64_t rg = cta; rg < 16; rg += grid_n) {
          int64_t r = rg * 4 + warp;
          int64_t wb = d3 + r * 2 * l_dim;
          if (tid < 16) {
            sm.cg.sm_inv[tid]      = (tid < n_np) ? __ldg(&l_ctrl_inv.data[tid * 2 + 0]) : 0.0f;
            sm.cg.sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_ctrl_inv.data[tid * 2 + 1]) : 0.0f;
          }
          __syncthreads();
          float acc[16];
          #pragma unroll
          for (int t = 0; t < 16; t++) acc[t] = 0.0f;
          for (int64_t tile0 = 0; tile0 < l_dim; tile0 += 64) {
            int tot = n_np * 64;
            for (int idx = tid; idx < tot; idx += 128) {
              int t = idx >> 6, ki = idx & 63;
              int64_t gi = tile0 + ki;
              sm.cg.sm_a[t][ki] = (gi < l_dim) ? (__ldg(&l_norm_b2.data[(int64_t)t * l_dim + gi]) * sm.cg.sm_inv[t]) : 0.0f;
              sm.cg.sm_m[t][ki] = (gi < l_dim) ? (__ldg(&l_messages.data[3 * l_stack + (int64_t)t * l_dim + gi]) * sm.cg.sm_inv[16 + t]) : 0.0f;
            }
            __syncthreads();
            int ki0 = lane * 2;
            int64_t gi0 = tile0 + ki0;
            float wa0 = 0.0f, wa1 = 0.0f, wm0 = 0.0f, wm1 = 0.0f;
            const float *wap = l_arena.data + wb + gi0;
            const float *wmp = l_arena.data + wb + l_dim + gi0;
            if (gi0 + 1 < l_dim && (((uintptr_t)wap) & 7u) == 0u && (((uintptr_t)wmp) & 7u) == 0u) {
              float2 wav = __ldg((const float2 *)wap), wmv = __ldg((const float2 *)wmp);
              wa0 = wav.x; wa1 = wav.y; wm0 = wmv.x; wm1 = wmv.y;
            } else {
              if (gi0 < l_dim)     { wa0 = __ldg(wap);     wm0 = __ldg(wmp); }
              if (gi0 + 1 < l_dim) { wa1 = __ldg(wap + 1); wm1 = __ldg(wmp + 1); }
            }
            #pragma unroll
            for (int t = 0; t < 16; t++) {
              if (t < n_np) {
                float2 av = *(const float2 *)&sm.cg.sm_a[t][ki0];
                float2 mv = *(const float2 *)&sm.cg.sm_m[t][ki0];
                acc[t] += __fmaf_rn(wa0, av.x, wm0 * mv.x) + __fmaf_rn(wa1, av.y, wm1 * mv.y);
              }
            }
            __syncthreads();
          }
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
                  if (lane == 0) sm.cg.sm_res[side][t] = v;
                }
              }
            }
            __syncthreads();
            if (tid < n_np) {
              l_ctrl_gate_bf16.data[tid * 32 + rg * 2 + pass] =
                  ink_tc_bf16_rne_u32(sm.cg.sm_res[0][tid]) | (ink_tc_bf16_rne_u32(sm.cg.sm_res[1][tid]) << 16);
            }
            __syncthreads();
          }
        }
      }
      ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

      // 4c: FFN control out MMA (36 items -> l_norm_buf)
      {
        int64_t rtiles64 = (l_dim + 63) >> 6;
        int64_t gbase = (int64_t)__ldg(&l_ldesc.data[12]);
        int64_t fbase = (int64_t)__ldg(&l_ldesc.data[16]);
        int g = lane >> 2, lt = lane & 3, has1 = (l_np > 8) ? 1 : 0;
        for (int64_t rt = cta; rt < rtiles64; rt += grid_n) {
          int64_t r0 = rt * 64;
          for (int idx = tid; idx < (int)l_np * 32; idx += 128) sm.co.sm_gb[idx >> 5][idx & 31] = __ldg(&l_ctrl_gate_bf16.data[idx]);
          for (int idx = tid + (int)l_np * 32; idx < 16 * 32; idx += 128) sm.co.sm_gb[idx >> 5][idx & 31] = 0u;
          __syncthreads();
          int64_t rl = r0 + warp * 16 + g, rh = rl + 8;
          float ga0[4] = {0,0,0,0}, fa0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0}, fa1[4] = {0,0,0,0};
          for (int bk = 0; bk < 4; bk++) {
            int64_t k0 = bk * 16 + lt * 2;
            uint32_t fg0 = 0u, fg1 = 0u, fg2 = 0u, fg3 = 0u;
            uint32_t ff0 = 0u, ff1 = 0u, ff2 = 0u, ff3 = 0u;
            if (rl < l_dim) {
              const float *gl = l_arena.data + gbase + rl * 64 + k0;
              const float *fl = l_arena.data + fbase + rl * 64 + k0;
              float2 g_a = __ldg((const float2 *)gl), g_b = __ldg((const float2 *)(gl + 8));
              float2 f_a = __ldg((const float2 *)fl), f_b = __ldg((const float2 *)(fl + 8));
              fg0 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
              fg2 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
              ff0 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
              ff2 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
            }
            if (rh < l_dim) {
              const float *gh = l_arena.data + gbase + rh * 64 + k0;
              const float *fh = l_arena.data + fbase + rh * 64 + k0;
              float2 g_a = __ldg((const float2 *)gh), g_b = __ldg((const float2 *)(gh + 8));
              float2 f_a = __ldg((const float2 *)fh), f_b = __ldg((const float2 *)(fh + 8));
              fg1 = ink_tc_bf16_rne_u32(g_a.x) | (ink_tc_bf16_rne_u32(g_a.y) << 16);
              fg3 = ink_tc_bf16_rne_u32(g_b.x) | (ink_tc_bf16_rne_u32(g_b.y) << 16);
              ff1 = ink_tc_bf16_rne_u32(f_a.x) | (ink_tc_bf16_rne_u32(f_a.y) << 16);
              ff3 = ink_tc_bf16_rne_u32(f_b.x) | (ink_tc_bf16_rne_u32(f_b.y) << 16);
            }
            uint32_t fb0_0 = sm.co.sm_gb[g][bk * 8 + lt], fb0_1 = sm.co.sm_gb[g][bk * 8 + 4 + lt];
            ink_tc_mma_bf16_16x8x16(ga0, fg0, fg1, fg2, fg3, fb0_0, fb0_1);
            ink_tc_mma_bf16_16x8x16(fa0, ff0, ff1, ff2, ff3, fb0_0, fb0_1);
            if (has1) {
              uint32_t fb1_0 = sm.co.sm_gb[g + 8][bk * 8 + lt], fb1_1 = sm.co.sm_gb[g + 8][bk * 8 + 4 + lt];
              ink_tc_mma_bf16_16x8x16(ga1, fg0, fg1, fg2, fg3, fb1_0, fb1_1);
              ink_tc_mma_bf16_16x8x16(fa1, ff0, ff1, ff2, ff3, fb1_0, fb1_1);
            }
          }
          int64_t mb0 = 3 * l_stack, tk0 = lt * 2, tk1 = tk0 + 1;
          if (rl < l_dim) {
            if (tk0 < l_np) { int64_t off = tk0 * l_dim + rl; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa0[0]) * c + ink_tc_tanh_exact(ga0[0]) * m; }
            if (tk1 < l_np) { int64_t off = tk1 * l_dim + rl; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa0[1]) * c + ink_tc_tanh_exact(ga0[1]) * m; }
          }
          if (rh < l_dim) {
            if (tk0 < l_np) { int64_t off = tk0 * l_dim + rh; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa0[2]) * c + ink_tc_tanh_exact(ga0[2]) * m; }
            if (tk1 < l_np) { int64_t off = tk1 * l_dim + rh; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa0[3]) * c + ink_tc_tanh_exact(ga0[3]) * m; }
          }
          if (has1) {
            int64_t tk2 = tk0 + 8, tk3 = tk2 + 1;
            if (rl < l_dim) {
              if (tk2 < l_np) { int64_t off = tk2 * l_dim + rl; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa1[0]) * c + ink_tc_tanh_exact(ga1[0]) * m; }
              if (tk3 < l_np) { int64_t off = tk3 * l_dim + rl; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa1[1]) * c + ink_tc_tanh_exact(ga1[1]) * m; }
            }
            if (rh < l_dim) {
              if (tk2 < l_np) { int64_t off = tk2 * l_dim + rh; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa1[2]) * c + ink_tc_tanh_exact(ga1[2]) * m; }
              if (tk3 < l_np) { int64_t off = tk3 * l_dim + rh; float c = l_norm_b2.data[off], m = l_messages.data[mb0 + off]; l_norm_buf.data[off] = c - ink_tc_tanh_exact(fa1[3]) * c + ink_tc_tanh_exact(ga1[3]) * m; }
            }
          }
          __syncthreads();
        }
      }
      ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

      // 4d: RMSNorm + NVFP4 quant on l_norm_buf -> l_norm_buf + l_x_act + l_x_sc
      for (int64_t tok = cta; tok < l_np; tok += grid_n) {
        int64_t bb = tok * l_dim;
        float ss = 0.0f;
        for (int64_t i = tid; i < l_dim; i += 128) {
          float xv = __ldg(&l_norm_buf.data[bb + i]);
          sm.mix.sh_out[i] = xv;
          ss = __fmaf_rn(xv, xv, ss);
        }
        float tot = ink_tc_reduce_sum_128(ss, warp, lane, sm.mix.sm4);
        float inv = rsqrtf(tot / (float)l_dim + l_rms_eps);
        int64_t nv_base = tok * (l_dim >> 3), sc_base = tok * n_k64;
        int grp = tid >> 6, gl = tid & 63;
        for (int64_t k0 = 0; k0 < n_k64; k0 += 2) {
          int64_t k64 = k0 + grp;
          if (k64 < n_k64) {
            int64_t i = (k64 << 6) + gl;
            float yv = sm.mix.sh_out[i] * inv * __ldg(&l_arena.data[w_ffn + i]);
            l_norm_buf.data[bb + i] = yv;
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
            if ((gl & 7) == 0) l_x_act.data[nv_base + k64 * 8 + (gl >> 3)] = e8;
            if ((gl & 15) == 0) sm.mix.sm_s[k64 * 4 + (gl >> 4)] = sb;
          }
        }
        __syncthreads();
        if (tid < n_k64) {
          l_x_sc.data[sc_base + tid] = sm.mix.sm_s[tid * 4 + 0] | (sm.mix.sm_s[tid * 4 + 1] << 8) |
                                       (sm.mix.sm_s[tid * 4 + 2] << 16) | (sm.mix.sm_s[tid * 4 + 3] << 24);
        }
        __syncthreads();
      }
    } else {
      // Pass 0 / Prelude / Coda: Fused mix + RMSNorm + NVFP4 quant
      for (int64_t tok = cta; tok < l_np; tok += grid_n) {
        int64_t bb = tok * l_dim;
        ink_tc_mix_128_impl(tid, warp, lane, l_dim, nb_ffn, l_stack, bb, 0,
                            l_blocks.data, l_cur.data, l_arena.data + q_ffn,
                            sm.mix.sh_out, sm.mix.sm_ss, sm.mix.sm_dq, sm.mix.invs, sm.mix.scores, sm.mix.coef);
        float ss = 0.0f;
        for (int64_t i = tid; i < l_dim; i += 128) { float xv = sm.mix.sh_out[i]; ss = __fmaf_rn(xv, xv, ss); }
        float tot = ink_tc_reduce_sum_128(ss, warp, lane, sm.mix.sm4);
        float inv = rsqrtf(tot / (float)l_dim + l_rms_eps);
        int64_t nv_base = tok * (l_dim >> 3), sc_base = tok * n_k64;
        int grp = tid >> 6, gl = tid & 63;
        for (int64_t k0 = 0; k0 < n_k64; k0 += 2) {
          int64_t k64 = k0 + grp;
          if (k64 < n_k64) {
            int64_t i = (k64 << 6) + gl;
            float yv = sm.mix.sh_out[i] * inv * __ldg(&l_arena.data[w_ffn + i]);
            l_norm_buf.data[bb + i] = yv;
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
            if ((gl & 7) == 0) l_x_act.data[nv_base + k64 * 8 + (gl >> 3)] = e8;
            if ((gl & 15) == 0) sm.mix.sm_s[k64 * 4 + (gl >> 4)] = sb;
          }
        }
        __syncthreads();
        if (tid < n_k64) {
          l_x_sc.data[sc_base + tid] = sm.mix.sm_s[tid * 4 + 0] | (sm.mix.sm_s[tid * 4 + 1] << 8) |
                                       (sm.mix.sm_s[tid * 4 + 2] << 16) | (sm.mix.sm_s[tid * 4 + 3] << 24);
        }
        __syncthreads();
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 5: MoE Router logits (dvr_f32_nb16, items = (n_exp + 3) / 4 = 32)
  {
    int64_t rtr_w_off = (int64_t)__ldg(&l_ldesc.data[22]);
    int64_t rg_r = (l_n_exp + 3) >> 2;
    int n_nb = (int)l_np;
    for (int64_t it = cta; it < rg_r; it += grid_n) {
      int64_t r = it * 4 + warp;
      float acc[16];
      #pragma unroll
      for (int t = 0; t < 16; t++) acc[t] = 0.0f;
      int64_t rb = rtr_w_off + r * l_dim;
      for (int64_t tile0 = 0; tile0 < l_dim; tile0 += 128) {
        int tot = n_nb * 128;
        for (int idx = tid; idx < tot; idx += 128) {
          int t = idx >> 7, ki = idx & 127;
          int64_t gi = tile0 + ki;
          sm.dvr.sm_x[t][ki] = (gi < l_dim) ? __ldg(&l_norm_buf.data[(int64_t)t * l_dim + gi]) : 0.0f;
        }
        __syncthreads();
        if (r < l_n_exp) {
          int ki0 = lane * 4;
          int64_t gi0 = tile0 + ki0;
          float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
          const float *wp = l_arena.data + rb + gi0;
          if (gi0 + 3 < l_dim && (((uintptr_t)wp) & 15u) == 0u) {
            float4 wv = __ldg((const float4 *)wp);
            w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
          } else {
            if (gi0 + 0 < l_dim) w0 = __ldg(wp + 0);
            if (gi0 + 1 < l_dim) w1 = __ldg(wp + 1);
            if (gi0 + 2 < l_dim) w2 = __ldg(wp + 2);
            if (gi0 + 3 < l_dim) w3 = __ldg(wp + 3);
          }
          #pragma unroll
          for (int t = 0; t < 16; t++) {
            if (t < n_nb) {
              float4 xv = *(const float4 *)&sm.dvr.sm_x[t][ki0];
              acc[t] += __fmaf_rn(w0, xv.x, w1 * xv.y) + __fmaf_rn(w2, xv.z, w3 * xv.w);
            }
          }
        }
        __syncthreads();
      }
      if (r < l_n_exp) {
        #pragma unroll
        for (int t = 0; t < 16; t++) {
          if (t < n_nb) {
            float v = acc[t];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) l_router_logits.data[(int64_t)t * l_n_exp + r] = v;
          }
        }
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 6: Router top-8 + 128-expert warp-ballot dedup (CTA 0 only) -> stores nu_tot at moe_tasks[5*n_ent]!
  int64_t n_ent = l_np * l_n_used;
  uint32_t *t_slot = l_moe_tasks.data + 0 * n_ent;
  uint32_t *t_base = l_moe_tasks.data + 1 * n_ent;
  uint32_t *t_cnt  = l_moe_tasks.data + 2 * n_ent;
  uint32_t *t_tok  = l_moe_tasks.data + 3 * n_ent;
  uint32_t *t_pair = l_moe_tasks.data + 4 * n_ent;
  if (cta == 0) {
    int nb = (int)l_np, nu = (int)l_n_used, ne = (int)l_n_exp;
    int64_t bias_off = (int64_t)__ldg(&l_ldesc.data[23]);
    for (int t0 = 0; t0 < nb; t0 += 4) {
      int t = t0 + warp;
      if (t < nb) {
        float p_reg[4], sv_reg[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int e = lane + u * 32;
          float p = 0.0f, sv = -1.0e30f;
          if (e < ne) {
            float x = __ldg(&l_router_logits.data[(int64_t)t * ne + e]);
            p = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
            sv = has_bias ? (p + __ldg(&l_arena.data[bias_off + e])) : p;
          }
          p_reg[u] = p; sv_reg[u] = sv; sm.rtr.sh_sel[warp][e] = sv;
        }
        __syncwarp();
        int rk_reg[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int me = lane + u * 32, r = 1000;
          if (me < ne) {
            float sv = sv_reg[u]; r = 0;
            for (int e = 0; e < ne; e++) {
              float o = sm.rtr.sh_sel[warp][e];
              if (o > sv || (o == sv && e < me)) r++;
            }
          }
          rk_reg[u] = r;
          sm.rtr.sh_chosen[warp][me] = (r < nu) ? p_reg[u] : 0.0f;
        }
        __syncwarp();
        if (lane < 16) {
          float s = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; j++) s += sm.rtr.sh_chosen[warp][lane * 8 + j];
          sm.rtr.sh_mid[warp][lane] = s;
        }
        __syncwarp();
        float wsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) wsum += sm.rtr.sh_mid[warp][j];
        if (wsum < 0.00006103515625f) wsum = 0.00006103515625f;
        float scale_inv = l_exp_scale / wsum;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int me = lane + u * 32, rk = rk_reg[u];
          if (rk < nu) {
            int dst = t * nu + rk;
            sm.rtr.sh_ids[dst] = (uint32_t)me;
            l_moe_ids.data[dst] = (uint32_t)me;
            l_moe_wts.data[dst] = p_reg[u] * scale_inv;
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
      for (int p = 0; p < n; p++) if (sm.rtr.sh_ids[p] == e) c++;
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
    if (lane == 31) { sm.rtr.sh_wact[warp] = wpop; sm.rtr.sh_wcnt[warp] = wc; }
    __syncthreads();
    uint32_t nu_tot = sm.rtr.sh_wact[0] + sm.rtr.sh_wact[1] + sm.rtr.sh_wact[2] + sm.rtr.sh_wact[3];
    uint32_t u_base = 0u, off_base = 0u;
    #pragma unroll
    for (int w = 0; w < 4; w++) if (w < warp) { u_base += sm.rtr.sh_wact[w]; off_base += sm.rtr.sh_wcnt[w]; }
    if (c > 0u) {
      uint32_t u = u_base + wrank, off = off_base + wprefix;
      t_slot[u] = (uint32_t)tid; t_base[u] = off; t_cnt[u] = c;
      uint32_t pos = off, e = (uint32_t)tid, nu_k = (uint32_t)nu;
      for (int p = 0; p < n; p++) {
        if (sm.rtr.sh_ids[p] == e) {
          t_tok[pos] = (uint32_t)p / nu_k;
          t_pair[pos] = (uint32_t)p;
          pos++;
        }
      }
    }
    if (tid == 0) l_moe_tasks.data[5 * n_ent] = nu_tot;
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  int64_t nu_tot = (int64_t)l_moe_tasks.data[5 * n_ent];

  // Phase 7: Persistent NVFP4 MoE Gate+Up over active unique experts ONLY (nu_tot * rtiles_gu items!)
  {
    int64_t rows = 2 * l_n_ff, rtiles = (rows + 63) >> 6;
    int64_t n_k64 = l_dim >> 6, qwords = l_dim >> 3;
    int g = lane >> 2, lt = lane & 3;
    for (int64_t it = cta; it < nu_tot * rtiles; it += grid_n) {
      int64_t t_idx = it / rtiles, r0 = (it % rtiles) * 64;
      int cnt = (int)__ldg(&t_cnt[t_idx]);
      if (cnt <= 0) continue;
      if (cnt > 16) cnt = 16;
      int64_t slot = (int64_t)__ldg(&t_slot[t_idx]);
      int64_t tbase = (int64_t)__ldg(&t_base[t_idx]);
      if (tid < 16) sm.moe.sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&t_tok[tbase + tid]) : -1;
      __syncthreads();
      float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
      int has1 = (cnt > 8) ? 1 : 0;
      int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
      const uint32_t * __restrict__ wp = l_gu_nv.data + slot * l_gu_tot_w;
      const uint32_t * __restrict__ wsp = l_gu_sc.data + slot * l_gu_tot_w;
      for (int64_t kt = 0; kt < n_k64; kt += 8) {
        int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
        int step_w = has1 ? 128 : 64;
        int tot_x = n_kb * step_w;
        for (int idx = tid; idx < tot_x; idx += 128) {
          int kl = idx / step_w, rem = idx % step_w;
          int c = rem >> 3, w = rem & 7;
          int64_t tk = sm.moe.sm_tok[c];
          sm.moe.sm_x[kl * 128 + c * 8 + w] = (tk >= 0) ? __ldg(&l_x_act.data[tk * qwords + (kt + kl) * 8 + w]) : 0u;
        }
        int tot_s = n_kb * 16;
        if (tid < tot_s) {
          int kl = tid >> 4, c = tid & 15;
          int64_t tk = sm.moe.sm_tok[c];
          sm.moe.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k64 + kt + kl]) : 0u;
        }
        __syncthreads();
        #pragma unroll 4
        for (int kl = 0; kl < n_kb; kl++) {
          int64_t k64 = kt + kl;
          uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
          if (gr0 < rows) { a0 = __ldg(&wp[gr0 * qwords + k64 * 8 + lt]); a2 = __ldg(&wp[gr0 * qwords + k64 * 8 + 4 + lt]); }
          if (gr1 < rows) { a1 = __ldg(&wp[gr1 * qwords + k64 * 8 + lt]); a3 = __ldg(&wp[gr1 * qwords + k64 * 8 + 4 + lt]); }
          uint32_t sfa = (grs < rows) ? __ldg(&wsp[grs * n_k64 + k64]) : 0u;
          ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3,
                              sm.moe.sm_x[kl * 128 + g * 8 + lt], sm.moe.sm_x[kl * 128 + g * 8 + 4 + lt],
                              sfa, sm.moe.sm_xs[kl * 16 + g]);
          if (has1) {
            ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                                sm.moe.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.moe.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                                sfa, sm.moe.sm_xs[kl * 16 + 8 + g]);
          }
        }
        __syncthreads();
      }
      int c0 = lt * 2, c1 = c0 + 1;
      if (gr0 < rows && c0 < cnt) l_moe_gu_out.data[(tbase + c0) * rows + gr0] = acc0[0] * l_nv_eff_sc;
      if (gr0 < rows && c1 < cnt) l_moe_gu_out.data[(tbase + c1) * rows + gr0] = acc0[1] * l_nv_eff_sc;
      if (gr1 < rows && c0 < cnt) l_moe_gu_out.data[(tbase + c0) * rows + gr1] = acc0[2] * l_nv_eff_sc;
      if (gr1 < rows && c1 < cnt) l_moe_gu_out.data[(tbase + c1) * rows + gr1] = acc0[3] * l_nv_eff_sc;
      if (has1) {
        int c2 = 8 + c0, c3 = c2 + 1;
        if (gr0 < rows && c2 < cnt) l_moe_gu_out.data[(tbase + c2) * rows + gr0] = acc1[0] * l_nv_eff_sc;
        if (gr0 < rows && c3 < cnt) l_moe_gu_out.data[(tbase + c3) * rows + gr0] = acc1[1] * l_nv_eff_sc;
        if (gr1 < rows && c2 < cnt) l_moe_gu_out.data[(tbase + c2) * rows + gr1] = acc1[2] * l_nv_eff_sc;
        if (gr1 < rows && c3 < cnt) l_moe_gu_out.data[(tbase + c3) * rows + gr1] = acc1[3] * l_nv_eff_sc;
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 8: SiTU * router_weight + NVFP4 pack (2 x 64-elem blocks per 128-thread CTA)
  {
    int64_t n_k64 = l_n_ff >> 6;
    int64_t tot_k64 = n_ent * n_k64;
    int64_t tot_pairs = (tot_k64 + 1) >> 1;
    float gs = (l_nv_gscale_x > 0.0f) ? l_nv_gscale_x : 1.0f;
    int grp = tid >> 6, gl = tid & 63;
    for (int64_t it = cta; it < tot_pairs; it += grid_n) {
      int64_t sub = it * 2 + grp;
      if (sub < tot_k64) {
        int64_t ent = sub / n_k64, k64 = sub % n_k64;
        float ew = l_moe_wts.data[t_pair[ent]];
        int64_t gu_base = ent * 2 * l_n_ff + k64 * 128;
        float g = l_moe_gu_out.data[gu_base + gl * 2 + 0];
        float u = l_moe_gu_out.data[gu_base + gl * 2 + 1];
        float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
        float act = l_situ_beta * tanhf(g / l_situ_beta) * sig;
        float up  = (l_situ_lb > 0.0f) ? (l_situ_lb * tanhf(u / l_situ_lb)) : u;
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
        if ((gl & 7) == 0) l_hid_nv.data[sub * 8 + (gl >> 3)] = e8;
        if ((gl & 15) == 0) sm.situ.sm_s[grp * 4 + (gl >> 4)] = sb;
      }
      __syncthreads();
      if (tid < 2) {
        int64_t sub_w = it * 2 + tid;
        if (sub_w < tot_k64) {
          l_hid_sc.data[sub_w] = sm.situ.sm_s[tid * 4 + 0] | (sm.situ.sm_s[tid * 4 + 1] << 8) |
                                 (sm.situ.sm_s[tid * 4 + 2] << 16) | (sm.situ.sm_s[tid * 4 + 3] << 24);
        }
      }
      __syncthreads();
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 9: Persistent NVFP4 MoE Down over active unique experts ONLY (nu_tot * rtiles_dn items!)
  {
    int64_t rtiles = (l_dim + 63) >> 6, n_k64 = l_n_ff >> 6, qwords = l_n_ff >> 3;
    int g = lane >> 2, lt = lane & 3;
    for (int64_t it = cta; it < nu_tot * rtiles; it += grid_n) {
      int64_t t_idx = it / rtiles, r0 = (it % rtiles) * 64;
      int cnt = (int)__ldg(&t_cnt[t_idx]);
      if (cnt <= 0) continue;
      if (cnt > 16) cnt = 16;
      int64_t slot = (int64_t)__ldg(&t_slot[t_idx]);
      int64_t tbase = (int64_t)__ldg(&t_base[t_idx]);
      float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
      int has1 = (cnt > 8) ? 1 : 0;
      int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
      const uint32_t * __restrict__ wp = l_dn_nv.data + slot * l_dn_tot_w;
      const uint32_t * __restrict__ wsp = l_dn_sc.data + slot * l_dn_tot_w;
      for (int64_t kt = 0; kt < n_k64; kt += 8) {
        int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
        int step_w = has1 ? 128 : 64;
        int tot_h = n_kb * step_w;
        for (int idx = tid; idx < tot_h; idx += 128) {
          int kl = idx / step_w, rem = idx % step_w;
          int c = rem >> 3, w = rem & 7;
          sm.moe.sm_x[kl * 128 + c * 8 + w] = (c < cnt) ? __ldg(&l_hid_nv.data[(tbase + c) * qwords + (kt + kl) * 8 + w]) : 0u;
        }
        int tot_s = n_kb * 16;
        if (tid < tot_s) {
          int kl = tid >> 4, c = tid & 15;
          sm.moe.sm_xs[kl * 16 + c] = (c < cnt) ? __ldg(&l_hid_sc.data[(tbase + c) * n_k64 + kt + kl]) : 0u;
        }
        __syncthreads();
        #pragma unroll 4
        for (int kl = 0; kl < n_kb; kl++) {
          int64_t k64 = kt + kl;
          uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
          if (gr0 < l_dim) { a0 = __ldg(&wp[gr0 * qwords + k64 * 8 + lt]); a2 = __ldg(&wp[gr0 * qwords + k64 * 8 + 4 + lt]); }
          if (gr1 < l_dim) { a1 = __ldg(&wp[gr1 * qwords + k64 * 8 + lt]); a3 = __ldg(&wp[gr1 * qwords + k64 * 8 + 4 + lt]); }
          uint32_t sfa = (grs < l_dim) ? __ldg(&wsp[grs * n_k64 + k64]) : 0u;
          ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3,
                              sm.moe.sm_x[kl * 128 + g * 8 + lt], sm.moe.sm_x[kl * 128 + g * 8 + 4 + lt],
                              sfa, sm.moe.sm_xs[kl * 16 + g]);
          if (has1) {
            ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                                sm.moe.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.moe.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                                sfa, sm.moe.sm_xs[kl * 16 + 8 + g]);
          }
        }
        __syncthreads();
      }
      int c0 = lt * 2, c1 = c0 + 1;
      if (gr0 < l_dim && c0 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c0]) * l_dim + gr0] = acc0[0] * l_nv_eff_sc;
      if (gr0 < l_dim && c1 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c1]) * l_dim + gr0] = acc0[1] * l_nv_eff_sc;
      if (gr1 < l_dim && c0 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c0]) * l_dim + gr1] = acc0[2] * l_nv_eff_sc;
      if (gr1 < l_dim && c1 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c1]) * l_dim + gr1] = acc0[3] * l_nv_eff_sc;
      if (has1) {
        int c2 = 8 + c0, c3 = c2 + 1;
        if (gr0 < l_dim && c2 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c2]) * l_dim + gr0] = acc1[0] * l_nv_eff_sc;
        if (gr0 < l_dim && c3 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c3]) * l_dim + gr0] = acc1[1] * l_nv_eff_sc;
        if (gr1 < l_dim && c2 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c2]) * l_dim + gr1] = acc1[2] * l_nv_eff_sc;
        if (gr1 < l_dim && c3 < cnt) l_moe_dn_out.data[(int64_t)__ldg(&t_pair[tbase + c3]) * l_dim + gr1] = acc1[3] * l_nv_eff_sc;
      }
    }
  }
  ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

  // Phase 10: MoE 8-way reduce + optional ablate_moe + ffn_post_conv + residual add
  {
    if (ablate_moe) {
      int64_t dir_off = (1 + ip_idx) * l_dim;
      for (int64_t tok = cta; tok < l_np; tok += grid_n) {
        int64_t ob = tok * l_dim;
        float sdot = 0.0f;
        for (int64_t c = tid; c < l_dim; c += 128) {
          int64_t pbase = (tok * l_n_used) * l_dim + c;
          float x3 = 0.0f;
          for (int64_t k = 0; k < l_n_used; k++) x3 += l_moe_dn_out.data[pbase + k * l_dim];
          sdot = __fmaf_rn(x3, __ldg(&l_ablate_dirs.data[dir_off + c]), sdot);
        }
        float along = ink_tc_reduce_sum_128(sdot, warp, lane, sm.ab.sm4);
        for (int64_t c = tid; c < l_dim; c += 128) {
          int64_t pbase = (tok * l_n_used) * l_dim + c;
          float x3 = 0.0f;
          for (int64_t k = 0; k < l_n_used; k++) x3 += l_moe_dn_out.data[pbase + k * l_dim];
          l_o_raw.data[ob + c] = x3 - along * __ldg(&l_ablate_dirs.data[dir_off + c]);
        }
        __syncthreads();
      }
      ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);
    }
    int64_t post_w_off = (int64_t)__ldg(&l_ldesc.data[24]);
    int64_t rg_d = (l_dim + 127) >> 7;
    float s5 = sqrtf(5.0f);
    for (int64_t it = cta; it < rg_d; it += grid_n) {
      int64_t c = it * 128 + tid;
      if (c < l_dim) {
        float x0 = l_conv_fo.data[c * 3 + 0], x1 = l_conv_fo.data[c * 3 + 1], x2 = l_conv_fo.data[c * 3 + 2];
        if (l_spec_rec != 0) {
          l_fo_bak.data[c * 3 + 0] = x0; l_fo_bak.data[c * 3 + 1] = x1; l_fo_bak.data[c * 3 + 2] = x2;
        }
        const float *wp = l_arena.data + post_w_off + c * 4;
        float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        for (int64_t b = 0; b < l_np; b++) {
          int64_t ci = b * l_dim + c;
          float x3 = 0.0f;
          if (ablate_moe) {
            x3 = l_o_raw.data[ci];
          } else if (l_n_used == 8) {
            int64_t pbase = (b * 8) * l_dim + c;
            float v0 = l_moe_dn_out.data[pbase + 0 * l_dim], v1 = l_moe_dn_out.data[pbase + 1 * l_dim];
            float v2 = l_moe_dn_out.data[pbase + 2 * l_dim], v3 = l_moe_dn_out.data[pbase + 3 * l_dim];
            float v4 = l_moe_dn_out.data[pbase + 4 * l_dim], v5 = l_moe_dn_out.data[pbase + 5 * l_dim];
            float v6 = l_moe_dn_out.data[pbase + 6 * l_dim], v7 = l_moe_dn_out.data[pbase + 7 * l_dim];
            x3 = (((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
          } else {
            int64_t pbase = (b * l_n_used) * l_dim + c;
            for (int64_t k = 0; k < l_n_used; k++) x3 += l_moe_dn_out.data[pbase + k * l_dim];
          }
          if (l_spec_rec != 0) l_fo_log.data[ci] = x3;
          float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
          l_cur.data[ci] = l_cur.data[ci] + (x3 + acc) / s5;
          x0 = x1; x1 = x2; x2 = x3;
        }
        l_conv_fo.data[c * 3 + 0] = x0; l_conv_fo.data[c * 3 + 1] = x1; l_conv_fo.data[c * 3 + 2] = x2;
      }
    }
  }
#else
  (void)coax_items; (void)l_dim; (void)l_np; (void)l_stack; (void)l_n_head; (void)l_n_q;
  (void)l_n_blocks; (void)l_has_msg; (void)l_spec_rec; (void)l_n_exp; (void)l_n_used; (void)l_n_ff;
  (void)l_gu_tot_w; (void)l_dn_tot_w; (void)l_rms_eps; (void)l_exp_scale; (void)l_situ_beta; (void)l_situ_lb;
  (void)l_nv_gscale_x; (void)l_nv_eff_sc; (void)l_ldesc; (void)l_arena;
  (void)l_attn_sk_o; (void)l_attn_sk_ms; (void)l_gate; (void)l_wo_mx; (void)l_wo_sc;
  (void)l_mv_part; (void)l_ablate_dirs; (void)l_o_raw; (void)l_conv_ao; (void)l_ao_log;
  (void)l_blocks; (void)l_cur; (void)l_messages; (void)l_norm_b2; (void)l_norm_buf;
  (void)l_ctrl_inv; (void)l_ctrl_gate_bf16; (void)l_x_act; (void)l_x_sc;
  (void)l_router_logits; (void)l_moe_ids; (void)l_moe_wts; (void)l_moe_tasks;
  (void)l_gu_nv; (void)l_gu_sc; (void)l_moe_gu_out; (void)l_hid_nv; (void)l_hid_sc;
  (void)l_dn_nv; (void)l_dn_sc; (void)l_moe_dn_out; (void)l_conv_fo; (void)l_fo_bak; (void)l_fo_log;
  (void)l_bar;
#endif
}

// Single-launch GPU-resident DSpark multi-step autoregressive MarkovHead (collapses 21 -> 1 node!).
extern "C" __global__ __launch_bounds__(128, 2) void ink_tc_coop_dspark_markov_chain(
    int64_t coax_items, int64_t l_nv, int64_t l_count, float l_cap,
    coax_v_u32 l_draft_toks, coax_v_f32 l_draft_probs,
    coax_v_u32 l_mw1_q, coax_v_u16 l_mw1_d,
    coax_v_u16 l_rnn_w_step, coax_v_f32 l_rnn_ctx, coax_v_u16 l_rnn_bias,
    coax_v_f32 l_st0, coax_v_f32 l_st1, coax_v_f32 l_latent,
    coax_v_u32 l_fold_q, coax_v_u16 l_fold_d, coax_v_f32 l_base_logits, coax_v_f32 l_fold_b,
    coax_v_f32 l_s1_m, coax_v_u32 l_s1_i, coax_v_f32 l_s1_s,
    coax_v_u32 l_bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t cta = (int64_t)blockIdx.x;
  int64_t grid_n = coax_items;
  if (cta >= grid_n || grid_n > 256 || l_nv <= 0 || l_count <= 0 || l_count > 7) return;
  __shared__ float sh_iq4[16];
  __shared__ union {
    struct {
      float tg_st[256];
      float tg_em[256];
      float sg[128];
      float sc[128];
      float so[128];
    } mk;
    struct {
      float lat[256];
      float pdot[128];
      float pm[16];
      uint32_t pi[16];
      float ps[16];
    } fd;
  } sm;
  int tid = (int)threadIdx.x;
  if (tid < 16) {
    float v = 113.0f;
    if (tid == 0) v = -127.0f; else if (tid == 1) v = -104.0f; else if (tid == 2) v = -83.0f; else if (tid == 3) v = -65.0f;
    else if (tid == 4) v = -49.0f; else if (tid == 5) v = -35.0f; else if (tid == 6) v = -22.0f; else if (tid == 7) v = -10.0f;
    else if (tid == 8) v = 1.0f; else if (tid == 9) v = 13.0f; else if (tid == 10) v = 25.0f; else if (tid == 11) v = 38.0f;
    else if (tid == 12) v = 53.0f; else if (tid == 13) v = 69.0f; else if (tid == 14) v = 89.0f;
    sh_iq4[tid] = v;
  }
  __syncthreads();
  uint32_t gen = ink_coop_bar_init(l_bar.data);
  int64_t chunk = (l_nv + grid_n - 1) / grid_n;
  int64_t lo = cta * chunk, hi = lo + chunk;
  if (hi > l_nv) hi = l_nv;
  int64_t n_el = (hi > lo) ? (hi - lo) : 0;
  int64_t steps = (n_el + 15) >> 4;
  int do_cap = (l_cap > 0.0f) ? 1 : 0;
  float inv_cap = do_cap ? (1.0f / l_cap) : 0.0f;

  for (int step = 0; step < (int)l_count; step++) {
    // Phase 1: Markov RNN step across CTAs 0..31 (8 rows per CTA -> 256 dims)
    if (cta < 32) {
      float *st_in  = (step & 1) ? l_st1.data : l_st0.data;
      float *st_out = (step & 1) ? l_st0.data : l_st1.data;
      int64_t pt = (int64_t)l_draft_toks.data[step];
      for (int pass = 0; pass < 2; pass++) {
        int i = tid + pass * 128;
        sm.mk.tg_st[i] = (step == 0) ? 0.0f : st_in[i];
        int b = i >> 5, loc = i & 31, byte_i = loc & 15;
        uint32_t w = __ldg(&l_mw1_q.data[(pt * 8 + b) * 4 + (byte_i >> 2)]);
        uint32_t by = (w >> (uint32_t)((byte_i & 3) * 8)) & 255u;
        uint32_t q = (loc < 16) ? (by & 15u) : (by >> 4);
        float dsc = ink_tc_f16_to_f32(__ldg(&l_mw1_d.data[pt * 8 + b]));
        sm.mk.tg_em[i] = dsc * sh_iq4[q];
      }
      __syncthreads();
      for (int grp = 0; grp < 2; grp++) {
        int loc = (tid >> 5), ln = tid & 31;
        int64_t idx = cta * 8 + grp * 4 + loc;
        int64_t rg = idx * 512, rc = (256 + idx) * 512, ro = (512 + idx) * 512;
        float g = 0.0f, c = 0.0f, o = 0.0f;
        int k0 = ln * 8;
        for (int dk = 0; dk < 8; dk++) {
          int k = k0 + dk;
          float xs = sm.mk.tg_st[k], xe = sm.mk.tg_em[k];
          float wgs = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rg + k]) << 16);
          float wge = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rg + 256 + k]) << 16);
          float wcs = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rc + k]) << 16);
          float wce = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rc + 256 + k]) << 16);
          float wos = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[ro + k]) << 16);
          float woe = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[ro + 256 + k]) << 16);
          g += wgs * xs + wge * xe;
          c += wcs * xs + wce * xe;
          o += wos * xs + woe * xe;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
          g += __shfl_xor_sync(0xFFFFFFFFu, g, off);
          c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
          o += __shfl_xor_sync(0xFFFFFFFFu, o, off);
        }
        if (ln == 0) {
          int64_t cb = (int64_t)step * 768;
          float bg = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[idx]) << 16);
          float bc = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[256 + idx]) << 16);
          float bo = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[512 + idx]) << 16);
          float gx = g + l_rnn_ctx.data[cb + idx] + bg;
          float gv = (gx >= 0.0f) ? (1.0f / (1.0f + expf(-gx))) : (expf(gx) / (1.0f + expf(gx)));
          float cv = ink_tc_tanh_exact(c + l_rnn_ctx.data[cb + 256 + idx] + bc);
          float ov = ink_tc_tanh_exact(o + l_rnn_ctx.data[cb + 512 + idx] + bo);
          st_out[idx] = gv * sm.mk.tg_st[idx] + (1.0f - gv) * cv;
          l_latent.data[idx] = ov;
        }
      }
      __syncthreads();
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

    // Phase 2: Fold logits stage 1 across ALL grid_n CTAs (8 threads/row, 16 rows/128t CTA)
    {
      sm.fd.lat[tid]       = l_latent.data[tid];
      sm.fd.lat[tid + 128] = l_latent.data[tid + 128];
      if (tid < 16) { sm.fd.pm[tid] = -1.0e30f; sm.fd.pi[tid] = 0u; sm.fd.ps[tid] = 0.0f; }
      __syncthreads();
      int64_t b_off = (int64_t)step * l_nv;
      int rg = tid >> 3, b = tid & 7;
      for (int64_t st = 0; st < steps; st++) {
        int64_t j = lo + st * 16 + rg;
        float pd = 0.0f;
        if (j < hi) {
          float s = 0.0f;
          int xb = b * 32;
          int64_t qb = (j * 8 + b) * 4;
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            uint32_t wd = __ldg(&l_fold_q.data[qb + k]);
            int xo = xb + k * 4;
            s += sh_iq4[wd & 15u] * sm.fd.lat[xo + 0] + sh_iq4[(wd >> 4) & 15u] * sm.fd.lat[xo + 16]
               + sh_iq4[(wd >> 8) & 15u] * sm.fd.lat[xo + 1] + sh_iq4[(wd >> 12) & 15u] * sm.fd.lat[xo + 17]
               + sh_iq4[(wd >> 16) & 15u] * sm.fd.lat[xo + 2] + sh_iq4[(wd >> 20) & 15u] * sm.fd.lat[xo + 18]
               + sh_iq4[(wd >> 24) & 15u] * sm.fd.lat[xo + 3] + sh_iq4[wd >> 28] * sm.fd.lat[xo + 19];
          }
          pd = ink_tc_f16_to_f32(__ldg(&l_fold_d.data[j * 8 + b])) * s;
        }
        sm.fd.pdot[tid] = pd;
        __syncthreads();
        if (tid < 16) {
          int64_t jw = lo + st * 16 + tid;
          if (jw < hi) {
            int pb = tid * 8;
            float dot = ((sm.fd.pdot[pb + 0] + sm.fd.pdot[pb + 1]) + (sm.fd.pdot[pb + 2] + sm.fd.pdot[pb + 3]))
                      + ((sm.fd.pdot[pb + 4] + sm.fd.pdot[pb + 5]) + (sm.fd.pdot[pb + 6] + sm.fd.pdot[pb + 7]));
            float v = __ldg(&l_base_logits.data[b_off + jw]) + __ldg(&l_fold_b.data[jw]) + dot;
            if (do_cap) v = l_cap * ink_tc_tanh_exact(v * inv_cap);
            float bm = sm.fd.pm[tid], bs = sm.fd.ps[tid];
            if (v > bm) {
              sm.fd.ps[tid] = (bs > 0.0f) ? (bs * expf(bm - v) + 1.0f) : 1.0f;
              sm.fd.pm[tid] = v;
              sm.fd.pi[tid] = (uint32_t)jw;
            } else {
              sm.fd.ps[tid] = bs + expf(v - bm);
            }
          }
        }
        __syncthreads();
      }
      if (tid == 0) {
        float gm = -1.0e30f; uint32_t gi = 0u;
        for (int t = 0; t < 16; t++) {
          if (sm.fd.pm[t] > gm || (sm.fd.pm[t] == gm && sm.fd.pi[t] < gi)) { gm = sm.fd.pm[t]; gi = sm.fd.pi[t]; }
        }
        float gs = 0.0f;
        for (int t = 0; t < 16; t++) if (sm.fd.ps[t] > 0.0f) gs += sm.fd.ps[t] * expf(sm.fd.pm[t] - gm);
        l_s1_m.data[cta] = gm; l_s1_i.data[cta] = gi; l_s1_s.data[cta] = gs;
      }
      __syncthreads();
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);

    // Phase 3: Stage 2 merge on CTA 0 -> draft_toks[step + 1], draft_probs[step]
    if (cta == 0 && tid == 0) {
      float gm = -1.0e30f; uint32_t gi = 0u;
      for (int64_t c = 0; c < grid_n; c++) {
        float m = l_s1_m.data[c]; uint32_t id = l_s1_i.data[c];
        if (m > gm || (m == gm && id < gi)) { gm = m; gi = id; }
      }
      float gs = 0.0f;
      for (int64_t c = 0; c < grid_n; c++) {
        float sv = l_s1_s.data[c];
        if (sv > 0.0f) gs += sv * expf(l_s1_m.data[c] - gm);
      }
      l_draft_toks.data[step + 1] = gi;
      l_draft_probs.data[step] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    }
    ink_coop_grid_sync(l_bar.data, (uint32_t)grid_n, gen);
  }
#else
  (void)coax_items; (void)l_nv; (void)l_count; (void)l_cap;
  (void)l_draft_toks; (void)l_draft_probs; (void)l_mw1_q; (void)l_mw1_d;
  (void)l_rnn_w_step; (void)l_rnn_ctx; (void)l_rnn_bias; (void)l_st0; (void)l_st1; (void)l_latent;
  (void)l_fold_q; (void)l_fold_d; (void)l_base_logits; (void)l_fold_b;
  (void)l_s1_m; (void)l_s1_i; (void)l_s1_s; (void)l_bar;
#endif
}

// ============================================================================
// RC-10 Box-2 High-Occupancy (4 CTAs/SM, 0 B spills) Fused Blackwell Kernels:
//   1. ink_tc120_nvfp4_moe_gu_situ_nb16 : Fused NVFP4 MoE GU + SiTU + NVFP4 pack
//   2. ink_tc120_mxfp8_moe_gu_situ_nb16 : Fused MXFP8 MoE GU + SiTU + MXFP8 pack (L0,L1,L22,L23)
//   3. ink_tc120_mxfp8_moe_dn_nb16      : Native sm_120a MXFP8 MoE Down (L0,L1,L22,L23)
//   4. ink_tc_ctrl_gate_bf16w_nb16_sk   : BF16-weight split-K recurrence gate (-50% DRAM)
//   5. ink_tc_ctrl_out_bf16w_mma        : BF16-weight direct BF16 MMA gate apply (-50% DRAM)
//   6. ink_tc_mix_msg_attn_ctrl_rms     : Fused messages[0..3] + attn mix + ctrl_inv
// ============================================================================

// 1. Fused NVFP4 MoE Gate+Up + SiTU * router_weight + NVFP4 hidden pack (0 DRAM roundtrip for moe_gu_out!)
//    Grid: n_entries * (l_n_ff / 64) CTAs. Each CTA computes 128 GU rows = 64 (g, u) pairs = 1 NVFP4 block-64.
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_nvfp4_moe_gu_situ_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols,
    float l_eff_scale, float l_beta, float l_lb, float l_gscale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_x_nv, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t rows = 2 * l_n_ff;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 63) != 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k64_ff = l_n_ff >> 6;
  int64_t t_idx = item / n_k64_ff, k64_ff = item % n_k64_ff;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  int64_t r_base = k64_ff * 128;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ int64_t sm_tok[16];
  __shared__ uint32_t sm_s[8];
  __shared__ union {
    struct {
      uint32_t sm_x[8 * 16 * 8];
      uint32_t sm_xs[8 * 16];
    } gemm;
    float sm_gu[16][128];
  } sm;

  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
  float bcc0[4] = {0,0,0,0}, bcc1[4] = {0,0,0,0};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t ar0 = r_base + warp * 16 + g, ar1 = ar0 + 8, ars = ar0 + ((lt & 1) << 3);
  int64_t br0 = ar0 + 64, br1 = br0 + 8, brs = br0 + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_nv.data + slot * l_exp_nv_words;
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k64; kt += 8) {
    int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
    int step_w = has1 ? 128 : 64;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_x[kl * 128 + c * 8 + w] = (tk >= 0) ? __ldg(&l_x_nv.data[tk * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 2
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint32_t xb0 = sm.gemm.sm_x[kl * 128 + g * 8 + lt];
      uint32_t xb1 = sm.gemm.sm_x[kl * 128 + g * 8 + 4 + lt];
      uint32_t sfb0 = sm.gemm.sm_xs[kl * 16 + g];
      uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
      if (ar0 < rows) { a0 = __ldg(&wp[ar0 * qwords + k64 * 8 + lt]); a2 = __ldg(&wp[ar0 * qwords + k64 * 8 + 4 + lt]); }
      if (ar1 < rows) { a1 = __ldg(&wp[ar1 * qwords + k64 * 8 + lt]); a3 = __ldg(&wp[ar1 * qwords + k64 * 8 + 4 + lt]); }
      uint32_t sfa = (ars < rows) ? __ldg(&wsp[ars * n_k64 + k64]) : 0u;
      ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3, xb0, xb1, sfa, sfb0);
      if (has1) {
        ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                            sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfa, sm.gemm.sm_xs[kl * 16 + 8 + g]);
      }
      uint32_t b0 = 0u, b2 = 0u, b1 = 0u, b3 = 0u;
      if (br0 < rows) { b0 = __ldg(&wp[br0 * qwords + k64 * 8 + lt]); b2 = __ldg(&wp[br0 * qwords + k64 * 8 + 4 + lt]); }
      if (br1 < rows) { b1 = __ldg(&wp[br1 * qwords + k64 * 8 + lt]); b3 = __ldg(&wp[br1 * qwords + k64 * 8 + 4 + lt]); }
      uint32_t sfb_w = (brs < rows) ? __ldg(&wsp[brs * n_k64 + k64]) : 0u;
      ink_sm120_mma_nvfp4(bcc0, b0, b1, b2, b3, xb0, xb1, sfb_w, sfb0);
      if (has1) {
        ink_sm120_mma_nvfp4(bcc1, b0, b1, b2, b3,
                            sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfb_w, sm.gemm.sm_xs[kl * 16 + 8 + g]);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  int rl0 = warp * 16 + g, rl1 = rl0 + 8;
  if (c0 < cnt) { sm.sm_gu[c0][rl0] = acc0[0] * l_eff_scale; sm.sm_gu[c0][rl1] = acc0[2] * l_eff_scale; sm.sm_gu[c0][64 + rl0] = bcc0[0] * l_eff_scale; sm.sm_gu[c0][64 + rl1] = bcc0[2] * l_eff_scale; }
  if (c1 < cnt) { sm.sm_gu[c1][rl0] = acc0[1] * l_eff_scale; sm.sm_gu[c1][rl1] = acc0[3] * l_eff_scale; sm.sm_gu[c1][64 + rl0] = bcc0[1] * l_eff_scale; sm.sm_gu[c1][64 + rl1] = bcc0[3] * l_eff_scale; }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) { sm.sm_gu[c2][rl0] = acc1[0] * l_eff_scale; sm.sm_gu[c2][rl1] = acc1[2] * l_eff_scale; sm.sm_gu[c2][64 + rl0] = bcc1[0] * l_eff_scale; sm.sm_gu[c2][64 + rl1] = bcc1[2] * l_eff_scale; }
    if (c3 < cnt) { sm.sm_gu[c3][rl0] = acc1[1] * l_eff_scale; sm.sm_gu[c3][rl1] = acc1[3] * l_eff_scale; sm.sm_gu[c3][64 + rl0] = bcc1[1] * l_eff_scale; sm.sm_gu[c3][64 + rl1] = bcc1[3] * l_eff_scale; }
  }
  __syncthreads();

  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
  int grp = tid >> 6, gl = tid & 63;
  for (int cb = 0; cb < cnt; cb += 2) {
    int c = cb + grp;
    if (c < cnt) {
      int64_t ent = tbase + c;
      float ew = __ldg(&l_wts.data[__ldg(&l_sorted_pair.data[ent])]);
      float gv = sm.sm_gu[c][gl * 2 + 0];
      float uv = sm.sm_gu[c][gl * 2 + 1];
      float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
      float act = l_beta * tanhf(gv / l_beta) * sig;
      float up  = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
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
      int64_t sub = ent * n_k64_ff + k64_ff;
      if ((gl & 7) == 0) l_out_nv.data[sub * 8 + (gl >> 3)] = e8;
      if ((gl & 15) == 0) sm_s[grp * 4 + (gl >> 4)] = sb;
    }
    __syncthreads();
    if (tid < 2 && (cb + tid) < cnt) {
      int64_t sub = (tbase + cb + tid) * n_k64_ff + k64_ff;
      l_out_sc.data[sub] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) |
                           (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
    __syncthreads();
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_beta; (void)l_lb; (void)l_gscale;
  (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_x_nv; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_wts;
  (void)l_out_nv; (void)l_out_sc;
#endif
}

// 2. Fused MXFP8 MoE Gate+Up + SiTU * router_weight + MXFP8 hidden pack (native sm_120a for Q8_0 MoE layers!)
//    Grid: n_entries * (l_n_ff / 128) CTAs. Each CTA computes 256 GU rows = 128 (g, u) pairs = 1 MXFP8 scale word.
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_moe_gu_situ_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols,
    float l_beta, float l_lb,
    int64_t l_exp_mx_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t rows = 2 * l_n_ff;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 127) != 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k128_ff = l_n_ff >> 7;
  int64_t t_idx = item / n_k128_ff, k128_ff = item % n_k128_ff;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t hid_qw = l_n_ff >> 2;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ int64_t sm_tok[16];
  __shared__ uint32_t sm_sc[16][4];
  __shared__ union {
    struct {
      uint32_t sm_x[2 * 16 * 32];
      uint32_t sm_xs[2 * 16];
    } gemm;
    float sm_gu[16][64];
  } sm;

  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  int has1 = (cnt > 8) ? 1 : 0;
  const uint32_t * __restrict__ wp = l_w_mx.data + slot * l_exp_mx_words;
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int q = 0; q < 4; q++) {
    int64_t r0 = k128_ff * 256 + q * 64;
    int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = gr0 + ((lt & 1) << 3);
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    for (int64_t kt = 0; kt < n_k128; kt += 2) {
      int n_kb = (int)((n_k128 - kt < 2) ? (n_k128 - kt) : 2);
      int step_w = has1 ? 512 : 256;
      int tot_x = n_kb * step_w;
      for (int idx = tid; idx < tot_x; idx += 128) {
        int kl = idx / step_w, rem = idx % step_w;
        int c = rem >> 5, w = rem & 31;
        int64_t tk = sm_tok[c];
        sm.gemm.sm_x[kl * 512 + c * 32 + w] = (tk >= 0) ? __ldg(&l_x_mx.data[tk * qwords + (kt + kl) * 32 + w]) : 0u;
      }
      int tot_s = n_kb * 16;
      if (tid < tot_s) {
        int kl = tid >> 4, c = tid & 15;
        int64_t tk = sm_tok[c];
        sm.gemm.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k128 + kt + kl]) : 0u;
      }
      __syncthreads();
      for (int kl = 0; kl < n_kb; kl++) {
        int64_t kb = kt + kl;
        uint32_t sfa = (grs < rows) ? __ldg(&wsp[grs * n_k128 + kb]) : 0u;
        uint32_t sfb0 = sm.gemm.sm_xs[kl * 16 + g];
        uint32_t sfb1 = has1 ? sm.gemm.sm_xs[kl * 16 + 8 + g] : 0u;
        auto step_k32 = [&](int sid) {
          int wo = sid * 8;
          uint32_t a0 = (gr0 < rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + lt]) : 0u;
          uint32_t a1 = (gr1 < rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + lt]) : 0u;
          uint32_t a2 = (gr0 < rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
          uint32_t a3 = (gr1 < rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
          uint32_t b0 = sm.gemm.sm_x[kl * 512 + g * 32 + wo + lt];
          uint32_t b1 = sm.gemm.sm_x[kl * 512 + g * 32 + wo + 4 + lt];
          if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
          else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
          else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
          else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
          if (has1) {
            uint32_t b2 = sm.gemm.sm_x[kl * 512 + (8 + g) * 32 + wo + lt];
            uint32_t b3 = sm.gemm.sm_x[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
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
    int c0 = lt * 2, c1 = c0 + 1;
    int rl0 = warp * 16 + g, rl1 = rl0 + 8;
    if (c0 < cnt) { sm.sm_gu[c0][rl0] = acc0[0]; sm.sm_gu[c0][rl1] = acc0[2]; }
    if (c1 < cnt) { sm.sm_gu[c1][rl0] = acc0[1]; sm.sm_gu[c1][rl1] = acc0[3]; }
    if (has1) {
      int c2 = 8 + c0, c3 = c2 + 1;
      if (c2 < cnt) { sm.sm_gu[c2][rl0] = acc1[0]; sm.sm_gu[c2][rl1] = acc1[2]; }
      if (c3 < cnt) { sm.sm_gu[c3][rl0] = acc1[1]; sm.sm_gu[c3][rl1] = acc1[3]; }
    }
    __syncthreads();
    for (int cb = 0; cb < cnt; cb += 4) {
      int c = cb + warp;
      if (c < cnt) {
        int64_t ent = tbase + c;
        float ew = __ldg(&l_wts.data[__ldg(&l_sorted_pair.data[ent])]);
        float gv = sm.sm_gu[c][lane * 2 + 0];
        float uv = sm.sm_gu[c][lane * 2 + 1];
        float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
        float act = l_beta * tanhf(gv / l_beta) * sig;
        float up  = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
        float yv  = act * up * ew;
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
        if ((lane & 3) == 0) {
          l_out_mx.data[ent * hid_qw + k128_ff * 32 + q * 8 + (lane >> 2)] = e4;
        }
        if (lane == 0) sm_sc[c][q] = sb;
      }
    }
    __syncthreads();
  }
  if (tid < cnt) {
    l_out_sc.data[(tbase + tid) * n_k128_ff + k128_ff] =
        sm_sc[tid][0] | (sm_sc[tid][1] << 8) | (sm_sc[tid][2] << 16) | (sm_sc[tid][3] << 24);
  }
  ink_sm120_pdl_launch();
#else
  (void)l_beta; (void)l_lb; (void)l_exp_mx_words; (void)l_exp_sc_words;
  (void)l_w_mx; (void)l_w_sc; (void)l_x_mx; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_wts;
  (void)l_out_mx; (void)l_out_sc;
#endif
}

// 3. Native sm_120a MXFP8 MoE Down projection for Q8_0 MoE layers (L0, L1, L22, L23)
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_moe_dn_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols,
    int64_t l_exp_mx_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_h_mx, coax_v_u32 l_h_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t t_idx = item / rtiles, r0 = (item % rtiles) * 64;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_h[2 * 16 * 32];
  __shared__ uint32_t sm_hs[2 * 16];
  float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = gr0 + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_mx.data + slot * l_exp_mx_words;
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k128; kt += 2) {
    int n_kb = (int)((n_k128 - kt < 2) ? (n_k128 - kt) : 2);
    int step_w = has1 ? 512 : 256;
    int tot_h = n_kb * step_w;
    for (int idx = tid; idx < tot_h; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 5, w = rem & 31;
      sm_h[kl * 512 + c * 32 + w] = (c < cnt) ? __ldg(&l_h_mx.data[(tbase + c) * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      sm_hs[kl * 16 + c] = (c < cnt) ? __ldg(&l_h_sc.data[(tbase + c) * n_k128 + kt + kl]) : 0u;
    }
    __syncthreads();
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t kb = kt + kl;
      uint32_t sfa = (grs < l_rows) ? __ldg(&wsp[grs * n_k128 + kb]) : 0u;
      uint32_t sfb0 = sm_hs[kl * 16 + g];
      uint32_t sfb1 = has1 ? sm_hs[kl * 16 + 8 + g] : 0u;
      auto step_k32 = [&](int sid) {
        int wo = sid * 8;
        uint32_t a0 = (gr0 < l_rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a1 = (gr1 < l_rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + lt]) : 0u;
        uint32_t a2 = (gr0 < l_rows) ? __ldg(&wp[gr0 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t a3 = (gr1 < l_rows) ? __ldg(&wp[gr1 * qwords + kb * 32 + wo + 4 + lt]) : 0u;
        uint32_t b0 = sm_h[kl * 512 + g * 32 + wo + lt];
        uint32_t b1 = sm_h[kl * 512 + g * 32 + wo + 4 + lt];
        if (sid == 0) ink_sm120_mma_mxfp8<0>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 1) ink_sm120_mma_mxfp8<1>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else if (sid == 2) ink_sm120_mma_mxfp8<2>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        else ink_sm120_mma_mxfp8<3>(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        if (has1) {
          uint32_t b2 = sm_h[kl * 512 + (8 + g) * 32 + wo + lt];
          uint32_t b3 = sm_h[kl * 512 + (8 + g) * 32 + wo + 4 + lt];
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
  int c0 = lt * 2, c1 = c0 + 1;
  if (gr0 < l_rows && c0 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows + gr0] = acc0[0];
  if (gr0 < l_rows && c1 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows + gr0] = acc0[1];
  if (gr1 < l_rows && c0 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows + gr1] = acc0[2];
  if (gr1 < l_rows && c1 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows + gr1] = acc0[3];
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (gr0 < l_rows && c2 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows + gr0] = acc1[0];
    if (gr0 < l_rows && c3 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows + gr0] = acc1[1];
    if (gr1 < l_rows && c2 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows + gr1] = acc1[2];
    if (gr1 < l_rows && c3 < cnt) l_out.data[(int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows + gr1] = acc1[3];
  }
  ink_sm120_pdl_launch();
#else
  (void)l_exp_mx_words; (void)l_exp_sc_words;
  (void)l_w_mx; (void)l_w_sc; (void)l_h_mx; (void)l_h_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_pair; (void)l_out;
#endif
}

// 4. BF16-weight split-K recurrence control gate (cuts ctrl_down DRAM traffic by 50%, 0-barrier float4 fast path!)
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_ctrl_gate_bf16w_nb16_sk(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_n_in,
    int64_t l_stack, int64_t l_flags, int64_t l_sk,
    int64_t l_off0, int64_t l_off1, int64_t l_off2,
    coax_v_u32 l_w_bf16, coax_v_f32 l_cur, coax_v_f32 l_msg,
    coax_v_f32 l_inv_in, coax_v_f32 l_part) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || (l_dim & 1) != 0 || l_np <= 0 || l_np > 256 || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_inv[32];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t per_t = l_n_in * 16 * l_sk;
  int64_t t_tile = item / per_t;
  int64_t it_loc = item % per_t;
  int64_t t0 = t_tile * 16;
  int64_t k_idx = it_loc % l_sk;
  int64_t rem_item = it_loc / l_sk;
  int64_t rg = rem_item & 15;
  int64_t cl = rem_item >> 4;
  int64_t r = rg * 4 + warp;
  int64_t swa = l_flags & 255, c0 = (l_flags >> 8) & 255;
  int64_t cb0 = ((swa != 0) ? 0 : cl) * l_stack;
  int64_t gb0 = (c0 + cl) * l_stack;
  int64_t w_off = (cl == 0) ? l_off0 : ((cl == 1) ? l_off1 : l_off2);
  int64_t wb = w_off + r * l_dim; // 2*l_dim bf16 elems = l_dim u32 words
  int64_t chunk = ((l_dim + l_sk - 1) / l_sk);
  if (chunk & 1) chunk++;
  int64_t i0 = k_idx * chunk, i1 = i0 + chunk;
  if (i1 > l_dim) i1 = l_dim;
  int n_np = (int)((l_np - t0 > 16) ? 16 : (l_np - t0));
  if (n_np <= 0) return;
  const int aligned4 = (((l_dim & 3) == 0) && ((l_stack & 3) == 0) && ((i0 & 3) == 0)) ? 1 : 0;

  if (n_np == 1) {
    const float inv_a = __ldg(&l_inv_in.data[(cl * l_np + t0) * 2 + 0]);
    const float inv_m = __ldg(&l_inv_in.data[(cl * l_np + t0) * 2 + 1]);
    const int64_t cbase = cb0 + t0 * l_dim;
    const int64_t gbase = gb0 + t0 * l_dim;
    float a0 = 0.0f;
    for (int64_t tile0 = i0; tile0 < i1; tile0 += 128) {
      int64_t gi0 = tile0 + (int64_t)lane * 4;
      if (aligned4 && gi0 + 3 < i1) {
        uint32_t wa_lo = __ldg(&l_w_bf16.data[wb + (gi0 >> 1)]);
        uint32_t wa_hi = __ldg(&l_w_bf16.data[wb + (gi0 >> 1) + 1]);
        uint32_t wm_lo = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1)]);
        uint32_t wm_hi = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1) + 1]);
        float4 av = __ldg((const float4 *)&l_cur.data[cbase + gi0]);
        float4 mv = __ldg((const float4 *)&l_msg.data[gbase + gi0]);
        float s0 = __fmaf_rn(__uint_as_float(wa_lo << 16), av.x * inv_a, __uint_as_float(wm_lo << 16) * (mv.x * inv_m))
                 + __fmaf_rn(__uint_as_float(wa_lo & 0xFFFF0000u), av.y * inv_a, __uint_as_float(wm_lo & 0xFFFF0000u) * (mv.y * inv_m));
        float s1 = __fmaf_rn(__uint_as_float(wa_hi << 16), av.z * inv_a, __uint_as_float(wm_hi << 16) * (mv.z * inv_m))
                 + __fmaf_rn(__uint_as_float(wa_hi & 0xFFFF0000u), av.w * inv_a, __uint_as_float(wm_hi & 0xFFFF0000u) * (mv.w * inv_m));
        a0 += (s0 + s1);
      } else {
        if (gi0 + 1 < i1) {
          uint32_t wa = __ldg(&l_w_bf16.data[wb + (gi0 >> 1)]);
          uint32_t wm = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1)]);
          float ax = __ldg(&l_cur.data[cbase + gi0]) * inv_a;
          float ay = __ldg(&l_cur.data[cbase + gi0 + 1]) * inv_a;
          float mx = __ldg(&l_msg.data[gbase + gi0]) * inv_m;
          float my = __ldg(&l_msg.data[gbase + gi0 + 1]) * inv_m;
          a0 += __fmaf_rn(__uint_as_float(wa << 16), ax, __uint_as_float(wm << 16) * mx)
              + __fmaf_rn(__uint_as_float(wa & 0xFFFF0000u), ay, __uint_as_float(wm & 0xFFFF0000u) * my);
        }
        if (gi0 + 3 < i1) {
          uint32_t wa = __ldg(&l_w_bf16.data[wb + (gi0 >> 1) + 1]);
          uint32_t wm = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1) + 1]);
          float ax = __ldg(&l_cur.data[cbase + gi0 + 2]) * inv_a;
          float ay = __ldg(&l_cur.data[cbase + gi0 + 3]) * inv_a;
          float mx = __ldg(&l_msg.data[gbase + gi0 + 2]) * inv_m;
          float my = __ldg(&l_msg.data[gbase + gi0 + 3]) * inv_m;
          a0 += __fmaf_rn(__uint_as_float(wa << 16), ax, __uint_as_float(wm << 16) * mx)
              + __fmaf_rn(__uint_as_float(wa & 0xFFFF0000u), ay, __uint_as_float(wm & 0xFFFF0000u) * my);
        }
      }
    }
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 8);
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2);
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
    if (lane == 0) {
      l_part.data[((k_idx * l_n_in + cl) * l_np + t0) * 64 + r] = a0;
    }
  } else {
    if (tid < 16) {
      sm_inv[tid]      = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + t0 + tid) * 2 + 0]) : 0.0f;
      sm_inv[16 + tid] = (tid < n_np) ? __ldg(&l_inv_in.data[(cl * l_np + t0 + tid) * 2 + 1]) : 0.0f;
    }
    __syncthreads();
    float acc[16] = {0.0f};
    for (int64_t tile0 = i0; tile0 < i1; tile0 += 128) {
      int64_t gi0 = tile0 + (int64_t)lane * 4;
      if (aligned4 && gi0 + 3 < i1) {
        uint32_t wa_lo = __ldg(&l_w_bf16.data[wb + (gi0 >> 1)]);
        uint32_t wa_hi = __ldg(&l_w_bf16.data[wb + (gi0 >> 1) + 1]);
        uint32_t wm_lo = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1)]);
        uint32_t wm_hi = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1) + 1]);
        float wa0 = __uint_as_float(wa_lo << 16), wa1 = __uint_as_float(wa_lo & 0xFFFF0000u);
        float wa2 = __uint_as_float(wa_hi << 16), wa3 = __uint_as_float(wa_hi & 0xFFFF0000u);
        float wm0 = __uint_as_float(wm_lo << 16), wm1 = __uint_as_float(wm_lo & 0xFFFF0000u);
        float wm2 = __uint_as_float(wm_hi << 16), wm3 = __uint_as_float(wm_hi & 0xFFFF0000u);
        #pragma unroll
        for (int t = 0; t < 16; t++) {
          if (t < n_np) {
            float inv_a = sm_inv[t], inv_m = sm_inv[16 + t];
            float4 av = __ldg((const float4 *)&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi0]);
            float4 mv = __ldg((const float4 *)&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi0]);
            float s0 = __fmaf_rn(wa0, av.x * inv_a, wm0 * (mv.x * inv_m))
                     + __fmaf_rn(wa1, av.y * inv_a, wm1 * (mv.y * inv_m));
            float s1 = __fmaf_rn(wa2, av.z * inv_a, wm2 * (mv.z * inv_m))
                     + __fmaf_rn(wa3, av.w * inv_a, wm3 * (mv.w * inv_m));
            acc[t] += (s0 + s1);
          }
        }
      } else {
        if (gi0 + 1 < i1) {
          uint32_t wa = __ldg(&l_w_bf16.data[wb + (gi0 >> 1)]);
          uint32_t wm = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1)]);
          float wa0 = __uint_as_float(wa << 16), wa1 = __uint_as_float(wa & 0xFFFF0000u);
          float wm0 = __uint_as_float(wm << 16), wm1 = __uint_as_float(wm & 0xFFFF0000u);
          #pragma unroll
          for (int t = 0; t < 16; t++) {
            if (t < n_np) {
              float inv_a = sm_inv[t], inv_m = sm_inv[16 + t];
              float ax = __ldg(&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi0]) * inv_a;
              float ay = __ldg(&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi0 + 1]) * inv_a;
              float mx = __ldg(&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi0]) * inv_m;
              float my = __ldg(&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi0 + 1]) * inv_m;
              acc[t] += __fmaf_rn(wa0, ax, wm0 * mx) + __fmaf_rn(wa1, ay, wm1 * my);
            }
          }
        }
        if (gi0 + 3 < i1) {
          uint32_t wa = __ldg(&l_w_bf16.data[wb + (gi0 >> 1) + 1]);
          uint32_t wm = __ldg(&l_w_bf16.data[wb + (l_dim >> 1) + (gi0 >> 1) + 1]);
          float wa0 = __uint_as_float(wa << 16), wa1 = __uint_as_float(wa & 0xFFFF0000u);
          float wm0 = __uint_as_float(wm << 16), wm1 = __uint_as_float(wm & 0xFFFF0000u);
          #pragma unroll
          for (int t = 0; t < 16; t++) {
            if (t < n_np) {
              float inv_a = sm_inv[t], inv_m = sm_inv[16 + t];
              float ax = __ldg(&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi0 + 2]) * inv_a;
              float ay = __ldg(&l_cur.data[cb0 + (t0 + (int64_t)t) * l_dim + gi0 + 3]) * inv_a;
              float mx = __ldg(&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi0 + 2]) * inv_m;
              float my = __ldg(&l_msg.data[gb0 + (t0 + (int64_t)t) * l_dim + gi0 + 3]) * inv_m;
              acc[t] += __fmaf_rn(wa0, ax, wm0 * mx) + __fmaf_rn(wa1, ay, wm1 * my);
            }
          }
        }
      }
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
          l_part.data[((k_idx * l_n_in + cl) * l_np + t0 + t) * 64 + r] = v;
        }
      }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_in; (void)l_stack; (void)l_flags; (void)l_off0; (void)l_off1; (void)l_off2;
  (void)l_w_bf16; (void)l_cur; (void)l_msg; (void)l_inv_in; (void)l_part;
#endif
}

// 5. BF16-weight direct Tensor Core control out (cuts ctrl_gain/forget DRAM by 50%, 0 FP32->BF16 cvts!)
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_ctrl_out_bf16w_mma(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stack, int64_t l_flags,
    int64_t l_gf0, int64_t l_gf1, int64_t l_gf2,
    coax_v_u32 l_w_bf16, coax_v_f32 l_cur, coax_v_f32 l_msg,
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

  float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0}, fa0[4] = {0,0,0,0}, fa1[4] = {0,0,0,0};
  int64_t rl = r0 + g, rh = rl + 8;

  #pragma unroll
  for (int bk = 0; bk < 4; bk++) {
    int kw = bk * 8 + lt;
    uint32_t fg0 = 0u, fg1 = 0u, fg2 = 0u, fg3 = 0u;
    uint32_t ff0 = 0u, ff1 = 0u, ff2 = 0u, ff3 = 0u;
    if (rl < l_dim) {
      fg0 = __ldg(&l_w_bf16.data[gbase + rl * 32 + kw]);
      fg2 = __ldg(&l_w_bf16.data[gbase + rl * 32 + kw + 4]);
      ff0 = __ldg(&l_w_bf16.data[fbase + rl * 32 + kw]);
      ff2 = __ldg(&l_w_bf16.data[fbase + rl * 32 + kw + 4]);
    }
    if (rh < l_dim) {
      fg1 = __ldg(&l_w_bf16.data[gbase + rh * 32 + kw]);
      fg3 = __ldg(&l_w_bf16.data[gbase + rh * 32 + kw + 4]);
      ff1 = __ldg(&l_w_bf16.data[fbase + rh * 32 + kw]);
      ff3 = __ldg(&l_w_bf16.data[fbase + rh * 32 + kw + 4]);
    }
    uint32_t fb0_0 = sm_gb[g][kw], fb0_1 = sm_gb[g][kw + 4];
    ink_tc_mma_bf16_16x8x16(ga0, fg0, fg1, fg2, fg3, fb0_0, fb0_1);
    ink_tc_mma_bf16_16x8x16(fa0, ff0, ff1, ff2, ff3, fb0_0, fb0_1);
    if (has1) {
      uint32_t fb1_0 = sm_gb[g + 8][kw], fb1_1 = sm_gb[g + 8][kw + 4];
      ink_tc_mma_bf16_16x8x16(ga1, fg0, fg1, fg2, fg3, fb1_0, fb1_1);
      ink_tc_mma_bf16_16x8x16(fa1, ff0, ff1, ff2, ff3, fb1_0, fb1_1);
    }
  }

  int64_t cb0 = ((swa != 0) ? 0 : cl) * l_stack;
  int64_t mb0 = (c0 + cl) * l_stack;
  int64_t ob0 = cl * l_stack;
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
  if (rl < l_dim) {
    if (tk0 < l_np) { int64_t off = tk0 * l_dim + rl; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[0]) * c + ink_tc_tanh_exact(ga0[0]) * m; }
    if (tk1 < l_np) { int64_t off = tk1 * l_dim + rl; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[1]) * c + ink_tc_tanh_exact(ga0[1]) * m; }
  }
  if (rh < l_dim) {
    if (tk0 < l_np) { int64_t off = tk0 * l_dim + rh; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[2]) * c + ink_tc_tanh_exact(ga0[2]) * m; }
    if (tk1 < l_np) { int64_t off = tk1 * l_dim + rh; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa0[3]) * c + ink_tc_tanh_exact(ga0[3]) * m; }
  }
  if (has1) {
    int64_t tk2 = t0 + 8 + lt * 2, tk3 = tk2 + 1;
    if (rl < l_dim) {
      if (tk2 < l_np) { int64_t off = tk2 * l_dim + rl; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[0]) * c + ink_tc_tanh_exact(ga1[0]) * m; }
      if (tk3 < l_np) { int64_t off = tk3 * l_dim + rl; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[1]) * c + ink_tc_tanh_exact(ga1[1]) * m; }
    }
    if (rh < l_dim) {
      if (tk2 < l_np) { int64_t off = tk2 * l_dim + rh; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[2]) * c + ink_tc_tanh_exact(ga1[2]) * m; }
      if (tk3 < l_np) { int64_t off = tk3 * l_dim + rh; float c = l_cur.data[cb0 + off], m = l_msg.data[mb0 + off]; l_out.data[ob0 + off] = c - ink_tc_tanh_exact(fa1[3]) * c + ink_tc_tanh_exact(ga1[3]) * m; }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_stack; (void)l_flags; (void)l_gf0; (void)l_gf1; (void)l_gf2;
  (void)l_w_bf16; (void)l_cur; (void)l_msg; (void)l_gate_bf16; (void)l_out;
#endif
}

// 6. Fused messages[0..3] mix + attn inp3 mix + ctrl_inv (collapses 2 launches -> 1 on pass>0, 0 grid_sync!)
//    Grid: (4 + nq) * np CTAs. items [0..4*np) compute messages + inv_m; items [4*np..(4+nq)*np) compute inp3 + inv_c.
extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_mix_msg_attn_ctrl_rms(
    int64_t coax_items, int64_t l_dim, int64_t l_n_blocks, int64_t l_bank_n_blocks,
    int64_t l_nq, int64_t l_np, int64_t l_stride,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_q_att,
    coax_v_f32 l_bank_blk, coax_v_f32 l_bank_out, coax_v_f32 l_q_msg,
    coax_v_f32 l_messages, coax_v_f32 l_inp3, coax_v_f32 l_inv_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || l_np <= 0) return;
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
  int is_msg = (item < 4 * l_np) ? 1 : 0;
  int64_t tok, qi;
  if (is_msg) {
    qi = item / l_np;
    tok = item % l_np;
    ink_tc_mix_256_impl(tid, l_dim, l_bank_n_blocks, l_stride, tok * l_dim, qi * l_dim,
                        l_bank_blk.data, l_bank_out.data, l_q_msg.data,
                        pss, pss, pdq, mss, mdq, invs, scores, coef);
  } else {
    int64_t rem = item - 4 * l_np;
    qi = rem / l_np;
    tok = rem % l_np;
    ink_tc_mix_256_impl(tid, l_dim, l_n_blocks, l_stride, tok * l_dim, qi * l_dim,
                        l_blocks.data, l_cur.data, l_q_att.data,
                        pss, pss, pdq, mss, mdq, invs, scores, coef);
  }
  int64_t ob = qi * l_stride + tok * l_dim;
  float *dst = is_msg ? l_messages.data : l_inp3.data;
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) {
      float v = pss[i];
      dst[ob + i] = v;
      ss = __fmaf_rn(v, v, ss);
    }
  }
  if (!is_msg || qi < 3) {
    pdq[tid] = ss;
    __syncthreads();
    if (tid < 16) {
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
      mss[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) tot += mss[j];
      float inv_v = 1.0f / sqrtf(tot / (float)l_dim + 0.000001f);
      if (is_msg) {
        l_inv_out.data[(qi * l_np + tok) * 2 + 1] = inv_v;
      } else if (l_nq == 3) {
        l_inv_out.data[(qi * l_np + tok) * 2 + 0] = inv_v;
      } else {
        l_inv_out.data[(0 * l_np + tok) * 2 + 0] = inv_v;
        l_inv_out.data[(1 * l_np + tok) * 2 + 0] = inv_v;
        l_inv_out.data[(2 * l_np + tok) * 2 + 0] = inv_v;
      }
    }
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_n_blocks; (void)l_bank_n_blocks; (void)l_nq; (void)l_stride;
  (void)l_blocks; (void)l_cur; (void)l_q_att; (void)l_bank_blk; (void)l_bank_out; (void)l_q_msg;
  (void)l_messages; (void)l_inp3; (void)l_inv_out;
#endif
}

// 7. Parallel K & V shortconv + clip/RMSNorm + FP8/FP16 KV store for nb = 1..32 (2 * n_head_kv CTAs!)
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_kv_nb32(
    int64_t coax_items, int64_t l_n_kv, int64_t l_np, int64_t l_kv_flags,
    int64_t l_pos_arg, int64_t l_kv_cap, int64_t l_log_cap,
    float l_qk_clip, float l_rms_eps,
    coax_v_f32 l_k_raw, coax_v_f32 l_v_raw,
    coax_v_f32 l_kw, coax_v_f32 l_vw,
    coax_v_f32 l_kdyn, coax_v_f32 l_vdyn,
    coax_v_f32 l_conv_k, coax_v_f32 l_conv_v,
    coax_v_f32 l_raw_log,
    coax_v_u16 l_kv_k, coax_v_u16 l_kv_v,
    coax_v_u32 l_dev_pos,
    coax_v_u32 l_tree) {
  int64_t it = (int64_t)blockIdx.x;
  if (it >= coax_items || l_n_kv <= 0 || l_np <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm4[4];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int64_t n_hkv = l_n_kv >> 7;
  int is_v = (it >= n_hkv) ? 1 : 0;
  int64_t kh = is_v ? (it - n_hkv) : it;
  int64_t c = kh * 128 + tid;
  int64_t epos = (l_pos_arg < 0) ? (int64_t)l_dev_pos.data[0] : l_pos_arg;
  int dyn = (int)(l_kv_flags & 1);
  int kv_fp8 = (int)((l_kv_flags >> 1) & 1);
  int do_log = (int)((l_kv_flags >> 2) & 1);
  int tree_on = (int)((l_kv_flags >> 3) & 1);
  float inv_div = dyn ? (1.0f / sqrtf(9.0f)) : (1.0f / sqrtf(5.0f));
  float *hist_p = is_v ? l_conv_v.data : l_conv_k.data;
  const float *cw_p = is_v ? l_vw.data : l_kw.data;
  const float *raw_p = is_v ? l_v_raw.data : l_k_raw.data;
  const float *dyn_p = is_v ? l_vdyn.data : l_kdyn.data;
  uint16_t *kv_p = is_v ? l_kv_v.data : l_kv_k.data;
  int64_t log_base = is_v ? (l_log_cap * l_n_kv) : 0;
  float h0 = hist_p[c * 3 + 0], h1 = hist_p[c * 3 + 1], h2 = hist_p[c * 3 + 2];
  float x0 = h0, x1 = h1, x2 = h2;
  float w0 = cw_p[c * 4 + 0], w1 = cw_p[c * 4 + 1], w2 = cw_p[c * 4 + 2], w3 = cw_p[c * 4 + 3];
  const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
  const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
  const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
  for (int64_t b = 0; b < l_np; b++) {
    float x3 = raw_p[b * l_n_kv + c];
    if (do_log) l_raw_log.data[log_base + b * l_n_kv + c] = x3;
    if (tree_on) {
      int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
      x2 = (a1 >= 0) ? raw_p[(int64_t)a1 * l_n_kv + c] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
      x1 = (a2 >= 0) ? raw_p[(int64_t)a2 * l_n_kv + c] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
      x0 = (a3 >= 0) ? raw_p[(int64_t)a3 * l_n_kv + c] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
    }
    float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
    if (dyn) {
      int64_t db = (b * n_hkv + kh) * 4;
      acc += dyn_p[db + 0] * x3 + dyn_p[db + 1] * x2 + dyn_p[db + 2] * x1 + dyn_p[db + 3] * x0;
    }
    float y = (x3 + acc) * inv_div;
    if (!tree_on) { x0 = x1; x1 = x2; x2 = x3; }
    float tot = ink_tc_reduce_sum_128(y * y, warp, lane, sm4);
    float yv;
    if (!is_v) {
      float fac = l_qk_clip / (sqrtf(tot) + 0.000001f);
      if (fac > 1.0f) fac = 1.0f;
      yv = y * fac;
    } else {
      yv = y / sqrtf(tot / 128.0f + l_rms_eps);
    }
    int64_t slot = (epos + b) % l_kv_cap;
    if (kv_fp8) {
#if INK_SM120A_ENABLED
      float yv_hi = __shfl_down_sync(0xFFFFFFFFu, yv, 1);
      if ((tid & 1) == 0) {
        kv_p[slot * (l_n_kv >> 1) + kh * 64 + (tid >> 1)] = ink_sm120_cvt_f32x2_e4m3x2(yv, yv_hi);
      }
#endif
    } else {
      uint16_t h16;
      asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h16) : "f"(yv));
      kv_p[slot * l_n_kv + c] = h16;
    }
    __syncthreads();
  }
  if (!tree_on) {
    hist_p[c * 3 + 0] = x0; hist_p[c * 3 + 1] = x1; hist_p[c * 3 + 2] = x2;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_kv_flags; (void)l_pos_arg; (void)l_kv_cap; (void)l_log_cap; (void)l_qk_clip; (void)l_rms_eps;
  (void)l_k_raw; (void)l_v_raw; (void)l_kw; (void)l_vw; (void)l_kdyn; (void)l_vdyn;
  (void)l_conv_k; (void)l_conv_v; (void)l_raw_log; (void)l_kv_k; (void)l_kv_v; (void)l_dev_pos; (void)l_tree;
#endif
}

// 8. 256-thread/CTA shortconv rewind supporting parameterized l_log_cap (16 or 32)
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_conv_rewind_all_32(
    int64_t coax_items, int64_t l_n_slots, int64_t l_n_kv, int64_t l_d, int64_t l_got, int64_t l_log_cap,
    coax_v_f32 l_bak, coax_v_f32 l_raw_log, coax_v_f32 l_conv_all) {
  int64_t item = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
  int64_t slot_ch = 2 * l_n_kv + 2 * l_d;
  if (item >= l_n_slots * slot_ch || (int64_t)blockIdx.x >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t il = item / slot_ch;
  int64_t loc = item % slot_ch;
  int64_t h0 = (il * slot_ch + loc) * 3;
  int64_t rslot = il * l_log_cap * slot_ch;
  int64_t ch_dim, rbase, c;
  if (loc < l_n_kv) {
    ch_dim = l_n_kv; rbase = rslot; c = loc;
  } else if (loc < 2 * l_n_kv) {
    ch_dim = l_n_kv; rbase = rslot + l_log_cap * l_n_kv; c = loc - l_n_kv;
  } else if (loc < 2 * l_n_kv + l_d) {
    ch_dim = l_d; rbase = rslot + 2 * l_log_cap * l_n_kv; c = loc - 2 * l_n_kv;
  } else {
    ch_dim = l_d; rbase = rslot + 2 * l_log_cap * l_n_kv + l_log_cap * l_d; c = loc - 2 * l_n_kv - l_d;
  }
  if (l_got >= 3) {
    l_conv_all.data[h0 + 0] = l_raw_log.data[rbase + (l_got - 3) * ch_dim + c];
    l_conv_all.data[h0 + 1] = l_raw_log.data[rbase + (l_got - 2) * ch_dim + c];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + (l_got - 1) * ch_dim + c];
  } else if (l_got == 2) {
    l_conv_all.data[h0 + 0] = l_bak.data[h0 + 2];
    l_conv_all.data[h0 + 1] = l_raw_log.data[rbase + c];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + ch_dim + c];
  } else {
    l_conv_all.data[h0 + 0] = l_bak.data[h0 + 1];
    l_conv_all.data[h0 + 1] = l_bak.data[h0 + 2];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + c];
  }
#else
  (void)l_got; (void)l_log_cap; (void)l_bak; (void)l_raw_log; (void)l_conv_all;
#endif
}

// ============================================================================
// RC-10C (psionic#1258): High-Occupancy sm_120a Half-Tile & 1-Warp Kernels
//   1. ink_tc120_nvfp4_moe_gu_situ_32_nb16 : 32-pair (64-row) MoE GU+SiTU+NVFP4 (2x CTAs, 1/2 regs, 0 syncthreads in epilogue)
//   2. ink_tc120_nvfp4_moe_dn_32_nb16      : 32-row (2-warp, 64t) NVFP4 MoE Down (2x CTAs)
//   3. ink_tc120_mxfp8_proj_32_nb16        : 32-row (2-warp, 64t) MXFP8 QKV multi-proj (row-major fallback)
//   4. ink_tc120_mxfp8_swizzle_16          : Load-time 16-row MMA-coalesced uint4 MXFP8 weight + scale swizzle
//   5. ink_tc120_mxfp8_proj_swz_16_nb16    : 16-row (1-warp, 32t) uint4-coalesced MMA MXFP8 QKV multi-proj (nb = 1..128+)
//   6. ink_tc120_mxfp8_gemm_swz_16_sk      : 16-row (1-warp, 32t) uint4-coalesced MMA MXFP8 split-K O_proj (nb = 1..128+)
//   7. ink_tc_sk_reduce_dot_nb32           : 36-CTA parallel split-K reduce + partial ablate dot (nb = 1..32)
//   8. ink_tc_attn_post_ablate_nb32        : 36-CTA parallel ablate_attn + post_conv + residual (nb = 1..32)
//   9. ink_tc120_nvfp4_swizzle_16          : Load-time 16-row MMA-coalesced uint4 NVFP4 expert weight + scale swizzle
//  10. ink_tc120_nvfp4_moe_gu_situ_swz_nb16: 32-pair (128t) uint4-coalesced NVFP4 MoE GU+SiTU+NVFP4-pack
//  11. ink_tc120_nvfp4_moe_dn_swz_16_nb16  : 16-row (1-warp, 32t) uint4-coalesced NVFP4 MoE Down (0 syncthreads)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_nvfp4_moe_gu_situ_32_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols,
    float l_eff_scale, float l_beta, float l_lb, float l_gscale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_x_nv, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t rows = 2 * l_n_ff;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 63) != 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k32_ff = l_n_ff >> 5;
  int64_t t_idx = item / n_k32_ff, k32_ff = item % n_k32_ff;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  int64_t r_base = k32_ff * 64;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ int64_t sm_tok[16];
  __shared__ union {
    struct {
      uint32_t sm_x[8 * 16 * 8];
      uint32_t sm_xs[8 * 16];
    } gemm;
    float sm_gu[16][64];
  } sm;

  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t ar0 = r_base + warp * 16 + g, ar1 = ar0 + 8, ars = ar0 + ((lt & 1) << 3);
  const uint32_t * __restrict__ wp = l_w_nv.data + slot * l_exp_nv_words;
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k64; kt += 8) {
    int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
    int step_w = has1 ? 128 : 64;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_x[kl * 128 + c * 8 + w] = (tk >= 0) ? __ldg(&l_x_nv.data[tk * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 4
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
      if (ar0 < rows) { a0 = __ldg(&wp[ar0 * qwords + k64 * 8 + lt]); a2 = __ldg(&wp[ar0 * qwords + k64 * 8 + 4 + lt]); }
      if (ar1 < rows) { a1 = __ldg(&wp[ar1 * qwords + k64 * 8 + lt]); a3 = __ldg(&wp[ar1 * qwords + k64 * 8 + 4 + lt]); }
      uint32_t sfa = (ars < rows) ? __ldg(&wsp[ars * n_k64 + k64]) : 0u;
      ink_sm120_mma_nvfp4(acc0, a0, a1, a2, a3,
                          sm.gemm.sm_x[kl * 128 + g * 8 + lt], sm.gemm.sm_x[kl * 128 + g * 8 + 4 + lt],
                          sfa, sm.gemm.sm_xs[kl * 16 + g]);
      if (has1) {
        ink_sm120_mma_nvfp4(acc1, a0, a1, a2, a3,
                            sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfa, sm.gemm.sm_xs[kl * 16 + 8 + g]);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  int rl0 = warp * 16 + g, rl1 = rl0 + 8;
  if (c0 < cnt) { sm.sm_gu[c0][rl0] = acc0[0] * l_eff_scale; sm.sm_gu[c0][rl1] = acc0[2] * l_eff_scale; }
  if (c1 < cnt) { sm.sm_gu[c1][rl0] = acc0[1] * l_eff_scale; sm.sm_gu[c1][rl1] = acc0[3] * l_eff_scale; }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) { sm.sm_gu[c2][rl0] = acc1[0] * l_eff_scale; sm.sm_gu[c2][rl1] = acc1[2] * l_eff_scale; }
    if (c3 < cnt) { sm.sm_gu[c3][rl0] = acc1[1] * l_eff_scale; sm.sm_gu[c3][rl1] = acc1[3] * l_eff_scale; }
  }
  __syncthreads();

  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
  uint16_t *sc16 = (uint16_t *)l_out_sc.data;
  for (int cb = 0; cb < cnt; cb += 4) {
    int c = cb + warp;
    if (c < cnt) {
      int64_t ent = tbase + c;
      float ew = __ldg(&l_wts.data[__ldg(&l_sorted_pair.data[ent])]);
      float gv = sm.sm_gu[c][lane * 2 + 0];
      float uv = sm.sm_gu[c][lane * 2 + 1];
      float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
      float act = l_beta * tanhf(gv / l_beta) * sig;
      float up  = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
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
      int64_t sub32 = ent * n_k32_ff + k32_ff;
      if ((lane & 7) == 0) l_out_nv.data[sub32 * 4 + (lane >> 3)] = e8;
      uint32_t sb_hi = __shfl_down_sync(0xFFFFFFFFu, sb, 16);
      if (lane == 0) sc16[sub32] = (uint16_t)((sb & 0xFFu) | ((sb_hi & 0xFFu) << 8));
    }
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_beta; (void)l_lb; (void)l_gscale;
  (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_x_nv; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_wts;
  (void)l_out_nv; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc120_nvfp4_moe_dn_32_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, float l_eff_scale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_h_nv, coax_v_u32 l_h_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles = (l_rows + 31) >> 5;
  int64_t t_idx = item / rtiles, r0 = (item % rtiles) * 32;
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
    for (int idx = tid; idx < tot_h; idx += 64) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      sm_h[kl * 128 + c * 8 + w] = (c < cnt) ? __ldg(&l_h_nv.data[(tbase + c) * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    for (int idx = tid; idx < tot_s; idx += 64) {
      int kl = idx >> 4, c = idx & 15;
      sm_hs[kl * 16 + c] = (c < cnt) ? __ldg(&l_h_sc.data[(tbase + c) * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 4
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
      if (gr0 < l_rows) { a0 = __ldg(&wp[gr0 * qwords + k64 * 8 + lt]); a2 = __ldg(&wp[gr0 * qwords + k64 * 8 + 4 + lt]); }
      if (gr1 < l_rows) { a1 = __ldg(&wp[gr1 * qwords + k64 * 8 + lt]); a3 = __ldg(&wp[gr1 * qwords + k64 * 8 + 4 + lt]); }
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

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc120_mxfp8_proj_32_nb16(
    int64_t coax_items, int64_t l_n_mats, int64_t l_rtiles_total, int64_t l_rows_all,
    int64_t l_cols, int64_t l_tokens, int64_t l_stack_mx, int64_t l_stack_sc,
    coax_v_u32 l_desc, coax_v_u32 l_w_words, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rtiles_total <= 0 || l_tokens <= 0 || l_tokens > 32 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  (void)l_rows_all;
  int64_t rtiles2 = l_rtiles_total * 2;
  int64_t t_tile = item / rtiles2;
  uint32_t sub = (uint32_t)(item % rtiles2);
  uint32_t rt = sub >> 1;
  int64_t half = (int64_t)(sub & 1u);
  int64_t t0 = t_tile * 16;
  int64_t tn = l_tokens - t0;
  if (tn > 16) tn = 16;
  if (tn <= 0) return;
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
  int64_t out0  = (int64_t)__ldg(&l_desc.data[at + 5u]);
  int64_t r0    = (int64_t)(rt - first) * 64 + half * 32;
  if (r0 >= nr) return;
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_x[2 * 16 * 32];
  __shared__ uint32_t sm_xs[2 * 16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (tn > 8) ? 1 : 0;
  int64_t gr0 = r0 + warp * 16 + g, gr1 = gr0 + 8, grs = r0 + warp * 16 + g + ((lt & 1) << 3);
  int64_t xmb = sel * l_stack_mx, xsb = sel * l_stack_sc;
  const uint32_t * __restrict__ wp = l_w_words.data;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k128; kt += 2) {
    int n_kb = (int)((n_k128 - kt < 2) ? (n_k128 - kt) : 2);
    int step_w = has1 ? 512 : 256;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 64) {
      int kl = idx / step_w, rem = idx % step_w;
      int tk = rem >> 5, w = rem & 31;
      sm_x[kl * 512 + tk * 32 + w] = (tk < tn) ? __ldg(&l_x_mx.data[xmb + (t0 + tk) * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, tk = tid & 15;
      sm_xs[kl * 16 + tk] = (tk < tn) ? __ldg(&l_x_sc.data[xsb + (t0 + tk) * n_k128 + kt + kl]) : 0u;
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
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
  if (gr0 < nr && tk0 < l_tokens) l_out.data[out0 + tk0 * nr + gr0] = acc0[0];
  if (gr0 < nr && tk1 < l_tokens) l_out.data[out0 + tk1 * nr + gr0] = acc0[1];
  if (gr1 < nr && tk0 < l_tokens) l_out.data[out0 + tk0 * nr + gr1] = acc0[2];
  if (gr1 < nr && tk1 < l_tokens) l_out.data[out0 + tk1 * nr + gr1] = acc0[3];
  if (has1) {
    int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
    if (gr0 < nr && tk2 < l_tokens) l_out.data[out0 + tk2 * nr + gr0] = acc1[0];
    if (gr0 < nr && tk3 < l_tokens) l_out.data[out0 + tk3 * nr + gr0] = acc1[1];
    if (gr1 < nr && tk2 < l_tokens) l_out.data[out0 + tk2 * nr + gr1] = acc1[2];
    if (gr1 < nr && tk3 < l_tokens) l_out.data[out0 + tk3 * nr + gr1] = acc1[3];
  }
  ink_sm120_pdl_launch();
#else
  (void)l_n_mats; (void)l_rows_all; (void)l_stack_mx; (void)l_stack_sc;
  (void)l_desc; (void)l_w_words; (void)l_x_mx; (void)l_x_sc; (void)l_out;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_swizzle_16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols,
    coax_v_u32 l_src_mx, coax_v_u32 l_src_sc, coax_v_u32 l_dst_mx, coax_v_u32 l_dst_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t r16 = item / n_k128, kb = item % n_k128;
  int tid = (int)threadIdx.x, sid = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  int64_t r0 = r16 * 16;
  int64_t gr0 = r0 + g, gr1 = gr0 + 8;
  int wo = sid * 8;
  uint32_t a0 = (gr0 < l_rows) ? l_src_mx.data[gr0 * qwords + kb * 32 + wo + lt]     : 0u;
  uint32_t a1 = (gr1 < l_rows) ? l_src_mx.data[gr1 * qwords + kb * 32 + wo + lt]     : 0u;
  uint32_t a2 = (gr0 < l_rows) ? l_src_mx.data[gr0 * qwords + kb * 32 + wo + 4 + lt] : 0u;
  uint32_t a3 = (gr1 < l_rows) ? l_src_mx.data[gr1 * qwords + kb * 32 + wo + 4 + lt] : 0u;
  uint4 *dst4 = (uint4 *)l_dst_mx.data;
  dst4[((r16 * n_k128 + kb) * 4 + sid) * 32 + lane] = make_uint4(a0, a1, a2, a3);
  if (sid == 0 && lane < 16) {
    int64_t gr = r0 + lane;
    l_dst_sc.data[(r16 * n_k128 + kb) * 16 + lane] = (gr < l_rows) ? l_src_sc.data[gr * n_k128 + kb] : 0u;
  }
#else
  (void)l_src_mx; (void)l_src_sc; (void)l_dst_mx; (void)l_dst_sc;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc120_mxfp8_proj_swz_16_nb16(
    int64_t coax_items, int64_t l_n_mats, int64_t l_rtiles_total, int64_t l_rows_all,
    int64_t l_cols, int64_t l_tokens, int64_t l_stack_mx, int64_t l_stack_sc,
    coax_v_u32 l_desc, coax_v_u32 l_w_words, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rtiles_total <= 0 || l_tokens <= 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  (void)l_rows_all;
  __shared__ uint32_t sm_x[16 * 32];
  __shared__ uint32_t sm_xs[16];
  int64_t rtiles4 = l_rtiles_total * 4;
  int64_t t_tile = item / rtiles4;
  uint32_t sub = (uint32_t)(item % rtiles4);
  uint32_t rt = sub >> 2;
  int64_t qtr = (int64_t)(sub & 3u);
  int64_t t0 = t_tile * 16;
  int64_t tn = l_tokens - t0;
  if (tn > 16) tn = 16;
  if (tn <= 0) return;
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
  int64_t out0  = (int64_t)__ldg(&l_desc.data[at + 5u]);
  int64_t r16   = (int64_t)(rt - first) * 4 + qtr;
  int64_t r0    = r16 * 16;
  if (r0 >= nr) return;

  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int lane = (int)threadIdx.x, g = lane >> 2, lt = lane & 3;
  int has1 = (tn > 8) ? 1 : 0;
  int64_t gr0 = r0 + g, gr1 = gr0 + 8;
  int s_lane = g + ((lt & 1) << 3);
  int64_t xmb = sel * l_stack_mx, xsb = sel * l_stack_sc;
  const uint4 * __restrict__ wp4 = (const uint4 *)(l_w_words.data + w_off);
  const uint32_t * __restrict__ wsp = l_w_words.data + s_off;
  const uint32_t * __restrict__ xp = l_x_mx.data + xmb;
  const uint32_t * __restrict__ xsp = l_x_sc.data + xsb;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  ink_sm120_pdl_wait();
  if (tn == 1) {
    #pragma unroll 2
    for (int64_t kb = 0; kb < n_k128; kb++) {
      int64_t wb = (r16 * n_k128 + kb) * 128;
      uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
      uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
      uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
      uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
      uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
      uint32_t xv = __ldg(&xp[t0 * qwords + kb * 32 + lane]);
      uint32_t sfb0 = (g == 0) ? __ldg(&xsp[t0 * n_k128 + kb]) : 0u;
      uint32_t w0 = __shfl_sync(0xFFFFFFFFu, xv,  0 + lt), w1 = __shfl_sync(0xFFFFFFFFu, xv,  4 + lt);
      uint32_t w2 = __shfl_sync(0xFFFFFFFFu, xv,  8 + lt), w3 = __shfl_sync(0xFFFFFFFFu, xv, 12 + lt);
      uint32_t w4 = __shfl_sync(0xFFFFFFFFu, xv, 16 + lt), w5 = __shfl_sync(0xFFFFFFFFu, xv, 20 + lt);
      uint32_t w6 = __shfl_sync(0xFFFFFFFFu, xv, 24 + lt), w7 = __shfl_sync(0xFFFFFFFFu, xv, 28 + lt);
      ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, (g == 0) ? w0 : 0u, (g == 0) ? w1 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, (g == 0) ? w2 : 0u, (g == 0) ? w3 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, (g == 0) ? w4 : 0u, (g == 0) ? w5 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, (g == 0) ? w6 : 0u, (g == 0) ? w7 : 0u, sfa, sfb0);
    }
  } else {
  for (int64_t kb = 0; kb < n_k128; kb++) {
    int64_t wb = (r16 * n_k128 + kb) * 128;
    uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
    uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
    uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
    uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
    uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
    for (int tk = 0; tk < (int)tn; tk++) {
      sm_x[tk * 32 + lane] = __ldg(&xp[(t0 + tk) * qwords + kb * 32 + lane]);
    }
    if (lane < (int)tn) sm_xs[lane] = __ldg(&xsp[(t0 + lane) * n_k128 + kb]);
    __syncwarp();
    uint32_t sfb0 = (g < (int)tn) ? sm_xs[g] : 0u;
    uint32_t b0_0 = (g < (int)tn) ? sm_x[g * 32 +  0 + lt] : 0u;
    uint32_t b0_1 = (g < (int)tn) ? sm_x[g * 32 +  4 + lt] : 0u;
    ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, b0_0, b0_1, sfa, sfb0);
    uint32_t b1_0 = (g < (int)tn) ? sm_x[g * 32 +  8 + lt] : 0u;
    uint32_t b1_1 = (g < (int)tn) ? sm_x[g * 32 + 12 + lt] : 0u;
    ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, b1_0, b1_1, sfa, sfb0);
    uint32_t b2_0 = (g < (int)tn) ? sm_x[g * 32 + 16 + lt] : 0u;
    uint32_t b2_1 = (g < (int)tn) ? sm_x[g * 32 + 20 + lt] : 0u;
    ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, b2_0, b2_1, sfa, sfb0);
    uint32_t b3_0 = (g < (int)tn) ? sm_x[g * 32 + 24 + lt] : 0u;
    uint32_t b3_1 = (g < (int)tn) ? sm_x[g * 32 + 28 + lt] : 0u;
    ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, b3_0, b3_1, sfa, sfb0);
    if (has1) {
      int g8 = 8 + g;
      uint32_t sfb1 = (g8 < (int)tn) ? sm_xs[g8] : 0u;
      uint32_t c0_0 = (g8 < (int)tn) ? sm_x[g8 * 32 +  0 + lt] : 0u;
      uint32_t c0_1 = (g8 < (int)tn) ? sm_x[g8 * 32 +  4 + lt] : 0u;
      ink_sm120_mma_mxfp8<0>(acc1, a0.x, a0.y, a0.z, a0.w, c0_0, c0_1, sfa, sfb1);
      uint32_t c1_0 = (g8 < (int)tn) ? sm_x[g8 * 32 +  8 + lt] : 0u;
      uint32_t c1_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 12 + lt] : 0u;
      ink_sm120_mma_mxfp8<1>(acc1, a1.x, a1.y, a1.z, a1.w, c1_0, c1_1, sfa, sfb1);
      uint32_t c2_0 = (g8 < (int)tn) ? sm_x[g8 * 32 + 16 + lt] : 0u;
      uint32_t c2_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 20 + lt] : 0u;
      ink_sm120_mma_mxfp8<2>(acc1, a2.x, a2.y, a2.z, a2.w, c2_0, c2_1, sfa, sfb1);
      uint32_t c3_0 = (g8 < (int)tn) ? sm_x[g8 * 32 + 24 + lt] : 0u;
      uint32_t c3_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 28 + lt] : 0u;
      ink_sm120_mma_mxfp8<3>(acc1, a3.x, a3.y, a3.z, a3.w, c3_0, c3_1, sfa, sfb1);
    }
    __syncwarp();
  }
  }
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
  if (gr0 < nr && tk0 < l_tokens) l_out.data[out0 + tk0 * nr + gr0] = acc0[0];
  if (gr0 < nr && tk1 < l_tokens) l_out.data[out0 + tk1 * nr + gr0] = acc0[1];
  if (gr1 < nr && tk0 < l_tokens) l_out.data[out0 + tk0 * nr + gr1] = acc0[2];
  if (gr1 < nr && tk1 < l_tokens) l_out.data[out0 + tk1 * nr + gr1] = acc0[3];
  if (has1) {
    int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
    if (gr0 < nr && tk2 < l_tokens) l_out.data[out0 + tk2 * nr + gr0] = acc1[0];
    if (gr0 < nr && tk3 < l_tokens) l_out.data[out0 + tk3 * nr + gr0] = acc1[1];
    if (gr1 < nr && tk2 < l_tokens) l_out.data[out0 + tk2 * nr + gr1] = acc1[2];
    if (gr1 < nr && tk3 < l_tokens) l_out.data[out0 + tk3 * nr + gr1] = acc1[3];
  }
  ink_sm120_pdl_launch();
#else
  (void)l_n_mats; (void)l_rows_all; (void)l_stack_mx; (void)l_stack_sc;
  (void)l_desc; (void)l_w_words; (void)l_x_mx; (void)l_x_sc; (void)l_out;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc120_mxfp8_gemm_swz_16_sk(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_tokens, int64_t l_sk, int64_t l_add,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc, coax_v_f32 l_part) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_tokens <= 0 || l_sk <= 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  __shared__ uint32_t sm_x[16 * 32];
  __shared__ uint32_t sm_xs[16];
  int64_t rtiles16 = (l_rows + 15) >> 4;
  int64_t per_t = rtiles16 * l_sk;
  int64_t t_tile = item / per_t;
  int64_t rem_it = item % per_t;
  int64_t r16 = rem_it % rtiles16, k_idx = rem_it / rtiles16;
  int64_t t0 = t_tile * 16;
  int64_t tn = l_tokens - t0;
  if (tn > 16) tn = 16;
  if (tn <= 0) return;
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;
  int64_t chunk = (n_k128 + l_sk - 1) / l_sk;
  int64_t k0 = k_idx * chunk, k1 = k0 + chunk;
  if (k1 > n_k128) k1 = n_k128;

  int lane = (int)threadIdx.x, g = lane >> 2, lt = lane & 3;
  int has1 = (tn > 8) ? 1 : 0;
  int64_t r0 = r16 * 16;
  int64_t gr0 = r0 + g, gr1 = gr0 + 8;
  int s_lane = g + ((lt & 1) << 3);
  const uint4 * __restrict__ wp4 = (const uint4 *)l_w_mx.data;
  const uint32_t * __restrict__ wsp = l_w_sc.data;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  ink_sm120_pdl_wait();
  if (tn == 1) {
    #pragma unroll 2
    for (int64_t kb = k0; kb < k1; kb++) {
      int64_t wb = (r16 * n_k128 + kb) * 128;
      uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
      uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
      uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
      uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
      uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
      uint32_t xv = __ldg(&l_x_mx.data[t0 * qwords + kb * 32 + lane]);
      uint32_t sfb0 = (g == 0) ? __ldg(&l_x_sc.data[t0 * n_k128 + kb]) : 0u;
      uint32_t w0 = __shfl_sync(0xFFFFFFFFu, xv,  0 + lt), w1 = __shfl_sync(0xFFFFFFFFu, xv,  4 + lt);
      uint32_t w2 = __shfl_sync(0xFFFFFFFFu, xv,  8 + lt), w3 = __shfl_sync(0xFFFFFFFFu, xv, 12 + lt);
      uint32_t w4 = __shfl_sync(0xFFFFFFFFu, xv, 16 + lt), w5 = __shfl_sync(0xFFFFFFFFu, xv, 20 + lt);
      uint32_t w6 = __shfl_sync(0xFFFFFFFFu, xv, 24 + lt), w7 = __shfl_sync(0xFFFFFFFFu, xv, 28 + lt);
      ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, (g == 0) ? w0 : 0u, (g == 0) ? w1 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, (g == 0) ? w2 : 0u, (g == 0) ? w3 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, (g == 0) ? w4 : 0u, (g == 0) ? w5 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, (g == 0) ? w6 : 0u, (g == 0) ? w7 : 0u, sfa, sfb0);
    }
  } else {
  for (int64_t kb = k0; kb < k1; kb++) {
    int64_t wb = (r16 * n_k128 + kb) * 128;
    uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
    uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
    uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
    uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
    uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
    for (int tk = 0; tk < (int)tn; tk++) {
      sm_x[tk * 32 + lane] = __ldg(&l_x_mx.data[(t0 + tk) * qwords + kb * 32 + lane]);
    }
    if (lane < (int)tn) sm_xs[lane] = __ldg(&l_x_sc.data[(t0 + lane) * n_k128 + kb]);
    __syncwarp();
    uint32_t sfb0 = (g < (int)tn) ? sm_xs[g] : 0u;
    uint32_t b0_0 = (g < (int)tn) ? sm_x[g * 32 +  0 + lt] : 0u;
    uint32_t b0_1 = (g < (int)tn) ? sm_x[g * 32 +  4 + lt] : 0u;
    ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, b0_0, b0_1, sfa, sfb0);
    uint32_t b1_0 = (g < (int)tn) ? sm_x[g * 32 +  8 + lt] : 0u;
    uint32_t b1_1 = (g < (int)tn) ? sm_x[g * 32 + 12 + lt] : 0u;
    ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, b1_0, b1_1, sfa, sfb0);
    uint32_t b2_0 = (g < (int)tn) ? sm_x[g * 32 + 16 + lt] : 0u;
    uint32_t b2_1 = (g < (int)tn) ? sm_x[g * 32 + 20 + lt] : 0u;
    ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, b2_0, b2_1, sfa, sfb0);
    uint32_t b3_0 = (g < (int)tn) ? sm_x[g * 32 + 24 + lt] : 0u;
    uint32_t b3_1 = (g < (int)tn) ? sm_x[g * 32 + 28 + lt] : 0u;
    ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, b3_0, b3_1, sfa, sfb0);
    if (has1) {
      int g8 = 8 + g;
      uint32_t sfb1 = (g8 < (int)tn) ? sm_xs[g8] : 0u;
      uint32_t c0_0 = (g8 < (int)tn) ? sm_x[g8 * 32 +  0 + lt] : 0u;
      uint32_t c0_1 = (g8 < (int)tn) ? sm_x[g8 * 32 +  4 + lt] : 0u;
      ink_sm120_mma_mxfp8<0>(acc1, a0.x, a0.y, a0.z, a0.w, c0_0, c0_1, sfa, sfb1);
      uint32_t c1_0 = (g8 < (int)tn) ? sm_x[g8 * 32 +  8 + lt] : 0u;
      uint32_t c1_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 12 + lt] : 0u;
      ink_sm120_mma_mxfp8<1>(acc1, a1.x, a1.y, a1.z, a1.w, c1_0, c1_1, sfa, sfb1);
      uint32_t c2_0 = (g8 < (int)tn) ? sm_x[g8 * 32 + 16 + lt] : 0u;
      uint32_t c2_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 20 + lt] : 0u;
      ink_sm120_mma_mxfp8<2>(acc1, a2.x, a2.y, a2.z, a2.w, c2_0, c2_1, sfa, sfb1);
      uint32_t c3_0 = (g8 < (int)tn) ? sm_x[g8 * 32 + 24 + lt] : 0u;
      uint32_t c3_1 = (g8 < (int)tn) ? sm_x[g8 * 32 + 28 + lt] : 0u;
      ink_sm120_mma_mxfp8<3>(acc1, a3.x, a3.y, a3.z, a3.w, c3_0, c3_1, sfa, sfb1);
    }
    __syncwarp();
  }
  }
  int64_t pbase = k_idx * l_tokens * l_rows;
  int64_t tk0 = t0 + lt * 2, tk1 = tk0 + 1;
  if (l_sk == 1 && l_add != 0) {
    if (gr0 < l_rows && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows + gr0] += acc0[0];
    if (gr0 < l_rows && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows + gr0] += acc0[1];
    if (gr1 < l_rows && tk0 < l_tokens) l_part.data[pbase + tk0 * l_rows + gr1] += acc0[2];
    if (gr1 < l_rows && tk1 < l_tokens) l_part.data[pbase + tk1 * l_rows + gr1] += acc0[3];
    if (has1) {
      int64_t tk2 = 8 + tk0, tk3 = tk2 + 1;
      if (gr0 < l_rows && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows + gr0] += acc1[0];
      if (gr0 < l_rows && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows + gr0] += acc1[1];
      if (gr1 < l_rows && tk2 < l_tokens) l_part.data[pbase + tk2 * l_rows + gr1] += acc1[2];
      if (gr1 < l_rows && tk3 < l_tokens) l_part.data[pbase + tk3 * l_rows + gr1] += acc1[3];
    }
  } else {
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
  }
  ink_sm120_pdl_launch();
#else
  (void)l_sk; (void)l_add; (void)l_w_mx; (void)l_w_sc; (void)l_x_mx; (void)l_x_sc; (void)l_part;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_sk_reduce_dot_nb32(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_sk, int64_t l_dir_off,
    coax_v_f32 l_part, coax_v_f32 l_dirs, coax_v_f32 l_o_raw, coax_v_f32 l_part_dot) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_w[2];
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t c = item * 64 + (int64_t)tid;
  float dir_c = (c < l_d) ? __ldg(&l_dirs.data[l_dir_off + c]) : 0.0f;
  int64_t n_out = l_nb * l_d;
  for (int64_t b = 0; b < l_nb; b++) {
    int64_t idx = b * l_d + c;
    float x3 = 0.0f;
    if (c < l_d) {
      for (int64_t k = 0; k < l_sk; k++) x3 += l_part.data[k * n_out + idx];
      l_o_raw.data[idx] = x3;
    }
    float p = (c < l_d) ? (x3 * dir_c) : 0.0f;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    if (lane == 0) sm_w[warp] = p;
    __syncthreads();
    if (tid == 0) l_part_dot.data[b * coax_items + item] = sm_w[0] + sm_w[1];
    __syncthreads();
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_sk; (void)l_dir_off;
  (void)l_part; (void)l_dirs; (void)l_o_raw; (void)l_part_dot;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_attn_post_ablate_nb32(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_n_part,
    int64_t l_block_start, int64_t l_log_raw, int64_t l_dir_off,
    coax_v_f32 l_src, coax_v_f32 l_part_dot, coax_v_f32 l_dirs,
    coax_v_f32 l_w, coax_v_f32 l_hist, coax_v_f32 l_raw_log,
    coax_v_f32 l_cur, coax_v_f32 l_blk, coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_w[2];
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
  int do_log = (int)(l_log_raw & 1);
  int tree_on = (int)((l_log_raw >> 1) & 1);
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t c = item * 64 + (int64_t)tid;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  float dir_c = 0.0f;
  if (c < l_d) {
    h0 = l_hist.data[c * 3 + 0]; h1 = l_hist.data[c * 3 + 1]; h2 = l_hist.data[c * 3 + 2];
    x0 = h0; x1 = h1; x2 = h2;
    w0 = l_w.data[c * 4 + 0]; w1 = l_w.data[c * 4 + 1]; w2 = l_w.data[c * 4 + 2]; w3 = l_w.data[c * 4 + 3];
    dir_c = __ldg(&l_dirs.data[l_dir_off + c]);
  }
  const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
  const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
  const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
  float inv_s5 = 1.0f / sqrtf(5.0f);
  for (int64_t b = 0; b < l_nb; b++) {
    float sdot = 0.0f;
    const float *pdp = l_part_dot.data + b * l_n_part;
    for (int64_t i = tid; i < l_n_part; i += 64) sdot += __ldg(&pdp[i]);
    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 16);
    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 8);
    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 4);
    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 2);
    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 1);
    if (lane == 0) sm_w[warp] = sdot;
    __syncthreads();
    float along = sm_w[0] + sm_w[1];
    __syncthreads();
    if (c < l_d) {
      int64_t idx = b * l_d + c;
      float x3 = l_src.data[idx] - along * dir_c;
      if (do_log != 0) l_raw_log.data[idx] = x3;
      if (tree_on != 0) {
        int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
        x2 = (a1 >= 0) ? l_raw_log.data[(int64_t)a1 * l_d + c] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
        x1 = (a2 >= 0) ? l_raw_log.data[(int64_t)a2 * l_d + c] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
        x0 = (a3 >= 0) ? l_raw_log.data[(int64_t)a3 * l_d + c] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      }
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      float y = (x3 + acc) * inv_s5;
      if (l_block_start != 0) {
        l_blk.data[idx] = l_cur.data[idx];
        l_cur.data[idx] = y;
      } else {
        l_cur.data[idx] = l_cur.data[idx] + y;
      }
      if (tree_on == 0) { x0 = x1; x1 = x2; x2 = x3; }
    }
  }
  if (c < l_d && tree_on == 0) {
    l_hist.data[c * 3 + 0] = x0;
    l_hist.data[c * 3 + 1] = x1;
    l_hist.data[c * 3 + 2] = x2;
  }
#if INK_SM120A_ENABLED
  ink_sm120_pdl_launch();
#endif
#else
  (void)l_d; (void)l_nb; (void)l_n_part; (void)l_block_start; (void)l_log_raw; (void)l_dir_off;
  (void)l_src; (void)l_part_dot; (void)l_dirs; (void)l_w; (void)l_hist; (void)l_raw_log;
  (void)l_cur; (void)l_blk; (void)l_tree;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc120_nvfp4_swizzle_16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols,
    coax_v_u32 l_src_nv, coax_v_u32 l_src_sc, coax_v_u32 l_dst_nv, coax_v_u32 l_dst_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_rows & 15) != 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;
  int64_t r16 = item / n_k64, k64 = item % n_k64;
  int lane = (int)threadIdx.x, g = lane >> 2, lt = lane & 3;
  int64_t gr0 = r16 * 16 + g, gr1 = gr0 + 8;
  uint32_t a0 = l_src_nv.data[gr0 * qwords + k64 * 8 + lt];
  uint32_t a1 = l_src_nv.data[gr1 * qwords + k64 * 8 + lt];
  uint32_t a2 = l_src_nv.data[gr0 * qwords + k64 * 8 + 4 + lt];
  uint32_t a3 = l_src_nv.data[gr1 * qwords + k64 * 8 + 4 + lt];
  uint4 *dst4 = (uint4 *)l_dst_nv.data;
  dst4[(r16 * n_k64 + k64) * 32 + lane] = make_uint4(a0, a1, a2, a3);
  if (lane < 16) {
    l_dst_sc.data[(r16 * n_k64 + k64) * 16 + lane] = l_src_sc.data[(r16 * 16 + lane) * n_k64 + k64];
  }
#else
  (void)l_src_nv; (void)l_src_sc; (void)l_dst_nv; (void)l_dst_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_nvfp4_moe_gu_situ_swz_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols,
    float l_eff_scale, float l_beta, float l_lb, float l_gscale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_x_nv, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 63) != 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k32_ff = l_n_ff >> 5;
  int64_t t_idx = item / n_k32_ff, k32_ff = item % n_k32_ff;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ int64_t sm_tok[16];
  __shared__ union {
    struct {
      uint32_t sm_x[8 * 16 * 8];
      uint32_t sm_xs[8 * 16];
    } gemm;
    float sm_gu[16][64];
  } sm;

  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t r16 = k32_ff * 4 + warp;
  int s_lane = g + ((lt & 1) << 3);
  const uint4 * __restrict__ wp4 = (const uint4 *)(l_w_nv.data + slot * l_exp_nv_words);
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k64; kt += 8) {
    int n_kb = (int)((n_k64 - kt < 8) ? (n_k64 - kt) : 8);
    int step_w = has1 ? 128 : 64;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 3, w = rem & 7;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_x[kl * 128 + c * 8 + w] = (tk >= 0) ? __ldg(&l_x_nv.data[tk * qwords + (kt + kl) * 8 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k64 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 4
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t k64 = kt + kl;
      uint4 a = __ldg(&wp4[(r16 * n_k64 + k64) * 32 + lane]);
      uint32_t sfa = __ldg(&wsp[(r16 * n_k64 + k64) * 16 + s_lane]);
      ink_sm120_mma_nvfp4(acc0, a.x, a.y, a.z, a.w,
                          sm.gemm.sm_x[kl * 128 + g * 8 + lt], sm.gemm.sm_x[kl * 128 + g * 8 + 4 + lt],
                          sfa, sm.gemm.sm_xs[kl * 16 + g]);
      if (has1) {
        ink_sm120_mma_nvfp4(acc1, a.x, a.y, a.z, a.w,
                            sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + lt], sm.gemm.sm_x[kl * 128 + (8 + g) * 8 + 4 + lt],
                            sfa, sm.gemm.sm_xs[kl * 16 + 8 + g]);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  int rl0 = warp * 16 + g, rl1 = rl0 + 8;
  if (c0 < cnt) { sm.sm_gu[c0][rl0] = acc0[0] * l_eff_scale; sm.sm_gu[c0][rl1] = acc0[2] * l_eff_scale; }
  if (c1 < cnt) { sm.sm_gu[c1][rl0] = acc0[1] * l_eff_scale; sm.sm_gu[c1][rl1] = acc0[3] * l_eff_scale; }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) { sm.sm_gu[c2][rl0] = acc1[0] * l_eff_scale; sm.sm_gu[c2][rl1] = acc1[2] * l_eff_scale; }
    if (c3 < cnt) { sm.sm_gu[c3][rl0] = acc1[1] * l_eff_scale; sm.sm_gu[c3][rl1] = acc1[3] * l_eff_scale; }
  }
  __syncthreads();

  float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
  uint16_t *sc16 = (uint16_t *)l_out_sc.data;
  for (int cb = 0; cb < cnt; cb += 4) {
    int c = cb + warp;
    if (c < cnt) {
      int64_t ent = tbase + c;
      float ew = __ldg(&l_wts.data[__ldg(&l_sorted_pair.data[ent])]);
      float gv = sm.sm_gu[c][lane * 2 + 0];
      float uv = sm.sm_gu[c][lane * 2 + 1];
      float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
      float act = l_beta * tanhf(gv / l_beta) * sig;
      float up  = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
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
      int64_t sub32 = ent * n_k32_ff + k32_ff;
      if ((lane & 7) == 0) l_out_nv.data[sub32 * 4 + (lane >> 3)] = e8;
      uint32_t sb_hi = __shfl_down_sync(0xFFFFFFFFu, sb, 16);
      if (lane == 0) sc16[sub32] = (uint16_t)((sb & 0xFFu) | ((sb_hi & 0xFFu) << 8));
    }
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_beta; (void)l_lb; (void)l_gscale;
  (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_x_nv; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_wts;
  (void)l_out_nv; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc120_nvfp4_moe_dn_swz_16_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, float l_eff_scale,
    int64_t l_exp_nv_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_nv, coax_v_u32 l_w_sc, coax_v_u32 l_h_nv, coax_v_u32 l_h_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_rows & 15) != 0 || (l_cols & 63) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles16 = l_rows >> 4;
  int64_t t_idx = item / rtiles16, r16 = item % rtiles16;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k64 = l_cols >> 6, qwords = l_cols >> 3;

  int lane = (int)threadIdx.x, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_h[16 * 8];
  __shared__ uint32_t sm_hs[16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t gr0 = r16 * 16 + g, gr1 = gr0 + 8;
  int s_lane = g + ((lt & 1) << 3);
  const uint4 * __restrict__ wp4 = (const uint4 *)(l_w_nv.data + slot * l_exp_nv_words);
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;
  int tot_h = cnt * 8;

  ink_sm120_pdl_wait();
  if (cnt == 1) {
    #pragma unroll 4
    for (int64_t k64 = 0; k64 < n_k64; k64++) {
      uint4 a = __ldg(&wp4[(r16 * n_k64 + k64) * 32 + lane]);
      uint32_t sfa = __ldg(&wsp[(r16 * n_k64 + k64) * 16 + s_lane]);
      uint32_t hv = (lane < 8) ? __ldg(&l_h_nv.data[tbase * qwords + k64 * 8 + lane]) : 0u;
      uint32_t sfb0 = (g == 0) ? __ldg(&l_h_sc.data[tbase * n_k64 + k64]) : 0u;
      uint32_t w0 = __shfl_sync(0xFFFFFFFFu, hv, lt), w1 = __shfl_sync(0xFFFFFFFFu, hv, 4 + lt);
      ink_sm120_mma_nvfp4(acc0, a.x, a.y, a.z, a.w, (g == 0) ? w0 : 0u, (g == 0) ? w1 : 0u, sfa, sfb0);
    }
  } else {
  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    uint4 a = __ldg(&wp4[(r16 * n_k64 + k64) * 32 + lane]);
    uint32_t sfa = __ldg(&wsp[(r16 * n_k64 + k64) * 16 + s_lane]);
    for (int idx = lane; idx < tot_h; idx += 32) {
      sm_h[idx] = __ldg(&l_h_nv.data[(tbase + (idx >> 3)) * qwords + k64 * 8 + (idx & 7)]);
    }
    if (lane < cnt) sm_hs[lane] = __ldg(&l_h_sc.data[(tbase + lane) * n_k64 + k64]);
    __syncwarp();
    uint32_t b0 = (g < cnt) ? sm_h[g * 8 + lt] : 0u;
    uint32_t b1 = (g < cnt) ? sm_h[g * 8 + 4 + lt] : 0u;
    uint32_t sfb0 = (g < cnt) ? sm_hs[g] : 0u;
    ink_sm120_mma_nvfp4(acc0, a.x, a.y, a.z, a.w, b0, b1, sfa, sfb0);
    if (has1) {
      int g8 = 8 + g;
      uint32_t b2 = (g8 < cnt) ? sm_h[g8 * 8 + lt] : 0u;
      uint32_t b3 = (g8 < cnt) ? sm_h[g8 * 8 + 4 + lt] : 0u;
      uint32_t sfb1 = (g8 < cnt) ? sm_hs[g8] : 0u;
      ink_sm120_mma_nvfp4(acc1, a.x, a.y, a.z, a.w, b2, b3, sfa, sfb1);
    }
    __syncwarp();
  }
  }
  int c0 = lt * 2, c1 = c0 + 1;
  if (c0 < cnt) {
    int64_t p0 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows;
    l_out.data[p0 + gr0] = acc0[0] * l_eff_scale;
    l_out.data[p0 + gr1] = acc0[2] * l_eff_scale;
  }
  if (c1 < cnt) {
    int64_t p1 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows;
    l_out.data[p1 + gr0] = acc0[1] * l_eff_scale;
    l_out.data[p1 + gr1] = acc0[3] * l_eff_scale;
  }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) {
      int64_t p2 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows;
      l_out.data[p2 + gr0] = acc1[0] * l_eff_scale;
      l_out.data[p2 + gr1] = acc1[2] * l_eff_scale;
    }
    if (c3 < cnt) {
      int64_t p3 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows;
      l_out.data[p3 + gr0] = acc1[1] * l_eff_scale;
      l_out.data[p3 + gr1] = acc1[3] * l_eff_scale;
    }
  }
  ink_sm120_pdl_launch();
#else
  (void)l_eff_scale; (void)l_exp_nv_words; (void)l_exp_sc_words;
  (void)l_w_nv; (void)l_w_sc; (void)l_h_nv; (void)l_h_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_pair; (void)l_out;
#endif
}

/* ========================================================================
 * Hopper sm_90a / sm_80+ Hardware DP4A (Q8_1) Kernels for Q8_0 & IQ4_NL
 * Zero weight repacking, 100% coalesced 32-row column-major loads,
 * fused RMSNorm->Q8_1, fused AttnSKReduce->Q8_1, fused MoE GU+SITU->Q8_1.
 * ======================================================================== */
static __device__ __forceinline__ void ink_dp4a_pdl_wait(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ float ink_dp4a_f16_to_f32(uint16_t h) {
  float r; asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h)); return r;
}
static __device__ __forceinline__ uint16_t ink_dp4a_f32_to_f16(float x) {
  uint16_t r; asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(r) : "f"(x)); return r;
}
static __device__ __forceinline__ uint32_t ink_dp4a_round_s8(float v) {
  int ri = __float2int_rn(v);
  if (ri > 127) ri = 127;
  else if (ri < -127) ri = -127;
  return ((uint32_t)(ri & 0xFF));
}
/* Register-only 16-entry IQ4_NL LUT via hardware prmt.b32 (0 shared memory, 0 bank conflicts!). */
static __device__ __forceinline__ uint32_t ink_dp4a_iq4_lut4_reg(uint32_t v) {
  const uint32_t L0 = 0xBFAD9881u; // -127, -104, -83, -65
  const uint32_t L1 = 0xF6EADDCFu; // -49,  -35,  -22, -10
  const uint32_t L2 = 0x26190D01u; // +1,   +13,  +25, +38
  const uint32_t L3 = 0x71594535u; // +53,  +69,  +89, +113
  uint32_t sel = (v & 7u) | ((v >> 4) & 0x70u) | ((v >> 8) & 0x700u) | ((v >> 12) & 0x7000u);
  uint32_t lo8 = __byte_perm(L0, L1, sel);
  uint32_t hi8 = __byte_perm(L2, L3, sel);
  uint32_t m   = ((v & 0x08080808u) >> 3) * 0xFFu;
  return (lo8 & ~m) | (hi8 & m);
}
static __device__ __forceinline__ uint32_t ink_dp4a_iq4_lo4_reg(uint32_t v) {
  return ink_dp4a_iq4_lut4_reg(v);
}
static __device__ __forceinline__ uint32_t ink_dp4a_iq4_hi4_reg(uint32_t v) {
  return ink_dp4a_iq4_lut4_reg(v >> 4);
}

/* Convert packed BF16 [count, dim/2] u32 (starting at l_in_off u32 words) -> Q8_1 qs [count, dim/4] u32 + ds [count, dim/32] u16.
 * Launch groups = count, threads = 256. */
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_bf16_to_q8_1(
    int64_t coax_items, int64_t l_dim, int64_t l_in_off_u32,
    coax_v_u32 l_in_bf16, coax_v_u32 l_out_qs, coax_v_u16 l_out_ds) {
  int64_t tok = (int64_t)blockIdx.x;
  if (tok >= coax_items || l_dim <= 0 || (l_dim & 31) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ink_dp4a_pdl_wait();
  int64_t n_blk = l_dim >> 5;
  int n_k = (int)((n_blk + 7) >> 3);
  int64_t in_base = l_in_off_u32 + tok * (l_dim >> 1);
  int64_t qs_base = tok * (l_dim >> 2);
  int64_t ds_base = tok * n_blk;
  for (int k = 0; k < n_k; k++) {
    int64_t b = (int64_t)k * 8 + warp;
    float yv = 0.0f;
    if (b < n_blk) {
      int64_t i = (b << 5) + lane;
      uint32_t pair = __ldg(&l_in_bf16.data[in_base + (i >> 1)]);
      uint32_t bf = (i & 1) ? (pair & 0xFFFF0000u) : (pair << 16);
      yv = __uint_as_float(bf);
    }
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    float amax = fabsf(yv);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
    float d_sc = ink_dp4a_f16_to_f32(d16);
    float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
    uint32_t q0 = ink_dp4a_round_s8(yv * q_inv);
    uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if (b < n_blk) {
      if ((lane & 3) == 0) l_out_qs.data[qs_base + b * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (lane == 0) l_out_ds.data[ds_base + b] = d16;
    }
  }
#else
  (void)l_in_off_u32; (void)l_in_bf16; (void)l_out_qs; (void)l_out_ds;
#endif
}

/* Fused mix + RMSNorm + Q8_1 quantization (768t = 24 warps = 3 blocks/warp, 0 pss[2304] roundtrip!). */
extern "C" __global__ __launch_bounds__(768, 1) void ink_tc_mix_rmsn_q8_1(
    int64_t coax_items, int64_t l_dim, int64_t l_n_blocks, int64_t l_nq,
    int64_t l_np, int64_t l_stride, int64_t l_same, int64_t l_write_f32, float l_eps,
    int64_t l_w0, int64_t l_w1, int64_t l_w2,
    coax_v_f32 l_blocks, coax_v_f32 l_cur, coax_v_f32 l_query, coax_v_f32 l_arena,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_qs, coax_v_u16 l_out_ds) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 31) != 0 || l_nq <= 0 || l_np <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_ss[9][24];
  __shared__ float sm_dq[9][24];
  __shared__ float sm_r[24];
  __shared__ float invs[16], scores[16], coef[16];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ink_dp4a_pdl_wait();
  int64_t tok = item / l_nq, qi = item % l_nq;
  int64_t bb = tok * l_dim, qbase = qi * l_dim;
  int64_t n_states = l_n_blocks + 1;
  if (n_states > 9) n_states = 9;
  int64_t n_blk = l_dim >> 5;

  const int64_t b0 = (int64_t)warp;
  const int64_t b1 = (int64_t)warp + 24;
  const int64_t b2 = (int64_t)warp + 48;
  const int64_t i0 = (b0 << 5) + lane;
  const int64_t i1 = (b1 << 5) + lane;
  const int64_t i2 = (b2 << 5) + lane;
  const float q0 = (b0 < n_blk) ? __ldg(&l_query.data[qbase + i0]) : 0.0f;
  const float q1 = (b1 < n_blk) ? __ldg(&l_query.data[qbase + i1]) : 0.0f;
  const float q2 = (b2 < n_blk) ? __ldg(&l_query.data[qbase + i2]) : 0.0f;

  for (int s = 0; s < 9; s++) {
    if (s >= n_states) break;
    int64_t sb = (s < l_n_blocks) ? ((int64_t)s * l_stride + bb) : bb;
    const float *src = (s < l_n_blocks) ? l_blocks.data : l_cur.data;
    float v0 = (b0 < n_blk) ? __ldg(&src[sb + i0]) : 0.0f;
    float v1 = (b1 < n_blk) ? __ldg(&src[sb + i1]) : 0.0f;
    float v2 = (b2 < n_blk) ? __ldg(&src[sb + i2]) : 0.0f;
    float ss = __fmaf_rn(v0, v0, __fmaf_rn(v1, v1, v2 * v2));
    float dq = __fmaf_rn(v0, q0, __fmaf_rn(v1, q1, v2 * q2));
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    dq += __shfl_xor_sync(0xFFFFFFFFu, dq, 16);
    dq += __shfl_xor_sync(0xFFFFFFFFu, dq, 8);
    dq += __shfl_xor_sync(0xFFFFFFFFu, dq, 4);
    dq += __shfl_xor_sync(0xFFFFFFFFu, dq, 2);
    dq += __shfl_xor_sync(0xFFFFFFFFu, dq, 1);
    if (lane == 0) {
      sm_ss[s][warp] = ss;
      sm_dq[s][warp] = dq;
    }
  }
  __syncthreads();

  if (warp < n_states) {
    float ws = (lane < 24) ? sm_ss[warp][lane] : 0.0f;
    float wd = (lane < 24) ? sm_dq[warp][lane] : 0.0f;
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 16);
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 8);
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 4);
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 2);
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 1);
    wd += __shfl_xor_sync(0xFFFFFFFFu, wd, 16);
    wd += __shfl_xor_sync(0xFFFFFFFFu, wd, 8);
    wd += __shfl_xor_sync(0xFFFFFFFFu, wd, 4);
    wd += __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
    wd += __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
    if (lane == 0) {
      float inv = 1.0f / sqrtf(ws / (float)l_dim + 0.000001f);
      invs[warp] = inv;
      scores[warp] = wd * inv / sqrtf((float)l_dim);
    }
  }
  __syncthreads();

  if (tid < n_states) {
    float mx = scores[0], esum = 0.0f;
    for (int s = 1; s < n_states; s++) if (scores[s] > mx) mx = scores[s];
    for (int s = 0; s < n_states; s++) esum += expf(scores[s] - mx);
    coef[tid] = expf(scores[tid] - mx) / esum * invs[tid];
  }
  __syncthreads();

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
  for (int s = 0; s < n_states; s++) {
    int64_t sb = (s < l_n_blocks) ? ((int64_t)s * l_stride + bb) : bb;
    const float *src = (s < l_n_blocks) ? l_blocks.data : l_cur.data;
    float c = coef[s];
    if (b0 < n_blk) acc0 = __fmaf_rn(c, __ldg(&src[sb + i0]), acc0);
    if (b1 < n_blk) acc1 = __fmaf_rn(c, __ldg(&src[sb + i1]), acc1);
    if (b2 < n_blk) acc2 = __fmaf_rn(c, __ldg(&src[sb + i2]), acc2);
  }
  float rss = __fmaf_rn(acc0, acc0, __fmaf_rn(acc1, acc1, acc2 * acc2));
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 16);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 8);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 4);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 2);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 1);
  if (lane == 0) sm_r[warp] = rss;
  __syncthreads();

  float tot = 0.0f;
  #pragma unroll
  for (int w = 0; w < 24; w++) tot += sm_r[w];
  float inv = rsqrtf(tot / (float)l_dim + l_eps);

  int v_start = (l_nq == 3) ? (int)qi : 0;
  int v_end   = (l_nq == 3) ? ((int)qi + 1) : ((l_same != 0) ? 1 : 3);
  const int64_t bs[3] = {b0, b1, b2};
  const int64_t is[3] = {i0, i1, i2};
  const float accs[3] = {acc0, acc1, acc2};
  for (int v = v_start; v < v_end; v++) {
    int64_t wb = (v == 0) ? l_w0 : ((v == 1) ? l_w1 : l_w2);
    int64_t ob = (int64_t)v * l_stride + tok * l_dim;
    int64_t qs_base = ob >> 2, ds_base = ob >> 5;
    #pragma unroll
    for (int k = 0; k < 3; k++) {
      int64_t b = bs[k];
      float yv = 0.0f;
      if (b < n_blk) {
        int64_t i = is[k];
        yv = accs[k] * inv * __ldg(&l_arena.data[wb + i]);
        if (l_write_f32 != 0) l_out_f32.data[ob + i] = yv;
      }
      if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
      float amax = fabsf(yv);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
      float d_sc = ink_dp4a_f16_to_f32(d16);
      float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
      uint32_t qv0 = ink_dp4a_round_s8(yv * q_inv);
      uint32_t qv1 = __shfl_down_sync(0xFFFFFFFFu, qv0, 1);
      uint32_t qv2 = __shfl_down_sync(0xFFFFFFFFu, qv0, 2);
      uint32_t qv3 = __shfl_down_sync(0xFFFFFFFFu, qv0, 3);
      if (b < n_blk) {
        if ((lane & 3) == 0) l_out_qs.data[qs_base + b * 8 + (lane >> 2)] = qv0 | (qv1 << 8) | (qv2 << 16) | (qv3 << 24);
        if (lane == 0) l_out_ds.data[ds_base + b] = d16;
      }
    }
  }
#else
  (void)l_n_blocks; (void)l_stride; (void)l_same; (void)l_write_f32; (void)l_eps;
  (void)l_w0; (void)l_w1; (void)l_w2; (void)l_blocks; (void)l_cur; (void)l_query;
  (void)l_arena; (void)l_out_f32; (void)l_out_qs; (void)l_out_ds;
#endif
}

/* Fused RMSNorm + Q8_1 quantization (768t = 24 warps = 3 blocks/warp, 0 sm_x[2304], overlapped weight prefetch!). */
extern "C" __global__ __launch_bounds__(768, 1) void ink_tc_rmsn_q8_1(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stride, int64_t l_one,
    int64_t l_write_f32, float l_eps,
    int64_t l_w0, int64_t l_w1, int64_t l_w2,
    coax_v_f32 l_arena, coax_v_f32 l_in, coax_v_f32 l_out_f32,
    coax_v_u32 l_out_qs, coax_v_u16 l_out_ds) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 31) != 0 || l_np <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_ss[24];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ink_dp4a_pdl_wait();
  int64_t v = item / l_np;
  int64_t tok = item % l_np;
  int64_t ib = (l_one != 0 ? 0 : v) * l_stride + tok * l_dim;
  int64_t ob = v * l_stride + tok * l_dim;
  int64_t wb = (v == 0) ? l_w0 : ((v == 1) ? l_w1 : l_w2);
  int64_t n_blk = l_dim >> 5;
  const int64_t b0 = (int64_t)warp;
  const int64_t b1 = (int64_t)warp + 24;
  const int64_t b2 = (int64_t)warp + 48;
  const int64_t i0 = (b0 << 5) + lane;
  const int64_t i1 = (b1 << 5) + lane;
  const int64_t i2 = (b2 << 5) + lane;
  float x0 = (b0 < n_blk) ? __ldg(&l_in.data[ib + i0]) : 0.0f;
  float x1 = (b1 < n_blk) ? __ldg(&l_in.data[ib + i1]) : 0.0f;
  float x2 = (b2 < n_blk) ? __ldg(&l_in.data[ib + i2]) : 0.0f;
  float w0 = (b0 < n_blk) ? __ldg(&l_arena.data[wb + i0]) : 0.0f;
  float w1 = (b1 < n_blk) ? __ldg(&l_arena.data[wb + i1]) : 0.0f;
  float w2 = (b2 < n_blk) ? __ldg(&l_arena.data[wb + i2]) : 0.0f;

  float ss = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, x2 * x2));
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int w = 0; w < 24; w++) tot += sm_ss[w];
  float inv = rsqrtf(tot / (float)l_dim + l_eps);

  int64_t qs_base = ob >> 2, ds_base = ob >> 5;
  const int64_t bs[3] = {b0, b1, b2};
  const int64_t is[3] = {i0, i1, i2};
  const float xs[3] = {x0, x1, x2};
  const float ws[3] = {w0, w1, w2};
  #pragma unroll
  for (int k = 0; k < 3; k++) {
    int64_t b = bs[k];
    float yv = 0.0f;
    if (b < n_blk) {
      int64_t i = is[k];
      yv = xs[k] * inv * ws[k];
      if (l_write_f32 != 0) l_out_f32.data[ob + i] = yv;
    }
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    float amax = fabsf(yv);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
    float d_sc = ink_dp4a_f16_to_f32(d16);
    float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
    uint32_t qv0 = ink_dp4a_round_s8(yv * q_inv);
    uint32_t qv1 = __shfl_down_sync(0xFFFFFFFFu, qv0, 1);
    uint32_t qv2 = __shfl_down_sync(0xFFFFFFFFu, qv0, 2);
    uint32_t qv3 = __shfl_down_sync(0xFFFFFFFFu, qv0, 3);
    if (b < n_blk) {
      if ((lane & 3) == 0) l_out_qs.data[qs_base + b * 8 + (lane >> 2)] = qv0 | (qv1 << 8) | (qv2 << 16) | (qv3 << 24);
      if (lane == 0) l_out_ds.data[ds_base + b] = d16;
    }
  }
#else
  (void)l_stride; (void)l_one; (void)l_write_f32; (void)l_eps;
  (void)l_w0; (void)l_w1; (void)l_w2; (void)l_arena; (void)l_in;
  (void)l_out_f32; (void)l_out_qs; (void)l_out_ds;
#endif
}

/* Fused split-K attention reduction + sigmoid gate + Q8_1 quantization for O_proj. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_attn_sk_reduce_q8_1(
    int64_t coax_items, int64_t l_sk, int64_t l_write_f32,
    coax_v_f32 l_part_o, coax_v_f32 l_part_ms, coax_v_f32 l_gate,
    coax_v_f32 l_out_f32, coax_v_u32 l_out_qs, coax_v_u16 l_out_ds) {
  int64_t h = (int64_t)blockIdx.x;
  if (h >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ink_dp4a_pdl_wait();
  float gmax = 0.0f;
  for (int64_t s = 0; s < l_sk; s++) {
    int64_t mb = (h * l_sk + s) * 2;
    float sv = __ldg(&l_part_ms.data[mb + 1]);
    if (sv > 0.0f) {
      float mv = __ldg(&l_part_ms.data[mb + 0]);
      if (mv > gmax) gmax = mv;
    }
  }
  float gsum = expf(-gmax), acc = 0.0f;
  for (int64_t s = 0; s < l_sk; s++) {
    int64_t mb = (h * l_sk + s) * 2;
    float sv = __ldg(&l_part_ms.data[mb + 1]);
    if (sv > 0.0f) {
      float f = expf(__ldg(&l_part_ms.data[mb + 0]) - gmax);
      gsum += sv * f;
      acc += __ldg(&l_part_o.data[(h * l_sk + s) * 128 + tid]) * f;
    }
  }
  int64_t idx = h * 128 + tid;
  float gx = __ldg(&l_gate.data[idx]);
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
  uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
  float d_sc = ink_dp4a_f16_to_f32(d16);
  float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
  uint32_t q0 = ink_dp4a_round_s8(v * q_inv);
  uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
  uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
  uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
  if ((lane & 3) == 0) l_out_qs.data[h * 32 + (tid >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane == 0) l_out_ds.data[h * 4 + warp] = d16;
#else
  (void)l_sk; (void)l_write_f32; (void)l_part_o; (void)l_part_ms;
  (void)l_gate; (void)l_out_f32; (void)l_out_qs; (void)l_out_ds;
#endif
}

/* Fused Q8_0 attention projections (QKV+gate+rel+sink+conv) via hardware __dp4a.
 * 2 warps (64t) = 16 contiguous rows x 4 K-quarters (100% 32B-sector coalesced), writes directly to s->proj (0 sk_reduce!).
 * Launch groups = rtiles_total * ceil(tokens / 8), threads = 64. */
extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_q8_proj_dp4a_nb16(
    int64_t coax_items, int64_t l_n_mats, int64_t l_rtiles_total, int64_t l_cols, int64_t l_tokens,
    coax_v_u32 l_desc, coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds, coax_v_f32 l_proj_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rtiles_total <= 0 || l_cols <= 0 || l_tokens <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  int64_t t_tile = item / l_rtiles_total;
  int64_t rt     = item % l_rtiles_total;
  int64_t t0     = t_tile * 8;
  int nt         = (int)((l_tokens - t0 < 8) ? (l_tokens - t0) : 8);
  if (nt <= 0) return;

  uint32_t m = 0, first = 0;
  for (uint32_t i = 0; i < (uint32_t)l_n_mats; i++) {
    uint32_t e = __ldg(&l_desc.data[i * 10 + 9]);
    if ((uint32_t)rt >= e) { m = i + 1; first = e; }
  }
  if (m >= (uint32_t)l_n_mats) return;

  const uint32_t at      = m * 10;
  const int64_t q0       = (int64_t)__ldg(&l_desc.data[at + 0]);
  const int64_t d0       = (int64_t)__ldg(&l_desc.data[at + 1]);
  const int64_t nr       = (int64_t)__ldg(&l_desc.data[at + 2]);
  const int64_t lr       = (int64_t)__ldg(&l_desc.data[at + 3]);
  const int64_t x_f_base = (int64_t)__ldg(&l_desc.data[at + 4]);
  const int64_t out_off  = (int64_t)__ldg(&l_desc.data[at + 5]);
  const int64_t r0       = ((int64_t)rt - (int64_t)first) * 16;

  __shared__ float sm_red[16];
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rl   = lane & 15;
  const int kh   = lane >> 4;
  const int kq   = (warp << 1) | kh; // 0..3
  const int64_t r = r0 + rl;
  const int64_t blocks = l_cols >> 5;
  const int64_t xq_stride = l_cols >> 2;
  const int64_t xq_base = (x_f_base >> 2) + t0 * xq_stride;
  const int64_t xd_base = (x_f_base >> 5) + t0 * blocks;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (r < nr) {
    if (nt == 1) {
      float a0 = 0.0f;
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = q0 + b * 8 * lr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[d0 + b * lr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * lr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * lr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * lr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * lr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * lr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * lr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * lr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * lr]);
        const int64_t xb = xq_base + b * 8;
        const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + b]));
        const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
        const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
        int dp = __dp4a((int)w0, (int)xa.x, 0);
        dp = __dp4a((int)w1, (int)xa.y, dp);
        dp = __dp4a((int)w2, (int)xa.z, dp);
        dp = __dp4a((int)w3, (int)xa.w, dp);
        dp = __dp4a((int)w4, (int)xb4.x, dp);
        dp = __dp4a((int)w5, (int)xb4.y, dp);
        dp = __dp4a((int)w6, (int)xb4.z, dp);
        dp = __dp4a((int)w7, (int)xb4.w, dp);
        a0 = __fmaf_rn(dw * dx, (float)dp, a0);
      }
      acc[0] = a0;
    } else {
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = q0 + b * 8 * lr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[d0 + b * lr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * lr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * lr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * lr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * lr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * lr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * lr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * lr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * lr]);
        #pragma unroll
        for (int tk = 0; tk < 8; tk++) {
          if (tk < nt) {
            const int64_t xb = xq_base + (int64_t)tk * xq_stride + b * 8;
            const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)tk * blocks + b]));
            const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
            const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
            int dp = __dp4a((int)w0, (int)xa.x, 0);
            dp = __dp4a((int)w1, (int)xa.y, dp);
            dp = __dp4a((int)w2, (int)xa.z, dp);
            dp = __dp4a((int)w3, (int)xa.w, dp);
            dp = __dp4a((int)w4, (int)xb4.x, dp);
            dp = __dp4a((int)w5, (int)xb4.y, dp);
            dp = __dp4a((int)w6, (int)xb4.z, dp);
            dp = __dp4a((int)w7, (int)xb4.w, dp);
            acc[tk] = __fmaf_rn(dw * dx, (float)dp, acc[tk]);
          }
        }
      }
    }
  }
  #pragma unroll
  for (int tk = 0; tk < 8; tk++) {
    float v = acc[tk] + __shfl_xor_sync(0xFFFFFFFFu, acc[tk], 16);
    if (tk < nt) {
      if (warp == 1 && kh == 0) sm_red[rl] = v;
      __syncthreads();
      if (warp == 0 && kh == 0 && r < nr) {
        l_proj_out.data[out_off + (t0 + tk) * nr + r] = v + sm_red[rl];
      }
      __syncthreads();
    }
  }
#else
  (void)l_n_mats; (void)l_desc; (void)l_wq; (void)l_wd;
  (void)l_x_qs; (void)l_x_ds; (void)l_proj_out;
#endif
}

/* Hardware __dp4a Q8_0 GEMM with split-K + 2x K-halves (for O_proj sk=8 and 200K-row LM_HEAD sk=1).
 * 2 warps (64t) = 32 contiguous rows x 2 K-halves (100% 128B cache-line coalesced).
 * Launch groups = ceil(rows / 32) * sk * ceil(tokens / 8), threads = 64. */
extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_q8_gemm_dp4a_nb16_sk(
    int64_t coax_items, int64_t l_rows, int64_t l_lrows, int64_t l_cols, int64_t l_tokens, int64_t l_sk,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_tokens <= 0 || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t rtiles = (l_rows + 31) >> 5;
  const int64_t rs     = rtiles * l_sk;
  const int64_t t_tile = item / rs;
  const int64_t rem    = item % rs;
  const int64_t k_idx  = rem / rtiles;
  const int64_t rt     = rem % rtiles;
  const int64_t t0     = t_tile * 8;
  const int nt         = (int)((l_tokens - t0 < 8) ? (l_tokens - t0) : 8);
  if (nt <= 0) return;

  __shared__ float sm_red[32];
  const int tid    = (int)threadIdx.x;
  const int kh     = tid >> 5;
  const int lane   = tid & 31;
  const int64_t r  = rt * 32 + lane;
  const int64_t lr = l_lrows;
  const int64_t blocks = l_cols >> 5;
  const int64_t chunk  = (blocks + l_sk - 1) / l_sk;
  const int64_t b0     = k_idx * chunk;
  int64_t b1           = b0 + chunk;
  if (b1 > blocks) b1  = blocks;

  const int64_t xq_stride = l_cols >> 2;
  const int64_t xq_base   = t0 * xq_stride;
  const int64_t xd_base   = t0 * blocks;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (r < l_rows) {
    if (nt == 1) {
      float a0 = 0.0f;
      for (int64_t b = b0 + kh; b < b1; b += 2) {
        const int64_t qbase = b * 8 * lr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * lr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * lr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * lr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * lr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * lr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * lr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * lr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * lr]);
        const int64_t xb = xq_base + b * 8;
        const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + b]));
        const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
        const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
        int dp = __dp4a((int)w0, (int)xa.x, 0);
        dp = __dp4a((int)w1, (int)xa.y, dp);
        dp = __dp4a((int)w2, (int)xa.z, dp);
        dp = __dp4a((int)w3, (int)xa.w, dp);
        dp = __dp4a((int)w4, (int)xb4.x, dp);
        dp = __dp4a((int)w5, (int)xb4.y, dp);
        dp = __dp4a((int)w6, (int)xb4.z, dp);
        dp = __dp4a((int)w7, (int)xb4.w, dp);
        a0 = __fmaf_rn(dw * dx, (float)dp, a0);
      }
      acc[0] = a0;
    } else {
      for (int64_t b = b0 + kh; b < b1; b += 2) {
        const int64_t qbase = b * 8 * lr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * lr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * lr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * lr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * lr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * lr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * lr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * lr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * lr]);
        #pragma unroll
        for (int tk = 0; tk < 8; tk++) {
          if (tk < nt) {
            const int64_t xb = xq_base + (int64_t)tk * xq_stride + b * 8;
            const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)tk * blocks + b]));
            const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
            const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
            int dp = __dp4a((int)w0, (int)xa.x, 0);
            dp = __dp4a((int)w1, (int)xa.y, dp);
            dp = __dp4a((int)w2, (int)xa.z, dp);
            dp = __dp4a((int)w3, (int)xa.w, dp);
            dp = __dp4a((int)w4, (int)xb4.x, dp);
            dp = __dp4a((int)w5, (int)xb4.y, dp);
            dp = __dp4a((int)w6, (int)xb4.z, dp);
            dp = __dp4a((int)w7, (int)xb4.w, dp);
            acc[tk] = __fmaf_rn(dw * dx, (float)dp, acc[tk]);
          }
        }
      }
    }
  }
  const int64_t pbase = k_idx * l_tokens * l_rows;
  #pragma unroll
  for (int tk = 0; tk < 8; tk++) {
    if (tk < nt) {
      if (kh == 1) sm_red[lane] = acc[tk];
      __syncthreads();
      if (kh == 0 && r < l_rows) {
        l_out.data[pbase + (t0 + tk) * l_rows + r] = acc[tk] + sm_red[lane];
      }
      __syncthreads();
    }
  }
#else
  (void)l_lrows; (void)l_wq; (void)l_wd; (void)l_x_qs; (void)l_x_ds; (void)l_out;
#endif
}

/* Fused grouped MoE Gate+Up + SITU + RouterWeight + Q8_1 hidden quantization (IQ4_NL & Q8_0!).
 * 8 warps (256t) = 64 contiguous rows x 4 K-quarters = 32 (gate, up) pairs = 1 exact 32-elem Q8_1 block.
 * Register-only prmt.b32 IQ4_NL LUT (0 shared bank conflicts!).
 * Launch groups = n_entries * (n_ff / 32), threads = 256. */
extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_moe_gu_situ_dp4a_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols, int64_t l_is_q8,
    float l_beta, float l_lb,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_moe_wts,
    coax_v_u32 l_hid_qs, coax_v_u16 l_hid_ds) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_ff <= 0 || l_cols <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t htiles = l_n_ff >> 5;
  const int64_t tk_idx = item / htiles;
  const int64_t hblk   = item % htiles;
  const int tcnt       = (int)__ldg(&l_task_cnt.data[tk_idx]);
  if (tcnt <= 0) return;

  __shared__ float sm_k[3][64];
  __shared__ float sm_hid[32];
  const int tid    = (int)threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int kq     = warp >> 1;   // 0..3 (K-quarter)
  const int rw     = warp & 1;    // 0 or 1 (row half: 0..31 or 32..63)
  const int rloc   = rw * 32 + lane;

  const int64_t slot   = (int64_t)__ldg(&l_task_slot.data[tk_idx]);
  const int64_t tbase  = (int64_t)__ldg(&l_task_base.data[tk_idx]);
  const int64_t nr     = l_n_ff * 2;
  const int64_t blocks = l_cols >> 5;
  const int64_t cells  = nr * blocks;
  const int64_t qb     = (l_is_q8 != 0) ? (slot * (cells * 8 + (cells >> 1))) : (slot * (cells * 4 + (cells >> 1)));
  const int64_t db     = (l_is_q8 != 0) ? (slot * (cells * 17) + cells * 16)  : (slot * (cells * 9) + cells * 8);
  const int64_t r      = hblk * 64 + rloc;
  const int64_t xq_stride = l_cols >> 2;
  const int64_t hq_stride = l_n_ff >> 2;

  if (tcnt == 1) {
    const int64_t tok0 = (int64_t)__ldg(&l_sorted_tok.data[tbase]);
    float a0 = 0.0f;
    if (l_is_q8 != 0) {
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = qb + b * 8 * nr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * nr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * nr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * nr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * nr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * nr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * nr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * nr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * nr]);
        const int64_t xb = tok0 * xq_stride + b * 8;
        const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[tok0 * blocks + b]));
        const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
        const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
        int dp = __dp4a((int)w0, (int)xa.x, 0);
        dp = __dp4a((int)w1, (int)xa.y, dp);
        dp = __dp4a((int)w2, (int)xa.z, dp);
        dp = __dp4a((int)w3, (int)xa.w, dp);
        dp = __dp4a((int)w4, (int)xb4.x, dp);
        dp = __dp4a((int)w5, (int)xb4.y, dp);
        dp = __dp4a((int)w6, (int)xb4.z, dp);
        dp = __dp4a((int)w7, (int)xb4.w, dp);
        a0 = __fmaf_rn(dw * dx, (float)dp, a0);
      }
    } else {
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = qb + b * 4 * nr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
        const uint32_t v0 = __ldg(&l_wq.data[qbase + 0 * nr]);
        const uint32_t v1 = __ldg(&l_wq.data[qbase + 1 * nr]);
        const uint32_t v2 = __ldg(&l_wq.data[qbase + 2 * nr]);
        const uint32_t v3 = __ldg(&l_wq.data[qbase + 3 * nr]);
        const uint32_t w0 = ink_dp4a_iq4_lo4_reg(v0);
        const uint32_t w1 = ink_dp4a_iq4_lo4_reg(v1);
        const uint32_t w2 = ink_dp4a_iq4_lo4_reg(v2);
        const uint32_t w3 = ink_dp4a_iq4_lo4_reg(v3);
        const uint32_t w4 = ink_dp4a_iq4_hi4_reg(v0);
        const uint32_t w5 = ink_dp4a_iq4_hi4_reg(v1);
        const uint32_t w6 = ink_dp4a_iq4_hi4_reg(v2);
        const uint32_t w7 = ink_dp4a_iq4_hi4_reg(v3);
        const int64_t xb = tok0 * xq_stride + b * 8;
        const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[tok0 * blocks + b]));
        const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
        const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
        int dp = __dp4a((int)w0, (int)xa.x, 0);
        dp = __dp4a((int)w1, (int)xa.y, dp);
        dp = __dp4a((int)w2, (int)xa.z, dp);
        dp = __dp4a((int)w3, (int)xa.w, dp);
        dp = __dp4a((int)w4, (int)xb4.x, dp);
        dp = __dp4a((int)w5, (int)xb4.y, dp);
        dp = __dp4a((int)w6, (int)xb4.z, dp);
        dp = __dp4a((int)w7, (int)xb4.w, dp);
        a0 = __fmaf_rn(dw * dx, (float)dp, a0);
      }
    }
    if (kq > 0) sm_k[kq - 1][rloc] = a0;
    __syncthreads();
    if (kq == 0) {
      const float ew = __ldg(&l_moe_wts.data[__ldg(&l_sorted_pair.data[tbase])]);
      const float g_val = (a0 + sm_k[0][rloc]) + (sm_k[1][rloc] + sm_k[2][rloc]);
      const float u_val = __shfl_xor_sync(0xFFFFFFFFu, g_val, 1);
      if ((lane & 1) == 0) {
        float sig = (g_val >= 0.0f) ? (1.0f / (1.0f + expf(-g_val))) : (expf(g_val) / (1.0f + expf(g_val)));
        float a   = l_beta * tanhf(g_val / l_beta) * sig;
        float u   = (l_lb > 0.0f) ? (l_lb * tanhf(u_val / l_lb)) : u_val;
        sm_hid[rw * 16 + (lane >> 1)] = a * u * ew;
      }
    }
    __syncthreads();
    if (warp == 0) {
      float yv = sm_hid[lane];
      if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
      float amax = fabsf(yv);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
      float d_sc = ink_dp4a_f16_to_f32(d16);
      float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
      uint32_t q0 = ink_dp4a_round_s8(yv * q_inv);
      uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
      uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
      uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
      if ((lane & 3) == 0) l_hid_qs.data[tbase * hq_stride + hblk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (lane == 0) l_hid_ds.data[tbase * htiles + hblk] = d16;
    }
    return;
  }

  for (int tc = 0; tc < tcnt; tc += 8) {
    const int nt = (tcnt - tc < 8) ? (tcnt - tc) : 8;
    uint32_t tok_id[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      tok_id[k] = (k < nt) ? __ldg(&l_sorted_tok.data[tbase + tc + k]) : 0u;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (l_is_q8 != 0) {
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = qb + b * 8 * nr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
        const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * nr]);
        const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * nr]);
        const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * nr]);
        const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * nr]);
        const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * nr]);
        const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * nr]);
        const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * nr]);
        const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * nr]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nt) {
            const int64_t tk64 = (int64_t)tok_id[k];
            const int64_t xb = tk64 * xq_stride + b * 8;
            const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[tk64 * blocks + b]));
            const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
            const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
            int dp = __dp4a((int)w0, (int)xa.x, 0);
            dp = __dp4a((int)w1, (int)xa.y, dp);
            dp = __dp4a((int)w2, (int)xa.z, dp);
            dp = __dp4a((int)w3, (int)xa.w, dp);
            dp = __dp4a((int)w4, (int)xb4.x, dp);
            dp = __dp4a((int)w5, (int)xb4.y, dp);
            dp = __dp4a((int)w6, (int)xb4.z, dp);
            dp = __dp4a((int)w7, (int)xb4.w, dp);
            acc[k] = __fmaf_rn(dw * dx, (float)dp, acc[k]);
          }
        }
      }
    } else {
      for (int64_t b = kq; b < blocks; b += 4) {
        const int64_t qbase = qb + b * 4 * nr + r;
        const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
        const uint32_t v0 = __ldg(&l_wq.data[qbase + 0 * nr]);
        const uint32_t v1 = __ldg(&l_wq.data[qbase + 1 * nr]);
        const uint32_t v2 = __ldg(&l_wq.data[qbase + 2 * nr]);
        const uint32_t v3 = __ldg(&l_wq.data[qbase + 3 * nr]);
        const uint32_t w0 = ink_dp4a_iq4_lo4_reg(v0);
        const uint32_t w1 = ink_dp4a_iq4_lo4_reg(v1);
        const uint32_t w2 = ink_dp4a_iq4_lo4_reg(v2);
        const uint32_t w3 = ink_dp4a_iq4_lo4_reg(v3);
        const uint32_t w4 = ink_dp4a_iq4_hi4_reg(v0);
        const uint32_t w5 = ink_dp4a_iq4_hi4_reg(v1);
        const uint32_t w6 = ink_dp4a_iq4_hi4_reg(v2);
        const uint32_t w7 = ink_dp4a_iq4_hi4_reg(v3);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nt) {
            const int64_t tk64 = (int64_t)tok_id[k];
            const int64_t xb = tk64 * xq_stride + b * 8;
            const float dx = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[tk64 * blocks + b]));
            const uint4 xa = __ldg((const uint4 *)&l_x_qs.data[xb]);
            const uint4 xb4 = __ldg((const uint4 *)&l_x_qs.data[xb + 4]);
            int dp = __dp4a((int)w0, (int)xa.x, 0);
            dp = __dp4a((int)w1, (int)xa.y, dp);
            dp = __dp4a((int)w2, (int)xa.z, dp);
            dp = __dp4a((int)w3, (int)xa.w, dp);
            dp = __dp4a((int)w4, (int)xb4.x, dp);
            dp = __dp4a((int)w5, (int)xb4.y, dp);
            dp = __dp4a((int)w6, (int)xb4.z, dp);
            dp = __dp4a((int)w7, (int)xb4.w, dp);
            acc[k] = __fmaf_rn(dw * dx, (float)dp, acc[k]);
          }
        }
      }
    }

    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nt) {
        if (kq > 0) sm_k[kq - 1][rloc] = acc[k];
        __syncthreads();
        if (kq == 0) {
          const int64_t ent = tbase + tc + k;
          const float ew = __ldg(&l_moe_wts.data[__ldg(&l_sorted_pair.data[ent])]);
          const float g_val = (acc[k] + sm_k[0][rloc]) + (sm_k[1][rloc] + sm_k[2][rloc]);
          const float u_val = __shfl_xor_sync(0xFFFFFFFFu, g_val, 1);
          if ((lane & 1) == 0) {
            float sig = (g_val >= 0.0f) ? (1.0f / (1.0f + expf(-g_val))) : (expf(g_val) / (1.0f + expf(g_val)));
            float a   = l_beta * tanhf(g_val / l_beta) * sig;
            float u   = (l_lb > 0.0f) ? (l_lb * tanhf(u_val / l_lb)) : u_val;
            sm_hid[rw * 16 + (lane >> 1)] = a * u * ew;
          }
        }
        __syncthreads();
        if (warp == 0) {
          const int64_t ent = tbase + tc + k;
          float yv = sm_hid[lane];
          if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
          float amax = fabsf(yv);
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
          uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
          float d_sc = ink_dp4a_f16_to_f32(d16);
          float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
          uint32_t q0 = ink_dp4a_round_s8(yv * q_inv);
          uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
          uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
          uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
          if ((lane & 3) == 0) l_hid_qs.data[ent * hq_stride + hblk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
          if (lane == 0) l_hid_ds.data[ent * htiles + hblk] = d16;
        }
        __syncthreads();
      }
    }
  }
#else
  (void)l_is_q8; (void)l_beta; (void)l_lb; (void)l_wq; (void)l_wd;
  (void)l_x_qs; (void)l_x_ds; (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_moe_wts; (void)l_hid_qs; (void)l_hid_ds;
#endif
}

/* Grouped MoE Down projection via hardware __dp4a (IQ4_NL & Q8_0!).
 * 4 warps (128t) = 32 contiguous output rows x 4 K-quarters (100% 128B cache-line coalesced).
 * Register-only prmt.b32 IQ4_NL LUT (0 shared bank conflicts!).
 * Launch groups = n_entries * ceil(rows / 32), threads = 128. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_moe_dn_dp4a_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_is_q8,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_hid_qs, coax_v_u16 l_hid_ds,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t rtiles = (l_rows + 31) >> 5;
  const int64_t tk_idx = item / rtiles;
  const int64_t rt     = item % rtiles;
  const int tcnt       = (int)__ldg(&l_task_cnt.data[tk_idx]);
  if (tcnt <= 0) return;

  __shared__ float sm_k[3][32];
  const int tid  = (int)threadIdx.x;
  const int kq   = tid >> 5; // 0..3
  const int lane = tid & 31;

  const int64_t slot   = (int64_t)__ldg(&l_task_slot.data[tk_idx]);
  const int64_t tbase  = (int64_t)__ldg(&l_task_base.data[tk_idx]);
  const int64_t nr     = l_rows;
  const int64_t blocks = l_cols >> 5;
  const int64_t cells  = nr * blocks;
  const int64_t qb     = (l_is_q8 != 0) ? (slot * (cells * 8 + (cells >> 1))) : (slot * (cells * 4 + (cells >> 1)));
  const int64_t db     = (l_is_q8 != 0) ? (slot * (cells * 17) + cells * 16)  : (slot * (cells * 9) + cells * 8);
  const int64_t r      = rt * 32 + lane;
  const int64_t hq_stride = l_cols >> 2;

  if (tcnt == 1) {
    float a0 = 0.0f;
    if (r < nr) {
      if (l_is_q8 != 0) {
        for (int64_t b = kq; b < blocks; b += 4) {
          const int64_t qbase = qb + b * 8 * nr + r;
          const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
          const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * nr]);
          const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * nr]);
          const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * nr]);
          const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * nr]);
          const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * nr]);
          const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * nr]);
          const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * nr]);
          const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * nr]);
          const int64_t hb = tbase * hq_stride + b * 8;
          const float dx = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[tbase * blocks + b]));
          const uint4 ha = __ldg((const uint4 *)&l_hid_qs.data[hb]);
          const uint4 hb4 = __ldg((const uint4 *)&l_hid_qs.data[hb + 4]);
          int dp = __dp4a((int)w0, (int)ha.x, 0);
          dp = __dp4a((int)w1, (int)ha.y, dp);
          dp = __dp4a((int)w2, (int)ha.z, dp);
          dp = __dp4a((int)w3, (int)ha.w, dp);
          dp = __dp4a((int)w4, (int)hb4.x, dp);
          dp = __dp4a((int)w5, (int)hb4.y, dp);
          dp = __dp4a((int)w6, (int)hb4.z, dp);
          dp = __dp4a((int)w7, (int)hb4.w, dp);
          a0 = __fmaf_rn(dw * dx, (float)dp, a0);
        }
      } else {
        for (int64_t b = kq; b < blocks; b += 4) {
          const int64_t qbase = qb + b * 4 * nr + r;
          const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
          const uint32_t v0 = __ldg(&l_wq.data[qbase + 0 * nr]);
          const uint32_t v1 = __ldg(&l_wq.data[qbase + 1 * nr]);
          const uint32_t v2 = __ldg(&l_wq.data[qbase + 2 * nr]);
          const uint32_t v3 = __ldg(&l_wq.data[qbase + 3 * nr]);
          const uint32_t w0 = ink_dp4a_iq4_lo4_reg(v0);
          const uint32_t w1 = ink_dp4a_iq4_lo4_reg(v1);
          const uint32_t w2 = ink_dp4a_iq4_lo4_reg(v2);
          const uint32_t w3 = ink_dp4a_iq4_lo4_reg(v3);
          const uint32_t w4 = ink_dp4a_iq4_hi4_reg(v0);
          const uint32_t w5 = ink_dp4a_iq4_hi4_reg(v1);
          const uint32_t w6 = ink_dp4a_iq4_hi4_reg(v2);
          const uint32_t w7 = ink_dp4a_iq4_hi4_reg(v3);
          const int64_t hb = tbase * hq_stride + b * 8;
          const float dx = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[tbase * blocks + b]));
          const uint4 ha = __ldg((const uint4 *)&l_hid_qs.data[hb]);
          const uint4 hb4 = __ldg((const uint4 *)&l_hid_qs.data[hb + 4]);
          int dp = __dp4a((int)w0, (int)ha.x, 0);
          dp = __dp4a((int)w1, (int)ha.y, dp);
          dp = __dp4a((int)w2, (int)ha.z, dp);
          dp = __dp4a((int)w3, (int)ha.w, dp);
          dp = __dp4a((int)w4, (int)hb4.x, dp);
          dp = __dp4a((int)w5, (int)hb4.y, dp);
          dp = __dp4a((int)w6, (int)hb4.z, dp);
          dp = __dp4a((int)w7, (int)hb4.w, dp);
          a0 = __fmaf_rn(dw * dx, (float)dp, a0);
        }
      }
    }
    if (kq > 0) sm_k[kq - 1][lane] = a0;
    __syncthreads();
    if (kq == 0 && r < nr) {
      const int64_t pair = (int64_t)__ldg(&l_sorted_pair.data[tbase]);
      l_out.data[pair * nr + r] = (a0 + sm_k[0][lane]) + (sm_k[1][lane] + sm_k[2][lane]);
    }
    return;
  }

  for (int tc = 0; tc < tcnt; tc += 8) {
    const int nt = (tcnt - tc < 8) ? (tcnt - tc) : 8;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (r < nr) {
      if (l_is_q8 != 0) {
        for (int64_t b = kq; b < blocks; b += 4) {
          const int64_t qbase = qb + b * 8 * nr + r;
          const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
          const uint32_t w0 = __ldg(&l_wq.data[qbase + 0 * nr]);
          const uint32_t w1 = __ldg(&l_wq.data[qbase + 1 * nr]);
          const uint32_t w2 = __ldg(&l_wq.data[qbase + 2 * nr]);
          const uint32_t w3 = __ldg(&l_wq.data[qbase + 3 * nr]);
          const uint32_t w4 = __ldg(&l_wq.data[qbase + 4 * nr]);
          const uint32_t w5 = __ldg(&l_wq.data[qbase + 5 * nr]);
          const uint32_t w6 = __ldg(&l_wq.data[qbase + 6 * nr]);
          const uint32_t w7 = __ldg(&l_wq.data[qbase + 7 * nr]);
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            if (k < nt) {
              const int64_t ent = tbase + tc + k;
              const int64_t hb  = ent * hq_stride + b * 8;
              const float dx = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[ent * blocks + b]));
              const uint4 ha = __ldg((const uint4 *)&l_hid_qs.data[hb]);
              const uint4 hb4 = __ldg((const uint4 *)&l_hid_qs.data[hb + 4]);
              int dp = __dp4a((int)w0, (int)ha.x, 0);
              dp = __dp4a((int)w1, (int)ha.y, dp);
              dp = __dp4a((int)w2, (int)ha.z, dp);
              dp = __dp4a((int)w3, (int)ha.w, dp);
              dp = __dp4a((int)w4, (int)hb4.x, dp);
              dp = __dp4a((int)w5, (int)hb4.y, dp);
              dp = __dp4a((int)w6, (int)hb4.z, dp);
              dp = __dp4a((int)w7, (int)hb4.w, dp);
              acc[k] = __fmaf_rn(dw * dx, (float)dp, acc[k]);
            }
          }
        }
      } else {
        for (int64_t b = kq; b < blocks; b += 4) {
          const int64_t qbase = qb + b * 4 * nr + r;
          const float dw = ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + r]));
          const uint32_t v0 = __ldg(&l_wq.data[qbase + 0 * nr]);
          const uint32_t v1 = __ldg(&l_wq.data[qbase + 1 * nr]);
          const uint32_t v2 = __ldg(&l_wq.data[qbase + 2 * nr]);
          const uint32_t v3 = __ldg(&l_wq.data[qbase + 3 * nr]);
          const uint32_t w0 = ink_dp4a_iq4_lo4_reg(v0);
          const uint32_t w1 = ink_dp4a_iq4_lo4_reg(v1);
          const uint32_t w2 = ink_dp4a_iq4_lo4_reg(v2);
          const uint32_t w3 = ink_dp4a_iq4_lo4_reg(v3);
          const uint32_t w4 = ink_dp4a_iq4_hi4_reg(v0);
          const uint32_t w5 = ink_dp4a_iq4_hi4_reg(v1);
          const uint32_t w6 = ink_dp4a_iq4_hi4_reg(v2);
          const uint32_t w7 = ink_dp4a_iq4_hi4_reg(v3);
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            if (k < nt) {
              const int64_t ent = tbase + tc + k;
              const int64_t hb  = ent * hq_stride + b * 8;
              const float dx = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[ent * blocks + b]));
              const uint4 ha = __ldg((const uint4 *)&l_hid_qs.data[hb]);
              const uint4 hb4 = __ldg((const uint4 *)&l_hid_qs.data[hb + 4]);
              int dp = __dp4a((int)w0, (int)ha.x, 0);
              dp = __dp4a((int)w1, (int)ha.y, dp);
              dp = __dp4a((int)w2, (int)ha.z, dp);
              dp = __dp4a((int)w3, (int)ha.w, dp);
              dp = __dp4a((int)w4, (int)hb4.x, dp);
              dp = __dp4a((int)w5, (int)hb4.y, dp);
              dp = __dp4a((int)w6, (int)hb4.z, dp);
              dp = __dp4a((int)w7, (int)hb4.w, dp);
              acc[k] = __fmaf_rn(dw * dx, (float)dp, acc[k]);
            }
          }
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nt) {
        if (kq > 0) sm_k[kq - 1][lane] = acc[k];
        __syncthreads();
        if (kq == 0 && r < nr) {
          const int64_t pair = (int64_t)__ldg(&l_sorted_pair.data[tbase + tc + k]);
          l_out.data[pair * nr + r] = (acc[k] + sm_k[0][lane]) + (sm_k[1][lane] + sm_k[2][lane]);
        }
        __syncthreads();
      }
    }
  }
#else
  (void)l_is_q8; (void)l_wq; (void)l_wd; (void)l_hid_qs; (void)l_hid_ds;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_pair; (void)l_out;
#endif
}

static __device__ __forceinline__ void ink_dp4a_e4m3x2_to_f32x2(uint16_t packed, float &f0, float &f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  f0 = ink_dp4a_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
  f1 = ink_dp4a_f16_to_f32((uint16_t)(h2 >> 16));
#else
  auto dec = [](uint32_t b) -> float {
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v = (e == 0u) ? ((float)m * (1.0f / 512.0f)) : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 128u) ? -v : v;
  };
  f0 = dec((uint32_t)(packed & 0xFFu));
  f1 = dec((uint32_t)(packed >> 8));
#endif
}

/* Vectorized CUDA C++ drop-in replacement for Coax ink_attn_online_sk:
 * - Overlapped K+V coalesced loads + hardware cvt.rn.f16x2.e4m3x2 FP8 decode
 * - Warp-shuffle QK & rel_bias reductions (zero pdot[2048] smem, only 2 __syncthreads per 8 keys!)
 * - Pure register Q, O, m, s per warp (0 B stack, 0 B spills!). */
extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_attn_online_sk(
    int64_t coax_items, int64_t dims0, int64_t dims1, int64_t kv_cap, int64_t pos0, int64_t np_sk,
    coax_v_f32 q, coax_v_f32 r, coax_v_f32 rel_bias, coax_v_f32 sinks,
    coax_v_u16 k_cache, coax_v_u16 v_cache,
    coax_v_f32 part_o, coax_v_f32 part_ms,
    int64_t flags, float thr_q, float thr_r, float tau_alpha, float tau_floor,
    coax_v_f32 qclip, coax_v_f32 rclip, coax_v_u32 pos_buf) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int tid  = (int)threadIdx.x;
  const int qi   = tid >> 5;   // 0..7 (query slot / K-V row within 8-key tile)
  const int ln   = tid & 31;   // 0..31 (4 head_dim elements: ln*4 .. ln*4+3)
  const int d0   = ln << 2;

  const int64_t p0        = (pos0 < 0) ? (int64_t)__ldg(&pos_buf.data[0]) : pos0;
  const int64_t n_head    = dims0 & 65535;
  const int64_t n_head_kv = (dims0 >> 16) & 65535;
  const int64_t head_dim  = (dims0 >> 32) & 65535;
  const int64_t n_rel     = (dims0 >> 48) & 65535;
  const int64_t extent    = dims1 & 16777215;
  const int64_t is_swa    = (dims1 >> 24) & 255;
  const int64_t swa       = (dims1 >> 32) & 16777215;
  const int64_t kv_fp8    = (dims1 >> 56) & 1;
  const int64_t np        = np_sk & 65535;
  const int64_t sk        = (np_sk >> 16) & 65535;
  const int64_t split     = item % sk;
  const int64_t base_item = item / sk;
  const int64_t gqa       = n_head / n_head_kv;
  const int64_t q_in_g    = (gqa < 8) ? gqa : 8;
  const int64_t t_step    = 8 / q_in_g;
  const int64_t g_chunks  = (gqa + q_in_g - 1) / q_in_g;
  const int64_t kv_g      = base_item % (n_head_kv * g_chunks);
  const int64_t tok0      = (base_item / (n_head_kv * g_chunks)) * t_step;
  const int64_t kv_h      = kv_g / g_chunks;
  const int64_t g0        = (kv_g % g_chunks) * q_in_g;

  int64_t tok_last = tok0 + t_step - 1;
  if (tok_last >= np) tok_last = np - 1;
  const int64_t pos_first = p0 + tok0;
  const int64_t pos_last  = p0 + tok_last;
  int64_t k_min = 0;
  if (is_swa != 0 && pos_first >= swa) k_min = pos_first - swa + 1;
  const int64_t n_keys_cta  = pos_last - k_min + 1;
  const int64_t n_tiles_tot = (n_keys_cta + 7) >> 3;
  const int64_t t_chunk     = (n_tiles_tot + sk - 1) / sk;
  const int64_t t_lo        = split * t_chunk;
  int64_t t_hi              = t_lo + t_chunk;
  if (t_hi > n_tiles_tot) t_hi = n_tiles_tot;

  const int64_t dt    = qi / q_in_g;
  const int64_t dg    = qi % q_in_g;
  const int64_t tok   = tok0 + dt;
  const int64_t qh    = kv_h * gqa + g0 + dg;
  const int     valid = (dt < t_step && tok < np && g0 + dg < gqa) ? 1 : 0;
  const int64_t h_idx = valid ? (tok * n_head + qh) : 0;

  if (t_lo >= t_hi) {
    if (valid && ln == 0) {
      int64_t mb = (h_idx * sk + split) * 2;
      part_ms.data[mb + 0] = -1.0e30f;
      part_ms.data[mb + 1] = 0.0f;
    }
    return;
  }

  __shared__ float sm_k[8][128];
  __shared__ float sm_v[8][128];
  __shared__ float sm_r[8][16];

  const int64_t s_pos   = p0 + tok;
  const int64_t s_start = (is_swa != 0 && s_pos >= swa) ? (s_pos - swa + 1) : 0;
  const float   s_sink  = valid ? __ldg(&sinks.data[h_idx]) : 0.0f;
  float tau = 1.0f;
  if (valid && tau_alpha != 0.0f) {
    float ratio = (float)(s_pos + 1) / tau_floor;
    if (ratio < 1.0f) ratio = 1.0f;
    tau = 1.0f + tau_alpha * logf(ratio);
  }

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (valid) {
    const float4 qv = __ldg((const float4 *)&q.data[h_idx * 128 + d0]);
    q0 = qv.x; q1 = qv.y; q2 = qv.z; q3 = qv.w;
    if ((flags & 1) != 0) {
      const float4 cv = __ldg((const float4 *)&qclip.data[qh * 128 + d0]);
      q0 *= cv.x; q1 *= cv.y; q2 *= cv.z; q3 *= cv.w;
    }
  }
  float qss = (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 16);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 8);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 4);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 2);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 1);
  if (valid) {
    float qfac = thr_q / (sqrtf(qss) + 1.0e-6f);
    if (qfac > 1.0f) qfac = 1.0f;
    float qm = qfac * tau;
    q0 *= qm; q1 *= qm; q2 *= qm; q3 *= qm;
  }

  float rv = 0.0f;
  if (valid && ln < 16) {
    rv = __ldg(&r.data[h_idx * 16 + ln]);
    if ((flags & 2) != 0) rv *= __ldg(&rclip.data[qh * 16 + ln]);
  }
  float rss = (ln < 16) ? (rv * rv) : 0.0f;
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 8);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 4);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 2);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 1);
  if (ln < 16) {
    float rfac = thr_r / (sqrtf(rss) + 1.0e-6f);
    if (rfac > 1.0f) rfac = 1.0f;
    sm_r[qi][ln] = valid ? (rv * rfac * tau) : 0.0f;
  }

  const float    scale     = rsqrtf((float)head_dim);
  const uint32_t n_kv_elem = (uint32_t)(n_head_kv * head_dim);
  const uint32_t kv_off    = (uint32_t)(kv_h * 128);
  const uint32_t cap32     = (uint32_t)kv_cap;
  const uint32_t k_min32   = (uint32_t)k_min;
  const uint32_t pos_last32 = (uint32_t)pos_last;
  const uint32_t ext32     = (uint32_t)extent;
  const uint32_t n_rel32   = (uint32_t)n_rel;
  const uint32_t sp32      = (uint32_t)s_pos;
  const uint32_t sst32     = (uint32_t)s_start;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_cur = -1.0e30f;
  float s_cur = 0.0f;

  for (uint32_t blk = (uint32_t)t_lo; blk < (uint32_t)t_hi; blk++) {
    const uint32_t k_base = k_min32 + (blk << 3);
    const uint32_t kp = k_base + (uint32_t)qi;
    float kf0 = 0.0f, kf1 = 0.0f, kf2 = 0.0f, kf3 = 0.0f;
    float vf0 = 0.0f, vf1 = 0.0f, vf2 = 0.0f, vf3 = 0.0f;
    if (kp <= pos_last32) {
      const uint32_t slot = (is_swa != 0) ? (kp % cap32) : kp;
      if (kv_fp8 != 0) {
        const uint32_t off = slot * (n_kv_elem >> 1) + (kv_off >> 1) + ((uint32_t)d0 >> 1);
        const uint32_t kw = __ldg((const uint32_t *)&k_cache.data[off]);
        const uint32_t vw = __ldg((const uint32_t *)&v_cache.data[off]);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw & 0xFFFFu), kf0, kf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw >> 16),     kf2, kf3);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw & 0xFFFFu), vf0, vf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw >> 16),     vf2, vf3);
      } else {
        const uint32_t off = slot * n_kv_elem + kv_off + (uint32_t)d0;
        const uint2 kw = __ldg((const uint2 *)&k_cache.data[off]);
        const uint2 vw = __ldg((const uint2 *)&v_cache.data[off]);
        kf0 = ink_dp4a_f16_to_f32((uint16_t)(kw.x & 0xFFFFu));
        kf1 = ink_dp4a_f16_to_f32((uint16_t)(kw.x >> 16));
        kf2 = ink_dp4a_f16_to_f32((uint16_t)(kw.y & 0xFFFFu));
        kf3 = ink_dp4a_f16_to_f32((uint16_t)(kw.y >> 16));
        vf0 = ink_dp4a_f16_to_f32((uint16_t)(vw.x & 0xFFFFu));
        vf1 = ink_dp4a_f16_to_f32((uint16_t)(vw.x >> 16));
        vf2 = ink_dp4a_f16_to_f32((uint16_t)(vw.y & 0xFFFFu));
        vf3 = ink_dp4a_f16_to_f32((uint16_t)(vw.y >> 16));
      }
    }
    *(float4 *)&sm_k[qi][d0] = make_float4(kf0, kf1, kf2, kf3);
    *(float4 *)&sm_v[qi][d0] = make_float4(vf0, vf1, vf2, vf3);
    __syncthreads();

    float sc_v[8];
    float m_new = m_cur;
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const float4 kv = *(const float4 *)&sm_k[kk][d0];
      float dot = __fmaf_rn(q0, kv.x, q1 * kv.y) + __fmaf_rn(q2, kv.z, q3 * kv.w);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
      const uint32_t skp = k_base + (uint32_t)kk;
      const int in_rng = (valid && skp >= sst32 && skp <= sp32) ? 1 : 0;
      const uint32_t dist = sp32 - skp;
      float rb_part = (in_rng && dist < ext32 && ln < 16) ? (__ldg(&rel_bias.data[dist * n_rel32 + (uint32_t)ln]) * sm_r[qi][ln]) : 0.0f;
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 8);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 4);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 2);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 1);
      float rb = __shfl_sync(0xFFFFFFFFu, rb_part, 0);
      float sv = in_rng ? (__fmaf_rn(dot, scale, rb) - s_sink) : -1.0e30f;
      sc_v[kk] = sv;
      if (sv > m_new) m_new = sv;
    }

    if (valid && m_new > -1.0e29f) {
      float alpha = (s_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      s_cur *= alpha;
      #pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        float sv = sc_v[kk];
        if (sv > -1.0e29f) {
          float w = expf(sv - m_new);
          s_cur += w;
          const float4 vv = *(const float4 *)&sm_v[kk][d0];
          o0 = __fmaf_rn(w, vv.x, o0);
          o1 = __fmaf_rn(w, vv.y, o1);
          o2 = __fmaf_rn(w, vv.z, o2);
          o3 = __fmaf_rn(w, vv.w, o3);
        }
      }
      m_cur = m_new;
    }
    __syncthreads();
  }

  if (valid) {
    const int64_t ob = (h_idx * sk + split) * 128 + d0;
    *(float4 *)&part_o.data[ob] = make_float4(o0, o1, o2, o3);
    if (ln == 0) {
      const int64_t mb = (h_idx * sk + split) * 2;
      part_ms.data[mb + 0] = m_cur;
      part_ms.data[mb + 1] = s_cur;
    }
  }
#else
  (void)dims0; (void)dims1; (void)kv_cap; (void)pos0; (void)np_sk;
  (void)q; (void)r; (void)rel_bias; (void)sinks; (void)k_cache; (void)v_cache;
  (void)part_o; (void)part_ms; (void)flags; (void)thr_q; (void)thr_r;
  (void)tau_alpha; (void)tau_floor; (void)qclip; (void)rclip; (void)pos_buf;
#endif
}

/* ============================================================================
 * RC-10C (psionic#1258) + RC-10E (psionic#1261):
 *   1. ink_tc_attn_gqa3_sk                : High-occupancy 4-warp (128t, 6 CTAs/SM) PDL GQA-3/4 split-K
 *                                           FlashAttention with strided 4-key tiles (0-ULP invariant across
 *                                           nb = 1..32 & branching tree mode) + InkTreeDesc mask/depth
 *   2. ink_tc120_mxfp8_moe_gu_situ_swz_nb16: 32-pair (128t) uint4-coalesced MXFP8 MoE GU+SiTU+MXFP8-pack
 *   3. ink_tc120_mxfp8_moe_dn_swz_16_nb16 : 16-row (1-warp, 32t) uint4-coalesced MXFP8 MoE Down (0 barriers)
 *   4. ink_tc120_attn_post_ffn_prep_b1    : Fused nb=1 sk_reduce + [LoRA ablate] + attn_post_conv + residual
 *                                           + ffn_mix + {rmsn_nvfp4 | rmsn_mxfp8 | ctrl_rms} (-84 launches)
 *   5. ink_tc_softcap_top2_s1 / s2        : Fused PDL softcap + top-2 output reduction
 *   6. ink_tc_tree_conv_commit_32 / kv / taps : <= 15 us winning-path KV + conv_all + dspark.taps compaction
 *   7. ink_tc_dspark_markov_step / fold_topk3_s1 / logits_topk3_s2 : 0-barrier warp-shuffle DSpark Top-3 tree
 * ============================================================================ */

static __device__ __forceinline__ void ink_pdl_launch_dep(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

extern "C" __global__ __launch_bounds__(128, 6) void ink_tc_attn_gqa3_sk(
    int64_t coax_items, int64_t dims0, int64_t dims1, int64_t kv_cap, int64_t pos0, int64_t np_sk,
    coax_v_f32 q, coax_v_f32 r, coax_v_f32 rel_bias, coax_v_f32 sinks,
    coax_v_u16 k_cache, coax_v_u16 v_cache,
    coax_v_f32 part_o, coax_v_f32 part_ms,
    int64_t flags, float thr_q, float thr_r, float tau_alpha, float tau_floor,
    coax_v_f32 qclip, coax_v_f32 rclip, coax_v_u32 pos_buf, coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int tid = (int)threadIdx.x;
  const int qi  = tid >> 5;   // 0..3
  const int ln  = tid & 31;   // 0..31
  const int d0  = ln << 2;

  const int64_t p0        = (pos0 < 0) ? (int64_t)__ldg(&pos_buf.data[0]) : pos0;
  const int64_t n_head    = dims0 & 65535;
  const int64_t n_head_kv = (dims0 >> 16) & 65535;
  const int64_t head_dim  = (dims0 >> 32) & 65535;
  const int64_t n_rel     = (dims0 >> 48) & 65535;
  const int64_t extent    = dims1 & 16777215;
  const int64_t is_swa    = (dims1 >> 24) & 255;
  const int64_t swa       = (dims1 >> 32) & 16777215;
  const int64_t kv_fp8    = (dims1 >> 56) & 1;
  const int64_t np        = np_sk & 65535;
  const int64_t sk        = (np_sk >> 16) & 65535;
  const int64_t split     = item % sk;
  const int64_t base_item = item / sk;
  const int64_t tok       = base_item / n_head_kv;
  const int64_t kv_h      = base_item % n_head_kv;
  const int64_t gqa       = n_head / n_head_kv;
  const int     tree_on   = (int)((flags >> 2) & 1);
  const int     valid     = (tok < np && qi < (int)gqa) ? 1 : 0;
  const int64_t qh        = kv_h * gqa + qi;
  const int64_t h_idx     = valid ? (tok * n_head + qh) : 0;

  __shared__ float   sm_k[4][128];
  __shared__ float   sm_v[4][128];
  __shared__ float   sm_r[4][16];
  __shared__ uint8_t sm_anc[32];

  int q_depth = (int)tok;
  if (tree_on && tok < np) {
    const uint8_t *t_dep = (const uint8_t *)(l_tree.data + 40);
    q_depth = (int)t_dep[tok];
    uint32_t amask = l_tree.data[tok];
    if (tid < 32) sm_anc[tid] = 0u;
    __syncthreads();
    if (tid < (int)np && ((amask >> tid) & 1u) != 0u) {
      sm_anc[t_dep[tid]] = (uint8_t)tid;
    }
    __syncthreads();
  }

  const int64_t s_pos   = p0 + (int64_t)q_depth;
  const int64_t s_start = (is_swa != 0 && s_pos >= swa) ? (s_pos - swa + 1) : 0;
  const uint32_t tile_min = (uint32_t)s_start >> 2;
  const uint32_t tile_max = (uint32_t)s_pos >> 2;
  const uint32_t sk32     = (uint32_t)sk;
  const uint32_t sp_mod   = (uint32_t)split;
  const uint32_t rem_m    = tile_min % sk32;
  const uint32_t tile_first = tile_min + ((sp_mod >= rem_m) ? (sp_mod - rem_m) : (sk32 - rem_m + sp_mod));

  if (tile_first > tile_max) {
    if (valid && ln == 0) {
      int64_t mb = (h_idx * sk + split) * 2;
      part_ms.data[mb + 0] = -1.0e30f;
      part_ms.data[mb + 1] = 0.0f;
    }
    ink_pdl_launch_dep();
    return;
  }

  const float s_sink = valid ? __ldg(&sinks.data[h_idx]) : 0.0f;
  float tau = 1.0f;
  if (valid && tau_alpha != 0.0f) {
    float ratio = (float)(s_pos + 1) / tau_floor;
    if (ratio < 1.0f) ratio = 1.0f;
    tau = 1.0f + tau_alpha * logf(ratio);
  }

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (valid) {
    const float4 qv = __ldg((const float4 *)&q.data[h_idx * 128 + d0]);
    q0 = qv.x; q1 = qv.y; q2 = qv.z; q3 = qv.w;
    if ((flags & 1) != 0) {
      const float4 cv = __ldg((const float4 *)&qclip.data[qh * 128 + d0]);
      q0 *= cv.x; q1 *= cv.y; q2 *= cv.z; q3 *= cv.w;
    }
  }
  float qss = (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 16);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 8);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 4);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 2);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 1);
  if (valid) {
    float qfac = thr_q / (sqrtf(qss) + 1.0e-6f);
    if (qfac > 1.0f) qfac = 1.0f;
    float qm = qfac * tau;
    q0 *= qm; q1 *= qm; q2 *= qm; q3 *= qm;
  }

  float rv = 0.0f;
  if (valid && ln < 16) {
    rv = __ldg(&r.data[h_idx * 16 + ln]);
    if ((flags & 2) != 0) rv *= __ldg(&rclip.data[qh * 16 + ln]);
  }
  float rss = (ln < 16) ? (rv * rv) : 0.0f;
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 8);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 4);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 2);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 1);
  if (ln < 16) {
    float rfac = thr_r / (sqrtf(rss) + 1.0e-6f);
    if (rfac > 1.0f) rfac = 1.0f;
    sm_r[qi][ln] = valid ? (rv * rfac * tau) : 0.0f;
  }
  __syncthreads();

  const float    scale     = rsqrtf((float)head_dim);
  const uint32_t n_kv_elem = (uint32_t)(n_head_kv * head_dim);
  const uint32_t kv_off    = (uint32_t)(kv_h * 128);
  const uint32_t cap32     = (uint32_t)kv_cap;
  const uint32_t ext32     = (uint32_t)extent;
  const uint32_t n_rel32   = (uint32_t)n_rel;
  const uint32_t sp32      = (uint32_t)s_pos;
  const uint32_t sst32     = (uint32_t)s_start;
  const uint32_t p0_32     = (uint32_t)p0;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_cur = -1.0e30f;
  float s_cur = 0.0f;

  for (uint32_t tile = tile_first; tile <= tile_max; tile += sk32) {
    const uint32_t k_base = tile << 2;
    const uint32_t kp = k_base + (uint32_t)qi;
    float kf0 = 0.0f, kf1 = 0.0f, kf2 = 0.0f, kf3 = 0.0f;
    float vf0 = 0.0f, vf1 = 0.0f, vf2 = 0.0f, vf3 = 0.0f;
    if (kp >= sst32 && kp <= sp32) {
      const uint32_t phys_kp = (tree_on && kp >= p0_32) ? (p0_32 + (uint32_t)sm_anc[kp - p0_32]) : kp;
      const uint32_t slot = (is_swa != 0 || tree_on) ? (phys_kp % cap32) : phys_kp;
      if (kv_fp8 != 0) {
        const uint32_t off = slot * (n_kv_elem >> 1) + (kv_off >> 1) + ((uint32_t)d0 >> 1);
        const uint32_t kw = __ldg((const uint32_t *)&k_cache.data[off]);
        const uint32_t vw = __ldg((const uint32_t *)&v_cache.data[off]);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw & 0xFFFFu), kf0, kf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw >> 16),     kf2, kf3);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw & 0xFFFFu), vf0, vf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw >> 16),     vf2, vf3);
      } else {
        const uint32_t off = slot * n_kv_elem + kv_off + (uint32_t)d0;
        const uint2 kw = __ldg((const uint2 *)&k_cache.data[off]);
        const uint2 vw = __ldg((const uint2 *)&v_cache.data[off]);
        kf0 = ink_dp4a_f16_to_f32((uint16_t)(kw.x & 0xFFFFu));
        kf1 = ink_dp4a_f16_to_f32((uint16_t)(kw.x >> 16));
        kf2 = ink_dp4a_f16_to_f32((uint16_t)(kw.y & 0xFFFFu));
        kf3 = ink_dp4a_f16_to_f32((uint16_t)(kw.y >> 16));
        vf0 = ink_dp4a_f16_to_f32((uint16_t)(vw.x & 0xFFFFu));
        vf1 = ink_dp4a_f16_to_f32((uint16_t)(vw.x >> 16));
        vf2 = ink_dp4a_f16_to_f32((uint16_t)(vw.y & 0xFFFFu));
        vf3 = ink_dp4a_f16_to_f32((uint16_t)(vw.y >> 16));
      }
    }
    *(float4 *)&sm_k[qi][d0] = make_float4(kf0, kf1, kf2, kf3);
    *(float4 *)&sm_v[qi][d0] = make_float4(vf0, vf1, vf2, vf3);
    __syncthreads();

    float sc_v[4];
    float m_new = m_cur;
    #pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const float4 kv = *(const float4 *)&sm_k[kk][d0];
      float dot = __fmaf_rn(q0, kv.x, q1 * kv.y) + __fmaf_rn(q2, kv.z, q3 * kv.w);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
      const uint32_t skp = k_base + (uint32_t)kk;
      const int in_rng = (valid && skp >= sst32 && skp <= sp32) ? 1 : 0;
      const uint32_t dist = sp32 - skp;
      float rb_part = (in_rng && dist < ext32 && ln < 16) ? (__ldg(&rel_bias.data[dist * n_rel32 + (uint32_t)ln]) * sm_r[qi][ln]) : 0.0f;
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 8);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 4);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 2);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 1);
      float rb = __shfl_sync(0xFFFFFFFFu, rb_part, 0);
      float sv = in_rng ? (__fmaf_rn(dot, scale, rb) - s_sink) : -1.0e30f;
      sc_v[kk] = sv;
      if (sv > m_new) m_new = sv;
    }

    if (valid && m_new > -1.0e29f) {
      float alpha = (s_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      s_cur *= alpha;
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        float sv = sc_v[kk];
        if (sv > -1.0e29f) {
          float w = expf(sv - m_new);
          s_cur += w;
          const float4 vv = *(const float4 *)&sm_v[kk][d0];
          o0 = __fmaf_rn(w, vv.x, o0);
          o1 = __fmaf_rn(w, vv.y, o1);
          o2 = __fmaf_rn(w, vv.z, o2);
          o3 = __fmaf_rn(w, vv.w, o3);
        }
      }
      m_cur = m_new;
    }
    __syncthreads();
  }

  ink_pdl_launch_dep();
  if (valid) {
    const int64_t ob = (h_idx * sk + split) * 128 + d0;
    *(float4 *)&part_o.data[ob] = make_float4(o0, o1, o2, o3);
    if (ln == 0) {
      const int64_t mb = (h_idx * sk + split) * 2;
      part_ms.data[mb + 0] = m_cur;
      part_ms.data[mb + 1] = s_cur;
    }
  }
#else
  (void)dims0; (void)dims1; (void)kv_cap; (void)pos0; (void)np_sk;
  (void)q; (void)r; (void)rel_bias; (void)sinks; (void)k_cache; (void)v_cache;
  (void)part_o; (void)part_ms; (void)flags; (void)thr_q; (void)thr_r;
  (void)tau_alpha; (void)tau_floor; (void)qclip; (void)rclip; (void)pos_buf; (void)l_tree;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_mxfp8_moe_gu_situ_swz_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols,
    float l_beta, float l_lb,
    int64_t l_exp_mx_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_x_mx, coax_v_u32 l_x_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_wts,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_ff <= 0 || (l_n_ff & 127) != 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t n_k32_ff = l_n_ff >> 5;
  int64_t t_idx = item / n_k32_ff, k32_ff = item % n_k32_ff;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  __shared__ int64_t sm_tok[16];
  __shared__ union {
    struct {
      uint32_t sm_x[2 * 16 * 32];
      uint32_t sm_xs[2 * 16];
    } gemm;
    float sm_gu[16][64];
  } sm;

  if (tid < 16) sm_tok[tid] = (tid < cnt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : -1;
  __syncthreads();

  float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t r16 = k32_ff * 4 + warp;
  int s_lane = g + ((lt & 1) << 3);
  const uint4 * __restrict__ wp4 = (const uint4 *)(l_w_mx.data + slot * l_exp_mx_words);
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  for (int64_t kt = 0; kt < n_k128; kt += 2) {
    int n_kb = (int)((n_k128 - kt < 2) ? (n_k128 - kt) : 2);
    int step_w = has1 ? 512 : 256;
    int tot_x = n_kb * step_w;
    for (int idx = tid; idx < tot_x; idx += 128) {
      int kl = idx / step_w, rem = idx % step_w;
      int c = rem >> 5, w = rem & 31;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_x[kl * 512 + c * 32 + w] = (tk >= 0) ? __ldg(&l_x_mx.data[tk * qwords + (kt + kl) * 32 + w]) : 0u;
    }
    int tot_s = n_kb * 16;
    if (tid < tot_s) {
      int kl = tid >> 4, c = tid & 15;
      int64_t tk = sm_tok[c];
      sm.gemm.sm_xs[kl * 16 + c] = (tk >= 0) ? __ldg(&l_x_sc.data[tk * n_k128 + kt + kl]) : 0u;
    }
    __syncthreads();
    #pragma unroll 2
    for (int kl = 0; kl < n_kb; kl++) {
      int64_t kb = kt + kl;
      int64_t wb = (r16 * n_k128 + kb) * 128;
      uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
      uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
      uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
      uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
      uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
      uint32_t sfb0 = sm.gemm.sm_xs[kl * 16 + g];
      int xb0 = kl * 512 + g * 32;
      ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, sm.gemm.sm_x[xb0 +  0 + lt], sm.gemm.sm_x[xb0 +  4 + lt], sfa, sfb0);
      ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, sm.gemm.sm_x[xb0 +  8 + lt], sm.gemm.sm_x[xb0 + 12 + lt], sfa, sfb0);
      ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, sm.gemm.sm_x[xb0 + 16 + lt], sm.gemm.sm_x[xb0 + 20 + lt], sfa, sfb0);
      ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, sm.gemm.sm_x[xb0 + 24 + lt], sm.gemm.sm_x[xb0 + 28 + lt], sfa, sfb0);
      if (has1) {
        uint32_t sfb1 = sm.gemm.sm_xs[kl * 16 + 8 + g];
        int xb1 = kl * 512 + (8 + g) * 32;
        ink_sm120_mma_mxfp8<0>(acc1, a0.x, a0.y, a0.z, a0.w, sm.gemm.sm_x[xb1 +  0 + lt], sm.gemm.sm_x[xb1 +  4 + lt], sfa, sfb1);
        ink_sm120_mma_mxfp8<1>(acc1, a1.x, a1.y, a1.z, a1.w, sm.gemm.sm_x[xb1 +  8 + lt], sm.gemm.sm_x[xb1 + 12 + lt], sfa, sfb1);
        ink_sm120_mma_mxfp8<2>(acc1, a2.x, a2.y, a2.z, a2.w, sm.gemm.sm_x[xb1 + 16 + lt], sm.gemm.sm_x[xb1 + 20 + lt], sfa, sfb1);
        ink_sm120_mma_mxfp8<3>(acc1, a3.x, a3.y, a3.z, a3.w, sm.gemm.sm_x[xb1 + 24 + lt], sm.gemm.sm_x[xb1 + 28 + lt], sfa, sfb1);
      }
    }
    __syncthreads();
  }
  int c0 = lt * 2, c1 = c0 + 1;
  int rl0 = warp * 16 + g, rl1 = rl0 + 8;
  if (c0 < cnt) { sm.sm_gu[c0][rl0] = acc0[0]; sm.sm_gu[c0][rl1] = acc0[2]; }
  if (c1 < cnt) { sm.sm_gu[c1][rl0] = acc0[1]; sm.sm_gu[c1][rl1] = acc0[3]; }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) { sm.sm_gu[c2][rl0] = acc1[0]; sm.sm_gu[c2][rl1] = acc1[2]; }
    if (c3 < cnt) { sm.sm_gu[c3][rl0] = acc1[1]; sm.sm_gu[c3][rl1] = acc1[3]; }
  }
  __syncthreads();

  uint8_t *sc_bytes = (uint8_t *)l_out_sc.data;
  for (int cb = 0; cb < cnt; cb += 4) {
    int c = cb + warp;
    if (c < cnt) {
      int64_t ent = tbase + c;
      float ew = __ldg(&l_wts.data[__ldg(&l_sorted_pair.data[ent])]);
      float gv = sm.sm_gu[c][lane * 2 + 0];
      float uv = sm.sm_gu[c][lane * 2 + 1];
      float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
      float act = l_beta * tanhf(gv / l_beta) * sig;
      float up  = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
      float yv  = act * up * ew;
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
      int64_t sub32 = ent * n_k32_ff + k32_ff;
      if ((lane & 3) == 0) l_out_mx.data[sub32 * 8 + (lane >> 2)] = e4;
      if (lane == 0) sc_bytes[sub32] = (uint8_t)sb;
    }
  }
  ink_pdl_launch_dep();
#else
  (void)l_beta; (void)l_lb; (void)l_exp_mx_words; (void)l_exp_sc_words;
  (void)l_w_mx; (void)l_w_sc; (void)l_x_mx; (void)l_x_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_wts;
  (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc120_mxfp8_moe_dn_swz_16_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols,
    int64_t l_exp_mx_words, int64_t l_exp_sc_words,
    coax_v_u32 l_w_mx, coax_v_u32 l_w_sc, coax_v_u32 l_h_mx, coax_v_u32 l_h_sc,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || (l_rows & 15) != 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int64_t rtiles16 = l_rows >> 4;
  int64_t t_idx = item / rtiles16, r16 = item % rtiles16;
  int cnt = (int)__ldg(&l_task_cnt.data[t_idx]);
  if (cnt <= 0) return;
  if (cnt > 16) cnt = 16;
  int64_t slot = (int64_t)__ldg(&l_task_slot.data[t_idx]);
  int64_t tbase = (int64_t)__ldg(&l_task_base.data[t_idx]);
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2;

  int lane = (int)threadIdx.x, g = lane >> 2, lt = lane & 3;
  __shared__ uint32_t sm_h[16 * 32];
  __shared__ uint32_t sm_hs[16];
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int has1 = (cnt > 8) ? 1 : 0;
  int64_t gr0 = r16 * 16 + g, gr1 = gr0 + 8;
  int s_lane = g + ((lt & 1) << 3);
  const uint4 * __restrict__ wp4 = (const uint4 *)(l_w_mx.data + slot * l_exp_mx_words);
  const uint32_t * __restrict__ wsp = l_w_sc.data + slot * l_exp_sc_words;

  ink_sm120_pdl_wait();
  if (cnt == 1) {
    #pragma unroll 2
    for (int64_t kb = 0; kb < n_k128; kb++) {
      int64_t wb = (r16 * n_k128 + kb) * 128;
      uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
      uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
      uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
      uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
      uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
      uint32_t xv = __ldg(&l_h_mx.data[tbase * qwords + kb * 32 + lane]);
      uint32_t sfb0 = (g == 0) ? __ldg(&l_h_sc.data[tbase * n_k128 + kb]) : 0u;
      uint32_t w0 = __shfl_sync(0xFFFFFFFFu, xv,  0 + lt), w1 = __shfl_sync(0xFFFFFFFFu, xv,  4 + lt);
      uint32_t w2 = __shfl_sync(0xFFFFFFFFu, xv,  8 + lt), w3 = __shfl_sync(0xFFFFFFFFu, xv, 12 + lt);
      uint32_t w4 = __shfl_sync(0xFFFFFFFFu, xv, 16 + lt), w5 = __shfl_sync(0xFFFFFFFFu, xv, 20 + lt);
      uint32_t w6 = __shfl_sync(0xFFFFFFFFu, xv, 24 + lt), w7 = __shfl_sync(0xFFFFFFFFu, xv, 28 + lt);
      ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, (g == 0) ? w0 : 0u, (g == 0) ? w1 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, (g == 0) ? w2 : 0u, (g == 0) ? w3 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, (g == 0) ? w4 : 0u, (g == 0) ? w5 : 0u, sfa, sfb0);
      ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, (g == 0) ? w6 : 0u, (g == 0) ? w7 : 0u, sfa, sfb0);
    }
  } else {
  for (int64_t kb = 0; kb < n_k128; kb++) {
    int64_t wb = (r16 * n_k128 + kb) * 128;
    uint32_t sfa = __ldg(&wsp[(r16 * n_k128 + kb) * 16 + s_lane]);
    uint4 a0 = __ldg(&wp4[wb +  0 + lane]);
    uint4 a1 = __ldg(&wp4[wb + 32 + lane]);
    uint4 a2 = __ldg(&wp4[wb + 64 + lane]);
    uint4 a3 = __ldg(&wp4[wb + 96 + lane]);
    for (int tk = 0; tk < cnt; tk++) {
      sm_h[tk * 32 + lane] = __ldg(&l_h_mx.data[(tbase + tk) * qwords + kb * 32 + lane]);
    }
    if (lane < cnt) sm_hs[lane] = __ldg(&l_h_sc.data[(tbase + lane) * n_k128 + kb]);
    __syncwarp();
    uint32_t sfb0 = (g < cnt) ? sm_hs[g] : 0u;
    ink_sm120_mma_mxfp8<0>(acc0, a0.x, a0.y, a0.z, a0.w, (g < cnt) ? sm_h[g * 32 +  0 + lt] : 0u, (g < cnt) ? sm_h[g * 32 +  4 + lt] : 0u, sfa, sfb0);
    ink_sm120_mma_mxfp8<1>(acc0, a1.x, a1.y, a1.z, a1.w, (g < cnt) ? sm_h[g * 32 +  8 + lt] : 0u, (g < cnt) ? sm_h[g * 32 + 12 + lt] : 0u, sfa, sfb0);
    ink_sm120_mma_mxfp8<2>(acc0, a2.x, a2.y, a2.z, a2.w, (g < cnt) ? sm_h[g * 32 + 16 + lt] : 0u, (g < cnt) ? sm_h[g * 32 + 20 + lt] : 0u, sfa, sfb0);
    ink_sm120_mma_mxfp8<3>(acc0, a3.x, a3.y, a3.z, a3.w, (g < cnt) ? sm_h[g * 32 + 24 + lt] : 0u, (g < cnt) ? sm_h[g * 32 + 28 + lt] : 0u, sfa, sfb0);
    if (has1) {
      int g8 = 8 + g;
      uint32_t sfb1 = (g8 < cnt) ? sm_hs[g8] : 0u;
      ink_sm120_mma_mxfp8<0>(acc1, a0.x, a0.y, a0.z, a0.w, (g8 < cnt) ? sm_h[g8 * 32 +  0 + lt] : 0u, (g8 < cnt) ? sm_h[g8 * 32 +  4 + lt] : 0u, sfa, sfb1);
      ink_sm120_mma_mxfp8<1>(acc1, a1.x, a1.y, a1.z, a1.w, (g8 < cnt) ? sm_h[g8 * 32 +  8 + lt] : 0u, (g8 < cnt) ? sm_h[g8 * 32 + 12 + lt] : 0u, sfa, sfb1);
      ink_sm120_mma_mxfp8<2>(acc1, a2.x, a2.y, a2.z, a2.w, (g8 < cnt) ? sm_h[g8 * 32 + 16 + lt] : 0u, (g8 < cnt) ? sm_h[g8 * 32 + 20 + lt] : 0u, sfa, sfb1);
      ink_sm120_mma_mxfp8<3>(acc1, a3.x, a3.y, a3.z, a3.w, (g8 < cnt) ? sm_h[g8 * 32 + 24 + lt] : 0u, (g8 < cnt) ? sm_h[g8 * 32 + 28 + lt] : 0u, sfa, sfb1);
    }
    __syncwarp();
  }
  }
  ink_pdl_launch_dep();
  int c0 = lt * 2, c1 = c0 + 1;
  if (c0 < cnt) {
    int64_t p0 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c0]) * l_rows;
    l_out.data[p0 + gr0] = acc0[0];
    l_out.data[p0 + gr1] = acc0[2];
  }
  if (c1 < cnt) {
    int64_t p1 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c1]) * l_rows;
    l_out.data[p1 + gr0] = acc0[1];
    l_out.data[p1 + gr1] = acc0[3];
  }
  if (has1) {
    int c2 = 8 + c0, c3 = c2 + 1;
    if (c2 < cnt) {
      int64_t p2 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c2]) * l_rows;
      l_out.data[p2 + gr0] = acc1[0];
      l_out.data[p2 + gr1] = acc1[2];
    }
    if (c3 < cnt) {
      int64_t p3 = (int64_t)__ldg(&l_sorted_pair.data[tbase + c3]) * l_rows;
      l_out.data[p3 + gr0] = acc1[1];
      l_out.data[p3 + gr1] = acc1[3];
    }
  }
#else
  (void)l_exp_mx_words; (void)l_exp_sc_words;
  (void)l_w_mx; (void)l_w_sc; (void)l_h_mx; (void)l_h_sc;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_pair; (void)l_out;
#endif
}

/* Fused nb=1 (coax_items = 1, 256t):
 *   O_proj split-K reduce + optional 0-ULP LoRA ablation + attn_post_conv + residual/block_start
 *   + FFN block-mix + {mode 1: rmsn_nvfp4 | mode 2: rmsn_mxfp8 | mode 3: ctrl_rms}.
 *   Collapses 3 launches -> 1 on looped layers and 2 launches -> 1 on prelude/coda (-84 launches/step!). */
extern "C" __global__ __launch_bounds__(256, 2) void ink_tc120_attn_post_ffn_prep_b1(
    int64_t coax_items, int64_t l_dim, int64_t l_sk, int64_t l_flags,
    int64_t l_dir_off, int64_t l_n_blocks_after, int64_t l_stride, int64_t l_w_ffn,
    float l_eps, float l_gscale,
    coax_v_f32 l_part, coax_v_f32 l_dirs, coax_v_f32 l_post_w, coax_v_f32 l_hist,
    coax_v_f32 l_cur, coax_v_f32 l_blk, coax_v_f32 l_blocks, coax_v_f32 l_ffn_query,
    coax_v_f32 l_arena, coax_v_f32 l_msg,
    coax_v_f32 l_norm_out, coax_v_u32 l_out_q, coax_v_u32 l_out_sc, coax_v_f32 l_ctrl_inv) {
  if ((int64_t)blockIdx.x >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 63) != 0) return;
#if INK_SM120A_ENABLED
  __shared__ float pss[2304];
  __shared__ float pdq[2304];
  __shared__ float mss[144];
  __shared__ float mdq[144];
  __shared__ float invs[16], scores[16], coef[16];
  __shared__ uint32_t sm_s[144];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int block_start = (int)(l_flags & 1);
  int ablate_on   = (int)((l_flags >> 1) & 1);
  int ffn_mode    = (int)((l_flags >> 2) & 7); // 1=nvfp4, 2=mxfp8, 3=ctrl_rms
  int rg          = (int)(l_dim >> 6);
  int g4_end      = (rg + 3) >> 2;

  ink_sm120_pdl_wait();
  int sub = tid >> 6, loc64 = tid & 63;
  for (int g4 = 0; g4 < g4_end; g4++) {
    int item_g = g4 * 4 + sub;
    int64_t c = (int64_t)item_g * 64 + loc64;
    float x3 = 0.0f;
    if (c < l_dim) {
      if (l_sk <= 1) x3 = l_part.data[c];
      else { for (int64_t k = 0; k < l_sk; k++) x3 += l_part.data[k * l_dim + c]; }
      pss[c] = x3;
    }
    if (ablate_on) {
      float p = (c < l_dim) ? (x3 * __ldg(&l_dirs.data[l_dir_off + c])) : 0.0f;
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      if (lane == 0) pdq[g4 * 8 + warp] = p;
    }
  }
  float along = 0.0f;
  if (ablate_on) {
    __syncthreads();
    if (tid < 64) {
      float sdot = (tid < rg) ? (pdq[tid * 2 + 0] + pdq[tid * 2 + 1]) : 0.0f;
      sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 16);
      sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 8);
      sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 4);
      sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 2);
      sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 1);
      if (lane == 0) invs[warp] = sdot;
    }
    __syncthreads();
    along = invs[0] + invs[1];
    __syncthreads();
  }
  float s5 = sqrtf(5.0f), inv_s5 = 1.0f / sqrtf(5.0f);
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t c = (int64_t)k * 256 + tid;
    if (c < l_dim) {
      float x3 = pss[c];
      if (ablate_on) x3 -= along * __ldg(&l_dirs.data[l_dir_off + c]);
      float x0 = l_hist.data[c * 3 + 0], x1 = l_hist.data[c * 3 + 1], x2 = l_hist.data[c * 3 + 2];
      float w0 = l_post_w.data[c * 4 + 0], w1 = l_post_w.data[c * 4 + 1];
      float w2 = l_post_w.data[c * 4 + 2], w3 = l_post_w.data[c * 4 + 3];
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      float y = ablate_on ? ((x3 + acc) * inv_s5) : ((x3 + acc) / s5);
      float old_c = l_cur.data[c];
      if (block_start) {
        l_blk.data[c] = old_c;
        l_cur.data[c] = y;
      } else {
        l_cur.data[c] = old_c + y;
      }
      l_hist.data[c * 3 + 0] = x1;
      l_hist.data[c * 3 + 1] = x2;
      l_hist.data[c * 3 + 2] = x3;
    }
  }
  __syncthreads();

  ink_tc_mix_256_impl(tid, l_dim, l_n_blocks_after, l_stride, 0, 0,
                      l_blocks.data, l_cur.data, l_ffn_query.data,
                      pss, pss, pdq, mss, mdq, invs, scores, coef);

  if (ffn_mode == 3) {
    float sc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t i = (int64_t)k * 256 + tid;
      if (i < l_dim) {
        float v = pss[i];
        l_norm_out.data[i] = v;
        sc = __fmaf_rn(v, v, sc);
      }
    }
    pdq[tid] = sc;
    __syncthreads();
    if (tid < 16) {
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
      mss[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      float tot_c = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) tot_c += mss[j];
      l_ctrl_inv.data[0] = 1.0f / sqrtf(tot_c / (float)l_dim + 0.000001f);
    }
    __syncthreads();
    int64_t gb = 3 * l_stride;
    float sm_m = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t i = (int64_t)k * 256 + tid;
      if (i < l_dim) { float m = l_msg.data[gb + i]; sm_m = __fmaf_rn(m, m, sm_m); }
    }
    pdq[tid] = sm_m;
    __syncthreads();
    if (tid < 16) {
      float s = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) s += pdq[tid * 16 + j];
      mss[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
      float tot_m = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) tot_m += mss[j];
      l_ctrl_inv.data[1] = 1.0f / sqrtf(tot_m / (float)l_dim + 0.000001f);
    }
    ink_pdl_launch_dep();
    return;
  }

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

  if (ffn_mode == 1) {
    float gs = (l_gscale > 0.0f) ? l_gscale : 1.0f;
    int64_t n_k64 = l_dim >> 6;
    for (int64_t k0 = 0; k0 < n_k64; k0 += 4) {
      int64_t k64 = k0 + sub;
      if (k64 < n_k64) {
        int64_t i = (k64 << 6) + loc64;
        float yv = pss[i] * inv * l_arena.data[l_w_ffn + i];
        l_norm_out.data[i] = yv;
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
        if ((loc64 & 7) == 0) l_out_q.data[k64 * 8 + (loc64 >> 3)] = e8;
        if ((loc64 & 15) == 0) sm_s[k64 * 4 + (loc64 >> 4)] = sb;
      }
    }
    __syncthreads();
    if (tid < n_k64) {
      l_out_sc.data[tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  } else if (ffn_mode == 2 && (l_dim & 127) == 0) {
    int64_t n_k128 = l_dim >> 7;
    if (tid < 128) {
      for (int64_t k128 = 0; k128 < n_k128; k128++) {
        int64_t i = (k128 << 7) + tid;
        float yv = pss[i] * inv * l_arena.data[l_w_ffn + i];
        l_norm_out.data[i] = yv;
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
        if ((lane & 3) == 0) l_out_q.data[k128 * 32 + (tid >> 2)] = e4;
        if (lane == 0) sm_s[k128 * 4 + warp] = sb;
      }
    }
    __syncthreads();
    if (tid < n_k128) {
      l_out_sc.data[tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  }
  ink_pdl_launch_dep();
#else
  (void)l_sk; (void)l_flags; (void)l_dir_off; (void)l_n_blocks_after; (void)l_stride; (void)l_w_ffn;
  (void)l_eps; (void)l_gscale; (void)l_part; (void)l_dirs; (void)l_post_w; (void)l_hist;
  (void)l_cur; (void)l_blk; (void)l_blocks; (void)l_ffn_query; (void)l_arena; (void)l_msg;
  (void)l_norm_out; (void)l_out_q; (void)l_out_sc; (void)l_ctrl_inv;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc120_rmsn_mxfp8_pdl(
    int64_t coax_items, int64_t l_dim, int64_t l_np, int64_t l_stack, int64_t l_xsingle,
    int64_t l_write_f32, float l_eps, int64_t l_w0, int64_t l_w1, int64_t l_w2,
    coax_v_f32 l_arena, coax_v_f32 l_x, coax_v_f32 l_out_f32, coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 127) != 0 || l_np <= 0) return;
#if INK_SM120A_ENABLED
  __shared__ float pdq[256], mss[16];
  __shared__ uint32_t sm_s[72];
  int tid = (int)threadIdx.x, sub = tid >> 7, loc = tid & 127, warp_l = loc >> 5, lane = tid & 31;
  ink_sm120_pdl_wait();
  int64_t v = item / l_np, tok = item % l_np;
  int64_t xb = ((l_xsingle != 0) ? 0 : v) * l_stack + tok * l_dim;
  int64_t ob = v * l_stack + tok * l_dim;
  int64_t wb = (v == 0) ? l_w0 : ((v == 1) ? l_w1 : l_w2);
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) { float xv = l_x.data[xb + i]; ss = __fmaf_rn(xv, xv, ss); }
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
  int64_t n_k128 = l_dim >> 7, mx_base = ob >> 2, sc_base = ob >> 7;
  for (int64_t k0 = 0; k0 < n_k128; k0 += 2) {
    int64_t k128 = k0 + sub;
    if (k128 < n_k128) {
      int64_t i = (k128 << 7) + loc;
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
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (loc >> 2)] = e4;
      if (lane == 0) sm_s[k128 * 4 + warp_l] = sb;
    }
  }
  __syncthreads();
  if (tid < n_k128) {
    l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
  ink_pdl_launch_dep();
#else
  (void)l_stack; (void)l_xsingle; (void)l_write_f32; (void)l_eps; (void)l_w0; (void)l_w1; (void)l_w2;
  (void)l_arena; (void)l_x; (void)l_out_f32; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc120_rmsn_nvfp4_pdl(
    int64_t coax_items, int64_t l_dim, int64_t l_write_f32, float l_eps, float l_gscale,
    int64_t l_w0, coax_v_f32 l_arena, coax_v_f32 l_x, coax_v_f32 l_out_f32,
    coax_v_u32 l_out_nv, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_dim <= 0 || l_dim > 2304 || (l_dim & 63) != 0) return;
#if INK_SM120A_ENABLED
  __shared__ float pdq[256], mss[16];
  __shared__ uint32_t sm_s[144];
  int tid = (int)threadIdx.x, sub = tid >> 6, loc64 = tid & 63;
  ink_sm120_pdl_wait();
  int64_t xb = item * l_dim, n_k64 = l_dim >> 6;
  int64_t nv_base = item * (l_dim >> 3), sc_base = item * n_k64;
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; k++) {
    int64_t i = (int64_t)k * 256 + tid;
    if (i < l_dim) { float xv = l_x.data[xb + i]; ss = __fmaf_rn(xv, xv, ss); }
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
  for (int64_t k0 = 0; k0 < n_k64; k0 += 4) {
    int64_t k64 = k0 + sub;
    if (k64 < n_k64) {
      int64_t i = (k64 << 6) + loc64;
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
      if ((loc64 & 7) == 0) l_out_nv.data[nv_base + k64 * 8 + (loc64 >> 3)] = e8;
      if ((loc64 & 15) == 0) sm_s[k64 * 4 + (loc64 >> 4)] = sb;
    }
  }
  __syncthreads();
  if (tid < n_k64) {
    l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
  ink_pdl_launch_dep();
#else
  (void)l_write_f32; (void)l_eps; (void)l_gscale; (void)l_w0;
  (void)l_arena; (void)l_x; (void)l_out_f32; (void)l_out_nv; (void)l_out_sc;
#endif
}

/* Fused PDL softcap + Top-2 stage 1 (64 CTAs x 256t) & stage 2 (1 CTA x 64t). */
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_softcap_top2_s1(
    int64_t coax_items, int64_t l_nv, float l_cap,
    coax_v_f32 l_logits, coax_v_f32 l_out_vals, coax_v_u32 l_out_ids) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nv <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float sv[16];
  __shared__ uint32_t si[16];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t chunk = (l_nv + 63) >> 6;
  int64_t lo = item * chunk, hi = lo + chunk;
  if (hi > l_nv) hi = l_nv;
  int do_cap = (l_cap > 0.0f) ? 1 : 0;
  float inv_cap = do_cap ? (1.0f / l_cap) : 0.0f;
  float b1v = -1.0e30f, b2v = -1.0e30f;
  uint32_t b1i = 0xFFFFFFFFu, b2i = 0xFFFFFFFFu;
  for (int64_t i = lo + tid; i < hi; i += 256) {
    float v = l_logits.data[i];
    if (do_cap) {
      v = l_cap * ink_tc_tanh_exact(v * inv_cap);
      l_logits.data[i] = v;
    }
    uint32_t id = (uint32_t)i;
    if (v > b1v || (v == b1v && id < b1i)) {
      b2v = b1v; b2i = b1i; b1v = v; b1i = id;
    } else if (v > b2v || (v == b2v && id < b2i)) {
      b2v = v; b2i = id;
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float o1v = __shfl_xor_sync(0xFFFFFFFFu, b1v, off);
    uint32_t o1i = __shfl_xor_sync(0xFFFFFFFFu, b1i, off);
    float o2v = __shfl_xor_sync(0xFFFFFFFFu, b2v, off);
    uint32_t o2i = __shfl_xor_sync(0xFFFFFFFFu, b2i, off);
    if (o1i != 0xFFFFFFFFu) {
      if (o1v > b1v || (o1v == b1v && o1i < b1i)) {
        b2v = b1v; b2i = b1i; b1v = o1v; b1i = o1i;
      } else if (o1i != b1i && (o1v > b2v || (o1v == b2v && o1i < b2i))) {
        b2v = o1v; b2i = o1i;
      }
    }
    if (o2i != 0xFFFFFFFFu && o2i != b1i && (o2v > b2v || (o2v == b2v && o2i < b2i))) {
      b2v = o2v; b2i = o2i;
    }
  }
  if (lane == 0) {
    sv[warp * 2 + 0] = b1v; si[warp * 2 + 0] = b1i;
    sv[warp * 2 + 1] = b2v; si[warp * 2 + 1] = b2i;
  }
  __syncthreads();
  if (tid < 16) {
    float v = sv[tid];
    uint32_t id = si[tid];
    float t1v = v, t2v = -1.0e30f;
    uint32_t t1i = id, t2i = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      float o1v = __shfl_xor_sync(0xFFFFu, t1v, off);
      uint32_t o1i = __shfl_xor_sync(0xFFFFu, t1i, off);
      float o2v = __shfl_xor_sync(0xFFFFu, t2v, off);
      uint32_t o2i = __shfl_xor_sync(0xFFFFu, t2i, off);
      if (o1i != 0xFFFFFFFFu) {
        if (o1v > t1v || (o1v == t1v && o1i < t1i)) {
          t2v = t1v; t2i = t1i; t1v = o1v; t1i = o1i;
        } else if (o1i != t1i && (o1v > t2v || (o1v == t2v && o1i < t2i))) {
          t2v = o1v; t2i = o1i;
        }
      }
      if (o2i != 0xFFFFFFFFu && o2i != t1i && (o2v > t2v || (o2v == t2v && o2i < t2i))) {
        t2v = o2v; t2i = o2i;
      }
    }
    if (tid == 0) {
      l_out_vals.data[item * 2 + 0] = t1v;
      l_out_vals.data[item * 2 + 1] = t2v;
      l_out_ids.data[item * 2 + 0]  = t1i;
      l_out_ids.data[item * 2 + 1]  = t2i;
    }
  }
  ink_pdl_launch_dep();
#else
  (void)l_cap; (void)l_logits; (void)l_out_vals; (void)l_out_ids;
#endif
}

extern "C" __global__ __launch_bounds__(64, 4) void ink_tc_top2_s2(
    int64_t coax_items, int64_t l_n_parts,
    coax_v_f32 l_vals, coax_v_u32 l_ids, coax_v_f32 l_argmax_vals_64,
    coax_v_u32 l_out_argmax, coax_v_u32 l_out_top2) {
  if ((int64_t)blockIdx.x >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float sv[4];
  __shared__ uint32_t si[4];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < l_n_parts) l_argmax_vals_64.data[tid] = l_vals.data[tid * 2 + 0];
  float b1v = -1.0e30f, b2v = -1.0e30f;
  uint32_t b1i = 0xFFFFFFFFu, b2i = 0xFFFFFFFFu;
  int tot = (int)(l_n_parts * 2);
  for (int idx = tid; idx < tot; idx += 64) {
    float v = l_vals.data[idx];
    uint32_t id = l_ids.data[idx];
    if (id != 0xFFFFFFFFu) {
      if (v > b1v || (v == b1v && id < b1i)) {
        b2v = b1v; b2i = b1i; b1v = v; b1i = id;
      } else if (id != b1i && (v > b2v || (v == b2v && id < b2i))) {
        b2v = v; b2i = id;
      }
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float o1v = __shfl_xor_sync(0xFFFFFFFFu, b1v, off);
    uint32_t o1i = __shfl_xor_sync(0xFFFFFFFFu, b1i, off);
    float o2v = __shfl_xor_sync(0xFFFFFFFFu, b2v, off);
    uint32_t o2i = __shfl_xor_sync(0xFFFFFFFFu, b2i, off);
    if (o1i != 0xFFFFFFFFu) {
      if (o1v > b1v || (o1v == b1v && o1i < b1i)) {
        b2v = b1v; b2i = b1i; b1v = o1v; b1i = o1i;
      } else if (o1i != b1i && (o1v > b2v || (o1v == b2v && o1i < b2i))) {
        b2v = o1v; b2i = o1i;
      }
    }
    if (o2i != 0xFFFFFFFFu && o2i != b1i && (o2v > b2v || (o2v == b2v && o2i < b2i))) {
      b2v = o2v; b2i = o2i;
    }
  }
  if (lane == 0) {
    sv[warp * 2 + 0] = b1v; si[warp * 2 + 0] = b1i;
    sv[warp * 2 + 1] = b2v; si[warp * 2 + 1] = b2i;
  }
  __syncthreads();
  if (tid == 0) {
    float f1v = -1.0e30f, f2v = -1.0e30f;
    uint32_t f1i = 0xFFFFFFFFu, f2i = 0xFFFFFFFFu;
    for (int j = 0; j < 4; j++) {
      float v = sv[j]; uint32_t id = si[j];
      if (id != 0xFFFFFFFFu) {
        if (v > f1v || (v == f1v && id < f1i)) {
          f2v = f1v; f2i = f1i; f1v = v; f1i = id;
        } else if (id != f1i && (v > f2v || (v == f2v && id < f2i))) {
          f2v = v; f2i = id;
        }
      }
    }
    if (f2i == 0xFFFFFFFFu) { f2i = 0u; f2v = f1v; }
    l_out_argmax.data[0] = f1i;
    l_out_top2.data[0]   = f1i;
    l_out_top2.data[1]   = f2i;
    l_out_top2.data[2]   = __float_as_uint(f1v);
    l_out_top2.data[3]   = __float_as_uint(f2v);
  }
  ink_pdl_launch_dep();
#else
  (void)l_n_parts; (void)l_vals; (void)l_ids; (void)l_argmax_vals_64; (void)l_out_argmax; (void)l_out_top2;
#endif
}

/* Winning-path shortconv commit + multi-layer KV & DSpark tap compaction (<= 15 us total!). */
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_tree_conv_commit_32(
    int64_t coax_items, int64_t l_n_slots, int64_t l_n_kv, int64_t l_d, int64_t l_got, int64_t l_log_cap,
    coax_v_u32 l_path, coax_v_f32 l_bak, coax_v_f32 l_raw_log, coax_v_f32 l_conv_all) {
  int64_t item = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
  int64_t slot_ch = 2 * l_n_kv + 2 * l_d;
  if (item >= l_n_slots * slot_ch || (int64_t)blockIdx.x >= coax_items || l_got <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  int64_t il = item / slot_ch;
  int64_t loc = item % slot_ch;
  int64_t h0 = (il * slot_ch + loc) * 3;
  int64_t rslot = il * l_log_cap * slot_ch;
  int64_t ch_dim, rbase, c;
  if (loc < l_n_kv) {
    ch_dim = l_n_kv; rbase = rslot; c = loc;
  } else if (loc < 2 * l_n_kv) {
    ch_dim = l_n_kv; rbase = rslot + l_log_cap * l_n_kv; c = loc - l_n_kv;
  } else if (loc < 2 * l_n_kv + l_d) {
    ch_dim = l_d; rbase = rslot + 2 * l_log_cap * l_n_kv; c = loc - 2 * l_n_kv;
  } else {
    ch_dim = l_d; rbase = rslot + 2 * l_log_cap * l_n_kv + l_log_cap * l_d; c = loc - 2 * l_n_kv - l_d;
  }
  if (l_got >= 3) {
    int64_t p0 = (int64_t)l_path.data[l_got - 3];
    int64_t p1 = (int64_t)l_path.data[l_got - 2];
    int64_t p2 = (int64_t)l_path.data[l_got - 1];
    l_conv_all.data[h0 + 0] = l_raw_log.data[rbase + p0 * ch_dim + c];
    l_conv_all.data[h0 + 1] = l_raw_log.data[rbase + p1 * ch_dim + c];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + p2 * ch_dim + c];
  } else if (l_got == 2) {
    int64_t p0 = (int64_t)l_path.data[0];
    int64_t p1 = (int64_t)l_path.data[1];
    l_conv_all.data[h0 + 0] = l_bak.data[h0 + 2];
    l_conv_all.data[h0 + 1] = l_raw_log.data[rbase + p0 * ch_dim + c];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + p1 * ch_dim + c];
  } else {
    int64_t p0 = (int64_t)l_path.data[0];
    l_conv_all.data[h0 + 0] = l_bak.data[h0 + 1];
    l_conv_all.data[h0 + 1] = l_bak.data[h0 + 2];
    l_conv_all.data[h0 + 2] = l_raw_log.data[rbase + p0 * ch_dim + c];
  }
  ink_pdl_launch_dep();
#else
  (void)l_path; (void)l_bak; (void)l_raw_log; (void)l_conv_all; (void)l_log_cap;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_tree_kv_compact_all(
    int64_t coax_items, int64_t l_pos0, int64_t l_got, int64_t l_row_u16,
    coax_v_u32 l_kv_ptrs, coax_v_u32 l_path) {
  int64_t il = (int64_t)blockIdx.x;
  if (il >= coax_items || l_got <= 1 || l_row_u16 <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const uint64_t *kv_p64 = (const uint64_t *)l_kv_ptrs.data;
  uint16_t *kv_k = (uint16_t *)(uintptr_t)kv_p64[il * 3 + 0];
  uint16_t *kv_v = (uint16_t *)(uintptr_t)kv_p64[il * 3 + 1];
  int64_t cap    = (int64_t)kv_p64[il * 3 + 2];
  int tid = (int)threadIdx.x;
  for (int64_t d = 1; d < l_got; d++) {
    int64_t src_node = (int64_t)l_path.data[d];
    if (src_node != d) {
      int64_t src_slot = (l_pos0 + src_node) % cap;
      int64_t dst_slot = (l_pos0 + d) % cap;
      for (int64_t i = tid; i < l_row_u16; i += 256) {
        kv_k[dst_slot * l_row_u16 + i] = kv_k[src_slot * l_row_u16 + i];
        kv_v[dst_slot * l_row_u16 + i] = kv_v[src_slot * l_row_u16 + i];
      }
    }
    __syncthreads();
  }
  ink_pdl_launch_dep();
#else
  (void)l_pos0; (void)l_kv_ptrs; (void)l_path;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_tree_taps_compact(
    int64_t coax_items, int64_t l_stride_nb, int64_t l_got, int64_t l_dim,
    coax_v_u32 l_path, coax_v_f32 l_taps) {
  int64_t tap_k = (int64_t)blockIdx.x;
  if (tap_k >= coax_items || l_got <= 1 || l_dim <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  int tid = (int)threadIdx.x;
  float *base = l_taps.data + tap_k * l_stride_nb * l_dim;
  for (int64_t d = 1; d < l_got; d++) {
    int64_t src_node = (int64_t)l_path.data[d];
    if (src_node != d) {
      for (int64_t i = tid; i < l_dim; i += 256) {
        base[d * l_dim + i] = base[src_node * l_dim + i];
      }
    }
    __syncthreads();
  }
  ink_pdl_launch_dep();
#else
  (void)l_stride_nb; (void)l_path; (void)l_taps;
#endif
}

/* Zero-barrier warp-shuffle PDL DSpark MarkovHead with Top-3 per step + alt depth-2 branch. */
extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_dspark_markov_step(
    int64_t coax_items, int64_t l_tok_slot, int64_t l_ctx_step, int64_t l_zero_state,
    coax_v_u32 l_tok_buf, coax_v_u32 l_mw1_q, coax_v_u16 l_mw1_d,
    coax_v_u16 l_rnn_w_step, coax_v_f32 l_rnn_ctx, coax_v_u16 l_rnn_bias,
    coax_v_f32 l_st_in, coax_v_f32 l_st_out, coax_v_f32 l_latent) {
  int64_t cta = (int64_t)blockIdx.x;
  if (cta >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float tg_st[256];
  __shared__ float tg_em[256];
  int tid = (int)threadIdx.x;
  int64_t pt = (int64_t)l_tok_buf.data[l_tok_slot];
  tg_st[tid] = (l_zero_state != 0) ? 0.0f : l_st_in.data[tid];
  int b = tid >> 5, loc = tid & 31, byte_i = loc & 15;
  uint32_t w = __ldg(&l_mw1_q.data[(pt * 8 + b) * 4 + (byte_i >> 2)]);
  uint32_t by = (w >> (uint32_t)((byte_i & 3) * 8)) & 255u;
  uint32_t q = (loc < 16) ? (by & 15u) : (by >> 4);
  int8_t qi8 = (int8_t)(ink_dp4a_iq4_lut4_reg(q) & 0xFFu);
  tg_em[tid] = ink_dp4a_f16_to_f32(__ldg(&l_mw1_d.data[pt * 8 + b])) * (float)qi8;
  __syncthreads();

  int warp = tid >> 5, lane = tid & 31;
  int64_t idx = cta * 8 + warp;
  int64_t rg = idx * 512, rc = (256 + idx) * 512, ro = (512 + idx) * 512;
  float g = 0.0f, c = 0.0f, o = 0.0f;
  int k0 = lane * 8;
  #pragma unroll
  for (int dk = 0; dk < 8; dk++) {
    int k = k0 + dk;
    float xs = tg_st[k], xe = tg_em[k];
    float wgs = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rg + k]) << 16);
    float wge = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rg + 256 + k]) << 16);
    float wcs = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rc + k]) << 16);
    float wce = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[rc + 256 + k]) << 16);
    float wos = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[ro + k]) << 16);
    float woe = __uint_as_float((uint32_t)__ldg(&l_rnn_w_step.data[ro + 256 + k]) << 16);
    g += wgs * xs + wge * xe;
    c += wcs * xs + wce * xe;
    o += wos * xs + woe * xe;
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    g += __shfl_xor_sync(0xFFFFFFFFu, g, off);
    c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
    o += __shfl_xor_sync(0xFFFFFFFFu, o, off);
  }
  if (lane == 0) {
    int64_t cb = l_ctx_step * 768;
    float bg = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[idx]) << 16);
    float bc = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[256 + idx]) << 16);
    float bo = __uint_as_float((uint32_t)__ldg(&l_rnn_bias.data[512 + idx]) << 16);
    float gx = g + l_rnn_ctx.data[cb + idx] + bg;
    float gv = (gx >= 0.0f) ? (1.0f / (1.0f + expf(-gx))) : (expf(gx) / (1.0f + expf(gx)));
    float cv = ink_tc_tanh_exact(c + l_rnn_ctx.data[cb + 256 + idx] + bc);
    float ov = ink_tc_tanh_exact(o + l_rnn_ctx.data[cb + 512 + idx] + bo);
    l_st_out.data[idx] = gv * tg_st[idx] + (1.0f - gv) * cv;
    l_latent.data[idx] = ov;
  }
  ink_pdl_launch_dep();
#else
  (void)l_tok_slot; (void)l_ctx_step; (void)l_zero_state;
  (void)l_tok_buf; (void)l_mw1_q; (void)l_mw1_d;
  (void)l_rnn_w_step; (void)l_rnn_ctx; (void)l_rnn_bias;
  (void)l_st_in; (void)l_st_out; (void)l_latent;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dspark_fold_topk3_s1(
    int64_t coax_items, int64_t l_nv, int64_t l_step_idx, float l_cap,
    coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_f32 l_latent,
    coax_v_f32 l_base, coax_v_f32 l_fold_b,
    coax_v_f32 l_out_m3, coax_v_u32 l_out_i3, coax_v_f32 l_out_s) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nv <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ int32_t sm_xq[64];
  __shared__ float sm_xsc[8];
  __shared__ float sm_m[32 * 3];
  __shared__ uint32_t sm_i[32 * 3];
  __shared__ float sm_s[32];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float lv = l_latent.data[tid];
  float amax = fabsf(lv);
  for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  float sc_w = amax * (1.0f / 127.0f);
  float inv_w = (amax > 1.0e-20f) ? (127.0f / amax) : 0.0f;
  int qv = max(-127, min(127, __float2int_rn(lv * inv_w)));
  uint32_t qb4 = ((uint32_t)(uint8_t)qv)
               | ((uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, qv, 1) << 8)
               | ((uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, qv, 2) << 16)
               | ((uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, qv, 3) << 24);
  if ((lane & 3) == 0) sm_xq[warp * 8 + (lane >> 2)] = (int32_t)qb4;
  if (lane == 0) sm_xsc[warp] = sc_w;
  __syncthreads();

  int64_t chunk = (l_nv + coax_items - 1) / coax_items;
  int64_t lo = item * chunk, hi = lo + chunk;
  if (hi > l_nv) hi = l_nv;
  int64_t b_off = l_step_idx * l_nv;
  int64_t n_el = (hi > lo) ? (hi - lo) : 0;
  int64_t steps = (n_el + 31) >> 5;
  int rg = tid >> 3, b = tid & 7;
  int do_cap = (l_cap > 0.0f) ? 1 : 0;
  float inv_cap = do_cap ? (1.0f / l_cap) : 0.0f;
  int x0 = sm_xq[b * 8 + 0], x1 = sm_xq[b * 8 + 1], x2 = sm_xq[b * 8 + 2], x3 = sm_xq[b * 8 + 3];
  int x4 = sm_xq[b * 8 + 4], x5 = sm_xq[b * 8 + 5], x6 = sm_xq[b * 8 + 6], x7 = sm_xq[b * 8 + 7];
  float xsc_b = sm_xsc[b];

  float rm1 = -1.0e30f, rm2 = -1.0e30f, rm3 = -1.0e30f, smx = -1.0e30f, bs = 0.0f;
  uint32_t i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;

  for (int64_t st = 0; st < steps; st++) {
    int64_t j = lo + st * 32 + rg;
    float pd = 0.0f;
    if (j < hi) {
      uint4 pk = __ldg((const uint4 *)&l_qs.data[(j * 8 + b) * 4]);
      int acc = 0;
      acc = __dp4a((int)ink_dp4a_iq4_lo4_reg(pk.x), x0, acc);
      acc = __dp4a((int)ink_dp4a_iq4_hi4_reg(pk.x), x4, acc);
      acc = __dp4a((int)ink_dp4a_iq4_lo4_reg(pk.y), x1, acc);
      acc = __dp4a((int)ink_dp4a_iq4_hi4_reg(pk.y), x5, acc);
      acc = __dp4a((int)ink_dp4a_iq4_lo4_reg(pk.z), x2, acc);
      acc = __dp4a((int)ink_dp4a_iq4_hi4_reg(pk.z), x6, acc);
      acc = __dp4a((int)ink_dp4a_iq4_lo4_reg(pk.w), x3, acc);
      acc = __dp4a((int)ink_dp4a_iq4_hi4_reg(pk.w), x7, acc);
      pd = (ink_dp4a_f16_to_f32(__ldg(&l_ds.data[j * 8 + b])) * xsc_b) * (float)acc;
    }
    pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 4);
    pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 2);
    pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 1);
    if (b == 0 && j < hi) {
      float raw = __ldg(&l_base.data[b_off + j]) + __ldg(&l_fold_b.data[j]) + pd;
      uint32_t id = (uint32_t)j;
      if (raw > rm1 - 18.0f) {
        float v = do_cap ? (l_cap * ink_tc_tanh_exact(raw * inv_cap)) : raw;
        if (v > smx) {
          bs = (bs > 0.0f) ? (bs * expf(smx - v) + 1.0f) : 1.0f;
          smx = v;
        } else {
          bs += expf(v - smx);
        }
      }
      if (i1 == 0xFFFFFFFFu || raw > rm1 || (raw == rm1 && id < i1)) {
        rm3 = rm2; i3 = i2; rm2 = rm1; i2 = i1; rm1 = raw; i1 = id;
      } else if (i2 == 0xFFFFFFFFu || raw > rm2 || (raw == rm2 && id < i2)) {
        rm3 = rm2; i3 = i2; rm2 = raw; i2 = id;
      } else if (i3 == 0xFFFFFFFFu || raw > rm3 || (raw == rm3 && id < i3)) {
        rm3 = raw; i3 = id;
      }
    }
  }
  float m1 = (i1 != 0xFFFFFFFFu) ? (do_cap ? (l_cap * ink_tc_tanh_exact(rm1 * inv_cap)) : rm1) : -1.0e30f;
  float m2 = (i2 != 0xFFFFFFFFu) ? (do_cap ? (l_cap * ink_tc_tanh_exact(rm2 * inv_cap)) : rm2) : -1.0e30f;
  float m3 = (i3 != 0xFFFFFFFFu) ? (do_cap ? (l_cap * ink_tc_tanh_exact(rm3 * inv_cap)) : rm3) : -1.0e30f;
  if (b == 0) {
    if (bs > 0.0f && i1 != 0xFFFFFFFFu) bs *= expf(smx - m1);
    sm_m[rg * 3 + 0] = m1; sm_m[rg * 3 + 1] = m2; sm_m[rg * 3 + 2] = m3;
    sm_i[rg * 3 + 0] = i1; sm_i[rg * 3 + 1] = i2; sm_i[rg * 3 + 2] = i3;
    sm_s[rg] = bs;
  }
  __syncthreads();
  if (tid == 0) {
    float gm1 = -1.0e30f, gm2 = -1.0e30f, gm3 = -1.0e30f;
    uint32_t gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu, gi3 = 0xFFFFFFFFu;
    for (int t = 0; t < 32; t++) {
      for (int r = 0; r < 3; r++) {
        float v = sm_m[t * 3 + r];
        uint32_t id = sm_i[t * 3 + r];
        if (id == 0xFFFFFFFFu) continue;
        if (v > gm1 || (v == gm1 && id < gi1)) {
          gm3 = gm2; gi3 = gi2; gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id;
        } else if (v > gm2 || (v == gm2 && id < gi2)) {
          gm3 = gm2; gi3 = gi2; gm2 = v; gi2 = id;
        } else if (v > gm3 || (v == gm3 && id < gi3)) {
          gm3 = v; gi3 = id;
        }
      }
    }
    if (gi1 == 0xFFFFFFFFu) gi1 = 0u;
    float gs = 0.0f;
    for (int t = 0; t < 32; t++) {
      if (sm_s[t] > 0.0f) gs += sm_s[t] * expf(sm_m[t * 3 + 0] - gm1);
    }
    l_out_m3.data[item * 3 + 0] = gm1;
    l_out_m3.data[item * 3 + 1] = gm2;
    l_out_m3.data[item * 3 + 2] = gm3;
    l_out_i3.data[item * 3 + 0] = gi1;
    l_out_i3.data[item * 3 + 1] = gi2;
    l_out_i3.data[item * 3 + 2] = gi3;
    l_out_s.data[item]          = gs;
  }
  ink_pdl_launch_dep();
#else
  (void)l_step_idx; (void)l_cap; (void)l_qs; (void)l_ds; (void)l_latent;
  (void)l_base; (void)l_fold_b; (void)l_out_m3; (void)l_out_i3; (void)l_out_s;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dspark_logits_topk3_s2(
    int64_t coax_items, int64_t l_draft_step, int64_t l_tree_slot,
    coax_v_f32 l_in_m3, coax_v_u32 l_in_i3, coax_v_f32 l_in_s,
    coax_v_u32 l_draft_toks, coax_v_f32 l_draft_probs,
    coax_v_u32 l_tree_toks, coax_v_f32 l_tree_probs) {
  if ((int64_t)blockIdx.x >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float sm_m[8 * 3];
  __shared__ uint32_t sm_i[8 * 3];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float m1 = l_in_m3.data[tid * 3 + 0], m2 = l_in_m3.data[tid * 3 + 1], m3 = l_in_m3.data[tid * 3 + 2];
  uint32_t i1 = l_in_i3.data[tid * 3 + 0], i2 = l_in_i3.data[tid * 3 + 1], i3 = l_in_i3.data[tid * 3 + 2];
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float om1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off);
    uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
    float om2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
    uint32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
    float om3 = __shfl_xor_sync(0xFFFFFFFFu, m3, off);
    uint32_t oi3 = __shfl_xor_sync(0xFFFFFFFFu, i3, off);
    auto ins = [&](float v, uint32_t id) {
      if (id == 0xFFFFFFFFu || id == i1 || id == i2 || id == i3) return;
      if (v > m1 || (v == m1 && id < i1)) { m3 = m2; i3 = i2; m2 = m1; i2 = i1; m1 = v; i1 = id; }
      else if (v > m2 || (v == m2 && id < i2)) { m3 = m2; i3 = i2; m2 = v; i2 = id; }
      else if (v > m3 || (v == m3 && id < i3)) { m3 = v; i3 = id; }
    };
    ins(om1, oi1); ins(om2, oi2); ins(om3, oi3);
  }
  if (lane == 0) {
    sm_m[warp * 3 + 0] = m1; sm_m[warp * 3 + 1] = m2; sm_m[warp * 3 + 2] = m3;
    sm_i[warp * 3 + 0] = i1; sm_i[warp * 3 + 1] = i2; sm_i[warp * 3 + 2] = i3;
  }
  __syncthreads();
  if (tid == 0) {
    float gm1 = -1.0e30f, gm2 = -1.0e30f, gm3 = -1.0e30f;
    uint32_t gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu, gi3 = 0xFFFFFFFFu;
    for (int w = 0; w < 8; w++) {
      for (int r = 0; r < 3; r++) {
        float v = sm_m[w * 3 + r];
        uint32_t id = sm_i[w * 3 + r];
        if (id == 0xFFFFFFFFu || id == gi1 || id == gi2 || id == gi3) continue;
        if (v > gm1 || (v == gm1 && id < gi1)) { gm3 = gm2; gi3 = gi2; gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id; }
        else if (v > gm2 || (v == gm2 && id < gi2)) { gm3 = gm2; gi3 = gi2; gm2 = v; gi2 = id; }
        else if (v > gm3 || (v == gm3 && id < gi3)) { gm3 = v; gi3 = id; }
      }
    }
    if (gi1 == 0xFFFFFFFFu) gi1 = 0u;
    float gs = 0.0f;
    for (int c = 0; c < 256; c++) {
      float sc = l_in_s.data[c];
      if (sc > 0.0f) gs += sc * expf(l_in_m3.data[c * 3 + 0] - gm1);
    }
    float p1 = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    float p2 = (gs > 0.0f && gi2 != 0xFFFFFFFFu) ? (expf(gm2 - gm1) / gs) : 0.0f;
    float p3 = (gs > 0.0f && gi3 != 0xFFFFFFFFu) ? (expf(gm3 - gm1) / gs) : 0.0f;
    if (l_draft_step >= 0) {
      l_draft_toks.data[l_draft_step + 1] = gi1;
      l_draft_probs.data[l_draft_step]    = p1;
    }
    if (l_tree_slot >= 0) {
      int64_t tb = l_tree_slot * 3;
      l_tree_toks.data[tb + 0]  = gi1;
      l_tree_toks.data[tb + 1]  = (gi2 != 0xFFFFFFFFu) ? gi2 : 0u;
      l_tree_toks.data[tb + 2]  = (gi3 != 0xFFFFFFFFu) ? gi3 : 0u;
      l_tree_probs.data[tb + 0] = p1;
      l_tree_probs.data[tb + 1] = p2;
      l_tree_probs.data[tb + 2] = p3;
    }
  }
  ink_pdl_launch_dep();
#else
  (void)l_draft_step; (void)l_tree_slot; (void)l_in_m3; (void)l_in_i3; (void)l_in_s;
  (void)l_draft_toks; (void)l_draft_probs; (void)l_tree_toks; (void)l_tree_probs;
#endif
}

/* Vectorized CUDA C++ prefill online attention (np >= 33) with hardware FP8 (cvt.rn.f16x2.e4m3x2)
 * overlapped K+V loads, warp-shuffle QK & rel_bias reductions, and fused sigmoid(gate) + Q8_1 quant!
 * Eliminates scalar Coax K_ATTN_ONLINE and K_BF16_PACK for prefill O_proj (0 B stack, 0 B spills). */
extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_attn_online_q8_1(
    int64_t coax_items, int64_t dims0, int64_t dims1, int64_t kv_cap, int64_t pos0, int64_t np,
    coax_v_f32 q, coax_v_f32 r, coax_v_f32 rel_bias, coax_v_f32 sinks, coax_v_f32 gate,
    coax_v_u16 k_cache, coax_v_u16 v_cache,
    coax_v_f32 out_f32, coax_v_u32 out_qs, coax_v_u16 out_ds,
    int64_t flags, float thr_q, float thr_r, float tau_alpha, float tau_floor,
    coax_v_f32 qclip, coax_v_f32 rclip, coax_v_u32 pos_buf) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int tid  = (int)threadIdx.x;
  const int qi   = tid >> 5;
  const int ln   = tid & 31;
  const int d0   = ln << 2;

  const int64_t p0        = (pos0 < 0) ? (int64_t)__ldg(&pos_buf.data[0]) : pos0;
  const int64_t n_head    = dims0 & 65535;
  const int64_t n_head_kv = (dims0 >> 16) & 65535;
  const int64_t head_dim  = (dims0 >> 32) & 65535;
  const int64_t n_rel     = (dims0 >> 48) & 65535;
  const int64_t extent    = dims1 & 16777215;
  const int64_t is_swa    = (dims1 >> 24) & 255;
  const int64_t swa       = (dims1 >> 32) & 16777215;
  const int64_t kv_fp8    = (dims1 >> 56) & 1;
  const int64_t gqa       = n_head / n_head_kv;
  const int64_t qh        = item % n_head;
  const int64_t kv_h      = qh / gqa;
  const int64_t tok0      = (item / n_head) * 8;

  int64_t tok_last = tok0 + 7;
  if (tok_last >= np) tok_last = np - 1;
  const int64_t pos_first = p0 + tok0;
  const int64_t pos_last  = p0 + tok_last;
  int64_t k_min = 0;
  if (is_swa != 0 && pos_first >= swa) k_min = pos_first - swa + 1;
  const int64_t n_keys_cta  = pos_last - k_min + 1;
  const int64_t n_tiles_tot = (n_keys_cta + 7) >> 3;

  const int64_t tok   = tok0 + qi;
  const int     valid = (tok < np) ? 1 : 0;
  const int64_t h_idx = valid ? (tok * n_head + qh) : 0;

  __shared__ float sm_k[8][128];
  __shared__ float sm_v[8][128];
  __shared__ float sm_r[8][16];

  const int64_t s_pos   = p0 + tok;
  const int64_t s_start = (is_swa != 0 && s_pos >= swa) ? (s_pos - swa + 1) : 0;
  const float   s_sink  = valid ? __ldg(&sinks.data[h_idx]) : 0.0f;
  float tau = 1.0f;
  if (valid && tau_alpha != 0.0f) {
    float ratio = (float)(s_pos + 1) / tau_floor;
    if (ratio < 1.0f) ratio = 1.0f;
    tau = 1.0f + tau_alpha * logf(ratio);
  }

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (valid) {
    const float4 qv = __ldg((const float4 *)&q.data[h_idx * 128 + d0]);
    q0 = qv.x; q1 = qv.y; q2 = qv.z; q3 = qv.w;
    if ((flags & 1) != 0) {
      const float4 cv = __ldg((const float4 *)&qclip.data[qh * 128 + d0]);
      q0 *= cv.x; q1 *= cv.y; q2 *= cv.z; q3 *= cv.w;
    }
  }
  float qss = (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 16);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 8);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 4);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 2);
  qss += __shfl_xor_sync(0xFFFFFFFFu, qss, 1);
  if (valid) {
    float qfac = thr_q / (sqrtf(qss) + 1.0e-6f);
    if (qfac > 1.0f) qfac = 1.0f;
    float qm = qfac * tau;
    q0 *= qm; q1 *= qm; q2 *= qm; q3 *= qm;
  }

  float rv = 0.0f;
  if (valid && ln < 16) {
    rv = __ldg(&r.data[h_idx * 16 + ln]);
    if ((flags & 2) != 0) rv *= __ldg(&rclip.data[qh * 16 + ln]);
  }
  float rss = (ln < 16) ? (rv * rv) : 0.0f;
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 8);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 4);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 2);
  rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 1);
  if (ln < 16) {
    float rfac = thr_r / (sqrtf(rss) + 1.0e-6f);
    if (rfac > 1.0f) rfac = 1.0f;
    sm_r[qi][ln] = valid ? (rv * rfac * tau) : 0.0f;
  }

  const float    scale      = rsqrtf((float)head_dim);
  const uint32_t n_kv_elem  = (uint32_t)(n_head_kv * head_dim);
  const uint32_t kv_off     = (uint32_t)(kv_h * 128);
  const uint32_t cap32      = (uint32_t)kv_cap;
  const uint32_t k_min32    = (uint32_t)k_min;
  const uint32_t pos_last32 = (uint32_t)pos_last;
  const uint32_t ext32      = (uint32_t)extent;
  const uint32_t n_rel32    = (uint32_t)n_rel;
  const uint32_t sp32       = (uint32_t)s_pos;
  const uint32_t sst32      = (uint32_t)s_start;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_cur = 0.0f;
  float s_cur = 1.0f;

  for (uint32_t blk = 0u; blk < (uint32_t)n_tiles_tot; blk++) {
    const uint32_t k_base = k_min32 + (blk << 3);
    const uint32_t kp = k_base + (uint32_t)qi;
    float kf0 = 0.0f, kf1 = 0.0f, kf2 = 0.0f, kf3 = 0.0f;
    float vf0 = 0.0f, vf1 = 0.0f, vf2 = 0.0f, vf3 = 0.0f;
    if (kp <= pos_last32) {
      const uint32_t slot = (is_swa != 0) ? (kp % cap32) : kp;
      if (kv_fp8 != 0) {
        const uint32_t off = slot * (n_kv_elem >> 1) + (kv_off >> 1) + ((uint32_t)d0 >> 1);
        const uint32_t kw = __ldg((const uint32_t *)&k_cache.data[off]);
        const uint32_t vw = __ldg((const uint32_t *)&v_cache.data[off]);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw & 0xFFFFu), kf0, kf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(kw >> 16),     kf2, kf3);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw & 0xFFFFu), vf0, vf1);
        ink_dp4a_e4m3x2_to_f32x2((uint16_t)(vw >> 16),     vf2, vf3);
      } else {
        const uint32_t off = slot * n_kv_elem + kv_off + (uint32_t)d0;
        const uint2 kw = __ldg((const uint2 *)&k_cache.data[off]);
        const uint2 vw = __ldg((const uint2 *)&v_cache.data[off]);
        kf0 = ink_dp4a_f16_to_f32((uint16_t)(kw.x & 0xFFFFu));
        kf1 = ink_dp4a_f16_to_f32((uint16_t)(kw.x >> 16));
        kf2 = ink_dp4a_f16_to_f32((uint16_t)(kw.y & 0xFFFFu));
        kf3 = ink_dp4a_f16_to_f32((uint16_t)(kw.y >> 16));
        vf0 = ink_dp4a_f16_to_f32((uint16_t)(vw.x & 0xFFFFu));
        vf1 = ink_dp4a_f16_to_f32((uint16_t)(vw.x >> 16));
        vf2 = ink_dp4a_f16_to_f32((uint16_t)(vw.y & 0xFFFFu));
        vf3 = ink_dp4a_f16_to_f32((uint16_t)(vw.y >> 16));
      }
    }
    *(float4 *)&sm_k[qi][d0] = make_float4(kf0, kf1, kf2, kf3);
    *(float4 *)&sm_v[qi][d0] = make_float4(vf0, vf1, vf2, vf3);
    __syncthreads();

    float sc_v[8];
    float m_new = m_cur;
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const float4 kv = *(const float4 *)&sm_k[kk][d0];
      float dot = __fmaf_rn(q0, kv.x, q1 * kv.y) + __fmaf_rn(q2, kv.z, q3 * kv.w);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
      const uint32_t skp = k_base + (uint32_t)kk;
      const int in_rng = (valid && skp >= sst32 && skp <= sp32) ? 1 : 0;
      const uint32_t dist = sp32 - skp;
      float rb_part = (in_rng && dist < ext32 && ln < 16) ? (__ldg(&rel_bias.data[dist * n_rel32 + (uint32_t)ln]) * sm_r[qi][ln]) : 0.0f;
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 8);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 4);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 2);
      rb_part += __shfl_xor_sync(0xFFFFFFFFu, rb_part, 1);
      float rb = __shfl_sync(0xFFFFFFFFu, rb_part, 0);
      float sv = in_rng ? (__fmaf_rn(dot, scale, rb) - s_sink) : -1.0e30f;
      sc_v[kk] = sv;
      if (sv > m_new) m_new = sv;
    }

    if (valid) {
      float alpha = expf(m_cur - m_new);
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      s_cur *= alpha;
      #pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        float sv = sc_v[kk];
        if (sv > -1.0e29f) {
          float w = expf(sv - m_new);
          s_cur += w;
          const float4 vv = *(const float4 *)&sm_v[kk][d0];
          o0 = __fmaf_rn(w, vv.x, o0);
          o1 = __fmaf_rn(w, vv.y, o1);
          o2 = __fmaf_rn(w, vv.z, o2);
          o3 = __fmaf_rn(w, vv.w, o3);
        }
      }
      m_cur = m_new;
    }
    __syncthreads();
  }

  const int write_f32 = (int)((flags >> 2) & 1);
  const int write_q8  = (int)((flags >> 3) & 1);
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (valid) {
    const float inv_s = 1.0f / s_cur;
    const int64_t idx = h_idx * 128 + d0;
    const float4 gv = __ldg((const float4 *)&gate.data[idx]);
    auto sig = [](float gx) -> float {
      return (gx >= 0.0f) ? (1.0f / (1.0f + expf(-gx))) : (expf(gx) / (1.0f + expf(gx)));
    };
    v0 = o0 * inv_s * sig(gv.x);
    v1 = o1 * inv_s * sig(gv.y);
    v2 = o2 * inv_s * sig(gv.z);
    v3 = o3 * inv_s * sig(gv.w);
    if (write_f32) {
      *(float4 *)&out_f32.data[idx] = make_float4(v0, v1, v2, v3);
    }
  }
  if (write_q8) {
    if ((__float_as_uint(v0) & 0x7F800000u) == 0x7F800000u) v0 = 0.0f;
    if ((__float_as_uint(v1) & 0x7F800000u) == 0x7F800000u) v1 = 0.0f;
    if ((__float_as_uint(v2) & 0x7F800000u) == 0x7F800000u) v2 = 0.0f;
    if ((__float_as_uint(v3) & 0x7F800000u) == 0x7F800000u) v3 = 0.0f;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
    float d_sc = ink_dp4a_f16_to_f32(d16);
    float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
    uint32_t q4 = ink_dp4a_round_s8(v0 * q_inv)
                | (ink_dp4a_round_s8(v1 * q_inv) << 8)
                | (ink_dp4a_round_s8(v2 * q_inv) << 16)
                | (ink_dp4a_round_s8(v3 * q_inv) << 24);
    if (valid) {
      out_qs.data[h_idx * 32 + ln] = q4;
      if ((ln & 7) == 0) out_ds.data[h_idx * 4 + (ln >> 3)] = d16;
    }
  }
#else
  (void)dims0; (void)dims1; (void)kv_cap; (void)pos0; (void)np;
  (void)q; (void)r; (void)rel_bias; (void)sinks; (void)gate; (void)k_cache; (void)v_cache;
  (void)out_f32; (void)out_qs; (void)out_ds; (void)flags; (void)thr_q; (void)thr_r;
  (void)tau_alpha; (void)tau_floor; (void)qclip; (void)rclip; (void)pos_buf;
#endif
}

/* Parallel multi-CTA MoE router for prefill (np = 33..128): 1 CTA/token x 128 threads (1 thread/expert). */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_router_par_128(
    int64_t coax_items, int64_t l_n_exp, int64_t l_n_used, int64_t l_nb,
    int64_t l_has_bias, float l_scale,
    coax_v_f32 l_logits, coax_v_f32 l_bias,
    coax_v_u32 l_out_ids, coax_v_f32 l_out_wts) {
  int64_t t = (int64_t)blockIdx.x;
  if (t >= coax_items || t >= l_nb) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float sh_sel[128];
  __shared__ float sh_chosen[128];
  __shared__ float sh_mid[16];
  const int tid = (int)threadIdx.x;
  const int ne = (int)l_n_exp, nu = (int)l_n_used;
  if (ne <= 0 || ne > 128 || nu <= 0) return;
  float p = 0.0f, sv = -1.0e30f;
  if (tid < ne) {
    float x = __ldg(&l_logits.data[t * ne + tid]);
    p = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
    sv = (l_has_bias != 0) ? (p + __ldg(&l_bias.data[tid])) : p;
  }
  sh_sel[tid] = sv;
  __syncthreads();
  int rk = 1000;
  if (tid < ne) {
    rk = 0;
    for (int e = 0; e < ne; e++) {
      float o = sh_sel[e];
      if (o > sv || (o == sv && e < tid)) rk++;
    }
  }
  sh_chosen[tid] = (rk < nu) ? p : 0.0f;
  __syncthreads();
  if (tid < 16) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) s += sh_chosen[tid * 8 + j];
    sh_mid[tid] = s;
  }
  __syncthreads();
  if (rk < nu) {
    float wsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) wsum += sh_mid[j];
    if (wsum < 0.00006103515625f) wsum = 0.00006103515625f;
    int64_t dst = t * nu + rk;
    l_out_ids.data[dst] = (uint32_t)tid;
    l_out_wts.data[dst] = p * (l_scale / wsum);
  }
#else
  (void)l_n_exp; (void)l_n_used; (void)l_nb; (void)l_has_bias; (void)l_scale;
  (void)l_logits; (void)l_bias; (void)l_out_ids; (void)l_out_wts;
#endif
}

/* Fast single-CTA MoE expert dedup for prefill (np = 33..128): coalesced load of moe_ids + 16-tok task emit. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_moe_dedup_128(
    int64_t coax_items, int64_t l_n_exp, int64_t l_n_used, int64_t l_nb,
    coax_v_u32 l_in_ids,
    coax_v_u32 l_out_slot, coax_v_u32 l_out_base, coax_v_u32 l_out_cnt,
    coax_v_u32 l_out_tok, coax_v_u32 l_out_pair) {
  if ((int64_t)blockIdx.x >= coax_items || blockIdx.x != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ uint32_t sh_ids[2048];
  __shared__ uint32_t sh_wact[4];
  __shared__ uint32_t sh_wcnt[4];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = (int)l_nb, nu = (int)l_n_used, ne = (int)l_n_exp;
  const int n = nb * nu;
  if (nb <= 0 || nu <= 0 || n > 2048 || ne > 128) return;
  for (int i = tid; i < n; i += 128) sh_ids[i] = __ldg(&l_in_ids.data[i]);
  __syncthreads();
  uint32_t c = 0u;
  if (tid < ne) {
    uint32_t e = (uint32_t)tid;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) c++;
    }
  }
  uint32_t ch_n = (c + 15u) >> 4;
  uint32_t wch = ch_n;
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wch, d);
    if (lane >= d) wch += up;
  }
  uint32_t wrank = wch - ch_n;
  uint32_t wc = c;
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, d);
    if (lane >= d) wc += up;
  }
  uint32_t wprefix = wc - c;
  if (lane == 31) {
    sh_wact[warp] = wch;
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
    for (uint32_t ch = 0u; ch < ch_n; ch++) {
      uint32_t rem_c = c - ch * 16u;
      l_out_slot.data[u + ch] = (uint32_t)tid;
      l_out_base.data[u + ch] = off + ch * 16u;
      l_out_cnt.data[u + ch]  = (rem_c > 16u) ? 16u : rem_c;
    }
    uint32_t pos = off, e = (uint32_t)tid, nu_k = (uint32_t)nu;
    for (int p = 0; p < n; p++) {
      if (sh_ids[p] == e) {
        l_out_tok.data[pos]  = (uint32_t)p / nu_k;
        l_out_pair.data[pos] = (uint32_t)p;
        pos++;
      }
    }
  }
  int n_tasks = (n <= 256) ? n : 256;
  for (int zi = tid; zi < n_tasks; zi += 128) {
    if ((uint32_t)zi >= nu_tot) {
      l_out_slot.data[zi] = 0u;
      l_out_base.data[zi] = 0u;
      l_out_cnt.data[zi]  = 0u;
    }
  }
#else
  (void)l_n_exp; (void)l_n_used; (void)l_nb; (void)l_in_ids;
  (void)l_out_slot; (void)l_out_base; (void)l_out_cnt; (void)l_out_tok; (void)l_out_pair;
#endif
}

/* 4-warp parallel post-attention shortconv + residual (np = 8..256, sk=1, log & tree-aware!). */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_attn_post_par(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_block_start, int64_t l_log_raw,
    coax_v_f32 l_src, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_raw_log, coax_v_f32 l_cur, coax_v_f32 l_blk, coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nb <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int do_log  = (int)(l_log_raw & 1);
  const int tree_on = (int)((l_log_raw >> 1) & 1);
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int64_t c = item * 32 + (int64_t)lane;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  if (c < l_d) {
    h0 = l_hist.data[c * 3 + 0]; h1 = l_hist.data[c * 3 + 1]; h2 = l_hist.data[c * 3 + 2];
    w0 = l_w.data[c * 4 + 0]; w1 = l_w.data[c * 4 + 1]; w2 = l_w.data[c * 4 + 2]; w3 = l_w.data[c * 4 + 3];
  }
  __syncthreads();
  if (c < l_d) {
    const float s5 = sqrtf(5.0f);
    const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
    const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
    const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
    for (int64_t b = warp; b < l_nb; b += 4) {
      int64_t idx = b * l_d + c;
      float x3 = __ldg(&l_src.data[idx]);
      if (do_log != 0) l_raw_log.data[idx] = x3;
      float x2, x1, x0;
      if (tree_on != 0) {
        int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
        x2 = (a1 >= 0) ? __ldg(&l_src.data[(int64_t)a1 * l_d + c]) : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
        x1 = (a2 >= 0) ? __ldg(&l_src.data[(int64_t)a2 * l_d + c]) : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
        x0 = (a3 >= 0) ? __ldg(&l_src.data[(int64_t)a3 * l_d + c]) : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      } else {
        x2 = (b >= 1) ? __ldg(&l_src.data[(b - 1) * l_d + c]) : h2;
        x1 = (b >= 2) ? __ldg(&l_src.data[(b - 2) * l_d + c]) : ((b == 1) ? h2 : h1);
        x0 = (b >= 3) ? __ldg(&l_src.data[(b - 3) * l_d + c]) : ((b == 2) ? h2 : ((b == 1) ? h1 : h0));
      }
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      float y = (x3 + acc) / s5;
      if (l_block_start != 0) {
        l_blk.data[idx] = l_cur.data[idx];
        l_cur.data[idx] = y;
      } else {
        l_cur.data[idx] = l_cur.data[idx] + y;
      }
    }
  }
  __syncthreads();
  if (tree_on == 0 && warp == 0 && c < l_d) {
    l_hist.data[c * 3 + 0] = (l_nb >= 3) ? __ldg(&l_src.data[(l_nb - 3) * l_d + c]) : ((l_nb == 2) ? h2 : h1);
    l_hist.data[c * 3 + 1] = (l_nb >= 2) ? __ldg(&l_src.data[(l_nb - 2) * l_d + c]) : h2;
    l_hist.data[c * 3 + 2] = __ldg(&l_src.data[(l_nb - 1) * l_d + c]);
  }
#else
  (void)l_d; (void)l_nb; (void)l_block_start; (void)l_log_raw;
  (void)l_src; (void)l_w; (void)l_hist; (void)l_raw_log; (void)l_cur; (void)l_blk; (void)l_tree;
#endif
}

/* 4-warp parallel MoE expert reduce + shortconv + residual (np = 8..256, log & tree-aware!). */
extern "C" __global__ __launch_bounds__(128, 2) void ink_tc_moe_reduce_post_par(
    int64_t coax_items, int64_t l_d, int64_t l_nb, int64_t l_nu, int64_t l_log_raw,
    coax_v_f32 l_down_out, coax_v_f32 l_w, coax_v_f32 l_hist,
    coax_v_f32 l_bak, coax_v_f32 l_raw_log, coax_v_f32 l_cur, coax_v_u32 l_tree) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nb <= 0 || l_nb > 256) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  __shared__ float sm_raw[256][32];
  const int do_log  = (int)(l_log_raw & 1);
  const int tree_on = (int)((l_log_raw >> 1) & 1);
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int64_t c = item * 32 + (int64_t)lane;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  if (c < l_d) {
    h0 = l_hist.data[c * 3 + 0]; h1 = l_hist.data[c * 3 + 1]; h2 = l_hist.data[c * 3 + 2];
    if (do_log != 0 && warp == 0) {
      l_bak.data[c * 3 + 0] = h0;
      l_bak.data[c * 3 + 1] = h1;
      l_bak.data[c * 3 + 2] = h2;
    }
    w0 = l_w.data[c * 4 + 0]; w1 = l_w.data[c * 4 + 1]; w2 = l_w.data[c * 4 + 2]; w3 = l_w.data[c * 4 + 3];
    for (int64_t b = warp; b < l_nb; b += 4) {
      int64_t pbase = (b * l_nu) * l_d + c;
      float x3 = 0.0f;
      if (l_nu == 8) {
        float v0 = __ldg(&l_down_out.data[pbase + 0 * l_d]), v1 = __ldg(&l_down_out.data[pbase + 1 * l_d]);
        float v2 = __ldg(&l_down_out.data[pbase + 2 * l_d]), v3 = __ldg(&l_down_out.data[pbase + 3 * l_d]);
        float v4 = __ldg(&l_down_out.data[pbase + 4 * l_d]), v5 = __ldg(&l_down_out.data[pbase + 5 * l_d]);
        float v6 = __ldg(&l_down_out.data[pbase + 6 * l_d]), v7 = __ldg(&l_down_out.data[pbase + 7 * l_d]);
        x3 = (((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
      } else {
        for (int64_t k = 0; k < l_nu; k++) x3 += __ldg(&l_down_out.data[pbase + k * l_d]);
      }
      sm_raw[b][lane] = x3;
      if (do_log != 0) l_raw_log.data[b * l_d + c] = x3;
    }
  }
  __syncthreads();
  if (c < l_d) {
    const float s5 = sqrtf(5.0f);
    const int8_t *tp1 = tree_on ? (const int8_t *)(l_tree.data + 32) : NULL;
    const int8_t *tp2 = tree_on ? (const int8_t *)(l_tree.data + 48) : NULL;
    const int8_t *tp3 = tree_on ? (const int8_t *)(l_tree.data + 56) : NULL;
    for (int64_t b = warp; b < l_nb; b += 4) {
      float x3 = sm_raw[b][lane];
      float x2, x1, x0;
      if (tree_on != 0) {
        int a1 = (int)tp1[b], a2 = (int)tp2[b], a3 = (int)tp3[b];
        x2 = (a1 >= 0) ? sm_raw[a1][lane] : ((a1 == -1) ? h2 : ((a1 == -2) ? h1 : h0));
        x1 = (a2 >= 0) ? sm_raw[a2][lane] : ((a2 == -1) ? h2 : ((a2 == -2) ? h1 : h0));
        x0 = (a3 >= 0) ? sm_raw[a3][lane] : ((a3 == -1) ? h2 : ((a3 == -2) ? h1 : h0));
      } else {
        x2 = (b >= 1) ? sm_raw[b - 1][lane] : h2;
        x1 = (b >= 2) ? sm_raw[b - 2][lane] : ((b == 1) ? h2 : h1);
        x0 = (b >= 3) ? sm_raw[b - 3][lane] : ((b == 2) ? h2 : ((b == 1) ? h1 : h0));
      }
      float acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      l_cur.data[b * l_d + c] = l_cur.data[b * l_d + c] + (x3 + acc) / s5;
    }
  }
  __syncthreads();
  if (tree_on == 0 && warp == 0 && c < l_d) {
    l_hist.data[c * 3 + 0] = (l_nb >= 3) ? sm_raw[l_nb - 3][lane] : ((l_nb == 2) ? h2 : h1);
    l_hist.data[c * 3 + 1] = (l_nb >= 2) ? sm_raw[l_nb - 2][lane] : h2;
    l_hist.data[c * 3 + 2] = sm_raw[l_nb - 1][lane];
  }
#else
  (void)l_d; (void)l_nb; (void)l_nu; (void)l_log_raw;
  (void)l_down_out; (void)l_w; (void)l_hist; (void)l_bak; (void)l_raw_log; (void)l_cur; (void)l_tree;
#endif
}

/* Hardware INT8 Tensor Core helper: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (1979 TOPS on H100!).
 * Maps 1-to-1 with 32-element IQ4_NL (via prmt.b32) and Q8_0 weight blocks x Q8_1 activations with 0 shuffles. */
static __device__ __forceinline__ void ink_s8mma_16x8x32(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int32_t z = 0;
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
      "r"(z), "r"(z), "r"(z), "r"(z));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  d0 = d1 = d2 = d3 = 0;
#endif
}

/* Grouped MoE Gate+Up + SITU + RouterWeight + Q8_1 quant via INT8 Tensor Core mma.sync.m16n8k32 (np = 33..128).
 * 4 warps (128t) = 64 rows = 32 (gate,up) pairs = 1 exact Q8_1 block, 4x activation reuse in conflict-free SMEM.
 * Launch groups = n_tasks * (n_ff / 32), threads = 128. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_moe_gu_situ_s8mma_nb16(
    int64_t coax_items, int64_t l_n_ff, int64_t l_cols, int64_t l_is_q8,
    float l_beta, float l_lb,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_tok, coax_v_u32 l_sorted_pair, coax_v_f32 l_moe_wts,
    coax_v_u32 l_hid_qs, coax_v_u16 l_hid_ds) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_ff <= 0 || l_cols <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t htiles = l_n_ff >> 5;
  const int64_t tk_idx = item / htiles;
  const int64_t hblk   = item % htiles;
  const int tcnt       = (int)__ldg(&l_task_cnt.data[tk_idx]);
  if (tcnt <= 0) return;
  const int nt   = (tcnt > 16) ? 16 : tcnt;
  const int has1 = (nt > 8) ? 1 : 0;

  __shared__ uint32_t sm_xq[16][36];
  __shared__ float    sm_xd[16][4];
  __shared__ float    sm_hid[16][32];
  __shared__ int64_t  sm_tok[16];
  __shared__ float    sm_ew[16];

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int lt   = lane & 3;

  const int64_t slot   = (int64_t)__ldg(&l_task_slot.data[tk_idx]);
  const int64_t tbase  = (int64_t)__ldg(&l_task_base.data[tk_idx]);
  if (tid < 16) {
    sm_tok[tid] = (tid < nt) ? (int64_t)__ldg(&l_sorted_tok.data[tbase + tid]) : 0;
    sm_ew[tid]  = (tid < nt) ? __ldg(&l_moe_wts.data[__ldg(&l_sorted_pair.data[tbase + tid])]) : 0.0f;
  }
  __syncthreads();

  const int64_t nr        = l_n_ff * 2;
  const int64_t blocks    = l_cols >> 5;
  const int64_t cells     = nr * blocks;
  const int64_t qb        = (l_is_q8 != 0) ? (slot * (cells * 8 + (cells >> 1))) : (slot * (cells * 4 + (cells >> 1)));
  const int64_t db        = (l_is_q8 != 0) ? (slot * (cells * 17) + cells * 16)  : (slot * (cells * 9) + cells * 8);
  const int64_t rl        = hblk * 64 + warp * 16 + g;
  const int64_t rh        = rl + 8;
  const int64_t xq_stride = l_cols >> 2;
  const int64_t hq_stride = l_n_ff >> 2;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t b0 = 0; b0 < blocks; b0 += 4) {
    const int nb_k = (int)((blocks - b0 < 4) ? (blocks - b0) : 4);
    if (nb_k == 4) {
      const int tot_q = nt * 32;
      for (int idx = tid; idx < tot_q; idx += 128) {
        int tk = idx >> 5;
        int kw = idx & 31;
        sm_xq[tk][kw] = __ldg(&l_x_qs.data[sm_tok[tk] * xq_stride + b0 * 8 + kw]);
      }
      const int tot_d = nt * 4;
      for (int idx = tid; idx < tot_d; idx += 128) {
        int tk = idx >> 2;
        int bk = idx & 3;
        sm_xd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[sm_tok[tk] * blocks + (b0 + bk)]));
      }
    } else {
      const int tot_q = nt * nb_k * 8;
      for (int idx = tid; idx < tot_q; idx += 128) {
        int w  = idx & 7;
        int t1 = idx >> 3;
        int bk = t1 % nb_k;
        int tk = t1 / nb_k;
        sm_xq[tk][bk * 8 + w] = __ldg(&l_x_qs.data[sm_tok[tk] * xq_stride + (b0 + bk) * 8 + w]);
      }
      const int tot_d = nt * nb_k;
      for (int idx = tid; idx < tot_d; idx += 128) {
        int bk = idx % nb_k;
        int tk = idx / nb_k;
        sm_xd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[sm_tok[tk] * blocks + (b0 + bk)]));
      }
    }
    __syncthreads();

    #pragma unroll
    for (int bk = 0; bk < 4; bk++) {
      if (bk < nb_k) {
        const int64_t b = b0 + bk;
        const float dw_l = (rl < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + rl])) : 0.0f;
        const float dw_h = (rh < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + rh])) : 0.0f;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (l_is_q8 != 0) {
          if (rl < nr) {
            a0 = __ldg(&l_wq.data[qb + (b * 8 + lt) * nr + rl]);
            a2 = __ldg(&l_wq.data[qb + (b * 8 + 4 + lt) * nr + rl]);
          }
          if (rh < nr) {
            a1 = __ldg(&l_wq.data[qb + (b * 8 + lt) * nr + rh]);
            a3 = __ldg(&l_wq.data[qb + (b * 8 + 4 + lt) * nr + rh]);
          }
        } else {
          if (rl < nr) {
            uint32_t vl = __ldg(&l_wq.data[qb + (b * 4 + lt) * nr + rl]);
            a0 = ink_dp4a_iq4_lo4_reg(vl);
            a2 = ink_dp4a_iq4_hi4_reg(vl);
          }
          if (rh < nr) {
            uint32_t vh = __ldg(&l_wq.data[qb + (b * 4 + lt) * nr + rh]);
            a1 = ink_dp4a_iq4_lo4_reg(vh);
            a3 = ink_dp4a_iq4_hi4_reg(vh);
          }
        }
        uint32_t b0_0 = (g < nt) ? sm_xq[g][bk * 8 + lt] : 0u;
        uint32_t b0_1 = (g < nt) ? sm_xq[g][bk * 8 + 4 + lt] : 0u;
        int32_t d0, d1, d2, d3;
        ink_s8mma_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
        const float dx0 = (lt * 2 + 0 < nt) ? sm_xd[lt * 2 + 0][bk] : 0.0f;
        const float dx1 = (lt * 2 + 1 < nt) ? sm_xd[lt * 2 + 1][bk] : 0.0f;
        acc0[0] = __fmaf_rn(dw_l * dx0, (float)d0, acc0[0]);
        acc0[1] = __fmaf_rn(dw_l * dx1, (float)d1, acc0[1]);
        acc0[2] = __fmaf_rn(dw_h * dx0, (float)d2, acc0[2]);
        acc0[3] = __fmaf_rn(dw_h * dx1, (float)d3, acc0[3]);
        if (has1) {
          uint32_t b1_0 = (g + 8 < nt) ? sm_xq[g + 8][bk * 8 + lt] : 0u;
          uint32_t b1_1 = (g + 8 < nt) ? sm_xq[g + 8][bk * 8 + 4 + lt] : 0u;
          int32_t e0, e1, e2, e3;
          ink_s8mma_16x8x32(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
          const float dx2 = (8 + lt * 2 + 0 < nt) ? sm_xd[8 + lt * 2 + 0][bk] : 0.0f;
          const float dx3 = (8 + lt * 2 + 1 < nt) ? sm_xd[8 + lt * 2 + 1][bk] : 0.0f;
          acc1[0] = __fmaf_rn(dw_l * dx2, (float)e0, acc1[0]);
          acc1[1] = __fmaf_rn(dw_l * dx3, (float)e1, acc1[1]);
          acc1[2] = __fmaf_rn(dw_h * dx2, (float)e2, acc1[2]);
          acc1[3] = __fmaf_rn(dw_h * dx3, (float)e3, acc1[3]);
        }
      }
    }
    __syncthreads();
  }

  auto situ_fn = [l_beta, l_lb](float gv, float uv) -> float {
    float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
    float a   = l_beta * tanhf(gv / l_beta) * sig;
    float u   = (l_lb > 0.0f) ? (l_lb * tanhf(uv / l_lb)) : uv;
    return a * u;
  };
  const float u0_0 = __shfl_xor_sync(0xFFFFFFFFu, acc0[0], 4);
  const float u0_1 = __shfl_xor_sync(0xFFFFFFFFu, acc0[1], 4);
  const float u0_2 = __shfl_xor_sync(0xFFFFFFFFu, acc0[2], 4);
  const float u0_3 = __shfl_xor_sync(0xFFFFFFFFu, acc0[3], 4);
  const float u1_0 = __shfl_xor_sync(0xFFFFFFFFu, acc1[0], 4);
  const float u1_1 = __shfl_xor_sync(0xFFFFFFFFu, acc1[1], 4);
  const float u1_2 = __shfl_xor_sync(0xFFFFFFFFu, acc1[2], 4);
  const float u1_3 = __shfl_xor_sync(0xFFFFFFFFu, acc1[3], 4);
  if ((g & 1) == 0) {
    const int p0 = warp * 8 + (g >> 1);
    const int p1 = p0 + 4;
    const int tk0 = lt * 2, tk1 = tk0 + 1;
    if (tk0 < nt) {
      float ew = sm_ew[tk0];
      sm_hid[tk0][p0] = situ_fn(acc0[0], u0_0) * ew;
      sm_hid[tk0][p1] = situ_fn(acc0[2], u0_2) * ew;
    }
    if (tk1 < nt) {
      float ew = sm_ew[tk1];
      sm_hid[tk1][p0] = situ_fn(acc0[1], u0_1) * ew;
      sm_hid[tk1][p1] = situ_fn(acc0[3], u0_3) * ew;
    }
    if (has1) {
      const int tk2 = 8 + tk0, tk3 = tk2 + 1;
      if (tk2 < nt) {
        float ew = sm_ew[tk2];
        sm_hid[tk2][p0] = situ_fn(acc1[0], u1_0) * ew;
        sm_hid[tk2][p1] = situ_fn(acc1[2], u1_2) * ew;
      }
      if (tk3 < nt) {
        float ew = sm_ew[tk3];
        sm_hid[tk3][p0] = situ_fn(acc1[1], u1_1) * ew;
        sm_hid[tk3][p1] = situ_fn(acc1[3], u1_3) * ew;
      }
    }
  }
  __syncthreads();

  for (int tk = warp; tk < nt; tk += 4) {
    const int64_t ent = tbase + tk;
    float yv = sm_hid[tk][lane];
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    float amax = fabsf(yv);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint16_t d16 = ink_dp4a_f32_to_f16(amax * (1.0f / 127.0f));
    float d_sc = ink_dp4a_f16_to_f32(d16);
    float q_inv = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
    uint32_t q0 = ink_dp4a_round_s8(yv * q_inv);
    uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if ((lane & 3) == 0) l_hid_qs.data[ent * hq_stride + hblk * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) l_hid_ds.data[ent * htiles + hblk] = d16;
  }
#else
  (void)l_is_q8; (void)l_beta; (void)l_lb; (void)l_wq; (void)l_wd;
  (void)l_x_qs; (void)l_x_ds; (void)l_task_slot; (void)l_task_base; (void)l_task_cnt;
  (void)l_sorted_tok; (void)l_sorted_pair; (void)l_moe_wts; (void)l_hid_qs; (void)l_hid_ds;
#endif
}

/* Grouped MoE Down projection via INT8 Tensor Core mma.sync.m16n8k32 (np = 33..128).
 * 4 warps (128t) = 64 output rows x 16 tokens, 4x activation reuse in conflict-free SMEM.
 * Launch groups = n_tasks * ceil(rows / 64), threads = 128. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_moe_dn_s8mma_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_is_q8,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_hid_qs, coax_v_u16 l_hid_ds,
    coax_v_u32 l_task_slot, coax_v_u32 l_task_base, coax_v_u32 l_task_cnt,
    coax_v_u32 l_sorted_pair, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t rtiles = (l_rows + 63) >> 6;
  const int64_t tk_idx = item / rtiles;
  const int64_t rt     = item % rtiles;
  const int tcnt       = (int)__ldg(&l_task_cnt.data[tk_idx]);
  if (tcnt <= 0) return;
  const int nt   = (tcnt > 16) ? 16 : tcnt;
  const int has1 = (nt > 8) ? 1 : 0;

  __shared__ uint32_t sm_hq[16][36];
  __shared__ float    sm_hd[16][4];
  __shared__ int64_t  sm_pair[16];

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int lt   = lane & 3;

  const int64_t slot   = (int64_t)__ldg(&l_task_slot.data[tk_idx]);
  const int64_t tbase  = (int64_t)__ldg(&l_task_base.data[tk_idx]);
  if (tid < 16) {
    sm_pair[tid] = (tid < nt) ? (int64_t)__ldg(&l_sorted_pair.data[tbase + tid]) : 0;
  }
  __syncthreads();

  const int64_t nr        = l_rows;
  const int64_t blocks    = l_cols >> 5;
  const int64_t cells     = nr * blocks;
  const int64_t qb        = (l_is_q8 != 0) ? (slot * (cells * 8 + (cells >> 1))) : (slot * (cells * 4 + (cells >> 1)));
  const int64_t db        = (l_is_q8 != 0) ? (slot * (cells * 17) + cells * 16)  : (slot * (cells * 9) + cells * 8);
  const int64_t rl        = rt * 64 + warp * 16 + g;
  const int64_t rh        = rl + 8;
  const int64_t hq_stride = l_cols >> 2;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t b0 = 0; b0 < blocks; b0 += 4) {
    const int nb_k = (int)((blocks - b0 < 4) ? (blocks - b0) : 4);
    if (nb_k == 4) {
      const int tot_q = nt * 32;
      for (int idx = tid; idx < tot_q; idx += 128) {
        int tk = idx >> 5;
        int kw = idx & 31;
        sm_hq[tk][kw] = __ldg(&l_hid_qs.data[(tbase + tk) * hq_stride + b0 * 8 + kw]);
      }
      const int tot_d = nt * 4;
      for (int idx = tid; idx < tot_d; idx += 128) {
        int tk = idx >> 2;
        int bk = idx & 3;
        sm_hd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[(tbase + tk) * blocks + (b0 + bk)]));
      }
    } else {
      const int tot_q = nt * nb_k * 8;
      for (int idx = tid; idx < tot_q; idx += 128) {
        int w  = idx & 7;
        int t1 = idx >> 3;
        int bk = t1 % nb_k;
        int tk = t1 / nb_k;
        sm_hq[tk][bk * 8 + w] = __ldg(&l_hid_qs.data[(tbase + tk) * hq_stride + (b0 + bk) * 8 + w]);
      }
      const int tot_d = nt * nb_k;
      for (int idx = tid; idx < tot_d; idx += 128) {
        int bk = idx % nb_k;
        int tk = idx / nb_k;
        sm_hd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_hid_ds.data[(tbase + tk) * blocks + (b0 + bk)]));
      }
    }
    __syncthreads();

    #pragma unroll
    for (int bk = 0; bk < 4; bk++) {
      if (bk < nb_k) {
        const int64_t b = b0 + bk;
        const float dw_l = (rl < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + rl])) : 0.0f;
        const float dw_h = (rh < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[db + b * nr + rh])) : 0.0f;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (l_is_q8 != 0) {
          if (rl < nr) {
            a0 = __ldg(&l_wq.data[qb + (b * 8 + lt) * nr + rl]);
            a2 = __ldg(&l_wq.data[qb + (b * 8 + 4 + lt) * nr + rl]);
          }
          if (rh < nr) {
            a1 = __ldg(&l_wq.data[qb + (b * 8 + lt) * nr + rh]);
            a3 = __ldg(&l_wq.data[qb + (b * 8 + 4 + lt) * nr + rh]);
          }
        } else {
          if (rl < nr) {
            uint32_t vl = __ldg(&l_wq.data[qb + (b * 4 + lt) * nr + rl]);
            a0 = ink_dp4a_iq4_lo4_reg(vl);
            a2 = ink_dp4a_iq4_hi4_reg(vl);
          }
          if (rh < nr) {
            uint32_t vh = __ldg(&l_wq.data[qb + (b * 4 + lt) * nr + rh]);
            a1 = ink_dp4a_iq4_lo4_reg(vh);
            a3 = ink_dp4a_iq4_hi4_reg(vh);
          }
        }
        uint32_t b0_0 = (g < nt) ? sm_hq[g][bk * 8 + lt] : 0u;
        uint32_t b0_1 = (g < nt) ? sm_hq[g][bk * 8 + 4 + lt] : 0u;
        int32_t d0, d1, d2, d3;
        ink_s8mma_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
        const float dx0 = (lt * 2 + 0 < nt) ? sm_hd[lt * 2 + 0][bk] : 0.0f;
        const float dx1 = (lt * 2 + 1 < nt) ? sm_hd[lt * 2 + 1][bk] : 0.0f;
        acc0[0] = __fmaf_rn(dw_l * dx0, (float)d0, acc0[0]);
        acc0[1] = __fmaf_rn(dw_l * dx1, (float)d1, acc0[1]);
        acc0[2] = __fmaf_rn(dw_h * dx0, (float)d2, acc0[2]);
        acc0[3] = __fmaf_rn(dw_h * dx1, (float)d3, acc0[3]);
        if (has1) {
          uint32_t b1_0 = (g + 8 < nt) ? sm_hq[g + 8][bk * 8 + lt] : 0u;
          uint32_t b1_1 = (g + 8 < nt) ? sm_hq[g + 8][bk * 8 + 4 + lt] : 0u;
          int32_t e0, e1, e2, e3;
          ink_s8mma_16x8x32(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
          const float dx2 = (8 + lt * 2 + 0 < nt) ? sm_hd[8 + lt * 2 + 0][bk] : 0.0f;
          const float dx3 = (8 + lt * 2 + 1 < nt) ? sm_hd[8 + lt * 2 + 1][bk] : 0.0f;
          acc1[0] = __fmaf_rn(dw_l * dx2, (float)e0, acc1[0]);
          acc1[1] = __fmaf_rn(dw_l * dx3, (float)e1, acc1[1]);
          acc1[2] = __fmaf_rn(dw_h * dx2, (float)e2, acc1[2]);
          acc1[3] = __fmaf_rn(dw_h * dx3, (float)e3, acc1[3]);
        }
      }
    }
    __syncthreads();
  }

  const int tk0 = lt * 2, tk1 = tk0 + 1;
  if (rl < nr) {
    if (tk0 < nt) l_out.data[sm_pair[tk0] * nr + rl] = acc0[0];
    if (tk1 < nt) l_out.data[sm_pair[tk1] * nr + rl] = acc0[1];
  }
  if (rh < nr) {
    if (tk0 < nt) l_out.data[sm_pair[tk0] * nr + rh] = acc0[2];
    if (tk1 < nt) l_out.data[sm_pair[tk1] * nr + rh] = acc0[3];
  }
  if (has1) {
    const int tk2 = 8 + tk0, tk3 = tk2 + 1;
    if (rl < nr) {
      if (tk2 < nt) l_out.data[sm_pair[tk2] * nr + rl] = acc1[0];
      if (tk3 < nt) l_out.data[sm_pair[tk3] * nr + rl] = acc1[1];
    }
    if (rh < nr) {
      if (tk2 < nt) l_out.data[sm_pair[tk2] * nr + rh] = acc1[2];
      if (tk3 < nt) l_out.data[sm_pair[tk3] * nr + rh] = acc1[3];
    }
  }
#else
  (void)l_is_q8; (void)l_wq; (void)l_wd; (void)l_hid_qs; (void)l_hid_ds;
  (void)l_task_slot; (void)l_task_base; (void)l_task_cnt; (void)l_sorted_pair; (void)l_out;
#endif
}

/* Fused Q8_0 attention projections (QKV+gate+rel+sink+conv) via INT8 Tensor Core mma.sync.m16n8k32 (ALL np = 1..256!).
 * 4 warps (128t) = 4 K-quarters x 16 rows x 16 tokens using identical l_desc (100% bit-exact B=1 vs DSpark verify!).
 * Launch groups = rtiles_total * ceil(tokens / 16), threads = 128. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_q8_proj_s8mma_nb16(
    int64_t coax_items, int64_t l_n_mats, int64_t l_rtiles_total, int64_t l_cols, int64_t l_tokens,
    coax_v_u32 l_desc, coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds, coax_v_f32 l_proj_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rtiles_total <= 0 || l_cols <= 0 || l_tokens <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t t_tile = item / l_rtiles_total;
  const int64_t rt     = item % l_rtiles_total;
  const int64_t t0     = t_tile * 16;
  const int nt         = (int)((l_tokens - t0 < 16) ? (l_tokens - t0) : 16);
  if (nt <= 0) return;
  const int has1 = (nt > 8) ? 1 : 0;

  uint32_t m = 0, first = 0;
  for (uint32_t i = 0; i < (uint32_t)l_n_mats; i++) {
    uint32_t e = __ldg(&l_desc.data[i * 10 + 9]);
    if ((uint32_t)rt >= e) { m = i + 1; first = e; }
  }
  if (m >= (uint32_t)l_n_mats) return;

  const uint32_t at      = m * 10;
  const int64_t q0       = (int64_t)__ldg(&l_desc.data[at + 0]);
  const int64_t d0       = (int64_t)__ldg(&l_desc.data[at + 1]);
  const int64_t nr       = (int64_t)__ldg(&l_desc.data[at + 2]);
  const int64_t lr       = (int64_t)__ldg(&l_desc.data[at + 3]);
  const int64_t x_f_base = (int64_t)__ldg(&l_desc.data[at + 4]);
  const int64_t out_off  = (int64_t)__ldg(&l_desc.data[at + 5]);
  const int64_t r0       = ((int64_t)rt - (int64_t)first) * 16;

  __shared__ float sm_red[3][16][16];
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int lt   = lane & 3;
  const int64_t rl = r0 + g, rh = rl + 8;
  const int64_t blocks    = l_cols >> 5;
  const int64_t xq_stride = l_cols >> 2;
  const int64_t xq_base   = (x_f_base >> 2) + t0 * xq_stride;
  const int64_t xd_base   = (x_f_base >> 5) + t0 * blocks;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t b = warp; b < blocks; b += 4) {
    const float dw_l = (rl < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[d0 + b * lr + rl])) : 0.0f;
    const float dw_h = (rh < nr) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[d0 + b * lr + rh])) : 0.0f;
    uint32_t a0 = (rl < nr) ? __ldg(&l_wq.data[q0 + (b * 8 + lt) * lr + rl]) : 0u;
    uint32_t a2 = (rl < nr) ? __ldg(&l_wq.data[q0 + (b * 8 + 4 + lt) * lr + rl]) : 0u;
    uint32_t a1 = (rh < nr) ? __ldg(&l_wq.data[q0 + (b * 8 + lt) * lr + rh]) : 0u;
    uint32_t a3 = (rh < nr) ? __ldg(&l_wq.data[q0 + (b * 8 + 4 + lt) * lr + rh]) : 0u;
    uint32_t b0_0 = (g < nt) ? __ldg(&l_x_qs.data[xq_base + (int64_t)g * xq_stride + b * 8 + lt]) : 0u;
    uint32_t b0_1 = (g < nt) ? __ldg(&l_x_qs.data[xq_base + (int64_t)g * xq_stride + b * 8 + 4 + lt]) : 0u;
    int32_t c0, c1, c2, c3;
    ink_s8mma_16x8x32(c0, c1, c2, c3, a0, a1, a2, a3, b0_0, b0_1);
    const float dx0 = (lt * 2 + 0 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)(lt * 2 + 0) * blocks + b])) : 0.0f;
    const float dx1 = (lt * 2 + 1 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)(lt * 2 + 1) * blocks + b])) : 0.0f;
    acc0[0] = __fmaf_rn(dw_l * dx0, (float)c0, acc0[0]);
    acc0[1] = __fmaf_rn(dw_l * dx1, (float)c1, acc0[1]);
    acc0[2] = __fmaf_rn(dw_h * dx0, (float)c2, acc0[2]);
    acc0[3] = __fmaf_rn(dw_h * dx1, (float)c3, acc0[3]);
    if (has1) {
      uint32_t b1_0 = (g + 8 < nt) ? __ldg(&l_x_qs.data[xq_base + (int64_t)(g + 8) * xq_stride + b * 8 + lt]) : 0u;
      uint32_t b1_1 = (g + 8 < nt) ? __ldg(&l_x_qs.data[xq_base + (int64_t)(g + 8) * xq_stride + b * 8 + 4 + lt]) : 0u;
      int32_t e0, e1, e2, e3;
      ink_s8mma_16x8x32(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
      const float dx2 = (8 + lt * 2 + 0 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)(8 + lt * 2 + 0) * blocks + b])) : 0.0f;
      const float dx3 = (8 + lt * 2 + 1 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[xd_base + (int64_t)(8 + lt * 2 + 1) * blocks + b])) : 0.0f;
      acc1[0] = __fmaf_rn(dw_l * dx2, (float)e0, acc1[0]);
      acc1[1] = __fmaf_rn(dw_l * dx3, (float)e1, acc1[1]);
      acc1[2] = __fmaf_rn(dw_h * dx2, (float)e2, acc1[2]);
      acc1[3] = __fmaf_rn(dw_h * dx3, (float)e3, acc1[3]);
    }
  }

  const int tk0 = lt * 2, tk1 = tk0 + 1;
  if (warp > 0) {
    const int wm = warp - 1;
    sm_red[wm][g][tk0] = acc0[0];
    sm_red[wm][g][tk1] = acc0[1];
    sm_red[wm][g + 8][tk0] = acc0[2];
    sm_red[wm][g + 8][tk1] = acc0[3];
    if (has1) {
      sm_red[wm][g][8 + tk0] = acc1[0];
      sm_red[wm][g][8 + tk1] = acc1[1];
      sm_red[wm][g + 8][8 + tk0] = acc1[2];
      sm_red[wm][g + 8][8 + tk1] = acc1[3];
    }
  }
  __syncthreads();
  if (warp == 0) {
    if (rl < nr) {
      if (tk0 < nt) l_proj_out.data[out_off + (t0 + tk0) * nr + rl] = ((acc0[0] + sm_red[0][g][tk0]) + sm_red[1][g][tk0]) + sm_red[2][g][tk0];
      if (tk1 < nt) l_proj_out.data[out_off + (t0 + tk1) * nr + rl] = ((acc0[1] + sm_red[0][g][tk1]) + sm_red[1][g][tk1]) + sm_red[2][g][tk1];
    }
    if (rh < nr) {
      if (tk0 < nt) l_proj_out.data[out_off + (t0 + tk0) * nr + rh] = ((acc0[2] + sm_red[0][g + 8][tk0]) + sm_red[1][g + 8][tk0]) + sm_red[2][g + 8][tk0];
      if (tk1 < nt) l_proj_out.data[out_off + (t0 + tk1) * nr + rh] = ((acc0[3] + sm_red[0][g + 8][tk1]) + sm_red[1][g + 8][tk1]) + sm_red[2][g + 8][tk1];
    }
    if (has1) {
      const int tk2 = 8 + tk0, tk3 = tk2 + 1;
      if (rl < nr) {
        if (tk2 < nt) l_proj_out.data[out_off + (t0 + tk2) * nr + rl] = ((acc1[0] + sm_red[0][g][tk2]) + sm_red[1][g][tk2]) + sm_red[2][g][tk2];
        if (tk3 < nt) l_proj_out.data[out_off + (t0 + tk3) * nr + rl] = ((acc1[1] + sm_red[0][g][tk3]) + sm_red[1][g][tk3]) + sm_red[2][g][tk3];
      }
      if (rh < nr) {
        if (tk2 < nt) l_proj_out.data[out_off + (t0 + tk2) * nr + rh] = ((acc1[2] + sm_red[0][g + 8][tk2]) + sm_red[1][g + 8][tk2]) + sm_red[2][g + 8][tk2];
        if (tk3 < nt) l_proj_out.data[out_off + (t0 + tk3) * nr + rh] = ((acc1[3] + sm_red[0][g + 8][tk3]) + sm_red[1][g + 8][tk3]) + sm_red[2][g + 8][tk3];
      }
    }
  }
#else
  (void)l_n_mats; (void)l_desc; (void)l_wq; (void)l_wd;
  (void)l_x_qs; (void)l_x_ds; (void)l_proj_out;
#endif
}

/* Q8_0 GEMM (O_proj split-K + LM_HEAD sk=1) via INT8 Tensor Core mma.sync.m16n8k32 (ALL np = 1..256!).
 * 4 warps (128t) = 64 rows x 16 tokens. Zero-barrier __ldg fast path for nt <= 8, SMEM path for nt = 9..16.
 * Launch groups = ceil(rows / 64) * sk * ceil(tokens / 16), threads = 128. */
extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_q8_gemm_s8mma_nb16(
    int64_t coax_items, int64_t l_rows, int64_t l_lrows, int64_t l_cols, int64_t l_tokens, int64_t l_sk,
    coax_v_u32 l_wq, coax_v_u16 l_wd,
    coax_v_u32 l_x_qs, coax_v_u16 l_x_ds, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_tokens <= 0 || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_dp4a_pdl_wait();
  const int64_t rtiles = (l_rows + 63) >> 6;
  const int64_t rs     = rtiles * l_sk;
  const int64_t t_tile = item / rs;
  const int64_t rem    = item % rs;
  const int64_t k_idx  = rem / rtiles;
  const int64_t rt     = rem % rtiles;
  const int64_t t0     = t_tile * 16;
  const int nt         = (int)((l_tokens - t0 < 16) ? (l_tokens - t0) : 16);
  if (nt <= 0) return;
  const int has1 = (nt > 8) ? 1 : 0;

  __shared__ uint32_t sm_xq[16][36];
  __shared__ float    sm_xd[16][4];

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int lt   = lane & 3;
  const int64_t rl        = rt * 64 + warp * 16 + g;
  const int64_t rh        = rl + 8;
  const int64_t lr        = l_lrows;
  const int64_t blocks    = l_cols >> 5;
  const int64_t chunk     = (blocks + l_sk - 1) / l_sk;
  const int64_t b_start   = k_idx * chunk;
  int64_t b_end           = b_start + chunk;
  if (b_end > blocks) b_end = blocks;
  const int64_t xq_stride = l_cols >> 2;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (nt <= 8) {
    for (int64_t b = b_start; b < b_end; b++) {
      const float dw_l = (rl < l_rows) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + rl])) : 0.0f;
      const float dw_h = (rh < l_rows) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + rh])) : 0.0f;
      uint32_t a0 = (rl < l_rows) ? __ldg(&l_wq.data[(b * 8 + lt) * lr + rl]) : 0u;
      uint32_t a2 = (rl < l_rows) ? __ldg(&l_wq.data[(b * 8 + 4 + lt) * lr + rl]) : 0u;
      uint32_t a1 = (rh < l_rows) ? __ldg(&l_wq.data[(b * 8 + lt) * lr + rh]) : 0u;
      uint32_t a3 = (rh < l_rows) ? __ldg(&l_wq.data[(b * 8 + 4 + lt) * lr + rh]) : 0u;
      uint32_t b0_0 = (g < nt) ? __ldg(&l_x_qs.data[(t0 + g) * xq_stride + b * 8 + lt]) : 0u;
      uint32_t b0_1 = (g < nt) ? __ldg(&l_x_qs.data[(t0 + g) * xq_stride + b * 8 + 4 + lt]) : 0u;
      int32_t c0, c1, c2, c3;
      ink_s8mma_16x8x32(c0, c1, c2, c3, a0, a1, a2, a3, b0_0, b0_1);
      const float dx0 = (lt * 2 + 0 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[(t0 + lt * 2 + 0) * blocks + b])) : 0.0f;
      const float dx1 = (lt * 2 + 1 < nt) ? ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[(t0 + lt * 2 + 1) * blocks + b])) : 0.0f;
      acc0[0] = __fmaf_rn(dw_l * dx0, (float)c0, acc0[0]);
      acc0[1] = __fmaf_rn(dw_l * dx1, (float)c1, acc0[1]);
      acc0[2] = __fmaf_rn(dw_h * dx0, (float)c2, acc0[2]);
      acc0[3] = __fmaf_rn(dw_h * dx1, (float)c3, acc0[3]);
    }
  } else {
    for (int64_t b0 = b_start; b0 < b_end; b0 += 4) {
      const int nb_k = (int)((b_end - b0 < 4) ? (b_end - b0) : 4);
      if (nb_k == 4) {
        const int tot_q = nt * 32;
        for (int idx = tid; idx < tot_q; idx += 128) {
          int tk = idx >> 5;
          int kw = idx & 31;
          sm_xq[tk][kw] = __ldg(&l_x_qs.data[(t0 + tk) * xq_stride + b0 * 8 + kw]);
        }
        const int tot_d = nt * 4;
        for (int idx = tid; idx < tot_d; idx += 128) {
          int tk = idx >> 2;
          int bk = idx & 3;
          sm_xd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[(t0 + tk) * blocks + (b0 + bk)]));
        }
      } else {
        const int tot_q = nt * nb_k * 8;
        for (int idx = tid; idx < tot_q; idx += 128) {
          int w  = idx & 7;
          int t1 = idx >> 3;
          int bk = t1 % nb_k;
          int tk = t1 / nb_k;
          sm_xq[tk][bk * 8 + w] = __ldg(&l_x_qs.data[(t0 + tk) * xq_stride + (b0 + bk) * 8 + w]);
        }
        const int tot_d = nt * nb_k;
        for (int idx = tid; idx < tot_d; idx += 128) {
          int bk = idx % nb_k;
          int tk = idx / nb_k;
          sm_xd[tk][bk] = ink_dp4a_f16_to_f32(__ldg(&l_x_ds.data[(t0 + tk) * blocks + (b0 + bk)]));
        }
      }
      __syncthreads();

      #pragma unroll
      for (int bk = 0; bk < 4; bk++) {
        if (bk < nb_k) {
          const int64_t b = b0 + bk;
          const float dw_l = (rl < l_rows) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + rl])) : 0.0f;
          const float dw_h = (rh < l_rows) ? ink_dp4a_f16_to_f32(__ldg(&l_wd.data[b * lr + rh])) : 0.0f;
          uint32_t a0 = (rl < l_rows) ? __ldg(&l_wq.data[(b * 8 + lt) * lr + rl]) : 0u;
          uint32_t a2 = (rl < l_rows) ? __ldg(&l_wq.data[(b * 8 + 4 + lt) * lr + rl]) : 0u;
          uint32_t a1 = (rh < l_rows) ? __ldg(&l_wq.data[(b * 8 + lt) * lr + rh]) : 0u;
          uint32_t a3 = (rh < l_rows) ? __ldg(&l_wq.data[(b * 8 + 4 + lt) * lr + rh]) : 0u;
          uint32_t b0_0 = (g < nt) ? sm_xq[g][bk * 8 + lt] : 0u;
          uint32_t b0_1 = (g < nt) ? sm_xq[g][bk * 8 + 4 + lt] : 0u;
          int32_t c0, c1, c2, c3;
          ink_s8mma_16x8x32(c0, c1, c2, c3, a0, a1, a2, a3, b0_0, b0_1);
          const float dx0 = (lt * 2 + 0 < nt) ? sm_xd[lt * 2 + 0][bk] : 0.0f;
          const float dx1 = (lt * 2 + 1 < nt) ? sm_xd[lt * 2 + 1][bk] : 0.0f;
          acc0[0] = __fmaf_rn(dw_l * dx0, (float)c0, acc0[0]);
          acc0[1] = __fmaf_rn(dw_l * dx1, (float)c1, acc0[1]);
          acc0[2] = __fmaf_rn(dw_h * dx0, (float)c2, acc0[2]);
          acc0[3] = __fmaf_rn(dw_h * dx1, (float)c3, acc0[3]);
          if (has1) {
            uint32_t b1_0 = (g + 8 < nt) ? sm_xq[g + 8][bk * 8 + lt] : 0u;
            uint32_t b1_1 = (g + 8 < nt) ? sm_xq[g + 8][bk * 8 + 4 + lt] : 0u;
            int32_t e0, e1, e2, e3;
            ink_s8mma_16x8x32(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
            const float dx2 = (8 + lt * 2 + 0 < nt) ? sm_xd[8 + lt * 2 + 0][bk] : 0.0f;
            const float dx3 = (8 + lt * 2 + 1 < nt) ? sm_xd[8 + lt * 2 + 1][bk] : 0.0f;
            acc1[0] = __fmaf_rn(dw_l * dx2, (float)e0, acc1[0]);
            acc1[1] = __fmaf_rn(dw_l * dx3, (float)e1, acc1[1]);
            acc1[2] = __fmaf_rn(dw_h * dx2, (float)e2, acc1[2]);
            acc1[3] = __fmaf_rn(dw_h * dx3, (float)e3, acc1[3]);
          }
        }
      }
      __syncthreads();
    }
  }

  const int64_t pbase = k_idx * l_tokens * l_rows;
  const int tk0 = lt * 2, tk1 = tk0 + 1;
  if (rl < l_rows) {
    if (tk0 < nt) l_out.data[pbase + (t0 + tk0) * l_rows + rl] = acc0[0];
    if (tk1 < nt) l_out.data[pbase + (t0 + tk1) * l_rows + rl] = acc0[1];
  }
  if (rh < l_rows) {
    if (tk0 < nt) l_out.data[pbase + (t0 + tk0) * l_rows + rh] = acc0[2];
    if (tk1 < nt) l_out.data[pbase + (t0 + tk1) * l_rows + rh] = acc0[3];
  }
  if (has1) {
    const int tk2 = 8 + tk0, tk3 = tk2 + 1;
    if (rl < l_rows) {
      if (tk2 < nt) l_out.data[pbase + (t0 + tk2) * l_rows + rl] = acc1[0];
      if (tk3 < nt) l_out.data[pbase + (t0 + tk3) * l_rows + rl] = acc1[1];
    }
    if (rh < l_rows) {
      if (tk2 < nt) l_out.data[pbase + (t0 + tk2) * l_rows + rh] = acc1[2];
      if (tk3 < nt) l_out.data[pbase + (t0 + tk3) * l_rows + rh] = acc1[3];
    }
  }
#else
  (void)l_lrows; (void)l_wq; (void)l_wd; (void)l_x_qs; (void)l_x_ds; (void)l_out;
#endif
}

// ============================================================================
// RC-10D (psionic#1259): 5-Tap Parallel DFlash (B = 8..16, K = 7..15) Kernels
// ============================================================================

static __device__ __forceinline__ float ink_df_bf16(uint16_t u) {
  return __uint_as_float(((uint32_t)u) << 16);
}
static __device__ __forceinline__ uint16_t ink_df_bf16_rne(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7F800000u) == 0x7F800000u) return (b & 0x007FFFFFu) ? (uint16_t)0x7FC0u : (uint16_t)(b >> 16);
  return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}
static __device__ __forceinline__ void ink_pdl_wait(void) {
#if INK_SM120A_ENABLED
  ink_sm120_pdl_wait();
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dflash_taps_unit_norm(
    int64_t coax_items, int64_t l_stride_nb, int64_t l_d, float l_eps,
    coax_v_f32 l_taps, coax_v_f32 l_cat_f32, coax_v_u16 l_cat_bf16) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_d <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x;
  int64_t tok = item / 5, tap = item % 5;
  int64_t sb = (tap * l_stride_nb + tok) * l_d;
  int64_t db = (tok * 5 + tap) * l_d;
  (void)l_eps;
  ink_pdl_wait();
  for (int64_t i = tid; i < l_d; i += 256) {
    float y = l_taps.data[sb + i];
    l_cat_f32.data[db + i] = y;
    l_cat_bf16.data[db + i] = ink_df_bf16_rne(y);
  }
  ink_pdl_launch_dep();
#else
  (void)l_stride_nb; (void)l_eps; (void)l_taps; (void)l_cat_f32; (void)l_cat_bf16;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_rmsn_act(
    int64_t coax_items, int64_t l_d, int64_t l_x_off, int64_t l_do_mx, float l_eps,
    coax_v_f32 l_x, coax_v_u16 l_w_bf16, coax_v_u16 l_out_bf16,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_d <= 0 || (l_d & 127) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t xb = (l_x_off + item) * l_d, ob = item * l_d;
  int64_t n_k128 = l_d >> 7, mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ float sm_ss[4];
  __shared__ uint32_t sm_s[128];
  ink_pdl_wait();
  float ss = 0.0f;
  for (int64_t i = tid; i < l_d; i += 128) {
    float v = l_x.data[xb + i];
    ss = __fmaf_rn(v, v, ss);
  }
  for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float inv = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / (float)l_d + l_eps);
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t i = (k128 << 7) + tid;
    float yv = l_x.data[xb + i] * inv * ink_df_bf16(l_w_bf16.data[i]);
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    l_out_bf16.data[ob + i] = ink_df_bf16_rne(yv);
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
      if (lane == 0 && k128 < 32) sm_s[k128 * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    if (tid < n_k128 && tid < 32) {
      l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  }
#else
  (void)l_do_mx; (void)n_k128; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_x_off; (void)l_do_mx; (void)l_eps; (void)l_x; (void)l_w_bf16;
  (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_mix4_rmsn_act(
    int64_t coax_items, int64_t l_stride_nb, int64_t l_d, int64_t l_do_mx,
    float l_a0, float l_a1, float l_a2, float l_a3, float l_eps,
    coax_v_f32 l_taps5, coax_v_f32 l_hfc, coax_v_u16 l_w_bf16, coax_v_u16 l_out_bf16,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_d <= 0 || (l_d & 127) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t s0 = item * l_d, s3 = (3 * l_stride_nb + item) * l_d, s4 = (4 * l_stride_nb + item) * l_d;
  int64_t ob = item * l_d, n_k128 = l_d >> 7, mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ float sm_ss[4];
  __shared__ uint32_t sm_s[128];
  ink_pdl_wait();
  float ss = 0.0f;
  for (int64_t i = tid; i < l_d; i += 128) {
    float v = l_a0 * l_taps5.data[s0 + i] + l_a1 * l_hfc.data[ob + i]
            + l_a2 * l_taps5.data[s3 + i] + l_a3 * l_taps5.data[s4 + i];
    ss = __fmaf_rn(v, v, ss);
  }
  for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float inv = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / (float)l_d + l_eps);
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t i = (k128 << 7) + tid;
    float v = l_a0 * l_taps5.data[s0 + i] + l_a1 * l_hfc.data[ob + i]
            + l_a2 * l_taps5.data[s3 + i] + l_a3 * l_taps5.data[s4 + i];
    float yv = v * inv * ink_df_bf16(l_w_bf16.data[i]);
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    l_out_bf16.data[ob + i] = ink_df_bf16_rne(yv);
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
      if (lane == 0 && k128 < 32) sm_s[k128 * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    if (tid < n_k128 && tid < 32) {
      l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  }
#else
  (void)l_do_mx; (void)n_k128; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_stride_nb; (void)l_do_mx; (void)l_a0; (void)l_a1; (void)l_a2; (void)l_a3; (void)l_eps;
  (void)l_taps5; (void)l_hfc; (void)l_w_bf16; (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_dflash_kv_absorb_nl(
    int64_t coax_items, int64_t l_pos_arg, int64_t l_nl, int64_t l_swa_cap, int64_t l_full_cap,
    float l_eps, coax_v_f32 l_kv_raw, coax_v_u16 l_kn_all, coax_v_f32 l_inv_freq,
    coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u32 l_meta) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t nl = (l_nl < 0) ? -l_nl : l_nl;
  if (item >= coax_items || nl <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t kh = item & 7, rem = item >> 3;
  int64_t li = rem % nl, tok = rem / nl;
  int64_t n_tok = coax_items / (nl * 8);
  __shared__ float sm_ss[2];
  ink_pdl_wait();
  int64_t p0 = (l_pos_arg < 0) ? (int64_t)l_meta.data[0] : l_pos_arg;
  int64_t pos = p0 + tok;
  int64_t is_swa = (li == 1) ? 0 : 1;
  int64_t cap = is_swa ? l_swa_cap : l_full_cap;
  int64_t slot = is_swa ? (pos % cap) : (pos < cap ? pos : (cap - 1));
  int64_t c_layer_off = ((li == 0) ? 0 : ((li == 1) ? l_swa_cap : (l_swa_cap + l_full_cap + (li - 2) * l_swa_cap))) * 1024;
  int64_t kv_idx = (l_nl < 0) ? (li * n_tok + tok) : (tok * nl + li);
  int64_t rkb = kv_idx * 2048 + kh * 128;
  int64_t rvb = kv_idx * 2048 + 1024 + kh * 128;
  int64_t cb  = c_layer_off + slot * 1024 + kh * 128;
  float k0 = l_kv_raw.data[rkb + tid], k1 = l_kv_raw.data[rkb + tid + 64];
  float ss = k0 * k0 + k1 * k1;
  for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float inv = rsqrtf((sm_ss[0] + sm_ss[1]) * (1.0f / 128.0f) + l_eps);
  int64_t knb = li * 128;
  k0 *= inv * ink_df_bf16(l_kn_all.data[knb + tid]);
  k1 *= inv * ink_df_bf16(l_kn_all.data[knb + tid + 64]);
  float ang = (float)pos * l_inv_freq.data[tid];
  float cs = __cosf(ang), sn = __sinf(ang);
  l_k_cache.data[cb + tid]      = ink_df_bf16_rne(k0 * cs - k1 * sn);
  l_k_cache.data[cb + tid + 64] = ink_df_bf16_rne(k1 * cs + k0 * sn);
  l_v_cache.data[cb + tid]      = ink_df_bf16_rne(l_kv_raw.data[rvb + tid]);
  l_v_cache.data[cb + tid + 64] = ink_df_bf16_rne(l_kv_raw.data[rvb + tid + 64]);
  ink_pdl_launch_dep();
#else
  (void)l_pos_arg; (void)l_swa_cap; (void)l_full_cap; (void)l_eps;
  (void)l_kv_raw; (void)l_kn_all; (void)l_inv_freq; (void)l_k_cache; (void)l_v_cache; (void)l_meta;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_block_prep_nb16(
    int64_t coax_items, int64_t l_d, int64_t l_do_mx, float l_eps,
    coax_v_f32 l_clamp_embs, coax_v_u16 l_slot_mask_bf16, coax_v_u16 l_ln0_bf16,
    coax_v_u32 l_meta, coax_v_f32 l_res_out, coax_v_u16 l_out_bf16,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_d <= 0 || (l_d & 127) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t ob = item * l_d, n_k128 = l_d >> 7, mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ float sm_ss[4];
  __shared__ uint32_t sm_s[128];
  ink_pdl_wait();
  uint32_t cmask = l_meta.data[1];
  int is_clamped = ((cmask >> (uint32_t)item) & 1u) != 0u;
  float ss = 0.0f;
  for (int64_t i = tid; i < l_d; i += 128) {
    float v = is_clamped ? l_clamp_embs.data[ob + i] : ink_df_bf16(l_slot_mask_bf16.data[ob + i]);
    l_res_out.data[ob + i] = v;
    ss = __fmaf_rn(v, v, ss);
  }
  for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
  if (lane == 0) sm_ss[warp] = ss;
  __syncthreads();
  float inv = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) / (float)l_d + l_eps);
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t i = (k128 << 7) + tid;
    float yv = l_res_out.data[ob + i] * inv * ink_df_bf16(l_ln0_bf16.data[i]);
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    l_out_bf16.data[ob + i] = ink_df_bf16_rne(yv);
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
      if (lane == 0 && k128 < 32) sm_s[k128 * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    if (tid < n_k128 && tid < 32) {
      l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  }
#else
  (void)l_do_mx; (void)n_k128; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_do_mx; (void)l_eps; (void)l_clamp_embs; (void)l_slot_mask_bf16;
  (void)l_ln0_bf16; (void)l_meta; (void)l_res_out; (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void ink_tc_dflash_qkv_rope_nb16(
    int64_t coax_items, int64_t l_pos_arg, float l_eps,
    coax_v_f32 l_qkv, coax_v_u16 l_qn, coax_v_u16 l_kn, coax_v_f32 l_inv_freq,
    coax_v_f32 l_q_rot, coax_v_f32 l_k_rot, coax_v_f32 l_v_blk, coax_v_u32 l_meta) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t j = item / 24, h = item % 24, kh = h / 3, do_kv = (h % 3 == 0);
  __shared__ float sm_q[2], sm_k[2];
  ink_pdl_wait();
  int64_t p0 = (l_pos_arg < 0) ? (int64_t)l_meta.data[0] : l_pos_arg;
  float pos = (float)(p0 + j), scale = 0.0883883476f;
  int64_t qb = j * 5120 + h * 128;
  float q0 = l_qkv.data[qb + tid], q1 = l_qkv.data[qb + tid + 64];
  float qs = q0 * q0 + q1 * q1, k0 = 0.0f, k1 = 0.0f, ks = 0.0f;
  if (do_kv) {
    int64_t kb = j * 5120 + 3072 + kh * 128, vb = j * 5120 + 4096 + kh * 128, vo = j * 1024 + kh * 128;
    k0 = l_qkv.data[kb + tid]; k1 = l_qkv.data[kb + tid + 64]; ks = k0 * k0 + k1 * k1;
    l_v_blk.data[vo + tid] = l_qkv.data[vb + tid]; l_v_blk.data[vo + tid + 64] = l_qkv.data[vb + tid + 64];
  }
  for (int off = 16; off >= 1; off >>= 1) {
    qs += __shfl_xor_sync(0xFFFFFFFFu, qs, off);
    ks += __shfl_xor_sync(0xFFFFFFFFu, ks, off);
  }
  if (lane == 0) { sm_q[warp] = qs; sm_k[warp] = ks; }
  __syncthreads();
  float qi = rsqrtf((sm_q[0] + sm_q[1]) * (1.0f / 128.0f) + l_eps);
  float ang = pos * l_inv_freq.data[tid], cs = __cosf(ang), sn = __sinf(ang);
  q0 *= qi * ink_df_bf16(l_qn.data[tid]); q1 *= qi * ink_df_bf16(l_qn.data[tid + 64]);
  int64_t qo = j * 3072 + h * 128;
  l_q_rot.data[qo + tid] = (q0 * cs - q1 * sn) * scale;
  l_q_rot.data[qo + tid + 64] = (q1 * cs + q0 * sn) * scale;
  if (do_kv) {
    float ki = rsqrtf((sm_k[0] + sm_k[1]) * (1.0f / 128.0f) + l_eps);
    k0 *= ki * ink_df_bf16(l_kn.data[tid]); k1 *= ki * ink_df_bf16(l_kn.data[tid + 64]);
    int64_t ko = j * 1024 + kh * 128;
    l_k_rot.data[ko + tid] = k0 * cs - k1 * sn;
    l_k_rot.data[ko + tid + 64] = k1 * cs + k0 * sn;
  }
  ink_pdl_launch_dep();
#else
  (void)l_pos_arg; (void)l_eps; (void)l_qkv; (void)l_qn; (void)l_kn; (void)l_inv_freq;
  (void)l_q_rot; (void)l_k_rot; (void)l_v_blk; (void)l_meta;
#endif
}

extern "C" __global__ __launch_bounds__(32, 16) void ink_tc_dflash_attn_sk_nb16(
    int64_t coax_items, int64_t l_pos_arg, int64_t l_li, int64_t l_swa_cap, int64_t l_full_cap,
    int64_t l_B, int64_t l_sk, coax_v_f32 l_q_rot, coax_v_f32 l_k_rot, coax_v_f32 l_v_blk,
    coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_f32 l_part_o, coax_v_f32 l_part_ms, coax_v_u32 l_meta) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_sk <= 0 || l_B <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int lane = (int)threadIdx.x;
  int64_t split = item % l_sk, rem = item / l_sk, h = rem % 24, j = rem / 24, kh = h / 3;
  ink_pdl_wait();
  int64_t p0 = (l_pos_arg < 0) ? (int64_t)l_meta.data[0] : l_pos_arg;
  int64_t is_swa = (l_li == 1) ? 0 : 1;
  int64_t cap = is_swa ? l_swa_cap : l_full_cap;
  int64_t k_start = (is_swa && p0 > l_swa_cap) ? (p0 - l_swa_cap) : 0;
  int64_t n_ctx = p0 - k_start;
  int64_t chunk = (n_ctx + l_sk - 1) / l_sk;
  int64_t k_lo = k_start + split * chunk, k_hi = k_lo + chunk;
  if (k_hi > p0) k_hi = p0;
  int64_t c_layer_off = ((l_li == 0) ? 0 : ((l_li == 1) ? l_swa_cap : (l_swa_cap + l_full_cap + (l_li - 2) * l_swa_cap))) * 1024;
  int64_t qo = j * 3072 + h * 128;
  float q0 = l_q_rot.data[qo + lane], q1 = l_q_rot.data[qo + lane + 32];
  float q2 = l_q_rot.data[qo + lane + 64], q3 = l_q_rot.data[qo + lane + 96];
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, m_val = -1.0e30f, s_val = 0.0f;
  for (int64_t kp = k_lo; kp < k_hi; kp++) {
    int64_t slot = is_swa ? (kp % cap) : (kp < cap ? kp : (cap - 1));
    int64_t cb = c_layer_off + slot * 1024 + kh * 128;
    float dot = q0 * ink_df_bf16(l_k_cache.data[cb + lane]) + q1 * ink_df_bf16(l_k_cache.data[cb + lane + 32])
              + q2 * ink_df_bf16(l_k_cache.data[cb + lane + 64]) + q3 * ink_df_bf16(l_k_cache.data[cb + lane + 96]);
    for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    float m_new = fmaxf(m_val, dot);
    float al = (s_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
    float w = expf(dot - m_new);
    s_val = s_val * al + w; m_val = m_new;
    o0 = o0 * al + w * ink_df_bf16(l_v_cache.data[cb + lane]);
    o1 = o1 * al + w * ink_df_bf16(l_v_cache.data[cb + lane + 32]);
    o2 = o2 * al + w * ink_df_bf16(l_v_cache.data[cb + lane + 64]);
    o3 = o3 * al + w * ink_df_bf16(l_v_cache.data[cb + lane + 96]);
  }
  if (split == 0) {
    int64_t kk_lim = (j < 8 && l_B > 8) ? 8 : l_B;
    for (int64_t kk = 0; kk < kk_lim; kk++) {
      int64_t kb = kk * 1024 + kh * 128;
      float dot = q0 * l_k_rot.data[kb + lane] + q1 * l_k_rot.data[kb + lane + 32]
                + q2 * l_k_rot.data[kb + lane + 64] + q3 * l_k_rot.data[kb + lane + 96];
      for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      float m_new = fmaxf(m_val, dot);
      float al = (s_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
      float w = expf(dot - m_new);
      s_val = s_val * al + w; m_val = m_new;
      o0 = o0 * al + w * l_v_blk.data[kb + lane];
      o1 = o1 * al + w * l_v_blk.data[kb + lane + 32];
      o2 = o2 * al + w * l_v_blk.data[kb + lane + 64];
      o3 = o3 * al + w * l_v_blk.data[kb + lane + 96];
    }
  }
  int64_t ob = item * 128;
  l_part_o.data[ob + lane] = o0; l_part_o.data[ob + lane + 32] = o1;
  l_part_o.data[ob + lane + 64] = o2; l_part_o.data[ob + lane + 96] = o3;
  if (lane == 0) { l_part_ms.data[item * 2 + 0] = m_val; l_part_ms.data[item * 2 + 1] = s_val; }
  ink_pdl_launch_dep();
#else
  (void)l_pos_arg; (void)l_li; (void)l_swa_cap; (void)l_full_cap;
  (void)l_q_rot; (void)l_k_rot; (void)l_v_blk; (void)l_k_cache; (void)l_v_cache;
  (void)l_part_o; (void)l_part_ms; (void)l_meta;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_attn_reduce_nb16(
    int64_t coax_items, int64_t l_sk, int64_t l_do_mx,
    coax_v_f32 l_part_o, coax_v_f32 l_part_ms, coax_v_u16 l_out_bf16,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t j = (int64_t)blockIdx.x;
  if (j >= coax_items || l_sk <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t ob = j * 3072, mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ uint32_t sm_s[96];
  ink_pdl_wait();
  for (int64_t h = 0; h < 24; h++) {
    int64_t qh = j * 24 + h;
    float gmax = -1.0e30f;
    for (int64_t s = 0; s < l_sk; s++) {
      int64_t mb = (qh * l_sk + s) * 2;
      if (l_part_ms.data[mb + 1] > 0.0f) gmax = fmaxf(gmax, l_part_ms.data[mb + 0]);
    }
    float gsum = 0.0f, acc = 0.0f;
    for (int64_t s = 0; s < l_sk; s++) {
      int64_t sb = qh * l_sk + s;
      float sv = l_part_ms.data[sb * 2 + 1];
      if (sv > 0.0f) {
        float f = expf(l_part_ms.data[sb * 2 + 0] - gmax);
        gsum += sv * f;
        acc += l_part_o.data[sb * 128 + tid] * f;
      }
    }
    float yv = (gsum > 0.0f) ? (acc / gsum) : 0.0f;
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    l_out_bf16.data[ob + h * 128 + tid] = ink_df_bf16_rne(yv);
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + h * 32 + (tid >> 2)] = e4;
      if (lane == 0) sm_s[h * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    if (tid < 24) l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
  }
#else
  (void)l_do_mx; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_do_mx; (void)l_part_o; (void)l_part_ms; (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_silu_act_nb16(
    int64_t coax_items, int64_t l_inter, int64_t l_do_mx,
    coax_v_f32 l_gu, coax_v_u16 l_out_bf16, coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t j = (int64_t)blockIdx.x;
  if (j >= coax_items || l_inter <= 0 || (l_inter & 127) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t gb = j * (2 * l_inter), ob = j * l_inter, n_k128 = l_inter >> 7;
  int64_t mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ uint32_t sm_s[288];
  ink_pdl_wait();
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t i = (k128 << 7) + tid;
    float g = l_gu.data[gb + i], u = l_gu.data[gb + l_inter + i];
    float yv = (g / (1.0f + expf(-g))) * u;
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    l_out_bf16.data[ob + i] = ink_df_bf16_rne(yv);
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
      if (lane == 0 && k128 < 72) sm_s[k128 * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    for (int64_t k = tid; k < n_k128 && k < 72; k += 128) {
      l_out_sc.data[sc_base + k] = sm_s[k * 4 + 0] | (sm_s[k * 4 + 1] << 8) | (sm_s[k * 4 + 2] << 16) | (sm_s[k * 4 + 3] << 24);
    }
  }
#else
  (void)l_do_mx; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_do_mx; (void)l_gu; (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_dflash_add_res(
    int64_t coax_items, coax_v_f32 l_src, coax_v_f32 l_dst) {
  int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
  if ((int64_t)blockIdx.x >= coax_items || idx >= l_dst.count) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_pdl_wait();
  l_dst.data[idx] += l_src.data[idx];
  ink_pdl_launch_dep();
#else
  (void)l_src; (void)l_dst;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc_dflash_refiner_ctx_prep(
    int64_t coax_items, int64_t l_count, int64_t l_d, int64_t l_do_mx,
    coax_v_u16 l_x_bf16, coax_v_u16 l_fctx_bf16, coax_v_u16 l_out_bf16,
    coax_v_u32 l_out_mx, coax_v_u32 l_out_sc) {
  int64_t j = (int64_t)blockIdx.x;
  if (j >= coax_items || j >= l_count || l_d <= 0 || (l_d & 127) != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t tot_d = 2 * l_d, n_k128 = tot_d >> 7;
  int64_t ob = j * tot_d, mx_base = ob >> 2, sc_base = ob >> 7;
  __shared__ uint32_t sm_s[144];
  ink_pdl_wait();
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    int64_t c0 = (k128 << 7) + tid;
    uint16_t u = (c0 < l_d) ? l_x_bf16.data[(1 + j) * l_d + c0] : l_fctx_bf16.data[c0 - l_d];
    l_out_bf16.data[ob + c0] = u;
#if INK_SM120A_ENABLED
    if (l_do_mx != 0) {
      float yv = ink_df_bf16(u);
      float amax = fabsf(yv);
      for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
      float sc = ink_sm120_ue8m0_to_f32(sb);
      float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
      float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
      uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
      uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
      if ((lane & 3) == 0) l_out_mx.data[mx_base + k128 * 32 + (tid >> 2)] = e4;
      if (lane == 0 && k128 < 36) sm_s[k128 * 4 + warp] = sb;
    }
#endif
  }
#if INK_SM120A_ENABLED
  if (l_do_mx != 0) {
    __syncthreads();
    if (tid < n_k128 && tid < 36) {
      l_out_sc.data[sc_base + tid] = sm_s[tid * 4 + 0] | (sm_s[tid * 4 + 1] << 8) | (sm_s[tid * 4 + 2] << 16) | (sm_s[tid * 4 + 3] << 24);
    }
  }
#else
  (void)l_do_mx; (void)warp; (void)lane; (void)mx_base; (void)sc_base; (void)sm_s; (void)l_out_mx; (void)l_out_sc;
#endif
  ink_pdl_launch_dep();
#else
  (void)l_count; (void)l_do_mx; (void)l_x_bf16; (void)l_fctx_bf16;
  (void)l_out_bf16; (void)l_out_mx; (void)l_out_sc;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dflash_topk_s1(
    int64_t coax_items, int64_t l_nv, int64_t l_has_ref, float l_cap,
    coax_v_f32 l_base, coax_v_f32 l_fold_b,
    coax_v_f32 l_out_m2, coax_v_u32 l_out_i2, coax_v_f32 l_out_ms) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_nv <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t slot = item >> 6, chunk = item & 63;
  int64_t csz = (l_nv + 63) >> 6, lo = chunk * csz, hi = lo + csz;
  if (hi > l_nv) hi = l_nv;
  __shared__ float sm_m[16], sm_smx[8], sm_ss[8];
  __shared__ uint32_t sm_i[16];
  ink_pdl_wait();
  float m1 = -1.0e30f, m2 = -1.0e30f, smx = -1.0e30f, ssum = 0.0f;
  uint32_t i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  int64_t b_off = slot * l_nv;
  for (int64_t j = lo + tid; j < hi; j += 256) {
    float raw = l_base.data[b_off + j] + ((l_has_ref != 0) ? l_fold_b.data[j] : 0.0f);
    if (raw > m1) { m2 = m1; i2 = i1; m1 = raw; i1 = (uint32_t)j; }
    else if (raw > m2) { m2 = raw; i2 = (uint32_t)j; }
    float sc = (l_cap > 0.0f) ? (l_cap * tanhf(raw / l_cap)) : raw;
    float nmx = fmaxf(smx, sc);
    ssum = ((ssum > 0.0f) ? (ssum * expf(smx - nmx)) : 0.0f) + expf(sc - nmx);
    smx = nmx;
  }
  for (int off = 16; off >= 1; off >>= 1) {
    float om1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off), om2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
    uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off), oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
    if (oi1 != 0xFFFFFFFFu && oi1 != i1 && oi1 != i2) {
      if (om1 > m1 || (om1 == m1 && oi1 < i1)) { m2 = m1; i2 = i1; m1 = om1; i1 = oi1; }
      else if (om1 > m2 || (om1 == m2 && oi1 < i2)) { m2 = om1; i2 = oi1; }
    }
    if (oi2 != 0xFFFFFFFFu && oi2 != i1 && oi2 != i2) {
      if (om2 > m1 || (om2 == m1 && oi2 < i1)) { m2 = m1; i2 = i1; m1 = om2; i1 = oi2; }
      else if (om2 > m2 || (om2 == m2 && oi2 < i2)) { m2 = om2; i2 = oi2; }
    }
    float osmx = __shfl_xor_sync(0xFFFFFFFFu, smx, off), oss = __shfl_xor_sync(0xFFFFFFFFu, ssum, off);
    float cmx = fmaxf(smx, osmx);
    ssum = ((ssum > 0.0f) ? (ssum * expf(smx - cmx)) : 0.0f) + ((oss > 0.0f) ? (oss * expf(osmx - cmx)) : 0.0f);
    smx = cmx;
  }
  if (lane == 0) {
    sm_m[warp * 2 + 0] = m1; sm_m[warp * 2 + 1] = m2;
    sm_i[warp * 2 + 0] = i1; sm_i[warp * 2 + 1] = i2;
    sm_smx[warp] = smx; sm_ss[warp] = ssum;
  }
  __syncthreads();
  if (tid < 16) {
    l_out_m2.data[item * 16 + tid] = sm_m[tid];
    l_out_i2.data[item * 16 + tid] = sm_i[tid];
  }
  if (tid == 0) {
    float gmx = -1.0e30f, gss = 0.0f;
    for (int w = 0; w < 8; w++) if (sm_ss[w] > 0.0f) gmx = fmaxf(gmx, sm_smx[w]);
    for (int w = 0; w < 8; w++) if (sm_ss[w] > 0.0f) gss += sm_ss[w] * expf(sm_smx[w] - gmx);
    l_out_ms.data[item * 2 + 0] = gmx;
    l_out_ms.data[item * 2 + 1] = gss;
  }
  ink_pdl_launch_dep();
#else
  (void)l_has_ref; (void)l_cap; (void)l_base; (void)l_fold_b;
  (void)l_out_m2; (void)l_out_i2; (void)l_out_ms;
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void ink_tc_dflash_refiner_chain(
    int64_t coax_items, int64_t l_count, int64_t l_nv, float l_cap,
    coax_v_u32 l_meta, coax_v_f32 l_s1_m2, coax_v_u32 l_s1_i2, coax_v_f32 l_s1_ms,
    coax_v_u16 l_prev_cb_bf16, coax_v_u16 l_rnn_w_step, coax_v_f32 l_rnn_ctx, coax_v_u16 l_rnn_bias,
    coax_v_u16 l_fold_w_bf16, coax_v_u32 l_draft_toks, coax_v_f32 l_draft_probs,
    coax_v_u32 l_tree_toks, coax_v_f32 l_tree_probs) {
  int start_step = (int)(l_count >> 8), n_steps = (int)(l_count & 0xFF);
  int force_no_ref = (int)((l_nv >> 30) & 1);
  l_nv &= 0x3FFFFFFFLL;
  if ((int64_t)blockIdx.x >= coax_items || n_steps <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int tid = (int)threadIdx.x;
  __shared__ float sm_in[512], sm_lat[256], sm_st0[256];
  __shared__ float sm_gm[96], sm_gmx[32], sm_grs[32], sm_gbs[32];
  __shared__ uint32_t sm_gi[96], sm_alt_id, sm_picked;
  __shared__ int sm_has_alt;
  ink_pdl_wait();
  int clamped_cnt = (int)l_meta.data[2], has_ref = force_no_ref ? 0 : (int)l_meta.data[3];
  uint32_t prev_tok = (start_step == 0) ? l_meta.data[4] : l_draft_toks.data[start_step];
  if (tid == 0) {
    if (start_step == 0) l_draft_toks.data[0] = prev_tok;
    sm_has_alt = 0; sm_alt_id = 0u; sm_picked = 0u;
  }
  sm_in[tid] = 0.0f;
  __syncthreads();

  const uint32_t *w_u32 = (const uint32_t *)l_rnn_w_step.data;
  auto run_gru_and_score = [&](int step, uint32_t ptok, int use_st0, int out_tree_slot, int write_main) {
    int abs_step = start_step + step;
    if (has_ref) {
      if (use_st0) sm_in[tid] = sm_st0[tid];
      uint32_t safe_pt = (ptok < (uint32_t)l_nv) ? ptok : 0u;
      sm_in[256 + tid] = ink_df_bf16(l_prev_cb_bf16.data[(int64_t)safe_pt * 256 + tid]);
      __syncthreads();
      float gs = 0.0f, cs = 0.0f, os = 0.0f;
      const uint32_t *wg2 = &w_u32[0 * 256 * 256 + tid];
      const uint32_t *wc2 = &w_u32[1 * 256 * 256 + tid];
      const uint32_t *wo2 = &w_u32[2 * 256 * 256 + tid];
      #pragma unroll 4
      for (int m = 0; m < 256; m++) {
        float x0 = sm_in[2 * m + 0], x1 = sm_in[2 * m + 1];
        uint32_t pg = __ldg(&wg2[m * 256]), pc = __ldg(&wc2[m * 256]), po = __ldg(&wo2[m * 256]);
        gs = __fmaf_rn(ink_df_bf16((uint16_t)(pg >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(pg & 0xFFFFu)), x0, gs));
        cs = __fmaf_rn(ink_df_bf16((uint16_t)(pc >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(pc & 0xFFFFu)), x0, cs));
        os = __fmaf_rn(ink_df_bf16((uint16_t)(po >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(po & 0xFFFFu)), x0, os));
      }
      int64_t cb = (int64_t)step * 768;
      float gv = 1.0f / (1.0f + expf(-(gs + l_rnn_ctx.data[cb + tid] + ink_df_bf16(l_rnn_bias.data[tid]))));
      float cv = tanhf(cs + l_rnn_ctx.data[cb + 256 + tid] + ink_df_bf16(l_rnn_bias.data[256 + tid]));
      float ov = tanhf(os + l_rnn_ctx.data[cb + 512 + tid] + ink_df_bf16(l_rnn_bias.data[512 + tid]));
      float nst = gv * sm_in[tid] + (1.0f - gv) * cv;
      __syncthreads();
      if (!use_st0) { sm_in[tid] = nst; if (step == 0) sm_st0[tid] = nst; }
      sm_lat[tid] = ov;
      __syncthreads();
    }
    if (write_main && abs_step < clamped_cnt) {
      uint32_t ctok = l_meta.data[5 + abs_step];
      if (tid == 0) {
        l_draft_toks.data[abs_step + 1] = ctok; l_draft_probs.data[abs_step] = 1.0f;
        int64_t tb = (int64_t)out_tree_slot * 3;
        l_tree_toks.data[tb] = ctok; l_tree_toks.data[tb + 1] = 0u; l_tree_toks.data[tb + 2] = 0u;
        l_tree_probs.data[tb] = 1.0f; l_tree_probs.data[tb + 1] = 0.0f; l_tree_probs.data[tb + 2] = 0.0f;
      }
      __syncthreads();
      return ctok;
    }
    int grp = tid >> 3, sub = tid & 7;
    float lm1 = -1.0e30f, lm2 = -1.0e30f, lm3 = -1.0e30f;
    uint32_t li1 = 0xFFFFFFFFu, li2 = 0xFFFFFFFFu, li3 = 0xFFFFFFFFu;
    float lmx = -1.0e30f, l_rs = 0.0f, l_bs = 0.0f;
    for (int iter = 0; iter < 32; iter++) {
      int cidx = iter * 32 + grp;
      uint32_t cid = l_s1_i2.data[(int64_t)step * 1024 + cidx];
      float dot = 0.0f;
      if (has_ref && cid < (uint32_t)l_nv) {
        const uint4 *fw4 = (const uint4 *)&l_fold_w_bf16.data[(int64_t)cid * 256];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int b8 = (u * 8 + sub) * 8;
          uint4 pk = __ldg(&fw4[u * 8 + sub]);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.x & 0xFFFFu)), sm_lat[b8 + 0], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.x >> 16)),     sm_lat[b8 + 1], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.y & 0xFFFFu)), sm_lat[b8 + 2], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.y >> 16)),     sm_lat[b8 + 3], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.z & 0xFFFFu)), sm_lat[b8 + 4], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.z >> 16)),     sm_lat[b8 + 5], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.w & 0xFFFFu)), sm_lat[b8 + 6], dot);
          dot = __fmaf_rn(ink_df_bf16((uint16_t)(pk.w >> 16)),     sm_lat[b8 + 7], dot);
        }
      }
      for (int off = 4; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      if (sub == 0 && cid < (uint32_t)l_nv) {
        float b_raw = l_s1_m2.data[(int64_t)step * 1024 + cidx];
        float raw = b_raw + dot;
        float sc = (l_cap > 0.0f) ? (l_cap * tanhf(raw / l_cap)) : raw;
        float bsc = (l_cap > 0.0f) ? (l_cap * tanhf(b_raw / l_cap)) : b_raw;
        if (li1 == 0xFFFFFFFFu || sc > lm1 || (sc == lm1 && cid < li1)) {
          lm3 = lm2; li3 = li2; lm2 = lm1; li2 = li1; lm1 = sc; li1 = cid;
        } else if (cid != li1 && (li2 == 0xFFFFFFFFu || sc > lm2 || (sc == lm2 && cid < li2))) {
          lm3 = lm2; li3 = li2; lm2 = sc; li2 = cid;
        } else if (cid != li1 && cid != li2 && (li3 == 0xFFFFFFFFu || sc > lm3 || (sc == lm3 && cid < li3))) {
          lm3 = sc; li3 = cid;
        }
        float nmx = fmaxf(lmx, fmaxf(sc, bsc));
        float rsc = (l_rs > 0.0f || l_bs > 0.0f) ? expf(lmx - nmx) : 0.0f;
        l_rs = l_rs * rsc + expf(sc - nmx);
        l_bs = l_bs * rsc + expf(bsc - nmx);
        lmx = nmx;
      }
    }
    if (sub == 0) {
      sm_gm[grp * 3 + 0] = lm1; sm_gm[grp * 3 + 1] = lm2; sm_gm[grp * 3 + 2] = lm3;
      sm_gi[grp * 3 + 0] = li1; sm_gi[grp * 3 + 1] = li2; sm_gi[grp * 3 + 2] = li3;
      sm_gmx[grp] = lmx; sm_grs[grp] = l_rs; sm_gbs[grp] = l_bs;
    }
    __syncthreads();
    if (tid == 0) {
      float gm1 = -1.0e30f, gm2 = -1.0e30f, gm3 = -1.0e30f;
      uint32_t gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu, gi3 = 0xFFFFFFFFu;
      for (int r = 0; r < 96; r++) {
        uint32_t id = sm_gi[r];
        if (id == 0xFFFFFFFFu) continue;
        float v = sm_gm[r];
        if (gi1 == 0xFFFFFFFFu || v > gm1 || (v == gm1 && id < gi1)) {
          gm3 = gm2; gi3 = gi2; gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id;
        } else if (id != gi1 && (gi2 == 0xFFFFFFFFu || v > gm2 || (v == gm2 && id < gi2))) {
          gm3 = gm2; gi3 = gi2; gm2 = v; gi2 = id;
        } else if (id != gi1 && id != gi2 && (gi3 == 0xFFFFFFFFu || v > gm3 || (v == gm3 && id < gi3))) {
          gm3 = v; gi3 = id;
        }
      }
      if (gi1 == 0xFFFFFFFFu) gi1 = 0u;
      if (gi2 == 0xFFFFFFFFu) { gi2 = 0u; gm2 = -1.0e30f; }
      if (gi3 == 0xFFFFFFFFu) { gi3 = 0u; gm3 = -1.0e30f; }
      float bg_mx = gm1;
      for (int ch = 0; ch < 64; ch++) {
        int64_t mb = ((int64_t)step * 64 + ch) * 2;
        if (l_s1_ms.data[mb + 1] > 0.0f) bg_mx = fmaxf(bg_mx, l_s1_ms.data[mb]);
      }
      for (int g = 0; g < 32; g++) {
        if (sm_grs[g] > 0.0f || sm_gbs[g] > 0.0f) bg_mx = fmaxf(bg_mx, sm_gmx[g]);
      }
      float base_all = 0.0f;
      for (int ch = 0; ch < 64; ch++) {
        int64_t mb = ((int64_t)step * 64 + ch) * 2;
        if (l_s1_ms.data[mb + 1] > 0.0f) base_all += l_s1_ms.data[mb + 1] * expf(l_s1_ms.data[mb] - bg_mx);
      }
      float bg_s = base_all;
      if (has_ref) {
        float ref_s = 0.0f, b1024_s = 0.0f;
        for (int g = 0; g < 32; g++) {
          if (sm_grs[g] > 0.0f || sm_gbs[g] > 0.0f) {
            float sc_g = expf(sm_gmx[g] - bg_mx);
            ref_s += sm_grs[g] * sc_g;
            b1024_s += sm_gbs[g] * sc_g;
          }
        }
        bg_s = ref_s + fmaxf(base_all - b1024_s, 0.0f);
      }
      float p1 = (bg_s > 0.0f) ? (expf(gm1 - bg_mx) / bg_s) : 0.0f;
      float p2 = (bg_s > 0.0f && gm2 > -1.0e29f) ? (expf(gm2 - bg_mx) / bg_s) : 0.0f;
      float p3 = (bg_s > 0.0f && gm3 > -1.0e29f) ? (expf(gm3 - bg_mx) / bg_s) : 0.0f;
      sm_picked = gi1;
      if (write_main) {
        l_draft_toks.data[abs_step + 1] = gi1; l_draft_probs.data[abs_step] = p1;
        if (abs_step == 0 && has_ref && n_steps >= 2 && p2 >= 0.06f) { sm_has_alt = 1; sm_alt_id = gi2; }
      }
      int64_t tb = (int64_t)out_tree_slot * 3;
      l_tree_toks.data[tb] = gi1; l_tree_toks.data[tb + 1] = gi2; l_tree_toks.data[tb + 2] = gi3;
      l_tree_probs.data[tb] = p1; l_tree_probs.data[tb + 1] = p2; l_tree_probs.data[tb + 2] = p3;
    }
    __syncthreads();
    return sm_picked;
  };

  for (int step = 0; step < n_steps; step++) {
    prev_tok = run_gru_and_score(step, prev_tok, 0, start_step + step, 1);
  }
  if (sm_has_alt) {
    (void)run_gru_and_score(1, sm_alt_id, 1, 15, 0);
  } else if (start_step == 0 && tid == 0) {
    l_tree_probs.data[15 * 3] = 0.0f; l_tree_probs.data[15 * 3 + 1] = 0.0f; l_tree_probs.data[15 * 3 + 2] = 0.0f;
  }
  ink_pdl_launch_dep();
#else
  (void)l_nv; (void)l_cap; (void)l_meta; (void)l_s1_m2; (void)l_s1_i2; (void)l_s1_ms;
  (void)l_prev_cb_bf16; (void)l_rnn_w_step; (void)l_rnn_ctx; (void)l_rnn_bias;
  (void)l_fold_w_bf16; (void)l_draft_toks; (void)l_draft_probs; (void)l_tree_toks; (void)l_tree_probs;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dflash_gru_step(
    int64_t coax_items, int64_t l_step, int64_t l_is_alt, int64_t l_nv,
    coax_v_u32 l_meta, coax_v_u32 l_draft_toks, coax_v_u32 l_tree_toks,
    coax_v_u16 l_prev_cb_bf16, coax_v_u16 l_rnn_w_step, coax_v_f32 l_rnn_ctx, coax_v_u16 l_rnn_bias,
    coax_v_f32 l_st_in, coax_v_f32 l_st_out, coax_v_f32 l_latent) {
  if ((int64_t)blockIdx.x >= coax_items || l_nv <= 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sm_in[512];
  int tid = (int)threadIdx.x;
  ink_pdl_wait();
  uint32_t ptok = (l_is_alt != 0) ? l_tree_toks.data[1]
                : ((l_step == 0) ? l_meta.data[4] : l_draft_toks.data[l_step]);
  uint32_t safe_pt = (ptok < (uint32_t)l_nv) ? ptok : 0u;
  sm_in[tid] = (l_step == 0 && l_is_alt == 0) ? 0.0f : l_st_in.data[tid];
  sm_in[256 + tid] = ink_df_bf16(l_prev_cb_bf16.data[(int64_t)safe_pt * 256 + tid]);
  __syncthreads();
  const uint32_t *w_u32 = (const uint32_t *)l_rnn_w_step.data;
  const uint32_t *wg2 = &w_u32[0 * 256 * 256 + tid];
  const uint32_t *wc2 = &w_u32[1 * 256 * 256 + tid];
  const uint32_t *wo2 = &w_u32[2 * 256 * 256 + tid];
  float gs = 0.0f, cs = 0.0f, os = 0.0f;
  #pragma unroll 4
  for (int m = 0; m < 256; m++) {
    float x0 = sm_in[2 * m + 0], x1 = sm_in[2 * m + 1];
    uint32_t pg = __ldg(&wg2[m * 256]), pc = __ldg(&wc2[m * 256]), po = __ldg(&wo2[m * 256]);
    gs = __fmaf_rn(ink_df_bf16((uint16_t)(pg >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(pg & 0xFFFFu)), x0, gs));
    cs = __fmaf_rn(ink_df_bf16((uint16_t)(pc >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(pc & 0xFFFFu)), x0, cs));
    os = __fmaf_rn(ink_df_bf16((uint16_t)(po >> 16)), x1, __fmaf_rn(ink_df_bf16((uint16_t)(po & 0xFFFFu)), x0, os));
  }
  int64_t cb = l_step * 768;
  float gv = 1.0f / (1.0f + expf(-(gs + l_rnn_ctx.data[cb + tid] + ink_df_bf16(l_rnn_bias.data[tid]))));
  float cv = tanhf(cs + l_rnn_ctx.data[cb + 256 + tid] + ink_df_bf16(l_rnn_bias.data[256 + tid]));
  float ov = tanhf(os + l_rnn_ctx.data[cb + 512 + tid] + ink_df_bf16(l_rnn_bias.data[512 + tid]));
  if (l_is_alt == 0) l_st_out.data[tid] = gv * sm_in[tid] + (1.0f - gv) * cv;
  l_latent.data[tid] = ov;
  ink_pdl_launch_dep();
#else
  (void)l_step; (void)l_is_alt; (void)l_meta; (void)l_draft_toks; (void)l_tree_toks;
  (void)l_prev_cb_bf16; (void)l_rnn_w_step; (void)l_rnn_ctx; (void)l_rnn_bias;
  (void)l_st_in; (void)l_st_out; (void)l_latent;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void ink_tc_dflash_logits_s2(
    int64_t coax_items, int64_t l_n_chunks, int64_t l_draft_step, int64_t l_tree_slot,
    coax_v_u32 l_meta, coax_v_f32 l_in_m3, coax_v_u32 l_in_i3, coax_v_f32 l_in_s,
    coax_v_u32 l_draft_toks, coax_v_f32 l_draft_probs,
    coax_v_u32 l_tree_toks, coax_v_f32 l_tree_probs) {
  if ((int64_t)blockIdx.x >= coax_items) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ink_pdl_wait();
  int clamped_cnt = (int)l_meta.data[2];
  if (l_draft_step >= 0 && l_draft_step < (int64_t)clamped_cnt) {
    if (threadIdx.x == 0) {
      uint32_t ctok = l_meta.data[5 + l_draft_step];
      if (l_draft_step == 0) l_draft_toks.data[0] = l_meta.data[4];
      l_draft_toks.data[l_draft_step + 1] = ctok;
      l_draft_probs.data[l_draft_step] = 1.0f;
      if (l_tree_slot >= 0) {
        int64_t tb = l_tree_slot * 3;
        l_tree_toks.data[tb + 0] = ctok; l_tree_toks.data[tb + 1] = 0u; l_tree_toks.data[tb + 2] = 0u;
        l_tree_probs.data[tb + 0] = 1.0f; l_tree_probs.data[tb + 1] = 0.0f; l_tree_probs.data[tb + 2] = 0.0f;
      }
      if (l_draft_step == 0) {
        l_tree_probs.data[45] = 0.0f; l_tree_probs.data[46] = 0.0f; l_tree_probs.data[47] = 0.0f;
      }
    }
    ink_pdl_launch_dep();
    return;
  }
  __shared__ float sm_m[8 * 3];
  __shared__ uint32_t sm_i[8 * 3];
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
  uint32_t i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;
  auto ins = [&](float v, uint32_t id) {
    if (id == 0xFFFFFFFFu || id == i1 || id == i2 || id == i3) return;
    if (v > m1 || (v == m1 && id < i1)) { m3 = m2; i3 = i2; m2 = m1; i2 = i1; m1 = v; i1 = id; }
    else if (v > m2 || (v == m2 && id < i2)) { m3 = m2; i3 = i2; m2 = v; i2 = id; }
    else if (v > m3 || (v == m3 && id < i3)) { m3 = v; i3 = id; }
  };
  for (int c = tid; c < (int)l_n_chunks; c += 256) {
    ins(l_in_m3.data[c * 3 + 0], l_in_i3.data[c * 3 + 0]);
    ins(l_in_m3.data[c * 3 + 1], l_in_i3.data[c * 3 + 1]);
    ins(l_in_m3.data[c * 3 + 2], l_in_i3.data[c * 3 + 2]);
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float om1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off); uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
    float om2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off); uint32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
    float om3 = __shfl_xor_sync(0xFFFFFFFFu, m3, off); uint32_t oi3 = __shfl_xor_sync(0xFFFFFFFFu, i3, off);
    ins(om1, oi1); ins(om2, oi2); ins(om3, oi3);
  }
  if (lane == 0) {
    sm_m[warp * 3 + 0] = m1; sm_m[warp * 3 + 1] = m2; sm_m[warp * 3 + 2] = m3;
    sm_i[warp * 3 + 0] = i1; sm_i[warp * 3 + 1] = i2; sm_i[warp * 3 + 2] = i3;
  }
  __syncthreads();
  if (tid == 0) {
    float gm1 = -1.0e30f, gm2 = -1.0e30f, gm3 = -1.0e30f;
    uint32_t gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu, gi3 = 0xFFFFFFFFu;
    for (int w = 0; w < 8; w++) {
      for (int r = 0; r < 3; r++) {
        float v = sm_m[w * 3 + r]; uint32_t id = sm_i[w * 3 + r];
        if (id == 0xFFFFFFFFu || id == gi1 || id == gi2 || id == gi3) continue;
        if (v > gm1 || (v == gm1 && id < gi1)) { gm3 = gm2; gi3 = gi2; gm2 = gm1; gi2 = gi1; gm1 = v; gi1 = id; }
        else if (v > gm2 || (v == gm2 && id < gi2)) { gm3 = gm2; gi3 = gi2; gm2 = v; gi2 = id; }
        else if (v > gm3 || (v == gm3 && id < gi3)) { gm3 = v; gi3 = id; }
      }
    }
    if (gi1 == 0xFFFFFFFFu) gi1 = 0u;
    float gs = 0.0f;
    for (int c = 0; c < (int)l_n_chunks; c++) {
      float sc = l_in_s.data[c];
      if (sc > 0.0f) gs += sc * expf(l_in_m3.data[c * 3 + 0] - gm1);
    }
    float p1 = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    float p2 = (gs > 0.0f && gi2 != 0xFFFFFFFFu) ? (expf(gm2 - gm1) / gs) : 0.0f;
    float p3 = (gs > 0.0f && gi3 != 0xFFFFFFFFu) ? (expf(gm3 - gm1) / gs) : 0.0f;
    if (l_draft_step == 0) {
      l_draft_toks.data[0] = l_meta.data[4];
      l_tree_probs.data[45] = 0.0f; l_tree_probs.data[46] = 0.0f; l_tree_probs.data[47] = 0.0f;
    }
    if (l_draft_step >= 0) {
      l_draft_toks.data[l_draft_step + 1] = gi1;
      l_draft_probs.data[l_draft_step]    = p1;
    }
    if (l_tree_slot >= 0) {
      int64_t tb = l_tree_slot * 3;
      l_tree_toks.data[tb + 0]  = gi1;
      l_tree_toks.data[tb + 1]  = (gi2 != 0xFFFFFFFFu) ? gi2 : 0u;
      l_tree_toks.data[tb + 2]  = (gi3 != 0xFFFFFFFFu) ? gi3 : 0u;
      l_tree_probs.data[tb + 0] = p1;
      l_tree_probs.data[tb + 1] = p2;
      l_tree_probs.data[tb + 2] = p3;
    }
  }
  ink_pdl_launch_dep();
#else
  (void)l_n_chunks; (void)l_draft_step; (void)l_tree_slot; (void)l_meta; (void)l_in_m3; (void)l_in_i3; (void)l_in_s;
  (void)l_draft_toks; (void)l_draft_probs; (void)l_tree_toks; (void)l_tree_probs;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void ink_tc120_bf16_to_mxfp8_swz16(
    int64_t coax_items, int64_t l_src_rows, int64_t l_dst_row_off, int64_t l_cols,
    coax_v_u16 l_src_bf16, coax_v_u32 l_dst_mx, coax_v_u32 l_dst_sc) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_src_rows <= 0 || (l_src_rows & 15) != 0 || (l_dst_row_off & 15) != 0 || (l_cols & 127) != 0) return;
#if INK_SM120A_ENABLED
  int tid = (int)threadIdx.x, sid = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  int64_t n_k128 = l_cols >> 7;
  int64_t src_r16 = item / n_k128, kb = item % n_k128;
  int64_t dst_r16 = (l_dst_row_off >> 4) + src_r16;
  __shared__ uint32_t sm_mx[16 * 32], sm_sc[16 * 4];
  for (int r = 0; r < 16; r++) {
    int64_t sr = src_r16 * 16 + r;
    float yv = (sr < l_src_rows) ? ink_df_bf16(l_src_bf16.data[sr * l_cols + kb * 128 + tid]) : 0.0f;
    if ((__float_as_uint(yv) & 0x7F800000u) == 0x7F800000u) yv = 0.0f;
    float amax = fabsf(yv);
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    uint32_t sb = ink_sm120_f32_to_ue8m0(amax);
    float sc = ink_sm120_ue8m0_to_f32(sb);
    float vs = (sc > 0.0f) ? (yv / sc) : 0.0f;
    float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    uint32_t e2 = (uint32_t)ink_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
    uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
    if ((lane & 3) == 0) sm_mx[r * 32 + (tid >> 2)] = e4;
    if (lane == 0) sm_sc[r * 4 + sid] = sb;
  }
  __syncthreads();
  int wo = sid * 8;
  uint32_t a0 = sm_mx[g * 32 + wo + lt],       a1 = sm_mx[(g + 8) * 32 + wo + lt];
  uint32_t a2 = sm_mx[g * 32 + wo + 4 + lt],   a3 = sm_mx[(g + 8) * 32 + wo + 4 + lt];
  uint4 *dst4 = (uint4 *)l_dst_mx.data;
  dst4[((dst_r16 * n_k128 + kb) * 4 + sid) * 32 + lane] = make_uint4(a0, a1, a2, a3);
  if (sid == 0 && lane < 16) {
    l_dst_sc.data[(dst_r16 * n_k128 + kb) * 16 + lane] =
        sm_sc[lane * 4 + 0] | (sm_sc[lane * 4 + 1] << 8) | (sm_sc[lane * 4 + 2] << 16) | (sm_sc[lane * 4 + 3] << 24);
  }
#else
  (void)l_src_bf16; (void)l_dst_mx; (void)l_dst_sc;
#endif
}

extern "C" __global__ __launch_bounds__(256, 4) void ink_tc_f32t_to_bf16_row(
    int64_t coax_items, int64_t l_vc, int64_t l_row0,
    coax_v_f32 l_src_t, coax_v_u16 l_dst_bf16) {
  int64_t idx = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
  if ((int64_t)blockIdx.x >= coax_items || l_vc <= 0 || idx >= l_vc * 256) return;
  int64_t r = idx >> 8, c = idx & 255;
  l_dst_bf16.data[(l_row0 + r) * 256 + c] = ink_df_bf16_rne(l_src_t.data[c * l_vc + r]);
}
"""
out.append(ink_sm120_extra)
with open(dst_path, "w", encoding="utf-8") as f:
    f.writelines(out)
PY

  local supported_list=""
  supported_list="$("$nvcc_bin" --list-gpu-arch 2>/dev/null || true)"
  local requested="${PTX_ARCHES:-75 80 86 89 90 100 103 120}"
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
  local bundle_args=()
  for sm in "${arches[@]}"; do
    local ptx_file="$out/obj/inkling-kernels-sm${sm}.ptx"
    local arch_flag="compute_${sm}"
    if [ "$sm" = "90" ] || [ "$sm" = "100" ] || [ "$sm" = "103" ] || [ "$sm" = "120" ]; then
      local pa="$out/obj/ink-probe-${sm}a.cu"
      printf '__global__ void ink_p%s(void) {}\n' "$sm" > "$pa"
      if "$nvcc_bin" "${nvcc_flags[@]}" -arch="compute_${sm}a" "$pa" -o "$out/obj/ink-probe-${sm}a.ptx" >/dev/null 2>&1; then
        arch_flag="compute_${sm}a"
      fi
      rm -f "$pa" "$out/obj/ink-probe-${sm}a.ptx"
    fi
    "$nvcc_bin" "${nvcc_flags[@]}" -Xptxas -v -arch="${arch_flag}" "$nvcc_src" -o "$ptx_file" > "$out/obj/inkling-ptxas-sm${sm}.log" 2>&1 &
    pids+=($!)
    bundle_args+=("ptx:${sm}:${ptx_file}")
  done
  local failed=0
  for p in "${pids[@]}"; do
    if ! wait "$p"; then failed=1; fi
  done
  if [ "$failed" -ne 0 ]; then
    echo "inkling-cuda-build.sh: nvcc --ptx compilation failed" >&2
    exit 1
  fi

  # Assemble native ELF SASS CUBIN slices for zero driver PTX JIT (CUDA_DISABLE_PTX_JIT=1)
  # and verify kernel-spill-policy v1 on sm_90a / sm_120a.
  local ptxas_bin="${nvcc_root}/bin/ptxas"
  if [ ! -x "$ptxas_bin" ] && command -v ptxas >/dev/null 2>&1; then
    ptxas_bin="$(command -v ptxas)"
  fi
  if [ -x "$ptxas_bin" ]; then
    local req_cubin="${CUBIN_ARCHES:-75 80 86 89 90 100 103 120}"
    local cubin_pids=()
    local cubin_sms=()
    for csm in $req_cubin; do
      local ptx_f="$out/obj/inkling-kernels-sm${csm}.ptx"
      if [ -f "$ptx_f" ]; then
        local gpu_arch="sm_${csm}"
        if grep -q "\.target sm_${csm}a" "$ptx_f" 2>/dev/null; then
          gpu_arch="sm_${csm}a"
        fi
        local ptxas_log="$out/obj/inkling-ptxas-sm${csm}.log"
        local cubin_f="$out/obj/inkling-kernels-sm${csm}.cubin"
        "$ptxas_bin" -v --gpu-name="$gpu_arch" "$ptx_f" -o "$cubin_f" > "$ptxas_log" 2>&1 &
        cubin_pids+=($!)
        cubin_sms+=("$csm")
      fi
    done
    local cfailed=0
    for cp in "${cubin_pids[@]}"; do
      if ! wait "$cp"; then cfailed=1; fi
    done
    if [ "$cfailed" -ne 0 ]; then
      echo "inkling-cuda-build.sh: ptxas native CUBIN assembly failed" >&2
      exit 1
    fi
    for csm in "${cubin_sms[@]}"; do
      local cubin_f="$out/obj/inkling-kernels-sm${csm}.cubin"
      if [ -s "$cubin_f" ]; then
        bundle_args+=("cubin:${csm}:${cubin_f}")
      fi
    done
    for check_sm in 90 120; do
      local ptx_f="$out/obj/inkling-kernels-sm${check_sm}.ptx"
      local ptxas_log="$out/obj/inkling-ptxas-sm${check_sm}.log"
      if [ -f "$ptx_f" ] && [ -s "$ptxas_log" ]; then
        local gpu_arch="sm_${check_sm}"
        if grep -q "\.target sm_${check_sm}a" "$ptx_f" 2>/dev/null; then
          gpu_arch="sm_${check_sm}a"
        fi
        python3 - "$gpu_arch" "$ptxas_log" "$repo/psionic/lib/kernel-spill-policy.coax" << 'PY'
import re, sys
arch, log_path, policy_path = sys.argv[1], sys.argv[2], sys.argv[3]
waivers = {m.group(1): int(m.group(2)) for m in re.finditer(r'allow_spill\("([^"]+)",\s*(\d+),\s*"([^"]+)"\)', open(policy_path, "r", encoding="utf-8").read()) if m.group(3).strip()}
with open(log_path, "r", encoding="utf-8") as f:
    txt = f.read()
cur_fn = None
regs, st, ss, sl = 0, 0, 0, 0
bad = []
n_kernels = 0
def flush():
    if cur_fn is None:
        return
    eff = max(ss, sl, st)
    wmax = waivers.get(cur_fn, 0)
    if ss != 0 or sl != 0 or (eff > 0 and eff > wmax):
        bad.append(f"(kernel={cur_fn}, regs={regs}, spill_stores={ss}, spill_loads={sl}, stack_frame={st})")
for ln in txt.splitlines():
    m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
    if m_fn:
        flush()
        cur_fn = m_fn.group(1)
        regs, st, ss, sl = 0, 0, 0, 0
        n_kernels += 1
    elif cur_fn is not None:
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
        if m_sp:
            st += int(m_sp.group(1)); ss += int(m_sp.group(2)); sl += int(m_sp.group(3))
        m_rg = re.search(r"Used\s+(\d+)\s+registers", ln)
        if m_rg:
            regs = int(m_rg.group(1))
flush()
if n_kernels == 0:
    raise SystemExit(f"ptxas ({arch}) produced 0 kernel entries in {log_path}")
if bad:
    raise SystemExit(f"zero-spill gate failed on {arch}:\n  " + "\n  ".join(bad))
print(f"ptxas {arch}: verified {n_kernels} kernels against kernel-spill-policy v1 (0 unwaived stack/spills)")
PY
      fi
    done
  fi

  # Pack little-endian PSPTX1 v1 multi-arch bundle (see psionic/platform/cuda-host.h).
  python3 - "$bundle_out" "${bundle_args[@]}" << 'PY'
import hashlib, os, struct, sys

out_path = sys.argv[1]
items = []
for spec in sys.argv[2:]:
    kind, sm_str, img_path = spec.split(":", 2)
    sm = int(sm_str)
    flags = 1 if kind == "cubin" else 0
    with open(img_path, "rb") as f:
        data = f.read()
    if flags == 0:
        data = data.rstrip(b"\x00")
    if not data:
        raise SystemExit(f"empty {kind} image for sm_{sm}: {img_path}")
    items.append((flags, sm, data, hashlib.sha256(data).digest()))
items.sort(key=lambda x: (x[1], -x[0]))

header_size = 16
entry_size = 56
offset = header_size + len(items) * entry_size
offset = (offset + 7) & ~7

table = bytearray()
payloads = bytearray()
cur = offset
for flags, sm, data, digest in items:
    pad = ((cur + 7) & ~7) - cur
    if pad:
        payloads.extend(b"\x00" * pad)
        cur += pad
    table.extend(struct.pack("<IIQQ32s", sm, flags, cur, len(data), digest))
    payloads.extend(data)
    if flags == 0:
        payloads.append(0)  # mandatory NUL terminator for cuModuleLoadDataEx()
        cur += len(data) + 1
    else:
        cur += len(data)

head_pad = offset - (header_size + len(table))
tmp_path = out_path + f".tmp.{os.getpid()}"
with open(tmp_path, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
os.replace(tmp_path, out_path)

arch_summary = ", ".join(f"{'cubin' if fl == 1 else 'ptx'}:sm_{sm}({len(d) // 1024}KB)" for fl, sm, d, _ in items)
total_bytes = os.path.getsize(out_path)
print(f"packed {out_path} ({total_bytes} bytes, {len(items)} slices: {arch_summary})")
PY
}

if [ "$ptx_bundle" = "only" ]; then
  build_ptx_bundle "$out/inkling-kernels-cuda.cu" "$out/inkling-kernels-cuda.ptxb"
  echo "built $out/inkling-kernels-cuda.ptxb and $out/inkling-kernels-cuda.cu"
  exit 0
fi

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/obj/json-schema.c" && -s "$out/obj/json-schema.h" && -s "$out/obj/batch-coax.c" && -s "$out/obj/batch-coax.h" && -s "$out/obj/serve-boundary.c" && -s "$out/obj/serve-boundary.h" ]] || {
    echo "inkling-cuda-build.sh: COAX=skip requires pre-emitted $out/obj/{json-schema,batch-coax,serve-boundary}.{c,h}" >&2
    exit 1
  }
else
  ink_bundle="$out/obj/inkling-coax-bundle.coax"
  cat > "$ink_bundle" <<EOF
#load "$repo/psionic/lib/inkling/json-schema.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/inkling-loop.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
#load "$repo/psionic/lib/roofline-ceiling.coax";
EOF
  psionic_coax_emit "$out/inkling-coax-bundle.notes.jsonl" "$coax" c "$ink_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/json-schema.h" > "$out/obj/json-schema.c"
  psionic_coax_emit "$out/batch-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c"
  ink_exe=""
  if [ "$target" = windows ]; then ink_exe=".exe"; fi
  psionic_coax_sandbox "$out" "psionic-inkling-serve$ink_exe" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/inkling/json-schema.coax" \
    "$repo/psionic/lib/tensor-manifest-pq.coax" \
    "$repo/psionic/lib/inkling-loop.coax" \
    "$repo/psionic/lib/qwen4/ngram-ast-draft.coax" \
    "$repo/psionic/lib/qwen4/tool-parse.coax" \
    "$repo/psionic/lib/roofline-ceiling.coax" \
    "$repo/psionic/lib/kernel-spill-policy.coax" \
    "$repo/psionic/lib/batch-coax.coax"
  psionic_copy_trust_receipt "$out/psionic-inkling-serve$ink_exe.trust.json" "$out/psionic-inkling-cli$ink_exe.trust.json"
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "emitted $out/inkling-kernels-cuda.cu and $out/obj/{json-schema,batch-coax}.{c,h}"
  exit 0
fi

cflags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -DPSIONIC_TM_HAS_PQ=1 -DPSIONIC_HAS_ROOFLINE_COAX=1 -I"$here" -I"$out/obj")
compat_objs=()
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
  cflags+=(-D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE)
  libs=(-ldl -lpthread -lm)
  if [[ "$(uname -s)" == "Linux" ]]; then
    "$cc" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
    compat_objs+=("$out/obj/linux-glibc-compat.o")
    libs+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
fi

"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/json-schema.c" -o "$out/obj/json-schema.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o"
"$cc" "${cflags[@]}" -c "$here/batch-scheduler.c" -o "$out/obj/batch-scheduler.o"
"$cc" "${cflags[@]}" -c "$here/psionic-prefix-pool.c" -o "$out/obj/psionic-prefix-pool.o"
"$cc" "${cflags[@]}" -c "$here/psionic-http-serve.c" -o "$out/obj/psionic-http-serve.o"
"$cc" "${cflags[@]}" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o"
for unit in cuda-host inkling-gguf inkling-safetensors psionic-image-io inkling-vision inkling-vision-serve psionic-sgmv-lora l3-cache inkling-cuda inkling-cli; do
  "$cc" "${cflags[@]}" -c "$here/$unit.c" -o "$out/obj/$unit.o"
done
ink_sb_flags=()
if [ "$target" != windows ]; then
  ink_sb_flags=(-I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-inkling-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1)
fi
"$cc" "${cflags[@]}" ${ink_sb_flags[@]+"${ink_sb_flags[@]}"} -DINKLING_HAS_BATCH_SCHEDULER=1 -c "$here/inkling-serve.c" -o "$out/obj/inkling-serve.o"

"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-image-io.o" "$out/obj/inkling-vision.o" "$out/obj/inkling-vision-serve.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/batch-coax.o" "$out/obj/serve-boundary.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/parent-watch.o" "$out/obj/l3-cache.o" "$out/obj/inkling-serve.o" "${compat_objs[@]}" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-serve$exe"
"$cc" "$out/obj/cuda-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/inkling-cuda.o" "$out/obj/json-schema.o" "$out/obj/l3-cache.o" "$out/obj/inkling-cli.o" "${compat_objs[@]}" \
  ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-inkling-cli$exe"

if [ "$ptx_bundle" != "0" ]; then
  build_ptx_bundle "$out/inkling-kernels-cuda.cu" "$out/inkling-kernels-cuda.ptxb"
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, $out/inkling-kernels-cuda.ptxb, and $out/inkling-kernels-cuda.cu"
else
  echo "built $out/psionic-inkling-serve$exe, $out/psionic-inkling-cli$exe, and $out/inkling-kernels-cuda.cu"
fi
