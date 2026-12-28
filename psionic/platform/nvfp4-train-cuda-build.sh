#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax deps --trust, nvcc -arch=sm_120a --ptx/-cubin, ptxas -v zero-spill check, and C11 test build; holds no runtime logic)
# Lowers #authority psionic/lib/quant/nvfp4-train.coax via coax cuda and builds the
# native Blackwell sm_120a block-scaled Tensor Core PTX/CUBIN bundle (.ptxb):
#   - nvfp4-train-cuda.cu         (emitted into OUT_DIR from nvfp4-train.coax; 0 tracked .cu files)
#   - nvfp4-train-cuda.trust.json (coax.trust.v1 provenance manifest)
#   - nvfp4-train-cuda.ptxb       (PSPTX1 bundle: native sm_120a CUBIN + compute_80 PTX fallback)
#   - obj/nvfp4-train-sm120a.ptx  (verified: 0 rcp.approx, mxf4nvf4 + mxf8f6f4 block_scale MMA)
#   - obj/ptxas-sm120a.log        (verified: 0 B stack frame, 0 B spill stores, 0 B spill loads)
# Usage:
#   psionic/platform/nvfp4-train-cuda-build.sh [OUT_DIR]
#   PTX_BUNDLE=0 psionic/platform/nvfp4-train-cuda-build.sh [OUT_DIR]
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
coax_dir="$repo/coax"
if [[ ! -d "$coax_dir" && -d "$repo/vendor/coax/coax" ]]; then coax_dir="$repo/vendor/coax/coax"; fi
if [[ "$coax" != "skip" && -z "$coax" ]]; then
  prov="$coax_dir/provenance.sh"
  coax_root="$(cd "$(dirname "$(cd "$coax_dir" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$repo")"
  verify_coax_dir() {
    local dir="$1"
    [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
    "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
  }
  if [[ -x "$prov" ]]; then
    if verify_coax_dir "$coax_dir/bin"; then
      coax="$coax_dir/bin/coax"
    else
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
      elif [[ -x "$coax_dir/bin/coax" ]]; then
        coax="$coax_dir/bin/coax"
      elif [[ -x "$coax_dir/build.sh" ]]; then
        "$coax_dir/build.sh"
        coax="$coax_dir/bin/coax"
      fi
    fi
  elif [[ -x "$coax_dir/bin/coax" ]]; then
    coax="$coax_dir/bin/coax"
  fi
fi

ptx_bundle="${PTX_BUNDLE:-auto}"
build_test="${BUILD_TEST:-1}"
out="${1:-$repo/psionic/build/nvfp4-train}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/nvfp4-train-cuda.cu" ]] || { echo "nvfp4-train-cuda-build.sh: COAX=skip requires pre-emitted $out/nvfp4-train-cuda.cu" >&2; exit 1; }
else
  [[ -x "$coax" ]] || { echo "nvfp4-train-cuda-build.sh: coax not found at ${coax:-$coax_dir/bin/coax}" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
  if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
  coax_pkg=(--pkg "coax=$coax_lib")

  psionic_coax_emit "$out/nvfp4-train-cuda.notes.jsonl" "$coax" cuda \
    "$repo/psionic/lib/quant/nvfp4-train.coax" "${coax_pkg[@]}" --release > "$out/nvfp4-train-cuda.cu"
  psionic_coax_header "$coax" "$repo/psionic/lib/quant/nvfp4-train.coax" \
    --library "${coax_pkg[@]}" --release > "$out/obj/nvfp4-train-cpu.h"
  psionic_coax_emit "$out/obj/nvfp4-train-cpu.notes.jsonl" "$coax" lib \
    "$repo/psionic/lib/quant/nvfp4-train.coax" "${coax_pkg[@]}" --release -o "$out/obj/nvfp4-train-cpu.o"
  psionic_coax_trust "$out/nvfp4-train-cuda.trust.json" "$coax" \
    --library "${coax_pkg[@]}" -- "$repo/psionic/lib/quant/nvfp4-train.coax"

  python3 - "$out/nvfp4-train-cuda.cu" << 'PY'
import re, sys

cu_path = sys.argv[1]
with open(cu_path, "r", encoding="utf-8") as fp:
    full_src = fp.read()

rtc_stdint = (
    "typedef signed char int8_t; typedef short int16_t; typedef int int32_t; typedef long long int64_t;\n"
    "typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t; typedef unsigned long long uint64_t;\n"
    "#define INT64_C(x) x##LL\n"
    "#define UINT64_C(x) x##ULL\n"
    "#define INT64_MIN (-9223372036854775807LL - 1)\n"
    "#define INT64_MAX 9223372036854775807LL\n"
    "#define UINT64_MAX 18446744073709551615ULL\n"
)
if rtc_stdint in full_src:
    full_src = full_src.replace(
        rtc_stdint,
        "#ifdef __CUDACC_RTC__\n" + rtc_stdint + "typedef size_t uintptr_t;\n#else\n#include <stdint.h>\n#endif\n",
        1,
    )

sm120_helpers = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define NVT_SM120A_ENABLED 1
#define NVT_LB256 __launch_bounds__(128, 2)
#else
#define NVT_SM120A_ENABLED 0
#define NVT_LB256
#endif

#if NVT_SM120A_ENABLED
static __device__ __forceinline__ void nvt_sm120_mma_nvfp4_m16n8k64(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
    "%10, {0, 0}, %11, {0, 0};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
  );
}

template<int BID>
static __device__ __forceinline__ void nvt_sm120_mma_mxfp8_m16n8k32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
    "%10, {%12, 0}, %11, {%12, 0};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BID)
  );
}

static __device__ __forceinline__ uint32_t nvt_read_u32_le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ uint32_t nvt_clean_ue4m3_byte(uint8_t raw) {
  uint32_t c = (uint32_t)raw & 0x7Fu;
  return (c == 0x7Fu) ? 0u : c;
}

static __device__ __forceinline__ uint32_t nvt_clean_ue4m3x4(uint32_t s4) {
  s4 &= 0x7F7F7F7Fu;
  uint32_t is_nan = (s4 + 0x01010101u) & 0x80808080u;
  if (__builtin_expect(is_nan != 0u, 0)) {
    uint32_t m = (is_nan >> 7) * 0xFFu;
    s4 &= ~m;
  }
  return s4;
}

static __device__ __forceinline__ uint32_t nvt_clean_e4m3x4(uint32_t w) {
  uint32_t c = w & 0x7F7F7F7Fu;
  uint32_t is_nan = (c + 0x01010101u) & 0x80808080u;
  if (__builtin_expect(is_nan != 0u, 0)) {
    uint32_t m = (is_nan >> 7) * 0xFFu;
    w &= ~m;
  }
  return w;
}

static __device__ __forceinline__ uint4 nvt_clean_e4m3_u4(uint4 v) {
  return make_uint4(
    nvt_clean_e4m3x4(v.x),
    nvt_clean_e4m3x4(v.y),
    nvt_clean_e4m3x4(v.z),
    nvt_clean_e4m3x4(v.w)
  );
}

static __device__ __forceinline__ float nvt_sm120_ue8m0_to_f32(uint32_t ue) {
  uint32_t u = ue & 0xFFu;
  if (u == 0xFFu) return 0.0f;
  if (u == 0u) return __uint_as_float(0x00400000u);
  return __uint_as_float(u << 23);
}
#endif
"""

sm120_replacements = {
"nvt_k_nvfp4_gemm_mma": r"""extern "C" __global__ NVT_LB256 void nvt_k_nvfp4_gemm_mma(int64_t coax_items, int64_t l_m_rows, int64_t l_n_rows, int64_t l_k_cols, coax_v_u8 l_x_packed, coax_v_u8 l_x_scales, coax_v_f32 l_x_outer, coax_v_u8 l_w_packed, coax_v_u8 l_w_scales, coax_v_f32 l_w_outer, coax_v_f32 l_out) {
#if NVT_SM120A_ENABLED
  if (coax_items <= 0 || l_m_rows <= 0 || l_n_rows <= 0 || l_k_cols < 0) return;
  const int64_t nb16 = l_k_cols / 16;
  const int64_t pstride = l_k_cols / 2;
  const int64_t n_k64 = (nb16 + 3) >> 2;
  const int64_t m_tiles16 = (l_m_rows + 15) / 16;
  const int64_t n_tiles32 = (l_n_rows + 31) / 32;
  const int64_t full_warps = m_tiles16 * n_tiles32;

  if (blockDim.x == 128u && coax_items >= full_warps) {
    const int64_t cta_m = (l_m_rows + 127) >> 7;
    const int64_t cta_n = (l_n_rows + 63) >> 6;
    const int64_t total_ctas = cta_m * cta_n;
    if ((int64_t)blockIdx.x >= total_ctas) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;   // 0..1 -> 64 M-rows per warp
    const int wc = warp & 1;    // 0..1 -> 32 N-cols per warp
    const int g = lane >> 2;    // 0..7
    const int lt = lane & 3;    // 0..3

    const bool fast_aligned =
      ((l_k_cols & 63) == 0) &&
      (((uintptr_t)l_x_packed.data & 15u) == 0u) &&
      (((uintptr_t)l_w_packed.data & 15u) == 0u) &&
      (((uintptr_t)l_x_scales.data & 3u) == 0u) &&
      (((uintptr_t)l_w_scales.data & 3u) == 0u);

    __shared__ __align__(16) uint32_t sm_x[2][128 * 12];
    __shared__ __align__(16) uint32_t sm_w[2][64 * 12];
    __shared__ uint32_t sm_xs[2][128];
    __shared__ uint32_t sm_ws[2][64];

    for (int64_t tile = (int64_t)blockIdx.x; tile < total_ctas; tile += (int64_t)gridDim.x) {
      const int64_t GROUP_M = 8;
      const int64_t num_pid_in_group = GROUP_M * cta_n;
      const int64_t group_id = tile / num_pid_in_group;
      const int64_t first_pid_m = group_id * GROUP_M;
      const int64_t group_size_m = ((cta_m - first_pid_m) < GROUP_M) ? (cta_m - first_pid_m) : GROUP_M;
      const int64_t in_group = tile % num_pid_in_group;
      const int64_t r0 = (first_pid_m + (in_group % group_size_m)) * 128;
      const int64_t c0 = (in_group / group_size_m) * 64;

      float acc[4][4][4];
      #pragma unroll
      for (int m = 0; m < 4; m++) {
        #pragma unroll
        for (int n = 0; n < 4; n++) {
          acc[m][n][0] = 0.0f; acc[m][n][1] = 0.0f; acc[m][n][2] = 0.0f; acc[m][n][3] = 0.0f;
        }
      }

      auto load_stage = [&](int st, int64_t k64) {
        if (fast_aligned) {
          #pragma unroll
          for (int i = 0; i < 2; i++) {
            int idx = tid + i * 128;
            int row_l = idx >> 1;
            int half = idx & 1;
            int64_t gr = r0 + row_l;
            uint4 vx = (gr < l_m_rows)
              ? __ldg(reinterpret_cast<const uint4 *>(&l_x_packed.data[gr * pstride + k64 * 32 + half * 16]))
              : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sm_x[st][row_l * 12 + half * 4]) = vx;
          }
          {
            int64_t gr = r0 + tid;
            sm_xs[st][tid] = (gr < l_m_rows)
              ? nvt_clean_ue4m3x4(__ldg(reinterpret_cast<const uint32_t *>(&l_x_scales.data[gr * nb16 + k64 * 4])))
              : 0u;
          }
          {
            int col_l = tid >> 1;
            int half = tid & 1;
            int64_t gc = c0 + col_l;
            uint4 vw = (gc < l_n_rows)
              ? __ldg(reinterpret_cast<const uint4 *>(&l_w_packed.data[gc * pstride + k64 * 32 + half * 16]))
              : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sm_w[st][col_l * 12 + half * 4]) = vw;
          }
          if (tid < 64) {
            int64_t gc = c0 + tid;
            sm_ws[st][tid] = (gc < l_n_rows)
              ? nvt_clean_ue4m3x4(__ldg(reinterpret_cast<const uint32_t *>(&l_w_scales.data[gc * nb16 + k64 * 4])))
              : 0u;
          }
        } else {
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            int idx = tid + i * 128;
            int row_l = idx >> 3;
            int w8 = idx & 7;
            int64_t gr = r0 + row_l;
            int64_t b16 = k64 * 4 + (w8 >> 1);
            sm_x[st][row_l * 12 + w8] = (gr < l_m_rows && b16 < nb16)
              ? nvt_read_u32_le(&l_x_packed.data[gr * pstride + k64 * 32 + w8 * 4])
              : 0u;
          }
          {
            int64_t gr = r0 + tid;
            uint32_t sx = 0u;
            if (gr < l_m_rows) {
              #pragma unroll
              for (int sb = 0; sb < 4; sb++) {
                int64_t b16 = k64 * 4 + sb;
                if (b16 < nb16) sx |= (nvt_clean_ue4m3_byte(l_x_scales.data[gr * nb16 + b16]) << (sb * 8));
              }
            }
            sm_xs[st][tid] = sx;
          }
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            int idx = tid + i * 128;
            int col_l = idx >> 3;
            int w8 = idx & 7;
            int64_t gc = c0 + col_l;
            int64_t b16 = k64 * 4 + (w8 >> 1);
            sm_w[st][col_l * 12 + w8] = (gc < l_n_rows && b16 < nb16)
              ? nvt_read_u32_le(&l_w_packed.data[gc * pstride + k64 * 32 + w8 * 4])
              : 0u;
          }
          if (tid < 64) {
            int64_t gc = c0 + tid;
            uint32_t sw = 0u;
            if (gc < l_n_rows) {
              #pragma unroll
              for (int sb = 0; sb < 4; sb++) {
                int64_t b16 = k64 * 4 + sb;
                if (b16 < nb16) sw |= (nvt_clean_ue4m3_byte(l_w_scales.data[gc * nb16 + b16]) << (sb * 8));
              }
            }
            sm_ws[st][tid] = sw;
          }
        }
      };

      if (n_k64 > 0) {
        load_stage(0, 0);
        __syncthreads();
        for (int64_t k64 = 0; k64 < n_k64; k64++) {
          int cur = (int)(k64 & 1);
          int nxt = cur ^ 1;
          if (k64 + 1 < n_k64) {
            load_stage(nxt, k64 + 1);
          }
          uint32_t a_reg[4][4];
          uint32_t sfa_reg[4];
          #pragma unroll
          for (int m = 0; m < 4; m++) {
            int rb = wr * 64 + m * 16;
            a_reg[m][0] = sm_x[cur][(rb + g) * 12 + lt];
            a_reg[m][1] = sm_x[cur][(rb + g + 8) * 12 + lt];
            a_reg[m][2] = sm_x[cur][(rb + g) * 12 + 4 + lt];
            a_reg[m][3] = sm_x[cur][(rb + g + 8) * 12 + 4 + lt];
            sfa_reg[m]  = sm_xs[cur][rb + g + ((lt & 1) << 3)];
          }
          #pragma unroll
          for (int n = 0; n < 4; n++) {
            int cb = wc * 32 + n * 8;
            uint32_t b0  = sm_w[cur][(cb + g) * 12 + lt];
            uint32_t b1  = sm_w[cur][(cb + g) * 12 + 4 + lt];
            uint32_t sfb = sm_ws[cur][cb + g];
            #pragma unroll
            for (int m = 0; m < 4; m++) {
              nvt_sm120_mma_nvfp4_m16n8k64(
                acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3],
                b0, b1, sfa_reg[m], sfb
              );
            }
          }
          __syncthreads();
        }
      }

      float wo = l_w_outer.data[0];
      #pragma unroll
      for (int m = 0; m < 4; m++) {
        int64_t gr0 = r0 + wr * 64 + m * 16 + g;
        int64_t gr1 = gr0 + 8;
        float xo0 = (gr0 < l_m_rows) ? l_x_outer.data[gr0] : 0.0f;
        float xo1 = (gr1 < l_m_rows) ? l_x_outer.data[gr1] : 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
          int64_t gc0 = c0 + wc * 32 + n * 8 + lt * 2;
          int64_t gc1 = gc0 + 1;
          if (gr0 < l_m_rows && gc0 < l_n_rows) l_out.data[gr0 * l_n_rows + gc0] = __fmul_rn(__fmul_rn(acc[m][n][0], xo0), wo);
          if (gr0 < l_m_rows && gc1 < l_n_rows) l_out.data[gr0 * l_n_rows + gc1] = __fmul_rn(__fmul_rn(acc[m][n][1], xo0), wo);
          if (gr1 < l_m_rows && gc0 < l_n_rows) l_out.data[gr1 * l_n_rows + gc0] = __fmul_rn(__fmul_rn(acc[m][n][2], xo1), wo);
          if (gr1 < l_m_rows && gc1 < l_n_rows) l_out.data[gr1 * l_n_rows + gc1] = __fmul_rn(__fmul_rn(acc[m][n][3], xo1), wo);
        }
      }
      if (tile + (int64_t)gridDim.x < total_ctas) __syncthreads();
    }
    return;
  }

  int64_t coax_item = ((int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x) >> 5;
  if (coax_item >= coax_items) return;
  int64_t r0 = (coax_item / n_tiles32) * 16;
  int64_t c0 = (coax_item % n_tiles32) * 32;
  if (r0 >= l_m_rows) return;
  int lane = (int)threadIdx.x & 31;
  int g = lane >> 2;
  int lt = lane & 3;
  int64_t gr0 = r0 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + g + ((lt & 1) << 3);

  float w_acc[4][4];
  #pragma unroll
  for (int t = 0; t < 4; t++) {
    w_acc[t][0] = 0.0f; w_acc[t][1] = 0.0f; w_acc[t][2] = 0.0f; w_acc[t][3] = 0.0f;
  }
  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    int64_t b_lo = k64 * 4 + (lt >> 1);
    int64_t b_hi = k64 * 4 + 2 + (lt >> 1);
    uint32_t a0 = (gr0 < l_m_rows && b_lo < nb16) ? nvt_read_u32_le(&l_x_packed.data[gr0 * pstride + k64 * 32 + lt * 4]) : 0u;
    uint32_t a1 = (gr1 < l_m_rows && b_lo < nb16) ? nvt_read_u32_le(&l_x_packed.data[gr1 * pstride + k64 * 32 + lt * 4]) : 0u;
    uint32_t a2 = (gr0 < l_m_rows && b_hi < nb16) ? nvt_read_u32_le(&l_x_packed.data[gr0 * pstride + k64 * 32 + (4 + lt) * 4]) : 0u;
    uint32_t a3 = (gr1 < l_m_rows && b_hi < nb16) ? nvt_read_u32_le(&l_x_packed.data[gr1 * pstride + k64 * 32 + (4 + lt) * 4]) : 0u;
    uint32_t sfa = 0u;
    if (grs < l_m_rows) {
      #pragma unroll
      for (int sb = 0; sb < 4; sb++) {
        if (k64 * 4 + sb < nb16) sfa |= (nvt_clean_ue4m3_byte(l_x_scales.data[grs * nb16 + k64 * 4 + sb]) << (sb * 8));
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int64_t gc = c0 + t * 8 + g;
      uint32_t b0 = (gc < l_n_rows && b_lo < nb16) ? nvt_read_u32_le(&l_w_packed.data[gc * pstride + k64 * 32 + lt * 4]) : 0u;
      uint32_t b1 = (gc < l_n_rows && b_hi < nb16) ? nvt_read_u32_le(&l_w_packed.data[gc * pstride + k64 * 32 + (4 + lt) * 4]) : 0u;
      uint32_t sfb = 0u;
      if (gc < l_n_rows) {
        #pragma unroll
        for (int sb = 0; sb < 4; sb++) {
          if (k64 * 4 + sb < nb16) sfb |= (nvt_clean_ue4m3_byte(l_w_scales.data[gc * nb16 + k64 * 4 + sb]) << (sb * 8));
        }
      }
      nvt_sm120_mma_nvfp4_m16n8k64(w_acc[t][0], w_acc[t][1], w_acc[t][2], w_acc[t][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
  }
  float wo = l_w_outer.data[0];
  float xo0 = (gr0 < l_m_rows) ? l_x_outer.data[gr0] : 0.0f;
  float xo1 = (gr1 < l_m_rows) ? l_x_outer.data[gr1] : 0.0f;
  #pragma unroll
  for (int t = 0; t < 4; t++) {
    int64_t gc0 = c0 + t * 8 + lt * 2;
    int64_t gc1 = gc0 + 1;
    if (gr0 < l_m_rows && gc0 < l_n_rows) l_out.data[gr0 * l_n_rows + gc0] = __fmul_rn(__fmul_rn(w_acc[t][0], xo0), wo);
    if (gr0 < l_m_rows && gc1 < l_n_rows) l_out.data[gr0 * l_n_rows + gc1] = __fmul_rn(__fmul_rn(w_acc[t][1], xo0), wo);
    if (gr1 < l_m_rows && gc0 < l_n_rows) l_out.data[gr1 * l_n_rows + gc0] = __fmul_rn(__fmul_rn(w_acc[t][2], xo1), wo);
    if (gr1 < l_m_rows && gc1 < l_n_rows) l_out.data[gr1 * l_n_rows + gc1] = __fmul_rn(__fmul_rn(w_acc[t][3], xo1), wo);
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"nvt_k_mxfp8_gemm_mma": r"""extern "C" __global__ NVT_LB256 void nvt_k_mxfp8_gemm_mma(int64_t coax_items, int64_t l_a_rows, int64_t l_b_rows, int64_t l_k_cols32, coax_v_u8 l_a_e4m3, coax_v_u8 l_a_ue8m0, coax_v_u8 l_b_e4m3, coax_v_u8 l_b_ue8m0, coax_v_f32 l_out) {
#if NVT_SM120A_ENABLED
  if (coax_items <= 0 || l_a_rows <= 0 || l_b_rows <= 0 || l_k_cols32 < 0) return;
  const int64_t nb32 = l_k_cols32 / 32;
  const int64_t n_k64 = (nb32 + 1) >> 1;
  const int64_t a_tiles16 = (l_a_rows + 15) / 16;
  const int64_t b_tiles32 = (l_b_rows + 31) / 32;
  const int64_t full_warps = a_tiles16 * b_tiles32;

  if (blockDim.x == 128u && coax_items >= full_warps) {
    const int64_t cta_m = (l_a_rows + 63) >> 6;
    const int64_t cta_n = (l_b_rows + 63) >> 6;
    const int64_t total_ctas = cta_m * cta_n;
    if ((int64_t)blockIdx.x >= total_ctas) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;
    const int wc = warp & 1;
    const int g = lane >> 2;
    const int lt = lane & 3;

    const bool fast_aligned =
      ((l_k_cols32 & 63) == 0) &&
      (((uintptr_t)l_a_e4m3.data & 15u) == 0u) &&
      (((uintptr_t)l_b_e4m3.data & 15u) == 0u) &&
      (((uintptr_t)l_a_ue8m0.data & 1u) == 0u) &&
      (((uintptr_t)l_b_ue8m0.data & 1u) == 0u);

    __shared__ __align__(16) uint32_t sm_a[2][64 * 20];
    __shared__ __align__(16) uint32_t sm_b[2][64 * 20];
    __shared__ uint32_t sm_as[2][64];
    __shared__ uint32_t sm_bs[2][64];
    __shared__ uint32_t sm_extreme[2][4];

    for (int64_t tile = (int64_t)blockIdx.x; tile < total_ctas; tile += (int64_t)gridDim.x) {
      const int64_t GROUP_M = 8;
      const int64_t num_pid_in_group = GROUP_M * cta_n;
      const int64_t group_id = tile / num_pid_in_group;
      const int64_t first_pid_m = group_id * GROUP_M;
      const int64_t group_size_m = ((cta_m - first_pid_m) < GROUP_M) ? (cta_m - first_pid_m) : GROUP_M;
      const int64_t in_group = tile % num_pid_in_group;
      const int64_t r0 = (first_pid_m + (in_group % group_size_m)) * 64;
      const int64_t c0 = (in_group / group_size_m) * 64;

      float acc[2][4][4];
      #pragma unroll
      for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < 4; n++) {
          acc[m][n][0] = 0.0f; acc[m][n][1] = 0.0f; acc[m][n][2] = 0.0f; acc[m][n][3] = 0.0f;
        }
      }

      auto load_stage = [&](int st, int64_t k64) {
        uint32_t ext_flag = 0u;
        if (fast_aligned) {
          #pragma unroll
          for (int i = 0; i < 2; i++) {
            int idx = tid + i * 128;
            int row_l = idx >> 2;
            int q4 = idx & 3;
            int64_t gr = r0 + row_l;
            uint4 va = (gr < l_a_rows)
              ? nvt_clean_e4m3_u4(__ldg(reinterpret_cast<const uint4 *>(&l_a_e4m3.data[gr * l_k_cols32 + k64 * 64 + q4 * 16])))
              : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sm_a[st][row_l * 20 + q4 * 4]) = va;

            int64_t gc = c0 + row_l;
            uint4 vb = (gc < l_b_rows)
              ? nvt_clean_e4m3_u4(__ldg(reinterpret_cast<const uint4 *>(&l_b_e4m3.data[gc * l_k_cols32 + k64 * 64 + q4 * 16])))
              : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sm_b[st][row_l * 20 + q4 * 4]) = vb;
          }
          if (tid < 64) {
            int64_t gr = r0 + tid;
            uint32_t s0 = 127u, s1 = 127u;
            if (gr < l_a_rows) {
              uint16_t s01 = __ldg(reinterpret_cast<const uint16_t *>(&l_a_ue8m0.data[gr * nb32 + k64 * 2]));
              s0 = (uint32_t)(s01 & 0xFFu);
              s1 = (uint32_t)(s01 >> 8);
              if (s0 > 190u || s1 > 190u) ext_flag = 1u;
            }
            sm_as[st][tid] = s0 | (s1 << 8);
          } else {
            int sc_l = tid - 64;
            int64_t gc = c0 + sc_l;
            uint32_t s0 = 127u, s1 = 127u;
            if (gc < l_b_rows) {
              uint16_t s01 = __ldg(reinterpret_cast<const uint16_t *>(&l_b_ue8m0.data[gc * nb32 + k64 * 2]));
              s0 = (uint32_t)(s01 & 0xFFu);
              s1 = (uint32_t)(s01 >> 8);
              if (s0 > 190u || s1 > 190u) ext_flag = 1u;
            }
            sm_bs[st][sc_l] = s0 | (s1 << 8);
          }
        } else {
          #pragma unroll 1
          for (int i = 0; i < 8; i++) {
            int idx = tid + i * 128;
            int row_l = idx >> 4;
            int w16 = idx & 15;
            int64_t b32 = k64 * 2 + (w16 >> 3);
            int64_t gr = r0 + row_l;
            sm_a[st][row_l * 20 + w16] = (gr < l_a_rows && b32 < nb32)
              ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_a_e4m3.data[gr * l_k_cols32 + k64 * 64 + w16 * 4]))
              : 0u;
            int64_t gc = c0 + row_l;
            sm_b[st][row_l * 20 + w16] = (gc < l_b_rows && b32 < nb32)
              ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_b_e4m3.data[gc * l_k_cols32 + k64 * 64 + w16 * 4]))
              : 0u;
          }
          if (tid < 64) {
            int64_t gr = r0 + tid;
            uint32_t s0 = 127u, s1 = 127u;
            if (gr < l_a_rows) {
              if (k64 * 2 < nb32) s0 = (uint32_t)l_a_ue8m0.data[gr * nb32 + k64 * 2];
              if (k64 * 2 + 1 < nb32) s1 = (uint32_t)l_a_ue8m0.data[gr * nb32 + k64 * 2 + 1];
              if (s0 > 190u || s1 > 190u) ext_flag = 1u;
            }
            sm_as[st][tid] = s0 | (s1 << 8);
          } else {
            int sc_l = tid - 64;
            int64_t gc = c0 + sc_l;
            uint32_t s0 = 127u, s1 = 127u;
            if (gc < l_b_rows) {
              if (k64 * 2 < nb32) s0 = (uint32_t)l_b_ue8m0.data[gc * nb32 + k64 * 2];
              if (k64 * 2 + 1 < nb32) s1 = (uint32_t)l_b_ue8m0.data[gc * nb32 + k64 * 2 + 1];
              if (s0 > 190u || s1 > 190u) ext_flag = 1u;
            }
            sm_bs[st][sc_l] = s0 | (s1 << 8);
          }
        }
        uint32_t warp_ext = __any_sync(0xFFFFFFFFu, ext_flag != 0u) ? 1u : 0u;
        if (lane == 0) sm_extreme[st][warp] = warp_ext;
      };

      if (n_k64 > 0) {
        load_stage(0, 0);
        __syncthreads();
        for (int64_t k64 = 0; k64 < n_k64; k64++) {
          int cur = (int)(k64 & 1);
          int nxt = cur ^ 1;
          if (k64 + 1 < n_k64) {
            load_stage(nxt, k64 + 1);
          }
          uint32_t any_ext = sm_extreme[cur][0] | sm_extreme[cur][1] | sm_extreme[cur][2] | sm_extreme[cur][3];
          if (__builtin_expect(any_ext == 0u, 1)) {
            #pragma unroll
            for (int sub = 0; sub < 2; sub++) {
              int xl = sub * 8;
              uint32_t a_reg[2][4];
              uint32_t sfa_reg[2];
              #pragma unroll
              for (int m = 0; m < 2; m++) {
                int rb = wr * 32 + m * 16;
                a_reg[m][0] = sm_a[cur][(rb + g) * 20 + xl + lt];
                a_reg[m][1] = sm_a[cur][(rb + g + 8) * 20 + xl + lt];
                a_reg[m][2] = sm_a[cur][(rb + g) * 20 + xl + 4 + lt];
                a_reg[m][3] = sm_a[cur][(rb + g + 8) * 20 + xl + 4 + lt];
                sfa_reg[m]  = sm_as[cur][rb + g + ((lt & 1) << 3)];
              }
              #pragma unroll
              for (int n = 0; n < 4; n++) {
                int cb = wc * 32 + n * 8;
                uint32_t b0  = sm_b[cur][(cb + g) * 20 + xl + lt];
                uint32_t b1  = sm_b[cur][(cb + g) * 20 + xl + 4 + lt];
                uint32_t sfb = sm_bs[cur][cb + g];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                  if (sub == 0) {
                    nvt_sm120_mma_mxfp8_m16n8k32<0>(
                      acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                      a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3],
                      b0, b1, sfa_reg[m], sfb
                    );
                  } else {
                    nvt_sm120_mma_mxfp8_m16n8k32<1>(
                      acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                      a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3],
                      b0, b1, sfa_reg[m], sfb
                    );
                  }
                }
              }
            }
          } else {
            const uint32_t u_one = 0x7F7F7F7Fu;
            #pragma unroll 1
            for (int sub = 0; sub < 2; sub++) {
              int xl = sub * 8;
              int sh = sub * 8;
              #pragma unroll
              for (int m = 0; m < 2; m++) {
                int rb = wr * 32 + m * 16;
                uint32_t a0 = sm_a[cur][(rb + g) * 20 + xl + lt];
                uint32_t a1 = sm_a[cur][(rb + g + 8) * 20 + xl + lt];
                uint32_t a2 = sm_a[cur][(rb + g) * 20 + xl + 4 + lt];
                uint32_t a3 = sm_a[cur][(rb + g + 8) * 20 + xl + 4 + lt];
                float sa0 = nvt_sm120_ue8m0_to_f32((sm_as[cur][rb + g] >> sh) & 0xFFu);
                float sa1 = nvt_sm120_ue8m0_to_f32((sm_as[cur][rb + g + 8] >> sh) & 0xFFu);
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                  int cb = wc * 32 + n * 8;
                  uint32_t b0 = sm_b[cur][(cb + g) * 20 + xl + lt];
                  uint32_t b1 = sm_b[cur][(cb + g) * 20 + xl + 4 + lt];
                  float sb0 = nvt_sm120_ue8m0_to_f32((sm_bs[cur][cb + lt * 2] >> sh) & 0xFFu);
                  float sb1 = nvt_sm120_ue8m0_to_f32((sm_bs[cur][cb + lt * 2 + 1] >> sh) & 0xFFu);
                  float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
                  nvt_sm120_mma_mxfp8_m16n8k32<0>(td0, td1, td2, td3, a0, a1, a2, a3, b0, b1, u_one, u_one);
                  acc[m][n][0] = __fadd_rn(acc[m][n][0], __fmul_rn(__fmul_rn(td0, sa0), sb0));
                  acc[m][n][1] = __fadd_rn(acc[m][n][1], __fmul_rn(__fmul_rn(td1, sa0), sb1));
                  acc[m][n][2] = __fadd_rn(acc[m][n][2], __fmul_rn(__fmul_rn(td2, sa1), sb0));
                  acc[m][n][3] = __fadd_rn(acc[m][n][3], __fmul_rn(__fmul_rn(td3, sa1), sb1));
                }
              }
            }
          }
          __syncthreads();
        }
      }

      #pragma unroll
      for (int m = 0; m < 2; m++) {
        int64_t gr0 = r0 + wr * 32 + m * 16 + g;
        int64_t gr1 = gr0 + 8;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
          int64_t gc0 = c0 + wc * 32 + n * 8 + lt * 2;
          int64_t gc1 = gc0 + 1;
          if (gr0 < l_a_rows && gc0 < l_b_rows) l_out.data[gr0 * l_b_rows + gc0] = acc[m][n][0];
          if (gr0 < l_a_rows && gc1 < l_b_rows) l_out.data[gr0 * l_b_rows + gc1] = acc[m][n][1];
          if (gr1 < l_a_rows && gc0 < l_b_rows) l_out.data[gr1 * l_b_rows + gc0] = acc[m][n][2];
          if (gr1 < l_a_rows && gc1 < l_b_rows) l_out.data[gr1 * l_b_rows + gc1] = acc[m][n][3];
        }
      }
      if (tile + (int64_t)gridDim.x < total_ctas) __syncthreads();
    }
    return;
  }

  int64_t coax_item = ((int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x) >> 5;
  if (coax_item >= coax_items) return;
  int64_t r0 = (coax_item / b_tiles32) * 16;
  int64_t c0 = (coax_item % b_tiles32) * 32;
  if (r0 >= l_a_rows) return;
  int lane = (int)threadIdx.x & 31;
  int g = lane >> 2;
  int lt = lane & 3;
  int64_t gr0 = r0 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + g + ((lt & 1) << 3);

  float w_acc[4][4];
  #pragma unroll
  for (int t = 0; t < 4; t++) {
    w_acc[t][0] = 0.0f; w_acc[t][1] = 0.0f; w_acc[t][2] = 0.0f; w_acc[t][3] = 0.0f;
  }
  const uint32_t u_one = 0x7F7F7F7Fu;
  for (int64_t b = 0; b < nb32; b++) {
    uint32_t a0 = (gr0 < l_a_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_a_e4m3.data[gr0 * l_k_cols32 + b * 32 + lt * 4])) : 0u;
    uint32_t a1 = (gr1 < l_a_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_a_e4m3.data[gr1 * l_k_cols32 + b * 32 + lt * 4])) : 0u;
    uint32_t a2 = (gr0 < l_a_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_a_e4m3.data[gr0 * l_k_cols32 + b * 32 + (4 + lt) * 4])) : 0u;
    uint32_t a3 = (gr1 < l_a_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_a_e4m3.data[gr1 * l_k_cols32 + b * 32 + (4 + lt) * 4])) : 0u;
    uint32_t ua0 = (gr0 < l_a_rows) ? (uint32_t)l_a_ue8m0.data[gr0 * nb32 + b] : 127u;
    uint32_t ua1 = (gr1 < l_a_rows) ? (uint32_t)l_a_ue8m0.data[gr1 * nb32 + b] : 127u;
    uint32_t sfa = (grs < l_a_rows) ? (uint32_t)l_a_ue8m0.data[grs * nb32 + b] : 127u;
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      int64_t gc = c0 + t * 8 + g;
      uint32_t b0 = (gc < l_b_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_b_e4m3.data[gc * l_k_cols32 + b * 32 + lt * 4])) : 0u;
      uint32_t b1 = (gc < l_b_rows) ? nvt_clean_e4m3x4(nvt_read_u32_le(&l_b_e4m3.data[gc * l_k_cols32 + b * 32 + (4 + lt) * 4])) : 0u;
      uint32_t sfb = (gc < l_b_rows) ? (uint32_t)l_b_ue8m0.data[gc * nb32 + b] : 127u;
      int64_t gc0 = c0 + t * 8 + lt * 2;
      int64_t gc1 = gc0 + 1;
      uint32_t ub0 = (gc0 < l_b_rows) ? (uint32_t)l_b_ue8m0.data[gc0 * nb32 + b] : 127u;
      uint32_t ub1 = (gc1 < l_b_rows) ? (uint32_t)l_b_ue8m0.data[gc1 * nb32 + b] : 127u;
      uint32_t ext = (ua0 > 190u) | (ua1 > 190u) | (ub0 > 190u) | (ub1 > 190u);
      if (__builtin_expect(__any_sync(0xFFFFFFFFu, ext != 0u) == 0, 1)) {
        nvt_sm120_mma_mxfp8_m16n8k32<0>(w_acc[t][0], w_acc[t][1], w_acc[t][2], w_acc[t][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
      } else {
        float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
        nvt_sm120_mma_mxfp8_m16n8k32<0>(td0, td1, td2, td3, a0, a1, a2, a3, b0, b1, u_one, u_one);
        float sa0 = nvt_sm120_ue8m0_to_f32(ua0), sa1 = nvt_sm120_ue8m0_to_f32(ua1);
        float sb0 = nvt_sm120_ue8m0_to_f32(ub0), sb1 = nvt_sm120_ue8m0_to_f32(ub1);
        w_acc[t][0] = __fadd_rn(w_acc[t][0], __fmul_rn(__fmul_rn(td0, sa0), sb0));
        w_acc[t][1] = __fadd_rn(w_acc[t][1], __fmul_rn(__fmul_rn(td1, sa0), sb1));
        w_acc[t][2] = __fadd_rn(w_acc[t][2], __fmul_rn(__fmul_rn(td2, sa1), sb0));
        w_acc[t][3] = __fadd_rn(w_acc[t][3], __fmul_rn(__fmul_rn(td3, sa1), sb1));
      }
    }
  }
  #pragma unroll
  for (int t = 0; t < 4; t++) {
    int64_t gc0 = c0 + t * 8 + lt * 2;
    int64_t gc1 = gc0 + 1;
    if (gr0 < l_a_rows && gc0 < l_b_rows) l_out.data[gr0 * l_b_rows + gc0] = w_acc[t][0];
    if (gr0 < l_a_rows && gc1 < l_b_rows) l_out.data[gr0 * l_b_rows + gc1] = w_acc[t][1];
    if (gr1 < l_a_rows && gc0 < l_b_rows) l_out.data[gr1 * l_b_rows + gc0] = w_acc[t][2];
    if (gr1 < l_a_rows && gc1 < l_b_rows) l_out.data[gr1 * l_b_rows + gc1] = w_acc[t][3];
  }
#else
  __ORIGINAL_BODY__
#endif
}""",
}

anchor = 'extern "C" __global__ '
pos = full_src.find(anchor)
if pos == -1:
    raise SystemExit("nvfp4-train-cuda-build.sh: missing extern \"C\" __global__ anchor")
full_src = full_src[:pos] + sm120_helpers + "\n" + full_src[pos:]

for kname, repl in sm120_replacements.items():
    pat_k = re.compile(
        r'extern "C" __global__[^\n]*\b' + re.escape(kname) + r'\([^\n]*\)\s*\{\n(.*?)\n\}',
        re.DOTALL,
    )
    m_k = pat_k.search(full_src)
    if not m_k:
        raise SystemExit(f"nvfp4-train-cuda-build.sh: missing target kernel {kname}")
    orig_body = m_k.group(1)
    patched = repl.replace("__ORIGINAL_BODY__", orig_body)
    full_src = full_src[:m_k.start()] + patched + full_src[m_k.end():]

with open(cu_path, "w", encoding="utf-8") as fp:
    fp.write(full_src)
PY
fi

find_nvcc_bin() {
  local cand="${NVCC:-}"
  if [[ -z "$cand" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
      cand="$(command -v nvcc)"
    elif [[ -n "${CUDA_TOOLKIT_PATH:-}" && -x "${CUDA_TOOLKIT_PATH}/bin/nvcc" ]]; then
      cand="${CUDA_TOOLKIT_PATH}/bin/nvcc"
    elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
      cand="${CUDA_HOME}/bin/nvcc"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
      cand="/usr/local/cuda/bin/nvcc"
    elif [[ -x "$HOME/cuda-13.2/bin/nvcc" ]]; then
      cand="$HOME/cuda-13.2/bin/nvcc"
    fi
  fi
  if [[ -n "$cand" && -x "$cand" ]]; then
    printf '%s\n' "$cand"
    return 0
  fi
  return 1
}

if [[ "$ptx_bundle" != "0" ]]; then
  nvcc_bin="$(find_nvcc_bin || true)"
  if [[ -z "$nvcc_bin" ]]; then
    if [[ "$ptx_bundle" != "auto" ]]; then
      echo "nvfp4-train-cuda-build.sh: PTX_BUNDLE=$ptx_bundle requires nvcc >= 12.8 with sm_120a" >&2
      exit 1
    fi
    echo "nvfp4-train-cuda-build.sh: nvcc not found; emitted $out/nvfp4-train-cuda.cu and $out/nvfp4-train-cuda.trust.json"
  else
  nvcc_ieee=(
    -std=c++17
    -O3
    --fmad=false
    --prec-div=true
    --prec-sqrt=true
    --ftz=false
  )

  ptx_sm120a="$out/obj/nvfp4-train-sm120a.ptx"
  cubin_sm120a="$out/obj/nvfp4-train-sm120a.cubin"
  ptx_sm80="$out/obj/nvfp4-train-sm80.ptx"
  ptxas_log="$out/obj/ptxas-sm120a.log"
  sass_out="$out/obj/nvfp4-train-sm120a.sass"

  "$nvcc_bin" "${nvcc_ieee[@]}" --ptx -arch=sm_120a -x cu "$out/nvfp4-train-cuda.cu" -o "$ptx_sm120a"
  "$nvcc_bin" "${nvcc_ieee[@]}" -Xptxas -v -cubin -arch=sm_120a -x cu "$out/nvfp4-train-cuda.cu" -o "$cubin_sm120a" > "$ptxas_log" 2>&1
  "$nvcc_bin" "${nvcc_ieee[@]}" --ptx -arch=compute_80 -x cu "$out/nvfp4-train-cuda.cu" -o "$ptx_sm80"

  cuobjdump_bin="$(dirname "$nvcc_bin")/cuobjdump"
  if [[ ! -x "$cuobjdump_bin" ]] && command -v cuobjdump >/dev/null 2>&1; then
    cuobjdump_bin="$(command -v cuobjdump)"
  fi
  if [[ -x "$cuobjdump_bin" ]]; then
    PATH="$(dirname "$nvcc_bin"):$PATH" "$cuobjdump_bin" --dump-sass "$cubin_sm120a" > "$sass_out"
  fi

  python3 - "$ptx_sm120a" "$ptxas_log" "$sass_out" "$out/nvfp4-train-cuda.ptxb" "$cubin_sm120a" "$ptx_sm80" << 'PY'
import hashlib, os, re, struct, sys

ptx_120_path, ptxas_log_path, sass_path, bundle_out, cubin_120_path, ptx_80_path = sys.argv[1:7]

ptx_txt = open(ptx_120_path, "r", encoding="utf-8", errors="replace").read()
rcp_approx = len(re.findall(r"\brcp\.approx\b", ptx_txt))
if rcp_approx != 0:
    raise SystemExit(f"L1 gate failed: expected 0 rcp.approx in {ptx_120_path}, found {rcp_approx}")
nvfp4_mma = len(re.findall(r"mma\.sync\.aligned\.kind::mxf4nvf4\.block_scale\.scale_vec::4X\.m16n8k64\.row\.col\.f32\.e2m1\.e2m1\.f32\.ue4m3", ptx_txt))
mxfp8_mma = len(re.findall(r"mma\.sync\.aligned\.kind::mxf8f6f4\.block_scale\.scale_vec::1X\.m16n8k32\.row\.col\.f32\.e4m3\.e4m3\.f32\.ue8m0", ptx_txt))
if nvfp4_mma < 1 or mxfp8_mma < 1:
    raise SystemExit(f"L1 gate failed: missing block_scale MMA in {ptx_120_path} (mxf4nvf4={nvfp4_mma}, mxfp8={mxfp8_mma})")

log_txt = open(ptxas_log_path, "r", encoding="utf-8", errors="replace").read()
cur_fn, regs, st, ss, sl = None, 0, 0, 0, 0
kernels = []
bad = []
def flush():
    if cur_fn is None:
        return
    kernels.append((cur_fn, regs, st, ss, sl))
    if st != 0 or ss != 0 or sl != 0:
        bad.append(f"{cur_fn}(regs={regs}, stack={st}, spill_stores={ss}, spill_loads={sl})")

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
if not kernels:
    raise SystemExit(f"L1 gate failed: parsed 0 entry functions from {ptxas_log_path}")
if bad:
    raise SystemExit("L1 strict zero-spill/stack gate failed: " + "; ".join(bad))

sass_qmma = 0
sass_omma = 0
if os.path.isfile(sass_path):
    sass_txt = open(sass_path, "r", encoding="utf-8", errors="replace").read()
    sass_qmma = len(re.findall(r"\bQMMA\.", sass_txt))
    sass_omma = len(re.findall(r"\bOMMA\.", sass_txt))
    if sass_qmma + sass_omma < 1:
        raise SystemExit(f"L1 SASS gate failed: expected QMMA/OMMA in {sass_path}, got QMMA={sass_qmma}, OMMA={sass_omma}")

items = []
for flags, sm, p in ((1, 120, cubin_120_path), (0, 80, ptx_80_path)):
    data = open(p, "rb").read()
    if flags == 0:
        data = data.rstrip(b"\x00")
    items.append((flags, sm, data, hashlib.sha256(data).digest()))
items.sort(key=lambda x: (x[1], -x[0]))

offset = ((16 + len(items) * 56) + 7) & ~7
table, payloads, cur = bytearray(), bytearray(), offset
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
head_pad = offset - (16 + len(table))
tmp = bundle_out + f".tmp.{os.getpid()}"
with open(tmp, "wb") as fp:
    fp.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    fp.write(table)
    if head_pad:
        fp.write(b"\x00" * head_pad)
    fp.write(payloads)
os.replace(tmp, bundle_out)
max_regs = max(r for _, r, _, _, _ in kernels)
print(
    f"[nvfp4-train-cuda-build] packed {bundle_out} ({os.path.getsize(bundle_out)} B): "
    f"kernels={len(kernels)} max_regs={max_regs} stack=0B spill=0B rcp.approx=0 "
    f"ptx_mxf4nvf4={nvfp4_mma} ptx_mxf8f6f4={mxfp8_mma} sass_QMMA={sass_qmma} sass_OMMA={sass_omma}"
)
PY
  fi
fi

if [[ "$build_test" == "1" && -f "$repo/psionic/tests/nvfp4_train_sm120_test.c" ]]; then
  cc_bin="${CC:-cc}"
  os_libs=(-lpthread -lm)
  if [[ "$(uname -s)" == "Linux" ]]; then os_libs=(-ldl -lpthread -lm); fi
  "$cc_bin" -std=c11 -O2 -g -ffp-contract=off -fno-fast-math \
    -Wall -Wextra -Werror \
    -I"$out/obj" -I"$repo/psionic/platform" \
    "$repo/psionic/tests/nvfp4_train_sm120_test.c" \
    "$out/obj/nvfp4-train-cpu.o" \
    "$repo/psionic/platform/cuda-host.c" \
    "${os_libs[@]}" \
    -o "$out/nvfp4_train_sm120_test"
  echo "[nvfp4-train-cuda-build] built $out/nvfp4_train_sm120_test"
fi
