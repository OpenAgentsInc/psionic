#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax lib, a C compiler, and optional nvcc --ptx bundle packing; holds no runtime logic)
# Builds the native Psionic CUDA runtime for Qwen4-35B-A3B (qwen4exp GGUF) on Linux
# (x64/arm64), or cross-compiles it for Windows:
#   - qwen4-kernels-cuda.cu   (emitted from psionic/lib/qwen4/kernels-cuda.coax via coax cuda)
#   - qwen4-kernels-cuda.ptxb (precompiled native CUBIN slices for sm_75/80/86/89/90/120 + PTX fallback)
#   - psionic-qwen4-serve     (local HTTP /v1/chat/completions, /v1/messages & /v1/responses server on CUDA)
#   - psionic-qwen4-cli       (standalone CLI runner on CUDA)
# Usage: psionic/platform/qwen4-cuda-build.sh [OUT_DIR]
#        PTX_BUNDLE=1 psionic/platform/qwen4-cuda-build.sh [OUT_DIR]
#        PTX_BUNDLE=only psionic/platform/qwen4-cuda-build.sh [OUT_DIR]
#        TARGET=windows CC=x86_64-w64-mingw32-gcc psionic/platform/qwen4-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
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
      else
        main_wt="$( { git -C "$repo" worktree list --porcelain 2>/dev/null || true; } | awk '/^worktree /{print substr($0, 10); exit}')"
        if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
          coax="$main_wt/coax/bin/coax"
        elif [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/vendor/coax/coax/bin"; then
          coax="$main_wt/vendor/coax/coax/bin/coax"
        elif [[ -x "$coax_dir/build.sh" ]]; then
          "$coax_dir/build.sh"
          coax="$coax_dir/bin/coax"
        fi
      fi
    fi
  elif [[ -x "$coax_dir/bin/coax" ]]; then
    coax="$coax_dir/bin/coax"
  fi
fi
target="${TARGET:-linux}"
ptx_bundle="${PTX_BUNDLE:-auto}"
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/qwen4-kernels-cuda.cu" ]] || { echo "qwen4-cuda-build.sh: COAX=skip requires pre-emitted $out/qwen4-kernels-cuda.cu" >&2; exit 1; }
else
  [[ -x "$coax" ]] || { echo "qwen4-cuda-build.sh: coax not found at ${coax:-$coax_dir/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
  if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
  if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
  coax_pkg=(--pkg "coax=$coax_lib")
  "$coax" cuda "$repo/psionic/lib/qwen4/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/qwen4-kernels-cuda.cu"
  python3 - "$out/qwen4-kernels-cuda.cu" << 'PY'
import re, sys
p = sys.argv[1]
with open(p, "r", encoding="utf-8") as f:
    src = f.read()
pat = re.compile(
    r"static __device__ void coax_p_q4_grid_barrier_lead\(coax_v_u32 l_sync_words, int64_t l_n_ctas\) \{\n.*?\n\}",
    re.DOTALL,
)
rep = """static __device__ void coax_p_q4_grid_barrier_lead(coax_v_u32 l_sync_words, int64_t l_n_ctas) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if (l_n_ctas > 1 && l_sync_words.count >= 1) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t *arrived = l_sync_words.data;
      uint32_t nb = (blockIdx.x == 0) ? (0x80000000u - (uint32_t)(l_n_ctas - 1)) : 1u;
      uint32_t old_arrive, cur_arrive;
      asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;"
                   : "=r"(old_arrive)
                   : "l"(arrived), "r"(nb)
                   : "memory");
      do {
        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                     : "=r"(cur_arrive)
                     : "l"(arrived)
                     : "memory");
      } while (((old_arrive ^ cur_arrive) & 0x80000000u) == 0u);
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  } else {
    __syncthreads();
  }
#else
  (void)l_sync_words;
  (void)l_n_ctas;
#endif
}"""
new_src, n = pat.subn(rep, src, count=1)
if n != 1:
    sys.stderr.write("qwen4-cuda-build.sh: failed to patch coax_p_q4_grid_barrier_lead\n")
    sys.exit(1)
with open(p, "w", encoding="utf-8") as f:
    f.write(new_src)
PY
fi

find_nvcc_bin() {
  local cand="${NVCC:-}"
  if [ -z "$cand" ]; then
    if command -v nvcc >/dev/null 2>&1; then
      cand="$(command -v nvcc)"
    elif [ -n "${CUDA_TOOLKIT_PATH:-}" ] && [ -x "${CUDA_TOOLKIT_PATH}/bin/nvcc" ]; then
      cand="${CUDA_TOOLKIT_PATH}/bin/nvcc"
    elif [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
      cand="${CUDA_HOME}/bin/nvcc"
    elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
      cand="/usr/local/cuda/bin/nvcc"
    elif [ -x "$HOME/cuda-13.2/bin/nvcc" ]; then
      cand="$HOME/cuda-13.2/bin/nvcc"
    fi
  fi
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    printf '%s\n' "$cand"
    return 0
  fi
  return 1
}

build_ptx_bundle() {
  local cu_in="$1"
  local bundle_out="$2"
  local nvcc_bin=""
  nvcc_bin="$(find_nvcc_bin || true)"
  if [ -z "$nvcc_bin" ] || [ ! -x "$nvcc_bin" ]; then
    echo "qwen4-cuda-build.sh: PTX_BUNDLE=${ptx_bundle} requires nvcc (set NVCC or CUDA_HOME)" >&2
    exit 1
  fi

  local inc_dir=""
  local orig_root
  orig_root="$(cd "$(dirname "$nvcc_bin")/.." && pwd)"
  if [ -f "$orig_root/include/cuda_runtime.h" ]; then
    inc_dir="$orig_root/include"
  elif command -v readlink >/dev/null 2>&1; then
    local link1
    link1="$(readlink "$nvcc_bin" 2>/dev/null || true)"
    if [ -n "$link1" ] && [ -x "$link1" ]; then
      local link1_root
      link1_root="$(cd "$(dirname "$link1")/.." && pwd)"
      if [ -f "$link1_root/include/cuda_runtime.h" ]; then
        nvcc_bin="$link1"
        inc_dir="$link1_root/include"
      fi
    fi
    if [ -z "$inc_dir" ]; then
      local resolved
      resolved="$(readlink -f "$nvcc_bin" 2>/dev/null || true)"
      [ -n "$resolved" ] && [ -x "$resolved" ] && nvcc_bin="$resolved"
    fi
  fi
  local nvcc_root
  nvcc_root="$(cd "$(dirname "$nvcc_bin")/.." && pwd)"
  if [ -z "$inc_dir" ] && [ -f "$nvcc_root/include/cuda_runtime.h" ]; then
    inc_dir="$nvcc_root/include"
  fi
  if [ -z "$inc_dir" ] && [ -n "${CUDA_TOOLKIT_PATH:-}" ] && [ -f "${CUDA_TOOLKIT_PATH}/include/cuda_runtime.h" ]; then
    inc_dir="${CUDA_TOOLKIT_PATH}/include"
  fi

  local nvcc_common=(--fmad=false --prec-div=true --prec-sqrt=true --ftz=false --std=c++17)
  if [ -n "$inc_dir" ]; then
    nvcc_common+=(-I"$inc_dir")
  elif [ -d "/nix/store" ]; then
    local nix_ver=""
    nix_ver="$(basename "$nvcc_root" | sed -n 's/.*-\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')"
    local nix_cudart=""
    local nix_cccl=""
    for d in /nix/store/*cuda_cudart*"${nix_ver}"*/include /nix/store/*cuda_cudart*/include; do
      if [ -f "$d/cuda_runtime.h" ]; then nix_cudart="$d"; break; fi
    done
    for d in /nix/store/*cuda_cccl*"${nix_ver}"*/include /nix/store/*cuda_cccl*/include; do
      if [ -d "$d" ]; then nix_cccl="$d"; break; fi
    done
    [ -n "$nix_cudart" ] && nvcc_common+=(-I"$nix_cudart")
    [ -n "$nix_cccl" ] && nvcc_common+=(-I"$nix_cccl")
    [ -d "$nvcc_root/include" ] && nvcc_common+=(-I"$nvcc_root/include")
  fi

  local nvcc_src="$out/obj/qwen4-kernels-nvcc.cu"
  python3 - "$cu_in" "$nvcc_src" << 'PY'
import re, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
with open(src_path, "r", encoding="utf-8") as f:
    lines = f.readlines()
lb32 = {
    "q4_df_swa_merge", "q4_repack_rows_q4s4", "q4_ple_gather_dequant",
}
lb32_8 = {
    "q4_quant_rows_q4s4",
}
lb64 = {
    "q4_dp4a_q4s4_1", "q4_dp4a_q4s4_dvocab_1",
    "q4_df_ctx_kv_write", "q4_df_qk_norm_rope",
    "q4_nvfp4_quantize_weights_rows", "q4_nvfp4_quantize_act_16",
}
lb64_8 = {
    "q4_qsa_qkv_q4s4", "q4_dp4a_q4s4_gr_write",
}
lb128 = {
    "q4_proj_bf16_u32", "q4_quantize_q8_1",
    "q4_dp4a_q8_0", "q4_dp4a_q6_k", "q4_dp4a_q5_k", "q4_dp4a_q4_k", "q4_dp4a_q4_0",
    "q4_dp4a_iq4_xs", "q4_dp4a_iq4_nl", "q4_gdn_rmsnorm_gate_q8",
    "q4_qsa_score_blocks_nb16", "q4_hc_up_mix_t_128", "q4_gdn_wy_apply64",
    "q4_dp4a_q8s_gr_write",
    "q4_sgmv_lora_rank32_a", "q4_sgmv_lora_rank32_b",
    "q4_fp8_quantize_weights_rows", "q4_fp8_quantize_act_128",
    "q4_mxfp8_quantize_weights_rows", "q4_mxfp8_quantize_act_32",
    "ps_wb_moe_dn_fp8",
}
lb128_6 = {
    "q4_mma_bf16_u32",
    "ps_wb_moe_gu_fp8",
}
lb128_4 = {
    "q4_mma_bf16_q4k", "q4_mma_bf16_q6k", "q4_mma_bf16_q8_0", "q4_mma_bf16_q8s",
    "q4_mma_bf16_q4s4", "q4_dp4a_q4s4_mr8", "q4_dp4a_q4s4", "q4_dp4a_q8s",
    "q4_df_mma_q8s_b8", "q4_df_mma_q4s4_b8", "q4_gdn_scan_warp4",
    "q4_sm90_fp8_gemm_dense_32", "q4_sm90_fp8_gemv_small",
    "q4_sm120_nvfp4_gemm_16", "q4_sm120_nvfp4_gemv_small",
    "q4_sm120_mxfp8_gemm_32", "q4_sm120_mxfp8_gemv_small",
}
lb128_2 = {
    "q4_moe_gu_mma", "q4_moe_dn_mma", "q4_gdn_wy_prep64", "q4_gdn_wy_apply64_mma",
    "q4_mma_bf16_any",
    "q4_sm90_fp8_gemm_dense_128", "q4_sm90_fp8_moe_gu", "q4_sm90_fp8_moe_dn",
    "q4_sm120_nvfp4_gemm_64", "q4_sm120_nvfp4_moe_gu", "q4_sm120_nvfp4_moe_dn",
}
lb256 = {
    "q4_moe_dn_iq2_s_dp4a",
    "q4_hc_combine_norm_q8", "q4_moe_hc_combine_norm",
    "q4_hc_combine_norm_down_q8s", "q4_moe_hc_combine_norm_down_q8s", "q4_hc_up_mix_256",
    "q4_moe_hc_combine_ring",
    "q4_moe_route_fast",
    "q4_moe_dn_combine_1_iq2_s", "q4_moe_dn_combine_1_iq3_xxs",
    "q4_gdn_apply_rank1", "q4_argmax_conf_s2_stop",
    "q4_moe_route_batch", "q4_moe_hist", "q4_moe_scan", "q4_moe_place",
    "ps_wb_moe_dedup_512",
    "q4_attn_prep_qkv", "q4_attn_sk_reduce", "q4_qsa_union4",
    "q4_df_capture_tap", "q4_df_rmsnorm_f32_bf16", "q4_df_embed_block",
    "q4_df_conv_prepare", "q4_df_conv_finish_rmsnorm", "q4_df_swiglu_bf16",
    "q4_df_topk16_s1", "q4_df_topk16_s2",
}
lb256_3 = set()
lb256_2 = {
    "q4_gdn_step_t", "q4_shexp_gu_q4_dp4a", "q4_shexp_gu_q8_0_dp4a",
    "q4_moe_dn_combine_iq2_s", "q4_moe_dn_combine_iq3_xxs", "q4_moe_router_q8s",
    "q4_shexp_gu_q8s_dp4a",
    "q4_moe_dn_iq3_xxs_dp4a", "q4_moe_dn_iq2_xs_dp4a", "q4_moe_dn_q4_dp4a",
    "q4_moe_dn_combine_1_any",
    "q4_hc_sublayer_coop_1",
    "q4_df_swa_split",
    "q4_sm90_fp8_moe_gu_small", "q4_sm90_fp8_moe_dn_small",
    "q4_sm120_nvfp4_moe_gu_small", "q4_sm120_nvfp4_moe_dn_small",
}
lb256_1 = {
    "q4_qsa_flash_tile4", "q4_gdn_fused_1", "q4_df_select_candidates",
    "q4_moe_gu_q4_dp4a", "q4_moe_gu_any_dp4a", "q4_moe_dn_any_dp4a",
    "q4_hc_qsa_prep_coop_1", "q4_hc_moe_coop_1",
    "q4_sm90_fa3_qsa", "q4_sm120_fa4_qsa",
}
lb512_2 = {
    "q4_moe_gu_1_iq2_s_dp4a", "q4_hc_up_mix_t_dp4a", "q4_hc_norm_q8_512",
    "q4_quantize_q8_2048",
}
lb512_1 = {
    "q4_shexp_gu_q4s4_dp4a", "q4_moe_gu_iq2_s_dp4a", "q4_moe_gu_iq3_xxs_dp4a",
    "q4_moe_gu_iq2_xs_dp4a",
}
lb1024_1 = {
    "q4_hc_up_mix_dp4a", "q4_hc_up_mix_t_1",
}
re_fn = re.compile(r'^extern "C" __global__ void (\w+)\(')
out = [
    "#include <stdint.h>\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000\n",
    "#define COAX_DEV_INLINE __forceinline__\n",
    "#else\n",
    "#define COAX_DEV_INLINE inline\n",
    "#endif\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860\n",
    "#define OA_LB(N, M) __launch_bounds__(N, M)\n",
    "#else\n",
    "#define OA_LB(N, M) __launch_bounds__(N, 1)\n",
    "#endif\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200\n",
    "#define OA_LB_GDN __launch_bounds__(256, 2)\n",
    "#else\n",
    "#define OA_LB_GDN __launch_bounds__(256, 1)\n",
    "#endif\n",
]
in_wy_prep = False
for idx, ln in enumerate(lines):
    if (ln.startswith("typedef signed char int8_t;")
        or ln.startswith("typedef unsigned char uint8_t;")
        or ln.startswith("#define INT64_")
        or ln.startswith("#define UINT64_")):
        continue
    if ln.startswith("#define COAX_DEV static __device__ inline"):
        ln = "#define COAX_DEV static __device__ COAX_DEV_INLINE\n"
    elif ln.startswith("static __device__ ") and "COAX_DEV_INLINE" not in ln:
        ln = ln.replace("static __device__ ", "static __device__ COAX_DEV_INLINE ", 1)
    if ln.strip() == "#pragma unroll" and idx + 1 < len(lines) and (" l_dr = " in lines[idx + 1] or " l_pass = " in lines[idx + 1]):
        out.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200\n#pragma unroll 1\n#else\n#pragma unroll\n#endif\n")
        continue
    if "coax_k_q4_gdn_wy_prep64" in ln and ln.rstrip().endswith("{"):
        in_wy_prep = True
    elif in_wy_prep and ln.startswith("}"):
        in_wy_prep = False
    elif in_wy_prep and ln.lstrip().startswith("for ("):
        out.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900\n#pragma unroll 1\n#endif\n")
    m = re_fn.match(ln)
    if m:
        nm = m.group(1)
        if nm in lb32:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(32, 16) void ", 1)
        elif nm in lb32_8:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(32, 8) void ", 1)
        elif nm in lb64:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(64, 16) void ", 1)
        elif nm in lb64_8:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(64, 8) void ", 1)
        elif nm in lb128:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 8) void ", 1)
        elif nm in lb128_6:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 6) void ", 1)
        elif nm in lb128_4:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 4) void ", 1)
        elif nm in lb128_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 2) void ", 1)
        elif nm in lb256:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(256, 4) void ", 1)
        elif nm in lb256_3:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(256, 3) void ", 1)
        elif nm == "q4_hc_gdn_coop_1":
            ln = ln.replace("__global__ void ", "__global__ OA_LB_GDN void ", 1)
        elif nm in lb256_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(256, 2) void ", 1)
        elif nm in lb256_1:
            ln = ln.replace("__global__ void ", "__global__ __launch_bounds__(256, 1) void ", 1)
        elif nm in lb512_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(512, 2) void ", 1)
        elif nm in lb512_1:
            ln = ln.replace("__global__ void ", "__global__ __launch_bounds__(512, 1) void ", 1)
        elif nm in lb1024_1:
            ln = ln.replace("__global__ void ", "__global__ __launch_bounds__(1024, 1) void ", 1)
    if "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ln:
        out.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n")
        out.append(ln)
        out.append("#else\n__trap();\n#endif\n")
    else:
        out.append(ln)
with open(dst_path, "w", encoding="utf-8") as f:
    f.writelines(out)

# Inject Hopper sm_90a hardware PTX specializations (wgmma.mma_async, 2D/3D TMA,
# mbarrier double/triple-buffering, and warp-specialized FlashAttention-3) guarded by
# __CUDA_ARCH__ == 900 && __CUDA_ARCH_FEAT_SM90_ALL so non-Hopper slices keep the pure Coax body.
with open(dst_path, "r", encoding="utf-8") as f:
    full_src = f.read()

sm90_helpers = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OA_SM90A_ENABLED 1
#else
#define OA_SM90A_ENABLED 0
#endif

#if OA_SM90A_ENABLED
static __device__ __forceinline__ uint64_t oa_sm90_desc_64b_k(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t desc = 0;
  desc |= ((uint64_t)(addr & 0x3FFFFu) >> 4);
  desc |= ((uint64_t)(16u >> 4) << 16);
  desc |= ((uint64_t)(512u >> 4) << 32);
  desc |= (2ULL << 62); // SWIZZLE_64B
  return desc;
}

static __device__ __forceinline__ uint64_t oa_sm90_desc_128b_k(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t desc = 0;
  desc |= ((uint64_t)(addr & 0x3FFFFu) >> 4);
  desc |= ((uint64_t)(16u >> 4) << 16);
  desc |= ((uint64_t)(1024u >> 4) << 32);
  desc |= (1ULL << 62); // SWIZZLE_128B
  return desc;
}

static __device__ __forceinline__ uint64_t oa_sm90_desc_128b_mn(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t desc = 0;
  desc |= ((uint64_t)(addr & 0x3FFFFu) >> 4);
  desc |= ((uint64_t)(128u >> 4) << 16);
  desc |= ((uint64_t)(1024u >> 4) << 32);
  desc |= (1ULL << 62); // SWIZZLE_128B
  return desc;
}

static __device__ __forceinline__ void oa_sm90_mbar_init(uint64_t *mbar, uint32_t count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n"
               "fence.proxy.async.shared::cta;\n"
               :: "r"(addr), "r"(count) : "memory");
}

static __device__ __forceinline__ void oa_sm90_mbar_arrive(uint64_t *mbar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

static __device__ __forceinline__ void oa_sm90_mbar_expect_tx(uint64_t *mbar, uint32_t bytes) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(addr), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void oa_sm90_mbar_wait(uint64_t *mbar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
    "{\n.reg .pred P1;\nLAB_OA_WAIT:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra LAB_OA_WAIT;\n}\n"
    :: "r"(addr), "r"(phase) : "memory"
  );
}

static __device__ __forceinline__ void oa_sm90_tma_2d(void *smem_dst, const void *tmap, int c0, int c1, uint64_t *mbar) {
  uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%2, %3}], [%4];\n"
    :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr) : "memory"
  );
}

static __device__ __forceinline__ void oa_sm90_tma_3d(void *smem_dst, const void *tmap, int c0, int c1, int c2, uint64_t *mbar) {
  uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
    "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%2, %3, %4}], [%5];\n"
    :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory"
  );
}

static __device__ __forceinline__ uint16_t oa_sm90_cvt_f32x2_e4m3x2(float a, float b) {
  uint16_t res;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(res) : "f"(a), "f"(b));
  return res;
}

static __device__ __forceinline__ uint32_t oa_sm90_cvt_e4m3x2_f16x2(uint16_t e2) {
  uint32_t res;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(res) : "h"(e2));
  return res;
}

static __device__ __forceinline__ uint16_t oa_sm90_f32_to_f16(float x) {
  uint16_t res;
  asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(res) : "f"(x));
  return res;
}

static __device__ __forceinline__ float oa_sm90_f16_to_f32(uint16_t h) {
  float res;
  asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(res) : "h"(h));
  return res;
}

static __device__ __forceinline__ float oa_sm90_fp8x4_dot(uint32_t w4, uint32_t x4) {
  uint32_t wh0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(w4 & 0xFFFFu));
  uint32_t wh1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(w4 >> 16));
  uint32_t xh0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(x4 & 0xFFFFu));
  uint32_t xh1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(x4 >> 16));
  float s = oa_sm90_f16_to_f32((uint16_t)(wh0 & 0xFFFFu)) * oa_sm90_f16_to_f32((uint16_t)(xh0 & 0xFFFFu));
  s += oa_sm90_f16_to_f32((uint16_t)(wh0 >> 16)) * oa_sm90_f16_to_f32((uint16_t)(xh0 >> 16));
  s += oa_sm90_f16_to_f32((uint16_t)(wh1 & 0xFFFFu)) * oa_sm90_f16_to_f32((uint16_t)(xh1 & 0xFFFFu));
  s += oa_sm90_f16_to_f32((uint16_t)(wh1 >> 16)) * oa_sm90_f16_to_f32((uint16_t)(xh1 >> 16));
  return s;
}

static __device__ __forceinline__ void oa_sm90_decode_e4m3x4(
    uint32_t w4, float sc, float &w0, float &w1, float &w2, float &w3) {
  uint32_t wh0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(w4 & 0xFFFFu));
  uint32_t wh1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(w4 >> 16));
  w0 = oa_sm90_f16_to_f32((uint16_t)(wh0 & 0xFFFFu)) * sc;
  w1 = oa_sm90_f16_to_f32((uint16_t)(wh0 >> 16))     * sc;
  w2 = oa_sm90_f16_to_f32((uint16_t)(wh1 & 0xFFFFu)) * sc;
  w3 = oa_sm90_f16_to_f32((uint16_t)(wh1 >> 16))     * sc;
}

static __device__ __forceinline__ uint32_t oa_sm90_pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

static __device__ __forceinline__ float2 oa_sm90_ldg_f2(const float *p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return __ldg(reinterpret_cast<const float2 *>(p));
  }
  return make_float2(__ldg(&p[0]), __ldg(&p[1]));
}

static __device__ __forceinline__ void oa_sm90_mma_bf16_m16n8k16(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}

static __device__ __forceinline__ void oa_sm90_e4m3_u2_to_a16(
    uint2 u2, float sc, int base_l, int lt, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int sl = base_l + sub16 * 2;
  uint32_t lx = __shfl_sync(0xFFFFFFFFu, u2.x, sl + 0);
  uint32_t ly = __shfl_sync(0xFFFFFFFFu, u2.y, sl + 0);
  uint32_t hx = __shfl_sync(0xFFFFFFFFu, u2.x, sl + 1);
  uint32_t hy = __shfl_sync(0xFFFFFFFFu, u2.y, sl + 1);
  uint16_t e_lo = (uint16_t)((((lt & 2) == 0) ? lx : ly) >> ((lt & 1) * 16));
  uint16_t e_hi = (uint16_t)((((lt & 2) == 0) ? hx : hy) >> ((lt & 1) * 16));
  uint32_t f_lo = oa_sm90_cvt_e4m3x2_f16x2(e_lo);
  uint32_t f_hi = oa_sm90_cvt_e4m3x2_f16x2(e_hi);
  a_lo = oa_sm90_pack_bf16x2(oa_sm90_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm90_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm90_pack_bf16x2(oa_sm90_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm90_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}

static __device__ __forceinline__ void oa_sm90_wgmma_m64n128k32_e4m3(float d[64], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
    "%64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "r"(sd)
  );
}

static __device__ __forceinline__ void oa_sm90_wgmma_m64n32k32_e4m3(float d[16], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(da), "l"(db), "r"(sd)
  );
}

static __device__ __forceinline__ void oa_sm90_wgmma_m64n32k16_f16_nt(float d[16], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(da), "l"(db), "r"(sd)
  );
}

static __device__ __forceinline__ void oa_sm90_wgmma_m64n64k16_f16_nn(float d[32], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "%32, %33, p, 1, 1, 0, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "r"(sd)
  );
}

static __device__ __forceinline__ float oa_sm90_warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

static __device__ __forceinline__ float oa_sm90_warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

static __device__ __forceinline__ float oa_sm90_silu(float x) {
  return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float oa_sm90_sigmoid(float x) {
  return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

static __device__ __forceinline__ float oa_sm90_wht32_lane(float v, int lane) {
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  return v * 0.176776695f; // 1 / sqrt(32)
}
#endif
"""

sm90_replacements = {
"q4_fp8_quantize_act_128": r"""extern "C" __global__ OA_LB(128, 8) void q4_fp8_quantize_act_128(int64_t coax_items, int64_t l_n_tokens, int64_t l_cols, coax_v_f32 l_x_f32, coax_v_u32 l_out_fp8, coax_v_f32 l_out_scales) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 127) != 0) return;
  int tid = (int)threadIdx.x;
  int64_t base = item * 128;
  float v = l_x_f32.data[base + tid];
  if (!isfinite(v)) v = 0.0f;
  float av = fabsf(v);
  __shared__ float sm_v[128];
  __shared__ float sm_wmax[4];
  sm_v[tid] = v;
  float wm = oa_sm90_warp_max(av);
  if ((tid & 31) == 0) sm_wmax[tid >> 5] = wm;
  __syncthreads();
  float mx = fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3]));
  float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f;
  if (tid == 0) l_out_scales.data[item] = sc;
  if (tid < 32) {
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float v0 = sm_v[tid * 4 + 0] * inv;
    float v1 = sm_v[tid * 4 + 1] * inv;
    float v2 = sm_v[tid * 4 + 2] * inv;
    float v3 = sm_v[tid * 4 + 3] * inv;
    uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(v0, v1);
    uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(v2, v3);
    l_out_fp8.data[item * 32 + tid] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_gemm_dense_128": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm90_fp8_gemm_dense_128(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_has_tma, float l_scale_out, int64_t l_add_out, coax_v_u32 l_tmap_w, coax_v_u32 l_tmap_x, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int bm = (int)((item % rtiles) * 64);
  int bn = (int)((item / rtiles) * 128);
  if (bm >= (int)l_rows || bn >= (int)l_n_tokens) return;

  __shared__ __align__(128) uint8_t sm_a[3][64 * 64];
  __shared__ __align__(128) uint8_t sm_b[3][128 * 64];
  __shared__ __align__(8) uint64_t mbar[3];
  __shared__ float sh_sw[64];
  __shared__ float sh_sx[128];

  int tid = (int)threadIdx.x;
  int n_k64 = (int)(l_cols >> 6);
  int n_kb  = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);

  if (l_has_tma != 0 && tid < 3) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  const void *tmap_a = (const void *)l_tmap_w.data;
  const void *tmap_b = (const void *)l_tmap_x.data;
  if (l_has_tma != 0 && tid == 0) {
    for (int s = 0; s < 2 && s < n_k64; s++) {
      oa_sm90_mbar_expect_tx(&mbar[s], 64u * 64u + 128u * 64u);
      oa_sm90_tma_2d(sm_a[s], tmap_a, s * 64, bm, &mbar[s]);
      oa_sm90_tma_2d(sm_b[s], tmap_b, s * 64, bn, &mbar[s]);
    }
  }

  float acc[64];
  float blk[64];
  #pragma unroll
  for (int i = 0; i < 64; i++) { acc[i] = 0.0f; blk[i] = 0.0f; }

  uint32_t phases = 0u;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int kb = 0; kb < n_kb; kb++) {
    if (tid < 64) {
      int rm = bm + tid;
      sh_sw[tid] = (rm < (int)l_rows) ? l_w_scales.data[(int64_t)rm * n_kb + kb] : 0.0f;
    }
    int cn = bn + tid;
    sh_sx[tid] = (cn < (int)l_n_tokens) ? l_x_scales.data[(int64_t)cn * n_kb + kb] : 0.0f;

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int step = kb * 2 + sub;
      int st = step % 3;
      if (l_has_tma != 0) {
        oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
        phases ^= (1u << st);
      } else {
        // Cooperative SWIZZLE_64B fallback load (16B chunks = uint4)
        int k_u32 = step * 16;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int ci = p * 128 + tid;
          int row = ci >> 2;
          int c4 = ci & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int rm = bm + row;
          uint4 v = make_uint4(0, 0, 0, 0);
          if (rm < (int)l_rows) {
            v = *reinterpret_cast<const uint4*>(&l_w_fp8.data[(int64_t)rm * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_a[st][row * 64 + sw_c4 * 16]) = v;
        }
        #pragma unroll
        for (int p = 0; p < 4; p++) {
          int ci = p * 128 + tid;
          int row = ci >> 2;
          int c4 = ci & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int cn2 = bn + row;
          uint4 v = make_uint4(0, 0, 0, 0);
          if (cn2 < (int)l_n_tokens) {
            v = *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)cn2 * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_b[st][row * 64 + sw_c4 * 16]) = v;
        }
        __syncthreads();
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t da = oa_sm90_desc_64b_k(sm_a[st]);
      uint64_t db = oa_sm90_desc_64b_k(sm_b[st]);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da,     db,     (sub == 0) ? 0 : 1);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da + 2, db + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();

      int next_step = step + 2;
      if (l_has_tma != 0 && tid == 0 && next_step < n_k64) {
        int nst = next_step % 3;
        oa_sm90_mbar_expect_tx(&mbar[nst], 64u * 64u + 128u * 64u);
        oa_sm90_tma_2d(sm_a[nst], tmap_a, next_step * 64, bm, &mbar[nst]);
        oa_sm90_tma_2d(sm_b[nst], tmap_b, next_step * 64, bn, &mbar[nst]);
      }
    }

    float sw0 = sh_sw[r0_loc];
    float sw1 = sh_sw[r1_loc];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
      float sx0 = sh_sx[j * 8 + c_base];
      float sx1 = sh_sx[j * 8 + c_base + 1];
      acc[j * 4 + 0] += blk[j * 4 + 0] * (sw0 * sx0);
      acc[j * 4 + 1] += blk[j * 4 + 1] * (sw0 * sx1);
      acc[j * 4 + 2] += blk[j * 4 + 2] * (sw1 * sx0);
      acc[j * 4 + 3] += blk[j * 4 + 3] * (sw1 * sx1);
    }
    __syncthreads();
  }

  int r0 = bm + r0_loc;
  int r1 = bm + r1_loc;
  #pragma unroll
  for (int j = 0; j < 16; j++) {
    int c0 = bn + j * 8 + c_base;
    int c1 = c0 + 1;
    if (r0 < (int)l_rows && c0 < (int)l_n_tokens) {
      float v = acc[j * 4 + 0] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c0 * l_rows + r0] += v;
      else l_out.data[(int64_t)c0 * l_rows + r0] = v;
    }
    if (r0 < (int)l_rows && c1 < (int)l_n_tokens) {
      float v = acc[j * 4 + 1] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c1 * l_rows + r0] += v;
      else l_out.data[(int64_t)c1 * l_rows + r0] = v;
    }
    if (r1 < (int)l_rows && c0 < (int)l_n_tokens) {
      float v = acc[j * 4 + 2] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c0 * l_rows + r1] += v;
      else l_out.data[(int64_t)c0 * l_rows + r1] = v;
    }
    if (r1 < (int)l_rows && c1 < (int)l_n_tokens) {
      float v = acc[j * 4 + 3] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c1 * l_rows + r1] += v;
      else l_out.data[(int64_t)c1 * l_rows + r1] = v;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_gemm_dense_32": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm90_fp8_gemm_dense_32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_has_tma, float l_scale_out, int64_t l_add_out, coax_v_u32 l_tmap_w, coax_v_u32 l_tmap_x, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int bm = (int)((item % rtiles) * 64);
  int bn = (int)((item / rtiles) * 32);
  if (bm >= (int)l_rows || bn >= (int)l_n_tokens) return;

  __shared__ __align__(128) uint8_t sm_a[3][64 * 64];
  __shared__ __align__(128) uint8_t sm_b[3][32 * 64];
  __shared__ __align__(8) uint64_t mbar[3];
  __shared__ float sh_sw[64];
  __shared__ float sh_sx[32];

  int tid = (int)threadIdx.x;
  int n_k64 = (int)(l_cols >> 6);
  int n_kb  = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);

  if (l_has_tma != 0 && tid < 3) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  const void *tmap_a = (const void *)l_tmap_w.data;
  const void *tmap_b = (const void *)l_tmap_x.data;
  if (l_has_tma != 0 && tid == 0) {
    for (int s = 0; s < 2 && s < n_k64; s++) {
      oa_sm90_mbar_expect_tx(&mbar[s], 64u * 64u + 32u * 64u);
      oa_sm90_tma_2d(sm_a[s], tmap_a, s * 64, bm, &mbar[s]);
      oa_sm90_tma_2d(sm_b[s], tmap_b, s * 64, bn, &mbar[s]);
    }
  }

  float acc[16];
  float blk[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; blk[i] = 0.0f; }

  uint32_t phases = 0u;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int kb = 0; kb < n_kb; kb++) {
    if (tid < 64) {
      int rm = bm + tid;
      sh_sw[tid] = (rm < (int)l_rows) ? l_w_scales.data[(int64_t)rm * n_kb + kb] : 0.0f;
    }
    if (tid < 32) {
      int cn = bn + tid;
      sh_sx[tid] = (cn < (int)l_n_tokens) ? l_x_scales.data[(int64_t)cn * n_kb + kb] : 0.0f;
    }

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int step = kb * 2 + sub;
      int st = step % 3;
      if (l_has_tma != 0) {
        oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
        phases ^= (1u << st);
      } else {
        int k_u32 = step * 16;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int ci = p * 128 + tid;
          int row = ci >> 2;
          int c4 = ci & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int rm = bm + row;
          uint4 v = make_uint4(0, 0, 0, 0);
          if (rm < (int)l_rows) {
            v = *reinterpret_cast<const uint4*>(&l_w_fp8.data[(int64_t)rm * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_a[st][row * 64 + sw_c4 * 16]) = v;
        }
        {
          int row = tid >> 2;
          int c4 = tid & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int cn2 = bn + row;
          uint4 v = make_uint4(0, 0, 0, 0);
          if (cn2 < (int)l_n_tokens) {
            v = *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)cn2 * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_b[st][row * 64 + sw_c4 * 16]) = v;
        }
        __syncthreads();
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t da = oa_sm90_desc_64b_k(sm_a[st]);
      uint64_t db = oa_sm90_desc_64b_k(sm_b[st]);
      oa_sm90_wgmma_m64n32k32_e4m3(blk, da,     db,     (sub == 0) ? 0 : 1);
      oa_sm90_wgmma_m64n32k32_e4m3(blk, da + 2, db + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();

      int next_step = step + 2;
      if (l_has_tma != 0 && tid == 0 && next_step < n_k64) {
        int nst = next_step % 3;
        oa_sm90_mbar_expect_tx(&mbar[nst], 64u * 64u + 32u * 64u);
        oa_sm90_tma_2d(sm_a[nst], tmap_a, next_step * 64, bm, &mbar[nst]);
        oa_sm90_tma_2d(sm_b[nst], tmap_b, next_step * 64, bn, &mbar[nst]);
      }
    }

    float sw0 = sh_sw[r0_loc];
    float sw1 = sh_sw[r1_loc];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      float sx0 = sh_sx[j * 8 + c_base];
      float sx1 = sh_sx[j * 8 + c_base + 1];
      acc[j * 4 + 0] += blk[j * 4 + 0] * (sw0 * sx0);
      acc[j * 4 + 1] += blk[j * 4 + 1] * (sw0 * sx1);
      acc[j * 4 + 2] += blk[j * 4 + 2] * (sw1 * sx0);
      acc[j * 4 + 3] += blk[j * 4 + 3] * (sw1 * sx1);
    }
    __syncthreads();
  }

  int r0 = bm + r0_loc;
  int r1 = bm + r1_loc;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int c0 = bn + j * 8 + c_base;
    int c1 = c0 + 1;
    if (r0 < (int)l_rows && c0 < (int)l_n_tokens) {
      float v = acc[j * 4 + 0] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c0 * l_rows + r0] += v;
      else l_out.data[(int64_t)c0 * l_rows + r0] = v;
    }
    if (r0 < (int)l_rows && c1 < (int)l_n_tokens) {
      float v = acc[j * 4 + 1] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c1 * l_rows + r0] += v;
      else l_out.data[(int64_t)c1 * l_rows + r0] = v;
    }
    if (r1 < (int)l_rows && c0 < (int)l_n_tokens) {
      float v = acc[j * 4 + 2] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c0 * l_rows + r1] += v;
      else l_out.data[(int64_t)c0 * l_rows + r1] = v;
    }
    if (r1 < (int)l_rows && c1 < (int)l_n_tokens) {
      float v = acc[j * 4 + 3] * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)c1 * l_rows + r1] += v;
      else l_out.data[(int64_t)c1 * l_rows + r1] = v;
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_gemv_small": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm90_fp8_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;
  int n_kb   = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);
  int n_blk32 = (int)(l_cols >> 5);

  if (l_x_scales.count == l_n_tokens * l_cols) {
    const int split_k4 = (l_rows <= 16384) ? 1 : 0;
    const int half_m   = (l_rows <= 4096) ? 1 : 0;
    int64_t r0 = split_k4 ? (half_m ? (item * 8) : (item * 16)) : (item * 64 + warp * 16);
    int64_t rl = r0 + g;
    int64_t rh = half_m ? l_rows : (rl + 8);
    const uint2 *w2_l = (rl < l_rows) ? reinterpret_cast<const uint2 *>(l_w_fp8.data + rl * qwords) : nullptr;
    const uint2 *w2_h = (rh < l_rows) ? reinterpret_cast<const uint2 *>(l_w_fp8.data + rh * qwords) : nullptr;
    const float *sc_l = (rl < l_rows) ? (l_w_scales.data + rl * n_kb) : nullptr;
    const float *sc_h = (rh < l_rows) ? (l_w_scales.data + rh * n_kb) : nullptr;
    int k_start = split_k4 ? warp : 0;
    int k_step  = split_k4 ? 4 : 1;
    __shared__ float sm_red[4][32][4];

    for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
      int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
      const float *xp_g = (g < nt) ? (l_x_scales.data + (t0 + g) * l_cols) : nullptr;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

      for (int blk32 = k_start; blk32 < n_blk32; blk32 += k_step) {
        int kb = blk32 >> 2;
        float sl = (sc_l != nullptr) ? __ldg(&sc_l[kb]) : 0.0f;
        float sh = (sc_h != nullptr) ? __ldg(&sc_h[kb]) : 0.0f;
        uint2 ul = (w2_l != nullptr) ? __ldg(&w2_l[blk32 * 4 + lt]) : make_uint2(0u, 0u);
        uint2 uh = (w2_h != nullptr) ? __ldg(&w2_h[blk32 * 4 + lt]) : make_uint2(0u, 0u);
        uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
        if (xp_g != nullptr) {
          int c0_col = blk32 * 32 + lt * 2;
          float2 f0 = oa_sm90_ldg_f2(xp_g + c0_col);
          float2 f1 = oa_sm90_ldg_f2(xp_g + c0_col + 8);
          float2 f2 = oa_sm90_ldg_f2(xp_g + c0_col + 16);
          float2 f3 = oa_sm90_ldg_f2(xp_g + c0_col + 24);
          b0a = oa_sm90_pack_bf16x2(f0.x, f0.y);
          b1a = oa_sm90_pack_bf16x2(f1.x, f1.y);
          b0b = oa_sm90_pack_bf16x2(f2.x, f2.y);
          b1b = oa_sm90_pack_bf16x2(f3.x, f3.y);
        }
        uint32_t a0, a2, a1, a3;
        oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 0, a0, a2);
        oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 0, a1, a3);
        oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
        oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 1, a0, a2);
        oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 1, a1, a3);
        oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
      }

      if (split_k4) {
        sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1;
        sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
        __syncthreads();
        if (warp == 0) {
          c0 = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0];
          c1 = ((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1];
          c2 = ((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2];
          c3 = ((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3];
          int tk0 = lt * 2, tk1 = tk0 + 1;
          if (rl < l_rows) {
            if (tk0 < nt) { float v = c0 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
            if (tk1 < nt) { float v = c1 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
          }
          if (rh < l_rows) {
            if (tk0 < nt) { float v = c2 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
            if (tk1 < nt) { float v = c3 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
          }
        }
        if (t0 + 8 < l_n_tokens) __syncthreads();
      } else {
        int tk0 = lt * 2, tk1 = tk0 + 1;
        if (rl < l_rows) {
          if (tk0 < nt) { float v = c0 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
          if (tk1 < nt) { float v = c1 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
        }
        if (rh < l_rows) {
          if (tk0 < nt) { float v = c2 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
          if (tk1 < nt) { float v = c3 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
        }
      }
    }
    return;
  }

  int64_t r_step_cta = (l_rows <= 16384) ? 16 : 64;
  for (int64_t r = item * r_step_cta + warp; r < item * r_step_cta + r_step_cta && r < l_rows; r += 4) {
    const uint32_t *wr = l_w_fp8.data + r * qwords;
    const float    *sr = l_w_scales.data + r * n_kb;
    for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
      int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const uint32_t *xb = l_x_fp8.data + t0 * qwords;
      const float    *xs = l_x_scales.data + t0 * n_kb;
      for (int kb = 0; kb < n_kb; kb++) {
        int ko = kb * 32 + lane;
        float w0, w1, w2, w3;
        oa_sm90_decode_e4m3x4(wr[ko], sr[kb], w0, w1, w2, w3);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nt) {
            float x0, x1, x2, x3;
            oa_sm90_decode_e4m3x4(xb[(int64_t)k * qwords + ko], xs[(int64_t)k * n_kb + kb], x0, x1, x2, x3);
            acc[k] = __fmaf_rn(w3, x3, __fmaf_rn(w2, x2, __fmaf_rn(w1, x1, __fmaf_rn(w0, x0, acc[k]))));
          }
        }
      }
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nt) {
          float tot = oa_sm90_warp_sum(acc[k]);
          if (lane == 0) {
            float val = tot * l_scale_out;
            if (l_add_out != 0) l_out.data[(t0 + k) * l_rows + r] += val;
            else l_out.data[(t0 + k) * l_rows + r] = val;
          }
        }
      }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_gu": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm90_fp8_moe_gu(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, int64_t l_has_tma, coax_v_u32 l_tmap_g, coax_v_u32 l_tmap_u, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  int64_t rtiles = (l_n_ff_exp + 63) >> 6;
  int64_t act_idx = item / rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[1]) return;
  int r0 = (int)((item % rtiles) * 64);

  uint32_t pack = l_mma_tiles.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce_raw = (int)(pack & 63u);
  int ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);

  __shared__ __align__(128) uint8_t sm_g[2][64 * 64];
  __shared__ __align__(128) uint8_t sm_u[2][64 * 64];
  __shared__ __align__(128) uint8_t sm_x[2][32 * 64];
  __shared__ __align__(8) uint64_t mbar[2];
  __shared__ float sh_sg[64];
  __shared__ float sh_su[64];
  __shared__ float sh_sx[32];
  __shared__ int sh_tok[32];

  int tid = (int)threadIdx.x;
  if (tid < 32) sh_tok[tid] = (tid < ce) ? (int)l_gather_tok.data[off + tid] : -1;
  if (l_has_tma != 0 && tid < 2) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  int n_k64  = (int)(l_n_embd >> 6);
  int n_kb   = (int)(l_n_embd >> 7);
  int qwords = (int)(l_n_embd >> 2);
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = (int64_t)exp_id * exp_rows_g;
  int64_t u_base = (l_merged_gu != 0) ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
  int u_r0_tma   = (l_merged_gu != 0) ? (r0 + (int)l_n_ff_exp) : r0;
  const void *tmap_g = (const void *)l_tmap_g.data;
  const void *tmap_u = (l_merged_gu != 0) ? tmap_g : (const void *)l_tmap_u.data;
  const uint32_t *u_fp8_p = (l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data;
  const float    *u_sc_p  = (l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data;

  if (l_has_tma != 0 && tid == 0 && n_k64 > 0) {
    oa_sm90_mbar_expect_tx(&mbar[0], 2u * 64u * 64u);
    oa_sm90_tma_3d(sm_g[0], tmap_g, 0, r0,       exp_id, &mbar[0]);
    oa_sm90_tma_3d(sm_u[0], tmap_u, 0, u_r0_tma, exp_id, &mbar[0]);
  }

  float acc_g[16], acc_u[16], blk_g[16], blk_u[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; blk_g[i] = 0.0f; blk_u[i] = 0.0f; }

  uint32_t phases = 0u;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int kb = 0; kb < n_kb; kb++) {
    if (tid < 64) {
      int rm = r0 + tid;
      sh_sg[tid] = (rm < (int)l_n_ff_exp) ? l_gate_scales.data[(g_base + rm) * n_kb + kb] : 0.0f;
      sh_su[tid] = (rm < (int)l_n_ff_exp) ? u_sc_p[(u_base + rm) * n_kb + kb] : 0.0f;
    }
    if (tid < 32) {
      int ti = sh_tok[tid];
      sh_sx[tid] = (ti >= 0) ? l_x_scales.data[(int64_t)ti * n_kb + kb] : 0.0f;
    }

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int step = kb * 2 + sub;
      int st = step & 1;
      int k_u32 = step * 16;
      // Gather X_fp8[sh_tok[0..ce-1], k..k+63] into SWIZZLE_64B sm_x[st] (1 uint4 per thread!)
      {
        int row = tid >> 2;
        int c4 = tid & 3;
        int sw_c4 = c4 ^ ((row >> 1) & 3);
        int ti = sh_tok[row];
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (ti >= 0) {
          xv = *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)ti * qwords + k_u32 + c4 * 4]);
        }
        *reinterpret_cast<uint4*>(&sm_x[st][row * 64 + sw_c4 * 16]) = xv;
      }
      if (l_has_tma != 0) {
        oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
        phases ^= (1u << st);
        __syncthreads();
      } else {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int ci = p * 128 + tid;
          int row = ci >> 2;
          int c4 = ci & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int rm = r0 + row;
          uint4 gv = make_uint4(0, 0, 0, 0);
          uint4 uv = make_uint4(0, 0, 0, 0);
          if (rm < (int)l_n_ff_exp) {
            gv = *reinterpret_cast<const uint4*>(&l_gate_fp8.data[(g_base + rm) * qwords + k_u32 + c4 * 4]);
            uv = *reinterpret_cast<const uint4*>(&u_fp8_p[(u_base + rm) * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_g[st][row * 64 + sw_c4 * 16]) = gv;
          *reinterpret_cast<uint4*>(&sm_u[st][row * 64 + sw_c4 * 16]) = uv;
        }
        __syncthreads();
      }

      // Issue next TMA stage while WGMMA runs on current stage!
      int next_step = step + 1;
      if (l_has_tma != 0 && tid == 0 && next_step < n_k64) {
        int nst = next_step & 1;
        oa_sm90_mbar_expect_tx(&mbar[nst], 2u * 64u * 64u);
        oa_sm90_tma_3d(sm_g[nst], tmap_g, next_step * 64, r0,       exp_id, &mbar[nst]);
        oa_sm90_tma_3d(sm_u[nst], tmap_u, next_step * 64, u_r0_tma, exp_id, &mbar[nst]);
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t dg = oa_sm90_desc_64b_k(sm_g[st]);
      uint64_t du = oa_sm90_desc_64b_k(sm_u[st]);
      uint64_t dx = oa_sm90_desc_64b_k(sm_x[st]);
      oa_sm90_wgmma_m64n32k32_e4m3(blk_g, dg,     dx,     (sub == 0) ? 0 : 1);
      oa_sm90_wgmma_m64n32k32_e4m3(blk_g, dg + 2, dx + 2, 1);
      oa_sm90_wgmma_m64n32k32_e4m3(blk_u, du,     dx,     (sub == 0) ? 0 : 1);
      oa_sm90_wgmma_m64n32k32_e4m3(blk_u, du + 2, dx + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
    }

    float sg0 = sh_sg[r0_loc], sg1 = sh_sg[r1_loc];
    float su0 = sh_su[r0_loc], su1 = sh_su[r1_loc];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      float sx0 = sh_sx[j * 8 + c_base];
      float sx1 = sh_sx[j * 8 + c_base + 1];
      acc_g[j * 4 + 0] += blk_g[j * 4 + 0] * (sg0 * sx0);
      acc_g[j * 4 + 1] += blk_g[j * 4 + 1] * (sg0 * sx1);
      acc_g[j * 4 + 2] += blk_g[j * 4 + 2] * (sg1 * sx0);
      acc_g[j * 4 + 3] += blk_g[j * 4 + 3] * (sg1 * sx1);
      acc_u[j * 4 + 0] += blk_u[j * 4 + 0] * (su0 * sx0);
      acc_u[j * 4 + 1] += blk_u[j * 4 + 1] * (su0 * sx1);
      acc_u[j * 4 + 2] += blk_u[j * 4 + 2] * (su1 * sx0);
      acc_u[j * 4 + 3] += blk_u[j * 4 + 3] * (su1 * sx1);
    }
    __syncthreads();
  }

  int rl = r0 + r0_loc;
  int rh = r0 + r1_loc;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int tk0 = j * 8 + c_base;
    int tk1 = tk0 + 1;
    if (rl < (int)l_n_ff_exp) {
      if (tk0 < ce) l_swiglu_out.data[(int64_t)(off + tk0) * l_n_ff_exp + rl] = oa_sm90_silu(acc_g[j * 4 + 0]) * acc_u[j * 4 + 0];
      if (tk1 < ce) l_swiglu_out.data[(int64_t)(off + tk1) * l_n_ff_exp + rl] = oa_sm90_silu(acc_g[j * 4 + 1]) * acc_u[j * 4 + 1];
    }
    if (rh < (int)l_n_ff_exp) {
      if (tk0 < ce) l_swiglu_out.data[(int64_t)(off + tk0) * l_n_ff_exp + rh] = oa_sm90_silu(acc_g[j * 4 + 2]) * acc_u[j * 4 + 2];
      if (tk1 < ce) l_swiglu_out.data[(int64_t)(off + tk1) * l_n_ff_exp + rh] = oa_sm90_silu(acc_g[j * 4 + 3]) * acc_u[j * 4 + 3];
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_dn": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm90_fp8_moe_dn(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_has_tma, coax_v_u32 l_tmap_d, coax_v_u32 l_tmap_h, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_fp8, coax_v_f32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  int64_t rtiles = (l_n_embd + 63) >> 6;
  int64_t act_idx = item / rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[1]) return;
  int r0 = (int)((item % rtiles) * 64);

  uint32_t pack = l_mma_tiles.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce_raw = (int)(pack & 63u);
  int ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);

  __shared__ __align__(128) uint8_t sm_d[2][64 * 64];
  __shared__ __align__(128) uint8_t sm_h[2][32 * 64];
  __shared__ __align__(8) uint64_t mbar[2];
  __shared__ float sh_sd[64];
  __shared__ float sh_sh[32];

  int tid = (int)threadIdx.x;
  int n_k64  = (int)(l_n_ff_exp >> 6);
  int n_kb   = (int)(l_n_ff_exp >> 7);
  int qwords = (int)(l_n_ff_exp >> 2);
  int64_t d_base = (int64_t)exp_id * l_n_embd;

  if (l_has_tma != 0 && tid < 2) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  const void *tmap_d = (const void *)l_tmap_d.data;
  const void *tmap_h = (const void *)l_tmap_h.data;
  int h_tma = (l_has_tma >= 2) ? 1 : 0;

  if (l_has_tma != 0 && tid == 0 && n_k64 > 0) {
    oa_sm90_mbar_expect_tx(&mbar[0], 64u * 64u + (h_tma ? 32u * 64u : 0u));
    oa_sm90_tma_3d(sm_d[0], tmap_d, 0, r0, exp_id, &mbar[0]);
    if (h_tma) oa_sm90_tma_2d(sm_h[0], tmap_h, 0, off, &mbar[0]);
  }

  float acc[16], blk[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) { acc[i] = 0.0f; blk[i] = 0.0f; }

  uint32_t phases = 0u;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int kb = 0; kb < n_kb; kb++) {
    if (tid < 64) {
      int rm = r0 + tid;
      sh_sd[tid] = (rm < (int)l_n_embd) ? l_down_scales.data[(d_base + rm) * n_kb + kb] : 0.0f;
    }
    if (tid < 32) {
      sh_sh[tid] = (tid < ce) ? l_h_scales.data[(int64_t)(off + tid) * n_kb + kb] : 0.0f;
    }

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
      int step = kb * 2 + sub;
      int st = step & 1;
      int k_u32 = step * 16;
      if (!h_tma) {
        int row = tid >> 2;
        int c4 = tid & 3;
        int sw_c4 = c4 ^ ((row >> 1) & 3);
        uint4 hv = make_uint4(0, 0, 0, 0);
        if (row < ce) {
          hv = *reinterpret_cast<const uint4*>(&l_h_fp8.data[(int64_t)(off + row) * qwords + k_u32 + c4 * 4]);
        }
        *reinterpret_cast<uint4*>(&sm_h[st][row * 64 + sw_c4 * 16]) = hv;
      }
      if (l_has_tma != 0) {
        oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
        phases ^= (1u << st);
        __syncthreads();
      } else {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int ci = p * 128 + tid;
          int row = ci >> 2;
          int c4 = ci & 3;
          int sw_c4 = c4 ^ ((row >> 1) & 3);
          int rm = r0 + row;
          uint4 dv = make_uint4(0, 0, 0, 0);
          if (rm < (int)l_n_embd) {
            dv = *reinterpret_cast<const uint4*>(&l_down_fp8.data[(d_base + rm) * qwords + k_u32 + c4 * 4]);
          }
          *reinterpret_cast<uint4*>(&sm_d[st][row * 64 + sw_c4 * 16]) = dv;
        }
        __syncthreads();
      }

      int next_step = step + 1;
      if (l_has_tma != 0 && tid == 0 && next_step < n_k64) {
        int nst = next_step & 1;
        oa_sm90_mbar_expect_tx(&mbar[nst], 64u * 64u + (h_tma ? 32u * 64u : 0u));
        oa_sm90_tma_3d(sm_d[nst], tmap_d, next_step * 64, r0, exp_id, &mbar[nst]);
        if (h_tma) oa_sm90_tma_2d(sm_h[nst], tmap_h, next_step * 64, off, &mbar[nst]);
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t dd = oa_sm90_desc_64b_k(sm_d[st]);
      uint64_t dh = oa_sm90_desc_64b_k(sm_h[st]);
      oa_sm90_wgmma_m64n32k32_e4m3(blk, dd,     dh,     (sub == 0) ? 0 : 1);
      oa_sm90_wgmma_m64n32k32_e4m3(blk, dd + 2, dh + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
    }

    float sd0 = sh_sd[r0_loc], sd1 = sh_sd[r1_loc];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      float sh0 = sh_sh[j * 8 + c_base];
      float sh1 = sh_sh[j * 8 + c_base + 1];
      acc[j * 4 + 0] += blk[j * 4 + 0] * (sd0 * sh0);
      acc[j * 4 + 1] += blk[j * 4 + 1] * (sd0 * sh1);
      acc[j * 4 + 2] += blk[j * 4 + 2] * (sd1 * sh0);
      acc[j * 4 + 3] += blk[j * 4 + 3] * (sd1 * sh1);
    }
    __syncthreads();
  }

  int rl = r0 + r0_loc;
  int rh = r0 + r1_loc;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int tk0 = j * 8 + c_base;
    int tk1 = tk0 + 1;
    if (rl < (int)l_n_embd) {
      if (tk0 < ce) { int64_t dst = (int64_t)l_scatter_slot.data[off + tk0]; l_moe_slot_out.data[dst * l_n_embd + rl] = acc[j * 4 + 0]; }
      if (tk1 < ce) { int64_t dst = (int64_t)l_scatter_slot.data[off + tk1]; l_moe_slot_out.data[dst * l_n_embd + rl] = acc[j * 4 + 1]; }
    }
    if (rh < (int)l_n_embd) {
      if (tk0 < ce) { int64_t dst = (int64_t)l_scatter_slot.data[off + tk0]; l_moe_slot_out.data[dst * l_n_embd + rh] = acc[j * 4 + 2]; }
      if (tk1 < ce) { int64_t dst = (int64_t)l_scatter_slot.data[off + tk1]; l_moe_slot_out.data[dst * l_n_embd + rh] = acc[j * 4 + 3]; }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_gu_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_gu_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  int64_t rtiles = (l_n_ff_exp + 7) >> 3;
  int64_t act_idx = item / rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;
  int r0 = (int)((item % rtiles) * 8);
  int warp = (int)(threadIdx.x >> 5);
  int lane = (int)(threadIdx.x & 31);
  int r = r0 + warp;
  if (r >= (int)l_n_ff_exp) return;

  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce     = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int n_kb   = (int)(l_n_embd >> 7);
  int qwords = (int)(l_n_embd >> 2);
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_row = (int64_t)exp_id * exp_rows_g + r;
  int64_t u_row = (l_merged_gu != 0) ? (g_row + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp + r);
  const uint32_t *g_fp8_r = l_gate_fp8.data + g_row * qwords;
  const float    *g_sc_r  = l_gate_scales.data + g_row * n_kb;
  const uint32_t *u_fp8_r = ((l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data) + u_row * qwords;
  const float    *u_sc_r  = ((l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data) + u_row * n_kb;

  if (ce == 1) {
    int64_t ti = (int64_t)l_gather_tok.data[off];
    float pg = 0.0f, pu = 0.0f;
    const uint32_t *xr = l_x_fp8.data + ti * qwords;
    const float    *xs = l_x_scales.data + ti * n_kb;
    for (int kb = 0; kb < n_kb; kb++) {
      float sx = xs[kb];
      float sg = g_sc_r[kb];
      float su = u_sc_r[kb];
      int ko = kb * 32 + lane;
      uint32_t xw = xr[ko];
      uint32_t gw = g_fp8_r[ko];
      uint32_t uw = u_fp8_r[ko];
      pg += oa_sm90_fp8x4_dot(gw, xw) * (sg * sx);
      pu += oa_sm90_fp8x4_dot(uw, xw) * (su * sx);
    }
    float tg = oa_sm90_warp_sum(pg);
    float tu = oa_sm90_warp_sum(pu);
    if (lane == 0) l_swiglu_out.data[(int64_t)off * l_n_ff_exp + r] = oa_sm90_silu(tg) * tu;
    return;
  }

  /* Single HBM read of W_gate + W_up across ALL ce <= 8 sharing tokens (0-ULP bit-exact vs T=1!). */
  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    int ti[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) ti[k] = (k < nt) ? (int)l_gather_tok.data[off + t0 + k] : 0;
    float pg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float pu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = 0; kb < n_kb; kb++) {
      float sg = g_sc_r[kb];
      float su = u_sc_r[kb];
      int ko = kb * 32 + lane;
      uint32_t gw = g_fp8_r[ko];
      uint32_t uw = u_fp8_r[ko];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nt) {
          float sx = l_x_scales.data[(int64_t)ti[k] * n_kb + kb];
          uint32_t xw = l_x_fp8.data[(int64_t)ti[k] * qwords + ko];
          pg[k] += oa_sm90_fp8x4_dot(gw, xw) * (sg * sx);
          pu[k] += oa_sm90_fp8x4_dot(uw, xw) * (su * sx);
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nt) {
        float tg = oa_sm90_warp_sum(pg[k]);
        float tu = oa_sm90_warp_sum(pu[k]);
        if (lane == 0) l_swiglu_out.data[(int64_t)(off + t0 + k) * l_n_ff_exp + r] = oa_sm90_silu(tg) * tu;
      }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_dn_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_dn_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_fp8, coax_v_f32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  int64_t rtiles = (l_n_embd + 7) >> 3;
  int64_t act_idx = item / rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;
  int r0 = (int)((item % rtiles) * 8);
  int warp = (int)(threadIdx.x >> 5);
  int lane = (int)(threadIdx.x & 31);
  int r = r0 + warp;
  if (r >= (int)l_n_embd) return;

  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce     = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int n_kb   = (int)(l_n_ff_exp >> 7);
  int qwords = (int)(l_n_ff_exp >> 2);
  int64_t d_row = (int64_t)exp_id * l_n_embd + r;
  const uint32_t *d_fp8_r = l_down_fp8.data + d_row * qwords;
  const float    *d_sc_r  = l_down_scales.data + d_row * n_kb;

  if (ce == 1) {
    float p = 0.0f;
    const uint32_t *hr = l_h_fp8.data + (int64_t)off * qwords;
    const float    *hs = l_h_scales.data + (int64_t)off * n_kb;
    for (int kb = 0; kb < n_kb; kb++) {
      float sd = d_sc_r[kb];
      float sh = hs[kb];
      int ko = kb * 32 + lane;
      uint32_t dw = d_fp8_r[ko];
      uint32_t hw = hr[ko];
      p += oa_sm90_fp8x4_dot(dw, hw) * (sd * sh);
    }
    float tot = oa_sm90_warp_sum(p);
    if (lane == 0) {
      int64_t dst = (int64_t)l_scatter_slot.data[off];
      l_moe_slot_out.data[dst * l_n_embd + r] = tot;
    }
    return;
  }

  /* Single HBM read of W_down across ALL ce <= 8 sharing tokens (0-ULP bit-exact vs T=1!). */
  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    float p[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t *hb = l_h_fp8.data + (int64_t)(off + t0) * qwords;
    const float    *hs = l_h_scales.data + (int64_t)(off + t0) * n_kb;
    for (int kb = 0; kb < n_kb; kb++) {
      float sd = d_sc_r[kb];
      int ko = kb * 32 + lane;
      uint32_t dw = d_fp8_r[ko];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nt) {
          float sh = hs[(int64_t)k * n_kb + kb];
          uint32_t hw = hb[(int64_t)k * qwords + ko];
          p[k] += oa_sm90_fp8x4_dot(dw, hw) * (sd * sh);
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nt) {
        float tot = oa_sm90_warp_sum(p[k]);
        if (lane == 0) {
          int64_t dst = (int64_t)l_scatter_slot.data[off + t0 + k];
          l_moe_slot_out.data[dst * l_n_embd + r] = tot;
        }
      }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"ps_wb_moe_gu_fp8": r"""extern "C" __global__ OA_LB(128, 6) void ps_wb_moe_gu_fp8(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_f32 l_x_f32, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  int rtiles = (int)((l_n_ff_exp + 15) >> 4);
  int act_idx = (int)(item / rtiles);
  if (act_idx >= l_n_active_in.data[0]) return;
  int r_cta = (int)(item % rtiles) * 16;
  if (r_cta >= (int)l_n_ff_exp) return;

  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;

  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce     = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int n_kb    = (int)(l_n_embd >> 7);
  int qwords  = (int)(l_n_embd >> 2);
  int n_blk32 = (int)(l_n_embd >> 5);
  int rl = r_cta + g;
  int rh = rl + 8;
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = (int64_t)exp_id * exp_rows_g;
  int64_t u_base = (l_merged_gu != 0) ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
  const uint32_t *u_fp8_ptr = (l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data;
  const float    *u_sc_ptr  = (l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data;

  const uint2 *gw2_l = (rl < (int)l_n_ff_exp) ? reinterpret_cast<const uint2 *>(l_gate_fp8.data + (g_base + rl) * qwords) : nullptr;
  const uint2 *gw2_h = (rh < (int)l_n_ff_exp) ? reinterpret_cast<const uint2 *>(l_gate_fp8.data + (g_base + rh) * qwords) : nullptr;
  const float *gsc_l = (rl < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rl) * n_kb) : nullptr;
  const float *gsc_h = (rh < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rh) * n_kb) : nullptr;
  const uint2 *uw2_l = (rl < (int)l_n_ff_exp) ? reinterpret_cast<const uint2 *>(u_fp8_ptr + (u_base + rl) * qwords) : nullptr;
  const uint2 *uw2_h = (rh < (int)l_n_ff_exp) ? reinterpret_cast<const uint2 *>(u_fp8_ptr + (u_base + rh) * qwords) : nullptr;
  const float *usc_l = (rl < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rl) * n_kb) : nullptr;
  const float *usc_h = (rh < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rh) * n_kb) : nullptr;

  __shared__ float sm_red[4][32][8];

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    const float *xp_g = (g < nt) ? (l_x_f32.data + (int64_t)l_gather_tok.data[off + t0 + g] * l_n_embd) : nullptr;
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    for (int blk32 = warp; blk32 < n_blk32; blk32 += 4) {
      int kb = blk32 >> 2;
      float gsl = (gsc_l != nullptr) ? __ldg(&gsc_l[kb]) : 0.0f;
      float gsh = (gsc_h != nullptr) ? __ldg(&gsc_h[kb]) : 0.0f;
      float usl = (usc_l != nullptr) ? __ldg(&usc_l[kb]) : 0.0f;
      float ush = (usc_h != nullptr) ? __ldg(&usc_h[kb]) : 0.0f;
      uint2 gul = (gw2_l != nullptr) ? __ldg(&gw2_l[blk32 * 4 + lt]) : make_uint2(0u, 0u);
      uint2 guh = (gw2_h != nullptr) ? __ldg(&gw2_h[blk32 * 4 + lt]) : make_uint2(0u, 0u);
      uint2 uul = (uw2_l != nullptr) ? __ldg(&uw2_l[blk32 * 4 + lt]) : make_uint2(0u, 0u);
      uint2 uuh = (uw2_h != nullptr) ? __ldg(&uw2_h[blk32 * 4 + lt]) : make_uint2(0u, 0u);

      uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
      if (xp_g != nullptr) {
        int c0_col = blk32 * 32 + lt * 2;
        float2 f0 = oa_sm90_ldg_f2(xp_g + c0_col);
        float2 f1 = oa_sm90_ldg_f2(xp_g + c0_col + 8);
        float2 f2 = oa_sm90_ldg_f2(xp_g + c0_col + 16);
        float2 f3 = oa_sm90_ldg_f2(xp_g + c0_col + 24);
        b0a = oa_sm90_pack_bf16x2(f0.x, f0.y);
        b1a = oa_sm90_pack_bf16x2(f1.x, f1.y);
        b0b = oa_sm90_pack_bf16x2(f2.x, f2.y);
        b1b = oa_sm90_pack_bf16x2(f3.x, f3.y);
      }
      uint32_t a0, a2, a1, a3;
      oa_sm90_e4m3_u2_to_a16(gul, gsl, base_l, lt, 0, a0, a2);
      oa_sm90_e4m3_u2_to_a16(guh, gsh, base_l, lt, 0, a1, a3);
      oa_sm90_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0a, b1a);
      oa_sm90_e4m3_u2_to_a16(uul, usl, base_l, lt, 0, a0, a2);
      oa_sm90_e4m3_u2_to_a16(uuh, ush, base_l, lt, 0, a1, a3);
      oa_sm90_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0a, b1a);

      oa_sm90_e4m3_u2_to_a16(gul, gsl, base_l, lt, 1, a0, a2);
      oa_sm90_e4m3_u2_to_a16(guh, gsh, base_l, lt, 1, a1, a3);
      oa_sm90_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0b, b1b);
      oa_sm90_e4m3_u2_to_a16(uul, usl, base_l, lt, 1, a0, a2);
      oa_sm90_e4m3_u2_to_a16(uuh, ush, base_l, lt, 1, a1, a3);
      oa_sm90_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0b, b1b);
    }

    sm_red[warp][lane][0] = cg0; sm_red[warp][lane][1] = cg1;
    sm_red[warp][lane][2] = cg2; sm_red[warp][lane][3] = cg3;
    sm_red[warp][lane][4] = cu0; sm_red[warp][lane][5] = cu1;
    sm_red[warp][lane][6] = cu2; sm_red[warp][lane][7] = cu3;
    __syncthreads();
    if (warp == 0) {
      float g0 = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0];
      float g1 = ((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1];
      float g2 = ((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2];
      float g3 = ((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3];
      float u0 = ((sm_red[0][lane][4] + sm_red[1][lane][4]) + sm_red[2][lane][4]) + sm_red[3][lane][4];
      float u1 = ((sm_red[0][lane][5] + sm_red[1][lane][5]) + sm_red[2][lane][5]) + sm_red[3][lane][5];
      float u2 = ((sm_red[0][lane][6] + sm_red[1][lane][6]) + sm_red[2][lane][6]) + sm_red[3][lane][6];
      float u3 = ((sm_red[0][lane][7] + sm_red[1][lane][7]) + sm_red[2][lane][7]) + sm_red[3][lane][7];
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < (int)l_n_ff_exp) {
        if (tk0 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk0) * l_n_ff_exp + rl] = oa_sm90_silu(g0) * u0;
        if (tk1 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk1) * l_n_ff_exp + rl] = oa_sm90_silu(g1) * u1;
      }
      if (rh < (int)l_n_ff_exp) {
        if (tk0 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk0) * l_n_ff_exp + rh] = oa_sm90_silu(g2) * u2;
        if (tk1 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk1) * l_n_ff_exp + rh] = oa_sm90_silu(g3) * u3;
      }
    }
    if (t0 + 8 < ce) __syncthreads();
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"ps_wb_moe_dn_fp8": r"""extern "C" __global__ OA_LB(128, 6) void ps_wb_moe_dn_fp8(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_f32 l_h_f32, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  int rtiles = (int)((l_n_embd + 31) >> 5);
  int act_idx = (int)(item / rtiles);
  if (act_idx >= l_n_active_in.data[0]) return;
  int r_cta = (int)(item % rtiles) * 32;
  if (r_cta >= (int)l_n_embd) return;

  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int r_warp = warp >> 1;
  int k_warp = warp & 1;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;

  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce     = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int n_kb    = (int)(l_n_ff_exp >> 7);
  int qwords  = (int)(l_n_ff_exp >> 2);
  int n_blk32 = (int)(l_n_ff_exp >> 5);
  int rl = r_cta + r_warp * 16 + g;
  int rh = rl + 8;
  int64_t d_exp_base = (int64_t)exp_id * l_n_embd;
  const uint2 *dw2_l = (rl < (int)l_n_embd) ? reinterpret_cast<const uint2 *>(l_down_fp8.data + (d_exp_base + rl) * qwords) : nullptr;
  const uint2 *dw2_h = (rh < (int)l_n_embd) ? reinterpret_cast<const uint2 *>(l_down_fp8.data + (d_exp_base + rh) * qwords) : nullptr;
  const float *dsc_l = (rl < (int)l_n_embd) ? (l_down_scales.data + (d_exp_base + rl) * n_kb) : nullptr;
  const float *dsc_h = (rh < (int)l_n_embd) ? (l_down_scales.data + (d_exp_base + rh) * n_kb) : nullptr;

  __shared__ uint32_t sm_h[8][256];
  __shared__ float sm_red[2][2][32][4];
  __shared__ int sm_dst[8];

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    if (tid < 8) sm_dst[tid] = (tid < nt) ? (int)l_scatter_slot.data[off + t0 + tid] : 0;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int blk_t = 0; blk_t < n_blk32; blk_t += 16) {
      int sub_blks = (n_blk32 - blk_t > 16) ? 16 : (n_blk32 - blk_t);
      int pairs = sub_blks * 16;
      for (int idx = tid; idx < 8 * pairs; idx += 128) {
        int tk = idx / pairs;
        int pr = idx % pairs;
        if (tk < nt) {
          float2 f = oa_sm90_ldg_f2(l_h_f32.data + (int64_t)(off + t0 + tk) * l_n_ff_exp + blk_t * 32 + pr * 2);
          sm_h[tk][pr] = oa_sm90_pack_bf16x2(f.x, f.y);
        } else {
          sm_h[tk][pr] = 0u;
        }
      }
      __syncthreads();

      for (int lb = k_warp; lb < sub_blks; lb += 2) {
        int blk32 = blk_t + lb;
        int kb = blk32 >> 2;
        float sl = (dsc_l != nullptr) ? __ldg(&dsc_l[kb]) : 0.0f;
        float sh = (dsc_h != nullptr) ? __ldg(&dsc_h[kb]) : 0.0f;
        uint2 ul = (dw2_l != nullptr) ? __ldg(&dw2_l[blk32 * 4 + lt]) : make_uint2(0u, 0u);
        uint2 uh = (dw2_h != nullptr) ? __ldg(&dw2_h[blk32 * 4 + lt]) : make_uint2(0u, 0u);
        int hb = lb * 16;
        uint32_t b0a = sm_h[g][hb + lt];
        uint32_t b1a = sm_h[g][hb + 4 + lt];
        uint32_t b0b = sm_h[g][hb + 8 + lt];
        uint32_t b1b = sm_h[g][hb + 12 + lt];
        uint32_t a0, a2, a1, a3;
        oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 0, a0, a2);
        oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 0, a1, a3);
        oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
        oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 1, a0, a2);
        oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 1, a1, a3);
        oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
      }
      if (blk_t + 16 < n_blk32) __syncthreads();
    }

    sm_red[k_warp][r_warp][lane][0] = c0; sm_red[k_warp][r_warp][lane][1] = c1;
    sm_red[k_warp][r_warp][lane][2] = c2; sm_red[k_warp][r_warp][lane][3] = c3;
    __syncthreads();
    if (k_warp == 0) {
      c0 = sm_red[0][r_warp][lane][0] + sm_red[1][r_warp][lane][0];
      c1 = sm_red[0][r_warp][lane][1] + sm_red[1][r_warp][lane][1];
      c2 = sm_red[0][r_warp][lane][2] + sm_red[1][r_warp][lane][2];
      c3 = sm_red[0][r_warp][lane][3] + sm_red[1][r_warp][lane][3];
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < (int)l_n_embd) {
        if (tk0 < nt) l_moe_slot_out.data[(int64_t)sm_dst[tk0] * l_n_embd + rl] = c0;
        if (tk1 < nt) l_moe_slot_out.data[(int64_t)sm_dst[tk1] * l_n_embd + rl] = c1;
      }
      if (rh < (int)l_n_embd) {
        if (tk0 < nt) l_moe_slot_out.data[(int64_t)sm_dst[tk0] * l_n_embd + rh] = c2;
        if (tk1 < nt) l_moe_slot_out.data[(int64_t)sm_dst[tk1] * l_n_embd + rh] = c3;
      }
    }
    if (t0 + 8 < ce) __syncthreads();
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fa3_qsa": r"""extern "C" __global__ __launch_bounds__(256, 1) void q4_sm90_fa3_qsa(int64_t coax_items, int64_t l_n_tokens, int64_t l_past_len, int64_t l_dense, int64_t l_union_stride, int64_t l_kv_mode, int64_t l_head_dim, int64_t l_n_head_kv, int64_t l_has_tma, coax_v_u32 l_tmap_k, coax_v_u32 l_tmap_v, coax_v_f32 l_q_in, coax_v_f32 l_gate_in, coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u32 l_union_blocks, coax_v_s32 l_union_counts, coax_v_f32 l_attn_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_n_head_kv <= 0 || (l_head_dim != 256 && l_head_dim != 128)) return;
  int n_hkv = (int)l_n_head_kv;
  int hd    = (int)l_head_dim;
  int qg    = (int)(item / n_hkv);
  int hkv   = (int)(item % n_hkv);
  int q_step = (l_dense != 0) ? 8 : 4;
  int tok0  = qg * q_step;
  if (tok0 >= (int)l_n_tokens) return;
  int nq    = (tok0 + q_step <= (int)l_n_tokens) ? q_step : ((int)l_n_tokens - tok0);
  int n_head = n_hkv * 8;
  int n_dchunks = hd >> 6; // 4 for D=256, 2 for D=128
  int blks_per_hd = hd >> 5;
  int max_valid_cell = (int)(l_past_len + l_n_tokens);
  float scale = (hd == 256) ? 0.0625f : 0.0883883476f;

  __shared__ __align__(128) uint8_t sm_q[4][64 * 128];
  __shared__ __align__(128) uint8_t sm_kv[2][32 * 128];
  __shared__ __align__(128) uint8_t sm_p[64 * 64];
  __shared__ __align__(8) uint64_t mbar_full[2];
  __shared__ __align__(8) uint64_t mbar_empty[2];
  __shared__ int sh_cells[2][32];
  __shared__ uint8_t sh_mask[2][32];

  int tid = (int)threadIdx.x;
  int use_tma = (l_has_tma != 0 && l_dense != 0 && l_kv_mode == 0) ? 1 : 0;
  if (tid < 2) {
    oa_sm90_mbar_init(&mbar_full[tid], use_tma ? 1u : 128u);
    oa_sm90_mbar_init(&mbar_empty[tid], 128u);
  }
  for (int idx = tid; idx < 64 * (hd >> 3); idx += 256) {
    int qrow = idx / (hd >> 3);
    int g8   = idx % (hd >> 3);
    int dc   = g8 >> 3;
    int c16  = g8 & 7;
    int sw_c16 = c16 ^ (qrow & 7);
    int qt   = qrow >> 3;
    int gh   = qrow & 7;
    uint16_t h8[8];
    if (qt < nq) {
      int64_t qb = ((int64_t)(tok0 + qt) * n_head + hkv * 8 + gh) * hd + g8 * 8;
      #pragma unroll
      for (int k = 0; k < 8; k++) h8[k] = oa_sm90_f32_to_f16(l_q_in.data[qb + k] * scale);
    } else {
      #pragma unroll
      for (int k = 0; k < 8; k++) h8[k] = 0u;
    }
    *reinterpret_cast<uint4*>(&sm_q[dc][qrow * 128 + sw_c16 * 16]) = *reinterpret_cast<uint4*>(h8);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  int n_iter_blocks = (l_dense != 0) ? (((int)l_past_len + tok0 + nq + 3) >> 2) : (int)l_union_counts.data[qg];
  int n_kv_tiles = (n_iter_blocks + 7) >> 3; // 8 QSA blocks = 32 KV cells per tile
  int wg = tid >> 7;
  int ltid = tid & 127;

  if (wg == 1) {
    // PRODUCER WARP GROUP (WG1): async TMA (kv_mode==0 dense) or cooperative dequant (kv_q8 / q4_0 / fp8 / sparse)
    const void *tmap_k = (const void *)l_tmap_k.data;
    const void *tmap_v = (const void *)l_tmap_v.data;
    uint32_t ephase = 0u;
    int seq = 0;
    for (int kt = 0; kt < n_kv_tiles; kt++) {
      int b0 = kt * 8;
      // Load KV cell indices & sparse masks for this 32-cell tile into sh_cells[kt&1]
      int tslot = kt & 1;
      for (int pass = 0; pass < 2; pass++) {
        // K (pass=0) then V (pass=1)
        const uint16_t *kv_ptr = (pass == 0) ? l_k_cache.data : l_v_cache.data;
        const void *tmap_cur   = (pass == 0) ? tmap_k : tmap_v;
        for (int dc = 0; dc < n_dchunks; dc++) {
          int st = seq & 1;
          if (seq >= 2) {
            oa_sm90_mbar_wait(&mbar_empty[st], (ephase >> st) & 1u);
            ephase ^= (1u << st);
          }
          if (pass == 0 && dc == 0 && ltid < 32) {
            int bi = b0 + (ltid >> 2);
            int sub = ltid & 3;
            int cell = -1;
            uint8_t m4 = 0u;
            if (bi < n_iter_blocks) {
              uint32_t entry = (l_dense != 0) ? (((uint32_t)bi << 4) | 15u) : l_union_blocks.data[(int64_t)qg * l_union_stride + bi];
              cell = (int)(entry >> 4) * 4 + sub;
              m4 = (uint8_t)(entry & 15u);
              if (cell >= max_valid_cell) { cell = -1; m4 = 0u; }
            }
            sh_cells[tslot][ltid] = cell;
            sh_mask[tslot][ltid]  = m4;
          }
          if (use_tma) {
            if (ltid == 0) {
              oa_sm90_mbar_expect_tx(&mbar_full[st], 32u * 128u);
              oa_sm90_tma_2d(sm_kv[st], tmap_cur, dc * 64, b0 * 4, &mbar_full[st]);
            }
          } else {
            asm volatile("bar.sync 2, 128;\n" ::: "memory");
            #pragma unroll
            for (int p = 0; p < 2; p++) {
              int ci = p * 128 + ltid;
              int row = ci >> 3;
              int c16 = ci & 7;
              int sw_c16 = c16 ^ (row & 7);
              int cell = sh_cells[tslot][row];
              uint16_t h8[8] = {0,0,0,0,0,0,0,0};
              if (cell >= 0) {
                int d0 = dc * 64 + c16 * 8;
                if (l_kv_mode == 0) {
                  int64_t off = ((int64_t)cell * n_hkv + hkv) * hd + d0;
                  *reinterpret_cast<uint4*>(h8) = *reinterpret_cast<const uint4*>(&kv_ptr[off]);
                } else if (l_kv_mode == 1) {
                  int blk = d0 >> 5;
                  int ln0 = d0 & 31;
                  int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 17;
                  float sc = oa_sm90_f16_to_f32(kv_ptr[bu]);
                  #pragma unroll
                  for (int k = 0; k < 4; k++) {
                    uint32_t wd = (uint32_t)kv_ptr[bu + 1 + (ln0 >> 1) + k];
                    int8_t q0 = (int8_t)(wd & 255u);
                    int8_t q1 = (int8_t)((wd >> 8) & 255u);
                    h8[k * 2 + 0] = oa_sm90_f32_to_f16(sc * (float)q0);
                    h8[k * 2 + 1] = oa_sm90_f32_to_f16(sc * (float)q1);
                  }
                } else if (l_kv_mode == 2) {
                  int blk = d0 >> 5;
                  int ln0 = d0 & 31;
                  int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 9;
                  float sc = oa_sm90_f16_to_f32(kv_ptr[bu]);
                  #pragma unroll
                  for (int k = 0; k < 2; k++) {
                    uint32_t wd = (uint32_t)kv_ptr[bu + 1 + (ln0 >> 2) + k];
                    #pragma unroll
                    for (int nib = 0; nib < 4; nib++) {
                      int qv = (int)((wd >> (nib * 4)) & 15u) - 8;
                      h8[k * 4 + nib] = oa_sm90_f32_to_f16(sc * (float)qv);
                    }
                  }
                } else {
                  // kv_mode == 3: FP8 E4M3FN packed 2 bytes per u16 + 1 fp16 scale per 32 elems
                  int blk = d0 >> 5;
                  int ln0 = d0 & 31;
                  int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 17;
                  float sc = oa_sm90_f16_to_f32(kv_ptr[bu]);
                  #pragma unroll
                  for (int k = 0; k < 4; k++) {
                    uint32_t fh = oa_sm90_cvt_e4m3x2_f16x2(kv_ptr[bu + 1 + (ln0 >> 1) + k]);
                    h8[k * 2 + 0] = oa_sm90_f32_to_f16(sc * oa_sm90_f16_to_f32((uint16_t)(fh & 0xFFFFu)));
                    h8[k * 2 + 1] = oa_sm90_f32_to_f16(sc * oa_sm90_f16_to_f32((uint16_t)(fh >> 16)));
                  }
                }
              }
              *reinterpret_cast<uint4*>(&sm_kv[st][row * 128 + sw_c16 * 16]) = *reinterpret_cast<uint4*>(h8);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            oa_sm90_mbar_arrive(&mbar_full[st]);
          }
          seq++;
        }
      }
    }
  } else {
    // CONSUMER WARP GROUP (WG0): wgmma Q*K^T -> register online softmax -> wgmma P*V -> fused sigmoid(gate)
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    int warp = ltid >> 5;
    int lane = ltid & 31;
    int r0 = warp * 16 + (lane >> 2);
    int r1 = r0 + 8;
    int qt0 = r0 >> 3, gh0 = r0 & 7;
    int qt1 = r1 >> 3, gh1 = r1 & 7;
    int pos0 = (int)l_past_len + tok0 + qt0;
    int pos1 = (int)l_past_len + tok0 + qt1;
    int c_lane = (lane & 3) * 2;

    uint32_t fphase = 0u;
    int seq = 0;
    for (int kt = 0; kt < n_kv_tiles; kt++) {
      int tslot = kt & 1;
      int b0 = kt * 8;
      float s_reg[16];
      #pragma unroll
      for (int i = 0; i < 16; i++) s_reg[i] = 0.0f;

      for (int dc = 0; dc < n_dchunks; dc++) {
        int st = seq & 1;
        oa_sm90_mbar_wait(&mbar_full[st], (fphase >> st) & 1u);
        fphase ^= (1u << st);

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        uint64_t dq = oa_sm90_desc_128b_k(sm_q[dc]);
        uint64_t dk = oa_sm90_desc_128b_k(sm_kv[st]);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          oa_sm90_wgmma_m64n32k16_f16_nt(s_reg, dq + ks * 2, dk + ks * 2, (dc == 0 && ks == 0) ? 0 : 1);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        oa_sm90_mbar_arrive(&mbar_empty[st]);
        seq++;
      }

      float bm0 = -1e30f, bm1 = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        int ci0 = j * 8 + c_lane;
        int ci1 = ci0 + 1;
        int cell0 = use_tma ? (b0 * 4 + ci0) : sh_cells[tslot][ci0];
        int cell1 = use_tma ? (b0 * 4 + ci1) : sh_cells[tslot][ci1];
        uint8_t mk0 = use_tma ? 15u : sh_mask[tslot][ci0];
        uint8_t mk1 = use_tma ? 15u : sh_mask[tslot][ci1];
        bool ok00 = (qt0 < nq) && (cell0 >= 0) && (cell0 < max_valid_cell) && (cell0 <= pos0) && (l_dense != 0 || ((mk0 >> qt0) & 1u));
        bool ok01 = (qt0 < nq) && (cell1 >= 0) && (cell1 < max_valid_cell) && (cell1 <= pos0) && (l_dense != 0 || ((mk1 >> qt0) & 1u));
        bool ok10 = (qt1 < nq) && (cell0 >= 0) && (cell0 < max_valid_cell) && (cell0 <= pos1) && (l_dense != 0 || ((mk0 >> qt1) & 1u));
        bool ok11 = (qt1 < nq) && (cell1 >= 0) && (cell1 < max_valid_cell) && (cell1 <= pos1) && (l_dense != 0 || ((mk1 >> qt1) & 1u));
        if (!ok00) s_reg[j * 4 + 0] = -1e30f;
        if (!ok01) s_reg[j * 4 + 1] = -1e30f;
        if (!ok10) s_reg[j * 4 + 2] = -1e30f;
        if (!ok11) s_reg[j * 4 + 3] = -1e30f;
        bm0 = fmaxf(bm0, fmaxf(s_reg[j * 4 + 0], s_reg[j * 4 + 1]));
        bm1 = fmaxf(bm1, fmaxf(s_reg[j * 4 + 2], s_reg[j * 4 + 3]));
      }
      bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
      bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
      bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
      bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));

      float mn0 = fmaxf(m0, bm0);
      float mn1 = fmaxf(m1, bm1);
      float a0 = (m0 > -1e20f) ? expf(m0 - mn0) : 0.0f;
      float a1 = (m1 > -1e20f) ? expf(m1 - mn1) : 0.0f;
      m0 = mn0; m1 = mn1;

      float ls0 = 0.0f, ls1 = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        float p00 = (s_reg[j * 4 + 0] > -1e20f) ? expf(s_reg[j * 4 + 0] - mn0) : 0.0f;
        float p01 = (s_reg[j * 4 + 1] > -1e20f) ? expf(s_reg[j * 4 + 1] - mn0) : 0.0f;
        float p10 = (s_reg[j * 4 + 2] > -1e20f) ? expf(s_reg[j * 4 + 2] - mn1) : 0.0f;
        float p11 = (s_reg[j * 4 + 3] > -1e20f) ? expf(s_reg[j * 4 + 3] - mn1) : 0.0f;
        ls0 += p00 + p01;
        ls1 += p10 + p11;
        int sw_j0 = j ^ ((r0 >> 1) & 3);
        int sw_j1 = j ^ ((r1 >> 1) & 3);
        uint32_t h0 = (uint32_t)oa_sm90_f32_to_f16(p00) | ((uint32_t)oa_sm90_f32_to_f16(p01) << 16);
        uint32_t h1 = (uint32_t)oa_sm90_f32_to_f16(p10) | ((uint32_t)oa_sm90_f32_to_f16(p11) << 16);
        *reinterpret_cast<uint32_t*>(&sm_p[r0 * 64 + sw_j0 * 16 + c_lane * 2]) = h0;
        *reinterpret_cast<uint32_t*>(&sm_p[r1 * 64 + sw_j1 * 16 + c_lane * 2]) = h1;
      }
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
      l0 = l0 * a0 + ls0;
      l1 = l1 * a1 + ls1;

      #pragma unroll
      for (int j = 0; j < 8; j++) {
        o0[j*4+0] *= a0; o0[j*4+1] *= a0; o0[j*4+2] *= a1; o0[j*4+3] *= a1;
        o1[j*4+0] *= a0; o1[j*4+1] *= a0; o1[j*4+2] *= a1; o1[j*4+3] *= a1;
        if (n_dchunks > 2) {
          o2[j*4+0] *= a0; o2[j*4+1] *= a0; o2[j*4+2] *= a1; o2[j*4+3] *= a1;
          o3[j*4+0] *= a0; o3[j*4+1] *= a0; o3[j*4+2] *= a1; o3[j*4+3] *= a1;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync 1, 128;\n" ::: "memory");

      uint64_t dp = oa_sm90_desc_64b_k(sm_p);
      for (int dc = 0; dc < n_dchunks; dc++) {
        int st = seq & 1;
        oa_sm90_mbar_wait(&mbar_full[st], (fphase >> st) & 1u);
        fphase ^= (1u << st);

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        uint64_t dv0 = oa_sm90_desc_128b_mn(sm_kv[st]);
        uint64_t dv1 = oa_sm90_desc_128b_mn(&sm_kv[st][16 * 128]);
        if (dc == 0) {
          oa_sm90_wgmma_m64n64k16_f16_nn(o0, dp,     dv0, 1);
          oa_sm90_wgmma_m64n64k16_f16_nn(o0, dp + 2, dv1, 1);
        } else if (dc == 1) {
          oa_sm90_wgmma_m64n64k16_f16_nn(o1, dp,     dv0, 1);
          oa_sm90_wgmma_m64n64k16_f16_nn(o1, dp + 2, dv1, 1);
        } else if (dc == 2) {
          oa_sm90_wgmma_m64n64k16_f16_nn(o2, dp,     dv0, 1);
          oa_sm90_wgmma_m64n64k16_f16_nn(o2, dp + 2, dv1, 1);
        } else {
          oa_sm90_wgmma_m64n64k16_f16_nn(o3, dp,     dv0, 1);
          oa_sm90_wgmma_m64n64k16_f16_nn(o3, dp + 2, dv1, 1);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        oa_sm90_mbar_arrive(&mbar_empty[st]);
        seq++;
      }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int64_t ob0 = ((int64_t)(tok0 + qt0) * n_head + hkv * 8 + gh0) * hd;
    int64_t ob1 = ((int64_t)(tok0 + qt1) * n_head + hkv * 8 + gh1) * hd;
    // Note: if kv_mode == 2 (WHT q4_0), stage normalized O through sm_q (32 KiB free now!) for 32-lane WHT
    if (l_kv_mode == 2) {
      float *sm_o = reinterpret_cast<float*>(sm_q);
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        int d0 = j * 8 + c_lane;
        sm_o[r0 * hd + d0 + 0] = o0[j*4+0] * inv0; sm_o[r0 * hd + d0 + 1] = o0[j*4+1] * inv0;
        sm_o[r0 * hd + 64 + d0 + 0] = o1[j*4+0] * inv0; sm_o[r0 * hd + 64 + d0 + 1] = o1[j*4+1] * inv0;
        sm_o[r1 * hd + d0 + 0] = o0[j*4+2] * inv1; sm_o[r1 * hd + d0 + 1] = o0[j*4+3] * inv1;
        sm_o[r1 * hd + 64 + d0 + 0] = o1[j*4+2] * inv1; sm_o[r1 * hd + 64 + d0 + 1] = o1[j*4+3] * inv1;
        if (n_dchunks > 2) {
          sm_o[r0 * hd + 128 + d0 + 0] = o2[j*4+0] * inv0; sm_o[r0 * hd + 128 + d0 + 1] = o2[j*4+1] * inv0;
          sm_o[r0 * hd + 192 + d0 + 0] = o3[j*4+0] * inv0; sm_o[r0 * hd + 192 + d0 + 1] = o3[j*4+1] * inv0;
          sm_o[r1 * hd + 128 + d0 + 0] = o2[j*4+2] * inv1; sm_o[r1 * hd + 128 + d0 + 1] = o2[j*4+3] * inv1;
          sm_o[r1 * hd + 192 + d0 + 0] = o3[j*4+2] * inv1; sm_o[r1 * hd + 192 + d0 + 1] = o3[j*4+3] * inv1;
        }
      }
      asm volatile("bar.sync 1, 128;\n" ::: "memory");
      for (int qr = warp; qr < nq * 8; qr += 4) {
        int qtt = qr >> 3, ghh = qr & 7;
        int64_t ob = ((int64_t)(tok0 + qtt) * n_head + hkv * 8 + ghh) * hd;
        for (int b32 = 0; b32 < blks_per_hd; b32++) {
          int d = b32 * 32 + lane;
          float wv = oa_sm90_wht32_lane(sm_o[qr * hd + d], lane);
          l_attn_out.data[ob + d] = wv * oa_sm90_sigmoid(l_gate_in.data[ob + d]);
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        int d0 = j * 8 + c_lane;
        if (qt0 < nq) {
          l_attn_out.data[ob0 + d0 + 0] = (o0[j*4+0] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + d0 + 0]);
          l_attn_out.data[ob0 + d0 + 1] = (o0[j*4+1] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + d0 + 1]);
          l_attn_out.data[ob0 + 64 + d0 + 0] = (o1[j*4+0] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 64 + d0 + 0]);
          l_attn_out.data[ob0 + 64 + d0 + 1] = (o1[j*4+1] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 64 + d0 + 1]);
          if (n_dchunks > 2) {
            l_attn_out.data[ob0 + 128 + d0 + 0] = (o2[j*4+0] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 128 + d0 + 0]);
            l_attn_out.data[ob0 + 128 + d0 + 1] = (o2[j*4+1] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 128 + d0 + 1]);
            l_attn_out.data[ob0 + 192 + d0 + 0] = (o3[j*4+0] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 192 + d0 + 0]);
            l_attn_out.data[ob0 + 192 + d0 + 1] = (o3[j*4+1] * inv0) * oa_sm90_sigmoid(l_gate_in.data[ob0 + 192 + d0 + 1]);
          }
        }
        if (qt1 < nq) {
          l_attn_out.data[ob1 + d0 + 0] = (o0[j*4+2] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + d0 + 0]);
          l_attn_out.data[ob1 + d0 + 1] = (o0[j*4+3] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + d0 + 1]);
          l_attn_out.data[ob1 + 64 + d0 + 0] = (o1[j*4+2] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 64 + d0 + 0]);
          l_attn_out.data[ob1 + 64 + d0 + 1] = (o1[j*4+3] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 64 + d0 + 1]);
          if (n_dchunks > 2) {
            l_attn_out.data[ob1 + 128 + d0 + 0] = (o2[j*4+2] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 128 + d0 + 0]);
            l_attn_out.data[ob1 + 128 + d0 + 1] = (o2[j*4+3] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 128 + d0 + 1]);
            l_attn_out.data[ob1 + 192 + d0 + 0] = (o3[j*4+2] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 192 + d0 + 0]);
            l_attn_out.data[ob1 + 192 + d0 + 1] = (o3[j*4+3] * inv1) * oa_sm90_sigmoid(l_gate_in.data[ob1 + 192 + d0 + 1]);
          }
        }
      }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",
}

anchor = 'extern "C" __global__ '
pos_anchor = full_src.find(anchor)
if pos_anchor != -1:
    full_src = full_src[:pos_anchor] + sm90_helpers + "\n" + full_src[pos_anchor:]

for kname, repl in sm90_replacements.items():
    pat_k = re.compile(
        r'extern "C" __global__[^\n]*\b' + re.escape(kname) + r'\([^\n]*\)\s*\{\n(.*?)\n\}',
        re.DOTALL,
    )
    m_k = pat_k.search(full_src)
    if not m_k:
        sys.stderr.write(f"qwen4-cuda-build.sh: missing sm90a target kernel {kname}\n")
        sys.exit(1)
    orig_body = m_k.group(1)
    patched = repl.replace("__ORIGINAL_BODY__", orig_body)
    full_src = full_src[:m_k.start()] + patched + full_src[m_k.end():]

# Inject Blackwell sm_120a hardware PTX specializations:
# - Native block-scaled NVFP4 (m16n8k64 UE4M3/16) & MXFP8 (m16n8k32 UE8M0/32) Tensor Core MMA
# - Programmatic Dependent Launch (griddepcontrol.wait / griddepcontrol.launch_dependents)
# - Blackwell FlashAttention-4 (degree-5 FMA poly exp2, async warp-group KV staging, BF16 MMA)
sm120_helpers = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define OA_SM120A_ENABLED 1
#else
#define OA_SM120A_ENABLED 0
#endif

#if OA_SM120A_ENABLED
static __device__ __forceinline__ void oa_sm120_pdl_wait(void) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
static __device__ __forceinline__ void oa_sm120_pdl_launch_dependents(void) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
static __device__ __forceinline__ uint32_t oa_sm120_cvt_f32x2_e2m1x2(float a, float b) {
  uint32_t res;
  asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\ncvt.u32.u8 %0, tmp;\n}\n"
               : "=r"(res) : "f"(a), "f"(b));
  return res;
}
static __device__ __forceinline__ uint32_t oa_sm120_cvt_e2m1x2_f16x2(uint32_t e2) {
  uint32_t res;
  asm volatile("{\n.reg .b8 tmp;\ncvt.u8.u32 tmp, %1;\ncvt.rn.f16x2.e2m1x2 %0, tmp;\n}\n"
               : "=r"(res) : "r"(e2));
  return res;
}
static __device__ __forceinline__ uint16_t oa_sm120_cvt_f32x2_e4m3x2(float a, float b) {
  uint16_t res;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(res) : "f"(a), "f"(b));
  return res;
}
static __device__ __forceinline__ uint32_t oa_sm120_cvt_e4m3x2_f16x2(uint16_t e2) {
  uint32_t res;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(res) : "h"(e2));
  return res;
}
static __device__ __forceinline__ float oa_sm120_f16_to_f32(uint16_t h) {
  float r;
  asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ uint16_t oa_sm120_f32_to_f16(float x) {
  uint16_t r;
  asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
static __device__ __forceinline__ float oa_sm120_bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}
static __device__ __forceinline__ float oa_sm120_ue4m3_to_f32(uint32_t b) {
  uint32_t h2 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(b & 0x7Fu));
  return oa_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
}
static __device__ __forceinline__ uint32_t oa_sm120_f32_to_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  uint16_t e2 = oa_sm120_cvt_f32x2_e4m3x2(x, 0.0f);
  return (uint32_t)(e2 & 0x7Fu);
}
static __device__ __forceinline__ float oa_sm120_ue8m0_to_f32(uint32_t e) {
  uint32_t c = e & 255u;
  if (c == 0u) return __uint_as_float(0x00400000u);
  if (c > 246u) c = 246u;
  return __uint_as_float(c << 23);
}
static __device__ __forceinline__ uint32_t oa_sm120_f32_to_ue8m0_b32(float amax) {
  if (!(amax > 0.0f)) return 0u;
  float ratio = amax * (1.0f / 448.0f);
  uint32_t rb = __float_as_uint(ratio);
  uint32_t e = (rb >> 23) & 255u;
  if (e == 0u) return 0u;
  uint32_t eu = ((rb & 0x7FFFFFu) != 0u) ? (e + 1u) : e;
  return (eu > 246u) ? 246u : eu;
}
// Blackwell FA4 software-emulated fast exp2 polynomial (pure FMA + IEEE-754 exponent shift, 0 SFU ex2!)
static __device__ __forceinline__ float oa_sm120_fast_exp2(float x) {
  if (x <= -126.0f) return 0.0f;
  float xc = (x > 0.0f) ? 0.0f : x;
  float nf;
  asm volatile("cvt.rmi.f32.f32 %0, %1;\n" : "=f"(nf) : "f"(xc));
  float f = xc - nf;
  float p = 0.00145789f;
  p = __fmaf_rn(p, f, 0.00968385f);
  p = __fmaf_rn(p, f, 0.05548173f);
  p = __fmaf_rn(p, f, 0.24022982f);
  p = __fmaf_rn(p, f, 0.69314671f);
  p = __fmaf_rn(p, f, 1.0f);
  int32_t ni = (int32_t)nf;
  float pow2n = __uint_as_float((uint32_t)(ni + 127) << 23);
  return pow2n * p;
}
static __device__ __forceinline__ void oa_sm120_mma_nvfp4_m16n8k64(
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
template<int BID>
static __device__ __forceinline__ void oa_sm120_mma_mxfp8_m16n8k32(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
    "%10, {%12, 0}, %11, {%12, 0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BID)
  );
}
static __device__ __forceinline__ void oa_sm120_mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}
static __device__ __forceinline__ void oa_sm120_nvfp4_decode8(uint32_t w8, float w[8]) {
  uint32_t h0 = oa_sm120_cvt_e2m1x2_f16x2(w8 & 0xFFu);
  uint32_t h1 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 8) & 0xFFu);
  uint32_t h2 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 16) & 0xFFu);
  uint32_t h3 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 24) & 0xFFu);
  w[0] = oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
  w[1] = oa_sm120_f16_to_f32((uint16_t)(h0 >> 16));
  w[2] = oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu));
  w[3] = oa_sm120_f16_to_f32((uint16_t)(h1 >> 16));
  w[4] = oa_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
  w[5] = oa_sm120_f16_to_f32((uint16_t)(h2 >> 16));
  w[6] = oa_sm120_f16_to_f32((uint16_t)(h3 & 0xFFFFu));
  w[7] = oa_sm120_f16_to_f32((uint16_t)(h3 >> 16));
}
static __device__ __forceinline__ float oa_sm120_dot8_f4(const float w[8], float4 x0, float4 x1) {
  float s = w[0] * x0.x;
  s = __fmaf_rn(w[1], x0.y, s);
  s = __fmaf_rn(w[2], x0.z, s);
  s = __fmaf_rn(w[3], x0.w, s);
  s = __fmaf_rn(w[4], x1.x, s);
  s = __fmaf_rn(w[5], x1.y, s);
  s = __fmaf_rn(w[6], x1.z, s);
  s = __fmaf_rn(w[7], x1.w, s);
  return s;
}
static __device__ __forceinline__ float oa_sm120_nvfp4_u32_dot8_f4(uint32_t w8, float4 x0, float4 x1) {
  uint32_t h0 = oa_sm120_cvt_e2m1x2_f16x2(w8 & 0xFFu);
  uint32_t h1 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 8) & 0xFFu);
  uint32_t h2 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 16) & 0xFFu);
  uint32_t h3 = oa_sm120_cvt_e2m1x2_f16x2((w8 >> 24) & 0xFFu);
  float s = oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu)) * x0.x;
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 >> 16)), x0.y, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), x0.z, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 >> 16)), x0.w, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu)), x1.x, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h2 >> 16)), x1.y, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h3 & 0xFFFFu)), x1.z, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h3 >> 16)), x1.w, s);
  return s;
}
static __device__ __forceinline__ float oa_sm120_nvfp4_u32_dot8(uint32_t w8, const float *xp) {
  float4 x0 = *reinterpret_cast<const float4 *>(xp);
  float4 x1 = *reinterpret_cast<const float4 *>(xp + 4);
  return oa_sm120_nvfp4_u32_dot8_f4(w8, x0, x1);
}
static __device__ __forceinline__ void oa_sm120_mxfp8_decode4(uint32_t w4, float w[4]) {
  uint32_t h0 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(w4 & 0xFFFFu));
  uint32_t h1 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(w4 >> 16));
  w[0] = oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu));
  w[1] = oa_sm120_f16_to_f32((uint16_t)(h0 >> 16));
  w[2] = oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu));
  w[3] = oa_sm120_f16_to_f32((uint16_t)(h1 >> 16));
}
static __device__ __forceinline__ float oa_sm120_dot4_f4(const float w[4], float4 x0) {
  float s = w[0] * x0.x;
  s = __fmaf_rn(w[1], x0.y, s);
  s = __fmaf_rn(w[2], x0.z, s);
  s = __fmaf_rn(w[3], x0.w, s);
  return s;
}
static __device__ __forceinline__ float oa_sm120_mxfp8_u32_dot4_f4(uint32_t w4, float4 x0) {
  uint32_t h0 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(w4 & 0xFFFFu));
  uint32_t h1 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(w4 >> 16));
  float s = oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu)) * x0.x;
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 >> 16)), x0.y, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), x0.z, s);
  s = __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 >> 16)), x0.w, s);
  return s;
}
static __device__ __forceinline__ float oa_sm120_mxfp8_u32_dot4(uint32_t w4, const float *xp) {
  return oa_sm120_mxfp8_u32_dot4_f4(w4, *reinterpret_cast<const float4 *>(xp));
}
static __device__ __forceinline__ uint32_t oa_sm120_pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}
static __device__ __forceinline__ float2 oa_sm120_ldg_f2(const float *p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return __ldg(reinterpret_cast<const float2 *>(p));
  }
  return make_float2(__ldg(&p[0]), __ldg(&p[1]));
}
static __device__ __forceinline__ void oa_sm120_mma_bf16_m16n8k16(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}
static __device__ __forceinline__ void oa_sm120_mxfp8_u2_to_a16(
    uint2 u2, float sc, int base_l, int lt, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int sl = base_l + sub16 * 2;
  uint32_t lx = __shfl_sync(0xFFFFFFFFu, u2.x, sl + 0);
  uint32_t ly = __shfl_sync(0xFFFFFFFFu, u2.y, sl + 0);
  uint32_t hx = __shfl_sync(0xFFFFFFFFu, u2.x, sl + 1);
  uint32_t hy = __shfl_sync(0xFFFFFFFFu, u2.y, sl + 1);
  uint16_t e_lo = (uint16_t)((((lt & 2) == 0) ? lx : ly) >> ((lt & 1) * 16));
  uint16_t e_hi = (uint16_t)((((lt & 2) == 0) ? hx : hy) >> ((lt & 1) * 16));
  uint32_t f_lo = oa_sm120_cvt_e4m3x2_f16x2(e_lo);
  uint32_t f_hi = oa_sm120_cvt_e4m3x2_f16x2(e_hi);
  a_lo = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}
static __device__ __forceinline__ void oa_sm120_nvfp4_u32_to_a16(
    uint32_t w8, float sc, int base_l, int lt, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int sl = base_l + sub16 * 2;
  uint32_t raw_lo = __shfl_sync(0xFFFFFFFFu, w8, sl + 0);
  uint32_t raw_hi = __shfl_sync(0xFFFFFFFFu, w8, sl + 1);
  uint32_t f_lo = oa_sm120_cvt_e2m1x2_f16x2((raw_lo >> (lt * 8)) & 0xFFu);
  uint32_t f_hi = oa_sm120_cvt_e2m1x2_f16x2((raw_hi >> (lt * 8)) & 0xFFu);
  a_lo = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}
static __device__ __forceinline__ float oa_sm120_silu(float x) {
  float e = __expf(x >= 0.0f ? -x : x);
  float sig = (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
  return x * sig;
}
static __device__ __forceinline__ float oa_sm120_sigmoid(float x) {
  float e = __expf(x >= 0.0f ? -x : x);
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
#endif
"""

sm120_replacements = {
"q4_nvfp4_quantize_act_16": r"""extern "C" __global__ OA_LB(64, 16) void q4_nvfp4_quantize_act_16(int64_t coax_items, int64_t l_n_tokens, int64_t l_cols, float l_global_scale, coax_v_f32 l_x_f32, coax_v_u32 l_out_nvfp4, coax_v_u32 l_out_scales) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 63) != 0) return;
  int64_t n_k64 = l_cols >> 6;
  if (item >= l_n_tokens * n_k64) return;
  int tid = (int)threadIdx.x;
  int lane = tid & 31;
  int sub16 = tid >> 4;
  float gs = (l_global_scale > 0.0f) ? l_global_scale : 1.0f;
  oa_sm120_pdl_wait();
  float v = l_x_f32.data[item * 64 + tid];
  if ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u) v = 0.0f;
  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  uint32_t sb = oa_sm120_f32_to_ue4m3(amax / (6.0f * gs));
  float sc = oa_sm120_ue4m3_to_f32(sb) * gs;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  float vs = v * inv;
  float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  uint32_t e2 = oa_sm120_cvt_f32x2_e2m1x2(vs, vs_hi);
  uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 8);
  uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 4) << 16);
  if ((tid & 7) == 0) {
    l_out_nvfp4.data[item * 8 + (tid >> 3)] = e8;
  }
  __shared__ uint32_t sm_s[4];
  if ((tid & 15) == 0) sm_s[sub16] = sb;
  __syncthreads();
  if (tid == 0) {
    l_out_scales.data[item] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_mxfp8_quantize_act_32": r"""extern "C" __global__ OA_LB(128, 8) void q4_mxfp8_quantize_act_32(int64_t coax_items, int64_t l_n_tokens, int64_t l_cols, coax_v_f32 l_x_f32, coax_v_u32 l_out_mxfp8, coax_v_u32 l_out_scales) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 127) != 0) return;
  int64_t n_k128 = l_cols >> 7;
  if (item >= l_n_tokens * n_k128) return;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  oa_sm120_pdl_wait();
  float v = l_x_f32.data[item * 128 + tid];
  if ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u) v = 0.0f;
  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  uint32_t sb = oa_sm120_f32_to_ue8m0_b32(amax);
  float sc = oa_sm120_ue8m0_to_f32(sb);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  float vs = v * inv;
  float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  uint32_t e2 = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
  uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
  if ((lane & 3) == 0) {
    l_out_mxfp8.data[item * 32 + (tid >> 2)] = e4;
  }
  __shared__ uint32_t sm_s[4];
  if (lane == 0) sm_s[warp] = sb;
  __syncthreads();
  if (tid == 0) {
    l_out_scales.data[item] = sm_s[0] | (sm_s[1] << 8) | (sm_s[2] << 16) | (sm_s[3] << 24);
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_gemm_64": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm120_nvfp4_gemm_64(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_eff_scale, int64_t l_add_out, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 64;
  int64_t n_k64 = l_cols >> 6;
  int64_t qwords = l_cols >> 3;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wr = warp >> 1;      // 0..1 -> 32 rows/warp
  int wc = warp & 1;       // 0..1 -> 32 cols/warp
  int g = lane >> 2;       // 0..7
  int lt = lane & 3;       // 0..3

  // Double-buffered SMEM: 64x64 NVFP4 W (2KB), 64x64 NVFP4 X (2KB), scales (512B) per stage = 9KB total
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

  // Overlap W tile 0 load before PDL wait for dependent X producer!
  auto load_w_stage = [&](int st, int64_t k64) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128; // 0..511
      int row_l = idx >> 3;
      int w8 = idx & 7;
      int64_t gr = r0 + row_l;
      sm_w[st][idx] = (gr < l_rows) ? l_w_nvfp4.data[gr * qwords + k64 * 8 + w8] : 0u;
    }
    if (tid < 64) {
      int64_t gr = r0 + tid;
      sm_ws[st][tid] = (gr < l_rows) ? l_w_scales.data[gr * n_k64 + k64] : 0u;
    }
  };
  auto load_x_stage = [&](int st, int64_t k64) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int idx = tid + i * 128;
      int tk_l = idx >> 3;
      int w8 = idx & 7;
      int64_t gt = t0 + tk_l;
      sm_x[st][idx] = (gt < l_n_tokens) ? l_x_nvfp4.data[gt * qwords + k64 * 8 + w8] : 0u;
    }
    if (tid < 64) {
      int64_t gt = t0 + tid;
      sm_xs[st][tid] = (gt < l_n_tokens) ? l_x_scales.data[gt * n_k64 + k64] : 0u;
    }
  };

  load_w_stage(0, 0);
  oa_sm120_pdl_wait();
  load_x_stage(0, 0);
  __syncthreads();

  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    int cur = (int)(k64 & 1);
    int nxt = cur ^ 1;
    if (k64 + 1 < n_k64) {
      load_w_stage(nxt, k64 + 1);
      load_x_stage(nxt, k64 + 1);
    }
    uint32_t a_reg[2][4];
    uint32_t sfa_reg[2];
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
        oa_sm120_mma_nvfp4_m16n8k64(acc[m][n], a_reg[m][0], a_reg[m][1], a_reg[m][2], a_reg[m][3], b0, b1, sfa_reg[m], sfb);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int m = 0; m < 2; m++) {
    int64_t gr0 = r0 + wr * 32 + m * 16 + g;
    int64_t gr1 = gr0 + 8;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      int64_t gt0 = t0 + wc * 32 + n * 8 + lt * 2;
      int64_t gt1 = gt0 + 1;
      if (gr0 < l_rows && gt0 < l_n_tokens) {
        float v = acc[m][n][0] * l_eff_scale;
        if (l_add_out) l_out.data[gt0 * l_rows + gr0] += v; else l_out.data[gt0 * l_rows + gr0] = v;
      }
      if (gr0 < l_rows && gt1 < l_n_tokens) {
        float v = acc[m][n][1] * l_eff_scale;
        if (l_add_out) l_out.data[gt1 * l_rows + gr0] += v; else l_out.data[gt1 * l_rows + gr0] = v;
      }
      if (gr1 < l_rows && gt0 < l_n_tokens) {
        float v = acc[m][n][2] * l_eff_scale;
        if (l_add_out) l_out.data[gt0 * l_rows + gr1] += v; else l_out.data[gt0 * l_rows + gr1] = v;
      }
      if (gr1 < l_rows && gt1 < l_n_tokens) {
        float v = acc[m][n][3] * l_eff_scale;
        if (l_add_out) l_out.data[gt1 * l_rows + gr1] += v; else l_out.data[gt1 * l_rows + gr1] = v;
      }
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_gemm_16": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm120_nvfp4_gemm_16(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_eff_scale, int64_t l_add_out, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 16;
  int64_t n_k64 = l_cols >> 6;
  int64_t qwords = l_cols >> 3;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5; // 0..3 -> 16 rows/warp
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ uint32_t sm_x[16 * 8];
  __shared__ uint32_t sm_xs[16];

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  int64_t gr0 = r0 + warp * 16 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + warp * 16 + g + ((lt & 1) << 3);

  oa_sm120_pdl_wait();
  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    int tk_l = tid >> 3;
    int w8 = tid & 7;
    int64_t gt = t0 + tk_l;
    sm_x[tid] = (gt < l_n_tokens) ? l_x_nvfp4.data[gt * qwords + k64 * 8 + w8] : 0u;
    if (tid < 16) {
      int64_t gts = t0 + tid;
      sm_xs[tid] = (gts < l_n_tokens) ? l_x_scales.data[gts * n_k64 + k64] : 0u;
    }
    uint32_t a0 = (gr0 < l_rows) ? l_w_nvfp4.data[gr0 * qwords + k64 * 8 + lt] : 0u;
    uint32_t a1 = (gr1 < l_rows) ? l_w_nvfp4.data[gr1 * qwords + k64 * 8 + lt] : 0u;
    uint32_t a2 = (gr0 < l_rows) ? l_w_nvfp4.data[gr0 * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t a3 = (gr1 < l_rows) ? l_w_nvfp4.data[gr1 * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t sfa = (grs < l_rows) ? l_w_scales.data[grs * n_k64 + k64] : 0u;
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < 2; n++) {
      int cb = n * 8;
      uint32_t b0  = sm_x[(cb + g) * 8 + lt];
      uint32_t b1  = sm_x[(cb + g) * 8 + 4 + lt];
      uint32_t sfb = sm_xs[cb + g];
      oa_sm120_mma_nvfp4_m16n8k64(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int n = 0; n < 2; n++) {
    int64_t gt0 = t0 + n * 8 + lt * 2;
    int64_t gt1 = gt0 + 1;
    if (gr0 < l_rows && gt0 < l_n_tokens) {
      float v = acc[n][0] * l_eff_scale;
      if (l_add_out) l_out.data[gt0 * l_rows + gr0] += v; else l_out.data[gt0 * l_rows + gr0] = v;
    }
    if (gr0 < l_rows && gt1 < l_n_tokens) {
      float v = acc[n][1] * l_eff_scale;
      if (l_add_out) l_out.data[gt1 * l_rows + gr0] += v; else l_out.data[gt1 * l_rows + gr0] = v;
    }
    if (gr1 < l_rows && gt0 < l_n_tokens) {
      float v = acc[n][2] * l_eff_scale;
      if (l_add_out) l_out.data[gt0 * l_rows + gr1] += v; else l_out.data[gt0 * l_rows + gr1] = v;
    }
    if (gr1 < l_rows && gt1 < l_n_tokens) {
      float v = acc[n][3] * l_eff_scale;
      if (l_add_out) l_out.data[gt1 * l_rows + gr1] += v; else l_out.data[gt1 * l_rows + gr1] = v;
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_gemv_small": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm120_nvfp4_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_eff_scale, int64_t l_add_out, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_x_f32, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int64_t r = item * 4 + warp;
  if (r >= l_rows) return;

  int64_t n_k16 = l_cols >> 4;
  const uint2 *wr2 = reinterpret_cast<const uint2 *>(l_w_nvfp4.data + r * (l_cols >> 3));
  const uint32_t *sr = l_w_scales.data + r * (l_cols >> 6);

  oa_sm120_pdl_wait();
  for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
    int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float *xb = l_x_f32.data + t0 * l_cols;
    for (int64_t blk = lane; blk < n_k16; blk += 32) {
      uint32_t sw = sr[blk >> 2];
      float sc = oa_sm120_ue4m3_to_f32((sw >> ((blk & 3) * 8)) & 255u);
      uint2 w2 = wr2[blk];
      int64_t xo = blk * 16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nt) {
          const float *xp = xb + (int64_t)k * l_cols + xo;
          acc[k] = __fmaf_rn(oa_sm120_nvfp4_u32_dot8(w2.x, xp) + oa_sm120_nvfp4_u32_dot8(w2.y, xp + 8), sc, acc[k]);
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nt) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[k] += __shfl_down_sync(0xFFFFFFFFu, acc[k], off);
        if (lane == 0) {
          float v = acc[k] * l_eff_scale;
          if (l_add_out) l_out.data[(t0 + k) * l_rows + r] += v; else l_out.data[(t0 + k) * l_rows + r] = v;
        }
      }
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_mxfp8_gemm_32": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm120_mxfp8_gemm_32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_mxfp8, coax_v_u32 l_w_scales, coax_v_u32 l_x_mxfp8, coax_v_u32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 32;
  int64_t n_k128 = l_cols >> 7;
  int64_t qwords = l_cols >> 2;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5; // 4 warps -> 16 rows/warp
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ uint32_t sm_x[32 * 32]; // 32 tokens x 128 FP8 (32 u32) = 4 KB
  __shared__ uint32_t sm_xs[32];

  float acc[4][4];
  #pragma unroll
  for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

  int64_t gr0 = r0 + warp * 16 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + warp * 16 + g + ((lt & 1) << 3);

  oa_sm120_pdl_wait();
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int idx = tid + i * 128; // 0..1023
      int tk_l = idx >> 5;
      int w32 = idx & 31;
      int64_t gt = t0 + tk_l;
      sm_x[idx] = (gt < l_n_tokens) ? l_x_mxfp8.data[gt * qwords + k128 * 32 + w32] : 0u;
    }
    if (tid < 32) {
      int64_t gts = t0 + tid;
      sm_xs[tid] = (gts < l_n_tokens) ? l_x_scales.data[gts * n_k128 + k128] : 0u;
    }
    uint32_t sfa = (grs < l_rows) ? l_w_scales.data[grs * n_k128 + k128] : 0u;
    __syncthreads();

    auto step_k32 = [&](int s_id) {
      int wo = s_id * 8;
      uint32_t a0 = (gr0 < l_rows) ? l_w_mxfp8.data[gr0 * qwords + k128 * 32 + wo + lt] : 0u;
      uint32_t a1 = (gr1 < l_rows) ? l_w_mxfp8.data[gr1 * qwords + k128 * 32 + wo + lt] : 0u;
      uint32_t a2 = (gr0 < l_rows) ? l_w_mxfp8.data[gr0 * qwords + k128 * 32 + wo + 4 + lt] : 0u;
      uint32_t a3 = (gr1 < l_rows) ? l_w_mxfp8.data[gr1 * qwords + k128 * 32 + wo + 4 + lt] : 0u;
      #pragma unroll
      for (int n = 0; n < 4; n++) {
        int cb = n * 8;
        uint32_t b0  = sm_x[(cb + g) * 32 + wo + lt];
        uint32_t b1  = sm_x[(cb + g) * 32 + wo + 4 + lt];
        uint32_t sfb = sm_xs[cb + g];
        if (s_id == 0) oa_sm120_mma_mxfp8_m16n8k32<0>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else if (s_id == 1) oa_sm120_mma_mxfp8_m16n8k32<1>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else if (s_id == 2) oa_sm120_mma_mxfp8_m16n8k32<2>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        else oa_sm120_mma_mxfp8_m16n8k32<3>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    };
    step_k32(0); step_k32(1); step_k32(2); step_k32(3);
    __syncthreads();
  }

  #pragma unroll
  for (int n = 0; n < 4; n++) {
    int64_t gt0 = t0 + n * 8 + lt * 2;
    int64_t gt1 = gt0 + 1;
    if (gr0 < l_rows && gt0 < l_n_tokens) {
      float v = acc[n][0] * l_scale_out;
      if (l_add_out) l_out.data[gt0 * l_rows + gr0] += v; else l_out.data[gt0 * l_rows + gr0] = v;
    }
    if (gr0 < l_rows && gt1 < l_n_tokens) {
      float v = acc[n][1] * l_scale_out;
      if (l_add_out) l_out.data[gt1 * l_rows + gr0] += v; else l_out.data[gt1 * l_rows + gr0] = v;
    }
    if (gr1 < l_rows && gt0 < l_n_tokens) {
      float v = acc[n][2] * l_scale_out;
      if (l_add_out) l_out.data[gt0 * l_rows + gr1] += v; else l_out.data[gt0 * l_rows + gr1] = v;
    }
    if (gr1 < l_rows && gt1 < l_n_tokens) {
      float v = acc[n][3] * l_scale_out;
      if (l_add_out) l_out.data[gt1 * l_rows + gr1] += v; else l_out.data[gt1 * l_rows + gr1] = v;
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_mxfp8_gemv_small": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm120_mxfp8_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_mxfp8, coax_v_u32 l_w_scales, coax_v_f32 l_x_f32, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;
  int qwords  = (int)(l_cols >> 2);
  int n_k128  = (int)(l_cols >> 7);
  int n_blk32 = (int)(l_cols >> 5);

  const int split_k4 = (l_rows <= 16384) ? 1 : 0;
  const int half_m   = (l_rows <= 4096) ? 1 : 0;
  int64_t r0 = split_k4 ? (half_m ? (item * 8) : (item * 16)) : (item * 64 + warp * 16);
  int64_t rl = r0 + g;
  int64_t rh = half_m ? l_rows : (rl + 8);
  const uint2    *w2_l = (rl < l_rows) ? reinterpret_cast<const uint2 *>(l_w_mxfp8.data + rl * qwords) : nullptr;
  const uint2    *w2_h = (rh < l_rows) ? reinterpret_cast<const uint2 *>(l_w_mxfp8.data + rh * qwords) : nullptr;
  const uint32_t *sc_l = (rl < l_rows) ? (l_w_scales.data + rl * n_k128) : nullptr;
  const uint32_t *sc_h = (rh < l_rows) ? (l_w_scales.data + rh * n_k128) : nullptr;
  int k_start = split_k4 ? warp : 0;
  int k_step  = split_k4 ? 4 : 1;
  __shared__ float sm_red[4][32][4];

  oa_sm120_pdl_wait();
  for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
    int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
    const float *xp_g = (g < nt) ? (l_x_f32.data + (t0 + g) * l_cols) : nullptr;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int blk32 = k_start; blk32 < n_blk32; blk32 += k_step) {
      int sh_bits = (blk32 & 3) * 8;
      float sl = (sc_l != nullptr) ? oa_sm120_ue8m0_to_f32((__ldg(&sc_l[blk32 >> 2]) >> sh_bits) & 255u) : 0.0f;
      float sh = (sc_h != nullptr) ? oa_sm120_ue8m0_to_f32((__ldg(&sc_h[blk32 >> 2]) >> sh_bits) & 255u) : 0.0f;
      uint2 ul = (w2_l != nullptr) ? __ldg(&w2_l[blk32 * 4 + lt]) : make_uint2(0u, 0u);
      uint2 uh = (w2_h != nullptr) ? __ldg(&w2_h[blk32 * 4 + lt]) : make_uint2(0u, 0u);
      uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
      if (xp_g != nullptr) {
        int c0_col = blk32 * 32 + lt * 2;
        float2 f0 = oa_sm120_ldg_f2(xp_g + c0_col);
        float2 f1 = oa_sm120_ldg_f2(xp_g + c0_col + 8);
        float2 f2 = oa_sm120_ldg_f2(xp_g + c0_col + 16);
        float2 f3 = oa_sm120_ldg_f2(xp_g + c0_col + 24);
        b0a = oa_sm120_pack_bf16x2(f0.x, f0.y);
        b1a = oa_sm120_pack_bf16x2(f1.x, f1.y);
        b0b = oa_sm120_pack_bf16x2(f2.x, f2.y);
        b1b = oa_sm120_pack_bf16x2(f3.x, f3.y);
      }
      uint32_t a0, a2, a1, a3;
      oa_sm120_mxfp8_u2_to_a16(ul, sl, base_l, lt, 0, a0, a2);
      oa_sm120_mxfp8_u2_to_a16(uh, sh, base_l, lt, 0, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
      oa_sm120_mxfp8_u2_to_a16(ul, sl, base_l, lt, 1, a0, a2);
      oa_sm120_mxfp8_u2_to_a16(uh, sh, base_l, lt, 1, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
    }

    if (split_k4) {
      sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1;
      sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
      __syncthreads();
      if (warp == 0) {
        c0 = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0];
        c1 = ((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1];
        c2 = ((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2];
        c3 = ((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3];
        int tk0 = lt * 2, tk1 = tk0 + 1;
        if (rl < l_rows) {
          if (tk0 < nt) { float v = c0 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
          if (tk1 < nt) { float v = c1 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
        }
        if (rh < l_rows) {
          if (tk0 < nt) { float v = c2 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
          if (tk1 < nt) { float v = c3 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
        }
      }
      if (t0 + 8 < l_n_tokens) __syncthreads();
    } else {
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < l_rows) {
        if (tk0 < nt) { float v = c0 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
        if (tk1 < nt) { float v = c1 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
      }
      if (rh < l_rows) {
        if (tk0 < nt) { float v = c2 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
        if (tk1 < nt) { float v = c3 * l_scale_out; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
      }
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_gu": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm120_nvfp4_moe_gu(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, float l_g_eff_scale, float l_u_eff_scale, coax_v_u32 l_gate_nvfp4, coax_v_u32 l_gate_scales, coax_v_u32 l_up_nvfp4, coax_v_u32 l_up_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 63) != 0) return;
  int64_t rtiles = (l_n_ff_exp + 63) >> 6;
  int64_t act_idx = item / rtiles;
  oa_sm120_pdl_wait();
  if (act_idx >= (int64_t)l_n_active_in.data[1]) return;
  int64_t r0 = (item % rtiles) * 64;

  uint32_t pack = l_mma_tiles.data[act_idx];
  int64_t exp_id = (int64_t)(pack >> 20);
  int64_t off    = (int64_t)((pack >> 6) & 16383u);
  int64_t ce_raw = (int64_t)(pack & 63u);
  int64_t ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);

  int64_t n_k64 = l_n_embd >> 6;
  int64_t qwords = l_n_embd >> 3;
  int64_t exp_rows_g = l_merged_gu ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = exp_id * exp_rows_g;
  int64_t u_base = l_merged_gu ? (exp_id * exp_rows_g + l_n_ff_exp) : (exp_id * l_n_ff_exp);
  const uint32_t *u_nv = l_merged_gu ? l_gate_nvfp4.data : l_up_nvfp4.data;
  const uint32_t *u_sc = l_merged_gu ? l_gate_scales.data : l_up_scales.data;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5; // 4 warps -> 16 rows/warp
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ uint32_t sm_x[32 * 8];
  __shared__ uint32_t sm_xs[32];
  __shared__ uint32_t sm_ti[32];

  if (tid < 32) sm_ti[tid] = (tid < (int)ce) ? l_gather_tok.data[off + tid] : 0u;
  __syncthreads();

  float acc_g[4][4], acc_u[4][4];
  #pragma unroll
  for (int n = 0; n < 4; n++) {
    acc_g[n][0] = acc_g[n][1] = acc_g[n][2] = acc_g[n][3] = 0.0f;
    acc_u[n][0] = acc_u[n][1] = acc_u[n][2] = acc_u[n][3] = 0.0f;
  }

  int64_t gr0 = r0 + warp * 16 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + warp * 16 + g + ((lt & 1) << 3);

  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 128; // 0..255
      int tk_l = idx >> 3;
      int w8 = idx & 7;
      sm_x[idx] = (tk_l < (int)ce) ? l_x_nvfp4.data[(int64_t)sm_ti[tk_l] * qwords + k64 * 8 + w8] : 0u;
    }
    if (tid < 32) {
      sm_xs[tid] = (tid < (int)ce) ? l_x_scales.data[(int64_t)sm_ti[tid] * n_k64 + k64] : 0u;
    }
    uint32_t ga0 = (gr0 < l_n_ff_exp) ? l_gate_nvfp4.data[(g_base + gr0) * qwords + k64 * 8 + lt] : 0u;
    uint32_t ga1 = (gr1 < l_n_ff_exp) ? l_gate_nvfp4.data[(g_base + gr1) * qwords + k64 * 8 + lt] : 0u;
    uint32_t ga2 = (gr0 < l_n_ff_exp) ? l_gate_nvfp4.data[(g_base + gr0) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t ga3 = (gr1 < l_n_ff_exp) ? l_gate_nvfp4.data[(g_base + gr1) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t sfg = (grs < l_n_ff_exp) ? l_gate_scales.data[(g_base + grs) * n_k64 + k64] : 0u;

    uint32_t ua0 = (gr0 < l_n_ff_exp) ? u_nv[(u_base + gr0) * qwords + k64 * 8 + lt] : 0u;
    uint32_t ua1 = (gr1 < l_n_ff_exp) ? u_nv[(u_base + gr1) * qwords + k64 * 8 + lt] : 0u;
    uint32_t ua2 = (gr0 < l_n_ff_exp) ? u_nv[(u_base + gr0) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t ua3 = (gr1 < l_n_ff_exp) ? u_nv[(u_base + gr1) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t sfu = (grs < l_n_ff_exp) ? u_sc[(u_base + grs) * n_k64 + k64] : 0u;
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < 4; n++) {
      if (n * 8 < (int)ce) {
        int cb = n * 8;
        uint32_t b0  = sm_x[(cb + g) * 8 + lt];
        uint32_t b1  = sm_x[(cb + g) * 8 + 4 + lt];
        uint32_t sfb = sm_xs[cb + g];
        oa_sm120_mma_nvfp4_m16n8k64(acc_g[n], ga0, ga1, ga2, ga3, b0, b1, sfg, sfb);
        oa_sm120_mma_nvfp4_m16n8k64(acc_u[n], ua0, ua1, ua2, ua3, b0, b1, sfu, sfb);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int n = 0; n < 4; n++) {
    int64_t tk0 = n * 8 + lt * 2;
    int64_t tk1 = tk0 + 1;
    if (gr0 < l_n_ff_exp && tk0 < ce)
      l_swiglu_out.data[(off + tk0) * l_n_ff_exp + gr0] = oa_sm120_silu(acc_g[n][0] * l_g_eff_scale) * (acc_u[n][0] * l_u_eff_scale);
    if (gr0 < l_n_ff_exp && tk1 < ce)
      l_swiglu_out.data[(off + tk1) * l_n_ff_exp + gr0] = oa_sm120_silu(acc_g[n][1] * l_g_eff_scale) * (acc_u[n][1] * l_u_eff_scale);
    if (gr1 < l_n_ff_exp && tk0 < ce)
      l_swiglu_out.data[(off + tk0) * l_n_ff_exp + gr1] = oa_sm120_silu(acc_g[n][2] * l_g_eff_scale) * (acc_u[n][2] * l_u_eff_scale);
    if (gr1 < l_n_ff_exp && tk1 < ce)
      l_swiglu_out.data[(off + tk1) * l_n_ff_exp + gr1] = oa_sm120_silu(acc_g[n][3] * l_g_eff_scale) * (acc_u[n][3] * l_u_eff_scale);
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_dn": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm120_nvfp4_moe_dn(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, float l_d_eff_scale, coax_v_u32 l_down_nvfp4, coax_v_u32 l_down_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_nvfp4, coax_v_u32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 63) != 0) return;
  int64_t rtiles = (l_n_embd + 63) >> 6;
  int64_t act_idx = item / rtiles;
  oa_sm120_pdl_wait();
  if (act_idx >= (int64_t)l_n_active_in.data[1]) return;
  int64_t r0 = (item % rtiles) * 64;

  uint32_t pack = l_mma_tiles.data[act_idx];
  int64_t exp_id = (int64_t)(pack >> 20);
  int64_t off    = (int64_t)((pack >> 6) & 16383u);
  int64_t ce_raw = (int64_t)(pack & 63u);
  int64_t ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);

  int64_t n_k64 = l_n_ff_exp >> 6;
  int64_t qwords = l_n_ff_exp >> 3;
  int64_t d_base = exp_id * l_n_embd;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ uint32_t sm_h[32 * 8];
  __shared__ uint32_t sm_hs[32];
  __shared__ uint32_t sm_dst[32];

  if (tid < 32) sm_dst[tid] = (tid < (int)ce) ? l_scatter_slot.data[off + tid] : 0u;
  __syncthreads();

  float acc[4][4];
  #pragma unroll
  for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

  int64_t gr0 = r0 + warp * 16 + g;
  int64_t gr1 = gr0 + 8;
  int64_t grs = r0 + warp * 16 + g + ((lt & 1) << 3);

  for (int64_t k64 = 0; k64 < n_k64; k64++) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 128;
      int tk_l = idx >> 3;
      int w8 = idx & 7;
      sm_h[idx] = (tk_l < (int)ce) ? l_h_nvfp4.data[(off + tk_l) * qwords + k64 * 8 + w8] : 0u;
    }
    if (tid < 32) {
      sm_hs[tid] = (tid < (int)ce) ? l_h_scales.data[(off + tid) * n_k64 + k64] : 0u;
    }
    uint32_t a0  = (gr0 < l_n_embd) ? l_down_nvfp4.data[(d_base + gr0) * qwords + k64 * 8 + lt] : 0u;
    uint32_t a1  = (gr1 < l_n_embd) ? l_down_nvfp4.data[(d_base + gr1) * qwords + k64 * 8 + lt] : 0u;
    uint32_t a2  = (gr0 < l_n_embd) ? l_down_nvfp4.data[(d_base + gr0) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t a3  = (gr1 < l_n_embd) ? l_down_nvfp4.data[(d_base + gr1) * qwords + k64 * 8 + 4 + lt] : 0u;
    uint32_t sfa = (grs < l_n_embd) ? l_down_scales.data[(d_base + grs) * n_k64 + k64] : 0u;
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < 4; n++) {
      if (n * 8 < (int)ce) {
        int cb = n * 8;
        uint32_t b0  = sm_h[(cb + g) * 8 + lt];
        uint32_t b1  = sm_h[(cb + g) * 8 + 4 + lt];
        uint32_t sfb = sm_hs[cb + g];
        oa_sm120_mma_nvfp4_m16n8k64(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int n = 0; n < 4; n++) {
    int64_t tk0 = n * 8 + lt * 2;
    int64_t tk1 = tk0 + 1;
    if (gr0 < l_n_embd && tk0 < ce) l_moe_slot_out.data[(int64_t)sm_dst[tk0] * l_n_embd + gr0] = acc[n][0] * l_d_eff_scale;
    if (gr0 < l_n_embd && tk1 < ce) l_moe_slot_out.data[(int64_t)sm_dst[tk1] * l_n_embd + gr0] = acc[n][1] * l_d_eff_scale;
    if (gr1 < l_n_embd && tk0 < ce) l_moe_slot_out.data[(int64_t)sm_dst[tk0] * l_n_embd + gr1] = acc[n][2] * l_d_eff_scale;
    if (gr1 < l_n_embd && tk1 < ce) l_moe_slot_out.data[(int64_t)sm_dst[tk1] * l_n_embd + gr1] = acc[n][3] * l_d_eff_scale;
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_gu_small": r"""extern "C" __global__ OA_LB(256, 3) void q4_sm120_nvfp4_moe_gu_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, float l_g_scale, float l_u_scale, coax_v_u32 l_gate_nvfp4, coax_v_u32 l_gate_scales, coax_v_u32 l_up_nvfp4, coax_v_u32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_f32 l_x_f32, coax_v_f32 l_swiglu_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 63) != 0) return;
  int rtiles = (int)((l_n_ff_exp + 15) >> 4);
  int act_idx = (int)(item / rtiles);
  oa_sm120_pdl_wait();
  if (act_idx >= l_n_active_in.data[0]) return;
  int r_cta = (int)(item % rtiles) * 16;
  if (r_cta >= (int)l_n_ff_exp) return;

  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;

  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20);
  int off    = (int)((pack >> 6) & 16383u);
  int ce     = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int qwords  = (int)(l_n_embd >> 3);
  int n_k64   = (int)(l_n_embd >> 6);
  int n_blk32 = (int)(l_n_embd >> 5);
  int rl = r_cta + g;
  int rh = rl + 8;
  int64_t exp_rows_g = l_merged_gu ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = (int64_t)exp_id * exp_rows_g;
  int64_t u_base = l_merged_gu ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
  const uint32_t *u_nv_ptr = l_merged_gu ? l_gate_nvfp4.data : l_up_nvfp4.data;
  const uint32_t *u_sc_ptr = l_merged_gu ? l_gate_scales.data : l_up_scales.data;

  const uint32_t *gw_l  = (rl < (int)l_n_ff_exp) ? (l_gate_nvfp4.data + (g_base + rl) * qwords) : nullptr;
  const uint32_t *gw_h  = (rh < (int)l_n_ff_exp) ? (l_gate_nvfp4.data + (g_base + rh) * qwords) : nullptr;
  const uint32_t *gsc_l = (rl < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rl) * n_k64) : nullptr;
  const uint32_t *gsc_h = (rh < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rh) * n_k64) : nullptr;
  const uint32_t *uw_l  = (rl < (int)l_n_ff_exp) ? (u_nv_ptr + (u_base + rl) * qwords) : nullptr;
  const uint32_t *uw_h  = (rh < (int)l_n_ff_exp) ? (u_nv_ptr + (u_base + rh) * qwords) : nullptr;
  const uint32_t *usc_l = (rl < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rl) * n_k64) : nullptr;
  const uint32_t *usc_h = (rh < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rh) * n_k64) : nullptr;

  __shared__ float sm_red[8][32][8];

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    const float *xp_g = (g < nt) ? (l_x_f32.data + (int64_t)l_gather_tok.data[off + t0 + g] * l_n_embd) : nullptr;
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    for (int blk32 = warp; blk32 < n_blk32; blk32 += 8) {
      int sh0 = (blk32 & 1) * 16;
      uint32_t gsw_l = (gsc_l != nullptr) ? __ldg(&gsc_l[blk32 >> 1]) : 0u;
      uint32_t gsw_h = (gsc_h != nullptr) ? __ldg(&gsc_h[blk32 >> 1]) : 0u;
      uint32_t usw_l = (usc_l != nullptr) ? __ldg(&usc_l[blk32 >> 1]) : 0u;
      uint32_t usw_h = (usc_h != nullptr) ? __ldg(&usc_h[blk32 >> 1]) : 0u;
      uint32_t gul = (gw_l != nullptr) ? __ldg(&gw_l[blk32 * 4 + lt]) : 0u;
      uint32_t guh = (gw_h != nullptr) ? __ldg(&gw_h[blk32 * 4 + lt]) : 0u;
      uint32_t uul = (uw_l != nullptr) ? __ldg(&uw_l[blk32 * 4 + lt]) : 0u;
      uint32_t uuh = (uw_h != nullptr) ? __ldg(&uw_h[blk32 * 4 + lt]) : 0u;

      uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
      if (xp_g != nullptr) {
        int c0_col = blk32 * 32 + lt * 2;
        float2 f0 = oa_sm120_ldg_f2(xp_g + c0_col);
        float2 f1 = oa_sm120_ldg_f2(xp_g + c0_col + 8);
        float2 f2 = oa_sm120_ldg_f2(xp_g + c0_col + 16);
        float2 f3 = oa_sm120_ldg_f2(xp_g + c0_col + 24);
        b0a = oa_sm120_pack_bf16x2(f0.x, f0.y);
        b1a = oa_sm120_pack_bf16x2(f1.x, f1.y);
        b0b = oa_sm120_pack_bf16x2(f2.x, f2.y);
        b1b = oa_sm120_pack_bf16x2(f3.x, f3.y);
      }

      uint32_t a0, a2, a1, a3;
      oa_sm120_nvfp4_u32_to_a16(gul, oa_sm120_ue4m3_to_f32((gsw_l >> sh0) & 255u), base_l, lt, 0, a0, a2);
      oa_sm120_nvfp4_u32_to_a16(guh, oa_sm120_ue4m3_to_f32((gsw_h >> sh0) & 255u), base_l, lt, 0, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0a, b1a);
      oa_sm120_nvfp4_u32_to_a16(uul, oa_sm120_ue4m3_to_f32((usw_l >> sh0) & 255u), base_l, lt, 0, a0, a2);
      oa_sm120_nvfp4_u32_to_a16(uuh, oa_sm120_ue4m3_to_f32((usw_h >> sh0) & 255u), base_l, lt, 0, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0a, b1a);

      oa_sm120_nvfp4_u32_to_a16(gul, oa_sm120_ue4m3_to_f32((gsw_l >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
      oa_sm120_nvfp4_u32_to_a16(guh, oa_sm120_ue4m3_to_f32((gsw_h >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0b, b1b);
      oa_sm120_nvfp4_u32_to_a16(uul, oa_sm120_ue4m3_to_f32((usw_l >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
      oa_sm120_nvfp4_u32_to_a16(uuh, oa_sm120_ue4m3_to_f32((usw_h >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
      oa_sm120_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0b, b1b);
    }

    sm_red[warp][lane][0] = cg0; sm_red[warp][lane][1] = cg1;
    sm_red[warp][lane][2] = cg2; sm_red[warp][lane][3] = cg3;
    sm_red[warp][lane][4] = cu0; sm_red[warp][lane][5] = cu1;
    sm_red[warp][lane][6] = cu2; sm_red[warp][lane][7] = cu3;
    __syncthreads();
    if (warp == 0) {
      auto sum8 = [&](int ch) {
        return (((sm_red[0][lane][ch] + sm_red[1][lane][ch]) + (sm_red[2][lane][ch] + sm_red[3][lane][ch])) +
                ((sm_red[4][lane][ch] + sm_red[5][lane][ch]) + (sm_red[6][lane][ch] + sm_red[7][lane][ch])));
      };
      float g0 = sum8(0), g1 = sum8(1), g2 = sum8(2), g3 = sum8(3);
      float u0 = sum8(4), u1 = sum8(5), u2 = sum8(6), u3 = sum8(7);
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < (int)l_n_ff_exp) {
        if (tk0 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk0) * l_n_ff_exp + rl] = oa_sm120_silu(g0 * l_g_scale) * (u0 * l_u_scale);
        if (tk1 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk1) * l_n_ff_exp + rl] = oa_sm120_silu(g1 * l_g_scale) * (u1 * l_u_scale);
      }
      if (rh < (int)l_n_ff_exp) {
        if (tk0 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk0) * l_n_ff_exp + rh] = oa_sm120_silu(g2 * l_g_scale) * (u2 * l_u_scale);
        if (tk1 < nt) l_swiglu_out.data[(int64_t)(off + t0 + tk1) * l_n_ff_exp + rh] = oa_sm120_silu(g3 * l_g_scale) * (u3 * l_u_scale);
      }
    }
    if (t0 + 8 < ce) __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_dn_small": r"""extern "C" __global__ OA_LB(256, 4) void q4_sm120_nvfp4_moe_dn_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, float l_d_scale, coax_v_u32 l_down_nvfp4, coax_v_u32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_f32 l_h_f32, coax_v_f32 l_moe_slot_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 63) != 0) return;
  int64_t rtiles = (l_n_embd + 63) >> 6;
  int64_t act_idx = item / rtiles;
  oa_sm120_pdl_wait();
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;
  int64_t r_cta = (item % rtiles) * 64;
  if (r_cta >= l_n_embd) return;

  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int r_warp = warp >> 1;
  int k_warp = warp & 1;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;

  uint32_t pack = l_active_exp.data[act_idx];
  int64_t exp_id = (int64_t)(pack >> 20);
  int64_t off    = (int64_t)((pack >> 6) & 16383u);
  int64_t ce     = (int64_t)(pack & 63u);
  if (ce < 1) ce = 1;

  int64_t qwords = l_n_ff_exp >> 3;
  int64_t n_k64  = l_n_ff_exp >> 6;
  int n_blk32    = (int)(l_n_ff_exp >> 5);
  int64_t rl = r_cta + r_warp * 16 + g;
  int64_t rh = rl + 8;
  int64_t d_exp_base = exp_id * l_n_embd;
  const uint32_t *dw_l  = (rl < l_n_embd) ? (l_down_nvfp4.data + (d_exp_base + rl) * qwords) : nullptr;
  const uint32_t *dw_h  = (rh < l_n_embd) ? (l_down_nvfp4.data + (d_exp_base + rh) * qwords) : nullptr;
  const uint32_t *dsc_l = (rl < l_n_embd) ? (l_down_scales.data + (d_exp_base + rl) * n_k64) : nullptr;
  const uint32_t *dsc_h = (rh < l_n_embd) ? (l_down_scales.data + (d_exp_base + rh) * n_k64) : nullptr;

  __shared__ uint32_t sm_h[8][256];
  __shared__ float sm_red[2][4][32][4];
  __shared__ int64_t sm_dst[8];

  for (int64_t t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (int)(ce - t0);
    if (tid < 8) sm_dst[tid] = (tid < nt) ? (int64_t)l_scatter_slot.data[off + t0 + tid] : 0;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int blk_t = 0; blk_t < n_blk32; blk_t += 16) {
      int sub_blks = (n_blk32 - blk_t > 16) ? 16 : (n_blk32 - blk_t);
      int pairs = sub_blks * 16;
      for (int idx = tid; idx < 8 * pairs; idx += 256) {
        int tk = idx / pairs;
        int pr = idx % pairs;
        if (tk < nt) {
          float2 f = oa_sm120_ldg_f2(l_h_f32.data + (off + t0 + tk) * l_n_ff_exp + blk_t * 32 + pr * 2);
          sm_h[tk][pr] = oa_sm120_pack_bf16x2(f.x, f.y);
        } else {
          sm_h[tk][pr] = 0u;
        }
      }
      __syncthreads();

      for (int lb = k_warp; lb < sub_blks; lb += 2) {
        int blk32 = blk_t + lb;
        int sh0 = (blk32 & 1) * 16;
        uint32_t dsw_l = (dsc_l != nullptr) ? __ldg(&dsc_l[blk32 >> 1]) : 0u;
        uint32_t dsw_h = (dsc_h != nullptr) ? __ldg(&dsc_h[blk32 >> 1]) : 0u;
        uint32_t ul = (dw_l != nullptr) ? __ldg(&dw_l[blk32 * 4 + lt]) : 0u;
        uint32_t uh = (dw_h != nullptr) ? __ldg(&dw_h[blk32 * 4 + lt]) : 0u;
        int hb = lb * 16;
        uint32_t b0a = sm_h[g][hb + lt];
        uint32_t b1a = sm_h[g][hb + 4 + lt];
        uint32_t b0b = sm_h[g][hb + 8 + lt];
        uint32_t b1b = sm_h[g][hb + 12 + lt];
        uint32_t a0, a2, a1, a3;
        oa_sm120_nvfp4_u32_to_a16(ul, oa_sm120_ue4m3_to_f32((dsw_l >> sh0) & 255u), base_l, lt, 0, a0, a2);
        oa_sm120_nvfp4_u32_to_a16(uh, oa_sm120_ue4m3_to_f32((dsw_h >> sh0) & 255u), base_l, lt, 0, a1, a3);
        oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
        oa_sm120_nvfp4_u32_to_a16(ul, oa_sm120_ue4m3_to_f32((dsw_l >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
        oa_sm120_nvfp4_u32_to_a16(uh, oa_sm120_ue4m3_to_f32((dsw_h >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
        oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
      }
      if (blk_t + 16 < n_blk32) __syncthreads();
    }

    sm_red[k_warp][r_warp][lane][0] = c0; sm_red[k_warp][r_warp][lane][1] = c1;
    sm_red[k_warp][r_warp][lane][2] = c2; sm_red[k_warp][r_warp][lane][3] = c3;
    __syncthreads();
    if (k_warp == 0) {
      c0 = sm_red[0][r_warp][lane][0] + sm_red[1][r_warp][lane][0];
      c1 = sm_red[0][r_warp][lane][1] + sm_red[1][r_warp][lane][1];
      c2 = sm_red[0][r_warp][lane][2] + sm_red[1][r_warp][lane][2];
      c3 = sm_red[0][r_warp][lane][3] + sm_red[1][r_warp][lane][3];
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < l_n_embd) {
        if (tk0 < nt) l_moe_slot_out.data[sm_dst[tk0] * l_n_embd + rl] = c0 * l_d_scale;
        if (tk1 < nt) l_moe_slot_out.data[sm_dst[tk1] * l_n_embd + rl] = c1 * l_d_scale;
      }
      if (rh < l_n_embd) {
        if (tk0 < nt) l_moe_slot_out.data[sm_dst[tk0] * l_n_embd + rh] = c2 * l_d_scale;
        if (tk1 < nt) l_moe_slot_out.data[sm_dst[tk1] * l_n_embd + rh] = c3 * l_d_scale;
      }
    }
    if (t0 + 8 < ce) __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_fa4_qsa": r"""extern "C" __global__ __launch_bounds__(256, 1) void q4_sm120_fa4_qsa(int64_t coax_items, int64_t l_n_tokens, int64_t l_past_len, int64_t l_dense, int64_t l_union_stride, int64_t l_kv_mode, int64_t l_head_dim, int64_t l_n_head_kv, int64_t l_gqa, int64_t l_has_gate, coax_v_f32 l_q_in, coax_v_f32 l_gate_in, coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u32 l_union_blocks, coax_v_s32 l_union_counts, coax_v_f32 l_attn_out) {
#if OA_SM120A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_n_head_kv <= 0 || l_gqa <= 0 || l_gqa > 16 || (l_head_dim != 256 && l_head_dim != 128)) return;
  int64_t qg = item / l_n_head_kv;
  int64_t hkv = item % l_n_head_kv;
  int64_t q_step = l_dense ? 8 : 4;
  int64_t tok0 = qg * q_step;
  if (tok0 >= l_n_tokens) return;
  int64_t nq = (tok0 + q_step <= l_n_tokens) ? q_step : (l_n_tokens - tok0);
  int64_t n_head = l_n_head_kv * l_gqa;
  int64_t max_valid_cell = l_past_len + l_n_tokens;
  int64_t n_iter = l_dense ? (((l_past_len + tok0 + nq - 1) >> 2) + 1) : (int64_t)l_union_counts.data[qg];
  int64_t n_tiles = (n_iter + 3) >> 2; // 4 QSA 4-token blocks = 16 KV cells per async tile
  int64_t blks_per_hd = l_head_dim >> 5;
  int hd = (int)l_head_dim;
  float scale = (hd == 256) ? 0.0625f : 0.0883883476f;
  const float LOG2E = 1.4426950408889634f;

  // Static SMEM <= 45.6 KB:
  //   sm_q[16 * 256] bf16  = 8 KB
  //   sm_k[2][16 * 256] bf16 = 16 KB (double-buffered async KV stage!)
  //   sm_v[2][16 * 256] bf16 = 16 KB (double-buffered async KV stage!)
  //   sm_s[4][16 * 16] f32 = 4 KB (4-warp K-split partial scores)
  //   sm_p[16 * 16] bf16   = 0.5 KB (softmax weights P)
  //   sm_meta[2][16] s32/u32 = 0.25 KB
  __shared__ uint16_t sm_q[16 * 256];
  __shared__ uint16_t sm_k[2][16 * 256];
  __shared__ uint16_t sm_v[2][16 * 256];
  __shared__ float    sm_s[4][16 * 16];
  __shared__ uint16_t sm_p[16 * 16];
  __shared__ int32_t  sm_cell[2][16];
  __shared__ uint32_t sm_mask[2][16];

  int tid = (int)threadIdx.x;
  int wg  = tid >> 7;        // 0 = Consumer (warps 0..3), 1 = Producer (warps 4..7)
  int w   = (tid >> 5) & 3;  // 0..3 within warp-group
  int ln  = tid & 31;
  int g   = ln >> 2;         // 0..7
  int lt  = ln & 3;          // 0..3
  int d_per_w = hd >> 2;     // 64 for hd=256, 32 for hd=128
  int total_qrows = (int)(nq * l_gqa);

  auto decode_kv_elem = [&](const uint16_t *cache, int64_t cell, int d) -> uint16_t {
    if (l_kv_mode == 0) {
      return cache[(cell * l_n_head_kv + hkv) * hd + d];
    }
    float val = 0.0f;
    if (l_kv_mode == 1) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 17;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      uint32_t wk = (uint32_t)cache[bu + 1 + (l >> 1)];
      int8_t sb = (int8_t)((wk >> ((l & 1) * 8)) & 255u);
      val = dk * (float)sb;
    } else if (l_kv_mode == 2) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 9;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      uint32_t wk = (uint32_t)cache[bu + 1 + (l >> 2)];
      int q4 = (int)((wk >> ((l & 3) * 4)) & 15u) - 8;
      val = dk * (float)q4;
    } else if (l_kv_mode == 3) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 17;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      uint32_t wk = (uint32_t)cache[bu + 1 + (l >> 1)];
      uint32_t h2 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)((wk >> ((l & 1) * 8)) & 255u));
      val = dk * oa_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
    } else {
      val = oa_sm120_bf16_to_f32(cache[(cell * l_n_head_kv + hkv) * hd + d]);
    }
    return oa_sm120_f32_to_f16(val);
  };

  auto stage_kv_tile = [&](int st, int64_t tile_idx, int prod_tid) {
    int64_t ui0 = tile_idx * 4;
    if (prod_tid < 16) {
      int bi = prod_tid >> 2;
      int sub = prod_tid & 3;
      int64_t ui = ui0 + bi;
      if (ui < n_iter) {
        uint32_t entry = l_dense ? (((uint32_t)ui << 4) | 15u) : l_union_blocks.data[qg * l_union_stride + ui];
        int64_t cell = ((int64_t)(entry >> 4)) * 4 + sub;
        sm_cell[st][prod_tid] = (cell < max_valid_cell) ? (int32_t)cell : -1;
        sm_mask[st][prod_tid] = entry & 15u;
      } else {
        sm_cell[st][prod_tid] = -1;
        sm_mask[st][prod_tid] = 0u;
      }
    }
    asm volatile("bar.sync 3, 128;\n" ::: "memory");
    int tot = 16 * hd;
    for (int idx = prod_tid; idx < tot; idx += 128) {
      int c = idx / hd;
      int d = idx % hd;
      int32_t cell = sm_cell[st][c];
      if (cell >= 0) {
        sm_k[st][idx] = decode_kv_elem(l_k_cache.data, (int64_t)cell, d);
        sm_v[st][idx] = decode_kv_elem(l_v_cache.data, (int64_t)cell, d);
      } else {
        sm_k[st][idx] = 0u;
        sm_v[st][idx] = 0u;
      }
    }
  };

  oa_sm120_pdl_wait();

  // Process Q rows in chunks of 16 (supports any total_qrows up to 128, e.g. 64 for 8x8 QSA)
  for (int qbase = 0; qbase < total_qrows; qbase += 16) {
    int qcnt = (qbase + 16 <= total_qrows) ? 16 : (total_qrows - qbase);

    // Load Q chunk [qcnt, hd] into sm_q (scaled by 1/sqrt(hd))
    for (int idx = tid; idx < 16 * hd; idx += 256) {
      int qr = idx / hd;
      int d  = idx % hd;
      if (qr < qcnt) {
        int qidx = qbase + qr;
        int qt = qidx / (int)l_gqa;
        int gh = qidx % (int)l_gqa;
        int64_t hq = hkv * l_gqa + gh;
        int64_t qb = ((tok0 + qt) * n_head + hq) * hd;
        sm_q[idx] = oa_sm120_f32_to_f16(l_q_in.data[qb + d] * scale);
      } else {
        sm_q[idx] = 0u;
      }
    }
    __syncthreads();

    // Consumer registers (WG0): 32 floats max for O (16x64 for hd=256, 16x32 for hd=128)
    float o_acc[8][4];
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    if (wg == 0) {
      #pragma unroll
      for (int c = 0; c < 8; c++) o_acc[c][0] = o_acc[c][1] = o_acc[c][2] = o_acc[c][3] = 0.0f;
    }

    // Async warp-group double-buffered KV pipeline:
    //   Stage 0 preloaded by WG1 before loop; inside loop WG1 stages tile t+1 while WG0 computes tile t!
    if (n_tiles > 0 && wg == 1) {
      stage_kv_tile(0, 0, tid - 128);
    }
    __syncthreads();

    for (int64_t t_idx = 0; t_idx < n_tiles; t_idx++) {
      int cur = (int)(t_idx & 1);
      int nxt = cur ^ 1;
      if (wg == 1) {
        if (t_idx + 1 < n_tiles) {
          stage_kv_tile(nxt, t_idx + 1, tid - 128);
        }
      } else {
        // WG0 Consumer:
        // 1) Q * K^T partial over this warp's d-slice [w*d_per_w .. +d_per_w] using m16n8k16 BF16 Tensor Cores!
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        int d_start = w * d_per_w;
        int k_steps = d_per_w >> 4;
        for (int ks = 0; ks < k_steps; ks++) {
          int d0 = d_start + ks * 16;
          uint32_t a0 = ((uint32_t)sm_q[g * hd + d0 + lt * 2]) | ((uint32_t)sm_q[g * hd + d0 + lt * 2 + 1] << 16);
          uint32_t a1 = ((uint32_t)sm_q[(g + 8) * hd + d0 + lt * 2]) | ((uint32_t)sm_q[(g + 8) * hd + d0 + lt * 2 + 1] << 16);
          uint32_t a2 = ((uint32_t)sm_q[g * hd + d0 + 8 + lt * 2]) | ((uint32_t)sm_q[g * hd + d0 + 8 + lt * 2 + 1] << 16);
          uint32_t a3 = ((uint32_t)sm_q[(g + 8) * hd + d0 + 8 + lt * 2]) | ((uint32_t)sm_q[(g + 8) * hd + d0 + 8 + lt * 2 + 1] << 16);

          uint32_t b00 = ((uint32_t)sm_k[cur][g * hd + d0 + lt * 2]) | ((uint32_t)sm_k[cur][g * hd + d0 + lt * 2 + 1] << 16);
          uint32_t b01 = ((uint32_t)sm_k[cur][g * hd + d0 + 8 + lt * 2]) | ((uint32_t)sm_k[cur][g * hd + d0 + 8 + lt * 2 + 1] << 16);
          oa_sm120_mma_f16_m16n8k16(s0, a0, a1, a2, a3, b00, b01);

          uint32_t b10 = ((uint32_t)sm_k[cur][(g + 8) * hd + d0 + lt * 2]) | ((uint32_t)sm_k[cur][(g + 8) * hd + d0 + lt * 2 + 1] << 16);
          uint32_t b11 = ((uint32_t)sm_k[cur][(g + 8) * hd + d0 + 8 + lt * 2]) | ((uint32_t)sm_k[cur][(g + 8) * hd + d0 + 8 + lt * 2 + 1] << 16);
          oa_sm120_mma_f16_m16n8k16(s1, a0, a1, a2, a3, b10, b11);
        }
        sm_s[w][g * 16 + lt * 2 + 0]       = s0[0];
        sm_s[w][g * 16 + lt * 2 + 1]       = s0[1];
        sm_s[w][(g + 8) * 16 + lt * 2 + 0] = s0[2];
        sm_s[w][(g + 8) * 16 + lt * 2 + 1] = s0[3];
        sm_s[w][g * 16 + 8 + lt * 2 + 0]       = s1[0];
        sm_s[w][g * 16 + 8 + lt * 2 + 1]       = s1[1];
        sm_s[w][(g + 8) * 16 + 8 + lt * 2 + 0] = s1[2];
        sm_s[w][(g + 8) * 16 + 8 + lt * 2 + 1] = s1[3];
        asm volatile("bar.sync 2, 128;\n" ::: "memory");

        // 2) Online softmax with Blackwell FA4 degree-5 FMA polynomial exp2 (0 SFU ex2!)
        auto do_row_softmax = [&](int qr, float &m_val, float &l_val, float &out_alpha) {
          float scores[4];
          int qidx = qbase + qr;
          int qt = (qr < qcnt) ? (qidx / (int)l_gqa) : 0;
          int64_t pos_q = l_past_len + tok0 + qt;
          float rmax = m_val;
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            int col = lt * 4 + k4;
            int32_t cell = sm_cell[cur][col];
            uint32_t m4  = sm_mask[cur][col];
            bool ok = (qr < qcnt) && (cell >= 0) && ((int64_t)cell <= pos_q) && (l_dense || (((m4 >> qt) & 1u) != 0u));
            float sv = ok ? (sm_s[0][qr * 16 + col] + sm_s[1][qr * 16 + col] + sm_s[2][qr * 16 + col] + sm_s[3][qr * 16 + col]) : -1e30f;
            scores[k4] = sv;
            rmax = fmaxf(rmax, sv);
          }
          rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
          rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
          float alpha = (m_val <= -1e29f) ? 0.0f : oa_sm120_fast_exp2((m_val - rmax) * LOG2E);
          float lsum = 0.0f;
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            int col = lt * 4 + k4;
            float wv = (scores[k4] > -1e29f) ? oa_sm120_fast_exp2((scores[k4] - rmax) * LOG2E) : 0.0f;
            lsum += wv;
            if (w == 0) sm_p[qr * 16 + col] = oa_sm120_f32_to_f16(wv);
          }
          lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
          lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
          l_val = l_val * alpha + lsum;
          m_val = rmax;
          out_alpha = alpha;
        };

        float a_lo = 1.0f, a_hi = 1.0f;
        do_row_softmax(g,     m_lo, l_lo, a_lo);
        do_row_softmax(g + 8, m_hi, l_hi, a_hi);
        asm volatile("bar.sync 2, 128;\n" ::: "memory");

        // Rescale O accumulators and run P * V using m16n8k16 BF16 Tensor Cores!
        int n_chunks = d_per_w >> 3; // 8 for hd=256, 4 for hd=128
        uint32_t pa0 = ((uint32_t)sm_p[g * 16 + lt * 2]) | ((uint32_t)sm_p[g * 16 + lt * 2 + 1] << 16);
        uint32_t pa1 = ((uint32_t)sm_p[(g + 8) * 16 + lt * 2]) | ((uint32_t)sm_p[(g + 8) * 16 + lt * 2 + 1] << 16);
        uint32_t pa2 = ((uint32_t)sm_p[g * 16 + 8 + lt * 2]) | ((uint32_t)sm_p[g * 16 + 8 + lt * 2 + 1] << 16);
        uint32_t pa3 = ((uint32_t)sm_p[(g + 8) * 16 + 8 + lt * 2]) | ((uint32_t)sm_p[(g + 8) * 16 + 8 + lt * 2 + 1] << 16);

        #pragma unroll
        for (int c = 0; c < 8; c++) {
          if (c < n_chunks) {
            o_acc[c][0] *= a_lo; o_acc[c][1] *= a_lo;
            o_acc[c][2] *= a_hi; o_acc[c][3] *= a_hi;
            int dcol = d_start + c * 8 + g;
            // V is [16, hd]; for P*V (16x16 * 16x8), B col-major needs K=lt*2..+1 along rows of sm_v!
            uint32_t vb0 = ((uint32_t)sm_v[cur][(lt * 2) * hd + dcol]) | ((uint32_t)sm_v[cur][(lt * 2 + 1) * hd + dcol] << 16);
            uint32_t vb1 = ((uint32_t)sm_v[cur][(8 + lt * 2) * hd + dcol]) | ((uint32_t)sm_v[cur][(8 + lt * 2 + 1) * hd + dcol] << 16);
            oa_sm120_mma_f16_m16n8k16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
          }
        }
      }
      __syncthreads();
    }

    // Write normalized (+ optional sigmoid-gated) O chunk to global attn_out
    if (wg == 0) {
      float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
      float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
      int d_start = w * d_per_w;
      int n_chunks = d_per_w >> 3;
      auto store_elem = [&](int qr, int d, float val) {
        if (qr >= qcnt) return;
        int qidx = qbase + qr;
        int qt = qidx / (int)l_gqa;
        int gh = qidx % (int)l_gqa;
        int64_t hq = hkv * l_gqa + gh;
        int64_t qb = ((tok0 + qt) * n_head + hq) * hd + d;
        l_attn_out.data[qb] = l_has_gate ? (val * oa_sm120_sigmoid(l_gate_in.data[qb])) : val;
      };
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        if (c < n_chunks) {
          int d0 = d_start + c * 8 + lt * 2;
          store_elem(g,     d0 + 0, o_acc[c][0] * inv_lo);
          store_elem(g,     d0 + 1, o_acc[c][1] * inv_lo);
          store_elem(g + 8, d0 + 0, o_acc[c][2] * inv_hi);
          store_elem(g + 8, d0 + 1, o_acc[c][3] * inv_hi);
        }
      }
    }
    __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"ps_wb_moe_dedup_512": r"""extern "C" __global__ OA_LB(256, 4) void ps_wb_moe_dedup_512(int64_t coax_items, int64_t l_n_tokens, int64_t l_top_k, int64_t l_num_experts, coax_v_s32 l_route_ids, coax_v_u32 l_gather_tok_out, coax_v_u32 l_scatter_slot_out, coax_v_u32 l_active_exp_out, coax_v_s32 l_n_active_out) {
  (void)coax_items;
  if (blockIdx.x != 0) return;
#if OA_SM120A_ENABLED
  oa_sm120_pdl_wait();
#endif
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt   = (int)l_n_tokens;
  const int tk   = (int)l_top_k;
  const int ne   = (int)l_num_experts;
  const int total = nt * tk;
  if (nt < 1 || nt > 8 || tk < 1 || tk > 8 || ne < 1 || ne > 512) return;

  __shared__ unsigned int sm_mask[16];
  __shared__ int          sm_rids[64];
  __shared__ int          sm_word_cnt[16];
  __shared__ int          sm_word_off[16];
  __shared__ int          sm_uniq_ids[64];
  __shared__ int          sm_counts[64];
  __shared__ int          sm_offsets[65];
  __shared__ int          sm_n_unique;

  if (tid < 16) sm_mask[tid] = 0u;
  if (tid < 64) sm_rids[tid] = -1;
  __syncthreads();

  /* Phase 1: Populate 512-bit active-expert bitmask (16 x uint32_t) in shared memory. */
  if (tid < total) {
    int eid = (int)l_route_ids.data[tid];
    sm_rids[tid] = eid;
    if (eid >= 0 && eid < ne && eid < 512) {
      atomicOr(&sm_mask[eid >> 5], 1u << (eid & 31));
    }
  }
  __syncthreads();

  /* Phase 2: Warp-ballot compaction over all 16 x 32 = 512 bits (2 passes x 8 warps). */
  #pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    int widx = pass * 8 + warp;
    unsigned int wbits = sm_mask[widx];
    int is_act = ((wbits >> lane) & 1u) ? 1 : 0;
    unsigned int bmask = __ballot_sync(0xffffffffu, is_act);
    if (lane == 0) sm_word_cnt[widx] = __popc(bmask);
  }
  __syncthreads();

  if (warp == 0 && lane == 0) {
    int acc = 0;
    #pragma unroll
    for (int w = 0; w < 16; w++) {
      sm_word_off[w] = acc;
      acc += sm_word_cnt[w];
    }
    sm_n_unique = acc;
  }
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    int widx = pass * 8 + warp;
    unsigned int wbits = sm_mask[widx];
    int is_act = ((wbits >> lane) & 1u) ? 1 : 0;
    unsigned int bmask = __ballot_sync(0xffffffffu, is_act);
    if (is_act) {
      unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
      int u = sm_word_off[widx] + __popc(bmask & lower_mask);
      if (u < 64) sm_uniq_ids[u] = widx * 32 + lane;
    }
  }
  __syncthreads();

  const int n_uniq = sm_n_unique;

  /* Phase 3: Per-unique-expert warp-ballot scan across all <= 64 slots to count occurrences. */
  for (int u = warp; u < n_uniq; u += 8) {
    int eid = sm_uniq_ids[u];
    int m0_hit = (lane < total && sm_rids[lane] == eid) ? 1 : 0;
    int m1_hit = ((lane + 32) < total && sm_rids[lane + 32] == eid) ? 1 : 0;
    unsigned int b0 = __ballot_sync(0xffffffffu, m0_hit);
    unsigned int b1 = __ballot_sync(0xffffffffu, m1_hit);
    if (lane == 0) sm_counts[u] = __popc(b0) + __popc(b1);
  }
  __syncthreads();

  if (warp == 0 && lane == 0) {
    int cur = 0;
    for (int u = 0; u < n_uniq; u++) {
      sm_offsets[u] = cur;
      cur += sm_counts[u];
    }
    sm_offsets[n_uniq] = cur;
    l_n_active_out.data[0] = (int32_t)n_uniq;
  }
  __syncthreads();

  /* Phase 4: Populate CSR gather_tok / scatter_slot and packed active_exp (full cnt <= 8, unsplit!). */
  for (int u = warp; u < n_uniq; u += 8) {
    int eid = sm_uniq_ids[u];
    int base_off = sm_offsets[u];
    int m0_hit = (lane < total && sm_rids[lane] == eid) ? 1 : 0;
    int m1_hit = ((lane + 32) < total && sm_rids[lane + 32] == eid) ? 1 : 0;
    unsigned int b0 = __ballot_sync(0xffffffffu, m0_hit);
    unsigned int b1 = __ballot_sync(0xffffffffu, m1_hit);
    unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    int c0 = __popc(b0);
    if (m0_hit) {
      int idx = base_off + __popc(b0 & lower_mask);
      l_gather_tok_out.data[idx]   = (uint32_t)(lane / tk);
      l_scatter_slot_out.data[idx] = (uint32_t)lane;
    }
    if (m1_hit) {
      int idx = base_off + c0 + __popc(b1 & lower_mask);
      int s = lane + 32;
      l_gather_tok_out.data[idx]   = (uint32_t)(s / tk);
      l_scatter_slot_out.data[idx] = (uint32_t)s;
    }
  }
  if (tid < n_uniq) {
    l_active_exp_out.data[tid] = ((uint32_t)sm_uniq_ids[tid] << 20) | ((uint32_t)sm_offsets[tid] << 6) | (uint32_t)sm_counts[tid];
  }
#if OA_SM120A_ENABLED
  oa_sm120_pdl_launch_dependents();
#endif
}""",

"q4_dp4a_q8s": r"""static __device__ __forceinline__ float oa_q8s_f16_to_f32(uint16_t h) {
  float r;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}
extern "C" __global__ OA_LB(128, 4) void q4_dp4a_q8s(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_q_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_f32 l_out) {
  if (l_x_dm.data[0] == 0xffffffffu) return;
  const int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  const int tid  = (int)threadIdx.x;
  const int sg   = tid >> 5;
  const int lane = tid & 31;
  const int nb_b = (l_nb <= 1) ? 1 : ((l_nb <= 8) ? (int)l_nb : 8);
  const int bpr  = (int)(l_cols >> 5);
  const int rows = (int)l_rows;
  const uint4 *qs4  = reinterpret_cast<const uint4 *>(l_qs.data);
  const uint4 *xqs4 = reinterpret_cast<const uint4 *>(l_x_qs.data);

  if (rows <= 260 && (bpr & 15) == 0) {
    __shared__ float mid[4][8];
    const int r = (int)item;
    const int st16_cnt = bpr >> 4;
    const int s4_lim   = (st16_cnt + 3) >> 2;
    const int b_rel = lane >> 1;
    const int half  = lane & 1;
    if (nb_b == 1) {
      float acc0 = 0.0f;
      if (r < rows) {
        const int64_t dbase = l_q_blk_off + (int64_t)r * bpr;
        for (int s4 = 0; s4 < s4_lim; s4++) {
          int st16 = s4 * 4 + sg;
          if (st16 < st16_cnt) {
            int blk_l = st16 * 16 + b_rel;
            float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase + blk_l]));
            float dx = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[blk_l]) & 0xFFFFu));
            uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
            uint4 xv = __ldg(&xqs4[blk_l * 2 + half]);
            int dp = __dp4a((int)wv.x, (int)xv.x, 0);
            dp = __dp4a((int)wv.y, (int)xv.y, dp);
            dp = __dp4a((int)wv.z, (int)xv.z, dp);
            dp = __dp4a((int)wv.w, (int)xv.w, dp);
            acc0 += (dw * dx) * (float)dp;
          }
        }
      }
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 8);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      if (lane == 0) mid[sg][0] = acc0;
      __syncthreads();
      if (tid == 0 && r < rows) l_out.data[r] = mid[0][0] + mid[1][0] + mid[2][0] + mid[3][0];
      return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (r < rows) {
      const int64_t dbase = l_q_blk_off + (int64_t)r * bpr;
      for (int s4 = 0; s4 < s4_lim; s4++) {
        int st16 = s4 * 4 + sg;
        if (st16 < st16_cnt) {
          int blk_l = st16 * 16 + b_rel;
          float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase + blk_l]));
          uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            if (k < nb_b) {
              int xb = k * bpr + blk_l;
              float dx = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[xb]) & 0xFFFFu));
              uint4 xv = __ldg(&xqs4[xb * 2 + half]);
              int dp = __dp4a((int)wv.x, (int)xv.x, 0);
              dp = __dp4a((int)wv.y, (int)xv.y, dp);
              dp = __dp4a((int)wv.z, (int)xv.z, dp);
              dp = __dp4a((int)wv.w, (int)xv.w, dp);
              acc[k] += (dw * dx) * (float)dp;
            }
          }
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < nb_b) {
        float v = acc[k];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) mid[sg][k] = v;
      }
    }
    __syncthreads();
    if (tid < nb_b && r < rows) {
      l_out.data[(int64_t)tid * rows + r] = mid[0][tid] + mid[1][tid] + mid[2][tid] + mid[3][tid];
    }
    return;
  }

  if (rows > 260 && (bpr & 15) == 0) {
    const int two_rows = (coax_items <= (((int64_t)rows + 7) >> 3)) ? 1 : 0;
    const int r_cta = two_rows ? ((int)item * 8) : ((int)item * 4);
    if (r_cta >= rows) return;
    const int r0 = two_rows ? (r_cta + sg * 2) : (r_cta + sg);
    const int r1 = two_rows ? (r0 + 1) : rows;
    const int st16_cnt = bpr >> 4;
    const int b_rel = lane >> 1;
    const int half  = lane & 1;
    __shared__ uint4 sh_xqs[8][32];
    __shared__ float sh_xd[8][16];

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int st16 = 0; st16 < st16_cnt; st16++) {
      for (int idx = tid; idx < nb_b * 32; idx += 128) {
        int tk = idx >> 5;
        int ln = idx & 31;
        int xb = tk * bpr + st16 * 16 + (ln >> 1);
        sh_xqs[tk][ln] = __ldg(&xqs4[xb * 2 + (ln & 1)]);
        if ((ln & 1) == 0) sh_xd[tk][ln >> 1] = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[xb]) & 0xFFFFu));
      }
      __syncthreads();

      int blk_l = st16 * 16 + b_rel;
      if (r0 < rows) {
        const int64_t dbase0 = l_q_blk_off + (int64_t)r0 * bpr;
        float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase0 + blk_l]));
        uint4 wv = __ldg(&qs4[(dbase0 + st16 * 16) * 2 + lane]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nb_b) {
            float dx = sh_xd[k][b_rel];
            uint4 xv = sh_xqs[k][lane];
            int dp = __dp4a((int)wv.x, (int)xv.x, 0);
            dp = __dp4a((int)wv.y, (int)xv.y, dp);
            dp = __dp4a((int)wv.z, (int)xv.z, dp);
            dp = __dp4a((int)wv.w, (int)xv.w, dp);
            acc0[k] += (dw * dx) * (float)dp;
          }
        }
      }
      if (r1 < rows) {
        const int64_t dbase1 = l_q_blk_off + (int64_t)r1 * bpr;
        float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase1 + blk_l]));
        uint4 wv = __ldg(&qs4[(dbase1 + st16 * 16) * 2 + lane]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nb_b) {
            float dx = sh_xd[k][b_rel];
            uint4 xv = sh_xqs[k][lane];
            int dp = __dp4a((int)wv.x, (int)xv.x, 0);
            dp = __dp4a((int)wv.y, (int)xv.y, dp);
            dp = __dp4a((int)wv.z, (int)xv.z, dp);
            dp = __dp4a((int)wv.w, (int)xv.w, dp);
            acc1[k] += (dw * dx) * (float)dp;
          }
        }
      }
      __syncthreads();
    }
    if (r0 < rows) {
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nb_b) {
          float v = acc0[k];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          if (lane == 0) l_out.data[(int64_t)k * rows + r0] = v;
        }
      }
    }
    if (r1 < rows) {
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nb_b) {
          float v = acc1[k];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          if (lane == 0) l_out.data[(int64_t)k * rows + r1] = v;
        }
      }
    }
    return;
  }

  __ORIGINAL_BODY__
}""",

"q4_dp4a_q8s_gr_write": r"""extern "C" __global__ OA_LB(128, 8) void q4_dp4a_q8s_gr_write(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_q_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_f32 l_inject, coax_v_f32 l_res_hc_inout) {
  if (l_x_dm.data[0] == 0xffffffffu) return;
  const int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  const int64_t bpr = l_cols >> 5;
  if ((bpr & 15) != 0) return;
  const int tid  = (int)threadIdx.x;
  const int sg   = tid >> 5;
  const int lane = tid & 31;
  const int nb_b = (l_nb <= 1) ? 1 : ((l_nb <= 8) ? (int)l_nb : 8);
  const int64_t r = item * 4 + sg;
  const int64_t st16_cnt = bpr >> 4;
  const int b_rel = lane >> 1;
  const int half  = lane & 1;
  const uint4 *qs4  = reinterpret_cast<const uint4 *>(l_qs.data);
  const uint4 *xqs4 = reinterpret_cast<const uint4 *>(l_x_qs.data);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (r < l_rows) {
    const int64_t dbase = l_q_blk_off + r * bpr;
    for (int64_t st16 = 0; st16 < st16_cnt; st16++) {
      int64_t blk_l = st16 * 16 + b_rel;
      float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase + blk_l]));
      uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
      if (nb_b == 1) {
        float dx = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[blk_l]) & 0xFFFFu));
        uint4 xv = __ldg(&xqs4[blk_l * 2 + half]);
        int dp = __dp4a((int)wv.x, (int)xv.x, 0);
        dp = __dp4a((int)wv.y, (int)xv.y, dp);
        dp = __dp4a((int)wv.z, (int)xv.z, dp);
        dp = __dp4a((int)wv.w, (int)xv.w, dp);
        acc[0] += (dw * dx) * (float)dp;
      } else {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nb_b) {
            int64_t xb = (int64_t)k * bpr + blk_l;
            float dx = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[xb]) & 0xFFFFu));
            uint4 xv = __ldg(&xqs4[xb * 2 + half]);
            int dp = __dp4a((int)wv.x, (int)xv.x, 0);
            dp = __dp4a((int)wv.y, (int)xv.y, dp);
            dp = __dp4a((int)wv.z, (int)xv.z, dp);
            dp = __dp4a((int)wv.w, (int)xv.w, dp);
            acc[k] += (dw * dx) * (float)dp;
          }
        }
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    if (k < nb_b) {
      float v = acc[k];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      if (lane == 0 && r < l_rows) {
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          float inj = l_inject.data[(int64_t)k * 4 + s];
          float gs  = 2.0f / (1.0f + expf(-inj));
          int64_t hb = ((int64_t)k * 4 + s) * l_rows + r;
          l_res_hc_inout.data[hb] += gs * v;
        }
      }
    }
  }
}""",

"q4_proj_bf16_u32": r"""extern "C" __global__ OA_LB(128, 8) void q4_proj_bf16_u32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_w_u32_off, coax_v_u32 l_w_u32, coax_v_f32 l_x, coax_v_f32 l_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0) return;
  int tid  = (int)threadIdx.x;
  int sg   = tid >> 5;
  int lane = tid & 31;
  int r    = (int)item * 4 + sg;
  if (r >= (int)l_rows) return;
  int nb_b = (l_nb <= 1) ? 1 : ((l_nb <= 8) ? (int)l_nb : 8);
  int rw    = (int)(l_cols >> 1);
  int steps = (int)(l_cols >> 8);
  int x4_stride = (int)(l_cols >> 2);
  int64_t rb    = l_w_u32_off + (int64_t)r * rw;
  const uint4  *w4_base = reinterpret_cast<const uint4 *>(l_w_u32.data);
  const float4 *x4_base = reinterpret_cast<const float4 *>(l_x.data);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int st = 0; st < steps; st++) {
    int64_t wo = rb + st * 128 + lane * 4;
    uint4 p = ((wo & 3) == 0) ? __ldg(&w4_base[wo >> 2]) : make_uint4(l_w_u32.data[wo], l_w_u32.data[wo + 1], l_w_u32.data[wo + 2], l_w_u32.data[wo + 3]);
    int c4 = st * 64 + lane * 2;
    {
      float v0 = __uint_as_float(p.x << 16), v1 = __uint_as_float(p.x & 0xffff0000u);
      float v2 = __uint_as_float(p.y << 16), v3 = __uint_as_float(p.y & 0xffff0000u);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nb_b) {
          float4 x0 = __ldg(&x4_base[k * x4_stride + c4]);
          acc[k] = __fmaf_rn(v3, x0.w, __fmaf_rn(v2, x0.z, __fmaf_rn(v1, x0.y, __fmaf_rn(v0, x0.x, acc[k]))));
        }
      }
    }
    {
      float v4 = __uint_as_float(p.z << 16), v5 = __uint_as_float(p.z & 0xffff0000u);
      float v6 = __uint_as_float(p.w << 16), v7 = __uint_as_float(p.w & 0xffff0000u);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nb_b) {
          float4 x1 = __ldg(&x4_base[k * x4_stride + c4 + 1]);
          acc[k] = __fmaf_rn(v7, x1.w, __fmaf_rn(v6, x1.z, __fmaf_rn(v5, x1.y, __fmaf_rn(v4, x1.x, acc[k]))));
        }
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    if (k < nb_b) {
      float v = acc[k];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      if (lane == 0) l_out.data[(int64_t)k * l_rows + r] = v;
    }
  }
}""",

"q4_hc_up_mix_t_dp4a": r"""extern "C" __global__ OA_LB(512, 2) void q4_hc_up_mix_t_dp4a(int64_t coax_items, int64_t l_n_tok, int64_t l_dim, int64_t l_in_stride, int64_t l_has_inject, int64_t l_split_inject, int64_t l_quant_q8, int64_t l_q_blk_off, coax_v_s32 l_gate_ctrl, coax_v_f32 l_lo_inj, coax_v_f32 l_inj_separate, coax_v_u32 l_qs_up, coax_v_u16 l_ds_up, coax_v_f32 l_xn, coax_v_f32 l_inject_out, coax_v_f32 l_mixed_out, coax_v_u32 l_x_qs_out, coax_v_u32 l_x_dm_out) {
  int tid = (int)threadIdx.x;
  int64_t item = (int64_t)blockIdx.x;
  if (l_gate_ctrl.count > 0 && l_gate_ctrl.data[0] == 0) {
    if (item == 0 && l_quant_q8 != 0 && tid == 0) l_x_dm_out.data[0] = 0xffffffffu;
    return;
  }
  if (item >= coax_items || l_n_tok <= 0 || l_dim <= 0) return;
  int64_t up_groups = (l_dim + 31) >> 5;
  int64_t n_t_tiles = (up_groups > 0) ? (coax_items / up_groups) : 1;
  int64_t t_step    = (n_t_tiles > 0 && n_t_tiles * 2 >= l_n_tok) ? 2 : 8;
  int64_t sub_idx = item / up_groups;
  int64_t grp_idx = item % up_groups;
  int64_t t0 = sub_idx * t_step;
  int64_t rem = l_n_tok - t0;
  if (rem <= 0) return;
  int nb_b = (rem <= 1) ? 1 : ((rem <= (int)t_step) ? (int)rem : (int)t_step);
  int64_t hc_dim = l_dim * 4;
  int64_t d0 = grp_idx * 32;

  __shared__ uint32_t sh_xqs[512];
  __shared__ float    sh_xd[64];
  __shared__ float    sh_out[512];

  if (grp_idx == 0 && l_has_inject != 0 && tid < nb_b * 4) {
    int tk = tid >> 2;
    int s  = tid & 3;
    int64_t gt = t0 + tk;
    float raw_inj = (l_split_inject != 0) ? l_inj_separate.data[gt * 4 + s] : l_lo_inj.data[gt * l_in_stride + 256 + s];
    l_inject_out.data[gt * 4 + s] = raw_inj * 0.25f;
  }
  if (tid < nb_b * 64) {
    int sub  = tid & 7;
    int b32  = tid >> 3;
    int tk   = b32 >> 3;
    int blk8 = b32 & 7;
    int64_t lb = (t0 + tk) * l_in_stride + blk8 * 32 + sub * 4;
    float4 lv = __ldg(reinterpret_cast<const float4 *>(l_lo_inj.data + lb));
    float v0 = coax_p_q4_silu(lv.x * 0.25f);
    float v1 = coax_p_q4_silu(lv.y * 0.25f);
    float v2 = coax_p_q4_silu(lv.z * 0.25f);
    float v3 = coax_p_q4_silu(lv.w * 0.25f);
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    sh_xqs[tid] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
    if (sub == 0) sh_xd[b32] = oa_q8s_f16_to_f32(d16);
  }
  __syncthreads();

  int sg    = tid >> 5;
  int lane  = tid & 31;
  int blk16 = lane >> 1;
  int cb    = blk16 & 7;
  int half  = lane & 1;
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(l_qs_up.data);
  const uint4 *sh4 = reinterpret_cast<const uint4 *>(sh_xqs);
  float o_my = 0.0f;

  if (nb_b == 1) {
    uint4 xq = sh4[cb * 2 + half];
    float xd = sh_xd[cb];
    #pragma unroll
    for (int dr = 0; dr < 2; dr++) {
      int64_t d = d0 + sg * 2 + dr;
      float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
      if (lane == 0 && d < l_dim) {
        int64_t xb = t0 * hc_dim + d;
        x0 = l_xn.data[xb]; x1 = l_xn.data[xb + l_dim];
        x2 = l_xn.data[xb + 2 * l_dim]; x3 = l_xn.data[xb + 3 * l_dim];
      }
      float s01 = 0.0f, s23 = 0.0f;
      if (d < l_dim) {
        int64_t b0 = l_q_blk_off + d * 32;
        uint4 wv0 = __ldg(&qs4[b0 * 2 + lane]);
        uint4 wv1 = __ldg(&qs4[(b0 + 16) * 2 + lane]);
        float sc0 = oa_q8s_f16_to_f32(__ldg(&l_ds_up.data[b0 + blk16])) * xd;
        float sc1 = oa_q8s_f16_to_f32(__ldg(&l_ds_up.data[b0 + 16 + blk16])) * xd;
        int dp0 = __dp4a((int)wv0.x, (int)xq.x, 0);
        dp0 = __dp4a((int)wv0.y, (int)xq.y, dp0);
        dp0 = __dp4a((int)wv0.z, (int)xq.z, dp0);
        dp0 = __dp4a((int)wv0.w, (int)xq.w, dp0);
        int dp1 = __dp4a((int)wv1.x, (int)xq.x, 0);
        dp1 = __dp4a((int)wv1.y, (int)xq.y, dp1);
        dp1 = __dp4a((int)wv1.z, (int)xq.z, dp1);
        dp1 = __dp4a((int)wv1.w, (int)xq.w, dp1);
        s01 = sc0 * (float)dp0;
        s23 = sc1 * (float)dp1;
      }
      s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8);
      s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4);
      s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 2);
      s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 1);
      s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 8);
      s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 4);
      s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 2);
      s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 1);
      float g0 = s01, g1 = __shfl_xor_sync(0xFFFFFFFFu, s01, 16);
      float g2 = s23, g3 = __shfl_xor_sync(0xFFFFFFFFu, s23, 16);
      float mv = (x0 * coax_p_q4_sigmoid(g0) + x1 * coax_p_q4_sigmoid(g1) + x2 * coax_p_q4_sigmoid(g2) + x3 * coax_p_q4_sigmoid(g3)) * 0.25f;
      if (lane == 0 && d < l_dim) l_mixed_out.data[t0 * l_dim + d] = mv;
      float mv_b = __shfl_xor_sync(0xFFFFFFFFu, mv, dr);
      if (lane == dr && d < l_dim) o_my = mv_b;
    }
    sh_out[tid] = o_my;
    __syncthreads();
    if (l_quant_q8 != 0 && (l_dim & 31) == 0) {
      int64_t bpr = l_dim >> 5;
      int sub = tid & 7;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (tid < 8 && grp_idx < bpr) {
        int sb_w = sub * 64;
        v0 = sh_out[sb_w + 0]; v1 = sh_out[sb_w + 1]; v2 = sh_out[sb_w + 32]; v3 = sh_out[sb_w + 33];
      }
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
      float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
      uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
      int64_t gblk = t0 * bpr + grp_idx;
      if (tid < 8 && grp_idx < bpr) l_x_qs_out.data[gblk * 8 + sub] = qw;
      int sq = __dp4a((int)qw, 0x01010101, 0);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
      if (tid == 0 && grp_idx < bpr) l_x_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xffffu) << 16);
    }
    return;
  }

  if (nb_b == 2) {
    uint4 xq0 = sh4[(0 * 8 + cb) * 2 + half];
    uint4 xq1 = sh4[(1 * 8 + cb) * 2 + half];
    float xd0 = sh_xd[0 * 8 + cb];
    float xd1 = sh_xd[1 * 8 + cb];
    #pragma unroll
    for (int dr = 0; dr < 2; dr++) {
      int64_t d = d0 + sg * 2 + dr;
      float m_acc = 0.0f;
      #pragma unroll
      for (int sp = 0; sp < 2; sp++) {
        float a0 = 0.0f, a1 = 0.0f;
        if (d < l_dim) {
          int64_t b_sp = l_q_blk_off + d * 32 + sp * 16;
          uint4 wv = __ldg(&qs4[b_sp * 2 + lane]);
          float dw = oa_q8s_f16_to_f32(__ldg(&l_ds_up.data[b_sp + blk16]));
          int dp0 = __dp4a((int)wv.x, (int)xq0.x, 0);
          dp0 = __dp4a((int)wv.y, (int)xq0.y, dp0);
          dp0 = __dp4a((int)wv.z, (int)xq0.z, dp0);
          dp0 = __dp4a((int)wv.w, (int)xq0.w, dp0);
          a0 = (dw * xd0) * (float)dp0;
          int dp1 = __dp4a((int)wv.x, (int)xq1.x, 0);
          dp1 = __dp4a((int)wv.y, (int)xq1.y, dp1);
          dp1 = __dp4a((int)wv.z, (int)xq1.z, dp1);
          dp1 = __dp4a((int)wv.w, (int)xq1.w, dp1);
          a1 = (dw * xd1) * (float)dp1;
        }
        #pragma unroll
        for (int tk = 0; tk < 2; tk++) {
          float v = (tk == 0) ? a0 : a1;
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          float ge = v;
          float go = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          if (lane == dr * 8 + tk && d < l_dim) {
            int64_t xb = (t0 + tk) * hc_dim + d;
            if (sp == 0) {
              m_acc = __ldg(&l_xn.data[xb]) * coax_p_q4_sigmoid(ge) + __ldg(&l_xn.data[xb + l_dim]) * coax_p_q4_sigmoid(go);
            } else {
              m_acc += __ldg(&l_xn.data[xb + 2 * l_dim]) * coax_p_q4_sigmoid(ge);
              m_acc += __ldg(&l_xn.data[xb + 3 * l_dim]) * coax_p_q4_sigmoid(go);
            }
          }
        }
      }
      if (lane >= dr * 8 && lane < dr * 8 + 2 && d < l_dim) {
        int tk_l = lane - dr * 8;
        float mv = m_acc * 0.25f;
        l_mixed_out.data[(t0 + tk_l) * l_dim + d] = mv;
        o_my = mv;
      }
    }
    sh_out[tid] = o_my;
    __syncthreads();
    if (l_quant_q8 != 0 && (l_dim & 31) == 0 && tid < 16) {
      int64_t bpr = l_dim >> 5;
      int tk  = tid >> 3;
      int sub = tid & 7;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (grp_idx < bpr) {
        int sb_w = sub * 64;
        v0 = sh_out[sb_w + tk];
        v1 = sh_out[sb_w + 8 + tk];
        v2 = sh_out[sb_w + 32 + tk];
        v3 = sh_out[sb_w + 40 + tk];
      }
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
      float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
      uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
      if (grp_idx < bpr) {
        int64_t gblk = (t0 + tk) * bpr + grp_idx;
        l_x_qs_out.data[gblk * 8 + sub] = qw;
      }
      int sq = __dp4a((int)qw, 0x01010101, 0);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
      if (sub == 0 && grp_idx < bpr) {
        int64_t gblk = (t0 + tk) * bpr + grp_idx;
        l_x_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xffffu) << 16);
      }
    }
    return;
  }

  #pragma unroll
  for (int dr = 0; dr < 2; dr++) {
    int64_t d = d0 + sg * 2 + dr;
    float m_acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 2; sp++) {
      float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (d < l_dim) {
        int64_t b_sp = l_q_blk_off + d * 32 + sp * 16;
        uint4 wv = __ldg(&qs4[b_sp * 2 + lane]);
        float dw = oa_q8s_f16_to_f32(__ldg(&l_ds_up.data[b_sp + blk16]));
        #pragma unroll
        for (int tk = 0; tk < 8; tk++) {
          if (tk < nb_b) {
            uint4 xq = sh4[(tk * 8 + cb) * 2 + half];
            float xd = sh_xd[tk * 8 + cb];
            int dp = __dp4a((int)wv.x, (int)xq.x, 0);
            dp = __dp4a((int)wv.y, (int)xq.y, dp);
            dp = __dp4a((int)wv.z, (int)xq.z, dp);
            dp = __dp4a((int)wv.w, (int)xq.w, dp);
            a[tk] = (dw * xd) * (float)dp;
          }
        }
      }
      #pragma unroll
      for (int tk = 0; tk < 8; tk++) {
        if (tk < nb_b) {
          float v = a[tk];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          float ge = v;
          float go = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          if (lane == dr * 8 + tk && d < l_dim) {
            int64_t xb = (t0 + tk) * hc_dim + d;
            if (sp == 0) {
              m_acc = __ldg(&l_xn.data[xb]) * coax_p_q4_sigmoid(ge) + __ldg(&l_xn.data[xb + l_dim]) * coax_p_q4_sigmoid(go);
            } else {
              m_acc += __ldg(&l_xn.data[xb + 2 * l_dim]) * coax_p_q4_sigmoid(ge);
              m_acc += __ldg(&l_xn.data[xb + 3 * l_dim]) * coax_p_q4_sigmoid(go);
            }
          }
        }
      }
    }
    if (lane >= dr * 8 && lane < dr * 8 + nb_b && d < l_dim) {
      int tk_l = lane - dr * 8;
      float mv = m_acc * 0.25f;
      l_mixed_out.data[(t0 + tk_l) * l_dim + d] = mv;
      o_my = mv;
    }
  }
  sh_out[tid] = o_my;
  __syncthreads();

  if (l_quant_q8 != 0 && (l_dim & 31) == 0) {
    int64_t bpr = l_dim >> 5;
    int tk  = tid >> 3;
    int sub = tid & 7;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (tk < nb_b && grp_idx < bpr) {
      int sb_w = sub * 64;
      v0 = sh_out[sb_w + tk];
      v1 = sh_out[sb_w + 8 + tk];
      v2 = sh_out[sb_w + 32 + tk];
      v3 = sh_out[sb_w + 40 + tk];
    }
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
    if (tk < nb_b && grp_idx < bpr) {
      int64_t gblk = (t0 + tk) * bpr + grp_idx;
      l_x_qs_out.data[gblk * 8 + sub] = qw;
    }
    int sq = __dp4a((int)qw, 0x01010101, 0);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub == 0 && tk < nb_b && grp_idx < bpr) {
      int64_t gblk = (t0 + tk) * bpr + grp_idx;
      l_x_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xffffu) << 16);
    }
  }
}""",

"q4_gdn_conv_l2": r"""extern "C" __global__ OA_LB(32, 16) void q4_gdn_conv_l2(int64_t coax_items, int64_t l_n_tokens, int64_t l_qkv_stride, int64_t l_save_ring, int64_t l_has_tree, float l_eps, coax_v_s32 l_parent_slots, coax_v_f32 l_qkv_in, coax_v_f32 l_w_conv, coax_v_f32 l_hist, coax_v_f32 l_ring_hist, coax_v_f32 l_conv_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (l_n_tokens > 0 && l_has_tree == 0 && item < 64) {
    /* Register-resident linear T=1..8 depthwise conv1d + L2 norm: loads w_conv and hist ONCE across all t=0..T-1! */
    int lane = (int)threadIdx.x;
    int64_t c0 = item * 128 + lane * 4;
    int64_t hb0 = c0 * 3;
    int64_t wb0 = c0 * 4;
    const float4 *wc4 = reinterpret_cast<const float4 *>(l_w_conv.data + wb0);
    float4 w0 = __ldg(&wc4[0]);
    float4 w1 = __ldg(&wc4[1]);
    float4 w2 = __ldg(&wc4[2]);
    float4 w3 = __ldg(&wc4[3]);
    float h00 = l_hist.data[hb0 + 0], h01 = l_hist.data[hb0 + 1], h02 = l_hist.data[hb0 + 2];
    float h10 = l_hist.data[hb0 + 3], h11 = l_hist.data[hb0 + 4], h12 = l_hist.data[hb0 + 5];
    float h20 = l_hist.data[hb0 + 6], h21 = l_hist.data[hb0 + 7], h22 = l_hist.data[hb0 + 8];
    float h30 = l_hist.data[hb0 + 9], h31 = l_hist.data[hb0 + 10], h32 = l_hist.data[hb0 + 11];
    const int64_t hist_elems = 8192 * 3;
    for (int64_t t = 0; t < l_n_tokens; t++) {
      float4 xv = *reinterpret_cast<const float4 *>(l_qkv_in.data + t * l_qkv_stride + c0);
      float v0 = coax_p_q4_silu(w0.x * h00 + w0.y * h01 + w0.z * h02 + w0.w * xv.x);
      float v1 = coax_p_q4_silu(w1.x * h10 + w1.y * h11 + w1.z * h12 + w1.w * xv.y);
      float v2 = coax_p_q4_silu(w2.x * h20 + w2.y * h21 + w2.z * h22 + w2.w * xv.z);
      float v3 = coax_p_q4_silu(w3.x * h30 + w3.y * h31 + w3.z * h32 + w3.w * xv.w);
      h00 = h01; h01 = h02; h02 = xv.x;
      h10 = h11; h11 = h12; h12 = xv.y;
      h20 = h21; h21 = h22; h22 = xv.z;
      h30 = h31; h31 = h32; h32 = xv.w;
      if (l_save_ring != 0 && t + 1 < l_n_tokens) {
        int64_t rb = t * hist_elems + hb0;
        l_ring_hist.data[rb + 0] = h00; l_ring_hist.data[rb + 1] = h01; l_ring_hist.data[rb + 2] = h02;
        l_ring_hist.data[rb + 3] = h10; l_ring_hist.data[rb + 4] = h11; l_ring_hist.data[rb + 5] = h12;
        l_ring_hist.data[rb + 6] = h20; l_ring_hist.data[rb + 7] = h21; l_ring_hist.data[rb + 8] = h22;
        l_ring_hist.data[rb + 9] = h30; l_ring_hist.data[rb + 10] = h31; l_ring_hist.data[rb + 11] = h32;
      }
      float4 ov;
      if (item < 32) {
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        float inv = 1.0f / sqrtf(ss + l_eps);
        ov = make_float4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
      } else {
        ov = make_float4(v0, v1, v2, v3);
      }
      *reinterpret_cast<float4 *>(l_conv_out.data + t * 8192 + c0) = ov;
    }
    l_hist.data[hb0 + 0] = h00; l_hist.data[hb0 + 1] = h01; l_hist.data[hb0 + 2] = h02;
    l_hist.data[hb0 + 3] = h10; l_hist.data[hb0 + 4] = h11; l_hist.data[hb0 + 5] = h12;
    l_hist.data[hb0 + 6] = h20; l_hist.data[hb0 + 7] = h21; l_hist.data[hb0 + 8] = h22;
    l_hist.data[hb0 + 9] = h30; l_hist.data[hb0 + 10] = h31; l_hist.data[hb0 + 11] = h32;
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_shexp_gu_q8s_dp4a": r"""extern "C" __global__ OA_LB(256, 3) void q4_shexp_gu_q8s_dp4a(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_quant_q8, int64_t l_g_blk_off, int64_t l_u_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_f32 l_swiglu_out, coax_v_u32 l_sh_qs_out, coax_v_u32 l_sh_dm_out) {
  int tid = (int)threadIdx.x;
  int64_t item = (int64_t)blockIdx.x;
  if (l_x_dm.data[0] == 0xffffffffu) {
    if (item == 0 && l_quant_q8 != 0 && tid == 0) l_sh_dm_out.data[0] = 0xffffffffu;
    return;
  }
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0) return;
  __shared__ float sh_out[2048];
  const int nb_b     = (l_nb <= 1) ? 1 : ((l_nb <= 8) ? (int)l_nb : 8);
  const int rows     = (int)l_rows;
  const int bpr      = (int)(l_cols >> 5);
  const int st16_cnt = bpr >> 4;
  const int r0       = (int)item * 32;
  const int sg       = tid >> 5;
  const int lane     = tid & 31;
  const int b_rel    = lane >> 1;
  const int half     = lane & 1;
  const uint4 *qs4   = reinterpret_cast<const uint4 *>(l_qs.data);
  const uint4 *xqs4  = reinterpret_cast<const uint4 *>(l_x_qs.data);

  float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int dr = 0; dr < 4; dr++) {
    int r = r0 + sg * 4 + dr;
    float gs[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
      float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (r < rows) {
        int64_t dbase = ((pass == 0) ? l_g_blk_off : l_u_blk_off) + (int64_t)r * bpr;
        for (int st16 = 0; st16 < st16_cnt; st16++) {
          int blk_l = st16 * 16 + b_rel;
          float dw = oa_q8s_f16_to_f32(__ldg(&l_ds.data[dbase + blk_l]));
          uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            if (k < nb_b) {
              int xb = k * bpr + blk_l;
              float dx = oa_q8s_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[xb]) & 0xFFFFu));
              uint4 xv = __ldg(&xqs4[xb * 2 + half]);
              int dp = __dp4a((int)wv.x, (int)xv.x, 0);
              dp = __dp4a((int)wv.y, (int)xv.y, dp);
              dp = __dp4a((int)wv.z, (int)xv.z, dp);
              dp = __dp4a((int)wv.w, (int)xv.w, dp);
              a[k] += (dw * dx) * (float)dp;
            }
          }
        }
      }
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < nb_b) {
          float sv = a[k];
          sv += __shfl_xor_sync(0xFFFFFFFFu, sv, 16);
          sv += __shfl_xor_sync(0xFFFFFFFFu, sv, 8);
          sv += __shfl_xor_sync(0xFFFFFFFFu, sv, 4);
          sv += __shfl_xor_sync(0xFFFFFFFFu, sv, 2);
          sv += __shfl_xor_sync(0xFFFFFFFFu, sv, 1);
          if (pass == 0) {
            gs[k] = coax_p_q4_silu(sv);
          } else if (lane == dr && r < rows) {
            float mv = gs[k] * sv;
            l_swiglu_out.data[(int64_t)k * rows + r] = mv;
            o[k] = mv;
          }
        }
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) sh_out[tid * 8 + k] = o[k];
  __syncthreads();

  if (l_quant_q8 != 0 && (rows & 31) == 0) {
    int rbpr = rows >> 5;
    int tk   = tid >> 3;
    int sub  = tid & 7;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (tk < nb_b && (int)item < rbpr) {
      int sb = sub * 256 + tk;
      v0 = sh_out[sb + 0]; v1 = sh_out[sb + 8]; v2 = sh_out[sb + 16]; v3 = sh_out[sb + 24];
    }
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
    if (tk < nb_b && (int)item < rbpr) {
      int64_t gblk = (int64_t)tk * rbpr + item;
      l_sh_qs_out.data[gblk * 8 + sub] = qw;
    }
    int sq = __dp4a((int)qw, 0x01010101, 0);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub == 0 && tk < nb_b && (int)item < rbpr) {
      int64_t gblk = (int64_t)tk * rbpr + item;
      l_sh_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xffffu) << 16);
    }
  }
}""",

"q4_gdn_scan_warp4": r"""extern "C" __global__ OA_LB(128, 4) void q4_gdn_scan_warp4(int64_t coax_items, int64_t l_n_k_heads, int64_t l_n_v_heads, int64_t l_n_tokens, int64_t l_conv_stride, int64_t l_ba_stride, int64_t l_alpha_off, int64_t l_has_split_alpha, int64_t l_use_bf16, int64_t l_save_rank1, int64_t l_rank1_layer_off, coax_v_f32 l_conv_buf, coax_v_f32 l_ba_buf, coax_v_f32 l_alpha_buf, coax_v_f32 l_ssm_a, coax_v_f32 l_ssm_dt_bias, coax_v_u16 l_state_bf16, coax_v_f32 l_state_f32, coax_v_f32 l_rank1_log, coax_v_f32 l_raw_ho_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0) return;
  int hv      = (int)(item >> 3);
  int jv_tile = (int)(item & 7);
  int jv_cta  = jv_tile * 16;
  int hk      = hv % (int)l_n_k_heads;
  int64_t key_dim = l_n_k_heads * 128;
  int64_t val_dim = l_n_v_heads * 128;
  const float inv_sqrt_d = 0.08838834764831845f;
  int64_t s_head_base = (int64_t)hv * 16384;
  float a_val = __ldg(&l_ssm_a.data[hv]);
  float dt_b  = __ldg(&l_ssm_dt_bias.data[hv]);

  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int jv0  = jv_cta + warp * 4;
  int ik0  = lane * 4;
  int64_t sb = s_head_base + ik0 * 128 + jv0;

  float s00, s01, s02, s03, s10, s11, s12, s13, s20, s21, s22, s23, s30, s31, s32, s33;
  #define OA_GDN_UNPACK4_BF16(u2v, a, b, c, d) do { \
    (a) = __uint_as_float(((u2v).x & 0xFFFFu) << 16); \
    (b) = __uint_as_float((u2v).x & 0xFFFF0000u); \
    (c) = __uint_as_float(((u2v).y & 0xFFFFu) << 16); \
    (d) = __uint_as_float((u2v).y & 0xFFFF0000u); \
  } while (0)
  #define OA_GDN_PACK4_BF16(a, b, c, d) make_uint2( \
    (uint32_t)coax_p_q4_f32_to_bf16(a) | ((uint32_t)coax_p_q4_f32_to_bf16(b) << 16), \
    (uint32_t)coax_p_q4_f32_to_bf16(c) | ((uint32_t)coax_p_q4_f32_to_bf16(d) << 16))
  #define OA_GDN_WSUM(v) ({ \
    float _x = (v); \
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 16); \
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 8); \
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 4); \
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 2); \
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 1); \
    _x; })

  if (l_use_bf16 != 0) {
    uint2 b0 = *reinterpret_cast<const uint2 *>(&l_state_bf16.data[sb + 0 * 128]);
    uint2 b1 = *reinterpret_cast<const uint2 *>(&l_state_bf16.data[sb + 1 * 128]);
    uint2 b2 = *reinterpret_cast<const uint2 *>(&l_state_bf16.data[sb + 2 * 128]);
    uint2 b3 = *reinterpret_cast<const uint2 *>(&l_state_bf16.data[sb + 3 * 128]);
    OA_GDN_UNPACK4_BF16(b0, s00, s01, s02, s03);
    OA_GDN_UNPACK4_BF16(b1, s10, s11, s12, s13);
    OA_GDN_UNPACK4_BF16(b2, s20, s21, s22, s23);
    OA_GDN_UNPACK4_BF16(b3, s30, s31, s32, s33);
  } else {
    float4 f0 = *reinterpret_cast<const float4 *>(&l_state_f32.data[sb + 0 * 128]);
    float4 f1 = *reinterpret_cast<const float4 *>(&l_state_f32.data[sb + 1 * 128]);
    float4 f2 = *reinterpret_cast<const float4 *>(&l_state_f32.data[sb + 2 * 128]);
    float4 f3 = *reinterpret_cast<const float4 *>(&l_state_f32.data[sb + 3 * 128]);
    s00 = f0.x; s01 = f0.y; s02 = f0.z; s03 = f0.w;
    s10 = f1.x; s11 = f1.y; s12 = f1.z; s13 = f1.w;
    s20 = f2.x; s21 = f2.y; s22 = f2.z; s23 = f2.w;
    s30 = f3.x; s31 = f3.y; s32 = f3.z; s33 = f3.w;
  }

  for (int64_t t = 0; t < l_n_tokens; t++) {
    int64_t cb = t * l_conv_stride;
    float4 qv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + hk * 128 + ik0]));
    float4 kv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + key_dim + hk * 128 + ik0]));
    float4 vv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + 2 * key_dim + hv * 128 + jv0]));
    float dec = 0.0f, b_val = 0.0f;
    if (lane == 0) {
      float a_raw = (l_has_split_alpha != 0) ? l_alpha_buf.data[t * l_n_v_heads + hv] : l_ba_buf.data[t * l_ba_stride + l_alpha_off + hv];
      dec   = expf(a_val * coax_p_q4_softplus(a_raw + dt_b));
      b_val = coax_p_q4_sigmoid(l_ba_buf.data[t * l_ba_stride + hv]);
    }
    dec   = __shfl_sync(0xFFFFFFFFu, dec, 0);
    b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);

    s00 *= dec; s01 *= dec; s02 *= dec; s03 *= dec;
    s10 *= dec; s11 *= dec; s12 *= dec; s13 *= dec;
    s20 *= dec; s21 *= dec; s22 *= dec; s23 *= dec;
    s30 *= dec; s31 *= dec; s32 *= dec; s33 *= dec;

    float sk0 = OA_GDN_WSUM(s00 * kv.x + s10 * kv.y + s20 * kv.z + s30 * kv.w);
    float sk1 = OA_GDN_WSUM(s01 * kv.x + s11 * kv.y + s21 * kv.z + s31 * kv.w);
    float sk2 = OA_GDN_WSUM(s02 * kv.x + s12 * kv.y + s22 * kv.z + s32 * kv.w);
    float sk3 = OA_GDN_WSUM(s03 * kv.x + s13 * kv.y + s23 * kv.z + s33 * kv.w);

    float dv0 = (vv.x - sk0) * b_val;
    float dv1 = (vv.y - sk1) * b_val;
    float dv2 = (vv.z - sk2) * b_val;
    float dv3 = (vv.w - sk3) * b_val;

    if (l_save_rank1 != 0 && t >= 1) {
      int64_t rec_base = l_rank1_layer_off + (t - 1) * 8224;
      if (jv_tile == 0 && warp == 0) {
        if (lane == 0) l_rank1_log.data[rec_base + hv] = dec;
        *reinterpret_cast<float4 *>(&l_rank1_log.data[rec_base + 32 + hv * 128 + ik0]) = kv;
      }
      if (lane == 0) {
        *reinterpret_cast<float4 *>(&l_rank1_log.data[rec_base + 4128 + hv * 128 + jv0]) = make_float4(dv0, dv1, dv2, dv3);
      }
    }

    s00 += dv0 * kv.x; s01 += dv1 * kv.x; s02 += dv2 * kv.x; s03 += dv3 * kv.x;
    s10 += dv0 * kv.y; s11 += dv1 * kv.y; s12 += dv2 * kv.y; s13 += dv3 * kv.y;
    s20 += dv0 * kv.z; s21 += dv1 * kv.z; s22 += dv2 * kv.z; s23 += dv3 * kv.z;
    s30 += dv0 * kv.w; s31 += dv1 * kv.w; s32 += dv2 * kv.w; s33 += dv3 * kv.w;

    float o0 = OA_GDN_WSUM(s00 * qv.x + s10 * qv.y + s20 * qv.z + s30 * qv.w) * inv_sqrt_d;
    float o1 = OA_GDN_WSUM(s01 * qv.x + s11 * qv.y + s21 * qv.z + s31 * qv.w) * inv_sqrt_d;
    float o2 = OA_GDN_WSUM(s02 * qv.x + s12 * qv.y + s22 * qv.z + s32 * qv.w) * inv_sqrt_d;
    float o3 = OA_GDN_WSUM(s03 * qv.x + s13 * qv.y + s23 * qv.z + s33 * qv.w) * inv_sqrt_d;

    if (l_use_bf16 != 0) {
      s00 = coax_p_q4_bf16_round_f32(s00); s01 = coax_p_q4_bf16_round_f32(s01); s02 = coax_p_q4_bf16_round_f32(s02); s03 = coax_p_q4_bf16_round_f32(s03);
      s10 = coax_p_q4_bf16_round_f32(s10); s11 = coax_p_q4_bf16_round_f32(s11); s12 = coax_p_q4_bf16_round_f32(s12); s13 = coax_p_q4_bf16_round_f32(s13);
      s20 = coax_p_q4_bf16_round_f32(s20); s21 = coax_p_q4_bf16_round_f32(s21); s22 = coax_p_q4_bf16_round_f32(s22); s23 = coax_p_q4_bf16_round_f32(s23);
      s30 = coax_p_q4_bf16_round_f32(s30); s31 = coax_p_q4_bf16_round_f32(s31); s32 = coax_p_q4_bf16_round_f32(s32); s33 = coax_p_q4_bf16_round_f32(s33);
    }
    if (l_save_rank1 != 0 && t == 0) {
      if (l_use_bf16 != 0) {
        *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 0 * 128]) = OA_GDN_PACK4_BF16(s00, s01, s02, s03);
        *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 1 * 128]) = OA_GDN_PACK4_BF16(s10, s11, s12, s13);
        *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 2 * 128]) = OA_GDN_PACK4_BF16(s20, s21, s22, s23);
        *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 3 * 128]) = OA_GDN_PACK4_BF16(s30, s31, s32, s33);
      } else {
        *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 0 * 128]) = make_float4(s00, s01, s02, s03);
        *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 1 * 128]) = make_float4(s10, s11, s12, s13);
        *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 2 * 128]) = make_float4(s20, s21, s22, s23);
        *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 3 * 128]) = make_float4(s30, s31, s32, s33);
      }
    }
    if (lane == 0) {
      *reinterpret_cast<float4 *>(&l_raw_ho_out.data[t * val_dim + hv * 128 + jv0]) = make_float4(o0, o1, o2, o3);
    }
  }

  if (l_save_rank1 == 0) {
    if (l_use_bf16 != 0) {
      *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 0 * 128]) = OA_GDN_PACK4_BF16(s00, s01, s02, s03);
      *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 1 * 128]) = OA_GDN_PACK4_BF16(s10, s11, s12, s13);
      *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 2 * 128]) = OA_GDN_PACK4_BF16(s20, s21, s22, s23);
      *reinterpret_cast<uint2 *>(&l_state_bf16.data[sb + 3 * 128]) = OA_GDN_PACK4_BF16(s30, s31, s32, s33);
    } else {
      *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 0 * 128]) = make_float4(s00, s01, s02, s03);
      *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 1 * 128]) = make_float4(s10, s11, s12, s13);
      *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 2 * 128]) = make_float4(s20, s21, s22, s23);
      *reinterpret_cast<float4 *>(&l_state_f32.data[sb + 3 * 128]) = make_float4(s30, s31, s32, s33);
    }
  }
  #undef OA_GDN_UNPACK4_BF16
  #undef OA_GDN_PACK4_BF16
  #undef OA_GDN_WSUM
}""",

"q4_df_mma_q8s_b8": r"""extern "C" __global__ OA_LB(128, 8) void q4_df_mma_q8s_b8(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_q_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_bf16, coax_v_f32 l_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 31) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t rt = item % rtiles;
  int64_t tt = item / rtiles;
  int64_t r0 = rt * 64;
  int64_t t0 = tt * 8;
  int blocks32  = (int)(l_cols >> 5);
  int half_cols = (int)(l_cols >> 1);

  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;
  int64_t rl = r0 + warp * 16 + g;
  int64_t rh = rl + 8;

  __shared__ uint4 sm_b4[8][4];
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

  auto decode_q8_shfl = [&](int64_t row_idx, int blk, int half16, uint32_t &a_lo, uint32_t &a_hi) {
    uint32_t p0 = 0u, p1 = 0u;
    if (row_idx < l_rows) {
      int64_t b_idx = l_q_blk_off + row_idx * blocks32 + blk;
      float sc = oa_q8s_f16_to_f32(__ldg(&l_ds.data[b_idx]));
      uint32_t wd = __ldg(&l_qs.data[b_idx * 8 + half16 * 4 + t]);
      float v0 = sc * (float)(int8_t)(wd & 0xFFu);
      float v1 = sc * (float)(int8_t)((wd >> 8) & 0xFFu);
      float v2 = sc * (float)(int8_t)((wd >> 16) & 0xFFu);
      float v3 = sc * (float)(int8_t)((wd >> 24) & 0xFFu);
      p0 = coax_p_q4_pack2_bf16(v0, v1);
      p1 = coax_p_q4_pack2_bf16(v2, v3);
    }
    int base_l = lane & ~3;
    int s0 = base_l | (t >> 1);
    int s2 = base_l | (2 + (t >> 1));
    uint32_t s0_p0 = __shfl_sync(0xFFFFFFFFu, p0, s0);
    uint32_t s0_p1 = __shfl_sync(0xFFFFFFFFu, p1, s0);
    uint32_t s2_p0 = __shfl_sync(0xFFFFFFFFu, p0, s2);
    uint32_t s2_p1 = __shfl_sync(0xFFFFFFFFu, p1, s2);
    a_lo = ((t & 1) == 0) ? s0_p0 : s0_p1;
    a_hi = ((t & 1) == 0) ? s2_p0 : s2_p1;
  };

  for (int blk = 0; blk < blocks32; blk++) {
    if (tid < 32) {
      int tk_loc = tid >> 2;
      int sub4   = tid & 3;
      int64_t tka = t0 + tk_loc;
      if (tka < l_n_tokens) {
        int64_t xb = tka * half_cols + blk * 16 + sub4 * 4;
        sm_b4[tk_loc][sub4] = __ldg(reinterpret_cast<const uint4 *>(&l_x_bf16.data[xb]));
      } else {
        sm_b4[tk_loc][sub4] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const uint32_t *sb_row = reinterpret_cast<const uint32_t *>(&sm_b4[g][0]);
    uint32_t b0a = sb_row[t];
    uint32_t b1a = sb_row[4 + t];
    uint32_t b0b = sb_row[8 + t];
    uint32_t b1b = sb_row[12 + t];

    uint32_t a0, a2, a1, a3;
    decode_q8_shfl(rl, blk, 0, a0, a2);
    decode_q8_shfl(rh, blk, 0, a1, a3);
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0a), "r"(b1a)
    );

    decode_q8_shfl(rl, blk, 1, a0, a2);
    decode_q8_shfl(rh, blk, 1, a1, a3);
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b)
    );
    __syncthreads();
  }

  int64_t tk0 = t0 + t * 2;
  int64_t tk1 = tk0 + 1;
  if (rl < l_rows) {
    if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rl] = c0;
    if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rl] = c1;
  }
  if (rh < l_rows) {
    if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rh] = c2;
    if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rh] = c3;
  }
#else
  __ORIGINAL_BODY__
#endif
}""",
}

pos_anchor120 = full_src.find(anchor)
if pos_anchor120 != -1:
    full_src = full_src[:pos_anchor120] + sm120_helpers + "\n" + full_src[pos_anchor120:]

for kname, repl in sm120_replacements.items():
    pat_k = re.compile(
        r'extern "C" __global__[^\n]*\b' + re.escape(kname) + r'\([^\n]*\)\s*\{\n(.*?)\n\}',
        re.DOTALL,
    )
    m_k = pat_k.search(full_src)
    if not m_k:
        sys.stderr.write(f"qwen4-cuda-build.sh: missing sm120a target kernel {kname}\n")
        sys.exit(1)
    orig_body = m_k.group(1)
    patched = repl.replace("__ORIGINAL_BODY__", orig_body)
    full_src = full_src[:m_k.start()] + patched + full_src[m_k.end():]

with open(dst_path, "w", encoding="utf-8") as f:
    f.write(full_src)
PY

  local supported_arch=""
  local supported_code=""
  supported_arch="$("$nvcc_bin" --list-gpu-arch 2>/dev/null || true)"
  supported_code="$("$nvcc_bin" --list-gpu-code 2>/dev/null || true)"
  local req_cubin="${CUBIN_ARCHES:-75 80 86 89 90 120}"
  local req_ptx="${PTX_ARCHES:-75}"
  local cubin_arches=()
  local ptx_arches=()
  local probe_cu="$out/obj/q4-arch-probe.cu"
  printf '__global__ void oa_probe(void) {}\n' > "$probe_cu"

  for sm in $req_cubin; do
    if [ -n "$supported_code" ]; then
      if printf '%s\n' "$supported_code" | grep -qx "sm_${sm}"; then
        cubin_arches+=("$sm")
      fi
    else
      if "$nvcc_bin" "${nvcc_common[@]}" -cubin -arch="sm_${sm}" "$probe_cu" -o "$out/obj/q4-arch-probe.cubin" >/dev/null 2>&1; then
        cubin_arches+=("$sm")
      fi
    fi
  done

  for sm in $req_ptx; do
    if [ -n "$supported_arch" ]; then
      if printf '%s\n' "$supported_arch" | grep -qx "compute_${sm}"; then
        ptx_arches+=("$sm")
      fi
    else
      if "$nvcc_bin" "${nvcc_common[@]}" --ptx -arch="compute_${sm}" "$probe_cu" -o "$out/obj/q4-arch-probe.ptx" >/dev/null 2>&1; then
        ptx_arches+=("$sm")
      fi
    fi
  done
  if [ "${#ptx_arches[@]}" -eq 0 ] && [ "${#cubin_arches[@]}" -gt 0 ]; then
    ptx_arches=("${cubin_arches[0]}")
  fi
  rm -f "$probe_cu" "$out/obj/q4-arch-probe.ptx" "$out/obj/q4-arch-probe.cubin"
  if [ "${#cubin_arches[@]}" -eq 0 ] && [ "${#ptx_arches[@]}" -eq 0 ]; then
    echo "qwen4-cuda-build.sh: nvcc ($nvcc_bin) supports none of requested arches ($req_cubin / $req_ptx)" >&2
    exit 1
  fi

  local pids=()
  local bundle_args=()
  for sm in "${cubin_arches[@]}"; do
    local cubin_file="$out/obj/qwen4-kernels-sm${sm}.cubin"
    local arch_flag="sm_${sm}"
    if [ "$sm" = "90" ]; then
      local probe90="$out/obj/q4-probe-90a.cu"
      printf '__global__ void oa_p90(void) {}\n' > "$probe90"
      if "$nvcc_bin" "${nvcc_common[@]}" -cubin -arch="sm_90a" "$probe90" -o "$out/obj/q4-probe-90a.cubin" >/dev/null 2>&1; then
        arch_flag="sm_90a"
      fi
      rm -f "$probe90" "$out/obj/q4-probe-90a.cubin"
    elif [ "$sm" = "120" ]; then
      local probe120="$out/obj/q4-probe-120a.cu"
      printf '__global__ void oa_p120(void) {}\n' > "$probe120"
      if "$nvcc_bin" "${nvcc_common[@]}" -cubin -arch="sm_120a" "$probe120" -o "$out/obj/q4-probe-120a.cubin" >/dev/null 2>&1; then
        arch_flag="sm_120a"
      fi
      rm -f "$probe120" "$out/obj/q4-probe-120a.cubin"
    fi
    "$nvcc_bin" "${nvcc_common[@]}" -Xptxas -v -cubin -arch="${arch_flag}" "$nvcc_src" -o "$cubin_file" > "$out/obj/ptxas-sm${sm}.log" 2>&1 &
    pids+=($!)
    bundle_args+=("cubin:${sm}:${cubin_file}")
  done
  for sm in "${ptx_arches[@]}"; do
    local ptx_file="$out/obj/qwen4-kernels-sm${sm}.ptx"
    "$nvcc_bin" "${nvcc_common[@]}" --ptx -arch="compute_${sm}" "$nvcc_src" -o "$ptx_file" &
    pids+=($!)
    bundle_args+=("ptx:${sm}:${ptx_file}")
  done
  local failed=0
  for p in "${pids[@]}"; do
    if ! wait "$p"; then failed=1; fi
  done
  if [ "$failed" -ne 0 ]; then
    echo "qwen4-cuda-build.sh: nvcc CUBIN/PTX compilation failed" >&2
    exit 1
  fi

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
        payloads.append(0)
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

arch_summary = ", ".join(
    f"{'cubin' if fl == 1 else 'ptx'}:sm_{sm}({len(d) // 1024}KB)"
    for fl, sm, d, _ in items
)
total_bytes = os.path.getsize(out_path)
print(f"packed {out_path} ({total_bytes} bytes, {len(items)} slices: {arch_summary})")
PY
}

if [ "$ptx_bundle" = "only" ]; then
  build_ptx_bundle "$out/qwen4-kernels-cuda.cu" "$out/qwen4-kernels-cuda.ptxb"
  echo "built $out/qwen4-kernels-cuda.ptxb and $out/qwen4-kernels-cuda.cu"
  exit 0
fi

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/obj/qwen4-coax-bundle.c" && -s "$out/obj/qwen4-coax-bundle.h" && -s "$out/obj/batch-coax.c" && -s "$out/obj/batch-coax.h" ]] || {
    echo "qwen4-cuda-build.sh: COAX=skip requires pre-emitted $out/obj/{qwen4-coax-bundle,batch-coax}.{c,h}" >&2
    exit 1
  }
else
  bundle_src="$out/obj/qwen4-coax-bundle.coax"
  cat > "$bundle_src" <<EOF
#load "$repo/psionic/lib/qwen4/chat-encode.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
#load "$repo/psionic/lib/qwen4/qsa.coax";
#load "$repo/psionic/lib/qwen4/mtp.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/dflash.coax";
#load "$repo/psionic/lib/qwen4/vision.coax";
#load "$repo/psionic/lib/qwen4/hw-policy.coax";
#load "$repo/psionic/lib/qwen4/memory-budget.coax";
#load "$repo/psionic/lib/qwen4/qualify.coax";
#load "$repo/psionic/lib/gguf-inspect.coax";
#load "$repo/psionic/lib/http-guard.coax";
#load "$repo/psionic/lib/cache-security.coax";
#load "$repo/psionic/lib/l3-cache.coax";
#load "$repo/psionic/lib/vision-cache.coax";
#load "$repo/psionic/lib/oaci-kem.coax";
#load "$repo/psionic/lib/oaci-sign.coax";
#load "$repo/psionic/lib/device/pq-top128-commit.coax";
#load "$repo/psionic/lib/mesh/hybrid-split-moa.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
EOF

  "$coax" c "$bundle_src" "${coax_pkg[@]}" --release --library --header "$out/obj/qwen4-coax-bundle.h" > "$out/obj/qwen4-coax-bundle.c"
  "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c"
fi

cflags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -DQWEN4_HAS_COAX_BUNDLE=1 -DQWEN4_HAS_BATCH_SCHEDULER=1 -DPSIONIC_HAS_OACI_COAX=1 -DPSIONIC_TM_HAS_PQ=1 -I"$here" -I"$out/obj")
if [ "$target" = windows ]; then
  cc="${CC:-x86_64-w64-mingw32-gcc}"
  exe=.exe
  mingw_shim="$out/obj/qwen4-mingw-shim.h"
  cat > "$mingw_shim" <<'EOF'
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stdlib.h>
#include <time.h>
static inline int q4_mingw_posix_memalign(void **memptr, size_t alignment, size_t size) {
    (void)alignment;
    if (!memptr) return 22;
    *memptr = calloc(1, size);
    return *memptr ? 0 : 12;
}
#define posix_memalign q4_mingw_posix_memalign
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
static inline int q4_mingw_clock_gettime(int clk_id, struct timespec *tp) {
    (void)clk_id;
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    tp->tv_sec = (time_t)(cnt.QuadPart / freq.QuadPart);
    tp->tv_nsec = (long)(((cnt.QuadPart % freq.QuadPart) * 1000000000LL) / freq.QuadPart);
    return 0;
}
#define clock_gettime q4_mingw_clock_gettime
#endif
#endif
EOF
  cflags+=(-D__USE_MINGW_ANSI_STDIO=1 -include "$mingw_shim")
  windres="${WINDRES:-${cc%gcc}windres}"
  (cd "$here" && "$windres" -O coff inkling-utf8.rc -o "$out/obj/qwen4-utf8.res")
  libs=("$out/obj/qwen4-utf8.res" -lws2_32 -lm)
else
  cc="${CC:-cc}"
  exe=
  cflags+=(-D_POSIX_C_SOURCE=200809L)
  libs=(-ldl -lpthread -lm)
fi

"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/qwen4-coax-bundle.c" -o "$out/obj/qwen4-coax-bundle.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o"

core_objs=("$out/obj/cuda-host.o" "$out/obj/batch-coax.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/psionic-http-serve.o" "$out/obj/qwen4-gguf.o" "$out/obj/qwen4-tokenizer.o" "$out/obj/qwen4-vision.o" "$out/obj/qwen4-coax-bundle.o" "$out/obj/l3-cache.o" "$out/obj/qwen4-cuda.o")
for unit in cuda-host batch-scheduler psionic-prefix-pool psionic-sgmv-lora psionic-http-serve qwen4-gguf qwen4-tokenizer qwen4-vision l3-cache qwen4-cuda; do
  "$cc" "${cflags[@]}" -c "$here/$unit.c" -o "$out/obj/$unit.o"
done
if [[ -f "$here/qwen4-dflash.c" ]]; then
  "$cc" "${cflags[@]}" -c "$here/qwen4-dflash.c" -o "$out/obj/qwen4-dflash.o"
  core_objs+=("$out/obj/qwen4-dflash.o")
fi
if [[ -f "$here/psionic-dflash2.c" ]]; then
  cflags+=(-DPSIONIC_HAS_DFLASH2=1)
  "$cc" "${cflags[@]}" -c "$here/psionic-dflash2.c" -o "$out/obj/psionic-dflash2.o"
  core_objs+=("$out/obj/psionic-dflash2.o")
fi

built_bins=()
if [[ -f "$here/qwen4-serve.c" ]]; then
  "$cc" "${cflags[@]}" -c "$here/qwen4-serve.c" -o "$out/obj/qwen4-serve.o"
  "$cc" "${core_objs[@]}" "$out/obj/qwen4-serve.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-qwen4-serve$exe"
  built_bins+=("$out/psionic-qwen4-serve$exe")
fi

if [[ -f "$here/qwen4-cli.c" ]]; then
  "$cc" "${cflags[@]}" -c "$here/qwen4-cli.c" -o "$out/obj/qwen4-cli.o"
  "$cc" "${core_objs[@]}" "$out/obj/qwen4-cli.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-qwen4-cli$exe"
  built_bins+=("$out/psionic-qwen4-cli$exe")
fi

if [ "$ptx_bundle" = "auto" ]; then
  if find_nvcc_bin >/dev/null 2>&1; then
    build_ptx_bundle "$out/qwen4-kernels-cuda.cu" "$out/qwen4-kernels-cuda.ptxb"
    built_bins+=("$out/qwen4-kernels-cuda.ptxb")
  fi
elif [ "$ptx_bundle" != "0" ]; then
  build_ptx_bundle "$out/qwen4-kernels-cuda.cu" "$out/qwen4-kernels-cuda.ptxb"
  built_bins+=("$out/qwen4-kernels-cuda.ptxb")
else
  rm -f "$out/qwen4-kernels-cuda.ptxb"
fi
built_bins+=("$out/qwen4-kernels-cuda.cu")
echo "built ${built_bins[*]}"
