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
}
lb128_6 = {
    "q4_mma_bf16_u32",
}
lb128_4 = {
    "q4_mma_bf16_q4k", "q4_mma_bf16_q6k", "q4_mma_bf16_q8_0", "q4_mma_bf16_q8s",
    "q4_mma_bf16_q4s4", "q4_dp4a_q4s4_mr8", "q4_dp4a_q4s4", "q4_dp4a_q8s",
    "q4_df_mma_q8s_b8", "q4_df_mma_q4s4_b8", "q4_gdn_scan_warp4",
    "q4_sm90_fp8_gemm_dense_32", "q4_sm90_fp8_gemv_small",
}
lb128_2 = {
    "q4_moe_gu_mma", "q4_moe_dn_mma", "q4_gdn_wy_prep64", "q4_gdn_wy_apply64_mma",
    "q4_mma_bf16_any",
    "q4_sm90_fp8_gemm_dense_128", "q4_sm90_fp8_moe_gu", "q4_sm90_fp8_moe_dn",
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
}
lb256_1 = {
    "q4_qsa_flash_tile4", "q4_gdn_fused_1", "q4_df_select_candidates",
    "q4_moe_gu_q4_dp4a", "q4_moe_gu_any_dp4a", "q4_moe_dn_any_dp4a",
    "q4_hc_qsa_prep_coop_1", "q4_hc_moe_coop_1",
    "q4_sm90_fa3_qsa",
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
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

static __device__ __forceinline__ void oa_sm90_mbar_arrive(uint64_t *mbar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

static __device__ __forceinline__ void oa_sm90_mbar_expect_tx(uint64_t *mbar, uint32_t bytes) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(addr), "r"(bytes));
}

static __device__ __forceinline__ void oa_sm90_mbar_wait(uint64_t *mbar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
    "{\n.reg .pred P1;\nLAB_OA_WAIT:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra LAB_OA_WAIT;\n}\n"
    :: "r"(addr), "r"(phase)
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

"q4_sm90_fp8_gemv_small": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm90_fp8_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int warp = (int)(threadIdx.x >> 5);
  int lane = (int)(threadIdx.x & 31);
  int64_t r = item * 4 + warp;
  if (r >= l_rows) return;
  int n_kb = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);
  for (int tk = 0; tk < (int)l_n_tokens; tk++) {
    float acc = 0.0f;
    for (int kb = 0; kb < n_kb; kb++) {
      float sw = l_w_scales.data[r * n_kb + kb];
      float sx = l_x_scales.data[(int64_t)tk * n_kb + kb];
      uint32_t ww = l_w_fp8.data[r * qwords + kb * 32 + lane];
      uint32_t xw = l_x_fp8.data[(int64_t)tk * qwords + kb * 32 + lane];
      acc += oa_sm90_fp8x4_dot(ww, xw) * (sw * sx);
    }
    float tot = oa_sm90_warp_sum(acc);
    if (lane == 0) {
      float val = tot * l_scale_out;
      if (l_add_out != 0) l_out.data[(int64_t)tk * l_rows + r] += val;
      else l_out.data[(int64_t)tk * l_rows + r] = val;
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
  const uint32_t *u_fp8_p = (l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data;
  const float    *u_sc_p  = (l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data;

  for (int tk = 0; tk < ce; tk++) {
    int64_t ti = (int64_t)l_gather_tok.data[off + tk];
    float pg = 0.0f, pu = 0.0f;
    for (int kb = 0; kb < n_kb; kb++) {
      float sx = l_x_scales.data[ti * n_kb + kb];
      float sg = l_gate_scales.data[g_row * n_kb + kb];
      float su = u_sc_p[u_row * n_kb + kb];
      uint32_t xw = l_x_fp8.data[ti * qwords + kb * 32 + lane];
      uint32_t gw = l_gate_fp8.data[g_row * qwords + kb * 32 + lane];
      uint32_t uw = u_fp8_p[u_row * qwords + kb * 32 + lane];
      pg += oa_sm90_fp8x4_dot(gw, xw) * (sg * sx);
      pu += oa_sm90_fp8x4_dot(uw, xw) * (su * sx);
    }
    float tg = oa_sm90_warp_sum(pg);
    float tu = oa_sm90_warp_sum(pu);
    if (lane == 0) l_swiglu_out.data[(int64_t)(off + tk) * l_n_ff_exp + r] = oa_sm90_silu(tg) * tu;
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

  for (int tk = 0; tk < ce; tk++) {
    float p = 0.0f;
    for (int kb = 0; kb < n_kb; kb++) {
      float sd = l_down_scales.data[d_row * n_kb + kb];
      float sh = l_h_scales.data[(int64_t)(off + tk) * n_kb + kb];
      uint32_t dw = l_down_fp8.data[d_row * qwords + kb * 32 + lane];
      uint32_t hw = l_h_fp8.data[(int64_t)(off + tk) * qwords + kb * 32 + lane];
      p += oa_sm90_fp8x4_dot(dw, hw) * (sd * sh);
    }
    float tot = oa_sm90_warp_sum(p);
    if (lane == 0) {
      int64_t dst = (int64_t)l_scatter_slot.data[off + tk];
      l_moe_slot_out.data[dst * l_n_embd + r] = tot;
    }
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
      asm volatile("bar.sync 1, 128;\n" ::: "memory");

      uint64_t dp = oa_sm90_desc_64b_k(sm_p);
      for (int dc = 0; dc < n_dchunks; dc++) {
        int st = seq & 1;
        oa_sm90_mbar_wait(&mbar_full[st], (fphase >> st) & 1u);
        fphase ^= (1u << st);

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
