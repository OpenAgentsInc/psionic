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
}
lb128_6 = {
    "q4_mma_bf16_u32",
}
lb128_4 = {
    "q4_mma_bf16_q4k", "q4_mma_bf16_q6k", "q4_mma_bf16_q8_0", "q4_mma_bf16_q8s",
    "q4_mma_bf16_q4s4", "q4_dp4a_q4s4_mr8", "q4_dp4a_q4s4", "q4_dp4a_q8s",
    "q4_df_mma_q8s_b8", "q4_df_mma_q4s4_b8", "q4_gdn_scan_warp4",
}
lb128_2 = {
    "q4_moe_gu_mma", "q4_moe_dn_mma", "q4_gdn_wy_prep64", "q4_gdn_wy_apply64_mma",
    "q4_mma_bf16_any",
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
}
lb256_1 = {
    "q4_qsa_flash_tile4", "q4_gdn_fused_1", "q4_df_select_candidates",
    "q4_moe_gu_q4_dp4a", "q4_moe_gu_any_dp4a", "q4_moe_dn_any_dp4a",
    "q4_hc_qsa_prep_coop_1", "q4_hc_moe_coop_1",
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
    "$nvcc_bin" "${nvcc_common[@]}" -Xptxas -v -cubin -arch="sm_${sm}" "$nvcc_src" -o "$cubin_file" > "$out/obj/ptxas-sm${sm}.log" 2>&1 &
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
