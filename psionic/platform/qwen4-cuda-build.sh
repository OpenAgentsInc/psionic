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
  psionic_coax_emit "$out/qwen4-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/qwen4/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/qwen4-kernels-cuda.cu"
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
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t *arrived = l_sync_words.data;
      uint32_t nb = (blockIdx.x == 0) ? (0x80000000u - (uint32_t)(l_n_ctas - 1)) : 1u;
      uint32_t old_arrive, cur_arrive;
      asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;"
                   : "=r"(old_arrive)
                   : "l"(arrived), "r"(nb)
                   : "memory");
      for (;;) {
        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                     : "=r"(cur_arrive)
                     : "l"(arrived)
                     : "memory");
        if (((old_arrive ^ cur_arrive) & 0x80000000u) != 0u) break;
        __nanosleep(24);
      }
    }
    __syncthreads();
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

find_nvrtc_so() {
  local cand="${NVRTC_SO:-${PSIONIC_NVRTC:-}}"
  if [ -z "$cand" ]; then
    for p in \
      /usr/local/cuda/lib64/libnvrtc.so \
      /opt/cuda/lib64/libnvrtc.so \
      /usr/lib/x86_64-linux-gnu/libnvrtc.so \
      "$HOME/cuda-13.2/lib64/libnvrtc.so" \
      "$HOME/.openagents/cuda/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"; do
      if [ -f "$p" ]; then cand="$p"; break; fi
    done
  fi
  if [ -n "$cand" ] && [ -f "$cand" ]; then
    printf '%s\n' "$cand"
    return 0
  fi
  return 1
}

find_ptxas_bin() {
  local cand="${PTXAS:-}"
  if [ -z "$cand" ]; then
    if command -v ptxas >/dev/null 2>&1; then
      cand="$(command -v ptxas)"
    elif [ -x /usr/local/cuda/bin/ptxas ]; then
      cand="/usr/local/cuda/bin/ptxas"
    elif [ -x /opt/cuda/bin/ptxas ]; then
      cand="/opt/cuda/bin/ptxas"
    elif [ -x "$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas" ]; then
      cand="$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas"
    fi
  fi
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    printf '%s\n' "$cand"
    return 0
  fi
  return 1
}

build_ptx_bundle_nvrtc() {
  local cu_in="$1"
  local bundle_out="$2"
  local nvrtc_so="$3"
  local ptxas_bin="$4"
  local nvrtc_dir
  nvrtc_dir="$(dirname "$nvrtc_so")"
  LD_LIBRARY_PATH="${nvrtc_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python3 - "$cu_in" "$bundle_out" "$nvrtc_so" "$ptxas_bin" "${CUBIN_ARCHES:-75 80 86 89 90 100 103 120}" "${PTX_ARCHES-75}" "$repo/psionic/lib/kernel-spill-policy.coax" << 'PY'
import concurrent.futures, ctypes, hashlib, os, re, struct, subprocess, sys, tempfile

cu_path, out_path, nvrtc_so, ptxas_bin, cubin_req, ptx_req, policy_path = sys.argv[1:8]
waivers = {m.group(1): int(m.group(2)) for m in re.finditer(r'allow_spill\("([^"]+)",\s*(\d+),\s*"([^"]+)"\)', open(policy_path, "r", encoding="utf-8").read()) if m.group(3).strip()}
strict_gate = os.environ.get("PSIONIC_STRICT_SPILL_GATE", "") in ("1", "true", "yes", "on") or os.environ.get("PSIONIC_ASSERT_ZERO_SPILL", "") in ("1", "true", "yes", "on")

def check_ptxas_log(arch_label, txt):
    cur_fn, regs, st, ss, sl = None, 0, 0, 0, 0
    bad = []
    def flush():
        if cur_fn is None: return
        eff = max(ss, sl, st) if strict_gate else max(ss, sl)
        if eff > 0 and eff > waivers.get(cur_fn, 0):
            bad.append(f"(kernel={cur_fn}, regs={regs}, spill_stores={ss}, spill_loads={sl}, stack_frame={st})")
    for ln in txt.splitlines():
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
        raise SystemExit(f"zero-spill gate failed on {arch_label}: " + "; ".join(bad))
cubin_sms = [int(x) for x in cubin_req.replace(",", " ").split() if x.strip()]
ptx_sms = [] if ptx_req == "none" else [int(x) for x in ptx_req.replace(",", " ").split() if x.strip()]
all_sms = sorted(set(cubin_sms) | set(ptx_sms))
nvrtc = ctypes.CDLL(nvrtc_so)
src = open(cu_path, "rb").read()

def build_one_sm(args):
    sm, need_cubin, need_ptx, td = args
    prog = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"qwen4-kernels-cuda.cu", 0, None, None) != 0:
        return []
    opts = (ctypes.c_char_p * 6)(
        f"--gpu-architecture=compute_{sm}".encode(),
        b"--fmad=false", b"--prec-div=true", b"--prec-sqrt=true", b"--ftz=false", b"--std=c++17",
    )
    rc = nvrtc.nvrtcCompileProgram(prog, 6, opts)
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return []
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    ptx_bytes = ptx_buf.raw[:ptx_sz.value].rstrip(b"\x00")
    out = []
    if need_cubin:
        pf = os.path.join(td, f"sm_{sm}.ptx")
        cf = os.path.join(td, f"sm_{sm}.cubin")
        open(pf, "wb").write(ptx_bytes)
        r = subprocess.run([ptxas_bin, "-v", f"-arch=sm_{sm}", pf, "-o", cf], capture_output=True)
        if r.returncode == 0:
            check_ptxas_log(f"sm_{sm}", (r.stderr + r.stdout).decode("utf-8", "replace"))
            cb = open(cf, "rb").read()
            out.append((1, sm, cb, hashlib.sha256(cb).digest()))
    if need_ptx:
        out.append((0, sm, ptx_bytes, hashlib.sha256(ptx_bytes).digest()))
    return out

items = []
with tempfile.TemporaryDirectory() as td:
    jobs = [(sm, sm in cubin_sms, sm in ptx_sms, td) for sm in all_sms]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(jobs), 4)) as ex:
        for res in ex.map(build_one_sm, jobs):
            items.extend(res)
    if not items:
        raise SystemExit("qwen4-cuda-build.sh: NVRTC/ptxas supported none of requested arches")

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
tmp = out_path + f".tmp.{os.getpid()}"
with open(tmp, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
os.replace(tmp, out_path)
summary = ", ".join(f"{'cubin' if fl == 1 else 'ptx'}:sm_{sm}({len(d)//1024}KB)" for fl, sm, d, _ in items)
print(f"packed {out_path} ({os.path.getsize(out_path)} bytes, {len(items)} slices: {summary})")
PY
}

build_ptx_bundle() {
  local cu_in="$1"
  local bundle_out="$2"
  local nvcc_bin=""
  nvcc_bin="$(find_nvcc_bin || true)"
  if [ -z "$nvcc_bin" ] || [ ! -x "$nvcc_bin" ]; then
    local nvrtc_so="" ptxas_bin=""
    nvrtc_so="$(find_nvrtc_so || true)"
    ptxas_bin="$(find_ptxas_bin || true)"
    if [ -n "$nvrtc_so" ] && [ -n "$ptxas_bin" ]; then
      build_ptx_bundle_nvrtc "$cu_in" "$bundle_out" "$nvrtc_so" "$ptxas_bin"
      return 0
    fi
    echo "qwen4-cuda-build.sh: PTX_BUNDLE=${ptx_bundle} requires nvcc or libnvrtc+ptxas (set NVCC, CUDA_HOME, or NVRTC_SO/PTXAS)" >&2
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
    "q4_gdn_conv_l2_batched",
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
    "q4_qsa_score_blocks_nb16", "q4_hc_up_mix_t_128",
    "q4_dp4a_q8s_gr_write",
    "q4_sgmv_lora_rank32_a", "q4_sgmv_lora_rank32_b",
    "q4_lora_a_bf16", "q4_lora_b_bf16",
    "q4_fp8_quantize_weights_rows", "q4_fp8_quantize_act_128",
    "q4_mxfp8_quantize_weights_rows", "q4_mxfp8_quantize_act_32",
    "ps_wb_moe_dn_fp8",
    "q4_scale_cols_f32", "q4_ple_conv_batched", "q4_qsa_store_pool_batched",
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
    "q4_gdn_step_batched_bf16", "ps_wb_moe_gu_fp8",
}
lb128_2 = {
    "q4_moe_gu_mma", "q4_moe_dn_mma", "q4_gdn_wy_prep64", "q4_gdn_wy_apply64", "q4_gdn_wy_apply64_mma",
    "q4_mma_bf16_any", "q4_q4c1_moe_up_gate",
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
    "q4_attn_prep_qkv_batched",
    "q4_spec_reject_s1", "q4_spec_reject_s2",
    "q4_moe_finalize_warp_per_token",
    "q4_hadamard32_quant_q8_1", "q4_hadamard32_bf16_dp4a_gemm", "q4_hadamard32_mxfp8_q8s",
    "q4_q4c1_moe_router",
}
lb256_3 = {
    "q4_hc_moe_coop_1", "q4_hc_qsa_prep_coop_1",
}
lb256_2 = {
    "q4_gdn_step_t", "q4_shexp_gu_q4_dp4a", "q4_shexp_gu_q8_0_dp4a",
    "q4_moe_dn_combine_iq2_s", "q4_moe_dn_combine_iq3_xxs", "q4_moe_router_q8s",
    "q4_shexp_gu_q8s_dp4a",
    "q4_moe_dn_iq3_xxs_dp4a", "q4_moe_dn_iq2_xs_dp4a", "q4_moe_dn_q4_dp4a", "q4_moe_gu_q4_dp4a",
    "q4_moe_dn_combine_1_any",
    "q4_df_swa_split",
    "q4_sm90_fp8_moe_gu_small", "q4_sm90_fp8_moe_dn_small",
    "q4_sm120_nvfp4_moe_gu_small", "q4_sm120_nvfp4_moe_dn_small",
    "q4_qsa_paged_decode_batched",
}
lb256_1 = {
    "q4_qsa_flash_tile4", "q4_gdn_fused_1", "q4_df_select_candidates",
    "q4_moe_gu_any_dp4a", "q4_moe_dn_any_dp4a", "q4_q4c1_moe_down_accum",
    "q4_sm90_fa3_qsa", "q4_sm120_fa4_qsa", "q4_hc_sublayer_coop_1",
}
lb512_2 = {
    "q4_moe_gu_1_iq2_s_dp4a", "q4_hc_up_mix_t_dp4a", "q4_hc_norm_q8_512",
    "q4_quantize_q8_2048",
    "q4_moe_gu_iq2_xs_dp4a", "q4_moe_gu_iq2_s_dp4a",
}
lb512_1 = {
    "q4_shexp_gu_q4s4_dp4a", "q4_moe_gu_iq3_xxs_dp4a",
}
lb1024_1 = {
    "q4_hc_up_mix_dp4a", "q4_hc_up_mix_t_1",
    "q4_route_permute_prepare",
}
re_fn = re.compile(r'^extern "C" __global__ void (\w+)\(')
out = [
    "#ifdef __CUDACC_RTC__\n",
    "typedef signed char int8_t; typedef short int16_t; typedef int int32_t; typedef long long int64_t;\n",
    "typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t; typedef unsigned long long uint64_t;\n",
    "typedef size_t uintptr_t;\n",
    "#define INT64_C(x) (x##LL)\n#define UINT64_C(x) (x##ULL)\n#define INT32_C(x) (x)\n#define UINT32_C(x) (x##U)\n",
    "#define INT64_MIN (-9223372036854775807LL - 1LL)\n#define INT64_MAX (9223372036854775807LL)\n#define UINT64_MAX (18446744073709551615ULL)\n",
    "#define INT32_MIN (-2147483647 - 1)\n#define INT32_MAX (2147483647)\n#define UINT32_MAX (4294967295U)\n",
    "#else\n#include <stdint.h>\n#endif\n",
    "#define COAX_DEV_INLINE __forceinline__\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860\n",
    "#define OA_LB(N, M) __launch_bounds__(N, M)\n",
    "#else\n",
    "#define OA_LB(N, M) __launch_bounds__(N, 1)\n",
    "#endif\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860 && __CUDA_ARCH__ < 1200\n",
    "#define OA_LB_COAX(N, M) __launch_bounds__(N, M)\n",
    "#else\n",
    "#define OA_LB_COAX(N, M) __launch_bounds__(N, 1)\n",
    "#endif\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n",
    "#define OA_LB_COOP __launch_bounds__(256, 3)\n",
    "#define OA_LB_MOE_COOP __launch_bounds__(256, 3)\n",
    "#define OA_LB_COOP_FAST __launch_bounds__(256, 4)\n",
    "#else\n",
    "#define OA_LB_COOP __launch_bounds__(256, 1)\n",
    "#define OA_LB_MOE_COOP __launch_bounds__(256, 1)\n",
    "#define OA_LB_COOP_FAST __launch_bounds__(256, 1)\n",
    "#endif\n",
    "#define OA_LB_GDN OA_LB_MOE_COOP\n",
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
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(32, 16) void ", 1)
        elif nm in lb32_8:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(32, 8) void ", 1)
        elif nm in lb64:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(64, 16) void ", 1)
        elif nm in lb64_8:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(64, 8) void ", 1)
        elif nm in lb128:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(128, 8) void ", 1)
        elif nm in lb128_6:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(128, 6) void ", 1)
        elif nm in lb128_4:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(128, 4) void ", 1)
        elif nm in lb128_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(128, 2) void ", 1)
        elif nm in lb256:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(256, 4) void ", 1)
        elif nm in ("q4_hc_moe_coop_1", "q4_hc_qsa_prep_coop_1"):
            ln = ln.replace("__global__ void ", "__global__ OA_LB_MOE_COOP void ", 1)
        elif nm in lb256_3:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COOP void ", 1)
        elif nm == "q4_hc_gdn_coop_1":
            ln = ln.replace("__global__ void ", "__global__ OA_LB_GDN void ", 1)
        elif nm in lb256_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(256, 2) void ", 1)
        elif nm in lb256_1:
            ln = ln.replace("__global__ void ", "__global__ __launch_bounds__(256, 1) void ", 1)
        elif nm in lb512_2:
            ln = ln.replace("__global__ void ", "__global__ OA_LB_COAX(512, 2) void ", 1)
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
static __device__ __forceinline__ int64_t oa_swz64b_u4_off(int64_t r, int u4_col, int u4_per_row, int swz64) {
  if (!swz64) return r * (int64_t)u4_per_row + u4_col;
  int ctiles = u4_per_row >> 2;
  int64_t rt = r >> 6;
  int rl = (int)(r & 63);
  int ct = u4_col >> 2;
  int sw_c4 = (u4_col & 3) ^ ((rl >> 1) & 3);
  return ((rt * ctiles + ct) << 8) | (rl << 2) | sw_c4;
}

static __device__ __forceinline__ int64_t oa_swz64b_u2_off(int64_t r, int u2_col, int u4_per_row, int swz64) {
  return (oa_swz64b_u4_off(r, u2_col >> 1, u4_per_row, swz64) << 1) | (u2_col & 1);
}

static __device__ __forceinline__ int64_t oa_swz64b_u32_off(int64_t r, int u32_col, int u4_per_row, int swz64) {
  return (oa_swz64b_u4_off(r, u32_col >> 2, u4_per_row, swz64) << 2) | (u32_col & 3);
}

static __device__ __forceinline__ uint4 oa_fetch_a_m16k32_u4(
    const uint32_t *w_u32, int64_t gr0, int64_t gr1, int64_t rows,
    int u4_col, int u4_row, int swz64, int lt) {
  int64_t r_ld = (lt & 1) ? gr1 : gr0;
  int c_u4 = u4_col + (lt >> 1);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_u32);
  return (r_ld < rows) ? __ldg(&w4[oa_swz64b_u4_off(r_ld, c_u4, u4_row, swz64)]) : make_uint4(0u, 0u, 0u, 0u);
}

static __device__ __forceinline__ void oa_shfl_a_m16k32_u4(
    uint4 q, int lt, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
  uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, (lt & 1) ? q.x : q.y, 1);
  uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, (lt & 1) ? q.z : q.w, 1);
  uint32_t p0 = (lt & 1) ? s0 : q.x, p1 = (lt & 1) ? q.y : s0;
  uint32_t p2 = (lt & 1) ? s1 : q.z, p3 = (lt & 1) ? q.w : s1;
  uint32_t t0 = __shfl_xor_sync(0xFFFFFFFFu, (lt & 2) ? p0 : p2, 2);
  uint32_t t1 = __shfl_xor_sync(0xFFFFFFFFu, (lt & 2) ? p1 : p3, 2);
  a0 = (lt & 2) ? t0 : p0; a1 = (lt & 2) ? t1 : p1;
  a2 = (lt & 2) ? p2 : t0; a3 = (lt & 2) ? p3 : t1;
}

static __device__ __forceinline__ void oa_load_a_m16k32_swz64(
    const uint32_t *w_u32, int64_t gr0, int64_t gr1, int64_t rows,
    int u4_col, int u4_row, int swz64, int lt,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
  uint4 q = oa_fetch_a_m16k32_u4(w_u32, gr0, gr1, rows, u4_col, u4_row, swz64, lt);
  oa_shfl_a_m16k32_u4(q, lt, a0, a1, a2, a3);
}

static __device__ __forceinline__ const uint8_t *oa_swz64b_tile_ptr(const uint32_t *base, int64_t r0, int step64, int u4_per_row) {
  int ctiles = u4_per_row >> 2;
  int64_t tile_idx = (r0 >> 6) * ctiles + step64;
  return reinterpret_cast<const uint8_t *>(base) + (tile_idx << 12);
}

template <typename T>
static __device__ __forceinline__ T *oa_slot_ptr(const uint64_t *ptrs, T *pool, int64_t pool_cnt, int slot) {
  uint64_t v = ptrs[slot];
  return (pool_cnt > 0 && pool != nullptr) ? (pool + v) : reinterpret_cast<T *>(v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OA_SM90A_ENABLED 1
#else
#define OA_SM90A_ENABLED 0
#endif

#if OA_SM90A_ENABLED
static __device__ __forceinline__ void oa_sm90_pdl_wait(void) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

static __device__ __forceinline__ void oa_sm90_pdl_launch_dependents(void) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
static __device__ __forceinline__ uint64_t oa_sm90_desc_64b_k(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t desc = 0;
  desc |= ((uint64_t)(addr & 0x3FFFFu) >> 4);
  desc |= ((uint64_t)(16u >> 4) << 16);
  desc |= ((uint64_t)(512u >> 4) << 32);
  desc |= (2ULL << 62); // SWIZZLE_64B
  return desc;
}

static __device__ __forceinline__ uint64_t oa_sm90_desc_64b_mn(const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t desc = 0;
  desc |= ((uint64_t)(addr & 0x3FFFFu) >> 4);
  desc |= ((uint64_t)(64u >> 4) << 16);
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

static __device__ __forceinline__ void oa_sm90_tma_1d_4k(void *smem_dst, const void *gmem_src, uint64_t *mbar) {
  uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];\n"
    :: "r"(dst_addr), "l"(gmem_src), "r"(mbar_addr) : "memory"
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

static __device__ __forceinline__ uint32_t oa_sm90_pack_f16x2_s32(float lo, float hi) {
  uint32_t out;
  float a = lo * 0.03125f, b = hi * 0.03125f;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
  return out;
}

static __device__ __forceinline__ void oa_sm90_mma_f16_m16n8k16(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}

static __device__ __forceinline__ void oa_sm90_e4m3_u4_to_f16(
    uint4 w4, int base_l, int lt, int k16_idx, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + k16_idx;
  uint32_t wx = __shfl_sync(0xFFFFFFFFu, w4.x, src_l);
  uint32_t wy = __shfl_sync(0xFFFFFFFFu, w4.y, src_l);
  uint32_t wz = __shfl_sync(0xFFFFFFFFu, w4.z, src_l);
  uint32_t ww = __shfl_sync(0xFFFFFFFFu, w4.w, src_l);
  a_lo = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)((((lt & 2) == 0) ? wx : wy) >> ((lt & 1) * 16)));
  a_hi = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)((((lt & 2) == 0) ? wz : ww) >> ((lt & 1) * 16)));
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

static __device__ __forceinline__ void oa_sm90_e4m3_u4_to_a16(
    uint4 w4, float sc, int base_l, int lt, int k16_idx, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + k16_idx;
  uint32_t wx = __shfl_sync(0xFFFFFFFFu, w4.x, src_l);
  uint32_t wy = __shfl_sync(0xFFFFFFFFu, w4.y, src_l);
  uint32_t wz = __shfl_sync(0xFFFFFFFFu, w4.z, src_l);
  uint32_t ww = __shfl_sync(0xFFFFFFFFu, w4.w, src_l);
  uint16_t e_lo = (uint16_t)((((lt & 2) == 0) ? wx : wy) >> ((lt & 1) * 16));
  uint16_t e_hi = (uint16_t)((((lt & 2) == 0) ? wz : ww) >> ((lt & 1) * 16));
  uint32_t f_lo = oa_sm90_cvt_e4m3x2_f16x2(e_lo);
  uint32_t f_hi = oa_sm90_cvt_e4m3x2_f16x2(e_hi);
  a_lo = oa_sm90_pack_bf16x2(oa_sm90_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm90_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm90_pack_bf16x2(oa_sm90_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm90_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}

struct oa_tag_true  { static constexpr bool value = true; };
struct oa_tag_false { static constexpr bool value = false; };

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

static __device__ __forceinline__ void oa_sm90_wgmma_m64n64k32_e4m3(float d[32], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "%32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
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

static __device__ __forceinline__ void oa_sm90_wgmma_m64n32k16_bf16_nn(float d[16], uint64_t da, uint64_t db, int sd) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, p, 1, 1, 0, 1;\n}\n"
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
  int64_t cta = (int64_t)blockIdx.x;
  if (cta >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 127) != 0) return;
  oa_sm90_pdl_wait();
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t tot_grp = l_n_tokens * (l_cols >> 7), grp = cta * 4 + warp;
  if (grp < tot_grp) {
    float4 fv = __ldg(reinterpret_cast<const float4 *>(&l_x_f32.data[grp * 128 + lane * 4]));
    fv.x = ((__float_as_uint(fv.x) & 0x7F800000u) == 0x7F800000u) ? 0.0f : fv.x;
    fv.y = ((__float_as_uint(fv.y) & 0x7F800000u) == 0x7F800000u) ? 0.0f : fv.y;
    fv.z = ((__float_as_uint(fv.z) & 0x7F800000u) == 0x7F800000u) ? 0.0f : fv.z;
    fv.w = ((__float_as_uint(fv.w) & 0x7F800000u) == 0x7F800000u) ? 0.0f : fv.w;
    float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
    float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) l_out_scales.data[grp] = sc;
    uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(fv.x * inv, fv.y * inv);
    uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(fv.z * inv, fv.w * inv);
    l_out_fp8.data[grp * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_gemm_dense_128": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_gemm_dense_128(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_has_tma, float l_scale_out, int64_t l_add_out, coax_v_u32 l_tmap_w, coax_v_u32 l_tmap_x, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  int x_tma   = (l_has_tma != 0) ? 1 : 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; l_has_tma = 0; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t ttiles = (l_n_tokens + 127) >> 7;
  const int64_t grp_m = 8;
  int64_t grp_sz = grp_m * ttiles;
  int64_t grp_id = item / grp_sz;
  int64_t first_m = grp_id * grp_m;
  int64_t cur_m = (first_m + grp_m <= rtiles) ? grp_m : (rtiles - first_m);
  int64_t rem = item - grp_id * grp_sz;
  int64_t tm = first_m + (rem % cur_m);
  int64_t tn = rem / cur_m;
  int bm = (int)(tm * 64);
  int bn = (int)(tn * 128);
  if (bm >= (int)l_rows || bn >= (int)l_n_tokens) return;
  int a_bulk   = w_swz64 ? 1 : 0;
  int use_mbar = (l_has_tma != 0 || a_bulk) ? 1 : 0;
  int full_tma = (use_mbar && (l_has_tma != 0 || x_tma)) ? 1 : 0;

  // 4-stage TMA (48 KiB dyn SMEM -> 2 CTAs/SM = 4 WGs/SM, 1 barrier per K=128, 4 WGMMAs/group, 0 C7514!)
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint32_t dyn_addr = (uint32_t)__cvta_generic_to_shared(dyn_smem);
  uint32_t pad_bytes = (1024u - (dyn_addr & 1023u)) & 1023u;
  uint8_t *sm_base = dyn_smem + pad_bytes;
  uint8_t *sm_a = sm_base;                   // [4][4096] = 16384 B
  uint8_t *sm_b = sm_base + 16384;           // [4][8192] = 32768 B
  float (*sm_out)[68] = reinterpret_cast<float (*)[68]>(sm_base);
  __shared__ __align__(8) uint64_t mbar[4];
  __shared__ float sh_sw[3][64];
  __shared__ float sh_sx[3][128];

  oa_sm90_pdl_wait();
  int tid  = (int)threadIdx.x;
  int wg   = tid >> 7;
  int ltid = tid & 127;
  int n_k64  = (int)(l_cols >> 6);
  int n_kb   = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);
  int u4_row = qwords >> 2;

  if (use_mbar && tid < 4) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  const void *tmap_a = (const void *)l_tmap_w.data;
  const void *tmap_b = (const void *)l_tmap_x.data;
  uint32_t tx_bytes = (l_has_tma != 0) ? (64u * 64u + 128u * 64u) : (4096u + (x_tma ? (128u * 64u) : 0u));
  auto kick_tma = [&](int step, int st) {
    oa_sm90_mbar_expect_tx(&mbar[st], tx_bytes);
    if (l_has_tma != 0) oa_sm90_tma_2d(sm_a + st * 4096, tmap_a, step * 64, bm, &mbar[st]);
    else                oa_sm90_tma_1d_4k(sm_a + st * 4096, oa_swz64b_tile_ptr(l_w_fp8.data, bm, step, u4_row), &mbar[st]);
    if (l_has_tma != 0 || x_tma) oa_sm90_tma_2d(sm_b + st * 8192, tmap_b, step * 64, bn, &mbar[st]);
  };

  float acc[32], blk0[32], blk1[32];
  #pragma unroll
  for (int i = 0; i < 32; i++) { acc[i] = 0.0f; blk0[i] = 0.0f; blk1[i] = 0.0f; }

  uint32_t phases = 0u;
  int warp = ltid >> 5;
  int lane = ltid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  auto load_scales = [&](int kb, int slot) {
    if (tid < 64) {
      int rm = bm + tid;
      sh_sw[slot][tid] = (rm < (int)l_rows) ? __ldg(&l_w_scales.data[(int64_t)rm * n_kb + kb]) : 0.0f;
    } else if (tid < 192) {
      int ci = tid - 64;
      int cn = bn + ci;
      sh_sx[slot][ci] = (cn < (int)l_n_tokens) ? __ldg(&l_x_scales.data[(int64_t)cn * n_kb + kb]) : 0.0f;
    }
  };
  auto accum_blk = [&](const float (&b)[32], int slot) {
    float sw0 = sh_sw[slot][r0_loc];
    float sw1 = sh_sw[slot][r1_loc];
    int n_off = wg * 64;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      float sx0 = sh_sx[slot][n_off + j * 8 + c_base];
      float sx1 = sh_sx[slot][n_off + j * 8 + c_base + 1];
      acc[j * 4 + 0] = __fmaf_rn(b[j * 4 + 0], sw0 * sx0, acc[j * 4 + 0]);
      acc[j * 4 + 1] = __fmaf_rn(b[j * 4 + 1], sw0 * sx1, acc[j * 4 + 1]);
      acc[j * 4 + 2] = __fmaf_rn(b[j * 4 + 2], sw1 * sx0, acc[j * 4 + 2]);
      acc[j * 4 + 3] = __fmaf_rn(b[j * 4 + 3], sw1 * sx1, acc[j * 4 + 3]);
    }
  };

  if (full_tma) {
    if (tid == 0) {
      for (int s = 0; s < 4 && s < n_k64; s++) kick_tma(s, s);
    }
    load_scales(0, 0);
    if (1 < n_kb) load_scales(1, 1);
    oa_sm90_mbar_wait(&mbar[0], 0u);
    oa_sm90_mbar_wait(&mbar[1], 0u);
    phases ^= 3u;
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
    {
      uint64_t da0 = oa_sm90_desc_64b_k(sm_a + 0 * 4096), db0 = oa_sm90_desc_64b_k(sm_b + 0 * 8192 + wg * 4096);
      uint64_t da1 = oa_sm90_desc_64b_k(sm_a + 1 * 4096), db1 = oa_sm90_desc_64b_k(sm_b + 1 * 8192 + wg * 4096);
      oa_sm90_wgmma_m64n64k32_e4m3(blk0, da0,     db0,     0);
      oa_sm90_wgmma_m64n64k32_e4m3(blk0, da0 + 2, db0 + 2, 1);
      oa_sm90_wgmma_m64n64k32_e4m3(blk0, da1,     db1,     1);
      oa_sm90_wgmma_m64n64k32_e4m3(blk0, da1 + 2, db1 + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }

    int sc_prev = 0;
    auto run_kb = [&](int kb, float (&bcur)[32], const float (&bprev)[32], int cur_p, int prev_p) {
      int s0 = cur_p * 2, s1 = s0 + 1, p0 = prev_p * 2, p1 = p0 + 1;
      int sc_next = (sc_prev == 0) ? 2 : (sc_prev - 1);
      oa_sm90_mbar_wait(&mbar[s0], (phases >> s0) & 1u);
      oa_sm90_mbar_wait(&mbar[s1], (phases >> s1) & 1u);
      phases ^= (3u << s0);
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t da0 = oa_sm90_desc_64b_k(sm_a + s0 * 4096), db0 = oa_sm90_desc_64b_k(sm_b + s0 * 8192 + wg * 4096);
      uint64_t da1 = oa_sm90_desc_64b_k(sm_a + s1 * 4096), db1 = oa_sm90_desc_64b_k(sm_b + s1 * 8192 + wg * 4096);
      oa_sm90_wgmma_m64n64k32_e4m3(bcur, da0,     db0,     0);
      oa_sm90_wgmma_m64n64k32_e4m3(bcur, da0 + 2, db0 + 2, 1);
      oa_sm90_wgmma_m64n64k32_e4m3(bcur, da1,     db1,     1);
      oa_sm90_wgmma_m64n64k32_e4m3(bcur, da1 + 2, db1 + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      __syncthreads();
      if (tid == 0 && (kb + 1) * 2 < n_k64) {
        kick_tma((kb + 1) * 2,     p0);
        kick_tma((kb + 1) * 2 + 1, p1);
      }
      if (kb + 1 < n_kb) load_scales(kb + 1, sc_next);
      accum_blk(bprev, sc_prev);
      sc_prev = (sc_prev == 2) ? 0 : (sc_prev + 1);
    };

    for (int kb = 1; kb < n_kb; kb += 2) {
      run_kb(kb, blk1, blk0, 1, 0);
      if (kb + 1 < n_kb) run_kb(kb + 1, blk0, blk1, 0, 1);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    __syncthreads();
    if (n_kb & 1) accum_blk(blk0, sc_prev);
    else          accum_blk(blk1, sc_prev);
  } else {
    if (use_mbar && tid == 0) {
      for (int s = 0; s < 2 && s < n_k64; s++) kick_tma(s, s);
    }
    for (int kb = 0; kb < n_kb; kb++) {
      load_scales(kb, 0);
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int step = kb * 2 + sub;
        int st = step & 3;
        int k_u32 = step * 16;
        uint8_t *as = sm_a + st * 4096, *bs = sm_b + st * 8192;
        if (use_mbar) {
          #pragma unroll
          for (int p = 0; p < 2; p++) {
            int ci = p * 256 + tid;
            int row = ci >> 2, c4 = ci & 3, sw_c4 = c4 ^ ((row >> 1) & 3), cn2 = bn + row;
            uint4 v = (cn2 < (int)l_n_tokens) ? *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)cn2 * qwords + k_u32 + c4 * 4]) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&bs[row * 64 + sw_c4 * 16]) = v;
          }
          oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
          phases ^= (1u << st);
          __syncthreads();
        } else {
          int row_a = tid >> 2, c4 = tid & 3, sw_c4a = c4 ^ ((row_a >> 1) & 3), rm = bm + row_a;
          uint4 va = (rm < (int)l_rows) ? reinterpret_cast<const uint4 *>(l_w_fp8.data)[oa_swz64b_u4_off(rm, step * 4 + c4, u4_row, w_swz64)] : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&as[row_a * 64 + sw_c4a * 16]) = va;
          #pragma unroll
          for (int p = 0; p < 2; p++) {
            int ci = p * 256 + tid;
            int row = ci >> 2, c4b = ci & 3, sw_c4 = c4b ^ ((row >> 1) & 3), cn2 = bn + row;
            uint4 v = (cn2 < (int)l_n_tokens) ? *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)cn2 * qwords + k_u32 + c4b * 4]) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&bs[row * 64 + sw_c4 * 16]) = v;
          }
          __syncthreads();
        }
        int next_step = step + 2;
        if (use_mbar && tid == 0 && next_step < n_k64) kick_tma(next_step, next_step & 3);
        asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
        uint64_t da = oa_sm90_desc_64b_k(as);
        uint64_t db = oa_sm90_desc_64b_k(bs + wg * 4096);
        oa_sm90_wgmma_m64n64k32_e4m3(blk0, da,     db,     (sub == 0) ? 0 : 1);
        oa_sm90_wgmma_m64n64k32_e4m3(blk0, da + 2, db + 2, 1);
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        __syncthreads();
      }
      accum_blk(blk0, 0);
      __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    int cl0 = wg * 64 + j * 8 + c_base;
    sm_out[cl0 + 0][r0_loc] = acc[j * 4 + 0] * l_scale_out;
    sm_out[cl0 + 1][r0_loc] = acc[j * 4 + 1] * l_scale_out;
    sm_out[cl0 + 0][r1_loc] = acc[j * 4 + 2] * l_scale_out;
    sm_out[cl0 + 1][r1_loc] = acc[j * 4 + 3] * l_scale_out;
  }
  __syncthreads();
  if (bm + 64 <= (int)l_rows && (l_rows & 3) == 0) {
    #pragma unroll
    for (int p = 0; p < 8; p++) {
      int idx = p * 256 + tid;
      int cl = idx >> 4, r4 = (idx & 15) * 4;
      int cn = bn + cl;
      if (cn < (int)l_n_tokens) {
        float4 v = *reinterpret_cast<const float4 *>(&sm_out[cl][r4]);
        float4 *dst = reinterpret_cast<float4 *>(&l_out.data[(int64_t)cn * l_rows + bm + r4]);
        if (l_add_out != 0) {
          float4 cur = *dst;
          v.x += cur.x; v.y += cur.y; v.z += cur.z; v.w += cur.w;
        }
        *dst = v;
      }
    }
  } else {
    for (int idx = tid; idx < 128 * 64; idx += 256) {
      int cl = idx >> 6, rl = idx & 63;
      int cn = bn + cl, rm = bm + rl;
      if (cn < (int)l_n_tokens && rm < (int)l_rows) {
        float v = sm_out[cl][rl];
        if (l_add_out != 0) l_out.data[(int64_t)cn * l_rows + rm] += v;
        else                l_out.data[(int64_t)cn * l_rows + rm] = v;
      }
    }
  }
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}

extern "C" __global__ OA_LB(256, 1) void q4_sm90_fp8_hc_up_mix(
    int64_t coax_items, int64_t l_n_tokens,
    coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales,
    coax_v_f32 l_hc_lo, coax_v_u32 l_hc_xn_bf16,
    coax_v_f32 l_mixed_out, coax_v_u32 l_x_fp8_out, coax_v_f32 l_x_scales_out) {
#if OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0) return;
  int64_t tm = item & 15, tn = item >> 4;
  int bm = (int)(tm * 128), bn = (int)(tn * 128);
  if (bn >= (int)l_n_tokens) return;
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint32_t dyn_addr = (uint32_t)__cvta_generic_to_shared(dyn_smem);
  uint32_t pad_bytes = (1024u - (dyn_addr & 1023u)) & 1023u;
  uint8_t *sm_base = dyn_smem + pad_bytes;
  // 84 KiB dyn SMEM: sm_x[4][8192]=32 KiB, sm_a[2][2][4096]=16 KiB, sm_xn[128][136]=34 KiB (bank-conflict-free!)
  uint8_t *sm_x = sm_base;
  uint8_t *sm_a = sm_base + 32768;
  uint16_t (*sm_xn)[136] = reinterpret_cast<uint16_t (*)[136]>(sm_base + 49152);
  float (*sm_out)[132] = reinterpret_cast<float (*)[132]>(sm_base);
  __shared__ __align__(8) uint64_t mbar[2];
  __shared__ float sh_sx[2][128];
  __shared__ float sh_sw[2][128];

  oa_sm90_pdl_wait();
  int tid = (int)threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  int sg = tid >> 5, slane = tid & 31;
  int warp = ltid >> 5, lane = ltid & 31;
  int r0_loc = warp * 16 + (lane >> 2), r1_loc = r0_loc + 8, c_base = (lane & 3) * 2;
  if (tid < 2) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  // Quantize d_hc_lo[bn..+127, 0..255] straight from L2 into SWIZZLE_64B sm_x[0..3] + sh_sx[0..1]
  for (int g = sg; g < 256; g += 8) {
    int tk = g >> 1, kb = g & 1, cn = bn + tk;
    float4 fv = (cn < (int)l_n_tokens) ? __ldg(reinterpret_cast<const float4 *>(&l_hc_lo.data[(int64_t)cn * 256 + kb * 128 + slane * 4])) : make_float4(0.f, 0.f, 0.f, 0.f);
    if (!isfinite(fv.x)) fv.x = 0.f; if (!isfinite(fv.y)) fv.y = 0.f;
    if (!isfinite(fv.z)) fv.z = 0.f; if (!isfinite(fv.w)) fv.w = 0.f;
    float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
    float sc = (mx > 0.f) ? (mx * (1.0f / 448.0f)) : 0.f, inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
    if (slane == 0) sh_sx[kb][tk] = sc;
    uint32_t q4 = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(fv.x * inv, fv.y * inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(fv.z * inv, fv.w * inv) << 16);
    int step = kb * 2 + (slane >> 4), c4 = (slane & 15) >> 2, sub = slane & 3, sw_c4 = c4 ^ ((tk >> 1) & 3);
    *reinterpret_cast<uint32_t *>(&sm_x[step * 8192 + tk * 64 + sw_c4 * 16 + sub * 4]) = q4;
  }
  __syncthreads();

  auto kick_w = [&](int s, int step, int st) {
    oa_sm90_mbar_expect_tx(&mbar[st], 8192u);
    int rbase = s * 2048 + bm;
    oa_sm90_tma_1d_4k(sm_a + (st * 2 + 0) * 4096, oa_swz64b_tile_ptr(l_w_fp8.data, rbase,      step, 16), &mbar[st]);
    oa_sm90_tma_1d_4k(sm_a + (st * 2 + 1) * 4096, oa_swz64b_tile_ptr(l_w_fp8.data, rbase + 64, step, 16), &mbar[st]);
  };
  const uint4 *xn_u4 = reinterpret_cast<const uint4 *>(l_hc_xn_bf16.data);
  auto load_xn_stream = [&](int s) {
    #pragma unroll 1
    for (int p = 0; p < 8; p++) {
      int idx = p * 256 + tid;
      int tk = idx >> 4, c8 = idx & 15;
      int cn = bn + tk;
      uint4 v = (cn < (int)l_n_tokens) ? __ldg(&xn_u4[((((int64_t)cn * 4 + s) * 2048 + bm) >> 3) + c8]) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(&sm_xn[tk][c8 * 8]) = v;
    }
  };

  float mix_acc[64];
  #pragma unroll
  for (int i = 0; i < 64; i++) mix_acc[i] = 0.0f;

  uint32_t phases = 0u;
  if (tid == 0) { kick_w(0, 0, 0); kick_w(0, 1, 1); }

  #pragma unroll 1
  for (int s = 0; s < 4; s++) {
    int rbase = s * 2048 + bm;
    if (tid < 128) {
      sh_sw[0][tid] = __ldg(&l_w_scales.data[(int64_t)(rbase + tid) * 2 + 0]);
      sh_sw[1][tid] = __ldg(&l_w_scales.data[(int64_t)(rbase + tid) * 2 + 1]);
    }
    load_xn_stream(s);
    float blk[64], g_acc[64];
    oa_sm90_mbar_wait(&mbar[0], (phases >> 0) & 1u); phases ^= 1u;
    oa_sm90_mbar_wait(&mbar[1], (phases >> 1) & 1u); phases ^= 2u;
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
    {
      uint64_t da0 = oa_sm90_desc_64b_k(sm_a + (0 * 2 + wg) * 4096), dx0 = oa_sm90_desc_64b_k(sm_x + 0 * 8192);
      uint64_t da1 = oa_sm90_desc_64b_k(sm_a + (1 * 2 + wg) * 4096), dx1 = oa_sm90_desc_64b_k(sm_x + 1 * 8192);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da0,     dx0,     0);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da0 + 2, dx0 + 2, 1);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da1,     dx1,     1);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da1 + 2, dx1 + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }
    __syncthreads();
    if (tid == 0) { kick_w(s, 2, 0); kick_w(s, 3, 1); }
    {
      float sw0 = sh_sw[0][wg * 64 + r0_loc], sw1 = sh_sw[0][wg * 64 + r1_loc];
      #pragma unroll
      for (int j = 0; j < 16; j++) {
        float sx0 = sh_sx[0][j * 8 + c_base], sx1 = sh_sx[0][j * 8 + c_base + 1];
        g_acc[j * 4 + 0] = blk[j * 4 + 0] * (sw0 * sx0);
        g_acc[j * 4 + 1] = blk[j * 4 + 1] * (sw0 * sx1);
        g_acc[j * 4 + 2] = blk[j * 4 + 2] * (sw1 * sx0);
        g_acc[j * 4 + 3] = blk[j * 4 + 3] * (sw1 * sx1);
      }
    }
    oa_sm90_mbar_wait(&mbar[0], (phases >> 0) & 1u); phases ^= 1u;
    oa_sm90_mbar_wait(&mbar[1], (phases >> 1) & 1u); phases ^= 2u;
    asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
    {
      uint64_t da2 = oa_sm90_desc_64b_k(sm_a + (0 * 2 + wg) * 4096), dx2 = oa_sm90_desc_64b_k(sm_x + 2 * 8192);
      uint64_t da3 = oa_sm90_desc_64b_k(sm_a + (1 * 2 + wg) * 4096), dx3 = oa_sm90_desc_64b_k(sm_x + 3 * 8192);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da2,     dx2,     0);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da2 + 2, dx2 + 2, 1);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da3,     dx3,     1);
      oa_sm90_wgmma_m64n128k32_e4m3(blk, da3 + 2, dx3 + 2, 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }
    __syncthreads();
    if (tid == 0 && s + 1 < 4) { kick_w(s + 1, 0, 0); kick_w(s + 1, 1, 1); }
    {
      float sw0 = sh_sw[1][wg * 64 + r0_loc], sw1 = sh_sw[1][wg * 64 + r1_loc];
      int dl0 = wg * 64 + r0_loc, dl1 = wg * 64 + r1_loc;
      #pragma unroll
      for (int j = 0; j < 16; j++) {
        int tk0 = j * 8 + c_base, tk1 = tk0 + 1;
        float sx0 = sh_sx[1][tk0], sx1 = sh_sx[1][tk1];
        float g00 = __fmaf_rn(blk[j * 4 + 0], sw0 * sx0, g_acc[j * 4 + 0]);
        float g01 = __fmaf_rn(blk[j * 4 + 1], sw0 * sx1, g_acc[j * 4 + 1]);
        float g10 = __fmaf_rn(blk[j * 4 + 2], sw1 * sx0, g_acc[j * 4 + 2]);
        float g11 = __fmaf_rn(blk[j * 4 + 3], sw1 * sx1, g_acc[j * 4 + 3]);
        mix_acc[j * 4 + 0] = __fmaf_rn(__uint_as_float((uint32_t)sm_xn[tk0][dl0] << 16), __fdividef(1.0f, 1.0f + __expf(-g00)), mix_acc[j * 4 + 0]);
        mix_acc[j * 4 + 1] = __fmaf_rn(__uint_as_float((uint32_t)sm_xn[tk1][dl0] << 16), __fdividef(1.0f, 1.0f + __expf(-g01)), mix_acc[j * 4 + 1]);
        mix_acc[j * 4 + 2] = __fmaf_rn(__uint_as_float((uint32_t)sm_xn[tk0][dl1] << 16), __fdividef(1.0f, 1.0f + __expf(-g10)), mix_acc[j * 4 + 2]);
        mix_acc[j * 4 + 3] = __fmaf_rn(__uint_as_float((uint32_t)sm_xn[tk1][dl1] << 16), __fdividef(1.0f, 1.0f + __expf(-g11)), mix_acc[j * 4 + 3]);
      }
    }
    if (s + 1 < 4) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 16; j++) {
    int tk0 = j * 8 + c_base;
    sm_out[tk0 + 0][wg * 64 + r0_loc] = mix_acc[j * 4 + 0] * 0.25f;
    sm_out[tk0 + 1][wg * 64 + r0_loc] = mix_acc[j * 4 + 1] * 0.25f;
    sm_out[tk0 + 0][wg * 64 + r1_loc] = mix_acc[j * 4 + 2] * 0.25f;
    sm_out[tk0 + 1][wg * 64 + r1_loc] = mix_acc[j * 4 + 3] * 0.25f;
  }
  __syncthreads();

  for (int tk = sg; tk < 128; tk += 8) {
    int cn = bn + tk;
    if (cn < (int)l_n_tokens) {
      float4 v = *reinterpret_cast<const float4 *>(&sm_out[tk][slane * 4]);
      __stcs(reinterpret_cast<float4 *>(&l_mixed_out.data[(int64_t)cn * 2048 + bm + slane * 4]), v);
      if (!isfinite(v.x)) v.x = 0.f; if (!isfinite(v.y)) v.y = 0.f;
      if (!isfinite(v.z)) v.z = 0.f; if (!isfinite(v.w)) v.w = 0.f;
      float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      float sc = (mx > 0.f) ? (mx * (1.0f / 448.0f)) : 0.f, inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
      int64_t grp = (int64_t)cn * 16 + tm;
      if (slane == 0) l_x_scales_out.data[grp] = sc;
      uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(v.x * inv, v.y * inv);
      uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(v.z * inv, v.w * inv);
      l_x_fp8_out.data[grp * 32 + slane] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
  }
  oa_sm90_pdl_launch_dependents();
#else
  (void)coax_items; (void)l_n_tokens; (void)l_w_fp8; (void)l_w_scales;
  (void)l_hc_lo; (void)l_hc_xn_bf16; (void)l_mixed_out; (void)l_x_fp8_out; (void)l_x_scales_out;
#endif
}""",

"q4_sm90_fp8_gemm_dense_32": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm90_fp8_gemm_dense_32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_has_tma, float l_scale_out, int64_t l_add_out, coax_v_u32 l_tmap_w, coax_v_u32 l_tmap_x, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  int x_tma   = (l_has_tma != 0) ? 1 : 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; l_has_tma = 0; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int bm = (int)((item % rtiles) * 64);
  int bn = (int)((item / rtiles) * 32);
  if (bm >= (int)l_rows || bn >= (int)l_n_tokens) return;
  int a_bulk   = (w_swz64 && bm + 64 <= (int)l_rows) ? 1 : 0;
  int use_mbar = (l_has_tma != 0 || a_bulk) ? 1 : 0;

  __shared__ __align__(512) uint8_t sm_a[3][64 * 64];
  __shared__ __align__(512) uint8_t sm_b[3][32 * 64];
  __shared__ __align__(8) uint64_t mbar[3];
  __shared__ float sh_sw[64];
  __shared__ float sh_sx[32];

  oa_sm90_pdl_wait();
  int tid = (int)threadIdx.x;
  int n_k64 = (int)(l_cols >> 6);
  int n_kb  = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);
  int u4_row = qwords >> 2;

  if (use_mbar && tid < 3) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  const void *tmap_a = (const void *)l_tmap_w.data;
  const void *tmap_b = (const void *)l_tmap_x.data;
  uint32_t tx_bytes = (l_has_tma != 0) ? (64u * 64u + 32u * 64u) : (4096u + (x_tma ? (32u * 64u) : 0u));
  if (use_mbar && tid == 0) {
    for (int s = 0; s < 2 && s < n_k64; s++) {
      oa_sm90_mbar_expect_tx(&mbar[s], tx_bytes);
      if (l_has_tma != 0) oa_sm90_tma_2d(sm_a[s], tmap_a, s * 64, bm, &mbar[s]);
      else                oa_sm90_tma_1d_4k(sm_a[s], oa_swz64b_tile_ptr(l_w_fp8.data, bm, s, u4_row), &mbar[s]);
      if (l_has_tma != 0 || x_tma) oa_sm90_tma_2d(sm_b[s], tmap_b, s * 64, bn, &mbar[s]);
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
      int k_u32 = step * 16;
      if (use_mbar) {
        if (l_has_tma == 0 && !x_tma) {
          int row = tid >> 2, c4 = tid & 3, sw_c4 = c4 ^ ((row >> 1) & 3), cn2 = bn + row;
          uint4 v = (cn2 < (int)l_n_tokens) ? *reinterpret_cast<const uint4*>(&l_x_fp8.data[(int64_t)cn2 * qwords + k_u32 + c4 * 4]) : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sm_b[st][row * 64 + sw_c4 * 16]) = v;
        }
        oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
        phases ^= (1u << st);
        if (l_has_tma == 0 && !x_tma) __syncthreads();
      } else {
        if (w_swz64 && bm + 64 <= (int)l_rows) {
          const uint4 *tile_u4 = reinterpret_cast<const uint4 *>(oa_swz64b_tile_ptr(l_w_fp8.data, bm, step, u4_row));
          *reinterpret_cast<uint4 *>(&sm_a[st][tid * 16]) = tile_u4[tid];
          *reinterpret_cast<uint4 *>(&sm_a[st][(tid + 128) * 16]) = tile_u4[tid + 128];
        } else {
          #pragma unroll
          for (int p = 0; p < 2; p++) {
            int ci = p * 128 + tid;
            int row = ci >> 2;
            int c4 = ci & 3;
            int sw_c4 = c4 ^ ((row >> 1) & 3);
            int rm = bm + row;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rm < (int)l_rows) {
              int64_t off4 = oa_swz64b_u4_off(rm, step * 4 + c4, u4_row, w_swz64);
              v = reinterpret_cast<const uint4 *>(l_w_fp8.data)[off4];
            }
            *reinterpret_cast<uint4 *>(&sm_a[st][row * 64 + sw_c4 * 16]) = v;
          }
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
      if (use_mbar && tid == 0 && next_step < n_k64) {
        int nst = next_step % 3;
        oa_sm90_mbar_expect_tx(&mbar[nst], tx_bytes);
        if (l_has_tma != 0) oa_sm90_tma_2d(sm_a[nst], tmap_a, next_step * 64, bm, &mbar[nst]);
        else                oa_sm90_tma_1d_4k(sm_a[nst], oa_swz64b_tile_ptr(l_w_fp8.data, bm, next_step, u4_row), &mbar[nst]);
        if (l_has_tma != 0 || x_tma) oa_sm90_tma_2d(sm_b[nst], tmap_b, next_step * 64, bn, &mbar[nst]);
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_gemv_small": r"""extern "C" __global__ OA_LB(128, 4) void q4_sm90_fp8_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_fp8, coax_v_f32 l_w_scales, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  oa_sm90_pdl_wait();
  int tid    = (int)threadIdx.x;
  int warp   = tid >> 5;
  int lane   = tid & 31;
  int g      = lane >> 2;
  int lt     = lane & 3;
  int base_l = lane & ~3;
  int n_kb   = (int)(l_cols >> 7);
  int qwords = (int)(l_cols >> 2);
  int u4_row = qwords >> 2;
  int n_blk32 = (int)(l_cols >> 5);

  if (l_x_scales.count == l_n_tokens * l_cols) {
    if (l_n_tokens == 1 && l_rows > 16384 && w_swz64 && l_cols == 2048) {
      __shared__ float sm_x[2048];
      const float4 *x4_in = reinterpret_cast<const float4 *>(l_x_scales.data);
      float4 *sm_x4 = reinterpret_cast<float4 *>(sm_x);
      #pragma unroll
      for (int i = tid; i < 512; i += 128) sm_x4[i] = __ldg(&x4_in[i]);
      __syncthreads();
      const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_w_fp8.data);
      int ctiles = u4_row >> 2, row_off = lane >> 2, c4 = lane & 3;
      auto dot16_sm = [&](uint4 wv, int u4_c) -> float {
        const float4 *x4 = reinterpret_cast<const float4 *>(sm_x + u4_c * 16);
        auto d4 = [](uint32_t wb, float4 xv) -> float {
          uint32_t h0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb & 0xFFFFu));
          uint32_t h1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb >> 16));
          return __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 & 0xFFFFu)), xv.x,
                 __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 >> 16)),     xv.y,
                 __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), xv.z,
                           oa_sm90_f16_to_f32((uint16_t)(h1 >> 16))    * xv.w)));
        };
        return (d4(wv.x, x4[0]) + d4(wv.y, x4[1])) + (d4(wv.z, x4[2]) + d4(wv.w, x4[3]));
      };
      for (int64_t r0 = item * 64 + warp * 8; r0 < item * 64 + 64 && r0 < l_rows; r0 += 32) {
        int64_t r = r0 + row_off;
        int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
        const uint4 *rt_base = w4_all + ((r0 >> 6) * ctiles) * 256;
        bool ok_r = (r < l_rows);
        const float *sr = l_w_scales.data + (ok_r ? r : 0) * n_kb;
        float acc = 0.0f;
        if (ok_r) {
          #pragma unroll 2
          for (int kb = 0; kb < 16; kb++) {
            float sw = __ldg(&sr[kb]);
            uint4 w0 = __ldg(&rt_base[(kb * 2 + 0) * 256 + rl * 4 + c4]);
            uint4 w1 = __ldg(&rt_base[(kb * 2 + 1) * 256 + rl * 4 + c4]);
            int uc0 = (kb * 2 + 0) * 4 + log_c4, uc1 = (kb * 2 + 1) * 4 + log_c4;
            acc = __fmaf_rn(dot16_sm(w0, uc0) + dot16_sm(w1, uc1), sw, acc);
          }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (c4 == 0 && ok_r) {
          float v = acc * l_scale_out;
          if (l_add_out) l_out.data[r] += v; else l_out.data[r] = v;
        }
      }
      oa_sm90_pdl_launch_dependents();
      return;
    }
    if (l_n_tokens <= 12 && l_rows > 16384 && w_swz64 && (l_cols & 127) == 0) {
      // 100%-coalesced 512B-burst SWIZZLE_64B warp-8-row zero-spill bit-exact fast path for T=1..12 dvocab / lm_head (1x weight read!)
      const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_w_fp8.data);
      int ctiles = u4_row >> 2, row_off = lane >> 2, c4 = lane & 3;
      auto dot16 = [](uint4 wv, const float *xb, int u4_c) -> float {
        const float4 *x4 = reinterpret_cast<const float4 *>(xb + u4_c * 16);
        auto d4 = [](uint32_t wb, float4 xv) -> float {
          uint32_t h0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb & 0xFFFFu));
          uint32_t h1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb >> 16));
          return __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 & 0xFFFFu)), xv.x,
                 __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 >> 16)),     xv.y,
                 __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), xv.z,
                           oa_sm90_f16_to_f32((uint16_t)(h1 >> 16))    * xv.w)));
        };
        return (d4(wv.x, __ldg(&x4[0])) + d4(wv.y, __ldg(&x4[1]))) + (d4(wv.z, __ldg(&x4[2])) + d4(wv.w, __ldg(&x4[3])));
      };
      for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
        int ntok = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
        for (int64_t r0 = item * 64 + warp * 8; r0 < item * 64 + 64 && r0 < l_rows; r0 += 32) {
          int64_t r = r0 + row_off;
          int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
          const uint4 *rt_base = w4_all + ((r0 >> 6) * ctiles) * 256;
          bool ok_r = (r < l_rows);
          const float *sr = l_w_scales.data + (ok_r ? r : 0) * n_kb;
          float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          for (int kb = 0; kb < n_kb; kb++) {
            float sw = ok_r ? __ldg(&sr[kb]) : 0.0f;
            uint4 w0 = ok_r ? __ldg(&rt_base[(kb * 2 + 0) * 256 + rl * 4 + c4]) : make_uint4(0u,0u,0u,0u);
            uint4 w1 = ok_r ? __ldg(&rt_base[(kb * 2 + 1) * 256 + rl * 4 + c4]) : make_uint4(0u,0u,0u,0u);
            if (ok_r) {
              int uc0 = (kb * 2 + 0) * 4 + log_c4, uc1 = (kb * 2 + 1) * 4 + log_c4;
              for (int tk = 0; tk < ntok; tk++) {
                const float *xb = l_x_scales.data + (t0 + tk) * l_cols;
                float bsum = dot16(w0, xb, uc0) + dot16(w1, xb, uc1);
                acc[tk] = __fmaf_rn(bsum, sw, acc[tk]);
              }
            }
          }
          for (int tk = 0; tk < ntok; tk++) {
            float a = acc[tk];
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            if (c4 == 0 && ok_r) {
              float v = a * l_scale_out;
              if (l_add_out) l_out.data[(t0 + tk) * l_rows + r] += v; else l_out.data[(t0 + tk) * l_rows + r] = v;
            }
          }
        }
      }
      oa_sm90_pdl_launch_dependents();
      return;
    }
    const int split_k4 = (l_rows <= 16384) ? 1 : 0;
    const int half_m   = (l_rows <= 4096) ? 1 : 0;
    int64_t r0 = split_k4 ? (half_m ? (item * 8) : (item * 16)) : (item * 64 + warp * 16);
    int64_t rl = r0 + g;
    int64_t rh = half_m ? l_rows : (rl + 8);
    const uint2 *w2_all = reinterpret_cast<const uint2 *>(l_w_fp8.data);
    const float *sc_l = (rl < l_rows) ? (l_w_scales.data + rl * n_kb) : nullptr;
    const float *sc_h = (rh < l_rows) ? (l_w_scales.data + rh * n_kb) : nullptr;
    int k_start = split_k4 ? warp : 0;
    int k_step  = split_k4 ? 4 : 1;
    __shared__ float sm_red[4][32][4];

    for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
      int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
      const float *xp_g = (g < nt) ? (l_x_scales.data + (t0 + g) * l_cols) : nullptr;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

      for (int blk32 = k_start; blk32 < n_blk32; blk32 += k_step * 2) {
        int b1 = blk32 + k_step;
        float sl0 = (sc_l != nullptr) ? __ldg(&sc_l[blk32 >> 2]) : 0.0f, sh0 = (sc_h != nullptr) ? __ldg(&sc_h[blk32 >> 2]) : 0.0f;
        uint2 ul0 = (rl < l_rows) ? __ldg(&w2_all[oa_swz64b_u2_off(rl, blk32 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
        uint2 uh0 = (rh < l_rows) ? __ldg(&w2_all[oa_swz64b_u2_off(rh, blk32 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
        float sl1 = (b1 < n_blk32 && sc_l != nullptr) ? __ldg(&sc_l[b1 >> 2]) : 0.0f, sh1 = (b1 < n_blk32 && sc_h != nullptr) ? __ldg(&sc_h[b1 >> 2]) : 0.0f;
        uint2 ul1 = (b1 < n_blk32 && rl < l_rows) ? __ldg(&w2_all[oa_swz64b_u2_off(rl, b1 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
        uint2 uh1 = (b1 < n_blk32 && rh < l_rows) ? __ldg(&w2_all[oa_swz64b_u2_off(rh, b1 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int cb = (p == 0) ? blk32 : b1;
          if (cb < n_blk32) {
            uint2 ul = (p == 0) ? ul0 : ul1, uh = (p == 0) ? uh0 : uh1;
            float sl = (p == 0) ? sl0 : sl1, sh = (p == 0) ? sh0 : sh1;
            uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u, a0, a2, a1, a3;
            if (xp_g != nullptr) {
              int c0_col = cb * 32 + lt * 2;
              float2 f0 = oa_sm90_ldg_f2(xp_g + c0_col), f1 = oa_sm90_ldg_f2(xp_g + c0_col + 8);
              float2 f2 = oa_sm90_ldg_f2(xp_g + c0_col + 16), f3 = oa_sm90_ldg_f2(xp_g + c0_col + 24);
              b0a = oa_sm90_pack_bf16x2(f0.x, f0.y); b1a = oa_sm90_pack_bf16x2(f1.x, f1.y);
              b0b = oa_sm90_pack_bf16x2(f2.x, f2.y); b1b = oa_sm90_pack_bf16x2(f3.x, f3.y);
            }
            oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 0, a0, a2); oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 0, a1, a3);
            oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
            oa_sm90_e4m3_u2_to_a16(ul, sl, base_l, lt, 1, a0, a2); oa_sm90_e4m3_u2_to_a16(uh, sh, base_l, lt, 1, a1, a3);
            oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
          }
        }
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
    oa_sm90_pdl_launch_dependents();
    return;
  }

  const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_w_fp8.data);
  const uint4 *x4_all = reinterpret_cast<const uint4 *>(l_x_fp8.data);
  int64_t r_step_cta = (l_rows <= 16384) ? 16 : 64;
  for (int64_t r = item * r_step_cta + warp; r < item * r_step_cta + r_step_cta && r < l_rows; r += 4) {
    const float *sr = l_w_scales.data + r * n_kb;
    for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
      int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const uint4 *x4_b = x4_all + t0 * u4_row;
      const float *xs   = l_x_scales.data + t0 * n_kb;
      for (int kb4 = 0; kb4 < n_kb; kb4 += 4) {
        int kb = kb4 + (lane >> 3);
        if (kb < n_kb) {
          int u4_col = kb * 8 + (lane & 7);
          uint4 wv = __ldg(&w4_all[oa_swz64b_u4_off(r, u4_col, u4_row, w_swz64)]);
          float sw = __ldg(&sr[kb]);
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            if (k < nt) {
              uint4 xv = __ldg(&x4_b[(int64_t)k * u4_row + u4_col]);
              float sx = __ldg(&xs[(int64_t)k * n_kb + kb]) * sw;
              float dot16 = oa_sm90_fp8x4_dot(wv.x, xv.x) + oa_sm90_fp8x4_dot(wv.y, xv.y) +
                            oa_sm90_fp8x4_dot(wv.z, xv.z) + oa_sm90_fp8x4_dot(wv.w, xv.w);
              acc[k] = __fmaf_rn(dot16, sx, acc[k]);
            }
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_gu": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_gu(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, int64_t l_has_tma, coax_v_u32 l_tmap_g, coax_v_u32 l_tmap_u, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; l_has_tma = 0; }
  int persist = (coax_items < 0) ? 1 : 0;
  int64_t max_items = persist ? -coax_items : coax_items;
  if (l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  oa_sm90_pdl_wait();
  int64_t rtiles = (l_n_ff_exp + 63) >> 6;
  int64_t total_tiles = (int64_t)l_n_active_in.data[1] * rtiles;
  if (total_tiles > max_items) total_tiles = max_items;

  __shared__ __align__(512) union {
    struct {
      uint8_t gu[3][2][64 * 64];
      uint8_t x[3][64 * 64];
    } gux;
    float out[64][68];
  } sm;
  __shared__ __align__(8) uint64_t mbar[3];
  __shared__ float sh_s[3][2][64];
  __shared__ float sh_sx[3][64];
  __shared__ int sh_tok[64];
  __shared__ int64_t sh_item;

  int tid  = (int)threadIdx.x;
  int wg   = tid >> 7;
  int ltid = tid & 127;
  int n_k64  = (int)(l_n_embd >> 6);
  int n_kb   = (int)(l_n_embd >> 7);
  int qwords = (int)(l_n_embd >> 2);
  int u4_row = qwords >> 2;
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  const void *tmap_g = (const void *)l_tmap_g.data;
  const void *tmap_u = (l_merged_gu != 0) ? tmap_g : (const void *)l_tmap_u.data;
  const uint32_t *u_fp8_p = (l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data;
  const float    *u_sc_p  = (l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data;
  uint32_t phases = 0u;
  if (tid < 3) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  int warp = ltid >> 5;
  int lane = ltid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int iter = 0;; iter++) {
    int64_t item;
    if (persist) {
      if (tid == 0) sh_item = (int64_t)atomicAdd((unsigned int *)&l_n_active_in.data[2], 1u);
      __syncthreads();
      item = sh_item;
    } else {
      if (iter > 0) break;
      item = (int64_t)blockIdx.x;
    }
    if (item >= total_tiles) break;

    int64_t n_act_tot = (int64_t)l_n_active_in.data[1];
    int64_t act_idx = item / rtiles;
    int r0 = (int)((item % rtiles) * 64);
    uint32_t pack = l_mma_tiles.data[act_idx];
    int exp_id = (int)(pack >> 23);
    if ((act_idx & 1) != 0 && (int)(l_mma_tiles.data[act_idx - 1] >> 23) == exp_id) continue;
    int pair2 = ((act_idx & 1) == 0 && (act_idx + 1) < n_act_tot && (int)(l_mma_tiles.data[act_idx + 1] >> 23) == exp_id) ? 1 : 0;
    uint32_t pack1 = pair2 ? l_mma_tiles.data[act_idx + 1] : 0u;
    int off    = (int)((pack >> 6) & 131071u), off1 = (int)((pack1 >> 6) & 131071u);
    int ce_raw = (int)(pack & 63u),           ce1_raw = (int)(pack1 & 63u);
    int ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);
    int ce1    = pair2 ? ((ce1_raw <= 1) ? 1 : ((ce1_raw <= 32) ? ce1_raw : 32)) : 0;

    int gu_mbar = (l_has_tma != 0 || w_swz64) ? 1 : 0;
    if (tid < 32) {
      sh_tok[tid]      = (tid < ce)  ? (int)l_gather_tok.data[off  + tid] : -1;
      sh_tok[32 + tid] = (tid < ce1) ? (int)l_gather_tok.data[off1 + tid] : -1;
    }
    __syncthreads();

    int64_t g_base = (int64_t)exp_id * exp_rows_g;
    int64_t u_base = (l_merged_gu != 0) ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
    int u_r0_tma   = (l_merged_gu != 0) ? (r0 + (int)l_n_ff_exp) : r0;

    int x_row = tid >> 2, x_c4 = tid & 3, x_swc4 = x_c4 ^ ((x_row >> 1) & 3);
    int x_ti  = (x_row < 32 || pair2) ? sh_tok[x_row] : -1;
    uint4 xv_pf = (n_k64 > 0 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
    auto kick_gu = [&](int step, int st) {
      oa_sm90_mbar_expect_tx(&mbar[st], 2u * 4096u);
      if (l_has_tma != 0) {
        oa_sm90_tma_3d(sm.gux.gu[st][0], tmap_g, step * 64, r0,       exp_id, &mbar[st]);
        oa_sm90_tma_3d(sm.gux.gu[st][1], tmap_u, step * 64, u_r0_tma, exp_id, &mbar[st]);
      } else {
        oa_sm90_tma_1d_4k(sm.gux.gu[st][0], oa_swz64b_tile_ptr(l_gate_fp8.data, g_base + r0, step, u4_row), &mbar[st]);
        oa_sm90_tma_1d_4k(sm.gux.gu[st][1], oa_swz64b_tile_ptr(u_fp8_p,         u_base + r0, step, u4_row), &mbar[st]);
      }
    };
    auto load_scales = [&](int kb, int slot) {
      if (tid < 64) {
        int rm = r0 + tid;
        sh_s[slot][0][tid] = (rm < (int)l_n_ff_exp) ? __ldg(&l_gate_scales.data[(g_base + rm) * n_kb + kb]) : 0.0f;
      } else if (tid < 128) {
        int k = tid - 64, rm = r0 + k;
        sh_s[slot][1][k]   = (rm < (int)l_n_ff_exp) ? __ldg(&u_sc_p[(u_base + rm) * n_kb + kb]) : 0.0f;
      } else if (tid < 192) {
        int ti = sh_tok[tid - 128];
        sh_sx[slot][tid - 128] = (ti >= 0) ? __ldg(&l_x_scales.data[(int64_t)ti * n_kb + kb]) : 0.0f;
      }
    };
    float acc[32], blk0[32], blk1[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) { acc[i] = 0.0f; blk0[i] = 0.0f; blk1[i] = 0.0f; }
    int nj = pair2 ? 8 : 4;
    auto accum_blk = [&](const float (&b)[32], int slot) {
      float sw0 = sh_s[slot][wg][r0_loc], sw1 = sh_s[slot][wg][r1_loc];
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        if (j < nj) {
          float sx0 = sh_sx[slot][j * 8 + c_base], sx1 = sh_sx[slot][j * 8 + c_base + 1];
          acc[j * 4 + 0] = __fmaf_rn(b[j * 4 + 0], sw0 * sx0, acc[j * 4 + 0]);
          acc[j * 4 + 1] = __fmaf_rn(b[j * 4 + 1], sw0 * sx1, acc[j * 4 + 1]);
          acc[j * 4 + 2] = __fmaf_rn(b[j * 4 + 2], sw1 * sx0, acc[j * 4 + 2]);
          acc[j * 4 + 3] = __fmaf_rn(b[j * 4 + 3], sw1 * sx1, acc[j * 4 + 3]);
        }
      }
    };

    if (gu_mbar) {
      if (tid == 0) {
        for (int s = 0; s < 2 && s < n_k64; s++) kick_gu(s, s);
      }
      load_scales(0, 0);
      if (1 < n_kb) load_scales(1, 1);
      *reinterpret_cast<uint4*>(&sm.gux.x[0][x_row * 64 + x_swc4 * 16]) = xv_pf;
      xv_pf = (1 < n_k64 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + 16 + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
      oa_sm90_mbar_wait(&mbar[0], (phases >> 0) & 1u);
      phases ^= 1u;
      __syncthreads();
      if (tid == 0 && 2 < n_k64) kick_gu(2, 2);
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
      {
        uint64_t d0 = oa_sm90_desc_64b_k(sm.gux.gu[0][wg]), dx0 = oa_sm90_desc_64b_k(sm.gux.x[0]);
        if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(blk0, d0, dx0, 0); oa_sm90_wgmma_m64n64k32_e4m3(blk0, d0 + 2, dx0 + 2, 1); }
        else       { oa_sm90_wgmma_m64n32k32_e4m3(blk0, d0, dx0, 0); oa_sm90_wgmma_m64n32k32_e4m3(blk0, d0 + 2, dx0 + 2, 1); }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      }
      *reinterpret_cast<uint4*>(&sm.gux.x[1][x_row * 64 + x_swc4 * 16]) = xv_pf;
      xv_pf = (2 < n_k64 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + 32 + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
      oa_sm90_mbar_wait(&mbar[1], (phases >> 1) & 1u);
      phases ^= 2u;
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
      {
        uint64_t d1 = oa_sm90_desc_64b_k(sm.gux.gu[1][wg]), dx1 = oa_sm90_desc_64b_k(sm.gux.x[1]);
        if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(blk0, d1, dx1, 1); oa_sm90_wgmma_m64n64k32_e4m3(blk0, d1 + 2, dx1 + 2, 1); }
        else       { oa_sm90_wgmma_m64n32k32_e4m3(blk0, d1, dx1, 1); oa_sm90_wgmma_m64n32k32_e4m3(blk0, d1 + 2, dx1 + 2, 1); }
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      }
      __syncthreads();
      if (tid == 0 && 3 < n_k64) kick_gu(3, 0);

      int sc_prev = 0;
      auto run_kb = [&](int kb, float (&bcur)[32], const float (&bprev)[32]) {
        int step0 = kb * 2, step1 = kb * 2 + 1;
        int st0 = step0 % 3, st1 = step1 % 3, st2 = (step0 + 2) % 3;
        int sc_next = (sc_prev == 0) ? 2 : (sc_prev - 1);
        *reinterpret_cast<uint4*>(&sm.gux.x[st0][x_row * 64 + x_swc4 * 16]) = xv_pf;
        xv_pf = (step1 < n_k64 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + step1 * 16 + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
        oa_sm90_mbar_wait(&mbar[st0], (phases >> st0) & 1u);
        phases ^= (1u << st0);
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
        uint64_t d0 = oa_sm90_desc_64b_k(sm.gux.gu[st0][wg]), dx0 = oa_sm90_desc_64b_k(sm.gux.x[st0]);
        if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(bcur, d0, dx0, 0); oa_sm90_wgmma_m64n64k32_e4m3(bcur, d0 + 2, dx0 + 2, 1); }
        else       { oa_sm90_wgmma_m64n32k32_e4m3(bcur, d0, dx0, 0); oa_sm90_wgmma_m64n32k32_e4m3(bcur, d0 + 2, dx0 + 2, 1); }
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();
        if (tid == 0 && step0 + 2 < n_k64) kick_gu(step0 + 2, st2);
        if (kb + 1 < n_kb) load_scales(kb + 1, sc_next);
        accum_blk(bprev, sc_prev);
        sc_prev = (sc_prev == 2) ? 0 : (sc_prev + 1);

        *reinterpret_cast<uint4*>(&sm.gux.x[st1][x_row * 64 + x_swc4 * 16]) = xv_pf;
        xv_pf = (step1 + 1 < n_k64 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + (step1 + 1) * 16 + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
        oa_sm90_mbar_wait(&mbar[st1], (phases >> st1) & 1u);
        phases ^= (1u << st1);
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
        uint64_t d1 = oa_sm90_desc_64b_k(sm.gux.gu[st1][wg]), dx1 = oa_sm90_desc_64b_k(sm.gux.x[st1]);
        if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(bcur, d1, dx1, 1); oa_sm90_wgmma_m64n64k32_e4m3(bcur, d1 + 2, dx1 + 2, 1); }
        else       { oa_sm90_wgmma_m64n32k32_e4m3(bcur, d1, dx1, 1); oa_sm90_wgmma_m64n32k32_e4m3(bcur, d1 + 2, dx1 + 2, 1); }
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();
        if (tid == 0 && step1 + 2 < n_k64) kick_gu(step1 + 2, st0);
      };

      for (int kb = 1; kb < n_kb; kb += 2) {
        run_kb(kb, blk1, blk0);
        if (kb + 1 < n_kb) run_kb(kb + 1, blk0, blk1);
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
      if (n_kb & 1) accum_blk(blk0, sc_prev);
      else          accum_blk(blk1, sc_prev);
    } else {
      for (int kb = 0; kb < n_kb; kb++) {
        load_scales(kb, 0);
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int step = kb * 2 + sub, st = step % 3;
          *reinterpret_cast<uint4*>(&sm.gux.x[st][x_row * 64 + x_swc4 * 16]) = xv_pf;
          xv_pf = (step + 1 < n_k64 && x_ti >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_fp8.data[(int64_t)x_ti * qwords + (step + 1) * 16 + x_c4 * 4])) : make_uint4(0, 0, 0, 0);
          int row = tid >> 2, c4 = tid & 3, sw_c4 = c4 ^ ((row >> 1) & 3), rm = r0 + row;
          uint4 gv = (rm < (int)l_n_ff_exp) ? reinterpret_cast<const uint4 *>(l_gate_fp8.data)[oa_swz64b_u4_off(g_base + rm, step * 4 + c4, u4_row, w_swz64)] : make_uint4(0, 0, 0, 0);
          uint4 uv = (rm < (int)l_n_ff_exp) ? reinterpret_cast<const uint4 *>(u_fp8_p)[oa_swz64b_u4_off(u_base + rm, step * 4 + c4, u4_row, w_swz64)] : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sm.gux.gu[st][0][row * 64 + sw_c4 * 16]) = gv;
          *reinterpret_cast<uint4*>(&sm.gux.gu[st][1][row * 64 + sw_c4 * 16]) = uv;
          __syncthreads();
          asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
          uint64_t dw = oa_sm90_desc_64b_k(sm.gux.gu[st][wg]), dx = oa_sm90_desc_64b_k(sm.gux.x[st]);
          if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(blk0, dw, dx, (sub == 0) ? 0 : 1); oa_sm90_wgmma_m64n64k32_e4m3(blk0, dw + 2, dx + 2, 1); }
          else       { oa_sm90_wgmma_m64n32k32_e4m3(blk0, dw, dx, (sub == 0) ? 0 : 1); oa_sm90_wgmma_m64n32k32_e4m3(blk0, dw + 2, dx + 2, 1); }
          asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          __syncthreads();
        }
        accum_blk(blk0, 0);
        __syncthreads();
      }
    }

    __syncthreads();
    if (wg == 0) {
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        if (j < nj) {
          int tk0 = j * 8 + c_base, tk1 = tk0 + 1;
          sm.out[tk0][r0_loc] = oa_sm90_silu(acc[j * 4 + 0]);
          sm.out[tk1][r0_loc] = oa_sm90_silu(acc[j * 4 + 1]);
          sm.out[tk0][r1_loc] = oa_sm90_silu(acc[j * 4 + 2]);
          sm.out[tk1][r1_loc] = oa_sm90_silu(acc[j * 4 + 3]);
        }
      }
    }
    __syncthreads();
    if (wg == 1) {
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        if (j < nj) {
          int tk0 = j * 8 + c_base, tk1 = tk0 + 1;
          sm.out[tk0][r0_loc] *= acc[j * 4 + 0];
          sm.out[tk1][r0_loc] *= acc[j * 4 + 1];
          sm.out[tk0][r1_loc] *= acc[j * 4 + 2];
          sm.out[tk1][r1_loc] *= acc[j * 4 + 3];
        }
      }
    }
    __syncthreads();
    int n_out_t = pair2 ? 64 : 32;
    if (r0 + 64 <= (int)l_n_ff_exp && (l_n_ff_exp & 3) == 0) {
      for (int idx = tid; idx < n_out_t * 16; idx += 256) {
        int tk = idx >> 4, r4 = (idx & 15) * 4;
        int dst_t = (tk < 32) ? ((tk < ce) ? (off + tk) : -1) : (((tk - 32) < ce1) ? (off1 + tk - 32) : -1);
        if (dst_t >= 0) {
          __stcs(reinterpret_cast<float4 *>(&l_swiglu_out.data[(int64_t)dst_t * l_n_ff_exp + r0 + r4]), *reinterpret_cast<const float4 *>(&sm.out[tk][r4]));
        }
      }
    } else {
      for (int idx = tid; idx < n_out_t * 64; idx += 256) {
        int tk = idx >> 6, rl_l = idx & 63, rm = r0 + rl_l;
        int dst_t = (tk < 32) ? ((tk < ce) ? (off + tk) : -1) : (((tk - 32) < ce1) ? (off1 + tk - 32) : -1);
        if (dst_t >= 0 && rm < (int)l_n_ff_exp) l_swiglu_out.data[(int64_t)dst_t * l_n_ff_exp + rm] = sm.out[tk][rl_l];
      }
    }
    if (persist) __syncthreads();
  }
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_dn": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_dn(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_has_tma, coax_v_u32 l_tmap_d, coax_v_u32 l_tmap_h, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_fp8, coax_v_f32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  int out_bf16 = ((l_has_tma & 4) != 0) ? 1 : 0;
  l_has_tma &= 3;
  int h_tma = (l_has_tma >= 2) ? 1 : 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; l_has_tma = 0; }
  int persist = (coax_items < 0) ? 1 : 0;
  int64_t max_items = persist ? -coax_items : coax_items;
  if (l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  oa_sm90_pdl_wait();
  int64_t rtiles = (l_n_embd + 127) >> 7;
  int64_t total_tiles = (int64_t)l_n_active_in.data[1] * rtiles;
  if (total_tiles > max_items) total_tiles = max_items;

  __shared__ __align__(512) union {
    struct {
      uint8_t d[3][2][64 * 64];
      uint8_t h[3][64 * 64];
    } dh;
    float out[64][132];
  } sm;
  __shared__ __align__(8) uint64_t mbar[3];
  __shared__ float sh_sd[3][128];
  __shared__ float sh_sh[3][64];
  __shared__ int sh_dst[64];
  __shared__ int64_t sh_item;

  int tid  = (int)threadIdx.x;
  int wg   = tid >> 7;
  int ltid = tid & 127;
  int n_k64  = (int)(l_n_ff_exp >> 6);
  int n_kb   = (int)(l_n_ff_exp >> 7);
  int qwords = (int)(l_n_ff_exp >> 2);
  int u4_row = qwords >> 2;
  const void *tmap_d = (const void *)l_tmap_d.data;
  const void *tmap_h = (const void *)l_tmap_h.data;
  uint32_t phases = 0u;
  if (tid < 3) oa_sm90_mbar_init(&mbar[tid], 1);
  __syncthreads();

  int warp = ltid >> 5;
  int lane = ltid & 31;
  int r0_loc = warp * 16 + (lane >> 2);
  int r1_loc = r0_loc + 8;
  int c_base = (lane & 3) * 2;

  for (int iter = 0;; iter++) {
    int64_t item;
    if (persist) {
      if (tid == 0) sh_item = (int64_t)atomicAdd((unsigned int *)&l_n_active_in.data[3], 1u);
      __syncthreads();
      item = sh_item;
    } else {
      if (iter > 0) break;
      item = (int64_t)blockIdx.x;
    }
    if (item >= total_tiles) break;

    int64_t n_act_tot = (int64_t)l_n_active_in.data[1];
    int64_t act_idx = item / rtiles;
    int r0 = (int)((item % rtiles) * 128);
    int r0_wg = r0 + wg * 64;
    uint32_t pack = l_mma_tiles.data[act_idx];
    int exp_id = (int)(pack >> 23);
    if ((act_idx & 1) != 0 && (int)(l_mma_tiles.data[act_idx - 1] >> 23) == exp_id) continue;
    int pair2 = ((act_idx & 1) == 0 && (act_idx + 1) < n_act_tot && (int)(l_mma_tiles.data[act_idx + 1] >> 23) == exp_id) ? 1 : 0;
    uint32_t pack1 = pair2 ? l_mma_tiles.data[act_idx + 1] : 0u;
    int off    = (int)((pack >> 6) & 131071u), off1 = (int)((pack1 >> 6) & 131071u);
    int ce_raw = (int)(pack & 63u),           ce1_raw = (int)(pack1 & 63u);
    int ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);
    int ce1    = pair2 ? ((ce1_raw <= 1) ? 1 : ((ce1_raw <= 32) ? ce1_raw : 32)) : 0;
    int64_t d_base = (int64_t)exp_id * l_n_embd;

    int swz_bulk1 = (w_swz64 && r0 + 64 < (int)l_n_embd) ? 1 : 0;
    int dn_mbar   = (l_has_tma != 0 || w_swz64) ? 1 : 0;
    if (tid < 32) {
      sh_dst[tid]      = (tid < ce)  ? (int)l_scatter_slot.data[off  + tid] : -1;
      sh_dst[32 + tid] = (tid < ce1) ? (int)l_scatter_slot.data[off1 + tid] : -1;
    }
    __syncthreads();

    uint32_t h_tx = h_tma ? ((pair2 ? 64u : 32u) * 64u) : 0u;
    uint32_t d_tx = (l_has_tma != 0 || swz_bulk1) ? (2u * 4096u) : 4096u;
    auto kick_dn = [&](int step, int st) {
      oa_sm90_mbar_expect_tx(&mbar[st], d_tx + h_tx);
      if (l_has_tma != 0) {
        oa_sm90_tma_3d(sm.dh.d[st][0], tmap_d, step * 64, r0,      exp_id, &mbar[st]);
        oa_sm90_tma_3d(sm.dh.d[st][1], tmap_d, step * 64, r0 + 64, exp_id, &mbar[st]);
      } else {
        oa_sm90_tma_1d_4k(sm.dh.d[st][0], oa_swz64b_tile_ptr(l_down_fp8.data, d_base + r0, step, u4_row), &mbar[st]);
        if (swz_bulk1) oa_sm90_tma_1d_4k(sm.dh.d[st][1], oa_swz64b_tile_ptr(l_down_fp8.data, d_base + r0 + 64, step, u4_row), &mbar[st]);
      }
      if (h_tma) { oa_sm90_tma_2d(sm.dh.h[st], tmap_h, step * 64, off, &mbar[st]); if (pair2) oa_sm90_tma_2d(sm.dh.h[st] + 2048, tmap_h, step * 64, off1, &mbar[st]); }
    };
    auto load_scales = [&](int kb, int slot) {
      if (tid < 128) {
        int rm = r0 + tid;
        sh_sd[slot][tid] = (rm < (int)l_n_embd) ? __ldg(&l_down_scales.data[(d_base + rm) * n_kb + kb]) : 0.0f;
      } else if (tid < 160) {
        int k = tid - 128;
        sh_sh[slot][k]      = (k < ce)  ? __ldg(&l_h_scales.data[(int64_t)(off  + k) * n_kb + kb]) : 0.0f;
        sh_sh[slot][32 + k] = (k < ce1) ? __ldg(&l_h_scales.data[(int64_t)(off1 + k) * n_kb + kb]) : 0.0f;
      }
    };
    float acc[32], blk0[32], blk1[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) { acc[i] = 0.0f; blk0[i] = 0.0f; blk1[i] = 0.0f; }
    int nj = pair2 ? 8 : 4;
    auto accum_blk = [&](const float (&b)[32], int slot) {
      float sd0 = sh_sd[slot][wg * 64 + r0_loc], sd1 = sh_sd[slot][wg * 64 + r1_loc];
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        if (j < nj) {
          float sh0 = sh_sh[slot][j * 8 + c_base], sh1 = sh_sh[slot][j * 8 + c_base + 1];
          acc[j * 4 + 0] = __fmaf_rn(b[j * 4 + 0], sd0 * sh0, acc[j * 4 + 0]);
          acc[j * 4 + 1] = __fmaf_rn(b[j * 4 + 1], sd0 * sh1, acc[j * 4 + 1]);
          acc[j * 4 + 2] = __fmaf_rn(b[j * 4 + 2], sd1 * sh0, acc[j * 4 + 2]);
          acc[j * 4 + 3] = __fmaf_rn(b[j * 4 + 3], sd1 * sh1, acc[j * 4 + 3]);
        }
      }
    };

    if (dn_mbar && h_tma) {
      auto do_wgmma = [&](float (&b)[32], uint64_t dd, uint64_t dh, int sd0) {
        if (pair2) {
          oa_sm90_wgmma_m64n64k32_e4m3(b, dd,     dh,     sd0);
          oa_sm90_wgmma_m64n64k32_e4m3(b, dd + 2, dh + 2, 1);
        } else {
          oa_sm90_wgmma_m64n32k32_e4m3(b, dd,     dh,     sd0);
          oa_sm90_wgmma_m64n32k32_e4m3(b, dd + 2, dh + 2, 1);
        }
      };
      if (tid == 0) {
        for (int s = 0; s < 2 && s < n_k64; s++) kick_dn(s, s);
      }
      load_scales(0, 0);
      if (1 < n_kb) load_scales(1, 1);
      oa_sm90_mbar_wait(&mbar[0], (phases >> 0) & 1u);
      phases ^= 1u;
      __syncthreads();
      if (tid == 0 && 2 < n_k64) kick_dn(2, 2);
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
      do_wgmma(blk0, oa_sm90_desc_64b_k(sm.dh.d[0][wg]), oa_sm90_desc_64b_k(sm.dh.h[0]), 0);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      oa_sm90_mbar_wait(&mbar[1], (phases >> 1) & 1u);
      phases ^= 2u;
      asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
      do_wgmma(blk0, oa_sm90_desc_64b_k(sm.dh.d[1][wg]), oa_sm90_desc_64b_k(sm.dh.h[1]), 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      __syncthreads();
      if (tid == 0 && 3 < n_k64) kick_dn(3, 0);

      int sc_prev = 0;
      auto run_kb = [&](int kb, float (&bcur)[32], const float (&bprev)[32]) {
        int step0 = kb * 2, step1 = kb * 2 + 1;
        int st0 = step0 % 3, st1 = step1 % 3, st2 = (step0 + 2) % 3;
        int sc_next = (sc_prev == 0) ? 2 : (sc_prev - 1);
        oa_sm90_mbar_wait(&mbar[st0], (phases >> st0) & 1u);
        phases ^= (1u << st0);
        asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
        do_wgmma(bcur, oa_sm90_desc_64b_k(sm.dh.d[st0][wg]), oa_sm90_desc_64b_k(sm.dh.h[st0]), 0);
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();
        if (tid == 0 && step0 + 2 < n_k64) kick_dn(step0 + 2, st2);
        if (kb + 1 < n_kb) load_scales(kb + 1, sc_next);
        accum_blk(bprev, sc_prev);
        sc_prev = (sc_prev == 2) ? 0 : (sc_prev + 1);

        oa_sm90_mbar_wait(&mbar[st1], (phases >> st1) & 1u);
        phases ^= (1u << st1);
        asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
        do_wgmma(bcur, oa_sm90_desc_64b_k(sm.dh.d[st1][wg]), oa_sm90_desc_64b_k(sm.dh.h[st1]), 1);
        asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();
        if (tid == 0 && step1 + 2 < n_k64) kick_dn(step1 + 2, st0);
      };

      for (int kb = 1; kb < n_kb; kb += 2) {
        run_kb(kb, blk1, blk0);
        if (kb + 1 < n_kb) run_kb(kb + 1, blk0, blk1);
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
      if (n_kb & 1) accum_blk(blk0, sc_prev);
      else          accum_blk(blk1, sc_prev);
    } else {
      int h_row = tid >> 2, h_c4 = tid & 3, h_swc4 = h_c4 ^ ((h_row >> 1) & 3);
      int h_src = (h_row < 32) ? ((h_row < ce) ? (off + h_row) : -1) : (((h_row - 32) < ce1) ? (off1 + h_row - 32) : -1);
      if (dn_mbar && tid == 0) {
        for (int s = 0; s < 2 && s < n_k64; s++) kick_dn(s, s);
      }
      for (int kb = 0; kb < n_kb; kb++) {
        load_scales(kb, 0);
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int step = kb * 2 + sub, st = step % 3;
          uint4 hv = (h_src >= 0) ? __ldg(reinterpret_cast<const uint4 *>(&l_h_fp8.data[(int64_t)h_src * qwords + step * 16 + h_c4 * 4])) : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sm.dh.h[st][h_row * 64 + h_swc4 * 16]) = hv;
          if (dn_mbar) {
            oa_sm90_mbar_wait(&mbar[st], (phases >> st) & 1u);
            phases ^= (1u << st);
            __syncthreads();
            if (tid == 0 && step + 2 < n_k64) kick_dn(step + 2, (step + 2) % 3);
          } else {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
              int ci = p * 256 + tid, row = ci >> 2, c4 = ci & 3, sw_c4 = c4 ^ ((row >> 1) & 3);
              int wgi = row >> 6, rl = row & 63, rm = r0 + row;
              uint4 dv = (rm < (int)l_n_embd) ? reinterpret_cast<const uint4 *>(l_down_fp8.data)[oa_swz64b_u4_off(d_base + rm, step * 4 + c4, u4_row, w_swz64)] : make_uint4(0, 0, 0, 0);
              *reinterpret_cast<uint4*>(&sm.dh.d[st][wgi][rl * 64 + sw_c4 * 16]) = dv;
            }
            __syncthreads();
          }
          asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;\n" ::: "memory");
          uint64_t dd = oa_sm90_desc_64b_k(sm.dh.d[st][wg]), dh = oa_sm90_desc_64b_k(sm.dh.h[st]);
          if (pair2) { oa_sm90_wgmma_m64n64k32_e4m3(blk0, dd, dh, (sub == 0) ? 0 : 1); oa_sm90_wgmma_m64n64k32_e4m3(blk0, dd + 2, dh + 2, 1); }
          else       { oa_sm90_wgmma_m64n32k32_e4m3(blk0, dd, dh, (sub == 0) ? 0 : 1); oa_sm90_wgmma_m64n32k32_e4m3(blk0, dd + 2, dh + 2, 1); }
          asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          __syncthreads();
        }
        accum_blk(blk0, 0);
        __syncthreads();
      }
    }

    __syncthreads();
    if (r0_wg < (int)l_n_embd) {
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        if (j < nj) {
          int tk0 = j * 8 + c_base, tk1 = tk0 + 1;
          sm.out[tk0][wg * 64 + r0_loc] = acc[j * 4 + 0];
          sm.out[tk1][wg * 64 + r0_loc] = acc[j * 4 + 1];
          sm.out[tk0][wg * 64 + r1_loc] = acc[j * 4 + 2];
          sm.out[tk1][wg * 64 + r1_loc] = acc[j * 4 + 3];
        }
      }
    }
    __syncthreads();
    int n_out_t = pair2 ? 64 : 32;
    if (r0 + 128 <= (int)l_n_embd && (l_n_embd & 3) == 0) {
      if (out_bf16) {
        uint2 *dst_bf = reinterpret_cast<uint2 *>(l_moe_slot_out.data);
        for (int idx = tid; idx < n_out_t * 32; idx += 256) {
          int tk = idx >> 5, r4 = (idx & 31) * 4, sl = sh_dst[tk];
          if (sl >= 0) {
            float4 v = *reinterpret_cast<const float4 *>(&sm.out[tk][r4]);
            dst_bf[((int64_t)sl * l_n_embd + r0 + r4) >> 2] = make_uint2(coax_p_q4_pack2_bf16(v.x, v.y), coax_p_q4_pack2_bf16(v.z, v.w));
          }
        }
      } else {
        for (int idx = tid; idx < n_out_t * 32; idx += 256) {
          int tk = idx >> 5, r4 = (idx & 31) * 4, sl = sh_dst[tk];
          if (sl >= 0) {
            *reinterpret_cast<float4 *>(&l_moe_slot_out.data[(int64_t)sl * l_n_embd + r0 + r4]) = *reinterpret_cast<const float4 *>(&sm.out[tk][r4]);
          }
        }
      }
    } else {
      for (int idx = tid; idx < n_out_t * 128; idx += 256) {
        int tk = idx >> 7, rl_l = idx & 127, rm = r0 + rl_l, sl = sh_dst[tk];
        if (sl >= 0 && rm < (int)l_n_embd) l_moe_slot_out.data[(int64_t)sl * l_n_embd + rm] = sm.out[tk][rl_l];
      }
    }
    if (persist) __syncthreads();
  }
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_gu_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_gu_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_fp8, coax_v_f32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  oa_sm90_pdl_wait();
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
  int u4_row = qwords >> 2;
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_row = (int64_t)exp_id * exp_rows_g + r;
  int64_t u_row = (l_merged_gu != 0) ? (g_row + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp + r);
  const uint4 *g4_all = reinterpret_cast<const uint4 *>(l_gate_fp8.data);
  const float *g_sc_r = l_gate_scales.data + g_row * n_kb;
  const uint4 *u4_all = reinterpret_cast<const uint4 *>((l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data);
  const float *u_sc_r = ((l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data) + u_row * n_kb;
  const uint4 *x4_all = reinterpret_cast<const uint4 *>(l_x_fp8.data);

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    int ti[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) ti[k] = (k < nt) ? (int)l_gather_tok.data[off + t0 + k] : 0;
    float pg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float pu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb4 = 0; kb4 < n_kb; kb4 += 4) {
      int kb = kb4 + (lane >> 3);
      if (kb < n_kb) {
        int u4_col = kb * 8 + (lane & 7);
        float sg = __ldg(&g_sc_r[kb]);
        float su = __ldg(&u_sc_r[kb]);
        uint4 gw = __ldg(&g4_all[oa_swz64b_u4_off(g_row, u4_col, u4_row, w_swz64)]);
        uint4 uw = __ldg(&u4_all[oa_swz64b_u4_off(u_row, u4_col, u4_row, w_swz64)]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nt) {
            float sx = __ldg(&l_x_scales.data[(int64_t)ti[k] * n_kb + kb]);
            uint4 xw = __ldg(&x4_all[(int64_t)ti[k] * u4_row + u4_col]);
            float dg = oa_sm90_fp8x4_dot(gw.x, xw.x) + oa_sm90_fp8x4_dot(gw.y, xw.y) +
                       oa_sm90_fp8x4_dot(gw.z, xw.z) + oa_sm90_fp8x4_dot(gw.w, xw.w);
            float du = oa_sm90_fp8x4_dot(uw.x, xw.x) + oa_sm90_fp8x4_dot(uw.y, xw.y) +
                       oa_sm90_fp8x4_dot(uw.z, xw.z) + oa_sm90_fp8x4_dot(uw.w, xw.w);
            pg[k] = __fmaf_rn(dg, sg * sx, pg[k]);
            pu[k] = __fmaf_rn(du, su * sx, pu[k]);
          }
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fp8_moe_dn_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm90_fp8_moe_dn_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_fp8, coax_v_f32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  oa_sm90_pdl_wait();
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
  int u4_row = qwords >> 2;
  int64_t d_row = (int64_t)exp_id * l_n_embd + r;
  const uint4 *d4_all = reinterpret_cast<const uint4 *>(l_down_fp8.data);
  const float *d_sc_r = l_down_scales.data + d_row * n_kb;
  const uint4 *h4_all = reinterpret_cast<const uint4 *>(l_h_fp8.data);

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    float p[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 *h4_b = h4_all + (int64_t)(off + t0) * u4_row;
    const float *hs   = l_h_scales.data + (int64_t)(off + t0) * n_kb;
    for (int kb4 = 0; kb4 < n_kb; kb4 += 4) {
      int kb = kb4 + (lane >> 3);
      if (kb < n_kb) {
        int u4_col = kb * 8 + (lane & 7);
        float sd = __ldg(&d_sc_r[kb]);
        uint4 dw = __ldg(&d4_all[oa_swz64b_u4_off(d_row, u4_col, u4_row, w_swz64)]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < nt) {
            float sh = __ldg(&hs[(int64_t)k * n_kb + kb]);
            uint4 hw = __ldg(&h4_b[(int64_t)k * u4_row + u4_col]);
            float dd = oa_sm90_fp8x4_dot(dw.x, hw.x) + oa_sm90_fp8x4_dot(dw.y, hw.y) +
                       oa_sm90_fp8x4_dot(dw.z, hw.z) + oa_sm90_fp8x4_dot(dw.w, hw.w);
            p[k] = __fmaf_rn(dd, sd * sh, p[k]);
          }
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"ps_wb_moe_gu_fp8": r"""extern "C" __global__ OA_LB(128, 4) void ps_wb_moe_gu_fp8(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, coax_v_u32 l_gate_fp8, coax_v_f32 l_gate_scales, coax_v_u32 l_up_fp8, coax_v_f32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_f32 l_x_f32, coax_v_f32 l_swiglu_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 127) != 0) return;
  oa_sm90_pdl_wait();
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
  int u4_row  = qwords >> 2;
  int n_blk64 = (int)(l_n_embd >> 6);
  int rl = r_cta + g;
  int rh = rl + 8;
  int64_t exp_rows_g = (l_merged_gu != 0) ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = (int64_t)exp_id * exp_rows_g;
  int64_t u_base = (l_merged_gu != 0) ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
  const uint4 *gw4_all = reinterpret_cast<const uint4 *>(l_gate_fp8.data);
  const uint4 *uw4_all = reinterpret_cast<const uint4 *>((l_merged_gu != 0) ? l_gate_fp8.data : l_up_fp8.data);
  const float *u_sc_ptr = (l_merged_gu != 0) ? l_gate_scales.data : l_up_scales.data;

  const float *gsc_l = (rl < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rl) * n_kb) : nullptr;
  const float *gsc_h = (rh < (int)l_n_ff_exp) ? (l_gate_scales.data + (g_base + rh) * n_kb) : nullptr;
  const float *usc_l = (rl < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rl) * n_kb) : nullptr;
  const float *usc_h = (rh < (int)l_n_ff_exp) ? (u_sc_ptr + (u_base + rh) * n_kb) : nullptr;

  __shared__ uint32_t sm_x[8][256];
  __shared__ float sm_red[4][32][8];

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    for (int c_b64 = 0; c_b64 < n_blk64; c_b64 += 8) {
      int sub_b64 = (n_blk64 - c_b64 > 8) ? 8 : (n_blk64 - c_b64), pairs = sub_b64 * 32;
      for (int idx = tid; idx < 8 * pairs; idx += 128) {
        int tk = idx / pairs, pr = idx % pairs;
        if (tk < nt) {
          float2 f = oa_sm90_ldg_f2(l_x_f32.data + (int64_t)l_gather_tok.data[off + t0 + tk] * l_n_embd + c_b64 * 64 + pr * 2);
          sm_x[tk][pr] = oa_sm90_pack_bf16x2(f.x, f.y);
        } else sm_x[tk][pr] = 0u;
      }
      __syncthreads();
      int lb0 = warp, lb1 = warp + 4, b0_g = c_b64 + lb0, b1_g = c_b64 + lb1;
      float gsl0 = (lb0 < sub_b64 && gsc_l != nullptr) ? __ldg(&gsc_l[b0_g >> 1]) : 0.0f, gsh0 = (lb0 < sub_b64 && gsc_h != nullptr) ? __ldg(&gsc_h[b0_g >> 1]) : 0.0f;
      float usl0 = (lb0 < sub_b64 && usc_l != nullptr) ? __ldg(&usc_l[b0_g >> 1]) : 0.0f, ush0 = (lb0 < sub_b64 && usc_h != nullptr) ? __ldg(&usc_h[b0_g >> 1]) : 0.0f;
      uint4 gwl0 = (lb0 < sub_b64 && rl < (int)l_n_ff_exp) ? __ldg(&gw4_all[oa_swz64b_u4_off(g_base + rl, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 gwh0 = (lb0 < sub_b64 && rh < (int)l_n_ff_exp) ? __ldg(&gw4_all[oa_swz64b_u4_off(g_base + rh, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 uwl0 = (lb0 < sub_b64 && rl < (int)l_n_ff_exp) ? __ldg(&uw4_all[oa_swz64b_u4_off(u_base + rl, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 uwh0 = (lb0 < sub_b64 && rh < (int)l_n_ff_exp) ? __ldg(&uw4_all[oa_swz64b_u4_off(u_base + rh, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      float gsl1 = (lb1 < sub_b64 && gsc_l != nullptr) ? __ldg(&gsc_l[b1_g >> 1]) : 0.0f, gsh1 = (lb1 < sub_b64 && gsc_h != nullptr) ? __ldg(&gsc_h[b1_g >> 1]) : 0.0f;
      float usl1 = (lb1 < sub_b64 && usc_l != nullptr) ? __ldg(&usc_l[b1_g >> 1]) : 0.0f, ush1 = (lb1 < sub_b64 && usc_h != nullptr) ? __ldg(&usc_h[b1_g >> 1]) : 0.0f;
      uint4 gwl1 = (lb1 < sub_b64 && rl < (int)l_n_ff_exp) ? __ldg(&gw4_all[oa_swz64b_u4_off(g_base + rl, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 gwh1 = (lb1 < sub_b64 && rh < (int)l_n_ff_exp) ? __ldg(&gw4_all[oa_swz64b_u4_off(g_base + rh, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 uwl1 = (lb1 < sub_b64 && rl < (int)l_n_ff_exp) ? __ldg(&uw4_all[oa_swz64b_u4_off(u_base + rl, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      uint4 uwh1 = (lb1 < sub_b64 && rh < (int)l_n_ff_exp) ? __ldg(&uw4_all[oa_swz64b_u4_off(u_base + rh, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u,0u,0u,0u);
      #pragma unroll
      for (int p = 0; p < 2; p++) {
        int lb = (p == 0) ? lb0 : lb1;
        if (lb < sub_b64) {
          uint4 gwl = (p == 0) ? gwl0 : gwl1, gwh = (p == 0) ? gwh0 : gwh1, uwl = (p == 0) ? uwl0 : uwl1, uwh = (p == 0) ? uwh0 : uwh1;
          float gsl = (p == 0) ? gsl0 : gsl1, gsh = (p == 0) ? gsh0 : gsh1, usl = (p == 0) ? usl0 : usl1, ush = (p == 0) ? ush0 : ush1;
          #pragma unroll
          for (int s16 = 0; s16 < 4; s16++) {
            uint32_t b0 = sm_x[g][lb * 32 + s16 * 8 + lt], b1 = sm_x[g][lb * 32 + s16 * 8 + 4 + lt], a0, a2, a1, a3;
            oa_sm90_e4m3_u4_to_a16(gwl, gsl, base_l, lt, s16, a0, a2); oa_sm90_e4m3_u4_to_a16(gwh, gsh, base_l, lt, s16, a1, a3);
            oa_sm90_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0, b1);
            oa_sm90_e4m3_u4_to_a16(uwl, usl, base_l, lt, s16, a0, a2); oa_sm90_e4m3_u4_to_a16(uwh, ush, base_l, lt, s16, a1, a3);
            oa_sm90_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0, b1);
          }
        }
      }
      if (c_b64 + 8 < n_blk64) __syncthreads();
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"ps_wb_moe_dn_fp8": r"""extern "C" __global__ OA_LB(128, 5) void ps_wb_moe_dn_fp8(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, coax_v_u32 l_down_fp8, coax_v_f32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_f32 l_h_f32, coax_v_f32 l_moe_slot_out) {
#if OA_SM90A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 127) != 0) return;
  oa_sm90_pdl_wait();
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
  int u4_row  = qwords >> 2;
  int n_blk32 = (int)(l_n_ff_exp >> 5);
  int rl = r_cta + r_warp * 16 + g;
  int rh = rl + 8;
  int64_t d_exp_base = (int64_t)exp_id * l_n_embd;
  const uint4 *dw4_all = reinterpret_cast<const uint4 *>(l_down_fp8.data);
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

      int sub_b64 = sub_blks >> 1;
      for (int lb64 = k_warp; lb64 < sub_b64; lb64 += 4) {
        int lb1 = lb64 + 2, b0_g = (blk_t >> 1) + lb64, b1_g = (blk_t >> 1) + lb1;
        float sl0 = (dsc_l != nullptr) ? __ldg(&dsc_l[b0_g >> 1]) : 0.0f, sh0 = (dsc_h != nullptr) ? __ldg(&dsc_h[b0_g >> 1]) : 0.0f;
        uint4 wl0 = (rl < (int)l_n_embd) ? __ldg(&dw4_all[oa_swz64b_u4_off(d_exp_base + rl, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wh0 = (rh < (int)l_n_embd) ? __ldg(&dw4_all[oa_swz64b_u4_off(d_exp_base + rh, b0_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u, 0u, 0u, 0u);
        float sl1 = (lb1 < sub_b64 && dsc_l != nullptr) ? __ldg(&dsc_l[b1_g >> 1]) : 0.0f, sh1 = (lb1 < sub_b64 && dsc_h != nullptr) ? __ldg(&dsc_h[b1_g >> 1]) : 0.0f;
        uint4 wl1 = (lb1 < sub_b64 && rl < (int)l_n_embd) ? __ldg(&dw4_all[oa_swz64b_u4_off(d_exp_base + rl, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wh1 = (lb1 < sub_b64 && rh < (int)l_n_embd) ? __ldg(&dw4_all[oa_swz64b_u4_off(d_exp_base + rh, b1_g * 4 + lt, u4_row, w_swz64)]) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int lb = (p == 0) ? lb64 : lb1;
          if (lb < sub_b64) {
            uint4 wl = (p == 0) ? wl0 : wl1, wh = (p == 0) ? wh0 : wh1;
            float sl = (p == 0) ? sl0 : sl1, sh = (p == 0) ? sh0 : sh1;
            #pragma unroll
            for (int s16 = 0; s16 < 4; s16++) {
              int hb = lb * 32 + s16 * 8;
              uint32_t b0 = sm_h[g][hb + lt], b1 = sm_h[g][hb + 4 + lt], a0, a2, a1, a3;
              oa_sm90_e4m3_u4_to_a16(wl, sl, base_l, lt, s16, a0, a2); oa_sm90_e4m3_u4_to_a16(wh, sh, base_l, lt, s16, a1, a3);
              oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
          }
        }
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
  oa_sm90_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm90_fa3_qsa": r"""extern "C" __global__ OA_LB(256, 1) void q4_sm90_fa3_qsa(int64_t coax_items, int64_t l_n_tokens, int64_t l_past_len, int64_t l_dense, int64_t l_union_stride, int64_t l_kv_mode, int64_t l_head_dim, int64_t l_n_head_kv, int64_t l_has_tma, coax_v_u32 l_tmap_k, coax_v_u32 l_tmap_v, coax_v_f32 l_q_in, coax_v_f32 l_gate_in, coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u32 l_union_blocks, coax_v_s32 l_union_counts, coax_v_f32 l_attn_out) {
#if OA_SM90A_ENABLED
  (void)l_has_tma; (void)l_tmap_k; (void)l_tmap_v;
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_n_head_kv <= 0 || (l_head_dim != 256 && l_head_dim != 128)) return;
  oa_sm90_pdl_wait();
  int n_hkv = (int)l_n_head_kv;
  int hd    = (int)l_head_dim;
  int qg    = (int)(item / n_hkv);
  int hkv   = (int)(item % n_hkv);
  int q_step = (l_dense != 0) ? 16 : 4;
  int tok0  = qg * q_step;
  if (tok0 >= (int)l_n_tokens) return;
  int nq    = (tok0 + q_step <= (int)l_n_tokens) ? q_step : ((int)l_n_tokens - tok0);
  int n_head = n_hkv * 8;
  int n_dchunks = hd >> 6;
  int blks_per_hd = hd >> 5;
  int max_valid_cell = (int)(l_past_len + l_n_tokens);
  int max_pos_cta = (int)l_past_len + tok0 + nq - 1;
  float scale_log2 = ((hd == 256) ? 0.0625f : 0.0883883476f) * 1.4426950408889634f;
  auto fast_exp2 = [](float x) -> float { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; };

  extern __shared__ __align__(16) uint8_t dyn_smem_raw[];
  uint32_t dyn_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dyn_smem_raw));
  uint8_t *dyn_smem = dyn_smem_raw + ((1024u - (dyn_addr & 1023u)) & 1023u);
  uint8_t (*sm_q)[4][64 * 128] = reinterpret_cast<uint8_t (*)[4][64 * 128]>(dyn_smem);
  uint8_t (*sm_kv)[32 * 128]   = reinterpret_cast<uint8_t (*)[32 * 128]>(dyn_smem + 65536);
  uint8_t (*sm_p)[64 * 64]     = reinterpret_cast<uint8_t (*)[64 * 64]>(dyn_smem + 81920);
  __shared__ int sh_cells[32];
  __shared__ uint16_t sh_mask[32];
  __shared__ int sh_any_valid;

  int tid  = (int)threadIdx.x;
  int wg   = tid >> 7;
  int ltid = tid & 127;
  int warp = ltid >> 5;
  int lane = ltid & 31;

  for (int idx = tid; idx < 128 * (hd >> 3); idx += 256) {
    int qrow_all = idx / (hd >> 3);
    int g8       = idx % (hd >> 3);
    int wgi      = qrow_all >> 6;
    int qrow     = qrow_all & 63;
    int dc       = g8 >> 3;
    int c16      = g8 & 7;
    int sw_c16   = c16 ^ (qrow & 7);
    int qt       = qrow_all >> 3;
    int gh       = qrow_all & 7;
    uint16_t h8[8];
    if (qt < nq) {
      int64_t qb = ((int64_t)(tok0 + qt) * n_head + hkv * 8 + gh) * hd + g8 * 8;
      const float4 *qf = reinterpret_cast<const float4 *>(&l_q_in.data[qb]);
      float4 a = __ldg(&qf[0]), b = __ldg(&qf[1]);
      uint32_t *h2 = reinterpret_cast<uint32_t *>(h8);
      asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2[0]) : "f"(a.x * scale_log2), "f"(a.y * scale_log2));
      asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2[1]) : "f"(a.z * scale_log2), "f"(a.w * scale_log2));
      asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2[2]) : "f"(b.x * scale_log2), "f"(b.y * scale_log2));
      asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2[3]) : "f"(b.z * scale_log2), "f"(b.w * scale_log2));
    } else {
      #pragma unroll
      for (int k = 0; k < 8; k++) h8[k] = 0u;
    }
    *reinterpret_cast<uint4*>(&sm_q[wgi][dc][qrow * 128 + sw_c16 * 16]) = *reinterpret_cast<uint4*>(h8);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto load_kv_all = [&](const uint16_t *kv_ptr) {
    if (l_kv_mode == 1) {
      // 256 threads = 32 cells x 8 Q8_0 blocks -> loads ALL 32x256 in ONE single pass!
      int n_blks_tot = 32 * blks_per_hd;
      if (tid < n_blks_tot) {
        int row = tid / blks_per_hd;
        int blk = tid % blks_per_hd;
        int dc = blk >> 1;
        int half32 = blk & 1;
        int cell = sh_cells[row];
        if (cell >= 0) {
          int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 17;
          uint16_t sc16 = __ldg(&kv_ptr[bu]);
          uint32_t sc_h2 = (uint32_t)sc16 | ((uint32_t)sc16 << 16);
          uint32_t raw8[8];
          if (((bu + 1) & 1) == 0) {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(&kv_ptr[bu + 1]);
            #pragma unroll
            for (int k = 0; k < 8; k++) raw8[k] = __ldg(&p32[k]);
          } else {
            uint16_t h_lo = __ldg(&kv_ptr[bu + 1]);
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(&kv_ptr[bu + 2]);
            uint32_t prev = (uint32_t)h_lo;
            #pragma unroll
            for (int k = 0; k < 7; k++) {
              uint32_t w = __ldg(&p32[k]);
              raw8[k] = prev | ((w & 0xFFFFu) << 16);
              prev = w >> 16;
            }
            raw8[7] = prev | ((uint32_t)__ldg(&kv_ptr[bu + 16]) << 16);
          }
          auto cvt_s8x2_f16x2 = [&](uint32_t w2) -> uint32_t {
            uint32_t bias = ((w2 & 0xFFu) ^ 0x80u) | (((((w2 >> 8) & 0xFFu) ^ 0x80u)) << 16);
            uint32_t h_add = bias | 0x64006400u;
            uint32_t h_sub = 0xE480E480u;
            uint32_t val;
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(val) : "r"(h_add), "r"(h_sub));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(val) : "r"(val), "r"(sc_h2));
            return val;
          };
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            uint32_t r0 = raw8[k4 * 2 + 0], r1 = raw8[k4 * 2 + 1];
            uint4 h4 = make_uint4(cvt_s8x2_f16x2(r0), cvt_s8x2_f16x2(r0 >> 16), cvt_s8x2_f16x2(r1), cvt_s8x2_f16x2(r1 >> 16));
            int sw_c16 = (half32 * 4 + k4) ^ (row & 7);
            *reinterpret_cast<uint4*>(&sm_kv[dc][row * 128 + sw_c16 * 16]) = h4;
          }
        } else {
          uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          #pragma unroll
          for (int k4 = 0; k4 < 4; k4++) {
            int sw_c16 = (half32 * 4 + k4) ^ (row & 7);
            *reinterpret_cast<uint4*>(&sm_kv[dc][row * 128 + sw_c16 * 16]) = z4;
          }
        }
      }
    } else {
      for (int dc = 0; dc < n_dchunks; dc++) {
        int row = tid >> 3, c16 = tid & 7, sw_c16 = c16 ^ (row & 7);
        int cell = sh_cells[row];
        uint16_t h8[8] = {0,0,0,0,0,0,0,0};
        if (cell >= 0) {
          int d0 = dc * 64 + c16 * 8;
          if (l_kv_mode == 0) {
            int64_t off = ((int64_t)cell * n_hkv + hkv) * hd + d0;
            *reinterpret_cast<uint4*>(h8) = __ldg(reinterpret_cast<const uint4*>(&kv_ptr[off]));
          } else if (l_kv_mode == 2) {
            int blk = d0 >> 5, ln0 = d0 & 31;
            int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 9;
            float sc = oa_sm90_f16_to_f32(__ldg(&kv_ptr[bu]));
            #pragma unroll
            for (int k = 0; k < 2; k++) {
              uint32_t wd = (uint32_t)__ldg(&kv_ptr[bu + 1 + (ln0 >> 2) + k]);
              #pragma unroll
              for (int nib = 0; nib < 4; nib++) {
                int qv = (int)((wd >> (nib * 4)) & 15u) - 8;
                h8[k * 4 + nib] = oa_sm90_f32_to_f16(sc * (float)qv);
              }
            }
          } else {
            int blk = d0 >> 5, ln0 = d0 & 31;
            int64_t bu = (((int64_t)cell * n_hkv + hkv) * blks_per_hd + blk) * 17;
            uint16_t sc16 = __ldg(&kv_ptr[bu]);
            uint32_t sc_h2 = (uint32_t)sc16 | ((uint32_t)sc16 << 16);
            uint32_t *h2 = reinterpret_cast<uint32_t *>(h8);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
              uint32_t fh = oa_sm90_cvt_e4m3x2_f16x2(__ldg(&kv_ptr[bu + 1 + (ln0 >> 1) + k]));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h2[k]) : "r"(fh), "r"(sc_h2));
            }
          }
        }
        *reinterpret_cast<uint4*>(&sm_kv[dc][row * 128 + sw_c16 * 16]) = *reinterpret_cast<uint4*>(h8);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  };

  float o0[32], o1[32], o2[32], o3[32];
  #pragma unroll
  for (int i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f;

  int r0 = warp * 16 + (lane >> 2);
  int r1 = r0 + 8;
  int qt0 = wg * 8 + (r0 >> 3), gh0 = r0 & 7;
  int qt1 = wg * 8 + (r1 >> 3), gh1 = r1 & 7;
  int pos0 = (int)l_past_len + tok0 + qt0;
  int pos1 = (int)l_past_len + tok0 + qt1;
  int c_lane = (lane & 3) * 2;
  int wg_active = (wg == 0 || nq > 8) ? 1 : 0;

  int n_iter_blocks = (l_dense == 1) ? (((int)l_past_len + tok0 + nq + 3) >> 2) : (int)l_union_counts.data[qg];
  int n_kv_tiles = (n_iter_blocks + 7) >> 3;

  for (int kt = 0; kt < n_kv_tiles; kt++) {
    int b0 = kt * 8;
    if (tid < 32) {
      int bi = b0 + (tid >> 2);
      int sub = tid & 3;
      int cell = -1;
      uint16_t m16 = 0u;
      if (bi < n_iter_blocks) {
        if (l_dense == 1) {
          cell = bi * 4 + sub;
          m16 = 0xFFFFu;
        } else if (l_dense == 2) {
          uint32_t entry = __ldg(&l_union_blocks.data[(int64_t)qg * l_union_stride + bi]);
          cell = (int)(entry >> 16) * 4 + sub;
          m16 = (uint16_t)(entry & 0xFFFFu);
        } else {
          uint32_t entry = __ldg(&l_union_blocks.data[(int64_t)qg * l_union_stride + bi]);
          cell = (int)(entry >> 4) * 4 + sub;
          m16 = (uint16_t)(entry & 15u);
        }
        if (cell >= max_valid_cell) { cell = -1; m16 = 0u; }
      }
      sh_cells[tid] = cell;
      sh_mask[tid]  = m16;
      unsigned bm = __ballot_sync(0xFFFFFFFFu, cell >= 0 && cell <= max_pos_cta && m16 != 0u);
      if (tid == 0) sh_any_valid = (bm != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_any_valid) continue;

    load_kv_all(l_k_cache.data);
    float s_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) s_reg[i] = 0.0f;

    if (wg_active) {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      for (int dc = 0; dc < n_dchunks; dc++) {
        uint64_t dq = oa_sm90_desc_128b_k(sm_q[wg][dc]);
        uint64_t dk = oa_sm90_desc_128b_k(sm_kv[dc]);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) oa_sm90_wgmma_m64n32k16_f16_nt(s_reg, dq + ks * 2, dk + ks * 2, (dc == 0 && ks == 0) ? 0 : 1);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");

      float bm0 = -1e30f, bm1 = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        int ci0 = j * 8 + c_lane, ci1 = ci0 + 1;
        int cell0 = sh_cells[ci0], cell1 = sh_cells[ci1];
        uint16_t mk0 = sh_mask[ci0], mk1 = sh_mask[ci1];
        bool ok00 = (qt0 < nq) && (cell0 >= 0) && (cell0 <= pos0) && (l_dense == 1 || ((mk0 >> qt0) & 1u));
        bool ok01 = (qt0 < nq) && (cell1 >= 0) && (cell1 <= pos0) && (l_dense == 1 || ((mk1 >> qt0) & 1u));
        bool ok10 = (qt1 < nq) && (cell0 >= 0) && (cell0 <= pos1) && (l_dense == 1 || ((mk0 >> qt1) & 1u));
        bool ok11 = (qt1 < nq) && (cell1 >= 0) && (cell1 <= pos1) && (l_dense == 1 || ((mk1 >> qt1) & 1u));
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

      float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
      float a0 = (m0 > -1e20f) ? fast_exp2(m0 - mn0) : 0.0f;
      float a1 = (m1 > -1e20f) ? fast_exp2(m1 - mn1) : 0.0f;
      m0 = mn0; m1 = mn1;

      float ls0 = 0.0f, ls1 = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        float p00 = (s_reg[j * 4 + 0] > -1e20f) ? fast_exp2(s_reg[j * 4 + 0] - mn0) : 0.0f;
        float p01 = (s_reg[j * 4 + 1] > -1e20f) ? fast_exp2(s_reg[j * 4 + 1] - mn0) : 0.0f;
        float p10 = (s_reg[j * 4 + 2] > -1e20f) ? fast_exp2(s_reg[j * 4 + 2] - mn1) : 0.0f;
        float p11 = (s_reg[j * 4 + 3] > -1e20f) ? fast_exp2(s_reg[j * 4 + 3] - mn1) : 0.0f;
        ls0 += p00 + p01; ls1 += p10 + p11;
        int sw_j0 = j ^ ((r0 >> 1) & 3), sw_j1 = j ^ ((r1 >> 1) & 3);
        uint32_t h0, h1;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h0) : "f"(p00), "f"(p01));
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h1) : "f"(p10), "f"(p11));
        *reinterpret_cast<uint32_t*>(&sm_p[wg][r0 * 64 + sw_j0 * 16 + c_lane * 2]) = h0;
        *reinterpret_cast<uint32_t*>(&sm_p[wg][r1 * 64 + sw_j1 * 16 + c_lane * 2]) = h1;
      }
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1); ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1); ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
      l0 = l0 * a0 + ls0; l1 = l1 * a1 + ls1;

      #pragma unroll
      for (int j = 0; j < 8; j++) {
        o0[j*4+0] *= a0; o0[j*4+1] *= a0; o0[j*4+2] *= a1; o0[j*4+3] *= a1;
        o1[j*4+0] *= a0; o1[j*4+1] *= a0; o1[j*4+2] *= a1; o1[j*4+3] *= a1;
        if (n_dchunks > 2) {
          o2[j*4+0] *= a0; o2[j*4+1] *= a0; o2[j*4+2] *= a1; o2[j*4+3] *= a1;
          o3[j*4+0] *= a0; o3[j*4+1] *= a0; o3[j*4+2] *= a1; o3[j*4+3] *= a1;
        }
      }
    }
    __syncthreads();

    load_kv_all(l_v_cache.data);
    if (wg_active) {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t dp = oa_sm90_desc_64b_k(sm_p[wg]);
      uint64_t dv00 = oa_sm90_desc_128b_mn(sm_kv[0]), dv01 = oa_sm90_desc_128b_mn(&sm_kv[0][16 * 128]);
      uint64_t dv10 = oa_sm90_desc_128b_mn(sm_kv[1]), dv11 = oa_sm90_desc_128b_mn(&sm_kv[1][16 * 128]);
      oa_sm90_wgmma_m64n64k16_f16_nn(o0, dp, dv00, 1); oa_sm90_wgmma_m64n64k16_f16_nn(o0, dp + 2, dv01, 1);
      oa_sm90_wgmma_m64n64k16_f16_nn(o1, dp, dv10, 1); oa_sm90_wgmma_m64n64k16_f16_nn(o1, dp + 2, dv11, 1);
      if (n_dchunks > 2) {
        uint64_t dv20 = oa_sm90_desc_128b_mn(sm_kv[2]), dv21 = oa_sm90_desc_128b_mn(&sm_kv[2][16 * 128]);
        uint64_t dv30 = oa_sm90_desc_128b_mn(sm_kv[3]), dv31 = oa_sm90_desc_128b_mn(&sm_kv[3][16 * 128]);
        oa_sm90_wgmma_m64n64k16_f16_nn(o2, dp, dv20, 1); oa_sm90_wgmma_m64n64k16_f16_nn(o2, dp + 2, dv21, 1);
        oa_sm90_wgmma_m64n64k16_f16_nn(o3, dp, dv30, 1); oa_sm90_wgmma_m64n64k16_f16_nn(o3, dp + 2, dv31, 1);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }
    __syncthreads();
  }

  float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (l_kv_mode == 2) {
    float *sm_o = reinterpret_cast<float*>(dyn_smem);
    for (int pass_wg = 0; pass_wg < 2; pass_wg++) {
      if (pass_wg == 1 && nq <= 8) break;
      __syncthreads();
      if (wg == pass_wg) {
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
      }
      __syncthreads();
      int nq_p = (pass_wg == 0) ? ((nq > 8) ? 8 : nq) : (nq - 8);
      int warp_g = tid >> 5;
      for (int qr = warp_g; qr < nq_p * 8; qr += 8) {
        int qtt = pass_wg * 8 + (qr >> 3), ghh = qr & 7;
        int64_t ob = ((int64_t)(tok0 + qtt) * n_head + hkv * 8 + ghh) * hd;
        for (int b32 = 0; b32 < blks_per_hd; b32++) {
          int d = b32 * 32 + lane;
          float wv = oa_sm90_wht32_lane(sm_o[qr * hd + d], lane);
          l_attn_out.data[ob + d] = wv * oa_sm90_sigmoid(l_gate_in.data[ob + d]);
        }
      }
    }
  } else if (wg_active) {
    int64_t ob0 = ((int64_t)(tok0 + qt0) * n_head + hkv * 8 + gh0) * hd;
    int64_t ob1 = ((int64_t)(tok0 + qt1) * n_head + hkv * 8 + gh1) * hd;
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
  oa_sm90_pdl_launch_dependents();
#else
  (void)coax_items; (void)l_n_tokens; (void)l_past_len; (void)l_dense; (void)l_union_stride;
  (void)l_kv_mode; (void)l_head_dim; (void)l_n_head_kv; (void)l_has_tma;
  (void)l_tmap_k; (void)l_tmap_v; (void)l_q_in; (void)l_gate_in; (void)l_k_cache;
  (void)l_v_cache; (void)l_union_blocks; (void)l_union_counts; (void)l_attn_out;
#endif
}""",
}

anchor = 'extern "C" __global__ '
m_anc90 = re.search(r'static __device__[^\n]*\bcoax_k_q4_hc_sublayer_coop_1\([^\n]*\)\s*\{', full_src)
pos_anchor = m_anc90.start() if m_anc90 else full_src.find(anchor)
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

#if OA_SM120A_ENABLED || OA_SM90A_ENABLED
static __device__ __forceinline__ void oa_sm120_pdl_wait(void) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
static __device__ __forceinline__ void oa_sm120_pdl_launch_dependents(void) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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
#endif
#if OA_SM120A_ENABLED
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
  if (c == 255u) return 0.0f;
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
#endif
#if OA_SM120A_ENABLED || OA_SM90A_ENABLED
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
static __device__ __forceinline__ float2 oa_sm120_ldg_f2(const float *p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return __ldg(reinterpret_cast<const float2 *>(p));
  }
  return make_float2(__ldg(&p[0]), __ldg(&p[1]));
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
#if OA_SM120A_ENABLED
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
static __device__ __forceinline__ uint32_t oa_sm120_pack_f16x2_s32(float lo, float hi) {
  uint32_t out;
  float a = lo * 0.03125f, b = hi * 0.03125f;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
  return out;
}
static __device__ __forceinline__ void oa_sm120_mma_f16_acc4(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}
static __device__ __forceinline__ void oa_sm120_mxfp8_u4_to_f16(
    uint4 w4, int base_l, int lt, int k16_idx, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + k16_idx;
  uint32_t wx = __shfl_sync(0xFFFFFFFFu, w4.x, src_l);
  uint32_t wy = __shfl_sync(0xFFFFFFFFu, w4.y, src_l);
  uint32_t wz = __shfl_sync(0xFFFFFFFFu, w4.z, src_l);
  uint32_t ww = __shfl_sync(0xFFFFFFFFu, w4.w, src_l);
  a_lo = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)((((lt & 2) == 0) ? wx : wy) >> ((lt & 1) * 16)));
  a_hi = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)((((lt & 2) == 0) ? wz : ww) >> ((lt & 1) * 16)));
}
static __device__ __forceinline__ void oa_sm120_nvfp4_u4_to_f16(
    uint4 w4, int base_l, int lt, int chunk32, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + chunk32;
  uint32_t raw_lo = __shfl_sync(0xFFFFFFFFu, (sub16 == 0) ? w4.x : w4.z, src_l);
  uint32_t raw_hi = __shfl_sync(0xFFFFFFFFu, (sub16 == 0) ? w4.y : w4.w, src_l);
  a_lo = oa_sm120_cvt_e2m1x2_f16x2((raw_lo >> (lt * 8)) & 0xFFu);
  a_hi = oa_sm120_cvt_e2m1x2_f16x2((raw_hi >> (lt * 8)) & 0xFFu);
}
static __device__ __forceinline__ void oa_sm120_nvfp4_u32_to_f16(
    uint32_t w8, int base_l, int lt, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int sl = base_l + sub16 * 2;
  uint32_t raw_lo = __shfl_sync(0xFFFFFFFFu, w8, sl + 0);
  uint32_t raw_hi = __shfl_sync(0xFFFFFFFFu, w8, sl + 1);
  a_lo = oa_sm120_cvt_e2m1x2_f16x2((raw_lo >> (lt * 8)) & 0xFFu);
  a_hi = oa_sm120_cvt_e2m1x2_f16x2((raw_hi >> (lt * 8)) & 0xFFu);
}
static __device__ __forceinline__ uint32_t oa_sm120_pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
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
static __device__ __forceinline__ void oa_sm120_mxfp8_u4_to_a16(
    uint4 w4, float sc, int base_l, int lt, int k16_idx, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + k16_idx;
  uint32_t wx = __shfl_sync(0xFFFFFFFFu, w4.x, src_l);
  uint32_t wy = __shfl_sync(0xFFFFFFFFu, w4.y, src_l);
  uint32_t wz = __shfl_sync(0xFFFFFFFFu, w4.z, src_l);
  uint32_t ww = __shfl_sync(0xFFFFFFFFu, w4.w, src_l);
  uint16_t e_lo = (uint16_t)((((lt & 2) == 0) ? wx : wy) >> ((lt & 1) * 16));
  uint16_t e_hi = (uint16_t)((((lt & 2) == 0) ? wz : ww) >> ((lt & 1) * 16));
  uint32_t f_lo = oa_sm120_cvt_e4m3x2_f16x2(e_lo);
  uint32_t f_hi = oa_sm120_cvt_e4m3x2_f16x2(e_hi);
  a_lo = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}
static __device__ __forceinline__ void oa_sm120_nvfp4_u4_to_a16(
    uint4 w4, float sc, int base_l, int lt, int chunk32, int sub16, uint32_t &a_lo, uint32_t &a_hi) {
  int src_l = base_l + chunk32;
  uint32_t raw_lo = __shfl_sync(0xFFFFFFFFu, (sub16 == 0) ? w4.x : w4.z, src_l);
  uint32_t raw_hi = __shfl_sync(0xFFFFFFFFu, (sub16 == 0) ? w4.y : w4.w, src_l);
  uint32_t f_lo = oa_sm120_cvt_e2m1x2_f16x2((raw_lo >> (lt * 8)) & 0xFFu);
  uint32_t f_hi = oa_sm120_cvt_e2m1x2_f16x2((raw_hi >> (lt * 8)) & 0xFFu);
  a_lo = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_lo & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_lo >> 16)) * sc);
  a_hi = oa_sm120_pack_bf16x2(oa_sm120_f16_to_f32((uint16_t)(f_hi & 0xFFFFu)) * sc, oa_sm120_f16_to_f32((uint16_t)(f_hi >> 16)) * sc);
}
#endif
"""

sm120_replacements = {
"q4_nvfp4_quantize_act_16": r"""extern "C" __global__ OA_LB(128, 8) void q4_nvfp4_quantize_act_16(int64_t coax_items, int64_t l_n_tokens, int64_t l_cols, float l_global_scale, coax_v_f32 l_x_f32, coax_v_u32 l_out_nvfp4, coax_v_u32 l_out_scales) {
#if OA_SM120A_ENABLED
  int64_t cta = (int64_t)blockIdx.x;
  if (cta >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 63) != 0) return;
  oa_sm120_pdl_wait();
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t tot_grp = l_n_tokens * (l_cols >> 6), grp = cta * 4 + warp;
  if (grp < tot_grp) {
    float gs = (l_global_scale > 0.0f) ? l_global_scale : 1.0f;
    float2 f2 = __ldg(reinterpret_cast<const float2 *>(&l_x_f32.data[grp * 64 + lane * 2]));
    if ((__float_as_uint(f2.x) & 0x7F800000u) == 0x7F800000u) f2.x = 0.0f;
    if ((__float_as_uint(f2.y) & 0x7F800000u) == 0x7F800000u) f2.y = 0.0f;
    float amax = fmaxf(fabsf(f2.x), fabsf(f2.y));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t sb = oa_sm120_f32_to_ue4m3(amax / (6.0f * gs));
    float sc = oa_sm120_ue4m3_to_f32(sb) * gs, inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t e2 = oa_sm120_cvt_f32x2_e2m1x2(f2.x * inv, f2.y * inv);
    uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 1) << 8);
    uint32_t e8 = e4 | (__shfl_down_sync(0xFFFFFFFFu, e4, 2) << 16);
    if ((lane & 3) == 0) l_out_nvfp4.data[grp * 8 + (lane >> 2)] = e8;
    uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sb, 0), s1 = __shfl_sync(0xFFFFFFFFu, sb, 8);
    uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sb, 16), s3 = __shfl_sync(0xFFFFFFFFu, sb, 24);
    if (lane == 0) l_out_scales.data[grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_mxfp8_quantize_act_32": r"""extern "C" __global__ OA_LB(128, 8) void q4_mxfp8_quantize_act_32(int64_t coax_items, int64_t l_n_tokens, int64_t l_cols, coax_v_f32 l_x_f32, coax_v_u32 l_out_mxfp8, coax_v_u32 l_out_scales) {
#if OA_SM120A_ENABLED
  int64_t cta = (int64_t)blockIdx.x;
  if (cta >= coax_items || l_n_tokens <= 0 || l_cols <= 0 || (l_cols & 127) != 0) return;
  oa_sm120_pdl_wait();
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t tot_grp = l_n_tokens * (l_cols >> 7), grp = cta * 4 + warp;
  if (grp < tot_grp) {
    float4 fv = __ldg(reinterpret_cast<const float4 *>(&l_x_f32.data[grp * 128 + lane * 4]));
    if ((__float_as_uint(fv.x) & 0x7F800000u) == 0x7F800000u) fv.x = 0.0f;
    if ((__float_as_uint(fv.y) & 0x7F800000u) == 0x7F800000u) fv.y = 0.0f;
    if ((__float_as_uint(fv.z) & 0x7F800000u) == 0x7F800000u) fv.z = 0.0f;
    if ((__float_as_uint(fv.w) & 0x7F800000u) == 0x7F800000u) fv.w = 0.0f;
    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t sb = oa_sm120_f32_to_ue8m0_b32(amax);
    float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t e4 = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(fv.x * inv, fv.y * inv) | ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(fv.z * inv, fv.w * inv) << 16);
    l_out_mxfp8.data[grp * 32 + lane] = e4;
    uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sb, 0), s1 = __shfl_sync(0xFFFFFFFFu, sb, 8);
    uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sb, 16), s3 = __shfl_sync(0xFFFFFFFFu, sb, 24);
    if (lane == 0) l_out_scales.data[grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_gemm_64": r"""extern "C" __global__ OA_LB(128, 2) void q4_sm120_nvfp4_gemm_64(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_eff_scale, int64_t l_add_out, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 64;
  int64_t n_k64 = l_cols >> 6;
  int64_t qwords = l_cols >> 3;
  int u4_row = (int)(qwords >> 2);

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
      sm_w[st][idx] = (gr < l_rows) ? l_w_nvfp4.data[oa_swz64b_u32_off(gr, (int)(k64 * 8 + w8), u4_row, w_swz64)] : 0u;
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
  int w_swz64 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int64_t rtiles = (l_rows + 63) >> 6;
  int64_t r0 = (item % rtiles) * 64;
  int64_t t0 = (item / rtiles) * 16;
  int64_t n_k64 = l_cols >> 6;
  int64_t qwords = l_cols >> 3;
  int u4_row = (int)(qwords >> 2);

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
    int c0_u32 = (int)(k64 * 8 + lt);
    uint32_t a0 = (gr0 < l_rows) ? l_w_nvfp4.data[oa_swz64b_u32_off(gr0, c0_u32, u4_row, w_swz64)] : 0u;
    uint32_t a1 = (gr1 < l_rows) ? l_w_nvfp4.data[oa_swz64b_u32_off(gr1, c0_u32, u4_row, w_swz64)] : 0u;
    uint32_t a2 = (gr0 < l_rows) ? l_w_nvfp4.data[oa_swz64b_u32_off(gr0, c0_u32 + 4, u4_row, w_swz64)] : 0u;
    uint32_t a3 = (gr1 < l_rows) ? l_w_nvfp4.data[oa_swz64b_u32_off(gr1, c0_u32 + 4, u4_row, w_swz64)] : 0u;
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

"q4_sm120_nvfp4_gemv_small": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm120_nvfp4_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_eff_scale, int64_t l_add_out, coax_v_u32 l_w_nvfp4, coax_v_u32 l_w_scales, coax_v_f32 l_x_f32, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 63) != 0) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, base_l = lane & ~3;
  int u4_row = (int)(l_cols >> 5), n_k64 = (int)(l_cols >> 6), n_blk32 = (int)(l_cols >> 5);
  const int split_k4 = (l_rows <= 16384 && l_cols >= 512) ? 1 : 0;
  int64_t r0 = split_k4 ? (item * 16) : (item * 64 + warp * 16);
  int64_t rl = r0 + g, rh = rl + 8;
  bool ok_l = (rl < l_rows), ok_h = (rh < l_rows);
  const uint32_t *sc_l = l_w_scales.data + (ok_l ? rl : 0) * n_k64;
  const uint32_t *sc_h = l_w_scales.data + (ok_h ? rh : 0) * n_k64;
  int k_start = split_k4 ? warp : 0, k_step = split_k4 ? 4 : 1;
  __shared__ float sm_red[4][32][4];

  oa_sm120_pdl_wait();
  for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
    int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
    bool ok_x = (g < nt);
    const float *xp_g = l_x_f32.data + (t0 + (ok_x ? g : 0)) * l_cols;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int blk32 = k_start; blk32 < n_blk32; blk32 += k_step * 4) {
      uint32_t sw_l[4], sw_h[4], ul[4], uh[4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int cb = blk32 + p * k_step, u32_col = cb * 4 + lt;
        sw_l[p] = (cb < n_blk32 && ok_l) ? __ldg(&sc_l[cb >> 1]) : 0u;
        sw_h[p] = (cb < n_blk32 && ok_h) ? __ldg(&sc_h[cb >> 1]) : 0u;
        ul[p] = (cb < n_blk32 && ok_l) ? __ldg(&l_w_nvfp4.data[oa_swz64b_u32_off(rl, u32_col, u4_row, w_swz64)]) : 0u;
        uh[p] = (cb < n_blk32 && ok_h) ? __ldg(&l_w_nvfp4.data[oa_swz64b_u32_off(rh, u32_col, u4_row, w_swz64)]) : 0u;
      }
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int cb = blk32 + p * k_step;
        if (cb < n_blk32) {
          int sh0 = (cb & 1) * 16;
          uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u, a0, a2, a1, a3;
          if (ok_x) {
            int c0_col = cb * 32 + lt * 2;
            float2 f0 = oa_sm120_ldg_f2(xp_g + c0_col), f1 = oa_sm120_ldg_f2(xp_g + c0_col + 8);
            float2 f2 = oa_sm120_ldg_f2(xp_g + c0_col + 16), f3 = oa_sm120_ldg_f2(xp_g + c0_col + 24);
            b0a = oa_sm120_pack_bf16x2(f0.x, f0.y); b1a = oa_sm120_pack_bf16x2(f1.x, f1.y);
            b0b = oa_sm120_pack_bf16x2(f2.x, f2.y); b1b = oa_sm120_pack_bf16x2(f3.x, f3.y);
          }
          oa_sm120_nvfp4_u32_to_a16(ul[p], oa_sm120_ue4m3_to_f32((sw_l[p] >> sh0) & 255u), base_l, lt, 0, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(uh[p], oa_sm120_ue4m3_to_f32((sw_h[p] >> sh0) & 255u), base_l, lt, 0, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
          oa_sm120_nvfp4_u32_to_a16(ul[p], oa_sm120_ue4m3_to_f32((sw_l[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(uh[p], oa_sm120_ue4m3_to_f32((sw_h[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
        }
      }
    }
    if (split_k4) {
      sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1; sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
      __syncthreads();
      if (warp == 0) {
        c0 = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0];
        c1 = ((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1];
        c2 = ((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2];
        c3 = ((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3];
        int tk0 = lt * 2, tk1 = tk0 + 1;
        if (rl < l_rows) {
          if (tk0 < nt) { float v = c0 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
          if (tk1 < nt) { float v = c1 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
        }
        if (rh < l_rows) {
          if (tk0 < nt) { float v = c2 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
          if (tk1 < nt) { float v = c3 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
        }
      }
      if (t0 + 8 < l_n_tokens) __syncthreads();
    } else {
      int tk0 = lt * 2, tk1 = tk0 + 1;
      if (rl < l_rows) {
        if (tk0 < nt) { float v = c0 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rl] += v; else l_out.data[(t0 + tk0) * l_rows + rl] = v; }
        if (tk1 < nt) { float v = c1 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rl] += v; else l_out.data[(t0 + tk1) * l_rows + rl] = v; }
      }
      if (rh < l_rows) {
        if (tk0 < nt) { float v = c2 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk0) * l_rows + rh] += v; else l_out.data[(t0 + tk0) * l_rows + rh] = v; }
        if (tk1 < nt) { float v = c3 * l_eff_scale; if (l_add_out) l_out.data[(t0 + tk1) * l_rows + rh] += v; else l_out.data[(t0 + tk1) * l_rows + rh] = v; }
      }
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_mxfp8_gemm_32": r"""extern "C" __global__ OA_LB(256, 3) void q4_sm120_mxfp8_gemm_32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_mxfp8, coax_v_u32 l_w_scales, coax_v_u32 l_x_mxfp8, coax_v_u32 l_x_scales, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0, m128 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  if (l_n_tokens < 0) { l_n_tokens = -l_n_tokens; m128 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int64_t rtiles = (l_rows + 127) >> 7;
  int64_t r0 = (item % rtiles) * 128;
  int64_t t0 = (item / rtiles) * (m128 ? 64 : 32);
  int64_t n_k128 = l_cols >> 7, qwords = l_cols >> 2, qwords4 = qwords >> 2;
  int u4_row = (int)qwords4;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
  int wm = 0, wn = warp;
  int n_tiles8 = m128 ? 8 : 4, ws_cnt = 128;

  __shared__ __align__(16) uint32_t sm_x[64 * 36];
  __shared__ uint32_t sm_xs[64];
  __shared__ uint32_t sm_ws[128];

  float acc[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

  int64_t gr0 = r0 + wn * 16 + g, gr1 = gr0 + 8;
  int l_grs = wn * 16 + g + ((lt & 1) << 3);
  const uint4 *x4 = reinterpret_cast<const uint4 *>(l_x_mxfp8.data);
  uint4 *sm_x4 = reinterpret_cast<uint4 *>(sm_x);

  oa_sm120_pdl_wait();
  for (int64_t k128 = 0; k128 < n_k128; k128++) {
    if (m128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int u4_i = tid + i * 256, tk_l = u4_i >> 3, w4_c = u4_i & 7;
        int64_t gt = t0 + tk_l;
        sm_x4[tk_l * 9 + w4_c] = (gt < l_n_tokens) ? __ldg(&x4[gt * qwords4 + k128 * 8 + w4_c]) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 64) {
        int64_t gts = t0 + tid;
        sm_xs[tid] = (gts < l_n_tokens) ? __ldg(&l_x_scales.data[gts * n_k128 + k128]) : 0u;
      }
    } else {
      int u4_i = tid, tk_l = u4_i >> 3, w4_c = u4_i & 7;
      int64_t gt = t0 + tk_l;
      sm_x4[tk_l * 9 + w4_c] = (gt < l_n_tokens) ? __ldg(&x4[gt * qwords4 + k128 * 8 + w4_c]) : make_uint4(0u, 0u, 0u, 0u);
      if (tid < 32) {
        int64_t gts = t0 + tid;
        sm_xs[tid] = (gts < l_n_tokens) ? __ldg(&l_x_scales.data[gts * n_k128 + k128]) : 0u;
      }
    }
    if (tid < ws_cnt) {
      int64_t grw = r0 + tid;
      sm_ws[tid] = (grw < l_rows) ? __ldg(&l_w_scales.data[grw * n_k128 + k128]) : 0u;
    }
    __syncthreads();
    uint32_t sfa = sm_ws[l_grs];

    uint32_t pa0, pa1, pa2, pa3;
    oa_load_a_m16k32_swz64(l_w_mxfp8.data, gr0, gr1, l_rows, (int)(k128 * 8), u4_row, w_swz64, lt, pa0, pa1, pa2, pa3);
    auto step_k32 = [&](int s_id) {
      uint32_t a0 = pa0, a1 = pa1, a2 = pa2, a3 = pa3;
      if (s_id < 3) {
        oa_load_a_m16k32_swz64(l_w_mxfp8.data, gr0, gr1, l_rows, (int)(k128 * 8) + (s_id + 1) * 2, u4_row, w_swz64, lt, pa0, pa1, pa2, pa3);
      }
      int xl = s_id * 8;
      #pragma unroll
      for (int n = 0; n < 8; n++) {
        if (n < n_tiles8) {
          int cb = wm * 64 + n * 8;
          uint32_t b0  = sm_x[(cb + g) * 36 + xl + lt];
          uint32_t b1  = sm_x[(cb + g) * 36 + xl + 4 + lt];
          uint32_t sfb = sm_xs[cb + g];
          if (s_id == 0) oa_sm120_mma_mxfp8_m16n8k32<0>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
          else if (s_id == 1) oa_sm120_mma_mxfp8_m16n8k32<1>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
          else if (s_id == 2) oa_sm120_mma_mxfp8_m16n8k32<2>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
          else oa_sm120_mma_mxfp8_m16n8k32<3>(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      }
    };
    step_k32(0); step_k32(1); step_k32(2); step_k32(3);
    __syncthreads();
  }

  #pragma unroll
  for (int n = 0; n < 8; n++) {
    if (n < n_tiles8) {
      int64_t gt0 = t0 + wm * 64 + n * 8 + lt * 2, gt1 = gt0 + 1;
      if (gr0 < l_rows && gt0 < l_n_tokens) { float v = acc[n][0] * l_scale_out; if (l_add_out) l_out.data[gt0 * l_rows + gr0] += v; else l_out.data[gt0 * l_rows + gr0] = v; }
      if (gr0 < l_rows && gt1 < l_n_tokens) { float v = acc[n][1] * l_scale_out; if (l_add_out) l_out.data[gt1 * l_rows + gr0] += v; else l_out.data[gt1 * l_rows + gr0] = v; }
      if (gr1 < l_rows && gt0 < l_n_tokens) { float v = acc[n][2] * l_scale_out; if (l_add_out) l_out.data[gt0 * l_rows + gr1] += v; else l_out.data[gt0 * l_rows + gr1] = v; }
      if (gr1 < l_rows && gt1 < l_n_tokens) { float v = acc[n][3] * l_scale_out; if (l_add_out) l_out.data[gt1 * l_rows + gr1] += v; else l_out.data[gt1 * l_rows + gr1] = v; }
    }
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_mxfp8_gemv_small": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm120_mxfp8_gemv_small(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, float l_scale_out, int64_t l_add_out, coax_v_u32 l_w_mxfp8, coax_v_u32 l_w_scales, coax_v_f32 l_x_f32, coax_v_f32 l_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_cols < 0) { l_cols = -l_cols; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 127) != 0) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, base_l = lane & ~3;
  int qwords = (int)(l_cols >> 2), u4_row = qwords >> 2, n_k128 = (int)(l_cols >> 7), n_blk32 = (int)(l_cols >> 5);
  const int split_k4 = (l_rows <= 16384) ? 1 : 0;
  const int half_m   = (l_rows <= 4096) ? 1 : 0;
  int64_t r0 = split_k4 ? (half_m ? (item * 8) : (item * 16)) : (item * 64 + warp * 16);
  int64_t rl = r0 + g, rh = half_m ? l_rows : (rl + 8);
  const uint2    *w2_all = reinterpret_cast<const uint2 *>(l_w_mxfp8.data);
  bool ok_l = (rl < l_rows), ok_h = (rh < l_rows);
  const uint32_t *sc_l = l_w_scales.data + (ok_l ? rl : 0) * n_k128;
  const uint32_t *sc_h = l_w_scales.data + (ok_h ? rh : 0) * n_k128;
  int k_start = split_k4 ? warp : 0, k_step = split_k4 ? 4 : 1;
  __shared__ float sm_red[4][32][4];

  oa_sm120_pdl_wait();
  if (l_n_tokens == 1 && l_rows > 16384 && w_swz64 && l_cols == 2048) {
    __shared__ float sm_x[2048];
    const float4 *x4_in = reinterpret_cast<const float4 *>(l_x_f32.data);
    float4 *sm_x4 = reinterpret_cast<float4 *>(sm_x);
    #pragma unroll
    for (int i = tid; i < 512; i += 128) sm_x4[i] = __ldg(&x4_in[i]);
    __syncthreads();
    const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_w_mxfp8.data);
    int ctiles = u4_row >> 2, row_off = lane >> 2, c4 = lane & 3;
    auto dot16_sm = [&](uint4 wv, int u4_c) -> float {
      const float4 *x4 = reinterpret_cast<const float4 *>(sm_x + u4_c * 16);
      auto d4 = [](uint32_t wb, float4 xv) -> float {
        uint32_t h0 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wb & 0xFFFFu));
        uint32_t h1 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wb >> 16));
        return __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu)), xv.x,
               __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 >> 16)),     xv.y,
               __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), xv.z,
                         oa_sm120_f16_to_f32((uint16_t)(h1 >> 16))    * xv.w)));
      };
      return (d4(wv.x, x4[0]) + d4(wv.y, x4[1])) + (d4(wv.z, x4[2]) + d4(wv.w, x4[3]));
    };
    for (int64_t r0 = item * 64 + warp * 8; r0 < item * 64 + 64 && r0 < l_rows; r0 += 32) {
      int64_t r = r0 + row_off;
      int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
      const uint4 *rt_base = w4_all + ((r0 >> 6) * ctiles) * 256;
      bool ok_r = (r < l_rows);
      const uint32_t *sr = l_w_scales.data + (ok_r ? r : 0) * n_k128;
      int sh0 = (log_c4 >> 1) * 8, sh1 = (2 + (log_c4 >> 1)) * 8;
      float acc = 0.0f;
      if (ok_r) {
        #pragma unroll 2
        for (int kb = 0; kb < 16; kb++) {
          uint32_t sw = __ldg(&sr[kb]);
          uint4 w0 = __ldg(&rt_base[(kb * 2 + 0) * 256 + rl * 4 + c4]);
          uint4 w1 = __ldg(&rt_base[(kb * 2 + 1) * 256 + rl * 4 + c4]);
          int uc0 = (kb * 2 + 0) * 4 + log_c4, uc1 = (kb * 2 + 1) * 4 + log_c4;
          acc = __fmaf_rn(dot16_sm(w0, uc0), oa_sm120_ue8m0_to_f32((sw >> sh0) & 255u), acc);
          acc = __fmaf_rn(dot16_sm(w1, uc1), oa_sm120_ue8m0_to_f32((sw >> sh1) & 255u), acc);
        }
      }
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      if (c4 == 0 && ok_r) {
        float v = acc * l_scale_out;
        if (l_add_out) l_out.data[r] += v; else l_out.data[r] = v;
      }
    }
    oa_sm120_pdl_launch_dependents();
    return;
  }
  for (int64_t t0 = 0; t0 < l_n_tokens; t0 += 8) {
    int nt = (l_n_tokens - t0 > 8) ? 8 : (int)(l_n_tokens - t0);
    bool ok_x = (g < nt);
    const float *xp_g = l_x_f32.data + (t0 + (ok_x ? g : 0)) * l_cols;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int blk32 = k_start; blk32 < n_blk32; blk32 += k_step * 2) {
      int b1 = blk32 + k_step, sh0 = (blk32 & 3) * 8, sh1_b = (b1 & 3) * 8;
      float sl0 = ok_l ? oa_sm120_ue8m0_to_f32((__ldg(&sc_l[blk32 >> 2]) >> sh0) & 255u) : 0.0f;
      float sh0_v = ok_h ? oa_sm120_ue8m0_to_f32((__ldg(&sc_h[blk32 >> 2]) >> sh0) & 255u) : 0.0f;
      uint2 ul0 = ok_l ? __ldg(&w2_all[oa_swz64b_u2_off(rl, blk32 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
      uint2 uh0 = ok_h ? __ldg(&w2_all[oa_swz64b_u2_off(rh, blk32 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
      float sl1 = (b1 < n_blk32 && ok_l) ? oa_sm120_ue8m0_to_f32((__ldg(&sc_l[b1 >> 2]) >> sh1_b) & 255u) : 0.0f;
      float sh1_v = (b1 < n_blk32 && ok_h) ? oa_sm120_ue8m0_to_f32((__ldg(&sc_h[b1 >> 2]) >> sh1_b) & 255u) : 0.0f;
      uint2 ul1 = (b1 < n_blk32 && ok_l) ? __ldg(&w2_all[oa_swz64b_u2_off(rl, b1 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
      uint2 uh1 = (b1 < n_blk32 && ok_h) ? __ldg(&w2_all[oa_swz64b_u2_off(rh, b1 * 4 + lt, u4_row, w_swz64)]) : make_uint2(0u, 0u);
      #pragma unroll
      for (int p = 0; p < 2; p++) {
        int cb = (p == 0) ? blk32 : b1;
        if (cb < n_blk32) {
          uint2 ul = (p == 0) ? ul0 : ul1, uh = (p == 0) ? uh0 : uh1;
          float sl = (p == 0) ? sl0 : sl1, sh = (p == 0) ? sh0_v : sh1_v;
          uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u, a0, a2, a1, a3;
          if (ok_x) {
            int c0_col = cb * 32 + lt * 2;
            float2 f0 = oa_sm120_ldg_f2(xp_g + c0_col), f1 = oa_sm120_ldg_f2(xp_g + c0_col + 8);
            float2 f2 = oa_sm120_ldg_f2(xp_g + c0_col + 16), f3 = oa_sm120_ldg_f2(xp_g + c0_col + 24);
            b0a = oa_sm120_pack_bf16x2(f0.x, f0.y); b1a = oa_sm120_pack_bf16x2(f1.x, f1.y);
            b0b = oa_sm120_pack_bf16x2(f2.x, f2.y); b1b = oa_sm120_pack_bf16x2(f3.x, f3.y);
          }
          oa_sm120_mxfp8_u2_to_a16(ul, sl, base_l, lt, 0, a0, a2); oa_sm120_mxfp8_u2_to_a16(uh, sh, base_l, lt, 0, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
          oa_sm120_mxfp8_u2_to_a16(ul, sl, base_l, lt, 1, a0, a2); oa_sm120_mxfp8_u2_to_a16(uh, sh, base_l, lt, 1, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
        }
      }
    }
    if (split_k4) {
      sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1; sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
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

"q4_sm120_nvfp4_moe_gu": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm120_nvfp4_moe_gu(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, float l_g_eff_scale, float l_u_eff_scale, coax_v_u32 l_gate_nvfp4, coax_v_u32 l_gate_scales, coax_v_u32 l_up_nvfp4, coax_v_u32 l_up_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_nvfp4, coax_v_u32 l_x_scales, coax_v_f32 l_swiglu_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int persist = (coax_items < 0) ? 1 : 0;
  int64_t max_items = persist ? -coax_items : coax_items;
  if (l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 63) != 0) return;
  oa_sm120_pdl_wait();
  int64_t rtiles = (l_n_ff_exp + 63) >> 6;
  int64_t total_tiles = (int64_t)l_n_active_in.data[1] * rtiles;
  if (total_tiles > max_items) total_tiles = max_items;

  int64_t n_k64 = l_n_embd >> 6;
  int64_t qwords = l_n_embd >> 3;
  int u4_row = (int)(qwords >> 2);
  int64_t exp_rows_g = l_merged_gu ? (2 * l_n_ff_exp) : l_n_ff_exp;
  const uint32_t *u_nv = l_merged_gu ? l_gate_nvfp4.data : l_up_nvfp4.data;
  const uint32_t *u_sc = l_merged_gu ? l_gate_scales.data : l_up_scales.data;

  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) uint32_t sm_x[32 * 12];
  __shared__ uint32_t sm_xs[32];
  __shared__ uint32_t sm_ti[32];
  __shared__ uint32_t sm_gs[64];
  __shared__ uint32_t sm_us[64];
  __shared__ int64_t sh_item;

  for (int iter = 0;; iter++) {
    int64_t item;
    if (persist) {
      if (tid == 0) sh_item = (int64_t)atomicAdd((unsigned int *)&l_n_active_in.data[2], 1u);
      __syncthreads();
      item = sh_item;
    } else {
      if (iter > 0) break;
      item = (int64_t)blockIdx.x;
    }
    if (item >= total_tiles) break;

    int64_t act_idx = item / rtiles;
    int64_t r0 = (item % rtiles) * 64;
    uint32_t pack = l_mma_tiles.data[act_idx];
    int64_t exp_id = (int64_t)(pack >> 23);
    int64_t off    = (int64_t)((pack >> 6) & 131071u);
    int64_t ce_raw = (int64_t)(pack & 63u);
    int64_t ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);
    int64_t g_base = exp_id * exp_rows_g;
    int64_t u_base = l_merged_gu ? (exp_id * exp_rows_g + l_n_ff_exp) : (exp_id * l_n_ff_exp);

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
    int l_grs = warp * 16 + g + ((lt & 1) << 3);

    for (int64_t k64 = 0; k64 < n_k64; k64++) {
      if (tid < 64) {
        int tk_l = tid >> 1, w4_c = tid & 1;
        *reinterpret_cast<uint4 *>(&sm_x[tk_l * 12 + w4_c * 4]) = (tk_l < (int)ce) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_nvfp4.data[(int64_t)sm_ti[tk_l] * qwords + k64 * 8 + w4_c * 4])) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 32) {
        sm_xs[tid] = (tid < (int)ce) ? __ldg(&l_x_scales.data[(int64_t)sm_ti[tid] * n_k64 + k64]) : 0u;
      }
      if (tid < 64) {
        int64_t grw = r0 + tid;
        sm_gs[tid] = (grw < l_n_ff_exp) ? __ldg(&l_gate_scales.data[(g_base + grw) * n_k64 + k64]) : 0u;
      } else {
        int64_t grw = r0 + (tid - 64);
        sm_us[tid - 64] = (grw < l_n_ff_exp) ? __ldg(&u_sc[(u_base + grw) * n_k64 + k64]) : 0u;
      }
      uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
      oa_load_a_m16k32_swz64(l_gate_nvfp4.data, g_base + gr0, g_base + gr1, g_base + l_n_ff_exp, (int)(k64 * 2), u4_row, w_swz64, lt, ga0, ga1, ga2, ga3);
      oa_load_a_m16k32_swz64(u_nv, u_base + gr0, u_base + gr1, u_base + l_n_ff_exp, (int)(k64 * 2), u4_row, w_swz64, lt, ua0, ua1, ua2, ua3);
      __syncthreads();
      uint32_t sfg = sm_gs[l_grs];
      uint32_t sfu = sm_us[l_grs];

      #pragma unroll
      for (int n = 0; n < 4; n++) {
        if (n * 8 < (int)ce) {
          int cb = n * 8;
          uint32_t b0  = sm_x[(cb + g) * 12 + lt];
          uint32_t b1  = sm_x[(cb + g) * 12 + 4 + lt];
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
    if (persist) __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_dn": r"""extern "C" __global__ OA_LB(128, 6) void q4_sm120_nvfp4_moe_dn(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, float l_d_eff_scale, coax_v_u32 l_down_nvfp4, coax_v_u32 l_down_scales, coax_v_u32 l_mma_tiles, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_nvfp4, coax_v_u32 l_h_scales, coax_v_f32 l_moe_slot_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int persist = (coax_items < 0) ? 1 : 0;
  int64_t max_items = persist ? -coax_items : coax_items;
  if (l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 63) != 0) return;
  oa_sm120_pdl_wait();
  int64_t rtiles = (l_n_embd + 63) >> 6;
  int64_t total_tiles = (int64_t)l_n_active_in.data[1] * rtiles;
  if (total_tiles > max_items) total_tiles = max_items;

  int64_t n_k64 = l_n_ff_exp >> 6;
  int64_t qwords = l_n_ff_exp >> 3;
  int u4_row = (int)(qwords >> 2);

  int tid = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) uint32_t sm_h[32 * 12];
  __shared__ uint32_t sm_hs[32];
  __shared__ uint32_t sm_dst[32];
  __shared__ uint32_t sm_ds[64];
  __shared__ int64_t sh_item;

  for (int iter = 0;; iter++) {
    int64_t item;
    if (persist) {
      if (tid == 0) sh_item = (int64_t)atomicAdd((unsigned int *)&l_n_active_in.data[3], 1u);
      __syncthreads();
      item = sh_item;
    } else {
      if (iter > 0) break;
      item = (int64_t)blockIdx.x;
    }
    if (item >= total_tiles) break;

    int64_t act_idx = item / rtiles;
    int64_t r0 = (item % rtiles) * 64;
    uint32_t pack = l_mma_tiles.data[act_idx];
    int64_t exp_id = (int64_t)(pack >> 23);
    int64_t off    = (int64_t)((pack >> 6) & 131071u);
    int64_t ce_raw = (int64_t)(pack & 63u);
    int64_t ce     = (ce_raw <= 1) ? 1 : ((ce_raw <= 32) ? ce_raw : 32);
    int64_t d_base = exp_id * l_n_embd;

    if (tid < 32) sm_dst[tid] = (tid < (int)ce) ? l_scatter_slot.data[off + tid] : 0u;
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    int64_t gr0 = r0 + warp * 16 + g;
    int64_t gr1 = gr0 + 8;
    int l_grs = warp * 16 + g + ((lt & 1) << 3);

    for (int64_t k64 = 0; k64 < n_k64; k64++) {
      if (tid < 64) {
        int tk_l = tid >> 1, w4_c = tid & 1;
        *reinterpret_cast<uint4 *>(&sm_h[tk_l * 12 + w4_c * 4]) = (tk_l < (int)ce) ? __ldg(reinterpret_cast<const uint4 *>(&l_h_nvfp4.data[(off + tk_l) * qwords + k64 * 8 + w4_c * 4])) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 32) {
        sm_hs[tid] = (tid < (int)ce) ? __ldg(&l_h_scales.data[(off + tid) * n_k64 + k64]) : 0u;
      }
      if (tid < 64) {
        int64_t grw = r0 + tid;
        sm_ds[tid] = (grw < l_n_embd) ? __ldg(&l_down_scales.data[(d_base + grw) * n_k64 + k64]) : 0u;
      }
      uint32_t a0, a1, a2, a3;
      oa_load_a_m16k32_swz64(l_down_nvfp4.data, d_base + gr0, d_base + gr1, d_base + l_n_embd, (int)(k64 * 2), u4_row, w_swz64, lt, a0, a1, a2, a3);
      __syncthreads();
      uint32_t sfa = sm_ds[l_grs];

      #pragma unroll
      for (int n = 0; n < 4; n++) {
        if (n * 8 < (int)ce) {
          int cb = n * 8;
          uint32_t b0  = sm_h[(cb + g) * 12 + lt];
          uint32_t b1  = sm_h[(cb + g) * 12 + 4 + lt];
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
    if (persist) __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_sm120_nvfp4_moe_gu_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm120_nvfp4_moe_gu_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, float l_g_scale, float l_u_scale, coax_v_u32 l_gate_nvfp4, coax_v_u32 l_gate_scales, coax_v_u32 l_up_nvfp4, coax_v_u32 l_up_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_f32 l_x_f32, coax_v_f32 l_swiglu_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_embd & 63) != 0) return;
  int rtiles = (int)((l_n_ff_exp + 15) >> 4), act_idx = (int)(item / rtiles);
  oa_sm120_pdl_wait();
  if (act_idx >= l_n_active_in.data[0]) return;
  int r_cta = (int)(item % rtiles) * 16;
  if (r_cta >= (int)l_n_ff_exp) return;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, base_l = lane & ~3;
  uint32_t pack = l_active_exp.data[act_idx];
  int exp_id = (int)(pack >> 20), off = (int)((pack >> 6) & 16383u), ce = (int)(pack & 63u);
  if (ce < 1) ce = 1;

  int qwords = (int)(l_n_embd >> 3), u4_row = qwords >> 2, n_k64 = (int)(l_n_embd >> 6), n_blk32 = (int)(l_n_embd >> 5);
  int rl = r_cta + g, rh = rl + 8;
  int64_t exp_rows_g = l_merged_gu ? (2 * l_n_ff_exp) : l_n_ff_exp;
  int64_t g_base = (int64_t)exp_id * exp_rows_g, u_base = l_merged_gu ? (g_base + l_n_ff_exp) : ((int64_t)exp_id * l_n_ff_exp);
  const uint32_t *u_nv_ptr = l_merged_gu ? l_gate_nvfp4.data : l_up_nvfp4.data;
  const uint32_t *u_sc_ptr = l_merged_gu ? l_gate_scales.data : l_up_scales.data;
  bool ok_l = (rl < (int)l_n_ff_exp), ok_h = (rh < (int)l_n_ff_exp);
  const uint32_t *gsc_l = l_gate_scales.data + (g_base + (ok_l ? rl : 0)) * n_k64;
  const uint32_t *gsc_h = l_gate_scales.data + (g_base + (ok_h ? rh : 0)) * n_k64;
  const uint32_t *usc_l = u_sc_ptr + (u_base + (ok_l ? rl : 0)) * n_k64;
  const uint32_t *usc_h = u_sc_ptr + (u_base + (ok_h ? rh : 0)) * n_k64;
  __shared__ uint32_t sm_x[8][512];
  __shared__ float sm_red[8][32][8];

  for (int t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (ce - t0);
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f, cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    for (int c_b32 = 0; c_b32 < n_blk32; c_b32 += 32) {
      int sub_b32 = (n_blk32 - c_b32 > 32) ? 32 : (n_blk32 - c_b32), pairs = sub_b32 * 16;
      for (int idx = tid; idx < 8 * pairs; idx += 256) {
        int tk = idx / pairs, pr = idx % pairs;
        if (tk < nt) {
          float2 f = oa_sm120_ldg_f2(l_x_f32.data + (int64_t)l_gather_tok.data[off + t0 + tk] * l_n_embd + c_b32 * 32 + pr * 2);
          sm_x[tk][pr] = oa_sm120_pack_bf16x2(f.x, f.y);
        } else sm_x[tk][pr] = 0u;
      }
      __syncthreads();
      uint32_t gsw_l[4], gsw_h[4], usw_l[4], usw_h[4], gul[4], guh[4], uul[4], uuh[4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int lb = warp + p * 8, blk32 = c_b32 + lb, u32_col = blk32 * 4 + lt;
        gsw_l[p] = (lb < sub_b32 && ok_l) ? __ldg(&gsc_l[blk32 >> 1]) : 0u;
        gsw_h[p] = (lb < sub_b32 && ok_h) ? __ldg(&gsc_h[blk32 >> 1]) : 0u;
        usw_l[p] = (lb < sub_b32 && ok_l) ? __ldg(&usc_l[blk32 >> 1]) : 0u;
        usw_h[p] = (lb < sub_b32 && ok_h) ? __ldg(&usc_h[blk32 >> 1]) : 0u;
        gul[p] = (lb < sub_b32 && ok_l) ? __ldg(&l_gate_nvfp4.data[oa_swz64b_u32_off(g_base + rl, u32_col, u4_row, w_swz64)]) : 0u;
        guh[p] = (lb < sub_b32 && ok_h) ? __ldg(&l_gate_nvfp4.data[oa_swz64b_u32_off(g_base + rh, u32_col, u4_row, w_swz64)]) : 0u;
        uul[p] = (lb < sub_b32 && ok_l) ? __ldg(&u_nv_ptr[oa_swz64b_u32_off(u_base + rl, u32_col, u4_row, w_swz64)]) : 0u;
        uuh[p] = (lb < sub_b32 && ok_h) ? __ldg(&u_nv_ptr[oa_swz64b_u32_off(u_base + rh, u32_col, u4_row, w_swz64)]) : 0u;
      }
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int lb = warp + p * 8;
        if (lb < sub_b32) {
          int blk32 = c_b32 + lb, sh0 = (blk32 & 1) * 16, xb = lb * 16;
          uint32_t b0a = sm_x[g][xb + lt], b1a = sm_x[g][xb + 4 + lt], b0b = sm_x[g][xb + 8 + lt], b1b = sm_x[g][xb + 12 + lt], a0, a2, a1, a3;
          oa_sm120_nvfp4_u32_to_a16(gul[p], oa_sm120_ue4m3_to_f32((gsw_l[p] >> sh0) & 255u), base_l, lt, 0, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(guh[p], oa_sm120_ue4m3_to_f32((gsw_h[p] >> sh0) & 255u), base_l, lt, 0, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0a, b1a);
          oa_sm120_nvfp4_u32_to_a16(uul[p], oa_sm120_ue4m3_to_f32((usw_l[p] >> sh0) & 255u), base_l, lt, 0, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(uuh[p], oa_sm120_ue4m3_to_f32((usw_h[p] >> sh0) & 255u), base_l, lt, 0, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0a, b1a);
          oa_sm120_nvfp4_u32_to_a16(gul[p], oa_sm120_ue4m3_to_f32((gsw_l[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(guh[p], oa_sm120_ue4m3_to_f32((gsw_h[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, b0b, b1b);
          oa_sm120_nvfp4_u32_to_a16(uul[p], oa_sm120_ue4m3_to_f32((usw_l[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
          oa_sm120_nvfp4_u32_to_a16(uuh[p], oa_sm120_ue4m3_to_f32((usw_h[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
          oa_sm120_mma_bf16_m16n8k16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, b0b, b1b);
        }
      }
      if (c_b32 + 32 < n_blk32) __syncthreads();
    }
    sm_red[warp][lane][0] = cg0; sm_red[warp][lane][1] = cg1; sm_red[warp][lane][2] = cg2; sm_red[warp][lane][3] = cg3;
    sm_red[warp][lane][4] = cu0; sm_red[warp][lane][5] = cu1; sm_red[warp][lane][6] = cu2; sm_red[warp][lane][7] = cu3;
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

"q4_sm120_nvfp4_moe_dn_small": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm120_nvfp4_moe_dn_small(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, float l_d_scale, coax_v_u32 l_down_nvfp4, coax_v_u32 l_down_scales, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_f32 l_h_f32, coax_v_f32 l_moe_slot_out) {
#if OA_SM120A_ENABLED
  int w_swz64 = 0;
  if (l_n_embd < 0) { l_n_embd = -l_n_embd; w_swz64 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_embd <= 0 || l_n_ff_exp <= 0 || (l_n_ff_exp & 63) != 0) return;
  int64_t rtiles = (l_n_embd + 63) >> 6, act_idx = item / rtiles;
  oa_sm120_pdl_wait();
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;
  int64_t r_cta = (item % rtiles) * 64;
  if (r_cta >= l_n_embd) return;

  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, r_warp = warp >> 1, k_warp = warp & 1, g = lane >> 2, lt = lane & 3, base_l = lane & ~3;
  uint32_t pack = l_active_exp.data[act_idx];
  int64_t exp_id = (int64_t)(pack >> 20), off = (int64_t)((pack >> 6) & 16383u), ce = (int64_t)(pack & 63u);
  if (ce < 1) ce = 1;

  int64_t qwords = l_n_ff_exp >> 3, n_k64 = l_n_ff_exp >> 6;
  int u4_row = (int)(qwords >> 2), n_blk32 = (int)(l_n_ff_exp >> 5);
  int64_t rl = r_cta + r_warp * 16 + g, rh = rl + 8, d_exp_base = exp_id * l_n_embd;
  bool ok_l = (rl < l_n_embd), ok_h = (rh < l_n_embd);
  const uint32_t *dsc_l = l_down_scales.data + (d_exp_base + (ok_l ? rl : 0)) * n_k64;
  const uint32_t *dsc_h = l_down_scales.data + (d_exp_base + (ok_h ? rh : 0)) * n_k64;
  __shared__ uint32_t sm_h[8][256];
  __shared__ float    sm_red[2][4][32][4];
  __shared__ int64_t  sm_dst[8];

  for (int64_t t0 = 0; t0 < ce; t0 += 8) {
    int nt = (ce - t0 > 8) ? 8 : (int)(ce - t0);
    if (tid < 8) sm_dst[tid] = (tid < nt) ? (int64_t)l_scatter_slot.data[off + t0 + tid] : 0;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int blk_t = 0; blk_t < n_blk32; blk_t += 16) {
      int sub_blks = (n_blk32 - blk_t > 16) ? 16 : (n_blk32 - blk_t), pairs = sub_blks * 16;
      for (int idx = tid; idx < 8 * pairs; idx += 256) {
        int tk = idx / pairs, pr = idx % pairs;
        if (tk < nt) {
          float2 f = oa_sm120_ldg_f2(l_h_f32.data + (off + t0 + tk) * l_n_ff_exp + blk_t * 32 + pr * 2);
          sm_h[tk][pr] = oa_sm120_pack_bf16x2(f.x, f.y);
        } else {
          sm_h[tk][pr] = 0u;
        }
      }
      __syncthreads();
      for (int lb = k_warp; lb < sub_blks; lb += 8) {
        uint32_t dsw_l[4], dsw_h[4], ul[4], uh[4];
        #pragma unroll
        for (int p = 0; p < 4; p++) {
          int cl = lb + p * 2, blk32 = blk_t + cl, u32_col = blk32 * 4 + lt;
          dsw_l[p] = (cl < sub_blks && ok_l) ? __ldg(&dsc_l[blk32 >> 1]) : 0u;
          dsw_h[p] = (cl < sub_blks && ok_h) ? __ldg(&dsc_h[blk32 >> 1]) : 0u;
          ul[p] = (cl < sub_blks && ok_l) ? __ldg(&l_down_nvfp4.data[oa_swz64b_u32_off(d_exp_base + rl, u32_col, u4_row, w_swz64)]) : 0u;
          uh[p] = (cl < sub_blks && ok_h) ? __ldg(&l_down_nvfp4.data[oa_swz64b_u32_off(d_exp_base + rh, u32_col, u4_row, w_swz64)]) : 0u;
        }
        #pragma unroll
        for (int p = 0; p < 4; p++) {
          int cl = lb + p * 2;
          if (cl < sub_blks) {
            int blk32 = blk_t + cl, sh0 = (blk32 & 1) * 16, hb = cl * 16;
            uint32_t b0a = sm_h[g][hb + lt], b1a = sm_h[g][hb + 4 + lt], b0b = sm_h[g][hb + 8 + lt], b1b = sm_h[g][hb + 12 + lt], a0, a2, a1, a3;
            oa_sm120_nvfp4_u32_to_a16(ul[p], oa_sm120_ue4m3_to_f32((dsw_l[p] >> sh0) & 255u), base_l, lt, 0, a0, a2);
            oa_sm120_nvfp4_u32_to_a16(uh[p], oa_sm120_ue4m3_to_f32((dsw_h[p] >> sh0) & 255u), base_l, lt, 0, a1, a3);
            oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
            oa_sm120_nvfp4_u32_to_a16(ul[p], oa_sm120_ue4m3_to_f32((dsw_l[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
            oa_sm120_nvfp4_u32_to_a16(uh[p], oa_sm120_ue4m3_to_f32((dsw_h[p] >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
            oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
          }
        }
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

"q4_sm120_fa4_qsa": r"""extern "C" __global__ OA_LB(256, 2) void q4_sm120_fa4_qsa(int64_t coax_items, int64_t l_n_tokens, int64_t l_past_len, int64_t l_dense, int64_t l_union_stride, int64_t l_kv_mode, int64_t l_head_dim, int64_t l_n_head_kv, int64_t l_gqa, int64_t l_has_gate, coax_v_f32 l_q_in, coax_v_f32 l_gate_in, coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u32 l_union_blocks, coax_v_s32 l_union_counts, coax_v_f32 l_attn_out) {
#if OA_SM120A_ENABLED || OA_SM90A_ENABLED
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_tokens <= 0 || l_n_head_kv <= 0 || l_gqa <= 0 || l_gqa > 8 || (l_head_dim != 256 && l_head_dim != 128)) return;
  int swz_hkv = (l_dense >= 2) ? 1 : 0;
  int is_dense = (l_dense == 1 || l_dense == 3) ? 1 : 0;
  int64_t n_qg_tot = coax_items / l_n_head_kv;
  int64_t qg  = (swz_hkv && n_qg_tot > 0) ? (item % n_qg_tot) : (item / l_n_head_kv);
  int64_t hkv = (swz_hkv && n_qg_tot > 0) ? (item / n_qg_tot) : (item % l_n_head_kv);
  int64_t q_step = 4;
  int64_t tok0 = qg * q_step;
  if (tok0 >= l_n_tokens) return;
  int64_t nq = (tok0 + q_step <= l_n_tokens) ? q_step : (l_n_tokens - tok0);
  int64_t n_head = l_n_head_kv * l_gqa;
  int64_t max_valid_cell = l_past_len + l_n_tokens;
  int64_t n_iter = is_dense ? (((l_past_len + tok0 + nq - 1) >> 2) + 1) : (int64_t)l_union_counts.data[qg];
  int64_t n_tiles = (n_iter + 3) >> 2;
  int64_t blks_per_hd = l_head_dim >> 5;
  int hd = (int)l_head_dim;
  int sm_hd = (hd == 256) ? 264 : 136;
  float scale = (hd == 256) ? 0.0625f : 0.0883883476f;
  const float LOG2E = 1.4426950408889634f;

  // 24.6 KB/CTA -> 2-3 CTAs/SM, ALL 8 warps active as MMA compute warps (4x compute warps/SM)!
  __shared__ __align__(16) uint16_t sm_k[16 * 264];
  __shared__ __align__(16) uint16_t sm_v[16 * 264];
  union {
    float    s[2][4][16 * 16];
    uint16_t p[2][16 * 16];
  } sm_sp;
  __shared__ __align__(16) decltype(sm_sp) sm_u;
  __shared__ int32_t  sm_cell[16];
  __shared__ uint32_t sm_mask[16];

  int tid   = (int)threadIdx.x;
  int w     = tid >> 5;        // All 8 warps (0..7) compute!
  int qpair = w >> 2;          // 0 = qrows 0..15, 1 = qrows 16..31
  int dw    = w & 3;           // 0..3 = 4 slices of d_per_w = hd/4 (64 cols/warp)
  int ln    = tid & 31;
  int g     = ln >> 2;
  int lt    = ln & 3;
  int d_per_w = hd >> 2;
  int total_qrows = (int)(nq * l_gqa);

  auto decode_kv_elem = [&](const uint16_t *cache, int64_t cell, int d) -> uint16_t {
    if (l_kv_mode == 0) return cache[(cell * l_n_head_kv + hkv) * hd + d];
    float val = 0.0f;
    if (l_kv_mode == 1) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 17;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      int8_t sb = (int8_t)((((uint32_t)cache[bu + 1 + (l >> 1)]) >> ((l & 1) * 8)) & 255u);
      val = dk * (float)sb;
    } else if (l_kv_mode == 2) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 9;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      int q4 = (int)((((uint32_t)cache[bu + 1 + (l >> 2)]) >> ((l & 3) * 4)) & 15u) - 8;
      val = dk * (float)q4;
    } else if (l_kv_mode == 3) {
      int blk = d >> 5, l = d & 31;
      int64_t bu = ((cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 17;
      float dk = oa_sm120_f16_to_f32(cache[bu]);
      uint32_t h2 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)((((uint32_t)cache[bu + 1 + (l >> 1)]) >> ((l & 1) * 8)) & 255u));
      val = dk * oa_sm120_f16_to_f32((uint16_t)(h2 & 0xFFFFu));
    } else {
      val = oa_sm120_bf16_to_f32(cache[(cell * l_n_head_kv + hkv) * hd + d]);
    }
    return oa_sm120_f32_to_f16(val);
  };

  auto stage_kv_tile = [&](int64_t tile_idx) {
    int64_t ui0 = tile_idx * 4;
    if (tid < 16) {
      int bi = tid >> 2, sub = tid & 3;
      int64_t ui = ui0 + bi;
      if (ui < n_iter) {
        uint32_t entry = is_dense ? (((uint32_t)ui << 4) | 15u) : l_union_blocks.data[qg * l_union_stride + ui];
        int64_t cell = ((int64_t)(entry >> 4)) * 4 + sub;
        sm_cell[tid] = (cell < max_valid_cell) ? (int32_t)cell : -1;
        sm_mask[tid] = entry & 15u;
      } else {
        sm_cell[tid] = -1;
        sm_mask[tid] = 0u;
      }
    }
    __syncthreads();
    if (l_kv_mode == 0 || l_kv_mode == 4) {
      int u4_hd = hd >> 3, tot_u4 = 16 * u4_hd;
      auto pk_bf16 = [&](uint32_t u) -> uint32_t {
        uint32_t out;
        float lo = __uint_as_float(u << 16), hi = __uint_as_float(u & 0xFFFF0000u);
        asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
        return out;
      };
      for (int u = tid; u < tot_u4; u += 256) {
        int c = (hd == 256) ? (u >> 5) : (u >> 4), du4 = (hd == 256) ? (u & 31) : (u & 15);
        int32_t cell = sm_cell[c];
        uint4 kv0 = make_uint4(0u, 0u, 0u, 0u), vv0 = make_uint4(0u, 0u, 0u, 0u);
        if (cell >= 0) {
          int64_t base_u4 = ((int64_t)cell * l_n_head_kv + hkv) * u4_hd + du4;
          uint4 kr = __ldg(reinterpret_cast<const uint4 *>(l_k_cache.data) + base_u4);
          uint4 vr = __ldg(reinterpret_cast<const uint4 *>(l_v_cache.data) + base_u4);
          if (l_kv_mode == 0) {
            kv0 = kr;
            vv0 = vr;
          } else {
            kv0 = make_uint4(pk_bf16(kr.x), pk_bf16(kr.y), pk_bf16(kr.z), pk_bf16(kr.w));
            vv0 = make_uint4(pk_bf16(vr.x), pk_bf16(vr.y), pk_bf16(vr.z), pk_bf16(vr.w));
          }
        }
        *reinterpret_cast<uint4 *>(&sm_k[c * sm_hd + du4 * 8]) = kv0;
        *reinterpret_cast<uint4 *>(&sm_v[c * sm_hd + du4 * 8]) = vv0;
      }
    } else if (l_kv_mode == 1 || l_kv_mode == 3) {
      int u4_hd = hd >> 3, tot_u4 = 16 * u4_hd;
      for (int u = tid; u < tot_u4; u += 256) {
        int c = (hd == 256) ? (u >> 5) : (u >> 4), du4 = (hd == 256) ? (u & 31) : (u & 15);
        int d0 = du4 << 3, blk = d0 >> 5, ln2 = (d0 & 31) >> 1;
        int32_t cell = sm_cell[c];
        uint4 kv0 = make_uint4(0u, 0u, 0u, 0u), vv0 = make_uint4(0u, 0u, 0u, 0u);
        if (cell >= 0) {
          int64_t bu = (((int64_t)cell * l_n_head_kv + hkv) * blks_per_hd + blk) * 17;
          float sk = oa_sm120_f16_to_f32(__ldg(&l_k_cache.data[bu])), sv = oa_sm120_f16_to_f32(__ldg(&l_v_cache.data[bu]));
          auto pk_s8 = [&](uint32_t wv, float sc) -> uint32_t {
            return (uint32_t)oa_sm120_f32_to_f16(sc * (float)(int8_t)(wv & 255u)) | ((uint32_t)oa_sm120_f32_to_f16(sc * (float)(int8_t)((wv >> 8) & 255u)) << 16);
          };
          auto pk_fp8 = [&](uint16_t wv, float sc) -> uint32_t {
            uint32_t f = oa_sm120_cvt_e4m3x2_f16x2(wv);
            return (uint32_t)oa_sm120_f32_to_f16(sc * oa_sm120_f16_to_f32((uint16_t)(f & 0xFFFFu))) | ((uint32_t)oa_sm120_f32_to_f16(sc * oa_sm120_f16_to_f32((uint16_t)(f >> 16))) << 16);
          };
          uint16_t k0 = __ldg(&l_k_cache.data[bu + 1 + ln2 + 0]), k1 = __ldg(&l_k_cache.data[bu + 1 + ln2 + 1]);
          uint16_t k2 = __ldg(&l_k_cache.data[bu + 1 + ln2 + 2]), k3 = __ldg(&l_k_cache.data[bu + 1 + ln2 + 3]);
          uint16_t v0 = __ldg(&l_v_cache.data[bu + 1 + ln2 + 0]), v1 = __ldg(&l_v_cache.data[bu + 1 + ln2 + 1]);
          uint16_t v2 = __ldg(&l_v_cache.data[bu + 1 + ln2 + 2]), v3 = __ldg(&l_v_cache.data[bu + 1 + ln2 + 3]);
          kv0 = (l_kv_mode == 1) ? make_uint4(pk_s8(k0, sk), pk_s8(k1, sk), pk_s8(k2, sk), pk_s8(k3, sk)) : make_uint4(pk_fp8(k0, sk), pk_fp8(k1, sk), pk_fp8(k2, sk), pk_fp8(k3, sk));
          vv0 = (l_kv_mode == 1) ? make_uint4(pk_s8(v0, sv), pk_s8(v1, sv), pk_s8(v2, sv), pk_s8(v3, sv)) : make_uint4(pk_fp8(v0, sv), pk_fp8(v1, sv), pk_fp8(v2, sv), pk_fp8(v3, sv));
        }
        *reinterpret_cast<uint4 *>(&sm_k[c * sm_hd + d0]) = kv0;
        *reinterpret_cast<uint4 *>(&sm_v[c * sm_hd + d0]) = vv0;
      }
    } else {
      int tot = 16 * hd;
      for (int idx = tid; idx < tot; idx += 256) {
        int c = idx / hd, d = idx % hd;
        int32_t cell = sm_cell[c];
        sm_k[c * sm_hd + d] = (cell >= 0) ? decode_kv_elem(l_k_cache.data, (int64_t)cell, d) : 0u;
        sm_v[c * sm_hd + d] = (cell >= 0) ? decode_kv_elem(l_v_cache.data, (int64_t)cell, d) : 0u;
      }
    }
    __syncthreads();
  };

  oa_sm120_pdl_wait();

  for (int qbase = 0; qbase < total_qrows; qbase += 32) {
    int q_off  = qbase + qpair * 16;
    int qcnt_p = (q_off < total_qrows) ? ((total_qrows - q_off > 16) ? 16 : (total_qrows - q_off)) : 0;
    int d_start  = dw * d_per_w;
    int k_steps  = d_per_w >> 4;
    int n_chunks = d_per_w >> 3;

    uint4 qa[4];
    float o_acc[8][4];
    float m_lo = -1e30f, l_lo = 0.0f, m_hi = -1e30f, l_hi = 0.0f;
    auto load_q_pair = [&](int qr_loc, int col) -> uint32_t {
      if (qr_loc >= qcnt_p) return 0u;
      int qidx = q_off + qr_loc, qt = qidx / (int)l_gqa, gh = qidx % (int)l_gqa;
      int64_t qb = ((tok0 + qt) * n_head + (hkv * l_gqa + gh)) * hd + col;
      float2 fq = oa_sm120_ldg_f2(l_q_in.data + qb);
      return ((uint32_t)oa_sm120_f32_to_f16(fq.x * scale)) | ((uint32_t)oa_sm120_f32_to_f16(fq.y * scale) << 16);
    };
    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      if (ks < k_steps) {
        int d0 = d_start + ks * 16 + lt * 2;
        qa[ks] = make_uint4(load_q_pair(g, d0), load_q_pair(g + 8, d0), load_q_pair(g, d0 + 8), load_q_pair(g + 8, d0 + 8));
      } else {
        qa[ks] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    #pragma unroll
    for (int c = 0; c < 8; c++) o_acc[c][0] = o_acc[c][1] = o_acc[c][2] = o_acc[c][3] = 0.0f;

    for (int64_t t_idx = 0; t_idx < n_tiles; t_idx++) {
      stage_kv_tile(t_idx);
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        if (ks < k_steps) {
          int d0 = d_start + ks * 16 + lt * 2;
          uint32_t b00 = *reinterpret_cast<const uint32_t *>(&sm_k[g * sm_hd + d0]);
          uint32_t b01 = *reinterpret_cast<const uint32_t *>(&sm_k[g * sm_hd + d0 + 8]);
          oa_sm120_mma_f16_m16n8k16(s0, qa[ks].x, qa[ks].y, qa[ks].z, qa[ks].w, b00, b01);
          uint32_t b10 = *reinterpret_cast<const uint32_t *>(&sm_k[(g + 8) * sm_hd + d0]);
          uint32_t b11 = *reinterpret_cast<const uint32_t *>(&sm_k[(g + 8) * sm_hd + d0 + 8]);
          oa_sm120_mma_f16_m16n8k16(s1, qa[ks].x, qa[ks].y, qa[ks].z, qa[ks].w, b10, b11);
        }
      }
      sm_u.s[qpair][dw][g * 16 + lt * 2 + 0]       = s0[0]; sm_u.s[qpair][dw][g * 16 + lt * 2 + 1]       = s0[1];
      sm_u.s[qpair][dw][(g + 8) * 16 + lt * 2 + 0] = s0[2]; sm_u.s[qpair][dw][(g + 8) * 16 + lt * 2 + 1] = s0[3];
      sm_u.s[qpair][dw][g * 16 + 8 + lt * 2 + 0]       = s1[0]; sm_u.s[qpair][dw][g * 16 + 8 + lt * 2 + 1]       = s1[1];
      sm_u.s[qpair][dw][(g + 8) * 16 + 8 + lt * 2 + 0] = s1[2]; sm_u.s[qpair][dw][(g + 8) * 16 + 8 + lt * 2 + 1] = s1[3];
      __syncthreads();

      float scores_lo[4], scores_hi[4];
      auto read_row_scores = [&](int qr, float m_val, float (&sc)[4]) -> float {
        int qidx = q_off + qr, qt = (qr < qcnt_p) ? (qidx / (int)l_gqa) : 0;
        int64_t pos_q = l_past_len + tok0 + qt;
        float rmax = m_val;
        #pragma unroll
        for (int k4 = 0; k4 < 4; k4++) {
          int col = lt * 4 + k4;
          int32_t cell = sm_cell[col];
          uint32_t m4  = sm_mask[col];
          bool ok = (qr < qcnt_p) && (cell >= 0) && ((int64_t)cell <= pos_q) && (is_dense || (((m4 >> qt) & 1u) != 0u));
          float sv = ok ? ((sm_u.s[qpair][0][qr * 16 + col] + sm_u.s[qpair][1][qr * 16 + col]) + (sm_u.s[qpair][2][qr * 16 + col] + sm_u.s[qpair][3][qr * 16 + col])) : -1e30f;
          sc[k4] = sv;
          rmax = fmaxf(rmax, sv);
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        return rmax;
      };
      float rmax_lo = read_row_scores(g, m_lo, scores_lo), rmax_hi = read_row_scores(g + 8, m_hi, scores_hi);
      __syncthreads();

      auto write_row_probs = [&](int qr, float rmax, const float (&sc)[4], float &m_val, float &l_val, float &out_alpha) {
        float alpha = (m_val <= -1e29f) ? 0.0f : oa_sm120_fast_exp2((m_val - rmax) * LOG2E), lsum = 0.0f;
        #pragma unroll
        for (int k4 = 0; k4 < 4; k4++) {
          int col = lt * 4 + k4;
          float wv = (sc[k4] > -1e29f) ? oa_sm120_fast_exp2((sc[k4] - rmax) * LOG2E) : 0.0f;
          lsum += wv;
          if (dw == 0) sm_u.p[qpair][qr * 16 + col] = oa_sm120_f32_to_f16(wv);
        }
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
        l_val = l_val * alpha + lsum; m_val = rmax; out_alpha = alpha;
      };
      float a_lo = 1.0f, a_hi = 1.0f;
      write_row_probs(g, rmax_lo, scores_lo, m_lo, l_lo, a_lo);
      write_row_probs(g + 8, rmax_hi, scores_hi, m_hi, l_hi, a_hi);
      __syncthreads();

      uint32_t pa0 = *reinterpret_cast<const uint32_t *>(&sm_u.p[qpair][g * 16 + lt * 2]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t *>(&sm_u.p[qpair][(g + 8) * 16 + lt * 2]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t *>(&sm_u.p[qpair][g * 16 + 8 + lt * 2]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t *>(&sm_u.p[qpair][(g + 8) * 16 + 8 + lt * 2]);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        if (c < n_chunks) {
          o_acc[c][0] *= a_lo; o_acc[c][1] *= a_lo; o_acc[c][2] *= a_hi; o_acc[c][3] *= a_hi;
          int dcol = d_start + c * 8 + g;
          uint32_t vb0 = ((uint32_t)sm_v[(lt * 2) * sm_hd + dcol]) | ((uint32_t)sm_v[(lt * 2 + 1) * sm_hd + dcol] << 16);
          uint32_t vb1 = ((uint32_t)sm_v[(8 + lt * 2) * sm_hd + dcol]) | ((uint32_t)sm_v[(8 + lt * 2 + 1) * sm_hd + dcol] << 16);
          oa_sm120_mma_f16_m16n8k16(o_acc[c], pa0, pa1, pa2, pa3, vb0, vb1);
        }
      }
      __syncthreads();
    }

    if (qcnt_p > 0) {
      float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f, inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
      auto store_elem = [&](int qr, int d, float val) {
        if (qr >= qcnt_p) return;
        int qidx = q_off + qr, qt = qidx / (int)l_gqa, gh = qidx % (int)l_gqa;
        int64_t qb = ((tok0 + qt) * n_head + (hkv * l_gqa + gh)) * hd + d;
        l_attn_out.data[qb] = l_has_gate ? (val * oa_sm120_sigmoid(l_gate_in.data[qb])) : val;
      };
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        if (c < n_chunks) {
          int d0 = d_start + c * 8 + lt * 2;
          store_elem(g, d0 + 0, o_acc[c][0] * inv_lo); store_elem(g, d0 + 1, o_acc[c][1] * inv_lo);
          store_elem(g + 8, d0 + 0, o_acc[c][2] * inv_hi); store_elem(g + 8, d0 + 1, o_acc[c][3] * inv_hi);
        }
      }
    }
    if (qbase + 32 < total_qrows) __syncthreads();
  }
  oa_sm120_pdl_launch_dependents();
#else
  (void)coax_items; (void)l_n_tokens; (void)l_past_len; (void)l_dense; (void)l_union_stride;
  (void)l_kv_mode; (void)l_head_dim; (void)l_n_head_kv; (void)l_gqa; (void)l_has_gate;
  (void)l_q_in; (void)l_gate_in; (void)l_k_cache; (void)l_v_cache;
  (void)l_union_blocks; (void)l_union_counts; (void)l_attn_out;
#endif
}""",

"ps_wb_moe_dedup_512": r"""extern "C" __global__ OA_LB(256, 4) void ps_wb_moe_dedup_512(int64_t coax_items, int64_t l_n_tokens, int64_t l_top_k, int64_t l_num_experts, coax_v_s32 l_route_ids, coax_v_u32 l_gather_tok_out, coax_v_u32 l_scatter_slot_out, coax_v_u32 l_active_exp_out, coax_v_s32 l_n_active_out) {
  (void)coax_items;
  if (blockIdx.x != 0) return;
#if OA_SM90A_ENABLED
  oa_sm90_pdl_wait();
#elif OA_SM120A_ENABLED
  oa_sm120_pdl_wait();
#endif
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt   = (int)l_n_tokens;
  const int tk   = (int)l_top_k;
  const int fold_shexp = (l_num_experts < 0) ? 1 : 0;
  const int ne   = fold_shexp ? (int)(-l_num_experts) : (int)l_num_experts;
  const int total = nt * tk;
  if (nt < 1 || nt > 12 || tk < 1 || tk > 9 || total + (fold_shexp ? nt : 0) > 128 || ne < 1 || ne > 512) return;

  __shared__ unsigned int sm_mask[16];
  __shared__ int          sm_rids[128];
  __shared__ int          sm_word_cnt[16];
  __shared__ int          sm_word_off[16];
  __shared__ int          sm_uniq_ids[128];
  __shared__ int          sm_counts[128];
  __shared__ int          sm_offsets[129];
  __shared__ int          sm_n_unique;

  if (tid < 16)  sm_mask[tid] = 0u;
  if (tid < 128) sm_rids[tid] = -1;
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
      if (u < 128) sm_uniq_ids[u] = widx * 32 + lane;
    }
  }
  __syncthreads();

  const int n_uniq = sm_n_unique;

  /* Phase 3: Per-unique-expert warp-ballot scan across all <= 128 slots to count occurrences. */
  for (int u = warp; u < n_uniq; u += 8) {
    int eid = sm_uniq_ids[u];
    int cnt = 0;
    #pragma unroll
    for (int p = 0; p < 4; p++) {
      int s = p * 32 + lane;
      int hit = (s < total && sm_rids[s] == eid) ? 1 : 0;
      cnt += __popc(__ballot_sync(0xffffffffu, hit));
    }
    if (lane == 0) sm_counts[u] = cnt;
  }
  __syncthreads();

  if (warp == 0 && lane == 0) {
    int cur = 0;
    for (int u = 0; u < n_uniq; u++) {
      sm_offsets[u] = cur;
      cur += sm_counts[u];
    }
    sm_offsets[n_uniq] = cur;
    l_n_active_out.data[0] = (int32_t)(n_uniq + fold_shexp);
    if (l_n_active_out.count >= 4) {
      l_n_active_out.data[2] = 0;
      l_n_active_out.data[3] = 0;
    }
  }
  __syncthreads();

  /* Phase 4: Populate CSR gather_tok / scatter_slot and packed active_exp (full cnt <= 12, unsplit!). */
  for (int u = warp; u < n_uniq; u += 8) {
    int eid = sm_uniq_ids[u];
    int run = sm_offsets[u];
    unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    #pragma unroll
    for (int p = 0; p < 4; p++) {
      int s = p * 32 + lane;
      int hit = (s < total && sm_rids[s] == eid) ? 1 : 0;
      unsigned int bm = __ballot_sync(0xffffffffu, hit);
      if (hit) {
        int idx = run + __popc(bm & lower_mask);
        l_gather_tok_out.data[idx]   = (uint32_t)(s / tk);
        l_scatter_slot_out.data[idx] = (uint32_t)s;
      }
      run += __popc(bm);
    }
  }
  if (tid < n_uniq) {
    l_active_exp_out.data[tid] = ((uint32_t)sm_uniq_ids[tid] << 20) | ((uint32_t)sm_offsets[tid] << 6) | (uint32_t)sm_counts[tid];
  }
  if (fold_shexp) {
    if (tid < nt) {
      l_gather_tok_out.data[total + tid]   = (uint32_t)tid;
      l_scatter_slot_out.data[total + tid] = (uint32_t)(total + tid);
    }
    if (tid == n_uniq) {
      l_active_exp_out.data[n_uniq] = ((uint32_t)ne << 20) | ((uint32_t)total << 6) | (uint32_t)nt;
    }
  }
#if OA_SM90A_ENABLED
  oa_sm90_pdl_launch_dependents();
#elif OA_SM120A_ENABLED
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

"q4_hc_sublayer_coop_1": r"""extern "C" __global__ OA_LB(256, 1) void q4_hc_sublayer_coop_1(int64_t coax_items, int64_t l_n_ctas, int64_t l_apply_combine, int64_t l_has_inject, int64_t l_merged_down, int64_t l_split_inject, int64_t l_quant_q8, int64_t l_down_blk_off, int64_t l_inj_blk_off, int64_t l_up_blk_off, float l_eps, coax_v_u32 l_sync_words, coax_v_f32 l_prev_inj, coax_v_f32 l_prev_blk_out, coax_v_f32 l_res_hc_inout, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs, coax_v_u32 l_xn_dm, coax_v_u32 l_qs_hc, coax_v_u16 l_ds_hc, coax_v_f32 l_down_buf, coax_v_f32 l_inj_sep_buf, coax_v_f32 l_inject_out, coax_v_f32 l_mixed_out, coax_v_u32 l_x_qs_out, coax_v_u32 l_x_dm_out) {
  if (l_n_ctas < 0) {
    int ntok = (int)(-l_n_ctas), tok = (int)blockIdx.x;
    if (tok >= ntok) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    __shared__ union { uint32_t xn_qs[2048]; float mix[2048]; } sh_big;
    __shared__ float    sh_xn_d[256];
    __shared__ float    sh_w[264];
    __shared__ uint32_t sh_lq[64];
    __shared__ float    sh_ld[8];

    auto q8_pack_sub8 = [&](float v0, float v1, float v2, float v3, uint32_t &qw_out, float &d_out) {
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
      float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
      qw_out = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
      d_out  = oa_q8s_f16_to_f32(d16);
    };

    for (int s_hc = 0; s_hc < 4; s_hc++) {
      int64_t base_hc = ((int64_t)tok * 4 + s_hc) * 2048;
      float inj_sc = (l_apply_combine != 0) ? (2.0f / (1.0f + expf(-l_prev_inj.data[(int64_t)tok * 4 + s_hc]))) : 0.0f;
      int d4_lo = (sg * 64 + lane) * 4, d4_hi = (sg * 64 + 32 + lane) * 4;
      float4 v = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base_hc + d4_lo]);
      float4 u = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base_hc + d4_hi]);
      if (l_apply_combine != 0) {
        float4 bv = *reinterpret_cast<const float4 *>(&l_prev_blk_out.data[(int64_t)tok * 2048 + d4_lo]);
        float4 bu = *reinterpret_cast<const float4 *>(&l_prev_blk_out.data[(int64_t)tok * 2048 + d4_hi]);
        v.x += inj_sc * bv.x; v.y += inj_sc * bv.y; v.z += inj_sc * bv.z; v.w += inj_sc * bv.w;
        u.x += inj_sc * bu.x; u.y += inj_sc * bu.y; u.z += inj_sc * bu.z; u.w += inj_sc * bu.w;
        *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base_hc + d4_lo]) = v;
        *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base_hc + d4_hi]) = u;
      }
      float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w + u.x*u.x + u.y*u.y + u.z*u.z + u.w*u.w;
      ss = coax_p_q4_warp_sum_f32(ss);
      if (lane == 0) sh_w[sg] = ss;
      __syncthreads();
      float inv = rsqrtf((sh_w[0]+sh_w[1]+sh_w[2]+sh_w[3]+sh_w[4]+sh_w[5]+sh_w[6]+sh_w[7]) * (1.0f / 2048.0f) + l_eps);
      float4 wn_lo = *reinterpret_cast<const float4 *>(&l_w_norm.data[s_hc * 2048 + d4_lo]);
      float4 wn_hi = *reinterpret_cast<const float4 *>(&l_w_norm.data[s_hc * 2048 + d4_hi]);
      float n0 = v.x * inv * wn_lo.x, n1 = v.y * inv * wn_lo.y, n2 = v.z * inv * wn_lo.z, n3 = v.w * inv * wn_lo.w;
      float p0 = u.x * inv * wn_hi.x, p1 = u.y * inv * wn_hi.y, p2 = u.z * inv * wn_hi.z, p3 = u.w * inv * wn_hi.w;
      *reinterpret_cast<float4 *>(&l_xn_out.data[base_hc + d4_lo]) = make_float4(n0, n1, n2, n3);
      *reinterpret_cast<float4 *>(&l_xn_out.data[base_hc + d4_hi]) = make_float4(p0, p1, p2, p3);
      int sub = lane & 7, blk_lo = s_hc * 64 + sg * 8 + (lane >> 3), blk_hi = blk_lo + 4;
      uint32_t qwl, qwh; float dl, dh;
      q8_pack_sub8(n0, n1, n2, n3, qwl, dl); q8_pack_sub8(p0, p1, p2, p3, qwh, dh);
      sh_big.xn_qs[blk_lo * 8 + sub] = qwl; sh_big.xn_qs[blk_hi * 8 + sub] = qwh;
      if (sub == 0) { sh_xn_d[blk_lo] = dl; sh_xn_d[blk_hi] = dh; }
      __syncthreads();
    }

    int down_rows = (l_merged_down != 0) ? 260 : 256;
    int tot_drows = down_rows + ((l_split_inject != 0) ? 4 : 0);
    const uint4 *qs4 = reinterpret_cast<const uint4 *>(l_qs_hc.data);
    const uint4 *xqs4 = reinterpret_cast<const uint4 *>(sh_big.xn_qs);
    for (int r_glob = sg; r_glob < tot_drows; r_glob += 8) {
      int64_t boff = (r_glob < down_rows) ? (l_down_blk_off + (int64_t)r_glob * 256) : (l_inj_blk_off + (int64_t)(r_glob - down_rows) * 256);
      float acc = 0.0f;
      int b_rel = lane >> 1, half = lane & 1;
      for (int st16 = 0; st16 < 16; st16++) {
        int blk_l = st16 * 16 + b_rel;
        float dw = oa_q8s_f16_to_f32(__ldg(&l_ds_hc.data[boff + blk_l]));
        uint4 wv = __ldg(&qs4[(boff + st16 * 16) * 2 + lane]);
        uint4 xv = xqs4[blk_l * 2 + half];
        int dp = __dp4a((int)wv.x, (int)xv.x, 0); dp = __dp4a((int)wv.y, (int)xv.y, dp);
        dp = __dp4a((int)wv.z, (int)xv.z, dp);     dp = __dp4a((int)wv.w, (int)xv.w, dp);
        acc += (dw * sh_xn_d[blk_l]) * (float)dp;
      }
      acc = coax_p_q4_warp_sum_f32(acc);
      if (lane == 0) sh_w[r_glob] = acc;
    }
    __syncthreads();
    if (l_has_inject != 0 && tid < 4) {
      l_inject_out.data[(int64_t)tok * 4 + tid] = 0.25f * ((l_split_inject != 0) ? sh_w[down_rows + tid] : sh_w[256 + tid]);
    }
    {
      int sub = tid & 7, blk8 = tid >> 3;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (tid < 64) {
        int lb = blk8 * 32 + sub * 4;
        v0 = coax_p_q4_silu(sh_w[lb + 0] * 0.25f); v1 = coax_p_q4_silu(sh_w[lb + 1] * 0.25f);
        v2 = coax_p_q4_silu(sh_w[lb + 2] * 0.25f); v3 = coax_p_q4_silu(sh_w[lb + 3] * 0.25f);
      }
      uint32_t qwl; float dl;
      q8_pack_sub8(v0, v1, v2, v3, qwl, dl);
      if (tid < 64) { sh_lq[tid] = qwl; if (sub == 0) sh_ld[blk8] = dl; }
    }
    __syncthreads();

    int blk16 = lane >> 1, cb = blk16 & 7, half = lane & 1, xq_b = cb * 8 + half * 4;
    uint32_t xq0 = sh_lq[xq_b + 0], xq1 = sh_lq[xq_b + 1], xq2 = sh_lq[xq_b + 2], xq3 = sh_lq[xq_b + 3];
    float xd = sh_ld[cb];
    int64_t xn_tok = (int64_t)tok * 8192;
    for (int ut = 0; ut < 32; ut++) {
      int w_base = ut * 64 + sg * 8, c_lane = w_base + lane;
      float my_x0 = 0.0f, my_x1 = 0.0f, my_x2 = 0.0f, my_x3 = 0.0f;
      if (lane < 8) {
        my_x0 = l_xn_out.data[xn_tok + c_lane];        my_x1 = l_xn_out.data[xn_tok + c_lane + 2048];
        my_x2 = l_xn_out.data[xn_tok + c_lane + 4096]; my_x3 = l_xn_out.data[xn_tok + c_lane + 6144];
      }
      float my_g0 = 0.0f, my_g1 = 0.0f, my_g2 = 0.0f, my_g3 = 0.0f;
      #pragma unroll
      for (int dr = 0; dr < 8; dr++) {
        int64_t b0 = l_up_blk_off + (int64_t)(w_base + dr) * 32;
        uint4 wv0 = __ldg(&qs4[b0 * 2 + lane]), wv1 = __ldg(&qs4[(b0 + 16) * 2 + lane]);
        float sc0 = oa_q8s_f16_to_f32(__ldg(&l_ds_hc.data[b0 + blk16])) * xd;
        float sc1 = oa_q8s_f16_to_f32(__ldg(&l_ds_hc.data[b0 + 16 + blk16])) * xd;
        int dp0 = __dp4a((int)wv0.w, (int)xq3, __dp4a((int)wv0.z, (int)xq2, __dp4a((int)wv0.y, (int)xq1, __dp4a((int)wv0.x, (int)xq0, 0))));
        int dp1 = __dp4a((int)wv1.w, (int)xq3, __dp4a((int)wv1.z, (int)xq2, __dp4a((int)wv1.y, (int)xq1, __dp4a((int)wv1.x, (int)xq0, 0))));
        float s01 = sc0 * (float)dp0, s23 = sc1 * (float)dp1;
        s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4);
        s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 2); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 1);
        s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 8); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 4);
        s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 2); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 1);
        float g1 = __shfl_xor_sync(0xFFFFFFFFu, s01, 16), g3 = __shfl_xor_sync(0xFFFFFFFFu, s23, 16);
        if (lane == dr) { my_g0 = s01; my_g1 = g1; my_g2 = s23; my_g3 = g3; }
      }
      if (lane < 8) {
        float mv = (my_x0 / (1.0f + expf(-my_g0)) + my_x1 / (1.0f + expf(-my_g1)) + my_x2 / (1.0f + expf(-my_g2)) + my_x3 / (1.0f + expf(-my_g3))) * 0.25f;
        l_mixed_out.data[(int64_t)tok * 2048 + c_lane] = mv;
        sh_big.mix[c_lane] = mv;
      }
    }
    if (l_quant_q8 == 1) {
      __syncthreads();
      #pragma unroll
      for (int pass = 0; pass < 2; pass++) {
        int blk = pass * 32 + (tid >> 3), sub = tid & 7, xb = blk * 32 + sub * 4;
        float v0 = sh_big.mix[xb], v1 = sh_big.mix[xb + 1], v2 = sh_big.mix[xb + 2], v3 = sh_big.mix[xb + 3];
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
        float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
        uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
        l_x_qs_out.data[(int64_t)tok * 512 + blk * 8 + sub] = qw;
        int sq = __dp4a((int)qw, 0x01010101, 0);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (sub == 0) l_x_dm_out.data[(int64_t)tok * 64 + blk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
      }
    }
#if OA_SM90A_ENABLED
    if (l_quant_q8 == 10) {
      __syncthreads();
      int b128 = tid >> 4, l16 = tid & 15, c8 = b128 * 128 + l16 * 8;
      float m = 0.0f; float xv[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) { xv[i] = sh_big.mix[c8 + i]; m = fmaxf(m, fabsf(xv[i])); }
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 0.0f, inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      if (l16 == 0) reinterpret_cast<float *>(l_x_dm_out.data)[(int64_t)tok * 16 + b128] = sc;
      uint32_t p0 = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(xv[0]*inv, xv[1]*inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(xv[2]*inv, xv[3]*inv) << 16);
      uint32_t p1 = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(xv[4]*inv, xv[5]*inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(xv[6]*inv, xv[7]*inv) << 16);
      l_x_qs_out.data[(int64_t)tok * 512 + b128 * 32 + l16 * 2 + 0] = p0;
      l_x_qs_out.data[(int64_t)tok * 512 + b128 * 32 + l16 * 2 + 1] = p1;
    }
#endif
#if OA_SM120A_ENABLED
    if (l_quant_q8 == 11) {
      __syncthreads();
      for (int pass = 0; pass < 8; pass++) {
        int c = pass * 256 + tid, b128 = c >> 7, sub_w = (c >> 5) & 3;
        float v = sh_big.mix[c], am = fabsf(v);
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16)); am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        uint32_t sb = oa_sm120_f32_to_ue8m0_b32(am);
        float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        float vs = v * inv, vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
        uint32_t e2 = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(vs, vs_hi);
        uint32_t e4 = e2 | (__shfl_down_sync(0xFFFFFFFFu, e2, 2) << 16);
        if ((lane & 3) == 0) l_x_qs_out.data[(int64_t)tok * 512 + (c >> 2)] = e4;
        if (lane == 0) sh_lq[sub_w + (b128 & 1) * 4] = sb;
        __syncthreads();
        if (tid < 2) {
          int bi = pass * 2 + tid, base_s = tid * 4;
          l_x_dm_out.data[(int64_t)tok * 16 + bi] = sh_lq[base_s] | (sh_lq[base_s+1] << 8) | (sh_lq[base_s+2] << 16) | (sh_lq[base_s+3] << 24);
        }
        __syncthreads();
      }
    }
#endif
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_copy_f32": r"""extern "C" __global__ void q4_copy_f32(int64_t coax_items, int64_t l_n, int64_t l_src_off, int64_t l_dst_off, coax_v_f32 l_src, coax_v_f32 l_dst) {
  if (l_dst_off < 0) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t v4 = l_n >> 2, n_sl = -l_dst_off;
    if (idx >= (n_sl - 1) * v4) return;
    int slot = (int)(idx / v4) + 1;
    int64_t c4 = (idx % v4) * 4;
    float *dst_p = reinterpret_cast<float *>(reinterpret_cast<const uint64_t *>(l_dst.data)[slot]);
    *reinterpret_cast<float4 *>(dst_p + c4) = *reinterpret_cast<const float4 *>(l_src.data + (int64_t)slot * l_n + c4);
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_dp4a_q8s_gr_write": r"""extern "C" __global__ OA_LB(128, 6) void q4_dp4a_q8s_gr_write(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_nb, int64_t l_q_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_f32 l_inject, coax_v_f32 l_res_hc_inout) {
  if (l_q_blk_off < 0) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
    uint64_t pk = (uint64_t)(-l_q_blk_off);
    int mode = (int)(pk & 0xFFu);
    float eff_sc = (mode == 12) ? __uint_as_float((uint32_t)(pk >> 8)) : 1.0f;
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_nb <= 0) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3, base_l = lane & ~3;
    int64_t r0 = item * 8, rl = r0 + g, rh = l_rows;
    int nt = (l_nb > 8) ? 8 : (int)l_nb, n_blk32 = (int)(l_cols >> 5), n_blk64 = (int)(l_cols >> 6);
    const float *x_all = reinterpret_cast<const float *>(l_x_qs.data);
    const float *pqs = (mode == 12 && l_x_dm.count == l_cols) ? reinterpret_cast<const float *>(l_x_dm.data) : nullptr;
    const float *xp_g = (g < nt) ? (x_all + (int64_t)g * l_cols) : nullptr;
    __shared__ uint32_t sm_x[2048];
    __shared__ float sm_red[4][32][4];
    if ((mode == 10 || mode == 11) && (l_cols & 127) == 0 && l_cols <= 4096) {
      // 100%-coalesced bit-exact half2 SWIZZLE_64B path for T=1..12+ QSA attn_output / GDN ssm_out (identical reduction order for all nt!)
      int n_kb = (int)(l_cols >> 7), ctiles = (int)(l_cols >> 6), n_tot = (int)l_nb;
      const float *sc_f = reinterpret_cast<const float *>(l_ds.data);
      const uint32_t *sc_u = reinterpret_cast<const uint32_t *>(l_ds.data);
      auto dot16_h2 = [&](uint4 wv, int u4_c) -> float {
        const uint4 *x4 = reinterpret_cast<const uint4 *>(sm_x + u4_c * 8);
        uint4 xa = x4[0], xb = x4[1];
        auto m2 = [](uint32_t a, uint32_t b) -> uint32_t { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; };
        auto f2 = [](uint32_t a, uint32_t b, uint32_t c) -> uint32_t { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; };
#if OA_SM90A_ENABLED
        uint32_t s = m2(xa.x, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.x & 0xFFFFu)));
        s = f2(xa.y, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.x >> 16)), s);
        s = f2(xa.z, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.y & 0xFFFFu)), s);
        s = f2(xa.w, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.y >> 16)), s);
        s = f2(xb.x, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.z & 0xFFFFu)), s);
        s = f2(xb.y, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.z >> 16)), s);
        s = f2(xb.z, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.w & 0xFFFFu)), s);
        s = f2(xb.w, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.w >> 16)), s);
        return oa_sm90_f16_to_f32((uint16_t)(s & 0xFFFFu)) + oa_sm90_f16_to_f32((uint16_t)(s >> 16));
#else
        uint32_t s = m2(xa.x, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.x & 0xFFFFu)));
        s = f2(xa.y, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.x >> 16)), s);
        s = f2(xa.z, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.y & 0xFFFFu)), s);
        s = f2(xa.w, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.y >> 16)), s);
        s = f2(xb.x, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.z & 0xFFFFu)), s);
        s = f2(xb.y, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.z >> 16)), s);
        s = f2(xb.z, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.w & 0xFFFFu)), s);
        s = f2(xb.w, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.w >> 16)), s);
        return oa_sm120_f16_to_f32((uint16_t)(s & 0xFFFFu)) + oa_sm120_f16_to_f32((uint16_t)(s >> 16));
#endif
      };
      for (int tk = 0; tk < n_tot; tk++) {
        const float *xt = x_all + (int64_t)tk * l_cols;
        float xm = 0.0f;
        for (int i = tid; i < (int)(l_cols >> 1); i += 128) {
          float2 fv = *reinterpret_cast<const float2 *>(xt + i * 2);
          xm = fmaxf(xm, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
        xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
        xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
        if (lane == 0) sm_red[warp][0][0] = xm;
        __syncthreads();
        float am = fmaxf(fmaxf(sm_red[0][0][0], sm_red[1][0][0]), fmaxf(sm_red[2][0][0], sm_red[3][0][0]));
        float tk_sc = eff_sc * ((am > 0.0f) ? am : 1.0f);
        float x_inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
        for (int i = tid; i < (int)(l_cols >> 1); i += 128) {
          float2 fv = *reinterpret_cast<const float2 *>(xt + i * 2);
          uint32_t out; asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fv.x * x_inv), "f"(fv.y * x_inv));
          sm_x[i] = out;
        }
        __syncthreads();
        if (coax_items == ((l_rows + 1) >> 1)) {
          int64_t r2 = item * 2;
          if (r2 >= l_rows) return;
          int ct_g = lane >> 3, row_off = (lane >> 2) & 1, c4 = lane & 3;
          int64_t r = r2 + row_off;
          int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
          const uint4 *rt_base = reinterpret_cast<const uint4 *>(l_qs.data) + ((r2 >> 6) * ctiles) * 256;
          float acc = 0.0f;
          if (r < l_rows) {
            for (int t4 = warp; t4 < (ctiles >> 2); t4 += 4) {
              int ct = t4 * 4 + ct_g;
              uint4 wv = __ldg(&rt_base[ct * 256 + rl * 4 + c4]);
#if OA_SM90A_ENABLED
              if (mode == 10) { float s0 = __ldg(&sc_f[r * n_kb + (ct >> 1)]); acc = __fmaf_rn(dot16_h2(wv, ct * 4 + log_c4), s0, acc); }
#endif
#if OA_SM120A_ENABLED
              if (mode == 11) { int sh = ((ct_g & 1) * 2 + (log_c4 >> 1)) * 8; uint32_t sw = __ldg(&sc_u[r * n_kb + (ct >> 1)]); acc = __fmaf_rn(dot16_h2(wv, ct * 4 + log_c4), oa_sm120_ue8m0_to_f32((sw >> sh) & 255u), acc); }
#endif
            }
          }
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
          if (ct_g == 0 && c4 == 0) sm_red[warp][row_off][0] = acc;
          __syncthreads();
          if (warp == 0 && lane < 2 && r2 + lane < l_rows) {
            float v = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + (sm_red[2][lane][0] + sm_red[3][lane][0])) * tk_sc;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
              float gs = 2.0f / (1.0f + expf(-l_inject.data[(int64_t)tk * 4 + s]));
              l_res_hc_inout.data[(int64_t)(tk * 4 + s) * l_rows + r2 + lane] += gs * v;
            }
          }
        } else if (coax_items == ((l_rows + 3) >> 2)) {
          int64_t r4 = item * 4;
          if (r4 >= l_rows) return;
          int half = lane >> 4, row_off = (lane >> 2) & 3, c4 = lane & 3;
          int64_t r = r4 + row_off;
          int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
          const uint4 *rt_base = reinterpret_cast<const uint4 *>(l_qs.data) + ((r4 >> 6) * ctiles) * 256;
          float acc = 0.0f;
          if (r < l_rows) {
            for (int kb = warp; kb < n_kb; kb += 4) {
              uint4 wv = __ldg(&rt_base[(kb * 2 + half) * 256 + rl * 4 + c4]);
#if OA_SM90A_ENABLED
              if (mode == 10) { float s0 = __ldg(&sc_f[r * n_kb + kb]); acc = __fmaf_rn(dot16_h2(wv, (kb * 2 + half) * 4 + log_c4), s0, acc); }
#endif
#if OA_SM120A_ENABLED
              if (mode == 11) { int sh = (half * 2 + (log_c4 >> 1)) * 8; uint32_t sw = __ldg(&sc_u[r * n_kb + kb]); acc = __fmaf_rn(dot16_h2(wv, (kb * 2 + half) * 4 + log_c4), oa_sm120_ue8m0_to_f32((sw >> sh) & 255u), acc); }
#endif
            }
          }
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
          if (half == 0 && c4 == 0) sm_red[warp][row_off][0] = acc;
          __syncthreads();
          if (warp == 0 && lane < 4 && r4 + lane < l_rows) {
            float v = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + (sm_red[2][lane][0] + sm_red[3][lane][0])) * tk_sc;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
              float gs = 2.0f / (1.0f + expf(-l_inject.data[(int64_t)tk * 4 + s]));
              l_res_hc_inout.data[(int64_t)(tk * 4 + s) * l_rows + r4 + lane] += gs * v;
            }
          }
        } else {
          if (r0 >= l_rows) return;
          int row_off = lane >> 2, c4 = lane & 3;
          int64_t r = r0 + row_off;
          int rl = (int)(r & 63), log_c4 = c4 ^ ((rl >> 1) & 3);
          const uint4 *rt_base = reinterpret_cast<const uint4 *>(l_qs.data) + ((r0 >> 6) * ctiles) * 256;
          float acc = 0.0f;
          if (r < l_rows) {
            for (int kb = warp; kb < n_kb; kb += 4) {
              uint4 w0a = __ldg(&rt_base[(kb * 2 + 0) * 256 + rl * 4 + c4]);
              uint4 w0b = __ldg(&rt_base[(kb * 2 + 1) * 256 + rl * 4 + c4]);
#if OA_SM90A_ENABLED
              if (mode == 10) { float s0 = __ldg(&sc_f[r * n_kb + kb]); acc = __fmaf_rn(dot16_h2(w0a, (kb * 2 + 0) * 4 + log_c4) + dot16_h2(w0b, (kb * 2 + 1) * 4 + log_c4), s0, acc); }
#endif
#if OA_SM120A_ENABLED
              if (mode == 11) {
                uint32_t sw0 = __ldg(&sc_u[r * n_kb + kb]);
                int sh_lo = (log_c4 >> 1) * 8, sh_hi = sh_lo + 16;
                acc = __fmaf_rn(dot16_h2(w0a, (kb * 2 + 0) * 4 + log_c4), oa_sm120_ue8m0_to_f32((sw0 >> sh_lo) & 255u), acc);
                acc = __fmaf_rn(dot16_h2(w0b, (kb * 2 + 1) * 4 + log_c4), oa_sm120_ue8m0_to_f32((sw0 >> sh_hi) & 255u), acc);
              }
#endif
            }
          }
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
          if (c4 == 0) sm_red[warp][row_off][0] = acc;
          __syncthreads();
          if (warp == 0 && lane < 8 && r0 + lane < l_rows) {
            float v = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + (sm_red[2][lane][0] + sm_red[3][lane][0])) * tk_sc;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
              float gs = 2.0f / (1.0f + expf(-l_inject.data[(int64_t)tk * 4 + s]));
              l_res_hc_inout.data[(int64_t)(tk * 4 + s) * l_rows + r0 + lane] += gs * v;
            }
          }
        }
        if (tk + 1 < n_tot) __syncthreads();
      }
      return;
    }
    int use_smx = (nt == 1 && l_cols <= 4096) ? 1 : 0;
    if (use_smx) {
      for (int i = tid; i < (int)(l_cols >> 1); i += 128) {
        float2 fv = *reinterpret_cast<const float2 *>(x_all + i * 2);
        if (pqs != nullptr) { float2 qv = *reinterpret_cast<const float2 *>(pqs + i * 2); fv.x *= qv.x; fv.y *= qv.y; }
        sm_x[i] = coax_p_q4_pack2_bf16(fv.x, fv.y);
      }
      __syncthreads();
    }
    if (r0 >= l_rows) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#if OA_SM90A_ENABLED
    if (mode == 10) {
      int n_kb = (int)(l_cols >> 7), u4_row = (int)(l_cols >> 4);
      const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_qs.data);
      const float *sc_f = reinterpret_cast<const float *>(l_ds.data);
      for (int blk64 = warp; blk64 < n_blk64; blk64 += 8) {
        int b1 = blk64 + 4;
        float sl0 = (rl < l_rows) ? __ldg(&sc_f[rl * n_kb + (blk64 >> 1)]) : 0.0f;
        uint4 wl0 = (rl < l_rows) ? __ldg(&w4_all[oa_swz64b_u4_off(rl, blk64 * 4 + lt, u4_row, 1)]) : make_uint4(0u, 0u, 0u, 0u);
        float sl1 = (b1 < n_blk64 && rl < l_rows) ? __ldg(&sc_f[rl * n_kb + (b1 >> 1)]) : 0.0f;
        uint4 wl1 = (b1 < n_blk64 && rl < l_rows) ? __ldg(&w4_all[oa_swz64b_u4_off(rl, b1 * 4 + lt, u4_row, 1)]) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int cb = (p == 0) ? blk64 : b1;
          if (cb < n_blk64) {
            uint4 wl = (p == 0) ? wl0 : wl1;
            float sl = (p == 0) ? sl0 : sl1;
            #pragma unroll
            for (int k16 = 0; k16 < 4; k16++) {
              uint32_t b0 = 0u, b1v = 0u, a0, a2;
              if (use_smx) {
                if (g == 0) { int bi = cb * 32 + k16 * 8 + lt; b0 = sm_x[bi]; b1v = sm_x[bi + 4]; }
              } else if (xp_g != nullptr) {
                int cc = cb * 64 + k16 * 16 + lt * 2;
                float2 f0 = oa_sm90_ldg_f2(xp_g + cc), f1 = oa_sm90_ldg_f2(xp_g + cc + 8);
                b0 = oa_sm90_pack_bf16x2(f0.x, f0.y); b1v = oa_sm90_pack_bf16x2(f1.x, f1.y);
              }
              oa_sm90_e4m3_u4_to_a16(wl, sl, base_l, lt, k16, a0, a2);
              oa_sm90_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, 0u, a2, 0u, b0, b1v);
            }
          }
        }
      }
    }
#endif
#if OA_SM120A_ENABLED
    if (mode == 11) {
      int n_k128 = (int)(l_cols >> 7), u4_row = (int)(l_cols >> 4);
      const uint4 *w4_all = reinterpret_cast<const uint4 *>(l_qs.data);
      const uint32_t *sc_u = reinterpret_cast<const uint32_t *>(l_ds.data);
      for (int blk64 = warp; blk64 < n_blk64; blk64 += 8) {
        int b1 = blk64 + 4;
        uint32_t sw0 = (rl < l_rows) ? __ldg(&sc_u[rl * n_k128 + (blk64 >> 1)]) : 0u;
        uint4 wl0 = (rl < l_rows) ? __ldg(&w4_all[oa_swz64b_u4_off(rl, blk64 * 4 + lt, u4_row, 1)]) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sw1 = (b1 < n_blk64 && rl < l_rows) ? __ldg(&sc_u[rl * n_k128 + (b1 >> 1)]) : 0u;
        uint4 wl1 = (b1 < n_blk64 && rl < l_rows) ? __ldg(&w4_all[oa_swz64b_u4_off(rl, b1 * 4 + lt, u4_row, 1)]) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int cb = (p == 0) ? blk64 : b1;
          if (cb < n_blk64) {
            int sh0 = (cb & 1) * 16;
            uint32_t sw = (p == 0) ? sw0 : sw1;
            uint4 wl = (p == 0) ? wl0 : wl1;
            float sl0 = oa_sm120_ue8m0_to_f32((sw >> sh0) & 255u), sl1 = oa_sm120_ue8m0_to_f32((sw >> (sh0 + 8)) & 255u);
            #pragma unroll
            for (int k16 = 0; k16 < 4; k16++) {
              uint32_t b0 = 0u, b1v = 0u, a0, a2;
              if (use_smx) {
                if (g == 0) { int bi = cb * 32 + k16 * 8 + lt; b0 = sm_x[bi]; b1v = sm_x[bi + 4]; }
              } else if (xp_g != nullptr) {
                int cc = cb * 64 + k16 * 16 + lt * 2;
                float2 f0 = oa_sm120_ldg_f2(xp_g + cc), f1 = oa_sm120_ldg_f2(xp_g + cc + 8);
                b0 = oa_sm120_pack_bf16x2(f0.x, f0.y); b1v = oa_sm120_pack_bf16x2(f1.x, f1.y);
              }
              oa_sm120_mxfp8_u4_to_a16(wl, (k16 < 2) ? sl0 : sl1, base_l, lt, k16, a0, a2);
              oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, 0u, a2, 0u, b0, b1v);
            }
          }
        }
      }
    } else if (mode == 12) {
      int n_k64 = (int)(l_cols >> 6), u4_row = (int)(l_cols >> 5);
      const uint32_t *sc_u = reinterpret_cast<const uint32_t *>(l_ds.data);
      for (int blk32 = warp; blk32 < n_blk32; blk32 += 4) {
        int sh0 = (blk32 & 1) * 16, u32_col = blk32 * 4 + lt;
        uint32_t sw_l = (rl < l_rows) ? __ldg(&sc_u[rl * n_k64 + (blk32 >> 1)]) : 0u;
        uint32_t sw_h = (rh < l_rows) ? __ldg(&sc_u[rh * n_k64 + (blk32 >> 1)]) : 0u;
        uint32_t ul = (rl < l_rows) ? __ldg(&l_qs.data[oa_swz64b_u32_off(rl, u32_col, u4_row, 1)]) : 0u;
        uint32_t uh = (rh < l_rows) ? __ldg(&l_qs.data[oa_swz64b_u32_off(rh, u32_col, u4_row, 1)]) : 0u;
        uint32_t b0a = 0u, b1a = 0u, b0b = 0u, b1b = 0u;
        if (use_smx) {
          if (g == 0) { int bi = blk32 * 16 + lt; b0a = sm_x[bi]; b1a = sm_x[bi + 4]; b0b = sm_x[bi + 8]; b1b = sm_x[bi + 12]; }
        } else if (xp_g != nullptr) {
          int cc = blk32 * 32 + lt * 2;
          float2 f0 = oa_sm120_ldg_f2(xp_g + cc), f1 = oa_sm120_ldg_f2(xp_g + cc + 8);
          float2 f2 = oa_sm120_ldg_f2(xp_g + cc + 16), f3 = oa_sm120_ldg_f2(xp_g + cc + 24);
          if (pqs != nullptr) {
            float2 q0 = oa_sm120_ldg_f2(pqs + cc), q1 = oa_sm120_ldg_f2(pqs + cc + 8);
            float2 q2 = oa_sm120_ldg_f2(pqs + cc + 16), q3 = oa_sm120_ldg_f2(pqs + cc + 24);
            f0.x *= q0.x; f0.y *= q0.y; f1.x *= q1.x; f1.y *= q1.y;
            f2.x *= q2.x; f2.y *= q2.y; f3.x *= q3.x; f3.y *= q3.y;
          }
          b0a = oa_sm120_pack_bf16x2(f0.x, f0.y); b1a = oa_sm120_pack_bf16x2(f1.x, f1.y);
          b0b = oa_sm120_pack_bf16x2(f2.x, f2.y); b1b = oa_sm120_pack_bf16x2(f3.x, f3.y);
        }
        uint32_t a0, a2, a1, a3;
        oa_sm120_nvfp4_u32_to_a16(ul, oa_sm120_ue4m3_to_f32((sw_l >> sh0) & 255u), base_l, lt, 0, a0, a2);
        oa_sm120_nvfp4_u32_to_a16(uh, oa_sm120_ue4m3_to_f32((sw_h >> sh0) & 255u), base_l, lt, 0, a1, a3);
        oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0a, b1a);
        oa_sm120_nvfp4_u32_to_a16(ul, oa_sm120_ue4m3_to_f32((sw_l >> (sh0 + 8)) & 255u), base_l, lt, 1, a0, a2);
        oa_sm120_nvfp4_u32_to_a16(uh, oa_sm120_ue4m3_to_f32((sw_h >> (sh0 + 8)) & 255u), base_l, lt, 1, a1, a3);
        oa_sm120_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0b, b1b);
      }
    }
#endif
    sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1; sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
    __syncthreads();
    if (warp == 0) {
      c0 = (((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0]) * eff_sc;
      c1 = (((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1]) * eff_sc;
      c2 = (((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2]) * eff_sc;
      c3 = (((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3]) * eff_sc;
      int tk0 = lt * 2, tk1 = tk0 + 1;
      auto add_gr = [&](int tk, int64_t row, float v) {
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          float gs = 2.0f / (1.0f + expf(-l_inject.data[(int64_t)tk * 4 + s]));
          l_res_hc_inout.data[((int64_t)tk * 4 + s) * l_rows + row] += gs * v;
        }
      };
      if (rl < l_rows) { if (tk0 < nt) add_gr(tk0, rl, c0); if (tk1 < nt) add_gr(tk1, rl, c1); }
      if (rh < l_rows) { if (tk0 < nt) add_gr(tk0, rh, c2); if (tk1 < nt) add_gr(tk1, rh, c3); }
    }
#endif
    return;
  }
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
      __stcs(reinterpret_cast<float4 *>(l_conv_out.data + t * 8192 + c0), ov);
    }
    l_hist.data[hb0 + 0] = h00; l_hist.data[hb0 + 1] = h01; l_hist.data[hb0 + 2] = h02;
    l_hist.data[hb0 + 3] = h10; l_hist.data[hb0 + 4] = h11; l_hist.data[hb0 + 5] = h12;
    l_hist.data[hb0 + 6] = h20; l_hist.data[hb0 + 7] = h21; l_hist.data[hb0 + 8] = h22;
    l_hist.data[hb0 + 9] = h30; l_hist.data[hb0 + 10] = h31; l_hist.data[hb0 + 11] = h32;
    return;
  }
  if (l_n_tokens < 0 && item < coax_items) {
    int64_t nt = -l_n_tokens, chunk = item >> 6, h_id = item & 63, t0 = chunk * 64;
    if (t0 >= nt) return;
    int64_t t1 = (t0 + 64 < nt) ? (t0 + 64) : nt;
    int lane = (int)threadIdx.x;
    int64_t c0 = h_id * 128 + lane * 4, hb0 = c0 * 3, wb0 = c0 * 4;
    const float4 *wc4 = reinterpret_cast<const float4 *>(l_w_conv.data + wb0);
    float4 w0 = __ldg(&wc4[0]), w1 = __ldg(&wc4[1]), w2 = __ldg(&wc4[2]), w3 = __ldg(&wc4[3]);
    float h00, h01, h02, h10, h11, h12, h20, h21, h22, h30, h31, h32;
    if (chunk == 0) {
      h00 = l_hist.data[hb0 + 0]; h01 = l_hist.data[hb0 + 1]; h02 = l_hist.data[hb0 + 2];
      h10 = l_hist.data[hb0 + 3]; h11 = l_hist.data[hb0 + 4]; h12 = l_hist.data[hb0 + 5];
      h20 = l_hist.data[hb0 + 6]; h21 = l_hist.data[hb0 + 7]; h22 = l_hist.data[hb0 + 8];
      h30 = l_hist.data[hb0 + 9]; h31 = l_hist.data[hb0 + 10]; h32 = l_hist.data[hb0 + 11];
    } else {
      float4 p0 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (t0 - 3) * l_qkv_stride + c0));
      float4 p1 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (t0 - 2) * l_qkv_stride + c0));
      float4 p2 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (t0 - 1) * l_qkv_stride + c0));
      h00 = p0.x; h01 = p1.x; h02 = p2.x; h10 = p0.y; h11 = p1.y; h12 = p2.y;
      h20 = p0.z; h21 = p1.z; h22 = p2.z; h30 = p0.w; h31 = p1.w; h32 = p2.w;
    }
    auto fast_silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
    float4 xv = __ldcs(reinterpret_cast<const float4 *>(l_qkv_in.data + t0 * l_qkv_stride + c0));
    for (int64_t t = t0; t < t1; t++) {
      float4 xv_next = (t + 1 < t1) ? __ldcs(reinterpret_cast<const float4 *>(l_qkv_in.data + (t + 1) * l_qkv_stride + c0)) : xv;
      float v0 = fast_silu(__fmaf_rn(w0.x, h00, __fmaf_rn(w0.y, h01, __fmaf_rn(w0.z, h02, w0.w * xv.x))));
      float v1 = fast_silu(__fmaf_rn(w1.x, h10, __fmaf_rn(w1.y, h11, __fmaf_rn(w1.z, h12, w1.w * xv.y))));
      float v2 = fast_silu(__fmaf_rn(w2.x, h20, __fmaf_rn(w2.y, h21, __fmaf_rn(w2.z, h22, w2.w * xv.z))));
      float v3 = fast_silu(__fmaf_rn(w3.x, h30, __fmaf_rn(w3.y, h31, __fmaf_rn(w3.z, h32, w3.w * xv.w))));
      h00 = h01; h01 = h02; h02 = xv.x; h10 = h11; h11 = h12; h12 = xv.y;
      h20 = h21; h21 = h22; h22 = xv.z; h30 = h31; h31 = h32; h32 = xv.w;
      xv = xv_next;
      float4 ov;
      if (h_id < 32) {
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
        float inv = rsqrtf(ss + l_eps);
        ov = make_float4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
      } else ov = make_float4(v0, v1, v2, v3);
      __stcs(reinterpret_cast<float4 *>(l_conv_out.data + t * 8192 + c0), ov);
    }
    if (chunk == 0) {
      if (nt > 64) {
        float4 p0 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (nt - 3) * l_qkv_stride + c0));
        float4 p1 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (nt - 2) * l_qkv_stride + c0));
        float4 p2 = __ldg(reinterpret_cast<const float4 *>(l_qkv_in.data + (nt - 1) * l_qkv_stride + c0));
        h00 = p0.x; h01 = p1.x; h02 = p2.x; h10 = p0.y; h11 = p1.y; h12 = p2.y;
        h20 = p0.z; h21 = p1.z; h22 = p2.z; h30 = p0.w; h31 = p1.w; h32 = p2.w;
      }
      l_hist.data[hb0 + 0] = h00; l_hist.data[hb0 + 1] = h01; l_hist.data[hb0 + 2] = h02;
      l_hist.data[hb0 + 3] = h10; l_hist.data[hb0 + 4] = h11; l_hist.data[hb0 + 5] = h12;
      l_hist.data[hb0 + 6] = h20; l_hist.data[hb0 + 7] = h21; l_hist.data[hb0 + 8] = h22;
      l_hist.data[hb0 + 9] = h30; l_hist.data[hb0 + 10] = h31; l_hist.data[hb0 + 11] = h32;
    }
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
  if (item >= coax_items || l_n_tokens <= 0 || l_n_v_heads <= 0 || l_n_k_heads == 0) return;
  int hv      = (int)(item >> 3);
  int jv_tile = (int)(item & 7);
  int jv_cta  = jv_tile * 16;
  int nkh     = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
  int hk      = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
  int64_t key_dim = (int64_t)nkh * 128;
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
  auto OA_GDN_WSUM = [](float _x) -> float {
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 16);
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 8);
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 4);
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 2);
    _x += __shfl_xor_sync(0xFFFFFFFFu, _x, 1);
    return _x;
  };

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
}""",

"q4_quantize_any_to_q8s": r"""extern "C" __global__ void q4_quantize_any_to_q8s(int64_t coax_items, int64_t l_total_blocks, int64_t l_qtype, int64_t l_cols, int64_t l_row_bytes, int64_t l_out_blk_off, coax_v_u16 l_w, coax_v_u32 l_grids, coax_v_u32 l_qs_out, coax_v_u16 l_ds_out) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (l_qtype == -100 || l_qtype == -101) {
    int64_t item = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= coax_items || item >= l_total_blocks) return;
    const uint32_t *wp = reinterpret_cast<const uint32_t *>(l_w.data + item * 32);
    float v[32], amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
      uint32_t u = __ldg(&wp[i]);
      float a = __uint_as_float(u << 16), b = __uint_as_float(u & 0xFFFF0000u);
      v[i * 2 + 0] = a; v[i * 2 + 1] = b;
      amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
    }
    int64_t dst = l_out_blk_off + item;
#if OA_SM90A_ENABLED
    if (l_qtype == -100) {
      uint16_t d16 = coax_p_q4_f32_to_fp16(amax * (1.0f / 448.0f));
      float sc = coax_cu_f16_to_f32((uint32_t)d16), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      l_ds_out.data[dst] = d16;
      #pragma unroll
      for (int q = 0; q < 8; q++) {
        l_qs_out.data[dst * 8 + q] = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v[q * 4 + 0] * inv, v[q * 4 + 1] * inv) |
                                     ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v[q * 4 + 2] * inv, v[q * 4 + 3] * inv) << 16);
      }
      return;
    }
#endif
#if OA_SM120A_ENABLED
    if (l_qtype == -101) {
      uint32_t sb = oa_sm120_f32_to_ue8m0_b32(amax);
      float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      l_ds_out.data[dst] = (uint16_t)sb;
      #pragma unroll
      for (int q = 0; q < 8; q++) {
        l_qs_out.data[dst * 8 + q] = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v[q * 4 + 0] * inv, v[q * 4 + 1] * inv) |
                                     ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v[q * 4 + 2] * inv, v[q * 4 + 3] * inv) << 16);
      }
      return;
    }
#endif
  }
#endif
  __ORIGINAL_BODY__
}""",

"q4_df_mma_q8s_b8": r"""extern "C" __global__ OA_LB(128, 6) void q4_df_mma_q8s_b8(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_q_blk_off, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_bf16, coax_v_f32 l_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int split_k4 = 0, half_m = 0, use_fp8 = 0, big_m64n32 = 0;
  if (l_rows < 0) { l_rows = -l_rows; split_k4 = 1; if (l_rows > 1000000) { l_rows -= 1000000; half_m = 1; } }
  else if (l_rows > 2000000) { l_rows -= 2000000; big_m64n32 = 1; }
  if (l_cols < 0) { l_cols = -l_cols; use_fp8 = 1; }
  (void)use_fp8;
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 31) != 0) return;
  __shared__ union {
    struct { uint32_t xq[8][260];  float xs[8][32]; } b8;
    struct { uint32_t xq[32][68];  float xs[32][8]; } b32;
  } sm;
  if (big_m64n32) {
    // High-reuse M=64, N=32 prefill path (16x fewer CTAs, 4x weight reuse across 4 token chunks, bit-exact MMA!)
    int64_t rtiles = (l_rows + 63) >> 6;
    int64_t rt = item % rtiles, tt = item / rtiles;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int64_t r0 = rt * 64 + warp * 16, t0 = tt * 32;
    int blocks32 = (int)(l_cols >> 5), half_cols = (int)(l_cols >> 1);
    int nt = (t0 + 32 <= l_n_tokens) ? 32 : (int)(l_n_tokens - t0);
    if (nt <= 0) return;
    int64_t rl = r0 + g, rh = rl + 8;
    float c[4][4];
    #pragma unroll
    for (int tc = 0; tc < 4; tc++) { c[tc][0] = 0.0f; c[tc][1] = 0.0f; c[tc][2] = 0.0f; c[tc][3] = 0.0f; }
    const uint32_t *w_base = l_qs.data + l_q_blk_off * 8;
    const uint16_t *d_base = l_ds.data + l_q_blk_off;
    int u4_row = blocks32 * 2;
    for (int blk0 = 0; blk0 < blocks32; blk0 += 8) {
      int n_b = (blocks32 - blk0 < 8) ? (blocks32 - blk0) : 8;
      for (int qi = tid; qi < nt * n_b * 8; qi += 128) {
        int sub = qi & 7, tb = qi >> 3, lb = tb % n_b, tk = tb / n_b;
        int xcol = (blk0 + lb) * 16 + sub * 2;
        const uint32_t *xp = l_x_bf16.data + (t0 + tk) * half_cols + xcol;
        uint32_t u0 = __ldg(&xp[0]), u1 = __ldg(&xp[1]);
        float v0 = __uint_as_float(u0 << 16), v1 = __uint_as_float(u0 & 0xFFFF0000u);
        float v2 = __uint_as_float(u1 << 16), v3 = __uint_as_float(u1 & 0xFFFF0000u);
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
#if OA_SM90A_ENABLED
        if (use_fp8) {
          float sc = m * (1.0f / 448.0f), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          sm.b32.xq[tk][lb * 8 + sub] = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v0 * inv, v1 * inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v2 * inv, v3 * inv) << 16);
          if (sub == 0) sm.b32.xs[tk][lb] = sc;
          continue;
        }
#endif
#if OA_SM120A_ENABLED
        if (use_fp8) {
          uint32_t sb = oa_sm120_f32_to_ue8m0_b32(m);
          float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          sm.b32.xq[tk][lb * 8 + sub] = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v0 * inv, v1 * inv) | ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v2 * inv, v3 * inv) << 16);
          if (sub == 0) reinterpret_cast<uint32_t *>(&sm.b32.xs[tk][0])[lb] = sb;
          continue;
        }
#endif
        float sc = m * (1.0f / 127.0f), inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        sm.b32.xq[tk][lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv);
        if (sub == 0) sm.b32.xs[tk][lb] = sc;
      }
      __syncthreads();
#if OA_SM120A_ENABLED
      if (use_fp8) {
        int64_t r_sfa = (t & 1) ? rh : rl;
        for (int lb = 0; lb < n_b; lb++) {
          uint32_t a0, a1, a2, a3;
          oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t, a0, a1, a2, a3);
          uint32_t sfa = (r_sfa < l_rows) ? (uint32_t)__ldg(&d_base[r_sfa * blocks32 + blk0 + lb]) : 0u;
          #pragma unroll
          for (int tc = 0; tc < 4; tc++) {
            int gt = tc * 8 + g;
            uint32_t b0 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + t] : 0u, b1 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + 4 + t] : 0u;
            uint32_t sfb = (gt < nt) ? reinterpret_cast<const uint32_t *>(&sm.b32.xs[gt][0])[lb] : 0u;
            oa_sm120_mma_mxfp8_m16n8k32<0>(c[tc], a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        }
        __syncthreads();
        continue;
      }
#endif
#if OA_SM90A_ENABLED
      if (use_fp8) {
        for (int lb = 0; lb < n_b; lb++) {
          uint32_t a0, a1, a2, a3;
          oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t, a0, a1, a2, a3);
          float sl0 = (rl < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rl * blocks32 + blk0 + lb])) : 0.0f;
          float sh0 = (rh < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rh * blocks32 + blk0 + lb])) : 0.0f;
          #pragma unroll
          for (int tc = 0; tc < 4; tc++) {
            int gt = tc * 8 + g, tk0 = tc * 8 + t * 2, tk1 = tk0 + 1;
            uint32_t b0 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + t] : 0u, b1 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + 4 + t] : 0u;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            float sx0 = (tk0 < nt) ? sm.b32.xs[tk0][lb] : 0.0f, sx1 = (tk1 < nt) ? sm.b32.xs[tk1][lb] : 0.0f;
            c[tc][0] = __fmaf_rn(d0, sl0 * sx0, c[tc][0]); c[tc][1] = __fmaf_rn(d1, sl0 * sx1, c[tc][1]);
            c[tc][2] = __fmaf_rn(d2, sh0 * sx0, c[tc][2]); c[tc][3] = __fmaf_rn(d3, sh0 * sx1, c[tc][3]);
          }
        }
        __syncthreads();
        continue;
      }
#endif
      for (int lb = 0; lb < n_b; lb++) {
        uint4 q0 = oa_fetch_a_m16k32_u4(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t);
        uint16_t dl0 = (rl < l_rows) ? __ldg(&d_base[rl * blocks32 + blk0 + lb]) : 0u;
        uint16_t dh0 = (rh < l_rows) ? __ldg(&d_base[rh * blocks32 + blk0 + lb]) : 0u;
        uint32_t a0, a1, a2, a3;
        oa_shfl_a_m16k32_u4(q0, t, a0, a1, a2, a3);
        float sl0 = oa_q8s_f16_to_f32(dl0), sh0 = oa_q8s_f16_to_f32(dh0);
        #pragma unroll
        for (int tc = 0; tc < 4; tc++) {
          int gt = tc * 8 + g, tk0 = tc * 8 + t * 2, tk1 = tk0 + 1;
          uint32_t b0 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + t] : 0u, b1 = (gt < nt) ? sm.b32.xq[gt][lb * 8 + 4 + t] : 0u;
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                       : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          float sx0 = (tk0 < nt) ? sm.b32.xs[tk0][lb] : 0.0f, sx1 = (tk1 < nt) ? sm.b32.xs[tk1][lb] : 0.0f;
          c[tc][0] = __fmaf_rn((float)d0, sl0 * sx0, c[tc][0]); c[tc][1] = __fmaf_rn((float)d1, sl0 * sx1, c[tc][1]);
          c[tc][2] = __fmaf_rn((float)d2, sh0 * sx0, c[tc][2]); c[tc][3] = __fmaf_rn((float)d3, sh0 * sx1, c[tc][3]);
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int tc = 0; tc < 4; tc++) {
      int64_t tk0 = t0 + tc * 8 + t * 2, tk1 = tk0 + 1;
      if (rl < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rl] = c[tc][0]; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rl] = c[tc][1]; }
      if (rh < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rh] = c[tc][2]; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rh] = c[tc][3]; }
    }
    return;
  }
  int64_t rtiles = split_k4 ? (half_m ? ((l_rows + 7) >> 3) : ((l_rows + 15) >> 4)) : ((l_rows + 63) >> 6);
  int64_t rt = item % rtiles, tt = item / rtiles;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int64_t r0 = split_k4 ? (half_m ? (rt * 8) : (rt * 16)) : (rt * 64 + warp * 16), t0 = tt * 8;
  int blocks32 = (int)(l_cols >> 5), half_cols = (int)(l_cols >> 1);
  int nt = (t0 + 8 <= l_n_tokens) ? 8 : (int)(l_n_tokens - t0);
  if (nt <= 0) return;
  int64_t rl = r0 + g, rh = half_m ? l_rows : (rl + 8);
  uint32_t (*sm_xq)[260] = sm.b8.xq;
  float    (*sm_xs)[32]  = sm.b8.xs;
  __shared__ float    sm_red[4][32][4];
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  int k_start = split_k4 ? warp : 0, k_step = split_k4 ? 4 : 1;

  for (int blk0 = 0; blk0 < blocks32; blk0 += 32) {
    int n_b = (blocks32 - blk0 < 32) ? (blocks32 - blk0) : 32;
    for (int qi = tid; qi < nt * n_b * 8; qi += 128) {
      int sub = qi & 7, tb = qi >> 3, lb = tb % n_b, tk = tb / n_b;
      int xcol = (blk0 + lb) * 16 + sub * 2;
      const uint32_t *xp = l_x_bf16.data + (t0 + tk) * half_cols + xcol;
      uint32_t u0 = __ldg(&xp[0]), u1 = __ldg(&xp[1]);
      float v0 = __uint_as_float(u0 << 16), v1 = __uint_as_float(u0 & 0xFFFF0000u);
      float v2 = __uint_as_float(u1 << 16), v3 = __uint_as_float(u1 & 0xFFFF0000u);
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
#if OA_SM90A_ENABLED
      if (use_fp8) {
        float sc = m * (1.0f / 448.0f), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sm_xq[tk][lb * 8 + sub] = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v0 * inv, v1 * inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(v2 * inv, v3 * inv) << 16);
        if (sub == 0) sm_xs[tk][lb] = sc;
        continue;
      }
#endif
#if OA_SM120A_ENABLED
      if (use_fp8) {
        uint32_t sb = oa_sm120_f32_to_ue8m0_b32(m);
        float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        sm_xq[tk][lb * 8 + sub] = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v0 * inv, v1 * inv) | ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v2 * inv, v3 * inv) << 16);
        if (sub == 0) reinterpret_cast<uint32_t *>(&sm_xs[tk][0])[lb] = sb;
        continue;
      }
#endif
      float sc = m * (1.0f / 127.0f), inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
      sm_xq[tk][lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv);
      if (sub == 0) sm_xs[tk][lb] = sc;
    }
    __syncthreads();
    const uint32_t *w_base = l_qs.data + l_q_blk_off * 8;
    const uint16_t *d_base = l_ds.data + l_q_blk_off;
    int u4_row = blocks32 * 2;
#if OA_SM120A_ENABLED
    if (use_fp8) {
      float acc_m[4] = {c0, c1, c2, c3};
      int64_t r_sfa = (t & 1) ? rh : rl;
      for (int lb = k_start; lb < n_b; lb += k_step * 2) {
        int lb1 = lb + k_step;
        uint32_t a0, a1, a2, a3, n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
        oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t, a0, a1, a2, a3);
        uint32_t sfa0 = (r_sfa < l_rows) ? (uint32_t)__ldg(&d_base[r_sfa * blocks32 + blk0 + lb]) : 0u;
        uint32_t sfa1 = 0u;
        if (lb1 < n_b) {
          oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb1) * 2, u4_row, 0, t, n0, n1, n2, n3);
          sfa1 = (r_sfa < l_rows) ? (uint32_t)__ldg(&d_base[r_sfa * blocks32 + blk0 + lb1]) : 0u;
        }
        uint32_t b0 = (g < nt) ? sm_xq[g][lb * 8 + t] : 0u, b1 = (g < nt) ? sm_xq[g][lb * 8 + 4 + t] : 0u;
        uint32_t sfb0 = (g < nt) ? reinterpret_cast<const uint32_t *>(&sm_xs[g][0])[lb] : 0u;
        oa_sm120_mma_mxfp8_m16n8k32<0>(acc_m, a0, a1, a2, a3, b0, b1, sfa0, sfb0);
        if (lb1 < n_b) {
          uint32_t nb0 = (g < nt) ? sm_xq[g][lb1 * 8 + t] : 0u, nb1 = (g < nt) ? sm_xq[g][lb1 * 8 + 4 + t] : 0u;
          uint32_t sfb1 = (g < nt) ? reinterpret_cast<const uint32_t *>(&sm_xs[g][0])[lb1] : 0u;
          oa_sm120_mma_mxfp8_m16n8k32<0>(acc_m, n0, n1, n2, n3, nb0, nb1, sfa1, sfb1);
        }
      }
      c0 = acc_m[0]; c1 = acc_m[1]; c2 = acc_m[2]; c3 = acc_m[3];
      __syncthreads();
      continue;
    }
#endif
#if OA_SM90A_ENABLED
    if (use_fp8) {
      for (int lb = k_start; lb < n_b; lb += k_step * 2) {
        int lb1 = lb + k_step;
        uint32_t a0, a1, a2, a3, n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
        oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t, a0, a1, a2, a3);
        float sl0 = (rl < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rl * blocks32 + blk0 + lb])) : 0.0f;
        float sh0 = (rh < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rh * blocks32 + blk0 + lb])) : 0.0f;
        float sl1 = 0.0f, sh1 = 0.0f;
        if (lb1 < n_b) {
          oa_load_a_m16k32_swz64(w_base, rl, rh, l_rows, (blk0 + lb1) * 2, u4_row, 0, t, n0, n1, n2, n3);
          sl1 = (rl < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rl * blocks32 + blk0 + lb1])) : 0.0f;
          sh1 = (rh < l_rows) ? oa_q8s_f16_to_f32(__ldg(&d_base[rh * blocks32 + blk0 + lb1])) : 0.0f;
        }
        int tk0 = t * 2, tk1 = tk0 + 1;
        {
          uint32_t b0 = (g < nt) ? sm_xq[g][lb * 8 + t] : 0u, b1 = (g < nt) ? sm_xq[g][lb * 8 + 4 + t] : 0u;
          float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                       : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          float sx0 = (tk0 < nt) ? sm_xs[tk0][lb] : 0.0f, sx1 = (tk1 < nt) ? sm_xs[tk1][lb] : 0.0f;
          c0 = __fmaf_rn(d0, sl0 * sx0, c0); c1 = __fmaf_rn(d1, sl0 * sx1, c1);
          c2 = __fmaf_rn(d2, sh0 * sx0, c2); c3 = __fmaf_rn(d3, sh0 * sx1, c3);
        }
        if (lb1 < n_b) {
          uint32_t b0 = (g < nt) ? sm_xq[g][lb1 * 8 + t] : 0u, b1 = (g < nt) ? sm_xq[g][lb1 * 8 + 4 + t] : 0u;
          float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
          asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                       : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(n0), "r"(n1), "r"(n2), "r"(n3), "r"(b0), "r"(b1));
          float sx0 = (tk0 < nt) ? sm_xs[tk0][lb1] : 0.0f, sx1 = (tk1 < nt) ? sm_xs[tk1][lb1] : 0.0f;
          c0 = __fmaf_rn(d0, sl1 * sx0, c0); c1 = __fmaf_rn(d1, sl1 * sx1, c1);
          c2 = __fmaf_rn(d2, sh1 * sx0, c2); c3 = __fmaf_rn(d3, sh1 * sx1, c3);
        }
      }
      __syncthreads();
      continue;
    }
#endif
    for (int lb = k_start; lb < n_b; lb += k_step * 2) {
      int lb1 = lb + k_step;
      uint4 q0 = oa_fetch_a_m16k32_u4(w_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t);
      uint16_t dl0 = (rl < l_rows) ? __ldg(&d_base[rl * blocks32 + blk0 + lb]) : 0u;
      uint16_t dh0 = (rh < l_rows) ? __ldg(&d_base[rh * blocks32 + blk0 + lb]) : 0u;
      uint4 q1 = (lb1 < n_b) ? oa_fetch_a_m16k32_u4(w_base, rl, rh, l_rows, (blk0 + lb1) * 2, u4_row, 0, t) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t dl1 = (lb1 < n_b && rl < l_rows) ? __ldg(&d_base[rl * blocks32 + blk0 + lb1]) : 0u;
      uint16_t dh1 = (lb1 < n_b && rh < l_rows) ? __ldg(&d_base[rh * blocks32 + blk0 + lb1]) : 0u;
      {
        uint32_t a0, a1, a2, a3;
        oa_shfl_a_m16k32_u4(q0, t, a0, a1, a2, a3);
        float sl0 = oa_q8s_f16_to_f32(dl0), sh0 = oa_q8s_f16_to_f32(dh0);
        uint32_t b0 = (g < nt) ? sm_xq[g][lb * 8 + t] : 0u, b1 = (g < nt) ? sm_xq[g][lb * 8 + 4 + t] : 0u;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        int tk0 = t * 2, tk1 = tk0 + 1;
        float sx0 = (tk0 < nt) ? sm_xs[tk0][lb] : 0.0f, sx1 = (tk1 < nt) ? sm_xs[tk1][lb] : 0.0f;
        c0 = __fmaf_rn((float)d0, sl0 * sx0, c0); c1 = __fmaf_rn((float)d1, sl0 * sx1, c1);
        c2 = __fmaf_rn((float)d2, sh0 * sx0, c2); c3 = __fmaf_rn((float)d3, sh0 * sx1, c3);
      }
      if (lb1 < n_b) {
        uint32_t n0, n1, n2, n3;
        oa_shfl_a_m16k32_u4(q1, t, n0, n1, n2, n3);
        float sl1 = oa_q8s_f16_to_f32(dl1), sh1 = oa_q8s_f16_to_f32(dh1);
        uint32_t b0 = (g < nt) ? sm_xq[g][lb1 * 8 + t] : 0u, b1 = (g < nt) ? sm_xq[g][lb1 * 8 + 4 + t] : 0u;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(n0), "r"(n1), "r"(n2), "r"(n3), "r"(b0), "r"(b1));
        int tk0 = t * 2, tk1 = tk0 + 1;
        float sx0 = (tk0 < nt) ? sm_xs[tk0][lb1] : 0.0f, sx1 = (tk1 < nt) ? sm_xs[tk1][lb1] : 0.0f;
        c0 = __fmaf_rn((float)d0, sl1 * sx0, c0); c1 = __fmaf_rn((float)d1, sl1 * sx1, c1);
        c2 = __fmaf_rn((float)d2, sh1 * sx0, c2); c3 = __fmaf_rn((float)d3, sh1 * sx1, c3);
      }
    }
    __syncthreads();
  }
  if (split_k4) {
    sm_red[warp][lane][0] = c0; sm_red[warp][lane][1] = c1; sm_red[warp][lane][2] = c2; sm_red[warp][lane][3] = c3;
    __syncthreads();
    if (warp != 0) return;
    c0 = ((sm_red[0][lane][0] + sm_red[1][lane][0]) + sm_red[2][lane][0]) + sm_red[3][lane][0];
    c1 = ((sm_red[0][lane][1] + sm_red[1][lane][1]) + sm_red[2][lane][1]) + sm_red[3][lane][1];
    c2 = ((sm_red[0][lane][2] + sm_red[1][lane][2]) + sm_red[2][lane][2]) + sm_red[3][lane][2];
    c3 = ((sm_red[0][lane][3] + sm_red[1][lane][3]) + sm_red[2][lane][3]) + sm_red[3][lane][3];
  }
  int64_t tk0 = t0 + t * 2, tk1 = tk0 + 1;
  if (rl < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rl] = c0; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rl] = c1; }
  if (rh < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rh] = c2; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rh] = c3; }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_moe_scan": r"""extern "C" __global__ OA_LB(256, 4) void q4_moe_scan(int64_t coax_items, int64_t l_n_chunks, coax_v_u32 l_tile_hist_inout, coax_v_u32 l_active_exp_out, coax_v_u32 l_mma_tiles_out, coax_v_s32 l_n_active_out) {
  __ORIGINAL_BODY__
  if (blockIdx.x == 0 && threadIdx.x == 0 && l_n_active_out.count >= 4) {
    l_n_active_out.data[2] = 0;
    l_n_active_out.data[3] = 0;
  }
}""",

"q4_gdn_wy_prep64": r"""extern "C" __global__ OA_LB(128, 4) void q4_gdn_wy_prep64(int64_t coax_items, int64_t l_n_k_heads, int64_t l_n_v_heads, int64_t l_conv_stride, int64_t l_ba_stride, int64_t l_alpha_off, int64_t l_has_split_alpha, coax_v_f32 l_conv_buf, coax_v_f32 l_ba_buf, coax_v_f32 l_alpha_buf, coax_v_f32 l_ssm_a, coax_v_f32 l_ssm_dt_bias, coax_v_f32 l_wy_buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_v_heads <= 0 || l_n_k_heads == 0) return;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g    = lane >> 2;
  int t    = lane & 3;

  int64_t c  = item / l_n_v_heads;
  int     hv = (int)(item % l_n_v_heads);
  int     nkh = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
  int     hk  = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
  int64_t key_dim = (int64_t)nkh * 128;
  int64_t c_start = c * 64;
  int64_t wbase   = item * 16512LL;

  if (l_conv_stride <= 0) {
    for (int p = tid; p < 16512; p += 128) l_wy_buf.data[wbase + p] = 0.0f;
    return;
  }

  __shared__ float sh_g[64];
  __shared__ float sh_b[64];
  __shared__ float sh_t[64 * 65];
  __shared__ union {
    struct {
      uint32_t kb[64 * 17];
      uint32_t qb[64 * 17];
    } b;
    uint16_t kbf[64][36];
    float    tmp[1024];
  } sh_u;

  float a_val = __ldg(&l_ssm_a.data[hv]);
  float dt_b  = __ldg(&l_ssm_dt_bias.data[hv]);

  // Step 0: Warp-scan cumulative decay g[0..63] & beta[0..63]
  if (warp == 0) {
    float base_cum = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      int i = h * 32 + lane;
      int64_t gt = c_start + i;
      float a_raw = (l_has_split_alpha != 0) ? l_alpha_buf.data[gt * l_n_v_heads + hv] : l_ba_buf.data[gt * l_ba_stride + l_alpha_off + hv];
      float dg = a_val * coax_p_q4_softplus(a_raw + dt_b);
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xFFFFFFFFu, dg, off);
        if (lane >= off) dg += prev;
      }
      float gi = base_cum + dg;
      float bi = coax_p_q4_sigmoid(l_ba_buf.data[gt * l_ba_stride + hv]);
      sh_g[i] = gi;
      sh_b[i] = bi;
      l_wy_buf.data[wbase + 16384 + i] = gi;
      l_wy_buf.data[wbase + 16448 + i] = bi;
      base_cum = __shfl_sync(0xFFFFFFFFu, gi, 31);
    }
  }
  __syncthreads();

  auto mma_16x8x16 = [&](float &c0, float &c1, float &c2, float &c3,
                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                         uint32_t b0, uint32_t b1) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
  };

  int i0 = warp * 16;
  int n_nt = 2 * warp + 2;

  // Step 1A: Intra-chunk K @ K^T on BF16 Tensor Cores -> sh_t (A_strict_lower + I)
  {
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    for (int ks = 0; ks < 4; ks++) {
      int ik_base = ks * 32;
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int idx = p * 128 + tid;
        int r = idx >> 3;
        int u4 = idx & 7;
        float4 kv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + key_dim + hk * 128 + ik_base + u4 * 4]));
        sh_u.b.kb[r * 17 + u4 * 2 + 0] = coax_p_q4_pack2_bf16(kv.x, kv.y);
        sh_u.b.kb[r * 17 + u4 * 2 + 1] = coax_p_q4_pack2_bf16(kv.z, kv.w);
      }
      __syncthreads();

      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int uo = sub * 8;
        uint32_t a0 = sh_u.b.kb[(i0 + g) * 17 + uo + t];
        uint32_t a1 = sh_u.b.kb[(i0 + g + 8) * 17 + uo + t];
        uint32_t a2 = sh_u.b.kb[(i0 + g) * 17 + uo + 4 + t];
        uint32_t a3 = sh_u.b.kb[(i0 + g + 8) * 17 + uo + 4 + t];
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          if (nt < n_nt) {
            int j0 = nt * 8;
            uint32_t b0 = sh_u.b.kb[(j0 + g) * 17 + uo + t];
            uint32_t b1 = sh_u.b.kb[(j0 + g) * 17 + uo + 4 + t];
            mma_16x8x16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }

    for (int idx = tid; idx < 4096; idx += 128) {
      int r = idx >> 6, col = idx & 63;
      sh_t[r * 65 + col] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    int r_lo = i0 + g, r_hi = r_lo + 8;
    float g_lo = sh_g[r_lo], b_lo = sh_b[r_lo];
    float g_hi = sh_g[r_hi], b_hi = sh_b[r_hi];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      if (nt < n_nt) {
        int c0 = nt * 8 + t * 2, c1 = c0 + 1;
        if (c0 < r_lo) sh_t[r_lo * 65 + c0] = b_lo * __expf(g_lo - sh_g[c0]) * acc[nt][0];
        if (c1 < r_lo) sh_t[r_lo * 65 + c1] = b_lo * __expf(g_lo - sh_g[c1]) * acc[nt][1];
        if (c0 < r_hi) sh_t[r_hi * 65 + c0] = b_hi * __expf(g_hi - sh_g[c0]) * acc[nt][2];
        if (c1 < r_hi) sh_t[r_hi * 65 + c1] = b_hi * __expf(g_hi - sh_g[c1]) * acc[nt][3];
      }
    }
    __syncthreads();
  }

  // Step 1B: Intra-chunk Q @ K^T on BF16 Tensor Cores -> wy_buf[4096..8191] (M = CausalDecay * Q K^T)
  {
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    for (int ks = 0; ks < 4; ks++) {
      int ik_base = ks * 32;
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int idx = p * 128 + tid;
        int r = idx >> 3;
        int u4 = idx & 7;
        int64_t row_base = (c_start + r) * l_conv_stride + hk * 128 + ik_base + u4 * 4;
        float4 qv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[row_base]));
        float4 kv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[row_base + key_dim]));
        sh_u.b.qb[r * 17 + u4 * 2 + 0] = coax_p_q4_pack2_bf16(qv.x, qv.y);
        sh_u.b.qb[r * 17 + u4 * 2 + 1] = coax_p_q4_pack2_bf16(qv.z, qv.w);
        sh_u.b.kb[r * 17 + u4 * 2 + 0] = coax_p_q4_pack2_bf16(kv.x, kv.y);
        sh_u.b.kb[r * 17 + u4 * 2 + 1] = coax_p_q4_pack2_bf16(kv.z, kv.w);
      }
      __syncthreads();

      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int uo = sub * 8;
        uint32_t a0 = sh_u.b.qb[(i0 + g) * 17 + uo + t];
        uint32_t a1 = sh_u.b.qb[(i0 + g + 8) * 17 + uo + t];
        uint32_t a2 = sh_u.b.qb[(i0 + g) * 17 + uo + 4 + t];
        uint32_t a3 = sh_u.b.qb[(i0 + g + 8) * 17 + uo + 4 + t];
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          if (nt < n_nt) {
            int j0 = nt * 8;
            uint32_t b0 = sh_u.b.kb[(j0 + g) * 17 + uo + t];
            uint32_t b1 = sh_u.b.kb[(j0 + g) * 17 + uo + 4 + t];
            mma_16x8x16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }

    int r_lo = i0 + g, r_hi = r_lo + 8;
    float g_lo = sh_g[r_lo], g_hi = sh_g[r_hi];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      int c0 = nt * 8 + t * 2, c1 = c0 + 1;
      float v0 = (nt < n_nt && c0 <= r_lo) ? (__expf(g_lo - sh_g[c0]) * acc[nt][0]) : 0.0f;
      float v1 = (nt < n_nt && c1 <= r_lo) ? (__expf(g_lo - sh_g[c1]) * acc[nt][1]) : 0.0f;
      float v2 = (nt < n_nt && c0 <= r_hi) ? (__expf(g_hi - sh_g[c0]) * acc[nt][2]) : 0.0f;
      float v3 = (nt < n_nt && c1 <= r_hi) ? (__expf(g_hi - sh_g[c1]) * acc[nt][3]) : 0.0f;
      __stcs(reinterpret_cast<float2 *>(&l_wy_buf.data[wbase + 4096 + r_lo * 64 + c0]), make_float2(v0, v1));
      __stcs(reinterpret_cast<float2 *>(&l_wy_buf.data[wbase + 4096 + r_hi * 64 + c0]), make_float2(v2, v3));
    }
    __syncthreads();
  }

  // Step 2: 6-step logarithmic block-doubling UT inversion T = (I + A)^{-1} in SMEM (b = 1, 2, 4, 8, 16, 32)
  #pragma unroll
  for (int sb = 0; sb < 6; sb++) {
    int b = 1 << sb;
    int bb = 1 << (2 * sb);
    int total = 32 << sb;
    for (int idx = tid; idx < total; idx += 128) {
      int pair = idx >> (2 * sb);
      int rem  = idx & (bb - 1);
      int i    = rem >> sb;
      int j    = rem & (b - 1);
      int r0   = pair << (sb + 1);
      int r1   = r0 + b;
      float s = 0.0f;
      for (int m = 0; m < b; m++) {
        s = __fmaf_rn(sh_t[(r1 + i) * 65 + (r0 + m)], sh_t[(r0 + m) * 65 + (r0 + j)], s);
      }
      sh_u.tmp[idx] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < total; idx += 128) {
      int pair = idx >> (2 * sb);
      int rem  = idx & (bb - 1);
      int i    = rem >> sb;
      int j    = rem & (b - 1);
      int r0   = pair << (sb + 1);
      int r1   = r0 + b;
      float s = 0.0f;
      int pbase = pair << (2 * sb);
      for (int m = 0; m < b; m++) {
        s = __fmaf_rn(sh_t[(r1 + i) * 65 + (r1 + m)], sh_u.tmp[pbase + (m << sb) + j], s);
      }
      sh_t[(r1 + i) * 65 + (r0 + j)] = -s;
    }
    __syncthreads();
  }

  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 4, c4 = (idx & 15) * 4;
    float4 tv = make_float4(sh_t[r * 65 + c4 + 0], sh_t[r * 65 + c4 + 1], sh_t[r * 65 + c4 + 2], sh_t[r * 65 + c4 + 3]);
    __stcs(reinterpret_cast<float4 *>(&l_wy_buf.data[wbase + r * 64 + c4]), tv);
  }
  if (tid < 64) sh_b[tid] = sh_b[tid] * __expf(sh_g[tid]);
  __syncthreads();

  // Step 3: W_wy[64 x 128] = T[64 x 64] @ (diag(beta * exp(g)) * K)[64 x 128] on BF16 Tensor Cores
  for (int ks = 0; ks < 4; ks++) {
    int ik_base = ks * 32;
    #pragma unroll
    for (int p = 0; p < 4; p++) {
      int idx = p * 128 + tid;
      int r = idx >> 3;
      int u4 = idx & 7;
      float sc = sh_b[r];
      float4 kv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + key_dim + hk * 128 + ik_base + u4 * 4]));
      uint32_t p0 = coax_p_q4_pack2_bf16(kv.x * sc, kv.y * sc);
      uint32_t p1 = coax_p_q4_pack2_bf16(kv.z * sc, kv.w * sc);
      *reinterpret_cast<uint2 *>(&sh_u.kbf[r][u4 * 4]) = make_uint2(p0, p1);
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ct = 0; ct < 4; ct++) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    for (int jb = 0; jb <= warp; jb++) {
      int j0 = jb * 16;
      const float *tr_lo = &sh_t[(i0 + g) * 65 + j0 + t * 2];
      const float *tr_hi = &sh_t[(i0 + g + 8) * 65 + j0 + t * 2];
      uint32_t a0 = coax_p_q4_pack2_bf16(tr_lo[0], tr_lo[1]);
      uint32_t a1 = coax_p_q4_pack2_bf16(tr_hi[0], tr_hi[1]);
      uint32_t a2 = coax_p_q4_pack2_bf16(tr_lo[8], tr_lo[9]);
      uint32_t a3 = coax_p_q4_pack2_bf16(tr_hi[8], tr_hi[9]);
      int r0 = j0 + t * 2, r1 = r0 + 8;
      #pragma unroll
      for (int ct = 0; ct < 4; ct++) {
        int col = ct * 8 + g;
        uint32_t b0 = (uint32_t)sh_u.kbf[r0][col] | ((uint32_t)sh_u.kbf[r0 + 1][col] << 16);
        uint32_t b1 = (uint32_t)sh_u.kbf[r1][col] | ((uint32_t)sh_u.kbf[r1 + 1][col] << 16);
        mma_16x8x16(acc[ct][0], acc[ct][1], acc[ct][2], acc[ct][3], a0, a1, a2, a3, b0, b1);
      }
    }

    int r_lo = i0 + g, r_hi = r_lo + 8;
    #pragma unroll
    for (int ct = 0; ct < 4; ct++) {
      int col0 = ik_base + ct * 8 + t * 2;
      __stcs(reinterpret_cast<float2 *>(&l_wy_buf.data[wbase + 8192 + r_lo * 128 + col0]), make_float2(acc[ct][0], acc[ct][1]));
      __stcs(reinterpret_cast<float2 *>(&l_wy_buf.data[wbase + 8192 + r_hi * 128 + col0]), make_float2(acc[ct][2], acc[ct][3]));
    }
    __syncthreads();
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_gdn_wy_apply64_mma": r"""extern "C" __global__ OA_LB(256, 2) void q4_gdn_wy_apply64_mma(int64_t coax_items, int64_t l_n_k_heads, int64_t l_n_v_heads, int64_t l_n_chunks, int64_t l_conv_stride, coax_v_f32 l_conv_buf, coax_v_f32 l_wy_buf, coax_v_u16 l_state_bf16, coax_v_f32 l_raw_ho_out) {
#if OA_SM90A_ENABLED
  if (l_n_chunks < 0) {
    // Native Hopper sm_90a 2-warpgroup wgmma.m64n32k16.f32.bf16.bf16 WY apply (128 CTAs = 32 V-heads x 4, FP32 register-resident S!)
    int64_t item = (int64_t)blockIdx.x;
    int64_t n_chunks = -l_n_chunks;
    if (item >= coax_items || n_chunks <= 0 || l_conv_stride <= 0 || l_n_v_heads <= 0 || l_n_k_heads == 0) return;
    int tid = (int)threadIdx.x, wg = tid >> 7, wtid = tid & 127, wwarp = wtid >> 5, wlane = wtid & 31;
    int r0_loc = wwarp * 16 + (wlane >> 2), r1_loc = r0_loc + 8, c_base = (wlane & 3) * 2;
    int hv = (int)(item >> 2), jv_cta = (int)(item & 3) * 32;
    int nkh = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
    int hk  = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
    int64_t key_dim = (int64_t)nkh * 128, val_dim = l_n_v_heads * 128;
    int64_t s_head_base = (int64_t)hv * 16384;
    const float inv_sqrt_d = 0.08838834764831845f;

    __shared__ __align__(1024) uint8_t sm_s[2][64 * 64];   // S[0..63,32] & S[64..127,32], SWIZZLE_64B MN-major (8 KiB)
    __shared__ __align__(1024) uint8_t sm_u[64 * 64];      // V or U [64 x 32], SWIZZLE_64B MN-major (4 KiB)
    __shared__ __align__(1024) uint8_t sm_a[2][64 * 128];  // -W, Q, or K^T [64 x 64] x 2, SWIZZLE_128B K-major (16 KiB)
    __shared__ __align__(1024) union {
      uint8_t t[64 * 128];                                 // T or M [64 x 64], SWIZZLE_128B K-major (8 KiB)
      float   red[64][36];                                 // wg1 -> wg0 reduction (9 KiB)
    } sm_tr;
    __shared__ float sh_g[64], sh_b[64], sh_exp_g[64], sh_eg[64];

    auto pack_to_swz64 = [&](uint8_t *dst, const float (&v)[16]) {
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        int sw0 = j ^ ((r0_loc >> 1) & 3), sw1 = j ^ ((r1_loc >> 1) & 3);
        *reinterpret_cast<uint32_t *>(&dst[r0_loc * 64 + sw0 * 16 + c_base * 2]) = oa_sm90_pack_bf16x2(v[j * 4 + 0], v[j * 4 + 1]);
        *reinterpret_cast<uint32_t *>(&dst[r1_loc * 64 + sw1 * 16 + c_base * 2]) = oa_sm90_pack_bf16x2(v[j * 4 + 2], v[j * 4 + 3]);
      }
    };

    // Load initial S into s_reg[16] (wg=0 -> ik 0..63, wg=1 -> ik 64..127) and sm_s[wg]
    float s_reg[16];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int jc0 = jv_cta + j * 8 + c_base;
      int64_t b0 = s_head_base + (int64_t)(wg * 64 + r0_loc) * 128 + jc0;
      int64_t b1 = s_head_base + (int64_t)(wg * 64 + r1_loc) * 128 + jc0;
      s_reg[j * 4 + 0] = __uint_as_float((uint32_t)l_state_bf16.data[b0 + 0] << 16);
      s_reg[j * 4 + 1] = __uint_as_float((uint32_t)l_state_bf16.data[b0 + 1] << 16);
      s_reg[j * 4 + 2] = __uint_as_float((uint32_t)l_state_bf16.data[b1 + 0] << 16);
      s_reg[j * 4 + 3] = __uint_as_float((uint32_t)l_state_bf16.data[b1 + 1] << 16);
    }
    pack_to_swz64(sm_s[wg], s_reg);

    for (int64_t c = 0; c < n_chunks; c++) {
      int64_t wbase   = (c * l_n_v_heads + hv) * 16512LL;
      int64_t c_start = c * 64;
      if (tid < 64) {
        float gv = l_wy_buf.data[wbase + 16384 + tid];
        sh_g[tid] = gv;
        sh_b[tid] = l_wy_buf.data[wbase + 16448 + tid];
        sh_exp_g[tid] = expf(gv);
      }
      __syncthreads();
      if (tid < 64) sh_eg[tid] = expf(sh_g[63] - sh_g[tid]);

      // Load V (scaled by beta) -> sm_u (SWIZZLE_64B MN-major)
      int64_t v_base_col = 2 * key_dim + (int64_t)hv * 128 + jv_cta;
      #pragma unroll
      for (int idx = tid; idx < 64 * 4; idx += 256) {
        int r = idx >> 2, c8 = idx & 3, sw = c8 ^ ((r >> 1) & 3);
        float br = sh_b[r];
        const float4 *vp = reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + v_base_col + c8 * 8]);
        float4 v0 = __ldg(&vp[0]), v1 = __ldg(&vp[1]);
        uint4 pk = make_uint4(oa_sm90_pack_bf16x2(br * v0.x, br * v0.y), oa_sm90_pack_bf16x2(br * v0.z, br * v0.w),
                              oa_sm90_pack_bf16x2(br * v1.x, br * v1.y), oa_sm90_pack_bf16x2(br * v1.z, br * v1.w));
        *reinterpret_cast<uint4 *>(&sm_u[r * 64 + sw * 16]) = pk;
      }
      // Load T (lower-triangular masked) -> sm_tr.t (SWIZZLE_128B K-major)
      #pragma unroll
      for (int idx = tid; idx < 64 * 8; idx += 256) {
        int r = idx >> 3, c8 = idx & 7, sw = c8 ^ (r & 7), col0 = c8 * 8;
        const float4 *tp = reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + r * 64 + col0]);
        float4 t0 = __ldg(&tp[0]), t1 = __ldg(&tp[1]);
        if (col0 + 0 > r) t0.x = 0.f; if (col0 + 1 > r) t0.y = 0.f; if (col0 + 2 > r) t0.z = 0.f; if (col0 + 3 > r) t0.w = 0.f;
        if (col0 + 4 > r) t1.x = 0.f; if (col0 + 5 > r) t1.y = 0.f; if (col0 + 6 > r) t1.z = 0.f; if (col0 + 7 > r) t1.w = 0.f;
        *reinterpret_cast<uint4 *>(&sm_tr.t[r * 128 + sw * 16]) = make_uint4(
          oa_sm90_pack_bf16x2(t0.x, t0.y), oa_sm90_pack_bf16x2(t0.z, t0.w),
          oa_sm90_pack_bf16x2(t1.x, t1.y), oa_sm90_pack_bf16x2(t1.z, t1.w));
      }
      // Load -W -> sm_a[0] (0..63), sm_a[1] (64..127) (SWIZZLE_128B K-major)
      #pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        int r = idx >> 4, c16 = idx & 15, half = c16 >> 3, c8 = c16 & 7, sw = c8 ^ (r & 7);
        const float4 *wp = reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + 8192 + r * 128 + c16 * 8]);
        float4 w0 = __ldg(&wp[0]), w1 = __ldg(&wp[1]);
        *reinterpret_cast<uint4 *>(&sm_a[half][r * 128 + sw * 16]) = make_uint4(
          oa_sm90_pack_bf16x2(-w0.x, -w0.y), oa_sm90_pack_bf16x2(-w0.z, -w0.w),
          oa_sm90_pack_bf16x2(-w1.x, -w1.y), oa_sm90_pack_bf16x2(-w1.z, -w1.w));
      }
      __syncthreads();

      // Step 1: U = T @ V - W @ S (balanced 6 WGMMAs per warpgroup, zero divergence!)
      float acc[16];
      #pragma unroll
      for (int i = 0; i < 16; i++) acc[i] = 0.0f;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      uint64_t dt = oa_sm90_desc_128b_k(sm_tr.t) + (uint64_t)(wg * 4);
      uint64_t da = oa_sm90_desc_128b_k(sm_a[wg]);
      oa_sm90_wgmma_m64n32k16_bf16_nn(acc, dt + 0, oa_sm90_desc_64b_mn(&sm_u[(wg * 2 + 0) * 1024]), 0);
      oa_sm90_wgmma_m64n32k16_bf16_nn(acc, dt + 2, oa_sm90_desc_64b_mn(&sm_u[(wg * 2 + 1) * 1024]), 1);
      #pragma unroll
      for (int ks = 0; ks < 4; ks++) oa_sm90_wgmma_m64n32k16_bf16_nn(acc, da + ks * 2, oa_sm90_desc_64b_mn(&sm_s[wg][ks * 1024]), 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
      if (wg == 1) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int cl = j * 8 + c_base;
          sm_tr.red[r0_loc][cl + 0] = acc[j * 4 + 0]; sm_tr.red[r0_loc][cl + 1] = acc[j * 4 + 1];
          sm_tr.red[r1_loc][cl + 0] = acc[j * 4 + 2]; sm_tr.red[r1_loc][cl + 1] = acc[j * 4 + 3];
        }
      }
      __syncthreads();
      if (wg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int cl = j * 8 + c_base;
          acc[j * 4 + 0] += sm_tr.red[r0_loc][cl + 0]; acc[j * 4 + 1] += sm_tr.red[r0_loc][cl + 1];
          acc[j * 4 + 2] += sm_tr.red[r1_loc][cl + 0]; acc[j * 4 + 3] += sm_tr.red[r1_loc][cl + 1];
        }
        pack_to_swz64(sm_u, acc);
      }
      __syncthreads();

      // Load M (lower-triangular masked) -> sm_tr.t, exp(g)*Q -> sm_a[0..1]
      int64_t q_base_col = (int64_t)hk * 128;
      #pragma unroll
      for (int idx = tid; idx < 64 * 8; idx += 256) {
        int r = idx >> 3, c8 = idx & 7, sw = c8 ^ (r & 7), col0 = c8 * 8;
        const float4 *mp = reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + 4096 + r * 64 + col0]);
        float4 m0 = __ldg(&mp[0]), m1 = __ldg(&mp[1]);
        if (col0 + 0 > r) m0.x = 0.f; if (col0 + 1 > r) m0.y = 0.f; if (col0 + 2 > r) m0.z = 0.f; if (col0 + 3 > r) m0.w = 0.f;
        if (col0 + 4 > r) m1.x = 0.f; if (col0 + 5 > r) m1.y = 0.f; if (col0 + 6 > r) m1.z = 0.f; if (col0 + 7 > r) m1.w = 0.f;
        *reinterpret_cast<uint4 *>(&sm_tr.t[r * 128 + sw * 16]) = make_uint4(
          oa_sm90_pack_bf16x2(m0.x, m0.y), oa_sm90_pack_bf16x2(m0.z, m0.w),
          oa_sm90_pack_bf16x2(m1.x, m1.y), oa_sm90_pack_bf16x2(m1.z, m1.w));
      }
      #pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        int r = idx >> 4, c16 = idx & 15, half = c16 >> 3, c8 = c16 & 7, sw = c8 ^ (r & 7);
        float eg_r = sh_exp_g[r];
        const float4 *qp = reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + q_base_col + c16 * 8]);
        float4 q0 = __ldg(&qp[0]), q1 = __ldg(&qp[1]);
        *reinterpret_cast<uint4 *>(&sm_a[half][r * 128 + sw * 16]) = make_uint4(
          oa_sm90_pack_bf16x2(eg_r * q0.x, eg_r * q0.y), oa_sm90_pack_bf16x2(eg_r * q0.z, eg_r * q0.w),
          oa_sm90_pack_bf16x2(eg_r * q1.x, eg_r * q1.y), oa_sm90_pack_bf16x2(eg_r * q1.z, eg_r * q1.w));
      }
      __syncthreads();

      // Step 2: O = Q @ S + M @ U (balanced 6 WGMMAs per warpgroup, zero divergence!)
      #pragma unroll
      for (int i = 0; i < 16; i++) acc[i] = 0.0f;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      dt = oa_sm90_desc_128b_k(sm_tr.t) + (uint64_t)(wg * 4);
      da = oa_sm90_desc_128b_k(sm_a[wg]);
      oa_sm90_wgmma_m64n32k16_bf16_nn(acc, dt + 0, oa_sm90_desc_64b_mn(&sm_u[(wg * 2 + 0) * 1024]), 0);
      oa_sm90_wgmma_m64n32k16_bf16_nn(acc, dt + 2, oa_sm90_desc_64b_mn(&sm_u[(wg * 2 + 1) * 1024]), 1);
      #pragma unroll
      for (int ks = 0; ks < 4; ks++) oa_sm90_wgmma_m64n32k16_bf16_nn(acc, da + ks * 2, oa_sm90_desc_64b_mn(&sm_s[wg][ks * 1024]), 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      __syncthreads();
      if (wg == 1) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int cl = j * 8 + c_base;
          sm_tr.red[r0_loc][cl + 0] = acc[j * 4 + 0]; sm_tr.red[r0_loc][cl + 1] = acc[j * 4 + 1];
          sm_tr.red[r1_loc][cl + 0] = acc[j * 4 + 2]; sm_tr.red[r1_loc][cl + 1] = acc[j * 4 + 3];
        }
      }
      __syncthreads();
      if (wg == 0) {
        int64_t o_lo = (c_start + r0_loc) * val_dim + (int64_t)hv * 128 + jv_cta;
        int64_t o_hi = (c_start + r1_loc) * val_dim + (int64_t)hv * 128 + jv_cta;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int cl = j * 8 + c_base;
          l_raw_ho_out.data[o_lo + cl + 0] = (acc[j * 4 + 0] + sm_tr.red[r0_loc][cl + 0]) * inv_sqrt_d;
          l_raw_ho_out.data[o_lo + cl + 1] = (acc[j * 4 + 1] + sm_tr.red[r0_loc][cl + 1]) * inv_sqrt_d;
          l_raw_ho_out.data[o_hi + cl + 0] = (acc[j * 4 + 2] + sm_tr.red[r1_loc][cl + 0]) * inv_sqrt_d;
          l_raw_ho_out.data[o_hi + cl + 1] = (acc[j * 4 + 3] + sm_tr.red[r1_loc][cl + 1]) * inv_sqrt_d;
        }
      }

      // Step 3: Load (eg * K)^T -> sm_a[0..1] (SWIZZLE_128B K-major, rows = ik, cols = j) & update S
      int64_t k_base_col = key_dim + (int64_t)hk * 128;
      #pragma unroll
      for (int idx = tid; idx < 64 * 32; idx += 256) {
        int j_tok = idx >> 5, ik4 = (idx & 31) * 4;
        float eg_j = sh_eg[j_tok];
        float4 kf = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + j_tok) * l_conv_stride + k_base_col + ik4]));
        int half = ik4 >> 6, ik_loc = ik4 & 63, c8 = j_tok >> 3, sub_j = j_tok & 7;
        uint32_t b01 = oa_sm90_pack_bf16x2(eg_j * kf.x, eg_j * kf.y);
        uint32_t b23 = oa_sm90_pack_bf16x2(eg_j * kf.z, eg_j * kf.w);
        *reinterpret_cast<uint16_t *>(&sm_a[half][(ik_loc + 0) * 128 + (c8 ^ ((ik_loc + 0) & 7)) * 16 + sub_j * 2]) = (uint16_t)(b01 & 0xFFFFu);
        *reinterpret_cast<uint16_t *>(&sm_a[half][(ik_loc + 1) * 128 + (c8 ^ ((ik_loc + 1) & 7)) * 16 + sub_j * 2]) = (uint16_t)(b01 >> 16);
        *reinterpret_cast<uint16_t *>(&sm_a[half][(ik_loc + 2) * 128 + (c8 ^ ((ik_loc + 2) & 7)) * 16 + sub_j * 2]) = (uint16_t)(b23 & 0xFFFFu);
        *reinterpret_cast<uint16_t *>(&sm_a[half][(ik_loc + 3) * 128 + (c8 ^ ((ik_loc + 3) & 7)) * 16 + sub_j * 2]) = (uint16_t)(b23 >> 16);
      }
      __syncthreads();
      float exp_gend = sh_exp_g[63];
      #pragma unroll
      for (int i = 0; i < 16; i++) s_reg[i] *= exp_gend;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      da = oa_sm90_desc_128b_k(sm_a[wg]);
      #pragma unroll
      for (int ks = 0; ks < 4; ks++) oa_sm90_wgmma_m64n32k16_bf16_nn(s_reg, da + ks * 2, oa_sm90_desc_64b_mn(&sm_u[ks * 1024]), 1);
      asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (c + 1 < n_chunks) {
        pack_to_swz64(sm_s[wg], s_reg);
      }
    }

    // Store final BF16 state back to l_state_bf16
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int jc0 = jv_cta + j * 8 + c_base;
      int64_t b0 = s_head_base + (int64_t)(wg * 64 + r0_loc) * 128 + jc0;
      int64_t b1 = s_head_base + (int64_t)(wg * 64 + r1_loc) * 128 + jc0;
      uint32_t p0 = oa_sm90_pack_bf16x2(s_reg[j * 4 + 0], s_reg[j * 4 + 1]);
      uint32_t p1 = oa_sm90_pack_bf16x2(s_reg[j * 4 + 2], s_reg[j * 4 + 3]);
      l_state_bf16.data[b0 + 0] = (uint16_t)(p0 & 0xFFFFu); l_state_bf16.data[b0 + 1] = (uint16_t)(p0 >> 16);
      l_state_bf16.data[b1 + 0] = (uint16_t)(p1 & 0xFFFFu); l_state_bf16.data[b1 + 1] = (uint16_t)(p1 >> 16);
    }
    return;
  }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t item = (int64_t)blockIdx.x;
  int wide32 = (l_n_chunks < 0) ? 1 : 0;
  int64_t n_chunks = wide32 ? -l_n_chunks : l_n_chunks;
  if (item >= coax_items || n_chunks <= 0 || l_conv_stride <= 0 || l_n_v_heads <= 0 || l_n_k_heads == 0) return;
  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g    = lane >> 2;
  int t    = lane & 3;

  int hv     = wide32 ? (int)(item >> 2) : (int)(item >> 3);
  int jv_cta = wide32 ? ((int)(item & 3) * 32) : ((int)(item & 7) * 16);
  int w_jv   = wide32 ? (warp & 3) : (warp & 1);
  int w_m    = wide32 ? (warp >> 2) : (warp >> 1);
  int nkh    = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
  int hk     = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
  int64_t key_dim = (int64_t)nkh * 128;
  int64_t val_dim = l_n_v_heads * 128;
  int64_t s_head_base = (int64_t)hv * 16384;
  const float inv_sqrt_d = 0.08838834764831845f;

  __shared__ float sh_g[64];
  __shared__ float sh_b[64];
  __shared__ float sh_eg[64];
  __shared__ float sh_exp_g[64];
  __shared__ float sh_w_all[8 * 16 * 9];
  __shared__ __align__(8) uint16_t sh_v[64][36];
  __shared__ uint32_t sh_t64[64][34];
  __shared__ uint32_t sh_ub[4][4][32][2];
  __shared__ __align__(16) union {
    uint32_t m128[64][66];
    uint16_t k[64][132];
    uint32_t sb[4][8][32][2];
  } sh_big;
  float *sh_w = sh_w_all + warp * (16 * 9);

  auto mma_16x8x16 = [&](float &c0, float &c1, float &c2, float &c3,
                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                         uint32_t b0, uint32_t b1) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
  };

  int jv = jv_cta + w_jv * 8 + g;
  uint32_t sb[8][2];
  auto get_sb = [&](int k_idx, uint32_t &s0, uint32_t &s1) {
    s0 = 0u; s1 = 0u;
    #pragma unroll
    for (int kbi = 0; kbi < 8; kbi++) {
      if (kbi == k_idx) { s0 = sb[kbi][0]; s1 = sb[kbi][1]; }
    }
  };
  auto set_sb = [&](int k_idx, uint32_t s0, uint32_t s1) {
    #pragma unroll
    for (int kbi = 0; kbi < 8; kbi++) {
      if (kbi == k_idx) { sb[kbi][0] = s0; sb[kbi][1] = s1; }
    }
  };
  #pragma unroll
  for (int kb = 0; kb < 8; kb++) {
    int ik_lo = kb * 16 + t * 2;
    int ik_hi = ik_lo + 8;
    int64_t b_lo = s_head_base + (int64_t)ik_lo * 128 + jv;
    int64_t b_hi = s_head_base + (int64_t)ik_hi * 128 + jv;
    sb[kb][0] = (uint32_t)l_state_bf16.data[b_lo] | ((uint32_t)l_state_bf16.data[b_lo + 128] << 16);
    sb[kb][1] = (uint32_t)l_state_bf16.data[b_hi] | ((uint32_t)l_state_bf16.data[b_hi + 128] << 16);
  }

  for (int64_t c = 0; c < n_chunks; c++) {
    int64_t wbase   = (c * l_n_v_heads + hv) * 16512LL;
    int64_t c_start = c * 64;
    if (tid < 64) {
      float gv = l_wy_buf.data[wbase + 16384 + tid];
      sh_g[tid] = gv;
      sh_b[tid] = l_wy_buf.data[wbase + 16448 + tid];
      sh_exp_g[tid] = expf(gv);
    }
    __syncthreads();
    if (tid < 64) sh_eg[tid] = expf(sh_g[63] - sh_g[tid]);
    int64_t v_base_col = 2 * key_dim + (int64_t)hv * 128 + jv_cta;
    int v_c4_cnt = wide32 ? 8 : 4;
    for (int idx = tid; idx < 64 * v_c4_cnt; idx += 256) {
      int r = wide32 ? (idx >> 3) : (idx >> 2);
      int c4 = (idx & (v_c4_cnt - 1)) * 4;
      float br = sh_b[r];
      float4 vf = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + v_base_col + c4]));
      *reinterpret_cast<uint32_t *>(&sh_v[r][c4 + 0]) = coax_p_q4_pack2_bf16(br * vf.x, br * vf.y);
      *reinterpret_cast<uint32_t *>(&sh_v[r][c4 + 2]) = coax_p_q4_pack2_bf16(br * vf.z, br * vf.w);
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      int r = idx >> 4, c4 = (idx & 15) * 4;
      float4 tf = __ldg(reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + r * 64 + c4]));
      sh_t64[r][(c4 >> 1) + 0] = coax_p_q4_pack2_bf16(tf.x, tf.y);
      sh_t64[r][(c4 >> 1) + 1] = coax_p_q4_pack2_bf16(tf.z, tf.w);
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 256) {
      int r = idx >> 5, c4 = (idx & 31) * 4;
      float4 wf = __ldg(reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + 8192 + r * 128 + c4]));
      sh_big.m128[r][(c4 >> 1) + 0] = coax_p_q4_pack2_bf16(-wf.x, -wf.y);
      sh_big.m128[r][(c4 >> 1) + 1] = coax_p_q4_pack2_bf16(-wf.z, -wf.w);
    }
    __syncthreads();

    int jv_loc = w_jv * 8 + g;
    uint32_t vb[4][2];
    #pragma unroll
    for (int jb = 0; jb < 4; jb++) {
      int j_lo = jb * 16 + t * 2, j_hi = j_lo + 8;
      vb[jb][0] = (uint32_t)sh_v[j_lo][jv_loc] | ((uint32_t)sh_v[j_lo + 1][jv_loc] << 16);
      vb[jb][1] = (uint32_t)sh_v[j_hi][jv_loc] | ((uint32_t)sh_v[j_hi + 1][jv_loc] << 16);
    }

    int n_msub = wide32 ? 2 : 1;
    for (int m_sub = 0; m_sub < n_msub; m_sub++) {
      int mt = wide32 ? (w_m * 2 + m_sub) : w_m, i0 = mt * 16;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      #pragma unroll
      for (int jb = 0; jb < 4; jb++) {
        if (jb <= mt) {
          int u_col = jb * 8 + t;
          mma_16x8x16(c0, c1, c2, c3, sh_t64[i0 + g][u_col], sh_t64[i0 + g + 8][u_col], sh_t64[i0 + g][u_col + 4], sh_t64[i0 + g + 8][u_col + 4], vb[jb][0], vb[jb][1]);
        }
      }
      #pragma unroll
      for (int kb = 0; kb < 8; kb++) {
        int u_col = kb * 8 + t;
        mma_16x8x16(c0, c1, c2, c3, sh_big.m128[i0 + g][u_col], sh_big.m128[i0 + g + 8][u_col], sh_big.m128[i0 + g][u_col + 4], sh_big.m128[i0 + g + 8][u_col + 4], sb[kb][0], sb[kb][1]);
      }
      sh_w[g * 9 + t * 2 + 0] = c0; sh_w[g * 9 + t * 2 + 1] = c1;
      sh_w[(g + 8) * 9 + t * 2 + 0] = c2; sh_w[(g + 8) * 9 + t * 2 + 1] = c3;
      __syncwarp();
      sh_ub[w_jv][mt][lane][0] = coax_p_q4_pack2_bf16(sh_w[(t * 2 + 0) * 9 + g], sh_w[(t * 2 + 1) * 9 + g]);
      sh_ub[w_jv][mt][lane][1] = coax_p_q4_pack2_bf16(sh_w[(t * 2 + 8) * 9 + g], sh_w[(t * 2 + 9) * 9 + g]);
      __syncwarp();
    }
    __syncthreads();

    int64_t q_base_col = (int64_t)hk * 128;
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      int r = idx >> 4, c4 = (idx & 15) * 4;
      float4 mf = __ldg(reinterpret_cast<const float4 *>(&l_wy_buf.data[wbase + 4096 + r * 64 + c4]));
      sh_t64[r][(c4 >> 1) + 0] = coax_p_q4_pack2_bf16(mf.x, mf.y);
      sh_t64[r][(c4 >> 1) + 1] = coax_p_q4_pack2_bf16(mf.z, mf.w);
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 256) {
      int r = idx >> 5, c4 = (idx & 31) * 4;
      float eg_r = sh_exp_g[r];
      float4 qf = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + q_base_col + c4]));
      sh_big.m128[r][(c4 >> 1) + 0] = coax_p_q4_pack2_bf16(eg_r * qf.x, eg_r * qf.y);
      sh_big.m128[r][(c4 >> 1) + 1] = coax_p_q4_pack2_bf16(eg_r * qf.z, eg_r * qf.w);
    }
    __syncthreads();

    for (int m_sub = 0; m_sub < n_msub; m_sub++) {
      int mt = wide32 ? (w_m * 2 + m_sub) : w_m, i0 = mt * 16;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      #pragma unroll
      for (int kb = 0; kb < 8; kb++) {
        int u_col = kb * 8 + t;
        mma_16x8x16(c0, c1, c2, c3, sh_big.m128[i0 + g][u_col], sh_big.m128[i0 + g + 8][u_col], sh_big.m128[i0 + g][u_col + 4], sh_big.m128[i0 + g + 8][u_col + 4], sb[kb][0], sb[kb][1]);
      }
      #pragma unroll
      for (int jb = 0; jb < 4; jb++) {
        if (jb <= mt) {
          int u_col = jb * 8 + t;
          mma_16x8x16(c0, c1, c2, c3, sh_t64[i0 + g][u_col], sh_t64[i0 + g + 8][u_col], sh_t64[i0 + g][u_col + 4], sh_t64[i0 + g + 8][u_col + 4], sh_ub[w_jv][jb][lane][0], sh_ub[w_jv][jb][lane][1]);
        }
      }
      int jv0 = jv_cta + w_jv * 8 + t * 2;
      int64_t o_lo = (c_start + i0 + g) * val_dim + (int64_t)hv * 128 + jv0;
      int64_t o_hi = (c_start + i0 + g + 8) * val_dim + (int64_t)hv * 128 + jv0;
      l_raw_ho_out.data[o_lo + 0] = c0 * inv_sqrt_d; l_raw_ho_out.data[o_lo + 1] = c1 * inv_sqrt_d;
      l_raw_ho_out.data[o_hi + 0] = c2 * inv_sqrt_d; l_raw_ho_out.data[o_hi + 1] = c3 * inv_sqrt_d;
    }
    __syncthreads();

    int64_t k_base_col = key_dim + (int64_t)hk * 128;
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 256) {
      int r = idx >> 5, c4 = (idx & 31) * 4;
      float eg_r = sh_eg[r];
      float4 kf = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[(c_start + r) * l_conv_stride + k_base_col + c4]));
      *reinterpret_cast<uint32_t *>(&sh_big.k[r][c4 + 0]) = coax_p_q4_pack2_bf16(eg_r * kf.x, eg_r * kf.y);
      *reinterpret_cast<uint32_t *>(&sh_big.k[r][c4 + 2]) = coax_p_q4_pack2_bf16(eg_r * kf.z, eg_r * kf.w);
    }
    __syncthreads();
    float exp_gend = sh_exp_g[63];
    int kl_cnt = wide32 ? 4 : 2;
    for (int kl = 0; kl < kl_cnt; kl++) {
      int kb = w_m * kl_cnt + kl, k_lo = kb * 16 + g, k_hi = k_lo + 8;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      #pragma unroll
      for (int jb = 0; jb < 4; jb++) {
        int ja0 = jb * 16 + t * 2;
        uint32_t a0 = (uint32_t)sh_big.k[ja0][k_lo]     | ((uint32_t)sh_big.k[ja0 + 1][k_lo] << 16);
        uint32_t a1 = (uint32_t)sh_big.k[ja0][k_hi]     | ((uint32_t)sh_big.k[ja0 + 1][k_hi] << 16);
        uint32_t a2 = (uint32_t)sh_big.k[ja0 + 8][k_lo] | ((uint32_t)sh_big.k[ja0 + 9][k_lo] << 16);
        uint32_t a3 = (uint32_t)sh_big.k[ja0 + 8][k_hi] | ((uint32_t)sh_big.k[ja0 + 9][k_hi] << 16);
        mma_16x8x16(c0, c1, c2, c3, a0, a1, a2, a3, sh_ub[w_jv][jb][lane][0], sh_ub[w_jv][jb][lane][1]);
      }
      sh_w[g * 9 + t * 2 + 0] = c0; sh_w[g * 9 + t * 2 + 1] = c1;
      sh_w[(g + 8) * 9 + t * 2 + 0] = c2; sh_w[(g + 8) * 9 + t * 2 + 1] = c3;
      __syncwarp();
      uint32_t old0 = 0u, old1 = 0u;
      get_sb(kb, old0, old1);
      float s00 = __uint_as_float(old0 << 16), s01 = __uint_as_float(old0 & 0xFFFF0000u);
      float s10 = __uint_as_float(old1 << 16), s11 = __uint_as_float(old1 & 0xFFFF0000u);
      set_sb(kb,
             coax_p_q4_pack2_bf16(exp_gend * s00 + sh_w[(t * 2 + 0) * 9 + g], exp_gend * s01 + sh_w[(t * 2 + 1) * 9 + g]),
             coax_p_q4_pack2_bf16(exp_gend * s10 + sh_w[(t * 2 + 8) * 9 + g], exp_gend * s11 + sh_w[(t * 2 + 9) * 9 + g]));
      __syncwarp();
    }
    __syncthreads();
    if (c + 1 < n_chunks) {
      for (int kl = 0; kl < kl_cnt; kl++) {
        int kb = w_m * kl_cnt + kl;
        uint32_t s0 = 0u, s1 = 0u;
        get_sb(kb, s0, s1);
        sh_big.sb[w_jv][kb][lane][0] = s0; sh_big.sb[w_jv][kb][lane][1] = s1;
      }
      __syncthreads();
      #pragma unroll
      for (int kb = 0; kb < 8; kb++) {
        if ((wide32 ? (kb >> 2) : (kb >> 1)) != w_m) { sb[kb][0] = sh_big.sb[w_jv][kb][lane][0]; sb[kb][1] = sh_big.sb[w_jv][kb][lane][1]; }
      }
      __syncthreads();
    }
  }

  int kl_cnt = wide32 ? 4 : 2;
  for (int kl = 0; kl < kl_cnt; kl++) {
    int kb = w_m * kl_cnt + kl, ik_lo = kb * 16 + t * 2, ik_hi = ik_lo + 8;
    uint32_t s0 = 0u, s1 = 0u;
    get_sb(kb, s0, s1);
    int64_t b_lo = s_head_base + (int64_t)ik_lo * 128 + jv, b_hi = s_head_base + (int64_t)ik_hi * 128 + jv;
    l_state_bf16.data[b_lo] = (uint16_t)(s0 & 0xFFFFu); l_state_bf16.data[b_lo + 128] = (uint16_t)(s0 >> 16);
    l_state_bf16.data[b_hi] = (uint16_t)(s1 & 0xFFFFu); l_state_bf16.data[b_hi + 128] = (uint16_t)(s1 >> 16);
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_ple_conv_batched": r"""extern "C" __global__ OA_LB(128, 8) void q4_ple_conv_batched(int64_t coax_items, int64_t l_n_slots, int64_t l_hc_dim, coax_v_f32 l_norm_all, coax_v_f32 l_w_conv, coax_v_u64 l_hist_ptrs, coax_v_f32 l_hist_pool, coax_v_f32 l_res_in, coax_v_f32 l_gated, coax_v_f32 l_res_out) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t ctiles = (l_hc_dim + 127) >> 7;
  if (item >= coax_items || ctiles <= 0) return;
  int slot = (int)(item / ctiles);
  int ct   = (int)(item % ctiles);
  int ch   = ct * 128 + (int)threadIdx.x;
  if (slot >= (int)l_n_slots || ch >= (int)l_hc_dim) return;
  float *hp = oa_slot_ptr<float>(l_hist_ptrs.data, l_hist_pool.data, l_hist_pool.count, slot) + ch * 9;
  float h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3], h4 = hp[4], h5 = hp[5], h6 = hp[6], h7 = hp[7], h8 = hp[8];
  int64_t idx = (int64_t)slot * l_hc_dim + ch;
  float x_cur = l_norm_all.data[idx];
  const float *wc = l_w_conv.data + ch * 4;
  float acc = __fmaf_rn(wc[3], x_cur, __fmaf_rn(wc[2], h6, __fmaf_rn(wc[1], h3, wc[0] * h0)));
  l_res_out.data[idx] = l_res_in.data[idx] + l_gated.data[idx] + coax_p_q4_silu(acc);
  hp[0] = h1; hp[1] = h2; hp[2] = h3; hp[3] = h4; hp[4] = h5; hp[5] = h6; hp[6] = h7; hp[7] = h8; hp[8] = x_cur;
}""",

"q4_gdn_conv_l2_batched": r"""extern "C" __global__ OA_LB(32, 16) void q4_gdn_conv_l2_batched(int64_t coax_items, int64_t l_n_slots, int64_t l_qkv_stride, float l_eps, coax_v_f32 l_qkv_in, coax_v_f32 l_w_conv, coax_v_u64 l_hist_ptrs, coax_v_f32 l_hist_pool, coax_v_f32 l_conv_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  int slot = (int)(item >> 6);
  int h_id = (int)(item & 63);
  if (slot >= (int)l_n_slots) return;
  int lane = (int)threadIdx.x;
  int c0   = h_id * 128 + lane * 4;
  float *hp = oa_slot_ptr<float>(l_hist_ptrs.data, l_hist_pool.data, l_hist_pool.count, slot) + c0 * 3;
  const float *wc = l_w_conv.data + c0 * 4;
  const float *xp = l_qkv_in.data + (int64_t)slot * l_qkv_stride + c0;
  float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
  float v0 = coax_p_q4_silu(wc[0] * hp[0] + wc[1] * hp[1] + wc[2] * hp[2] + wc[3] * x0);
  float v1 = coax_p_q4_silu(wc[4] * hp[3] + wc[5] * hp[4] + wc[6] * hp[5] + wc[7] * x1);
  float v2 = coax_p_q4_silu(wc[8] * hp[6] + wc[9] * hp[7] + wc[10] * hp[8] + wc[11] * x2);
  float v3 = coax_p_q4_silu(wc[12] * hp[9] + wc[13] * hp[10] + wc[14] * hp[11] + wc[15] * x3);
  hp[0] = hp[1]; hp[1] = hp[2]; hp[2] = x0;
  hp[3] = hp[4]; hp[4] = hp[5]; hp[5] = x1;
  hp[6] = hp[7]; hp[7] = hp[8]; hp[8] = x2;
  hp[9] = hp[10]; hp[10] = hp[11]; hp[11] = x3;
  float inv = 1.0f;
  if (h_id < 32) {
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    inv = rsqrtf(ss + l_eps);
  }
  float *co = l_conv_out.data + (int64_t)slot * 8192 + c0;
  co[0] = v0 * inv; co[1] = v1 * inv; co[2] = v2 * inv; co[3] = v3 * inv;
}""",

"q4_gdn_step_batched_bf16": r"""extern "C" __global__ OA_LB(128, 2) void q4_gdn_step_batched_bf16(int64_t coax_items, int64_t l_n_slots, int64_t l_n_k_heads, int64_t l_n_v_heads, int64_t l_conv_stride, int64_t l_ba_stride, int64_t l_alpha_off, int64_t l_has_split_alpha, int64_t l_use_bf16, coax_v_f32 l_conv_buf, coax_v_f32 l_ba_buf, coax_v_f32 l_alpha_buf, coax_v_f32 l_ssm_a, coax_v_f32 l_ssm_dt_bias, coax_v_u64 l_state_ptrs, coax_v_u16 l_state_bf16_pool, coax_v_f32 l_state_f32_pool, coax_v_f32 l_raw_ho_out) {
  if (l_n_slots < 0 && l_use_bf16 != 0) {
    int n_slots = (int)(-l_n_slots);
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items || l_n_v_heads <= 0 || l_n_k_heads == 0) return;
    int slot = (int)(item / l_n_v_heads);
    int hv   = (int)(item % l_n_v_heads);
    if (slot >= n_slots) return;
    int nkh = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
    int hk  = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
    int64_t key_dim = (int64_t)nkh * 128, val_dim = l_n_v_heads * 128;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int jv0 = lane * 4, ik_base = warp * 32;
    int64_t cb = (int64_t)slot * l_conv_stride;

    __shared__ float sh_q[128], sh_k[128], sh_red[4][128];
    sh_q[tid] = __ldg(&l_conv_buf.data[cb + hk * 128 + tid]);
    sh_k[tid] = __ldg(&l_conv_buf.data[cb + key_dim + hk * 128 + tid]);
    float dec = 0.0f, b_val = 0.0f;
    if (tid == 0) {
      float a_raw = l_ba_buf.data[(int64_t)slot * l_ba_stride + l_alpha_off + hv];
      dec   = expf(__ldg(&l_ssm_a.data[hv]) * coax_p_q4_softplus(a_raw + __ldg(&l_ssm_dt_bias.data[hv])));
      b_val = coax_p_q4_sigmoid(l_ba_buf.data[(int64_t)slot * l_ba_stride + hv]);
      sh_red[0][0] = dec; sh_red[0][1] = b_val;
    }
    __syncthreads();
    dec = sh_red[0][0]; b_val = sh_red[0][1];
    __syncthreads();

    uint16_t *st_bf = reinterpret_cast<uint16_t *>(l_state_ptrs.data[slot]) + (int64_t)hv * 16384;
    uint2 s_reg[32];
    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
      int ik = ik_base + r;
      uint2 b2 = *reinterpret_cast<const uint2 *>(&st_bf[ik * 128 + jv0]);
      s_reg[r] = b2;
      float kv = sh_k[ik] * dec;
      sk0 = __fmaf_rn(__uint_as_float((b2.x & 0xFFFFu) << 16), kv, sk0);
      sk1 = __fmaf_rn(__uint_as_float(b2.x & 0xFFFF0000u),     kv, sk1);
      sk2 = __fmaf_rn(__uint_as_float((b2.y & 0xFFFFu) << 16), kv, sk2);
      sk3 = __fmaf_rn(__uint_as_float(b2.y & 0xFFFF0000u),     kv, sk3);
    }
    *reinterpret_cast<float4 *>(&sh_red[warp][jv0]) = make_float4(sk0, sk1, sk2, sk3);
    __syncthreads();

    float4 vv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + 2 * key_dim + hv * 128 + jv0]));
    float4 t0 = *reinterpret_cast<const float4 *>(&sh_red[0][jv0]);
    float4 t1 = *reinterpret_cast<const float4 *>(&sh_red[1][jv0]);
    float4 t2 = *reinterpret_cast<const float4 *>(&sh_red[2][jv0]);
    float4 t3 = *reinterpret_cast<const float4 *>(&sh_red[3][jv0]);
    float dv0 = (vv.x - ((t0.x + t1.x) + (t2.x + t3.x))) * b_val;
    float dv1 = (vv.y - ((t0.y + t1.y) + (t2.y + t3.y))) * b_val;
    float dv2 = (vv.z - ((t0.z + t1.z) + (t2.z + t3.z))) * b_val;
    float dv3 = (vv.w - ((t0.w + t1.w) + (t2.w + t3.w))) * b_val;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
      int ik = ik_base + r;
      uint2 b2 = s_reg[r];
      float kv = sh_k[ik], qv = sh_q[ik];
      float n0 = __fmaf_rn(dv0, kv, __uint_as_float((b2.x & 0xFFFFu) << 16) * dec);
      float n1 = __fmaf_rn(dv1, kv, __uint_as_float(b2.x & 0xFFFF0000u)     * dec);
      float n2 = __fmaf_rn(dv2, kv, __uint_as_float((b2.y & 0xFFFFu) << 16) * dec);
      float n3 = __fmaf_rn(dv3, kv, __uint_as_float(b2.y & 0xFFFF0000u)     * dec);
      o0 = __fmaf_rn(n0, qv, o0); o1 = __fmaf_rn(n1, qv, o1);
      o2 = __fmaf_rn(n2, qv, o2); o3 = __fmaf_rn(n3, qv, o3);
      *reinterpret_cast<uint2 *>(&st_bf[ik * 128 + jv0]) = make_uint2(coax_p_q4_pack2_bf16(n0, n1), coax_p_q4_pack2_bf16(n2, n3));
    }
    __syncthreads();
    *reinterpret_cast<float4 *>(&sh_red[warp][jv0]) = make_float4(o0, o1, o2, o3);
    __syncthreads();

    const float inv_sqrt_d = 0.08838834764831845f;
    float ho = ((sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid])) * inv_sqrt_d;
    if (l_state_f32_pool.count == 128 && l_has_split_alpha >= 4096) {
      float sq = ho * ho;
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
      if (lane == 0) sh_red[0][warp] = sq;
      __syncthreads();
      float rms = rsqrtf(((sh_red[0][0] + sh_red[0][1]) + (sh_red[0][2] + sh_red[0][3])) * (1.0f / 128.0f) + 1e-6f);
      float zv  = l_alpha_buf.data[(int64_t)slot * l_has_split_alpha + hv * 128 + tid];
      ho = (ho * rms * __ldg(&l_state_f32_pool.data[tid])) * coax_p_q4_sigmoid(zv);
    }
    l_raw_ho_out.data[(int64_t)slot * val_dim + hv * 128 + tid] = ho;
    return;
  }
  int64_t item = (int64_t)blockIdx.x;
  int64_t tiles_per_slot = l_n_v_heads * 8;
  if (item >= coax_items || tiles_per_slot <= 0 || l_n_k_heads == 0) return;
  int slot = (int)(item / tiles_per_slot);
  int rem  = (int)(item % tiles_per_slot);
  if (slot >= (int)l_n_slots) return;
  int hv     = rem >> 3;
  int jv_cta = (rem & 7) * 16;
  int nkh    = (l_n_k_heads < 0) ? (int)(-l_n_k_heads) : (int)l_n_k_heads;
  int hk     = (l_n_k_heads < 0) ? ((hv * nkh) / (int)l_n_v_heads) : (hv % nkh);
  int64_t key_dim = (int64_t)nkh * 128;
  int64_t val_dim = l_n_v_heads * 128;
  const float inv_sqrt_d = 0.08838834764831845f;

  int tid  = (int)threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int jv0  = jv_cta + warp * 4;
  int ik0  = lane * 4;
  int64_t sb = (int64_t)hv * 16384 + ik0 * 128 + jv0;
  int64_t cb = (int64_t)slot * l_conv_stride;

  float4 qv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + hk * 128 + ik0]));
  float4 kv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + key_dim + hk * 128 + ik0]));
  float4 vv = __ldg(reinterpret_cast<const float4 *>(&l_conv_buf.data[cb + 2 * key_dim + hv * 128 + jv0]));
  float dec = 0.0f, b_val = 0.0f;
  if (lane == 0) {
    float a_raw = (l_has_split_alpha != 0) ? l_alpha_buf.data[(int64_t)slot * l_n_v_heads + hv]
                                           : l_ba_buf.data[(int64_t)slot * l_ba_stride + l_alpha_off + hv];
    dec   = expf(__ldg(&l_ssm_a.data[hv]) * coax_p_q4_softplus(a_raw + __ldg(&l_ssm_dt_bias.data[hv])));
    b_val = coax_p_q4_sigmoid(l_ba_buf.data[(int64_t)slot * l_ba_stride + hv]);
  }
  dec   = __shfl_sync(0xFFFFFFFFu, dec, 0);
  b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);

  auto wsum = [&](float x) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, m);
    return x;
  };

  float s00, s01, s02, s03, s10, s11, s12, s13, s20, s21, s22, s23, s30, s31, s32, s33;
  uint16_t *st_bf = nullptr;
  float    *st_f32 = nullptr;
  if (l_use_bf16 != 0) {
    st_bf = oa_slot_ptr<uint16_t>(l_state_ptrs.data, l_state_bf16_pool.data, l_state_bf16_pool.count, slot) + sb;
    uint2 b0 = *reinterpret_cast<const uint2 *>(&st_bf[0 * 128]);
    uint2 b1 = *reinterpret_cast<const uint2 *>(&st_bf[1 * 128]);
    uint2 b2 = *reinterpret_cast<const uint2 *>(&st_bf[2 * 128]);
    uint2 b3 = *reinterpret_cast<const uint2 *>(&st_bf[3 * 128]);
    s00 = __uint_as_float((b0.x & 0xFFFFu) << 16); s01 = __uint_as_float(b0.x & 0xFFFF0000u);
    s02 = __uint_as_float((b0.y & 0xFFFFu) << 16); s03 = __uint_as_float(b0.y & 0xFFFF0000u);
    s10 = __uint_as_float((b1.x & 0xFFFFu) << 16); s11 = __uint_as_float(b1.x & 0xFFFF0000u);
    s12 = __uint_as_float((b1.y & 0xFFFFu) << 16); s13 = __uint_as_float(b1.y & 0xFFFF0000u);
    s20 = __uint_as_float((b2.x & 0xFFFFu) << 16); s21 = __uint_as_float(b2.x & 0xFFFF0000u);
    s22 = __uint_as_float((b2.y & 0xFFFFu) << 16); s23 = __uint_as_float(b2.y & 0xFFFF0000u);
    s30 = __uint_as_float((b3.x & 0xFFFFu) << 16); s31 = __uint_as_float(b3.x & 0xFFFF0000u);
    s32 = __uint_as_float((b3.y & 0xFFFFu) << 16); s33 = __uint_as_float(b3.y & 0xFFFF0000u);
  } else {
    st_f32 = oa_slot_ptr<float>(l_state_ptrs.data, l_state_f32_pool.data, l_state_f32_pool.count, slot) + sb;
    float4 f0 = *reinterpret_cast<const float4 *>(&st_f32[0 * 128]);
    float4 f1 = *reinterpret_cast<const float4 *>(&st_f32[1 * 128]);
    float4 f2 = *reinterpret_cast<const float4 *>(&st_f32[2 * 128]);
    float4 f3 = *reinterpret_cast<const float4 *>(&st_f32[3 * 128]);
    s00 = f0.x; s01 = f0.y; s02 = f0.z; s03 = f0.w;
    s10 = f1.x; s11 = f1.y; s12 = f1.z; s13 = f1.w;
    s20 = f2.x; s21 = f2.y; s22 = f2.z; s23 = f2.w;
    s30 = f3.x; s31 = f3.y; s32 = f3.z; s33 = f3.w;
  }

  s00 *= dec; s01 *= dec; s02 *= dec; s03 *= dec;
  s10 *= dec; s11 *= dec; s12 *= dec; s13 *= dec;
  s20 *= dec; s21 *= dec; s22 *= dec; s23 *= dec;
  s30 *= dec; s31 *= dec; s32 *= dec; s33 *= dec;

  float sk0 = wsum(s00 * kv.x + s10 * kv.y + s20 * kv.z + s30 * kv.w);
  float sk1 = wsum(s01 * kv.x + s11 * kv.y + s21 * kv.z + s31 * kv.w);
  float sk2 = wsum(s02 * kv.x + s12 * kv.y + s22 * kv.z + s32 * kv.w);
  float sk3 = wsum(s03 * kv.x + s13 * kv.y + s23 * kv.z + s33 * kv.w);

  float dv0 = (vv.x - sk0) * b_val;
  float dv1 = (vv.y - sk1) * b_val;
  float dv2 = (vv.z - sk2) * b_val;
  float dv3 = (vv.w - sk3) * b_val;

  s00 += dv0 * kv.x; s01 += dv1 * kv.x; s02 += dv2 * kv.x; s03 += dv3 * kv.x;
  s10 += dv0 * kv.y; s11 += dv1 * kv.y; s12 += dv2 * kv.y; s13 += dv3 * kv.y;
  s20 += dv0 * kv.z; s21 += dv1 * kv.z; s22 += dv2 * kv.z; s23 += dv3 * kv.z;
  s30 += dv0 * kv.w; s31 += dv1 * kv.w; s32 += dv2 * kv.w; s33 += dv3 * kv.w;

  float o0 = wsum(s00 * qv.x + s10 * qv.y + s20 * qv.z + s30 * qv.w) * inv_sqrt_d;
  float o1 = wsum(s01 * qv.x + s11 * qv.y + s21 * qv.z + s31 * qv.w) * inv_sqrt_d;
  float o2 = wsum(s02 * qv.x + s12 * qv.y + s22 * qv.z + s32 * qv.w) * inv_sqrt_d;
  float o3 = wsum(s03 * qv.x + s13 * qv.y + s23 * qv.z + s33 * qv.w) * inv_sqrt_d;

  if (l_use_bf16 != 0) {
    *reinterpret_cast<uint2 *>(&st_bf[0 * 128]) = make_uint2(coax_p_q4_pack2_bf16(s00, s01), coax_p_q4_pack2_bf16(s02, s03));
    *reinterpret_cast<uint2 *>(&st_bf[1 * 128]) = make_uint2(coax_p_q4_pack2_bf16(s10, s11), coax_p_q4_pack2_bf16(s12, s13));
    *reinterpret_cast<uint2 *>(&st_bf[2 * 128]) = make_uint2(coax_p_q4_pack2_bf16(s20, s21), coax_p_q4_pack2_bf16(s22, s23));
    *reinterpret_cast<uint2 *>(&st_bf[3 * 128]) = make_uint2(coax_p_q4_pack2_bf16(s30, s31), coax_p_q4_pack2_bf16(s32, s33));
  } else {
    *reinterpret_cast<float4 *>(&st_f32[0 * 128]) = make_float4(s00, s01, s02, s03);
    *reinterpret_cast<float4 *>(&st_f32[1 * 128]) = make_float4(s10, s11, s12, s13);
    *reinterpret_cast<float4 *>(&st_f32[2 * 128]) = make_float4(s20, s21, s22, s23);
    *reinterpret_cast<float4 *>(&st_f32[3 * 128]) = make_float4(s30, s31, s32, s33);
  }
  if (lane == 0) {
    *reinterpret_cast<float4 *>(&l_raw_ho_out.data[(int64_t)slot * val_dim + hv * 128 + jv0]) = make_float4(o0, o1, o2, o3);
  }
}""",

"q4_attn_prep_qkv_batched": r"""extern "C" __global__ OA_LB(256, 4) void q4_attn_prep_qkv_batched(int64_t coax_items, int64_t l_n_slots, int64_t l_n_head, int64_t l_n_head_kv, int64_t l_head_dim, int64_t l_rope_dim, int64_t l_s1, int64_t l_s2, float l_freq_base, float l_eps, int64_t l_q_stride, int64_t l_k_stride, int64_t l_k_off, int64_t l_v_stride, int64_t l_v_off, int64_t l_kv_mode, coax_v_f32 l_q_in, coax_v_f32 l_k_in, coax_v_f32 l_v_in, coax_v_f32 l_q_norm_w, coax_v_f32 l_k_norm_w, coax_v_s32 l_slot_past, coax_v_s32 l_pos3d, coax_v_f32 l_q_out, coax_v_f32 l_gate_out, coax_v_u64 l_k_ptrs, coax_v_u64 l_v_ptrs, coax_v_u16 l_k_pool, coax_v_u16 l_v_pool) {
  __shared__ uint64_t sh_zero_ptrs[128];
  int64_t total_h = l_n_head + l_n_head_kv;
  if (l_k_pool.count == 0 && total_h > 0 && (int64_t)blockIdx.x < coax_items) {
    int slot = (int)((int64_t)blockIdx.x / total_h);
    if (threadIdx.x < 128) sh_zero_ptrs[threadIdx.x] = 0ULL;
    __syncthreads();
    if (slot < (int)l_n_slots && slot < 128) {
      l_k_pool.data = reinterpret_cast<uint16_t *>(l_k_ptrs.data[slot]);
      l_k_pool.count = INT64_C(1073741824);
      l_v_pool.data = reinterpret_cast<uint16_t *>(l_v_ptrs.data[slot]);
      l_v_pool.count = INT64_C(1073741824);
      l_k_ptrs.data = sh_zero_ptrs;
      l_k_ptrs.count = 128;
      l_v_ptrs.data = sh_zero_ptrs;
      l_v_ptrs.count = 128;
    }
  }
  __ORIGINAL_BODY__
}""",

"q4_qsa_store_pool_batched": r"""extern "C" __global__ OA_LB(128, 8) void q4_qsa_store_pool_batched(int64_t coax_items, int64_t l_n_slots, int64_t l_idx_dim, int64_t l_rope_dim, int64_t l_s1, int64_t l_s2, float l_freq_base, float l_eps, int64_t l_write_pos, coax_v_f32 l_k_raw_in, coax_v_f32 l_k_norm_w, coax_v_s32 l_slot_past, coax_v_s32 l_pos3d, coax_v_u64 l_raw_ptrs, coax_v_u64 l_cpos_ptrs, coax_v_u64 l_pool_ptrs, coax_v_u16 l_raw_pool, coax_v_s32 l_cpos_pool, coax_v_u16 l_kpool_pool) {
  __shared__ uint64_t sh_zero_ptrs[128];
  if (l_raw_pool.count == 0 && (int64_t)blockIdx.x < coax_items) {
    int slot = (int)blockIdx.x;
    sh_zero_ptrs[threadIdx.x] = 0ULL;
    __syncthreads();
    if (slot < (int)l_n_slots && slot < 128) {
      l_raw_pool.data   = reinterpret_cast<uint16_t *>(l_raw_ptrs.data[slot]);
      l_raw_pool.count  = INT64_C(1073741824);
      l_cpos_pool.data  = reinterpret_cast<int32_t *>(l_cpos_ptrs.data[slot]);
      l_cpos_pool.count = INT64_C(1073741824);
      l_kpool_pool.data = reinterpret_cast<uint16_t *>(l_pool_ptrs.data[slot]);
      l_kpool_pool.count = INT64_C(1073741824);
      l_raw_ptrs.data   = sh_zero_ptrs; l_raw_ptrs.count  = 128;
      l_cpos_ptrs.data  = sh_zero_ptrs; l_cpos_ptrs.count = 128;
      l_pool_ptrs.data  = sh_zero_ptrs; l_pool_ptrs.count = 128;
    }
  }
  __ORIGINAL_BODY__
}""",

"q4_qsa_paged_decode_batched": r"""extern "C" __global__ OA_LB(256, 2) void q4_qsa_paged_decode_batched(int64_t coax_items, int64_t l_n_slots, int64_t l_n_head, int64_t l_n_head_kv, int64_t l_head_dim, int64_t l_n_splits, int64_t l_sel_stride, int64_t l_kv_mode, coax_v_f32 l_q_in, coax_v_u64 l_k_ptrs, coax_v_u64 l_v_ptrs, coax_v_u16 l_k_pool, coax_v_u16 l_v_pool, coax_v_s32 l_slot_past, coax_v_s32 l_slot_dense, coax_v_s32 l_sel_indices, coax_v_s32 l_sel_counts, coax_v_f32 l_sk_max, coax_v_f32 l_sk_sum, coax_v_f32 l_sk_out) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_n_splits <= 0 || l_n_head_kv <= 0 || l_head_dim <= 0 || l_head_dim > 256) return;
  int sp   = (int)(item % l_n_splits);
  int64_t th = item / l_n_splits;
  int slot = (int)(th / l_n_head_kv);
  int hkv  = (int)(th % l_n_head_kv);
  if (slot >= (int)l_n_slots) return;

  int tid  = (int)threadIdx.x;
  int gh   = tid >> 5;
  int lane = tid & 31;
  int gqa  = (int)(l_n_head / l_n_head_kv);
  int hd   = (int)l_head_dim;
  float scale = rsqrtf((float)hd);

  int past_len   = (int)l_slot_past.data[slot];
  int dense_flag = (int)l_slot_dense.data[slot];
  int raw_cnt    = (dense_flag != 0) ? -(past_len + 1) : (int)l_sel_counts.data[slot];
  int dense      = (raw_cnt < 0) ? 1 : 0;
  int total_sel  = (raw_cnt < 0) ? -raw_cnt : raw_cnt;
  int per_split  = (total_sel + (int)l_n_splits - 1) / (int)l_n_splits;
  int s_start    = sp * per_split;
  int s_end      = (s_start + per_split < total_sel) ? (s_start + per_split) : total_sel;
  int64_t sel_base = (int64_t)slot * l_sel_stride;
  int n_blks     = hd >> 5;

  const uint16_t *k_cache = oa_slot_ptr<const uint16_t>(l_k_ptrs.data, l_k_pool.data, l_k_pool.count, slot);
  const uint16_t *v_cache = oa_slot_ptr<const uint16_t>(l_v_ptrs.data, l_v_pool.data, l_v_pool.count, slot);

  float q_reg[8];
  float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int hq = hkv * gqa + gh;
  int64_t q_base = ((int64_t)slot * l_n_head + hq) * hd;
  #pragma unroll
  for (int k = 0; k < 8; k++) {
    int d = lane * 8 + k;
    q_reg[k] = (gh < gqa && d < hd) ? (l_q_in.data[q_base + d] * scale) : 0.0f;
  }

  float m_cur = -1.0e30f;
  float l_cur = 0.0f;
  __shared__ float kv_sh[256];

  for (int idx = s_start; idx < s_end; idx++) {
    int cell = dense ? idx : (int)l_sel_indices.data[sel_base + idx];
    float kv_val = 0.0f;
    if (tid < hd && cell >= 0) {
      if (l_kv_mode == 0) {
        kv_val = coax_p_q4_fp16((uint32_t)k_cache[((int64_t)cell * l_n_head_kv + hkv) * hd + tid]);
      } else if (l_kv_mode == 1) {
        int blk = tid >> 5, ln = tid & 31;
        int64_t b_u16 = (((int64_t)cell * l_n_head_kv + hkv) * n_blks + blk) * 17;
        float dk = coax_p_q4_fp16((uint32_t)k_cache[b_u16]);
        uint32_t wk = (uint32_t)k_cache[b_u16 + 1 + (ln >> 1)];
        int8_t sb8 = (int8_t)(((ln & 1) == 0) ? (wk & 0xFFu) : ((wk >> 8) & 0xFFu));
        kv_val = dk * (float)sb8;
      } else {
        int blk = tid >> 5, ln = tid & 31;
        int64_t b_u16 = (((int64_t)cell * l_n_head_kv + hkv) * n_blks + blk) * 9;
        float dk = coax_p_q4_fp16((uint32_t)k_cache[b_u16]);
        uint32_t wk = (uint32_t)k_cache[b_u16 + 1 + (ln >> 2)];
        int nib = (int)((wk >> ((ln & 3) * 4)) & 15u) - 8;
        kv_val = dk * (float)nib;
      }
    }
    kv_sh[tid] = kv_val;
    __syncthreads();

    float alpha = 0.0f, beta = 0.0f;
    if (gh < gqa) {
      float s = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int d = lane * 8 + k;
        if (d < hd) s = __fmaf_rn(q_reg[k], kv_sh[d], s);
      }
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, m);
      float m_new = fmaxf(m_cur, s);
      alpha = (m_cur <= -0.5e30f) ? 0.0f : expf(m_cur - m_new);
      beta  = expf(s - m_new);
      m_cur = m_new;
      l_cur = l_cur * alpha + beta;
    }
    __syncthreads();

    float vv = 0.0f;
    if (tid < hd && cell >= 0) {
      if (l_kv_mode == 0) {
        vv = coax_p_q4_fp16((uint32_t)v_cache[((int64_t)cell * l_n_head_kv + hkv) * hd + tid]);
      } else if (l_kv_mode == 1) {
        int blk = tid >> 5, ln = tid & 31;
        int64_t b_u16 = (((int64_t)cell * l_n_head_kv + hkv) * n_blks + blk) * 17;
        float dv = coax_p_q4_fp16((uint32_t)v_cache[b_u16]);
        uint32_t wv = (uint32_t)v_cache[b_u16 + 1 + (ln >> 1)];
        int8_t sb8 = (int8_t)(((ln & 1) == 0) ? (wv & 0xFFu) : ((wv >> 8) & 0xFFu));
        vv = dv * (float)sb8;
      } else {
        int blk = tid >> 5, ln = tid & 31;
        int64_t b_u16 = (((int64_t)cell * l_n_head_kv + hkv) * n_blks + blk) * 9;
        float dv = coax_p_q4_fp16((uint32_t)v_cache[b_u16]);
        uint32_t wv = (uint32_t)v_cache[b_u16 + 1 + (ln >> 2)];
        int nib = (int)((wv >> ((ln & 3) * 4)) & 15u) - 8;
        vv = dv * (float)nib;
      }
    }
    kv_sh[tid] = vv;
    __syncthreads();

    if (gh < gqa) {
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int d = lane * 8 + k;
        if (d < hd) o_reg[k] = __fmaf_rn(beta, kv_sh[d], o_reg[k] * alpha);
      }
    }
    __syncthreads();
  }

  if (gh < gqa) {
    int64_t out_item = ((int64_t)slot * l_n_head + hq) * l_n_splits + sp;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      int d = lane * 8 + k;
      if (d < hd) l_sk_out.data[out_item * hd + d] = o_reg[k];
    }
    if (lane == 0) {
      l_sk_max.data[out_item] = m_cur;
      l_sk_sum.data[out_item] = l_cur;
    }
  }
}""",

"q4_moe_gu_q4_dp4a": r"""static __device__ __forceinline__ float oa_q4k_f16_to_f32(uint16_t h) {
  float r;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}
static __device__ __forceinline__ float oa_q4k_dm_sum_q(uint32_t dm) {
  int16_t hi = (int16_t)(dm >> 16);
  return (float)hi;
}
static __device__ __forceinline__ uint32_t oa_q4k_round_s8_u32(float v) {
  int ri = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
  if (ri > 127) ri = 127;
  else if (ri < -127) ri = -127;
  return ((uint32_t)(ri + 256)) & 255u;
}
static __device__ __forceinline__ uint16_t oa_q4k_f32_to_fp16(float x) {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h) : "f"(x));
  return h;
}
static __device__ __forceinline__ uint32_t oa_q4k_swar_q4_0_s8x4(uint32_t wd32, uint32_t sh) {
  uint32_t u = ((wd32 >> sh) & 0x0f0f0f0fu) ^ 0x08080808u;
  return u | (((u >> 3) & 0x01010101u) * 0xf0u);
}
static __device__ __forceinline__ float oa_q4k_silu(float x) {
  float s = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
  return x * s;
}
extern "C" __global__ OA_LB(256, 2) void q4_moe_gu_q4_dp4a(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_merged_gu, int64_t l_quant_q8, int64_t l_qtype, int64_t l_row_bytes, coax_v_u16 l_gate_exps, coax_v_u16 l_up_exps, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_gather_tok, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_f32 l_swiglu_out, coax_v_u32 l_h_qs_out, coax_v_u32 l_h_dm_out) {
  const int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  const int tid = (int)threadIdx.x;
  if (l_x_dm.data[0] == 0xffffffffu) {
    if (item == 0 && l_quant_q8 != 0 && tid == 0) l_h_dm_out.data[0] = 0xffffffffu;
    return;
  }
  const int64_t rtiles = (l_n_ff_exp + 31) >> 5;
  const int64_t act_idx = item / rtiles;
  const int64_t rt = item % rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;

  __shared__ uint32_t sh_xqs[2048];
  __shared__ float sh_xdm[256];
  __shared__ float sh_xsq[256];
  __shared__ float sh_out[128];

  const uint32_t pack = __ldg(&l_active_exp.data[act_idx]);
  const int64_t exp_id = (int64_t)(pack >> 20);
  const int64_t off    = (int64_t)((pack >> 6) & 16383u);
  const int ce_raw     = (int)(pack & 63u);
  const int ce         = (ce_raw <= 1) ? 1 : ((ce_raw <= 8) ? ce_raw : 8);
  const int tchunks    = (ce + 3) >> 2;
  const int64_t row0   = rt * 32;
  const int bpr        = (int)(l_n_embd >> 5);
  const int steps      = (int)(l_n_embd >> 8);
  const int64_t r_hw_stride = l_row_bytes >> 1;
  const int64_t exp_rows_g  = l_merged_gu ? (2 * l_n_ff_exp) : l_n_ff_exp;
  const int use_sh_x   = (bpr <= 64);
  const int64_t rbpr   = l_n_ff_exp >> 5;
  const int sg         = tid >> 5;
  const int lane       = tid & 31;
  const int is         = lane >> 2;
  const int sub4       = lane & 3;
  const uint4 *xqs4    = reinterpret_cast<const uint4 *>(l_x_qs.data);
  uint4 *sh_xqs4       = reinterpret_cast<uint4 *>(sh_xqs);

  for (int tc = 0; tc < tchunks; tc++) {
    const int tk0 = tc * 4;
    const int nt  = (tk0 + 4 <= ce) ? 4 : (ce - tk0);
    if (use_sh_x) {
      const int tk_d  = tid >> 6;
      const int blk_d = tid & 63;
      float dv = 0.0f, sqv = 0.0f;
      if (tk_d < nt && blk_d < bpr) {
        int64_t ti_d = (int64_t)__ldg(&l_gather_tok.data[off + tk0 + tk_d]);
        uint32_t dm_v = __ldg(&l_x_dm.data[ti_d * bpr + blk_d]);
        dv  = oa_q4k_f16_to_f32((uint16_t)(dm_v & 0xffffu));
        sqv = oa_q4k_dm_sum_q(dm_v);
      }
      sh_xdm[tid] = dv;
      sh_xsq[tid] = sqv;
      if (tid < 128) sh_out[tid] = 0.0f;
      const int qcnt4 = bpr * 2;
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        int idx4 = tid + k * 256;
        int tk_q = idx4 >> 7;
        int rem4 = idx4 & 127;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tk_q < nt && rem4 < qcnt4) {
          int64_t ti_q = (int64_t)__ldg(&l_gather_tok.data[off + tk0 + tk_q]);
          qv = __ldg(&xqs4[ti_q * qcnt4 + rem4]);
        }
        sh_xqs4[idx4] = qv;
      }
      __syncthreads();
    }

    int64_t ti_reg[4];
    #pragma unroll
    for (int tk = 0; tk < 4; tk++) {
      ti_reg[tk] = (tk < nt) ? (int64_t)__ldg(&l_gather_tok.data[off + tk0 + tk]) : 0;
    }

    #pragma unroll 1
    for (int dr = 0; dr < 4; dr++) {
      const int64_t rr = row0 + sg * 4 + dr;
      float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f, gs3 = 0.0f;
      #pragma unroll 1
      for (int pass = 0; pass < 2; pass++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (rr < l_n_ff_exp) {
          const uint16_t *w_sel = (pass == 0 || l_merged_gu != 0) ? l_gate_exps.data : l_up_exps.data;
          const int64_t row_idx = (pass == 0)
            ? (exp_id * exp_rows_g + rr)
            : (l_merged_gu ? (exp_id * exp_rows_g + l_n_ff_exp + rr) : (exp_id * l_n_ff_exp + rr));
          const uint16_t *row_u16 = w_sel + row_idx * r_hw_stride;
          if (l_qtype == 12) {
            const uint32_t sh = (uint32_t)((is & 1) << 2);
            const int q_u32_off = 4 + ((is >> 1) << 3) + (sub4 << 1);
            const int aligned16 = ((((uintptr_t)row_u16) & 15u) == 0u) && ((l_row_bytes & 15) == 0);
            for (int st = 0; st < steps; st++) {
              uint32_t h0, h1, h2, h3, w0, w1;
              if (aligned16) {
                const uint32_t *sb32 = reinterpret_cast<const uint32_t *>(row_u16 + st * 72);
                uint32_t hdr = (lane < 4) ? __ldg(&sb32[lane]) : 0u;
                h0 = __shfl_sync(0xffffffffu, hdr, 0);
                h1 = __shfl_sync(0xffffffffu, hdr, 1);
                h2 = __shfl_sync(0xffffffffu, hdr, 2);
                h3 = __shfl_sync(0xffffffffu, hdr, 3);
                uint2 qv = __ldg(reinterpret_cast<const uint2 *>(sb32 + q_u32_off));
                w0 = (qv.x >> sh) & 0x0f0f0f0fu;
                w1 = (qv.y >> sh) & 0x0f0f0f0fu;
              } else {
                const uint16_t *sb16 = row_u16 + st * 72;
                h0 = (uint32_t)__ldg(&sb16[0]) | ((uint32_t)__ldg(&sb16[1]) << 16);
                h1 = (uint32_t)__ldg(&sb16[2]) | ((uint32_t)__ldg(&sb16[3]) << 16);
                h2 = (uint32_t)__ldg(&sb16[4]) | ((uint32_t)__ldg(&sb16[5]) << 16);
                h3 = (uint32_t)__ldg(&sb16[6]) | ((uint32_t)__ldg(&sb16[7]) << 16);
                int qr = 8 + ((is >> 1) << 4) + (sub4 << 2);
                uint32_t raw0 = (uint32_t)__ldg(&sb16[qr])     | ((uint32_t)__ldg(&sb16[qr + 1]) << 16);
                uint32_t raw1 = (uint32_t)__ldg(&sb16[qr + 2]) | ((uint32_t)__ldg(&sb16[qr + 3]) << 16);
                w0 = (raw0 >> sh) & 0x0f0f0f0fu;
                w1 = (raw1 >> sh) & 0x0f0f0f0fu;
              }
              const float d    = oa_q4k_f16_to_f32((uint16_t)(h0 & 0xffffu));
              const float dmin = oa_q4k_f16_to_f32((uint16_t)(h0 >> 16));
              uint32_t sc, mn;
              if (is < 4) {
                sc = (h1 >> (is * 8)) & 63u;
                mn = (h2 >> (is * 8)) & 63u;
              } else {
                int j = is - 4;
                uint32_t b3 = (h3 >> (j * 8)) & 0xffu;
                uint32_t b1 = (h1 >> (j * 8)) & 0xffu;
                uint32_t b2 = (h2 >> (j * 8)) & 0xffu;
                sc = (b3 & 15u) | (((b1 >> 6) & 3u) << 4);
                mn = (b3 >> 4)  | (((b2 >> 6) & 3u) << 4);
              }
              const float dl   = d * (float)sc;
              const float ml_q = dmin * (float)mn * 0.25f;
              const int blk_l  = st * 8 + is;
              if (use_sh_x) {
                const int sq_o = blk_l * 8 + sub4 * 2;
                int dp0 = __dp4a((int)w1, (int)sh_xqs[sq_o + 1], __dp4a((int)w0, (int)sh_xqs[sq_o], 0));
                a0 += sh_xdm[blk_l] * (dl * (float)dp0 - ml_q * sh_xsq[blk_l]);
                if (nt > 1) {
                  int dp1 = __dp4a((int)w1, (int)sh_xqs[512 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[512 + sq_o], 0));
                  a1 += sh_xdm[64 + blk_l] * (dl * (float)dp1 - ml_q * sh_xsq[64 + blk_l]);
                }
                if (nt > 2) {
                  int dp2 = __dp4a((int)w1, (int)sh_xqs[1024 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[1024 + sq_o], 0));
                  a2 += sh_xdm[128 + blk_l] * (dl * (float)dp2 - ml_q * sh_xsq[128 + blk_l]);
                }
                if (nt > 3) {
                  int dp3 = __dp4a((int)w1, (int)sh_xqs[1536 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[1536 + sq_o], 0));
                  a3 += sh_xdm[192 + blk_l] * (dl * (float)dp3 - ml_q * sh_xsq[192 + blk_l]);
                }
              } else {
                for (int tk = 0; tk < nt; tk++) {
                  int64_t xb = ti_reg[tk] * bpr + blk_l;
                  uint32_t dm = __ldg(&l_x_dm.data[xb]);
                  float dx = oa_q4k_f16_to_f32((uint16_t)(dm & 0xffffu));
                  int64_t xq_o = xb * 8 + sub4 * 2;
                  int dp = __dp4a((int)w1, (int)__ldg(&l_x_qs.data[xq_o + 1]), __dp4a((int)w0, (int)__ldg(&l_x_qs.data[xq_o]), 0));
                  float s = dx * (dl * (float)dp - ml_q * oa_q4k_dm_sum_q(dm));
                  if (tk == 0) a0 += s; else if (tk == 1) a1 += s; else if (tk == 2) a2 += s; else a3 += s;
                }
              }
            }
          } else {
            const int q_rel = 1 + (sub4 & 1) * 4;
            const uint32_t sh = (uint32_t)((sub4 >> 1) << 2);
            for (int st = 0; st < steps; st++) {
              const int blk_l = st * 8 + is;
              const uint16_t *b16 = row_u16 + blk_l * 9;
              const float dw = oa_q4k_f16_to_f32(__ldg(&b16[0]));
              uint32_t raw0 = (uint32_t)__ldg(&b16[q_rel])     | ((uint32_t)__ldg(&b16[q_rel + 1]) << 16);
              uint32_t raw1 = (uint32_t)__ldg(&b16[q_rel + 2]) | ((uint32_t)__ldg(&b16[q_rel + 3]) << 16);
              uint32_t w0 = oa_q4k_swar_q4_0_s8x4(raw0, sh);
              uint32_t w1 = oa_q4k_swar_q4_0_s8x4(raw1, sh);
              if (use_sh_x) {
                const int sq_o = blk_l * 8 + sub4 * 2;
                int dp0 = __dp4a((int)w1, (int)sh_xqs[sq_o + 1], __dp4a((int)w0, (int)sh_xqs[sq_o], 0));
                a0 += (dw * sh_xdm[blk_l]) * (float)dp0;
                if (nt > 1) {
                  int dp1 = __dp4a((int)w1, (int)sh_xqs[512 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[512 + sq_o], 0));
                  a1 += (dw * sh_xdm[64 + blk_l]) * (float)dp1;
                }
                if (nt > 2) {
                  int dp2 = __dp4a((int)w1, (int)sh_xqs[1024 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[1024 + sq_o], 0));
                  a2 += (dw * sh_xdm[128 + blk_l]) * (float)dp2;
                }
                if (nt > 3) {
                  int dp3 = __dp4a((int)w1, (int)sh_xqs[1536 + sq_o + 1], __dp4a((int)w0, (int)sh_xqs[1536 + sq_o], 0));
                  a3 += (dw * sh_xdm[192 + blk_l]) * (float)dp3;
                }
              } else {
                for (int tk = 0; tk < nt; tk++) {
                  int64_t xb = ti_reg[tk] * bpr + blk_l;
                  float dx = oa_q4k_f16_to_f32((uint16_t)(__ldg(&l_x_dm.data[xb]) & 0xffffu));
                  int64_t xq_o = xb * 8 + sub4 * 2;
                  int dp = __dp4a((int)w1, (int)__ldg(&l_x_qs.data[xq_o + 1]), __dp4a((int)w0, (int)__ldg(&l_x_qs.data[xq_o]), 0));
                  float s = (dw * dx) * (float)dp;
                  if (tk == 0) a0 += s; else if (tk == 1) a1 += s; else if (tk == 2) a2 += s; else a3 += s;
                }
              }
            }
          }
        }
        #pragma unroll
        for (int tk = 0; tk < 4; tk++) {
          if (tk < nt) {
            float v = (tk == 0) ? a0 : ((tk == 1) ? a1 : ((tk == 2) ? a2 : a3));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (pass == 0) {
              float sl = oa_q4k_silu(v);
              if (tk == 0) gs0 = sl; else if (tk == 1) gs1 = sl; else if (tk == 2) gs2 = sl; else gs3 = sl;
            } else if (lane == 0 && rr < l_n_ff_exp) {
              float gsv = (tk == 0) ? gs0 : ((tk == 1) ? gs1 : ((tk == 2) ? gs2 : gs3));
              float mv = gsv * v;
              l_swiglu_out.data[(off + tk0 + tk) * l_n_ff_exp + rr] = mv;
              sh_out[(sg * 4 + dr) * 4 + tk] = mv;
            }
          }
        }
      }
    }

    if (l_quant_q8 != 0 && (l_n_ff_exp & 31) == 0) {
      __syncthreads();
      const int tk  = tid >> 3;
      const int sub = tid & 7;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (tk < nt && rt < rbpr) {
        v0 = sh_out[(sub * 4 + 0) * 4 + tk];
        v1 = sh_out[(sub * 4 + 1) * 4 + tk];
        v2 = sh_out[(sub * 4 + 2) * 4 + tk];
        v3 = sh_out[(sub * 4 + 3) * 4 + tk];
      }
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      uint16_t d16 = oa_q4k_f32_to_fp16(m * (1.0f / 127.0f));
      float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
      uint32_t qw = oa_q4k_round_s8_u32(v0 * inv_d)
                  | (oa_q4k_round_s8_u32(v1 * inv_d) << 8)
                  | (oa_q4k_round_s8_u32(v2 * inv_d) << 16)
                  | (oa_q4k_round_s8_u32(v3 * inv_d) << 24);
      if (tk < nt && rt < rbpr) {
        int64_t gblk = (off + tk0 + tk) * rbpr + rt;
        l_h_qs_out.data[gblk * 8 + sub] = qw;
      }
      int sq = __dp4a((int)qw, 0x01010101, 0);
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      if (sub == 0 && tk < nt && rt < rbpr) {
        int64_t gblk = (off + tk0 + tk) * rbpr + rt;
        l_h_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xffffu) << 16);
      }
    }
    if (tc + 1 < tchunks) __syncthreads();
  }
}""",

"q4_moe_dn_q4_dp4a": r"""extern "C" __global__ OA_LB(256, 2) void q4_moe_dn_q4_dp4a(int64_t coax_items, int64_t l_n_embd, int64_t l_n_ff_exp, int64_t l_qtype, int64_t l_row_bytes, coax_v_u16 l_down_exps, coax_v_u32 l_active_exp, coax_v_s32 l_n_active_in, coax_v_u32 l_scatter_slot, coax_v_u32 l_h_qs, coax_v_u32 l_h_dm, coax_v_f32 l_moe_slot_out) {
  if (l_h_dm.data[0] == 0xffffffffu) return;
  const int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  const int64_t rtiles = (l_n_embd + 31) >> 5;
  const int64_t act_idx = item / rtiles;
  const int64_t rt = item % rtiles;
  if (act_idx >= (int64_t)l_n_active_in.data[0]) return;

  __shared__ uint32_t sh_hqs[1024];
  __shared__ float sh_hdm[128];
  __shared__ float sh_hsq[128];

  const int tid        = (int)threadIdx.x;
  const uint32_t pack  = __ldg(&l_active_exp.data[act_idx]);
  const int64_t exp_id = (int64_t)(pack >> 20);
  const int64_t off    = (int64_t)((pack >> 6) & 16383u);
  const int ce_raw     = (int)(pack & 63u);
  const int ce         = (ce_raw <= 1) ? 1 : ((ce_raw <= 8) ? ce_raw : 8);
  const int64_t row0   = rt * 32;
  const int bpr        = (int)(l_n_ff_exp >> 5);
  const int steps      = (int)(l_n_ff_exp >> 8);
  const int64_t r_hw_stride = l_row_bytes >> 1;
  const int use_sh_h   = (bpr <= 16);

  if (use_sh_h) {
    const int tot_dm  = ce * bpr;
    const int tot_qs4 = tot_dm * 2;
    if (tid < tot_dm) {
      uint32_t dm_v = __ldg(&l_h_dm.data[off * bpr + tid]);
      sh_hdm[tid] = oa_q4k_f16_to_f32((uint16_t)(dm_v & 0xffffu));
      sh_hsq[tid] = oa_q4k_dm_sum_q(dm_v);
    }
    const uint4 *hqs4 = reinterpret_cast<const uint4 *>(l_h_qs.data + off * bpr * 8);
    uint4 *sh_hqs4    = reinterpret_cast<uint4 *>(sh_hqs);
    if (tid < 256) {
      sh_hqs4[tid] = (tid < tot_qs4) ? __ldg(&hqs4[tid]) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
  }

  const int sg   = tid >> 5;
  const int lane = tid & 31;
  const int is   = lane >> 2;
  const int sub4 = lane & 3;

  #pragma unroll 1
  for (int dr = 0; dr < 4; dr++) {
    const int64_t rr = row0 + sg * 4 + dr;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (rr < l_n_embd) {
      const uint16_t *row_u16 = l_down_exps.data + (exp_id * l_n_embd + rr) * r_hw_stride;
      if (l_qtype == 12) {
        const uint32_t sh = (uint32_t)((is & 1) << 2);
        const int q_u32_off = 4 + ((is >> 1) << 3) + (sub4 << 1);
        const int aligned16 = ((((uintptr_t)row_u16) & 15u) == 0u) && ((l_row_bytes & 15) == 0);
        for (int st = 0; st < steps; st++) {
          uint32_t h0, h1, h2, h3, w0, w1;
          if (aligned16) {
            const uint32_t *sb32 = reinterpret_cast<const uint32_t *>(row_u16 + st * 72);
            uint32_t hdr = (lane < 4) ? __ldg(&sb32[lane]) : 0u;
            h0 = __shfl_sync(0xffffffffu, hdr, 0);
            h1 = __shfl_sync(0xffffffffu, hdr, 1);
            h2 = __shfl_sync(0xffffffffu, hdr, 2);
            h3 = __shfl_sync(0xffffffffu, hdr, 3);
            uint2 qv = __ldg(reinterpret_cast<const uint2 *>(sb32 + q_u32_off));
            w0 = (qv.x >> sh) & 0x0f0f0f0fu;
            w1 = (qv.y >> sh) & 0x0f0f0f0fu;
          } else {
            const uint16_t *sb16 = row_u16 + st * 72;
            h0 = (uint32_t)__ldg(&sb16[0]) | ((uint32_t)__ldg(&sb16[1]) << 16);
            h1 = (uint32_t)__ldg(&sb16[2]) | ((uint32_t)__ldg(&sb16[3]) << 16);
            h2 = (uint32_t)__ldg(&sb16[4]) | ((uint32_t)__ldg(&sb16[5]) << 16);
            h3 = (uint32_t)__ldg(&sb16[6]) | ((uint32_t)__ldg(&sb16[7]) << 16);
            int qr = 8 + ((is >> 1) << 4) + (sub4 << 2);
            uint32_t raw0 = (uint32_t)__ldg(&sb16[qr])     | ((uint32_t)__ldg(&sb16[qr + 1]) << 16);
            uint32_t raw1 = (uint32_t)__ldg(&sb16[qr + 2]) | ((uint32_t)__ldg(&sb16[qr + 3]) << 16);
            w0 = (raw0 >> sh) & 0x0f0f0f0fu;
            w1 = (raw1 >> sh) & 0x0f0f0f0fu;
          }
          const float d    = oa_q4k_f16_to_f32((uint16_t)(h0 & 0xffffu));
          const float dmin = oa_q4k_f16_to_f32((uint16_t)(h0 >> 16));
          uint32_t sc, mn;
          if (is < 4) {
            sc = (h1 >> (is * 8)) & 63u;
            mn = (h2 >> (is * 8)) & 63u;
          } else {
            int j = is - 4;
            uint32_t b3 = (h3 >> (j * 8)) & 0xffu;
            uint32_t b1 = (h1 >> (j * 8)) & 0xffu;
            uint32_t b2 = (h2 >> (j * 8)) & 0xffu;
            sc = (b3 & 15u) | (((b1 >> 6) & 3u) << 4);
            mn = (b3 >> 4)  | (((b2 >> 6) & 3u) << 4);
          }
          const float dl   = d * (float)sc;
          const float ml_q = dmin * (float)mn * 0.25f;
          const int blk_l  = st * 8 + is;
          if (use_sh_h) {
            for (int tk = 0; tk < ce; tk++) {
              int hb = tk * bpr + blk_l;
              int sq_o = hb * 8 + sub4 * 2;
              int dp = __dp4a((int)w1, (int)sh_hqs[sq_o + 1], __dp4a((int)w0, (int)sh_hqs[sq_o], 0));
              acc[tk] += sh_hdm[hb] * (dl * (float)dp - ml_q * sh_hsq[hb]);
            }
          } else {
            for (int tk = 0; tk < ce; tk++) {
              int64_t hb = (off + tk) * bpr + blk_l;
              uint32_t dm = __ldg(&l_h_dm.data[hb]);
              float dx = oa_q4k_f16_to_f32((uint16_t)(dm & 0xffffu));
              int64_t hq_o = hb * 8 + sub4 * 2;
              int dp = __dp4a((int)w1, (int)__ldg(&l_h_qs.data[hq_o + 1]), __dp4a((int)w0, (int)__ldg(&l_h_qs.data[hq_o]), 0));
              acc[tk] += dx * (dl * (float)dp - ml_q * oa_q4k_dm_sum_q(dm));
            }
          }
        }
      } else {
        const int q_rel = 1 + (sub4 & 1) * 4;
        const uint32_t sh = (uint32_t)((sub4 >> 1) << 2);
        for (int st = 0; st < steps; st++) {
          const int blk_l = st * 8 + is;
          const uint16_t *b16 = row_u16 + blk_l * 9;
          const float dw = oa_q4k_f16_to_f32(__ldg(&b16[0]));
          uint32_t raw0 = (uint32_t)__ldg(&b16[q_rel])     | ((uint32_t)__ldg(&b16[q_rel + 1]) << 16);
          uint32_t raw1 = (uint32_t)__ldg(&b16[q_rel + 2]) | ((uint32_t)__ldg(&b16[q_rel + 3]) << 16);
          uint32_t w0 = oa_q4k_swar_q4_0_s8x4(raw0, sh);
          uint32_t w1 = oa_q4k_swar_q4_0_s8x4(raw1, sh);
          if (use_sh_h) {
            for (int tk = 0; tk < ce; tk++) {
              int hb = tk * bpr + blk_l;
              int sq_o = hb * 8 + sub4 * 2;
              int dp = __dp4a((int)w1, (int)sh_hqs[sq_o + 1], __dp4a((int)w0, (int)sh_hqs[sq_o], 0));
              acc[tk] += (dw * sh_hdm[hb]) * (float)dp;
            }
          } else {
            for (int tk = 0; tk < ce; tk++) {
              int64_t hb = (off + tk) * bpr + blk_l;
              float dx = oa_q4k_f16_to_f32((uint16_t)(__ldg(&l_h_dm.data[hb]) & 0xffffu));
              int64_t hq_o = hb * 8 + sub4 * 2;
              int dp = __dp4a((int)w1, (int)__ldg(&l_h_qs.data[hq_o + 1]), __dp4a((int)w0, (int)__ldg(&l_h_qs.data[hq_o]), 0));
              acc[tk] += (dw * dx) * (float)dp;
            }
          }
        }
      }
    }
    for (int tk = 0; tk < ce; tk++) {
      float v = acc[tk];
      #pragma unroll
      for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
      if (lane == 0 && rr < l_n_embd) {
        int64_t dst_sl = (int64_t)__ldg(&l_scatter_slot.data[off + tk]);
        l_moe_slot_out.data[dst_sl * l_n_embd + rr] = v;
      }
    }
  }
}""",

"q4_moe_route_batch": r"""extern "C" __global__ OA_LB(256, 4) void q4_moe_route_batch(int64_t coax_items, int64_t l_n_tok, int64_t l_r_stride, float l_scale, coax_v_f32 l_router_logits, coax_v_s32 l_route_ids_out, coax_v_f32 l_route_wts_out, coax_v_f32 l_shexp_scale_out) {
  int64_t item = (int64_t)blockIdx.x;
  int64_t t0   = item * 8;
  if (item >= coax_items || t0 >= l_n_tok) return;
  int tid  = (int)threadIdx.x;
  int sg   = tid >> 5;
  int lane = tid & 31;
  int64_t tk = t0 + sg;
  if (tk >= l_n_tok) return;
  const float *rl = l_router_logits.data + tk * l_r_stride;
  if (lane == 0 && l_r_stride >= 257) l_shexp_scale_out.data[tk] = coax_p_q4_sigmoid(__ldg(&rl[256]));
  float v[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) v[k] = __ldg(&rl[lane * 8 + k]);
  float win_v = -1e30f;
  int   win_i = 0;
  #pragma unroll
  for (int slot = 0; slot < 8; slot++) {
    float bv = v[0]; int bk = 0;
    #pragma unroll
    for (int k = 1; k < 8; k++) { if (v[k] > bv) { bv = v[k]; bk = k; } }
    int bi = lane * 8 + bk;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
      int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) v[bi & 7] = -1e30f;
    if (lane == slot) { win_v = bv; win_i = bi; }
  }
  float max_v = __shfl_sync(0xFFFFFFFFu, win_v, 0);
  float ev    = (lane < 8) ? expf(win_v - max_v) : 0.0f;
  float esum  = ev;
  esum += __shfl_xor_sync(0xFFFFFFFFu, esum, 4);
  esum += __shfl_xor_sync(0xFFFFFFFFu, esum, 2);
  esum += __shfl_xor_sync(0xFFFFFFFFu, esum, 1);
  if (lane < 8) {
    l_route_ids_out.data[tk * 8 + lane] = (int32_t)win_i;
    l_route_wts_out.data[tk * 8 + lane] = ev * (l_scale / esum);
  }
}""",

"q4_pack_bf16_u32": r"""extern "C" __global__ void q4_pack_bf16_u32(int64_t coax_items, int64_t l_n_pairs, coax_v_f32 l_x, coax_v_u32 l_out_u32) {
  if (l_n_pairs < 0) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, n_sub8 = -l_n_pairs;
    int sub = (int)(idx & 7), blk = (int)(idx >> 3);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (idx < n_sub8) {
      float4 f = __ldg(reinterpret_cast<const float4 *>(&l_x.data[idx * 4]));
      uint32_t u0 = coax_p_q4_pack2_bf16(f.x, f.y), u1 = coax_p_q4_pack2_bf16(f.z, f.w);
      v0 = __uint_as_float(u0 << 16); v1 = __uint_as_float(u0 & 0xFFFF0000u);
      v2 = __uint_as_float(u1 << 16); v3 = __uint_as_float(u1 & 0xFFFF0000u);
    }
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    if (idx < n_sub8) {
      float sc = m * (1.0f / 127.0f), inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
      l_out_u32.data[(int64_t)blk * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv);
      if (sub == 0) reinterpret_cast<float *>(l_out_u32.data + n_sub8)[blk] = sc;
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_ple_conv_residual": r"""extern "C" __global__ void q4_ple_conv_residual(int64_t coax_items, int64_t l_hc_dim, int64_t l_n_tokens, int64_t l_save_ring, int64_t l_has_tree, coax_v_s32 l_parent_slots, coax_v_f32 l_norm_all, coax_v_f32 l_w_conv, coax_v_f32 l_hist, coax_v_f32 l_ring_hist, coax_v_f32 l_res_in, coax_v_f32 l_gated, coax_v_f32 l_res_out) {
  if (l_n_tokens < 0 && l_hc_dim == 8192) {
    int64_t oa_item = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (oa_item >= coax_items) return;
    int64_t nt = -l_n_tokens;
    int64_t tb = oa_item >> 13;
    int64_t ch = oa_item & 8191;
    int64_t t0 = tb * 16;
    int64_t t1 = (t0 + 16 < nt) ? (t0 + 16) : nt;
    float4 wc = __ldg(reinterpret_cast<const float4 *>(&l_w_conv.data[ch * 4]));
    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) {
      int64_t src_t = t0 - 9 + k;
      h[k] = (src_t < 0) ? __ldg(&l_hist.data[ch * 9 + (9 + src_t)]) : __ldg(&l_norm_all.data[src_t * 8192 + ch]);
    }
    for (int64_t t = t0; t < t1; t++) {
      int64_t idx = t * 8192 + ch;
      float xc = __ldg(&l_norm_all.data[idx]);
      float acc = wc.x * h[0] + wc.y * h[3] + wc.z * h[6] + wc.w * xc;
      l_res_out.data[idx] = __ldg(&l_res_in.data[idx]) + __ldg(&l_gated.data[idx]) + coax_p_q4_silu(acc);
      h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = h[4]; h[4] = h[5]; h[5] = h[6]; h[6] = h[7]; h[7] = h[8]; h[8] = xc;
    }
    return;
  }
  if (l_save_ring == -2 && l_n_tokens >= 9 && l_hc_dim == 8192) {
    int64_t ch = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (ch < 8192 && ch < coax_items) {
      int64_t hb = ch * 9;
      #pragma unroll
      for (int k = 0; k < 9; k++) l_hist.data[hb + k] = __ldg(&l_norm_all.data[(l_n_tokens - 9 + k) * 8192 + ch]);
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_hc_mix_gate": r"""extern "C" __global__ void q4_hc_mix_gate(int64_t coax_items, int64_t l_total, int64_t l_n_embd, int64_t l_hc, coax_v_f32 l_xn, coax_v_f32 l_gate, coax_v_f32 l_out_mixed) {
  if (l_total < 0 && l_n_embd == 2048 && l_hc == 4) {
    int64_t item4 = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (item4 >= coax_items) return;
    int64_t t = item4 >> 9;
    int64_t d4 = (item4 & 511) * 4;
    const uint2 *xn_bf = reinterpret_cast<const uint2 *>(l_xn.data);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int64_t idx = (t * 4 + s) * 2048 + d4;
      uint2 xb = __ldg(&xn_bf[idx >> 2]);
      float4 gv = __ldg(reinterpret_cast<const float4 *>(&l_gate.data[idx]));
      a0 += __uint_as_float(xb.x << 16)       * coax_p_q4_sigmoid(gv.x);
      a1 += __uint_as_float(xb.x & 0xFFFF0000u) * coax_p_q4_sigmoid(gv.y);
      a2 += __uint_as_float(xb.y << 16)       * coax_p_q4_sigmoid(gv.z);
      a3 += __uint_as_float(xb.y & 0xFFFF0000u) * coax_p_q4_sigmoid(gv.w);
    }
    *reinterpret_cast<float4 *>(&l_out_mixed.data[t * 2048 + d4]) = make_float4(a0 * 0.25f, a1 * 0.25f, a2 * 0.25f, a3 * 0.25f);
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_gdn_rmsnorm_gate_q8": r"""extern "C" __global__ OA_LB(128, 8) void q4_gdn_rmsnorm_gate_q8(int64_t coax_items, int64_t l_total_heads, int64_t l_z_stride, int64_t l_z_off, int64_t l_val_dim, int64_t l_quant_q8, float l_eps, coax_v_f32 l_raw_ho, coax_v_f32 l_z_buf, coax_v_f32 l_ssm_norm, coax_v_f32 l_out_buf, coax_v_u32 l_qs_out, coax_v_u32 l_dm_out) {
#if OA_SM90A_ENABLED
  if (l_quant_q8 == 3) {
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int64_t gh = item * 4 + sg;
    if (gh >= l_total_heads) return;
    int64_t n_vh = l_val_dim >> 7;
    int64_t t = gh / n_vh, hv = gh % n_vh;
    int64_t hb = gh * 128 + lane * 4;
    float4 hv4 = __ldg(reinterpret_cast<const float4 *>(&l_raw_ho.data[hb]));
    float ss = coax_p_q4_warp_sum_f32(hv4.x * hv4.x + hv4.y * hv4.y + hv4.z * hv4.z + hv4.w * hv4.w);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + l_eps);
    float4 nw = __ldg(reinterpret_cast<const float4 *>(&l_ssm_norm.data[lane * 4]));
    float4 zv = __ldg(reinterpret_cast<const float4 *>(&l_z_buf.data[t * l_z_stride + l_z_off + hv * 128 + lane * 4]));
    float v0 = hv4.x * inv * nw.x * coax_p_q4_sigmoid(zv.x);
    float v1 = hv4.y * inv * nw.y * coax_p_q4_sigmoid(zv.y);
    float v2 = hv4.z * inv * nw.z * coax_p_q4_sigmoid(zv.z);
    float v3 = hv4.w * inv * nw.w * coax_p_q4_sigmoid(zv.w);
    float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv_f = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) reinterpret_cast<float *>(l_dm_out.data)[gh] = sc;
    uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(v0 * inv_f, v1 * inv_f);
    uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(v2 * inv_f, v3 * inv_f);
    l_qs_out.data[gh * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
    return;
  }
#endif
#if OA_SM120A_ENABLED
  if (l_quant_q8 == 4) {
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items) return;
    oa_sm120_pdl_wait();
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int64_t gh = item * 4 + sg;
    if (gh >= l_total_heads) { oa_sm120_pdl_launch_dependents(); return; }
    int64_t n_vh = l_val_dim >> 7;
    int64_t t = gh / n_vh, hv = gh % n_vh;
    int64_t hb = gh * 128 + lane * 4;
    float4 hv4 = __ldg(reinterpret_cast<const float4 *>(&l_raw_ho.data[hb]));
    float ss = coax_p_q4_warp_sum_f32(hv4.x * hv4.x + hv4.y * hv4.y + hv4.z * hv4.z + hv4.w * hv4.w);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + l_eps);
    float4 nw = __ldg(reinterpret_cast<const float4 *>(&l_ssm_norm.data[lane * 4]));
    float4 zv = __ldg(reinterpret_cast<const float4 *>(&l_z_buf.data[t * l_z_stride + l_z_off + hv * 128 + lane * 4]));
    float v0 = hv4.x * inv * nw.x * coax_p_q4_sigmoid(zv.x);
    float v1 = hv4.y * inv * nw.y * coax_p_q4_sigmoid(zv.y);
    float v2 = hv4.z * inv * nw.z * coax_p_q4_sigmoid(zv.z);
    float v3 = hv4.w * inv * nw.w * coax_p_q4_sigmoid(zv.w);
    if ((__float_as_uint(v0) & 0x7F800000u) == 0x7F800000u) v0 = 0.0f;
    if ((__float_as_uint(v1) & 0x7F800000u) == 0x7F800000u) v1 = 0.0f;
    if ((__float_as_uint(v2) & 0x7F800000u) == 0x7F800000u) v2 = 0.0f;
    if ((__float_as_uint(v3) & 0x7F800000u) == 0x7F800000u) v3 = 0.0f;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t sb = oa_sm120_f32_to_ue8m0_b32(amax);
    float sc = oa_sm120_ue8m0_to_f32(sb), inv_m = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t e4 = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v0 * inv_m, v1 * inv_m) | ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(v2 * inv_m, v3 * inv_m) << 16);
    l_qs_out.data[gh * 32 + lane] = e4;
    uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sb, 0), s1 = __shfl_sync(0xFFFFFFFFu, sb, 8);
    uint32_t s2 = __shfl_sync(0xFFFFFFFFu, sb, 16), s3 = __shfl_sync(0xFFFFFFFFu, sb, 24);
    if (lane == 0) l_dm_out.data[gh] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    oa_sm120_pdl_launch_dependents();
    return;
  }
#endif
  __ORIGINAL_BODY__
}""",


"q4_hc_norm_q8_512": r"""extern "C" __global__ OA_LB(512, 2) void q4_hc_norm_q8_512(int64_t coax_items, int64_t l_n_tok, int64_t l_dim, int64_t l_hc, int64_t l_apply_combine, int64_t l_quant_q8, float l_eps, coax_v_s32 l_gate_ctrl, coax_v_f32 l_inject, coax_v_f32 l_block_out, coax_v_f32 l_res_hc_inout, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs_out, coax_v_u32 l_xn_dm_out) {
  int64_t item = (int64_t)blockIdx.x;
#if OA_SM90A_ENABLED
  if (l_n_tok < 0 && l_dim == 2048 && l_hc == 4 && l_quant_q8 == 3) {
    int64_t nt = -l_n_tok, t = item;
    if (t >= coax_items || t >= nt) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, d4 = tid * 4;
    float4 bv = (l_apply_combine != 0) ? __ldcs(reinterpret_cast<const float4 *>(&l_block_out.data[t * 2048 + d4])) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 rv[4];
    __shared__ float sm_w[4][16];
    __shared__ float sm_isc[4];
    if (l_apply_combine != 0 && tid < 4) sm_isc[tid] = 2.0f * coax_p_q4_sigmoid(__ldg(&l_inject.data[t * 4 + tid]));
    if (l_apply_combine != 0) __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int64_t it = t * 4 + s, base = it * 2048;
      rv[s] = __ldcs(reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4]));
      if (l_apply_combine != 0) {
        float isc = sm_isc[s];
        rv[s].x += isc * bv.x; rv[s].y += isc * bv.y; rv[s].z += isc * bv.z; rv[s].w += isc * bv.w;
        __stcs(reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4]), rv[s]);
      }
      float ss = coax_p_q4_warp_sum_f32(rv[s].x * rv[s].x + rv[s].y * rv[s].y + rv[s].z * rv[s].z + rv[s].w * rv[s].w);
      if (lane == 0) sm_w[s][sg] = ss;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int64_t it = t * 4 + s, base = it * 2048, wbase = (int64_t)s * 2048;
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 16; w++) tot += sm_w[s][w];
      float inv = rsqrtf(tot * (1.0f / 2048.0f) + l_eps);
      float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4]));
      float n0 = rv[s].x * inv * wn.x, n1 = rv[s].y * inv * wn.y, n2 = rv[s].z * inv * wn.z, n3 = rv[s].w * inv * wn.w;
      __stcs(&reinterpret_cast<uint2 *>(l_xn_out.data)[(base + d4) >> 2], make_uint2(coax_p_q4_pack2_bf16(n0, n1), coax_p_q4_pack2_bf16(n2, n3)));
      int64_t grp = it * 16 + sg;
      float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3))));
      float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv_f = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      if (lane == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[grp] = sc;
      uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(n0 * inv_f, n1 * inv_f);
      uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(n2 * inv_f, n3 * inv_f);
      __stcs(&l_xn_qs_out.data[grp * 32 + lane], (uint32_t)lo | ((uint32_t)hi << 16));
    }
    return;
  }
#endif
  if (l_dim == 2048 && !(l_gate_ctrl.count > 0 && l_gate_ctrl.data[0] == 0)) {
    int64_t total = l_n_tok * l_hc;
    if (item >= coax_items || item >= total) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, sub = tid & 7, d4 = tid * 4;
    int64_t t = item / l_hc, s = item % l_hc, base = item * 2048, bbase = t * 2048, wbase = s * 2048;
    float4 rv = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4]);
    if (l_apply_combine != 0) {
      float isc = 2.0f * coax_p_q4_sigmoid(__ldg(&l_inject.data[item]));
      float4 bv = __ldg(reinterpret_cast<const float4 *>(&l_block_out.data[bbase + d4]));
      rv.x += isc * bv.x; rv.y += isc * bv.y; rv.z += isc * bv.z; rv.w += isc * bv.w;
      *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4]) = rv;
    }
    float ss = coax_p_q4_warp_sum_f32(rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w);
    __shared__ float sm_w[16];
    if (lane == 0) sm_w[sg] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; w++) tot += sm_w[w];
    float inv = rsqrtf(tot * (1.0f / 2048.0f) + l_eps);
    float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4]));
    float n0 = rv.x * inv * wn.x, n1 = rv.y * inv * wn.y, n2 = rv.z * inv * wn.z, n3 = rv.w * inv * wn.w;
    if (l_quant_q8 == 2) {
      uint32_t u0 = coax_p_q4_pack2_bf16(n0, n1), u1 = coax_p_q4_pack2_bf16(n2, n3);
      reinterpret_cast<uint2 *>(l_xn_out.data)[(base + d4) >> 2] = make_uint2(u0, u1);
      n0 = __uint_as_float(u0 << 16); n1 = __uint_as_float(u0 & 0xFFFF0000u);
      n2 = __uint_as_float(u1 << 16); n3 = __uint_as_float(u1 & 0xFFFF0000u);
    } else {
      *reinterpret_cast<float4 *>(&l_xn_out.data[base + d4]) = make_float4(n0, n1, n2, n3);
    }
    if (l_quant_q8 == 3) {
#if OA_SM90A_ENABLED
      int64_t grp = item * 16 + sg;
      float mx = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
      mx = oa_sm90_warp_max(mx);
      float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv_f = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      if (lane == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[grp] = sc;
      uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(n0 * inv_f, n1 * inv_f);
      uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(n2 * inv_f, n3 * inv_f);
      l_xn_qs_out.data[grp * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
#endif
    } else if (l_quant_q8 != 0) {
      int64_t blk = item * 64 + (tid >> 3);
      float m = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
      uint32_t qw = coax_p_q4_pack_s8x4_f32(n0, n1, n2, n3, inv_d);
      l_xn_qs_out.data[blk * 8 + sub] = qw;
      if (l_quant_q8 == 2) {
        if (sub == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[blk] = m * (1.0f / 127.0f);
      } else {
        uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
        int sq = __dp4a((int)qw, 0x01010101, 0);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (sub == 0) l_xn_dm_out.data[blk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
      }
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_moe_hc_combine_norm": r"""extern "C" __global__ OA_LB(256, 4) void q4_moe_hc_combine_norm(int64_t coax_items, int64_t l_n_tok, int64_t l_dim, int64_t l_n_used, int64_t l_hc, int64_t l_has_shexp, int64_t l_scale_is_prob, int64_t l_save_ring_hc, int64_t l_quant_q8, float l_eps, coax_v_f32 l_route_wts, coax_v_f32 l_moe_slot_out, coax_v_f32 l_shexp_scale, coax_v_f32 l_shexp_out, coax_v_f32 l_inject, coax_v_f32 l_res_hc_inout, coax_v_f32 l_ring_hc_out, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs_out, coax_v_u32 l_xn_dm_out) {
  if (l_n_tok < 0 && l_dim == 2048 && (l_n_used == 8 || l_n_used == -8) && l_hc == 4) {
    int slot_bf16 = (l_n_used < 0) ? 1 : 0;
    int64_t nt = -l_n_tok, t = (int64_t)blockIdx.x;
    if (t >= coax_items || t >= nt) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, sub = tid & 7;
    int d4_lo = tid * 4, d4_hi = 1024 + tid * 4;
    int64_t wb = t * 8, sb = wb * 2048;
    float rw[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) rw[k] = __ldg(&l_route_wts.data[wb + k]);
    float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (slot_bf16) {
      const uint2 *m_bf = reinterpret_cast<const uint2 *>(l_moe_slot_out.data);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        uint2 u0 = __ldcs(&m_bf[(sb + k * 2048 + d4_lo) >> 2]);
        uint2 u1 = __ldcs(&m_bf[(sb + k * 2048 + d4_hi) >> 2]);
        b0.x += rw[k] * __uint_as_float(u0.x << 16);        b0.y += rw[k] * __uint_as_float(u0.x & 0xFFFF0000u);
        b0.z += rw[k] * __uint_as_float(u0.y << 16);        b0.w += rw[k] * __uint_as_float(u0.y & 0xFFFF0000u);
        b1.x += rw[k] * __uint_as_float(u1.x << 16);        b1.y += rw[k] * __uint_as_float(u1.x & 0xFFFF0000u);
        b1.z += rw[k] * __uint_as_float(u1.y << 16);        b1.w += rw[k] * __uint_as_float(u1.y & 0xFFFF0000u);
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        float4 m0 = __ldg(reinterpret_cast<const float4 *>(&l_moe_slot_out.data[sb + k * 2048 + d4_lo]));
        float4 m1 = __ldg(reinterpret_cast<const float4 *>(&l_moe_slot_out.data[sb + k * 2048 + d4_hi]));
        b0.x += rw[k] * m0.x; b0.y += rw[k] * m0.y; b0.z += rw[k] * m0.z; b0.w += rw[k] * m0.w;
        b1.x += rw[k] * m1.x; b1.y += rw[k] * m1.y; b1.z += rw[k] * m1.z; b1.w += rw[k] * m1.w;
      }
    }
    if (l_has_shexp != 0) {
      float rs = __ldg(&l_shexp_scale.data[t]);
      float sh_sc = (l_scale_is_prob != 0) ? rs : coax_p_q4_sigmoid(rs);
      float4 s0 = __ldg(reinterpret_cast<const float4 *>(&l_shexp_out.data[t * 2048 + d4_lo]));
      float4 s1 = __ldg(reinterpret_cast<const float4 *>(&l_shexp_out.data[t * 2048 + d4_hi]));
      b0.x += sh_sc * s0.x; b0.y += sh_sc * s0.y; b0.z += sh_sc * s0.z; b0.w += sh_sc * s0.w;
      b1.x += sh_sc * s1.x; b1.y += sh_sc * s1.y; b1.z += sh_sc * s1.z; b1.w += sh_sc * s1.w;
    }
    __shared__ float sm_w[4][8];
#if OA_SM90A_ENABLED
    if (l_quant_q8 == 3 && l_save_ring_hc == 0) {
      __shared__ float sm_isc[4];
      if (tid < 4) sm_isc[tid] = 2.0f * coax_p_q4_sigmoid(__ldg(&l_inject.data[t * 4 + tid]));
      __syncthreads();
      float4 r0a[4], r1a[4];
      #pragma unroll
      for (int s = 0; s < 4; s++) {
        int64_t item = t * 4 + s, base = item * 2048;
        float isc = sm_isc[s];
        r0a[s] = __ldcs(reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4_lo]));
        r1a[s] = __ldcs(reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4_hi]));
        r0a[s].x += isc * b0.x; r0a[s].y += isc * b0.y; r0a[s].z += isc * b0.z; r0a[s].w += isc * b0.w;
        r1a[s].x += isc * b1.x; r1a[s].y += isc * b1.y; r1a[s].z += isc * b1.z; r1a[s].w += isc * b1.w;
        __stcs(reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4_lo]), r0a[s]);
        __stcs(reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4_hi]), r1a[s]);
        float ss = coax_p_q4_warp_sum_f32(r0a[s].x*r0a[s].x + r0a[s].y*r0a[s].y + r0a[s].z*r0a[s].z + r0a[s].w*r0a[s].w
                                        + r1a[s].x*r1a[s].x + r1a[s].y*r1a[s].y + r1a[s].z*r1a[s].z + r1a[s].w*r1a[s].w);
        if (lane == 0) sm_w[s][sg] = ss;
      }
      __syncthreads();
      #pragma unroll
      for (int s = 0; s < 4; s++) {
        int64_t item = t * 4 + s, base = item * 2048, wbase = (int64_t)s * 2048;
        float inv = rsqrtf(((sm_w[s][0]+sm_w[s][1])+(sm_w[s][2]+sm_w[s][3])+(sm_w[s][4]+sm_w[s][5])+(sm_w[s][6]+sm_w[s][7])) * (1.0f / 2048.0f) + l_eps);
        auto norm_fp8_half = [&](float4 rv, int d4_off, int g_add) {
          float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4_off]));
          float n0 = rv.x * inv * wn.x, n1 = rv.y * inv * wn.y, n2 = rv.z * inv * wn.z, n3 = rv.w * inv * wn.w;
          __stcs(&reinterpret_cast<uint2 *>(l_xn_out.data)[(base + d4_off) >> 2], make_uint2(coax_p_q4_pack2_bf16(n0, n1), coax_p_q4_pack2_bf16(n2, n3)));
          int64_t grp = item * 16 + g_add + sg;
          float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3))));
          float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv_f = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          if (lane == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[grp] = sc;
          uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(n0 * inv_f, n1 * inv_f);
          uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(n2 * inv_f, n3 * inv_f);
          __stcs(&l_xn_qs_out.data[grp * 32 + lane], (uint32_t)lo | ((uint32_t)hi << 16));
        };
        norm_fp8_half(r0a[s], d4_lo, 0);
        norm_fp8_half(r1a[s], d4_hi, 8);
      }
      return;
    }
#endif
    for (int s = 0; s < 4; s++) {
      int64_t item = t * 4 + s, base = item * 2048, wbase = (int64_t)s * 2048;
      float isc = 2.0f * coax_p_q4_sigmoid(__ldg(&l_inject.data[item]));
      float4 r0 = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4_lo]);
      float4 r1 = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4_hi]);
      r0.x += isc * b0.x; r0.y += isc * b0.y; r0.z += isc * b0.z; r0.w += isc * b0.w;
      r1.x += isc * b1.x; r1.y += isc * b1.y; r1.z += isc * b1.z; r1.w += isc * b1.w;
      *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4_lo]) = r0;
      *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4_hi]) = r1;
      if (l_save_ring_hc != 0) {
        *reinterpret_cast<float4 *>(&l_ring_hc_out.data[base + d4_lo]) = r0;
        *reinterpret_cast<float4 *>(&l_ring_hc_out.data[base + d4_hi]) = r1;
      }
      float ss = coax_p_q4_warp_sum_f32(r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w);
      if (lane == 0) sm_w[s][sg] = ss;
      __syncthreads();
      float inv = rsqrtf((sm_w[s][0]+sm_w[s][1]+sm_w[s][2]+sm_w[s][3]+sm_w[s][4]+sm_w[s][5]+sm_w[s][6]+sm_w[s][7]) * (1.0f / 2048.0f) + l_eps);
      auto norm_quant_half = [&](float4 rv, int d4_off, int blk_add) {
        float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4_off]));
        float n0 = rv.x * inv * wn.x, n1 = rv.y * inv * wn.y, n2 = rv.z * inv * wn.z, n3 = rv.w * inv * wn.w;
        if (l_quant_q8 == 2) {
          uint32_t u0 = coax_p_q4_pack2_bf16(n0, n1), u1 = coax_p_q4_pack2_bf16(n2, n3);
          reinterpret_cast<uint2 *>(l_xn_out.data)[(base + d4_off) >> 2] = make_uint2(u0, u1);
          n0 = __uint_as_float(u0 << 16); n1 = __uint_as_float(u0 & 0xFFFF0000u);
          n2 = __uint_as_float(u1 << 16); n3 = __uint_as_float(u1 & 0xFFFF0000u);
        } else {
          *reinterpret_cast<float4 *>(&l_xn_out.data[base + d4_off]) = make_float4(n0, n1, n2, n3);
        }
        if (l_quant_q8 == 3) {
#if OA_SM90A_ENABLED
          int64_t grp = item * 16 + (blk_add >> 2) + sg;
          float mx = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
          mx = oa_sm90_warp_max(mx);
          float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv_f = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          if (lane == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[grp] = sc;
          uint16_t lo = oa_sm90_cvt_f32x2_e4m3x2(n0 * inv_f, n1 * inv_f);
          uint16_t hi = oa_sm90_cvt_f32x2_e4m3x2(n2 * inv_f, n3 * inv_f);
          l_xn_qs_out.data[grp * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
#endif
        } else if (l_quant_q8 != 0) {
          int64_t blk = item * 64 + blk_add + (tid >> 3);
          float m = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
          uint32_t qw = coax_p_q4_pack_s8x4_f32(n0, n1, n2, n3, (m > 0.0f) ? (127.0f / m) : 0.0f);
          l_xn_qs_out.data[blk * 8 + sub] = qw;
          if (l_quant_q8 == 2) { if (sub == 0) reinterpret_cast<float *>(l_xn_dm_out.data)[blk] = m * (1.0f / 127.0f); }
          else {
            uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
            int sq = __dp4a((int)qw, 0x01010101, 0); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            if (sub == 0) l_xn_dm_out.data[blk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
          }
        }
      };
      norm_quant_half(r0, d4_lo, 0);
      norm_quant_half(r1, d4_hi, 32);
      if (s < 3) __syncthreads();
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_hc_up_mix_t_128": r"""extern "C" __global__ OA_LB(128, 6) void q4_hc_up_mix_t_128(int64_t coax_items, int64_t l_dim, int64_t l_has_inject, int64_t l_split_inject, int64_t l_quant_q8, int64_t l_q_blk_off, coax_v_s32 l_gate_ctrl, coax_v_f32 l_lo_inj, coax_v_f32 l_inj_separate, coax_v_u32 l_qs_up, coax_v_u16 l_ds_up, coax_v_f32 l_xn, coax_v_f32 l_inject_out, coax_v_f32 l_mixed_out, coax_v_u32 l_x_qs_out, coax_v_u32 l_x_dm_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (l_dim < 0) {
    int ntok = (int)(-l_dim);
    int bf16_xn = (int)(l_quant_q8 & 64);
    l_quant_q8 &= 63;
    __shared__ __align__(16) uint32_t sm_lq[32][68];
    __shared__ float sm_ls[32][8];
    __shared__ float sm_g[32][132];
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int in_stride = (l_has_inject != 0 && l_split_inject == 0) ? 260 : 256;
    if (l_quant_q8 <= 1 && ntok <= 32) {
      int dt = (int)(blockIdx.x & 63), tt = (int)(blockIdx.x >> 6);
      int d0 = dt * 32, cta_t0 = tt * 8, cta_nt = (cta_t0 + 8 <= ntok) ? 8 : (ntok - cta_t0);
      if ((int64_t)blockIdx.x >= coax_items || cta_nt <= 0) return;
      int g = lane >> 2, t = lane & 3, st = g & 3;
      if (dt == 0 && l_has_inject != 0 && tid < cta_nt * 4) {
        int tk = tid >> 2, c = tid & 3;
        l_inject_out.data[(int64_t)(cta_t0 + tk) * 4 + c] = 0.25f * ((l_split_inject != 0) ? __ldg(&l_inj_separate.data[(int64_t)(cta_t0 + tk) * 4 + c]) : __ldg(&l_lo_inj.data[(int64_t)(cta_t0 + tk) * in_stride + 256 + c]));
      }
      for (int qi = tid; qi < cta_nt * 64; qi += 128) {
        int sub = qi & 7, tb = qi >> 3, lb = tb & 7, tk = tb >> 3;
        float4 fv = __ldg(reinterpret_cast<const float4 *>(&l_lo_inj.data[(int64_t)(cta_t0 + tk) * in_stride + lb * 32 + sub * 4]));
        float v0 = coax_p_q4_silu(0.25f * fv.x), v1 = coax_p_q4_silu(0.25f * fv.y), v2 = coax_p_q4_silu(0.25f * fv.z), v3 = coax_p_q4_silu(0.25f * fv.w);
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
        sm_lq[tk][lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, (m > 0.0f) ? (127.0f / m) : 0.0f);
        if (sub == 0) sm_ls[tk][lb] = oa_q8s_f16_to_f32(d16);
      }
      __syncthreads();
      const uint32_t *qs_base = l_qs_up.data + l_q_blk_off * 8;
      #pragma unroll
      for (int u_p = 0; u_p < 2; u_p++) {
        int d_warp = d0 + u_p * 16 + warp * 4, ch_l = d_warp + (g >> 2);
        int64_t rl = (int64_t)d_warp * 4 + g, rh = rl + 8, bi_l0 = l_q_blk_off + rl * 8, bi_h0 = l_q_blk_off + rh * 8;
        uint32_t dsp_l = (uint32_t)__ldg(&l_ds_up.data[bi_l0 + t * 2]) | ((uint32_t)__ldg(&l_ds_up.data[bi_l0 + t * 2 + 1]) << 16);
        uint32_t dsp_h = (uint32_t)__ldg(&l_ds_up.data[bi_h0 + t * 2]) | ((uint32_t)__ldg(&l_ds_up.data[bi_h0 + t * 2 + 1]) << 16);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        int tk0 = t * 2, tk1 = tk0 + 1;
        #pragma unroll
        for (int lb = 0; lb < 8; lb += 2) {
          uint4 q0 = oa_fetch_a_m16k32_u4(qs_base, rl, rh, 8192, lb * 2, 16, 0, t);
          uint4 q1 = oa_fetch_a_m16k32_u4(qs_base, rl, rh, 8192, (lb + 1) * 2, 16, 0, t);
          int src_ds = g * 4 + (lb >> 1);
          uint32_t pl = __shfl_sync(0xFFFFFFFFu, dsp_l, src_ds), ph = __shfl_sync(0xFFFFFFFFu, dsp_h, src_ds);
          float sl0 = oa_q8s_f16_to_f32((uint16_t)pl), sh0 = oa_q8s_f16_to_f32((uint16_t)ph);
          float sl1 = oa_q8s_f16_to_f32((uint16_t)(pl >> 16)), sh1 = oa_q8s_f16_to_f32((uint16_t)(ph >> 16));
          uint32_t a0, a1, a2, a3, n0, n1, n2, n3;
          oa_shfl_a_m16k32_u4(q0, t, a0, a1, a2, a3);
          {
            uint32_t b0 = (g < cta_nt) ? sm_lq[g][lb * 8 + t] : 0u, b1 = (g < cta_nt) ? sm_lq[g][lb * 8 + 4 + t] : 0u;
            int d0i = 0, d1i = 0, d2i = 0, d3i = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+r"(d0i), "+r"(d1i), "+r"(d2i), "+r"(d3i) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            float sx0 = (tk0 < cta_nt) ? sm_ls[tk0][lb] : 0.0f, sx1 = (tk1 < cta_nt) ? sm_ls[tk1][lb] : 0.0f;
            c0 = __fmaf_rn((float)d0i, sl0 * sx0, c0); c1 = __fmaf_rn((float)d1i, sl0 * sx1, c1);
            c2 = __fmaf_rn((float)d2i, sh0 * sx0, c2); c3 = __fmaf_rn((float)d3i, sh0 * sx1, c3);
          }
          oa_shfl_a_m16k32_u4(q1, t, n0, n1, n2, n3);
          {
            uint32_t b0 = (g < cta_nt) ? sm_lq[g][(lb + 1) * 8 + t] : 0u, b1 = (g < cta_nt) ? sm_lq[g][(lb + 1) * 8 + 4 + t] : 0u;
            int d0i = 0, d1i = 0, d2i = 0, d3i = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+r"(d0i), "+r"(d1i), "+r"(d2i), "+r"(d3i) : "r"(n0), "r"(n1), "r"(n2), "r"(n3), "r"(b0), "r"(b1));
            float sx0 = (tk0 < cta_nt) ? sm_ls[tk0][lb + 1] : 0.0f, sx1 = (tk1 < cta_nt) ? sm_ls[tk1][lb + 1] : 0.0f;
            c0 = __fmaf_rn((float)d0i, sl1 * sx0, c0); c1 = __fmaf_rn((float)d1i, sl1 * sx1, c1);
            c2 = __fmaf_rn((float)d2i, sh1 * sx0, c2); c3 = __fmaf_rn((float)d3i, sh1 * sx1, c3);
          }
        }
        int cl_off = st * 32 + (ch_l - d0), ch_off = cl_off + 2;
        if (tk0 < cta_nt) { sm_g[tk0][cl_off] = coax_p_q4_sigmoid(c0); sm_g[tk0][ch_off] = coax_p_q4_sigmoid(c2); }
        if (tk1 < cta_nt) { sm_g[tk1][cl_off] = coax_p_q4_sigmoid(c1); sm_g[tk1][ch_off] = coax_p_q4_sigmoid(c3); }
      }
      __syncthreads();
      int dc = d0 + lane;
      const uint16_t *xn_bf = reinterpret_cast<const uint16_t *>(l_xn.data);
      for (int tk = warp; tk < cta_nt; tk += 4) {
        int gtk = cta_t0 + tk;
        int64_t xb = (int64_t)gtk * 8192 + dc;
        float x0, x1, x2, x3;
        if (bf16_xn) {
          x0 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb]) << 16);
          x1 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 2048]) << 16);
          x2 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 4096]) << 16);
          x3 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 6144]) << 16);
        } else {
          x0 = __ldg(&l_xn.data[xb]);        x1 = __ldg(&l_xn.data[xb + 2048]);
          x2 = __ldg(&l_xn.data[xb + 4096]); x3 = __ldg(&l_xn.data[xb + 6144]);
        }
        float mv = 0.25f * (x0 * sm_g[tk][lane] + x1 * sm_g[tk][32 + lane] + x2 * sm_g[tk][64 + lane] + x3 * sm_g[tk][96 + lane]);
        l_mixed_out.data[(int64_t)gtk * 2048 + dc] = mv;
        if (l_quant_q8 == 1) {
          int64_t gblk = (int64_t)gtk * 64 + dt;
          float m = fabsf(mv);
          #pragma unroll
          for (int o = 16; o >= 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
          uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
          float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
          float v0 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 0), v1 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 1);
          float v2 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 2), v3 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 3);
          uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
          if (lane < 8) l_x_qs_out.data[gblk * 8 + lane] = qw;
          int sq = __dp4a((int)qw, 0x01010101, 0);
          sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
          if (lane == 0) l_x_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
        }
      }
      return;
    }
    int dt = (int)(blockIdx.x & 15), tt = (int)(blockIdx.x >> 4);
    int d0 = dt * 128, cta_t0 = tt * 32, cta_nt = (cta_t0 + 32 <= ntok) ? 32 : (ntok - cta_t0);
    if ((int64_t)blockIdx.x >= coax_items || cta_nt <= 0) return;
    int g = lane >> 2, t = lane & 3;
    if (dt == 0 && l_has_inject != 0) {
      for (int i = tid; i < cta_nt * 4; i += 128) {
        int tk = i >> 2, c = i & 3;
        l_inject_out.data[(int64_t)(cta_t0 + tk) * 4 + c] = 0.25f * ((l_split_inject != 0) ? __ldg(&l_inj_separate.data[(int64_t)(cta_t0 + tk) * 4 + c]) : __ldg(&l_lo_inj.data[(int64_t)(cta_t0 + tk) * in_stride + 256 + c]));
      }
    }
    for (int qi = tid; qi < cta_nt * 64; qi += 128) {
      int sub = qi & 7, tb = qi >> 3, lb = tb & 7, tk = tb >> 3;
      float4 fv = __ldg(reinterpret_cast<const float4 *>(&l_lo_inj.data[(int64_t)(cta_t0 + tk) * in_stride + lb * 32 + sub * 4]));
      float v0 = coax_p_q4_silu(0.25f * fv.x), v1 = coax_p_q4_silu(0.25f * fv.y), v2 = coax_p_q4_silu(0.25f * fv.z), v3 = coax_p_q4_silu(0.25f * fv.w);
      float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
      sm_lq[tk][lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, (m > 0.0f) ? (127.0f / m) : 0.0f);
      if (sub == 0) sm_ls[tk][lb] = oa_q8s_f16_to_f32(d16);
    }
    __syncthreads();
    const uint32_t *qs_base = l_qs_up.data + l_q_blk_off * 8;
    int st = g & 3;
    for (int pp = 0; pp < 4; pp++) {
      #pragma unroll
      for (int u_p = 0; u_p < 2; u_p++) {
        int pass = pp * 2 + u_p;
        int d_warp = d0 + pass * 16 + warp * 4, ch_l = d_warp + (g >> 2);
        int64_t rl = (int64_t)d_warp * 4 + g, rh = rl + 8, bi_l0 = l_q_blk_off + rl * 8, bi_h0 = l_q_blk_off + rh * 8;
        uint32_t dsp_l = (uint32_t)__ldg(&l_ds_up.data[bi_l0 + t * 2]) | ((uint32_t)__ldg(&l_ds_up.data[bi_l0 + t * 2 + 1]) << 16);
        uint32_t dsp_h = (uint32_t)__ldg(&l_ds_up.data[bi_h0 + t * 2]) | ((uint32_t)__ldg(&l_ds_up.data[bi_h0 + t * 2 + 1]) << 16);
        float c[4][4];
        #pragma unroll
        for (int s8 = 0; s8 < 4; s8++) c[s8][0] = c[s8][1] = c[s8][2] = c[s8][3] = 0.0f;
        #pragma unroll
        for (int lb = 0; lb < 8; lb += 2) {
          uint4 q0 = oa_fetch_a_m16k32_u4(qs_base, rl, rh, 8192, lb * 2, 16, 0, t);
          uint4 q1 = oa_fetch_a_m16k32_u4(qs_base, rl, rh, 8192, (lb + 1) * 2, 16, 0, t);
          int src_ds = g * 4 + (lb >> 1);
          uint32_t pl = __shfl_sync(0xFFFFFFFFu, dsp_l, src_ds), ph = __shfl_sync(0xFFFFFFFFu, dsp_h, src_ds);
          float sl0 = oa_q8s_f16_to_f32((uint16_t)pl), sh0 = oa_q8s_f16_to_f32((uint16_t)ph);
          float sl1 = oa_q8s_f16_to_f32((uint16_t)(pl >> 16)), sh1 = oa_q8s_f16_to_f32((uint16_t)(ph >> 16));
          uint32_t a0, a1, a2, a3, n0, n1, n2, n3;
          oa_shfl_a_m16k32_u4(q0, t, a0, a1, a2, a3);
          #pragma unroll
          for (int s8 = 0; s8 < 4; s8++) {
            if (s8 * 8 < cta_nt) {
              int ltk = s8 * 8 + g, tk0 = s8 * 8 + t * 2, tk1 = tk0 + 1;
              uint32_t b0 = (ltk < cta_nt) ? sm_lq[ltk][lb * 8 + t] : 0u, b1 = (ltk < cta_nt) ? sm_lq[ltk][lb * 8 + 4 + t] : 0u;
              int d0i = 0, d1i = 0, d2i = 0, d3i = 0;
              asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                           : "+r"(d0i), "+r"(d1i), "+r"(d2i), "+r"(d3i) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
              float sx0 = (tk0 < cta_nt) ? sm_ls[tk0][lb] : 0.0f, sx1 = (tk1 < cta_nt) ? sm_ls[tk1][lb] : 0.0f;
              c[s8][0] = __fmaf_rn((float)d0i, sl0 * sx0, c[s8][0]); c[s8][1] = __fmaf_rn((float)d1i, sl0 * sx1, c[s8][1]);
              c[s8][2] = __fmaf_rn((float)d2i, sh0 * sx0, c[s8][2]); c[s8][3] = __fmaf_rn((float)d3i, sh0 * sx1, c[s8][3]);
            }
          }
          oa_shfl_a_m16k32_u4(q1, t, n0, n1, n2, n3);
          #pragma unroll
          for (int s8 = 0; s8 < 4; s8++) {
            if (s8 * 8 < cta_nt) {
              int ltk = s8 * 8 + g, tk0 = s8 * 8 + t * 2, tk1 = tk0 + 1;
              uint32_t b0 = (ltk < cta_nt) ? sm_lq[ltk][(lb + 1) * 8 + t] : 0u, b1 = (ltk < cta_nt) ? sm_lq[ltk][(lb + 1) * 8 + 4 + t] : 0u;
              int d0i = 0, d1i = 0, d2i = 0, d3i = 0;
              asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                           : "+r"(d0i), "+r"(d1i), "+r"(d2i), "+r"(d3i) : "r"(n0), "r"(n1), "r"(n2), "r"(n3), "r"(b0), "r"(b1));
              float sx0 = (tk0 < cta_nt) ? sm_ls[tk0][lb + 1] : 0.0f, sx1 = (tk1 < cta_nt) ? sm_ls[tk1][lb + 1] : 0.0f;
              c[s8][0] = __fmaf_rn((float)d0i, sl1 * sx0, c[s8][0]); c[s8][1] = __fmaf_rn((float)d1i, sl1 * sx1, c[s8][1]);
              c[s8][2] = __fmaf_rn((float)d2i, sh1 * sx0, c[s8][2]); c[s8][3] = __fmaf_rn((float)d3i, sh1 * sx1, c[s8][3]);
            }
          }
        }
        int cl_off = st * 32 + u_p * 16 + (ch_l - (d0 + pass * 16)), ch_off = cl_off + 2;
        #pragma unroll
        for (int s8 = 0; s8 < 4; s8++) {
          #pragma unroll
          for (int j = 0; j < 2; j++) {
            int ltk = s8 * 8 + t * 2 + j;
            if (ltk < cta_nt) {
              sm_g[ltk][cl_off] = coax_p_q4_sigmoid(c[s8][j]);
              sm_g[ltk][ch_off] = coax_p_q4_sigmoid(c[s8][2 + j]);
            }
          }
        }
      }
      __syncthreads();
      int dc = d0 + pp * 32 + lane;
      const uint16_t *xn_bf = reinterpret_cast<const uint16_t *>(l_xn.data);
      for (int tk = warp; tk < cta_nt; tk += 4) {
        int gtk = cta_t0 + tk;
        int64_t xb = (int64_t)gtk * 8192 + dc;
        float x0, x1, x2, x3;
        if (bf16_xn) {
          x0 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb]) << 16);
          x1 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 2048]) << 16);
          x2 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 4096]) << 16);
          x3 = __uint_as_float((uint32_t)__ldg(&xn_bf[xb + 6144]) << 16);
        } else {
          x0 = __ldg(&l_xn.data[xb]);        x1 = __ldg(&l_xn.data[xb + 2048]);
          x2 = __ldg(&l_xn.data[xb + 4096]);  x3 = __ldg(&l_xn.data[xb + 6144]);
        }
        l_mixed_out.data[(int64_t)gtk * 2048 + dc] = 0.25f * (x0 * sm_g[tk][lane] + x1 * sm_g[tk][32 + lane] + x2 * sm_g[tk][64 + lane] + x3 * sm_g[tk][96 + lane]);
      }
      __syncthreads();
    }
    if (l_quant_q8 == 1) {
      __syncthreads();
      for (int tk = 0; tk < cta_nt; tk++) {
        int64_t gblk = (int64_t)(cta_t0 + tk) * 64 + dt * 4 + warp;
        float mv = l_mixed_out.data[(int64_t)(cta_t0 + tk) * 2048 + d0 + warp * 32 + lane];
        float m = fabsf(mv);
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
        float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
        float v0 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 0), v1 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 1);
        float v2 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 2), v3 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 3);
        uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
        if (lane < 8) l_x_qs_out.data[gblk * 8 + lane] = qw;
        int sq = __dp4a((int)qw, 0x01010101, 0);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (lane == 0) l_x_dm_out.data[gblk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
      }
    }
#if OA_SM90A_ENABLED
    if (l_quant_q8 == 10) {
      __syncthreads();
      for (int tk = warp; tk < cta_nt; tk += 4) {
        int64_t grp = (int64_t)(cta_t0 + tk) * 16 + dt;
        float4 fv = *reinterpret_cast<const float4 *>(&l_mixed_out.data[(int64_t)(cta_t0 + tk) * 2048 + d0 + lane * 4]);
        float mx = oa_sm90_warp_max(fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
        float sc = (mx > 0.0f) ? (mx * (1.0f / 448.0f)) : 0.0f, inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) reinterpret_cast<float *>(l_x_dm_out.data)[grp] = sc;
        l_x_qs_out.data[grp * 32 + lane] = (uint32_t)oa_sm90_cvt_f32x2_e4m3x2(fv.x * inv, fv.y * inv) | ((uint32_t)oa_sm90_cvt_f32x2_e4m3x2(fv.z * inv, fv.w * inv) << 16);
      }
    }
#endif
#if OA_SM120A_ENABLED
    if (l_quant_q8 == 11) {
      __syncthreads();
      for (int tk = warp; tk < cta_nt; tk += 4) {
        int64_t grp = (int64_t)(cta_t0 + tk) * 16 + dt;
        float4 fv = *reinterpret_cast<const float4 *>(&l_mixed_out.data[(int64_t)(cta_t0 + tk) * 2048 + d0 + lane * 4]);
        float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4)); amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2)); amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t sb = oa_sm120_f32_to_ue8m0_b32(amax);
        float sc = oa_sm120_ue8m0_to_f32(sb), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        l_x_qs_out.data[grp * 32 + lane] = (uint32_t)oa_sm120_cvt_f32x2_e4m3x2(fv.x * inv, fv.y * inv) | ((uint32_t)oa_sm120_cvt_f32x2_e4m3x2(fv.z * inv, fv.w * inv) << 16);
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, sb, 0), s1 = __shfl_sync(0xFFFFFFFFu, sb, 8), s2 = __shfl_sync(0xFFFFFFFFu, sb, 16), s3 = __shfl_sync(0xFFFFFFFFu, sb, 24);
        if (lane == 0) l_x_dm_out.data[grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      }
    }
#endif
    return;
  }
#endif
  __ORIGINAL_BODY__
}""",

"q4_df_topk16_s1": r"""extern "C" __global__ OA_LB(256, 4) void q4_df_topk16_s1(int64_t coax_items, int64_t l_n_vocab, coax_v_f32 l_logits, coax_v_u32 l_dvocab_ids, coax_v_f32 l_s1_vals, coax_v_s32 l_s1_ids) {
  int item = (int)blockIdx.x;
  if ((int64_t)item >= coax_items) return;
  int row = item >> 5, blk = item & 31, tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  if (row >= 11) return;
  const float NEG_INF = -3.402823466e+38f;
  float bv[4] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF};
  int32_t bi[4] = {2147483647, 2147483647, 2147483647, 2147483647};
  int n_vocab = (int)l_n_vocab, has_dv = (l_dvocab_ids.count >= l_n_vocab) ? 1 : 0;
  const float *rl = l_logits.data + (int64_t)row * n_vocab;
  for (int v = blk * 256 + tid; v < n_vocab; v += 8192) {
    float lv = __ldg(&rl[v]);
    int32_t gi = has_dv ? (int32_t)__ldg(&l_dvocab_ids.data[v]) : (int32_t)v;
    if (lv > bv[3] || (lv == bv[3] && gi < bi[3])) {
      if (lv > bv[0] || (lv == bv[0] && gi < bi[0])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=lv; bi[0]=gi; }
      else if (lv > bv[1] || (lv == bv[1] && gi < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=lv; bi[1]=gi; }
      else if (lv > bv[2] || (lv == bv[2] && gi < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=lv; bi[2]=gi; }
      else { bv[3]=lv; bi[3]=gi; }
    }
  }
  __shared__ float sm_wv[8]; __shared__ int32_t sm_wi[8]; __shared__ int sm_wt[8], sm_win;
  for (int k = 0; k < 16; k++) {
    float wv = bv[0]; int32_t wi = bi[0]; int wt = tid;
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o); int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o); int ot = __shfl_xor_sync(0xFFFFFFFFu, wt, o);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
    }
    if (lane == 0) { sm_wv[sg] = wv; sm_wi[sg] = wi; sm_wt[sg] = wt; }
    __syncthreads();
    if (sg == 0) {
      float fv = (lane < 8) ? sm_wv[lane] : NEG_INF; int32_t fi = (lane < 8) ? sm_wi[lane] : 2147483647; int ft = (lane < 8) ? sm_wt[lane] : 999;
      #pragma unroll
      for (int o = 4; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, o); int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, o); int ot = __shfl_xor_sync(0xFFFFFFFFu, ft, o);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; ft = ot; }
      }
      if (lane == 0) { l_s1_vals.data[item * 16 + k] = fv; l_s1_ids.data[item * 16 + k] = fi; sm_win = ft; }
    }
    __syncthreads();
    if (tid == sm_win) { bv[0]=bv[1]; bi[0]=bi[1]; bv[1]=bv[2]; bi[1]=bi[2]; bv[2]=bv[3]; bi[2]=bi[3]; bv[3]=NEG_INF; bi[3]=2147483647; }
  }
}""",

"q4_df_topk16_s2": r"""extern "C" __global__ OA_LB(256, 4) void q4_df_topk16_s2(int64_t coax_items, coax_v_s32 l_ctrl, coax_v_f32 l_s1_vals, coax_v_s32 l_s1_ids, coax_v_f32 l_supp_logits, coax_v_s32 l_supp_ids, coax_v_f32 l_out_vals, coax_v_s32 l_out_ids) {
  int item = (int)blockIdx.x;
  if ((int64_t)item >= coax_items || item >= 11) return;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, supp_n = (int)l_ctrl.data[4];
  const float NEG_INF = -3.402823466e+38f;
  float bv[4] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF};
  int32_t bi[4] = {2147483647, 2147483647, 2147483647, 2147483647};
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int idx = tid * 4 + j;
    float lv = NEG_INF; int32_t gi = 2147483647;
    if (idx < 512) { lv = l_s1_vals.data[item * 512 + idx]; gi = l_s1_ids.data[item * 512 + idx]; }
    else if ((idx - 512) < supp_n) { int sc = idx - 512; lv = l_supp_logits.data[item * 512 + sc]; gi = l_supp_ids.data[sc]; }
    if (lv > bv[3] || (lv == bv[3] && gi < bi[3])) {
      if (lv > bv[0] || (lv == bv[0] && gi < bi[0])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=lv; bi[0]=gi; }
      else if (lv > bv[1] || (lv == bv[1] && gi < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=lv; bi[1]=gi; }
      else if (lv > bv[2] || (lv == bv[2] && gi < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=lv; bi[2]=gi; }
      else { bv[3]=lv; bi[3]=gi; }
    }
  }
  __shared__ float sm_wv[8]; __shared__ int32_t sm_wi[8]; __shared__ int sm_wt[8], sm_win;
  for (int k = 0; k < 16; k++) {
    float wv = bv[0]; int32_t wi = bi[0]; int wt = tid;
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o); int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o); int ot = __shfl_xor_sync(0xFFFFFFFFu, wt, o);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
    }
    if (lane == 0) { sm_wv[sg] = wv; sm_wi[sg] = wi; sm_wt[sg] = wt; }
    __syncthreads();
    if (sg == 0) {
      float fv = (lane < 8) ? sm_wv[lane] : NEG_INF; int32_t fi = (lane < 8) ? sm_wi[lane] : 2147483647; int ft = (lane < 8) ? sm_wt[lane] : 999;
      #pragma unroll
      for (int o = 4; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, o); int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, o); int ot = __shfl_xor_sync(0xFFFFFFFFu, ft, o);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; ft = ot; }
      }
      if (lane == 0) { l_out_vals.data[item * 16 + k] = fv; l_out_ids.data[item * 16 + k] = fi; sm_win = ft; }
    }
    __syncthreads();
    if (tid == sm_win) { bv[0]=bv[1]; bi[0]=bi[1]; bv[1]=bv[2]; bi[1]=bi[2]; bv[2]=bv[3]; bi[2]=bi[3]; bv[3]=NEG_INF; bi[3]=2147483647; }
  }
}""",

"q4_df_conv_prepare": r"""extern "C" __global__ OA_LB(256, 6) void q4_df_conv_prepare(int64_t coax_items, int64_t l_base_k_off, coax_v_u16 l_x_bf16, coax_v_f32 l_proj_f32, coax_v_u16 l_base_k_bf16, coax_v_u16 l_y_out_bf16) {
  int item = (int)blockIdx.x;
  if ((int64_t)item >= coax_items || item >= 12) return;
  int tid = (int)threadIdx.x, ch0 = tid * 8, g = tid >> 1;
  int64_t p_off = (int64_t)item * 512, x_off = (int64_t)item * 2048;
  float d0 = coax_p_q4_bf16_round_f32(__ldg(&l_proj_f32.data[p_off + g]));
  float d1 = (item >= 1) ? coax_p_q4_bf16_round_f32(__ldg(&l_proj_f32.data[p_off + 128 + g])) : 0.0f;
  uint4 bk0 = __ldg(reinterpret_cast<const uint4 *>(&l_base_k_bf16.data[l_base_k_off + ch0]));
  uint4 x0  = __ldg(reinterpret_cast<const uint4 *>(&l_x_bf16.data[x_off + ch0]));
  uint4 bk1 = (item >= 1) ? __ldg(reinterpret_cast<const uint4 *>(&l_base_k_bf16.data[l_base_k_off + 2048 + ch0])) : make_uint4(0u,0u,0u,0u);
  uint4 x1  = (item >= 1) ? __ldg(reinterpret_cast<const uint4 *>(&l_x_bf16.data[(item - 1) * 2048 + ch0])) : make_uint4(0u,0u,0u,0u);
  const uint16_t *b0p = reinterpret_cast<const uint16_t *>(&bk0), *x0p = reinterpret_cast<const uint16_t *>(&x0);
  const uint16_t *b1p = reinterpret_cast<const uint16_t *>(&bk1), *x1p = reinterpret_cast<const uint16_t *>(&x1);
  uint4 out4; uint16_t *yp = reinterpret_cast<uint16_t *>(&out4);
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    float acc = (__uint_as_float((uint32_t)b0p[j] << 16) + d0) * __uint_as_float((uint32_t)x0p[j] << 16);
    if (item >= 1) acc += (__uint_as_float((uint32_t)b1p[j] << 16) + d1) * __uint_as_float((uint32_t)x1p[j] << 16);
    yp[j] = coax_p_q4_f32_to_bf16(acc);
  }
  *reinterpret_cast<uint4 *>(&l_y_out_bf16.data[x_off + ch0]) = out4;
}""",

"q4_df_conv_finish_rmsnorm": r"""extern "C" __global__ OA_LB(256, 4) void q4_df_conv_finish_rmsnorm(int64_t coax_items, int64_t l_base_k_off, int64_t l_norm_w_off, int64_t l_norm_start_row, float l_eps, coax_v_f32 l_sub_f32, coax_v_f32 l_proj_f32, coax_v_u16 l_base_k_bf16, coax_v_u16 l_res_inout_bf16, coax_v_u16 l_norm_w_bf16, coax_v_u16 l_norm_out_bf16) {
  int item = (int)blockIdx.x;
  if ((int64_t)item >= coax_items || item >= 12) return;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, ch0 = tid * 8, g = tid >> 1;
  int64_t p_off = (int64_t)item * 512, x_off = (int64_t)item * 2048;
  float d0 = coax_p_q4_bf16_round_f32(__ldg(&l_proj_f32.data[p_off + 256 + g]));
  float d1 = (item >= 1) ? coax_p_q4_bf16_round_f32(__ldg(&l_proj_f32.data[p_off + 384 + g])) : 0.0f;
  uint4 bk0 = __ldg(reinterpret_cast<const uint4 *>(&l_base_k_bf16.data[l_base_k_off + 4096 + ch0]));
  uint4 bk1 = (item >= 1) ? __ldg(reinterpret_cast<const uint4 *>(&l_base_k_bf16.data[l_base_k_off + 6144 + ch0])) : make_uint4(0u,0u,0u,0u);
  float4 s0a = __ldg(reinterpret_cast<const float4 *>(&l_sub_f32.data[x_off + ch0])), s0b = __ldg(reinterpret_cast<const float4 *>(&l_sub_f32.data[x_off + ch0 + 4]));
  float4 s1a = (item >= 1) ? __ldg(reinterpret_cast<const float4 *>(&l_sub_f32.data[(item - 1) * 2048 + ch0])) : make_float4(0.f,0.f,0.f,0.f);
  float4 s1b = (item >= 1) ? __ldg(reinterpret_cast<const float4 *>(&l_sub_f32.data[(item - 1) * 2048 + ch0 + 4])) : make_float4(0.f,0.f,0.f,0.f);
  uint4 r4 = *reinterpret_cast<const uint4 *>(&l_res_inout_bf16.data[x_off + ch0]);
  float s0v[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
  float s1v[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
  const uint16_t *b0p = reinterpret_cast<const uint16_t *>(&bk0), *b1p = reinterpret_cast<const uint16_t *>(&bk1);
  uint16_t *rp = reinterpret_cast<uint16_t *>(&r4);
  float sv[8], ss = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    float acc = (__uint_as_float((uint32_t)b0p[j] << 16) + d0) * coax_p_q4_bf16_round_f32(s0v[j]);
    if (item >= 1) acc += (__uint_as_float((uint32_t)b1p[j] << 16) + d1) * coax_p_q4_bf16_round_f32(s1v[j]);
    uint16_t sb = coax_p_q4_f32_to_bf16(coax_p_q4_bf16_round_f32(acc) + __uint_as_float((uint32_t)rp[j] << 16));
    rp[j] = sb; sv[j] = __uint_as_float((uint32_t)sb << 16); ss += sv[j] * sv[j];
  }
  *reinterpret_cast<uint4 *>(&l_res_inout_bf16.data[x_off + ch0]) = r4;
  if (item >= (int)l_norm_start_row) {
    __shared__ float sm_w[8];
    ss = coax_p_q4_warp_sum_f32(ss);
    if (lane == 0) sm_w[sg] = ss;
    __syncthreads();
    float rstd = rsqrtf((sm_w[0]+sm_w[1]+sm_w[2]+sm_w[3]+sm_w[4]+sm_w[5]+sm_w[6]+sm_w[7]) * (1.0f / 2048.0f) + l_eps);
    uint4 nw4 = __ldg(reinterpret_cast<const uint4 *>(&l_norm_w_bf16.data[l_norm_w_off + ch0])), no4;
    const uint16_t *nwp = reinterpret_cast<const uint16_t *>(&nw4); uint16_t *nop = reinterpret_cast<uint16_t *>(&no4);
    #pragma unroll
    for (int j = 0; j < 8; j++) nop[j] = coax_p_q4_f32_to_bf16(sv[j] * rstd * __uint_as_float((uint32_t)nwp[j] << 16));
    *reinterpret_cast<uint4 *>(&l_norm_out_bf16.data[(int64_t)(item - (int)l_norm_start_row) * 2048 + ch0]) = no4;
  }
}""",

"q4_mma_bf16_q8s": r"""extern "C" __global__ OA_LB(128, 6) void q4_mma_bf16_q8s(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_q_blk_off, float l_scale_out, coax_v_u32 l_qs, coax_v_u16 l_ds, coax_v_u32 l_x_bf16, coax_v_f32 l_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int fine16 = 0, preq8 = 0;
  if (l_rows < 0) { l_rows = -l_rows; fine16 = 1; }
  if (l_q_blk_off < 0) { l_q_blk_off = ~l_q_blk_off; preq8 = 1; }
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 31) != 0) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int64_t rtiles = fine16 ? ((l_rows + 15) >> 4) : (preq8 ? ((l_rows + 63) >> 6) : ((l_rows + 31) >> 5));
  int64_t rt = item % rtiles, tt = item / rtiles;
  int64_t r0 = fine16 ? (rt * 16) : (preq8 ? (rt * 64 + warp * 16) : (rt * 32 + (warp & 1) * 16));
  int64_t cta_t0 = fine16 ? (tt * 16) : (tt * 32);
  int64_t t0 = fine16 ? (cta_t0 + (warp & 1) * 8) : (preq8 ? cta_t0 : (cta_t0 + (warp >> 1) * 16));
  int cta_nt_max = fine16 ? 16 : 32;
  int cta_nt = (cta_t0 + cta_nt_max <= l_n_tokens) ? cta_nt_max : (int)(l_n_tokens - cta_t0);
  if (cta_nt <= 0) return;
  int n_sub8 = fine16 ? 1 : (preq8 ? 4 : 2);
  int k_start = fine16 ? (warp >> 1) : 0, k_step = fine16 ? 2 : 1;
  int blocks32 = (int)(l_cols >> 5), half_cols = (int)(l_cols >> 1), u4_row = blocks32 * 2;
  int64_t rl = r0 + g, rh = rl + 8;
  const uint32_t *qs_base = l_qs.data + l_q_blk_off * 8;
  __shared__ __align__(16) uint32_t sm_xq[32][68];
  __shared__ float    sm_xs[32][8];
  __shared__ float    sm_red[2][2][32][4];
  const float *pre_sc = preq8 ? reinterpret_cast<const float *>(l_x_bf16.data + l_n_tokens * (int64_t)blocks32 * 8) : nullptr;

  float c[4][4];
  #pragma unroll
  for (int s8 = 0; s8 < 4; s8++) c[s8][0] = c[s8][1] = c[s8][2] = c[s8][3] = 0.0f;
  for (int blk0 = 0; blk0 < blocks32; blk0 += 8) {
    int n_b = (blocks32 - blk0 < 8) ? (blocks32 - blk0) : 8;
    if (preq8) {
      for (int qi = tid; qi < cta_nt * n_b * 2; qi += 128) {
        int u4s = qi & 1, tb = qi >> 1, lb = tb % n_b, tk = tb / n_b;
        int64_t gblk = (cta_t0 + tk) * blocks32 + blk0 + lb;
        *reinterpret_cast<uint4 *>(&sm_xq[tk][lb * 8 + u4s * 4]) = __ldg(reinterpret_cast<const uint4 *>(&l_x_bf16.data[gblk * 8 + u4s * 4]));
      }
      for (int si = tid; si < cta_nt * n_b; si += 128) {
        int lb = si % n_b, tk = si / n_b;
        sm_xs[tk][lb] = __ldg(&pre_sc[(cta_t0 + tk) * blocks32 + blk0 + lb]);
      }
    } else {
      for (int qi = tid; qi < cta_nt * n_b * 8; qi += 128) {
        int sub = qi & 7, tb = qi >> 3, lb = tb % n_b, tk = tb / n_b;
        int xcol = (blk0 + lb) * 16 + sub * 2;
        const uint32_t *xp = l_x_bf16.data + (cta_t0 + tk) * half_cols + xcol;
        uint32_t u0 = __ldg(&xp[0]), u1 = __ldg(&xp[1]);
        float v0 = __uint_as_float(u0 << 16), v1 = __uint_as_float(u0 & 0xFFFF0000u);
        float v2 = __uint_as_float(u1 << 16), v3 = __uint_as_float(u1 & 0xFFFF0000u);
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        float sc = m * (1.0f / 127.0f), inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        sm_xq[tk][lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv);
        if (sub == 0) sm_xs[tk][lb] = sc;
      }
    }
    int64_t bi_l0 = l_q_blk_off + rl * blocks32 + blk0, bi_h0 = l_q_blk_off + rh * blocks32 + blk0;
    uint32_t dsp_l = (rl < l_rows && t * 2 < n_b) ? ((uint32_t)__ldg(&l_ds.data[bi_l0 + t * 2]) | ((t * 2 + 1 < n_b ? (uint32_t)__ldg(&l_ds.data[bi_l0 + t * 2 + 1]) : 0u) << 16)) : 0u;
    uint32_t dsp_h = (rh < l_rows && t * 2 < n_b) ? ((uint32_t)__ldg(&l_ds.data[bi_h0 + t * 2]) | ((t * 2 + 1 < n_b ? (uint32_t)__ldg(&l_ds.data[bi_h0 + t * 2 + 1]) : 0u) << 16)) : 0u;
    __syncthreads();
    if (r0 < l_rows) {
      int w_toff = (int)(t0 - cta_t0);
      for (int lb = k_start; lb < n_b; lb += k_step * 2) {
        int lb1 = lb + k_step;
        uint4 q0 = oa_fetch_a_m16k32_u4(qs_base, rl, rh, l_rows, (blk0 + lb) * 2, u4_row, 0, t);
        uint4 q1 = (lb1 < n_b) ? oa_fetch_a_m16k32_u4(qs_base, rl, rh, l_rows, (blk0 + lb1) * 2, u4_row, 0, t) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
          int cur_lb = (p == 0) ? lb : lb1;
          if (cur_lb < n_b) {
            int src_ds = g * 4 + (cur_lb >> 1);
            uint32_t pl = __shfl_sync(0xFFFFFFFFu, dsp_l, src_ds), ph = __shfl_sync(0xFFFFFFFFu, dsp_h, src_ds);
            float sl = oa_q8s_f16_to_f32((uint16_t)((cur_lb & 1) ? (pl >> 16) : pl)), sh = oa_q8s_f16_to_f32((uint16_t)((cur_lb & 1) ? (ph >> 16) : ph));
            uint32_t a0, a1, a2, a3;
            oa_shfl_a_m16k32_u4((p == 0) ? q0 : q1, t, a0, a1, a2, a3);
            #pragma unroll
            for (int s8 = 0; s8 < 4; s8++) {
              if (s8 < n_sub8 && w_toff + s8 * 8 < cta_nt) {
                int ltk = w_toff + s8 * 8 + g, tk0 = w_toff + s8 * 8 + t * 2, tk1 = tk0 + 1;
                uint32_t b0 = (ltk < cta_nt) ? sm_xq[ltk][cur_lb * 8 + t] : 0u, b1 = (ltk < cta_nt) ? sm_xq[ltk][cur_lb * 8 + 4 + t] : 0u;
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                float sx0 = (tk0 < cta_nt) ? sm_xs[tk0][cur_lb] : 0.0f, sx1 = (tk1 < cta_nt) ? sm_xs[tk1][cur_lb] : 0.0f;
                c[s8][0] = __fmaf_rn((float)d0, sl * sx0, c[s8][0]); c[s8][1] = __fmaf_rn((float)d1, sl * sx1, c[s8][1]);
                c[s8][2] = __fmaf_rn((float)d2, sh * sx0, c[s8][2]); c[s8][3] = __fmaf_rn((float)d3, sh * sx1, c[s8][3]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (fine16) {
    int wn = warp & 1, wk = warp >> 1;
    sm_red[wk][wn][lane][0] = c[0][0]; sm_red[wk][wn][lane][1] = c[0][1]; sm_red[wk][wn][lane][2] = c[0][2]; sm_red[wk][wn][lane][3] = c[0][3];
    __syncthreads();
    if (wk != 0) return;
    c[0][0] = sm_red[0][wn][lane][0] + sm_red[1][wn][lane][0]; c[0][1] = sm_red[0][wn][lane][1] + sm_red[1][wn][lane][1];
    c[0][2] = sm_red[0][wn][lane][2] + sm_red[1][wn][lane][2]; c[0][3] = sm_red[0][wn][lane][3] + sm_red[1][wn][lane][3];
  }
  #pragma unroll
  for (int s8 = 0; s8 < 4; s8++) {
    int64_t tb = t0 + s8 * 8;
    if (s8 < n_sub8 && tb < l_n_tokens) {
      int64_t tk0 = tb + t * 2, tk1 = tk0 + 1;
      if (rl < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rl] = c[s8][0] * l_scale_out; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rl] = c[s8][1] * l_scale_out; }
      if (rh < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rh] = c[s8][2] * l_scale_out; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rh] = c[s8][3] * l_scale_out; }
    }
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_mma_bf16_u32": r"""extern "C" __global__ OA_LB(128, 6) void q4_mma_bf16_u32(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tokens, int64_t l_w_u32_off, coax_v_u32 l_w_u32, coax_v_u32 l_x_bf16, coax_v_f32 l_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items || l_rows <= 0 || l_cols <= 0 || l_n_tokens <= 0 || (l_cols & 31) != 0) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int64_t rtiles = (l_rows + 31) >> 5;
  int64_t r0 = (item % rtiles) * 32 + (warp & 1) * 16;
  int64_t t0 = (item / rtiles) * 16 + (warp >> 1) * 8;
  int half_cols = (int)(l_cols >> 1), k16_cnt = (int)(l_cols >> 4);
  int64_t rl = r0 + g, rh = rl + 8;
  bool ok_l = (rl < l_rows), ok_h = (rh < l_rows), ok_x = (t0 + g < l_n_tokens);
  const uint32_t *wl_p = l_w_u32.data + l_w_u32_off + (ok_l ? rl : 0) * half_cols;
  const uint32_t *wh_p = l_w_u32.data + l_w_u32_off + (ok_h ? rh : 0) * half_cols;
  const uint32_t *xb_p = l_x_bf16.data + (ok_x ? (t0 + g) : 0) * half_cols;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  for (int ks = 0; ks < k16_cnt; ks++) {
    int col = ks * 8 + t;
    uint32_t a0 = ok_l ? __ldg(&wl_p[col]) : 0u, a2 = ok_l ? __ldg(&wl_p[col + 4]) : 0u;
    uint32_t a1 = ok_h ? __ldg(&wh_p[col]) : 0u, a3 = ok_h ? __ldg(&wh_p[col + 4]) : 0u;
    uint32_t b0 = ok_x ? __ldg(&xb_p[col]) : 0u, b1 = ok_x ? __ldg(&xb_p[col + 4]) : 0u;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  int64_t tk0 = t0 + t * 2, tk1 = tk0 + 1;
  if (rl < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rl] = c0; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rl] = c1; }
  if (rh < l_rows) { if (tk0 < l_n_tokens) l_out.data[tk0 * l_rows + rh] = c2; if (tk1 < l_n_tokens) l_out.data[tk1 * l_rows + rh] = c3; }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_swiglu_mul": r"""extern "C" __global__ void q4_swiglu_mul(int64_t coax_items, int64_t l_total, coax_v_f32 l_gate_in, coax_v_f32 l_up_in, coax_v_f32 l_out_buf) {
  if (l_total < 0) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = -l_total, n_ff = l_gate_in.count - l_up_in.count;
    if (idx < tot && idx < coax_items && n_ff > 0) {
      int64_t off = (idx / n_ff) * (2 * n_ff) + (idx % n_ff);
      float g = l_gate_in.data[off];
      l_out_buf.data[idx] = coax_p_q4_silu(g) * l_up_in.data[off];
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_qsa_score_blocks_nb16": r"""extern "C" __global__ OA_LB(128, 4) void q4_qsa_score_blocks_nb16(int64_t coax_items, int64_t l_n_q, int64_t l_btiles, int64_t l_score_stride, int64_t l_past_len, int64_t l_n_idx_heads, int64_t l_idx_dim, coax_v_f32 l_q_idx, coax_v_u16 l_idx_k_pool_cache, coax_v_f32 l_scores_out) {
#if OA_SM120A_ENABLED || OA_SM90A_ENABLED
  if (l_n_idx_heads == -4 && l_idx_dim == 128) {
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items || l_n_q <= 0 || l_btiles <= 0) return;
    int64_t qt_tile = item / l_btiles;
    int64_t b_base  = (item % l_btiles) * 16;
    int64_t t0      = qt_tile * 64;
    int nq64        = (t0 + 64 <= l_n_q) ? 64 : (int)(l_n_q - t0);
    int64_t max_b   = (l_past_len + t0 + nq64) >> 2;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, g = lane >> 2, lt = lane & 3;
    __shared__ __align__(16) uint16_t sm_k[16][136];
    auto pk_f16x2_to_bf16x2 = [&](uint32_t u) -> uint32_t {
      float f0 = coax_cu_f16_to_f32(u & 0xFFFFu), f1 = coax_cu_f16_to_f32(u >> 16);
      if (!isfinite(f0)) f0 = (f0 > 0.0f) ? 65504.0f : ((f0 < 0.0f) ? -65504.0f : 0.0f);
      if (!isfinite(f1)) f1 = (f1 > 0.0f) ? 65504.0f : ((f1 < 0.0f) ? -65504.0f : 0.0f);
      uint32_t out;
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(f0), "f"(f1));
      return out;
    };
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int u4_i = tid + i * 128, lb = u4_i >> 4, c8 = (u4_i & 15) * 8;
      int64_t gb = b_base + lb;
      uint4 kv = (gb < max_b)
        ? __ldg(reinterpret_cast<const uint4 *>(&l_idx_k_pool_cache.data[gb * 128 + c8]))
        : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(&sm_k[lb][c8]) = make_uint4(
        pk_f16x2_to_bf16x2(kv.x), pk_f16x2_to_bf16x2(kv.y),
        pk_f16x2_to_bf16x2(kv.z), pk_f16x2_to_bf16x2(kv.w));
    }
    __syncthreads();
    int64_t q_warp = t0 + sg * 16;
    int nq_w = (q_warp < l_n_q) ? ((l_n_q - q_warp > 16) ? 16 : (int)(l_n_q - q_warp)) : 0;
    if (nq_w <= 0) return;
    float tot0[4] = {0.f, 0.f, 0.f, 0.f}, tot1[4] = {0.f, 0.f, 0.f, 0.f};
    auto ld_q_bf16x2 = [&](int qr, int ih, int col) -> uint32_t {
      if (qr >= nq_w) return 0u;
      float2 fq = oa_sm120_ldg_f2(&l_q_idx.data[(q_warp + qr) * 512 + ih * 128 + col]);
      uint32_t out;
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(fq.x), "f"(fq.y));
      return out;
    };
    #pragma unroll
    for (int ih = 0; ih < 4; ih++) {
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int ks = 0; ks < 8; ks++) {
        int d0 = ks * 16 + lt * 2;
        uint32_t a0 = ld_q_bf16x2(g, ih, d0), a1 = ld_q_bf16x2(g + 8, ih, d0);
        uint32_t a2 = ld_q_bf16x2(g, ih, d0 + 8), a3 = ld_q_bf16x2(g + 8, ih, d0 + 8);
        uint32_t b00 = *reinterpret_cast<const uint32_t *>(&sm_k[g][d0]);
        uint32_t b01 = *reinterpret_cast<const uint32_t *>(&sm_k[g][d0 + 8]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
        uint32_t b10 = *reinterpret_cast<const uint32_t *>(&sm_k[g + 8][d0]);
        uint32_t b11 = *reinterpret_cast<const uint32_t *>(&sm_k[g + 8][d0 + 8]);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        tot0[i] += fmaxf(s0[i], 0.0f);
        tot1[i] += fmaxf(s1[i], 0.0f);
      }
    }
    const float inv_sqrt = 0.08838834764831845f;
    auto st_sc = [&](int qr, int blk_off, float v) {
      if (qr >= nq_w) return;
      int64_t gb = b_base + blk_off;
      int64_t nb_q = (l_past_len + q_warp + qr + 1) >> 2;
      if (gb < nb_q) l_scores_out.data[(q_warp + qr) * l_score_stride + gb] = v * inv_sqrt;
    };
    st_sc(g,     lt * 2 + 0, tot0[0]); st_sc(g,     lt * 2 + 1, tot0[1]);
    st_sc(g + 8, lt * 2 + 0, tot0[2]); st_sc(g + 8, lt * 2 + 1, tot0[3]);
    st_sc(g,     8 + lt * 2 + 0, tot1[0]); st_sc(g,     8 + lt * 2 + 1, tot1[1]);
    st_sc(g + 8, 8 + lt * 2 + 0, tot1[2]); st_sc(g + 8, 8 + lt * 2 + 1, tot1[3]);
    return;
  }
#endif
  if (l_n_idx_heads == 4 && l_idx_dim == 128) {
    int64_t item = (int64_t)blockIdx.x;
    if (item >= coax_items || l_n_q <= 0 || l_btiles <= 0) return;
    int64_t qt_tile = item / l_btiles;
    int64_t b_base = (item % l_btiles) * 4;
    int64_t t0 = qt_tile * 16;
    int nq = (t0 + 16 <= l_n_q) ? 16 : (int)(l_n_q - t0);
    float inv_sqrt = 1.0f / sqrtf(128.0f);
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int64_t b = b_base + sg;
    int64_t max_b = (l_past_len + t0 + nq) >> 2;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (b < max_b) {
      uint2 kv = __ldg(reinterpret_cast<const uint2 *>(&l_idx_k_pool_cache.data[b * 128 + lane * 4]));
      k0 = coax_cu_f16_to_f32(kv.x & 0xffffu);
      k1 = coax_cu_f16_to_f32(kv.x >> 16);
      k2 = coax_cu_f16_to_f32(kv.y & 0xffffu);
      k3 = coax_cu_f16_to_f32(kv.y >> 16);
    }
    __shared__ float4 sh_q[4][4][32];
    for (int qb0 = 0; qb0 < nq; qb0 += 4) {
      int qt_ld = qb0 + sg;
      if (qt_ld < nq) {
        const float4 *qp = reinterpret_cast<const float4 *>(&l_q_idx.data[(t0 + qt_ld) * 512 + lane * 4]);
        sh_q[sg][0][lane] = __ldg(&qp[0]);
        sh_q[sg][1][lane] = __ldg(&qp[32]);
        sh_q[sg][2][lane] = __ldg(&qp[64]);
        sh_q[sg][3][lane] = __ldg(&qp[96]);
      }
      __syncthreads();
      int nd = (qb0 + 4 <= nq) ? 4 : (nq - qb0);
      for (int dq = 0; dq < nd; dq++) {
        int qt = qb0 + dq;
        int64_t nb_q = (l_past_len + t0 + qt + 1) >> 2;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (b < nb_q) {
          float4 q0 = sh_q[dq][0][lane]; s0 = q0.x * k0 + q0.y * k1 + q0.z * k2 + q0.w * k3;
          float4 q1 = sh_q[dq][1][lane]; s1 = q1.x * k0 + q1.y * k1 + q1.z * k2 + q1.w * k3;
          float4 q2 = sh_q[dq][2][lane]; s2 = q2.x * k0 + q2.y * k1 + q2.z * k2 + q2.w * k3;
          float4 q3 = sh_q[dq][3][lane]; s3 = q3.x * k0 + q3.y * k1 + q3.z * k2 + q3.w * k3;
        }
        float d0 = coax_p_q4_warp_sum_f32(s0);
        float d1 = coax_p_q4_warp_sum_f32(s1);
        float d2 = coax_p_q4_warp_sum_f32(s2);
        float d3 = coax_p_q4_warp_sum_f32(s3);
        if (lane == 0 && b < nb_q) {
          float tot = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
          l_scores_out.data[(t0 + qt) * l_score_stride + b] = tot * inv_sqrt;
        }
      }
      if (qb0 + 4 < nq) __syncthreads();
    }
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_qsa_select_topk": r"""extern "C" __global__ OA_LB(256, 6) void q4_qsa_select_topk(int64_t coax_items, int64_t l_past_len, int64_t l_disable_qsa, int64_t l_max_blocks_keep, int64_t l_score_stride, int64_t l_sel_stride, coax_v_s32 l_pos3d, coax_v_f32 l_scores_in, coax_v_s32 l_sel_indices, coax_v_s32 l_sel_counts) {
  int64_t item = (int64_t)blockIdx.x;
  if (item >= coax_items) return;
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t eff_past = (l_past_len < 0) ? (int64_t)l_pos3d.data[(-l_past_len) * 3] : l_past_len;
  if (eff_past < 0) { if (tid == 0) l_sel_counts.data[item] = 0; return; }
  int64_t tok = item;
  int64_t seq_len = eff_past + tok + 1;
  int n_blocks = (int)(seq_len >> 2);
  int tail_rem = (int)(seq_len & 3);
  int max_keep = (int)l_max_blocks_keep;
  int fast_rad8 = (l_disable_qsa < 0) ? 1 : 0;
  if (fast_rad8) l_disable_qsa = 0;
  if (l_disable_qsa != 0 || n_blocks <= max_keep) {
    if (tid == 0) l_sel_counts.data[tok] = -(int32_t)seq_len;
    return;
  }
  int64_t sel_base = tok * l_sel_stride;
  int64_t sc_base  = tok * l_score_stride;
  __shared__ uint32_t sh_hist[256];
  __shared__ uint32_t sh_wsum[8];
  __shared__ uint64_t sh_pref;
  __shared__ int sh_rem;
  __shared__ int sh_done;
  __shared__ int sh_base;

  if (tid == 0) { sh_pref = 0ULL; sh_rem = max_keep; sh_done = 0; sh_base = 0; }
  int cached = (n_blocks <= 1024) ? 1 : 0;
  uint64_t rk0 = 0ULL, rk1 = 0ULL, rk2 = 0ULL, rk3 = 0ULL;
  if (cached) {
    if (tid       < n_blocks) rk0 = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + tid]),       tid);
    if (tid + 256 < n_blocks) rk1 = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + tid + 256]), tid + 256);
    if (tid + 512 < n_blocks) rk2 = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + tid + 512]), tid + 512);
    if (tid + 768 < n_blocks) rk3 = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + tid + 768]), tid + 768);
  }
  int ntiles = (n_blocks + 255) >> 8;
  if (fast_rad8) {
    for (int p = 0; p < 7; p++) {
      int bits = (p < 6) ? 8 : 4;
      int nbins = 1 << bits;
      uint32_t mask_d = (uint32_t)(nbins - 1);
      uint32_t shift = (p < 6) ? (uint32_t)(44 - p * 8) : 0u;
      uint32_t p_sh = shift + (uint32_t)bits;
      if (tid < nbins) sh_hist[tid] = 0u;
      __syncthreads();
      uint64_t pref = sh_pref;
      if (cached) {
        if (tid       < n_blocks && (p == 0 || (rk0 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk0 >> shift) & mask_d)], 1u);
        if (tid + 256 < n_blocks && (p == 0 || (rk1 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk1 >> shift) & mask_d)], 1u);
        if (tid + 512 < n_blocks && (p == 0 || (rk2 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk2 >> shift) & mask_d)], 1u);
        if (tid + 768 < n_blocks && (p == 0 || (rk3 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk3 >> shift) & mask_d)], 1u);
      } else {
        for (int tile = 0; tile < ntiles; tile++) {
          int b = tile * 256 + tid;
          if (b < n_blocks) {
            uint64_t key = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + b]), b);
            if (p == 0 || (key >> p_sh) == pref) atomicAdd(&sh_hist[(int)((key >> shift) & mask_d)], 1u);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        int rem_k = sh_rem, acc_above = 0, chosen_d = 0, chosen_cnt = 0;
        for (int d = nbins - 1; d >= 0; d--) {
          int cd = (int)sh_hist[d];
          if (acc_above + cd >= rem_k) { chosen_d = d; chosen_cnt = cd; break; }
          acc_above += cd;
        }
        uint64_t npref = (sh_pref << bits) | (uint64_t)chosen_d;
        int nrem = rem_k - acc_above;
        int done = (chosen_cnt == nrem) ? 1 : 0;
        sh_pref = done ? (npref << shift) : npref;
        sh_rem = nrem;
        sh_done = done;
      }
      __syncthreads();
      if (sh_done) break;
    }
  } else {
    for (int p = 0; p < 13; p++) {
      uint32_t shift = (uint32_t)((12 - p) * 4);
      uint32_t p_sh = shift + 4u;
      if (tid < 16) sh_hist[tid] = 0u;
      __syncthreads();
      uint64_t pref = sh_pref;
      if (cached) {
        if (tid       < n_blocks && (p == 0 || (rk0 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk0 >> shift) & 15ULL)], 1u);
        if (tid + 256 < n_blocks && (p == 0 || (rk1 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk1 >> shift) & 15ULL)], 1u);
        if (tid + 512 < n_blocks && (p == 0 || (rk2 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk2 >> shift) & 15ULL)], 1u);
        if (tid + 768 < n_blocks && (p == 0 || (rk3 >> p_sh) == pref)) atomicAdd(&sh_hist[(int)((rk3 >> shift) & 15ULL)], 1u);
      } else {
        for (int tile = 0; tile < ntiles; tile++) {
          int b = tile * 256 + tid;
          if (b < n_blocks) {
            uint64_t key = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + b]), b);
            if (p == 0 || (key >> p_sh) == pref) atomicAdd(&sh_hist[(int)((key >> shift) & 15ULL)], 1u);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        int rem_k = sh_rem, acc_above = 0, chosen_d = 0, chosen_cnt = 0;
        for (int d = 15; d >= 0; d--) {
          int cd = (int)sh_hist[d];
          if (acc_above + cd >= rem_k) { chosen_d = d; chosen_cnt = cd; break; }
          acc_above += cd;
        }
        uint64_t npref = (sh_pref << 4) | (uint64_t)chosen_d;
        int nrem = rem_k - acc_above;
        int done = (chosen_cnt == nrem) ? 1 : 0;
        sh_pref = done ? (npref << shift) : npref;
        sh_rem = nrem;
        sh_done = done;
      }
      __syncthreads();
      if (sh_done) break;
    }
  }
  uint64_t thresh = sh_pref;
  for (int tile = 0; tile < ntiles; tile++) {
    int b = tile * 256 + tid;
    uint64_t key = 0ULL;
    if (b < n_blocks) {
      if (cached) { key = (tile == 0) ? rk0 : ((tile == 1) ? rk1 : ((tile == 2) ? rk2 : rk3)); }
      else        { key = coax_p_q4_qsa_block_key(__ldg(&l_scores_in.data[sc_base + b]), b); }
    }
    int hit = (b < n_blocks && key >= thresh) ? 1 : 0;
    uint32_t m = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) sh_wsum[warp] = (uint32_t)__popc(m);
    __syncthreads();
    int w_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (w < warp) w_off += (int)sh_wsum[w];
    int l_off = __popc(m & ((1u << lane) - 1u));
    int base = sh_base;
    if (hit) {
      int rk_i = base + w_off + l_off;
      if (rk_i < max_keep) {
        int32_t c4 = (int32_t)(b * 4);
        int64_t oi = sel_base + (int64_t)rk_i * 4;
        if ((l_sel_stride & 3) == 0) {
          *reinterpret_cast<int4 *>(&l_sel_indices.data[oi]) = make_int4(c4, c4 + 1, c4 + 2, c4 + 3);
        } else {
          l_sel_indices.data[oi + 0] = c4;
          l_sel_indices.data[oi + 1] = c4 + 1;
          l_sel_indices.data[oi + 2] = c4 + 2;
          l_sel_indices.data[oi + 3] = c4 + 3;
        }
      }
    }
    if (tile + 1 < ntiles) {
      __syncthreads();
      if (tid == 0) {
        int tsum = 0;
        for (int w = 0; w < 8; w++) tsum += (int)sh_wsum[w];
        sh_base = base + tsum;
      }
      __syncthreads();
    }
  }
  if (tid < tail_rem) {
    l_sel_indices.data[sel_base + (int64_t)max_keep * 4 + tid] = (int32_t)(n_blocks * 4 + tid);
  }
  if (tid == 0) l_sel_counts.data[tok] = (int32_t)(max_keep * 4 + tail_rem);
}""",

"q4_qsa_union4": r"""extern "C" __global__ OA_LB(256, 2) void q4_qsa_union4(int64_t coax_items, int64_t l_n_tokens, int64_t l_past_len, int64_t l_sel_stride, int64_t l_union_stride, coax_v_s32 l_sel_indices, coax_v_s32 l_sel_counts, coax_v_u32 l_union_out, coax_v_s32 l_union_counts) {
  __shared__ uint32_t sm_u[8192];
  __shared__ int sm_wsum[8];
  __shared__ int sm_tot;
  if (l_n_tokens < 0) {
    int64_t item = (int64_t)blockIdx.x;
    int ntok = (int)(-l_n_tokens);
    int tok0 = (int)item * 16;
    if (item >= coax_items || tok0 >= ntok) return;
    int nq = (tok0 + 16 <= ntok) ? 16 : (ntok - tok0);
    int max_pos = (int)l_past_len + tok0 + nq - 1;
    if (max_pos < 0) { if (threadIdx.x == 0) l_union_counts.data[item] = 0; return; }
    int n_blks = (max_pos >> 2) + 1;
    if (n_blks > 65536) n_blks = 65536;
    int tid = (int)threadIdx.x;
    int64_t ubase = item * l_union_stride;
    int all_dense = 1;
    #pragma unroll
    for (int q = 0; q < 16; q++) {
      if (q < nq && (int)l_sel_counts.data[tok0 + q] >= 0) all_dense = 0;
    }
    if (all_dense && n_blks <= (int)l_union_stride) {
      for (int b = tid; b < n_blks; b += 256) {
        uint32_t m16 = 0u;
        #pragma unroll
        for (int q = 0; q < 16; q++) {
          if (q < nq && b <= (((int)l_past_len + tok0 + q) >> 2)) m16 |= (1u << q);
        }
        l_union_out.data[ubase + b] = ((uint32_t)b << 16) | m16;
      }
      if (tid == 0) l_union_counts.data[item] = (int32_t)n_blks;
      return;
    }
    int q = tid >> 4, sub = tid & 15;
    int warp = tid >> 5, lane = tid & 31;
    int u_tot = 0;
    for (int b_win = 0; b_win < n_blks; b_win += 16384) {
      int win_blks = (n_blks - b_win > 16384) ? 16384 : (n_blks - b_win);
      int n_u32 = (win_blks + 1) >> 1;
      for (int i = tid; i < n_u32; i += 256) sm_u[i] = 0u;
      __syncthreads();
      if (q < nq) {
        int rc = (int)l_sel_counts.data[tok0 + q];
        int pq = (int)l_past_len + tok0 + q;
        uint32_t bit = 1u << q;
        if (rc < 0) {
          int b_end = (pq >> 2) - b_win;
          if (b_end >= win_blks) b_end = win_blks - 1;
          for (int lb = sub; lb <= b_end; lb += 16) {
            if (lb >= 0) atomicOr(&sm_u[lb >> 1], bit << ((lb & 1) * 16));
          }
        } else {
          int nb = rc >> 2;
          if (nb > 512) nb = 512;
          const int32_t *sp = l_sel_indices.data + (int64_t)(tok0 + q) * l_sel_stride;
          for (int r = sub; r < nb; r += 16) {
            int lb = (int)(sp[r * 4] >> 2) - b_win;
            if ((uint32_t)lb < (uint32_t)win_blks) atomicOr(&sm_u[lb >> 1], bit << ((lb & 1) * 16));
          }
          if (sub == 0 && ((pq + 1) & 3) != 0) {
            int lb = (pq >> 2) - b_win;
            if ((uint32_t)lb < (uint32_t)win_blks) atomicOr(&sm_u[lb >> 1], bit << ((lb & 1) * 16));
          }
        }
      }
      __syncthreads();
      for (int b0 = 0; b0 < win_blks; b0 += 256) {
        int lb = b0 + tid;
        uint32_t m16 = (lb < win_blks) ? ((sm_u[lb >> 1] >> ((lb & 1) * 16)) & 0xFFFFu) : 0u;
        unsigned bm = __ballot_sync(0xFFFFFFFFu, m16 != 0u);
        if (lane == 0) sm_wsum[warp] = (int)__popc(bm);
        __syncthreads();
        int woff = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) if (w < warp) woff += sm_wsum[w];
        int loff = __popc(bm & ((1u << lane) - 1u));
        if (m16 != 0u && u_tot + woff + loff < (int)l_union_stride) {
          l_union_out.data[ubase + u_tot + woff + loff] = ((uint32_t)(b_win + lb) << 16) | m16;
        }
        u_tot += (sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3]) + (sm_wsum[4] + sm_wsum[5] + sm_wsum[6] + sm_wsum[7]);
        __syncthreads();
      }
    }
    if (tid == 0) l_union_counts.data[item] = (int32_t)((u_tot < (int)l_union_stride) ? u_tot : (int)l_union_stride);
    return;
  }
  int64_t item = (int64_t)blockIdx.x, tok0 = item * 4;
  if (item >= coax_items || tok0 >= l_n_tokens) return;
  int nq = (tok0 + 4 <= l_n_tokens) ? 4 : (int)(l_n_tokens - tok0);
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int64_t max_pos = l_past_len + tok0 + nq - 1;
  if (max_pos < 0) { if (tid == 0) l_union_counts.data[item] = 0; return; }
  int64_t max_b = max_pos >> 2, ubase = item * l_union_stride;
  int rc_arr[4] = {0, 0, 0, 0}, all_dense = 1;
  #pragma unroll
  for (int q = 0; q < 4; q++) {
    if (q < nq) { rc_arr[q] = (int)l_sel_counts.data[tok0 + q]; if (rc_arr[q] >= 0) all_dense = 0; }
  }
  if (all_dense && max_b + 1 <= l_union_stride) {
    for (int64_t b = tid; b <= max_b; b += 256) {
      uint32_t m4 = 0u;
      #pragma unroll
      for (int q = 0; q < 4; q++) if (q < nq && rc_arr[q] < 0 && b <= ((l_past_len + tok0 + q) >> 2)) m4 |= (1u << q);
      l_union_out.data[ubase + b] = ((uint32_t)b << 4) | m4;
    }
    if (tid == 0) l_union_counts.data[item] = (int32_t)(max_b + 1);
    return;
  }
  if (max_b < 16384) {
    int words = (int)(max_b >> 3) + 1;
    for (int i = tid; i < words; i += 256) sm_u[i] = 0u;
    if (tid == 0) sm_tot = 0;
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q < nq) {
        int rc = rc_arr[q]; int64_t pos_q = l_past_len + tok0 + q;
        if (rc < 0) {
          int b_end = (int)(pos_q >> 2);
          for (int b = tid; b <= b_end; b += 256) atomicOr(&sm_u[b >> 3], (1u << q) << ((b & 7) * 4));
        } else {
          int nb = rc >> 2; if (nb > 512) nb = 512;
          const int32_t *si = l_sel_indices.data + (tok0 + q) * l_sel_stride;
          for (int r = tid; r < nb; r += 256) {
            int b = (int)(si[r * 4] >> 2);
            if ((uint32_t)b <= (uint32_t)max_b) atomicOr(&sm_u[b >> 3], (1u << q) << ((b & 7) * 4));
          }
          if (tid == 0 && ((pos_q + 1) & 3) != 0) { int tb = (int)(pos_q >> 2); atomicOr(&sm_u[tb >> 3], (1u << q) << ((tb & 7) * 4)); }
        }
      }
    }
    __syncthreads();
    for (int ch = 0; ch < words; ch += 256) {
      int wi = ch + tid; uint32_t w = (wi < words) ? sm_u[wi] : 0u;
      int cnt = 0;
      #pragma unroll
      for (int s = 0; s < 8; s++) cnt += (((w >> (s * 4)) & 15u) != 0u) ? 1 : 0;
      int p = cnt;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) { int up = __shfl_up_sync(0xFFFFFFFFu, p, d); if (lane >= d) p += up; }
      if (lane == 31) sm_wsum[warp] = p;
      __syncthreads();
      if (warp == 0) {
        int wp = (lane < 8) ? sm_wsum[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) { int up = __shfl_up_sync(0xFFFFFFFFu, wp, d); if (lane >= d) wp += up; }
        if (lane < 8) sm_wsum[lane] = wp;
      }
      __syncthreads();
      int base_o = sm_tot + ((warp > 0) ? sm_wsum[warp - 1] : 0) + (p - cnt);
      #pragma unroll
      for (int s = 0; s < 8; s++) {
        uint32_t m4 = (w >> (s * 4)) & 15u;
        if (m4 != 0u && base_o < (int)l_union_stride) { l_union_out.data[ubase + base_o] = ((uint32_t)(wi * 8 + s) << 4) | m4; base_o++; }
      }
      int chunk_tot = sm_wsum[7];
      __syncthreads();
      if (tid == 0) sm_tot += chunk_tot;
      __syncthreads();
    }
    if (tid == 0) l_union_counts.data[item] = (int32_t)(sm_tot < (int)l_union_stride ? sm_tot : (int)l_union_stride);
    return;
  }
  __ORIGINAL_BODY__
}""",

"q4_hc_gdn_coop_1": r"""extern "C" __global__ OA_LB_COOP_FAST void q4_hc_gdn_coop_1(int64_t coax_items, int64_t l_n_ctas, int64_t l_apply_combine, int64_t l_merged_down, int64_t l_split_inject, int64_t l_down_blk_off, int64_t l_inj_blk_off, int64_t l_up_blk_off, int64_t l_qkv_merged, int64_t l_qkv_mode, int64_t l_qkv_blk_off, int64_t l_gate_mode, int64_t l_gate_blk_off, int64_t l_ba_merged, int64_t l_ba_mode, int64_t l_ba_qtype, int64_t l_ba_row_bytes, int64_t l_ba_blk_off, int64_t l_alpha_mode, int64_t l_alpha_qtype, int64_t l_alpha_row_bytes, int64_t l_alpha_blk_off, int64_t l_out_mode, int64_t l_out_blk_off, int64_t l_use_bf16, float l_eps, coax_v_u32 l_sync_words, coax_v_f32 l_prev_inj, coax_v_f32 l_prev_blk_out, coax_v_f32 l_res_hc_inout, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs, coax_v_u32 l_xn_dm, coax_v_u32 l_qs_hc, coax_v_u16 l_ds_hc, coax_v_f32 l_down_buf, coax_v_f32 l_inj_sep_buf, coax_v_f32 l_inject_out, coax_v_f32 l_cur_buf, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_u32 l_w_qkv_u32, coax_v_u32 l_w_gate_u32, coax_v_u16 l_w_ba_u16, coax_v_u16 l_w_alpha_u16, coax_v_u32 l_w_out_u32, coax_v_u32 l_grids, coax_v_f32 l_qkv_buf, coax_v_f32 l_z_buf, coax_v_f32 l_ba_buf, coax_v_f32 l_alpha_buf, coax_v_f32 l_w_conv, coax_v_f32 l_hist, coax_v_f32 l_conv_out, coax_v_f32 l_ssm_a, coax_v_f32 l_ssm_dt_bias, coax_v_f32 l_ssm_norm, coax_v_u16 l_state_bf16, coax_v_f32 l_state_f32, coax_v_f32 l_raw_ho, coax_v_f32 l_gdn_out) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (blockDim.x != 256u) __trap();
  int64_t coax_item = (int64_t)blockIdx.x;
  if (coax_item >= coax_items) return;
  __shared__ __align__(16) uint32_t sm_u[2624];
  uint32_t *sm_buf = sm_u;
  float *sm_w0 = reinterpret_cast<float *>(sm_u + 2304);
  float *sm_w1 = reinterpret_cast<float *>(sm_u + 2432);
  oa_coop_hc_norm_down_stage12(coax_item, l_n_ctas, (int)l_apply_combine, l_prev_inj.data, l_prev_blk_out.data,
                               260, 260, l_down_buf.count, l_down_blk_off, l_inj_blk_off, l_eps,
                               l_res_hc_inout.data, l_w_norm.data, l_xn_out.data, l_qs_hc.data, l_ds_hc.data,
                               l_down_buf.data, l_inj_sep_buf.data, sm_w1);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  if (l_apply_combine != 0 && coax_item < 32) {
    int idx = (int)coax_item * 256 + (int)threadIdx.x;
    int s = idx >> 11, d = idx & 2047;
    l_res_hc_inout.data[idx] += (2.0f * coax_p_q4_sigmoid(__ldg(&l_prev_inj.data[s]))) * __ldg(&l_prev_blk_out.data[d]);
  }
  oa_coop_hc_up_stage3_fast(coax_item, l_n_ctas, 260, l_down_buf.count, l_up_blk_off, l_down_buf.data, l_qs_hc.data, l_ds_hc.data,
                            l_xn_out.data, l_inject_out.data, l_cur_buf.data, sm_buf, reinterpret_cast<float *>(sm_buf + 64), sm_w0);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  oa_coop_dense_stage(coax_item, l_n_ctas, 12288, 2048, (int)l_qkv_mode, (uint32_t)l_qkv_blk_off,
                      l_w_qkv_u32.data, l_w_gate_u32.data, l_cur_buf.data, l_qkv_buf.data, sm_w0, sm_w1,
                      64, l_ba_blk_off, l_ba_buf.data, 0, 0, nullptr, l_qs_hc.data, l_ds_hc.data, sm_buf);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  oa_coop_gdn_conv_stage56(coax_item, l_n_ctas, 1, (int)l_use_bf16, l_eps,
                           l_qkv_buf.data, l_w_conv.data, l_hist.data, l_ba_buf.data, l_alpha_buf.data,
                           l_ssm_a.data, l_ssm_dt_bias.data, l_state_bf16.data, l_state_f32.data, l_raw_ho.data,
                           reinterpret_cast<float *>(sm_buf), reinterpret_cast<float *>(sm_buf + 128),
                           reinterpret_cast<float *>(sm_buf + 256), sm_w0, sm_w1);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  oa_coop_gdn_norm_gr_stage78(coax_item, l_n_ctas, 1, (int)l_out_mode, (uint32_t)l_out_blk_off, l_eps,
                              l_raw_ho.data, l_qkv_buf.data, l_z_buf.data, l_ssm_norm.data,
                              l_w_out_u32.data, l_grids.data, l_inject_out.data, l_res_hc_inout.data, sm_w0, l_hist.data, sm_buf);
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_hc_qsa_prep_coop_1": r"""extern "C" __global__ OA_LB_COOP_FAST void q4_hc_qsa_prep_coop_1(int64_t coax_items, int64_t l_n_ctas, int64_t l_apply_combine, int64_t l_merged_down, int64_t l_split_inject, int64_t l_down_blk_off, int64_t l_inj_blk_off, int64_t l_up_blk_off, int64_t l_qkv_merged, int64_t l_q_mode, int64_t l_q_blk_off, int64_t l_k_mode, int64_t l_k_blk_off, int64_t l_v_mode, int64_t l_v_blk_off, int64_t l_has_idx_k, int64_t l_ik_mode, int64_t l_ik_qtype, int64_t l_ik_row_bytes, int64_t l_ik_blk_off, int64_t l_write_pos, int64_t l_need_sparse, int64_t l_iq_mode, int64_t l_iq_qtype, int64_t l_iq_row_bytes, int64_t l_iq_blk_off, int64_t l_past_len, int64_t l_kv_mode, int64_t l_rope_dim, int64_t l_s1, int64_t l_s2, float l_freq_base, float l_eps, coax_v_u32 l_sync_words, coax_v_f32 l_prev_inj, coax_v_f32 l_prev_blk_out, coax_v_f32 l_res_hc_inout, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs, coax_v_u32 l_xn_dm, coax_v_u32 l_qs_hc, coax_v_u16 l_ds_hc, coax_v_f32 l_down_buf, coax_v_f32 l_inj_sep_buf, coax_v_f32 l_inject_out, coax_v_f32 l_cur_buf, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_u32 l_wq_u32, coax_v_u32 l_wk_u32, coax_v_u32 l_wv_u32, coax_v_u16 l_wik_u16, coax_v_u16 l_wiq_u16, coax_v_u32 l_grids, coax_v_f32 l_qkv_buf, coax_v_f32 l_k_in_buf, coax_v_f32 l_v_in_buf, coax_v_f32 l_idx_k_raw_in, coax_v_f32 l_idx_q_raw, coax_v_f32 l_q_norm_w, coax_v_f32 l_k_norm_w, coax_v_f32 l_ik_norm_w, coax_v_f32 l_iq_norm_w, coax_v_s32 l_pos3d, coax_v_f32 l_q_out, coax_v_f32 l_gate_out, coax_v_u16 l_k_cache, coax_v_u16 l_v_cache, coax_v_u16 l_idx_k_raw_cache, coax_v_s32 l_cell_pos3d, coax_v_u16 l_idx_k_pool_cache, coax_v_f32 l_idx_q_rot) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (blockDim.x != 256u) __trap();
  int64_t coax_item = (int64_t)blockIdx.x;
  if (coax_item >= coax_items) return;
  __shared__ __align__(16) uint32_t sm_u[2624];
  uint32_t *sm_buf = sm_u;
  float *sm_w0 = reinterpret_cast<float *>(sm_u + 2304);
  float *sm_w1 = reinterpret_cast<float *>(sm_u + 2432);
  oa_coop_hc_norm_down_stage12(coax_item, l_n_ctas, (int)l_apply_combine, l_prev_inj.data, l_prev_blk_out.data,
                               260, 260, l_down_buf.count, l_down_blk_off, l_inj_blk_off, l_eps,
                               l_res_hc_inout.data, l_w_norm.data, l_xn_out.data, l_qs_hc.data, l_ds_hc.data,
                               l_down_buf.data, l_inj_sep_buf.data, sm_w1);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  if (l_apply_combine != 0 && coax_item < 32) {
    int idx = (int)coax_item * 256 + (int)threadIdx.x;
    int s = idx >> 11, d = idx & 2047;
    l_res_hc_inout.data[idx] += (2.0f * coax_p_q4_sigmoid(__ldg(&l_prev_inj.data[s]))) * __ldg(&l_prev_blk_out.data[d]);
  }
  oa_coop_hc_up_stage3_fast(coax_item, l_n_ctas, 260, l_down_buf.count, l_up_blk_off, l_down_buf.data, l_qs_hc.data, l_ds_hc.data,
                            l_xn_out.data, l_inject_out.data, l_cur_buf.data, sm_buf, reinterpret_cast<float *>(sm_buf + 64), sm_w0);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  oa_coop_dense_stage(coax_item, l_n_ctas, 9216, 2048, (int)l_q_mode, (uint32_t)l_q_blk_off,
                      l_wq_u32.data, l_wk_u32.data, l_cur_buf.data, l_qkv_buf.data, sm_w0, sm_w1,
                      (l_has_idx_k != 0) ? 128 : 0, l_ik_blk_off, l_idx_k_raw_in.data,
                      (l_need_sparse != 0) ? 512 : 0, l_iq_blk_off, l_idx_q_raw.data,
                      l_qs_hc.data, l_ds_hc.data, sm_buf);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  if (coax_item >= 23) return;
  int64_t eff_past = (l_past_len < 0) ? (int64_t)l_pos3d.data[(-l_past_len) * 3] : l_past_len;
  if (eff_past < 0) return;
  int64_t pt = (int64_t)l_pos3d.data[0], ph = (int64_t)l_pos3d.data[1], pw = (int64_t)l_pos3d.data[2];
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  float *sh_out = reinterpret_cast<float *>(sm_buf);
  float v = 0.0f;
  int do_pool = (coax_item == 18 && l_has_idx_k != 0 && ((eff_past + 1) & 3) == 0) ? 1 : 0;
  int64_t pool_b = eff_past >> 2, pool_c0 = pool_b * 4;
  if (coax_item < 18) {
    if (coax_item < 16) {
      int64_t qb = coax_item * 512;
      v = l_qkv_buf.data[qb + tid];
      l_gate_out.data[coax_item * 256 + tid] = l_qkv_buf.data[qb + 256 + tid];
    } else {
      int64_t hkv = coax_item - 16;
      v = l_qkv_buf.data[8192 + hkv * 256 + tid];
      float vv = l_qkv_buf.data[8704 + hkv * 256 + tid];
      if (l_kv_mode == 0) {
        l_v_cache.data[(eff_past * 2 + hkv) * 256 + tid] = coax_p_q4_f32_to_fp16(vv);
      } else {
        float vv_w = (l_kv_mode == 2) ? coax_p_q4_wht32_lane(vv, lane) : vv;
        int64_t stride_u16 = (l_kv_mode == 1) ? 17 : 9;
        int64_t b_u16 = ((eff_past * 2 + hkv) * 8 + sg) * stride_u16;
        coax_p_q4_store_kv_block32(vv_w, lane, b_u16, l_kv_mode, l_v_cache);
      }
    }
  } else if (coax_item == 18 && l_has_idx_k != 0) {
    if (tid < 128) {
      l_idx_k_raw_cache.data[eff_past * 128 + tid] = coax_p_q4_f32_to_fp16(l_idx_k_raw_in.data[tid]);
      if (l_write_pos != 0 && tid < 3) l_cell_pos3d.data[eff_past * 3 + tid] = l_pos3d.data[tid];
    }
    if (do_pool && tid < 128) {
      float v0 = coax_cu_f16_to_f32((uint32_t)l_idx_k_raw_cache.data[(pool_c0 + 0) * 128 + tid]);
      float v1 = coax_cu_f16_to_f32((uint32_t)l_idx_k_raw_cache.data[(pool_c0 + 1) * 128 + tid]);
      float v2 = coax_cu_f16_to_f32((uint32_t)l_idx_k_raw_cache.data[(pool_c0 + 2) * 128 + tid]);
      float v3 = coax_cu_f16_to_f32((uint32_t)l_idx_k_raw_cache.data[(pool_c0 + 3) * 128 + tid]);
      v = 0.25f * (v0 + v1 + v2 + v3);
    }
  } else if (coax_item >= 19 && coax_item < 23 && l_need_sparse != 0) {
    if (tid < 128) v = l_idx_q_raw.data[(coax_item - 19) * 128 + tid];
  }
  float ws = coax_p_q4_warp_sum_f32(v * v);
  if (lane == 0) sm_w0[sg] = ws;
  __syncthreads();
  float nv = 0.0f;
  if (coax_item < 18) {
    float tot = ((sm_w0[0] + sm_w0[1]) + (sm_w0[2] + sm_w0[3])) + ((sm_w0[4] + sm_w0[5]) + (sm_w0[6] + sm_w0[7]));
    float inv = 1.0f / sqrtf(tot * (1.0f / 256.0f) + l_eps);
    float nw = (coax_item < 16) ? l_q_norm_w.data[tid] : l_k_norm_w.data[tid];
    nv = v * inv * nw;
  } else if (do_pool && tid < 128) {
    float tot = (sm_w0[0] + sm_w0[1]) + (sm_w0[2] + sm_w0[3]);
    nv = v * (1.0f / sqrtf(tot * (1.0f / 128.0f) + l_eps)) * l_ik_norm_w.data[tid];
  } else if (coax_item >= 19 && coax_item < 23 && l_need_sparse != 0 && tid < 128) {
    float tot = (sm_w0[0] + sm_w0[1]) + (sm_w0[2] + sm_w0[3]);
    nv = v * (1.0f / sqrtf(tot * (1.0f / 128.0f) + l_eps)) * l_iq_norm_w.data[tid];
  }
  sh_out[tid] = nv;
  __syncthreads();
  int64_t half_r = l_rope_dim >> 1;
  int64_t ic = (tid < (int)l_rope_dim) ? ((tid < (int)half_r) ? (int64_t)tid : ((int64_t)tid - half_r)) : 0;
  if (coax_item < 18) {
    float rot = coax_p_q4_imrope_val(sh_out[tid], sh_out[ic], sh_out[ic + half_r], tid, l_rope_dim, l_s1, l_s2, l_freq_base, pt, ph, pw);
    if (l_kv_mode == 2) rot = coax_p_q4_wht32_lane(rot, lane);
    if (coax_item < 16) {
      l_q_out.data[coax_item * 256 + tid] = rot;
    } else {
      int64_t hkv = coax_item - 16;
      if (l_kv_mode == 0) {
        l_k_cache.data[(eff_past * 2 + hkv) * 256 + tid] = coax_p_q4_f32_to_fp16(rot);
      } else {
        int64_t stride_u16 = (l_kv_mode == 1) ? 17 : 9;
        int64_t b_u16 = ((eff_past * 2 + hkv) * 8 + sg) * stride_u16;
        coax_p_q4_store_kv_block32(rot, lane, b_u16, l_kv_mode, l_k_cache);
      }
    }
  } else if (do_pool && tid < 128) {
    int64_t cpt = (int64_t)l_cell_pos3d.data[pool_c0 * 3 + 0];
    int64_t cph = (int64_t)l_cell_pos3d.data[pool_c0 * 3 + 1];
    int64_t cpw = (int64_t)l_cell_pos3d.data[pool_c0 * 3 + 2];
    float rot = coax_p_q4_imrope_val(sh_out[tid], sh_out[ic], sh_out[ic + half_r], tid, l_rope_dim, l_s1, l_s2, l_freq_base, cpt, cph, cpw);
    l_idx_k_pool_cache.data[pool_b * 128 + tid] = coax_p_q4_f32_to_fp16(rot);
  } else if (coax_item >= 19 && coax_item < 23 && l_need_sparse != 0 && tid < 128) {
    l_idx_q_rot.data[(coax_item - 19) * 128 + tid] = coax_p_q4_imrope_val(sh_out[tid], sh_out[ic], sh_out[ic + half_r], tid, l_rope_dim, l_s1, l_s2, l_freq_base, pt, ph, pw);
  }
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_hc_moe_coop_1": r"""extern "C" __global__ OA_LB_COOP_FAST void q4_hc_moe_coop_1(int64_t coax_items, int64_t l_n_ctas, int64_t l_apply_combine, int64_t l_merged_down, int64_t l_split_inject, int64_t l_down_blk_off, int64_t l_inj_blk_off, int64_t l_up_blk_off, int64_t l_r_stride, int64_t l_router_blk_off, int64_t l_has_shexp, int64_t l_scale_is_prob, int64_t l_sh_gu_mode, int64_t l_sh_g_qtype, int64_t l_sh_g_rb, int64_t l_sh_g_blk_off, int64_t l_sh_u_qtype, int64_t l_sh_u_rb, int64_t l_sh_u_blk_off, int64_t l_sh_dn_mode, int64_t l_sh_dn_qtype, int64_t l_sh_dn_rb, int64_t l_sh_dn_blk_off, int64_t l_n_ff_exp, int64_t l_merged_gu, int64_t l_g_qtype, int64_t l_g_row_bytes, int64_t l_u_qtype, int64_t l_u_row_bytes, int64_t l_d_qtype, int64_t l_d_row_bytes, int64_t l_save_ring_hc, float l_w_scale, float l_eps, coax_v_u32 l_sync_words, coax_v_f32 l_prev_inj, coax_v_f32 l_prev_blk_out, coax_v_f32 l_res_hc_inout, coax_v_f32 l_ring_hc_out, coax_v_f32 l_w_norm, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs, coax_v_u32 l_xn_dm, coax_v_u32 l_qs_hc, coax_v_u16 l_ds_hc, coax_v_f32 l_down_buf, coax_v_f32 l_inj_sep_buf, coax_v_f32 l_inject_out, coax_v_f32 l_cur_buf, coax_v_u32 l_x_qs, coax_v_u32 l_x_dm, coax_v_u32 l_sh_g_u32, coax_v_u32 l_sh_u_u32, coax_v_u32 l_sh_d_u32, coax_v_u16 l_sh_g_u16, coax_v_u16 l_sh_u_u16, coax_v_u16 l_sh_d_u16, coax_v_u16 l_gate_exps, coax_v_u16 l_up_exps, coax_v_u16 l_down_exps, coax_v_u32 l_grids, coax_v_f32 l_router_logits, coax_v_s32 l_route_ids_out, coax_v_f32 l_route_wts_out, coax_v_f32 l_shexp_scale_out, coax_v_u32 l_gather_tok_out, coax_v_u32 l_scatter_slot_out, coax_v_u32 l_active_exp_out, coax_v_s32 l_n_active_out, coax_v_f32 l_shexp_mid, coax_v_u32 l_sh_qs, coax_v_u32 l_sh_dm, coax_v_f32 l_shexp_out, coax_v_f32 l_moe_hidden, coax_v_u32 l_h_qs, coax_v_u32 l_h_dm) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (blockDim.x != 256u) __trap();
  int64_t coax_item = (int64_t)blockIdx.x;
  if (coax_item >= coax_items) return;
  __shared__ __align__(16) uint32_t sm_u[2624];
  uint32_t *sm_buf    = sm_u;
  uint32_t *sm_sh_buf = sm_u + 2048;
  float    *sm_w0     = reinterpret_cast<float *>(sm_u + 2304);
  float    *sm_w1     = reinterpret_cast<float *>(sm_u + 2432);
  uint32_t *sh_ae     = sm_u + 2560;
  float    *sh_rw     = reinterpret_cast<float *>(sm_u + 2576);
  oa_coop_hc_norm_down_stage12(coax_item, l_n_ctas, (int)l_apply_combine, l_prev_inj.data, l_prev_blk_out.data,
                               260, 260, l_down_buf.count, l_down_blk_off, l_inj_blk_off, l_eps,
                               l_res_hc_inout.data, l_w_norm.data, l_xn_out.data, l_qs_hc.data, l_ds_hc.data,
                               l_down_buf.data, l_inj_sep_buf.data, sm_w1);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  if (l_apply_combine != 0 && coax_item < 32) {
    int idx = (int)coax_item * 256 + (int)threadIdx.x;
    int s = idx >> 11, d = idx & 2047;
    l_res_hc_inout.data[idx] += (2.0f * coax_p_q4_sigmoid(__ldg(&l_prev_inj.data[s]))) * __ldg(&l_prev_blk_out.data[d]);
  }
  oa_coop_hc_up_stage3_fast(coax_item, l_n_ctas, 260, l_down_buf.count, l_up_blk_off, l_down_buf.data, l_qs_hc.data, l_ds_hc.data,
                            l_xn_out.data, l_inject_out.data, l_cur_buf.data, sm_buf, reinterpret_cast<float *>(sm_buf + 64), sm_w0);
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  int shexp_pre = 0;
  if (coax_item < l_r_stride) {
    oa_coop_q8s_2048_stage(coax_item, l_n_ctas, (int)l_r_stride, l_router_blk_off, l_qs_hc.data, l_ds_hc.data,
                           l_cur_buf.data, l_router_logits.data, sm_w0, sm_buf);
  }
#if OA_SM90A_ENABLED
  if (l_sh_gu_mode == 10 && l_g_qtype == 1000 && l_n_ctas >= 321 && l_r_stride <= 257) {
    shexp_pre = 1;
    if (coax_item >= 257 && coax_item < 321) {
      int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
      const float4 *c4p = reinterpret_cast<const float4 *>(l_cur_buf.data);
      float4 f0 = __ldg(&c4p[tid]), f1 = __ldg(&c4p[tid + 256]);
      float xm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                       fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
      if (lane == 0) sm_w0[sg] = xm;
      __syncthreads();
      float am_x = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
      float x_sc = (am_x > 0.0f) ? am_x : 1.0f, x_inv = (am_x > 0.0f) ? (1.0f / am_x) : 0.0f;
      sm_buf[tid * 2 + 0] = oa_coop_pack_f16x2(f0.x * x_inv, f0.y * x_inv);
      sm_buf[tid * 2 + 1] = oa_coop_pack_f16x2(f0.z * x_inv, f0.w * x_inv);
      sm_buf[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(f1.x * x_inv, f1.y * x_inv);
      sm_buf[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(f1.z * x_inv, f1.w * x_inv);
      __syncthreads();
      int r0 = ((int)coax_item - 257) * 8 + sg;
      int ct_w = lane >> 2, c4 = lane & 3, rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
      int64_t gb = 256LL * 1024LL, ub = gb + 512LL, gr = gb + r0, ur = ub + r0;
      const uint4 *gw4 = reinterpret_cast<const uint4 *>(l_gate_exps.data);
      const float *gsc = reinterpret_cast<const float *>(l_up_exps.data);
      const uint4 *gt_b = gw4 + ((gr >> 6) * 32) * 256;
      const uint4 *ut_b = gw4 + ((ur >> 6) * 32) * 256;
      float acc_g = 0.0f, acc_u = 0.0f;
      #pragma unroll 2
      for (int t8 = 0; t8 < 4; t8++) {
        int ct = t8 * 8 + ct_w;
        const uint32_t *xp = sm_buf + (ct * 4 + log_c4) * 8;
        float sg0 = __ldg(&gsc[gr * 16 + (ct >> 1)]);
        float su0 = __ldg(&gsc[ur * 16 + (ct >> 1)]);
        uint4 wg0 = __ldg(&gt_b[ct * 256 + rl * 4 + c4]);
        uint4 wu0 = __ldg(&ut_b[ct * 256 + rl * 4 + c4]);
        acc_g = __fmaf_rn(oa_coop_dot16_fp8_f16(wg0, xp), sg0, acc_g);
        acc_u = __fmaf_rn(oa_coop_dot16_fp8_f16(wu0, xp), su0, acc_u);
      }
      acc_g = coax_p_q4_warp_sum_f32(acc_g);
      acc_u = coax_p_q4_warp_sum_f32(acc_u);
      if (lane == 0) l_moe_hidden.data[8 * 512 + r0] = oa_sm90_silu(acc_g * x_sc) * (acc_u * x_sc);
    }
  }
#endif
#if OA_SM120A_ENABLED
  if (l_sh_gu_mode == 11 && l_g_qtype == 1001 && l_n_ctas >= 385 && l_r_stride <= 257) {
    shexp_pre = 1;
    if (coax_item >= 257 && coax_item < 385) {
      int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, c4 = lane & 3;
      const float4 *c4p = reinterpret_cast<const float4 *>(l_cur_buf.data);
      float4 f0 = __ldg(&c4p[tid]), f1 = __ldg(&c4p[tid + 256]);
      float xm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                       fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
      if (lane == 0) sm_w0[sg] = xm;
      __syncthreads();
      float am_x = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
      float shx_sc = (am_x > 0.0f) ? am_x : 1.0f, shx_inv = (am_x > 0.0f) ? (1.0f / am_x) : 0.0f;
      sm_buf[tid * 2 + 0] = oa_coop_pack_f16x2(f0.x * shx_inv, f0.y * shx_inv);
      sm_buf[tid * 2 + 1] = oa_coop_pack_f16x2(f0.z * shx_inv, f0.w * shx_inv);
      sm_buf[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(f1.x * shx_inv, f1.y * shx_inv);
      sm_buf[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(f1.z * shx_inv, f1.w * shx_inv);
      __syncthreads();
      int pair = sg >> 1, is_up = sg & 1, r0 = ((int)coax_item - 257) * 4 + pair;
      int ct_g = lane >> 2, rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
      int rr = (is_up ? 512 : 0) + r0;
      const uint4 *sh_gw4 = reinterpret_cast<const uint4 *>(l_sh_g_u32.data);
      const uint32_t *sh_gsc = reinterpret_cast<const uint32_t *>(l_sh_u_u32.data);
      const uint4 *rt_b = sh_gw4 + ((rr >> 6) * 32) * 256;
      int sh_mx = ((ct_g & 1) * 2 + (log_c4 >> 1)) * 8;
      float acc = 0.0f;
      #pragma unroll 1
      for (int t8 = 0; t8 < 4; t8 += 2) {
        int ct0 = t8 * 8 + ct_g, ct1 = (t8 + 1) * 8 + ct_g;
        uint32_t sc0 = __ldg(&sh_gsc[rr * 16 + (ct0 >> 1)]);
        uint4 wv0 = __ldg(&rt_b[ct0 * 256 + rl * 4 + c4]);
        uint32_t sc1 = __ldg(&sh_gsc[rr * 16 + (ct1 >> 1)]);
        uint4 wv1 = __ldg(&rt_b[ct1 * 256 + rl * 4 + c4]);
        acc = __fmaf_rn(oa_coop_dot16_fp8_f16(wv0, sm_buf + (ct0 * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sc0 >> sh_mx) & 255u), acc);
        acc = __fmaf_rn(oa_coop_dot16_fp8_f16(wv1, sm_buf + (ct1 * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sc1 >> sh_mx) & 255u), acc);
      }
      acc = coax_p_q4_warp_sum_f32(acc);
      if (is_up && lane == 0) sm_w0[pair] = acc;
      __syncthreads();
      if (!is_up && lane == 0) l_shexp_mid.data[r0] = oa_sm120_silu(acc * shx_sc) * (sm_w0[pair] * shx_sc);
    }
  }
#endif
  coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads();
  oa_coop_moe_tail(coax_item, l_n_ctas, 512, (int)l_sh_gu_mode, (int)l_g_qtype, (int)l_save_ring_hc,
                   (int)l_r_stride, (int)l_scale_is_prob, l_w_scale, l_router_logits.data,
                   (uint32_t)l_sh_g_blk_off, (uint32_t)l_sh_u_blk_off, (uint32_t)l_sh_dn_blk_off, l_sync_words,
                   l_sh_g_u32.data, l_sh_u_u32.data, l_sh_d_u32.data, l_sh_g_u16.data,
                   reinterpret_cast<const uint32_t *>(l_gate_exps.data), l_up_exps.data,
                   reinterpret_cast<const uint32_t *>(l_down_exps.data), l_grids.data,
                   (l_sh_u_u16.count == 4096) ? reinterpret_cast<const float *>(l_sh_u_u16.data) : nullptr,
                   (l_sh_d_u16.count == 1024) ? reinterpret_cast<const float *>(l_sh_d_u16.data) : nullptr,
                   l_cur_buf.data, l_shexp_mid.data, l_shexp_out.data, l_moe_hidden.data,
                   l_route_wts_out.data, l_shexp_scale_out.data, l_active_exp_out.data, l_n_active_out.data,
                   l_inject_out.data, l_res_hc_inout.data, l_ring_hc_out.data, sm_w0, sm_w1,
                   sm_sh_buf, sh_ae, sh_rw, sm_buf, shexp_pre);
#else
  __ORIGINAL_BODY__
#endif
}""",

"q4_hc_combine_norm_gate": r"""static __device__ __forceinline__ float oa_cng_f16_to_f32(uint16_t h) {
  float r;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h));
  return r;
}
extern "C" __global__ OA_LB(512, 2) void q4_hc_combine_norm_gate(int64_t coax_items, int64_t l_n_tok, int64_t l_flags, int64_t l_next_w_blk_off, float l_eps, float l_next_w_scale, coax_v_s32 l_gate_ctrl, coax_v_f32 l_gate_in, coax_v_f32 l_block_out, coax_v_f32 l_normed_prev, coax_v_f32 l_w_inj_prev_f32, coax_v_u32 l_w_inj_prev_u32, coax_v_f32 l_res_hc_inout, coax_v_f32 l_w_norm, coax_v_f32 l_next_w_f32, coax_v_u32 l_next_w_u32, coax_v_u16 l_next_w_ds, coax_v_f32 l_xn_out, coax_v_u32 l_xn_qs_out, coax_v_u32 l_xn_dm_out, coax_v_f32 l_gate_out) {
  if (l_gate_ctrl.count > 0 && l_gate_ctrl.data[0] == 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && ((l_flags >> 3) & 1) != 0) {
      l_xn_dm_out.data[0] = 0xffffffffu;
    }
    return;
  }
  __shared__ __align__(16) uint32_t sh_xqs[2048];
  __shared__ uint16_t sh_xd16[256];
  __shared__ float    sm_w[4][16];
  __shared__ float    sm_gin[4];
  __shared__ uint32_t sh_last;
  float *sh_f = reinterpret_cast<float *>(sh_xqs);

  if (l_n_tok < 0) {
    const int64_t nt    = -l_n_tok;
    const int64_t total = nt * 4;
    const int64_t item  = (int64_t)blockIdx.x;
    if (item >= coax_items || item >= total) return;
    const int tid        = (int)threadIdx.x;
    const int sg         = tid >> 5;
    const int lane       = tid & 31;
    const int sub        = tid & 7;
    const int d4         = tid * 4;
    const int64_t m      = item >> 2;
    const int s          = (int)(item & 3);
    const int apply_comb = (int)(l_flags & 1);
    const int has_nx_inj = (int)((l_flags >> 2) & 1);
    const int emit_q8    = (int)((l_flags >> 3) & 1);
    const int64_t base   = item * 2048, bbase = m * 2048, wbase = (int64_t)s * 2048;

    float4 rv = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4]);
    if (apply_comb != 0) {
      float isc = 2.0f * coax_p_q4_sigmoid(__ldg(&l_gate_in.data[item]));
      float4 bv = __ldg(reinterpret_cast<const float4 *>(&l_block_out.data[bbase + d4]));
      rv.x += isc * bv.x; rv.y += isc * bv.y; rv.z += isc * bv.z; rv.w += isc * bv.w;
      *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4]) = rv;
    }
    float ss = coax_p_q4_warp_sum_f32(rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w);
    if (lane == 0) sm_w[0][sg] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; w++) tot += sm_w[0][w];
    float inv = rsqrtf(tot * (1.0f / 2048.0f) + l_eps);
    float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4]));
    float n0 = rv.x * inv * wn.x, n1 = rv.y * inv * wn.y, n2 = rv.z * inv * wn.z, n3 = rv.w * inv * wn.w;
    *reinterpret_cast<float4 *>(&l_xn_out.data[base + d4]) = make_float4(n0, n1, n2, n3);

    int l_blk = tid >> 3;
    int64_t g_blk = item * 64 + l_blk;
    float am = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint32_t qw = coax_p_q4_pack_s8x4_f32(n0, n1, n2, n3, inv_d);
    uint16_t d16 = coax_p_q4_f32_to_fp16(am * (1.0f / 127.0f));
    if (has_nx_inj != 0) {
      sh_xqs[tid] = qw;
      if (sub == 0) sh_xd16[l_blk] = d16;
    }
    if (emit_q8 != 0) {
      l_xn_qs_out.data[g_blk * 8 + sub] = qw;
      int sq = __dp4a((int)qw, 0x01010101, 0);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
      if (sub == 0) l_xn_dm_out.data[g_blk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
    }
    if (has_nx_inj == 0) return;
    __syncthreads();

    const int r     = tid >> 7;
    const int t128  = tid & 127;
    const int sg4   = t128 >> 5;
    const int b_rel = lane >> 1;
    const int half  = lane & 1;
    const int st16  = s * 4 + sg4;
    const int blk_s = sg4 * 16 + b_rel;
    const int blk_l = st16 * 16 + b_rel;
    const uint4 *qs4  = reinterpret_cast<const uint4 *>(l_next_w_u32.data);
    const uint4 *xqs4 = reinterpret_cast<const uint4 *>(sh_xqs);
    const int64_t dbase = l_next_w_blk_off + (int64_t)r * 256;
    float dw = oa_cng_f16_to_f32(__ldg(&l_next_w_ds.data[dbase + blk_l]));
    float dx = oa_cng_f16_to_f32(sh_xd16[blk_s]);
    uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
    uint4 xv = xqs4[blk_s * 2 + half];
    int dp = __dp4a((int)wv.x, (int)xv.x, 0);
    dp = __dp4a((int)wv.y, (int)xv.y, dp);
    dp = __dp4a((int)wv.z, (int)xv.z, dp);
    dp = __dp4a((int)wv.w, (int)xv.w, dp);
    float2 *part_base = reinterpret_cast<float2 *>(&l_normed_prev.data[m * 4096]);
    __stcg(&part_base[s * 512 + tid], make_float2(dw * dx, (float)dp));
    __syncthreads();
    if (tid == 0) {
      uint32_t prev;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&l_w_inj_prev_u32.data[m]) : "memory");
#else
      __threadfence();
      prev = atomicAdd(&l_w_inj_prev_u32.data[m], 1u);
#endif
      sh_last = ((prev & 3u) == 3u) ? 1u : 0u;
    }
    __syncthreads();
    if (!sh_last) return;

    float2 p0 = __ldcg(&part_base[0 * 512 + tid]);
    float2 p1 = __ldcg(&part_base[1 * 512 + tid]);
    float2 p2 = __ldcg(&part_base[2 * 512 + tid]);
    float2 p3 = __ldcg(&part_base[3 * 512 + tid]);
    float acc = 0.0f;
    acc += p0.x * p0.y;
    acc += p1.x * p1.y;
    acc += p2.x * p2.y;
    acc += p3.x * p3.y;
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) sm_w[r][sg4] = acc;
    __syncthreads();
    if (tid < 4) {
      float raw_inj = sm_w[tid][0] + sm_w[tid][1] + sm_w[tid][2] + sm_w[tid][3];
      l_gate_out.data[m * 4 + tid] = l_next_w_scale * raw_inj;
    }
    return;
  }

  const int64_t m = (int64_t)blockIdx.x;
  if (m >= coax_items || m >= l_n_tok) return;
  const int tid        = (int)threadIdx.x;
  const int sg         = tid >> 5;
  const int lane       = tid & 31;
  const int sub        = tid & 7;
  const int d4         = tid * 4;
  const int apply_comb = (int)(l_flags & 1);
  const int has_gin    = (int)((l_flags >> 1) & 1);
  const int has_nx_inj = (int)((l_flags >> 2) & 1);
  const int emit_q8    = (int)((l_flags >> 3) & 1);
  const int w_mode     = (int)((l_flags >> 5) & 3);
  const int prev_bf16  = (int)((l_flags >> 7) & 1);
  const int need_q8    = (emit_q8 != 0 || (has_nx_inj != 0 && w_mode == 2)) ? 1 : 0;

  if (apply_comb != 0 && has_gin == 0) {
    const int r = tid >> 7, t128 = tid & 127;
    const float *np = &l_normed_prev.data[m * 8192];
    float acc = 0.0f;
    for (int st = 0; st < 8; st++) {
      int col0 = (st * 128 + t128) * 8;
      if (prev_bf16 != 0) {
        const uint32_t *wp = &l_w_inj_prev_u32.data[(int64_t)r * 4096 + (col0 >> 1)];
        #pragma unroll
        for (int p = 0; p < 4; p++) {
          uint32_t u = __ldg(&wp[p]);
          acc += __uint_as_float(u << 16) * np[col0 + p * 2 + 0];
          acc += __uint_as_float(u & 0xFFFF0000u) * np[col0 + p * 2 + 1];
        }
      } else {
        const float *wp = &l_w_inj_prev_f32.data[(int64_t)r * 8192 + col0];
        #pragma unroll
        for (int k = 0; k < 8; k++) acc += __ldg(&wp[k]) * np[col0 + k];
      }
    }
    sh_f[tid] = acc;
    __syncthreads();
    if (tid < 32) {
      int rr = tid >> 3, gg = tid & 7;
      float ps = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) ps += sh_f[rr * 128 + gg * 16 + j];
      sm_w[rr][gg] = ps;
    }
    __syncthreads();
    if (tid < 4) {
      float tot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; j++) tot += sm_w[tid][j];
      sm_gin[tid] = tot * 0.25f;
    }
    __syncthreads();
  }

  if (need_q8 != 0) {
    float4 bv = (apply_comb != 0)
      ? __ldg(reinterpret_cast<const float4 *>(&l_block_out.data[m * 2048 + d4]))
      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rv[4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int64_t it = m * 4 + s, base = it * 2048;
      float4 r = *reinterpret_cast<const float4 *>(&l_res_hc_inout.data[base + d4]);
      if (apply_comb != 0) {
        float gin_v = (has_gin != 0) ? __ldg(&l_gate_in.data[it]) : sm_gin[s];
        float isc = 2.0f * coax_p_q4_sigmoid(gin_v);
        r.x += isc * bv.x; r.y += isc * bv.y; r.z += isc * bv.z; r.w += isc * bv.w;
        *reinterpret_cast<float4 *>(&l_res_hc_inout.data[base + d4]) = r;
      }
      rv[s] = r;
      float ss = coax_p_q4_warp_sum_f32(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
      if (lane == 0) sm_w[s][sg] = ss;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      int64_t it = m * 4 + s, base = it * 2048, wbase = (int64_t)s * 2048;
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 16; w++) tot += sm_w[s][w];
      float inv = rsqrtf(tot * (1.0f / 2048.0f) + l_eps);
      float4 wn = __ldg(reinterpret_cast<const float4 *>(&l_w_norm.data[wbase + d4]));
      float n0 = rv[s].x * inv * wn.x, n1 = rv[s].y * inv * wn.y, n2 = rv[s].z * inv * wn.z, n3 = rv[s].w * inv * wn.w;
      *reinterpret_cast<float4 *>(&l_xn_out.data[base + d4]) = make_float4(n0, n1, n2, n3);
      int l_blk = s * 64 + (tid >> 3);
      int64_t g_blk = it * 64 + (tid >> 3);
      float am = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
      float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
      uint32_t qw = coax_p_q4_pack_s8x4_f32(n0, n1, n2, n3, inv_d);
      uint16_t d16 = coax_p_q4_f32_to_fp16(am * (1.0f / 127.0f));
      if (has_nx_inj != 0 && w_mode == 2) {
        sh_xqs[s * 512 + tid] = qw;
        if (sub == 0) sh_xd16[l_blk] = d16;
      }
      if (emit_q8 != 0) {
        l_xn_qs_out.data[g_blk * 8 + sub] = qw;
        int sq = __dp4a((int)qw, 0x01010101, 0);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (sub == 0) l_xn_dm_out.data[g_blk] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
      }
    }
    if (has_nx_inj == 0) return;
    __syncthreads();
    if (w_mode == 2) {
      const int r     = tid >> 7;
      const int t128  = tid & 127;
      const int sg4   = t128 >> 5;
      const int b_rel = lane >> 1;
      const int half  = lane & 1;
      const uint4 *qs4  = reinterpret_cast<const uint4 *>(l_next_w_u32.data);
      const uint4 *xqs4 = reinterpret_cast<const uint4 *>(sh_xqs);
      const int64_t dbase = l_next_w_blk_off + (int64_t)r * 256;
      float acc = 0.0f;
      #pragma unroll
      for (int s4 = 0; s4 < 4; s4++) {
        int st16  = s4 * 4 + sg4;
        int blk_l = st16 * 16 + b_rel;
        float dw = oa_cng_f16_to_f32(__ldg(&l_next_w_ds.data[dbase + blk_l]));
        float dx = oa_cng_f16_to_f32(sh_xd16[blk_l]);
        uint4 wv = __ldg(&qs4[(dbase + st16 * 16) * 2 + lane]);
        uint4 xv = xqs4[blk_l * 2 + half];
        int dp = __dp4a((int)wv.x, (int)xv.x, 0);
        dp = __dp4a((int)wv.y, (int)xv.y, dp);
        dp = __dp4a((int)wv.z, (int)xv.z, dp);
        dp = __dp4a((int)wv.w, (int)xv.w, dp);
        acc += (dw * dx) * (float)dp;
      }
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      if (lane == 0) sm_w[r][sg4] = acc;
      __syncthreads();
      if (tid < 4) {
        float raw_inj = sm_w[tid][0] + sm_w[tid][1] + sm_w[tid][2] + sm_w[tid][3];
        l_gate_out.data[m * 4 + tid] = l_next_w_scale * raw_inj;
      }
      return;
    }
  } else {
    const int s_loc = tid >> 8, t256 = tid & 255;
    for (int h = 0; h < 2; h++) {
      int c = h * 2 + s_loc;
      int64_t it = m * 4 + c, base = it * 2048, bbase = m * 2048, wbase = (int64_t)c * 2048;
      float gin_v = (apply_comb != 0) ? ((has_gin != 0) ? __ldg(&l_gate_in.data[it]) : sm_gin[c]) : 0.0f;
      float isc = (apply_comb != 0) ? (2.0f * coax_p_q4_sigmoid(gin_v)) : 0.0f;
      float s_sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int i = k * 256 + t256;
        float rv_i = l_res_hc_inout.data[base + i];
        if (apply_comb != 0) {
          rv_i += isc * __ldg(&l_block_out.data[bbase + i]);
          l_res_hc_inout.data[base + i] = rv_i;
        }
        s_sq += rv_i * rv_i;
      }
      sh_f[tid] = s_sq;
      __syncthreads();
      if (t256 < 16) {
        float ps = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) ps += sh_f[s_loc * 256 + t256 * 16 + j];
        sm_w[s_loc][t256] = ps;
      }
      __syncthreads();
      float tot = 0.0f;
      #pragma unroll
      for (int j = 0; j < 16; j++) tot += sm_w[s_loc][j];
      float inv = 1.0f / sqrtf(tot / 2048.0f + l_eps);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int i = k * 256 + t256;
        l_xn_out.data[base + i] = l_res_hc_inout.data[base + i] * inv * __ldg(&l_w_norm.data[wbase + i]);
      }
      if (h == 0) __syncthreads();
    }
    if (has_nx_inj == 0) return;
    __syncthreads();
  }

  const int r = tid >> 7, t128 = tid & 127;
  const float *xn_m = &l_xn_out.data[m * 8192];
  float acc = 0.0f;
  for (int st = 0; st < 8; st++) {
    int col0 = (st * 128 + t128) * 8;
    if (w_mode == 1) {
      const uint32_t *wp = &l_next_w_u32.data[l_next_w_blk_off + (int64_t)r * 4096 + (col0 >> 1)];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        uint32_t u = __ldg(&wp[p]);
        acc += __uint_as_float(u << 16) * xn_m[col0 + p * 2 + 0];
        acc += __uint_as_float(u & 0xFFFF0000u) * xn_m[col0 + p * 2 + 1];
      }
    } else {
      const float *wp = &l_next_w_f32.data[l_next_w_blk_off + (int64_t)r * 8192 + col0];
      #pragma unroll
      for (int k = 0; k < 8; k++) acc += __ldg(&wp[k]) * xn_m[col0 + k];
    }
  }
  sh_f[tid] = acc;
  __syncthreads();
  if (tid < 32) {
    int rr = tid >> 3, gg = tid & 7;
    float ps = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; j++) ps += sh_f[rr * 128 + gg * 16 + j];
    sm_w[rr][gg] = ps;
  }
  __syncthreads();
  if (tid < 4) {
    float tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) tot += sm_w[tid][j];
    l_gate_out.data[m * 4 + tid] = tot * l_next_w_scale;
  }
}""",
}

oa_coop_helpers = r"""
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
#define OA_COOP_TC_ONLY 1
#else
#define OA_COOP_TC_ONLY 0
#endif
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
static __device__ __forceinline__ uint32_t oa_coop_pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

static __device__ __forceinline__ uint32_t oa_coop_pack_f16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

static __device__ __forceinline__ uint32_t oa_coop_mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

static __device__ __forceinline__ uint32_t oa_coop_fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

static __device__ __forceinline__ float oa_coop_dot16_fp8_f16(uint4 wv, const uint32_t *xp) {
  const uint4 *x4 = reinterpret_cast<const uint4 *>(xp);
  uint4 xa = x4[0], xb = x4[1];
#if OA_SM90A_ENABLED
  uint32_t s = oa_coop_mul_f16x2(xa.x, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.x & 0xFFFFu)));
  s = oa_coop_fma_f16x2(xa.y, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.x >> 16)), s);
  s = oa_coop_fma_f16x2(xa.z, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.y & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xa.w, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.y >> 16)), s);
  s = oa_coop_fma_f16x2(xb.x, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.z & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xb.y, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.z >> 16)), s);
  s = oa_coop_fma_f16x2(xb.z, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.w & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xb.w, oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wv.w >> 16)), s);
  return oa_sm90_f16_to_f32((uint16_t)(s & 0xFFFFu)) + oa_sm90_f16_to_f32((uint16_t)(s >> 16));
#else
  uint32_t s = oa_coop_mul_f16x2(xa.x, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.x & 0xFFFFu)));
  s = oa_coop_fma_f16x2(xa.y, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.x >> 16)), s);
  s = oa_coop_fma_f16x2(xa.z, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.y & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xa.w, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.y >> 16)), s);
  s = oa_coop_fma_f16x2(xb.x, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.z & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xb.y, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.z >> 16)), s);
  s = oa_coop_fma_f16x2(xb.z, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.w & 0xFFFFu)), s);
  s = oa_coop_fma_f16x2(xb.w, oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wv.w >> 16)), s);
  return oa_sm120_f16_to_f32((uint16_t)(s & 0xFFFFu)) + oa_sm120_f16_to_f32((uint16_t)(s >> 16));
#endif
}

static __device__ __forceinline__ float oa_coop_dot16_fp8_bf16(uint4 wv, const uint32_t *xp) {
  const uint4 *x4 = reinterpret_cast<const uint4 *>(xp);
  uint4 xa = x4[0], xb = x4[1];
  auto d4 = [](uint32_t wb, uint32_t xb0, uint32_t xb1) -> float {
#if OA_SM90A_ENABLED
    uint32_t h0 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb & 0xFFFFu));
    uint32_t h1 = oa_sm90_cvt_e4m3x2_f16x2((uint16_t)(wb >> 16));
    return __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 & 0xFFFFu)), __uint_as_float(xb0 << 16),
           __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h0 >> 16)),     __uint_as_float(xb0 & 0xFFFF0000u),
           __fmaf_rn(oa_sm90_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), __uint_as_float(xb1 << 16),
                     oa_sm90_f16_to_f32((uint16_t)(h1 >> 16))    * __uint_as_float(xb1 & 0xFFFF0000u))));
#else
    uint32_t h0 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wb & 0xFFFFu));
    uint32_t h1 = oa_sm120_cvt_e4m3x2_f16x2((uint16_t)(wb >> 16));
    return __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 & 0xFFFFu)), __uint_as_float(xb0 << 16),
           __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h0 >> 16)),     __uint_as_float(xb0 & 0xFFFF0000u),
           __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(h1 & 0xFFFFu)), __uint_as_float(xb1 << 16),
                     oa_sm120_f16_to_f32((uint16_t)(h1 >> 16))    * __uint_as_float(xb1 & 0xFFFF0000u))));
#endif
  };
  return (d4(wv.x, xa.x, xa.y) + d4(wv.y, xa.z, xa.w)) + (d4(wv.z, xb.x, xb.y) + d4(wv.w, xb.z, xb.w));
}
#endif

#if OA_SM120A_ENABLED
static __device__ __forceinline__ float oa_coop_dot32_nvfp4_f16(uint4 wv, float s0, float s1, const uint32_t *xp) {
  const uint4 *x4 = reinterpret_cast<const uint4 *>(xp);
  auto d8 = [](uint32_t w8, uint4 xv) -> uint32_t {
    uint32_t s = oa_coop_mul_f16x2(xv.x, oa_sm120_cvt_e2m1x2_f16x2(w8 & 0xFFu));
    s = oa_coop_fma_f16x2(xv.y, oa_sm120_cvt_e2m1x2_f16x2((w8 >> 8) & 0xFFu), s);
    s = oa_coop_fma_f16x2(xv.z, oa_sm120_cvt_e2m1x2_f16x2((w8 >> 16) & 0xFFu), s);
    return oa_coop_fma_f16x2(xv.w, oa_sm120_cvt_e2m1x2_f16x2((w8 >> 24) & 0xFFu), s);
  };
  uint32_t a0 = d8(wv.x, x4[0]);
  uint32_t a1 = d8(wv.y, x4[1]);
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(a0), "r"(a1));
  float f0 = (oa_sm120_f16_to_f32((uint16_t)(a0 & 0xFFFFu)) + oa_sm120_f16_to_f32((uint16_t)(a0 >> 16))) * s0;
  uint32_t b0 = d8(wv.z, x4[2]);
  uint32_t b1 = d8(wv.w, x4[3]);
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(b0) : "r"(b0), "r"(b1));
  return __fmaf_rn(oa_sm120_f16_to_f32((uint16_t)(b0 & 0xFFFFu)) + oa_sm120_f16_to_f32((uint16_t)(b0 >> 16)), s1, f0);
}
#endif

static __device__ __forceinline__ void oa_coop_q8s_2048_warp(
    int rr, int64_t blk_off, const uint32_t *qs_hc, const uint16_t *ds_hc,
    const float *cur_buf, float *out_buf) {
  int lane = (int)threadIdx.x & 31, b_loc = lane >> 2, sub4 = lane & 3;
  const uint2 *qs2 = reinterpret_cast<const uint2 *>(qs_hc);
  float v = 0.0f;
  #pragma unroll 1
  for (int g = 0; g < 8; g++) {
    int b_idx = g * 8 + b_loc;
    int col0 = b_idx * 32 + sub4 * 8;
    float4 a = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0));
    float4 b = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0 + 4));
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float dx = coax_cu_f16_to_f32((uint32_t)d16);
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t xq0 = coax_p_q4_pack_s8x4_f32(a.x, a.y, a.z, a.w, inv_d);
    uint32_t xq1 = coax_p_q4_pack_s8x4_f32(b.x, b.y, b.z, b.w, inv_d);
    int64_t bi = blk_off + (int64_t)rr * 64 + b_idx;
    uint2 wv = __ldg(&qs2[bi * 4 + sub4]);
    float dw = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[bi]));
    int dp = __dp4a((int)wv.y, (int)xq1, __dp4a((int)wv.x, (int)xq0, 0));
    v = __fmaf_rn(dw * dx, (float)dp, v);
  }
  v = coax_p_q4_warp_sum_f32(v);
  if (lane == 0) out_buf[rr] = v;
}

static __device__ __forceinline__ void oa_coop_dense_stage(
    int64_t item, int64_t n_ctas, int rows, int cols, int mode, uint32_t sc_bits,
    const uint32_t *w_u32, const void *w_sc, const float *x_f32, float *out_f32, float *sm_w0, float *sm_w1,
    int ex1_rows = 0, int64_t ex1_boff = 0, float *ex1_out = nullptr,
    int ex2_rows = 0, int64_t ex2_boff = 0, float *ex2_out = nullptr,
    const uint32_t *qs_hc = nullptr, const uint16_t *ds_hc = nullptr, uint32_t *sm_lo = nullptr) {
  (void)sm_w1;
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (!sm_lo) return;
  float eff_sc = (mode == 12) ? __uint_as_float(sc_bits) : 1.0f;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  int half = lane >> 4, row_off = (lane >> 2) & 3, c4 = lane & 3;
  if (cols == 2048) {
    const float4 *x4 = reinterpret_cast<const float4 *>(x_f32);
    float4 f0 = __ldg(&x4[tid]);
    float4 f1 = __ldg(&x4[tid + 256]);
    float xm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                     fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
    if (lane == 0) sm_w0[sg] = xm;
    __syncthreads();
    float am = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
    float x_inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
    eff_sc *= (am > 0.0f) ? am : 1.0f;
    sm_lo[tid * 2 + 0] = oa_coop_pack_f16x2(f0.x * x_inv, f0.y * x_inv);
    sm_lo[tid * 2 + 1] = oa_coop_pack_f16x2(f0.z * x_inv, f0.w * x_inv);
    sm_lo[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(f1.x * x_inv, f1.y * x_inv);
    sm_lo[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(f1.z * x_inv, f1.w * x_inv);
  } else {
    float xm = 0.0f;
    #pragma unroll 1
    for (int i = tid; i < (cols >> 1); i += 256) {
      float2 f = __ldg(reinterpret_cast<const float2 *>(x_f32 + i * 2));
      xm = fmaxf(xm, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
    xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
    if (lane == 0) sm_w0[sg] = xm;
    __syncthreads();
    float am = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
    float x_inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
    eff_sc *= (am > 0.0f) ? am : 1.0f;
    #pragma unroll 1
    for (int i = tid; i < (cols >> 1); i += 256) {
      float2 f = __ldg(reinterpret_cast<const float2 *>(x_f32 + i * 2));
      sm_lo[i] = oa_coop_pack_f16x2(f.x * x_inv, f.y * x_inv);
    }
  }
  __syncthreads();
  int n_kb = cols >> 7, ctiles = cols >> 6;
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_u32);
  const float *sc_f = reinterpret_cast<const float *>(w_sc);
  const uint32_t *sc_u = reinterpret_cast<const uint32_t *>(w_sc);
  int n_r4 = (rows + 3) >> 2, tot_tasks = n_r4 + ex1_rows + ex2_rows, step_w = (int)n_ctas * 8;
  #pragma unroll 1
  for (int wid = (int)item + sg * (int)n_ctas; wid < tot_tasks; wid += step_w) {
    if (wid >= n_r4) {
      int eidx = wid - n_r4;
      int is_ex2 = (eidx >= ex1_rows) ? 1 : 0;
      oa_coop_q8s_2048_warp(is_ex2 ? (eidx - ex1_rows) : eidx, is_ex2 ? ex2_boff : ex1_boff,
                            qs_hc, ds_hc, x_f32, is_ex2 ? ex2_out : ex1_out);
      continue;
    }
    int r0 = wid * 4, r = r0 + row_off;
    int rl = r & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
    const uint4 *rt_base = w4 + ((int64_t)(r0 >> 6) * ctiles) * 256;
    float acc = 0.0f;
    if (r < rows) {
#if OA_SM90A_ENABLED
      if (mode == 10) {
        #pragma unroll 1
        for (int kb = 0; kb < n_kb; kb += 2) {
          float s0 = __ldg(&sc_f[(int64_t)r * n_kb + kb]);
          uint4 w0 = __ldg(&rt_base[(kb * 2 + half) * 256 + rl * 4 + c4]);
          float s1 = __ldg(&sc_f[(int64_t)r * n_kb + kb + 1]);
          uint4 w1 = __ldg(&rt_base[((kb + 1) * 2 + half) * 256 + rl * 4 + c4]);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_lo + ((kb * 2 + half) * 4 + log_c4) * 8), s0, acc);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w1, sm_lo + (((kb + 1) * 2 + half) * 4 + log_c4) * 8), s1, acc);
        }
      }
#endif
#if OA_SM120A_ENABLED
      if (mode == 11) {
        int sh = (half * 2 + (log_c4 >> 1)) * 8;
        #pragma unroll 1
        for (int kb = 0; kb < n_kb; kb += 2) {
          uint32_t sw0 = __ldg(&sc_u[(int64_t)r * n_kb + kb]);
          uint4 w0 = __ldg(&rt_base[(kb * 2 + half) * 256 + rl * 4 + c4]);
          uint32_t sw1 = __ldg(&sc_u[(int64_t)r * n_kb + kb + 1]);
          uint4 w1 = __ldg(&rt_base[((kb + 1) * 2 + half) * 256 + rl * 4 + c4]);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_lo + ((kb * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sw0 >> sh) & 255u), acc);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w1, sm_lo + (((kb + 1) * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sw1 >> sh) & 255u), acc);
        }
      }
#endif
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (half == 0 && c4 == 0 && r < rows) out_f32[r] = acc * eff_sc;
  }
  __syncthreads();
#endif
}

static __device__ __forceinline__ void oa_coop_dense_gr_from_smx(
    int64_t item, int64_t n_ctas, int rows, int cols, int mode, uint32_t sc_bits, float x_sc,
    const uint32_t *w_u32, const void *w_sc, const uint32_t *sm_x,
    const float *inj, float *res_hc, float *sm_w0) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  float eff_sc = ((mode == 12) ? __uint_as_float(sc_bits) : 1.0f) * x_sc;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  int half = lane >> 4, row_off = (lane >> 2) & 3, c4 = lane & 3;
  int n_kb = cols >> 7, ctiles = cols >> 6;
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_u32);
  const float *sc_f = reinterpret_cast<const float *>(w_sc);
  const uint32_t *sc_u = reinterpret_cast<const uint32_t *>(w_sc);
  int n_r4 = (rows + 3) >> 2;
  int rg_lo = ((int)n_ctas >= n_r4) ? (int)item : (int)(((int64_t)item * n_r4) / n_ctas);
  int rg_hi = ((int)n_ctas >= n_r4) ? (((int)item < n_r4) ? ((int)item + 1) : (int)item) : (int)((((int64_t)item + 1) * n_r4) / n_ctas);
  #pragma unroll 1
  for (int rg = rg_lo; rg < rg_hi; rg++) {
    int r0 = rg * 4, r = r0 + row_off;
    int rl = r & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
    const uint4 *rt_base = w4 + ((int64_t)(r0 >> 6) * ctiles) * 256;
    float acc = 0.0f;
    if (r < rows) {
#if OA_SM90A_ENABLED
      if (mode == 10) {
        #pragma unroll 1
        for (int kb = sg; kb < n_kb; kb += 16) {
          float s0 = __ldg(&sc_f[(int64_t)r * n_kb + kb]);
          uint4 w0 = __ldg(&rt_base[(kb * 2 + half) * 256 + rl * 4 + c4]);
          if (kb + 8 < n_kb) {
            float s1 = __ldg(&sc_f[(int64_t)r * n_kb + kb + 8]);
            uint4 w1 = __ldg(&rt_base[((kb + 8) * 2 + half) * 256 + rl * 4 + c4]);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_x + ((kb * 2 + half) * 4 + log_c4) * 8), s0, acc);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w1, sm_x + (((kb + 8) * 2 + half) * 4 + log_c4) * 8), s1, acc);
          } else {
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_x + ((kb * 2 + half) * 4 + log_c4) * 8), s0, acc);
          }
        }
      }
#endif
#if OA_SM120A_ENABLED
      if (mode == 11) {
        int sh = (half * 2 + (log_c4 >> 1)) * 8;
        #pragma unroll 1
        for (int kb = sg; kb < n_kb; kb += 16) {
          uint32_t sw0 = __ldg(&sc_u[(int64_t)r * n_kb + kb]);
          uint4 w0 = __ldg(&rt_base[(kb * 2 + half) * 256 + rl * 4 + c4]);
          if (kb + 8 < n_kb) {
            uint32_t sw1 = __ldg(&sc_u[(int64_t)r * n_kb + kb + 8]);
            uint4 w1 = __ldg(&rt_base[((kb + 8) * 2 + half) * 256 + rl * 4 + c4]);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_x + ((kb * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sw0 >> sh) & 255u), acc);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w1, sm_x + (((kb + 8) * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sw1 >> sh) & 255u), acc);
          } else {
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, sm_x + ((kb * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sw0 >> sh) & 255u), acc);
          }
        }
      }
#endif
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (half == 0 && c4 == 0) sm_w0[sg * 4 + row_off] = acc;
    __syncthreads();
    if (sg == 0 && lane < 4 && r0 + lane < rows) {
      float v = (((sm_w0[lane] + sm_w0[4 + lane]) + (sm_w0[8 + lane] + sm_w0[12 + lane])) +
                 ((sm_w0[16 + lane] + sm_w0[20 + lane]) + (sm_w0[24 + lane] + sm_w0[28 + lane]))) * eff_sc;
      res_hc[0 * rows + r0 + lane] += (2.0f / (1.0f + __expf(-inj[0]))) * v;
      res_hc[1 * rows + r0 + lane] += (2.0f / (1.0f + __expf(-inj[1]))) * v;
      res_hc[2 * rows + r0 + lane] += (2.0f / (1.0f + __expf(-inj[2]))) * v;
      res_hc[3 * rows + r0 + lane] += (2.0f / (1.0f + __expf(-inj[3]))) * v;
    }
    if (rg + 1 < rg_hi) __syncthreads();
  }
#endif
}

static __device__ __forceinline__ void oa_coop_dense_gr_stage(
    int64_t item, int64_t n_ctas, int rows, int cols, int mode, uint32_t sc_bits,
    const uint32_t *w_u32, const void *w_sc, const float *x_f32, const float *inj, float *res_hc, float *sm_w0, float *sm_w1,
    uint32_t *sm_x = nullptr) {
  (void)sm_w1;
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (!sm_x) return;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  float xm = 0.0f;
  for (int i = tid; i < (cols >> 1); i += 256) {
    float2 f = *reinterpret_cast<const float2 *>(x_f32 + i * 2);
    xm = fmaxf(xm, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
  if (lane == 0) sm_w0[sg] = xm;
  __syncthreads();
  float am = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
  float x_sc = (am > 0.0f) ? am : 1.0f, x_inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
  for (int i = tid; i < (cols >> 1); i += 256) {
    float2 f = *reinterpret_cast<const float2 *>(x_f32 + i * 2);
    sm_x[i] = oa_coop_pack_f16x2(f.x * x_inv, f.y * x_inv);
  }
  __syncthreads();
  oa_coop_dense_gr_from_smx(item, n_ctas, rows, cols, mode, sc_bits, x_sc, w_u32, w_sc, sm_x, inj, res_hc, sm_w0);
  __syncthreads();
#endif
}

static __device__ __forceinline__ void oa_coop_gdn_norm_gr_stage78(
    int64_t item, int64_t n_ctas, int qkv_merged, int out_mode, uint32_t sc_bits, float eps,
    const float *raw_ho, const float *qkv_buf, const float *z_buf, const float *ssm_norm,
    const uint32_t *w_out, const void *w_sc, const float *inj, float *res_hc, float *sm_w0,
    float *hist_shift, uint32_t *sm_x = nullptr) {
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (!sm_x) return;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  if (hist_shift != nullptr && item < 32) {
    int ch = (int)item * 256 + tid;
    int hb = ch * 3;
    float h1 = hist_shift[hb + 1], h2 = hist_shift[hb + 2];
    hist_shift[hb + 0] = h1;
    hist_shift[hb + 1] = h2;
    hist_shift[hb + 2] = qkv_buf[ch];
  }
  if ((int)item >= 512 && (int)n_ctas >= 512) return;
  const float *z_src = (qkv_merged != 0) ? (qkv_buf + 8192) : z_buf;
  float4 n4 = __ldg(reinterpret_cast<const float4 *>(ssm_norm + lane * 4));
  float xm = 0.0f;
  #pragma unroll 1
  for (int h = 0; h < 4; h++) {
    int hv = sg * 4 + h;
    int hb = hv * 128 + lane * 4;
    float4 h4 = __ldg(reinterpret_cast<const float4 *>(raw_ho + hb));
    float ss = coax_p_q4_warp_sum_f32(h4.x * h4.x + h4.y * h4.y + h4.z * h4.z + h4.w * h4.w);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float4 z4 = __ldg(reinterpret_cast<const float4 *>(z_src + hb));
    float y0 = h4.x * inv * n4.x / (1.0f + __expf(-z4.x));
    float y1 = h4.y * inv * n4.y / (1.0f + __expf(-z4.y));
    float y2 = h4.z * inv * n4.z / (1.0f + __expf(-z4.z));
    float y3 = h4.w * inv * n4.w / (1.0f + __expf(-z4.w));
    xm = fmaxf(xm, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    sm_x[hv * 64 + lane * 2 + 0] = oa_coop_pack_bf16x2(y0, y1);
    sm_x[hv * 64 + lane * 2 + 1] = oa_coop_pack_bf16x2(y2, y3);
  }
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
  if (lane == 0) sm_w0[sg] = xm;
  __syncthreads();
  float am = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
  float x_sc = (am > 0.0f) ? am : 1.0f, x_inv = (am > 0.0f) ? (1.0f / am) : 0.0f;
  #pragma unroll 1
  for (int i = tid; i < 2048; i += 256) {
    uint32_t u = sm_x[i];
    sm_x[i] = oa_coop_pack_f16x2(__uint_as_float(u << 16) * x_inv, __uint_as_float(u & 0xFFFF0000u) * x_inv);
  }
  __syncthreads();
  oa_coop_dense_gr_from_smx(item, n_ctas, 2048, 4096, out_mode, sc_bits, x_sc, w_out, w_sc, sm_x, inj, res_hc, sm_w0);
#endif
}

static __device__ __forceinline__ void oa_coop_hc_norm_down_stage12(
    int64_t item, int64_t n_ctas, int apply_combine, const float *prev_inj, const float *prev_blk_out,
    int down_rows, int tot_drows, int64_t down_buf_cnt,
    int64_t down_blk_off, int64_t inj_blk_off, float eps,
    const float *res_hc, const float *w_norm, float *xn_out,
    const uint32_t *qs_hc, const uint16_t *ds_hc,
    float *down_buf, float *inj_sep_buf, float *wsum1) {
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  int split_k2 = ((int)n_ctas >= 2 * tot_drows && down_buf_cnt >= 2 * tot_drows && down_rows == tot_drows) ? 1 : 0;
  if (split_k2) {
    if (item >= 2 * tot_drows) return;
    int half = (item >= tot_drows) ? 1 : 0;
    int r_glob = (int)item - half * tot_drows;
    int s_loc = tid >> 7, lt = tid & 127, s = half * 2 + s_loc;
    int blk_in_s = lt >> 1, sub2 = lt & 1;
    int64_t b = down_blk_off + (int64_t)r_glob * 256 + (int64_t)(half * 128 + s_loc * 64 + blk_in_s);
    int64_t off = (int64_t)s * 2048 + lt * 16;
    const float4 *rp = reinterpret_cast<const float4 *>(res_hc + off);
    const float4 *bp = reinterpret_cast<const float4 *>(prev_blk_out + lt * 16);
    const float4 *wp = reinterpret_cast<const float4 *>(w_norm + off);
    float isc = (apply_combine != 0) ? (2.0f * coax_p_q4_sigmoid(__ldg(&prev_inj[s]))) : 0.0f;
    float4 a0 = __ldg(&rp[0]), a1 = __ldg(&rp[1]), a2 = __ldg(&rp[2]), a3 = __ldg(&rp[3]);
    if (apply_combine != 0) {
      float4 b0 = __ldg(&bp[0]), b1 = __ldg(&bp[1]), b2 = __ldg(&bp[2]), b3 = __ldg(&bp[3]);
      a0.x += isc * b0.x; a0.y += isc * b0.y; a0.z += isc * b0.z; a0.w += isc * b0.w;
      a1.x += isc * b1.x; a1.y += isc * b1.y; a1.z += isc * b1.z; a1.w += isc * b1.w;
      a2.x += isc * b2.x; a2.y += isc * b2.y; a2.z += isc * b2.z; a2.w += isc * b2.w;
      a3.x += isc * b3.x; a3.y += isc * b3.y; a3.z += isc * b3.z; a3.w += isc * b3.w;
    }
    float ss = (a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w)
             + (a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w)
             + (a2.x*a2.x + a2.y*a2.y + a2.z*a2.z + a2.w*a2.w)
             + (a3.x*a3.x + a3.y*a3.y + a3.z*a3.z + a3.w*a3.w);
    ss = coax_p_q4_warp_sum_f32(ss);
    if (lane == 0) wsum1[sg] = ss;
    float4 w0 = __ldg(&wp[0]), w1 = __ldg(&wp[1]), w2 = __ldg(&wp[2]), w3 = __ldg(&wp[3]);
    a0.x *= w0.x; a0.y *= w0.y; a0.z *= w0.z; a0.w *= w0.w;
    a1.x *= w1.x; a1.y *= w1.y; a1.z *= w1.z; a1.w *= w1.w;
    a2.x *= w2.x; a2.y *= w2.y; a2.z *= w2.z; a2.w *= w2.w;
    a3.x *= w3.x; a3.y *= w3.y; a3.z *= w3.z; a3.w *= w3.w;
    float m_raw = fmaxf(
        fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
        fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    m_raw = fmaxf(m_raw, fmaxf(
        fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))),
        fmaxf(fmaxf(fabsf(a3.x), fabsf(a3.y)), fmaxf(fabsf(a3.z), fabsf(a3.w)))));
    m_raw = fmaxf(m_raw, __shfl_xor_sync(0xFFFFFFFFu, m_raw, 1));
    uint4 wv = __ldg(&qs4[b * 2 + sub2]);
    uint16_t dw16 = __ldg(&ds_hc[b]);
    __syncthreads();
    int wb = s_loc * 4;
    float inv = rsqrtf(((wsum1[wb] + wsum1[wb + 1]) + (wsum1[wb + 2] + wsum1[wb + 3])) * (1.0f / 2048.0f) + eps);
    if (r_glob == 0) {
      float4 *xo = reinterpret_cast<float4 *>(xn_out + off);
      xo[0] = make_float4(a0.x * inv, a0.y * inv, a0.z * inv, a0.w * inv);
      xo[1] = make_float4(a1.x * inv, a1.y * inv, a1.z * inv, a1.w * inv);
      xo[2] = make_float4(a2.x * inv, a2.y * inv, a2.z * inv, a2.w * inv);
      xo[3] = make_float4(a3.x * inv, a3.y * inv, a3.z * inv, a3.w * inv);
    }
    uint16_t d16 = coax_p_q4_f32_to_fp16((m_raw * inv) * (1.0f / 127.0f));
    float dx = coax_cu_f16_to_f32((uint32_t)d16);
    float inv_m = (m_raw > 0.0f) ? (127.0f / m_raw) : 0.0f;
    int dp = __dp4a((int)wv.w, (int)coax_p_q4_pack_s8x4_f32(a3.x, a3.y, a3.z, a3.w, inv_m),
             __dp4a((int)wv.z, (int)coax_p_q4_pack_s8x4_f32(a2.x, a2.y, a2.z, a2.w, inv_m),
             __dp4a((int)wv.y, (int)coax_p_q4_pack_s8x4_f32(a1.x, a1.y, a1.z, a1.w, inv_m),
             __dp4a((int)wv.x, (int)coax_p_q4_pack_s8x4_f32(a0.x, a0.y, a0.z, a0.w, inv_m), 0))));
    float v = coax_p_q4_warp_sum_f32((coax_cu_f16_to_f32((uint32_t)dw16) * dx) * (float)dp);
    if (lane == 0) wsum1[8 + sg] = v;
    __syncthreads();
    if (tid == 0) {
      down_buf[half * tot_drows + r_glob] = ((wsum1[8] + wsum1[9]) + (wsum1[10] + wsum1[11]))
                                          + ((wsum1[12] + wsum1[13]) + (wsum1[14] + wsum1[15]));
    }
    return;
  }
  if (item >= tot_drows) return;
  int s = tid >> 6, blk_in_s = tid & 63;
  int64_t off = (int64_t)s * 2048 + blk_in_s * 32;
  const float4 *rp = reinterpret_cast<const float4 *>(res_hc + off);
  const float4 *wp = reinterpret_cast<const float4 *>(w_norm + off);
  const float4 *bp = (apply_combine != 0) ? reinterpret_cast<const float4 *>(prev_blk_out + blk_in_s * 32) : nullptr;
  float isc = (apply_combine != 0) ? (2.0f * coax_p_q4_sigmoid(__ldg(&prev_inj[s]))) : 0.0f;
  float ss = 0.0f, m_raw = 0.0f;
  #pragma unroll 1
  for (int k = 0; k < 8; k++) {
    float4 fv = __ldg(&rp[k]), wv = __ldg(&wp[k]);
    if (apply_combine != 0) { float4 bv = __ldg(&bp[k]); fv.x += isc * bv.x; fv.y += isc * bv.y; fv.z += isc * bv.z; fv.w += isc * bv.w; }
    ss += fv.x*fv.x + fv.y*fv.y + fv.z*fv.z + fv.w*fv.w;
    m_raw = fmaxf(m_raw, fmaxf(fmaxf(fabsf(fv.x * wv.x), fabsf(fv.y * wv.y)), fmaxf(fabsf(fv.z * wv.z), fabsf(fv.w * wv.w))));
  }
  ss = coax_p_q4_warp_sum_f32(ss);
  if (lane == 0) wsum1[sg] = ss;
  float inv_mraw = (m_raw > 0.0f) ? (127.0f / m_raw) : 0.0f;
  __syncthreads();
  float inv = rsqrtf((wsum1[s * 2] + wsum1[s * 2 + 1]) * (1.0f / 2048.0f) + eps);
  if (item == 0) {
    #pragma unroll 1
    for (int k = 0; k < 8; k++) {
      float4 fv = __ldg(&rp[k]), wv = __ldg(&wp[k]);
      if (apply_combine != 0) { float4 bv = __ldg(&bp[k]); fv.x += isc * bv.x; fv.y += isc * bv.y; fv.z += isc * bv.z; fv.w += isc * bv.w; }
      reinterpret_cast<float4 *>(xn_out + off)[k] = make_float4(fv.x * inv * wv.x, fv.y * inv * wv.y, fv.z * inv * wv.z, fv.w * inv * wv.w);
    }
  }
  uint16_t d16 = coax_p_q4_f32_to_fp16((m_raw * inv) * (1.0f / 127.0f));
  float dx = coax_cu_f16_to_f32((uint32_t)d16);
  #pragma unroll 1
  for (int r_glob = (int)item; r_glob < tot_drows; r_glob += (int)n_ctas) {
    int64_t b = (r_glob < down_rows) ? (down_blk_off + (int64_t)r_glob * 256 + tid)
                                     : (inj_blk_off  + (int64_t)(r_glob - down_rows) * 256 + tid);
    const uint32_t *w_u32 = &qs_hc[b * 8];
    float dw = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b]));
    int dp = 0;
    #pragma unroll 1
    for (int k = 0; k < 8; k++) {
      float4 fv = __ldg(&rp[k]), wv = __ldg(&wp[k]);
      if (apply_combine != 0) { float4 bv = __ldg(&bp[k]); fv.x += isc * bv.x; fv.y += isc * bv.y; fv.z += isc * bv.z; fv.w += isc * bv.w; }
      dp = __dp4a((int)__ldg(&w_u32[k]), (int)coax_p_q4_pack_s8x4_f32(fv.x * wv.x, fv.y * wv.y, fv.z * wv.z, fv.w * wv.w, inv_mraw), dp);
    }
    float v = coax_p_q4_warp_sum_f32((dw * dx) * (float)dp);
    if (lane == 0) wsum1[8 + sg] = v;
    __syncthreads();
    if (tid == 0) {
      float tot_r = ((wsum1[8] + wsum1[9]) + (wsum1[10] + wsum1[11])) + ((wsum1[12] + wsum1[13]) + (wsum1[14] + wsum1[15]));
      if (r_glob < down_rows) down_buf[r_glob] = tot_r;
      else inj_sep_buf[r_glob - down_rows] = tot_r;
    }
    if (r_glob + (int)n_ctas < tot_drows) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_hc_up_stage3_fast(
    int64_t item, int64_t n_ctas, int tot_drows, int64_t down_buf_cnt,
    int64_t up_blk_off, const float *down_buf, const uint32_t *qs_hc, const uint16_t *ds_hc,
    const float *xn_out, float *inject_out, float *mixed_out,
    uint32_t *sh_xqs, float *sh_xd, float *sm_w0) {
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  int split_k2 = ((int)n_ctas >= 2 * tot_drows && down_buf_cnt >= 2 * tot_drows) ? 1 : 0;
  if (item == 0 && tid < 4) {
    float v = down_buf[256 + tid] + (split_k2 ? down_buf[tot_drows + 256 + tid] : 0.0f);
    inject_out[tid] = 0.25f * v;
  }
  if (tid < 64) {
    int lb = tid >> 3, sub = tid & 7;
    int col = lb * 32 + sub * 4;
    float4 fv = *reinterpret_cast<const float4 *>(down_buf + col);
    if (split_k2) {
      float4 fv2 = *reinterpret_cast<const float4 *>(down_buf + tot_drows + col);
      fv.x += fv2.x; fv.y += fv2.y; fv.z += fv2.z; fv.w += fv2.w;
    }
    float v0 = (0.25f * fv.x) / (1.0f + __expf(-0.25f * fv.x)), v1 = (0.25f * fv.y) / (1.0f + __expf(-0.25f * fv.y));
    float v2 = (0.25f * fv.z) / (1.0f + __expf(-0.25f * fv.z)), v3 = (0.25f * fv.w) / (1.0f + __expf(-0.25f * fv.w));
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    sh_xqs[lb * 8 + sub] = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
    if (sub == 0) sh_xd[lb] = coax_cu_f16_to_f32((uint32_t)d16);
  }
  __syncthreads();
  // 2-warp split per channel (4,096 warp-tasks -> ALL 8 warps active on ALL 396 H100 & 512 Blackwell CTAs!)
  int pair = sg >> 1, p_hi = sg & 1;
  int blk16 = lane >> 1, cb = blk16 & 7, half = lane & 1, xq_b = cb * 8 + half * 4;
  uint32_t xq0 = sh_xqs[xq_b + 0], xq1 = sh_xqs[xq_b + 1], xq2 = sh_xqs[xq_b + 2], xq3 = sh_xqs[xq_b + 3];
  float xd = sh_xd[cb];
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  int step_p = (int)n_ctas * 4;
  int n_it = (2048 + step_p - 1) / step_p;
  for (int itr = 0; itr < n_it; itr++) {
    int d = itr * step_p + (int)item + pair * (int)n_ctas;
    float part = 0.0f;
    if (d < 2048) {
      int64_t b0 = up_blk_off + (int64_t)d * 32 + p_hi * 16;
      uint4 wv = __ldg(&qs4[b0 * 2 + lane]);
      float sc = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b0 + blk16])) * xd;
      int dp = __dp4a((int)wv.w, (int)xq3, __dp4a((int)wv.z, (int)xq2, __dp4a((int)wv.y, (int)xq1, __dp4a((int)wv.x, (int)xq0, 0))));
      float s0 = sc * (float)dp;
      s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
      s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
      float s1 = __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
      if (lane == 0) {
        int xb = p_hi * 4096 + d;
        part = xn_out[xb] / (1.0f + __expf(-s0)) + xn_out[xb + 2048] / (1.0f + __expf(-s1));
      }
    }
    if (p_hi == 0 && lane == 0) sm_w0[pair] = part;
    __syncthreads();
    if (d < 2048 && p_hi == 1 && lane == 0) {
      mixed_out[d] = (sm_w0[pair] + part) * 0.25f;
    }
    if (itr + 1 < n_it) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_q8s_2048_stage(
    int64_t item, int64_t n_ctas, int rows, int64_t blk_off,
    const uint32_t *qs_hc, const uint16_t *ds_hc, const float *cur_buf,
    float *out_buf, float *wsum0, uint32_t *sm_buf = nullptr) {
  if (item >= rows || !sm_buf) return;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  uint32_t *sm_xq = sm_buf;
  float    *sm_xd = reinterpret_cast<float *>(sm_buf + 512);
  {
    int b_idx = tid >> 2, sub4 = tid & 3, col0 = b_idx * 32 + sub4 * 8;
    float4 a = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0));
    float4 b = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0 + 4));
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    sm_xq[b_idx * 8 + sub4 * 2 + 0] = coax_p_q4_pack_s8x4_f32(a.x, a.y, a.z, a.w, inv_d);
    sm_xq[b_idx * 8 + sub4 * 2 + 1] = coax_p_q4_pack_s8x4_f32(b.x, b.y, b.z, b.w, inv_d);
    if (sub4 == 0) sm_xd[b_idx] = coax_cu_f16_to_f32((uint32_t)d16);
  }
  __syncthreads();
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  const uint4 *xq4 = reinterpret_cast<const uint4 *>(sm_xq);
  uint4 x0 = (tid < 64) ? xq4[tid * 2 + 0] : make_uint4(0u,0u,0u,0u);
  uint4 x1 = (tid < 64) ? xq4[tid * 2 + 1] : make_uint4(0u,0u,0u,0u);
  float dx = (tid < 64) ? sm_xd[tid] : 0.0f;
  for (int rr = (int)item; rr < rows; rr += (int)n_ctas) {
    float v = 0.0f;
    if (tid < 64) {
      int64_t b = blk_off + (int64_t)rr * 64 + tid;
      uint4 w0 = __ldg(&qs4[b * 2 + 0]), w1 = __ldg(&qs4[b * 2 + 1]);
      float dw = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b]));
      int dp = __dp4a((int)w0.w, (int)x0.w, __dp4a((int)w0.z, (int)x0.z, __dp4a((int)w0.y, (int)x0.y, __dp4a((int)w0.x, (int)x0.x, 0))));
      dp = __dp4a((int)w1.w, (int)x1.w, __dp4a((int)w1.z, (int)x1.z, __dp4a((int)w1.y, (int)x1.y, __dp4a((int)w1.x, (int)x1.x, dp))));
      v = (dw * dx) * (float)dp;
    }
    if (sg < 2) {
      v = coax_p_q4_warp_sum_f32(v);
      if (lane == 0) wsum0[sg] = v;
    }
    __syncthreads();
    if (tid == 0) out_buf[rr] = wsum0[0] + wsum0[1];
    if (rr + (int)n_ctas < rows) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_gdn_conv_stage56(
    int64_t item, int64_t n_ctas, int ba_merged, int use_bf16, float eps,
    const float *qkv_buf, const float *w_conv, const float *hist,
    const float *ba_buf, const float *alpha_buf,
    const float *ssm_a, const float *ssm_dt_bias,
    uint16_t *state_bf16, float *state_f32, float *raw_ho,
    float *sh_out, float *sh_v3, float *sh_ss, float *wsum0, float *wsum1) {
  const float inv_sqrt_d = 0.08838834764831845f;
  int coop_bf16 = (use_bf16 & 1) != 0, coop_grp = (use_bf16 & 2) != 0;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, jgrp = tid & 3, j0 = jgrp * 4, ik0 = (tid >> 2) * 2;
  for (int st_tile = (int)item; st_tile < 256; st_tile += (int)n_ctas) {
    int hv = st_tile >> 3, jv_base = (st_tile & 7) * 16, hk = coop_grp ? (hv >> 1) : (hv & 15);
    int64_t s_head_base = (int64_t)hv * 16384;
    if (sg == 0 || sg == 1) {
      int64_t c0 = (sg == 0 ? 0 : 2048) + (int64_t)hk * 128 + lane * 4;
      const float4 *wc4 = reinterpret_cast<const float4 *>(w_conv + c0 * 4);
      int64_t hb = c0 * 3;
      float4 xv = __ldg(reinterpret_cast<const float4 *>(qkv_buf + c0));
      float4 w0 = __ldg(&wc4[0]); float v0 = coax_p_q4_silu(w0.x*hist[hb+0] + w0.y*hist[hb+1] + w0.z*hist[hb+2] + w0.w*xv.x);
      float4 w1 = __ldg(&wc4[1]); float v1 = coax_p_q4_silu(w1.x*hist[hb+3] + w1.y*hist[hb+4] + w1.z*hist[hb+5] + w1.w*xv.y);
      float4 w2 = __ldg(&wc4[2]); float v2 = coax_p_q4_silu(w2.x*hist[hb+6] + w2.y*hist[hb+7] + w2.z*hist[hb+8] + w2.w*xv.z);
      float4 w3 = __ldg(&wc4[3]); float v3 = coax_p_q4_silu(w3.x*hist[hb+9] + w3.y*hist[hb+10] + w3.z*hist[hb+11] + w3.w*xv.w);
      float ss = coax_p_q4_warp_sum_f32(v0*v0 + v1*v1 + v2*v2 + v3*v3);
      float inv = rsqrtf(ss + eps);
      float *dst = (sg == 0) ? sh_out : sh_v3;
      dst[lane * 4 + 0] = v0 * inv; dst[lane * 4 + 1] = v1 * inv;
      dst[lane * 4 + 2] = v2 * inv; dst[lane * 4 + 3] = v3 * inv;
    } else if (sg == 2 && lane < 16) {
      int64_t c = 4096 + (int64_t)hv * 128 + jv_base + lane;
      float4 wv = __ldg(reinterpret_cast<const float4 *>(w_conv + c * 4));
      int64_t hb = c * 3;
      sh_ss[4 + lane] = coax_p_q4_silu(wv.x*hist[hb+0] + wv.y*hist[hb+1] + wv.z*hist[hb+2] + wv.w*qkv_buf[c]);
    } else if (sg == 3) {
      if (lane == 0) sh_ss[0] = coax_p_q4_sigmoid(ba_buf[hv]);
      else if (lane == 1) {
        float ar = (ba_merged != 0) ? ba_buf[32 + hv] : alpha_buf[hv];
        sh_ss[1] = expf(ssm_a[hv] * coax_p_q4_softplus(ar + ssm_dt_bias[hv]));
      }
    }
    __syncthreads();
    float r0[4], r1[4];
    int64_t sb0 = s_head_base + (int64_t)ik0 * 128 + jv_base + j0;
    float dec = sh_ss[1], k0 = sh_v3[ik0], k1 = sh_v3[ik0 + 1];
    if (coop_bf16) {
      uint2 u0 = *reinterpret_cast<const uint2 *>(&state_bf16[sb0]);
      uint2 u1 = *reinterpret_cast<const uint2 *>(&state_bf16[sb0 + 128]);
      r0[0] = __uint_as_float(u0.x << 16); r0[1] = __uint_as_float(u0.x & 0xFFFF0000u);
      r0[2] = __uint_as_float(u0.y << 16); r0[3] = __uint_as_float(u0.y & 0xFFFF0000u);
      r1[0] = __uint_as_float(u1.x << 16); r1[1] = __uint_as_float(u1.x & 0xFFFF0000u);
      r1[2] = __uint_as_float(u1.y << 16); r1[3] = __uint_as_float(u1.y & 0xFFFF0000u);
    } else {
      float4 f0 = *reinterpret_cast<const float4 *>(&state_f32[sb0]);
      float4 f1 = *reinterpret_cast<const float4 *>(&state_f32[sb0 + 128]);
      r0[0] = f0.x; r0[1] = f0.y; r0[2] = f0.z; r0[3] = f0.w;
      r1[0] = f1.x; r1[1] = f1.y; r1[2] = f1.z; r1[3] = f1.w;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      float skc = (r0[c] * dec) * k0 + (r1[c] * dec) * k1;
      skc += __shfl_xor_sync(0xFFFFFFFFu, skc, 16);
      skc += __shfl_xor_sync(0xFFFFFFFFu, skc, 8);
      skc += __shfl_xor_sync(0xFFFFFFFFu, skc, 4);
      if (lane < 4) wsum0[sg * 16 + j0 + c] = skc;
    }
    __syncthreads();
    float b_val = sh_ss[0], q0 = sh_out[ik0], q1 = sh_out[ik0 + 1];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      int jc = j0 + c;
      float tsk = ((wsum0[jc] + wsum0[16 + jc]) + (wsum0[32 + jc] + wsum0[48 + jc])) + ((wsum0[64 + jc] + wsum0[80 + jc]) + (wsum0[96 + jc] + wsum0[112 + jc]));
      float dv = (sh_ss[4 + jc] - tsk) * b_val;
      r0[c] = r0[c] * dec + dv * k0;
      r1[c] = r1[c] * dec + dv * k1;
      float oc = r0[c] * q0 + r1[c] * q1;
      oc += __shfl_xor_sync(0xFFFFFFFFu, oc, 16);
      oc += __shfl_xor_sync(0xFFFFFFFFu, oc, 8);
      oc += __shfl_xor_sync(0xFFFFFFFFu, oc, 4);
      if (lane < 4) wsum1[sg * 16 + jc] = oc;
    }
    if (coop_bf16) {
      *reinterpret_cast<uint2 *>(&state_bf16[sb0])       = make_uint2(coax_p_q4_pack2_bf16(r0[0], r0[1]), coax_p_q4_pack2_bf16(r0[2], r0[3]));
      *reinterpret_cast<uint2 *>(&state_bf16[sb0 + 128]) = make_uint2(coax_p_q4_pack2_bf16(r1[0], r1[1]), coax_p_q4_pack2_bf16(r1[2], r1[3]));
    } else {
      *reinterpret_cast<float4 *>(&state_f32[sb0])       = make_float4(r0[0], r0[1], r0[2], r0[3]);
      *reinterpret_cast<float4 *>(&state_f32[sb0 + 128]) = make_float4(r1[0], r1[1], r1[2], r1[3]);
    }
    __syncthreads();
    if (tid < 16) {
      float ho = ((wsum1[tid] + wsum1[16 + tid]) + (wsum1[32 + tid] + wsum1[48 + tid])) + ((wsum1[64 + tid] + wsum1[80 + tid]) + (wsum1[96 + tid] + wsum1[112 + tid]));
      raw_ho[hv * 128 + jv_base + tid] = ho * inv_sqrt_d;
    }
    if (st_tile + (int)n_ctas < 256) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_hc_down_stage2(
    int64_t item, int64_t n_ctas, int down_rows, int tot_drows,
    int64_t down_blk_off, int64_t inj_blk_off,
    const uint32_t *qs_hc, const uint16_t *ds_hc,
    const uint32_t *xn_qs, const uint32_t *xn_dm,
    float *down_buf, float *inj_sep_buf, float *wsum0, float *wsum1) {
  (void)wsum0;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, sg4 = sg >> 1, sub2 = sg & 1;
  int blk = sg4 * 64 + lane * 2 + sub2;
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  const uint4 *xq4 = reinterpret_cast<const uint4 *>(xn_qs);
  uint4 x0 = xq4[blk * 2 + 0], x1 = xq4[blk * 2 + 1];
  float dx = coax_cu_f16_to_f32(xn_dm[blk] & 0xFFFFu);
  int r_iters = (tot_drows + (int)n_ctas - 1) / (int)n_ctas;
  for (int r_itr = 0; r_itr < r_iters; r_itr++) {
    int r_glob = r_itr * (int)n_ctas + (int)item;
    float v = 0.0f;
    if (r_glob < tot_drows) {
      int64_t b = (r_glob < down_rows) ? (down_blk_off + (int64_t)r_glob * 256 + blk)
                                       : (inj_blk_off  + (int64_t)(r_glob - down_rows) * 256 + blk);
      uint4 w0 = __ldg(&qs4[b * 2 + 0]), w1 = __ldg(&qs4[b * 2 + 1]);
      float dw = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b]));
      int dp = __dp4a((int)w0.w, (int)x0.w, __dp4a((int)w0.z, (int)x0.z, __dp4a((int)w0.y, (int)x0.y, __dp4a((int)w0.x, (int)x0.x, 0))));
      dp = __dp4a((int)w1.w, (int)x1.w, __dp4a((int)w1.z, (int)x1.z, __dp4a((int)w1.y, (int)x1.y, __dp4a((int)w1.x, (int)x1.x, dp))));
      v = (dw * dx) * (float)dp;
    }
    v = coax_p_q4_warp_sum_f32(v);
    if (lane == 0) wsum1[sg] = v;
    __syncthreads();
    if (tid == 0 && r_glob < tot_drows) {
      float tot_r = ((wsum1[0] + wsum1[1]) + (wsum1[2] + wsum1[3])) + ((wsum1[4] + wsum1[5]) + (wsum1[6] + wsum1[7]));
      if (r_glob < down_rows) down_buf[r_glob] = tot_r;
      else inj_sep_buf[r_glob - down_rows] = tot_r;
    }
    if (r_itr + 1 < r_iters) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_moe_router_stage4(
    int64_t item, int64_t n_ctas, int r_stride, int64_t router_blk_off,
    const uint32_t *qs_hc, const uint16_t *ds_hc,
    const float *cur_buf,
    float *router_logits, float *wsum0) {
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  __shared__ uint32_t sm_xq[64 * 8];
  __shared__ float    sm_xd[64];
  {
    // Quantize cur_buf[2048] -> 64 Q8_1 blocks in SMEM (0 global Q8 traffic, 0-ULP identical to Stage 3!)
    int b_idx = tid >> 2, sub4 = tid & 3;
    int col0 = b_idx * 32 + sub4 * 8;
    float4 a = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0));
    float4 b = __ldg(reinterpret_cast<const float4 *>(cur_buf + col0 + 4));
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
    uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
    float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
    sm_xq[b_idx * 8 + sub4 * 2 + 0] = coax_p_q4_pack_s8x4_f32(a.x, a.y, a.z, a.w, inv_d);
    sm_xq[b_idx * 8 + sub4 * 2 + 1] = coax_p_q4_pack_s8x4_f32(b.x, b.y, b.z, b.w, inv_d);
    if (sub4 == 0) sm_xd[b_idx] = coax_cu_f16_to_f32((uint32_t)d16);
  }
  __syncthreads();
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  const uint4 *xq4 = reinterpret_cast<const uint4 *>(sm_xq);
  uint4 x0 = (tid < 64) ? xq4[tid * 2 + 0] : make_uint4(0u,0u,0u,0u);
  uint4 x1 = (tid < 64) ? xq4[tid * 2 + 1] : make_uint4(0u,0u,0u,0u);
  float dx = (tid < 64) ? sm_xd[tid] : 0.0f;
  int r_iters = (r_stride + (int)n_ctas - 1) / (int)n_ctas;
  for (int itr = 0; itr < r_iters; itr++) {
    int rr = itr * (int)n_ctas + (int)item;
    float v = 0.0f;
    if (rr < r_stride && tid < 64) {
      int64_t b = router_blk_off + (int64_t)rr * 64 + tid;
      uint4 w0 = __ldg(&qs4[b * 2 + 0]), w1 = __ldg(&qs4[b * 2 + 1]);
      float dw = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b]));
      int dp = __dp4a((int)w0.w, (int)x0.w, __dp4a((int)w0.z, (int)x0.z, __dp4a((int)w0.y, (int)x0.y, __dp4a((int)w0.x, (int)x0.x, 0))));
      dp = __dp4a((int)w1.w, (int)x1.w, __dp4a((int)w1.z, (int)x1.z, __dp4a((int)w1.y, (int)x1.y, __dp4a((int)w1.x, (int)x1.x, dp))));
      v = (dw * dx) * (float)dp;
    }
    if (sg < 2) {
      v = coax_p_q4_warp_sum_f32(v);
      if (lane == 0) wsum0[sg] = v;
    }
    __syncthreads();
    if (tid == 0 && rr < r_stride) router_logits[rr] = wsum0[0] + wsum0[1];
    if (itr + 1 < r_iters) __syncthreads();
  }
}

static __device__ __forceinline__ void oa_coop_gdn_stage6(
    int64_t item, int64_t n_ctas, int ba_merged, int use_bf16,
    const float *conv_out, const float *ba_buf, const float *alpha_buf,
    const float *ssm_a, const float *ssm_dt_bias,
    uint16_t *state_bf16, float *state_f32, float *raw_ho,
    float *sh_out, float *sh_v3, float *sh_ss, float *wsum0, float *wsum1) {
  const float inv_sqrt_d = 0.08838834764831845f;
  int coop_bf16 = (use_bf16 & 1) != 0, coop_grp = (use_bf16 & 2) != 0;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, jgrp = tid & 3, j0 = jgrp * 4, ik0 = (tid >> 2) * 2;
  int s_iters = (256 + (int)n_ctas - 1) / (int)n_ctas;
  for (int s_itr = 0; s_itr < s_iters; s_itr++) {
    int st_tile = s_itr * (int)n_ctas + (int)item;
    int hv = st_tile >> 3, jv_base = (st_tile & 7) * 16, hk = coop_grp ? (hv >> 1) : (hv & 15);
    int64_t s_head_base = (int64_t)hv * 16384;
    if (st_tile < 256) {
      if (tid < 128) { sh_out[tid] = conv_out[hk * 128 + tid]; sh_v3[tid] = conv_out[2048 + hk * 128 + tid]; }
      if (tid == 0) sh_ss[0] = coax_p_q4_sigmoid(ba_buf[hv]);
      else if (tid == 1) {
        float ar = (ba_merged != 0) ? ba_buf[32 + hv] : alpha_buf[hv];
        sh_ss[1] = expf(ssm_a[hv] * coax_p_q4_softplus(ar + ssm_dt_bias[hv]));
      }
    }
    __syncthreads();
    float r0[4] = {0.f, 0.f, 0.f, 0.f}, r1[4] = {0.f, 0.f, 0.f, 0.f}, sk[4] = {0.f, 0.f, 0.f, 0.f};
    int64_t sb0 = s_head_base + (int64_t)ik0 * 128 + jv_base + j0;
    if (st_tile < 256) {
      float dec = sh_ss[1], k0 = sh_v3[ik0], k1 = sh_v3[ik0 + 1];
      if (coop_bf16) {
        uint2 u0 = *reinterpret_cast<const uint2 *>(&state_bf16[sb0]);
        uint2 u1 = *reinterpret_cast<const uint2 *>(&state_bf16[sb0 + 128]);
        r0[0] = __uint_as_float(u0.x << 16); r0[1] = __uint_as_float(u0.x & 0xFFFF0000u);
        r0[2] = __uint_as_float(u0.y << 16); r0[3] = __uint_as_float(u0.y & 0xFFFF0000u);
        r1[0] = __uint_as_float(u1.x << 16); r1[1] = __uint_as_float(u1.x & 0xFFFF0000u);
        r1[2] = __uint_as_float(u1.y << 16); r1[3] = __uint_as_float(u1.y & 0xFFFF0000u);
      } else {
        float4 f0 = *reinterpret_cast<const float4 *>(&state_f32[sb0]);
        float4 f1 = *reinterpret_cast<const float4 *>(&state_f32[sb0 + 128]);
        r0[0] = f0.x; r0[1] = f0.y; r0[2] = f0.z; r0[3] = f0.w;
        r1[0] = f1.x; r1[1] = f1.y; r1[2] = f1.z; r1[3] = f1.w;
      }
      #pragma unroll
      for (int c = 0; c < 4; c++) sk[c] = (r0[c] * dec) * k0 + (r1[c] * dec) * k1;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      sk[c] += __shfl_xor_sync(0xFFFFFFFFu, sk[c], 16); sk[c] += __shfl_xor_sync(0xFFFFFFFFu, sk[c], 8); sk[c] += __shfl_xor_sync(0xFFFFFFFFu, sk[c], 4);
      if (lane < 4) wsum0[sg * 16 + j0 + c] = sk[c];
    }
    __syncthreads();
    float out[4] = {0.f, 0.f, 0.f, 0.f};
    if (st_tile < 256) {
      float b_val = sh_ss[0], dec = sh_ss[1], k0 = sh_v3[ik0], k1 = sh_v3[ik0 + 1], q0 = sh_out[ik0], q1 = sh_out[ik0 + 1];
      float4 vc = *reinterpret_cast<const float4 *>(&conv_out[4096 + hv * 128 + jv_base + j0]);
      float vca[4] = {vc.x, vc.y, vc.z, vc.w}, v0[4], v1[4];
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        int jc = j0 + c;
        float tsk = ((wsum0[jc] + wsum0[16 + jc]) + (wsum0[32 + jc] + wsum0[48 + jc])) + ((wsum0[64 + jc] + wsum0[80 + jc]) + (wsum0[96 + jc] + wsum0[112 + jc]));
        float dv = (vca[c] - tsk) * b_val;
        v0[c] = r0[c] * dec + dv * k0; v1[c] = r1[c] * dec + dv * k1;
        out[c] = v0[c] * q0 + v1[c] * q1;
      }
      if (coop_bf16) {
        *reinterpret_cast<uint2 *>(&state_bf16[sb0])       = make_uint2(coax_p_q4_pack2_bf16(v0[0], v0[1]), coax_p_q4_pack2_bf16(v0[2], v0[3]));
        *reinterpret_cast<uint2 *>(&state_bf16[sb0 + 128]) = make_uint2(coax_p_q4_pack2_bf16(v1[0], v1[1]), coax_p_q4_pack2_bf16(v1[2], v1[3]));
      } else {
        *reinterpret_cast<float4 *>(&state_f32[sb0])       = make_float4(v0[0], v0[1], v0[2], v0[3]);
        *reinterpret_cast<float4 *>(&state_f32[sb0 + 128]) = make_float4(v1[0], v1[1], v1[2], v1[3]);
      }
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      out[c] += __shfl_xor_sync(0xFFFFFFFFu, out[c], 16); out[c] += __shfl_xor_sync(0xFFFFFFFFu, out[c], 8); out[c] += __shfl_xor_sync(0xFFFFFFFFu, out[c], 4);
      if (lane < 4) wsum1[sg * 16 + j0 + c] = out[c];
    }
    __syncthreads();
    if (st_tile < 256 && tid < 16) {
      float ho = ((wsum1[tid] + wsum1[16 + tid]) + (wsum1[32 + tid] + wsum1[48 + tid])) + ((wsum1[64 + tid] + wsum1[80 + tid]) + (wsum1[96 + tid] + wsum1[112 + tid]));
      raw_ho[hv * 128 + jv_base + tid] = ho * inv_sqrt_d;
    }
    if (s_itr + 1 < s_iters) __syncthreads();
  }
}
static __device__ __forceinline__ void oa_coop_moe_tail(
    int64_t item, int64_t n_ctas, int n_ff_exp, int sh_mode, int g_qtype, int save_ring,
    int r_stride, int scale_is_prob, float w_scale, const float *router_logits,
    uint32_t g_sc_b, uint32_t u_sc_b, uint32_t d_sc_b, coax_v_u32 sync_words,
    const uint32_t *sh_gu_w, const void *sh_gu_s, const uint32_t *sh_dn_w, const void *sh_dn_s,
    const uint32_t *gu_w, const void *gu_s, const uint32_t *dn_w, const void *dn_s,
    const float *g_pqs, const float *d_pqs,
    const float *cur_buf, float *shexp_mid, float *shexp_out, float *moe_hidden,
    float *route_wts, const float *shexp_scale, uint32_t *active_exp, int32_t *n_active_out,
    const float *inj, float *res_hc, float *ring_hc, float *sm_w0, float *sm_w1,
    uint32_t *sm_sh_buf, uint32_t *sh_ae, float *sh_rw, uint32_t *sm_buf = nullptr, int shexp_pre = 0) {
  (void)sm_w1; (void)shexp_out;
#if OA_SM90A_ENABLED || OA_SM120A_ENABLED
  if (!sm_buf) return;
  uint32_t *sm_lo = sm_buf;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  if (sg == 0) {
    const float neg_inf = -3.0e38f;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) v[k] = (r_stride > 0) ? router_logits[lane + k * 32] : neg_inf;
    float my_wv = neg_inf;
    uint32_t my_wi = 0u;
    if (r_stride > 0) {
      #pragma unroll 1
      for (int slot = 0; slot < 8; slot++) {
        float bv = v[0]; int bi = lane;
        #pragma unroll
        for (int k = 1; k < 8; k++) { if (v[k] > bv) { bv = v[k]; bi = lane + k * 32; } }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
          float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        #pragma unroll
        for (int k = 0; k < 8; k++) { if (bi == lane + k * 32) v[k] = neg_inf; }
        if (lane == slot) { my_wv = bv; my_wi = (uint32_t)bi & 255u; }
      }
    }
    float wv0 = __shfl_sync(0xFFFFFFFFu, my_wv, 0);
    float ev = (lane < 8) ? expf(my_wv - wv0) : 0.0f;
    float esum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++) esum += __shfl_sync(0xFFFFFFFFu, ev, j);
    if (lane < 8) {
      sh_ae[lane] = (my_wi << 20) | ((uint32_t)lane << 6) | 1u;
      sh_rw[lane] = ev * (w_scale / esum);
    } else if (lane == 8) {
      float ssc = (scale_is_prob != 0) ? ((r_stride > 256) ? coax_p_q4_sigmoid(router_logits[256]) : 1.0f) : shexp_scale[0];
      sh_ae[8] = (256u << 20) | (8u << 6) | 1u;
      sh_rw[8] = ssc;
    }
  }
  int n_act = 8;
#if OA_SM90A_ENABLED
  if (g_qtype == 1000) {
    if (sh_mode == 10) n_act = 9;
    {
      const float4 *c4p = reinterpret_cast<const float4 *>(cur_buf);
      float4 f0 = __ldg(&c4p[tid]), f1 = __ldg(&c4p[tid + 256]);
      float xm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                       fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 16)); xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 8));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 4));  xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 2));
      xm = fmaxf(xm, __shfl_xor_sync(0xFFFFFFFFu, xm, 1));
      if (lane == 0) sm_w0[sg] = xm;
      __syncthreads();
      float am_x = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
      float x_sc = (am_x > 0.0f) ? am_x : 1.0f, x_inv = (am_x > 0.0f) ? (1.0f / am_x) : 0.0f;
      sm_lo[tid * 2 + 0] = oa_coop_pack_f16x2(f0.x * x_inv, f0.y * x_inv);
      sm_lo[tid * 2 + 1] = oa_coop_pack_f16x2(f0.z * x_inv, f0.w * x_inv);
      sm_lo[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(f1.x * x_inv, f1.y * x_inv);
      sm_lo[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(f1.z * x_inv, f1.w * x_inv);
      __syncthreads();
      if (sh_mode == 10 && item == 0 && tid == 0) {
        route_wts[8] = sh_rw[8]; active_exp[8] = sh_ae[8]; n_active_out[0] = 9;
      }
      int gu_act = (shexp_pre != 0 && sh_mode == 10) ? 8 : n_act;
      int tot_gu = gu_act * n_ff_exp, step_w = (int)n_ctas * 8;
      const uint4 *gw4 = reinterpret_cast<const uint4 *>(gu_w);
      const float *gsc = reinterpret_cast<const float *>(gu_s);
      int ct_w = lane >> 2, c4 = lane & 3;
      #pragma unroll 1
      for (int gt = (int)item + sg * (int)n_ctas; gt < tot_gu; gt += step_w) {
        int ai = gt >> 9, r0 = gt & 511;
        int exp_id = (int)(sh_ae[ai] >> 20);
        int64_t gb = (int64_t)exp_id * 1024, ub = gb + 512;
        int64_t gr = gb + r0, ur = ub + r0;
        int rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        const uint4 *gt_b = gw4 + ((gr >> 6) * 32) * 256;
        const uint4 *ut_b = gw4 + ((ur >> 6) * 32) * 256;
        float acc_g = 0.0f, acc_u = 0.0f;
        #pragma unroll 2
        for (int t8 = 0; t8 < 4; t8++) {
          int ct = t8 * 8 + ct_w;
          const uint32_t *xp = sm_lo + (ct * 4 + log_c4) * 8;
          float sg0 = __ldg(&gsc[gr * 16 + (ct >> 1)]);
          float su0 = __ldg(&gsc[ur * 16 + (ct >> 1)]);
          uint4 wg0 = __ldg(&gt_b[ct * 256 + rl * 4 + c4]);
          uint4 wu0 = __ldg(&ut_b[ct * 256 + rl * 4 + c4]);
          acc_g = __fmaf_rn(oa_coop_dot16_fp8_f16(wg0, xp), sg0, acc_g);
          acc_u = __fmaf_rn(oa_coop_dot16_fp8_f16(wu0, xp), su0, acc_u);
        }
        acc_g = coax_p_q4_warp_sum_f32(acc_g);
        acc_u = coax_p_q4_warp_sum_f32(acc_u);
        if (lane == 0) {
          int off = (int)((sh_ae[ai] >> 6) & 16383u);
          moe_hidden[(int64_t)off * 512 + r0] = oa_sm90_silu(acc_g * x_sc) * (acc_u * x_sc);
        }
      }
    }
    coax_p_q4_grid_barrier_lead(sync_words, n_ctas); __syncthreads();
    int h_f2 = n_ff_exp >> 1;
    if (h_f2 == 256) {
      int ct_g = lane >> 3, row_off = (lane >> 2) & 1, c4 = lane & 3;
      {
        int off = (int)((sh_ae[sg] >> 6) & 16383u);
        const float4 *hp4 = reinterpret_cast<const float4 *>(moe_hidden + (int64_t)off * 512);
        float4 h0 = __ldg(&hp4[lane]), h1 = __ldg(&hp4[32 + lane]), h2 = __ldg(&hp4[64 + lane]), h3 = __ldg(&hp4[96 + lane]);
        float hm = fmaxf(
            fmaxf(fmaxf(fabsf(h0.x), fabsf(h0.y)), fmaxf(fabsf(h0.z), fabsf(h0.w))),
            fmaxf(fmaxf(fabsf(h1.x), fabsf(h1.y)), fmaxf(fabsf(h1.z), fabsf(h1.w))));
        hm = fmaxf(hm, fmaxf(
            fmaxf(fmaxf(fabsf(h2.x), fabsf(h2.y)), fmaxf(fabsf(h2.z), fabsf(h2.w))),
            fmaxf(fmaxf(fabsf(h3.x), fabsf(h3.y)), fmaxf(fabsf(h3.z), fabsf(h3.w)))));
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 16)); hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 8));
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 4));  hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 2));
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 1));
        if (lane == 0) sh_rw[sg] *= (hm > 0.0f) ? hm : 0.0f;
        float h_inv = (hm > 0.0f) ? (1.0f / hm) : 0.0f;
        uint32_t *dst = sm_buf + sg * 256;
        dst[lane * 2 + 0] = oa_coop_pack_f16x2(h0.x * h_inv, h0.y * h_inv);
        dst[lane * 2 + 1] = oa_coop_pack_f16x2(h0.z * h_inv, h0.w * h_inv);
        dst[(32 + lane) * 2 + 0] = oa_coop_pack_f16x2(h1.x * h_inv, h1.y * h_inv);
        dst[(32 + lane) * 2 + 1] = oa_coop_pack_f16x2(h1.z * h_inv, h1.w * h_inv);
        dst[(64 + lane) * 2 + 0] = oa_coop_pack_f16x2(h2.x * h_inv, h2.y * h_inv);
        dst[(64 + lane) * 2 + 1] = oa_coop_pack_f16x2(h2.z * h_inv, h2.w * h_inv);
        dst[(96 + lane) * 2 + 0] = oa_coop_pack_f16x2(h3.x * h_inv, h3.y * h_inv);
        dst[(96 + lane) * 2 + 1] = oa_coop_pack_f16x2(h3.z * h_inv, h3.w * h_inv);
        if (n_act > 8) {
          int off8 = (int)((sh_ae[8] >> 6) & 16383u);
          float2 hv8 = __ldg(&reinterpret_cast<const float2 *>(moe_hidden + (int64_t)off8 * 512)[tid]);
          float hm8 = fmaxf(fabsf(hv8.x), fabsf(hv8.y));
          hm8 = fmaxf(hm8, __shfl_xor_sync(0xFFFFFFFFu, hm8, 16)); hm8 = fmaxf(hm8, __shfl_xor_sync(0xFFFFFFFFu, hm8, 8));
          hm8 = fmaxf(hm8, __shfl_xor_sync(0xFFFFFFFFu, hm8, 4));  hm8 = fmaxf(hm8, __shfl_xor_sync(0xFFFFFFFFu, hm8, 2));
          hm8 = fmaxf(hm8, __shfl_xor_sync(0xFFFFFFFFu, hm8, 1));
          if (lane == 0) sm_w0[sg] = hm8;
          __syncthreads();
          float am8 = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
          if (tid == 0) sh_rw[8] *= (am8 > 0.0f) ? am8 : 0.0f;
          float inv8 = (am8 > 0.0f) ? (1.0f / am8) : 0.0f;
          sm_sh_buf[tid] = oa_coop_pack_f16x2(hv8.x * inv8, hv8.y * inv8);
        }
      }
      __syncthreads();
      const uint4 *dw4 = reinterpret_cast<const uint4 *>(dn_w);
      const float *dsc = reinterpret_cast<const float *>(dn_s);
      int rg_lo = (int)(((int64_t)item * 1024) / n_ctas);
      int rg_hi = (int)((((int64_t)item + 1) * 1024) / n_ctas);
      int exp_id = (int)(sh_ae[sg] >> 20);
      int64_t db = (int64_t)exp_id * 2048;
      const uint32_t *h_sm = sm_buf + sg * 256;
      float rw = sh_rw[sg];
      int sh_exp = (n_act > 8) ? (int)(sh_ae[8] >> 20) : 0;
      int64_t sb_d = (int64_t)sh_exp * 2048;
      float rw8 = (n_act > 8) ? sh_rw[8] : 0.0f;
      for (int rg = rg_lo; rg < rg_hi; rg++) {
        int r0 = rg * 2, r = r0 + row_off;
        int rl = r & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        int64_t dr = db + r;
        const uint4 *dt_b = dw4 + (((db + r0) >> 6) * 8) * 256;
        float s0 = __ldg(&dsc[dr * 4 + (ct_g >> 1)]) * rw;
        uint4 w0 = __ldg(&dt_b[ct_g * 256 + rl * 4 + c4]);
        float s1 = __ldg(&dsc[dr * 4 + 2 + (ct_g >> 1)]) * rw;
        uint4 w1 = __ldg(&dt_b[(4 + ct_g) * 256 + rl * 4 + c4]);
        float acc = __fmaf_rn(oa_coop_dot16_fp8_f16(w0, h_sm + (ct_g * 4 + log_c4) * 8), s0,
                              oa_coop_dot16_fp8_f16(w1, h_sm + ((4 + ct_g) * 4 + log_c4) * 8) * s1);
        if (n_act > 8 && sg < 4 && (ct_g < 2)) {
          int ct_s = sg * 2 + ct_g;
          int64_t sr_d = sb_d + r;
          const uint4 *st_b = dw4 + (((sb_d + r0) >> 6) * 8) * 256;
          float ss0 = __ldg(&dsc[sr_d * 4 + (ct_s >> 1)]) * rw8;
          uint4 sw0 = __ldg(&st_b[ct_s * 256 + rl * 4 + c4]);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(sw0, sm_sh_buf + (ct_s * 4 + log_c4) * 8), ss0, acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (ct_g == 0 && c4 == 0) sm_w0[sg * 2 + row_off] = acc;
        __syncthreads();
        if (sg == 0 && lane < 2) {
          float bv = ((sm_w0[lane] + sm_w0[2 + lane]) + (sm_w0[4 + lane] + sm_w0[6 + lane])) +
                     ((sm_w0[8 + lane] + sm_w0[10 + lane]) + (sm_w0[12 + lane] + sm_w0[14 + lane]));
          float rv0 = res_hc[0 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[0]))) * bv; res_hc[0 * 2048 + r0 + lane] = rv0; if (save_ring) ring_hc[0 * 2048 + r0 + lane] = rv0;
          float rv1 = res_hc[1 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[1]))) * bv; res_hc[1 * 2048 + r0 + lane] = rv1; if (save_ring) ring_hc[1 * 2048 + r0 + lane] = rv1;
          float rv2 = res_hc[2 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[2]))) * bv; res_hc[2 * 2048 + r0 + lane] = rv2; if (save_ring) ring_hc[2 * 2048 + r0 + lane] = rv2;
          float rv3 = res_hc[3 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[3]))) * bv; res_hc[3 * 2048 + r0 + lane] = rv3; if (save_ring) ring_hc[3 * 2048 + r0 + lane] = rv3;
        }
        if (rg + 1 < rg_hi) __syncthreads();
      }
      return;
    }
  }
#endif
#if OA_SM120A_ENABLED
  if (g_qtype == 1001) {
    uint32_t *sm_sh_x = sm_buf + 1024;
    const float4 *c4p = reinterpret_cast<const float4 *>(cur_buf);
    float4 f0 = __ldg(&c4p[tid]), f1 = __ldg(&c4p[tid + 256]);
    float shx_sc = 1.0f;
    if (shexp_pre == 0) {
      float xm_sh = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                          fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
      xm_sh = fmaxf(xm_sh, __shfl_xor_sync(0xFFFFFFFFu, xm_sh, 16)); xm_sh = fmaxf(xm_sh, __shfl_xor_sync(0xFFFFFFFFu, xm_sh, 8));
      xm_sh = fmaxf(xm_sh, __shfl_xor_sync(0xFFFFFFFFu, xm_sh, 4));  xm_sh = fmaxf(xm_sh, __shfl_xor_sync(0xFFFFFFFFu, xm_sh, 2));
      xm_sh = fmaxf(xm_sh, __shfl_xor_sync(0xFFFFFFFFu, xm_sh, 1));
      if (lane == 0) sm_w0[sg] = xm_sh;
    }
    if (g_pqs != nullptr) {
      const float4 *q4p = reinterpret_cast<const float4 *>(g_pqs);
      float4 q0 = __ldg(&q4p[tid]), q1 = __ldg(&q4p[tid + 256]);
      f0.x *= q0.x; f0.y *= q0.y; f0.z *= q0.z; f0.w *= q0.w;
      f1.x *= q1.x; f1.y *= q1.y; f1.z *= q1.z; f1.w *= q1.w;
    }
    float xm_nv = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                        fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    xm_nv = fmaxf(xm_nv, __shfl_xor_sync(0xFFFFFFFFu, xm_nv, 16)); xm_nv = fmaxf(xm_nv, __shfl_xor_sync(0xFFFFFFFFu, xm_nv, 8));
    xm_nv = fmaxf(xm_nv, __shfl_xor_sync(0xFFFFFFFFu, xm_nv, 4));  xm_nv = fmaxf(xm_nv, __shfl_xor_sync(0xFFFFFFFFu, xm_nv, 2));
    xm_nv = fmaxf(xm_nv, __shfl_xor_sync(0xFFFFFFFFu, xm_nv, 1));
    if (lane == 0) sm_w0[8 + sg] = xm_nv;
    __syncthreads();
    float am_nvx = fmaxf(fmaxf(fmaxf(sm_w0[8], sm_w0[9]), fmaxf(sm_w0[10], sm_w0[11])), fmaxf(fmaxf(sm_w0[12], sm_w0[13]), fmaxf(sm_w0[14], sm_w0[15])));
    float nvx_sc = (am_nvx > 0.0f) ? am_nvx : 1.0f, nvx_inv = (am_nvx > 0.0f) ? (1.0f / am_nvx) : 0.0f;
    sm_lo[tid * 2 + 0] = oa_coop_pack_f16x2(f0.x * nvx_inv, f0.y * nvx_inv);
    sm_lo[tid * 2 + 1] = oa_coop_pack_f16x2(f0.z * nvx_inv, f0.w * nvx_inv);
    sm_lo[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(f1.x * nvx_inv, f1.y * nvx_inv);
    sm_lo[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(f1.z * nvx_inv, f1.w * nvx_inv);
    if (shexp_pre == 0) {
      float am_shx = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
      shx_sc = (am_shx > 0.0f) ? am_shx : 1.0f;
      float shx_inv = (am_shx > 0.0f) ? (1.0f / am_shx) : 0.0f;
      float4 s0 = __ldg(&c4p[tid]), s1 = __ldg(&c4p[tid + 256]);
      sm_sh_x[tid * 2 + 0] = oa_coop_pack_f16x2(s0.x * shx_inv, s0.y * shx_inv);
      sm_sh_x[tid * 2 + 1] = oa_coop_pack_f16x2(s0.z * shx_inv, s0.w * shx_inv);
      sm_sh_x[(tid + 256) * 2 + 0] = oa_coop_pack_f16x2(s1.x * shx_inv, s1.y * shx_inv);
      sm_sh_x[(tid + 256) * 2 + 1] = oa_coop_pack_f16x2(s1.z * shx_inv, s1.w * shx_inv);
    }
    __syncthreads();
    float g_sc = __uint_as_float(g_sc_b) * nvx_sc, u_sc = __uint_as_float(u_sc_b) * nvx_sc, d_sc = __uint_as_float(d_sc_b);
    int has_sh = (sh_mode == 11 && shexp_pre == 0) ? 1 : 0;
    const uint4 *gw4 = reinterpret_cast<const uint4 *>(gu_w);
    const uint32_t *gsc = reinterpret_cast<const uint32_t *>(gu_s);
    const uint4 *sh_gw4 = reinterpret_cast<const uint4 *>(sh_gu_w);
    const uint32_t *sh_gsc = reinterpret_cast<const uint32_t *>(sh_gu_s);
    int c4 = lane & 3;
    if ((int)n_ctas >= 512 && n_ff_exp == 512 && shexp_pre != 0) {
      if (item < 512) {
        int gt = (int)item * 8 + sg, ai = gt >> 9, r0 = gt & 511;
        int is_up = lane >> 4, ct_g = (lane >> 2) & 3, rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        int exp_id = (int)(sh_ae[ai] >> 20);
        int64_t rb = (int64_t)exp_id * 1024 + (is_up ? 512 : 0), rr = rb + r0;
        const uint4 *rt_b = gw4 + ((rr >> 6) * 16) * 256;
        int sh_nv = (log_c4 & 1) * 16;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t4 = 0; t4 < 4; t4 += 2) {
          int ct0 = t4 * 4 + ct_g, u0 = ct0 * 4 + log_c4;
          int ct1 = (t4 + 1) * 4 + ct_g, u1 = ct1 * 4 + log_c4;
          uint32_t sc0 = __ldg(&gsc[rr * 32 + (u0 >> 1)]);
          uint4 wv0 = __ldg(&rt_b[ct0 * 256 + rl * 4 + c4]);
          uint32_t sc1 = __ldg(&gsc[rr * 32 + (u1 >> 1)]);
          uint4 wv1 = __ldg(&rt_b[ct1 * 256 + rl * 4 + c4]);
          acc += oa_coop_dot32_nvfp4_f16(wv0, oa_sm120_ue4m3_to_f32((sc0 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((sc0 >> (sh_nv + 8)) & 255u), sm_lo + u0 * 16);
          acc += oa_coop_dot32_nvfp4_f16(wv1, oa_sm120_ue4m3_to_f32((sc1 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((sc1 >> (sh_nv + 8)) & 255u), sm_lo + u1 * 16);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        float up_v = __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (lane == 0) moe_hidden[(int64_t)((sh_ae[ai] >> 6) & 16383u) * 512 + r0] = oa_sm120_silu(acc * g_sc) * (up_v * u_sc);
      }
    } else if ((int)n_ctas >= 640 && n_ff_exp == 512) {
      if (has_sh && item < 128) {
        int pair = sg >> 1, is_up = sg & 1, r0 = (int)item * 4 + pair;
        int ct_g = lane >> 2, rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        int rr = (is_up ? 512 : 0) + r0;
        const uint4 *rt_b = sh_gw4 + ((rr >> 6) * 32) * 256;
        int sh_mx = ((ct_g & 1) * 2 + (log_c4 >> 1)) * 8;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t8 = 0; t8 < 4; t8 += 2) {
          int ct0 = t8 * 8 + ct_g, ct1 = (t8 + 1) * 8 + ct_g;
          uint32_t sc0 = __ldg(&sh_gsc[rr * 16 + (ct0 >> 1)]);
          uint4 wv0 = __ldg(&rt_b[ct0 * 256 + rl * 4 + c4]);
          uint32_t sc1 = __ldg(&sh_gsc[rr * 16 + (ct1 >> 1)]);
          uint4 wv1 = __ldg(&rt_b[ct1 * 256 + rl * 4 + c4]);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(wv0, sm_sh_x + (ct0 * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sc0 >> sh_mx) & 255u), acc);
          acc = __fmaf_rn(oa_coop_dot16_fp8_f16(wv1, sm_sh_x + (ct1 * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sc1 >> sh_mx) & 255u), acc);
        }
        acc = coax_p_q4_warp_sum_f32(acc);
        if (is_up && lane == 0) sm_w0[pair] = acc;
        __syncthreads();
        if (!is_up && lane == 0) shexp_mid[r0] = oa_sm120_silu(acc * shx_sc) * (sm_w0[pair] * shx_sc);
      } else if (item >= 128 && item < 640) {
        int gt = ((int)item - 128) * 8 + sg, ai = gt >> 9, r0 = gt & 511;
        int is_up = lane >> 4, ct_g = (lane >> 2) & 3, rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        int exp_id = (int)(sh_ae[ai] >> 20);
        int64_t rb = (int64_t)exp_id * 1024 + (is_up ? 512 : 0), rr = rb + r0;
        const uint4 *rt_b = gw4 + ((rr >> 6) * 16) * 256;
        int sh_nv = (log_c4 & 1) * 16;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t4 = 0; t4 < 4; t4 += 2) {
          int ct0 = t4 * 4 + ct_g, u0 = ct0 * 4 + log_c4;
          int ct1 = (t4 + 1) * 4 + ct_g, u1 = ct1 * 4 + log_c4;
          uint32_t sc0 = __ldg(&gsc[rr * 32 + (u0 >> 1)]);
          uint4 wv0 = __ldg(&rt_b[ct0 * 256 + rl * 4 + c4]);
          uint32_t sc1 = __ldg(&gsc[rr * 32 + (u1 >> 1)]);
          uint4 wv1 = __ldg(&rt_b[ct1 * 256 + rl * 4 + c4]);
          acc += oa_coop_dot32_nvfp4_f16(wv0, oa_sm120_ue4m3_to_f32((sc0 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((sc0 >> (sh_nv + 8)) & 255u), sm_lo + u0 * 16);
          acc += oa_coop_dot32_nvfp4_f16(wv1, oa_sm120_ue4m3_to_f32((sc1 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((sc1 >> (sh_nv + 8)) & 255u), sm_lo + u1 * 16);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        float up_v = __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (lane == 0) moe_hidden[(int64_t)((sh_ae[ai] >> 6) & 16383u) * 512 + r0] = oa_sm120_silu(acc * g_sc) * (up_v * u_sc);
      }
    } else {
      int all_act = has_sh ? 9 : 8;
      int tot_rows = all_act * n_ff_exp, step_w = (int)n_ctas * 8;
      int is_up = lane >> 4, ct_g = (lane >> 2) & 3;
      #pragma unroll 1
      for (int gt = (int)item + sg * (int)n_ctas; gt < tot_rows; gt += step_w) {
        int is_sh = (has_sh && gt < n_ff_exp) ? 1 : 0;
        int g2 = has_sh ? (gt - n_ff_exp) : gt;
        int ai = is_sh ? 0 : (g2 / n_ff_exp), r0 = is_sh ? gt : (g2 % n_ff_exp);
        int rl = r0 & 63, log_c4 = c4 ^ ((rl >> 1) & 3);
        float acc = 0.0f;
        if (!is_sh) {
          int exp_id = (int)(sh_ae[ai] >> 20);
          int64_t rb = (int64_t)exp_id * 2 * n_ff_exp + (is_up ? n_ff_exp : 0), rr = rb + r0;
          const uint4 *rt_b = gw4 + ((rr >> 6) * 16) * 256;
          int sh_nv = (log_c4 & 1) * 16;
          #pragma unroll 1
          for (int t4 = 0; t4 < 4; t4++) {
            int ct0 = t4 * 4 + ct_g, u0 = ct0 * 4 + log_c4;
            uint32_t sc0 = __ldg(&gsc[rr * 32 + (u0 >> 1)]);
            uint4 wv0 = __ldg(&rt_b[ct0 * 256 + rl * 4 + c4]);
            acc += oa_coop_dot32_nvfp4_f16(wv0, oa_sm120_ue4m3_to_f32((sc0 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((sc0 >> (sh_nv + 8)) & 255u), sm_lo + u0 * 16);
          }
        } else {
          int rr = (is_up ? n_ff_exp : 0) + r0;
          const uint4 *rt_b = sh_gw4 + ((rr >> 6) * 32) * 256;
          int sh_mx = ((ct_g & 1) * 2 + (log_c4 >> 1)) * 8;
          #pragma unroll 1
          for (int t4 = 0; t4 < 8; t4++) {
            int ct = t4 * 4 + ct_g;
            uint32_t sc = __ldg(&sh_gsc[rr * 16 + (ct >> 1)]);
            uint4 wv = __ldg(&rt_b[ct * 256 + rl * 4 + c4]);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(wv, sm_sh_x + (ct * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((sc >> sh_mx) & 255u), acc);
          }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2); acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        float up_v = __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (lane == 0) {
          if (!is_sh) moe_hidden[(int64_t)((sh_ae[ai] >> 6) & 16383u) * n_ff_exp + r0] = oa_sm120_silu(acc * g_sc) * (up_v * u_sc);
          else shexp_mid[r0] = oa_sm120_silu(acc * shx_sc) * (up_v * shx_sc);
        }
      }
    }
    coax_p_q4_grid_barrier_lead(sync_words, n_ctas); __syncthreads();
    int h_f2 = n_ff_exp >> 1;
    if (h_f2 == 256) {
      if ((int)item >= 512 && (int)n_ctas >= 512) return;
      {
        int off = (int)((sh_ae[sg] >> 6) & 16383u);
        const float2 *hp = reinterpret_cast<const float2 *>(moe_hidden + (int64_t)off * 512);
        const float2 *qp = (d_pqs != nullptr) ? reinterpret_cast<const float2 *>(d_pqs) : nullptr;
        float hm = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 8; k++) {
          int idx2 = k * 32 + lane;
          float2 hv = __ldg(&hp[idx2]);
          if (qp != nullptr) { float2 qv = __ldg(&qp[idx2]); hv.x *= qv.x; hv.y *= qv.y; }
          hm = fmaxf(hm, fmaxf(fabsf(hv.x), fabsf(hv.y)));
        }
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 16)); hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 8));
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 4));  hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 2));
        hm = fmaxf(hm, __shfl_xor_sync(0xFFFFFFFFu, hm, 1));
        if (lane == 0) sh_rw[sg] *= ((hm > 0.0f) ? hm : 0.0f) * d_sc;
        float h_inv = (hm > 0.0f) ? (1.0f / hm) : 0.0f;
        uint32_t *dst = sm_buf + sg * 256;
        #pragma unroll 1
        for (int k = 0; k < 8; k++) {
          int idx2 = k * 32 + lane;
          float2 hv = __ldg(&hp[idx2]);
          if (qp != nullptr) { float2 qv = __ldg(&qp[idx2]); hv.x *= qv.x; hv.y *= qv.y; }
          dst[idx2] = oa_coop_pack_f16x2(hv.x * h_inv, hv.y * h_inv);
        }
      }
      float shm_sc = 1.0f;
      if (sh_mode == 11) {
        float2 sv = __ldg(&reinterpret_cast<const float2 *>(shexp_mid)[tid]);
        float sm_m = fmaxf(fabsf(sv.x), fabsf(sv.y));
        sm_m = fmaxf(sm_m, __shfl_xor_sync(0xFFFFFFFFu, sm_m, 16)); sm_m = fmaxf(sm_m, __shfl_xor_sync(0xFFFFFFFFu, sm_m, 8));
        sm_m = fmaxf(sm_m, __shfl_xor_sync(0xFFFFFFFFu, sm_m, 4));  sm_m = fmaxf(sm_m, __shfl_xor_sync(0xFFFFFFFFu, sm_m, 2));
        sm_m = fmaxf(sm_m, __shfl_xor_sync(0xFFFFFFFFu, sm_m, 1));
        if (lane == 0) sm_w0[sg] = sm_m;
        __syncthreads();
        float am_sm = fmaxf(fmaxf(fmaxf(sm_w0[0], sm_w0[1]), fmaxf(sm_w0[2], sm_w0[3])), fmaxf(fmaxf(sm_w0[4], sm_w0[5]), fmaxf(sm_w0[6], sm_w0[7])));
        shm_sc = (am_sm > 0.0f) ? am_sm : 1.0f;
        float shm_inv = (am_sm > 0.0f) ? (1.0f / am_sm) : 0.0f;
        sm_sh_buf[tid] = oa_coop_pack_f16x2(sv.x * shm_inv, sv.y * shm_inv);
      }
      __syncthreads();
      const uint4 *dw4 = reinterpret_cast<const uint4 *>(dn_w);
      const uint32_t *dsc = reinterpret_cast<const uint32_t *>(dn_s);
      const uint4 *sh_dw4 = reinterpret_cast<const uint4 *>(sh_dn_w);
      const uint32_t *sh_dsc = reinterpret_cast<const uint32_t *>(sh_dn_s);
      int half = lane >> 4, r4_off = (lane >> 2) & 3;
      int n_iters = (512 + (int)n_ctas - 1) / (int)n_ctas;
      int exp_id = (int)(sh_ae[sg] >> 20);
      int64_t db = (int64_t)exp_id * 2048;
      const uint32_t *h_sm = sm_buf + sg * 256;
      float rw_d = sh_rw[sg];
      float rw_sh = sh_rw[8] * shm_sc;
      for (int itr = 0; itr < n_iters; itr++) {
        int rg = itr * (int)n_ctas + (int)item, r0 = rg * 4, r = r0 + r4_off;
        int rl = r & 63, log_c4 = c4 ^ ((rl >> 1) & 3), sh_nv = (log_c4 & 1) * 16;
        float acc = 0.0f;
        if (rg < 512) {
          int64_t dr = db + r;
          const uint4 *dt_b = dw4 + (((db + r0) >> 6) * 4) * 256;
          int u0 = half * 4 + log_c4, u1 = (half + 2) * 4 + log_c4;
          uint32_t s0 = __ldg(&dsc[dr * 8 + (u0 >> 1)]);
          uint4 w0 = __ldg(&dt_b[half * 256 + rl * 4 + c4]);
          uint32_t s1 = __ldg(&dsc[dr * 8 + (u1 >> 1)]);
          uint4 w1 = __ldg(&dt_b[(half + 2) * 256 + rl * 4 + c4]);
          float d_nv = oa_coop_dot32_nvfp4_f16(w0, oa_sm120_ue4m3_to_f32((s0 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((s0 >> (sh_nv + 8)) & 255u), h_sm + u0 * 16)
                     + oa_coop_dot32_nvfp4_f16(w1, oa_sm120_ue4m3_to_f32((s1 >> sh_nv) & 255u), oa_sm120_ue4m3_to_f32((s1 >> (sh_nv + 8)) & 255u), h_sm + u1 * 16);
          acc = d_nv * rw_d;
          if (sh_mode == 11 && sg < 4) {
            const uint4 *st_b = sh_dw4 + ((r0 >> 6) * 8) * 256;
            int sh_mx = (half * 2 + (log_c4 >> 1)) * 8;
            uint32_t ssw = __ldg(&sh_dsc[r * 4 + sg]);
            uint4 swv = __ldg(&st_b[(sg * 2 + half) * 256 + rl * 4 + c4]);
            acc = __fmaf_rn(oa_coop_dot16_fp8_f16(swv, sm_sh_buf + ((sg * 2 + half) * 4 + log_c4) * 8), oa_sm120_ue8m0_to_f32((ssw >> sh_mx) & 255u) * rw_sh, acc);
          }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half == 0 && c4 == 0) sm_w0[sg * 4 + r4_off] = acc;
        __syncthreads();
        if (rg < 512 && sg == 0 && lane < 4) {
          float bv = ((sm_w0[lane] + sm_w0[4 + lane]) + (sm_w0[8 + lane] + sm_w0[12 + lane])) +
                     ((sm_w0[16 + lane] + sm_w0[20 + lane]) + (sm_w0[24 + lane] + sm_w0[28 + lane]));
          float rv0 = res_hc[0 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[0]))) * bv; res_hc[0 * 2048 + r0 + lane] = rv0; if (save_ring) ring_hc[0 * 2048 + r0 + lane] = rv0;
          float rv1 = res_hc[1 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[1]))) * bv; res_hc[1 * 2048 + r0 + lane] = rv1; if (save_ring) ring_hc[1 * 2048 + r0 + lane] = rv1;
          float rv2 = res_hc[2 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[2]))) * bv; res_hc[2 * 2048 + r0 + lane] = rv2; if (save_ring) ring_hc[2 * 2048 + r0 + lane] = rv2;
          float rv3 = res_hc[3 * 2048 + r0 + lane] + (2.0f / (1.0f + __expf(-inj[3]))) * bv; res_hc[3 * 2048 + r0 + lane] = rv3; if (save_ring) ring_hc[3 * 2048 + r0 + lane] = rv3;
        }
        if (itr + 1 < n_iters) __syncthreads();
      }
      return;
    }
  }
#endif
  (void)sh_gu_w; (void)sh_gu_s; (void)sh_dn_w; (void)sh_dn_s; (void)shexp_mid;
  (void)g_sc_b; (void)u_sc_b; (void)d_sc_b; (void)g_pqs; (void)d_pqs;
#endif
}

static __device__ __forceinline__ void oa_coop_hc_up_stage3(
    int64_t item, int64_t n_ctas, int quant_q8, int64_t up_blk_off,
    coax_v_u32 sync_words, const uint32_t *sh_xqs, const float *sh_xd,
    const uint32_t *qs_hc, const uint16_t *ds_hc, const float *xn_out,
    float *mixed_out, uint32_t *x_qs_out, uint32_t *x_dm_out, float *sh_m) {
  (void)sync_words;
  int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
  int blk16 = lane >> 1, cb = blk16 & 7, half = lane & 1, xq_b = cb * 8 + half * 4;
  uint32_t xq0 = sh_xqs[xq_b + 0], xq1 = sh_xqs[xq_b + 1], xq2 = sh_xqs[xq_b + 2], xq3 = sh_xqs[xq_b + 3];
  float xd = sh_xd[cb * 8];
  const uint4 *qs4 = reinterpret_cast<const uint4 *>(qs_hc);
  if (quant_q8 == 0) {
    // 100%-SM-balanced striped HC up (1 col/warp striped across ALL n_ctas, 0 __syncthreads()!)
    int step_w = (int)n_ctas * 8;
    for (int d = (int)item + sg * (int)n_ctas; d < 2048; d += step_w) {
      int64_t b0 = up_blk_off + (int64_t)d * 32;
      uint4 wv0 = __ldg(&qs4[b0 * 2 + lane]), wv1 = __ldg(&qs4[(b0 + 16) * 2 + lane]);
      float sc0 = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b0 + blk16])) * xd;
      float sc1 = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b0 + 16 + blk16])) * xd;
      int dp0 = __dp4a((int)wv0.w, (int)xq3, __dp4a((int)wv0.z, (int)xq2, __dp4a((int)wv0.y, (int)xq1, __dp4a((int)wv0.x, (int)xq0, 0))));
      int dp1 = __dp4a((int)wv1.w, (int)xq3, __dp4a((int)wv1.z, (int)xq2, __dp4a((int)wv1.y, (int)xq1, __dp4a((int)wv1.x, (int)xq0, 0))));
      float s01 = sc0 * (float)dp0, s23 = sc1 * (float)dp1;
      s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 2); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 1);
      s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 8); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 4); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 2); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 1);
      float g1 = __shfl_xor_sync(0xFFFFFFFFu, s01, 16), g3 = __shfl_xor_sync(0xFFFFFFFFu, s23, 16);
      if (lane == 0) {
        mixed_out[d] = (xn_out[d] * coax_p_q4_sigmoid(s01) + xn_out[d + 2048] * coax_p_q4_sigmoid(g1) +
                        xn_out[d + 4096] * coax_p_q4_sigmoid(s23) + xn_out[d + 6144] * coax_p_q4_sigmoid(g3)) * 0.25f;
      }
    }
    return;
  }
  int u_iters = (64 + (int)n_ctas - 1) / (int)n_ctas;
  for (int u_itr = 0; u_itr < u_iters; u_itr++) {
    int ut = u_itr * (int)n_ctas + (int)item;
    if (ut < 64) {
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        int dl = p * 8 + sg, d = ut * 32 + dl;
        int64_t b0 = up_blk_off + (int64_t)d * 32;
        uint4 wv0 = __ldg(&qs4[b0 * 2 + lane]), wv1 = __ldg(&qs4[(b0 + 16) * 2 + lane]);
        float sc0 = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b0 + blk16])) * xd;
        float sc1 = coax_cu_f16_to_f32((uint32_t)__ldg(&ds_hc[b0 + 16 + blk16])) * xd;
        int dp0 = __dp4a((int)wv0.w, (int)xq3, __dp4a((int)wv0.z, (int)xq2, __dp4a((int)wv0.y, (int)xq1, __dp4a((int)wv0.x, (int)xq0, 0))));
        int dp1 = __dp4a((int)wv1.w, (int)xq3, __dp4a((int)wv1.z, (int)xq2, __dp4a((int)wv1.y, (int)xq1, __dp4a((int)wv1.x, (int)xq0, 0))));
        float s01 = sc0 * (float)dp0, s23 = sc1 * (float)dp1;
        s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 2); s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 1);
        s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 8); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 4); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 2); s23 += __shfl_xor_sync(0xFFFFFFFFu, s23, 1);
        float g1 = __shfl_xor_sync(0xFFFFFFFFu, s01, 16), g3 = __shfl_xor_sync(0xFFFFFFFFu, s23, 16);
        if (lane == 0) {
          sh_m[dl] = (xn_out[d] * coax_p_q4_sigmoid(s01) + xn_out[d + 2048] * coax_p_q4_sigmoid(g1) +
                      xn_out[d + 4096] * coax_p_q4_sigmoid(s23) + xn_out[d + 6144] * coax_p_q4_sigmoid(g3)) * 0.25f;
        }
      }
    }
    __syncthreads();
    if (ut < 64 && sg == 0) {
      float mv = sh_m[lane];
      mixed_out[ut * 32 + lane] = mv;
      if (quant_q8 != 0) {
        float m = fabsf(mv);
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        uint16_t d16 = coax_p_q4_f32_to_fp16(m * (1.0f / 127.0f));
        float inv_d = (m > 0.0f) ? (127.0f / m) : 0.0f;
        float v0 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 0), v1 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 1);
        float v2 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 2), v3 = __shfl_sync(0xFFFFFFFFu, mv, (lane & 7) * 4 + 3);
        uint32_t qw = coax_p_q4_pack_s8x4_f32(v0, v1, v2, v3, inv_d);
        if (lane < 8) x_qs_out[ut * 8 + lane] = qw;
        int sq = __dp4a((int)qw, 0x01010101, 0);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (lane == 0) x_dm_out[ut] = (uint32_t)d16 | (((uint32_t)sq & 0xFFFFu) << 16);
      }
    }
    __syncthreads();
  }
}
"""

m_anc120 = re.search(r'static __device__[^\n]*\bcoax_k_q4_hc_sublayer_coop_1\([^\n]*\)\s*\{', full_src)
pos_anchor120 = m_anc120.start() if m_anc120 else full_src.find(anchor)
if pos_anchor120 != -1:
    full_src = full_src[:pos_anchor120] + sm120_helpers + "\n" + oa_coop_helpers + "\n" + full_src[pos_anchor120:]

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

coop_hooks = [
    (
        "hc_down2",
        r"(int(?:32|64)_t l_p_iters = )([^\n]*l_n_pairs[^\n]*\);)",
        r"oa_coop_hc_down_stage2(l_item, l_n_ctas, (int)l_down_rows, (int)l_tot_drows, l_down_blk_off, l_inj_blk_off, l_qs_hc.data, l_ds_hc.data, l_xn_qs.data, l_xn_dm.data, l_down_buf.data, l_inj_sep_buf.data, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e);\n  \g<1>0;",
        8,
    ),
    (
        "hc_sub3",
        r"(int(?:32|64)_t l_u_iters = )([^\n]*INT64_C\(32\)[^\n]*\);)",
        r"oa_coop_hc_up_stage3(l_item, l_n_ctas, (int)l_quant_q8, l_up_blk_off, l_sync_words, coax_tg_l_sh_xqs.e, coax_tg_l_sh_xd.e, l_qs_hc.data, l_ds_hc.data, l_xn_out.data, l_mixed_out.data, l_x_qs_out.data, l_x_dm_out.data, coax_tg_l_wsum0.e); return;\n  \g<1>0;",
        2,
    ),
    (
        "hc_fused3_gq",
        r"(int(?:32|64)_t l_u_iters = )([^\n]*INT64_C\(32\)[^\n]*\);)",
        r"oa_coop_hc_up_stage3(l_item, l_n_ctas, 1, l_up_blk_off, l_sync_words, coax_tg_l_sh_xqs.e, coax_tg_l_sh_xd.e, l_qs_hc.data, l_ds_hc.data, l_xn_out.data, l_cur_buf.data, l_x_qs.data, l_x_dm.data, coax_tg_l_wsum0.e);\n  \g<1>0;",
        4,
    ),
    (
        "hc_fused3_moe",
        r"(int(?:32|64)_t l_u_iters = )([^\n]*INT64_C\(32\)[^\n]*\);)",
        r"oa_coop_hc_up_stage3(l_item, l_n_ctas, (OA_COOP_TC_ONLY ? 0 : 1), l_up_blk_off, l_sync_words, coax_tg_l_sh_xqs.e, coax_tg_l_sh_xd.e, l_qs_hc.data, l_ds_hc.data, l_xn_out.data, l_cur_buf.data, l_x_qs.data, l_x_dm.data, coax_tg_l_wsum0.e);\n  \g<1>0;",
        2,
    ),
    (
        "gdn_qkv",
        r"(int(?:32|64)_t l_qg_iters = )([^\n]*\);)",
        r"if (OA_COOP_TC_ONLY || l_qkv_mode >= 10) oa_coop_dense_stage(l_item, l_n_ctas, 12288, 2048, (int)l_qkv_mode, (uint32_t)l_qkv_blk_off, l_w_qkv_u32.data, l_w_gate_u32.data, l_cur_buf.data, l_qkv_buf.data, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e);\n  \1(OA_COOP_TC_ONLY || l_qkv_mode >= 10) ? 0 : \2",
        2,
    ),
    (
        "gdn_ba_q8s",
        r"(int(?:32|64)_t l_md = [^\n]*(?:l_ba_mode|l_ik_mode)[^\n]*;)",
        r"\1 if (OA_COOP_TC_ONLY) l_md = 2;",
        12,
    ),
    (
        "gdn_st6",
        r"(int(?:32|64)_t l_s_iters = )([^\n]*INT64_C\(256\)[^\n]*\);)",
        r"oa_coop_gdn_stage6(l_item, l_n_ctas, (int)l_ba_merged, (int)l_use_bf16, l_conv_out.data, l_ba_buf.data, l_alpha_buf.data, l_ssm_a.data, l_ssm_dt_bias.data, l_state_bf16.data, l_state_f32.data, l_raw_ho.data, coax_tg_l_sh_out.e, coax_tg_l_sh_v3.e, coax_tg_l_sh_ss.e, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e); if (OA_COOP_TC_ONLY || l_out_mode >= 10) { coax_p_q4_grid_barrier_lead(l_sync_words, l_n_ctas); __syncthreads(); oa_coop_gdn_norm_gr_stage78(l_item, l_n_ctas, (int)l_qkv_merged, (int)l_out_mode, (uint32_t)l_out_blk_off, l_eps, l_raw_ho.data, l_qkv_buf.data, l_z_buf.data, l_ssm_norm.data, l_w_out_u32.data, l_grids.data, l_inject_out.data, l_res_hc_inout.data, coax_tg_l_wsum0.e, nullptr); return; }\n  \g<1>0;",
        2,
    ),
    (
        "gdn_out",
        r"(int(?:32|64)_t l_out_tiles = \([^\n]*INT64_C\(64\)[^\n]*INT64_C\(256\)\);)",
        r"if (OA_COOP_TC_ONLY || l_out_mode >= 10) { oa_coop_dense_gr_stage(l_item, l_n_ctas, 2048, 4096, (int)l_out_mode, (uint32_t)l_out_blk_off, l_w_out_u32.data, l_grids.data, l_gdn_out.data, l_inject_out.data, l_res_hc_inout.data, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e); return; }\n  \1",
        2,
    ),
    (
        "qsa_qkv",
        r"(int(?:32|64)_t l_qkv_iters = )([^\n]*\);)",
        r"if (OA_COOP_TC_ONLY || l_q_mode >= 10) oa_coop_dense_stage(l_item, l_n_ctas, 9216, 2048, (int)l_q_mode, (uint32_t)l_q_blk_off, l_wq_u32.data, l_wk_u32.data, l_cur_buf.data, l_qkv_buf.data, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e);\n  \1(OA_COOP_TC_ONLY || l_q_mode >= 10) ? 0 : \2",
        2,
    ),
    (
        "moe_st4",
        r"(int(?:32|64)_t l_sh_tiles = )(\([^\n]*INT64_C\(31\)[^\n]*\);)",
        r"if (OA_COOP_TC_ONLY || l_sh_gu_mode >= 10) { oa_coop_moe_router_stage4(l_item, l_n_ctas, (int)l_r_stride, l_router_blk_off, l_qs_hc.data, l_ds_hc.data, l_cur_buf.data, l_router_logits.data, coax_tg_l_wsum0.e); l_r_pairs = 0; }\n  \1(OA_COOP_TC_ONLY || l_sh_gu_mode >= 10) ? 0 : \2",
        2,
    ),
    (
        "moe_tail",
        r"(if \((?:l_has_shexp|\(int32_t\)\(l_has_shexp\)) != [^\n]*\n  \{\n    int(?:32|64)_t l_shd_tiles =)",
        r"if (OA_COOP_TC_ONLY || l_g_qtype >= 1000) { oa_coop_moe_tail(l_item, l_n_ctas, (int)l_n_ff_exp, (int)l_sh_gu_mode, (int)l_g_qtype, (int)l_save_ring_hc, (int)l_r_stride, (int)l_scale_is_prob, l_w_scale, l_router_logits.data, (uint32_t)l_sh_g_blk_off, (uint32_t)l_sh_u_blk_off, (uint32_t)l_sh_dn_blk_off, l_sync_words, l_sh_g_u32.data, l_sh_u_u32.data, l_sh_d_u32.data, l_sh_g_u16.data, reinterpret_cast<const uint32_t *>(l_gate_exps.data), l_up_exps.data, reinterpret_cast<const uint32_t *>(l_down_exps.data), l_grids.data, (l_sh_u_u16.count == 4096) ? reinterpret_cast<const float *>(l_sh_u_u16.data) : nullptr, (l_sh_d_u16.count == 2 * l_n_ff_exp) ? reinterpret_cast<const float *>(l_sh_d_u16.data) : nullptr, l_cur_buf.data, l_shexp_mid.data, l_shexp_out.data, l_moe_hidden.data, l_route_wts_out.data, l_shexp_scale_out.data, l_active_exp_out.data, l_n_active_out.data, l_inject_out.data, l_res_hc_inout.data, l_ring_hc_out.data, coax_tg_l_wsum0.e, coax_tg_l_wsum1.e, reinterpret_cast<uint32_t *>(coax_tg_l_sh_out.e), coax_tg_l_sh_xqs.e, coax_tg_l_sh_xd.e); return; }\n  \1",
        2,
    ),
]
for hname, hpat, hrep, hexp in coop_hooks:
    full_src, hcnt = re.subn(hpat, hrep, full_src, count=(2 if hname == "hc_sub3" else (4 if hname == "hc_fused3_gq" else 0)))
    if hcnt != hexp:
        sys.stderr.write(f"qwen4-cuda-build.sh: coop hook {hname} matched {hcnt} != {hexp}\n")
        sys.exit(1)

# 8-shard cache-line-padded 2-level grid barrier (applied inside build_ptx_bundle so COAX=skip always gets it!)
grid_bar_2lvl = """static __device__ void coax_p_q4_grid_barrier_lead(coax_v_u32 l_sync_words, int64_t l_n_ctas) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if (l_n_ctas >= 32 && l_sync_words.count >= 512) {
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t bid = blockIdx.x, sh = bid & 7u;
      uint32_t *shard = l_sync_words.data + sh * 32u;
      uint32_t *root  = l_sync_words.data + 256u;
      if (bid >= 8u) {
        uint32_t old_r, tmp, cur_r;
        asm volatile("ld.global.relaxed.gpu.u32 %0, [%1];" : "=r"(old_r) : "l"(root) : "memory");
        asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;" : "=r"(tmp) : "l"(shard), "r"(1u) : "memory");
        (void)tmp;
        for (;;) {
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_r) : "l"(root) : "memory");
          if (((old_r ^ cur_r) & 0x80000000u) != 0u) break;
          __nanosleep(4);
        }
      } else {
        uint32_t cnt = ((uint32_t)l_n_ctas + 7u - sh) >> 3;
        uint32_t nb_s = 0x80000000u - (cnt - 1u);
        uint32_t old_s, cur_s, old_r, cur_r;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;" : "=r"(old_s) : "l"(shard), "r"(nb_s) : "memory");
        for (;;) {
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_s) : "l"(shard) : "memory");
          if (((old_s ^ cur_s) & 0x80000000u) != 0u) break;
          __nanosleep(4);
        }
        uint32_t nb_r = (sh == 0u) ? (0x80000000u - 7u) : 1u;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;" : "=r"(old_r) : "l"(root), "r"(nb_r) : "memory");
        for (;;) {
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_r) : "l"(root) : "memory");
          if (((old_r ^ cur_r) & 0x80000000u) != 0u) break;
          __nanosleep(4);
        }
      }
    }
    __syncthreads();
  } else if (l_n_ctas > 1 && l_sync_words.count >= 1) {
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t *arrived = l_sync_words.data;
      uint32_t nb = (blockIdx.x == 0) ? (0x80000000u - (uint32_t)(l_n_ctas - 1)) : 1u;
      uint32_t old_arrive, cur_arrive;
      asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;" : "=r"(old_arrive) : "l"(arrived), "r"(nb) : "memory");
      for (;;) {
        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_arrive) : "l"(arrived) : "memory");
        if (((old_arrive ^ cur_arrive) & 0x80000000u) != 0u) break;
        __nanosleep(8);
      }
    }
    __syncthreads();
  } else {
    __syncthreads();
  }
#else
  (void)l_sync_words;
  (void)l_n_ctas;
#endif
}"""
full_src, gb_cnt = re.subn(
    r"static __device__[^\n]*\bcoax_p_q4_grid_barrier_lead\(coax_v_u32 l_sync_words, int64_t l_n_ctas\) \{\n.*?\n\}",
    grid_bar_2lvl,
    full_src,
    count=1,
    flags=re.DOTALL,
)
if gb_cnt != 1:
    sys.stderr.write(f"qwen4-cuda-build.sh: grid_bar_2lvl matched {gb_cnt}\n")
    sys.exit(1)

full_src, rcnt = re.subn(
    r'static __device__[^\n]*\bcoax_p_q4_round_s8_u32\(float\s+l_v\)\s*\{.*?\n\}',
    (
        'static __device__ COAX_DEV_INLINE uint32_t coax_p_q4_round_s8_u32(float l_v) {\n'
        '  float r = (l_v >= 0.0f) ? (l_v + 0.5f) : (l_v - 0.5f);\n'
        '  int ri;\n'
        '  asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(ri) : "f"(r));\n'
        '  ri = (ri > 127) ? 127 : ((ri < -127) ? -127 : ri);\n'
        '  return (uint32_t)ri & 255u;\n'
        '}'
    ),
    full_src,
    flags=re.DOTALL,
)
if rcnt < 1:
    sys.stderr.write(f"qwen4-cuda-build.sh: coax_p_q4_round_s8_u32 patch matched {rcnt}\n")
    sys.exit(1)

full_src = re.sub(
    r'(\bcoax_k_q4_moe_scan\b.*?l_e_tag\s*=\s*\(\(uint32_t\)\(l_thread\)\s*<<\s*)(?:UINT32_C\()?20(?:\)|u)?',
    r'\g<1>23u',
    full_src,
    flags=re.DOTALL,
)
full_src = full_src.replace('    asm volatile("fence.acq_rel.gpu;" ::: "memory");\n', '')
full_src = full_src.replace(
    '      } while (((old_arrive ^ cur_arrive) & 0x80000000u) == 0u);',
    '        if (((old_arrive ^ cur_arrive) & 0x80000000u) != 0u) break;\n        __nanosleep(8);\n      } while (1);',
)

with open(dst_path, "w", encoding="utf-8") as f:
    f.write(full_src)
PY

  local supported_arch=""
  local supported_code=""
  supported_arch="$("$nvcc_bin" --list-gpu-arch 2>/dev/null || true)"
  supported_code="$("$nvcc_bin" --list-gpu-code 2>/dev/null || true)"
  local req_cubin="${CUBIN_ARCHES:-75 80 86 89 90 100 103 120}"
  local req_ptx="${PTX_ARCHES-75}"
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
  if [ "${req_ptx:-}" != "none" ] && [ "${#ptx_arches[@]}" -eq 0 ] && [ "${#cubin_arches[@]}" -gt 0 ]; then
    ptx_arches=("${cubin_arches[0]}")
  fi
  rm -f "$probe_cu" "$out/obj/q4-arch-probe.ptx" "$out/obj/q4-arch-probe.cubin"
  if [ "${#cubin_arches[@]}" -eq 0 ] && [ "${#ptx_arches[@]}" -eq 0 ]; then
    echo "qwen4-cuda-build.sh: nvcc ($nvcc_bin) supports none of requested arches ($req_cubin / $req_ptx)" >&2
    exit 1
  fi

  local cubin_extra=(--split-compile 0)
  if [ -n "${NVCC_FLAGS:-}" ]; then
    # shellcheck disable=SC2206
    cubin_extra=(${NVCC_FLAGS})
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
    elif [ "$sm" = "100" ] || [ "$sm" = "103" ] || [ "$sm" = "120" ]; then
      local probe_a="$out/obj/q4-probe-${sm}a.cu"
      printf '__global__ void oa_p%s(void) {}\n' "$sm" > "$probe_a"
      if "$nvcc_bin" "${nvcc_common[@]}" -cubin -arch="sm_${sm}a" "$probe_a" -o "$out/obj/q4-probe-${sm}a.cubin" >/dev/null 2>&1; then
        arch_flag="sm_${sm}a"
      fi
      rm -f "$probe_a" "$out/obj/q4-probe-${sm}a.cubin"
    fi
    local sm_extra=("${cubin_extra[@]}")
    if { [ "$sm" = "100" ] || [ "$sm" = "103" ] || [ "$sm" = "120" ]; } && [ -z "${NVCC_FLAGS:-}" ]; then
      sm_extra=()
    fi
    "$nvcc_bin" "${nvcc_common[@]}" "${sm_extra[@]}" -Xptxas -v -cubin -arch="${arch_flag}" "$nvcc_src" -o "$cubin_file" > "$out/obj/ptxas-sm${sm}.log" 2>&1 &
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
  python3 - "$repo/psionic/lib/kernel-spill-policy.coax" "$out/obj"/ptxas-sm*.log << 'PY'
import os, re, sys
policy_path = sys.argv[1]
waivers = {m.group(1): int(m.group(2)) for m in re.finditer(r'allow_spill\("([^"]+)",\s*(\d+),\s*"([^"]+)"\)', open(policy_path, "r", encoding="utf-8").read()) if m.group(3).strip()}
strict_gate = os.environ.get("PSIONIC_STRICT_SPILL_GATE", "") in ("1", "true", "yes", "on") or os.environ.get("PSIONIC_ASSERT_ZERO_SPILL", "") in ("1", "true", "yes", "on")
for lp in sys.argv[2:]:
    if not os.path.isfile(lp): continue
    txt = open(lp, "r", encoding="utf-8", errors="replace").read()
    cur_fn, regs, st, ss, sl = None, 0, 0, 0, 0
    bad = []
    def flush():
        if cur_fn is None: return
        eff = max(ss, sl, st) if strict_gate else max(ss, sl)
        if eff > 0 and eff > waivers.get(cur_fn, 0):
            bad.append(f"(kernel={cur_fn}, regs={regs}, spill_stores={ss}, spill_loads={sl}, stack_frame={st})")
    for ln in txt.splitlines():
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
        raise SystemExit(f"zero-spill gate failed in {lp}: " + "; ".join(bad))
PY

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

python3 - "$out/qwen4-kernels-cuda.cu" "$out/q4c1-kernels-cuda.cu" << 'PY'
import re, sys
src = open(sys.argv[1], "r", encoding="utf-8").read()
first_g = src.find('extern "C"')
prefix = src[:first_g] if first_g >= 0 else src
tail = src[first_g:] if first_g >= 0 else ""
parts = re.split(r'(?=extern "C")', tail)
kept = [p for p in parts if "q4_q4c1_moe_" in p]
open(sys.argv[2], "w", encoding="utf-8").write(prefix + "".join(kept))
PY

if [ "$ptx_bundle" = "q4c1" ]; then
  build_ptx_bundle "$out/q4c1-kernels-cuda.cu" "$out/q4c1-kernels-cuda.ptxb"
  echo "built $out/q4c1-kernels-cuda.ptxb and $out/q4c1-kernels-cuda.cu"
  exit 0
fi

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/obj/qwen4-coax-bundle.c" && -s "$out/obj/qwen4-coax-bundle.h" && -s "$out/obj/batch-coax.c" && -s "$out/obj/batch-coax.h" && -s "$out/obj/serve-boundary.c" && -s "$out/obj/serve-boundary.h" ]] || {
    echo "qwen4-cuda-build.sh: COAX=skip requires pre-emitted $out/obj/{qwen4-coax-bundle,batch-coax,serve-boundary}.{c,h}" >&2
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
#load "$repo/psionic/lib/qwen4/constrained-decode.coax";
#load "$repo/psionic/lib/qwen4/decoder-harness.coax";
#load "$repo/psionic/lib/qwen4/dflash.coax";
#load "$repo/psionic/lib/qwen4/vision.coax";
#load "$repo/psionic/lib/qwen4/hw-policy.coax";
#load "$repo/psionic/lib/qwen4/memory-budget.coax";
#load "$repo/psionic/lib/qwen4/qualify.coax";
#load "$repo/psionic/lib/gguf-inspect.coax";
#load "$repo/psionic/lib/http-guard.coax";
#load "$repo/psionic/lib/cache-security.coax";
#load "$repo/psionic/lib/kernel-spill-policy.coax";
#load "$repo/psionic/lib/l3-cache.coax";
#load "$repo/psionic/lib/model-defaults.coax";
#load "$repo/psionic/lib/vision-cache.coax";
#load "$repo/psionic/lib/oaci-kem.coax";
#load "$repo/psionic/lib/oaci-sign.coax";
#load "$repo/psionic/lib/device/pq-top128-commit.coax";
#load "$repo/psionic/lib/mesh/hybrid-split-moa.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/qwen4/safetensors-bridge.coax";
#load "$repo/psionic/lib/qwen4/moe.coax";
#load "$repo/psionic/lib/qwen4/carve-algebra.coax";
#load "$repo/psionic/lib/qwen4/gdn-wy-cuda.coax";
#load "$repo/psionic/lib/responses/store-policy.coax";
#load "$repo/psionic/lib/roofline-ceiling.coax";
#load "$repo/psionic/lib/qwen4/dvocab-policy.coax";
#load "$repo/psionic/lib/qwen4/spec-k2d.coax";
#load "$repo/psionic/lib/qwen4/prefill-profile.coax";
EOF

  psionic_coax_emit "$out/qwen4-coax-bundle.notes.jsonl" "$coax" c "$bundle_src" "${coax_pkg[@]}" --release --library --header "$out/obj/qwen4-coax-bundle.h" > "$out/obj/qwen4-coax-bundle.c"
  psionic_coax_emit "$out/batch-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c"
  q4_exe=""
  if [ "$target" = windows ]; then q4_exe=".exe"; fi
  psionic_coax_sandbox "$out" "psionic-qwen4-serve$q4_exe" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/qwen4/gguf-admit.coax" \
    "$repo/psionic/lib/qwen4/qualify.coax" \
    "$repo/psionic/lib/qwen4/chat-encode.coax" \
    "$repo/psionic/lib/qwen4/tool-parse.coax" \
    "$repo/psionic/lib/qwen4/constrained-decode.coax" \
    "$repo/psionic/lib/http-guard.coax" \
    "$repo/psionic/lib/cache-security.coax" \
    "$repo/psionic/lib/kernel-spill-policy.coax" \
    "$repo/psionic/lib/oaci.coax" \
    "$repo/psionic/lib/tensor-manifest-pq.coax" \
    "$repo/psionic/lib/roofline-ceiling.coax" \
    "$repo/psionic/lib/qwen4/dvocab-policy.coax" \
    "$repo/psionic/lib/qwen4/spec-k2d.coax" \
    "$repo/psionic/lib/qwen4/prefill-profile.coax" \
    "$repo/psionic/lib/batch-coax.coax"
  psionic_copy_trust_receipt "$out/psionic-qwen4-serve$q4_exe.trust.json" \
    "$out/psionic-qwen4-cli$q4_exe.trust.json" \
    "$out/psionic-qwen4-carve$q4_exe.trust.json" \
    "$out/psionic-dflash2-bench$q4_exe.trust.json"
  if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
    echo "emitted $out/qwen4-kernels-cuda.cu and $out/obj/{qwen4-coax-bundle,batch-coax}.{c,h}"
    exit 0
  fi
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
  if [[ "$(uname -s)" == "Linux" ]]; then
    libs+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
fi

"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/qwen4-coax-bundle.c" -o "$out/obj/qwen4-coax-bundle.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o"

core_objs=("$out/obj/cuda-host.o" "$out/obj/cuda-cc-worker.o" "$out/obj/cuda-breakable-graph.o" "$out/obj/batch-coax.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-sgmv-lora.o" "$out/obj/psionic-http-serve.o" "$out/obj/parent-watch.o" "$out/obj/qwen4-gguf.o" "$out/obj/qwen4-tokenizer.o" "$out/obj/qwen4-vision.o" "$out/obj/qwen4-coax-bundle.o" "$out/obj/l3-cache.o" "$out/obj/qwen4-cuda.o")
if [[ "$target" != "windows" && "$(uname -s)" == "Linux" ]]; then
  "$cc" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
  core_objs+=("$out/obj/linux-glibc-compat.o")
fi
for unit in cuda-host cuda-cc-worker cuda-breakable-graph batch-scheduler psionic-prefix-pool psionic-sgmv-lora psionic-http-serve parent-watch qwen4-gguf qwen4-tokenizer qwen4-vision l3-cache qwen4-cuda; do
  unit_extra=()
  if [ "$unit" = "qwen4-gguf" ]; then
    unit_extra=(-O3)
    if [ "$target" != windows ] && [ "$(uname -m)" = "x86_64" ]; then
      unit_extra+=(-mavx2 -mfma)
    fi
  fi
  "$cc" "${cflags[@]}" ${unit_extra[@]+"${unit_extra[@]}"} -c "$here/$unit.c" -o "$out/obj/$unit.o"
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
  q4_sb_flags=()
  if [ "$target" != windows ]; then
    q4_sb_flags=(-I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-qwen4-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1)
  fi
  "$cc" "${cflags[@]}" ${q4_sb_flags[@]+"${q4_sb_flags[@]}"} -c "$here/qwen4-serve.c" -o "$out/obj/qwen4-serve.o"
  "$cc" "${core_objs[@]}" "$out/obj/serve-boundary.o" "$out/obj/qwen4-serve.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-qwen4-serve$exe"
  built_bins+=("$out/psionic-qwen4-serve$exe")
fi

if [[ -f "$here/qwen4-cli.c" ]]; then
  "$cc" "${cflags[@]}" -c "$here/qwen4-cli.c" -o "$out/obj/qwen4-cli.o"
  "$cc" "${core_objs[@]}" "$out/obj/qwen4-cli.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-qwen4-cli$exe"
  built_bins+=("$out/psionic-qwen4-cli$exe")
fi

if [[ -f "$here/qwen4-carve.c" ]]; then
  carve_extra=(-O3 -ffp-contract=fast)
  if [ "$target" != windows ] && [ "$(uname -m)" = "x86_64" ]; then
    carve_extra+=(-mavx2 -mfma)
  fi
  "$cc" "${cflags[@]}" "${carve_extra[@]}" -c "$here/qwen4-carve.c" -o "$out/obj/qwen4-carve.o"
  "$cc" "${core_objs[@]}" "$out/obj/qwen4-carve.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-qwen4-carve$exe"
  built_bins+=("$out/psionic-qwen4-carve$exe")
fi

if [[ -f "$here/dflash2-bench.c" && -f "$here/psionic-dflash2.c" ]]; then
  "$cc" "${cflags[@]}" -c "$here/dflash2-bench.c" -o "$out/obj/dflash2-bench.o"
  "$cc" "${core_objs[@]}" "$out/obj/dflash2-bench.o" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-dflash2-bench$exe"
  built_bins+=("$out/psionic-dflash2-bench$exe")
fi

if [ "$ptx_bundle" = "auto" ]; then
  if find_nvcc_bin >/dev/null 2>&1; then
    build_ptx_bundle "$out/qwen4-kernels-cuda.cu" "$out/qwen4-kernels-cuda.ptxb"
    built_bins+=("$out/qwen4-kernels-cuda.ptxb")
  fi
elif [ "$ptx_bundle" = "q4c1-companion" ]; then
  build_ptx_bundle "$out/q4c1-kernels-cuda.cu" "$out/q4c1-kernels-cuda.ptxb"
  built_bins+=("$out/q4c1-kernels-cuda.ptxb")
elif [ "$ptx_bundle" != "0" ]; then
  build_ptx_bundle "$out/qwen4-kernels-cuda.cu" "$out/qwen4-kernels-cuda.ptxb"
  built_bins+=("$out/qwen4-kernels-cuda.ptxb")
else
  rm -f "$out/qwen4-kernels-cuda.ptxb"
fi
built_bins+=("$out/qwen4-kernels-cuda.cu")
echo "built ${built_bins[*]}"
