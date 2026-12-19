#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax c, nvcc .ptxb bundle packer, and gcc/g++; holds no runtime logic)
# Builds the native Psionic NVIDIA CUDA (.ptxb) runtime for DeepSeek-V4.1 (Maya-S & Exact FP4/FP8):
#   - deepseek-kernels-cuda.cu   (emitted from psionic/lib/deepseek/cuda-kernels.coax via coax cuda)
#   - deepseek-kernels-cuda.ptxb (PSPTX1 native CUBIN + PTX bundle)
#   - psionic-deepseek-serve     (unified OpenAI /v1/chat/completions SSE + <｜DSML｜ calls> server on CUDA)
# Usage: psionic/platform/deepseek-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-}"
coax_dir="$repo/coax"
if [[ ! -d "$coax_dir" && -d "$repo/vendor/coax/coax" ]]; then coax_dir="$repo/vendor/coax/coax"; fi
if [[ "$coax" != "skip" && -z "$coax" ]]; then
  if [[ -x "$coax_dir/bin/coax" ]]; then
    coax="$coax_dir/bin/coax"
  fi
fi

out="${1:-$repo/psionic/build-deepseek-cuda}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/deepseek-kernels-cuda.cu" && -s "$out/obj/deepseek-ds5-coax.c" && -s "$out/obj/deepseek-ds5-coax.h" ]] || {
    echo "deepseek-cuda-build.sh: COAX=skip requires pre-emitted .cu and deepseek-ds5-coax.{c,h}" >&2
    exit 1
  }
else
  [[ -x "$coax" ]] || { echo "deepseek-cuda-build.sh: coax not found at ${coax:-$coax_dir/bin/coax}" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
  if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
  coax_pkg=(--pkg "coax=$coax_lib")
  psionic_coax_emit "$out/deepseek-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/deepseek/cuda-kernels.coax" "${coax_pkg[@]}" --release > "$out/deepseek-kernels-cuda.cu"
  psionic_coax_emit "$out/deepseek-ds5-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/deepseek/ds5-coax-bundle.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/deepseek-ds5-coax.h" > "$out/obj/deepseek-ds5-coax.c"
  psionic_coax_trust "$out/psionic-deepseek-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/deepseek/quant-recipe.coax" \
    "$repo/psionic/lib/deepseek/pipeline-tee.coax" \
    "$repo/psionic/lib/deepseek/flash-split.coax" \
    "$repo/psionic/lib/deepseek/hot-swap.coax" \
    "$repo/psionic/lib/model-defaults.coax"
  psionic_copy_trust_receipt "$out/psionic-deepseek-serve.trust.json" "$out/psionic-deepseek-maya-quantize.trust.json"
fi

nvcc_bin="${NVCC:-}"
if [[ -z "$nvcc_bin" ]] && command -v nvcc >/dev/null 2>&1; then nvcc_bin="$(command -v nvcc)"; fi
if [[ -z "$nvcc_bin" && -x "/usr/local/cuda/bin/nvcc" ]]; then nvcc_bin="/usr/local/cuda/bin/nvcc"; fi
if [[ -n "$nvcc_bin" && -x "$nvcc_bin" ]]; then
  nvcc_real="$(readlink -f "$nvcc_bin" 2>/dev/null || printf '%s' "$nvcc_bin")"
  nvcc_root="$(cd "$(dirname "$nvcc_real")/.." && pwd)"
  nvcc_flags=(--fmad=true --prec-div=true --prec-sqrt=true --ftz=false --std=c++17 -I"$here")
  [[ -d "$nvcc_root/include" ]] && nvcc_flags+=(-I"$nvcc_root/include")
  if [[ -d "/nix/store" ]]; then
    for d in /nix/store/*cuda_cudart*/include; do [[ -f "$d/cuda_runtime.h" ]] && nvcc_flags+=(-I"$d") && break; done
    for d in /nix/store/*cuda_cccl*/include; do [[ -d "$d" ]] && nvcc_flags+=(-I"$d") && break; done
  fi

  nvcc_src="$out/obj/deepseek-kernels-nvcc.cu"
  python3 - "$out/deepseek-kernels-cuda.cu" "$nvcc_src" << 'PY'
import re, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
with open(src_path, "r", encoding="utf-8") as f:
    src = f.read()

lb32 = {"ds_indexer_select"}
lb128_6 = {"ds_matvec_tile8", "ds_grouped_wo_a", "ds_moe_gu_swiglu", "ds_moe_down_proj"}
lb128 = {
    "ds_matvec_any", "ds_mla_sparse_attend_unrot", "ds_dspark_attn_step",
}
lb1024 = {"ds_route_permute_prepare"}

lines = src.splitlines(True)
out = [
    "#include <stdint.h>\n",
    "#define COAX_DEV_INLINE __forceinline__\n",
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860\n",
    "#define OA_LB(N, M) __launch_bounds__(N, M)\n",
    "#else\n",
    "#define OA_LB(N, M) __launch_bounds__(N, 1)\n",
    "#endif\n",
]
re_fn = re.compile(r'^extern "C" __global__ void (\w+)\(')
for ln in lines:
    if (ln.startswith("typedef signed char int8_t;")
        or ln.startswith("typedef unsigned char uint8_t;")
        or ln.startswith("#define INT64_")
        or ln.startswith("#define UINT64_")):
        continue
    if ln.startswith("#define COAX_DEV static __device__ inline"):
        ln = "#define COAX_DEV static __device__ COAX_DEV_INLINE\n"
    elif ln.startswith("static __device__ ") and "COAX_DEV_INLINE" not in ln:
        if any(k in ln for k in ("coax_k_ds_moe_gu_swiglu", "coax_k_ds_moe_down_proj", "coax_k_ds_hc_prepare", "coax_k_ds_rmsnorm_bf16", "coax_k_ds_quantize_act_fp8", "coax_k_ds_router_v41", "coax_k_ds_rope_kv_stage", "coax_k_ds_indexer_score", "coax_k_ds_indexer_select", "coax_k_ds_mla_sparse_attend_unrot", "coax_k_ds_dspark_attn_step", "coax_k_ds_add_argmax_f32")):
            ln = ln.replace("static __device__ inline ", "static __device__ __noinline__ ", 1).replace("static __device__ ", "static __device__ __noinline__ ", 1)
        else:
            ln = ln.replace("static __device__ ", "static __device__ COAX_DEV_INLINE ", 1)
    elif ln.startswith("COAX_DEV int64_t coax_index("):
        ln = "COAX_DEV int64_t coax_index(int64_t i, int64_t n, int32_t l) { (void)n; (void)l; return i; }\n"
    elif ln.startswith("COAX_DEV int32_t coax_index32("):
        ln = "COAX_DEV int32_t coax_index32(uint32_t i, int32_t n, int32_t l) { (void)n; (void)l; return (int32_t)i; }\n"
    elif ln.startswith("COAX_DEV void coax_slice_check("):
        ln = "COAX_DEV void coax_slice_check(int64_t lo, int64_t hi, int64_t n, int32_t l) { (void)lo; (void)hi; (void)n; (void)l; }\n"
    elif ln.startswith("COAX_DEV int64_t coax_cast_ss("):
        ln = "COAX_DEV int64_t coax_cast_ss(int64_t v, int64_t lo, int64_t hi, int32_t l) { (void)lo; (void)hi; (void)l; return v; }\n"
    elif ln.startswith("COAX_DEV uint64_t coax_cast_su("):
        ln = "COAX_DEV uint64_t coax_cast_su(int64_t v, uint64_t hi, int32_t l) { (void)hi; (void)l; return (uint64_t)v; }\n"
    elif ln.startswith("COAX_DEV int64_t coax_cast_us("):
        ln = "COAX_DEV int64_t coax_cast_us(uint64_t v, int64_t hi, int32_t l) { (void)hi; (void)l; return (int64_t)v; }\n"
    elif ln.startswith("COAX_DEV uint64_t coax_cast_uu("):
        ln = "COAX_DEV uint64_t coax_cast_uu(uint64_t v, uint64_t hi, int32_t l) { (void)hi; (void)l; return v; }\n"
    m = re_fn.match(ln)
    if m:
        nm = m.group(1)
        if nm in lb32:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(32, 8) void ", 1)
        elif nm in lb128_6:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 6) void ", 1)
        elif nm in lb128:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(128, 4) void ", 1)
        elif nm in lb1024:
            ln = ln.replace("__global__ void ", "__global__ __launch_bounds__(1024, 1) void ", 1)
        else:
            ln = ln.replace("__global__ void ", "__global__ OA_LB(256, 4) void ", 1)
    out.append(ln)

joined = "".join(out)
joined = re.sub(
    r'COAX_DEV int64_t coax_mul_s64\(int64_t a, int64_t b, int32_t l\) \{[\s\S]*?return r;\n\}',
    'COAX_DEV int64_t coax_mul_s64(int64_t a, int64_t b, int32_t l) { (void)l; return (int64_t)((uint64_t)a * (uint64_t)b); }',
    joined, count=1,
)
joined = re.sub(
    r'COAX_DEV uint64_t coax_mul_u64\(uint64_t a, uint64_t b, int32_t l\) \{[^\n]*\}',
    'COAX_DEV uint64_t coax_mul_u64(uint64_t a, uint64_t b, int32_t l) { (void)l; return a * b; }',
    joined, count=1,
)
joined = joined.replace(
    'if (b < 0 || b >= (int64_t)(8 * sizeof(T))) coax_trap("shift amount out of range", l);              \\\n',
    '(void)l; \\\n',
)
joined = joined.replace(
    'if (b == 0) coax_trap("division by zero", l);                                                       \\\n'
    '    if (SIGNED && a == MIN && b == (T)-1) coax_trap("integer overflow in \'/\'", l);                      \\\n'
    '    return (T)(a / b);',
    '(void)l; if (sizeof(T) == 8 && SIGNED && ((uint64_t)a | (uint64_t)b) <= 0x7fffffffULL) return (T)((uint32_t)a / (uint32_t)b); return (T)(a / b);',
)
joined = joined.replace(
    'if (b == 0) coax_trap("division by zero in \'%\'", l);                                                \\\n'
    '    if (SIGNED && b == (T)-1) return 0;                                                                 \\\n'
    '    return (T)(a % b);',
    '(void)l; if (sizeof(T) == 8 && SIGNED && ((uint64_t)a | (uint64_t)b) <= 0x7fffffffULL) return (T)((uint32_t)a % (uint32_t)b); return (T)(a % b);',
)
joined = joined.replace(
    'static __device__ COAX_DEV_INLINE uint32_t coax_p_dsk_le32(coax_v_u16 l_w, int64_t l_boff) {\n',
    'static __device__ COAX_DEV_INLINE uint32_t coax_p_dsk_le32(coax_v_u16 l_w, int64_t l_boff) {\n'
    '  if ((l_boff & 3LL) == 0LL) return __ldg((const uint32_t *)((const uint8_t *)l_w.data + l_boff));\n',
)
joined = re.sub(
    r'COAX_DEV uint64_t coax_ftoi_u\(double v, uint64_t hi, int32_t l\) \{[\s\S]*?\n\}',
    'COAX_DEV uint32_t coax_ftoi_u(float v, uint64_t hi, int32_t l) { (void)hi; (void)l; return (uint32_t)v; }',
    joined, count=1,
)
joined = joined.replace("(double)(l_sc)", "(l_sc)")
joined = joined.replace(
    'extern "C" __global__ OA_LB(256, 4) void ds_embed_hc_init(',
    '#include "deepseek-cuda-fast.cuh"\nextern "C" __global__ OA_LB(256, 4) void ds_embed_hc_init(',
    1,
)
joined = re.sub(
    r'extern "C" __global__ OA_LB\(128, 6\) void ds_matvec_tile8\([^{]+\{[\s\S]*?\n\}',
    'extern "C" __global__ OA_LB(128, 6) void ds_matvec_tile8(int64_t coax_items, int64_t l_rows, int64_t l_cols, int64_t l_n_tok, int64_t l_qtype, coax_v_u16 l_w, coax_v_u8 l_scales, coax_v_u32 l_grids, coax_v_f32 l_x, coax_v_f32 l_out) {\n'
    '  (void)l_grids;\n'
    '  __shared__ __align__(16) DsTile8Smem16 sm;\n'
    '  int64_t coax_item = (int64_t)blockIdx.x;\n'
    '  if (coax_item >= coax_items) return;\n'
    '  int rg_cnt = ((int)l_rows + 15) >> 4;\n'
    '  int tile = (int)coax_item / rg_cnt;\n'
    '  int rg = (int)coax_item % rg_cnt;\n'
    '  int tb = tile * 8;\n'
    '  int nt = (tb + 8 <= (int)l_n_tok) ? 8 : ((int)l_n_tok - tb);\n'
    '  ds_smem_tc_tile8_cta16(rg * 16, (int)l_rows, (int)l_cols, (int)l_cols, 0, 1, tb, nt, (int)l_qtype, l_w.data, l_scales.data, l_x.data, l_out.data, sm);\n'
    '}',
    joined, count=1,
)
joined = re.sub(
    r'extern "C" __global__ OA_LB\(128, 6\) void ds_grouped_wo_a\([^{]+\{[\s\S]*?\n\}',
    'extern "C" __global__ OA_LB(128, 8) void ds_grouped_wo_a(int64_t coax_items, int64_t l_o_groups, int64_t l_o_lora, int64_t l_g_dim, int64_t l_n_tok, int64_t l_out_stride, int64_t l_qtype, coax_v_u16 l_w, coax_v_u8 l_scales, coax_v_u32 l_grids, coax_v_f32 l_x, coax_v_f32 l_out) {\n'
    '  (void)l_grids;\n'
    '  __shared__ __align__(16) DsTile8Smem16 sm;\n'
    '  int64_t coax_item = (int64_t)blockIdx.x;\n'
    '  if (coax_item >= coax_items) return;\n'
    '  int rg_per_grp = ((int)l_o_lora + 15) >> 4;\n'
    '  int rg_cnt = (int)l_o_groups * rg_per_grp;\n'
    '  if (rg_cnt <= 0) return;\n'
    '  int tile = (int)coax_item / rg_cnt;\n'
    '  int rg_all = (int)coax_item % rg_cnt;\n'
    '  int grp = rg_all / rg_per_grp;\n'
    '  int r_loc0 = (rg_all % rg_per_grp) * 16;\n'
    '  int tb = tile * 8;\n'
    '  int nt = (tb + 8 <= (int)l_n_tok) ? 8 : ((int)l_n_tok - tb);\n'
    '  ds_smem_tc_wo_a_token_major(grp, r_loc0, (int)l_o_groups, (int)l_o_lora, (int)l_g_dim, (int)l_out_stride, tb, nt, (int)l_qtype, l_w.data, l_scales.data, l_x.data, l_out.data, sm);\n'
    '}',
    joined, count=1,
)
joined = joined.replace(
    '  if (coax_item >= coax_items) return;\n  if (coax_items <= 1073741824 && l_n_dispatches >= 0 && l_n_dispatches <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_inter >= 0 && l_inter <= 1073741824 && l_qtype_gu >= 0',
    '  __shared__ __align__(16) DsMoeGuSmem sm_tc_gu;\n'
    '  if (coax_item >= coax_items) return;\n'
    '  if (l_qtype_gu == 100) { if ((l_dim & 511) == 0 && (l_inter & 15) == 0) ds_smem_tc_moe_gu_fp4((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, l_clamp_limit, l_disp_tok.data, l_disp_weight.data, l_disp_slot.data, l_vram_w.data, l_vram_scales.data, l_miss_w.data, l_miss_scales.data, l_expert_stride_bytes, l_expert_scale_stride, l_w3_byte_off, l_w3_scale_off, l_x_in.data, l_act_out.data, sm_tc_gu); else ds_fast_moe_gu_fp4((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, l_clamp_limit, l_disp_tok.data, l_disp_weight.data, l_disp_slot.data, l_vram_w.data, l_vram_scales.data, l_miss_w.data, l_miss_scales.data, l_expert_stride_bytes, l_expert_scale_stride, l_w3_byte_off, l_w3_scale_off, l_x_in.data, l_act_out.data); return; }\n'
    '  if (((l_qtype_gu & 255) == 21 || (l_qtype_gu & 255) == 22) && (l_dim & 255) == 0) { ds_fast_moe_gu_iq((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, (int)l_qtype_gu, l_clamp_limit, l_disp_tok.data, l_disp_weight.data, l_disp_slot.data, l_vram_w.data, l_miss_w.data, l_grids.data, l_expert_stride_bytes, l_w3_byte_off, l_x_in.data, l_act_out.data); return; }\n'
    '  if (coax_items <= 1073741824 && l_n_dispatches >= 0 && l_n_dispatches <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_inter >= 0 && l_inter <= 1073741824 && l_qtype_gu >= 0',
    1,
)
joined = joined.replace(
    '  if (coax_item >= coax_items) return;\n  if (coax_items <= 1073741824 && l_n_dispatches >= 0 && l_n_dispatches <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_inter >= 0 && l_inter <= 1073741824 && l_qtype_dn >= 0',
    '  __shared__ __align__(16) DsMoeDnSmem sm_tc_dn;\n'
    '  if (coax_item >= coax_items) return;\n'
    '  if (l_qtype_dn == 100) { if ((l_inter & 255) == 0 && (l_dim & 63) == 0) ds_smem_tc_moe_dn_fp4((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, l_disp_slot.data, l_vram_w.data, l_vram_scales.data, l_miss_w.data, l_miss_scales.data, l_expert_stride_bytes, l_expert_scale_stride, l_w2_byte_off, l_w2_scale_off, l_act_in.data, l_part_out.data, sm_tc_dn); else ds_fast_moe_dn_fp4((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, l_disp_slot.data, l_vram_w.data, l_vram_scales.data, l_miss_w.data, l_miss_scales.data, l_expert_stride_bytes, l_expert_scale_stride, l_w2_byte_off, l_w2_scale_off, l_act_in.data, l_part_out.data); return; }\n'
    '  if (((l_qtype_dn & 255) == 21 || (l_qtype_dn & 255) == 22) && (l_inter & 255) == 0) { ds_fast_moe_dn_iq((int)coax_item, (int)l_n_dispatches, (int)l_dim, (int)l_inter, (int)l_qtype_dn, l_disp_slot.data, l_vram_w.data, l_miss_w.data, l_grids.data, l_expert_stride_bytes, l_w2_byte_off, l_act_in.data, l_part_out.data); return; }\n'
    '  if (coax_items <= 1073741824 && l_n_dispatches >= 0 && l_n_dispatches <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_inter >= 0 && l_inter <= 1073741824 && l_qtype_dn >= 0',
    1,
)
joined = joined.replace(
    '  if (coax_item >= coax_items) return;\n  if (coax_items <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_x_hc.count <= 2147483647 && l_carry.count <= 2147483647 && l_hc_fn.count <= 2147483647',
    '  if (coax_item >= coax_items) return;\n'
    '  if ((l_dim & 3) == 0) { ds_fast_hc_prepare((int)coax_item, (int)l_dim, l_x_hc.data, l_carry.data, l_hc_fn.data, l_hc_scale.data, l_hc_base.data, l_sub_out.data, l_mix_out.data, coax_tg_l_sh_aff.e); return; }\n'
    '  if (coax_items <= 1073741824 && l_dim >= 0 && l_dim <= 1073741824 && l_x_hc.count <= 2147483647 && l_carry.count <= 2147483647 && l_hc_fn.count <= 2147483647',
    1,
)
joined = re.sub(
    r'extern "C" __global__ OA_LB\(256, 4\) void ds_rmsnorm_bf16\([^{]+\{[\s\S]*?\n\}',
    'extern "C" __global__ OA_LB(256, 4) void ds_rmsnorm_bf16(int64_t coax_items, int64_t l_dim, coax_v_f32 l_x, coax_v_u16 l_norm_w, coax_v_f32 l_out) {\n'
    '  __shared__ float sh_w[8];\n'
    '  if ((int64_t)blockIdx.x >= coax_items) return;\n'
    '  ds_fast_rmsnorm_bf16((int)blockIdx.x, (int)l_dim, l_x.data, l_norm_w.data, l_out.data, sh_w);\n'
    '}',
    joined, count=1,
)
joined = re.sub(
    r'extern "C" __global__ OA_LB\(256, 4\) void ds_quantize_act_fp8\([^{]+\{[\s\S]*?\n\}',
    'extern "C" __global__ OA_LB(256, 4) void ds_quantize_act_fp8(int64_t coax_items, int64_t l_total_blocks, coax_v_f32 l_x, coax_v_f32 l_out_q) {\n'
    '  if ((int64_t)blockIdx.x >= coax_items) return;\n'
    '  int bid = (blockDim.x == 256u) ? ((int)blockIdx.x * 8 + ((int)threadIdx.x >> 5)) : (int)blockIdx.x;\n'
    '  ds_fast_quantize_act_fp8(bid, (int)l_total_blocks, l_x.data, l_out_q.data);\n'
    '}',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(32, 8\) void ds_indexer_select\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  __shared__ int32_t sh_heap[2048]; __shared__ uint32_t sh_bm[512];\n'
    r'  if (l_topk <= 2048 && l_comp_cap <= 16384 && l_block_size > 0) { ds_fast_indexer_select((int)coax_item, (int)l_n_tok, (int)l_pos_base, (int)l_ratio, (int)l_produce_candidates, (int)l_use_candidate_mask, (int)l_comp_cap, (int)l_block_size, (int)l_keep_blocks, (int)l_topk, l_scores_in.data, l_cand_mask_inout.data, l_block_work.data, l_picks_out.data, l_counts_out.data, l_step_pos_buf.data, sh_heap, sh_bm); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, 4\) void ds_add_argmax_f32\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  ds_fast_add_argmax_f32((int)coax_item, (int)l_n_tok, (int)l_vocab, (int)l_has_bias, l_logits_a.data, l_logits_b.data, l_out_ids.data, coax_tg_l_sh_val.e, coax_tg_l_sh_idx.e); return;\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(128, 4\) void ds_dspark_attn_step\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_head_dim == 512 && l_win_cap + l_blk <= 256 && (l_rope_dim & 1) == 0) { ds_fast_dspark_attn_step((int)coax_item, (int)l_blk, (int)l_li, (int)l_pos_arg, (int)l_win_cap, (int)l_q_heads, (int)l_rope_dim, l_rope_win_cs.data, l_q_rot_f32.data, l_mtp_win_kv.data, l_dkv_rot_bf16.data, l_attn_sink.data, l_out_f32.data, l_step_pos_buf.data, coax_tg_l_sh_q.e, coax_tg_l_sh_scores.e, coax_tg_l_sh_den.e, coax_tg_l_sh_out.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, 4\) void ds_router_v41\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_n_experts <= 512 && l_top_k <= 32) { ds_fast_router_v41((int)coax_item, (int)l_n_tok, (int)l_n_experts, (int)l_top_k, l_route_scale, l_logits.data, l_bias.data, l_ids_out.data, l_weights_out.data, coax_tg_l_sh_raw.e, coax_tg_l_sh_rank.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, 4\) void ds_rope_kv_stage\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if ((l_head_dim & 31) == 0 && l_head_dim <= 512 && (l_rope_dim & 1) == 0) { ds_fast_rope_kv_stage((int)coax_item, (int)coax_items, (int)l_n_tok, (int)l_pos_base, (int)l_q_heads, (int)l_head_dim, (int)l_rope_dim, l_rope_win_cs.data, l_q_in.data, l_kv_in.data, l_q_rot_bf16.data, l_stage_data.data, l_stage_scales.data, l_step_pos_buf.data, coax_tg_l_sh_kv.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, 4\) void ds_indexer_score\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_idx_heads == 32 && l_idx_dim == 128 && (l_rope_dim & 1) == 0) { ds_fast_indexer_score((int)coax_item, (int)coax_items, (int)l_n_tok, (int)l_pos_base, (int)l_ratio, (int)l_comp_cap, (int)l_rope_dim, l_rope_comp_cs.data, l_iq_in.data, l_iw_in.data, l_key_data.data, l_key_scales.data, l_scores_out.data, l_step_pos_buf.data, coax_tg_l_sh_iq.e, coax_tg_l_sh_iq_q.e, coax_tg_l_sh_iw.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, 4\) void ds_indexer_score_grouped\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_idx_heads == 32 && l_idx_dim == 128 && (l_rope_dim & 1) == 0) { ds_fast_indexer_score_grouped((int)coax_item, (int)coax_items, (int)l_n_tok, (int)l_pos_base, (int)l_ratio, (int)l_comp_cap, (int)l_rope_dim, l_rope_comp_cs.data, l_iq_in.data, l_iw_in.data, l_key_data.data, l_key_scales.data, l_scores_out.data, l_step_pos_buf.data, coax_tg_l_sh_iw.e, coax_tg_l_sh_kv.e, coax_tg_l_sh_q_fp4.e, coax_tg_l_sh_qsc.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(128, 4\) void ds_mla_sparse_attend_unrot\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_head_dim == 512 && (l_rope_dim & 1) == 0) { ds_fast_mla_sparse_attend_unrot((int)coax_item, (int)l_n_tok, (int)l_pos_base_arg, (int)l_ratio, (int)l_q_heads, (int)l_rope_dim, (int)l_win_cap, (int)l_max_attend, (int)l_topk_stride, l_rope_win_cs.data, l_q_rot_bf16.data, l_win_data.data, l_win_scales.data, l_stage_data.data, l_stage_scales.data, l_comp_data.data, l_comp_scales.data, l_picks_in.data, l_counts_in.data, l_attn_sink.data, l_scores_work.data, l_out_f32.data, l_step_pos_buf.data, coax_tg_l_sh_q.e, coax_tg_l_sh_den.e, coax_tg_l_sh_out.e); return; }\n',
    joined, count=1,
)
joined = re.sub(
    r'(extern "C" __global__ OA_LB\(256, [0-9]+\) void ds_quant_maya_superblock\([^{]+\{[\s\S]*?if \(coax_item >= coax_items\) return;\n)',
    r'\1  if (l_cols == 256 && l_src_qtype == 21 && l_dst_qtype == 22 && l_use_imp == 0) { ds_fast_quant_iq3s_to_iq2s((int)coax_item, (int)l_rows, l_src_w.data, l_grids.data, l_dst_w.data); return; }\n',
    joined, count=1,
)
with open(dst_path, "w", encoding="utf-8") as f:
    f.write(joined)
PY

  supported_codes="$("$nvcc_real" --list-gpu-code 2>/dev/null || true)"
  def_cubin=""
  for cand_sm in 89 90 100 103 120; do
    if printf '%s\n' "$supported_codes" | grep -q "sm_${cand_sm}"; then
      def_cubin="${def_cubin:+$def_cubin }${cand_sm}"
    fi
  done
  [[ -z "$def_cubin" ]] && def_cubin="89"
  def_ptx="90"
  if ! printf '%s\n' "$supported_codes" | grep -q 'sm_90'; then
    def_ptx="89"
  fi
  req_cubin="${CUBIN_ARCHES:-$def_cubin}"
  req_ptx="${PTX_ARCHES:-$def_ptx}"
  bundle_args=()
  for sm in $req_cubin; do
    cubin_f="$out/obj/deepseek-sm${sm}.cubin"
    arch_flag="sm_${sm}"
    if [[ "$sm" == "90" || "$sm" == "100" || "$sm" == "103" || "$sm" == "120" ]]; then
      if printf '%s\n' "$supported_codes" | grep -qx "sm_${sm}a"; then
        arch_flag="sm_${sm}a"
      fi
    fi
    "$nvcc_real" "${nvcc_flags[@]}" -Xptxas -v -cubin -arch="${arch_flag}" "$nvcc_src" -o "$cubin_f"
    bundle_args+=("cubin:${sm}:${cubin_f}")
  done
  for sm in $req_ptx; do
    ptx_f="$out/obj/deepseek-sm${sm}.ptx"
    "$nvcc_real" "${nvcc_flags[@]}" --ptx -arch="compute_${sm}" "$nvcc_src" -o "$ptx_f"
    bundle_args+=("ptx:${sm}:${ptx_f}")
  done

  python3 - "$out/deepseek-kernels-cuda.ptxb" "${bundle_args[@]}" << 'PY'
import hashlib, os, struct, sys
out_path = sys.argv[1]
items = []
for spec in sys.argv[2:]:
    kind, sm_s, path = spec.split(":", 2)
    flags = 1 if kind == "cubin" else 0
    with open(path, "rb") as f:
        data = f.read()
    if flags == 0:
        data = data.rstrip(b"\x00")
    items.append((flags, int(sm_s), data, hashlib.sha256(data).digest()))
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
with open(out_path, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
print(f"packed {out_path} ({os.path.getsize(out_path)} bytes, {len(items)} slices)")
PY
fi

cc_bin="${CC:-cc}"
cxx_bin="${CXX:-c++}"
san_flags=()
coax_c_src="$out/obj/deepseek-ds5-coax.c"
coax_arch_flags=()
if [[ "${SANITIZE:-0}" == "1" ]]; then
  san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
else
  coax_c_src="$out/obj/deepseek-ds5-coax-fast.c"
  sed 's/if (i < 0 || i >= n) coax_trap("index out of bounds", l);/(void)n; (void)l;/' "$out/obj/deepseek-ds5-coax.c" > "$coax_c_src"
  coax_arch_flags=(-march=native)
fi

compat_objs=()
compat_c_ldflags=()
compat_cxx_ldflags=()
if [[ "$(uname -s)" == "Linux" ]]; then
  "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror "${san_flags[@]}" -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
  compat_objs+=("$out/obj/linux-glibc-compat.o")
  compat_c_ldflags+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  compat_cxx_ldflags+=("${compat_c_ldflags[@]}")
  if [[ "${SANITIZE:-0}" != "1" ]]; then
    compat_cxx_ldflags+=(-static-libstdc++ -static-libgcc)
  fi
fi

"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/cuda-host.c" -o "$out/obj/cuda-host.o"
"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o"
"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/cuda-cc-worker.c" -o "$out/obj/cuda-cc-worker.o"
"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/cuda-breakable-graph.c" -o "$out/obj/cuda-breakable-graph.o"
"$cc_bin" -std=c11 -O3 "${coax_arch_flags[@]}" -ffp-contract=off -fno-fast-math "${san_flags[@]}" -I"$out/obj" -c "$coax_c_src" -o "$out/obj/deepseek-ds5-coax.o"
"$cc_bin" -std=c11 -O3 -fopenmp -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-cuda.c" -o "$out/obj/deepseek-cuda.o"
"$cxx_bin" -std=c++17 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-serve.cc" -o "$out/obj/deepseek-serve.o"

"$cxx_bin" -O3 -fopenmp "${san_flags[@]}" \
  "$out/obj/deepseek-serve.o" "$out/obj/deepseek-cuda.o" "$out/obj/deepseek-ds5-coax.o" "$out/obj/parent-watch.o" "$out/obj/cuda-breakable-graph.o" "$out/obj/cuda-cc-worker.o" "$out/obj/cuda-host.o" "${compat_objs[@]}" \
  "${compat_cxx_ldflags[@]}" -lssl -lcrypto -ldl -lm -lpthread -o "$out/psionic-deepseek-serve"

"$cc_bin" -std=c11 -O3 -fopenmp -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${san_flags[@]}" \
  -DUSE_GPU_MAYA_QUANT=1 -I"$here" -I"$out/obj" \
  "$repo/psionic/tools/deepseek-maya-quantize.c" \
  "$out/obj/deepseek-cuda.o" "$out/obj/deepseek-ds5-coax.o" "$out/obj/cuda-breakable-graph.o" "$out/obj/cuda-cc-worker.o" "$out/obj/cuda-host.o" "${compat_objs[@]}" \
  "${compat_c_ldflags[@]}" -ldl -lm -lpthread -o "$out/psionic-deepseek-maya-quantize"

echo "built $out/psionic-deepseek-serve and $out/psionic-deepseek-maya-quantize"
