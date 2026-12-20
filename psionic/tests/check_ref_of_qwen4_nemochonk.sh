#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper: emits Metal 4, CUDA, and #export_c scalar twin sources via coax, checks --notes --json, validates MSL, and runs the GPU differential harness)
# Usage: psionic/tests/check_ref_of_qwen4_nemochonk.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
cd "$repo"

coax="${COAX:-$repo/coax/bin/coax}"
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
[[ -x "$coax" ]] || { echo "check_ref_of_qwen4_nemochonk.sh: coax binary not found at $coax" >&2; exit 1; }
[[ -d "$coax_lib" ]] || { echo "check_ref_of_qwen4_nemochonk.sh: coax/lib not found at $coax_lib" >&2; exit 1; }
coax_pkg=(--pkg "coax=$coax_lib")

out="$(mktemp -d "${TMPDIR:-/tmp}/psionic-ref-of-q4-nc.XXXXXX")"
trap 'rm -rf "$out"' EXIT

pids=()
{ printf '#pragma METAL fp contract(fast)\n'; "$coax" metal-compute psionic/lib/qwen4/kernels.coax "${coax_pkg[@]}" --release --notes --json 2>"$out/q4-metal.notes.json"; } > "$out/qwen4-kernels.metal" & pids+=($!)
{ printf '#pragma METAL fp contract(fast)\n'; "$coax" metal-compute psionic/lib/nemochonk/metal-kernels.coax "${coax_pkg[@]}" --release --notes --json 2>"$out/nc-metal.notes.json"; } > "$out/nemochonk-kernels.metal" & pids+=($!)
"$coax" cuda psionic/lib/qwen4/kernels-cuda.coax "${coax_pkg[@]}" --release --notes --json > "$out/qwen4-kernels.cu" 2>"$out/q4-cuda.notes.json" & pids+=($!)
"$coax" cuda psionic/lib/nemochonk/cuda-kernels.coax "${coax_pkg[@]}" --release --notes --json > "$out/nemochonk-kernels.cu" 2>"$out/nc-cuda.notes.json" & pids+=($!)
for p in "${pids[@]}"; do
  if ! wait "$p"; then
    cat "$out"/*.notes.json >&2 || true
    exit 1
  fi
done

python3 -I - "$out" <<'PY'
import collections, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
limits = {
    "q4-metal.notes.json": {"N0202": 758, "N0203": 2046},
    "nc-metal.notes.json": {"N0202": 96,  "N0203": 165},
    "q4-cuda.notes.json":  {"N0202": 534, "N0203": 1358},
    "nc-cuda.notes.json":  {"N0202": 68,  "N0203": 209},
}
for name, lim in limits.items():
    cnt = collections.Counter()
    for line in (out / name).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items = obj if isinstance(obj, list) else obj.get("diagnostics", [obj])
        for d in items:
            cnt[d.get("code", "?")] += 1
    print(f"notes {name}: {dict(cnt)}")
    for code, max_v in lim.items():
        if cnt[code] > max_v:
            raise SystemExit(f"regression in {name} {code}: {cnt[code]} > {max_v}")
PY

if [[ "$(uname -s)" == "Darwin" ]] && xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/qwen4-kernels.metal"
  xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/nemochonk-kernels.metal"
  echo "validated qwen4-kernels.metal & nemochonk-kernels.metal (-std=$metal_std)"
fi

cat > "$out/ref_exports.coax" <<EOF
#load "$repo/psionic/lib/qwen4/kernel-ref-twins.coax";
#load "$repo/psionic/lib/nemochonk/ref-twins.coax";

c_rt_canary_fill_f32 :: (buf: []f32) #export_c #effects(reads, writes, traps) {
    rt_canary_fill_f32(buf);
}
c_rt_canary_check_f32 :: (buf: []f32, active_off: int, active_len: int) -> int #export_c #effects(reads, writes, traps) {
    return rt_canary_check_f32(buf, active_off, active_len);
}
c_rt_diff_f32 :: (actual: []f32, expected: []f32, max_ulp: u64, abs_tol: f32, rel_tol: f32, out_ulp: []u64, out_abs: []f32) -> int #export_c #effects(reads, writes, traps) {
    max_u: u64 = 0;
    max_a: f32 = 0.0f32;
    for i: 0..<actual.count {
        u := rt_ulp_diff_f32(actual[i], expected[i]);
        a := rt_abs_f32(actual[i] - expected[i]);
        if u > max_u { max_u = u; }
        if a > max_a { max_a = a; }
    }
    out_ulp[0] = max_u;
    out_abs[0] = max_a;
    d := rt_diff_f32(actual, expected, max_ulp, abs_tol, rel_tol);
    return ifx d.ok then -1 else d.index;
}
c_rt_adv_f32 :: (seed: u64, idx: int) -> f32 #export_c #effects(reads, writes, traps) { return rt_adv_f32(seed, idx); }
c_rt_adv_s8 :: (seed: u64, idx: int) -> s8 #export_c #effects(reads, writes, traps) { return rt_adv_s8(seed, idx); }
c_rt_adv_u4_pair :: (seed: u64, idx: int) -> u8 #export_c #effects(reads, writes, traps) { return rt_adv_u4_pair(seed, idx); }
c_rt_adv_f16_scale :: (seed: u64, idx: int) -> u16 #export_c #effects(reads, writes, traps) { return rt_adv_f16_scale(seed, idx); }
c_f32_to_bf16 :: (x: f32) -> u16 #export_c #effects(reads, writes, traps) { return q4_rt_f32_to_bf16(x); }
c_f16_to_f32 :: (h: u16) -> f32 #export_c #effects(reads, writes, traps) { return q4_rt_f16_to_f32(h); }

c_q4_rt_mm_bf16_64x128 :: (item: int, rows: int, cols: int, n_tok: int, w_bf16: []u32, x_f32: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_mm_bf16_64x128(item, rows, cols, n_tok, w_bf16, x_f32, out);
}
c_q4_rt_mm_q8s_16x64 :: (item: int, rows: int, cols: int, n_tok: int, qs: []u32, ds: []u16, x_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_mm_q8s_16x64(item, rows, cols, n_tok, qs, ds, x_bf16, out);
}
c_q4_rt_mm_i4b_8x64 :: (item: int, rows: int, cols: int, n_tok: int, has_dmin: int, w_qs: []u8, w_ds: []u16, w_mn: []u16, x_qs: []s8, x_ds: []u16, x_sum: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_mm_i4b_8x64(item, rows, cols, n_tok, has_dmin, w_qs, w_ds, w_mn, x_qs, x_ds, x_sum, out);
}
c_q4_rt_mm_q8s_m5_8x64 :: (item: int, rows: int, cols: int, n_tok: int, w_qs: []s8, w_ds: []u16, x_qs: []s8, x_ds: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_mm_q8s_m5_8x64(item, rows, cols, n_tok, w_qs, w_ds, x_qs, x_ds, out);
}
c_q4_rt_metal_gdn_recurrence :: (item: int, n_tok: int, tiled_v: int, ba_stride: int, split_ba: int, use_bf16: int, qk_l2: []f32, conv_out: []f32, ba_in: []f32, alpha_sep: []f32, ssm_a: []f32, ssm_dt: []f32, ssm_state_bf16: []u16, ssm_state_f32: []f32, raw_out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_metal_gdn_recurrence(item, n_tok, tiled_v, ba_stride, split_ba, use_bf16, qk_l2, conv_out, ba_in, alpha_sep, ssm_a, ssm_dt, ssm_state_bf16, ssm_state_f32, raw_out);
}
c_q4_rt_metal_qsa_dense_mma :: (item: int, n_tok: int, pos_base: int, n_splits: int, kv_mode: int, kq_scale: f32, q_rot: []f32, k_cache_u32: []u32, v_cache_u32: []u32, split_ml_out: []f32, split_acc_out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_metal_qsa_dense_mma(item, n_tok, pos_base, n_splits, kv_mode, kq_scale, q_rot, k_cache_u32, v_cache_u32, split_ml_out, split_acc_out);
}
c_q4_rt_metal_df_conv_prepare :: (item: int, base_k_off: int, x_bf16: []u16, proj_f32: []f32, base_k_bf16: []u16, y_out_bf16: []u16) #export_c #effects(reads, writes, traps) {
    q4_rt_metal_df_conv_prepare(item, base_k_off, x_bf16, proj_f32, base_k_bf16, y_out_bf16);
}
c_q4_rt_cuda_mma_bf16_q8s :: (item: int, rows: int, cols: int, n_tokens: int, q_blk_off: int, scale_out: f32, qs: []u32, ds: []u16, x_bf16: []u32, out: []f32) #export_c #effects(reads, writes, traps) {
    q4_rt_cuda_mma_bf16_q8s(item, rows, cols, n_tokens, q_blk_off, scale_out, qs, ds, x_bf16, out);
}

c_nc_rt_metal_q8s_proj_nb :: (item: int, rows: int, cols: int, nb: int, qs: []u32, ds: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_metal_q8s_proj_nb(item, rows, cols, nb, qs, ds, x, out);
}
c_nc_rt_metal_q4s_proj_nb :: (item: int, rows: int, cols: int, nb: int, qs: []u32, ds: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_metal_q4s_proj_nb(item, rows, cols, nb, qs, ds, x, out);
}
c_nc_rt_mm_bf16_64x128 :: (item: int, rows: int, cols: int, n_tok: int, w_bf16_u32: []u32, x_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mm_bf16_64x128(item, rows, cols, n_tok, w_bf16_u32, x_bf16, out);
}
c_nc_rt_mm_q8s_64x64 :: (item: int, rows: int, cols: int, n_tok: int, qs: []u32, ds: []u16, x_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mm_q8s_64x64(item, rows, cols, n_tok, qs, ds, x_bf16, out);
}
c_nc_rt_mm_iq4s_16x64 :: (item: int, rows: int, cols: int, n_tok: int, qs: []u32, ds: []u16, x_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mm_iq4s_16x64(item, rows, cols, n_tok, qs, ds, x_bf16, out);
}
c_nc_rt_mm_iq4s_64x64 :: (item: int, rows: int, cols: int, n_tok: int, qs: []u32, ds: []u16, x_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mm_iq4s_64x64(item, rows, cols, n_tok, qs, ds, x_bf16, out);
}
c_nc_rt_rmsnorm_bf16 :: (item: int, dim: int, eps: f32, x: []f32, w_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_rmsnorm_bf16(item, dim, eps, x, w_bf16, out);
}
c_nc_rt_layernorm_strided :: (item: int, dim: int, in_stride: int, in_off: int, eps: f32, x: []f32, w_bf16: []u16, b_bf16: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_layernorm_strided(item, dim, in_stride, in_off, eps, x, w_bf16, b_bf16, out);
}
c_nc_rt_moe_combine_rmsnorm :: (item: int, top_k: int, latent_dim: int, eps: f32, topk_w: []f32, slot_out: []f32, exp_norm_bf16: []u16, z_norm_out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_moe_combine_rmsnorm(item, top_k, latent_dim, eps, topk_w, slot_out, exp_norm_bf16, z_norm_out);
}
c_nc_rt_gdp_conv_silu_strided :: (item: int, n_tok: int, d_ch: int, in_stride: int, save_vring: int, x_in: []f32, w_conv_bf16: []u16, conv_state: []f32, conv_vring: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_gdp_conv_silu_strided(item, n_tok, d_ch, in_stride, save_vring, x_in, w_conv_bf16, conv_state, conv_vring, out);
}
c_nc_rt_gdp_recur_strided :: (item: int, n_tok: int, n_heads: int, num_hh: int, d_k: int, d_v: int, in_stride: int, a_off: int, b_off: int, save_vring: int, qkv_tilde: []f32, gdp_in: []f32, a_log_bf16: []u16, dt_bias_bf16: []u16, state: []f32, state_vring: []f32, o_out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_gdp_recur_strided(item, n_tok, n_heads, num_hh, d_k, d_v, in_stride, a_off, b_off, save_vring, qkv_tilde, gdp_in, a_log_bf16, dt_bias_bf16, state, state_vring, o_out);
}
c_nc_rt_mqa_attn_split :: (item: int, past_len: int, n_heads: int, head_dim: int, mqa_stride: int, topk: int, use_sparse: int, n_splits: int, mqa_in: []f32, k_cache_u32: []u32, v_cache_u32: []u32, sparse_idx: []u32, split_ml: []f32, split_acc: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mqa_attn_split(item, past_len, n_heads, head_dim, mqa_stride, topk, use_sparse, n_splits, mqa_in, k_cache_u32, v_cache_u32, sparse_idx, split_ml, split_acc, out);
}
c_nc_rt_mqa_attn_reduce :: (item: int, n_heads: int, head_dim: int, n_splits: int, split_ml: []f32, split_acc: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_mqa_attn_reduce(item, n_heads, head_dim, n_splits, split_ml, split_acc, out);
}
c_nc_rt_metal_mm_moe_iq4s_grouped :: (item: int, rows: int, cols: int, n_experts: int, is_up: int, x_stride: int, x_off: int, clamp_scale: f32, w_qs: []u32, w_ds: []u16, x: []f32, exp_off: []u32, exp_cnt: []u32, gather_tok: []u32, scatter_slot: []u32, tile_pack: []u32, u_cnt: []u32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_metal_mm_moe_iq4s_grouped(item, rows, cols, n_experts, is_up, x_stride, x_off, clamp_scale, w_qs, w_ds, x, exp_off, exp_cnt, gather_tok, scatter_slot, tile_pack, u_cnt, out);
}
c_nc_rt_metal_quant_mxfp4_iq4s :: (item: int, n_experts: int, rows: int, cols: int, is_w1: int, exp_desc: []u32, sh0: []u16, sh1: []u16, qs_out: []u32, ds_out: []u16) #export_c #effects(reads, writes, traps) {
    nc_rt_metal_quant_mxfp4_iq4s(item, n_experts, rows, cols, is_w1, exp_desc, sh0, sh1, qs_out, ds_out);
}
c_nc_rt_cuda_mma_32x64 :: (item: int, rows: int, cols: int, n_tok: int, qmode: int, qs: []u32, ds: []u16, x_bf16: []u32, out: []f32) #export_c #effects(reads, writes, traps) {
    nc_rt_cuda_mma_32x64(item, rows, cols, n_tok, qmode, qs, ds, x_bf16, out);
}
EOF

"$coax" c "$out/ref_exports.coax" "${coax_pkg[@]}" --library --release --header "$out/ref_exports.h" > "$out/ref_exports.c"

cc="${COAX_CC:-cc}"
os_flags=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
  os_flags=(-mmacosx-version-min=15.0)
fi
cflags=(-std=c11 "${os_flags[@]}" -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -I"$out" -I"$repo/psionic/platform")
objs=("$out/ref_exports.o" "$out/cuda-host.o" "$out/test.o")

"$cc" -std=c11 "${os_flags[@]}" -O2 -ffp-contract=off -fno-fast-math -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable -c "$out/ref_exports.c" -o "$out/ref_exports.o"
"$cc" "${cflags[@]}" -c "$repo/psionic/platform/cuda-host.c" -o "$out/cuda-host.o"
"$cc" "${cflags[@]}" -c "$repo/psionic/tests/ref_of_qwen4_nemochonk_test.c" -o "$out/test.o"

if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/clang -fobjc-arc -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -I"$repo/psionic/platform" -c "$repo/psionic/platform/metal-host.m" -o "$out/metal-host.o"
  objs+=("$out/metal-host.o")
  /usr/bin/clang -mmacosx-version-min=15.0 -O2 "${objs[@]}" -framework Metal -framework Foundation -ldl -lm -lpthread -o "$out/ref-of-qwen4-nemochonk-test"
else
  "$cc" -O2 "${objs[@]}" -ldl -lm -lpthread -o "$out/ref-of-qwen4-nemochonk-test"
fi

python3 -I - "$out/qwen4-kernels.cu" "$out/qwen4-test.cu" "q4_mma_bf16_q8s" \
             "$out/nemochonk-kernels.cu" "$out/nemochonk-test.cu" "nc_mma_32x64" <<'PY'
import re, sys

def filter_global_kernels(src_path, dst_path, keep_name):
    src = open(src_path, encoding="utf-8").read()
    out, i, n = [], 0, len(src)
    pat = re.compile(r'extern "C" __global__ void ([A-Za-z0-9_]+)\s*\(')
    while i < n:
        m = pat.search(src, i)
        if not m:
            out.append(src[i:])
            break
        out.append(src[i:m.start()])
        kname = m.group(1)
        brace = src.find("{", m.end())
        depth, j = 1, brace + 1
        while j < n and depth > 0:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        if kname == keep_name:
            out.append(src[m.start():j])
        i = j
    text = "".join(out)
    assert f"__global__ void {keep_name}" in text, f"missing {keep_name} in {src_path}"
    open(dst_path, "w", encoding="utf-8").write(text)

filter_global_kernels(sys.argv[1], sys.argv[2], sys.argv[3])
filter_global_kernels(sys.argv[4], sys.argv[5], sys.argv[6])
PY

"$out/ref-of-qwen4-nemochonk-test" \
  "$out/qwen4-kernels.metal" \
  "$out/nemochonk-kernels.metal" \
  "$out/qwen4-test.cu" \
  "$out/nemochonk-test.cu"
