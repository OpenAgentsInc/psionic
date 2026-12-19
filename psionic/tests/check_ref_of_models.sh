#!/usr/bin/env bash
# Firm reason: 5 (thin reproducible shell harness verifying Metal 4 and CUDA --release --notes --json emission and executing live GPU-vs-#ref_of scalar-twin differential parity across DeepSeek, Ergo, Inkling, Parakeet, and CSM)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"

coax="${COAX:-$repo/coax/bin/coax}"
if [[ ! -x "$coax" && -x "$repo/vendor/coax/coax/bin/coax" ]]; then
  coax="$repo/vendor/coax/coax/bin/coax"
fi
coax_lib="${COAX_LIB_DIR:-$(cd "$(dirname "$coax")/.." && pwd -P)/lib}"
jobs="${COAX_JOBS:-4}"

out_dir="$(mktemp -d "${TMPDIR:-/tmp}/psionic-ref-of-models.XXXXXX")"
cleanup() {
  rm -rf "$out_dir"
}
trap cleanup EXIT

echo "=== [1/4] CPU #ref_of unit/property suites across DeepSeek, Ergo, Inkling, Parakeet, and CSM ==="
for f in \
  psionic/lib/deepseek/prefill-kernels.coax \
  psionic/lib/deepseek/gpu-kernels-common.coax \
  psionic/lib/deepseek/metal-kernels.coax \
  psionic/lib/deepseek/cuda-kernels.coax \
  psionic/lib/ergo/device-kernels.coax \
  psionic/lib/ergo/metal-kernels.coax \
  psionic/lib/inkling/kernels.coax \
  psionic/lib/inkling/kernels-cuda.coax \
  psionic/lib/parakeet/device-tdt.coax \
  psionic/lib/parakeet/kernels.coax \
  psionic/lib/parakeet/cuda.coax \
  psionic/lib/csm/kernels.coax
do
  "$coax" test "$f" --pkg "coax=$coax_lib" --library --jobs "$jobs" >/dev/null
  echo "  [PASS] coax test $f"
done

echo "=== [2/4] Metal 4 & CUDA --release --notes --json emission & non-device-export verification ==="
declare -a metal_pairs=(
  "deepseek:psionic/lib/deepseek/metal-kernels.coax"
  "ergo:psionic/lib/ergo/metal-kernels.coax"
  "inkling:psionic/lib/inkling/kernels.coax"
  "parakeet:psionic/lib/parakeet/device.coax"
  "csm:psionic/lib/csm/kernels.coax"
)
for pair in "${metal_pairs[@]}"; do
  tag="${pair%%:*}"
  src="${pair#*:}"
  "$coax" metal-compute "$src" --pkg "coax=$coax_lib" --release --notes --json \
    >"$out_dir/$tag.metal" 2>"$out_dir/$tag-metal-notes.jsonl"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    xcrun -sdk macosx metal -std=metal4.0 -Wno-unused-variable -fsyntax-only "$out_dir/$tag.metal"
  fi
done

declare -a cuda_pairs=(
  "deepseek:psionic/lib/deepseek/cuda-kernels.coax"
  "inkling:psionic/lib/inkling/kernels-cuda.coax"
  "parakeet:psionic/lib/parakeet/cuda.coax"
)
for pair in "${cuda_pairs[@]}"; do
  tag="${pair%%:*}"
  src="${pair#*:}"
  "$coax" cuda "$src" --pkg "coax=$coax_lib" --release --notes --json \
    >"$out_dir/$tag.cu" 2>"$out_dir/$tag-cuda-notes.jsonl"
done

python3 - "$out_dir" << 'PY'
import glob, json, os, re, sys

out_dir = sys.argv[1]
note_files = sorted(glob.glob(os.path.join(out_dir, "*-notes.jsonl")))
assert len(note_files) == 8, f"expected 8 JSONL note files, got {len(note_files)}"

total_notes = 0
for nf in note_files:
    with open(nf, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            assert rec.get("kind") != "error", f"unexpected error diagnostic in {nf}:{lineno}: {rec}"
            total_notes += 1

for mf in sorted(glob.glob(os.path.join(out_dir, "*.metal"))):
    txt = open(mf, "r", encoding="utf-8").read()
    leaked = re.findall(r"kernel\s+void\s+([A-Za-z0-9_]+_ref)\b", txt)
    assert not leaked, f"scalar _ref twin leaked as Metal kernel entrypoint in {mf}: {leaked}"

for cf in sorted(glob.glob(os.path.join(out_dir, "*.cu"))):
    txt = open(cf, "r", encoding="utf-8").read()
    leaked = re.findall(r"__global__\s+void\s+([A-Za-z0-9_]+_ref)\b", txt)
    assert not leaked, f"scalar _ref twin leaked as CUDA kernel entrypoint in {cf}: {leaked}"

print(f"  [PASS] Verified 5 Metal 4 + 3 CUDA --release --notes --json builds ({total_notes} structured JSONL notes, 0 leaked *_ref device entrypoints)")
PY

echo "=== [3/4] Compiling C scalar #ref_of twins (-ffp-contract=off -fno-fast-math) ==="
cat > "$out_dir/deepseek-ref.coax" << EOF
#load "@coax/compute/apple.coax";
#load "$repo/psionic/lib/deepseek/gpu-kernels-common.coax";

ref_rt_canary_fill_f32 :: (buf: []f32) #export_c #effects(reads, writes, traps) { rt_canary_fill_f32(buf); }
ref_rt_canary_check_f32 :: (buf: []f32, head: int, active_len: int) -> int #export_c #effects(reads, writes, traps) { return rt_canary_check_f32(buf, head, active_len); }
ref_rt_ulp_diff_f32 :: (a: f32, b: f32) -> u64 #export_c #effects(reads, writes, traps) { return rt_ulp_diff_f32(a, b); }

ref_ds_rmsnorm_bf16 :: (item: int, dim: int, x: []f32, norm_w: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    ds_rmsnorm_bf16_ref(item, dim, x, norm_w, out);
}
ref_ds_matvec_any :: (item: int, rows: int, cols: int, n_tok: int, qtype: int, w: []u16, scales: []u8, grids: []u32, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ds_matvec_any_ref(item, rows, cols, n_tok, qtype, w, scales, grids, x, out);
}
ref_ds_grouped_wo_a :: (item: int, o_groups: int, o_lora: int, g_dim: int, n_tok: int, out_stride: int, qtype: int, w: []u16, scales: []u8, grids: []u32, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ds_grouped_wo_a_ref(item, o_groups, o_lora, g_dim, n_tok, out_stride, qtype, w, scales, grids, x, out);
}
ref_ds_indexer_score_grouped :: (item: int, n_tok: int, pos_base: int, ratio: int, idx_heads: int, idx_dim: int, rope_dim: int, comp_cap: int, rope_comp_cs: []f32, iq_in: []f32, iw_in: []f32, key_data: []u8, key_scales: []u8, scores_out: []f32, step_pos_buf: []s32) #export_c #effects(reads, writes, traps) {
    ds_indexer_score_grouped_ref(item, n_tok, pos_base, ratio, idx_heads, idx_dim, rope_dim, comp_cap, rope_comp_cs, iq_in, iw_in, key_data, key_scales, scores_out, step_pos_buf);
}
EOF

cat > "$out_dir/ergo-ref.coax" << EOF
#load "$repo/psionic/lib/ergo/metal-kernels.coax";

ref_er_mm_bf16_64x128 :: (item: int, rows: int, cols: int, n_tok: int, w_bf16: []u32, x_f32: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    er_mm_bf16_64x128_ref(item, rows, cols, n_tok, w_bf16, x_f32, out);
}
ref_er_q8_matvec_nb :: (item: int, rows: int, full_cols: int, col_off: int, sub_cols: int, nb: int, add: int, w: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    er_q8_matvec_nb_ref(item, rows, full_cols, col_off, sub_cols, nb, add, w, x, out);
}
ref_er_any_matvec_nb :: (item: int, rows: int, cols: int, nb: int, qtype: int, w: []u16, scales: []u16, grids: []u32, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    er_any_matvec_nb_ref(item, rows, cols, nb, qtype, w, scales, grids, x, out);
}
ref_er_rmsnorm_gate_batch :: (item: int, dim: int, eps: f32, branch: []f32, norm_w: []f32, resid_scale: []f32, resid_inout: []f32) #export_c #effects(reads, writes, traps) {
    er_rmsnorm_gate_batch_ref(item, dim, eps, branch, norm_w, resid_scale, resid_inout);
}
EOF

cat > "$out_dir/inkling-ref.coax" << EOF
#load "$repo/psionic/lib/inkling/kernels.coax";

ref_ink_mm_bf16 :: (item: int, rows: int, cols: int, n_tok: int, w_bf16: []u32, x: []u16, out: []f32) #export_c #effects(reads, writes, traps) {
    ink_mm_bf16_ref(item, rows, cols, n_tok, w_bf16, x, out);
}
ref_ink_dv_q8 :: (item: int, rows: int, cols: int, add: int, w: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ink_dv_q8_ref(item, rows, cols, add, w, x, out);
}
ref_ink_dv_q4s_nb :: (item: int, rows: int, cols: int, nb: int, row_base: int, x_off: int, out_off: int, cap: f32, qs: []u32, ds: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ink_dv_q4s_nb_ref(item, rows, cols, nb, row_base, x_off, out_off, cap, qs, ds, x, out);
}
ref_ink_ctrl_up_apply_gf :: (item: int, dim: int, rank: int, w_gf: []u32, gate: []f32, cur: []f32, msg: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ink_ctrl_up_apply_gf_ref(item, dim, rank, w_gf, gate, cur, msg, out);
}
EOF

cat > "$out_dir/inkling-cuda-ref.coax" << EOF
#load "$repo/psionic/lib/inkling/kernels-cuda.coax";

ref_ink_cuda_rmsnorm :: (item: int, dim: int, has_w: int, eps: f32, x: []f32, w: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    ink_rmsnorm_ref(item, dim, has_w, eps, x, w, out);
}
EOF

cat > "$out_dir/parakeet-ref.coax" << EOF
#load "$repo/psionic/lib/parakeet/cuda.coax";

ref_pkd_dwbn :: (item: int, tokens: int, d: int, k: int, x: []f32, w: []f32, b: []f32, bn: []f32, y: []f32) #export_c #effects(reads, writes, traps) {
    pkd_dwbn_ref(item, tokens, d, k, x, w, b, bn, y);
}
ref_pkd_glu :: (item: int, d: int, x: []f32, y: []f32) #export_c #effects(reads, writes, traps) {
    pkd_glu_ref(item, d, x, y);
}
ref_pkd_attend :: (item: int, n: int, d: int, heads: int, u: int, vbias: int, q: []f32, k: []f32, v: []f32, p: []f32, w: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    pkd_attend_ref(item, n, d, heads, u, vbias, q, k, v, p, w, out);
}
ref_pkc_rows :: (item: int, rows: int, cols: int, second: int, w: []f32, b: []f32, x: []f32, h: []f32, y: []f32) #export_c #effects(reads, writes, traps) {
    pkc_rows_ref(item, rows, cols, second, w, b, x, h, y);
}
EOF

cat > "$out_dir/csm-ref.coax" << EOF
#load "$repo/psionic/lib/csm/kernels.coax";

ref_csm_gemm_bf16 :: (item: int, rows: int, cols: int, n_tok: int, add: int, w: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    csm_gemm_bf16_ref(item, rows, cols, n_tok, add, w, x, out);
}
ref_csm_matvec_bf16 :: (item: int, rows: int, cols: int, add: int, w: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    csm_matvec_bf16_ref(item, rows, cols, add, w, x, out);
}
ref_csm_matvec_q8_0 :: (item: int, rows: int, cols: int, add: int, w: []u16, x: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    csm_matvec_q8_0_ref(item, rows, cols, add, w, x, out);
}
ref_csm_gqa_decode :: (item: int, pos: int, q_heads: int, kv_heads: int, hd: int, q: []f32, k_cache: []f32, v_cache: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    csm_gqa_decode_ref(item, pos, q_heads, kv_heads, hd, q, k_cache, v_cache, out);
}
ref_mimi_conv1d_causal :: (item: int, in_ch: int, out_ch: int, in_len: int, out_len: int, ctx_len: int, k: int, stride: int, has_bias: int, add: int, x_ctx: []f32, x: []f32, w: []f32, b: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    mimi_conv1d_causal_ref(item, in_ch, out_ch, in_len, out_len, ctx_len, k, stride, has_bias, add, x_ctx, x, w, b, out);
}
ref_mimi_conv_transpose1d_causal :: (item: int, in_ch: int, out_ch: int, in_len: int, stride: int, groups: int, has_bias: int, x_prev: []f32, x: []f32, w: []f32, b: []f32, out: []f32) #export_c #effects(reads, writes, traps) {
    mimi_conv_transpose1d_causal_ref(item, in_ch, out_ch, in_len, stride, groups, has_bias, x_prev, x, w, b, out);
}
EOF

cc_bin="${CC:-cc}"
cc_target_flags=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  cc_bin="/usr/bin/clang"
  cc_target_flags=(-mmacosx-version-min=15.0)
fi

ref_metal_objs=()
ref_cuda_objs=()
for m in deepseek ergo inkling inkling-cuda parakeet csm; do
  "$coax" c "$out_dir/$m-ref.coax" --pkg "coax=$coax_lib" --release --library --header "$out_dir/$m-ref.h" > "$out_dir/$m-ref.c"
  "$cc_bin" -std=c11 "${cc_target_flags[@]}" -O2 -ffp-contract=off -fno-fast-math -Wno-unused-function -c "$out_dir/$m-ref.c" -o "$out_dir/$m-ref.o"
  if [[ "$m" != "inkling-cuda" ]]; then
    ref_metal_objs+=("$out_dir/$m-ref.o")
  fi
  if [[ "$m" != "inkling" ]]; then
    ref_cuda_objs+=("$out_dir/$m-ref.o")
  fi
done

gpu_lock=()
if [[ -n "${PSIONIC_GPU_LOCK:-}" ]]; then
  gpu_lock=("$PSIONIC_GPU_LOCK" 180 --)
fi

echo "=== [4/4] Live GPU differential execution across ragged tail shapes (1, 7, 8, 65, 195), T=1 broadcast, and poison canaries ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  san_flags=()
  [[ "${SANITIZE:-1}" == "1" ]] && san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  /usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror \
    -DPSIONIC_TEST_CUDA=1 -Ipsionic/platform -I"$out_dir" \
    -fsyntax-only psionic/tests/ref_of_models_test.c
  /usr/bin/clang -mmacosx-version-min=15.0 -O2 -fobjc-arc "${san_flags[@]}" \
    -Ipsionic/platform -c psionic/platform/metal-host.m -o "$out_dir/metal-host.o"
  /usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror "${san_flags[@]}" \
    -DPSIONIC_TEST_METAL=1 -Ipsionic/platform -I"$out_dir" \
    psionic/tests/ref_of_models_test.c \
    "$out_dir/metal-host.o" \
    "${ref_metal_objs[@]}" \
    -framework Metal -framework Foundation -lm -lpthread \
    -o "$out_dir/ref_of_models_test"

  if [[ ${#gpu_lock[@]} -gt 0 ]]; then
    "${gpu_lock[@]}" "$out_dir/ref_of_models_test" \
      "$out_dir/deepseek.metal" "$out_dir/ergo.metal" "$out_dir/inkling.metal" "$out_dir/parakeet.metal" "$out_dir/csm.metal"
  else
    timeout 180 "$out_dir/ref_of_models_test" \
      "$out_dir/deepseek.metal" "$out_dir/ergo.metal" "$out_dir/inkling.metal" "$out_dir/parakeet.metal" "$out_dir/csm.metal"
  fi
else
  "$cc_bin" -std=c11 -O2 -c -Ipsionic/platform psionic/platform/cuda-host.c -o "$out_dir/cuda-host.o"
  "$cc_bin" -std=c11 -O2 -Wall -Wextra -Werror \
    -DPSIONIC_TEST_CUDA=1 -Ipsionic/platform -I"$out_dir" \
    psionic/tests/ref_of_models_test.c \
    "$out_dir/cuda-host.o" \
    "${ref_cuda_objs[@]}" \
    -ldl -lm -lpthread \
    -o "$out_dir/ref_of_models_test"
  timeout 180 "$out_dir/ref_of_models_test" "$out_dir/deepseek.cu" "$out_dir/inkling.cu" "$out_dir/parakeet.cu"
fi
