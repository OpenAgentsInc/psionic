#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute, coax lib, and clang; holds no logic)
# Builds the native Psionic Apple Metal runtime for Qwen4-35B-A3B (qwen4exp):
#   - qwen4-kernels.metal   (emitted from psionic/lib/qwen4/kernels.coax via coax metal-compute)
#   - psionic-qwen4-serve   (local HTTP /v1/chat/completions & /v1/responses server on Metal)
#   - psionic-qwen4-cli     (standalone CLI runner & verification harness on Metal)
# Usage: psionic/platform/qwen4-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  for cand in "$repo" "$repo/vendor/coax" "$repo/.." "$repo/../.."; do
    [[ -d "$cand/coax" ]] || continue
    cand_abs="$(cd "$cand" && pwd -P)"
    prov="$cand_abs/coax/provenance.sh"
    coax_root="$(cd "$(dirname "$(cd "$cand_abs/coax" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$cand_abs")"
    verify_coax_dir() {
      local dir="$1"
      [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
      "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
    }
    if [[ -x "$prov" ]]; then
      if verify_coax_dir "$cand_abs/coax/bin"; then
        coax="$cand_abs/coax/bin/coax"
        break
      fi
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
        break
      fi
      main_wt="$(git -C "$cand_abs" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}')"
      if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
        coax="$main_wt/coax/bin/coax"
        break
      elif [[ -x "$cand_abs/coax/build.sh" ]]; then
        "$cand_abs/coax/build.sh"
        coax="$cand_abs/coax/bin/coax"
        break
      fi
    elif [[ -x "$cand_abs/coax/bin/coax" ]]; then
      coax="$cand_abs/coax/bin/coax"
      break
    fi
  done
fi
[[ -x "$coax" ]] || { echo "qwen4-build.sh: coax not found (run coax/build.sh or set COAX)" >&2; exit 1; }

coax_lib="${COAX_LIB_DIR:-}"
if [[ -z "$coax_lib" ]]; then
  for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$repo/../coax/lib" "$repo/../../coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
    if [[ -d "$d" ]]; then
      coax_lib="$(cd "$d" && pwd -P)"
      break
    fi
  done
fi
[[ -d "$coax_lib" ]] || { echo "qwen4-build.sh: coax/lib not found" >&2; exit 1; }
coax_pkg=(--pkg "coax=$coax_lib")

out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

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
#load "$repo/psionic/lib/qwen4/gdn-wy.coax";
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
#load "$repo/psionic/lib/responses/store-policy.coax";
#load "$repo/psionic/lib/roofline-ceiling.coax";
#load "$repo/psionic/lib/qwen4/dvocab-policy.coax";
#load "$repo/psionic/lib/qwen4/spec-k2d.coax";
#load "$repo/psionic/lib/qwen4/prefill-profile.coax";
EOF

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
pids=()
{ printf '#pragma METAL fp contract(fast)\n'; psionic_coax_emit "$out/qwen4-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/qwen4/kernels.coax" "${coax_pkg[@]}" --release; } > "$out/qwen4-kernels.metal" & pids+=($!)
psionic_coax_emit "$out/qwen4-coax-bundle.notes.jsonl" "$coax" lib "$bundle_src" "${coax_pkg[@]}" --release -o "$out/obj/qwen4-coax-bundle.o" & pids+=($!)
psionic_coax_header "$coax" "$bundle_src" "${coax_pkg[@]}" > "$out/obj/qwen4-coax-bundle.h" & pids+=($!)
psionic_coax_emit "$out/batch-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c" & pids+=($!)
psionic_coax_emit "$out/exec-call-decode-policy.notes.jsonl" "$coax" c "$repo/psionic/lib/exec-call-decode-policy.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/exec_call_decode_policy.h" > "$out/obj/exec_call_decode_policy.c" & pids+=($!)
psionic_coax_sandbox "$out" "psionic-qwen4-serve" "$coax" "${coax_pkg[@]}" --library -- \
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
  "$repo/psionic/lib/batch-coax.coax" \
  "$repo/psionic/lib/roofline-ceiling.coax" \
  "$repo/psionic/lib/qwen4/dvocab-policy.coax" \
  "$repo/psionic/lib/qwen4/spec-k2d.coax" \
  "$repo/psionic/lib/qwen4/prefill-profile.coax" \
  "$repo/psionic/lib/exec-call-decode-policy.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
psionic_copy_trust_receipt "$out/psionic-qwen4-serve.trust.json" "$out/psionic-qwen4-cli.trust.json"

if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  if ! xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/qwen4-kernels.metal"; then
    echo "qwen4-build.sh: Metal shader validation failed for $out/qwen4-kernels.metal (coax=$coax, std=$metal_std)" >&2
    exit 1
  fi
fi

cflags=(-mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -DQWEN4_HAS_COAX_BUNDLE=1 -DQWEN4_HAS_BATCH_SCHEDULER=1 -DPSIONIC_HAS_OACI_COAX=1 -DPSIONIC_TM_HAS_PQ=1 -DPSIONIC_HAS_EXEC_CALL_COAX=1 -DPSIONIC_EXEC_CALL_STANDALONE_HDR=1 -DPSIONIC_EXEC_CALL_LINKED=1 -I"$here" -I"$out/obj")
extra_objs=()
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
pids=()
/usr/bin/clang -fobjc-arc -mmacosx-version-min=14.0 -O2 -Wall -Wextra -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/exec_call_decode_policy.c" -o "$out/obj/exec_call_decode_policy.raw.o" && ld -r -exported_symbol '_ec_*' -exported_symbol '_ev_*' -exported_symbol '_pa_*' "$out/obj/exec_call_decode_policy.raw.o" -o "$out/obj/exec_call_decode_policy.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/batch-scheduler.c" -o "$out/obj/batch-scheduler.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/psionic-prefix-pool.c" -o "$out/obj/psionic-prefix-pool.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/psionic-http-serve.c" -o "$out/obj/psionic-http-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/psionic-exec-call.c" -o "$out/obj/psionic-exec-call.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -O3 -c "$here/qwen4-gguf.c" -o "$out/obj/qwen4-gguf.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/qwen4-tokenizer.c" -o "$out/obj/qwen4-tokenizer.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/l3-cache.c" -o "$out/obj/l3-cache.o" & pids+=($!)
/usr/bin/clang -x objective-c -fobjc-arc "${cflags[@]}" -Wno-deprecated-declarations -c "$here/qwen4-metal.c" -o "$out/obj/qwen4-metal.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-qwen4-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 -c "$here/qwen4-serve.c" -o "$out/obj/qwen4-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/qwen4-cli.c" -o "$out/obj/qwen4-cli.o" & pids+=($!)
if [[ -f "$here/qwen4-carve.c" ]]; then
  /usr/bin/clang -std=c11 "${cflags[@]}" -O3 -ffp-contract=fast -c "$here/qwen4-carve.c" -o "$out/obj/qwen4-carve.o" & pids+=($!)
fi
if [[ -f "$here/qwen4-vision.c" ]]; then
  /usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/qwen4-vision.c" -o "$out/obj/qwen4-vision.o" & pids+=($!)
  extra_objs+=("$out/obj/qwen4-vision.o")
fi
if [[ -f "$here/qwen4-dflash.c" ]]; then
  /usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/qwen4-dflash.c" -o "$out/obj/qwen4-dflash.o" & pids+=($!)
  extra_objs+=("$out/obj/qwen4-dflash.o")
fi
for p in "${pids[@]}"; do wait "$p"; done

common_objs=(
  "$out/obj/metal-host.o"
  "$out/obj/batch-coax.o"
  "$out/obj/batch-scheduler.o"
  "$out/obj/qwen4-gguf.o"
  "$out/obj/qwen4-tokenizer.o"
  "$out/obj/qwen4-coax-bundle.o"
  "$out/obj/l3-cache.o"
  "$out/obj/qwen4-metal.o"
)
if [[ ${#extra_objs[@]} -gt 0 ]]; then
  common_objs+=("${extra_objs[@]}")
fi

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
pids=()
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "${common_objs[@]}" "$out/obj/serve-boundary.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/parent-watch.o" "$out/obj/exec_call_decode_policy.o" "$out/obj/psionic-exec-call.o" "$out/obj/qwen4-serve.o" \
  -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate -lm -lpthread -o "$out/psionic-qwen4-serve" & pids+=($!)
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "${common_objs[@]}" "$out/obj/qwen4-cli.o" \
  -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate -lm -lpthread -o "$out/psionic-qwen4-cli" & pids+=($!)
if [[ -f "$here/qwen4-carve.c" ]]; then
  psionic_copy_trust_receipt "$out/psionic-qwen4-serve.trust.json" "$out/psionic-qwen4-carve.trust.json" 2>/dev/null || true
  /usr/bin/clang -mmacosx-version-min=14.0 -O2 \
    "${common_objs[@]}" "$out/obj/qwen4-carve.o" \
    -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate -lm -lpthread -o "$out/psionic-qwen4-carve" & pids+=($!)
fi
for p in "${pids[@]}"; do wait "$p"; done

echo "built $out/psionic-qwen4-serve, $out/psionic-qwen4-cli, $out/psionic-qwen4-carve, and $out/qwen4-kernels.metal"
