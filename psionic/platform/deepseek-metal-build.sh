#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute, coax c, and clang/clang++; holds no runtime logic)
# Builds the native Psionic Apple Silicon Metal 4 runtime for DeepSeek-V4.1 (Maya-S & Exact FP4/FP8):
#   - deepseek-kernels.metal   (emitted from psionic/lib/deepseek/metal-kernels.coax via coax metal-compute)
#   - psionic-deepseek-serve   (unified OpenAI /v1/chat/completions SSE + <｜DSML｜ calls> server on Metal 4)
# Usage: psionic/platform/deepseek-metal-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-}"
coax_dir="$repo/coax"
if [[ ! -d "$coax_dir" && -d "$repo/vendor/coax/coax" ]]; then coax_dir="$repo/vendor/coax/coax"; fi
if [[ -z "$coax" ]]; then
  if [[ -x "$coax_dir/bin/coax" ]]; then
    coax="$coax_dir/bin/coax"
  fi
fi
[[ -x "$coax" ]] || { echo "deepseek-metal-build.sh: coax not found at ${coax:-$coax_dir/bin/coax}" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
coax_pkg=(--pkg "coax=$coax_lib")

out="${1:-$repo/psionic/build-deepseek}"
mkdir -p "$out/obj"

psionic_coax_emit "$out/deepseek-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/deepseek/metal-kernels.coax" "${coax_pkg[@]}" --release > "$out/deepseek-kernels.metal"
psionic_coax_emit "$out/deepseek-ds5-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/deepseek/ds5-coax-bundle.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/deepseek-ds5-coax.h" > "$out/obj/deepseek-ds5-coax.c"
psionic_coax_trust "$out/psionic-deepseek-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- \
  "$repo/psionic/lib/deepseek/quant-recipe.coax" \
  "$repo/psionic/lib/deepseek/pipeline-tee.coax" \
  "$repo/psionic/lib/deepseek/flash-split.coax" \
  "$repo/psionic/lib/deepseek/hot-swap.coax" \
  "$repo/psionic/lib/model-defaults.coax"
psionic_copy_trust_receipt "$out/psionic-deepseek-serve.trust.json" "$out/psionic-deepseek-maya-quantize.trust.json"

if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/deepseek-kernels.metal"
fi

san_flags=()
if [[ "${SANITIZE:-0}" == "1" ]]; then
  san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
fi

/usr/bin/clang -fobjc-arc -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o"
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o"
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -ffp-contract=off -fno-fast-math "${san_flags[@]}" -I"$out/obj" -c "$out/obj/deepseek-ds5-coax.c" -o "$out/obj/deepseek-ds5-coax.o"
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-metal.c" -o "$out/obj/deepseek-metal.o"
/usr/bin/clang++ -std=c++17 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-serve.cc" -o "$out/obj/deepseek-serve.o"

/usr/bin/clang++ -mmacosx-version-min=15.0 -O3 "${san_flags[@]}" \
  "$out/obj/deepseek-serve.o" "$out/obj/deepseek-metal.o" "$out/obj/deepseek-ds5-coax.o" "$out/obj/parent-watch.o" "$out/obj/metal-host.o" \
  -framework Metal -framework Foundation -lm -lpthread -o "$out/psionic-deepseek-serve"

/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${san_flags[@]}" \
  -I"$out/obj" "$repo/psionic/tools/deepseek-maya-quantize.c" "$out/obj/deepseek-ds5-coax.o" \
  -lm -lpthread -o "$out/psionic-deepseek-maya-quantize"

echo "built $out/psionic-deepseek-serve, $out/psionic-deepseek-maya-quantize, and $out/deepseek-kernels.metal"
