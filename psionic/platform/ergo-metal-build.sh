#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute, coax header/lib, and clang/clang++; holds no logic)
# Builds the native Psionic Metal 4 zero-copy 65-shard QPack runtime for Ergo Sub-MoE + Ergo-dspark:
#   - ergo-kernels.metal (emitted from psionic/lib/ergo/metal-kernels.coax via coax metal-compute)
#   - psionic-ergo-metal (local HTTP /v1/chat/completions SSE server + CLI runner on Metal 4)
# Usage: psionic/platform/ergo-metal-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  prov="$repo/coax/provenance.sh"
  coax_root="$(cd "$(dirname "$(cd "$repo/coax" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$repo")"
  verify_coax_dir() {
    local dir="$1"
    [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
    "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
  }
  if [[ -x "$prov" ]]; then
    if verify_coax_dir "$repo/coax/bin"; then
      coax="$repo/coax/bin/coax"
    else
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
      else
        main_wt="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}')"
        if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
          coax="$main_wt/coax/bin/coax"
        elif [[ -x "$repo/coax/build.sh" ]]; then
          "$repo/coax/build.sh"
          coax="$repo/coax/bin/coax"
        fi
      fi
    fi
  elif [[ -x "$repo/coax/bin/coax" ]]; then
    coax="$repo/coax/bin/coax"
  fi
fi
[[ -x "$coax" ]] || { echo "ergo-metal-build.sh: coax not found at ${coax:-$repo/coax/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
coax_pkg=(--pkg "coax=$coax_lib")
out="${1:-$repo/psionic/build-ergo}"
mkdir -p "$out/obj"

pids=()
psionic_coax_emit "$out/ergo-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/ergo/metal-kernels.coax" "${coax_pkg[@]}" --release > "$out/ergo-kernels.metal" & pids+=($!)
psionic_coax_header "$coax" "$repo/psionic/lib/ergo/quant-recipe.coax" "${coax_pkg[@]}" -o "$out/obj/ergo-quant-recipe-gen.h" & pids+=($!)
psionic_coax_emit "$out/quant-recipe.notes.jsonl" "$coax" lib "$repo/psionic/lib/ergo/quant-recipe.coax" "${coax_pkg[@]}" --release -o "$out/obj/quant-recipe.o" & pids+=($!)
psionic_coax_trust "$out/psionic-ergo-metal.trust.json" "$coax" "${coax_pkg[@]}" --library -- \
  "$repo/psionic/lib/ergo/metal-kernels.coax" \
  "$repo/psionic/lib/ergo/types.coax" \
  "$repo/psionic/lib/ergo/submoe.coax" \
  "$repo/psionic/lib/ergo/stage-wire.coax" \
  "$repo/psionic/lib/olmicro-ship.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

# Validate emitted Metal kernel source at build time whenever the macOS Metal toolchain is installed.
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  if ! xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/ergo-kernels.metal"; then
    echo "ergo-metal-build.sh: Metal shader validation failed for $out/ergo-kernels.metal (coax=$coax, std=$metal_std)" >&2
    exit 1
  fi
fi

pids=()
/usr/bin/clang -fobjc-arc -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$here" -c "$here/inkling-gguf.c" -o "$out/obj/inkling-gguf.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$out/obj" -I"$here" -c "$here/ergo-metal.c" -o "$out/obj/ergo-metal.o" & pids+=($!)
/usr/bin/clang++ -x c++ -std=c++17 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -DERGO_METAL_SERVE_ONLY -I"$out/obj" -I"$here" -c "$here/ergo-metal.c" -o "$out/obj/ergo-metal-main.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

/usr/bin/clang++ -mmacosx-version-min=15.0 -Wl,-w -O3 \
  "$out/obj/ergo-metal-main.o" "$out/obj/ergo-metal.o" "$out/obj/inkling-gguf.o" "$out/obj/quant-recipe.o" "$out/obj/metal-host.o" \
  -framework Metal -framework Foundation -lm -lpthread -o "$out/psionic-ergo-metal"
/usr/bin/strip -x "$out/psionic-ergo-metal"

echo "built $out/psionic-ergo-metal and $out/ergo-kernels.metal"
