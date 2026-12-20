#!/usr/bin/env bash
# Firm reason: 5 (thin build wrapper around coax metal-compute, coax header/lib, and clang/clang++; holds no logic)
# Builds the native Psionic Apple Metal 4 runtime & OpenAI HTTP SSE server for Mistral 5 (NemoChonk):
#   - nemochonk-kernels.metal (emitted from psionic/lib/nemochonk/metal-kernels.coax via coax metal-compute)
#   - psionic-nemochonk-serve (local HTTP /v1/chat/completions SSE server + CLI runner on Metal)
# Usage: psionic/platform/nemochonk-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  wt_main="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
  for cand in "$repo" "$repo/vendor/coax" ${wt_main:+"$wt_main" "$wt_main/vendor/coax"} "$repo/.." "$repo/../.."; do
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
[[ -x "$coax" ]] || { echo "nemochonk-build.sh: coax not found (run coax/build.sh or set COAX)" >&2; exit 1; }

coax_lib="${COAX_LIB_DIR:-}"
if [[ -z "$coax_lib" ]]; then
  for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$repo/../coax/lib" "$repo/../../coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
    if [[ -d "$d" ]]; then
      coax_lib="$(cd "$d" && pwd -P)"
      break
    fi
  done
fi
[[ -d "$coax_lib" ]] || { echo "nemochonk-build.sh: coax/lib not found" >&2; exit 1; }
coax_pkg=(--pkg "coax=$coax_lib")

out="${1:-$repo/psionic/build-nemochonk}"
mkdir -p "$out/obj"

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"

pids=()
{ printf '#pragma METAL fp contract(fast)\n'; psionic_coax_emit "$out/nemochonk-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/nemochonk/metal-kernels.coax" "${coax_pkg[@]}" --release; } > "$out/nemochonk-kernels.metal" & pids+=($!)
psionic_coax_header "$coax" "$repo/psionic/lib/nemochonk/config.coax" "${coax_pkg[@]}" -o "$out/obj/nemochonk-config-gen.h" & pids+=($!)
psionic_coax_emit "$out/nemochonk-config.notes.jsonl" "$coax" lib "$repo/psionic/lib/nemochonk/config.coax" "${coax_pkg[@]}" --release -o "$out/obj/nemochonk-config.o" & pids+=($!)
psionic_coax_sandbox "$out" "psionic-nemochonk-serve" "$coax" "${coax_pkg[@]}" --library -- \
  "$repo/psionic/lib/nemochonk/config.coax" \
  "$repo/psionic/lib/kernel-spill-policy.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  if ! xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/nemochonk-kernels.metal"; then
    echo "nemochonk-build.sh: Metal shader validation failed for $out/nemochonk-kernels.metal (std=$metal_std)" >&2
    exit 1
  fi
fi

pids=()
/usr/bin/clang -fobjc-arc -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$here" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -I"$out/obj" -I"$here" -c "$here/nemochonk-metal.c" -o "$out/obj/nemochonk-metal.o" & pids+=($!)
/usr/bin/clang++ -x c++ -std=c++17 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -DNC_METAL_SERVE_ONLY -DPSIONIC_SANDBOX_HEADER=\"psionic-nemochonk-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 -I"$out" -I"$out/obj" -I"$here" -c "$here/nemochonk-metal.c" -o "$out/obj/nemochonk-serve.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

/usr/bin/clang++ -mmacosx-version-min=15.0 -Wl,-w -O3 \
  "$out/obj/nemochonk-serve.o" "$out/obj/nemochonk-metal.o" "$out/obj/nemochonk-config.o" "$out/obj/serve-boundary.o" "$out/obj/parent-watch.o" "$out/obj/metal-host.o" \
  -framework Metal -framework Foundation -lm -lpthread -o "$out/psionic-nemochonk-serve"
/usr/bin/strip -x "$out/psionic-nemochonk-serve"

echo "built $out/psionic-nemochonk-serve and $out/nemochonk-kernels.metal"
