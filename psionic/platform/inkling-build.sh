#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute and clang; holds no logic)
# Builds the native Psionic Metal runtime for Inkling 2 Mini:
#   - inkling-kernels.metal (emitted from psionic/lib/inkling/kernels.coax via coax metal-compute)
#   - psionic-inkling-serve (local HTTP /v1/chat/completions & /v1/responses server on Metal)
#   - psionic-inkling-cli   (standalone CLI runner on Metal)
# Usage: psionic/platform/inkling-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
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
[[ -x "$coax" ]] || { echo "inkling-build.sh: coax not found at ${coax:-$repo/coax/bin/coax} (run coax/build.sh or set COAX)" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
if [[ ! -d "$coax_lib" && -d "$repo/../../coax/lib" ]]; then coax_lib="$(cd "$repo/../../coax/lib" && pwd -P)"; fi
if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
coax_pkg=(--pkg "coax=$coax_lib")
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

ink_bundle="$out/obj/inkling-coax-bundle.coax"
cat > "$ink_bundle" <<EOF
#load "$repo/psionic/lib/inkling/json-schema.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/inkling-loop.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
EOF

pids=()
"$coax" metal-compute "$repo/psionic/lib/inkling/kernels.coax" "${coax_pkg[@]}" --release > "$out/inkling-kernels.metal" & pids+=($!)
"$coax" c "$ink_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/json-schema.h" > "$out/obj/json-schema.c" & pids+=($!)
"$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

# Validate the emitted Metal kernel source at build time whenever the macOS Metal toolchain is installed,
# so a stale compiler or broken kernel can never be packaged into OpenAgents.app.
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  if ! xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/inkling-kernels.metal"; then
    echo "inkling-build.sh: Metal shader validation failed for $out/inkling-kernels.metal (coax=$coax, std=$metal_std)" >&2
    exit 1
  fi
fi

cflags=(-mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -DPSIONIC_TM_HAS_PQ=1 -I"$here" -I"$out/obj")
pids=()
/usr/bin/clang -fobjc-arc -mmacosx-version-min=14.0 -O2 -I"$here" -c "$here/metal-host.m" -o "$out/obj/metal-host.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-gguf.c" -o "$out/obj/inkling-gguf.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-safetensors.c" -o "$out/obj/inkling-safetensors.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-image-io.c" -o "$out/obj/psionic-image-io.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-vision.c" -o "$out/obj/inkling-vision.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/inkling-vision-serve.c" -o "$out/obj/inkling-vision-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/l3-cache.c" -o "$out/obj/l3-cache.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-metal.c" -o "$out/obj/inkling-metal.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/json-schema.c" -o "$out/obj/json-schema.o" & pids+=($!)
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/batch-scheduler.c" -o "$out/obj/batch-scheduler.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-prefix-pool.c" -o "$out/obj/psionic-prefix-pool.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -Werror -c "$here/psionic-http-serve.c" -o "$out/obj/psionic-http-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -DINKLING_HAS_BATCH_SCHEDULER=1 -c "$here/inkling-serve.c" -o "$out/obj/inkling-serve.o" & pids+=($!)
/usr/bin/clang -std=c11 "${cflags[@]}" -c "$here/inkling-cli.c" -o "$out/obj/inkling-cli.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

pids=()
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "$out/obj/metal-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/psionic-image-io.o" "$out/obj/inkling-vision.o" "$out/obj/inkling-vision-serve.o" "$out/obj/inkling-metal.o" "$out/obj/json-schema.o" "$out/obj/batch-coax.o" "$out/obj/batch-scheduler.o" "$out/obj/psionic-prefix-pool.o" "$out/obj/psionic-http-serve.o" "$out/obj/l3-cache.o" "$out/obj/inkling-serve.o" \
  -framework Metal -framework Foundation -framework Accelerate -lm -lpthread -o "$out/psionic-inkling-serve" & pids+=($!)
/usr/bin/clang -mmacosx-version-min=14.0 -O2 \
  "$out/obj/metal-host.o" "$out/obj/inkling-gguf.o" "$out/obj/inkling-safetensors.o" "$out/obj/inkling-metal.o" "$out/obj/json-schema.o" "$out/obj/l3-cache.o" "$out/obj/inkling-cli.o" \
  -framework Metal -framework Foundation -framework Accelerate -lm -lpthread -o "$out/psionic-inkling-cli" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

echo "built $out/psionic-inkling-serve, $out/psionic-inkling-cli, and $out/inkling-kernels.metal"
