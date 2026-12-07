#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax lib, and cc for Linux/Windows NVIDIA CUDA; holds no product logic)
# Emits cohere-asr-kernels-cuda.cu (and compiles cohere-asr-coax.o) from pure-Coax sources.
# Usage: psionic/platform/transcribe-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"

coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  for cand in "$repo" "$repo/vendor/coax" "$repo/.." "$repo/../.."; do
    if [[ -x "$cand/coax/bin/coax" ]]; then
      coax="$(cd "$cand" && pwd -P)/coax/bin/coax"
      break
    fi
  done
fi
[[ -x "$coax" ]] || { echo "transcribe-cuda-build.sh: coax not found" >&2; exit 1; }

coax_lib="${COAX_LIB_DIR:-}"
if [[ -z "$coax_lib" ]]; then
  for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
    if [[ -d "$d" ]]; then
      coax_lib="$(cd "$d" && pwd -P)"
      break
    fi
  done
fi
coax_pkg=(--pkg "coax=$coax_lib")

out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

"$coax" cuda "$repo/psionic/lib/cohere-asr/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/cohere-asr-kernels-cuda.cu"
"$coax" header "$repo/psionic/lib/cohere-asr/bundle.coax" "${coax_pkg[@]}" > "$out/obj/cohere-asr-coax.h"
echo "Emitted CUDA kernels: $out/cohere-asr-kernels-cuda.cu"
