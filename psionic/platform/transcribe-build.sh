#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute, coax lib, and clang; holds no product logic)
# Builds the native Psionic Apple Metal runtime for Cohere Transcribe 2 (Nano 450M & 2B):
#   - cohere-asr-kernels.metal  (emitted from psionic/lib/cohere-asr/kernels.coax)
#   - psionic-transcribe-serve  (local HTTP /v1/audio/transcriptions sidecar + --transcribe CLI)
#   - libpsionic-cohere-asr.a   (embeddable C library for apps/cli/transcribe & dictate)
# Usage: psionic/platform/transcribe-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
if [[ -z "$coax" ]]; then
  for cand in "$repo" "$repo/vendor/coax" "$repo/.." "$repo/../.."; do
    if [[ -x "$cand/coax/bin/coax" ]]; then
      coax="$(cd "$cand" && pwd -P)/coax/bin/coax"
      break
    fi
  done
fi
[[ -x "$coax" ]] || { echo "transcribe-build.sh: coax not found (run coax/build.sh or set COAX)" >&2; exit 1; }

coax_lib="${COAX_LIB_DIR:-}"
if [[ -z "$coax_lib" ]]; then
  for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
    if [[ -d "$d" ]]; then
      coax_lib="$(cd "$d" && pwd -P)"
      break
    fi
  done
fi
[[ -d "$coax_lib" ]] || { echo "transcribe-build.sh: coax/lib not found" >&2; exit 1; }
coax_pkg=(--pkg "coax=$coax_lib")

out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

# 1. Emit Metal compute kernels + pure-Coax frontend/alignment C library in parallel
pids=()
{ printf '#pragma METAL fp contract(fast)\n'; psionic_coax_emit "$out/cohere-asr-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/cohere-asr/kernels.coax" "${coax_pkg[@]}" --release; } > "$out/cohere-asr-kernels.metal" & pids+=($!)
psionic_coax_emit "$out/cohere-asr-coax.notes.jsonl" "$coax" lib "$repo/psionic/lib/cohere-asr/bundle.coax" "${coax_pkg[@]}" --release -o "$out/obj/cohere-asr-coax.o" & pids+=($!)
psionic_coax_header "$coax" "$repo/psionic/lib/cohere-asr/bundle.coax" "${coax_pkg[@]}" > "$out/obj/cohere-asr-coax.h" & pids+=($!)
psionic_coax_trust "$out/psionic-transcribe-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- "$repo/psionic/lib/cohere-asr/bundle.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

# 2. Compile Objective-C Metal host + C11 runtime + HTTP/CLI server
clang -fobjc-arc -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" \
  -c "$repo/psionic/platform/metal-host.m" -o "$out/obj/cohere-metal-host.o" \
  -I"$repo/psionic/platform" -Wno-unused-function

clang -std=c11 -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" \
  -c "$repo/psionic/platform/cohere-asr.c" -o "$out/obj/cohere-asr.o" \
  -I"$out/obj" -I"$repo/psionic/platform" -Wno-unused-function -Wno-unused-parameter

clang -std=c11 -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" \
  -c "$repo/psionic/platform/transcribe-serve.c" -o "$out/obj/transcribe-serve.o" \
  -I"$out/obj" -I"$repo/psionic/platform" -Wno-unused-function -Wno-unused-parameter

# 3. Archive static library and link psionic-transcribe-serve
rm -f "$out/libpsionic-cohere-asr.a"
ar rcs "$out/libpsionic-cohere-asr.a" \
  "$out/obj/cohere-asr.o" "$out/obj/cohere-asr-coax.o" "$out/obj/cohere-metal-host.o"

clang -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" \
  "$out/obj/transcribe-serve.o" "$out/libpsionic-cohere-asr.a" \
  -framework Metal -framework Foundation -lm -lpthread \
  -o "$out/psionic-transcribe-serve"

echo "Built: $out/psionic-transcribe-serve and $out/cohere-asr-kernels.metal"
