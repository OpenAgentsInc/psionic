#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax lib, and cc for Linux/Windows NVIDIA CUDA; holds no product logic)
# Builds the native Psionic NVIDIA CUDA runtime for Cohere Transcribe 2 (Nano 450M & 2B):
#   - cohere-asr-kernels-cuda.cu (emitted from psionic/lib/cohere-asr/kernels-cuda.coax)
#   - psionic-transcribe-serve   (local HTTP /v1/transcribe + /v1/audio/transcriptions sidecar)
#   - libpsionic-cohere-asr.a    (embeddable C library)
# Usage: psionic/platform/transcribe-cuda-build.sh [OUT_DIR]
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

pids=()
psionic_coax_emit "$out/cohere-asr-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/cohere-asr/kernels-cuda.coax" "${coax_pkg[@]}" --release > "$out/cohere-asr-kernels-cuda.cu" & pids+=($!)
psionic_coax_emit "$out/cohere-asr-coax.notes.jsonl" "$coax" lib "$repo/psionic/lib/cohere-asr/bundle.coax" "${coax_pkg[@]}" --release -o "$out/obj/cohere-asr-coax.o" & pids+=($!)
psionic_coax_header "$coax" "$repo/psionic/lib/cohere-asr/bundle.coax" "${coax_pkg[@]}" > "$out/obj/cohere-asr-coax.h" & pids+=($!)
psionic_coax_trust "$out/psionic-transcribe-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- "$repo/psionic/lib/cohere-asr/bundle.coax" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

if [[ "$(uname -s)" != "Darwin" ]]; then
  cc_bin="${CC:-cc}"
  compat_objs=()
  compat_ldflags=()
  if [[ "$(uname -s)" == "Linux" ]]; then
    "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
    compat_objs+=("$out/obj/linux-glibc-compat.o")
    compat_ldflags+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
  pids=()
  "$cc_bin" -std=c11 -O3 -c "$here/cuda-host.c" -o "$out/obj/cohere-cuda-host.o" -I"$here" & pids+=($!)
  "$cc_bin" -std=c11 -O3 -c "$here/pm-cuda-shim.c" -o "$out/obj/cohere-pm-cuda-shim.o" -I"$here" & pids+=($!)
  "$cc_bin" -std=c11 -O3 -DPSIONIC_COHERE_CUDA=1 -D_GNU_SOURCE -c "$here/cohere-asr.c" -o "$out/obj/cohere-asr.o" \
    -I"$out/obj" -I"$here" -Wno-unused-function -Wno-unused-parameter & pids+=($!)
  "$cc_bin" -std=c11 -O3 -DPSIONIC_COHERE_CUDA=1 -D_GNU_SOURCE -c "$here/transcribe-serve.c" -o "$out/obj/transcribe-serve.o" \
    -I"$out/obj" -I"$here" -Wno-unused-function -Wno-unused-parameter & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  rm -f "$out/libpsionic-cohere-asr.a"
  ar rcs "$out/libpsionic-cohere-asr.a" \
    "$out/obj/cohere-asr.o" "$out/obj/cohere-asr-coax.o" "$out/obj/cohere-cuda-host.o" "$out/obj/cohere-pm-cuda-shim.o" "${compat_objs[@]}"

  "$cc_bin" -O3 "$out/obj/transcribe-serve.o" "$out/libpsionic-cohere-asr.a" "${compat_objs[@]}" \
    "${compat_ldflags[@]}" -ldl -lm -lpthread \
    -o "$out/psionic-transcribe-serve"

  echo "Built (Linux CUDA): $out/psionic-transcribe-serve and $out/cohere-asr-kernels-cuda.cu"
else
  echo "Emitted CUDA kernels: $out/cohere-asr-kernels-cuda.cu"
fi
