#!/usr/bin/env bash
# Firm reason: 5 (build script for psionic-decision-serve linking #authority nemotron-decision.coax + Metal/CUDA/CPU host).
set -euo pipefail

cd "$(dirname "$0")/../.."
. psionic/platform/coax-notes-gate.sh
out="${1:-/tmp/psionic-decision-build}"
coax="${COAX:-$PWD/coax/bin/coax}"
cc_bin="${CC:-cc}"

mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/nemotron-decision.c" && -s "$out/nemotron-decision.h" && -s "$out/obj/serve-boundary.c" && -s "$out/obj/serve-boundary.h" && -s "$out/psionic-decision-serve.seccomp.h" ]] || {
    echo "decision-build.sh: COAX=skip requires pre-emitted $out/nemotron-decision.{c,h}, $out/obj/serve-boundary.{c,h}, and $out/psionic-decision-serve.seccomp.h" >&2
    exit 1
  }
else
  echo "[1/4] Emitting #authority Coax C library (nemotron-decision.coax + serve-boundary.coax)..."
  psionic_coax_emit "$out/nemotron-decision.notes.jsonl" "$coax" c psionic/lib/nemotron-decision.coax --library --release \
    --header "$out/nemotron-decision.h" > "$out/nemotron-decision.c"
  psionic_coax_sandbox "$out" "psionic-decision-serve" "$coax" --pkg coax=coax/lib --library -- psionic/lib/nemotron-decision.coax
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "Emitted $out/nemotron-decision.{c,h} and $out/psionic-decision-serve.{trust.json,sandbox.json,seccomp.h,sb}"
  exit 0
fi

common=(-std=c11 -O3 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unknown-pragmas -I"$out" -I"$out/obj" -Ipsionic/platform)
"$cc_bin" "${common[@]}" -c "$out/nemotron-decision.c" -o "$out/obj/nemotron-decision.o"
"$cc_bin" -std=c11 -O3 -g -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o"
"$cc_bin" "${common[@]}" -c psionic/platform/parent-watch.c -o "$out/obj/parent-watch.o"

if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "[2/4] Syntax-checking decision-metal.metal with xcrun metal (Metal 3.1 + Metal 4.0)..."
  xcrun metal -fsyntax-only psionic/platform/decision-metal.metal
  xcrun metal -std=metal4.0 -fsyntax-only psionic/platform/decision-metal.metal 2>/dev/null || true
  cp psionic/platform/decision-metal.metal "$out/decision-metal.metal"

  echo "[3/4] Compiling Apple Silicon Metal host + decision-serve.c..."
  "$cc_bin" -fobjc-arc -mmacosx-version-min=15.0 -O3 -g -Wall -Wextra -Werror \
    -Ipsionic/platform -c psionic/platform/decision-metal-host.m -o "$out/obj/decision-metal-host.o"
  "$cc_bin" "${common[@]}" -DPSIONIC_DECISION_METAL \
    -DPSIONIC_SANDBOX_HEADER=\"psionic-decision-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 \
    -c psionic/platform/decision-serve.c -o "$out/obj/decision-serve.o"

  echo "[4/4] Linking $out/psionic-decision-serve..."
  rm -f "$out/psionic-decision-serve"
  "$cc_bin" -O3 -g \
    "$out/obj/decision-serve.o" "$out/obj/decision-metal-host.o" "$out/obj/nemotron-decision.o" "$out/obj/serve-boundary.o" "$out/obj/parent-watch.o" \
    -framework Metal -framework Foundation -lm -lpthread -o "$out/psionic-decision-serve"
  codesign --force --sign - "$out/psionic-decision-serve" 2>/dev/null || true
else
  echo "[2/4] Compiling NVIDIA CUDA host + decision-serve.c (Linux CPU/CUDA)..."
  compat_objs=()
  compat_ldflags=()
  if [[ "$(uname -s)" == "Linux" ]]; then
    "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O3 -g -Wall -Wextra -Werror \
      -c psionic/platform/linux-glibc-compat.c -o "$out/obj/linux-glibc-compat.o"
    compat_objs+=("$out/obj/linux-glibc-compat.o")
    compat_ldflags+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
  "$cc_bin" "${common[@]}" -c psionic/platform/decision-cuda-host.c -o "$out/obj/decision-cuda-host.o"
  "$cc_bin" "${common[@]}" -DPSIONIC_DECISION_CUDA \
    -DPSIONIC_SANDBOX_HEADER=\"psionic-decision-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 \
    -c psionic/platform/decision-serve.c -o "$out/obj/decision-serve.o"
  echo "[3/4] Linking $out/psionic-decision-serve..."
  "$cc_bin" -O3 -g \
    "$out/obj/decision-serve.o" "$out/obj/decision-cuda-host.o" "$out/obj/nemotron-decision.o" "$out/obj/serve-boundary.o" "$out/obj/parent-watch.o" "${compat_objs[@]}" \
    "${compat_ldflags[@]}" -ldl -lm -lpthread -o "$out/psionic-decision-serve"
fi

echo "Built: $out/psionic-decision-serve"
