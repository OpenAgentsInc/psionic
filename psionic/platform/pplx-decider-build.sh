#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-pplx-decider-serve linking #authority pplx-decider.coax + pplx-locate.coax + Accelerate/OpenMP host).
set -euo pipefail

cd "$(dirname "$0")/../.."
. psionic/platform/coax-notes-gate.sh
out="${1:-/tmp/psionic-pplx-decider-build}"
coax="${COAX:-$PWD/coax/bin/coax}"
cc_bin="${CC:-cc}"

mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/pplx-locate.c" && -s "$out/pplx-locate.h" ]] || {
    echo "pplx-decider-build.sh: COAX=skip requires pre-emitted $out/pplx-locate.{c,h}" >&2
    exit 1
  }
else
  echo "[1/3] Emitting #authority Coax C library (pplx-decider.coax + pplx-locate.coax)..."
  psionic_coax_emit "$out/pplx-locate.notes.jsonl" "$coax" c psionic/lib/pplx-locate.coax --library --release \
    --header "$out/pplx-locate.h" > "$out/pplx-locate.c"
  psionic_coax_trust "$out/psionic-pplx-decider-serve.trust.json" "$coax" --pkg coax=coax/lib --library -- \
    psionic/lib/pplx-decider.coax psionic/lib/pplx-locate.coax
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "Emitted $out/pplx-locate.{c,h} and $out/psionic-pplx-decider-serve.trust.json"
  exit 0
fi

common=(-std=c11 -O3 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unknown-pragmas -I"$out" -Ipsionic/platform)

echo "[2/3] Compiling #authority Coax C library + pplx-decider-serve.c..."
"$cc_bin" "${common[@]}" -c "$out/pplx-locate.c" -o "$out/obj/pplx-locate.o"

extra_cflags=()
extra_ldflags=(-lm -lpthread)
if [[ "$(uname -s)" == "Darwin" ]]; then
  extra_ldflags+=(-framework Accelerate)
else
  extra_cflags+=(-fopenmp)
  extra_ldflags+=(-fopenmp)
fi

"$cc_bin" "${common[@]}" "${extra_cflags[@]+"${extra_cflags[@]}"}" \
  -c psionic/platform/pplx-decider-serve.c -o "$out/obj/pplx-decider-serve.o"

echo "[3/3] Linking $out/psionic-pplx-decider-serve..."
rm -f "$out/psionic-pplx-decider-serve"
"$cc_bin" -O3 -g "$out/obj/pplx-decider-serve.o" "$out/obj/pplx-locate.o" \
  "${extra_ldflags[@]}" -o "$out/psionic-pplx-decider-serve"
if [[ "$(uname -s)" == "Darwin" ]]; then
  codesign --force --sign - "$out/psionic-pplx-decider-serve" 2>/dev/null || true
fi
echo "Built $out/psionic-pplx-decider-serve"
