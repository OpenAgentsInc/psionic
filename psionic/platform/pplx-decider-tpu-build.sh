#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-pplx-decider-tpu linking #authority pplx-decider-admit.coax + pplx-decider-graph.coax).
set -euo pipefail

cd "$(dirname "$0")/../.."
. psionic/platform/coax-notes-gate.sh
out="${1:-/tmp/psionic-pplx-decider-tpu-build}"
coax="${COAX:-$PWD/coax/bin/coax}"
cc_bin="${CC:-cc}"
cxx_bin="${CXX:-c++}"

mkdir -p "$out/obj"

echo "[1/3] Emitting #authority Coax C library (pplx-decider-admit.coax + pplx-decider-graph.coax)..."
psionic_coax_emit "$out/pplx-decider-tpu.notes.jsonl" "$coax" c psionic/lib/tpu/pplx-decider-graph.coax --library --release \
  --header "$out/pplx-decider-tpu.h" > "$out/pplx-decider-tpu.c"
psionic_coax_trust "$out/psionic-pplx-decider-tpu.trust.json" "$coax" --pkg coax=coax/lib --library -- \
  psionic/lib/pplx-decider.coax psionic/lib/pplx-locate.coax psionic/lib/tpu/pplx-decider-admit.coax

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "Emitted $out/pplx-decider-tpu.{c,h} and $out/psionic-pplx-decider-tpu.trust.json"
  exit 0
fi

echo "[2/3] Compiling Coax StableHLO library + pplx-decider-tpu.cc..."
"$cc_bin" -std=c11 -O3 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unknown-pragmas \
  -I"$out" -c "$out/pplx-decider-tpu.c" -o "$out/obj/pplx-decider-tpu-coax.o"
"$cxx_bin" -std=c++14 -O3 -g -Wall -Wextra -Werror -I"$out" \
  -c psionic/platform/pplx-decider-tpu.cc -o "$out/obj/pplx-decider-tpu.o"

echo "[3/3] Linking $out/psionic-pplx-decider-tpu..."
rm -f "$out/psionic-pplx-decider-tpu"
"$cxx_bin" -O3 -g "$out/obj/pplx-decider-tpu.o" "$out/obj/pplx-decider-tpu-coax.o" -lm -o "$out/psionic-pplx-decider-tpu"
echo "Built $out/psionic-pplx-decider-tpu"
