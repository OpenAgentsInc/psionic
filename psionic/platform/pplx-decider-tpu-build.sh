#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-pplx-decider-tpu linking #authority pplx-decider-admit.coax, shard-plan.coax, pplx-decider-graph.coax, zealot-distill-graph.coax, zealot-cartridge-graph.coax, and C11 PJRT host).
set -euo pipefail

cd "$(dirname "$0")/../.."
. psionic/platform/coax-notes-gate.sh
out="${1:-/tmp/psionic-pplx-decider-tpu-build}"
coax="${COAX:-$PWD/coax/bin/coax}"
coax_lib="${COAX_LIB:-$PWD/coax/lib}"
cc_bin="${CC:-cc}"
cxx_bin="${CXX:-c++}"

mkdir -p "$out/obj"

echo "[1/4] Emitting #authority Coax C library (pplx-decider + shard-plan + zealot bridge)..."
psionic_coax_emit "$out/pplx-decider-tpu.notes.jsonl" "$coax" c psionic/lib/tpu/pplx-decider-graph.coax \
  --pkg "coax=$coax_lib" --run-steps 250000000 --library --release \
  --header "$out/pplx-decider-tpu.h" > "$out/pplx-decider-tpu.c"

psionic_coax_trust "$out/psionic-pplx-decider-tpu.trust.json" "$coax" --pkg "coax=$coax_lib" --library -- \
  psionic/lib/pplx-decider.coax \
  psionic/lib/pplx-locate.coax \
  psionic/lib/tpu/shard-plan.coax \
  psionic/lib/tpu/pplx-decider-admit.coax \
  psionic/lib/post-train/zealot-distill.coax \
  psionic/lib/tpu/zealot-train-admit.coax \
  psionic/lib/tpu/zealot-cartridge-admit.coax

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "Emitted $out/pplx-decider-tpu.{c,h} and $out/psionic-pplx-decider-tpu.trust.json"
  exit 0
fi

compat_objs=()
compat_ldflags=()
mock_ext="so"
mock_flags="-shared -fPIC"
if [[ "$(uname -s)" == "Darwin" ]]; then
  mock_ext="dylib"
  mock_flags="-dynamiclib"
elif [[ "$(uname -s)" == "Linux" ]]; then
  cc_bin="${CC:-gcc}"
  cxx_bin="${CXX:-g++}"
  "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -Werror \
    -c psionic/platform/linux-glibc-compat.c -o "$out/obj/linux-glibc-compat.o"
  compat_objs+=("$out/obj/linux-glibc-compat.o")
  compat_ldflags+=(-static-libstdc++ -static-libgcc -Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi

echo "[2/4] Compiling Coax library, PJRT host, GCS peer, and pplx-decider-tpu.cc..."
"$cc_bin" -std=c11 -O3 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unknown-pragmas \
  -I"$out" -Ipsionic/platform -c "$out/pplx-decider-tpu.c" -o "$out/obj/pplx-decider-tpu-coax.o"
"$cc_bin" -std=c11 -O2 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -I"$out" -Ipsionic/platform -c psionic/platform/tpu-host.c -o "$out/obj/tpu-host.o"
"$cc_bin" -std=c11 -O2 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -I"$out" -Ipsionic/platform -c psionic/platform/tpu-gcs-peer.c -o "$out/obj/tpu-gcs-peer.o"
"$cxx_bin" -std=c++14 -O3 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -I"$out" -Ipsionic/platform -c psionic/platform/pplx-decider-tpu.cc -o "$out/obj/pplx-decider-tpu.o"

echo "[3/4] Building mock OpenXLA PJRT plugin ($out/libtpu_mock.$mock_ext) for --self-test-mock..."
"$cc_bin" -std=c11 -O2 -g $mock_flags -Wall -Wextra -Werror -Wno-unused-parameter \
  -Ipsionic/platform psionic/tests/tpu_mock_pjrt.c -o "$out/libtpu_mock.$mock_ext"

echo "[4/4] Linking $out/psionic-pplx-decider-tpu..."
rm -f "$out/psionic-pplx-decider-tpu"
"$cxx_bin" -O3 -g \
  "$out/obj/pplx-decider-tpu.o" \
  "$out/obj/pplx-decider-tpu-coax.o" \
  "$out/obj/tpu-host.o" \
  "$out/obj/tpu-gcs-peer.o" \
  "${compat_objs[@]}" \
  "${compat_ldflags[@]}" -lpthread -ldl -lm \
  -o "$out/psionic-pplx-decider-tpu"
echo "Built $out/psionic-pplx-decider-tpu"
