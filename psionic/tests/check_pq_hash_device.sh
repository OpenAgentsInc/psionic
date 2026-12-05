#!/usr/bin/env bash
# Post-Quantum u32 Batch SHA-256 WOTS+/FORS Subtree Kernels on Metal 4 & CUDA:
# - Runs compile-time/native #test checks on pq-sha256-kernels.coax and pq-sha256-plan.coax
# - Emits both Apple Metal 4 (.metal, validated with metal -std=metal4.0) and NVIDIA CUDA (.cu)
# - Compiles pq-hash-metal.c, pq-hash-cuda.c, and pq_hash_device.c with -Wall -Wextra -Werror
# - Executes live GPU SLH-DSA-SHA2-128s signing + 64-witness ConnectBlock SHRINCS batch verify
#   and verifies bit-for-bit parity against CPU slh_sign_det and shrincs_verify.
# Firm reason: 5 (thin wrapper: invokes coax test/metal-compute/cuda/c, clang, and pq-hash-device; holds no logic)
# Usage: psionic/tests/check_pq_hash_device.sh [--mutate]
set -euo pipefail
cd "$(dirname "$0")/../.."
coax=${COAX:-$PWD/coax/bin/coax}
out=$(mktemp -d "${TMPDIR:-/tmp}/psionic-pq-hash-device.XXXXXX")
trap 'rm -rf "$out"' EXIT

"$coax" test psionic/lib/device/pq-sha256-kernels.coax --library
"$coax" test psionic/lib/device/pq-sha256-kernels.coax --library --release
"$coax" test psionic/lib/device/pq-sha256-plan.coax --library --only "pq-sha256"
"$coax" test psionic/lib/device/pq-sha256-plan.coax --library --release --only "pq-sha256"

"$coax" metal-compute psionic/lib/device/pq-sha256-kernels.coax --release > "$out/pq-sha256-kernels.metal"
"$coax" cuda psionic/lib/device/pq-sha256-kernels.coax --release > "$out/pq-sha256-kernels.cu"

if [[ "$(uname -s)" == "Darwin" ]] && xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$out/pq-sha256-kernels.metal"
fi

"$coax" c psionic/tests/pq_hash_device_exports.coax --library --release --header "$out/pq-sha256-plan.h" > "$out/pq-sha256-plan.c"

cflags=(-std=c11 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-function -Wno-unused-parameter -Wno-missing-field-initializers -Wno-misleading-indentation)

if [[ "$(uname -s)" == "Darwin" ]]; then
  /usr/bin/clang -fobjc-arc -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror -Ipsionic/platform -c psionic/platform/metal-host.m -o "$out/metal-host.o"
  /usr/bin/clang "${cflags[@]}" -mmacosx-version-min=15.0 -I"$out" -Ipsionic/platform -c "$out/pq-sha256-plan.c" -o "$out/pq-sha256-plan.o"
  /usr/bin/clang "${cflags[@]}" -mmacosx-version-min=15.0 -I"$out" -Ipsionic/platform -c psionic/platform/cuda-host.c -o "$out/cuda-host.o"
  /usr/bin/clang "${cflags[@]}" -mmacosx-version-min=15.0 -I"$out" -Ipsionic/platform -c psionic/platform/pq-hash-cuda.c -o "$out/pq-hash-cuda.o"
  /usr/bin/clang "${cflags[@]}" -mmacosx-version-min=15.0 -I"$out" -Ipsionic/platform -c psionic/platform/pq-hash-metal.c -o "$out/pq-hash-metal.o"
  /usr/bin/clang "${cflags[@]}" -mmacosx-version-min=15.0 -I"$out" -Ipsionic/platform -c psionic/tests/pq_hash_device.c -o "$out/pq_hash_device.o"
  /usr/bin/clang -mmacosx-version-min=15.0 -O3 \
    "$out/pq_hash_device.o" "$out/pq-hash-metal.o" "$out/pq-hash-cuda.o" "$out/pq-sha256-plan.o" "$out/metal-host.o" "$out/cuda-host.o" \
    -framework Metal -framework Foundation -ldl -lm -lpthread -o "$out/pq-hash-device"
else
  "${COAX_CC:-cc}" "${cflags[@]}" -I"$out" -Ipsionic/platform \
    "$out/pq-sha256-plan.c" psionic/platform/cuda-host.c psionic/platform/pq-hash-cuda.c psionic/tests/pq_hash_device.c \
    -ldl -lm -lpthread -o "$out/pq-hash-device"
fi

timeout 60 "$out/pq-hash-device" "$out/pq-sha256-kernels.metal" "$out/pq-sha256-kernels.cu"

if [[ ${1-} == --mutate ]]; then
  COAX_JOBS_LOAD=36 "$coax" mutate psionic/lib/device/pq-sha256-kernels.coax --root-only --native --library
  COAX_JOBS_LOAD=36 "$coax" mutate psionic/lib/device/pq-sha256-plan.coax --root-only --native --library
fi
