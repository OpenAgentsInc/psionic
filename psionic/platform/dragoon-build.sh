#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-dragoon-serve: emits #authority C/header
# and pure-Coax CUDA kernels from dragoon-coax.coax, compiling CUDA/AVX-VNNI/AVX2/NEON DQ8V0001 server).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"

COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
if [ ! -x "$COAX_BIN" ] && [ -x "$REPO_ROOT/coax/bin/coax" ]; then
  COAX_BIN="$REPO_ROOT/coax/bin/coax"
fi
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
if [ ! -d "$COAX_LIB" ] && [ -d "$REPO_ROOT/coax/lib" ]; then
  COAX_LIB="$REPO_ROOT/coax/lib"
fi
OUT_DIR="${1:-${OUT_DIR:-$REPO_ROOT/build/dragoon-serve}}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/psionic-dragoon-serve}"

mkdir -p "$OUT_DIR"

if [ "${COAX_SKIP:-0}" != "1" ]; then
  if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/dragoon-coax.c" ] || [ ! -s "$OUT_DIR/dragoon-coax.notes.jsonl" ]; then
    echo "[1/3] Emitting #authority C + header from dragoon-coax.coax..."
    psionic_coax_emit "$OUT_DIR/dragoon-coax.notes.jsonl" "$COAX_BIN" c "$SCRIPT_DIR/dragoon-coax.coax" \
      --pkg "coax=$COAX_LIB" \
      --run-steps 100000000 \
      --release --library \
      --header "$OUT_DIR/dragoon-coax.h" \
      > "$OUT_DIR/dragoon-coax.c"
  fi

  if [ "$(uname -s)" = "Darwin" ]; then
    echo "[1b/3] Syntax-checking dragoon-metal.metal (Metal 3.1 + Metal 4.0) & generating header..."
    xcrun metal -fsyntax-only "$SCRIPT_DIR/dragoon-metal.metal"
    xcrun metal -std=metal4.0 -fsyntax-only "$SCRIPT_DIR/dragoon-metal.metal" 2>/dev/null || true
    {
      printf 'static const unsigned char DG_METAL_KERNEL_SRC[] = {\n'
      od -An -tx1 -v "$SCRIPT_DIR/dragoon-metal.metal" | awk '{for(i=1;i<=NF;i++) printf "0x%s,", $i; if(NF>0) printf "\n"}'
      printf '0x00\n};\n'
      printf 'static const size_t DG_METAL_KERNEL_SRC_LEN = sizeof(DG_METAL_KERNEL_SRC) - 1U;\n'
    } > "$OUT_DIR/dragoon-metal-gen.h"
  else
    if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_DIR/dragoon-cuda-gen.h" ] || [ ! -s "$OUT_DIR/dragoon-cuda.notes.jsonl" ]; then
      echo "[1b/3] Emitting pure-Coax CUDA kernels from dragoon-coax.coax..."
      awk 'BEGIN{p=0; print "#load \"@coax/compute/mma.coax\";"} /^\/\/ @DRAGOON_CUDA_BEGIN/{p=1; next} /^\/\/ @DRAGOON_CUDA_END/{p=0; next} p{print}' \
        "$SCRIPT_DIR/dragoon-coax.coax" > "$OUT_DIR/dragoon-cuda-kernels.coax"
      psionic_coax_emit "$OUT_DIR/dragoon-cuda.notes.jsonl" "$COAX_BIN" cuda "$OUT_DIR/dragoon-cuda-kernels.coax" \
        --pkg "coax=$COAX_LIB" \
        --release > "$OUT_DIR/dragoon-cuda.cu"
      {
        printf 'static const unsigned char DG_CUDA_KERNEL_SRC[] = {\n'
        od -An -tx1 -v "$OUT_DIR/dragoon-cuda.cu" | awk '{for(i=1;i<=NF;i++) printf "0x%s,", $i; if(NF>0) printf "\n"}'
        printf '0x00\n};\n'
        printf 'static const size_t DG_CUDA_KERNEL_SRC_LEN = sizeof(DG_CUDA_KERNEL_SRC) - 1U;\n'
      } > "$OUT_DIR/dragoon-cuda-gen.h"
    fi
  fi

  if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
    psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
      "$REPO_ROOT/psionic/lib/dragoon-dq8.coax" \
      "$REPO_ROOT/psionic/lib/zealot-bpe.coax"
  fi
fi

CC="${CC:-cc}"
"$CC" -std=c11 -O3 -Wno-unused-function -Wno-unused-variable -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  -c "$OUT_DIR/dragoon-coax.c" -o "$OUT_DIR/dragoon-coax.o"

if [ "$(uname -s)" = "Darwin" ]; then
  echo "[2/3] Compiling Apple Silicon Metal 4/3.1 W8A8 + ARM64 NEON DQ8V0001 runtime..."
  "$CC" -fobjc-arc -mmacosx-version-min=15.0 -O3 -mcpu=native -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/dragoon-metal-host.m" -o "$OUT_DIR/dragoon-metal-host.o"
  "$CC" -std=c11 -O3 -mcpu=native -D_DARWIN_C_SOURCE -DDG_ENABLE_METAL=1 -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/dragoon-serve.c" -o "$OUT_DIR/dragoon-serve.o"
  echo "[3/3] Linking $OUT_BIN..."
  "$CC" -O3 "$OUT_DIR/dragoon-serve.o" "$OUT_DIR/dragoon-metal-host.o" "$OUT_DIR/dragoon-coax.o" \
    -framework Metal -framework Foundation -lm -lpthread -o "$OUT_BIN"
  codesign --force --sign - "$OUT_BIN" 2>/dev/null || true
else
  echo "[2/3] Compiling Linux x86_64 CUDA + AVX-VNNI/AVX2 + OpenMP DQ8V0001 runtime..."
  "$CC" -std=gnu11 -O3 -march=native -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/cuda-host.c" -o "$OUT_DIR/cuda-host.o"
  "$CC" -std=gnu11 -O3 -march=native -fopenmp -DDG_ENABLE_CUDA=1 -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/dragoon-serve.c" -o "$OUT_DIR/dragoon-serve.o"
  echo "[3/3] Linking $OUT_BIN..."
  "$CC" -O3 -march=native -fopenmp "$OUT_DIR/dragoon-serve.o" "$OUT_DIR/dragoon-coax.o" "$OUT_DIR/cuda-host.o" \
    -ldl -lm -lpthread -o "$OUT_BIN"
fi

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"
