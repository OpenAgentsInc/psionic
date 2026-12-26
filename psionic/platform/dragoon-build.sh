#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-dragoon-serve: emits #authority C/header
# from dragoon-coax.coax and compiles multithreaded AVX-VNNI/AVX2/NEON DQ8V0001 causal server).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"

COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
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

  if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
    psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
      "$REPO_ROOT/psionic/lib/dragoon-dq8.coax" \
      "$REPO_ROOT/psionic/lib/zealot-bpe.coax"
  fi
fi

CC="${CC:-cc}"
"$CC" -std=c11 -O3 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/dragoon-coax.c" -o "$OUT_DIR/dragoon-coax.o"

if [ "$(uname -s)" = "Darwin" ]; then
  echo "[2/3] Compiling Apple Silicon ARM64 NEON + GCD DQ8V0001 runtime..."
  "$CC" -std=c11 -O3 -mcpu=native -D_DARWIN_C_SOURCE -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/dragoon-serve.c" -o "$OUT_DIR/dragoon-serve.o"
  echo "[3/3] Linking $OUT_BIN..."
  "$CC" -O3 "$OUT_DIR/dragoon-serve.o" "$OUT_DIR/dragoon-coax.o" \
    -lm -lpthread -o "$OUT_BIN"
  codesign --force --sign - "$OUT_BIN" 2>/dev/null || true
else
  echo "[2/3] Compiling Linux x86_64 AVX-VNNI/AVX2 + OpenMP DQ8V0001 runtime..."
  "$CC" -std=gnu11 -O3 -march=native -fopenmp -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/dragoon-serve.c" -o "$OUT_DIR/dragoon-serve.o"
  echo "[3/3] Linking $OUT_BIN..."
  "$CC" -O3 -march=native -fopenmp "$OUT_DIR/dragoon-serve.o" "$OUT_DIR/dragoon-coax.o" \
    -lm -lpthread -o "$OUT_BIN"
fi

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"
