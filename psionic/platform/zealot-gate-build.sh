#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-zealot-gate-serve: emits #authority C/header
# from zealot-gate-coax.coax, syntax-checks Metal 3.1/4.0 shaders, and links Metal/CoreML/NEON host).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"

COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
OUT_DIR="${1:-${OUT_DIR:-$REPO_ROOT/build/zealot-gate-serve}}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/psionic-zealot-gate-serve}"

mkdir -p "$OUT_DIR"

if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/zealot-gate-coax.c" ] || [ ! -s "$OUT_DIR/zealot-gate-coax.notes.jsonl" ]; then
  echo "[1/4] Emitting #authority C + header from zealot-gate-coax.coax..."
  psionic_coax_emit "$OUT_DIR/zealot-gate-coax.notes.jsonl" "$COAX_BIN" c "$SCRIPT_DIR/zealot-gate-coax.coax" \
    --pkg "coax=$COAX_LIB" \
    --run-steps 100000000 \
    --release --library \
    --header "$OUT_DIR/zealot-gate-coax.h" \
    > "$OUT_DIR/zealot-gate-coax.c"
fi

if [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
  psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
    "$REPO_ROOT/psionic/lib/zealot-encoder.coax" \
    "$REPO_ROOT/psionic/lib/zealot-bpe.coax" \
    "$REPO_ROOT/psionic/lib/zealot-cartridge.coax" \
    "$REPO_ROOT/psionic/lib/post-train/zealot-distill.coax"
fi

CC="${CC:-cc}"
"$CC" -std=c11 -O3 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/zealot-gate-coax.c" -o "$OUT_DIR/zealot-gate-coax.o"

if [ "$(uname -s)" = "Darwin" ]; then
  echo "[2/4] Syntax-checking zealot-gate-metal.metal (Metal 3.1 + Metal 4.0)..."
  xcrun metal -fsyntax-only "$SCRIPT_DIR/zealot-gate-metal.metal"
  xcrun metal -std=metal4.0 -fsyntax-only "$SCRIPT_DIR/zealot-gate-metal.metal" 2>/dev/null || true
  cp "$SCRIPT_DIR/zealot-gate-metal.metal" "$OUT_DIR/zealot-gate-metal.metal"

  echo "[3/4] Compiling Apple Silicon Metal/CoreML host + NEON SIMD runtime..."
  "$CC" -fobjc-arc -mmacosx-version-min=15.0 -O3 -mcpu=native -Wall -Wextra -Werror \
    -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/zealot-gate-metal-host.m" -o "$OUT_DIR/zealot-gate-metal-host.o"
  "$CC" -std=c11 -O3 -mcpu=native -D_DARWIN_C_SOURCE -DPSIONIC_ZEALOT_METAL -Wall -Wextra -Werror \
    -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/zealot-gate-serve.c" -o "$OUT_DIR/zealot-gate-serve.o"

  echo "[4/4] Linking $OUT_BIN..."
  "$CC" -O3 "$OUT_DIR/zealot-gate-serve.o" "$OUT_DIR/zealot-gate-metal-host.o" "$OUT_DIR/zealot-gate-coax.o" \
    -framework Metal -framework Foundation -framework CoreML -lm -lpthread -o "$OUT_BIN"
  codesign --force --sign - "$OUT_BIN" 2>/dev/null || true
else
  echo "[2/3] Compiling Linux SIMD runtime..."
  "$CC" -std=gnu11 -O3 -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/zealot-gate-serve.c" -o "$OUT_DIR/zealot-gate-serve.o"
  echo "[3/3] Linking $OUT_BIN..."
  "$CC" -O3 "$OUT_DIR/zealot-gate-serve.o" "$OUT_DIR/zealot-gate-coax.o" -lm -lpthread -o "$OUT_BIN"
fi

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"
