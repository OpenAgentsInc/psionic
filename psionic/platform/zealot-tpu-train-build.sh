#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-zealot-tpu-train: emits C/header from
# zealot-train-coax.coax via coax, generates coax.trust.v1 receipt, and links C11/C++14 PJRT trainer).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"
COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/build/zealot-tpu-train}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/psionic-zealot-tpu-train}"

mkdir -p "$OUT_DIR"

if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/zealot-train-coax.c" ] || [ ! -s "$OUT_DIR/zealot-train-coax.notes.jsonl" ]; then
  echo "[build] Emitting C + header from zealot-train-coax.coax..."
  psionic_coax_emit "$OUT_DIR/zealot-train-coax.notes.jsonl" "$COAX_BIN" c "$SCRIPT_DIR/zealot-train-coax.coax" \
    --pkg "coax=$COAX_LIB" \
    --run-steps 250000000 \
    --release --library \
    --header "$OUT_DIR/zealot-train-coax.h" \
    > "$OUT_DIR/zealot-train-coax.c"
fi

if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/engram-cartridge-coax.c" ] || [ ! -s "$OUT_DIR/engram-cartridge-coax.notes.jsonl" ]; then
  echo "[build] Emitting C + header from engram-cartridge.coax..."
  psionic_coax_emit "$OUT_DIR/engram-cartridge-coax.notes.jsonl" "$COAX_BIN" c "$REPO_ROOT/psionic/lib/engram-cartridge.coax" \
    --pkg "coax=$COAX_LIB" \
    --run-steps 250000000 \
    --release --library \
    --header "$OUT_DIR/engram-cartridge-coax.h" \
    > "$OUT_DIR/engram-cartridge-coax.c"
fi

if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
  psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
    "$REPO_ROOT/psionic/lib/fast-encoder.coax" \
    "$REPO_ROOT/psionic/lib/engram-cartridge.coax" \
    "$REPO_ROOT/psionic/lib/zealot-bpe.coax" \
    "$REPO_ROOT/psionic/lib/post-train/contaminate.coax" \
    "$REPO_ROOT/psionic/lib/post-train/pack-doc.coax" \
    "$REPO_ROOT/psionic/lib/post-train/zealot-distill.coax" \
    "$REPO_ROOT/psionic/lib/tpu/zealot-train-admit.coax" \
    "$REPO_ROOT/psionic/lib/tpu/zealot-train-graph.coax" \
    "$REPO_ROOT/psionic/lib/tpu/zealot-distill-graph.coax" \
    "$REPO_ROOT/psionic/lib/tpu/zealot-cartridge-admit.coax" \
    "$REPO_ROOT/psionic/lib/tpu/zealot-cartridge-graph.coax" \
    "$REPO_ROOT/psionic/tools/zealot-pack-sources.coax"
fi

if [ "${EMIT_ONLY:-0}" = "1" ]; then
  echo "[build] EMIT_ONLY=1 complete: $OUT_DIR/zealot-train-coax.{c,h}"
  exit 0
fi

CC="${CC:-cc}"
CXX="${CXX:-c++}"
OMP_FLAGS="-fopenmp"
COMPAT_OBJS=()
COMPAT_LDFLAGS=()
if [ "$(uname -s)" = "Darwin" ]; then
  OMP_FLAGS=""
elif [ "$(uname -s)" = "Linux" ]; then
  CC="${CC:-gcc}"
  CXX="${CXX:-g++}"
  "$CC" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -Werror -c "$SCRIPT_DIR/linux-glibc-compat.c" -o "$OUT_DIR/linux-glibc-compat.o"
  COMPAT_OBJS+=("$OUT_DIR/linux-glibc-compat.o")
  COMPAT_LDFLAGS+=(-static-libstdc++ -static-libgcc -Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi

echo "[build] Compiling Coax #authority bundle + C11 PJRT host..."
"$CC" -O3 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/zealot-train-coax.c" -o "$OUT_DIR/zealot-train-coax.o"
"$CC" -O3 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/engram-cartridge-coax.c" -o "$OUT_DIR/engram-cartridge-coax.o"
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-host.c" -o "$OUT_DIR/tpu-host.o"
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-gcs-peer.c" -o "$OUT_DIR/tpu-gcs-peer.o"

echo "[build] Linking $OUT_BIN..."
"$CXX" -O3 -std=c++14 $OMP_FLAGS -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/zealot-tpu-train.cc" \
  "$OUT_DIR/zealot-train-coax.o" \
  "$OUT_DIR/engram-cartridge-coax.o" \
  "$OUT_DIR/tpu-host.o" \
  "$OUT_DIR/tpu-gcs-peer.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
  -o "$OUT_BIN"

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"

OUT_DISTILL_BIN="${OUT_DISTILL_BIN:-$OUT_DIR/psionic-zealot-tpu-distill}"
echo "[build] Linking $OUT_DISTILL_BIN..."
"$CXX" -O3 -std=c++14 $OMP_FLAGS -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/zealot-tpu-distill.cc" \
  "$OUT_DIR/zealot-train-coax.o" \
  "$OUT_DIR/tpu-host.o" \
  "$OUT_DIR/tpu-gcs-peer.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
  -o "$OUT_DISTILL_BIN"
echo "[build] Built $OUT_DISTILL_BIN ($(ls -lh "$OUT_DISTILL_BIN" | awk '{print $5}'))"

OUT_CARTRIDGE_BIN="${OUT_CARTRIDGE_BIN:-$OUT_DIR/psionic-zealot-tpu-cartridge}"
echo "[build] Linking $OUT_CARTRIDGE_BIN..."
"$CXX" -O3 -std=c++14 $OMP_FLAGS -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/zealot-tpu-cartridge.cc" \
  "$OUT_DIR/zealot-train-coax.o" \
  "$OUT_DIR/tpu-host.o" \
  "$OUT_DIR/tpu-gcs-peer.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
  -o "$OUT_CARTRIDGE_BIN"
echo "[build] Built $OUT_CARTRIDGE_BIN ($(ls -lh "$OUT_CARTRIDGE_BIN" | awk '{print $5}'))"
