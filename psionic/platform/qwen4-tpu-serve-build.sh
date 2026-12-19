#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-qwen4-tpu-serve: emits C/header from
# qwen4-serve-tpu-coax.coax via coax, compiles C11/C++14 PJRT runtime + 248K tokenizer + HTTP server).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"
COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/build/qwen4-tpu-serve}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/psionic-qwen4-tpu-serve}"

mkdir -p "$OUT_DIR"

if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/qwen4-serve-tpu-coax.c" ] || [ ! -s "$OUT_DIR/qwen4-serve-tpu-coax.notes.jsonl" ]; then
  echo "[build] Emitting C + header from qwen4-serve-tpu-coax.coax..."
  psionic_coax_emit "$OUT_DIR/qwen4-serve-tpu-coax.notes.jsonl" "$COAX_BIN" c "$SCRIPT_DIR/qwen4-serve-tpu-coax.coax" \
    --pkg "coax=$COAX_LIB" \
    --release --library \
    --header "$OUT_DIR/qwen4-serve-tpu-coax.h" \
    > "$OUT_DIR/qwen4-serve-tpu-coax.c"
fi
if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
  psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
    "$REPO_ROOT/psionic/lib/qwen4/gguf-admit.coax" \
    "$REPO_ROOT/psionic/lib/qwen4/safetensors-bridge.coax" \
    "$REPO_ROOT/psionic/lib/qwen4/chat-encode.coax" \
    "$REPO_ROOT/psionic/lib/qwen4/tool-parse.coax" \
    "$REPO_ROOT/psionic/lib/tpu/mode-supervisor-policy.coax"
fi

ln -sf qwen4-serve-tpu-coax.h "$OUT_DIR/qwen4-train-coax.h"
ln -sf qwen4-serve-tpu-coax.h "$OUT_DIR/tpu-coax.h"

if [ "${EMIT_ONLY:-0}" = "1" ]; then
  echo "[build] EMIT_ONLY=1 complete: $OUT_DIR/qwen4-serve-tpu-coax.{c,h}"
  exit 0
fi

CC="${CC:-gcc}"
CXX="${CXX:-g++}"
OMP_FLAGS="-fopenmp"
COMPAT_OBJS=()
COMPAT_LDFLAGS=()
if [ "$(uname -s)" = "Darwin" ]; then
  OMP_FLAGS=""
elif [ "$(uname -s)" = "Linux" ]; then
  "$CC" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -Werror -c "$SCRIPT_DIR/linux-glibc-compat.c" -o "$OUT_DIR/linux-glibc-compat.o"
  COMPAT_OBJS+=("$OUT_DIR/linux-glibc-compat.o")
  COMPAT_LDFLAGS+=(-static-libstdc++ -static-libgcc -Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi

echo "[build] Compiling Coax bundle + C11 TPU host / loader / tokenizer..."
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/qwen4-serve-tpu-coax.c" -o "$OUT_DIR/q4_serve_coax.o"
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-host.c" -o "$OUT_DIR/tpu-host.o"
"$CC" -O2 -std=c11 -DQWEN4_SERVE_COAX_HDR=\"qwen4-serve-tpu-coax.h\" -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-qwen4-loader.c" -o "$OUT_DIR/tpu-qwen4-loader.o"
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/qwen4-tokenizer.c" -o "$OUT_DIR/qwen4-tokenizer.o"

echo "[build] Linking $OUT_BIN..."
"$CXX" -O2 -std=c++14 $OMP_FLAGS -Wall -Wextra -Wno-unused-function \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/qwen4-tpu-serve.cc" \
  "$OUT_DIR/q4_serve_coax.o" \
  "$OUT_DIR/tpu-host.o" \
  "$OUT_DIR/tpu-qwen4-loader.o" \
  "$OUT_DIR/qwen4-tokenizer.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
  -o "$OUT_BIN"

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"

SUP_BIN="${SUP_BIN:-$OUT_DIR/oa-tpu-mode-supervisor}"
echo "[build] Linking $SUP_BIN..."
"$CXX" -O2 -std=c++14 -Wall -Wextra \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/tpu-mode-supervisor.cc" \
  "$OUT_DIR/q4_serve_coax.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -lm \
  -o "$SUP_BIN"
psionic_copy_trust_receipt "$OUT_BIN.trust.json" "$SUP_BIN.trust.json"
echo "[build] Built $SUP_BIN ($(ls -lh "$SUP_BIN" | awk '{print $5}'))"

if [ "${BUILD_TRAIN:-1}" = "1" ]; then
  TRAIN_BIN="${TRAIN_BIN:-$OUT_DIR/psionic-qwen4-tpu-train}"
  echo "[build] Linking $TRAIN_BIN..."
  "$CXX" -O2 -std=c++14 $OMP_FLAGS -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
    -I"$OUT_DIR" -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/qwen4-tpu-train.cc" \
    "$OUT_DIR/q4_serve_coax.o" \
    "$OUT_DIR/tpu-host.o" \
    "$OUT_DIR/tpu-qwen4-loader.o" \
    "${COMPAT_OBJS[@]}" \
    "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
    -o "$TRAIN_BIN"
  psionic_copy_trust_receipt "$OUT_BIN.trust.json" "$TRAIN_BIN.trust.json"
  echo "[build] Built $TRAIN_BIN ($(ls -lh "$TRAIN_BIN" | awk '{print $5}'))"
fi
