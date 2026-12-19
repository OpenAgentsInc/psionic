#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-deepseek-tpu-serve: emits C/header from
# deepseek-serve-tpu-coax.coax via coax, compiles C11/C++14 PJRT runtime, 48-shard GCS/ICI
# loader, continuous batch scheduler, L3 KV cache, and OpenAI HTTP/SSE server with -Werror).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
. "$SCRIPT_DIR/coax-notes-gate.sh"
COAX_BIN="${COAX_BIN:-$REPO_ROOT/vendor/coax/coax/bin/coax}"
COAX_LIB="${COAX_LIB:-$REPO_ROOT/vendor/coax/coax/lib}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/build/deepseek-tpu-serve}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/psionic-deepseek-tpu-serve}"

mkdir -p "$OUT_DIR"

NEED_EMIT=0
if [ "${EMIT_ONLY:-0}" = "1" ] || [ "${FORCE_EMIT:-0}" = "1" ] || [ ! -f "$OUT_DIR/deepseek-serve-tpu-coax.c" ]; then
  NEED_EMIT=1
elif [ "$SCRIPT_DIR/deepseek-serve-tpu-coax.coax" -nt "$OUT_DIR/deepseek-serve-tpu-coax.c" ] || \
     [ "$REPO_ROOT/psionic/lib/tpu/deepseek-v41-graph.coax" -nt "$OUT_DIR/deepseek-serve-tpu-coax.c" ] || \
     [ "$REPO_ROOT/psionic/lib/tpu/deepseek-admit.coax" -nt "$OUT_DIR/deepseek-serve-tpu-coax.c" ] || \
     [ "$REPO_ROOT/psionic/lib/model-defaults.coax" -nt "$OUT_DIR/deepseek-serve-tpu-coax.c" ]; then
  NEED_EMIT=1
fi

if [ "$NEED_EMIT" = "1" ] || [ ! -s "$OUT_DIR/deepseek-serve-tpu-coax.notes.jsonl" ]; then
  echo "[build] Emitting C + header from deepseek-serve-tpu-coax.coax..."
  psionic_coax_emit "$OUT_DIR/deepseek-serve-tpu-coax.notes.jsonl" "$COAX_BIN" c "$SCRIPT_DIR/deepseek-serve-tpu-coax.coax" \
    --pkg "coax=$COAX_LIB" \
    --release --library \
    --header "$OUT_DIR/deepseek-serve-tpu-coax.h" \
    > "$OUT_DIR/deepseek-serve-tpu-coax.c"
fi
if [ "$NEED_EMIT" = "1" ] || [ ! -s "$OUT_BIN.trust.json" ]; then
  psionic_coax_trust "$OUT_BIN.trust.json" "$COAX_BIN" --pkg "coax=$COAX_LIB" --library -- \
    "$REPO_ROOT/psionic/lib/tpu/deepseek-admit.coax" \
    "$REPO_ROOT/psionic/lib/http-guard.coax" \
    "$REPO_ROOT/psionic/lib/cache-security.coax" \
    "$REPO_ROOT/psionic/lib/model-defaults.coax"
fi

ln -sf deepseek-serve-tpu-coax.h "$OUT_DIR/tpu-coax.h"
ln -sf deepseek-serve-tpu-coax.h "$OUT_DIR/batch-coax.h"

if [ "${EMIT_ONLY:-0}" = "1" ]; then
  echo "[build] EMIT_ONLY=1 complete: $OUT_DIR/deepseek-serve-tpu-coax.{c,h}"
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

WARN_FLAGS="-Wall -Wextra -Werror"

echo "[build] Compiling Coax bundle + C11 TPU host / loader / GCS peer / scheduler / L3 cache..."
"$CC" -O2 -std=c11 -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$OUT_DIR/deepseek-serve-tpu-coax.c" -o "$OUT_DIR/ds41_serve_coax.o"
"$CC" -O2 -std=c11 $WARN_FLAGS -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-host.c" -o "$OUT_DIR/tpu-host.o"
"$CC" -O2 -std=c11 $WARN_FLAGS -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-gcs-peer.c" -o "$OUT_DIR/tpu-gcs-peer.o"
"$CC" -O2 -std=c11 $WARN_FLAGS -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/tpu-deepseek-loader.c" -o "$OUT_DIR/tpu-deepseek-loader.o"
"$CC" -O2 -std=c11 $WARN_FLAGS -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/batch-scheduler.c" -o "$OUT_DIR/batch-scheduler.o"
"$CC" -O2 -std=c11 $WARN_FLAGS -I"$OUT_DIR" -I"$SCRIPT_DIR" -c "$SCRIPT_DIR/l3-cache.c" -o "$OUT_DIR/l3-cache.o"

echo "[build] Linking $OUT_BIN..."
"$CXX" -O2 -std=c++14 $OMP_FLAGS $WARN_FLAGS -Wno-unused-function \
  -I"$OUT_DIR" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/deepseek-tpu-serve.cc" \
  "$OUT_DIR/ds41_serve_coax.o" \
  "$OUT_DIR/tpu-host.o" \
  "$OUT_DIR/tpu-gcs-peer.o" \
  "$OUT_DIR/tpu-deepseek-loader.o" \
  "$OUT_DIR/batch-scheduler.o" \
  "$OUT_DIR/l3-cache.o" \
  "${COMPAT_OBJS[@]}" \
  "${COMPAT_LDFLAGS[@]}" -lpthread -ldl -lm \
  -o "$OUT_BIN"

echo "[build] Built $OUT_BIN ($(ls -lh "$OUT_BIN" | awk '{print $5}'))"
