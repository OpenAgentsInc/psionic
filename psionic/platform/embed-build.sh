#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax lib, coax header, and cc/clang for Linux CUDA and macOS; holds no product logic)
# Builds zero-Python Psionic FP8 E4M3 + Matryoshka Embeddings runtime & OpenAI-compatible server:
#   - psionic-embed-serve  (HTTP POST /v1/embeddings, GET /health, GET /metrics + --eval-parity CLI)
#   - libpsionic-embed.a   (embeddable C + Coax #authority library)
# Usage: psionic/platform/embed-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

coax="${COAX:-}"
if [[ -z "$coax" && ! -s "$out/obj/matryoshka-embed-coax.c" ]]; then
  main_wt="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
  for cand in "$repo" "$repo/vendor/coax" "$main_wt" "$main_wt/vendor/coax" "$repo/.." "$repo/../.."; do
    [[ -n "$cand" ]] || continue
    if [[ -x "$cand/coax/bin/coax" ]]; then
      coax="$(cd "$cand" && pwd -P)/coax/bin/coax"
      break
    fi
  done
  [[ -x "$coax" ]] || { echo "embed-build.sh: coax not found (run vendor/coax/coax/build.sh or set COAX)" >&2; exit 1; }
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-$(sw_vers -productVersion | cut -d. -f1).0}"
fi

# 1. Emit Coax #authority Matryoshka truncation, parity, and dual-queue policy object + header
if [[ -n "$coax" && -x "$coax" ]]; then
  psionic_coax_emit "$out/matryoshka-embed.notes.jsonl" "$coax" lib "$repo/psionic/lib/matryoshka-embed.coax" --release -o "$out/obj/matryoshka-embed-coax.o"
  psionic_coax_header "$coax" "$repo/psionic/lib/matryoshka-embed.coax" > "$out/obj/matryoshka-embed-coax.h"
  psionic_coax_trust "$out/psionic-embed-serve.trust.json" "$coax" --library -- "$repo/psionic/lib/matryoshka-embed.coax"
else
  "${CC:-cc}" -std=c11 -O2 -ffp-contract=off -fwrapv -w -c "$out/obj/matryoshka-embed-coax.c" -o "$out/obj/matryoshka-embed-coax.o"
fi

san_flags=()
if [[ "${EMBED_SANITIZE:-0}" == "1" ]]; then
  san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
fi

os_name="$(uname -s)"
cc_bin="${CC:-cc}"

if [[ "$os_name" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
  cflags=(-std=c11 -O3 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" -Wall -Wextra -Werror -Wno-unused-function "${san_flags[@]}" -I"$out/obj" -I"$here")
  clang "${cflags[@]}" -DPSIONIC_EMBED_LIB_ONLY=1 -c "$here/embed-serve.c" -o "$out/obj/embed-engine.o"
  clang "${cflags[@]}" -c "$here/embed-serve.c" -o "$out/obj/embed-serve.o"
  rm -f "$out/libpsionic-embed.a"
  ar rcs "$out/libpsionic-embed.a" "$out/obj/embed-engine.o" "$out/obj/matryoshka-embed-coax.o"
  clang -O3 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" "${san_flags[@]}" \
    "$out/obj/embed-serve.o" "$out/obj/matryoshka-embed-coax.o" \
    -framework Accelerate -lm -lpthread \
    -o "$out/psionic-embed-serve"
else
  cflags=(-std=c11 -O3 -Wall -Wextra -Werror -Wno-unused-function "${san_flags[@]}" -DPSIONIC_EMBED_CUDA=1 -I"$out/obj" -I"$here")
  compat_objs=()
  compat_ldflags=()
  if [[ "$os_name" == "Linux" ]]; then
    "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror "${san_flags[@]}" -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
    compat_objs+=("$out/obj/linux-glibc-compat.o")
    compat_ldflags+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
  "$cc_bin" "${cflags[@]}" -c "$here/cuda-host.c" -o "$out/obj/embed-cuda-host.o"
  "$cc_bin" "${cflags[@]}" -DPSIONIC_EMBED_LIB_ONLY=1 -c "$here/embed-serve.c" -o "$out/obj/embed-engine.o"
  "$cc_bin" "${cflags[@]}" -c "$here/embed-serve.c" -o "$out/obj/embed-serve.o"
  rm -f "$out/libpsionic-embed.a"
  ar rcs "$out/libpsionic-embed.a" "$out/obj/embed-engine.o" "$out/obj/embed-cuda-host.o" "$out/obj/matryoshka-embed-coax.o" "${compat_objs[@]}"
  "$cc_bin" -O3 "${san_flags[@]}" \
    "$out/obj/embed-serve.o" "$out/obj/embed-cuda-host.o" "$out/obj/matryoshka-embed-coax.o" "${compat_objs[@]}" \
    "${compat_ldflags[@]}" -ldl -lm -lpthread \
    -o "$out/psionic-embed-serve"
fi

echo "Built: $out/psionic-embed-serve"
