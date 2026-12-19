#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax metal-compute, coax lib, and clang/cc for macOS Metal and Linux CUDA; holds no product logic)
# Builds the native Psionic Apple Metal / Linux NVIDIA CUDA runtime for Sesame CSM-1B + Kyutai Mimi 24 kHz + Smart Turn v3.2:
#   - csm-kernels.metal   (emitted on macOS from psionic/lib/csm/kernels.coax via coax metal-compute)
#   - psionic-csm-serve   (local HTTP /health, /metrics, /v1/ws/speak, /v1/speak, /v1/lora, /v1/smart-turn sidecar + CLI)
#   - libpsionic-csm.a    (embeddable C library with native FP8 E4M3 backbone weights + FP8 KV cache)
# Usage: psionic/platform/csm-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

coax="${COAX:-}"
coax_pkg=()
if [[ -z "$coax" ]]; then
  main_wt="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
  for cand in "$repo" "$repo/vendor/coax" "$main_wt" "$main_wt/vendor/coax" "$repo/.." "$repo/../.."; do
    [[ -n "$cand" ]] || continue
    if [[ -x "$cand/coax/bin/coax" ]]; then
      coax="$(cd "$cand" && pwd -P)/coax/bin/coax"
      break
    fi
  done
fi
if [[ -n "$coax" && -x "$coax" ]]; then
  coax_lib="${COAX_LIB_DIR:-}"
  if [[ -z "$coax_lib" ]]; then
    main_wt="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
    for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "${main_wt:+$main_wt/coax/lib}" "${main_wt:+$main_wt/vendor/coax/coax/lib}" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
      if [[ -n "$d" && -d "$d" ]]; then
        coax_lib="$(cd "$d" && pwd -P)"
        break
      fi
    done
  fi
  [[ -d "$coax_lib" ]] || { echo "csm-build.sh: coax/lib not found" >&2; exit 1; }
  coax_pkg=(--pkg "coax=$coax_lib")
elif [[ ! -s "$out/obj/csm-coax.c" ]]; then
  echo "csm-build.sh: coax not found (run coax/build.sh or set COAX)" >&2
  exit 1
fi

san_flags=()
if [[ "${CSM_SANITIZE:-0}" == "1" ]]; then
  san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
fi

os_name="$(uname -s)"
if [[ "$os_name" == "Darwin" ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-$(sw_vers -productVersion | cut -d. -f1).0}"

  # 1. Emit Metal compute kernels + pure-Coax admission/Whisper frontend library in parallel
  pids=()
  { printf '#pragma METAL fp contract(fast)\n'; psionic_coax_emit "$out/csm-kernels.notes.jsonl" "$coax" metal-compute "$repo/psionic/lib/csm/kernels.coax" "${coax_pkg[@]}" --release; } > "$out/csm-kernels.metal" & pids+=($!)
  psionic_coax_emit "$out/csm-coax.notes.jsonl" "$coax" lib "$repo/psionic/lib/csm/bundle.coax" "${coax_pkg[@]}" --release -o "$out/obj/csm-coax.o" & pids+=($!)
  psionic_coax_header "$coax" "$repo/psionic/lib/csm/bundle.coax" "${coax_pkg[@]}" > "$out/obj/csm-coax.h" & pids+=($!)
  psionic_coax_trust "$out/psionic-csm-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- "$repo/psionic/lib/csm/bundle.coax" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.1 -Wno-unused-variable -fsyntax-only "$out/csm-kernels.metal"
  fi

  # 2. Compile Objective-C Metal host + C11 runtime + HTTP/CLI server in parallel
  cflags=(-std=c11 -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" -Wall -Wextra -Werror -Wno-unused-function "${san_flags[@]}" -I"$out/obj" -I"$here")
  pids=()
  clang -fobjc-arc -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" "${san_flags[@]}" \
    -c "$here/metal-host.m" -o "$out/obj/csm-metal-host.o" -I"$here" -Wno-unused-function & pids+=($!)
  clang "${cflags[@]}" -c "$here/csm-tokenizer.c" -o "$out/obj/csm-tokenizer.o" & pids+=($!)
  clang "${cflags[@]}" -c "$here/csm-mimi.c" -o "$out/obj/csm-mimi.o" & pids+=($!)
  clang "${cflags[@]}" -c "$here/csm-smart-turn.c" -o "$out/obj/csm-smart-turn.o" & pids+=($!)
  clang "${cflags[@]}" -c "$here/csm-engine.c" -o "$out/obj/csm-engine.o" & pids+=($!)
  clang "${cflags[@]}" -c "$here/csm-serve.c" -o "$out/obj/csm-serve.o" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  # 3. Archive static library and link psionic-csm-serve
  rm -f "$out/libpsionic-csm.a"
  ar rcs "$out/libpsionic-csm.a" \
    "$out/obj/csm-engine.o" "$out/obj/csm-mimi.o" "$out/obj/csm-smart-turn.o" \
    "$out/obj/csm-tokenizer.o" "$out/obj/csm-coax.o" "$out/obj/csm-metal-host.o"

  clang -O2 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" "${san_flags[@]}" \
    "$out/obj/csm-serve.o" "$out/libpsionic-csm.a" \
    -framework Metal -framework Foundation -framework Accelerate -lm -lpthread \
    -o "$out/psionic-csm-serve"

  echo "Built: $out/psionic-csm-serve and $out/csm-kernels.metal"
else
  cc_bin="${CC:-cc}"
  if [[ -n "$coax" && -x "$coax" ]]; then
    psionic_coax_emit "$out/csm-coax.notes.jsonl" "$coax" lib "$repo/psionic/lib/csm/bundle.coax" "${coax_pkg[@]}" --release -o "$out/obj/csm-coax.o"
    psionic_coax_header "$coax" "$repo/psionic/lib/csm/bundle.coax" "${coax_pkg[@]}" > "$out/obj/csm-coax.h"
    psionic_coax_trust "$out/psionic-csm-serve.trust.json" "$coax" "${coax_pkg[@]}" --library -- "$repo/psionic/lib/csm/bundle.coax"
  else
    "$cc_bin" -std=c11 -O2 -ffp-contract=off -fwrapv -w -c "$out/obj/csm-coax.c" -o "$out/obj/csm-coax.o"
  fi

  cflags_base=(-std=c11 -O3 -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-misleading-indentation -Wno-format-truncation "${san_flags[@]}" -DCSM_LINUX_CUDA=1 -I"$out/obj" -I"$here")
  cflags=("${cflags_base[@]}" -D_GNU_SOURCE)
  compat_objs=()
  compat_ldflags=()
  if [[ "$os_name" == "Linux" ]]; then
    "$cc_bin" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror "${san_flags[@]}" -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
    compat_objs+=("$out/obj/linux-glibc-compat.o")
    compat_ldflags+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
  fi
  pids=()
  "$cc_bin" "${cflags_base[@]}" -c "$here/cuda-host.c" -o "$out/obj/csm-cuda-host.o" & pids+=($!)
  "$cc_bin" "${cflags[@]}" -c "$here/csm-tokenizer.c" -o "$out/obj/csm-tokenizer.o" & pids+=($!)
  "$cc_bin" "${cflags[@]}" -c "$here/csm-mimi.c" -o "$out/obj/csm-mimi.o" & pids+=($!)
  "$cc_bin" "${cflags[@]}" -c "$here/csm-smart-turn.c" -o "$out/obj/csm-smart-turn.o" & pids+=($!)
  "$cc_bin" "${cflags[@]}" -c "$here/csm-engine.c" -o "$out/obj/csm-engine.o" & pids+=($!)
  "$cc_bin" "${cflags[@]}" -c "$here/csm-serve.c" -o "$out/obj/csm-serve.o" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  rm -f "$out/libpsionic-csm.a"
  ar rcs "$out/libpsionic-csm.a" \
    "$out/obj/csm-engine.o" "$out/obj/csm-mimi.o" "$out/obj/csm-smart-turn.o" \
    "$out/obj/csm-tokenizer.o" "$out/obj/csm-coax.o" "$out/obj/csm-cuda-host.o" "${compat_objs[@]}"

  "$cc_bin" -O3 "${san_flags[@]}" \
    "$out/obj/csm-serve.o" "$out/libpsionic-csm.a" "${compat_objs[@]}" \
    "${compat_ldflags[@]}" -ldl -lm -lpthread \
    -o "$out/psionic-csm-serve"

  echo "Built (Linux CUDA FP8): $out/psionic-csm-serve"
fi
