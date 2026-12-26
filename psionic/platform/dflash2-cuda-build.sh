#!/usr/bin/env bash
# Firm reason: 5 (thin standalone build wrapper for psionic-dflash2-bench linking qwen4-cuda read-only via qwen4-engine.h + #authority dflash.coax; holds no runtime logic)
# Usage:
#   psionic/platform/dflash2-cuda-build.sh [OUT_DIR]
#   COAX=skip psionic/platform/dflash2-cuda-build.sh [OUT_DIR]
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
. "$here/coax-notes-gate.sh"
out="${1:-$repo/psionic/build-dflash2}"
mkdir -p "$out/obj"

coax="${COAX:-}"
coax_dir="$repo/coax"
if [[ ! -d "$coax_dir" && -d "$repo/vendor/coax/coax" ]]; then
  coax_dir="$repo/vendor/coax/coax"
fi

if [[ "$coax" != "skip" ]]; then
  if [[ -z "$coax" ]]; then
    if [[ -x "$coax_dir/bin/coax" ]]; then
      coax="$coax_dir/bin/coax"
    elif [[ -x "$coax_dir/build.sh" ]]; then
      "$coax_dir/build.sh"
      coax="$coax_dir/bin/coax"
    fi
  fi
  [[ -x "$coax" ]] || { echo "dflash2-cuda-build.sh: coax not found (run ./coax/build.sh or set COAX=skip)" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
  if [[ ! -d "$coax_lib" ]]; then
    coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"
  fi
  coax_pkg=(--pkg "coax=$coax_lib")

  bundle_src="$out/obj/qwen4-coax-bundle.coax"
  cat > "$bundle_src" <<EOF
#load "$repo/psionic/lib/qwen4/chat-encode.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
#load "$repo/psionic/lib/qwen4/qsa.coax";
#load "$repo/psionic/lib/qwen4/mtp.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/constrained-decode.coax";
#load "$repo/psionic/lib/qwen4/decoder-harness.coax";
#load "$repo/psionic/lib/qwen4/dflash.coax";
#load "$repo/psionic/lib/qwen4/vision.coax";
#load "$repo/psionic/lib/qwen4/hw-policy.coax";
#load "$repo/psionic/lib/qwen4/memory-budget.coax";
#load "$repo/psionic/lib/qwen4/qualify.coax";
#load "$repo/psionic/lib/gguf-inspect.coax";
#load "$repo/psionic/lib/http-guard.coax";
#load "$repo/psionic/lib/cache-security.coax";
#load "$repo/psionic/lib/l3-cache.coax";
#load "$repo/psionic/lib/model-defaults.coax";
#load "$repo/psionic/lib/vision-cache.coax";
#load "$repo/psionic/lib/oaci-kem.coax";
#load "$repo/psionic/lib/oaci-sign.coax";
#load "$repo/psionic/lib/device/pq-top128-commit.coax";
#load "$repo/psionic/lib/mesh/hybrid-split-moa.coax";
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/qwen4/safetensors-bridge.coax";
#load "$repo/psionic/lib/qwen4/moe.coax";
#load "$repo/psionic/lib/qwen4/carve-algebra.coax";
#load "$repo/psionic/lib/qwen4/gdn-wy-cuda.coax";
#load "$repo/psionic/lib/responses/store-policy.coax";
EOF

  psionic_coax_emit "$out/qwen4-coax-bundle.notes.jsonl" "$coax" c "$bundle_src" "${coax_pkg[@]}" --release --library --header "$out/obj/qwen4-coax-bundle.h" > "$out/obj/qwen4-coax-bundle.c"
  psionic_coax_emit "$out/batch-coax.notes.jsonl" "$coax" c "$repo/psionic/lib/batch-coax.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/batch-coax.h" > "$out/obj/batch-coax.c"
  psionic_coax_trust "$out/psionic-dflash2-bench.trust.json" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/qwen4/dflash.coax" \
    "$repo/psionic/lib/qwen4/gguf-admit.coax" \
    "$repo/psionic/lib/http-guard.coax" \
    "$repo/psionic/lib/cache-security.coax" \
    "$repo/psionic/lib/oaci.coax" \
    "$repo/psionic/lib/tensor-manifest-pq.coax" \
    "$repo/psionic/lib/batch-coax.coax"
else
  [[ -s "$out/obj/qwen4-coax-bundle.c" && -s "$out/obj/qwen4-coax-bundle.h" && -s "$out/obj/batch-coax.c" && -s "$out/obj/batch-coax.h" ]] || {
    echo "dflash2-cuda-build.sh: COAX=skip requires pre-emitted $out/obj/{qwen4-coax-bundle,batch-coax}.{c,h}" >&2
    exit 1
  }
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "emitted $out/obj/qwen4-coax-bundle.{c,h} and $out/obj/batch-coax.{c,h}"
  exit 0
fi

cc="${CC:-cc}"
cflags=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -D_POSIX_C_SOURCE=200809L -DQWEN4_HAS_COAX_BUNDLE=1 -DQWEN4_HAS_BATCH_SCHEDULER=1 -DPSIONIC_HAS_OACI_COAX=1 -DPSIONIC_TM_HAS_PQ=1 -I"$here" -I"$out/obj")
libs=(-ldl -lpthread -lm)

"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/qwen4-coax-bundle.c" -o "$out/obj/qwen4-coax-bundle.o"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/batch-coax.c" -o "$out/obj/batch-coax.o"

objs=("$out/obj/qwen4-coax-bundle.o" "$out/obj/batch-coax.o")
if [[ "$(uname -s)" == "Linux" ]]; then
  "$cc" -std=gnu17 -U_GNU_SOURCE -O2 -Wall -Wextra -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
  objs+=("$out/obj/linux-glibc-compat.o")
  libs+=(-Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi
for unit in cuda-host cuda-cc-worker cuda-breakable-graph batch-scheduler psionic-prefix-pool psionic-sgmv-lora psionic-http-serve qwen4-gguf qwen4-tokenizer qwen4-vision qwen4-dflash l3-cache qwen4-cuda psionic-dflash2 dflash2-bench; do
  "$cc" "${cflags[@]}" -c "$here/$unit.c" -o "$out/obj/$unit.o"
  objs+=("$out/obj/$unit.o")
done

"$cc" "${objs[@]}" ${LDFLAGS:-} "${libs[@]}" -o "$out/psionic-dflash2-bench"
if [[ "${PTX_BUNDLE:-0}" == "1" ]]; then
  COAX="${COAX:-}" PTX_BUNDLE=only "$here/qwen4-cuda-build.sh" "$out"
fi
echo "built $out/psionic-dflash2-bench"
