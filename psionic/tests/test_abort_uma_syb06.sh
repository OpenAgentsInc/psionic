#!/usr/bin/env bash
# Firm reason: 5 (thin build-and-run wrapper around coax c, clang, and test_abort_uma_syb06.m; holds no test logic)
set -euo pipefail
cd "$(dirname "$0")/../.."

repo="$PWD"
coax="${COAX:-$repo/coax/bin/coax}"
cc="${COAX_CC:-/usr/bin/clang}"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: Metal/UMA SYB-06 test requires macOS"
  exit 0
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/psionic-syb06-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/qwen4-coax-bundle.coax" <<EOF
#load "$repo/psionic/lib/qwen4/chat-encode.coax";
#load "$repo/psionic/lib/qwen4/tool-parse.coax";
#load "$repo/psionic/lib/qwen4/qsa.coax";
#load "$repo/psionic/lib/qwen4/mtp.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
#load "$repo/psionic/lib/qwen4/constrained-decode.coax";
#load "$repo/psionic/lib/qwen4/decoder-harness.coax";
#load "$repo/psionic/lib/qwen4/dflash.coax";
#load "$repo/psionic/lib/qwen4/gdn-wy.coax";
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
#load "$repo/psionic/lib/responses/store-policy.coax";
#load "$repo/psionic/lib/roofline-ceiling.coax";
#load "$repo/psionic/lib/qwen4/dvocab-policy.coax";
EOF

pids=()
"$coax" c "$tmp/qwen4-coax-bundle.coax" --pkg coax="$repo/coax/lib" --release --library --header "$tmp/qwen4-coax-bundle.h" > "$tmp/qwen4-coax-bundle.c" & pids+=($!)
"$coax" c "$repo/psionic/lib/batch-coax.coax" --pkg coax="$repo/coax/lib" --release --library --header "$tmp/batch-coax.h" > "$tmp/batch-coax.c" & pids+=($!)
"$coax" c "$repo/psionic/lib/exec-call-decode-policy.coax" --pkg coax="$repo/coax/lib" --release --library --header "$tmp/exec_call_decode_policy.h" > "$tmp/exec_call_decode_policy.c" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

cflags=(-mmacosx-version-min=14.0 -O2 -Wall -Wextra -Werror -DQWEN4_HAS_COAX_BUNDLE=1 -DQWEN4_HAS_BATCH_SCHEDULER=1 -DPSIONIC_HAS_OACI_COAX=1 -DPSIONIC_TM_HAS_PQ=1 -DPSIONIC_HAS_EXEC_CALL_COAX=1 -DPSIONIC_EXEC_CALL_STANDALONE_HDR=1 -DPSIONIC_EXEC_CALL_LINKED=1 -I"$repo/psionic/platform" -I"$tmp")

pids=()
"$cc" -fobjc-arc -mmacosx-version-min=14.0 -O2 -Wall -Wextra -I"$repo/psionic/platform" -c "$repo/psionic/platform/metal-host.m" -o "$tmp/metal-host.o" & pids+=($!)
"$cc" -std=c11 -mmacosx-version-min=14.0 -O2 -w -c "$tmp/qwen4-coax-bundle.c" -o "$tmp/qwen4-coax-bundle.o" & pids+=($!)
"$cc" -std=c11 -mmacosx-version-min=14.0 -O2 -w -c "$tmp/batch-coax.c" -o "$tmp/batch-coax.o" & pids+=($!)
( "$cc" -std=c11 -mmacosx-version-min=14.0 -O2 -w -c "$tmp/exec_call_decode_policy.c" -o "$tmp/exec_call_decode_policy.raw.o" && ld -r -exported_symbol '_ec_*' -exported_symbol '_ev_*' -exported_symbol '_pa_*' "$tmp/exec_call_decode_policy.raw.o" -o "$tmp/exec_call_decode_policy.o" ) & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

pids=()
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/batch-scheduler.c" -o "$tmp/batch-scheduler.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/psionic-prefix-pool.c" -o "$tmp/psionic-prefix-pool.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/psionic-http-serve.c" -o "$tmp/psionic-http-serve.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/parent-watch.c" -o "$tmp/parent-watch.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/psionic-exec-call.c" -o "$tmp/psionic-exec-call.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/qwen4-gguf.c" -o "$tmp/qwen4-gguf.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/qwen4-tokenizer.c" -o "$tmp/qwen4-tokenizer.o" & pids+=($!)
"$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/l3-cache.c" -o "$tmp/l3-cache.o" & pids+=($!)
"$cc" -x objective-c -fobjc-arc "${cflags[@]}" -Wno-deprecated-declarations -c "$repo/psionic/platform/qwen4-metal.c" -o "$tmp/qwen4-metal.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

objs=(
  "$tmp/metal-host.o"
  "$tmp/qwen4-coax-bundle.o"
  "$tmp/batch-coax.o"
  "$tmp/batch-scheduler.o"
  "$tmp/psionic-prefix-pool.o"
  "$tmp/psionic-http-serve.o"
  "$tmp/parent-watch.o"
  "$tmp/exec_call_decode_policy.o"
  "$tmp/psionic-exec-call.o"
  "$tmp/qwen4-gguf.o"
  "$tmp/qwen4-tokenizer.o"
  "$tmp/l3-cache.o"
  "$tmp/qwen4-metal.o"
)
if [[ -f "$repo/psionic/platform/qwen4-vision.c" ]]; then
  "$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/qwen4-vision.c" -o "$tmp/qwen4-vision.o"
  objs+=("$tmp/qwen4-vision.o")
fi
if [[ -f "$repo/psionic/platform/qwen4-dflash.c" ]]; then
  "$cc" -std=c11 "${cflags[@]}" -c "$repo/psionic/platform/qwen4-dflash.c" -o "$tmp/qwen4-dflash.o"
  objs+=("$tmp/qwen4-dflash.o")
fi

"$cc" -fobjc-arc "${cflags[@]}" \
  "$repo/psionic/tests/test_abort_uma_syb06.m" \
  "${objs[@]}" \
  -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate \
  -ldl -lpthread -lm -o "$tmp/test_abort_uma_syb06"

mkdir -p "$tmp/work"
"$tmp/test_abort_uma_syb06" "$tmp/work"
