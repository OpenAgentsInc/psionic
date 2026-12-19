#!/usr/bin/env bash
# Firm reason: 5 (thin build-and-run wrapper around coax, clang/cc, test_spill_gate_pbd07_cuda.c, and test_spill_gate_pbd07.m; holds no policy logic)
set -euo pipefail
cd "$(dirname "$0")/../.."

coax=${COAX:-$PWD/coax/bin/coax}
if [[ -n "${COAX_CC:-}" ]]; then
  cc="$COAX_CC"
elif [[ "$(uname -s)" == "Darwin" ]]; then
  cc="clang"
else
  cc="cc"
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/psionic-pbd07-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/pbd07_coax.coax" <<EOF
#load "$PWD/psionic/lib/cache-security.coax";
#load "$PWD/psionic/lib/kernel-spill-policy.coax";
EOF

"$coax" c "$tmp/pbd07_coax.coax" --library --pkg coax=coax/lib --release --header "$tmp/pbd07_coax.h" > "$tmp/pbd07_coax.c"

# 1. Portable CUDA ptxas -v / CU_JIT_LOG_VERBOSE zero-spill gate + 500ms manifest.lock fail-open (plain -O2 & ASan/UBSan)
shlib_ext="so"
shlib_flags=(-shared -fPIC)
plat_cflags=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  shlib_ext="dylib"
  shlib_flags=(-dynamiclib -mmacosx-version-min=15.0)
  plat_cflags=(-mmacosx-version-min=15.0)
fi

"$cc" -std=c11 "${plat_cflags[@]}" -O2 -Wall -Wextra -Werror -DBUILD_MOCK_LIB "${shlib_flags[@]}" \
  psionic/tests/test_spill_gate_pbd07_cuda.c -o "$tmp/libmock_cuda.$shlib_ext"

"$cc" -std=c11 "${plat_cflags[@]}" -O2 -w -c "$tmp/pbd07_coax.c" -o "$tmp/pbd07_coax.o"
"$cc" -std=c11 "${plat_cflags[@]}" -O2 -Wall -Wextra -Werror -Ipsionic/platform -I"$tmp" \
  psionic/tests/test_spill_gate_pbd07_cuda.c psionic/platform/cuda-host.c "$tmp/pbd07_coax.o" \
  -ldl -lpthread -lm -o "$tmp/test_spill_gate_pbd07_cuda"
mkdir -p "$tmp/work_plain" "$tmp/work_san" "$tmp/work_metal"
"$tmp/test_spill_gate_pbd07_cuda" "$tmp/libmock_cuda.$shlib_ext" "$tmp/work_plain"

"$cc" -std=c11 "${plat_cflags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -w \
  -c "$tmp/pbd07_coax.c" -o "$tmp/pbd07_coax_san.o"
"$cc" -std=c11 "${plat_cflags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Wall -Wextra -Werror -Ipsionic/platform -I"$tmp" \
  psionic/tests/test_spill_gate_pbd07_cuda.c psionic/platform/cuda-host.c "$tmp/pbd07_coax_san.o" \
  -ldl -lpthread -lm -o "$tmp/test_spill_gate_pbd07_cuda_san"
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  "$tmp/test_spill_gate_pbd07_cuda_san" "$tmp/libmock_cuda.$shlib_ext" "$tmp/work_san"

# 2. Apple Silicon Metal 4 hardware zero-spill verification across all 4 suites + synthetic rejection
if [[ "$(uname -s)" == "Darwin" ]]; then
  pids=()
  { printf '#pragma METAL fp contract(fast)\n'; "$coax" metal-compute psionic/lib/qwen4/kernels.coax --pkg coax=coax/lib --release; } > "$tmp/qwen4.metal" & pids+=($!)
  { printf '#pragma METAL fp contract(fast)\n'; "$coax" metal-compute psionic/lib/glimmer/metal-kernels.coax --pkg coax=coax/lib --release; } > "$tmp/glimmer.metal" & pids+=($!)
  {
    printf '#pragma METAL fp contract(fast)\n'
    "$coax" metal-compute psionic/lib/inkling/kernels.coax --pkg coax=coax/lib --release
    sed -n '/^cat >> "\$out\/inkling-kernels.metal" <<'\''INK_METAL4_COMPACT_MOE_EOF'\''$/,/^INK_METAL4_COMPACT_MOE_EOF$/{//d;p;}' psionic/platform/inkling-build.sh
  } > "$tmp/inkling.metal" & pids+=($!)
  { printf '#pragma METAL fp contract(fast)\n'; "$coax" metal-compute psionic/lib/nemochonk/metal-kernels.coax --pkg coax=coax/lib --release; } > "$tmp/nemochonk.metal" & pids+=($!)
  "$cc" -fobjc-arc -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -Ipsionic/platform \
    -c psionic/platform/metal-host.m -o "$tmp/metal-host.o" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done

  "$cc" -fobjc-arc -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -I"$tmp" -Ipsionic/platform \
    psionic/tests/test_spill_gate_pbd07.m "$tmp/pbd07_coax.o" "$tmp/metal-host.o" \
    -framework Metal -framework Foundation -ldl -lpthread -lm -o "$tmp/test_spill_gate_pbd07"
  "$tmp/test_spill_gate_pbd07" "$tmp/qwen4.metal" "$tmp/glimmer.metal" "$tmp/inkling.metal" "$tmp/nemochonk.metal" "$tmp/work_metal"
fi
