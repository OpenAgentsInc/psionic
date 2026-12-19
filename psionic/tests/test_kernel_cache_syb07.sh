#!/usr/bin/env bash
# Firm reason: 5 (thin build-and-run wrapper around coax c, clang, and test_kernel_cache_syb07.m; holds no test logic)
set -euo pipefail
cd "$(dirname "$0")/../.."

coax=${COAX:-$PWD/coax/bin/coax}
cc=${COAX_CC:-clang}
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: Metal SYB-07 test requires macOS"
  exit 0
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/psionic-syb07-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/syb07_coax.coax" <<EOF
#load "$PWD/psionic/lib/cache-security.coax";
#load "$PWD/psionic/lib/memory-budget.coax";
EOF

"$coax" c "$tmp/syb07_coax.coax" --library --pkg coax=coax/lib --release --header "$tmp/syb07_coax.h" > "$tmp/syb07_coax.c"
"$cc" -std=c11 -mmacosx-version-min=15.0 -O2 -w -c "$tmp/syb07_coax.c" -o "$tmp/syb07_coax.o"
"$cc" -std=c11 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -Ipsionic/platform -dynamiclib psionic/tests/tpu_mock_pjrt.c -o "$tmp/libmock_pjrt.dylib"
"$cc" -std=c11 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -Ipsionic/platform -c psionic/platform/tpu-host.c -o "$tmp/tpu-host.o"
"$cc" -fobjc-arc -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -Ipsionic/platform -c psionic/platform/metal-host.m -o "$tmp/metal-host.o"
"$cc" -fobjc-arc -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -I"$tmp" -Ipsionic/platform \
  psionic/tests/test_kernel_cache_syb07.m "$tmp/syb07_coax.o" "$tmp/metal-host.o" "$tmp/tpu-host.o" \
  -framework Metal -framework Foundation -ldl -lpthread -lm -o "$tmp/test_kernel_cache_syb07"

mkdir -p "$tmp/work"
"$tmp/test_kernel_cache_syb07" psionic/platform/decision-metal.metal "$tmp/libmock_pjrt.dylib" "$tmp/work"
