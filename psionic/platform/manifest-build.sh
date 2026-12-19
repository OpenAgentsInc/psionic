#!/usr/bin/env bash
# Firm reason: 5 (thin build wrapper around coax c --library and clang for psionic-manifest; holds no runtime logic)
# Builds psionic-manifest CLI (sign, verify, diff, extract-delta, apply-delta, keygen)
# backed by #authority psionic/lib/{tensor-manifest,tensor-manifest-pq,tensor-delta-sync}.coax.
# Usage: psionic/platform/manifest-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"
coax="${COAX:-$repo/coax/bin/coax}"
[[ -x "$coax" ]] || { echo "manifest-build.sh: coax not found at $coax (run ./coax/build.sh)" >&2; exit 1; }
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
out="${1:-$repo/psionic/build}"
mkdir -p "$out/obj"

bundle_src="$out/obj/psionic-manifest-coax.coax"
cat > "$bundle_src" <<EOF
#load "$repo/psionic/lib/tensor-manifest-pq.coax";
#load "$repo/psionic/lib/tensor-delta-sync.coax";
EOF

psionic_coax_emit "$out/psionic-manifest-coax.notes.jsonl" "$coax" c "$bundle_src" --pkg "coax=$coax_lib" --release --library --header "$out/obj/psionic-manifest-coax.h" > "$out/obj/psionic-manifest-coax.c"
psionic_coax_trust "$out/psionic-manifest.trust.json" "$coax" --pkg "coax=$coax_lib" --library -- \
  "$repo/psionic/lib/tensor-manifest-pq.coax" \
  "$repo/psionic/lib/tensor-delta-sync.coax"

cc="${COAX_CC:-cc}"
"$cc" -std=c11 -O2 -Wno-unused-function -Wno-unused-variable -c "$out/obj/psionic-manifest-coax.c" -o "$out/obj/psionic-manifest-coax.o"
"$cc" -std=c11 -O2 -Wall -Wextra -Werror -I"$here" -I"$out/obj" -c "$here/psionic-manifest.c" -o "$out/obj/psionic-manifest.o"
"$cc" -O2 "$out/obj/psionic-manifest-coax.o" "$out/obj/psionic-manifest.o" -lm -o "$out/psionic-manifest"
echo "built $out/psionic-manifest"
