#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around parakeet-build.coax + coax --notes --json / --trust receipts; holds no runtime logic).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"
tool="$here/../../coax/web/tool.sh"
if [[ ! -x "$tool" && -x "$here/../../../../coax/web/tool.sh" ]]; then tool="$here/../../../../coax/web/tool.sh"; fi
if [[ ! -x "$tool" && -x "coax/web/tool.sh" ]]; then tool="coax/web/tool.sh"; fi
"$tool" "$here/parakeet-build.coax" "$@"
out="${1:-$repo/psionic/build/parakeet}"
coax_bin="${COAX:-$repo/coax/bin/coax}"
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
if [[ -x "$coax_bin" && -d "$coax_lib" ]]; then
  psionic_coax_emit "$out/parakeet.notes.jsonl" "$coax_bin" c "$repo/psionic/lib/parakeet/fast.coax" --pkg "coax=$coax_lib" --release --library > /dev/null
  psionic_coax_trust "$out/psionic-parakeet.trust.json" "$coax_bin" --pkg "coax=$coax_lib" --library -- \
    "$repo/psionic/lib/parakeet/fast.coax" \
    "$repo/psionic/lib/parakeet/file.coax"
fi
