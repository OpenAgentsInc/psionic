#!/usr/bin/env bash
# Firm reason: 5 (only execs the Coax build tool; no build logic lives here).
here="$(cd "$(dirname "$0")" && pwd -P)"
tool="$here/../../coax/web/tool.sh"
if [[ ! -x "$tool" && -x "$here/../../../../coax/web/tool.sh" ]]; then tool="$here/../../../../coax/web/tool.sh"; fi
if [[ ! -x "$tool" && -x "coax/web/tool.sh" ]]; then tool="coax/web/tool.sh"; fi
exec "$tool" "$here/parakeet-build.coax" "$@"
