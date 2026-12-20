#!/usr/bin/env bash
# Firm reason: 5 (end-to-end OS confinement & HTTP attestation test driver building and exercising psionic-{qwen4,glimmer,inkling,decision,nemochonk}-serve).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
build_root="${1:-}"
sidecars="${PBD08_SIDECARS:-decision,inkling,qwen4,glimmer,nemochonk}"

cleanup_dir=""
if [[ -z "$build_root" ]]; then
  build_root="$(mktemp -d "${TMPDIR:-/tmp}/psionic-pbd08-build.XXXXXX")"
  cleanup_dir="$build_root"
  trap '[[ -n "$cleanup_dir" ]] && rm -rf "$cleanup_dir"' EXIT
fi

IFS=',' read -r -a wanted <<< "$sidecars"
for sc in "${wanted[@]}"; do
  sc="${sc// /}"
  [[ -z "$sc" ]] && continue
  sub="$build_root/$sc"
  bin="$sub/psionic-${sc}-serve"
  if [[ -x "$build_root/psionic-${sc}-serve" ]]; then
    continue
  fi
  if [[ ! -x "$bin" ]]; then
    mkdir -p "$sub"
    echo "[PBD-08] Building psionic-${sc}-serve -> $sub ..."
    if [[ "$(uname -s)" == "Darwin" ]]; then
      "$repo/psionic/platform/${sc}-build.sh" "$sub"
    else
      if [[ "$sc" == "decision" ]]; then
        "$repo/psionic/platform/decision-build.sh" "$sub"
      else
        "$repo/psionic/platform/${sc}-cuda-build.sh" "$sub"
      fi
    fi
  fi
done

python3 "$here/test_sidecar_confinement_pbd08.py" --build-root "$build_root" --sidecars "$sidecars"
