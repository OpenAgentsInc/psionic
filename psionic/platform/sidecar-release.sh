#!/usr/bin/env bash
# Firm reason: 4 (cold-verification sidecar release packager enforcing COAX_CHECK_CACHE=0 --no-check-cache, binary/Metal validation, coax.trust.v1 <binary>.trust.json receipts, and SHA256SUMS.txt; holds no product logic)
#
# Usage:
#   psionic/platform/sidecar-release.sh [--version vX.Y.Z] [--platform darwin-arm64] [--sidecars csv] [--out DIR] [--dry-run]
#   psionic/platform/sidecar-release.sh [OUT_DIR] [VERSION]
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"

version=""
platform=""
out_dir=""
sidecars_csv="${PSIONIC_RELEASE_SIDECARS:-inkling,qwen4,transcribe,manifest}"
dry_run=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      version="${2:?--version requires a value}"
      shift 2
      ;;
    --platform)
      platform="${2:?--platform requires a value}"
      shift 2
      ;;
    --sidecars)
      sidecars_csv="${2:?--sidecars requires a comma-separated list}"
      shift 2
      ;;
    --out)
      out_dir="${2:?--out requires a directory}"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    --help|-h)
      echo "usage: psionic/platform/sidecar-release.sh [--version VER] [--platform PLAT] [--sidecars CSV] [--out DIR] [--dry-run]"
      exit 0
      ;;
    -*)
      echo "sidecar-release.sh: unknown option: $1" >&2
      exit 2
      ;;
    *)
      if [[ -z "$out_dir" ]]; then
        out_dir="$1"
      elif [[ -z "$version" ]]; then
        version="$1"
      else
        echo "sidecar-release.sh: unexpected argument: $1" >&2
        exit 2
      fi
      shift
      ;;
  esac
done

os_raw="$(uname -s)"
arch_raw="$(uname -m)"
if [[ -z "$platform" ]]; then
  case "$os_raw" in
    Darwin) os_tag="darwin" ;;
    Linux)  os_tag="linux" ;;
    *)      echo "sidecar-release.sh: unsupported host OS: $os_raw" >&2; exit 1 ;;
  esac
  case "$arch_raw" in
    arm64|aarch64) arch_tag="arm64" ;;
    x86_64|amd64)  arch_tag="x64" ;;
    *)             echo "sidecar-release.sh: unsupported host arch: $arch_raw" >&2; exit 1 ;;
  esac
  platform="${os_tag}-${arch_tag}"
fi

if [[ -z "$version" ]]; then
  version="$(git -C "$repo" describe --tags --always 2>/dev/null || echo "v0.0.0-local")"
fi
out_dir="${out_dir:-$repo/psionic/build-release}"

# INVARIANTS.md Rule 3: release archives MUST bypass warm check caches completely.
export COAX_CHECK_CACHE=0
export PSIONIC_COLD_VERIFY=1
export PSIONIC_RELEASE_ARCHIVE=1

archive_name="psionic-sidecar-${version}-${platform}.tar.gz"
if [[ "$dry_run" -eq 1 ]]; then
  echo "[dry-run] archive=$out_dir/$archive_name COAX_CHECK_CACHE=$COAX_CHECK_CACHE PSIONIC_RELEASE_ARCHIVE=$PSIONIC_RELEASE_ARCHIVE sidecars=$sidecars_csv"
  exit 0
fi

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd -P)"
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/psionic-sidecar-rel.XXXXXX")"
stage_dir="$work_dir/stage"
mkdir -p "$stage_dir"
trap 'rm -rf "$work_dir"' EXIT

IFS=',' read -r -a sidecars <<< "$sidecars_csv"
expected_bins=()
expected_kernels=()

build_one_sidecar() {
  local name="$1"
  local bdir="$work_dir/build-$name"
  mkdir -p "$bdir"
  case "$name" in
    inkling)
      if [[ "$platform" == darwin-* ]]; then
        "$here/inkling-build.sh" "$bdir"
        cp -f "$bdir/psionic-inkling-serve" "$stage_dir/"
        cp -f "$bdir/psionic-inkling-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/inkling-kernels.metal" "$stage_dir/"
        expected_bins+=("psionic-inkling-serve")
        expected_kernels+=("inkling-kernels.metal")
      else
        "$here/inkling-cuda-build.sh" "$bdir"
        cp -f "$bdir/psionic-inkling-serve" "$stage_dir/"
        cp -f "$bdir/psionic-inkling-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/inkling-kernels-cuda.cu" "$stage_dir/"
        expected_bins+=("psionic-inkling-serve")
        expected_kernels+=("inkling-kernels-cuda.cu")
        if [[ -s "$bdir/inkling-kernels-cuda.ptxb" ]]; then
          cp -f "$bdir/inkling-kernels-cuda.ptxb" "$stage_dir/"
          expected_kernels+=("inkling-kernels-cuda.ptxb")
        fi
      fi
      ;;
    qwen4)
      if [[ "$platform" == darwin-* ]]; then
        "$here/qwen4-build.sh" "$bdir"
        cp -f "$bdir/psionic-qwen4-serve" "$stage_dir/"
        cp -f "$bdir/psionic-qwen4-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/qwen4-kernels.metal" "$stage_dir/"
        expected_bins+=("psionic-qwen4-serve")
        expected_kernels+=("qwen4-kernels.metal")
      else
        "$here/qwen4-cuda-build.sh" "$bdir"
        cp -f "$bdir/psionic-qwen4-serve" "$stage_dir/"
        cp -f "$bdir/psionic-qwen4-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/qwen4-kernels-cuda.cu" "$stage_dir/"
        expected_bins+=("psionic-qwen4-serve")
        expected_kernels+=("qwen4-kernels-cuda.cu")
        if [[ -s "$bdir/qwen4-kernels-cuda.ptxb" ]]; then
          cp -f "$bdir/qwen4-kernels-cuda.ptxb" "$stage_dir/"
          expected_kernels+=("qwen4-kernels-cuda.ptxb")
        fi
      fi
      ;;
    transcribe)
      if [[ "$platform" == darwin-* ]]; then
        "$here/transcribe-build.sh" "$bdir"
        cp -f "$bdir/psionic-transcribe-serve" "$stage_dir/"
        cp -f "$bdir/psionic-transcribe-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/cohere-asr-kernels.metal" "$stage_dir/"
        expected_bins+=("psionic-transcribe-serve")
        expected_kernels+=("cohere-asr-kernels.metal")
      else
        "$here/transcribe-cuda-build.sh" "$bdir"
        cp -f "$bdir/psionic-transcribe-serve" "$stage_dir/"
        cp -f "$bdir/psionic-transcribe-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/cohere-asr-kernels-cuda.cu" "$stage_dir/"
        expected_bins+=("psionic-transcribe-serve")
        expected_kernels+=("cohere-asr-kernels-cuda.cu")
      fi
      ;;
    manifest)
      "$here/manifest-build.sh" "$bdir"
      cp -f "$bdir/psionic-manifest" "$stage_dir/"
      cp -f "$bdir/psionic-manifest.trust.json" "$stage_dir/"
      expected_bins+=("psionic-manifest")
      ;;
    nemochonk)
      if [[ "$platform" == darwin-* ]]; then
        "$here/nemochonk-build.sh" "$bdir"
        cp -f "$bdir/psionic-nemochonk-serve" "$stage_dir/"
        cp -f "$bdir/psionic-nemochonk-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/nemochonk-kernels.metal" "$stage_dir/"
        expected_bins+=("psionic-nemochonk-serve")
        expected_kernels+=("nemochonk-kernels.metal")
      else
        "$here/nemochonk-cuda-build.sh" "$bdir"
        cp -f "$bdir/psionic-nemochonk-serve" "$stage_dir/"
        cp -f "$bdir/psionic-nemochonk-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/nemochonk-kernels-cuda.cu" "$stage_dir/"
        expected_bins+=("psionic-nemochonk-serve")
        expected_kernels+=("nemochonk-kernels-cuda.cu")
        if [[ -s "$bdir/nemochonk-kernels-cuda.ptxb" ]]; then
          cp -f "$bdir/nemochonk-kernels-cuda.ptxb" "$stage_dir/"
          expected_kernels+=("nemochonk-kernels-cuda.ptxb")
        fi
      fi
      ;;
    glimmer)
      if [[ "$platform" == darwin-* ]]; then
        "$here/glimmer-build.sh" "$bdir"
        cp -f "$bdir/psionic-glimmer-serve" "$stage_dir/"
        cp -f "$bdir/psionic-glimmer-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/glimmer-kernels.metal" "$stage_dir/"
        expected_bins+=("psionic-glimmer-serve")
        expected_kernels+=("glimmer-kernels.metal")
      else
        "$here/glimmer-cuda-build.sh" "$bdir"
        cp -f "$bdir/psionic-glimmer-serve" "$stage_dir/"
        cp -f "$bdir/psionic-glimmer-serve.trust.json" "$stage_dir/"
        cp -f "$bdir/glimmer-kernels-cuda.cu" "$stage_dir/"
        expected_bins+=("psionic-glimmer-serve")
        expected_kernels+=("glimmer-kernels-cuda.cu")
        if [[ -s "$bdir/glimmer-kernels-cuda.ptxb" ]]; then
          cp -f "$bdir/glimmer-kernels-cuda.ptxb" "$stage_dir/"
          expected_kernels+=("glimmer-kernels-cuda.ptxb")
        fi
      fi
      ;;
    csm)
      "$here/csm-build.sh" "$bdir"
      cp -f "$bdir/psionic-csm-serve" "$stage_dir/"
      cp -f "$bdir/psionic-csm-serve.trust.json" "$stage_dir/"
      expected_bins+=("psionic-csm-serve")
      if [[ -s "$bdir/csm-kernels.metal" ]]; then
        cp -f "$bdir/csm-kernels.metal" "$stage_dir/"
        expected_kernels+=("csm-kernels.metal")
      fi
      ;;
    decision)
      "$here/decision-build.sh" "$bdir"
      cp -f "$bdir/psionic-decision-serve" "$stage_dir/"
      cp -f "$bdir/psionic-decision-serve.trust.json" "$stage_dir/"
      expected_bins+=("psionic-decision-serve")
      if [[ -s "$bdir/decision-metal.metal" ]]; then
        cp -f "$bdir/decision-metal.metal" "$stage_dir/"
        expected_kernels+=("decision-metal.metal")
      fi
      ;;
    embed)
      "$here/embed-build.sh" "$bdir"
      cp -f "$bdir/psionic-embed-serve" "$stage_dir/"
      cp -f "$bdir/psionic-embed-serve.trust.json" "$stage_dir/"
      expected_bins+=("psionic-embed-serve")
      ;;
    *)
      echo "sidecar-release.sh: unknown sidecar target '$name'" >&2
      exit 2
      ;;
  esac
}

for sc in "${sidecars[@]}"; do
  sc="${sc#"${sc%%[![:space:]]*}"}"
  sc="${sc%"${sc##*[![:space:]]}"}"
  [[ -n "$sc" ]] || continue
  echo "[release] Cold-building sidecar '$sc' (COAX_CHECK_CACHE=0 --no-check-cache)..."
  build_one_sidecar "$sc"
done

[[ ${#expected_bins[@]} -gt 0 ]] || { echo "sidecar-release.sh: zero binaries staged" >&2; exit 1; }

# 1. Verify binaries (file + lipo on Darwin) and <binary>.trust.json receipts
for bin_name in "${expected_bins[@]}"; do
  bin_path="$stage_dir/$bin_name"
  trust_path="$stage_dir/${bin_name}.trust.json"
  [[ -x "$bin_path" ]] || { echo "sidecar-release.sh: missing executable $bin_path" >&2; exit 1; }
  [[ -s "$trust_path" ]] || { echo "sidecar-release.sh: missing trust receipt $trust_path" >&2; exit 1; }

  file_desc="$(file "$bin_path")"
  if [[ "$platform" == darwin-* ]]; then
    echo "$file_desc" | grep -q "Mach-O" || { echo "sidecar-release.sh: expected Mach-O binary for $bin_name, got: $file_desc" >&2; exit 1; }
    lipo_archs="$(lipo -archs "$bin_path")"
    want_arch="arm64"
    [[ "$platform" == darwin-x64 ]] && want_arch="x86_64"
    echo " $lipo_archs " | grep -q " $want_arch " || { echo "sidecar-release.sh: expected arch $want_arch in $bin_name, got: $lipo_archs" >&2; exit 1; }
  else
    echo "$file_desc" | grep -q "ELF" || { echo "sidecar-release.sh: expected ELF binary for $bin_name, got: $file_desc" >&2; exit 1; }
  fi

  python3 - "$trust_path" "$bin_name" <<'PY'
import json, sys
trust_path, bin_name = sys.argv[1:3]
doc = json.load(open(trust_path, "r", encoding="utf-8"))
assert doc.get("schema") == "coax.trust.v1", f"{bin_name}: expected coax.trust.v1, got {doc.get('schema')!r}"
comp = doc.get("compiler") or {}
assert comp.get("version") and comp.get("sha256"), f"{bin_name}: missing compiler provenance in {trust_path}"
summary = doc.get("summary") or {}
assert int(summary.get("root_count", 0)) >= 1, f"{bin_name}: root_count < 1 in {trust_path}"
for eq in doc.get("equivalent_mutants") or []:
    assert eq.get("has_reason") is True, f"{bin_name}: equivalent mutant missing reason at {eq}"
PY
done

# 2. Verify every staged Metal shader with xcrun metal -fsyntax-only on Darwin
if [[ "$os_raw" == "Darwin" ]] && xcrun -sdk macosx --find metal >/dev/null 2>&1; then
  metal_std="metal3.1"
  if printf 'kernel void _oa_probe() {}\n' | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    metal_std="metal4.0"
  fi
  for k_name in ${expected_kernels[@]+"${expected_kernels[@]}"}; do
    if [[ "$k_name" == *.metal ]]; then
      xcrun -sdk macosx metal -std="$metal_std" -Wno-unused-variable -fsyntax-only "$stage_dir/$k_name"
    fi
  done
fi

# 3. Package psionic-sidecar-<version>-<platform>.tar.gz (bundling binaries, kernels, and <binary>.trust.json)
archive_path="$out_dir/$archive_name"
rm -f "$archive_path" "$out_dir/SHA256SUMS.txt"
stage_entries=()
while IFS= read -r entry; do
  [[ -n "$entry" ]] && stage_entries+=("$entry")
done < <(cd "$stage_dir" && LC_ALL=C ls -1)

COPYFILE_DISABLE=1 tar -czf "$archive_path" -C "$stage_dir" "${stage_entries[@]}"

# Publish standalone <binary>.trust.json receipts alongside the archive and compute SHA256SUMS.txt
sum_targets=("$archive_name")
for bin_name in "${expected_bins[@]}"; do
  cp -f "$stage_dir/${bin_name}.trust.json" "$out_dir/${bin_name}.trust.json"
  sum_targets+=("${bin_name}.trust.json")
done

(
  cd "$out_dir"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${sum_targets[@]}" > SHA256SUMS.txt
    shasum -a 256 -c SHA256SUMS.txt >/dev/null
  else
    sha256sum "${sum_targets[@]}" > SHA256SUMS.txt
    sha256sum -c SHA256SUMS.txt >/dev/null
  fi
)

echo "[release] Packaged $archive_path and $out_dir/SHA256SUMS.txt (${#expected_bins[@]} binaries + coax.trust.v1 receipts)"
