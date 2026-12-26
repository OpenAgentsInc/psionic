#!/usr/bin/env bash
# Firm reason: 5 (zero-Python build script for psionic-pplx-decider-serve linking #authority pplx-decider.coax + pplx-locate.coax + see.coax + device/{layer,plan}.coax + serve-proto.coax + Metal 4 / Coax CUDA backends).
set -euo pipefail

cd "$(dirname "$0")/../.."
. psionic/platform/coax-notes-gate.sh
out="${1:-/tmp/psionic-pplx-decider-build}"
coax="${COAX:-$PWD/coax/bin/coax}"
cc_bin="${CC:-cc}"

mkdir -p "$out/obj"

emit_c_array() {
  local sym_src="$1" sym_len="$2" in_file="$3" out_hdr="$4"
  local byte_len
  byte_len=$(wc -c < "$in_file" | tr -d '[:space:]')
  {
    printf 'static const size_t %s = %su;\n' "$sym_len" "$byte_len"
    printf 'static const unsigned char %s[] = {\n' "$sym_src"
    od -An -tx1 -v "$in_file" | awk '{for(i=1;i<=NF;i++) printf "0x%s,", $i; if(NF) printf "\n"}'
    printf '0x00\n};\n'
  } > "$out_hdr"
}

if [[ "$coax" == "skip" ]]; then
  for req in "$out/pplx-bundle.c" "$out/pplx-bundle.h" "$out/serve-proto-wrap.c" "$out/serve-proto.h" "$out/pplx-decider-cuda-src.h" "$out/pplx-decider-metal-src.h"; do
    [[ -s "$req" ]] || {
      echo "pplx-decider-build.sh: COAX=skip requires pre-emitted $req" >&2
      exit 1
    }
  done
else
  echo "[1/4] Emitting #authority Coax C libraries (pplx-decider + pplx-locate + see + plan + serve-proto)..."
  cat > "$out/pplx-bundle-entry.coax" <<EOF
#load "$PWD/psionic/lib/pplx-locate.coax";
#load "$PWD/psionic/lib/see.coax";
#load "$PWD/psionic/lib/device/plan.coax";
EOF
  psionic_coax_emit "$out/pplx-bundle.notes.jsonl" "$coax" c "$out/pplx-bundle-entry.coax" --pkg coax=coax/lib --library --release \
    --header "$out/pplx-bundle.h" > "$out/pplx-bundle.c"
  rm -f "$out/pplx-bundle-entry.coax"

  psionic_coax_emit "$out/serve-proto.notes.jsonl" "$coax" c psionic/lib/serve-proto.coax --library --release \
    --header "$out/serve-proto.h" > "$out/serve-proto.c"

  # Namespace non-sp_* exported helpers in serve-proto.c so it links cleanly alongside pplx-bundle.o.
  awk '
    /^[A-Za-z_][A-Za-z0-9_]*[[:space:]]+[A-Za-z_][A-Za-z0-9_]*\(/ {
      line = $0
      sub(/\(.*/, "", line)
      n = split(line, parts, /[[:space:]\*]+/)
      sym = parts[n]
      if (sym != "" && sym !~ /^sp_/) print "#define " sym " sp_priv_" sym
    }
  ' "$out/serve-proto.h" | sort -u > "$out/serve-proto-wrap.c"
  printf '#include "serve-proto.c"\n' >> "$out/serve-proto-wrap.c"

  echo "[2/4] Emitting Coax CUDA kernels & embedding Metal 4 / CUDA kernel sources (0 .cu files)..."
  cat > "$out/pplx-cuda-entry.coax" <<EOF
#load "$PWD/psionic/lib/device/project.coax";
#load "$PWD/psionic/lib/device/warp.coax";
#load "$PWD/psionic/lib/device/layer.coax";
EOF
  psionic_coax_emit "$out/pplx-cuda.notes.jsonl" "$coax" cuda "$out/pplx-cuda-entry.coax" --pkg coax=coax/lib --release > "$out/pplx-cuda-raw.txt"
  rm -f "$out/pplx-cuda-entry.coax"
  emit_c_array "PD_CUDA_KERNELS_SRC" "PD_CUDA_KERNELS_LEN" "$out/pplx-cuda-raw.txt" "$out/pplx-decider-cuda-src.h"
  rm -f "$out/pplx-cuda-raw.txt"
  emit_c_array "PD_METAL_KERNELS_SRC" "PD_METAL_KERNELS_LEN" "psionic/platform/pplx-decider-metal.metal" "$out/pplx-decider-metal-src.h"

  psionic_coax_trust "$out/psionic-pplx-decider-serve.trust.json" "$coax" --pkg coax=coax/lib --library -- \
    psionic/lib/pplx-decider.coax psionic/lib/pplx-locate.coax psionic/lib/see.coax psionic/lib/device/layer.coax psionic/lib/device/plan.coax
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "Emitted Coax C + CUDA/Metal sources into $out"
  exit 0
fi

common=(-std=c11 -O3 -g -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unknown-pragmas -I"$out" -Ipsionic/platform)

echo "[3/4] Compiling Coax libraries + CUDA/Metal host shims + pplx-decider-serve.c..."
"$cc_bin" "${common[@]}" -Wno-missing-field-initializers -c "$out/pplx-bundle.c" -o "$out/obj/pplx-bundle.o"
"$cc_bin" "${common[@]}" -Wno-missing-field-initializers -c "$out/serve-proto-wrap.c" -o "$out/obj/serve-proto.o"
"$cc_bin" "${common[@]}" -Wno-missing-field-initializers -Wno-misleading-indentation -c psionic/platform/cuda-host.c -o "$out/obj/cuda-host.o"
"$cc_bin" "${common[@]}" -Wno-missing-field-initializers -c psionic/platform/pplx-decider-cuda.c -o "$out/obj/pplx-decider-cuda.o"

extra_cflags=()
extra_objs=()
extra_ldflags=(-lm -lpthread)
if [[ "$(uname -s)" == "Darwin" ]]; then
  "$cc_bin" -fobjc-arc -mmacosx-version-min=15.0 -O3 -g -Wall -Wextra -Werror \
    -Ipsionic/platform -c psionic/platform/metal-host.m -o "$out/obj/metal-host.o"
  extra_objs+=("$out/obj/metal-host.o")
  extra_ldflags+=(-framework Accelerate -framework Metal -framework Foundation)
else
  extra_cflags+=(-fopenmp)
  extra_ldflags+=(-fopenmp -ldl)
fi

"$cc_bin" "${common[@]}" "${extra_cflags[@]+"${extra_cflags[@]}"}" \
  -c psionic/platform/pplx-decider-serve.c -o "$out/obj/pplx-decider-serve.o"

echo "[4/4] Linking $out/psionic-pplx-decider-serve..."
rm -f "$out/psionic-pplx-decider-serve"
"$cc_bin" -O3 -g \
  "$out/obj/pplx-decider-serve.o" \
  "$out/obj/pplx-bundle.o" \
  "$out/obj/serve-proto.o" \
  "$out/obj/cuda-host.o" \
  "$out/obj/pplx-decider-cuda.o" \
  "${extra_objs[@]+"${extra_objs[@]}"}" \
  "${extra_ldflags[@]}" -o "$out/psionic-pplx-decider-serve"
if [[ "$(uname -s)" == "Darwin" ]]; then
  codesign --force --sign - "$out/psionic-pplx-decider-serve" 2>/dev/null || true
fi
echo "Built $out/psionic-pplx-decider-serve"
