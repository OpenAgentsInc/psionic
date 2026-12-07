#!/usr/bin/env bash
# Firm reason: 5 (thin wrapper around coax cuda, coax c, nvcc .ptxb bundle packer, and gcc/g++; holds no runtime logic)
# Builds the native Psionic NVIDIA CUDA (.ptxb) runtime for DeepSeek-V4.1 (Maya-S & Exact FP4/FP8):
#   - deepseek-kernels-cuda.cu   (emitted from psionic/lib/deepseek/cuda-kernels.coax via coax cuda)
#   - deepseek-kernels-cuda.ptxb (PSPTX1 native CUBIN + PTX bundle)
#   - psionic-deepseek-serve     (unified OpenAI /v1/chat/completions SSE + <｜DSML｜ calls> server on CUDA)
# Usage: psionic/platform/deepseek-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
coax="${COAX:-}"
coax_dir="$repo/coax"
if [[ ! -d "$coax_dir" && -d "$repo/vendor/coax/coax" ]]; then coax_dir="$repo/vendor/coax/coax"; fi
if [[ "$coax" != "skip" && -z "$coax" ]]; then
  if [[ -x "$coax_dir/bin/coax" ]]; then
    coax="$coax_dir/bin/coax"
  fi
fi

out="${1:-$repo/psionic/build-deepseek-cuda}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/deepseek-kernels-cuda.cu" && -s "$out/obj/deepseek-ds5-coax.c" && -s "$out/obj/deepseek-ds5-coax.h" ]] || {
    echo "deepseek-cuda-build.sh: COAX=skip requires pre-emitted .cu and deepseek-ds5-coax.{c,h}" >&2
    exit 1
  }
else
  [[ -x "$coax" ]] || { echo "deepseek-cuda-build.sh: coax not found at ${coax:-$coax_dir/bin/coax}" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-$coax_dir/lib}"
  if [[ ! -d "$coax_lib" ]]; then coax_lib="$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; fi
  coax_pkg=(--pkg "coax=$coax_lib")
  "$coax" cuda "$repo/psionic/lib/deepseek/cuda-kernels.coax" "${coax_pkg[@]}" --release > "$out/deepseek-kernels-cuda.cu"
  "$coax" c "$repo/psionic/lib/deepseek/ds5-coax-bundle.coax" "${coax_pkg[@]}" --release --library --header "$out/obj/deepseek-ds5-coax.h" > "$out/obj/deepseek-ds5-coax.c"
fi

nvcc_bin="${NVCC:-}"
if [[ -z "$nvcc_bin" ]] && command -v nvcc >/dev/null 2>&1; then nvcc_bin="$(command -v nvcc)"; fi
if [[ -n "$nvcc_bin" && -x "$nvcc_bin" ]]; then
  nvcc_real="$(readlink -f "$nvcc_bin" 2>/dev/null || printf '%s' "$nvcc_bin")"
  nvcc_root="$(cd "$(dirname "$nvcc_real")/.." && pwd)"
  nvcc_flags=(--fmad=false --prec-div=true --prec-sqrt=true --ftz=false --std=c++17)
  [[ -d "$nvcc_root/include" ]] && nvcc_flags+=(-I"$nvcc_root/include")
  if [[ -d "/nix/store" ]]; then
    for d in /nix/store/*cuda_cudart*/include; do [[ -f "$d/cuda_runtime.h" ]] && nvcc_flags+=(-I"$d") && break; done
    for d in /nix/store/*cuda_cccl*/include; do [[ -d "$d" ]] && nvcc_flags+=(-I"$d") && break; done
  fi

  nvcc_src="$out/obj/deepseek-kernels-nvcc.cu"
  sed -e '/^typedef signed char int8_t;/d' -e '/^typedef unsigned char uint8_t;/d' \
      -e '/^#define INT64_/d' -e '/^#define UINT64_/d' \
      -e '1i#include <stdint.h>' "$out/deepseek-kernels-cuda.cu" > "$nvcc_src"

  req_cubin="${CUBIN_ARCHES:-89}"
  req_ptx="${PTX_ARCHES:-89}"
  bundle_args=()
  for sm in $req_cubin; do
    cubin_f="$out/obj/deepseek-sm${sm}.cubin"
    "$nvcc_real" "${nvcc_flags[@]}" -Xptxas -v -cubin -arch="sm_${sm}" "$nvcc_src" -o "$cubin_f"
    bundle_args+=("cubin:${sm}:${cubin_f}")
  done
  for sm in $req_ptx; do
    ptx_f="$out/obj/deepseek-sm${sm}.ptx"
    "$nvcc_real" "${nvcc_flags[@]}" --ptx -arch="compute_${sm}" "$nvcc_src" -o "$ptx_f"
    bundle_args+=("ptx:${sm}:${ptx_f}")
  done

  python3 - "$out/deepseek-kernels-cuda.ptxb" "${bundle_args[@]}" << 'PY'
import hashlib, os, struct, sys
out_path = sys.argv[1]
items = []
for spec in sys.argv[2:]:
    kind, sm_s, path = spec.split(":", 2)
    flags = 1 if kind == "cubin" else 0
    with open(path, "rb") as f:
        data = f.read()
    if flags == 0:
        data = data.rstrip(b"\x00")
    items.append((flags, int(sm_s), data, hashlib.sha256(data).digest()))
items.sort(key=lambda x: (x[1], -x[0]))
offset = ((16 + len(items) * 56) + 7) & ~7
table, payloads, cur = bytearray(), bytearray(), offset
for flags, sm, data, digest in items:
    pad = ((cur + 7) & ~7) - cur
    if pad:
        payloads.extend(b"\x00" * pad)
        cur += pad
    table.extend(struct.pack("<IIQQ32s", sm, flags, cur, len(data), digest))
    payloads.extend(data)
    if flags == 0:
        payloads.append(0)
        cur += len(data) + 1
    else:
        cur += len(data)
head_pad = offset - (16 + len(table))
with open(out_path, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
print(f"packed {out_path} ({os.path.getsize(out_path)} bytes, {len(items)} slices)")
PY
fi

cc_bin="${CC:-cc}"
cxx_bin="${CXX:-c++}"
san_flags=()
if [[ "${SANITIZE:-0}" == "1" ]]; then
  san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
fi

"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -c "$here/cuda-host.c" -o "$out/obj/cuda-host.o"
"$cc_bin" -std=c11 -O3 -ffp-contract=off -fno-fast-math "${san_flags[@]}" -I"$out/obj" -c "$out/obj/deepseek-ds5-coax.c" -o "$out/obj/deepseek-ds5-coax.o"
"$cc_bin" -std=c11 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-cuda.c" -o "$out/obj/deepseek-cuda.o"
"$cxx_bin" -std=c++17 -O3 -Wall -Wextra -Werror "${san_flags[@]}" -I"$here" -I"$out/obj" -c "$here/deepseek-serve.cc" -o "$out/obj/deepseek-serve.o"

"$cxx_bin" -O3 "${san_flags[@]}" \
  "$out/obj/deepseek-serve.o" "$out/obj/deepseek-cuda.o" "$out/obj/deepseek-ds5-coax.o" "$out/obj/cuda-host.o" \
  -ldl -lm -lpthread -o "$out/psionic-deepseek-serve"

"$cc_bin" -std=c11 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${san_flags[@]}" \
  -I"$out/obj" "$repo/psionic/tools/deepseek-maya-quantize.c" "$out/obj/deepseek-ds5-coax.o" \
  -lm -lpthread -o "$out/psionic-deepseek-maya-quantize"

echo "built $out/psionic-deepseek-serve and $out/psionic-deepseek-maya-quantize"

echo "built $out/psionic-deepseek-serve"
