#!/usr/bin/env bash
# Firm reason: 5 (thin build wrapper around coax cuda, coax c, C/C++ compilers, and optional NVRTC/ptxas .ptxb bundle packing; holds no runtime logic)
# Builds the native Psionic NVIDIA CUDA runtime & OpenAI HTTP SSE server for Meta Muse Glimmer 1.5 (30B + DFlash-2 + SuffixDrafter):
#   - glimmer-kernels-cuda.cu   (emitted from psionic/lib/glimmer/cuda-kernels.coax via coax cuda)
#   - glimmer-kernels-cuda.ptxb (precompiled native CUBIN + PTX fallback bundle when NVRTC+ptxas is present)
#   - psionic-glimmer-serve     (local HTTP /v1/chat/completions SSE server + CLI runner on CUDA)
# Usage: psionic/platform/glimmer-cuda-build.sh [OUT_DIR]
#        COAX=skip psionic/platform/glimmer-cuda-build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
. "$here/coax-notes-gate.sh"

coax="${COAX:-}"
if [[ "$coax" != "skip" && -z "$coax" ]]; then
  wt_main="$(git -C "$repo" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}' || true)"
  for cand in "$repo" "$repo/vendor/coax" ${wt_main:+"$wt_main" "$wt_main/vendor/coax"} "$repo/.." "$repo/../.."; do
    [[ -d "$cand/coax" ]] || continue
    cand_abs="$(cd "$cand" && pwd -P)"
    prov="$cand_abs/coax/provenance.sh"
    coax_root="$(cd "$(dirname "$(cd "$cand_abs/coax" && pwd -P)")" && pwd -P 2>/dev/null || printf '%s' "$cand_abs")"
    verify_coax_dir() {
      local dir="$1"
      [[ -x "$dir/coax" && -x "$dir/provenance-check" && -f "$dir/provenance.record" ]] || return 1
      "$prov" verify "$coax_root" "$dir/coax" "$dir/provenance-check" "$dir/provenance.record" >/dev/null 2>&1
    }
    if [[ -x "$prov" ]]; then
      if verify_coax_dir "$cand_abs/coax/bin"; then
        coax="$cand_abs/coax/bin/coax"
        break
      fi
      fp="$("$prov" fingerprint "$coax_root" 2>/dev/null || true)"
      cache_dir="${COAX_RELEASE_CACHE:-$HOME/.cache/coax-release}/$fp"
      if [[ -n "$fp" ]] && verify_coax_dir "$cache_dir"; then
        coax="$cache_dir/coax"
        break
      fi
      main_wt="$(git -C "$cand_abs" worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0, 10); exit}')"
      if [[ -n "$main_wt" ]] && verify_coax_dir "$main_wt/coax/bin"; then
        coax="$main_wt/coax/bin/coax"
        break
      elif [[ -x "$cand_abs/coax/build.sh" ]]; then
        "$cand_abs/coax/build.sh"
        coax="$cand_abs/coax/bin/coax"
        break
      fi
    elif [[ -x "$cand_abs/coax/bin/coax" ]]; then
      coax="$cand_abs/coax/bin/coax"
      break
    fi
  done
fi

out="${1:-$repo/psionic/build-glimmer}"
mkdir -p "$out/obj"

if [[ "$coax" == "skip" ]]; then
  [[ -s "$out/glimmer-kernels-cuda.cu" && -s "$out/obj/glimmer-config-gen.c" && -s "$out/obj/glimmer-config-gen.h" && -s "$out/obj/serve-boundary.c" && -s "$out/obj/serve-boundary.h" && -s "$out/psionic-glimmer-serve.seccomp.h" ]] || {
    echo "glimmer-cuda-build.sh: COAX=skip requires pre-emitted $out/glimmer-kernels-cuda.cu, $out/obj/{glimmer-config-gen,serve-boundary}.{c,h}, and $out/psionic-glimmer-serve.seccomp.h" >&2
    exit 1
  }
else
  [[ -x "$coax" ]] || { echo "glimmer-cuda-build.sh: coax not found (run coax/build.sh or set COAX)" >&2; exit 1; }
  coax_lib="${COAX_LIB_DIR:-}"
  if [[ -z "$coax_lib" ]]; then
    for d in "$repo/coax/lib" "$repo/vendor/coax/coax/lib" "$repo/../coax/lib" "$repo/../../coax/lib" "$(cd "$(dirname "$coax")/.." && pwd -P)/lib"; do
      if [[ -d "$d" ]]; then
        coax_lib="$(cd "$d" && pwd -P)"
        break
      fi
    done
  fi
  [[ -d "$coax_lib" ]] || { echo "glimmer-cuda-build.sh: coax/lib not found" >&2; exit 1; }
  coax_pkg=(--pkg "coax=$coax_lib")

  gl_bundle="$out/obj/glimmer-coax-bundle.coax"
  cat > "$gl_bundle" <<EOF
#load "$repo/psionic/lib/glimmer/config.coax";
#load "$repo/psionic/lib/qwen4/ngram-ast-draft.coax";
EOF

  pids=()
  psionic_coax_emit "$out/glimmer-kernels-cuda.notes.jsonl" "$coax" cuda "$repo/psionic/lib/glimmer/cuda-kernels.coax" "${coax_pkg[@]}" --release > "$out/glimmer-kernels-cuda.cu" & pids+=($!)
  psionic_coax_emit "$out/glimmer-config.notes.jsonl" "$coax" c "$gl_bundle" "${coax_pkg[@]}" --release --library --header "$out/obj/glimmer-config-gen.h" > "$out/obj/glimmer-config-gen.c" & pids+=($!)
  psionic_coax_sandbox "$out" "psionic-glimmer-serve" "$coax" "${coax_pkg[@]}" --library -- \
    "$repo/psionic/lib/glimmer/config.coax" \
    "$repo/psionic/lib/qwen4/ngram-ast-draft.coax" \
    "$repo/psionic/lib/kernel-spill-policy.coax" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done
fi

if [[ "${EMIT_ONLY:-0}" == "1" ]]; then
  echo "emitted $out/glimmer-kernels-cuda.cu and $out/obj/glimmer-config-gen.{c,h}"
  exit 0
fi

cc="${CC:-cc}"
cxx="${CXX:-c++}"
cflags=(-std=c11 -O3 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -I"$out/obj" -I"$here")
cxxflags=(-x c++ -std=c++17 -O3 -Wall -Wextra -Werror -DGL_METAL_SERVE_ONLY -I"$out/obj" -I"$here")

compat_objs=()
compat_ldflags=()
if [[ "$(uname -s)" == "Linux" ]]; then
  "$cc" -std=gnu17 -U_GNU_SOURCE -O3 -Wall -Wextra -Werror -c "$here/linux-glibc-compat.c" -o "$out/obj/linux-glibc-compat.o"
  compat_objs+=("$out/obj/linux-glibc-compat.o")
  compat_ldflags+=(-static-libstdc++ -static-libgcc -Wl,--wrap=fmod -Wl,--wrap=fmodf -Wl,--wrap=hypot -Wl,--wrap=hypotf)
fi

pids=()
"$cc" -std=c11 -O3 -Wno-unused-function -Wno-unused-variable -c "$out/obj/glimmer-config-gen.c" -o "$out/obj/glimmer-config.o" & pids+=($!)
"$cc" -std=c11 -O3 -Wno-unused-function -Wno-unused-variable -c "$out/obj/serve-boundary.c" -o "$out/obj/serve-boundary.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/cuda-host.c" -o "$out/obj/cuda-host.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/parent-watch.c" -o "$out/obj/parent-watch.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/cuda-cc-worker.c" -o "$out/obj/cuda-cc-worker.o" & pids+=($!)
"$cc" "${cflags[@]}" -c "$here/glimmer-cuda.c" -o "$out/obj/glimmer-cuda.o" & pids+=($!)
"$cxx" "${cxxflags[@]}" -I"$out" -DPSIONIC_SANDBOX_HEADER=\"psionic-glimmer-serve.seccomp.h\" -DPSIONIC_HAS_SERVE_BOUNDARY_COAX=1 -c "$here/glimmer-cuda.c" -o "$out/obj/glimmer-serve.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

"$cxx" -O3 "$out/obj/glimmer-serve.o" "$out/obj/glimmer-cuda.o" "$out/obj/glimmer-config.o" "$out/obj/serve-boundary.o" "$out/obj/parent-watch.o" "$out/obj/cuda-cc-worker.o" "$out/obj/cuda-host.o" "${compat_objs[@]}" \
  "${compat_ldflags[@]}" -ldl -lpthread -lm -o "$out/psionic-glimmer-serve"

ptx_bundle="${PTX_BUNDLE:-auto}"
if [[ "$ptx_bundle" != "0" ]]; then
  nvrtc_so="${NVRTC_SO:-}"
  ptxas_bin="${PTXAS:-}"
  if [[ -z "$nvrtc_so" ]]; then
    for cand in \
      /usr/local/cuda/lib64/libnvrtc.so \
      /opt/cuda/lib64/libnvrtc.so \
      /usr/lib/x86_64-linux-gnu/libnvrtc.so \
      /usr/lib/libnvrtc.so \
      "$HOME/.openagents/cuda/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"; do
      [[ -f "$cand" ]] && { nvrtc_so="$cand"; break; }
    done
  fi
  if [[ -z "$ptxas_bin" ]]; then
    if command -v ptxas >/dev/null 2>&1; then
      ptxas_bin="$(command -v ptxas)"
    elif [[ -x /usr/local/cuda/bin/ptxas ]]; then
      ptxas_bin=/usr/local/cuda/bin/ptxas
    elif [[ -x /opt/cuda/bin/ptxas ]]; then
      ptxas_bin=/opt/cuda/bin/ptxas
    elif [[ -x "$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas" ]]; then
      ptxas_bin="$HOME/.openagents/cuda/nvidia/cuda_nvcc/bin/ptxas"
    fi
  fi
  if [[ -n "$nvrtc_so" && -n "$ptxas_bin" ]]; then
    nvrtc_dir="$(dirname "$nvrtc_so")"
    LD_LIBRARY_PATH="${nvrtc_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python3 - "$out/glimmer-kernels-cuda.cu" "$out/glimmer-kernels-cuda.ptxb" "$nvrtc_so" "$ptxas_bin" "${SM_ARCHS:-80,86,89,90,100,103,120}" "${SM_ARCHS:+1}" "$repo/psionic/lib/kernel-spill-policy.coax" << 'PY'
import ctypes, hashlib, os, re, struct, subprocess, sys, tempfile

cu_path, out_path, nvrtc_so, ptxas_bin, sm_csv, explicit_sms, policy_path = sys.argv[1:8]
waivers = {m.group(1): int(m.group(2)) for m in re.finditer(r'allow_spill\("([^"]+)",\s*(\d+),\s*"([^"]+)"\)', open(policy_path, "r", encoding="utf-8").read()) if m.group(3).strip()}
strict_gate = os.environ.get("PSIONIC_STRICT_SPILL_GATE", "") in ("1", "true", "yes", "on") or os.environ.get("PSIONIC_ASSERT_ZERO_SPILL", "") in ("1", "true", "yes", "on")
sms = [int(x.strip()) for x in sm_csv.split(",") if x.strip()]
nvrtc = ctypes.CDLL(nvrtc_so)
src = open(cu_path, "rb").read()

items = []
with tempfile.TemporaryDirectory() as td:
    for sm in sms:
        prog = ctypes.c_void_p()
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"glimmer.cu", 0, None, None) != 0:
            raise SystemExit("nvrtcCreateProgram failed")
        arch_opt = f"--gpu-architecture=compute_{sm}".encode()
        opts = (ctypes.c_char_p * 2)(arch_opt, b"--std=c++17")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        if rc != 0:
            if not explicit_sms and items:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                continue
            if log_sz.value > 1:
                log = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, log)
                sys.stderr.write(log.value.decode("utf-8", "replace"))
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if explicit_sms:
                raise SystemExit(f"nvrtcCompileProgram failed for sm_{sm} (rc={rc})")
            continue
        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        ptx_bytes = ptx_buf.raw[:ptx_sz.value].rstrip(b"\x00")
        ptx_file = os.path.join(td, f"sm_{sm}.ptx")
        cubin_file = os.path.join(td, f"sm_{sm}.cubin")
        open(ptx_file, "wb").write(ptx_bytes)
        pr = subprocess.run([ptxas_bin, "-v", f"-arch=sm_{sm}", ptx_file, "-o", cubin_file], capture_output=True)
        if pr.returncode != 0:
            if explicit_sms:
                sys.stderr.write(pr.stderr.decode("utf-8", "replace"))
                raise SystemExit(f"ptxas failed for sm_{sm} (rc={pr.returncode})")
            continue
        log_txt = (pr.stderr + pr.stdout).decode("utf-8", "replace")
        cur_fn, regs, st, ss, sl, bad = None, 0, 0, 0, 0, []
        def flush():
            if cur_fn is None: return
            eff = max(ss, sl, st) if strict_gate else max(ss, sl)
            if eff > 0 and eff > waivers.get(cur_fn, 0):
                bad.append(f"(kernel={cur_fn}, regs={regs}, spill_stores={ss}, spill_loads={sl}, stack_frame={st})")
        for ln in log_txt.splitlines():
            m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
            if m_fn:
                flush()
                cur_fn, regs, st, ss, sl = m_fn.group(1), 0, 0, 0, 0
            elif cur_fn is not None:
                m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
                if m_sp:
                    st += int(m_sp.group(1)); ss += int(m_sp.group(2)); sl += int(m_sp.group(3))
                m_rg = re.search(r"Used\s+(\d+)\s+registers", ln)
                if m_rg:
                    regs = int(m_rg.group(1))
        flush()
        if bad:
            raise SystemExit(f"zero-spill gate failed on sm_{sm}: " + "; ".join(bad))
        cubin_bytes = open(cubin_file, "rb").read()
        items.append((1, sm, cubin_bytes, hashlib.sha256(cubin_bytes).digest()))
        items.append((0, sm, ptx_bytes, hashlib.sha256(ptx_bytes).digest()))
    if not items:
        raise SystemExit(f"glimmer-cuda-build.sh: NVRTC/ptxas supported none of requested arches ({sm_csv})")

items.sort(key=lambda x: (x[1], -x[0]))
header_size, entry_size = 16, 56
offset = ((header_size + len(items) * entry_size) + 7) & ~7
table, payloads = bytearray(), bytearray()
cur = offset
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

head_pad = offset - (header_size + len(table))
tmp = out_path + f".tmp.{os.getpid()}"
with open(tmp, "wb") as f:
    f.write(struct.pack("<6sHII", b"PSPTX1", 1, len(items), 0))
    f.write(table)
    if head_pad:
        f.write(b"\x00" * head_pad)
    f.write(payloads)
os.replace(tmp, out_path)
PY
  elif [[ "$ptx_bundle" == "1" ]]; then
    echo "glimmer-cuda-build.sh: PTX_BUNDLE=1 requested but libnvrtc/ptxas not found" >&2
    exit 1
  fi
fi

echo "built $out/psionic-glimmer-serve"
