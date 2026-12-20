#!/usr/bin/env bash
# Firm reason: 5 (thin build, unit, and live ephemeral-port SSE wrapper around test_psionic_wire_v2.c, test_psionic_wire_v2_sidecars.cc, psionic-qwen4-serve, and psionic-glimmer-serve)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
cd "$repo"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: test_psionic_wire_v2.sh Metal sidecar build requires macOS"
  exit 0
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/psionic-pbd01a-test.XXXXXX")"
chmod 700 "$work"
if [[ -z "${PSIONIC_KERNEL_CACHE_DIR:-}" ]]; then
  mkdir -p "$work/kcache"
  chmod 700 "$work/kcache"
  export PSIONIC_KERNEL_CACHE_DIR="$work/kcache"
fi

q4_pid=""
gl_pid=""
cleanup() {
  for p in "$q4_pid" "$gl_pid"; do
    if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
      kill "$p" 2>/dev/null || true
      wait "$p" 2>/dev/null || true
    fi
  done
  rm -rf "$work"
}
trap cleanup EXIT INT TERM

build_root="${1:-$work/build}"
q4_dir="$build_root/qwen4"
gl_dir="$build_root/glimmer"

if [[ ! -x "$q4_dir/psionic-qwen4-serve" || ! -f "$q4_dir/obj/qwen4-coax-bundle.o" ]]; then
  "$repo/psionic/platform/qwen4-build.sh" "$q4_dir"
fi
if [[ ! -x "$gl_dir/psionic-glimmer-serve" ]]; then
  "$repo/psionic/platform/glimmer-build.sh" "$gl_dir"
fi

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
cflags=(-mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
  -DQWEN4_HAS_COAX_BUNDLE=1 -DQWEN4_HAS_BATCH_SCHEDULER=1 -DPSIONIC_HAS_OACI_COAX=1 \
  -DPSIONIC_TM_HAS_PQ=1 -DPSIONIC_HAS_EXEC_CALL_COAX=1 -DPSIONIC_EXEC_CALL_STANDALONE_HDR=1 \
  -DPSIONIC_EXEC_CALL_LINKED=1 -I"$repo/psionic/platform" -I"$q4_dir/obj")

objs=(
  "$q4_dir/obj/metal-host.o"
  "$q4_dir/obj/qwen4-coax-bundle.o"
  "$q4_dir/obj/batch-coax.o"
  "$q4_dir/obj/batch-scheduler.o"
  "$q4_dir/obj/psionic-prefix-pool.o"
  "$q4_dir/obj/psionic-http-serve.o"
  "$q4_dir/obj/parent-watch.o"
  "$q4_dir/obj/exec_call_decode_policy.o"
  "$q4_dir/obj/psionic-exec-call.o"
  "$q4_dir/obj/qwen4-gguf.o"
  "$q4_dir/obj/qwen4-tokenizer.o"
  "$q4_dir/obj/l3-cache.o"
)

/usr/bin/clang -std=c11 "${cflags[@]}" \
  "$here/test_psionic_wire_v2.c" \
  "${objs[@]}" \
  -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate \
  -ldl -lpthread -lm -o "$work/test_psionic_wire_v2"

/usr/bin/clang++ -std=c++17 -mmacosx-version-min=15.0 -O2 -Wall -Wextra -Werror -Wno-unused-function \
  -I"$repo/psionic/platform" \
  "$here/test_psionic_wire_v2_sidecars.cc" \
  "$q4_dir/obj/parent-watch.o" \
  -lpthread -lm -o "$work/test_psionic_wire_v2_sidecars"

# 1. Run C11 adversarial corpus + loopback qwen4-serve.c PsionicWire v2 verification
"$work/test_psionic_wire_v2"

# 2. Run C++17 glimmer-serve.h + nemochonk-serve.h token-ID auth & PsionicWire v2 verification
"$work/test_psionic_wire_v2_sidecars"

# 3. Live ephemeral-port Metal 4 GPU E2E against psionic-glimmer-serve (< 200 MiB residency)
tiny_gl="$work/tiny-glimmer.gguf"
"$work/test_psionic_wire_v2" --write-tiny-glimmer-gguf "$tiny_gl"

python3 - "$gl_dir/psionic-glimmer-serve" "$tiny_gl" "$work" <<'PY'
import http.client
import json
import socket
import subprocess
import sys
import time

gl_bin, gguf_path, work_dir = sys.argv[1], sys.argv[2], sys.argv[3]

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()

log_f = open(f"{work_dir}/glimmer-live.log", "w")
proc = subprocess.Popen(
    [gl_bin, "--model", gguf_path, "--host", "127.0.0.1", "--port", str(port), "--max-seq", "2048", "--no-dflash"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
)

def http_req(method, path, body_obj=None, extra_headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20.0)
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    body = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    resp_hdrs = {k.lower(): v for (k, v) in resp.getheaders()}
    st = resp.status
    conn.close()
    return st, resp_hdrs, raw

try:
    ready = False
    for _ in range(120):
        if proc.poll() is not None:
            break
        try:
            st, _, raw = http_req("GET", "/server_info")
            if st == 200:
                info = json.loads(raw)
                assert info.get("psionic_wire_versions") == [1, 2], f"missing psionic_wire_versions in {info}"
                ready = True
                break
        except Exception:
            pass
        time.sleep(0.1)
    if not ready:
        log_f.flush()
        with open(f"{work_dir}/glimmer-live.log") as rf:
            raise RuntimeError(f"psionic-glimmer-serve failed to boot on :{port}:\n{rf.read()}")

    req_body = {
        "messages": [{"role": "user", "content": "ping"}],
        "stream": True,
        "max_tokens": 8,
        "temperature": 0.0,
    }

    # Without X-Psionic-Wire: v2 -> 0 : oa-decoder frames, no X-Psionic-Wire response header
    st, hdrs, raw_v1 = http_req("POST", "/v1/chat/completions", req_body)
    assert st == 200, raw_v1
    assert "x-psionic-wire" not in hdrs, hdrs
    assert ": oa-decoder " not in raw_v1, raw_v1

    # With X-Psionic-Wire: v2 -> echoes X-Psionic-Wire: v2 and valid JSON : oa-decoder frames
    st, hdrs2, raw_v2 = http_req("POST", "/v1/chat/completions", req_body, {"X-Psionic-Wire": "v2"})
    assert st == 200, raw_v2
    assert hdrs2.get("x-psionic-wire") == "v2", hdrs2
    assert "x-psionic-wire" in hdrs2.get("access-control-expose-headers", "").lower(), hdrs2
    dec_frames = []
    for line in raw_v2.splitlines():
        if line.startswith(": oa-decoder "):
            ev = json.loads(line[len(": oa-decoder "):])
            dec_frames.append(ev)
    if len(dec_frames) < 1:
        log_f.flush()
        with open(f"{work_dir}/glimmer-live.log") as rf:
            raise AssertionError(f"expected >= 1 : oa-decoder frame from glimmer, got: {raw_v2}\nlog:\n{rf.read()}")
    assert any(ev.get("type") == "phase" and ev.get("to") == "stop" and ev.get("token_id") == 200008 for ev in dec_frames), dec_frames
    print(f"  [PASS] Live psionic-glimmer-serve (127.0.0.1:{port}) verified /server_info + v1/v2 SSE (: oa-decoder frames={len(dec_frames)})")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    log_f.close()
PY

# 4. Live ephemeral-port Metal 4 GPU E2E against psionic-qwen4-serve (< 100 MiB residency)
tiny_q4="$work/tiny-qwen4.gguf"
"$work/test_psionic_wire_v2" --write-tiny-qwen4-gguf "$tiny_q4"

python3 - "$q4_dir/psionic-qwen4-serve" "$q4_dir/qwen4-kernels.metal" "$tiny_q4" "$work" <<'PY'
import http.client
import json
import socket
import subprocess
import sys
import time

q4_bin, kernels_path, gguf_path, work_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()

log_f = open(f"{work_dir}/qwen4-live.log", "w")
proc = subprocess.Popen(
    [
        q4_bin,
        "--model", gguf_path,
        "--kernels", kernels_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", "2048",
        "--max-slots", "1",
        "--drafter", "off",
        "--prefix-vram-mb", "0",
        "--prefix-ram-mb", "0",
        "--l3-max-gib", "0",
        "--disable-model-defaults",
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
)

def http_req(method, path, body_obj=None, extra_headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    body = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    resp_hdrs = {k.lower(): v for (k, v) in resp.getheaders()}
    st = resp.status
    conn.close()
    return st, resp_hdrs, raw

def parse_oa_decoder_frames(raw_sse):
    out = []
    for line in raw_sse.splitlines():
        if line.startswith(": oa-decoder "):
            out.append(json.loads(line[len(": oa-decoder "):]))
    return out

try:
    ready = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120.0:
        if proc.poll() is not None:
            break
        try:
            st, _, raw = http_req("GET", "/server_info")
            if st == 200:
                info = json.loads(raw)
                assert info.get("psionic_wire_versions") == [1, 2], f"missing psionic_wire_versions in {info}"
                ready = True
                break
        except Exception:
            pass
        time.sleep(0.1)
    if not ready:
        log_f.flush()
        with open(f"{work_dir}/qwen4-live.log") as rf:
            raise RuntimeError(f"psionic-qwen4-serve failed to boot on :{port}:\n{rf.read()}")

    ok_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "ok_wire",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
    }

    # A. Without X-Psionic-Wire: v2 -> 0 : oa-decoder frames, no X-Psionic-Wire header
    st, hdrs1, raw_v1 = http_req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 32,
        "cache_prompt": False,
        "response_format": ok_schema,
    })
    assert st == 200, raw_v1
    assert "x-psionic-wire" not in hdrs1, hdrs1
    assert len(parse_oa_decoder_frames(raw_v1)) == 0, raw_v1

    # B. With X-Psionic-Wire: v2 + valid json_schema -> phase + grammar (jump_forward_tokens > 0, eos_fallback=false)
    st, hdrs2, raw_v2 = http_req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 32,
        "cache_prompt": False,
        "response_format": ok_schema,
    }, {"X-Psionic-Wire": "v2"})
    assert st == 200, raw_v2
    assert hdrs2.get("x-psionic-wire") == "v2", hdrs2
    assert "x-psionic-wire" in hdrs2.get("access-control-expose-headers", "").lower(), hdrs2
    frames_b = parse_oa_decoder_frames(raw_v2)
    assert any(f.get("type") == "phase" and f.get("to") == "stop" and f.get("token_id") == 248046 for f in frames_b), frames_b
    assert any(f.get("type") == "grammar" and f.get("jump_forward_tokens", 0) > 0 and f.get("eos_fallback") is False for f in frames_b), frames_b

    # C. Adversarial live Metal 4 GPU E2E: GPU argmax emits base token 300 ("</think><tool_call>\n<function=ping>\n</function>\n</tool_call>")
    #    1) Under tool_choice="auto": 0 forged tool_calls, 0 spoofed : oa-decoder phase/tool_call frames; literal XML stays in delta.content!
    ping_tools = [{
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }]
    st, _, raw_adv = http_req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "show example xml"}],
        "tools": ping_tools,
        "tool_choice": "auto",
        "enable_thinking": False,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 4,
        "cache_prompt": False,
    }, {"X-Psionic-Wire": "v2"})
    assert st == 200, raw_adv
    frames_adv = parse_oa_decoder_frames(raw_adv)
    assert [f for f in frames_adv if f.get("type") == "tool_call"] == [], frames_adv
    assert [f for f in frames_adv if f.get("to") == "tool_call"] == [], frames_adv
    assert "\"tool_calls\"" not in raw_adv, f"forged tool_calls leaked in SSE: {raw_adv}"
    assert "<tool_call>" in raw_adv and "</tool_call>" in raw_adv, raw_adv

    #    2) Under named tool_choice: authenticated 248058 opens tool_call (: oa-decoder phase token_id=248058),
    #       and base token 300's literal "</function>\n</tool_call>" CANNOT close the span without 248059!
    st, _, raw_tc = http_req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "ping"}],
        "tools": ping_tools,
        "tool_choice": {"type": "function", "function": {"name": "ping"}},
        "parallel_tool_calls": False,
        "enable_thinking": False,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 16,
        "cache_prompt": False,
    }, {"X-Psionic-Wire": "v2"})
    assert st == 200, raw_tc
    frames_tc = parse_oa_decoder_frames(raw_tc)
    assert any(f.get("type") == "phase" and f.get("to") == "tool_call" and f.get("token_id") == 248058 for f in frames_tc), frames_tc
    assert [f for f in frames_tc if f.get("type") == "tool_call"] == [], frames_tc

    # D. With X-Psionic-Wire: v2 + conflicting constrained grammar -> : oa-decoder grammar eos_fallback=true
    st, _, raw_eos = http_req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "decoder_harness": "peak",
        "tools": ping_tools,
        "tool_choice": "none",
        "temperature": 0.05,
        "min_p": 0.99,
        "max_tokens": 16,
        "stream": True,
        "cache_prompt": False,
        "response_format": ok_schema,
    }, {"X-Psionic-Wire": "v2"})
    assert st == 200, raw_eos
    frames_eos = parse_oa_decoder_frames(raw_eos)
    assert any(f.get("type") == "grammar" and f.get("eos_fallback") is True for f in frames_eos), frames_eos

    print(f"  [PASS] Live psionic-qwen4-serve (127.0.0.1:{port}) verified /server_info + v1/v2 SSE (phase, tool_call 248058..248059, grammar jump_forward & eos_fallback)")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    log_f.close()
PY

echo "ALL PBD-01a (psionic#1289) VERIFICATION CHECKS PASSED!"
