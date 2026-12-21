#!/usr/bin/env bash
# Firm reason: 5 (thin reproducible shell harness orchestrating coax test, GPU parity binary, and live HTTP/SSE OpenCode <｜DSML｜ calls> + POLLHUP smoke checks)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"

coax="${COAX:-$repo/coax/bin/coax}"
if [[ ! -x "$coax" && -x "$repo/vendor/coax/coax/bin/coax" ]]; then
  coax="$repo/vendor/coax/coax/bin/coax"
fi
coax_lib="${COAX_LIB_DIR:-$(cd "$(dirname "$coax")/.." && pwd -P)/lib}"

echo "=== [1/4] #authority quant-recipe.coax & recipe.coax unit/property checks ==="
COAX_JOBS_LOAD=64 "$coax" test psionic/lib/deepseek/quant-recipe.coax --pkg "coax=$coax_lib" --library
bash psionic/tests/check_deepseek_recipe.sh

out_dir="$(mktemp -d "${TMPDIR:-/tmp}/psionic-ds5-check.XXXXXX")"
srv_pid=""
cleanup() {
  if [[ -n "$srv_pid" ]] && kill -0 "$srv_pid" 2>/dev/null; then
    kill "$srv_pid" 2>/dev/null || true
    wait "$srv_pid" 2>/dev/null || true
  fi
  rm -rf "$out_dir"
}
trap cleanup EXIT

gpu_lock=()
if [[ -n "${PSIONIC_GPU_LOCK:-}" ]]; then
  gpu_lock=("$PSIONIC_GPU_LOCK" 180 --)
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "=== [2/4] Building sanitized Metal 4 DS5 runtime & GPU test ==="
  SANITIZE="${SANITIZE:-1}" psionic/platform/deepseek-metal-build.sh "$out_dir/build"
  san_flags=()
  [[ "${SANITIZE:-1}" == "1" ]] && san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  /usr/bin/clang -std=c11 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror "${san_flags[@]}" \
    -Ipsionic/platform -I"$out_dir/build/obj" \
    psionic/tests/deepseek_gpu_test.c \
    "$out_dir/build/obj/deepseek-metal.o" \
    "$out_dir/build/obj/deepseek-ds5-coax.o" \
    "$out_dir/build/obj/metal-host.o" \
    -framework Metal -framework Foundation -lm -lpthread \
    -o "$out_dir/build/deepseek_gpu_test"
  kernel_bundle="$out_dir/build/deepseek-kernels.metal"
else
  echo "=== [2/4] Building sanitized CUDA .ptxb DS5 runtime & GPU test ==="
  SANITIZE="${SANITIZE:-1}" psionic/platform/deepseek-cuda-build.sh "$out_dir/build"
  san_flags=()
  [[ "${SANITIZE:-1}" == "1" ]] && san_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  export ASAN_OPTIONS="protect_shadow_gap=0:detect_leaks=0"
  export LD_LIBRARY_PATH="/run/opengl-driver/lib:${LD_LIBRARY_PATH:-}"
  ${CC:-cc} -std=c11 -O3 -fopenmp -Wall -Wextra -Werror "${san_flags[@]}" \
    -Ipsionic/platform -I"$out_dir/build/obj" \
    psionic/tests/deepseek_gpu_test.c \
    "$out_dir/build/obj/deepseek-cuda.o" \
    "$out_dir/build/obj/deepseek-ds5-coax.o" \
    "$out_dir/build/obj/cuda-breakable-graph.o" \
    "$out_dir/build/obj/cuda-cc-worker.o" \
    "$out_dir/build/obj/cuda-host.o" \
    -ldl -lm -lpthread \
    -o "$out_dir/build/deepseek_gpu_test"
  kernel_bundle="$out_dir/build/deepseek-kernels-cuda.ptxb"
fi

echo "=== [3/4] Running GPU #authority parity, Ch 96 hot-cache, and S>2414 prompt-skip suite ==="
if [[ ${#gpu_lock[@]} -gt 0 ]]; then
  "${gpu_lock[@]}" "$out_dir/build/deepseek_gpu_test" "$kernel_bundle"
else
  timeout 180 "$out_dir/build/deepseek_gpu_test" "$kernel_bundle"
fi

echo "=== [4/4] Verifying QzCard cryptographic/KL/namespace gates & live SSE server ==="
qzcard="$repo/psionic/fixtures/deepseek/maya-s-qzcard.json"
[[ -f "$qzcard" ]] || { echo "missing QzCard fixture: $qzcard" >&2; exit 1; }

python3 - "$qzcard" "$out_dir" << 'PY'
import json, sys
src, out = sys.argv[1], sys.argv[2]
with open(src, "r", encoding="utf-8") as f:
    d = json.load(f)

bad_kl = dict(d, mean_kl=0.135)
with open(f"{out}/bad_kl.json", "w", encoding="utf-8") as f:
    json.dump(bad_kl, f)

bad_ns = dict(d, namespace_tag="exact-qualification")
with open(f"{out}/bad_ns.json", "w", encoding="utf-8") as f:
    json.dump(bad_ns, f)

bad_sig = dict(d, receipt_sig_sha256="0" * 64)
with open(f"{out}/bad_sig.json", "w", encoding="utf-8") as f:
    json.dump(bad_sig, f)
PY

for bad in "$out_dir/bad_kl.json" "$out_dir/bad_ns.json" "$out_dir/bad_sig.json"; do
  set +e
  "$out_dir/build/psionic-deepseek-serve" --qzcard "$bad" --check-host-admit >/dev/null 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 2 ]]; then
    echo "FAIL: expected exit code 2 on invalid QzCard $bad, got $rc" >&2
    exit 1
  fi
done
echo "  [PASS] Tampered QzCard receipts (KL > 0.12, exact-qualification namespace, bad SHA-256 sig) cleanly refused (rc=2)"

tok_path="${DEEPSEEK_TOKENIZER_JSON:-}"
if [[ -z "$tok_path" && -f "$repo/psionic/build-ds5/gcs/tokenizer.json" ]]; then
  tok_path="$repo/psionic/build-ds5/gcs/tokenizer.json"
fi

if [[ -n "$tok_path" && -f "$tok_path" ]]; then
  port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  timeout 120 "$out_dir/build/psionic-deepseek-serve" \
    --host 127.0.0.1 \
    --port "$port" \
    --tokenizer "$tok_path" \
    --kernels "$kernel_bundle" \
    --qzcard "$qzcard" \
    --smoke-gpu \
    --smoke-dsml \
    --step-hold-ms 35 >"$out_dir/serve.log" 2>&1 &
  srv_pid=$!

  python3 - "$port" << 'PY'
import http.client, json, socket, sys, time

port = int(sys.argv[1])

def get_json(path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read().decode("utf-8")
    c.close()
    return r.status, json.loads(body)

# Wait for server readiness (bounded deadline, no unbounded loop)
deadline = time.monotonic() + 30.0
ready = False
while time.monotonic() < deadline:
    try:
        st, h = get_json("/health")
        if st == 200 and h.get("status") == "ok":
            assert h["vocab"] == 129280, f"expected vocab 129280, got {h}"
            ready = True
            break
    except Exception:
        time.sleep(0.15)
assert ready, "server failed to become healthy within 30s"

tools = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read repository file lines",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"}
            },
            "required": ["path"]
        }
    }
}]

def stream_chat(messages, max_tokens=96):
    payload = json.dumps({
        "model": "deepseek-v4.1",
        "stream": True,
        "max_tokens": max_tokens,
        "messages": messages,
        "tools": tools
    }).encode("utf-8")
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, f"HTTP {r.status}"
    raw = r.read().decode("utf-8")
    c.close()
    reasoning, content, finish_reason, usage = "", "", None, None
    tc_id, tc_name, tc_args = None, "", ""
    saw_done = False
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            saw_done = True
            continue
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            d = ch.get("delta", {})
            if d.get("reasoning_content"):
                reasoning += d["reasoning_content"]
            if d.get("content"):
                content += d["content"]
            for tc in d.get("tool_calls", []):
                if tc.get("id"):
                    tc_id = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    tc_name += fn["name"]
                if fn.get("arguments"):
                    tc_args += fn["arguments"]
    assert saw_done, "missing [DONE]"
    return {
        "reasoning": reasoning,
        "content": content,
        "finish_reason": finish_reason,
        "tc_id": tc_id,
        "tc_name": tc_name,
        "tc_args": tc_args,
        "usage": usage,
    }

# Turn 1: OpenCode tool-call turn (<｜DSML｜ calls> -> OpenAI delta.tool_calls)
msgs = [
    {"role": "system", "content": "You are OpenCode."},
    {"role": "user", "content": "Inspect psionic/lib/deepseek/quant-recipe.coax."}
]
t1 = stream_chat(msgs)
assert "Inspecting workspace." in t1["reasoning"], f"bad reasoning: {t1}"
assert "DSML" not in t1["content"] and "｜" not in t1["content"], f"DSML tag leaked into content: {t1}"
assert t1["finish_reason"] == "tool_calls", f"expected finish_reason=tool_calls, got {t1}"
assert t1["tc_name"] == "read_file", f"expected read_file, got {t1}"
parsed_args = json.loads(t1["tc_args"])
assert parsed_args == {"path": "psionic/lib/deepseek/quant-recipe.coax", "limit": 64}, f"bad tool args: {parsed_args}"
print(f"  [PASS] Turn 1 SSE <｜DSML｜ calls> -> tool_calls ({t1['tc_name']}({parsed_args})), zero tag leak")

# Turn 2: Append assistant tool_calls + tool result -> verify 4-slot GPU DsSnapshot prefix cache hit!
msgs.append({
    "role": "assistant",
    "reasoning_content": t1["reasoning"],
    "content": t1["content"],
    "tool_calls": [{
        "id": t1["tc_id"],
        "type": "function",
        "function": {"name": t1["tc_name"], "arguments": t1["tc_args"]}
    }]
})
msgs.append({
    "role": "tool",
    "tool_call_id": t1["tc_id"],
    "content": "#authority; DqProfile :: enum u8 { exact_fp4_fp8; maya_s; }"
})
t2 = stream_chat(msgs)
assert t2["finish_reason"] == "stop", f"expected finish_reason=stop, got {t2}"
assert "All Maya-S invariants" in t2["content"], f"bad turn 2 content: {t2}"
cached_toks = t2["usage"]["prompt_tokens_details"]["cached_tokens"]
assert cached_toks > 0, f"expected cached_tokens > 0 from 4-slot GPU snapshot cache, got {t2['usage']}"
print(f"  [PASS] Turn 2 multi-turn tool result SSE + 4-slot LRU GPU snapshot hit (cached_tokens={cached_toks})")

# Turn 3: Mid-stream client socket close -> verify < 50 ms poll(POLLHUP) abort!
req_body = json.dumps({
    "model": "deepseek-v4.1",
    "stream": True,
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Stream and abort on disconnect."}]
}).encode("utf-8")
raw_http = (
    f"POST /v1/chat/completions HTTP/1.1\r\n"
    f"Host: 127.0.0.1:{port}\r\n"
    f"Content-Type: application/json\r\n"
    f"Content-Length: {len(req_body)}\r\n\r\n"
).encode("utf-8") + req_body

sock = socket.create_connection(("127.0.0.1", port), timeout=15)
sock.sendall(raw_http)
buf = b""
while b"data: " not in buf:
    chunk = sock.recv(512)
    if not chunk:
        break
    buf += chunk
sock.close()

# Query /health once the non-blocking health probe sees in_flight_requests == 0 (s.gpu_mu released)
abort_deadline = time.monotonic() + 5.0
st, h = get_json("/health")
while h.get("in_flight_requests", 0) > 0 and time.monotonic() < abort_deadline:
    time.sleep(0.01)
    st, h = get_json("/health")
assert st == 200
assert h["prefix_cache_hits"] >= 1, f"expected prefix_cache_hits >= 1, got {h}"
assert h["aborted_requests"] >= 1, f"expected aborted_requests >= 1, got {h}"
assert 0.0 <= h["last_abort_ms"] < 50.0, f"expected last_abort_ms < 50.0 ms, got {h}"
print(f"  [PASS] Client disconnect poll(POLLHUP) aborted GPU decode in {h['last_abort_ms']:.3f} ms (< 50 ms)!")

# Clean shutdown for ASan/UBSan exit check
c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
c.request("POST", "/shutdown", body=b"{}", headers={"Content-Type": "application/json"})
_ = c.getresponse().read()
c.close()
PY

  wait "$srv_pid"
  srv_pid=""
  echo "  [PASS] psionic-deepseek-serve exited cleanly (rc=0, 0 ASan/UBSan issues)"
else
  echo "  [INFO] Skipping live 129,280 BPE HTTP smoke (set DEEPSEEK_TOKENIZER_JSON to run)"
fi

echo "=== ALL DeepSeek-V4.1 DS5 SUITE GATES PASSED ==="
