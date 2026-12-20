#!/usr/bin/env bash
# Firm reason: 5 (thin build & ephemeral-port HTTP/SSE wrapper around test_q4k_sampling_pbd02.c and psionic-qwen4-serve)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
cd "$repo"

coax="${COAX:-$repo/coax/bin/coax}"
coax_lib="${COAX_LIB_DIR:-$repo/coax/lib}"
[[ -x "$coax" ]] || { echo "test_q4k_sampling_pbd02.sh: coax not found at $coax" >&2; exit 1; }
[[ -d "$coax_lib" ]] || { echo "test_q4k_sampling_pbd02.sh: coax/lib not found at $coax_lib" >&2; exit 1; }
coax_pkg=(--pkg "coax=$coax_lib")

work="$(mktemp -d "${TMPDIR:-/tmp}/psionic-pbd02-test.XXXXXX")"
chmod 700 "$work"
if [[ -z "${PSIONIC_KERNEL_CACHE_DIR:-}" ]]; then
  mkdir -p "$work/kcache"
  chmod 700 "$work/kcache"
  export PSIONIC_KERNEL_CACHE_DIR="$work/kcache"
fi
srv_pid=""
cleanup() {
  if [[ -n "$srv_pid" ]] && kill -0 "$srv_pid" 2>/dev/null; then
    kill "$srv_pid" 2>/dev/null || true
    wait "$srv_pid" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT INT TERM

# 1. Build real psionic-qwen4-serve + qwen4-kernels.metal + runtime objects (or reuse optional $1 build dir)
build_dir="${1:-$work/build}"
if [[ ! -x "$build_dir/psionic-qwen4-serve" || ! -f "$build_dir/obj/qwen4-metal.o" ]]; then
  "$repo/psionic/platform/qwen4-build.sh" "$build_dir"
fi

# 2. Emit C wrappers for Scalar #ref_of (kernels.coax) and CUDA kernels (kernels-cuda.coax) with -ffp-contract=off
cat > "$work/pbd02_metal_ref.coax" <<EOF
#load "$repo/psionic/lib/qwen4/kernels.coax";

c_q4k_philox_gumbel_q31 :: (k0:u32, k1:u32, step_u:u32, row_u:u32, tok_u:u32) -> s32 #export_c #effects(computes, traps) {
    return q4k_philox_gumbel_q31(k0, k1, step_u, row_u, tok_u);
}
c_q4k_philox_gumbel :: (k0:u32, k1:u32, step_u:u32, row_u:u32, tok_u:u32) -> f32 #export_c #effects(reads, writes, traps) {
    return q4k_philox_gumbel(k0, k1, step_u, row_u, tok_u);
}
c_q4k_gumbel_s1_ref :: (
    item:int, n_rows:int, n_vocab:int, n_blocks:int,
    inv_temp:f32, min_p_cut:f32, seed_lo:int, seed_hi:int, step_id:int,
    logits:[]f32, part_val:[]f32, part_idx:[]u32
) #export_c #effects(reads, writes, traps) {
    q4k_gumbel_s1_ref(item, n_rows, n_vocab, n_blocks, inv_temp, min_p_cut, seed_lo, seed_hi, step_id, logits, part_val, part_idx);
}
c_q4k_argmax_s2_ref :: (
    item:int, n_rows:int, n_vocab:int, n_blocks:int, fallback_eos_id:u32,
    part_val:[]f32, part_idx:[]u32, out_argmax:[]u32, out_eos_fallback:[]u32
) #export_c #effects(reads, writes, traps) {
    q4k_argmax_s2_ref(item, n_rows, n_vocab, n_blocks, fallback_eos_id, part_val, part_idx, out_argmax, out_eos_fallback);
}
EOF

cat > "$work/pbd02_cuda_sim.coax" <<EOF
#load "$repo/psionic/lib/qwen4/kernels-cuda.coax";

c_q4_philox_gumbel_q31 :: (k0:u32, k1:u32, step_u:u32, row_u:u32, tok_u:u32) -> s32 #export_c #effects(computes, traps) {
    return q4_philox_gumbel_q31(k0, k1, step_u, row_u, tok_u);
}
c_q4_philox_gumbel :: (k0:u32, k1:u32, step_u:u32, row_u:u32, tok_u:u32) -> f32 #export_c #effects(reads, writes, traps) {
    return q4_philox_gumbel(k0, k1, step_u, row_u, tok_u);
}
c_q4_gumbel_s1 :: (
    item:int, n_rows:int, n_vocab:int, n_blocks:int, logits_off:int,
    inv_temp:f32, min_p_cut:f32, seed_lo:int, seed_hi:int, step_id:int,
    logits:[]f32, part_val:[]f32, part_idx:[]s32, part_sum:[]f32
) #export_c #effects(all) {
    q4_gumbel_s1(item, n_rows, n_vocab, n_blocks, logits_off, inv_temp, min_p_cut, seed_lo, seed_hi, step_id, logits, part_val, part_idx, part_sum);
}
c_q4_argmax_s1 :: (item:int, vocab_size:int, n_chunks:int, logits_off:int, logits:[]f32, chunk_vals:[]f32, chunk_ids:[]s32) #export_c #effects(all) {
    q4_argmax_s1(item, vocab_size, n_chunks, logits_off, logits, chunk_vals, chunk_ids);
}
c_q4_argmax_s2 :: (item:int, n_chunks:int, n_vocab:int, fallback_eos_id:u32, chunk_vals:[]f32, chunk_ids:[]s32, out_tok:[]s32, out_eos_fallback:[]u32) #export_c #effects(all) {
    q4_argmax_s2(item, n_chunks, n_vocab, fallback_eos_id, chunk_vals, chunk_ids, out_tok, out_eos_fallback);
}
c_q4_argmax_conf_s1 :: (item:int, n_rows:int, n_vocab:int, n_blocks:int, logits_off:int, logits:[]f32, part_val:[]f32, part_idx:[]s32, part_sum:[]f32) #export_c #effects(all) {
    q4_argmax_conf_s1(item, n_rows, n_vocab, n_blocks, logits_off, logits, part_val, part_idx, part_sum);
}
c_q4_argmax_conf_s2 :: (
    item:int, n_rows:int, n_vocab:int, n_blocks:int, has_dvocab:int, fallback_eos_id:u32,
    part_val:[]f32, part_idx:[]s32, part_sum:[]f32, dvocab_ids:[]u32,
    out_argmax:[]s32, out_prob:[]f32, out_eos_fallback:[]u32
) #export_c #effects(all) {
    q4_argmax_conf_s2(item, n_rows, n_vocab, n_blocks, has_dvocab, fallback_eos_id, part_val, part_idx, part_sum, dvocab_ids, out_argmax, out_prob, out_eos_fallback);
}
c_q4_argmax_conf_s2_stop :: (
    item:int, step_idx:int, n_vocab:int, n_blocks:int, has_dvocab:int, hc_dim:int, fallback_eos_id:u32,
    part_val:[]f32, part_idx:[]s32, part_sum:[]f32, dvocab_ids:[]u32,
    res_cur_in:[]f32, mtp_draft_h_out:[]f32, draft_ctrl:[]s32, draft_fstate:[]f32, out_eos_fallback:[]u32
) #export_c #effects(all) {
    q4_argmax_conf_s2_stop(item, step_idx, n_vocab, n_blocks, has_dvocab, hc_dim, fallback_eos_id, part_val, part_idx, part_sum, dvocab_ids, res_cur_in, mtp_draft_h_out, draft_ctrl, draft_fstate, out_eos_fallback);
}
EOF

"$coax" c "$work/pbd02_metal_ref.coax" "${coax_pkg[@]}" --release --library > "$work/pbd02_metal_ref.c"
"$coax" c "$work/pbd02_cuda_sim.coax"  "${coax_pkg[@]}" --release --library > "$work/pbd02_cuda_sim.c"

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wno-unused-function -Wno-unused-variable -c "$work/pbd02_metal_ref.c" -o "$work/pbd02_metal_ref.raw.o"
ld -r -exported_symbol '_c_q4k_*' "$work/pbd02_metal_ref.raw.o" -o "$work/pbd02_metal_ref.o"

/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wno-unused-function -Wno-unused-variable -c "$work/pbd02_cuda_sim.c" -o "$work/pbd02_cuda_sim.raw.o"
ld -r -exported_symbol '_c_q4_*' "$work/pbd02_cuda_sim.raw.o" -o "$work/pbd02_cuda_sim.o"

/usr/bin/clang -std=c11 -mmacosx-version-min=14.0 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
  -I"$repo/psionic/platform" -I"$build_dir/obj" \
  "$here/test_q4k_sampling_pbd02.c" \
  "$work/pbd02_metal_ref.o" \
  "$work/pbd02_cuda_sim.o" \
  "$build_dir/obj/metal-host.o" \
  "$build_dir/obj/batch-coax.o" \
  "$build_dir/obj/batch-scheduler.o" \
  "$build_dir/obj/qwen4-coax-bundle.o" \
  "$build_dir/obj/qwen4-gguf.o" \
  "$build_dir/obj/qwen4-tokenizer.o" \
  "$build_dir/obj/l3-cache.o" \
  "$build_dir/obj/qwen4-metal.o" \
  "$build_dir/obj/qwen4-vision.o" \
  "$build_dir/obj/qwen4-dflash.o" \
  -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate -lm -lpthread \
  -o "$work/test_q4k_sampling_pbd02"

# 3. Run 10,000-vector bit-exactness + Qwen4Session Metal 4 test (also writes $work/synth_pbd02.gguf)
"$work/test_q4k_sampling_pbd02" "$build_dir/qwen4-kernels.metal" "$work/synth_pbd02.gguf"

# 4. Boot live psionic-qwen4-serve on an ephemeral port (never touching 127.0.0.1:8096)
python3 -I - "$build_dir/psionic-qwen4-serve" "$build_dir/qwen4-kernels.metal" "$work/synth_pbd02.gguf" "$work/serve.log" <<'PY'
import json, os, select, socket, subprocess, sys, time, urllib.request

serve_bin, kernels_path, gguf_path, log_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

# Pick a guaranteed free ephemeral port outside 8096
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
assert port != 8096

log_f = open(log_path, "wb")
proc = subprocess.Popen(
    [
        serve_bin,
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
    stdout=log_f, stderr=subprocess.STDOUT,
)

try:
    base = f"http://127.0.0.1:{port}"
    ready = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 90.0:
        if proc.poll() is not None:
            log_f.flush()
            raise SystemExit(f"psionic-qwen4-serve exited early ({proc.returncode}):\n" + open(log_path).read())
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
                h = json.loads(r.read().decode("utf-8"))
                if h.get("status") == "ok":
                    ready = True
                    break
        except Exception:
            select.select([], [], [], 0.05)
    if not ready:
        raise SystemExit("psionic-qwen4-serve /health did not become ready within 90s")

    def post_json(payload):
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise SystemExit(f"HTTP {e.code} on {payload.get('response_format')}: {body}")

    tools_spec = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]

    # Case 1: Valid constrained json_schema at temperature=0 -> valid JSON, finish_reason="stop", NO grammar_eos_fallback
    ok_raw = post_json({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "temperature": 0.0,
        "max_tokens": 32,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_schema",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        },
    })
    ok_obj = json.loads(ok_raw)
    ok_choice = ok_obj["choices"][0]
    parsed_content = json.loads(ok_choice["message"]["content"])
    assert isinstance(parsed_content.get("ok"), bool), f"unexpected JSON content: {ok_choice}"
    assert ok_choice["finish_reason"] == "stop", f"unexpected finish_reason: {ok_choice}"
    assert "stop_detail" not in ok_obj and "stop_detail" not in ok_choice, f"unexpected stop_detail on valid decode: {ok_obj}"
    assert "!" not in ok_choice["message"]["content"]

    # Case 2: Stochastic (#1262 json_schema + #1263 decoder_harness='peak' + tool_choice='none' + min_p=0.99)
    # -> 0 surviving tokens at step 1, 1-step QWEN4_TOK_IM_END termination, 0 "!" tokens, stop_detail="grammar_eos_fallback"
    for stream_flag in (False, True):
        raw = post_json({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "decoder_harness": "peak",
            "tools": tools_spec,
            "tool_choice": "none",
            "temperature": 0.05,
            "min_p": 0.99,
            "max_tokens": 32,
            "stream": stream_flag,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "conflict_stoch",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
        })
        if not stream_flag:
            resp = json.loads(raw)
            ch = resp["choices"][0]
            assert ch["message"]["content"] == "", f"expected 0 content chars, got {ch}"
            assert "!" not in (ch["message"]["content"] or "")
            assert ch["finish_reason"] == "stop", f"expected stop, got {ch}"
            assert resp.get("stop_detail") == "grammar_eos_fallback" or ch.get("stop_detail") == "grammar_eos_fallback", resp
            assert resp["usage"]["completion_tokens"] <= 1, f"expected 1-step EOS termination, got {resp['usage']}"
            assert resp["psionic_metrics"]["constrainedMaskCalls"] == 1, resp["psionic_metrics"]
            assert resp["psionic_metrics"]["constrainedFallbackScans"] == 1, resp["psionic_metrics"]
        else:
            saw_stop = False
            saw_detail = False
            emitted_text = ""
            for line in raw.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                for c in ev.get("choices", []):
                    emitted_text += c.get("delta", {}).get("content", "") or ""
                    if c.get("finish_reason") == "stop":
                        saw_stop = True
                    if c.get("stop_detail") == "grammar_eos_fallback":
                        saw_detail = True
                if ev.get("stop_detail") == "grammar_eos_fallback":
                    saw_detail = True
            assert "!" not in emitted_text and emitted_text == "", f"unexpected SSE text: {emitted_text!r}"
            assert saw_stop and saw_detail, f"missing stop or grammar_eos_fallback in SSE: {raw}"

    # Case 3: Greedy (temperature=0) conflicting enum grammar + #1263 peak + tool_choice='none'
    for stream_flag in (False, True):
        raw = post_json({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "decoder_harness": "peak",
            "tools": tools_spec,
            "tool_choice": "none",
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": stream_flag,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "conflict_greedy",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"k": {"type": "string", "enum": ["a\"b", "a\"c"]}},
                        "required": ["k"],
                        "additionalProperties": False,
                    },
                },
            },
        })
        if not stream_flag:
            resp = json.loads(raw)
            ch = resp["choices"][0]
            assert "!" not in (ch["message"]["content"] or ""), f"token-0 '!' leaked in greedy conflict: {ch}"
            assert ch["finish_reason"] == "stop", f"expected stop (not length!), got {ch}"
            assert resp.get("stop_detail") == "grammar_eos_fallback" or ch.get("stop_detail") == "grammar_eos_fallback", resp
            assert resp["usage"]["completion_tokens"] <= 8, f"expected immediate EOS fallback, got {resp['usage']}"
        else:
            saw_stop = False
            saw_detail = False
            emitted_text = ""
            for line in raw.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                for c in ev.get("choices", []):
                    emitted_text += c.get("delta", {}).get("content", "") or ""
                    if c.get("finish_reason") == "stop":
                        saw_stop = True
                    if c.get("stop_detail") == "grammar_eos_fallback":
                        saw_detail = True
                if ev.get("stop_detail") == "grammar_eos_fallback":
                    saw_detail = True
            assert "!" not in emitted_text, f"token-0 '!' leaked in greedy SSE: {emitted_text!r}"
            assert saw_stop and saw_detail, f"missing stop or grammar_eos_fallback in greedy SSE: {raw}"

    print(f"[PASS] Live psionic-qwen4-serve (127.0.0.1:{port}) verified valid json_schema + 1-step greedy & stochastic grammar_eos_fallback (0 '!' emissions)")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    log_f.close()
PY
