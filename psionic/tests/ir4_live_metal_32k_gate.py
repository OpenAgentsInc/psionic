#!/usr/bin/env python3
# Firm reason: 5 (offline HTTP E2E test driver & FP64 cosine/ULP numerical oracle for
# Issue #1196 IR4 live 32K+ kill -9 + cold-restart L1<->L3 exactness gate across
# psionic-qwen4-serve and psionic-inkling-serve; zero Python is shipped in serving).

import argparse
import json
import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_long_prompt(n_lines: int) -> str:
    blocks = []
    for i in range(n_lines):
        blocks.append(
            f"/* section_{i:04d} */ static inline uint64_t mix_{i:04d}(uint64_t x) "
            f"{{ return (x ^ 0x{(i * 2654435761) & 0xFFFFFFFF:08x}ULL) * 1099511628211ULL + {i * 17 + 3}; }}"
        )
    return "\n".join(blocks) + "\n\nReply with the single word READY."


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok" or data.get("ok") is True:
                        return data
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"server on port {port} did not become ready within {timeout_s}s")


def post_chat(port: int, payload: dict, timeout_s: float = 180.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e


def get_health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compare_logit_files(path_a: str, path_b: str) -> tuple[int, int, float, float]:
    raw_a = open(path_a, "rb").read()
    raw_b = open(path_b, "rb").read()
    if len(raw_a) != len(raw_b) or len(raw_a) == 0 or (len(raw_a) % 4) != 0:
        raise RuntimeError(f"logit size mismatch: {len(raw_a)} vs {len(raw_b)}")
    n = len(raw_a) // 4
    byte_exact = 1 if raw_a == raw_b else 0
    va = struct.unpack(f"<{n}f", raw_a)
    vb = struct.unpack(f"<{n}f", raw_b)
    dot = 0.0
    na = 0.0
    nb = 0.0
    max_diff = 0.0
    for x, y in zip(va, vb):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
        d = abs(fx - fy)
        if d > max_diff:
            max_diff = d
    cos = dot / (math.sqrt(na) * math.sqrt(nb))
    return n, byte_exact, cos, max_diff


def run_engine_gate(engine: str, bin_path: str, model_path: str, mtp_path: str | None) -> dict:
    tmp_root = tempfile.mkdtemp(prefix=f"psionic_ir4_{engine}_")
    l3_dir = os.path.join(tmp_root, "l3_nvme")
    lg_warm = os.path.join(tmp_root, "warm_turn2.logits.f32")
    lg_cold = os.path.join(tmp_root, "cold_turn2.logits.f32")
    log1_path = os.path.join(tmp_root, "srv1.log")
    log2_path = os.path.join(tmp_root, "srv2.log")

    # Target ~32,940 tokens on Qwen4 (486 lines * ~67.78 tok/line -> 16 x 2048 = 32,768 L3 blocks)
    # and ~32,415 on Inkling (735 lines -> 15 x 2048 = 30,720 L3 blocks within max_ctx=32768)
    n_lines = 486 if engine == "qwen4" else 735
    sys_msg = (
        "You are a concise systems engineering assistant. Follow instructions literally "
        "and answer in one short sentence without preamble."
    )
    user_t1 = build_long_prompt(n_lines)
    user_t2 = "Now state the hexadecimal constant used in mix_0001 and stop."

    proc1 = None
    proc2 = None
    try:
        port1 = pick_free_port()
        cmd1 = [bin_path, "--model", model_path, "--host", "127.0.0.1", "--port", str(port1), "--l3-cache-dir", l3_dir]
        if engine == "qwen4":
            cmd1 += ["--ctx-size", "40960"]
            if mtp_path and os.path.exists(mtp_path):
                cmd1 += ["--mtp", mtp_path]
        else:
            cmd1 += ["--ctx", "32768"]

        env1 = os.environ.copy()
        env1["PSIONIC_TEST_DUMP_LOGITS_PATH"] = lg_warm
        log1 = open(log1_path, "wb")
        proc1 = subprocess.Popen(cmd1, stdout=log1, stderr=subprocess.STDOUT, env=env1)
        wait_ready(port1, proc1, timeout_s=120.0)

        # Turn 1: Prefill >31K/32K tokens + generate assistant reply -> commits 15..16 L3 blocks + sidecar!
        r1 = None
        while True:
            user_t1 = build_long_prompt(n_lines)
            req_t1 = {
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_t1},
                ],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": False,
            }
            try:
                r1 = post_chat(port1, req_t1, timeout_s=240.0)
                break
            except RuntimeError as e:
                if ("context_length_exceeded" in str(e) or "exceeds max_ctx" in str(e)) and n_lines > 450:
                    n_lines -= 22
                    continue
                raise
        p1_toks = r1["usage"]["prompt_tokens"]
        c1_msg = r1["choices"][0]["message"].get("content") or ""
        fin1 = r1["choices"][0].get("finish_reason")
        h1_after_t1 = get_health(port1)

        if p1_toks < 30800:
            raise RuntimeError(f"{engine}: Turn 1 prompt_tokens={p1_toks} < 30800 (adjust word count)")

        # Turn 2 on uninterrupted warm L1 server
        msgs_t2 = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_t1},
            {"role": "assistant", "content": c1_msg},
            {"role": "user", "content": user_t2},
        ]
        req_t2 = {
            "messages": msgs_t2,
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        r2_warm = post_chat(port1, req_t2, timeout_s=120.0)
        warm_cached = r2_warm["usage"]["prompt_tokens_details"]["cached_tokens"]
        warm_text = r2_warm["choices"][0]["message"].get("content") or ""

        # Hard kill -9 Server 1 (simulating sudden crash / preemption; zero graceful flush!)
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=10.0)
        proc1 = None
        log1.close()

        # Cold Restart Server 2 (`L1` completely empty!) pointing at the same `--l3-cache-dir`
        port2 = pick_free_port()
        cmd2 = [bin_path, "--model", model_path, "--host", "127.0.0.1", "--port", str(port2), "--l3-cache-dir", l3_dir]
        if engine == "qwen4":
            cmd2 += ["--ctx-size", "40960"]
            if mtp_path and os.path.exists(mtp_path):
                cmd2 += ["--mtp", mtp_path]
        else:
            cmd2 += ["--ctx", "32768"]

        env2 = os.environ.copy()
        env2["PSIONIC_TEST_DUMP_LOGITS_PATH"] = lg_cold
        log2 = open(log2_path, "wb")
        proc2 = subprocess.Popen(cmd2, stdout=log2, stderr=subprocess.STDOUT, env=env2)
        wait_ready(port2, proc2, timeout_s=120.0)

        t_t2_0 = time.monotonic()
        r2_cold = post_chat(port2, req_t2, timeout_s=120.0)
        t2_http_ms = (time.monotonic() - t_t2_0) * 1000.0
        h2 = get_health(port2)

        cold_cached = r2_cold["usage"]["prompt_tokens_details"]["cached_tokens"]
        cold_text = r2_cold["choices"][0]["message"].get("content") or ""
        l3_restore_ms = float(h2.get("l3_last_restore_ms", -1.0))
        l3_restored_toks = int(h2.get("l3_last_restored_tokens", 0))

        n_vocab, byte_exact, cos, max_diff = compare_logit_files(lg_warm, lg_cold)

        os.kill(proc2.pid, signal.SIGTERM)
        proc2.wait(timeout=10.0)
        proc2 = None
        log2.close()

        res = {
            "engine": engine,
            "turn1_prompt_tokens": p1_toks,
            "turn1_finish_reason": fin1,
            "turn2_prompt_tokens": r2_cold["usage"]["prompt_tokens"],
            "warm_cached_tokens": warm_cached,
            "cold_l3_cached_tokens": cold_cached,
            "l3_restored_tokens": l3_restored_toks,
            "l3_blocks_written_t1": h1_after_t1.get("l3_blocks_written", 0),
            "l3_restore_ms": round(l3_restore_ms, 3),
            "turn2_total_http_ms": round(t2_http_ms, 2),
            "vocab_logits_compared": n_vocab,
            "logits_byte_exact": bool(byte_exact),
            "cosine": cos,
            "max_abs_diff": max_diff,
            "text_exact_match": warm_text == cold_text,
            "warm_reply": warm_text,
            "cold_reply": cold_text,
        }
        print(json.dumps(res, indent=2), flush=True)

        if l3_restored_toks < 30720 or cold_cached < 30720:
            raise RuntimeError(f"{engine}: restored_tokens={l3_restored_toks} < 30720")
        if l3_restore_ms <= 0.0 or l3_restore_ms >= 1200.0:
            raise RuntimeError(f"{engine}: l3_restore_ms={l3_restore_ms:.3f} ms violated < 1200 ms gate")
        if cos < 0.99999999 or not byte_exact or max_diff != 0.0:
            raise RuntimeError(
                f"{engine}: bit-exactness gate failed: byte_exact={byte_exact} cos={cos:.10f} max_diff={max_diff:.6e}"
            )
        return res
    except Exception as exc:
        print(f"[{engine}] ERROR: {exc}", file=sys.stderr, flush=True)
        for lp in (log1_path, log2_path):
            if os.path.exists(lp):
                tail = open(lp, "r", errors="replace").read()[-2500:]
                print(f"--- {os.path.basename(lp)} ---\n{tail}", file=sys.stderr, flush=True)
        raise
    finally:
        for p in (proc1, proc2):
            if p is not None and p.poll() is None:
                try:
                    os.kill(p.pid, signal.SIGKILL)
                    p.wait(timeout=5.0)
                except Exception:
                    pass
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["qwen4", "inkling", "both"], default="both")
    ap.add_argument("--qwen4-bin", default="psionic/build/psionic-qwen4-serve")
    ap.add_argument("--qwen4-model", default="/Users/christopherdavid/.openagents/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf")
    ap.add_argument("--qwen4-mtp", default="/Users/christopherdavid/.openagents/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q4_K_M.gguf")
    ap.add_argument("--inkling-bin", default="psionic/build/psionic-inkling-serve")
    ap.add_argument("--inkling-model", default="/Users/christopherdavid/.openagents/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf")
    args = ap.parse_args()

    if args.engine in ("qwen4", "both"):
        run_engine_gate("qwen4", args.qwen4_bin, args.qwen4_model, args.qwen4_mtp)
    if args.engine in ("inkling", "both"):
        run_engine_gate("inkling", args.inkling_bin, args.inkling_model, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
