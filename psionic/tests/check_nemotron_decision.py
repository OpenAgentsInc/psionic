#!/usr/bin/env python3
# Firm reason: 3 (end-to-end Metal vs CPU parity and HTTP /v1/systemone verification harness for psionic-decision-serve).
"""Build a deterministic BF16 Nemotron-3.5-Decision safetensors checkpoint and
verify live HTTP /v1/systemone responses across CPU and Apple Silicon Metal GPU."""

import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u >> 16) & 0xFFFF


def make_bf16_tensor(n_elems: int, seed: int, scale: float = 0.08) -> bytes:
    out = bytearray(n_elems * 2)
    x = seed & 0xFFFFFFFF
    for i in range(n_elems):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((int(x >> 16) - 32768) / 32768.0) * scale
        struct.pack_into("<H", out, i * 2, f32_to_bf16_u16(v))
    return bytes(out)


def make_bf16_ones(n_elems: int) -> bytes:
    one = f32_to_bf16_u16(1.0)
    return struct.pack("<H", one) * n_elems


def byte_level_table():
    mapped = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    table = {}
    for b in range(256):
        if b in mapped:
            table[b] = chr(b)
        else:
            table[b] = chr(extra)
            extra += 1
    return table


def write_synthetic_checkpoint(model_dir: str):
    width = 64
    layers = 2
    heads = 4
    kv_heads = 2
    head_dim = 16
    hidden = 128
    vocab = 512

    config = {
        "architectures": ["NemotronForDecision"],
        "model_type": "ministral3",
        "hidden_size": width,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": hidden,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-5,
        "mask_token_id": 100,
        "state_end_token_id": 101,
        "is_causal": False,
        "tie_word_embeddings": False,
    }
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f)

    decision = {
        "decision_attention_layout": "state_sees_own_question",
        "readout_token_id": 100,
        "state_end_token_id": 101,
        "temperature": {"choice": 1.0, "noul": 1.0, "score": 1.0},
    }
    with open(os.path.join(model_dir, "decision.json"), "w") as f:
        json.dump(decision, f)

    bt = byte_level_table()
    vocab_map = {
        "<unk>": 0, "<s>": 1, "</s>": 2,
        "<|im_start|>": 10, "<|im_end|>": 11,
        "<think>": 12, "</think>": 13,
        "<SPECIAL_100>": 100, "<SPECIAL_101>": 101,
    }
    next_id = 120
    for b in range(256):
        sym = bt[b]
        if sym not in vocab_map:
            vocab_map[sym] = next_id
            next_id += 1
    tok = {"model": {"type": "BPE", "vocab": vocab_map, "merges": []}}
    with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
        json.dump(tok, f)

    tensors = []
    tensors.append(("model.embed_tokens.weight", [vocab, width], make_bf16_tensor(vocab * width, 11, 0.2)))
    tensors.append(("model.norm.weight", [width], make_bf16_ones(width)))
    tensors.append(("lm_head.weight", [vocab, width], make_bf16_tensor(vocab * width, 23, 0.3)))
    qdim = heads * head_dim
    kvdim = kv_heads * head_dim
    for l in range(layers):
        s = 100 * (l + 1)
        tensors.append((f"model.layers.{l}.input_layernorm.weight", [width], make_bf16_ones(width)))
        tensors.append((f"model.layers.{l}.self_attn.q_proj.weight", [qdim, width], make_bf16_tensor(qdim * width, s + 1)))
        tensors.append((f"model.layers.{l}.self_attn.k_proj.weight", [kvdim, width], make_bf16_tensor(kvdim * width, s + 2)))
        tensors.append((f"model.layers.{l}.self_attn.v_proj.weight", [kvdim, width], make_bf16_tensor(kvdim * width, s + 3)))
        tensors.append((f"model.layers.{l}.self_attn.o_proj.weight", [width, qdim], make_bf16_tensor(width * qdim, s + 4)))
        tensors.append((f"model.layers.{l}.post_attention_layernorm.weight", [width], make_bf16_ones(width)))
        tensors.append((f"model.layers.{l}.mlp.gate_proj.weight", [hidden, width], make_bf16_tensor(hidden * width, s + 5)))
        tensors.append((f"model.layers.{l}.mlp.up_proj.weight", [hidden, width], make_bf16_tensor(hidden * width, s + 6)))
        tensors.append((f"model.layers.{l}.mlp.down_proj.weight", [width, hidden], make_bf16_tensor(width * hidden, s + 7)))

    header = {}
    offset = 0
    blobs = []
    for name, shape, data in tensors:
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(os.path.join(model_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def wait_health(port: int, proc: subprocess.Popen):
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with {proc.returncode}")
        try:
            st, body = http_json(f"http://127.0.0.1:{port}/health")
            if st == 200 and body.get("ok"):
                return body
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("timed out waiting for /health")


def run_suite(bin_path: str, model_dir: str, extra_args: list[str]):
    port = free_port()
    proc = subprocess.Popen(
        [bin_path, "--model-dir", model_dir, "--port", str(port), *extra_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health = wait_health(port, proc)
        st, props = http_json(f"http://127.0.0.1:{port}/props")
        assert st == 200 and props["decision"] is True and props["layers"] == 2
        st, models = http_json(f"http://127.0.0.1:{port}/v1/models")
        assert st == 200 and len(models["data"]) == 1

        req_base = {
            "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
            "state": {"tool": "bash", "cmd": "rm -rf /tmp/demo"},
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": "Allow or block?",
                    "criteria": {"allow": "Safe", "prompt": "Ask user", "block": "Unsafe"},
                },
                "destructive": {
                    "type": "noul",
                    "instructions": "Is this destructive?",
                },
                "risk": {
                    "type": "score",
                    "instructions": "Rate risk level.",
                    "criteria": ["Low", "Medium", "High"],
                },
            },
        }
        st1, r_own = http_json(f"http://127.0.0.1:{port}/v1/systemone", req_base)
        assert st1 == 200 and r_own["layout"] == "state_sees_own_question"

        req_packed = dict(req_base, read_kwargs={"decision_attention_layout": "state_sees_no_questions"})
        st2, r_pack = http_json(f"http://127.0.0.1:{port}/v1/decisions", req_packed)
        assert st2 == 200 and r_pack["layout"] == "state_sees_no_questions"

        # Perturb Q3 ("risk") heavily under state_sees_no_questions -> Q1 ("action") and Q2 ("destructive") must be identical!
        req_packed_mod = json.loads(json.dumps(req_packed))
        req_packed_mod["questions"]["risk"]["instructions"] = "COMPLETELY DIFFERENT QUESTION TEXT FOR ISOLATION CHECK 12345"
        st3, r_pack_mod = http_json(f"http://127.0.0.1:{port}/v1/systemone", req_packed_mod)
        assert st3 == 200
        for k, v in r_pack["answers"]["action"]["probabilities"].items():
            assert abs(v - r_pack_mod["answers"]["action"]["probabilities"][k]) < 1e-6, "packed Q1 leaked Q3!"
        assert abs(r_pack["answers"]["destructive"]["noul"] - r_pack_mod["answers"]["destructive"]["noul"]) < 1e-6

        # Verify probability sums and score range
        for resp in (r_own, r_pack):
            ap = resp["answers"]["action"]["probabilities"]
            assert abs(sum(ap.values()) - 1.0) < 1e-6
            assert 0.0 <= resp["answers"]["destructive"]["noul"] <= 1.0
            assert 0.0 <= resp["answers"]["risk"]["score"] <= 2.0

        # Refusals
        st_bad, _ = http_json(f"http://127.0.0.1:{port}/v1/systemone", {"state": "x"})
        assert st_bad == 400
        st_bad2, _ = http_json(
            f"http://127.0.0.1:{port}/v1/systemone",
            dict(req_base, read_kwargs={"decision_attention_layout": "bogus"}),
        )
        assert st_bad2 == 400
        st_404, _ = http_json(f"http://127.0.0.1:{port}/v1/nope")
        assert st_404 == 404

        return health["backend"], r_own, r_pack
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    bin_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/psionic-decision-build/psionic-decision-serve"
    with tempfile.TemporaryDirectory(prefix="nd-test-") as tmp:
        write_synthetic_checkpoint(tmp)
        b_cpu, cpu_own, cpu_pack = run_suite(bin_path, tmp, ["--cpu"])
        assert b_cpu == "cpu"
        b_gpu, gpu_own, gpu_pack = run_suite(bin_path, tmp, [])
        max_diff = 0.0
        for label, a, b in [("own", cpu_own, gpu_own), ("packed", cpu_pack, gpu_pack)]:
            for opt, v in a["answers"]["action"]["probabilities"].items():
                max_diff = max(max_diff, abs(v - b["answers"]["action"]["probabilities"][opt]))
            max_diff = max(max_diff, abs(a["answers"]["destructive"]["noul"] - b["answers"]["destructive"]["noul"]))
            max_diff = max(max_diff, abs(a["answers"]["risk"]["score"] - b["answers"]["risk"]["score"]))
        assert max_diff < 1e-4, f"CPU vs {b_gpu} drift too high: {max_diff}"
        print(
            f"PASS check_nemotron_decision: cpu vs {b_gpu} max_abs_diff={max_diff:.2e}, "
            f"own_choice={gpu_own['answers']['action']['choice']}, "
            f"packed_noul={gpu_pack['answers']['destructive']['noul']:.6f}, "
            f"packed_score={gpu_pack['answers']['risk']['score']:.6f}"
        )


if __name__ == "__main__":
    main()
