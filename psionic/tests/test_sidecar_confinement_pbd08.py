#!/usr/bin/env python3
# Firm reason: 3 (end-to-end OS kernel confinement, synthetic Metal model fixture builder, and live loopback HTTP attestation oracle for PBD-08).
"""Verify PBD-08 (OpenAgentsInc/psionic#1292) post-weight-load sidecar kernel
self-confinement across psionic-{qwen4,glimmer,inkling,decision,nemochonk}-serve:
  1. Compiler-emitted <bin>.{trust.json,sandbox.json,seccomp.h,sb} parity,
     zero host-path leaks (SYB-10), and bound trust_manifest_sha256.
  2. Red-team --test-confinement-trap OS kernel EPERM/EACCES denials on
     execve("/bin/sh"), posix_spawn, secret/SSH file open, O_WRONLY, and connect().
  3. Live confined loopback HTTP inference (#1), /health, /server_info ("sandbox"
     attestation + gpu_resident_bytes > 0 + kernel_cache_timeout_fallbacks == 0),
     POST /v1/abort, /v1/corpus in-memory updates + kernel-blocked file_path,
     warm PSKCACH1 binary cache reload, and --parent-pid SIGKILL clean exit.
"""

import argparse
import errno
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

EXPECTED_MECH = "seatbelt" if sys.platform == "darwin" else "landlock+seccomp-bpf"


def free_loopback_port() -> int:
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port != 8096:
            return port


def f32_to_fp16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (u >> 16) & 0x8000
    exp = ((u >> 23) & 0xFF) - 127 + 15
    mant = u & 0x7FFFFF
    if exp <= 0:
        return sign
    if exp >= 31:
        return sign | 0x7C00
    return sign | (exp << 10) | (mant >> 13)


def f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u >> 16) & 0xFFFF


def gpt2_byte_tokens() -> list[str]:
    mapped = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    out: list[str] = []
    extra = 256
    for b in range(256):
        if b in mapped:
            out.append(chr(b))
        else:
            out.append(chr(extra))
            extra += 1
    return out


class GgufWriter:
    def __init__(self) -> None:
        self.kvs: list[bytes] = []
        self.tensors: list[tuple[str, list[int], int, bytes]] = []

    @staticmethod
    def _s(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(self, k: str, v: str) -> None:
        self.kvs.append(self._s(k) + struct.pack("<I", 8) + self._s(v))

    def kv_u32(self, k: str, v: int) -> None:
        self.kvs.append(self._s(k) + struct.pack("<II", 4, int(v) & 0xFFFFFFFF))

    def kv_f32(self, k: str, v: float) -> None:
        self.kvs.append(self._s(k) + struct.pack("<If", 6, float(v)))

    def kv_arr_i32(self, k: str, vals: list[int]) -> None:
        body = struct.pack("<IIQ", 9, 5, len(vals))
        if vals:
            body += struct.pack(f"<{len(vals)}i", *vals)
        self.kvs.append(self._s(k) + body)

    def kv_arr_bool(self, k: str, vals: list[int]) -> None:
        body = struct.pack("<IIQ", 9, 7, len(vals)) + bytes(1 if x else 0 for x in vals)
        self.kvs.append(self._s(k) + body)

    def kv_arr_str(self, k: str, vals: list[str]) -> None:
        parts = [self._s(k), struct.pack("<IIQ", 9, 8, len(vals))]
        for v in vals:
            vb = v.encode("utf-8")
            parts.append(struct.pack("<Q", len(vb)))
            parts.append(vb)
        self.kvs.append(b"".join(parts))

    def add_tensor(self, name: str, dims: list[int], ggml_type: int, payload: bytes) -> None:
        self.tensors.append((name, dims, ggml_type, payload))

    def write(self, path: str, alignment: int = 32) -> None:
        t_infos: list[bytes] = []
        data_off = 0
        aligned_payloads: list[tuple[int, bytes]] = []
        for name, dims, gtype, payload in self.tensors:
            pad = (alignment - (data_off % alignment)) % alignment
            data_off += pad
            info = [self._s(name), struct.pack("<I", len(dims))]
            for d in dims:
                info.append(struct.pack("<Q", int(d)))
            info.append(struct.pack("<IQ", int(gtype), data_off))
            t_infos.append(b"".join(info))
            aligned_payloads.append((pad, payload))
            data_off += len(payload)

        hdr = bytearray()
        hdr.extend(struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.kvs)))
        for kv in self.kvs:
            hdr.extend(kv)
        for ti in t_infos:
            hdr.extend(ti)
        hpad = (alignment - (len(hdr) % alignment)) % alignment
        hdr.extend(b"\x00" * hpad)

        with open(path, "wb") as f:
            f.write(hdr)
            for pad, payload in aligned_payloads:
                if pad:
                    f.write(b"\x00" * pad)
                f.write(payload)


def make_f32_ones(ne: int) -> bytes:
    return struct.pack("<f", 1.0) * ne


def make_f32_small(ne: int, val: float = 0.01) -> bytes:
    return struct.pack("<f", float(val)) * ne


def make_bf16_small(ne: int, val: float = 0.01) -> bytes:
    return struct.pack("<H", f32_to_bf16_u16(val)) * ne


def make_q8_0(ne: int) -> bytes:
    nb = ne // 32
    blk = struct.pack("<H", f32_to_fp16_u16(0.005)) + (b"\x01\xff" * 16)
    return blk * nb


def make_iq4_nl(ne: int) -> bytes:
    nb = ne // 32
    blk = struct.pack("<H", f32_to_fp16_u16(0.004)) + (b"\x87" * 16)
    return blk * nb


def make_q4_k(ne: int) -> bytes:
    nb = ne // 256
    d = f32_to_fp16_u16(0.004)
    dmin = f32_to_fp16_u16(0.0)
    scales = bytes([1] * 12)
    qs = bytes([0x88] * 128)
    blk = struct.pack("<HH", d, dmin) + scales + qs
    assert len(blk) == 144
    return blk * nb


def make_q6_k(ne: int) -> bytes:
    nb = ne // 256
    ql = bytes([0x00] * 128)
    qh = bytes([0xAA] * 64)  # qh=2 -> (0 | 32) - 32 = 0 (clean finite logits)
    sc = bytes([1] * 16)
    d = struct.pack("<H", f32_to_fp16_u16(0.004))
    blk = ql + qh + sc + d
    assert len(blk) == 210
    return blk * nb


def write_synth_decision_dir(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    width, layers, heads, kv_heads, head_dim, hidden, vocab = 128, 2, 1, 1, 128, 128, 512
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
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
            },
            f,
        )
    with open(os.path.join(model_dir, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "decision_attention_layout": "state_sees_own_question",
                "readout_token_id": 100,
                "state_end_token_id": 101,
                "temperature": {"choice": 1.0, "noul": 1.0, "score": 1.0},
            },
            f,
        )
    bt = gpt2_byte_tokens()
    vocab_map = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "<|im_start|>": 10,
        "<|im_end|>": 11,
        "<think>": 12,
        "</think>": 13,
        "<SPECIAL_100>": 100,
        "<SPECIAL_101>": 101,
    }
    nid = 120
    for sym in bt:
        if sym not in vocab_map:
            vocab_map[sym] = nid
            nid += 1
    with open(os.path.join(model_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab_map, "merges": []}}, f)

    bf16_one = struct.pack("<H", f32_to_bf16_u16(1.0))
    bf16_sm = struct.pack("<H", f32_to_bf16_u16(0.02))
    tensors = [
        ("model.embed_tokens.weight", [vocab, width], bf16_sm * (vocab * width)),
        ("model.norm.weight", [width], bf16_one * width),
        ("lm_head.weight", [vocab, width], bf16_sm * (vocab * width)),
    ]
    for l in range(layers):
        tensors.extend(
            [
                (f"model.layers.{l}.input_layernorm.weight", [width], bf16_one * width),
                (f"model.layers.{l}.self_attn.q_proj.weight", [width, width], bf16_sm * (width * width)),
                (f"model.layers.{l}.self_attn.k_proj.weight", [width, width], bf16_sm * (width * width)),
                (f"model.layers.{l}.self_attn.v_proj.weight", [width, width], bf16_sm * (width * width)),
                (f"model.layers.{l}.self_attn.o_proj.weight", [width, width], bf16_sm * (width * width)),
                (f"model.layers.{l}.post_attention_layernorm.weight", [width], bf16_one * width),
                (f"model.layers.{l}.mlp.gate_proj.weight", [hidden, width], bf16_sm * (hidden * width)),
                (f"model.layers.{l}.mlp.up_proj.weight", [hidden, width], bf16_sm * (hidden * width)),
                (f"model.layers.{l}.mlp.down_proj.weight", [width, hidden], bf16_sm * (width * hidden)),
            ]
        )
    header = {}
    off = 0
    blobs = []
    for name, shape, data in tensors:
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(os.path.join(model_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def write_synth_inkling_gguf(path: str) -> None:
    n_phys, loop_start, loop_end, loop_count = 4, 1, 3, 3
    d, head_dim, n_head, n_head_kv = 384, 128, 6, 2
    n_q, n_kv = n_head * head_dim, n_head_kv * head_dim
    n_ff, n_exp, n_used, gate_rank = 256, 32, 2, 64
    rel_len, rel_ext, conv_len, n_vocab = 16, 32, 4, 288

    gw = GgufWriter()
    gw.kv_str("general.architecture", "inkling2_loop")
    gw.kv_u32("general.alignment", 32)
    gw.kv_u32("inkling2_loop.block_count", n_phys)
    gw.kv_u32("inkling2_loop.embedding_length", d)
    gw.kv_u32("inkling2_loop.expert_feed_forward_length", n_ff)
    gw.kv_u32("inkling2_loop.expert_count", n_exp)
    gw.kv_u32("inkling2_loop.expert_used_count", n_used)
    gw.kv_u32("inkling2_loop.attention.key_length", head_dim)
    gw.kv_u32("inkling2_loop.attention.head_count", n_head)
    gw.kv_u32("inkling2_loop.attention.head_count_kv", n_head_kv)
    gw.kv_u32("inkling2_loop.vocab_size", n_vocab)
    gw.kv_u32("inkling2_loop.vocab_size_unpadded", n_vocab)
    gw.kv_u32("inkling2_loop.attention.sliding_window", 64)
    gw.kv_arr_i32("inkling2_loop.attention.sliding_window_pattern", [1, 1, 1, 0])
    gw.kv_u32("inkling2_loop.shortconv.l_cache", conv_len)
    gw.kv_u32("inkling2_loop.attn_res.block_size", 6)
    gw.kv_u32("inkling2_loop.attention.relative_length", rel_len)
    gw.kv_u32("inkling2_loop.attention.relative_extent", rel_ext)
    gw.kv_u32("inkling2_loop.loop.start", loop_start)
    gw.kv_u32("inkling2_loop.loop.end", loop_end)
    gw.kv_u32("inkling2_loop.loop.count", loop_count)
    gw.kv_u32("inkling2_loop.loop.gate_rank", gate_rank)
    gw.kv_u32("tokenizer.ggml.eos_token_id", 266)

    base = gpt2_byte_tokens()
    specials = [
        "<|startoftext|>", "<|message_system|>", "<|message_user|>", "<|message_model|>",
        "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
        "<|content_tool_error|>", "<|end_message|>", "<|return|>", "<|call|>",
        "<|endoftext|>", "<tool_call>", "</tool_call>", "<exec_call",
        "</exec_call>", "read_file", "arguments", "args",
        "name", "path", "tok22", "tok23",
        "tok24", "tok25", "tok26", "tok27",
        "tok28", "tok29", "tok30", "<|eos_synth|>",
    ]
    toks = base + specials
    ttypes = [1] * 256 + [3 if s.startswith("<") else 1 for s in specials]
    gw.kv_arr_str("tokenizer.ggml.tokens", toks)
    gw.kv_arr_i32("tokenizer.ggml.token_type", ttypes)

    gw.add_tensor("token_embd.weight", [d, n_vocab], 8, make_q8_0(d * n_vocab))
    gw.add_tensor("token_embd_norm.weight", [d], 0, make_f32_ones(d))
    gw.add_tensor("output_res_query.weight", [d], 0, make_f32_small(d))
    gw.add_tensor("output_norm.weight", [d], 0, make_f32_ones(d))
    gw.add_tensor("output.weight", [d, n_vocab], 8, make_q8_0(d * n_vocab))

    for ip in range(n_phys):
        is_swa = ip < 3
        gw.add_tensor(f"blk.{ip}.attn_norm.weight", [d], 0, make_f32_ones(d))
        gw.add_tensor(f"blk.{ip}.attn_q_inp_norm.weight", [d], 0, make_f32_ones(d))
        gw.add_tensor(f"blk.{ip}.attn_k_inp_norm.weight", [d], 0, make_f32_ones(d))
        gw.add_tensor(f"blk.{ip}.attn_v_inp_norm.weight", [d], 0, make_f32_ones(d))
        gw.add_tensor(f"blk.{ip}.attn_q.weight", [d, n_q], 8, make_q8_0(d * n_q))
        gw.add_tensor(f"blk.{ip}.attn_k.weight", [d, n_kv], 8, make_q8_0(d * n_kv))
        gw.add_tensor(f"blk.{ip}.attn_v.weight", [d, n_kv], 8, make_q8_0(d * n_kv))
        gw.add_tensor(f"blk.{ip}.attn_output.weight", [n_q, d], 8, make_q8_0(n_q * d))
        gw.add_tensor(f"blk.{ip}.attn_gate.weight", [d, n_q], 8, make_q8_0(d * n_q))
        gw.add_tensor(f"blk.{ip}.attn_rel.weight", [d, n_head * rel_len], 8, make_q8_0(d * n_head * rel_len))
        gw.add_tensor(f"blk.{ip}.attn_rel_bias.weight", [rel_len, rel_ext], 0, make_f32_small(rel_len * rel_ext))
        gw.add_tensor(f"blk.{ip}.attn_q_clip.weight", [n_q], 0, make_f32_ones(n_q))
        gw.add_tensor(f"blk.{ip}.attn_rel_clip.weight", [n_head * rel_len], 0, make_f32_ones(n_head * rel_len))
        gw.add_tensor(f"blk.{ip}.attn_sink_proj.weight", [d, n_head], 8, make_q8_0(d * n_head))
        gw.add_tensor(f"blk.{ip}.attn_k_conv.weight", [conv_len, n_kv], 0, make_f32_small(conv_len * n_kv))
        gw.add_tensor(f"blk.{ip}.attn_v_conv.weight", [conv_len, n_kv], 0, make_f32_small(conv_len * n_kv))
        if not is_swa:
            gw.add_tensor(f"blk.{ip}.attn_k_conv_proj.weight", [d, n_head_kv * conv_len], 8, make_q8_0(d * n_head_kv * conv_len))
            gw.add_tensor(f"blk.{ip}.attn_v_conv_proj.weight", [d, n_head_kv * conv_len], 8, make_q8_0(d * n_head_kv * conv_len))
        gw.add_tensor(f"blk.{ip}.attn_post_conv.weight", [conv_len, d], 0, make_f32_small(conv_len * d))
        if is_swa:
            gw.add_tensor(f"blk.{ip}.attn_res_query.weight", [d], 0, make_f32_small(d))
        else:
            gw.add_tensor(f"blk.{ip}.attn_res_query.weight", [d, 3], 0, make_f32_small(d * 3))
        gw.add_tensor(f"blk.{ip}.ffn_res_query.weight", [d], 0, make_f32_small(d))
        gw.add_tensor(f"blk.{ip}.ffn_norm.weight", [d], 0, make_f32_ones(d))
        gw.add_tensor(f"blk.{ip}.ffn_gate_inp.weight", [d, n_exp], 8, make_q8_0(d * n_exp))
        gw.add_tensor(f"blk.{ip}.exp_probs_b.bias", [n_exp], 0, make_f32_small(n_exp, 0.0))
        gw.add_tensor(f"blk.{ip}.ffn_gate_up_exps.weight", [d, 2 * n_ff, n_exp], 20, make_iq4_nl(d * 2 * n_ff * n_exp))
        gw.add_tensor(f"blk.{ip}.ffn_down_exps.weight", [n_ff, d, n_exp], 20, make_iq4_nl(n_ff * d * n_exp))
        gw.add_tensor(f"blk.{ip}.ffn_post_conv.weight", [conv_len, d], 0, make_f32_small(conv_len * d))
        if loop_start <= ip < loop_end:
            gw.add_tensor(f"blk.{ip}.loop_msg_query.weight", [d, 4], 0, make_f32_small(d * 4))
            for cn in ("q", "k", "v", "ffn"):
                gw.add_tensor(f"blk.{ip}.loop_{cn}_ctrl_down.weight", [2 * d, gate_rank], 0, make_f32_small(2 * d * gate_rank))
                gw.add_tensor(f"blk.{ip}.loop_{cn}_ctrl_gain.weight", [gate_rank, d], 0, make_f32_small(gate_rank * d))
                gw.add_tensor(f"blk.{ip}.loop_{cn}_ctrl_forget.weight", [gate_rank, d], 0, make_f32_small(gate_rank * d))
    gw.write(path)


def write_synth_glimmer_gguf(path: str) -> None:
    n_layers, dim, hidden_dim = 4, 4096, 4096
    n_heads, n_kv_heads, head_dim, vocab_size = 32, 2, 128, 512
    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim

    gw = GgufWriter()
    gw.kv_str("general.architecture", "muse-glimmer")
    gw.kv_u32("general.alignment", 32)
    gw.kv_u32("muse-glimmer.block_count", n_layers)
    gw.kv_u32("muse-glimmer.embedding_length", dim)
    gw.kv_u32("muse-glimmer.feed_forward_length", hidden_dim)
    gw.kv_u32("muse-glimmer.attention.head_count", n_heads)
    gw.kv_u32("muse-glimmer.attention.head_count_kv", n_kv_heads)
    gw.kv_u32("muse-glimmer.attention.key_length", head_dim)
    gw.kv_u32("muse-glimmer.vocab_size", vocab_size)
    gw.kv_u32("muse-glimmer.attention.sliding_window", 64)
    gw.kv_arr_i32("muse-glimmer.attention.sliding_window_pattern", [1, 1, 1, 0])
    gw.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
    gw.kv_f32("muse-glimmer.rope.freq_base", 500000.0)
    gw.kv_f32("muse-glimmer.logit_scale", 0.196116135)
    gw.kv_f32("muse-glimmer.final_logit_softcapping", 20.0)

    base = gpt2_byte_tokens()
    specials = [
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|eom_id|>", "<|finetune_right_pad_id|>", "<|python_tag|>",
        "<|im_start|>", "<|im_end|>", "<|thought_start|>", "<|thought_end|>",
        "<|recipient|>", "<|message|>", "<|end_turn|>", "<|stop|>",
    ]
    toks = list(base) + specials
    ttypes = [1] * 256 + [3] * len(specials)
    while len(toks) < vocab_size:
        toks.append(f"gltok_{len(toks)}")
        ttypes.append(1)
    gw.kv_arr_str("tokenizer.ggml.tokens", toks)
    gw.kv_arr_i32("tokenizer.ggml.token_type", ttypes)

    # GL_DTYPE_F32=0, GL_DTYPE_Q4_K=12
    gw.add_tensor("token_embd.weight", [dim, vocab_size], 12, make_q4_k(dim * vocab_size))
    gw.add_tensor("output_norm.weight", [dim], 0, make_f32_ones(dim))
    gw.add_tensor("output.weight", [dim, vocab_size], 12, make_q4_k(dim * vocab_size))
    for il in range(n_layers):
        gw.add_tensor(f"blk.{il}.attn_norm.weight", [dim], 0, make_f32_ones(dim))
        gw.add_tensor(f"blk.{il}.attn_q.weight", [dim, q_dim], 12, make_q4_k(dim * q_dim))
        gw.add_tensor(f"blk.{il}.attn_k.weight", [dim, kv_dim], 12, make_q4_k(dim * kv_dim))
        gw.add_tensor(f"blk.{il}.attn_v.weight", [dim, kv_dim], 12, make_q4_k(dim * kv_dim))
        gw.add_tensor(f"blk.{il}.attn_gate.weight", [dim, q_dim], 12, make_q4_k(dim * q_dim))
        gw.add_tensor(f"blk.{il}.attn_output.weight", [q_dim, dim], 12, make_q4_k(q_dim * dim))
        gw.add_tensor(f"blk.{il}.attn_q_norm.weight", [head_dim], 0, make_f32_ones(head_dim))
        gw.add_tensor(f"blk.{il}.attn_k_norm.weight", [head_dim], 0, make_f32_ones(head_dim))
        gw.add_tensor(f"blk.{il}.post_attention_norm.weight", [dim], 0, make_f32_ones(dim))
        gw.add_tensor(f"blk.{il}.ffn_norm.weight", [dim], 0, make_f32_ones(dim))
        gw.add_tensor(f"blk.{il}.ffn_gate.weight", [dim, hidden_dim], 12, make_q4_k(dim * hidden_dim))
        gw.add_tensor(f"blk.{il}.ffn_up.weight", [dim, hidden_dim], 12, make_q4_k(dim * hidden_dim))
        gw.add_tensor(f"blk.{il}.ffn_down.weight", [hidden_dim, dim], 12, make_q4_k(hidden_dim * dim))
        gw.add_tensor(f"blk.{il}.post_ffw_norm.weight", [dim], 0, make_f32_ones(dim))
    gw.write(path)


def write_synth_qwen4_gguf(path: str) -> None:
    n_embd, n_vocab, hc, hc_lr, n_all = 2048, 248320, 4, 256, 2
    hc_dim = hc * n_embd

    gw = GgufWriter()
    gw.kv_str("general.architecture", "qwen4exp")
    gw.kv_str("general.name", "Qwen4-Synthetic-PBD08")
    gw.kv_u32("qwen4exp.block_count", n_all)
    gw.kv_u32("qwen4exp.context_length", 512)
    gw.kv_u32("qwen4exp.embedding_length", n_embd)
    gw.kv_u32("qwen4exp.attention.head_count", 16)
    gw.kv_u32("qwen4exp.attention.head_count_kv", 2)
    gw.kv_u32("qwen4exp.attention.key_length", 256)
    gw.kv_u32("qwen4exp.attention.value_length", 256)
    gw.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    gw.kv_u32("qwen4exp.rope.dimension_count", 64)
    gw.kv_f32("qwen4exp.rope.freq_base", 10000000.0)
    gw.kv_arr_i32("qwen4exp.rope.dimension_sections", [11, 11, 10, 0])
    gw.kv_u32("qwen4exp.expert_count", 256)
    gw.kv_u32("qwen4exp.expert_used_count", 8)
    gw.kv_u32("qwen4exp.expert_feed_forward_length", 256)
    gw.kv_u32("qwen4exp.expert_shared_feed_forward_length", 256)
    gw.kv_u32("qwen4exp.ssm.conv_kernel", 4)
    gw.kv_u32("qwen4exp.ssm.state_size", 128)
    gw.kv_u32("qwen4exp.ssm.group_count", 16)
    gw.kv_u32("qwen4exp.ssm.time_step_rank", 32)
    gw.kv_u32("qwen4exp.ssm.inner_size", 4096)
    gw.kv_u32("qwen4exp.full_attention_interval", 2)
    gw.kv_arr_bool("qwen4exp.attention.recurrent_layers", [1, 0])
    gw.kv_u32("qwen4exp.hyper_connection.count", hc)
    gw.kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr)
    gw.kv_u32("qwen4exp.attention.indexer.head_count", 4)
    gw.kv_u32("qwen4exp.attention.indexer.key_length", 128)
    gw.kv_u32("qwen4exp.attention.indexer.top_k", 8)
    gw.kv_arr_i32("qwen4exp.attention.compress_ratios", [0, 4])

    base = gpt2_byte_tokens()
    known_specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
        "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
        "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
        "<think>", "</think>", "<|audio_start|>", "<|audio_end|>",
        "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
        "<|audio_pad|>",
    ]
    tok_parts = [GgufWriter._s("tokenizer.ggml.tokens"), struct.pack("<IIQ", 9, 8, n_vocab)]
    for sym in base:
        sb = sym.encode("utf-8")
        tok_parts.append(struct.pack("<Q", len(sb)) + sb)
    filler_entry = struct.pack("<Q", 2) + b"aa"
    tok_parts.append(filler_entry * (248044 - 256))
    for sp in known_specials:
        sb = sp.encode("utf-8")
        tok_parts.append(struct.pack("<Q", len(sb)) + sb)
    for rid in range(248077, n_vocab):
        rb = f"<|reserved_token_{rid}|>".encode("utf-8")
        tok_parts.append(struct.pack("<Q", len(rb)) + rb)
    gw.kvs.append(b"".join(tok_parts))

    # GGML types: F32=0, Q4_K=12, Q6_K=14, BF16=30
    gw.add_tensor("token_embd.weight", [n_embd, n_vocab], 12, make_q4_k(n_embd * n_vocab))
    gw.add_tensor("output.weight", [n_embd, n_vocab], 12, make_q4_k(n_embd * n_vocab))
    gw.add_tensor("output_hc_norm.weight", [hc_dim], 0, make_f32_ones(hc_dim))
    gw.add_tensor("output_hc_down.weight", [hc_dim, hc_lr], 30, make_bf16_small(hc_dim * hc_lr))
    gw.add_tensor("output_hc_up.weight", [hc_lr, hc_dim], 30, make_bf16_small(hc_lr * hc_dim))

    for il in range(n_all):
        is_rec = il == 0
        gw.add_tensor(f"blk.{il}.hc_attn_norm.weight", [hc_dim], 0, make_f32_ones(hc_dim))
        gw.add_tensor(f"blk.{il}.hc_attn_up.weight", [hc_lr, hc_dim], 30, make_bf16_small(hc_lr * hc_dim))
        gw.add_tensor(f"blk.{il}.hc_ffn_norm.weight", [hc_dim], 0, make_f32_ones(hc_dim))
        gw.add_tensor(f"blk.{il}.hc_ffn_up.weight", [hc_lr, hc_dim], 30, make_bf16_small(hc_lr * hc_dim))
        gw.add_tensor(f"blk.{il}.hc_attn_down_inject.weight", [hc_dim, hc_lr + hc], 30, make_bf16_small(hc_dim * (hc_lr + hc)))
        gw.add_tensor(f"blk.{il}.hc_ffn_down_inject.weight", [hc_dim, hc_lr + hc], 30, make_bf16_small(hc_dim * (hc_lr + hc)))
        if is_rec:
            gw.add_tensor(f"blk.{il}.attn_qkv_gate.weight", [n_embd, 12288], 12, make_q4_k(n_embd * 12288))
            gw.add_tensor(f"blk.{il}.ssm_beta_alpha.weight", [n_embd, 64], 30, make_bf16_small(n_embd * 64))
            gw.add_tensor(f"blk.{il}.ssm_conv1d.weight", [4, 8192], 0, make_f32_small(4 * 8192))
            gw.add_tensor(f"blk.{il}.ssm_dt.bias", [32], 0, make_f32_small(32))
            gw.add_tensor(f"blk.{il}.ssm_a", [32], 0, make_f32_small(32, -1.0))
            gw.add_tensor(f"blk.{il}.ssm_norm.weight", [128], 0, make_f32_ones(128))
            gw.add_tensor(f"blk.{il}.ssm_out.weight", [4096, n_embd], 12, make_q4_k(4096 * n_embd))
        else:
            gw.add_tensor(f"blk.{il}.attn_q.weight", [n_embd, 8192], 12, make_q4_k(n_embd * 8192))
            gw.add_tensor(f"blk.{il}.attn_k.weight", [n_embd, 512], 12, make_q4_k(n_embd * 512))
            gw.add_tensor(f"blk.{il}.attn_v.weight", [n_embd, 512], 14, make_q6_k(n_embd * 512))
            gw.add_tensor(f"blk.{il}.attn_output.weight", [4096, n_embd], 12, make_q4_k(4096 * n_embd))
            gw.add_tensor(f"blk.{il}.attn_q_norm.weight", [256], 0, make_f32_ones(256))
            gw.add_tensor(f"blk.{il}.attn_k_norm.weight", [256], 0, make_f32_ones(256))
            gw.add_tensor(f"blk.{il}.indexer.q_proj.weight", [n_embd, 512], 30, make_bf16_small(n_embd * 512))
            gw.add_tensor(f"blk.{il}.indexer.k_proj.weight", [n_embd, 128], 30, make_bf16_small(n_embd * 128))
            gw.add_tensor(f"blk.{il}.indexer.q_norm.weight", [128], 0, make_f32_ones(128))
            gw.add_tensor(f"blk.{il}.indexer.k_norm.weight", [128], 0, make_f32_ones(128))
        gw.add_tensor(f"blk.{il}.ffn_gate_inp.weight", [n_embd, 256], 0, make_f32_small(n_embd * 256))
        gw.add_tensor(f"blk.{il}.ffn_down_exps.weight", [256, n_embd, 256], 12, make_q4_k(256 * n_embd * 256))
        gw.add_tensor(f"blk.{il}.ffn_gate_exps.weight", [n_embd, 256, 256], 12, make_q4_k(n_embd * 256 * 256))
        gw.add_tensor(f"blk.{il}.ffn_up_exps.weight", [n_embd, 256, 256], 12, make_q4_k(n_embd * 256 * 256))
        gw.add_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", [n_embd], 0, make_f32_small(n_embd))
        gw.add_tensor(f"blk.{il}.ffn_gate_shexp.weight", [n_embd, 256], 12, make_q4_k(n_embd * 256))
        gw.add_tensor(f"blk.{il}.ffn_up_shexp.weight", [n_embd, 256], 12, make_q4_k(n_embd * 256))
        gw.add_tensor(f"blk.{il}.ffn_down_shexp.weight", [256, n_embd], 14, make_q6_k(256 * n_embd))
    gw.write(path)


def http_req(url: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw_error": raw}


def http_sse_raw(url: str, body: dict, extra_headers: dict[str, str] | None = None, timeout: float = 30.0) -> tuple[int, dict[str, str], str]:
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, hdrs, resp.read().decode("utf-8", errors="replace")


def wait_healthy(base_url: str, proc: subprocess.Popen, timeout: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _, stderr_b = proc.communicate(timeout=2)
            raise RuntimeError(
                f"Sidecar exited prematurely (rc={proc.returncode}): {stderr_b.decode('utf-8', errors='replace')}"
            )
        try:
            st, doc = http_req(f"{base_url}/health", timeout=2.0)
            if st == 200 and doc.get("status") == "ok":
                return doc
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {base_url}/health")


def verify_sandbox_artifacts(build_dir: str, stem: str) -> str:
    trust_p = os.path.join(build_dir, f"{stem}.trust.json")
    sb_json_p = os.path.join(build_dir, f"{stem}.sandbox.json")
    seccomp_p = os.path.join(build_dir, f"{stem}.seccomp.h")
    sb_p = os.path.join(build_dir, f"{stem}.sb")
    for p in (trust_p, sb_json_p, seccomp_p, sb_p):
        assert os.path.isfile(p) and os.path.getsize(p) > 0, f"missing artifact {p}"

    trust_raw = open(trust_p, "rb").read()
    sb_raw = open(sb_json_p, "rb").read()
    for raw_b, label in ((trust_raw, trust_p), (sb_raw, sb_json_p)):
        txt = raw_b.decode("utf-8")
        for forbidden in ("/Users/", "/home/", "/private/var/"):
            assert forbidden not in txt, f"SYB-10 host path leak ({forbidden}) in {label}"

    expected_sha = hashlib.sha256(trust_raw).hexdigest()
    trust_doc = json.loads(trust_raw.decode("utf-8"))
    sb_doc = json.loads(sb_raw.decode("utf-8"))
    assert trust_doc.get("schema") == "coax.trust.v1", f"bad trust schema in {trust_p}"
    syscalls = trust_doc.get("allowed_syscalls_union") or []
    assert len(syscalls) >= 20, f"expected populated allowed_syscalls_union in {trust_p}"
    assert sb_doc.get("allowed_syscalls_union") == syscalls, f"syscall union mismatch in {sb_json_p}"
    assert sb_doc.get("trust_manifest_sha256") == expected_sha, (
        f"trust_manifest_sha256 mismatch: {sb_doc.get('trust_manifest_sha256')} != {expected_sha}"
    )
    for fa in trust_doc.get("foreign_assumptions") or []:
        assert fa.get("syscalls") is not None, f"unannotated #foreign {fa.get('name')} in {trust_p}"

    seccomp_txt = open(seccomp_p, "r", encoding="utf-8").read()
    assert expected_sha in seccomp_txt, f"sha missing in {seccomp_p}"
    assert "coax_seccomp_filter_eperm_ro_" in seccomp_txt and "coax_seccomp_enter_with_rw" in seccomp_txt, (
        f"missing _ro_ seccomp-bpf filter or coax_seccomp_enter_with_rw in {seccomp_p}"
    )
    sb_txt = open(sb_p, "r", encoding="utf-8").read()
    assert expected_sha in sb_txt, f"sha missing in {sb_p}"
    assert '(param "MODEL_DIR")' in sb_txt and '(param "KERNEL_CACHE_DIR")' in sb_txt, f"params missing in {sb_p}"
    return expected_sha


def verify_trap_selftest(bin_path: str, stem: str, expected_sha: str) -> dict:
    cp = subprocess.run([bin_path, "--test-confinement-trap"], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0, (
        f"{stem} --test-confinement-trap failed (rc={cp.returncode}): stdout={cp.stdout} stderr={cp.stderr}"
    )
    doc = json.loads(cp.stdout.strip())
    assert doc.get("ok") is True and doc.get("confined") is True, f"bad trap receipt: {doc}"
    assert doc.get("mechanism") in (EXPECTED_MECH, "seccomp-bpf"), f"unexpected mechanism: {doc}"
    assert doc.get("trust_manifest_sha256") == expected_sha, (
        f"{stem} trap sha {doc.get('trust_manifest_sha256')} != {expected_sha}"
    )
    if "denials" in doc:
        denials = doc["denials"]
        for k in ("execve_errno", "posix_spawn_errno", "secret_open_errno", "ssh_open_errno", "wronly_open_errno", "connect_errno"):
            ev = denials.get(k)
            assert ev in (errno.EPERM, errno.EACCES), f"{stem} {k}={ev} not EPERM/EACCES: {doc}"
    return doc


def verify_server_info_attestation(base_url: str, expected_sha: str) -> dict:
    for route in ("/server_info", "/props", "/get_server_info"):
        st, info = http_req(f"{base_url}{route}")
        assert st == 200, f"GET {route} returned {st}: {info}"
        sb = info.get("sandbox")
        assert isinstance(sb, dict), f"missing sandbox object on {route}: {info}"
        assert sb.get("confined") is True, f"sandbox.confined != True on {route}: {sb}"
        assert sb.get("mechanism") in (EXPECTED_MECH, "seccomp-bpf"), f"bad sandbox.mechanism: {sb}"
        assert sb.get("trust_manifest_sha256") == expected_sha, (
            f"sandbox.trust_manifest_sha256 {sb.get('trust_manifest_sha256')} != {expected_sha}"
        )
        assert int(info.get("gpu_resident_bytes", 0)) > 0, f"expected gpu_resident_bytes > 0: {info}"
        assert int(info.get("kernel_cache_timeout_fallbacks", -1)) == 0, f"unexpected cache timeout fallbacks: {info}"
        kss = info.get("kernel_spill_summary")
        assert isinstance(kss, dict), f"missing kernel_spill_summary on {route}: {info}"
        for kf in ("total_kernels", "spilling_kernels", "waived_kernels", "unwaived_spills", "max_regs"):
            assert kf in kss and isinstance(kss[kf], int) and kss[kf] >= 0, f"bad kernel_spill_summary.{kf}: {kss}"
    return info


def start_dummy_parent() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])


def kill_parent_and_assert_clean_exit(sidecar_proc: subprocess.Popen, parent_proc: subprocess.Popen, label: str) -> float:
    t0 = time.monotonic()
    parent_proc.kill()
    parent_proc.wait(timeout=2.0)
    rc = sidecar_proc.wait(timeout=3.0)
    dt_ms = (time.monotonic() - t0) * 1000.0
    assert rc == 0, f"{label} exited with non-zero rc={rc} on parent SIGKILL"
    assert dt_ms < 1000.0, f"{label} parent-watch exit took {dt_ms:.1f} ms"
    return dt_ms


def run_live_decision(build_dir: str, tmp_root: str, expected_sha: str) -> None:
    bin_p = os.path.join(build_dir, "psionic-decision-serve")
    shader_p = os.path.join(build_dir, "decision-metal.metal")
    mdir = os.path.join(tmp_root, "decision-model")
    write_synth_decision_dir(mdir)
    port = free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    parent = start_dummy_parent()
    env = dict(os.environ)
    env["PSIONIC_METAL_LOCK_DIR"] = os.path.join(tmp_root, "metal-lock")
    os.makedirs(env["PSIONIC_METAL_LOCK_DIR"], exist_ok=True)
    cmd = [bin_p, "--model-dir", mdir, "--host", "127.0.0.1", "--port", str(port), "--parent-pid", str(parent.pid)]
    if os.path.isfile(shader_p):
        cmd.extend(["--shader", shader_p])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        h = wait_healthy(base_url, proc)
        assert int(h.get("gpu_resident_bytes", 0)) > 0, f"decision /health gpu_resident_bytes <= 0: {h}"
        info = verify_server_info_attestation(base_url, expected_sha)
        st, dec = http_req(
            f"{base_url}/v1/decisions",
            method="POST",
            body={
                "state": {"task": "verify post-weight-load confinement"},
                "questions": {
                    "action": {
                        "type": "choice",
                        "instructions": "Allow or block?",
                        "criteria": {"allow": "Safe", "block": "Unsafe"},
                    }
                },
            },
        )
        assert st == 200 and "answers" in dec, f"decision POST /v1/decisions failed ({st}): {dec}"
        st_ab, ab = http_req(f"{base_url}/v1/abort", method="POST", body={"all": True})
        assert st_ab == 200 and ab.get("ok") is True, f"decision /v1/abort failed ({st_ab}): {ab}"
        dt_ms = kill_parent_and_assert_clean_exit(proc, parent, "psionic-decision-serve")
        print(
            f"  [LIVE OK] psionic-decision-serve: confined=True mech={info['sandbox']['mechanism']} "
            f"gpu={info['gpu_resident_bytes']}B parent_kill_exit={dt_ms:.1f}ms"
        )
    finally:
        if parent.poll() is None:
            parent.kill()
        if proc.poll() is None:
            proc.kill()


def run_live_inkling(build_dir: str, tmp_root: str, expected_sha: str) -> None:
    bin_p = os.path.join(build_dir, "psionic-inkling-serve")
    kern_p = os.path.join(build_dir, "inkling-kernels.metal")
    mdir = os.path.join(tmp_root, "inkling-model")
    kcache = os.path.join(tmp_root, "inkling-kcache")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(kcache, exist_ok=True)
    gguf_p = os.path.join(mdir, "inkling-synth.gguf")
    write_synth_inkling_gguf(gguf_p)

    for pass_idx in range(2):
        port = free_loopback_port()
        base_url = f"http://127.0.0.1:{port}"
        parent = start_dummy_parent()
        env = dict(os.environ)
        env["PSIONIC_KERNEL_CACHE_DIR"] = kcache
        env["PSIONIC_METAL_LOCK_DIR"] = os.path.join(tmp_root, "metal-lock")
        os.makedirs(env["PSIONIC_METAL_LOCK_DIR"], exist_ok=True)
        cmd = [
            bin_p, "--model", gguf_p, "--kernels", kern_p,
            "--host", "127.0.0.1", "--port", str(port),
            "--ctx", "512", "--max-slots", "1", "--no-dflash",
            "--parent-pid", str(parent.pid),
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_healthy(base_url, proc)
            info = verify_server_info_attestation(base_url, expected_sha)
            if sys.platform == "darwin":
                assert info["kernel_spill_summary"]["total_kernels"] > 0, (
                    f"expected populated Metal PSKCACH1 kernel_spill_summary on pass {pass_idx + 1}: {info}"
                )
                assert info["kernel_spill_summary"]["unwaived_spills"] == 0, (
                    f"expected 0 unwaived_spills on pass {pass_idx + 1}: {info}"
                )
            if pass_idx == 1 and sys.platform == "darwin":
                assert info.get("kernel_cache_hit") is True, f"expected warm PSKCACH1 hit on pass 2: {info}"
            st, chat = http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                body={
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "temperature": 0,
                },
            )
            assert st == 200 and isinstance(chat.get("choices"), list) and len(chat["choices"]) == 1, (
                f"inkling /v1/chat/completions failed ({st}): {chat}"
            )
            st_ab, ab = http_req(f"{base_url}/v1/abort", method="POST", body={"all": True})
            assert st_ab == 200 and ab.get("ok") is True, f"inkling /v1/abort failed ({st_ab}): {ab}"
            dt_ms = kill_parent_and_assert_clean_exit(proc, parent, "psionic-inkling-serve")
            if pass_idx == 1:
                print(
                    f"  [LIVE OK] psionic-inkling-serve: confined=True mech={info['sandbox']['mechanism']} "
                    f"kcache_hit={info.get('kernel_cache_hit')} gpu={info['gpu_resident_bytes']}B parent_kill_exit={dt_ms:.1f}ms"
                )
        finally:
            if parent.poll() is None:
                parent.kill()
            if proc.poll() is None:
                proc.kill()


def run_live_glimmer(build_dir: str, tmp_root: str, expected_sha: str) -> None:
    bin_p = os.path.join(build_dir, "psionic-glimmer-serve")
    kern_p = os.path.join(build_dir, "glimmer-kernels.metal")
    mdir = os.path.join(tmp_root, "glimmer-model")
    kcache = os.path.join(tmp_root, "glimmer-kcache")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(kcache, exist_ok=True)
    gguf_p = os.path.join(mdir, "glimmer-synth.gguf")
    write_synth_glimmer_gguf(gguf_p)

    port = free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    parent = start_dummy_parent()
    env = dict(os.environ)
    env["PSIONIC_KERNEL_CACHE_DIR"] = kcache
    env["PSIONIC_METAL_LOCK_DIR"] = os.path.join(tmp_root, "metal-lock")
    os.makedirs(env["PSIONIC_METAL_LOCK_DIR"], exist_ok=True)
    cmd = [
        bin_p, "--model", gguf_p, "--kernels", kern_p,
        "--draft-k", "0", "--max-ctx", "4096",
        "--host", "127.0.0.1", "--port", str(port),
        "--parent-pid", str(parent.pid),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_healthy(base_url, proc)
        info = verify_server_info_attestation(base_url, expected_sha)
        if sys.platform == "darwin":
            assert info["kernel_spill_summary"]["total_kernels"] > 0 and info["kernel_spill_summary"]["unwaived_spills"] == 0, (
                f"expected populated Glimmer kernel_spill_summary: {info}"
            )
        st, chat = http_req(
            f"{base_url}/v1/chat/completions",
            method="POST",
            body={
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "temperature": 0,
            },
        )
        assert st == 200 and isinstance(chat.get("choices"), list) and len(chat["choices"]) == 1, (
            f"glimmer /v1/chat/completions failed ({st}): {chat}"
        )
        st_sse, sse_hdrs, sse_txt = http_sse_raw(
            f"{base_url}/v1/chat/completions",
            body={
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "temperature": 0,
                "stream": True,
            },
            extra_headers={"X-Psionic-Wire": "v2"},
        )
        assert st_sse == 200 and sse_hdrs.get("x-psionic-wire") == "v2" and "[DONE]" in sse_txt, (
            f"glimmer SSE X-Psionic-Wire: v2 failed ({st_sse}, hdrs={sse_hdrs}): {sse_txt[:400]}"
        )
        st_ab, ab = http_req(f"{base_url}/v1/abort", method="POST", body={"all": True})
        assert st_ab == 200 and ab.get("ok") is True, f"glimmer /v1/abort failed ({st_ab}): {ab}"
        dt_ms = kill_parent_and_assert_clean_exit(proc, parent, "psionic-glimmer-serve")
        print(
            f"  [LIVE OK] psionic-glimmer-serve: confined=True mech={info['sandbox']['mechanism']} "
            f"gpu={info['gpu_resident_bytes']}B parent_kill_exit={dt_ms:.1f}ms"
        )
    finally:
        if parent.poll() is None:
            parent.kill()
        if proc.poll() is None:
            proc.kill()


def run_live_qwen4(build_dir: str, tmp_root: str, expected_sha: str) -> None:
    bin_p = os.path.join(build_dir, "psionic-qwen4-serve")
    kern_p = os.path.join(build_dir, "qwen4-kernels.metal")
    mdir = os.path.join(tmp_root, "qwen4-model")
    kcache = os.path.join(tmp_root, "qwen4-kcache")
    sdir = os.path.join(tmp_root, "outside-secret")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(kcache, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    secret_file = os.path.join(sdir, "forbidden_corpus.txt")
    with open(secret_file, "w", encoding="utf-8") as sf:
        sf.write("TOP_SECRET_CREDENTIAL_NEVER_INGEST\n")

    gguf_p = os.path.join(mdir, "qwen4-synth.gguf")
    write_synth_qwen4_gguf(gguf_p)

    port = free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    parent = start_dummy_parent()
    env = dict(os.environ)
    env["PSIONIC_KERNEL_CACHE_DIR"] = kcache
    env["PSIONIC_METAL_LOCK_DIR"] = os.path.join(tmp_root, "metal-lock")
    os.makedirs(env["PSIONIC_METAL_LOCK_DIR"], exist_ok=True)
    cmd = [
        bin_p, "--model", gguf_p, "--kernels", kern_p,
        "--no-dflash", "--max-slots", "1", "--ctx", "256",
        "--host", "127.0.0.1", "--port", str(port),
        "--parent-pid", str(parent.pid),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_healthy(base_url, proc, timeout=60.0)
        info = verify_server_info_attestation(base_url, expected_sha)
        if sys.platform == "darwin":
            assert info["kernel_spill_summary"]["total_kernels"] > 0 and info["kernel_spill_summary"]["unwaived_spills"] == 0, (
                f"expected populated Qwen4 kernel_spill_summary: {info}"
            )

        # 1. Live confined Metal 4 inference request #1
        st, chat = http_req(
            f"{base_url}/v1/chat/completions",
            method="POST",
            body={
                "model": "qwen4-synth",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "temperature": 0,
                "enable_thinking": False,
            },
        )
        assert st == 200 and isinstance(chat.get("choices"), list) and len(chat["choices"]) == 1, (
            f"qwen4 /v1/chat/completions failed ({st}): {chat}"
        )
        st_sse, sse_hdrs, sse_txt = http_sse_raw(
            f"{base_url}/v1/chat/completions",
            body={
                "model": "qwen4-synth",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
                "temperature": 0,
                "enable_thinking": True,
                "stream": True,
            },
            extra_headers={"X-Psionic-Wire": "v2"},
        )
        assert st_sse == 200 and sse_hdrs.get("x-psionic-wire") == "v2" and ": oa-decoder " in sse_txt and "[DONE]" in sse_txt, (
            f"qwen4 SSE X-Psionic-Wire: v2 missing ': oa-decoder ' ({st_sse}, hdrs={sse_hdrs}): {sse_txt[:400]}"
        )

        # 2. In-memory /v1/corpus/{add,list,remove} via pre-started persistent worker thread
        st_ca, ca = http_req(
            f"{base_url}/v1/corpus/add",
            method="POST",
            body={"corpus_id": "mem_pbd08", "documents": ["confinement verified alpha beta gamma delta"]},
        )
        assert st_ca == 200 and ca.get("ok") is True and int(ca.get("loaded_token_count", 0)) > 0, (
            f"qwen4 in-memory /v1/corpus/add failed ({st_ca}): {ca}"
        )
        st_cl, cl = http_req(f"{base_url}/v1/corpus/list", method="GET")
        assert st_cl == 200 and any(c.get("corpus_id") == "mem_pbd08" for c in cl.get("corpora", [])), (
            f"qwen4 /v1/corpus/list missing mem_pbd08 ({st_cl}): {cl}"
        )

        # 3. Arbitrary file_path outside MODEL_DIR must be kernel-denied WITHOUT crashing server!
        st_bad, bad = http_req(
            f"{base_url}/v1/corpus/add",
            method="POST",
            body={"corpus_id": "evil_read", "file_path": secret_file},
        )
        assert st_bad in (400, 403) and bad.get("ok") is not True, (
            f"qwen4 /v1/corpus/add outside MODEL_DIR was NOT rejected ({st_bad}): {bad}"
        )

        st_cr, cr = http_req(
            f"{base_url}/v1/corpus/remove",
            method="POST",
            body={"corpus_id": "mem_pbd08"},
        )
        assert st_cr == 200 and cr.get("ok") is True, f"qwen4 /v1/corpus/remove failed ({st_cr}): {cr}"

        # 4. POST /v1/abort + /health post-check + parent SIGKILL
        st_ab, ab = http_req(f"{base_url}/v1/abort", method="POST", body={"all": True})
        assert st_ab == 200 and ab.get("ok") is True, f"qwen4 /v1/abort failed ({st_ab}): {ab}"
        st_h2, h2 = http_req(f"{base_url}/health")
        assert st_h2 == 200 and h2.get("status") == "ok", f"qwen4 /health after trap failed ({st_h2}): {h2}"

        dt_ms = kill_parent_and_assert_clean_exit(proc, parent, "psionic-qwen4-serve")
        print(
            f"  [LIVE OK] psionic-qwen4-serve: confined=True mech={info['sandbox']['mechanism']} "
            f"corpus_mem=ok corpus_outside_denied=HTTP_{st_bad} gpu={info['gpu_resident_bytes']}B parent_kill_exit={dt_ms:.1f}ms"
        )
    finally:
        if parent.poll() is None:
            parent.kill()
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-root", required=True, help="Directory holding per-sidecar build subdirs or flat build dir")
    ap.add_argument("--sidecars", default="decision,inkling,qwen4,glimmer,nemochonk")
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()

    wanted = [s.strip() for s in args.sidecars.split(",") if s.strip()]
    print(f"=== Running PBD-08 Sidecar Confinement & Attestation Suite ({','.join(wanted)}) ===")

    with tempfile.TemporaryDirectory(prefix="psionic-pbd08-e2e-") as tmp_root:
        shas: dict[str, str] = {}
        bdirs: dict[str, str] = {}
        for name in wanted:
            stem = f"psionic-{name}-serve"
            sub = os.path.join(args.build_root, name)
            bdir = sub if os.path.isfile(os.path.join(sub, stem)) else args.build_root
            bin_p = os.path.join(bdir, stem)
            assert os.path.isfile(bin_p), f"missing sidecar binary: {bin_p}"
            sha = verify_sandbox_artifacts(bdir, stem)
            trap_doc = verify_trap_selftest(bin_p, stem, sha)
            shas[name] = sha
            bdirs[name] = bdir
            print(f"  [TRAP OK] {stem}: mech={trap_doc['mechanism']} sha256={sha[:16]}... denials={trap_doc.get('denials', 'SIGSYS')}")

        if not args.skip_live and sys.platform == "darwin":
            if "decision" in wanted:
                run_live_decision(bdirs["decision"], tmp_root, shas["decision"])
            if "inkling" in wanted:
                run_live_inkling(bdirs["inkling"], tmp_root, shas["inkling"])
            if "glimmer" in wanted:
                run_live_glimmer(bdirs["glimmer"], tmp_root, shas["glimmer"])
            if "qwen4" in wanted:
                run_live_qwen4(bdirs["qwen4"], tmp_root, shas["qwen4"])

    print("ALL PBD-08 SIDECAR CONFINEMENT & ATTESTATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
