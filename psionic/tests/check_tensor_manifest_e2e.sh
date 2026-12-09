#!/usr/bin/env bash
# Firm reason: 5 (end-to-end integration test driver invoking native psionic-manifest, psionic-qwen4-serve, and psionic-inkling-serve binaries on real GGUF v3 & Safetensors files)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
build="${1:-$repo/psionic/build}"

PM="$build/psionic-manifest"
QWEN="$build/psionic-qwen4-serve"
INK="$build/psionic-inkling-serve"

[[ -x "$PM" ]]   || "$repo/psionic/platform/manifest-build.sh" "$build"
[[ -x "$QWEN" ]] || "$repo/psionic/platform/qwen4-build.sh" "$build"
[[ -x "$INK" ]]  || "$repo/psionic/platform/inkling-build.sh" "$build"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/psionic-tm-e2e.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

echo "=== 1. Keygen (Ed25519 + ML-DSA-65) ==="
kg="$("$PM" keygen --out-seed "$tmp/signer.seed" --pq-alg ml-dsa-65 --out-pq-sk "$tmp/signer.mldsa65.sk")"
ED_PK="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ed25519_pubkey"])' "$kg")"
PQ_PK="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["pq_pubkey"])' "$kg")"
echo "ed25519_pubkey=$ED_PK"

echo "=== 2. Real 36-tensor GGUF v3: mutate 2 tensors + metadata, sign v1/v2, diff, delta-reconstruct ==="
gunzip -c "$repo/psionic/fixtures/gguf/layouts.gguf.gz" > "$tmp/v1.gguf"
python3 - "$tmp/v1.gguf" "$tmp/v2.gguf" <<'PY'
import struct, sys
with open(sys.argv[1], "rb") as f:
    b = bytearray(f.read())
# Mutate 1 metadata byte (general.architecture="fixture" inside header) AND 2 tensor payload bytes (at data_offset=2176 + 0 and + 1024)
idx = b.find(b"fixture")
assert idx > 24, "expected metadata string"
b[idx] ^= 1
assert len(b) > 3300
b[2176 + 1] ^= 0x5A
b[2176 + 1024] ^= 0xA5
with open(sys.argv[2], "wb") as f:
    f.write(b)
PY

s1="$("$PM" sign --in "$tmp/v1.gguf" --key "$tmp/signer.seed" --out "$tmp/v1.gguf.psig")"
s2="$("$PM" sign --in "$tmp/v2.gguf" --key "$tmp/signer.seed" --pq-alg ml-dsa-65 --pq-key "$tmp/signer.mldsa65.sk" --pq-pubkey "$PQ_PK" --out "$tmp/v2.gguf.psig")"
s2_emb="$("$PM" sign --in "$tmp/v2.gguf" --key "$tmp/signer.seed" --pq-alg ml-dsa-65 --pq-key "$tmp/signer.mldsa65.sk" --pq-pubkey "$PQ_PK" --embed-gguf --out "$tmp/v2-embedded.gguf")"

ROOT_DET="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["manifest_root"])' "$s2")"
ROOT_EMB="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["manifest_root"])' "$s2_emb")"
META_DET="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["metadata_sha256"])' "$s2")"
META_EMB="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["metadata_sha256"])' "$s2_emb")"
[[ "$ROOT_DET" == "$ROOT_EMB" && "$META_DET" == "$META_EMB" ]] || { echo "FAIL: detached vs embedded root/meta mismatch"; exit 1; }
echo "GGUF v2 detached & embedded manifest_root match: $ROOT_DET"

diff_out="$("$PM" diff --old "$tmp/v1.gguf.psig" --new "$tmp/v2.gguf.psig")"
echo "GGUF diff: $diff_out"
python3 - "$diff_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["ok"] and d["unchanged_tensors"] == 34 and d["changed_tensors"] == 2 and d["header_changed"]
assert d["unchanged_bytes"] > d["fetch_bytes"] * 10
PY

ext_out="$("$PM" extract-delta --source "$tmp/v2.gguf" --old "$tmp/v1.gguf.psig" --new "$tmp/v2.gguf.psig" --out "$tmp/v1-to-v2.pdelta")"
echo "GGUF extract-delta: $ext_out"
app_out="$("$PM" apply-delta --local "$tmp/v1.gguf" --local-manifest "$tmp/v1.gguf.psig" --target-manifest "$tmp/v2.gguf.psig" --pubkey "$ED_PK" --pq-alg ml-dsa-65 --pq-pubkey "$PQ_PK" --delta "$tmp/v1-to-v2.pdelta" --out "$tmp/v2-reconstructed.gguf")"
echo "GGUF apply-delta: $app_out"

cmp -s "$tmp/v2.gguf" "$tmp/v2-reconstructed.gguf" || { echo "FAIL: reconstructed GGUF not bit-identical"; exit 1; }
echo "PASS: GGUF v2 reconstructed bit-identically from v1 + 2 changed tensors"

# Verify detached + embedded with hybrid Ed25519 + ML-DSA-65
"$PM" verify --in "$tmp/v2-reconstructed.gguf" --manifest "$tmp/v2.gguf.psig" --pubkey "$ED_PK" --pq-alg ml-dsa-65 --pq-pubkey "$PQ_PK"
"$PM" verify --in "$tmp/v2-embedded.gguf" --pubkey "$ED_PK" --pq-alg ml-dsa-65 --pq-pubkey "$PQ_PK"

# Tamper 1 byte inside tensor type.0 ([2176..2184)) in reconstructed GGUF -> must refuse fail-closed
cp "$tmp/v2-reconstructed.gguf" "$tmp/v2-tampered.gguf"
python3 - "$tmp/v2-tampered.gguf" <<'PY'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(2176 + 2)
    b = f.read(1)
    f.seek(2176 + 2)
    f.write(bytes([b[0] ^ 1]))
PY
if "$PM" verify --in "$tmp/v2-tampered.gguf" --manifest "$tmp/v2.gguf.psig" --pubkey "$ED_PK" 2>"$tmp/tamper.err"; then
  echo "FAIL: tampered GGUF unexpectedly verified"; exit 1
fi
grep -q "tensor_mismatch" "$tmp/tamper.err" || { echo "FAIL: expected tensor_mismatch"; cat "$tmp/tamper.err"; exit 1; }

# Tamper 1 byte in delta -> apply-delta must refuse fail-closed and leave no output
cp "$tmp/v1-to-v2.pdelta" "$tmp/bad.pdelta"
python3 - "$tmp/bad.pdelta" <<'PY'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(-1, 2)
    b = f.read(1)
    f.seek(-1, 2)
    f.write(bytes([b[0] ^ 1]))
PY
if "$PM" apply-delta --local "$tmp/v1.gguf" --local-manifest "$tmp/v1.gguf.psig" --target-manifest "$tmp/v2.gguf.psig" --pubkey "$ED_PK" --delta "$tmp/bad.pdelta" --out "$tmp/v2-bad-out.gguf" 2>"$tmp/baddelta.err"; then
  echo "FAIL: tampered delta unexpectedly succeeded"; exit 1
fi
[[ ! -e "$tmp/v2-bad-out.gguf" ]] || { echo "FAIL: tampered delta created output file"; exit 1; }
echo "PASS: tampered delta refused fail-closed with zero partial output"

echo "=== 3. Multi-tensor Safetensors: mutate 2 tensors + __metadata__, sign, delta-reconstruct, verify ==="
python3 - "$tmp/st_v1.safetensors" "$tmp/st_v2.safetensors" "$tmp/lora.safetensors" <<'PY'
import json, struct, sys

def write_st(path, meta, tensors):
    hdr = {"__metadata__": meta}
    payload = bytearray()
    for name, dtype, shape, data in tensors:
        b = len(payload)
        payload.extend(data)
        e = len(payload)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [b, e]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)

base_tensors = [
    ("blk.0.attn_q.weight", "BF16", [16, 16], bytes((i * 7 + 1) & 0xFF for i in range(512))),
    ("blk.0.attn_k.weight", "BF16", [16, 16], bytes((i * 11 + 2) & 0xFF for i in range(512))),
    ("blk.0.attn_v.weight", "F16",  [16, 16], bytes((i * 13 + 3) & 0xFF for i in range(512))),
    ("blk.0.attn_o.weight", "F32",  [8, 16],  bytes((i * 17 + 4) & 0xFF for i in range(512))),
    ("blk.0.ffn_gate.weight", "F8_E4M3", [32, 16], bytes((i * 19 + 5) & 0xFF for i in range(512))),
    ("blk.0.ffn_up.weight",   "I8",      [32, 16], bytes((i * 23 + 6) & 0xFF for i in range(512))),
    ("blk.0.ffn_down.weight", "U8",      [32, 16], bytes((i * 29 + 7) & 0xFF for i in range(512))),
    ("blk.0.norm.weight",     "F32",     [16],     bytes((i * 31 + 8) & 0xFF for i in range(64))),
    ("blk.1.attn_q.weight",   "BF16",    [16, 16], bytes((i * 37 + 9) & 0xFF for i in range(512))),
    ("blk.1.norm.weight",     "F32",     [16],     bytes((i * 41 + 10) & 0xFF for i in range(64))),
]
write_st(sys.argv[1], {"format": "pt", "step": "1000"}, base_tensors)

v2_tensors = list(base_tensors)
v2_tensors[2] = ("blk.0.attn_v.weight", "F16", [16, 16], bytes((b ^ 0x3C) for b in base_tensors[2][3]))
v2_tensors[8] = ("blk.1.attn_q.weight", "BF16", [16, 16], bytes((b ^ 0xC3) for b in base_tensors[8][3]))
write_st(sys.argv[2], {"format": "pt", "step": "1001", "nightly": "2026-12-09"}, v2_tensors)

lora_tensors = [
    ("blk.0.attn_q.lora_a", "BF16", [16, 4], bytes((i * 3 + 1) & 0xFF for i in range(128))),
    ("blk.0.attn_q.lora_b", "BF16", [4, 16], bytes((i * 5 + 2) & 0xFF for i in range(128))),
]
write_st(sys.argv[3], {"adapter": "lora-nightly"}, lora_tensors)
PY

"$PM" sign --in "$tmp/st_v1.safetensors" --key "$tmp/signer.seed" --out "$tmp/st_v1.safetensors.psig"
"$PM" sign --in "$tmp/st_v2.safetensors" --key "$tmp/signer.seed" --out "$tmp/st_v2.safetensors.psig"
"$PM" sign --in "$tmp/lora.safetensors"  --key "$tmp/signer.seed" --pq-alg ml-dsa-65 --pq-key "$tmp/signer.mldsa65.sk" --pq-pubkey "$PQ_PK" --out "$tmp/lora.safetensors.psig"

st_diff="$("$PM" diff --old "$tmp/st_v1.safetensors.psig" --new "$tmp/st_v2.safetensors.psig")"
echo "Safetensors diff: $st_diff"
python3 - "$st_diff" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["ok"] and d["unchanged_tensors"] == 8 and d["changed_tensors"] == 2 and d["header_changed"]
assert d["unchanged_bytes"] == 3200 and d["fetch_bytes"] == 1024
PY

"$PM" extract-delta --source "$tmp/st_v2.safetensors" --old "$tmp/st_v1.safetensors.psig" --new "$tmp/st_v2.safetensors.psig" --out "$tmp/st.pdelta"
"$PM" apply-delta --local "$tmp/st_v1.safetensors" --local-manifest "$tmp/st_v1.safetensors.psig" --target-manifest "$tmp/st_v2.safetensors.psig" --pubkey "$ED_PK" --delta "$tmp/st.pdelta" --out "$tmp/st_v2_reconstructed.safetensors"
cmp -s "$tmp/st_v2.safetensors" "$tmp/st_v2_reconstructed.safetensors" || { echo "FAIL: reconstructed Safetensors not bit-identical"; exit 1; }
"$PM" verify --in "$tmp/st_v2_reconstructed.safetensors" --manifest "$tmp/st_v2.safetensors.psig" --pubkey "$ED_PK"

cp "$tmp/st_v2_reconstructed.safetensors" "$tmp/st_v2_tampered.safetensors"
python3 - "$tmp/st_v2_tampered.safetensors" <<'PY'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(-5, 2)
    b = f.read(1)
    f.seek(-5, 2)
    f.write(bytes([b[0] ^ 1]))
PY
if "$PM" verify --in "$tmp/st_v2_tampered.safetensors" --manifest "$tmp/st_v2.safetensors.psig" --pubkey "$ED_PK" 2>"$tmp/st_tamper.err"; then
  echo "FAIL: tampered Safetensors unexpectedly verified"; exit 1
fi
grep -q "tensor_mismatch" "$tmp/st_tamper.err" || { echo "FAIL: expected tensor_mismatch on Safetensors"; exit 1; }
echo "PASS: Safetensors delta reconstruction bit-identical & 1-byte tamper refused"

echo "=== 4. Live load-time --verify-signer enforcement in psionic-qwen4-serve & psionic-inkling-serve ==="
# 4a. Valid detached GGUF + valid signed LoRA passes --verify-signer in psionic-qwen4-serve (reaches session open AFTER verification)
timeout 30 "$QWEN" --model "$tmp/v2-reconstructed.gguf" --manifest "$tmp/v2.gguf.psig" --lora "$tmp/lora.safetensors" --verify-signer "$ED_PK" --verify-pq-signer "ml-dsa-65:$PQ_PK" >"$tmp/q4_ok.out" 2>"$tmp/q4_ok.err" || true
grep -q "verified signed manifest (detached-psig, 36 tensors, root=$ROOT_DET)" "$tmp/q4_ok.err" || { echo "FAIL: qwen4-serve did not verify valid model"; cat "$tmp/q4_ok.err"; exit 1; }
grep -q "verified signed LoRA manifest (detached-psig, 2 tensors" "$tmp/q4_ok.err" || { echo "FAIL: qwen4-serve did not verify valid LoRA"; cat "$tmp/q4_ok.err"; exit 1; }

# 4b. Valid embedded GGUF passes --verify-signer in psionic-qwen4-serve with zero .psig file
timeout 30 "$QWEN" --model "$tmp/v2-embedded.gguf" --verify-signer "$ED_PK" --verify-pq-signer "ml-dsa-65:$PQ_PK" >"$tmp/q4_emb.out" 2>"$tmp/q4_emb.err" || true
grep -q "verified signed manifest (embedded-gguf, 36 tensors, root=$ROOT_EMB)" "$tmp/q4_emb.err" || { echo "FAIL: qwen4-serve did not verify embedded GGUF"; cat "$tmp/q4_emb.err"; exit 1; }

# 4c. 1-byte tampered GGUF is REFUSED fail-closed BEFORE qwen4_session_open
if timeout 30 "$QWEN" --model "$tmp/v2-tampered.gguf" --manifest "$tmp/v2.gguf.psig" --verify-signer "$ED_PK" >"$tmp/q4_bad.out" 2>"$tmp/q4_bad.err"; then
  echo "FAIL: qwen4-serve accepted tampered GGUF"; exit 1
fi
grep -q "REFUSED model.*--verify-signer fail-closed.*tensor_mismatch" "$tmp/q4_bad.err" || { echo "FAIL: qwen4-serve missing fail-closed refusal"; cat "$tmp/q4_bad.err"; exit 1; }
if grep -q "failed to open session" "$tmp/q4_bad.err"; then
  echo "FAIL: qwen4-serve reached session open despite tamper!"; exit 1
fi

# 4d. 1-byte tampered LoRA is REFUSED fail-closed BEFORE qwen4_session_open
cp "$tmp/lora.safetensors" "$tmp/lora-bad.safetensors"
python3 - "$tmp/lora-bad.safetensors" <<'PY'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(-1, 2)
    b = f.read(1)
    f.seek(-1, 2)
    f.write(bytes([b[0] ^ 1]))
PY
if timeout 30 "$QWEN" --model "$tmp/v2-reconstructed.gguf" --manifest "$tmp/v2.gguf.psig" --lora "$tmp/lora-bad.safetensors" --lora-manifest "$tmp/lora.safetensors.psig" --verify-signer "$ED_PK" >"$tmp/q4_lorabad.out" 2>"$tmp/q4_lorabad.err"; then
  echo "FAIL: qwen4-serve accepted tampered LoRA"; exit 1
fi
grep -q "REFUSED --lora.*--verify-signer fail-closed.*tensor_mismatch" "$tmp/q4_lorabad.err" || { echo "FAIL: qwen4-serve missing LoRA refusal"; cat "$tmp/q4_lorabad.err"; exit 1; }

# 4e. psionic-inkling-serve valid embedded GGUF passes --verify-signer, and 1-byte tampered copy is REFUSED BEFORE ink_open_lora
timeout 30 "$INK" --model "$tmp/v2-embedded.gguf" --kernels "$build/inkling-kernels.metal" --verify-signer "$ED_PK" >"$tmp/ink_ok.out" 2>"$tmp/ink_ok.err" || true
grep -q "verified signed manifest (embedded-gguf, 36 tensors, root=$ROOT_EMB)" "$tmp/ink_ok.err" || { echo "FAIL: inkling-serve did not verify valid embedded GGUF"; cat "$tmp/ink_ok.err"; exit 1; }

if timeout 30 "$INK" --model "$tmp/v2-tampered.gguf" --manifest "$tmp/v2.gguf.psig" --kernels "$build/inkling-kernels.metal" --verify-signer "$ED_PK" >"$tmp/ink_bad.out" 2>"$tmp/ink_bad.err"; then
  echo "FAIL: inkling-serve accepted tampered GGUF"; exit 1
fi
grep -q "REFUSED model.*--verify-signer fail-closed.*tensor_mismatch" "$tmp/ink_bad.err" || { echo "FAIL: inkling-serve missing fail-closed refusal"; cat "$tmp/ink_bad.err"; exit 1; }
if grep -q "ink_open failed" "$tmp/ink_bad.err"; then
  echo "FAIL: inkling-serve reached ink_open despite tamper!"; exit 1
fi

echo "ALL E2E CHECKS PASSED!"
