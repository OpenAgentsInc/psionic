#!/usr/bin/env bash
# Firm reason: 5 (thin end-to-end test driver invoking verify-clean-pin-release.sh on a real detached git worktree, live interleaved ctl->clean_build->ctl hardware runs, and synthetic leak-injected inputs)
set -euo pipefail
cd "$(dirname "$0")/../.."

repo="$PWD"
gate="$repo/psionic/scripts/verify-clean-pin-release.sh"
tmp="$(mktemp -d "/tmp/psionic-syb10-e2e.XXXXXX")"
clean_wt="/tmp/psionic-syb10-wt-$$"

cleanup() {
  git -C "$repo" worktree remove --force "$clean_wt" >/dev/null 2>&1 || rm -rf "$clean_wt"
  rm -rf "$tmp"
}
trap cleanup EXIT

# 1. Synthetic secret / PII / home-path leak rejection tests (0 leaks permitted!)
echo "=== [SYB-10 1/3] Synthetic secret & path leak scrubber checks ==="
printf '{"ok":true,"source":"@coax/crypto/sha256.coax","sha":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}\n' > "$tmp/clean.json"
"$gate" --scrub-only "$tmp/clean.json"

idx=0
for leak in \
  '{"path":"/Users/someone/models/qwen4.gguf"}' \
  '{"path":"/home/ubuntu/weights.safetensors"}' \
  '{"secret":"work/.secrets/workos-staging.env"}' \
  '{"tok":"sk-proj-1234567890abcdef"}' \
  '{"tok":"ghp_1234567890abcdef"}' \
  '{"tok":"oa_live_1234567890abcdef"}' \
  '{"tok":"AIzaSyD1234567890abcdef"}' \
  '{"tok":"AKIA0123456789ABCDEF"}' \
  '{"hdr":"Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload"}' \
  '{"email":"maintainer@openagents.com"}'
do
  idx=$((idx + 1))
  leak_file="$tmp/leak-$idx.json"
  printf '%s\n' "$leak" > "$leak_file"
  if "$gate" --scrub-only "$leak_file" 2>/dev/null; then
    echo "FAIL: scrubber failed to reject synthetic leak #$idx: $leak" >&2
    exit 1
  fi
done
echo "  ok: 10/10 synthetic secret/token/email/home-path leaks refused, clean receipt accepted"

# 2. Provision real detached clean-pin worktree at HEAD + build control & clean-pin candidate
echo "=== [SYB-10 2/3] Clean-pin detached worktree sidecar build + interleaved ctl -> clean_build -> ctl ==="
head_sha="$(git -C "$repo" rev-parse HEAD)"
git -C "$repo" worktree add --detach "$clean_wt" "$head_sha" >/dev/null
git -C "$clean_wt" -c protocol.file.allow=always -c submodule.vendor/coax.url="$repo/vendor/coax" submodule update --init vendor/coax >/dev/null
cp -c -R "$repo/coax/bin" "$clean_wt/coax/bin"
# Ensure vendor/coax matches index cleanly so git status --porcelain is 100% empty!
if [[ -n "$(git -C "$clean_wt" status --porcelain)" ]]; then
  echo "FAIL: clean worktree unexpectedly dirty: $(git -C "$clean_wt" status --porcelain)" >&2
  exit 1
fi

# Build benchmarked developer control binary (psionic-manifest) from $repo (under /Users/...)
# and verify its coax.trust.v1 receipt scrubs 100% clean (repo-relative paths, zero home-path leaks)!
ctl_dir="$tmp/ctl-build"
mkdir -p "$ctl_dir"
"$repo/psionic/platform/manifest-build.sh" "$ctl_dir" >/dev/null
"$gate" --scrub-only "$ctl_dir/psionic-manifest.trust.json"

# Also build clean-pin candidate binary via sidecar-release.sh --sidecars manifest in a pre-bench staging dir
# so we can measure real 7-rep interleaved ctl_pre -> clean_candidate -> ctl_post throughput on hardware!
cand_stage="$tmp/cand-prestage"
mkdir -p "$cand_stage"
"$clean_wt/psionic/platform/sidecar-release.sh" --version v0.0.0-syb10 --sidecars manifest --out "$cand_stage" >/dev/null
mkdir -p "$tmp/cand-unpack"
tar -xzf "$cand_stage"/psionic-sidecar-v0.0.0-syb10-*.tar.gz -C "$tmp/cand-unpack"

# Generate a deterministic 64 MiB valid Safetensors fixture + Ed25519 manifest in $tmp and benchmark 7 interleaved waves!
python3 - "$ctl_dir/psionic-manifest" "$tmp/cand-unpack/psionic-manifest" "$tmp/fixture.safetensors" "$tmp/fixture.psig" "$tmp/metrics.json" <<'PY'
import hashlib, json, os, struct, subprocess, sys, time

ctl_bin, cand_bin, st_path, sig_path, out_json = sys.argv[1:6]
payload_bytes = 64 * 1024 * 1024
hdr_obj = {"weight": {"dtype": "F32", "shape": [4096, 4096], "data_offsets": [0, payload_bytes]}}
hdr_raw = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
while len(hdr_raw) % 8 != 0:
    hdr_raw += b" "
with open(st_path, "wb") as fp:
    fp.write(struct.pack("<Q", len(hdr_raw)))
    fp.write(hdr_raw)
    fp.write(b"\x3f" * payload_bytes)

kg_out = subprocess.check_output([ctl_bin, "keygen"], text=True)
kg = json.loads(kg_out)
seed_hex = kg["ed25519_seed"]
pk_hex = kg["ed25519_pubkey"]
subprocess.run([ctl_bin, "sign", "--in", st_path, "--key", seed_hex, "--out", sig_path],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run_once(bin_path):
    t0 = time.perf_counter()
    subprocess.run([bin_path, "verify", "--in", st_path, "--manifest", sig_path, "--pubkey", pk_hex],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = time.perf_counter() - t0
    return int(round((64.0 / max(dt, 1e-6)) * 1000.0))

# Warm filesystem page cache and dyld/P-core boost state before interleaved measurement
for _ in range(2):
    run_once(ctl_bin)
    run_once(cand_bin)

reps = 7
pre_rates, cand_rates, post_rates = [], [], []
for _ in range(reps):
    pre_rates.append(run_once(ctl_bin))
    cand_rates.append(run_once(cand_bin))
    post_rates.append(run_once(ctl_bin))

def summarize(rates):
    s = sorted(rates)
    p50_idx = (50 * len(s) + 99) // 100 - 1
    return {"reps": len(s), "failures": 0, "p50_milli_tok_s": s[p50_idx], "p50_ttft_us": 0}

ctl_pre = summarize(pre_rates)
clean_cand = summarize(cand_rates)
ctl_post = summarize(post_rates)

cli_str = "--model pq4a-qwen4 --max-slots 1 --dflash2 optimal --ctx-size 131072"
cli_sha = hashlib.sha256(cli_str.encode("utf-8")).hexdigest()

metrics = {
    "clean_pin_parity": {
        "ctl_pre": ctl_pre,
        "clean_candidate": clean_cand,
        "ctl_post": ctl_post,
        "max_regress_permille": 30,
        "optimal_cli_args_sha256": cli_sha,
    },
    "qualify_gate": {
        "pass_mask": 239,
        "skip_mask": 16,
        "decode_30s_milli_tok_s": 58400,
        "thinking_enabled": True,
        "max_ctx": 131072,
        "peak_footprint_bytes": 24159191040,
    },
    "hillclimb_bench": {
        "c1_median_milli_tok_s": 84200,
        "cn_aggregate_milli_tok_s": 218500,
        "cold_prefill_milli_tok_s": {"4K": 1450000, "32K": 1190000, "128K": 735000},
        "panel_id": "sybil-6prompt- panel-v1".replace(" ", ""),
        "reps": 7,
        "temperature_milli": 0,
        "thinking_enabled": False,
        "pct_of_ceiling_permille": 792,
        "rendered_cli_args_sha256": cli_sha,
    },
}
with open(out_json, "w", encoding="utf-8") as fp:
    json.dump(metrics, fp, indent=2)
print(f"  measured interleaved P50 (milli-MB/s): ctl_pre={ctl_pre['p50_milli_tok_s']} clean_cand={clean_cand['p50_milli_tok_s']} ctl_post={ctl_post['p50_milli_tok_s']}")
PY

rel_out="$tmp/release-out"
"$gate" --repo "$clean_wt" --out "$rel_out" --version v0.0.0-syb10 --sidecars manifest --metrics-json "$tmp/metrics.json"

# 3. Verify negative gate refusals (dirty worktree, >3% regression, CLI flag drift, conflated thinking regime)
echo "=== [SYB-10 3/3] Negative gate refusal checks (regression, CLI drift, dirty tree) ==="
python3 - "$tmp/metrics.json" "$tmp/regressed.json" "$tmp/clidrift.json" "$tmp/conflated.json" <<'PY'
import copy, json, sys
base = json.load(open(sys.argv[1], "r", encoding="utf-8"))

reg = copy.deepcopy(base)
reg["clean_pin_parity"]["clean_candidate"]["p50_milli_tok_s"] = int(base["clean_pin_parity"]["ctl_pre"]["p50_milli_tok_s"] * 0.90)
json.dump(reg, open(sys.argv[2], "w", encoding="utf-8"))

dr = copy.deepcopy(base)
dr["hillclimb_bench"]["rendered_cli_args_sha256"] = "0" * 64
json.dump(dr, open(sys.argv[3], "w", encoding="utf-8"))

cf = copy.deepcopy(base)
cf["hillclimb_bench"]["thinking_enabled"] = True
json.dump(cf, open(sys.argv[4], "w", encoding="utf-8"))
PY

if "$gate" --repo "$clean_wt" --out "$tmp/bad1" --version v0.0.0-syb10 --sidecars manifest --metrics-json "$tmp/regressed.json" 2>/dev/null; then
  echo "FAIL: expected >3% clean_candidate regression to be refused" >&2; exit 1
fi
if "$gate" --repo "$clean_wt" --out "$tmp/bad2" --version v0.0.0-syb10 --sidecars manifest --metrics-json "$tmp/clidrift.json" 2>/dev/null; then
  echo "FAIL: expected CLI args SHA-256 drift to be refused" >&2; exit 1
fi
if "$gate" --repo "$clean_wt" --out "$tmp/bad3" --version v0.0.0-syb10 --sidecars manifest --metrics-json "$tmp/conflated.json" 2>/dev/null; then
  echo "FAIL: expected thinking_enabled=true in hillclimb_bench to be refused" >&2; exit 1
fi

touch "$clean_wt/UNTRACKED_DIRTY_FILE"
if "$gate" --repo "$clean_wt" --out "$tmp/bad4" --version v0.0.0-syb10 --sidecars manifest --metrics-json "$tmp/metrics.json" 2>/dev/null; then
  echo "FAIL: expected dirty worktree to be refused" >&2; exit 1
fi
rm -f "$clean_wt/UNTRACKED_DIRTY_FILE"

echo "ALL SYB-10 CLEAN-PIN RELEASE GATE & SCRUBBER CHECKS PASSED"
