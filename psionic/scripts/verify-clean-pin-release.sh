#!/usr/bin/env bash
# Firm reason: 5 (thin release-gate wrapper invoking git, psionic/platform/sidecar-release.sh, and compiled #authority psionic/lib/release-receipt.coax; all provenance, A/B parity, dual-receipt, and secret/path scrubbing decisions live in Coax)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
default_repo="$(cd "$here/../.." && pwd -P)"

mode="release"
repo_dir="$default_repo"
out_dir=""
sidecars="manifest"
version=""
metrics_json=""
scrub_targets=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scrub-only)
      mode="scrub"
      shift
      ;;
    --repo)
      repo_dir="${2:?--repo requires path}"
      shift 2
      ;;
    --out)
      out_dir="${2:?--out requires path}"
      shift 2
      ;;
    --sidecars)
      sidecars="${2:?--sidecars requires csv}"
      shift 2
      ;;
    --version)
      version="${2:?--version requires tag}"
      shift 2
      ;;
    --metrics-json)
      metrics_json="${2:?--metrics-json requires file}"
      shift 2
      ;;
    --scrub-file)
      scrub_targets+=("${2:?--scrub-file requires path}")
      shift 2
      ;;
    *)
      if [[ "$mode" == "scrub" ]]; then
        scrub_targets+=("$1")
        shift
      else
        echo "verify-clean-pin-release.sh: unknown arg: $1" >&2
        exit 2
      fi
      ;;
  esac
done

coax_bin="${COAX:-$repo_dir/coax/bin/coax}"
if [[ ! -x "$coax_bin" && "$mode" == "scrub" ]]; then
  coax_bin="$default_repo/coax/bin/coax"
fi
receipt_coax_src="$repo_dir/psionic/lib/release-receipt.coax"
if [[ ! -f "$receipt_coax_src" ]]; then
  receipt_coax_src="$default_repo/psionic/lib/release-receipt.coax"
fi
cc_bin="${COAX_CC:-cc}"
tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/psionic-syb10-gate.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

"$coax_bin" c "$receipt_coax_src" --library --release \
  --header "$tmp_dir/release_receipt.h" > "$tmp_dir/release_receipt.c"

cat > "$tmp_dir/gate_driver.c" <<'EOF'
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "release_receipt.h"

static char *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *b = (char *)malloc((size_t)n + 1u);
    if (!b) { fclose(f); return NULL; }
    if (n > 0 && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    b[n] = '\0';
    if (out_len) *out_len = (size_t)n;
    return b;
}

static coax_string cstr_view(const char *s) {
    coax_string v = { s, (int64_t)strlen(s) };
    return v;
}

static int scrub_one_file(const char *path, const char *username) {
    size_t n = 0;
    char *buf = read_all(path, &n);
    if (!buf) {
        fprintf(stderr, "[scrub] cannot read %s\n", path);
        return 2;
    }
    coax_string u = { username ? username : "", username ? (int64_t)strlen(username) : 0 };
    size_t chunk_cap = 262144u;
    size_t off = 0;
    do {
        size_t rem = n - off;
        size_t take = rem > chunk_cap ? chunk_cap : rem;
        coax_string s = { buf + off, (int64_t)take };
        coax_t_RrScrubResult r = rr_scrub_text(s, u);
        if (!r.clean) {
            fprintf(stderr, "[scrub] REFUSED %s: reason=%u at byte_offset=%lld\n",
                    path, (unsigned)r.reason, (long long)((int64_t)off + r.offset));
            free(buf);
            return 1;
        }
        if (take == rem) break;
        off += (chunk_cap - 256u); /* 256-byte overlap so boundary-straddling tokens cannot hide */
    } while (off < n);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *sub = argv[1];
    if (strcmp(sub, "scrub") == 0) {
        if (argc < 4) return 2;
        const char *user = argv[2];
        for (int i = 3; i < argc; i++) {
            int rc = scrub_one_file(argv[i], user);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (strcmp(sub, "admit") == 0) {
        /* argv: admit detached(0/1) dirty_cnt git_sha coax_sha comp_sha
                 pre_reps pre_fail pre_p50 pre_ttft
                 cnd_reps cnd_fail cnd_p50 cnd_ttft
                 pst_reps pst_fail pst_p50 pst_ttft
                 max_reg_pm cand_cli_sha opt_cli_sha
                 qg_pass qg_skip qg_dec30 qg_think qg_ctx qg_peak
                 hb_c1 hb_cn hb_p4 hb_p32 hb_p128 hb_plen hb_reps hb_temp hb_think hb_ceil */
        if (argc != 38) {
            fprintf(stderr, "admit: expected 38 args, got %d\n", argc);
            return 2;
        }
        _Bool detached = atoi(argv[2]) != 0;
        int64_t dirty  = strtoll(argv[3], NULL, 10);
        uint8_t ps = rr_admit_provenance(detached, dirty,
                                         cstr_view(argv[4]), cstr_view(argv[5]), cstr_view(argv[6]));
        if (ps != 0) {
            fprintf(stderr, "[clean-pin] provenance refused: status=%u\n", (unsigned)ps);
            return 10 + (int)ps;
        }
        coax_t_RrParityWave pre = { strtoll(argv[7], NULL, 10), strtoll(argv[8], NULL, 10),
                                    strtoll(argv[9], NULL, 10), strtoll(argv[10], NULL, 10) };
        coax_t_RrParityWave cnd = { strtoll(argv[11], NULL, 10), strtoll(argv[12], NULL, 10),
                                    strtoll(argv[13], NULL, 10), strtoll(argv[14], NULL, 10) };
        coax_t_RrParityWave pst = { strtoll(argv[15], NULL, 10), strtoll(argv[16], NULL, 10),
                                    strtoll(argv[17], NULL, 10), strtoll(argv[18], NULL, 10) };
        int64_t max_reg = strtoll(argv[19], NULL, 10);
        uint8_t pv = rr_admit_clean_pin_parity(pre, cnd, pst, max_reg,
                                               cstr_view(argv[20]), cstr_view(argv[21]));
        if (pv != 0) {
            fprintf(stderr, "[clean-pin] parity gate refused: verdict=%u\n", (unsigned)pv);
            return 20 + (int)pv;
        }
        coax_t_RrQualifyGate qg = {
            (uint32_t)strtoul(argv[22], NULL, 10),
            (uint32_t)strtoul(argv[23], NULL, 10),
            strtoll(argv[24], NULL, 10),
            atoi(argv[25]) != 0,
            strtoll(argv[26], NULL, 10),
            strtoll(argv[27], NULL, 10)
        };
        coax_t_RrHillclimbBench hb = {
            strtoll(argv[28], NULL, 10),
            strtoll(argv[29], NULL, 10),
            strtoll(argv[30], NULL, 10),
            strtoll(argv[31], NULL, 10),
            strtoll(argv[32], NULL, 10),
            strtoll(argv[33], NULL, 10),
            strtoll(argv[34], NULL, 10),
            strtoll(argv[35], NULL, 10),
            atoi(argv[36]) != 0,
            strtoll(argv[37], NULL, 10)
        };
        uint8_t rs = rr_admit_dual_receipt(qg, hb, cstr_view(argv[20]));
        if (rs != 0) {
            fprintf(stderr, "[clean-pin] dual receipt schema refused: status=%u\n", (unsigned)rs);
            return 30 + (int)rs;
        }
        return 0;
    }
    return 2;
}
EOF

"$cc_bin" -std=c11 -O2 -w "$tmp_dir/release_receipt.c" "$tmp_dir/gate_driver.c" -lm -o "$tmp_dir/gate_driver"

local_user="${USER:-$(id -un 2>/dev/null || echo "")}"
if [[ ${#local_user} -lt 3 ]]; then local_user=""; fi

if [[ "$mode" == "scrub" ]]; then
  [[ ${#scrub_targets[@]} -gt 0 ]] || { echo "verify-clean-pin-release.sh --scrub-only requires >= 1 file" >&2; exit 2; }
  exec "$tmp_dir/gate_driver" scrub "$local_user" "${scrub_targets[@]}"
fi

[[ -n "$out_dir" ]] || out_dir="$repo_dir/psionic/build-clean-pin-release"
[[ -n "$metrics_json" && -f "$metrics_json" ]] || { echo "verify-clean-pin-release.sh: --metrics-json <file> required" >&2; exit 2; }

# shellcheck source=../platform/coax-notes-gate.sh
source "$default_repo/psionic/platform/coax-notes-gate.sh"

is_detached=1
if git -C "$repo_dir" symbolic-ref -q HEAD >/dev/null 2>&1; then
  is_detached=0
fi
dirty_lines="$(git -C "$repo_dir" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
git_sha="$(git -C "$repo_dir" rev-parse HEAD)"
coax_sha="$(git -C "$repo_dir" rev-parse HEAD:vendor/coax)"
if coax_wt_sha="$(git -C "$repo_dir/vendor/coax" rev-parse HEAD 2>/dev/null)"; then
  if [[ "$coax_wt_sha" != "$coax_sha" ]]; then
    echo "[clean-pin] vendor/coax HEAD ($coax_wt_sha) != pinned gitlink ($coax_sha)" >&2
    exit 15
  fi
fi
comp_sha="$(psionic_sha256_file "$coax_bin")"

readarray_args=()
while IFS= read -r line; do
  readarray_args+=("$line")
done < <(python3 - "$metrics_json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], "r", encoding="utf-8"))
cp = m["clean_pin_parity"]
qg = m["qualify_gate"]
hb = m["hillclimb_bench"]
vals = [
    cp["ctl_pre"]["reps"], cp["ctl_pre"]["failures"], cp["ctl_pre"]["p50_milli_tok_s"], cp["ctl_pre"].get("p50_ttft_us", 0),
    cp["clean_candidate"]["reps"], cp["clean_candidate"]["failures"], cp["clean_candidate"]["p50_milli_tok_s"], cp["clean_candidate"].get("p50_ttft_us", 0),
    cp["ctl_post"]["reps"], cp["ctl_post"]["failures"], cp["ctl_post"]["p50_milli_tok_s"], cp["ctl_post"].get("p50_ttft_us", 0),
    cp.get("max_regress_permille", 30),
    hb["rendered_cli_args_sha256"],
    cp["optimal_cli_args_sha256"],
    qg["pass_mask"], qg["skip_mask"], qg["decode_30s_milli_tok_s"], 1 if qg["thinking_enabled"] else 0, qg["max_ctx"], qg["peak_footprint_bytes"],
    hb["c1_median_milli_tok_s"], hb["cn_aggregate_milli_tok_s"],
    hb["cold_prefill_milli_tok_s"]["4K"], hb["cold_prefill_milli_tok_s"]["32K"], hb["cold_prefill_milli_tok_s"]["128K"],
    len(hb["panel_id"]), hb["reps"], hb["temperature_milli"], 1 if hb["thinking_enabled"] else 0, hb["pct_of_ceiling_permille"],
]
for v in vals:
    print(v)
PY
)

"$tmp_dir/gate_driver" admit \
  "$is_detached" "$dirty_lines" "$git_sha" "$coax_sha" "$comp_sha" \
  "${readarray_args[@]}"

mkdir -p "$out_dir"
rel_args=(--sidecars "$sidecars" --out "$out_dir")
[[ -n "$version" ]] && rel_args+=(--version "$version")
"$repo_dir/psionic/platform/sidecar-release.sh" "${rel_args[@]}"

receipt_path="$out_dir/psionic-release-receipt.json"
python3 - "$metrics_json" "$git_sha" "$coax_sha" "$comp_sha" "$out_dir/SHA256SUMS.txt" "$receipt_path" <<'PY'
import json, sys
m_path, git_sha, coax_sha, comp_sha, sums_path, out_path = sys.argv[1:7]
m = json.load(open(m_path, "r", encoding="utf-8"))
cp = m["clean_pin_parity"]
qg = m["qualify_gate"]
hb = m["hillclimb_bench"]
probe_names = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
probes = {}
for idx, name in enumerate(probe_names):
    bit = 1 << idx
    if int(qg["pass_mask"]) & bit:
        probes[name] = "pass"
    elif int(qg["skip_mask"]) & bit:
        probes[name] = "skipped"
    else:
        probes[name] = "fail"
artifacts = {}
for line in open(sums_path, "r", encoding="utf-8"):
    parts = line.strip().split()
    if len(parts) == 2:
        artifacts[parts[1]] = parts[0]
doc = {
    "schema": "psionic.release-receipt.v1",
    "provenance": {
        "detached_head": True,
        "git_status_clean": True,
        "git_commit": git_sha,
        "coax_submodule_sha": coax_sha,
        "compiler_sha256": comp_sha,
        "artifacts": artifacts,
    },
    "clean_pin_parity": {
        "ctl_pre_p50_tok_s": round(cp["ctl_pre"]["p50_milli_tok_s"] / 1000.0, 3),
        "clean_candidate_p50_tok_s": round(cp["clean_candidate"]["p50_milli_tok_s"] / 1000.0, 3),
        "ctl_post_p50_tok_s": round(cp["ctl_post"]["p50_milli_tok_s"] / 1000.0, 3),
        "reps": cp["clean_candidate"]["reps"],
        "max_regress_pct": round(cp.get("max_regress_permille", 30) / 10.0, 2),
        "optimal_cli_args_sha256": cp["optimal_cli_args_sha256"],
        "verdict": "pass",
    },
    "qualify_gate": {
        "probes": probes,
        "decode_30s_tok_s": round(qg["decode_30s_milli_tok_s"] / 1000.0, 3),
        "thinking_enabled": bool(qg["thinking_enabled"]),
        "max_ctx": qg["max_ctx"],
        "peak_footprint_bytes": qg["peak_footprint_bytes"],
    },
    "hillclimb_bench": {
        "c1_median_tok_s": round(hb["c1_median_milli_tok_s"] / 1000.0, 3),
        "cN_aggregate_tok_s": round(hb["cn_aggregate_milli_tok_s"] / 1000.0, 3),
        "cold_prefill_tok_s": {
            "4K": round(hb["cold_prefill_milli_tok_s"]["4K"] / 1000.0, 3),
            "32K": round(hb["cold_prefill_milli_tok_s"]["32K"] / 1000.0, 3),
            "128K": round(hb["cold_prefill_milli_tok_s"]["128K"] / 1000.0, 3),
        },
        "panel_id": hb["panel_id"],
        "reps": hb["reps"],
        "temperature": round(hb["temperature_milli"] / 1000.0, 3),
        "thinking_enabled": bool(hb["thinking_enabled"]),
        "pct_of_ceiling": round(hb["pct_of_ceiling_permille"] / 10.0, 2),
        "rendered_cli_args_sha256": hb["rendered_cli_args_sha256"],
    },
}
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(doc, fp, indent=2, sort_keys=True)
    fp.write("\n")
PY

files_to_scrub=("$receipt_path" "$out_dir/SHA256SUMS.txt")
for tf in "$out_dir"/*.trust.json; do
  [[ -e "$tf" ]] && files_to_scrub+=("$tf")
done
for ef in ${scrub_targets[@]+"${scrub_targets[@]}"}; do
  files_to_scrub+=("$ef")
done

"$tmp_dir/gate_driver" scrub "$local_user" "${files_to_scrub[@]}"
echo "[SYB-10] Clean-pin release gate PASSED: $receipt_path"
