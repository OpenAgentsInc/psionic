#!/usr/bin/env bash
# Firm reason: 5 (thin shared build-time wrapper around coax --notes --json, --no-check-cache, and coax deps --trust for psionic/platform/*-build.sh; holds no runtime logic)

if [[ "${PSIONIC_COLD_VERIFY:-0}" == "1" || "${PSIONIC_RELEASE_ARCHIVE:-0}" == "1" ]]; then
  export COAX_CHECK_CACHE=0
fi

psionic_coax_is_cold() {
  [[ "${PSIONIC_COLD_VERIFY:-0}" == "1" || "${PSIONIC_RELEASE_ARCHIVE:-0}" == "1" || "${COAX_CHECK_CACHE:-}" == "0" ]]
}

psionic_coax_header() {
  local coax_bin="$1"
  shift
  local extra=()
  if psionic_coax_is_cold; then
    export COAX_CHECK_CACHE=0
    extra+=(--no-check-cache)
  fi
  "$coax_bin" header "$@" ${extra[@]+"${extra[@]}"}
}

psionic_coax_validate_notes() {
  local notes_file="$1"
  local strict_spec="${PSIONIC_STRICT_NOTES:-}"
  local want_summary="${PSIONIC_NOTES_SUMMARY:-0}"
  python3 - "$notes_file" "$strict_spec" "$want_summary" <<'PY'
import collections, json, os, sys

notes_path, strict_spec, want_summary = sys.argv[1:4]
counts = collections.Counter()
errors = []

with open(notes_path, "r", encoding="utf-8") as fp:
    for lineno, raw in enumerate(fp, 1):
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception as exc:
            raise SystemExit(f"{notes_path}:{lineno}: invalid JSONL record ({exc}): {line[:160]}")
        if rec.get("kind") != "note":
            errors.append(rec)
            continue
        code = str(rec.get("code") or "")
        counts[code] += 1

if errors:
    for err in errors:
        sys.stderr.write(
            f"{err.get('file', '<coax>')}:{err.get('line', 0)}:{err.get('col', 0)}: "
            f"error[{err.get('code', 'E0000')}]: {err.get('message', err)}\n"
        )
    raise SystemExit(1)

if strict_spec:
    spec = strict_spec.strip()
    if spec in ("1", "all", "zero"):
        bad = {k: v for k, v in counts.items() if v > 0}
        if bad:
            raise SystemExit(f"{notes_path}: PSIONIC_STRICT_NOTES={spec} forbids notes, got {dict(sorted(bad.items()))}")
    elif spec not in ("0", "off", "false"):
        forbidden = [tok.strip() for tok in spec.split(",") if tok.strip()]
        bad = {k: counts[k] for k in forbidden if counts.get(k, 0) > 0}
        if bad:
            raise SystemExit(f"{notes_path}: PSIONIC_STRICT_NOTES forbids {bad}")

if want_summary == "1":
    total = sum(counts.values())
    target = os.path.basename(notes_path)
    sys.stderr.write(
        f"[coax-notes] {target}: total={total} "
        f"N0201(versioned-for)={counts.get('N0201', 0)} "
        f"N0202(restrict)={counts.get('N0202', 0)} "
        f"N0203(narrow-index)={counts.get('N0203', 0)} "
        f"N0204(metal-extents)={counts.get('N0204', 0)}\n"
    )
PY
}

psionic_coax_dump_failure() {
  local notes_file="$1"
  [[ -s "$notes_file" ]] || return 0
  python3 - "$notes_file" >&2 <<'PY' || cat "$notes_file" >&2
import json, sys
with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as fp:
    for raw in fp:
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            sys.stderr.write(raw)
            continue
        if rec.get("kind") == "note":
            continue
        loc = f"{rec.get('file', '<coax>')}:{rec.get('line', 0)}:{rec.get('col', 0)}"
        code = rec.get("code", "error")
        msg = rec.get("message", line)
        fix = rec.get("fix", "")
        sys.stderr.write(f"{loc}: error[{code}]: {msg}\n")
        if fix:
            sys.stderr.write(f"  fix: {fix}\n")
PY
}

psionic_coax_emit() {
  local notes_file="$1"
  local coax_bin="$2"
  local subcmd="$3"
  shift 3
  mkdir -p "$(dirname "$notes_file")"

  local cold_flags=()
  if psionic_coax_is_cold; then
    export COAX_CHECK_CACHE=0
    cold_flags+=(--no-check-cache)
  fi

  if [[ "$subcmd" == "lib" ]]; then
    local src=""
    local out_obj=""
    local keep_c=0
    local is_release=0
    local opt_flag="-O0"
    local c_args=()
    local stack_args=(--library)
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -o)
          out_obj="$2"
          shift 2
          ;;
        --pkg|--run-steps|--slots|--traversal|--arithmetic)
          c_args+=("$1" "$2")
          stack_args+=("$1" "$2")
          shift 2
          ;;
        --opt)
          c_args+=("$1" "$2")
          opt_flag="-O$2"
          shift 2
          ;;
        --release)
          is_release=1
          opt_flag="-O2"
          c_args+=(--release)
          stack_args+=(--release)
          shift
          ;;
        --keep-c)
          keep_c=1
          shift
          ;;
        --no-check-cache)
          shift
          ;;
        --run-steps=*|--slots=*|--traversal=*|--arithmetic=*)
          c_args+=("$1")
          stack_args+=("$1")
          shift
          ;;
        -*)
          shift
          ;;
        *)
          if [[ -z "$src" ]]; then src="$1"; fi
          shift
          ;;
      esac
    done
    [[ -n "$out_obj" ]] || out_obj="${src%.coax}.o"
    if grep -q '#stack_bound' "$src" 2>/dev/null || "$coax_bin" deps "$src" --library ${c_args[@]+"${c_args[@]}"} 2>/dev/null | grep -q 'stack_bound\|coax-grammar\|chat-encode\|json-schema\|safetensors-bridge\|gguf-inspect\|whisper'; then
      "$coax_bin" deps "$src" ${stack_args[@]+"${stack_args[@]}"} --stack > /dev/null
    else
      "$coax_bin" deps "$src" ${stack_args[@]+"${stack_args[@]}"} --stack > /dev/null
    fi
    local c_path="${out_obj}.c"
    if ! "$coax_bin" c "$src" ${c_args[@]+"${c_args[@]}"} --library --notes --json ${cold_flags[@]+"${cold_flags[@]}"} > "$c_path" 2> "$notes_file"; then
      local rc=$?
      rm -f "$c_path"
      psionic_coax_dump_failure "$notes_file"
      return "$rc"
    fi
    psionic_coax_validate_notes "$notes_file"
    local cc_bin="${COAX_CC:-cc}"
    local dbg_flags=()
    [[ "$is_release" == "1" ]] || dbg_flags+=(-g)
    if ! "$cc_bin" -std=c11 -w "$opt_flag" ${dbg_flags[@]+"${dbg_flags[@]}"} -ffp-contract=off -fno-builtin-sin -fno-builtin-cos -c -o "$out_obj" "$c_path"; then
      [[ "$keep_c" == "1" ]] || rm -f "$c_path"
      return 1
    fi
    [[ "$keep_c" == "1" ]] || rm -f "$c_path"
    return 0
  fi

  if ! "$coax_bin" "$subcmd" "$@" --notes --json ${cold_flags[@]+"${cold_flags[@]}"} 2> "$notes_file"; then
    local rc=$?
    psionic_coax_dump_failure "$notes_file"
    return "$rc"
  fi
  psionic_coax_validate_notes "$notes_file"
}

psionic_coax_trust() {
  local trust_file="$1"
  local coax_bin="$2"
  shift 2
  mkdir -p "$(dirname "$trust_file")"

  local deps_flags=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    deps_flags+=("$1")
    shift
  done
  [[ "${1:-}" == "--" ]] && shift
  local units=("$@")
  [[ ${#units[@]} -gt 0 ]] || { echo "psionic_coax_trust: no Coax units supplied for $trust_file" >&2; return 2; }

  if psionic_coax_is_cold; then
    export COAX_CHECK_CACHE=0
  fi

  local tmp_dir
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/psionic-trust.XXXXXX")"
  local idx=0
  local part_files=()
  local u
  for u in "${units[@]}"; do
    local part="$tmp_dir/part-$idx.json"
    if ! "$coax_bin" deps "$u" ${deps_flags[@]+"${deps_flags[@]}"} --trust > "$part"; then
      rm -rf "$tmp_dir"
      return 1
    fi
    part_files+=("$part")
    idx=$((idx + 1))
  done

  local gate_repo_phys gate_repo_log
  gate_repo_phys="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
  gate_repo_log="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

  if [[ ${#part_files[@]} -eq 1 ]]; then
    python3 - "${part_files[0]}" "$trust_file.tmp.$$" "$gate_repo_phys" "$gate_repo_log" <<'PY'
import json, os, sys
src_path, out_path, repo_phys, repo_log = sys.argv[1:5]
prefixes = []
for p in (os.path.realpath(repo_phys), repo_phys, repo_log):
    p = p.rstrip("/")
    if p and (p + "/") not in prefixes:
        prefixes.append(p + "/")
def rel_paths(x):
    if isinstance(x, str):
        for pref in prefixes:
            if x.startswith(pref):
                return x[len(pref):]
        return x
    if isinstance(x, list):
        return [rel_paths(v) for v in x]
    if isinstance(x, dict):
        return {rel_paths(k): rel_paths(v) for k, v in x.items()}
    return x
doc = rel_paths(json.load(open(src_path, "r", encoding="utf-8")))
assert doc.get("schema") == "coax.trust.v1", f"expected coax.trust.v1, got {doc.get('schema')!r}"
with open(out_path, "w", encoding="utf-8") as out_fp:
    json.dump(doc, out_fp, separators=(",", ":"))
    out_fp.write("\n")
PY
    mv "$trust_file.tmp.$$" "$trust_file"
    rm -rf "$tmp_dir"
    return 0
  fi

  python3 - "$trust_file.tmp.$$" "$gate_repo_phys" "$gate_repo_log" "${part_files[@]}" <<'PY'
import json, os, sys

out_path, repo_phys, repo_log = sys.argv[1:4]
prefixes = []
for p in (os.path.realpath(repo_phys), repo_phys, repo_log):
    p = p.rstrip("/")
    if p and (p + "/") not in prefixes:
        prefixes.append(p + "/")
def rel_paths(x):
    if isinstance(x, str):
        for pref in prefixes:
            if x.startswith(pref):
                return x[len(pref):]
        return x
    if isinstance(x, list):
        return [rel_paths(v) for v in x]
    if isinstance(x, dict):
        return {rel_paths(k): rel_paths(v) for k, v in x.items()}
    return x

docs = [rel_paths(json.load(open(p, "r", encoding="utf-8"))) for p in sys.argv[4:]]
for d in docs:
    assert d.get("schema") == "coax.trust.v1", f"expected coax.trust.v1, got {d.get('schema')!r}"

roots_by_key = {}
sources_by_path = {}
foreign_by_key = {}
unsafe_blocks = []
unsafe_seen = set()
arith_by_unit = {}
eq_by_key = {}

max_reach = 0
sum_reach = 0
sum_auth = 0

for d in docs:
    for r in d.get("roots") or []:
        decl = r.get("declaration") or {}
        rk = (r.get("name", ""), r.get("instance_key", ""), decl.get("unit", ""), decl.get("line", 0), decl.get("col", 0))
        roots_by_key[rk] = r
    for s in d.get("sources") or []:
        sources_by_path[s["path"]] = s
    for fa in d.get("foreign_assumptions") or []:
        decl = fa.get("declaration") or {}
        fk = (fa.get("name", ""), decl.get("unit", ""), decl.get("line", 0), decl.get("col", 0))
        prev = foreign_by_key.get(fk)
        if prev is None or (len(fa.get("witness_path") or []), fa.get("witness_path") or []) < (len(prev.get("witness_path") or []), prev.get("witness_path") or []):
            foreign_by_key[fk] = fa
    for ub in d.get("unsafe_blocks") or []:
        uk = json.dumps(ub, sort_keys=True)
        if uk not in unsafe_seen:
            unsafe_seen.add(uk)
            unsafe_blocks.append(ub)
    for ae in d.get("arithmetic_exemptions") or []:
        u = ae["unit"]
        if u not in arith_by_unit:
            arith_by_unit[u] = {"unit": u, "arithmetic": ae.get("arithmetic", "wrapping"), "procedures": set(ae.get("procedures") or []), "overflow_sites": int(ae.get("overflow_sites", 0))}
        else:
            arith_by_unit[u]["procedures"].update(ae.get("procedures") or [])
            arith_by_unit[u]["overflow_sites"] = max(arith_by_unit[u]["overflow_sites"], int(ae.get("overflow_sites", 0)))
    for eq in d.get("equivalent_mutants") or []:
        ek = (eq.get("unit", ""), int(eq.get("line", 0)), eq.get("procedure", ""), eq.get("reason", ""))
        eq_by_key[ek] = eq
    sm = d.get("summary") or {}
    sum_reach += int(sm.get("reachable_procedures", 0))
    sum_auth += int(sm.get("authority_procedures", 0))
    max_reach = max(max_reach, int(sm.get("reachable_procedures", 0)))

roots = [roots_by_key[k] for k in sorted(roots_by_key)]
sources = [sources_by_path[k] for k in sorted(sources_by_path)]
foreign_list = [foreign_by_key[k] for k in sorted(foreign_by_key)]
arith_list = [
    {
        "unit": u,
        "arithmetic": arith_by_unit[u]["arithmetic"],
        "procedures": sorted(arith_by_unit[u]["procedures"]),
        "overflow_sites": arith_by_unit[u]["overflow_sites"],
    }
    for u in sorted(arith_by_unit)
]
eq_list = [eq_by_key[k] for k in sorted(eq_by_key)]
wrapping = any(s.get("arithmetic") == "wrapping" for s in sources) or bool(arith_list)
syscalls_union = sorted(
    {sc for d in docs for sc in (d.get("allowed_syscalls_union") or [])}
    | {sc for fa in foreign_list for sc in (fa.get("syscalls") or [])}
)

merged = {
    "schema": "coax.trust.v1",
    "compiler": docs[0].get("compiler"),
    "profile": {"arithmetic": "wrapping" if wrapping else "checked"},
    "roots": roots,
    "sources": sources,
    "foreign_assumptions": foreign_list,
    "allowed_syscalls_union": syscalls_union,
    "unsafe_blocks": unsafe_blocks,
    "arithmetic_exemptions": arith_list,
    "equivalent_mutants": eq_list,
    "summary": {
        "root_count": len(roots),
        "reachable_procedures": max(len(roots), sum_reach),
        "authority_procedures": sum_auth,
        "foreign_count": len(foreign_list),
        "unsafe_count": len(unsafe_blocks),
        "wrapping_units": len(arith_list),
        "equivalent_mutant_count": len(eq_list),
    },
}

with open(out_path, "w", encoding="utf-8") as out_fp:
    json.dump(merged, out_fp, separators=(",", ":"))
    out_fp.write("\n")
PY
  mv "$trust_file.tmp.$$" "$trust_file"
  rm -rf "$tmp_dir"
}

# Synthesize deterministic compiler-generated sidecar confinement artifacts
# (<stem>.trust.json, <stem>.sandbox.json, <stem>.seccomp.h, <stem>.sb, plus
# $out_dir/obj/serve-boundary.{c,h}) from psionic/lib/serve-boundary.coax and
# the sidecar's Coax TCB units, binding trust_manifest_sha256 to <stem>.trust.json.
psionic_coax_sandbox() {
  local out_dir="$1"
  local stem="$2"
  local coax_bin="$3"
  shift 3
  mkdir -p "$out_dir/obj"

  local deps_flags=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    deps_flags+=("$1")
    shift
  done
  [[ "${1:-}" == "--" ]] && shift
  local units=("$@")
  local gate_repo_phys
  gate_repo_phys="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
  local boundary_unit="$gate_repo_phys/psionic/lib/serve-boundary.coax"

  local has_boundary=0
  local u
  for u in ${units[@]+"${units[@]}"}; do
    if [[ "$u" -ef "$boundary_unit" || "$u" == */psionic/lib/serve-boundary.coax || "$u" == psionic/lib/serve-boundary.coax ]]; then
      has_boundary=1
      break
    fi
  done
  if [[ "$has_boundary" -eq 0 ]]; then
    units=("$boundary_unit" ${units[@]+"${units[@]}"})
  fi

  local cold_flags=()
  if psionic_coax_is_cold; then
    export COAX_CHECK_CACHE=0
    cold_flags+=(--no-check-cache)
  fi

  # 1. Emit merged, path-scrubbed coax.trust.v1 receipt (<stem>.trust.json) across all units.
  psionic_coax_trust "$out_dir/${stem}.trust.json" "$coax_bin" ${deps_flags[@]+"${deps_flags[@]}"} -- "${units[@]}"

  # 2. Emit #authority serve-boundary.{c,h} + compiler-synthesized <stem>.{sandbox.json,seccomp.h,sb}.
  "$coax_bin" c "$boundary_unit" ${deps_flags[@]+"${deps_flags[@]}"} --release --library \
    --header "$out_dir/obj/serve-boundary.h" \
    -o "$out_dir/obj/serve-boundary.raw.c" \
    ${cold_flags[@]+"${cold_flags[@]}"}
  {
    cat "$out_dir/obj/serve-boundary.raw.c"
    cat <<'SB_STUBS_EOF'
void ps_sb_cap_model_ro(void) {}
void ps_sb_cap_gpu_vm(void) {}
void ps_sb_cap_loopback_http(void) {}
void ps_sb_cap_event_runtime(void) {}
void ps_sb_cap_worker_threads(void) {}
void ps_sb_cap_cache_rw(void) {}
void ps_sb_cap_confinement_init(void) {}
SB_STUBS_EOF
  } > "$out_dir/obj/serve-boundary.c"
  rm -f "$out_dir/obj/serve-boundary.raw.c"

  "$coax_bin" check "$boundary_unit" ${deps_flags[@]+"${deps_flags[@]}"} \
    -o "$stem" --emit-sandbox "$out_dir" \
    ${cold_flags[@]+"${cold_flags[@]}"}

  # 3. Verify zero unannotated #foreign declarations in sibling Coax units and bind
  #    trust_manifest_sha256 in <stem>.{sandbox.json,seccomp.h,sb} to sha256(<stem>.trust.json).
  local trust_sha
  trust_sha="$(psionic_sha256_file "$out_dir/${stem}.trust.json")"
  python3 - "$out_dir/${stem}.trust.json" "$out_dir/${stem}.sandbox.json" "$out_dir/${stem}.seccomp.h" "$out_dir/${stem}.sb" "$trust_sha" <<'PY'
import json, re, sys

trust_path, sb_json_path, seccomp_h_path, sb_path, trust_sha = sys.argv[1:6]
assert len(trust_sha) == 64 and all(c in "0123456789abcdef" for c in trust_sha), f"invalid trust sha256: {trust_sha}"

trust_doc = json.load(open(trust_path, "r", encoding="utf-8"))
sb_doc = json.load(open(sb_json_path, "r", encoding="utf-8"))

for fa in trust_doc.get("foreign_assumptions") or []:
    assert fa.get("syscalls") is not None, f"foreign assumption {fa.get('name')} missing syscalls"
assert (trust_doc.get("allowed_syscalls_union") or []) == (sb_doc.get("allowed_syscalls_union") or []), (
    f"syscall union mismatch between {trust_path} and {sb_json_path}"
)

old_sha = sb_doc["trust_manifest_sha256"]
sb_doc["trust_manifest_sha256"] = trust_sha
with open(sb_json_path, "w", encoding="utf-8") as fp:
    json.dump(sb_doc, fp, separators=(",", ":"))
    fp.write("\n")

h_txt = open(seccomp_h_path, "r", encoding="utf-8").read()
assert old_sha in h_txt, f"expected {old_sha} in {seccomp_h_path}"
h_txt = h_txt.replace(old_sha, trust_sha)
open(seccomp_h_path, "w", encoding="utf-8").write(h_txt)

sb_txt = open(sb_path, "r", encoding="utf-8").read()
assert old_sha in sb_txt, f"expected {old_sha} in {sb_path}"
sb_txt = sb_txt.replace(old_sha, trust_sha)
open(sb_path, "w", encoding="utf-8").write(sb_txt)
PY
}

psionic_copy_trust_receipt() {
  local src="$1"
  shift
  [[ -s "$src" ]] || return 0
  local dst
  for dst in "$@"; do
    cp -f "$src" "$dst"
  done
}

psionic_sha256_file() {
  local target="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target" | awk '{print $1}'
  else
    sha256sum "$target" | awk '{print $1}'
  fi
}

psionic_verify_clean_pin_checkout() {
  local repo_dir="$1"
  local coax_bin="$2"
  if git -C "$repo_dir" symbolic-ref -q HEAD >/dev/null 2>&1; then
    echo "psionic_verify_clean_pin_checkout: release build requires detached HEAD at tagged commit" >&2
    return 1
  fi
  local dirty
  dirty="$(git -C "$repo_dir" status --porcelain 2>/dev/null || echo "ERR")"
  if [[ -n "$dirty" ]]; then
    echo "psionic_verify_clean_pin_checkout: dirty worktree refused for release build" >&2
    return 1
  fi
  local git_sha coax_sha coax_wt_sha comp_sha
  git_sha="$(git -C "$repo_dir" rev-parse HEAD)"
  coax_sha="$(git -C "$repo_dir" rev-parse HEAD:vendor/coax)"
  if coax_wt_sha="$(git -C "$repo_dir/vendor/coax" rev-parse HEAD 2>/dev/null)"; then
    if [[ "$coax_wt_sha" != "$coax_sha" ]]; then
      echo "psionic_verify_clean_pin_checkout: vendor/coax HEAD ($coax_wt_sha) != pinned gitlink ($coax_sha)" >&2
      return 1
    fi
  fi
  comp_sha="$(psionic_sha256_file "$coax_bin")"
  printf '{"detached_head":true,"git_commit":"%s","coax_submodule_sha":"%s","compiler_sha256":"%s"}\n' \
    "$git_sha" "$coax_sha" "$comp_sha"
}
