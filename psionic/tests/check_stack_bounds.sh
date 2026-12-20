#!/usr/bin/env bash
# Firm reason: 5 (a thin wrapper: invokes coax deps --stack/--trust and $COAX_CC -c -fstack-usage to verify #stack_bound contracts across Coax request/PD entrypoints and C/ObjC host shims; all stack policy lives in Coax)
# Usage: psionic/tests/check_stack_bounds.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

coax=${COAX:-$PWD/coax/bin/coax}
if [[ -n "${COAX_CC:-}" ]]; then
    cc="$COAX_CC"
elif [[ "$(uname -s)" == "Linux" ]] && command -v clang >/dev/null 2>&1; then
    cc="clang"
else
    cc="cc"
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/psionic-stack-bounds.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# 1. Emit real decision-session.h so verified-file.c compiles against exact Coax ABI types.
"$coax" c psionic/lib/decision-session.coax --library --pkg coax=coax/lib --release \
    --header "$tmp/decision-session.h" > "$tmp/decision-session.c"

python3 -I - "$coax" "$cc" "$tmp" <<'PY'
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

coax, cc, tmp_str = sys.argv[1], sys.argv[2], sys.argv[3]
root = Path.cwd()
tmp = Path(tmp_str)

env = {
    **os.environ,
    "COAX_JOBS_QUIET": "1",
    "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
    "UBSAN_OPTIONS": "halt_on_error=1",
}


def run_checked(cmd):
    res = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=240)
    if res.returncode != 0:
        sys.stderr.write(f"FAIL command: {' '.join(str(x) for x in cmd)}\n{res.stderr}\n")
        sys.exit(1)
    return res.stdout


# ---- Part 1: coax.stack.v1 (-O0 debug & -O2 --release) across all annotated modules ----
stack_modules = [
    "psionic/lib/device/host-shims-stack.coax",
    "psionic/lib/serve-boundary.coax",
    "psionic/lib/gguf-inspect.coax",
    "psionic/lib/qwen4/safetensors-bridge.coax",
    "psionic/lib/qwen4/coax-grammar.coax",
    "psionic/lib/qwen4/chat-encode.coax",
    "psionic/lib/inkling/json-schema.coax",
    "psionic/lib/whisper/engine.coax",
    "psionic/tests/robotics/stack-bound-panda-control.coax",
    "psionic/tests/robotics/stack-bound-panda-loop-rotor.coax",
    "psionic/tests/robotics/stack-bound-panda-tracking.coax",
    "psionic/tests/robotics/stack-bound-panda-scheduled.coax",
]

print("=== Part 1: coax.stack.v1 (-O0 debug & -O2 release) ===")
for mod in stack_modules:
    rows = {}
    for profile, extra in (("debug", []), ("release", ["--release"])):
        out = run_checked([coax, "deps", mod, "--library", "--pkg", "coax=coax/lib", "--stack", *extra])
        doc = json.loads(out)
        assert doc.get("schema") == "coax.stack.v1", (mod, profile, doc.get("schema"))
        summary = doc["summary"]
        assert summary["root_count"] >= 1, (mod, profile, summary)
        assert summary["bounded_count"] == summary["root_count"], (mod, profile, summary)
        assert summary["recursive_count"] == 0, (mod, profile, summary)
        assert summary["dynamic_frame_count"] == 0, (mod, profile, summary)
        assert summary["foreign_unbounded_count"] == 0, (mod, profile, summary)
        assert summary["violated_bound_count"] == 0, (mod, profile, summary)
        for rt in doc["roots"]:
            assert rt["status"] == "bounded", (mod, profile, rt)
            assert rt["declared_stack_bound"] is not None and rt["declared_stack_bound"] > 0, (mod, profile, rt)
            assert rt["within_bound"] is True, (mod, profile, rt)
            assert rt["max_total_bytes"] <= rt["declared_stack_bound"], (mod, profile, rt)
        rows[profile] = (
            summary["root_count"],
            max(r["max_total_bytes"] for r in doc["roots"]),
            max(r["declared_stack_bound"] for r in doc["roots"]),
        )
    rc, dbg_max, bnd = rows["debug"]
    _, rel_max, _ = rows["release"]
    print(f"  ok  {mod:58s} roots={rc:2d}  debug={dbg_max:6d} B  release={rel_max:6d} B  bound={bnd:6d} B")


# ---- Part 2: #foreign #stack_bound coverage (source + coax.trust.v1 + coax.stack.v1 --proc) ----
print("=== Part 2: #foreign #stack_bound coverage ===")
foreign_modules = [
    "psionic/lib/device/host-shims-stack.coax",
    "psionic/lib/fleet/runtime.coax",
    "psionic/lib/pylon/run.coax",
    "psionic/lib/mesh/hooks.coax",
    "psionic/lib/mesh/checker-main.coax",
    "psionic/lib/mesh/pool-runtime.coax",
    "psionic/lib/whisper/engine.coax",
    "psionic/lib/parakeet/fast.coax",
    "psionic/lib/parakeet/parallel.coax",
    "psionic/lib/parakeet/runtime.coax",
    "psionic/lib/incremental/schedule.coax",
    "psionic/lib/cnn-experiment.coax",
    "psionic/lib/mnist-experiment.coax",
    "psionic/lib/residual-experiment.coax",
    "psionic/lib/residual-mlp-experiment.coax",
]

foreign_re = re.compile(r"^([A-Za-z0-9_]+)\s*::.*#foreign\b(.*)$")
shim_bounds = {}
total_foreign_decls = 0
for mod in foreign_modules:
    text = (root / mod).read_text()
    mod_count = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if stripped.startswith("//") or "#foreign" not in stripped:
            continue
        m = foreign_re.match(stripped)
        assert m is not None, f"unparsed #foreign line at {mod}:{lineno}: {raw}"
        sym, tail = m.group(1), m.group(2)
        sb = re.search(r"#stack_bound\((\d+)\)", tail)
        assert sb is not None, f"missing #stack_bound on #foreign '{sym}' at {mod}:{lineno}"
        bound_val = int(sb.group(1))
        assert bound_val > 0, f"non-positive #stack_bound on '{sym}' at {mod}:{lineno}"
        if mod == "psionic/lib/device/host-shims-stack.coax":
            shim_bounds[sym] = bound_val
        mod_count += 1
        total_foreign_decls += 1
    assert mod_count >= 1, f"expected >= 1 #foreign declaration in {mod}"

# Verify coax.trust.v1 surfaces non-null stack_bound_bytes on reachable #foreigns.
trust_units = [
    ("psionic/lib/incremental/schedule.coax", ["ias_launch", "ias_upload", "ias_read"]),
    ("psionic/lib/parakeet/parallel.coax", ["cxpk_dot"]),
]

# Also build a small consumer unit exercising whisper's cxwh_* and host-shims-stack's #foreigns
whisper_probe = tmp / "whisper_trust_probe.coax"
whisper_probe.write_text(
    f'#load "{(root / "psionic/lib/whisper/engine.coax").as_posix()}";\n'
    "probe_whisper :: (net: WeNet, w: [] f32, work: [] f32, toks: [] int, pos: [] int, slots: [] int, "
    "x: [] f32, win: [] f64, bank: [] f64, cache: [] f32) -> bool #export_c #effects(all) #stack_bound(131072) {\n"
    "  _ := cxwh_mel(x, win, bank, 80, cache, 1);\n"
    "  we_encode(net, w, work);\n"
    "  return we_forward(net, w, work, toks, 1, pos, slots, false, 1);\n"
    "}\n"
)
trust_units.append((str(whisper_probe), [
    "cxwh_linear", "cxwh_attend", "cxwh_mel", "cxwh_step",
    "cxwh_norm", "cxwh_store", "cxwh_slots", "cxwh_qkv", "cxwh_rules",
]))

shim_lines = [f'#load "{(root / "psionic/lib/device/host-shims-stack.coax").as_posix()}";']
shim_lines.append("probe_shims :: () -> int #export_c #effects(all) #stack_bound(131072) {")
shim_lines.append("  vf_attach_fd(0, 0, 0);")
shim_lines.append("  a := int(vf_map_file(0, 0, 0)) + int(vf_keep(0, 0, 0, 0));")
shim_lines.append("  b := int(pc_open(0)) + int(pc_compile_bytes(0, 0, 0, 0, 0)) + int(pc_sync());")
shim_lines.append("  c := int(pm_open(0)) + int(pm_wait(0, 0)) + int(pm_m5_tensorops_selftest(0, 0));")
shim_lines.append("  d := int(pt_open(0)) + int(pt_compile_mlir_pmap_ordered(0, 0, 1, 0, 0, 0, 0));")
shim_lines.append("  return a + b + c + d;")
shim_lines.append("}")
shim_probe = tmp / "shim_trust_probe.coax"
shim_probe.write_text("\n".join(shim_lines) + "\n")
trust_units.append((str(shim_probe), [
    "vf_attach_fd", "vf_map_file", "vf_keep",
    "pc_open", "pc_compile_bytes", "pc_sync",
    "pm_open", "pm_wait", "pm_m5_tensorops_selftest",
    "pt_open", "pt_compile_mlir_pmap_ordered",
]))

for unit_path, expected_syms in trust_units:
    t_out = run_checked([coax, "deps", unit_path, "--library", "--pkg", "coax=coax/lib", "--trust"])
    t_doc = json.loads(t_out)
    assert t_doc.get("schema") == "coax.trust.v1", (unit_path, t_doc.get("schema"))
    by_name = {f["name"]: f for f in t_doc["foreign_assumptions"]}
    for sym in expected_syms:
        assert sym in by_name, f"expected {sym} in foreign_assumptions of {unit_path}"
        sb_bytes = by_name[sym].get("stack_bound_bytes")
        assert isinstance(sb_bytes, int) and sb_bytes > 0, (unit_path, sym, by_name[sym])
    # Also ensure zero reachable #foreigns in these units have null stack_bound_bytes
    for f_entry in t_doc["foreign_assumptions"]:
        assert isinstance(f_entry.get("stack_bound_bytes"), int) and f_entry["stack_bound_bytes"] > 0, (unit_path, f_entry)

# Verify #foreign callers in pylon/run, fleet/runtime, mesh/{hooks,checker-main,pool-runtime},
# parakeet/{fast,parallel}, and incremental/schedule via coax deps --stack --proc.
proc_probes = [
    ("psionic/lib/pylon/run.coax", "py_config"),
    ("psionic/lib/pylon/run.coax", "py_read_file"),
    ("psionic/lib/pylon/run.coax", "py_write_file"),
    ("psionic/lib/fleet/runtime.coax", "fm_config"),
    ("psionic/lib/fleet/runtime.coax", "mh_arg"),
    ("psionic/lib/fleet/runtime.coax", "mh_stop_children"),
    ("psionic/lib/mesh/checker-main.coax", "mch_config"),
    ("psionic/lib/mesh/pool-runtime.coax", "mpr_config"),
    ("psionic/lib/mesh/pool-runtime.coax", "mpr_error"),
    ("psionic/lib/parakeet/fast.coax", "pkf_ff"),
    ("psionic/lib/parakeet/parallel.coax", "pkp_dot"),
    ("psionic/lib/parakeet/runtime.coax", "pkrt_decode"),
    ("psionic/lib/incremental/schedule.coax", "ias_decode_chunk"),
    ("psionic/lib/cnn-experiment.coax", "cn_experiment"),
    ("psionic/lib/mnist-experiment.coax", "mc_experiment"),
    ("psionic/lib/residual-experiment.coax", "rn_experiment"),
    ("psionic/lib/residual-mlp-experiment.coax", "rml_experiment"),
]
for mod, proc in proc_probes:
    p_out = run_checked([coax, "deps", mod, "--library", "--pkg", "coax=coax/lib", "--run-steps", "250000000", "--stack", "--proc", proc])
    p_doc = json.loads(p_out)
    s = p_doc["summary"]
    assert s["root_count"] >= 1 and s["foreign_unbounded_count"] == 0 and s["dynamic_frame_count"] == 0, (mod, proc, s)

print(f"  ok  verified {total_foreign_decls} #foreign #stack_bound declarations across {len(foreign_modules)} modules + coax.trust.v1")


# ---- Part 3: Direct $COAX_CC -c -fstack-usage verification on C/ObjC host shims ----
print("=== Part 3: C/ObjC host shim -fstack-usage vs host-shims-stack.coax ===")
c_units = [
    (
        "verified-file.c",
        "vf_",
        73728,
        [cc, "-std=c11", f"-I{tmp}", f"-I{root / 'psionic/platform'}", "-c", str(root / "psionic/platform/verified-file.c")],
    ),
    (
        "cuda-host.c",
        "pc_",
        20480,
        [cc, "-std=c11", f"-I{root / 'psionic/platform'}", "-c", str(root / "psionic/platform/cuda-host.c")],
    ),
    (
        "tpu-host.c",
        "pt_",
        16384,
        [cc, "-std=c11", f"-I{root / 'psionic/platform'}", "-c", str(root / "psionic/platform/tpu-host.c")],
    ),
]
if platform.system() == "Darwin":
    c_units.append((
        "metal-host.m",
        "pm_",
        8192,
        [cc, "-fobjc-arc", f"-I{root / 'psionic/platform'}", "-c", str(root / "psionic/platform/metal-host.m")],
    ))

for unit_name, prefix, max_self_cap, base_cmd in c_units:
    expected_public = {k: v for k, v in shim_bounds.items() if k.startswith(prefix)}
    assert len(expected_public) > 0, f"no {prefix}* declarations found in host-shims-stack.coax"
    seen_public_o0 = set()
    max_seen = {"-O0": 0, "-O2": 0}
    for opt in ("-O0", "-O2"):
        stem = unit_name.replace(".", "_") + opt.replace("-", "_")
        obj_file = tmp / f"{stem}.o"
        su_file = tmp / f"{stem}.su"
        run_checked([*base_cmd, opt, "-fstack-usage", "-o", str(obj_file)])
        assert su_file.is_file(), f"missing stack-usage output {su_file}"
        for line in su_file.read_text().splitlines():
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            fn = parts[0].split(":")[-1]
            self_b = int(parts[1])
            kind = parts[2]
            assert kind == "static", f"dynamic stack frame ({kind}) in {unit_name} ({opt}): {fn} ({self_b} B)"
            assert self_b <= max_self_cap, (
                f"{unit_name} ({opt}): {fn} self frame {self_b} B exceeds max_self_cap {max_self_cap} B"
            )
            if self_b > max_seen[opt]:
                max_seen[opt] = self_b
            if fn in expected_public:
                if opt == "-O0":
                    seen_public_o0.add(fn)
                assert self_b <= expected_public[fn], (
                    f"{unit_name} ({opt}): {fn} self frame {self_b} B exceeds #stack_bound({expected_public[fn]})"
                )
    missing = sorted(set(expected_public) - seen_public_o0)
    assert not missing, f"{unit_name}: symbols in host-shims-stack.coax missing from -O0 .su: {missing}"
    print(
        f"  ok  {unit_name:18s} public_syms={len(expected_public):2d}  "
        f"max_self(-O0)={max_seen['-O0']:5d} B  max_self(-O2)={max_seen['-O2']:5d} B  cap={max_self_cap:5d} B"
    )


# ---- Part 4: Worker pthread stack configuration in *-serve.c ----
print("=== Part 4: *-serve.c worker pthread stack configuration ===")
for serve_rel, macro_name in (
    ("psionic/platform/qwen4-serve.c", "Q4_SERVE_WORKER_STACK_BYTES"),
    ("psionic/platform/inkling-serve.c", "INK_SERVE_WORKER_STACK_BYTES"),
    ("psionic/platform/transcribe-serve.c", "TR_SERVE_WORKER_STACK_BYTES"),
):
    src = (root / serve_rel).read_text()
    assert macro_name in src, f"missing {macro_name} in {serve_rel}"
    assert "pthread_attr_setstacksize" in src, f"missing pthread_attr_setstacksize in {serve_rel}"
    unbounded_spawns = re.findall(r"pthread_create\s*\([^,]+,\s*NULL\s*,", src)
    assert not unbounded_spawns, f"unbounded pthread_create(..., NULL, ...) in {serve_rel}: {unbounded_spawns}"
    print(f"  ok  {serve_rel:38s} explicit {macro_name} + zero NULL-attr pthread_create")

print("ALL STACK BOUND CHECKS PASSED")
PY
