#!/usr/bin/env python3
# Firm reason: 5 (deterministic integration & live-pilot test suite for oa-repo2task.py, oa-data-factory.py, and qwen4-tpu-train ATIF JSONL ingestion)
"""End-to-end verification for #1183 P1 Data Factory (Streams A-D + live :18093 pilot + qwen4-tpu-train)."""
from __future__ import annotations

import http.server, json, os, re, socketserver, subprocess, sys, tempfile, threading, urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
R2T_PY = REPO_ROOT / "psionic/tools/oa-repo2task.py"
DF_PY = REPO_ROOT / "psionic/tools/oa-data-factory.py"
COAX_BIN = REPO_ROOT / "coax/bin/coax"
PILOT_JSONL = Path("/tmp/oa_pilot_traces_v1.jsonl")


def run_py(script: Path, args: list[str], expect_rc: int = 0) -> dict[str, Any]:
    proc = subprocess.run([sys.executable, str(script), *args], cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != expect_rc:
        raise AssertionError(f"{script.name} rc={proc.returncode} (want {expect_rc})\nstdout={proc.stdout}\nstderr={proc.stderr}")
    raw = (proc.stdout if expect_rc == 0 else proc.stderr).strip().splitlines()
    return json.loads(raw[-1]) if raw else {}


def parse_first_patch_edit(patch_text: str) -> tuple[str, str, str]:
    path, old_lines, new_lines, in_hunk = "", [], [], False
    for ln in patch_text.splitlines():
        if ln.startswith(("diff --git ", "--- a/")) and in_hunk:
            break
        if ln.startswith("+++ b/") and not in_hunk:
            path = ln[6:].strip()
        elif ln.startswith("@@"):
            if in_hunk and (old_lines or new_lines):
                break
            in_hunk = True
        elif in_hunk and ln.startswith(("-", "+", " ")):
            if not ln.startswith("+"): old_lines.append(ln[1:])
            if not ln.startswith("-"): new_lines.append(ln[1:])
    return path, "\n".join(old_lines), "\n".join(new_lines)


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start_mock_openai_servers() -> tuple[_ThreadedHTTPServer, str, _ThreadedHTTPServer, str, dict[str, int]]:
    counters = {"priv_seen": 0, "teacher_calls": 0}
    GOLD_DEFAULTS = {"calc.py": ("return a - b", "return a + b"), "spec/clamp_checked.coax": ("if x <= lo {", "if x < lo {")}

    class AgentHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            sid = self.headers.get("X-OpenCode-Session-Id", "")
            msgs = body.get("messages") or []
            user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            if "<privileged_hint>" in user_txt:
                counters["priv_seen"] += 1
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]

            if "TRIGGER_DSML_LEAK" in user_txt:
                msg = {"role": "assistant", "content": "bad <｜DSML｜function_calls> leak", "reasoning_content": "plan"}
            elif "TRIGGER_UNRECOVERED_FAULT" in user_txt:
                tc = [{"id": f"c_{len(tool_msgs)}", "type": "function",
                       "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old_string": "nope", "new_string": "x"})}}]
                msg = {"role": "assistant", "content": None, "reasoning_content": "looping", "tool_calls": tc}
            elif "NEEDS_TEACHER_PATCH" in user_txt and "<privileged_hint>" not in user_txt:
                msg = {"role": "assistant", "content": "Cannot solve without hint.", "reasoning_content": "miss"}
            elif sid.endswith("_b1") and "<privileged_hint>" not in user_txt:
                msg = {"role": "assistant", "content": "Leaving unpatched on branch 1.", "reasoning_content": "alt branch"}
            else:
                target, (old_s, new_s) = ("spec/clamp_checked.coax", GOLD_DEFAULTS["spec/clamp_checked.coax"]) if "spec/clamp_checked.coax" in user_txt else ("calc.py", GOLD_DEFAULTS["calc.py"])
                if "Verified gold patch:" in user_txt:
                    t_p, o_p, n_p = parse_first_patch_edit(user_txt.split("Verified gold patch:", 1)[1].split("</privileged_hint>")[0])
                    if t_p and o_p:
                        target, old_s, new_s = t_p, o_p, n_p
                m_cmd = re.search(r"Verification command:\s*`([^`]+)`", user_txt)
                vcmd = m_cmd.group(1) if m_cmd else "python3 tests/test_calc.py"
                last_obs = str(tool_msgs[-1].get("content") or "") if tool_msgs else ""
                if not tool_msgs:
                    tc = [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": target, "old_string": old_s, "new_string": new_s})}}]
                    msg = {"role": "assistant", "content": None, "reasoning_content": "apply fix", "tool_calls": tc}
                elif "simulated stale line context" in last_obs:
                    tc = [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": target})}}]
                    msg = {"role": "assistant", "content": None, "reasoning_content": "read file after stale error", "tool_calls": tc}
                elif not last_obs.startswith("OK: updated") and "exit_code=0" not in last_obs:
                    tc = [{"id": "c3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": target, "old_string": old_s, "new_string": new_s})}}]
                    msg = {"role": "assistant", "content": None, "reasoning_content": "apply disambiguated edit", "tool_calls": tc}
                elif "exit_code=0" not in last_obs:
                    tc = [{"id": "c4", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": vcmd})}}]
                    msg = {"role": "assistant", "content": None, "reasoning_content": "run verification command", "tool_calls": tc}
                else:
                    msg = {"role": "assistant", "content": "All verification checks passed cleanly.", "reasoning_content": "verified exit_code=0"}

            out = json.dumps({"id": "mock-1", "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}]}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    class TeacherHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            counters["teacher_calls"] += 1
            patch = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a: int, b: int) -> int:\n-    return a - b\n+    return a + b\n"
            out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": patch}}]}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    srv_a, srv_t = _ThreadedHTTPServer(("127.0.0.1", 0), AgentHandler), _ThreadedHTTPServer(("127.0.0.1", 0), TeacherHandler)
    threading.Thread(target=srv_a.serve_forever, daemon=True).start()
    threading.Thread(target=srv_t.serve_forever, daemon=True).start()
    return srv_a, f"http://127.0.0.1:{srv_a.server_address[1]}/v1", srv_t, f"http://127.0.0.1:{srv_t.server_address[1]}/v1", counters


def make_fixture_git_repo(repo_dir: Path) -> None:
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    (repo_dir / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo_dir / "tests/test_calc.py").write_text("from pathlib import Path; import sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom calc import add\nassert add(3, 4) == 7\n", encoding="utf-8")
    genv = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@oa", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@oa"}
    for cmd in (["git", "init", "-q"], ["git", "add", "."], ["git", "commit", "-q", "-m", "initial buggy commit"]):
        subprocess.run(cmd, cwd=str(repo_dir), check=True, env=genv)
    (repo_dir / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (repo_dir / "tests/test_calc.py").write_text("from pathlib import Path; import sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom calc import add\nassert add(3, 4) == 7 and add(-2, 5) == 3\n", encoding="utf-8")
    for cmd in (["git", "add", "."], ["git", "commit", "-q", "-m", "fix(calc): add instead of subtract in calc.add"]):
        subprocess.run(cmd, cwd=str(repo_dir), check=True, env=genv)


def test_suite1_repo2task_and_decontamination(tmp: Path) -> None:
    print("[1/4] Verifying oa-repo2task.py on OpenAgentsInc/psionic + 3-tier ExposureLedger decontamination...")
    out_clean = tmp / "psionic_tasks.jsonl"
    res = run_py(R2T_PY, ["--repo", str(REPO_ROOT), "--license-allow", "apache-2.0,mit", "--max-tasks", "4", "--coax-formal-count", "3", "--out", str(out_clean)])
    assert res["git_tasks"] >= 2 and res["coax_formal_tasks"] == 3, res
    rows = [json.loads(ln) for ln in out_clean.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fg = next(r for r in rows if r["stream"] == "repo2task")
    assert all(k in fg for k in ("task_id", "repo_slug", "parent_sha", "fix_sha", "problem_prompt", "privileged_gold_patch", "target_files", "test_cmd"))
    run_py(R2T_PY, ["--repo", str(REPO_ROOT), "--license-allow", "mit", "--max-tasks", "1", "--out", str(tmp / "lic_fail.jsonl")], expect_rc=2)
    assert run_py(R2T_PY, ["--repo", str(REPO_ROOT), "--max-tasks", "2", "--protect-repo", "https://github.com/OpenAgentsInc/psionic.git", "--out", str(tmp / "d1.jsonl")])["stats"]["dropped_repo"] >= 1
    assert run_py(R2T_PY, ["--repo", str(REPO_ROOT), "--max-tasks", "2", "--protect-commit", fg["fix_sha"][:10].upper(), "--out", str(tmp / "d2.jsonl")])["stats"]["dropped_commit"] >= 1
    words_15 = " ".join(re.findall(r"[A-Za-z0-9_]+", fg["problem_prompt"])[:15])
    assert run_py(R2T_PY, ["--repo", str(REPO_ROOT), "--max-tasks", "2", "--protect-ngram", words_15, "--out", str(tmp / "d3.jsonl")])["stats"]["dropped_ngram"] >= 1


def test_suite2_mock_streams_and_stripping(tmp: Path) -> tuple[Path, Path]:
    print("[2/4] Verifying oa-data-factory.py Streams A/B/C/D, <privileged_hint> stripping, fault recovery, & teacher patch fallback...")
    srv_a, ep_a, srv_t, ep_t, counters = start_mock_openai_servers()
    try:
        mini_repo, tasks_p = tmp / "mini_repo", tmp / "mini_tasks.jsonl"
        make_fixture_git_repo(mini_repo)
        run_py(R2T_PY, ["--repo", str(mini_repo), "--repo-slug", "openagentsinc/mini-calc", "--max-tasks", "2", "--coax-formal-count", "1", "--coax-bin", str(COAX_BIN), "--out", str(tasks_p)])
        base_tasks = [json.loads(ln) for ln in tasks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

        out_bd = tmp / "traces_bd.jsonl"
        rec_bd = run_py(DF_PY, ["--tasks-jsonl", str(tasks_p), "--endpoint", ep_a, "--mode", "privileged-self-distill", "--out", str(out_bd)])
        assert counters["priv_seen"] >= 2 and rec_bd["verified_pass_count"] == len(base_tasks) and rec_bd["dropped_leaked_or_dead"] == 0, rec_bd
        raw_bd = out_bd.read_text(encoding="utf-8")
        assert "<privileged_hint" not in raw_bd and "</privileged_hint" not in raw_bd and "PRIVILEGED_ORACLE_HEADER" not in raw_bd

        t_calc = dict(base_tasks[0])
        fc_tasks_p = tmp / "fc_tasks.jsonl"
        fc_tasks_p.write_text("".join(json.dumps(x) + "\n" for x in (
            t_calc,
            {**t_calc, "task_id": "fault-loop", "problem_prompt": t_calc["problem_prompt"] + "\nTRIGGER_UNRECOVERED_FAULT"},
            {**t_calc, "task_id": "dsml-leak", "problem_prompt": t_calc["problem_prompt"] + "\nTRIGGER_DSML_LEAK"},
        )), encoding="utf-8")
        rec_c = run_py(DF_PY, ["--tasks-jsonl", str(fc_tasks_p), "--endpoint", ep_a, "--mode", "fault-recovery", "--inject-fault-prob", "1.0", "--out", str(tmp / "traces_c.jsonl")])
        assert rec_c["verified_pass_count"] == 1 and rec_c["dropped_fault_unrecovered"] == 1 and rec_c["dropped_leaked_or_dead"] == 1, rec_c

        gspo_p = tmp / "traces_gspo.jsonl"
        rec_g = run_py(DF_PY, ["--tasks-jsonl", str(tasks_p), "--endpoint", ep_a, "--mode", "standard", "--rollouts-per-task", "2", "--keep-failed-for-gspo", "--out", str(gspo_p)])
        assert rec_g["emitted_atif_calls"] >= 4, rec_g

        miss_p = tmp / "miss_task.jsonl"
        miss_p.write_text(json.dumps({**t_calc, "task_id": "miss-0k", "problem_prompt": t_calc["problem_prompt"] + "\nNEEDS_TEACHER_PATCH"}) + "\n", encoding="utf-8")
        rec_t = run_py(DF_PY, ["--tasks-jsonl", str(miss_p), "--endpoint", ep_a, "--teacher-patch-endpoint", ep_t, "--mode", "standard", "--out", str(tmp / "traces_teacher.jsonl")])
        assert rec_t["teacher_patches_harvested"] == 1 and rec_t["verified_pass_count"] == 1 and counters["teacher_calls"] == 1, rec_t
        return out_bd, gspo_p
    finally:
        srv_a.shutdown()
        srv_t.shutdown()


def maybe_run_suite3_live_qwen4_pilot(tmp: Path) -> Path | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:18093/health", timeout=2.0) as resp:
            hdoc = json.loads(resp.read().decode("utf-8"))
            if resp.status != 200 or hdoc.get("status") != "ok":
                return None
            live_model = str(hdoc.get("model") or "qwen4-35b-a3b")
    except Exception:
        print("[3/4] :18093 not active; skipping optional live Qwen4-35B-A3B pilot.")
        return None

    print(f"[3/4] Live Psionic endpoint detected (:18093, model={live_model}) — running 5 live Qwen4-35B-A3B rollouts -> {PILOT_JSONL}!")
    mini_repo, r2t_live = tmp / "live_mini_repo", tmp / "live_r2t.jsonl"
    make_fixture_git_repo(mini_repo)
    run_py(R2T_PY, ["--repo", str(mini_repo), "--repo-slug", "openagentsinc/pilot-calc", "--max-tasks", "1", "--coax-formal-count", "3", "--coax-bin", str(COAX_BIN), "--out", str(r2t_live)])
    tasks = [json.loads(ln) for ln in r2t_live.read_text(encoding="utf-8").splitlines() if ln.strip()]
    p_priv, p_fault, out_1, out_2 = tmp / "live_priv.jsonl", tmp / "live_fault.jsonl", tmp / "live_p1.jsonl", tmp / "live_p2.jsonl"
    p_priv.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    p_fault.write_text(json.dumps({**tasks[0], "task_id": "pilot-fault-recovery-calc"}) + "\n", encoding="utf-8")

    r1 = run_py(DF_PY, ["--tasks-jsonl", str(p_priv), "--endpoint", "http://127.0.0.1:18093/v1", "--model", live_model,
                        "--mode", "privileged-self-distill", "--reasoning-effort", "high", "--max-turns", "6", "--max-tokens", "640", "--out", str(out_1)])
    r2 = run_py(DF_PY, ["--tasks-jsonl", str(p_fault), "--endpoint", "http://127.0.0.1:18093/v1", "--model", live_model,
                        "--mode", "fault-recovery", "--reasoning-effort", "high", "--max-turns", "7", "--max-tokens", "640", "--out", str(out_2)])

    recs1 = [json.loads(ln) for ln in out_1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs2 = [json.loads(ln) for ln in out_2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    off = max((r["call_id"] for r in recs1), default=0)
    id_map = {r["call_id"]: r["call_id"] + off for r in recs2}
    for r in recs2:
        r.update({"call_id": id_map[r["call_id"]], "parent_call_id": id_map.get(r["parent_call_id"], 0) if r["parent_call_id"] else 0, "session_id": r["session_id"] + 10})
    merged = recs1 + recs2
    PILOT_JSONL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")
    raw_pilot = PILOT_JSONL.read_text(encoding="utf-8")
    total_passed = r1["verified_pass_count"] + r2["verified_pass_count"]
    assert total_passed >= 4 and len(merged) >= 8 and "<privileged_hint" not in raw_pilot and "<｜DSML｜" not in raw_pilot, (r1, r2)
    print(f"  [Live Pilot] {total_passed}/5 verified_pass rollouts ({len(merged)} ATIF calls) saved to {PILOT_JSONL}")
    return PILOT_JSONL


def test_suite4_qwen4_tpu_train_ingestion(tmp: Path, sft_jsonl: Path, gspo_jsonl: Path, live_jsonl: Path | None) -> None:
    print("[4/4] Compiling qwen4-tpu-train.cc + tpu_mock_pjrt.c and verifying SFT/GSPO descent & 100% leak/contamination rejection...")
    bld = tmp / "tpu_bld"
    bld.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(COAX_BIN), "lib", str(REPO_ROOT / "psionic/platform/qwen4-train-coax.coax"), "--pkg", f"coax={REPO_ROOT / 'coax/lib'}", "--release", "-o", str(bld / "q4_coax.o")], check=True)
    hdr = subprocess.check_output([str(COAX_BIN), "header", str(REPO_ROOT / "psionic/platform/qwen4-train-coax.coax"), "--pkg", f"coax={REPO_ROOT / 'coax/lib'}"])
    (bld / "qwen4-train-coax.h").write_bytes(hdr)
    (bld / "tpu-coax.h").write_bytes(hdr)

    harness_cc = bld / "train_gate_driver.cc"
    harness_cc.write_text(
        f'#define main q4_unit_unused_main\n#include "{REPO_ROOT / "psionic/tests/qwen4_tpu_train_test.cc"}"\n#undef main\n'
        'int main(int argc, char **argv) {\n  std::string mdir = std::string(argv[1]);\n  PtQwen4Config cfg = make_synthetic_qwen4_cfg(true, 256);\n'
        '  struct stat st; if (stat((mdir + "/model.safetensors.index.json").c_str(), &st) != 0) write_synthetic_qwen4_checkpoint(mdir, cfg);\n'
        '  Qwen4TrainCliConfig cli; bool help = false;\n  if (!qwen4_tpu_train_parse_cli(argc - 1, argv + 1, cli, help)) return 2;\n'
        '  cli.model_dir = mdir; cli.model_cfg = cfg; cli.has_custom_model_cfg = true; cli.seq_cap = 4096; cli.skip_admit = true;\n'
        '  cli.protected_commits.push_back("badcafe999"); cli.protected_ngrams.push_back("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu");\n'
        '  Qwen4TrainSummary s; PtStatus rc = qwen4_tpu_train_run(cli, s);\n'
        '  printf("{\\"rc\\":%d,\\"admitted\\":%lld,\\"rejected\\":%lld,\\"contam\\":%lld,\\"hbm_leak\\":%lld,\\"losses\\":[", (int)rc, (long long)s.admitted_trajs, (long long)s.rejected_trajs, (long long)s.contaminated_dropped, (long long)s.hbm_leak_bytes);\n'
        '  for (size_t i = 0; i < s.step_losses.size(); i++) printf("%s%.8f", i ? "," : "", s.step_losses[i]);\n  printf("]}\\n"); return 0;\n}\n',
        encoding="utf-8",
    )
    inc = [f"-I{REPO_ROOT / 'psionic/platform'}", f"-I{bld}"]
    subprocess.run(["/usr/bin/clang", "-std=c11", "-O2", "-dynamiclib", *inc, str(REPO_ROOT / "psionic/tests/tpu_mock_pjrt.c"), "-o", str(bld / "libmock_pjrt.dylib")], check=True)
    for csrc, obj in (("tpu-host.c", "tpu-host.o"), ("tpu-qwen4-loader.c", "tpu-qwen4-loader.o")):
        subprocess.run(["/usr/bin/clang", "-std=c11", "-O2", *inc, "-c", str(REPO_ROOT / "psionic/platform" / csrc), "-o", str(bld / obj)], check=True)
    bin_p = bld / "train_gate_driver"
    subprocess.run(["/usr/bin/clang++", "-std=c++14", "-O2", *inc, str(harness_cc), str(bld / "tpu-host.o"), str(bld / "tpu-qwen4-loader.o"), str(bld / "q4_coax.o"), "-ldl", "-lm", "-lpthread", "-o", str(bin_p)], check=True)

    env = {**os.environ, "OA_LIBTPU_PATH": str(bld / "libmock_pjrt.dylib")}
    mdir = str(tmp / "q4_synth_v256")
    run_drv = lambda extra: json.loads(subprocess.check_output([str(bin_p), mdir, *extra], env=env, text=True).strip().splitlines()[-1])

    for label, shard in [("SFT-Mock", sft_jsonl), *([("SFT-LivePilot", live_jsonl)] if live_jsonl else [])]:
        r_sft = run_drv(["--mode", "sft", "--traces-jsonl", str(shard), "--steps", "6", "--lr", "0.015"])
        assert r_sft["rc"] == 0 and r_sft["admitted"] >= 2 and r_sft["rejected"] == 0 and r_sft["contam"] == 0 and r_sft["hbm_leak"] == 0, (label, r_sft)
        assert all(r_sft["losses"][i] < r_sft["losses"][i - 1] for i in range(1, len(r_sft["losses"]))), (label, r_sft)
        print(f"  [{label}] admitted={r_sft['admitted']} rejected=0 contam=0 loss: {r_sft['losses'][0]:.5f} -> {r_sft['losses'][-1]:.5f}")

    r_gspo = run_drv(["--mode", "gspo", "--traces-jsonl", str(gspo_jsonl), "--steps", "6", "--lr", "0.0004", "--max-staleness-tau", "16"])
    assert r_gspo["rc"] == 0 and r_gspo["admitted"] >= 2 and r_gspo["rejected"] == 0 and r_gspo["contam"] == 0, r_gspo
    assert all(r_gspo["losses"][i] < r_gspo["losses"][i - 1] for i in range(1, len(r_gspo["losses"]))), r_gspo
    print(f"  [GSPO] admitted={r_gspo['admitted']} rejected=0 loss: {r_gspo['losses'][0]:.5f} -> {r_gspo['losses'][-1]:.5f}")

    bad_shard = tmp / "bad_leaked_and_contaminated.jsonl"
    bad_rows = [
        {"call_id": 1, "session_id": 1, "repo": "Laude-Institute/Terminal-Bench", "commit": "1234567890", "prompt_text": "clean", "assistant_text": "<think>ok</think>x", "prompt_token_ids": [2, 3], "completion_token_ids": [4, 5]},
        {"call_id": 2, "session_id": 2, "repo": "openagentsinc/psionic", "commit": "badcafe999111", "prompt_text": "clean", "assistant_text": "<think>ok</think>x", "prompt_token_ids": [2, 3], "completion_token_ids": [4, 5]},
        {"call_id": 3, "session_id": 3, "repo": "openagentsinc/psionic", "commit": "1234567890", "prompt_text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu", "assistant_text": "<think>ok</think>x", "prompt_token_ids": [2, 3], "completion_token_ids": [4, 5]},
        {"call_id": 4, "session_id": 4, "repo": "openagentsinc/psionic", "commit": "1234567890", "prompt_text": "clean", "assistant_text": "<think>unclosed", "prompt_token_ids": [2, 3], "completion_token_ids": [4, 5]},
        {"call_id": 5, "session_id": 5, "repo": "openagentsinc/psionic", "commit": "1234567890", "prompt_text": "clean", "assistant_text": "<think>ok</think><｜DSML｜invoke>", "prompt_token_ids": [2, 3], "completion_token_ids": [4, 5]},
    ]
    bad_shard.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bad_rows), encoding="utf-8")
    r_bad = run_drv(["--mode", "sft", "--traces-jsonl", str(bad_shard), "--steps", "2"])
    assert r_bad["rc"] != 0 and r_bad["admitted"] == 0 and r_bad["contam"] == 3 and r_bad["rejected"] == 2, r_bad
    print(f"  [RejectGate] contam_dropped={r_bad['contam']}/3 leaked_rejected={r_bad['rejected']}/2 admitted=0 (100% blocked)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="oa-df-test-") as td:
        tmp = Path(td)
        test_suite1_repo2task_and_decontamination(tmp)
        sft_shard, gspo_shard = test_suite2_mock_streams_and_stripping(tmp)
        live_shard = maybe_run_suite3_live_qwen4_pilot(tmp)
        test_suite4_qwen4_tpu_train_ingestion(tmp, sft_shard, gspo_shard, live_shard)
    print("PASS: oa_data_factory_test.py (all 4 suites green)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
