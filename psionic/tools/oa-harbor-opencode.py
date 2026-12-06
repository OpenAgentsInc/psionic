#!/usr/bin/env python3
# Firm reason: 5 (orchestrates external Harbor CLI and OpenCode SDK containers against OpenAI-compatible Psionic model servers for Terminal-Bench 2.0 evaluation and ATIF trace collection)
"""Harbor + OpenCode CLI orchestrator & Quarantine-compatible receipt builder (#1181, #1185)."""
from __future__ import annotations

import argparse, datetime as dt, json, math, os, shutil, subprocess, tempfile, urllib.parse, uuid
from pathlib import Path
from typing import Any

ENDPOINT_PRESETS: dict[str, tuple[str, str]] = {
    "qwen4": ("http://127.0.0.1:8093/v1", "Qwen4-35B-A3B"),
    "ergo-tpu": ("http://127.0.0.1:18091/v1", "Amazon-FMR-Ergo-1.1T"),
    "deepseek-tpu": ("http://127.0.0.1:18092/v1", "DeepSeek-V4.1-Flash-1017"),
}
DEFAULT_HARBOR_PATHS = ("/Users/christopherdavid/.local/bin/harbor", "harbor")
DEFAULT_OPENCODE_PATHS = ("/Users/christopherdavid/.opencode/bin/opencode", "opencode")
CATEGORY_BUCKETS = ("cli", "git", "build", "debug", "python", "rust", "systems", "other")

INFRA_UNSCORABLE_EXCEPTIONS = frozenset({
    "EnvironmentStartTimeoutError", "SandboxBuildFailedError", "AgentSetupTimeoutError", "HealthcheckError",
    "SandboxLikelyOutOfMemoryError", "MemoryLimitExceededError", "SSHAccessError", "GKEExecStreamClosedError",
    "GKEPodNotFoundError", "RuntimeRequestError", "AddTestsDirError", "DownloadVerifierDirError", "ApiError",
    "ApiRateLimitError", "ApiInternalServerError", "ApiOverloadedError", "ApiConnectionClosedError",
    "ApiResponseStalledError", "UnknownApiError", "NetworkConnectionError", "ApiConnectionError", "ApiUsageLimitError",
    "RateLimitError", "InternalServerError", "ServiceUnavailableError", "APIConnectionError", "APIError", "Timeout",
    "VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError", "VerifierOutputParseError",
    "AgentAuthenticationError", "ModelNotFoundError", "ApiProviderResourceNotFoundError", "CancelledError", "RegradeError",
})


def find_bin(explicit: str | None, candidates: tuple[str, ...]) -> str | None:
    if explicit: return shutil.which(explicit) or (explicit if Path(explicit).is_file() else None)
    for cand in candidates:
        if "/" in cand and Path(cand).is_file() and os.access(cand, os.X_OK): return cand
        if found := shutil.which(cand): return found
    return None


def resolve_urls(endpoint: str, container_host: str) -> tuple[str, str, str | None]:
    preset = ENDPOINT_PRESETS.get(endpoint)
    host_url = (preset[0] if preset else endpoint).rstrip("/")
    parsed = urllib.parse.urlparse(host_url)
    if container_host != "preserve" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        netloc = f"{container_host}:{parsed.port}" if parsed.port else container_host
        return host_url, urllib.parse.urlunparse(parsed._replace(netloc=netloc)), container_host
    return host_url, host_url, parsed.hostname


def build_opencode_config(container_base_url: str, model_id: str, reasoning_effort: str, session_id: str, capture_jsonl: str | None = None) -> dict[str, Any]:
    clean_model = model_id.split("/", 1)[-1]
    headers = {"X-OpenCode-Session-Id": session_id, "X-Psionic-Job-Session": session_id, "X-Psionic-Reasoning-Effort": reasoning_effort}
    if capture_jsonl:
        headers.update({"X-Psionic-Capture-Session": session_id, "X-Psionic-Capture-Target": Path(capture_jsonl).name})
    eff = {"reasoningEffort": reasoning_effort, "reasoning_effort": reasoning_effort}
    base_eff = {"reasoningEffort": "auto", "reasoning_effort": "auto"} if reasoning_effort != "off" else dict(eff)
    prov = {"npm": "@ai-sdk/openai-compatible", "name": "Psionic OpenAI Server",
            "options": {"baseURL": container_base_url, "apiKey": "{env:OPENAI_API_KEY}", "headers": headers},
            "models": {clean_model: {"name": clean_model, "tool_call": True, "reasoning": True,
                                     "limit": {"context": 65536, "output": 16384}, "options": base_eff, "variants": {reasoning_effort: dict(eff)}}}}
    return {"$schema": "https://opencode.ai/config.json", "model": f"psionic/{clean_model}", "lsp": False, "autoupdate": False, "share": "disabled", "provider": {"psionic": prov}}


def build_harbor_cmd(
    harbor_bin: str, *, dataset: str, task_path: str | None, harness: str, model_id: str,
    container_base_url: str, allow_host: str | None, opencode_cfg: dict[str, Any], reasoning_effort: str,
    jobs: int, task_filters: list[str], limit: int | None, jobs_dir: str, job_name: str,
    agent_timeout_multiplier: float | None = None, dry_run_print_config: bool = False,
) -> list[str]:
    clean_model = model_id.split("/", 1)[-1]
    selector = f"psionic/{clean_model}" if harness == "opencode" else clean_model
    cmd = [harbor_bin, "run", "-y", "-a", harness, "-m", selector, "--base-url", container_base_url,
           "--api-format", "openai_chat_completions", "-n", str(jobs), "-o", jobs_dir, "--job-name", job_name,
           *(["-p", task_path] if task_path else ["-d", dataset])]
    if allow_host: cmd.extend(["--allow-agent-host", allow_host])
    if reasoning_effort: cmd.extend(["--effort", reasoning_effort])
    if agent_timeout_multiplier is not None: cmd.extend(["--agent-timeout-multiplier", str(agent_timeout_multiplier)])
    if harness == "opencode":
        overlay = {k: opencode_cfg[k] for k in ("provider", "lsp", "autoupdate", "share") if k in opencode_cfg}
        cmd.extend(["--ak", f"opencode_config={json.dumps(overlay, separators=(',', ':'))}"])
    for tf in task_filters:
        cmd.extend(x for p in tf.split(",") if p.strip() for x in ("-i", p.strip()))
    if limit is not None and limit > 0: cmd.extend(["-l", str(limit)])
    if dry_run_print_config: cmd.append("--print-config")
    return cmd


def _iso_epoch_ms(raw: Any) -> int | None:
    if not raw: return None
    try: return int(dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError: return None

def _iso_seconds(span: dict[str, Any] | None) -> float:
    if not isinstance(span, dict): return 0.0
    t0, t1 = _iso_epoch_ms(span.get("started_at")), _iso_epoch_ms(span.get("finished_at"))
    return max(0.0, (t1 - t0) / 1000.0) if (t0 is not None and t1 is not None) else 0.0


def _infer_category(task_name: str) -> int:
    low = task_name.lower()
    return next((i for i, tag in enumerate(CATEGORY_BUCKETS[:-1]) if tag in low), len(CATEGORY_BUCKETS) - 1)


def _resolve_capture_path(capture_jsonl: str | None) -> Path | None:
    if not capture_jsonl:
        return None
    p = Path(capture_jsonl)
    return (p / "traces.jsonl") if p.is_dir() else (p if p.is_file() else None)


def _load_capture_turns(capture_jsonl: str | None, cutoff_ms_by_sid: dict[str, int] | None = None) -> tuple[dict[str, int], dict[str, dict[str, int]], int]:
    by_session, stats_by_sid, raw_by_sid, total = {}, {}, {}, 0
    cap_file = _resolve_capture_path(capture_jsonl)
    if cap_file and cap_file.is_file():
        for line in cap_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                total += 1
                sid = str(rec.get("session_id") or rec.get("x_opencode_session_id") or "")
                cut = (cutoff_ms_by_sid or {}).get(sid)
                ts_ms = rec.get("timestamp_ms")
                if rec.get("aborted") is True or (cut is not None and isinstance(ts_ms, (int, float)) and ts_ms > cut + 500):
                    continue
                if sid: raw_by_sid.setdefault(sid, []).append(rec)
    for sid, recs in raw_by_sid.items():
        has_non_off = any(r.get("reasoning_effort") not in (None, "off") for r in recs)
        has_tools_prompt = any(int(r.get("prompt_tokens") or 0) >= 4096 for r in recs)
        agent_recs = [
            r for r in recs
            if not (r.get("schema") == "psionic.training_trace.v1" and (
                (has_non_off and r.get("reasoning_effort") == "off") or
                (not has_non_off and has_tools_prompt and int(r.get("prompt_tokens") or 0) < 3072)
            ))
        ]
        by_session[sid] = len(agent_recs)
        stats_by_sid[sid] = {
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in agent_recs),
            "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in agent_recs),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in agent_recs),
            "think_tokens": sum(int(r.get("think_tokens") or 0) for r in agent_recs),
        }
    return by_session, stats_by_sid, total


def parse_harbor_job(
    job_dir: Path, *, session_id: str, capture_jsonl: str | None = None,
    strict_atif_parity: bool = False, baseline_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trials_by_name: dict[str, dict[str, Any]] = {}
    if (job_dir / "result.json").is_file():
        doc = json.loads((job_dir / "result.json").read_text(encoding="utf-8"))
        for tr in doc.get("trial_results") or []:
            if isinstance(tr, dict) and tr.get("trial_name"):
                trials_by_name[str(tr["trial_name"])] = tr
    for sub in sorted(job_dir.glob("*/result.json")):
        tr = json.loads(sub.read_text(encoding="utf-8"))
        if isinstance(tr, dict) and tr.get("trial_name"):
            trials_by_name.setdefault(str(tr["trial_name"]), tr)

    cutoffs: dict[str, int] = {}
    for trial_name, tr in trials_by_name.items():
        tp = job_dir / trial_name / "agent" / "trajectory.json"
        ae = tr.get("agent_execution") if isinstance(tr.get("agent_execution"), dict) else {}
        if tp.is_file() and (fms := _iso_epoch_ms(ae.get("finished_at"))) is not None:
            tsid = str(json.loads(tp.read_text(encoding="utf-8")).get("session_id") or session_id)
            cutoffs[tsid] = fms
    cap_by_sid, cap_stats_by_sid, cap_total = _load_capture_turns(capture_jsonl, cutoffs)
    base_map = {t["task_name"]: t for t in (baseline_receipt or {}).get("tasks", []) if "task_name" in t}
    tasks_out: list[dict[str, Any]] = []
    passed = failed = unscorable = atif_found = atif_mismatches = 0
    durations: list[float] = []

    for trial_name in sorted(trials_by_name):
        tr = trials_by_name[trial_name]
        task_name = str(tr.get("task_name") or trial_name)
        excs = [str(tr["exception_info"]["exception_type"])] if isinstance(tr.get("exception_info"), dict) and tr["exception_info"].get("exception_type") else []
        for sr in tr.get("step_results") or []:
            if isinstance(sr, dict) and isinstance(sr.get("exception_info"), dict) and sr["exception_info"].get("exception_type"):
                excs.append(str(sr["exception_info"]["exception_type"]))

        v_res = tr.get("verifier_result")
        rewards = v_res.get("rewards") if isinstance(v_res, dict) else None
        infra_exc = next((e for e in excs if e in INFRA_UNSCORABLE_EXCEPTIONS), None)
        traj_path = job_dir / trial_name / "agent" / "trajectory.json"
        atif_steps, trial_sid = 0, session_id
        if traj_path.is_file():
            atif_found += 1
            traj = json.loads(traj_path.read_text(encoding="utf-8"))
            trial_sid = str(traj.get("session_id") or session_id)
            atif_steps = sum(1 for st in (traj.get("steps") or []) if isinstance(st, dict) and st.get("source") == "agent")
        cap_turns = cap_by_sid.get(trial_sid, 0)
        atif_mismatch = bool(capture_jsonl and atif_steps > 0 and cap_turns != atif_steps)
        atif_mismatches += int(atif_mismatch)

        unscorable_reason, reward_val = "", None
        if infra_exc:
            status, unscorable_reason = "unscorable", f"infra:{infra_exc}"
        elif tr.get("reward_valid") is False or not isinstance(rewards, dict) or not rewards:
            status, unscorable_reason = "unscorable", (f"missing_reward:{excs[0]}" if excs else "missing_reward")
        elif strict_atif_parity and atif_mismatch:
            status, unscorable_reason = "unscorable", "atif_capture_mismatch"
        else:
            reward_val = float(rewards.get("reward", next(iter(rewards.values()))))
            status = "passed" if reward_val >= 1.0 else "failed"

        dur = _iso_seconds({"started_at": tr.get("started_at"), "finished_at": tr.get("finished_at")})
        agent_sec, ver_sec = _iso_seconds(tr.get("agent_execution")), _iso_seconds(tr.get("verifier"))
        dur = dur if dur > 0.0 else (agent_sec + ver_sec)
        durations.append(dur)
        ar = tr.get("agent_result") if isinstance(tr.get("agent_result"), dict) else {}
        cs = cap_stats_by_sid.get(trial_sid, {})
        in_tok = cs.get("prompt_tokens") or ar.get("n_input_tokens") or 0
        ca_tok = cs.get("cached_tokens") or ar.get("n_cache_tokens") or 0
        out_tok = cs.get("completion_tokens") or ar.get("n_output_tokens") or 0
        passed += int(status == "passed")
        failed += int(status == "failed")
        unscorable += int(status == "unscorable")
        tasks_out.append({
            "task_name": task_name, "trial_name": trial_name, "session_id": trial_sid, "category": _infer_category(task_name), "status": status,
            "reward": reward_val, "cand_pass": status == "passed", "unscorable": status == "unscorable",
            "unscorable_reason": unscorable_reason, "duration_sec": round(dur, 4), "agent_exec_sec": round(agent_sec, 4),
            "verifier_sec": round(ver_sec, 4), "atif_agent_steps": atif_steps, "captured_turns": cap_turns,
            "input_tokens": in_tok, "cached_tokens": ca_tok, "output_tokens": out_tok, "think_tokens": cs.get("think_tokens", 0),
        })

    scorable, total, sd = passed + failed, passed + failed + unscorable, sorted(durations)
    qg_pairs = [{"task_name": t["task_name"], "category": t["category"], "base_pass": bool(base_map.get(t["task_name"], {}).get("cand_pass")),
                 "cand_pass": t["cand_pass"], "unscorable": t["unscorable"] or bool(base_map.get(t["task_name"], {}).get("unscorable"))} for t in tasks_out]
    return {
        "schema": "openagents.harbor-opencode-receipt.v1", "job_dir": str(job_dir), "session_id": session_id,
        "total_trials": total, "scorable_trials": scorable, "passed": passed, "failed": failed, "unscorable": unscorable,
        "pass_rate": round(passed / scorable, 6) if scorable > 0 else 0.0, "unscorable_rate": round(unscorable / total, 6) if total > 0 else 0.0,
        "timing_sec": {"total_wall_sec": round(sum(sd), 4), "mean_task_sec": round(sum(sd) / len(sd), 4) if sd else 0.0,
                       "median_task_sec": round(sd[len(sd) // 2], 4) if sd else 0.0, "p95_task_sec": round(sd[min(len(sd) - 1, int(math.ceil(0.95 * len(sd))) - 1)], 4) if sd else 0.0},
        "capture_pairing": {"capture_jsonl": capture_jsonl, "captured_records_total": cap_total, "atif_trajectories_found": atif_found, "atif_parity_mismatches": atif_mismatches},
        "tasks": tasks_out, "quarantine_gate_pairs": qg_pairs,
    }


def run_check_env(harbor_arg: str | None, opencode_arg: str | None) -> int:
    bins = (find_bin(harbor_arg, DEFAULT_HARBOR_PATHS), find_bin(opencode_arg, DEFAULT_OPENCODE_PATHS), find_bin(None, ("docker",)))
    checks: dict[str, Any] = {}
    for name, path, args in (("harbor", bins[0], ["--version"]), ("opencode", bins[1], ["--version"]), ("docker_cli", bins[2], ["--version"]), ("docker_daemon", bins[2], ["info", "--format", "{{.ServerVersion}}"])):
        if not path:
            checks[name] = {"ok": False, "path": None, "output": "missing"}
        else:
            proc = subprocess.run([path, *args], capture_output=True, text=True, timeout=15)
            out = (proc.stdout or proc.stderr).strip().splitlines()
            checks[name] = {"ok": proc.returncode == 0, "path": path, "output": out[0] if out else ""}
    all_ok = all(v["ok"] for v in checks.values())
    print(json.dumps({"mode": "check-env", "ok": all_ok, "checks": checks}, indent=2))
    return 0 if all_ok else 1


def run_self_test(harbor_arg: str | None) -> int:
    for preset, (expected_url, default_model) in ENDPOINT_PRESETS.items():
        h_url, c_url, allow = resolve_urls(preset, "host.docker.internal")
        assert h_url == expected_url and "host.docker.internal" in c_url and allow == "host.docker.internal"
        cfg = build_opencode_config(c_url, default_model, "high", "oa-sess-test", "/tmp/cap.jsonl")
        prov = cfg["provider"]["psionic"]
        assert prov["npm"] == "@ai-sdk/openai-compatible" and prov["options"]["headers"]["X-OpenCode-Session-Id"] == "oa-sess-test"
        assert "high" in prov["models"][default_model]["variants"]

    with tempfile.TemporaryDirectory(prefix="oa-harbor-selftest-") as tmp:
        root, job_dir, cap_path = Path(tmp), Path(tmp) / "job-01", Path(tmp) / "capture.jsonl"
        cap_path.write_text(
            '{"session_id":"sid-pass","timestamp_ms":1796457605000}\n'
            '{"session_id":"sid-pass","timestamp_ms":1796457611000}\n'
            '{"session_id":"sid-pass","timestamp_ms":1796457620000}\n', encoding="utf-8")
        trials = [
            {"trial_name": "git-bisect__01", "task_name": "git-bisect", "reward_valid": True,
             "started_at": "2026-12-05T08:00:00Z", "finished_at": "2026-12-05T08:00:25Z",
             "agent_execution": {"started_at": "2026-12-05T08:00:00Z", "finished_at": "2026-12-05T08:00:12Z"},
             "verifier_result": {"rewards": {"reward": 1.0}}, "agent_result": {"n_input_tokens": 2048, "n_cache_tokens": 1920}},
            {"trial_name": "python-fix__01", "task_name": "python-fix", "reward_valid": True,
             "started_at": "2026-12-05T08:00:00Z", "finished_at": "2026-12-05T08:00:20Z", "verifier_result": {"rewards": {"reward": 0.0}}},
            {"trial_name": "docker-dead__01", "task_name": "build-cmake", "reward_valid": False, "exception_info": {"exception_type": "SandboxBuildFailedError"}},
            {"trial_name": "ver-timeout__01", "task_name": "cli-awk", "exception_info": {"exception_type": "VerifierTimeoutError"}, "verifier_result": {"rewards": {"reward": 0.0}}},
        ]
        job_dir.mkdir(parents=True)
        (job_dir / "result.json").write_text(json.dumps({"trial_results": trials}), encoding="utf-8")
        (job_dir / "git-bisect__01" / "agent").mkdir(parents=True)
        (job_dir / "git-bisect__01" / "agent" / "trajectory.json").write_text(
            json.dumps({"session_id": "sid-pass", "steps": [{"source": "user"}, {"source": "agent"}, {"source": "agent"}]}), encoding="utf-8"
        )
        base = {"tasks": [{"task_name": "git-bisect", "cand_pass": False, "unscorable": False}]}
        rec = parse_harbor_job(job_dir, session_id="oa-sess-test", capture_jsonl=str(cap_path), strict_atif_parity=True, baseline_receipt=base)
        by_name = {p["task_name"]: p for p in rec["quarantine_gate_pairs"]}
        assert rec["passed"] == 1 and rec["failed"] == 1 and rec["unscorable"] == 2 and rec["pass_rate"] == 0.5
        assert by_name["git-bisect"]["cand_pass"] is True and by_name["git-bisect"]["base_pass"] is False
        assert by_name["build-cmake"]["unscorable"] is True and by_name["cli-awk"]["unscorable"] is True

        harbor_cfg_ok = False
        if harbor_bin := find_bin(harbor_arg, DEFAULT_HARBOR_PATHS):
            cfg = build_opencode_config("http://host.docker.internal:8093/v1", "Qwen4-35B-A3B", "high", "oa-sess-test")
            cmd = build_harbor_cmd(
                harbor_bin, dataset="terminal-bench@2.0", task_path=None, harness="opencode", model_id="Qwen4-35B-A3B",
                container_base_url="http://host.docker.internal:8093/v1", allow_host="host.docker.internal",
                opencode_cfg=cfg, reasoning_effort="high", jobs=2, task_filters=["git-*"], limit=3,
                jobs_dir=str(root), job_name="selftest", dry_run_print_config=True,
            )
            env = {**os.environ, "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "psionic-local")}
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
            assert proc.returncode == 0 and json.loads(proc.stdout)["agents"][0]["kwargs"]["reasoning_effort"] == "high"
            harbor_cfg_ok = True
    print(json.dumps({"mode": "self-test", "ok": True, "harbor_print_config_verified": harbor_cfg_ok}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Orchestrate Harbor + OpenCode against Psionic OpenAI endpoints.")
    for flags, kw in (
        (("--endpoint",), {"default": "qwen4", "help": "Preset (qwen4|ergo-tpu|deepseek-tpu) or explicit /v1 URL"}),
        (("--model",), {"default": None, "help": "Model ID override"}),
        (("--harness",), {"default": "opencode", "help": "Harbor agent harness"}),
        (("--dataset",), {"default": "terminal-bench@2.0", "help": "Harbor dataset@version"}),
        (("--task-path",), {"default": None, "help": "Local Harbor task/dataset path override"}),
        (("--jobs",), {"type": int, "default": 2, "help": "Concurrent Harbor trials (-n)"}),
        (("--task-filter",), {"action": "append", "default": [], "help": "Task glob filter (-i)"}),
        (("--limit",), {"type": int, "default": None, "help": "Maximum tasks (-l)"}),
        (("--agent-timeout-multiplier",), {"type": float, "default": None, "help": "Harbor agent timeout multiplier"}),
        (("--reasoning-effort",), {"default": "high", "choices": ("off", "low", "medium", "high", "xhigh")}),
        (("--session-id",), {"default": None, "help": "Explicit X-OpenCode-Session-Id header"}),
        (("--capture-jsonl",), {"default": None, "help": "Psionic --capture-jsonl trace file"}),
        (("--strict-atif-parity",), {"action": "store_true", "help": "Mark ATIF/capture turn mismatches unscorable"}),
        (("--container-host",), {"default": "host.docker.internal", "help": "Bridge host for loopback endpoints"}),
        (("--jobs-dir",), {"default": "jobs", "help": "Harbor output jobs directory"}),
        (("--job-name",), {"default": None, "help": "Harbor job name"}),
        (("--parse-job-dir",), {"default": None, "help": "Parse existing Harbor job directory"}),
        (("--baseline-receipt",), {"default": None, "help": "Baseline receipt JSON for Quarantine Gate diff"}),
        (("--receipt-out",), {"default": None, "help": "Write canonical JSON receipt to path"}),
        (("--harbor-bin",), {"default": None, "help": "Path to harbor CLI"}),
        (("--opencode-bin",), {"default": None, "help": "Path to opencode CLI"}),
        (("--check-env",), {"action": "store_true", "help": "Verify harbor, opencode, and docker readiness"}),
        (("--self-test",), {"action": "store_true", "help": "Run deterministic offline self-test"}),
    ):
        ap.add_argument(*flags, **kw)
    args = ap.parse_args(argv)

    if args.self_test: return run_self_test(args.harbor_bin)
    if args.check_env: return run_check_env(args.harbor_bin, args.opencode_bin)

    sid = args.session_id or f"oa-oc-{uuid.uuid4().hex[:12]}"
    base_rec = json.loads(Path(args.baseline_receipt).read_text(encoding="utf-8")) if args.baseline_receipt else None
    if args.parse_job_dir:
        receipt = parse_harbor_job(Path(args.parse_job_dir), session_id=sid, capture_jsonl=args.capture_jsonl, strict_atif_parity=args.strict_atif_parity, baseline_receipt=base_rec)
    else:
        if not (harbor_bin := find_bin(args.harbor_bin, DEFAULT_HARBOR_PATHS)):
            raise SystemExit("error: harbor binary not found (run --check-env)")
        model_id = args.model or ENDPOINT_PRESETS.get(args.endpoint, ("", "Qwen4-35B-A3B"))[1]
        host_url, container_url, allow_host = resolve_urls(args.endpoint, args.container_host)
        job_name = args.job_name or dt.datetime.now(dt.timezone.utc).strftime("oa-%Y%m%d-%H%M%S")
        oc_cfg = build_opencode_config(container_url, model_id, args.reasoning_effort, sid, args.capture_jsonl)
        with tempfile.TemporaryDirectory(prefix="oa-opencode-cfg-") as cfg_dir:
            cfg_file = Path(cfg_dir) / "opencode.json"
            cfg_file.write_text(json.dumps(oc_cfg, indent=2), encoding="utf-8")
            cmd = build_harbor_cmd(
                harbor_bin, dataset=args.dataset, task_path=args.task_path, harness=args.harness, model_id=model_id,
                container_base_url=container_url, allow_host=allow_host, opencode_cfg=oc_cfg,
                reasoning_effort=args.reasoning_effort, jobs=args.jobs, task_filters=args.task_filter,
                limit=args.limit, jobs_dir=args.jobs_dir, job_name=job_name,
                agent_timeout_multiplier=args.agent_timeout_multiplier,
            )
            subprocess.run(cmd, env={**os.environ, "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "psionic-local"), "OPENCODE_CONFIG": str(cfg_file)}, check=False)
        receipt = parse_harbor_job(Path(args.jobs_dir) / job_name, session_id=sid, capture_jsonl=args.capture_jsonl, strict_atif_parity=args.strict_atif_parity, baseline_receipt=base_rec)
        receipt.update({"host_base_url": host_url, "container_base_url": container_url, "model": model_id})

    text = json.dumps(receipt, indent=2)
    if args.receipt_out: Path(args.receipt_out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0

if __name__ == "__main__": raise SystemExit(main())
