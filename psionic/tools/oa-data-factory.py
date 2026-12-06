#!/usr/bin/env python3
# Firm reason: 5 (orchestrates multi-turn OpenCode/tool rollouts, privileged context stripping, fault-recovery injection, and execution-verified ATIF JSONL export for qwen4-tpu-train)
"""4-Stream execution-verified OpenCode rollout & ATIF v1.6 data factory (#1183)."""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, re, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any

PRIV_RE = re.compile(r"<privileged_hint>.*?</privileged_hint>\s*", re.DOTALL)
LEAKED_TAGS = ("<｜DSML｜", "<|DSML|", "<ctrl3>", "<|im_start|>", "<tool_response>", "</tool_response>", "<tool_result>", "</tool_result>")
CT_FNV_OFFSET, CT_FNV_PRIME, CT_ROLL_BASE, MASK64 = 0xCBF29CE484222325, 0x100000001B3, 0x9E3779B97F4A7C15, 0xFFFFFFFFFFFFFFFF
LEAD_POW = pow(CT_ROLL_BASE, 12, 1 << 64)

OPENCODE_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "read_file", "description": "Read UTF-8 text of a workspace file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace exact unique old_string with new_string in path.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
                    "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run shell verification command inside workspace.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
BASE_SYSTEM_PROMPT = (
    "You are OpenAgents Coding Agent running inside OpenCode. Solve the repository task cleanly using "
    "read_file, edit_file, and run_command. Always verify with the task's verification command before giving a brief final summary."
)


def extract_13grams(text: str) -> set[int]:
    ring, roll, seen, out = [0] * 13, 0, 0, set()
    for m in re.finditer(r"[A-Za-z0-9_]+", text):
        th = CT_FNV_OFFSET
        for b in m.group(0).lower().encode("ascii"):
            th = ((th ^ b) * CT_FNV_PRIME) & MASK64
        slot = seen % 13
        if seen < 13:
            ring[slot], roll, seen = th, ((roll * CT_ROLL_BASE) + th) & MASK64, seen + 1
            if seen == 13:
                out.add(roll)
        else:
            without = (roll - ((ring[slot] * LEAD_POW) & MASK64)) & MASK64
            ring[slot], roll, seen = th, ((without * CT_ROLL_BASE) + th) & MASK64, seen + 1
            out.add(roll)
    return out


def strip_privileged_hint(text: str) -> str:
    return PRIV_RE.sub("", text).strip()

def verify_zero_privileged_leak(clean_prompt: str, assistant_texts: list[str], priv_sentinel: str) -> bool:
    if any("<privileged_hint" in s or "</privileged_hint" in s for s in (clean_prompt, *assistant_texts)):
        return False
    return not (priv_sentinel and (s_ng := extract_13grams(priv_sentinel)) and (s_ng & extract_13grams(clean_prompt)))

def has_leaked_markup(raw_content: str, raw_reasoning: str) -> bool:
    bad = (*LEAKED_TAGS, "<think>", "</think>", "<tool_call>", "</tool_call>")
    return any(t in s for s in (raw_content, raw_reasoning) for t in bad)


def format_atif_assistant_text(reasoning: str, content: str, tool_calls: list[dict[str, Any]]) -> str:
    think = (reasoning or "plan and verify step").strip()
    if not tool_calls:
        return f"<think>{think}</think>\n{(content or 'Verified fix passes checks.').strip()}"
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name, raw_a = str(fn.get("name") or "run_command"), fn.get("arguments")
        args = json.loads(raw_a) if isinstance(raw_a, str) and raw_a.strip() else (raw_a if isinstance(raw_a, dict) else {})
        params = "".join(f"<parameter={k}>{v if isinstance(v, str) else json.dumps(v)}</parameter>" for k, v in args.items())
        blocks.append(f"<tool_call><function={name}>{params}</function></tool_call>")
    return f"<think>{think}</think>\n" + "\n".join(blocks)


def encode_span_tokens(text: str, vocab_size: int) -> list[int]:
    cap = max(8, vocab_size - 3)
    raw = text.encode("utf-8", errors="replace")
    if not raw:
        return [1]
    if vocab_size <= 512:
        return [(b % cap) + 1 for b in raw[:96]]
    return [(int.from_bytes(hashlib.blake2s(raw[i : i + 3], digest_size=4).digest(), "little") % cap) + 1
            for i in range(0, min(len(raw), 1024), 3)] or [1]


def post_chat_json(endpoint: str, payload: dict[str, Any], headers: dict[str, str], timeout_sec: float) -> tuple[int, dict[str, Any]]:
    url = endpoint.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req_h = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'psionic-local')}", **headers}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=req_h, method="POST"), timeout=timeout_sec) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code == 503 and attempt < 3:
                time.sleep(0.4 * (attempt + 1))
                continue
            return exc.code, {}
        except Exception:
            return 599, {}
    return 503, {}


def materialize_sandbox(task: dict[str, Any], sb_dir: Path) -> None:
    if sb_files := task.get("sandbox_files"):
        for rel, content in sb_files.items():
            dst = (sb_dir / rel).resolve()
            if not dst.is_relative_to(sb_dir.resolve()):
                raise ValueError(f"unsafe sandbox path: {rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(content), encoding="utf-8")
        return
    repo_dir, parent_sha = Path(str(task["repo_dir"])), str(task["parent_sha"])
    ls_p = subprocess.run(["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", parent_sha], capture_output=True, text=True, check=True)
    tracked = [ln for ln in ls_p.stdout.splitlines() if ln.strip()]
    subset = [] if len(tracked) <= 350 else list(dict.fromkeys([*task.get("target_files", []), *task.get("test_files", [])]))
    arc = subprocess.Popen(["git", "-C", str(repo_dir), "archive", parent_sha, *(["--", *subset] if subset else [])], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(sb_dir)], stdin=arc.stdout, check=True)
    if arc.stdout:
        arc.stdout.close()
    arc.wait()


def exec_tool_call(sb_dir: Path, name: str, args: dict[str, Any], *, inject_edit_fault: bool, cmd_timeout: float) -> tuple[str, bool, bool]:
    root = sb_dir.resolve()
    if name in ("read_file", "edit_file"):
        cand = (sb_dir / str(args.get("path", ""))).resolve()
        p = cand if cand.is_relative_to(root) else None
        if not p or not p.is_file():
            return (f"Error: file not found: {args.get('path')}", False, False)
        if name == "read_file":
            return (p.read_text(encoding="utf-8", errors="replace")[:16384], False, False)
        if inject_edit_fault:
            return (f"Error: edit_file failed on {args.get('path')}: old_string matched 0 locations "
                    "(simulated stale line context). Call read_file first to inspect exact current lines, then retry edit_file.", False, True)
        cur = p.read_text(encoding="utf-8", errors="replace")
        old_s, new_s = str(args.get("old_string", "")), str(args.get("new_string", ""))
        cnt = cur.count(old_s) if old_s else 0
        if cnt != 1:
            return (f"Error: old_string matched {cnt} locations in {args.get('path')} (expected 1); call read_file to disambiguate.", False, False)
        p.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
        return (f"OK: updated {args.get('path')}", False, False)
    if name == "run_command":
        try:
            proc = subprocess.run(str(args.get("command", "")), shell=True, cwd=str(sb_dir), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=cmd_timeout)
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return (f"exit_code={proc.returncode}\n{out[:16384]}", False, False)
        except subprocess.TimeoutExpired:
            return ("Error: command timed out (sandbox_dead)", True, False)
    return (f"Error: unknown tool '{name}'", False, False)


def verify_sandbox_task(sb_dir: Path, task: dict[str, Any], cmd_timeout: float) -> tuple[bool, bool, str]:
    try:
        proc = subprocess.run(str(task["test_cmd"]), shell=True, cwd=str(sb_dir), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=cmd_timeout)
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        ok = proc.returncode == 0 and (task.get("stream") != "coax_formal" or "mutate" not in str(task["test_cmd"]) or "0 survived" in out)
        return (ok, False, out[:4096])
    except subprocess.TimeoutExpired:
        return (False, True, "verifier timeout")


def harvest_teacher_patch(teacher_endpoint: str, model: str, task: dict[str, Any], timeout_sec: float) -> str | None:
    sb_dir = Path(tempfile.mkdtemp(prefix="oa-teacher-patch-"))
    try:
        materialize_sandbox(task, sb_dir)
        files_ctx = "\n".join(f"--- {r} ---\n{(sb_dir / r).read_text(encoding='utf-8', errors='replace')}"
                              for r in task.get("target_files", []) if (sb_dir / r).is_file())
        payload = {"model": model, "temperature": 0.1, "top_p": 1.0, "max_tokens": 1024,
                   "messages": [{"role": "system", "content": "Output ONLY a unified git diff (`--- a/...`, `+++ b/...`) fixing the task."},
                                {"role": "user", "content": f"{task['problem_prompt']}\n\nCurrent files:\n{files_ctx}"}]}
        code, doc = post_chat_json(teacher_endpoint, payload, {}, timeout_sec)
        msg = ((doc.get("choices") or [{}])[0]).get("message") or {} if code == 200 else {}
        patch = "\n".join(ln for ln in str(msg.get("content") or "").strip().splitlines() if not ln.startswith("```")).strip()
        if "--- " not in patch or "+++ " not in patch:
            return None
        if subprocess.run(["patch", "-p1", "-s"], input=patch, cwd=str(sb_dir), capture_output=True, text=True).returncode != 0:
            return None
        return patch if verify_sandbox_task(sb_dir, task, timeout_sec)[0] else None
    finally:
        shutil.rmtree(sb_dir, ignore_errors=True)


def run_single_rollout(
    task: dict[str, Any], *, endpoint: str, model: str, session_id: int, agent_branch: int,
    use_privileged: bool, gold_patch_override: str | None, want_fault: bool, effort: str,
    max_turns: int, max_tokens: int, vocab_size: int, temperature: float, timeout_sec: float, next_call_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    sb_dir = Path(tempfile.mkdtemp(prefix="oa-df-sb-"))
    try:
        materialize_sandbox(task, sb_dir)
        _, _, pre_fail_out = verify_sandbox_task(sb_dir, task, min(timeout_sec, 20.0))
        patch_hint = gold_patch_override if gold_patch_override is not None else str(task.get("privileged_gold_patch", ""))
        sentinel = (f"PRIVILEGED_ORACLE_HEADER task_token_{hashlib.sha1(str(task['task_id']).encode()).hexdigest()[:12]} "
                    "confidential reference diff ground truth hint for rollout teacher only do not echo")
        clean_user = str(task["problem_prompt"]).strip()
        rollout_user = (
            f"{clean_user}\n\n<privileged_hint>\n{sentinel}\nTarget files: {', '.join(task.get('target_files', []))}\n"
            f"Pre-fix failure output:\n{pre_fail_out[:800]}\nVerified gold patch:\n{patch_hint}\n</privileged_hint>"
        ) if (use_privileged and patch_hint) else clean_user

        messages: list[dict[str, Any]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": rollout_user}]
        clean_prompt_str = f"{BASE_SYSTEM_PROMPT} | {strip_privileged_hint(rollout_user)}"
        cur_prompt_ids = encode_span_tokens(clean_prompt_str, vocab_size)
        base_lp = -math.log(max(vocab_size, 2))

        turn_records, asst_raw_texts = [], []
        fault_armed, fault_turn, pass_cmd_turn = want_fault, None, None
        saw_read = saw_edit = saw_cmd = sandbox_dead = leaked_markup = False
        tool_calls_used, parent_cid, last_obs_bytes = 0, 0, max(1, len(clean_user.encode("utf-8")))

        for turn_idx in range(1, max_turns + 1):
            cid, next_call_id = next_call_id, next_call_id + 1
            hdrs = {"X-OpenCode-Session-Id": f"ses_{session_id}_b{agent_branch}", "X-Psionic-Reasoning-Effort": effort}
            if parent_cid:
                hdrs["X-Psionic-Parent-Call-Id"] = str(parent_cid)
            payload = {"model": model, "messages": messages, "tools": OPENCODE_TOOLS, "tool_choice": "auto",
                       "reasoning_effort": effort, "temperature": temperature, "top_p": 1.0, "max_tokens": max_tokens}
            http_code, resp = post_chat_json(endpoint, payload, hdrs, timeout_sec)
            choice = ((resp.get("choices") or [{}])[0]) if http_code == 200 else {}
            msg = choice.get("message") or {}
            raw_content = str(msg.get("content") or "")
            raw_reason = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []

            if http_code == 200 and has_leaked_markup(raw_content, raw_reason):
                leaked_markup = True
            asst_atif = format_atif_assistant_text(raw_reason, raw_content, tcalls)
            asst_raw_texts.append(asst_atif)
            comp_ids = encode_span_tokens(asst_atif, vocab_size)
            srv_lps = [float(it["logprob"]) for it in ((choice.get("logprobs") or {}).get("content") or [])
                       if isinstance(it, dict) and isinstance(it.get("logprob"), (int, float))]
            behav_lps = (srv_lps[: len(comp_ids)] + [base_lp] * max(0, len(comp_ids) - len(srv_lps))) if (srv_lps and vocab_size > 4096) else [round(base_lp, 8)] * len(comp_ids)
            routed = resp.get("routed_experts") or resp.get("moe_route_ids")

            rec: dict[str, Any] = {
                "schema": "psionic.atif.v1.6", "task_id": task["task_id"], "call_id": cid, "session_id": session_id,
                "agent_branch": agent_branch, "parent_call_id": parent_cid, "repo": task["repo_slug"],
                "repo_url": task.get("repo_url", f"https://github.com/{task['repo_slug']}"),
                "commit": task["parent_sha"], "commit_sha": task["parent_sha"],
                "prompt_text": clean_prompt_str.replace("\n", " ")[:4096], "assistant_text": asst_atif,
                "prompt_token_ids": list(cur_prompt_ids), "completion_token_ids": comp_ids, "behavior_logprobs": behav_lps,
                "obs_bytes": min(last_obs_bytes, 60000), "status_code": http_code, "sandbox_dead": False,
                "logprobs_ok": http_code == 200, "verified_pass": False, "partial_test_score": 0.0,
                "tool_calls_used": tool_calls_used, "target_tool_budget": 8, "model_version": 0,
                "rollout_top_p": 1.0, "rollout_vocab_top_k": -1, "allow_tool_calls": True,
            }
            if isinstance(routed, list) and all(isinstance(x, int) for x in routed):
                rec["moe_route_ids"] = rec["routed_experts"] = routed
            turn_records.append(rec)
            parent_cid = cid
            if http_code != 200 or leaked_markup or not tcalls:
                break

            asst_msg: dict[str, Any] = {"role": "assistant", "content": raw_content or None, "tool_calls": tcalls}
            if raw_reason:
                asst_msg["reasoning_content"] = raw_reason
            messages.append(asst_msg)

            obs_chunks: list[str] = []
            for tc in tcalls:
                fn = tc.get("function") or {}
                fn_name, raw_a = str(fn.get("name") or ""), fn.get("arguments")
                try:
                    parsed_a = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                except json.JSONDecodeError:
                    parsed_a = {}
                tool_calls_used += 1
                obs, dead, triggered = exec_tool_call(
                    sb_dir, fn_name, parsed_a if isinstance(parsed_a, dict) else {},
                    inject_edit_fault=(fault_armed and fn_name == "edit_file"), cmd_timeout=min(timeout_sec, 25.0),
                )
                if triggered:
                    fault_armed, fault_turn = False, turn_idx
                elif fault_turn is not None:
                    if fn_name == "read_file":
                        saw_read = True
                    elif fn_name == "edit_file" and saw_read and obs.startswith("OK:"):
                        saw_edit = True
                    elif fn_name == "run_command" and saw_edit and "exit_code=0" in obs:
                        saw_cmd = True
                        if pass_cmd_turn is None:
                            pass_cmd_turn = turn_idx
                sandbox_dead = sandbox_dead or dead
                messages.append({"role": "tool", "tool_call_id": str(tc.get("id") or f"call_{cid}_{tool_calls_used}"), "content": obs})
                obs_chunks.append(obs)
                if dead:
                    break
            joined_obs = "\n".join(obs_chunks)
            last_obs_bytes = max(1, len(joined_obs.encode("utf-8")))
            cur_prompt_ids = cur_prompt_ids + comp_ids + encode_span_tokens(joined_obs, vocab_size)
            if sandbox_dead:
                break

        verified_pass, ver_dead, _ = verify_sandbox_task(sb_dir, task, min(timeout_sec, 25.0))
        sandbox_dead = sandbox_dead or ver_dead
        priv_clean = verify_zero_privileged_leak(clean_prompt_str, asst_raw_texts, sentinel if (use_privileged and patch_hint) else "")
        stream_tag = ("fault_recovery" if fault_turn is not None
                      else ("coax_formal" if task.get("stream") == "coax_formal"
                            else ("privileged_self_distill" if use_privileged else "repo2task")))
        end_turn = pass_cmd_turn if pass_cmd_turn is not None else len(turn_records)
        rec_turns = (end_turn - fault_turn) if fault_turn is not None else 999
        fault_ok = (not want_fault) or (fault_turn is not None and saw_read and saw_edit and (saw_cmd or verified_pass) and verified_pass and rec_turns <= 4)

        for r in turn_records:
            r.update({"stream": stream_tag, "verified_pass": bool(verified_pass),
                      "partial_test_score": 1.0 if verified_pass else (0.25 if tool_calls_used > 0 else 0.0),
                      "tool_calls_used": tool_calls_used, "sandbox_dead": bool(sandbox_dead),
                      "fault_injected": fault_turn is not None, "privileged_stripped": bool(use_privileged and priv_clean)})
        meta = {"task_id": task["task_id"], "stream": stream_tag, "turns": len(turn_records), "tool_calls_used": tool_calls_used,
                "verified_pass": verified_pass, "sandbox_dead": sandbox_dead, "leaked_markup": leaked_markup,
                "priv_clean": priv_clean, "fault_injected": fault_turn is not None, "fault_recovered_ok": fault_ok}
        return turn_records, meta, next_call_id
    finally:
        shutil.rmtree(sb_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="4-stream OpenCode trajectory rollout & ATIF v1.6 exporter (#1183).")
    for f, kw in (("--tasks-jsonl", {"required": True}), ("--out", {"required": True}),
                  ("--endpoint", {"default": "http://127.0.0.1:18093/v1"}), ("--model", {"default": "Qwen4-35B-A3B"}),
                  ("--teacher-patch-endpoint", {"default": None}), ("--teacher-model", {"default": "DeepSeek-V4.1-Flash-1017"}),
                  ("--mode", {"default": "privileged-self-distill", "choices": ("standard", "privileged-self-distill", "fault-recovery", "auto")}),
                  ("--reasoning-effort", {"default": "xhigh", "choices": ("off", "low", "medium", "high", "xhigh")}),
                  ("--inject-fault-prob", {"type": float, "default": 0.0}), ("--rollouts-per-task", {"type": int, "default": 1}),
                  ("--keep-failed-for-gspo", {"action": "store_true"}), ("--max-turns", {"type": int, "default": 6}),
                  ("--max-tokens", {"type": int, "default": 768}), ("--vocab-size", {"type": int, "default": 256}),
                  ("--temperature", {"type": float, "default": 0.2}), ("--timeout-sec", {"type": float, "default": 90.0}),
                  ("--seed", {"type": int, "default": 1183}), ("--receipt-out", {"default": None})):
        ap.add_argument(f, **kw)
    args = ap.parse_args(argv)
    tasks = [json.loads(ln) for ln in Path(args.tasks_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    emitted_calls, rollout_summaries = [], []
    next_cid, teacher_harvested, dropped_leaked, dropped_unverified, dropped_fault = 1, 0, 0, 0, 0
    for idx, task in enumerate(tasks, start=1):
        use_priv = args.mode != "standard" and bool(task.get("privileged_gold_patch"))
        f_prob = 1.0 if (args.mode == "fault-recovery" and args.inject_fault_prob <= 0.0) else args.inject_fault_prob
        task_calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        for br in range(max(1, args.rollouts_per_task)):
            recs, meta, next_cid = run_single_rollout(
                task, endpoint=args.endpoint, model=args.model, session_id=idx, agent_branch=br,
                use_privileged=use_priv, gold_patch_override=None, want_fault=(rng.random() < f_prob),
                effort=args.reasoning_effort, max_turns=args.max_turns, max_tokens=args.max_tokens,
                vocab_size=args.vocab_size, temperature=args.temperature, timeout_sec=args.timeout_sec, next_call_id=next_cid)
            task_calls.append((recs, meta))
        if not any(m["verified_pass"] for _, m in task_calls) and args.teacher_patch_endpoint:
            if t_patch := harvest_teacher_patch(args.teacher_patch_endpoint, args.teacher_model, task, args.timeout_sec):
                teacher_harvested += 1
                recs, meta, next_cid = run_single_rollout(
                    task, endpoint=args.endpoint, model=args.model, session_id=idx, agent_branch=len(task_calls),
                    use_privileged=True, gold_patch_override=t_patch, want_fault=False, effort="xhigh",
                    max_turns=args.max_turns, max_tokens=args.max_tokens, vocab_size=args.vocab_size,
                    temperature=args.temperature, timeout_sec=args.timeout_sec, next_call_id=next_cid)
                task_calls.append((recs, meta))
        for recs, meta in task_calls:
            rollout_summaries.append(meta)
            if not meta["priv_clean"] or meta["leaked_markup"] or meta["sandbox_dead"]: dropped_leaked += 1
            elif meta["fault_injected"] and not meta["fault_recovered_ok"]: dropped_fault += 1
            elif not meta["verified_pass"] and not args.keep_failed_for_gspo: dropped_unverified += 1
            else: emitted_calls.extend(recs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in emitted_calls), encoding="utf-8")
    receipt = {"ok": True, "tasks_total": len(tasks), "rollouts_run": len(rollout_summaries),
               "verified_pass_count": sum(1 for m in rollout_summaries if m["verified_pass"]),
               "emitted_atif_calls": len(emitted_calls), "teacher_patches_harvested": teacher_harvested,
               "dropped_leaked_or_dead": dropped_leaked, "dropped_fault_unrecovered": dropped_fault,
               "dropped_unverified": dropped_unverified, "rollouts": rollout_summaries}
    if args.receipt_out:
        Path(args.receipt_out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
