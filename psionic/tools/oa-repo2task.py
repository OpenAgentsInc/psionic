#!/usr/bin/env python3
# Firm reason: 5 (mines Apache-2.0/MIT git commit history into execution-verified Repo2Task coding sandboxes with ExposureLedger decontamination)
"""Stream A (Repo2Task) & Stream D (coax_formal) task extractor with 3-tier ExposureLedger (#1183)."""
from __future__ import annotations

import argparse, difflib, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

CT_MAX_SLUG, CT_MIN_SHA, CT_MAX_SHA, CT_NGRAM_K = 128, 7, 40, 13
CT_FNV_OFFSET, CT_FNV_PRIME, CT_ROLL_BASE = 0xCBF29CE484222325, 0x100000001B3, 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF
LEAD_POW = pow(CT_ROLL_BASE, CT_NGRAM_K - 1, 1 << 64)

DEFAULT_PROTECTED_REPOS = ("Laude-Institute/Terminal-Bench", "princeton-nlp/SWE-bench")
CODE_EXTS = (".coax", ".c", ".cc", ".cpp", ".h", ".hpp", ".py", ".rs", ".ts", ".tsx", ".js", ".go")
TEST_RE = re.compile(r"(^|/)tests?/|(^|/)test_[^/]+|_test\.[^/]+$|\.test\.[^/]+$|(^|/)check[-_][^/]+|_oracle\.[^/]+$")
TRAILER_RE = re.compile(r"^\s*(co-authored-by|signed-off-by|agent|reviewed-by)\s*:", re.IGNORECASE)
SLUG_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789._-")


def normalize_repo_slug(raw: str) -> str | None:
    s = raw.strip(" \t\n\r\x0b\x0c")
    if "://" in s:
        idx = s.find("://")
        rest = s[idx + 3 :] if idx > 0 else ""
        slash = rest.find("/")
        if idx == 0 or slash <= 0: return None
        s = rest[slash + 1 :]
    else:
        k = next((i for i, ch in enumerate(s) if ch in ":/"), len(s))
        if k < len(s) and s[k] == ":":
            if k == 0: return None
            s = s[k + 1 :]
    s = s.rstrip("/")
    if len(s) >= 4 and s[-4:].lower() == ".git": s = s[:-4]
    if not (3 <= len(s) <= CT_MAX_SLUG) or s.count("/") != 1: return None
    owner, repo = s.split("/")
    if not owner or not repo or owner in (".", "..") or repo in (".", ".."): return None
    lo = s.lower()
    return lo if all(ch in SLUG_CHARS or ch == "/" for ch in lo) else None


def normalize_commit_sha(raw: str) -> str | None:
    s = raw.strip(" \t\n\r\x0b\x0c").lower()
    return s if (CT_MIN_SHA <= len(s) <= CT_MAX_SHA and all(c in "0123456789abcdef" for c in s)) else None


def sha_prefix_overlap(a: str, b: str) -> bool:
    common = min(len(a), len(b))
    return common >= CT_MIN_SHA and a[:common] == b[:common]


def extract_13grams(text: str) -> list[int] | None:
    if not text or "\x00" in text:
        return None
    ring, roll, seen, out = [0] * CT_NGRAM_K, 0, 0, []
    for m in re.finditer(r"[A-Za-z0-9_]+", text):
        tok_h = CT_FNV_OFFSET
        for b in m.group(0).lower().encode("ascii"):
            tok_h = ((tok_h ^ b) * CT_FNV_PRIME) & MASK64
        slot = seen % CT_NGRAM_K
        if seen < CT_NGRAM_K:
            ring[slot] = tok_h
            roll = ((roll * CT_ROLL_BASE) + tok_h) & MASK64
            seen += 1
            if seen == CT_NGRAM_K:
                out.append(roll)
        else:
            without = (roll - ((ring[slot] * LEAD_POW) & MASK64)) & MASK64
            ring[slot] = tok_h
            roll = ((without * CT_ROLL_BASE) + tok_h) & MASK64
            seen += 1
            out.append(roll)
    return out


class ExposureLedger:
    """Exact Python mirror of #authority psionic/lib/post-train/contaminate.coax."""

    def __init__(self) -> None:
        self.repos: dict[str, str] = {}
        self.commits: list[tuple[str, str]] = []
        self.ngrams: dict[int, str] = {}

    def register_repo(self, raw_repo: str, suite: str = "oa-desktop-bench") -> bool:
        if not (slug := normalize_repo_slug(raw_repo)):
            return False
        self.repos.setdefault(slug, suite)
        return True

    def register_commit(self, raw_sha: str, suite: str = "SWE-bench Verified") -> bool:
        if not (sha := normalize_commit_sha(raw_sha)):
            return False
        if all(existing != sha for existing, _ in self.commits):
            self.commits.append((sha, suite))
        return True

    def register_ngrams(self, benchmark_text: str, suite: str = "oa-shootout-v1") -> int:
        if (hashes := extract_13grams(benchmark_text)) is None:
            return -1
        new_h = [h for h in dict.fromkeys(hashes) if h not in self.ngrams]
        for h in new_h:
            self.ngrams[h] = suite
        return len(new_h)

    def check_candidate(
        self, candidate_repo: str, candidate_commit: str, ancestry_commits: list[str], candidate_text: str
    ) -> tuple[str, str]:
        slug, sha, hashes = normalize_repo_slug(candidate_repo), normalize_commit_sha(candidate_commit), extract_13grams(candidate_text)
        if not slug or not sha or hashes is None:
            return ("InvalidInput", "")
        norm_anc = [normalize_commit_sha(a) for a in ancestry_commits]
        if any(ns is None for ns in norm_anc):
            return ("InvalidInput", "")
        if slug in self.repos:
            return ("RepoOverlap", self.repos[slug])
        for cand_s in (sha, *[x for x in norm_anc if x]):
            for c_sha, suite in self.commits:
                if sha_prefix_overlap(cand_s, c_sha):
                    return ("CommitOverlap", suite)
        for h in hashes:
            if h in self.ngrams:
                return ("NgramOverlap", self.ngrams[h])
        return ("Clean", "")


def detect_repo_license(repo_dir: Path) -> str | None:
    for fname in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-APACHE", "LICENSE-MIT", "COPYING"):
        p = repo_dir / fname
        if p.is_file():
            head = p.read_text(encoding="utf-8", errors="replace")[:4096].lower()
            if "apache license" in head and "2.0" in head:
                return "apache-2.0"
            if "permission is hereby granted, free of charge" in head or "mit license" in head:
                return "mit"
            if "gnu general public license" in head or "agpl" in head:
                return "gpl"
    for meta in ("Cargo.toml", "pyproject.toml", "package.json"):
        p = repo_dir / meta
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")[:4096].lower()
            for lic in ("apache-2.0", "mit"):
                if f'"{lic}"' in txt or f"'{lic}'" in txt:
                    return lic
    return None


def infer_repo_slug(repo_dir: Path, explicit: str | None) -> str:
    if explicit:
        if not (norm := normalize_repo_slug(explicit)):
            raise ValueError(f"invalid --repo-slug: {explicit}")
        return norm
    proc = subprocess.run(["git", "-C", str(repo_dir), "remote", "get-url", "origin"], capture_output=True, text=True)
    if proc.returncode == 0 and (norm := normalize_repo_slug(proc.stdout.strip())):
        return norm
    return normalize_repo_slug(f"local/{repo_dir.resolve().name}") or "local/repo"


def infer_test_cmd(test_files: list[str], impl_files: list[str], coax_bin: str) -> str:
    for tf in test_files:
        if tf.endswith(".py"): return f"python3 {tf}"
        if tf.endswith(".sh"): return f"bash {tf}"
        if tf.endswith(".coax"): return f"{coax_bin} test {tf}"
    if coax_impl := [f for f in impl_files if f.endswith(".coax")]: return f"{coax_bin} test {coax_impl[0]}"
    return "cargo test --quiet" if any(f.endswith(".rs") for f in test_files + impl_files) else "python3 -m unittest discover"

def _git_show(repo_dir: Path, sha: str, rel: str) -> str | None:
    p = subprocess.run(["git", "-C", str(repo_dir), "show", f"{sha}:{rel}"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None

def _add_coax_loads(repo_dir: Path, sha: str, rel: str, out: dict[str, str]) -> bool:
    for m in re.finditer(r'#load\s+"([^"]+)"', out[rel]):
        dep = m.group(1)
        if dep.startswith("@"): continue
        drel = os.path.normpath(os.path.join(os.path.dirname(rel), dep))
        if drel not in out:
            if (src := _git_show(repo_dir, sha, drel)) is None: return False
            out[drel] = src
            if not _add_coax_loads(repo_dir, sha, drel, out): return False
    return True

def _build_inline_coax_sandbox(repo_dir: Path, psha: str, sha: str, cf: str, coax_bin: str) -> tuple[dict[str, str], str, str] | None:
    s0, s1 = _git_show(repo_dir, psha, cf), _git_show(repo_dir, sha, cf)
    if not s0 or not s1 or len(s1.splitlines()) > 3500: return None
    m0, m1 = re.search(r"^(?:#test\b|#forall\b)", s0, re.M), re.search(r"^(?:#test\b|#forall\b)", s1, re.M)
    if not m0 or not m1 or s0[:m0.start()] == s1[:m1.start()]: return None
    sb: dict[str, str] = {cf: s0[:m0.start()] + s1[m1.start():]}
    if not _add_coax_loads(repo_dir, psha, cf, sb): return None
    coax_abs = str(Path(coax_bin).resolve()) if Path(coax_bin).exists() else coax_bin
    clib = Path(coax_abs).resolve().parents[1] / "lib"
    pkg = f" --pkg coax={clib}" if clib.is_dir() else ""
    patch = "".join(difflib.unified_diff(sb[cf].splitlines(True), s1.splitlines(True), fromfile=f"a/{cf}", tofile=f"b/{cf}"))
    return sb, patch, f"{coax_abs} test{pkg} {cf}"


def mine_git_tasks(
    repo_dir: Path, *, repo_slug: str, license_id: str, ledger: ExposureLedger,
    max_tasks: int, max_diff_lines: int, scan_commits: int, coax_bin: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"scanned": 0, "admitted": 0, "skipped_diff_bounds": 0, "skipped_no_test_pair": 0,
             "dropped_repo": 0, "dropped_commit": 0, "dropped_ngram": 0}
    if max_tasks <= 0:
        return [], stats
    fmt = "@@@COMMIT@@@%H|%P|%s%n%b@@@FILES@@@"
    log_p = subprocess.run(
        ["git", "-C", str(repo_dir), "log", "--no-merges", f"-n{scan_commits}", f"--pretty=format:{fmt}", "--numstat"],
        capture_output=True, text=True, check=True,
    )
    tasks: list[dict[str, Any]] = []
    for raw_blk in log_p.stdout.split("@@@COMMIT@@@")[1:]:
        if len(tasks) >= max_tasks or "@@@FILES@@@" not in raw_blk:
            if len(tasks) >= max_tasks:
                break
            continue
        hdr_part, files_part = raw_blk.split("@@@FILES@@@", 1)
        hdr_lines = hdr_part.splitlines()
        sha, parents, subject = ((hdr_lines[0] if hdr_lines else "").split("|", 2) + ["", ""])[:3]
        parent_sha = parents.strip().split()[0] if parents.strip() else ""
        if not normalize_commit_sha(sha) or not normalize_commit_sha(parent_sha):
            continue
        stats["scanned"] += 1
        fstats, binary_seen = [], False
        for fl in (ln for ln in files_part.splitlines() if ln.strip()):
            cols = fl.split("\t")
            if len(cols) == 3 and cols[0].isdigit() and cols[1].isdigit():
                fstats.append((int(cols[0]), int(cols[1]), cols[2].strip()))
            elif len(cols) == 3:
                binary_seen = True
        tot_changed = sum(a + d for a, d, _ in fstats)
        if binary_seen or not fstats or tot_changed < 1 or tot_changed > max_diff_lines:
            stats["skipped_diff_bounds"] += 1
            continue
        paths = [f for _, _, f in fstats]
        test_files = [f for f in paths if TEST_RE.search(f)]
        impl_files = [f for f in paths if f not in test_files and f.endswith(CODE_EXTS)]
        sb_override: tuple[dict[str, str], str, str] | None = None
        for cf in (f for f in impl_files if f.endswith(".coax")):
            if cand_sb := _build_inline_coax_sandbox(repo_dir, parent_sha, sha, cf, coax_bin):
                impl_files, test_files, sb_override = [cf], [cf], cand_sb
                break
        if not impl_files or not test_files:
            stats["skipped_no_test_pair"] += 1
            continue
        gold_patch = sb_override[1] if sb_override else subprocess.run(
            ["git", "-C", str(repo_dir), "diff", parent_sha, sha, "--", *paths], capture_output=True, text=True, check=True).stdout
        if not (1 <= len(gold_patch.splitlines()) <= max_diff_lines * 3):
            stats["skipped_diff_bounds"] += 1
            continue
        desc = "\n".join([subject.strip(), *[ln for ln in hdr_lines[1:] if ln.strip() and not TRAILER_RE.match(ln)]]).strip()
        test_cmd = sb_override[2] if sb_override else infer_test_cmd(test_files, impl_files, coax_bin)
        prompt = f"Repository: {repo_slug} (base commit {parent_sha[:12]})\nTask: {desc}\nTarget implementation files: {', '.join(impl_files)}\nVerification command: `{test_cmd}`"
        verdict, _ = ledger.check_candidate(repo_slug, sha, [parent_sha], f"{prompt}\n{gold_patch}")
        if verdict != "Clean":
            stats[{"RepoOverlap": "dropped_repo", "CommitOverlap": "dropped_commit"}.get(verdict, "dropped_ngram")] += 1
            continue
        rec: dict[str, Any] = {
            "schema": "psionic.repo2task.v1", "stream": "repo2task", "task_id": f"r2t-{repo_slug.replace('/', '-')}-{sha[:10]}",
            "repo_slug": repo_slug, "repo_url": f"https://github.com/{repo_slug}", "repo_dir": str(repo_dir.resolve()),
            "license": license_id, "parent_sha": parent_sha, "fix_sha": sha, "problem_prompt": prompt,
            "privileged_gold_patch": gold_patch, "target_files": impl_files, "test_files": test_files,
            "test_cmd": test_cmd, "diff_lines": tot_changed,
        }
        if sb_override: rec["sandbox_files"] = sb_override[0]
        tasks.append(rec)
        stats["admitted"] += 1
    return tasks, stats


COAX_FORMAL_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("clamp_checked", "Implement `#authority` bounded integer clamping in `spec/clamp_checked.coax` so `lo > hi` returns `ok=false` and strict `< lo` / `> hi` set `clamped=true` with zero surviving mutants.",
     '#authority;\nClampRes :: struct { val: int; clamped: bool; ok: bool; }\nclamp_checked :: (x: int, lo: int, hi: int) -> ClampRes #effects(all) {\n    if lo > hi { return ClampRes.{val = 0, clamped = false, ok = false}; }\n    if x < lo { return ClampRes.{val = lo, clamped = true, ok = true}; }\n    if x > hi { return ClampRes.{val = hi, clamped = true, ok = true}; }\n    return ClampRes.{val = x, clamped = false, ok = true};\n}\n#test "clamp_checked exact boundaries" {\n    bad := clamp_checked(5, 10, 9);\n    #assert !bad.ok && !bad.clamped && bad.val == 0;\n    eq := clamp_checked(5, 5, 5);\n    #assert eq.ok && !eq.clamped && eq.val == 5;\n    lo_hit := clamp_checked(4, 5, 10);\n    #assert lo_hit.ok && lo_hit.clamped && lo_hit.val == 5;\n    lo_in := clamp_checked(5, 5, 10);\n    #assert lo_in.ok && !lo_in.clamped && lo_in.val == 5;\n    mid := clamp_checked(7, 5, 10);\n    #assert mid.ok && !mid.clamped && mid.val == 7;\n    hi_in := clamp_checked(10, 5, 10);\n    #assert hi_in.ok && !hi_in.clamped && hi_in.val == 10;\n    hi_hit := clamp_checked(11, 5, 10);\n    #assert hi_hit.ok && hi_hit.clamped && hi_hit.val == 10;\n}\n',
     "if x < lo {", "if x <= lo {"),
    ("eval_spend", "Fix `#authority` Cloud TPU spend-guard gate `eval_spend` in `spec/eval_spend.coax` so `used_cents >= cap_cents` hard-stops (`SpendGate.stop`) and `cap_cents < 1` returns `SpendGate.invalid` with 0 surviving mutants.",
     '#authority;\nSpendGate :: enum u8 { invalid; allow; stop; }\neval_spend :: (used_cents: int, cap_cents: int) -> SpendGate #effects(all) {\n    if used_cents < 0 || cap_cents < 1 { return SpendGate.invalid; }\n    if used_cents >= cap_cents { return SpendGate.stop; }\n    return SpendGate.allow;\n}\n#test "eval_spend boundary admission" {\n    #assert eval_spend(-1, 100) == SpendGate.invalid;\n    #assert eval_spend(0, 0) == SpendGate.invalid;\n    #assert eval_spend(0, 1) == SpendGate.allow;\n    #assert eval_spend(0, 100) == SpendGate.allow;\n    #assert eval_spend(99, 100) == SpendGate.allow;\n    #assert eval_spend(100, 100) == SpendGate.stop;\n    #assert eval_spend(101, 100) == SpendGate.stop;\n}\n',
     "if used_cents >= cap_cents {", "if used_cents > cap_cents {"),
    ("plan_retry", "Fix `#authority` retry backoff scheduler `plan_retry` in `spec/plan_retry.coax` so exhausted attempts (`attempt >= max_attempts`) refuse cleanly and `delay_ms = base_ms * (attempt + 1)` kills all mutants.",
     '#authority;\nBackoffPlan :: struct { delay_ms: int; ok: bool; }\nplan_retry :: (attempt: int, max_attempts: int, base_ms: int) -> BackoffPlan #effects(all) {\n    if attempt < 0 || max_attempts < 1 || base_ms < 1 || attempt >= max_attempts {\n        return BackoffPlan.{delay_ms = -1, ok = false};\n    }\n    return BackoffPlan.{delay_ms = base_ms * (attempt + 1), ok = true};\n}\n#test "plan_retry linear schedule and ceiling" {\n    b0 := plan_retry(-1, 3, 10);\n    #assert !b0.ok && b0.delay_ms == -1;\n    b1 := plan_retry(0, 0, 10);\n    #assert !b1.ok && b1.delay_ms == -1;\n    b2 := plan_retry(0, 1, 0);\n    #assert !b2.ok && b2.delay_ms == -1;\n    r_min := plan_retry(0, 1, 1);\n    #assert r_min.ok && r_min.delay_ms == 1;\n    r0 := plan_retry(0, 1, 10);\n    #assert r0.ok && r0.delay_ms == 10;\n    r1 := plan_retry(2, 3, 7);\n    #assert r1.ok && r1.delay_ms == 21;\n    r3 := plan_retry(3, 3, 7);\n    #assert !r3.ok && r3.delay_ms == -1;\n}\n',
     "attempt >= max_attempts", "attempt > max_attempts"),
    ("ring_next", "Fix `#authority` circular buffer index `ring_next` in `spec/ring_next.coax` so `cap < 1 || idx < 0 || idx >= cap` returns `-1` and wraparound at `idx + 1 == cap` returns `0` with 0 surviving mutants.",
     '#authority;\nring_next :: (idx: int, cap: int) -> int #effects(all) {\n    if cap < 1 || idx < 0 || idx >= cap { return -1; }\n    if idx + 1 == cap { return 0; }\n    return idx + 1;\n}\n#test "ring_next boundaries" {\n    #assert ring_next(0, 0) == -1 && ring_next(-1, 4) == -1 && ring_next(4, 4) == -1;\n    #assert ring_next(0, 1) == 0 && ring_next(0, 4) == 1 && ring_next(2, 4) == 3 && ring_next(3, 4) == 0;\n}\n',
     "idx >= cap", "idx > cap"),
    ("quorum_ok", "Fix `#authority` BFT quorum check `quorum_ok` in `spec/quorum_ok.coax` so `yes * 3 > total * 2` requires strict two-thirds supermajority (`total >= 1`, `0 <= yes <= total`) with 0 surviving mutants.",
     '#authority;\nQuorumRes :: enum u8 { invalid; reject; commit; }\nquorum_ok :: (yes: int, total: int) -> QuorumRes #effects(all) {\n    if total < 1 || yes < 0 || yes > total { return QuorumRes.invalid; }\n    if yes * 3 > total * 2 { return QuorumRes.commit; }\n    return QuorumRes.reject;\n}\n#test "quorum_ok supermajority" {\n    #assert quorum_ok(0, 0) == QuorumRes.invalid && quorum_ok(-1, 3) == QuorumRes.invalid && quorum_ok(4, 3) == QuorumRes.invalid;\n    #assert quorum_ok(0, 1) == QuorumRes.reject && quorum_ok(1, 1) == QuorumRes.commit;\n    #assert quorum_ok(2, 3) == QuorumRes.reject && quorum_ok(3, 4) == QuorumRes.commit && quorum_ok(4, 6) == QuorumRes.reject && quorum_ok(5, 7) == QuorumRes.commit;\n}\n',
     "yes * 3 > total * 2", "yes * 3 >= total * 2"),
    ("align_ceil", "Fix `#authority` upward alignment `align_ceil` in `spec/align_ceil.coax` so `size < 0 || gran < 1` returns `-1` and non-zero remainder adds `gran - rem` cleanly with 0 surviving mutants.",
     '#authority;\nalign_ceil :: (size: int, gran: int) -> int #effects(all) {\n    if size < 0 || gran < 1 { return -1; }\n    rem := size % gran;\n    if rem == 0 { return size; }\n    return size + (gran - rem);\n}\n#test "align_ceil exact" {\n    #assert align_ceil(-1, 8) == -1 && align_ceil(0, 0) == -1;\n    #assert align_ceil(0, 1) == 0 && align_ceil(0, 8) == 0 && align_ceil(8, 8) == 8;\n    #assert align_ceil(1, 8) == 8 && align_ceil(7, 8) == 8 && align_ceil(9, 8) == 16;\n}\n',
     "size + (gran - rem)", "size + rem"),
    ("ema_gate", "Fix `#authority` loss-spike gate `loss_spike_gate` in `spec/ema_gate.coax` so `cur_milli > ref_milli + margin_milli` triggers `SpikeAction.rollback` (`ref_milli >= 1`, `margin_milli >= 0`) with 0 surviving mutants.",
     '#authority;\nSpikeAction :: enum u8 { invalid; step_ok; rollback; }\nloss_spike_gate :: (cur_milli: int, ref_milli: int, margin_milli: int) -> SpikeAction #effects(all) {\n    if cur_milli < 0 || ref_milli < 1 || margin_milli < 0 { return SpikeAction.invalid; }\n    if cur_milli > ref_milli + margin_milli { return SpikeAction.rollback; }\n    return SpikeAction.step_ok;\n}\n#test "loss_spike_gate boundaries" {\n    #assert loss_spike_gate(-1, 10, 5) == SpikeAction.invalid && loss_spike_gate(0, 0, 5) == SpikeAction.invalid && loss_spike_gate(10, 10, -1) == SpikeAction.invalid;\n    #assert loss_spike_gate(0, 1, 0) == SpikeAction.step_ok && loss_spike_gate(15, 10, 5) == SpikeAction.step_ok && loss_spike_gate(16, 10, 5) == SpikeAction.rollback;\n}\n',
     "cur_milli > ref_milli + margin_milli", "cur_milli >= ref_milli + margin_milli"),
    ("slot_evict", "Fix `#authority` 2-slot LRU picker `pick_older_slot` in `spec/slot_evict.coax` so negative timestamps return `-1` and ties (`ts0 <= ts1`) deterministically evict slot `0` with 0 surviving mutants.",
     '#authority;\npick_older_slot :: (ts0: int, ts1: int) -> int #effects(all) {\n    if ts0 < 0 || ts1 < 0 { return -1; }\n    if ts0 <= ts1 { return 0; }\n    return 1;\n}\n#test "pick_older_slot tie break" {\n    #assert pick_older_slot(-1, 0) == -1 && pick_older_slot(0, -1) == -1;\n    #assert pick_older_slot(0, 0) == 0 && pick_older_slot(5, 5) == 0 && pick_older_slot(4, 5) == 0 && pick_older_slot(6, 5) == 1;\n}\n',
     "if ts0 <= ts1", "if ts0 < ts1"),
    ("window_span", "Fix `#authority` causal sliding-window span `causal_span` in `spec/window_span.coax` so `pos < 0 || win < 1` returns `ok=false` and `pos + 1 > win` sets `truncated=true` with 0 surviving mutants.",
     '#authority;\nWinSpan :: struct { len: int; truncated: bool; ok: bool; }\ncausal_span :: (pos: int, win: int) -> WinSpan #effects(all) {\n    if pos < 0 || win < 1 { return WinSpan.{len = 0, truncated = false, ok = false}; }\n    n := pos + 1;\n    if n > win { return WinSpan.{len = win, truncated = true, ok = true}; }\n    return WinSpan.{len = n, truncated = false, ok = true};\n}\n#test "causal_span exact" {\n    b0 := causal_span(-1, 4); b1 := causal_span(0, 0);\n    #assert !b0.ok && !b0.truncated && b0.len == 0 && !b1.ok;\n    s0 := causal_span(0, 1); s3 := causal_span(3, 4); s4 := causal_span(4, 4);\n    #assert s0.ok && !s0.truncated && s0.len == 1 && s3.ok && !s3.truncated && s3.len == 4 && s4.ok && s4.truncated && s4.len == 4;\n}\n',
     "n := pos + 1;", "n := pos;"),
    ("lag_gate", "Fix `#authority` async GSPO staleness gate `admit_lag` in `spec/lag_gate.coax` so `cur_ver < tok_ver || tau < 0` returns `LagState.invalid` and `cur_ver - tok_ver > tau` returns `LagState.stale` with 0 surviving mutants.",
     '#authority;\nLagState :: enum u8 { invalid; fresh; stale; }\nadmit_lag :: (cur_ver: int, tok_ver: int, tau: int) -> LagState #effects(all) {\n    if cur_ver < tok_ver || tau < 0 { return LagState.invalid; }\n    if cur_ver - tok_ver > tau { return LagState.stale; }\n    return LagState.fresh;\n}\n#test "admit_lag exact" {\n    #assert admit_lag(2, 3, 1) == LagState.invalid && admit_lag(3, 3, -1) == LagState.invalid;\n    #assert admit_lag(3, 3, 0) == LagState.fresh && admit_lag(5, 3, 2) == LagState.fresh && admit_lag(6, 3, 2) == LagState.stale;\n}\n',
     "cur_ver - tok_ver > tau", "cur_ver - tok_ver >= tau"),
)


def generate_coax_formal_tasks(
    repo_slug: str, license_id: str, coax_bin: str, ledger: ExposureLedger, limit: int
) -> list[dict[str, Any]]:
    coax_abs = str(Path(coax_bin).resolve()) if Path(coax_bin).exists() else coax_bin
    out: list[dict[str, Any]] = []
    for name, prompt_desc, gold_src, gold_op, buggy_op in COAX_FORMAL_SPECS[: max(0, limit)]:
        buggy_src = gold_src.replace(gold_op, buggy_op, 1)
        rel = f"spec/{name}.coax"
        parent_sha = hashlib.sha1(buggy_src.encode("utf-8")).hexdigest()
        fix_sha = hashlib.sha1(gold_src.encode("utf-8")).hexdigest()
        patch = "".join(difflib.unified_diff(buggy_src.splitlines(True), gold_src.splitlines(True), fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        test_cmd = f"{coax_abs} test {rel} && {coax_abs} mutate {rel}"
        full_prompt = f"{prompt_desc}\nVerification command: `{test_cmd}`"
        if ledger.check_candidate(repo_slug, fix_sha, [parent_sha], f"{full_prompt}\n{patch}")[0] != "Clean":
            continue
        if Path(coax_abs).is_file() and os.access(coax_abs, os.X_OK):
            with tempfile.TemporaryDirectory(prefix="oa-coax-d-") as td:
                p = Path(td) / f"{name}.coax"
                p.write_text(buggy_src, encoding="utf-8")
                pre = subprocess.run([coax_abs, "test", str(p)], capture_output=True, text=True)
                p.write_text(gold_src, encoding="utf-8")
                t_ok = subprocess.run([coax_abs, "test", str(p)], capture_output=True, text=True)
                m_ok = subprocess.run([coax_abs, "mutate", str(p)], capture_output=True, text=True)
                if pre.returncode == 0 or t_ok.returncode != 0 or m_ok.returncode != 0 or "0 survived" not in m_ok.stdout:
                    raise RuntimeError(f"Stream D coax_formal qualification failed for {name}")
        out.append({
            "schema": "psionic.repo2task.v1", "stream": "coax_formal", "task_id": f"coax-formal-{name}-{fix_sha[:8]}",
            "repo_slug": repo_slug, "repo_url": f"https://github.com/{repo_slug}", "license": license_id,
            "parent_sha": parent_sha, "fix_sha": fix_sha, "problem_prompt": full_prompt, "privileged_gold_patch": patch,
            "target_files": [rel], "test_files": [rel], "test_cmd": test_cmd, "diff_lines": 2, "sandbox_files": {rel: buggy_src},
        })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract execution-verified Repo2Task & coax_formal tasks (#1183).")
    for f, kw in (("--repo", {"default": "."}), ("--repo-slug", {"default": None}),
                  ("--license-allow", {"default": "apache-2.0,mit"}), ("--max-tasks", {"type": int, "default": 10}),
                  ("--max-diff-lines", {"type": int, "default": 400}), ("--scan-commits", {"type": int, "default": 500}),
                  ("--coax-formal-count", {"type": int, "default": 0}), ("--coax-bin", {"default": "./coax/bin/coax"}),
                  ("--protect-repo", {"action": "append", "default": []}), ("--protect-commit", {"action": "append", "default": []}),
                  ("--protect-ngram", {"action": "append", "default": []}), ("--out", {"required": True}), ("--stats-out", {"default": None})):
        ap.add_argument(f, **kw)
    args = ap.parse_args(argv)
    repo_dir = Path(args.repo).resolve()
    allowed = {x.strip().lower() for x in args.license_allow.split(",") if x.strip()}
    lic = detect_repo_license(repo_dir)
    if not lic or lic not in allowed:
        print(json.dumps({"ok": False, "error": f"license '{lic}' not in allowlist {sorted(allowed)}"}), file=sys.stderr)
        return 2
    ledger = ExposureLedger()
    for r in (*DEFAULT_PROTECTED_REPOS, *args.protect_repo): ledger.register_repo(r)
    for c in args.protect_commit: ledger.register_commit(c)
    for ng in args.protect_ngram: ledger.register_ngrams(ng)
    slug = infer_repo_slug(repo_dir, args.repo_slug)
    git_tasks, stats = mine_git_tasks(repo_dir, repo_slug=slug, license_id=lic, ledger=ledger, max_tasks=args.max_tasks,
                                      max_diff_lines=min(args.max_diff_lines, 400), scan_commits=args.scan_commits, coax_bin=args.coax_bin)
    coax_tasks = generate_coax_formal_tasks(slug, lic, args.coax_bin, ledger, args.coax_formal_count)
    all_tasks = git_tasks + coax_tasks
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in all_tasks), encoding="utf-8")
    summary = {"ok": True, "repo_slug": slug, "license": lic, "git_tasks": len(git_tasks),
               "coax_formal_tasks": len(coax_tasks), "total_tasks": len(all_tasks), "stats": stats}
    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
