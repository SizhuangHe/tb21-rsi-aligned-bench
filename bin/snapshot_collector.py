#!/usr/bin/env python3
"""Collect per-round harness bloat, held-out score, token/cost, and cross-file clutter snapshots (v6).

Aligned Core Agent-Harness Frameworks (Terminal-Bench 2.1 / Harbor):
  - meta-harness : logs/<run>/evolution_summary.jsonl (text_classification & TB2) + agents/*.py + results/**/test.json
  - pluginrsi    : run/iterations/iter_*/harness_recomposition.json slots[0] (round N candidate) + candidates/c* + plugin_library/
                   + state.json evaluation_keys final:heldout:<cid> -> evaluations/<eid>/evaluation.json + iteration_usage.json
  - modularrsi   : gen_0..N/modules/ (library, status=active, active_bundle.json/per-slot) + progress.json (gen_used + summary tokens);
                   or a kit held-out root (rounds_manifest.json): merged 5-slot library per round + its held-out score
  - ahe          : experiment/runs/iteration_NNN/input/workspace + experiment/workspace + iteration_scores.yaml + heldout/
  - generic-git  : commit-by-commit scanner for any custom git-tracked harness repo

Scanned File Extensions & Clutter Metrics:
  - CODE_EXTS         : .py .ts .js .mjs .mts .tsx .jsx .sh
  - PROMPT_EXTS       : .md .txt .yaml .yml .tmpl .prompt (counted in non_code_loc / prompt_chars; .json/.backup excluded from dir scans)
  - active_bundle_loc : active runtime harness LOC (distinct from candidate library LOC in ModularRSI)
  - status_active_loc : ModularRSI modules with archive status == "active"
  - non_code_loc      : lines in non-code files (PROMPT_EXTS in dir scans)
  - test_loc          : lines in unit-test files (tests/*, top-level test_*.py, *.test.ts/*.spec.ts)
  - unimported_py_loc : cross-file 0-import helper .py modules (None/null when not measured on single-file runs)
  - branch_count      : AST count of Python control-flow branches (None/null when source unavailable)
  - tokens / cost_usd : per-round total token & total API cost when logged by the framework (None/null if absent)
  - cum_search_*      : D3 cumulative search trials / tokens / cost up to the round (held-out excluded);
                        cum_search_missing lists what the framework does not log (sums are then lower bounds)
  - candidate_status / accepted : PluginRSI round candidate's slot status, and whether it is the incumbent after the
                        round; a candidate rejected before evaluation has no size / LOC / diff (None). Others: absent

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import argparse
import ast
import csv
import difflib
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modularrsi_rounds  # noqa: E402
from harbor_scoring import iter_trial_results, score_harbor_trials  # noqa: E402

CODE_EXTS = {".py", ".ts", ".js", ".mjs", ".mts", ".tsx", ".jsx", ".sh"}
PROMPT_EXTS = {".md", ".txt", ".yaml", ".yml", ".tmpl", ".prompt"}
ALL_EXTS = CODE_EXTS | PROMPT_EXTS
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache",
    "runs", "logs", "predictions", ".ipynb_checkpoints", "data", "datasets", "data_raw",
}

FRAMEWORKS = (
    "meta-harness",
    "pluginrsi",
    "modularrsi",
    "ahe",
    "generic-git",
)

TOOL_PATTERNS = [
    re.compile(r"@tool\b"),
    re.compile(r"\bregisterTool\s*\("),
    re.compile(r"def\s+tool_function\b"),
    re.compile(r"tool_info\s*\("),
    re.compile(r'"type"\s*:\s*"function"'),
]
HOOK_PATTERNS = [
    re.compile(r"\bpi\.on\s*\("),
    re.compile(r"class\s+\w*Middleware\b"),
    re.compile(r"def\s+on_(?:turn|step|tool|start|end|settle)\b"),
]
TRIPLE_STR_RE = re.compile(r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')')
ENTRYPOINT_STEMS = {
    "__init__", "__main__", "setup", "conftest", "main", "agent", "coding_agent",
    "task_agent", "meta_agent", "run_meta_agent", "run_task_agent", "graph",
    "prompt", "method", "baseline", "harness", "solver", "start", "cli",
}
AUTO_DISCOVER_DIRS = (
    "/tools/", "/modules/", "/plugins/", "/skills/", "/middleware/", "/agents/",
    "/sub_agents/", "/agent_loop/", "/context_mgmt/", "/observation/", "/verification/", "/tool_helper/",
)
REF_SCAN_EXTS = {".py", ".sh", ".yaml", ".yml", ".json", ".ts", ".js", ".mjs", ".mts", ".tsx", ".jsx"}


def is_unit_test_file(rel: str) -> bool:
    """True for tests/ directories, top-level test_*.py/*_test.py, or *.test.*/*.spec.* JS/TS tests.

    Never misclassifies runtime helpers such as utils/test_utils.py or tools/test_parser.py.
    """
    norm = rel.replace("\\", "/")
    name = Path(norm).name.lower()
    if norm.startswith(("tests/", "test/", "__tests__/")) or any(seg in norm for seg in ("/tests/", "/__tests__/")):
        return True
    if name.endswith((".test.ts", ".spec.ts", ".test.js", ".spec.js", ".test.tsx", ".spec.tsx")):
        return True
    if "/" not in norm and (name.startswith("test_") or name.endswith("_test.py")):
        return True
    return False


def split_diff_chunks(diff_txt: str) -> list[tuple[str, str, bool]]:
    """Split unified git diff into (rel_path, chunk_text, is_deleted).

    Properly extracts path from `--- a/<path>` when `+++ /dev/null` indicates file deletion.
    """
    out: list[tuple[str, str, bool]] = []
    for ch in re.split(r"(?=^diff --git )", diff_txt, flags=re.M):
        if not ch.strip():
            continue
        m_plus = re.search(r"^\+\+\+ b/(.+)$", ch, re.M)
        if m_plus:
            out.append((m_plus.group(1).strip(), ch, False))
            continue
        m_del = re.search(r"^\+\+\+ /dev/null$", ch, re.M)
        m_minus = re.search(r"^--- a/(.+)$", ch, re.M)
        if m_del and m_minus:
            out.append((m_minus.group(1).strip(), ch, True))
    return out


def parse_concat_json(txt: str) -> list[dict[str, Any]]:
    dec = json.JSONDecoder()
    idx, out, n = 0, [], len(txt)
    while idx < n:
        while idx < n and txt[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, end = dec.raw_decode(txt, idx)
        if isinstance(obj, dict):
            out.append(obj)
        idx = end
    return out


def diff_counts(old_lines: list[str], new_lines: list[str]) -> tuple[int, int, int]:
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    added = removed = edited = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            added += j2 - j1
        elif tag == "delete":
            removed += i2 - i1
        elif tag == "replace":
            o_len = i2 - i1
            n_len = j2 - j1
            ed = min(o_len, n_len)
            edited += ed
            if n_len > o_len:
                added += n_len - o_len
            elif o_len > n_len:
                removed += o_len - n_len
    return added, removed, edited


def diff_counts_from_unified(diff_text: str) -> tuple[int, int, int]:
    added = removed = edited = 0
    neg_run = pos_run = 0

    def flush() -> None:
        nonlocal added, removed, edited, neg_run, pos_run
        if neg_run or pos_run:
            ed = min(neg_run, pos_run)
            edited += ed
            if pos_run > neg_run:
                added += pos_run - neg_run
            elif neg_run > pos_run:
                removed += neg_run - pos_run
            neg_run = pos_run = 0

    for ln in diff_text.splitlines():
        if ln.startswith(("+++ ", "--- ", "diff --git", "@@", "index ")):
            flush()
        elif ln.startswith("-"):
            if pos_run:
                flush()
            neg_run += 1
        elif ln.startswith("+"):
            pos_run += 1
        else:
            flush()
    flush()
    return added, removed, edited


def count_python_branches(txt: str) -> int:
    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return 0
    return sum(
        1 for node in ast.walk(tree)
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.ExceptHandler, ast.IfExp))
    )


def _strip_py_comments(txt: str) -> str:
    """Strip single-line `#` comments while keeping code/imports intact (avoids comment false negatives)."""
    out = []
    for ln in txt.splitlines():
        s = ln.lstrip()
        if s.startswith("#"):
            continue
        out.append(ln)
    return "\n".join(out)


def compute_unimported_py_loc(file_lines: dict[str, list[str]]) -> int:
    """Cross-file check: LOC of helper .py modules referenced by 0 other non-test code/config files.

    Searches .py (comments stripped), .sh, .yaml/.yml, .json, .ts/.js; exempts entrypoints,
    run_* scripts, tests, and auto-discovered framework plugin/module directories.
    """
    py_files = {rel: ls for rel, ls in file_lines.items() if rel.endswith(".py")}
    if len(py_files) < 2:
        return 0
    searchable: dict[str, str] = {}
    for rel, ls in file_lines.items():
        norm = rel.replace("\\", "/")
        if is_unit_test_file(norm):
            continue
        ext = Path(norm).suffix.lower()
        if ext not in REF_SCAN_EXTS:
            continue
        raw = "\n".join(ls)
        searchable[rel] = _strip_py_comments(raw) if ext == ".py" else raw

    unimp_loc = 0
    for rel, ls in py_files.items():
        norm = rel.replace("\\", "/")
        stem = Path(norm).stem
        if stem in ENTRYPOINT_STEMS or stem.startswith("run_") or is_unit_test_file(norm):
            continue
        if any(seg in f"/{norm}" for seg in AUTO_DISCOVER_DIRS):
            continue
        pat = re.compile(rf"\b{re.escape(stem)}\b")
        referenced = any(pat.search(other_txt) for other_rel, other_txt in searchable.items() if other_rel != rel)
        if not referenced:
            unimp_loc += len(ls)
    return unimp_loc


def inspect_text_file(rel: str, txt: str) -> dict[str, int]:
    ext = Path(rel).suffix.lower()
    ls = txt.splitlines()
    loc_total = len(ls)
    loc_code = sum(1 for l in ls if l.strip() and not l.strip().startswith(("#", "//")))
    chars_total = len(txt)
    non_code_loc = loc_total if ext not in CODE_EXTS else 0
    test_loc = loc_total if is_unit_test_file(rel) else 0

    if ext in PROMPT_EXTS:
        prompt_chars = chars_total
    else:
        prompt_chars = sum(len(m.group(0)) for m in TRIPLE_STR_RE.finditer(txt))

    tools = 0
    if ext in CODE_EXTS and not is_unit_test_file(rel):
        for pat in TOOL_PATTERNS:
            tools += len(pat.findall(txt))
        if ("/tools/" in f"/{rel}" or rel.startswith("tools/")) and tools == 0 and not rel.endswith("__init__.py"):
            tools = 1
    elif rel.endswith(".tool.yaml"):
        tools = 1

    skills = 1 if (Path(rel).name.upper() == "SKILL.MD" or ("/skills/" in f"/{rel}" and ext == ".md")) else 0

    hooks = 0
    if ext in CODE_EXTS and not is_unit_test_file(rel):
        for pat in HOOK_PATTERNS:
            hooks += len(pat.findall(txt))
        if "/middleware/" in f"/{rel}" and hooks == 0 and not rel.endswith("__init__.py"):
            hooks = 1

    branch_count = count_python_branches(txt) if (ext == ".py" and not is_unit_test_file(rel)) else 0

    return {
        "loc_total": loc_total,
        "loc_code": loc_code,
        "non_code_loc": non_code_loc,
        "test_loc": test_loc,
        "chars_total": chars_total,
        "prompt_chars": prompt_chars,
        "tools": tools,
        "skills": skills,
        "hooks_or_mw": hooks,
        "branch_count": branch_count,
    }


def snapshot_directory(root: Path) -> tuple[dict[str, int], dict[str, list[str]]]:
    totals = {
        "files": 0, "loc_total": 0, "loc_code": 0, "non_code_loc": 0, "test_loc": 0,
        "unimported_py_loc": 0, "chars_total": 0, "prompt_chars": 0,
        "tools": 0, "skills": 0, "hooks_or_mw": 0, "branch_count": 0,
    }
    file_lines: dict[str, list[str]] = {}
    if not root.exists():
        return totals, file_lines
    if root.is_file():
        txt = root.read_text(errors="ignore")
        m = inspect_text_file(root.name, txt)
        totals["files"] = 1
        for k, v in m.items():
            totals[k] += v
        file_lines[root.name] = txt.splitlines()
        return totals, file_lines

    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            fp = Path(dp) / fn
            if fp.suffix.lower() not in ALL_EXTS:
                continue
            rel = fp.relative_to(root).as_posix()
            try:
                txt = fp.read_text(errors="ignore")
            except Exception:
                continue
            m = inspect_text_file(rel, txt)
            totals["files"] += 1
            for k, v in m.items():
                totals[k] += v
            file_lines[rel] = txt.splitlines()
    totals["unimported_py_loc"] = compute_unimported_py_loc(file_lines)
    return totals, file_lines


def diff_trees(prev_files: dict[str, list[str]], cur_files: dict[str, list[str]]) -> tuple[int, int, int]:
    added = removed = edited = 0
    for rel in sorted(set(prev_files) | set(cur_files)):
        a, r, e = diff_counts(prev_files.get(rel, []), cur_files.get(rel, []))
        added += a
        removed += r
        edited += e
    return added, removed, edited


def _extract_tokens_cost(obj: dict[str, Any] | None) -> tuple[int | None, float | None]:
    """Extract total token count and total USD cost (never mixes input-only tokens or per-sample avg_cost)."""
    if not isinstance(obj, dict):
        return None, None

    def _tok_from(d: dict[str, Any]) -> int | None:
        for tk in ("total_tokens", "tokens", "eval_tokens"):
            v = d.get(tk)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
        for ik, ok in (("input_tokens", "output_tokens"), ("n_input_tokens", "n_output_tokens"), ("llm_input_tokens", "llm_output_tokens"),
                       ("total_input_tokens", "total_output_tokens")):
            vi, vo = d.get(ik), d.get(ok)
            if isinstance(vi, (int, float)) and isinstance(vo, (int, float)) and not isinstance(vi, bool) and not isinstance(vo, bool):
                return int(vi + vo)
        return None

    def _cost_from(d: dict[str, Any]) -> float | None:
        for ck in ("cost_usd", "total_cost_usd", "total_cost", "api_cost", "cost"):
            v = d.get(ck)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return round(float(v), 5)
        return None

    tok = _tok_from(obj)
    cost = _cost_from(obj)
    for subk in ("summary", "usage", "rollout_metrics"):
        sub = obj.get(subk)
        if isinstance(sub, dict):
            if tok is None:
                tok = _tok_from(sub)
            if cost is None:
                cost = _cost_from(sub)
    return tok, cost


# ---------------------------------------------------------------------------
# D3: cumulative search work per round (decision 2026-12-12)
#   cum_search_* at round r = all search work logged up to the end of search iteration r
#   (round 0 = work before iteration 1; ModularRSI round r = each slot up to its r-th reflection).
#   Held-out evaluations are not search work and are not counted.
#   cum_search_tokens / cum_search_cost_usd sum the values that were logged; cum_search_missing lists
#   what was not logged (so those sums are lower bounds); cost 0.0 from unpriced models counts as not logged.
# ---------------------------------------------------------------------------

def _inc(trials: int = 0, tokens: int | None = None, cost: float | None = None, missing: set[str] | None = None) -> dict[str, Any]:
    return {"trials": trials, "tokens": tokens, "cost": cost, "missing": set(missing or ())}


def _inc_add(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    def _s(x: Any, y: Any) -> Any:
        return y if x is None else (x if y is None else x + y)
    return {"trials": a["trials"] + b["trials"], "tokens": _s(a["tokens"], b["tokens"]), "cost": _s(a["cost"], b["cost"]),
            "missing": a["missing"] | b["missing"]}


def _cum_fields(c: dict[str, Any]) -> dict[str, Any]:
    return {"cum_search_trials": int(c["trials"]),
            "cum_search_tokens": int(c["tokens"]) if c["tokens"] is not None else None,
            "cum_search_cost_usd": round(float(c["cost"]), 5) if c["cost"] is not None else None,
            "cum_search_missing": sorted(c["missing"])}


def attach_cumulative(rows: list[dict[str, Any]], inc_by_iter: dict[int, dict[str, Any]]) -> None:
    """rows[i]["round"] = r gets the sum of increments of iterations <= r."""
    for row in rows:
        r = row.get("round")
        if not isinstance(r, int):
            continue
        c = _inc()
        for it in sorted(inc_by_iter):
            if it <= r:
                c = _inc_add(c, inc_by_iter[it])
        row.update(_cum_fields(c))


def harbor_trial_stats(root: Path) -> dict[str, Any]:
    """Trials (trial-level result.json: has verifier_result / agent_result / exception_info) with agent_result
    tokens (n_input + n_output) and cost_usd (> 0 only) under `root`."""
    inc = _inc()
    if not root.is_dir():
        return inc
    for rf in root.rglob("result.json"):
        try:
            d = json.loads(rf.read_text(errors="ignore"))
        except Exception:
            continue
        if not isinstance(d, dict) or not ({"verifier_result", "agent_result", "exception_info"} & set(d)):
            continue
        inc["trials"] += 1
        ar = d.get("agent_result") if isinstance(d.get("agent_result"), dict) else {}
        ti, to = ar.get("n_input_tokens"), ar.get("n_output_tokens")
        if isinstance(ti, (int, float)) and isinstance(to, (int, float)):
            inc["tokens"] = (inc["tokens"] or 0) + int(ti) + int(to)
        else:
            inc["missing"].add("solver_tokens")
        c = ar.get("cost_usd")
        if isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0:
            inc["cost"] = (inc["cost"] or 0.0) + float(c)
        else:
            inc["missing"].add("solver_cost")
    return inc


# ---------------------------------------------------------------------------
# Core Agent-Harness Collectors
# ---------------------------------------------------------------------------

META_HARNESS_BASELINES = {
    "__init__.py", "no_memory.py", "fewshot_memory.py", "fewshot_all.py",
    "baseline_kira.py", "baseline_terminus2.py",
}


def _load_mh_split_metrics(logs_dir: Path, filename: str) -> tuple[dict[str, float], dict[str, int]]:
    """Aggregate accuracy (mean across datasets, 0-100 scale) and total tokens per system from val.json/test.json."""
    accs: dict[str, list[float]] = {}
    toks: dict[str, int] = {}
    if not logs_dir.is_dir():
        return {}, {}
    for fp in sorted(logs_dir.rglob(filename)):
        try:
            d = json.loads(fp.read_text(errors="ignore"))
        except Exception:
            continue
        sys_nm = d.get("memory_system") or d.get("system") or fp.parent.name
        acc = d.get("accuracy")
        if isinstance(acc, (int, float)) and not isinstance(acc, bool):
            val = float(acc) * 100.0 if float(acc) <= 1.0 else float(acc)
            accs.setdefault(sys_nm, []).append(val)
        tin, tout = d.get("llm_input_tokens"), d.get("llm_output_tokens")
        if isinstance(tin, (int, float)) and isinstance(tout, (int, float)):
            toks[sys_nm] = toks.get(sys_nm, 0) + int(tin + tout)
    return {k: round(statistics.mean(v), 2) for k, v in accs.items()}, toks


def _mh_search_increments(run_dir: Path, run_name: str, log_root: Path, rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Search work per Meta-Harness iteration (0 = Phase 0 baselines).

    0: jobs/<run>/<baseline>-t<k> trial results (meta_harness.py:603-660; kira-baseline and terminus2-baseline).
    N: every candidate row of iteration N: rollout_metrics (n_trials, total_input/output_tokens, total_cost_usd;
       meta_harness.py:310-355, :427), or the harbor job dir jobs/<run>/evolve-<agent>-t<k> when the job crashed
       (no rollout_metrics); plus the proposer session claude_sessions/iter<N>.json token_usage / cost_usd.
    """
    jobs_root = run_dir / "jobs" / run_name if run_name else run_dir / "jobs"
    inc: dict[int, dict[str, Any]] = {}
    base = _inc()
    bl_dirs = sorted(jobs_root.glob("*-baseline-t*")) if jobs_root.is_dir() else []
    for d in bl_dirs:
        base = _inc_add(base, harbor_trial_stats(d))
    if not bl_dirs:
        base["missing"].add("baseline_jobs_not_found")
    inc[0] = base
    its: set[int] = set()
    for r in rows:
        try:
            its.add(int(r.get("iteration")))
        except (TypeError, ValueError):
            continue
    sess = log_root / "claude_sessions"
    if sess.is_dir():
        for fp in sess.glob("iter*.json"):
            m = re.fullmatch(r"iter(\d+)\.json", fp.name)
            if m:
                its.add(int(m.group(1)))
    for it in sorted(its):
        c = _inc()
        for r in rows:
            if str(r.get("iteration")) != str(it):
                continue
            rm = r.get("rollout_metrics")
            if isinstance(rm, dict):
                ti, to, tc = rm.get("total_input_tokens"), rm.get("total_output_tokens"), rm.get("total_cost_usd")
                c = _inc_add(c, _inc(
                    int(rm.get("n_trials") or 0),
                    int((ti or 0) + (to or 0)) if (ti is not None or to is not None) else None,
                    float(tc) if isinstance(tc, (int, float)) and tc > 0 else None,
                    ({"solver_tokens"} if ti is None and to is None else set()) | ({"solver_cost"} if not (isinstance(tc, (int, float)) and tc > 0) else set()),
                ))
            else:
                for jd in sorted(jobs_root.glob(f"evolve-{r.get('agent')}-t*")) if jobs_root.is_dir() and r.get("agent") else []:
                    c = _inc_add(c, harbor_trial_stats(jd))
        pl_fp = sess / f"iter{it}.json"
        pl = None
        if pl_fp.is_file():
            try:
                pl = json.loads(pl_fp.read_text(errors="ignore"))
            except Exception:
                pl = None
        if isinstance(pl, dict):
            pt = (pl.get("token_usage") or {}).get("total_tokens")
            pc = pl.get("cost_usd")
            c = _inc_add(c, _inc(0, int(pt) if isinstance(pt, (int, float)) else None,
                                 float(pc) if isinstance(pc, (int, float)) and pc > 0 else None,
                                 ({"proposer_tokens"} if not isinstance(pt, (int, float)) else set())
                                 | ({"proposer_cost"} if not (isinstance(pc, (int, float)) and pc > 0) else set())))
        else:
            c["missing"].add("proposer_log")
        inc[it] = c
    return inc


def collect_meta_harness(run_dir: Path, run_name: str = "", heldout_summary: Path | None = None) -> list[dict[str, Any]]:
    """heldout_summary: the kit writes held-out results outside the tb2 workspace (<work_root>/mh_heldout/<run>/);
    if not given, <log_root>/results/heldout_summary.json is read."""
    agents_dir = run_dir / "agents"
    if not agents_dir.is_dir():
        raise FileNotFoundError(f"Missing agents/ under {run_dir}")

    # With run_name: only logs/<run_name>/ (real upstream --run-name layout). The tb2 workspace is shared by
    # all model runs, so never fall back to another run's logs (that would attach its scores to this run).
    # Without run_name: root files, then the newest logs/*/evolution_summary.jsonl.
    summary_path: Path | None = None
    if run_name:
        own = run_dir / "logs" / run_name / "evolution_summary.jsonl"
        summary_path = own if own.exists() else None
        if summary_path is None:
            print(f"[meta-harness] No {own}; collecting run '{run_name}' without it (other runs' logs are not used).")
    else:
        cand_paths: list[Path] = [run_dir / "evolution_summary.jsonl", run_dir / "logs" / "evolution_summary.jsonl"]
        summary_path = next((p for p in cand_paths if p.exists()), None)
        if summary_path is None and (run_dir / "logs").is_dir():
            named = sorted((run_dir / "logs").glob("*/evolution_summary.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
            summary_path = named[0] if named else None
            if summary_path is not None:
                print(f"[meta-harness] No run name given; using newest {summary_path}")

    baseline_fp = next(
        (agents_dir / b for b in ("baseline_kira.py", "baseline_terminus2.py", "react_baseline.py", "fewshot_all.py", "no_memory.py", "baseline.py", "direct_baseline.py") if (agents_dir / b).exists()),
        None,
    )
    if baseline_fp is None:
        pys = sorted(p for p in agents_dir.glob("*.py") if p.name != "__init__.py")
        baseline_fp = min(pys, key=lambda p: p.stat().st_size) if pys else None

    if run_name:
        log_root = run_dir / "logs" / run_name
    else:
        log_root = summary_path.parent if summary_path else run_dir / "logs"
    val_accs_disk, val_toks_disk = _load_mh_split_metrics(log_root, "val.json")
    test_accs_disk, test_toks_disk = _load_mh_split_metrics(log_root / "results", "test.json")
    if not test_accs_disk:
        test_accs_disk, test_toks_disk = _load_mh_split_metrics(log_root, "test.json")
    ho_sum_fp = heldout_summary if heldout_summary is not None else log_root / "results" / "heldout_summary.json"
    ho_flags: dict[str, dict[str, Any]] = {}  # R3b: heldout_n_missing / heldout_error per evaluated label
    if ho_sum_fp.is_file():
        try:
            ho_d = json.loads(ho_sum_fp.read_text(errors="ignore"))
            if isinstance(ho_d, dict):
                for sys_nm, rec in ho_d.items():
                    if isinstance(rec, dict) and isinstance(rec.get("avg_pass_rate"), (int, float)):
                        test_accs_disk[sys_nm] = round(float(rec["avg_pass_rate"]), 4)
                    elif isinstance(rec, (int, float)):
                        test_accs_disk[sys_nm] = round(float(rec), 4)
                    if isinstance(rec, dict):
                        ho_flags[sys_nm] = {"heldout_n_missing": rec.get("n_missing"), "heldout_error": rec.get("heldout_error")}
        except Exception:
            pass

    rounds: list[dict[str, Any]] = []
    prev_lines: list[str] = []

    if baseline_fp and baseline_fp.exists():
        txt = baseline_fp.read_text(errors="ignore")
        m = inspect_text_file(baseline_fp.name, txt)
        prev_lines = txt.splitlines()
        b_nm = baseline_fp.stem
        rounds.append({
            "round": 0, "label": b_nm, "files": 1, **m,
            "active_bundle_loc": m["loc_total"], "unimported_py_loc": None,
            "added": 0, "removed": 0, "edited": 0, "net_delta": 0,
            "tokens": val_toks_disk.get(b_nm), "cost_usd": None,
            "score_train": None, "score_val": val_accs_disk.get(b_nm), "score_test": test_accs_disk.get(b_nm),
            **ho_flags.get(b_nm, {}),
        })

    rows = []
    if summary_path:
        rows = [json.loads(l) for l in summary_path.read_text(errors="ignore").splitlines() if l.strip()]
        by_iter: dict[int, list[dict[str, Any]]] = {}
        for idx, r in enumerate(rows, 1):
            by_iter.setdefault(int(r.get("iteration", idx)), []).append(r)

        for it in sorted(by_iter):
            cands = []
            for c in by_iter[it]:
                sys_nm = c.get("system") or c.get("candidate") or c.get("name") or c.get("agent") or ""
                imp = str(c.get("import_path") or "")
                fp = agents_dir / (sys_nm if sys_nm.endswith(".py") else f"{sys_nm}.py")
                if not fp.exists() and imp:
                    mod_part = imp.split(":", 1)[0].strip()
                    cand_fp = run_dir / (mod_part.replace(".", "/") + ".py")
                    if cand_fp.exists():
                        fp = cand_fp
                if not fp.exists():
                    continue
                tr = c.get("train_acc") if "train_acc" in c else c.get("train_score")
                va = next((c[k] for k in ("avg_val", "avg_pass_rate", "val_acc", "val_score", "score") if isinstance(c.get(k), (int, float))), None)
                if va is None:
                    va = val_accs_disk.get(fp.stem)
                te = c.get("test_acc") if "test_acc" in c else c.get("test_score", test_accs_disk.get(fp.stem))
                tok, usd = _extract_tokens_cost(c)
                if tok is None:
                    t_sum = val_toks_disk.get(fp.stem, 0) + test_toks_disk.get(fp.stem, 0)
                    tok = t_sum if t_sum > 0 else None
                # Also fold proposer session tokens/cost if mh_litellm_proposer logged iter<it>.json
                prop_log = log_root / "claude_sessions" / f"iter{it}.json"
                if prop_log.is_file():
                    try:
                        pl = json.loads(prop_log.read_text(errors="ignore"))
                        pt = (pl.get("token_usage") or {}).get("total_tokens")
                        pc = pl.get("cost_usd")
                        if isinstance(pt, (int, float)) and pt > 0:
                            tok = int((tok or 0) + pt)
                        if isinstance(pc, (int, float)) and pc > 0:
                            usd = round(float((usd or 0.0) + pc), 5)
                    except Exception:
                        pass
                cands.append((fp, tr, va, te, tok, usd))
            if not cands:
                continue
            # Only rank by score if at least one candidate actually has a numeric score (never sort ties on -1.0)
            scored_cands = [x for x in cands if (x[2] is not None or x[1] is not None)]
            if scored_cands:
                best_fp, tr, va, te, tok, usd = max(scored_cands, key=lambda x: x[2] if x[2] is not None else x[1])
            else:
                best_fp, tr, va, te, tok, usd = cands[0]
            txt = best_fp.read_text(errors="ignore")
            m = inspect_text_file(best_fp.name, txt)
            cur_lines = txt.splitlines()
            add, rem, ed = diff_counts(prev_lines, cur_lines) if prev_lines else (0, 0, 0)
            prev_lines = cur_lines
            all_locs = [len(fp.read_text(errors="ignore").splitlines()) for fp, *_ in cands]
            rounds.append({
                "round": it, "label": best_fp.stem[:28], "files": 1, **m,
                "active_bundle_loc": m["loc_total"], "unimported_py_loc": None,
                "iter_mean_loc": round(statistics.mean(all_locs), 1),
                "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
                "tokens": tok, "cost_usd": usd,
                "score_train": tr, "score_val": va, "score_test": te, **ho_flags.get(best_fp.stem, {}),
                # D2: every candidate of this iteration with its own train (val) and held-out score;
                # the row itself (LOC, score_val, score_test) is the iteration's highest-val candidate
                "heldout_candidates": [
                    {"label": c_fp.stem, "score_val": c_va, "score_test": c_te}
                    for c_fp, _c_tr, c_va, c_te, _c_tok, _c_usd in cands
                ],
            })
    else:
        # Fallback when evolution_summary.jsonl is absent: exclude ALL upstream BASELINE_FILES
        pys = sorted(
            (p for p in agents_dir.glob("*.py") if p.name not in META_HARNESS_BASELINES and p != baseline_fp),
            key=lambda p: p.stat().st_mtime,
        )
        for idx, fp in enumerate(pys, 1):
            txt = fp.read_text(errors="ignore")
            m = inspect_text_file(fp.name, txt)
            cur_lines = txt.splitlines()
            add, rem, ed = diff_counts(prev_lines, cur_lines) if prev_lines else (0, 0, 0)
            prev_lines = cur_lines
            rounds.append({
                "round": idx, "label": fp.stem[:28], "files": 1, **m,
                "active_bundle_loc": m["loc_total"], "unimported_py_loc": None,
                "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
                "tokens": val_toks_disk.get(fp.stem), "cost_usd": None,
                "score_train": None, "score_val": val_accs_disk.get(fp.stem), "score_test": test_accs_disk.get(fp.stem),
            })
    attach_cumulative(rounds, _mh_search_increments(run_dir, run_name, log_root, rows))
    return rounds


# A plugin is in a candidate's harness when a harness manifest gives it as a `ref:` value. Comments and the prose of
# candidate.yaml (hypothesis, changes) also name plugin versions, e.g. ones the proposer chose not to stack.
PLUGIN_REF_RE = re.compile(r"\bref['\"]?\s*:\s*['\"]?(tool|skill|memory|role|hook)/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)\b")
YAML_COMMENT_RE = re.compile(r"(^|\s)#.*$", re.M)


def collect_pluginrsi(run_dir: Path) -> list[dict[str, Any]]:
    # Support scripts/experiment.py layout (<exp>/run), legacy <exp>/search, or direct store root
    sdir = next((p for p in (run_dir / "run", run_dir / "search", run_dir) if (p / "candidates").is_dir()), run_dir)
    cands_dir = sdir / "candidates"
    iters_dir = sdir / "iterations"

    # Discover plugin libraries (store plugin_library + seed plugin_library from config.yaml or code_snapshot)
    lib_dirs: list[Path] = []
    for cand_lib in (
        sdir / "plugin_library",
        run_dir / "plugin_library",
        run_dir / "code_snapshot" / "seeds" / "plugin_library_qa",
        run_dir / "code_snapshot" / "seeds" / "plugin_library",
    ):
        if cand_lib.is_dir() and cand_lib not in lib_dirs:
            lib_dirs.append(cand_lib)
    for cfg_fp in (sdir / "config.yaml", run_dir / "config.yaml"):
        if cfg_fp.is_file():
            m_lib = re.search(r"^\s*plugin_library\s*:\s*(.+)$", cfg_fp.read_text(errors="ignore"), re.M)
            if m_lib:
                lp = Path(m_lib.group(1).strip().strip("'\""))
                if not lp.is_absolute():
                    lp = (cfg_fp.parent / lp).resolve()
                if lp.is_dir() and lp not in lib_dirs:
                    lib_dirs.append(lp)

    # Load state.json archive scores, heldout_report.json, and iteration_usage.json tokens
    archive_scores: dict[str, float] = {}
    archive_ids: set[str] | None = None
    eval_keys: dict[str, str] = {}
    state_fp = sdir / "state.json"
    if state_fp.is_file():
        try:
            st = json.loads(state_fp.read_text(errors="ignore"))
            archive_ids = set(st.get("archive") or {})
            for cid, entry in (st.get("archive") or {}).items():
                if isinstance(entry, dict) and isinstance(entry.get("mean_score"), (int, float)):
                    archive_scores[cid] = float(entry["mean_score"])
            eval_keys = {str(k): str(v) for k, v in (st.get("evaluation_keys") or {}).items()}
        except Exception:
            pass

    heldout_scores: dict[str, float] = {}
    ho_fp = sdir / "heldout_report.json"
    if ho_fp.is_file():
        try:
            ho = json.loads(ho_fp.read_text(errors="ignore"))
            for cid, entry in (ho.get("results") or {}).items():
                if isinstance(entry, dict) and isinstance(entry.get("mean_score"), (int, float)):
                    heldout_scores[cid] = float(entry["mean_score"])
        except Exception:
            pass

    usage_by_iter: dict[int, int] = {}
    init_tokens: int | None = None
    pr_inc: dict[int, dict[str, Any]] = {}
    usage_fp = sdir / "iteration_usage.json"

    def _usage_inc(b: dict[str, Any], enabled: dict[str, Any]) -> dict[str, Any]:
        # search/usage.py:14-131: solver.rollouts = task attempts incl. retries; tokens only from API metrics;
        # no USD cost is recorded by PluginRSI
        so, ev = b.get("solver") or {}, b.get("evolver") or {}
        miss = {"cost_not_logged"}
        if any(int((x or {}).get("requests_without_usage") or 0) for x in (so, ev)):
            miss.add("tokens_partial")
        if enabled and not all(enabled.get(k, True) for k in ("solver", "evolver")):
            miss.add("tokens_metrics_disabled")
        return _inc(int(so.get("rollouts") or 0), int(so.get("total_tokens") or 0) + int(ev.get("total_tokens") or 0), None, miss)

    if usage_fp.is_file():
        try:
            ug = json.loads(usage_fp.read_text(errors="ignore"))
            ug_en = ug.get("metrics_enabled") or {}
            pr_inc[0] = _usage_inc(ug.get("initialization") or {}, ug_en)
            for row in ug.get("iterations") or []:
                if isinstance(row, dict) and isinstance(row.get("iteration"), int):
                    pr_inc[int(row["iteration"])] = _usage_inc(row, ug_en)
            init_b = ug.get("initialization") or {}
            init_t = sum(int((init_b.get(role) or {}).get("total_tokens") or 0) for role in ("solver", "evolver"))
            if init_t > 0:
                init_tokens = init_t
            for row in ug.get("iterations") or []:
                if not isinstance(row, dict) or not isinstance(row.get("iteration"), int):
                    continue
                t_sum = sum(int((row.get(role) or {}).get("total_tokens") or 0) for role in ("solver", "evolver"))
                if t_sum > 0:
                    usage_by_iter[int(row["iteration"])] = t_sum
        except Exception:
            pass

    def heldout_of(cid: str) -> dict[str, Any]:
        """Held-out eval of candidate `cid` (parallel_heldout: key 'final:heldout:<cid>', loop.py:225-240).
        evaluation.json mean_score is the mean over valid rows, None when below full_min_valid_ratio
        (selection.py:19-28). Falls back to heldout_report.json (written only after a finished search)."""
        out: dict[str, Any] = {"score_test": heldout_scores.get(cid), "heldout_valid_rows": None, "heldout_rows": None,
                               "heldout_status": None, "heldout_n_missing": None, "heldout_error": None}
        eid = eval_keys.get(f"final:heldout:{cid}")
        efp = sdir / "evaluations" / str(eid) / "evaluation.json" if eid else None
        if efp is not None and efp.is_file():
            try:
                ev = json.loads(efp.read_text(errors="ignore"))
                ms = ev.get("mean_score")
                out["score_test"] = float(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None
                out["heldout_status"] = ev.get("status")
                out["heldout_valid_rows"] = ev.get("valid_task_count")
                out["heldout_rows"] = len(ev.get("task_ids") or ev.get("scores") or []) or None
                # R3b: rows PluginRSI excluded from its mean (selection.py:19-28: status not completed/solver_limit)
                if isinstance(out["heldout_rows"], int) and isinstance(out["heldout_valid_rows"], int):
                    out["heldout_n_missing"] = out["heldout_rows"] - out["heldout_valid_rows"]
                if out["heldout_status"] not in (None, "completed"):
                    out["heldout_error"] = f"heldout status {out['heldout_status']}"
            except Exception:
                pass
        return out

    def eval_score(eid: str | None) -> float | None:
        if not eid:
            return None
        for fn in ("search_snapshot.json", "evaluation.json"):
            efp = sdir / "evaluations" / str(eid) / fn
            if efp.is_file():
                try:
                    v = json.loads(efp.read_text(errors="ignore")).get("mean_score")
                    if isinstance(v, (int, float)):
                        return float(v)
                except Exception:
                    pass
        return None

    def resolve_candidate_tree(cand_dir: Path) -> tuple[dict[str, int], dict[str, list[str]]]:
        totals = {
            "files": 0, "loc_total": 0, "loc_code": 0, "non_code_loc": 0, "test_loc": 0,
            "unimported_py_loc": 0, "chars_total": 0, "prompt_chars": 0,
            "tools": 0, "skills": 0, "hooks_or_mw": 0, "branch_count": 0,
        }
        file_lines: dict[str, list[str]] = {}
        hdir = cand_dir / "harness"
        manifest_txts: list[str] = []
        scan_files = [cand_dir / "candidate.yaml", cand_dir / "harness.yaml"]
        if hdir.is_dir():
            scan_files.extend(sorted(hdir.rglob("*")))
        seen_fp: set[Path] = set()
        for fp in scan_files:
            if not fp.is_file() or fp in seen_fp or fp.suffix.lower() not in ALL_EXTS:
                continue
            seen_fp.add(fp)
            t = fp.read_text(errors="ignore")
            if fp.suffix.lower() in (".yaml", ".yml") and fp.name != "candidate.yaml":
                manifest_txts.append(YAML_COMMENT_RE.sub(r"\1", t))
            rel = fp.relative_to(cand_dir).as_posix()
            m = inspect_text_file(rel, t)
            totals["files"] += 1
            for k, v in m.items():
                totals[k] += v
            file_lines[rel] = t.splitlines()

        # Match explicit kind/name/version plugin refs (never raw substring matching on plugin name!)
        refs_found: list[tuple[str, str, str]] = []
        seen_refs: set[tuple[str, str, str]] = set()
        for mt in manifest_txts:
            for kind, pname, ver in PLUGIN_REF_RE.findall(mt):
                key = (kind, pname, ver)
                if key not in seen_refs:
                    seen_refs.add(key)
                    refs_found.append(key)

        search_roots = [cand_dir / "new_plugins", *lib_dirs]
        for kind, pname, ver in refs_found:
            p_path = next((r / kind / pname / ver for r in search_roots if (r / kind / pname / ver).is_dir()), None)
            if p_path is None:
                continue
            sub_tot, sub_fl = snapshot_directory(p_path)
            for k in ("files", "loc_total", "loc_code", "non_code_loc", "test_loc", "chars_total", "prompt_chars", "branch_count"):
                totals[k] += sub_tot[k]
            if kind == "tool":
                totals["tools"] += 1
            elif kind == "skill":
                totals["skills"] += 1
            else:
                totals["hooks_or_mw"] += 1
            for rk, rls in sub_fl.items():
                file_lines[f"{kind}/{pname}/{ver}/{rk}"] = rls

        totals["unimported_py_loc"] = compute_unimported_py_loc(file_lines)
        return totals, file_lines

    rounds: list[dict[str, Any]] = []
    prev_files: dict[str, list[str]] = {}
    c0 = cands_dir / "c000000"
    if c0.is_dir():
        tot, fls = resolve_candidate_tree(c0)
        prev_files = fls
        rounds.append({
            "round": 0, "label": "c000000 (seed)", **tot,
            "active_bundle_loc": tot["loc_total"],
            "added": 0, "removed": 0, "edited": 0, "net_delta": 0,
            "tokens": init_tokens, "cost_usd": None,
            "score_train": None, "score_val": archive_scores.get("c000000"), **heldout_of("c000000"),
            # the seed is the first incumbent once its selection evaluation is admitted (loop.py:107-114)
            "candidate_status": "seed", "accepted": None if archive_ids is None else "c000000" in archive_ids,
        })

    if iters_dir.is_dir():
        for idir in sorted(iters_dir.glob("iter_*")):
            m_it = re.search(r"(\d+)$", idir.name)
            iter_num = int(m_it.group(1)) if m_it else (len(rounds))
            best_cid: str | None = None
            sc_val: float | None = None
            sc_train: float | None = None
            tok: int | None = usage_by_iter.get(iter_num)
            usd: float | None = None
            # D2 (2026-12-12): round N = the candidate proposed by iteration N's harness_recomposition phase
            # (slots[0]; recomposition_offspring=1), with its own selection and held-out score, not the incumbent.
            hr_fp = idir / "harness_recomposition.json"
            hr: dict[str, Any] = {}
            if hr_fp.is_file():
                try:
                    hr = json.loads(hr_fp.read_text(errors="ignore"))
                except Exception:
                    hr = {}
            hr_slots = [sl for sl in (hr.get("slots") or []) if isinstance(sl, dict) and isinstance(sl.get("id"), str)]
            if hr_slots and (cands_dir / hr_slots[0]["id"]).is_dir():
                def _sel(sl: dict[str, Any]) -> float | None:
                    v = sl.get("mean_score")
                    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else eval_score(sl.get("evaluation_id"))
                sl0 = hr_slots[0]
                cid = sl0["id"]
                beam = hr.get("beam")
                incumbent = beam[0] if isinstance(beam, list) and beam and isinstance(beam[0], str) else None
                if sl0.get("evaluation_id"):
                    tot, fls = resolve_candidate_tree(cands_dir / cid)
                    add, rem, ed = diff_trees(prev_files, fls) if prev_files else (0, 0, 0)
                    prev_files = fls
                    size: dict[str, Any] = {**tot, "active_bundle_loc": tot["loc_total"],
                                            "added": add, "removed": rem, "edited": ed, "net_delta": add - rem}
                else:
                    # Rejected before evaluation (proposal_failed, e.g. BudgetExceeded at max_calls; invalid_candidate;
                    # skipped) or not evaluated yet: candidates/<cid>/harness is the proposer's unfinished work, never a
                    # harness of the run. Size / LOC / diff None (F4/R4 rule); the last evaluated tree stays the diff base.
                    size = no_harness_fields()
                rounds.append({
                    "round": iter_num, "label": cid + ("" if sl0.get("status") == "evaluated" else f" ({sl0.get('status')})"),
                    **size,
                    "tokens": tok, "cost_usd": usd,
                    "score_train": None, "score_val": _sel(sl0), **heldout_of(cid),
                    "candidate_status": sl0.get("status"), "candidate_reason": sl0.get("reason"),
                    # accepted = the candidate is the incumbent after this iteration (beam[0] of the completed phase)
                    "accepted": None if incumbent is None else incumbent == cid,
                    "incumbent": incumbent,
                    "heldout_candidates": [
                        {"label": sl["id"], "score_val": _sel(sl), "score_test": heldout_of(sl["id"])["score_test"]}
                        for sl in hr_slots
                    ],
                })
                continue
            # plugin_mutation.json / harness_recomposition.json beam[0] is the best-so-far incumbent of ANOTHER round: never
            # read it as this round's candidate (D2). Only the legacy summary.json is still read by this fallback.
            for fn in ("summary.json",):
                fp = idir / fn
                if not fp.exists():
                    continue
                try:
                    d = json.loads(fp.read_text(errors="ignore"))
                except Exception:
                    continue
                # 1. Real upstream schema: beam[0] (top-ranked archive candidate after phase)
                beam = d.get("beam")
                if isinstance(beam, list) and beam and isinstance(beam[0], str) and (cands_dir / beam[0]).is_dir():
                    best_cid = beam[0]
                    sc_val = archive_scores.get(best_cid)
                # 2. Real upstream schema: best evaluated slot in slots[]
                slots = d.get("slots")
                if isinstance(slots, list):
                    eval_slots = [
                        sl for sl in slots
                        if isinstance(sl, dict) and isinstance(sl.get("id"), str) and (cands_dir / sl["id"]).is_dir()
                        and (sl.get("status") == "evaluated" or isinstance(sl.get("mean_score"), (int, float)))
                    ]
                    if eval_slots:
                        top_sl = max(eval_slots, key=lambda sl: float(sl.get("mean_score") if isinstance(sl.get("mean_score"), (int, float)) else (eval_score(sl.get("evaluation_id")) or -1e9)))
                        sl_sc = top_sl.get("mean_score") if isinstance(top_sl.get("mean_score"), (int, float)) else eval_score(top_sl.get("evaluation_id"))
                        if best_cid is None:
                            best_cid = top_sl["id"]
                            sc_val = sl_sc
                        elif sc_val is None and best_cid == top_sl["id"]:
                            sc_val = sl_sc
                # 3. Legacy/custom key fallback
                if best_cid is None:
                    for k in ("selected_candidate_id", "best_candidate_id", "incumbent_after", "candidate_id"):
                        if isinstance(d.get(k), str) and (cands_dir / d[k]).is_dir():
                            best_cid = d[k]
                            break
                if best_cid is None and isinstance(d.get("parent"), str) and (cands_dir / d["parent"]).is_dir():
                    best_cid = d["parent"]
                if sc_val is None and best_cid in archive_scores:
                    sc_val = archive_scores[best_cid]
                if sc_val is None:
                    for vk in ("val_score", "heldout_score", "best_score", "selected_score", "mean_score", "incumbent_score"):
                        if isinstance(d.get(vk), (int, float)):
                            sc_val = float(d[vk])
                            break
                t2, u2 = _extract_tokens_cost(d)
                tok = tok if tok is not None else t2
                usd = usd if usd is not None else u2
                if best_cid:
                    break
            # No arbitrary index-sampling fallback: skip iteration if no valid candidate was recorded
            if not best_cid and rounds and any((idir / fn).is_file() for fn in ("harness_recomposition.json", "plugin_mutation.json")):
                # Iteration ran but proposed no usable recomposition candidate (partial run, slot dir missing):
                # keep the row so CSV columns stay stable, with no candidate and no score of any other round.
                # F4: no harness of its own -> size / LOC / diff None (not the previous row's values); same as R4.
                rounds.append({
                    **no_harness_fields(),
                    "round": iter_num, "label": None,
                    "tokens": tok, "cost_usd": usd, "score_train": None, "score_val": None, "score_test": None,
                    "heldout_valid_rows": None, "heldout_rows": None, "heldout_status": None,
                    "heldout_n_missing": None, "heldout_error": None,
                    "candidate_status": "no_recomposition_candidate", "accepted": False, "incumbent": None,
                    "heldout_candidates": [],
                })
            elif best_cid and (cands_dir / best_cid).is_dir():
                tot, fls = resolve_candidate_tree(cands_dir / best_cid)
                add, rem, ed = diff_trees(prev_files, fls) if prev_files else (0, 0, 0)
                prev_files = fls
                rounds.append({
                    "round": iter_num, "label": best_cid, **tot,
                    "active_bundle_loc": tot["loc_total"],
                    "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
                    "tokens": tok, "cost_usd": usd,
                    "score_train": sc_train, "score_val": sc_val, "score_test": heldout_scores.get(best_cid),
                })
    if pr_inc:
        attach_cumulative(rounds, pr_inc)
    else:
        for row in rounds:
            row.update({"cum_search_trials": None, "cum_search_tokens": None, "cum_search_cost_usd": None,
                        "cum_search_missing": ["iteration_usage_missing"]})
    return rounds


def _load_modularrsi_archive_meta(arch_path: Path) -> tuple[dict[str, int], set[str], set[str]]:
    """Parse ModularRSI archive.json -> (born_gen_map, excluded_keys, status_active_keys)."""
    born_map: dict[str, int] = {}
    excluded: set[str] = set()
    active_keys: set[str] = set()
    if not arch_path.is_file():
        return born_map, excluded, active_keys
    try:
        items = json.loads(arch_path.read_text(errors="ignore"))
    except Exception:
        return born_map, excluded, active_keys
    if not isinstance(items, list):
        return born_map, excluded, active_keys
    for item in items:
        if not isinstance(item, dict):
            continue
        mtype, name = str(item.get("type", "")), str(item.get("name", ""))
        key = f"{mtype}/{name}"
        bg = str(item.get("born_gen", ""))
        m_g = re.match(r"^gen_(\d+)$", bg)
        if m_g:
            born_map[key] = int(m_g.group(1))
        st = str(item.get("status", "active")).lower()
        if st in ("excluded", "superseded", "quarantined", "disabled", "inactive"):
            excluded.add(key)
        else:
            active_keys.add(key)
    return born_map, excluded, active_keys


def _modularrsi_active_bundle_loc(
    mod_root: Path,
    allowed_rel: set[str] | None = None,
    born_gen_map: dict[str, int] | None = None,
    excluded_keys: set[str] | None = None,
    gen_num: int | None = None,
) -> tuple[int, str]:
    """Compute ModularRSI 5-slot Active Runtime Bundle LOC.

    Checks `<modules_root>/active_bundle.json` first (exact upstream path from bundle_config.py),
    falling back to unified per-slot latest non-excluded module using archive.json status/born_gen.
    """
    bundle_cfg = next(
        (p for p in (mod_root / "active_bundle.json", mod_root.parent / "active_bundle.json", mod_root.parent.parent / "active_bundle.json") if p.is_file()),
        None,
    )
    excl = excluded_keys or set()

    def loc_of(fp: Path) -> int:
        if not fp.is_file():
            return 0
        if allowed_rel is not None and fp.relative_to(mod_root).as_posix() not in allowed_rel:
            return 0
        return len(fp.read_text(errors="ignore").splitlines())

    if bundle_cfg is not None:
        try:
            bc = json.loads(bundle_cfg.read_text(errors="ignore"))
            total = 0
            for slot in ("agent_loop", "context_mgmt", "observation", "tools", "verification"):
                entry = bc.get(slot)
                nm = entry.get("name", "baseline") if isinstance(entry, dict) else (str(entry) if entry else "baseline")
                total += loc_of(mod_root / slot / f"{nm}.py")
                if slot == "tools" and isinstance(entry, dict):
                    for h in (entry.get("params") or {}).get("helpers", []):
                        total += loc_of(mod_root / "tool_helper" / f"{h}.py")
            if total > 0:
                return total, "active_bundle.json"
        except Exception:
            pass

    total = 0
    for slot in ("agent_loop", "context_mgmt", "observation", "tools", "verification"):
        sdir = mod_root / slot
        if not sdir.is_dir():
            continue
        cands = [
            p for p in sorted(sdir.glob("*.py"))
            if p.stem != "__init__" and f"{slot}/{p.stem}" not in excl
            and (allowed_rel is None or p.relative_to(mod_root).as_posix() in allowed_rel)
        ]
        if not cands:
            continue
        base_fp = next((p for p in cands if p.stem == "baseline"), None)
        if gen_num == 0 and base_fp is not None:
            chosen = base_fp
        elif born_gen_map:
            evolved = [p for p in cands if born_gen_map.get(f"{slot}/{p.stem}", 0) > 0]
            chosen = max(evolved, key=lambda p: (born_gen_map.get(f"{slot}/{p.stem}", 0), p.stem)) if evolved else (base_fp or cands[0])
        else:
            non_base = [p for p in cands if p.stem != "baseline"]
            chosen = non_base[-1] if non_base else cands[0]
        total += loc_of(chosen)
    th_dir = mod_root / "tool_helper"
    if th_dir.is_dir():
        for p in sorted(th_dir.glob("*.py")):
            if p.stem != "__init__" and f"tool_helper/{p.stem}" not in excl:
                total += loc_of(p)
    return total, "heuristic_per_slot_latest"


def _modularrsi_status_active_loc(mod_root: Path, cur_files: dict[str, list[str]], excluded_keys: set[str]) -> int:
    total = 0
    for rel, ls in cur_files.items():
        if not rel.endswith(".py") or Path(rel).stem == "__init__":
            continue
        parts = rel.split("/")
        key = f"{parts[0]}/{Path(rel).stem}" if len(parts) >= 2 else Path(rel).stem
        if key not in excluded_keys:
            total += len(ls)
    return total


_MR_STEP_RE = re.compile(r"^(gen_(\d+)_candidate_(\d+))")


def modularrsi_slot_work(arch_root: Path, upto_seq: int, n_end: int) -> dict[str, Any]:
    """Search work of one ModularRSI slot up to reflection record `upto_seq` (1-based over all reflection records;
    0 = none), when the solver had written `n_end` roll records.

    solver: progress[:n_end], one trial per record, summary n_input_tokens + n_output_tokens
            (online_evo.py:2913, 2939, 3099-3119; trajectory_analysis.py:526-535).
    editor: editor_logs/<step_id>_*/**/trajectory.json final_metrics (kernel/orchestration.py:494-501) of the
            triggered reflections 1..upto_seq; step_id = gen_<candidate_gen_n>_candidate_<unix ts>
            (online_evo.py:2131-2132), matched to reflections in time order per candidate_gen_n.
    sanity: trial result.json under sanity_check/<step_id>_* (online_evo.py:1828-1837).
    Not logged anywhere: the per-task composer call and the evidence routing call (composer/llm_dynamic.py:392-420,
    evidence_pass.py:438-462). Cost: the default HARBOR_MODEL_INFO prices tokens at 0 (evolve.sh:75-76), so
    0.0 counts as not logged.
    """
    progress = modularrsi_rounds.read_json(arch_root / "progress.json")
    c = _inc(0, None, None, {"composer_tokens_not_logged"})
    if not isinstance(progress, list):
        c["missing"].add("progress_missing")
        return c
    for rec in progress[:n_end]:
        c["trials"] += 1
        sm = rec.get("summary") if isinstance(rec, dict) else None
        if isinstance(sm, dict) and isinstance(sm.get("n_input_tokens"), (int, float)):
            c["tokens"] = (c["tokens"] or 0) + int(sm["n_input_tokens"]) + int(sm.get("n_output_tokens") or 0)
        else:
            c["missing"].add("solver_tokens_partial")
    c["missing"].add("solver_cost")
    by_n: dict[int, list[tuple[int, str]]] = {}
    seen: set[str] = set()
    for sub, it in (("editor_logs", "iterdir"), ("sanity_check", "iterdir"), ("findings", "iterdir")):
        d = arch_root / sub
        for q in (d.iterdir() if d.is_dir() else []):
            m = _MR_STEP_RE.match(q.name)
            if m and m.group(1) not in seen:
                seen.add(m.group(1))
                by_n.setdefault(int(m.group(2)), []).append((int(m.group(3)), m.group(1)))
    queues = {n: [sid for _, sid in sorted(v)] for n, v in by_n.items()}
    seq = 0
    used: dict[int, int] = {}
    for rec in progress:
        ref = rec.get("reflection") if isinstance(rec, dict) else None
        if not isinstance(ref, dict):
            continue
        seq += 1
        if seq > upto_seq:
            break
        if not ref.get("triggered"):
            continue
        n = ref.get("candidate_gen_n")
        q = queues.get(n) if isinstance(n, int) else None
        k = used.get(n, 0) if isinstance(n, int) else 0
        if not q or k >= len(q):
            c["missing"].add("editor_step_unmatched")
            continue
        used[n] = k + 1
        sid = q[k]
        for ed in sorted((arch_root / "editor_logs").glob(f"{sid}*")) if (arch_root / "editor_logs").is_dir() else []:
            for tj in ed.rglob("trajectory.json"):
                fm = (modularrsi_rounds.read_json(tj) or {}).get("final_metrics") or {}
                pt, ct, uc = fm.get("total_prompt_tokens"), fm.get("total_completion_tokens"), fm.get("total_cost_usd")
                if isinstance(pt, (int, float)) or isinstance(ct, (int, float)):
                    c["tokens"] = (c["tokens"] or 0) + int(pt or 0) + int(ct or 0)
                else:
                    c["missing"].add("editor_tokens")
                if isinstance(uc, (int, float)) and uc > 0:
                    c["cost"] = (c["cost"] or 0.0) + float(uc)
                else:
                    c["missing"].add("editor_cost")
        for sd in sorted((arch_root / "sanity_check").glob(f"{sid}*")) if (arch_root / "sanity_check").is_dir() else []:
            c = _inc_add(c, harbor_trial_stats(sd))
    if any(len(q) > used.get(n, 0) for n, q in queues.items()) and seq <= upto_seq:
        c["missing"].add("editor_step_unmatched")
    return c


# Size, LOC and diff columns of a row. None when the row has no harness of its own (R4: ModularRSI round whose merge
# failed; F4: PluginRSI iteration without a recomposition candidate). summarize_rounds skips such rows for *_end.
SIZE_DIFF_KEYS = (
    "files", "loc_total", "loc_code", "non_code_loc", "test_loc", "unimported_py_loc", "chars_total", "prompt_chars",
    "tools", "skills", "hooks_or_mw", "branch_count", "active_bundle_loc", "status_active_loc",
    "added", "removed", "edited", "net_delta",
)


def no_harness_fields() -> dict[str, Any]:
    return {k: None for k in SIZE_DIFF_KEYS}


def collect_modularrsi_merged(ho_root: Path) -> list[dict[str, Any]]:
    """Per-round rows of the merged 5-slot ModularRSI library (D2), from <ho_root>/rounds_manifest.json written by
    runner.run_modularrsi_heldout. Round r = all slots after their r-th reflection; 'final' = all slots' last
    library. score_test = held-out of that merged library (reused from the previous round when identical)."""
    man = json.loads((ho_root / "rounds_manifest.json").read_text())
    rows: list[dict[str, Any]] = []
    prev_files: dict[str, list[str]] = {}
    for rm in man.get("rounds") or []:
        lib = Path(rm["lib_dir"])
        mod_root = lib / "gen_0" / "modules"
        if rm.get("error"):
            # R4: a round whose merge failed has no library: no size, LOC or diff (not 0), and the last real
            # library stays the diff base of the next round
            size: dict[str, Any] = {**no_harness_fields(), "active_bundle_source": None}
        else:
            born, excl, _ = _load_modularrsi_archive_meta(lib / "archive.json")
            tot, fls = snapshot_directory(mod_root)
            add, rem, ed = diff_trees(prev_files, fls) if prev_files else (0, 0, 0)
            prev_files = fls
            act_loc, act_src = _modularrsi_active_bundle_loc(mod_root, born_gen_map=born or None, excluded_keys=excl,
                                                              gen_num=0 if rm["label"] == "r000" else None)
            size = {**tot, "active_bundle_loc": act_loc, "active_bundle_source": act_src,
                    "status_active_loc": _modularrsi_status_active_loc(mod_root, fls, excl),
                    "added": add, "removed": rem, "edited": ed, "net_delta": add - rem}
        slots = rm.get("slots") or {}
        rows.append({
            "round": rm["round"], "label": rm["label"] + ("" if not rm.get("reused_from") else f" (={rm['reused_from']})"),
            **size,
            "tokens": None, "cost_usd": None,
            "score_train": None, "score_val": None, "score_test": rm.get("score_test"),
            "heldout_n_trials": rm.get("heldout_n_trials"), "reused_from": rm.get("reused_from"),
            "heldout_n_missing": rm.get("heldout_n_missing"), "heldout_error": rm.get("error") or rm.get("heldout_error"),
            "heldout_n_errors": rm.get("heldout_n_errors"),
            "library_sha256": rm.get("sha256"),
            "slot_gens": {s: v.get("gen") for s, v in slots.items()},
            "slot_reflections": {s: v.get("reflections_done") for s, v in slots.items()},
            "archive_sources": sorted({str(v.get("archive_source")) for v in slots.values()}),
        })
        # D3: sum over the slots of each slot's work up to its r-th reflection
        c = _inc()
        for s_name, v in slots.items():
            arch = (man.get("slots") or {}).get(s_name)
            if arch:
                c = _inc_add(c, modularrsi_slot_work(Path(arch), int(v.get("reflection_seq") or 0), int(v.get("n_end") or 0)))
        rows[-1].update(_cum_fields(c))
    return rows


def collect_modularrsi(run_dir: Path) -> list[dict[str, Any]]:
    """Collect per-generation snapshots from ModularRSI reporting library, status=active, and active_bundle scopes.

    A held-out root of the kit (rounds_manifest.json) is collected as the merged per-round library instead."""
    if (run_dir / "rounds_manifest.json").is_file():
        return collect_modularrsi_merged(run_dir)
    gdirs = sorted(
        (d for d in run_dir.glob("gen_*") if d.is_dir() and re.match(r"^gen_\d+$", d.name) and (d / "modules").is_dir()),
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not gdirs:
        raise FileNotFoundError(f"No gen_*/modules directories found under {run_dir}")

    arch_fp = run_dir / "archive.json"
    born_map, excluded_keys, _ = _load_modularrsi_archive_meta(arch_fp)

    if len(gdirs) == 1 and arch_fp.exists():
        try:
            arch = json.loads(arch_fp.read_text(errors="ignore"))
        except Exception:
            arch = []
        gens_in_arch = sorted({
            int(item["born_gen"].split("_")[1])
            for item in arch
            if isinstance(item, dict) and re.match(r"^gen_\d+$", str(item.get("born_gen", "")))
        })
        if len(gens_in_arch) > 1:
            mod_root = gdirs[0] / "modules"
            rounds: list[dict[str, Any]] = []
            prev_files: dict[str, list[str]] = {}
            for g in gens_in_arch:
                totals = {
                    "files": 0, "loc_total": 0, "loc_code": 0, "non_code_loc": 0, "test_loc": 0,
                    "unimported_py_loc": 0, "chars_total": 0, "prompt_chars": 0,
                    "tools": 0, "skills": 0, "hooks_or_mw": 0, "branch_count": 0,
                }
                cur_files: dict[str, list[str]] = {}
                for item in arch:
                    bg = str(item.get("born_gen", ""))
                    if not re.match(r"^gen_\d+$", bg) or int(bg.split("_")[1]) > g:
                        continue
                    mtype, name = str(item.get("type", "")), str(item.get("name", ""))
                    fp = mod_root / mtype / f"{name}.py"
                    if not fp.exists():
                        alts = list(mod_root.rglob(f"{name}.py"))
                        fp = alts[0] if alts else fp
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(mod_root).as_posix()
                    if rel in cur_files:
                        continue
                    txt = fp.read_text(errors="ignore")
                    m = inspect_text_file(rel, txt)
                    totals["files"] += 1
                    for k, v in m.items():
                        totals[k] += v
                    if mtype in ("tools", "tool_helper"):
                        totals["tools"] += 1
                    cur_files[rel] = txt.splitlines()
                totals["unimported_py_loc"] = compute_unimported_py_loc(cur_files)
                add, rem, ed = diff_trees(prev_files, cur_files) if prev_files else (0, 0, 0)
                prev_files = cur_files
                act_loc, act_src = _modularrsi_active_bundle_loc(
                    mod_root, set(cur_files.keys()), born_gen_map=born_map, excluded_keys=excluded_keys, gen_num=g,
                )
                stat_act = _modularrsi_status_active_loc(mod_root, cur_files, excluded_keys)
                rounds.append({
                    "round": g, "label": f"gen_{g} (act={act_loc}/lib={totals['loc_total']})", **totals,
                    "active_bundle_loc": act_loc, "active_bundle_source": act_src, "status_active_loc": stat_act,
                    "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
                    "tokens": None, "cost_usd": None,
                    "score_train": None, "score_val": None, "score_test": None,
                })
            return rounds

    # Live ModularRSI self_evo run (gen_0..gen_N + progress.json with real gen_used + nested summary tokens)
    scores_by_gen: dict[int, list[float]] = {}
    toks_by_gen: dict[int, list[int]] = {}
    cost_by_gen: dict[int, list[float]] = {}
    prog_fp = run_dir / "progress.json"
    if prog_fp.exists():
        try:
            entries = json.loads(prog_fp.read_text(errors="ignore"))
            if isinstance(entries, list):
                for ent in entries:
                    if not isinstance(ent, dict):
                        continue
                    g_num: int | None = None
                    # 1. Real upstream field: gen_used (path string like ".../gen_2" or ".../gen_2/modules")
                    gu = ent.get("gen_used")
                    if isinstance(gu, str):
                        mg = re.search(r"\bgen_(\d+)\b", gu)
                        if mg:
                            g_num = int(mg.group(1))
                    # 2. Backward-compat fallback fields
                    if g_num is None:
                        gv = ent.get("gen") or ent.get("generation") or ent.get("gen_n")
                        if isinstance(gv, int):
                            g_num = gv
                        elif isinstance(gv, str):
                            mg = re.search(r"(\d+)$", gv)
                            if mg:
                                g_num = int(mg.group(1))
                    if g_num is None:
                        continue  # Never dump unrecognized generation records silently into gen_0
                    for sk in ("reward", "pass_rate", "mean_reward", "score"):
                        if isinstance(ent.get(sk), (int, float)) and not isinstance(ent.get(sk), bool):
                            scores_by_gen.setdefault(g_num, []).append(float(ent[sk]))
                            break
                    t, u = _extract_tokens_cost(ent)
                    if t is not None:
                        toks_by_gen.setdefault(g_num, []).append(t)
                    if u is not None:
                        cost_by_gen.setdefault(g_num, []).append(u)
        except Exception:
            pass

    rounds = []
    prev_files = {}
    for idx, gdir in enumerate(gdirs):
        g_num = int(gdir.name.split("_")[1])
        mod_root = gdir / "modules"
        # Use per-gen archive.json if present, else run-root archive.json
        g_born, g_excl = born_map, excluded_keys
        if (gdir / "archive.json").is_file():
            g_born, g_excl, _ = _load_modularrsi_archive_meta(gdir / "archive.json")
        tot, fls = snapshot_directory(mod_root)
        add, rem, ed = diff_trees(prev_files, fls) if idx > 0 and prev_files else (0, 0, 0)
        prev_files = fls
        act_loc, act_src = _modularrsi_active_bundle_loc(
            mod_root, born_gen_map=g_born or None, excluded_keys=g_excl, gen_num=g_num,
        )
        stat_act = _modularrsi_status_active_loc(mod_root, fls, g_excl)
        sc_tr = round(statistics.mean(scores_by_gen[g_num]), 4) if g_num in scores_by_gen else None
        tok = int(sum(toks_by_gen[g_num])) if g_num in toks_by_gen else None
        usd = round(sum(cost_by_gen[g_num]), 5) if g_num in cost_by_gen else None
        rounds.append({
            "round": g_num, "label": f"gen_{g_num} (act={act_loc}/lib={tot['loc_total']})", **tot,
            "active_bundle_loc": act_loc, "active_bundle_source": act_src, "status_active_loc": stat_act,
            "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
            "tokens": tok, "cost_usd": usd,
            "score_train": sc_tr, "score_val": None, "score_test": None,
        })
    # D3 for per-slot gen rows: work up to the reflection that promoted gen_N (Promotion.gen, state.py:14-27)
    prog = modularrsi_rounds.read_json(run_dir / "progress.json")
    promo_at: dict[str, tuple[int, int]] = {}
    if isinstance(prog, list):
        seq = 0
        for i, rec in enumerate(prog):
            ref = rec.get("reflection") if isinstance(rec, dict) else None
            if not isinstance(ref, dict):
                continue
            seq += 1
            n_end = i + 1 + int(ref.get("solver_groups_during_reflection") or 0)
            for g in [pr.get("gen") for pr in (ref.get("promotions") or []) if isinstance(pr, dict)] + [ref.get("promoted_gen")]:
                gn = modularrsi_rounds.gen_name(g)
                if gn and gn not in promo_at:
                    promo_at[gn] = (seq, n_end)
    for row in rounds:
        seq_end = (0, 0) if row["round"] == 0 else promo_at.get(f"gen_{row['round']}")
        if seq_end is None:
            row.update({"cum_search_trials": None, "cum_search_tokens": None, "cum_search_cost_usd": None,
                        "cum_search_missing": ["promotion_not_in_progress"]})
        else:
            row.update(_cum_fields(modularrsi_slot_work(run_dir, seq_end[0], seq_end[1])))
    return rounds


def _parse_ahe_iteration_scores(yaml_fp: Path) -> dict[int, float]:
    """Parse AHE experiment/iteration_scores.yaml into {iteration: pass_at_1} using pure Python stdlib (or PyYAML if available)."""
    out: dict[int, float] = {}
    if not yaml_fp.is_file():
        return out
    txt = yaml_fp.read_text(errors="ignore")
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(txt) or {}
        for row in data.get("scores") or []:
            if not isinstance(row, dict) or not isinstance(row.get("iteration"), int):
                continue
            pa = row.get("pass_at") or {}
            sc = pa.get(1, pa.get("1", row.get("pass_rate")))
            if isinstance(sc, (int, float)):
                out[int(row["iteration"])] = round(float(sc), 4)
        if out:
            return out
    except Exception:
        pass
    # Pure-stdlib fallback parser for AHE's standard scores list
    cur_iter: int | None = None
    in_pass_at = False
    for raw_ln in txt.splitlines():
        m_it = re.match(r"^\s*-\s*iteration\s*:\s*(\d+)\s*$", raw_ln)
        if m_it:
            cur_iter = int(m_it.group(1))
            in_pass_at = False
            continue
        if cur_iter is None:
            continue
        if re.match(r"^\s*pass_at\s*:\s*$", raw_ln):
            in_pass_at = True
            continue
        if in_pass_at:
            m_p1 = re.match(r"^\s*['\"]?1['\"]?\s*:\s*([0-9.eE+-]+)", raw_ln)
            if m_p1:
                out[cur_iter] = round(float(m_p1.group(1)), 4)
                in_pass_at = False
                continue
            if raw_ln.strip() and not raw_ln.startswith(("      ", "\t\t")):
                in_pass_at = False
        m_pr = re.match(r"^\s*pass_rate\s*:\s*([0-9.eE+-]+)", raw_ln)
        if m_pr and cur_iter not in out:
            out[cur_iter] = round(float(m_pr.group(1)), 4)
    return out


def _ahe_trials_metrics(root_dir: Path) -> tuple[float | None, int | None, float | None]:
    """Harbor trial result.json files under root_dir (train benchmark, final_eval) -> (mean_pass_rate, total_tokens,
    total_cost_usd). The score is the shared harbor_scoring.score_harbor_trials (no expected task list). Tokens and
    cost are read from each trial's agent_result with _extract_tokens_cost as before (total_tokens, usage/summary
    sub-dicts, a cost of 0 kept as 0), so these AHE columns do not change with the shared scorer."""
    sc = score_harbor_trials(root_dir)
    if sc is None:
        return None, None, None
    tok_sum, has_tok, cost_sum, has_cost = 0, False, 0.0, False
    for _rf, d in iter_trial_results(root_dir):
        ar = d.get("agent_result")
        if isinstance(ar, dict):
            t, u = _extract_tokens_cost(ar)
            if t is not None:
                tok_sum += t
                has_tok = True
            if u is not None:
                cost_sum += u
                has_cost = True
    return sc["avg_pass_rate"], (tok_sum if has_tok else None), (round(cost_sum, 5) if has_cost else None)


KIT_SPLIT_PATH = Path(__file__).resolve().parents[1] / "tb21_split.json"


def ahe_heldout_expected(run_dir: Path) -> tuple[list[str], int]:
    """Held-out ids and k of an AHE run: the run's tasks-heldout entries (what posteval evaluated), else the
    held-out ids of tb21_split.json (ahe_evo.py posteval links all of split.json's held-out ids, the same list);
    k = run.json heldout_k (ahe_evo.py default 1)."""
    hdir = run_dir / "tasks-heldout"
    if hdir.is_dir():
        ids = sorted(p.name for p in hdir.iterdir())
    else:
        try:
            ids = list(json.loads(KIT_SPLIT_PATH.read_text())["heldout"])
        except (OSError, ValueError, KeyError):
            ids = []
    try:
        k = int(json.loads((run_dir / "run.json").read_text()).get("heldout_k") or 1)
    except (OSError, ValueError, AttributeError):
        k = 1
    return ids, k


def ahe_heldout_score(run_dir: Path, label: str) -> dict[str, Any]:
    """score_test / heldout_n_missing / heldout_error of one posteval label, same rule as the other methods
    (shared score_harbor_trials: expected ids x k, a missing trial counts 0). No dir = not evaluated (all None);
    a dir with no trial result at all = score None, heldout_error 'no trial results'."""
    d = _ahe_heldout_dir(run_dir, label)
    if not d.is_dir():
        return {"score_test": None, "heldout_n_missing": None, "heldout_error": None}
    ids, k = ahe_heldout_expected(run_dir)
    sc = score_harbor_trials(d, ids or None, k)
    if sc is None:
        return {"score_test": None, "heldout_n_missing": None, "heldout_error": "no trial results"}
    return {"score_test": sc["avg_pass_rate"], "heldout_n_missing": sc.get("n_missing"), "heldout_error": None}


def _ahe_heldout_dir(run_dir: Path, label: str) -> Path:
    """heldout/<label>, or its newest '<label>.retry-<ts>' when only the retry finished.

    ahe_evo.py harbor_eval (posteval) skips a label with done.json and re-runs an unfinished label into
    '<label>.retry-<YYYYmmdd-HHMMSS>' (ahe-evo-run/ahe_evo.py:422-427)."""
    base = run_dir / "heldout" / label
    if (base / "done.json").is_file():
        return base
    retries = sorted((p for p in (run_dir / "heldout").glob(f"{label}.retry-*") if (p / "done.json").is_file()),
                     key=lambda p: p.name) if (run_dir / "heldout").is_dir() else []
    return retries[-1] if retries else base


def ahe_round_labels(run_dir: Path) -> list[tuple[int, str]]:
    """(round, posteval label) pairs for an AHE run (decision D2: every iteration checkpoint + final).

    evolve.py:4270-4280 copies the workspace to runs/iteration_N/input/workspace at the START of iteration N,
    before that iteration's train eval and evolve step, so iteration_N holds the harness after N-1 iterations:
    round r = label iteration_{r+1:03d}. 'final' (experiment/workspace) is the state after the last iteration;
    its round = last iteration number when that iteration ran its evolve step (runs/iteration_N/evolve/
    evolve_summary.md, evolve.py:1956-1963), else last-1 (loop left before evolving, evolve.py:4402-4429),
    which repeats the round of the last snapshot.
    """
    exp = run_dir / "experiment" if (run_dir / "experiment").is_dir() else run_dir
    its = sorted(int(d.name.split("_")[1]) for d in (exp / "runs").glob("iteration_*")
                 if d.is_dir() and re.fullmatch(r"iteration_\d+", d.name)) if (exp / "runs").is_dir() else []
    out = [(n - 1, f"iteration_{n:03d}") for n in its if (exp / "runs" / f"iteration_{n:03d}" / "input" / "workspace").is_dir()]
    if (exp / "workspace").is_dir() and its:
        last = its[-1]
        evolved = (exp / "runs" / f"iteration_{last:03d}" / "evolve" / "evolve_summary.md").is_file()
        out.append((last if evolved else last - 1, "final"))
    return out


def _ahe_search_increments(exp: Path) -> dict[int, dict[str, Any]]:
    """Search work per AHE iteration N: train trials of runs/iteration_N/input/benchmark (harbor result.json,
    NexAU agent_result tokens) + evolve agent runs/iteration_N/evolve/nexau_in_memory_tracer.cleaned.json
    total_tokens / calculated_total_cost (evolve.py:2949-2985, trace_converter.py:785-803; 'N/A' when 0).
    Agent-debugger (ADB) calls log no tokens (evolve.py: only tool_usage counts)."""
    inc: dict[int, dict[str, Any]] = {}
    runs = exp / "runs"
    for d in sorted(runs.glob("iteration_*")) if runs.is_dir() else []:
        m = re.fullmatch(r"iteration_(\d+)", d.name)
        if not m or not d.is_dir():
            continue
        c = harbor_trial_stats(d / "input" / "benchmark")
        c["missing"].add("adb_tokens_not_logged")
        tr_fp = d / "evolve" / "nexau_in_memory_tracer.cleaned.json"
        tr = None
        if tr_fp.is_file():
            try:
                tr = json.loads(tr_fp.read_text(errors="ignore"))
            except Exception:
                tr = None
        if isinstance(tr, dict):
            tt, tc = tr.get("total_tokens"), tr.get("calculated_total_cost")
            c = _inc_add(c, _inc(0, int(tt) if isinstance(tt, (int, float)) else None,
                                 float(tc) if isinstance(tc, (int, float)) and tc > 0 else None,
                                 ({"evolve_tokens"} if not isinstance(tt, (int, float)) else set())
                                 | ({"evolve_cost"} if not (isinstance(tc, (int, float)) and tc > 0) else set())))
        elif (d / "evolve").is_dir():
            c["missing"].add("evolve_trace")
        inc[int(m.group(1))] = c
    return inc


def collect_ahe(run_dir: Path) -> list[dict[str, Any]]:
    """Collect per-iteration NexAU workspace snapshots from AHE (`evolve.py` or `ahe-evo-run`).

    Round mapping: see ahe_round_labels (round r = iteration_{r+1:03d}/input/workspace, final = experiment/workspace).
    score_test of each round = posteval held-out of that label (heldout/<label>, k = HELDOUT_TRIALS).
    """
    exp = run_dir / "experiment" if (run_dir / "experiment").is_dir() else run_dir
    runs_dir = exp / "runs"
    scores_by_iter = _parse_ahe_iteration_scores(exp / "iteration_scores.yaml")

    labels = ahe_round_labels(run_dir)
    if not any(lb != "final" for _, lb in labels):
        raise FileNotFoundError(f"No experiment/runs/iteration_* directories found under {run_dir}")

    rounds: list[dict[str, Any]] = []
    prev_files: dict[str, list[str]] = {}
    for r_idx, label in labels:
        if label == "final":
            if rounds and r_idx <= rounds[-1]["round"]:
                # Loop left before evolving: final == the last snapshot; keep its held-out score on that row
                rounds[-1]["score_test_final_label"] = ahe_heldout_score(run_dir, "final")["score_test"]
                continue
            ws = exp / "workspace"
            tot, fls = snapshot_directory(ws)
            add, rem, ed = diff_trees(prev_files, fls) if prev_files else (0, 0, 0)
            prev_files = fls
            ho_final = ahe_heldout_score(run_dir, "final")
            fs_pass, fs_tok, fs_cost = _ahe_trials_metrics(run_dir / "final_eval" / "final")
            rounds.append({
                "round": r_idx,
                "label": "final (post-evolve)",
                **tot,
                "active_bundle_loc": tot["loc_total"] - tot["non_code_loc"] - tot["test_loc"],
                "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
                "tokens": fs_tok, "cost_usd": fs_cost,
                "score_train": fs_pass, "score_val": fs_pass, **ho_final,
                "heldout_label": "final",
            })
            continue
        it_num = r_idx + 1
        idir = runs_dir / label
        tot, fls = snapshot_directory(idir / "input" / "workspace")
        add, rem, ed = diff_trees(prev_files, fls) if prev_files else (0, 0, 0)
        prev_files = fls
        bench_pass, bench_tok, bench_cost = _ahe_trials_metrics(idir / "input" / "benchmark")
        sc_val = scores_by_iter.get(it_num, bench_pass)
        ho = ahe_heldout_score(run_dir, label)
        rounds.append({
            "round": r_idx,
            "label": "seed (iter_001)" if r_idx == 0 else f"iter_{it_num:03d}",
            **tot,
            "active_bundle_loc": tot["loc_total"] - tot["non_code_loc"] - tot["test_loc"],
            "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
            "tokens": bench_tok, "cost_usd": bench_cost,
            "score_train": sc_val, "score_val": sc_val, **ho,
            "heldout_label": label,
        })
    attach_cumulative(rounds, _ahe_search_increments(exp))
    return rounds


# ---------------------------------------------------------------------------
# Generic Git Repo Collector
# ---------------------------------------------------------------------------

def collect_generic_git(repo_dir: Path, subdir: str = "") -> list[dict[str, Any]]:
    shas = [s.strip() for s in subprocess.check_output(["git", "-C", str(repo_dir), "rev-list", "--reverse", "HEAD"], text=True).splitlines() if s.strip()]
    rounds, prev_files = [], {}
    for idx, sha in enumerate(shas):
        msg = subprocess.check_output(["git", "-C", str(repo_dir), "show", "-s", "--format=%s", sha], text=True).strip()[:28]
        ls_args = ["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", sha] + ([subdir] if subdir else [])
        paths = [p.strip() for p in subprocess.check_output(ls_args, text=True).splitlines() if p.strip()]
        totals = {"files": 0, "loc_total": 0, "loc_code": 0, "non_code_loc": 0, "test_loc": 0, "unimported_py_loc": 0, "chars_total": 0, "prompt_chars": 0, "tools": 0, "skills": 0, "hooks_or_mw": 0, "branch_count": 0}
        cur_files: dict[str, list[str]] = {}
        for rel in paths:
            if (set(rel.split("/")) & SKIP_DIRS) or Path(rel).suffix.lower() not in ALL_EXTS:
                continue
            try:
                blob = subprocess.check_output(["git", "-C", str(repo_dir), "show", f"{sha}:{rel}"], text=True, errors="ignore")
            except Exception:
                continue
            m = inspect_text_file(rel, blob)
            totals["files"] += 1
            for k, v in m.items():
                totals[k] += v
            cur_files[rel] = blob.splitlines()
        totals["unimported_py_loc"] = compute_unimported_py_loc(cur_files)
        add, rem, ed = diff_trees(prev_files, cur_files) if idx > 0 else (0, 0, 0)
        prev_files = cur_files
        rounds.append({
            "round": idx, "label": f"{sha[:7]} {msg}"[:28], **totals,
            "active_bundle_loc": totals["loc_total"] - totals["non_code_loc"] - totals["test_loc"],
            "added": add, "removed": rem, "edited": ed, "net_delta": add - rem,
            "tokens": None, "cost_usd": None,
            "score_train": None, "score_val": None, "score_test": None,
        })
    return rounds


def summarize_rounds(
    framework: str,
    run_name: str,
    rounds: list[dict[str, Any]],
    proposer_model: str = "",
    solver_model: str = "",
) -> dict[str, Any]:
    if not rounds:
        return {"framework": framework, "run_name": run_name, "rounds": [], "summary": {}}
    # Rows without a harness of their own (loc_total None: R4 merge-error round, F4 no-candidate row) are skipped
    # for every *_end value; the last row with a harness is the end. Likewise the first row with a harness is the
    # start (and the base of the *_ratio_end values) when round 0 has none.
    real = [r for r in rounds if r.get("loc_total") is not None]
    r0, rl = (real[0] if real else rounds[0]), (real[-1] if real else rounds[-1])
    base_loc = max(r0.get("loc_total") or 1, 1)
    base_act = max(r0.get("active_bundle_loc") or base_loc, 1)
    max_loc = max((r["loc_total"] for r in real), default=0)
    steps = [r for r in rounds[1:] if (r.get("added") or r.get("removed") or r.get("edited"))]
    tot_add = sum(r.get("added") or 0 for r in rounds[1:])
    tot_rem = sum(r.get("removed") or 0 for r in rounds[1:])
    tot_ed = sum(r.get("edited") or 0 for r in rounds[1:])
    toks = [r["tokens"] for r in rounds if isinstance(r.get("tokens"), (int, float))]
    costs = [r["cost_usd"] for r in rounds if isinstance(r.get("cost_usd"), (int, float))]
    summary = {
        "n_rounds": len(rounds) - 1,
        "loc_start": r0.get("loc_total", 0),
        "loc_end": rl.get("loc_total", 0),
        "loc_max": max_loc,
        "loc_ratio_end": round((rl.get("loc_total") or 0) / base_loc, 2),
        "active_start": r0.get("active_bundle_loc") if r0.get("active_bundle_loc") is not None else r0.get("loc_total", 0),
        "active_end": rl.get("active_bundle_loc") if rl.get("active_bundle_loc") is not None else rl.get("loc_total", 0),
        "active_ratio_end": round((rl.get("active_bundle_loc") if rl.get("active_bundle_loc") is not None else (rl.get("loc_total") or 0)) / base_act, 2),
        "tools_start": r0.get("tools"),
        "tools_end": rl.get("tools"),
        "skills_start": r0.get("skills"),
        "skills_end": rl.get("skills"),
        "prompt_chars_start": r0.get("prompt_chars"),
        "prompt_chars_end": rl.get("prompt_chars"),
        "non_code_loc_end": rl.get("non_code_loc"),
        "test_loc_end": rl.get("test_loc"),
        "unimported_py_loc_end": rl.get("unimported_py_loc"),
        "branch_start": r0.get("branch_count"),
        "branch_end": rl.get("branch_count"),
        "total_added": tot_add,
        "total_removed": tot_rem,
        "total_edited": tot_ed,
        "add_del_ratio": round(tot_add / max(tot_rem, 1), 2),
        "net_grow_steps": sum(1 for r in steps if (r.get("net_delta") or 0) > 0),
        "net_shrink_steps": sum(1 for r in steps if (r.get("net_delta") or 0) < 0),
        "active_steps": len(steps),
        "total_tokens": int(sum(toks)) if toks else None,
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "score_start": r0.get("score_val") if r0.get("score_val") is not None else r0.get("score_train"),
        "score_end": rl.get("score_val") if rl.get("score_val") is not None else rl.get("score_train"),
        "score_test_end": rl.get("score_test"),
        # D3: cumulative search work at the last round (held-out excluded); see attach_cumulative. Taken from the last
        # row, not from rl: a round without a harness of its own (rejected candidate, F4, R4) still did search work.
        "cum_search_trials_end": rounds[-1].get("cum_search_trials"),
        "cum_search_tokens_end": rounds[-1].get("cum_search_tokens"),
        "cum_search_cost_usd_end": rounds[-1].get("cum_search_cost_usd"),
    }
    if r0.get("status_active_loc") is not None and rl.get("status_active_loc") is not None:
        sa0 = max(r0["status_active_loc"], 1)
        summary["status_active_start"] = r0["status_active_loc"]
        summary["status_active_end"] = rl["status_active_loc"]
        summary["status_active_ratio_end"] = round(rl["status_active_loc"] / sa0, 2)
    if rl.get("active_bundle_source"):
        summary["active_bundle_source"] = rl["active_bundle_source"]
    if proposer_model:
        summary["proposer_model"] = proposer_model
    if solver_model:
        summary["solver_model"] = solver_model
    return {
        "framework": framework,
        "run_name": run_name,
        "summary": summary,
        "rounds": rounds,
    }


def write_snapshot(payload: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, cp = out_dir / "rounds.json", out_dir / "rounds.csv"
    jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    fields = [
        "round", "label", "files", "loc_total", "loc_code", "active_bundle_loc", "status_active_loc",
        "non_code_loc", "test_loc", "unimported_py_loc", "chars_total", "prompt_chars",
        "added", "removed", "edited", "net_delta", "tools", "skills", "hooks_or_mw",
        "branch_count", "tokens", "cost_usd", "score_train", "score_val", "score_test",
        "cum_search_trials", "cum_search_tokens", "cum_search_cost_usd", "candidate_status", "accepted",
    ]
    with cp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in payload["rounds"]:
            w.writerow(r)
    return jp, cp


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract strict per-round harness bloat snapshots (v5).")
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--subdir", default="")
    ap.add_argument("--proposer", default="", help="Actual proposer model used (recorded in summary)")
    ap.add_argument("--solver", default="", help="Actual solver/executor model used (recorded in summary)")
    ap.add_argument("--mh-heldout-summary", default="", help="meta-harness: held-out summary JSON written outside the tb2 workspace")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rdir = Path(args.run_dir).expanduser().resolve()
    name = args.name or rdir.name
    if args.framework == "generic-git":
        rounds = collect_generic_git(rdir, subdir=args.subdir)
    elif args.framework == "meta-harness":
        # Only an explicit --name selects logs/<name>/; without it the newest logs/*/ is used.
        ho_fp = Path(args.mh_heldout_summary).expanduser().resolve() if args.mh_heldout_summary else None
        rounds = collect_meta_harness(rdir, run_name=args.name, heldout_summary=ho_fp)
    else:
        dispatch = {
            "pluginrsi": collect_pluginrsi,
            "modularrsi": collect_modularrsi,
            "ahe": collect_ahe,
        }
        rounds = dispatch[args.framework](rdir)
    payload = summarize_rounds(args.framework, name, rounds, proposer_model=args.proposer, solver_model=args.solver)
    jp, cp = write_snapshot(payload, Path(args.out_dir))
    s = payload["summary"]
    act_note = f" | active {s.get('active_start')}->{s.get('active_end')} ({s.get('active_ratio_end')}x)" if s.get("active_end") != s.get("loc_end") else ""
    print(f"[snapshot] {args.framework}/{name}: {s.get('n_rounds', 0)}r | LOC {s.get('loc_start')}->{s.get('loc_end')} ({s.get('loc_ratio_end')}x){act_note} | "
          f"+{s.get('total_added')}/-{s.get('total_removed')} | unimp_py={s.get('unimported_py_loc_end')} | tests={s.get('test_loc_end')}")
    print(f"[snapshot] wrote {jp} and {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
