#!/usr/bin/env python3
"""Shared rules for Harbor trial results (pure stdlib; imported by runner.py and snapshot_collector.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def harbor_task_id(name: str) -> str:
    """Harbor writes result.json task_name as '<dataset>/<id>' (e.g. 'terminal-bench/build-cython-ext'; every
    TB2.1 task.toml has name 'terminal-bench/<id>'). Task ids in tb21_split.json and in trial dir names are bare,
    so drop any '<dataset>/' prefix before grouping or matching."""
    return str(name).rsplit("/", 1)[-1]


def iter_trial_results(job_dir: Path):
    """Yield (path, dict) of every trial-level result.json under job_dir: the ones with verifier_result /
    agent_result / exception_info (a job-level result.json has none of these)."""
    for rf in sorted(job_dir.rglob("result.json")):
        try:
            rd = json.loads(rf.read_text(errors="ignore"))
        except Exception:
            continue
        if isinstance(rd, dict) and ({"verifier_result", "agent_result", "exception_info"} & set(rd)):
            yield rf, rd


def score_harbor_trials(job_dir: Path, expected_tasks: list[str] | None = None, k: int = 1) -> dict[str, Any] | None:
    """Score a harbor job dir: per task, reward >= 1.0 -> 1 else 0 (missing reward = 0); mean over tasks of the
    per-task mean over attempts.

    With `expected_tasks` (the held-out ids) and `k` trials per task, the mean is over exactly those tasks and each
    task is padded with 0 up to k trials: a killed trial without result.json counts as 0, not as absent
    (`n_missing` = padded trials; ids outside the list are ignored). Still None when the dir has no trial at all.
    Used by every method (Meta-Harness and ModularRSI held-out in runner.py, AHE in snapshot_collector.py).
    n_errors counts trials with exception_info (a crashed trial still scores 0.0, so this is the trace of it).
    Trial result.json files are the ones with verifier_result / agent_result / exception_info; the reward is
    verifier_result.rewards.reward (or a top-level 'reward'); tasks are
    grouped by the task_name field (trial dir names are cut at 32 chars) with any '<dataset>/' prefix dropped
    (harbor writes 'terminal-bench/<id>'; expected ids are bare). Also sums agent_result tokens / cost."""
    if not job_dir.is_dir():
        return None
    rews: dict[str, list[float]] = {}
    n_no_reward = 0
    n_errors = 0  # trials whose result.json has exception_info (crashed before or while the agent ran)
    tok = 0
    has_tok = False
    cost = 0.0
    has_cost = False
    for rf, rd in iter_trial_results(job_dir):
        tn = harbor_task_id(str(rd.get("task_name") or rf.parent.name.split("__", 1)[0]))
        vr = rd.get("verifier_result")
        rv = ((vr.get("rewards") if isinstance(vr, dict) else None) or {}).get("reward")
        if rv is None:
            rv = rd.get("reward")
        if not isinstance(rv, (int, float)) or isinstance(rv, bool):
            n_no_reward += 1
        if rd.get("exception_info"):
            n_errors += 1
        rews.setdefault(tn, []).append(1.0 if isinstance(rv, (int, float)) and float(rv) >= 1.0 else 0.0)
        ar = rd.get("agent_result") or {}
        if isinstance(ar, dict):
            ti, to = ar.get("n_input_tokens"), ar.get("n_output_tokens")
            if isinstance(ti, (int, float)) and isinstance(to, (int, float)):
                tok += int(ti) + int(to)
                has_tok = True
            c = ar.get("cost_usd")
            if isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0:
                cost += float(c)
                has_cost = True
    if not rews:
        return None
    n_found = sum(len(v) for v in rews.values())
    n_missing = 0
    if expected_tasks:
        scored: dict[str, list[float]] = {}
        for t in expected_tasks:
            got = list(rews.get(t, []))
            pad = max(0, k - len(got))
            n_missing += pad
            scored[t] = got + [0.0] * pad
        rews = scored
    out = {
        "avg_pass_rate": round(sum(sum(v) / len(v) for v in rews.values()) / len(rews), 4),
        "n_tasks": len(rews),
        "n_trials": n_found,
        "n_no_reward": n_no_reward,
        "n_errors": n_errors,
        "tokens": tok if has_tok else None,
        "cost_usd": round(cost, 5) if has_cost else None,
    }
    if expected_tasks:
        out["n_missing"] = n_missing
    return out
