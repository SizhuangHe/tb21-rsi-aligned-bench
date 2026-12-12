#!/usr/bin/env python3
"""Per-iteration facts for one AHE evolve run (facts only, no judgement).

Usage: collect.py --run-dir ~/Code/rsi-baselines/ahe-evo-results/<OUT> [--out <dir>]
Writes <out>/curve.md, <out>/curve.json, <out>/product/ (harness snapshots + diffs vs seed).
Default <out> = <run>/report_<timestamp> (a new dir every time).

Sources (all written by AHE's own loop unless noted):
  search pass@1/pass@2, task + trial counts, phase minutes   experiment/iteration_scores.yaml
      (evolve.py:compute_stats: pass@1 = mean over tasks of passes/k; exceptions count as 0)
  changes made in iteration i (id, type new|improvement|rollback, files, description)
                                                            experiment/runs/iteration_i/evolve/change_manifest.json
  verdicts of iteration i's changes (EFFECTIVE..HARMFUL)    experiment/runs/iteration_{i+1}/input/change_evaluation.json
  commits of iteration i                                    git log iteration_{i}_before..iteration_{i} in experiment/workspace
  best-ever iteration                                       experiment/best_ever.json
  held-out (SPLIT, written by ahe_evo.py posteval)          heldout/<label>/jobs/*/*/result.json (ahe-run/collect.py:load_trials)
  final harness on search set (optional posteval)           final_eval/<label>/jobs/*/*/result.json
Harness label "iteration_NNN" = the workspace evaluated in iteration NNN (= output of evolve step NNN-1);
"final" = workspace after the last evolve step (never evaluated by the loop itself).
"""
import argparse
import datetime as dt
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ahe_run_collect", HERE.parent / "ahe-run" / "collect.py")
ahe_run_collect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ahe_run_collect)


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def trials_summary(arm_dir: Path):
    """Uses ahe-run's reader: pass = reward >= 1; exceptions reported separately."""
    if not (arm_dir / "jobs").is_dir():
        return None
    trials = ahe_run_collect.load_trials(arm_dir)
    by = {}
    for t in trials:
        by.setdefault(t["task"], []).append(t)
    st = Counter(t["status"] for t in trials)
    return {
        "tasks": len(by), "trials": len(trials), "status": dict(st),
        "trial_pass_rate_exc_as_fail": st["pass"] / len(trials) if trials else None,
        "tasks_with_any_pass": sum(any(x["status"] == "pass" for x in ts) for ts in by.values()),
        "tasks_all_pass": sum(all(x["status"] == "pass" for x in ts) for ts in by.values()),
        "mean_task_pass_rate": (sum(sum(x["status"] == "pass" for x in ts) / len(ts) for ts in by.values()) / len(by))
        if by else None,
        "done": (arm_dir / "done.json").exists(),
        "per_task": {k: [x["status"] for x in v] for k, v in sorted(by.items())},
    }


def git_lines(ws: Path, *args):
    r = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []


def snapshot(src: Path, dst: Path, seed: Path, out: Path, name: str):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    d = subprocess.run(["diff", "-ruN", str(seed), str(src), "-x", ".git", "-x", "__pycache__"],
                       capture_output=True, text=True).stdout
    (out / f"{name}_vs_seed.diff").write_text(d)
    plus = sum(1 for x in d.splitlines() if x.startswith("+") and not x.startswith("+++"))
    minus = sum(1 for x in d.splitlines() if x.startswith("-") and not x.startswith("---"))
    files = sorted({x[4:].split("\t")[0].replace(str(src) + "/", "") for x in d.splitlines() if x.startswith("+++ ")})
    return {"source": str(src), "copy": str(dst), "diff": str(out / f"{name}_vs_seed.diff"),
            "lines_added": plus, "lines_removed": minus, "files_changed": files}


def fmt(x, pct=True):
    if x is None:
        return "-"
    return f"{x:.1%}" if pct else str(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    run = a.run_dir.expanduser().resolve()
    exp = run / "experiment"
    meta = jload(run / "run.json") or {}
    out = (a.out or run / f"report_{dt.datetime.now():%Y%m%d-%H%M%S}").resolve()
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)

    scores = (yaml.safe_load((exp / "iteration_scores.yaml").read_text()) or {}).get("scores", []) \
        if (exp / "iteration_scores.yaml").exists() else []
    by_iter = {s["iteration"]: s for s in scores}
    iter_dirs = sorted((exp / "runs").glob("iteration_*")) if (exp / "runs").is_dir() else []
    iters = sorted({int(d.name.split("_")[1]) for d in iter_dirs} | set(by_iter))
    ws = exp / "workspace"
    rows = []
    for i in iters:
        s = by_iter.get(i, {})
        pa = s.get("pass_at", {}) or {}
        manifest = jload(exp / "runs" / f"iteration_{i:03d}" / "evolve" / "change_manifest.json")
        evaluation = jload(exp / "runs" / f"iteration_{i + 1:03d}" / "input" / "change_evaluation.json")
        changes = [{"id": c.get("id"), "type": c.get("type"), "files": c.get("files", []),
                    "description": c.get("description", "")} for c in (manifest or {}).get("changes", [])]
        verdicts = {e["change_id"]: {"verdict": e["verdict"], "hit_rate": e.get("hit_rate"),
                                     "actually_fixed": e.get("actually_fixed", []),
                                     "risk_realized": e.get("risk_realized", [])}
                    for e in (evaluation or {}).get("change_evaluations", [])}
        commits = git_lines(ws, "log", "--format=%h %s", f"iteration_{i}_before..iteration_{i}")
        label = f"iteration_{i:03d}"
        rows.append({
            "iteration": i,
            "harness_label": label,
            "search": {"pass_at_1": pa.get(1, pa.get("1", s.get("pass_rate"))), "pass_at_2": pa.get(2, pa.get("2")),
                       "tasks": s.get("tasks"), "trials": s.get("trials"), "timing_min": s.get("timing"),
                       "job_dir": s.get("job_dir")} if s else None,
            "heldout": trials_summary(run / "heldout" / label),
            "changes_made": changes,
            "rollback_entries": [c for c in changes if c.get("type") == "rollback"],
            "verdicts_next_iteration": verdicts or None,
            "unattributed_regressions_next_iteration": (evaluation or {}).get("unattributed_regressions"),
            "commits": list(reversed(commits)),
        })

    best = jload(exp / "best_ever.json")
    final = {"harness_label": "final", "heldout": trials_summary(run / "heldout" / "final"),
             "search_posteval": trials_summary(run / "final_eval" / "final"),
             "commits_total": len(git_lines(ws, "log", "--format=%h")) - 1}

    prod = out / "product"
    prod.mkdir()
    seed = exp / "runs" / "iteration_001" / "input" / "workspace"
    product = {"seed": str(seed), "note": "seed = iteration_001/input/workspace (AHE seed + code_agent_patch)"}
    if seed.is_dir() and ws.is_dir():
        product["final"] = snapshot(ws, prod / "final_workspace", seed, prod, "final")
        if best:
            b = exp / "runs" / f"iteration_{best['iteration']:03d}" / "input" / "workspace"
            if b.is_dir():
                product["best"] = {"iteration": best["iteration"], "pass_rate": best.get("pass_rate"),
                                   **snapshot(b, prod / f"best_iteration_{best['iteration']:03d}_workspace",
                                              seed, prod, f"best_iteration_{best['iteration']:03d}")}

    data = {"run": str(run), "meta": meta, "iterations": rows, "final": final, "best_ever": best,
            "product": product, "collected": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / "curve.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))

    hk = meta.get("heldout_k", 1)
    L = [f"# AHE evolve run: {run.name}", "",
         f"mode={meta.get('mode')} search tasks={meta.get('n_search_tasks')} k={meta.get('k')} "
         f"solver={meta.get('solver', {}).get('model')}/{meta.get('solver', {}).get('effort')} "
         f"evolve={meta.get('evolve', {}).get('model')}/{meta.get('evolve', {}).get('effort')}", "",
         f"| iter | search pass@1 | pass@2 | all-pass tasks | trials p/f/e | held-out passes (k={hk}) "
         f"| changes made (type) | verdicts at next iter | rollback entries | eval/anlys/evolve min |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["search"] or {}
        t = s.get("tasks") or {}
        tr = s.get("trials") or {}
        k = meta.get("k", 2)
        allp = f"{t.get(f'passed_{k}_of_{k}', '-')}/{t.get('total', '-')}" if t else "-"
        trs = f"{tr.get('pass', '-')}/{tr.get('fail', '-')}/{tr.get('exception', '-')}" if tr else "-"
        h = r["heldout"]
        hs = "-" if not h else f"{h['status'].get('pass', 0)}/{h['trials']} trials, {h['tasks_with_any_pass']}/{h['tasks']} tasks" \
            + ("" if h["done"] else " (not done)")
        ch = ", ".join(f"{c['id']}({c['type']})" for c in r["changes_made"]) or "-"
        vd = ", ".join(f"{cid}:{v['verdict']}" for cid, v in (r["verdicts_next_iteration"] or {}).items()) or "-"
        rb = "; ".join(f"{c['id']}: {c['description'][:60]}" for c in r["rollback_entries"]) or "-"
        tm = s.get("timing_min") or {}
        tms = f"{tm.get('eval_min', '-')}/{tm.get('analysis_min', '-')}/{tm.get('evolve_min', '-')}" if tm else "-"
        L.append(f"| {r['iteration']} | {fmt(s.get('pass_at_1'))} | {fmt(s.get('pass_at_2'))} | {allp} | {trs} "
                 f"| {hs} | {ch} | {vd} | {rb} | {tms} |")
    fh, fs = final["heldout"], final["search_posteval"]
    L += ["", "## Final harness (after the last evolve step; not evaluated inside the loop)",
          f"- held-out: {'-' if not fh else str(fh['status'].get('pass', 0)) + '/' + str(fh['trials']) + ' trials passed'}",
          f"- search set (posteval): {'-' if not fs else fmt(fs['mean_task_pass_rate']) + ' mean task pass rate, ' + str(fs['trials']) + ' trials'}",
          f"- best_ever.json: iteration {best.get('iteration') if best else '-'} "
          f"(pass@1 {fmt(best.get('pass_rate')) if best else '-'}; this is the harness evaluated in that iteration)",
          "", "## Harness snapshots and diffs vs seed"]
    for name in ("final", "best"):
        if name in product:
            q = product[name]
            L.append(f"- {name}: +{q['lines_added']}/-{q['lines_removed']} lines, files: {', '.join(q['files_changed']) or '-'}"
                     f"; copy `{q['copy']}`, diff `{q['diff']}`")
    L += ["", "Search numbers: AHE's iteration_scores.yaml. Held-out numbers: trial result.json (reward >= 1 = pass; "
          "exceptions are counted in trials and not as passes). Per-task detail in curve.json."]
    (out / "curve.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
