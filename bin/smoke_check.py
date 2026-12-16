#!/usr/bin/env python3
"""Acceptance check for a finished smoke test: ./rsi_kit.sh smoke-check [--config FILE].

Per run: snapshots/<pair>/rounds.json plus that run's rows in report/rounds.csv (the 26-column combined CSV;
the per-run snapshots/<pair>/rounds.csv has other columns). Prints one PASS/FAIL line per run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import render_photo_report

CUM_KEYS = ("cum_search_trials", "cum_search_tokens", "cum_search_cost_usd")


def _num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]] | None:
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    return (rows[0], rows[1:]) if rows else ([], [])


def _budget_exceeded(wr: Path, run_name: str, cid: str) -> bool | None:
    """True/False: the PluginRSI candidate's proposer.log / proposer_trace.jsonl does / does not show BudgetExceeded.
    None: candidate dir not found."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", run_name).strip("_")
    dirs = sorted((wr / "repos" / "pluginrsi" / "runs" / f"mai_{safe}").glob(f"*/run/candidates/{cid}"),
                  key=lambda p: p.stat().st_mtime)
    if not dirs:
        return None
    for name in ("proposer.log", "proposer_trace.jsonl"):
        fp = dirs[-1] / name
        if fp.is_file():
            text = fp.read_text(errors="ignore")
            if "BudgetExceeded" in text or "model-call budget exhausted" in text:
                return True
    return False


# ModularRSI writes "[agent_loop:<variant>] run → finished success=... failure_tag=<tag>" at the end of every agent
# session: to trial.log for a solver trial, and to agent.extra.module_trace in trajectory.json (tracing.py).
RUN_END_RE = re.compile(r"\[agent_loop:[^\]]*\] run \S+ finished success=\w+ failure_tag=(\S+)")
SOLVER_FAIL_TAGS = ("parse_error", "llm_call_failed")


def _solver_trial_tags(root: Path) -> list[str]:
    """failure_tag ('None' = finished fine) of each ModularRSI solver trial under root, read from trial.log."""
    tags = []
    for tl in sorted(root.rglob("trial.log")) if root.is_dir() else []:
        found = RUN_END_RE.findall(tl.read_text(errors="ignore"))
        if found:
            tags.append(found[-1])
    return tags


def _editor_errors(arch_root: Path) -> tuple[int, list[str]]:
    """(number of editor sessions, one line per session that ended with an LLM error). Sessions are the dirs in
    editor_logs/. Error text: first line of editor_errors.log (run_editor.py); else failure_tag=llm_call_failed at the
    end of the session's module_trace in trajectory.json."""
    ed = arch_root / "editor_logs"
    sessions = sorted(d for d in ed.iterdir() if d.is_dir()) if ed.is_dir() else []
    errs = []
    for d in sessions:
        elog = d / "editor_errors.log"
        lines = [ln for ln in elog.read_text(errors="ignore").splitlines() if " ERROR " in ln] if elog.is_file() else []
        if lines:
            errs.append(f"{d.name}: {lines[0].split(' ERROR ', 1)[1][:200]}")
            continue
        try:
            trace = json.loads((d / "trajectory.json").read_text())["agent"]["extra"]["module_trace"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        ends = [RUN_END_RE.search(f"[{t.get('module')}] {t.get('call')} {t.get('summary')}") for t in trace
                if isinstance(t, dict)]
        tags = [m.group(1) for m in ends if m]
        if tags and tags[-1] == "llm_call_failed":
            errs.append(f"{d.name}: failure_tag=llm_call_failed (no editor_errors.log)")
    return len(sessions), errs


def modularrsi_reflection_counts(wr: Path, run_name: str) -> dict[str, int] | None:
    """For a ModularRSI __merged run: solver trials, passed trials (reward 1.0), reflection points and triggered
    reflections over its slots (progress.json of each slot in the held-out rounds_manifest.json). Upstream skips a
    reflection when all pending trials passed (online_evo.py:2121, triggered=False). None if nothing is found."""
    man = wr / "modularrsi_heldout" / run_name.replace("_merged_", "_", 1) / "rounds_manifest.json"
    try:
        slots = json.loads(man.read_text()).get("slots") or {}
    except (OSError, ValueError, AttributeError):
        return None
    c = {"slots": 0, "trials": 0, "passed": 0, "reflections": 0, "triggered": 0}
    for path in slots.values():
        root = Path(path) if Path(path).is_dir() else wr / "modularrsi_out" / Path(path).name
        try:
            progress = json.loads((root / "progress.json").read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(progress, list):
            continue
        c["slots"] += 1
        for e in progress:
            if not isinstance(e, dict):
                continue
            c["trials"] += 1
            c["passed"] += (_num(e.get("reward")) or 0) >= 1
            ref = e.get("reflection")
            if isinstance(ref, dict):
                c["reflections"] += 1
                c["triggered"] += bool(ref.get("triggered"))
    return c if c["slots"] else None


def modularrsi_artifact_fails(wr: Path, run_name: str, merged: bool) -> tuple[list[str], list[str]]:
    """(fails, notes) from the ModularRSI work files that rounds.json does not cover. A slot run
    (modularrsi_out/<run_name>): FAIL when an editor session ended with an LLM error (e.g. HTTP 400), or when every
    solver trial ended with failure_tag parse_error / llm_call_failed. __merged (modularrsi_heldout/<run without
    _merged>): FAIL when every held-out trial ended that way."""
    fails: list[str] = []
    notes: list[str] = []
    root = wr / "modularrsi_heldout" / run_name.replace("_merged_", "_", 1) if merged else wr / "modularrsi_out" / run_name
    if not root.is_dir():
        return fails, notes
    if not merged:
        n_sess, errs = _editor_errors(root)
        if errs:
            fails.append(f"editor LLM error in {len(errs)}/{n_sess} session(s), first: {errs[0]}")
    tags = _solver_trial_tags(root)
    bad = [t for t in tags if t in SOLVER_FAIL_TAGS]
    what = "held-out" if merged else "solver"
    if tags and len(bad) == len(tags):
        counts = ", ".join(f"{t}={bad.count(t)}" for t in SOLVER_FAIL_TAGS if t in bad)
        fails.append(f"all {len(tags)} {what} trials ended with failure_tag {counts}")
    elif bad:
        notes.append(f"{len(bad)}/{len(tags)} {what} trials ended with failure_tag parse_error or llm_call_failed")
    return fails, notes


def check_run(wr: Path, snap_dir: Path, header: list[str] | None, csv_rows: list[list[str]],
              slot: bool = False) -> tuple[bool, list[str]]:
    """slot=True: a ModularRSI slot run. Held-out runs only on <pair>__merged, and a slot without a promotion has
    only round 0, so a slot gets the CSV and cum_search checks but not the round 1 and score_test checks."""
    fails: list[str] = []
    notes: list[str] = []
    jp = snap_dir / "rounds.json"
    if not jp.is_file():
        return False, [f"no rounds.json in {snap_dir.name}"]
    payload = json.loads(jp.read_text())
    fw, run_name = payload.get("framework"), payload.get("run_name")
    rounds = payload.get("rounds") or []
    if header is None:
        return False, ["no report/rounds.csv"]
    if header != render_photo_report.CSV_HEADER:
        fails.append(f"rounds.csv has {len(header)} columns, expected {len(render_photo_report.CSV_HEADER)} canonical")
    idx = {c: i for i, c in enumerate(header)}
    rows = [r for r in csv_rows if len(r) > 1 and r[:2] == [fw, run_name]]
    if not rows:
        return False, fails + [f"no rows for {fw}/{run_name} in rounds.csv"]
    if any(len(r) != len(render_photo_report.CSV_HEADER) for r in rows):
        fails.append("a rounds.csv row does not have 26 cells")
    cell = lambda r, k: (r[idx[k]] if k in idx and idx[k] < len(r) else "")  # noqa: E731
    by_round = {cell(r, "round"): r for r in rows}
    json_rounds = {r.get("round") for r in rounds}
    for n in ((0,) if slot else (0, 1)):
        if str(n) not in by_round:
            fails.append(f"round {n} missing in rounds.csv")
        if n not in json_rounds:
            fails.append(f"round {n} missing in rounds.json")
    no_harness = []
    if slot:
        notes.append(f"slot: rounds {','.join(cell(r, 'round') for r in rows)}, held-out is on __merged")
    for r in ([] if slot else rows):
        n = cell(r, "round")
        if cell(r, "score_test") != "":
            continue
        if n == "0" or cell(r, "loc_total") != "":
            fails.append(f"round {n}: score_test empty")
        else:
            no_harness.append(n)
    no_h1 = not slot and "1" in no_harness  # round 1 must be an evaluated harness; other rows may lack one
    if no_h1:
        no_harness.remove("1")
    if no_harness:
        notes.append("no harness, score_test empty: round " + ",".join(no_harness))
    if fw == "pluginrsi" and "1" in by_round:
        r1 = by_round["1"]
        status, acc = cell(r1, "candidate_status"), cell(r1, "accepted")
        msg = f"round 1: {status}"
        if status == "rejected":
            j1 = next((x for x in rounds if x.get("round") == 1), {})
            why = [str(j1.get("candidate_reason") or "no reason")]
            cid = str(j1.get("label") or "").split(" ")[0]
            be = _budget_exceeded(wr, str(run_name), cid) if cid else None
            why.append("BudgetExceeded" if be else "run dir not found" if be is None else "no BudgetExceeded")
            msg += f" ({', '.join(why)})"
        msg += f", accepted={acc or 'None'}"
        (fails if no_h1 else notes).append(msg + (", no evaluated harness" if no_h1 else ""))
        no_h1 = False
    if no_h1:
        fails.append("round 1: no evaluated harness (loc_total or score_test empty)")
    last = rows[-1]
    summ = payload.get("summary") or {}
    # No real search work: the run crashed before any model call (e.g. container start failed for every trial).
    # Only judged when something is logged: trials and tokens both 0 / empty, or total_tokens exactly 0.
    zero = lambda v: _num(v) in (None, 0.0)  # noqa: E731
    if not slot:
        if zero(cell(last, "cum_search_trials")) and zero(cell(last, "cum_search_tokens")):
            rc = modularrsi_reflection_counts(wr, str(run_name)) if fw == "modularrsi" else None
            if rc and rc["triggered"] == 0 and rc["reflections"] and rc["trials"] and rc["passed"] == rc["trials"]:
                fails.append(f"no reflection ran: all {rc['trials']} solver trials in {rc['slots']} slot(s) passed, so "
                             f"upstream skipped all {rc['reflections']} reflection point(s) and the editor was not "
                             "tested; use train tasks the model fails (SMOKE_TRAIN_IDS)")
            elif rc and rc["triggered"] == 0 and rc["trials"]:
                fails.append(f"no reflection ran ({rc['passed']}/{rc['trials']} solver trials passed, "
                             f"{rc['reflections']} reflection point(s), none triggered)")
            else:
                fails.append("no search work recorded (cum_search_trials and cum_search_tokens are 0 or empty)")
        elif _num(summ.get("total_tokens")) == 0:
            fails.append("summary.total_tokens is 0")
        elif fw == "modularrsi" and zero(cell(last, "cum_search_tokens")):
            fails.append("no reflection with tokens in any slot (cum_search_tokens is 0 or empty)")
        # held-out trials that crashed (exception_info in the harbor result) still score 0.0
        for r in rounds:
            ne, nt = r.get("heldout_n_errors"), r.get("heldout_n_trials")
            if isinstance(ne, int) and ne > 0:
                if isinstance(nt, int) and ne >= nt:
                    fails.append(f"round {r.get('round')}: all {ne} held-out trials crashed")
                else:
                    notes.append(f"round {r.get('round')}: {ne} held-out trial(s) crashed")
    if fw == "modularrsi":
        art_fails, art_notes = modularrsi_artifact_fails(wr, str(run_name), merged=not slot)
        fails += art_fails
        notes += art_notes
    for k in CUM_KEYS:
        a, b = _num(summ.get(k + "_end")), _num(cell(last, k))
        if a != b:
            fails.append(f"summary.{k}_end={summ.get(k + '_end')} != last row {k}={cell(last, k) or None}")
    return not fails, fails + notes


def check_workdir(wr: Path, pairs: list[str] | None = None) -> int:
    """Print one line per run; return the number of FAIL lines. pairs = expected snapshot names (<framework>__<slug>);
    default: every snapshots/* dir plus the pairs named in run_status.json."""
    snaps = wr / "snapshots"
    all_dirs = sorted(d for d in snaps.glob("*") if d.is_dir()) if snaps.is_dir() else []
    if pairs is None:
        st = wr / "run_status.json"
        pairs = sorted(json.loads(st.read_text())) if st.is_file() else []
        # a ModularRSI dir <fw>__<slug>__<slot> belongs to pair <fw>__<slug>
        pair_of = lambda n: "__".join(n.split("__")[:2]) if n.startswith("modularrsi__") else n  # noqa: E731
        pairs += sorted({pair_of(d.name) for d in all_dirs if not any(d.name == p or d.name.startswith(p + "__") for p in pairs)})
    st = json.loads((wr / "run_status.json").read_text()) if (wr / "run_status.json").is_file() else {}
    csv_data = _read_csv(wr / "report" / "rounds.csv")
    header, csv_rows = csv_data if csv_data else (None, [])
    n_pass = n_fail = 0
    if not pairs:
        print("FAIL: no runs found (no snapshots/ dirs or run_status.json entries)")
        n_fail = 1
    for p in pairs:
        entry = st.get(p) if isinstance(st.get(p), dict) else None
        if entry and entry.get("status") != "ok":  # snapshot dirs of a failed run may be stale
            print(f"FAIL {p}: run status {entry.get('status')}: {str(entry.get('error') or '')[:120]}")
            n_fail += 1
            continue
        # ModularRSI writes one dir per slot (<pair>__<slot>) and <pair>__merged
        dirs = [d for d in all_dirs if d.name == p or (p.startswith("modularrsi__") and d.name.startswith(p + "__"))]
        mr = p.startswith("modularrsi__")
        results = [check_run(wr, d, header, csv_rows, slot=mr and not d.name.endswith("__merged")) for d in dirs] \
            or [(False, [f"no snapshot dir for {p}"])]
        if mr and dirs and not any(d.name.endswith("__merged") for d in dirs):
            dirs, results = dirs + [Path(p + "__merged")], results + [(False, ["no __merged snapshot (ModularRSI held-out)"])]
        for d, (ok, msgs) in zip(dirs or [Path(p)], results):
            print(f"{'PASS' if ok else 'FAIL'} {d.name}" + (": " + "; ".join(msgs) if msgs else ""))
            n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    print(f"[smoke-check] {n_pass} PASS / {n_fail} FAIL ({wr})")
    return n_fail


def main() -> int:
    import runner
    ap = argparse.ArgumentParser(description="Check a finished smoke test (no model calls).")
    ap.add_argument("--config", default=str(runner.KIT_DIR / "config.env"))
    args = ap.parse_args()
    cfg = runner.smoke_settings(runner.load_config(Path(args.config)), dict(os.environ))
    return 1 if check_workdir(runner.work_root(cfg)) else 0


if __name__ == "__main__":
    sys.exit(main())
