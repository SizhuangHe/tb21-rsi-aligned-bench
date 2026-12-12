#!/usr/bin/env python3
"""Aggregate harbor trial results for the seed vs evolved AHE arms (facts only).

Usage: collect.py --out-dir ~/Code/rsi-baselines/ahe-results/<OUT> [--repeats 5] [--json file]

Reads <out-dir>/{seed,evolved}/jobs/*/<trial>/result.json. Per trial:
  pass      verifier reward >= 1
  fail      reward < 1, no exception
  timeout   exception type ending in TimeoutError (reported per type)
  error     any other exception
  noreward  no exception and no reward
View A: a trial with an exception counts as not passed.
View B: trials with an exception are dropped from per-task rates (tasks with no
valid trial appear in "not paired").
Repeat index = rank of the trial by started_at within its task (a label only).
Paired difference = evolved - seed, bootstrap over tasks present in both arms.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ("seed", "evolved")


def load_trials(arm_dir: Path):
    trials = []
    for f in sorted((arm_dir / "jobs").glob("*/*/result.json")):
        try:
            d = json.loads(f.read_text())
        except Exception as e:  # reported, not dropped
            trials.append({"task": f.parent.name, "status": "unreadable", "exc": str(e)[:80],
                           "started": "", "reward": None})
            continue
        if "trial_name" not in d or "task_name" not in d:
            continue
        exc = (d.get("exception_info") or {}).get("exception_type")
        rewards = (d.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward", next(iter(rewards.values()), None)) if rewards else None
        if exc:
            status = "timeout" if exc.endswith("TimeoutError") else "error"
        elif reward is None:
            status = "noreward"
        else:
            status = "pass" if reward >= 1 else "fail"
        trials.append({"task": d["task_name"], "status": status, "exc": exc,
                       "started": d.get("started_at") or "", "reward": reward})
    return trials


def per_task(trials):
    by = defaultdict(list)
    for t in trials:
        by[t["task"]].append(t)
    for ts in by.values():
        ts.sort(key=lambda x: x["started"])
        for i, t in enumerate(ts):
            t["rep"] = i
    return by


def valid(ts):
    return [t for t in ts if t["status"] in ("pass", "fail")]


def rates(by, valid_only):
    r = {}
    for task, ts in by.items():
        use = valid(ts) if valid_only else ts
        if use:
            r[task] = sum(t["status"] == "pass" for t in use) / len(use)
    return r


def mean(r):
    return sum(r.values()) / len(r) if r else None


def rate(xs):
    return sum(t["status"] == "pass" for t in xs) / len(xs) if xs else None


def bootstrap(a, b, n, seed=0):
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return None
    diffs = [b[t] - a[t] for t in tasks]
    rng = random.Random(seed)
    m = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(m)) / m for _ in range(n))
    return {"n_tasks": m, "mean_diff": sum(diffs) / m,
            "ci95": [means[int(0.025 * n)], means[int(0.975 * n) - 1]]}


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=5, help="expected trials per task (for the missing count)")
    p.add_argument("--json", type=Path, help="also write the numbers here")
    p.add_argument("--boot", type=int, default=10000)
    a = p.parse_args()

    data, report = {}, {}
    for arm in ARMS:
        d = a.out_dir / arm
        if not (d / "jobs").is_dir():
            print(f"[skip] no {d}/jobs", file=sys.stderr)
            continue
        trials = load_trials(d)
        by = per_task(trials)
        data[arm] = by
        reps = {}
        for k in range(a.repeats):
            xs = [t for ts in by.values() for t in ts if t["rep"] == k]
            reps[k + 1] = {"n_trials": len(xs), "pass_rate_all": rate(xs), "pass_rate_valid": rate(valid(xs))}
        report[arm] = {
            "tasks": len(by), "trials": len(trials),
            "status": dict(Counter(t["status"] for t in trials)),
            "exception_types": dict(Counter(t["exc"] for t in trials if t["exc"])),
            "missing_vs_repeats": sum(max(0, a.repeats - len(ts)) for ts in by.values()),
            "per_repeat": reps,
            "mean_task_rate_all": mean(rates(by, False)),
            "mean_task_rate_valid": mean(rates(by, True)),
        }

    for arm, r in report.items():
        print(f"== {arm}: {r['tasks']} tasks, {r['trials']} trials, missing vs --repeats: {r['missing_vs_repeats']}")
        print("   status:", r["status"])
        print("   exceptions:", r["exception_types"] or "none")
        for k, v in r["per_repeat"].items():
            print(f"   repeat {k}: n={v['n_trials']} pass_rate(all)={fmt(v['pass_rate_all'])} "
                  f"pass_rate(valid)={fmt(v['pass_rate_valid'])}")
        print(f"   mean of per-task rates: all={fmt(r['mean_task_rate_all'])} valid={fmt(r['mean_task_rate_valid'])}")

    if len(data) == 2:
        paired = {}
        for view, only_valid in (("A_exceptions_count_as_fail", False), ("B_exceptions_dropped", True)):
            ra, rb = rates(data["seed"], only_valid), rates(data["evolved"], only_valid)
            res = bootstrap(ra, rb, a.boot)
            unpaired = sorted(set(ra) ^ set(rb))
            paired[view] = {**(res or {}), "not_paired": unpaired}
            print(f"== paired {view}: evolved - seed")
            if res:
                print(f"   tasks={res['n_tasks']} mean_diff={res['mean_diff']:+.4f} "
                      f"bootstrap95=[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}] (B={a.boot}, rng seed 0)")
            if unpaired:
                print(f"   not paired ({len(unpaired)}): {', '.join(unpaired)}")
        report["paired"] = paired
        print("== per task (pass/n; seed -> evolved)")

        def cell(by, t):
            ts = by.get(t, [])
            s = Counter(x["status"] for x in ts)
            extra = "".join(f" {k}={v}" for k, v in s.items() if k not in ("pass", "fail"))
            return f"{s['pass']}/{len(ts)}{extra}"

        for t in sorted(set(data["seed"]) | set(data["evolved"])):
            print(f"   {t}: {cell(data['seed'], t)} -> {cell(data['evolved'], t)}")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
