#!/usr/bin/env python3
"""Zero-API offline self-test using REAL upstream file layouts, schemas, killpg timeout, and rounds.csv / PHOTO_SUMMARY.html checks."""
from __future__ import annotations

import copy
import csv
import datetime
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BIN = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN))
import gemini_probe  # noqa: E402
import mh_litellm_proposer  # noqa: E402
import modularrsi_rounds  # noqa: E402
import render_photo_report  # noqa: E402
import runner  # noqa: E402
import smoke_check  # noqa: E402
import snapshot_collector  # noqa: E402


def smoke_selftest(tmp: Path, gm_payload: dict) -> None:
    """`smoke` settings and the smoke acceptance check (offline fixtures)."""
    import contextlib
    # settings: forced values, SMOKE_TRAIN_IDS (env > config > default), WORK_ROOT rule
    base = {"ITERATIONS": "20", "MAX_RUN_SECONDS": "600", "ALIGNED_HELDOUT_TASKS": "0", "WORK_ROOT": "/full/work",
            "ALIGNED_TRAIN_IDS": "x", "AHE_TARGET_PASS_RATE": "0.9", "MODELS": "m"}
    st = runner.smoke_settings(base, {})
    assert (st["ITERATIONS"], st["MAX_RUN_SECONDS"], st["ALIGNED_HELDOUT_TASKS"], st["AHE_TARGET_PASS_RATE"]) == ("1", "0", "1", "1.01"), st
    assert st["ALIGNED_TRAIN_IDS"] == runner.SMOKE_TRAIN_IDS == "cancel-async-tasks,chess-best-move" and st["MODELS"] == "m"
    assert st["WORK_ROOT"] == str(runner.KIT_DIR / "work-smoke"), st["WORK_ROOT"]  # config WORK_ROOT (full run) ignored
    assert runner.smoke_settings({**base, "SMOKE_TRAIN_IDS": "a,b"}, {})["ALIGNED_TRAIN_IDS"] == "a,b"
    assert runner.smoke_settings({**base, "SMOKE_TRAIN_IDS": "a,b"}, {"SMOKE_TRAIN_IDS": "c"})["ALIGNED_TRAIN_IDS"] == "c"
    assert runner.smoke_settings({**base, "SMOKE_WORK_ROOT": "/cfg"}, {})["WORK_ROOT"] == "/cfg"
    assert runner.smoke_settings({**base, "SMOKE_WORK_ROOT": "/cfg"}, {"SMOKE_WORK_ROOT": "/env"})["WORK_ROOT"] == "/env"
    assert base["ITERATIONS"] == "20"  # input not modified
    # ModularRSI epochs = ceil(iters * reflect_every / tasks): reflect_every = number of smoke train ids -> 1 epoch
    assert st["MODULARRSI_REFLECT_EVERY"] == "2", st
    assert runner.smoke_settings({**base, "ALIGNED_TRAIN_IDS": "x"}, {"SMOKE_TRAIN_IDS": "a,b,c"})["MODULARRSI_REFLECT_EVERY"] == "3"
    assert runner.smoke_settings({**base, "SMOKE_MODULARRSI_REFLECT_EVERY": "4"}, {})["MODULARRSI_REFLECT_EVERY"] == "4"
    assert runner.smoke_settings({**base, "SMOKE_MODULARRSI_REFLECT_EVERY": "4"}, {"SMOKE_MODULARRSI_REFLECT_EVERY": "5"})["MODULARRSI_REFLECT_EVERY"] == "5"
    # framework_ready: a repos/<fw> dir without its venv python counts as missing; ahe-evo-run refresh keeps .venv
    rd = tmp / "ready_wr"
    for fw in ("meta-harness", "pluginrsi", "modularrsi", "ahe"):
        assert not runner.framework_ready(rd, fw)
        (rd / "repos" / fw).mkdir(parents=True)
    assert not any(runner.framework_ready(rd, fw) for fw in ("meta-harness", "pluginrsi", "modularrsi", "ahe"))
    venv_py = {"meta-harness": "meta-harness/reference_examples/terminal_bench_2/.venv/bin/python",
               "pluginrsi": "pluginrsi/.venv/bin/python", "modularrsi": "modularrsi/.venv/bin/python",
               "ahe": "ahe/.venv/bin/python"}
    for fw, rel in venv_py.items():
        (rd / "repos" / rel).parent.mkdir(parents=True, exist_ok=True)
        (rd / "repos" / rel).write_text("")
        assert runner.framework_ready(rd, fw), fw
    (rd / "repos" / "ahe-evo-run").mkdir()
    assert not runner.framework_ready(rd, "ahe")  # with the adapter staged, ahe-evo-run/.venv is the interpreter
    (rd / "repos" / "ahe-evo-run" / ".venv" / "bin").mkdir(parents=True)
    (rd / "repos" / "ahe-evo-run" / ".venv" / "bin" / "python").write_text("")
    assert runner.framework_ready(rd, "ahe")
    bd = tmp / "ready_bundle"
    (bd / "ahe_local_docker" / "ahe-evo-run").mkdir(parents=True)
    (bd / "ahe_local_docker" / "ahe-evo-run" / "ahe_evo.py").write_text("new")
    (rd / "repos" / "ahe-evo-run" / "ahe_evo.py").write_text("old")
    runner.refresh_ahe_evo_run(rd / "repos", bd)
    assert (rd / "repos" / "ahe-evo-run" / "ahe_evo.py").read_text() == "new"
    assert (rd / "repos" / "ahe-evo-run" / ".venv" / "bin" / "python").exists()
    runner.refresh_ahe_evo_run(rd / "repos", None)  # no bundle: nothing to refresh
    # reused repos/modularrsi gets the bundled source (editable install), keeps .venv and files not in the bundle
    (bd / "repos" / "modularrsi" / "src" / "harbor").mkdir(parents=True)
    (bd / "repos" / "modularrsi" / "src" / "harbor" / "lite_llm.py").write_text("new")
    mr_dest = rd / "repos" / "modularrsi"
    (mr_dest / "src" / "harbor").mkdir(parents=True)
    (mr_dest / "src" / "harbor" / "lite_llm.py").write_text("old")
    (mr_dest / "src" / "harbor" / "local_only.py").write_text("keep")
    runner.refresh_modularrsi(rd / "repos", bd)
    assert (mr_dest / "src" / "harbor" / "lite_llm.py").read_text() == "new"
    assert (mr_dest / "src" / "harbor" / "local_only.py").read_text() == "keep"
    assert (mr_dest / ".venv" / "bin" / "python").exists()
    runner.refresh_modularrsi(rd / "repos", None)  # no bundle: nothing to refresh
    runner.refresh_modularrsi(tmp / "no_such_repos", bd)  # no checkout yet: download_frameworks copies the bundle
    assert not (tmp / "no_such_repos").exists()
    # gemini-probe: default prompts = first solver agent/episode-0 and first editor_logs episode-0 prompt,
    # outside *.prev* when the current smoke has one; solver temperature as the ModularRSI solver sends it
    gp = tmp / "probe_wr"
    for rel in ("modularrsi_out/g_tools.prev1/solver/t0/r0/j/t0__a/agent/episode-0/prompt.txt",
                "modularrsi_out/g_tools/solver/t1/r0/j/t1__b/agent/episode-0/prompt.txt",
                "modularrsi_out/g_tools/solver/t1/r0/j/t1__b/agent/episode-1/prompt.txt",
                "modularrsi_out/g_tools/solver/t0/r0/j/other/episode-0/prompt.txt",
                "modularrsi_out/g_tools.prev1/editor_logs/gen_1_c/episode-0/prompt.txt",
                "modularrsi_heldout/g_h/jobs/r000/h0__a/agent/episode-0/prompt.txt"):
        (gp / rel).parent.mkdir(parents=True, exist_ok=True)
        (gp / rel).write_text(rel)
    assert [str(p.relative_to(gp)) for p in gemini_probe.find_prompts(gp)] == [
        "modularrsi_out/g_tools/solver/t1/r0/j/t1__b/agent/episode-0/prompt.txt",
        "modularrsi_out/g_tools.prev1/editor_logs/gen_1_c/episode-0/prompt.txt"]
    assert gemini_probe.find_prompts(tmp / "no_such_wr") == []
    pt = gemini_probe.probe_temperature
    assert pt({}, "gemini-4-hydrogen") == 0.0 and pt({"MODULARRSI_SOLVER_TEMPERATURE": "unset"}, "gemini-4-hydrogen") is None
    assert pt({"MODULARRSI_SOLVER_TEMPERATURE": "0.3"}, "gemini-4-neon") == 0.3 and pt({}, "claude-haiku-5-5") is None
    gp_cfg = tmp / "probe_config.env"
    gp_cfg.write_text("USE_CUSTOM_GATEWAY=1\nCUSTOM_BASE_URL=http://127.0.0.1:9\nCUSTOM_API_KEY=k\n")
    with contextlib.redirect_stderr(io.StringIO()) as gp_err:
        assert gemini_probe.main(["--config", str(gp_cfg), "--python", str(tmp / "no_py"), "-n", "1"]) == 2
        assert gemini_probe.main(["--config", str(gp_cfg), "--modes", "plain,bogus"]) == 2
    assert "missing" in gp_err.getvalue() and "unknown mode" in gp_err.getvalue()
    # a smoke re-run moves the previous smoke's ModularRSI / AHE output aside (.prev<N>); a full run resumes from it
    assert runner.smoke_settings({}, {})["SMOKE_FRESH"] == "1"
    assert runner.smoke_settings({"SKIP_DONE": "1"}, {})["SMOKE_FRESH"] == "0"
    # SMOKE_MODULARRSI_MODULE: environment, then config, else the config's MODULARRSI_MODULE (default all)
    assert runner.smoke_settings({}, {})["MODULARRSI_MODULE"] == "all"
    assert runner.smoke_settings({"MODULARRSI_MODULE": "tools"}, {})["MODULARRSI_MODULE"] == "tools"
    assert runner.smoke_settings({"MODULARRSI_MODULE": "tools", "SMOKE_MODULARRSI_MODULE": "observation"}, {})["MODULARRSI_MODULE"] == "observation"
    assert runner.smoke_settings({"SMOKE_MODULARRSI_MODULE": "observation"}, {"SMOKE_MODULARRSI_MODULE": "agent_loop"})["MODULARRSI_MODULE"] == "agent_loop"
    # dest_dir: moved out of the parent dir (old snapshot dirs leave snapshots/, which the report globs)
    sv = tmp / "move_snap" / "snapshots"
    for n in ("modularrsi__g__tools", "modularrsi__g__merged"):
        (sv / n).mkdir(parents=True)
    with contextlib.redirect_stdout(io.StringIO()):
        mvd = runner.move_aside_previous({"SMOKE_FRESH": "1"}, sorted(sv.iterdir()), "t", dest_dir=sv.parent / "snapshots-prev")
    assert mvd == [sv.parent / "snapshots-prev" / f"{n}.prev1" for n in ("modularrsi__g__merged", "modularrsi__g__tools")], mvd
    assert not any(sv.iterdir())
    mv = tmp / "move_aside"
    for sub in ("modularrsi_out/r1", "modularrsi_heldout/h1", "ahe_out/a1"):
        (mv / sub).mkdir(parents=True)
        (mv / sub / "progress.json").write_text("[]")
    targets = [mv / "modularrsi_out" / "r1", mv / "modularrsi_heldout" / "h1", mv / "ahe_out" / "a1", mv / "absent"]
    with contextlib.redirect_stdout(io.StringIO()):
        assert runner.move_aside_previous({}, targets, "t") == []  # full run: no SMOKE_FRESH
        assert runner.move_aside_previous({"SMOKE_FRESH": "0"}, targets, "t") == []  # smoke --skip-done
        assert all(p.is_dir() for p in targets[:3])
        moved = runner.move_aside_previous({"SMOKE_FRESH": "1"}, targets, "t")
    assert moved == [p.with_name(p.name + ".prev1") for p in targets[:3]], moved
    assert not any(p.exists() for p in targets) and all((d / "progress.json").is_file() for d in moved)
    targets[0].mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        assert runner.move_aside_previous({"SMOKE_FRESH": "1"}, targets, "t") == [targets[0].with_name("r1.prev2")]
    # argument assembly through main(): default 4 frameworks, subset, --models; runners are stubbed
    seen: list[tuple] = []
    old_runners, old_check, old_report = dict(runner.RUNNERS), smoke_check.check_workdir, runner.build_combined_report
    old_dl, old_refresh = runner.download_frameworks, runner.refresh_ahe_evo_run
    old_refresh_mr = runner.refresh_modularrsi
    runner.download_frameworks = lambda cfg, targets: seen.append(("download", tuple(targets)))
    runner.refresh_ahe_evo_run = lambda repos, bundle: seen.append(("refresh", str(repos)))
    runner.refresh_modularrsi = lambda repos, bundle: seen.append(("refresh", str(repos), "modularrsi"))
    cfg_fp = tmp / "smoke_cfg.env"
    cfg_fp.write_text("GEMINI_API_KEY=dummy\nANTHROPIC_API_KEY=dummy\nMODELS=claude-haiku-5-5\nITERATIONS=20\n"
                      f"WORK_ROOT={tmp / 'smoke_full'}\nSMOKE_WORK_ROOT={tmp / 'smoke_wr'}\n")
    fresh: list[str] = []
    for fw in list(runner.RUNNERS):
        runner.RUNNERS[fw] = lambda cfg, iters, spec, snap_dir, fw=fw: fresh.append(cfg.get("SMOKE_FRESH", "")) or seen.append(
            (fw, iters, spec.slug, cfg["ALIGNED_TRAIN_IDS"], cfg["MAX_RUN_SECONDS"], cfg["ALIGNED_HELDOUT_TASKS"], cfg["WORK_ROOT"])) or snap_dir / "rounds.json"
    smoke_check.check_workdir = lambda wr, pairs=None: seen.append(("check", tuple(pairs))) or 0
    runner.build_combined_report = lambda cfg: 0
    old_argv, old_env = sys.argv, os.environ.get("SMOKE_TRAIN_IDS")
    os.environ.pop("SMOKE_TRAIN_IDS", None)
    try:
        def smoke(*args: str) -> int:
            seen.clear()
            sys.argv = ["runner.py", "smoke", "--config", str(cfg_fp), *args]
            with contextlib.redirect_stdout(io.StringIO()):
                return runner.main()
        (tmp / "smoke_wr" / "repos").mkdir(parents=True)
        for fw in runner.SMOKE_FRAMEWORKS:
            (tmp / "smoke_wr" / "repos" / fw).mkdir()
        assert smoke("ahe") == 0 and ("download", ("ahe",)) in seen, seen  # dirs without .venv are missing
        for fw, rel in venv_py.items():
            (tmp / "smoke_wr" / "repos" / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / "smoke_wr" / "repos" / rel).write_text("")
        assert smoke("ahe") == 0 and not any(x[0] == "download" for x in seen) and ("refresh", str((tmp / "smoke_wr" / "repos").resolve())) in seen, seen
        assert not any(x[2:] == ("modularrsi",) for x in seen if x[0] == "refresh"), seen  # smoke ahe only
        assert smoke() == 0 and not any(x[0] == "download" for x in seen), seen
        assert ("refresh", str((tmp / "smoke_wr" / "repos").resolve()), "modularrsi") in seen, seen
        runs = [x for x in seen if x[0] not in ("check", "refresh")]
        assert [x[0] for x in runs] == ["pluginrsi", "modularrsi", "ahe", "meta-harness"], runs
        assert all(x[1:] == (1, "claude-haiku-5-5", runner.SMOKE_TRAIN_IDS, "0", "1", str(tmp / "smoke_wr")) for x in runs), runs
        assert seen[-1] == ("check", tuple(f"{fw}__claude-haiku-5-5" for fw in ("pluginrsi", "modularrsi", "ahe", "meta-harness"))), seen[-1]
        assert smoke("ahe", "pluginrsi", "--models", "gemini-4-hydrogen", "--iters", "5")== 0
        assert [(x[0], x[1], x[2]) for x in seen if x[0] not in ("check", "refresh")] == [("ahe", 1, "gemini-4-hydrogen"), ("pluginrsi", 1, "gemini-4-hydrogen")], seen
        os.environ["SMOKE_TRAIN_IDS"] = "t1,t2"
        smoke("ahe")
        assert [x for x in seen if x[0] == "ahe"][0][3] == "t1,t2", seen
        check_fails = smoke_check.check_workdir
        smoke_check.check_workdir = lambda wr, pairs=None: 2
        assert smoke("ahe") == 1  # a failed acceptance check gives a non-zero exit
        smoke_check.check_workdir = check_fails
        # the PR "How to run" forms: --models before or after the framework list
        for args in (("--models", "gemini-4-hydrogen", "modularrsi", "ahe", "meta-harness"),
                     ("modularrsi", "ahe", "meta-harness", "--models", "gemini-4-hydrogen")):
            assert smoke(*args) == 0
            assert [(x[0], x[2]) for x in seen if x[0] not in ("check", "refresh")] == [
                ("modularrsi", "gemini-4-hydrogen"), ("ahe", "gemini-4-hydrogen"), ("meta-harness", "gemini-4-hydrogen")], (args, seen)
        # SMOKE_FRESH reaches the runners: smoke yes, smoke --skip-done no
        fresh.clear()
        smoke("modularrsi", "ahe")
        assert fresh == ["1", "1"], fresh
        fresh.clear()
        smoke("modularrsi", "ahe", "--skip-done")
        assert fresh == ["0", "0"], fresh
        # a full run also refreshes a reused ModularRSI checkout (run has no download step), and resumes (no SMOKE_FRESH)
        seen.clear()
        fresh.clear()
        sys.argv = ["runner.py", "run", "--config", str(cfg_fp), "modularrsi"]
        with contextlib.redirect_stdout(io.StringIO()):
            runner.main()
        assert ("refresh", str((tmp / "smoke_full" / "repos").resolve()), "modularrsi") in seen, seen
        assert fresh == [""], fresh
    finally:
        sys.argv = old_argv
        runner.RUNNERS.update(old_runners)
        smoke_check.check_workdir, runner.build_combined_report = old_check, old_report
        runner.download_frameworks, runner.refresh_ahe_evo_run = old_dl, old_refresh
        runner.refresh_modularrsi = old_refresh_mr
        os.environ.pop("SMOKE_TRAIN_IDS", None)
        if old_env is not None:
            os.environ["SMOKE_TRAIN_IDS"] = old_env

    # acceptance check on fixture dirs
    def row(n: int, **kw: object) -> dict:
        r = {"round": n, "loc_total": 100 + n, "active_bundle_loc": 100 + n, "added": 0, "removed": 0, "edited": 0,
             "score_val": 0.5, "score_test": 0.5, "cum_search_trials": 4 * (n + 1), "cum_search_tokens": 1000 * (n + 1),
             "cum_search_cost_usd": None}
        r.update(kw)
        return r

    def make(wr: Path, runs: list[tuple[str, str, list[dict]]], csv_runs: list[dict] | None = None, write_csv: bool = True) -> None:
        payloads = []
        for fw, name, rounds in runs:
            pl = snapshot_collector.summarize_rounds(fw, name, rounds)
            payloads.append(pl)
            (wr / "snapshots" / f"{fw}__{name}").mkdir(parents=True, exist_ok=True)
            (wr / "snapshots" / f"{fw}__{name}" / "rounds.json").write_text(json.dumps(pl))
        (wr / "report").mkdir(parents=True, exist_ok=True)
        if write_csv:
            (wr / "report" / "rounds.csv").write_text(render_photo_report.build_rounds_csv(csv_runs or payloads)[0], newline="")

    def check(wr: Path) -> tuple[int, list[str]]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            n = smoke_check.check_workdir(wr)
        return n, buf.getvalue().splitlines()

    good = tmp / "sc_good"
    pl_rows = [row(0, candidate_status="seed", accepted=True), row(1, candidate_status="evaluated", accepted=True)]
    make(good, [("pluginrsi", "pp_tb21_m2_1r", pl_rows), ("ahe", "pp_tb21_m2_1r", [row(0), row(1)]),
                ("meta-harness", "pp_tb21_m2_1r", [row(0), row(1)])])
    (good / "run_status.json").write_text(json.dumps({f"{fw}__pp_tb21_m2_1r": {"status": "ok"} for fw in ("pluginrsi", "ahe", "meta-harness")}))
    n_bad, out = check(good)
    assert n_bad == 0 and sum(ln.startswith("PASS") for ln in out) == 3, out
    assert "PASS pluginrsi__pp_tb21_m2_1r: round 1: evaluated, accepted=True" in out, out
    assert out[-1].startswith("[smoke-check] 3 PASS / 0 FAIL"), out[-1]
    print("[selftest] smoke-check on the passing fixture:\n  " + "\n  ".join(out))
    # PluginRSI round 1 rejected before evaluation (the Gemini 4 c000009 fixture): FAIL with the diagnosis
    gm_name = gm_payload["run_name"]
    gm_safe = gm_name.replace(".", "_")
    gmw = tmp / "sc_gm_rejected"
    log = gmw / "repos" / "pluginrsi" / "runs" / f"mai_{gm_safe}" / "r1" / "run" / "candidates" / "c000009" / "proposer.log"
    log.parent.mkdir(parents=True)
    log.write_text("Traceback ...\npluginrsi.runtime.BudgetExceeded: solver model-call budget exhausted\n")
    make(gmw, [("pluginrsi", gm_name, gm_payload["rounds"])])
    n_bad, out = check(gmw)
    assert n_bad == 1 and out[0] == ("FAIL pluginrsi__" + gm_name + ": round 1: rejected (proposal_failed, BudgetExceeded), "
                                     "accepted=False, no evaluated harness"), out
    print("[selftest] smoke-check, PluginRSI candidate rejected before evaluation:\n  " + "\n  ".join(out))
    nr = [row(0, candidate_status="seed", accepted=True),
          row(1, loc_total=None, active_bundle_loc=None, score_test=None, candidate_status="no_recomposition_candidate", accepted=False)]
    wr_nr = tmp / "sc_no_recomp"
    make(wr_nr, [("pluginrsi", "nr", nr)])
    n_bad, out = check(wr_nr)
    assert n_bad == 1 and out[0].startswith("FAIL pluginrsi__nr: round 1: no_recomposition_candidate, accepted=False, no evaluated harness"), out
    print("[selftest] smoke-check, no_recomposition_candidate:\n  " + "\n  ".join(out))
    # a row without a harness at a round other than 1 stays a note
    wr_r2 = tmp / "sc_round2"
    make(wr_r2, [("ahe", "x", [row(0), row(1), row(2, loc_total=None, score_test=None)])])
    n_bad, out = check(wr_r2)
    assert n_bad == 0 and "no harness, score_test empty: round 2" in out[0], out
    # run_status.json: a failed run is FAIL even when an old passing snapshot is on disk
    wr_st = tmp / "sc_status"
    make(wr_st, [("ahe", "x", [row(0), row(1)])])
    (wr_st / "run_status.json").write_text(json.dumps({"ahe__x": {"status": "failed", "error": "boom " * 40}}))
    n_bad, out = check(wr_st)
    assert n_bad == 1 and out[0].startswith("FAIL ahe__x: run status failed: boom boom") and len(out[0]) < 200, out
    print("[selftest] smoke-check, failed run with an old snapshot:\n  " + "\n  ".join(out))
    # ModularRSI: a slot without a promotion has only round 0 and no held-out score (held-out runs on __merged, as in
    # the lab smoke runs); only __merged needs rounds 0 and 1 with score_test
    mr = tmp / "sc_mr"
    make(mr, [("modularrsi", "mm__tools", [row(0, score_test=None)]), ("modularrsi", "mm__merged", [row(0), row(1)])])
    (mr / "run_status.json").write_text(json.dumps({"modularrsi__mm": {}}))
    n_bad, out = check(mr)
    assert n_bad == 0 and "PASS modularrsi__mm__tools: slot: rounds 0, held-out is on __merged" in out, out
    make(mr / "no_merged", [("modularrsi", "mm__tools", [row(0, score_test=None)])])
    (mr / "no_merged" / "run_status.json").write_text(json.dumps({"modularrsi__mm": {}}))
    n_bad, out = check(mr / "no_merged")
    assert n_bad == 1 and any(ln.startswith("FAIL modularrsi__mm__merged: no __merged snapshot") for ln in out), out
    make(mr / "merged_r0", [("modularrsi", "mm__tools", [row(0, score_test=None)]), ("modularrsi", "mm__merged", [row(0)])])
    n_bad, out = check(mr / "merged_r0")
    assert n_bad == 1 and any(ln.startswith("FAIL modularrsi__mm__merged") and "round 1 missing" in ln for ln in out), out

    # Mai's smoke on 022ef28 (rootless Podman): every container start crashed, 0 model calls. All 5 slots stayed at round 0
    # with tokens 0 / cum_search_tokens empty; __merged rounds 0 and 1 both score_test 0.0 (round 1 reused from round 0).
    # This used to PASS 6/6.
    mai = tmp / "sc_mai"
    crash = dict(tokens=0, score_test=None, cum_search_trials=2, cum_search_tokens=None)
    mai_runs = [("modularrsi", f"mm__{sl}", [row(0, **crash)]) for sl in runner.MODULARRSI_ALL_SLOTS]
    mai_runs.append(("modularrsi", "mm__merged", [
        row(0, score_test=0.0, heldout_n_trials=1, heldout_n_errors=1, cum_search_trials=10, cum_search_tokens=None),
        row(1, score_test=0.0, heldout_n_trials=1, heldout_n_errors=1, cum_search_trials=10, cum_search_tokens=None)]))
    make(mai, mai_runs)
    (mai / "run_status.json").write_text(json.dumps({"modularrsi__mm": {"status": "ok"}}))
    n_bad, out = check(mai)
    assert n_bad == 1 and sum(ln.startswith("PASS") for ln in out) == 5, out
    mline = next(ln for ln in out if ln.startswith("FAIL"))
    assert "modularrsi__mm__merged" in mline and "no reflection with tokens" in mline and "all 1 held-out trials crashed" in mline, mline
    print("[selftest] smoke-check, Mai's shape (all trials crashed):\n  " + "\n  ".join(out))
    # lab Haiku shape: a slot stays at round 0 (reflection without promotion); __merged has round 1 with real tokens
    lab = tmp / "sc_lab"
    make(lab, [("modularrsi", "mm__tools", [row(0, score_test=None)]),
               ("modularrsi", "mm__merged", [row(0, score_test=0.0, heldout_n_trials=1, heldout_n_errors=0),
                                             row(1, score_test=0.0, heldout_n_trials=1, heldout_n_errors=0)])])
    (lab / "run_status.json").write_text(json.dumps({"modularrsi__mm": {"status": "ok"}}))
    n_bad, out = check(lab)
    assert n_bad == 0, out
    # Mai's Gemini smoke on 8e1b87a: real model calls (tokens > 0, no crashed trial), but every editor session got HTTP 400
    # and every solver trial ended parse_error. rounds.json / rounds.csv look like a run that only found nothing; the
    # editor and trial logs under modularrsi_out/ and modularrsi_heldout/ show the errors. This used to PASS 6/6.
    def mr_run(wr: Path, editor: str, solver: list[str], heldout: list[str]) -> None:
        """Snapshot + log dirs named as run_modularrsi names them (slug gem, m2, 1 round). editor: 'log' (session with
        editor_errors.log), 'trace' (failure_tag=llm_call_failed only in trajectory.json), 'ok'."""
        pls = []
        for sl in runner.MODULARRSI_ALL_SLOTS:
            pl = snapshot_collector.summarize_rounds("modularrsi", f"gem_{sl}_tb21_m2_1r",
                                                     [row(0, tokens=12000, score_train=0.0, score_val=0.0, score_test=0.0)])
            (wr / "snapshots" / f"modularrsi__gem__{sl}").mkdir(parents=True)
            (wr / "snapshots" / f"modularrsi__gem__{sl}" / "rounds.json").write_text(json.dumps(pl))
            pls.append(pl)
            arch = wr / "modularrsi_out" / f"gem_{sl}_tb21_m2_1r"
            sess = arch / "editor_logs" / "gen_1_candidate_1_contrast_t1"
            (sess / "episode-2").mkdir(parents=True)
            (sess / "episode-2" / "prompt.txt").write_text("")
            tag = "None" if editor == "ok" else "llm_call_failed"
            trace = [{"module": "agent_loop:baseline", "call": "run", "summary": "→ start"},
                     {"module": "agent_loop:baseline", "call": "run", "summary": f"→ finished success={tag == 'None'} failure_tag={tag}"}]
            (sess / "trajectory.json").write_text(json.dumps({"agent": {"extra": {"module_trace": trace}}, "steps": []}))
            if editor == "log":
                (sess / "editor_errors.log").write_text(
                    "2026-12-15 10:00:00,000 ERROR step 2: LLM call failed (post-retry): litellm.BadRequestError: "
                    "OpenAIException - Requests ending with a model turn are not supported.\nTraceback (most recent call last):\n")
            for i, t in enumerate(solver):
                tl = arch / "solver" / f"task_00{i}_t{i}" / "r0" / "2026-12-15__10-00-00" / f"t{i}__abc" / "trial.log"
                tl.parent.mkdir(parents=True)
                tl.write_text(f"[tools:baseline] parse_llm_response → 0 cmd(s), task_complete=False, plan=no, PARSE-ERROR\n"
                              f"[agent_loop:baseline] run → finished success={t == 'None'} failure_tag={t}\n")
        pl = snapshot_collector.summarize_rounds("modularrsi", "gem_merged_tb21_m2_1r", [
            row(0, score_test=0.0, heldout_n_trials=1, heldout_n_errors=0, cum_search_trials=10, cum_search_tokens=482696),
            row(1, score_test=0.0, heldout_n_trials=1, heldout_n_errors=0, cum_search_trials=10, cum_search_tokens=482696)])
        (wr / "snapshots" / "modularrsi__gem__merged").mkdir(parents=True)
        (wr / "snapshots" / "modularrsi__gem__merged" / "rounds.json").write_text(json.dumps(pl))
        for i, t in enumerate(heldout):
            tl = wr / "modularrsi_heldout" / "gem_tb21_m2_1r" / "jobs" / "r0" / f"h{i}__x" / "trial.log"
            tl.parent.mkdir(parents=True)
            tl.write_text(f"[agent_loop:baseline] run → finished success={t == 'None'} failure_tag={t}\n")
        (wr / "report").mkdir(parents=True)
        (wr / "report" / "rounds.csv").write_text(render_photo_report.build_rounds_csv(pls + [pl])[0], newline="")
        (wr / "run_status.json").write_text(json.dumps({"modularrsi__gem": {"status": "ok"}}))

    gem = tmp / "sc_mai_gemini"
    mr_run(gem, "log", ["parse_error"] * 2, ["parse_error"])
    n_bad, out = check(gem)
    assert n_bad == 6 and not any(ln.startswith("PASS") for ln in out), out
    tl = next(ln for ln in out if ln.startswith("FAIL modularrsi__gem__tools"))
    assert ("editor LLM error in 1/1 session(s), first: gen_1_candidate_1_contrast_t1: step 2: LLM call failed (post-retry): "
            "litellm.BadRequestError: OpenAIException - Requests ending with a model turn") in tl, tl
    assert "all 2 solver trials ended with failure_tag parse_error=2" in tl, tl
    ml = next(ln for ln in out if ln.startswith("FAIL modularrsi__gem__merged"))
    assert "all 1 held-out trials ended with failure_tag parse_error=1" in ml, ml
    print("[selftest] smoke-check, Mai's Gemini shape (editor HTTP 400, every trial parse_error):\n  " + "\n  ".join(out))
    # each problem alone also fails; the llm_call_failed tag in trajectory.json is enough without editor_errors.log
    for name, args, expect in (("ed_only", ("log", ["None", "parse_error"], ["None"]), "editor LLM error in 1/1"),
                               ("ed_trace", ("trace", ["None"], ["None"]), "failure_tag=llm_call_failed (no editor_errors.log)"),
                               ("parse_only", ("ok", ["parse_error", "llm_call_failed"], ["None"]),
                                "all 2 solver trials ended with failure_tag parse_error=1, llm_call_failed=1")):
        mr_run(tmp / f"sc_gem_{name}", *args)
        n_bad, out = check(tmp / f"sc_gem_{name}")
        slot_lines = [ln for ln in out if ln.startswith(("PASS modularrsi__gem__", "FAIL modularrsi__gem__")) and "__merged" not in ln]
        assert n_bad == 5 and all(ln.startswith("FAIL") and expect in ln for ln in slot_lines), (name, out)
        assert any(ln.startswith("PASS modularrsi__gem__merged") for ln in out), (name, out)
    # healthy: editor fine, some trials parse_error -> PASS with a note
    mr_run(tmp / "sc_gem_ok", "ok", ["None", "parse_error", "max_iterations"], ["None", "parse_error"])
    n_bad, out = check(tmp / "sc_gem_ok")
    assert n_bad == 0, out
    assert any(ln.startswith("PASS modularrsi__gem__tools") and "1/3 solver trials ended with failure_tag" in ln for ln in out), out
    assert any(ln.startswith("PASS modularrsi__gem__merged") and "1/2 held-out trials" in ln for ln in out), out
    # Mai's Gemini smoke on 8320cf5: every solver trial passed, so upstream skipped every reflection (triggered=False);
    # __merged round 1 has no search work. FAIL with the reason instead of "no search work recorded".
    nr = tmp / "sc_gem_norefl"
    mr_run(nr, "ok", ["None", "None"], ["None"])
    for sl in runner.MODULARRSI_ALL_SLOTS:
        (nr / "modularrsi_out" / f"gem_{sl}_tb21_m2_1r" / "progress.json").write_text(json.dumps(
            [{"task_idx": 0, "reward": 1.0, "reflection": None},
             {"task_idx": 1, "reward": 1.0, "reflection": {"triggered": False, "promoted_gen": None}}]))
    (nr / "modularrsi_heldout" / "gem_tb21_m2_1r" / "rounds_manifest.json").write_text(json.dumps(
        {"slots": {sl: f"/other/machine/work-smoke/modularrsi_out/gem_{sl}_tb21_m2_1r" for sl in runner.MODULARRSI_ALL_SLOTS}}))
    pl = snapshot_collector.summarize_rounds("modularrsi", "gem_merged_tb21_m2_1r", [
        row(0, score_test=1.0, heldout_n_trials=1, heldout_n_errors=0, cum_search_trials=None, cum_search_tokens=None),
        row(1, score_test=1.0, heldout_n_trials=1, heldout_n_errors=0, cum_search_trials=0, cum_search_tokens=None)])
    (nr / "snapshots" / "modularrsi__gem__merged" / "rounds.json").write_text(json.dumps(pl))
    pls = [json.loads((nr / "snapshots" / f"modularrsi__gem__{sl}" / "rounds.json").read_text()) for sl in runner.MODULARRSI_ALL_SLOTS]
    (nr / "report" / "rounds.csv").write_text(render_photo_report.build_rounds_csv(pls + [pl])[0], newline="")
    n_bad, out = check(nr)
    ml = next(ln for ln in out if "modularrsi__gem__merged" in ln)
    assert n_bad == 1 and ml.startswith("FAIL") and ("no reflection ran: all 10 solver trials in 5 slot(s) passed, so upstream "
                                                       "skipped all 5 reflection point(s)") in ml, out
    print("[selftest] smoke-check, Gemini smoke where every trial passed (no reflection):\n  " + ml)
    # no reflection record at all (e.g. REFLECT_EVERY above the task count): not "skipped all 0 reflection point(s)"
    for sl in runner.MODULARRSI_ALL_SLOTS:
        (nr / "modularrsi_out" / f"gem_{sl}_tb21_m2_1r" / "progress.json").write_text(json.dumps([{"reward": 1.0}]))
    ml = next(ln for ln in check(nr)[1] if "modularrsi__gem__merged" in ln)
    assert ml.startswith("FAIL") and "no reflection ran (5/5 solver trials passed, 0 reflection point(s), none triggered)" in ml, ml
    for sl in runner.MODULARRSI_ALL_SLOTS:  # empty progress: the generic message
        (nr / "modularrsi_out" / f"gem_{sl}_tb21_m2_1r" / "progress.json").write_text("[]")
    ml = next(ln for ln in check(nr)[1] if "modularrsi__gem__merged" in ln)
    assert "no search work recorded" in ml, ml
    # a run that logs trials but no tokens (framework without token logging) is not failed by this rule
    nt = tmp / "sc_notok"
    make(nt, [("ahe", "x", [row(0, cum_search_tokens=None), row(1, cum_search_tokens=None)])])
    assert check(nt)[0] == 0
    # harbor scoring records errored trials
    hj = tmp / "sc_harbor_err"
    for i, exc in enumerate((None, {"exception_type": "RuntimeError"})):
        (hj / f"t{i}").mkdir(parents=True)
        (hj / f"t{i}" / "result.json").write_text(json.dumps({"task_name": f"terminal-bench/t{i}", "exception_info": exc,
                                                              "agent_result": None, "verifier_result": None}))
    hs = runner.score_harbor_trials(hj)
    assert hs["n_errors"] == 1 and hs["avg_pass_rate"] == 0.0 and hs["n_trials"] == 2, hs

    # failing cases
    def one_fail(name: str, runs: list, expect: str, **kw: object) -> list[str]:
        wr = tmp / f"sc_{name}"
        make(wr, runs, **kw)  # type: ignore[arg-type]
        n, out = check(wr)
        assert n == 1 and out[0].startswith("FAIL") and expect in out[0], (name, out)
        return out
    # no search work in any framework: trials and tokens both 0 / empty, or total tokens 0
    one_fail("no_work", [("ahe", "x", [row(0, cum_search_trials=0, cum_search_tokens=None), row(1, cum_search_trials=0, cum_search_tokens=0)])], "no search work recorded")
    one_fail("zero_tok", [("ahe", "x", [row(0, tokens=0), row(1, tokens=0)])], "total_tokens is 0")
    one_fail("no_round1", [("ahe", "x", [row(0)])], "round 1 missing")
    one_fail("no_score0", [("ahe", "x", [row(0, score_test=None), row(1)])], "round 0: score_test empty")
    one_fail("no_score_h", [("ahe", "x", [row(0), row(1, score_test=None)])], "round 1: score_test empty")
    mism = [("ahe", "x", [row(0), row(1)])]
    pl = snapshot_collector.summarize_rounds("ahe", "x", mism[0][2])
    bad = copy.deepcopy(pl)
    bad["rounds"][1]["cum_search_tokens"] = 999
    one_fail("cum", mism, "cum_search_tokens_end", csv_runs=[bad])
    # 24-column CSV (the old header without candidate_status / accepted)
    wr24 = tmp / "sc_24"
    make(wr24, mism)
    old_csv = [[c for c in r[:-2]] for r in csv.reader((wr24 / "report" / "rounds.csv").open(newline=""))]
    with (wr24 / "report" / "rounds.csv").open("w", newline="") as f:
        csv.writer(f).writerows(old_csv)
    n, out = check(wr24)
    assert n == 1 and "24 columns" in out[0] and "does not have 26 cells" in out[0], out
    print("[selftest] smoke-check on a failing fixture (24-column CSV):\n  " + "\n  ".join(out))
    # missing files: a snapshot dir without rounds.json, no rounds.csv, and a run in run_status.json without a snapshot
    one_fail("no_csv", mism, "no report/rounds.csv", write_csv=False)
    wr_miss = tmp / "sc_missing"
    make(wr_miss, mism)
    (wr_miss / "snapshots" / "ahe__empty").mkdir()
    assert check(wr_miss)[1][0].startswith("FAIL ahe__empty: no rounds.json"), check(wr_miss)
    (wr_miss / "run_status.json").write_text(json.dumps({"ahe__x": {}, "pluginrsi__y": {"status": "ok"}}))
    n, out = check(wr_miss)
    assert n == 2 and "PASS ahe__x" in out and any("no snapshot dir for pluginrsi__y" in ln for ln in out), out
    n, out = check(tmp / "sc_empty")
    assert n == 1 and out[0].startswith("FAIL: no runs found"), out


def main() -> int:
    # 0a. Multi-model parser: symmetric default (SAME_SOLVER=1) + asymmetric override + custom gateway routing (KF-7)
    cfg = {
        "GEMINI_API_KEY": "dummy_g",
        "ANTHROPIC_API_KEY": "dummy_a",
        "SAME_SOLVER": "1",
    }
    sym_specs = runner.parse_model_specs(cfg, "claude-haiku-5-5,claude-sonnet-5-5,gemini-4-hydrogen")
    assert len(sym_specs) == 3
    assert all(s.proposer_model == s.solver_model for s in sym_specs), f"expected symmetric pairs: {sym_specs}"
    assert (sym_specs[0].proposer_provider, sym_specs[2].proposer_provider) == ("anthropic", "gemini")

    asym_cfg = {**cfg, "SAME_SOLVER": "0", "GEMINI_SOLVER_MODEL": "gemini-4-hydrogen", "ANTHROPIC_SOLVER_MODEL": "claude-haiku-5-5"}
    specs = runner.parse_model_specs(
        asym_cfg,
        "gemini-4-carbon,gemini-4-neon,claude-sonnet-5-5,claude-opus-5-5,claude-fable-5-2@gemini-4-hydrogen",
    )
    assert len(specs) == 5
    assert specs[0].proposer_provider == "gemini" and specs[0].solver_model == "gemini-4-hydrogen"
    assert specs[4].proposer_provider == "anthropic" and specs[4].solver_provider == "gemini"

    gw_cfg = {
        "USE_CUSTOM_GATEWAY": "1",
        "CUSTOM_BASE_URL": "https://gw.corp.local/v1",
        "CUSTOM_API_KEY": "gw_key",
    }
    gw_specs = runner.parse_model_specs(gw_cfg, "gemini-4-neon,claude-sonnet-5-5")
    assert all(s.proposer_provider == "custom" for s in gw_specs), f"custom gateway must override prefix: {gw_specs}"
    assert gw_specs[0].api_for("custom", gw_cfg) == ("gw_key", "https://gw.corp.local/v1")

    # 0b. Meta-Harness symmetric default (litellm backend) vs claude_cli fallback attribution
    g_spec = runner.parse_model_specs(cfg, "gemini-4-hydrogen")[0]
    p_lit, s_lit, slug_lit = runner.effective_pair_for("meta-harness", g_spec, cfg)
    assert (p_lit, s_lit, slug_lit) == ("gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-4-hydrogen")
    cli_cfg = {**cfg, "META_HARNESS_PROPOSER_BACKEND": "claude_cli", "ANTHROPIC_PROPOSER_MODEL": "claude-sonnet-5-5"}
    p_cli, s_cli, slug_cli = runner.effective_pair_for("meta-harness", g_spec, cli_cfg)
    assert (p_cli, s_cli, slug_cli) == ("claude-sonnet-5-5", "gemini-4-hydrogen", "claude-sonnet-5-5@gemini-4-hydrogen")

    with tempfile.TemporaryDirectory(prefix="mai_rsi_selftest_") as td:
        tmp = Path(td)

        # 0c. Process-group timeout kills grandchild process (KF-5 / KC-9)
        pid_file = tmp / "grandchild.pid"
        timed_out = False
        try:
            runner.run_cmd(
                ["bash", "-c", f"sleep 30 & echo $! > {pid_file}; wait"],
                timeout=1,
            )
        except RuntimeError as e:
            timed_out = "timed out" in str(e).lower()
        assert timed_out, "expected timeout RuntimeError"
        time.sleep(0.15)
        if pid_file.exists():
            gc_pid = int(pid_file.read_text().strip())
            alive = True
            try:
                os.kill(gc_pid, 0)
            except OSError:
                alive = False
            assert not alive, f"grandchild pid {gc_pid} survived timeout killpg!"
        # MAX_RUN_SECONDS default 0 = no limit; run_cmd treats 0 as no timeout (F1)
        assert runner.max_run_seconds({}) is None and runner.max_run_seconds({"MAX_RUN_SECONDS": "0"}) is None
        assert runner.run_cmd(["bash", "-c", "sleep 0.2"], timeout=0) == 0

        # 0d. Test TB2.1-only aligned view builder (zero overlap, identical M tasks across all 4 frameworks) + MH TB2 patch
        tb_mock = tmp / "tb21_mock"
        split_data = json.loads(runner.DEFAULT_SPLIT_PATH.read_text())
        for tid in split_data["train"] + split_data["heldout"]:
            (tb_mock / tid).mkdir(parents=True)
            (tb_mock / tid / "task.toml").write_text(
                f'schema_version = "1.1"\n[task]\nname = "terminal-bench/{tid}"\n[[task.authors]]\nname = "a"\n'
                f'[metadata]\ndifficulty = "easy"\n[verifier]\ntimeout_sec = 900.0\n')
            (tb_mock / tid / "instruction.md").write_text("do it\n")
        views = runner.build_aligned_tb21_views(tmp / "work_align", tb_mock, m_tasks=57, k_search=2, k_heldout=3)
        assert views["m_train"] == 57 and views["n_heldout"] == 30
        # D1: PluginRSI train rows = 57 tasks once each (k_search=2 applies to the other methods only); held-out 30 x 3
        assert views["pluginrsi_train_rows"] == 57 and views["pluginrsi_heldout_rows"] == 90
        pr_tr_ids = [json.loads(l)["id"] for l in views["pluginrsi_train_jsonl"].read_text().splitlines() if l.strip()]
        pr_ho_ids = [json.loads(l)["id"] for l in views["pluginrsi_heldout_jsonl"].read_text().splitlines() if l.strip()]
        assert pr_tr_ids == views["train_ids"], "PluginRSI train rows must be the plain train ids, in split order"
        assert len(set(pr_ho_ids)) == 90 and pr_ho_ids[:3] == [f"{views['heldout_ids'][0]}__r{k}" for k in (1, 2, 3)]
        assert views["k_search"] == 2 and json.loads(views["manifest"].read_text())["pluginrsi_train_k"] == 1
        # ensure_venv: a venv left without pip (python3-venv missing) is repaired with `uv venv --seed`
        bad_venv = tmp / "venv_no_pip"
        (bad_venv / "bin").mkdir(parents=True)
        (bad_venv / "bin" / "python").write_text("")
        calls: list[list[str]] = []
        def _fake_run(cmd, *a, **kw):
            calls.append(list(cmd))
            if cmd[:2] == ["/fake/uv", "venv"]:
                (bad_venv / "bin" / "pip").write_text("")
            return 0
        real_run, real_which = runner.run_cmd, runner.shutil.which
        try:
            runner.run_cmd = _fake_run
            runner.shutil.which = lambda name: "/fake/uv" if name == "uv" else real_which(name)
            assert runner.ensure_venv(bad_venv) == bad_venv / "bin" / "python"
            assert calls == [["/fake/uv", "venv", "--seed", "--allow-existing", "--python", sys.executable, str(bad_venv)]]
            calls.clear()
            assert runner.ensure_venv(bad_venv) == bad_venv / "bin" / "python" and calls == []  # healthy venv: no call
            runner.shutil.which = lambda name: None if name == "uv" else real_which(name)
            no_uv = tmp / "venv_no_pip_no_uv"
            (no_uv / "bin").mkdir(parents=True)
            (no_uv / "bin" / "python").write_text("")
            try:
                runner.ensure_venv(no_uv)
                raise AssertionError("ensure_venv must fail when pip is missing and uv is absent")
            except RuntimeError as e:
                assert "python3-venv" in str(e)
                # V1: venv dir left by an earlier attempt: venv runs again, so the error still has its rc
                assert "rc=0" in str(e) and calls[-1] == [sys.executable, "-m", "venv", str(no_uv)], (str(e), calls)
            # V1: `python -m venv` fails (rc 1) and uv is missing: the error gives the rc and both fixes
            runner.run_cmd = lambda cmd, *a, **kw: 1
            try:
                runner.ensure_venv(tmp / "venv_rc_fail")
                raise AssertionError("ensure_venv must fail when venv fails and uv is absent")
            except RuntimeError as e:
                assert "rc=1" in str(e) and "python3-venv" in str(e) and "install uv" in str(e), str(e)
        finally:
            runner.run_cmd, runner.shutil.which = real_run, real_which

        # ALIGNED_HELDOUT_TASKS (smoke only): first H held-out ids for every method; own view dir; 0 = all 30
        v_h = runner._resolve_tb21_views({"TB21_TASKS_DIR": str(tb_mock), "ALIGNED_TRAIN_TASKS": "2",
                                          "TRIALS_PER_TASK": "1", "HELDOUT_TRIALS": "2",
                                          "ALIGNED_HELDOUT_TASKS": "3"}, tmp / "work_align_h")
        assert v_h["heldout_ids"] == split_data["heldout"][:3] and v_h["n_heldout"] == 3
        assert v_h["pluginrsi_heldout_rows"] == 6 and v_h["view_root"].name.endswith("_h3")
        assert sorted(p.name for p in v_h["heldout_tasks_dir"].iterdir()) == sorted(split_data["heldout"][:3])
        assert runner._resolve_tb21_views({"TB21_TASKS_DIR": str(tb_mock), "ALIGNED_HELDOUT_TASKS": "0"},
                                          tmp / "work_align_h0")["n_heldout"] == 30
        ahe_run = tmp / "ahe_stage_run"
        ahe_run.mkdir()
        runner.ahe_stage_heldout_dir(ahe_run, tb_mock, v_h["heldout_ids"])
        assert sorted(p.name for p in (ahe_run / "tasks-heldout").iterdir()) == sorted(v_h["heldout_ids"])
        assert (ahe_run / "tasks-heldout" / v_h["heldout_ids"][0]).resolve() == (tb_mock / v_h["heldout_ids"][0]).resolve()
        # R6: setting changed -> tasks-heldout and heldout/ moved aside with the same N; the full 30-id list is not
        # pre-created (upstream posteval links split.json's held-out ids itself)
        (ahe_run / "heldout" / "final").mkdir(parents=True)
        (ahe_run / "heldout" / "final" / "done.json").write_text("{}")
        runner.ahe_stage_heldout_dir(ahe_run, tb_mock, split_data["heldout"])
        assert not (ahe_run / "tasks-heldout").exists() and not (ahe_run / "heldout").exists()
        assert (ahe_run / "tasks-heldout.prev1").is_dir() and (ahe_run / "heldout.prev1" / "final" / "done.json").is_file()
        runner.ahe_stage_heldout_dir(ahe_run, tb_mock, split_data["heldout"])  # full run again: nothing to do
        assert not (ahe_run / "tasks-heldout").exists() and not (ahe_run / "tasks-heldout.prev2").exists()
        # full-run dir that upstream posteval created (30 ids) is kept as is; a smoke setting afterwards moves it to prev2
        (ahe_run / "tasks-heldout").mkdir()
        for tid in split_data["heldout"]:
            (ahe_run / "tasks-heldout" / tid).symlink_to(tb_mock / tid)
        (ahe_run / "heldout" / "final").mkdir(parents=True)
        runner.ahe_stage_heldout_dir(ahe_run, tb_mock, split_data["heldout"])
        assert len(list((ahe_run / "tasks-heldout").iterdir())) == 30 and (ahe_run / "heldout" / "final").is_dir()
        runner.ahe_stage_heldout_dir(ahe_run, tb_mock, v_h["heldout_ids"])
        assert sorted(p.name for p in (ahe_run / "tasks-heldout").iterdir()) == sorted(v_h["heldout_ids"])
        assert (ahe_run / "tasks-heldout.prev2").is_dir() and (ahe_run / "heldout.prev2" / "final").is_dir()

        # R2: after a kit timeout, loop_exit.json is written only when loop.pid's process is gone (posteval needs it)
        dead = subprocess.Popen(["true"])
        dead.wait()
        ahe_k = tmp / "ahe_killed_run"
        ahe_k.mkdir()
        (ahe_k / "loop.pid").write_text(str(os.getpid()))  # alive -> never written
        assert runner.ahe_mark_killed_loop(ahe_k) is False and not (ahe_k / "loop_exit.json").exists()
        (ahe_k / "loop.pid").write_text(str(dead.pid))
        assert runner.ahe_mark_killed_loop(ahe_k) is True
        lx = json.loads((ahe_k / "loop_exit.json").read_text())
        assert {k: lx[k] for k in ("status", "pid", "start_iteration", "killed_by")} == {
            "status": "killed", "pid": dead.pid, "start_iteration": 1, "killed_by": "rsi_kit MAX_RUN_SECONDS"}, lx
        import datetime as _dt
        assert _dt.datetime.fromisoformat(lx["finished"]).tzinfo is not None and "." not in lx["finished"]
        assert runner.ahe_mark_killed_loop(ahe_k) is False  # existing file is kept
        # run_ahe: search timed out -> loop_exit.json exists before posteval; a search error without timeout -> not written
        ahe_e2e_evo = tmp / "ahe_e2e_evo"
        ahe_e2e_evo.mkdir()
        (ahe_e2e_evo / "ahe_evo.py").write_text("")
        ahe_e2e_wr = tmp / "ahe_e2e_wr"
        ahe_e2e_views = {"m_train": 57, "k_search": 1, "k_heldout": 2, "n_heldout": 30, "heldout_ids": split_data["heldout"],
                         "train_ids": split_data["train"]}
        ahe_seen: dict[str, object] = {}

        def ahe_e2e_run_cmd(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            if cmd[1] == "-c":  # ahe_apply_proposer_sampling
                ahe_seen["proposer_sampling"] = list(cmd[3:])
                return (0, "") if capture_output else 0
            rd = Path(cmd[cmd.index("--run-dir") + 1])
            if cmd[2] == "prepare":
                ahe_seen["prepare_argv"] = list(cmd)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / "run.json").write_text(json.dumps({"heldout_k": 2}))
            elif cmd[2] == "run":
                (rd / "loop.pid").write_text(str(dead.pid))
                raise RuntimeError(ahe_seen["search_err"])
            elif cmd[2] == "posteval":
                ahe_seen["loop_exit_at_posteval"] = (rd / "loop_exit.json").exists()
            return (0, "") if capture_output else 0

        def ahe_e2e_partial(framework, run_dir, run_name, out_dir, proposer_model, solver_model, err, extra_args=None):
            raise runner.PartialRunError(str(err), snapshot_path=None, timed_out="timed out" in str(err).lower())
        ahe_e2e_cfg = {"WORK_ROOT": str(ahe_e2e_wr), "AHE_EVO_RUN_DIR": str(ahe_e2e_evo), "TB21_TASKS_DIR": str(tb_mock),
                       "USE_CUSTOM_GATEWAY": "1", "CUSTOM_BASE_URL": "http://gw", "CUSTOM_API_KEY": "k"}
        ahe_e2e_spec = runner.parse_model_specs(ahe_e2e_cfg, "claude-haiku-5-5")[0]

        def run_ahe_e2e(search_err: str, cfg_e2e: dict | None = None) -> None:
            ahe_seen.clear()
            ahe_seen["search_err"] = search_err
            saved_a = (runner.run_cmd, runner._try_collect_partial, runner._resolve_tb21_views, runner.shutil.which)
            runner.run_cmd, runner._try_collect_partial = ahe_e2e_run_cmd, ahe_e2e_partial
            runner._resolve_tb21_views, runner.shutil.which = (lambda cfg, wr: ahe_e2e_views), (lambda *a, **k: "/usr/bin/x")
            try:
                runner.run_ahe(cfg_e2e or ahe_e2e_cfg, 1, ahe_e2e_spec, tmp / "ahe_e2e_snap")
                raise AssertionError("expected PartialRunError")
            except runner.PartialRunError:
                pass
            finally:
                runner.run_cmd, runner._try_collect_partial, runner._resolve_tb21_views, runner.shutil.which = saved_a
        run_ahe_e2e("Command failed (rc=1): ahe_evo.py run")
        assert ahe_seen.get("loop_exit_at_posteval") is False, ahe_seen
        assert "--drop-sampling" in ahe_seen["prepare_argv"], ahe_seen  # S3: claude-haiku-5-5 solver
        assert "--target-pass-rate" not in ahe_seen["prepare_argv"]  # AHE_TARGET_PASS_RATE unset: upstream default
        ps = ahe_seen["proposer_sampling"]  # claude-haiku-5-5 proposer: drop; no staged adb_src in this mock
        assert ps[0].endswith("claude-haiku-5-5_tb21_m57_1r/config.yaml") and ps[1:] == ["", "1"], ps
        run_ahe_e2e("Command timed out after 5s: ahe_evo.py run")
        assert ahe_seen.get("loop_exit_at_posteval") is True, ahe_seen
        run_ahe_e2e("Command failed (rc=1): ahe_evo.py run",
                    {**ahe_e2e_cfg, "WORK_ROOT": str(tmp / "ahe_e2e_wr_tpr"), "AHE_TARGET_PASS_RATE": "1.01"})
        pa = ahe_seen["prepare_argv"]
        assert pa[pa.index("--target-pass-rate") + 1] == "1.01", pa

        # D1: generated PluginRSI config = upstream configs/terminal_bench.yaml search settings + iterations 20
        up_yaml = (runner.KIT_DIR / "offline_bundle" / "repos" / "pluginrsi" / "configs" / "terminal_bench.yaml").read_text()
        def _yv(key: str) -> str:
            import re as _re
            return _re.search(rf"^\s*{key}:\s*(\S+)\s*$", up_yaml, _re.M).group(1)
        pr_d = {
            "experiment": {"name": "terminal_bench", "env_files": [".env"], "expected_feedback_tasks": 59,
                           "expected_selection_tasks": 59, "expected_heldout_tasks": 30},
            "search": {k: int(_yv(k)) for k in ("local_failure_tasks", "recomposition_offspring", "iterations",
                                               "offspring_per_phase", "feedback_batch_size", "max_task_rollouts")},
            "evaluation": {"concurrency": 128, "parallel_heldout": _yv("parallel_heldout") == "true",
                           "infra_retry_attempts": int(_yv("infra_retry_attempts")), "benchmark_options": {"environment": {"type": ""}}},
            "solver": {"model": "", "reasoning_effort": "none"},
            "proposer": {"concurrency": 20, "agent": {"model": "", "reasoning_effort": "xhigh"}},
        }
        assert runner.pluginrsi_planned_rollouts(pr_d, 59, 30) == 3824  # upstream yaml as shipped (15 iterations)
        pr_d_up = copy.deepcopy(pr_d)
        planned = runner.apply_pluginrsi_d1(pr_d, {
            "name": "mai_x", "env_file": "/tmp/x.env", "n_train_rows": views["pluginrsi_train_rows"],
            "n_heldout_rows": views["pluginrsi_heldout_rows"], "iters": 20, "train_jsonl": "tr.jsonl",
            "heldout_jsonl": "ho.jsonl", "concurrency": 6, "solver_model": "m", "proposer_model": "m"})
        assert planned == 57 + 20 * (8 * 20 + 1 * 57) + (1 + 20 * 1) * 90 == 6287, planned
        assert pr_d["search"] == {"local_failure_tasks": 10, "recomposition_offspring": 1, "iterations": 20,
                                  "offspring_per_phase": 8, "feedback_batch_size": 20, "max_task_rollouts": 2 * 6287}, pr_d["search"]
        assert pr_d["evaluation"]["parallel_heldout"] is True and pr_d["evaluation"]["concurrency"] == 6
        assert pr_d["proposer"] == {"concurrency": 20, "agent": {"model": "m", "reasoning_effort": "xhigh"},
                                    "timeout_seconds": 3600}  # upstream 1800 (_yv below); recomposition proposer took 29.9 min
        assert pr_d["experiment"]["expected_feedback_tasks"] == pr_d["experiment"]["expected_selection_tasks"] == 57
        assert pr_d["experiment"]["expected_heldout_tasks"] == 90
        # 600 s terminal limit: the kit runs a copy of the upstream seed; apply_pluginrsi_d1 points seed at it
        seeded = {**copy.deepcopy(pr_d_up), "seed": runner.PLUGINRSI_UPSTREAM_SEED}
        runner.apply_pluginrsi_d1(seeded, _pr_params_57 := {"name": "mai_x", "env_file": "/tmp/x.env", "n_train_rows": 57,
                                  "n_heldout_rows": 90, "iters": 20, "train_jsonl": "tr.jsonl", "heldout_jsonl": "ho.jsonl",
                                  "concurrency": 6, "solver_model": "m", "proposer_model": "m"})
        assert seeded["seed"] == runner.PLUGINRSI_KIT_SEED, seeded["seed"]
        assert _yv("seed") == runner.PLUGINRSI_UPSTREAM_SEED  # upstream config still names the seed the kit copies
        up_pr = runner.KIT_DIR / "offline_bundle" / "repos" / "pluginrsi"
        fake_pr = tmp / "pluginrsi_seed_copy"
        shutil.copytree(up_pr / runner.PLUGINRSI_UPSTREAM_SEED, fake_pr / runner.PLUGINRSI_UPSTREAM_SEED)
        kit_seed = runner.write_pluginrsi_kit_seed(fake_pr)
        up_t = (fake_pr / runner.PLUGINRSI_UPSTREAM_SEED / "harness.yaml").read_text()
        kit_t = (kit_seed / "harness.yaml").read_text()
        assert kit_t == up_t.replace("  terminal:\n    ref: tool/terminal/v0001\n    config: {}\n",
                                     "  terminal:\n    ref: tool/terminal/v0001\n    config: {timeout_seconds: 600}\n") != up_t
        assert sorted(f.name for f in kit_seed.iterdir()) == sorted(f.name for f in (fake_pr / runner.PLUGINRSI_UPSTREAM_SEED).iterdir())
        assert runner.write_pluginrsi_kit_seed(fake_pr) == kit_seed  # rerun-safe
        # S2: M < feedback_batch_size (smoke) -> batch = M, local_failure_tasks = min(10, M - 1); M >= 20 unchanged
        def _pr_params(n: int) -> dict:
            return {"name": "mai_x", "env_file": "/tmp/x.env", "n_train_rows": n, "n_heldout_rows": 6, "iters": 2,
                    "train_jsonl": "tr.jsonl", "heldout_jsonl": "ho.jsonl", "concurrency": 6, "solver_model": "m", "proposer_model": "m"}
        pr_5 = copy.deepcopy(pr_d_up)
        planned_5 = runner.apply_pluginrsi_d1(pr_5, _pr_params(5))
        assert (pr_5["search"]["feedback_batch_size"], pr_5["search"]["local_failure_tasks"]) == (5, 4), pr_5["search"]
        # batch <= ceil(rows x 0.9): a seed with 9/10 valid rows must leave enough rows for a branch (mutation.py:67)
        for n, want in ((10, (9, 8)), (20, (18, 10)), (21, (19, 10)), (22, (20, 10)), (57, (20, 10))):
            got_s = copy.deepcopy(pr_d_up)
            runner.apply_pluginrsi_d1(got_s, _pr_params(n))
            assert (got_s["search"]["feedback_batch_size"], got_s["search"]["local_failure_tasks"]) == want, (n, got_s["search"])
        assert planned_5 == 5 + 2 * (8 * 5 + 1 * 5) + (1 + 2 * 1) * 6 and pr_5["search"]["max_task_rollouts"] == 2 * planned_5
        pr_2 = copy.deepcopy(pr_d_up)
        runner.apply_pluginrsi_d1(pr_2, _pr_params(2))
        assert (pr_2["search"]["feedback_batch_size"], pr_2["search"]["local_failure_tasks"]) == (2, 1)
        try:
            runner.apply_pluginrsi_d1(copy.deepcopy(pr_d_up), _pr_params(1))
            raise AssertionError("PluginRSI with 1 train task must be refused")
        except ValueError as exc:
            assert "at least 2 train tasks" in str(exc)
        for n_rows in (22, 57):
            got, ref = copy.deepcopy(pr_d_up), copy.deepcopy(pr_d_up)
            runner.apply_pluginrsi_d1(got, _pr_params(n_rows))
            # reference = the D1 overrides only (no S2 change), written out by hand
            ref["experiment"].update(name="mai_x", env_files=["/tmp/x.env"], expected_feedback_tasks=n_rows,
                                     expected_selection_tasks=n_rows, expected_heldout_tasks=6)
            ref["search"]["iterations"] = 2
            ref["evaluation"].update(feedback_tasks="tr.jsonl", selection_tasks="tr.jsonl", heldout_tasks="ho.jsonl", concurrency=6,
                                     full_min_valid_ratio=0.9)
            ref["evaluation"]["benchmark_options"]["environment"] = {"import_path": runner.PLUGINRSI_DOCKER_ENV}
            ref["evaluation"]["benchmark_options"]["module_paths"] = [str(runner.PLUGINRSI_HARBOR_DIR)]
            ref["solver"]["model"], ref["proposer"]["agent"]["model"] = "m", "m"
            ref["proposer"]["timeout_seconds"] = 3600
            ref["search"]["max_task_rollouts"] = 2 * (n_rows + 2 * (8 * 20 + n_rows) + 3 * 6)
            assert json.dumps(got) == json.dumps(ref), (n_rows, got["search"])
        # upstream ships worker_python '' -> the kit fills in the PluginRSI venv python (path kept unresolved);
        # a non-empty upstream value is kept
        assert _yv("worker_python") == "''"
        wp = copy.deepcopy(pr_d_up); wp["evaluation"]["benchmark_options"]["worker_python"] = ""
        runner.apply_pluginrsi_d1(wp, {**_pr_params(57), "worker_python": "/w/repos/pluginrsi/.venv/bin/python"})
        assert wp["evaluation"]["benchmark_options"]["worker_python"] == "/w/repos/pluginrsi/.venv/bin/python"
        wp2 = copy.deepcopy(pr_d_up); wp2["evaluation"]["benchmark_options"]["worker_python"] = "/opt/py"
        runner.apply_pluginrsi_d1(wp2, {**_pr_params(57), "worker_python": "/w/x"})
        assert wp2["evaluation"]["benchmark_options"]["worker_python"] == "/opt/py"
        assert '"-e", ".[harbor]"' in Path(runner.__file__).read_text()
        # PluginRSI proposer JSON mode: prompt for a claude-* proposer (endpoint rejects json_object), else upstream
        assert runner.pluginrsi_chat_json_mode({}, "claude-haiku-5-5") == "prompt"
        assert runner.pluginrsi_chat_json_mode({}, "openai/claude-opus-5-5") == "prompt"
        assert runner.pluginrsi_chat_json_mode({}, "deepseek-v4-flash") is None
        assert runner.pluginrsi_chat_json_mode({"PLUGINRSI_CHAT_JSON_MODE": "native"}, "claude-haiku-5-5") == "native"
        try:
            runner.pluginrsi_chat_json_mode({"PLUGINRSI_CHAT_JSON_MODE": "json"}, "m")
            raise AssertionError("bad PLUGINRSI_CHAT_JSON_MODE must be refused")
        except ValueError:
            pass
        cj = copy.deepcopy(pr_d_up)
        runner.apply_pluginrsi_d1(cj, {**_pr_params(57), "proposer_chat_json_mode": "prompt"})
        assert cj["proposer"]["agent"]["chat_json_mode"] == "prompt" and "chat_json_mode" not in cj["solver"]
        cj2 = copy.deepcopy(pr_d_up)
        runner.apply_pluginrsi_d1(cj2, {**_pr_params(57), "proposer_chat_json_mode": None})
        assert "chat_json_mode" not in cj2["proposer"]["agent"]
        # PluginRSI solver output cap: 32768 for a claude-* solver (8192 truncated a long tool call, smoke 6), else
        # upstream; the per-request timeout grows with it and never drops below upstream's
        assert _yv("max_output_tokens") == "8192" and _yv("timeout_seconds") == "180.0"
        assert runner.pluginrsi_solver_max_output_tokens({}, "claude-haiku-5-5") == 32768
        assert runner.pluginrsi_solver_max_output_tokens({}, "openai/claude-sonnet-5-5") == 32768
        assert runner.pluginrsi_solver_max_output_tokens({}, "deepseek-v4-flash") is None
        assert runner.pluginrsi_solver_max_output_tokens({"PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS": "upstream"}, "claude-haiku-5-5") is None
        assert runner.pluginrsi_solver_max_output_tokens({"PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS": "65536"}, "m") == 65536
        for bad in ("0", "-5", "big"):
            try:
                runner.pluginrsi_solver_max_output_tokens({"PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS": bad}, "m")
                raise AssertionError(f"bad PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS {bad!r} must be refused")
            except ValueError:
                pass
        so_up = copy.deepcopy(pr_d_up)
        so_up["solver"].update(max_output_tokens=int(_yv("max_output_tokens")), timeout_seconds=float(_yv("timeout_seconds")))
        so_up["proposer"]["agent"]["max_output_tokens"] = 16384
        for n, want_t in ((32768, 360.0), (65536, 720.0), (4096, 180.0)):
            so = copy.deepcopy(so_up)
            runner.apply_pluginrsi_d1(so, {**_pr_params(57), "solver_max_output_tokens": n})
            assert so["solver"]["max_output_tokens"] == n and so["solver"]["timeout_seconds"] == want_t, (n, so["solver"])
            assert so["proposer"]["agent"]["max_output_tokens"] == 16384
        so0 = copy.deepcopy(so_up)
        runner.apply_pluginrsi_d1(so0, {**_pr_params(57), "solver_max_output_tokens": None})
        assert so0["solver"] == {**so_up["solver"], "model": "m"}
        # PluginRSI proposer: structured_proposer (json_schema) for a gemini-* proposer (json_proposer: 8/8 local proposals
        # invalid in the Gemini 4 smoke), else upstream's command untouched; json / structured force it
        up_cmd = ["python3", "-m", "pluginrsi.search.json_proposer"]
        assert "  - pluginrsi.search.json_proposer\n" in up_yaml or "- pluginrsi.search.json_proposer\n" in up_yaml
        st_cmd = ["python3", "-m", "pluginrsi.search.structured_proposer"]
        assert all((runner.KIT_DIR / "offline_bundle" / "repos" / "pluginrsi" / "src" / (c[2].replace(".", "/") + ".py")).is_file()
                   for c in (up_cmd, st_cmd))
        for gm in ("gemini-4-hydrogen", "gemini-4-neon", "gemini/gemini-4-carbon", "openai/gemini-4-neon", "models/gemini-4-neon"):
            assert runner.pluginrsi_proposer({}, gm) == "structured", gm
            assert runner.pluginrsi_proposer({"PLUGINRSI_PROPOSER": "auto"}, gm) == "structured", gm
        for om in ("claude-haiku-5-5", "openai/claude-opus-5-5", "deepseek-v4-flash", "deepseek-v4-pro", "m"):
            assert runner.pluginrsi_proposer({}, om) is None, om
        assert runner.pluginrsi_proposer({"PLUGINRSI_PROPOSER": "json"}, "gemini-4-neon") == "json"
        assert runner.pluginrsi_proposer({"PLUGINRSI_PROPOSER": "structured"}, "deepseek-v4-flash") == "structured"
        assert runner.pluginrsi_proposer({"PLUGINRSI_PROPOSER": " Structured "}, "claude-haiku-5-5") == "structured"
        for bad in ("text", "api", "yes"):
            try:
                runner.pluginrsi_proposer({"PLUGINRSI_PROPOSER": bad}, "m")
                raise AssertionError(f"bad PLUGINRSI_PROPOSER {bad!r} must be refused")
            except ValueError:
                pass
        pp_up = copy.deepcopy(pr_d_up)
        pp_up["proposer"]["command"] = list(up_cmd)

        def _model_params(cfg_m: dict, prop: str, solv: str, with_proposer: bool) -> dict:
            # the model-dependent keys run_pluginrsi puts into d1_params (before this change: no proposer_module)
            out = {**_pr_params(57), "solver_model": solv, "proposer_model": prop,
                   "proposer_chat_json_mode": runner.pluginrsi_chat_json_mode(cfg_m, prop),
                   "solver_max_output_tokens": runner.pluginrsi_solver_max_output_tokens(cfg_m, solv)}
            if with_proposer:
                out["proposer_module"] = runner.pluginrsi_proposer(cfg_m, prop)
            return out
        # Claude and DeepSeek: the generated config is byte-identical to the one built without the new key
        for prop, solv in (("claude-haiku-5-5", "claude-haiku-5-5"), ("claude-sonnet-5-5", "claude-haiku-5-5"),
                           ("deepseek-v4-flash", "deepseek-v4-flash"), ("deepseek-v4-pro", "deepseek-v4-flash")):
            old_d, new_d = copy.deepcopy(pp_up), copy.deepcopy(pp_up)
            runner.apply_pluginrsi_d1(old_d, _model_params({}, prop, solv, False))
            runner.apply_pluginrsi_d1(new_d, _model_params({}, prop, solv, True))
            assert json.dumps(new_d) == json.dumps(old_d) and new_d["proposer"]["command"] == up_cmd, (prop, new_d["proposer"])
        # Gemini: only proposer.command changes
        g_old, g_new = copy.deepcopy(pp_up), copy.deepcopy(pp_up)
        runner.apply_pluginrsi_d1(g_old, _model_params({}, "gemini-4-hydrogen", "gemini-4-hydrogen", False))
        runner.apply_pluginrsi_d1(g_new, _model_params({}, "gemini-4-hydrogen", "gemini-4-hydrogen", True))
        assert g_new["proposer"]["command"] == st_cmd and "chat_json_mode" not in g_new["proposer"]["agent"]
        g_new["proposer"]["command"] = up_cmd
        assert json.dumps(g_new) == json.dumps(g_old)
        # explicit override both ways
        g_json = copy.deepcopy(pp_up)
        runner.apply_pluginrsi_d1(g_json, _model_params({"PLUGINRSI_PROPOSER": "json"}, "gemini-4-neon", "gemini-4-neon", True))
        assert g_json["proposer"]["command"] == up_cmd
        d_st = copy.deepcopy(pp_up)
        runner.apply_pluginrsi_d1(d_st, _model_params({"PLUGINRSI_PROPOSER": "structured"}, "deepseek-v4-flash", "deepseek-v4-flash", True))
        assert d_st["proposer"]["command"] == st_cmd
        # PluginRSI proposer budget: reserve calls 8 and context 524288 for a gemini-* proposer, else upstream; the keys sit
        # in proposer: (schemas.py ProposerConfig; loop.py proposer_options reads options.budget_reserve_calls /
        # options.context_max_bytes from config.proposer)
        gm_b = lambda m: (runner.pluginrsi_proposer_budget_reserve_calls({}, m), runner.pluginrsi_proposer_context_max_bytes({}, m))  # noqa: E731
        for gm in ("gemini-4-hydrogen", "gemini/gemini-4-neon", "openai/gemini-4-carbon"):
            assert gm_b(gm) == (8, 524288), gm
        for om in ("claude-haiku-5-5", "deepseek-v4-flash", "m"):
            assert gm_b(om) == (None, None), om
        bc = {"PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS": "upstream", "PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES": "65536"}
        assert (runner.pluginrsi_proposer_budget_reserve_calls(bc, "gemini-4-neon"), runner.pluginrsi_proposer_context_max_bytes(bc, "gemini-4-neon")) == (None, 65536)
        assert runner.pluginrsi_proposer_budget_reserve_calls({"PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS": "0"}, "gemini-4-neon") == 0
        assert runner.pluginrsi_proposer_budget_reserve_calls({"PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS": "5"}, "claude-haiku-5-5") == 5
        for k, bad in (("PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES", "16383"), ("PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES", "big"),
                       ("PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS", "-1"), ("PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS", "x")):
            try:
                (runner.pluginrsi_proposer_context_max_bytes if "CONTEXT" in k else runner.pluginrsi_proposer_budget_reserve_calls)({k: bad}, "m")
                raise AssertionError(f"bad {k}={bad!r} must be refused")
            except ValueError:
                pass
        pb = {**_pr_params(57), "proposer_model": "m", "solver_model": "m"}
        for prop in ("claude-haiku-5-5", "deepseek-v4-flash"):  # not gemini: byte-identical to a config built without the new keys
            old_b, new_b = copy.deepcopy(pp_up), copy.deepcopy(pp_up)
            runner.apply_pluginrsi_d1(old_b, dict(pb))
            runner.apply_pluginrsi_d1(new_b, {**pb, "proposer_budget_reserve_calls": gm_b(prop)[0], "proposer_context_max_bytes": gm_b(prop)[1]})
            assert json.dumps(new_b) == json.dumps(old_b) and "budget_reserve_calls" not in new_b["proposer"], prop
        g_b = copy.deepcopy(pp_up)
        runner.apply_pluginrsi_d1(g_b, {**pb, "proposer_budget_reserve_calls": 8, "proposer_context_max_bytes": 524288})
        assert (g_b["proposer"]["budget_reserve_calls"], g_b["proposer"]["context_max_bytes"]) == (8, 524288)
        # generated yaml keys vs upstream's ProposerConfig: pydantic validation when importable, else field names from schemas.py
        import ast
        schemas_fp = runner.KIT_DIR / "offline_bundle" / "repos" / "pluginrsi" / "src" / "pluginrsi" / "schemas.py"
        pc = next(n for n in ast.parse(schemas_fp.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "ProposerConfig")
        pc_fields = {n.target.id for n in pc.body if isinstance(n, ast.AnnAssign)}
        assert {"budget_reserve_calls", "context_max_bytes"} <= pc_fields, pc_fields
        assert {"budget_reserve_calls", "context_max_bytes"} <= set(g_b["proposer"]) and set(g_b["proposer"]) <= pc_fields | set(pp_up["proposer"])
        try:
            import pydantic  # noqa: F401
            sys.path.insert(0, str(schemas_fp.parent.parent))
            from pluginrsi.schemas import ProposerConfig  # type: ignore
            ProposerConfig.model_validate(g_b["proposer"])
            print("[selftest] proposer budget keys validated with upstream ProposerConfig (pydantic)")
        except ImportError:
            print("[selftest] pydantic not importable: proposer budget keys checked against schemas.py field names only")
        # structured + prompt JSON mode is refused before the run (upstream prompt mode refuses json_schema)
        try:
            runner.apply_pluginrsi_d1(copy.deepcopy(pp_up), _model_params({"PLUGINRSI_PROPOSER": "structured"},
                                                                            "claude-haiku-5-5", "claude-haiku-5-5", True))
            raise AssertionError("structured proposer with chat_json_mode prompt must be refused")
        except ValueError as exc:
            assert "PLUGINRSI_CHAT_JSON_MODE=native" in str(exc)
        c_st = copy.deepcopy(pp_up)
        runner.apply_pluginrsi_d1(c_st, _model_params({"PLUGINRSI_PROPOSER": "structured", "PLUGINRSI_CHAT_JSON_MODE": "native"},
                                                      "claude-haiku-5-5", "claude-haiku-5-5", True))
        assert c_st["proposer"]["command"] == st_cmd and c_st["proposer"]["agent"]["chat_json_mode"] == "native"
        # PluginRSI whole-evaluation / whole-branch wall-clock limits: off below upstream concurrency (their 3600 s
        # held-out limit includes the slot queue: 90 rows at 6 slots need ~10k-13.5k s); kept at upstream concurrency.
        # Per-trial and per-proposal limits are never touched.
        assert (_yv("concurrency"), _yv("evaluation_timeout_seconds"), _yv("local_timeout_seconds"),
                _yv("local_branch_timeout_seconds")) == ("128", "3600", "7200", "9000")
        to_up = copy.deepcopy(pr_d_up)
        to_up["evaluation"].update(evaluation_timeout_seconds=3600, local_timeout_seconds=7200, task_timeout_seconds=1200,
                                   verifier_timeout_seconds=600, worker_initialization_timeout_seconds=600)
        to_up["search"]["local_branch_timeout_seconds"] = 9000
        to_up["proposer"]["timeout_seconds"] = 1800
        for conc, want in ((6, (None, None, None)), (127, (None, None, None)), (128, (3600, 7200, 9000)), (256, (3600, 7200, 9000))):
            to = copy.deepcopy(to_up)
            runner.apply_pluginrsi_d1(to, {**_pr_params(57), "concurrency": conc})
            ev_t = to["evaluation"]
            assert (ev_t["evaluation_timeout_seconds"], ev_t["local_timeout_seconds"],
                    to["search"]["local_branch_timeout_seconds"]) == want, (conc, ev_t)
            assert (ev_t["task_timeout_seconds"], ev_t["verifier_timeout_seconds"], ev_t["worker_initialization_timeout_seconds"],
                    to["proposer"]["timeout_seconds"], ev_t["concurrency"]) == (1200, 600, 600, 3600, conc), (conc, ev_t)
        # selection / held-out valid-row threshold: upstream 0.932 needs 54 of 57 rows; the kit uses 0.9 (52 of 57 pass)
        assert _yv("full_min_valid_ratio") == "0.9322033898305084" and ev_t["full_min_valid_ratio"] == 0.9, ev_t
        assert 52 / 57 >= ev_t["full_min_valid_ratio"] > 51 / 57
        # keys absent upstream stay absent (schema default None)
        assert "evaluation_timeout_seconds" not in so0["evaluation"] and "local_branch_timeout_seconds" not in so0["search"]
        # per-trial compose project: the adapter (loaded with a stub harbor) and runner.pluginrsi_compose_project
        # give the same project name; cleanup removes only containers of this run's attempts
        import importlib.util, types
        env_mod, env_cls = runner.PLUGINRSI_DOCKER_ENV.split(":")
        stub_names = ("harbor", "harbor.environments", "harbor.environments.docker", "harbor.environments.docker.docker")
        saved_mods = {n: sys.modules.get(n) for n in stub_names}
        class _StubDockerEnv:
            def __init__(self, *a, session_id, trial_paths, **kw):
                self.session_id = session_id
        for n in stub_names:
            sys.modules[n] = types.ModuleType(n)
        sys.modules["harbor.environments.docker.docker"].DockerEnvironment = _StubDockerEnv
        try:
            spec_ad = importlib.util.spec_from_file_location(env_mod, runner.PLUGINRSI_HARBOR_DIR / f"{env_mod}.py")
            ad = importlib.util.module_from_spec(spec_ad); spec_ad.loader.exec_module(ad)
            t_dirs = [tmp / "prsi_cleanup" / "run" / "evaluations" / e / "tasks" / "t1" / a / "harbor" / "trial"
                      for e, a in (("e000000", "attempt_1"), ("e000000", "attempt_2"), ("e000001", "attempt_1"))]
            for t_dir in t_dirs:
                t_dir.mkdir(parents=True)
            names = [getattr(ad, env_cls)(session_id="trial__env", trial_paths=types.SimpleNamespace(trial_dir=t)).session_id
                     for t in t_dirs]
            assert names == [runner.pluginrsi_compose_project(t) for t in t_dirs] and len(set(names)) == 3, names
        finally:
            for n, m in saved_mods.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m
        seen_cmds: list[list[str]] = []
        def _docker_fake(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            seen_cmds.append(list(cmd))
            if cmd[:2] == ["docker", "ps"]:
                return 0, f"c1 {names[0]}\nc2 {names[0]}\nc3 trial__env-000000000000\nc4 other__env\n"
            return (0, "") if capture_output else 0
        real_run, real_which = runner.run_cmd, runner.shutil.which
        runner.run_cmd, runner.shutil.which = _docker_fake, (lambda name: "/usr/bin/docker")
        try:
            assert runner.pluginrsi_cleanup_compose_projects([tmp / "prsi_cleanup" / "run" / "evaluations"]) == 2
            assert ["docker", "rm", "-f", "c1", "c2"] in seen_cmds and ["docker", "network", "rm", f"{names[0]}_default"] in seen_cmds
            assert not any("c3" in c or "c4" in c for c in seen_cmds), seen_cmds
            seen_cmds.clear()
            assert runner.pluginrsi_cleanup_compose_projects([tmp / "prsi_cleanup_none"]) == 0 and not seen_cmds
        finally:
            runner.run_cmd, runner.shutil.which = real_run, real_which
        # PluginRSI infra resumes: the kit no longer overrides upstream's --max-infra-resumes (default 2, auto-resume with
        # --retry-infra on invalid_seed_evaluation / proposal_infra_error)
        import inspect
        up_sup = (runner.KIT_DIR / "offline_bundle" / "repos" / "pluginrsi" / "scripts" / "run_full_experiment.py").read_text()
        assert "MAX_INFRA_RESUMES = 2" in up_sup and '"--retry-infra"' in up_sup
        assert "--max-infra-resumes" not in inspect.getsource(runner.run_pluginrsi)
        assert _yv("timeout_seconds") in ("1800", "180.0")  # upstream proposer value is the first match (1800); kit sets 3600
        # periodic leftover-container cleanup: parse Docker and Podman `ps` output, then the selection rule
        now_t = 1_800_000_000.0
        def _ts(age_s: float) -> str:
            return datetime.datetime.fromtimestamp(now_t - age_s, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S +0000 UTC")
        dk = "\n".join(json.dumps(x) for x in [
            {"ID": "aaaaaaaaaaaa1", "Names": "caffe-cifar-10__abc1234-main-1", "CreatedAt": _ts(20000),
             "Labels": "com.docker.compose.project.config_files=/x/a.json,/y/b.yaml,com.docker.compose.project=caffe-cifar-10__abc1234,k=v"},
            {"ID": "bbbbbbbbbbbb2", "Names": "trial__env-0123456789ab-main-1", "CreatedAt": _ts(60), "Labels": ""},
            {"ID": "cccccccccccc3", "Names": "nginx", "CreatedAt": _ts(99999), "Labels": ""},
            {"ID": "dddddddddddd4", "Names": "x-main-1", "CreatedAt": "not a date", "Labels": ""}])
        got_dk = runner.parse_container_list(dk, now_t)
        assert [(c["id"], c["project"], round(c["age_s"])) for c in got_dk] == [
            ("aaaaaaaaaaaa", "caffe-cifar-10__abc1234", 20000), ("bbbbbbbbbbbb", "trial__env-0123456789ab", 60)], got_dk
        pm = json.dumps([{"Id": "eeeeeeeeeeee5", "Names": ["t__x-main-1"], "Created": int(now_t - 100),
                          "Labels": {"com.docker.compose.project": "t__x"}}])
        assert runner.parse_container_list(pm, now_t) == [{"id": "eeeeeeeeeeee", "project": "t__x", "age_s": 100.0}]
        assert runner.parse_container_list("garbage", now_t) == [] and runner.parse_container_list("", now_t) == []
        cs = [{"id": i, "project": p_, "age_s": a_} for i, p_, a_ in (
            ("c1", "old_done", 9000), ("c2", "old_gone", 9000), ("c3", "old_live", 9000), ("c4", "young_done", 1000),
            ("c5", "no_trial", 99999), ("c6", "no_limit", 9000), ("c7", "exactly", 3000))]
        tr = {"old_done": {"limit": 3000, "state": "finished"}, "old_gone": {"limit": 3000, "state": "gone"},
              "old_live": {"limit": 3000, "state": "live"}, "young_done": {"limit": 3000, "state": "finished"},
              "no_limit": {"limit": None, "state": "finished"}, "exactly": {"limit": 3000, "state": "gone"}}
        assert [c["id"] for c in runner.select_stale_containers(cs, tr)] == ["c1", "c2"]
        # task limit = agent + verifier timeout + 10 min; trial state; end to end on fake dirs and a fake `docker ps`
        sc_tasks = tmp / "stale_tasks"
        (sc_tasks / "caffe-cifar-10").mkdir(parents=True)
        (sc_tasks / "caffe-cifar-10" / "task.toml").write_text("[agent]\ntimeout_sec = 1200.0\n[verifier]\ntimeout_sec = 600.0\n")
        assert runner.task_container_limit(sc_tasks, "caffe-cifar-10") == 1200 + 600 + 600
        assert runner.task_container_limit(sc_tasks, "caffe-cifar") == 2400  # a name cut short matches by prefix
        assert runner.task_container_limit(sc_tasks, "nope") is None
        sc_wr = tmp / "stale_wr"
        jobs = sc_wr / "repos" / "meta-harness" / "jobs" / "2026-12-18__04-55-42"  # job dir names contain "__" too
        for tn in ("caffe-cifar-10__fin0001", "caffe-cifar-10__run0002", "caffe-cifar-10__Old0003"):  # id has upper case
            (jobs / tn / "agent").mkdir(parents=True)
            (jobs / tn / "agent" / "trial.log").write_text("x")
        (jobs / "caffe-cifar-10__fin0001" / "result.json").write_text("{}")
        long_ago = now_t - 7200
        for tn in ("caffe-cifar-10__Old0003",):
            for q in (jobs / tn, jobs / tn / "agent", jobs / tn / "agent" / "trial.log"):
                os.utime(q, (long_ago, long_ago))
        # run0002: no result.json, agent/trial.log changed 1 min ago -> live
        for q in (jobs / "caffe-cifar-10__run0002", jobs / "caffe-cifar-10__run0002" / "agent",
                  jobs / "caffe-cifar-10__run0002" / "agent" / "trial.log"):
            os.utime(q, (now_t - 60, now_t - 60))
        ps_lines = "\n".join(json.dumps({"ID": f"id_{tn}", "Names": f"{tn}-main-1", "CreatedAt": _ts(9000), "Labels": ""})
                              for tn in ("caffe-cifar-10__fin0001", "caffe-cifar-10__run0002", "caffe-cifar-10__old0003",
                                         "caffe-cifar-10__other00"))
        def _stale_fake(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            return 0, ps_lines
        real_run, real_which = runner.run_cmd, runner.shutil.which
        runner.run_cmd, runner.shutil.which = _stale_fake, (lambda name: "/usr/bin/docker")
        try:
            got_st = runner.stale_trial_containers({"TB21_TASKS_DIR": str(sc_tasks)}, sc_wr, now=now_t)
            assert sorted((c["project"], c["state"]) for c in got_st) == [
                ("caffe-cifar-10__fin0001", "finished"), ("caffe-cifar-10__old0003", "gone")], got_st
            # a process that names the job dir keeps an unfinished trial even when its files are old
            real_sub = runner.subprocess.run
            runner.subprocess.run = lambda *a_, **k_: types.SimpleNamespace(returncode=0, stdout=f"python harbor run --jobs-dir {jobs.parent} {jobs}\n")
            try:
                got_live = runner.stale_trial_containers({"TB21_TASKS_DIR": str(sc_tasks)}, sc_wr, now=now_t)
            finally:
                runner.subprocess.run = real_sub
            assert [c["state"] for c in got_live] == ["finished"], got_live
        finally:
            runner.run_cmd, runner.shutil.which = real_run, real_which
        # ALIGNED_TRAIN_IDS (smoke): exactly the picked train ids, split order, own view dir; non-train ids refused
        tr_all = split_data["train"]
        assert runner.aligned_train_pick({"ALIGNED_TRAIN_IDS": f" {tr_all[6]}, {tr_all[4]},{tr_all[6]} "}) == (tr_all[6], tr_all[4])
        assert runner.aligned_train_pick({}) == ()
        pv = runner.build_aligned_tb21_views(tmp / "work_pick", tb_mock, m_tasks=2, k_search=1, k_heldout=1, h_tasks=2,
                                             train_pick=(tr_all[6], tr_all[4]))
        assert pv["train_ids"] == [tr_all[4], tr_all[6]] and pv["m_train"] == 2 and pv["n_heldout"] == 2
        assert sorted(q.name for q in pv["train_tasks_dir"].iterdir()) == sorted([tr_all[4], tr_all[6]])
        assert [r["name"] for r in json.loads((pv["modularrsi_support_dir"] / "manifest.json").read_text())["tasks"]] == [tr_all[4], tr_all[6]]
        first2 = runner.build_aligned_tb21_views(tmp / "work_pick", tb_mock, m_tasks=2, k_search=1, k_heldout=1, h_tasks=2)
        assert first2["view_root"] != pv["view_root"] and first2["train_ids"] == tr_all[:2]
        for bad_pick in ((split_data["heldout"][0],), ("no-such-task",)):
            try:
                runner.build_aligned_tb21_views(tmp / "work_pick", tb_mock, m_tasks=2, train_pick=bad_pick)
                raise AssertionError(f"ALIGNED_TRAIN_IDS {bad_pick} must be refused")
            except ValueError as exc:
                assert "not train" in str(exc)
        assert not (set(views["train_ids"]) & set(views["heldout_ids"]))
        assert sorted(p.name for p in views["train_tasks_dir"].iterdir()) == sorted(views["train_ids"])
        assert sorted(p.name for p in views["heldout_tasks_dir"].iterdir()) == sorted(views["heldout_ids"])
        pr_tr_base = [json.loads(l)["id"].split("__r", 1)[0] for l in views["pluginrsi_train_jsonl"].read_text().splitlines() if l.strip()]
        mrsi_tr_ids = [r["name"] for r in json.loads((views["modularrsi_support_dir"] / "manifest.json").read_text())["tasks"]]
        assert sorted(set(pr_tr_base)) == sorted(views["train_ids"]) and views["train_ids"] == mrsi_tr_ids, "aligned TB2.1 train task IDs diverged across frameworks!"
        # ModularRSI support tasks: real copies whose task.toml has no [task] table, so harbor names each task after
        # its directory (bare id, matching the manifest); the source task.toml keeps "terminal-bench/<id>"
        import tomllib
        for tid in mrsi_tr_ids:
            mt = views["modularrsi_support_dir"] / "tasks" / tid
            src_toml = tomllib.loads((views["train_tasks_dir"] / tid / "task.toml").read_text())
            assert mt.is_dir() and not mt.is_symlink() and not (mt / "task.toml").is_symlink()
            assert src_toml["task"]["name"] == f"terminal-bench/{tid}"
            got_toml = tomllib.loads((mt / "task.toml").read_text())
            assert "task" not in got_toml and got_toml == {k: v for k, v in src_toml.items() if k != "task"}, tid
            assert sorted(q.name for q in mt.iterdir()) == sorted(q.name for q in (views["train_tasks_dir"] / tid).iterdir())
        for tdir in sorted((runner.KIT_DIR / "offline_bundle" / "tb21-tasks").iterdir()):  # every TB2.1 task strips cleanly
            if (tdir / "task.toml").is_file():
                orig = (tdir / "task.toml").read_text()
                assert tomllib.loads(runner.strip_task_package_section(orig)) == {k: v for k, v in tomllib.loads(orig).items() if k != "task"}, tdir.name

        # T1: dead terminal-bench git pin dropped from a copy of the real upstream pyproject.toml; the empty
        # [tool.uv.sources] table left behind is still valid TOML
        import tomllib
        mh_pp_up = runner.KIT_DIR / "offline_bundle" / "repos" / "meta-harness" / "reference_examples" / "terminal_bench_2" / "pyproject.toml"
        mh_pp = tmp / "mh_pyproject" / "pyproject.toml"
        mh_pp.parent.mkdir()
        shutil.copy2(mh_pp_up, mh_pp)
        assert runner.MH_DEAD_TB_PIN in mh_pp.read_text()
        runner._mh_drop_dead_tb_pin(mh_pp)
        mh_pp_toml = tomllib.loads(mh_pp.read_text())
        assert runner.MH_DEAD_TB_PIN not in mh_pp.read_text() and mh_pp_toml["tool"]["uv"]["sources"] == {}, mh_pp_toml
        assert "terminal-bench==0.2.18" in mh_pp_toml["project"]["dependencies"]
        assert tomllib.loads(mh_pp_up.read_text())["tool"]["uv"]["sources"]["terminal-bench"]["rev"] == runner.MH_DEAD_TB_PIN
        before_txt = mh_pp.read_text()
        runner._mh_drop_dead_tb_pin(mh_pp)
        assert mh_pp.read_text() == before_txt  # idempotent

        mh_tb_patch_dir = tmp / "mh_tb_patch"
        (mh_tb_patch_dir / "scripts").mkdir(parents=True)
        (mh_tb_patch_dir / "meta_harness.py").write_text(
            'import claude_wrapper\nMODEL = "anthropic/claude-opus-4-6"\nN_EVAL_TASKS = 89  # full official TB2 dataset used in the paper runs\n'
            'saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)\n    result = claude_wrapper.run(\nmodel="opus",\n'
        )
        (mh_tb_patch_dir / "scripts" / "run_eval.sh").write_text(
            'case "$HARBOR_ENVIRONMENT" in\n    runloop|modal) ;;\nesac\n    -d "terminal-bench@2.0"\n'
        )
        runner._patch_meta_harness_tb2(mh_tb_patch_dir)
        assert (mh_tb_patch_dir / "mh_litellm_proposer.py").is_file()
        assert "runloop|modal|docker" in (mh_tb_patch_dir / "scripts" / "run_eval.sh").read_text()
        assert "HARBOR_TASKS_DIR" in (mh_tb_patch_dir / "scripts" / "run_eval.sh").read_text()
        mh_patched_src = (mh_tb_patch_dir / "meta_harness.py").read_text()
        assert "HARBOR_MODEL" in mh_patched_src and "mh_litellm_proposer.run" in mh_patched_src
        # S3: Meta-Harness solver temperature. The real upstream run_eval.sh, patched, run with a stub `uv` that records
        # its argv: claude-* -> `--ak temperature=null` (no temperature sent), other models -> upstream 0.7.
        mh_rt = tmp / "mh_runeval_real"
        (mh_rt / "scripts").mkdir(parents=True)
        shutil.copy2(runner.KIT_DIR / "offline_bundle" / "repos" / "meta-harness" / "reference_examples" / "terminal_bench_2"
                     / "scripts" / "run_eval.sh", mh_rt / "scripts" / "run_eval.sh")
        (mh_rt / "meta_harness.py").write_text("")
        runner._patch_meta_harness_tb2(mh_rt)
        mh_stub = tmp / "mh_uv_stub"
        mh_stub.mkdir()
        (mh_stub / "uv").write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$UV_ARGS_OUT.$$"\n')
        os.chmod(mh_stub / "uv", 0o755)
        for model, want in (("openai/claude-haiku-5-5", "temperature=null"), ("anthropic/claude-sonnet-5-5", "temperature=null"),
                            ("openai/gemini-4-neon", "temperature=0.7")):
            out_dir = tmp / f"mh_uv_out_{len(list(tmp.glob('mh_uv_out_*')))}"
            out_dir.mkdir()
            t_env = dict(os.environ, PATH=f"{mh_stub}{os.pathsep}{os.environ.get('PATH', '')}", HARBOR_ENVIRONMENT="docker",
                         HARBOR_EXTERNAL_TIMEOUT="1", HARBOR_TASKS_DIR=str(tmp), UV_ARGS_OUT=str(out_dir / "args"))
            t_env.pop("RSI_KIT_MH_TEMPERATURE", None)
            runner.mh_solver_temperature_env({}, model, t_env)
            subprocess.run(["bash", str(mh_rt / "scripts" / "run_eval.sh"), "agents.x:AgentHarness", "full", "1", "1"],
                           env=t_env, check=True, capture_output=True)
            runs = [f.read_text().split("\n") for f in out_dir.iterdir()]
            harbor_argv = next(a for a in runs if a[:3] == ["run", "harbor", "run"])
            temps = [harbor_argv[i + 1] for i, a in enumerate(harbor_argv) if a == "--ak"]
            assert temps == [want], (model, temps)
        mh_t_env: dict[str, str] = {}
        assert runner.mh_solver_temperature_env({"MH_SOLVER_TEMPERATURE": "0.2"}, "claude-opus-5-5", mh_t_env) == "0.2"
        assert mh_t_env["RSI_KIT_MH_TEMPERATURE"] == "0.2"
        assert runner.mh_solver_temperature_env({"MH_SOLVER_TEMPERATURE": "auto"}, "gemini-4-neon", mh_t_env) is None
        assert "RSI_KIT_MH_TEMPERATURE" not in mh_t_env
        for bad in ("warm", "nan"):
            try:
                runner.mh_solver_temperature_env({"MH_SOLVER_TEMPERATURE": bad}, "m", {})
                raise AssertionError(f"bad MH_SOLVER_TEMPERATURE {bad!r} must be refused")
            except ValueError:
                pass
        # S3: AHE solver: upstream `prepare --drop-sampling` for a claude-* solver (auto), forced by 1 / 0
        assert runner.ahe_drop_sampling({}, "claude-haiku-5-5") and runner.ahe_drop_sampling({}, "openai/claude-opus-5-5")
        assert not runner.ahe_drop_sampling({}, "gemini-4-neon") and not runner.ahe_drop_sampling({"AHE_DROP_SAMPLING": "0"}, "claude-x")
        assert runner.ahe_drop_sampling({"AHE_DROP_SAMPLING": "1"}, "gemini-4-neon")
        # proposer side: AHE_EVOLVE_DROP_SAMPLING, same rule; applied to config.yaml + installed ADB config in run_ahe
        ev_key = "AHE_EVOLVE_DROP_SAMPLING"
        assert runner.ahe_drop_sampling({"AHE_DROP_SAMPLING": "0"}, "claude-haiku-5-5", ev_key)
        assert not runner.ahe_drop_sampling({ev_key: "0"}, "claude-haiku-5-5", ev_key)
        assert not runner.ahe_drop_sampling({}, "deepseek-v4-flash", ev_key)
        compile(runner.AHE_PROPOSER_SAMPLING_CODE, "ahe_proposer_sampling", "exec")
        assert "ahe_apply_proposer_sampling(py, run_out / \"config.yaml\"" in Path(runner.__file__).read_text()
        # AHE adapter llm_patch (ahe_evo.py build_config): effort as reasoning_effort on chat completions (no
        # `reasoning` argument there), upstream's reasoning dict otherwise. Run the real nested function via ast.
        import ast
        evo_src = (runner.KIT_DIR / "offline_bundle" / "ahe_local_docker" / "ahe-evo-run" / "ahe_evo.py").read_text()
        bc = next(n for n in ast.walk(ast.parse(evo_src)) if isinstance(n, ast.FunctionDef) and n.name == "build_config")
        lp = next(n for n in bc.body if isinstance(n, ast.FunctionDef) and n.name == "llm_patch")
        lp_ns: dict = {}
        exec(compile(ast.Module(body=[lp], type_ignores=[]), "llm_patch", "exec"), lp_ns)
        assert lp_ns["llm_patch"]("openai_chat_completion", "high") == {"stream": True, "api_type": "openai_chat_completion", "reasoning_effort": "high"}
        assert lp_ns["llm_patch"]("openai_responses", "xhigh") == {"stream": True, "api_type": "openai_responses", "reasoning": {"effort": "xhigh", "summary": "detailed"}}
        assert lp_ns["llm_patch"]("openai_chat_completion", "", {"model": "x"}) == {"stream": True, "api_type": "openai_chat_completion", "model": "x"}
        # AHE daytona pin = the versions in harbor-ljh's uv.lock
        ljh_lock = tomllib.loads((runner.KIT_DIR / "offline_bundle" / "ahe_local_docker" / "harbor-ljh" / "uv.lock").read_text())
        locked = {pk["name"]: pk["version"] for pk in ljh_lock["package"] if pk["name"].startswith("daytona")}
        assert sorted(runner.AHE_KIT_CONSTRAINTS) == sorted(f"{n}=={v}" for n, v in locked.items()), locked
        # openai / anthropic: same major as nexau's uv.lock, on the host (kit-constraints) and in the task container
        nx_lock = tomllib.loads((runner.KIT_DIR / "offline_bundle" / "repos" / "nexau" / "uv.lock").read_text())
        nx = {pk["name"]: pk["version"] for pk in nx_lock["package"] if pk["name"] in ("openai", "anthropic")}
        assert runner.AHE_SDK_CONSTRAINTS == [f"openai<{int(nx['openai'].split('.')[0]) + 1}",
                                              f"anthropic<{int(nx['anthropic'].split('.')[0]) + 1}"], nx
        tpl_txt = (runner.KIT_DIR / "offline_bundle" / "ahe_local_docker" / "ahe-evo-run" / "install_nexau_evo.sh.j2").read_text()
        pip_line = [ln for ln in tpl_txt.splitlines() if not ln.lstrip().startswith("#") and "&& break || sleep 10" in ln
                    and "ag-ui-protocol" in ln]
        assert len(pip_line) == 1 and all(f'"{c}"' in pip_line[0] for c in runner.AHE_SDK_CONSTRAINTS), pip_line

        # S4: staged ADB copy requires nexau from git; with the bundled nexau dir it becomes plain "nexau" (idempotent)
        adb_up = runner.KIT_DIR / "offline_bundle" / "repos" / "ahe" / "agents" / "evolve_agent" / "skills" / "agent-debugger-cli" / "_source"
        adb_stage = tmp / "ahe_stage" / ".build" / "adb_src"
        adb_stage.mkdir(parents=True)
        shutil.copy2(adb_up / "pyproject.toml", adb_stage / "pyproject.toml")
        up_pp = (adb_up / "pyproject.toml").read_text()
        assert '"nexau @ git+https://github.com/hzhua/nexau.git@28511d9f0362191a6c378fd441b2be55309a9e32"' in up_pp
        assert runner.ahe_adb_use_local_nexau(adb_stage) is True
        st_pp = (adb_stage / "pyproject.toml").read_text()
        assert '    "nexau",\n' in st_pp and "git+" not in st_pp and st_pp.replace('"nexau",', "", 1) == up_pp.replace(
            '"nexau @ git+https://github.com/hzhua/nexau.git@28511d9f0362191a6c378fd441b2be55309a9e32",', "", 1)
        assert runner.ahe_adb_use_local_nexau(adb_stage) is False and (adb_stage / "pyproject.toml").read_text() == st_pp
        try:
            runner.ahe_adb_use_local_nexau(adb_up, runner.KIT_DIR / "offline_bundle")
            raise AssertionError("must refuse to edit offline_bundle")
        except RuntimeError:
            pass
        assert (adb_up / "pyproject.toml").read_text() == up_pp
        # download_frameworks('ahe') with a mini bundle: an adb_src left by an earlier failed attempt is rewritten too
        mb = tmp / "mini_bundle"
        (mb / "repos" / "ahe" / "agents" / "evolve_agent" / "skills" / "agent-debugger-cli" / "_source").mkdir(parents=True)
        (mb / "repos" / "nexau").mkdir(parents=True)
        (mb / "repos" / "nexau" / "pyproject.toml").write_text('[project]\nname = "nexau"\n')
        (mb / "ahe_local_docker" / "ahe-evo-run").mkdir(parents=True)
        mb_wr = (tmp / "mini_bundle_work").resolve()
        old_adb = mb_wr / "repos" / "ahe-evo-run" / ".build" / "adb_src"
        old_adb.mkdir(parents=True)
        shutil.copy2(adb_up / "pyproject.toml", old_adb / "pyproject.toml")
        dl_cmds: list[list[str]] = []
        saved_dl = (runner.run_cmd, runner.ensure_venv)
        runner.run_cmd = lambda cmd, *a, **k: dl_cmds.append(list(cmd)) or 0
        runner.ensure_venv = lambda d: d / "bin" / "python"
        try:
            runner.download_frameworks({"WORK_ROOT": str(mb_wr), "OFFLINE_BUNDLE_DIR": str(mb)}, ["ahe"])
        finally:
            runner.run_cmd, runner.ensure_venv = saved_dl
        assert any(str(old_adb) in c and str(mb_wr / "repos" / "nexau") in c for c in dl_cmds), dl_cmds
        assert "git+" not in (old_adb / "pyproject.toml").read_text() and (adb_up / "pyproject.toml").read_text() == up_pp

        # 0d1. ModularRSI per-slot snapshot dirs used by --skip-done (F5)
        mr_snap = tmp / "snapshots" / "modularrsi__claude-haiku-5-5"
        mr_slot_dirs = runner.modularrsi_slot_snap_dirs({"MODULARRSI_MODULE": "all"}, mr_snap)
        assert [d.name for _, d in mr_slot_dirs] == [f"modularrsi__claude-haiku-5-5__{s}" for s in runner.MODULARRSI_ALL_SLOTS]
        assert runner.modularrsi_slot_snap_dirs({"MODULARRSI_MODULE": "tools"}, mr_snap) == [("tools", mr_snap)]
        # Outer cost check sums all slot snapshots; unknown cost stays unknown (F6)
        slot_costs = [1.5, None, 2.0, None, 0.25]
        for (_, d), c in zip(mr_slot_dirs, slot_costs):
            d.mkdir(parents=True)
            (d / "rounds.json").write_text(json.dumps({"summary": {"total_cost_usd": c}}))
        slot_fps = [d / "rounds.json" for _, d in mr_slot_dirs]
        c_sum, c_unknown = runner.logged_cost_usd(slot_fps)
        assert c_sum == 3.75 and c_unknown == [str(slot_fps[1]), str(slot_fps[3])], (c_sum, c_unknown)
        assert runner.logged_cost_usd([slot_fps[1]]) == (None, [str(slot_fps[1])])

        # 0d2. End-to-end 3-turn mock test of pure-Python mh_litellm_proposer (tool calls + path confinement + JSON log)
        prop_ws = tmp / "mh_proposer_ws"
        (prop_ws / "agents").mkdir(parents=True)
        (prop_ws / "agents" / "baseline_kira.py").write_text("class AgentHarness:\n    pass\n")
        (prop_ws / "skill").mkdir()
        (prop_ws / "skill" / "SKILL.md").write_text("# Meta-Harness TB2 Skill\nProduce 1 variant.\n")
        turn_idx = {"n": 0}
        def _mock_completion(**kw):
            turn_idx["n"] += 1
            if turn_idx["n"] == 1:
                assert "Meta-Harness TB2 Skill" in kw["messages"][0]["content"]
                return {
                    "usage": {"prompt_tokens": 500, "completion_tokens": 120},
                    "choices": [{"message": {"content": "", "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "agents/baseline_kira.py"})}},
                        {"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "../../etc/passwd"})}},
                    ]}}],
                }
            if turn_idx["n"] == 2:
                return {
                    "usage": {"prompt_tokens": 800, "completion_tokens": 200},
                    "choices": [{"message": {"content": "", "tool_calls": [
                        {"id": "t3", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "agents/iter1_sym.py", "content": "class AgentHarness:\n    x = 1\n"})}},
                        {"id": "t4", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "logs/pending_eval.json", "content": json.dumps({"candidates": [{"name": "iter1_sym", "import_path": "agents.iter1_sym:AgentHarness"}]})})}},
                    ]}}],
                }
            return {
                "usage": {"prompt_tokens": 900, "completion_tokens": 80},
                "choices": [{"message": {"content": "Proposed iter1_sym."}}],
            }
        pres = mh_litellm_proposer.run(
            prompt="Run iteration 1", model="gemini/gemini-4-hydrogen",
            skills=[str(prop_ws / "skill")], cwd=str(prop_ws),
            log_dir=str(prop_ws / "logs" / "claude_sessions"), name="iter1",
            completion_fn=_mock_completion,
        )
        assert pres.exit_code == 0 and (prop_ws / "logs" / "pending_eval.json").is_file()
        assert pres.tool_calls[1].is_error and "escapes workspace" in pres.tool_calls[1].output
        assert pres.token_usage["total_tokens"] == 2600 and (prop_ws / "logs" / "claude_sessions" / "iter1.json").is_file()

        # 0e. Keep split_diff_chunks +++ /dev/null deletion coverage (used by v4 audit & diff utilities)
        del_diff = "diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n-a\n-b\n-c\n"
        chunks_del = snapshot_collector.split_diff_chunks(del_diff)
        assert len(chunks_del) == 1 and chunks_del[0][0] == "old.py" and chunks_del[0][2] is True
        assert snapshot_collector.diff_counts_from_unified(chunks_del[0][1]) == (0, 3, 0)

        payloads = []

        # 1a. meta-harness REAL upstream layout: logs/<run_name>/evolution_summary.jsonl (avg_val) + results/**/test.json (KC-3)
        mh_dir = tmp / "mh_run"
        (mh_dir / "agents").mkdir(parents=True)
        (mh_dir / "agents" / "__init__.py").write_text("")
        (mh_dir / "agents" / "no_memory.py").write_text("def run(x):\n    return x\n")
        (mh_dir / "agents" / "fewshot_memory.py").write_text("def run(x):\n    return x\n")
        (mh_dir / "agents" / "fewshot_all.py").write_text('"""Base."""\ndef run(x):\n    return x\n')
        (mh_dir / "agents" / "evo_a.py").write_text('"""A."""\ndef run(x):\n    return x + 1\n')
        (mh_dir / "agents" / "evo_b.py").write_text('"""B."""\n@tool\ndef check(): pass\n@tool\ndef extra(): pass\ndef run(x):\n    return x + 2\n')
        mh_log = mh_dir / "logs" / "claude_sonnet_2r"
        (mh_log / "results" / "m1" / "USPTO" / "evo_b").mkdir(parents=True)
        (mh_log / "evolution_summary.jsonl").write_text(
            json.dumps({"iteration": 1, "system": "evo_a", "avg_val": 40.0, "axis": "ctx"}) + "\n"
            + json.dumps({"iteration": 1, "system": "evo_b", "avg_val": 62.5, "axis": "ctx"}) + "\n"
        )
        (mh_log / "results" / "m1" / "USPTO" / "evo_b" / "test.json").write_text(
            json.dumps({"memory_system": "evo_b", "accuracy": 0.68, "llm_input_tokens": 1000, "llm_output_tokens": 200})
        )
        mh_r = snapshot_collector.collect_meta_harness(mh_dir, run_name="claude_sonnet_2r")
        assert len(mh_r) == 2 and mh_r[1]["label"] == "evo_b" and mh_r[1]["score_val"] == 62.5
        assert mh_r[1]["score_test"] == 68.0 and mh_r[1]["tokens"] == 1200 and mh_r[1]["unimported_py_loc"] is None
        payloads.append(snapshot_collector.summarize_rounds("meta-harness", "claude-sonnet-5-5_1r", mh_r))
        payloads.append(snapshot_collector.summarize_rounds("meta-harness", "claude-sonnet-5-5@gemini-4-neon_1r", mh_r))

        # 1b. meta-harness mtime fallback must exclude all 3 BASELINE_FILES (KC-3)
        mh_fb = tmp / "mh_fallback"
        (mh_fb / "agents").mkdir(parents=True)
        for fn in ("__init__.py", "no_memory.py", "fewshot_memory.py", "fewshot_all.py"):
            (mh_fb / "agents" / fn).write_text("def run(x):\n    return x\n")
        (mh_fb / "agents" / "evo_only.py").write_text("def run(x):\n    y = x + 1\n    return y\n")
        mh_fb_r = snapshot_collector.collect_meta_harness(mh_fb)
        assert [r["label"] for r in mh_fb_r] == ["fewshot_all", "evo_only"], f"baseline leaked into rounds: {mh_fb_r}"

        # 1c. meta-harness REAL Terminal-Bench 2 layout (`agent`, `import_path`, `avg_pass_rate`, `rollout_metrics`, `baseline_kira.py`)
        mh_tb = tmp / "mh_tb2"
        (mh_tb / "agents").mkdir(parents=True)
        (mh_tb / "agents" / "baseline_kira.py").write_text("class AgentHarness:\n    pass\n")
        (mh_tb / "agents" / "iter1_ctx.py").write_text("class AgentHarness:\n    def run(self):\n        return 1\n")
        (mh_tb / "logs" / "tb2_run" / "results").mkdir(parents=True)
        (mh_tb / "logs" / "tb2_run" / "evolution_summary.jsonl").write_text(
            json.dumps({
                "iteration": 1, "agent": "iter1-ctx", "import_path": "agents.iter1_ctx:AgentHarness",
                "avg_pass_rate": 0.65, "per_task": {"t1": 0.65},
                # summarize_trial_metrics keys (meta_harness.py:345-355)
                "rollout_metrics": {"n_trials": 114, "total_cost_usd": 0.42, "mean_cost_usd": 0.004, "total_input_tokens": 12000,
                                    "total_output_tokens": 2000, "total_cache_tokens": 500, "mean_turns": 9.0, "per_task": {}},
            }) + "\n"
        )
        # D3: Phase 0 baseline jobs (jobs/<run>/<baseline>-t<k>) and proposer sessions (claude_sessions/iter<N>.json)
        for bl in ("kira-baseline-t2", "terminus2-baseline-t2"):
            for i in range(2):
                (mh_tb / "jobs" / "tb2_run" / bl / f"t{i}__abc").mkdir(parents=True)
                (mh_tb / "jobs" / "tb2_run" / bl / f"t{i}__abc" / "result.json").write_text(json.dumps({
                    "task_name": f"terminal-bench/t{i}", "verifier_result": {"rewards": {"reward": 1.0}},
                    "agent_result": {"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.01}}))
        (mh_tb / "jobs" / "tb2_run" / "kira-baseline-t2" / "result.json").write_text(json.dumps({"stats": {}}))
        (mh_tb / "logs" / "tb2_run" / "claude_sessions").mkdir(parents=True)
        (mh_tb / "logs" / "tb2_run" / "claude_sessions" / "iter1.json").write_text(json.dumps({"token_usage": {"total_tokens": 500}, "cost_usd": 0.0}))
        (mh_tb / "logs" / "tb2_run" / "claude_sessions" / "iter2.json").write_text(json.dumps({"token_usage": {"total_tokens": 300}, "cost_usd": 0.02}))
        (mh_tb / "logs" / "tb2_run" / "results" / "heldout_summary.json").write_text(
            json.dumps({"baseline_kira": {"avg_pass_rate": 0.4}, "iter1_ctx": {"avg_pass_rate": 0.55}})
        )
        mh_tb_r = snapshot_collector.collect_meta_harness(mh_tb, run_name="tb2_run")
        assert len(mh_tb_r) == 2 and mh_tb_r[0]["label"] == "baseline_kira" and mh_tb_r[0]["score_test"] == 0.4
        assert mh_tb_r[1]["label"] == "iter1_ctx" and mh_tb_r[1]["score_val"] == 0.65 and mh_tb_r[1]["score_test"] == 0.55
        assert mh_tb_r[1]["tokens"] == 14000 + 500 and mh_tb_r[1]["cost_usd"] == 0.42  # + proposer iter1 tokens
        assert (mh_tb_r[0]["cum_search_trials"], mh_tb_r[0]["cum_search_tokens"], mh_tb_r[0]["cum_search_cost_usd"]) == (4, 440, 0.04), mh_tb_r[0]
        assert (mh_tb_r[1]["cum_search_trials"], mh_tb_r[1]["cum_search_tokens"], mh_tb_r[1]["cum_search_cost_usd"]) == (118, 440 + 14000 + 500, 0.46), mh_tb_r[1]
        assert "proposer_cost" in mh_tb_r[1]["cum_search_missing"]

        # 1c2. Shared tb2 workspace: current run has no logs yet -> never use another run's logs (F4)
        mh_sh = tmp / "mh_shared"
        (mh_sh / "agents").mkdir(parents=True)
        (mh_sh / "agents" / "baseline_kira.py").write_text("class AgentHarness:\n    pass\n")
        prev_log = mh_sh / "logs" / "claude-haiku-5-5_tb21_m57_20r"
        (prev_log / "results").mkdir(parents=True)
        (prev_log / "evolution_summary.jsonl").write_text(json.dumps({
            "iteration": 1, "agent": "iter1_prev", "import_path": "agents.iter1_prev:AgentHarness",
            "avg_pass_rate": 0.5, "per_task": {"t1": 0.5}}) + "\n")
        (prev_log / "results" / "heldout_summary.json").write_text(json.dumps({"baseline_kira": {"avg_pass_rate": 0.33}}))
        (mh_sh / "logs" / "claude-sonnet-5-5_tb21_m57_20r").mkdir(parents=True)
        mh_sh_r = snapshot_collector.collect_meta_harness(mh_sh, run_name="claude-sonnet-5-5_tb21_m57_20r")
        assert [r["label"] for r in mh_sh_r] == ["baseline_kira"], mh_sh_r
        assert all(r["score_test"] is None and r["score_val"] is None for r in mh_sh_r), f"foreign run score attached: {mh_sh_r}"

        # 1c3. Before a new MH model run, other runs' logs/jobs/agents leave the shared tb2 workspace (F7 / MH-4)
        mh_ws = tmp / "mh_ws_tb2"
        (mh_ws / "agents").mkdir(parents=True)
        for fn in ("__init__.py", "baseline_kira.py", "baseline_terminus2.py"):
            (mh_ws / "agents" / fn).write_text("class AgentHarness:\n    pass\n")
        (mh_ws / "agents" / "iter1_a.py").write_text("class AgentHarness:\n    def run(self):\n        return 1\n")
        (mh_ws / "logs" / "runA").mkdir(parents=True)
        (mh_ws / "logs" / "runA" / "evolution_summary.jsonl").write_text(json.dumps({
            "iteration": 1, "agent": "iter1_a", "import_path": "agents.iter1_a:AgentHarness", "avg_pass_rate": 0.5, "per_task": {"t1": 0.5}}) + "\n")
        (mh_ws / "jobs" / "runA" / "heldout" / "heldout_baseline_kira").mkdir(parents=True)
        (mh_ws / "logs" / "runB").mkdir(parents=True)
        mh_arch = tmp / "work_mh" / "mh_archive"
        mh_arch.mkdir(parents=True)
        (mh_arch / ".tb2_agents_owner").write_text("runA\n")
        runner.mh_archive_other_runs(mh_ws, mh_arch, "runB")
        assert sorted(p.name for p in (mh_ws / "logs").iterdir()) == ["runB"] and not (mh_ws / "jobs" / "runA").exists()
        assert sorted(p.name for p in (mh_ws / "agents").iterdir()) == ["__init__.py", "baseline_kira.py", "baseline_terminus2.py"]
        assert (mh_arch / "runA" / "logs" / "runA" / "evolution_summary.jsonl").is_file()
        assert (mh_arch / "runA" / "jobs" / "runA" / "heldout" / "heldout_baseline_kira").is_dir()
        assert (mh_arch / "runA" / "agents" / "iter1_a.py").is_file()
        assert (mh_arch / ".tb2_agents_owner").read_text().strip() == "runB"
        arch_r = snapshot_collector.collect_meta_harness(mh_arch / "runA", run_name="runA")
        assert [r["label"] for r in arch_r] == ["baseline_kira", "iter1_a"], arch_r
        ho_out = tmp / "work_mh" / "mh_heldout" / "runB" / "heldout_summary.json"
        ho_out.parent.mkdir(parents=True)
        ho_out.write_text(json.dumps({"baseline_kira": {"avg_pass_rate": 0.2}}))
        ws_r = snapshot_collector.collect_meta_harness(mh_ws, run_name="runB", heldout_summary=ho_out)
        assert ws_r[0]["label"] == "baseline_kira" and ws_r[0]["score_test"] == 0.2, ws_r
        # S1: a re-run with the same run name moves its own previous logs/jobs/candidates aside (prev1, prev2, ...)
        (mh_ws / "logs" / "runB" / "evolution_summary.jsonl").write_text("{}\n")
        (mh_ws / "jobs" / "runB" / "kira-baseline-t2").mkdir(parents=True)
        (mh_ws / "agents" / "iter1_b.py").write_text("class AgentHarness:\n    pass\n")
        (mh_ws / "agents" / "__pycache__").mkdir(exist_ok=True)
        (mh_ws / "agents" / "__pycache__" / "iter1_b.cpython-312.pyc").write_bytes(b"x")
        (mh_ws / "agents" / "__pycache__" / "baseline_kira.cpython-312.pyc").write_bytes(b"x")
        own = runner.mh_archive_own_previous(mh_ws, mh_arch, "runB")
        # the candidate's bytecode goes with it; the baseline's stays
        assert sorted(p.name for p in (mh_ws / "agents" / "__pycache__").iterdir()) == ["baseline_kira.cpython-312.pyc"]
        assert (mh_arch / "runB.prev1" / "agents" / "__pycache__" / "iter1_b.cpython-312.pyc").is_file()
        assert len(own) == 4 and not (mh_ws / "logs" / "runB").exists() and not (mh_ws / "jobs" / "runB").exists(), own
        assert sorted(p.name for p in (mh_ws / "agents").iterdir()) == ["__init__.py", "__pycache__", "baseline_kira.py", "baseline_terminus2.py"]
        assert (mh_arch / "runB.prev1" / "logs" / "runB" / "evolution_summary.jsonl").is_file()
        assert (mh_arch / "runB.prev1" / "jobs" / "runB" / "kira-baseline-t2").is_dir()
        assert (mh_arch / "runB.prev1" / "agents" / "iter1_b.py").is_file()
        (mh_ws / "jobs" / "runB").mkdir(parents=True)
        runner.mh_archive_own_previous(mh_ws, mh_arch, "runB")
        assert (mh_arch / "runB.prev2" / "jobs" / "runB").is_dir() and runner.mh_archive_own_previous(mh_ws, mh_arch, "runB") == []

        # 1d. D2: MH held-out targets = baseline_kira (round 0) + EVERY candidate benchmarked on train in each iteration
        # (upstream evolution_summary rows: per_task {} = never benchmarked, meta_harness.py:741-747 / :828)
        mh_ho_log = tmp / "mh_ho" / "logs" / "run_x"
        mh_ho_log.mkdir(parents=True)
        (mh_ho_log / "frontier_val.json").write_text(json.dumps({
            "build-cython-ext": {"best_agent": "iter2_retry", "pass_rate": 1.0},
            "_best": {"agent": "iter2_retry", "avg_pass_rate": 0.6},
        }))
        (mh_ho_log / "evolution_summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
            {"iteration": 1, "agent": "iter1_ctx", "import_path": "agents.iter1_ctx:AgentHarness", "avg_pass_rate": 0.5,
             "per_task": {"build-cython-ext": 0.5}, "hypothesis": "", "changes": "", "delta": 0.1, "outcome": "50.0% (+10.0%)"},
            {"iteration": 1, "agent": "iter1_worse", "import_path": "agents.iter1_worse:AgentHarness", "avg_pass_rate": 0.1,
             "per_task": {"build-cython-ext": 0.1}, "hypothesis": "", "changes": "", "delta": -0.3, "outcome": "10.0% (-30.0%)"},
            {"iteration": 1, "agent": "iter1_bad", "import_path": "agents.iter1_bad:AgentHarness", "avg_pass_rate": 0.0,
             "per_task": {}, "hypothesis": "", "changes": "", "delta": -0.4, "outcome": "failed"},
            {"iteration": 2, "agent": "iter2_retry", "import_path": "agents.iter2_retry:AgentHarness", "avg_pass_rate": 0.6,
             "per_task": {"build-cython-ext": 1.0}, "hypothesis": "", "changes": "", "delta": 0.1, "outcome": "60.0% (+10.0%)"},
            {"iteration": 4, "agent": "iter4_late", "import_path": "agents.iter4_late:AgentHarness", "avg_pass_rate": 0.2,
             "per_task": {"build-cython-ext": 0.2}, "hypothesis": "", "changes": "", "delta": -0.4, "outcome": "20.0% (-40.0%)"},
        ]))
        ho_targets = runner.mh_heldout_targets(mh_ho_log)
        assert [(t["label"], t["round"]) for t in ho_targets] == [
            ("baseline_kira", 0), ("iter1_ctx", 1), ("iter1_worse", 1), ("iter2_retry", 2), ("iter4_late", 4)], ho_targets
        assert ho_targets[0]["import_path"] == "agents.baseline_kira:AgentHarness"
        assert ho_targets[2]["import_path"] == "agents.iter1_worse:AgentHarness"
        # Later proposer session rewrote iter1_ctx.py (no per-iteration agent copies upstream) -> flagged
        (mh_ho_log / "claude_sessions").mkdir()
        (mh_ho_log / "claude_sessions" / "iter3.json").write_text(json.dumps({"files_written": {"agents/iter1_ctx.py": {"lines_written": 9}}}))
        (mh_ho_log / "claude_sessions" / "iter1.json").write_text(json.dumps({"files_written": {"agents/iter1_ctx.py": {"lines_written": 7}}}))
        assert runner.mh_rewritten_later(mh_ho_log, "iter1_ctx", 1) == [3] and runner.mh_rewritten_later(mh_ho_log, "iter2_retry", 2) == []
        # No benchmarked evolved candidate -> baseline only
        (mh_ho_log / "evolution_summary.jsonl").write_text(json.dumps(
            {"iteration": 1, "agent": "iter1_bad", "import_path": "agents.iter1_bad:AgentHarness", "avg_pass_rate": 0.0, "per_task": {}}) + "\n")
        assert [t["label"] for t in runner.mh_heldout_targets(mh_ho_log)] == ["baseline_kira"]
        # Held-out job scoring: reward >= 1 passes, missing reward = 0, mean of per-task means, task_name field
        hj = tmp / "mh_ho_job" / "heldout_iter1_ctx"
        # R1: harbor writes task_name "terminal-bench/<id>" (one bare-form trial is kept for the bare case)
        for i, (tn, rw) in enumerate([("terminal-bench/task-a", 1.0), ("terminal-bench/task-a", 0.0), ("task-a", 1.0),
                                      ("terminal-bench/task-b-with-a-long-name-cut-at-32", None)]):
            tdir = hj / f"{tn.rsplit('/', 1)[-1][:32]}__{i:07d}"
            tdir.mkdir(parents=True)
            vr = {"rewards": {"reward": rw}} if rw is not None else None
            (tdir / "result.json").write_text(json.dumps({
                "task_name": tn, "verifier_result": vr, "agent_result": {"n_input_tokens": 100, "n_output_tokens": 10, "cost_usd": 0.0}}))
        (hj / "result.json").write_text(json.dumps({"stats": {"n_completed_trials": 4}}))
        hsc = runner.score_harbor_trials(hj)
        assert hsc == {"avg_pass_rate": round((2 / 3 + 0) / 2, 4), "n_tasks": 2, "n_trials": 4, "n_no_reward": 1, "n_errors": 0,
                       "tokens": 440, "cost_usd": None}, hsc
        # Expected task list x k: a task with no trial dir and a task with fewer trials than k count as 0 (killed trials)
        hsc2 = runner.score_harbor_trials(hj, ["task-a", "task-b-with-a-long-name-cut-at-32", "task-c"], 3)
        assert hsc2["n_missing"] == 2 + 3 and hsc2["n_tasks"] == 3 and hsc2["n_trials"] == 4 and hsc2["n_no_reward"] == 1, hsc2
        assert hsc2["avg_pass_rate"] == round((2 / 3 + 0 + 0) / 3, 4), hsc2
        assert runner.score_harbor_trials(hj, ["task-a"], 3)["n_missing"] == 0
        assert [runner.harbor_task_id(x) for x in ("terminal-bench/task-a", "task-a", "a/b/task-a")] == ["task-a"] * 3
        # A failed/timed-out Meta-Harness search must not skip the held-out of what exists on disk (baseline + benchmarked candidates)
        e2e_wr = tmp / "mh_e2e_wr"
        e2e_tb2 = e2e_wr / "repos" / "meta-harness" / "reference_examples" / "terminal_bench_2"
        e2e_tb2.mkdir(parents=True)
        e2e_views = {"m_train": 5, "k_search": 1, "k_heldout": 2, "n_heldout": 3, "heldout_ids": ["ha", "hb", "hc"],
                     "train_tasks_dir": tmp / "e2e_train", "heldout_tasks_dir": tmp / "e2e_held"}
        e2e_cfg = {"WORK_ROOT": str(e2e_wr), "USE_CUSTOM_GATEWAY": "1", "CUSTOM_BASE_URL": "http://gw", "CUSTOM_API_KEY": "k"}
        e2e_spec = runner.parse_model_specs(e2e_cfg, "gemini-4-neon")[0]
        e2e_evals: list[str] = []

        def e2e_run_cmd(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            if "meta_harness.py" in cmd:
                ld = e2e_tb2 / "logs" / cmd[cmd.index("--run-name") + 1]
                ld.mkdir(parents=True)
                (ld / "evolution_summary.jsonl").write_text(json.dumps({
                    "iteration": 1, "agent": "iter1_ctx", "import_path": "agents.iter1_ctx:AgentHarness", "avg_pass_rate": 0.5,
                    "per_task": {"t": 0.5}}) + "\n")
                raise RuntimeError("Command timed out after 1s: meta_harness.py")
            if "scripts/run_eval.sh" in cmd:
                e2e_evals.append(cmd[2])
                jd = Path(cmd[cmd.index("--jobs-dir") + 1]) / cmd[cmd.index("--job-name") + 1]
                for tn in ("ha", "hb", "hc"):
                    for a_ in range(2):
                        (jd / f"{tn}__{a_}").mkdir(parents=True)
                        (jd / f"{tn}__{a_}" / "result.json").write_text(json.dumps({"task_name": f"terminal-bench/{tn}", "verifier_result": {"rewards": {"reward": 1.0}}}))
            return (0, "") if capture_output else 0

        def e2e_partial(framework, run_dir, run_name, out_dir, proposer_model, solver_model, err, extra_args=None):
            raise runner.PartialRunError(str(err), snapshot_path=None, timed_out="timed out" in str(err).lower())

        saved = (runner.run_cmd, runner._try_collect_partial, runner._patch_meta_harness_tb2, runner._resolve_tb21_views,
                 runner.mh_archive_other_runs, runner.shutil.which)
        runner.run_cmd, runner._try_collect_partial = e2e_run_cmd, e2e_partial
        runner._patch_meta_harness_tb2, runner._resolve_tb21_views = (lambda tb2: None), (lambda cfg, wr: e2e_views)
        runner.mh_archive_other_runs, runner.shutil.which = (lambda *a, **k: []), (lambda *a, **k: "/usr/bin/x")
        try:
            try:
                runner.run_meta_harness(e2e_cfg, 1, e2e_spec, tmp / "e2e_snap")
                raise AssertionError("expected PartialRunError")
            except runner.PartialRunError as pe:
                assert pe.timed_out, pe
        finally:
            (runner.run_cmd, runner._try_collect_partial, runner._patch_meta_harness_tb2, runner._resolve_tb21_views,
             runner.mh_archive_other_runs, runner.shutil.which) = saved
        assert e2e_evals == ["agents.baseline_kira:AgentHarness", "agents.iter1_ctx:AgentHarness"], e2e_evals
        e2e_sum = json.loads(next((e2e_wr / "mh_heldout").glob("*/heldout_summary.json")).read_text())
        assert sorted(e2e_sum) == ["baseline_kira", "iter1_ctx"] and e2e_sum["iter1_ctx"]["avg_pass_rate"] == 1.0, e2e_sum
        assert e2e_sum["iter1_ctx"]["n_missing"] == 0 and e2e_sum["iter1_ctx"]["round"] == 1
        assert e2e_sum["iter1_ctx"]["heldout_error"] is None
        # S1: same run name again, search fails before writing anything: the previous run's candidate is not evaluated
        e2e_evals.clear()
        e2e_fail_early = {"on": True}
        real_e2e_run_cmd = e2e_run_cmd

        def e2e_run_cmd_early(cmd, **kw):
            if "meta_harness.py" in cmd and e2e_fail_early["on"]:
                raise RuntimeError("Command failed (rc=1): meta_harness.py")
            if "scripts/run_eval.sh" in cmd:  # R3c: this held-out job writes no trial result at all
                e2e_evals.append(cmd[2])
                return 0
            return real_e2e_run_cmd(cmd, **kw)
        saved = (runner.run_cmd, runner._try_collect_partial, runner._patch_meta_harness_tb2, runner._resolve_tb21_views,
                 runner.mh_archive_other_runs, runner.shutil.which)
        runner.run_cmd, runner._try_collect_partial = e2e_run_cmd_early, e2e_partial
        runner._patch_meta_harness_tb2, runner._resolve_tb21_views = (lambda tb2: None), (lambda cfg, wr: e2e_views)
        runner.mh_archive_other_runs, runner.shutil.which = (lambda *a, **k: []), (lambda *a, **k: "/usr/bin/x")
        try:
            try:
                runner.run_meta_harness(e2e_cfg, 1, e2e_spec, tmp / "e2e_snap2")
                raise AssertionError("expected PartialRunError")
            except runner.PartialRunError:
                pass
        finally:
            (runner.run_cmd, runner._try_collect_partial, runner._patch_meta_harness_tb2, runner._resolve_tb21_views,
             runner.mh_archive_other_runs, runner.shutil.which) = saved
        assert e2e_evals == ["agents.baseline_kira:AgentHarness"], e2e_evals
        assert list((e2e_wr / "mh_archive").glob("*.prev1/logs/*/evolution_summary.jsonl")), "previous logs not archived"
        e2e_sum2_fp = next((e2e_wr / "mh_heldout").glob("*/heldout_summary.json"))
        e2e_sum2 = json.loads(e2e_sum2_fp.read_text())
        assert e2e_sum2["baseline_kira"]["avg_pass_rate"] is None and e2e_sum2["baseline_kira"]["heldout_error"] == "no trial results", e2e_sum2
        (e2e_tb2 / "agents").mkdir(exist_ok=True)
        (e2e_tb2 / "agents" / "baseline_kira.py").write_text("class AgentHarness:\n    pass\n")
        e2e_rows = snapshot_collector.collect_meta_harness(e2e_tb2, run_name=e2e_sum2_fp.parent.name, heldout_summary=e2e_sum2_fp)
        assert e2e_rows[0]["score_test"] is None and e2e_rows[0]["heldout_error"] == "no trial results", e2e_rows[0]
        # helper contract (also used by AHE): held-out runs after a failed search, the search error is the one re-raised
        order: list[str] = []
        def _s() -> None:
            order.append("search")
            raise RuntimeError("search boom")
        def _h() -> None:
            order.append("heldout")
        try:
            runner.run_search_then_heldout(_s, _h, "t")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert str(exc) == "search boom" and order == ["search", "heldout"], (exc, order)
        # Collector: one row per iteration (highest-val candidate) with every candidate's held-out score attached
        mh_c = tmp / "mh_cands"
        (mh_c / "agents").mkdir(parents=True)
        for fn in ("baseline_kira", "iter1_ctx", "iter1_worse"):
            (mh_c / "agents" / f"{fn}.py").write_text("class AgentHarness:\n    pass\n")
        (mh_c / "logs" / "rc").mkdir(parents=True)
        (mh_c / "logs" / "rc" / "evolution_summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
            {"iteration": 1, "agent": "iter1_ctx", "import_path": "agents.iter1_ctx:AgentHarness", "avg_pass_rate": 0.5, "per_task": {"t": 0.5}},
            {"iteration": 1, "agent": "iter1_worse", "import_path": "agents.iter1_worse:AgentHarness", "avg_pass_rate": 0.1, "per_task": {"t": 0.1}},
        ]))
        mh_c_ho = tmp / "mh_cands_ho.json"
        mh_c_ho.write_text(json.dumps({"baseline_kira": {"avg_pass_rate": 0.3, "round": 0},
                                       "iter1_ctx": {"avg_pass_rate": 0.2, "round": 1}, "iter1_worse": {"avg_pass_rate": 0.4, "round": 1}}))
        mh_c_r = snapshot_collector.collect_meta_harness(mh_c, run_name="rc", heldout_summary=mh_c_ho)
        # R3b: n_missing / heldout_error of the row's label are copied from the held-out summary
        mh_c_ho2 = tmp / "mh_cands_ho2.json"
        mh_c_ho2.write_text(json.dumps({"baseline_kira": {"avg_pass_rate": 0.3, "n_missing": 4, "heldout_error": "RuntimeError: Command timed out"},
                                        "iter1_ctx": {"avg_pass_rate": 0.2, "n_missing": 0, "heldout_error": None}}))
        mh_c_r2 = snapshot_collector.collect_meta_harness(mh_c, run_name="rc", heldout_summary=mh_c_ho2)
        assert [(r["heldout_n_missing"], r["heldout_error"]) for r in mh_c_r2] == [(4, "RuntimeError: Command timed out"), (0, None)], mh_c_r2
        assert mh_c_r[1]["label"] == "iter1_ctx" and mh_c_r[1]["score_test"] == 0.2
        assert mh_c_r[1]["heldout_candidates"] == [
            {"label": "iter1_ctx", "score_val": 0.5, "score_test": 0.2}, {"label": "iter1_worse", "score_val": 0.1, "score_test": 0.4}]

        # 2. pluginrsi REAL upstream layout: run/ + harness.yaml ref + beam/slots + state.json + heldout_report.json + iteration_usage.json (KC-4)
        pr_exp = tmp / "pr_exp"
        pr_run = pr_exp / "run"
        for cid, refs in [
            ("c000000", []),
            ("c000001", ["tool/calc_tool/v0001"]),
            ("c000002", ["tool/calc_tool/v0001"]),
            ("c000003", ["tool/calc_tool/v0001", "skill/qa_skill/v0001"]),
        ]:
            (pr_run / "candidates" / cid / "harness").mkdir(parents=True)
            h_yaml = "schema_version: 1\nplugins:\n" + "".join(f"  p{i}:\n    ref: {r}\n" for i, r in enumerate(refs))
            if cid == "c000003":
                # plugin versions named only in comments and in candidate.yaml prose are not part of the harness
                h_yaml = h_yaml.replace("plugins:\n", "plugins:\n  # not stacked: tool/a/v0001 (ref: tool/a/v0001 lost two tasks)\n")
                (pr_run / "candidates" / cid / "candidate.yaml").write_text(json.dumps({
                    "id": cid, "hypothesis": "Kept tool/calc_tool/v0001 over tool/a/v0001.", "new_plugin_refs": []}))
            (pr_run / "candidates" / cid / "harness" / "harness.yaml").write_text(h_yaml)
            (pr_run / "candidates" / cid / "harness" / "workflow.py").write_text("class Workflow:\n    pass\n")
        (pr_run / "plugin_library" / "tool" / "calc_tool" / "v0001").mkdir(parents=True)
        (pr_run / "plugin_library" / "tool" / "calc_tool" / "v0001" / "tool.py").write_text("def run(x):\n    return x\n")
        # Short-named decoy plugin 'a' that must NOT be falsely substring-matched in harness.yaml!
        (pr_run / "plugin_library" / "tool" / "a" / "v0001").mkdir(parents=True)
        (pr_run / "plugin_library" / "tool" / "a" / "v0001" / "tool.py").write_text("def decoy():\n    return 0\n")
        (pr_run / "plugin_library" / "skill" / "qa_skill" / "v0001").mkdir(parents=True)
        (pr_run / "plugin_library" / "skill" / "qa_skill" / "v0001" / "SKILL.md").write_text("# QA Skill\nCheck facts.\n")
        # Upstream run state mid-search (no heldout_report.json yet): parallel_heldout evals under 'final:heldout:<cid>'
        (pr_run / "state.json").write_text(json.dumps({
            "archive": {"c000000": {"mean_score": 0.45}, "c000002": {"mean_score": 0.40}, "c000003": {"mean_score": 0.72}},
            "beam": ["c000003"],
            "evaluation_keys": {"seed:selection": "e000001", "final:heldout:c000000": "e000002",
                                "full:c000002": "e000003", "final:heldout:c000002": "e000004",
                                "full:c000003": "e000005", "final:heldout:c000003": "e000006"},
        }))
        for eid, cid, purpose, ms, n_valid in [("e000002", "c000000", "heldout", 0.40, 90), ("e000004", "c000002", "heldout", 0.30, 88),
                                               ("e000006", "c000003", "heldout", None, 80), ("e000005", "c000003", "selection", 0.72, 57)]:
            (pr_run / "evaluations" / eid).mkdir(parents=True)
            (pr_run / "evaluations" / eid / "evaluation.json").write_text(json.dumps({
                "id": eid, "candidate_id": cid, "purpose": purpose, "status": "completed" if ms is not None else "infra_error",
                "task_ids": [f"t{i}" for i in range(90 if purpose == "heldout" else 57)], "scores": [],
                "mean_score": ms, "valid_task_count": n_valid}))
        (pr_run / "iteration_usage.json").write_text(json.dumps({
            "initialization": {"solver": {"total_tokens": 2000, "rollouts": 57}, "evolver": {"total_tokens": 0, "rollouts": 0}},
            "heldout": {"solver": {"total_tokens": 99999, "rollouts": 270}, "evolver": {"total_tokens": 0, "rollouts": 0}},
            "iterations": [
                {"iteration": 1, "solver": {"total_tokens": 7000, "rollouts": 217}, "evolver": {"total_tokens": 2500, "rollouts": 9}},
                {"iteration": 2, "solver": {"total_tokens": 6000, "rollouts": 217}, "evolver": {"total_tokens": 1500, "rollouts": 9}},
                {"iteration": 3, "solver": {"total_tokens": 5000, "rollouts": 160}, "evolver": {"total_tokens": 500, "rollouts": 9}},
            ],
        }))
        (pr_run / "candidates" / "c000004" / "harness").mkdir(parents=True)
        (pr_run / "candidates" / "c000004" / "harness" / "harness.yaml").write_text("schema_version: 1\nplugins: {}\n")
        for it_n, slot, beam in [
            (1, {"id": "c000002", "parent": "c000000", "status": "evaluated", "evaluation_id": "e000003x", "mean_score": 0.40}, ["c000000"]),
            (2, {"id": "c000003", "parent": "c000000", "status": "evaluated", "evaluation_id": "e000005", "mean_score": 0.72}, ["c000003"]),
            (3, {"id": "c000004", "parent": "c000003", "status": "rejected", "reason": "validation"}, ["c000003"]),
        ]:
            (pr_run / "iterations" / f"iter_{it_n:04d}").mkdir(parents=True)
            (pr_run / "iterations" / f"iter_{it_n:04d}" / "plugin_mutation.json").write_text(json.dumps({
                "iteration": it_n, "phase": "plugin_mutation", "completed": True, "parent": beam[0], "slots": [
                    {"id": "c000001", "status": "evaluated", "mean_score": 0.9}], "beam": beam}))
            (pr_run / "iterations" / f"iter_{it_n:04d}" / "harness_recomposition.json").write_text(json.dumps({
                "iteration": it_n, "phase": "harness_recomposition", "completed": True, "parent": "c000000",
                "slots": [slot], "beam": beam,
            }))
        pr_r = snapshot_collector.collect_pluginrsi(pr_exp)
        # D2: each round = that iteration's recomposition candidate (even when worse than the incumbent), its own held-out
        assert [r["round"] for r in pr_r] == [0, 1, 2, 3] and [r["label"] for r in pr_r] == ["c000000 (seed)", "c000002", "c000003", "c000004 (rejected)"], pr_r
        assert [r["score_test"] for r in pr_r] == [0.40, 0.30, None, None], [r["score_test"] for r in pr_r]
        assert [r["score_val"] for r in pr_r] == [0.45, 0.40, 0.72, None]
        assert pr_r[1]["incumbent"] == "c000000" and pr_r[2]["incumbent"] == "c000003"
        # candidate_status = the slot status; accepted = the candidate is the incumbent after the round
        assert [(r["candidate_status"], r["accepted"]) for r in pr_r] == [
            ("seed", True), ("evaluated", False), ("evaluated", True), ("rejected", False)], [(r["candidate_status"], r["accepted"]) for r in pr_r]
        # c000004 was rejected before evaluation: its on-disk tree is not a harness of the run (size / LOC / diff None)
        assert all(pr_r[3][k] is None for k in snapshot_collector.SIZE_DIFF_KEYS) and pr_r[2]["loc_total"] is not None, pr_r[3]
        assert pr_r[2]["heldout_status"] == "infra_error" and pr_r[2]["heldout_valid_rows"] == 80 and pr_r[1]["heldout_rows"] == 90
        assert pr_r[2]["tools"] == 1 and pr_r[2]["skills"] == 1, f"decoy plugin falsely matched or missing: {pr_r[2]}"
        # R3b: rows excluded from PluginRSI's held-out mean, and a held-out status other than completed
        assert [(r["heldout_n_missing"], r["heldout_error"]) for r in pr_r] == [
            (0, None), (2, None), (10, "heldout status infra_error"), (None, None)], [(r["heldout_n_missing"], r["heldout_error"]) for r in pr_r]
        assert pr_r[1]["tokens"] == 9500 and pr_r[0]["tokens"] == 2000
        # D3: initialization + iterations <= r of iteration_usage.json (held-out bucket excluded); no USD logged
        assert [(r["cum_search_trials"], r["cum_search_tokens"], r["cum_search_cost_usd"]) for r in pr_r] == [
            (57, 2000, None), (274, 11500, None), (491, 19000, None), (651, 24500, None)], [r.get("cum_search_trials") for r in pr_r]
        assert pr_r[3]["cum_search_missing"] == ["cost_not_logged"]
        # heldout_report.json (finished search) is only a fallback for candidates without a state.json key
        (pr_run / "heldout_report.json").write_text(json.dumps({"results": {"c000004": {"mean_score": 0.11, "valid": True}}}))
        assert snapshot_collector.collect_pluginrsi(pr_exp)[3]["score_test"] == 0.11
        # Partial run: iter_0004 has only plugin_mutation.json (beam = incumbent c000001) -> must NOT show the incumbent as round 4
        (pr_run / "iterations" / "iter_0004").mkdir()
        (pr_run / "iterations" / "iter_0004" / "plugin_mutation.json").write_text(json.dumps({
            "iteration": 4, "phase": "plugin_mutation", "completed": False, "parent": "c000001", "slots": [], "beam": ["c000001"]}))
        (pr_run / "heldout_report.json").write_text(json.dumps({"results": {"c000004": {"mean_score": 0.11, "valid": True},
                                                                              "c000001": {"mean_score": 0.5, "valid": True}}}))
        pr_part = snapshot_collector.collect_pluginrsi(pr_exp)
        assert [r["round"] for r in pr_part] == [0, 1, 2, 3, 4], pr_part
        assert pr_part[4]["label"] is None and pr_part[4]["score_test"] is None and pr_part[4]["score_val"] is None, pr_part[4]
        assert pr_part[4]["candidate_status"] == "no_recomposition_candidate", pr_part[4]
        assert pr_part[4]["accepted"] is False, pr_part[4]
        # F4: that row has no harness: size / LOC / diff None (not copied from round 3); *_end values skip it (and round 3,
        # whose candidate was rejected before evaluation, so the end is round 2)
        assert all(pr_part[4][k] is None for k in snapshot_collector.SIZE_DIFF_KEYS), pr_part[4]
        pr_part_sum = snapshot_collector.summarize_rounds("pluginrsi", "pr_part", pr_part)["summary"]
        assert pr_part_sum["loc_end"] == pr_part[2]["loc_total"] and pr_part_sum["n_rounds"] == 4, pr_part_sum
        assert pr_part[3]["score_test"] == 0.11
        payloads.append(snapshot_collector.summarize_rounds("pluginrsi", "gemini-4-neon_1r", pr_r))

        # 2b. Gemini 4 smoke (2 train tasks, 1 round). hydrogen: recomposition candidate c000009 used up max_calls=40
        # (BudgetExceeded -> proposal_failed -> rejected, never evaluated); its unfinished tree on disk is 188 LOC, the
        # incumbent c000000 199 LOC. neon: 8/8 local proposals invalid -> no recomposition phase at all.
        def _gm_run(root: Path, init_tok: int, it_tok: int, it_rollouts: int, recomp: bool) -> list[dict]:
            run = root / "run"
            for cid, n_loc in (("c000000", 199), ("c000009", 188) if recomp else ("c000000", 199)):
                hd = run / "candidates" / cid / "harness"
                hd.mkdir(parents=True, exist_ok=True)
                (hd / "harness.yaml").write_text("schema_version: 1\nplugins: {}\n")
                (hd / "workflow.py").write_text("x = 1\n" * (n_loc - 2))
            (run / "state.json").write_text(json.dumps({
                "archive": {"c000000": {"mean_score": 1.0}}, "beam": ["c000000"],
                "stop_reason": "iterations_completed" if recomp else "all_local_proposals_invalid",
                "evaluation_keys": {"seed:selection": "e000001", "final:heldout:c000000": "e000002"}}))
            (run / "evaluations" / "e000002").mkdir(parents=True)
            (run / "evaluations" / "e000002" / "evaluation.json").write_text(json.dumps({
                "id": "e000002", "candidate_id": "c000000", "purpose": "heldout", "status": "completed",
                "task_ids": ["adaptive-rejection-sampler"], "scores": [], "mean_score": 1.0, "valid_task_count": 1}))
            (run / "iteration_usage.json").write_text(json.dumps({
                "initialization": {"solver": {"total_tokens": init_tok, "rollouts": 2}, "evolver": {"total_tokens": 0, "rollouts": 0}},
                "iterations": [{"iteration": 1, "solver": {"total_tokens": 0, "rollouts": it_rollouts},
                                "evolver": {"total_tokens": it_tok, "rollouts": 0}}]}))
            it_dir = run / "iterations" / "iter_0001"
            it_dir.mkdir(parents=True)
            scores = {"c000001": 0.5, "c000002": 1.0, "c000003": 1.0, "c000005": 1.0, "c000006": 1.0} if recomp else {}
            (it_dir / "plugin_mutation.json").write_text(json.dumps({
                "iteration": 1, "phase": "plugin_mutation", "completed": recomp, "parent": "c000000", "published_plugins": [],
                "slots": [{"id": f"c00000{i}", "status": "evaluated" if f"c00000{i}" in scores else "rejected",
                           **({"evaluation_id": f"e1{i:05d}", "mean_score": scores[f"c00000{i}"]} if f"c00000{i}" in scores
                              else {"reason": "proposal_failed"})} for i in range(1, 9)],
                **({"beam": ["c000000"]} if recomp else {})}))
            if recomp:
                (it_dir / "harness_recomposition.json").write_text(json.dumps({
                    "iteration": 1, "phase": "harness_recomposition", "completed": True, "parent": "c000000",
                    "slots": [{"id": "c000009", "parent": "c000000", "status": "rejected", "reason": "proposal_failed",
                               "detail": "proposer exited with status 1; see proposer.log", "proposal_attempts": 1}],
                    "beam": ["c000000"]}))
            return snapshot_collector.collect_pluginrsi(root)
        gm_h = _gm_run(tmp / "gm_hydrogen", 303861, 18536704, 12, True)
        gm_n = _gm_run(tmp / "gm_neon", 265130, 416178, 0, False)
        gm_payloads = [snapshot_collector.summarize_rounds("pluginrsi", "gemini-4-hydrogen_tb21_m2_1r", gm_h),
                       snapshot_collector.summarize_rounds("pluginrsi", "gemini-4-neon_tb21_m2_1r", gm_n)]
        assert gm_h[0]["loc_total"] == 199 and gm_h[0]["label"] == "c000000 (seed)", gm_h[0]
        assert gm_h[1]["label"] == "c000009 (rejected)" and gm_h[1]["candidate_reason"] == "proposal_failed", gm_h[1]
        assert (gm_h[1]["candidate_status"], gm_h[1]["accepted"], gm_h[1]["incumbent"]) == ("rejected", False, "c000000")
        # not 188 / -11: the rejected candidate's unfinished tree is not reported as round 1's harness
        assert all(gm_h[1][k] is None for k in snapshot_collector.SIZE_DIFF_KEYS), gm_h[1]
        assert (gm_n[1]["candidate_status"], gm_n[1]["accepted"]) == ("no_recomposition_candidate", False), gm_n[1]
        assert all(gm_n[1][k] is None for k in snapshot_collector.SIZE_DIFF_KEYS), gm_n[1]
        gm_s = gm_payloads[0]["summary"]
        assert (gm_s["loc_start"], gm_s["loc_end"], gm_s["total_removed"], gm_s["net_shrink_steps"]) == (199, 199, 0, 0), gm_s
        # Gemini 4 rerun on 5545d9c: *_end LOC values fall back to round 0, but the search work is round 1's
        # (summary said cum_search_tokens_end 303861 / trials 2 while rounds.csv round 1 said 18840565 / 14)
        assert (gm_s["cum_search_trials_end"], gm_s["cum_search_tokens_end"], gm_s["cum_search_cost_usd_end"]) == (
            14, 18840565, None), gm_s
        gm_csv, gm_n_rows = render_photo_report.build_rounds_csv(gm_payloads)
        gm_lines = gm_csv.splitlines()
        assert gm_lines[0].endswith(",cum_search_trials,cum_search_tokens,cum_search_cost_usd,candidate_status,accepted"), gm_lines[0]
        assert gm_n_rows == 4 and gm_lines[1:] == [
            "pluginrsi,gemini-4-hydrogen_tb21_m2_1r,0,199,199,0,0,0,0,0,0,30,2,0,0,0,303861,,,1.0,1.0,2,303861,,seed,True",
            "pluginrsi,gemini-4-hydrogen_tb21_m2_1r,1,,,,,,,,,,,,,,18536704,,,,,14,18840565,,rejected,False",
            "pluginrsi,gemini-4-neon_tb21_m2_1r,0,199,199,0,0,0,0,0,0,30,2,0,0,0,265130,,,1.0,1.0,2,265130,,seed,True",
            "pluginrsi,gemini-4-neon_tb21_m2_1r,1,,,,,,,,,,,,,,416178,,,,,2,681308,,no_recomposition_candidate,False",
        ], gm_lines
        gm_sc = render_photo_report.render_scorecard_txt(gm_payloads)
        assert "199->199" in gm_sc and "188" not in gm_sc and "-11" not in gm_sc, gm_sc
        assert any(ln.startswith("  1    N/A   N/A   N/A   N/A    N/A") for ln in gm_sc.splitlines()), gm_sc
        gm_html = render_photo_report.render_photo_html(gm_payloads, gm_sc, gm_csv, gm_n_rows)
        assert f'<pre class="csv">{html.escape(gm_csv)}</pre>' in gm_html and ",rejected,False" in gm_html
        payloads.extend(gm_payloads)

        # 3. modularrsi REAL upstream layout: gen_used path + nested summary tokens + <modules_root>/active_bundle.json + archive status (KC-2, KC-5, MR-6)
        mr_dir = tmp / "mr_live"
        for g in (0, 1, 2):
            (mr_dir / f"gen_{g}" / "modules" / "tools").mkdir(parents=True)
            (mr_dir / f"gen_{g}" / "modules" / "agent_loop").mkdir(parents=True)
            (mr_dir / f"gen_{g}" / "modules" / "tools" / "baseline.py").write_text("def run(x):\n    return x\n")
            (mr_dir / f"gen_{g}" / "modules" / "agent_loop" / "baseline.py").write_text("def loop():\n    return 1\n")
        # gen_1 has explicit <modules_root>/active_bundle.json choosing custom_tool (5 LOC) + agent_loop/baseline (2 LOC) = 7 LOC
        (mr_dir / "gen_1" / "modules" / "tools" / "custom_tool.py").write_text("def run(x):\n    a = 1\n    b = 2\n    c = a + b\n    return x + c\n")
        (mr_dir / "gen_1" / "modules" / "active_bundle.json").write_text(json.dumps({
            "tools": {"name": "custom_tool"}, "agent_loop": {"name": "baseline"},
        }))
        # gen_2 adds an excluded variant `bad_excl.py` (status=excluded in archive.json) -> must NOT be chosen in active_bundle_loc or status_active_loc
        (mr_dir / "gen_2" / "modules" / "tools" / "custom_tool.py").write_text("def run(x):\n    a = 1\n    b = 2\n    c = a + b\n    return x + c\n")
        (mr_dir / "gen_2" / "modules" / "tools" / "bad_excl.py").write_text("def broken():\n    return -1\n    # line3\n    # line4\n")
        (mr_dir / "archive.json").write_text(json.dumps([
            {"name": "baseline", "type": "tools", "born_gen": "gen_0", "status": "active"},
            {"name": "baseline", "type": "agent_loop", "born_gen": "gen_0", "status": "active"},
            {"name": "custom_tool", "type": "tools", "born_gen": "gen_1", "status": "active"},
            {"name": "bad_excl", "type": "tools", "born_gen": "gen_2", "status": "excluded"},
        ]))
        (mr_dir / "progress.json").write_text(json.dumps([
            {"task_idx": 0, "task_name": "t1", "gen_used": str(mr_dir / "gen_0"), "reward": 0.25, "summary": {"n_input_tokens": 2000, "n_output_tokens": 500}},
            {"task_idx": 1, "task_name": "t2", "gen_used": str(mr_dir / "gen_1"), "reward": 0.50, "summary": {"n_input_tokens": 3000, "n_output_tokens": 600}},
            {"task_idx": 2, "task_name": "t3", "gen_used": str(mr_dir / "gen_2"), "reward": 0.75, "summary": {"n_input_tokens": 4000, "n_output_tokens": 700}},
        ]))
        mr_r = snapshot_collector.collect_modularrsi(mr_dir)
        assert len(mr_r) == 3
        assert [r["score_train"] for r in mr_r] == [0.25, 0.5, 0.75], f"gen_used scores misbucketed: {mr_r}"
        assert [r["tokens"] for r in mr_r] == [2500, 3600, 4700], f"nested summary tokens missing: {mr_r}"
        assert mr_r[1]["active_bundle_source"] == "active_bundle.json" and mr_r[1]["active_bundle_loc"] == 7
        assert mr_r[2]["active_bundle_loc"] == 7 and mr_r[2]["status_active_loc"] == 9 and mr_r[2]["loc_total"] == 13
        assert mr_r[2]["unimported_py_loc"] == 0, f"slot modules falsely flagged as unimported: {mr_r[2]}"
        payloads.append(snapshot_collector.summarize_rounds("modularrsi", "gemini-4-neon_tools_2r", mr_r))

        # 3a. D2 ModularRSI: reflection -> gen timeline, archive snapshots, merged per-round libraries, reuse, held-out
        mr_seed_src = runner.KIT_DIR / "offline_bundle" / "repos" / "modularrsi" / "src" / "harbor" / "agents" / "terminus_2_modular" / "modules"
        mr_ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".*")

        def mr_seed_archive(mods: Path) -> list[dict]:
            # stands in for archive.seed_from_library(build_default_library(gen_0)) (needs the harbor venv)
            out = []
            for f in sorted(mods.glob("*/*.py")):
                if f.stem == "__init__":
                    continue
                st = "excluded" if f.stem in ("editor_file_tools", "passthrough") else "active"
                out.append({"name": f.stem, "type": f.parent.name, "niche": {}, "parent_ids": [], "addresses": "baseline",
                            "change_type": "baseline", "born_gen": "gen_0", "status": st})
            return out

        def mr_refl(triggered=True, promoted=None, cand=None, promos=(), during=0, discard=None):
            # dataclasses.asdict(ReflectionOutcome) as written by online_evo._save_progress (self_evo/state.py:29-56)
            return {"triggered": triggered, "promoted_gen": promoted, "discard_reason": discard, "editor_n_edits": 0,
                    "editor_committed": bool(promoted), "parent_mean_reward": 0.4, "sanity_passed": None, "sanity_break_reason": None,
                    "sanity_per_task": [], "sanity_bundles": {}, "review_passed": bool(promoted), "review_verdict": None,
                    "review_reason": None, "solver_groups_during_reflection": during, "review_reject_class": "none",
                    "review_repair_brief": "", "candidate_gen_n": cand, "intent": "", "variant_meta_text": "",
                    "editor_trajectory_path": None, "files_changed": [], "sanity_activation": None, "gates_passed": bool(promoted),
                    "promotions": [{"gen": g, "proposal_id": f"p{i}", "lane": "AB"[i % 2], "intent": "", "variant_meta_text": "",
                                    "files_changed": [], "gates": {}} for i, g in enumerate(promos)]}

        def mr_slot(root: Path, gens_add: list[dict[str, str]], events: list[tuple[int, dict]], n_rec: int,
                    archives: list[list[dict]], watch: Path | None) -> None:
            # gen_0 = upstream package modules; gen_k = gen_{k-1} + gens_add[k-1] (staging.py: copy then promote)
            shutil.copytree(mr_seed_src, root / "gen_0" / "modules", ignore=mr_ign)
            for k, add in enumerate(gens_add, 1):
                shutil.copytree(root / f"gen_{k - 1}" / "modules", root / f"gen_{k}" / "modules")
                for rel, txt in add.items():
                    (root / f"gen_{k}" / "modules" / rel).write_text(txt)
            recs = [{"task_idx": i, "task_name": f"t{i}", "gen_used": str(root / "gen_0"), "reward": 0.0, "error": None,
                     "roll": 0, "bundle_id": None, "k_group_invalid_reason": None, "trial_dir": None,
                     "summary": {"task_name": f"t{i}", "trial_name": f"t{i}__x", "reward": 0.0, "exception_type": None,
                                 "exception_message": None, "n_episodes": 3, "n_input_tokens": 1000, "n_output_tokens": 100},
                     "reflection": None} for i in range(n_rec)]
            (root / "archive.json").write_text(json.dumps(mr_seed_archive(root / "gen_0" / "modules")))
            for (anchor, ev), arch in zip(events, archives):
                recs[anchor]["reflection"] = ev
                n_end = anchor + 1 + ev["solver_groups_during_reflection"]
                (root / "archive.json").write_text(json.dumps(arch, indent=1))
                (root / "progress.json").write_text(json.dumps(recs[:n_end], indent=2))
                if watch is not None:
                    modularrsi_rounds.snapshot_new_reflections(root, watch)
            (root / "progress.json").write_text(json.dumps(recs, indent=2))

        def mr_entry(t, n, born, st="active"):
            return {"name": n, "type": t, "niche": {}, "parent_ids": [], "addresses": "", "change_type": "add", "born_gen": born, "status": st}

        mr_work = tmp / "mr_d2"
        seed_arch = mr_seed_archive(mr_seed_src)
        A1 = seed_arch + [mr_entry("tools", "new_tool", "gen_1"), mr_entry("tool_helper", "h1", "gen_2")]
        A2 = seed_arch + [mr_entry("tools", "new_tool", "gen_1", "superseded"), mr_entry("tool_helper", "h1", "gen_2")]
        A4 = A2 + [mr_entry("tools", "new_tool2", "gen_3")]
        T, TW = mr_work / "out" / "m_tools_tb21_m57_4r", mr_work / "watch" / "m_tools_tb21_m57_4r"
        mr_slot(T, [{"tools/new_tool.py": "X = 1\n"}, {"tool_helper/h1.py": "H = 1\n"}, {"tools/new_tool2.py": "Y = 2\n"}], [
            (9, mr_refl(promoted=str(T / "gen_2"), cand=1, promos=[str(T / "gen_1"), str(T / "gen_2")], during=2)),
            (19, mr_refl(cand=3, discard="review rejected")),
            (29, mr_refl(triggered=False)),  # all pending trials passed (online_evo.py:2119-2127)
            (39, mr_refl(promoted=str(T / "gen_3"), cand=3, promos=[str(T / "gen_3")], during=1)),
        ], 45, [A1, A2, A2, A4], TW)
        O, OW = mr_work / "out" / "m_observation_tb21_m57_4r", mr_work / "watch" / "m_observation_tb21_m57_4r"
        B2 = seed_arch + [mr_entry("observation", "obs2", "gen_1")]
        mr_slot(O, [{"observation/obs2.py": "Z = 3\n"}], [
            (9, mr_refl(cand=1, discard="sanity")),
            (19, mr_refl(promoted=str(O / "gen_1"), cand=1, promos=[str(O / "gen_1")])),
        ], 25, [seed_arch, B2], OW)

        # Sidecar process as started by run_modularrsi; stopped by its PID (SIGTERM -> last pass)
        w_out = mr_work / "watch_proc"
        w_proc = subprocess.Popen([sys.executable, str(BIN / "modularrsi_rounds.py"), "watch", "--archive", str(T),
                                   "--out", str(w_out), "--poll", "0.2"], start_new_session=True)
        time.sleep(1.0)
        runner._stop_pid(w_proc)
        assert w_proc.returncode == 0 and sorted(p.name for p in (w_out / "reflections").iterdir()) == ["r001", "r002", "r003", "r004"]
        tl = modularrsi_rounds.slot_timeline(T)
        assert [(r["r"], r["reflection_seq"], r["current_gen"]) for r in tl] == [(1, 1, "gen_2"), (2, 2, "gen_2"), (3, 4, "gen_3")], tl
        assert tl[0]["n_end"] == 12 and tl[2]["current_gen_promoted_at_seq"] == 4
        assert [r["current_gen"] for r in modularrsi_rounds.slot_timeline(T, count_untriggered=True)] == ["gen_2", "gen_2", "gen_2", "gen_3"]
        snap_meta = [json.loads((TW / "reflections" / f"r{i:03d}" / "SNAPSHOT.json").read_text()) for i in (1, 2, 3, 4)]
        assert [m["exact"] for m in snap_meta] == [True] * 4 and [m["promoted_gen"] for m in snap_meta] == ["gen_2", None, None, "gen_3"]
        # Watcher that missed reflections: the late copies are marked exact=False
        late_w = mr_work / "watch_late"
        modularrsi_rounds.snapshot_new_reflections(T, late_w)
        assert [json.loads((late_w / "reflections" / f"r{i:03d}" / "SNAPSHOT.json").read_text())["exact"] for i in (1, 2, 3, 4)] == [False, False, False, True]

        # Reflection k+1 wrote archive.json before progress.json gained record k+1: newest record, yet NOT exact
        race_root, race_w = mr_work / "race_root", mr_work / "race_watch"
        race_root.mkdir()
        race_prog = [{"task_idx": 0, "reflection": {"triggered": True, "promoted_gen": None, "candidate_gen_n": None}}]
        (race_root / "progress.json").write_text(json.dumps(race_prog))
        (race_root / "archive.json").write_text("[]")
        os.utime(race_root / "progress.json", ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
        os.utime(race_root / "archive.json", ns=(2_000_000_000_000_000_001, 2_000_000_000_000_000_001))  # newer than progress
        modularrsi_rounds.snapshot_new_reflections(race_root, race_w)
        assert json.loads((race_w / "reflections" / "r001" / "SNAPSHOT.json").read_text())["exact"] is False
        race_w2 = mr_work / "race_watch2"
        os.utime(race_root / "archive.json", ns=(1_999_999_999_000_000_000, 1_999_999_999_000_000_000))  # written before the record
        modularrsi_rounds.snapshot_new_reflections(race_root, race_w2)
        assert json.loads((race_w2 / "reflections" / "r001" / "SNAPSHOT.json").read_text())["exact"] is True

        slot_roots = {"tools": T, "observation": O}
        mr_rounds = modularrsi_rounds.build_rounds(slot_roots, {"tools": TW, "observation": OW}, mr_work / "libs_a", 4, mr_seed_archive)
        assert [m["label"] for m in mr_rounds] == ["r000", "r001", "r002", "r003", "r004"]
        assert [(m["slots"]["tools"]["gen"], m["slots"]["observation"]["gen"]) for m in mr_rounds] == [
            ("gen_0", "gen_0"), ("gen_2", "gen_0"), ("gen_2", "gen_1"), ("gen_3", "gen_1"), ("gen_3", "gen_1")]
        assert [m["reused_from"] for m in mr_rounds] == [None, None, None, None, "r003"], [m["reused_from"] for m in mr_rounds]
        r2_lib = Path(mr_rounds[2]["lib_dir"])
        assert (r2_lib / "gen_0" / "modules" / "tools" / "new_tool.py").is_file() and (r2_lib / "gen_0" / "modules" / "tool_helper" / "h1.py").is_file()
        assert (r2_lib / "gen_0" / "modules" / "observation" / "obs2.py").is_file()
        assert not (r2_lib / "gen_0" / "modules" / "tools" / "new_tool2.py").exists()
        r2_arch = {(e["type"], e["name"]): e["status"] for e in json.loads((r2_lib / "archive.json").read_text())}
        # promotion mode: tools statuses as right after the reflection that promoted gen_2 (seq 1), observation from seq 2
        assert r2_arch[("tools", "new_tool")] == "active" and r2_arch[("observation", "obs2")] == "active"
        assert r2_arch[("tools", "editor_file_tools")] == "excluded" and ("tools", "new_tool2") not in r2_arch
        r0_lib = Path(mr_rounds[0]["lib_dir"])
        assert modularrsi_rounds.tree_sha256(r0_lib / "gen_0" / "modules") == modularrsi_rounds.tree_sha256(T / "gen_0" / "modules")
        assert json.loads((r0_lib / "archive.json").read_text()) == sorted(seed_arch, key=lambda e: (e["type"], e["name"]))
        assert json.loads((Path(mr_rounds[4]["lib_dir"]) / "MANIFEST.json").read_text())["reused_from"] == "r003"
        # 'final' point when a slot did more reflections than the round count; its round = the largest reflection count
        mr_rounds_f = modularrsi_rounds.build_rounds(slot_roots, {"tools": TW, "observation": OW}, mr_work / "libs_f", 2, mr_seed_archive)
        assert [m["label"] for m in mr_rounds_f] == ["r000", "r001", "r002", "final"] and mr_rounds_f[-1]["round"] == 3
        assert (mr_rounds_f[-1]["slots"]["tools"]["gen"], mr_rounds_f[-1]["slots"]["observation"]["gen"]) == ("gen_3", "gen_1")
        # archive status change without a promotion (rollback after the discarded reflection 2):
        # promotion mode -> library unchanged, reused; reflection mode -> a new library
        only_t = {"tools": T}
        pm = modularrsi_rounds.build_rounds(only_t, {"tools": TW}, mr_work / "libs_pm", 2, mr_seed_archive)
        rm_ = modularrsi_rounds.build_rounds(only_t, {"tools": TW}, mr_work / "libs_rm", 2, mr_seed_archive, archive_mode="reflection")
        assert pm[2]["reused_from"] == "r001" and rm_[2]["reused_from"] is None
        assert {(e["type"], e["name"]): e["status"] for e in json.loads((Path(rm_[2]["lib_dir"]) / "archive.json").read_text())}[("tools", "new_tool")] == "superseded"
        # No archive snapshot (sidecar missing) -> slot's final archive.json, labelled inexact
        nw = modularrsi_rounds.build_rounds(only_t, {"tools": None}, mr_work / "libs_nw", 1, mr_seed_archive)
        assert nw[1]["slots"]["tools"]["archive_source"] == "final_archive_json_inexact"
        # A change outside the slot's write scope (editor_file_tools._write_allowed) is a merge conflict
        V = mr_work / "out" / "m_verification_tb21_m57_4r"
        mr_slot(V, [{"tools/baseline.py": "BROKEN = 1\n"}], [(9, mr_refl(promoted=str(V / "gen_1"), cand=1, promos=[str(V / "gen_1")]))], 12, [seed_arch], None)
        try:
            modularrsi_rounds.build_rounds({"tools": T, "verification": V}, {"tools": TW, "verification": None}, mr_work / "libs_c", 1, mr_seed_archive)
            raise AssertionError("expected MergeConflict")
        except modularrsi_rounds.MergeConflict as exc:
            assert "verification" in str(exc)
        # collect_errors (runner): the conflicting round gets an 'error' manifest, the clean rounds are still built
        ce = modularrsi_rounds.build_rounds({"tools": T, "verification": V}, {"tools": TW, "verification": None}, mr_work / "libs_ce", 1, mr_seed_archive, collect_errors=True)
        assert [m["label"] for m in ce] == ["r000", "r001", "final"] and ce[0].get("error") is None and ce[0]["sha256"], ce
        assert all("verification" in m["error"] and m["sha256"] is None for m in ce[1:]), ce
        # harbor command = upstream evaluate.sh arguments with -p <held-out dir>, k=3
        hcmd = modularrsi_rounds.harbor_heldout_cmd("py", Path("/h"), "openai/m", "http://gw", 6, 3, Path("/j"), "r001_x", Path("/lib/gen_0/modules"))
        assert hcmd[hcmd.index("-p") + 1] == "/h" and hcmd[hcmd.index("-k") + 1] == "3" and "-d" not in hcmd
        assert {"composer_scope=all", "composer_name=llm_dynamic", "locked_module_type=tools", "max_turns=200", "temperature=0",
                "modules_root=/lib/gen_0/modules", "api_base=http://gw"} <= set(hcmd[i + 1] for i, a in enumerate(hcmd) if a == "--ak")
        # S3: MODULARRSI_SOLVER_TEMPERATURE auto = unset for claude-* (Claude 5 rejects any temperature), else upstream
        mt = runner.modularrsi_solver_temperature
        assert mt({}, "claude-haiku-5-5") == "unset" and mt({}, "anthropic/claude-sonnet-5-5") == "unset"
        assert mt({}, "gemini-4-hydrogen") is None and mt({"MODULARRSI_SOLVER_TEMPERATURE": "auto"}, "gpt-x") is None
        assert mt({"MODULARRSI_SOLVER_TEMPERATURE": "unset"}, "gemini-4-neon") == "unset"
        assert mt({"MODULARRSI_SOLVER_TEMPERATURE": "0.3"}, "claude-haiku-5-5") == "0.3"
        for bad in ("warm", "nan", "inf", "-inf", "1e999"):  # nan / inf parse as floats but are no temperature
            try:
                mt({"MODULARRSI_SOLVER_TEMPERATURE": bad}, "m")
                raise AssertionError(f"bad MODULARRSI_SOLVER_TEMPERATURE {bad!r} must be refused")
            except ValueError:
                pass
        # MODULARRSI_GEMINI_REPLY_SCHEMA: auto (default) | off, passed on as HARBOR_GEMINI_REPLY_SCHEMA
        rs = runner.modularrsi_gemini_reply_schema
        assert rs({}) == "auto" and rs({"MODULARRSI_GEMINI_REPLY_SCHEMA": ""}) == "auto"
        assert rs({"MODULARRSI_GEMINI_REPLY_SCHEMA": " OFF "}) == "off" and rs({"MODULARRSI_GEMINI_REPLY_SCHEMA": "auto"}) == "auto"
        for bad in ("on", "1", "json"):
            try:
                rs({"MODULARRSI_GEMINI_REPLY_SCHEMA": bad})
                raise AssertionError(f"bad MODULARRSI_GEMINI_REPLY_SCHEMA {bad!r} must be refused")
            except ValueError:
                pass
        hc_unset = modularrsi_rounds.harbor_heldout_cmd("py", Path("/h"), "openai/m", "http://gw", 6, 3, Path("/j"), "r", Path("/m"), temperature="unset")
        assert not any(a.startswith("temperature=") for a in hc_unset) and len(hc_unset) == len(hcmd) - 2
        hc_num = modularrsi_rounds.harbor_heldout_cmd("py", Path("/h"), "openai/m", "http://gw", 6, 3, Path("/j"), "r", Path("/m"), temperature="0.5")
        assert "temperature=0.5" in hc_num and "temperature=0" not in hc_num

        # Held-out driver with run_cmd replaced (no venv, no Docker): runs harbor only for non-reused rounds,
        # reuses finished jobs of identical libraries on a re-run, and the collector reads the manifest
        harbor_calls: list[str] = []
        real_run_cmd = runner.run_cmd

        def fake_run_cmd(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            if cmd[1] == "-c" and "seed_from_library" in cmd[2]:
                Path(cmd[4]).write_text(json.dumps(mr_seed_archive(Path(cmd[3]))))
            elif cmd[1] == "-c" and "run_fast_smoke" in cmd[2]:
                Path(cmd[4]).write_text(json.dumps({"passed": True, "failures": []}))
            elif "harbor.cli.main" in cmd:
                jd = Path(cmd[cmd.index("-o") + 1]) / cmd[cmd.index("--job-name") + 1]
                harbor_calls.append(jd.name)
                mroot = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("modules_root=")))
                good = (mroot / "tools" / "new_tool2.py").is_file()
                for ti in range(30):
                    for a in range(3):
                        td = jd / f"h{ti}__{a}"
                        td.mkdir(parents=True)
                        (td / "result.json").write_text(json.dumps({"task_name": f"terminal-bench/h{ti}", "verifier_result": {"rewards": {
                            "reward": 1.0 if (ti < 15 and good) or ti < 3 else 0.0}}, "agent_result": {"n_input_tokens": 10, "n_output_tokens": 1}}))
            return (0, "") if capture_output else 0

        runner.run_cmd = fake_run_cmd
        try:
            ho_views = {"k_heldout": 3, "n_heldout": 30, "heldout_ids": [f"h{i}" for i in range(30)], "m_train": 57, "heldout_tasks_dir": mr_work / "heldout_tasks"}
            ho_spec = runner.ModelSpec(raw="m", slug="m", proposer_model="m", proposer_provider="custom", solver_model="m", solver_provider="custom")
            ho_env = {"MODEL": "openai/m", "API_BASE": "http://gw", "PATH": os.environ.get("PATH", "")}
            ho_root = runner.run_modularrsi_heldout({}, mr_work, ho_views, ho_spec, 4, slot_roots, {"tools": TW, "observation": OW},
                                                    str(mr_work / "repos" / "modularrsi" / ".venv" / "bin" / "python"), ho_env)
            assert harbor_calls == [f"r00{i}_{mr_rounds[i]['sha256'][:12]}" for i in range(4)], harbor_calls
            ho_man = json.loads((ho_root / "rounds_manifest.json").read_text())
            assert [m["score_test"] for m in ho_man["rounds"]] == [0.1, 0.1, 0.1, 0.5, 0.5] and ho_man["rounds"][4]["reused_from"] == "r003"
            assert ho_man["rounds"][3]["heldout_n_trials"] == 90 and ho_man["rounds"][1]["smoke"] == {"passed": True, "failures": []}
            # S3: a claude-* model's held-out harbor command carries no temperature
            temp_cmds: list[list[str]] = []
            def fake_capture_run_cmd(cmd, **kw):
                if "harbor.cli.main" in cmd:  # R3c: these held-out jobs write no trial result at all
                    temp_cmds.append(list(cmd))
                    return 0
                return fake_run_cmd(cmd, **kw)
            runner.run_cmd = fake_capture_run_cmd
            ho_spec_c = runner.ModelSpec(raw="claude-haiku-5-5", slug="claude-haiku-5-5", proposer_model="claude-haiku-5-5",
                                         proposer_provider="custom", solver_model="claude-haiku-5-5", solver_provider="custom")
            runner.run_modularrsi_heldout({}, mr_work, ho_views, ho_spec_c, 4, slot_roots, {"tools": TW, "observation": OW},
                                          str(mr_work / "repos" / "modularrsi" / ".venv" / "bin" / "python"), ho_env)
            assert temp_cmds and not any(a.startswith("temperature=") for c in temp_cmds for a in c), temp_cmds[:1]
            ho_man_c = json.loads((mr_work / "modularrsi_heldout" / "claude-haiku-5-5_tb21_m57_4r" / "rounds_manifest.json").read_text())
            assert [(m["score_test"], m["heldout_error"]) for m in ho_man_c["rounds"]] == [(None, "no trial results")] * 5, ho_man_c["rounds"]
            runner.run_cmd = fake_run_cmd
            harbor_calls.clear()
            time.sleep(1.1)  # new libs_<timestamp> dir
            runner.run_modularrsi_heldout({}, mr_work, ho_views, ho_spec, 4, slot_roots, {"tools": TW, "observation": OW},
                                          str(mr_work / "repos" / "modularrsi" / ".venv" / "bin" / "python"), ho_env)
            assert harbor_calls == [], f"finished jobs of identical libraries must be reused: {harbor_calls}"
            # A harbor timeout (run_cmd raises RuntimeError even with check=False) in round r002 must not lose the manifest
            def fake_timeout_run_cmd(cmd, **kw):
                if "harbor.cli.main" in cmd and cmd[cmd.index("--job-name") + 1].startswith("r002"):
                    raise RuntimeError("Command timed out after 5s: harbor")
                return fake_run_cmd(cmd, **kw)
            runner.run_cmd = fake_timeout_run_cmd
            ho_spec2 = runner.ModelSpec(raw="m2", slug="m2", proposer_model="m", proposer_provider="custom", solver_model="m", solver_provider="custom")
            ho_root2 = runner.run_modularrsi_heldout({}, mr_work, ho_views, ho_spec2, 4, slot_roots, {"tools": TW, "observation": OW},
                                                     str(mr_work / "repos" / "modularrsi" / ".venv" / "bin" / "python"), ho_env)
            ho_man2 = json.loads((ho_root2 / "rounds_manifest.json").read_text())
            assert [m["score_test"] for m in ho_man2["rounds"]] == [0.1, 0.1, None, 0.5, 0.5], [m["score_test"] for m in ho_man2["rounds"]]
            assert "timed out" in ho_man2["rounds"][2]["heldout_error"] and ho_man2["rounds"][3]["heldout_error"] is None
            assert [r["heldout_error"] is not None for r in snapshot_collector.collect_modularrsi(ho_root2)] == [False, False, True, False, False]
        finally:
            runner.run_cmd = real_run_cmd
        # D3 fixtures: editor trajectories (final_metrics), sanity trials; step_id = gen_<candidate_n>_candidate_<ts>
        for root, sid, pt, ct in [(T, "gen_1_candidate_1000", 5000, 500), (T, "gen_3_candidate_2000", 3000, 300),
                                  (T, "gen_3_candidate_4000", 1000, 100), (O, "gen_1_candidate_1500", None, None),
                                  (O, "gen_1_candidate_2500", None, None)]:
            ed = root / "editor_logs" / f"{sid}_A" / "agent"
            ed.mkdir(parents=True)
            if pt is not None:
                (ed / "trajectory.json").write_text(json.dumps({"final_metrics": {
                    "total_prompt_tokens": pt, "total_completion_tokens": ct, "total_cached_tokens": 0, "total_cost_usd": 0.0}}))
        sc_t = T / "sanity_check" / "gen_1_candidate_1000_A" / "01_t1" / "r0" / "job" / "t1__x"
        sc_t.mkdir(parents=True)
        (sc_t / "result.json").write_text(json.dumps({"task_name": "terminal-bench/t1", "verifier_result": {"rewards": {"reward": 1.0}},
                                                     "agent_result": {"n_input_tokens": 50, "n_output_tokens": 5}}))
        mr_m_rows = snapshot_collector.collect_modularrsi(ho_root)
        # D3: sum over slots of solver rolls (progress[:n_end]) + sanity trials, solver + editor + sanity tokens
        assert [(r["cum_search_trials"], r["cum_search_tokens"]) for r in mr_m_rows] == [
            (0, None), (23, 29755), (41, 52855), (62, 77055), (62, 77055)], [(r["cum_search_trials"], r["cum_search_tokens"]) for r in mr_m_rows]
        assert all(r["cum_search_cost_usd"] is None for r in mr_m_rows) and "composer_tokens_not_logged" in mr_m_rows[1]["cum_search_missing"]
        assert [r["heldout_n_missing"] for r in mr_m_rows] == [0] * 5 and all(r["heldout_error"] is None for r in mr_m_rows)
        assert "editor_step_unmatched" not in mr_m_rows[3]["cum_search_missing"]
        mr_t_rows = snapshot_collector.collect_modularrsi(T)
        assert [(r["round"], r["cum_search_trials"]) for r in mr_t_rows] == [(0, 0), (1, 13), (2, 13), (3, 42)], [(r["round"], r["cum_search_trials"]) for r in mr_t_rows]
        assert [r["round"] for r in mr_m_rows] == [0, 1, 2, 3, 4] and [r["score_test"] for r in mr_m_rows] == [0.1, 0.1, 0.1, 0.5, 0.5]
        assert mr_m_rows[2]["slot_gens"] == {"tools": "gen_2", "observation": "gen_1"} and mr_m_rows[4]["reused_from"] == "r003"
        assert mr_m_rows[3]["added"] == 1 and mr_m_rows[2]["archive_sources"] == ["snapshot"]
        # R8: a timed-out slot no longer stops the others; held-out runs over what exists, then PartialRunError
        r8_wr = tmp / "mr_r8_wr"
        (r8_wr / "repos" / "modularrsi").mkdir(parents=True)
        r8_cfg = {"WORK_ROOT": str(r8_wr), "MODULARRSI_MODULE": "tools,observation", "MODULARRSI_WATCH_POLL": "0.2",
                  "USE_CUSTOM_GATEWAY": "1", "CUSTOM_BASE_URL": "http://gw", "CUSTOM_API_KEY": "k"}
        r8_spec = runner.parse_model_specs(r8_cfg, "claude-haiku-5-5")[0]
        r8_views = {**ho_views, "k_search": 1, "modularrsi_support_dir": r8_wr / "support"}
        r8_evolve: list[tuple[str, str | None]] = []
        r8_schema: list[tuple[str, str | None]] = []  # (command, HARBOR_GEMINI_REPLY_SCHEMA)

        def r8_run_cmd(cmd, cwd=None, env=None, check=True, timeout=None, capture_output=False):
            if "harbor.cli.main" in cmd or cmd == ["bash", "scripts/evolve.sh"]:
                r8_schema.append(("harbor" if "harbor.cli.main" in cmd else "evolve", env.get("HARBOR_GEMINI_REPLY_SCHEMA")))
            if cmd == ["bash", "scripts/evolve.sh"]:
                slot = env["LOCKED_MODULE"]
                r8_evolve.append((slot, env.get("HARBOR_SOLVER_TEMPERATURE")))
                shutil.copytree({"tools": T, "observation": O}[slot], Path(env["ARCHIVE_ROOT"]), dirs_exist_ok=True)
                if slot == "tools":
                    raise RuntimeError("Command timed out after 5s: bash scripts/evolve.sh")
                return 0
            if "snapshot_collector.py" in " ".join(cmd):
                return real_run_cmd(cmd, cwd=cwd, env=env, check=check, timeout=timeout, capture_output=capture_output)
            return fake_run_cmd(cmd, cwd=cwd, env=env, check=check, timeout=timeout, capture_output=capture_output)
        saved_r8 = (runner.run_cmd, runner._resolve_tb21_views, runner.shutil.which)
        runner.run_cmd, runner._resolve_tb21_views = r8_run_cmd, (lambda cfg, wr: r8_views)
        runner.shutil.which = lambda *a, **k: "/usr/bin/x"
        try:
            try:
                runner.run_modularrsi(r8_cfg, 4, r8_spec, r8_wr / "snapshots" / "modularrsi__claude-haiku-5-5")
                raise AssertionError("expected PartialRunError")
            except runner.PartialRunError as pe:
                r8_err = pe
        finally:
            runner.run_cmd, runner._resolve_tb21_views, runner.shutil.which = saved_r8
        assert sorted(sl for sl, _ in r8_evolve) == ["observation", "tools"], r8_evolve
        assert r8_err.timed_out and "slot tools" in str(r8_err), r8_err
        assert r8_err.snapshot_path == r8_wr / "snapshots" / "modularrsi__claude-haiku-5-5__merged" / "rounds.json" and r8_err.snapshot_path.is_file()
        r8_man = json.loads(next((r8_wr / "modularrsi_heldout").glob("*/rounds_manifest.json")).read_text())
        assert sorted(r8_man["slots"]) == ["observation", "tools"] and [m["score_test"] for m in r8_man["rounds"]] == [0.1, 0.1, 0.1, 0.5, 0.5]
        assert (r8_wr / "snapshots" / "modularrsi__claude-haiku-5-5__observation" / "rounds.json").is_file()
        # S3: evolve.sh of a claude-* model gets HARBOR_SOLVER_TEMPERATURE=unset
        assert {t for _, t in r8_evolve} == {"unset"}, r8_evolve
        # evolve.sh (solver + editor) and the held-out harbor jobs get HARBOR_GEMINI_REPLY_SCHEMA (default auto)
        assert {c for c, _ in r8_schema} == {"evolve", "harbor"} and {v for _, v in r8_schema} == {"auto"}, r8_schema

        # R4: round r002 whose merge failed: size / LOC / diff None (not 0), r003 diffs against r001, *_end skip it
        err_root = mr_work / "merged_with_error"
        err_root.mkdir()
        err_man = json.loads((ho_root / "rounds_manifest.json").read_text())
        err_man["rounds"][2] = {**err_man["rounds"][2], "lib_dir": str(err_root / "libs" / "r002"), "sha256": None,
                                "reused_from": None, "score_test": None, "error": "merge failed: MergeConflict: slot x"}
        (err_root / "rounds_manifest.json").write_text(json.dumps(err_man))
        err_rows = snapshot_collector.collect_modularrsi(err_root)
        assert all(err_rows[2][k] is None for k in snapshot_collector.SIZE_DIFF_KEYS), err_rows[2]
        r1_files = snapshot_collector.snapshot_directory(Path(err_man["rounds"][1]["lib_dir"]) / "gen_0" / "modules")[1]
        r3_files = snapshot_collector.snapshot_directory(Path(err_man["rounds"][3]["lib_dir"]) / "gen_0" / "modules")[1]
        assert (err_rows[3]["added"], err_rows[3]["removed"], err_rows[3]["edited"]) == snapshot_collector.diff_trees(r1_files, r3_files)
        assert err_rows[3]["loc_total"] == mr_m_rows[3]["loc_total"] and err_rows[2]["heldout_error"].startswith("merge failed")
        err_sum = snapshot_collector.summarize_rounds("modularrsi", "m_merged_err", err_rows[:3])["summary"]
        assert err_sum["loc_end"] == err_rows[1]["loc_total"] and err_sum["active_end"] == err_rows[1]["active_bundle_loc"], err_sum
        assert err_sum["tools_end"] == err_rows[1]["tools"] and err_sum["loc_max"] == max(r["loc_total"] for r in err_rows[:2])
        # R4: round 0 without a harness: the first real round is the start and the base of the ratios
        nh0 = [{**err_rows[0], **snapshot_collector.no_harness_fields()}] + err_rows[1:2] + err_rows[3:4]
        nh0_sum = snapshot_collector.summarize_rounds("modularrsi", "m_nh0", nh0)["summary"]
        assert nh0_sum["loc_start"] == err_rows[1]["loc_total"] and nh0_sum["active_start"] == err_rows[1]["active_bundle_loc"], nh0_sum
        assert nh0_sum["loc_ratio_end"] == round(err_rows[3]["loc_total"] / err_rows[1]["loc_total"], 2), nh0_sum
        # R4: the SVG chart leaves rows without a harness out (not drawn as 0) and never uses one as the baseline
        import re as _re
        svg_rows = [{"round": 0, **snapshot_collector.no_harness_fields()}, {"round": 1, "loc_total": 100},
                    {"round": 2, **snapshot_collector.no_harness_fields()}, {"round": 3, "loc_total": 150}]
        svg_txt = render_photo_report.render_inline_svg_chart([{"framework": "m", "run_name": "svg", "rounds": svg_rows}])
        svg_pts = [p_.split(",") for p_ in _re.findall(r'points="([^"]*)"', svg_txt)[0].split()]
        assert len(svg_pts) == 2, svg_pts  # rounds 1 and 3 only
        svg_ref = render_photo_report.render_inline_svg_chart(
            [{"framework": "m", "run_name": "svg", "rounds": [{"round": 1, "loc_total": 100}, {"round": 3, "loc_total": 150}]}])
        assert _re.findall(r'points="([^"]*)"', svg_ref)[0].split() == [",".join(p_) for p_ in svg_pts], (svg_ref, svg_pts)
        assert err_sum["n_rounds"] == 2 and err_sum["total_added"] == err_rows[1]["added"]
        payloads.append(snapshot_collector.summarize_rounds("modularrsi", "m_merged_err", err_rows))

        # 3b. Cross-file unimported_py_loc edge cases (KC-6)
        cf_files = {
            "agent.py": ["import used_mod", "# old_dead_code mentioned only in comment", "used_mod.go()"],
            "run.sh": ["python3 cli_wrapper.py"],
            "cli_wrapper.py": ["print('ok')"],
            "run_eval.py": ["print('entry')"],
            "conftest.py": ["import pytest"],
            "pkg/__main__.py": ["print('main')"],
            "agent_loop/custom_loop.py": ["def step(): pass"],
            "utils/used_mod.py": ["def go():", "    return 1"],
            "utils/old_dead_code.py": ["def never():", "    return 2", "    return 3"],
            "utils/only_tests_use.py": ["def helper():", "    return 4"],
            "tests/test_only.py": ["import only_tests_use"],
        }
        assert snapshot_collector.compute_unimported_py_loc(cf_files) == 5, (
            f"expected 3 (old_dead_code) + 2 (only_tests_use) = 5, got {snapshot_collector.compute_unimported_py_loc(cf_files)}"
        )

        # 4. ahe REAL upstream / ahe-evo-run layout: experiment/runs/iteration_NNN/input/workspace + iteration_scores.yaml + heldout/
        ahe_dir = tmp / "ahe_run"
        for it, extra_code, extra_mw in [
            (1, "", ""),
            (2, "def check_env():\n    if True:\n        return 1\n", "class GuardMiddleware:\n    def on_turn(self):\n        pass\n"),
        ]:
            ws_i = ahe_dir / "experiment" / "runs" / f"iteration_{it:03d}" / "input" / "workspace"
            (ws_i / "tools").mkdir(parents=True)
            (ws_i / "middleware").mkdir(parents=True)
            (ws_i / "systemprompt.md").write_text("# System Prompt\nSolve tasks carefully.\n" + ("Check logs.\n" if it > 1 else ""))
            (ws_i / "start.py").write_text("def start():\n    return True\n")
            (ws_i / "tools" / "bash.py").write_text("def run_bash(cmd):\n    return cmd\n" + extra_code)
            if extra_mw:
                (ws_i / "middleware" / "guard.py").write_text(extra_mw)
            # Search trial result.json with tokens
            tr_dir = ahe_dir / "experiment" / "runs" / f"iteration_{it:03d}" / "input" / "benchmark" / "job1" / "t1__abc"
            tr_dir.mkdir(parents=True)
            (tr_dir / "result.json").write_text(json.dumps({
                "task_name": "terminal-bench/t1", "verifier_result": {"rewards": {"reward": 1.0 if it > 1 else 0.0}},
                "agent_result": {"n_input_tokens": 5000 * it, "n_output_tokens": 1000 * it, "cost_usd": 0.15 * it},
            }))
            # Heldout trial result.json
            ho_dir = ahe_dir / "heldout" / f"iteration_{it:03d}" / "jobs" / "j1" / "h1__xyz"
            ho_dir.mkdir(parents=True)
            (ho_dir / "result.json").write_text(json.dumps({
                "task_name": "terminal-bench/h1", "verifier_result": {"rewards": {"reward": 1.0 if it > 1 else 0.0}},
            }))
        (ahe_dir / "experiment" / "iteration_scores.yaml").write_text(
            "scores:\n"
            "  - iteration: 1\n"
            "    pass_at:\n"
            "      1: 0.40\n"
            "  - iteration: 2\n"
            "    pass_at:\n"
            "      1: 0.65\n"
        )
        # Final post-evolve workspace with 1 more skill
        fin_ws = ahe_dir / "experiment" / "workspace"
        (fin_ws / "tools").mkdir(parents=True)
        (fin_ws / "middleware").mkdir(parents=True)
        (fin_ws / "skills" / "debug").mkdir(parents=True)
        (fin_ws / "systemprompt.md").write_text("# System Prompt\nSolve tasks carefully.\nCheck logs.\n")
        (fin_ws / "start.py").write_text("def start():\n    return True\n")
        (fin_ws / "tools" / "bash.py").write_text("def run_bash(cmd):\n    return cmd\ndef check_env():\n    if True:\n        return 1\n")
        (fin_ws / "middleware" / "guard.py").write_text("class GuardMiddleware:\n    def on_turn(self):\n        pass\n")
        (fin_ws / "skills" / "debug" / "SKILL.md").write_text("# Debug Skill\nInspect stderr.\n")
        for it in (1, 2):  # evolve.py:1956-1963 writes runs/iteration_N/evolve/evolve_summary.md after evolve step N
            (ahe_dir / "experiment" / "runs" / f"iteration_{it:03d}" / "evolve").mkdir(parents=True)
            (ahe_dir / "experiment" / "runs" / f"iteration_{it:03d}" / "evolve" / "evolve_summary.md").write_text("# Iteration\n")
        (ahe_dir / "heldout" / "final" / "jobs" / "j1" / "h1__fin").mkdir(parents=True)
        (ahe_dir / "heldout" / "final" / "jobs" / "j1" / "h1__fin" / "result.json").write_text(json.dumps({
            "task_name": "terminal-bench/h1", "verifier_result": {"rewards": {"reward": 0.0}}}))
        (ahe_dir / "experiment" / "runs" / "iteration_001" / "evolve" / "nexau_in_memory_tracer.cleaned.json").write_text(
            json.dumps({"total_tokens": 800, "calculated_total_cost": "N/A", "messages": []}))
        # AHE train / final_eval trials: tokens and cost as before the shared scorer (total_tokens, total_cost_usd,
        # a cost of 0 kept as 0); the score comes from score_harbor_trials
        ahe_tc = tmp / "ahe_tok_cost_job"
        for tid, ar, rw in (("t1", {"n_input_tokens": 10, "n_output_tokens": 5, "cost_usd": 0.0}, 1.0),
                            ("t2", {"total_tokens": 100, "total_cost_usd": 0.5}, 0.0)):
            (ahe_tc / f"{tid}__x").mkdir(parents=True)
            (ahe_tc / f"{tid}__x" / "result.json").write_text(json.dumps({
                "task_name": f"terminal-bench/{tid}", "verifier_result": {"rewards": {"reward": rw}}, "agent_result": ar}))
        assert snapshot_collector._ahe_trials_metrics(ahe_tc) == (0.5, 115, 0.5), snapshot_collector._ahe_trials_metrics(ahe_tc)
        (ahe_tc / "t2__x" / "result.json").write_text(json.dumps({
            "task_name": "terminal-bench/t2", "verifier_result": {"rewards": {"reward": 0.0}}, "agent_result": {"cost_usd": 0.0}}))
        assert snapshot_collector._ahe_trials_metrics(ahe_tc) == (0.5, 15, 0.0), snapshot_collector._ahe_trials_metrics(ahe_tc)
        # posteval held-out set of this run (run/tasks-heldout, ahe_evo.py:468-472) and k (run.json heldout_k)
        (ahe_dir / "tasks-heldout" / "h1").mkdir(parents=True)
        (ahe_dir / "run.json").write_text(json.dumps({"mode": "split", "heldout_k": 1}))
        # D2 label -> round mapping: iteration_N/input/workspace is the state BEFORE iteration N (evolve.py:4270-4280)
        assert snapshot_collector.ahe_round_labels(ahe_dir) == [(0, "iteration_001"), (1, "iteration_002"), (2, "final")]
        ahe_r = snapshot_collector.collect_ahe(ahe_dir)
        assert len(ahe_r) == 3 and ahe_r[0]["round"] == 0 and ahe_r[0]["score_val"] == 0.4 and ahe_r[0]["score_test"] == 0.0
        assert ahe_r[1]["round"] == 1 and ahe_r[1]["score_val"] == 0.65 and ahe_r[1]["score_test"] == 1.0 and ahe_r[1]["tokens"] == 12000
        assert ahe_r[2]["label"] == "final (post-evolve)" and ahe_r[2]["round"] == 2 and ahe_r[2]["skills"] == 1 and ahe_r[2]["unimported_py_loc"] == 0
        assert ahe_r[2]["score_test"] == 0.0 and [r["heldout_label"] for r in ahe_r] == ["iteration_001", "iteration_002", "final"]
        # D3: round r = iterations 1..r (train eval of round r-1 + evolve step r); round 0 = no work yet
        assert [(r["cum_search_trials"], r["cum_search_tokens"], r["cum_search_cost_usd"]) for r in ahe_r] == [
            (0, None, None), (1, 6800, 0.15), (2, 18800, 0.45)], [(r["cum_search_trials"], r["cum_search_tokens"], r["cum_search_cost_usd"]) for r in ahe_r]
        assert {"adb_tokens_not_logged", "evolve_cost", "evolve_trace"} <= set(ahe_r[2]["cum_search_missing"])
        # R3a: AHE held-out = same rule as the other methods: every tasks-heldout id x heldout_k, a missing trial is 0
        assert [(r["heldout_n_missing"], r["heldout_error"]) for r in ahe_r] == [(0, None)] * 3, ahe_r
        (ahe_dir / "tasks-heldout" / "h2").mkdir()
        (ahe_dir / "run.json").write_text(json.dumps({"mode": "split", "heldout_k": 2}))
        ahe_r3 = snapshot_collector.collect_ahe(ahe_dir)
        assert ahe_r3[1]["score_test"] == round((1 / 2 + 0) / 2, 4) and ahe_r3[1]["heldout_n_missing"] == 1 + 2, ahe_r3[1]
        (ahe_dir / "tasks-heldout" / "h2").rename(tmp / "ahe_h2_set_aside")
        (ahe_dir / "run.json").write_text(json.dumps({"mode": "split", "heldout_k": 1}))
        # no tasks-heldout dir -> the split's 30 held-out ids (h1 is not one of them: all 30 x k count 0)
        ahe_nt = tmp / "ahe_no_tasks_dir"
        (ahe_nt / "heldout" / "final" / "jobs" / "j" / "x__1").mkdir(parents=True)
        (ahe_nt / "heldout" / "final" / "jobs" / "j" / "x__1" / "result.json").write_text(json.dumps({
            "task_name": f"terminal-bench/{split_data['heldout'][0]}", "verifier_result": {"rewards": {"reward": 1.0}}}))
        (ahe_nt / "run.json").write_text(json.dumps({"heldout_k": 1}))
        assert snapshot_collector.ahe_heldout_score(ahe_nt, "final") == {
            "score_test": round(1 / 30, 4), "heldout_n_missing": 29, "heldout_error": None}
        # R3c: a posteval dir with no trial result at all: score None, heldout_error "no trial results"
        (ahe_nt / "heldout" / "iteration_001" / "jobs").mkdir(parents=True)
        assert snapshot_collector.ahe_heldout_score(ahe_nt, "iteration_001") == {
            "score_test": None, "heldout_n_missing": None, "heldout_error": "no trial results"}
        assert snapshot_collector.ahe_heldout_score(ahe_nt, "iteration_009")["heldout_error"] is None  # never evaluated
        # Unfinished posteval label re-run into '<label>.retry-<ts>' (ahe_evo.py:426-427): the finished retry is read
        rt = ahe_dir / "heldout" / "iteration_002.retry-20261212-101500" / "jobs" / "j1" / "h1__rt"
        rt.mkdir(parents=True)
        (rt / "result.json").write_text(json.dumps({"task_name": "terminal-bench/h1", "verifier_result": {"rewards": {"reward": 0.0}}}))
        (ahe_dir / "heldout" / "iteration_002.retry-20261212-101500" / "done.json").write_text("{}")
        assert snapshot_collector.collect_ahe(ahe_dir)[1]["score_test"] == 0.0
        # Loop left before evolving in the last iteration (target reached, evolve.py:4402-4429): final repeats round 1
        (ahe_dir / "experiment" / "runs" / "iteration_002" / "evolve" / "evolve_summary.md").rename(
            ahe_dir / "experiment" / "runs" / "iteration_002" / "evolve" / "evolve_summary.md.off")
        assert snapshot_collector.ahe_round_labels(ahe_dir)[-1] == (1, "final")
        ahe_r_brk = snapshot_collector.collect_ahe(ahe_dir)
        assert [r["round"] for r in ahe_r_brk] == [0, 1] and ahe_r_brk[1]["score_test_final_label"] == 0.0
        (ahe_dir / "experiment" / "runs" / "iteration_002" / "evolve" / "evolve_summary.md.off").rename(
            ahe_dir / "experiment" / "runs" / "iteration_002" / "evolve" / "evolve_summary.md")
        payloads.append(snapshot_collector.summarize_rounds("ahe", "claude-sonnet-5-5_2r", ahe_r))

        # 5. generic-git
        gdir = tmp / "git_run"
        gdir.mkdir()
        subprocess.run(["git", "-C", str(gdir), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(gdir), "config", "user.email", "test@local"], check=True)
        subprocess.run(["git", "-C", str(gdir), "config", "user.name", "Test"], check=True)
        (gdir / "agent.py").write_text("def main():\n    return 1\n")
        subprocess.run(["git", "-C", str(gdir), "add", "."], check=True)
        subprocess.run(["git", "-C", str(gdir), "commit", "-q", "-m", "init"], check=True)
        (gdir / "skills" / "s1").mkdir(parents=True)
        (gdir / "skills" / "s1" / "SKILL.md").write_text("# Skill 1\nDo checks.\n")
        subprocess.run(["git", "-C", str(gdir), "add", "."], check=True)
        subprocess.run(["git", "-C", str(gdir), "commit", "-q", "-m", "add skill"], check=True)
        payloads.append(snapshot_collector.summarize_rounds("generic-git", "t_git", snapshot_collector.collect_generic_git(gdir)))

        # D3: cumulative fields never decrease from one round to the next, for every collected run
        for pl in payloads + [{"run_name": "mr_merged", "rounds": mr_m_rows}, {"run_name": "pr", "rounds": pr_r}]:
            for key in ("cum_search_trials", "cum_search_tokens", "cum_search_cost_usd"):
                vals = [r.get(key) for r in pl["rounds"] if r.get(key) is not None]
                assert vals == sorted(vals), (pl["run_name"], key, vals)
                # the summary's cum_search_*_end is the last row's value, also when *_end LOC values fall back
                if "summary" in pl:
                    assert pl["summary"][key + "_end"] == pl["rounds"][-1].get(key), (pl["run_name"], key, pl["summary"])

        # 12. Render report from the payload; check rounds.csv cell by cell against the source rounds and the HTML CSV section
        payload = {"runs": payloads}
        rep_dir = tmp / "report_out"
        src_files = []
        for i, pl in enumerate(payloads):
            fp = tmp / f"report_src_{i}.json"
            fp.write_text(json.dumps(pl))
            src_files.append(str(fp))
        rc = subprocess.run([sys.executable, str(BIN / "render_photo_report.py"), *src_files, "--out-dir", str(rep_dir)],
                            capture_output=True, text=True)
        assert rc.returncode == 0, rc.stderr
        csv_text = (rep_dir / "rounds.csv").read_text()
        csv_rows = list(csv.reader(io.StringIO(csv_text, newline="")))
        header = csv_rows[0]
        expect_header = ["framework", "run_name", "round", "loc_total", "active_bundle_loc", "added", "removed", "edited",
                         "tools", "skills", "hooks_or_mw", "prompt_chars", "non_code_loc", "test_loc", "unimported_py_loc",
                         "branch_count", "tokens", "cost_usd", "score_train", "score_val", "score_test",
                         "cum_search_trials", "cum_search_tokens", "cum_search_cost_usd", "candidate_status", "accepted"]
        assert header == expect_header, header
        n_src = sum(len(pl["rounds"]) for pl in payloads)
        assert len(csv_rows) - 1 == n_src, (len(csv_rows) - 1, n_src)
        defaults = {"round": 0, "added": 0, "removed": 0, "edited": 0}
        k = 1
        for pl in payloads:
            for r in pl["rounds"]:
                row = csv_rows[k]
                k += 1
                assert len(row) == 26, row
                assert row[0] == str(pl["framework"]) and row[1] == str(pl["run_name"]), row
                for col, cell in zip(expect_header[2:], row[2:]):
                    v = r.get(col, defaults.get(col))
                    if col == "active_bundle_loc" and v is None:
                        v = r.get("loc_total")
                    assert cell == ("" if v is None else str(v)), (pl["run_name"], r.get("round"), col, cell, v)
        # ModularRSI gen_2 row values line up with the exact CSV columns
        mr_csv = [r for r in csv_rows[1:] if r[0] == "modularrsi" and r[2] == "2"][0]
        assert mr_csv[3] == "13" and mr_csv[4] == "7" and mr_csv[16] == "4700" and mr_csv[18] == "0.75", f"CSV column alignment error: {mr_csv}"

        # R4: a row without a harness keeps empty size / diff cells in rounds.csv (not 0)
        err_csv = [r for r in csv_rows[1:] if r[1] == "m_merged_err" and r[2] == "2"][0]
        assert err_csv[3:8] == ["", "", "", "", ""] and err_csv[21:24] != ["", "", ""], err_csv
        sc = render_photo_report.render_scorecard_txt(payloads)
        # Score column says which score it shows: held-out first, then search, then train
        fs = render_photo_report.fmt_score
        assert fs({"score_test": 1.0, "score_val": 0.5}) == "te:100.0%" and fs({"score_test": None, "score_val": 0.5}) == "va:50.0%"
        assert fs({"score_train": 0.25}) == "tr:25.0%" and fs({}) == "-"
        assert "Score: te = held-out, va = search, tr = train" in sc
        assert any(ln.startswith("  2    N/A   N/A   N/A   N/A    N/A") for ln in sc.splitlines()), sc
        assert (rep_dir / "SCORECARD.txt").read_text() == sc
        html_out = (rep_dir / "PHOTO_SUMMARY.html").read_text()
        assert "<svg" in html_out and "Multi-Model Bloat Comparison" in html_out
        assert f"rounds.csv ({n_src} rows)" in html_out
        assert f'<pre class="csv">{html.escape(csv_text)}</pre>' in html_out  # the page shows rounds.csv as is
        assert "Zoom out" in html_out
        assert "N/A" in sc  # unmeasured metrics display N/A instead of fabricated 0

        smoke_selftest(tmp, gm_payloads[0])
        print(
            f"[selftest] PASS: v5 real-schema fixtures ({len(payloads)} runs, killpg timeout, custom GW, "
            f"+++ /dev/null deletions, 26-col CSV aligned, rounds.csv {n_src} rows)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
