#!/usr/bin/env python3
"""Run AHE's own evolve loop (ahe/evolve.py, unmodified on disk) on TB2.1 with lab rootless Docker.

Subcommands (run on lab, inside the ahe-evo-run venv; launch.sh drives them):
  prepare   write <run>/run.json + <run>/config.yaml (+ search task dir); --dry-run prints, writes nothing
  check     static checks: imports, config load, patched harbor command; no model call, no container
  run       evolve.run_single_experiment() with the in-process patches below
  posteval  report-only evals after the loop: --set heldout (SPLIT) or --set search (final harness)

In-process patches (evolve.py itself is not edited):
  - EXPERIMENTS_DIR -> <run>; the experiment is <run>/experiment (the evolve agent's work_dir).
  - harbor command: agent import path -> ahe_evo_agent:EvoPinnedNexAU (ahe-run's LocalPinnedNexAU, key by NAME
    in `docker compose exec` via docker_env_patch.py, install template + "ag-ui-protocol<1" "greenlet"), plus --no-delete
    and optional --timeout-multiplier.
  - keys: config.yaml holds no key and no ${VAR} that resolves to one. The solver key is put in
    os.environ["LLM_API_KEY"] (harbor inherits it); it is swapped to the evolve key only while the
    evolve agent runs; ADB subprocesses get QA_API_KEY etc. in their env only.
  - shells of the evolve agent and ADB (nexau LocalSandbox) get no *KEY*/*SECRET*/*TOKEN*/*PASSWORD* vars
    (scrub_env.py; ADB via adb_shim/sitecustomize.py on the adb subprocess PYTHONPATH).
  - web tools (web_search, web_read) removed from the experiment's copy of evolve_agent.yaml (no SERPER key).
    ADB: removed in-process by adb_shim/sitecustomize.py when its config loads (web_read needs no key).
  - evolve.py's import-time banner prints 4+4 characters of each key; secret vars are hidden during import.
  - AGENT_SANDBOX=bwrap (default; recorded in run.json, a resume must use the same mode): agent_sandbox.py
    confines the evolve agent's and ADB's tools (shell in bubblewrap without network, file tools on a
    realpath allow-list). Evolve agent: rw = experiment dir minus evolve_agent/ and config_snapshot.yaml
    (the host imports/reads those); ADB: ro = experiment/runs, rw = <run>/adb_work. evolve.py's own
    host-side git calls in the experiment dir also run in bwrap (the agent can write workspace/.git hooks
    and config). LongToolOutputMiddleware's temp_dir /tmp/nexau_tool_outputs -> $TMPDIR/nexau_tool_outputs.
    AGENT_SANDBOX=off = paper behaviour (local shell, host file access).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_sandbox  # noqa: E402

HERE = Path(__file__).resolve().parent              # ~/Code/rsi-baselines/ahe-evo-run
ROOT = HERE.parent                                  # ~/Code/rsi-baselines
AHE = ROOT / "ahe"
AHE_RUN = ROOT / "ahe-run"
SPLIT_FILE = HERE / "split.json"
WEB_TOOLS = ("web_search", "web_read")
# local: ahe-run tolerant template + "ag-ui-protocol<1"; ahe: AHE's original template (no ag-ui pin)
AGENTS = {"local": "ahe_evo_agent:EvoPinnedNexAU", "ahe": "ahe_run_agent:SecurePinnedNexAU"}
# evolve.py:41-46 prints these masked at import; hide the secret ones while importing.
_BANNER_SECRET = ("GITHUB_TOKEN", "E2B_API_KEY", "LLM_API_KEY", "LANGFUSE_SECRET_KEY",
                  "LANGFUSE_PUBLIC_KEY", "SERPER_API_KEY")


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def git_head(p: Path) -> str:
    r = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


# ---------------------------------------------------------------- prepare

def build_config(a) -> dict:
    """Standalone config (no _base) = configs/base.yaml + exp-simple-code-gpt54.yaml, with the
    deviations listed in RUNBOOK.md. No api_key anywhere: keys come from the environment."""
    def llm_patch(api_type, effort, extra=None):
        d = {"stream": True, "api_type": api_type}
        if effort and api_type == "openai_chat_completion":
            # Chat Completions has no `reasoning` argument: nexau passes llm_config keys straight to
            # chat.completions.create, which raises TypeError for it. Chat's own effort knob is reasoning_effort.
            d["reasoning_effort"] = effort
        elif effort:
            d["reasoning"] = {"effort": effort, "summary": "detailed"}
        d.update(extra or {})
        return d

    # DROP_SAMPLING (remove temperature/top_p) is applied in patch_evolve: a yaml deep-merge cannot delete keys
    code_patch = {"tool_call_mode": "openai", "llm_config": llm_patch(a.solver_api_type, a.solver_effort)}
    return {
        "path": str(a.search_dir),
        "target_pass_rate": a.target_pass_rate,
        "max_iterations": a.iterations,
        "harbor_job_timeout_minutes": 0,
        "experiment_timeout_minutes": 0,
        "llm": {"api_key": "", "base_url": a.solver_base_url, "model": a.solver_model},
        "harbor": {"agent": "nexau", "env": "docker", "k": a.k, "n_concurrent": a.concurrency,
                   "force_build": False},
        "source_config_dir": str(AHE / "agents" / "code_agent_simple"),
        "agent_config_filename": "code_agent.yaml",
        "best_of_n": {"enabled": False},
        "code_agent_patch": code_patch,
        "evolve_agent": {"tool_call_mode": "openai",
                         "llm_config": llm_patch(a.evolve_api_type, a.evolve_effort,
                                                 {"base_url": a.evolve_base_url, "model": a.evolve_model})},
        "explore_agent_patch": {"tool_call_mode": "openai",
                                "llm_config": llm_patch(a.evolve_api_type, a.evolve_effort)},
        "notify": {"enabled": False},
        "explore_agent": {"enabled": False},
        "agent_debugger": {"enabled": True, "max_concurrent": a.adb_concurrency, "max_tasks": 90,
                           "timeout_per_task": 600, "retry_attempts": 3, "retry_backoff_seconds": 2.0},
        "post_evolve": {"enabled": False},
    }


def cmd_prepare(a):
    split = json.loads(SPLIT_FILE.read_text())
    run = Path(a.run_dir).expanduser().resolve()
    a.task_dir = Path(a.task_dir).expanduser().resolve()
    a.search_dir = a.task_dir if a.mode == "full" else run / "tasks-search"
    smoke = [t for t in a.smoke_tasks.split(",") if t] if a.smoke_tasks else None
    if a.smoke_tasks is not None:
        if a.mode != "split":
            sys.exit("--smoke-tasks needs MODE=split")
        if not smoke:
            sys.exit("--smoke-tasks is empty")
        if not run.name.startswith("smoke-"):
            sys.exit(f"--smoke-tasks needs an OUT starting with 'smoke-' (got {run.name})")
        held = [t for t in smoke if t in split["heldout"]]
        if held:
            sys.exit(f"smoke tasks must not be held-out tasks: {held}")
        bad = [t for t in smoke if t not in split["train"]]
        if bad:
            sys.exit(f"smoke tasks not in split.json train: {bad}")
        # one iteration's eval must not end the loop before ADB and the evolve agent run
        a.target_pass_rate = 1.01
    if a.mode == "split":
        search = smoke or split["train"]
    elif a.task_dir.is_dir():
        search = sorted(p.name for p in a.task_dir.iterdir() if p.is_dir())
    else:
        search = []
        print(f"[warn] task dir {a.task_dir} missing (run common/prepare_tb21_tasks.sh)", file=sys.stderr)
    cfg = build_config(a)
    meta = {
        "mode": a.mode, "run_dir": str(run), "task_dir": str(a.task_dir), "search_dir": str(a.search_dir),
        "n_search_tasks": len(search), "n_heldout_tasks": len(split["heldout"]) if a.mode == "split" else 0,
        "split_source": split["source"] if a.mode == "split" else None,
        "iterations": a.iterations, "k": a.k, "concurrency": a.concurrency, "heldout_k": a.heldout_k,
        "timeout_multiplier": a.timeout_multiplier, "install": a.install, "agent_import": AGENTS[a.install],
        "solver": {"model": a.solver_model, "effort": a.solver_effort, "base_url": a.solver_base_url,
                   "api_type": a.solver_api_type, "key_var": a.solver_key_var, "drop_sampling": a.drop_sampling},
        "evolve": {"model": a.evolve_model, "effort": a.evolve_effort, "base_url": a.evolve_base_url,
                   "api_type": a.evolve_api_type, "key_var": a.evolve_key_var},
        "adb": {"model": a.adb_model, "effort": a.adb_effort or None, "base_url": a.adb_base_url,
                "api_type": a.adb_api_type or None, "key_var": a.adb_key_var, "concurrency": a.adb_concurrency},
        "agent_sandbox": agent_sandbox.mode_from_env(), "smoke_tasks": smoke,
        "ahe_commit": git_head(AHE), "harbor_commit": git_head(ROOT / "harbor-ljh"),
        "prepared": now(),
    }
    if a.dry_run:
        print("# run.json (not written)\n" + json.dumps(meta, indent=1))
        print("# config.yaml (not written)\n" + yaml.safe_dump(cfg, sort_keys=False))
        return
    if run.exists():
        sys.exit(f"{run} exists; use a new OUT (resume: RESUME_FROM=N with the same OUT skips prepare)")
    run.mkdir(parents=True)
    (run / "tmp").mkdir()
    if a.mode == "split":
        a.search_dir.mkdir()
        for name in search:
            src = a.task_dir / name
            if not src.is_dir():
                sys.exit(f"missing task {src}")
            (a.search_dir / name).symlink_to(src)
    (run / "run.json").write_text(json.dumps(meta, indent=1))
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"prepared {run} (mode={a.mode}, {len(search)} search tasks, agent_sandbox={meta['agent_sandbox']})")


# ---------------------------------------------------------------- patching

ALLOW_MISSING_KEYS = False


def key_from(var: str) -> str:
    v = os.environ.get(var, "")
    if not v and ALLOW_MISSING_KEYS:
        return "unset-placeholder"
    if not v:
        sys.exit(f"env var {var} is empty; export it in the launching shell (value is never printed)")
    return v


def import_evolve():
    if (AHE / ".env").exists():
        # evolve.py:39 load_dotenv(override=True) would replace our environment with unknown values
        sys.exit(f"{AHE}/.env exists; refusing (it would override the environment). Move it away.")
    stash = {k: os.environ.pop(k) for k in _BANNER_SECRET if k in os.environ}
    sys.path.insert(0, str(AHE))
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import evolve  # noqa: PLC0415
    finally:
        os.environ.update(stash)
    return evolve


def sandbox_mode(meta: dict) -> str:
    """AGENT_SANDBOX of this process; must equal the mode recorded in run.json at prepare."""
    env = agent_sandbox.mode_from_env()
    rec = meta.get("agent_sandbox")
    if rec is None:
        print(f"[ahe-evo] run.json has no agent_sandbox (prepared before 2026-11-16); using AGENT_SANDBOX={env}",
              file=sys.stderr)
    elif rec != env:
        sys.exit(f"AGENT_SANDBOX={env} but run.json says {rec}; use the recorded mode or a new OUT")
    return env


def patch_evolve(evolve, meta: dict, run: Path):
    solver_key = key_from(meta["solver"]["key_var"])
    evolve_key = key_from(meta["evolve"]["key_var"])
    adb_key = key_from(meta["adb"]["key_var"])
    os.environ["LLM_API_KEY"] = solver_key          # harbor subprocess inherits (launch_harbor copies os.environ)
    os.environ["AHE_HOME"] = str(AHE)               # ADB bootstrap.py finds agents/evolve_agent/tools
    evolve.EXPERIMENTS_DIR = run
    # evolve.py commits in the workspace git repo (init_workspace, git_tag_and_commit; the evolve agent too);
    # lab has no global git identity, so give this process tree one (env only, no git config is written)
    for k, v in (("GIT_AUTHOR_NAME", "ahe-evo"), ("GIT_AUTHOR_EMAIL", "ahe-evo@localhost"),
                 ("GIT_COMMITTER_NAME", "ahe-evo"), ("GIT_COMMITTER_EMAIL", "ahe-evo@localhost")):
        os.environ.setdefault(k, v)
    sys.path.insert(0, str(HERE))
    import scrub_env  # noqa: PLC0415
    scrub_env.patch()                               # evolve agent's shell tool gets no *KEY*/*TOKEN* vars

    exp = run / "experiment"
    mode = sandbox_mode(meta)
    if mode == "bwrap":
        print(f"[ahe-evo] agent sandbox: bwrap ({agent_sandbox.preflight()})", file=sys.stderr)
    agent_sandbox.patch(mode, protected=[exp / "evolve_agent", exp / "config_snapshot.yaml"])
    if mode == "bwrap":
        real_subprocess = subprocess

        def run_git_sandboxed(args, *a, **kw):
            if isinstance(args, (list, tuple)) and args and args[0] == "git":
                args = agent_sandbox.host_git_argv(list(args), kw.get("cwd"), exp,
                                                   protected=[exp / "evolve_agent", exp / "config_snapshot.yaml"])
                if args[0] != "git":
                    kw["env"] = scrub_env._clean(kw.get("env") or os.environ)
            return real_subprocess.run(args, *a, **kw)
        shim = types.ModuleType("subprocess")
        shim.__dict__.update(real_subprocess.__dict__)
        shim.run = run_git_sandboxed
        evolve.subprocess = shim                    # evolve.py's git calls in experiment/ run in bwrap
        real_shutil = shutil

        def copytree_no_follow(src, dst, *a, **kw):
            # evolve.py snapshots workspace/ into runs/iteration_N/input/workspace (agent-readable) with
            # copytree's default symlinks=False, which would copy the target of a planted symlink
            if str(Path(src).resolve()).startswith(str(exp.resolve()) + os.sep):
                kw.setdefault("symlinks", True)
            return real_shutil.copytree(src, dst, *a, **kw)
        shutil_shim = types.ModuleType("shutil")
        shutil_shim.__dict__.update(real_shutil.__dict__)
        shutil_shim.copytree = copytree_no_follow
        evolve.shutil = shutil_shim

    orig_cmd = evolve._build_harbor_cmd

    def build_harbor_cmd(*args, **kw):
        cmd = orig_cmd(*args, **kw)
        i = cmd.index("agents.harbor_nexau:PinnedNexAU")
        cmd[i] = meta["agent_import"]
        cmd.append("--no-delete")
        if meta.get("timeout_multiplier"):
            cmd += ["--timeout-multiplier", str(meta["timeout_multiplier"])]
        return cmd
    evolve._build_harbor_cmd = build_harbor_cmd

    orig_evolve = evolve.run_evolve_agent

    def run_evolve_agent(*args, **kw):
        os.environ["LLM_API_KEY"] = evolve_key
        try:
            return orig_evolve(*args, **kw)
        finally:
            os.environ["LLM_API_KEY"] = solver_key
            if mode == "bwrap":
                bad = agent_sandbox.escaping_symlinks(exp, exp, protected=[exp / "evolve_agent"])
                if bad:
                    (run / "sandbox_violations.json").write_text(json.dumps({"time": now(), "symlinks": bad}, indent=1))
                    sys.exit(f"evolve agent left {len(bad)} symlink(s) pointing outside its sandbox; "
                             f"see {run / 'sandbox_violations.json'}. Stopping the loop.")
    evolve.run_evolve_agent = run_evolve_agent

    adb = meta["adb"]
    adb_home = run / "adb_home"
    if adb["effort"]:
        cfg = adb_home / ".adb" / "adb_cli_config.json"
        if not cfg.exists():
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps({"llm": {"reasoning": {"effort": adb["effort"]}}}))  # no key, no model
    orig_adb = evolve._invoke_adb_ask_once

    def invoke_adb(cmd, env, timeout):
        env = dict(env)
        env.update(QA_API_KEY=adb_key, QA_MODEL_NAME=adb["model"], QA_BASE_URL=adb["base_url"])
        env["PYTHONPATH"] = os.pathsep.join(x for x in (str(HERE / "adb_shim"), env.get("PYTHONPATH")) if x)
        if adb["api_type"]:
            env["LLM_API_TYPE"] = adb["api_type"]
        if adb["effort"]:
            env["HOME"] = str(adb_home)
        env.update(AGENT_SANDBOX=mode, AGENT_SANDBOX_RO="", AGENT_SANDBOX_RW="", AGENT_SANDBOX_PROTECTED="")
        if mode == "bwrap":                         # adb_shim/sitecustomize.py applies agent_sandbox.patch()
            (run / "adb_work").mkdir(exist_ok=True)
            env.update(AGENT_SANDBOX_RO=str(exp / "runs"), SANDBOX_WORK_DIR=str(run / "adb_work"))
        return orig_adb(cmd, env, timeout)
    evolve._invoke_adb_ask_once = invoke_adb

    orig_create = evolve.create_experiment_dir

    def create_experiment_dir(*args, **kw):
        exp_dir = orig_create(*args, **kw)
        p = exp_dir / "evolve_agent" / "evolve_agent.yaml"
        y = yaml.safe_load(p.read_text())
        kept = [t for t in y.get("tools", []) if t.get("name") not in WEB_TOOLS]
        changed = len(kept) != len(y.get("tools", []))
        if changed:
            y["tools"] = kept
            print(f"[ahe-evo] removed {WEB_TOOLS} from {p.relative_to(run)}")
        if mode == "bwrap":                         # default temp_dir is the host's /tmp/nexau_tool_outputs
            for m in y.get("middlewares", []):
                if str(m.get("import", "")).endswith(":LongToolOutputMiddleware"):
                    m.setdefault("params", {})["temp_dir"] = agent_sandbox.tool_outputs_dir()
                    changed = True
        if changed:
            p.write_text(yaml.dump(y, default_flow_style=False, allow_unicode=True))
        return exp_dir
    evolve.create_experiment_dir = create_experiment_dir

    if meta["solver"]["drop_sampling"]:
        orig_patch = evolve.apply_code_agent_patch

        def apply_code_agent_patch(workspace_dir, fname, patch):
            orig_patch(workspace_dir, fname, patch)
            p = Path(workspace_dir) / fname
            y = yaml.safe_load(p.read_text())
            for k in ("temperature", "top_p"):
                y.get("llm_config", {}).pop(k, None)
            p.write_text(yaml.dump(y, default_flow_style=False, allow_unicode=True))
        evolve.apply_code_agent_patch = apply_code_agent_patch


def load_meta(run: Path) -> dict:
    return json.loads((run / "run.json").read_text())


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------- check / run

def cmd_check(a):
    global ALLOW_MISSING_KEYS
    ALLOW_MISSING_KEYS = a.allow_missing_keys
    run = Path(a.run_dir).resolve()
    meta = load_meta(run)
    evolve = import_evolve()
    patch_evolve(evolve, meta, run)
    cfg = evolve.load_config(str(run / "config.yaml"))
    print("config keys:", sorted(cfg))
    blob = json.dumps(cfg)
    for var in {meta["solver"]["key_var"], meta["evolve"]["key_var"], meta["adb"]["key_var"]}:
        if os.environ.get(var):
            assert os.environ[var] not in blob, f"value of {var} found in resolved config"
    cmd = evolve._build_harbor_cmd(cfg, run / "experiment" / "workspace", "code_agent.yaml",
                                   run / "experiment" / "runs" / "iteration_001" / "input" / "benchmark")
    print("harbor cmd:", " ".join(cmd))
    print("evolve llm:", evolve.get_llm_config(cfg, role="evolve")["model"],
          "| agent llm:", evolve.get_llm_config(cfg, role="agent")["model"])
    import nexau  # noqa: F401,PLC0415
    from nexau import Agent  # noqa: F401,PLC0415
    import harbor.environments.docker.docker  # noqa: F401,PLC0415
    sys.path[:0] = [str(AHE_RUN), str(HERE)]
    import ahe_evo_agent  # noqa: PLC0415
    print("agent sandbox:", agent_sandbox._STATE["mode"])
    if agent_sandbox._STATE["mode"] == "bwrap":
        print("evolve shell:", agent_sandbox.describe(run / "experiment"))
    print("agent install template:", ahe_evo_agent.EvoPinnedNexAU.__dict__["_install_agent_template_path"].fget(None))
    print("adb:", evolve._find_adb())
    print("check ok (no model call, no container)")


def cmd_run(a):
    run = Path(a.run_dir).resolve()
    meta = load_meta(run)
    if meta["mode"] == "split" and (run / "heldout").exists():
        sys.exit("held-out results already exist in this run; the evolve loop must not run alongside them")
    (run / "loop.pid").write_text(str(os.getpid()))
    exit_path = run / "loop_exit.json"
    if exit_path.exists():
        exit_path.rename(run / f"loop_exit.{dt.datetime.now():%Y%m%d-%H%M%S}.json")
    evolve = import_evolve()
    patch_evolve(evolve, meta, run)
    cfg = evolve.load_config(str(run / "config.yaml"))
    status = "error"
    try:
        evolve.run_single_experiment(config=cfg, config_path=str(run / "config.yaml"),
                                     experiment_name="experiment", start_iteration=a.start_iteration)
        status = "ok"
    finally:
        exit_path.write_text(json.dumps({"status": status, "finished": now(), "pid": os.getpid(),
                                         "start_iteration": a.start_iteration,
                                         "agent_sandbox": agent_sandbox._STATE["mode"]}))


# ---------------------------------------------------------------- posteval

def harbor_eval(meta, run: Path, ws_src: Path, task_dir: Path, k: int, out: Path):
    if (out / "done.json").exists():
        print(f"[posteval] skip {out.relative_to(run)} (done)")
        return
    if out.exists():
        out = out.with_name(out.name + f".retry-{dt.datetime.now():%Y%m%d-%H%M%S}")
    (out / "jobs").mkdir(parents=True)
    # symlinks=True: a symlink in the harness must not pull outside files (e.g. task dirs) into the copy
    shutil.copytree(ws_src, out / "workspace", ignore=shutil.ignore_patterns(".git", "__pycache__"), symlinks=True)
    cmd = ["nice", "-n", "10", str(HERE / ".venv" / "bin" / "harbor"), "run", "--env", "docker",
           "--model", meta["solver"]["model"], "--n-concurrent", str(meta["concurrency"]),
           "--ak", f"config_path={out / 'workspace' / 'code_agent.yaml'}",
           "--agent-import-path", meta["agent_import"], "-k", str(k), "-p", str(task_dir),
           "--jobs-dir", str(out / "jobs"), "--no-delete"]
    if meta.get("timeout_multiplier"):
        cmd += ["--timeout-multiplier", str(meta["timeout_multiplier"])]
    env = dict(os.environ, LLM_API_KEY=key_from(meta["solver"]["key_var"]),
               LLM_BASE_URL=meta["solver"]["base_url"], LLM_MODEL=meta["solver"]["model"],
               PYTHONPATH=os.pathsep.join([str(AHE), str(AHE_RUN), str(HERE)]), USE_BP_E2B="False")
    (out / "meta.json").write_text(json.dumps({"workspace_src": str(ws_src), "task_dir": str(task_dir),
                                               "k": k, "cmd": cmd, "started": now()}, indent=1))
    print("[posteval]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    (out / "done.json").write_text(json.dumps({"returncode": r.returncode, "finished": now()}))


def _workspace_sha256(ws_src: Path) -> str:
    """Compute a deterministic SHA-256 hash of a workspace tree, ignoring .git and __pycache__."""
    h = hashlib.sha256()
    root = ws_src.resolve()
    skip = {".git", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        cur = Path(dirpath)
        for name in sorted(filenames):
            if name in skip:
                continue
            fp = cur / name
            rel = fp.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            if fp.is_symlink():
                h.update(b"L")
                h.update(os.readlink(fp).encode("utf-8"))
            else:
                h.update(b"F")
                h.update(fp.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def cmd_posteval(a):
    run = Path(a.run_dir).resolve()
    meta = load_meta(run)
    if meta.get("smoke_tasks"):
        sys.exit("smoke run: posteval is refused (smoke runs never touch the held-out tasks)")
    exp = run / "experiment"
    ex = run / "loop_exit.json"
    pid = int((run / "loop.pid").read_text()) if (run / "loop.pid").exists() else None
    if not ex.exists() or (pid and pid_alive(pid)):
        sys.exit("evolve loop has not exited (loop_exit.json missing or loop pid alive); refusing")
    labels = {}
    for d in sorted((exp / "runs").glob("iteration_*/input/workspace")):
        labels[d.parent.parent.name] = d
    labels["final"] = exp / "workspace"
    if a.labels:
        labels = {k: v for k, v in labels.items() if k in a.labels.split(",")}
    if a.set == "heldout":
        if meta["mode"] != "split":
            sys.exit("--set heldout needs MODE=split")
        split = json.loads(SPLIT_FILE.read_text())
        hdir = run / "tasks-heldout"
        if not hdir.exists():
            hdir.mkdir()
            for name in split["heldout"]:
                (hdir / name).symlink_to(Path(meta["task_dir"]) / name)
        dedup = not getattr(a, "no_dedup_heldout", False)
        seen_hashes: dict[str, tuple[str, Path]] = {}
        for label, ws in labels.items():
            out = run / "heldout" / label
            ws_hash = _workspace_sha256(ws) if dedup else None
            if dedup and ws_hash in seen_hashes:
                src_label, src_out = seen_hashes[ws_hash]
                if not (out / "done.json").exists():
                    if out.exists():
                        out = out.with_name(out.name + f".retry-{dt.datetime.now():%Y%m%d-%H%M%S}")
                    out.mkdir(parents=True)
                    (out / "jobs").symlink_to((src_out / "jobs").resolve())
                    (out / "meta.json").write_text(json.dumps({
                        "workspace_src": str(ws), "task_dir": str(hdir), "k": meta["heldout_k"],
                        "reused_from": src_label, "workspace_sha256": ws_hash, "started": now(),
                    }, indent=1))
                    (out / "done.json").write_text(json.dumps({
                        "returncode": 0, "reused_from": src_label, "workspace_sha256": ws_hash, "finished": now(),
                    }))
                print(f"[posteval] reuse heldout {label} <- {src_label} (sha256={ws_hash[:12]})", flush=True)
                continue
            harbor_eval(meta, run, ws, hdir, meta["heldout_k"], out)
            done_fp = out / "done.json"
            if dedup and ws_hash and done_fp.is_file() and (out / "jobs").is_dir():
                try:
                    done_data = json.loads(done_fp.read_text())
                except (OSError, json.JSONDecodeError):
                    done_data = {}
                if done_data.get("returncode") == 0:
                    seen_hashes[ws_hash] = (label, out)
    else:
        for label in (a.labels.split(",") if a.labels else ["final"]):
            harbor_eval(meta, run, labels[label], Path(meta["search_dir"]), meta["k"], run / "final_eval" / label)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--run-dir", required=True)
    pp.add_argument("--mode", choices=("full", "split"), required=True)
    pp.add_argument("--task-dir", required=True)
    pp.add_argument("--iterations", type=int, default=10)
    pp.add_argument("--target-pass-rate", type=float, default=0.95)
    pp.add_argument("--k", type=int, default=2)
    pp.add_argument("--concurrency", type=int, required=True)
    pp.add_argument("--heldout-k", type=int, default=1)
    pp.add_argument("--timeout-multiplier", type=float, default=None)
    pp.add_argument("--install", choices=tuple(AGENTS), default="local")
    pp.add_argument("--drop-sampling", action="store_true")
    for role in ("solver", "evolve"):
        pp.add_argument(f"--{role}-model", required=True)
        pp.add_argument(f"--{role}-effort", required=True)
        pp.add_argument(f"--{role}-base-url", required=True)
        pp.add_argument(f"--{role}-key-var", required=True)
        pp.add_argument(f"--{role}-api-type", default="openai_responses")
    pp.add_argument("--adb-model", required=True)
    pp.add_argument("--adb-effort", default="")
    pp.add_argument("--adb-base-url", required=True)
    pp.add_argument("--adb-key-var", required=True)
    pp.add_argument("--adb-api-type", default="")
    pp.add_argument("--adb-concurrency", type=int, default=16)
    pp.add_argument("--smoke-tasks", default=None, help="comma list of train tasks; MODE=split, OUT smoke-*")
    pp.add_argument("--dry-run", action="store_true")
    pc = sub.add_parser("check")
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--allow-missing-keys", action="store_true", help="placeholder keys (static check only)")
    pr = sub.add_parser("run")
    pr.add_argument("--run-dir", required=True)
    pr.add_argument("--start-iteration", type=int, default=1)
    pe = sub.add_parser("posteval")
    pe.add_argument("--run-dir", required=True)
    pe.add_argument("--set", choices=("heldout", "search"), required=True)
    pe.add_argument("--labels", default="", help="comma list, e.g. iteration_001,final")
    pe.add_argument("--no-dedup-heldout", action="store_true",
                    help="Disable SHA-256 content-hash deduplication for identical held-out workspaces")
    a = p.parse_args()
    {"prepare": cmd_prepare, "check": cmd_check, "run": cmd_run, "posteval": cmd_posteval}[a.cmd](a)


if __name__ == "__main__":
    main()
