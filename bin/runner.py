#!/usr/bin/env python3
"""Download, configure, run, and snapshot 4 harness self-improvement methods on TB2.1 across Gemini 4 & Claude 5 models."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

KIT_DIR = Path(__file__).resolve().parents[1]
BIN_DIR = KIT_DIR / "bin"
sys.path.insert(0, str(BIN_DIR))

import smoke_check  # noqa: E402
from harbor_scoring import harbor_task_id, score_harbor_trials  # noqa: E402,F401

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
ANTHROPIC_OPENAI_BASE = "https://api.anthropic.com/v1/"

DEFAULT_CORE_MODELS = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "gemini-4-hydrogen",
]
DEFAULT_CORE_MODELS_3 = DEFAULT_CORE_MODELS
DEFAULT_GEMINI_MODELS = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
]
DEFAULT_CLAUDE_MODELS = [
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
]
DEFAULT_MULTI_MODELS = DEFAULT_CORE_MODELS

FRAMEWORK_META: dict[str, dict[str, Any]] = {
    "meta-harness": {
        "repo": "https://github.com/stanford-iris-lab/meta-harness.git",
        "docker": True,
        "rsi": "External optimizer",
        "keys": "Docker + Gemini 4 or Claude 5 (unified pure-Python litellm proposer; optional claude CLI)",
        "venue": "Stanford IRIS, COLM 2026 (1.9k*)",
        "benchmark": "Terminal-Bench 2.1 (Harbor, aligned split)",
        "evolves": "Full Python harness file (agents/*.py subclassing Terminus2)",
    },
    "pluginrsi": {
        "repo": "https://github.com/syr-cn/PluginRSI.git",
        "docker": True,
        "rsi": "External optimizer",
        "keys": "Docker + Gemini 4 or Claude 5 (OpenAI-compat)",
        "venue": "PluginRSI 2026 (arXiv:2609.32423)",
        "benchmark": "Terminal-Bench 2.1 (Harbor, aligned split)",
        "evolves": "Modular plugin library (tools/skills/memory/role/workflow)",
    },
    "modularrsi": {
        "repo": "https://github.com/IQuestLab/ModularRSI.git",
        "docker": True,
        "rsi": "Modular Harness RSI",
        "keys": "Docker + Gemini 4 or Claude 5 (OpenAI-compat)",
        "venue": "IQuestLab 2026 (arXiv:2609.14857)",
        "benchmark": "Terminal-Bench 2.1 (Harbor, aligned split)",
        "evolves": "5-slot modular harness (gen_0..N/modules/ + archive.json)",
    },
    "ahe": {
        "repo": "https://github.com/china-qijizhifeng/agentic-harness-engineering.git",
        "docker": True,
        "rsi": "Observability-driven RSI",
        "keys": "Docker (local Harbor via ahe-evo-run + bwrap) + OpenAI-compat LLM",
        "venue": "AHE 2026 (arXiv:2604.25850)",
        "benchmark": "Terminal-Bench 2.1 (Harbor, aligned split)",
        "evolves": "7 git-tracked NexAU workspace components (prompt/tools/mw/skills/memory)",
    },
}

CORE_HARNESS_ALL = ["meta-harness", "pluginrsi", "modularrsi", "ahe"]
ALL_FRAMEWORKS = list(FRAMEWORK_META.keys())
DEFAULT_SPLIT_PATH = KIT_DIR / "tb21_split.json"


@dataclass
class ModelSpec:
    """Resolved proposer + solver model pair for one sweep entry."""
    raw: str
    slug: str
    proposer_model: str
    proposer_provider: str  # gemini | anthropic | custom
    solver_model: str
    solver_provider: str    # gemini | anthropic | custom

    def api_for(self, provider: str, cfg: dict[str, str]) -> tuple[str, str]:
        if provider == "custom" and cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL"):
            return cfg["CUSTOM_API_KEY"], cfg["CUSTOM_BASE_URL"]
        if provider == "gemini":
            key = cfg.get("GEMINI_API_KEY", "")
            if not key and cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL"):
                return cfg["CUSTOM_API_KEY"], cfg["CUSTOM_BASE_URL"]
            if not key:
                raise RuntimeError(f"GEMINI_API_KEY is required for model '{self.raw}'")
            return key, GEMINI_OPENAI_BASE
        if provider == "anthropic":
            key = cfg.get("ANTHROPIC_API_KEY", "")
            if not key and cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL"):
                return cfg["CUSTOM_API_KEY"], cfg["CUSTOM_BASE_URL"]
            if not key:
                raise RuntimeError(f"ANTHROPIC_API_KEY is required for model '{self.raw}'")
            return key, ANTHROPIC_OPENAI_BASE
        raise RuntimeError(f"Unsupported provider '{provider}' for model '{self.raw}'")

    def litellm_id(self, role: str) -> str:
        model = self.proposer_model if role == "proposer" else self.solver_model
        prov = self.proposer_provider if role == "proposer" else self.solver_provider
        if "/" in model:
            return model
        if prov == "gemini":
            return f"gemini/{model}"
        if prov == "anthropic":
            return f"anthropic/{model}"
        return f"openai/{model}"


def custom_gateway_active(cfg: dict[str, str]) -> bool:
    if not (cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL")):
        return False
    if cfg.get("USE_CUSTOM_GATEWAY", "").strip().lower() in ("1", "true", "yes"):
        return True
    return cfg.get("PROVIDER", "").strip().lower() == "custom"


def infer_provider(model_name: str, cfg: dict[str, str]) -> str:
    if custom_gateway_active(cfg):
        return "custom"
    low = model_name.lower()
    if low.startswith(("gemini/", "gemini-", "models/gemini")):
        if cfg.get("GEMINI_API_KEY") or not (cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL")):
            return "gemini"
        return "custom"
    if low.startswith(("anthropic/", "claude-")):
        if cfg.get("ANTHROPIC_API_KEY") or not (cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL")):
            return "anthropic"
        return "custom"
    if cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL"):
        return "custom"
    return "gemini" if cfg.get("GEMINI_API_KEY") else "anthropic"


def strip_provider_prefix(model_name: str) -> str:
    for pfx in ("gemini/", "anthropic/", "openai/", "models/"):
        if model_name.startswith(pfx):
            return model_name[len(pfx):]
    return model_name


def slugify_model(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")[:36]


def parse_model_specs(cfg: dict[str, str], cli_models: str | None = None) -> list[ModelSpec]:
    raw_csv = (cli_models or cfg.get("MODELS", "")).strip()
    if not raw_csv:
        # Backward-compatible fallback using single proposer/solver config
        prov = cfg.get("PROVIDER", "both")
        has_g = bool(cfg.get("GEMINI_API_KEY")) and prov in ("gemini", "both")
        has_a = bool(cfg.get("ANTHROPIC_API_KEY")) and prov in ("anthropic", "both")
        if has_g and has_a:
            raw_csv = ",".join(DEFAULT_MULTI_MODELS)
        elif has_g:
            raw_csv = ",".join(DEFAULT_GEMINI_MODELS)
        elif has_a:
            raw_csv = ",".join(DEFAULT_CLAUDE_MODELS)
        else:
            raw_csv = "gemini-4-neon"

    same_solver = cfg.get("SAME_SOLVER", "1").strip().lower() in ("1", "true", "yes")
    def_g_solver = cfg.get("GEMINI_SOLVER_MODEL", "gemini-4-hydrogen")
    def_a_solver = cfg.get("ANTHROPIC_SOLVER_MODEL", "claude-haiku-5-5")

    specs: list[ModelSpec] = []
    for tok in [t.strip() for t in raw_csv.split(",") if t.strip()]:
        if "@" in tok:
            p_raw, s_raw = tok.split("@", 1)
            p_prov = infer_provider(p_raw, cfg)
            s_prov = infer_provider(s_raw, cfg)
            p_mod = strip_provider_prefix(p_raw.strip())
            s_mod = strip_provider_prefix(s_raw.strip())
        else:
            p_prov = infer_provider(tok, cfg)
            p_mod = strip_provider_prefix(tok)
            if same_solver:
                s_prov, s_mod = p_prov, p_mod
            elif p_prov == "gemini":
                s_prov, s_mod = "gemini", strip_provider_prefix(def_g_solver)
            elif p_prov == "anthropic":
                s_prov, s_mod = "anthropic", strip_provider_prefix(def_a_solver)
            else:
                s_prov, s_mod = p_prov, p_mod
        specs.append(ModelSpec(
            raw=tok,
            slug=slugify_model(tok),
            proposer_model=p_mod,
            proposer_provider=p_prov,
            solver_model=s_mod,
            solver_provider=s_prov,
        ))
    return specs


def load_config(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.exists():
        return cfg
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def work_root(cfg: dict[str, str]) -> Path:
    wr = cfg.get("WORK_ROOT", "").strip()
    return Path(wr).expanduser().resolve() if wr else (KIT_DIR / "work").resolve()


# Smoke test: 1 round on 2 train tasks, 1 held-out task. Train ids chosen from lab runs: train tasks where the seed
# solver failed (cancel-async-tasks: Haiku 1/2 pass, DeepSeek 3/6 pass, median 114-163 s; chess-best-move: DeepSeek
# 4/6 pass, median 747 s), so PluginRSI has failures to fix, ModularRSI reflects and AHE evolves.
SMOKE_TRAIN_IDS = "cancel-async-tasks,chess-best-move"
SMOKE_FRAMEWORKS = ["pluginrsi", "modularrsi", "ahe", "meta-harness"]


def smoke_settings(cfg: dict[str, str], env: dict[str, str]) -> dict[str, str]:
    """Config for `smoke`: the user's config plus forced 1-round settings.

    SMOKE_TRAIN_IDS and SMOKE_WORK_ROOT: environment first, then the config file, then the default
    (SMOKE_TRAIN_IDS above; <kit>/work-smoke). WORK_ROOT of the config is the full run's dir and is ignored.
    SMOKE_MODULARRSI_REFLECT_EVERY (same rule; default = number of smoke train ids) sets MODULARRSI_REFLECT_EVERY, so
    ModularRSI runs 1 epoch (ceil(iters * reflect_every / tasks)) instead of 5 with the full run's 10.
    SMOKE_MODULARRSI_MODULE (same rule; default: MODULARRSI_MODULE of the config) sets MODULARRSI_MODULE, e.g. one
    slot (agent_loop) for a cheaper check of the editor on train tasks the model fails.
    SMOKE_FRESH=1 (not with SKIP_DONE=1): ModularRSI and AHE move a previous smoke's output dirs aside
    (move_aside_previous) instead of resuming from them.
    """
    out = dict(cfg)
    out["SMOKE_FRESH"] = "0" if cfg.get("SKIP_DONE", "").strip() == "1" else "1"
    pick = lambda k, default: (env.get(k, "").strip() or cfg.get(k, "").strip() or default)  # noqa: E731
    out.update({
        "ITERATIONS": "1", "MAX_RUN_SECONDS": "0", "ALIGNED_HELDOUT_TASKS": "1", "AHE_TARGET_PASS_RATE": "1.01",
        "ALIGNED_TRAIN_IDS": pick("SMOKE_TRAIN_IDS", SMOKE_TRAIN_IDS),
        "WORK_ROOT": pick("SMOKE_WORK_ROOT", str(KIT_DIR / "work-smoke")),
    })
    n_ids = len([t for t in out["ALIGNED_TRAIN_IDS"].split(",") if t.strip()])
    out["MODULARRSI_REFLECT_EVERY"] = pick("SMOKE_MODULARRSI_REFLECT_EVERY", str(n_ids))
    out["MODULARRSI_MODULE"] = pick("SMOKE_MODULARRSI_MODULE", cfg.get("MODULARRSI_MODULE", "all"))
    return out


def offline_bundle_dir(cfg: dict[str, str]) -> Path | None:
    raw = cfg.get("OFFLINE_BUNDLE_DIR", "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
        return p if p.is_dir() else None
    default_p = KIT_DIR / "offline_bundle"
    return default_p if default_p.is_dir() else None


def _kill_proc_group(proc: subprocess.Popen[Any]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            proc.wait(timeout=5)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: int | None = None,
    capture_output: bool = False,
) -> int | tuple[int, str]:
    """Run command in its own process group so timeout kills the entire tree (not just direct child).

    timeout None or <= 0 means no limit.
    """
    if not timeout or timeout <= 0:
        timeout = None
    t_note = f"  (timeout={timeout}s)" if timeout else ""
    print(f"[cmd] {' '.join(cmd)}" + (f"  (cwd={cwd})" if cwd else "") + t_note)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
        text=True if capture_output else False,
    )
    try:
        if capture_output:
            out, _ = proc.communicate(timeout=timeout)
        else:
            out = ""
            proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        print(f"[timeout] Killing process group pid={proc.pid} after {timeout}s...")
        _kill_proc_group(proc)
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(cmd)}") from exc
    except KeyboardInterrupt:
        _kill_proc_group(proc)
        raise
    if check and proc.returncode != 0:
        tail = f"\n{out[-600:]}" if capture_output and out else ""
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}{tail}")
    return (proc.returncode, out) if capture_output else proc.returncode


def max_run_seconds(cfg: dict[str, str]) -> int | None:
    """Wall-clock limit for one run_cmd call. Default 0 = no limit.

    For Meta-Harness, PluginRSI and AHE one call wraps the whole multi-round search
    (and the AHE / Meta-Harness held-out step is one more call), so a non-zero value bounds the whole search.
    """
    raw = cfg.get("MAX_RUN_SECONDS", "0").strip()
    if not raw:
        return None
    val = int(raw)
    return val if val > 0 else None


def effective_pair_for(fw: str, spec: ModelSpec, cfg: dict[str, str]) -> tuple[str, str, str]:
    """Return actual (proposer_model, solver_model, display_slug) used by framework `fw`.

    With default `META_HARNESS_PROPOSER_BACKEND=litellm`, Meta-Harness supports any model symmetrically
    (Claude 5, Gemini 4, custom gateway). Only when `claude_cli` backend is explicitly selected does
    a non-Anthropic spec fall back to `ANTHROPIC_PROPOSER_MODEL`.
    """
    if fw == "meta-harness":
        backend = cfg.get("META_HARNESS_PROPOSER_BACKEND", "litellm").strip().lower() or "litellm"
        if backend == "claude_cli" and spec.proposer_provider != "anthropic":
            prop = strip_provider_prefix(cfg.get("ANTHROPIC_PROPOSER_MODEL", "claude-sonnet-5-5"))
            solv = spec.solver_model if "@" in spec.raw else spec.proposer_model
            disp = f"{prop}@{solv}"
            return prop, solv, re.sub(r"[^a-zA-Z0-9._@-]+", "_", disp).strip("_")[:56]
        return spec.proposer_model, spec.solver_model, spec.slug
    if fw == "modularrsi":
        return spec.proposer_model, spec.proposer_model, spec.slug
    return spec.proposer_model, spec.solver_model, spec.slug


def detect_docker_host(cfg: dict[str, str]) -> str | None:
    """Detect Docker socket cleanly on both standard Debian Linux (/var/run/docker.sock) and rootless Docker."""
    explicit = cfg.get("DOCKER_HOST", "").strip() or os.environ.get("DOCKER_HOST", "").strip()
    if explicit:
        return explicit
    std_sock = Path("/var/run/docker.sock")
    if std_sock.exists():
        return f"unix://{std_sock}"
    rootless_sock = Path(f"/run/user/{os.getuid()}/docker.sock")
    if rootless_sock.exists():
        return f"unix://{rootless_sock}"
    return None


def base_api_env(cfg: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    dhost = detect_docker_host(cfg)
    if dhost:
        env["DOCKER_HOST"] = dhost
    if cfg.get("GEMINI_API_KEY"):
        env["GEMINI_API_KEY"] = cfg["GEMINI_API_KEY"]
        env["GOOGLE_API_KEY"] = cfg["GEMINI_API_KEY"]
    if cfg.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = cfg["ANTHROPIC_API_KEY"]
    if custom_gateway_active(cfg):
        env["OPENAI_API_KEY"] = cfg["CUSTOM_API_KEY"]
        env["OPENAI_BASE_URL"] = cfg["CUSTOM_BASE_URL"]
        env["OPENAI_API_BASE"] = cfg["CUSTOM_BASE_URL"]
        env["LITELLM_API_BASE"] = cfg["CUSTOM_BASE_URL"]
        if cfg.get("CUSTOM_ANTHROPIC_BASE_URL"):
            env["ANTHROPIC_BASE_URL"] = cfg["CUSTOM_ANTHROPIC_BASE_URL"]
            env.setdefault("ANTHROPIC_API_KEY", cfg["CUSTOM_API_KEY"])
    return env


def ensure_venv(venv_dir: Path) -> Path:
    """Create the venv with `python -m venv`. Debian/Ubuntu without the python3-venv package leave a venv
    with no pip; then fall back to `uv venv --seed` (same interpreter), which also repairs such a venv."""
    py = venv_dir / "bin" / "python"
    venv_rc: int | None = None
    if not py.exists():
        venv_rc = run_cmd([sys.executable, "-m", "venv", str(venv_dir)], check=False)
    if not (venv_dir / "bin" / "pip").exists():
        uv = shutil.which("uv")
        if not uv:
            if venv_rc is None:  # dir left by an earlier failed attempt: run venv again (no --clear) to get its rc
                venv_rc = run_cmd([sys.executable, "-m", "venv", str(venv_dir)], check=False)
            if (venv_dir / "bin" / "pip").exists():
                return py
            raise RuntimeError(f"`{sys.executable} -m venv {venv_dir}` (rc={venv_rc}) gave no pip, and `uv` is not installed. "
                               "Fix one of: install the python3-venv package (Debian/Ubuntu: sudo apt install python3-venv), "
                               "or install uv (https://docs.astral.sh/uv/); then run the download again.")
        print(f"[venv] `python -m venv` gave no pip (python3-venv missing?); using `uv venv --seed` for {venv_dir}")
        run_cmd([uv, "venv", "--seed", "--allow-existing", "--python", sys.executable, str(venv_dir)])
    return py


def list_frameworks() -> int:
    print("=" * 100)
    print("  Mai RSI Bloat Kit v6 — Aligned 4-Framework Agent-Harness Suite (TB2.1 / Harbor + generic-git)")
    print("=" * 100)
    print(f"\n{'ID':14s} {'Docker':6s} {'Type':24s} {'Venue':30s} {'What Evolves'}")
    print("-" * 100)
    for fw in CORE_HARNESS_ALL:
        m = FRAMEWORK_META[fw]
        dk = "YES" if m["docker"] else "no"
        print(f"{fw:14s} {dk:6s} {m['rsi']:24s} {m['venue']:30s} {m['evolves']}")
        print(f"{'':14s} {'':6s} {'':24s} Keys: {m['keys']} | Task: {m['benchmark']}")
    print("-" * 100)
    print("All 4 frameworks run strictly on Terminal-Bench 2.1 (Harbor + Docker) using the same tb21_split.json:")
    print(f"  Aligned Core 4 : {','.join(CORE_HARNESS_ALL)}  x  {','.join(DEFAULT_CORE_MODELS)}")
    print("  Generic scan   : ./rsi_kit.sh scan generic-git <repo_dir> [name]")
    return 0


def check_env(cfg: dict[str, str], cli_models: str | None = None) -> int:
    print("=== Environment & Live Model Check (TB2.1-Only 4-Framework Suite) ===")
    ok = True
    for tool in ("python3", "git", "docker"):
        p = shutil.which(tool)
        print(f"  {tool:10s}: {'OK -> ' + p if p else 'MISSING (required for TB2.1 Harbor containers)'}")
        if not p:
            ok = False
    fws = [x.strip() for x in cfg.get("FRAMEWORKS", ",".join(CORE_HARNESS_ALL)).split(",") if x.strip()]
    uv_p = shutil.which("uv")
    if "meta-harness" in fws:
        # Upstream run_eval.sh and validate_candidate call `uv run` unconditionally.
        print(f"  {'uv':10s}: {'OK -> ' + uv_p if uv_p else 'MISSING (REQUIRED for meta-harness: upstream run_eval.sh / validate_candidate call `uv run`)'}")
        if not uv_p:
            ok = False
    else:
        print(f"  {'uv':10s}: {'OK -> ' + uv_p if uv_p else 'not found (optional; only meta-harness needs it)'}")
    cl_p = shutil.which("claude")
    print(f"  {'claude':10s}: {'OK -> ' + cl_p if cl_p else 'not found (optional; only META_HARNESS_PROPOSER_BACKEND=claude_cli needs it)'}")

    # Bundled packages need Python >= 3.12 (ModularRSI, nexau, harbor-ljh); Meta-Harness TB2 needs >=3.12,<3.13.
    # Every pip venv is created with the interpreter running this kit.
    py_ver = sys.version_info[:2]
    py_s = f"{py_ver[0]}.{py_ver[1]} ({sys.executable})"
    if py_ver < (3, 12):
        print(f"  {'python ver':10s}: FAIL {py_s} -- bundled packages need Python >= 3.12")
        ok = False
    elif py_ver >= (3, 13) and "meta-harness" in fws and not uv_p:
        print(f"  {'python ver':10s}: WARN {py_s} -- meta-harness needs exactly 3.12 when uv is absent (TB2 pyproject: >=3.12,<3.13)")
    else:
        note = " (meta-harness: `uv sync` must find or download a 3.12 interpreter)" if py_ver >= (3, 13) and "meta-harness" in fws else ""
        print(f"  {'python ver':10s}: OK {py_s}{note}")

    specs = parse_model_specs(cfg, cli_models)
    has_g = bool(cfg.get("GEMINI_API_KEY"))
    has_a = bool(cfg.get("ANTHROPIC_API_KEY"))
    has_c = bool(cfg.get("CUSTOM_API_KEY") and cfg.get("CUSTOM_BASE_URL"))
    tb21_dir = default_tb21_tasks_dir(cfg)
    print(f"  API keys  : GEMINI={'SET' if has_g else 'empty'} | ANTHROPIC={'SET' if has_a else 'empty'} | CUSTOM={'SET' if has_c else 'empty'}")
    print(f"  TB2.1 dir : {'OK -> ' + str(tb21_dir) if tb21_dir.is_dir() else 'MISSING -> ' + str(tb21_dir) + ' (set TB21_TASKS_DIR)'}")
    print(f"  Frameworks ({len(fws)}): {fws}")
    print(f"  Model sweep ({len(specs)}): {[f'{s.proposer_model}@{s.solver_model}' for s in specs]}")

    if not (has_g or has_a or has_c):
        print("  [ERR] No API key set in config.env. Run ./START.sh first.")
        ok = False
    mh_backend = cfg.get("META_HARNESS_PROPOSER_BACKEND", "litellm").strip().lower() or "litellm"
    if "meta-harness" in fws and mh_backend == "claude_cli":
        if not (has_a or has_c):
            print("  [ERR] meta-harness (claude_cli backend) requires ANTHROPIC_API_KEY (or CUSTOM_ANTHROPIC_BASE_URL + CUSTOM_API_KEY)")
            ok = False
        if not shutil.which("claude"):
            print("  [ERR] meta-harness (claude_cli backend) requires `claude` CLI in PATH")
            ok = False

    bundle = offline_bundle_dir(cfg)
    print(f"  Offline   : {'FOUND -> ' + str(bundle) if bundle else 'not present (will clone the repos from GitHub unless offline_bundle/ is supplied)'}")

    # Live model discovery & reachability check (fails check if a required API endpoint is unreachable)
    if has_g and not custom_gateway_active(cfg):
        try:
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
                headers={"x-goog-api-key": cfg["GEMINI_API_KEY"]},
            )
            with urllib.request.urlopen(req, timeout=12) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
                names = [m["name"].removeprefix("models/") for m in data.get("models", []) if "name" in m]
                g4 = [n for n in names if "gemini-4" in n or "gemini-3" in n or "gemini-2.5" in n]
                print(f"  Gemini API: OK (HTTP {r.status}) | {len(names)} models")
                if g4:
                    print(f"    Live Gemini 4/3/2.5 IDs: {', '.join(g4[:14])}")
        except Exception as e:
            print(f"  Gemini API: FAILED ({type(e).__name__}: {e})")
            if any(s.proposer_provider == "gemini" or s.solver_provider == "gemini" for s in specs):
                ok = False
    if has_a and not custom_gateway_active(cfg):
        try:
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/models?limit=100",
                headers={"x-api-key": cfg["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            )
            with urllib.request.urlopen(req, timeout=12) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
                names = [m["id"] for m in data.get("data", []) if "id" in m]
                c5 = [n for n in names if any(k in n for k in ("fable", "opus-5", "sonnet-5", "haiku-5", "opus-4", "sonnet-4"))]
                print(f"  Anthropic : OK (HTTP {r.status}) | {len(names)} models")
                if c5:
                    print(f"    Live Claude 5/4 IDs    : {', '.join(c5[:14])}")
        except Exception as e:
            print(f"  Anthropic : FAILED ({type(e).__name__}: {e})")
            if any(s.proposer_provider == "anthropic" or s.solver_provider == "anthropic" for s in specs) or "meta-harness" in fws:
                ok = False
    if has_c:
        try:
            url = cfg["CUSTOM_BASE_URL"].rstrip("/") + "/models"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {cfg['CUSTOM_API_KEY']}"})
            with urllib.request.urlopen(req, timeout=12) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
                names = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
                print(f"  Custom GW : OK (HTTP {r.status}) | {len(names)} models at {url}")
        except Exception as e:
            print(f"  Custom GW : FAILED ({type(e).__name__}: {e})")
            if custom_gateway_active(cfg):
                ok = False

    return 0 if ok else 1


def strip_task_package_section(toml_text: str) -> str:
    """Drop the [task] table (and [[task.*]] / [task.*] sub-tables) from a task.toml text.

    TB2.1 task.toml sets [task] name = "terminal-bench/<id>"; harbor then reports that name, and ModularRSI writes
    files named after it (online_evo.py:1426 `<step>_contrast_<task>.md`), which fails on the '/'. Without [task]
    harbor names the task after its directory (models/task/task.py:61-64), i.e. the bare id that the ModularRSI
    support manifest already uses. The [task] table is package metadata only (name, description, authors, keywords).
    """
    out, skip = [], False
    for ln in toml_text.splitlines(keepends=True):
        st = ln.strip()
        if st.startswith("["):
            hdr = st.strip("[]").strip()
            skip = hdr == "task" or hdr.startswith("task.")
        if not skip:
            out.append(ln)
    return "".join(out)


def _mh_target_sha256(tb2: Path, import_path: str) -> str | None:
    """Return SHA-256 hex digest of a Meta-Harness candidate module file, or None if missing."""
    mod_name = import_path.split(":", 1)[0].strip()
    if not mod_name:
        return None
    parts = mod_name.split(".")
    cand = tb2 / Path(*parts).with_suffix(".py")
    if not cand.is_file():
        init_cand = tb2 / Path(*parts) / "__init__.py"
        cand = init_cand if init_cand.is_file() else cand
    if not cand.is_file():
        return None
    return hashlib.sha256(cand.read_bytes()).hexdigest()


def ahe_prebaked_image_tag(prefix: str, task_id: str) -> str:
    return f"{prefix.rstrip('/')}/{task_id}:latest"


def rewrite_task_toml_docker_image(toml_text: str, image: str) -> str:
    """Set environment.docker_image in a task.toml text without altering other keys."""
    lines = toml_text.splitlines(keepends=True)
    out: list[str] = []
    in_env = False
    saw_env = False
    replaced = False
    for ln in lines:
        st = ln.strip()
        if st.startswith("["):
            if in_env and not replaced:
                out.append(f'docker_image = "{image}"\n')
                replaced = True
            hdr = st.strip("[]").strip()
            in_env = hdr == "environment"
            saw_env = saw_env or in_env
            out.append(ln)
            continue
        if in_env and re.match(r"^\s*docker_image\s*=", ln):
            out.append(f'docker_image = "{image}"\n')
            replaced = True
        else:
            out.append(ln)
    if in_env and not replaced:
        out.append(f'docker_image = "{image}"\n')
        replaced = True
    if not saw_env:
        if out and not out[-1].endswith("\n"):
            out.append("\n")
        out.append(f'\n[environment]\ndocker_image = "{image}"\n')
    return "".join(out)


def ahe_prebaked_tasks_dir(tb_dir: Path, wr: Path, prefix: str, task_ids: list[str]) -> Path:
    """Build a read-only-source copy of TB2.1 tasks whose task.toml points to pre-baked AHE images."""
    import tomllib
    slug = slugify_model(prefix)
    dst_root = wr / f"ahe_prebaked_{slug}"
    dst_root.mkdir(parents=True, exist_ok=True)
    for tid in task_ids:
        src = (tb_dir / tid).resolve()
        if not (src / "task.toml").is_file():
            continue
        dst = dst_root / tid
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=False)
        orig_text = (src / "task.toml").read_text()
        image = ahe_prebaked_image_tag(prefix, tid)
        new_text = rewrite_task_toml_docker_image(orig_text, image)
        orig_parsed = tomllib.loads(orig_text)
        new_parsed = tomllib.loads(new_text)
        expected = dict(orig_parsed)
        expected["environment"] = {**(orig_parsed.get("environment") or {}), "docker_image": image}
        if new_parsed != expected:
            raise ValueError(f"Could not rewrite [environment].docker_image in {src / 'task.toml'} cleanly")
        (dst / "task.toml").write_text(new_text)
    return dst_root


def copy_task_without_package_name(src: Path, dst: Path) -> None:
    """Copy a TB2.1 task dir (real files, ~1 MB each; harbor's `docker cp` would copy a symlink as a link) and
    rewrite its task.toml with strip_task_package_section. The parsed TOML must equal the original minus "task"."""
    import tomllib
    shutil.copytree(src, dst, symlinks=False)
    orig = (src / "task.toml").read_text()
    new = strip_task_package_section(orig)
    want = {k: v for k, v in tomllib.loads(orig).items() if k != "task"}
    if tomllib.loads(new) != want:
        raise ValueError(f"Could not drop the [task] table from {src / 'task.toml'} cleanly")
    (dst / "task.toml").write_text(new)


def build_aligned_tb21_views(
    wr: Path,
    tb21_tasks_dir: Path,
    m_tasks: int = 0,
    k_search: int = 2,
    k_heldout: int = 3,
    split_path: Path = DEFAULT_SPLIT_PATH,
    h_tasks: int = 0,
    train_pick: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Materialize strictly aligned TB2.1 train/held-out views for all 4 frameworks (zero held-out leakage).

    Reads canonical `tb21_split.json` (57 train / 30 held-out, 0 overlap) and selects the deterministic
    first `m_tasks` train IDs (or all 57 when m_tasks <= 0 / >= 57) so Meta-Harness, PluginRSI, ModularRSI,
    and AHE see the EXACT same train task IDs and order, while held-out 30 stays strictly isolated.
    PluginRSI (D1, 2026-12-12): its search uses the upstream settings, so the train rows are the M train
    tasks once each (k=1, `k_search` is not applied to PluginRSI). Only the held-out rows are expanded to
    `k_heldout` copies (`<id>__r1..rK`, same `task_path`; the PluginRSI runner evaluates 1 rollout per row id).
    `k_search` still applies to Meta-Harness, AHE and ModularRSI.
    `h_tasks` (ALIGNED_HELDOUT_TASKS, smoke tests only): keep the first `h_tasks` held-out ids (0 = all 30).
    `train_pick` (ALIGNED_TRAIN_IDS, smoke tests only): use exactly these train ids (in split order) instead of the
    first `m_tasks`, e.g. tasks the solver fails so the improvement step runs. Every id must be a train id.
    """
    tb_root = tb21_tasks_dir.expanduser().resolve()
    if not tb_root.is_dir():
        raise FileNotFoundError(
            f"TB2.1 flat tasks directory not found: {tb_root}. "
            "Set TB21_TASKS_DIR in config.env (e.g. ~/Code/rsi-baselines/tb21-tasks prepared via common/prepare_tb21_tasks.sh)."
        )
    split = json.loads(split_path.read_text())
    all_train: list[str] = list(split["train"])
    heldout_ids: list[str] = list(split["heldout"])
    digests: dict[str, str] = split.get("digests") or {}
    if set(all_train) & set(heldout_ids):
        raise ValueError("tb21_split.json has overlap between train and heldout!")

    if train_pick:
        bad = [t for t in train_pick if t not in all_train]
        if bad:
            raise ValueError(f"ALIGNED_TRAIN_IDS must be train ids of {split_path.name}; not train: {bad}"
                             + (" (held-out ids)" if set(bad) <= set(heldout_ids) else ""))
        train_ids = [t for t in all_train if t in set(train_pick)]
    else:
        train_ids = all_train[:m_tasks] if (0 < m_tasks < len(all_train)) else list(all_train)
    if 0 < h_tasks < len(heldout_ids):
        heldout_ids = heldout_ids[:h_tasks]
    for tid in train_ids + heldout_ids:
        tdir = tb_root / tid
        if not (tdir / "task.toml").is_file():
            raise FileNotFoundError(f"Missing TB2.1 task.toml under {tdir}")

    k_s = max(1, int(k_search))
    k_h = max(1, int(k_heldout))
    h_sfx = f"_h{len(heldout_ids)}" if len(heldout_ids) < len(split["heldout"]) else ""
    p_sfx = f"_p{hashlib.sha1(','.join(train_ids).encode()).hexdigest()[:8]}" if train_pick else ""
    view_root = wr / f"tb21_aligned_m{len(train_ids)}_ks{k_s}_kh{k_h}{h_sfx}{p_sfx}"
    train_sym = view_root / "train_tasks"
    held_sym = view_root / "heldout_tasks"
    mrsi_dir = view_root / "modularrsi_support"
    mrsi_tasks = mrsi_dir / "tasks"
    for d in (train_sym, held_sym, mrsi_tasks):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    mrsi_rows = []
    pr_train_lines = []
    for idx, tid in enumerate(train_ids, 1):
        src = (tb_root / tid).resolve()
        os.symlink(src, train_sym / tid)
        copy_task_without_package_name(src, mrsi_tasks / tid)
        mrsi_rows.append({"index": idx, "name": tid, "split": "train", "digest": digests.get(tid, "")})
        pr_train_lines.append(json.dumps({"id": tid, "task_path": str(src)}))

    pr_held_lines = []
    for tid in heldout_ids:
        src = (tb_root / tid).resolve()
        os.symlink(src, held_sym / tid)
        if k_h == 1:
            pr_held_lines.append(json.dumps({"id": tid, "task_path": str(src)}))
        else:
            for rep in range(1, k_h + 1):
                pr_held_lines.append(json.dumps({"id": f"{tid}__r{rep}", "task_path": str(src)}))

    (mrsi_dir / "manifest.json").write_text(json.dumps({
        "source": "tb21_split.json", "pool_size": len(mrsi_rows),
        "training_size": len(mrsi_rows), "tasks": mrsi_rows,
    }, indent=2) + "\n")
    pr_train_jsonl = view_root / "pluginrsi_train.jsonl"
    pr_held_jsonl = view_root / "pluginrsi_heldout.jsonl"
    pr_train_jsonl.write_text("\n".join(pr_train_lines) + "\n")
    pr_held_jsonl.write_text("\n".join(pr_held_lines) + "\n")
    manifest_fp = view_root / "split_manifest.json"
    manifest_fp.write_text(json.dumps({
        "tb21_tasks_dir": str(tb_root),
        "m_train": len(train_ids),
        "n_heldout": len(heldout_ids),
        "k_search": k_s,
        "k_heldout": k_h,
        "pluginrsi_train_k": 1,
        "pluginrsi_train_rows": len(pr_train_lines),
        "pluginrsi_heldout_rows": len(pr_held_lines),
        "train_ids": train_ids,
        "heldout_ids": heldout_ids,
        "train_pick": list(train_pick),
    }, indent=2) + "\n")
    return {
        "view_root": view_root,
        "train_ids": train_ids,
        "heldout_ids": heldout_ids,
        "m_train": len(train_ids),
        "n_heldout": len(heldout_ids),
        "k_search": k_s,
        "k_heldout": k_h,
        "pluginrsi_train_rows": len(pr_train_lines),
        "pluginrsi_heldout_rows": len(pr_held_lines),
        "train_tasks_dir": train_sym,
        "heldout_tasks_dir": held_sym,
        "pluginrsi_train_jsonl": pr_train_jsonl,
        "pluginrsi_heldout_jsonl": pr_held_jsonl,
        "modularrsi_support_dir": mrsi_dir,
        "manifest": manifest_fp,
    }


def default_tb21_tasks_dir(cfg: dict[str, str]) -> Path:
    tb_raw = cfg.get("TB21_TASKS_DIR", "").strip()
    if tb_raw:
        return Path(tb_raw).expanduser().resolve()
    bundle = offline_bundle_dir(cfg)
    if bundle and (bundle / "tb21-tasks").is_dir():
        return (bundle / "tb21-tasks").resolve()
    return (KIT_DIR.parent / "tb21-tasks").resolve()


def _resolve_tb21_views(cfg: dict[str, str], wr: Path) -> dict[str, Any]:
    tb_dir = default_tb21_tasks_dir(cfg)
    m_tasks = int(cfg.get("ALIGNED_TRAIN_TASKS", "57") or "57")
    k_s = int(cfg.get("TRIALS_PER_TASK", "2") or "2")
    k_h = int(cfg.get("HELDOUT_TRIALS", "3") or "3")
    h_tasks = int(cfg.get("ALIGNED_HELDOUT_TASKS", "0") or "0")
    return build_aligned_tb21_views(wr, tb_dir, m_tasks=m_tasks, k_search=k_s, k_heldout=k_h, h_tasks=h_tasks,
                                    train_pick=aligned_train_pick(cfg))


def aligned_train_pick(cfg: dict[str, str]) -> tuple[str, ...]:
    """ALIGNED_TRAIN_IDS (smoke tests only): comma-separated train ids; overrides ALIGNED_TRAIN_TASKS."""
    return tuple(dict.fromkeys(t.strip() for t in cfg.get("ALIGNED_TRAIN_IDS", "").split(",") if t.strip()))


def _pip_cmd(py: Path, args: list[str], bundle: Path | None) -> list[str]:
    pip = str(py.parent / "pip")
    if bundle and (bundle / "wheels").is_dir():
        return [pip, "install", "-q", "--no-index", "--find-links", str(bundle / "wheels"), *args]
    return [pip, "install", "-q", *args]


def _clone_or_extract_repo(fw: str, dest: Path, bundle: Path | None) -> None:
    if (dest / ".git").exists() or (dest.is_dir() and any(dest.iterdir())):
        print(f"[download] {fw} already present at {dest}")
        return
    if bundle:
        b_bundle = bundle / "repos" / f"{fw}.bundle"
        b_tar = bundle / "repos" / f"{fw}.tar.gz"
        b_dir = bundle / "repos" / fw
        if b_bundle.is_file():
            print(f"[offline] Cloning {fw} from local git bundle {b_bundle}")
            run_cmd(["git", "clone", str(b_bundle), str(dest)])
            return
        if b_tar.is_file():
            print(f"[offline] Extracting {fw} from local archive {b_tar}")
            dest.mkdir(parents=True, exist_ok=True)
            with tarfile.open(b_tar, "r:gz") as tf:
                tf.extractall(dest)
            return
        if b_dir.is_dir():
            print(f"[offline] Copying {fw} from local directory {b_dir}")
            shutil.copytree(b_dir, dest)
            return
    run_cmd(["git", "clone", "--depth", "1", FRAMEWORK_META[fw]["repo"], str(dest)])


MH_DEAD_TB_PIN = "1a6ffa9674b571da0ed040c470cb40c4d85f9b9b"
# harbor-ljh pins daytona>=0.121.0 only and imports daytona in harbor.environments.factory for every run; daytona 2.x
# no longer exports AsyncSandbox at the package root (ImportError). Pin the versions in harbor-ljh's uv.lock.
AHE_KIT_CONSTRAINTS = [f"{n}==0.130.0" for n in ("daytona", "daytona-api-client", "daytona-api-client-async",
                                                 "daytona-toolbox-api-client", "daytona-toolbox-api-client-async")]
# nexau@28511d9 passes an httpx.Timeout to the openai / anthropic client (nexau/archs/llm/llm_config.py:230 ->
# main_sub/agent.py:629-654). openai>=3 and anthropic>=1 use httpx2 and reject it, so the client is None ("'NoneType'
# object has no attribute 'chat'"; smoke 4). nexau's uv.lock has openai 2.14.0 / anthropic 0.84.0. The solver venv
# inside each task container gets the same pins from ahe-evo-run/install_nexau_evo.sh.j2.
AHE_SDK_CONSTRAINTS = ["openai<3", "anthropic<1"]


def _mh_drop_dead_tb_pin(pyproject: Path) -> None:
    """Upstream pins terminal-bench to a git commit that no longer exists on GitHub
    (`uv sync` fails with 'not our ref'). No TB2 code imports terminal_bench, so drop
    the git source and let uv install terminal-bench==0.2.18 from PyPI."""
    if not pyproject.is_file():
        return
    lines = pyproject.read_text().splitlines(keepends=True)
    kept = [ln for ln in lines if not (ln.lstrip().startswith("terminal-bench") and MH_DEAD_TB_PIN in ln)]
    if len(kept) != len(lines):
        pyproject.write_text("".join(kept))
        print(f"[meta-harness] Dropped dead terminal-bench git pin ({MH_DEAD_TB_PIN[:7]}); using terminal-bench==0.2.18 from PyPI")


ADB_NEXAU_GIT_RE = re.compile(r'"nexau\s*@\s*git\+[^"]*"')


def ahe_adb_use_local_nexau(adb_src: Path, bundle: Path | None = None) -> bool:
    """S4: the staged ADB copy (<work>/repos/ahe-evo-run/.build/adb_src) requires "nexau @ git+...@28511d9" in
    pyproject.toml; installed together with the bundled nexau dir (that same commit) pip fails with
    ResolutionImpossible. Rewrite the requirement to plain "nexau" in the staged copy only (never offline_bundle/).
    Idempotent. Returns True when the file was changed."""
    pp = adb_src / "pyproject.toml"
    if not pp.is_file():
        return False
    if bundle is not None and pp.resolve().is_relative_to(bundle.resolve()):
        raise RuntimeError(f"refusing to edit {pp}: it is inside the offline bundle")
    txt = pp.read_text()
    new_txt = ADB_NEXAU_GIT_RE.sub('"nexau"', txt)
    if new_txt == txt:
        return False
    pp.write_text(new_txt)
    print(f"[ahe] {pp}: nexau requirement -> \"nexau\" (the bundled nexau dir is that pinned commit)")
    return True


def refresh_ahe_evo_run(repos_dir: Path, bundle: Path | None) -> None:
    """ahe-evo-run is the kit's own adapter: refresh its code (not .venv / .build) so a reused work dir
    gets the current ahe_evo.py and install_nexau_evo.sh.j2."""
    evo_src = bundle / "ahe_local_docker" / "ahe-evo-run" if bundle else None
    if evo_src and evo_src.is_dir() and (repos_dir / "ahe-evo-run").is_dir():
        shutil.copytree(evo_src, repos_dir / "ahe-evo-run", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".venv", ".build", "__pycache__"))


def refresh_modularrsi(repos_dir: Path, bundle: Path | None) -> None:
    """Copy the bundled ModularRSI source over a reused repos/modularrsi checkout (not .venv), so a work dir set up
    before a `git pull` runs the current code. The venv has it as an editable install (`pip install -e .`, a .pth
    pointing at src/), so no reinstall is needed."""
    src = bundle / "repos" / "modularrsi" if bundle else None
    dest = repos_dir / "modularrsi"
    if src and src.is_dir() and dest.is_dir():
        shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".venv", "__pycache__"))
        print(f"[modularrsi] refreshed {dest} from {src}")


def move_aside_previous(cfg: dict[str, str], paths: list[Path], tag: str, dest_dir: Path | None = None) -> list[Path]:
    """Smoke only (SMOKE_FRESH=1): move (never delete) existing output dirs of this run to <name>.prev<N>
    (next to them, or in dest_dir when given).

    A full run resumes from these dirs on purpose. A smoke re-run must not: ModularRSI skips the tasks already in
    modularrsi_out/<run>/progress.json and reuses held-out jobs of identical libraries, and AHE skips `prepare` when
    run.json exists and then refuses to run next to the old heldout/. Returns the new locations.
    """
    if cfg.get("SMOKE_FRESH", "") != "1":
        return []
    moved: list[Path] = []
    for p in paths:
        if not p.exists():
            continue
        base = (dest_dir / p.name) if dest_dir else p
        n = 1
        while base.with_name(f"{p.name}.prev{n}").exists():
            n += 1
        dest = base.with_name(f"{p.name}.prev{n}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        p.rename(dest)
        moved.append(dest)
    if moved:
        print(f"[{tag}] smoke: moved the previous smoke's output aside: {', '.join(str(d) for d in moved)}")
    return moved


def framework_ready(wr: Path, fw: str) -> bool:
    """True when download_frameworks already set up fw in this work dir: the interpreter the run_* function uses exists.
    AHE with the staged ahe-evo-run adapter runs from ahe-evo-run/.venv (repos/ahe/.venv only without the adapter)."""
    r = wr / "repos"
    py = {"meta-harness": r / "meta-harness" / "reference_examples" / "terminal_bench_2" / ".venv" / "bin" / "python",
          "pluginrsi": r / "pluginrsi" / ".venv" / "bin" / "python",
          "modularrsi": r / "modularrsi" / ".venv" / "bin" / "python"}
    if fw == "ahe":
        evo = r / "ahe-evo-run"
        return (r / "ahe").is_dir() and ((evo / ".venv" / "bin" / "python").exists() if evo.is_dir()
                                         else (r / "ahe" / ".venv" / "bin" / "python").exists())
    return py[fw].exists()


def download_frameworks(cfg: dict[str, str], targets: list[str]) -> None:
    wr = work_root(cfg)
    repos_dir = wr / "repos"
    repos_dir.mkdir(parents=True, exist_ok=True)
    bundle = offline_bundle_dir(cfg)
    for fw in targets:
        if fw not in FRAMEWORK_META:
            print(f"[skip] Unknown framework: {fw}")
            continue
        dest = repos_dir / fw
        print(f"\n--- Downloading & setting up {fw} ({FRAMEWORK_META[fw]['venue']}) ---")
        _clone_or_extract_repo(fw, dest, bundle)

        if fw == "meta-harness":
            tb2 = dest / "reference_examples" / "terminal_bench_2"
            _mh_drop_dead_tb_pin(tb2 / "pyproject.toml")
            if shutil.which("uv") and not (bundle and (bundle / "wheels").is_dir()):
                run_cmd(["uv", "sync"], cwd=tb2)
            else:
                py = ensure_venv(tb2 / ".venv")
                run_cmd(_pip_cmd(py, ["-e", "."], bundle), cwd=tb2, check=False)

        elif fw == "pluginrsi":
            py = ensure_venv(dest / ".venv")
            # The [harbor] extra (pyproject.toml: harbor==0.18.0) is what the terminal_bench worker imports.
            run_cmd(_pip_cmd(py, ["-e", ".[harbor]"], bundle), cwd=dest)

        elif fw == "modularrsi":
            py = ensure_venv(dest / ".venv")
            run_cmd(_pip_cmd(py, ["-e", "."], bundle), cwd=dest)

        elif fw == "ahe":
            # Stage sibling local-Docker adapters (ahe-evo-run, ahe-run, harbor-ljh, common) next to repos/ahe
            if bundle and (bundle / "ahe_local_docker").is_dir():
                for sub_nm in ("ahe-evo-run", "ahe-run", "harbor-ljh", "common"):
                    src_sub = bundle / "ahe_local_docker" / sub_nm
                    dst_sub = repos_dir / sub_nm
                    if src_sub.is_dir() and not dst_sub.exists():
                        print(f"[offline] Staging {sub_nm} -> {dst_sub}")
                        shutil.copytree(src_sub, dst_sub)
                refresh_ahe_evo_run(repos_dir, bundle)
            evo_dir = repos_dir / "ahe-evo-run"
            if evo_dir.is_dir():
                py = ensure_venv(evo_dir / ".venv")
                run_cmd(_pip_cmd(py, ["pyyaml", "python-dotenv", "e2b", "greenlet>=3.0.0"], bundle), cwd=evo_dir)
                adb_src = evo_dir / ".build" / "adb_src"
                if not adb_src.exists() and (dest / "agents/evolve_agent/skills/agent-debugger-cli/_source").is_dir():
                    adb_src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(dest / "agents/evolve_agent/skills/agent-debugger-cli/_source", adb_src)
                    strip_code = f"""
import yaml
p = {str(adb_src / 'agent_debugger_core/runtime/agent_config.yaml')!r}
y = yaml.safe_load(open(p))
y['tools'] = [t for t in y.get('tools', []) if t.get('name') not in ('web_search', 'web_read')]
yaml.safe_dump(y, open(p, 'w'), sort_keys=False, allow_unicode=True)
"""
                    run_cmd([str(py), "-c", strip_code], cwd=evo_dir)
                # Prefer offline bundled nexau snapshot (unpacked dir or tar.gz) if present; else pinned upstream commit
                nexau_dir = repos_dir / "nexau"
                if bundle and not nexau_dir.exists():
                    if (bundle / "repos" / "nexau").is_dir():
                        shutil.copytree(bundle / "repos" / "nexau", nexau_dir)
                    elif (bundle / "repos" / "nexau.tar.gz").is_file():
                        nexau_dir.mkdir(parents=True, exist_ok=True)
                        with tarfile.open(bundle / "repos" / "nexau.tar.gz", "r:gz") as tf:
                            tf.extractall(nexau_dir)
                nexau_spec = str(nexau_dir) if nexau_dir.is_dir() else "nexau @ git+https://github.com/hzhua/nexau.git@28511d9f0362191a6c378fd441b2be55309a9e32"
                install_pkgs = ["-e", str(repos_dir / "harbor-ljh"), nexau_spec]
                if adb_src.is_dir():
                    if nexau_dir.is_dir():  # also fixes an adb_src left by an earlier failed attempt
                        ahe_adb_use_local_nexau(adb_src, bundle)
                    install_pkgs.append(str(adb_src))
                c_txt = evo_dir / "constraints.txt"
                if c_txt.is_file():
                    install_pkgs = ["-c", str(c_txt), *install_pkgs]
                kit_c = evo_dir / "kit-constraints.txt"
                kit_c.write_text("".join(f"{ln}\n" for ln in AHE_KIT_CONSTRAINTS + AHE_SDK_CONSTRAINTS))
                install_pkgs = ["-c", str(kit_c), *install_pkgs]
                run_cmd(_pip_cmd(py, install_pkgs, bundle), cwd=evo_dir)
            else:
                if shutil.which("uv") and not (bundle and (bundle / "wheels").is_dir()):
                    run_cmd(["uv", "sync"], cwd=dest)
                else:
                    py = ensure_venv(dest / ".venv")
                    run_cmd(_pip_cmd(py, ["-e", "."], bundle), cwd=dest, check=False)


class PartialRunError(RuntimeError):
    """Raised when a run fails or times out AFTER producing partial rounds that were successfully snapshotted."""
    def __init__(self, message: str, snapshot_path: Path | None = None, timed_out: bool = False):
        super().__init__(message)
        self.snapshot_path = snapshot_path
        self.timed_out = timed_out


def run_search_then_heldout(search_fn: Callable[[], Any], heldout_fn: Callable[[], Any], label: str) -> None:
    """Run the search, then the post-hoc held-out whether or not the search raised (failure or timeout).

    The held-out step evaluates what exists on disk. The first error (search before held-out) is re-raised after
    both ran, so the caller still records the run as partial_error / partial_timeout."""
    search_err: Exception | None = None
    try:
        search_fn()
    except Exception as err:
        search_err = err
        print(f"[{label}] search failed ({err}); still running the held-out step on what exists on disk")
    held_err: Exception | None = None
    try:
        heldout_fn()
    except Exception as err:
        held_err = err
        print(f"[{label}][error] held-out step failed: {err}")
    if search_err is not None:
        raise search_err
    if held_err is not None:
        raise held_err


def _try_collect_partial(
    framework: str,
    run_dir: Path,
    run_name: str,
    out_dir: Path,
    proposer_model: str,
    solver_model: str,
    err: Exception,
    extra_args: list[str] | None = None,
) -> None:
    snap_path = _collect_partial_snapshot(framework, run_dir, run_name, out_dir, proposer_model, solver_model, extra_args)
    raise PartialRunError(str(err), snapshot_path=snap_path, timed_out="timed out" in str(err).lower()) from err


def _collect_partial_snapshot(framework: str, run_dir: Path, run_name: str, out_dir: Path, proposer_model: str,
                              solver_model: str, extra_args: list[str] | None = None) -> Path | None:
    """Snapshot of what a failed or timed-out run left on disk, or None when nothing is collectable."""
    try:
        if run_dir.exists():
            snap_path = _collect_snapshot(framework, run_dir, run_name, out_dir, proposer_model=proposer_model,
                                          solver_model=solver_model, extra_args=extra_args)
            print(f"[partial] Saved partial snapshot -> {snap_path}")
            return snap_path
    except Exception as snap_err:
        print(f"[partial] No collectable rounds yet for {framework}/{run_name}: {snap_err}")
    return None


def _collect_snapshot(
    framework: str,
    run_dir: Path,
    run_name: str,
    out_dir: Path,
    proposer_model: str = "",
    solver_model: str = "",
    extra_args: list[str] | None = None,
) -> Path:
    cmd = [
        sys.executable, str(BIN_DIR / "snapshot_collector.py"),
        "--framework", framework, "--run-dir", str(run_dir),
        "--name", run_name, "--out-dir", str(out_dir),
    ]
    if proposer_model:
        cmd.extend(["--proposer", proposer_model])
    if solver_model:
        cmd.extend(["--solver", solver_model])
    cmd.extend(extra_args or [])
    run_cmd(cmd)
    return out_dir / "rounds.json"


# ---------------------------------------------------------------------------
# Individual framework runners (all accept ModelSpec for multi-model sweeps)
# ---------------------------------------------------------------------------

def _patch_meta_harness_tb2(tb2: Path) -> None:
    """Idempotently patch Meta-Harness TB2 scripts for local Docker, aligned train dir, and unified litellm proposer."""
    shutil.copy2(BIN_DIR / "mh_litellm_proposer.py", tb2 / "mh_litellm_proposer.py")
    mh_py = tb2 / "meta_harness.py"
    bkp = mh_py.with_suffix(".py.orig")
    if not bkp.exists():
        shutil.copy2(mh_py, bkp)
    src = bkp.read_text()
    src = src.replace(
        "import claude_wrapper",
        "import claude_wrapper\nimport mh_litellm_proposer",
        1,
    )
    src = src.replace(
        'MODEL = "anthropic/claude-opus-4-6"',
        'MODEL = os.environ.get("HARBOR_MODEL", "anthropic/claude-opus-4-6")',
    )
    src = src.replace(
        "N_EVAL_TASKS = 89  # full official TB2 dataset used in the paper runs",
        'N_EVAL_TASKS = int(os.environ.get("META_HARNESS_N_EVAL_TASKS", "89"))',
    )
    src = src.replace(
        'saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)',
        'saved_key = None if (os.environ.get("META_HARNESS_PROPOSER_BACKEND", "litellm") == "litellm" or os.environ.get("META_HARNESS_USE_API_KEY") == "1") else os.environ.pop("ANTHROPIC_API_KEY", None)',
    )
    src = src.replace(
        "    result = claude_wrapper.run(",
        '    _proposer_run = mh_litellm_proposer.run if os.environ.get("META_HARNESS_PROPOSER_BACKEND", "litellm") == "litellm" else claude_wrapper.run\n    result = _proposer_run(',
    )
    src = src.replace(
        'model="opus",',
        'model=os.environ.get("META_HARNESS_PROPOSER_MODEL", MODEL),',
    )
    mh_py.write_text(src)

    re_sh = tb2 / "scripts" / "run_eval.sh"
    if re_sh.exists():
        bkp_sh = re_sh.with_suffix(".sh.orig")
        if not bkp_sh.exists():
            shutil.copy2(re_sh, bkp_sh)
        sh_src = bkp_sh.read_text()
        sh_src = sh_src.replace(
            "    runloop|modal) ;;",
            "    runloop|modal|docker) ;;",
        )
        sh_src = sh_src.replace(
            '    -d "terminal-bench@2.0"',
            '    ${HARBOR_TASKS_DIR:+-p} "${HARBOR_TASKS_DIR:-terminal-bench@2.0}"',
        )
        # S3: temperature from RSI_KIT_MH_TEMPERATURE (set by mh_solver_temperature_env); unset env = upstream 0.7
        sh_src = sh_src.replace(
            "    --ak temperature=0.7\n",
            '    --ak "temperature=${RSI_KIT_MH_TEMPERATURE:-0.7}"\n',
        )
        # Ensure -d is used only when HARBOR_TASKS_DIR is unset
        sh_src = sh_src.replace(
            '    ${HARBOR_TASKS_DIR:+-p} "${HARBOR_TASKS_DIR:-terminal-bench@2.0}"',
            '    $( [ -n "${HARBOR_TASKS_DIR:-}" ] && echo -p || echo -d ) "${HARBOR_TASKS_DIR:-terminal-bench@2.0}"',
        )
        re_sh.write_text(sh_src)
        try:
            os.chmod(re_sh, 0o755)
        except OSError:
            pass


MH_BASELINE_IMPORTS = {"agents.baseline_kira:AgentHarness", "agents.baseline_terminus2:AgentHarness"}
MH_BASELINE_NAMES = {"kira-baseline", "terminus2-baseline"}


def _mh_summary_rows(log_dir: Path) -> list[dict[str, Any]]:
    es_fp = log_dir / "evolution_summary.jsonl"
    rows: list[dict[str, Any]] = []
    if not es_fp.is_file():
        return rows
    for ln in es_fp.read_text(errors="ignore").splitlines():
        try:
            r = json.loads(ln) if ln.strip() else None
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict):
            rows.append(r)
    return rows


def mh_import_stem(import_path: str) -> str:
    """'agents.iter3_ctx:AgentHarness' -> 'iter3_ctx' (the agent module file stem, unique per candidate file)."""
    return import_path.split(":", 1)[0].split(".")[-1]


def mh_heldout_targets(log_dir: Path) -> list[dict[str, Any]]:
    """Per-round held-out targets (decision D2, 2026-12-12).

    Round 0 = baseline_kira. Round N = every candidate of iteration N that was benchmarked on train, i.e. its
    evolution_summary.jsonl row has a non-empty per_task (meta_harness.py:836-843 writes per_task only from
    harbor results; '0 valid' iterations and crashed harbor jobs write per_task {} at :741-747 and :828).
    Candidates are evaluated whether or not they beat the incumbent. label = agent module stem.
    """
    targets: list[dict[str, Any]] = [{"label": "baseline_kira", "import_path": "agents.baseline_kira:AgentHarness",
                                      "round": 0, "agent": "kira-baseline"}]
    seen = {"baseline_kira"}
    for r in _mh_summary_rows(log_dir):
        imp = str(r.get("import_path") or "")
        if not imp or imp in MH_BASELINE_IMPORTS or r.get("agent") in MH_BASELINE_NAMES:
            continue
        if not r.get("per_task"):
            continue
        label = mh_import_stem(imp)
        if not label or label in seen:
            continue
        seen.add(label)
        try:
            it = int(r.get("iteration"))
        except (TypeError, ValueError):
            continue
        targets.append({"label": label, "import_path": imp, "round": it, "agent": str(r.get("agent") or "")})
    return targets


def mh_rewritten_later(log_dir: Path, label: str, round_no: int) -> list[int]:
    """Iterations after `round_no` whose proposer session wrote agents/<label>.py.

    Upstream keeps each candidate only as agents/<name>.py (no per-iteration copy), so a post-hoc held-out run
    evaluates the file as it is at the end of the search. claude_sessions/iter<N>.json files_written
    (bin/mh_litellm_proposer.py) shows whether a later session rewrote it.
    """
    out: list[int] = []
    sess = log_dir / "claude_sessions"
    if not sess.is_dir():
        return out
    for fp in sess.glob("iter*.json"):
        m = re.fullmatch(r"iter(\d+)\.json", fp.name)
        if not m or int(m.group(1)) <= round_no:
            continue
        try:
            fw = json.loads(fp.read_text(errors="ignore")).get("files_written") or {}
        except (json.JSONDecodeError, OSError, AttributeError):
            continue
        if any(Path(str(k)).as_posix().endswith(f"agents/{label}.py") for k in fw):
            out.append(int(m.group(1)))
    return sorted(out)


MH_KEEP_AGENT_FILES = {"__pycache__", "__init__.py", "baseline_kira.py", "baseline_terminus2.py"}


def _mh_unique_dest(dest: Path) -> Path:
    return dest if not dest.exists() else dest.with_name(f"{dest.name}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}")


def mh_archive_other_runs(tb2: Path, archive_root: Path, run_name: str) -> list[Path]:
    """Move (never delete) other model runs' data out of the shared tb2 workspace before `run_name` starts.

    All model runs share one tb2 dir, and the proposer may read anything under it. Moves
    logs/<other>/ and jobs/<other>/ to <archive_root>/<other>/{logs,jobs}/<other>/, and the previous run's
    non-baseline agents/* to <archive_root>/<owner>/agents/ (baseline files are copied there too, so
    `./rsi_kit.sh scan meta-harness <archive_root>/<other> <other>` still works). The current run's own
    files stay in place (upstream layout). Returns the moved paths' new locations.
    """
    moved: list[Path] = []
    for sub in ("logs", "jobs"):
        base = tb2 / sub
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or d.name == run_name:
                continue
            dest = _mh_unique_dest(archive_root / d.name / sub / d.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
            moved.append(dest)
    owner_fp = archive_root / ".tb2_agents_owner"
    owner = owner_fp.read_text().strip() if owner_fp.is_file() else ""
    agents_dir = tb2 / "agents"
    if agents_dir.is_dir() and owner != run_name:
        extra = [f for f in sorted(agents_dir.iterdir()) if f.name not in MH_KEEP_AGENT_FILES and (f.is_dir() or f.suffix == ".py")]
        if extra:
            ag_dest = archive_root / (owner or f"_unknown_{time.strftime('%Y%m%d_%H%M%S')}") / "agents"
            ag_dest.mkdir(parents=True, exist_ok=True)
            for keep in ("__init__.py", "baseline_kira.py", "baseline_terminus2.py"):
                if (agents_dir / keep).is_file() and not (ag_dest / keep).exists():
                    shutil.copy2(agents_dir / keep, ag_dest / keep)
            for f in extra:
                dest = _mh_unique_dest(ag_dest / f.name)
                shutil.move(str(f), str(dest))
                moved.append(dest)
        # Bytecode of the moved agents (agents/__pycache__/<name>.cpython-*.pyc) is readable too; move it as well.
        pyc_dir = agents_dir / "__pycache__"
        keep_stems = {Path(k).stem for k in MH_KEEP_AGENT_FILES if k.endswith(".py")}
        if pyc_dir.is_dir():
            stale = [p for p in sorted(pyc_dir.iterdir()) if p.is_file() and p.name.split(".", 1)[0] not in keep_stems]
            if stale:
                pyc_dest = archive_root / (owner or f"_unknown_{time.strftime('%Y%m%d_%H%M%S')}") / "agents_pycache"
                pyc_dest.mkdir(parents=True, exist_ok=True)
                for p in stale:
                    dest = _mh_unique_dest(pyc_dest / p.name)
                    shutil.move(str(p), str(dest))
                    moved.append(dest)
    archive_root.mkdir(parents=True, exist_ok=True)
    owner_fp.write_text(run_name + "\n")
    if moved:
        print(f"[meta-harness] Moved {len(moved)} item(s) of other runs out of the tb2 workspace -> {archive_root}")
    return moved


def mh_archive_own_previous(tb2: Path, archive_root: Path, run_name: str) -> list[Path]:
    """Move (never delete) this run name's own previous data before a new search: tb2/logs/<run_name>,
    tb2/jobs/<run_name> and the non-baseline agents/*.py (with their agents/__pycache__ bytecode), to
    <archive_root>/<run_name>.prev<N>/{logs,jobs,agents}.

    Upstream --fresh clears agents/ and the log files but not jobs/<run_name>/: harbor refuses an existing job dir
    and meta_harness.py then reads the old job's results. A search that fails before fresh_start would also leave
    the old candidates for the held-out step. Returns the moved paths' new locations.
    """
    items: list[tuple[str, Path]] = []
    for sub in ("logs", "jobs"):
        d = tb2 / sub / run_name
        if d.exists():
            items.append((sub, d))
    agents_dir = tb2 / "agents"
    if agents_dir.is_dir():
        items += [("agents", f) for f in sorted(agents_dir.iterdir())
                  if f.is_file() and f.suffix == ".py" and f.name not in MH_KEEP_AGENT_FILES]
        # their bytecode (agents/__pycache__/<name>.cpython-*.pyc) is readable by the proposer too
        keep_stems = {Path(k).stem for k in MH_KEEP_AGENT_FILES if k.endswith(".py")}
        pyc_dir = agents_dir / "__pycache__"
        if pyc_dir.is_dir():
            items += [("agents/__pycache__", f) for f in sorted(pyc_dir.iterdir())
                      if f.is_file() and f.name.split(".", 1)[0] not in keep_stems]
    if not items:
        return []
    n = 1
    while (archive_root / f"{run_name}.prev{n}").exists():
        n += 1
    dest_root = archive_root / f"{run_name}.prev{n}"
    moved: list[Path] = []
    if any(sub.startswith("agents") for sub, _ in items):  # baseline copies, so `scan meta-harness <dest_root> <run_name>` works
        (dest_root / "agents").mkdir(parents=True, exist_ok=True)
        for keep in ("__init__.py", "baseline_kira.py", "baseline_terminus2.py"):
            if (agents_dir / keep).is_file():
                shutil.copy2(agents_dir / keep, dest_root / "agents" / keep)
    for sub, src in items:
        dest = _mh_unique_dest(dest_root / sub / src.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        moved.append(dest)
    print(f"[meta-harness] Moved {len(moved)} item(s) of the previous '{run_name}' run out of the tb2 workspace -> {dest_root}")
    return moved


def run_meta_harness(cfg: dict[str, str], iters: int, spec: ModelSpec, snap_dir: Path) -> Path:
    wr = work_root(cfg)
    tb2 = wr / "repos" / "meta-harness" / "reference_examples" / "terminal_bench_2"
    if not tb2.exists():
        raise FileNotFoundError(f"Run `./rsi_kit.sh download meta-harness` first ({tb2} missing)")
    if not shutil.which("docker"):
        raise RuntimeError("meta-harness (TB2.1) requires Docker")

    backend = cfg.get("META_HARNESS_PROPOSER_BACKEND", "litellm").strip().lower() or "litellm"
    if backend == "claude_cli":
        if not (cfg.get("ANTHROPIC_API_KEY") or custom_gateway_active(cfg)):
            raise RuntimeError("meta-harness (claude_cli) requires ANTHROPIC_API_KEY (or custom gateway)")
        if not shutil.which("claude"):
            raise RuntimeError("meta-harness (claude_cli) requires `claude` CLI in PATH")

    views = _resolve_tb21_views(cfg, wr)
    _patch_meta_harness_tb2(tb2)

    proposer_mod, exec_model, eff_slug = effective_pair_for("meta-harness", spec, cfg)
    prop_prov = infer_provider(proposer_mod, cfg)
    exec_prov = infer_provider(exec_model, cfg)
    use_gw_prop = custom_gateway_active(cfg) or prop_prov == "custom"
    use_gw_exec = custom_gateway_active(cfg) or exec_prov == "custom"
    prop_litellm = (
        f"openai/{proposer_mod}" if use_gw_prop
        else (f"{prop_prov}/{proposer_mod}" if prop_prov in ("gemini", "anthropic") and "/" not in proposer_mod else f"openai/{proposer_mod}")
    )
    exec_litellm = (
        f"openai/{exec_model}" if use_gw_exec
        else (f"{exec_prov}/{exec_model}" if exec_prov in ("gemini", "anthropic") and "/" not in exec_model else f"openai/{exec_model}")
    )
    conc = int(cfg.get("CONCURRENCY", "6"))
    trials = views["k_search"]

    env = base_api_env(cfg)
    env["META_HARNESS_PROPOSER_BACKEND"] = backend
    env["META_HARNESS_USE_API_KEY"] = "1"
    env["META_HARNESS_PROPOSER_MODEL"] = prop_litellm if backend == "litellm" else proposer_mod
    env["META_HARNESS_N_EVAL_TASKS"] = str(views["m_train"])
    env["HARBOR_MODEL"] = exec_litellm
    mh_temp = mh_solver_temperature_env(cfg, exec_model, env)
    if mh_temp is not None:
        print(f"[meta-harness] solver temperature: {mh_temp} (MH_SOLVER_TEMPERATURE)")
    env["HARBOR_ENVIRONMENT"] = "docker"
    env["HARBOR_TASKS_DIR"] = str(views["train_tasks_dir"])
    if (use_gw_prop or use_gw_exec) and cfg.get("CUSTOM_API_KEY"):
        env["OPENAI_API_KEY"] = cfg["CUSTOM_API_KEY"]
        env["OPENAI_API_BASE"] = cfg.get("CUSTOM_BASE_URL", "")
        env["LITELLM_API_BASE"] = cfg.get("CUSTOM_BASE_URL", "")

    run_name = f"{eff_slug}_tb21_m{views['m_train']}_{iters}r"
    # Keep other model runs' logs/jobs/agents out of reach of this run's proposer (MH-4)
    mh_archive_other_runs(tb2, wr / "mh_archive", run_name)
    # ... and this run name's own previous logs/jobs/candidates (harbor refuses an existing jobs/<run>/<job> dir)
    mh_archive_own_previous(tb2, wr / "mh_archive", run_name)
    # Held-out jobs and summary live outside tb2 so no later proposer can read them
    ho_root = wr / "mh_heldout" / run_name
    ho_sum_fp = ho_root / "heldout_summary.json"
    collect_args = ["--mh-heldout-summary", str(ho_sum_fp)]
    if ho_root.exists():
        # The search below starts fresh (--fresh); keep an older held-out dir of the same run name aside (never deleted)
        prev = _mh_unique_dest(ho_root.with_name(f"{ho_root.name}.prev"))
        shutil.move(str(ho_root), str(prev))
        print(f"[meta-harness] Moved previous held-out dir -> {prev}")
    print(f"[meta-harness] TB2.1 aligned ({backend} proposer): {views['m_train']} train tasks x {iters}r (k={trials}) | proposer={env['META_HARNESS_PROPOSER_MODEL']} | solver={exec_litellm}")
    py = ["uv", "run", "python"] if (shutil.which("uv") and not (tb2 / ".venv" / "bin" / "python").exists()) else [str(tb2 / ".venv" / "bin" / "python")]
    timeout_s = max_run_seconds(cfg)

    def search() -> None:
        run_cmd(
            [*py, "meta_harness.py", "--iterations", str(iters), "--trials", str(trials),
             "--concurrent", str(conc), "--run-name", run_name, "--fresh", "--skip-smoke"],
            cwd=tb2, env=env, timeout=timeout_s,
        )

    def heldout() -> None:
        # D2: post-hoc held-out (30 tasks x k_heldout) of baseline_kira (round 0) and every candidate benchmarked
        # on train in each iteration; runs after the search loop (also after a failed one), outputs outside the tb2 workspace.
        if cfg.get("MH_POSTEVAL_HELDOUT", "1").strip() != "1":
            return
        ho_env = env.copy()
        ho_env["HARBOR_TASKS_DIR"] = str(views["heldout_tasks_dir"])
        log_dir = tb2 / "logs" / run_name
        eval_targets = mh_heldout_targets(log_dir)
        if len(eval_targets) == 1:
            print(f"[meta-harness][note] No evolved candidate with a search score in {log_dir / 'evolution_summary.jsonl'}; held-out evaluates baseline_kira only.")
        print(f"[meta-harness] held-out: {len(eval_targets)} target(s) x {views['n_heldout']} tasks x k={views['k_heldout']}")
        ho_summary: dict[str, Any] = {}
        ho_jobs_dir = ho_root / "jobs"
        ho_jobs_dir.mkdir(parents=True, exist_ok=True)
        dedup_ho = cfg.get("MH_DEDUP_HELDOUT", "1").strip() != "0"
        seen_by_hash: dict[str, tuple[str, dict[str, Any]]] = {}
        first_err: Exception | None = None
        for tgt in eval_targets:
            label, imp_path = tgt["label"], tgt["import_path"]
            content_hash = _mh_target_sha256(tb2, imp_path) if dedup_ho else None
            if dedup_ho and content_hash is not None and content_hash in seen_by_hash:
                prev_label, prev_sc = seen_by_hash[content_hash]
                print(f"[meta-harness] held-out {label}: reuse {prev_label} (sha256={content_hash[:12]})")
                ho_summary[label] = {
                    **prev_sc, "k_heldout": views["k_heldout"],
                    "round": tgt["round"], "import_path": imp_path,
                    "rewritten_later_in_iters": mh_rewritten_later(log_dir, label, tgt["round"]),
                    "heldout_error": None,
                    "reused_from": prev_label,
                    "content_sha256": content_hash,
                }
                ho_sum_fp.write_text(json.dumps(ho_summary, indent=2) + "\n")
                continue
            jname = f"heldout_{label}"
            t_err: str | None = None
            try:
                run_cmd(
                    ["bash", "scripts/run_eval.sh", imp_path, "full", str(views["k_heldout"]), str(conc),
                     "--job-name", jname, "--jobs-dir", str(ho_jobs_dir)],
                    cwd=tb2, env=ho_env, timeout=timeout_s, check=False,
                )
            except Exception as err:  # e.g. timeout: score what finished, go on with the other targets
                first_err = first_err or err
                t_err = f"{type(err).__name__}: {err}"
                print(f"[meta-harness][error] held-out {label}: {err}")
            sc = score_harbor_trials(ho_jobs_dir / jname, views["heldout_ids"], views["k_heldout"])
            if dedup_ho and content_hash is not None and t_err is None and sc is not None:
                seen_by_hash[content_hash] = (label, sc)
            # R3c: a job with no trial result at all keeps score None and says so
            ho_summary[label] = {
                **(sc or {"avg_pass_rate": None, "n_missing": None}), "k_heldout": views["k_heldout"],
                "round": tgt["round"], "import_path": imp_path,
                "rewritten_later_in_iters": mh_rewritten_later(log_dir, label, tgt["round"]),
                "heldout_error": t_err or (None if sc else "no trial results"),
                "reused_from": None,
                **({"content_sha256": content_hash} if content_hash is not None else {}),
            }
            ho_sum_fp.write_text(json.dumps(ho_summary, indent=2) + "\n")
        if first_err is not None:
            raise first_err

    try:
        run_search_then_heldout(search, heldout, "meta-harness")
    except Exception as err:
        _try_collect_partial("meta-harness", tb2, run_name, snap_dir, proposer_mod, exec_model, err, extra_args=collect_args)
    return _collect_snapshot("meta-harness", tb2, run_name, snap_dir, proposer_model=proposer_mod, solver_model=exec_model, extra_args=collect_args)


def pluginrsi_planned_rollouts(d: dict[str, Any], n_selection: int, n_heldout: int) -> int:
    """Upstream planned-rollout bound for a PluginRSI config dict.

    Mirrors pluginrsi scripts/experiment.py:124-126 (selection + iterations x (offspring x batch + recomposition x
    selection) + held-out candidates x held-out rows) and evaluation/runner.py:35-36 (held-out candidates =
    1 + iterations x recomposition_offspring when parallel_heldout, else 2).
    """
    se, ev = d["search"], d["evaluation"]
    ho_cands = 1 + int(se["iterations"]) * int(se["recomposition_offspring"]) if ev.get("parallel_heldout") else 2
    local = int(se["offspring_per_phase"]) * int(se["feedback_batch_size"])
    return n_selection + int(se["iterations"]) * (local + int(se["recomposition_offspring"]) * n_selection) + ho_cands * n_heldout


PLUGINRSI_HARBOR_DIR = BIN_DIR / "pluginrsi_harbor"
PLUGINRSI_DOCKER_ENV = "pluginrsi_docker_env:PerTrialDockerEnvironment"


def pluginrsi_compose_project(trial_dir: Path) -> str:
    """Compose project of one PluginRSI attempt under PerTrialDockerEnvironment (bin/pluginrsi_harbor): harbor's
    session id for trial_name "trial" ("trial__env") plus a digest of the resolved trial dir. Same rule as the
    adapter; selftest checks that they agree."""
    return "trial__env-" + hashlib.sha1(str(trial_dir.resolve()).encode()).hexdigest()[:12]


def pluginrsi_cleanup_compose_projects(eval_roots: list[Path]) -> int:
    """Remove the containers (and default networks) of this run's PluginRSI attempts that are still there.

    PluginRSI SIGKILLs a worker that overruns its phase limits (search/proposer.py:48-67), so harbor's
    `docker compose down` never runs for it. With one compose project per trial nothing else removes those
    containers. Only projects computed from this run's attempt dirs (`<eval root>/*/tasks/*/attempt_*/harbor/trial`)
    are touched. Returns the number of containers removed."""
    want = {pluginrsi_compose_project(t) for root in eval_roots for t in root.glob("*/tasks/*/attempt_*/harbor/trial")}
    if not want or not shutil.which("docker"):
        return 0
    _, out = run_cmd(["docker", "ps", "-a", "--filter", "label=com.docker.compose.project",
                      "--format", '{{.ID}} {{.Label "com.docker.compose.project"}}'], check=False, capture_output=True)
    hits = [ln.split() for ln in out.splitlines() if len(ln.split()) == 2 and ln.split()[1] in want]
    if not hits:
        return 0
    projects = remove_compose_containers(hits)
    print(f"[pluginrsi] removed {len(hits)} leftover container(s) of {len(projects)} killed attempt(s)")
    return len(hits)


def remove_compose_containers(hits: list[list[str]]) -> list[str]:
    """`docker rm -f` the containers in hits ([id, compose project] pairs) and remove each project's default network.
    Returns the sorted projects."""
    run_cmd(["docker", "rm", "-f", *[h[0] for h in hits]], check=False, capture_output=True)
    projects = sorted({h[1] for h in hits})
    for proj in projects:
        run_cmd(["docker", "network", "rm", f"{proj}_default"], check=False, capture_output=True)
    return projects


# Periodic cleanup of trial containers that a killed or crashed worker left behind (Gemini smoke: 8 containers stayed
# up after a ModularRSI caffe-cifar-10 timeout). A container is removed only when BOTH hold:
#   1. it is older than its task's agent timeout + verifier timeout (task.toml) + STALE_CONTAINER_MARGIN_SECONDS, and
#   2. its trial is finished (result.json in the trial dir), or nothing of it is left running (no file in the trial dir
#      changed for STALE_TRIAL_QUIET_SECONDS and no process command line names its job dir; PluginRSI: its attempt dir).
# A container whose trial dir is not found under this run's WORK_ROOT is never touched (other runs, other tools).
STALE_CONTAINER_MARGIN_SECONDS = 600
STALE_CONTAINER_INTERVAL_SECONDS = 600
STALE_TRIAL_QUIET_SECONDS = 600
_COMPOSE_PROJECT_LABEL = "com.docker.compose.project"


def parse_container_list(text: str, now: float) -> list[dict[str, Any]]:
    """Parse `docker ps -a --format '{{json .}}'` (Docker: one JSON object per line, Labels a "k=v,k=v" string;
    Podman: Labels a dict, Created epoch seconds, output may be one JSON array). Returns [{id, project, age_s}]; a
    container without a readable project or creation time is left out."""
    text = text.strip()
    try:
        raw = json.loads(text) if text.startswith("[") else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    except ValueError:
        return []
    out: list[dict[str, Any]] = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        labels, names = c.get("Labels"), c.get("Names")
        project = labels.get(_COMPOSE_PROJECT_LABEL) if isinstance(labels, dict) else None
        if not project and isinstance(labels, str):
            m = re.search(rf"(?:^|,){re.escape(_COMPOSE_PROJECT_LABEL)}=([^,]+)", labels)
            project = m.group(1) if m else None
        if not project:  # compose v2 names the container <project>-<service>-<n>
            name = names[0] if isinstance(names, list) and names else names
            m = re.match(r"^(.+)-main-1$", name) if isinstance(name, str) else None
            project = m.group(1) if m else None
        created = c.get("Created")
        if not isinstance(created, (int, float)) or isinstance(created, bool):
            m = re.match(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)(?:\.\d+)?\s*([+-]\d{4})?", str(c.get("CreatedAt", "")))
            if not m:
                continue
            try:
                created = datetime.datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3) or '+0000'}",
                                                     "%Y-%m-%d %H:%M:%S %z").timestamp()
            except ValueError:
                continue
        cid = c.get("ID") or c.get("Id")
        if cid and project:
            out.append({"id": str(cid)[:12], "project": str(project), "age_s": now - float(created)})
    return out


def select_stale_containers(containers: list[dict[str, Any]], trials: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The containers to remove. trials: compose project -> {"limit": seconds or None, "state": "finished" | "gone" |
    "live"}. Pure; unknown projects, unknown limits and live trials are kept."""
    out = []
    for c in containers:
        t = trials.get(c["project"])
        if t and t.get("limit") is not None and c["age_s"] > t["limit"] and t.get("state") in ("finished", "gone"):
            out.append({**c, "state": t["state"], "limit": t["limit"]})
    return out


def task_container_limit(tasks_dir: Path, task: str) -> float | None:
    """agent timeout + verifier timeout (task.toml) + margin. A task name cut to 32 characters in a trial name matches
    by prefix when only one task does. None when the task or its timeouts are not found."""
    d = tasks_dir / task
    if not d.is_dir():
        hits = [p for p in tasks_dir.glob(f"{task}*") if p.is_dir()] if task else []
        d = hits[0] if len(hits) == 1 else d
    try:
        import tomllib
        toml = tomllib.loads((d / "task.toml").read_text())
        return float(toml["agent"]["timeout_sec"]) + float(toml["verifier"]["timeout_sec"]) + STALE_CONTAINER_MARGIN_SECONDS
    except Exception:
        return None


def _harbor_trial_dirs(root: Path, projects: set[str]) -> dict[str, Path]:
    """Harbor trial dirs (<jobs dir>/<job>/<task>__<id>) under root whose name is one of the compose projects.
    Names are matched in lower case (compose project names are). Never descends into a trial dir or into dirs that
    cannot hold one."""
    found: dict[str, Path] = {}
    skip = {".git", ".venv", ".work", "node_modules", "__pycache__", "site-packages"}
    for dp, dns, _ in os.walk(root):
        keep = []
        for d in dns:
            if d in skip:
                continue
            if re.search(r"__[A-Za-z0-9]{7}$", d):  # <task>__<7 characters>; a job dir (2026-12-18__04-55-42) does not match
                proj = re.sub(r"[^a-z0-9_-]", "-", d.lower())
                if proj in projects:
                    found[proj] = Path(dp) / d
                continue
            keep.append(d)
        dns[:] = keep
        if len(found) == len(projects):
            break
    return found


def _trial_state(trial_dir: Path, marker: Path, procs: str | None, now: float) -> str:
    """finished (result.json), gone (no process names marker and nothing in the trial dir changed lately) or live."""
    if (trial_dir / "result.json").is_file():
        return "finished"
    if procs is None or str(marker) in procs:
        return "live"
    newest = 0.0
    try:
        for e in os.scandir(trial_dir):
            newest = max(newest, e.stat().st_mtime)
            if e.is_dir(follow_symlinks=False):
                for e2 in os.scandir(e.path):
                    newest = max(newest, e2.stat().st_mtime)
    except OSError:
        return "live"
    return "live" if now - newest < STALE_TRIAL_QUIET_SECONDS else "gone"


def stale_trial_containers(cfg: dict[str, str], wr: Path, now: float | None = None) -> list[dict[str, Any]]:
    """List (do not remove) the leftover trial containers of this run that the rule above selects."""
    now = time.time() if now is None else now
    if not shutil.which("docker"):
        return []
    rc, out = run_cmd(["docker", "ps", "-a", "--format", "{{json .}}"], check=False, capture_output=True)
    if rc != 0:
        return []
    old = [c for c in parse_container_list(out, now) if c["age_s"] > STALE_CONTAINER_MARGIN_SECONDS]
    if not old:
        return []
    projects = {c["project"] for c in old}
    # project -> (trial dir, marker = what a live process names: PluginRSI attempt dir or Harbor job dir, task name)
    trials: dict[str, tuple[Path, Path, str]] = {}
    for t in sorted((wr / "repos" / "pluginrsi").glob(".work/*/*/run/evaluations/*/tasks/*/attempt_*/harbor/trial")):
        proj = pluginrsi_compose_project(t)
        if proj in projects:
            trials[proj] = (t, t.parents[1], t.parents[3].name)
    rest = projects - set(trials)
    if rest:
        for proj, t in _harbor_trial_dirs(wr, rest).items():
            trials[proj] = (t, t.parent, proj.rpartition("__")[0])
    if not trials:
        return []
    ps = subprocess.run(["ps", "-axo", "args"], capture_output=True, text=True)
    procs = ps.stdout if ps.returncode == 0 else None
    tasks_dir = default_tb21_tasks_dir(cfg)
    info = {proj: {"limit": task_container_limit(tasks_dir, task), "state": _trial_state(t, marker, procs, now)}
            for proj, (t, marker, task) in trials.items()}
    return select_stale_containers(old, info)


class StaleContainerWatch:
    """While a framework runs, every STALE_CONTAINER_INTERVAL_SECONDS remove its leftover trial containers (rule above).
    Docker and Podman (through the `docker` command). A failed check is logged and never stops the run."""

    def __init__(self, cfg: dict[str, str], wr: Path, label: str, interval: float = STALE_CONTAINER_INTERVAL_SECONDS):
        self.cfg, self.wr, self.label, self.interval = cfg, wr, label, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                hits = stale_trial_containers(self.cfg, self.wr)
                for h in hits:
                    print(f"[{self.label}] removing leftover container {h['id']} ({h['project']}): age {h['age_s'] / 3600:.1f} h > "
                          f"limit {h['limit'] / 3600:.1f} h, trial {h['state']}")
                if hits:
                    remove_compose_containers([[h["id"], h["project"]] for h in hits])
            except Exception as exc:
                print(f"[{self.label}][warn] leftover container check failed: {type(exc).__name__}: {exc}")


def pluginrsi_chat_json_mode(cfg: dict[str, str], proposer_model: str) -> str | None:
    """PLUGINRSI_CHAT_JSON_MODE -> upstream proposer.agent.chat_json_mode. Upstream's json_proposer sends
    response_format {"type": "json_object"}; Anthropic's OpenAI-compatible endpoint accepts only json_schema (HTTP 400,
    smoke 5: every proposal failed). Upstream's knob for such providers is `prompt` (the JSON-object rule goes into a
    system message; .claude/skills/pluginrsi-reproduce/reference.md). auto (default) = prompt for a claude-* proposer,
    else upstream's value (None = unchanged); native / prompt force it."""
    raw = (cfg.get("PLUGINRSI_CHAT_JSON_MODE", "auto") or "auto").strip().lower()
    if raw == "auto":
        return "prompt" if strip_provider_prefix(proposer_model).lower().startswith("claude-") else None
    if raw in ("native", "prompt"):
        return raw
    raise ValueError(f"PLUGINRSI_CHAT_JSON_MODE must be auto, native or prompt, got {raw!r}")


PLUGINRSI_PROPOSER_MODULES = {"json": "pluginrsi.search.json_proposer",
                              "structured": "pluginrsi.search.structured_proposer"}


def pluginrsi_proposer(cfg: dict[str, str], proposer_model: str) -> str | None:
    """PLUGINRSI_PROPOSER -> upstream proposer.command module. Upstream runs json_proposer (response_format
    json_object). Gemini 4 smoke: all 8 local proposals invalid with it on both models (turn 2 returned
    MALFORMED_FUNCTION_CALL or an undeclared function_call, also with chat_json_mode prompt); upstream's
    structured_proposer (json_schema) made working edits. auto (default) = structured for a gemini-* proposer,
    else upstream's command (None = unchanged); json / structured force it."""
    raw = (cfg.get("PLUGINRSI_PROPOSER", "auto") or "auto").strip().lower()
    if raw == "auto":
        return "structured" if strip_provider_prefix(proposer_model).lower().startswith("gemini") else None
    if raw in PLUGINRSI_PROPOSER_MODULES:
        return raw
    raise ValueError(f"PLUGINRSI_PROPOSER must be auto, json or structured, got {raw!r}")


PLUGINRSI_CLAUDE_SOLVER_MAX_OUTPUT_TOKENS = 32768
PLUGINRSI_SECONDS_PER_32K_TOKENS = 360.0


def pluginrsi_solver_max_output_tokens(cfg: dict[str, str], solver_model: str) -> int | None:
    """PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS -> upstream solver.max_output_tokens (8192). Smoke 6: a Haiku 5.5 solver on
    adaptive-rejection-sampler wrote one tool call longer than 8192 tokens; the endpoint returned finish_reason length
    with no text and no tool call, all 4 attempts alike, so every attempt ended as infra_error and held-out was
    invalid. User decision 2026-12-12: raise it for Claude. auto (default) = 32768 for a claude-* solver, else
    upstream's value (None = unchanged); upstream = unchanged; an integer forces it."""
    raw = (cfg.get("PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS", "auto") or "auto").strip().lower()
    if raw == "auto":
        return PLUGINRSI_CLAUDE_SOLVER_MAX_OUTPUT_TOKENS if strip_provider_prefix(solver_model).lower().startswith("claude-") else None
    if raw == "upstream":
        return None
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    raise ValueError(f"PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS must be auto, upstream or a positive integer, got {raw!r}")


PLUGINRSI_GEMINI_PROPOSER_RESERVE_CALLS = 8
PLUGINRSI_FULL_MIN_VALID_RATIO = 0.9  # upstream terminal_bench.yaml: 0.9322033898305084
# Upstream proposer.timeout_seconds is 1800. On the DeepSeek full run the iteration-5 recomposition proposer took 29.9 min
# and hit it (stop reason proposal_infra_error); another took 26.2 min.
PLUGINRSI_PROPOSER_TIMEOUT_SECONDS = 3600
# The seed harness's terminal tool runs each shell command with a 180 s limit (tool/terminal/v0001 plugin.yaml default).
# A command over it raises InfraError and voids the whole trial; on the DeepSeek full run five train tasks (long builds,
# e.g. `opam install` in compile-compcert) lost both attempts this way and the seed evaluation fell under the valid-row
# threshold. The kit runs a copy of the upstream seed whose terminal config sets 600 s (user decision 2026-12-18).
PLUGINRSI_TERMINAL_TIMEOUT_SECONDS = 600
PLUGINRSI_UPSTREAM_SEED = "seeds/agents/terminal_bench_2_1/v0001"
PLUGINRSI_KIT_SEED = "seeds/agents/terminal_bench_2_1_kit/v0001"


def write_pluginrsi_kit_seed(pr: Path) -> Path:
    """Copy the upstream TB2.1 seed harness to PLUGINRSI_KIT_SEED with terminal timeout_seconds set; returns the copy.
    Rewritten on every run so it always follows the upstream seed."""
    src, dst = pr / PLUGINRSI_UPSTREAM_SEED, pr / PLUGINRSI_KIT_SEED
    shutil.copytree(src, dst, dirs_exist_ok=True)
    block = "  terminal:\n    ref: tool/terminal/v0001\n    config: {}\n"  # upstream harness.yaml, kept as text (no yaml here)
    text = (src / "harness.yaml").read_text()
    if text.count(block) != 1:
        raise RuntimeError(f"PluginRSI seed harness.yaml changed upstream; cannot set the terminal timeout in {src}")
    (dst / "harness.yaml").write_text(text.replace(
        block, f"  terminal:\n    ref: tool/terminal/v0001\n    config: {{timeout_seconds: {PLUGINRSI_TERMINAL_TIMEOUT_SECONDS}}}\n"))
    return dst
PLUGINRSI_GEMINI_PROPOSER_CONTEXT_BYTES = 524288  # schemas.py default; terminal_bench.yaml lowers it to 196608
PLUGINRSI_MIN_CONTEXT_BYTES = 16384  # schemas.py ProposerConfig.context_max_bytes ge


def _pluginrsi_auto_int(cfg: dict[str, str], key: str, proposer_model: str, gemini_value: int, minimum: int) -> int | None:
    raw = (cfg.get(key, "auto") or "auto").strip().lower()
    if raw == "auto":
        return gemini_value if strip_provider_prefix(proposer_model).lower().startswith("gemini") else None
    if raw == "upstream":
        return None
    if raw.isdigit() and int(raw) >= minimum:
        return int(raw)
    raise ValueError(f"{key} must be auto, upstream or an integer >= {minimum}, got {raw!r}")


def pluginrsi_proposer_budget_reserve_calls(cfg: dict[str, str], proposer_model: str) -> int | None:
    """PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS -> upstream proposer.budget_reserve_calls (0). Gemini 4 smoke: all 8
    mutation branches only read (0 write_file), half hit BudgetExceeded. With reserve_calls > 0 the proposer is told to
    stop reading and submit in its last calls (text_proposer.py). auto = 8 for a gemini-* proposer, else upstream
    (None = unchanged); upstream = unchanged; an integer forces it."""
    return _pluginrsi_auto_int(cfg, "PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS", proposer_model,
                               PLUGINRSI_GEMINI_PROPOSER_RESERVE_CALLS, 0)


def pluginrsi_proposer_context_max_bytes(cfg: dict[str, str], proposer_model: str) -> int | None:
    """PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES -> upstream proposer.context_max_bytes (terminal_bench.yaml: 196608).
    auto = 524288 for a gemini-* proposer, else upstream (None = unchanged); upstream = unchanged; an integer
    >= 16384 (the schema minimum) forces it."""
    return _pluginrsi_auto_int(cfg, "PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES", proposer_model,
                               PLUGINRSI_GEMINI_PROPOSER_CONTEXT_BYTES, PLUGINRSI_MIN_CONTEXT_BYTES)


def apply_pluginrsi_d1(d: dict[str, Any], p: dict[str, Any]) -> int:
    """Apply the kit's overrides to the upstream configs/terminal_bench.yaml dict, in place (decision D1, 2026-12-12).

    Search settings stay upstream (feedback_batch_size 20, local_failure_tasks 10, offspring_per_phase 8,
    recomposition_offspring 1, parallel_heldout true, proposer concurrency 20 and reasoning_effort xhigh) except:
    iterations = p["iters"] (user: 20, upstream 15); task files = the aligned 57 train rows (k=1) and the 30 held-out
    tasks x 3 rows; evaluation.concurrency = kit CONCURRENCY, and below upstream's 128 the three whole-evaluation /
    whole-branch wall-clock limits are off; full_min_valid_ratio 0.9 (upstream 0.932); local Docker with a per-trial
    compose project; models.
    max_task_rollouts = planned bound x (1 + infra_retry_attempts): each planned rollout may be retried once on infra
    errors (infra_retry_attempts 1 upstream), which the planned bound does not count. Returns the planned bound.
    Small train sets (S2): every mutation branch draws feedback_batch_size tasks from the valid rows of the incumbent's
    full evaluation (search/mutation.py:64-68), and a full evaluation counts as valid with as few as
    ceil(rows x full_min_valid_ratio) valid rows. So feedback_batch_size is capped at that number; local_failure_tasks
    = min(upstream, batch - 1) (schemas.py:71 needs local_failure_tasks < feedback_batch_size). With 22 or more rows
    (full run: 57) nothing changes.
    """
    ex, se, ev = d["experiment"], d["search"], d["evaluation"]
    n_rows = int(p["n_train_rows"])
    if n_rows < 2:
        raise ValueError(f"PluginRSI needs at least 2 train tasks (one failed and one solved slot per feedback "
                         f"batch); got {n_rows}. Set ALIGNED_TRAIN_TASKS >= 2.")
    min_valid = max(2, math.ceil(n_rows * PLUGINRSI_FULL_MIN_VALID_RATIO - 1e-12))
    if min_valid < int(se["feedback_batch_size"]):
        old_b, old_l = int(se["feedback_batch_size"]), int(se["local_failure_tasks"])
        se["feedback_batch_size"] = min_valid
        se["local_failure_tasks"] = min(old_l, min_valid - 1)
        print(f"[pluginrsi][note] {n_rows} train rows: a valid full evaluation may have only {min_valid} valid rows, "
              f"so feedback_batch_size {min_valid} (upstream {old_b}), local_failure_tasks "
              f"{se['local_failure_tasks']} (upstream {old_l})")
    ex["name"] = p["name"]
    ex["env_files"] = [p["env_file"]]
    ex["expected_feedback_tasks"] = p["n_train_rows"]
    ex["expected_selection_tasks"] = p["n_train_rows"]
    ex["expected_heldout_tasks"] = p["n_heldout_rows"]
    se["iterations"] = int(p["iters"])
    ev["feedback_tasks"] = p["train_jsonl"]
    ev["selection_tasks"] = p["train_jsonl"]
    ev["heldout_tasks"] = p["heldout_jsonl"]
    # Wall-clock limits on a whole evaluation (screening: local_timeout_seconds; feedback, selection and held-out:
    # evaluation_timeout_seconds; evaluation/runner.py:140) and on a whole mutation branch (proposal + screening:
    # search.local_branch_timeout_seconds; search/mutation.py:133) include the wait for one of the
    # evaluation.concurrency worker slots. Upstream sized them for its 128 slots. With fewer slots the wait grows with
    # the queue (90 held-out rows at 6 slots: ~10k-13.5k s, limit 3600 s) and with whatever else runs in parallel, so
    # no fixed value fits. Below upstream concurrency they are off (None, the schema default). Each trial (worker
    # phase limits) and each proposal (proposer.timeout_seconds) keep their own upstream limits.
    if int(p["concurrency"]) < int(ev["concurrency"]):
        for sect, key in ((ev, "evaluation_timeout_seconds"), (ev, "local_timeout_seconds"),
                          (se, "local_branch_timeout_seconds")):
            if key in sect:
                sect[key] = None
    ev["concurrency"] = int(p["concurrency"])
    # Valid-row threshold for selection and held-out (evaluation/runner.py quality_threshold). Upstream 0.932 (55 of
    # its 59 rows) needs 54 of our 57; the lab DeepSeek run stopped at seed selection with 52 (5 tasks lost to
    # 180 s command timeouts). Same value as min_valid_ratio (screening) and as the lab rerun.
    ev["full_min_valid_ratio"] = PLUGINRSI_FULL_MIN_VALID_RATIO
    bo = ev.setdefault("benchmark_options", {})
    # Local Docker with one compose project per trial. PluginRSI names every Harbor trial "trial"
    # (evaluation/benchmarks/terminal_bench.py), so with type: docker all concurrent attempts share the compose
    # project "trial__env" and remove each other's containers (smoke 4). Upstream's custom-environment knob
    # (environment.import_path + benchmark_options.module_paths, reference.md) selects a DockerEnvironment subclass
    # that only adds a per-trial suffix to the project name; PluginRSI and Harbor code stay unchanged.
    bo["environment"] = {"import_path": PLUGINRSI_DOCKER_ENV}
    bo["module_paths"] = [*(bo.get("module_paths") or []), str(PLUGINRSI_HARBOR_DIR)]
    # Upstream ships worker_python: '' and its runner uses options.get("worker_python", sys.executable), so ''
    # reaches subprocess (PermissionError). Empty means "the launcher's interpreter" (upstream reference.md), which
    # is the PluginRSI venv python. Keep the venv path as is (experiment.py must not resolve the symlink).
    if not bo.get("worker_python") and p.get("worker_python"):
        bo["worker_python"] = p["worker_python"]
    d["solver"]["model"] = p["solver_model"]
    d["proposer"]["agent"]["model"] = p["proposer_model"]
    d["proposer"]["timeout_seconds"] = PLUGINRSI_PROPOSER_TIMEOUT_SECONDS
    if d.get("seed") == PLUGINRSI_UPSTREAM_SEED:  # the copy with the 600 s terminal limit (write_pluginrsi_kit_seed)
        d["seed"] = PLUGINRSI_KIT_SEED
    if p.get("proposer_chat_json_mode"):
        d["proposer"]["agent"]["chat_json_mode"] = p["proposer_chat_json_mode"]
    if p.get("proposer_module"):
        # pluginrsi_proposer; search/proposer.py:79-81 runs the command with the PluginRSI python
        d["proposer"]["command"] = ["python3", "-m", PLUGINRSI_PROPOSER_MODULES[p["proposer_module"]]]
        if p["proposer_module"] == "structured" and d["proposer"]["agent"].get("chat_json_mode") == "prompt":
            # model_transports.py _chat_request: prompt mode emulates json_object only and refuses a JSON Schema
            raise ValueError("PLUGINRSI_PROPOSER=structured needs chat_json_mode native; upstream's prompt mode "
                             "refuses json_schema (set PLUGINRSI_CHAT_JSON_MODE=native)")
    # Proposer options read by loop.py proposer_options(): proposer.budget_reserve_calls / proposer.context_max_bytes
    for key in ("budget_reserve_calls", "context_max_bytes"):
        if p.get("proposer_" + key) is not None:
            d["proposer"][key] = int(p["proposer_" + key])
    # Solver output cap (pluginrsi_solver_max_output_tokens). solver.timeout_seconds is the per-request HTTP timeout
    # (model_transports.py); it grows with the cap at 360 s per 32768 tokens (upstream proposer: 16384 tokens /
    # 360 s; Haiku 5.5 measured ~205 tokens/s), never below upstream's 180 s.
    if p.get("solver_max_output_tokens"):
        so = d["solver"]
        so["max_output_tokens"] = int(p["solver_max_output_tokens"])
        so["timeout_seconds"] = max(float(so.get("timeout_seconds") or 0),
                                    PLUGINRSI_SECONDS_PER_32K_TOKENS * so["max_output_tokens"] / 32768)
    planned = pluginrsi_planned_rollouts(d, p["n_train_rows"], p["n_heldout_rows"])
    se["max_task_rollouts"] = planned * (1 + int(ev.get("infra_retry_attempts") or 0))
    return planned


def run_pluginrsi(cfg: dict[str, str], iters: int, spec: ModelSpec, snap_dir: Path) -> Path:
    wr = work_root(cfg)
    pr = wr / "repos" / "pluginrsi"
    if not pr.exists():
        raise FileNotFoundError(f"Run `./rsi_kit.sh download pluginrsi` first ({pr} missing)")
    if not shutil.which("docker"):
        raise RuntimeError("pluginrsi (TB2.1) requires Docker")

    views = _resolve_tb21_views(cfg, wr)
    m_train = views["m_train"]
    for old_key in ("PLUGINRSI_OFFSPRING", "PLUGINRSI_FEEDBACK_BATCH"):
        if cfg.get(old_key, "").strip():
            print(f"[pluginrsi][note] {old_key} is ignored: PluginRSI search uses the upstream configs/terminal_bench.yaml values (D1).")

    e_key, e_base = spec.api_for(spec.proposer_provider, cfg)
    s_key, s_base = spec.api_for(spec.solver_provider, cfg)
    conc = int(cfg.get("CONCURRENCY", "6"))
    safe_run_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{spec.slug}_tb21_m{m_train}_{iters}r").strip("_") or f"run_{iters}r"
    run_name = f"{spec.slug}_tb21_m{m_train}_{iters}r"
    py = str(pr / ".venv" / "bin" / "python")

    env_dir = wr / "pluginrsi_env"
    env_dir.mkdir(parents=True, exist_ok=True)
    env_file = env_dir / f"{safe_run_id}.env"
    env_file.write_text(
        f"SOLVER_API_KEY={s_key}\n"
        f"SOLVER_BASE_URL={s_base}\n"
        f"EVOLVER_API_KEY={e_key}\n"
        f"EVOLVER_BASE_URL={e_base}\n"
    )
    try:
        os.chmod(env_file, 0o600)
    except OSError:
        pass

    custom_cfg = pr / "configs" / f"mai_{safe_run_id}.yaml"
    d1_params = {
        "name": "mai_" + safe_run_id, "env_file": str(env_file),
        "n_train_rows": views["pluginrsi_train_rows"], "n_heldout_rows": views["pluginrsi_heldout_rows"],
        "iters": iters, "train_jsonl": str(views["pluginrsi_train_jsonl"]),
        "heldout_jsonl": str(views["pluginrsi_heldout_jsonl"]), "concurrency": conc,
        "solver_model": spec.solver_model, "proposer_model": spec.proposer_model, "worker_python": py,
        "proposer_chat_json_mode": pluginrsi_chat_json_mode(cfg, spec.proposer_model),
        "solver_max_output_tokens": pluginrsi_solver_max_output_tokens(cfg, spec.solver_model),
        "proposer_module": pluginrsi_proposer(cfg, spec.proposer_model),
        "proposer_budget_reserve_calls": pluginrsi_proposer_budget_reserve_calls(cfg, spec.proposer_model),
        "proposer_context_max_bytes": pluginrsi_proposer_context_max_bytes(cfg, spec.proposer_model),
    }
    if d1_params["proposer_budget_reserve_calls"] is not None or d1_params["proposer_context_max_bytes"] is not None:
        print(f"[pluginrsi] proposer budget_reserve_calls={d1_params['proposer_budget_reserve_calls']} "
              f"context_max_bytes={d1_params['proposer_context_max_bytes']} (None = upstream; "
              f"PLUGINRSI_PROPOSER_BUDGET_RESERVE_CALLS / PLUGINRSI_PROPOSER_CONTEXT_MAX_BYTES)")
    if d1_params["proposer_chat_json_mode"]:
        print(f"[pluginrsi] proposer chat_json_mode: {d1_params['proposer_chat_json_mode']} (PLUGINRSI_CHAT_JSON_MODE)")
    if d1_params["proposer_module"]:
        print(f"[pluginrsi] proposer: {PLUGINRSI_PROPOSER_MODULES[d1_params['proposer_module']]} (PLUGINRSI_PROPOSER)")
    if d1_params["solver_max_output_tokens"]:
        print(f"[pluginrsi] solver max_output_tokens: {d1_params['solver_max_output_tokens']} (upstream 8192; "
              f"PLUGINRSI_SOLVER_MAX_OUTPUT_TOKENS), per-request timeout scaled with it")
    patch_code = f"""
import json, sys
import yaml
sys.path.insert(0, {str(BIN_DIR)!r})
import runner
runner.write_pluginrsi_kit_seed(runner.Path({str(pr)!r}))
d = yaml.safe_load(open({str(pr / 'configs' / 'terminal_bench.yaml')!r}))
planned = runner.apply_pluginrsi_d1(d, json.loads({json.dumps(d1_params)!r}))
yaml.safe_dump(d, open({str(custom_cfg)!r}, 'w'), sort_keys=False)
print(f"[pluginrsi] planned rollouts {{planned}}, max_task_rollouts {{d['search']['max_task_rollouts']}}")
"""
    run_cmd([py, "-c", patch_code], cwd=pr)

    env = base_api_env(cfg)
    env["SOLVER_API_KEY"] = s_key
    env["SOLVER_BASE_URL"] = s_base
    env["EVOLVER_API_KEY"] = e_key
    env["EVOLVER_BASE_URL"] = e_base

    run_id = f"{safe_run_id}_{int(time.time())}"
    _, prep_out = run_cmd(
        [py, "scripts/experiment.py", "prepare", "--config", str(custom_cfg), "--run-id", run_id],
        cwd=pr, env=env, capture_output=True,
    )
    prepared_dir: Path | None = None
    for line in reversed(prep_out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                prepared_dir = Path(json.loads(line)["experiment"]).resolve()
                break
            except Exception:
                pass
    if prepared_dir is None:
        cand_dirs = sorted((pr / "runs" / f"mai_{safe_run_id}").glob("*")) if (pr / "runs" / f"mai_{safe_run_id}").is_dir() else []
        if not cand_dirs:
            raise RuntimeError(f"PluginRSI prepare did not report an experiment directory:\n{prep_out[-500:]}")
        prepared_dir = cand_dirs[-1].resolve()

    snap_src = prepared_dir / "code_snapshot" / "src"
    run_env = env.copy()
    run_env["PYTHONPATH"] = str(snap_src) + (os.pathsep + run_env["PYTHONPATH"] if run_env.get("PYTHONPATH") else "")
    full_exp_script = prepared_dir / "code_snapshot" / "scripts" / "run_full_experiment.py"
    try:
        run_cmd(
            [
                py, "-u", str(full_exp_script),
                "--config", str(prepared_dir / "config.yaml"),
                "--env-file", str(env_file),
                "--report-on-budget-stop",
            ],
            cwd=pr, env=run_env, timeout=max_run_seconds(cfg),
        )
    except Exception as err:
        _try_collect_partial("pluginrsi", prepared_dir, run_name, snap_dir, spec.proposer_model, spec.solver_model, err)
    finally:
        try:
            pluginrsi_cleanup_compose_projects(sorted(pr.glob(f".work/*/{run_id}/run/evaluations")))
        except Exception as exc:  # cleanup must never hide the run's own result or error
            print(f"[pluginrsi][warn] leftover container cleanup failed: {type(exc).__name__}: {exc}")
    return _collect_snapshot("pluginrsi", prepared_dir, run_name, snap_dir, proposer_model=spec.proposer_model, solver_model=spec.solver_model)


def run_ahe(cfg: dict[str, str], iters: int, spec: ModelSpec, snap_dir: Path) -> Path:
    """Run AHE strictly on aligned TB2.1 split via `ahe_evo.py` (Debian Linux rootful & rootless Docker compatible)."""
    wr = work_root(cfg)
    views = _resolve_tb21_views(cfg, wr)
    m_train = views["m_train"]
    explicit_ahe_evo = cfg.get("AHE_EVO_RUN_DIR", "").strip()
    if explicit_ahe_evo:
        ahe_evo_dir = Path(explicit_ahe_evo).expanduser().resolve()
    elif (wr / "repos" / "ahe-evo-run" / "ahe_evo.py").is_file():
        ahe_evo_dir = (wr / "repos" / "ahe-evo-run").resolve()
    else:
        ahe_evo_dir = (KIT_DIR.parent / "ahe-evo-run").resolve()
    ahe_evo_py = ahe_evo_dir / "ahe_evo.py"
    if not ahe_evo_py.is_file():
        raise FileNotFoundError(
            f"AHE local-Docker adapter `ahe_evo.py` not found at {ahe_evo_dir}. "
            "Run `./rsi_kit.sh download ahe` or set AHE_EVO_RUN_DIR in config.env."
        )
    if not shutil.which("docker"):
        raise RuntimeError("ahe (TB2.1 local Docker) requires Docker")

    run_name = f"{spec.slug}_tb21_m{m_train}_{iters}r"
    p_key, p_base = spec.api_for(spec.proposer_provider, cfg)
    s_key, s_base = spec.api_for(spec.solver_provider, cfg)
    out_root = wr / "ahe_out"
    out_root.mkdir(parents=True, exist_ok=True)
    run_out = out_root / run_name
    move_aside_previous(cfg, [run_out], "ahe")
    tb_dir = default_tb21_tasks_dir(cfg)

    py_cand = ahe_evo_dir / ".venv" / "bin" / "python"
    py = str(py_cand if py_cand.exists() else (wr / "repos" / "ahe" / ".venv" / "bin" / "python"))
    if not Path(py).exists():
        py = sys.executable

    sandbox_mode = cfg.get("AGENT_SANDBOX", "").strip()
    if not sandbox_mode:
        sandbox_mode = "bwrap" if shutil.which("bwrap") else "off"
        if sandbox_mode == "off":
            print("[ahe][WARN] `bwrap` (bubblewrap) not found; running with AGENT_SANDBOX=off (install via `sudo apt install bubblewrap` for isolation).")

    ahe_root = ahe_evo_dir.parent
    env = base_api_env(cfg)
    env["USE_BP_E2B"] = "False"
    env["AGENT_SANDBOX"] = sandbox_mode
    env["TMPDIR"] = str(run_out / "tmp")
    env["PYTHONPATH"] = f"{ahe_root / 'ahe-run'}{os.pathsep}{ahe_evo_dir}" + (
        f"{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PATH"] = f"{Path(py).parent}{os.pathsep}{env.get('PATH', '')}"
    env["AHE_SOLVER_API_KEY"] = s_key
    env["AHE_EVOLVE_API_KEY"] = p_key

    prebaked_prefix = cfg.get("AHE_PREBAKED_IMAGE_PREFIX", "").strip()
    ahe_tb_dir = (
        ahe_prebaked_tasks_dir(tb_dir, wr, prebaked_prefix, list(dict.fromkeys(views["train_ids"] + views["heldout_ids"])))
        if prebaked_prefix else tb_dir
    )
    if prebaked_prefix:
        print(f"[ahe] using pre-baked images with prefix {prebaked_prefix} -> {ahe_tb_dir}")
    conc = int(cfg.get("AHE_CONCURRENCY") or cfg.get("CONCURRENCY", "6"))
    prep_cmd = [
        py, str(ahe_evo_py), "prepare",
        "--run-dir", str(run_out),
        "--mode", "split",
        "--task-dir", str(ahe_tb_dir),
        "--iterations", str(iters),
        "--k", str(views["k_search"]),
        "--concurrency", str(conc),
        "--heldout-k", str(views["k_heldout"]),
        "--install", cfg.get("AHE_INSTALL", "local"),
        "--solver-model", spec.solver_model,
        "--solver-effort", cfg.get("SOLVER_EFFORT", "medium"),
        "--solver-base-url", s_base.rstrip("/"),
        "--solver-key-var", "AHE_SOLVER_API_KEY",
        "--solver-api-type", cfg.get("AHE_API_TYPE", "openai_chat_completion"),
        "--evolve-model", spec.proposer_model,
        "--evolve-effort", cfg.get("EVOLVE_EFFORT", "high"),
        "--evolve-base-url", p_base.rstrip("/"),
        "--evolve-key-var", "AHE_EVOLVE_API_KEY",
        "--evolve-api-type", cfg.get("AHE_API_TYPE", "openai_chat_completion"),
        "--adb-model", spec.proposer_model,
        "--adb-base-url", p_base.rstrip("/"),
        "--adb-key-var", "AHE_EVOLVE_API_KEY",
        "--adb-concurrency", str(conc),
    ]
    tpr = cfg.get("AHE_TARGET_PASS_RATE", "").strip()
    if tpr:
        # upstream stops when the search pass rate reaches the target (default 0.95, evolve.py:4404) before the
        # evolve step; smoke tests whose few tasks all pass set 1.01 so ADB and the evolve agent still run
        prep_cmd += ["--target-pass-rate", str(float(tpr))]
    if ahe_drop_sampling(cfg, spec.solver_model):
        prep_cmd.append("--drop-sampling")
        print("[ahe] solver: --drop-sampling (no temperature / top_p; AHE_DROP_SAMPLING)")
    try:
        if not (run_out / "run.json").exists():
            run_cmd(prep_cmd, cwd=ahe_evo_dir, env=env, timeout=300)
            if m_train < 57:
                ts_dir = run_out / "tasks-search"
                allowed = set(views["train_ids"])
                if ts_dir.is_dir():
                    for link in list(ts_dir.iterdir()):
                        if link.name not in allowed:
                            link.unlink()
                rj = run_out / "run.json"
                if rj.is_file():
                    meta = json.loads(rj.read_text())
                    meta["n_search_tasks"] = m_train
                    rj.write_text(json.dumps(meta, indent=1) + "\n")
        ahe_apply_proposer_sampling(py, run_out / "config.yaml", ahe_evo_dir / ".build" / "adb_src",
                                    ahe_drop_sampling(cfg, spec.proposer_model, "AHE_EVOLVE_DROP_SAMPLING"))
        search_timed_out = {"v": False}

        def ahe_search() -> None:
            try:
                run_cmd([py, str(ahe_evo_py), "run", "--run-dir", str(run_out), "--start-iteration", "1"],
                        cwd=ahe_evo_dir, env=env, timeout=max_run_seconds(cfg))
            except Exception as err:
                search_timed_out["v"] = "timed out" in str(err).lower()
                raise

        def ahe_heldout() -> None:
            if cfg.get("AHE_POSTEVAL_HELDOUT", "1").strip() == "1" and (run_out / "run.json").exists():
                if search_timed_out["v"]:
                    ahe_mark_killed_loop(run_out)
                ahe_stage_heldout_dir(run_out, ahe_tb_dir, views["heldout_ids"])
                run_cmd([py, str(ahe_evo_py), "posteval", "--run-dir", str(run_out), "--set", "heldout"],
                        cwd=ahe_evo_dir, env=env, timeout=max_run_seconds(cfg))

        run_search_then_heldout(ahe_search, ahe_heldout, "ahe")
    except Exception as err:
        _try_collect_partial("ahe", run_out, run_name, snap_dir, spec.proposer_model, spec.solver_model, err)
    return _collect_snapshot("ahe", run_out, run_name, snap_dir, proposer_model=spec.proposer_model, solver_model=spec.solver_model)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def ahe_mark_killed_loop(run_out: Path) -> bool:
    """R2: ahe_evo.py posteval refuses without loop_exit.json (ahe_evo.py:454-457), which cmd_run writes only in its
    finally block (409-415); the kit's MAX_RUN_SECONDS SIGTERM to the process group skips it. When loop.pid's
    process is no longer alive and loop_exit.json is missing, write it with the upstream fields. Never while the
    pid is alive. Returns True when written."""
    ex, pid_fp = run_out / "loop_exit.json", run_out / "loop.pid"
    if ex.exists() or not pid_fp.is_file():
        return False
    try:
        pid = int(pid_fp.read_text().strip())
    except ValueError:
        return False
    if _pid_alive(pid):
        print(f"[ahe][warn] loop pid {pid} still alive; not writing {ex}")
        return False
    finished = datetime.datetime.now().astimezone().isoformat(timespec="seconds")  # same format as ahe_evo.now()
    ex.write_text(json.dumps({"status": "killed", "finished": finished, "pid": pid, "start_iteration": 1,
                              "killed_by": "rsi_kit MAX_RUN_SECONDS"}))
    print(f"[ahe] wrote {ex} (loop pid {pid} was killed by the kit timeout)")
    return True


def ahe_stage_heldout_dir(run_out: Path, tb_dir: Path, heldout_ids: list[str], full_ids: list[str] | None = None) -> None:
    """ahe_evo.py posteval uses run/tasks-heldout if it exists, else links all 30 split.json held-out ids
    (ahe_evo.py:468-472). Pre-create it with the kit's held-out ids only when they differ from the full split
    held-out list (ALIGNED_HELDOUT_TASKS smoke tests, R6b); a full run keeps upstream behaviour. A tasks-heldout dir
    with other ids (an earlier setting) is moved to tasks-heldout.prev<N> and heldout/ to heldout.prev<N> (same N),
    so posteval does not reuse done.json results of the old setting (R6a). Nothing is deleted."""
    if full_ids is None:
        full_ids = list(json.loads(DEFAULT_SPLIT_PATH.read_text())["heldout"])
    hdir = run_out / "tasks-heldout"
    if hdir.is_dir():
        if sorted(p.name for p in hdir.iterdir()) == sorted(heldout_ids):
            return
        n = 1
        while (run_out / f"tasks-heldout.prev{n}").exists() or (run_out / f"heldout.prev{n}").exists():
            n += 1
        hdir.rename(run_out / f"tasks-heldout.prev{n}")
        if (run_out / "heldout").exists():
            (run_out / "heldout").rename(run_out / f"heldout.prev{n}")
        print(f"[ahe] held-out ids changed: moved tasks-heldout (and heldout/) aside as .prev{n}")
    if sorted(heldout_ids) == sorted(full_ids):
        return
    hdir.mkdir(parents=True)
    for tid in heldout_ids:
        (hdir / tid).symlink_to(tb_dir / tid)


MODULARRSI_ALL_SLOTS = ("agent_loop", "context_mgmt", "observation", "tools", "verification")


def modularrsi_slot_snap_dirs(cfg: dict[str, str], snap_dir: Path) -> list[tuple[str, Path]]:
    """(slot, snapshot dir) for each selected ModularRSI slot; one slot writes to snap_dir itself."""
    raw_mod = cfg.get("MODULARRSI_MODULE", "all").strip() or "all"
    slots = list(MODULARRSI_ALL_SLOTS) if raw_mod.lower() == "all" else [s.strip() for s in raw_mod.split(",") if s.strip()]
    if len(slots) == 1:
        return [(slots[0], snap_dir)]
    return [(slot, snap_dir.parent / f"{snap_dir.name}__{slot}") for slot in slots]


def modularrsi_merged_snap_dir(snap_dir: Path) -> Path:
    """Snapshot dir of the merged per-round ModularRSI libraries (D2 held-out curve)."""
    return snap_dir.parent / f"{snap_dir.name}__merged"


_MRSI_SEED_ARCHIVE_CODE = """
import dataclasses, json, sys
from pathlib import Path
from harbor.agents.terminus_2_modular.library import build_default_library
from harbor.agents.terminus_2_modular import archive as A
lib = build_default_library(modules_root=Path(sys.argv[1]))
Path(sys.argv[2]).write_text(json.dumps([dataclasses.asdict(e) for e in A.seed_from_library(lib, born_gen='gen_0')], indent=1))
"""

_MRSI_SMOKE_CODE = """
import json, sys
from pathlib import Path
out = {}
try:
    from harbor.agents.terminus_2_modular.library import build_default_library
    from harbor.agents.terminus_2_modular.self_evo.smoke_tests import run_fast_smoke
    rep = run_fast_smoke(Path(sys.argv[1]))
    out = dict(passed=rep.passed, failures=[str(f) for f in rep.all_failures()],
               implementations=sorted(f'{i.type}/{i.name}' for i in build_default_library(modules_root=Path(sys.argv[1])).list_infos()))
except Exception as exc:
    out = dict(passed=False, failures=[f'{type(exc).__name__}: {exc}'])
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
"""


def solver_temperature(cfg: dict[str, str], key: str, solver_model: str) -> str | None:
    """Solver temperature setting `key` (S3; MODULARRSI_SOLVER_TEMPERATURE, MH_SOLVER_TEMPERATURE). Claude 5 rejects
    any temperature (HTTP 400). 'auto' (default) = 'unset' for a claude-* solver (provider prefix stripped), else None
    (upstream value is kept); 'unset' = send none; a finite number = that value."""
    raw = (cfg.get(key, "auto") or "auto").strip()
    if raw.lower() == "auto":
        return "unset" if strip_provider_prefix(solver_model).lower().startswith("claude-") else None
    if raw.lower() == "unset":
        return "unset"
    try:
        ok = math.isfinite(float(raw))
    except ValueError:
        ok = False
    if not ok:  # nan / inf parse as floats but are no temperature
        raise ValueError(f"{key} must be auto, unset or a finite number, got {raw!r}")
    return raw


def modularrsi_solver_temperature(cfg: dict[str, str], solver_model: str) -> str | None:
    """MODULARRSI_SOLVER_TEMPERATURE. Upstream ModularRSI sends temperature 0.0 to the solver; the bundled
    task_runner.py reads HARBOR_SOLVER_TEMPERATURE ('unset' = none). See solver_temperature."""
    return solver_temperature(cfg, "MODULARRSI_SOLVER_TEMPERATURE", solver_model)


def modularrsi_gemini_reply_schema(cfg: dict[str, str]) -> str:
    """MODULARRSI_GEMINI_REPLY_SCHEMA: auto (default) | off. The bundled harbor/llms/lite_llm.py reads it as
    HARBOR_GEMINI_REPLY_SCHEMA: auto = for a model name containing 'gemini', a request without response_format and
    without tools asks for a {"reply": "<text>"} JSON schema and the text is unwrapped again; off = never."""
    raw = (cfg.get("MODULARRSI_GEMINI_REPLY_SCHEMA", "auto") or "auto").strip().lower()
    if raw not in ("auto", "off"):
        raise ValueError(f"MODULARRSI_GEMINI_REPLY_SCHEMA must be auto or off, got {raw!r}")
    return raw


def mh_solver_temperature_env(cfg: dict[str, str], solver_model: str, env: dict[str, str]) -> str | None:
    """MH_SOLVER_TEMPERATURE. Upstream scripts/run_eval.sh always passes `--ak temperature=0.7` to harbor (baseline
    and candidate agents; baseline_kira.py puts it into litellm.acompletion). The patched run_eval.sh passes
    `--ak temperature=${RSI_KIT_MH_TEMPERATURE:-0.7}`: 'unset' -> 'null' (harbor parses --ak values as JSON, so the
    agent gets temperature None and LiteLLM sends none), a number -> that value, None -> env not set (0.7)."""
    t = solver_temperature(cfg, "MH_SOLVER_TEMPERATURE", solver_model)
    if t is None:
        env.pop("RSI_KIT_MH_TEMPERATURE", None)
    else:
        env["RSI_KIT_MH_TEMPERATURE"] = "null" if t == "unset" else t
    return t


def ahe_drop_sampling(cfg: dict[str, str], model: str, key: str = "AHE_DROP_SAMPLING") -> bool:
    """AHE_DROP_SAMPLING: pass upstream `ahe_evo.py prepare --drop-sampling` (removes temperature and top_p from the
    solver's code_agent.yaml; upstream sends temperature 0.7, top_p 0.95). 'auto' (default) = on for a claude-*
    solver (Claude 5 rejects any temperature), else off; '1' / '0' force it.
    AHE_EVOLVE_DROP_SAMPLING (key=..., model = proposer) uses the same rule for the proposer side
    (ahe_apply_proposer_sampling)."""
    raw = (cfg.get(key, "auto") or "auto").strip().lower()
    if raw == "auto":
        return strip_provider_prefix(model).lower().startswith("claude-")
    if raw in ("1", "0"):
        return raw == "1"
    raise ValueError(f"{key} must be auto, 1 or 0, got {raw!r}")


AHE_PROPOSER_SAMPLING_CODE = """
import importlib.util, sys, yaml
from pathlib import Path
run_cfg, adb_src_cfg, drop = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
if drop and run_cfg.is_file():
    c = yaml.safe_load(run_cfg.read_text())
    for key in ("evolve_agent", "explore_agent_patch"):
        c.setdefault(key, {}).setdefault("llm_config", {})["temperature"] = None
    run_cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    print("[ahe] proposer: temperature null in config.yaml evolve_agent / explore_agent_patch (AHE_EVOLVE_DROP_SAMPLING)")
if adb_src_cfg:
    spec = importlib.util.find_spec("agent_debugger_core")
    dst = Path(list(spec.submodule_search_locations)[0]) / "runtime" / "agent_config.yaml"
    y = yaml.safe_load(Path(adb_src_cfg).read_text())
    if drop:
        for k in ("temperature", "top_p"):
            y.get("llm_config", {}).pop(k, None)
    dst.write_text(yaml.safe_dump(y, sort_keys=False, allow_unicode=True))
    print(f"[ahe] ADB agent_config.yaml temperature: {y.get('llm_config', {}).get('temperature')}")
"""


def ahe_apply_proposer_sampling(py: str, run_cfg: Path, adb_src: Path, drop: bool) -> None:
    """Claude 5 rejects any temperature. The AHE proposer side sends one from: evolve_agent.yaml (0.7; the run's
    config.yaml patches it through evolve_agent.llm_config), the explore agent (disabled; explore_agent_patch), the
    ADB debugger agent (runtime/agent_config.yaml, 0.4; pip-installed non-editable) and nexau context compaction
    (copies the agent's temperature, llm_config_utils.py:77). With drop: config.yaml sets temperature null in both
    patches (AHE deep_merge keeps the null; nexau omits a None temperature, llm_config.py:183), and the installed
    ADB agent_config.yaml is rewritten from the staged adb_src copy without temperature / top_p. Without drop the
    installed ADB config is rewritten from adb_src unchanged, so a later non-Claude run gets 0.4 back.
    The installed ADB config is shared by every AHE run in this work dir (runs are sequential)."""
    adb_cfg = adb_src / "agent_debugger_core" / "runtime" / "agent_config.yaml"
    run_cmd([py, "-c", AHE_PROPOSER_SAMPLING_CODE, str(run_cfg), str(adb_cfg) if adb_cfg.is_file() else "",
             "1" if drop else "0"])


def modularrsi_slot_run_name(spec: ModelSpec, locked_mod: str, m_train: int, iters: int) -> str:
    return f"{spec.slug}_{locked_mod}_tb21_m{m_train}_{iters}r"


def modularrsi_heldout_root(wr: Path, spec: ModelSpec, m_train: int, iters: int) -> Path:
    return wr / "modularrsi_heldout" / f"{spec.slug}_tb21_m{m_train}_{iters}r"


def run_modularrsi_heldout(cfg: dict[str, str], wr: Path, views: dict[str, Any], spec: ModelSpec, iters: int,
                           slot_roots: dict[str, Path], watch_roots: dict[str, Path], py: str, env: dict[str, str]) -> Path:
    """D2: held-out (30 tasks x HELDOUT_TRIALS) of the merged per-round ModularRSI library, r = 0..iters (+ final).

    Libraries are built by bin/modularrsi_rounds.py build_rounds; a round identical to the previous one reuses its
    result. Job names carry the library hash, so a re-run reuses finished jobs of identical libraries.
    Returns the held-out root (input of the 'modularrsi' collector: rounds_manifest.json).
    """
    import modularrsi_rounds as mrr  # bin/ is on sys.path (runner.py runs from bin/)

    mr = Path(py).parent.parent.parent
    out_root = modularrsi_heldout_root(wr, spec, views["m_train"], iters)
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    count_untriggered = cfg.get("MODULARRSI_COUNT_UNTRIGGERED", "0").strip() == "1"
    archive_mode = cfg.get("MODULARRSI_HELDOUT_ARCHIVE", "promotion").strip() or "promotion"
    if archive_mode not in ("promotion", "reflection"):
        raise ValueError(f"MODULARRSI_HELDOUT_ARCHIVE must be promotion or reflection, got {archive_mode!r}")

    def seed_archive_fn(modules: Path) -> list[dict[str, Any]]:
        fp = out_root / f"seed_archive_{stamp}.json"
        run_cmd([py, "-c", _MRSI_SEED_ARCHIVE_CODE, str(modules), str(fp)], cwd=mr, env=env)
        return json.loads(fp.read_text())

    rounds = mrr.build_rounds(slot_roots, dict(watch_roots), out_root / f"libs_{stamp}", iters, seed_archive_fn,
                              count_untriggered=count_untriggered, archive_mode=archive_mode, collect_errors=True)
    k_h = views["k_heldout"]
    expected = views["n_heldout"] * k_h
    conc = int(cfg.get("CONCURRENCY", "6"))
    jobs_dir = out_root / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    ho_env = env.copy()
    ho_env["PYTHONDONTWRITEBYTECODE"] = "1"
    ho_env.setdefault("HARBOR_MODEL_INFO", mrr.EVALUATE_SH_MODEL_INFO)
    ho_env["PATH"] = f"{Path(py).parent}{os.pathsep}{ho_env.get('PATH', '')}"
    solver_temp = modularrsi_solver_temperature(cfg, spec.proposer_model)
    fp = out_root / "rounds_manifest.json"
    if fp.is_file():
        fp.rename(out_root / f"rounds_manifest.prev_{stamp}.json")

    def write_manifest() -> None:
        # Written after every round: a crash or timeout later keeps the rounds finished so far.
        fp.write_text(json.dumps({
            "n_rounds": iters, "k_heldout": k_h, "n_heldout_tasks": views["n_heldout"],
            "count_untriggered": count_untriggered, "archive_mode": archive_mode,
            "slots": {s: str(r) for s, r in slot_roots.items()}, "watch": {s: str(r) for s, r in watch_roots.items()},
            "rounds": rounds,
        }, indent=1) + "\n")

    write_manifest()
    by_label: dict[str, dict[str, Any]] = {}
    n_run = 0
    for man in rounds:
        lib = Path(man["lib_dir"])
        if man.get("error"):  # merge failed in build_rounds; nothing to evaluate
            by_label[man["label"]] = man
            write_manifest()
            continue
        if man["reused_from"]:
            src = by_label[man["reused_from"]]
            man.update({k: src.get(k) for k in ("score_test", "heldout_job", "heldout_n_trials", "heldout_n_no_reward",
                                                "heldout_n_missing", "heldout_tokens", "heldout_error", "heldout_n_errors")})
            by_label[man["label"]] = man
            write_manifest()
            continue
        base = f"{man['label']}_{man['sha256'][:12]}"
        jname, sc, round_err = base, None, None
        try:
            smoke_fp = lib / "SMOKE.json"
            run_cmd([py, "-c", _MRSI_SMOKE_CODE, str(lib / "gen_0" / "modules"), str(smoke_fp)], cwd=mr, env=env, check=False)
            man["smoke"] = json.loads(smoke_fp.read_text()) if smoke_fp.is_file() else None
            for n_try in range(1, 100):
                jname = base if n_try == 1 else f"{base}_try{n_try}"
                if not (jobs_dir / jname).exists():
                    break
                sc = score_harbor_trials(jobs_dir / jname, views["heldout_ids"], k_h)
                if sc and sc["n_trials"] >= expected:
                    print(f"[modularrsi] held-out {man['label']}: reuse finished job {jobs_dir / jname}")
                    break
                sc = None
            if sc is None:
                cmd = mrr.harbor_heldout_cmd(py, views["heldout_tasks_dir"], env["MODEL"], env["API_BASE"], conc, k_h,
                                             jobs_dir, jname, lib / "gen_0" / "modules", ho_env["HARBOR_MODEL_INFO"],
                                             temperature=solver_temp if solver_temp is not None else "0")
                n_run += 1
                try:
                    run_cmd(cmd, cwd=mr, env=ho_env, timeout=max_run_seconds(cfg), check=False)
                finally:
                    sc = score_harbor_trials(jobs_dir / jname, views["heldout_ids"], k_h)  # trials finished before a timeout still count
        except Exception as err:
            round_err = f"{type(err).__name__}: {err}"
            print(f"[modularrsi][error] held-out {man['label']}: {round_err}")
        if sc is None and round_err is None:
            round_err = "no trial results"  # R3c: score stays None, the reason is visible
        man.update({"score_test": sc["avg_pass_rate"] if sc else None, "heldout_job": str(jobs_dir / jname),
                    "heldout_n_trials": sc["n_trials"] if sc else 0, "heldout_n_no_reward": sc["n_no_reward"] if sc else None,
                    "heldout_n_errors": sc["n_errors"] if sc else None,
                    "heldout_n_missing": sc.get("n_missing") if sc else None, "heldout_tokens": sc["tokens"] if sc else None, "heldout_error": round_err})
        (lib / "MANIFEST.json").write_text(json.dumps(man, indent=1))
        by_label[man["label"]] = man
        write_manifest()
    print(f"[modularrsi] held-out: {len(rounds)} round point(s), {n_run} harbor job(s) run, "
          f"{sum(1 for m in rounds if m['reused_from'])} reused (identical to the previous round) -> {fp}")
    return out_root


def run_modularrsi(cfg: dict[str, str], iters: int, spec: ModelSpec, snap_dir: Path) -> Path:
    wr = work_root(cfg)
    mr = wr / "repos" / "modularrsi"
    if not mr.exists():
        raise FileNotFoundError(f"Run `./rsi_kit.sh download modularrsi` first ({mr} missing)")
    if not shutil.which("docker"):
        raise RuntimeError("modularrsi (TB2.1) requires Docker")

    views = _resolve_tb21_views(cfg, wr)
    m_train = views["m_train"]
    p_key, p_base = spec.api_for(spec.proposer_provider, cfg)
    py = str(mr / ".venv" / "bin" / "python")

    slot_dirs = modularrsi_slot_snap_dirs(cfg, snap_dir)
    skip_done = cfg.get("SKIP_DONE", "") == "1"
    conc = int(cfg.get("MODULARRSI_CONCURRENCY") or cfg.get("CONCURRENCY", "6"))
    attempts = views["k_search"]
    # REFLECT_EVERY=10 across all 5 slots. On 57 tasks: ceil(20*10/57)=4 epochs = 228 tasks/slot, about 22-23 reflections/slot
    reflect_every = int(cfg.get("MODULARRSI_REFLECT_EVERY", "10") or "10")
    max_tasks = m_train
    epochs = max(1, math.ceil(iters * reflect_every / max(max_tasks, 1)))

    env = base_api_env(cfg)
    env["PYTHON_BIN"] = py
    env["MODEL"] = f"openai/{spec.proposer_model}"
    env["API_BASE"] = p_base.rstrip("/")
    env["HARBOR_EVO_API_KEY"] = p_key
    env["OPENAI_API_KEY"] = p_key
    env["ENVIRONMENT"] = "docker"
    solver_temp = modularrsi_solver_temperature(cfg, spec.proposer_model)
    if solver_temp is not None:
        env["HARBOR_SOLVER_TEMPERATURE"] = solver_temp
        print(f"[modularrsi] solver temperature: {solver_temp} (MODULARRSI_SOLVER_TEMPERATURE)")
    else:
        env.pop("HARBOR_SOLVER_TEMPERATURE", None)
    # Read by solver, editor and composer LLM calls (search and held-out); only gemini model names are affected
    env["HARBOR_GEMINI_REPLY_SCHEMA"] = modularrsi_gemini_reply_schema(cfg)
    if "gemini" in spec.proposer_model.lower():
        print(f"[modularrsi] gemini reply schema: {env['HARBOR_GEMINI_REPLY_SCHEMA']} (MODULARRSI_GEMINI_REPLY_SCHEMA)")

    slot_roots: dict[str, Path] = {}
    watch_roots: dict[str, Path] = {}
    last_snap: Path | None = None
    slot_errors: list[tuple[str, Exception]] = []
    run_names = [modularrsi_slot_run_name(spec, m, m_train, iters) for m, _ in slot_dirs]
    move_aside_previous(cfg, [wr / sub / n for sub in ("modularrsi_out", "modularrsi_watch") for n in run_names]
                        + [modularrsi_heldout_root(wr, spec, m_train, iters)], "modularrsi")
    # this pair's old snapshot dirs (all slots and __merged): a smoke with other slots than the last one would leave
    # stale slot dirs that the report and smoke-check read. Moved out of snapshots/ (globbed there).
    move_aside_previous(cfg, sorted(d for d in snap_dir.parent.glob(f"{snap_dir.name}*")
                                    if d.is_dir() and (d.name == snap_dir.name or d.name.startswith(snap_dir.name + "__"))),
                        "modularrsi", dest_dir=wr / "snapshots-prev")
    state_lock = threading.Lock()
    slot_workers = 1 if len(slot_dirs) == 1 else max(1, int(cfg.get("MODULARRSI_PARALLEL_SLOTS") or "2"))

    def _run_one_slot(locked_mod: str, slot_snap_dir: Path) -> None:
        nonlocal last_snap
        run_name = modularrsi_slot_run_name(spec, locked_mod, m_train, iters)
        arch_root = wr / "modularrsi_out" / run_name
        watch_root = wr / "modularrsi_watch" / run_name
        with state_lock:
            slot_roots[locked_mod] = arch_root
            watch_roots[locked_mod] = watch_root
        if skip_done and (slot_snap_dir / "rounds.json").exists():
            print(f"[skip] modularrsi slot {locked_mod} already has snapshot at {slot_snap_dir / 'rounds.json'}")
            with state_lock:
                last_snap = slot_snap_dir / "rounds.json"
            return
        total_trials = max_tasks * epochs * attempts
        print(
            f"[modularrsi] TB2.1 paper setup ({locked_mod}): {max_tasks} tasks x {epochs} epochs x {attempts} attempts = "
            f"{total_trials} Docker trials (reflect_every={reflect_every}, ~{max_tasks * epochs // reflect_every} reflections)"
        )
        arch_root.mkdir(parents=True, exist_ok=True)

        s_env = env.copy()
        s_env["SUPPORT_DATASET_DIR"] = str(views["modularrsi_support_dir"])
        s_env["SUPPORT_SPLIT"] = "train"
        s_env["SANITY_SOURCE"] = "batch"
        s_env["HARBOR_SANITY_SOURCE"] = "batch"
        s_env["HARBOR_SANITY_TASK_ROOT"] = str(views["modularrsi_support_dir"] / "tasks")
        s_env["HARBOR_SANITY_N"] = "2"
        s_env["LOCKED_MODULE"] = locked_mod
        s_env["PROFILE"] = "train"
        s_env["REFLECT_EVERY"] = str(reflect_every)
        s_env["TASK_CONCURRENCY"] = str(conc)
        s_env["EPOCHS"] = str(epochs)
        s_env["MAX_TASKS"] = str(max_tasks)
        s_env["ATTEMPTS"] = str(attempts)
        s_env["MAX_LANES"] = "2"
        s_env["RUN_ID"] = run_name
        s_env["ARCHIVE_ROOT"] = str(arch_root)

        # Sidecar: copy archive.json at every new reflection record (statuses change in place, no upstream history)
        watch_root.mkdir(parents=True, exist_ok=True)
        with (watch_root / "watch.log").open("a") as wlog:
            watcher = subprocess.Popen(
                [sys.executable, str(BIN_DIR / "modularrsi_rounds.py"), "watch", "--archive", str(arch_root),
                 "--out", str(watch_root), "--poll", cfg.get("MODULARRSI_WATCH_POLL", "30")],
                stdout=wlog, stderr=subprocess.STDOUT, start_new_session=True,
            )
        slot_err: Exception | None = None
        try:
            run_cmd(["bash", "scripts/evolve.sh"], cwd=mr, env=s_env, timeout=max_run_seconds(cfg))
        except Exception as err:
            slot_err = err
        finally:
            _stop_pid(watcher)  # its SIGTERM handler takes a last snapshot pass before exiting
        if slot_err is not None:
            # R8: keep going with the other slots; the held-out step below uses what this slot left on disk
            print(f"[modularrsi][error] slot {locked_mod}: {slot_err}; continuing with the remaining slots")
            partial = _collect_partial_snapshot("modularrsi", arch_root, run_name, slot_snap_dir, spec.proposer_model,
                                                spec.proposer_model)
            with state_lock:
                slot_errors.append((locked_mod, slot_err))
                last_snap = partial or last_snap
            return
        snap = _collect_snapshot("modularrsi", arch_root, run_name, slot_snap_dir, proposer_model=spec.proposer_model, solver_model=spec.proposer_model)
        with state_lock:
            last_snap = snap

    if slot_workers == 1:
        for locked_mod, slot_snap_dir in slot_dirs:
            _run_one_slot(locked_mod, slot_snap_dir)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=slot_workers) as pool:
            futs = [pool.submit(_run_one_slot, locked_mod, slot_snap_dir) for locked_mod, slot_snap_dir in slot_dirs]
            for fut in futs:
                fut.result()
    slot_order = {m: i for i, (m, _) in enumerate(slot_dirs)}
    slot_errors.sort(key=lambda item: slot_order.get(item[0], len(slot_order)))
    slot_msg = "; ".join(f"slot {s_}: {e}" for s_, e in slot_errors)
    slot_timed_out = any("timed out" in str(e).lower() for _, e in slot_errors)
    if cfg.get("MODULARRSI_POSTEVAL_HELDOUT", "1").strip() == "1":
        merged_snap = modularrsi_merged_snap_dir(snap_dir)
        # A failed slot contributes the gens it promoted and its timeline as far as progress.json goes; a slot that
        # left no gen_0 has nothing to merge.
        ho_slots = {s_: r for s_, r in slot_roots.items() if (r / "gen_0" / "modules").is_dir()}
        if len(ho_slots) < len(slot_roots):
            print(f"[modularrsi][note] held-out leaves out slot(s) without gen_0/modules: {sorted(set(slot_roots) - set(ho_slots))}")
        # The slot snapshots above already exist: a held-out failure ends as partial_error (cost still counted from
        # them), never as a failed run without snapshot.
        try:
            if not ho_slots:
                raise RuntimeError("no slot has gen_0/modules")
            ho_root = run_modularrsi_heldout(cfg, wr, views, spec, iters, ho_slots, {s_: watch_roots[s_] for s_ in ho_slots}, py, env)
        except Exception as err:
            raise PartialRunError("; ".join(x for x in (slot_msg, f"modularrsi held-out failed: {err}") if x), snapshot_path=last_snap,
                                  timed_out=slot_timed_out or "timed out" in str(err).lower()) from err
        merged_fp = _collect_snapshot("modularrsi", ho_root, f"{spec.slug}_merged_tb21_m{m_train}_{iters}r", merged_snap,
                                      proposer_model=spec.proposer_model, solver_model=spec.proposer_model)
        bad = [(m["label"], m.get("error") or m.get("heldout_error")) for m in
               json.loads((ho_root / "rounds_manifest.json").read_text()).get("rounds", []) if m.get("error") or m.get("heldout_error")]
        if slot_errors or bad:
            msg = "; ".join(x for x in (slot_msg, f"modularrsi held-out: {len(bad)} round(s) with errors: {bad[:3]}" if bad else "") if x)
            raise PartialRunError(msg, snapshot_path=merged_fp,
                                  timed_out=slot_timed_out or any("timed out" in str(e).lower() for _, e in bad))
        last_snap = merged_fp
    elif slot_errors:
        raise PartialRunError(slot_msg, snapshot_path=last_snap, timed_out=slot_timed_out)
    assert last_snap is not None
    return last_snap


def _stop_pid(proc: subprocess.Popen[Any]) -> None:
    """Stop a process this kit started, by its PID only (SIGTERM, then SIGKILL after 60 s)."""
    if proc.poll() is not None:
        return
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    except ProcessLookupError:
        pass


def logged_cost_usd(snap_files: list[Path]) -> tuple[float | None, list[str]]:
    """Sum summary.total_cost_usd over snapshot files. Returns (sum of known costs or None if none known,
    files whose cost is unknown). Unknown costs are reported, not counted as 0."""
    known: list[float] = []
    unknown: list[str] = []
    for fp in snap_files:
        try:
            c = json.loads(Path(fp).read_text()).get("summary", {}).get("total_cost_usd")
        except Exception:
            c = None
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            known.append(float(c))
        else:
            unknown.append(str(fp))
    return (round(sum(known), 4) if known else None), unknown


RUNNERS = {
    "meta-harness": run_meta_harness,
    "pluginrsi": run_pluginrsi,
    "modularrsi": run_modularrsi,
    "ahe": run_ahe,
}


def build_combined_report(cfg: dict[str, str]) -> int:
    wr = work_root(cfg)
    snap_files = sorted(wr.glob("snapshots/*/rounds.json"))
    if not snap_files:
        print(f"[report] No rounds.json found under {wr / 'snapshots'}")
        return 1
    cmd = [
        sys.executable, str(BIN_DIR / "render_photo_report.py"),
        *[str(p) for p in snap_files],
        "--out-dir", str(wr / "report"),
    ]
    return run_cmd(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Mai RSI Bloat Kit runner (4 core Agent-Harness RSI frameworks x multi-model sweep)")
    ap.add_argument("action", choices=["list", "check", "download", "run", "report", "smoke"])
    ap.add_argument("frameworks", nargs="*", help=f"Optional framework subset: {', '.join(ALL_FRAMEWORKS)}")
    ap.add_argument("--config", default=str(KIT_DIR / "config.env"))
    ap.add_argument("--models", default=None, help="Override MODELS csv, e.g. gemini-4-neon,claude-opus-5-5,claude-fable-5-2")
    ap.add_argument("--iters", type=int, default=None, help="Override ITERATIONS")
    ap.add_argument("--max-run-seconds", type=int, default=None, help="Override MAX_RUN_SECONDS (0 = no limit; one command wraps a whole search)")
    ap.add_argument("--skip-done", action="store_true", help="Skip (framework, model) pairs that already have rounds.json")
    args = ap.parse_args()

    if args.action == "list":
        return list_frameworks()

    cfg = load_config(Path(args.config))
    targets = args.frameworks or [
        x.strip() for x in cfg.get("FRAMEWORKS", ",".join(CORE_HARNESS_ALL)).split(",") if x.strip()
    ]
    iters = args.iters if args.iters is not None else int(cfg.get("ITERATIONS", "20"))
    if args.max_run_seconds is not None:
        cfg["MAX_RUN_SECONDS"] = str(args.max_run_seconds)
    if args.skip_done:
        cfg["SKIP_DONE"] = "1"
    if args.action == "smoke":
        cfg = smoke_settings(cfg, dict(os.environ))
        targets = args.frameworks or list(SMOKE_FRAMEWORKS)
        iters = 1
    run_timeout = max_run_seconds(cfg)

    if args.action == "check":
        return check_env(cfg, args.models)
    if args.action == "download":
        download_frameworks(cfg, targets)
        return 0
    if args.action in ("run", "smoke"):
        specs = parse_model_specs(cfg, args.models)
        wr = work_root(cfg)
        wr.mkdir(parents=True, exist_ok=True)
        missing: list[str] = []
        if args.action == "smoke":
            print(f"[smoke] WORK_ROOT={wr} train ids={cfg['ALIGNED_TRAIN_IDS']}")
            missing = [fw for fw in targets if fw in FRAMEWORK_META and not framework_ready(wr, fw)]
            if missing:
                download_frameworks(cfg, missing)
            if "ahe" in targets and "ahe" not in missing:
                refresh_ahe_evo_run(wr / "repos", offline_bundle_dir(cfg))
        if "modularrsi" in targets and "modularrsi" not in missing:
            refresh_modularrsi(wr / "repos", offline_bundle_dir(cfg))
        status_path = wr / "run_status.json"
        status: dict[str, Any] = json.loads(status_path.read_text()) if status_path.exists() else {}

        print(
            f"=== Planned Sweep: {len(targets)} framework(s) x {len(specs)} model(s) = {len(targets) * len(specs)} runs "
            f"({iters} rounds each | per-command timeout={f'{run_timeout}s' if run_timeout else 'none'}) ==="
        )
        if "modularrsi" in targets:
            m_tasks = len(aligned_train_pick(cfg)) or int(cfg.get("ALIGNED_TRAIN_TASKS", "57") or "57")
            k_att = int(cfg.get("TRIALS_PER_TASK", "2") or "2")
            ref_ev = int(cfg.get("MODULARRSI_REFLECT_EVERY", "10") or "10")
            ep = max(1, math.ceil(iters * ref_ev / max(m_tasks, 1)))
            raw_m = cfg.get("MODULARRSI_MODULE", "all").strip() or "all"
            n_slots = 5 if raw_m.lower() == "all" else len([s for s in raw_m.split(",") if s.strip()])
            print(f"[note] modularrsi TB2.1 paper setup: {n_slots} slot(s) x {m_tasks} tasks x {ep} epochs x {k_att} attempts = {n_slots * m_tasks * ep * k_att} Docker trials/model (REFLECT_EVERY={ref_ev})")

        cumulative_cost_usd = 0.0
        for fw in targets:
            if fw not in RUNNERS:
                print(f"[warn] Unknown framework: {fw} (run ./rsi_kit.sh list)")
                continue
            for spec in specs:
                eff_prop, eff_solv, eff_slug = effective_pair_for(fw, spec, cfg)
                pair_id = f"{fw}__{eff_slug}"
                snap_dir = wr / "snapshots" / pair_id
                # ModularRSI with several slots writes one snapshot dir per slot (snapshots/<pair_id>__<slot>/),
                # plus snapshots/<pair_id>__merged/ for the per-round held-out curve of the merged library (D2)
                snap_fps = [d / "rounds.json" for _, d in modularrsi_slot_snap_dirs(cfg, snap_dir)] if fw == "modularrsi" else [snap_dir / "rounds.json"]
                done_fps = snap_fps + ([modularrsi_merged_snap_dir(snap_dir) / "rounds.json"]
                                       if fw == "modularrsi" and cfg.get("MODULARRSI_POSTEVAL_HELDOUT", "1").strip() == "1" else [])
                if args.skip_done and all(fp.exists() for fp in done_fps):
                    print(f"[skip] {pair_id} already has snapshot(s): {', '.join(str(fp) for fp in done_fps)}")
                    continue
                print(f"\n================ RUNNING {fw} | proposer={eff_prop} | solver={eff_solv} | {iters}r ================")
                t0 = time.time()
                watch = StaleContainerWatch(cfg, wr, fw)
                watch.start()
                try:
                    out_jp = RUNNERS[fw](cfg, iters, spec, snap_dir)
                    # ModularRSI: sum all slot snapshots of this model run, not only the last slot returned
                    cost_files = [fp for fp in snap_fps if fp.exists()] if fw == "modularrsi" else [Path(out_jp)]
                    run_cost, cost_unknown = logged_cost_usd(cost_files)
                    if run_cost is not None:
                        cumulative_cost_usd += run_cost
                    if cost_unknown:
                        print(f"[cost] {pair_id}: no logged cost in {len(cost_unknown)}/{len(cost_files)} snapshot(s); "
                              f"logged_cost_usd={run_cost} covers the rest only")
                    status[pair_id] = {
                        "framework": fw, "proposer": eff_prop, "solver": eff_solv, "status": "ok",
                        "elapsed_s": round(time.time() - t0, 1), "logged_cost_usd": run_cost, "snapshot": str(out_jp),
                    }
                    if cost_unknown:
                        status[pair_id]["cost_unknown_snapshots"] = cost_unknown
                except PartialRunError as pe:
                    st_label = "partial_timeout" if pe.timed_out else "partial_error"
                    print(f"[{st_label.upper()}] {pair_id} after {time.time() - t0:.1f}s: {pe}")
                    if pe.snapshot_path:
                        print(f"[continue] Partial snapshot preserved at {pe.snapshot_path}")
                    # Count logged cost of what was snapshotted (all ModularRSI slots run so far)
                    cost_files = [fp for fp in snap_fps if fp.exists()] if fw == "modularrsi" else (
                        [Path(pe.snapshot_path)] if pe.snapshot_path and Path(pe.snapshot_path).exists() else [])
                    run_cost, cost_unknown = logged_cost_usd(cost_files)
                    if run_cost is not None:
                        cumulative_cost_usd += run_cost
                    status[pair_id] = {
                        "framework": fw, "proposer": eff_prop, "solver": eff_solv, "status": st_label,
                        "elapsed_s": round(time.time() - t0, 1), "error": str(pe),
                        "snapshot": str(pe.snapshot_path) if pe.snapshot_path else None,
                        "logged_cost_usd": run_cost,
                    }
                    if cost_unknown:
                        status[pair_id]["cost_unknown_snapshots"] = cost_unknown
                except Exception as e:
                    print(f"[ERROR] {pair_id} failed after {time.time() - t0:.1f}s: {e}")
                    print("[continue] Keeping going with remaining runs...")
                    status[pair_id] = {
                        "framework": fw, "proposer": eff_prop, "solver": eff_solv, "status": "failed",
                        "elapsed_s": round(time.time() - t0, 1), "error": str(e),
                    }
                finally:
                    watch.stop()
                status_path.write_text(json.dumps(status, indent=2) + "\n")

        print(f"\n=== Sweep Summary (cumulative logged cost=${cumulative_cost_usd:.2f}) ===")
        for pid, st in status.items():
            c_s = f" | ${st['logged_cost_usd']:.2f}" if isinstance(st.get("logged_cost_usd"), (int, float)) else ""
            print(f"  {pid:42s}: {st['status']:6s} ({st.get('elapsed_s', 0)}s{c_s})" + (f" -> {st.get('error', '')[:70]}" if st['status'] != 'ok' else ""))
        rc = build_combined_report(cfg)
        if args.action == "smoke":
            pairs = [f"{fw}__{effective_pair_for(fw, sp, cfg)[2]}" for fw in targets if fw in RUNNERS for sp in specs]
            return 1 if smoke_check.check_workdir(wr, pairs) or rc else 0
        return rc

    if args.action == "report":
        return build_combined_report(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
