#!/usr/bin/env python3
"""Gemini reply probe for ModularRSI: ./rsi_kit.sh gemini-probe [--config FILE] [--models M] [--prompt FILE ...]

Sends saved ModularRSI prompts N times through the bundled LiteLLM code path the solver and editor use
(harbor/llms/lite_llm.py, run by work-smoke/repos/modularrsi/.venv/bin/python) and prints one line per call:
prompt kind, mode, finish_reason, reply text length, and whether the reply parser accepts the text (solver:
TerminusJSONPlainParser; editor: EditorFileTools.parse_llm_response). Each line is one request: the empty-reply
retry of lite_llm.py and the error retries are off here.

Modes:
  plain            the request as the solver sends it without the reply schema (HARBOR_GEMINI_REPLY_SCHEMA=off)
  plain-notemp     plain, without a temperature
  wrap             the {"reply": "<text>"} JSON schema (HARBOR_GEMINI_REPLY_SCHEMA=auto)
  terminus-schema  the solver's own reply as a JSON schema {analysis, plan, commands, task_complete} (solver only)

Default prompts: the first solver agent/episode-0/prompt.txt and the first editor_logs/*/episode-0/prompt.txt
under the smoke work dir (outside *.prev* dirs when there is one there). Model, endpoint, key and solver
temperature come from config.env as in `./rsi_kit.sh smoke` (keys are never printed). Before the calls the bundled
ModularRSI code is copied into work-smoke/repos/modularrsi/, as the smoke does.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

BIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BIN_DIR))

MODES = ("plain", "plain-notemp", "wrap", "terminus-schema")
TERMINUS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "terminus_reply",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "analysis": {"type": "string"},
                "plan": {"type": "string"},
                "commands": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"keystrokes": {"type": "string"}, "duration": {"type": "number"}},
                        "required": ["keystrokes", "duration"],
                        "additionalProperties": False,
                    },
                },
                "task_complete": {"type": "boolean"},
            },
            "required": ["analysis", "plan", "commands", "task_complete"],
            "additionalProperties": False,
        },
    },
}


def prompt_kind(path: Path) -> str:
    return "editor" if "editor_logs" in path.parts else "solver"


def find_prompts(wr: Path) -> list[Path]:
    """First solver and first editor episode-0/prompt.txt under wr; *.prev* dirs only when the current smoke has none."""
    found: dict[tuple[str, bool], Path] = {}
    hits = [p for sub in ("modularrsi_out", "modularrsi_heldout") for p in sorted(wr.glob(f"{sub}*/**/episode-0/prompt.txt"))]
    for p in hits:
        rel = p.relative_to(wr)
        kind = prompt_kind(rel)
        if kind == "solver" and rel.parts[-3] != "agent":
            continue
        prev = any(".prev" in part for part in rel.parts)
        found.setdefault((kind, prev), p)
    out = []
    for kind in ("solver", "editor"):
        p = found.get((kind, False)) or found.get((kind, True))
        if p is not None:
            out.append(p)
    return out


def probe_temperature(cfg: dict[str, str], model: str) -> float | None:
    """The temperature the ModularRSI solver sends: upstream 0.0 unless MODULARRSI_SOLVER_TEMPERATURE overrides."""
    import runner

    t = runner.modularrsi_solver_temperature(cfg, model)
    if t is None:
        return 0.0
    return None if t == "unset" else float(t)


def main(argv: list[str] | None = None) -> int:
    import modularrsi_rounds
    import runner

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(runner.KIT_DIR / "config.env"))
    ap.add_argument("--models", default="gemini-4-hydrogen", help="one model, as in smoke --models")
    ap.add_argument("--prompt", action="append", default=[], help="prompt file (repeatable); default: see above")
    ap.add_argument("-n", type=int, default=3, help="calls per prompt and mode (default 3)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--timeout", type=int, default=600, help="seconds per call")
    ap.add_argument("--python", default=None, help="ModularRSI venv python (default: <smoke dir>/repos/modularrsi/.venv)")
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print(f"[gemini-probe] unknown mode(s) {bad}; choose from {', '.join(MODES)}", file=sys.stderr)
        return 2
    cfg = runner.smoke_settings(runner.load_config(Path(args.config)), dict(os.environ))
    specs = runner.parse_model_specs(cfg, args.models)
    if len(specs) != 1:
        print("[gemini-probe] give exactly one model in --models", file=sys.stderr)
        return 2
    spec = specs[0]
    key, base = spec.api_for(spec.proposer_provider, cfg)
    wr = runner.work_root(cfg)
    mr = wr / "repos" / "modularrsi"
    py = Path(args.python) if args.python else mr / ".venv" / "bin" / "python"
    if not py.exists():
        print(f"[gemini-probe] {py} missing: run `./rsi_kit.sh smoke modularrsi --models {args.models}` once first",
              file=sys.stderr)
        return 2
    runner.refresh_modularrsi(wr / "repos", runner.offline_bundle_dir(cfg))
    prompts = [Path(p).resolve() for p in args.prompt] or find_prompts(wr)
    if not prompts:
        print(f"[gemini-probe] no episode-0/prompt.txt under {wr}; pass --prompt FILE", file=sys.stderr)
        return 2
    temp = probe_temperature(cfg, spec.proposer_model)
    model = f"openai/{spec.proposer_model}"
    print(f"[gemini-probe] model={model} solver temperature={temp} n={args.n} modes={','.join(modes)}", flush=True)
    job = {
        "model": model, "api_base": base.rstrip("/"), "temperature": temp, "n": args.n, "modes": modes,
        "timeout": args.timeout,
        "model_info": json.loads(os.environ.get("HARBOR_MODEL_INFO") or modularrsi_rounds.EVALUATE_SH_MODEL_INFO),
        "prompts": [{"path": str(p), "kind": prompt_kind(p)} for p in prompts],
    }
    env = runner.base_api_env(cfg)
    env["OPENAI_API_KEY"] = key
    env["PYTHONPATH"] = str(mr / "src")  # before the venv's editable-install .pth; same dir after the refresh
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="gemini_probe_") as td:
        job_fp = Path(td) / "job.json"
        job_fp.write_text(json.dumps(job))
        return subprocess.run([str(py), str(Path(__file__).resolve()), "--inner", str(job_fp)], env=env).returncode


# ---------------------------------------------------------------------------
# Inner part: runs in the ModularRSI venv (imports harbor and litellm)
# ---------------------------------------------------------------------------


def _scrub(text: str) -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    return text.replace(key, "<REDACTED>") if len(key) >= 8 else text


async def _inner(job: dict[str, Any]) -> int:
    import litellm
    from tenacity import stop_after_attempt

    from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
    from harbor.agents.terminus_2_modular.modules.tools.editor_file_tools import EditorFileTools
    from harbor.llms import lite_llm as L

    if not hasattr(L, "GEMINI_REPLY_FORMAT"):
        print(f"[gemini-probe] {L.__file__} has no reply schema: the ModularRSI code is older than this kit")
        return 2
    L.GEMINI_EMPTY_REPLY_RETRIES = 0  # one request per line
    one_try = L.LiteLLM.call.retry_with(stop=stop_after_attempt(1))
    finish: list[Any] = []
    sent: list[str] = []
    real_acompletion = litellm.acompletion

    async def spy(**kwargs):
        fmt = kwargs.get("response_format") or {}
        sent.append(f"{fmt.get('type')}:{(fmt.get('json_schema') or {}).get('name', '')}".rstrip(":") if fmt else "none")
        resp = await real_acompletion(**kwargs)
        try:
            finish.append(resp["choices"][0].get("finish_reason"))
        except Exception:
            finish.append("?")
        return resp

    litellm.acompletion = spy
    # LiteLLM maps a finish_reason it does not know (e.g. malformed_function_call) to "stop" and logs the raw value
    raw_finish: list[str] = []

    class RawFinish(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            m = re.search(r"Unmapped finish_reason '([^']*)'", record.getMessage())
            if m:
                raw_finish.append(m.group(1))

    logging.getLogger("LiteLLM").addHandler(RawFinish())
    ok: dict[tuple[str, str], int] = {}
    for pr in job["prompts"]:
        text = Path(pr["path"]).read_text(errors="replace")
        kind = pr["kind"]
        print(f"[gemini-probe] {kind} prompt: {pr['path']} ({len(text)} chars)")
        for mode in job["modes"]:
            if mode == "terminus-schema" and kind != "solver":
                print(f"[gemini-probe] {kind} {mode}: skipped (the editor replies in XML)")
                continue
            os.environ[L.GEMINI_REPLY_SCHEMA_ENV] = "auto" if mode == "wrap" else "off"
            temp = None if mode == "plain-notemp" else job["temperature"]
            fmt = TERMINUS_SCHEMA if mode == "terminus-schema" else None
            llm = L.LiteLLM(model_name=job["model"], api_base=job["api_base"], temperature=temp,
                            model_info=job["model_info"], session_id="gemini-probe")
            ok[(kind, mode)] = 0
            for i in range(1, job["n"] + 1):
                finish.clear()
                sent.clear()
                raw_finish.clear()
                head = f"[gemini-probe] {kind} {mode} {i}/{job['n']}:"
                try:
                    resp = await one_try(llm, prompt=text, message_history=[], response_format=fmt,
                                         timeout=job["timeout"])
                except Exception as exc:
                    fr = finish[-1] if finish else None
                    if raw_finish:
                        fr = f"{fr}(raw={raw_finish[-1]})"
                    msg = _scrub(f"{type(exc).__name__}: {exc}").replace("\n", " ")[:300]
                    print(f"{head} sent={sent[-1] if sent else None} finish_reason={fr} error={msg}")
                    continue
                reply = resp.content or ""
                if kind == "solver":
                    parsed = TerminusJSONPlainParser().parse_response(reply)
                    accepted = bool(reply.strip()) and not parsed.error
                    detail = f"commands={len(parsed.commands)}" if accepted else f"({parsed.error[:120]})"
                else:
                    parsed = EditorFileTools().parse_llm_response(reply)
                    accepted = bool(parsed.commands) or parsed.is_task_complete
                    detail = f"actions={len(parsed.commands)}"
                ok[(kind, mode)] += accepted
                fr = finish[-1] if finish else None
                if raw_finish:
                    fr = f"{fr}(raw={raw_finish[-1]})"
                print(f"{head} sent={sent[-1] if sent else None} finish_reason={fr} text_len={len(reply)} "
                      f"reasoning_len={len(resp.reasoning_content or '')} parser={'ok' if accepted else 'FAIL'} {detail}")
    for (kind, mode), k in ok.items():
        print(f"[gemini-probe] summary {kind} {mode}: {k}/{job['n']} non-empty replies the parser accepts")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--inner":
        raise SystemExit(asyncio.run(_inner(json.loads(Path(sys.argv[2]).read_text()))))
    raise SystemExit(main())
