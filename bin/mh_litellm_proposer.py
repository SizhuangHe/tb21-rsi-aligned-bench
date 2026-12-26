#!/usr/bin/env python3
"""Model-agnostic pure-Python litellm tool-calling proposer for Meta-Harness (drop-in for claude_wrapper.run).

Preserves Meta-Harness's filesystem-based trace inspection (Read/Glob/Grep/Write/Edit/Bash) and
loads the exact upstream SKILL.md, while supporting any litellm model (Claude 5, Gemini 4, custom gateways)
with zero Node.js / Claude Code CLI dependency. Logs full turns, file accesses, and token usage to log_dir.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SECRET_ENV_PAT = re.compile(r"(?:KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH)", re.I)
MAX_READ_CHARS = 24_000
MAX_BASH_CHARS = 16_000
MAX_GREP_CHARS = 16_000
_ANTHROPIC_MAX_CACHE_BREAKPOINTS = 4
_RETRY_BACKOFF_SECONDS = (4, 12, 30, 60)
_TRANSIENT_ERROR_NAMES = frozenset({
    "RateLimitError",
    "Timeout",
    "APIConnectionError",
    "ServiceUnavailableError",
    "InternalServerError",
})
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 529})
_GREP_SKIP_DIRS = (".git", "__pycache__", ".venv", "node_modules", "jobs")
_NON_CACHEABLE_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})
_PYTHON_ONLY_REGEX_RE = re.compile(r"\\[dDsSwWbB]|(?:\(\?)")


@dataclass
class ToolCall:
    name: str
    tool_id: str
    input: dict[str, Any]
    output: str = ""
    is_error: bool = False


@dataclass
class SessionResult:
    prompt: str
    text: str
    tool_calls: list[ToolCall]
    files_read: dict[str, dict[str, int]]
    files_written: dict[str, dict[str, int]]
    token_usage: dict[str, int]
    duration_seconds: float
    model: str
    session_id: str
    exit_code: int
    cost_usd: float
    raw_events: list[dict[str, Any]] = field(default_factory=list)
    command: list[str] | None = None
    cwd: str | None = None
    stderr: str = ""
    skill: dict[str, Any] | None = None
    name: str | None = None
    log_dir: str | None = None

    def show(self) -> None:
        if self.exit_code != 0:
            print(f"  FAILED (exit={self.exit_code})")
            print(f"  {(self.stderr or 'No stderr.')[:300]}")
            return
        for tc in self.tool_calls:
            inp = tc.input or {}
            arg = inp.get("path") or inp.get("pattern") or inp.get("command") or ""
            err = " ERR" if tc.is_error else ""
            print(f"  tool: {tc.name}({str(arg)[:120]}){err}")
        if self.text.strip():
            print(f"  text: {self.text.strip().replace(chr(10), ' ')[:200]}")
        if self.files_read:
            items = ", ".join(f"{p}({v['reads']}x,{v['lines']}L)" for p, v in self.files_read.items())
            print(f"  read: {items}")
        if self.files_written:
            items = ", ".join(f"{p}({v['lines_written']}L)" for p, v in self.files_written.items())
            print(f"  wrote: {items}")
        print(
            f"  {self.token_usage.get('input_tokens', 0)}in/"
            f"{self.token_usage.get('output_tokens', 0)}out  "
            f"${self.cost_usd:.4f}  {self.duration_seconds:.1f}s"
        )


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace with 1-based line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute path inside workspace"},
                    "offset": {"type": "integer", "description": "1-based start line (default 1)"},
                    "limit": {"type": "integer", "description": "Max lines to read (default 250, max 500)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "List files matching a glob pattern inside the workspace (e.g. 'agents/*.py', 'logs/**/*.json').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern relative to workspace"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search regex pattern across files inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search"},
                    "path": {"type": "string", "description": "Optional subpath inside workspace (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace (creates parent directories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path inside workspace"},
                    "content": {"type": "string", "description": "Full UTF-8 file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path inside workspace"},
                    "old_string": {"type": "string", "description": "Exact existing text (must occur once)"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command in the workspace (API secret env vars stripped; use for python checks/inspection, NOT running benchmarks).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout_seconds": {"type": "integer", "description": "Timeout seconds (default 60, max 180)"},
                },
                "required": ["command"],
            },
        },
    },
]


def _resolve_confined(root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    target = (p if p.is_absolute() else (root / p)).resolve()
    root_res = root.resolve()
    if target != root_res and not target.is_relative_to(root_res):
        raise PermissionError(f"Path escapes workspace root ({root_res}): {raw_path}")
    return target


def _scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not SECRET_ENV_PAT.search(k)}


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Return True for transient provider/network errors worth retrying with backoff."""
    if any(cls.__name__ in _TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__):
        return True
    status = getattr(exc, "status_code", None)
    if status in _TRANSIENT_STATUS_CODES:
        return True
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) in _TRANSIENT_STATUS_CODES


def _strip_cache_control(msg: dict[str, Any]) -> dict[str, Any]:
    copied = dict(msg)
    content = copied.get("content")
    if isinstance(content, list):
        cleaned_blocks: list[Any] = []
        for blk in content:
            if isinstance(blk, dict):
                blk_copy = dict(blk)
                blk_copy.pop("cache_control", None)
                cleaned_blocks.append(blk_copy)
            else:
                cleaned_blocks.append(blk)
        copied["content"] = cleaned_blocks
    return copied


def _mark_message_cacheable(msg: dict[str, Any]) -> bool:
    """Attach one ephemeral cache_control breakpoint to a shallow-copied message dict."""
    cc = {"type": "ephemeral"}
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return False
        msg["content"] = [{"type": "text", "text": content, "cache_control": cc}]
        return True
    if isinstance(content, list) and content:
        for idx in range(len(content) - 1, -1, -1):
            blk = content[idx]
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype in _NON_CACHEABLE_BLOCK_TYPES:
                continue
            if btype == "text" and not blk.get("text"):
                continue
            blk["cache_control"] = cc
            return True
    return False


def _with_anthropic_cache_control(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return shallow copies with <=4 ephemeral Anthropic prompt-cache breakpoints.

    Breakpoints are placed on: (1) the last non-empty system prompt message,
    (2) the last tool definition, and (3) up to the last 2 non-system messages
    with non-empty cacheable content. Stale cache_control markers are stripped
    first, and caller objects are never mutated.
    """
    msg_copies = [_strip_cache_control(m) for m in messages]
    tool_copies: list[dict[str, Any]] = []
    for tool in tools or []:
        t_copy = dict(tool)
        t_copy.pop("cache_control", None)
        if isinstance(t_copy.get("function"), dict):
            fn_copy = dict(t_copy["function"])
            fn_copy.pop("cache_control", None)
            t_copy["function"] = fn_copy
        tool_copies.append(t_copy)

    used = 0
    for idx in range(len(msg_copies) - 1, -1, -1):
        if msg_copies[idx].get("role") == "system":
            if _mark_message_cacheable(msg_copies[idx]):
                used += 1
                break

    if tool_copies and used < _ANTHROPIC_MAX_CACHE_BREAKPOINTS:
        tool_copies[-1]["cache_control"] = {"type": "ephemeral"}
        used += 1

    tail_budget = min(2, _ANTHROPIC_MAX_CACHE_BREAKPOINTS - used)
    if tail_budget > 0:
        for idx in range(len(msg_copies) - 1, -1, -1):
            if msg_copies[idx].get("role") == "system":
                continue
            if _mark_message_cacheable(msg_copies[idx]):
                tail_budget -= 1
                if tail_budget == 0:
                    break

    return msg_copies, tool_copies


def _format_grep_hits(hits: list[str]) -> str:
    out = "\n".join(hits) if hits else "(no matches)"
    return (out[:MAX_GREP_CHARS] + "\n... [truncated]") if len(out) > MAX_GREP_CHARS else out


def _grep_with_tool(root_res: Path, sub: Path, pat_s: str) -> list[str] | None:
    """Run rg (preferred) or grep -rnE skipping build/log dirs; return None to fall back to Python."""
    if sub.is_file():
        return None
    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color=never", "--max-filesize", "2M"]
        for d in _GREP_SKIP_DIRS:
            cmd += ["--glob", f"!{d}", "--glob", f"!{d}/**", "--glob", f"!**/{d}/**"]
        cmd += ["-e", pat_s, str(sub)]
    else:
        grep_bin = shutil.which("grep")
        if not grep_bin or _PYTHON_ONLY_REGEX_RE.search(pat_s):
            return None
        cmd = [grep_bin, "-rnE", "--binary-files=without-match"]
        for d in _GREP_SKIP_DIRS:
            cmd += [f"--exclude-dir={d}"]
        cmd += ["-e", pat_s, str(sub)]
    try:
        proc = subprocess.run(cmd, cwd=str(root_res), capture_output=True, text=True, timeout=30, errors="ignore")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode not in (0, 1):
        return None
    hits: list[str] = []
    for raw in proc.stdout.splitlines():
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        fp = Path(parts[0])
        if not fp.is_absolute():
            fp = root_res / fp
        try:
            rel = fp.resolve().relative_to(root_res).as_posix()
        except ValueError:
            continue
        if any(seg in _GREP_SKIP_DIRS for seg in Path(rel).parts):
            continue
        hits.append(f"{rel}:{parts[1]}: {parts[2][:220]}")
        if len(hits) >= 100:
            hits.append("... [truncated at 100 hits]")
            break
    return hits


def _exec_tool(
    root: Path,
    name: str,
    args: dict[str, Any],
    files_read: dict[str, dict[str, int]],
    files_written: dict[str, dict[str, int]],
) -> tuple[str, bool]:
    try:
        if name == "read_file":
            fp = _resolve_confined(root, str(args["path"]))
            if not fp.is_file():
                return f"Error: file not found: {args['path']}", True
            offset = max(1, int(args.get("offset") or 1))
            limit = min(500, max(1, int(args.get("limit") or 250)))
            all_lines = fp.read_text(errors="ignore").splitlines()
            chunk = all_lines[offset - 1 : offset - 1 + limit]
            rendered = "\n".join(f"{offset + i:6d}\u2192{ln}" for i, ln in enumerate(chunk))
            if len(rendered) > MAX_READ_CHARS:
                rendered = rendered[:MAX_READ_CHARS] + "\n... [truncated]"
            rel = fp.relative_to(root.resolve()).as_posix()
            st = files_read.setdefault(rel, {"reads": 0, "lines": 0})
            st["reads"] += 1
            st["lines"] += len(chunk)
            header = f"[{rel}: lines {offset}-{offset + len(chunk) - 1} of {len(all_lines)}]\n"
            return header + rendered, False

        if name == "glob_files":
            pat = str(args["pattern"]).lstrip("/")
            matches = []
            for p in sorted(root.resolve().glob(pat)):
                if ".git" in p.parts or "__pycache__" in p.parts or ".venv" in p.parts:
                    continue
                if p.resolve().is_relative_to(root.resolve()):
                    matches.append(p.resolve().relative_to(root.resolve()).as_posix())
                if len(matches) >= 200:
                    matches.append("... [truncated at 200 matches]")
                    break
            return "\n".join(matches) if matches else "(no matches)", False

        if name == "grep_search":
            pat_s = str(args["pattern"])
            sub = _resolve_confined(root, str(args.get("path") or "."))
            rx = re.compile(pat_s)
            root_res = root.resolve()
            hits = _grep_with_tool(root_res, sub, pat_s)
            if hits is None:
                hits = []
                files = [sub] if sub.is_file() else sorted(sub.rglob("*"))
                for fp in files:
                    if not fp.is_file() or any(seg in fp.parts for seg in _GREP_SKIP_DIRS):
                        continue
                    try:
                        if fp.stat().st_size > 2_000_000:
                            continue
                        for idx, ln in enumerate(fp.read_text(errors="ignore").splitlines(), 1):
                            if rx.search(ln):
                                rel = fp.resolve().relative_to(root_res).as_posix()
                                hits.append(f"{rel}:{idx}: {ln[:220]}")
                                if len(hits) >= 100:
                                    break
                    except Exception:
                        continue
                    if len(hits) >= 100:
                        hits.append("... [truncated at 100 hits]")
                        break
            return _format_grep_hits(hits), False

        if name == "write_file":
            fp = _resolve_confined(root, str(args["path"]))
            content = str(args["content"])
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
            rel = fp.relative_to(root.resolve()).as_posix()
            n_lines = len(content.splitlines())
            files_written[rel] = {"lines_written": n_lines}
            return f"Wrote {n_lines} lines to {rel}", False

        if name == "edit_file":
            fp = _resolve_confined(root, str(args["path"]))
            if not fp.is_file():
                return f"Error: file not found: {args['path']}", True
            old_s, new_s = str(args["old_string"]), str(args["new_string"])
            txt = fp.read_text(errors="ignore")
            cnt = txt.count(old_s)
            if cnt == 0:
                return "Error: old_string not found in file", True
            if cnt > 1:
                return f"Error: old_string matched {cnt} times; include more context", True
            updated = txt.replace(old_s, new_s, 1)
            fp.write_text(updated)
            rel = fp.relative_to(root.resolve()).as_posix()
            files_written[rel] = {"lines_written": len(updated.splitlines())}
            return f"Edited {rel} ({len(updated.splitlines())} lines total)", False

        if name == "run_bash":
            cmd_s = str(args["command"])
            t_sec = min(180, max(5, int(args.get("timeout_seconds") or 60)))
            proc = subprocess.Popen(
                ["bash", "-lc", cmd_s],
                cwd=str(root),
                env=_scrubbed_env(),
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                out, _ = proc.communicate(timeout=t_sec)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                return f"Error: command timed out after {t_sec}s", True
            out = out or ""
            if len(out) > MAX_BASH_CHARS:
                out = out[:MAX_BASH_CHARS] + "\n... [truncated]"
            return f"[exit={proc.returncode}]\n{out}", proc.returncode != 0

        return f"Error: unknown tool '{name}'", True
    except Exception as exc:
        return f"Error in {name}: {type(exc).__name__}: {exc}", True


def _load_skills_text(skills: list[str] | None) -> str:
    parts: list[str] = []
    for sp in skills or []:
        p = Path(sp)
        candidates = [p / "SKILL.md"] if p.is_dir() else [p]
        for c in candidates:
            if c.is_file():
                parts.append(c.read_text(errors="ignore").strip())
    return "\n\n---\n\n".join(parts)


def run(
    prompt: str,
    model: str = "anthropic/claude-sonnet-5-5",
    allowed_tools: list[str] | None = None,
    system_prompt: str | None = None,
    tools: list[str] | None = None,
    skills: list[str] | None = None,
    cwd: str | None = None,
    log_dir: str | None = None,
    name: str | None = None,
    timeout_seconds: int = 2400,
    effort: str | None = None,
    completion_fn: Callable[..., Any] | None = None,
    max_turns: int | None = None,
    **kwargs: Any,
) -> SessionResult:
    """Run a model-agnostic litellm ReAct tool-calling proposer session matching claude_wrapper.run()."""
    t0 = time.time()
    deadline = t0 + max(30, int(timeout_seconds or 2400))
    root = Path(cwd or os.getcwd()).resolve()
    session_id = f"litellm-{uuid.uuid4().hex[:10]}"
    turns_cap = max_turns or int(os.environ.get("META_HARNESS_PROPOSER_MAX_TURNS", "60"))

    if completion_fn is None:
        import litellm  # type: ignore
        litellm.drop_params = True
        completion_fn = litellm.completion

    skill_txt = _load_skills_text(skills)
    sys_parts = [p for p in (system_prompt, skill_txt) if p]
    sys_parts.append(
        "Use the provided tools (read_file, glob_files, grep_search, write_file, edit_file, run_bash) "
        "to inspect logs, trajectories, and existing agents in the workspace, then write the new candidate "
        "agent file under agents/ and write pending_eval.json before giving your concise final summary."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "\n\n".join(sys_parts)},
        {"role": "user", "content": prompt},
    ]

    tool_calls_log: list[ToolCall] = []
    files_read: dict[str, dict[str, int]] = {}
    files_written: dict[str, dict[str, int]] = {}
    raw_events: list[dict[str, Any]] = []
    in_tok = out_tok = 0
    cost_usd = 0.0
    final_text = ""
    exit_code = 0
    stderr = ""

    api_base = os.environ.get("LITELLM_API_BASE") or os.environ.get("OPENAI_API_BASE") or None

    for turn in range(1, turns_cap + 1):
        if time.time() > deadline:
            exit_code = 124
            stderr = f"Proposer timed out after {timeout_seconds}s on turn {turn}"
            break
        req_messages: list[dict[str, Any]] = messages
        req_tools: list[dict[str, Any]] = TOOL_SCHEMAS
        low_model = model.lower()
        if "claude" in low_model or "anthropic" in low_model:
            req_messages, req_tools = _with_anthropic_cache_control(messages, TOOL_SCHEMAS)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": req_messages,
            "tools": req_tools,
            "tool_choice": "auto",
            "max_tokens": int(os.environ.get("META_HARNESS_PROPOSER_MAX_TOKENS", "16384")),
        }
        if api_base:
            call_kwargs["api_base"] = api_base
        if effort and effort in ("low", "medium", "high"):
            call_kwargs["reasoning_effort"] = effort

        resp: Any = None
        last_exc: Exception | None = None
        timed_out_retry = False
        for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
            try:
                resp = completion_fn(**call_kwargs)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt >= len(_RETRY_BACKOFF_SECONDS) or not _is_transient_llm_error(exc):
                    break
                delay = _RETRY_BACKOFF_SECONDS[attempt]
                if time.time() + delay > deadline:
                    timed_out_retry = True
                    break
                time.sleep(delay)
        if last_exc is not None:
            if timed_out_retry:
                exit_code = 124
                stderr = f"Proposer timed out after {timeout_seconds}s while retrying on turn {turn}: {type(last_exc).__name__}: {last_exc}"
            else:
                exit_code = 1
                stderr = f"litellm completion failed on turn {turn}: {type(last_exc).__name__}: {last_exc}"
            break

        # Parse response (supports both litellm ModelResponse objects and plain dicts for tests)
        if isinstance(resp, dict):
            usage = resp.get("usage") or {}
            msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
            msg_content = msg.get("content") or ""
            tcalls = msg.get("tool_calls") or []
        else:
            usage_obj = getattr(resp, "usage", None)
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
            } if usage_obj is not None else {}
            msg_obj = resp.choices[0].message
            msg_content = getattr(msg_obj, "content", None) or ""
            raw_tcs = getattr(msg_obj, "tool_calls", None) or []
            tcalls = []
            for tc in raw_tcs:
                fn_obj = getattr(tc, "function", None)
                tcalls.append({
                    "id": getattr(tc, "id", f"tc_{turn}_{len(tcalls)}"),
                    "type": "function",
                    "function": {
                        "name": getattr(fn_obj, "name", ""),
                        "arguments": getattr(fn_obj, "arguments", "{}"),
                    },
                })

        in_tok += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out_tok += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        try:
            import litellm  # type: ignore
            if not isinstance(resp, dict):
                cost_usd += float(litellm.completion_cost(completion_response=resp) or 0.0)
        except Exception:
            pass

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg_content}
        if tcalls:
            assistant_msg["tool_calls"] = tcalls
        messages.append(assistant_msg)
        raw_events.append({"turn": turn, "content": msg_content[:1000], "n_tool_calls": len(tcalls)})

        if not tcalls:
            final_text = msg_content
            break

        for tc in tcalls:
            tc_id = str(tc.get("id") or f"tc_{turn}")
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                parsed_args = {}
            output, is_err = _exec_tool(root, fn_name, parsed_args, files_read, files_written)
            tool_calls_log.append(ToolCall(name=fn_name, tool_id=tc_id, input=parsed_args, output=output[:2000], is_error=is_err))
            messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": output})

    dur = round(time.time() - t0, 2)
    tok_usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}

    res = SessionResult(
        prompt=prompt,
        text=final_text,
        tool_calls=tool_calls_log,
        files_read=files_read,
        files_written=files_written,
        token_usage=tok_usage,
        duration_seconds=dur,
        model=model,
        session_id=session_id,
        exit_code=exit_code,
        cost_usd=round(cost_usd, 6),
        raw_events=raw_events,
        cwd=str(root),
        stderr=stderr,
        name=name,
        log_dir=log_dir,
    )

    if log_dir:
        ld = Path(log_dir)
        ld.mkdir(parents=True, exist_ok=True)
        fname = f"{name or session_id}.json"
        (ld / fname).write_text(json.dumps({
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "backend": "litellm",
            "exit_code": exit_code,
            "duration_seconds": dur,
            "token_usage": tok_usage,
            "cost_usd": res.cost_usd,
            "files_read": files_read,
            "files_written": files_written,
            "tool_calls": [
                {"name": t.name, "input": t.input, "is_error": t.is_error, "output_preview": t.output[:400]}
                for t in tool_calls_log
            ],
            "text": final_text[:4000],
            "stderr": stderr,
        }, indent=2, ensure_ascii=False) + "\n")

    return res
