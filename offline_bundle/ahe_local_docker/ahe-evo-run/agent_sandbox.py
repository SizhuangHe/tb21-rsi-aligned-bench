"""Isolate the evolve agent's and ADB's tools from the host (nexau LocalSandbox, in-process patch).

AHE runs both agents with `sandbox_config: type: local`: every shell command is `bash -c` on the host and
every file tool opens host paths directly, so the agents can read anything the lab user can read (task
tests/solutions, held-out tasks, other experiments, credentials) and reach the internet. All tool I/O of
both agents goes through nexau's LocalSandbox (ahe/agents/evolve_agent/tools/* call sandbox.* only), so
this module patches LocalSandbox:

  shell  each command runs as `bwrap <allow-list> -- bash -c CMD`: read-only system dirs, venv and base
         python; read-write only the sandbox work_dir, the extra RW roots and a scratch dir; fresh
         /proc, /dev, private tmpfs /tmp; all namespaces unshared (no network); --die-with-parent.
         The env is still scrubbed by scrub_env.py (it patches _build_local_envs).
  files  _resolve_path refuses any path whose realpath is outside the readable roots; writes are refused
         outside the writable roots; read_file/write_file re-check the opened fd (/proc/self/fd) so a
         symlink swapped in between check and open cannot escape; glob/list_files drop entries whose
         realpath is outside the roots.

Configuration (environment of the process that runs the agent):
  AGENT_SANDBOX      bwrap (default) | off        off = LocalSandbox unchanged (paper behaviour)
  AGENT_SANDBOX_RO   os.pathsep list of extra read-only roots
  AGENT_SANDBOX_RW   os.pathsep list of extra read-write roots
  AGENT_SANDBOX_PROTECTED  os.pathsep list of paths kept read-only even inside a read-write root
                     (the evolve agent's own config/tools: the host process imports them each iteration)
Model calls happen in the host Python process, not in the shell, so the shell needs no network.
"""
from __future__ import annotations

import dataclasses
import glob as glob_module
import inspect
import io
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

MODES = ("bwrap", "off")
BWRAP = "/usr/bin/bwrap"
SYSTEM_RO = ("/usr", "/etc")                       # /bin /lib /lib64 /sbin: symlinked or bound below
TOP_LEVEL_LINKS = ("/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32")
SCRATCH_NAME = "nexau_agent_sandbox"              # heredoc scripts, history archives (get_temp_dir)
BASH_RESULTS_NAME = "nexau_bash_tool_results"     # host writes stdout/stderr here; agent may read
TOOL_OUTPUTS_NAME = "nexau_tool_outputs"          # LongToolOutputMiddleware full outputs (temp_dir patched)

_STATE: dict = {"mode": None, "ro": (), "rw": (), "protected": ()}


def mode_from_env() -> str:
    m = os.environ.get("AGENT_SANDBOX", "bwrap").strip() or "bwrap"
    if m not in MODES:
        raise SystemExit(f"AGENT_SANDBOX={m!r}; expected one of {MODES}")
    return m


def tmp_root() -> Path:
    return Path(tempfile.gettempdir()).resolve()


def tool_outputs_dir() -> str:
    return str(tmp_root() / TOOL_OUTPUTS_NAME)


def _real(p) -> str:
    return os.path.realpath(os.path.expanduser(str(p)))


def _split(var: str) -> list[str]:
    return [x for x in os.environ.get(var, "").split(os.pathsep) if x]


def _inside(rp: str, roots) -> bool:
    return any(rp == r or rp.startswith(r.rstrip("/") + "/") for r in roots)


def _roots(sb) -> tuple[list[str], list[str], list[str]]:
    """(readable, writable, protected) realpaths for sandbox *sb*."""
    rw = [_real(sb.work_dir)] if sb.work_dir is not None else []
    rw += [_real(tmp_root() / SCRATCH_NAME), _real(tmp_root() / TOOL_OUTPUTS_NAME)]
    rw += [_real(p) for p in _STATE["rw"]]
    ro = [_real(p) for p in SYSTEM_RO] + [_real(sys.prefix), _real(sys.base_prefix),
                                          _real(tmp_root() / BASH_RESULTS_NAME)]
    ro += [_real(p) for p in _STATE["ro"]]
    protected = getattr(sb, "protected_override", None)
    return ro + rw, rw, [_real(p) for p in (_STATE["protected"] if protected is None else protected)]


def _allowed(sb, path, write=False) -> bool:
    readable, writable, protected = _roots(sb)
    rp = _real(path)
    if write:
        return _inside(rp, writable) and not _inside(rp, protected)
    return _inside(rp, readable)


def _symlinks_on_path(path: str) -> list[tuple[str, str]]:
    """(link, target) for every symlink met while resolving *path* (e.g. the venv's python ->
    uv's cpython-3.13-... -> cpython-3.13.16-...), so the same chain can be recreated in the sandbox."""
    out, p = [], os.path.abspath(path)
    for _ in range(40):
        parts, cur, hit = Path(p).parts, "/", None
        for i, part in enumerate(parts[1:], 1):
            nxt = os.path.join(cur, part)
            if os.path.islink(nxt):
                hit = (nxt, os.readlink(nxt), parts[i + 1:], cur)
                break
            cur = nxt
        if hit is None:
            return out
        link, tgt, rest, parent = hit
        out.append((link, tgt))
        p = os.path.normpath(os.path.join(tgt if os.path.isabs(tgt) else os.path.join(parent, tgt), *rest))
    return out


def bwrap_prefix(sb, create=True) -> list[str]:
    """bwrap argv (up to and including `--`) for one command of sandbox *sb*."""
    readable, writable, protected = _roots(sb)
    ro_only = [r for r in readable if r not in writable]
    if create:                                       # mount points must exist on the host
        for d in writable + [str(tmp_root() / BASH_RESULTS_NAME)]:
            Path(d).mkdir(parents=True, exist_ok=True)
    argv = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session"]
    for link in TOP_LEVEL_LINKS:
        if os.path.islink(link):
            argv += ["--symlink", os.readlink(link), link]
        elif os.path.isdir(link):
            ro_only.append(link)
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp"]
    binds = ([(r, "--ro-bind") for r in ro_only if os.path.exists(r)] + [(w, "--bind") for w in writable]
             + [(p, "--ro-bind") for p in protected if os.path.exists(p)])
    for path, flag in sorted(set(binds), key=lambda b: (b[0].count("/"), b[0])):   # parents before children
        argv += [flag, path, path]
    bound = [b[0] for b in binds] + list(TOP_LEVEL_LINKS)
    for link, tgt in _symlinks_on_path(sys.executable):
        if not _inside(link, bound):
            argv += ["--symlink", tgt, link]
    argv += ["--remount-ro", "/", "--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp", "--"]
    return argv


class _BwrapBackend:
    """Wraps nexau's UnixShellBackend: same argv, prefixed with bwrap. No --chdir: bwrap keeps the
    Popen cwd when it is inside the sandbox (execute_shell checks a caller-given cwd first)."""

    def __init__(self, inner, sandbox):
        self._inner, self._sb = inner, sandbox

    def build_launch_config(self, command):
        cfg = self._inner.build_launch_config(command)
        return dataclasses.replace(cfg, argv=tuple(bwrap_prefix(self._sb)) + tuple(cfg.argv))

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _denied(path) -> str:
    return f"Access denied: {path} is outside the agent sandbox"


def patch(mode: str | None = None, ro=(), rw=(), protected=()) -> str:
    """Patch nexau LocalSandbox for this process. Returns the mode applied. Idempotent per process."""
    mode = mode or mode_from_env()
    if mode not in MODES:
        raise SystemExit(f"agent sandbox mode {mode!r}; expected one of {MODES}")
    _STATE["ro"] = tuple(ro) + tuple(_split("AGENT_SANDBOX_RO"))
    _STATE["rw"] = tuple(rw) + tuple(_split("AGENT_SANDBOX_RW"))
    _STATE["protected"] = tuple(protected) + tuple(_split("AGENT_SANDBOX_PROTECTED"))
    if _STATE["mode"] is not None:
        if _STATE["mode"] != mode:
            raise RuntimeError(f"agent sandbox already patched as {_STATE['mode']}, asked {mode}")
        return mode
    _STATE["mode"] = mode
    if mode == "off":
        return mode

    from nexau.archs.sandbox.base_sandbox import (CommandResult, FileOperationResult, SandboxError,
                                                  SandboxFileError, SandboxStatus)
    from nexau.archs.sandbox.local_sandbox import LocalSandbox

    orig_post_init = LocalSandbox.__post_init__
    orig_resolve = LocalSandbox._resolve_path
    orig_execute_shell = LocalSandbox.execute_shell
    orig_list_files = LocalSandbox.list_files
    orig_glob = LocalSandbox.glob

    def __post_init__(self):
        orig_post_init(self)
        self._shell_backend = _BwrapBackend(self._shell_backend, self)
    LocalSandbox.__post_init__ = __post_init__

    def get_temp_dir(self):
        d = tmp_root() / SCRATCH_NAME
        d.mkdir(parents=True, exist_ok=True)
        return str(d)
    LocalSandbox.get_temp_dir = get_temp_dir

    def _resolve_path(self, path):
        p = orig_resolve(self, path)
        if not _allowed(self, p):
            raise SandboxError(_denied(path))
        return p
    LocalSandbox._resolve_path = _resolve_path

    def execute_shell(self, command, timeout=None, cwd=None, user=None, envs=None, background=False):
        if cwd is not None and not _allowed(self, orig_resolve(self, cwd)):
            return CommandResult(status=SandboxStatus.ERROR, stdout="", stderr="", exit_code=-1,
                                 duration_ms=0, error=_denied(cwd), truncated=False)
        return orig_execute_shell(self, command, timeout=timeout, cwd=cwd, user=user, envs=envs,
                                  background=background)
    LocalSandbox.execute_shell = execute_shell

    def _err(file_path, verb, e):
        return FileOperationResult(status=SandboxStatus.ERROR, file_path=file_path,
                                   error=f"Failed to {verb} file: {e}")

    def read_file(self, file_path, encoding="utf-8", binary=False):
        try:
            full = self._resolve_path(file_path)
            fd = os.open(full, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        except FileNotFoundError:
            return FileOperationResult(status=SandboxStatus.ERROR, file_path=file_path,
                                       error=f"File does not exist: {file_path}")
        except Exception as e:  # noqa: BLE001 - same shape as LocalSandbox.read_file
            return _err(file_path, "read", e)
        try:
            with os.fdopen(fd, "rb") as f:
                if not _allowed(self, f"/proc/self/fd/{f.fileno()}"):
                    return _err(file_path, "read", _denied(file_path))
                size = os.fstat(f.fileno()).st_size
                content = f.read() if binary else io.TextIOWrapper(f, encoding=encoding).read()
            return FileOperationResult(status=SandboxStatus.SUCCESS, file_path=file_path,
                                       content=content, size=size)
        except Exception as e:  # noqa: BLE001
            return _err(file_path, "read", e)
    LocalSandbox.read_file = read_file

    def write_file(self, file_path, content, encoding="utf-8", binary=False, create_directories=True,
                   user=None):
        try:
            full = self._resolve_path(file_path)
            if not _allowed(self, full, write=True):
                return _err(file_path, "write", _denied(file_path))
            if create_directories:
                full.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_NOCTTY | os.O_NONBLOCK, 0o666)
            with os.fdopen(fd, "wb") as f:
                if not _allowed(self, f"/proc/self/fd/{f.fileno()}", write=True):
                    return _err(file_path, "write", _denied(file_path))
                data = content if isinstance(content, bytes) else content.encode(encoding)
                f.truncate(0)
                f.write(data)
                f.flush()
                size = os.fstat(f.fileno()).st_size
            return FileOperationResult(status=SandboxStatus.SUCCESS, file_path=file_path, size=size)
        except Exception as e:  # noqa: BLE001
            return _err(file_path, "write", e)
    LocalSandbox.write_file = write_file

    def _guard_write(name, param, as_result=True):
        orig = getattr(LocalSandbox, name)
        sig = inspect.signature(orig)

        def wrapper(self, *args, **kw):
            path = sig.bind(self, *args, **kw).arguments.get(param)
            try:
                ok = path is not None and _allowed(self, orig_resolve(self, path), write=True)
            except Exception:  # noqa: BLE001
                ok = False
            if not ok:
                if as_result:
                    return FileOperationResult(status=SandboxStatus.ERROR, file_path=str(path),
                                               error=_denied(path))
                raise SandboxFileError(_denied(path))
            return orig(self, *args, **kw)
        setattr(LocalSandbox, name, wrapper)

    _guard_write("delete_file", "file_path")
    _guard_write("edit_file", "file_path")
    _guard_write("create_directory", "directory_path", as_result=False)
    _guard_write("upload_file", "sandbox_path")
    _guard_write("upload_directory", "sandbox_path")

    def list_files(self, directory_path, recursive=False, pattern=None):
        return [fi for fi in orig_list_files(self, directory_path, recursive, pattern)
                if _allowed(self, fi.path)]
    LocalSandbox.list_files = list_files

    def glob(self, pattern, recursive=True, user=None):
        base = self.work_dir if not Path(pattern).is_absolute() else Path("/")
        literal = []
        for part in Path(pattern).parts:
            if glob_module.has_magic(part):
                break
            literal.append(part)
        prefix = Path(base, *literal)
        if not _allowed(self, prefix):
            return []
        out = []
        for m in orig_glob(self, pattern, recursive=recursive, user=user):
            if _allowed(self, m if Path(m).is_absolute() else Path(self.work_dir, m)):
                out.append(m)
        return out
    LocalSandbox.glob = glob

    return mode


def host_git_argv(argv: list[str], cwd, rw_root, protected=()) -> list[str]:
    """Wrap a host-side git command (evolve.py's `git add/commit/...` in the agent's workspace) in bwrap.
    The agent can write workspace/.git (hooks, config: fsmonitor, filter drivers), and those would run in
    the host process on the next host-side git call; inside bwrap they get the same view as the agent's
    shell (rw: rw_root, no network). Commands whose cwd / -C is outside rw_root are returned unchanged."""
    where = argv[argv.index("-C") + 1] if "-C" in argv[:3] else (cwd or os.getcwd())
    if not _inside(_real(where), [_real(rw_root)]):
        return argv

    class _SB:
        work_dir = Path(rw_root)
        protected_override = tuple(protected)
    return bwrap_prefix(_SB()) + argv


def escaping_symlinks(root, work_dir, protected=()) -> list[str]:
    """Symlinks under *root* whose target is not readable under the policy of a sandbox with *work_dir*.
    Host code that copies or reads the agent's files (shutil.copytree follows links by default) would
    otherwise bring outside content (e.g. task tests) back into the agent's view."""
    class _SB:
        protected_override = tuple(protected)
    _SB.work_dir = Path(work_dir)
    out = []
    for d, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = os.path.join(d, name)
            if os.path.islink(path) and not _allowed(_SB(), path):
                out.append(path)
    return out


def preflight() -> str:
    """Fail loudly (instead of running unsandboxed) when bwrap cannot start here. Returns bwrap version."""
    if not os.access(BWRAP, os.X_OK):
        raise SystemExit(f"AGENT_SANDBOX=bwrap but {BWRAP} is missing; install it or set AGENT_SANDBOX=off")

    class _SB:
        work_dir = tmp_root() / SCRATCH_NAME
    argv = bwrap_prefix(_SB()) + ["/bin/sh", "-c", "true"]
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"bwrap preflight failed (exit {r.returncode}): {r.stderr.strip()[:300]}")
    return subprocess.run([BWRAP, "--version"], capture_output=True, text=True).stdout.strip()


def describe(sb_work_dir) -> str:
    """Example bwrap command line for a sandbox with this work_dir (for logs/RUNBOOK)."""
    class _SB:
        work_dir = Path(sb_work_dir)
    return " ".join(shlex.quote(a) for a in bwrap_prefix(_SB(), create=False) + ["/usr/bin/bash", "-c", "CMD"])
