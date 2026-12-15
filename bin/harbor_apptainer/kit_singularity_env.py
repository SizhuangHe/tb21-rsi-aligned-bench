"""Harbor's SingularityEnvironment with the kit's Apptainer fixes (CONTAINER_BACKEND=apptainer).

Used through `harbor run --environment-import-path kit_singularity_env:KitSingularityEnvironment` with this dir on
PYTHONPATH (bin/runner.py sets both). Harbor's source is not changed. Per trial container it:
  - runs kit_bootstrap.sh instead of harbor's bootstrap.sh: the server runs on a standalone Python bound read-only
    at /opt/harbor-python, so the image's python3 stays as it is (harbor's script apt-installs python3);
  - adds --overlay <APPTAINER_ROOT>/overlays/<image>:ro: tmux, baked once by `./rsi_kit.sh prepare-apptainer`;
  - binds an apt config and /etc/resolv.conf: apt and DNS under --fakeroot / --no-mount bind-paths;
  - removes harbor's "/usr/bin:/usr/local/bin:" PATH prefix from the staged server copy, so commands run with the
    image's PATH as under `docker exec` (apptainer_layout.SERVER_PATH_PREFIX);
  - adds --env RSI_KIT_TRIAL=<tag>, which marks the container's processes.
The .sif cache dir is fixed to <APPTAINER_ROOT>/sif. On stop and on a failed or cancelled start, every process in
the container's PID namespace is killed (harbor itself only kills the `singularity` process, which can leave the
in-container server running).

Harbor builds the `singularity exec` argv inside _start_server, so the changes go in through a wrapper of
asyncio.create_subprocess_exec that acts only while this class's _start_server runs (a ContextVar, so concurrent
trials of other images are not affected). The bundled harbor and harbor 0.18.0 build the same command.
"""
from __future__ import annotations

import asyncio
import contextvars
import os
import signal
import uuid
from pathlib import Path

from harbor.environments.singularity.singularity import SingularityEnvironment

import apptainer_layout as L

_EXTRA_EXEC_ARGS: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("kit_apptainer_extra", default=None)
_real_create_subprocess_exec = asyncio.create_subprocess_exec


async def _create_subprocess_exec(program, *args, **kwargs):
    extra = _EXTRA_EXEC_ARGS.get()
    if extra and args[:1] == ("exec",) and os.path.basename(str(program)) in ("singularity", "apptainer"):
        args = L.trial_argv(args, extra)
        L.use_image_path(L.staged_server_path(args))
    return await _real_create_subprocess_exec(program, *args, **kwargs)


if getattr(asyncio.create_subprocess_exec, "__name__", "") != "_create_subprocess_exec":
    asyncio.create_subprocess_exec = _create_subprocess_exec


def _pid_ns(pid: int | str) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        return None


def kill_tagged_containers(tag: str) -> list[int]:
    """SIGKILL every process of this user that carries TRIAL_TAG_VAR=tag, and every other process in the PID
    namespaces of those processes. Never touches this process's own PID namespace. Returns the killed PIDs."""
    needle = f"\0{L.TRIAL_TAG_VAR}={tag}\0".encode()
    uid, own_ns = os.getuid(), _pid_ns("self")
    mine: dict[int, str | None] = {}
    tagged_ns: set[str] = set()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            ns = _pid_ns(d.name)
            mine[int(d.name)] = ns
            if needle in b"\0" + (d / "environ").read_bytes() + b"\0" and ns != own_ns:
                tagged_ns.add(ns or f"pid:{d.name}")
                mine[int(d.name)] = ns or f"pid:{d.name}"
        except OSError:
            continue
    killed = []
    for pid, ns in mine.items():
        if ns in tagged_ns and ns != own_ns and pid != os.getpid():
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
    return killed


class KitSingularityEnvironment(SingularityEnvironment):
    def __init__(self, *args, **kwargs):
        self._kit_root = L.root_from_env()
        kwargs["singularity_image_cache_dir"] = str(L.sif_dir(self._kit_root))
        super().__init__(*args, **kwargs)
        self._kit_tag = f"{self.session_id}-{uuid.uuid4().hex[:8]}"

    def _kit_check_baked(self) -> None:
        image = self._docker_image or ""
        if not (L.is_baked(self._kit_root, image) and L.server_python_ready(self._kit_root)):
            raise RuntimeError(f"No baked overlay or server python for {image} under {self._kit_root}. "
                               "Run `./rsi_kit.sh prepare-apptainer` on a compute node first (it also redoes bakes made "
                               "with an older kit_bootstrap.sh).")

    def _kit_kill_container(self) -> None:
        proc = getattr(self, "_server_process", None)
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        killed = kill_tagged_containers(self._kit_tag)
        if killed:
            self.logger.debug(f"killed {len(killed)} leftover container process(es) of {self._kit_tag}")

    async def start(self, force_build: bool) -> None:
        self._kit_check_baked()
        await super().start(force_build)

    async def _start_server(self) -> None:
        token = _EXTRA_EXEC_ARGS.set(L.trial_exec_args(self._kit_root, self._docker_image or "", self._kit_tag))
        try:
            await super()._start_server()
        except BaseException:  # includes CancelledError from harbor's build timeout
            self._kit_kill_container()
            raise
        finally:
            _EXTRA_EXEC_ARGS.reset(token)

    async def stop(self, delete: bool) -> None:
        try:
            await super().stop(delete)
        finally:
            self._kit_kill_container()
