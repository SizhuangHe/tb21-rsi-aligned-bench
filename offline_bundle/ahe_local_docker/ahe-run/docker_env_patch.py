"""Keep secrets out of `docker compose exec` argv (shared lab, `ps` is world-readable).

harbor-ljh docker.py:283-296 builds `exec -it ... -e KEY=VALUE`. This replaces
DockerEnvironment.exec so that secret-looking keys are passed by name only
(`-e KEY`); the docker CLI then copies the value from the calling process's
environment, which harbor already forwards (docker.py:150, os.environ copy).
Everything else about exec is unchanged. If a secret value is not already in
os.environ with the same value, it raises instead of falling back to KEY=VALUE.
Applied in-process on import; harbor-ljh sources are not modified.
"""
import os
import shlex

from harbor.environments.docker.docker import DockerEnvironment

_SECRET_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD")


def _is_secret(name: str) -> bool:
    return any(m in name.upper() for m in _SECRET_MARKERS)


async def _exec(self, command, cwd=None, env=None, timeout_sec=None):
    exec_command = ["exec", "-it"]
    if cwd:
        exec_command.extend(["-w", cwd])
    for key, value in (env or {}).items():
        if _is_secret(key) and value:
            if os.environ.get(key) != value:
                raise RuntimeError(f"refusing to put {key} in argv and it is not in os.environ")
            exec_command.extend(["-e", key])
        else:
            exec_command.extend(["-e", f"{key}={shlex.quote(value)}"])
    exec_command.append("main")
    exec_command.extend(["bash", "-ic", command])
    return await self._run_docker_compose_command(
        exec_command, check=False, timeout_sec=timeout_sec
    )


DockerEnvironment.exec = _exec
