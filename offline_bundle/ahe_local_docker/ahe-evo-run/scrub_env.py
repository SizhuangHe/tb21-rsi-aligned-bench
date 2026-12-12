"""Keep API keys out of the shell that the evolve agent / ADB agent run (nexau LocalSandbox).

nexau/archs/sandbox/local_sandbox.py:_build_local_envs merges os.environ into every shell command
(or returns None = inherit), so `env` inside the agent's run_shell_command would print the key into
the agent's trace and send it to the model. This drops variables whose name contains KEY, SECRET,
TOKEN or PASSWORD from those shells only. The agent process itself keeps them (it needs the key).
"""
import os

_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD")


def _clean(env):
    return {k: v for k, v in env.items() if not any(m in k.upper() for m in _MARKERS)}


def patch():
    from nexau.archs.sandbox.local_sandbox import LocalSandbox

    def _build_local_envs(self, per_call_envs=None):
        merged = self._merge_envs(per_call_envs) or {}
        return _clean({**os.environ, **merged})

    LocalSandbox._build_local_envs = _build_local_envs
