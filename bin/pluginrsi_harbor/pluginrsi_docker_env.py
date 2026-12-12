"""Harbor local Docker with one compose project per trial (kit-side adapter for PluginRSI).

PluginRSI names every Harbor trial "trial" (evaluation/benchmarks/terminal_bench.py), so Harbor's
session id, and with it the docker compose project, is "trial__env" for every concurrent attempt.
This subclass appends a digest of the trial directory, which is unique per attempt.
bin/runner.py pluginrsi_compose_project() computes the same name for the end-of-run cleanup; selftest checks
that the two agree.
"""
import hashlib

from harbor.environments.docker.docker import DockerEnvironment


class PerTrialDockerEnvironment(DockerEnvironment):
    def __init__(self, *args, session_id: str, trial_paths, **kwargs):
        digest = hashlib.sha1(str(trial_paths.trial_dir.resolve()).encode()).hexdigest()[:12]
        super().__init__(*args, session_id=f"{session_id}-{digest}", trial_paths=trial_paths, **kwargs)
