"""AHE's PinnedNexAU with (a) a tolerant install template (same pins) and
(b) secrets passed to `docker compose exec` by name only (docker_env_patch).

Import paths for harbor (PYTHONPATH includes this dir):
  ahe_run_agent:LocalPinnedNexAU   tolerant install template
  ahe_run_agent:SecurePinnedNexAU  AHE's original install template
"""

from pathlib import Path

import docker_env_patch  # noqa: F401  (patches DockerEnvironment.exec)
from agents.harbor_nexau import PinnedNexAU


class LocalPinnedNexAU(PinnedNexAU):
    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).with_name("install_nexau_local.sh.j2")


class SecurePinnedNexAU(PinnedNexAU):
    pass
