"""Harbor agent for the evolve run: ahe-run's LocalPinnedNexAU (key by NAME via docker_env_patch) with an
install template that adds "ag-ui-protocol<1" (see install_nexau_evo.sh.j2). Import path for harbor:
  ahe_evo_agent:EvoPinnedNexAU     (PYTHONPATH must contain ahe/, ahe-run/, ahe-evo-run/)
"""
from pathlib import Path

from ahe_run_agent import LocalPinnedNexAU


class EvoPinnedNexAU(LocalPinnedNexAU):
    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).with_name("install_nexau_evo.sh.j2")
