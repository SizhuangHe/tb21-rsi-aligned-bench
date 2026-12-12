# Put on PYTHONPATH of `adb` subprocesses only (ahe_evo.py invoke_adb): scrub keys from ADB's shell tool and,
# with AGENT_SANDBOX=bwrap, confine ADB's tools (agent_sandbox.py; roots come from AGENT_SANDBOX_* env).
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import scrub_env
    scrub_env.patch()
except Exception as e:  # never break adb; report on stderr
    print(f"[adb_shim] scrub_env not applied: {e}", file=sys.stderr)

try:
    # ADB's agent_config.yaml (installed package) keeps web_search/web_read; web_read does plain HTTP from
    # this host process (no sandbox), e.g. raw.githubusercontent.com. Drop both, as for the evolve agent.
    import nexau
    _orig_from_yaml = nexau.AgentConfig.from_yaml

    def _from_yaml(*a, **kw):
        cfg = _orig_from_yaml(*a, **kw)
        if getattr(cfg, "name", None) == "debugger_agent":
            cfg.tools = [t for t in cfg.tools if getattr(t, "name", None) not in ("web_search", "web_read")]
        return cfg
    nexau.AgentConfig.from_yaml = _from_yaml
except BaseException as e:  # noqa: BLE001
    print(f"[adb_shim] could not drop ADB web tools ({type(e).__name__}: {e}); refusing to run adb", file=sys.stderr)
    os._exit(3)

try:
    import agent_sandbox
    if agent_sandbox.patch() == "bwrap":
        # ADB's agent_config.yaml (installed package) uses LongToolOutputMiddleware's default temp_dir
        # /tmp/nexau_tool_outputs; point it at $TMPDIR/nexau_tool_outputs, which the sandbox allows.
        # Same sys.path entry that agent_debugger_core's bootstrap adds (AHE_HOME/agents/evolve_agent).
        evolve_agent_dir = str(Path(os.environ["AHE_HOME"]) / "agents" / "evolve_agent")
        if evolve_agent_dir not in sys.path:
            sys.path.insert(0, evolve_agent_dir)
        from middleware import long_tool_output as _lto
        _orig_init = _lto.LongToolOutputMiddleware.__init__

        def _init(self, *a, **kw):
            _orig_init(self, *a, **kw)
            if self.temp_dir == _lto._DEFAULT_TEMP_DIR:
                self.temp_dir = agent_sandbox.tool_outputs_dir()
        _lto.LongToolOutputMiddleware.__init__ = _init
except BaseException as e:  # noqa: BLE001 - never run ADB unconfined when a sandbox was asked for
    print(f"[adb_shim] agent sandbox not applied ({type(e).__name__}: {e}); refusing to run adb", file=sys.stderr)
    os._exit(3)
