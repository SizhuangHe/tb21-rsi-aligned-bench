#!/usr/bin/env bash
# Run on lab, once (nice -n 19). No sudo, no system pip. Own venv: harbor-ljh (editable) + NexAU pinned as in
# ahe/pyproject.toml + greenlet (sqlalchemy 2.1 no longer pulls it; nexau lists it only in its async-db extra)
# + agent_debugger_core from a patched copy (web tools removed) + python-dotenv/pyyaml/e2b.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
AHE="$ROOT/ahe"
export PATH="$HOME/.local/bin:$PATH"
export TMPDIR="$HERE/.build/tmp"
mkdir -p "$TMPDIR"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
fi
uv --version
[ -x "$HERE/.venv/bin/python" ] || uv venv --python 3.13 "$HERE/.venv"
VPY="$HERE/.venv/bin/python"
uv pip install --python "$VPY" pyyaml

# ADB source copy with web_search/web_read removed from its agent config (no SERPER key). Copy made once.
ADB_SRC="$HERE/.build/adb_src"
if [ ! -d "$ADB_SRC" ]; then
  cp -r "$AHE/agents/evolve_agent/skills/agent-debugger-cli/_source" "$ADB_SRC"
  "$VPY" - "$ADB_SRC/agent_debugger_core/runtime/agent_config.yaml" <<'PYEOF'
import sys, yaml
p = sys.argv[1]
y = yaml.safe_load(open(p))
before = [t["name"] for t in y["tools"]]
y["tools"] = [t for t in y["tools"] if t["name"] not in ("web_search", "web_read")]
yaml.safe_dump(y, open(p, "w"), sort_keys=False, allow_unicode=True)
print("adb tools:", before, "->", [t["name"] for t in y["tools"]])
PYEOF
fi

uv pip install --python "$VPY" -c "$HERE/constraints.txt" \
  -e "$ROOT/harbor-ljh" \
  "nexau @ git+https://github.com/hzhua/nexau.git@28511d9f0362191a6c378fd441b2be55309a9e32" \
  python-dotenv e2b "greenlet>=3.0.0" "$ADB_SRC"

"$HERE/.venv/bin/harbor" run --help >/dev/null && echo "harbor CLI ok"
"$HERE/.venv/bin/adb" --help >/dev/null && echo "adb CLI ok"
PYTHONPATH="$AHE:$ROOT/ahe-run:$HERE" "$VPY" -c "from nexau import Agent, AgentConfig; import agent_debugger_core, ahe_evo_agent; print('imports ok')"

export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
docker --version
docker compose version
docker info --format 'rootless={{.SecurityOptions}} cgroup={{.CgroupVersion}}'
echo "env_setup done"
