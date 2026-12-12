#!/usr/bin/env bash
# Run on lab, once. No sudo, no system pip. Standalone uv in ~/.local/bin + project venv.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
fi
uv --version

# python 3.13 is fetched by uv (python-build-standalone from github releases); system is 3.14
uv venv --python 3.13 "$HERE/.venv"
uv pip install --python "$HERE/.venv/bin/python" -e "$ROOT/harbor-ljh" pyyaml

"$HERE/.venv/bin/harbor" run --help >/dev/null && echo "harbor CLI ok"
PYTHONPATH="$ROOT/ahe:$HERE" "$HERE/.venv/bin/python" -c "import ahe_run_agent; print('agent import ok')"

export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
docker --version
docker compose version
docker info --format 'rootless={{.SecurityOptions}} cgroup={{.CgroupVersion}}'
echo "env_setup done"
