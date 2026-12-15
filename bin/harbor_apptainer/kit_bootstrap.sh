#!/bin/bash
# Kit version of harbor's singularity bootstrap.sh (harbor/environments/singularity/bootstrap.sh), used by
# kit_singularity_env.py and by `./rsi_kit.sh prepare-apptainer`. Same steps, except:
#   - The harbor server runs on a standalone Python bound read-only at /opt/harbor-python (with uvicorn and
#     fastapi). harbor's script apt-installs python3 when /usr/bin/python3 is missing, which changes the image the
#     agent sees; this script never installs python3, and /opt/harbor-python/bin is not put on PATH.
#   - apt-get update runs only when tmux has to be installed (the baked overlay already has tmux).
#   - asciinema is not installed: on apt images it pulls in python3. The agent installs it itself when it
#     records the terminal, as it does under Docker.
#   - ~/.bashrc and ~/.bash_profile are not touched and TMUX_TMPDIR is not set: docker leaves them alone, and a new
#     ~/.bash_profile stops login shells (tmux panes) from reading ~/.bashrc through ~/.profile. The container's /tmp
#     is private, so tmux's default socket dir works.
#   - Nothing is exported (harbor's script exports WORKDIR, HARBOR_STAGING, DEBIAN_FRONTEND, HARBOR_PYTHON and
#     TMUX_TMPDIR, which the server then passes to every command); a task's setup.sh still sees them as shell vars.
# Usage: bootstrap.sh WORKDIR [args for the server python...]
WORKDIR="${1:-/app}"; shift
HARBOR_STAGING="/staging/env_files"
mkdir -p "$WORKDIR"

HARBOR_PYTHON=/opt/harbor-python/bin/python3
if ! "$HARBOR_PYTHON" -c "import uvicorn, fastapi" 2>/dev/null; then
  echo "[harbor] FATAL: no usable server python at /opt/harbor-python (run ./rsi_kit.sh prepare-apptainer)" >&2
  exit 1
fi

# --- tmux (for terminal-based agents), as in harbor's script ---
if ! command -v tmux >/dev/null 2>&1; then
  echo "[harbor] Installing tmux..." >&2
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq 2>/dev/null || true
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux 2>/dev/null || true
  elif command -v dnf >/dev/null 2>&1; then dnf install -y tmux 2>/dev/null || true
  elif command -v yum >/dev/null 2>&1; then yum install -y tmux 2>/dev/null || true
  elif command -v apk >/dev/null 2>&1; then apk add --no-cache tmux 2>/dev/null || true
  fi
fi

# --- Task-specific setup (sourced so it can export/override HARBOR_PYTHON), as in harbor's script ---
if [ -f "$HARBOR_STAGING/setup.sh" ]; then
  echo "[harbor] Running task setup.sh..." >&2
  source "$HARBOR_STAGING/setup.sh"
fi

exec "$HARBOR_PYTHON" "$@"
