#!/usr/bin/env bash
# Run on the mini. Reuses ahe-run/push.sh (pushes ahe + harbor-ljh HEAD, ahe-run, common/), then copies ahe-evo-run.
set -euo pipefail
LAB="${LAB:-lab}"
SRC="$HOME/Code/rsi-baselines"
"$SRC/ahe-run/push.sh"
ssh "$LAB" 'mkdir -p $HOME/Code/rsi-baselines/ahe-evo-run'
COPYFILE_DISABLE=1 tar -C "$SRC/ahe-evo-run" --exclude .venv --exclude .build --exclude __pycache__ \
  --exclude '.scratch*' --exclude '.selftest*' --exclude '.split_raw*' -cf - . \
  | ssh "$LAB" 'tar -C $HOME/Code/rsi-baselines/ahe-evo-run -xf -'
ssh "$LAB" 'chmod +x $HOME/Code/rsi-baselines/ahe-evo-run/*.sh'
echo "ahe-evo-run pushed"
