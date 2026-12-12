#!/usr/bin/env bash
# Run on the mini (called by each runner's push.sh). Copies common/ to lab ~/Code/rsi-baselines/common.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LAB="${LAB:-lab}"
ssh "$LAB" 'mkdir -p $HOME/Code/rsi-baselines/common'
COPYFILE_DISABLE=1 tar -C "$HERE" --exclude __pycache__ -cf - . | ssh "$LAB" 'tar -C $HOME/Code/rsi-baselines/common -xf -'
ssh "$LAB" 'chmod +x $HOME/Code/rsi-baselines/common/*.sh'
echo "common/ pushed; next on lab: bash ~/Code/rsi-baselines/common/prepare_tb21_tasks.sh"
