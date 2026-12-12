#!/usr/bin/env bash
# Run on the mini. Pushes AHE + harbor-ljh (HEAD of the local clones) and ahe-run to lab.
# Uses bare repos on lab + worktree checkouts. No GitHub remote is touched.
set -euo pipefail
LAB="${LAB:-lab}"
SRC="$HOME/Code/rsi-baselines"
DST='Code/rsi-baselines'   # relative to lab $HOME

for r in ahe harbor-ljh; do
  git -C "$SRC/$r" diff --quiet && git -C "$SRC/$r" diff --cached --quiet \
    || { echo "$r has uncommitted changes" >&2; exit 1; }
  ssh "$LAB" "mkdir -p $DST/.bare && { [ -d $DST/.bare/$r.git ] || git init --bare -q $DST/.bare/$r.git; }"
  git -C "$SRC/$r" push "$LAB:$DST/.bare/$r.git" "HEAD:refs/heads/main" --force
  ssh "$LAB" "cd $DST && { [ -d $r/.git ] || git clone -q .bare/$r.git $r; } && git -C $r fetch -q origin && git -C $r checkout -q --detach origin/main && git -C $r rev-parse HEAD"
done
echo "expected: ahe $(git -C "$SRC/ahe" rev-parse HEAD)  harbor-ljh $(git -C "$SRC/harbor-ljh" rev-parse HEAD)"

# scripts (not a git repo): tar over ssh, keeps an existing .venv
ssh "$LAB" "mkdir -p $DST/ahe-run"
tar -C "$SRC/ahe-run" --exclude .venv --exclude __pycache__ -cf - . | ssh "$LAB" "tar -C $DST/ahe-run -xf -"
ssh "$LAB" "chmod +x $DST/ahe-run/*.sh"
"$(dirname "$0")/../common/push_common.sh"
echo "pushed"
