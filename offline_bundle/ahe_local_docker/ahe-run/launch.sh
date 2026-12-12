#!/usr/bin/env bash
# One arm of the AHE eval on TB2.1 with local rootless Docker. Run on lab.
# Required env: ARM (seed|evolved), OUT, MODEL_BASE_URL, MODEL_NAME
# Optional env: REPEATS=5 CONCURRENCY=4 TASKS=all MODEL_REASONING_EFFORT=medium
#   MODEL_API_KEY (read from env only) MODEL_API_TYPE=openai_responses
#   TASK_DIR INSTALL=local|ahe DROP_SAMPLING=0 DRY_RUN=0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"          # ~/Code/rsi-baselines
AHE="$ROOT/ahe"

: "${ARM:?ARM must be seed or evolved}"
: "${OUT:?OUT name required}"
: "${MODEL_BASE_URL:?}"
: "${MODEL_NAME:?}"
REPEATS="${REPEATS:-5}"
CONCURRENCY="${CONCURRENCY:-4}"
TASKS="${TASKS:-all}"
EFFORT="${MODEL_REASONING_EFFORT:-medium}"
API_TYPE="${MODEL_API_TYPE:-openai_responses}"
TASK_DIR="${TASK_DIR:-$ROOT/tb21-tasks}"   # flat 87-task dir from common/prepare_tb21_tasks.sh
INSTALL="${INSTALL:-local}"
RESULTS="${RESULTS_ROOT:-$ROOT/ahe-results}"

case "$ARM" in
  seed)    SRC="$AHE/agents/code_agent_simple" ;;
  evolved) SRC="$AHE/experiments/evolved_harness" ;;
  *) echo "ARM must be seed or evolved" >&2; exit 2 ;;
esac
case "$INSTALL" in
  local) AGENT="ahe_run_agent:LocalPinnedNexAU" ;;
  ahe)   AGENT="ahe_run_agent:SecurePinnedNexAU" ;;
  *) echo "INSTALL must be local or ahe" >&2; exit 2 ;;
esac
[ -x "$HERE/.venv/bin/harbor" ] || { echo "run env_setup.sh first" >&2; exit 2; }
[ -d "$SRC" ] || { echo "missing $SRC (run push.sh)" >&2; exit 2; }
. "$ROOT/common/check_flat.sh"
check_flat "$TASK_DIR"
if [ -z "${MODEL_API_KEY:-}" ]; then
  echo "[warn] MODEL_API_KEY unset; sending a placeholder key (keyless proxy only)" >&2
fi

ARM_DIR="$RESULTS/$OUT/$ARM"
[ -e "$ARM_DIR" ] && { echo "$ARM_DIR exists; use a new OUT" >&2; exit 2; }
mkdir -p "$ARM_DIR/jobs" "$ARM_DIR/tmp"

DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
export DOCKER_HOST

DROP=()
[ "${DROP_SAMPLING:-0}" = "1" ] && DROP=(--drop-sampling)
"$HERE/.venv/bin/python" "$HERE/prep_workspace.py" --src "$SRC" --dst "$ARM_DIR/workspace" \
  --effort "$EFFORT" --api-type "$API_TYPE" ${DROP[@]+"${DROP[@]}"}

CMD=(nice -n 10 "$HERE/.venv/bin/harbor" run
  --env docker
  --model "$MODEL_NAME"
  --n-concurrent "$CONCURRENCY"
  --ak "config_path=$ARM_DIR/workspace/code_agent.yaml"
  --agent-import-path "$AGENT"
  -k "$REPEATS"
  -p "$TASK_DIR"
  --jobs-dir "$ARM_DIR/jobs"
  --job-name "$ARM"
  --no-delete)
if [ "$TASKS" != "all" ]; then
  IFS=',' read -r -a TLIST <<< "$TASKS"
  for t in "${TLIST[@]}"; do CMD+=(-t "$t"); done
fi

cat > "$ARM_DIR/meta.json" <<JSON
{"arm":"$ARM","out":"$OUT","repeats":$REPEATS,"concurrency":$CONCURRENCY,"tasks":"$TASKS",
 "task_dir":"$TASK_DIR","model":"$MODEL_NAME","reasoning_effort":"$EFFORT","api_type":"$API_TYPE",
 "install":"$INSTALL","ahe_commit":"$(git -C "$AHE" rev-parse HEAD 2>/dev/null || echo unknown)",
 "harbor_commit":"$(git -C "$ROOT/harbor-ljh" rev-parse HEAD 2>/dev/null || echo unknown)",
 "started":"$(date -Is)"}
JSON

echo "[launch] ${CMD[*]}"
[ "${DRY_RUN:-0}" = "1" ] && { echo "[launch] DRY_RUN, not starting"; exit 0; }

cd "$AHE"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$AHE:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export USE_BP_E2B=False
export TMPDIR="$ARM_DIR/tmp"
export LLM_MODEL="$MODEL_NAME"
export LLM_BASE_URL="$MODEL_BASE_URL"
export LLM_API_KEY="${MODEL_API_KEY:-EMPTY}"
"${CMD[@]}" 2>&1 | tee "$ARM_DIR/launch.log"
