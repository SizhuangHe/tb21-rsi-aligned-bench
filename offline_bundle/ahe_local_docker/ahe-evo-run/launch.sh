#!/usr/bin/env bash
# AHE evolve loop on TB2.1, lab rootless Docker. Run on lab, inside tmux (the loop runs for many hours).
# Required env:
#   OUT  MODE (full|split)  CONCURRENCY
#   SOLVER_MODEL SOLVER_EFFORT   EVOLVE_MODEL EVOLVE_EFFORT
#   base URL: PRISM_BASE_URL, or per role SOLVER_BASE_URL / EVOLVE_BASE_URL / ADB_BASE_URL
#   keys: exported in this shell; only their NAMES are passed on:
#         SOLVER_KEY_VAR / EVOLVE_KEY_VAR / ADB_KEY_VAR (default PRISM_API_KEY)
# Optional: ITERATIONS=10 K=2 HELDOUT_K=1 TIMEOUT_MULTIPLIER= INSTALL=local DROP_SAMPLING=0
#   SOLVER_API_TYPE/EVOLVE_API_TYPE=openai_responses  ADB_MODEL(=EVOLVE_MODEL) ADB_EFFORT= ADB_API_TYPE=
#   ADB_CONCURRENCY=16 TASK_DIR RESULTS_ROOT
#   SMOKE_TASKS=a,b  (MODE=split, OUT must start with smoke-; searches only those train tasks; see RUNBOOK)
#   RESUME_FROM=N (same OUT; skips prepare, resumes at iteration N)  CHECK_ONLY=1  DRY_RUN=1
#   AGENT_SANDBOX=bwrap|off (default bwrap: evolve agent + ADB tools confined, see agent_sandbox.py;
#     recorded in run.json at prepare, a resume must use the same value)
# After the loop exits (report-only, needs only OUT + the solver key exported):
#   POSTEVAL=heldout OUT=...   (MODE=split) each iteration's evaluated harness + final harness on the 30 held-out tasks
#   POSTEVAL=search  OUT=...   final harness (output of the last evolve step) on the search set, k=K
#   POSTEVAL_LABELS=iteration_001,final  restricts which harnesses
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
AHE="$ROOT/ahe"
PY="$HERE/.venv/bin/python"
RESULTS="${RESULTS_ROOT:-$ROOT/ahe-evo-results}"

if [ -n "${POSTEVAL:-}" ]; then
  : "${OUT:?OUT required}"
  RUN="$RESULTS/$OUT"
  export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
  export PATH="$HERE/.venv/bin:$HOME/.local/bin:$PATH"
  export TMPDIR="$RUN/tmp"
  CMD=("$PY" "$HERE/ahe_evo.py" posteval --run-dir "$RUN" --set "$POSTEVAL" --labels "${POSTEVAL_LABELS:-}")
  echo "[posteval] ${CMD[*]}"
  [ "${DRY_RUN:-0}" = "1" ] && { echo "[posteval] DRY_RUN, not starting"; exit 0; }
  "${CMD[@]}" 2>&1 | tee -a "$RUN/posteval.log"
  exit 0
fi

: "${OUT:?OUT required}"
: "${MODE:?MODE must be full or split}"
: "${CONCURRENCY:?CONCURRENCY required}"
: "${SOLVER_MODEL:?}" "${SOLVER_EFFORT:?}" "${EVOLVE_MODEL:?}" "${EVOLVE_EFFORT:?}"
SOLVER_BASE_URL="${SOLVER_BASE_URL:-${PRISM_BASE_URL:-}}"
EVOLVE_BASE_URL="${EVOLVE_BASE_URL:-${PRISM_BASE_URL:-}}"
ADB_BASE_URL="${ADB_BASE_URL:-$EVOLVE_BASE_URL}"
: "${SOLVER_BASE_URL:?set PRISM_BASE_URL or SOLVER_BASE_URL}" "${EVOLVE_BASE_URL:?set PRISM_BASE_URL or EVOLVE_BASE_URL}"
SOLVER_KEY_VAR="${SOLVER_KEY_VAR:-PRISM_API_KEY}"
EVOLVE_KEY_VAR="${EVOLVE_KEY_VAR:-PRISM_API_KEY}"
ADB_KEY_VAR="${ADB_KEY_VAR:-$EVOLVE_KEY_VAR}"
TASK_DIR="${TASK_DIR:-$ROOT/tb21-tasks}"
RUN="$RESULTS/$OUT"

ARGS=(prepare --run-dir "$RUN" --mode "$MODE" --task-dir "$TASK_DIR"
  --iterations "${ITERATIONS:-10}" --k "${K:-2}" --concurrency "$CONCURRENCY" --heldout-k "${HELDOUT_K:-1}"
  --install "${INSTALL:-local}"
  --solver-model "$SOLVER_MODEL" --solver-effort "$SOLVER_EFFORT" --solver-base-url "$SOLVER_BASE_URL"
  --solver-key-var "$SOLVER_KEY_VAR" --solver-api-type "${SOLVER_API_TYPE:-openai_responses}"
  --evolve-model "$EVOLVE_MODEL" --evolve-effort "$EVOLVE_EFFORT" --evolve-base-url "$EVOLVE_BASE_URL"
  --evolve-key-var "$EVOLVE_KEY_VAR" --evolve-api-type "${EVOLVE_API_TYPE:-openai_responses}"
  --adb-model "${ADB_MODEL:-$EVOLVE_MODEL}" --adb-effort "${ADB_EFFORT:-}" --adb-base-url "$ADB_BASE_URL"
  --adb-key-var "$ADB_KEY_VAR" --adb-api-type "${ADB_API_TYPE:-}" --adb-concurrency "${ADB_CONCURRENCY:-16}")
[ -n "${TIMEOUT_MULTIPLIER:-}" ] && ARGS+=(--timeout-multiplier "$TIMEOUT_MULTIPLIER")
[ "${DROP_SAMPLING:-0}" = "1" ] && ARGS+=(--drop-sampling)
[ -n "${SMOKE_TASKS:-}" ] && ARGS+=(--smoke-tasks "$SMOKE_TASKS")

export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
export PATH="$HERE/.venv/bin:$HOME/.local/bin:$PATH"   # evolve.py calls `harbor`; evolve agent calls `python`
export PYTHONPATH="$ROOT/ahe-run:$HERE"                # evolve.py prepends ahe/ (agent import ahe_evo_agent:*)
export USE_BP_E2B=False                                # AHE's own install template, no E2B
export TMPDIR="$RUN/tmp"
export AGENT_SANDBOX="${AGENT_SANDBOX:-bwrap}"

RUNCMD=(nice -n 10 "$PY" "$HERE/ahe_evo.py" run --run-dir "$RUN" --start-iteration "${RESUME_FROM:-1}")

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[dry-run] env: DOCKER_HOST=$DOCKER_HOST USE_BP_E2B=$USE_BP_E2B PYTHONPATH=$PYTHONPATH TMPDIR=$TMPDIR"
  echo "[dry-run] key vars (names only): solver=$SOLVER_KEY_VAR evolve=$EVOLVE_KEY_VAR adb=$ADB_KEY_VAR"
  echo "[dry-run] AGENT_SANDBOX=$AGENT_SANDBOX"
  echo "[dry-run] SMOKE_TASKS=${SMOKE_TASKS:-<none>}"
  for v in "$SOLVER_KEY_VAR" "$EVOLVE_KEY_VAR" "$ADB_KEY_VAR"; do
    if [ -n "${!v:-}" ]; then echo "[dry-run]   $v is set"; else echo "[dry-run]   $v is NOT set"; fi
  done
  echo "[dry-run] python3 ahe_evo.py ${ARGS[*]}"
  DPY="$PY"; [ -x "$DPY" ] || DPY=python3
  "$DPY" "$HERE/ahe_evo.py" "${ARGS[@]}" --dry-run
  echo "[dry-run] then: ${RUNCMD[*]} 2>&1 | tee -a $RUN/launch.log"
  echo "[dry-run] harbor command per iteration is built by evolve.py:_build_harbor_cmd + patch; see CHECK_ONLY=1"
  echo "[dry-run] nothing written, nothing started"
  exit 0
fi

[ -x "$PY" ] || { echo "run env_setup.sh first" >&2; exit 2; }
. "$ROOT/common/check_flat.sh"
check_flat "$TASK_DIR"
if [ -z "${RESUME_FROM:-}" ]; then
  "$PY" "$HERE/ahe_evo.py" "${ARGS[@]}"
else
  [ -f "$RUN/run.json" ] || { echo "RESUME_FROM set but $RUN/run.json missing" >&2; exit 2; }
fi

if [ "${CHECK_ONLY:-0}" = "1" ]; then
  "$PY" "$HERE/ahe_evo.py" check --run-dir "$RUN" ${ALLOW_MISSING_KEYS:+--allow-missing-keys}
  exit 0
fi

for v in "$SOLVER_KEY_VAR" "$EVOLVE_KEY_VAR" "$ADB_KEY_VAR"; do
  [ -n "${!v:-}" ] || { echo "$v is not set in this shell" >&2; exit 2; }
done
df -h "$RUN" | tail -1
cd "$AHE"
"${RUNCMD[@]}" 2>&1 | tee -a "$RUN/launch.log"
