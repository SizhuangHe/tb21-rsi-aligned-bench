#!/usr/bin/env bash
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD="${1:-help}"
shift || true

case "$CMD" in
  list|check|download|run|report|prepare-apptainer|slurm-script|smoke)
    exec python3 "$KIT_DIR/bin/runner.py" "$CMD" "$@"
    ;;
  scan)
    # Usage: ./rsi_kit.sh scan <framework> <run_dir> [name]
    FW="${1:?Usage: ./rsi_kit.sh scan <framework> <run_dir> [name]}"
    RDIR="${2:?Usage: ./rsi_kit.sh scan <framework> <run_dir> [name]}"
    NAME="${3:-$(basename "$RDIR")}"
    # Pass --name only when given: for meta-harness it selects logs/<name>/ (no fallback to other runs)
    NAME_ARGS=()
    if [ -n "${3:-}" ]; then NAME_ARGS=(--name "$3"); fi
    WORK_ROOT_DIR="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import runner; from pathlib import Path; print(runner.work_root(runner.load_config(Path(sys.argv[2]))))' "$KIT_DIR/bin" "$KIT_DIR/config.env")"
    OUT="$WORK_ROOT_DIR/snapshots/${FW}__${NAME}"
    python3 "$KIT_DIR/bin/snapshot_collector.py" --framework "$FW" --run-dir "$RDIR" ${NAME_ARGS[@]+"${NAME_ARGS[@]}"} --out-dir "$OUT"
    python3 "$KIT_DIR/bin/runner.py" report
    ;;
  smoke-check)
    exec python3 "$KIT_DIR/bin/smoke_check.py" "$@"
    ;;
  selftest)
    exec python3 "$KIT_DIR/bin/selftest.py"
    ;;
  help|-h|--help)
    cat <<'EOF'
Mai RSI Bloat Kit v5 — Focused Agent-Harness Long-Run Bloat Tracker (Core 4 + generic-git)

Usage:
  ./START.sh                                       Interactive setup wizard (API keys + Core preset)
  ./rsi_kit.sh list                                List the 4 Core Agent-Harness frameworks
  ./rsi_kit.sh check                               Check tools + auto-discover live Gemini 4 / Claude 5 model IDs
  ./rsi_kit.sh selftest                            Zero-API offline test (4 core + generic-git + killpg + rounds.csv)
  ./rsi_kit.sh download [frameworks...]            Clone & setup selected frameworks (offline_bundle/ supported)
  ./rsi_kit.sh run [options] [frameworks...]       Run (framework x model) sweep + snapshot + report
      --models <csv>                               Override MODELS, e.g. gemini-4-neon,claude-sonnet-5-5,claude-opus-5-5
      --iters <N>                                  Override rounds per run
      --skip-done                                  Resume: skip (framework, model) pairs with existing rounds.json
  ./rsi_kit.sh smoke [--config F] [--models csv] [fw...]  1-round smoke test (2 train tasks, 1 held-out task, work-smoke/) + acceptance check
  ./rsi_kit.sh smoke-check [--config F]            Re-check a finished smoke dir (no runs, no API calls)
  ./rsi_kit.sh scan <fw> <dir> [name]              Scan any existing run dir (or generic-git repo)
  ./rsi_kit.sh report                              Print phone-photo SCORECARD + write rounds.csv + PHOTO_SUMMARY.html
  ./rsi_kit.sh prepare-apptainer                   CONTAINER_BACKEND=apptainer: pull task images to .sif and bake
                                                   one overlay per image (inside a Slurm job, see README)
  ./rsi_kit.sh slurm-script <command...>           Write a Slurm job script that runs `./rsi_kit.sh <command...>`
                                                   (SLURM_* keys in config.env); prints the sbatch command

Core Agent-Harness Frameworks (Native Terminal-Bench 2.1 / Harbor):
  meta-harness, pluginrsi, modularrsi, ahe
  Generic scan: generic-git (via ./rsi_kit.sh scan generic-git <repo_dir>)

Outputs for phone photos:
  work/report/SCORECARD.txt                        Compact <=80-col summary table (LOC, Active Bundle, UnimpPy, Cost)
  work/report/rounds.csv                           One row per round (all columns, exact values)
  work/report/PHOTO_SUMMARY.html                   Open in browser: SVG curves + table + the whole CSV as text
EOF
    ;;
  *)
    echo "Unknown command: $CMD (run ./rsi_kit.sh help)" >&2
    exit 2
    ;;
esac
