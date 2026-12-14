#!/usr/bin/env bash
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="$KIT_DIR/config.env"

echo "================================================================"
echo "  Mai RSI Bloat Kit v5 — Core Agent-Harness Long-Run Setup"
echo "  20 rounds · TB2.1 57 train / 30 held-out · Gemini 4 / Claude 5"
echo "================================================================"
echo ""
echo "1) Running offline self-test (4 core collectors + generic-git + cross-file unimported check)..."
python3 "$KIT_DIR/bin/selftest.py"
echo ""

if [ -f "$CFG" ]; then
  read -r -p "config.env already exists. Reconfigure? [y/N]: " RECONF
  if [[ ! "${RECONF:-n}" =~ ^[Yy]$ ]]; then
    echo "Keeping existing config.env. Next commands:"
    echo "  ./rsi_kit.sh list"
    echo "  ./rsi_kit.sh check"
    echo "  ./rsi_kit.sh download"
    echo "  ./rsi_kit.sh run"
    exit 0
  fi
fi

echo "Choose your TB2.1-aligned Agent-Harness preset (ALL 4 run strictly on TB2.1 57 train / 30 heldout, 20 rounds, k=2/3):"
echo "  1) Aligned Core 4 × 3 symmetric models (claude-haiku-5-5, claude-sonnet-5-5, gemini-4-hydrogen) [Recommended]"
echo "  2) Aligned Core 4 × Haiku only (claude-haiku-5-5) [Lowest-cost first run]"
echo "  3) Aligned Core 4 Smoke Subset [5 train tasks × 2r, k=2, first 3 held-out tasks]"
read -r -p "Choice [1/2/3] (default 1): " PCHOICE

PROVIDER="both"
DEFAULT_FWS="meta-harness,pluginrsi,modularrsi,ahe"
DEFAULT_MODELS="claude-haiku-5-5,claude-sonnet-5-5,gemini-4-hydrogen"
DEFAULT_M="57"
DEFAULT_ITERS="20"
DEFAULT_H="0"
case "${PCHOICE:-1}" in
  2)
    PROVIDER="anthropic"
    DEFAULT_MODELS="claude-haiku-5-5"
    ;;
  3)
    PROVIDER="both"
    DEFAULT_MODELS="claude-haiku-5-5"
    DEFAULT_M="5"
    DEFAULT_ITERS="2"
    DEFAULT_H="3"
    ;;
esac

GEMINI_KEY=""
ANTHROPIC_KEY=""
if [ "$PROVIDER" = "gemini" ] || [ "$PROVIDER" = "both" ]; then
  read -r -s -p "Enter GEMINI_API_KEY (hidden): " GEMINI_KEY
  echo ""
fi
if [ "$PROVIDER" = "anthropic" ] || [ "$PROVIDER" = "both" ]; then
  read -r -s -p "Enter ANTHROPIC_API_KEY (hidden): " ANTHROPIC_KEY
  echo ""
fi

read -r -p "Frameworks to run [$DEFAULT_FWS]: " FWS
FWS="${FWS:-$DEFAULT_FWS}"
read -r -p "Models to sweep [$DEFAULT_MODELS]: " MODELS
MODELS="${MODELS:-$DEFAULT_MODELS}"
read -r -p "Aligned TB2.1 train tasks per round [$DEFAULT_M]: " M_TASKS
M_TASKS="${M_TASKS:-$DEFAULT_M}"
read -r -p "Evolution rounds per run [$DEFAULT_ITERS]: " ITERS
ITERS="${ITERS:-$DEFAULT_ITERS}"
DEFAULT_TB_DIR=""
if [ -d "$KIT_DIR/offline_bundle/tb21-tasks" ]; then
  DEFAULT_TB_DIR="$KIT_DIR/offline_bundle/tb21-tasks"
fi
read -r -p "TB2.1 flat tasks dir [${DEFAULT_TB_DIR:-auto-detect ./offline_bundle/tb21-tasks}]: " TB_DIR
TB_DIR="${TB_DIR:-$DEFAULT_TB_DIR}"

if [[ ",$FWS," == *",meta-harness,"* ]] && ! command -v uv >/dev/null 2>&1; then
  echo ""
  echo "[WARN] You selected meta-harness, but 'uv' was NOT found in PATH."
  echo "       meta-harness needs uv: upstream scripts/run_eval.sh and validate_candidate call 'uv run'."
fi

umask 077
cat > "$CFG" <<EOF
PROVIDER=$PROVIDER
GEMINI_API_KEY=$GEMINI_KEY
ANTHROPIC_API_KEY=$ANTHROPIC_KEY
USE_CUSTOM_GATEWAY=0
CUSTOM_BASE_URL=
CUSTOM_API_KEY=
CUSTOM_ANTHROPIC_BASE_URL=
OFFLINE_BUNDLE_DIR=
FRAMEWORKS=$FWS
TB21_TASKS_DIR=$TB_DIR
ALIGNED_TRAIN_TASKS=$M_TASKS
ALIGNED_HELDOUT_TASKS=$DEFAULT_H
TRIALS_PER_TASK=2
HELDOUT_TRIALS=3
MODULARRSI_REFLECT_EVERY=10
AHE_EVO_RUN_DIR=
AHE_POSTEVAL_HELDOUT=1
SOLVER_EFFORT=medium
EVOLVE_EFFORT=high
MODELS=$MODELS
META_HARNESS_PROPOSER_BACKEND=litellm
ITERATIONS=$ITERS
MAX_RUN_SECONDS=0
SAME_SOLVER=1
GEMINI_SOLVER_MODEL=gemini-4-hydrogen
GEMINI_PROPOSER_MODEL=gemini-4-hydrogen
ANTHROPIC_SOLVER_MODEL=claude-haiku-5-5
ANTHROPIC_PROPOSER_MODEL=claude-sonnet-5-5
MODULARRSI_MODULE=all
CONCURRENCY=6
WORK_ROOT=
EOF
chmod 600 "$CFG"

echo ""
echo "Saved $CFG (chmod 600)."
echo "[IMPORTANT — Cost & Safety]"
echo "  1. Neither the 4 core frameworks nor this kit stop a run on USD spend. Set a spend cap in your Gemini/Anthropic console BEFORE launching 20-round sweeps."
echo "  2. Run the small smoke test first (README.txt section 3, step 2: own config and work dir) to check the setup and measure spend."
echo "  3. meta-harness (default litellm proposer) runs model-written bash and Python on the host; its file tools stay inside the tb2 workspace, its bash tool does not; AHE/ModularRSI execute agent code in Docker (AHE uses bwrap for evolve agent). Run in a dedicated VM or non-privileged account."
echo ""
echo "Checking environment & querying live available Gemini 4 / Claude 5 models..."
"$KIT_DIR/rsi_kit.sh" check || true
echo ""
echo "Ready! Recommend running inside tmux:"
echo "  ./rsi_kit.sh download"
echo "  ./rsi_kit.sh run"
echo ""
echo "Tips:"
echo "  - Resume remaining runs           : ./rsi_kit.sh run --skip-done"
echo "  - Inspect supported frameworks    : ./rsi_kit.sh list"
echo "  - Open work/report/PHOTO_SUMMARY.html in browser and zoom out (Cmd/Ctrl and minus) until the widest CSV line fits, then photograph the chart, the scorecard and the whole CSV section."
