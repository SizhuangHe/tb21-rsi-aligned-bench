#!/usr/bin/env bash
# Run ON LAB, once. Builds the flat Harbor task dir ~/Code/rsi-baselines/tb21-tasks/<name>/ by COPYING the 87 pinned
# <name>/<digest> dirs listed in tb21_refs.json (symlinks would resolve to digest names; Harbor `-p` names a task by
# path.resolve().name). Copies include tests/ and solution/ (Harbor needs them); this script never reads them.
# Refuses to touch an existing non-empty target. Deletes nothing.
#   Optional env: TB_SRC (default ~/Code/pi-rsi-bench/tasks/terminal-bench)  OUT_DIR (default ~/Code/rsi-baselines/tb21-tasks)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REFS="$HERE/tb21_refs.json"
TB_SRC="${TB_SRC:-$HOME/Code/pi-rsi-bench/tasks/terminal-bench}"
OUT_DIR="${OUT_DIR:-$HOME/Code/rsi-baselines/tb21-tasks}"
[ -f "$REFS" ] || { echo "missing $REFS (run push)" >&2; exit 2; }
[ -d "$TB_SRC" ] || { echo "missing source tree $TB_SRC" >&2; exit 2; }
if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR")" ]; then
  echo "$OUT_DIR exists and is not empty; not overwriting. Use a new OUT_DIR or move it away yourself." >&2
  exit 3
fi
mkdir -p "$OUT_DIR"
python3 -I - "$REFS" "$TB_SRC" "$OUT_DIR" <<'PYEOF'
import json, os, subprocess, sys
refs, src, out = sys.argv[1:4]
d = json.load(open(refs))
rows = []
for name in sorted(d):
    dig = d[name].removeprefix("sha256:")
    s = os.path.join(src, name, dig)
    if not os.path.isdir(s):
        sys.exit(f"missing {s}")
    t = os.path.join(out, name)
    subprocess.run(["nice", "-n", "10", "cp", "-r", s, t], check=True)
    n = sum(len(f) for _, _, f in os.walk(t))
    rows.append((name, dig, n))
    print(f"{name} {dig[:12]} files={n}", flush=True)
with open(os.path.join(out, "MANIFEST.txt"), "w") as f:
    f.write("name\tdigest\tfiles\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
print(f"done: {len(rows)} tasks -> {out}")
PYEOF
