# Sourced by the launchers: check_flat <dir>. Needs the flat TB2.1 dir with exactly 87 task subdirs.
check_flat() {
  local d="$1" n
  [ -d "$d" ] || { echo "task dir $d not found: run common/prepare_tb21_tasks.sh on lab first" >&2; exit 2; }
  n=$(find "$d" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
  [ "$n" = 87 ] || { echo "task dir $d has $n task subdirs, expected 87" >&2; exit 2; }
}
