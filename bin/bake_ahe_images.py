#!/usr/bin/env python3
"""Pre-bake install_nexau_evo.sh.j2 onto TB2.1 task Docker images so containers skip venv setup at runtime."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = KIT_DIR / "offline_bundle" / "ahe_local_docker" / "ahe-evo-run" / "install_nexau_evo.sh.j2"
DEFAULT_SPLIT = KIT_DIR / "tb21_split.json"


def target_image_tag(prefix: str, task_id: str) -> str:
    return f"{prefix.rstrip('/')}/{task_id}:latest"


def read_base_image(task_dir: Path) -> str | None:
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        return None
    data = tomllib.loads(toml_path.read_text())
    env_tbl = data.get("environment") or {}
    img = env_tbl.get("docker_image")
    return str(img).strip() if img else None


def resolve_task_ids(tasks_dir: Path, task_ids_csv: str, split_file: Path) -> list[str]:
    if task_ids_csv.strip():
        return [t.strip() for t in task_ids_csv.split(",") if t.strip()]
    if split_file.is_file():
        split = json.loads(split_file.read_text())
        return list(dict.fromkeys(list(split.get("train") or []) + list(split.get("heldout") or [])))
    return sorted(p.name for p in tasks_dir.iterdir() if p.is_dir() and (p / "task.toml").is_file())


def build_image(base_image: str, tag: str, template_path: Path, dry_run: bool = False) -> tuple[bool, list[str]]:
    cmd = ["docker", "build", "-t", tag]
    if dry_run:
        print(f"[dry-run] {base_image} -> {tag}: {' '.join(cmd)} <tmp-ctx>")
        return True, [*cmd, "<tmp-ctx>"]
    with tempfile.TemporaryDirectory(prefix="ahe_bake_") as tmp:
        ctx = Path(tmp)
        shutil.copy2(template_path, ctx / "install_nexau_evo.sh")
        (ctx / "Dockerfile").write_text(
            f"FROM {base_image}\n"
            "COPY install_nexau_evo.sh /tmp/install_nexau_evo.sh\n"
            "RUN bash /tmp/install_nexau_evo.sh && test -x /opt/nexau-venv/bin/nexau-harbor\n"
        )
        full_cmd = [*cmd, str(ctx)]
        print(f"[bake] {base_image} -> {tag}")
        proc = subprocess.run(full_cmd, check=False)
        return proc.returncode == 0, full_cmd


def image_exists(tag: str) -> bool:
    proc = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", type=Path, default=KIT_DIR.parent / "tb21-tasks",
                        help="Directory containing flat TB2.1 task directories")
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT,
                        help="Optional split JSON listing train and heldout task IDs")
    parser.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs")
    parser.add_argument("--prefix", default="ahe-nexau", help="Image tag prefix (target: <prefix>/<task_id>:latest)")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE,
                        help="Path to install_nexau_evo.sh.j2")
    parser.add_argument("--force", action="store_true", help="Rebuild even if target image already exists locally")
    parser.add_argument("--dry-run", action="store_true", help="Print build plan without invoking Docker")
    args = parser.parse_args(argv)

    tasks_dir = args.tasks_dir.expanduser().resolve()
    template = args.template.expanduser().resolve()
    if not template.is_file():
        print(f"error: install template not found: {template}", file=sys.stderr)
        return 2
    if not tasks_dir.is_dir():
        print(f"error: tasks directory not found: {tasks_dir}", file=sys.stderr)
        return 2

    task_ids = resolve_task_ids(tasks_dir, args.task_ids, args.split_file)
    planned = skipped = built = failed = 0
    for tid in task_ids:
        tdir = tasks_dir / tid
        if not tdir.is_dir():
            print(f"[skip] {tid}: directory missing under {tasks_dir}")
            skipped += 1
            continue
        base = read_base_image(tdir)
        if not base:
            print(f"[skip] {tid}: no [environment].docker_image in task.toml")
            skipped += 1
            continue
        tag = target_image_tag(args.prefix, tid)
        if not args.dry_run and not args.force and image_exists(tag):
            print(f"[skip] {tid}: {tag} already exists")
            skipped += 1
            continue
        ok, _ = build_image(base, tag, template, dry_run=args.dry_run)
        if args.dry_run:
            planned += 1
        elif ok:
            built += 1
        else:
            print(f"[fail] {tid}: failed to build {tag}", file=sys.stderr)
            failed += 1

    print(f"[bake-summary] planned={planned} built={built} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
