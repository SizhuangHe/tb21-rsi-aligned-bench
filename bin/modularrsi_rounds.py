#!/usr/bin/env python3
"""ModularRSI per-round libraries for the held-out curve (decision D2, 2026-12-12). Pure stdlib.

The kit runs the 5 ModularRSI slots (agent_loop, context_mgmt, observation, tools, verification) as separate
lineages (one ARCHIVE_ROOT per slot). Round r = the 5 slots' current libraries after each slot's r-th reflection,
merged into one library; round 0 = the shared seed (gen_0); 'final' = every slot's last library, added when a slot
did more than `n_rounds` reflections. A round whose merged library is byte-identical to the previous round reuses
that round's held-out result.

Upstream facts used here (paths under src/harbor/agents/terminus_2_modular/):
- progress.json is a list of roll records; a record with a non-null 'reflection' is the anchor of one reflection
  window, in completion order. After it, the solver's current gen = reflection.promoted_gen when not null
  (self_evo/online_evo.py:2947-2960, 3207-3249). Gen dirs never change after promotion (self_evo/staging.py:48-59).
- A window where every pending trial passed returns triggered=False with no editor run; upstream logs it as
  "skipping reflection" (self_evo/online_evo.py:2119-2127).
- archive.json statuses (what the composer may pick, composer/llm_dynamic.py:66-87) change in place at promotion
  and after every reflection (online_evo.py:869-888, 2966-3033); no upstream file keeps the history, so the
  `watch` sidecar copies archive.json for every new reflection record.
- An editor in slot X may write only modules/X/ (plus modules/tool_helper/ for tools), never baseline.py or
  active_bundle.json (modules/tools/editor_file_tools.py:241-273).
- The composer reads <modules_root>/../../archive.json (composer/llm_dynamic.py:66-87), so a merged library is laid
  out as <lib>/gen_0/modules + <lib>/archive.json.

Usage (sidecar, started and stopped by bin/runner.py run_modularrsi by PID):
  python3 modularrsi_rounds.py watch --archive <ARCHIVE_ROOT> --out <snap dir> [--poll 30]
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

SLOTS = ("agent_loop", "context_mgmt", "observation", "tools", "verification")
TYPE_OWNER = {**{s: s for s in SLOTS}, "tool_helper": "tools"}
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".*")


def read_json(fp: Path) -> Any:
    """JSON content of fp, or None when missing or mid-write."""
    try:
        return json.loads(fp.read_text())
    except (OSError, ValueError):
        return None


def gen_name(p: Any) -> str | None:
    m = re.search(r"\bgen_(\d+)\b", str(p or ""))
    return f"gen_{m.group(1)}" if m else None


# ---------------------------------------------------------------------------
# Sidecar: copy archive.json (+ logs) for every new reflection record
# ---------------------------------------------------------------------------

def _mtime_ns(fp: Path) -> int | None:
    try:
        return fp.stat().st_mtime_ns
    except OSError:
        return None


def snapshot_new_reflections(arch_root: Path, snap_dir: Path) -> int:
    """Copy archive.json, evolution_log.jsonl, editor_memory.jsonl into <snap_dir>/reflections/r<NNN>/ for each
    reflection record of progress.json that has no snapshot yet. NNN = 1-based index over ALL reflection records
    (triggered or not). `exact` is True only when the copy was taken while that record was the newest one AND
    archive.json was not written after the last progress.json write AND neither file changed during the copy
    (reflection k+1 can write archive.json before progress.json gains its record)."""
    progress = read_json(arch_root / "progress.json")
    if not isinstance(progress, list):
        return 0
    refl = [(i, e["reflection"]) for i, e in enumerate(progress) if isinstance(e, dict) and isinstance(e.get("reflection"), dict)]
    made = 0
    for seq, (idx, ref) in enumerate(refl, 1):
        dest = snap_dir / "reflections" / f"r{seq:03d}"
        if dest.exists():
            continue
        tmp = snap_dir / "reflections" / f".r{seq:03d}.tmp{int(time.time() * 1000)}"
        tmp.mkdir(parents=True)
        p_before, a_before = _mtime_ns(arch_root / "progress.json"), _mtime_ns(arch_root / "archive.json")
        for fn in ("archive.json", "evolution_log.jsonl", "editor_memory.jsonl"):
            if (arch_root / fn).is_file():
                shutil.copy2(arch_root / fn, tmp / fn)
        p_after, a_after = _mtime_ns(arch_root / "progress.json"), _mtime_ns(arch_root / "archive.json")
        progress2 = read_json(arch_root / "progress.json")
        n_after = sum(1 for e in progress2 if isinstance(e, dict) and isinstance(e.get("reflection"), dict)) if isinstance(progress2, list) else -1
        exact = (seq == len(refl) and n_after == len(refl) and p_before == p_after and a_before == a_after
                 and (a_before is None or (p_before is not None and a_before <= p_before)))
        (tmp / "SNAPSHOT.json").write_text(json.dumps({
            "reflection_seq": seq, "anchor_idx": idx, "triggered": ref.get("triggered"),
            "promoted_gen": gen_name(ref.get("promoted_gen")), "candidate_gen_n": ref.get("candidate_gen_n"),
            "n_reflection_records": len(refl), "exact": exact, "taken_at": time.time(),
        }, indent=1))
        tmp.rename(dest)
        made += 1
    return made


def watch(arch_root: Path, snap_dir: Path, poll: float) -> int:
    stop = {"now": False}

    def _term(_sig: int, _frm: Any) -> None:
        stop["now"] = True

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    snap_dir.mkdir(parents=True, exist_ok=True)
    while not stop["now"]:
        snapshot_new_reflections(arch_root, snap_dir)
        t_end = time.time() + poll
        while time.time() < t_end and not stop["now"]:
            time.sleep(0.5)
    snapshot_new_reflections(arch_root, snap_dir)  # final pass after the slot run returned
    return 0


# ---------------------------------------------------------------------------
# Timeline of one slot
# ---------------------------------------------------------------------------

def slot_timeline(arch_root: Path, count_untriggered: bool = False) -> list[dict[str, Any]]:
    """Reflections of one slot, in order. Row r (1-based) = state after the r-th counted reflection.

    count_untriggered=False skips triggered=False records (upstream "skipping reflection", online_evo.py:2121)
    from the count; their archive changes still show up in the next counted reflection's snapshot.
    n_end = number of roll records done when the reflection returned
    (anchor + 1 + solver_groups_during_reflection, which counts roll records: online_evo.py:2913, 2939).
    """
    progress = read_json(arch_root / "progress.json")
    if not isinstance(progress, list):
        return []
    cur = "gen_0"
    promo_seq = 0  # reflection_seq of the reflection that promoted `cur` (0 = seed)
    rows: list[dict[str, Any]] = []
    seq = 0
    for i, e in enumerate(progress):
        ref = e.get("reflection") if isinstance(e, dict) else None
        if not isinstance(ref, dict):
            continue
        seq += 1
        pg = gen_name(ref.get("promoted_gen"))
        if pg:
            cur, promo_seq = pg, seq
        if not ref.get("triggered") and not count_untriggered:
            continue
        rows.append({
            "r": len(rows) + 1, "reflection_seq": seq, "anchor_idx": i, "triggered": bool(ref.get("triggered")),
            "promoted_gen": pg, "candidate_gen_n": ref.get("candidate_gen_n"), "current_gen": cur,
            "current_gen_promoted_at_seq": promo_seq,
            "n_end": i + 1 + int(ref.get("solver_groups_during_reflection") or 0),
        })
    return rows


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

class MergeConflict(RuntimeError):
    pass


def _files(d: Path) -> dict[str, Path]:
    return {p.relative_to(d).as_posix(): p for p in sorted(d.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            and not any(part.startswith(".") for part in p.relative_to(d).parts)}


def tree_sha256(d: Path) -> str:
    h = hashlib.sha256()
    for rel, p in _files(d).items():
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def scope_ok(slot: str, rel: str) -> bool:
    """Write scope of an editor locked to `slot` (modules/tools/editor_file_tools.py:241-273)."""
    parts = Path(rel).parts
    if Path(rel).name in ("baseline.py", "active_bundle.json") or len(parts) < 2:
        return False
    return parts[0] == slot or (slot == "tools" and parts[0] == "tool_helper")


def _canon_archive(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(entries, key=lambda e: (str(e.get("type")), str(e.get("name"))))


def merge_library(seed_modules: Path, seed_archive: list[dict[str, Any]], slot_states: dict[str, dict[str, Any]],
                  out_dir: Path) -> dict[str, Any]:
    """Write <out_dir>/gen_0/modules + <out_dir>/archive.json.

    slot_states[slot] = {"modules": <slot's current gen>/modules, "archive": list of entries or None}.
    Each slot's file changes vs the seed are applied onto the seed; a change outside the slot's write scope raises
    MergeConflict (two slots cannot touch the same file inside their scopes). archive.json: entries of type T come
    from the slot that owns T (tool_helper from tools) when it has an archive, else from the seed archive.
    Returns {"sha256", "modules_sha256", "changed": {slot: [...]}}.
    """
    changed: dict[str, list[str]] = {}
    f0 = _files(seed_modules)
    plan: list[tuple[str, str, Path | None]] = []
    for slot, st in slot_states.items():
        f1 = _files(Path(st["modules"]))
        ch = sorted(r for r in f1 if r not in f0 or not filecmp.cmp(f0[r], f1[r], shallow=False))
        de = sorted(r for r in f0 if r not in f1)
        bad = [r for r in ch + de if not scope_ok(slot, r)]
        if bad:
            raise MergeConflict(f"slot {slot}: change outside its write scope: {bad[:5]}")
        changed[slot] = ch + [f"-{r}" for r in de]
        plan += [(slot, r, f1[r]) for r in ch] + [(slot, r, None) for r in de]
    mods = out_dir / "gen_0" / "modules"
    if out_dir.exists():
        raise FileExistsError(out_dir)
    shutil.copytree(seed_modules, mods, ignore=_IGNORE)
    for _slot, rel, src in plan:
        if src is None:
            (mods / rel).unlink()
        else:
            (mods / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, mods / rel)
    entries: list[dict[str, Any]] = []
    seed_types = {str(e.get("type")) for e in seed_archive}
    for t in sorted(seed_types | set(TYPE_OWNER)):
        owner = TYPE_OWNER.get(t)
        src_entries = slot_states.get(owner, {}).get("archive") if owner else None
        pool = src_entries if src_entries is not None else seed_archive
        entries += [e for e in pool if str(e.get("type")) == t]
    entries = _canon_archive(entries)
    arch_txt = json.dumps(entries, ensure_ascii=False, indent=1, sort_keys=True)
    (out_dir / "archive.json").write_text(arch_txt)
    msha = tree_sha256(mods)
    return {"sha256": hashlib.sha256((msha + "\0" + arch_txt).encode()).hexdigest(), "modules_sha256": msha,
            "changed": changed}


# ---------------------------------------------------------------------------
# Rounds
# ---------------------------------------------------------------------------

def _slot_archive_at(snap_dir: Path | None, arch_root: Path, seq: int) -> tuple[list[dict[str, Any]] | None, str]:
    """Archive entries of a slot right after reflection record `seq` (0 = seed -> None, use the seed archive)."""
    if seq <= 0:
        return None, "seed"
    if snap_dir is not None:
        snap = snap_dir / "reflections" / f"r{seq:03d}"
        a = read_json(snap / "archive.json")
        meta = read_json(snap / "SNAPSHOT.json") or {}
        if isinstance(a, list):
            return a, "snapshot" if meta.get("exact") else "snapshot_late"
    a = read_json(arch_root / "archive.json")
    return (a if isinstance(a, list) else None), "final_archive_json_inexact"


def build_rounds(slot_roots: dict[str, Path], snap_roots: dict[str, Path | None], libs_root: Path, n_rounds: int,
                 seed_archive_fn: Callable[[Path], list[dict[str, Any]]], count_untriggered: bool = False,
                 archive_mode: str = "promotion", collect_errors: bool = False) -> list[dict[str, Any]]:
    """Build merged libraries for rounds 0..n_rounds (+ 'final') under <libs_root>/<label>/ and return manifests.

    archive_mode 'promotion': a slot's archive statuses are those right after the reflection that promoted its
    current gen (seed archive before the first promotion), so a reflection that promotes nothing leaves the
    library unchanged. 'reflection': statuses right after the slot's r-th reflection.
    collect_errors: a round whose merge fails (MergeConflict, OSError) gets a manifest with an 'error' field instead
    of raising, so the other rounds still run (the runner sets it).
    """
    timelines = {s: slot_timeline(root, count_untriggered) for s, root in slot_roots.items()}
    first = next(iter(slot_roots))
    seed_modules = slot_roots[first] / "gen_0" / "modules"
    seed_hashes = {s: tree_sha256(root / "gen_0" / "modules") for s, root in slot_roots.items()}
    if len(set(seed_hashes.values())) != 1:
        raise MergeConflict(f"slots started from different gen_0 trees: {seed_hashes}")
    seed_archive = seed_archive_fn(seed_modules)
    points: list[int | str] = list(range(0, n_rounds + 1))
    if any(len(tl) > n_rounds for tl in timelines.values()):
        points.append("final")
    out: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for pt in points:
        label = "final" if pt == "final" else f"r{int(pt):03d}"
        slot_states: dict[str, dict[str, Any]] = {}
        slots_info: dict[str, Any] = {}
        for s, root in slot_roots.items():
            tl = timelines[s]
            k = len(tl) if pt == "final" else min(int(pt), len(tl))
            row = tl[k - 1] if k > 0 else None
            gen = row["current_gen"] if row else "gen_0"
            if row is None:
                seq = 0
            elif archive_mode == "reflection":
                seq = row["reflection_seq"]
            else:
                seq = row["current_gen_promoted_at_seq"]
            arch, a_src = _slot_archive_at(snap_roots.get(s), root, seq)
            slot_states[s] = {"modules": root / gen / "modules", "archive": arch}
            slots_info[s] = {"reflections_done": k, "reflections_total": len(tl), "gen": gen,
                             "reflection_seq": row["reflection_seq"] if row else 0,
                             "archive_from_reflection_seq": seq, "archive_source": a_src,
                             "n_end": row["n_end"] if row else 0}
        lib = libs_root / label
        try:
            mi = merge_library(seed_modules, seed_archive, slot_states, lib)
        except (MergeConflict, OSError) as err:
            if not collect_errors:
                raise
            # One round that cannot be merged must not lose the other rounds: record it, score nothing for it.
            out.append({"round": max(len(tl) for tl in timelines.values()) if pt == "final" else int(pt), "label": label,
                        "lib_dir": str(lib), "modules_root": str(lib / "gen_0" / "modules"), "sha256": None,
                        "modules_sha256": None, "reused_from": None, "slots": slots_info, "changed_files": {},
                        "count_untriggered": count_untriggered, "archive_mode": archive_mode,
                        "error": f"merge failed: {type(err).__name__}: {err}"})
            continue
        reused = None
        if prev is not None and prev["sha256"] == mi["sha256"]:
            reused = prev["reused_from"] or prev["label"]
        # 'final' = every slot's last library; its round number = the largest reflection count of any slot
        man = {"round": max(len(tl) for tl in timelines.values()) if pt == "final" else int(pt), "label": label, "lib_dir": str(lib),
               "modules_root": str(lib / "gen_0" / "modules"), "sha256": mi["sha256"],
               "modules_sha256": mi["modules_sha256"], "reused_from": reused, "slots": slots_info,
               "changed_files": mi["changed"], "count_untriggered": count_untriggered, "archive_mode": archive_mode}
        (lib / "MANIFEST.json").write_text(json.dumps(man, indent=1))
        out.append(man)
        prev = man
    return out


# ---------------------------------------------------------------------------
# Harbor held-out command (same arguments as upstream scripts/evaluate.sh:88-106, but -p <dir> instead of -d)
# ---------------------------------------------------------------------------

EVALUATE_SH_MODEL_INFO = ('{"max_input_tokens":176000,"max_output_tokens":16000,'
                          '"input_cost_per_token":0.0,"output_cost_per_token":0.0}')


def harbor_heldout_cmd(python_bin: str, tasks_dir: Path, model: str, api_base: str, n_concurrent: int, n_attempts: int,
                       jobs_dir: Path, job_name: str, modules_root: Path, model_info: str = EVALUATE_SH_MODEL_INFO,
                       temperature: str = "0", environment: str = "docker") -> list[str]:
    """evaluate.sh always passes -d <dataset>; a local task dir needs -p (harbor cli/jobs.py:799-808, 1167-1191).
    Defaults as in evaluate.sh:23-36: max_turns 200, temperature 0, llm_dynamic composer with scope 'all',
    locked_module_type tools. temperature 'unset' = no temperature argument (the agent then sends none; Claude 5
    rejects any temperature). The API key is read from env (HARBOR_EVO_API_KEY / OPENAI_API_KEY), never argv.
    environment: a harbor environment type, or an import path module:Class (the kit's apptainer backend), the same
    rule as the kit's patch of self_evo/task_runner.py."""
    temp_ak = [] if str(temperature).lower() == "unset" else ["--ak", f"temperature={temperature}"]
    return [
        python_bin, "-m", "harbor.cli.main", "run", "--yes",
        "-p", str(tasks_dir),
        "-a", "terminus-2-modular",
        "-m", model,
        *(["--environment-import-path", environment] if ":" in environment else ["-e", environment]),
        "-n", str(n_concurrent),
        "-k", str(n_attempts),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "--ak", f"modules_root={modules_root}",
        "--ak", f"api_base={api_base}",
        "--ak", "max_turns=200",
        "--ak", f"model_info={model_info}",
        *temp_ak,
        "--ak", "locked_module_type=tools",
        "--ak", "composer_scope=all",
        "--ak", "composer_name=llm_dynamic",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--archive", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--poll", type=float, default=30.0)
    a = ap.parse_args()
    if a.cmd == "watch":
        return watch(a.archive, a.out, a.poll)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
