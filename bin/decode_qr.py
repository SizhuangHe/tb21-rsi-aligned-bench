#!/usr/bin/env python3
"""Decode RSIB1 QR chunks (from phone photos on macOS via Vision, or from text files) back into JSON + CSV."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

CHUNK_RE = re.compile(r"RSIB1\|([0-9a-f]{8})\|(\d+)/(\d+)\|([A-Za-z0-9+/=_-]+)")

_SWIFT_DECODER = r"""
import Vision
import Foundation

for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path)
    let req = VNDetectBarcodesRequest()
    req.symbologies = [.qr]
    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform([req])
        for obs in req.results ?? [] {
            if let s = obs.payloadStringValue {
                print(s)
            }
        }
    } catch {
        fputs("Vision error on \(path): \(error)\n", stderr)
    }
}
"""


def decode_images_vision(images: list[Path]) -> list[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as f:
        f.write(_SWIFT_DECODER)
        swift_file = Path(f.name)
    try:
        cmd = ["swift", str(swift_file), *[str(p) for p in images]]
        out = subprocess.check_output(cmd, text=True)
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    finally:
        swift_file.unlink(missing_ok=True)


def reassemble_chunks(raw_strings: list[str]) -> dict[str, Any]:
    groups: dict[str, tuple[int, dict[int, str]]] = {}
    for s in raw_strings:
        for m in CHUNK_RE.finditer(s):
            crc, idx_s, tot_s, b64 = m.groups()
            idx, tot = int(idx_s), int(tot_s)
            if crc not in groups:
                groups[crc] = (tot, {})
            groups[crc][1][idx] = b64
    if not groups:
        raise ValueError("No RSIB1 QR chunks found in input.")
    if len(groups) > 1:
        raise ValueError(f"Multiple distinct CRC payloads mixed: {list(groups.keys())}")
    crc, (tot, parts) = next(iter(groups.items()))
    missing = [i for i in range(1, tot + 1) if i not in parts]
    if missing:
        raise ValueError(f"Missing QR photo chunks: {missing} of {tot}")
    b64_full = "".join(parts[i] for i in range(1, tot + 1))
    comp = base64.urlsafe_b64decode(b64_full.encode("ascii"))
    actual_crc = f"{zlib.crc32(comp) & 0xFFFFFFFF:08x}"
    if actual_crc != crc:
        raise ValueError(f"CRC mismatch: expected {crc}, got {actual_crc}")
    return json.loads(zlib.decompress(comp).decode("utf-8"))


COL_NAME_MAP = {
    "r": "round",
    "loc": "loc_total",
    "act": "active_bundle_loc",
    "add": "added",
    "rem": "removed",
    "edt": "edited",
    "tool": "tools",
    "skil": "skills",
    "hook": "hooks_or_mw",
    "prmp": "prompt_chars",
    "nc": "non_code_loc",
    "tst": "test_loc",
    "unimp": "unimported_py_loc",
    "br": "branch_count",
    "tok": "tokens",
    "usd": "cost_usd",
    "tr": "score_train",
    "va": "score_val",
    "te": "score_test",
    "ctr": "cum_search_trials",
    "ctok": "cum_search_tokens",
    "cusd": "cum_search_cost_usd",
}
DEFAULT_COLS = list(COL_NAME_MAP.keys())


def write_decoded(data: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decoded.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    csv_path = out_dir / "decoded_rounds.csv"
    runs = data.get("runs", [])
    raw_cols = (runs[0].get("cols") if runs and isinstance(runs[0].get("cols"), list) else DEFAULT_COLS)
    header = ["framework", "run_name", *[COL_NAME_MAP.get(c, str(c)) for c in raw_cols]]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for run in runs:
            fw, nm = run.get("fw"), run.get("name")
            run_cols = run.get("cols") if isinstance(run.get("cols"), list) else raw_cols
            for row in run.get("rows", []):
                if run_cols == raw_cols:
                    vals = list(row)
                else:
                    row_map = dict(zip(run_cols, row))
                    vals = [row_map.get(c) for c in raw_cols]
                if len(vals) < len(raw_cols):
                    vals.extend([None] * (len(raw_cols) - len(vals)))
                w.writerow([fw, nm, *vals[:len(raw_cols)]])
    print(f"[decode] OK -> {out_dir / 'decoded.json'} and {csv_path} ({len(runs)} runs, {len(header)} cols)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode RSIB1 phone photos or chunk text files.")
    ap.add_argument("inputs", nargs="+", help="Photo images (.jpg/.png/.heic) or .txt files containing RSIB1 lines")
    ap.add_argument("--out-dir", default="decoded_out", help="Output directory")
    args = ap.parse_args()

    paths = [Path(p) for p in args.inputs]
    raw_strings: list[str] = []
    imgs = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".webp"}]
    txts = [p for p in paths if p not in imgs]
    for t in txts:
        raw_strings.extend(t.read_text(errors="ignore").splitlines())
    if imgs:
        raw_strings.extend(decode_images_vision(imgs))

    data = reassemble_chunks(raw_strings)
    write_decoded(data, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
