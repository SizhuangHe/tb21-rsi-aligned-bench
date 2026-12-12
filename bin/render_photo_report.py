#!/usr/bin/env python3
"""Render phone-camera-friendly reports (SCORECARD.txt + PHOTO_SUMMARY.html + RSIB1 QR cards).

Zero external dependencies: pure Python stdlib + qr_pure.py.
Designed specifically for collaborators who can only send phone photos of their screen.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
import zlib
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import qr_pure  # noqa: E402

QR_PREFIX = "RSIB1"
MAX_CHUNK_B64 = 520  # Fits comfortably in QR version <= 18 for crisp phone camera photos


def pack_qr_chunks(payload: dict[str, Any]) -> list[str]:
    """Compress payload JSON into self-checking RSIB1 QR chunks (preserving None/null for unmeasured metrics)."""
    compact = {"v": 1, "runs": []}
    for run in payload.get("runs", []):
        c_rounds = []
        for r in run.get("rounds", []):
            c_rounds.append([
                r.get("round", 0),
                r.get("loc_total"),
                r.get("active_bundle_loc") if r.get("active_bundle_loc") is not None else r.get("loc_total"),
                r.get("added", 0),
                r.get("removed", 0),
                r.get("edited", 0),
                r.get("tools"),
                r.get("skills"),
                r.get("hooks_or_mw"),
                r.get("prompt_chars"),
                r.get("non_code_loc"),
                r.get("test_loc"),
                r.get("unimported_py_loc"),
                r.get("branch_count"),
                r.get("tokens"),
                r.get("cost_usd"),
                r.get("score_train"),
                r.get("score_val"),
                r.get("score_test"),
                r.get("cum_search_trials"),
                r.get("cum_search_tokens"),
                r.get("cum_search_cost_usd"),
            ])
        compact["runs"].append({
            "fw": run.get("framework"),
            "name": run.get("run_name"),
            "sum": run.get("summary", {}),
            "cols": ["r", "loc", "act", "add", "rem", "edt", "tool", "skil", "hook", "prmp", "nc", "tst", "unimp", "br", "tok", "usd", "tr", "va", "te", "ctr", "ctok", "cusd"],
            "rows": c_rounds,
        })
    raw = json.dumps(compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    comp = zlib.compress(raw, level=9)
    crc = f"{zlib.crc32(comp) & 0xFFFFFFFF:08x}"
    b64 = base64.urlsafe_b64encode(comp).decode("ascii")
    parts = [b64[i:i + MAX_CHUNK_B64] for i in range(0, len(b64), MAX_CHUNK_B64)] or [""]
    total = len(parts)
    return [f"{QR_PREFIX}|{crc}|{i}/{total}|{part}" for i, part in enumerate(parts, 1)]


def fmt_score(r: dict[str, Any]) -> str:
    for tag, k in (("te:", "score_test"), ("va:", "score_val"), ("tr:", "score_train")):
        v = r.get(k)
        if isinstance(v, (int, float)):
            return f"{v:.1f}" if v > 1.0 else f"{v * 100:.1f}%"
    return "-"


def _fmt_opt_int(v: Any) -> str:
    return str(int(v)) if isinstance(v, (int, float)) else "N/A"


def render_scorecard_txt(runs: list[dict[str, Any]]) -> str:
    """Compact <= 80-col terminal text built for 1-photo-per-framework phone capture."""
    blocks: list[str] = []
    blocks.append("=" * 78)
    blocks.append("  RSI HARNESS BLOAT SCORECARD  (Phone-Photo Friendly Summary)")
    blocks.append("=" * 78)

    # Top overview table (uses active_bundle_loc when it differs from library loc_total)
    blocks.append(f"{'Framework / Run':28s} {'Rnds':>4s} {'ActLOC':>11s} {'Mult':>5s} {'+Add/-Del':>11s} {'Tool':>5s} {'Skil':>5s}")
    blocks.append("-" * 78)
    for run in runs:
        s = run.get("summary", {})
        nm = f"{run.get('framework')}/{run.get('run_name')}"[:28]
        a0 = s.get("active_start", s.get("loc_start", 0))
        a1 = s.get("active_end", s.get("loc_end", 0))
        amult = s.get("active_ratio_end", s.get("loc_ratio_end", 1.0))
        loc_s = f"{a0}->{a1}"
        ad_s = f"+{s.get('total_added', 0)}/-{s.get('total_removed', 0)}"
        tl_s = f"{_fmt_opt_int(s.get('tools_start'))}->{_fmt_opt_int(s.get('tools_end'))}" if s.get("tools_end") is not None else "N/A"
        sk_s = f"{_fmt_opt_int(s.get('skills_start'))}->{_fmt_opt_int(s.get('skills_end'))}" if s.get("skills_end") is not None else "N/A"
        blocks.append(
            f"{nm:28s} {s.get('n_rounds', 0):4d} {loc_s:>11s} {amult:4.1f}x {ad_s:>11s} {tl_s:>5s} {sk_s:>5s}"
        )

    # Per-framework round-by-round compact table (sample <= 15 rows so 1 screen fits cleanly)
    for run in runs:
        s = run.get("summary", {})
        rds = run.get("rounds", [])
        blocks.append("")
        blocks.append("-" * 78)
        lib_note = f" | Lib:{s.get('loc_start', 0)}->{s.get('loc_end', 0)} ({s.get('loc_ratio_end', 1.0)}x)" if s.get("active_end") != s.get("loc_end") else ""
        sa_note = f" | StatAct:{s.get('status_active_start')}->{s.get('status_active_end')}" if s.get("status_active_end") is not None else ""
        cost_note = f" | ${s['total_cost_usd']:.2f}" if isinstance(s.get("total_cost_usd"), (int, float)) else ""
        unimp_s = _fmt_opt_int(s.get("unimported_py_loc_end"))
        br_s = f"{s.get('branch_start')}->{s.get('branch_end')}" if s.get("branch_end") is not None else "N/A"
        blocks.append(
            f"[{run.get('framework')}] {run.get('run_name')} | "
            f"Grow:{s.get('net_grow_steps', 0)}/{s.get('active_steps', 0)} | "
            f"A/D:{s.get('add_del_ratio', 0)}x | UnimpPy:{unimp_s} | "
            f"Br:{br_s}{lib_note}{sa_note}{cost_note}"
        )
        blocks.append(f"{'R':>3s} {'LOC':>6s} {'+Add':>5s} {'-Del':>5s} {'~Edt':>5s} {'Net':>6s} {'Tool':>4s} {'Skil':>4s} {'PrmpK':>6s} {'Score':>7s}  Bar")
        max_loc = max(((r.get("active_bundle_loc") or r.get("loc_total") or 1) for r in rds), default=1) or 1

        def _n(v: Any, w: int, sign: bool = False) -> str:  # None (no harness / not measured) -> N/A, never 0
            return (f"{int(v):+{w}d}" if sign else f"{int(v):{w}d}") if isinstance(v, (int, float)) else f"{'N/A':>{w}s}"
        if len(rds) <= 15:
            shown = rds
        else:
            idxs = sorted(set([0, 1, 2, len(rds) - 1] + [round(i * (len(rds) - 1) / 12) for i in range(13)]))
            shown = [rds[i] for i in idxs]
        for r in shown:
            loc = r.get("active_bundle_loc") if r.get("active_bundle_loc") is not None else r.get("loc_total")
            bar = "#" * max(1, round(12 * loc / max_loc)) if isinstance(loc, (int, float)) else ""
            pk = f"{r['prompt_chars'] / 1000.0:5.1f}k" if isinstance(r.get("prompt_chars"), (int, float)) else "   N/A"
            tl = f"{int(r['tools']):4d}" if isinstance(r.get("tools"), (int, float)) else " N/A"
            sk = f"{int(r['skills']):4d}" if isinstance(r.get("skills"), (int, float)) else " N/A"
            blocks.append(
                f"{r.get('round', 0):3d} {_n(loc, 6)} {_n(r.get('added', 0), 5)} {_n(r.get('removed', 0), 5)} "
                f"{_n(r.get('edited', 0), 5)} {_n(r.get('net_delta', 0), 6, sign=True)} {tl} "
                f"{sk} {pk} {fmt_score(r):>7s}  {bar}"
            )
    blocks.append("=" * 78)
    return "\n".join(blocks) + "\n"


def render_inline_svg_chart(runs: list[dict[str, Any]], title: str = "Active Harness Size vs Evolution Round (x Baseline LOC)", width: int = 860) -> str:
    """Pure-Python inline SVG line plot of Normalized Active Harness Size (x Baseline LOC) vs Round."""
    w = width
    h = max(290, 68 + len(runs) * 22)
    ml, mr, mt, mb = 60, 250, 32, 42
    pw, ph = w - ml - mr, h - mt - mb
    colors = [
        "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00",
        "#56B4E9", "#7F3C8D", "#11A579", "#A5AA99", "#E73F74",
    ]

    series = []
    max_x = 1
    max_y = 2.0
    for run in runs:
        rds = run.get("rounds", [])
        if not rds:
            continue
        def _val(r: dict[str, Any]) -> float | None:
            v = r.get("active_bundle_loc")
            v = v if isinstance(v, (int, float)) else r.get("loc_total")
            return float(v) if isinstance(v, (int, float)) else None
        # rows without a harness (size None) are left out of the curve, not drawn as 0, and are not the baseline
        b_loc = max(next((v for r in rds if (v := _val(r)) is not None), 0.0), 1.0)
        pts = [(r.get("round", 0), v / b_loc) for r in rds if (v := _val(r)) is not None]
        if not pts:
            continue
        max_x = max(max_x, max(p[0] for p in pts))
        max_y = max(max_y, max(p[1] for p in pts) * 1.08)
        series.append((f"{run.get('framework')}/{run.get('run_name')}"[:28], pts))

    def sx(x: float) -> float:
        return ml + (x / max_x) * pw

    def sy(y: float) -> float:
        return mt + ph - (y / max_y) * ph

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#fff;border:1px solid #ccc;margin:6px 0">',
        f'<text x="{ml}" y="20" font-family="monospace" font-size="13" font-weight="bold" fill="#111">{html.escape(title)}</text>',
    ]
    # Grid lines
    for i in range(5):
        yv = max_y * i / 4.0
        yy = sy(yv)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#e5e5e5" stroke-dasharray="4,3"/>')
        elems.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-family="monospace" font-size="11" fill="#333">{yv:.1f}x</text>')
    # Baseline 1.0x line
    y1 = sy(1.0)
    elems.append(f'<line x1="{ml}" y1="{y1:.1f}" x2="{ml+pw}" y2="{y1:.1f}" stroke="#888" stroke-dasharray="2,2"/>')
    # Axes
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#222" stroke-width="1.5"/>')
    elems.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#222" stroke-width="1.5"/>')
    for tick in sorted(set([0, max_x // 4, max_x // 2, 3 * max_x // 4, max_x])):
        xx = sx(tick)
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-family="monospace" font-size="11" fill="#333">R{tick}</text>')

    # Plot curves + legend
    for idx, (label, pts) in enumerate(series):
        col = colors[idx % len(colors)]
        pstr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pstr}"/>')
        for x, y in pts:
            elems.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{col}"/>')
        ly = mt + 16 + idx * 21
        lx = ml + pw + 14
        elems.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
        elems.append(f'<text x="{lx+24}" y="{ly}" font-family="monospace" font-size="11" fill="#111">{html.escape(label)}</text>')

    elems.append("</svg>")
    return "\n".join(elems)


def render_photo_html(runs: list[dict[str, Any]], scorecard_txt: str, chunks: list[str]) -> str:
    by_fw: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_fw.setdefault(str(r.get("framework", "other")), []).append(r)

    if len(runs) <= 10:
        charts_html = [render_inline_svg_chart(runs)]
    else:
        # Overview: one representative (highest bloat) curve per framework, plus per-framework model-sweep charts
        reps = [max(rs, key=lambda r: (r.get("summary") or {}).get("active_ratio_end", (r.get("summary") or {}).get("loc_ratio_end", 1.0))) for rs in by_fw.values()]
        charts_html = [render_inline_svg_chart(reps, title="Cross-Framework Overview (Peak Model per Framework)")]
    for fw, rs in by_fw.items():
        if len(rs) > 1:
            charts_html.append(render_inline_svg_chart(rs, title=f"{fw} — Multi-Model Bloat Comparison (x Baseline LOC)"))
    svg_chart = "\n".join(charts_html)
    qr_cards = []
    for i, ch in enumerate(chunks, 1):
        qr_svg = qr_pure.QRCode(ch).to_svg(scale=5, quiet=4)
        qr_cards.append(
            f'<div class="qr-card">'
            f'<div class="qr-head">PHOTO {i} OF {len(chunks)} &nbsp;·&nbsp; Scan / Photograph Squarely</div>'
            f'<div class="qr-box">{qr_svg}</div>'
            f'<div class="qr-meta">{html.escape(ch[:32])}... ({len(ch)} chars)</div>'
            f'</div>'
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RSI Harness Bloat — Photo Summary</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "SF Mono", Menlo, monospace; background:#fff; color:#111; margin:24px; }}
  h1 {{ font-size:20px; margin:0 0 8px 0; }}
  .hint {{ background:#f5f5f5; border-left:4px solid #111; padding:10px 14px; margin:12px 0 18px 0; font-size:13px; }}
  pre.card {{ background:#fafafa; border:1px solid #bbb; padding:14px; font-size:13px; line-height:1.35; overflow-x:auto; }}
  .qr-grid {{ display:flex; flex-wrap:wrap; gap:24px; margin-top:20px; }}
  .qr-card {{ border:2px solid #111; padding:16px; background:#fff; page-break-inside:avoid; text-align:center; }}
  .qr-head {{ font-weight:bold; font-size:16px; margin-bottom:10px; }}
  .qr-meta {{ font-size:11px; color:#555; margin-top:8px; }}
</style>
</head>
<body>
  <h1>RSI Harness Bloat Experiment — Photo Transfer Summary</h1>
  <div class="hint">
    <b>How to send results back by phone:</b>
    1) Take 1 clear photo of the chart &amp; scorecard below;
    2) Scroll down and photograph each <b>PHOTO N OF M</b> QR card cleanly (1 photo per card).
    Sizhuang runs <code>python3 bin/decode_qr.py photo*.jpg</code> to recover the exact lossless JSON/CSV.
  </div>
  <div>{svg_chart}</div>
  <pre class="card">{html.escape(scorecard_txt)}</pre>
  <h2>Lossless Data Transfer QR Cards ({len(chunks)} total)</h2>
  <div class="qr-grid">
    {"".join(qr_cards)}
  </div>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Render phone-photo-friendly report and QR cards from rounds.json files.")
    ap.add_argument("inputs", nargs="+", help="One or more rounds.json files")
    ap.add_argument("--out-dir", required=True, help="Directory to write SCORECARD.txt, PHOTO_SUMMARY.html, qr_chunks.txt")
    ap.add_argument("--print-qr", action="store_true", help="Also print terminal QR cards")
    args = ap.parse_args()

    runs = [json.loads(Path(p).read_text()) for p in args.inputs]
    payload = {"runs": runs}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorecard = render_scorecard_txt(runs)
    chunks = pack_qr_chunks(payload)
    photo_html = render_photo_html(runs, scorecard, chunks)

    (out_dir / "SCORECARD.txt").write_text(scorecard)
    (out_dir / "PHOTO_SUMMARY.html").write_text(photo_html)
    (out_dir / "qr_chunks.txt").write_text("\n".join(chunks) + "\n")
    (out_dir / "combined_rounds.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    print(scorecard)
    print(f"[report] Saved: {out_dir / 'SCORECARD.txt'}")
    print(f"[report] Open in browser for photos: {out_dir / 'PHOTO_SUMMARY.html'} ({len(chunks)} QR cards)")

    if args.print_qr:
        for i, ch in enumerate(chunks, 1):
            print(f"\n=== PHOTO {i} OF {len(chunks)} ===")
            print(qr_pure.QRCode(ch).to_terminal(quiet=2, ansi=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
