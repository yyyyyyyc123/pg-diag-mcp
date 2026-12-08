"""Deterministic SVG charts for a run_matrix.py output directory (M4).

Usage:
  python scripts/make_charts.py results/m3-blind [--out docs/assets]

Reads <run>/report.json (from scripts/bench_report.py) and <run>/trials.jsonl and writes three
self-contained SVG files (standard library only; the same inputs give byte-identical files):

  m3-pass-at-1.svg       pass@1 with its 95% cluster-bootstrap CI per model x profile
  m3-cost-efficiency.svg pass@1 against USD per pass and against median steps (two panels)
  m3-scenarios.svg       passes out of 3 per blind scenario and configuration

Colors: one fixed categorical slot per model (blue, orange, aqua; validated colorblind-safe in
light and dark mode as a 3-series all-pairs set), a light and a dark variant selected by
`prefers-color-scheme`. Every point carries a visible text label, and each mark has a <title>
tooltip when the SVG is opened on its own.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pg_diag_mcp.bench.matrix import final_records, read_records  # noqa: E402
from pg_diag_mcp.bench.report import outcomes_by_config  # noqa: E402

MODELS = [  # (registry name, label, css slot)
    ("deepseek-flash-nothink", "flash · no thinking", "s1"),
    ("deepseek-flash-think", "flash · thinking", "s2"),
    ("deepseek-v4-pro-think", "v4-pro · thinking", "s3"),
]
PROFILE_NAMES = {"A": "A full", "B": "B −hints", "C": "C −budget", "D": "D −coarse", "E": "E raw SQL"}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

STYLE = f"""
  svg {{ font-family: {FONT}; }}
  .bg {{ fill: #ffffff; }}
  .t1 {{ fill: #191919; }} .t2 {{ fill: #666666; }}
  .grid {{ stroke: #e6e6e6; stroke-width: 1; }} .axis {{ stroke: #b3b3b3; stroke-width: 1; }}
  .ring {{ stroke: #ffffff; }}
  .s1 {{ fill: #257de0; stroke: #257de0; }} .s2 {{ fill: #f47230; stroke: #f47230; }}
  .s3 {{ fill: #00b894; stroke: #00b894; }}
  .d1 {{ fill: #257de0; }} .d2 {{ fill: #f47230; }} .d3 {{ fill: #00b894; }}
  .h0 {{ fill: #f2f2f2; }} .h1 {{ fill: #b6d5f8; }} .h2 {{ fill: #519ced; }} .h3 {{ fill: #1757ac; }}
  .hi {{ fill: #191919; }} .ho {{ fill: #ffffff; }}
  .note {{ stroke: #8c8c8c; stroke-width: 1; fill: none; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #191919; }}
    .t1 {{ fill: #efefef; }} .t2 {{ fill: #9c9c9c; }}
    .grid {{ stroke: #2e2e2e; }} .axis {{ stroke: #5c5c5c; }}
    .ring {{ stroke: #191919; }}
    .s1 {{ fill: #338ced; stroke: #338ced; }} .s2 {{ fill: #e76624; stroke: #e76624; }}
    .s3 {{ fill: #00a888; stroke: #00a888; }}
    .d1 {{ fill: #338ced; }} .d2 {{ fill: #e76624; }} .d3 {{ fill: #00a888; }}
    .h0 {{ fill: #262626; }} .h1 {{ fill: #0f4a96; }} .h2 {{ fill: #2370cd; }} .h3 {{ fill: #84b9f3; }}
    .hi {{ fill: #efefef; }} .ho {{ fill: #191919; }}
    .note {{ stroke: #7a7a7a; }}
  }}
"""


def _f(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _text(x: float, y: float, s: str, cls: str = "t1", size: int = 12, anchor: str = "start",
          weight: str = "normal") -> str:
    return (f'<text x="{_f(x)}" y="{_f(y)}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def _svg(w: int, h: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="t d">',
        f"<title id=\"t\">{escape(title)}</title>", f"<desc id=\"d\">{escape(desc)}</desc>",
        f"<style>{STYLE}</style>", f'<rect class="bg" width="{w}" height="{h}" rx="8"/>',
        *body, "</svg>", "",
    ])


def _dot(slot: str) -> str:
    """Fill-only class of a series slot (s1 -> d1); the `ring` class adds the surface stroke."""
    return "d" + slot[1:]


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _configs(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["config"]: c for c in report["configs"]}


def _marker(slot: str, x: float, y: float, r: float = 6) -> str:
    """Series marker: color plus a shape per model (circle, square, diamond), so identity never
    rests on color alone. The `ring` class draws a 2px surface-colored outline."""
    cls = f"{_dot(slot)} ring"
    if slot == "s2":
        s = r * 0.9
        return (f'<rect class="{cls}" x="{_f(x - s)}" y="{_f(y - s)}" width="{_f(2 * s)}" '
                f'height="{_f(2 * s)}" rx="1.5" stroke-width="2"/>')
    if slot == "s3":
        d = r * 1.25
        return (f'<path class="{cls}" d="M{_f(x)} {_f(y - d)}L{_f(x + d)} {_f(y)}L{_f(x)} {_f(y + d)}'
                f'L{_f(x - d)} {_f(y)}Z" stroke-width="2"/>')
    return f'<circle class="{cls}" cx="{_f(x)}" cy="{_f(y)}" r="{_f(r)}" stroke-width="2"/>'


def _legend(x: float, y: float) -> list[str]:
    out = []
    for _name, label, slot in MODELS:
        out += [_marker(slot, x + 6, y - 4, 5), _text(x + 16, y, label, "t1", 12)]
        x += 36 + 6.6 * len(label)
    return out


def _place_labels(points: list[tuple[float, float, str]], bounds: tuple[float, float, float, float],
                  ) -> list[tuple[float, float, str]]:
    """Greedy, deterministic placement of one short label per point: the first candidate offset
    whose box overlaps no marker and no label placed before (points in the given order)."""
    cands = [(9, 4, "start"), (-9, 4, "end"), (0, -11, "middle"), (0, 19, "middle"),
             (9, -8, "start"), (-9, -8, "end"), (9, 15, "start"), (-9, 15, "end")]
    boxes: list[tuple[float, float, float, float]] = [(x - 8, y - 8, x + 8, y + 8) for x, y, _ in points]
    x0b, y0b, x1b, y1b = bounds
    out = []
    for x, y, s in points:
        w, hgt = 7.5 * len(s), 11
        chosen = None
        for dx, dy, anchor in cands:
            lx = x + dx - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
            box = (lx, y + dy - hgt + 2, lx + w, y + dy + 2)
            if box[0] < x0b or box[2] > x1b or box[1] < y0b or box[3] > y1b:
                continue
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes):
                chosen = (x + dx, y + dy, anchor)
                boxes.append(box)
                break
        if chosen is None:  # every spot is taken: fall back to the right
            chosen = (x + 9, y + 4, "start")
        out.append(chosen)
    return out


# ------------------------------------------------------------------ chart 1: pass@1 + CI


def chart_pass_at_1(report: dict[str, Any]) -> str:
    cfg = _configs(report)
    w, h = 820, 440
    left, right, top, bottom = 64, 56, 100, 340
    groups = [(m, label, slot, [p for p in "ABCDE" if f"{m}:{p}" in cfg]) for m, label, slot in MODELS]
    n_slots = sum(len(ps) for *_, ps in groups) + (len(groups) - 1)
    step = (w - left - right) / n_slots

    def y_of(v: float) -> float:
        return bottom - v * (bottom - top)

    body = [_text(left - 44, 30, "pass@1 per model and tool profile, with 95% cluster-bootstrap CI",
                  "t1", 15, weight="600"),
            _text(left - 44, 50, "10 blind scenarios × 3 runs per point · DeepSeek first-party API",
                  "t2", 12)]
    body += _legend(left - 44, 78)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        y = y_of(v)
        body += [f'<line class="{"axis" if v == 0 else "grid"}" x1="{left}" x2="{w - right}" '
                 f'y1="{_f(y)}" y2="{_f(y)}"/>', _text(left - 8, y + 4, f"{int(v * 100)}%", "t2", 11, "end")]
    i = 0
    for gi, (m, label, slot, ps) in enumerate(groups):
        if gi:
            i += 1
        gx0 = left + i * step
        for p in ps:
            c = cfg[f"{m}:{p}"]
            ci = c["pass_at_1"]
            x = left + (i + 0.5) * step
            y, ylo, yhi = y_of(ci["estimate"]), y_of(ci["low"]), y_of(ci["high"])
            tip = (f"{label} · profile {PROFILE_NAMES[p]}: pass@1 {_pct(ci['estimate'])} "
                   f"[{_pct(ci['low'])}, {_pct(ci['high'])}], n={c['n']}")
            body += [
                f"<g><title>{escape(tip)}</title>",
                f'<rect x="{_f(x - step / 2)}" y="{top}" width="{_f(step)}" height="{bottom - top}" fill="transparent"/>',
                f'<line class="{slot}" x1="{_f(x)}" x2="{_f(x)}" y1="{_f(ylo)}" y2="{_f(yhi)}" stroke-width="2" stroke-linecap="round"/>',
                f'<line class="{slot}" x1="{_f(x - 6)}" x2="{_f(x + 6)}" y1="{_f(ylo)}" y2="{_f(ylo)}" stroke-width="2" stroke-linecap="round"/>',
                f'<line class="{slot}" x1="{_f(x - 6)}" x2="{_f(x + 6)}" y1="{_f(yhi)}" y2="{_f(yhi)}" stroke-width="2" stroke-linecap="round"/>',
                _marker(slot, x, y),
                _text(x + 10, y + 4, _pct(ci["estimate"]).replace(".0%", "%"), "t1", 11),
                "</g>",
                _text(x, bottom + 18, p, "t1", 12, "middle", "600"),
                _text(x, bottom + 33, PROFILE_NAMES[p].split(" ", 1)[1], "t2", 10, "middle"),
            ]
            i += 1
        gx1 = left + i * step
        body += [f'<line class="axis" x1="{_f(gx0 + 6)}" x2="{_f(gx1 - 6)}" y1="{bottom + 44}" y2="{bottom + 44}"/>',
                 _text((gx0 + gx1) / 2, bottom + 62, label, "t1", 12, "middle", "600")]
    body += [_text(left - 44, h - 22, "Profiles: A full 7-tool set · B without error hints · C without output "
                   "budget · D 13 fine-grained tools · E a single execute_sql tool.", "t2", 10),
             _text(left - 44, h - 8, "Whiskers: two-stage cluster bootstrap over scenarios and runs "
                   "(10,000 resamples, seed 20261207).", "t2", 10)]
    return _svg(w, h, "M3 blind run: pass@1 with 95% CI",
                "Dot-and-whisker chart of pass@1 for 12 model and profile configurations.", body)


# ------------------------------------------------------------------ chart 2: cost efficiency


def chart_cost(report: dict[str, Any]) -> str:
    cfg = _configs(report)
    w, h = 880, 470
    top, bottom = 112, 384
    panels = [  # (x0, x1, key, title, log, lo, hi, ticks, fmt)
        (70, 430, "usd_per_pass", "USD per passing trial (log scale, standard price)", True,
         0.006, 0.25, [0.01, 0.02, 0.05, 0.1, 0.2], lambda v: f"${v:g}"),
        (510, 860, "median_steps", "Median agent steps (limit 25)", False,
         4, 26, [5, 10, 15, 20, 25], lambda v: f"{v:g}"),
    ]

    def y_of(v: float) -> float:
        return bottom - (v - 0.4) / 0.6 * (bottom - top)

    body = [_text(20, 30, "Cost and effort against pass@1", "t1", 15, weight="600"),
            _text(20, 50, "Each point is one model × profile (30 trials); up and to the left is better",
                  "t2", 12)]
    body += _legend(20, 76)
    for x0, x1, key, title, log, lo, hi, ticks, fmt in panels:
        def x_of(v: float, x0: float = x0, x1: float = x1, log: bool = log, lo: float = lo,
                 hi: float = hi) -> float:
            if log:
                return x0 + (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (x1 - x0)
            return x0 + (v - lo) / (hi - lo) * (x1 - x0)

        body.append(_text(x0, top - 12, title, "t1", 12, weight="600"))
        for v in (0.4, 0.6, 0.8, 1.0):
            y = y_of(v)
            body += [f'<line class="grid" x1="{x0}" x2="{x1}" y1="{_f(y)}" y2="{_f(y)}"/>',
                     _text(x0 - 6, y + 4, f"{int(v * 100)}%", "t2", 11, "end")]
        body.append(f'<line class="axis" x1="{x0}" x2="{x1}" y1="{bottom}" y2="{bottom}"/>')
        for t in ticks:
            x = x_of(t)
            body += [f'<line class="grid" x1="{_f(x)}" x2="{_f(x)}" y1="{top}" y2="{bottom}"/>',
                     _text(x, bottom + 16, fmt(t), "t2", 11, "middle")]
        pts = []
        for m, label, slot in MODELS:
            for p in "ABCDE":
                c = cfg.get(f"{m}:{p}")
                if c is None or c.get(key) is None:
                    continue
                pts.append((x_of(float(c[key])), y_of(c["pass_at_1"]["estimate"]), m, label, slot, p, c))
        spots = _place_labels([(x, y, p) for x, y, _, _, _, p, _ in pts], (x0 - 30, top, x1 + 10, bottom))
        for (x, y, _m, label, slot, p, c), (lx, ly, anchor) in zip(pts, spots, strict=True):
            tip = (f"{label} · {PROFILE_NAMES[p]}: pass@1 {_pct(c['pass_at_1']['estimate'])}, "
                   f"${c['usd_per_pass']:.4f} per pass, median {c['median_steps']:g} steps, "
                   f"unsubmitted {_pct(c['unsubmitted_rate'])}")
            body += [f"<g><title>{escape(tip)}</title>",
                     f'<circle cx="{_f(x)}" cy="{_f(y)}" r="12" fill="transparent"/>',
                     _marker(slot, x, y), _text(lx, ly, p, "t1", 11, anchor, "600"), "</g>"]
    # annotations (the two pre-registered H2b endpoints and the v4-pro A/E pair)
    fa, pe, pa = (cfg["deepseek-flash-think:A"], cfg["deepseek-v4-pro-think:E"],
                  cfg["deepseek-v4-pro-think:A"])
    ratio = pe["usd_per_pass"] / fa["usd_per_pass"]
    body += [
        _text(20, h - 42, f"flash · thinking A matches v4-pro · thinking E at {_pct(fa['pass_at_1']['estimate'])} "
              f"pass@1 for 1/{ratio:.1f} of the cost per pass (${fa['usd_per_pass']:.3f} vs "
              f"${pe['usd_per_pass']:.3f}) and {fa['median_steps']:g} vs {pe['median_steps']:g} median steps.",
              "t1", 11),
        _text(20, h - 24, f"v4-pro A vs E: unsubmitted {_pct(pa['unsubmitted_rate'])} vs "
              f"{_pct(pe['unsubmitted_rate'])}, {100 * (1 - pa['usd'] / pe['usd']):.0f}% lower total cost, "
              f"pass@1 {_pct(pa['pass_at_1']['estimate'])} vs {_pct(pe['pass_at_1']['estimate'])} "
              "(difference not significant).", "t1", 11),
        _text(20, h - 8, "Letters are tool profiles (A full · B −hints · C −budget · D −coarse · E raw SQL); "
              "marker shape and color give the model. "
              "CIs are ±20–30 points (10 scenarios).", "t2", 10),
    ]
    return _svg(w, h, "M3 blind run: cost efficiency",
                "Two scatter panels of pass@1 against USD per pass and against median steps.", body)


# ------------------------------------------------------------------ chart 3: scenario heatmap


def chart_scenarios(outcomes: dict[str, dict[str, list[float]]], titles: dict[str, str]) -> str:
    cols = [(m, label, slot, p) for m, label, slot in MODELS for p in "ABCDE" if f"{m}:{p}" in outcomes]
    sids = sorted({s for o in outcomes.values() for s in o})
    cell_w, cell_h, left, top = 44, 26, 330, 128
    w = left + cell_w * len(cols) + 20
    h = top + cell_h * len(sids) + 46
    body = [_text(20, 30, "Passes out of 3 runs per blind scenario", "t1", 15, weight="600"),
            _text(20, 50, "Stronger blue = more passes · each column is one model × profile", "t2", 12)]
    x = left
    for m, label, slot in MODELS:
        n = sum(1 for c in cols if c[0] == m)
        if n:
            body += [f'<rect class="{slot}" x="{x + 2}" y="{top - 40}" width="{n * cell_w - 4}" height="3" rx="1.5"/>',
                     _text(x + n * cell_w / 2, top - 46, label, "t1", 11, "middle", "600")]
        x += n * cell_w
    for j, (_, _, _, p) in enumerate(cols):
        body.append(_text(left + j * cell_w + cell_w / 2, top - 12, p, "t1", 12, "middle", "600"))
    for i, sid in enumerate(sids):
        y = top + i * cell_h
        short = sid.split("_", 2)
        body.append(_text(left - 10, y + cell_h / 2 + 4, f"{short[0]}_{short[1]} · {titles.get(sid, '')}",
                          "t1", 11, "end"))
        for j, (m, label, _, p) in enumerate(cols):
            runs = outcomes[f"{m}:{p}"].get(sid, [])
            k = int(sum(runs))
            x = left + j * cell_w
            tip = f"{sid} · {label} · profile {p}: {k}/{len(runs)} passed"
            body += [f"<g><title>{escape(tip)}</title>",
                     f'<rect class="h{k}" x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3"/>',
                     _text(x + cell_w / 2, y + cell_h / 2 + 4, f"{k}/{len(runs)}",
                           "ho" if k >= 2 else "hi", 11, "middle"), "</g>"]
    body.append(_text(20, h - 14, "blind_005: only the raw-SQL profile E reveals the new provider value; "
                      "blind_009: no configuration submitted the accepted config fix.", "t2", 10))
    return _svg(w, h, "M3 blind run: passes per scenario",
                "Heatmap of passes out of three runs, scenarios by configurations.", body)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="docs/assets")
    args = ap.parse_args(argv)
    run, out = Path(args.run_dir), Path(args.out)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    final = list(final_records(read_records(run / "trials.jsonl")).values())
    outcomes = outcomes_by_config(final)
    titles = {sid: sid.split("_", 2)[2].replace("_", " ") for o in outcomes.values() for sid in o}
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "m3-pass-at-1.svg": chart_pass_at_1(report),
        "m3-cost-efficiency.svg": chart_cost(report),
        "m3-scenarios.svg": chart_scenarios(outcomes, titles),
    }
    for name, svg in files.items():
        (out / name).write_text(svg, encoding="utf-8")
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
