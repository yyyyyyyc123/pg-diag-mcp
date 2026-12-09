"""Export a static, self-contained demo page: the console's page with a few recorded trajectories
embedded, so it can be opened from disk or hosted anywhere without a backend.

    python -m pg_diag_mcp.web.export_demo -o demo.html                      # one passing run per scenario
    python -m pg_diag_mcp.web.export_demo -o demo.html --scenario blind_007 --model deepseek-flash-think

The tool outputs are embedded exactly as recorded. Nothing from a live database is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pg_diag_mcp.web.trajectory import TrajectoryIndex

STATIC = Path(__file__).parent / "static" / "index.html"
MARK = '<script type="application/json" id="demo">null</script>'


def pick(index: TrajectoryIndex, scenarios: list[str], model: str | None, limit: int) -> list:
    items = [t for t in index.list() if t.source != "web" and t.status == "pass"]
    if model:
        items = [t for t in items if t.model == model]
    if scenarios:
        items = [t for t in items if any(s in (t.scenario or "") for s in scenarios)]
    chosen, seen = [], set()
    # The shortest passing run per scenario: the clearest story to watch.
    for t in sorted(items, key=lambda t: (t.scenario or "", t.tool_calls or 0)):
        if t.scenario in seen:
            continue
        seen.add(t.scenario)
        chosen.append(t)
    if scenarios:  # keep the order given on the command line: the first one opens by default
        chosen.sort(key=lambda t: next(i for i, s in enumerate(scenarios) if s in (t.scenario or "")))
    return chosen[:limit]


def build(index: TrajectoryIndex, chosen: list) -> str:
    payload = {"items": [t.public() for t in chosen],
               "events": {t.id: index.events(t.id) for t in chosen}}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    data = data.replace("</", "<\\/")  # never close the script element early
    page = STATIC.read_text(encoding="utf-8")
    if MARK not in page:
        raise SystemExit("demo marker not found in static/index.html")
    return page.replace(MARK, f'<script type="application/json" id="demo">{data}</script>')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pg_diag_mcp.web.export_demo")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--results-dir", action="append", default=None)
    ap.add_argument("--scenario", action="append", default=[], help="substring; repeatable")
    ap.add_argument("--model", default="deepseek-flash-think")
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args(argv)
    index = TrajectoryIndex([Path(p) for p in (args.results_dir or ["results"])], None)
    chosen = pick(index, args.scenario, args.model or None, args.limit)
    if not chosen:
        raise SystemExit("no passing trajectory matched")
    html = build(index, chosen)
    Path(args.output).write_text(html, encoding="utf-8")
    print(f"wrote {args.output} ({len(html) // 1024} KiB): " + ", ".join(t.scenario or t.id for t in chosen))


if __name__ == "__main__":
    main()
