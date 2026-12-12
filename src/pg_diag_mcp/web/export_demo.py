"""Export a static, self-contained demo page: the console's page with a few recorded trajectories
embedded, so it can be opened from disk or hosted anywhere without a backend.

    python -m pg_diag_mcp.web.export_demo -o demo.html                      # one passing run per scenario
    python -m pg_diag_mcp.web.export_demo -o demo.html --scenario blind_007 --model deepseek-flash-think
    python -m pg_diag_mcp.web.export_demo --write-samples src/pg_diag_mcp/web/samples --scenario ...

The tool outputs are embedded exactly as recorded. Nothing from a live database is read.
`--write-samples` refreshes the trajectories bundled with the package: the same runs, with only
the fields replay reads (no provider metadata, tool schemas or pricing tables).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pg_diag_mcp.web.trajectory import TrajectoryIndex, read_jsonl

STATIC = Path(__file__).parent / "static" / "index.html"
MARK = '<script type="application/json" id="demo">null</script>'


def pick(index: TrajectoryIndex, scenarios: list[str], model: str | None, limit: int,
         profile: str | None = "A") -> list:
    """Profile A is the full tool set, the one the console and the MCP server expose."""
    items = [t for t in index.list() if t.source != "web" and t.status == "pass"]
    if profile:
        items = [t for t in items if t.profile == profile]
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


_KEEP = {
    "meta": ("type", "model", "profile", "scenario", "split", "max_steps"),
    "model": ("type", "step", "content", "reasoning_content", "tool_calls", "latency_s",
              "cost_usd", "usage"),
    "tool": ("type", "name", "args", "is_error", "output"),
    "submit": ("type", "args"),
    "harness": ("type", "content"),
}
_KEEP_GRADE = ("status", "reason", "metric", "reduction_pct", "baseline_blocks", "post_fix_blocks",
               "added_index_bytes", "root_cause_correct", "fix_type", "details")
_KEEP_RECORD = ("status", "reduction_pct", "steps", "tool_calls", "cost_usd",
                "root_cause_expected", "root_cause_correct")


def slim_record(rec: dict) -> dict | None:
    """One trial-log record reduced to what replay shows; None drops it."""
    kind = rec.get("type")
    if kind == "grade":
        grade, record = rec.get("grade") or {}, rec.get("record") or {}
        return {"type": "grade",
                "grade": {k: grade[k] for k in _KEEP_GRADE if k in grade},
                "record": {k: record[k] for k in _KEEP_RECORD if k in record}}
    if kind not in _KEEP:
        return None
    out = {k: rec[k] for k in _KEEP[kind] if k in rec}
    if kind == "meta":
        out["model_spec"] = {"name": (rec.get("model_spec") or {}).get("name")}
    return out


def write_samples(chosen: list, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jsonl"):
        old.unlink()
    written = []
    for i, t in enumerate(chosen, 1):
        recs = [r for r in (slim_record(x) for x in read_jsonl(t.path)) if r is not None]
        path = out_dir / f"{i:02d}_{t.scenario or t.id}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                        encoding="utf-8")
        written.append(path)
    return written


def build(index: TrajectoryIndex, chosen: list) -> str:
    payload = {"items": [t.public() for t in chosen],
               "events": {t.id: index.events(t.id) for t in chosen}}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    # Never close the script element early, and never open an HTML comment in it ("<!--" puts
    # the parser in the "script data escaped" state, where a later "<script" changes how it ends).
    # Both stay valid JSON: "\/" is a JSON escape, and "<" becomes "\u003c" ("\!" would not be).
    data = data.replace("</", "<\\/").replace("<!--", "\\u003c!--")
    page = STATIC.read_text(encoding="utf-8")
    if MARK not in page:
        raise SystemExit("demo marker not found in static/index.html")
    return page.replace(MARK, f'<script type="application/json" id="demo">{data}</script>')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pg_diag_mcp.web.export_demo")
    ap.add_argument("-o", "--output")
    ap.add_argument("--write-samples", metavar="DIR", help="refresh the bundled sample trajectories")
    ap.add_argument("--results-dir", action="append", default=None)
    ap.add_argument("--scenario", action="append", default=[], help="substring; repeatable")
    ap.add_argument("--model", default="deepseek-flash-think")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--profile", default="A", help="ablation profile (default: A, the full tool set)")
    args = ap.parse_args(argv)
    if not args.output and not args.write_samples:
        ap.error("give -o/--output, --write-samples, or both")
    # Without a results directory the bundled samples are what gets exported; when refreshing
    # the samples, read only real results so the old samples are never copied onto themselves.
    results = [Path(p) for p in (args.results_dir or ["results"])]
    index = (TrajectoryIndex(results, None, samples_dir=None) if args.write_samples
             else TrajectoryIndex(results, None))
    chosen = pick(index, args.scenario, args.model or None, args.limit, args.profile or None)
    if not chosen:
        raise SystemExit("no passing trajectory matched")
    names = ", ".join(t.scenario or t.id for t in chosen)
    if args.write_samples:
        paths = write_samples(chosen, Path(args.write_samples))
        print(f"wrote {len(paths)} sample(s) to {args.write_samples}: {names}")
    if args.output:
        html = build(index, chosen)
        Path(args.output).write_text(html, encoding="utf-8")
        print(f"wrote {args.output} ({len(html) // 1024} KiB): {names}")


if __name__ == "__main__":
    main()
