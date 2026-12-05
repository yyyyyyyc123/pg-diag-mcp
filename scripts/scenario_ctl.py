"""Scenario authoring / validation CLI.

Usage:
  python scripts/scenario_ctl.py list [--split dev|blind]
  python scripts/scenario_ctl.py validate [SCENARIO_ID ...] [--split dev|blind]
  python scripts/scenario_ctl.py gen-post-analyze SCENARIO_ID [...]   # reference machine only
  python scripts/scenario_ctl.py trial SCENARIO_ID [--profile A]  # print a ready trial env

`validate` checks, on fresh clones: the workload ranks the target query #1 by total time and
total buffers, the reference fix passes the grader, and every negative fix fails.
`gen-post-analyze` runs a real (sampling) ANALYZE once on a clone in the scenario's fault
state and stores the result as `post_analyze_stats.json`, so grading ANALYZE submissions is
deterministic afterwards (DESIGN.md section 4.2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import psycopg

from pg_diag_mcp.bench.grader import MIN_REFERENCE_TIME_REDUCTION_PCT, validate_scenario
from pg_diag_mcp.bench.scenarios import (
    DEFAULT_ADMIN_DSN,
    DEFAULT_APP_DSN,
    DEFAULT_READONLY_DSN,
    DEFAULT_SCENARIO_ROOT,
    ScenarioRunner,
    discover_scenarios,
)
from pg_diag_mcp.bench.stats_io import export_stats_snapshot, save_stats_snapshot


def _runner() -> ScenarioRunner:
    return ScenarioRunner(
        admin_dsn=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN),
        readonly_base_dsn=os.environ.get("PG_DIAG_DSN", DEFAULT_READONLY_DSN),
        app_base_dsn=os.environ.get("PG_BENCH_APP_DSN", DEFAULT_APP_DSN),
    )


def _select(ids: list[str], split: str | None):
    scenarios = discover_scenarios(DEFAULT_SCENARIO_ROOT, split=split)
    if ids:
        by_id = {s.id: s for s in scenarios}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"Unknown scenario id(s): {missing}")
        scenarios = [by_id[i] for i in ids]
    return scenarios


def cmd_list(args: argparse.Namespace) -> int:
    for s in _select([], args.split):
        print(f"{s.split:5}  {s.id:45}  {s.root_cause.value:32}  {s.title}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    runner = _runner()
    failures = 0
    for s in _select(args.ids, args.split):
        t0 = time.monotonic()
        try:
            report = validate_scenario(runner, s)
        except Exception as exc:  # report and continue with the next scenario
            failures += 1
            print(f"[FAIL] {s.id}: {type(exc).__name__}: {exc}")
            continue
        elapsed = time.monotonic() - t0
        ref = report["reference"]
        def _fmt(r: dict) -> str:
            pct = r["reduction_pct"]
            return r["status"] if pct is None else f"{r['status']}({pct}%)"

        alt = ", ".join(_fmt(a) for a in report["alternates"])
        neg = ", ".join(_fmt(n) for n in report["negatives"])
        tag = "OK  " if report["ok"] else "FAIL"
        failures += 0 if report["ok"] else 1
        print(
            f"[{tag}] {s.id}: reference {ref['status']} "
            f"{ref['baseline_blocks']} -> {ref['post_fix_blocks']} blocks "
            f"({ref['block_reduction_pct']}%), {ref['baseline_rows']} -> {ref['post_fix_rows']} rows, "
            f"metric {ref['metric']} {ref['reduction_pct']}%, time {report['reference_time_ms'][0]} -> "
            f"{report['reference_time_ms'][1]} ms ({report['reference_time_reduction_pct']}%"
            f"{'' if report['reference_time_ok'] else f' FAILS twice: need >= {MIN_REFERENCE_TIME_REDUCTION_PCT:g}% faster'}"
            f"); alternates: {alt or '-'}; "
            f"negatives: {neg or '-'}; {elapsed:.1f}s"
        )
        for w in report["warnings"]:
            print(f"       warning: {w}")
        if args.verbose:
            print(json.dumps(report, indent=2, default=str))
    return 1 if failures else 0


def cmd_gen_post_analyze(args: argparse.Namespace) -> int:
    runner = _runner()
    for scenario in _select(args.ids, None):
        assert scenario.grading.post_analyze_stats is not None
        with runner.prepared_clone(scenario, prefix="postanalyze") as clone:
            with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute("ANALYZE")
            snap = export_stats_snapshot(clone.admin_dsn)
        out = save_stats_snapshot(snap, scenario.grading.post_analyze_stats)
        print(f"[scenario] wrote {out}")
    return 0


def cmd_trial(args: argparse.Namespace) -> int:
    runner = _runner()
    (scenario,) = _select([args.id], None)
    with runner.trial(scenario, prefix="manual") as env:
        print(json.dumps(
            {
                "scenario": scenario.id,
                "clone_db": env.clone.db_name,
                "readonly_dsn": env.clone.readonly_dsn,
                "target_query_id": env.target_query_id,
                "mcp_server_command": env.mcp_server_command(args.profile),
                "ranking_top3": env.ranking[:3],
            },
            indent=2,
        ))
        if args.hold:
            input("Clone is live. Press Enter to drop it...")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list")
    p.add_argument("--split", choices=["dev", "blind"])
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("validate")
    p.add_argument("ids", nargs="*")
    p.add_argument("--split", choices=["dev", "blind"])
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("gen-post-analyze")
    p.add_argument("ids", nargs="+")
    p.set_defaults(func=cmd_gen_post_analyze)

    p = sub.add_parser("trial")
    p.add_argument("id")
    p.add_argument("--profile", default="A", choices=["A", "B", "C", "D", "E"])
    p.add_argument("--hold", action="store_true", help="keep the clone until Enter is pressed")
    p.set_defaults(func=cmd_trial)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
