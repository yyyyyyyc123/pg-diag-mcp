#!/usr/bin/env python3
"""CLI utility for exporting, restoring, and clearing PostgreSQL 18 statistics.

Used both for global reference statistics (`data/reference_stats/ecommerce_<scale>.json`)
and for scenario-specific statistics files loaded during per-trial scenario `setup`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psycopg  # noqa: E402

from pg_diag_mcp.bench.stats_io import (  # noqa: E402
    clear_tables_stats,
    export_stats_snapshot,
    restore_stats_file,
    save_stats_snapshot,
)

DEFAULT_ADMIN_DSN = "postgresql://bench_admin:bench_admin_pass@127.0.0.1:54329/postgres"


def cmd_export(args: argparse.Namespace) -> None:
    if args.run_analyze:
        with psycopg.connect(args.dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("ANALYZE")
    tables = [t.strip() for t in args.tables.split(",") if t.strip()] if args.tables else None
    snap = export_stats_snapshot(args.dsn, target_tables=tables)
    out = save_stats_snapshot(snap, args.file)
    print(
        json.dumps(
            {
                "ok": True,
                "action": "export",
                "file": str(out),
                "relations": len(snap["relations"]),
                "attributes": len(snap["attributes"]),
            },
            indent=2,
        )
    )


def cmd_import(args: argparse.Namespace) -> None:
    counts = restore_stats_file(
        args.dsn,
        args.file,
        clear_existing=not args.no_clear,
    )
    print(json.dumps({"ok": True, "action": "import", "file": args.file, **counts}, indent=2))


def cmd_clear(args: argparse.Namespace) -> None:
    tables = [(args.schema, t.strip()) for t in args.tables.split(",") if t.strip()]
    with psycopg.connect(args.dsn, autocommit=True) as conn, conn.cursor() as cur:
        clear_tables_stats(cur, tables)
    print(json.dumps({"ok": True, "action": "clear", "cleared_tables": tables}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="PostgreSQL 18 planner statistics export/import.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export pg_class + pg_stats to deterministic JSON")
    p_exp.add_argument("--dsn", default=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN))
    p_exp.add_argument("--file", required=True, help="Output JSON path")
    p_exp.add_argument("--tables", default=None, help="Optional comma-separated table names")
    p_exp.add_argument(
        "--run-analyze",
        action="store_true",
        help="Run ANALYZE on target DSN before exporting (use only on temporary/reference DB)",
    )
    p_exp.set_defaults(func=cmd_export)

    p_imp = sub.add_parser(
        "import", help="Import JSON stats via pg_restore_relation/attribute_stats"
    )
    p_imp.add_argument("--dsn", default=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN))
    p_imp.add_argument("--file", required=True, help="Input JSON path")
    p_imp.add_argument("--no-clear", action="store_true", help="Do not clear existing stats first")
    p_imp.set_defaults(func=cmd_import)

    p_clr = sub.add_parser("clear", help="Clear relation and attribute stats for specified tables")
    p_clr.add_argument("--dsn", default=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN))
    p_clr.add_argument("--schema", default="public")
    p_clr.add_argument("--tables", required=True, help="Comma-separated table names")
    p_clr.set_defaults(func=cmd_clear)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
