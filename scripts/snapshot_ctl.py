#!/usr/bin/env python3
"""Snapshot & deterministic clone verification controller for pg-diag-mcp.

Supports two levels of snapshot reproducibility:
1. Volume archive snapshot (`export-volume` / `import-volume`): Stops PostgreSQL
   cleanly after `VACUUM (FREEZE, ANALYZE)` so `pg_statistic` (random sample stats)
   and visibility maps are preserved byte-for-byte in a `.tar.gz` archive.
2. Per-question isolated clone verification (`verify-clone`): Clones two databases
   from `bench_template` and verifies identical `pg_statistic` hashes and identical
   `EXPLAIN (ANALYZE, BUFFERS)` page-read counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psycopg  # noqa: E402

from pg_diag_mcp.bench.db_manager import TemplateCloneManager  # noqa: E402

DEFAULT_ADMIN_DSN = "postgresql://bench_admin:bench_admin_pass@127.0.0.1:54329/postgres"
DEFAULT_RO_DSN = "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres"
PG_IMAGE = "postgres:18.7-bookworm@sha256:194e55feb2597b1465dbee81cc9fd8d204566cd2eb42c8d22fd6c931a38781b1"
COMPOSE_VOLUME = "pg_diag_pg18_data"  # the `volumes:` key in docker-compose.yml


def compose_project_name(root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None) -> str:
    """The project name Docker Compose uses for this checkout: COMPOSE_PROJECT_NAME (from the
    environment, else the repository's .env) or the directory name, normalized as Compose does
    (lower case, only a-z 0-9 _ -, starting with a letter or digit)."""
    env = os.environ if environ is None else environ
    name = env.get("COMPOSE_PROJECT_NAME", "")
    dotenv = root / ".env"
    if not name and dotenv.is_file():
        from pg_diag_mcp.bench.matrix import _env_value

        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() == "COMPOSE_PROJECT_NAME":
                name = _env_value(value)
    name = re.sub(r"[^a-z0-9_-]", "", (name or root.name).lower()).lstrip("_-")
    if not name:
        raise SystemExit(f"Cannot derive a Compose project name from {root.name!r}: pass --volume")
    return name


def default_volume_name(root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None) -> str:
    """Name of the data volume `docker compose up` created, e.g. `pg-diag-mcp_pg_diag_pg18_data`."""
    return f"{compose_project_name(root, environ)}_{COMPOSE_VOLUME}"


def import_volume_command(volume: str, archive_path: Path) -> list[str]:
    """`docker run` that empties the volume and unpacks the archive into it. The archive name is
    passed as a positional argument ("$1"), never spliced into the shell script."""
    return [
        "docker", "run", "--rm",
        "-v", f"{volume}:/pgdata",
        "-v", f"{archive_path.parent}:/backup:ro",
        PG_IMAGE,
        "bash", "-c", 'rm -rf /pgdata/* /pgdata/.[!.]* && tar -xzf "/backup/$1" -C /pgdata',
        "--", archive_path.name,
    ]


def _stats_fingerprint(dsn: str) -> str:
    """Compute a deterministic SHA-256 digest of `pg_stats` for public user tables."""
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                tablename,
                attname,
                round(null_frac::numeric, 6)::text,
                avg_width,
                round(n_distinct::numeric, 6)::text,
                 COALESCE(most_common_vals::text, ''),
                COALESCE(most_common_freqs::text, ''),
                round(COALESCE(correlation, 0)::numeric, 6)::text
            FROM pg_stats
            WHERE schemaname = 'public'
            ORDER BY tablename, attname
            """
        )
        rows = cur.fetchall()
    payload = json.dumps(rows, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sample_buffers(dsn: str) -> tuple[int, int]:
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("SELECT reltuples::bigint FROM pg_class WHERE relname = 'orders'")
        est_row = cur.fetchone()
        orders_est_rows = int(est_row[0]) if est_row else 0
        if orders_est_rows <= 0:
            raise SystemExit(
                "Template verification FAILED: table 'orders' has 0 rows in pg_class "
                "(did seed_ecommerce.py finish cleanly?)."
            )
        cur.execute(
            """
            EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)
            SELECT status, count(*)
            FROM orders
            WHERE user_id BETWEEN 100 AND 5000
            GROUP BY status
            """
        )
        plan = cur.fetchone()[0][0]["Plan"]
        buffers = int(plan.get("Shared Hit Blocks", 0)) + int(plan.get("Shared Read Blocks", 0))
        return orders_est_rows, buffers


def cmd_verify_clone(args: argparse.Namespace) -> None:
    mgr = TemplateCloneManager(admin_dsn=args.admin_dsn, readonly_base_dsn=args.readonly_dsn)
    with mgr.isolated_trial_db(template_db=args.template_db, prefix="verify_a") as db_a:
        fp_a = _stats_fingerprint(db_a.readonly_dsn)
        rows_a, buf_a = _sample_buffers(db_a.readonly_dsn)

    with mgr.isolated_trial_db(template_db=args.template_db, prefix="verify_b") as db_b:
        fp_b = _stats_fingerprint(db_b.readonly_dsn)
        rows_b, buf_b = _sample_buffers(db_b.readonly_dsn)

    if fp_a != fp_b or buf_a != buf_b or rows_a != rows_b:
        raise SystemExit(
            f"Determinism check FAILED: stats=({fp_a} vs {fp_b}), buffers=({buf_a} vs {buf_b})"
        )
    print(
        json.dumps(
            {
                "ok": True,
                "template_db": args.template_db,
                "orders_est_rows": rows_a,
                "pg_stats_sha256": fp_a,
                "sample_query_total_buffers": buf_a,
            },
            indent=2,
        )
    )


def cmd_export_volume(args: argparse.Namespace) -> None:
    archive_path = Path(args.archive).resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[snapshot] Stopping container {args.container} for clean pgdata archive...")
    subprocess.run(["docker", "compose", "stop", "postgres"], cwd=REPO_ROOT, check=True)
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{args.volume}:/pgdata:ro",
                "-v",
                f"{archive_path.parent}:/backup",
                PG_IMAGE,
                "tar",
                "-czf",
                f"/backup/{archive_path.name}",
                "-C",
                "/pgdata",
                ".",
            ],
            check=True,
        )
    finally:
        subprocess.run(["docker", "compose", "start", "postgres"], cwd=REPO_ROOT, check=True)
    print(f"[snapshot] Exported frozen volume snapshot to {archive_path}")


def cmd_import_volume(args: argparse.Namespace) -> None:
    archive_path = Path(args.archive).resolve()
    if not archive_path.is_file():
        raise SystemExit(f"Archive not found: {archive_path}")
    print("[snapshot] Stopping postgres container before restoring pgdata...")
    subprocess.run(["docker", "compose", "stop", "postgres"], cwd=REPO_ROOT, check=True)
    try:
        subprocess.run(import_volume_command(args.volume, archive_path), check=True)
    finally:  # a failed restore must not leave the database stopped
        subprocess.run(["docker", "compose", "start", "postgres"], cwd=REPO_ROOT, check=True)
    print(f"[snapshot] Restored frozen volume snapshot from {archive_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manage frozen benchmark DB snapshots & clones.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify-clone", help="Verify two clones produce identical stats & BUFFERS"
    )
    p_verify.add_argument(
        "--admin-dsn", default=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN)
    )
    p_verify.add_argument("--readonly-dsn", default=os.environ.get("PG_DIAG_DSN", DEFAULT_RO_DSN))
    p_verify.add_argument("--template-db", default="bench_template")
    p_verify.set_defaults(func=cmd_verify_clone)

    p_export = sub.add_parser("export-volume", help="Archive frozen pgdata volume")
    p_export.add_argument(
        "--archive", default=str(REPO_ROOT / "snapshots" / "pgdata_frozen.tar.gz")
    )
    p_export.add_argument("--volume", default=None,
                          help="Docker volume (default: <compose project>_pg_diag_pg18_data)")
    p_export.add_argument("--container", default="pg-diag-mcp-db")
    p_export.set_defaults(func=cmd_export_volume)

    p_import = sub.add_parser("import-volume", help="Restore frozen pgdata volume archive")
    p_import.add_argument(
        "--archive", default=str(REPO_ROOT / "snapshots" / "pgdata_frozen.tar.gz")
    )
    p_import.add_argument("--volume", default=None,
                          help="Docker volume (default: <compose project>_pg_diag_pg18_data)")
    p_import.set_defaults(func=cmd_import_volume)

    args = parser.parse_args(argv)
    if getattr(args, "volume", "") is None:
        args.volume = default_volume_name()
    args.func(args)


if __name__ == "__main__":
    main()
