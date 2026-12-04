"""Ablation Profile D: unmerged fine-grained catalog & planner tools.

Single-variable ablation design:
Compared with Profile A, Profile D changes ONLY tool granularity (splitting the 7
merged tools into 10 narrow 1-API-per-view tools) while keeping identical structured
error envelopes and character-budget enforcement (`finalize_response`).
"""

from __future__ import annotations

from typing import Any

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.safety import analyze_sql, ensure_explainable, validate_index_ddl


def fg_get_server_info(db: DatabaseManager, *, detail: DetailLevel = "summary") -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute("SELECT current_database() AS db, version() AS version")
        row = cur.fetchone() or {}
        cur.execute("SELECT extname, extversion FROM pg_extension ORDER BY extname")
        exts = cur.fetchall()
    return finalize_response(
        {"database": row.get("db"), "version": row.get("version"), "extensions": exts},
        detail=detail,
        config=db.config,
        list_key="extensions",
    )


def fg_get_pg_settings(db: DatabaseManager, *, detail: DetailLevel = "summary") -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT name, setting, unit, category
            FROM pg_settings
            WHERE category ILIKE '%%Query Tuning%%'
               OR category ILIKE '%%Resource Usage%%'
               OR category ILIKE '%%Autovacuum%%'
            ORDER BY name
            """
        )
        rows = cur.fetchall()
    return finalize_response(
        {"settings": rows}, detail=detail, config=db.config, list_key="settings"
    )


def fg_list_user_tables(db: DatabaseManager, *, detail: DetailLevel = "summary") -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT schemaname, relname AS table_name, pg_total_relation_size(relid) AS total_bytes
            FROM pg_stat_user_tables
            ORDER BY total_bytes DESC
            """
        )
        rows = cur.fetchall()
    return finalize_response({"tables": rows}, detail=detail, config=db.config, list_key="tables")


def fg_get_table_columns(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT
                a.attname AS column_name,
                pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
                NOT a.attnotnull AS nullable
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = %s AND c.relname = %s AND a.attnum > 0 AND NOT a.attisdropped
            ORDER BY a.attnum
            """,
            (schema_name, table_name),
        )
        rows = cur.fetchall()
    return finalize_response({"columns": rows}, detail=detail, config=db.config, list_key="columns")


def fg_get_table_indexes(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT
                ic.relname AS index_name,
                pg_get_indexdef(ic.oid) AS index_def,
                COALESCE(sui.idx_scan, 0) AS idx_scan
            FROM pg_index ix
            JOIN pg_class t ON t.oid = ix.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            JOIN pg_class ic ON ic.oid = ix.indexrelid
            LEFT JOIN pg_stat_user_indexes sui ON sui.indexrelid = ix.indexrelid
            WHERE n.nspname = %s AND t.relname = %s
            """,
            (schema_name, table_name),
        )
        rows = cur.fetchall()
    return finalize_response({"indexes": rows}, detail=detail, config=db.config, list_key="indexes")


def fg_get_table_vacuum_stats(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT
                n_live_tup, n_dead_tup, n_mod_since_analyze,
                seq_scan, idx_scan, last_vacuum, last_autovacuum, last_analyze, last_autoanalyze
            FROM pg_stat_user_tables
            WHERE schemaname = %s AND relname = %s
            """,
            (schema_name, table_name),
        )
        row = cur.fetchone()
        if not row:
            raise DiagnosticToolError(
                error_code=ErrorCode.OBJECT_NOT_FOUND,
                message=f"Table {schema_name}.{table_name} not found.",
                hint="Check table name spelling.",
                next_action="Call list_user_tables first.",
            )
    return finalize_response({"table_stats": row}, detail=detail, config=db.config)


def fg_get_column_pg_stats(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        cur.execute(
            """
            SELECT attname, null_frac, n_distinct, avg_width, correlation,
                   most_common_vals::text AS mcv, most_common_freqs::text AS mcf
            FROM pg_stats
            WHERE schemaname = %s AND tablename = %s
            ORDER BY attname
            """,
            (schema_name, table_name),
        )
        rows = cur.fetchall()
    return finalize_response(
        {"pg_stats": rows}, detail=detail, config=db.config, list_key="pg_stats"
    )


def fg_query_pg_stat_statements(
    db: DatabaseManager, *, limit: int = 20, detail: DetailLevel = "summary"
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        if not db.has_extension(cur, "pg_stat_statements"):
            raise DiagnosticToolError(
                error_code=ErrorCode.EXT_MISSING_PG_STAT_STATEMENTS,
                message="pg_stat_statements is not installed.",
                hint="Enable pg_stat_statements in postgresql.conf.",
                next_action=(
                    "Degrade in priority order: (1) user-provided SQL -> (2) auto_explain/slow logs "
                    "-> (3) pg_stat_activity (snapshot only; requires pg_read_all_stats)."
                ),
            )
        cur.execute(
            """
            SELECT queryid::text AS query_id, calls, total_exec_time, mean_exec_time,
                   shared_blks_hit, shared_blks_read, query
            FROM pg_stat_statements
            WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
            ORDER BY total_exec_time DESC
            LIMIT %s
            """,
            (max(1, min(limit, 100)),),
        )
        rows = cur.fetchall()
    return finalize_response(
        {"statements": rows}, detail=detail, config=db.config, list_key="statements"
    )


def fg_raw_explain_json(
    db: DatabaseManager,
    *,
    sql: str,
    analyze: bool = False,
    generic_plan: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    analyzed = analyze_sql(sql)
    ensure_explainable(analyzed)
    with db.readonly_sandbox() as cur:
        if generic_plan:
            opts = "GENERIC_PLAN, BUFFERS, FORMAT JSON"
        elif analyze:
            opts = "ANALYZE, BUFFERS, FORMAT JSON"
        else:
            opts = "COSTS, BUFFERS, FORMAT JSON"
        cur.execute(f"EXPLAIN ({opts}) {analyzed.normalized_sql}")
        row = cur.fetchone()
    return finalize_response(
        {"explain_json": row["QUERY PLAN"] if row else None},
        detail=detail,
        config=db.config,
    )


def fg_hypopg_explain(
    db: DatabaseManager,
    *,
    sql: str,
    index_ddl: str,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    analyzed = analyze_sql(sql)
    ensure_explainable(analyzed)
    clean_ddl = validate_index_ddl(index_ddl)
    with db.readonly_sandbox() as cur:
        if not db.has_extension(cur, "hypopg"):
            raise DiagnosticToolError(
                error_code=ErrorCode.EXT_MISSING_HYPOPG,
                message="hypopg extension not installed.",
                hint="Install hypopg.",
                next_action="Evaluate index selectivity manually.",
            )
        cur.execute("SELECT hypopg_reset()")
        try:
            cur.execute("SELECT * FROM hypopg_create_index(%s)", (clean_ddl,))
            created = cur.fetchall()
            cur.execute(f"EXPLAIN (COSTS, FORMAT JSON) {analyzed.normalized_sql}")
            plan_row = cur.fetchone()
        finally:
            cur.execute("SELECT hypopg_reset()")
    return finalize_response(
        {
            "created_hypothetical": created,
            "explain_json": plan_row["QUERY PLAN"] if plan_row else None,
        },
        detail=detail,
        config=db.config,
    )
