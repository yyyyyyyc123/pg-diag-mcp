"""Tool 5: `inspect_table` — merges schema, indexes, sizes, bloat, and column stats."""

from __future__ import annotations

from typing import Any

import psycopg

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode


def inspect_single_table_with_cursor(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    """Internal reusable helper so both `inspect_table` and `get_query_context` share logic."""
    cur.execute(
        """
        SELECT
            c.oid AS relid,
            n.nspname AS schema_name,
            c.relname AS table_name,
            c.relkind,
            c.reltuples::bigint AS planner_est_rows,
            c.relpages::bigint AS planner_relpages,
            pg_total_relation_size(c.oid) AS total_bytes,
            pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size,
            pg_size_pretty(pg_table_size(c.oid)) AS heap_size,
            pg_size_pretty(pg_indexes_size(c.oid)) AS indexes_size
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = %s
          AND c.relname = %s
          AND c.relkind IN ('r', 'p', 'm', 'v')
        """,
        (schema_name, table_name),
    )
    rel = cur.fetchone()
    if not rel:
        raise DiagnosticToolError(
            error_code=ErrorCode.OBJECT_NOT_FOUND,
            message=f"Table '{schema_name}.{table_name}' was not found.",
            hint="Check the schema name (default 'public') and exact lowercase table name.",
            next_action="Call db_overview to inspect existing user tables in the database.",
        )

    relid = rel["relid"]

    # 1. Columns (name, exact SQL type, nullability, default)
    cur.execute(
        """
        SELECT
            a.attname AS column_name,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
            NOT a.attnotnull AS nullable,
            pg_get_expr(ad.adbin, ad.adrelid) AS default_expr
        FROM pg_attribute a
        LEFT JOIN pg_attrdef ad
               ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
        WHERE a.attrelid = %s
          AND a.attnum > 0
          AND NOT a.attisdropped
        ORDER BY a.attnum
        """,
        (relid,),
    )
    columns = [
        {
            "name": r["column_name"],
            "type": r["data_type"],
            "nullable": bool(r["nullable"]),
            **({"default": r["default_expr"]} if r.get("default_expr") else {}),
        }
        for r in cur.fetchall()
    ]

    # 2. Indexes + usage metrics (`pg_index` + `pg_am` + `pg_stat_user_indexes`)
    cur.execute(
        """
        SELECT
            ic.relname AS index_name,
            am.amname AS access_method,
            ix.indisprimary AS is_primary,
            ix.indisunique AS is_unique,
            ix.indisvalid AS is_valid,
            pg_size_pretty(pg_relation_size(ic.oid)) AS index_size,
            pg_relation_size(ic.oid) AS index_bytes,
            COALESCE(sui.idx_scan, 0) AS idx_scan,
            COALESCE(sui.idx_tup_read, 0) AS idx_tup_read,
            COALESCE(sui.idx_tup_fetch, 0) AS idx_tup_fetch,
            pg_get_indexdef(ic.oid) AS index_def
        FROM pg_index ix
        JOIN pg_class ic ON ic.oid = ix.indexrelid
        JOIN pg_am am ON am.oid = ic.relam
        LEFT JOIN pg_stat_user_indexes sui ON sui.indexrelid = ix.indexrelid
        WHERE ix.indrelid = %s
        ORDER BY ix.indisprimary DESC, pg_relation_size(ic.oid) DESC, ic.relname ASC
        """,
        (relid,),
    )
    indexes = [
        {
            "name": r["index_name"],
            "method": r["access_method"],
            "is_primary": bool(r["is_primary"]),
            "is_unique": bool(r["is_unique"]),
            "is_valid": bool(r["is_valid"]),
            "size": r["index_size"],
            "idx_scan": int(r["idx_scan"]),
            "definition": r["index_def"],
            **(
                {
                    "idx_tup_read": int(r["idx_tup_read"]),
                    "idx_tup_fetch": int(r["idx_tup_fetch"]),
                }
                if detail == "full"
                else {}
            ),
        }
        for r in cur.fetchall()
    ]

    # 3. Tuple health, bloat indicators, and vacuum/analyze freshness
    cur.execute(
        """
        SELECT
            seq_scan,
            seq_tup_read,
            idx_scan,
            idx_tup_fetch,
            n_live_tup,
            n_dead_tup,
            n_mod_since_analyze,
            last_vacuum,
            last_autovacuum,
            last_analyze,
            last_autoanalyze
        FROM pg_stat_user_tables
        WHERE relid = %s
        """,
        (relid,),
    )
    st = cur.fetchone() or {}
    live_tup = int(st.get("n_live_tup") or 0)
    dead_tup = int(st.get("n_dead_tup") or 0)
    mod_since_analyze = int(st.get("n_mod_since_analyze") or 0)
    total_tup = live_tup + dead_tup
    dead_ratio_pct = round((dead_tup * 100.0) / total_tup, 2) if total_tup > 0 else 0.0
    mod_ratio_pct = (
        round((mod_since_analyze * 100.0) / max(1, live_tup), 2) if live_tup > 0 else 0.0
    )

    # Estimate expected heap pages vs actual relpages as a factual bloat indicator
    cur.execute(
        """
        SELECT COALESCE(sum(avg_width), 64)::int AS est_row_data_bytes
        FROM pg_stats
        WHERE schemaname = %s AND tablename = %s
        """,
        (schema_name, table_name),
    )
    width_row = cur.fetchone() or {"est_row_data_bytes": 64}
    est_tuple_bytes = (
        int(width_row["est_row_data_bytes"] or 64) + 28
    )  # 24B tuple header + 4B itemId
    actual_pages = int(rel["planner_relpages"])
    est_min_pages = max(1, int((max(live_tup, 1) * est_tuple_bytes) / 8100)) if live_tup > 0 else 1
    page_bloat_ratio = round(actual_pages / est_min_pages, 2) if actual_pages > 10 else 1.0

    # 4. Column statistics (`pg_stats`)
    stats_limit = 50 if detail == "full" else 16
    cur.execute(
        """
        SELECT
            attname AS column_name,
            round(null_frac::numeric, 4) AS null_frac,
            round(n_distinct::numeric, 4) AS n_distinct,
            avg_width,
            round(COALESCE(correlation, 0)::numeric, 4) AS correlation,
            most_common_vals::text AS mcv_text,
            most_common_freqs::text AS mcf_text
        FROM pg_stats
        WHERE schemaname = %s
          AND tablename = %s
        ORDER BY attname
        LIMIT %s
        """,
        (schema_name, table_name, stats_limit),
    )
    col_stats: list[dict[str, Any]] = []
    for r in cur.fetchall():
        stat_item: dict[str, Any] = {
            "column": r["column_name"],
            "null_frac": float(r["null_frac"]),
            "n_distinct": float(r["n_distinct"]),
            "avg_width": int(r["avg_width"]),
            "correlation": float(r["correlation"]),
        }
        if detail == "full" and r.get("mcv_text"):
            stat_item["most_common_vals"] = str(r["mcv_text"])[:240]
            stat_item["most_common_freqs"] = str(r.get("mcf_text") or "")[:180]
        elif r.get("mcv_text"):
            stat_item["top_vals_preview"] = str(r["mcv_text"])[:90]
        col_stats.append(stat_item)

    last_vac = st.get("last_vacuum") or st.get("last_autovacuum")
    last_ana = st.get("last_analyze") or st.get("last_autoanalyze")

    return {
        "table": f"{schema_name}.{table_name}" if schema_name != "public" else table_name,
        "schema": schema_name,
        "size": {
            "total_size": rel["total_size"],
            "heap_size": rel["heap_size"],
            "indexes_size": rel["indexes_size"],
            "planner_relpages": actual_pages,
            "est_page_density_ratio": page_bloat_ratio,
        },
        "tuple_and_stats_health": {
            "planner_est_rows": int(rel["planner_est_rows"]),
            "n_live_tup": live_tup,
            "n_dead_tup": dead_tup,
            "dead_tuple_pct": dead_ratio_pct,
            "n_mod_since_analyze": mod_since_analyze,
            "mod_since_analyze_pct": mod_ratio_pct,
            "seq_scan": int(st.get("seq_scan") or 0),
            "idx_scan": int(st.get("idx_scan") or 0),
            "last_vacuum_at": last_vac.isoformat() if last_vac else None,
            "last_analyze_at": last_ana.isoformat() if last_ana else None,
            "has_pg_stats": len(col_stats) > 0,
        },
        "columns": columns,
        "indexes": indexes,
        "column_stats": col_stats,
    }


def run_inspect_table(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    raw_name = table_name.strip()
    if "." in raw_name and schema_name == "public":
        parts = raw_name.split(".", 1)
        schema_name, raw_name = parts[0].strip('"'), parts[1].strip('"')
    else:
        raw_name = raw_name.strip('"')
        schema_name = schema_name.strip('"')

    with db.readonly_sandbox() as cur:
        info = inspect_single_table_with_cursor(
            cur,
            table_name=raw_name,
            schema_name=schema_name,
            detail=detail,
        )
    return finalize_response(info, detail=detail, config=db.config)
