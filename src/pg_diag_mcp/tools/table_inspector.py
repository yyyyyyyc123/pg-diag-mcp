"""Tool 5: `inspect_table` — merges schema, indexes, sizes, pgstattuple bloat, and column stats."""

from __future__ import annotations

from typing import Any

import psycopg

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel, ServerConfig
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception

MOD_SINCE_ANALYZE_MIN_ROWS = 100
MOD_SINCE_ANALYZE_PCT_THRESHOLD = 20.0
RELTUPLES_DIFF_MIN_ROWS = 100
RELTUPLES_DIFF_PCT_THRESHOLD = 25.0


def assess_stats_freshness(
    *,
    has_pg_stats: bool,
    planner_relpages: int,
    planner_est_rows: int,
    n_live_tup: int,
    n_dead_tup: int,
    n_mod_since_analyze: int,
    measured_live_tuples: int | None = None,
) -> dict[str, Any]:
    """Evaluate statistics freshness WITHOUT relying on `last_analyze` / `last_autoanalyze`.

    Why `last_analyze` is ignored:
    Statistics imported via PostgreSQL 18 `pg_restore_relation_stats` / `pg_restore_attribute_stats`
    (and databases cloned via `CREATE DATABASE ... TEMPLATE`) always have `last_analyze = NULL`.
    Instead, staleness is determined from three objective signals:
      1. Presence of rows in `pg_statistic` (exposed via `pg_stats`).
      2. Ratio of `n_mod_since_analyze` to table row scale.
      3. Divergence between `pg_class.reltuples` and the MEASURED live tuple count from
         `pgstattuple_approx` (`measured_live_tuples`).

    Why signal 3 never uses `pg_stat_user_tables.n_live_tup`:
    pgstat counters are NOT copied by `CREATE DATABASE ... TEMPLATE`, so on a cloned database
    `n_live_tup` is only a delta since the clone (UPDATE does not change it at all). After an
    UPDATE-only bloat setup a 50-row table reports `reltuples=50, n_live_tup=0, n_dead_tup=10`,
    which would falsely look like a 100% divergence. When no measurement is available the
    signal is skipped rather than guessed.
    """
    est_nonneg = max(0, int(planner_est_rows))
    measured = None if measured_live_tuples is None else max(0, int(measured_live_tuples))
    row_scale = max(est_nonneg, measured or 0, int(n_live_tup), 1)
    mod_ratio_pct = (
        round((int(n_mod_since_analyze) * 100.0) / row_scale, 2)
        if (row_scale > 1 or n_mod_since_analyze > 0)
        else 0.0
    )

    signals: list[str] = []
    table_non_empty = planner_relpages > 0 or est_nonneg > 0 or n_live_tup > 0 or bool(measured)
    if table_non_empty and not has_pg_stats:
        signals.append("missing_pg_stats")

    if (
        n_mod_since_analyze >= MOD_SINCE_ANALYZE_MIN_ROWS
        and mod_ratio_pct >= MOD_SINCE_ANALYZE_PCT_THRESHOLD
    ):
        signals.append("high_mod_since_analyze_ratio")

    reltuples_diff_pct: float | None = None
    if measured is not None:
        denom = max(est_nonneg, measured, 1)
        reltuples_diff_pct = round((abs(est_nonneg - measured) * 100.0) / denom, 2)
        if (
            max(est_nonneg, measured) >= RELTUPLES_DIFF_MIN_ROWS
            and reltuples_diff_pct >= RELTUPLES_DIFF_PCT_THRESHOLD
        ):
            signals.append("reltuples_measured_divergence")

    return {
        "has_pg_stats": has_pg_stats,
        "mod_since_analyze_pct": mod_ratio_pct,
        "reltuples_vs_measured_pct_diff": reltuples_diff_pct,
        "divergence_basis": "pgstattuple_approx" if measured is not None else "unavailable",
        "stats_potentially_stale": len(signals) > 0,
        "stale_stats_signals": signals,
    }


def measured_live_tuples_from_probe(probe: dict[str, Any] | None) -> int | None:
    """Return the measured live tuple count from a successful `pgstattuple_approx` probe."""
    if not probe or probe.get("ok") is not True:
        return None
    value = probe.get("approx_live_tuple_count")
    return None if value is None else int(value)


def preferred_dead_tuple_pct(
    probe: dict[str, Any] | None, *, n_live_tup: int, n_dead_tup: int
) -> tuple[float, str]:
    """Prefer measured dead-tuple % over counter-derived % (counters are clone deltas)."""
    if probe and probe.get("ok") is True and probe.get("dead_tuple_pct") is not None:
        return float(probe["dead_tuple_pct"]), "pgstattuple_approx"
    total = int(n_live_tup) + int(n_dead_tup)
    pct = round((int(n_dead_tup) * 100.0) / total, 2) if total > 0 else 0.0
    return pct, "pgstat_counters"


def probe_pgstattuple_approx(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    relid: int,
    relkind: str = "r",
    has_pgstattuple: bool = True,
    config: ServerConfig | None = None,
) -> dict[str, Any]:
    """Measure counter-independent dead-tuple bloat via `pgstattuple_approx` inside a SAVEPOINT.

    Bound by the session's `statement_timeout`: if `pgstattuple_approx` times out or hits a
    permission error, rolls back ONLY to `_sp_pgstattuple` and returns a structured error
    dict without aborting the outer read-only diagnostic transaction or failing the whole tool.
    """
    if not has_pgstattuple:
        return {"available": False, "reason": "pgstattuple_extension_not_installed"}
    if relkind not in {"r", "m"}:
        return {"available": False, "reason": f"unsupported_relkind_{relkind}"}

    cur.execute("SAVEPOINT _sp_pgstattuple")
    try:
        cur.execute(
            """
            SELECT
                approx_tuple_count::bigint AS approx_live_tuple_count,
                round(approx_tuple_percent::numeric, 2) AS approx_live_tuple_pct,
                round(dead_tuple_percent::numeric, 2) AS dead_tuple_pct,
                dead_tuple_count,
                dead_tuple_len,
                round(approx_free_percent::numeric, 2) AS approx_free_space_pct,
                round(scanned_percent::numeric, 2) AS scanned_pct
            FROM pgstattuple_approx(%s::oid::regclass)
            """,
            (relid,),
        )
        row = cur.fetchone() or {}
        cur.execute("RELEASE SAVEPOINT _sp_pgstattuple")
        return {
            "ok": True,
            "dead_tuple_pct": float(row.get("dead_tuple_pct") or 0.0),
            "dead_tuple_count": int(row.get("dead_tuple_count") or 0),
            "dead_tuple_bytes": int(row.get("dead_tuple_len") or 0),
            "approx_live_tuple_count": int(row.get("approx_live_tuple_count") or 0),
            "approx_live_tuple_pct": float(row.get("approx_live_tuple_pct") or 0.0),
            "approx_free_space_pct": float(row.get("approx_free_space_pct") or 0.0),
            "scanned_pct": float(row.get("scanned_pct") or 0.0),
        }
    except psycopg.Error as exc:
        try:
            cur.execute("ROLLBACK TO SAVEPOINT _sp_pgstattuple")
            cur.execute("RELEASE SAVEPOINT _sp_pgstattuple")
        except psycopg.Error:
            pass
        return map_pg_exception(exc, config).to_dict(config)


def parse_qualified_table_name(table_name: str, schema_name: str = "public") -> tuple[str, str]:
    raw_name = table_name.strip()
    if "." in raw_name and schema_name == "public":
        parts = raw_name.split(".", 1)
        return parts[0].strip('"'), parts[1].strip('"')
    return schema_name.strip('"'), raw_name.strip('"')


def resolve_table_relation(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    table_name: str,
    schema_name: str = "public",
) -> dict[str, Any]:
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
    return rel


def _table_header(rel: dict[str, Any]) -> dict[str, Any]:
    s_name = str(rel["schema_name"])
    t_name = str(rel["table_name"])
    return {
        "table": f"{s_name}.{t_name}" if s_name != "public" else t_name,
        "schema": s_name,
    }


def fetch_table_schema_section(
    cur: psycopg.Cursor[dict[str, Any]],
    rel: dict[str, Any],
) -> dict[str, Any]:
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
        (rel["relid"],),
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
    return {**_table_header(rel), "columns": columns}


def fetch_table_indexes_section(
    cur: psycopg.Cursor[dict[str, Any]],
    rel: dict[str, Any],
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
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
        (rel["relid"],),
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
    return {**_table_header(rel), "indexes": indexes}


def fetch_table_size_and_health_section(
    cur: psycopg.Cursor[dict[str, Any]],
    rel: dict[str, Any],
    *,
    config: ServerConfig | None = None,
) -> dict[str, Any]:
    schema_name = str(rel["schema_name"])
    table_name = str(rel["table_name"])
    relid = int(rel["relid"])
    relkind = str(rel.get("relkind") or "r")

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

    has_pgstattuple = DatabaseManager.has_extension(cur, "pgstattuple")
    pgstattuple_info = probe_pgstattuple_approx(
        cur,
        relid=relid,
        relkind=relkind,
        has_pgstattuple=has_pgstattuple,
        config=config,
    )
    measured_live = measured_live_tuples_from_probe(pgstattuple_info)
    dead_ratio_pct, dead_pct_source = preferred_dead_tuple_pct(
        pgstattuple_info, n_live_tup=live_tup, n_dead_tup=dead_tup
    )

    cur.execute(
        """
        SELECT
            count(*)::int AS stat_col_count,
            COALESCE(sum(avg_width), 64)::int AS est_row_data_bytes
        FROM pg_stats
        WHERE schemaname = %s AND tablename = %s
        """,
        (schema_name, table_name),
    )
    width_row = cur.fetchone() or {}
    has_pg_stats = int(width_row.get("stat_col_count") or 0) > 0
    est_tuple_bytes = int(width_row.get("est_row_data_bytes") or 64) + 28
    actual_pages = int(rel["planner_relpages"])
    planner_est_rows = int(rel["planner_est_rows"])
    row_ref = max(measured_live or 0, max(0, planner_est_rows), 1)
    est_min_pages = max(1, int((row_ref * est_tuple_bytes) / 8100)) if row_ref > 1 else 1
    page_bloat_ratio = round(actual_pages / est_min_pages, 2) if actual_pages > 10 else 1.0

    freshness = assess_stats_freshness(
        has_pg_stats=has_pg_stats,
        planner_relpages=actual_pages,
        planner_est_rows=planner_est_rows,
        n_live_tup=live_tup,
        n_dead_tup=dead_tup,
        n_mod_since_analyze=mod_since_analyze,
        measured_live_tuples=measured_live,
    )

    last_vac = st.get("last_vacuum") or st.get("last_autovacuum")
    last_ana = st.get("last_analyze") or st.get("last_autoanalyze")

    return {
        **_table_header(rel),
        "size": {
            "total_size": rel["total_size"],
            "heap_size": rel["heap_size"],
            "indexes_size": rel["indexes_size"],
            "planner_relpages": actual_pages,
            "est_page_density_ratio": page_bloat_ratio,
        },
        "tuple_and_stats_health": {
            "planner_est_rows": planner_est_rows,
            "n_live_tup": live_tup,
            "n_dead_tup": dead_tup,
            "dead_tuple_pct": dead_ratio_pct,
            "dead_tuple_pct_source": dead_pct_source,
            "pgstattuple_approx": pgstattuple_info,
            "n_mod_since_analyze": mod_since_analyze,
            "mod_since_analyze_pct": freshness["mod_since_analyze_pct"],
            "reltuples_vs_measured_pct_diff": freshness["reltuples_vs_measured_pct_diff"],
            "divergence_basis": freshness["divergence_basis"],
            "has_pg_stats": freshness["has_pg_stats"],
            "stats_potentially_stale": freshness["stats_potentially_stale"],
            "stale_stats_signals": freshness["stale_stats_signals"],
            "seq_scan": int(st.get("seq_scan") or 0),
            "idx_scan": int(st.get("idx_scan") or 0),
            "last_vacuum_at": last_vac.isoformat() if last_vac else None,
            "last_analyze_at": last_ana.isoformat() if last_ana else None,
        },
    }


def fetch_table_column_stats_section(
    cur: psycopg.Cursor[dict[str, Any]],
    rel: dict[str, Any],
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    schema_name = str(rel["schema_name"])
    table_name = str(rel["table_name"])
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
    return {**_table_header(rel), "column_stats": col_stats}


def inspect_single_table_with_cursor(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
    config: ServerConfig | None = None,
) -> dict[str, Any]:
    """Composite single-table inspection equal to the exact union of its 4 fine-grained sections."""
    rel = resolve_table_relation(cur, table_name=table_name, schema_name=schema_name)
    size_health = fetch_table_size_and_health_section(cur, rel, config=config)
    schema_sec = fetch_table_schema_section(cur, rel)
    indexes_sec = fetch_table_indexes_section(cur, rel, detail=detail)
    col_stats_sec = fetch_table_column_stats_section(cur, rel, detail=detail)
    return {
        **size_health,
        "columns": schema_sec["columns"],
        "indexes": indexes_sec["indexes"],
        "column_stats": col_stats_sec["column_stats"],
    }


def run_inspect_table(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    norm_schema, norm_table = parse_qualified_table_name(table_name, schema_name)
    with db.readonly_sandbox() as cur:
        info = inspect_single_table_with_cursor(
            cur,
            table_name=norm_table,
            schema_name=norm_schema,
            detail=detail,
            config=db.config,
        )
    return finalize_response(info, detail=detail, config=db.config)
