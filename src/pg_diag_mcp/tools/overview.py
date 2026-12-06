"""Tool 1: `db_overview` — high-level database version, extensions, scale, and health signals."""

from __future__ import annotations

from typing import Any

import psycopg

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.tools.table_inspector import (
    assess_stats_freshness,
    measured_live_tuples_from_probe,
    preferred_dead_tuple_pct,
    probe_pgstattuple_approx,
)

_KEY_SETTINGS = (
    "shared_buffers",
    "work_mem",
    "effective_cache_size",
    "random_page_cost",
    "seq_page_cost",
    "max_parallel_workers_per_gather",
    "autovacuum",
    "jit",
    "default_statistics_target",
)

_KEY_EXTENSIONS = (
    "pg_stat_statements",
    "hypopg",
    "pgstattuple",
    "pg_trgm",
    "btree_gin",
    "btree_gist",
)

DEAD_TUP_ALERT_MIN_COUNT = 1_000
PGSTATTUPLE_DEAD_PCT_ALERT = 10.0
# Free space left behind once dead rows are vacuumed (pages emptied but not returned): the
# table's size no longer matches its live rows even though n_dead_tup is ~0.
PGSTATTUPLE_FREE_PCT_ALERT = 30.0


def _setting_display(row: dict[str, Any]) -> str:
    """PostgreSQL's own rendering (`1536MB`). Gluing `setting` to `unit` is wrong for block
    units: effective_cache_size = 196608 with unit `8kB` would read as "1966088kB"."""
    if row.get("display") is not None:
        return str(row["display"])
    unit = row.get("unit") or ""
    if unit and unit[0].isdigit():
        return f"{row['setting']} x {unit}"
    return f"{row['setting']}{unit}"


def fetch_server_and_settings_section(
    db: DatabaseManager,
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    version_num = db.get_server_version_num(cur)
    cur.execute("SELECT current_database() AS db_name, version() AS full_version")
    meta = cur.fetchone() or {}

    cur.execute(
        """
        SELECT extname, extversion
        FROM pg_extension
        ORDER BY extname
        """
    )
    installed_exts = {r["extname"]: r["extversion"] for r in cur.fetchall()}
    extension_status = {
        ext: {
            "installed": ext in installed_exts,
            "version": installed_exts.get(ext),
        }
        for ext in _KEY_EXTENSIONS
    }

    cur.execute(
        """
        SELECT name, setting, unit, current_setting(name) AS display
        FROM pg_settings
        WHERE name = ANY(%s)
        ORDER BY name
        """,
        (list(_KEY_SETTINGS),),
    )
    settings = {r["name"]: _setting_display(r) for r in cur.fetchall()}

    # Every planner (Query Tuning) setting that differs from PostgreSQL's built-in default, with
    # where it was set (`configuration file`, `database`, `user`, ...). A fixed key list cannot
    # show e.g. an `enable_*` switch left off at database level; this list is short (only
    # non-defaults) and factual: no judgement on whether a value is good.
    cur.execute(
        """
        SELECT name, setting, unit, source, current_setting(name) AS display
        FROM pg_settings
        WHERE category LIKE %s
          AND setting IS DISTINCT FROM boot_val
        ORDER BY name
        """,
        ("Query Tuning%",),
    )
    non_default_planner = {
        r["name"]: {"value": _setting_display(r), "source": r["source"]}
        for r in cur.fetchall()
    }

    out: dict[str, Any] = {
        "database": meta.get("db_name"),
        "pg_version_num": version_num,
        "pg_major_version": version_num // 10000 if version_num else None,
        "supports_generic_plan": version_num >= 160000,
        "extensions": extension_status,
        "planner_and_maintenance_settings": settings,
        "non_default_planner_settings": non_default_planner,
    }
    if detail == "full":
        out["full_version_banner"] = meta.get("full_version")
        out["all_installed_extensions"] = installed_exts
    return out


def fetch_database_metrics_section(
    cur: psycopg.Cursor[dict[str, Any]],
) -> dict[str, Any]:
    cur.execute(
        """
        SELECT
            pg_database_size(current_database()) AS db_bytes,
            pg_size_pretty(pg_database_size(current_database())) AS db_size_pretty,
            blks_hit,
            blks_read,
            CASE
                WHEN (blks_hit + blks_read) > 0
                THEN round((blks_hit::numeric * 100.0) / (blks_hit + blks_read), 2)
                ELSE NULL
            END AS cache_hit_pct,
            temp_files,
            temp_bytes,
            deadlocks
        FROM pg_stat_database
        WHERE datname = current_database()
        """
    )
    db_stats = cur.fetchone() or {}

    cur.execute(
        """
        SELECT count(*)::int AS unused_non_unique_indexes
        FROM pg_stat_user_indexes sui
        JOIN pg_index ix ON ix.indexrelid = sui.indexrelid
        WHERE sui.idx_scan = 0
          AND NOT ix.indisunique
          AND NOT ix.indisprimary
        """
    )
    unused_idx_row = cur.fetchone() or {"unused_non_unique_indexes": 0}

    return {
        "database_metrics": {
            "size_pretty": db_stats.get("db_size_pretty"),
            "size_bytes": db_stats.get("db_bytes"),
            "cache_hit_pct": float(db_stats["cache_hit_pct"])
            if db_stats.get("cache_hit_pct") is not None
            else None,
            "temp_files": db_stats.get("temp_files", 0),
            "temp_bytes": db_stats.get("temp_bytes", 0),
            "deadlocks": db_stats.get("deadlocks", 0),
            "unused_non_unique_indexes": unused_idx_row.get("unused_non_unique_indexes", 0),
        }
    }


def fetch_tables_health_section(
    db: DatabaseManager,
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    table_limit = 25 if detail == "full" else 10
    bloat_top_n = db.config.overview_bloat_top_n
    has_pgstattuple = db.has_extension(cur, "pgstattuple")

    cur.execute(
        """
        SELECT
            st.relid,
            st.schemaname,
            st.relname AS table_name,
            c.relkind,
            pg_total_relation_size(st.relid) AS total_bytes,
            pg_size_pretty(pg_total_relation_size(st.relid)) AS total_size,
            c.reltuples::bigint AS est_rows,
            c.relpages::bigint AS relpages,
            st.n_live_tup,
            st.n_dead_tup,
            CASE
                WHEN (st.n_live_tup + st.n_dead_tup) > 0
                THEN round((st.n_dead_tup::numeric * 100.0) / (st.n_live_tup + st.n_dead_tup), 2)
                ELSE 0.0
            END AS dead_tup_pct,
            st.n_mod_since_analyze,
            st.seq_scan,
            st.idx_scan,
            EXISTS (
                SELECT 1
                FROM pg_stats s
                WHERE s.schemaname = st.schemaname
                  AND s.tablename = st.relname
            ) AS has_pg_stats
        FROM pg_stat_user_tables st
        JOIN pg_class c ON c.oid = st.relid
        ORDER BY pg_total_relation_size(st.relid) DESC, st.schemaname ASC, st.relname ASC
        LIMIT %s
        """,
        (table_limit,),
    )
    raw_top_tables = cur.fetchall()

    # Also inspect any smaller tables outside `top_tables` that have dead tuples or stale/missing
    # stats signals (without relying on `last_analyze`, which is NULL for imported stats!).
    top_relids = [int(r["relid"]) for r in raw_top_tables if r.get("relid") is not None]
    extra_candidates: list[dict[str, Any]] = []
    cur.execute(
        """
        SELECT
            st.relid,
            st.schemaname,
            st.relname AS table_name,
            c.relkind,
            pg_total_relation_size(st.relid) AS total_bytes,
            pg_size_pretty(pg_total_relation_size(st.relid)) AS total_size,
            c.reltuples::bigint AS est_rows,
            c.relpages::bigint AS relpages,
            st.n_live_tup,
            st.n_dead_tup,
            st.n_mod_since_analyze,
            EXISTS (
                SELECT 1
                FROM pg_stats s
                WHERE s.schemaname = st.schemaname
                  AND s.tablename = st.relname
            ) AS has_pg_stats
        FROM pg_stat_user_tables st
        JOIN pg_class c ON c.oid = st.relid
        WHERE NOT (st.relid = ANY(%s))
          AND (
              st.n_dead_tup > 0
              OR st.n_mod_since_analyze >= 100
              OR (c.relpages > 0 AND NOT EXISTS (
                  SELECT 1 FROM pg_stats s
                  WHERE s.schemaname = st.schemaname AND s.tablename = st.relname
              ))
          )
        ORDER BY (st.n_dead_tup + st.n_mod_since_analyze) DESC
        LIMIT 10
        """,
        (top_relids,),
    )
    extra_candidates = cur.fetchall()

    formatted_top: list[dict[str, Any]] = []
    attention_items: list[dict[str, Any]] = []

    for idx, r in enumerate(raw_top_tables):
        t_label = (
            r["table_name"]
            if r["schemaname"] == "public"
            else f"{r['schemaname']}.{r['table_name']}"
        )
        dead_tup = int(r.get("n_dead_tup") or 0)
        live_tup = int(r.get("n_live_tup") or 0)
        mod_since = int(r.get("n_mod_since_analyze") or 0)
        est_rows = int(r.get("est_rows") or 0)
        relpages = int(r.get("relpages") or 0)
        has_stats = bool(r.get("has_pg_stats", True))
        relid = r.get("relid")
        relkind = str(r.get("relkind") or "r")

        # Only run pgstattuple_approx on the top N largest tables OR tables showing dead tuples
        should_probe_bloat = (idx < bloat_top_n) or (dead_tup > 0)
        pgstattuple_res: dict[str, Any] | None = None
        if should_probe_bloat and relid is not None:
            pgstattuple_res = probe_pgstattuple_approx(
                cur,
                relid=int(relid),
                relkind=relkind,
                has_pgstattuple=has_pgstattuple,
                config=db.config,
            )

        freshness = assess_stats_freshness(
            has_pg_stats=has_stats,
            planner_relpages=relpages,
            planner_est_rows=est_rows,
            n_live_tup=live_tup,
            n_dead_tup=dead_tup,
            n_mod_since_analyze=mod_since,
            measured_live_tuples=measured_live_tuples_from_probe(pgstattuple_res),
        )
        dead_pct, dead_pct_source = preferred_dead_tuple_pct(
            pgstattuple_res, n_live_tup=live_tup, n_dead_tup=dead_tup
        )

        entry: dict[str, Any] = {
            "table": t_label,
            "total_size": r["total_size"],
            "est_rows": est_rows,
            "n_live_tup": live_tup,
            "n_dead_tup": dead_tup,
            "dead_tup_pct": dead_pct,
            "dead_tup_pct_source": dead_pct_source,
            "n_mod_since_analyze": mod_since,
            "seq_scan": int(r.get("seq_scan") or 0),
            "idx_scan": int(r.get("idx_scan") or 0),
            "has_pg_stats": freshness["has_pg_stats"],
            "stats_potentially_stale": freshness["stats_potentially_stale"],
        }
        if pgstattuple_res is not None:
            entry["pgstattuple_approx"] = pgstattuple_res
        formatted_top.append(entry)

        measured_bloat_high = bool(
            pgstattuple_res
            and pgstattuple_res.get("ok") is True
            and float(pgstattuple_res.get("dead_tuple_pct") or 0.0) >= PGSTATTUPLE_DEAD_PCT_ALERT
        )
        measured_free_high = bool(
            pgstattuple_res
            and pgstattuple_res.get("ok") is True
            and float(pgstattuple_res.get("approx_free_space_pct") or 0.0)
            >= PGSTATTUPLE_FREE_PCT_ALERT
        )
        if (
            dead_tup >= DEAD_TUP_ALERT_MIN_COUNT
            or measured_bloat_high
            or measured_free_high
            or freshness["stats_potentially_stale"]
        ):
            reasons = list(freshness["stale_stats_signals"])
            if dead_tup >= DEAD_TUP_ALERT_MIN_COUNT or measured_bloat_high:
                reasons.append("elevated_dead_tuples")
            if measured_free_high:
                reasons.append("high_free_space")
            attention_items.append(
                {
                    "table": t_label,
                    "n_live_tup": live_tup,
                    "n_dead_tup": dead_tup,
                    "dead_tup_pct": dead_pct,
                    "n_mod_since_analyze": mod_since,
                    "planner_reltuples": est_rows,
                    "has_pg_stats": freshness["has_pg_stats"],
                    "reasons": reasons,
                    **(
                        {"pgstattuple_approx": pgstattuple_res}
                        if pgstattuple_res is not None
                        else {}
                    ),
                }
            )

    for r in extra_candidates:
        if len(attention_items) >= 10:
            break
        t_label = (
            r["table_name"]
            if r["schemaname"] == "public"
            else f"{r['schemaname']}.{r['table_name']}"
        )
        dead_tup = int(r.get("n_dead_tup") or 0)
        live_tup = int(r.get("n_live_tup") or 0)
        mod_since = int(r.get("n_mod_since_analyze") or 0)
        est_rows = int(r.get("est_rows") or 0)
        relpages = int(r.get("relpages") or 0)
        has_stats = bool(r.get("has_pg_stats", True))
        relid = r.get("relid")
        relkind = str(r.get("relkind") or "r")

        pgstattuple_res = None
        if dead_tup > 0 and relid is not None:
            pgstattuple_res = probe_pgstattuple_approx(
                cur,
                relid=int(relid),
                relkind=relkind,
                has_pgstattuple=has_pgstattuple,
                config=db.config,
            )

        freshness = assess_stats_freshness(
            has_pg_stats=has_stats,
            planner_relpages=relpages,
            planner_est_rows=est_rows,
            n_live_tup=live_tup,
            n_dead_tup=dead_tup,
            n_mod_since_analyze=mod_since,
            measured_live_tuples=measured_live_tuples_from_probe(pgstattuple_res),
        )
        dead_pct, dead_pct_source = preferred_dead_tuple_pct(
            pgstattuple_res, n_live_tup=live_tup, n_dead_tup=dead_tup
        )
        measured_bloat_high = bool(
            pgstattuple_res
            and pgstattuple_res.get("ok") is True
            and float(pgstattuple_res.get("dead_tuple_pct") or 0.0) >= PGSTATTUPLE_DEAD_PCT_ALERT
        )
        measured_free_high = bool(
            pgstattuple_res
            and pgstattuple_res.get("ok") is True
            and float(pgstattuple_res.get("approx_free_space_pct") or 0.0)
            >= PGSTATTUPLE_FREE_PCT_ALERT
        )
        if (
            dead_tup >= DEAD_TUP_ALERT_MIN_COUNT
            or measured_bloat_high
            or measured_free_high
            or freshness["stats_potentially_stale"]
        ):
            reasons = list(freshness["stale_stats_signals"])
            if dead_tup >= DEAD_TUP_ALERT_MIN_COUNT or measured_bloat_high:
                reasons.append("elevated_dead_tuples")
            if measured_free_high:
                reasons.append("high_free_space")
            attention_items.append(
                {
                    "table": t_label,
                    "n_live_tup": live_tup,
                    "n_dead_tup": dead_tup,
                    "dead_tup_pct": dead_pct,
                    "n_mod_since_analyze": mod_since,
                    "planner_reltuples": est_rows,
                    "has_pg_stats": freshness["has_pg_stats"],
                    "reasons": reasons,
                    **(
                        {"pgstattuple_approx": pgstattuple_res}
                        if pgstattuple_res is not None
                        else {}
                    ),
                }
            )

    return {
        "top_tables": formatted_top,
        "tables_needing_attention": attention_items[:10],
    }


def run_db_overview(
    db: DatabaseManager,
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        server_sec = fetch_server_and_settings_section(db, cur, detail=detail)
        metrics_sec = fetch_database_metrics_section(cur)
        tables_sec = fetch_tables_health_section(db, cur, detail=detail)

    payload: dict[str, Any] = {
        "database": server_sec["database"],
        "pg_version_num": server_sec["pg_version_num"],
        "pg_major_version": server_sec["pg_major_version"],
        "supports_generic_plan": server_sec["supports_generic_plan"],
        "extensions": server_sec["extensions"],
        **metrics_sec,
        "planner_and_maintenance_settings": server_sec["planner_and_maintenance_settings"],
        "non_default_planner_settings": server_sec["non_default_planner_settings"],
        **tables_sec,
    }
    if detail == "full":
        payload["full_version_banner"] = server_sec.get("full_version_banner")
        payload["all_installed_extensions"] = server_sec.get("all_installed_extensions")

    return finalize_response(payload, detail=detail, config=db.config, list_key="top_tables")
