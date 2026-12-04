"""Tool 1: `db_overview` — high-level database version, extensions, scale, and health signals."""

from __future__ import annotations

from typing import Any

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager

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


def run_db_overview(
    db: DatabaseManager,
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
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
            SELECT name, setting, unit
            FROM pg_settings
            WHERE name = ANY(%s)
            ORDER BY name
            """,
            (list(_KEY_SETTINGS),),
        )
        settings = {r["name"]: f"{r['setting']}{r['unit'] or ''}" for r in cur.fetchall()}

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

        table_limit = 25 if detail == "full" else 10
        cur.execute(
            """
            SELECT
                st.schemaname,
                st.relname AS table_name,
                pg_total_relation_size(st.relid) AS total_bytes,
                pg_size_pretty(pg_total_relation_size(st.relid)) AS total_size,
                c.reltuples::bigint AS est_rows,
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
                GREATEST(st.last_analyze, st.last_autoanalyze) AS last_analyzed_at
            FROM pg_stat_user_tables st
            JOIN pg_class c ON c.oid = st.relid
            ORDER BY pg_total_relation_size(st.relid) DESC
            LIMIT %s
            """,
            (table_limit,),
        )
        top_tables = cur.fetchall()

        # Factual health signals (observations from system views, not prescriptive guesses)
        cur.execute(
            """
            SELECT
                st.schemaname || '.' || st.relname AS table_name,
                st.n_live_tup,
                st.n_dead_tup,
                st.n_mod_since_analyze,
                c.reltuples::bigint AS planner_reltuples,
                GREATEST(st.last_analyze, st.last_autoanalyze) AS last_analyzed_at
            FROM pg_stat_user_tables st
            JOIN pg_class c ON c.oid = st.relid
            WHERE st.n_dead_tup > 10000
               OR (st.n_live_tup > 1000 AND st.n_mod_since_analyze > st.n_live_tup * 0.2)
               OR (st.n_live_tup > 1000 AND GREATEST(st.last_analyze, st.last_autoanalyze) IS NULL)
            ORDER BY (st.n_dead_tup + st.n_mod_since_analyze) DESC
            LIMIT 10
            """
        )
        table_health_alerts = cur.fetchall()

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

    payload: dict[str, Any] = {
        "database": meta.get("db_name"),
        "pg_version_num": version_num,
        "pg_major_version": version_num // 10000 if version_num else None,
        "supports_generic_plan": version_num >= 160000,
        "extensions": extension_status,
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
        },
        "planner_and_maintenance_settings": settings,
        "top_tables": [
            {
                "table": (
                    r["table_name"]
                    if r["schemaname"] == "public"
                    else f"{r['schemaname']}.{r['table_name']}"
                ),
                "total_size": r["total_size"],
                "est_rows": int(r["est_rows"]),
                "n_live_tup": int(r["n_live_tup"]),
                "n_dead_tup": int(r["n_dead_tup"]),
                "dead_tup_pct": float(r["dead_tup_pct"]),
                "n_mod_since_analyze": int(r["n_mod_since_analyze"]),
                "seq_scan": int(r["seq_scan"]),
                "idx_scan": int(r["idx_scan"] or 0),
                "last_analyzed_at": (
                    r["last_analyzed_at"].isoformat() if r.get("last_analyzed_at") else None
                ),
            }
            for r in top_tables
        ],
        "tables_needing_attention": [
            {
                "table": r["table_name"],
                "n_live_tup": int(r["n_live_tup"]),
                "n_dead_tup": int(r["n_dead_tup"]),
                "n_mod_since_analyze": int(r["n_mod_since_analyze"]),
                "planner_reltuples": int(r["planner_reltuples"]),
                "last_analyzed_at": (
                    r["last_analyzed_at"].isoformat() if r.get("last_analyzed_at") else None
                ),
            }
            for r in table_health_alerts
        ],
    }
    if detail == "full":
        payload["full_version_banner"] = meta.get("full_version")
        payload["all_installed_extensions"] = installed_exts

    return finalize_response(payload, detail=detail, config=db.config, list_key="top_tables")
