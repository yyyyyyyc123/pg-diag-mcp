"""Tool 6: `simulate_indexes` — zero-disk What-If index simulation powered by `hypopg`.

Important connection invariant:
`hypopg` stores virtual index definitions in backend-local memory (`TopMemoryContext`).
Therefore `hypopg_reset()`, baseline `EXPLAIN`, `hypopg_create_index()`, post-simulation
`EXPLAIN`, and cleanup `hypopg_reset()` MUST execute on the exact same pooled database
connection (`with db.readonly_sandbox() as cur:`).

At most 3 candidate indexes (`MAX_CANDIDATE_INDEXES = 3`) are accepted per simulation,
matching the benchmark cap, and estimated index byte sizes are tracked explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pg_diag_mcp.budget import finalize_response, truncate_sql
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.models import MAX_RECOMMENDED_INDEXES
from pg_diag_mcp.plan_analyzer import summarize_explain_json
from pg_diag_mcp.safety import (
    analyze_sql,
    bind_positional_params,
    ensure_explainable,
    index_ddl_names,
    validate_index_ddl,
)
from pg_diag_mcp.tools.table_inspector import assess_stats_freshness

MAX_CANDIDATE_INDEXES = MAX_RECOMMENDED_INDEXES  # 3 indexes max per task/call


def _run_cost_explain(
    cur: Any,
    *,
    normalized_sql: str,
    placeholders: list[int],
    params: Sequence[Any] | None,
    version_num: int,
    detail: DetailLevel,
) -> tuple[dict[str, Any], str]:
    """Run planner-only EXPLAIN (either concrete/bound or GENERIC_PLAN) and summarize."""
    has_placeholders = len(placeholders) > 0
    has_params = bool(
        params is not None and (not has_placeholders or len(params) >= max(placeholders))
    )

    if has_placeholders and not has_params:
        if version_num < 160000:
            raise DiagnosticToolError(
                error_code=ErrorCode.PG_VERSION_UNSUPPORTED_GENERIC_PLAN,
                message="Cannot simulate indexes on '$n' placeholders without `params` on PostgreSQL < 16.",
                hint="PostgreSQL < 16 does not support EXPLAIN (GENERIC_PLAN).",
                next_action="Pass concrete parameter values in `params=[...]` when calling simulate_indexes.",
            )
        cur.execute(f"EXPLAIN (GENERIC_PLAN, COSTS, SETTINGS, FORMAT JSON) {normalized_sql}")
        plan_mode = "generic"
    else:
        bound_sql, param_dict = bind_positional_params(normalized_sql, placeholders, params)
        if param_dict is not None:
            cur.execute(f"EXPLAIN (COSTS, SETTINGS, FORMAT JSON) {bound_sql}", param_dict)
        else:
            cur.execute(f"EXPLAIN (COSTS, SETTINGS, FORMAT JSON) {bound_sql}")
        plan_mode = "estimate"

    row = cur.fetchone()
    if not row:
        raise DiagnosticToolError(
            error_code=ErrorCode.DB_EXECUTION_ERROR,
            message="Empty EXPLAIN response during hypothetical index simulation.",
            hint="Verify SQL validity before calling simulate_indexes.",
            next_action="Run explain_query first to confirm the baseline query parses cleanly.",
        )
    return summarize_explain_json(row["QUERY PLAN"], mode=plan_mode, detail=detail), plan_mode


_RELKIND_NAMES = {
    "r": "table", "i": "index", "I": "partitioned index", "S": "sequence", "v": "view",
    "m": "materialized view", "c": "composite type", "f": "foreign table", "p": "partitioned table",
}


def _ensure_index_name_is_free(cur: Any, ddl: str) -> None:
    """hypopg names its virtual indexes itself, so a candidate whose explicit name is already
    taken in the table's schema simulates fine but fails (or, with IF NOT EXISTS, silently
    does nothing) when the DDL is really executed. Report that like PostgreSQL would."""
    index_name, schema, table, if_not_exists = index_ddl_names(ddl)
    if index_name is None or table is None:
        return
    qualified = ".".join(
        '"' + part.replace('"', '""') + '"' for part in ([schema] if schema else []) + [table]
    )
    cur.execute(
        """
        SELECT c.relkind, n.nspname, i.indisvalid
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN pg_index i ON i.indexrelid = c.oid
        WHERE c.relname = %s
          AND c.relnamespace = (SELECT relnamespace FROM pg_class WHERE oid = to_regclass(%s))
        """,
        (index_name, qualified),
    )
    row = cur.fetchone()
    if not row:
        return
    kind = _RELKIND_NAMES.get(row["relkind"], "relation")
    state = ""
    if row["relkind"] in ("i", "I"):
        state = " (valid)" if row["indisvalid"] else " (INVALID: not used by the planner)"
    effect = (
        "IF NOT EXISTS would make it create nothing"
        if if_not_exists
        else f'executing it would fail with: relation "{index_name}" already exists'
    )
    raise DiagnosticToolError(
        error_code=ErrorCode.INVALID_INDEX_DDL,
        message=(
            f"A {kind} named {index_name!r} already exists in schema {row['nspname']!r}{state}; "
            f"{effect}. hypopg ignores index names, so the simulation would not show this."
        ),
        hint=(
            "A CREATE INDEX fix is executed as written. To create a new index use an unused name "
            "or omit the name; an existing index is rebuilt with REINDEX INDEX "
            "(fix_type='maintenance'), not with CREATE INDEX."
        ),
        next_action="Rename or drop the explicit index name and call simulate_indexes again.",
    )


def _referenced_table_stats(cur: Any, tables: Sequence[Any]) -> list[dict[str, Any]]:
    """Statistics state of the query's tables, from the same signals inspect_table reports
    (pg_stats presence, n_mod_since_analyze ratio; the pgstattuple divergence signal is not
    measured here). Names that do not resolve to a table (CTEs, typos) are skipped."""
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for ref in tables:
        cur.execute(
            """
            SELECT c.oid, n.nspname, c.relname, c.relpages, c.reltuples,
                   COALESCE(s.n_live_tup, 0) AS n_live_tup,
                   COALESCE(s.n_dead_tup, 0) AS n_dead_tup,
                   COALESCE(s.n_mod_since_analyze, 0) AS n_mod_since_analyze,
                   EXISTS (SELECT 1 FROM pg_stats ps
                           WHERE ps.schemaname = n.nspname AND ps.tablename = c.relname) AS has_pg_stats
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
            WHERE c.oid = to_regclass(%s) AND c.relkind IN ('r', 'p', 'm')
            """,
            (ref.qualified_name,),
        )
        row = cur.fetchone()
        if not row or int(row["oid"]) in seen:
            continue
        seen.add(int(row["oid"]))
        freshness = assess_stats_freshness(
            has_pg_stats=bool(row["has_pg_stats"]),
            planner_relpages=int(row["relpages"] or 0),
            planner_est_rows=int(row["reltuples"] or 0),
            n_live_tup=int(row["n_live_tup"]),
            n_dead_tup=int(row["n_dead_tup"]),
            n_mod_since_analyze=int(row["n_mod_since_analyze"]),
        )
        out.append(
            {
                "table": f"{row['nspname']}.{row['relname']}",
                "planner_est_rows": int(row["reltuples"] or 0),
                "has_pg_stats": freshness["has_pg_stats"],
                "n_mod_since_analyze": int(row["n_mod_since_analyze"]),
                "mod_since_analyze_pct": freshness["mod_since_analyze_pct"],
                "stats_potentially_stale": freshness["stats_potentially_stale"],
                "stale_stats_signals": freshness["stale_stats_signals"],
            }
        )
    return out


def run_simulate_indexes(
    db: DatabaseManager,
    *,
    sql: str,
    index_ddls: Sequence[str],
    params: Sequence[Any] | None = None,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    if not index_ddls:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INPUT,
            message="`index_ddls` must contain at least 1 candidate CREATE INDEX statement.",
            hint=f"Propose 1 to {MAX_CANDIDATE_INDEXES} candidate indexes to evaluate virtually via hypopg.",
            next_action="Pass e.g. index_ddls=['CREATE INDEX ON orders (user_id, created_at DESC)'].",
        )
    if len(index_ddls) > MAX_CANDIDATE_INDEXES:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INPUT,
            message=(
                f"Too many candidate indexes ({len(index_ddls)}); at most "
                f"{MAX_CANDIDATE_INDEXES} indexes are allowed."
            ),
            hint="Index recommendations are capped at 3 per query and index byte size is scored.",
            next_action=f"Select at most {MAX_CANDIDATE_INDEXES} high-impact CREATE INDEX statements.",
        )

    analyzed = analyze_sql(sql)
    ensure_explainable(analyzed)
    validated_ddls = [validate_index_ddl(d) for d in index_ddls]

    # Single `readonly_sandbox()` block guarantees ONE backend connection for the entire
    # hypopg lifecycle (reset -> baseline EXPLAIN -> create virtual indexes -> after EXPLAIN -> reset).
    with db.readonly_sandbox() as cur:
        if not db.has_extension(cur, "hypopg"):
            raise DiagnosticToolError(
                error_code=ErrorCode.EXT_MISSING_HYPOPG,
                message="Extension 'hypopg' is not installed in this database.",
                hint="Install postgresql-17-hypopg and run CREATE EXTENSION hypopg to enable virtual indexes.",
                next_action=(
                    "Rely on inspect_table + explain_query to verify column selectivity and index "
                    "ordering manually before submitting your CREATE INDEX fix."
                ),
            )

        for ddl in index_ddls:
            _ensure_index_name_is_free(cur, ddl)
        table_stats = _referenced_table_stats(cur, analyzed.referenced_tables)
        version_num = db.get_server_version_num(cur)
        cur.execute("SELECT hypopg_reset()")
        try:
            before_plan, plan_mode = _run_cost_explain(
                cur,
                normalized_sql=analyzed.normalized_sql,
                placeholders=analyzed.placeholders,
                params=params,
                version_num=version_num,
                detail=detail,
            )

            created_hypo: list[dict[str, Any]] = []
            for ddl in validated_ddls:
                # Passed strictly as a text parameter to hypopg_create_index(%s); DDL is NEVER executed!
                cur.execute(
                    """
                    SELECT
                        h.indexrelid,
                        h.indexname,
                        pg_size_pretty(hypopg_relation_size(h.indexrelid)) AS est_size,
                        hypopg_relation_size(h.indexrelid) AS est_bytes
                    FROM hypopg_create_index(%s) AS h
                    """,
                    (ddl,),
                )
                h_rows = cur.fetchall()
                if not h_rows:
                    raise DiagnosticToolError(
                        error_code=ErrorCode.INVALID_INDEX_DDL,
                        message=f"hypopg could not create virtual index for: {ddl}",
                        hint="Verify table name, column names, and supported index access method (btree/hash/brin).",
                        next_action="Check exact column names/types with inspect_table and adjust the index DDL.",
                    )
                for hr in h_rows:
                    created_hypo.append(
                        {
                            "ddl": ddl,
                            "hypo_index_name": str(hr["indexname"]),
                            "estimated_size": hr["est_size"],
                            "estimated_bytes": int(hr["est_bytes"]),
                        }
                    )

            after_plan, _ = _run_cost_explain(
                cur,
                normalized_sql=analyzed.normalized_sql,
                placeholders=analyzed.placeholders,
                params=params,
                version_num=version_num,
                detail=detail,
            )
        finally:
            try:
                cur.execute("SELECT hypopg_reset()")
            except Exception:
                pass

    after_used_set = set(after_plan.get("used_indexes", []))
    for item in created_hypo:
        item["chosen_by_planner"] = item["hypo_index_name"] in after_used_set

    total_proposed_bytes = sum(int(i["estimated_bytes"]) for i in created_hypo)
    chosen_index_bytes = sum(
        int(i["estimated_bytes"]) for i in created_hypo if i["chosen_by_planner"]
    )

    before_cost = float(before_plan["summary_metrics"]["total_cost"])
    after_cost = float(after_plan["summary_metrics"]["total_cost"])
    cost_delta = round(after_cost - before_cost, 2)
    cost_reduction_pct = (
        round(((before_cost - after_cost) / before_cost) * 100.0, 2) if before_cost > 0 else 0.0
    )

    display_sql, sql_trunc = truncate_sql(
        analyzed.normalized_sql,
        detail=detail,
        disable_truncation=db.config.disable_truncation,
    )

    payload: dict[str, Any] = {
        "sql": display_sql,
        "sql_truncated": sql_trunc,
        "plan_mode": plan_mode,
        "cost_comparison": {
            "before_total_cost": before_cost,
            "after_total_cost": after_cost,
            "cost_delta": cost_delta,
            "cost_reduction_pct": cost_reduction_pct,
            "any_hypothetical_index_used": any(i["chosen_by_planner"] for i in created_hypo),
            "total_proposed_index_bytes": total_proposed_bytes,
            "chosen_index_bytes": chosen_index_bytes,
        },
        "candidate_indexes": created_hypo,
        # What the cost numbers rest on (facts only, identical in Profiles A-D): planner cost
        # estimates, computed with the planner settings and table statistics listed here.
        "estimate_basis": {
            "planner_cost_estimate_only": True,
            "planner_settings": before_plan.get("planner_settings", {}),
            "referenced_tables": table_stats,
        },
        "before_plan": {
            "root_node_type": before_plan["summary_metrics"]["root_node_type"],
            "used_indexes": before_plan["used_indexes"],
            "large_seq_scans": before_plan["large_seq_scans"],
            "compact_tree": before_plan["compact_tree"],
        },
        "after_plan": {
            "root_node_type": after_plan["summary_metrics"]["root_node_type"],
            "used_indexes": after_plan["used_indexes"],
            "large_seq_scans": after_plan["large_seq_scans"],
            "compact_tree": after_plan["compact_tree"],
        },
    }
    return finalize_response(
        payload,
        detail=detail,
        config=db.config,
        already_truncated=sql_trunc,
    )
