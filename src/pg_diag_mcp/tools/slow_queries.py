"""Tool 2: `find_slow_queries` — paginated slow queries from `pg_stat_statements`."""

from __future__ import annotations

import re
from typing import Any

from pg_diag_mcp.budget import (
    decode_cursor,
    encode_cursor,
    finalize_response,
    truncate_sql,
)
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.models import SlowQuerySortBy

_ORDER_EXPR: dict[str, str] = {
    "total_time": "total_exec_time DESC, queryid ASC",
    "mean_time": "mean_exec_time DESC, queryid ASC",
    "shared_blks_read": "shared_blks_read DESC, queryid ASC",
    "total_buffers": "(shared_blks_hit + shared_blks_read) DESC, queryid ASC",
}

_PLACEHOLDER_HINT_RE = re.compile(r"(?<![A-Za-z0-9_$])\$\d+\b")


def run_find_slow_queries(
    db: DatabaseManager,
    *,
    sort_by: SlowQuerySortBy = "total_time",
    page_size: int = 10,
    cursor: str | None = None,
    min_calls: int = 1,
    include_system: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    if sort_by not in _ORDER_EXPR:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INPUT,
            message=f"Unsupported sort_by={sort_by!r}.",
            hint=f"Valid sort_by options: {', '.join(sorted(_ORDER_EXPR))}.",
            next_action="Retry find_slow_queries with sort_by='total_time' or 'mean_time'.",
        )

    effective_page_size = max(1, min(page_size, 100 if db.config.disable_truncation else 25))
    offset = 0
    if cursor is not None:
        state = decode_cursor(cursor)
        if state.get("sort_by") != sort_by:
            raise DiagnosticToolError(
                error_code=ErrorCode.INVALID_CURSOR,
                message="Cursor sort_by does not match current sort_by parameter.",
                hint="Changing sort_by invalidates pagination cursors from a previous sort order.",
                next_action="Call find_slow_queries with cursor=None when changing sort_by.",
            )
        offset = max(0, int(state.get("offset", 0)))

    with db.readonly_sandbox() as cur:
        if not db.has_extension(cur, "pg_stat_statements"):
            raise DiagnosticToolError(
                error_code=ErrorCode.EXT_MISSING_PG_STAT_STATEMENTS,
                message="Extension 'pg_stat_statements' is not enabled in this database.",
                hint=(
                    "Add shared_preload_libraries='pg_stat_statements' to postgresql.conf, "
                    "restart PostgreSQL, and execute CREATE EXTENSION pg_stat_statements."
                ),
                next_action=(
                    "Degrade in strict priority order: (1) use SQL provided directly by the user "
                    "with `get_query_context(sql=...)` or `explain_query(sql=...)`; (2) check "
                    "`auto_explain` or slow query logs (`log_min_duration_statement`); (3) sample "
                    "`pg_stat_activity` as a last resort (note limitations: instantaneous snapshot "
                    "misses historical completed slow queries and cumulative high-frequency queries, "
                    "truncates SQL at `track_activity_query_size`, and requires `pg_read_all_stats` "
                    "to read other roles' query texts)."
                ),
            )

        # include_system=False also hides statements issued by the diagnostic role itself
        # (EXPLAIN ANALYZE / compare_queries executions by mcp_readonly), so the agent's own
        # probing never pollutes the workload ranking it is trying to diagnose. How many were
        # hidden is reported, because a deployment may share one role with the application.
        own_role_clause = "AND userid = (SELECT oid FROM pg_roles WHERE rolname = current_user)"
        text_filter = """
              AND query NOT ILIKE '%%pg_stat_statements%%'
              AND query NOT ILIKE '%%pg_catalog%%'
              AND query NOT ILIKE '%%hypopg%%'
              AND query !~* '^\\s*(BEGIN|COMMIT|ROLLBACK|SET\\s|SHOW\\s|EXPLAIN\\s|PREPARE\\s|EXECUTE\\s|DEALLOCATE\\s|CREATE\\s|ALTER\\s|DROP\\s|TRUNCATE\\s|VACUUM\\s|ANALYZE\\s|COPY\\s)'
            """
        system_filter = (
            ""
            if include_system
            else "\n              AND userid <> (SELECT oid FROM pg_roles WHERE rolname = current_user)"
            + text_filter
        )

        hidden_own_role = 0
        hidden_ms = 0.0
        visible_statements = 0
        if not include_system:
            own = own_role_clause.removeprefix("AND ")
            cur.execute(
                f"""
                SELECT
                    count(*) FILTER (WHERE {own}) AS hidden_statements,
                    coalesce(sum(total_exec_time) FILTER (WHERE {own}), 0)::float8 AS hidden_ms,
                    count(*) FILTER (WHERE NOT ({own})) AS visible_statements
                FROM pg_stat_statements
                WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
                  AND calls >= %s
                  AND queryid IS NOT NULL
                  {text_filter}
                """,
                (max(1, min_calls),),
            )
            hidden_row = cur.fetchone() or {}
            hidden_own_role = int(hidden_row.get("hidden_statements") or 0)
            hidden_ms = float(hidden_row.get("hidden_ms") or 0.0)
            visible_statements = int(hidden_row.get("visible_statements") or 0)

        # Fetch page_size + 1 to detect whether another page exists
        order_sql = _ORDER_EXPR[sort_by]
        cur.execute(
            f"""
            SELECT
                queryid::text AS query_id,
                calls,
                round(total_exec_time::numeric, 3) AS total_exec_time_ms,
                round(mean_exec_time::numeric, 3) AS mean_exec_time_ms,
                round(max_exec_time::numeric, 3) AS max_exec_time_ms,
                rows AS total_rows,
                shared_blks_hit,
                shared_blks_read,
                (shared_blks_hit + shared_blks_read) AS total_shared_buffers,
                temp_blks_written,
                query
            FROM pg_stat_statements
            WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
              AND calls >= %s
              AND queryid IS NOT NULL
              {system_filter}
            ORDER BY {order_sql}
            LIMIT %s OFFSET %s
            """,
            (max(1, min_calls), effective_page_size + 1, offset),
        )
        rows = cur.fetchall()

    has_more = len(rows) > effective_page_size
    page_rows = rows[:effective_page_size]

    any_sql_truncated = False
    formatted_queries: list[dict[str, Any]] = []
    for r in page_rows:
        raw_q = str(r["query"] or "")
        short_q, was_trunc = truncate_sql(
            raw_q,
            detail=detail,
            disable_truncation=db.config.disable_truncation,
        )
        any_sql_truncated = any_sql_truncated or was_trunc
        calls = max(1, int(r["calls"]))
        entry: dict[str, Any] = {
            "query_id": str(r["query_id"]),
            "calls": int(r["calls"]),
            "total_time_ms": float(r["total_exec_time_ms"]),
            "mean_time_ms": float(r["mean_exec_time_ms"]),
            "rows_per_call": round(int(r["total_rows"]) / calls, 2),
            "total_shared_buffers": int(r["total_shared_buffers"]),
            "mean_shared_buffers": round(int(r["total_shared_buffers"]) / calls, 1),
            "shared_blks_read": int(r["shared_blks_read"]),
            "has_placeholders": bool(_PLACEHOLDER_HINT_RE.search(raw_q)),
            "sql": short_q,
            "sql_truncated": was_trunc,
        }
        if detail == "full":
            entry["max_time_ms"] = float(r["max_exec_time_ms"])
            entry["shared_blks_hit"] = int(r["shared_blks_hit"])
            entry["temp_blks_written"] = int(r["temp_blks_written"])
        formatted_queries.append(entry)

    next_cur = (
        encode_cursor({"sort_by": sort_by, "offset": offset + len(formatted_queries)})
        if has_more
        else None
    )

    def _build_cursor(kept_count: int) -> str:
        return encode_cursor({"sort_by": sort_by, "offset": offset + kept_count})

    payload: dict[str, Any] = {
        "sort_by": sort_by,
        "offset": offset,
        "returned_count": len(formatted_queries),
        "queries": formatted_queries,
    }
    if not include_system:
        payload["hidden_own_role_statements"] = hidden_own_role
        payload["hidden_own_role_total_time_ms"] = round(hidden_ms, 3)
        # Warn only when NOTHING from any other role is visible. A time comparison is not
        # usable: compare_queries' result-fingerprint wrapper re-executes the (slow) original
        # under this role with its own queryid, so a few comparisons would out-weigh a
        # low-frequency workload and trigger a false alarm that steers the agent to
        # include_system=True, i.e. into its own executions.
        if hidden_own_role and visible_statements == 0:
            payload["hidden_own_role_note"] = (
                f"No statements from other database roles are recorded, but {hidden_own_role} "
                "statement(s) executed by the current role are hidden. The application probably "
                "shares this role: retry with include_system=True."
            )
    return finalize_response(
        payload,
        detail=detail,
        config=db.config,
        list_key="queries",
        cursor_builder=_build_cursor,
        already_truncated=has_more or any_sql_truncated,
        next_cursor=next_cur,
    )
