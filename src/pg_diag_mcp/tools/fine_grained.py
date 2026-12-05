"""Ablation Profile D: fine-grained unmerged tools strictly reusing Profile A internals.

Single-variable ablation guarantee:
Compared with Profile A (7 coarse-grained tools), Profile D changes ONLY tool granularity
(13 single-aspect tools) while preserving 100% identical capabilities and behavior:
  - Same underlying catalog/planner helpers and distilled `summarize_explain_json` (NEVER raw JSON)
  - Full `params`, `auto_sample`, `query_id`, virtual `hypopg` simulation, and rewrite equivalence/deltas
  - Same structured error envelopes and recursive `finalize_response` character budgets
  - Exact union property: the output of every Profile A tool equals the composition of its
    corresponding Profile D tool outputs.

Mapping from Profile A -> Profile D:
  1. `db_overview`       == `get_server_and_settings` U `get_database_metrics` U `list_tables_health`
  2. `find_slow_queries` == `find_slow_queries`
  3. `get_query_context` == `parse_query_targets` + `explain_query` + 4 `get_table_*` tools per table
  4. `explain_query`     == `explain_query`
  5. `inspect_table`     == `get_table_size_and_health` U `get_table_schema` U `get_table_indexes` U `get_table_column_stats`
  6. `simulate_indexes`  == `simulate_indexes`
  7. `compare_queries`   == `check_query_equivalence` U `compare_query_plans`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pg_diag_mcp.budget import finalize_response
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.models import ExplainMode, SlowQuerySortBy
from pg_diag_mcp.safety import (
    analyze_sql,
    bind_positional_params,
    ensure_read_only_select,
)
from pg_diag_mcp.tools.explain import run_explain_query
from pg_diag_mcp.tools.index_simulator import run_simulate_indexes
from pg_diag_mcp.tools.overview import (
    fetch_database_metrics_section,
    fetch_server_and_settings_section,
    fetch_tables_health_section,
)
from pg_diag_mcp.tools.query_comparator import (
    DEFAULT_FLOAT_ABS_TOL,
    DEFAULT_FLOAT_REL_TOL,
    compute_equivalence_on_cursor,
    compute_plans_delta_on_cursor,
)
from pg_diag_mcp.tools.query_context import resolve_query_targets_on_cursor
from pg_diag_mcp.tools.slow_queries import run_find_slow_queries
from pg_diag_mcp.tools.table_inspector import (
    fetch_table_column_stats_section,
    fetch_table_indexes_section,
    fetch_table_schema_section,
    fetch_table_size_and_health_section,
    parse_qualified_table_name,
    resolve_table_relation,
)

# --- Decomposition of `db_overview` (3 tools) ---


def fg_get_server_and_settings(
    db: DatabaseManager,
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        sec = fetch_server_and_settings_section(db, cur, detail=detail)
    return finalize_response(sec, detail=detail, config=db.config)


def fg_get_database_metrics(
    db: DatabaseManager,
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        sec = fetch_database_metrics_section(cur)
    return finalize_response(sec, detail=detail, config=db.config)


def fg_list_tables_health(
    db: DatabaseManager,
    *,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        sec = fetch_tables_health_section(db, cur, detail=detail)
    return finalize_response(sec, detail=detail, config=db.config, list_key="top_tables")


# --- Decomposition of `inspect_table` (4 tools) ---


def fg_get_table_schema(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    norm_schema, norm_table = parse_qualified_table_name(table_name, schema_name)
    with db.readonly_sandbox() as cur:
        rel = resolve_table_relation(cur, table_name=norm_table, schema_name=norm_schema)
        sec = fetch_table_schema_section(cur, rel)
    return finalize_response(sec, detail=detail, config=db.config, list_key="columns")


def fg_get_table_indexes(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    norm_schema, norm_table = parse_qualified_table_name(table_name, schema_name)
    with db.readonly_sandbox() as cur:
        rel = resolve_table_relation(cur, table_name=norm_table, schema_name=norm_schema)
        sec = fetch_table_indexes_section(cur, rel, detail=detail)
    return finalize_response(sec, detail=detail, config=db.config, list_key="indexes")


def fg_get_table_size_and_health(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    norm_schema, norm_table = parse_qualified_table_name(table_name, schema_name)
    with db.readonly_sandbox() as cur:
        rel = resolve_table_relation(cur, table_name=norm_table, schema_name=norm_schema)
        sec = fetch_table_size_and_health_section(cur, rel, config=db.config)
    return finalize_response(sec, detail=detail, config=db.config)


def fg_get_table_column_stats(
    db: DatabaseManager,
    *,
    table_name: str,
    schema_name: str = "public",
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    norm_schema, norm_table = parse_qualified_table_name(table_name, schema_name)
    with db.readonly_sandbox() as cur:
        rel = resolve_table_relation(cur, table_name=norm_table, schema_name=norm_schema)
        sec = fetch_table_column_stats_section(cur, rel, detail=detail)
    return finalize_response(sec, detail=detail, config=db.config, list_key="column_stats")


# --- Decomposition of `get_query_context` target extraction (1 tool) ---


def fg_parse_query_targets(
    db: DatabaseManager,
    *,
    sql: str | None = None,
    query_id: str | None = None,
    mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    with db.readonly_sandbox() as cur:
        _, _, _, info = resolve_query_targets_on_cursor(
            db,
            cur,
            sql=sql,
            query_id=query_id,
            mode=mode,
            params=params,
            auto_sample=auto_sample,
            detail=detail,
        )
    already_trunc = bool(info["sql_truncated"]) or bool(info["tables_capped"])
    payload = {k: v for k, v in info.items() if k not in {"full_normalized_sql", "tables_capped"}}
    return finalize_response(
        payload,
        detail=detail,
        config=db.config,
        list_key="target_tables",
        already_truncated=already_trunc,
    )


# --- Decomposition of `compare_queries` (2 tools) ---


def fg_check_query_equivalence(
    db: DatabaseManager,
    *,
    original_sql: str,
    rewritten_sql: str,
    params: Sequence[Any] | None = None,
    float_rel_tol: float = DEFAULT_FLOAT_REL_TOL,
    float_abs_tol: float = DEFAULT_FLOAT_ABS_TOL,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    orig_analyzed = analyze_sql(original_sql)
    rew_analyzed = analyze_sql(rewritten_sql)
    ensure_read_only_select(orig_analyzed, "check_query_equivalence")
    ensure_read_only_select(rew_analyzed, "check_query_equivalence")

    orig_bound, orig_params = bind_positional_params(
        orig_analyzed.normalized_sql, orig_analyzed.placeholders, params
    )
    rew_bound, rew_params = bind_positional_params(
        rew_analyzed.normalized_sql, rew_analyzed.placeholders, params
    )

    with db.readonly_sandbox(repeatable_read=True) as cur:
        eq_sec = compute_equivalence_on_cursor(
            cur,
            orig_bound=orig_bound,
            orig_params=orig_params,
            rew_bound=rew_bound,
            rew_params=rew_params,
            float_rel_tol=float_rel_tol,
            float_abs_tol=float_abs_tol,
        )
    return finalize_response(eq_sec, detail=detail, config=db.config)


def fg_compare_query_plans(
    db: DatabaseManager,
    *,
    original_sql: str,
    rewritten_sql: str,
    params: Sequence[Any] | None = None,
    detail: DetailLevel = "summary",
    run_warmup: bool = True,
) -> dict[str, Any]:
    orig_analyzed = analyze_sql(original_sql)
    rew_analyzed = analyze_sql(rewritten_sql)
    ensure_read_only_select(orig_analyzed, "compare_query_plans")
    ensure_read_only_select(rew_analyzed, "compare_query_plans")

    orig_bound, orig_params = bind_positional_params(
        orig_analyzed.normalized_sql, orig_analyzed.placeholders, params
    )
    rew_bound, rew_params = bind_positional_params(
        rew_analyzed.normalized_sql, rew_analyzed.placeholders, params
    )

    with db.readonly_sandbox(repeatable_read=True) as cur:
        plans_sec, sql_trunc = compute_plans_delta_on_cursor(
            db,
            cur,
            orig_normalized_sql=orig_analyzed.normalized_sql,
            orig_bound=orig_bound,
            orig_params=orig_params,
            rew_normalized_sql=rew_analyzed.normalized_sql,
            rew_bound=rew_bound,
            rew_params=rew_params,
            detail=detail,
            run_warmup=run_warmup,
        )
    return finalize_response(
        plans_sec,
        detail=detail,
        config=db.config,
        already_truncated=sql_trunc,
    )


# --- Atomic tools shared 1:1 with Profile A (3 tools) ---


def fg_find_slow_queries(
    db: DatabaseManager,
    *,
    sort_by: SlowQuerySortBy = "total_time",
    page_size: int = 10,
    cursor: str | None = None,
    min_calls: int = 1,
    include_system: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    return run_find_slow_queries(
        db,
        sort_by=sort_by,
        page_size=page_size,
        cursor=cursor,
        min_calls=min_calls,
        include_system=include_system,
        detail=detail,
    )


def fg_explain_query(
    db: DatabaseManager,
    *,
    sql: str | None = None,
    query_id: str | None = None,
    mode: ExplainMode = "estimate",
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    return run_explain_query(
        db,
        sql=sql,
        query_id=query_id,
        mode=mode,
        params=params,
        auto_sample=auto_sample,
        detail=detail,
    )


def fg_simulate_indexes(
    db: DatabaseManager,
    *,
    sql: str,
    index_ddls: Sequence[str],
    params: Sequence[Any] | None = None,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    return run_simulate_indexes(
        db,
        sql=sql,
        index_ddls=index_ddls,
        params=params,
        detail=detail,
    )
