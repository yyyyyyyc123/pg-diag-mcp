"""Tool 4: `explain_query` — generic, estimated, or analyzed EXPLAIN + deterministic `auto_sample`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import psycopg

from pg_diag_mcp.auto_sampler import (
    extract_plan_signature,
    map_placeholders_to_columns,
    sample_params_from_pg_stats,
)
from pg_diag_mcp.budget import finalize_response, truncate_sql
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.models import ExplainMode
from pg_diag_mcp.plan_analyzer import summarize_explain_json
from pg_diag_mcp.safety import (
    StatementKind,
    analyze_sql,
    bind_positional_params,
    ensure_explainable,
)


def resolve_sql_input(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    sql: str | None,
    query_id: str | None,
) -> str:
    if sql and sql.strip():
        return sql.strip()
    if query_id is not None and str(query_id).strip():
        return DatabaseManager.lookup_sql_by_query_id(cur, str(query_id))
    raise DiagnosticToolError(
        error_code=ErrorCode.INVALID_INPUT,
        message="Provide either `sql` or `query_id`.",
        hint="Tools inspecting a query require a SQL string or a `query_id` from find_slow_queries.",
        next_action="Pass `sql='SELECT ...'` or call find_slow_queries first to obtain a `query_id`.",
    )


def _run_raw_explain(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    normalized_sql: str,
    placeholders: list[int],
    mode: ExplainMode,
    params: Sequence[Any] | None,
    version_num: int,
    detail: DetailLevel,
) -> Any:
    """Execute EXPLAIN and return the raw PostgreSQL JSON document."""
    if mode == "generic":
        if version_num < 160000:
            raise DiagnosticToolError(
                error_code=ErrorCode.PG_VERSION_UNSUPPORTED_GENERIC_PLAN,
                message=(
                    f"PostgreSQL {version_num // 10000} does not support EXPLAIN (GENERIC_PLAN) "
                    "(requires PostgreSQL 16+)."
                ),
                hint=(
                    "On PostgreSQL < 16, '$1, $2' placeholders cannot be planned generically "
                    "without concrete parameter values."
                ),
                next_action=(
                    "Call explain_query with auto_sample=True (if parameters map to columns) or "
                    "inspect_table and supply concrete values via params=[...]."
                ),
            )
        explain_opts = (
            "GENERIC_PLAN, BUFFERS, VERBOSE, SETTINGS, FORMAT JSON"
            if detail == "full"
            else "GENERIC_PLAN, BUFFERS, SETTINGS, FORMAT JSON"
        )
        cur.execute(f"EXPLAIN ({explain_opts}) {normalized_sql}")
    else:
        if placeholders and (params is None or len(params) < max(placeholders)):
            if version_num < 160000:
                raise DiagnosticToolError(
                    error_code=ErrorCode.PG_VERSION_UNSUPPORTED_GENERIC_PLAN,
                    message=(
                        f"Query contains placeholders ({', '.join(f'${k}' for k in placeholders)}) "
                        f"without params on PostgreSQL {version_num // 10000} (< 16)."
                    ),
                    hint=(
                        "PostgreSQL < 16 cannot generate a generic plan for '$n' placeholders, and "
                        f"mode={mode!r} requires concrete parameter values."
                    ),
                    next_action=(
                        "Retry explain_query with auto_sample=True, or inspect_table and pass `params=[...]`."
                    ),
                )
            bind_positional_params(normalized_sql, placeholders, params)

        bound_sql, param_dict = bind_positional_params(normalized_sql, placeholders, params)
        if mode == "estimate":
            explain_opts = (
                "COSTS, BUFFERS, VERBOSE, SETTINGS, FORMAT JSON"
                if detail == "full"
                else "COSTS, BUFFERS, SETTINGS, FORMAT JSON"
            )
        else:
            explain_opts = (
                "ANALYZE, BUFFERS, VERBOSE, SETTINGS, FORMAT JSON"
                if detail == "full"
                else "ANALYZE, BUFFERS, SETTINGS, FORMAT JSON"
            )
        if param_dict is not None:
            cur.execute(f"EXPLAIN ({explain_opts}) {bound_sql}", param_dict)
        else:
            cur.execute(f"EXPLAIN ({explain_opts}) {bound_sql}")

    row = cur.fetchone()
    if not row:
        raise DiagnosticToolError(
            error_code=ErrorCode.DB_EXECUTION_ERROR,
            message="PostgreSQL returned an empty EXPLAIN result.",
            hint="Verify the query is a valid SELECT or DML statement.",
            next_action="Inspect query syntax and retry.",
        )
    return row["QUERY PLAN"]


def _format_sig_brief(sig: list[tuple[str, str, str, str]]) -> str:
    parts: list[str] = []
    for node_type, rel, idx, _ in sig[:5]:
        if idx and rel:
            parts.append(f"{node_type}({rel} via {idx})")
        elif rel:
            parts.append(f"{node_type}({rel})")
        else:
            parts.append(node_type)
    if len(sig) > 5:
        parts.append("...")
    return " -> ".join(parts)


def execute_explain_on_cursor(
    db: DatabaseManager,
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    raw_sql: str,
    mode: ExplainMode,
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    """Core explain execution shared by `explain_query` and `get_query_context`."""
    if mode not in {"generic", "estimate", "analyze"}:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INPUT,
            message=f"Unsupported explain mode={mode!r}; choose 'generic', 'estimate', or 'analyze'.",
            hint=(
                "Use 'generic' for '$n' parameterized queries on PG16+, 'estimate' for fast "
                "planner-only cost inspection, or 'analyze' for actual runtime & BUFFERS metrics."
            ),
            next_action="Retry explain_query with mode='generic', 'estimate', or 'analyze'.",
        )

    analyzed = analyze_sql(raw_sql)
    ensure_explainable(analyzed)
    version_num = db.get_server_version_num(cur)

    display_sql, sql_was_truncated = truncate_sql(
        analyzed.normalized_sql,
        detail=detail,
        disable_truncation=db.config.disable_truncation,
    )

    # Deterministic pg_stats auto_sample branch when `$n` placeholders exist and caller gave no `params`
    if auto_sample and analyzed.placeholders and params is None:
        mapping = map_placeholders_to_columns(analyzed.normalized_sql, analyzed.placeholders)
        sampled = sample_params_from_pg_stats(cur, mapping) if mapping.mappable else None

        if not mapping.mappable or sampled is None or not sampled.mappable:
            fallback_reason = (
                sampled.fallback_reason
                if (sampled is not None and sampled.fallback_reason)
                else mapping.fallback_reason
            )
            generic_doc = _run_raw_explain(
                cur,
                normalized_sql=analyzed.normalized_sql,
                placeholders=analyzed.placeholders,
                mode="generic",
                params=None,
                version_num=version_num,
                detail=detail,
            )
            generic_summary = summarize_explain_json(generic_doc, mode="generic", detail=detail)
            return {
                "sql": display_sql,
                "sql_truncated": sql_was_truncated,
                "statement_kind": str(analyzed.kind),
                "placeholders": [f"${k}" for k in analyzed.placeholders],
                "sampling": "fallback_generic",
                "fallback_reason": fallback_reason,
                "plan": generic_summary,
            }

        # Concrete sample mode: preserve 'analyze' if requested, else 'estimate'
        sample_mode: ExplainMode = "analyze" if mode == "analyze" else "estimate"
        high_params = sampled.high_freq_params or []
        low_params = sampled.low_freq_params or []

        high_doc = _run_raw_explain(
            cur,
            normalized_sql=analyzed.normalized_sql,
            placeholders=analyzed.placeholders,
            mode=sample_mode,
            params=high_params,
            version_num=version_num,
            detail=detail,
        )
        high_summary = summarize_explain_json(high_doc, mode=sample_mode, detail=detail)
        sig_high = extract_plan_signature(high_doc)

        if low_params == high_params:
            low_doc = high_doc
            low_summary = high_summary
            sig_low = sig_high
        else:
            low_doc = _run_raw_explain(
                cur,
                normalized_sql=analyzed.normalized_sql,
                placeholders=analyzed.placeholders,
                mode=sample_mode,
                params=low_params,
                version_num=version_num,
                detail=detail,
            )
            low_summary = summarize_explain_json(low_doc, mode=sample_mode, detail=detail)
            sig_low = extract_plan_signature(low_doc)

        plans_differ = sig_high != sig_low
        out: dict[str, Any] = {
            "sql": display_sql,
            "sql_truncated": sql_was_truncated,
            "statement_kind": str(analyzed.kind),
            "placeholders": [f"${k}" for k in analyzed.placeholders],
            "sampling": "pg_stats_auto_sample",
            "plans_differ": plans_differ,
            "parameter_sources": sampled.parameter_sources,
            "plan": high_summary,
            "sampled_plans": {
                "high_frequency": {
                    "params": high_params,
                    "plan": high_summary,
                },
                "low_frequency": {
                    "params": low_params,
                    "plan": low_summary,
                },
            },
        }
        if plans_differ:
            out["plan_divergence_note"] = (
                f"Skew-sensitive plan flip detected: high-frequency MCV sample {high_params!r} uses "
                f"[{_format_sig_brief(sig_high)}], whereas low-frequency boundary sample "
                f"{low_params!r} uses [{_format_sig_brief(sig_low)}]."
            )
        return out

    # Standard single-plan execution (`generic`, `estimate`, or `analyze`)
    explain_doc = _run_raw_explain(
        cur,
        normalized_sql=analyzed.normalized_sql,
        placeholders=analyzed.placeholders,
        mode=mode,
        params=params,
        version_num=version_num,
        detail=detail,
    )
    plan_summary = summarize_explain_json(explain_doc, mode=mode, detail=detail)
    res: dict[str, Any] = {
        "sql": display_sql,
        "sql_truncated": sql_was_truncated,
        "statement_kind": str(analyzed.kind),
        "placeholders": [f"${k}" for k in analyzed.placeholders],
        "plan": plan_summary,
    }
    if auto_sample:
        res["sampling"] = "explicit_params" if params is not None else "none_no_placeholders"
    return res


def run_explain_query(
    db: DatabaseManager,
    *,
    sql: str | None = None,
    query_id: str | None = None,
    mode: ExplainMode = "estimate",
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    if sql and sql.strip():
        resolved_sql = sql.strip()
    else:
        with db.readonly_sandbox() as cur:
            resolved_sql = resolve_sql_input(cur, sql=sql, query_id=query_id)

    analyzed = analyze_sql(resolved_sql)
    ensure_explainable(analyzed)

    if mode == "analyze" and analyzed.kind == StatementKind.WRITE_DML:
        with db.write_explain_rollback_sandbox() as cur:
            result = execute_explain_on_cursor(
                db,
                cur,
                raw_sql=resolved_sql,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
    else:
        with db.readonly_sandbox() as cur:
            result = execute_explain_on_cursor(
                db,
                cur,
                raw_sql=resolved_sql,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )

    if query_id is not None:
        result["query_id"] = str(query_id)

    return finalize_response(
        result,
        detail=detail,
        config=db.config,
        already_truncated=bool(result.get("sql_truncated"))
        or bool(result["plan"].get("tree_truncated")),
    )
