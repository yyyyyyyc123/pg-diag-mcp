"""Tool 3: `get_query_context` — one-stop factual context aggregator (no hardcoded conclusions)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import psycopg

from pg_diag_mcp.budget import finalize_response, truncate_sql
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.models import ExplainMode
from pg_diag_mcp.safety import AnalyzedSQL, StatementKind, analyze_sql, ensure_explainable
from pg_diag_mcp.tools.explain import execute_explain_on_cursor, resolve_sql_input
from pg_diag_mcp.tools.table_inspector import inspect_single_table_with_cursor


def choose_context_explain_mode(
    *,
    requested_mode: Literal["auto", "generic", "estimate", "analyze"],
    kind: StatementKind,
    has_placeholders: bool,
    has_params: bool,
    auto_sample: bool,
    version_num: int,
) -> ExplainMode:
    if requested_mode != "auto":
        return requested_mode
    if kind == StatementKind.WRITE_DML:
        if has_placeholders and not has_params and not auto_sample and version_num >= 160000:
            return "generic"
        return "estimate"
    if has_placeholders and not has_params:
        if auto_sample:
            return "estimate"
        if version_num >= 160000:
            return "generic"
        raise DiagnosticToolError(
            error_code=ErrorCode.PG_VERSION_UNSUPPORTED_GENERIC_PLAN,
            message="Parameterized '$n' query cannot be auto-explained without params on PostgreSQL < 16.",
            hint="PostgreSQL < 16 lacks EXPLAIN (GENERIC_PLAN).",
            next_action=(
                "Pass auto_sample=True or inspect table columns with inspect_table and pass "
                "concrete `params=[...]` to get_query_context or explain_query."
            ),
        )
    return "analyze"


def resolve_query_targets_on_cursor(
    db: DatabaseManager,
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    sql: str | None = None,
    query_id: str | None = None,
    mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> tuple[str, AnalyzedSQL, ExplainMode, dict[str, Any]]:
    """Shared target-resolution helper used by both `get_query_context` (A) and `parse_query_targets` (D)."""
    resolved_sql = resolve_sql_input(cur, sql=sql, query_id=query_id)
    analyzed = analyze_sql(resolved_sql)
    ensure_explainable(analyzed)

    version_num = db.get_server_version_num(cur)
    has_placeholders = len(analyzed.placeholders) > 0
    has_params = bool(
        params is not None and (not has_placeholders or len(params) >= max(analyzed.placeholders))
    )
    chosen_mode = choose_context_explain_mode(
        requested_mode=mode,
        kind=analyzed.kind,
        has_placeholders=has_placeholders,
        has_params=has_params,
        auto_sample=auto_sample,
        version_num=version_num,
    )

    max_tables = 12 if detail == "full" else 6
    sql_view_level: DetailLevel = "full" if query_id is not None else detail
    display_sql, sql_was_truncated = truncate_sql(
        analyzed.normalized_sql,
        detail=sql_view_level,
        disable_truncation=db.config.disable_truncation,
    )
    info: dict[str, Any] = {
        **({"query_id": str(query_id)} if query_id is not None else {}),
        "sql": display_sql,
        "full_normalized_sql": analyzed.normalized_sql,
        "sql_truncated": sql_was_truncated,
        "statement_kind": str(analyzed.kind),
        "placeholders": [f"${k}" for k in analyzed.placeholders],
        "explain_mode_chosen": chosen_mode,
        "target_tables": [
            {
                "schema_name": ref.schema_name or "public",
                "table_name": ref.table_name,
                "qualified_name": ref.qualified_name,
            }
            for ref in analyzed.referenced_tables[:max_tables]
        ],
        "tables_capped": len(analyzed.referenced_tables) > max_tables,
    }
    return resolved_sql, analyzed, chosen_mode, info


def run_get_query_context(
    db: DatabaseManager,
    *,
    sql: str | None = None,
    query_id: str | None = None,
    mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
    params: Sequence[Any] | None = None,
    auto_sample: bool = False,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    """Bundle query text, distilled execution plan, and referenced table metadata in 1 call.

    Design boundary: This tool ONLY aggregates factual catalog & planner observations
    and NEVER emits pre-baked root-cause labels or index prescriptions.
    """
    with db.readonly_sandbox() as cur:
        resolved_sql, analyzed, chosen_mode, target_info = resolve_query_targets_on_cursor(
            db,
            cur,
            sql=sql,
            query_id=query_id,
            mode=mode,
            params=params,
            auto_sample=auto_sample,
            detail=detail,
        )

    explain_fallback_note: str | None = None
    if chosen_mode == "analyze" and analyzed.kind == StatementKind.WRITE_DML:
        with db.write_explain_rollback_sandbox() as cur:
            explain_res = execute_explain_on_cursor(
                db,
                cur,
                raw_sql=resolved_sql,
                mode="analyze",
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
    else:
        try:
            with db.readonly_sandbox() as cur:
                explain_res = execute_explain_on_cursor(
                    db,
                    cur,
                    raw_sql=resolved_sql,
                    mode=chosen_mode,
                    params=params,
                    auto_sample=auto_sample,
                    detail=detail,
                )
        except DiagnosticToolError as exc:
            if (
                mode == "auto"
                and chosen_mode == "analyze"
                and exc.error_code == ErrorCode.STATEMENT_TIMEOUT
            ):
                fallback_mode: ExplainMode = "estimate"
                explain_fallback_note = (
                    "EXPLAIN ANALYZE timed out; automatically fell back to planner mode='estimate'."
                )
                with db.readonly_sandbox() as cur:
                    explain_res = execute_explain_on_cursor(
                        db,
                        cur,
                        raw_sql=resolved_sql,
                        mode=fallback_mode,
                        params=params,
                        auto_sample=auto_sample,
                        detail=detail,
                    )
                chosen_mode = fallback_mode
            else:
                raise

    tables_metadata: list[dict[str, Any]] = []
    missing_tables: list[str] = []

    with db.readonly_sandbox() as cur:
        for tbl_ref in target_info["target_tables"]:
            try:
                t_info = inspect_single_table_with_cursor(
                    cur,
                    table_name=tbl_ref["table_name"],
                    schema_name=tbl_ref["schema_name"],
                    detail=detail,
                    config=db.config,
                )
                tables_metadata.append(t_info)
            except DiagnosticToolError as exc:
                if exc.error_code == ErrorCode.OBJECT_NOT_FOUND:
                    missing_tables.append(tbl_ref["qualified_name"])
                else:
                    raise

    sql_was_truncated = bool(target_info["sql_truncated"])
    tables_capped = bool(target_info["tables_capped"])

    payload: dict[str, Any] = {
        **({"query_id": str(query_id)} if query_id is not None else {}),
        "sql": target_info["sql"],
        "sql_truncated": sql_was_truncated,
        "statement_kind": target_info["statement_kind"],
        "placeholders": target_info["placeholders"],
        "explain_mode_used": (
            "generic" if explain_res.get("sampling") == "fallback_generic" else chosen_mode
        ),
        **({"explain_note": explain_fallback_note} if explain_fallback_note else {}),
        **({"sampling": explain_res["sampling"]} if "sampling" in explain_res else {}),
        **(
            {"fallback_reason": explain_res["fallback_reason"]}
            if "fallback_reason" in explain_res
            else {}
        ),
        **({"plans_differ": explain_res["plans_differ"]} if "plans_differ" in explain_res else {}),
        **(
            {"plan_divergence_note": explain_res["plan_divergence_note"]}
            if "plan_divergence_note" in explain_res
            else {}
        ),
        **(
            {"sampled_plans": explain_res["sampled_plans"]}
            if "sampled_plans" in explain_res
            else {}
        ),
        "plan": explain_res["plan"],
        "referenced_tables": tables_metadata,
        **({"unresolved_relations": missing_tables} if missing_tables else {}),
    }

    return finalize_response(
        payload,
        detail=detail,
        config=db.config,
        list_key="referenced_tables",
        already_truncated=sql_was_truncated
        or tables_capped
        or bool(explain_res["plan"].get("tree_truncated")),
    )
