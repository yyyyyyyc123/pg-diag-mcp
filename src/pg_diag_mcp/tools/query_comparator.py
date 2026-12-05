"""Tool 7: `compare_queries` — multiset equivalence (numeric value + float tolerance) & BUFFERS."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import psycopg

from pg_diag_mcp.budget import finalize_response, truncate_sql
from pg_diag_mcp.config import DetailLevel
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.plan_analyzer import summarize_explain_json
from pg_diag_mcp.safety import (
    analyze_sql,
    bind_positional_params,
    ensure_read_only_select,
)

PG_FLOAT_OIDS = frozenset({700, 701})  # 700 = float4 (real), 701 = float8 (double precision)
PG_NUMERIC_OID = 1700  # numeric / decimal
PG_INT_OIDS = frozenset({20, 21, 23})  # int8, int2, int4
DEFAULT_FLOAT_REL_TOL = 1e-6
DEFAULT_FLOAT_ABS_TOL = 1e-8
FLOAT_IN_MEMORY_MAX_ROWS = 50_000


def format_normalized_decimal(val: Decimal | int | str) -> str:
    """Normalize a Decimal/int to canonical fixed-point text without scientific notation.

    Examples:
      - Decimal('12.50') -> '12.5'
      - Decimal('5.0')   -> '5'
      - Decimal('100')   -> '100' (avoids `str(Decimal('100').normalize()) == '1E+2'`)
      - Decimal('-0.00') -> '0'
    """
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    if d.is_nan():
        return "NaN"
    if d.is_infinite():
        return "-Infinity" if d.is_signed() else "Infinity"
    if d.is_zero():
        return "0"
    return format(d.normalize(), "f")


def _row_to_positional(row: Any) -> tuple[Any, ...]:
    if isinstance(row, dict):
        return tuple(row.values())
    if isinstance(row, (tuple, list)):
        return tuple(row)
    return (row,)


def _canon_exact_cell(val: Any) -> tuple[str, str]:
    if val is None:
        return ("null", "")
    if isinstance(val, bool):
        return ("bool", "true" if val else "false")
    if isinstance(val, (int, Decimal)):
        return ("number", format_normalized_decimal(val))
    return (type(val).__name__, str(val))


def _float_cell_close(a: Any, b: Any, *, rel_tol: float, abs_tol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    fa, fb = float(a), float(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isinf(fa) or math.isinf(fb):
        return fa == fb
    return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)


def _float_tuple_close(
    ta: tuple[Any, ...],
    tb: tuple[Any, ...],
    *,
    rel_tol: float,
    abs_tol: float,
) -> bool:
    return len(ta) == len(tb) and all(
        _float_cell_close(x, y, rel_tol=rel_tol, abs_tol=abs_tol)
        for x, y in zip(ta, tb, strict=True)
    )


def _float_sort_key(ft: tuple[Any, ...]) -> tuple[tuple[int, float], ...]:
    key: list[tuple[int, float]] = []
    for v in ft:
        if v is None:
            key.append((0, 0.0))
        else:
            fv = float(v)
            if math.isnan(fv):
                key.append((2, 0.0))
            else:
                key.append((1, fv))
    return tuple(key)


def multiset_rows_equivalent_with_tolerance(
    rows_a: Sequence[Any],
    rows_b: Sequence[Any],
    float_col_indices: Sequence[int] = (),
    *,
    rel_tol: float = DEFAULT_FLOAT_REL_TOL,
    abs_tol: float = DEFAULT_FLOAT_ABS_TOL,
) -> bool:
    """Order-independent multiset row comparison with numeric value equality & float tolerance."""
    if len(rows_a) != len(rows_b):
        return False
    if not rows_a:
        return True

    float_set = set(float_col_indices)
    pos_a = [_row_to_positional(r) for r in rows_a]
    pos_b = [_row_to_positional(r) for r in rows_b]
    arity = len(pos_a[0])
    non_float_idxs = [i for i in range(arity) if i not in float_set]
    float_idxs = [i for i in range(arity) if i in float_set]

    buckets_a: dict[tuple[tuple[str, str], ...], list[tuple[Any, ...]]] = defaultdict(list)
    buckets_b: dict[tuple[tuple[str, str], ...], list[tuple[Any, ...]]] = defaultdict(list)

    for r in pos_a:
        k = tuple(_canon_exact_cell(r[i]) for i in non_float_idxs)
        buckets_a[k].append(tuple(r[i] for i in float_idxs))
    for r in pos_b:
        k = tuple(_canon_exact_cell(r[i]) for i in non_float_idxs)
        buckets_b[k].append(tuple(r[i] for i in float_idxs))

    if buckets_a.keys() != buckets_b.keys():
        return False

    for k, fa_list in buckets_a.items():
        fb_list = buckets_b[k]
        if len(fa_list) != len(fb_list):
            return False
        if not float_idxs:
            continue

        fa_sorted = sorted(fa_list, key=_float_sort_key)
        fb_sorted = sorted(fb_list, key=_float_sort_key)
        if all(
            _float_tuple_close(ta, tb, rel_tol=rel_tol, abs_tol=abs_tol)
            for ta, tb in zip(fa_sorted, fb_sorted, strict=True)
        ):
            continue

        # Fallback greedy matching inside bucket when near-equal leading floats swap sort order
        used = [False] * len(fb_sorted)
        for ta in fa_sorted:
            matched = False
            for j, tb in enumerate(fb_sorted):
                if not used[j] and _float_tuple_close(ta, tb, rel_tol=rel_tol, abs_tol=abs_tol):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False

    return True


def _canonical_in_memory_multiset_hash(rows: Sequence[Any], float_col_indices: set[int]) -> str:
    canonical_rows: list[str] = []
    for raw in rows:
        vals = _row_to_positional(raw)
        norm_cells: list[Any] = []
        for idx, v in enumerate(vals):
            if v is None:
                norm_cells.append(None)
            elif isinstance(v, bool):
                norm_cells.append(v)
            elif idx in float_col_indices:
                fv = float(v)
                norm_cells.append("NaN" if math.isnan(fv) else f"{fv:.6g}")
            elif isinstance(v, (int, Decimal)):
                norm_cells.append(format_normalized_decimal(v))
            else:
                norm_cells.append(str(v))
        canonical_rows.append(json.dumps(norm_cells, separators=(",", ":")))
    canonical_rows.sort()
    h = hashlib.sha256()
    for item in canonical_rows:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _compute_in_db_multiset_fingerprint(
    cur: psycopg.Cursor[dict[str, Any]],
    bound_sql: str,
    param_dict: dict[str, Any] | None,
    *,
    col_count: int = 0,
    float_col_indices: set[int] | None = None,
    numeric_col_indices: set[int] | None = None,
) -> tuple[int, str]:
    """Compute order-independent multiset hash inside PostgreSQL.

    - Uses positional column aliasing `AS _q(c_0, c_1, ...)` so duplicate or unnamed
      `?column?` projections never collide.
    - Normalizes `numeric` (and mixed `int`/`numeric`) columns via PostgreSQL `trim_scale()`
      so `12.50` and `12.5`, or `5` and `5.0`, hash identically.
    - Rounds `float4`/`float8` columns to 6 decimal places when falling back above 50k rows.
    """
    f_cols = float_col_indices or set()
    n_cols = numeric_col_indices or set()

    if col_count > 0 and (f_cols or n_cols):
        alias_cols = ", ".join(f"c_{i}" for i in range(col_count))
        row_exprs: list[str] = []
        for idx in range(col_count):
            col_ref = f"_q.c_{idx}"
            if idx in f_cols:
                row_exprs.append(
                    f"CASE WHEN {col_ref} IS NULL THEN NULL "
                    f"WHEN ({col_ref})::float8 = 'NaN'::float8 THEN 'NaN' "
                    f"ELSE round(({col_ref})::numeric, 6)::text END"
                )
            elif idx in n_cols:
                row_exprs.append(
                    f"CASE WHEN {col_ref} IS NULL THEN NULL "
                    f"WHEN ({col_ref})::text = 'NaN' THEN 'NaN' "
                    f"ELSE trim_scale(({col_ref})::numeric)::text END"
                )
            else:
                row_exprs.append(col_ref)
        row_source_sql = (
            f"SELECT md5(ROW({', '.join(row_exprs)})::text) AS d "
            f"FROM ({bound_sql}) AS _q({alias_cols})"
        )
    else:
        row_source_sql = f"SELECT md5(ROW(_q.*)::text) AS d FROM ({bound_sql}) AS _q"

    agg_sql = f"""
        SELECT
            count(*)::bigint AS row_count,
            COALESCE(sum(('x' || substr(d, 1, 15))::bit(60)::bigint::numeric), 0)::text AS sum_hi,
            COALESCE(sum(('x' || substr(d, 16, 15))::bit(60)::bigint::numeric), 0)::text AS sum_lo,
            COALESCE(bit_xor(('x' || substr(d, 1, 16))::bit(64)::bigint), 0)::text AS xor_hi,
            COALESCE(bit_xor(('x' || substr(d, 17, 16))::bit(64)::bigint), 0)::text AS xor_lo
        FROM (
            {row_source_sql}
        ) AS _row_hashes
    """
    if param_dict is not None:
        cur.execute(agg_sql, param_dict)
    else:
        cur.execute(agg_sql)
    row = cur.fetchone() or {}
    row_count = int(row.get("row_count") or 0)
    digest_input = json.dumps(
        [
            row_count,
            str(row.get("sum_hi", "0")),
            str(row.get("sum_lo", "0")),
            str(row.get("xor_hi", "0")),
            str(row.get("xor_lo", "0")),
        ],
        separators=(",", ":"),
    )
    return row_count, hashlib.sha256(digest_input.encode("utf-8")).hexdigest()


def _inspect_arity(
    cur: psycopg.Cursor[dict[str, Any]],
    bound_sql: str,
    param_dict: dict[str, Any] | None,
) -> tuple[list[str], list[int]]:
    arity_sql = f"SELECT * FROM ({bound_sql}) AS _q_arity LIMIT 0"
    if param_dict is not None:
        cur.execute(arity_sql, param_dict)
    else:
        cur.execute(arity_sql)
    cols = cur.description or ()
    return [c.name for c in cols], [int(c.type_code) for c in cols]


def _explain_analyze_select(
    cur: psycopg.Cursor[dict[str, Any]],
    bound_sql: str,
    param_dict: dict[str, Any] | None,
    detail: DetailLevel,
) -> dict[str, Any]:
    opts = "ANALYZE, BUFFERS, SETTINGS, FORMAT JSON"
    if param_dict is not None:
        cur.execute(f"EXPLAIN ({opts}) {bound_sql}", param_dict)
    else:
        cur.execute(f"EXPLAIN ({opts}) {bound_sql}")
    row = cur.fetchone()
    if not row:
        raise DiagnosticToolError(
            error_code=ErrorCode.DB_EXECUTION_ERROR,
            message="Empty EXPLAIN ANALYZE output in compare_queries.",
            hint="Verify both queries are valid SELECT statements.",
            next_action="Inspect query syntax and retry.",
        )
    return summarize_explain_json(row["QUERY PLAN"], mode="analyze", detail=detail)


def compute_equivalence_on_cursor(
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    orig_bound: str,
    orig_params: dict[str, Any] | None,
    rew_bound: str,
    rew_params: dict[str, Any] | None,
    float_rel_tol: float = DEFAULT_FLOAT_REL_TOL,
    float_abs_tol: float = DEFAULT_FLOAT_ABS_TOL,
) -> dict[str, Any]:
    """Compute multiset equivalence (and warm `shared_buffers` for both queries)."""
    _, orig_oids = _inspect_arity(cur, orig_bound, orig_params)
    _, rew_oids = _inspect_arity(cur, rew_bound, rew_params)
    columns_match = len(orig_oids) == len(rew_oids)
    common_len = min(len(orig_oids), len(rew_oids))

    float_cols = {
        i
        for i in range(common_len)
        if orig_oids[i] in PG_FLOAT_OIDS or rew_oids[i] in PG_FLOAT_OIDS
    }
    numeric_cols = {
        i
        for i in range(common_len)
        if i not in float_cols
        and (
            orig_oids[i] == PG_NUMERIC_OID
            or rew_oids[i] == PG_NUMERIC_OID
            or (
                orig_oids[i] in PG_INT_OIDS
                and rew_oids[i] in PG_INT_OIDS
                and orig_oids[i] != rew_oids[i]
            )
        )
    }

    if float_cols and columns_match and common_len > 0:
        alias_cols = ", ".join(f"c_{i}" for i in range(common_len))
        orig_aliased_sql = f"SELECT * FROM ({orig_bound}) AS _q({alias_cols})"
        rew_aliased_sql = f"SELECT * FROM ({rew_bound}) AS _q({alias_cols})"

        if orig_params is not None:
            cur.execute(orig_aliased_sql, orig_params)
        else:
            cur.execute(orig_aliased_sql)
        orig_rows = cur.fetchmany(FLOAT_IN_MEMORY_MAX_ROWS + 1)

        if rew_params is not None:
            cur.execute(rew_aliased_sql, rew_params)
        else:
            cur.execute(rew_aliased_sql)
        rew_rows = cur.fetchmany(FLOAT_IN_MEMORY_MAX_ROWS + 1)

        if len(orig_rows) <= FLOAT_IN_MEMORY_MAX_ROWS and len(rew_rows) <= FLOAT_IN_MEMORY_MAX_ROWS:
            comparison_method = "multiset_with_float_tolerance"
            orig_row_count = len(orig_rows)
            rew_row_count = len(rew_rows)
            rows_match = orig_row_count == rew_row_count
            is_equivalent = multiset_rows_equivalent_with_tolerance(
                orig_rows,
                rew_rows,
                sorted(float_cols),
                rel_tol=float_rel_tol,
                abs_tol=float_abs_tol,
            )
            orig_hash = _canonical_in_memory_multiset_hash(orig_rows, float_cols)
            rew_hash = (
                orig_hash
                if is_equivalent
                else _canonical_in_memory_multiset_hash(rew_rows, float_cols)
            )
            return {
                "equivalence": {
                    "results_identical": is_equivalent,
                    "comparison_method": comparison_method,
                    "column_count_match": columns_match,
                    "row_count_match": rows_match,
                    "multiset_hash_match": is_equivalent,
                    "original_column_count": len(orig_oids),
                    "rewritten_column_count": len(rew_oids),
                    "original_row_count": orig_row_count,
                    "rewritten_row_count": rew_row_count,
                    "original_multiset_hash": orig_hash,
                    "rewritten_multiset_hash": rew_hash,
                }
            }

    comparison_method = (
        "in_db_multiset_float_rounded"
        if float_cols
        else ("in_db_multiset_numeric_trimmed" if numeric_cols else "in_db_multiset_exact")
    )
    orig_row_count, orig_hash = _compute_in_db_multiset_fingerprint(
        cur,
        orig_bound,
        orig_params,
        col_count=len(orig_oids) if columns_match else 0,
        float_col_indices=float_cols,
        numeric_col_indices=numeric_cols,
    )
    rew_row_count, rew_hash = _compute_in_db_multiset_fingerprint(
        cur,
        rew_bound,
        rew_params,
        col_count=len(rew_oids) if columns_match else 0,
        float_col_indices=float_cols,
        numeric_col_indices=numeric_cols,
    )
    rows_match = orig_row_count == rew_row_count
    hash_match = orig_hash == rew_hash
    is_equivalent = columns_match and rows_match and hash_match
    return {
        "equivalence": {
            "results_identical": is_equivalent,
            "comparison_method": comparison_method,
            "column_count_match": columns_match,
            "row_count_match": rows_match,
            "multiset_hash_match": hash_match,
            "original_column_count": len(orig_oids),
            "rewritten_column_count": len(rew_oids),
            "original_row_count": orig_row_count,
            "rewritten_row_count": rew_row_count,
            "original_multiset_hash": orig_hash,
            "rewritten_multiset_hash": rew_hash,
        }
    }


def compute_plans_delta_on_cursor(
    db: DatabaseManager,
    cur: psycopg.Cursor[dict[str, Any]],
    *,
    orig_normalized_sql: str,
    orig_bound: str,
    orig_params: dict[str, Any] | None,
    rew_normalized_sql: str,
    rew_bound: str,
    rew_params: dict[str, Any] | None,
    detail: DetailLevel = "summary",
    run_warmup: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Execute EXPLAIN (ANALYZE, BUFFERS) on both queries and summarize deltas."""
    if run_warmup:
        # Discard cold-cache first pass when called standalone without prior equivalence pass
        _explain_analyze_select(cur, orig_bound, orig_params, detail="summary")
        _explain_analyze_select(cur, rew_bound, rew_params, detail="summary")

    orig_plan = _explain_analyze_select(cur, orig_bound, orig_params, detail=detail)
    rew_plan = _explain_analyze_select(cur, rew_bound, rew_params, detail=detail)

    orig_buf = int(orig_plan["summary_metrics"]["total_shared_buffers"])
    rew_buf = int(rew_plan["summary_metrics"]["total_shared_buffers"])
    buf_delta = rew_buf - orig_buf
    buf_reduction_pct = round(((orig_buf - rew_buf) / orig_buf) * 100.0, 2) if orig_buf > 0 else 0.0

    orig_cost = float(orig_plan["summary_metrics"]["total_cost"])
    rew_cost = float(rew_plan["summary_metrics"]["total_cost"])
    cost_reduction_pct = (
        round(((orig_cost - rew_cost) / orig_cost) * 100.0, 2) if orig_cost > 0 else 0.0
    )

    orig_ms = float(orig_plan["summary_metrics"].get("execution_time_ms", 0.0))
    rew_ms = float(rew_plan["summary_metrics"].get("execution_time_ms", 0.0))
    speedup_x = round(orig_ms / rew_ms, 2) if rew_ms > 0 else None

    orig_disp, orig_trunc = truncate_sql(
        orig_normalized_sql,
        detail=detail,
        disable_truncation=db.config.disable_truncation,
    )
    rew_disp, rew_trunc = truncate_sql(
        rew_normalized_sql,
        detail=detail,
        disable_truncation=db.config.disable_truncation,
    )

    section = {
        "performance_delta": {
            "primary_metric": "shared_buffers",
            "original_shared_buffers": orig_buf,
            "rewritten_shared_buffers": rew_buf,
            "shared_buffers_delta": buf_delta,
            "shared_buffers_reduction_pct": buf_reduction_pct,
            "original_total_cost": orig_cost,
            "rewritten_total_cost": rew_cost,
            "cost_reduction_pct": cost_reduction_pct,
            "original_exec_time_ms": orig_ms,
            "rewritten_exec_time_ms": rew_ms,
            "wall_time_speedup_x": speedup_x,
            "wall_time_indicative_only": True,
        },
        "original": {
            "sql": orig_disp,
            "root_node_type": orig_plan["summary_metrics"]["root_node_type"],
            "used_indexes": orig_plan["used_indexes"],
            "compact_tree": orig_plan["compact_tree"],
        },
        "rewritten": {
            "sql": rew_disp,
            "root_node_type": rew_plan["summary_metrics"]["root_node_type"],
            "used_indexes": rew_plan["used_indexes"],
            "compact_tree": rew_plan["compact_tree"],
        },
    }
    return section, (orig_trunc or rew_trunc)


def run_compare_queries(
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
    ensure_read_only_select(orig_analyzed, "compare_queries")
    ensure_read_only_select(rew_analyzed, "compare_queries")

    orig_bound, orig_params = bind_positional_params(
        orig_analyzed.normalized_sql, orig_analyzed.placeholders, params
    )
    rew_bound, rew_params = bind_positional_params(
        rew_analyzed.normalized_sql, rew_analyzed.placeholders, params
    )

    with db.readonly_sandbox(repeatable_read=True) as cur:
        # 1. Run equivalence check FIRST — this executes both queries once and warms
        #    shared_buffers before timing EXPLAIN (ANALYZE, BUFFERS).
        eq_sec = compute_equivalence_on_cursor(
            cur,
            orig_bound=orig_bound,
            orig_params=orig_params,
            rew_bound=rew_bound,
            rew_params=rew_params,
            float_rel_tol=float_rel_tol,
            float_abs_tol=float_abs_tol,
        )
        # 2. Measure warmed-cache EXPLAIN (ANALYZE, BUFFERS) plans & deltas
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
            run_warmup=False,
        )

    payload: dict[str, Any] = {
        **eq_sec,
        **plans_sec,
    }
    return finalize_response(
        payload,
        detail=detail,
        config=db.config,
        already_truncated=sql_trunc,
    )
