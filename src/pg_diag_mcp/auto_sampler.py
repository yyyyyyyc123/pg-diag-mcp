"""Deterministic `pg_stats`-driven parameter sampling (`auto_sample`) for `$n` queries.

Design rules (no random table sampling):
1. Uses `sqlglot` AST inspection to map every `$1..$n` placeholder to an unambiguous
   base-table column via direct binary comparison (`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`).
2. Whenever `sqlglot` cannot unambiguously map ANY placeholder to a single base-table
   column — including `LIMIT $1`, `OFFSET $1`, function-wrapped parameters (`lower($1)`),
   expression/function-wrapped columns (`date_trunc('day', col) = $1`), `IN ($1, $2)` lists,
   `LIKE $1`, arithmetic, CTE/subquery virtual columns, or conflicting multi-column reuse —
   returns `Unmappable` so `explain_query` falls back to `EXPLAIN (GENERIC_PLAN)` and marks
   `sampling: "fallback_generic"`.
3. Reads `pg_stats` deterministically:
   - High-frequency value (`high_frequency`): `most_common_vals[0]`
   - Low-frequency value (`low_frequency`): value near `histogram_bounds` boundaries that is
     strictly NOT in `most_common_vals` (with deterministic edge-case handling when PostgreSQL
     stores all distinct enum values in `most_common_vals` with `histogram_bounds IS NULL`,
     or stores only `histogram_bounds` for unique columns).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import psycopg
import sqlglot
from sqlglot import exp

_BINARY_CMP_TYPES = (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)


@dataclass(frozen=True)
class ColumnParamTarget:
    param_index: int
    schema_name: str | None
    table_name: (
        str | None
    )  # None only when unqualified across multiple base tables (resolved via catalog)
    candidate_tables: tuple[tuple[str, str], ...]
    column_name: str
    operator: str  # '=', '!=', '<', '<=', '>', '>=' (normalized with column on LHS: `col <op> $n`)


@dataclass(frozen=True)
class ParamMappingOutcome:
    mappable: bool
    targets: dict[int, ColumnParamTarget]
    fallback_reason: str | None = None


@dataclass(frozen=True)
class SampledParamSets:
    mappable: bool
    high_freq_params: list[Any] | None = None
    low_freq_params: list[Any] | None = None
    parameter_sources: list[dict[str, Any]] | None = None
    fallback_reason: str | None = None


def _extract_placeholder_num(node: exp.Expression) -> int | None:
    """Return `k` if `node` represents PostgreSQL `$k` in sqlglot's AST."""
    if isinstance(node, exp.Parameter):
        inner = node.this
        raw = inner.name if isinstance(inner, exp.Expression) else str(inner or "")
        raw = raw.lstrip("$")
        if raw.isdigit() and int(raw) >= 1:
            return int(raw)
    elif isinstance(node, exp.Placeholder):
        raw = str(node.this or node.name or "").lstrip("$")
        if raw.isdigit() and int(raw) >= 1:
            return int(raw)
    return None


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    cur = node
    while isinstance(cur, exp.Paren):
        cur = cur.this
    return cur


def _climb_parens_and_casts(node: exp.Expression) -> tuple[exp.Expression, exp.Expression | None]:
    """Climb harmless enclosing Paren/Cast wrappers around `$n` to inspect its syntactic parent."""
    cur = node
    while cur.parent is not None and isinstance(cur.parent, (exp.Paren, exp.Cast, exp.TryCast)):
        # Only climb Cast if `cur` is the expression being cast (`parent.this`), not inside type args
        if isinstance(cur.parent, (exp.Cast, exp.TryCast)) and cur.parent.this is not cur:
            break
        cur = cur.parent
    return cur, cur.parent


def _invert_op(op_str: str) -> str:
    return {
        "=": "=",
        "!=": "!=",
        "<": ">",
        "<=": ">=",
        ">": "<",
        ">=": "<=",
    }[op_str]


def _op_symbol(cmp_node: exp.Expression) -> str:
    if isinstance(cmp_node, exp.EQ):
        return "="
    if isinstance(cmp_node, exp.NEQ):
        return "!="
    if isinstance(cmp_node, exp.LT):
        return "<"
    if isinstance(cmp_node, exp.LTE):
        return "<="
    if isinstance(cmp_node, exp.GT):
        return ">"
    if isinstance(cmp_node, exp.GTE):
        return ">="
    return "="


def map_placeholders_to_columns(
    normalized_sql: str,
    placeholders: list[int],
) -> ParamMappingOutcome:
    """Map `$1..$n` to base-table columns via sqlglot AST or return `mappable=False`."""
    if not placeholders:
        return ParamMappingOutcome(mappable=False, targets={}, fallback_reason="no_placeholders")

    # Parameter numbers must be contiguous 1..N so positional binding list [p1..pN] has no gaps
    max_p = max(placeholders)
    if placeholders != list(range(1, max_p + 1)):
        return ParamMappingOutcome(
            mappable=False,
            targets={},
            fallback_reason="non_contiguous_placeholder_indices",
        )

    try:
        root = sqlglot.parse_one(normalized_sql, read="postgres")
    except Exception as exc:
        return ParamMappingOutcome(
            mappable=False,
            targets={},
            fallback_reason=f"sqlglot_parse_failed: {exc}",
        )

    cte_names = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE) if cte.alias_or_name}
    subquery_aliases = {sq.alias.lower() for sq in root.find_all(exp.Subquery) if sq.alias}

    alias_to_table: dict[str, tuple[str, str]] = {}
    ambiguous_aliases: set[str] = set()
    base_tables_ordered: list[tuple[str, str]] = []
    seen_base: set[tuple[str, str]] = set()

    for tbl in root.find_all(exp.Table):
        t_name = tbl.name
        if not t_name:
            continue
        t_schema = tbl.db or "public"
        if tbl.db == "" and t_name.lower() in cte_names:
            continue
        pair = (t_schema, t_name)
        if pair not in seen_base:
            seen_base.add(pair)
            base_tables_ordered.append(pair)

        key = (tbl.alias or t_name).lower()
        if key in alias_to_table and alias_to_table[key] != pair:
            ambiguous_aliases.add(key)
        else:
            alias_to_table[key] = pair

    if not base_tables_ordered:
        return ParamMappingOutcome(
            mappable=False,
            targets={},
            fallback_reason="no_base_tables_in_query",
        )

    # Collect all `$k` AST nodes
    param_nodes: list[tuple[int, exp.Expression]] = []
    for node in root.walk():
        idx = _extract_placeholder_num(node)
        if idx is not None:
            param_nodes.append((idx, node))

    found_indices = sorted({idx for idx, _ in param_nodes})
    if found_indices != placeholders:
        return ParamMappingOutcome(
            mappable=False,
            targets={},
            fallback_reason="placeholder_ast_mismatch",
        )

    targets: dict[int, ColumnParamTarget] = {}
    for idx, p_node in param_nodes:
        top_param_expr, parent = _climb_parens_and_casts(p_node)
        if parent is None or not isinstance(parent, _BINARY_CMP_TYPES):
            parent_kind = type(parent).__name__ if parent is not None else "None"
            return ParamMappingOutcome(
                mappable=False,
                targets={},
                fallback_reason=(
                    f"parameter ${idx} inside {parent_kind} cannot be mapped to a bare column comparison"
                ),
            )

        # Reject comparisons inside HAVING (aggregate filters)
        anc = parent.parent
        while anc is not None:
            if isinstance(anc, exp.Having):
                return ParamMappingOutcome(
                    mappable=False,
                    targets={},
                    fallback_reason=f"parameter ${idx} inside HAVING clause is not a direct column filter",
                )
            anc = anc.parent

        raw_op = _op_symbol(parent)
        if parent.left is top_param_expr:
            other_side = parent.right
            norm_op = _invert_op(raw_op)
        elif parent.right is top_param_expr:
            other_side = parent.left
            norm_op = raw_op
        else:
            return ParamMappingOutcome(
                mappable=False,
                targets={},
                fallback_reason=f"parameter ${idx} is not a direct binary comparison operand",
            )

        unwrapped_other = _unwrap_parens(other_side)
        if not isinstance(unwrapped_other, exp.Column):
            return ParamMappingOutcome(
                mappable=False,
                targets={},
                fallback_reason=(
                    f"parameter ${idx} is compared against {type(unwrapped_other).__name__} "
                    "instead of a bare column"
                ),
            )

        col_name = unwrapped_other.name
        qualifier = unwrapped_other.table.lower() if unwrapped_other.table else ""

        if qualifier:
            if qualifier in cte_names or qualifier in subquery_aliases:
                return ParamMappingOutcome(
                    mappable=False,
                    targets={},
                    fallback_reason=f"parameter ${idx} references CTE/subquery alias '{qualifier}'",
                )
            if qualifier in ambiguous_aliases or qualifier not in alias_to_table:
                return ParamMappingOutcome(
                    mappable=False,
                    targets={},
                    fallback_reason=f"parameter ${idx} table qualifier '{qualifier}' could not be resolved",
                )
            s_name, t_name = alias_to_table[qualifier]
            target = ColumnParamTarget(
                param_index=idx,
                schema_name=s_name,
                table_name=t_name,
                candidate_tables=((s_name, t_name),),
                column_name=col_name,
                operator=norm_op,
            )
        else:
            if subquery_aliases or cte_names:
                # Unqualified column when CTEs/derived tables are in scope may belong to virtual projection
                if len(base_tables_ordered) != 1 or subquery_aliases or cte_names:
                    return ParamMappingOutcome(
                        mappable=False,
                        targets={},
                        fallback_reason=(
                            f"unqualified column '{col_name}' for ${idx} is ambiguous in presence of CTE/subquery"
                        ),
                    )
            if len(base_tables_ordered) == 1:
                s_name, t_name = base_tables_ordered[0]
                target = ColumnParamTarget(
                    param_index=idx,
                    schema_name=s_name,
                    table_name=t_name,
                    candidate_tables=((s_name, t_name),),
                    column_name=col_name,
                    operator=norm_op,
                )
            else:
                target = ColumnParamTarget(
                    param_index=idx,
                    schema_name=None,
                    table_name=None,
                    candidate_tables=tuple(base_tables_ordered),
                    column_name=col_name,
                    operator=norm_op,
                )

        if idx in targets:
            prev = targets[idx]
            if (prev.schema_name, prev.table_name, prev.column_name) != (
                target.schema_name,
                target.table_name,
                target.column_name,
            ):
                return ParamMappingOutcome(
                    mappable=False,
                    targets={},
                    fallback_reason=f"parameter ${idx} is reused across distinct columns",
                )
        else:
            targets[idx] = target

    return ParamMappingOutcome(mappable=True, targets=targets, fallback_reason=None)


def _deterministic_boundary_non_mcv(hist: list[str], mcv_set: set[str]) -> str | None:
    """Deterministically probe histogram boundaries inward for a value absent from `mcv_set`."""
    n = len(hist)
    if n == 0:
        return None
    # Probe near lower & upper boundaries first: 0, n-1, 1, n-2, ...
    probe_indices: list[int] = []
    left, right = 0, n - 1
    while left <= right:
        probe_indices.append(left)
        if right != left:
            probe_indices.append(right)
        left += 1
        right -= 1

    for idx in probe_indices:
        candidate = hist[idx]
        if candidate not in mcv_set:
            return candidate
    return None


def _coerce_stat_scalar(raw_val: str, col_type: str) -> Any:
    """Convert canonical pg_stats text element into an appropriate Python value."""
    lower_t = col_type.lower()
    if lower_t in {"smallint", "integer", "bigint", "int2", "int4", "int8", "oid"}:
        try:
            return int(raw_val)
        except ValueError:
            return raw_val
    if lower_t in {"real", "double precision", "float4", "float8"}:
        try:
            return float(raw_val)
        except ValueError:
            return raw_val
    if lower_t in {"boolean", "bool"}:
        return raw_val.lower() in {"t", "true", "1", "yes"}
    return raw_val


def sample_params_from_pg_stats(
    cur: psycopg.Cursor[dict[str, Any]],
    mapping: ParamMappingOutcome,
) -> SampledParamSets:
    """Fetch `most_common_vals` and `histogram_bounds` from `pg_stats` deterministically."""
    if not mapping.mappable:
        return SampledParamSets(mappable=False, fallback_reason=mapping.fallback_reason)

    high_params: list[Any] = []
    low_params: list[Any] = []
    sources: list[dict[str, Any]] = []

    for idx in sorted(mapping.targets):
        t = mapping.targets[idx]

        # Resolve unqualified column across candidate base tables if needed
        schema_name = t.schema_name
        table_name = t.table_name
        if schema_name is None or table_name is None:
            matches: list[tuple[str, str]] = []
            for cand_schema, cand_table in t.candidate_tables:
                cur.execute(
                    """
                    SELECT 1 AS hit
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    JOIN pg_attribute a ON a.attrelid = c.oid
                    WHERE n.nspname = %s
                      AND c.relname = %s
                      AND a.attname = %s
                      AND a.attnum > 0
                      AND NOT a.attisdropped
                    """,
                    (cand_schema, cand_table, t.column_name),
                )
                if cur.fetchone() is not None:
                    matches.append((cand_schema, cand_table))
            if len(matches) != 1:
                return SampledParamSets(
                    mappable=False,
                    fallback_reason=(
                        f"unqualified column '{t.column_name}' for ${idx} matched "
                        f"{len(matches)} tables ({matches})"
                    ),
                )
            schema_name, table_name = matches[0]

        cur.execute(
            """
            SELECT
                pg_catalog.format_type(a.atttypid, a.atttypmod) AS col_type,
                (s.most_common_vals::text)::text[] AS mcv_vals,
                s.most_common_freqs::float8[] AS mcv_freqs,
                (s.histogram_bounds::text)::text[] AS hist_bounds
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_attribute a
                 ON a.attrelid = c.oid
                AND a.attname = %s
                AND a.attnum > 0
                AND NOT a.attisdropped
            LEFT JOIN pg_stats s
                 ON s.schemaname = n.nspname
                AND s.tablename = c.relname
                AND s.attname = a.attname
            WHERE n.nspname = %s
              AND c.relname = %s
            """,
            (t.column_name, schema_name, table_name),
        )
        stat_row = cur.fetchone()
        if not stat_row:
            return SampledParamSets(
                mappable=False,
                fallback_reason=(
                    f"column '{schema_name}.{table_name}.{t.column_name}' not found in catalog"
                ),
            )

        col_type = str(stat_row.get("col_type") or "text")
        mcvs: list[str] = list(stat_row.get("mcv_vals") or [])
        hist: list[str] = list(stat_row.get("hist_bounds") or [])

        if not mcvs and not hist:
            return SampledParamSets(
                mappable=False,
                fallback_reason=(
                    f"missing pg_stats for '{schema_name}.{table_name}.{t.column_name}' "
                    "(table may lack ANALYZE statistics)"
                ),
            )

        mcv_set = set(mcvs)
        if mcvs and hist:
            raw_high = mcvs[0]
            high_source = "most_common_vals[0]"
            non_mcv = _deterministic_boundary_non_mcv(hist, mcv_set)
            if non_mcv is not None:
                raw_low = non_mcv
                low_source = "histogram_bounds_boundary_non_mcv"
            else:
                raw_low = mcvs[-1]
                low_source = "most_common_vals_tail"
        elif mcvs and not hist:
            # Low-cardinality column where all distinct values fit inside most_common_vals
            raw_high = mcvs[0]
            high_source = "most_common_vals[0]"
            raw_low = mcvs[-1]
            low_source = "most_common_vals_tail_no_histogram"
        else:
            # Continuous/unique column with histogram_bounds only (`most_common_vals IS NULL`)
            if t.operator in {"<", "<="}:
                raw_high = hist[-1]
                raw_low = hist[0]
            else:
                raw_high = hist[0]
                raw_low = hist[-1]
            high_source = "histogram_bounds_wide_end"
            low_source = "histogram_bounds_narrow_end"

        coerced_high = _coerce_stat_scalar(raw_high, col_type)
        coerced_low = _coerce_stat_scalar(raw_low, col_type)
        high_params.append(coerced_high)
        low_params.append(coerced_low)
        sources.append(
            {
                "placeholder": f"${idx}",
                "column": f"{schema_name}.{table_name}.{t.column_name}",
                "column_type": col_type,
                "operator": t.operator,
                "high_freq_value": coerced_high,
                "high_freq_source": high_source,
                "low_freq_value": coerced_low,
                "low_freq_source": low_source,
            }
        )

    return SampledParamSets(
        mappable=True,
        high_freq_params=high_params,
        low_freq_params=low_params,
        parameter_sources=sources,
        fallback_reason=None,
    )


def extract_plan_signature(
    explain_json_root: list[dict[str, Any]] | dict[str, Any],
) -> list[tuple[str, str, str, str]]:
    """Extract structural operator signature to detect plan divergence across samples."""
    doc = explain_json_root[0] if isinstance(explain_json_root, list) else explain_json_root
    root_plan = doc.get("Plan", {})
    sig: list[tuple[str, str, str, str]] = []

    def walk(node: dict[str, Any]) -> None:
        sig.append(
            (
                str(node.get("Node Type") or ""),
                str(node.get("Relation Name") or ""),
                str(node.get("Index Name") or ""),
                str(node.get("Join Type") or ""),
            )
        )
        for child in node.get("Plans") or []:
            walk(child)

    if root_plan:
        walk(root_plan)
    return sig
