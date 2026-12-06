"""MCPServer (mcp 2.x) & in-process DiagnosticService dispatcher for pg-diag-mcp.

Registers tools according to `config.ablation_profile`:
  - Profile A (default), B, C: The 7 coarse-grained diagnostic tools
  - Profile D: 13 fine-grained unmerged tools reusing Profile A's exact underlying functions
    and distilled plan logic (differs from A ONLY in tool granularity)
  - Profile E: Single `execute_sql` read-only baseline tool (50,000-char fallback cap)

Note: `submit_diagnosis` is NEVER registered on any MCP server; it is injected
exclusively by the benchmark evaluation harness.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
from collections.abc import Callable
from typing import Any, Literal

from pydantic import ValidationError

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
except ImportError:  # pragma: no cover - backward compatibility for mcp 1.x
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]

    UnexpectedToolError = ()  # type: ignore[assignment,misc]

from pg_diag_mcp.config import DetailLevel, ServerConfig
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception
from pg_diag_mcp.models import ExplainMode, SlowQuerySortBy
from pg_diag_mcp.tools.baseline import run_raw_execute_sql
from pg_diag_mcp.tools.explain import run_explain_query
from pg_diag_mcp.tools.fine_grained import (
    fg_check_query_equivalence,
    fg_compare_query_plans,
    fg_explain_query,
    fg_find_slow_queries,
    fg_get_database_metrics,
    fg_get_server_and_settings,
    fg_get_table_column_stats,
    fg_get_table_indexes,
    fg_get_table_schema,
    fg_get_table_size_and_health,
    fg_list_tables_health,
    fg_parse_query_targets,
    fg_simulate_indexes,
)
from pg_diag_mcp.tools.index_simulator import run_simulate_indexes
from pg_diag_mcp.tools.overview import run_db_overview
from pg_diag_mcp.tools.query_comparator import run_compare_queries
from pg_diag_mcp.tools.query_context import run_get_query_context
from pg_diag_mcp.tools.slow_queries import run_find_slow_queries
from pg_diag_mcp.tools.table_inspector import run_inspect_table

__all__ = [
    "DiagnosticService",
    "FastMCP",
    "MCPServer",
    "create_mcp_server",
]


def _to_json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


class DiagnosticService:
    """In-process structured facade wrapping all tool calls with unified error envelopes."""

    def __init__(self, config: ServerConfig, db: DatabaseManager | None = None) -> None:
        self.config = config
        self.db = db or DatabaseManager(config)

    def close(self) -> None:
        self.db.close()

    def _safe_call(self, fn: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(self.db, **kwargs)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            structured = map_pg_exception(exc, self.config)
            return structured.to_dict(self.config)

    # --- 7 Coarse-Grained Ergonomic Tools (Profiles A / B / C) ---

    def db_overview(self, detail: DetailLevel = "summary") -> dict[str, Any]:
        return self._safe_call(run_db_overview, detail=detail)

    def find_slow_queries(
        self,
        sort_by: SlowQuerySortBy = "total_time",
        page_size: int = 10,
        cursor: str | None = None,
        min_calls: int = 1,
        include_system: bool = False,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_find_slow_queries,
            sort_by=sort_by,
            page_size=page_size,
            cursor=cursor,
            min_calls=min_calls,
            include_system=include_system,
            detail=detail,
        )

    def get_query_context(
        self,
        sql: str | None = None,
        query_id: str | None = None,
        mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_get_query_context,
            sql=sql,
            query_id=query_id,
            mode=mode,
            params=params,
            auto_sample=auto_sample,
            detail=detail,
        )

    def explain_query(
        self,
        sql: str | None = None,
        query_id: str | None = None,
        mode: ExplainMode = "estimate",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_explain_query,
            sql=sql,
            query_id=query_id,
            mode=mode,
            params=params,
            auto_sample=auto_sample,
            detail=detail,
        )

    def inspect_table(
        self,
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_inspect_table,
            table_name=table_name,
            schema_name=schema_name,
            detail=detail,
        )

    def simulate_indexes(
        self,
        sql: str,
        index_ddls: list[str],
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_simulate_indexes,
            sql=sql,
            index_ddls=index_ddls,
            params=params,
            detail=detail,
        )

    def compare_queries(
        self,
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            run_compare_queries,
            original_sql=original_sql,
            rewritten_sql=rewritten_sql,
            params=params,
            detail=detail,
        )

    # --- 13 Fine-Grained Tools (Profile D — exact decomposition of Profile A) ---

    def get_server_and_settings(self, detail: DetailLevel = "summary") -> dict[str, Any]:
        return self._safe_call(fg_get_server_and_settings, detail=detail)

    def get_database_metrics(self, detail: DetailLevel = "summary") -> dict[str, Any]:
        return self._safe_call(fg_get_database_metrics, detail=detail)

    def list_tables_health(self, detail: DetailLevel = "summary") -> dict[str, Any]:
        return self._safe_call(fg_list_tables_health, detail=detail)

    def get_table_schema(
        self,
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_get_table_schema,
            table_name=table_name,
            schema_name=schema_name,
            detail=detail,
        )

    def get_table_indexes(
        self,
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_get_table_indexes,
            table_name=table_name,
            schema_name=schema_name,
            detail=detail,
        )

    def get_table_size_and_health(
        self,
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_get_table_size_and_health,
            table_name=table_name,
            schema_name=schema_name,
            detail=detail,
        )

    def get_table_column_stats(
        self,
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_get_table_column_stats,
            table_name=table_name,
            schema_name=schema_name,
            detail=detail,
        )

    def parse_query_targets(
        self,
        sql: str | None = None,
        query_id: str | None = None,
        mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_parse_query_targets,
            sql=sql,
            query_id=query_id,
            mode=mode,
            params=params,
            auto_sample=auto_sample,
            detail=detail,
        )

    def check_query_equivalence(
        self,
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_check_query_equivalence,
            original_sql=original_sql,
            rewritten_sql=rewritten_sql,
            params=params,
            detail=detail,
        )

    def compare_query_plans(
        self,
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
        run_warmup: bool = True,
    ) -> dict[str, Any]:
        return self._safe_call(
            fg_compare_query_plans,
            original_sql=original_sql,
            rewritten_sql=rewritten_sql,
            params=params,
            detail=detail,
            run_warmup=run_warmup,
        )

    # --- Control Baseline (Profile E) ---

    def execute_sql(self, sql: str) -> dict[str, Any]:
        return self._safe_call(run_raw_execute_sql, sql=sql)


def _describe_param(spec: dict[str, Any]) -> str:
    if "enum" in spec:
        return "one of " + ", ".join(repr(v) for v in spec["enum"])
    variants = spec.get("anyOf") or [spec]
    kinds = []
    for v in variants:
        kind = v.get("type", "any")
        if kind == "array" and isinstance(v.get("items"), dict) and v["items"].get("type"):
            kind = f"array of {v['items']['type']}"
        if "enum" in v:
            kind = "one of " + ", ".join(repr(x) for x in v["enum"])
        kinds.append(kind)
    return " | ".join(kinds)


def argument_validation_error(
    tool_name: str, schema: dict[str, Any], arguments: dict[str, Any], exc: ValidationError
) -> DiagnosticToolError:
    """Turn a framework-level argument validation failure into the structured error every
    other tool failure uses (Profiles A-D). `message` states what is wrong; `hint` and
    `next_action` (stripped in Profile B) carry the tool's parameter list and a retry."""
    props: dict[str, Any] = schema.get("properties", {}) or {}
    required = list(schema.get("required", []) or [])
    problems: list[str] = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err.get("loc", ())) or "(arguments)"
        if err.get("type") == "missing":
            problems.append(f"missing required argument '{field}'")
        else:
            problems.append(f"invalid value for '{field}': {err.get('msg')}")
    unknown = sorted(k for k in arguments if k not in props)
    problems.extend(f"unknown argument '{k}'" for k in unknown)

    lines = []
    for pname, spec in props.items():
        if pname in required:
            lines.append(f"{pname} ({_describe_param(spec)}, required)")
        else:
            lines.append(f"{pname} ({_describe_param(spec)}, default {json.dumps(spec.get('default'))})")
    hint = f"{tool_name} accepts: " + "; ".join(lines) + "."
    suggestions = []
    for k in unknown:
        match = difflib.get_close_matches(k, list(props), n=1, cutoff=0.5)
        if match:
            suggestions.append(f"'{k}' -> '{match[0]}'")
    if suggestions:
        hint += " Possibly meant: " + ", ".join(suggestions) + "."
    req = ", ".join(required) if required else "none"
    return DiagnosticToolError(
        error_code=ErrorCode.INVALID_INPUT,
        message=f"Invalid arguments for {tool_name}: " + "; ".join(problems) + ".",
        hint=hint,
        next_action=(
            f"Call {tool_name} again using only the parameter names and value types listed in "
            f"the hint (required: {req})."
        ),
        details={"unknown_arguments": unknown} if unknown else None,
    )


class _GuidedArgumentsServer(MCPServer):  # type: ignore[misc,valid-type]
    """MCPServer whose argument validation failures come back as the structured error
    envelope (`ok: false`, `error_code`, `hint`, `next_action`) instead of the framework's raw
    pydantic text. Used for Profiles A-D; Profile E keeps the framework default, like the
    community single-tool servers it stands for."""

    def __init__(self, *args: Any, diag_config: ServerConfig, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._diag_config = diag_config

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(exc, UnexpectedToolError) or not isinstance(cause, ValidationError):
                raise
            tool = self._tool_manager.get_tool(name)
            if tool is None:
                raise
            err = argument_validation_error(name, tool.parameters, arguments or {}, cause)
            return tool.fn_metadata.convert_result(_to_json_text(err.to_dict(self._diag_config)))


def create_mcp_server(
    config: ServerConfig | None = None,
    service: DiagnosticService | None = None,
) -> MCPServer:
    """Create and configure an MCPServer (mcp 2.x) instance for the selected ablation profile."""
    cfg = config or (service.config if service is not None else ServerConfig.from_env())
    if cfg.ablation_profile == "E" and (cfg.pool_min_size, cfg.pool_max_size) != (1, 1):
        # One session for the whole agent run, like a community server reusing its idle
        # client: session state the agent creates through execute_sql (hypopg's hypothetical
        # indexes, which survive ROLLBACK) must be visible on every later call. With a larger
        # pool, consecutive calls alternated between two backends (pool check-in resets run in
        # the background), so a hypothetical index showed up in every second EXPLAIN only.
        cfg = dataclasses.replace(cfg, pool_min_size=1, pool_max_size=1)
    svc = service or DiagnosticService(cfg)
    # Server-level instructions name only tools this profile registers (the benchmark harness
    # does not forward them to the model; other MCP clients may).
    validate_with = {
        "E": "",
        "D": "; use simulate_indexes, check_query_equivalence and compare_query_plans to validate fixes",
    }.get(cfg.ablation_profile, "; use simulate_indexes and compare_queries to validate fixes")
    instructions = (
        "PostgreSQL slow-query diagnostic MCP server. Read-only by design: never attempts "
        f"DDL, DML mutations, VACUUM, or ANALYZE{validate_with}."
    )
    if cfg.ablation_profile == "E":
        mcp = MCPServer(name="pg-diag-mcp", instructions=instructions)
    else:
        mcp = _GuidedArgumentsServer(name="pg-diag-mcp", instructions=instructions, diag_config=cfg)

    if cfg.ablation_profile in {"A", "B", "C"}:
        _register_ergonomic_tools(mcp, svc)
    elif cfg.ablation_profile == "D":
        _register_fine_grained_tools(mcp, svc)
    elif cfg.ablation_profile == "E":
        _register_baseline_execute_sql(mcp, svc)
    else:
        raise ValueError(f"Unsupported ablation_profile={cfg.ablation_profile!r}")

    return mcp


def _register_ergonomic_tools(mcp: MCPServer, svc: DiagnosticService) -> None:
    @mcp.tool()
    def db_overview(detail: DetailLevel = "summary") -> str:
        """Inspect PostgreSQL version, extensions (`pg_stat_statements`, `hypopg`, `pgstattuple`),
        key planner/vacuum settings, database size, top tables (with `pgstattuple_approx` bloat on
        the largest tables or dead-tuple tables), and 3-signal stale-statistics anomalies.

        WHEN TO USE:
        - Call ONCE at the start of a diagnostic session when you do not yet know the PG version,
          installed extensions, or overall schema/health state.

        WHEN NOT TO USE:
        - Do NOT call repeatedly, and do NOT use this to inspect column definitions or index
          expressions of a known table (use `get_query_context` or `inspect_table` instead).
        """
        return _to_json_text(svc.db_overview(detail=detail))

    @mcp.tool()
    def find_slow_queries(
        sort_by: SlowQuerySortBy = "total_time",
        page_size: int = 10,
        cursor: str | None = None,
        min_calls: int = 1,
        include_system: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """Fetch paginated slow queries from `pg_stat_statements` with stable `query_id` handles.

        DEGRADATION PRIORITY (when `pg_stat_statements` is unavailable):
        1. User-provided SQL -> pass `sql=...` directly to `get_query_context` / `explain_query`.
        2. `auto_explain` or slow query logs (`log_min_duration_statement`).
        3. `pg_stat_activity` live snapshot (limitations: instantaneous snapshot misses finished
           slow queries and cumulative frequent queries, truncates SQL at `track_activity_query_size`,
           and requires `pg_read_all_stats` privilege).

        WHEN TO USE:
        - When the user has NOT given you a specific slow SQL query and asks you to discover
          top database bottlenecks.

        OWN-ROLE FILTER: with include_system=False (default), statements executed by your own
        database role (your EXPLAIN / comparison runs) are hidden; `hidden_own_role_statements`
        reports how many. Only if `hidden_own_role_note` appears (nothing from any other role
        is visible) does the application probably share your role: then retry with
        include_system=True. Otherwise do not widen — you would only see your own executions.

        WHEN NOT TO USE:
        - Do NOT call when you already have the target slow SQL text — go straight to
          `get_query_context(sql=...)`.
        """
        return _to_json_text(
            svc._safe_call(
                fg_find_slow_queries,
                sort_by=sort_by,
                page_size=page_size,
                cursor=cursor,
                min_calls=min_calls,
                include_system=include_system,
                detail=detail,
            )
        )

    @mcp.tool()
    def get_query_context(
        sql: str | None = None,
        query_id: str | None = None,
        mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """One-stop context gatherer: resolves `sql` or `query_id`, extracts referenced tables,
        runs a safe summarized `EXPLAIN` (with optional `auto_sample` from `pg_stats`), and
        bundles columns, indexes, `pgstattuple_approx` bloat, and statistics for every referenced
        table in 1 call.

        WHEN TO USE:
        - Your primary starting tool whenever you have a specific `sql` or `query_id` to diagnose.

        WHEN NOT TO USE:
        - Do NOT expect pre-computed root causes — this tool only aggregates factual plan and
          catalog evidence for your own reasoning.
        - Do NOT use to test candidate fixes (use `simulate_indexes` or `compare_queries` instead).
        """
        return _to_json_text(
            svc.get_query_context(
                sql=sql,
                query_id=query_id,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
        )

    @mcp.tool()
    def explain_query(
        sql: str | None = None,
        query_id: str | None = None,
        mode: ExplainMode = "estimate",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """Run a distilled `EXPLAIN` reporting exclusive per-node `BUFFERS`, hottest nodes,
        large sequential scans, row-estimation mismatches, and disk spills (never raw PG JSON).

        MODES & `auto_sample`:
        - `generic`: PostgreSQL 16+ `EXPLAIN (GENERIC_PLAN)` for `$1, $2` queries without params.
        - `estimate` / `analyze`: Planner-only cost or rolled-back execution with `BUFFERS`.
        - `auto_sample=True`: Deterministically samples high-frequency (`most_common_vals`) and
          low-frequency (`histogram_bounds` non-MCV) values from `pg_stats` (zero random sampling),
          highlights `plans_differ` when skew flips the plan, and automatically falls back to
          `GENERIC_PLAN` (`sampling: "fallback_generic"`) when `sqlglot` cannot map a parameter
          to a column (`LIMIT $1`, `func($1)`, `IN (...)`).

        WHEN TO USE:
        - When testing `$n` parameter skew via `auto_sample=True` or re-explaining with explicit
          `params` (`mode='analyze'`).

        WHEN NOT TO USE:
        - On initial triage of an unfamiliar multi-table query (use `get_query_context`).
        - Never pass `CREATE INDEX`, `VACUUM`, `ANALYZE`, or `EXPLAIN ...` wrapper keywords.
        """
        return _to_json_text(
            svc._safe_call(
                fg_explain_query,
                sql=sql,
                query_id=query_id,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
        )

    @mcp.tool()
    def inspect_table(
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> str:
        """Inspect a single table's columns, exact data types, existing index definitions & scan
        counts, heap/index sizes, `pgstattuple_approx` dead-tuple bloat, 3-signal stale-stats
        indicators, and `pg_stats` column cardinality/skew (`detail='full'` includes top MCVs).

        WHEN TO USE:
        - When you need `detail='full'` column value distributions (MCVs) or when inspecting a
          table not already returned by `get_query_context`.

        WHEN NOT TO USE:
        - Do NOT call redundantly with `detail='summary'` for tables already included in a
          prior `get_query_context` response.
        """
        return _to_json_text(
            svc.inspect_table(
                table_name=table_name,
                schema_name=schema_name,
                detail=detail,
            )
        )

    @mcp.tool()
    def simulate_indexes(
        sql: str,
        index_ddls: list[str],
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> str:
        """Virtually create 1–3 candidate indexes via `hypopg` on the same DB connection (zero
        disk writes, zero locks) and compare before/after total cost, plan tree, chosen indexes,
        and estimated added index byte size.

        WHEN TO USE:
        - ALWAYS call before recommending `fix_type='index'` (max 3 indexes allowed) to confirm
          the planner selects your proposed index and keeps index byte overhead reasonable.

        WHEN NOT TO USE:
        - Cannot simulate `VACUUM` or `ANALYZE` maintenance fixes, and cannot run `EXPLAIN ANALYZE`
          because virtual indexes have no physical pages (use `compare_queries` for SQL rewrites).
        """
        return _to_json_text(
            svc.simulate_indexes(
                sql=sql,
                index_ddls=index_ddls,
                params=params,
                detail=detail,
            )
        )

    @mcp.tool()
    def compare_queries(
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> str:
        """Execute `original_sql` and `rewritten_sql` inside one `REPEATABLE READ` read-only
        transaction to verify (1) multiset result equivalence (order-independent, numeric value
        equality via `trim_scale()`, float tolerance) and (2) `BUFFERS` reduction (`shared_buffers`
        is the primary metric; `wall_time_speedup_x` is warmed and marked `indicative_only`).

        WHEN TO USE:
        - ALWAYS call before recommending `fix_type='rewrite'` to prove semantic equivalence and
          measurable `shared_buffers` reduction.

        WHEN NOT TO USE:
        - Only accepts single read-only `SELECT` queries. Never pass DDL, DML, or maintenance SQL.
        """
        return _to_json_text(
            svc.compare_queries(
                original_sql=original_sql,
                rewritten_sql=rewritten_sql,
                params=params,
                detail=detail,
            )
        )


def _register_fine_grained_tools(mcp: MCPServer, svc: DiagnosticService) -> None:
    """Ablation Profile D: 13 fine-grained tools reusing Profile A's exact underlying logic."""

    @mcp.tool()
    def get_server_and_settings(detail: DetailLevel = "summary") -> str:
        """Return PostgreSQL version, extensions (`pg_stat_statements`, `hypopg`, `pgstattuple`),
        and key planner/vacuum settings.

        WHEN TO USE:
        - Call ONCE at the start of a diagnostic session when you do not yet know the PG version
          or installed extensions.

        WHEN NOT TO USE:
        - Do NOT call repeatedly, and do NOT use this to inspect a known table (use
          `get_table_schema` / `get_table_indexes` / `get_table_size_and_health` instead).
        """
        return _to_json_text(svc.get_server_and_settings(detail=detail))

    @mcp.tool()
    def get_database_metrics(detail: DetailLevel = "summary") -> str:
        """Return database size, cache hit percentage, temp files, deadlocks, and unused index count.

        WHEN TO USE:
        - Call ONCE at the start of a diagnostic session to understand overall database health.

        WHEN NOT TO USE:
        - Do NOT call repeatedly; it does not describe any individual query or table.
        """
        return _to_json_text(svc.get_database_metrics(detail=detail))

    @mcp.tool()
    def list_tables_health(detail: DetailLevel = "summary") -> str:
        """Return top user tables (with `pgstattuple_approx` bloat on the largest tables or
        dead-tuple tables) and tables flagged by 3-signal stale-statistics anomalies.

        WHEN TO USE:
        - Call ONCE at the start of a diagnostic session when you do not yet know the overall
          schema/health state.

        WHEN NOT TO USE:
        - Do NOT call repeatedly, and do NOT use this to inspect column definitions or index
          expressions of a known table (use `get_table_schema` / `get_table_indexes` instead).
        """
        return _to_json_text(svc.list_tables_health(detail=detail))

    @mcp.tool()
    def find_slow_queries(
        sort_by: SlowQuerySortBy = "total_time",
        page_size: int = 10,
        cursor: str | None = None,
        min_calls: int = 1,
        include_system: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """Fetch paginated slow queries from `pg_stat_statements` with stable `query_id` handles.

        DEGRADATION PRIORITY (when `pg_stat_statements` is unavailable):
        1. User-provided SQL -> pass `sql=...` directly to `parse_query_targets` / `explain_query`.
        2. `auto_explain` or slow query logs (`log_min_duration_statement`).
        3. `pg_stat_activity` live snapshot (limitations: instantaneous snapshot misses finished
           slow queries and cumulative frequent queries, truncates SQL at `track_activity_query_size`,
           and requires `pg_read_all_stats` privilege).

        WHEN TO USE:
        - When the user has NOT given you a specific slow SQL query and asks you to discover
          top database bottlenecks.

        OWN-ROLE FILTER: with include_system=False (default), statements executed by your own
        database role (your EXPLAIN / comparison runs) are hidden; `hidden_own_role_statements`
        reports how many. Only if `hidden_own_role_note` appears (nothing from any other role
        is visible) does the application probably share your role: then retry with
        include_system=True. Otherwise do not widen — you would only see your own executions.

        WHEN NOT TO USE:
        - Do NOT call when you already have the target slow SQL text — go straight to
          `parse_query_targets(sql=...)`.
        """
        return _to_json_text(
            svc._safe_call(
                fg_find_slow_queries,
                sort_by=sort_by,
                page_size=page_size,
                cursor=cursor,
                min_calls=min_calls,
                include_system=include_system,
                detail=detail,
            )
        )

    @mcp.tool()
    def parse_query_targets(
        sql: str | None = None,
        query_id: str | None = None,
        mode: Literal["auto", "generic", "estimate", "analyze"] = "auto",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """Resolve `sql` or `query_id`, extract `$n` placeholders, and list referenced base tables.

        WHEN TO USE:
        - Your primary starting tool whenever you have a specific `sql` or `query_id` to diagnose:
          follow up with `explain_query` and the per-table tools (`get_table_schema`,
          `get_table_indexes`, `get_table_size_and_health`, `get_table_column_stats`).

        WHEN NOT TO USE:
        - Do NOT expect pre-computed root causes — these tools only report factual plan and
          catalog evidence for your own reasoning.
        - Do NOT use to test candidate fixes (use `simulate_indexes`, `check_query_equivalence`,
          or `compare_query_plans` instead).
        """
        return _to_json_text(
            svc.parse_query_targets(
                sql=sql,
                query_id=query_id,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
        )

    @mcp.tool()
    def explain_query(
        sql: str | None = None,
        query_id: str | None = None,
        mode: ExplainMode = "estimate",
        params: list[Any] | None = None,
        auto_sample: bool = False,
        detail: DetailLevel = "summary",
    ) -> str:
        """Run a distilled `EXPLAIN` reporting exclusive per-node `BUFFERS`, hottest nodes,
        large sequential scans, row-estimation mismatches, and disk spills (never raw PG JSON).

        MODES & `auto_sample`:
        - `generic`: PostgreSQL 16+ `EXPLAIN (GENERIC_PLAN)` for `$1, $2` queries without params.
        - `estimate` / `analyze`: Planner-only cost or rolled-back execution with `BUFFERS`.
        - `auto_sample=True`: Deterministically samples high-frequency (`most_common_vals`) and
          low-frequency (`histogram_bounds` non-MCV) values from `pg_stats` (zero random sampling),
          highlights `plans_differ` when skew flips the plan, and automatically falls back to
          `GENERIC_PLAN` (`sampling: "fallback_generic"`) when `sqlglot` cannot map a parameter
          to a column (`LIMIT $1`, `func($1)`, `IN (...)`).

        WHEN TO USE:
        - After `parse_query_targets`, to see the plan; when testing `$n` parameter skew via
          `auto_sample=True` or re-explaining with explicit `params` (`mode='analyze'`).

        WHEN NOT TO USE:
        - Never pass `CREATE INDEX`, `VACUUM`, `ANALYZE`, or `EXPLAIN ...` wrapper keywords.
        """
        return _to_json_text(
            svc._safe_call(
                fg_explain_query,
                sql=sql,
                query_id=query_id,
                mode=mode,
                params=params,
                auto_sample=auto_sample,
                detail=detail,
            )
        )

    @mcp.tool()
    def get_table_schema(
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> str:
        """Return column names, exact SQL data types, nullability, and defaults for a table.

        WHEN TO USE:
        - For every table referenced by the query you are diagnosing (e.g. to spot implicit
          type casts between a column and the compared value).

        WHEN NOT TO USE:
        - Do NOT call redundantly for a table whose schema you already retrieved.
        """
        return _to_json_text(
            svc.get_table_schema(table_name=table_name, schema_name=schema_name, detail=detail)
        )

    @mcp.tool()
    def get_table_indexes(
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> str:
        """Return existing index definitions, sizes, validity, and scan counts for a table.

        WHEN TO USE:
        - For every table referenced by the query, before proposing any new index.

        WHEN NOT TO USE:
        - Do NOT call redundantly for a table whose indexes you already retrieved.
        """
        return _to_json_text(
            svc.get_table_indexes(table_name=table_name, schema_name=schema_name, detail=detail)
        )

    @mcp.tool()
    def get_table_size_and_health(
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> str:
        """Return heap/index sizes, `pgstattuple_approx` dead-tuple bloat, and 3-signal
        stale-stats indicators for a table.

        WHEN TO USE:
        - For every table referenced by the query, to check bloat and statistics freshness.

        WHEN NOT TO USE:
        - Do NOT call redundantly for a table whose health you already retrieved.
        """
        return _to_json_text(
            svc.get_table_size_and_health(
                table_name=table_name, schema_name=schema_name, detail=detail
            )
        )

    @mcp.tool()
    def get_table_column_stats(
        table_name: str,
        schema_name: str = "public",
        detail: DetailLevel = "summary",
    ) -> str:
        """Return `pg_stats` column cardinality/skew, null fraction, and correlation
        (`detail='full'` includes top MCVs).

        WHEN TO USE:
        - When you need `detail='full'` column value distributions (MCVs), e.g. to judge
          selectivity or parameter skew.

        WHEN NOT TO USE:
        - Do NOT call redundantly with `detail='summary'` for a table you already retrieved.
        """
        return _to_json_text(
            svc.get_table_column_stats(
                table_name=table_name, schema_name=schema_name, detail=detail
            )
        )

    @mcp.tool()
    def simulate_indexes(
        sql: str,
        index_ddls: list[str],
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> str:
        """Virtually create 1–3 candidate indexes via `hypopg` on the same DB connection (zero
        disk writes, zero locks) and compare before/after total cost, plan tree, chosen indexes,
        and estimated added index byte size.

        WHEN TO USE:
        - ALWAYS call before recommending `fix_type='index'` (max 3 indexes allowed) to confirm
          the planner selects your proposed index and keeps index byte overhead reasonable.

        WHEN NOT TO USE:
        - Cannot simulate `VACUUM` or `ANALYZE` maintenance fixes, and cannot run `EXPLAIN ANALYZE`
          because virtual indexes have no physical pages (use `check_query_equivalence` and
          `compare_query_plans` for SQL rewrites).
        """
        return _to_json_text(
            svc._safe_call(
                fg_simulate_indexes,
                sql=sql,
                index_ddls=index_ddls,
                params=params,
                detail=detail,
            )
        )

    @mcp.tool()
    def check_query_equivalence(
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> str:
        """Execute `original_sql` and `rewritten_sql` inside one `REPEATABLE READ` read-only
        transaction to verify multiset result equivalence (order-independent, numeric value
        equality via `trim_scale()`, float tolerance).

        WHEN TO USE:
        - ALWAYS call before recommending `fix_type='rewrite'` to prove semantic equivalence
          (and call `compare_query_plans` to prove measurable `shared_buffers` reduction).

        WHEN NOT TO USE:
        - Only accepts single read-only `SELECT` queries. Never pass DDL, DML, or maintenance SQL.
        """
        return _to_json_text(
            svc.check_query_equivalence(
                original_sql=original_sql,
                rewritten_sql=rewritten_sql,
                params=params,
                detail=detail,
            )
        )

    @mcp.tool()
    def compare_query_plans(
        original_sql: str,
        rewritten_sql: str,
        params: list[Any] | None = None,
        detail: DetailLevel = "summary",
    ) -> str:
        """Compare warmed `EXPLAIN (ANALYZE, BUFFERS)` plans of `original_sql` and
        `rewritten_sql`: `BUFFERS` reduction (`shared_buffers` is the primary metric;
        `wall_time_speedup_x` is warmed and marked `indicative_only`).

        WHEN TO USE:
        - ALWAYS call before recommending `fix_type='rewrite'` to prove measurable
          `shared_buffers` reduction (and call `check_query_equivalence` to prove equivalence).

        WHEN NOT TO USE:
        - Only accepts single read-only `SELECT` queries. Never pass DDL, DML, or maintenance SQL.
        """
        return _to_json_text(
            svc.compare_query_plans(
                original_sql=original_sql,
                rewritten_sql=rewritten_sql,
                params=params,
                detail=detail,
            )
        )


def _register_baseline_execute_sql(mcp: MCPServer, svc: DiagnosticService) -> None:
    """Ablation Profile E: community-style single read-only SQL tool (50k-char cap)."""

    @mcp.tool()
    def execute_sql(sql: str) -> str:
        """Execute a single read-only PostgreSQL query (`SELECT`, `SHOW`, or `EXPLAIN`) and return
        rows (capped at 50,000 characters as a safety fallback)."""
        return _to_json_text(svc.execute_sql(sql=sql))
