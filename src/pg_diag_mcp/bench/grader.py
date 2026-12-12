"""Deterministic objective grader for `submit_diagnosis` payloads (DESIGN.md section 4.2).

Each grading run uses a fresh clone in the scenario's fault state (no workload replay):

1. Measure the target query's blocks = `shared hit + read + temp read + written` of the root
   plan node (`EXPLAIN (ANALYZE, BUFFERS)` in a READ ONLY transaction, second of two runs so
   hint-bit writes are excluded). Temp blocks make sort / hash spills measurable.
   (Before that, a `fix_type` outside the scenario's `allowed_fix_types` -- default per root
   cause: no `rewrite` for stale / missing statistics -- is graded `fail`, nothing applied.)
2. Apply the submitted fix:
   - `index`: 1-3 validated `CREATE [UNIQUE] INDEX` statements; afterwards the scenario's
     statistics are re-imported (CREATE INDEX overwrote `reltuples`, and a real ANALYZE
     would silently repair stale statistics). Records `added_index_bytes`.
   - `maintenance`: `VACUUM [FULL]`, `REINDEX {INDEX|TABLE}` and `CLUSTER` on user relations
     run for real (deterministic physical work). `ANALYZE` -- alone or as a VACUUM option --
     is never executed; the scenario's precomputed post-ANALYZE statistics are imported for
     the named tables / columns. A missing post-ANALYZE file makes the result `ungradable`.
   - `rewrite`: exactly one SELECT; multiset-equivalent to the original under EVERY workload
     parameter set (read-only role, REPEATABLE READ READ ONLY), then measured like the rest.
     A rewrite may keep the `$n` that pg_stat_statements put in place of the target's
     constants (agents only see the normalized text): those placeholders are bound to the
     constants' values (`normalized_constants`).
   - `config`: allow-listed `SET` / `RESET` / `ALTER {SYSTEM|DATABASE|ROLE} SET|RESET`
     statements, graded as the equivalent session setting (RESET/DEFAULT = server default),
     read back from pg_settings and range-checked; `enable_*` only when switched on.
3. Re-measure; pass iff the reduction of the scenario's metric reaches `min_reduction_pct`.
   Metric `blocks` (default) as above; metric `rows` = rows processed by all plan nodes
   (actual rows x loops plus rows removed by filters / rechecks), for CPU-bound faults
   such as a nested loop that re-reads an in-memory inner side (no extra block reads).
   The rows metric is approximate under many loops: EXPLAIN reports per-loop averages and
   rounds `Rows Removed by ...` to an integer (see `_plan_rows`).
`root_cause` correctness is reported separately as the secondary metric.
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import psycopg
from psycopg.types.string import StrDumperUnknown

from pg_diag_mcp.bench.db_manager import ClonedDatabase
from pg_diag_mcp.bench.scenarios import (
    ReferenceFix,
    Scenario,
    ScenarioError,
    ScenarioRunner,
)
from pg_diag_mcp.bench.stats_io import (
    load_stats_snapshot,
    restore_stats_file,
    restore_stats_snapshot,
)
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError
from pg_diag_mcp.models import MAX_RECOMMENDED_INDEXES, DiagnosisSubmission
from pg_diag_mcp.safety import (
    analyze_sql,
    bind_positional_params,
    ensure_read_only_select,
    validate_index_ddl,
)
from pg_diag_mcp.tools.query_comparator import compute_equivalence_on_cursor

_IDENT = r'(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*)'
_QUALIFIED = rf"{_IDENT}(?:\s*\.\s*{_IDENT})?"
_COLS = rf"\(\s*{_IDENT}(?:\s*,\s*{_IDENT})*\s*\)"
_TARGET_ITEM = rf"(?P<table>{_QUALIFIED})(?:\s*(?P<cols>{_COLS}))?"
_TARGET_ITEM_RE = re.compile(_TARGET_ITEM)
_TARGET_LIST_RE = re.compile(
    rf"^\s*{_QUALIFIED}(?:\s*{_COLS})?(?:\s*,\s*{_QUALIFIED}(?:\s*{_COLS})?)*\s*$"
)
_OPTS_RE = re.compile(r"^\s*\((?P<opts>[^)]*)\)(?P<rest>.*)$", re.DOTALL)
_HEAD_RE = re.compile(r"^\s*(?P<kw>VACUUM|ANALY[SZ]E|REINDEX|CLUSTER)\b(?P<rest>.*)$", re.I | re.DOTALL)
_SYSTEM_SCHEMAS = {"pg_catalog", "information_schema", "pg_toast"}
# Upper bound for one submitted CREATE INDEX / VACUUM / REINDEX / CLUSTER on a trial clone: far
# above what any scenario needs, low enough that a pathological fix cannot hang a trial.
FIX_STATEMENT_TIMEOUT = "300s"

# Options that are executed as written (value kept). ANALYZE / VERBOSE are handled separately.
_VACUUM_EXEC_OPTS = {
    "FULL", "FREEZE", "DISABLE_PAGE_SKIPPING", "SKIP_LOCKED", "INDEX_CLEANUP",
    "PROCESS_MAIN", "PROCESS_TOAST", "TRUNCATE", "SKIP_DATABASE_STATS",
}
_ANALYZE_OPTS = {"VERBOSE", "SKIP_LOCKED", "BUFFER_USAGE_LIMIT"}
_BOOL_VALUE_RE = re.compile(r"^(?:true|false|on|off|0|1|auto)$", re.I)
_SIZE_VALUE_RE = re.compile(r"^'?\d+\s*(?:kB|MB|GB)?'?$", re.I)
_REINDEX_OPTS = {"VERBOSE", "CONCURRENTLY"}


class GradingError(ValueError):
    """A submitted statement is not acceptable for its declared fix_type."""


class UngradableError(RuntimeError):
    """The scenario lacks an artifact needed to grade this (valid) submission."""


@dataclass
class GradeResult:
    scenario_id: str
    fix_type: str
    status: str  # "pass" | "fail" | "invalid_submission" | "ungradable"
    reason: str
    root_cause_correct: bool | None = None
    # Blocks = shared hit + shared read + temp read + temp written (root plan node).
    baseline_blocks: int | None = None
    post_fix_blocks: int | None = None
    block_reduction_pct: float | None = None
    # Rows processed by all plan nodes (see _plan_rows); always recorded.
    baseline_rows: int | None = None
    post_fix_rows: int | None = None
    # The metric the pass/fail decision used and its reduction.
    metric: str = "blocks"
    reduction_pct: float | None = None
    added_index_bytes: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_semicolon(stmt: str) -> str:
    return stmt.strip().rstrip(";").strip()


def _unquote(ident: str) -> str:
    ident = ident.strip()
    return ident[1:-1] if ident.startswith('"') else ident.lower()


def _bare_table_name(qualified: str) -> str:
    return _unquote(re.split(r"\s*\.\s*", qualified.strip())[-1])


def _check_not_system(qualified: str, stmt: str) -> None:
    parts = re.split(r"\s*\.\s*", qualified.strip())
    if len(parts) == 2 and _unquote(parts[0]) in _SYSTEM_SCHEMAS:
        raise GradingError(f"System catalogs cannot be targeted: {stmt!r}")


@dataclass(frozen=True)
class AnalyzeTarget:
    table: str  # as written (possibly schema-qualified)
    columns: tuple[str, ...] | None  # None = all columns


def _parse_targets(rest: str, stmt: str) -> list[AnalyzeTarget]:
    rest = rest.strip()
    if not rest:
        return []
    if not _TARGET_LIST_RE.match(rest):
        raise GradingError(f"Unsupported table list in maintenance statement: {stmt!r}")
    out: list[AnalyzeTarget] = []
    for m in _TARGET_ITEM_RE.finditer(rest):
        table = " ".join(m.group("table").split())
        _check_not_system(table, stmt)
        cols = m.group("cols")
        out.append(
            AnalyzeTarget(
                table=table,
                columns=tuple(_unquote(c) for c in cols.strip("() \t\n").split(",")) if cols else None,
            )
        )
    return out


def _parse_option_list(raw: str, allowed: set[str], stmt: str) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for item in raw.split(","):
        words = item.split()
        if not words:
            continue
        name = words[0].upper()
        if name == "ANALYSE":
            name = "ANALYZE"
        if name not in allowed or len(words) > 2:
            raise GradingError(f"Unsupported option {item.strip()!r} in {stmt!r}")
        value = words[1] if len(words) == 2 else None
        if value is not None:
            value_re = _SIZE_VALUE_RE if name == "BUFFER_USAGE_LIMIT" else _BOOL_VALUE_RE
            if not value_re.match(value):
                raise GradingError(f"Unsupported value {value!r} for option {name} in {stmt!r}")
        out.append((name, value))
    return out


def _opt_enabled(value: str | None) -> bool:
    return value is None or value.lower() in {"true", "on", "1", "yes"}


@dataclass(frozen=True)
class MaintenanceAction:
    kind: str  # "vacuum" | "analyze" | "reindex" | "cluster"
    sql: str | None  # statement actually executed (ANALYZE parts stripped); None = nothing
    analyze_targets: list[AnalyzeTarget] | None  # post-ANALYZE stats to import; [] = all tables
    # Relations named by the statement; resolved in the clone before anything is executed.
    relations: tuple[str, ...] = ()

    @property
    def analyze_tables(self) -> list[str] | None:
        return None if self.analyze_targets is None else [t.table for t in self.analyze_targets]


def _parse_analyze(rest: str, stmt: str) -> MaintenanceAction:
    m = _OPTS_RE.match(rest)
    if m:
        _parse_option_list(m.group("opts"), _ANALYZE_OPTS, stmt)
        rest = m.group("rest")
    rest = re.sub(r"^\s*VERBOSE\b", "", rest, flags=re.I)
    targets = _parse_targets(rest, stmt)
    return MaintenanceAction(
        kind="analyze",
        sql=None,
        analyze_targets=targets,
        relations=tuple(t.table for t in targets),
    )


def _parse_vacuum(rest: str, stmt: str) -> MaintenanceAction:
    opts: list[tuple[str, str | None]] = []
    m = _OPTS_RE.match(rest)
    if m:
        opts = _parse_option_list(
            m.group("opts"), _VACUUM_EXEC_OPTS | {"ANALYZE", "VERBOSE"}, stmt
        )
        rest = m.group("rest")
    else:
        kw = re.match(r"^((?:\s+(?:FULL|FREEZE|VERBOSE|ANALYZE|ANALYSE)\b)*)(.*)$", rest, re.I | re.DOTALL)
        assert kw is not None
        opts = [("ANALYZE" if w.upper() == "ANALYSE" else w.upper(), None) for w in kw.group(1).split()]
        rest = kw.group(2)
    targets = _parse_targets(rest, stmt)
    wants_analyze = any(n == "ANALYZE" and _opt_enabled(v) for n, v in opts)
    if any(t.columns for t in targets) and not wants_analyze:
        raise GradingError(f"A column list requires the ANALYZE option: {stmt!r}")

    if not targets and any(n == "FULL" and _opt_enabled(v) for n, v in opts):
        # A database-wide VACUUM FULL rewrites every system catalog (incl. shared ones).
        raise GradingError(f"VACUUM FULL must name the table(s) to rewrite: {stmt!r}")

    exec_opts = [(n, v) for n, v in opts if n not in {"ANALYZE", "VERBOSE"}]
    sql_text = "VACUUM"
    if exec_opts:
        sql_text += " (" + ", ".join(n if v is None else f"{n} {v}" for n, v in exec_opts) + ")"
    if targets:
        sql_text += " " + ", ".join(t.table for t in targets)
    return MaintenanceAction(
        kind="vacuum",
        sql=sql_text,
        analyze_targets=(targets if wants_analyze else None),
        relations=tuple(t.table for t in targets),
    )


def _parse_reindex(rest: str, stmt: str) -> MaintenanceAction:
    m = _OPTS_RE.match(rest)
    if m:
        _parse_option_list(m.group("opts"), _REINDEX_OPTS, stmt)
        rest = m.group("rest")
    m2 = re.match(
        rf"^\s*(?P<kind>INDEX|TABLE)\s+(?:CONCURRENTLY\s+)?(?P<name>{_QUALIFIED})\s*$",
        rest,
        re.I | re.DOTALL,
    )
    if not m2:
        raise GradingError(f"Only REINDEX INDEX <name> / REINDEX TABLE <name> are accepted: {stmt!r}")
    name = " ".join(m2.group("name").split())
    _check_not_system(name, stmt)
    # CONCURRENTLY builds the same index; the plain form is simpler and deterministic.
    return MaintenanceAction(
        kind="reindex",
        sql=f"REINDEX {m2.group('kind').upper()} {name}",
        analyze_targets=None,
        relations=(name,),
    )


def _parse_cluster(rest: str, stmt: str) -> MaintenanceAction:
    m = _OPTS_RE.match(rest)
    if m:
        _parse_option_list(m.group("opts"), {"VERBOSE"}, stmt)
        rest = m.group("rest")
    rest = re.sub(r"^\s*VERBOSE\b", "", rest, flags=re.I)
    m2 = re.match(
        rf"^\s*(?P<table>{_QUALIFIED})(?:\s+USING\s+(?P<index>{_IDENT}))?\s*$", rest, re.I | re.DOTALL
    )
    if not m2:
        raise GradingError(f"Only CLUSTER <table> [USING <index>] is accepted: {stmt!r}")
    table = " ".join(m2.group("table").split())
    _check_not_system(table, stmt)
    sql_text = f"CLUSTER {table}" + (f" USING {m2.group('index')}" if m2.group("index") else "")
    names = (table,) + ((m2.group("index"),) if m2.group("index") else ())
    return MaintenanceAction(kind="cluster", sql=sql_text, analyze_targets=None, relations=names)


def parse_maintenance_statement(stmt: str) -> MaintenanceAction:
    """Accept VACUUM / ANALYZE / REINDEX {INDEX|TABLE} / CLUSTER on user tables only.

    `ANALYZE` (standalone or as a VACUUM option) is never executed; it becomes an import of
    the scenario's precomputed post-ANALYZE statistics. Everything else runs for real.
    """
    cleaned = _strip_semicolon(stmt)
    if ";" in cleaned:
        raise GradingError(f"One statement per list entry, got {stmt!r}")
    m = _HEAD_RE.match(cleaned)
    if not m:
        raise GradingError(
            f"Maintenance fixes accept only VACUUM / ANALYZE / REINDEX / CLUSTER, got {stmt!r}"
        )
    kw = m.group("kw").upper()
    rest = m.group("rest")
    if kw.startswith("ANALY"):
        return _parse_analyze(rest, stmt)
    if kw == "VACUUM":
        return _parse_vacuum(rest, stmt)
    if kw == "REINDEX":
        return _parse_reindex(rest, stmt)
    return _parse_cluster(rest, stmt)


def _text_params(params: Sequence[Any]) -> list[Any]:
    return [None if p is None else str(p) for p in params]


_SET_CONFIG_RE = re.compile(r"\bset_config\b", re.I)


def _bind_graded_query(sql_text: str, params: Sequence[Any]) -> tuple[str, Any]:
    """Validate a graded SELECT and bind its `$n` parameters (shared by blocks and timing)."""
    if _SET_CONFIG_RE.search(sql_text):
        # Defense in depth (safety.py also forbids it): set_config() inside the measured
        # SELECT would change planner GUCs, e.g. enable_nestloop=off, bypassing the config
        # rules and "fixing" any statistics scenario.
        raise GradingError("set_config() is not allowed in graded queries")
    try:
        analyzed = analyze_sql(sql_text)
        ensure_read_only_select(analyzed, "grader")
        bound, bound_params = bind_positional_params(
            analyzed.normalized_sql, analyzed.placeholders, _text_params(params)
        )
    except DiagnosticToolError as exc:
        raise GradingError(exc.message) from exc
    return bound, bound_params  # params may be None for a parameterless query


def time_query(
    clone: ClonedDatabase,
    sql_text: str,
    params: Sequence[Any],
    *,
    config: Sequence[ConfigAction] = (),
    runs: int = 5,
) -> dict[str, Any]:
    """Wall-clock latency of a plain execution (no EXPLAIN), as the application sees it.

    One warm-up execution, then the median of `runs` executions on one fresh connection,
    fetching every row. Used only by the author self-check: EXPLAIN ANALYZE's per-node
    timing adds overhead proportional to row/loop counts, which inflates exactly the
    nested-loop / per-row-subplan plans that scenarios are about, and a single run is noisy.
    """
    bound, bound_params = _bind_graded_query(sql_text, params)
    config = resolve_config_actions(clone, config)
    samples: list[float] = []
    # The read-only role runs the (possibly model-written) query: the superuser never does.
    with psycopg.connect(clone.readonly_dsn, autocommit=True) as conn:
        conn.adapters.register_dumper(str, StrDumperUnknown)
        conn.prepare_threshold = None
        with conn.cursor() as cur:
            if config:
                apply_config_actions(cur, config)
            with conn.transaction():
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL statement_timeout = '180s'")
                for i in range(runs + 1):
                    start = time.perf_counter()
                    cur.execute(bound, bound_params)
                    cur.fetchall()
                    if i > 0:  # run 0 is the warm-up (hint bits, cold caches)
                        samples.append((time.perf_counter() - start) * 1000.0)
    return {"median_ms": round(statistics.median(samples), 3), "samples_ms": [round(s, 3) for s in samples]}


def measure_query(
    clone: ClonedDatabase,
    sql_text: str,
    params: Sequence[Any],
    *,
    config: Sequence[ConfigAction] = (),
) -> dict[str, Any]:
    """EXPLAIN (ANALYZE, BUFFERS) a SELECT twice and report run 2.

    Each run uses a FRESH connection of the clone's read-only role and its own READ ONLY
    transaction, so nothing the query does in run 1 (hint bits aside) can change how run 2 is
    planned. The metric is
    `shared hit + shared read + temp read + temp written` of the root node, so sort / hash
    spills count. Validated config actions are applied to each run's session first.
    """
    bound, bound_params = _bind_graded_query(sql_text, params)
    config = resolve_config_actions(clone, config)
    settings: dict[str, str] = {}
    plan: dict[str, Any] = {}
    for _ in range(2):
        # The read-only role runs the (possibly model-written) query: the superuser never does.
        with psycopg.connect(clone.readonly_dsn, autocommit=True) as conn:
            conn.adapters.register_dumper(str, StrDumperUnknown)
            conn.prepare_threshold = None
            with conn.cursor() as cur:
                if config:
                    settings = apply_config_actions(cur, config)
                with conn.transaction():
                    cur.execute("SET TRANSACTION READ ONLY")
                    cur.execute("SET LOCAL statement_timeout = '180s'")
                    cur.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {bound}", bound_params)
                    row = cur.fetchone()
                    plan = row[0][0] if row else {}
    root = plan.get("Plan", {})
    total_rows = _plan_rows(root)
    shared = int(root.get("Shared Hit Blocks", 0)) + int(root.get("Shared Read Blocks", 0))
    temp = int(root.get("Temp Read Blocks", 0)) + int(root.get("Temp Written Blocks", 0))
    out: dict[str, Any] = {
        "total_blocks": shared + temp,
        "shared_blocks": shared,
        "temp_blocks": temp,
        "total_rows": total_rows,
        "rows_rounding_bound": _plan_rows_rounding_bound(root),
        "root_node_type": root.get("Node Type"),
        "execution_time_ms": plan.get("Execution Time"),
    }
    if settings:
        out["session_settings"] = settings
    return out


_REMOVED_ROW_KEYS = (
    "Rows Removed by Filter",
    "Rows Removed by Join Filter",
    "Rows Removed by Index Recheck",
)


def _plan_rows(node: dict[str, Any]) -> int:
    """Rows processed by a plan subtree: per node, (actual rows + rows removed by filters /
    join filters / index rechecks) x actual loops, summed over every node including
    InitPlans / SubPlans (which appear as children). EXPLAIN reports these per-loop
    averages, hence the multiplication. Deterministic for a given plan and data, like blocks,
    but it also sees work that re-reads memory instead of buffers (rescanned hash tables,
    materialized inner sides, repeated subplans).

    Approximate when loops > 1: PostgreSQL 18 prints `Actual Rows` per loop with two
    decimals but `Rows Removed by Filter / Join Filter / Index Recheck` per loop rounded to
    an integer, and the exact totals are not available from EXPLAIN. Measured on PG 18.7: an
    inner scan run 1000 times that removed 2,250 rows in total reports 2 per loop, i.e.
    2,000 (-11%); under 0.5 removed rows per loop the whole amount is reported as 0.
    `_plan_rows_rounding_bound` gives the worst-case error; the author self-check warns
    when it is large relative to the total."""
    loops = float(node.get("Actual Loops", 1) or 0)
    per_loop = float(node.get("Actual Rows", 0) or 0) + sum(
        float(node.get(k, 0) or 0) for k in _REMOVED_ROW_KEYS
    )
    total = per_loop * loops
    for child in node.get("Plans", []) or []:
        total += _plan_rows(child)
    return int(round(total))


def _plan_rows_rounding_bound(node: dict[str, Any]) -> float:
    """Worst-case absolute error of `_plan_rows` caused by EXPLAIN's per-loop rounding:
    0.5 row per loop for every `Rows Removed by ...` value and 0.005 per loop for
    `Actual Rows` (two decimals), on nodes executed more than once (one loop is exact)."""
    loops = float(node.get("Actual Loops", 1) or 0)
    bound = 0.0
    if loops > 1:
        bound += 0.005 * loops
        bound += sum(0.5 * loops for k in _REMOVED_ROW_KEYS if k in node)
    for child in node.get("Plans", []) or []:
        bound += _plan_rows_rounding_bound(child)
    return round(bound, 2)


def measure_target(
    clone: ClonedDatabase, scenario: Scenario, *, config: Sequence[ConfigAction] = ()
) -> dict[str, Any]:
    return measure_query(clone, scenario.target.sql, scenario.grading.target_params, config=config)


# -- config fixes ---------------------------------------------------------------------

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ROLE_OR_DB = r'(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*)'
_SET_RE = re.compile(
    rf"^SET\s+(?:SESSION\s+)?(?P<name>{_NAME})\s*(?:=|\s+TO\s+)\s*(?P<value>\S.*?)\s*$",
    re.I | re.DOTALL,
)
_RESET_RE = re.compile(rf"^RESET\s+(?P<name>{_NAME})\s*$", re.I)
# ALTER SYSTEM / DATABASE x / ROLE x [IN DATABASE y] / USER x  followed by SET ... | RESET ...
_ALTER_RE = re.compile(
    rf"^ALTER\s+(?:SYSTEM|DATABASE\s+{_ROLE_OR_DB}|(?:ROLE|USER)\s+{_ROLE_OR_DB}"
    rf"(?:\s+IN\s+DATABASE\s+{_ROLE_OR_DB})?)\s+(?P<rest>(?:SET|RESET)\b.*)$",
    re.I | re.DOTALL,
)
_SET_VALUE_RE = re.compile(r"^(?:'[0-9A-Za-z_. ]*'|[0-9A-Za-z_.]+)$")
# name -> (min, max) in canonical units: bytes for memory settings, plain numbers otherwise.
# Cost ranges are deliberately narrow: seq_page_cost = 20 makes every sequential scan 20x
# dearer, i.e. the forbidden `enable_seqscan = off` in disguise.
CONFIG_ALLOWLIST: dict[str, tuple[float, float]] = {
    "work_mem": (64 * 1024, 1024**3),
    "hash_mem_multiplier": (1.0, 8.0),
    "random_page_cost": (1.0, 20.0),
    "seq_page_cost": (0.5, 2.0),
    "effective_cache_size": (8 * 1024**2, 8 * 1024**3),
    "effective_io_concurrency": (0, 1000),
}
_UNIT_BYTES = {"B": 1, "kB": 1024, "8kB": 8192, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}


@dataclass(frozen=True)
class ConfigAction:
    name: str
    value: str | None  # None = restore the server-level default (postgresql.conf / built-in)


def _check_config_name(name: str, value: str | None, stmt: str) -> None:
    if name.startswith("enable_"):
        if value is not None and value.strip("'").lower() not in {"on", "true", "1", "yes"}:
            raise GradingError(f"{name} may only be switched back on, got {stmt!r}")
    elif name not in CONFIG_ALLOWLIST:
        raise GradingError(
            f"Setting {name!r} is not gradable; allowed: {sorted(CONFIG_ALLOWLIST)} or enable_* = on"
        )


def parse_config_statement(stmt: str) -> ConfigAction:
    """Accept, for allow-listed planner/memory settings:

    - `SET [SESSION] name {=|TO} value`
    - `RESET name`, `SET name {=|TO} DEFAULT`
    - `ALTER {SYSTEM | DATABASE d | ROLE r [IN DATABASE d] | USER r} {SET ... | RESET name}`

    Every form is graded as the equivalent session setting; RESET / DEFAULT mean "the server
    level default" (database- and role-level overrides removed), which is what a DBA restores.
    `enable_*` switches are accepted only when turned (back) ON: switching a plan type off is
    a hint-style hack (`enable_nestloop = off` would "fix" a stale-statistics scenario).
    """
    cleaned = _strip_semicolon(stmt)
    if ";" in cleaned or "--" in cleaned or "/*" in cleaned:
        raise GradingError(f"One plain statement per list entry, got {stmt!r}")
    m_alter = _ALTER_RE.match(cleaned)
    body = m_alter.group("rest") if m_alter else cleaned
    m_reset = _RESET_RE.match(body)
    if m_reset:
        name = m_reset.group("name").lower()
        if name == "all":
            raise GradingError(f"RESET ALL is not gradable: {stmt!r}")
        _check_config_name(name, None, stmt)
        return ConfigAction(name=name, value=None)
    m = _SET_RE.match(body)
    if not m:
        raise GradingError(
            "Config fixes accept SET / RESET / ALTER {SYSTEM|DATABASE|ROLE} SET|RESET for "
            f"allow-listed settings, got {stmt!r}"
        )
    name = m.group("name").lower()
    value = m.group("value").strip()
    if not _SET_VALUE_RE.match(value):
        raise GradingError(f"Unsupported value {value!r} in {stmt!r}")
    if value.lower() == "default":
        _check_config_name(name, None, stmt)
        return ConfigAction(name=name, value=None)
    _check_config_name(name, value, stmt)
    return ConfigAction(name=name, value=value)


def _server_default(cur: psycopg.Cursor[Any], name: str) -> str:
    """postgresql.conf / ALTER SYSTEM value if any, else the built-in default."""
    cur.execute(
        "SELECT setting FROM pg_file_settings WHERE name = %s AND applied AND error IS NULL "
        "ORDER BY seqno DESC LIMIT 1",
        (name,),
    )
    row = cur.fetchone()
    if row is not None:
        return str(row[0])
    cur.execute("SELECT boot_val, unit FROM pg_settings WHERE name = %s", (name,))
    row = cur.fetchone()
    if row is None:
        raise GradingError(f"Unknown setting {name!r}")
    unit = row[1] or ""
    # boot_val is in the setting's base unit; '8kB' units are expressed as a page count.
    if unit == "8kB":
        return f"{int(row[0]) * 8}kB"
    return f"{row[0]}{unit}"


def resolve_config_actions(clone: ClonedDatabase, actions: Sequence[ConfigAction]) -> list[ConfigAction]:
    """Replace RESET / DEFAULT (value None) by the server-level value, read as the clone's admin.

    pg_file_settings is readable only by superusers and pg_read_all_settings, and the graded
    query runs as the read-only role: it gets concrete values. No model text is executed here."""
    if all(a.value is not None for a in actions):
        return list(actions)
    with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        return [a if a.value is not None else ConfigAction(a.name, _server_default(cur, a.name))
                for a in actions]


def apply_config_actions(cur: psycopg.Cursor[Any], actions: Sequence[ConfigAction]) -> dict[str, str]:
    """Apply to the session, read back (server-side unit parsing) and enforce the ranges."""
    applied: dict[str, str] = {}
    for action in actions:
        value = action.value if action.value is not None else _server_default(cur, action.name)
        try:
            cur.execute("SELECT set_config(%s, %s, false)", (action.name, value.strip("'")))
        except psycopg.Error as exc:
            raise GradingError(f"invalid value for {action.name}: {exc}") from exc
        cur.execute("SELECT setting, unit, vartype FROM pg_settings WHERE name = %s", (action.name,))
        row = cur.fetchone()
        if row is None:
            raise GradingError(f"Unknown setting {action.name!r}")
        setting, unit, vartype = str(row[0]), row[1], str(row[2])
        applied[action.name] = setting + (unit or "")
        if action.name.startswith("enable_"):
            if vartype != "bool" or setting != "on":
                raise GradingError(f"{action.name!r} must end up on")
            continue
        number = float(setting) * _UNIT_BYTES.get(unit or "", 1)
        lo, hi = CONFIG_ALLOWLIST[action.name]
        if not lo <= number <= hi:
            raise GradingError(f"{action.name} = {applied[action.name]} is outside the gradable range")
    return applied


def _index_oids(cur: psycopg.Cursor[Any]) -> set[int]:
    cur.execute(
        "SELECT c.oid FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE c.relkind = 'i' AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')"
    )
    return {int(r[0]) for r in cur.fetchall()}


def _apply_index_fix(clone: ClonedDatabase, scenario: Scenario, statements: list[str]) -> dict[str, Any]:
    if not 1 <= len(statements) <= MAX_RECOMMENDED_INDEXES:
        raise GradingError(f"index fixes need 1-{MAX_RECOMMENDED_INDEXES} CREATE INDEX statements")
    ddls: list[str] = []
    for stmt in statements:
        try:
            ddls.append(validate_index_ddl(stmt))
        except DiagnosticToolError as exc:
            raise GradingError(exc.message) from exc
    with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = '{FIX_STATEMENT_TIMEOUT}'")
        before = _index_oids(cur)
        for ddl in ddls:
            cur.execute(ddl)
        new_oids = sorted(_index_oids(cur) - before)
        cur.execute("SELECT coalesce(sum(pg_relation_size(oid)), 0) FROM unnest(%s::oid[]) AS oid", (new_oids,))
        row = cur.fetchone()
        added = int(row[0]) if row else 0
    # CREATE INDEX rewrote heap reltuples/relpages: put the scenario's (possibly stale)
    # statistics back so an index can never "fix" a statistics problem by accident.
    restore_stats_file(clone.admin_dsn, scenario.stats_file, clear_existing=True, skip_missing_relations=True)
    return {"executed": ddls, "added_index_bytes": added, "new_index_count": len(new_oids)}


def _restore_post_analyze(
    clone: ClonedDatabase,
    scenario: Scenario,
    targets: list[AnalyzeTarget],
    physically_refreshed: set[str] | None = None,
) -> list[str]:
    """Import the precomputed post-ANALYZE stats in place of a sampling ANALYZE.

    `physically_refreshed`: bare names of tables this submission already VACUUMed / CLUSTERed
    (`{"*"}` = every table). The snapshot was taken in the scenario's fault state, so its
    `relpages` / `relallvisible` / `relallfrozen` describe the heap *before* the fix — after
    `VACUUM FULL` they would put a 103k-page `relpages` back on a 15.6k-page table. A real
    ANALYZE reads the current size and visibility map, which the VACUUM just wrote to pg_class,
    so for these tables the physical fields are kept from pg_class; `reltuples` and column
    statistics still come from the snapshot.
    """
    path = scenario.grading.post_analyze_stats
    if path is None or not path.is_file():
        raise UngradableError(
            f"{scenario.id}: ANALYZE submitted but post_analyze_stats is missing ({path}); "
            "generate it with `scripts/scenario_ctl.py gen-post-analyze`"
        )
    snap = load_stats_snapshot(path)
    if targets:
        wanted_cols: dict[str, set[str] | None] = {}
        for t in targets:
            name = _bare_table_name(t.table)
            if t.columns is None or wanted_cols.get(name, set()) is None:
                wanted_cols[name] = None
            else:
                wanted_cols[name] = (wanted_cols.get(name) or set()) | set(t.columns)
        relations = [r for r in snap.get("relations", []) if r["relname"] in wanted_cols]
        attributes = [
            a
            for a in snap.get("attributes", [])
            if a["relname"] in wanted_cols
            and (wanted_cols[a["relname"]] is None or a["attname"] in wanted_cols[a["relname"]])
        ]
        # A column-list ANALYZE only refreshes those columns: clear nothing else.
        partial = any(v is not None for v in wanted_cols.values())
    else:
        relations = list(snap.get("relations", []))
        attributes = list(snap.get("attributes", []))
        partial = False
    # Index relation stats are not taken from the file: indexes present now keep what
    # CREATE INDEX / REINDEX / the scenario computed (restore preserves unlisted index stats).
    relations = [r for r in relations if r.get("relkind") != "i"]
    refreshed = physically_refreshed or set()
    if refreshed:
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            kept: list[dict[str, Any]] = []
            for r in relations:
                if "*" in refreshed or r["relname"] in refreshed:
                    cur.execute(
                        "SELECT c.relpages, c.relallvisible, c.relallfrozen FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = %s AND c.relname = %s",
                        (r["schemaname"], r["relname"]),
                    )
                    row = cur.fetchone()
                    if row is not None:
                        r = {**r, "relpages": int(row[0]), "relallvisible": int(row[1]),
                             "relallfrozen": int(row[2])}
                kept.append(r)
            relations = kept
    if partial:
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            for a in attributes:
                cur.execute(
                    "SELECT pg_catalog.pg_clear_attribute_stats("
                    "schemaname => %s, relname => %s, attname => %s, inherited => %s)",
                    (a["schemaname"], a["relname"], a["attname"], bool(a.get("inherited", False))),
                )
    restore_stats_snapshot(
        clone.admin_dsn,
        {**snap, "relations": relations, "attributes": attributes},
        clear_existing=not partial,
        skip_missing_relations=True,
    )
    return sorted({r["relname"] for r in relations})


def _assert_user_relations(clone: ClonedDatabase, names: list[str]) -> None:
    """Resolve names in the clone; refuse catalogs and shared relations (bare names too).

    The grader runs as a superuser, so `VACUUM FULL pg_database` / `REINDEX TABLE pg_authid`
    would otherwise rewrite instance-wide catalogs and block concurrent trials' CREATE DATABASE.
    """
    if not names:
        return
    with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        for name in names:
            cur.execute(
                """
                SELECT n.nspname, c.relisshared, c.relkind::text
                FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.oid = to_regclass(%s)
                """,
                (name,),
            )
            row = cur.fetchone()
            if row is None:
                raise GradingError(f"Relation {name!r} does not exist")
            nspname, shared, relkind = str(row[0]), bool(row[1]), str(row[2])
            if shared or nspname in _SYSTEM_SCHEMAS or nspname.startswith("pg_toast"):
                raise GradingError(f"System / shared relation {name!r} ({nspname}) cannot be targeted")
            if relkind not in {"r", "p", "m", "i", "I"}:
                raise GradingError(f"{name!r} is not a table, materialized view or index")


def _apply_maintenance_fix(clone: ClonedDatabase, scenario: Scenario, statements: list[str]) -> dict[str, Any]:
    actions = [parse_maintenance_statement(s) for s in statements]
    # Validate every statement's targets before executing any of them.
    _assert_user_relations(clone, [n for a in actions for n in a.relations])
    executed: list[str] = []
    analyzed: list[str] = []
    # Tables whose pg_class size / visibility fields this submission has already refreshed.
    refreshed: set[str] = set()
    for action in actions:
        if action.sql:
            with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = '{FIX_STATEMENT_TIMEOUT}'")
                stmt = action.sql
                if action.kind == "vacuum" and not action.relations:
                    # A table-less VACUUM would also process every system catalog of the clone
                    # (as a superuser). Name the user tables instead: same effect on the graded
                    # query, nothing outside the scenario's data is touched.
                    stmt = _vacuum_user_tables(cur, action.sql)
                cur.execute(stmt)
            executed.append(action.sql)
            if action.kind == "vacuum":
                refreshed |= {_bare_table_name(t) for t in action.relations} or {"*"}
            elif action.kind == "cluster":
                refreshed.add(_bare_table_name(action.relations[0]))
        if action.analyze_targets is not None:
            analyzed += _restore_post_analyze(clone, scenario, action.analyze_targets, refreshed)
    return {"executed": executed, "post_analyze_stats_tables": analyzed}


def _vacuum_user_tables(cur: psycopg.Cursor[Any], vacuum_sql: str) -> str:
    """`VACUUM [(options)]` -> the same over every user table / materialized view of the clone."""
    cur.execute(
        """
        SELECT quote_ident(n.nspname) || '.' || quote_ident(c.relname)
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'm') AND NOT c.relisshared
          AND n.nspname NOT IN ('pg_catalog', 'information_schema')
          AND n.nspname NOT LIKE 'pg\\_toast%' AND n.nspname NOT LIKE 'pg\\_temp%'
        ORDER BY 1
        """
    )
    names = [str(r[0]) for r in cur.fetchall()]
    if not names:
        raise GradingError("VACUUM without a table: the clone has no user tables")
    return f"{vacuum_sql} {', '.join(names)}"


_PLACEHOLDER_RE = re.compile(r"\$(\d+)")
_NUMBER_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _constant_value(span: str) -> str | None:
    """The text value of a literal that pg_stat_statements replaced by `$n`: a plain or E''-less
    string literal (quotes doubled inside) or a number. Anything else is not supported."""
    span = span.strip()
    if len(span) >= 2 and span[0] == "'" and span[-1] == "'":
        body = span[1:-1]
        if "'" in body.replace("''", ""):
            return None
        return body.replace("''", "'")
    if _NUMBER_RE.match(span):
        return span
    return None


def align_normalized_constants(original_sql: str, normalized_sql: str, n_params: int) -> dict[int, str]:
    """Map each constant placeholder of a pg_stat_statements text (`$n`, n > n_params) to the
    value of the literal it replaced in `original_sql`, by walking both texts segment by
    segment. Raises GradingError when the texts do not line up or a literal is unsupported."""
    parts = _PLACEHOLDER_RE.split(normalized_sql)
    # parts = [text0, n1, text1, n2, text2, ...]
    texts, numbers = parts[0::2], [int(x) for x in parts[1::2]]
    if not original_sql.startswith(texts[0]):
        raise GradingError("normalized target text does not match the scenario SQL")
    pos = len(texts[0])
    out: dict[int, str] = {}
    for i, n in enumerate(numbers):
        nxt = texts[i + 1]
        if n <= n_params:
            token = f"${n}"
            if not original_sql.startswith(token, pos):
                raise GradingError("normalized target text does not match the scenario SQL")
            pos += len(token)
        else:
            if nxt:
                end = original_sql.find(nxt, pos)
            elif i + 1 == len(numbers):
                end = len(original_sql)
            else:
                end = -1  # two adjacent placeholders: ambiguous
            if end <= pos:
                raise GradingError("normalized target text does not match the scenario SQL")
            value = _constant_value(original_sql[pos:end])
            if value is None:
                raise GradingError(f"unsupported normalized constant {original_sql[pos:end]!r}")
            out[n] = value
            pos = end
        if not original_sql.startswith(nxt, pos):
            raise GradingError("normalized target text does not match the scenario SQL")
        pos += len(nxt)
    if pos != len(original_sql):
        raise GradingError("normalized target text does not match the scenario SQL")
    return out


def normalized_constants(clone: ClonedDatabase, scenario: Scenario) -> dict[int, str]:
    """The constants of the target query as pg_stat_statements numbers them in the text agents
    see: the target is run once on the clone with its params bound (as the application runs
    it), its entry is found by query identifier, and its text aligned with the scenario SQL.

    Returns {} when the target has no constants or pg_stat_statements is unavailable."""
    sql_text = scenario.target.sql
    params = scenario.grading.target_params
    bound, bound_params = _bind_graded_query(sql_text, params)
    try:
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn:
            conn.adapters.register_dumper(str, StrDumperUnknown)
            conn.prepare_threshold = None
            with conn.cursor() as cur:
                cur.execute("SET pg_stat_statements.track = 'none'")
                cur.execute(f"EXPLAIN (VERBOSE, COSTS OFF, FORMAT JSON) {bound}", bound_params)
                row = cur.fetchone()
                queryid = (row[0][0] if row else {}).get("Query Identifier")
                if queryid is None:
                    return {}
                cur.execute("SELECT oid FROM pg_database WHERE datname = current_database()")
                dbid = cur.fetchone()[0]
                cur.execute("SELECT pg_stat_statements_reset(0::oid, %s::oid, %s::bigint)", (dbid, queryid))
                cur.execute("SET pg_stat_statements.track = 'top'")
                with conn.transaction():
                    cur.execute("SET TRANSACTION READ ONLY")
                    cur.execute("SET LOCAL statement_timeout = '180s'")
                    cur.execute(bound, bound_params)
                    cur.fetchall()
                cur.execute("SET pg_stat_statements.track = 'none'")
                cur.execute(
                    "SELECT query FROM pg_stat_statements WHERE dbid = %s AND queryid = %s",
                    (dbid, queryid),
                )
                found = cur.fetchone()
    except psycopg.Error:
        return {}
    if not found:
        return {}
    n_params = max(analyze_sql(sql_text).placeholders, default=0)
    return align_normalized_constants(sql_text, found[0].rstrip().rstrip(";"), n_params)


def _with_constants(params: Sequence[Any], constants: dict[int, str], needed: int) -> list[Any]:
    """`params` extended with the normalized constants up to placeholder `$needed`."""
    out = list(params)
    for n in range(len(out) + 1, needed + 1):
        if n not in constants:
            break  # bind_positional_params reports the missing placeholder
        out.append(constants[n])
    return out


def rewrite_param_sets(scenario: Scenario) -> list[list[Any]]:
    """target_params first, then every distinct parameter set the workload replays."""
    out: list[list[Any]] = [list(scenario.grading.target_params)]
    for ps in scenario.target.params:
        if [str(v) for v in ps] not in [[str(v) for v in o] for o in out]:
            out.append(list(ps))
    return out


def _max_placeholder(sql_text: str) -> int:
    try:
        return max(analyze_sql(sql_text).placeholders, default=0)
    except DiagnosticToolError:
        return 0  # rejected later with the parser's own message


def _rewrite_constants(clone: ClonedDatabase, scenario: Scenario, statements: list[str]) -> dict[int, str]:
    """Normalized constants, looked up only when the rewrite uses more placeholders than the
    workload binds (a rewrite written against the original text needs none)."""
    if len(statements) != 1:
        return {}
    if _max_placeholder(statements[0]) <= len(scenario.grading.target_params):
        return {}
    return normalized_constants(clone, scenario)


def _grade_rewrite(
    clone: ClonedDatabase,
    scenario: Scenario,
    statements: list[str],
    constants: dict[int, str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Equivalence under EVERY workload parameter set (catches values hard-coded into the
    rewrite), judged as the read-only role in REPEATABLE READ READ ONLY transactions.
    Placeholders beyond the workload's params are bound to `constants`."""
    if len(statements) != 1:
        raise GradingError("rewrite fixes need exactly one SELECT statement")
    try:
        orig = analyze_sql(scenario.target.sql)
        rew = analyze_sql(statements[0])
        ensure_read_only_select(rew, "grader")
    except DiagnosticToolError as exc:
        raise GradingError(f"rewrite rejected: {exc.message}") from exc
    db = DatabaseManager(
        ServerConfig(dsn=clone.readonly_dsn, ablation_profile="C", statement_timeout_ms=180_000)
    )
    checks: list[dict[str, Any]] = []
    try:
        for params in rewrite_param_sets(scenario):
            text_params = _text_params(params)
            rew_params = _with_constants(text_params, constants or {}, max(rew.placeholders, default=0))
            try:
                orig_bound, orig_p = bind_positional_params(
                    orig.normalized_sql, orig.placeholders, text_params
                )
                rew_bound, rew_p = bind_positional_params(
                    rew.normalized_sql, rew.placeholders, rew_params
                )
                with db.readonly_sandbox(repeatable_read=True) as cur:
                    eq = compute_equivalence_on_cursor(
                        cur,
                        orig_bound=orig_bound,
                        orig_params=orig_p,
                        rew_bound=rew_bound,
                        rew_params=rew_p,
                    )["equivalence"]
            except DiagnosticToolError as exc:
                raise GradingError(f"rewrite rejected for params {params}: {exc.message}") from exc
            checks.append({"params": params, "results_identical": bool(eq.get("results_identical"))})
            if not eq.get("results_identical"):
                return False, {"equivalence_checks": checks}
    finally:
        db.close()
    return True, {"equivalence_checks": checks}


def grade_submission(
    runner: ScenarioRunner,
    scenario: Scenario,
    submission: DiagnosisSubmission | dict[str, Any],
    *,
    time_runs: int = 0,
) -> GradeResult:
    """Grade one submission on a fresh clone in the scenario's fault state.

    `time_runs > 0` additionally records plain-execution latency before and after the fix
    in `details["timing"]` (author self-check only; never part of the pass/fail rule).
    """
    try:
        sub = (
            submission
            if isinstance(submission, DiagnosisSubmission)
            else DiagnosisSubmission.model_validate(submission)
        )
    except Exception as exc:  # pydantic ValidationError and friends
        return GradeResult(
            scenario_id=scenario.id,
            fix_type=str(getattr(submission, "fix_type", None) or (submission or {}).get("fix_type")),
            status="invalid_submission",
            reason=str(exc),
            metric=scenario.grading.metric,
        )

    threshold = scenario.grading.min_reduction_pct
    metric = scenario.grading.metric
    # The scenario's metric is known up front: early returns (invalid / non-equivalent)
    # must report it too, not the dataclass default.
    result = GradeResult(
        scenario_id=scenario.id,
        fix_type=sub.fix_type,
        status="fail",
        reason="",
        root_cause_correct=(sub.root_cause == scenario.root_cause),
        metric=metric,
    )
    allowed = scenario.grading.allowed_fix_types
    if sub.fix_type not in allowed:
        # A well-formed submission with the wrong kind of fix: graded "fail", not
        # "invalid_submission" (that status is for malformed / unacceptable statements and must
        # not tell a harness that re-submitting another fix type could still score).
        result.reason = (
            f"fix_type {sub.fix_type!r} is not accepted for this root cause "
            f"(accepted: {', '.join(allowed)}); scored 0"
        )
        return result
    with runner.prepared_clone(scenario, prefix="grade") as clone:
        baseline = measure_target(clone, scenario)
        result.baseline_blocks = baseline["total_blocks"]
        result.baseline_rows = baseline["total_rows"]
        result.details["baseline"] = baseline
        target_params = scenario.grading.target_params
        if time_runs > 0:
            result.details["timing"] = {
                "baseline": time_query(clone, scenario.target.sql, target_params, runs=time_runs)
            }
        try:
            if sub.fix_type == "rewrite":
                constants = _rewrite_constants(clone, scenario, sub.statements)
                if constants:
                    result.details["normalized_constants"] = {f"${n}": v for n, v in constants.items()}
                equivalent, details = _grade_rewrite(clone, scenario, sub.statements, constants)
                result.details.update(details)
                if not equivalent:
                    result.status = "fail"
                    result.reason = "rewritten query is not result-equivalent for every workload parameter set (0 points)"
                    return result
                rewrite_params = _with_constants(
                    _text_params(target_params), constants, _max_placeholder(sub.statements[0])
                )
                after = measure_query(clone, sub.statements[0], rewrite_params)
                if time_runs > 0:
                    result.details["timing"]["post_fix"] = time_query(
                        clone, sub.statements[0], rewrite_params, runs=time_runs
                    )
            elif sub.fix_type == "config":
                actions = [parse_config_statement(stmt) for stmt in sub.statements]
                after = measure_target(clone, scenario, config=actions)
                result.details["applied"] = {"session_settings": after.get("session_settings", {})}
                if time_runs > 0:
                    result.details["timing"]["post_fix"] = time_query(
                        clone, scenario.target.sql, target_params, config=actions, runs=time_runs
                    )
            else:
                if sub.fix_type == "index":
                    applied = _apply_index_fix(clone, scenario, sub.statements)
                    result.added_index_bytes = applied["added_index_bytes"]
                else:
                    applied = _apply_maintenance_fix(clone, scenario, sub.statements)
                result.details["applied"] = applied
                after = measure_target(clone, scenario)
                if time_runs > 0:
                    result.details["timing"]["post_fix"] = time_query(
                        clone, scenario.target.sql, target_params, runs=time_runs
                    )
            result.details["post_fix"] = after
            result.post_fix_blocks = after["total_blocks"]
            result.post_fix_rows = after["total_rows"]
        except GradingError as exc:
            result.status = "invalid_submission"
            result.reason = str(exc)
            return result
        except UngradableError as exc:
            result.status = "ungradable"
            result.reason = str(exc)
            return result
        except psycopg.Error as exc:
            result.status = "invalid_submission"
            result.reason = f"fix statement failed: {exc}"
            return result

    def _pct(base: int | None, post: int | None) -> float:
        b, p = base or 0, post or 0
        return round((b - p) / b * 100.0, 2) if b > 0 else 0.0

    result.block_reduction_pct = _pct(result.baseline_blocks, result.post_fix_blocks)
    rows_reduction_pct = _pct(result.baseline_rows, result.post_fix_rows)
    result.reduction_pct = rows_reduction_pct if metric == "rows" else result.block_reduction_pct
    if result.reduction_pct >= threshold:
        result.status = "pass"
        result.reason = f"{metric} reduced {result.reduction_pct}% (threshold {threshold}%)"
    else:
        result.status = "fail"
        result.reason = f"{metric} reduced {result.reduction_pct}% < threshold {threshold}%"
    return result


def _fix_to_submission(scenario: Scenario, fix: ReferenceFix) -> DiagnosisSubmission:
    return DiagnosisSubmission(
        root_cause=scenario.root_cause,
        fix_type=fix.fix_type,
        statements=list(fix.statements),
        rationale="scenario self-validation",
    )


MIN_REFERENCE_TIME_REDUCTION_PCT = 30.0
# A target faster than this is not a credible "slow query" (and its timing is mostly noise).
# Absolute latency depends on the machine, so falling below it is only a warning.
MIN_BASELINE_TIME_MS = 20.0
SELF_CHECK_TIME_RUNS = 5
# Warn when `_plan_rows`' worst-case rounding error exceeds this share of the measured rows.
ROWS_ROUNDING_WARN_PCT = 5.0


def _reference_timing(reference: GradeResult) -> tuple[float | None, float | None, float | None]:
    timing = reference.details.get("timing") or {}
    base_ms = (timing.get("baseline") or {}).get("median_ms")
    post_ms = (timing.get("post_fix") or {}).get("median_ms")
    pct = (
        round(100.0 * (1.0 - float(post_ms) / float(base_ms)), 2)
        if base_ms and post_ms is not None
        else None
    )
    return base_ms, post_ms, pct


def _rows_rounding_warnings(label: str, res: GradeResult) -> list[str]:
    out: list[str] = []
    for phase in ("baseline", "post_fix"):
        m = res.details.get(phase) or {}
        bound, total = m.get("rows_rounding_bound"), m.get("total_rows")
        if not bound:
            continue
        if not total or 100.0 * float(bound) / float(total) >= ROWS_ROUNDING_WARN_PCT:
            out.append(
                f"{label} {phase}: rows metric may be off by up to {bound} of {total} rows "
                "(EXPLAIN rounds per-loop 'Rows Removed by ...' on nodes with many loops)"
            )
    return out


def validate_scenario(runner: ScenarioRunner, scenario: Scenario) -> dict[str, Any]:
    """Self-check: workload ranks the target #1, reference AND alternate fixes pass,
    negative fixes fail (alternates guard against thresholds tuned to one exact fix).

    Every scenario must ship `post_analyze_stats.json`: models reach for ANALYZE on every
    root cause (`ANALYZE t`, `VACUUM FULL ANALYZE t`, `VACUUM (ANALYZE) t` as maintenance
    fixes). An `index` fix accepts CREATE INDEX statements only, so `CREATE INDEX` followed
    by `ANALYZE` in one submission is invalid_submission, not an ANALYZE import.
    """
    path = scenario.grading.post_analyze_stats
    if path is None or not path.is_file():
        raise ScenarioError(
            f"{scenario.id}: post_analyze_stats file missing ({path}); "
            f"run `scripts/scenario_ctl.py gen-post-analyze {scenario.id}`"
        )
    with runner.trial(scenario, prefix="validate") as env:
        ranking_top = env.ranking[:3]
        target_qid = env.target_query_id
    reference = grade_submission(
        runner,
        scenario,
        _fix_to_submission(scenario, scenario.grading.reference_fix),
        time_runs=SELF_CHECK_TIME_RUNS,
    )
    warnings: list[str] = []
    alternates = [
        grade_submission(runner, scenario, _fix_to_submission(scenario, fix))
        for fix in scenario.grading.alternate_fixes
    ]
    negatives = [
        grade_submission(runner, scenario, _fix_to_submission(scenario, fix))
        for fix in scenario.grading.negative_fixes
    ]
    # Sanity check for authors (not a grading rule): the target must be genuinely slow and the
    # reference fix must make it clearly faster in plain-execution latency (median of
    # SELF_CHECK_TIME_RUNS). Blocks over-weight repeated hits on hot pages, so a "fault" that
    # only exists in the metric (fewer blocks, same or worse latency) is caught here.
    # Latency is load-sensitive: a missed reduction is re-measured once on a fresh clone
    # before it fails the check. The absolute floor only warns (a faster machine is not a
    # broken scenario); the relative reduction is what catches metric-only faults.
    base_ms, post_ms, time_reduction_pct = _reference_timing(reference)
    timing_attempts = [[base_ms, post_ms, time_reduction_pct]]
    if time_reduction_pct is None or time_reduction_pct < MIN_REFERENCE_TIME_REDUCTION_PCT:
        retry = grade_submission(
            runner,
            scenario,
            _fix_to_submission(scenario, scenario.grading.reference_fix),
            time_runs=SELF_CHECK_TIME_RUNS,
        )
        base_ms, post_ms, time_reduction_pct = _reference_timing(retry)
        timing_attempts.append([base_ms, post_ms, time_reduction_pct])
    time_ok = time_reduction_pct is not None and time_reduction_pct >= MIN_REFERENCE_TIME_REDUCTION_PCT
    if base_ms is None or base_ms < MIN_BASELINE_TIME_MS:
        warnings.append(
            f"reference baseline {base_ms} ms < {MIN_BASELINE_TIME_MS} ms: "
            "the target may not read as a slow query on this machine"
        )
    if scenario.grading.metric == "rows":
        warnings += _rows_rounding_warnings("reference", reference)
        for i, a in enumerate(alternates):
            warnings += _rows_rounding_warnings(f"alternate[{i}]", a)
        for i, n in enumerate(negatives):
            warnings += _rows_rounding_warnings(f"negative[{i}]", n)
    ok = (
        reference.passed
        and time_ok
        and all(a.passed for a in alternates)
        # a negative must not score: graded "fail" or rejected as "invalid_submission"
        and all(n.status in {"fail", "invalid_submission"} for n in negatives)
    )
    return {
        "scenario_id": scenario.id,
        "ok": ok,
        "target_query_id": target_qid,
        "ranking_top": ranking_top,
        "reference": reference.to_dict(),
        "reference_time_ms": [base_ms, post_ms],
        "reference_time_reduction_pct": time_reduction_pct,
        "reference_time_ok": time_ok,
        "reference_time_attempts": timing_attempts,
        "warnings": warnings,
        "alternates": [a.to_dict() for a in alternates],
        "negatives": [n.to_dict() for n in negatives],
    }
