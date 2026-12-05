"""Deterministic objective grader for `submit_diagnosis` payloads (DESIGN.md section 4.2).

Each grading run uses a fresh clone in the scenario's fault state (no workload replay):

1. Measure the target query's shared buffers (`shared hit + read` of the root plan node,
   `EXPLAIN (ANALYZE, BUFFERS)`, second of two runs so hint-bit writes are excluded).
2. Apply the submitted fix with the admin role:
   - `index`: 1-3 validated `CREATE [UNIQUE] INDEX` statements; afterwards the scenario's
     statistics are re-imported (CREATE INDEX overwrote `reltuples`, and a real ANALYZE
     would silently repair stale statistics). Records `added_index_bytes`.
   - `maintenance`: `VACUUM [FULL]`, `REINDEX {INDEX|TABLE}` and `CLUSTER` run for real
     (deterministic physical work). `ANALYZE` -- alone or as a VACUUM option -- is never
     executed; the scenario's precomputed post-ANALYZE statistics are imported for the named
     tables / columns (all tables when none are named). A missing post-ANALYZE file makes the
     result `ungradable`, never a crash.
   - `rewrite`: exactly one SELECT, judged by `compare_queries` (multiset equivalence +
     buffers) inside a REPEATABLE READ READ ONLY transaction as the read-only role.
   - `config`: not gradable yet (reported as `ungradable`).
3. Re-measure; pass iff the buffer reduction reaches the scenario threshold.
`root_cause` correctness is reported separately as the secondary metric.
"""

from __future__ import annotations

import re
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
    to_psycopg_sql,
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
from pg_diag_mcp.safety import validate_index_ddl
from pg_diag_mcp.tools.query_comparator import run_compare_queries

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
    baseline_buffers: int | None = None
    post_fix_buffers: int | None = None
    buffer_reduction_pct: float | None = None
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


def measure_target_buffers(clone: ClonedDatabase, scenario: Scenario) -> dict[str, Any]:
    """Run the target query twice under EXPLAIN (ANALYZE, BUFFERS) and report the second run."""
    params = [None if p is None else str(p) for p in scenario.grading.target_params]
    sql_text = to_psycopg_sql(scenario.target.sql, len(params))
    with psycopg.connect(clone.admin_dsn, autocommit=True) as conn:
        conn.adapters.register_dumper(str, StrDumperUnknown)
        with conn.cursor() as cur:
            plan: dict[str, Any] = {}
            for _ in range(2):
                cur.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql_text}", params)
                row = cur.fetchone()
                plan = row[0][0] if row else {}
    root = plan.get("Plan", {})
    return {
        "shared_buffers": int(root.get("Shared Hit Blocks", 0)) + int(root.get("Shared Read Blocks", 0)),
        "root_node_type": root.get("Node Type"),
        "execution_time_ms": plan.get("Execution Time"),
    }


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
    clone: ClonedDatabase, scenario: Scenario, targets: list[AnalyzeTarget]
) -> list[str]:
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
    for action in actions:
        if action.sql:
            with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(action.sql)
            executed.append(action.sql)
        if action.analyze_targets is not None:
            analyzed += _restore_post_analyze(clone, scenario, action.analyze_targets)
    return {"executed": executed, "post_analyze_stats_tables": analyzed}


def _grade_rewrite(
    clone: ClonedDatabase,
    scenario: Scenario,
    statements: list[str],
) -> tuple[str, str, dict[str, Any]]:
    if len(statements) != 1:
        raise GradingError("rewrite fixes need exactly one SELECT statement")
    db = DatabaseManager(ServerConfig(dsn=clone.readonly_dsn, ablation_profile="C"))
    try:
        res = run_compare_queries(
            db,
            original_sql=scenario.target.sql,
            rewritten_sql=statements[0],
            params=scenario.grading.target_params,
            detail="full",
        )
    except DiagnosticToolError as exc:
        raise GradingError(f"rewrite rejected: {exc.message}") from exc
    finally:
        db.close()
    eq = res.get("equivalence", {})
    delta = res.get("performance_delta", {})
    details = {"equivalence": eq, "performance_delta": delta}
    if not eq.get("results_identical"):
        return "fail", "rewritten query is not result-equivalent (0 points)", details
    return "measured", "", details


def grade_submission(
    runner: ScenarioRunner,
    scenario: Scenario,
    submission: DiagnosisSubmission | dict[str, Any],
) -> GradeResult:
    """Grade one submission on a fresh clone in the scenario's fault state."""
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
        )

    result = GradeResult(
        scenario_id=scenario.id,
        fix_type=sub.fix_type,
        status="fail",
        reason="",
        root_cause_correct=(sub.root_cause == scenario.root_cause),
    )
    if sub.fix_type == "config":
        result.status = "ungradable"
        result.reason = "config fixes are not gradable yet (no GUC allowlist grader in M2)"
        return result

    threshold = scenario.grading.min_buffer_reduction_pct
    with runner.prepared_clone(scenario, prefix="grade") as clone:
        baseline = measure_target_buffers(clone, scenario)
        result.baseline_buffers = baseline["shared_buffers"]
        result.details["baseline"] = baseline
        try:
            if sub.fix_type == "rewrite":
                status, reason, details = _grade_rewrite(clone, scenario, sub.statements)
                result.details.update(details)
                if status == "fail":
                    result.status, result.reason = status, reason
                    return result
                post = int(details["performance_delta"].get("rewritten_shared_buffers") or 0)
                orig = int(details["performance_delta"].get("original_shared_buffers") or 0)
                result.baseline_buffers = orig or result.baseline_buffers
                result.post_fix_buffers = post
            else:
                if sub.fix_type == "index":
                    applied = _apply_index_fix(clone, scenario, sub.statements)
                    result.added_index_bytes = applied["added_index_bytes"]
                else:
                    applied = _apply_maintenance_fix(clone, scenario, sub.statements)
                result.details["applied"] = applied
                after = measure_target_buffers(clone, scenario)
                result.details["post_fix"] = after
                result.post_fix_buffers = after["shared_buffers"]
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

    base = result.baseline_buffers or 0
    post = result.post_fix_buffers or 0
    result.buffer_reduction_pct = round((base - post) / base * 100.0, 2) if base > 0 else 0.0
    if result.buffer_reduction_pct >= threshold:
        result.status = "pass"
        result.reason = f"buffers reduced {result.buffer_reduction_pct}% (threshold {threshold}%)"
    else:
        result.status = "fail"
        result.reason = f"buffers reduced {result.buffer_reduction_pct}% < threshold {threshold}%"
    return result


def _fix_to_submission(scenario: Scenario, fix: ReferenceFix) -> DiagnosisSubmission:
    return DiagnosisSubmission(
        root_cause=scenario.root_cause,
        fix_type=fix.fix_type,
        statements=list(fix.statements),
        rationale="scenario self-validation",
    )


def validate_scenario(runner: ScenarioRunner, scenario: Scenario) -> dict[str, Any]:
    """Self-check: workload ranks the target #1, reference fix passes, negative fixes fail.

    Every scenario must ship `post_analyze_stats.json`: models frequently append ANALYZE to
    any fix (e.g. `VACUUM FULL ANALYZE t`, CREATE INDEX + ANALYZE), on every root cause.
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
    reference = grade_submission(runner, scenario, _fix_to_submission(scenario, scenario.grading.reference_fix))
    negatives = [
        grade_submission(runner, scenario, _fix_to_submission(scenario, fix))
        for fix in scenario.grading.negative_fixes
    ]
    ok = reference.passed and all(n.status == "fail" for n in negatives)
    return {
        "scenario_id": scenario.id,
        "ok": ok,
        "target_query_id": target_qid,
        "ranking_top": ranking_top,
        "reference": reference.to_dict(),
        "negatives": [n.to_dict() for n in negatives],
    }
