"""Deterministic objective grader for `submit_diagnosis` payloads (DESIGN.md section 4.2).

Each grading run uses a fresh clone in the scenario's fault state (no workload replay):

1. Measure the target query's shared buffers (`shared hit + read` of the root plan node,
   `EXPLAIN (ANALYZE, BUFFERS)`, second of two runs so hint-bit writes are excluded).
2. Apply the submitted fix with the admin role:
   - `index`: 1-3 validated `CREATE [UNIQUE] INDEX` statements; afterwards the scenario's
     statistics are re-imported (CREATE INDEX overwrote `reltuples`, and a real ANALYZE
     would silently repair stale statistics). Records `added_index_bytes`.
   - `maintenance`: `VACUUM [FULL]` runs for real (deterministic). `ANALYZE` -- alone or as a
     VACUUM option -- is never executed; the scenario's precomputed post-ANALYZE statistics
     are imported for the named tables (all tables when none are named).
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
_TABLE_LIST_RE = re.compile(rf"^\s*{_QUALIFIED}(?:\s*,\s*{_QUALIFIED})*\s*$")
_VACUUM_RE = re.compile(
    r"^\s*VACUUM\b(?P<paren>\s*\((?P<opts>[^)]*)\))?(?P<kw>(?:\s+(?:FULL|FREEZE|VERBOSE|ANALYZE|ANALYSE)\b)*)(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_ANALYZE_RE = re.compile(
    r"^\s*ANALY[SZ]E\b(?:\s+VERBOSE\b)?(?P<rest>.*)$", re.IGNORECASE | re.DOTALL
)
_ALLOWED_VACUUM_OPTS = {"FULL", "FREEZE", "VERBOSE", "ANALYZE", "ANALYSE"}


class GradingError(ValueError):
    """A submitted statement is not acceptable for its declared fix_type."""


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


def _parse_table_list(rest: str, stmt: str) -> list[str]:
    rest = rest.strip()
    if not rest:
        return []
    if not _TABLE_LIST_RE.match(rest):
        raise GradingError(f"Unsupported table list in maintenance statement: {stmt!r}")
    return [t.strip() for t in rest.split(",")]


def _bare_table_name(qualified: str) -> str:
    name = qualified.split(".")[-1].strip()
    return name[1:-1] if name.startswith('"') else name.lower()


@dataclass(frozen=True)
class MaintenanceAction:
    kind: str  # "vacuum" | "analyze"
    sql: str | None  # VACUUM statement to execute (ANALYZE option stripped); None for analyze
    analyze_tables: list[str] | None  # tables for post-ANALYZE stats; [] = all tables


def parse_maintenance_statement(stmt: str) -> MaintenanceAction:
    """Accept `VACUUM [FULL|FREEZE|VERBOSE|ANALYZE ...] [tables]` and `ANALYZE [tables]` only."""
    cleaned = _strip_semicolon(stmt)
    m = _ANALYZE_RE.match(cleaned)
    if m and not cleaned.upper().startswith("VACUUM"):
        tables = _parse_table_list(m.group("rest"), stmt)
        return MaintenanceAction(kind="analyze", sql=None, analyze_tables=tables)

    m = _VACUUM_RE.match(cleaned)
    if not m:
        raise GradingError(f"Maintenance fixes accept only VACUUM / ANALYZE, got {stmt!r}")
    opts: list[str] = []
    if m.group("paren"):
        for raw in m.group("opts").split(","):
            word = raw.strip().split()[0].upper() if raw.strip() else ""
            if not word:
                continue
            value = raw.strip().split()[1].lower() if len(raw.strip().split()) > 1 else "true"
            if word not in _ALLOWED_VACUUM_OPTS:
                raise GradingError(f"Unsupported VACUUM option {word!r} in {stmt!r}")
            if value in {"true", "on", "1"}:
                opts.append(word)
    opts += [w.upper() for w in (m.group("kw") or "").split()]
    tables = _parse_table_list(m.group("rest"), stmt)

    wants_analyze = any(o in {"ANALYZE", "ANALYSE"} for o in opts)
    exec_opts = sorted({o for o in opts if o not in {"ANALYZE", "ANALYSE", "VERBOSE"}})
    vacuum_sql = "VACUUM"
    if exec_opts:
        vacuum_sql += f" ({', '.join(exec_opts)})"
    if tables:
        vacuum_sql += " " + ", ".join(tables)
    return MaintenanceAction(
        kind="vacuum",
        sql=vacuum_sql,
        analyze_tables=(tables if wants_analyze else None),
    )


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


def _restore_post_analyze(clone: ClonedDatabase, scenario: Scenario, tables: list[str]) -> list[str]:
    path = scenario.grading.post_analyze_stats
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"{scenario.id}: ANALYZE submitted but no post_analyze_stats file is configured "
            "(generate it with scripts/scenario_ctl.py gen-post-analyze)"
        )
    snap = load_stats_snapshot(path)
    if tables:
        wanted = {_bare_table_name(t) for t in tables}
        snap = {
            **snap,
            "relations": [r for r in snap.get("relations", []) if r["relname"] in wanted],
            "attributes": [a for a in snap.get("attributes", []) if a["relname"] in wanted],
        }
    # Index relation stats are not taken from the file: indexes present now keep what
    # CREATE INDEX / the scenario computed (restore preserves unlisted index stats).
    snap["relations"] = [r for r in snap.get("relations", []) if r.get("relkind") != "i"]
    restored_tables = sorted({r["relname"] for r in snap["relations"]})
    restore_stats_snapshot(clone.admin_dsn, snap, clear_existing=True, skip_missing_relations=True)
    return restored_tables


def _apply_maintenance_fix(clone: ClonedDatabase, scenario: Scenario, statements: list[str]) -> dict[str, Any]:
    actions = [parse_maintenance_statement(s) for s in statements]
    executed: list[str] = []
    analyzed: list[str] = []
    for action in actions:
        if action.sql:
            with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(action.sql)
            executed.append(action.sql)
        if action.analyze_tables is not None:
            analyzed += _restore_post_analyze(clone, scenario, action.analyze_tables)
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
    """Self-check: workload ranks the target #1, reference fix passes, negative fixes fail."""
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
