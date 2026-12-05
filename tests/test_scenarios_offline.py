"""Offline tests for scenario parsing, placeholder conversion and maintenance-fix parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from pg_diag_mcp.bench.grader import GradingError, parse_maintenance_statement
from pg_diag_mcp.bench.scenarios import (
    ScenarioError,
    discover_scenarios,
    load_scenario,
    to_psycopg_sql,
)
from pg_diag_mcp.tools.slow_queries import run_find_slow_queries
from tests.conftest import FakeDatabaseManager


def test_placeholder_conversion_escapes_percent_and_checks_order() -> None:
    assert (
        to_psycopg_sql("SELECT 1 FROM t WHERE a = $1 AND b LIKE '%x' AND c = $2", 2)
        == "SELECT 1 FROM t WHERE a = %s AND b LIKE '%%x' AND c = %s"
    )
    with pytest.raises(ScenarioError):
        to_psycopg_sql("SELECT $2, $1", 2)
    with pytest.raises(ScenarioError):
        to_psycopg_sql("SELECT $1", 2)


@pytest.mark.parametrize(
    ("stmt", "kind", "sql", "analyze_tables"),
    [
        ("ANALYZE orders;", "analyze", None, ["orders"]),
        ("analyze", "analyze", None, []),
        ("VACUUM FULL products", "vacuum", "VACUUM (FULL) products", None),
        ("VACUUM (ANALYZE) orders", "vacuum", "VACUUM orders", ["orders"]),
        ("VACUUM (FULL, ANALYZE, VERBOSE) public.orders", "vacuum", "VACUUM (FULL) public.orders", ["public.orders"]),
        ("VACUUM ANALYZE", "vacuum", "VACUUM", []),
    ],
)
def test_parse_maintenance_statement(
    stmt: str, kind: str, sql: str | None, analyze_tables: list[str] | None
) -> None:
    action = parse_maintenance_statement(stmt)
    assert action.kind == kind
    assert action.sql == sql
    assert action.analyze_tables == analyze_tables


@pytest.mark.parametrize(
    "stmt",
    [
        "DELETE FROM orders",
        "VACUUM orders; DROP TABLE orders",
        "VACUUM (DISABLE_PAGE_SKIPPING) orders",
        "REINDEX TABLE orders",
        "ANALYZE orders (status); SELECT pg_sleep(1)",
    ],
)
def test_parse_maintenance_statement_rejects_everything_else(stmt: str) -> None:
    with pytest.raises(GradingError):
        parse_maintenance_statement(stmt)


def test_repository_scenarios_load_and_have_one_target() -> None:
    scenarios = discover_scenarios()
    assert {s.split for s in scenarios} <= {"dev", "blind"}
    for s in scenarios:
        assert s.target.target
        assert s.grading.reference_fix.statements
        if any(
            "ANALYZE" in st.upper()
            for fix in [s.grading.reference_fix, *s.grading.negative_fixes]
            for st in fix.statements
        ):
            assert s.grading.post_analyze_stats is not None
            assert s.grading.post_analyze_stats.is_file()


def test_scenario_id_must_match_directory(tmp_path: Path) -> None:
    d = tmp_path / "dev" / "dev_999_x"
    d.mkdir(parents=True)
    (d / "scenario.toml").write_text(
        'id = "other_name"\nsplit = "dev"\nroot_cause = "other"\n'
        '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
        '[grading.reference_fix]\nfix_type = "index"\nstatements = ["CREATE INDEX ON t (a)"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError):
        load_scenario(d)


def test_find_slow_queries_hides_callers_own_statements_by_default() -> None:
    def handler(query: str, params: object) -> tuple[list[dict[str, object]], None]:
        return [], None

    db = FakeDatabaseManager(handler=handler)
    run_find_slow_queries(db)
    stmt = next(q for _, q, _ in db.executed_log if "FROM pg_stat_statements" in q)
    assert "userid <> (SELECT oid FROM pg_roles WHERE rolname = current_user)" in stmt

    db2 = FakeDatabaseManager(handler=handler)
    run_find_slow_queries(db2, include_system=True)
    stmt2 = next(q for _, q, _ in db2.executed_log if "FROM pg_stat_statements" in q)
    assert "userid <>" not in stmt2
