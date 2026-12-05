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
        ("ANALYZE orders (status)", "analyze", None, ["orders"]),
        ("ANALYZE (VERBOSE) orders", "analyze", None, ["orders"]),
        ("ANALYZE VERBOSE orders (status, channel), users", "analyze", None, ["orders", "users"]),
        ("VACUUM FULL products", "vacuum", "VACUUM (FULL) products", None),
        ("VACUUM FULL ANALYZE products", "vacuum", "VACUUM (FULL) products", ["products"]),
        ("VACUUM (ANALYZE) orders", "vacuum", "VACUUM orders", ["orders"]),
        ("VACUUM (FULL, ANALYZE, VERBOSE) public.orders", "vacuum", "VACUUM (FULL) public.orders", ["public.orders"]),
        ("VACUUM ANALYZE", "vacuum", "VACUUM", []),
        ("VACUUM (ANALYZE) orders (status)", "vacuum", "VACUUM orders", ["orders"]),
        ("VACUUM (DISABLE_PAGE_SKIPPING, INDEX_CLEANUP on) orders", "vacuum",
         "VACUUM (DISABLE_PAGE_SKIPPING, INDEX_CLEANUP on) orders", None),
        ("VACUUM (ANALYZE off) orders", "vacuum", "VACUUM orders", None),
        ("REINDEX TABLE orders", "reindex", "REINDEX TABLE orders", None),
        ("REINDEX INDEX CONCURRENTLY idx_order_items_order_id", "reindex",
         "REINDEX INDEX idx_order_items_order_id", None),
        ("REINDEX (VERBOSE) TABLE public.orders", "reindex", "REINDEX TABLE public.orders", None),
        ("CLUSTER products USING products_pkey", "cluster", "CLUSTER products USING products_pkey", None),
        ("CLUSTER VERBOSE products", "cluster", "CLUSTER products", None),
    ],
)
def test_parse_maintenance_statement(
    stmt: str, kind: str, sql: str | None, analyze_tables: list[str] | None
) -> None:
    action = parse_maintenance_statement(stmt)
    assert action.kind == kind
    assert action.sql == sql
    assert action.analyze_tables == analyze_tables


def test_parse_analyze_column_lists() -> None:
    action = parse_maintenance_statement('ANALYZE orders (status, "Channel"), users')
    assert action.analyze_targets is not None
    assert [(t.table, t.columns) for t in action.analyze_targets] == [
        ("orders", ("status", "Channel")),
        ("users", None),
    ]


@pytest.mark.parametrize(
    "stmt",
    [
        "DELETE FROM orders",
        "VACUUM orders; DROP TABLE orders",
        "VACUUM (BOGUS) orders",
        "VACUUM orders (status)",  # column list without ANALYZE is a PG error too
        "ANALYZE orders (status); SELECT pg_sleep(1)",
        "REINDEX DATABASE bench",
        "REINDEX SYSTEM bench",
        "REINDEX TABLE pg_catalog.pg_class",
        "VACUUM FULL pg_catalog.pg_class",
        "CLUSTER",
        "CREATE INDEX ON orders (status)",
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
        # Every scenario ships precomputed post-ANALYZE stats (ANALYZE can accompany any fix).
        assert s.grading.post_analyze_stats is not None
        assert s.grading.post_analyze_stats.is_file(), s.id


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
        if "AS hidden_statements" in query:
            return [{"hidden_statements": 4, "hidden_ms": 900.0, "visible_statements": 0}], None
        return [], None

    db = FakeDatabaseManager(handler=handler)
    out = run_find_slow_queries(db)
    stmts = [q for _, q, _ in db.executed_log if "FROM pg_stat_statements" in q]
    main = next(q for q in stmts if "ORDER BY" in q)
    count = next(q for q in stmts if "AS hidden_statements" in q)
    assert "userid <> (SELECT oid FROM pg_roles WHERE rolname = current_user)" in main
    assert "FILTER (WHERE userid = (SELECT oid FROM pg_roles WHERE rolname = current_user))" in count
    assert "AS visible_statements" in count
    # The agent is told how much was hidden (a deployment may share one role with the app).
    assert out["queries"] == []
    assert out["hidden_own_role_statements"] == 4
    assert out["hidden_own_role_total_time_ms"] == 900.0
    assert "include_system=True" in out["hidden_own_role_note"]

    # Other roles' statements are visible -> counted, but no note, however much time the
    # agent's own executions took (compare_queries re-runs slow originals under its role).
    def quiet(query: str, params: object) -> tuple[list[dict[str, object]], None]:
        if "AS hidden_statements" in query:
            return [{"hidden_statements": 3, "hidden_ms": 50_000.0, "visible_statements": 4}], None
        return [], None

    out_quiet = run_find_slow_queries(FakeDatabaseManager(handler=quiet))
    assert out_quiet["hidden_own_role_statements"] == 3
    assert out_quiet["hidden_own_role_total_time_ms"] == 50_000.0
    assert "hidden_own_role_note" not in out_quiet

    db2 = FakeDatabaseManager(handler=handler)
    out2 = run_find_slow_queries(db2, include_system=True)
    stmts2 = [q for _, q, _ in db2.executed_log if "FROM pg_stat_statements" in q]
    assert len(stmts2) == 1 and "userid <>" not in stmts2[0]
    assert "hidden_own_role_statements" not in out2
