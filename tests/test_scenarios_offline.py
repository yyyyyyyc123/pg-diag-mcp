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


@pytest.mark.parametrize(
    ("stmt", "name", "value"),
    [
        ("SET work_mem = '256MB'", "work_mem", "'256MB'"),
        ("SET SESSION work_mem TO '64MB';", "work_mem", "'64MB'"),
        ("set random_page_cost = 1.1", "random_page_cost", "1.1"),
        ("SET hash_mem_multiplier = 4", "hash_mem_multiplier", "4"),
        ("SET enable_nestloop = on", "enable_nestloop", "on"),
        ("SET enable_indexscan TO true", "enable_indexscan", "true"),
        # restore-the-default forms a DBA would actually write
        ("RESET random_page_cost", "random_page_cost", None),
        ("SET random_page_cost TO DEFAULT", "random_page_cost", None),
        ("ALTER DATABASE shop RESET random_page_cost", "random_page_cost", None),
        ('ALTER DATABASE "Shop DB" SET random_page_cost = 1.1', "random_page_cost", "1.1"),
        ("ALTER SYSTEM SET work_mem = '256MB'", "work_mem", "'256MB'"),
        ("ALTER ROLE app IN DATABASE shop SET work_mem TO '128MB'", "work_mem", "'128MB'"),
        ("ALTER USER app RESET work_mem", "work_mem", None),
        ("RESET enable_seqscan", "enable_seqscan", None),
    ],
)
def test_parse_config_statement_accepts_allowlisted_settings(
    stmt: str, name: str, value: str | None
) -> None:
    from pg_diag_mcp.bench.grader import parse_config_statement

    action = parse_config_statement(stmt)
    assert (action.name, action.value) == (name, value)


@pytest.mark.parametrize(
    "stmt",
    [
        "SET enable_nestloop = off",  # hint-style hack, not a configuration fix
        "SET enable_seqscan TO false",
        "ALTER DATABASE shop SET enable_nestloop = off",
        "SET LOCAL work_mem = '256MB'",
        "RESET ALL",
        "ALTER SYSTEM RESET ALL",
        "SET statement_timeout = 0",
        "ALTER SYSTEM SET shared_preload_libraries = 'x'",
        "SET session_replication_role = replica",
        "SET work_mem = '256MB'; SELECT 1",
        "SET work_mem = '1MB' -- x",
        "ALTER TABLE orders SET (fillfactor = 50)",
    ],
)
def test_parse_config_statement_rejects_others(stmt: str) -> None:
    from pg_diag_mcp.bench.grader import parse_config_statement

    with pytest.raises(GradingError):
        parse_config_statement(stmt)


def test_rewrite_param_sets_cover_every_distinct_workload_binding() -> None:
    from pg_diag_mcp.bench.grader import rewrite_param_sets

    s = next(x for x in discover_scenarios() if x.id == "dev_003_orders_status_stale_stats")
    assert rewrite_param_sets(s) == [["on_hold"], ["pending"]]


def test_unknown_grading_keys_are_rejected(tmp_path: Path) -> None:
    d = tmp_path / "dev" / "dev_998_y"
    d.mkdir(parents=True)
    (d / "scenario.toml").write_text(
        'id = "dev_998_y"\nsplit = "dev"\nroot_cause = "other"\n'
        '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
        "[grading]\nmin_buffer_reduction_pct = 90\n"
        '[grading.reference_fix]\nfix_type = "index"\nstatements = ["CREATE INDEX ON t (a)"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError, match="unknown \\[grading\\] keys"):
        load_scenario(d)


def test_setup_failing_and_assert_sql_are_loaded() -> None:
    s = next(x for x in discover_scenarios() if x.id == "dev_008_orders_user_index_left_invalid")
    assert s.failing_sql[0].startswith("SET statement_timeout")
    assert "CREATE INDEX CONCURRENTLY" in s.failing_sql[1]
    assert s.assert_sql and "indisvalid" in s.assert_sql[0]
    assert s.failing_sqlstate == "57014"  # must fail by cancellation, not by a typo
    bloat = next(x for x in discover_scenarios() if x.id == "dev_002_orders_failed_import_bloat")
    assert bloat.failing_sqlstate == "23505"  # the import must die on the duplicate key
    other = next(x for x in discover_scenarios() if x.id == "dev_001_orders_by_user_missing_index")
    assert other.failing_sql == [] and other.assert_sql == [] and other.failing_sqlstate is None


def test_failing_sqlstate_must_be_a_sqlstate(tmp_path: Path) -> None:
    d = tmp_path / "dev" / "dev_997_z"
    d.mkdir(parents=True)
    (d / "scenario.toml").write_text(
        'id = "dev_997_z"\nsplit = "dev"\nroot_cause = "table_or_index_bloat"\n'
        '[setup]\nfailing_sql = ["SELECT 1/0"]\nfailing_sqlstate = "division by zero"\n'
        '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
        '[grading]\n[grading.reference_fix]\nfix_type = "maintenance"\nstatements = ["VACUUM t"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError, match="failing_sqlstate"):
        load_scenario(d)


def test_submission_only_classes_are_not_scenario_targets() -> None:
    """`other` and `sort_or_memory_spill` stay submission options only (DESIGN.md): no scenario
    targets them (spills do not reproduce as latency on the reference environment)."""
    targets = {s.root_cause.value for s in discover_scenarios()}
    assert not targets & {"other", "sort_or_memory_spill"}


def test_plan_rows_counts_every_node_times_loops_including_removed_rows() -> None:
    from pg_diag_mcp.bench.grader import _plan_rows

    plan = {
        "Node Type": "Nested Loop", "Actual Rows": 10, "Actual Loops": 1,
        "Rows Removed by Join Filter": 3990,  # per-loop average x loops, like EXPLAIN
        "Plans": [
            {"Node Type": "Seq Scan", "Actual Rows": 2.0, "Actual Loops": 1,
             "Rows Removed by Filter": 698},
            # rescanned in-memory inner side: no buffers, but 2 loops x 2000 rows
            {"Node Type": "HashAggregate", "Actual Rows": 2000.0, "Actual Loops": 2,
             "Plans": [{"Node Type": "Seq Scan", "Actual Rows": 700.0, "Actual Loops": 1}]},
            # never executed
            {"Node Type": "Index Scan", "Actual Rows": 0, "Actual Loops": 0,
             "Rows Removed by Index Recheck": 5},
        ],
    }
    assert _plan_rows(plan) == (10 + 3990) + (2 + 698) + 2000 * 2 + 700 + 0


def test_grading_metric_key(tmp_path: Path) -> None:
    def write(metric_line: str) -> Path:
        d = tmp_path / "dev" / "dev_996_m"
        d.mkdir(parents=True, exist_ok=True)
        (d / "scenario.toml").write_text(
            'id = "dev_996_m"\nsplit = "dev"\nroot_cause = "stale_or_missing_statistics"\n'
            '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
            f"[grading]\n{metric_line}min_reduction_pct = 60\n"
            '[grading.reference_fix]\nfix_type = "maintenance"\nstatements = ["ANALYZE t"]\n',
            encoding="utf-8",
        )
        return d

    s = load_scenario(write(""))
    assert (s.grading.metric, s.grading.min_reduction_pct) == ("blocks", 60.0)
    assert load_scenario(write('metric = "rows"\n')).grading.metric == "rows"
    with pytest.raises(ScenarioError, match="grading.metric"):
        load_scenario(write('metric = "time"\n'))
    # the old threshold key name is rejected loudly, never silently defaulted
    d = write("")
    (d / "scenario.toml").write_text(
        (d / "scenario.toml").read_text().replace("min_reduction_pct", "min_block_reduction_pct"),
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError, match="unknown \\[grading\\] keys"):
        load_scenario(d)
