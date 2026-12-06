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
        '[grading]\nmin_reduction_pct = 50\n[grading.reference_fix]\nfix_type = "maintenance"\nstatements = ["VACUUM t"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError, match="failing_sqlstate"):
        load_scenario(d)


def test_submission_only_classes_are_not_scenario_targets() -> None:
    """`other` and `sort_or_memory_spill` stay submission options only (DESIGN.md): no scenario
    targets them (spills do not reproduce as latency on the reference environment)."""
    targets = {s.root_cause.value for s in discover_scenarios()}
    assert not targets & {"other", "sort_or_memory_spill"}


def test_dev_split_covers_every_target_class_twice() -> None:
    """DESIGN.md 4.1: the dev set is six target classes x 2 scenarios."""
    from collections import Counter

    counts = Counter(s.root_cause.value for s in discover_scenarios() if s.split == "dev")
    assert counts == {
        "missing_or_suboptimal_index": 2,
        "non_sargable_predicate": 2,
        "stale_or_missing_statistics": 2,
        "table_or_index_bloat": 2,
        "suboptimal_join_or_subquery": 2,
        "configuration_bottleneck": 2,
    }


def test_blind_split_structure() -> None:
    """DESIGN.md 4.1: 8-10 blind scenarios, six target classes only, at most two per class,
    every scenario self-contained (own post-ANALYZE stats, existing stats file, alternates and
    negatives), and no target SQL shared with the dev set."""
    from collections import Counter

    blind = discover_scenarios(split="blind")
    dev = discover_scenarios(split="dev")
    assert 8 <= len(blind) <= 10
    counts = Counter(s.root_cause.value for s in blind)
    assert set(counts) <= {
        "missing_or_suboptimal_index",
        "non_sargable_predicate",
        "stale_or_missing_statistics",
        "table_or_index_bloat",
        "suboptimal_join_or_subquery",
        "configuration_bottleneck",
    }
    assert len(counts) == 6 and max(counts.values()) <= 2
    for s in blind:
        assert s.id.startswith("blind_"), s.id
        assert s.stats_file.is_file(), s.id
        assert s.grading.post_analyze_stats is not None and s.grading.post_analyze_stats.is_file()
        assert s.grading.alternate_fixes, s.id
        assert s.grading.negative_fixes, s.id
        assert s.grading.reference_fix.fix_type in s.grading.allowed_fix_types, s.id
    assert not {s.target.sql for s in blind} & {s.target.sql for s in dev}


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


def _minimal_toml(setup: str = "", grading: str = "min_reduction_pct = 50\n") -> str:
    return (
        'id = "dev_995_r"\nsplit = "dev"\nroot_cause = "table_or_index_bloat"\n'
        f"[setup]\n{setup}"
        '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
        f"[grading]\n{grading}"
        '[grading.reference_fix]\nfix_type = "maintenance"\nstatements = ["VACUUM t"]\n'
    )


def _write_scenario(tmp_path: Path, text: str) -> Path:
    d = tmp_path / "dev" / "dev_995_r"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scenario.toml").write_text(text, encoding="utf-8")
    return d


def test_min_reduction_pct_is_required_and_range_checked(tmp_path: Path) -> None:
    assert load_scenario(_write_scenario(tmp_path, _minimal_toml())).grading.min_reduction_pct == 50.0
    with pytest.raises(ScenarioError, match="min_reduction_pct is required"):
        load_scenario(_write_scenario(tmp_path, _minimal_toml(grading="")))
    for bad in ("0", "120", '"80"', "true"):
        with pytest.raises(ScenarioError, match="min_reduction_pct must be"):
            load_scenario(_write_scenario(tmp_path, _minimal_toml(grading=f"min_reduction_pct = {bad}\n")))


def test_failing_sqlstate_is_required_for_statements_that_must_fail(tmp_path: Path) -> None:
    with pytest.raises(ScenarioError, match="failing_sqlstate is required"):
        load_scenario(_write_scenario(tmp_path, _minimal_toml(
            setup='failing_sql = ["SET statement_timeout = 1", "SELECT 1/0"]\n'
        )))
    # SET / RESET entries alone never fail, so no SQLSTATE is needed for them
    ok = load_scenario(_write_scenario(tmp_path, _minimal_toml(setup='failing_sql = ["SET work_mem = 64"]\n')))
    assert ok.failing_sqlstate is None
    ok = load_scenario(_write_scenario(tmp_path, _minimal_toml(
        setup='failing_sql = ["SELECT 1/0"]\nfailing_sqlstate = "22012"\n'
    )))
    assert ok.failing_sqlstate == "22012"


def test_early_returns_report_the_scenario_metric(tmp_path: Path) -> None:
    """An invalid submission on a rows-metric scenario must not be reported as "blocks"."""
    import dataclasses

    from pg_diag_mcp.bench.grader import grade_submission

    base = load_scenario(_write_scenario(tmp_path, _minimal_toml()))
    rows_scn = dataclasses.replace(base, grading=dataclasses.replace(base.grading, metric="rows"))
    # Fails model validation before any database work, so no runner is needed.
    res = grade_submission(None, rows_scn, {"fix_type": "index", "statements": []})  # type: ignore[arg-type]
    assert res.status == "invalid_submission" and res.metric == "rows" and res.reduction_pct is None


def test_plan_rows_rounding_bound_covers_per_loop_rounding() -> None:
    """PG 18 prints per-loop 'Rows Removed by ...' rounded to an integer (measured on 18.7: a
    1000-loop inner scan removing 2,250 rows in total shows 2 per loop -> 2,000). The bound
    must cover that error; single-loop nodes are exact."""
    from pg_diag_mcp.bench.grader import _plan_rows, _plan_rows_rounding_bound

    true_removed = 2250
    plan = {
        "Node Type": "Nested Loop", "Actual Rows": 1500.0, "Actual Loops": 1,
        "Rows Removed by Join Filter": 7,  # one loop: exact, no error
        "Plans": [
            {"Node Type": "Seq Scan", "Actual Rows": 1000.0, "Actual Loops": 1},
            {"Node Type": "Seq Scan", "Actual Rows": 1.5, "Actual Loops": 1000,
             "Rows Removed by Filter": 2},
        ],
    }
    reported = _plan_rows(plan)
    exact = 1500 + 7 + 1000 + 1500 + true_removed
    bound = _plan_rows_rounding_bound(plan)
    assert reported == exact - 250
    assert bound == 0.5 * 1000 + 0.005 * 1000
    assert abs(exact - reported) <= bound
    # an average under 0.5 removed rows per loop vanishes completely
    tiny = {"Node Type": "Seq Scan", "Actual Rows": 1.0, "Actual Loops": 1000, "Rows Removed by Filter": 0}
    assert _plan_rows(tiny) == 1000 and _plan_rows_rounding_bound(tiny) == 505.0


def test_rows_rounding_warning_only_when_bound_is_large() -> None:
    from pg_diag_mcp.bench.grader import GradeResult, _rows_rounding_warnings

    res = GradeResult(scenario_id="x", fix_type="index", status="pass", reason="")
    res.details = {
        "baseline": {"total_rows": 1_000_000, "rows_rounding_bound": 505.0},  # 0.05%: fine
        "post_fix": {"total_rows": 4_000, "rows_rounding_bound": 505.0},  # 12.6%: warn
    }
    warnings = _rows_rounding_warnings("reference", res)
    assert len(warnings) == 1 and "post_fix" in warnings[0]


def test_dev_003_held_orders_do_not_hardcode_ids_or_go_into_the_future() -> None:
    s = next(x for x in discover_scenarios() if x.id == "dev_003_orders_status_stale_stats")
    sql = " ".join(s.data_sql)
    assert "1000000" not in sql and "max(id)" in sql
    assert "interval" not in sql  # timestamps are derived from the existing range
    assert any("most_common_vals" in a for a in s.assert_sql)
    assert any("on_hold" in a and "count(*)" in a for a in s.assert_sql)


def test_self_check_retries_timing_once_and_only_warns_on_absolute_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    from types import SimpleNamespace

    from pg_diag_mcp.bench import grader as g

    s = next(x for x in discover_scenarios() if x.id == "dev_003_orders_status_stale_stats")

    class FakeRunner:
        @contextlib.contextmanager
        def trial(self, scenario, prefix):  # noqa: ANN001
            yield SimpleNamespace(ranking=[], target_query_id="q")

    def run(timings: list[tuple[float, float]]) -> dict:
        calls = iter(timings)

        def fake_grade(runner, scenario, sub, *, time_runs=0):  # noqa: ANN001
            res = g.GradeResult(scenario_id=scenario.id, fix_type=sub.fix_type, status="pass", reason="")
            if sub.rationale and time_runs:
                base, post = next(calls)
                res.details["timing"] = {"baseline": {"median_ms": base}, "post_fix": {"median_ms": post}}
            if sub.statements in [f.statements for f in scenario.grading.negative_fixes]:
                res.status = "fail"
            return res

        monkeypatch.setattr(g, "grade_submission", fake_grade)
        return g.validate_scenario(FakeRunner(), s)  # type: ignore[arg-type]

    # a noisy first measurement is re-measured once and the second one decides
    rep = run([(40.0, 35.0), (40.0, 1.0)])
    assert rep["ok"] and len(rep["reference_time_attempts"]) == 2 and rep["warnings"] == []
    # failing twice fails the check
    rep = run([(40.0, 35.0), (40.0, 38.0)])
    assert not rep["ok"] and not rep["reference_time_ok"]
    # a clear first measurement is not repeated
    rep = run([(40.0, 1.0)])
    assert rep["ok"] and len(rep["reference_time_attempts"]) == 1
    # a fast machine (baseline under the floor) only warns
    rep = run([(5.0, 0.2)])
    assert rep["ok"] and any("baseline" in w for w in rep["warnings"])


def test_allowed_fix_types_default_by_root_cause_and_override(tmp_path: Path) -> None:
    from pg_diag_mcp.bench.scenarios import DEFAULT_ALLOWED_FIX_TYPES

    def write(root_cause: str, extra: str = "", ref_type: str = "maintenance") -> Path:
        d = tmp_path / "dev" / "dev_995_f"
        d.mkdir(parents=True, exist_ok=True)
        (d / "scenario.toml").write_text(
            f'id = "dev_995_f"\nsplit = "dev"\nroot_cause = "{root_cause}"\n'
            '[[workload]]\nsql = "SELECT 1"\ntarget = true\n'
            f"[grading]\nmin_reduction_pct = 60\n{extra}"
            f'[grading.reference_fix]\nfix_type = "{ref_type}"\nstatements = ["ANALYZE t"]\n',
            encoding="utf-8",
        )
        return d

    # statistics faults: a rewrite cannot refresh statistics, so it is not accepted by default
    stats = load_scenario(write("stale_or_missing_statistics"))
    assert stats.grading.allowed_fix_types == ("index", "maintenance", "config")
    assert "rewrite" not in DEFAULT_ALLOWED_FIX_TYPES[stats.root_cause]
    # every other root cause accepts all four by default
    assert load_scenario(write("missing_or_suboptimal_index")).grading.allowed_fix_types == (
        "index", "rewrite", "maintenance", "config")
    # a scenario may override (order normalised)
    over = load_scenario(write("stale_or_missing_statistics", 'allowed_fix_types = ["maintenance", "rewrite"]\n'))
    assert over.grading.allowed_fix_types == ("rewrite", "maintenance")
    for bad in ('[]', '["rewrite", "rewrite"]', '["hint"]', '"rewrite"'):
        with pytest.raises(ScenarioError, match="allowed_fix_types"):
            load_scenario(write("stale_or_missing_statistics", f"allowed_fix_types = {bad}\n"))
    # the reference (and alternates) must be of an accepted type, or the scenario cannot pass
    with pytest.raises(ScenarioError, match="does not accept"):
        load_scenario(write("stale_or_missing_statistics", ref_type="rewrite"))


def test_disallowed_fix_type_is_graded_fail_before_any_clone_work() -> None:
    from pg_diag_mcp.bench.grader import grade_submission

    class _NoClone:
        def prepared_clone(self, *a, **k):  # pragma: no cover - must never be reached
            raise AssertionError("a disallowed fix type must not touch the database")

    s = next(x for x in discover_scenarios() if x.id == "dev_003_orders_status_stale_stats")
    res = grade_submission(
        _NoClone(),  # type: ignore[arg-type]
        s,
        {"root_cause": "stale_or_missing_statistics", "fix_type": "rewrite",
         "statements": [s.target.sql], "rationale": "x"},
    )
    assert res.status == "fail" and res.metric == s.grading.metric and res.root_cause_correct
    assert "not accepted for this root cause" in res.reason
    # dev_003 documents the statistics-hiding rewrites as negatives
    rewrites = [n for n in s.grading.negative_fixes if n.fix_type == "rewrite"]
    assert any("status || ''" in n.statements[0] for n in rewrites)


def test_normalized_constants_are_aligned_with_the_scenario_sql() -> None:
    import pytest as _pytest

    from pg_diag_mcp.bench.grader import GradingError, align_normalized_constants

    orig = "SELECT count(*) FROM orders WHERE (created_at AT TIME ZONE 'UTC')::date = $1 AND n > -2.5 AND s = 'it''s'"
    norm = "SELECT count(*) FROM orders WHERE (created_at AT TIME ZONE $2)::date = $1 AND n > $3 AND s = $4"
    assert align_normalized_constants(orig, norm, 1) == {2: "UTC", 3: "-2.5", 4: "it's"}
    assert align_normalized_constants("SELECT 1 LIMIT 10", "SELECT $1 LIMIT $2", 0) == {1: "1", 2: "10"}
    with _pytest.raises(GradingError):
        align_normalized_constants(orig, norm.replace("orders", "users"), 1)
    with _pytest.raises(GradingError, match="unsupported"):
        align_normalized_constants("SELECT x FROM t WHERE a = ARRAY[1]", "SELECT x FROM t WHERE a = $1", 0)
