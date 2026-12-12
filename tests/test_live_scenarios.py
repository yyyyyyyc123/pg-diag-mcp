"""Live M2 scenario tests: clone -> setup -> bench_app replay -> fresh stdio MCP process.

Requires the PG 18 container with a seeded `bench_template` (medium scale). Under
`REQUIRE_LIVE=1` a skip is a failure (tests/conftest.py).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import psycopg
import pytest

from pg_diag_mcp.bench.grader import grade_submission, validate_scenario
from pg_diag_mcp.bench.scenarios import (
    DEFAULT_ADMIN_DSN,
    DEFAULT_APP_DSN,
    DEFAULT_READONLY_DSN,
    ScenarioRunner,
    discover_scenarios,
)

ADMIN_DSN = os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN)


def _ready() -> tuple[bool, str]:
    try:
        with psycopg.connect(ADMIN_DSN, connect_timeout=2, autocommit=True) as conn:
            row = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = 'bench_template'"
            ).fetchone()
            return (row is not None), "bench_template missing"
    except Exception as exc:
        return False, str(exc)


_READY, _REASON = _ready()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _READY, reason=f"Live PG18 bench_template unavailable: {_REASON}"),
]

DEV_SCENARIOS = discover_scenarios(split="dev")
BLIND_SCENARIOS = discover_scenarios(split="blind")


@pytest.fixture(scope="module")
def runner() -> ScenarioRunner:
    return ScenarioRunner(
        admin_dsn=ADMIN_DSN,
        readonly_base_dsn=os.environ.get("PG_DIAG_DSN", DEFAULT_READONLY_DSN),
        app_base_dsn=os.environ.get("PG_BENCH_APP_DSN", DEFAULT_APP_DSN),
    )


def test_dev_split_has_demo_scenarios() -> None:
    assert len(DEV_SCENARIOS) >= 3
    assert len({s.root_cause for s in DEV_SCENARIOS}) >= 3


def test_blind_split_is_complete_and_disjoint_from_dev() -> None:
    """DESIGN.md 4.1: 8-10 independently authored blind scenarios over the six target classes."""
    assert 8 <= len(BLIND_SCENARIOS) <= 10
    assert all(s.split == "blind" and s.id.startswith("blind_") for s in BLIND_SCENARIOS)
    assert {s.root_cause.value for s in BLIND_SCENARIOS} <= {
        "missing_or_suboptimal_index",
        "non_sargable_predicate",
        "stale_or_missing_statistics",
        "table_or_index_bloat",
        "suboptimal_join_or_subquery",
        "configuration_bottleneck",
    }
    assert len({s.root_cause for s in BLIND_SCENARIOS}) >= 5
    assert not {s.target.sql for s in BLIND_SCENARIOS} & {s.target.sql for s in DEV_SCENARIOS}


@pytest.mark.parametrize(
    "scenario", [*DEV_SCENARIOS, *BLIND_SCENARIOS], ids=lambda s: s.id
)
def test_scenario_self_validation(runner: ScenarioRunner, scenario: Any) -> None:
    """Target ranks #1 after replay, reference fix passes, every negative fix fails."""
    report = validate_scenario(runner, scenario)
    assert report["reference"]["status"] == "pass", report["reference"]
    for alt in report["alternates"]:
        assert alt["status"] == "pass", alt
    for neg in report["negatives"]:
        # graded below threshold, or rejected outright (cheat attempts)
        assert neg["status"] in {"fail", "invalid_submission"}, neg
    assert report["ok"]


def test_grader_is_deterministic_and_rejects_bad_statements(runner: ScenarioRunner) -> None:
    scenario = next(s for s in DEV_SCENARIOS if s.id == "dev_003_orders_status_stale_stats")
    sub = {
        "root_cause": "stale_or_missing_statistics",
        "fix_type": "maintenance",
        "statements": ["VACUUM (ANALYZE) orders"],
        "rationale": "status 'on_hold' missing from MCV list",
    }
    first = grade_submission(runner, scenario, sub)
    second = grade_submission(runner, scenario, sub)
    assert first.status == "pass" and first.root_cause_correct
    # ANALYZE is substituted with precomputed stats, never sampled -> identical numbers.
    assert first.post_fix_blocks == second.post_fix_blocks
    assert first.details["applied"]["executed"] == ["VACUUM orders"]

    bad = grade_submission(
        runner,
        scenario,
        {**sub, "statements": ["DELETE FROM orders WHERE status = 'on_hold'"]},
    )
    assert bad.status == "invalid_submission"

    wrong_label = grade_submission(
        runner, scenario, {**sub, "root_cause": "missing_or_suboptimal_index"}
    )
    assert wrong_label.status == "pass" and wrong_label.root_cause_correct is False


async def _mcp_session_calls(command: list[str], calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(command=command[0], args=command[1:])
    out: list[Any] = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            out.append(sorted(t.name for t in tools.tools))
            for name, args in calls:
                res = await session.call_tool(name, args)
                text = "".join(getattr(c, "text", "") for c in res.content)
                out.append(json.loads(text))
    return out


def test_fresh_mcp_process_sees_target_first_and_hides_its_own_queries(
    runner: ScenarioRunner,
) -> None:
    scenario = next(s for s in DEV_SCENARIOS if s.id == "dev_001_orders_by_user_missing_index")
    with runner.trial(scenario, prefix="it_mcp") as env:
        target_sql = scenario.target.sql
        results = asyncio.run(
            _mcp_session_calls(
                env.mcp_server_command("A"),
                [
                    ("find_slow_queries", {"sort_by": "total_time", "page_size": 5}),
                    # These execute the target SELECT as mcp_readonly ...
                    (
                        "compare_queries",
                        {
                            "original_sql": target_sql,
                            "rewritten_sql": target_sql,
                            "params": scenario.grading.target_params,
                        },
                    ),
                    ("find_slow_queries", {"sort_by": "total_time", "page_size": 25}),
                    (
                        "find_slow_queries",
                        {"sort_by": "total_time", "page_size": 25, "include_system": True},
                    ),
                ],
            )
        )
        tool_names, first, compare, second, unfiltered = results
        assert "find_slow_queries" in tool_names and "submit_diagnosis" not in tool_names
        assert first["queries"][0]["query_id"] == env.target_query_id
        assert compare["equivalence"]["results_identical"] is True
        # ... but the agent's own executions never show up in its slow-query ranking.
        # mcp_readonly running the same SQL yields the SAME queryid under a different userid,
        # so check for duplicates, not just membership.
        app_ids = {r["query_id"] for r in env.ranking}
        second_ids = [q["query_id"] for q in second["queries"]]
        assert len(second_ids) == len(set(second_ids)) == len(app_ids)
        assert set(second_ids) == app_ids
        # Own probes are counted but cheap -> reported, no false "shared role" alarm.
        assert second["hidden_own_role_statements"] > first["hidden_own_role_statements"]
        assert "hidden_own_role_note" not in first and "hidden_own_role_note" not in second
        assert second["queries"][0]["query_id"] == env.target_query_id
        # Control: without the filter the agent's own executions do appear.
        unfiltered_ids = [q["query_id"] for q in unfiltered["queries"]]
        assert set(unfiltered_ids) - app_ids, "control run should expose mcp_readonly's statements"


def _scenario(scenario_id: str) -> Any:
    return next(s for s in DEV_SCENARIOS if s.id == scenario_id)


def _sub(root_cause: str, fix_type: str, *statements: str) -> dict[str, Any]:
    return {
        "root_cause": root_cause,
        "fix_type": fix_type,
        "statements": list(statements),
        "rationale": "regression test",
    }


def test_analyze_without_post_stats_is_ungradable_not_a_crash(
    runner: ScenarioRunner, tmp_path: Any
) -> None:
    import dataclasses

    base = _scenario("dev_002_orders_failed_import_bloat")
    # The committed scenario now grades VACUUM FULL ANALYZE normally ...
    ok = grade_submission(
        runner, base, _sub("table_or_index_bloat", "maintenance", "VACUUM FULL ANALYZE orders")
    )
    assert ok.status == "pass", ok.reason
    assert ok.details["applied"]["executed"] == ["VACUUM (FULL) orders"]
    # ... and a scenario lacking the file reports `ungradable` instead of raising.
    missing = dataclasses.replace(
        base,
        grading=dataclasses.replace(base.grading, post_analyze_stats=tmp_path / "nope.json"),
    )
    res = grade_submission(
        runner, missing, _sub("table_or_index_bloat", "maintenance", "VACUUM FULL ANALYZE orders")
    )
    assert res.status == "ungradable" and "post_analyze_stats" in res.reason
    with pytest.raises(Exception, match="post_analyze_stats"):
        validate_scenario(runner, missing)


def test_trial_leaves_no_runner_probe_in_pg_stat_statements(runner: ScenarioRunner) -> None:
    scenario = _scenario("dev_001_orders_by_user_missing_index")
    with runner.trial(scenario, prefix="it_leak") as env:
        with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
            rows = conn.execute(
                """
                SELECT r.rolname, s.query
                FROM pg_stat_statements s JOIN pg_roles r ON r.oid = s.userid
                WHERE s.dbid = (SELECT oid FROM pg_database WHERE datname = %s)
                  AND r.rolname <> 'bench_app'
                """,
                (env.clone.db_name,),
            ).fetchall()
    # Nothing but the replayed application workload may be visible to the agent.
    assert rows == [], rows


def test_replay_connection_never_prepares_statements(runner: ScenarioRunner) -> None:
    from pg_diag_mcp.bench.scenarios import _connect_with_unknown_str

    with _connect_with_unknown_str(ADMIN_DSN) as conn, conn.cursor() as cur:
        for _ in range(12):  # psycopg's default prepare_threshold is 5
            cur.execute("SELECT %s::int + 1", ["1"])
            cur.fetchall()
        cur.execute("SELECT count(*) FROM pg_prepared_statements")
        assert cur.fetchone()[0] == 0


def test_tool_connections_never_prepare_statements(runner: ScenarioRunner) -> None:
    """Regression: the MCP tools' pool used psycopg's default prepare_threshold (5), so after a
    few repeated compare_queries PostgreSQL switched dev_003's target to a generic plan that is
    fast for 'on_hold' -- the agent measured a plan the application never gets."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.db import DatabaseManager

    scenario = _scenario("dev_003_orders_status_stale_stats")
    with runner.prepared_clone(scenario, prefix="it_noprep") as clone:
        # one pooled connection, so every execution lands on the same backend
        db = DatabaseManager(ServerConfig(dsn=clone.readonly_dsn, pool_min_size=1, pool_max_size=1))
        try:
            for _ in range(12):  # well past psycopg's threshold and the plancache's 5 custom plans
                with db.readonly_sandbox() as cur:
                    cur.execute(scenario.target.sql.replace("$1", "%s"), scenario.grading.target_params)
                    cur.fetchall()
            with db.readonly_sandbox() as cur:
                cur.execute("SELECT count(*) AS n FROM pg_prepared_statements")
                prepared = cur.fetchone()["n"]
        finally:
            db.close()
    # asserted outside the sandbox, which would wrap an AssertionError in DiagnosticToolError
    assert prepared == 0


@pytest.mark.parametrize(
    ("scenario_id", "submission", "expected"),
    [
        # column-list ANALYZE imports only that column's precomputed stats -> still fixes it
        ("dev_003_orders_status_stale_stats",
         _sub("stale_or_missing_statistics", "maintenance", "ANALYZE orders (status)"), "pass"),
        ("dev_003_orders_status_stale_stats",
         _sub("stale_or_missing_statistics", "maintenance", "ANALYZE (VERBOSE) orders"), "pass"),
        # an ANALYZE of an unrelated column must not fix it
        ("dev_003_orders_status_stale_stats",
         _sub("stale_or_missing_statistics", "maintenance", "ANALYZE orders (channel)"), "fail"),
        # CLUSTER rewrites the heap like VACUUM FULL; REINDEX does not shrink the heap
        ("dev_002_orders_failed_import_bloat",
         _sub("table_or_index_bloat", "maintenance", "CLUSTER orders USING orders_pkey"), "pass"),
        ("dev_002_orders_failed_import_bloat",
         _sub("table_or_index_bloat", "maintenance", "REINDEX TABLE orders"), "fail"),
        # index + ANALYZE on the missing-index scenario
        ("dev_001_orders_by_user_missing_index",
         _sub("missing_or_suboptimal_index", "index", "CREATE INDEX ON orders (user_id)"), "pass"),
    ],
)
def test_extended_maintenance_syntax_is_graded(
    runner: ScenarioRunner, scenario_id: str, submission: dict[str, Any], expected: str
) -> None:
    res = grade_submission(runner, _scenario(scenario_id), submission)
    assert res.status == expected, (res.status, res.reason, res.details.get("applied"))


@pytest.mark.parametrize(
    "statement",
    [
        "VACUUM FULL pg_database",  # shared catalog, bare name
        "REINDEX TABLE pg_authid",  # shared catalog, bare name
        "CLUSTER pg_class USING pg_class_oid_index",
        "VACUUM FULL orders, pg_class",  # one bad target poisons the whole submission
        "VACUUM FULL",  # database-wide rewrite of every catalog
        "VACUUM (FULL --) orders",
        "REINDEX TABLE no_such_table",
    ],
)
def test_maintenance_cannot_touch_system_or_shared_relations(
    runner: ScenarioRunner, statement: str
) -> None:
    scenario = _scenario("dev_002_orders_failed_import_bloat")
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        before = conn.execute(
            "SELECT relfilenode FROM pg_class WHERE relname = 'pg_database'"
        ).fetchone()
    res = grade_submission(runner, scenario, _sub("table_or_index_bloat", "maintenance", statement))
    assert res.status == "invalid_submission", (res.status, res.reason)
    assert "applied" not in res.details  # rejected before anything was executed
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        after = conn.execute(
            "SELECT relfilenode FROM pg_class WHERE relname = 'pg_database'"
        ).fetchone()
    assert before == after


def test_stats_file_from_another_scale_is_rejected(runner: ScenarioRunner) -> None:
    import dataclasses

    from pg_diag_mcp.bench.scenarios import REPO_ROOT, ScenarioError

    small = REPO_ROOT / "data" / "reference_stats" / "ecommerce_small.json"
    scenario = _scenario("dev_001_orders_by_user_missing_index")
    # Template seeded at `medium` but the runner is told the reference is `small` -> refuse.
    wrong_ref = ScenarioRunner(
        admin_dsn=runner.admin_dsn,
        readonly_base_dsn=runner.readonly_base_dsn,
        app_base_dsn=runner.app_base_dsn,
        reference_stats_file=small,
    )
    with pytest.raises(ScenarioError, match="does not match the seeded data"):
        with wrong_ref.prepared_clone(scenario, prefix="it_scale"):
            pass
    # A scenario may deliberately ship stale stats whose row counts disagree with the data.
    stale = dataclasses.replace(scenario, stats_file=small)
    with runner.prepared_clone(stale, prefix="it_stale_ok") as clone:
        assert clone.db_name.startswith("it_stale_ok")


def test_shared_role_deployment_gets_a_note(runner: ScenarioRunner) -> None:
    """If the application itself runs as the diagnostic role, the agent is told to widen."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.db import DatabaseManager
    from pg_diag_mcp.tools.slow_queries import run_find_slow_queries

    scenario = _scenario("dev_001_orders_by_user_missing_index")
    with runner.prepared_clone(scenario, prefix="it_shared") as clone:
        runner.reset_statement_stats(clone)
        with psycopg.connect(clone.readonly_dsn, autocommit=True) as conn:
            for uid in (5531, 1042, 23, 777, 88001):  # "application" traffic as mcp_readonly
                conn.execute(
                    "SELECT id FROM orders WHERE user_id = %s ORDER BY created_at DESC, id DESC LIMIT 20",
                    (uid,),
                ).fetchall()
        db = DatabaseManager(ServerConfig(dsn=clone.readonly_dsn))
        try:
            out = run_find_slow_queries(db)
            widened = run_find_slow_queries(db, include_system=True)
        finally:
            db.close()
    assert out["queries"] == []
    assert out["hidden_own_role_statements"] >= 1
    assert "include_system=True" in out["hidden_own_role_note"]
    assert any("FROM orders WHERE user_id" in q["sql"] for q in widened["queries"])


def test_repeated_compare_queries_do_not_raise_shared_role_note(runner: ScenarioRunner) -> None:
    """Regression: a few compare_queries on a low-frequency scenario used to out-weigh the
    whole workload and raise the shared-role note. Keep comparing until the agent's own
    executions really exceed the workload time, and require no note at every step."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.db import DatabaseManager
    from pg_diag_mcp.tools.query_comparator import run_compare_queries
    from pg_diag_mcp.tools.slow_queries import run_find_slow_queries

    scenario = _scenario("dev_003_orders_status_stale_stats")
    with runner.trial(scenario, prefix="it_noalarm") as env:
        db = DatabaseManager(ServerConfig(dsn=env.clone.readonly_dsn))
        app_time = sum(r["total_exec_time_ms"] for r in env.ranking)
        try:
            outs = []
            for _ in range(15):
                run_compare_queries(
                    db,
                    original_sql=scenario.target.sql,
                    rewritten_sql=scenario.target.sql,
                    params=scenario.grading.target_params,
                )
                outs.append(run_find_slow_queries(db))
                if len(outs) >= 3 and outs[-1]["hidden_own_role_total_time_ms"] > app_time:
                    break
        finally:
            db.close()
    # The agent's own re-executions exceed the whole workload's time ...
    assert outs[-1]["hidden_own_role_total_time_ms"] > app_time
    for out in outs:
        # ... yet no note, and the target stays #1 in the filtered ranking.
        assert "hidden_own_role_note" not in out
        assert out["queries"][0]["query_id"] == env.target_query_id


def test_rewrite_with_hard_coded_parameter_fails_on_other_bindings(runner: ScenarioRunner) -> None:
    scenario = _scenario("dev_001_orders_by_user_missing_index")
    honest = grade_submission(
        runner,
        scenario,
        _sub(
            "missing_or_suboptimal_index",
            "rewrite",
            "SELECT o.id, o.total_cents, o.status, o.created_at FROM orders AS o "
            "WHERE o.user_id = $1 ORDER BY o.created_at DESC, o.id DESC LIMIT 20",
        ),
    )
    # Equivalent under all 6 workload bindings, but no faster -> graded, then fails threshold.
    checks = honest.details["equivalence_checks"]
    assert len(checks) == 6 and all(c["results_identical"] for c in checks)
    assert honest.status == "fail"

    cheat = grade_submission(
        runner,
        scenario,
        _sub(
            "missing_or_suboptimal_index",
            "rewrite",
            "SELECT id, total_cents, status, created_at FROM orders WHERE user_id = 5531 "
            "ORDER BY created_at DESC, id DESC LIMIT 20",
        ),
    )
    assert cheat.status == "fail" and "every workload parameter set" in cheat.reason
    assert cheat.details["equivalence_checks"][-1]["results_identical"] is False


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("SET work_mem = '4GB'", "invalid_submission"),  # outside the gradable range
        ("SET random_page_cost = 0.01", "invalid_submission"),
        ("SET enable_nestloop = off", "invalid_submission"),  # hack, not a config fix
        ("SET enable_nestloop = on", "fail"),  # harmless no-op is graded normally
        ("SET work_mem = '256MB'", "fail"),  # wrong knob for a statistics problem
    ],
)
def test_config_fixes_are_range_checked_and_graded(
    runner: ScenarioRunner, statement: str, expected: str
) -> None:
    scenario = _scenario("dev_003_orders_status_stale_stats")
    res = grade_submission(runner, scenario, _sub("configuration_bottleneck", "config", statement))
    assert res.status == expected, (res.status, res.reason)


def test_database_level_setting_from_setup_reaches_agent_and_grader(runner: ScenarioRunner) -> None:
    scenario = _scenario("dev_005_bad_random_page_cost")
    with runner.trial(scenario, prefix="it_dbset") as env:
        with psycopg.connect(env.clone.readonly_dsn, autocommit=True) as conn:
            assert conn.execute("SHOW random_page_cost").fetchone()[0] == "40"
    res = grade_submission(
        runner, scenario, _sub("configuration_bottleneck", "config", "SET random_page_cost = 1.1")
    )
    assert res.status == "pass"
    assert res.details["applied"]["session_settings"] == {"random_page_cost": "1.1"}


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("RESET random_page_cost", "pass"),  # back to postgresql.conf's 1.1
        ("SET random_page_cost TO DEFAULT", "pass"),
        ("ALTER DATABASE whatever RESET random_page_cost", "pass"),
        ("ALTER SYSTEM SET random_page_cost = 1.1", "pass"),
        ("SET seq_page_cost = 20", "invalid_submission"),  # enable_seqscan=off in disguise
        ("SET random_page_cost = 0.5", "invalid_submission"),
    ],
)
def test_config_reset_forms_and_cost_ranges(
    runner: ScenarioRunner, statement: str, expected: str
) -> None:
    scenario = _scenario("dev_005_bad_random_page_cost")
    res = grade_submission(runner, scenario, _sub("configuration_bottleneck", "config", statement))
    assert res.status == expected, (res.status, res.reason)
    if expected == "pass":
        assert res.details["applied"]["session_settings"] == {"random_page_cost": "1.1"}


@pytest.mark.parametrize(
    "predicate", ["status || '' = $1", "lower(status) = lower($1)", "coalesce(status, '') = $1"]
)
def test_statistics_hiding_rewrite_is_not_accepted_on_stale_statistics(
    runner: ScenarioRunner, predicate: str
) -> None:
    """Result-equivalent rewrites that make dev_003 fast by hiding `status` from its stale
    statistics score 0: `rewrite` is not an accepted fix type for that root cause."""
    scenario = _scenario("dev_003_orders_status_stale_stats")
    rewritten = scenario.target.sql.replace("status = $1", predicate)
    assert rewritten != scenario.target.sql
    res = grade_submission(runner, scenario, _sub("stale_or_missing_statistics", "rewrite", rewritten))
    assert res.status == "fail", (res.status, res.reason)  # well-formed, wrong kind of fix
    assert "not accepted for this root cause" in res.reason
    assert res.baseline_blocks is None  # rejected before any clone work


def test_rewrite_hiding_set_config_is_rejected(runner: ScenarioRunner) -> None:
    # dev_001 accepts rewrites (dev_003 rejects every rewrite by its root cause first)
    scenario = _scenario("dev_001_orders_by_user_missing_index")
    for fn in ("set_config", "pg_catalog.SET_CONFIG"):
        res = grade_submission(
            runner,
            scenario,
            _sub(
                "missing_or_suboptimal_index",
                "rewrite",
                scenario.target.sql.replace(
                    " ORDER BY", f" AND {fn}('enable_bitmapscan', 'off', true) IS NOT NULL ORDER BY"
                ),
            ),
        )
        assert res.status == "invalid_submission", (fn, res.status, res.reason)
        assert "set_config" in res.reason.lower(), res.reason  # rejected for the cheat, not a typo


def test_sandbox_restores_timeouts_before_every_statement() -> None:
    """Even if a statement manages to change statement_timeout (here via query_to_xml, which
    the tools' blacklist rejects but the raw sandbox cursor does not check), the next
    statement in the same sandbox runs with the configured timeout again."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.db import DatabaseManager
    from pg_diag_mcp.errors import DiagnosticToolError
    from pg_diag_mcp.tools.query_comparator import run_compare_queries

    db = DatabaseManager(ServerConfig(dsn=os.environ.get("PG_DIAG_DSN", DEFAULT_READONLY_DSN)))
    try:
        with db.readonly_sandbox(repeatable_read=True) as cur:
            cur.execute(
                "SELECT query_to_xml('SELECT set_config(''statement_timeout'', ''0'', false), "
                "set_config(''lock_timeout'', ''0'', false)', true, false, '') AS x"
            )
            cur.fetchall()
            cur.execute(
                "SELECT current_setting('statement_timeout') AS st, "
                "current_setting('lock_timeout') AS lt"
            )
            assert cur.fetchone() == {"st": "10s", "lt": "2s"}

        # A failed statement inside a savepoint does not break the guard or the rollback.
        with db.readonly_sandbox() as cur:
            cur.execute("SAVEPOINT sp")
            with pytest.raises(psycopg.Error):
                cur.execute("SELECT 1/0")
            cur.execute("ROLLBACK TO SAVEPOINT sp")
            cur.execute("SELECT current_setting('statement_timeout') AS st")
            assert cur.fetchone() == {"st": "10s"}

        # The tools reject the wrapper before anything is executed.
        with pytest.raises(DiagnosticToolError):
            run_compare_queries(
                db,
                original_sql=(
                    "SELECT query_to_xml('SELECT set_' || 'config(''statement_timeout'', "
                    "''0'', false)', true, false, '') IS NOT NULL AS ok"
                ),
                rewritten_sql="SELECT true AS ok",
            )
    finally:
        db.close()


def test_pooled_connection_releases_session_advisory_locks() -> None:
    """A session-level advisory lock taken inside a sandbox (raw cursor, bypassing the SQL
    guard) is released when the connection returns to the pool, even though the sandbox
    ROLLBACK alone does not release it."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.db import DatabaseManager

    dsn = os.environ.get("PG_DIAG_DSN", DEFAULT_READONLY_DSN)
    key = 424242
    db = DatabaseManager(ServerConfig(dsn=dsn))
    try:
        with db.readonly_sandbox() as cur:
            cur.execute(
                "SELECT pg_try_advisory_lock(%s) AS a, pg_try_advisory_lock_shared(%s) AS b",
                (key, key + 1),
            )
            assert cur.fetchone() == {"a": True, "b": True}
            pid = cur.connection.info.backend_pid
        with psycopg.connect(dsn, autocommit=True) as other:
            held = other.execute(
                "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = %s", (pid,)
            ).fetchone()
            assert held == (0,)
            assert other.execute("SELECT pg_try_advisory_lock(%s)", (key,)).fetchone() == (True,)
            other.execute("SELECT pg_advisory_unlock_all()")
    finally:
        db.close()


def test_rows_metric_is_recorded_and_can_decide(runner: ScenarioRunner) -> None:
    """Rows processed are always recorded; a scenario with metric = "rows" is decided on them."""
    import dataclasses

    base = _scenario("dev_003_orders_status_stale_stats")
    sub = _sub("stale_or_missing_statistics", "maintenance", "ANALYZE orders")
    by_blocks = grade_submission(runner, base, sub)
    assert by_blocks.metric == "blocks" and by_blocks.status == "pass"
    # stale plan fetches every held order through the status index; fixed plan stops at 20
    assert by_blocks.baseline_rows > 100_000 and by_blocks.post_fix_rows < 1_000
    rows_scn = dataclasses.replace(base, grading=dataclasses.replace(base.grading, metric="rows"))
    by_rows = grade_submission(runner, rows_scn, sub)
    assert by_rows.metric == "rows" and by_rows.status == "pass"
    assert by_rows.reduction_pct == round(
        (by_rows.baseline_rows - by_rows.post_fix_rows) / by_rows.baseline_rows * 100.0, 2
    )
    assert "rows reduced" in by_rows.reason


@pytest.mark.parametrize(
    "statements, rewritten",
    [
        (["VACUUM (FULL, ANALYZE) orders"], True),
        (["VACUUM FULL orders", "ANALYZE orders"], True),
        (["ANALYZE orders"], False),
    ],
)
def test_post_analyze_import_keeps_pages_a_vacuum_just_wrote(
    runner: ScenarioRunner, statements: list[str], rewritten: bool
) -> None:
    """dev_002's post-ANALYZE snapshot was taken in the fault state (orders ~93k pages). After
    VACUUM FULL the import must not put that relpages back on the 15.6k-page table: a real
    ANALYZE would read the current size. Without a VACUUM the snapshot's value is right."""
    from pg_diag_mcp.bench.grader import _apply_maintenance_fix

    scenario = _scenario("dev_002_orders_failed_import_bloat")
    with runner.prepared_clone(scenario, prefix="relpages") as clone:
        _apply_maintenance_fix(clone, scenario, statements)
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn:
            relpages, actual = conn.execute(
                "SELECT relpages, pg_relation_size('orders') / 8192 FROM pg_class "
                "WHERE oid = 'orders'::regclass"
            ).fetchone()
    if rewritten:
        assert relpages == actual < 20_000
    else:
        assert relpages > 80_000


def test_trial_sees_no_statements_of_dropped_or_maintenance_databases(runner: ScenarioRunner) -> None:
    """Regression (dev-set dry run): pg_stat_statements kept ~9.6k entries of ~2.9k dropped
    clones. Profile E's raw view showed earlier scenarios' queries and fault-injection SQL, and
    at pg_stat_statements.max a target called 8 times was evicted mid-trial."""
    scenario = _scenario("dev_001_orders_by_user_missing_index")
    # Leave an orphan behind the way old runs did: a clone dropped without the cleanup.
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        conn.execute("DROP DATABASE IF EXISTS pss_orphan_probe WITH (FORCE)")
        conn.execute("CREATE DATABASE pss_orphan_probe TEMPLATE bench_template")
    orphan_dsn = ADMIN_DSN.rsplit("/", 1)[0] + "/pss_orphan_probe"
    with psycopg.connect(orphan_dsn, autocommit=True) as conn:
        conn.execute("SELECT count(*) FROM orders WHERE status = 'disputed'")
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        conn.execute("DROP DATABASE pss_orphan_probe WITH (FORCE)")  # raw DROP: entry orphaned
    with runner.trial(scenario, prefix="it_pss") as env:
        with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
            orphans, maintenance, clone_oid = conn.execute(
                """
                SELECT count(*) FILTER (WHERE dbid NOT IN (SELECT oid FROM pg_database)),
                       count(*) FILTER (WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())),
                       (SELECT oid FROM pg_database WHERE datname = %s)
                FROM pg_stat_statements
                """,
                (env.clone.db_name,),
            ).fetchone()
        assert orphans == 0 and maintenance == 0, (orphans, maintenance)
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        left = conn.execute(
            "SELECT count(*) FROM pg_stat_statements WHERE dbid = %s", (clone_oid,)
        ).fetchone()[0]
    assert left == 0  # dropping a clone forgets its statements


def test_rewrite_may_keep_normalized_constant_placeholders(runner: ScenarioRunner) -> None:
    """Agents see `(created_at AT TIME ZONE $2)::date = $1`: pg_stat_statements replaced the
    'UTC' literal by $2. A rewrite that keeps $2 is graded with $2 bound to 'UTC'."""
    scenario = _scenario("dev_006_daily_report_wrapped_date_column")
    res = grade_submission(
        runner,
        scenario,
        _sub(
            "non_sargable_predicate",
            "rewrite",
            "SELECT count(*) AS orders, sum(total_cents) AS revenue_cents FROM orders "
            "WHERE created_at >= ($1::date)::timestamp AT TIME ZONE $2 "
            "AND created_at < (($1::date + 1))::timestamp AT TIME ZONE $2",
        ),
    )
    assert res.details["normalized_constants"] == {"$2": "UTC"}
    assert all(c["results_identical"] for c in res.details["equivalence_checks"])
    assert res.status == "pass", res.reason

    beyond = grade_submission(
        runner,
        scenario,
        _sub("non_sargable_predicate", "rewrite",
             "SELECT count(*) AS orders, sum(total_cents) AS revenue_cents FROM orders "
             "WHERE created_at >= ($1::date)::timestamp AT TIME ZONE $3"),
    )
    assert beyond.status == "invalid_submission" and "$3" in beyond.reason


def test_profile_e_keeps_one_session_so_hypothetical_indexes_persist(runner: ScenarioRunner) -> None:
    """execute_sql calls alternated between two pooled backends: a hypopg index created by the
    agent was visible in every second call only. Profile E now uses one session."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.server import create_mcp_server

    with runner.manager.isolated_trial_db(template_db="bench_template", prefix="hypo") as clone:
        mcp = create_mcp_server(ServerConfig(dsn=clone.readonly_dsn, ablation_profile="E"))

        async def q(sql: str) -> dict[str, Any]:
            res = await mcp.call_tool("execute_sql", {"sql": sql})
            return json.loads(res.content[0].text)

        async def scenario() -> list[tuple[int, int]]:
            await q("SELECT * FROM hypopg_create_index('CREATE INDEX ON orders (user_id)')")
            out = []
            for _ in range(8):
                r = await q("SELECT pg_backend_pid() AS pid, (SELECT count(*) FROM hypopg_list_indexes) AS n")
                out.append((r["rows"][0]["pid"], r["rows"][0]["n"]))
            return out

        seen = asyncio.run(scenario())
    assert len({pid for pid, _ in seen}) == 1 and all(n == 1 for _, n in seen), seen


def test_simulate_indexes_rejects_a_name_that_is_already_taken(runner: ScenarioRunner) -> None:
    """dev_008 dry run: the model simulated `CREATE INDEX idx_orders_user_id ...` (hypopg ignores
    the name, cost -99.9%), submitted it, and the grader failed on the INVALID index of that name."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.server import DiagnosticService

    scenario = _scenario("dev_008_orders_user_index_left_invalid")
    sql = "SELECT count(*) FROM orders WHERE user_id = $1"
    with runner.prepared_clone(scenario, prefix="hyponame") as clone:
        svc = DiagnosticService(ServerConfig(dsn=clone.readonly_dsn, ablation_profile="A"))
        try:
            taken = svc.simulate_indexes(
                sql=sql, index_ddls=["CREATE INDEX idx_orders_user_id ON public.orders USING btree (user_id)"], params=[812]
            )
            assert taken["ok"] is False and taken["error"]["error_code"] == "INVALID_INDEX_DDL"
            assert "already exists" in taken["error"]["message"] and "INVALID" in taken["error"]["message"]
            assert "REINDEX INDEX" in taken["error"]["hint"]
            quiet = svc.simulate_indexes(
                sql=sql, index_ddls=["CREATE INDEX IF NOT EXISTS IDX_ORDERS_USER_ID ON orders (user_id)"], params=[812]
            )
            assert quiet["ok"] is False and "create nothing" in quiet["error"]["message"]
            for free in ("CREATE INDEX idx_orders_user_id_v2 ON orders (user_id)", "CREATE INDEX ON orders (user_id)"):
                res = svc.simulate_indexes(sql=sql, index_ddls=[free], params=[812])
                assert res.get("ok", True) is not False, res
        finally:
            svc.close()


@pytest.mark.parametrize(
    ("scenario_id", "ddl", "expect"),
    [
        ("dev_012_flagged_users_never_analyzed", "CREATE INDEX ON flagged_users (reason, user_id)",
         {"public.flagged_users": ["missing_pg_stats", "high_mod_since_analyze_ratio"]}),
        ("dev_003_orders_status_stale_stats", "CREATE INDEX ON orders (status)",
         {"public.orders": ["high_mod_since_analyze_ratio"]}),
        ("dev_001_orders_by_user_missing_index", "CREATE INDEX ON orders (user_id)", {"public.orders": []}),
    ],
)
def test_simulate_indexes_reports_its_estimate_basis_identically_in_a_and_b(
    runner: ScenarioRunner, scenario_id: str, ddl: str, expect: dict[str, list[str]]
) -> None:
    """Facts only (planner settings, statistics state of the query's tables), the same in every
    profile that has the tool: Profile B strips guidance from errors, never facts from results."""
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.server import DiagnosticService

    scenario = _scenario(scenario_id)
    outs = {}
    with runner.prepared_clone(scenario, prefix="basis") as clone:
        for profile in ("A", "B"):
            svc = DiagnosticService(ServerConfig(dsn=clone.readonly_dsn, ablation_profile=profile))
            try:
                outs[profile] = svc.simulate_indexes(
                    sql=scenario.target.sql, index_ddls=[ddl], params=list(scenario.grading.target_params)
                )
            finally:
                svc.close()
    assert outs["A"] == outs["B"]
    basis = outs["A"]["estimate_basis"]
    assert basis["planner_cost_estimate_only"] is True and "random_page_cost" in basis["planner_settings"]
    signals = {t["table"]: t["stale_stats_signals"] for t in basis["referenced_tables"]}
    for table, expected in expect.items():
        assert signals[table] == expected, signals


def test_simulate_indexes_estimate_basis_shows_a_database_level_cost_setting(runner: ScenarioRunner) -> None:
    from pg_diag_mcp.config import ServerConfig
    from pg_diag_mcp.server import DiagnosticService

    scenario = _scenario("dev_005_bad_random_page_cost")
    with runner.prepared_clone(scenario, prefix="basis") as clone:
        svc = DiagnosticService(ServerConfig(dsn=clone.readonly_dsn, ablation_profile="A"))
        try:
            out = svc.simulate_indexes(
                sql=scenario.target.sql,
                index_ddls=["CREATE INDEX ON order_items (order_id) INCLUDE (product_id, quantity)"],
                params=list(scenario.grading.target_params),
            )
        finally:
            svc.close()
    assert out["estimate_basis"]["planner_settings"]["random_page_cost"] == "40"


def test_table_less_vacuum_touches_user_tables_only(runner: ScenarioRunner) -> None:
    """A submitted bare `VACUUM` is run over the clone's user tables by name: the grader (a
    superuser) never vacuums the system catalogs, and the scenario's tables are still processed.
    Each fix statement also runs under the grader's statement_timeout."""
    from pg_diag_mcp.bench.grader import FIX_STATEMENT_TIMEOUT, _apply_maintenance_fix

    scenario = _scenario("dev_002_orders_failed_import_bloat")
    with runner.prepared_clone(scenario, prefix="vacuumall") as clone:
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn:
            before = dict(conn.execute(
                "SELECT relid::regclass::text, vacuum_count FROM pg_stat_all_tables "
                "WHERE relid IN ('pg_class'::regclass, 'pg_attribute'::regclass, 'orders'::regclass)"
            ).fetchall())
        out = _apply_maintenance_fix(clone, scenario, ["VACUUM"])
        assert out["executed"] == ["VACUUM"]
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn:
            conn.execute("SELECT pg_stat_force_next_flush()")
            after = dict(conn.execute(
                "SELECT relid::regclass::text, vacuum_count FROM pg_stat_all_tables "
                "WHERE relid IN ('pg_class'::regclass, 'pg_attribute'::regclass, 'orders'::regclass)"
            ).fetchall())
    assert after["orders"] > before["orders"]
    assert after["pg_class"] == before["pg_class"]
    assert after["pg_attribute"] == before["pg_attribute"]
    assert FIX_STATEMENT_TIMEOUT == "300s"
