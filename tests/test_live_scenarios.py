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


@pytest.mark.parametrize("scenario", DEV_SCENARIOS, ids=lambda s: s.id)
def test_scenario_self_validation(runner: ScenarioRunner, scenario: Any) -> None:
    """Target ranks #1 after replay, reference fix passes, every negative fix fails."""
    report = validate_scenario(runner, scenario)
    assert report["reference"]["status"] == "pass", report["reference"]
    for neg in report["negatives"]:
        assert neg["status"] == "fail", neg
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
    assert first.post_fix_buffers == second.post_fix_buffers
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
        assert second["queries"][0]["query_id"] == env.target_query_id
        # Control: without the filter the agent's own executions do appear.
        unfiltered_ids = [q["query_id"] for q in unfiltered["queries"]]
        assert set(unfiltered_ids) - app_ids, "control run should expose mcp_readonly's statements"
