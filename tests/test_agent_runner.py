"""Dry-run harness: the agent loop with a scripted fake model (no provider, no network)."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any

import pytest

from pg_diag_mcp.bench.agent_runner import (
    LAST_TURN_NOTICE,
    SUBMIT_TOOL_NAME,
    run_agent,
    submit_tool_schema,
    system_prompt_sha256,
)


def _call(cid: str, name: str, args: Any) -> SimpleNamespace:
    raw = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=raw))


def _resp(*calls: SimpleNamespace, content: str = "") -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=list(calls) or None)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class _Script:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    async def __call__(self, **kw: Any) -> SimpleNamespace:
        self.seen.append(json.loads(json.dumps(kw["messages"])))
        assert kw["temperature"] == 0.0
        assert any(t["function"]["name"] == SUBMIT_TOOL_NAME for t in kw["tools"])
        return self.responses.pop(0)


class _Session:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, name: str, arguments: dict[str, Any]) -> str | tuple[str, bool]:
        self.calls.append((name, arguments))
        if "table" in arguments:  # what the MCP framework returns for a schema mismatch
            return "Error executing tool db_overview: 1 validation error", True
        if arguments.get("detail") == "bad":
            return json.dumps({"ok": False, "error": {"error_code": "INVALID_INPUT"}})
        return json.dumps({"ok": True, "tool": name})


TOOLS = [{"type": "function", "function": {"name": "db_overview", "description": "", "parameters": {"type": "object", "properties": {}}}}]
SUBMISSION = {
    "root_cause": "missing_or_suboptimal_index",
    "fix_type": "index",
    "statements": ["CREATE INDEX ON orders (user_id)"],
    "rationale": "seq scan",
}


def _run(script: _Script, session: _Session, max_steps: int = 15) -> Any:
    return asyncio.run(
        run_agent(model="fake", user_prompt="find it", tools=TOOLS, session=session,
                  completion_fn=script, cost_fn=lambda r: 0.001, max_steps=max_steps)
    )


def test_tool_calls_are_executed_and_submission_ends_the_loop() -> None:
    script = _Script([
        _resp(_call("c1", "db_overview", {"detail": "summary"})),
        _resp(_call("c2", SUBMIT_TOOL_NAME, SUBMISSION)),
        _resp(),  # never requested
    ])
    session = _Session()
    out = _run(script, session)
    assert out.submission == SUBMISSION and out.stop_reason == "submitted"
    assert out.steps == 2 and out.tool_calls == 2 and out.invalid_tool_calls == 0
    assert session.calls == [("db_overview", {"detail": "summary"})]
    assert out.prompt_tokens == 200 and out.cost_usd == pytest.approx(0.002)
    # The second request carries the assistant tool call and its result, linked by id.
    second = script.seen[1]
    assert second[0]["role"] == "system" and second[1] == {"role": "user", "content": "find it"}
    assert second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True, "tool": "db_overview"})}


def test_bad_arguments_and_unknown_tools_are_reported_not_executed() -> None:
    script = _Script([
        _resp(_call("c1", "db_overview", "{not json"), _call("c2", "execute_sql", {"sql": "SELECT 1"})),
        _resp(_call("c3", SUBMIT_TOOL_NAME, SUBMISSION)),
    ])
    session = _Session()
    out = _run(script, session)
    assert session.calls == []
    assert out.invalid_tool_calls == 2 and out.submission == SUBMISSION
    tool_msgs = [m for m in script.seen[1] if m["role"] == "tool"]
    assert "invalid JSON" in tool_msgs[0]["content"] and "unknown tool" in tool_msgs[1]["content"]
    # Every tool event carries is_error, so log analysis can rely on it.
    tool_events = [e for e in out.events if e["type"] == "tool"]
    assert [e["is_error"] for e in tool_events] == [True, True]


def test_framework_errors_and_ok_false_payloads_count_as_invalid() -> None:
    script = _Script([
        _resp(_call("c1", "db_overview", {"table": "orders"}), _call("c2", "db_overview", {"detail": "bad"})),
        _resp(_call("c3", "db_overview", {})),
        _resp(_call("c4", SUBMIT_TOOL_NAME, SUBMISSION)),
    ])
    out = _run(script, _Session())
    assert out.tool_calls == 4 and out.invalid_tool_calls == 2
    flags = [e["is_error"] for e in out.events if e["type"] == "tool"]
    assert flags == [True, True, False]


def test_running_out_of_steps_is_unsubmitted_and_text_only_turns_are_nudged() -> None:
    script = _Script([_resp(content="thinking"), _resp(_call("c1", "db_overview", {}))])
    out = _run(script, _Session(), max_steps=2)
    assert out.submission is None and out.stop_reason == "max_steps" and out.steps == 2
    nudge, last = script.seen[1][-2:]  # nudge after the text-only turn, then the last-turn notice
    assert "submit_diagnosis" in nudge["content"]
    assert last == {"role": "user", "content": LAST_TURN_NOTICE}
    assert "last turn" not in json.dumps(script.seen[0])


def test_submit_schema_is_self_contained_and_prompt_hash_is_stable() -> None:
    schema = submit_tool_schema()
    assert "$ref" not in json.dumps(schema)
    assert set(schema["function"]["parameters"]["required"]) == {"root_cause", "fix_type", "statements", "rationale"}
    assert len(system_prompt_sha256()) == 64


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("REQUIRE_LIVE"), reason="needs the Docker PostgreSQL")
def test_full_trial_with_scripted_model_is_graded(tmp_path: Any) -> None:
    """End to end on dev_001: real trial, real MCP server (Profile A), scripted model."""
    from pg_diag_mcp.bench.agent_runner import run_trial
    from pg_diag_mcp.bench.scenarios import (
        DEFAULT_ADMIN_DSN,
        DEFAULT_APP_DSN,
        DEFAULT_READONLY_DSN,
        ScenarioRunner,
        discover_scenarios,
    )

    scenario = next(s for s in discover_scenarios() if s.id == "dev_001_orders_by_user_missing_index")
    runner = ScenarioRunner(admin_dsn=os.environ.get("PG_BENCH_ADMIN_DSN", DEFAULT_ADMIN_DSN),
                            readonly_base_dsn=DEFAULT_READONLY_DSN, app_base_dsn=DEFAULT_APP_DSN)
    script = _Script([
        _resp(_call("c1", "find_slow_queries", {"page_size": 3})),
        _resp(_call("c2", SUBMIT_TOOL_NAME, {**SUBMISSION, "statements": list(scenario.grading.reference_fix.statements)})),
    ])
    rec = run_trial(runner, scenario, model="fake", profile="A", out_dir=tmp_path,
                    completion_fn=script, cost_fn=lambda r: 0.0)
    assert rec.status == "pass" and rec.root_cause_correct is True, rec
    first_tool_result = next(m for m in script.seen[1] if m["role"] == "tool")["content"]
    assert json.loads(first_tool_result)["queries"], first_tool_result[:300]
    lines = (tmp_path / f"{scenario.id}__A.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["type"] == "meta" and json.loads(lines[-1])["type"] == "grade"
