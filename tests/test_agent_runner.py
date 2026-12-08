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
    assert rec.fix_type == "index" and (rec.added_index_bytes or 0) > 0, rec
    first_tool_result = next(m for m in script.seen[1] if m["role"] == "tool")["content"]
    assert json.loads(first_tool_result)["queries"], first_tool_result[:300]
    lines = (tmp_path / f"{scenario.id}__A.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["type"] == "meta" and json.loads(lines[-1])["type"] == "grade"


class _ReasoningScript:
    """A thinking-mode fake: every response carries reasoning_content; records request kwargs."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.kwargs: list[dict[str, Any]] = []

    async def __call__(self, **kw: Any) -> SimpleNamespace:
        self.kwargs.append(json.loads(json.dumps(kw)))
        return self.responses.pop(0)


def _think(reasoning: str, *calls: SimpleNamespace, hit: int = 60, miss: int = 40) -> SimpleNamespace:
    msg = SimpleNamespace(content="", tool_calls=list(calls) or None, reasoning_content=reasoning)
    usage = SimpleNamespace(prompt_tokens=hit + miss, completion_tokens=30,
                            prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=miss,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=20))
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                           usage=usage, model="deepseek-reasoner", system_fingerprint="fp_x")


def test_reasoning_content_is_passed_back_verbatim_and_params_come_from_the_model() -> None:
    from pg_diag_mcp.bench.model_registry import load_registry

    spec = load_registry()["deepseek-reasoner"]
    script = _ReasoningScript([
        _think("R1: look at the overview", _call("c1", "db_overview", {})),
        _think("R2: nothing yet"),  # text-only turn: nudged, reasoning still kept
        _think("R3: submit", _call("c2", SUBMIT_TOOL_NAME, SUBMISSION)),
    ])
    out = asyncio.run(run_agent(
        model=spec.litellm_model, user_prompt="find it", tools=TOOLS, session=_Session(),
        completion_fn=script, request_params=spec.request_params, price=spec.price,
        reasoning_passback=True,
    ))
    assert out.submission == SUBMISSION and out.reasoning_steps == 3
    assert out.reasoning_missing_steps == 0 and out.response_models == ["deepseek-reasoner"]
    for kw in script.kwargs:
        assert "temperature" not in kw  # thinking mode ignores it, so it is never sent
    assistants = [m for m in script.kwargs[2]["messages"] if m["role"] == "assistant"]
    assert [m["reasoning_content"] for m in assistants] == ["R1: look at the overview", "R2: nothing yet"]
    assert out.usage.cache_hit_tokens == 180 and out.usage.cache_miss_tokens == 120
    assert out.usage.reasoning_tokens == 60
    p = spec.price
    assert out.cost_usd == pytest.approx(3 * (60 * p.input_cache_hit + 40 * p.input_cache_miss + 30 * p.output) / 1e6)
    ev = next(e for e in out.events if e["type"] == "model")
    assert ev["usage"]["cache_miss"] == 40 and ev["reasoning_content"].startswith("R1")
    assert ev["tariff_period"] in {"peak", "off_peak"} and ev["system_fingerprint"] == "fp_x"


def test_lost_reasoning_is_refused_before_the_request() -> None:
    from pg_diag_mcp.bench.agent_runner import ReasoningPassbackError

    class _Mangling(_ReasoningScript):
        async def __call__(self, **kw: Any) -> SimpleNamespace:
            resp = await super().__call__(**kw)
            for m in kw["messages"]:  # simulate a client that strips the field in place
                m.pop("reasoning_content", None)
            return resp

    script = _Mangling([_think("R1", _call("c1", "db_overview", {})), _think("R2")])
    with pytest.raises(ReasoningPassbackError):
        asyncio.run(run_agent(model="m", user_prompt="x", tools=TOOLS, session=_Session(),
                              completion_fn=script, request_params={}, reasoning_passback=True))


def test_missing_reasoning_is_counted_for_passback_models() -> None:
    script = _ReasoningScript([_resp(_call("c1", SUBMIT_TOOL_NAME, SUBMISSION))])
    out = asyncio.run(run_agent(model="m", user_prompt="x", tools=TOOLS, session=_Session(),
                                completion_fn=script, request_params={}, reasoning_passback=True))
    assert out.reasoning_missing_steps == 1


def test_cost_limit_stops_before_the_request_that_would_cross_it() -> None:
    from pg_diag_mcp.bench.model_registry import Price

    price = Price("p", input_cache_hit=0.0, input_cache_miss=1000.0, output=0.0)  # 0.1 USD / step
    script = _ReasoningScript([_think(f"R{i}", _call(f"c{i}", "db_overview", {}), hit=0, miss=100)
                               for i in range(10)])
    out = asyncio.run(run_agent(model="m", user_prompt="x", tools=TOOLS, session=_Session(),
                                completion_fn=script, request_params={}, price=price,
                                cost_limit_usd=0.35))
    assert out.stop_reason == "cost_limit" and out.steps == 3
    assert out.cost_usd == pytest.approx(0.3) and out.cost_usd <= 0.35


def test_trial_record_has_added_index_bytes_field() -> None:
    from dataclasses import fields

    from pg_diag_mcp.bench.agent_runner import TrialRecord

    f = {x.name: x for x in fields(TrialRecord)}
    assert "added_index_bytes" in f and f["added_index_bytes"].default is None


def test_describe_exception_unwraps_groups_and_keeps_the_http_status() -> None:
    from pg_diag_mcp.bench.agent_runner import describe_exception

    class ProviderError(Exception):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    inner = ProviderError("DeepseekException - Insufficient Balance", 402)
    group = ExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("nested", [inner])])
    text = describe_exception(group)
    assert text.startswith("ProviderError (HTTP 402): DeepseekException - Insufficient Balance")
    assert text.endswith("[in ExceptionGroup]")
    assert "TaskGroup" not in text

    # the status of the exception a wrapper was raised from is found too
    try:
        try:
            raise ProviderError("overloaded", 503)
        except ProviderError as exc:
            raise RuntimeError("completion failed") from exc
    except RuntimeError as wrapped:
        assert describe_exception(wrapped) == "RuntimeError (HTTP 503): completion failed"

    # several leaves, plain exceptions, secrets masked, long text capped
    two = ExceptionGroup("g", [ValueError("a"), TimeoutError("b")])
    assert describe_exception(two) == "ValueError: a | TimeoutError: b [in ExceptionGroup]"
    leaked = describe_exception(ValueError("key sk-abcdefghijklmnop rejected, Bearer abcdefghijkl"))
    assert "abcdefghijklmnop" not in leaked and "sk-***" in leaked and "Bearer ***" in leaked
    assert len(describe_exception(ValueError("x" * 5000))) == 600


def test_describe_exception_reads_litellm_errors() -> None:
    litellm = pytest.importorskip("litellm")
    exc = litellm.exceptions.RateLimitError(message="slow down", llm_provider="deepseek",
                                            model="deepseek/deepseek-flash")
    assert describe_exception_of(exc).startswith("RateLimitError (HTTP 429): ")


def describe_exception_of(exc: BaseException) -> str:
    from pg_diag_mcp.bench.agent_runner import describe_exception

    return describe_exception(ExceptionGroup("unhandled errors in a TaskGroup", [exc]))
