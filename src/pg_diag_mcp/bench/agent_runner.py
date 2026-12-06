"""Dev-set dry-run harness: one model, one ablation profile, one scenario per trial.

Lifecycle of a trial (DESIGN.md 2.3):
1. `ScenarioRunner.trial` builds the fault state, replays the workload and checks the target ranks #1.
2. A fresh stdio MCP server process for the profile (A–E) is started on the clone.
3. The model gets the server's tools plus the harness-injected `submit_diagnosis` and works for
   at most `max_steps` model turns (temperature 0; default 25, the last one preceded by a
   fixed "last turn, submit now" notice). A run that never calls `submit_diagnosis` is
   `unsubmitted` (scored as a failure).
4. The submission is graded with `grade_submission` on its own fresh clone.

Everything is written to one JSONL file per trial (messages, tool calls and outputs, token usage,
USD cost, grade). The model call goes through LiteLLM (`litellm.acompletion`), so the model is a
LiteLLM model string such as `deepseek/deepseek-chat`; tests inject a fake `completion_fn`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pg_diag_mcp.bench.grader import grade_submission
from pg_diag_mcp.bench.scenarios import Scenario, ScenarioRunner
from pg_diag_mcp.models import MAX_RECOMMENDED_INDEXES, RootCauseCategory

SUBMIT_TOOL_NAME = "submit_diagnosis"
DEFAULT_MAX_STEPS = 25
LAST_TURN_NOTICE = (
    "This is your last turn. Call submit_diagnosis now with your best diagnosis and fix; "
    "a session that ends without it counts as a failure."
)
# Tool outputs are passed to the model verbatim; this only guards the harness against a
# runaway payload (Profile E already truncates at 50,000 characters, A-D have budgets).
MAX_TOOL_OUTPUT_CHARS = 60_000

SYSTEM_PROMPT = """You are a PostgreSQL performance engineer working on a production database \
through the diagnostic tools you have been given. The tools are read-only: you cannot change \
the database yourself.

Your job: find the query that costs the database the most, determine its root cause from \
evidence (plans, buffers, statistics, table and index state, settings), verify a fix as far as \
the tools allow, and then call submit_diagnosis exactly once with your final answer. \
submit_diagnosis ends the session; you have a limited number of turns, and a session that ends \
without submit_diagnosis counts as a failure.

submit_diagnosis fields:
- root_cause: one of missing_or_suboptimal_index, non_sargable_predicate, \
stale_or_missing_statistics, table_or_index_bloat, suboptimal_join_or_subquery, \
sort_or_memory_spill, configuration_bottleneck, other.
- fix_type and statements:
  - index: 1 to 3 CREATE [UNIQUE] INDEX statements and nothing else; a name that an existing \
relation already uses makes the statement fail.
  - rewrite: exactly one SELECT that returns the same rows as the original for every \
parameter value; keep the original's $1, $2, ... placeholders.
  - maintenance: VACUUM / ANALYZE / REINDEX {INDEX|TABLE} / CLUSTER statements on user tables.
  - config: SET / RESET / ALTER {SYSTEM|DATABASE|ROLE} ... SET|RESET statements, one per entry.
- rationale: the evidence that supports the diagnosis and the fix.

Your statements are executed as written, in order, on a copy of the database in its current \
state (existing indexes included), and the fix is judged by how much it reduces the work the \
slow query does. Planner hints that only switch plan types off are not accepted as fixes."""


def system_prompt_sha256() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def submit_tool_schema() -> dict[str, Any]:
    """OpenAI-style function schema for the harness-injected submit_diagnosis (no $ref:
    some providers reject JSON-schema references)."""
    return {
        "type": "function",
        "function": {
            "name": SUBMIT_TOOL_NAME,
            "description": (
                "Submit the final diagnosis and fix. Call exactly once, at the end; it ends the "
                "session."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "root_cause": {
                        "type": "string",
                        "enum": [c.value for c in RootCauseCategory],
                        "description": "Coarse root-cause category.",
                    },
                    "fix_type": {
                        "type": "string",
                        "enum": ["index", "rewrite", "maintenance", "config"],
                    },
                    "statements": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": (
                            f"Executed as written, in order, on a copy of the database in its current "
                            f"state. index: 1-{MAX_RECOMMENDED_INDEXES} CREATE [UNIQUE] INDEX statements "
                            "only (a name an existing relation uses fails); rewrite: exactly one SELECT using the original $n placeholders; "
                            "maintenance: VACUUM / ANALYZE / REINDEX {INDEX|TABLE} / CLUSTER on user "
                            "tables; config: one SET / RESET / ALTER {SYSTEM|DATABASE|ROLE} ... "
                            "SET|RESET statement per entry; enable_* settings may only be switched "
                            "on or reset, never off."
                        ),
                    },
                    "rationale": {"type": "string", "minLength": 1},
                },
                "required": ["root_cause", "fix_type", "statements", "rationale"],
            },
        },
    }


def mcp_tool_to_openai(tool: Any) -> dict[str, Any]:
    schema = dict(getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema,
        },
    }


class ToolSession(Protocol):
    async def call(self, name: str, arguments: dict[str, Any]) -> str | tuple[str, bool]:
        """Tool output text, or (text, is_error) when the transport reports failures out of
        band (MCP `isError`: e.g. argument validation errors are plain text, not JSON)."""
        ...


CompletionFn = Callable[..., Awaitable[Any]]


@dataclass
class AgentOutcome:
    submission: dict[str, Any] | None
    steps: int
    tool_calls: int
    invalid_tool_calls: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


def _message_to_dict(msg: Any) -> dict[str, Any]:
    """LiteLLM Message -> plain dict suitable to send back to the provider."""
    out: dict[str, Any] = {"role": "assistant", "content": getattr(msg, "content", None) or ""}
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning:
        out["reasoning_content"] = reasoning
    calls = getattr(msg, "tool_calls", None) or []
    if calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"},
            }
            for c in calls
        ]
    return out


def _usage(resp: Any) -> tuple[int, int, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return 0, 0, 0
    prompt = int(getattr(u, "prompt_tokens", 0) or 0)
    completion = int(getattr(u, "completion_tokens", 0) or 0)
    details = getattr(u, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    cached = cached or int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
    return prompt, completion, cached


async def run_agent(
    *,
    model: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    session: ToolSession,
    completion_fn: CompletionFn,
    cost_fn: Callable[[Any], float] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    temperature: float = 0.0,
) -> AgentOutcome:
    """Model loop. One step = one model response (which may contain several tool calls)."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    all_tools = tools + [submit_tool_schema()]
    out = AgentOutcome(submission=None, steps=0, tool_calls=0, invalid_tool_calls=0)
    server_tools = {t["function"]["name"] for t in tools}

    while out.steps < max_steps:
        out.steps += 1
        if out.steps == max_steps and max_steps > 1:
            # Same notice for every model and profile: unsubmitted runs should reflect a lack of
            # a diagnosis, not a lost count of turns.
            messages.append({"role": "user", "content": LAST_TURN_NOTICE})
            out.events.append({"type": "harness", "content": LAST_TURN_NOTICE})
        t0 = time.monotonic()
        resp = await completion_fn(
            model=model, messages=messages, tools=all_tools, temperature=temperature
        )
        p, c, cached = _usage(resp)
        out.prompt_tokens += p
        out.completion_tokens += c
        out.cached_tokens += cached
        if cost_fn is not None:
            try:
                out.cost_usd += float(cost_fn(resp) or 0.0)
            except Exception:  # unknown pricing must not abort a run
                pass
        msg = resp.choices[0].message
        assistant = _message_to_dict(msg)
        messages.append(assistant)
        out.events.append(
            {"type": "model", "step": out.steps, "latency_s": round(time.monotonic() - t0, 2),
             "usage": {"prompt": p, "completion": c, "cached": cached},
             "content": assistant.get("content"), "tool_calls": assistant.get("tool_calls", [])}
        )
        calls = assistant.get("tool_calls") or []
        if not calls:
            messages.append(
                {"role": "user", "content": "Continue with the tools. When you are done, call "
                 "submit_diagnosis; ending without it counts as a failure."}
            )
            continue

        for call in calls:
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"] or "{}"
            out.tool_calls += 1
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                out.invalid_tool_calls += 1
                result = json.dumps({"ok": False, "error": f"invalid JSON arguments: {exc}"})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                out.events.append(
                    {"type": "tool", "name": name, "args": raw_args, "output": result, "is_error": True}
                )
                continue
            if name == SUBMIT_TOOL_NAME:
                out.submission = args
                out.stop_reason = "submitted"
                out.events.append({"type": "submit", "args": args})
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": "Submission received."}
                )
                out.messages = messages
                return out
            is_error = False
            if name not in server_tools:
                out.invalid_tool_calls += 1
                is_error = True
                result = json.dumps({"ok": False, "error": f"unknown tool {name!r}"})
            else:
                called = await session.call(name, args)
                result, is_error = called if isinstance(called, tuple) else (called, False)
                is_error = is_error or _is_error_payload(result)
                if is_error:
                    out.invalid_tool_calls += 1
            if len(result) > MAX_TOOL_OUTPUT_CHARS:
                result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n...[harness truncated]"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            out.events.append(
                {"type": "tool", "name": name, "args": args, "output": result, "is_error": is_error}
            )

    out.stop_reason = "max_steps"
    out.messages = messages
    return out


def _is_error_payload(text: str) -> bool:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and payload.get("ok") is False


class _McpToolSession:
    def __init__(self, session: Any) -> None:
        self._session = session

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        try:
            res = await self._session.call_tool(name, arguments)
        except Exception as exc:  # transport errors are shown to the model
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), True
        text = "".join(getattr(c, "text", "") for c in res.content)
        return text, bool(getattr(res, "is_error", False))


async def _run_with_mcp(
    command: list[str], *, model: str, user_prompt: str, completion_fn: CompletionFn,
    cost_fn: Callable[[Any], float] | None, max_steps: int,
) -> tuple[list[str], AgentOutcome]:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(command=command[0], args=command[1:])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tools = [mcp_tool_to_openai(t) for t in listed.tools]
            outcome = await run_agent(
                model=model, user_prompt=user_prompt, tools=tools,
                session=_McpToolSession(session), completion_fn=completion_fn,
                cost_fn=cost_fn, max_steps=max_steps,
            )
    return [t["function"]["name"] for t in tools], outcome


@dataclass
class TrialRecord:
    model: str
    profile: str
    scenario_id: str
    root_cause_expected: str
    status: str  # grade status, or "unsubmitted" / "harness_error"
    root_cause_submitted: str | None
    root_cause_correct: bool | None
    fix_type: str | None
    reduction_pct: float | None
    steps: int
    tool_calls: int
    invalid_tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float
    wall_s: float
    reason: str = ""


def run_trial(
    runner: ScenarioRunner,
    scenario: Scenario,
    *,
    model: str,
    profile: str,
    out_dir: Path,
    max_steps: int = DEFAULT_MAX_STEPS,
    completion_fn: CompletionFn | None = None,
    cost_fn: Callable[[Any], float] | None = None,
) -> TrialRecord:
    if completion_fn is None:
        import litellm

        async def completion_fn(**kw: Any) -> Any:  # noqa: F811
            return await litellm.acompletion(num_retries=3, **kw)

        def cost_fn(resp: Any) -> float:  # noqa: F811
            return float(litellm.completion_cost(completion_response=resp) or 0.0)

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{scenario.id}__{profile}.jsonl"
    tool_names: list[str] = []
    outcome: AgentOutcome | None = None
    error = ""
    with runner.trial(scenario, prefix="dry") as env:
        try:
            tool_names, outcome = asyncio.run(
                _run_with_mcp(
                    env.mcp_server_command(profile), model=model,
                    user_prompt=scenario.user_prompt,
                    completion_fn=completion_fn, cost_fn=cost_fn, max_steps=max_steps,
                )
            )
        except Exception as exc:  # recorded, the batch goes on
            error = f"{type(exc).__name__}: {exc}"

    grade: dict[str, Any] | None = None
    if outcome is not None and outcome.submission is not None:
        res = grade_submission(runner, scenario, outcome.submission)
        grade = res.to_dict()
        status, reason = res.status, res.reason
    elif outcome is not None:
        status, reason = "unsubmitted", outcome.stop_reason
    else:
        status, reason = "harness_error", error

    sub = (outcome.submission if outcome else None) or {}
    submitted_rc = sub.get("root_cause") if isinstance(sub, dict) else None
    record = TrialRecord(
        model=model, profile=profile, scenario_id=scenario.id,
        root_cause_expected=scenario.root_cause.value, status=status,
        root_cause_submitted=submitted_rc,
        root_cause_correct=(submitted_rc == scenario.root_cause.value) if submitted_rc else None,
        fix_type=sub.get("fix_type") if isinstance(sub, dict) else None,
        reduction_pct=(grade or {}).get("reduction_pct"),
        steps=outcome.steps if outcome else 0,
        tool_calls=outcome.tool_calls if outcome else 0,
        invalid_tool_calls=outcome.invalid_tool_calls if outcome else 0,
        prompt_tokens=outcome.prompt_tokens if outcome else 0,
        completion_tokens=outcome.completion_tokens if outcome else 0,
        cached_tokens=outcome.cached_tokens if outcome else 0,
        cost_usd=round(outcome.cost_usd, 6) if outcome else 0.0,
        wall_s=round(time.monotonic() - t0, 1),
        reason=reason[:500],
    )
    with log_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "meta", "model": model, "profile": profile,
                            "scenario": scenario.id, "tools": tool_names,
                            "system_prompt_sha256": system_prompt_sha256(),
                            "max_steps": max_steps, "temperature": 0.0}) + "\n")
        for ev in (outcome.events if outcome else []):
            f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        f.write(json.dumps({"type": "grade", "grade": grade, "record": asdict(record)},
                           ensure_ascii=False, default=str) + "\n")
    return record
