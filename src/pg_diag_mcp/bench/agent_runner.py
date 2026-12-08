"""Benchmark harness: one model, one ablation profile, one scenario per trial.

Lifecycle of a trial (DESIGN.md 2.3):
1. `ScenarioRunner.trial` builds the fault state, replays the workload and checks the target ranks #1.
2. A fresh stdio MCP server process for the profile (A–E) is started on the clone.
3. The model gets the server's tools plus the harness-injected `submit_diagnosis` and works for
   at most `max_steps` model turns (request parameters per model from the model registry,
   e.g. temperature 0 where the model honours it; default 25 turns, the last one preceded by a
   fixed "last turn, submit now" notice). A run that never calls `submit_diagnosis` is
   `unsubmitted` (scored as a failure).
4. The submission is graded with `grade_submission` on its own fresh clone.

Everything is written to one JSONL file per trial (messages, tool calls and outputs, token usage,
USD cost, grade). The model call goes through LiteLLM (`litellm.acompletion`), so the model is a
LiteLLM model string such as `deepseek/deepseek-chat`; tests inject a fake `completion_fn`.
Costs come from the provider's token counts and the locked prices in `model_registry.toml`
(cache hits / misses / output priced separately), not from LiteLLM's price table.

Frozen at `m1-freeze` (DESIGN.md 4.1) and pinned by `tests/test_frozen_contract.py`:
SYSTEM_PROMPT, submit_tool_schema(), LAST_TURN_NOTICE and NUDGE_TEXT.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pg_diag_mcp.bench.grader import grade_submission
from pg_diag_mcp.bench.model_registry import ModelSpec, Price, TokenUsage, usage_from_response
from pg_diag_mcp.bench.scenarios import Scenario, ScenarioRunner
from pg_diag_mcp.models import MAX_RECOMMENDED_INDEXES, RootCauseCategory

SUBMIT_TOOL_NAME = "submit_diagnosis"
DEFAULT_MAX_STEPS = 25
LAST_TURN_NOTICE = (
    "This is your last turn. Call submit_diagnosis now with your best diagnosis and fix; "
    "a session that ends without it counts as a failure."
)
NUDGE_TEXT = (
    "Continue with the tools. When you are done, call "
    "submit_diagnosis; ending without it counts as a failure."
)
DEFAULT_REQUEST_PARAMS: Mapping[str, Any] = {"temperature": 0.0}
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
    cost_usd: float = 0.0  # standard price (the reported figure)
    stop_reason: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd_actual: float = 0.0  # what a time-of-day tariff would have charged
    response_models: list[str] = field(default_factory=list)
    reasoning_steps: int = 0  # responses that carried reasoning_content
    reasoning_missing_steps: int = 0  # passback models only: responses without it


def _reasoning_of(msg: Any) -> str | None:
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning is None:
        psf = getattr(msg, "provider_specific_fields", None) or {}
        reasoning = psf.get("reasoning_content") if isinstance(psf, Mapping) else None
    return reasoning if isinstance(reasoning, str) else None


def _message_to_dict(msg: Any) -> dict[str, Any]:
    """LiteLLM Message -> plain dict suitable to send back to the provider.

    Reasoning is kept verbatim: DeepSeek's thinking mode requires `reasoning_content` on every
    assistant turn of a tool loop, Anthropic-style providers require their thinking blocks."""
    out: dict[str, Any] = {"role": "assistant", "content": getattr(msg, "content", None) or ""}
    reasoning = _reasoning_of(msg)
    if reasoning:
        out["reasoning_content"] = reasoning
    blocks = getattr(msg, "thinking_blocks", None)
    if blocks:
        out["thinking_blocks"] = [b if isinstance(b, dict) else dict(b) for b in blocks]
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


class ReasoningPassbackError(RuntimeError):
    """An assistant turn of a reasoning-passback model was about to be sent without its reasoning."""


def _check_passback(messages: list[dict[str, Any]], kept: dict[int, str]) -> None:
    for idx, reasoning in kept.items():
        if messages[idx].get("reasoning_content") != reasoning:
            raise ReasoningPassbackError(
                f"assistant message {idx} lost its reasoning_content before the next request"
            )


async def run_agent(
    *,
    model: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    session: ToolSession,
    completion_fn: CompletionFn,
    cost_fn: Callable[[Any], float] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    request_params: Mapping[str, Any] | None = None,
    price: Price | None = None,
    reasoning_passback: bool = False,
    cost_limit_usd: float | None = None,
) -> AgentOutcome:
    """Model loop. One step = one model response (which may contain several tool calls).

    `request_params` go to the provider verbatim (default: temperature 0). With `price`, cost is
    computed from the response's token counts; otherwise `cost_fn` (if any) is used. A run whose
    standard-price cost reaches `cost_limit_usd` stops with stop_reason `cost_limit`."""
    params = dict(DEFAULT_REQUEST_PARAMS if request_params is None else request_params)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    all_tools = tools + [submit_tool_schema()]
    out = AgentOutcome(submission=None, steps=0, tool_calls=0, invalid_tool_calls=0)
    server_tools = {t["function"]["name"] for t in tools}
    kept_reasoning: dict[int, str] = {}
    last_step_cost = 0.0

    while out.steps < max_steps:
        # Stop before a request that would probably cross the limit: the next step costs at
        # least about as much as the last one (the prompt only grows).
        if cost_limit_usd is not None and out.cost_usd + last_step_cost >= cost_limit_usd:
            out.stop_reason = "cost_limit"
            out.messages = messages
            return out
        out.steps += 1
        if out.steps == max_steps and max_steps > 1:
            # Same notice for every model and profile: unsubmitted runs should reflect a lack of
            # a diagnosis, not a lost count of turns.
            messages.append({"role": "user", "content": LAST_TURN_NOTICE})
            out.events.append({"type": "harness", "content": LAST_TURN_NOTICE})
        if reasoning_passback:
            _check_passback(messages, kept_reasoning)
        t0 = time.monotonic()
        started = dt.datetime.now(dt.UTC)
        resp = await completion_fn(model=model, messages=messages, tools=all_tools, **params)
        usage = usage_from_response(resp)
        out.usage = out.usage + usage
        out.prompt_tokens += usage.prompt_tokens
        out.completion_tokens += usage.completion_tokens
        out.cached_tokens += usage.cache_hit_tokens
        period = price.tariff_period(started) if price is not None else "unknown"
        step_cost: float | None = None
        if price is not None:
            step_cost = price.cost(usage)
            last_step_cost = step_cost
            out.cost_usd += step_cost
            out.cost_usd_actual += price.actual_cost(usage, period)
        elif cost_fn is not None:
            try:
                step_cost = float(cost_fn(resp) or 0.0)
                last_step_cost = step_cost
                out.cost_usd += step_cost
                out.cost_usd_actual += step_cost
            except Exception:  # unknown pricing must not abort a run
                pass
        resp_model = str(getattr(resp, "model", "") or "")
        if resp_model and resp_model not in out.response_models:
            out.response_models.append(resp_model)
        choice = resp.choices[0]
        msg = choice.message
        assistant = _message_to_dict(msg)
        messages.append(assistant)
        reasoning = assistant.get("reasoning_content")
        if reasoning:
            out.reasoning_steps += 1
            if reasoning_passback:
                kept_reasoning[len(messages) - 1] = reasoning
        elif reasoning_passback:
            out.reasoning_missing_steps += 1
        out.events.append(
            {"type": "model", "step": out.steps, "latency_s": round(time.monotonic() - t0, 2),
             "started_utc": started.isoformat(timespec="seconds"), "tariff_period": period,
             "response_model": resp_model,
             "system_fingerprint": getattr(resp, "system_fingerprint", None),
             "finish_reason": getattr(choice, "finish_reason", None),
             "usage": {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens,
                       "cached": usage.cache_hit_tokens, "cache_hit": usage.cache_hit_tokens,
                       "cache_miss": usage.cache_miss_tokens, "reasoning": usage.reasoning_tokens},
             "cost_usd": step_cost,
             "content": assistant.get("content"), "reasoning_content": reasoning,
             "tool_calls": assistant.get("tool_calls", [])}
        )
        calls = assistant.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": NUDGE_TEXT})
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
    cost_fn: Callable[[Any], float] | None, max_steps: int, **agent_kw: Any,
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
                cost_fn=cost_fn, max_steps=max_steps, **agent_kw,
            )
    return [t["function"]["name"] for t in tools], outcome


_SECRET_RE = re.compile(r"(sk-|Bearer\s+)[A-Za-z0-9_\-]{8,}")
_REASON_MAX = 600


def _leaf_exceptions(exc: BaseException) -> list[BaseException]:
    """The leaves of a (possibly nested) exception group; `exc` itself otherwise."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in _leaf_exceptions(sub)]
    return [exc]


def _status_code(exc: BaseException) -> int | None:
    """HTTP status of a provider error: LiteLLM / OpenAI-style `status_code`, or an httpx
    `response`, also on the exception it was raised from."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        code = getattr(cur, "status_code", None)
        if code is None:
            code = getattr(getattr(cur, "response", None), "status_code", None)
        if isinstance(code, int):
            return code
        cur = cur.__cause__ or cur.__context__
    return None


def describe_exception(exc: BaseException) -> str:
    """One-line reason for a `harness_error`: the innermost exception(s) of an exception group
    (anyio / MCP task groups wrap the provider error), with the HTTP status when there is one,
    e.g. `RateLimitError (HTTP 429): ... [in ExceptionGroup]`. Secrets are masked."""
    parts = []
    for leaf in _leaf_exceptions(exc):
        code = _status_code(leaf)
        parts.append(f"{type(leaf).__name__}{f' (HTTP {code})' if code is not None else ''}: {leaf}")
    text = " | ".join(parts)
    if isinstance(exc, BaseExceptionGroup):
        text += f" [in {type(exc).__name__}]"
    text = _SECRET_RE.sub(lambda m: m.group(1) + "***", " ".join(text.split()))
    return text if len(text) <= _REASON_MAX else text[:_REASON_MAX - 1] + "…"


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
    model_name: str = ""  # registry name (model is the LiteLLM string)
    rep: int = 0
    trial_id: str = ""
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd_actual: float = 0.0
    response_models: list[str] = field(default_factory=list)
    reasoning_missing_steps: int = 0
    model_responses: int = 0
    added_index_bytes: int | None = None  # index fixes that were executed by the grader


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
    spec: ModelSpec | None = None,
    rep: int = 0,
    trial_id: str = "",
    log_name: str | None = None,
    clone_prefix: str = "dry",
    cost_limit_usd: float | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> TrialRecord:
    """One trial. With `spec` (a registry entry) its LiteLLM model, request parameters, price
    and reasoning passback are used and `model` is ignored."""
    if spec is not None:
        model = spec.litellm_model
    if completion_fn is None:
        import litellm

        async def completion_fn(**kw: Any) -> Any:  # noqa: F811
            return await litellm.acompletion(num_retries=3, **kw)

        if spec is None:
            def cost_fn(resp: Any) -> float:  # noqa: F811
                return float(litellm.completion_cost(completion_response=resp) or 0.0)

    agent_kw: dict[str, Any] = {"cost_limit_usd": cost_limit_usd}
    if spec is not None:
        agent_kw.update(request_params=spec.request_params, price=spec.price,
                        reasoning_passback=spec.reasoning_passback)
    request_params = dict(spec.request_params) if spec is not None else dict(DEFAULT_REQUEST_PARAMS)

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / (log_name or f"{scenario.id}__{profile}.jsonl")
    tool_names: list[str] = []
    outcome: AgentOutcome | None = None
    error = ""
    with runner.trial(scenario, prefix=clone_prefix) as env:
        try:
            tool_names, outcome = asyncio.run(
                _run_with_mcp(
                    env.mcp_server_command(profile), model=model,
                    user_prompt=scenario.user_prompt,
                    completion_fn=completion_fn, cost_fn=cost_fn, max_steps=max_steps,
                    **agent_kw,
                )
            )
        except Exception as exc:  # recorded, the batch goes on
            error = describe_exception(exc)

    grade: dict[str, Any] | None = None
    if outcome is not None and outcome.submission is not None:
        res = grade_submission(runner, scenario, outcome.submission)
        grade = res.to_dict()
        status, reason = res.status, res.reason
    elif outcome is not None and outcome.stop_reason == "cost_limit":
        status, reason = "cost_limit", "run stopped by the cost limit"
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
        model_name=spec.name if spec is not None else model,
        rep=rep,
        trial_id=trial_id,
        cache_hit_tokens=outcome.usage.cache_hit_tokens if outcome else 0,
        cache_miss_tokens=outcome.usage.cache_miss_tokens if outcome else 0,
        reasoning_tokens=outcome.usage.reasoning_tokens if outcome else 0,
        cost_usd_actual=round(outcome.cost_usd_actual, 6) if outcome else 0.0,
        response_models=list(outcome.response_models) if outcome else [],
        reasoning_missing_steps=outcome.reasoning_missing_steps if outcome else 0,
        model_responses=sum(e.get("type") == "model" for e in outcome.events) if outcome else 0,
        added_index_bytes=(int((grade or {}).get("added_index_bytes") or 0)
                           if grade is not None and sub.get("fix_type") == "index" else None),
    )
    meta: dict[str, Any] = {
        "type": "meta", "model": model, "profile": profile, "scenario": scenario.id,
        "tools": tool_names, "system_prompt_sha256": system_prompt_sha256(),
        "max_steps": max_steps, "request_params": request_params,
        "temperature": request_params.get("temperature"),
    }
    if spec is not None:
        meta["model_spec"] = spec.describe()
    if meta_extra:
        meta.update(meta_extra)
    with log_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False, default=str) + "\n")
        for ev in (outcome.events if outcome else []):
            f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        f.write(json.dumps({"type": "grade", "grade": grade, "record": asdict(record)},
                           ensure_ascii=False, default=str) + "\n")
    return record
