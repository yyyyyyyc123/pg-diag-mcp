"""Live diagnosis: the benchmark's own agent loop (`run_agent`) against a real pg-diag-mcp server
process over stdio, with every model turn and tool call pushed to the browser as it happens.

Nothing here changes what the model sees: the system prompt, the submit tool and the tool
outputs are exactly those of the benchmark harness (DESIGN.md 4.1). The console only wraps the
completion function and the tool session to observe them.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pg_diag_mcp.bench.agent_runner import (
    DEFAULT_MAX_STEPS,
    AgentOutcome,
    _reasoning_of,
    mcp_tool_to_openai,
    run_agent,
)
from pg_diag_mcp.bench.model_registry import ModelSpec, usage_from_response
from pg_diag_mcp.web.trajectory import EventBuilder, meta_event

CompletionFn = Callable[..., Awaitable[Any]]

LANG_NOTE = (
    "Write your messages to me and the submit_diagnosis rationale in Simplified Chinese; "
    "keep SQL, identifiers and tool arguments as they are."
)


def build_user_prompt(sql: str | None, query_id: str | None) -> str:
    """The task for one console run. Only the user turn differs from a benchmark trial."""
    if sql:
        head = "Diagnose this slow PostgreSQL query"
        if query_id:
            head += f" (pg_stat_statements query_id {query_id})"
        body = (
            f"{head}:\n\n```sql\n{sql.strip()}\n```\n\n"
            "Determine its root cause from evidence, verify a fix with the tools, "
            "and submit it with submit_diagnosis."
        )
    elif query_id:
        body = (
            f"Diagnose the slow query with pg_stat_statements query_id {query_id}. "
            "Determine its root cause from evidence, verify a fix with the tools, "
            "and submit it with submit_diagnosis."
        )
    else:
        body = (
            "Our PostgreSQL database feels slow. Find the query that is costing us the most, "
            "diagnose its root cause, verify a fix, and submit it with submit_diagnosis."
        )
    return f"{body}\n\n{LANG_NOTE}"


@dataclass
class Run:
    """One live diagnosis. Events are kept so a late or reconnecting viewer gets all of them."""

    id: str
    sql: str | None
    query_id: str | None
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    task: asyncio.Task[None] | None = None
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def emit(self, event: dict[str, Any]) -> None:
        event.setdefault("t", round(time.time(), 3))
        async with self._cond:
            self.events.append(event)
            self._cond.notify_all()

    async def finish(self) -> None:
        async with self._cond:
            self.done = True
            self._cond.notify_all()

    async def follow(self, start: int = 0):  # noqa: ANN201 - async generator
        """Yield events from index `start`, waiting for new ones until the run is done."""
        i = start
        while True:
            async with self._cond:
                while i >= len(self.events) and not self.done:
                    await self._cond.wait()
                batch = self.events[i:]
                finished = self.done
            for ev in batch:
                yield ev
            i += len(batch)
            if finished and i >= len(self.events):
                return


class _ObservedSession:
    """Tool session over an MCP ClientSession that reports each call before and after."""

    def __init__(self, session: Any, run: Run, builder: EventBuilder) -> None:
        self._session = session
        self._run = run
        self._builder = builder

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        pending = next((c for c in self._builder._pending if c["name"] == name), None)
        await self._run.emit({"type": "tool_start", "call_id": pending["id"] if pending else None,
                              "name": name, "args": arguments})
        t0 = time.monotonic()
        try:
            res = await self._session.call_tool(name, arguments)
            text = "".join(getattr(c, "text", "") for c in res.content)
            is_error = bool(getattr(res, "is_error", False))
        except Exception as exc:  # transport errors are shown to the model, as in the harness
            text, is_error = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), True
        ms = round((time.monotonic() - t0) * 1000, 1)
        await self._run.emit(self._builder.tool(
            {"name": name, "args": arguments, "output": text, "is_error": is_error}, ms=ms))
        return text, is_error


def server_command(dsn: str) -> tuple[str, list[str], dict[str, str]]:
    """The MCP server as any MCP client would start it; the DSN goes in the environment, not argv."""
    env = {**os.environ, "PG_DIAG_DSN": dsn, "PG_DIAG_ABLATION_PROFILE": "A"}
    return sys.executable, ["-m", "pg_diag_mcp.cli", "--profile", "A"], env


async def run_live(
    run: Run,
    *,
    dsn: str,
    spec: ModelSpec,
    runs_dir: Path | None,
    max_steps: int = DEFAULT_MAX_STEPS,
    completion_fn: CompletionFn | None = None,
    session_factory: Callable[[], Any] | None = None,
) -> None:
    """Run one diagnosis and stream it into `run`. `completion_fn` and `session_factory` exist
    for tests; by default the model goes through LiteLLM and the tools through a stdio server."""
    builder = EventBuilder()
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    meta = {"type": "meta", "source": "web", "model": spec.litellm_model,
            "model_spec": spec.describe(), "profile": "A", "sql": run.sql,
            "query_id": run.query_id, "started_utc": started, "max_steps": max_steps}
    await run.emit(meta_event(meta, source="web"))

    step = 0

    async def observed_completion(**kw: Any) -> Any:
        nonlocal step
        step += 1
        await run.emit({"type": "model_wait", "step": step})
        t0 = time.monotonic()
        resp = await completion_fn(**kw)
        msg = resp.choices[0].message
        usage = usage_from_response(resp)
        calls = [{"id": c.id, "function": {"name": c.function.name,
                                           "arguments": c.function.arguments or "{}"}}
                 for c in (getattr(msg, "tool_calls", None) or [])]
        await run.emit(builder.model({
            "step": step, "reasoning_content": _reasoning_of(msg),
            "content": getattr(msg, "content", None), "tool_calls": calls,
            "latency_s": round(time.monotonic() - t0, 2),
            "cost_usd": round(spec.price.cost(usage), 6),
            "usage": {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens},
        }))
        return resp

    async def drive(session: Any) -> AgentOutcome:
        listed = await session.list_tools()
        tools = [mcp_tool_to_openai(t) for t in listed.tools]
        return await run_agent(
            model=spec.litellm_model, user_prompt=build_user_prompt(run.sql, run.query_id),
            tools=tools, session=_ObservedSession(session, run, builder),
            completion_fn=observed_completion, max_steps=max_steps,
            request_params=spec.request_params, price=spec.price,
            reasoning_passback=spec.reasoning_passback,
        )

    outcome: AgentOutcome | None = None
    error = ""
    cancelled = False
    try:
        if completion_fn is None:
            # The first import of LiteLLM takes seconds: keep it off the event loop. Inside the
            # try, so a cancel or a broken install still ends the run with a `done` event.
            litellm = await asyncio.to_thread(_import_litellm)

            async def completion_fn(**kw: Any) -> Any:  # noqa: F811
                return await litellm.acompletion(num_retries=2, **kw)

        if session_factory is not None:
            outcome = await drive(session_factory())
        else:
            from mcp.client.session import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client

            command, args, env = server_command(dsn)
            params = StdioServerParameters(command=command, args=args, env=env)
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    outcome = await drive(session)
    except asyncio.CancelledError:
        cancelled = True
    except Exception as exc:  # shown in the UI; the server keeps running
        from pg_diag_mcp.bench.agent_runner import describe_exception

        error = describe_exception(exc)

    if outcome is not None and outcome.submission is not None:
        await run.emit({"type": "submit", "args": outcome.submission})
    summary = {
        "type": "done",
        "stop_reason": "cancelled" if cancelled else outcome.stop_reason if outcome else "error",
        "error": error or None,
        "steps": outcome.steps if outcome else step,
        "tool_calls": outcome.tool_calls if outcome else 0,
        "invalid_tool_calls": outcome.invalid_tool_calls if outcome else 0,
        "cost_usd": round(outcome.cost_usd, 6) if outcome else None,
        "prompt_tokens": outcome.prompt_tokens if outcome else None,
        "completion_tokens": outcome.completion_tokens if outcome else None,
    }
    await run.emit(summary)
    if runs_dir is not None and outcome is not None:
        _save(runs_dir, run, meta, outcome, summary)
    await run.finish()


def _import_litellm() -> Any:
    import litellm

    return litellm


def _save(runs_dir: Path, run: Run, meta: dict[str, Any], outcome: AgentOutcome,
          summary: dict[str, Any]) -> Path:
    """Same layout as a benchmark trial log, so the replay list picks it up."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = runs_dir / f"web-{stamp}-{run.id}.jsonl"
    meta = {**meta, "status": "submitted" if outcome.submission else outcome.stop_reason,
            "cost_usd": summary["cost_usd"]}
    with path.open("w", encoding="utf-8") as fh:
        for rec in [meta, *outcome.events]:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return path


def new_run(sql: str | None, query_id: str | None) -> Run:
    return Run(id=uuid.uuid4().hex[:10], sql=sql, query_id=query_id)
