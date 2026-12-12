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
import re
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
from pg_diag_mcp.errors import redact_secrets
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
    """Tool session over an MCP ClientSession that reports each call before and after, and keeps
    a log record of it (saved if the run fails before run_agent can return its own)."""

    def __init__(self, session: Any, run: Run, builder: EventBuilder,
                 log: list[dict[str, Any]] | None = None) -> None:
        self._session = session
        self._run = run
        self._builder = builder
        self._log = log if log is not None else []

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
            # ... and to the browser and the saved log: never with a connection password in them.
            detail = redact_secrets(f"{type(exc).__name__}: {exc}")
            text, is_error = json.dumps({"ok": False, "error": detail}), True
        ms = round((time.monotonic() - t0) * 1000, 1)
        rec = {"type": "tool", "name": name, "args": arguments, "output": text, "is_error": is_error}
        self._log.append(rec)
        await self._run.emit(self._builder.tool(rec, ms=ms))
        return text, is_error


# What the MCP server process may inherit: enough to start Python, find the package, pick a
# locale and reach PostgreSQL (libpq's PG* variables and certificates), and nothing else. Model
# API keys and other secrets of the console's environment stay out of the tool process.
_CHILD_ENV_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LANGUAGE", "TZ",
    "TMPDIR", "TEMP", "TMP", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV",
    # Windows needs these to start a process at all.
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA",
})
_CHILD_ENV_PREFIXES = ("LC_", "SSL_", "PG_DIAG_")
# libpq's own variables (PGHOST, PGSSLMODE, PGPASSFILE, ...) have no underscore after "PG";
# that keeps out e.g. PG_BENCH_ADMIN_DSN, the benchmark's superuser connection string.
_LIBPQ_ENV_RE = re.compile(r"PG[A-Z]+")
# ...except credentials meant for other connections: libpq would use PGPASSWORD for the
# console's DSN whenever that has no password of its own. The DSN must carry its own (or use a
# PGPASSFILE / ~/.pgpass entry, which is per host, database and user).
_CHILD_ENV_EXCLUDED = frozenset({"PGPASSWORD"})


def child_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items()
            if k.upper() not in _CHILD_ENV_EXCLUDED
            and (k.upper() in _CHILD_ENV_NAMES or k.upper().startswith(_CHILD_ENV_PREFIXES)
                 or _LIBPQ_ENV_RE.fullmatch(k))}


def server_command(dsn: str) -> tuple[str, list[str], dict[str, str]]:
    """The MCP server as any MCP client would start it; the DSN goes in the environment, not argv."""
    env = {**child_environment(), "PG_DIAG_DSN": dsn, "PG_DIAG_ABLATION_PROFILE": "A"}
    return sys.executable, ["-m", "pg_diag_mcp.cli", "--profile", "A"], env


async def run_live(
    run: Run,
    *,
    dsn: str,
    spec: ModelSpec,
    runs_dir: Path | None,
    max_steps: int = DEFAULT_MAX_STEPS,
    cost_limit_usd: float | None = None,
    completion_fn: CompletionFn | None = None,
    session_factory: Callable[[], Any] | None = None,
) -> None:
    """Run one diagnosis and stream it into `run`. `completion_fn` and `session_factory` exist
    for tests; by default the model goes through LiteLLM and the tools through a stdio server.

    A run that reaches `cost_limit_usd` (standard price) stops with stop_reason `cost_limit`.
    A run that fails or is cancelled after the model was called is still saved, with what it
    did so far (status `error` / `cancelled`): those calls have been paid for."""
    builder = EventBuilder()
    log: list[dict[str, Any]] = []  # benchmark-log records, kept in case run_agent never returns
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
        rec = {
            "type": "model", "step": step, "reasoning_content": _reasoning_of(msg),
            "content": getattr(msg, "content", None), "tool_calls": calls,
            "latency_s": round(time.monotonic() - t0, 2),
            "cost_usd": round(spec.price.cost(usage), 6),
            "usage": {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens},
        }
        log.append(rec)
        await run.emit(builder.model(rec))
        return resp

    async def drive(session: Any) -> AgentOutcome:
        listed = await session.list_tools()
        tools = [mcp_tool_to_openai(t) for t in listed.tools]
        return await run_agent(
            model=spec.litellm_model, user_prompt=build_user_prompt(run.sql, run.query_id),
            tools=tools, session=_ObservedSession(session, run, builder, log),
            completion_fn=observed_completion, max_steps=max_steps,
            request_params=spec.request_params, price=spec.price,
            reasoning_passback=spec.reasoning_passback, cost_limit_usd=cost_limit_usd,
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

        error = redact_secrets(describe_exception(exc))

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
    if outcome is None:
        summary["cost_usd"] = round(sum(r.get("cost_usd") or 0.0 for r in log if r["type"] == "model"), 6)
    await run.emit(summary)
    if runs_dir is not None:
        try:
            if outcome is not None:
                status = "submitted" if outcome.submission else outcome.stop_reason
                _save(runs_dir, run, meta, outcome.events, status, summary)
            elif log:  # failed or cancelled midway: keep what was already paid for
                note = "诊断已取消" if cancelled else f"诊断中途出错：{error}"
                _save(runs_dir, run, meta, [*log, {"type": "harness", "content": note}],
                      summary["stop_reason"], summary)
        except OSError as exc:  # a full disk must not leave the run open in the UI
            print(f"[web] could not save run {run.id}: {exc}", file=sys.stderr)
    await run.finish()


def _import_litellm() -> Any:
    import litellm

    return litellm


def _save(runs_dir: Path, run: Run, meta: dict[str, Any], records: list[dict[str, Any]],
          status: str, summary: dict[str, Any]) -> Path:
    """Same layout as a benchmark trial log, so the replay list picks it up."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = runs_dir / f"web-{stamp}-{run.id}.jsonl"
    meta = {**meta, "status": status, "cost_usd": summary["cost_usd"]}
    with path.open("w", encoding="utf-8") as fh:
        for rec in [meta, *records]:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return path


def new_run(sql: str | None, query_id: str | None) -> Run:
    return Run(id=uuid.uuid4().hex[:10], sql=sql, query_id=query_id)
