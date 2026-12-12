"""Starlette app of the web console: a JSON API, an SSE stream per live run, and the static page."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from pg_diag_mcp.bench.agent_runner import DEFAULT_MAX_STEPS
from pg_diag_mcp.bench.model_registry import ModelSpec
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import DiagnosticService
from pg_diag_mcp.web.guard import RequestGuard
from pg_diag_mcp.web.live import Run, new_run, run_live
from pg_diag_mcp.web.trajectory import TrajectoryIndex

STATIC = Path(__file__).parent / "static"
MAX_SQL_CHARS = 20_000
INFO_DB_TIMEOUT_S = 8.0
SLOW_QUERIES_TIMEOUT_S = 15.0
# A run request is {"sql": ..., "query_id": ...}; MAX_SQL_CHARS of SQL fits many times over.
MAX_RUN_BODY_BYTES = 64 * 1024
# How long shutdown waits for cancelled runs to stop their MCP server processes.
SHUTDOWN_GRACE_S = 10.0
DEFAULT_MAX_COST_USD = 0.50
# Finished runs kept in memory for late viewers; older ones are dropped (their saved logs stay).
MAX_FINISHED_RUNS = 50
# Accepted by find_slow_queries (tools/slow_queries.py); anything else falls back to total_time.
SLOW_QUERY_SORTS = frozenset({"total_time", "mean_time", "shared_blks_read", "total_buffers"})


@dataclass
class WebConfig:
    dsn: str | None
    spec: ModelSpec
    benchmark_dirs: list[Path] = field(default_factory=list)
    runs_dir: Path | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    max_concurrent_runs: int = 2
    # Standard-price cost at which a live run stops (stop_reason cost_limit); None: no limit.
    max_cost_usd: float | None = DEFAULT_MAX_COST_USD
    # Address the server is bound to (its name is accepted as Host), and the access token required
    # on every request when the console is reachable from other machines (see guard.py).
    bind_host: str = "127.0.0.1"
    token: str | None = None


INSTALL_HINT = 'uv sync --extra web（或在仓库目录里 pip install -e ".[web]"）'


def _litellm_installed() -> bool:
    return importlib.util.find_spec("litellm") is not None


# LiteLLM does not know every model id (deepseek-flash, for one), so the usual key variables of
# the common providers are checked here as well.
_PROVIDER_KEYS = {"deepseek": "DEEPSEEK_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
                  "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def _missing_keys(model: str) -> list[str]:
    """Env variables the model still needs. Importing LiteLLM takes seconds: call from a thread."""
    key = _PROVIDER_KEYS.get(model.split("/", 1)[0])
    if key:
        return [] if os.environ.get(key) else [key]
    missing: list[str] = []
    if _litellm_installed():
        try:
            import litellm

            res = litellm.validate_environment(model=model)
            missing += [k for k in res.get("missing_keys") or [] if k not in missing]
        except Exception:
            pass
    return missing


class Console:
    def __init__(self, cfg: WebConfig) -> None:
        self.cfg = cfg
        self.runs: dict[str, Run] = {}
        self.index = TrajectoryIndex(cfg.benchmark_dirs, cfg.runs_dir)
        self._svc: DiagnosticService | None = None
        self._svc_lock = threading.Lock()
        self.db_config = ServerConfig.from_env(dsn_override=cfg.dsn) if cfg.dsn else None

    def svc(self) -> DiagnosticService:
        """Created on first use. It may block on the database, so call it from a worker thread."""
        with self._svc_lock:
            if self._svc is None:
                if self.db_config is None:
                    raise RuntimeError("no database configured")
                self._svc = DiagnosticService(self.db_config)
            return self._svc

    async def aclose(self) -> None:
        """Cancel the live runs and wait for them, so each one closes its MCP server process
        (run_live leaves the stdio_client context on cancel), then close the database pool."""
        tasks = [r.task for r in self.runs.values() if r.task is not None and not r.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_GRACE_S)
            if pending:
                print(f"[web] {len(pending)} live run(s) did not stop within {SHUTDOWN_GRACE_S:g} s",
                      flush=True)
        if self._svc is not None:
            await run_in_threadpool(self._svc.close)

    # ------------------------------------------------------------------ routes
    async def info(self, request: Request) -> Response:
        cfg = self.cfg
        out: dict[str, Any] = {
            "live": bool(cfg.dsn),
            "model": {"name": cfg.spec.name, "litellm_model": cfg.spec.litellm_model,
                      "missing_keys": await run_in_threadpool(_missing_keys, cfg.spec.litellm_model),
                      "litellm_installed": _litellm_installed(), "install_hint": INSTALL_HINT},
            "max_steps": cfg.max_steps,
            "max_cost_usd": cfg.max_cost_usd,
            "replay": True,
        }
        if self.db_config is not None:
            dbc = self.db_config
            out["safety"] = {
                "statement_timeout_ms": dbc.statement_timeout_ms,
                "lock_timeout_ms": dbc.lock_timeout_ms,
                "allow_write_analyze": dbc.allow_write_analyze,
                "profile": dbc.ablation_profile,
            }
            try:
                # Only the cheap sections: db_overview would also run pgstattuple_approx on the
                # largest tables, which can take longer than the timeout on a big database.
                srv, met = await asyncio.wait_for(
                    run_in_threadpool(self._info_sections), INFO_DB_TIMEOUT_S)
            except TimeoutError:
                srv = {"ok": False, "error": {"error_code": "DB_CONNECTION_ERROR", "message":
                       f"{INFO_DB_TIMEOUT_S:g} 秒内没有连上数据库：检查 --dsn / PG_DIAG_DSN 和数据库是否在运行。"
                       "回放与粘贴执行计划不受影响。"}}
                met = {}
            failed = next((r for r in (srv, met) if r.get("ok") is False), None)
            if failed is not None:
                out["db_error"] = failed.get("error")
            else:
                out["db"] = {
                    "database": srv.get("database"),
                    "pg_major_version": srv.get("pg_major_version"),
                    "extensions": {k: v.get("version") for k, v in (srv.get("extensions") or {}).items()
                                   if isinstance(v, dict) and v.get("installed")},
                    "size": (met.get("database_metrics") or {}).get("size_pretty"),
                    "settings": srv.get("planner_and_maintenance_settings") or {},
                }
        return JSONResponse(out)

    def _info_sections(self) -> tuple[dict[str, Any], dict[str, Any]]:
        svc = self.svc()
        srv = svc.get_server_and_settings("summary")
        if srv.get("ok") is False:
            return srv, {}
        return srv, svc.get_database_metrics("summary")

    def _prune_runs(self) -> None:
        """Keep at most MAX_FINISHED_RUNS finished runs (dicts keep insertion = start order)."""
        finished = [rid for rid, r in self.runs.items() if r.done]
        for rid in finished[:max(0, len(finished) - MAX_FINISHED_RUNS)]:
            del self.runs[rid]

    async def slow_queries(self, request: Request) -> Response:
        if not self.cfg.dsn:
            return JSONResponse({"ok": False, "error": "未配置数据库（--dsn）"}, status_code=400)
        sort_by = request.query_params.get("sort_by", "total_time")
        if sort_by not in SLOW_QUERY_SORTS:
            sort_by = "total_time"
        try:
            res = await asyncio.wait_for(
                run_in_threadpool(lambda: self.svc().find_slow_queries(sort_by, 15)),
                SLOW_QUERIES_TIMEOUT_S)
        except TimeoutError:
            return JSONResponse({"ok": False, "error": f"{SLOW_QUERIES_TIMEOUT_S:g} 秒内没有取到慢查询："
                                 "检查数据库是否在运行、是否负载过高。也可以直接粘贴 SQL 诊断。"},
                                status_code=504)
        return JSONResponse(res)

    async def start_run(self, request: Request) -> Response:
        # JSON only: a cross-site form or a "simple" fetch can send text/plain without a CORS
        # preflight, application/json cannot (the guard checks the Origin as well).
        ctype = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            return JSONResponse({"ok": False, "error": "请求体必须是 application/json"}, status_code=415)
        raw = await _read_body(request, MAX_RUN_BODY_BYTES)
        if raw is None:
            return JSONResponse({"ok": False, "error": f"请求体超过 {MAX_RUN_BODY_BYTES // 1024} KiB"},
                                status_code=413)
        if not self.cfg.dsn:
            return JSONResponse({"ok": False, "error": "未配置数据库（--dsn），只能回放"}, status_code=400)
        if not _litellm_installed():
            return JSONResponse({"ok": False, "error": f"实时诊断需要 litellm：{INSTALL_HINT}"},
                                status_code=400)
        missing = await run_in_threadpool(_missing_keys, self.cfg.spec.litellm_model)
        if missing:
            return JSONResponse({"ok": False, "error": f"缺少模型密钥：{', '.join(missing)}"},
                                status_code=400)
        try:
            body = json.loads(raw) if raw.strip() else {}  # empty body: diagnose the top query
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"ok": False, "error": "请求体不是合法的 JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "请求体必须是 JSON 对象"}, status_code=400)
        raw_sql, raw_qid = body.get("sql"), body.get("query_id")
        if raw_sql is not None and not isinstance(raw_sql, str):
            return JSONResponse({"ok": False, "error": "sql 必须是字符串"}, status_code=400)
        if raw_qid is not None and (isinstance(raw_qid, bool) or not isinstance(raw_qid, (str, int))):
            return JSONResponse({"ok": False, "error": "query_id 必须是字符串或整数"}, status_code=400)
        sql = (raw_sql or "").strip() or None
        query_id = (str(raw_qid).strip() if raw_qid is not None else "") or None
        if sql and len(sql) > MAX_SQL_CHARS:
            return JSONResponse({"ok": False, "error": "SQL 太长"}, status_code=400)
        # Check and register with no await in between: on one event loop no other request can
        # run between these lines, so concurrent requests cannot both pass the limit.
        active = [r for r in self.runs.values() if not r.done]
        if len(active) >= self.cfg.max_concurrent_runs:
            return JSONResponse({"ok": False, "error": "同时进行的诊断已达上限，请稍后再试"},
                                status_code=429)
        self._prune_runs()
        run = new_run(sql, query_id)
        self.runs[run.id] = run
        run.task = asyncio.create_task(run_live(
            run, dsn=self.cfg.dsn, spec=self.cfg.spec, runs_dir=self.cfg.runs_dir,
            max_steps=self.cfg.max_steps, cost_limit_usd=self.cfg.max_cost_usd))
        return JSONResponse({"ok": True, "id": run.id})

    async def run_events(self, request: Request) -> Response:
        run = self.runs.get(request.path_params["run_id"])
        if run is None:
            return JSONResponse({"ok": False, "error": "没有这次诊断"}, status_code=404)
        try:
            start = max(0, int(request.headers.get("last-event-id") or -1) + 1)
        except ValueError:
            start = 0

        async def gen():  # noqa: ANN202
            i = start
            async for ev in run.follow(start):
                yield {"id": str(i), "data": json.dumps(ev, ensure_ascii=False, default=str)}
                i += 1
            yield {"event": "end", "data": "{}"}

        return EventSourceResponse(gen(), ping=15)

    async def cancel_run(self, request: Request) -> Response:
        run = self.runs.get(request.path_params["run_id"])
        if run is None:
            return JSONResponse({"ok": False}, status_code=404)
        if run.task and not run.task.done():
            run.task.cancel()
        return JSONResponse({"ok": True})

    async def trajectories(self, request: Request) -> Response:
        items = await run_in_threadpool(self.index.list)
        return JSONResponse({"items": [t.public() for t in items]})

    async def trajectory(self, request: Request) -> Response:
        tid = request.path_params["tid"]
        info = await run_in_threadpool(self.index.get, tid)
        if info is None:
            return JSONResponse({"ok": False, "error": "没有这条轨迹"}, status_code=404)
        events = await run_in_threadpool(self.index.events_of, info)
        if events is None:
            return JSONResponse({"ok": False, "error": "没有这条轨迹"}, status_code=404)
        return JSONResponse({"info": info.public(), "events": events})

    async def page(self, request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None as soon as it is known to exceed `limit` bytes."""
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        declared = 0
    if declared > limit:
        return None
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(cfg: WebConfig) -> Starlette:
    console = Console(cfg)
    routes = [
        Route("/", console.page),
        Route("/api/info", console.info),
        Route("/api/slow-queries", console.slow_queries),
        Route("/api/runs", console.start_run, methods=["POST"]),
        Route("/api/runs/{run_id}/events", console.run_events),
        Route("/api/runs/{run_id}/cancel", console.cancel_run, methods=["POST"]),
        Route("/api/trajectories", console.trajectories),
        Route("/api/trajectories/{tid}", console.trajectory),
    ]
    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):  # noqa: ANN202
        yield
        await console.aclose()

    guard = Middleware(RequestGuard, bind_host=cfg.bind_host, token=cfg.token)
    app = Starlette(routes=routes, lifespan=lifespan, middleware=[guard])
    app.state.console = console
    return app
