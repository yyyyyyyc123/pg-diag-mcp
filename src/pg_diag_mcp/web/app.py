"""Starlette app of the web console: a JSON API, an SSE stream per live run, and the static page."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from pg_diag_mcp.bench.agent_runner import DEFAULT_MAX_STEPS
from pg_diag_mcp.bench.model_registry import ModelSpec
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import DiagnosticService
from pg_diag_mcp.web.live import Run, new_run, run_live
from pg_diag_mcp.web.trajectory import TrajectoryIndex

STATIC = Path(__file__).parent / "static"
MAX_SQL_CHARS = 20_000


@dataclass
class WebConfig:
    dsn: str | None
    spec: ModelSpec
    benchmark_dirs: list[Path] = field(default_factory=list)
    runs_dir: Path | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    max_concurrent_runs: int = 2


def _missing_keys(model: str) -> list[str]:
    try:
        import litellm

        res = litellm.validate_environment(model=model)
        return list(res.get("missing_keys") or [])
    except Exception:
        return []


class Console:
    def __init__(self, cfg: WebConfig) -> None:
        self.cfg = cfg
        self.runs: dict[str, Run] = {}
        self.index = TrajectoryIndex(cfg.benchmark_dirs, cfg.runs_dir)
        self._svc: DiagnosticService | None = None

    def svc(self) -> DiagnosticService:
        if self._svc is None:
            if not self.cfg.dsn:
                raise RuntimeError("no database configured")
            self._svc = DiagnosticService(ServerConfig.from_env(dsn_override=self.cfg.dsn))
        return self._svc

    def close(self) -> None:
        if self._svc is not None:
            self._svc.close()
        for run in self.runs.values():
            if run.task and not run.task.done():
                run.task.cancel()

    # ------------------------------------------------------------------ routes
    async def info(self, request: Request) -> Response:
        cfg = self.cfg
        out: dict[str, Any] = {
            "live": bool(cfg.dsn),
            "model": {"name": cfg.spec.name, "litellm_model": cfg.spec.litellm_model,
                      "missing_keys": _missing_keys(cfg.spec.litellm_model)},
            "max_steps": cfg.max_steps,
            "replay": bool(cfg.benchmark_dirs or cfg.runs_dir),
        }
        if cfg.dsn:
            svc = self.svc()
            out["safety"] = {
                "statement_timeout_ms": svc.config.statement_timeout_ms,
                "lock_timeout_ms": svc.config.lock_timeout_ms,
                "allow_write_analyze": svc.config.allow_write_analyze,
                "profile": svc.config.ablation_profile,
            }
            ov = await run_in_threadpool(svc.db_overview, "summary")
            if ov.get("ok") is False:
                out["db_error"] = ov.get("error")
            else:
                out["db"] = {
                    "database": ov.get("database"),
                    "pg_major_version": ov.get("pg_major_version"),
                    "extensions": {k: v.get("version") for k, v in (ov.get("extensions") or {}).items()
                                   if isinstance(v, dict) and v.get("installed")},
                    "size": (ov.get("database_metrics") or {}).get("size_pretty"),
                    "settings": ov.get("planner_and_maintenance_settings") or {},
                }
        return JSONResponse(out)

    async def slow_queries(self, request: Request) -> Response:
        if not self.cfg.dsn:
            return JSONResponse({"ok": False, "error": "未配置数据库（--dsn）"}, status_code=400)
        sort_by = request.query_params.get("sort_by", "total_time")
        if sort_by not in {"total_time", "mean_time", "calls", "shared_buffers"}:
            sort_by = "total_time"
        res = await run_in_threadpool(self.svc().find_slow_queries, sort_by, 15)
        return JSONResponse(res)

    async def start_run(self, request: Request) -> Response:
        if not self.cfg.dsn:
            return JSONResponse({"ok": False, "error": "未配置数据库（--dsn），只能回放"}, status_code=400)
        missing = _missing_keys(self.cfg.spec.litellm_model)
        if missing:
            return JSONResponse({"ok": False, "error": f"缺少模型密钥：{', '.join(missing)}"},
                                status_code=400)
        active = [r for r in self.runs.values() if not r.done]
        if len(active) >= self.cfg.max_concurrent_runs:
            return JSONResponse({"ok": False, "error": "同时进行的诊断已达上限，请稍后再试"},
                                status_code=429)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = {}
        sql = (body.get("sql") or "").strip() or None
        query_id = (str(body.get("query_id") or "").strip()) or None
        if sql and len(sql) > MAX_SQL_CHARS:
            return JSONResponse({"ok": False, "error": "SQL 太长"}, status_code=400)
        run = new_run(sql, query_id)
        self.runs[run.id] = run
        run.task = asyncio.create_task(run_live(
            run, dsn=self.cfg.dsn, spec=self.cfg.spec, runs_dir=self.cfg.runs_dir,
            max_steps=self.cfg.max_steps))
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
        events = await run_in_threadpool(self.index.events, tid)
        return JSONResponse({"info": info.public(), "events": events})

    async def page(self, request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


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
        console.close()

    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.console = console
    return app
