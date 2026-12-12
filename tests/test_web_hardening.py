"""Web console hardening (v0.1.1): API input checks, the light /api/info, the run cap, the token
redirect, LiteLLM import off the event loop, the trajectory index under concurrency and file
deletion, and the page's number formatting (run through Node when it is installed).
No database, no provider, no network."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient

import pg_diag_mcp.web.app as web_app
import pg_diag_mcp.web.live as web_live
from pg_diag_mcp.bench.model_registry import get_model
from pg_diag_mcp.web.app import STATIC, WebConfig, create_app
from pg_diag_mcp.web.guard import RequestGuard
from pg_diag_mcp.web.live import new_run, run_live
from pg_diag_mcp.web.trajectory import TrajectoryIndex

SPEC = get_model("deepseek-flash-think")
SUBMISSION = {"root_cause": "suboptimal_join_or_subquery", "fix_type": "rewrite",
              "statements": ["SELECT 1"], "rationale": "测试"}


def _client(app: Any, **kw: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8765", **kw)


class _FakeSvc:
    """Stands in for DiagnosticService behind Console.svc()."""

    def __init__(self, *, server: dict[str, Any] | None = None) -> None:
        self.sorts: list[str] = []
        self.calls: list[str] = []
        self._server = server

    def find_slow_queries(self, sort_by: str, page_size: int) -> dict[str, Any]:
        self.sorts.append(sort_by)
        return {"ok": True, "queries": []}

    def db_overview(self, detail: str = "summary") -> dict[str, Any]:
        raise AssertionError("/api/info must not run the full db_overview (pgstattuple_approx)")

    def get_server_and_settings(self, detail: str = "summary") -> dict[str, Any]:
        self.calls.append("server")
        return self._server or {
            "ok": True, "database": "shop", "pg_major_version": 18,
            "extensions": {"hypopg": {"installed": True, "version": "1.4.1"},
                           "pgstattuple": {"installed": False, "version": None}},
            "planner_and_maintenance_settings": {"work_mem": "4MB"},
        }

    def get_database_metrics(self, detail: str = "summary") -> dict[str, Any]:
        self.calls.append("metrics")
        return {"ok": True, "database_metrics": {"size_pretty": "1234 MB"}}

    def close(self) -> None:
        pass


def _db_app(svc: _FakeSvc, monkeypatch: pytest.MonkeyPatch | None = None):  # noqa: ANN202
    if monkeypatch is not None:
        monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None))
    app.state.console._svc = svc
    return app


# ---------------------------------------------------------------- /api/slow-queries sort_by

@pytest.mark.parametrize("sort_by", ["total_time", "mean_time", "shared_blks_read", "total_buffers"])
def test_slow_queries_passes_every_sort_the_tool_accepts(sort_by: str) -> None:
    svc = _FakeSvc()
    with _client(_db_app(svc)) as client:
        assert client.get(f"/api/slow-queries?sort_by={sort_by}").status_code == 200
    assert svc.sorts == [sort_by]


@pytest.mark.parametrize("sort_by", ["calls", "shared_buffers", "x; DROP"])
def test_slow_queries_falls_back_for_sorts_the_tool_rejects(sort_by: str) -> None:
    svc = _FakeSvc()
    with _client(_db_app(svc)) as client:
        client.get("/api/slow-queries", params={"sort_by": sort_by})
    assert svc.sorts == ["total_time"]


def test_console_sorts_match_find_slow_queries() -> None:
    from pg_diag_mcp.tools.slow_queries import _ORDER_EXPR

    assert set(_ORDER_EXPR) == web_app.SLOW_QUERY_SORTS


# ---------------------------------------------------------------- POST /api/runs body checks

def _live_app(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    started: list[Any] = []

    async def no_run(run, **kw: Any) -> None:
        started.append(run)
        await run.finish()

    monkeypatch.setattr(web_app, "run_live", no_run)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    return create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None)), started


@pytest.mark.parametrize("body", [b"null", b"[]", b'"SELECT 1"', b"42", b'{"sql": 123}',
                                  b'{"sql": ["SELECT 1"]}', b'{"sql": {"a": 1}}',
                                  b'{"query_id": [1]}', b'{"query_id": true}', b"{not json",
                                  b"\xff\xfe"])
def test_bad_run_bodies_get_400_not_500(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    app, started = _live_app(monkeypatch)
    with _client(app, raise_server_exceptions=False) as client:
        r = client.post("/api/runs", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 400, (body, r.status_code, r.text)
        assert r.json()["ok"] is False
    assert started == []


@pytest.mark.parametrize("body,sql,qid", [
    (b"", None, None),
    (b"{}", None, None),
    (b'{"sql": null}', None, None),
    (b'{"sql": "  "}', None, None),
    (b'{"sql": "SELECT 1"}', "SELECT 1", None),
    (b'{"query_id": 42}', None, "42"),
    (b'{"sql": "SELECT 2", "query_id": "-77"}', "SELECT 2", "-77"),
])
def test_good_run_bodies_start_a_run(monkeypatch: pytest.MonkeyPatch, body: bytes,
                                     sql: str | None, qid: str | None) -> None:
    app, started = _live_app(monkeypatch)
    with _client(app) as client:
        r = client.post("/api/runs", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 200 and r.json()["ok"] is True
    assert [(run.sql, run.query_id) for run in started] == [(sql, qid)]


# ---------------------------------------------------------------- /api/info stays light

def test_info_uses_only_the_light_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _FakeSvc()
    with _client(_db_app(svc, monkeypatch)) as client:
        info = client.get("/api/info").json()
    assert svc.calls == ["server", "metrics"]
    assert info["db"] == {"database": "shop", "pg_major_version": 18,
                          "extensions": {"hypopg": "1.4.1"}, "size": "1234 MB",
                          "settings": {"work_mem": "4MB"}}
    assert "db_error" not in info


def test_info_reports_a_database_error(monkeypatch: pytest.MonkeyPatch) -> None:
    err = {"error_code": "DB_CONNECTION_ERROR", "message": "connection refused"}
    svc = _FakeSvc(server={"ok": False, "error": err})
    with _client(_db_app(svc, monkeypatch)) as client:
        info = client.get("/api/info").json()
    assert info["db_error"] == err and "db" not in info
    assert svc.calls == ["server"]  # no second query against a database that is not there


# ---------------------------------------------------------------- finished runs are capped

def test_finished_runs_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _live_app(monkeypatch)
    console = app.state.console
    cap = web_app.MAX_FINISHED_RUNS
    old = []
    for _ in range(cap + 15):
        run = new_run("SELECT 1", None)
        run.done = True
        console.runs[run.id] = run
        old.append(run.id)
    active = new_run("SELECT 2", None)  # still running: never dropped
    console.runs[active.id] = active
    with _client(app) as client:
        new_id = client.post("/api/runs", json={"sql": "SELECT 3"}).json()["id"]
    finished = [rid for rid, r in console.runs.items() if r.done and rid != new_id]
    assert len(finished) <= cap
    assert finished == old[-len(finished):]  # the oldest ones went first
    assert active.id in console.runs and new_id in console.runs


# ---------------------------------------------------------------- token redirect

def _guard_call(path: str, method: str = "GET", query: str = "token=t0k") -> tuple[int, dict[str, str], bool]:
    reached: list[bool] = []

    async def app(scope, receive, send) -> None:  # noqa: ANN001
        reached.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    guard = RequestGuard(app, bind_host="0.0.0.0", token="t0k")
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {"type": "http", "method": method, "path": path, "query_string": query.encode(),
             "headers": [(b"host", b"192.168.1.20:8765")]}
    asyncio.run(guard(scope, receive, send))
    start = sent[0]
    headers = {k.decode(): v.decode() for k, v in start.get("headers", [])}
    return start["status"], headers, bool(reached)


@pytest.mark.parametrize("path,expected", [
    ("//evil.example", "/evil.example"),
    ("///evil.example/x", "/evil.example/x"),
    ("/", "/"),
    ("/api/info", "/api/info"),
])
def test_token_redirect_never_leaves_the_console(path: str, expected: str) -> None:
    status, headers, reached = _guard_call(path)
    assert status == 303 and not reached
    assert headers["location"] == expected
    assert not headers["location"].startswith("//")


def test_token_redirect_keeps_other_query_parameters() -> None:
    status, headers, _ = _guard_call("/", query="token=t0k&x=1")
    assert status == 303 and headers["location"] == "/?x=1"


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_token_in_query_is_not_redirected_for_other_methods(method: str) -> None:
    """A 303 would turn POST /api/runs?token=... into a GET: serve it with the token instead."""
    status, headers, reached = _guard_call("/api/runs", method=method)
    assert status == 200 and reached and "location" not in headers


def test_head_is_redirected_like_get() -> None:
    status, _, reached = _guard_call("/", method="HEAD")
    assert status == 303 and not reached


def test_wrong_token_on_post_is_still_refused() -> None:
    status, _, reached = _guard_call("/api/runs", method="POST", query="token=nope")
    assert status == 401 and not reached


# ---------------------------------------------------------------- LiteLLM import off the loop

class _FakeMcp:
    async def list_tools(self) -> SimpleNamespace:
        return SimpleNamespace(tools=[SimpleNamespace(name="explain_query", description="",
                                                      inputSchema={"type": "object"})])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(content=[SimpleNamespace(text='{"ok": true}')], is_error=False)


def _submit_resp() -> SimpleNamespace:
    call = SimpleNamespace(id="s", function=SimpleNamespace(name="submit_diagnosis",
                                                            arguments=json.dumps(SUBMISSION)))
    msg = SimpleNamespace(content="", tool_calls=[call], reasoning_content="")
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def test_litellm_is_imported_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[str] = []

    async def acompletion(**kw: Any) -> SimpleNamespace:
        return _submit_resp()

    def fake_import() -> Any:
        threads.append(threading.current_thread().name)
        return SimpleNamespace(acompletion=acompletion)

    monkeypatch.setattr(web_live, "_import_litellm", fake_import)
    run = new_run("SELECT 1", None)

    async def scenario() -> str:
        await run_live(run, dsn="unused", spec=SPEC, runs_dir=None, session_factory=_FakeMcp)
        return threading.current_thread().name

    loop_thread = asyncio.run(scenario())
    assert threads and threads[0] != loop_thread
    assert run.events[-1]["type"] == "done" and run.events[-1]["stop_reason"] == "submitted"


def test_broken_litellm_install_still_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        raise ImportError("No module named 'litellm'")

    monkeypatch.setattr(web_live, "_import_litellm", broken)
    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=None, session_factory=_FakeMcp))
    done = run.events[-1]
    assert run.done and done["type"] == "done" and done["stop_reason"] == "error"
    assert "litellm" in done["error"]


# ---------------------------------------------------------------- trajectory index

def _write_log(path: Path, scenario: str) -> Path:
    recs = [{"type": "meta", "model_spec": {"name": "m"}, "profile": "A", "scenario": scenario},
            {"type": "submit", "args": SUBMISSION}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def test_index_skips_files_deleted_during_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keep = _write_log(tmp_path / "a.jsonl", "keep")
    index = TrajectoryIndex([tmp_path], None, samples_dir=None)
    real_files = index._files

    def files_with_a_ghost():  # noqa: ANN202
        yield tmp_path / "ghost.jsonl", "benchmark"  # listed by the scan, gone before stat()
        yield from real_files()

    monkeypatch.setattr(index, "_files", files_with_a_ghost)
    assert [t.scenario for t in index.list()] == ["keep"]
    keep.unlink()
    assert index.list() == []
    assert index._cache == {}  # deleted logs leave the cache


def test_events_of_a_deleted_log_is_none(tmp_path: Path) -> None:
    path = _write_log(tmp_path / "a.jsonl", "x")
    index = TrajectoryIndex([tmp_path], None, samples_dir=None)
    [info] = index.list()
    path.unlink()
    assert index.events_of(info) is None
    assert index.events(info.id) is None


def test_index_is_safe_under_concurrent_listing(tmp_path: Path) -> None:
    for i in range(30):
        _write_log(tmp_path / f"t{i:02d}.jsonl", f"s{i:02d}")
    index = TrajectoryIndex([tmp_path], None, samples_dir=None)
    errors: list[BaseException] = []
    results: list[int] = []

    def worker() -> None:
        try:
            for _ in range(5):
                results.append(len(index.list()))
        except BaseException as exc:  # pragma: no cover - the failure being tested for
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and set(results) == {30}


def test_opening_a_trajectory_scans_the_logs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_log(tmp_path / "trials" / "a.jsonl", "blind_001")
    app = create_app(WebConfig(dsn=None, spec=SPEC, benchmark_dirs=[tmp_path], runs_dir=None))
    index = app.state.console.index
    with _client(app) as client:
        tid = next(t["id"] for t in client.get("/api/trajectories").json()["items"]
                   if t["source"] == "benchmark")
        calls = {"n": 0}
        real = index.list

        def counting():  # noqa: ANN202
            calls["n"] += 1
            return real()

        monkeypatch.setattr(index, "list", counting)
        detail = client.get(f"/api/trajectories/{tid}").json()
        assert detail["info"]["id"] == tid and detail["events"]
        assert calls["n"] == 1


def test_trajectory_deleted_after_lookup_is_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_log(tmp_path / "trials" / "a.jsonl", "blind_001")
    app = create_app(WebConfig(dsn=None, spec=SPEC, benchmark_dirs=[tmp_path], runs_dir=None))
    index = app.state.console.index
    with _client(app) as client:
        tid = next(t["id"] for t in client.get("/api/trajectories").json()["items"]
                   if t["source"] == "benchmark")
        real_get = index.get

        def get_then_delete(t: str):  # noqa: ANN202
            info = real_get(t)
            path.unlink()
            return info

        monkeypatch.setattr(index, "get", get_then_delete)
        assert client.get(f"/api/trajectories/{tid}").status_code == 404


# ---------------------------------------------------------------- page (static checks)

HTML = (STATIC / "index.html").read_text(encoding="utf-8")

PROFILE_D_TOOLS = ["get_server_and_settings", "get_database_metrics", "list_tables_health",
                   "find_slow_queries", "parse_query_targets", "explain_query", "get_table_schema",
                   "get_table_indexes", "get_table_size_and_health", "get_table_column_stats",
                   "simulate_indexes", "check_query_equivalence", "compare_query_plans"]


def test_page_names_every_profile_d_tool_in_chinese() -> None:
    tool_map = HTML[HTML.index("const TOOL={"):HTML.index("};", HTML.index("const TOOL={"))]
    for name in PROFILE_D_TOOLS:
        assert f"{name}:'" in tool_map, name


def test_page_handles_stream_errors_and_failed_stops() -> None:
    assert "es.onerror=" in HTML
    assert "EventSource.CLOSED" in HTML
    assert "停止失败" in HTML
    assert ".catch(()=>{})" not in HTML  # no silently swallowed errors left


def test_page_has_paste_sample_and_data_egress_note() -> None:
    assert 'id="psample"' in HTML and "填入示例" in HTML
    assert "发送给模型服务商" in HTML


def test_page_refreshes_replay_list_and_keeps_selection() -> None:
    assert "loadTrajs().then(()=>{if(S.mode==='replay')renderList()})" in HTML
    assert "function defaultTraj()" in HTML


# ---------------------------------------------------------------- page logic, run in Node

NODE = shutil.which("node")


def _js_slice(start: str, end: str) -> str:
    i = HTML.index(start)
    return HTML[i:HTML.index(end, i)]


def _node(expr_js: str) -> Any:
    helpers = _js_slice("const esc=", "const S={")
    logic = _js_slice("function derive(", "function renderKpis(")
    plan = _js_slice("const MISMATCH_MIN_ROWS", "function runParse(")
    script = "\n".join([helpers, logic, plan, f"process.stdout.write(JSON.stringify({expr_js}));"])
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30, check=True)  # type: ignore[list-item]
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@needs_node
def test_reduction_signs() -> None:
    got = _node("[dpct(90),dpct(-147),dpct(0),dpct(null),dcls(5),dcls(-5),dcls(0)]")
    assert got == ["↓90.0%", "↑147.0%", "0.0%", "—", "good", "bad", ""]


@needs_node
def test_speed_wording_has_no_division_by_zero() -> None:
    got = _node("[speed(50,5),speed(5,10),speed(10,0),speed(0,10),speed(10,10.2),speed(null,3)]")
    assert got == ["快 10 倍", "慢 2 倍", "修复后耗时接近 0", "", "耗时基本不变", ""]


def _grade_events(reduction: float, base_ms: float, post_ms: float) -> str:
    grade = {"type": "grade", "status": "fail", "reduction_pct": reduction, "baseline_blocks": 100,
             "post_fix_blocks": 100 - reduction, "baseline_ms": base_ms, "post_fix_ms": post_ms,
             "equivalence_checks": []}
    return json.dumps([{"type": "start"}, {"type": "submit", "args": SUBMISSION}, grade])


@needs_node
def test_kpi_for_a_regression_shows_an_up_arrow() -> None:
    kp = _node(f"kpis(derive({_grade_events(-147.0, 10.0, 20.0)}))")
    cls, label, value = kp[0][:3]
    assert (cls, label, value) == ("bad", "读取块数", "↑147.0%")
    assert "慢 2 倍" in kp[1][3] and "快 0.5" not in kp[1][3]


@needs_node
def test_kpi_for_zero_reduction_is_neutral() -> None:
    kp = _node(f"kpis(derive({_grade_events(0.0, 10.0, 0.0)}))")
    assert kp[0][0] == "" and kp[0][2] == "0.0%"
    assert "Infinity" not in kp[1][3] and "接近 0" in kp[1][3]


@needs_node
def test_simulate_indexes_brief_for_a_cost_increase() -> None:
    step = {"kind": "tool", "name": "simulate_indexes",
            "output": {"ok": True, "cost_comparison": {"cost_reduction_pct": -12.5,
                                                       "any_hypothetical_index_used": True,
                                                       "total_proposed_index_bytes": 8192}}}
    assert "计划代价 ↑12.5%" in _node(f"brief({json.dumps(step)})")


@needs_node
def test_parse_plan_shows_join_and_sort_conditions() -> None:
    nodes = _node("parsePlan(JSON.stringify(SAMPLE_PLAN)).hottest_nodes.map(n=>n.conds)")
    flat = {k: v for conds in nodes for k, v in conds}
    assert flat["Hash Cond"] == "(o.customer_id = c.id)"
    assert "Join Filter" in flat and flat["Sort Key"] == "o.created_at DESC"
    merge = {"Plan": {"Node Type": "Merge Join", "Total Cost": 10, "Plan Rows": 5,
                      "Actual Total Time": 1.0, "Actual Rows": 5, "Actual Loops": 1,
                      "Merge Cond": "(a.id = b.a_id)"}}
    conds = _node(f"parsePlan({json.dumps(json.dumps(merge))}).hottest_nodes[0].conds")
    assert conds == [["Merge Cond", "(a.id = b.a_id)"]]


@needs_node
def test_parse_plan_ignores_small_row_mismatches() -> None:
    def plan(est: int, actual: int) -> str:
        return json.dumps(json.dumps({"Plan": {"Node Type": "Seq Scan", "Relation Name": "t",
                                               "Total Cost": 1, "Plan Rows": est,
                                               "Actual Total Time": 1.0, "Actual Rows": actual,
                                               "Actual Loops": 1}}))
    assert _node(f"parsePlan({plan(1, 50)}).row_estimation_mismatches.length") == 0
    assert _node(f"parsePlan({plan(10, 5000)}).row_estimation_mismatches.length") == 1
    assert _node("parsePlan(JSON.stringify(SAMPLE_PLAN)).row_estimation_mismatches.length") >= 1
