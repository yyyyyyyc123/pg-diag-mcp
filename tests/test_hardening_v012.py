"""Second security / robustness pass (v0.1.2): web console headers, child environment, cost limit,
partial run logs, body limits, shutdown, credential redaction, connect timeout, .env parsing,
row-lock SELECTs, the function denylist and the grader's least-privilege execution."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from starlette.testclient import TestClient

import pg_diag_mcp.bench.grader as grader
import pg_diag_mcp.web.app as web_app
import pg_diag_mcp.web.live as web_live
from pg_diag_mcp.bench.db_manager import ClonedDatabase
from pg_diag_mcp.bench.matrix import load_env_file
from pg_diag_mcp.bench.model_registry import get_model
from pg_diag_mcp.db import DEFAULT_CONNECT_TIMEOUT_S, connection_kwargs
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception, redact_secrets
from pg_diag_mcp.safety import (
    StatementKind,
    analyze_sql,
    ensure_explainable,
    ensure_read_only_select,
)
from pg_diag_mcp.tools.baseline import _ensure_baseline_read_only
from pg_diag_mcp.web.app import WebConfig, create_app
from pg_diag_mcp.web.export_demo import MARK, build
from pg_diag_mcp.web.guard import SECURITY_HEADERS, RequestGuard
from pg_diag_mcp.web.live import child_environment, new_run, run_live, server_command
from pg_diag_mcp.web.trajectory import TrajectoryIndex

SPEC = get_model("deepseek-flash-think")
SUBMISSION = {"root_cause": "suboptimal_join_or_subquery", "fix_type": "rewrite",
              "statements": ["SELECT 1"], "rationale": "测试"}
EXPECTED_HEADERS = {k.decode(): v.decode() for k, v in SECURITY_HEADERS}


def _client(app: Any, **kw: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8765", **kw)


# ================================================================= 1. web console

# ---------------------------------------------------------------- security headers

def test_security_headers_cover_clickjacking_sniffing_and_referrer() -> None:
    assert EXPECTED_HEADERS == {
        "x-frame-options": "DENY",
        "content-security-policy": (
            "default-src 'self'; script-src 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
            "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
        "x-content-type-options": "nosniff",
        "referrer-policy": "no-referrer",
    }


def _assert_secured(headers: Any) -> None:
    for name, value in EXPECTED_HEADERS.items():
        assert headers.get(name) == value, (name, headers.get(name))


@pytest.mark.parametrize("path", ["/", "/api/info", "/api/trajectories", "/api/nope"])
def test_every_console_response_carries_the_security_headers(path: str) -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC, runs_dir=None))
    with _client(app) as client:
        _assert_secured(client.get(path).headers)


def test_refusals_carry_the_security_headers_too() -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC, runs_dir=None))
    with _client(app) as client:
        bad_host = client.get("/", headers={"host": "evil.example"})
        cross_site = client.post("/api/runs", json={}, headers={"origin": "https://evil.example"})
    assert bad_host.status_code == 421 and cross_site.status_code == 403
    _assert_secured(bad_host.headers)
    _assert_secured(cross_site.headers)


def _raw_guard(app_headers: list[tuple[bytes, bytes]], *, token: str | None = None,
               query: str = "") -> tuple[int, list[tuple[bytes, bytes]]]:
    async def app(scope, receive, send) -> None:  # noqa: ANN001
        await send({"type": "http.response.start", "status": 200, "headers": app_headers})
        await send({"type": "http.response.body", "body": b""})

    guard = RequestGuard(app, bind_host="127.0.0.1", token=token)
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {"type": "http", "method": "GET", "path": "/", "query_string": query.encode(),
             "headers": [(b"host", b"127.0.0.1:8765")]}
    asyncio.run(guard(scope, receive, send))
    return sent[0]["status"], list(sent[0]["headers"])


def test_token_redirect_and_401_carry_the_security_headers() -> None:
    status, headers = _raw_guard([], token="t0k", query="token=t0k")
    assert status == 303
    _assert_secured({k.decode(): v.decode() for k, v in headers})
    status, headers = _raw_guard([], token="t0k")
    assert status == 401
    _assert_secured({k.decode(): v.decode() for k, v in headers})


def test_app_cannot_weaken_the_security_headers() -> None:
    status, headers = _raw_guard([(b"X-Frame-Options", b"ALLOWALL"), (b"content-type", b"text/plain")])
    assert status == 200
    frame = [v for k, v in headers if k.lower() == b"x-frame-options"]
    assert frame == [b"DENY"]  # replaced, not duplicated
    assert (b"content-type", b"text/plain") in headers


# ---------------------------------------------------------------- child process environment

SECRETS = {
    "DEEPSEEK_API_KEY": "sk-ds", "ANTHROPIC_API_KEY": "sk-ant", "OPENAI_API_KEY": "sk-oa",
    "GEMINI_API_KEY": "g", "AWS_SECRET_ACCESS_KEY": "aws", "GITHUB_TOKEN": "gh",
    # The benchmark's superuser DSNs look like PG variables but are not libpq's.
    "PG_BENCH_ADMIN_DSN": "postgresql://postgres:adminpw@h/postgres",
    "PG_BENCH_APP_DSN": "postgresql://bench_app:apppw@h/x",
    "pg_lowercase": "x",
}
NEEDED = {
    "PATH": "/usr/bin", "HOME": "/home/u", "LANG": "zh_CN.UTF-8", "LC_ALL": "C.UTF-8",
    "LC_CTYPE": "UTF-8", "SSL_CERT_FILE": "/etc/ssl/cert.pem", "PGPASSFILE": "/home/u/.pgpass",
    "PGSSLMODE": "verify-full", "PGSSLROOTCERT": "/ca.pem", "PG_DIAG_STATEMENT_TIMEOUT_MS": "5000",
    "TMPDIR": "/tmp", "SYSTEMROOT": "C:\\Windows",
}


def test_child_environment_keeps_only_what_the_server_needs() -> None:
    env = child_environment({**SECRETS, **NEEDED})
    assert env == NEEDED


def test_server_command_passes_no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {**SECRETS, **NEEDED}.items():
        monkeypatch.setenv(k, v)
    _, args, env = server_command("postgresql://ro@db/x")
    assert not set(SECRETS) & set(env)
    assert env["PG_DIAG_DSN"] == "postgresql://ro@db/x" and env["PG_DIAG_ABLATION_PROFILE"] == "A"
    assert env["PATH"] == "/usr/bin" and env["PGSSLMODE"] == "verify-full"
    assert "postgresql://ro@db/x" not in args  # the DSN stays out of argv


# ---------------------------------------------------------------- fake model / tools

def _resp(*, tool: str | None = None, args: dict[str, Any] | None = None,
          prompt_tokens: int = 1) -> SimpleNamespace:
    calls = []
    if tool is not None:
        calls = [SimpleNamespace(id=f"c-{tool}", function=SimpleNamespace(
            name=tool, arguments=json.dumps(args or {})))]
    msg = SimpleNamespace(content="", tool_calls=calls, reasoning_content="")
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=1, prompt_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class _FakeMcp:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def list_tools(self) -> SimpleNamespace:
        return SimpleNamespace(tools=[SimpleNamespace(name="explain_query", description="",
                                                      inputSchema={"type": "object"})])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
        self.calls.append(name)
        return SimpleNamespace(content=[SimpleNamespace(text='{"ok": true}')], is_error=False)


def _logs(runs_dir: Path) -> list[list[dict[str, Any]]]:
    return [[json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            for p in sorted(runs_dir.glob("*.jsonl"))]


# ---------------------------------------------------------------- cost limit

def test_cost_limit_stops_a_run_and_the_log_says_so(tmp_path: Path) -> None:
    calls = 0

    async def expensive(**kw: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return _resp(tool="explain_query", args={"sql": "SELECT 1"}, prompt_tokens=2_000_000)

    one_step = SPEC.price.cost(web_live.usage_from_response(_resp(prompt_tokens=2_000_000)))
    assert one_step > 0
    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path, max_steps=10,
                         cost_limit_usd=one_step * 1.5, completion_fn=expensive,
                         session_factory=_FakeMcp))
    done = run.events[-1]
    assert done["type"] == "done" and done["stop_reason"] == "cost_limit"
    assert calls == 1  # the second request would have crossed the limit
    [log] = _logs(tmp_path)
    assert log[0]["type"] == "meta" and log[0]["status"] == "cost_limit"


def test_without_a_limit_the_run_continues(tmp_path: Path) -> None:
    calls = 0

    async def completion(**kw: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls < 3:
            return _resp(tool="explain_query", args={"sql": "SELECT 1"}, prompt_tokens=2_000_000)
        return _resp(tool="submit_diagnosis", args=SUBMISSION)

    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=None, max_steps=10,
                         cost_limit_usd=None, completion_fn=completion, session_factory=_FakeMcp))
    assert run.events[-1]["stop_reason"] == "submitted" and calls == 3


def test_console_passes_its_cost_limit_to_every_run(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def fake_run(run, **kw: Any) -> None:
        seen.append(kw.get("cost_limit_usd"))
        await run.finish()

    monkeypatch.setattr(web_app, "run_live", fake_run)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None, max_cost_usd=0.2))
    with _client(app) as client:
        assert client.post("/api/runs", json={"sql": "SELECT 1"}).status_code == 200
        assert client.get("/api/info").json()["max_cost_usd"] == 0.2
    assert seen == [0.2]
    assert WebConfig(dsn=None, spec=SPEC).max_cost_usd == 0.50


def _main_cfg(argv: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    import uvicorn

    import pg_diag_mcp.web.__main__ as web_main

    captured: list[Any] = []
    monkeypatch.chdir(tmp_path)  # no ./.env or ./results here
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(web_app, "create_app", lambda cfg: captured.append(cfg) or object())
    web_main.main(argv)
    return captured[0]


def test_max_cost_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import pg_diag_mcp.web.__main__ as web_main

    assert web_main.build_parser().parse_args([]).max_cost_usd == 0.50
    assert web_main.DEFAULT_MAX_COST_USD == web_app.DEFAULT_MAX_COST_USD
    assert _main_cfg([], monkeypatch, tmp_path).max_cost_usd == 0.50
    assert _main_cfg(["--max-cost-usd", "2.5"], monkeypatch, tmp_path).max_cost_usd == 2.5
    assert _main_cfg(["--max-cost-usd", "0"], monkeypatch, tmp_path).max_cost_usd is None
    for bad in ("-1", "nan"):
        with pytest.raises(SystemExit):
            web_main.main(["--max-cost-usd", bad])


# ---------------------------------------------------------------- failed / cancelled runs are kept

def test_run_failing_midway_is_saved_with_status_error(tmp_path: Path) -> None:
    calls = 0

    async def flaky(**kw: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _resp(tool="explain_query", args={"sql": "SELECT 1"}, prompt_tokens=1000)
        raise RuntimeError("upstream 502")

    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path,
                         completion_fn=flaky, session_factory=_FakeMcp))
    done = run.events[-1]
    assert done["stop_reason"] == "error" and "upstream 502" in done["error"]
    assert done["cost_usd"] and done["cost_usd"] > 0  # what the first step cost
    [log] = _logs(tmp_path)
    assert log[0]["status"] == "error" and log[0]["cost_usd"] == done["cost_usd"]
    assert [r["type"] for r in log[1:]] == ["model", "tool", "harness"]
    assert "upstream 502" in log[-1]["content"]
    # The replay list shows it, and it converts like any other log.
    index = TrajectoryIndex([], tmp_path, samples_dir=None)
    [info] = index.list()
    assert info.status == "error" and info.steps == 1 and info.tool_calls == 1
    kinds = [e["type"] for e in index.events_of(info)]
    assert kinds == ["start", "model", "tool", "note"]


def test_cancelled_run_is_saved_with_status_cancelled(tmp_path: Path) -> None:
    async def scenario() -> Any:
        gate = asyncio.Event()
        calls = 0

        async def slow(**kw: Any) -> SimpleNamespace:
            nonlocal calls
            calls += 1
            if calls == 1:
                return _resp(tool="explain_query", args={"sql": "SELECT 1"})
            gate.set()
            await asyncio.sleep(3600)
            raise AssertionError("not reached")

        run = new_run("SELECT 1", None)
        run.task = asyncio.create_task(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path,
                                                completion_fn=slow, session_factory=_FakeMcp))
        await gate.wait()
        run.task.cancel()
        await run.task
        return run

    run = asyncio.run(scenario())
    assert run.done and run.events[-1]["stop_reason"] == "cancelled"
    [log] = _logs(tmp_path)
    assert log[0]["status"] == "cancelled"
    assert [r["type"] for r in log[1:]] == ["model", "tool", "harness"]


def test_run_error_text_is_redacted(tmp_path: Path) -> None:
    async def leaky(**kw: Any) -> SimpleNamespace:
        raise RuntimeError("could not reach postgresql://ro:leakedpw@db/x")

    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=None,
                         completion_fn=leaky, session_factory=_FakeMcp))
    assert "leakedpw" not in json.dumps(run.events)


def test_run_failing_before_any_model_call_saves_nothing(tmp_path: Path) -> None:
    async def broken(**kw: Any) -> SimpleNamespace:
        raise RuntimeError("bad key")

    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path,
                         completion_fn=broken, session_factory=_FakeMcp))
    assert run.events[-1]["stop_reason"] == "error"
    assert list(tmp_path.glob("*.jsonl")) == []


def test_unwritable_runs_dir_still_ends_the_run(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")

    async def submit(**kw: Any) -> SimpleNamespace:
        return _resp(tool="submit_diagnosis", args=SUBMISSION)

    run = new_run("SELECT 1", None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=blocker / "runs",
                         completion_fn=submit, session_factory=_FakeMcp))
    assert run.done and run.events[-1]["stop_reason"] == "submitted"


# ---------------------------------------------------------------- request body limit

def _live_app(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    started: list[Any] = []

    async def no_run(run, **kw: Any) -> None:
        started.append(run)
        await run.finish()

    monkeypatch.setattr(web_app, "run_live", no_run)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    return create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None)), started


def test_oversized_run_body_is_413(monkeypatch: pytest.MonkeyPatch) -> None:
    app, started = _live_app(monkeypatch)
    big = json.dumps({"sql": "SELECT 1 -- " + "x" * web_app.MAX_RUN_BODY_BYTES}).encode()
    with _client(app) as client:
        r = client.post("/api/runs", content=big, headers={"content-type": "application/json"})
        assert r.status_code == 413 and r.json()["ok"] is False
        ok = client.post("/api/runs", json={"sql": "SELECT 1"})
        assert ok.status_code == 200
    assert len(started) == 1


class _StreamingRequest:
    """Request whose body arrives in chunks, with no (or a false) Content-Length."""

    def __init__(self, chunks: list[bytes], content_length: str | None = None) -> None:
        self.headers = {} if content_length is None else {"content-length": content_length}
        self._chunks = chunks
        self.read = 0

    async def stream(self):  # noqa: ANN201
        for c in self._chunks:
            self.read += 1
            yield c


def test_body_reader_stops_at_the_limit_without_content_length() -> None:
    req = _StreamingRequest([b"a" * 1000] * 100)
    assert asyncio.run(web_app._read_body(req, 4096)) is None
    assert req.read == 5  # stopped reading as soon as the limit was crossed
    small = _StreamingRequest([b'{"sql":', b' "SELECT 1"}'])
    assert asyncio.run(web_app._read_body(small, 4096)) == b'{"sql": "SELECT 1"}'


def test_body_reader_trusts_a_large_content_length_and_reads_nothing() -> None:
    req = _StreamingRequest([b"x"], content_length=str(10**9))
    assert asyncio.run(web_app._read_body(req, 4096)) is None and req.read == 0
    lying = _StreamingRequest([b"a" * 5000], content_length="10")
    assert asyncio.run(web_app._read_body(lying, 4096)) is None


# ---------------------------------------------------------------- slow-query timeout

class _SlowSvc:
    def find_slow_queries(self, sort_by: str, page_size: int) -> dict[str, Any]:
        import time

        time.sleep(1.0)
        return {"ok": True, "queries": []}

    def close(self) -> None:
        pass


def test_slow_queries_times_out_with_504(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_app, "SLOW_QUERIES_TIMEOUT_S", 0.05)
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None))
    app.state.console._svc = _SlowSvc()
    with _client(app) as client:
        r = client.get("/api/slow-queries")
    assert r.status_code == 504
    body = r.json()
    assert body["ok"] is False and isinstance(body["error"], str) and "秒" in body["error"]


# ---------------------------------------------------------------- graceful shutdown

def test_shutdown_cancels_and_awaits_live_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    closed: list[str] = []
    entered = []

    async def blocking_run(run, **kw: Any) -> None:
        entered.append(run.id)
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0)  # cleanup that needs the loop: the MCP process shutting down
            closed.append(run.id)
        await run.finish()

    monkeypatch.setattr(web_app, "run_live", blocking_run)

    class _Svc:
        def close(self) -> None:
            closed.append("pool")

    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None))
    console = app.state.console
    console._svc = _Svc()
    with _client(app) as client:
        rid = client.post("/api/runs", json={"sql": "SELECT 1"}).json()["id"]
        for _ in range(100):
            if entered:
                break
            client.get("/api/trajectories")  # let the task start
    run = console.runs[rid]
    assert run.task is not None and run.task.done()
    assert closed == [rid, "pool"]  # the run finished its cleanup before the pool closed
    assert run.done
    assert not hasattr(console, "close")


# ---------------------------------------------------------------- demo export

def test_demo_json_cannot_break_out_of_its_script_element() -> None:
    nasty = "</script><script>alert(1)</script> <!-- <script> x"
    info = SimpleNamespace(id="t1", public=lambda: {"id": "t1", "label": nasty})
    index = SimpleNamespace(events=lambda tid: [{"type": "note", "content": nasty}])
    html = build(index, [info])
    start = html.index('<script type="application/json" id="demo">') + len(
        '<script type="application/json" id="demo">')
    data = html[start:html.index("</script>", start)]
    assert "</" not in data and "<!--" not in data
    payload = json.loads(data)  # still valid JSON
    assert payload["items"][0]["label"] == nasty
    assert payload["events"]["t1"][0]["content"] == nasty
    assert MARK not in html


# ================================================================= 2. credentials, pool, .env

@pytest.mark.parametrize("text,secret", [
    ("connection to postgresql://mcp:s3cr3t@127.0.0.1:54329/db failed", "s3cr3t"),
    ("postgres://u:p@ss@host/db", "p@ss"),
    ("postgresql://u:pw%40x@h:5432/d?sslmode=require", "pw%40x"),
    ("host=db user=ro password=hunter2 dbname=x", "hunter2"),
    ("host=db password='two words' dbname=x", "two words"),
    ("dsn: postgresql://h/db?user=u&password=qs-secret&sslmode=require", "qs-secret"),
    ("PASSWORD = \"quoted pw\"", "quoted pw"),
])
def test_redact_secrets_removes_passwords(text: str, secret: str) -> None:
    out = redact_secrets(text)
    assert secret not in out and "***" in out


@pytest.mark.parametrize("text", [
    "postgres://u@host/db", "Seq Scan on orders (cost=0.00..1.00)", "no password here",
    "https://example.com/a/b:c@d",
])
def test_redact_secrets_leaves_other_text_alone(text: str) -> None:
    assert redact_secrets(text) == text


def test_mapped_connection_errors_never_carry_the_password() -> None:
    exc = psycopg.OperationalError(
        'connection to server at "db" failed: postgresql://ro:topsecret@db:5432/x password=alsosecret')
    err = map_pg_exception(exc)
    payload = json.dumps(err.to_dict())
    assert err.error_code == ErrorCode.DB_CONNECTION_ERROR
    assert "topsecret" not in payload and "alsosecret" not in payload
    assert "topsecret" not in str(err)


def test_already_structured_errors_are_redacted_too() -> None:
    err = DiagnosticToolError(
        error_code=ErrorCode.DB_EXECUTION_ERROR, message="failed for postgresql://a:pw1@h/d",
        hint="retry with password=pw2", next_action="ok", details={"dsn": "postgresql://a:pw3@h/d",
                                                                   "list": ["password=pw4"]})
    out = json.dumps(map_pg_exception(err).to_dict())
    for pw in ("pw1", "pw2", "pw3", "pw4"):
        assert pw not in out


def test_unexpected_errors_are_redacted() -> None:
    out = map_pg_exception(RuntimeError("boom postgresql://a:pw5@h/d")).to_dict()
    assert "pw5" not in json.dumps(out)


@pytest.mark.parametrize("dsn,env,expected", [
    ("postgresql://u:p@h/db", {}, {"connect_timeout": DEFAULT_CONNECT_TIMEOUT_S}),
    ("host=h dbname=db", {}, {"connect_timeout": DEFAULT_CONNECT_TIMEOUT_S}),
    ("postgresql://u:p@h/db?connect_timeout=30", {}, {}),
    ("host=h connect_timeout=2", {}, {}),
    ("postgresql://u:p@h/db", {"PGCONNECT_TIMEOUT": "9"}, {}),
])
def test_pool_connect_timeout_default(dsn: str, env: dict[str, str], expected: dict[str, Any]) -> None:
    assert connection_kwargs(dsn, env) == expected
    assert DEFAULT_CONNECT_TIMEOUT_S == 5


def test_pool_is_created_with_the_connect_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import pg_diag_mcp.db as db_mod
    from pg_diag_mcp.config import ServerConfig

    seen: dict[str, Any] = {}

    class _Pool:
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)

    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    monkeypatch.setattr(db_mod, "ConnectionPool", _Pool)
    db_mod.DatabaseManager(ServerConfig(dsn="postgresql://ro:pw@10.255.255.1/x"))._ensure_pool()
    assert seen["kwargs"]["connect_timeout"] == 5
    assert seen["kwargs"]["autocommit"] is True and seen["kwargs"]["prepare_threshold"] is None


@pytest.mark.parametrize("line,expected", [
    ("K=plain", "plain"),
    ("K = spaced ", "spaced"),
    ('K="double quoted"', "double quoted"),
    ("K='single quoted'", "single quoted"),
    ("K=p@ss\"word'", "p@ss\"word'"),           # unmatched quotes are part of the value
    ("K=\"keeps 'inner' quotes\"", "keeps 'inner' quotes"),
    ('K="a"b"', 'a"b'),
    ("K=value # trailing comment", "value"),
    ("K=pa#ss", "pa#ss"),                         # a '#' inside a word is not a comment
    ('K="has # hash" # and a comment', "has # hash"),
    ("K='x' #c", "x"),
    ('K="unterminated', '"unterminated'),
    ("export K=exported # c", "exported"),
    ("K=", ""),
])
def test_load_env_file_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str,
                              expected: str) -> None:
    monkeypatch.delenv("K", raising=False)
    path = tmp_path / ".env"
    path.write_text(f"# comment\n\n{line}\n", encoding="utf-8")
    assert load_env_file(path) == ["K"]
    import os

    assert os.environ["K"] == expected


def test_load_env_file_never_overrides_the_environment(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K", "from-shell")
    path = tmp_path / ".env"
    path.write_text("K=from-file\n", encoding="utf-8")
    assert load_env_file(path) == []
    import os

    assert os.environ["K"] == "from-shell"


# ================================================================= 3. SQL guard and grader

ROW_LOCKS = [
    "SELECT * FROM orders WHERE id = 1 FOR UPDATE",
    "SELECT * FROM orders FOR NO KEY UPDATE SKIP LOCKED",
    "SELECT * FROM orders FOR SHARE OF orders NOWAIT",
    "SELECT * FROM orders FOR KEY SHARE",
    "WITH c AS (SELECT * FROM orders FOR UPDATE) SELECT count(*) FROM c",
    "SELECT * FROM (SELECT id FROM orders FOR UPDATE) s",
    "SELECT id FROM orders WHERE id IN (SELECT id FROM orders FOR UPDATE)",
]


@pytest.mark.parametrize("sql", ROW_LOCKS)
def test_row_locking_selects_are_not_reads(sql: str) -> None:
    analyzed = analyze_sql(sql)
    assert analyzed.kind == StatementKind.WRITE_DML
    with pytest.raises(DiagnosticToolError) as exc:
        ensure_read_only_select(analyzed, "compare_queries")
    assert exc.value.error_code == ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE
    ensure_explainable(analyzed)  # a plan (no ANALYZE) takes no row lock: still allowed


@pytest.mark.parametrize("sql", ROW_LOCKS[:2])
def test_execute_sql_refuses_row_locks(sql: str) -> None:
    for text in (sql, f"EXPLAIN ANALYZE {sql}"):
        with pytest.raises(DiagnosticToolError):
            _ensure_baseline_read_only(text)


def test_select_mentioning_update_in_names_stays_a_read() -> None:
    assert analyze_sql("SELECT last_update, for_share FROM t ORDER BY last_update").kind == StatementKind.READ


@pytest.mark.parametrize("call", [
    "table_to_xml('orders', true, false, '')",
    "table_to_xmlschema('orders', true, false, '')",
    "table_to_xml_and_xmlschema('orders'::regclass, true, false, '')",
    "brin_summarize_new_values('idx_brin')",
    "brin_summarize_range('idx_brin', 0)",
    "brin_desummarize_range('idx_brin', 0)",
    "gin_clean_pending_list('idx_gin')",
    "hypopg_hide_index('orders_pkey'::regclass)",
    "public.HYPOPG_HIDE_INDEX(12345)",
])
def test_new_denylist_functions_are_blocked(call: str) -> None:
    with pytest.raises(DiagnosticToolError) as exc:
        analyze_sql(f"SELECT {call}")
    assert exc.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION


@pytest.mark.parametrize("sql", [
    "SELECT * FROM hypopg_create_index('CREATE INDEX ON orders (customer_id)')",
    "SELECT * FROM hypopg_list_indexes",
    "SELECT hypopg_reset()",
    "SELECT hypopg_drop_index(1)",
    "SELECT query_to_xml IS NULL FROM t",  # a column, not a call
])
def test_profile_e_hypopg_functions_stay_allowed(sql: str) -> None:
    assert analyze_sql(sql).kind == StatementKind.READ


# ---------------------------------------------------------------- grader: fake database

CLONE = ClonedDatabase(db_name="trial_x", template_db="bench_template",
                       admin_dsn="postgresql://admin:adminpw@h/trial_x",
                       readonly_dsn="postgresql://ro:ropw@h/trial_x")
PLAN = {"Plan": {"Node Type": "Seq Scan", "Shared Hit Blocks": 7, "Shared Read Blocks": 3,
                 "Actual Rows": 1, "Actual Loops": 1}, "Execution Time": 1.5}


class _Cur:
    def __init__(self, db: _FakeDb) -> None:
        self.db = db
        self._rows: list[Any] = []

    def __enter__(self) -> _Cur:
        return self

    def __exit__(self, *a: Any) -> None:
        pass

    def execute(self, sql: Any, params: Any = None) -> None:
        text = str(sql)
        self.db.log.append((self.db.current, text, params))
        if text.startswith("EXPLAIN"):
            self._rows = [[[PLAN]]]
        elif "pg_file_settings" in text:
            self._rows = [["1.1"]]
        elif "FROM pg_settings" in text and "setting, unit, vartype" in text:
            name = params[0]
            self._rows = [[self.db.settings.get(name, "1"), None, "real"]]
        elif "set_config" in text:
            self.db.settings[params[0]] = params[1]
            self._rows = [[params[1]]]
        elif "quote_ident(n.nspname)" in text:
            self._rows = [["public.customers"], ["public.orders"]]
        elif "relkind = 'i'" in text:
            self._rows = [[o] for o in self.db.index_oids]
        elif "pg_relation_size" in text:
            self._rows = [[8192]]
        elif text.startswith("CREATE INDEX"):
            self.db.index_oids.add(max(self.db.index_oids | {100}) + 1)
            self._rows = []
        else:
            self._rows = []

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _Conn:
    def __init__(self, db: _FakeDb, dsn: str) -> None:
        self.db = db
        self.dsn = dsn
        self.adapters = SimpleNamespace(register_dumper=lambda *a: None)
        self.prepare_threshold: Any = 5

    def __enter__(self) -> _Conn:
        self.db.current = self.dsn
        return self

    def __exit__(self, *a: Any) -> None:
        pass

    def cursor(self) -> _Cur:
        return _Cur(self.db)

    def transaction(self) -> Any:
        import contextlib

        return contextlib.nullcontext()


class _FakeDb:
    def __init__(self) -> None:
        self.log: list[tuple[str, str, Any]] = []
        self.connects: list[str] = []
        self.current = ""
        self.settings: dict[str, str] = {}
        self.index_oids: set[int] = {10, 11}

    def connect(self, dsn: str, **kw: Any) -> _Conn:
        self.connects.append(dsn)
        return _Conn(self, dsn)

    def statements(self, dsn: str) -> list[str]:
        return [sql for who, sql, _ in self.log if who == dsn]


@pytest.fixture
def fake_db(monkeypatch: pytest.MonkeyPatch) -> _FakeDb:
    db = _FakeDb()
    monkeypatch.setattr(grader.psycopg, "connect", db.connect)
    return db


def test_measured_query_runs_as_the_read_only_role(fake_db: _FakeDb) -> None:
    out = grader.measure_query(CLONE, "SELECT * FROM orders WHERE id = $1", [1])
    assert out["total_blocks"] == 10
    assert set(fake_db.connects) == {CLONE.readonly_dsn}  # the superuser runs nothing
    assert any(s.startswith("EXPLAIN (ANALYZE") for s in fake_db.statements(CLONE.readonly_dsn))


def test_timed_query_runs_as_the_read_only_role(fake_db: _FakeDb) -> None:
    grader.time_query(CLONE, "SELECT 1", [], runs=2)
    assert set(fake_db.connects) == {CLONE.readonly_dsn}


def test_config_values_are_applied_on_the_read_only_connection(fake_db: _FakeDb) -> None:
    actions = [grader.parse_config_statement("SET random_page_cost = 1.1")]
    out = grader.measure_query(CLONE, "SELECT 1", [], config=actions)
    assert set(fake_db.connects) == {CLONE.readonly_dsn}
    assert out["session_settings"] == {"random_page_cost": "1.1"}


def test_reset_is_resolved_by_the_admin_without_model_sql(fake_db: _FakeDb) -> None:
    """pg_file_settings is superuser-only: RESET's server value is read as the admin, then set
    on the read-only connection. The admin connection runs only catalog reads."""
    actions = [grader.parse_config_statement("RESET random_page_cost")]
    grader.measure_query(CLONE, "SELECT * FROM orders", [], config=actions)
    admin = fake_db.statements(CLONE.admin_dsn)
    assert admin and all("pg_file_settings" in s or "pg_settings" in s for s in admin)
    ro = fake_db.statements(CLONE.readonly_dsn)
    assert any("set_config" in s for s in ro) and any("orders" in s for s in ro)
    assert not any("orders" in s for s in admin)


def test_resolve_config_actions_needs_no_connection_for_explicit_values(fake_db: _FakeDb) -> None:
    actions = [grader.ConfigAction("work_mem", "64MB")]
    assert grader.resolve_config_actions(CLONE, actions) == actions
    assert fake_db.connects == []


def test_index_fix_runs_under_a_statement_timeout(fake_db: _FakeDb, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grader, "restore_stats_file", lambda *a, **kw: None)
    scenario = SimpleNamespace(stats_file=None)
    out = grader._apply_index_fix(CLONE, scenario, ["CREATE INDEX ON orders (customer_id)"])
    stmts = fake_db.statements(CLONE.admin_dsn)
    assert stmts[0] == f"SET statement_timeout = '{grader.FIX_STATEMENT_TIMEOUT}'"
    assert any(s.startswith("CREATE INDEX") for s in stmts)
    assert out["new_index_count"] == 1
    assert grader.FIX_STATEMENT_TIMEOUT == "300s"


@pytest.mark.parametrize("statement,expected", [
    ("VACUUM", "VACUUM public.customers, public.orders"),
    ("VACUUM (FREEZE)", "VACUUM (FREEZE) public.customers, public.orders"),
    ("VACUUM VERBOSE", "VACUUM public.customers, public.orders"),
    ("VACUUM orders", "VACUUM orders"),
])
def test_maintenance_fix_never_vacuums_the_catalogs(fake_db: _FakeDb, statement: str,
                                                    expected: str) -> None:
    import pg_diag_mcp.bench.grader as g

    if statement == "VACUUM orders":
        # _assert_user_relations resolves the name first: answer like a user table.
        def resolve(self: _Cur, sql: Any, params: Any = None) -> None:
            self.db.log.append((self.db.current, str(sql), params))
            self._rows = [["public", False, "r"]] if "to_regclass" in str(sql) else []
        orig = _Cur.execute
        _Cur.execute = resolve  # type: ignore[method-assign]
        try:
            out = g._apply_maintenance_fix(CLONE, SimpleNamespace(), [statement])
        finally:
            _Cur.execute = orig  # type: ignore[method-assign]
    else:
        out = g._apply_maintenance_fix(CLONE, SimpleNamespace(), [statement])
    stmts = fake_db.statements(CLONE.admin_dsn)
    assert f"SET statement_timeout = '{g.FIX_STATEMENT_TIMEOUT}'" in stmts
    vacuums = [s for s in stmts if s.startswith("VACUUM")]
    assert vacuums == [expected]
    assert out["executed"] == [g.parse_maintenance_statement(statement).sql]
    assert not re.search(r"\bpg_(catalog|toast)\b", vacuums[0])


def test_vacuum_user_table_query_excludes_system_schemas(fake_db: _FakeDb) -> None:
    with fake_db.connect(CLONE.admin_dsn) as conn, conn.cursor() as cur:
        grader._vacuum_user_tables(cur, "VACUUM")
    query = fake_db.log[-1][1]
    for needle in ("relisshared", "pg_catalog", "information_schema", "pg\\_toast%", "pg\\_temp%",
                   "relkind IN ('r', 'm')"):
        assert needle in query, needle


def test_vacuum_without_user_tables_is_a_grading_error(fake_db: _FakeDb) -> None:
    def empty(self: _Cur, sql: Any, params: Any = None) -> None:
        self._rows = []

    orig = _Cur.execute
    _Cur.execute = empty  # type: ignore[method-assign]
    try:
        with fake_db.connect(CLONE.admin_dsn) as conn, conn.cursor() as cur:
            with pytest.raises(grader.GradingError):
                grader._vacuum_user_tables(cur, "VACUUM")
    finally:
        _Cur.execute = orig  # type: ignore[method-assign]


# ================================================================= 4. CI

def test_ci_uses_node24_action_versions() -> None:
    ci = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml").read_text()
    uses = re.findall(r"uses:\s*(\S+)", ci)
    assert "actions/checkout@v7" in uses and "actions/setup-node@v7" in uses
    assert any(re.fullmatch(r"astral-sh/setup-uv@v\d+\.\d+\.\d+", u) for u in uses)
    assert not any(u.endswith("@v4") or u == "astral-sh/setup-uv@v6" for u in uses)
