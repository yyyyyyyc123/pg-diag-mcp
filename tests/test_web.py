"""Web console: trajectory conversion, the live event stream (scripted model, fake MCP session),
and the HTTP API. No database, no provider, no network."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient

from pg_diag_mcp.bench.model_registry import get_model
from pg_diag_mcp.web.app import WebConfig, create_app
from pg_diag_mcp.web.export_demo import MARK, build, pick, slim_record
from pg_diag_mcp.web.live import build_user_prompt, new_run, run_live
from pg_diag_mcp.web.trajectory import SAMPLES_DIR, TrajectoryIndex, convert_log

SPEC = get_model("deepseek-flash-think")
SUBMISSION = {"root_cause": "suboptimal_join_or_subquery", "fix_type": "rewrite",
              "statements": ["SELECT 1"], "rationale": "测试"}


def _client(app: Any, port: int = 8765, **kw: Any) -> TestClient:
    """The console accepts only loopback Host names (see web/guard.py), so not 'testserver'."""
    return TestClient(app, base_url=f"http://127.0.0.1:{port}", **kw)


def _call(cid: str, name: str, args: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _resp(*calls: SimpleNamespace, content: str = "", reasoning: str = "") -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=list(calls) or None, reasoning_content=reasoning)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _script(*responses: SimpleNamespace):
    queue = list(responses)

    async def completion(**kw: Any) -> SimpleNamespace:
        return queue.pop(0)

    return completion


class _FakeMcp:
    """Shaped like mcp.ClientSession: list_tools() and call_tool()."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> SimpleNamespace:
        tool = SimpleNamespace(name="explain_query", description="", inputSchema={"type": "object"})
        return SimpleNamespace(tools=[tool])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
        self.calls.append((name, arguments))
        if arguments.get("sql") == "bad":
            body = {"ok": False, "error": {"error_code": "INVALID_INPUT", "message": "no", "hint": "h"}}
        else:
            body = {"ok": True, "plan": {"summary_metrics": {"mode": "generic", "total_cost": 1.0}}}
        return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(body))], is_error=False)


def _run(tmp_path: Path, completion, fake: _FakeMcp, sql: str | None = "SELECT 1"):
    run = new_run(sql, None)
    asyncio.run(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path,
                         completion_fn=completion, session_factory=lambda: fake))
    return run


def test_user_prompt_variants() -> None:
    assert "```sql\nSELECT 1\n```" in build_user_prompt("SELECT 1", None)
    assert "query_id 42" in build_user_prompt(None, "42")
    generic = build_user_prompt(None, None)
    assert "costing us the most" in generic and "Simplified Chinese" in generic


def test_live_run_streams_events_in_order(tmp_path: Path) -> None:
    completion = _script(
        _resp(_call("a", "explain_query", {"sql": "SELECT 1"}), _call("b", "explain_query", {"sql": "bad"}),
              reasoning="先看计划"),
        _resp(_call("c", "submit_diagnosis", SUBMISSION)),
    )
    fake = _FakeMcp()
    run = _run(tmp_path, completion, fake)
    types = [e["type"] for e in run.events]
    assert types == ["start", "model_wait", "model", "tool_start", "tool", "tool_start", "tool",
                     "model_wait", "model", "submit", "done"]
    model = run.events[2]
    assert model["reasoning"] == "先看计划" and [c["id"] for c in model["tool_calls"]] == ["a", "b"]
    starts = [e for e in run.events if e["type"] == "tool_start"]
    tools = [e for e in run.events if e["type"] == "tool"]
    assert [e["call_id"] for e in starts] == ["a", "b"] == [e["call_id"] for e in tools]
    assert tools[0]["output"]["ok"] is True and isinstance(tools[0]["ms"], float)
    assert tools[1]["output"]["error"]["error_code"] == "INVALID_INPUT"
    done = run.events[-1]
    assert done["stop_reason"] == "submitted" and done["tool_calls"] == 3 and done["error"] is None
    assert run.done and fake.calls == [("explain_query", {"sql": "SELECT 1"}), ("explain_query", {"sql": "bad"})]


def test_live_run_is_saved_and_replayable(tmp_path: Path) -> None:
    completion = _script(_resp(_call("a", "explain_query", {"sql": "SELECT 1"})),
                         _resp(_call("b", "submit_diagnosis", SUBMISSION)))
    run = _run(tmp_path, completion, _FakeMcp())
    files = list(tmp_path.glob("web-*.jsonl"))
    assert len(files) == 1
    index = TrajectoryIndex([], tmp_path, samples_dir=None)
    [info] = index.list()
    assert info.source == "web" and info.sql == "SELECT 1" and info.tool_calls == 1
    replay = index.events(info.id)
    live_tools = [(e["call_id"], e["name"], e["output"]) for e in run.events if e["type"] == "tool"]
    replay_tools = [(e["call_id"], e["name"], e["output"]) for e in replay if e["type"] == "tool"]
    assert replay_tools == live_tools
    assert any(e["type"] == "submit" and e["args"] == SUBMISSION for e in replay)


def test_model_error_ends_the_run_with_a_reason(tmp_path: Path) -> None:
    async def broken(**kw: Any) -> Any:
        raise RuntimeError("provider down")

    run = _run(tmp_path, broken, _FakeMcp())
    done = run.events[-1]
    assert done["type"] == "done" and done["stop_reason"] == "error" and "provider down" in done["error"]
    assert run.done and not list(tmp_path.glob("*.jsonl"))


def test_follow_replays_then_waits() -> None:
    async def scenario() -> list[str]:
        run = new_run(None, None)
        await run.emit({"type": "a"})
        seen: list[str] = []

        async def reader() -> None:
            async for ev in run.follow():
                seen.append(ev["type"])

        task = asyncio.create_task(reader())
        await asyncio.sleep(0)
        await run.emit({"type": "b"})
        await run.finish()
        await asyncio.wait_for(task, 1)
        return seen

    assert asyncio.run(scenario()) == ["a", "b"]


def _bench_log(tmp_path: Path) -> Path:
    d = tmp_path / "results" / "trials"
    d.mkdir(parents=True)
    recs = [
        {"type": "meta", "model_spec": {"name": "deepseek-flash-think"}, "profile": "A",
         "scenario": "blind_007_x"},
        {"type": "model", "step": 1, "content": "", "reasoning_content": "r",
         "tool_calls": [{"id": "c1", "function": {"name": "explain_query", "arguments": "{\"sql\": \"S\"}"}}]},
        {"type": "tool", "name": "explain_query", "args": {"sql": "S"}, "output": "{\"ok\": true}",
         "is_error": False},
        {"type": "submit", "args": SUBMISSION},
        {"type": "grade",
         "grade": {"status": "pass", "reason": "blocks reduced", "metric": "blocks",
                   "baseline_blocks": 100, "post_fix_blocks": 10, "reduction_pct": 90.0,
                   "details": {"baseline": {"execution_time_ms": 50.0},
                               "post_fix": {"execution_time_ms": 5.0}}},
         "record": {"status": "pass", "reduction_pct": 90.0, "root_cause_expected": "suboptimal_join_or_subquery"}},
    ]
    path = d / "deepseek-flash-think__A__blind_007_x__r1__a1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return tmp_path / "results"


def test_benchmark_log_conversion(tmp_path: Path) -> None:
    results = _bench_log(tmp_path)
    index = TrajectoryIndex([results], None, samples_dir=None)
    [info] = index.list()
    assert info.status == "pass" and info.reduction_pct == 90.0 and info.scenario == "blind_007_x"
    events = index.events(info.id)
    tool = next(e for e in events if e["type"] == "tool")
    assert tool["call_id"] == "c1" and tool["output"] == {"ok": True}
    grade = next(e for e in events if e["type"] == "grade")
    assert grade["baseline_ms"] == 50.0 and grade["post_fix_ms"] == 5.0
    assert index.get("../../etc/passwd") is None


def test_convert_log_tolerates_plain_text_output() -> None:
    events = convert_log([{"type": "tool", "name": "x", "args": {}, "output": "not json", "is_error": True}],
                         source="benchmark")
    tool = next(e for e in events if e["type"] == "tool")
    assert tool["output"] == "not json" and tool["is_error"] is True


def test_api_replay_only(tmp_path: Path) -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC, benchmark_dirs=[_bench_log(tmp_path)], runs_dir=None))
    with _client(app) as client:
        assert "慢 SQL 诊断台" in client.get("/").text
        info = client.get("/api/info").json()
        assert info["live"] is False and info["replay"] is True
        items = [t for t in client.get("/api/trajectories").json()["items"]
                 if t["source"] == "benchmark"]
        assert len(items) == 1
        detail = client.get(f"/api/trajectories/{items[0]['id']}").json()
        assert detail["info"]["id"] == items[0]["id"] and detail["events"]
        assert client.get("/api/trajectories/nope").status_code == 404
        assert client.post("/api/runs", json={"sql": "SELECT 1"}).status_code == 400
        assert client.get("/api/slow-queries").status_code == 400
        assert client.get("/api/runs/nope/events").status_code == 404


def test_api_run_streams_over_sse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pg_diag_mcp.web.app as web_app

    fake = _FakeMcp()

    async def scripted_run_live(run, **kw: Any) -> None:
        completion = _script(_resp(_call("a", "explain_query", {"sql": "SELECT 1"})),
                             _resp(_call("b", "submit_diagnosis", SUBMISSION)))
        await run_live(run, dsn="unused", spec=SPEC, runs_dir=None, completion_fn=completion,
                       session_factory=lambda: fake)

    monkeypatch.setattr(web_app, "run_live", scripted_run_live)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None))
    with _client(app) as client:
        started = client.post("/api/runs", json={"sql": "SELECT 1"}).json()
        assert started["ok"] is True
        events = []
        with client.stream("GET", f"/api/runs/{started['id']}/events") as resp:
            for line in resp.iter_lines():
                if line.startswith("data: ") and line != "data: {}":
                    events.append(json.loads(line[6:]))
        assert [e["type"] for e in events][-2:] == ["submit", "done"]
        assert any(e["type"] == "tool" and e["call_id"] == "a" for e in events)


def test_api_rejects_oversized_sql(monkeypatch: pytest.MonkeyPatch) -> None:
    import pg_diag_mcp.web.app as web_app

    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC))
    with _client(app) as client:
        resp = client.post("/api/runs", json={"sql": "x" * (web_app.MAX_SQL_CHARS + 1)})
        assert resp.status_code == 400


def test_export_demo_embeds_trajectories(tmp_path: Path) -> None:
    index = TrajectoryIndex([_bench_log(tmp_path)], None)
    chosen = pick(index, ["blind_007"], "deepseek-flash-think", 4)
    html = build(index, chosen)
    assert MARK not in html and '"blind_007_x"' in html
    start = html.index('<script type="application/json" id="demo">') + len('<script type="application/json" id="demo">')
    payload = json.loads(html[start:html.index("</script>", start)].replace("<\\/", "</"))
    assert payload["items"][0]["id"] in payload["events"]


def test_cancelled_run_is_not_reported_as_error(tmp_path: Path) -> None:
    async def scenario() -> list[dict[str, Any]]:
        started = asyncio.Event()

        async def slow(**kw: Any) -> Any:
            started.set()
            await asyncio.sleep(30)

        run = new_run("SELECT 1", None)
        task = asyncio.create_task(run_live(run, dsn="unused", spec=SPEC, runs_dir=tmp_path,
                                            completion_fn=slow, session_factory=_FakeMcp))
        await started.wait()
        task.cancel()
        await asyncio.wait_for(task, 2)
        return run.events

    done = asyncio.run(scenario())[-1]
    assert done["type"] == "done" and done["stop_reason"] == "cancelled" and done["error"] is None


def test_bad_last_event_id_header_is_ignored() -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    run = new_run(None, None)

    async def fill() -> None:
        await run.emit({"type": "start"})
        await run.finish()

    asyncio.run(fill())
    app.state.console.runs[run.id] = run
    with _client(app) as client:
        for header in ("abc", "-7"):
            with client.stream("GET", f"/api/runs/{run.id}/events",
                               headers={"Last-Event-ID": header}) as resp:
                assert resp.status_code == 200
                body = "".join(resp.iter_text())
            assert '"type": "start"' in body


def test_bundled_samples_ship_inside_the_package() -> None:
    import pg_diag_mcp.web as web_pkg

    assert SAMPLES_DIR == Path(web_pkg.__file__).resolve().parent / "samples"
    files = sorted(SAMPLES_DIR.glob("*.jsonl"))
    assert 3 <= len(files) <= 4
    index = TrajectoryIndex([], None)
    items = index.list()
    assert len(items) == len(files)
    assert all(t.source == "sample" and t.profile == "A" and t.status == "pass" for t in items)
    for t in items:
        events = index.events(t.id)
        assert any(e["type"] == "grade" for e in events)
        assert any(e["type"] == "submit" for e in events)


def test_samples_listed_before_benchmark_results(tmp_path: Path) -> None:
    sources = [t.source for t in TrajectoryIndex([_bench_log(tmp_path)], None).list()]
    n = len(list(SAMPLES_DIR.glob("*.jsonl")))
    assert sources == ["sample"] * n + ["benchmark"]


def test_samples_hold_no_local_or_secret_data() -> None:
    import re

    bad = re.compile(r"/Users/|/home/|C:\\\\|postgres(?:ql)?://|password|api[_-]?key|sk-[A-Za-z0-9]{16}",
                     re.IGNORECASE)
    for f in SAMPLES_DIR.glob("*.jsonl"):
        text = f.read_text(encoding="utf-8")
        assert not bad.search(text), f.name
        meta = json.loads(text.splitlines()[0])
        assert set(meta) <= {"type", "model", "profile", "scenario", "split", "max_steps", "model_spec"}


def test_slim_record_keeps_only_replay_fields() -> None:
    meta = {"type": "meta", "model": "m", "profile": "A", "tools": [1], "request_params": {},
            "model_spec": {"name": "n", "price": {"source": "https://x"}}}
    assert slim_record(meta) == {"type": "meta", "model": "m", "profile": "A", "model_spec": {"name": "n"}}
    model = {"type": "model", "step": 1, "content": "c", "system_fingerprint": "fp", "tool_calls": []}
    assert "system_fingerprint" not in slim_record(model)
    assert slim_record({"type": "unknown"}) is None


def test_live_needs_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    import pg_diag_mcp.web.app as web_app

    monkeypatch.setattr(web_app, "_litellm_installed", lambda: False)
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    with _client(app) as client:
        model = client.get("/api/info").json()["model"]
        assert model["litellm_installed"] is False and "--extra web" in model["install_hint"]
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC))
    with _client(app) as client:
        resp = client.post("/api/runs", json={"sql": "SELECT 1"})
        assert resp.status_code == 400 and "litellm" in resp.json()["error"]


def test_missing_provider_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from pg_diag_mcp.web.app import _missing_keys

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert "DEEPSEEK_API_KEY" in _missing_keys("deepseek/deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    assert "DEEPSEEK_API_KEY" not in _missing_keys("deepseek/deepseek-flash")


# ---------------------------------------------------------------- request guard (security)

def _live_app(monkeypatch: pytest.MonkeyPatch, **cfg: Any):  # noqa: ANN202
    """A live-capable app whose runs never start: start_run's checks are what is tested."""
    import pg_diag_mcp.web.app as web_app

    started: list[str] = []

    async def no_run(run, **kw: Any) -> None:
        started.append(run.id)

    monkeypatch.setattr(web_app, "run_live", no_run)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    return create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None, **cfg)), started


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8765", "localhost", "localhost:9000",
                                  "[::1]", "[::1]:8765", "LOCALHOST:8765"])
def test_guard_accepts_loopback_hosts_with_or_without_port(host: str) -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    with _client(app) as client:
        assert client.get("/api/info", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8765", "127.0.0.1.evil.example",
                                  "localhost.evil.example:8765", "10.0.0.5:8765", ""])
def test_guard_rejects_other_hosts(host: str) -> None:
    """DNS rebinding: another site's name pointed at 127.0.0.1 arrives as its own Host."""
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    with _client(app) as client:
        for path in ("/", "/api/info", "/api/trajectories"):
            assert client.get(path, headers={"host": host}).status_code == 421


def test_guard_accepts_the_bound_address_as_host() -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC, bind_host="pgdiag.localhost"))
    with _client(app) as client:
        assert client.get("/api/info", headers={"host": "pgdiag.localhost:8765"}).status_code == 200


def test_cross_site_post_cannot_start_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    app, started = _live_app(monkeypatch)
    with _client(app) as client:
        body = json.dumps({"sql": "SELECT 1"})
        # The classic CSRF shape: text/plain needs no CORS preflight.
        r = client.post("/api/runs", content=body, headers={
            "content-type": "text/plain", "origin": "https://evil.example"})
        assert r.status_code == 403
        r = client.post("/api/runs", content=body, headers={
            "content-type": "application/json", "origin": "https://evil.example"})
        assert r.status_code == 403
        r = client.post("/api/runs", content=body, headers={
            "content-type": "application/json", "origin": "null"})
        assert r.status_code == 403
        r = client.post("/api/runs", content=body, headers={
            "content-type": "application/json", "sec-fetch-site": "cross-site"})
        assert r.status_code == 403
        # Same port number on another host is another origin.
        r = client.post("/api/runs", content=body, headers={
            "content-type": "application/json", "origin": "http://localhost:8765"})
        assert r.status_code == 403
        assert started == []


def test_non_json_body_is_refused_even_from_the_same_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    app, started = _live_app(monkeypatch)
    with _client(app) as client:
        for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""):
            r = client.post("/api/runs", content=b'{"sql": "SELECT 1"}', headers={
                "content-type": ctype, "origin": "http://127.0.0.1:8765"})
            assert r.status_code == 415, ctype
        assert started == []


def test_same_origin_json_post_starts_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    app, started = _live_app(monkeypatch)
    with _client(app) as client:
        r = client.post("/api/runs", json={"sql": "SELECT 1"}, headers={
            "origin": "http://127.0.0.1:8765", "sec-fetch-site": "same-origin"})
        assert r.status_code == 200 and r.json()["ok"] is True
        # Non-browser clients send no Origin; a web page cannot drop it from a cross-site POST.
        r = client.post("/api/runs", content=b'{"sql": "SELECT 2"}',
                        headers={"content-type": "application/json; charset=utf-8"})
        assert r.status_code == 200
    assert len(started) == 2


def test_cancel_and_other_posts_are_origin_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _live_app(monkeypatch)
    with _client(app) as client:
        rid = client.post("/api/runs", json={"sql": "SELECT 1"}).json()["id"]
        evil = {"origin": "https://evil.example"}
        assert client.post(f"/api/runs/{rid}/cancel", headers=evil).status_code == 403
        assert client.post("/api/runs/nope/cancel", headers=evil).status_code == 403
        assert client.post(f"/api/runs/{rid}/cancel",
                           headers={"origin": "http://127.0.0.1:8765"}).status_code == 200


def test_token_is_required_when_set_and_kept_in_a_cookie() -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC, bind_host="0.0.0.0", token="s3cret-token"))
    with _client(app) as client:
        lan = {"host": "192.168.1.20:8765"}
        assert client.get("/api/info", headers=lan).status_code == 401
        assert client.get("/?token=wrong", headers=lan).status_code == 401
        assert client.get("/api/info", headers={**lan, "authorization": "Bearer wrong"}).status_code == 401
        first = client.get("/?token=s3cret-token&x=1", headers=lan, follow_redirects=False)
        assert first.status_code == 303 and first.headers["location"] == "/?x=1"  # token leaves the URL
        cookie = first.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert client.get("/", headers=lan).status_code == 200
        # The page's own later requests carry the cookie, not the query parameter.
        assert client.get("/api/info", headers=lan).status_code == 200
        client.cookies.clear()
        assert client.get("/api/info", headers=lan).status_code == 401
        assert client.get("/api/info", headers={**lan, "authorization": "Bearer s3cret-token"}).status_code == 200


def test_cli_refuses_a_network_address_without_the_flag() -> None:
    from pg_diag_mcp.web.__main__ import main

    with pytest.raises(SystemExit) as exc:
        main(["--host", "0.0.0.0", "--runs-dir", ""])
    assert "insecure-network" in str(exc.value)


def test_page_sends_json_to_start_runs() -> None:
    """The bundled page must keep posting application/json, or the console stops working."""
    from pg_diag_mcp.web.app import STATIC

    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "api('/api/runs',{method:'POST',headers:{'Content-Type':'application/json'}" in html


@pytest.mark.parametrize("path", ["/api/info", "/api/slow-queries", "/api/trajectories"])
def test_cross_site_get_cannot_reach_the_api(path: str) -> None:
    """An <img> or no-cors fetch from another site must not make the console query the database."""
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    with _client(app) as client:
        for headers in ({"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"},
                        {"origin": "https://evil.example"}):
            assert client.get(path, headers=headers).status_code == 403, headers
        assert client.get(path, headers={"sec-fetch-site": "same-origin"}).status_code != 403
        assert client.get(path).status_code != 403  # curl and other non-browser clients


def test_page_itself_can_still_be_opened_from_a_link() -> None:
    app = create_app(WebConfig(dsn=None, spec=SPEC))
    with _client(app) as client:
        r = client.get("/", headers={"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"})
        assert r.status_code == 200
