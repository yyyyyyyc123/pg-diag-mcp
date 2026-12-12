"""Third pass: PGPASSWORD stays out of the MCP subprocess, tool transport errors are redacted,
the run limit holds under concurrency, the page's CSP, the HTTP transport warning, SECURITY.md."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pg_diag_mcp.web.app as web_app
from pg_diag_mcp.bench.model_registry import get_model
from pg_diag_mcp.web.app import WebConfig, create_app
from pg_diag_mcp.web.guard import CONTENT_SECURITY_POLICY, SECURITY_HEADERS
from pg_diag_mcp.web.live import _ObservedSession, child_environment, new_run, server_command
from pg_diag_mcp.web.trajectory import EventBuilder

ROOT = Path(__file__).resolve().parent.parent
SPEC = get_model("deepseek-flash-think")


# ---------------------------------------------------------------- child environment

def test_pgpassword_is_not_passed_to_the_mcp_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    env = child_environment({"PGPASSWORD": "admin-secret", "pgpassword": "x", "PGHOST": "db",
                             "PGPASSFILE": "/home/u/.pgpass", "PGUSER": "ro"})
    assert env == {"PGHOST": "db", "PGPASSFILE": "/home/u/.pgpass", "PGUSER": "ro"}
    monkeypatch.setenv("PGPASSWORD", "admin-secret")
    _, _, child = server_command("postgresql://ro:ro-pw@db/x")
    assert "PGPASSWORD" not in child and "admin-secret" not in json.dumps(child)
    assert child["PG_DIAG_DSN"] == "postgresql://ro:ro-pw@db/x"  # the DSN's own password stays


# ---------------------------------------------------------------- tool transport errors

class _BrokenSession:
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        raise ConnectionError("lost postgresql://ro:transport-secret@db/x (password=kw-secret)")


def test_tool_transport_errors_are_redacted() -> None:
    run = new_run("SELECT 1", None)
    log: list[dict[str, Any]] = []
    session = _ObservedSession(_BrokenSession(), run, EventBuilder(), log)
    text, is_error = asyncio.run(session.call("explain_query", {"sql": "SELECT 1"}))
    assert is_error
    everything = json.dumps({"text": text, "events": run.events, "log": log}, default=str)
    assert "transport-secret" not in everything and "kw-secret" not in everything
    assert "ConnectionError" in json.loads(text)["error"]


# ---------------------------------------------------------------- concurrent run limit

class _Req:
    def __init__(self, body: bytes) -> None:
        self.headers = {"content-type": "application/json", "content-length": str(len(body))}
        self._body = body

    async def stream(self):  # noqa: ANN201
        await asyncio.sleep(0)  # yield to the other requests while the body "arrives"
        yield self._body


def test_concurrent_starts_never_exceed_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)

    def slow_keys(model: str) -> list[str]:
        import time

        time.sleep(0.05)  # the key check runs in a worker thread: other requests interleave
        return []

    monkeypatch.setattr(web_app, "_missing_keys", slow_keys)
    blocker = asyncio.Event

    async def scenario() -> list[int]:
        gate = blocker()

        async def held_run(run, **kw: Any) -> None:
            await gate.wait()
            await run.finish()

        monkeypatch.setattr(web_app, "run_live", held_run)
        app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None,
                                   max_concurrent_runs=2))
        console = app.state.console
        responses = await asyncio.gather(*[
            console.start_run(_Req(json.dumps({"sql": f"SELECT {i}"}).encode())) for i in range(8)])
        running = sum(1 for r in console.runs.values() if not r.done)
        gate.set()
        await asyncio.gather(*[r.task for r in console.runs.values() if r.task])
        assert running == 2
        return [r.status_code for r in responses]

    codes = asyncio.run(scenario())
    assert sorted(codes) == [200, 200] + [429] * 6


def test_invalid_body_is_400_even_when_the_limit_is_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_app, "_litellm_installed", lambda: True)
    monkeypatch.setattr(web_app, "_missing_keys", lambda model: [])
    app = create_app(WebConfig(dsn="postgresql://unused", spec=SPEC, runs_dir=None,
                               max_concurrent_runs=0))
    console = app.state.console
    bad = asyncio.run(console.start_run(_Req(b'{"sql": 1}')))
    full = asyncio.run(console.start_run(_Req(b'{"sql": "SELECT 1"}')))
    assert bad.status_code == 400 and full.status_code == 429


# ---------------------------------------------------------------- content security policy

def _directives(policy: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for part in policy.split(";"):
        name, *values = part.split()
        out[name] = values
    return out


def test_csp_blocks_exfiltration_and_foreign_code() -> None:
    d = _directives(CONTENT_SECURITY_POLICY)
    assert d["default-src"] == ["'self'"]
    assert d["connect-src"] == ["'self'"]
    assert d["script-src"] == ["'unsafe-inline'"]  # the page's own inline script, nothing loaded
    assert d["object-src"] == ["'none'"] and d["base-uri"] == ["'none'"]
    assert d["frame-ancestors"] == ["'none'"] and d["form-action"] == ["'none'"]
    assert d["img-src"] == ["'self'", "data:"]
    assert dict(SECURITY_HEADERS)[b"content-security-policy"] == CONTENT_SECURITY_POLICY.encode()


def test_page_needs_nothing_the_csp_forbids() -> None:
    """Every external origin the page loads is allowed, and it loads no script by URL."""
    page = (ROOT / "src/pg_diag_mcp/web/static/index.html").read_text(encoding="utf-8")
    d = _directives(CONTENT_SECURITY_POLICY)
    assert not re.search(r"<script[^>]*\bsrc=", page)
    assert not re.search(r"\son[a-z]+=\"", page)  # no inline event handlers either
    stylesheets = re.findall(r'<link[^>]+href="(https://[^/"]+)[^"]*"[^>]+rel="stylesheet"', page)
    assert stylesheets and all(o in d["style-src"] for o in stylesheets)
    for origin in re.findall(r'rel="preconnect" href="(https://[^"]+)"', page):
        assert origin in d["style-src"] + d["font-src"]
    for url in re.findall(r"""(?:fetch|EventSource)\(\s*['"`]([^'"`]+)""", page):
        assert url.startswith("/"), url  # same origin only (connect-src 'self')


def test_console_serves_the_csp() -> None:
    from starlette.testclient import TestClient

    app = create_app(WebConfig(dsn=None, spec=SPEC, runs_dir=None))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        r = client.get("/")
    assert r.headers["content-security-policy"] == CONTENT_SECURITY_POLICY


# ---------------------------------------------------------------- HTTP transport warning

def test_cli_help_says_http_transports_have_no_auth() -> None:
    from pg_diag_mcp.cli import build_parser

    text = " ".join(build_parser().format_help().split())
    assert "NO authentication" in text and "127.0.0.1:8000" in text


@pytest.mark.parametrize("transport,warned", [("stdio", False), ("sse", True),
                                              ("streamable-http", True)])
def test_cli_warns_on_http_transports(transport: str, warned: bool, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    import pg_diag_mcp.cli as cli

    ran: list[str] = []
    monkeypatch.setattr(cli, "create_mcp_server", lambda cfg: SimpleNamespace(run=lambda transport: ran.append(transport)))
    cli.main(["--dsn", "postgresql://ro:pw@h/db", "--transport", transport])
    captured = capsys.readouterr()
    assert ran == [transport]
    assert ("no authentication" in captured.err) is warned
    assert captured.out == ""  # stdout is the stdio protocol channel


def test_readmes_and_security_md_document_the_boundaries() -> None:
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    zh = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    sec = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "without authentication" in en and "SECURITY.md" in en
    assert "没有任何鉴权" in zh and "SECURITY.md" in zh
    for topic in ("Report a vulnerability", "read-only role", "no authentication",
                  "Data sent to the model provider", "other processes running as your own OS user",
                  "PGPASSWORD"):
        assert topic in sec, topic
