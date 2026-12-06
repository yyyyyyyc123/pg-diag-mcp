"""Error texts name only tools the profile registers (shared texts are written with A's names)."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import psycopg
import pytest

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception
from pg_diag_mcp.safety import analyze_sql
from pg_diag_mcp.server import create_mcp_server

DSN = "postgresql://x@localhost/x"
TOOL_RE = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


def _tools(profile: str) -> set[str]:
    mcp = create_mcp_server(ServerConfig(dsn=DSN, ablation_profile=profile))
    return {t.name for t in asyncio.run(mcp.list_tools())}


def _pg_error(sqlstate: str) -> psycopg.Error:
    exc = psycopg.Error("boom")
    exc.sqlstate = sqlstate  # type: ignore[misc]
    return exc


def _samples() -> list[DiagnosticToolError]:
    errs = [map_pg_exception(_pg_error(s)) for s in ("57014", "55P03", "42501", "42P01", "42601", "42883")]
    errs.append(
        DiagnosticToolError(
            ErrorCode.EXT_MISSING_HYPOPG,
            "Extension 'hypopg' is not installed in this database.",
            hint="x",
            next_action="Rely on inspect_table + explain_query, or get_query_context(sql=...); see db_overview.",
        )
    )
    return errs


def _named(err: dict[str, Any]) -> set[str]:
    text = " ".join(str(err.get(k, "")) for k in ("message", "hint", "next_action"))
    return set(TOOL_RE.findall(text))


@pytest.mark.parametrize("profile", ["A", "D", "E"])
def test_error_texts_name_only_registered_tools(profile: str) -> None:
    server_tools = _tools(profile)
    every_tool = _tools("A") | _tools("D") | _tools("E")
    cfg = ServerConfig(dsn=DSN, ablation_profile=profile)
    for exc in _samples():
        named = _named(exc.to_dict(cfg)["error"]) & every_tool
        assert named <= server_tools, (profile, exc.error_code, named - server_tools)


def test_profile_d_errors_use_the_fine_grained_names() -> None:
    cfg = ServerConfig(dsn=DSN, ablation_profile="D")
    err = map_pg_exception(_pg_error("42883")).to_dict(cfg)["error"]
    assert "get_table_schema / get_table_column_stats" in err["next_action"]
    err = map_pg_exception(_pg_error("42P01")).to_dict(cfg)["error"]
    assert "list_tables_health" in err["next_action"]
    # Messages too: shared code reports e.g. "... in compare_queries" from compare_query_plans.
    err = DiagnosticToolError(ErrorCode.DB_EXECUTION_ERROR, "Empty output in compare_queries.", "h", "n").to_dict(cfg)
    assert err["error"]["message"] == "Empty output in check_query_equivalence / compare_query_plans."
    # explain_query exists in D under the same name and is left alone.
    err = map_pg_exception(_pg_error("57014")).to_dict(cfg)["error"]
    assert "Call explain_query" in err["next_action"]


def test_profile_a_texts_are_unchanged() -> None:
    exc = map_pg_exception(_pg_error("42883"))
    err = exc.to_dict(ServerConfig(dsn=DSN, ablation_profile="A"))["error"]
    assert (err["hint"], err["next_action"]) == (exc.hint, exc.next_action)


def test_profile_e_drops_guidance_naming_absent_tools_but_keeps_its_own() -> None:
    cfg = ServerConfig(dsn=DSN, ablation_profile="E")
    err = map_pg_exception(_pg_error("42883")).to_dict(cfg)["error"]
    assert err["error_code"] == "DB_EXECUTION_ERROR" and "boom" in err["message"]
    assert "hint" not in err and "next_action" not in err
    own = DiagnosticToolError(
        ErrorCode.SQL_MULTI_STATEMENT_FORBIDDEN,
        "Only a single SQL statement is allowed per call.",
        hint="Split multiple statements into separate execute_sql calls.",
        next_action="Execute one read-only SQL query at a time.",
    ).to_dict(cfg)["error"]
    assert own["hint"] == "Split multiple statements into separate execute_sql calls."


def _tool_parameters(profile: str) -> set[str]:
    mcp = create_mcp_server(ServerConfig(dsn=DSN, ablation_profile=profile))
    return {p for t in asyncio.run(mcp.list_tools()) for p in (t.input_schema.get("properties") or {})}


def test_profile_e_guidance_names_no_parameter_execute_sql_lacks() -> None:
    absent = (_tool_parameters("A") | _tool_parameters("D")) - _tool_parameters("E")
    assert {"mode", "detail", "params"} <= absent
    arg_re = re.compile(r"\b(" + "|".join(sorted(absent)) + r")\s*=")
    cfg = ServerConfig(dsn=DSN, ablation_profile="E")
    samples = _samples() + [map_pg_exception(RuntimeError("x"))]
    try:
        analyze_sql("SELECT set_config('enable_seqscan', 'off', true)")
    except DiagnosticToolError as exc:
        samples.append(exc)
    else:  # pragma: no cover
        pytest.fail("set_config must be rejected")
    codes = set()
    for exc in samples:
        err = exc.to_dict(cfg)["error"]
        codes.add(err["error_code"])
        guidance = f"{err.get('hint', '')} {err.get('next_action', '')}"
        assert not arg_re.search(guidance), (exc.error_code, guidance)
    assert {"SQL_FORBIDDEN_FUNCTION", "DB_EXECUTION_ERROR"} <= codes
    # The same two errors keep their guidance in Profile A.
    a = ServerConfig(dsn=DSN, ablation_profile="A")
    assert "detail='summary'" in map_pg_exception(RuntimeError("x")).to_dict(a)["error"]["next_action"]
