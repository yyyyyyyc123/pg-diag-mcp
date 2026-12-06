"""Argument validation failures: structured envelope in Profiles A-D, framework default in E."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import create_mcp_server

DSN = "postgresql://x@localhost/x"


def _call(profile: str, name: str, args: dict[str, Any]) -> Any:
    mcp = create_mcp_server(ServerConfig(dsn=DSN, ablation_profile=profile))
    return asyncio.run(mcp.call_tool(name, args))


@pytest.mark.parametrize(("profile", "tool"), [("A", "inspect_table"), ("C", "inspect_table"), ("D", "get_table_schema")])
def test_wrong_argument_name_gets_structured_error_with_guidance(profile: str, tool: str) -> None:
    res = _call(profile, tool, {"table": "orders"})
    assert not res.is_error
    err = json.loads(res.content[0].text)["error"]
    assert err["error_code"] == "INVALID_INPUT"
    assert "missing required argument 'table_name'" in err["message"]
    assert "unknown argument 'table'" in err["message"]
    assert "table_name (string, required)" in err["hint"] and "'table' -> 'table_name'" in err["hint"]
    assert "required: table_name" in err["next_action"]


def test_invalid_enum_value_lists_the_allowed_values() -> None:
    err = json.loads(_call("A", "explain_query", {"sql": "SELECT 1", "mode": "auto_sample"}).content[0].text)["error"]
    assert "invalid value for 'mode'" in err["message"]
    assert "mode (one of 'generic', 'estimate', 'analyze'" in err["hint"]


def test_missing_list_argument_is_reported() -> None:
    err = json.loads(_call("A", "simulate_indexes", {"sql": "SELECT 1", "indexes": [{"table": "t"}]}).content[0].text)["error"]
    assert "missing required argument 'index_ddls'" in err["message"]
    assert "index_ddls (array of string, required)" in err["hint"]


def test_profile_b_strips_guidance_from_argument_errors() -> None:
    err = json.loads(_call("B", "inspect_table", {"table": "orders"}).content[0].text)["error"]
    assert err["error_code"] == "INVALID_INPUT" and "missing required argument" in err["message"]
    assert "hint" not in err and "next_action" not in err


def test_profile_e_keeps_the_framework_validation_error() -> None:
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="validation error for execute_sqlArguments"):
        _call("E", "execute_sql", {"query": "SELECT 1"})


def test_server_built_from_a_service_uses_the_service_profile() -> None:
    from pg_diag_mcp.server import DiagnosticService

    svc = DiagnosticService(ServerConfig(dsn=DSN, ablation_profile="E"))
    mcp = create_mcp_server(service=svc)
    assert [t.name for t in mcp._tool_manager.list_tools()] == ["execute_sql"]
