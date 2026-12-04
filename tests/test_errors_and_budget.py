"""Unit tests for error envelopes, ablation profiles, cursors, budgets, and `submit_diagnosis`."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import ValidationError

from pg_diag_mcp.budget import (
    decode_cursor,
    encode_cursor,
    finalize_response,
    truncate_sql,
)
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.models import (
    DiagnosisSubmission,
    RootCauseCategory,
    build_submit_diagnosis_tool_spec,
)
from pg_diag_mcp.server import create_mcp_server


def test_error_envelope_profile_a_vs_profile_b() -> None:
    err = DiagnosticToolError(
        error_code=ErrorCode.EXT_MISSING_HYPOPG,
        message="hypopg not installed",
        hint="Run CREATE EXTENSION hypopg",
        next_action="Inspect selectivity manually",
    )
    cfg_a = ServerConfig(dsn="postgresql://localhost/db", ablation_profile="A")
    cfg_b = ServerConfig(dsn="postgresql://localhost/db", ablation_profile="B")

    dict_a = err.to_dict(cfg_a)
    assert dict_a["ok"] is False
    assert dict_a["error"]["hint"] == "Run CREATE EXTENSION hypopg"
    assert dict_a["error"]["next_action"] == "Inspect selectivity manually"

    dict_b = err.to_dict(cfg_b)
    assert dict_b["ok"] is False
    assert dict_b["error"]["error_code"] == "EXT_MISSING_HYPOPG"
    assert "hint" not in dict_b["error"]
    assert "next_action" not in dict_b["error"]


def test_cursor_roundtrip_and_invalid_cursor() -> None:
    token = encode_cursor({"sort_by": "total_time", "offset": 20})
    assert decode_cursor(token) == {"sort_by": "total_time", "offset": 20}

    with pytest.raises(DiagnosticToolError) as exc_info:
        decode_cursor("not-a-valid-cursor!!!")
    assert exc_info.value.error_code == ErrorCode.INVALID_CURSOR


def test_budget_trims_list_and_sets_next_cursor_while_keeping_valid_json() -> None:
    cfg_tight = ServerConfig(
        dsn="postgresql://localhost/db",
        summary_char_budget=320,
        ablation_profile="A",
    )
    items = [{"query_id": str(i), "sql": "SELECT " + ("x" * 60)} for i in range(6)]
    out = finalize_response(
        {"queries": items},
        detail="summary",
        config=cfg_tight,
        list_key="queries",
        cursor_builder=lambda kept: encode_cursor({"offset": kept}),
    )
    serialized = json.dumps(out, separators=(",", ":"))
    assert len(serialized) <= 320
    assert out["truncated"] is True
    assert out["next_cursor"] is not None
    assert 1 <= len(out["queries"]) < 6
    assert decode_cursor(out["next_cursor"]) == {"offset": len(out["queries"])}


def test_profile_c_disables_sql_and_response_truncation() -> None:
    cfg_c = ServerConfig(
        dsn="postgresql://localhost/db",
        summary_char_budget=100,
        ablation_profile="C",
    )
    long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(100)) + " FROM orders"
    text, was_trunc = truncate_sql(
        long_sql, detail="summary", disable_truncation=cfg_c.disable_truncation
    )
    assert was_trunc is False
    assert text == long_sql

    out = finalize_response({"sql": text, "items": list(range(50))}, detail="summary", config=cfg_c)
    assert out["truncated"] is False
    assert len(out["items"]) == 50


def test_submit_diagnosis_8_class_enum_max_3_indexes_and_excluded_from_mcp() -> None:
    assert len(RootCauseCategory) == 8
    assert RootCauseCategory.OTHER.value == "other"

    sub = DiagnosisSubmission.model_validate(
        {
            "root_cause": "missing_or_suboptimal_index",
            "fix_type": "index",
            "statements": ["CREATE INDEX idx_orders_user_status ON orders (user_id, status)"],
            "rationale": "hypopg simulation reduced cost from 48210 to 12.4.",
        }
    )
    assert sub.root_cause == RootCauseCategory.MISSING_OR_SUBOPTIMAL_INDEX

    # Rejects > 3 recommended indexes
    with pytest.raises(ValidationError):
        DiagnosisSubmission.model_validate(
            {
                "root_cause": "missing_or_suboptimal_index",
                "fix_type": "index",
                "statements": [f"CREATE INDEX idx_{i} ON orders (id)" for i in range(4)],
                "rationale": "too many indexes",
            }
        )

    # Rejects arbitrary unlisted root_cause strings
    with pytest.raises(ValidationError):
        DiagnosisSubmission.model_validate(
            {
                "root_cause": "invented_secret_label",
                "fix_type": "maintenance",
                "statements": ["ANALYZE orders"],
                "rationale": "invalid enum",
            }
        )

    spec = build_submit_diagnosis_tool_spec()
    assert spec["function"]["name"] == "submit_diagnosis"

    # Verify submit_diagnosis is NEVER registered on any MCP server profile (A through E)
    for profile in ("A", "B", "C", "D", "E"):
        mcp = create_mcp_server(
            ServerConfig(dsn="postgresql://localhost/db", ablation_profile=profile)  # type: ignore[arg-type]
        )
        registered_names = {t.name for t in asyncio.run(mcp.list_tools())}
        assert "submit_diagnosis" not in registered_names
