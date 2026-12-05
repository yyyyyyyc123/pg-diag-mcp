"""Ablation Profile E: community-style single `execute_sql` baseline with 50k-char safety cap.

Modeled after common community single-query PostgreSQL MCP servers (e.g., `@modelcontextprotocol/server-postgres`):
- Exposes a single read-only `execute_sql` tool (`SELECT`, `SHOW`, `EXPLAIN`).
- Enforces the two-layer read-only safety boundary (`mcp_readonly` role + single-statement
  `BEGIN READ ONLY` transaction rollback).
- Applies a 50,000-character fallback truncation (`BASELINE_FALLBACK_CHAR_LIMIT = 50_000`)
  to prevent catastrophic context-window overflow, disclosed openly in `README.md` and `docs/DESIGN.md`.
"""

from __future__ import annotations

import json
import re
from typing import Any

import sqlglot
from sqlglot.errors import ParseError

from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.safety import (
    StatementKind,
    analyze_sql,
)

BASELINE_FALLBACK_CHAR_LIMIT = 50_000
BASELINE_MAX_FETCH_ROWS = 5_000


# `EXPLAIN [ ( option [, ...] ) ] statement` or the legacy `EXPLAIN [ANALYZE] [VERBOSE] statement`.
_EXPLAIN_HEAD_RE = re.compile(
    r"^\s*EXPLAIN\b\s*(?:\((?:[^()'\"]|'[^']*')*\)\s*)?(?:(?:ANALYZE|ANALYSE|VERBOSE)\b\s*)*",
    re.IGNORECASE,
)
# SHOW name | SHOW ALL | SHOW TIME ZONE | SHOW TRANSACTION ISOLATION LEVEL ...: bare words only.
_SHOW_RE = re.compile(r"^\s*SHOW(?:\s+[A-Za-z_][A-Za-z0-9_.]*)+\s*;?\s*$", re.IGNORECASE)


def _forbidden(message: str) -> DiagnosticToolError:
    return DiagnosticToolError(
        error_code=ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE,
        message=message,
        hint="Database connection is strictly read-only.",
        next_action="Run read-only SELECT, SHOW, or EXPLAIN SELECT queries only.",
    )


def _ensure_baseline_read_only(cleaned: str) -> None:
    """Same AST guard (`analyze_sql`) for a plain query and for the statement inside EXPLAIN.

    Substring matching used to reject harmless queries whose identifiers or string literals
    merely contained a keyword or a function name (e.g. `ORDER BY last_update DESC` matched
    "UPDATE "), which Profile E alone suffered from.
    """
    if _SHOW_RE.match(cleaned):
        return
    if re.match(r"^\s*SHOW\b", cleaned, re.IGNORECASE):
        raise _forbidden("SHOW accepts a setting name (or ALL) only.")
    head = _EXPLAIN_HEAD_RE.match(cleaned)
    inner = cleaned[head.end():] if head else cleaned
    if head and not inner.strip():
        raise _forbidden("EXPLAIN needs a statement to explain.")
    analyzed = analyze_sql(inner)  # raises on forbidden functions, multi-statement, syntax
    if analyzed.kind != StatementKind.READ:
        raise _forbidden(
            "Only read-only SELECT, SHOW, or EXPLAIN SELECT queries are permitted"
            + (" (EXPLAIN of DML/DDL is blocked)." if head else ".")
        )


def _json_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str))


def run_raw_execute_sql(
    db: DatabaseManager,
    *,
    sql: str,
    max_chars: int = BASELINE_FALLBACK_CHAR_LIMIT,
) -> dict[str, Any]:
    """Execute a single read-only SQL query and enforce the 50,000-character fallback cap."""
    cleaned = sql.strip()
    if not cleaned:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_EMPTY,
            message="SQL cannot be empty.",
            hint="Pass a single read-only SQL query.",
            next_action="Provide a SELECT, SHOW, or EXPLAIN statement.",
        )

    try:
        stmts = [s for s in sqlglot.parse(cleaned, read="postgres") if s is not None]
    except ParseError as exc:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_SYNTAX_ERROR,
            message=f"SQL syntax error: {exc}",
            hint="Verify PostgreSQL syntax.",
            next_action="Fix the SQL syntax error and retry.",
        ) from exc

    if len(stmts) != 1:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_MULTI_STATEMENT_FORBIDDEN,
            message="Only a single SQL statement is allowed per call.",
            hint="Split multiple statements into separate execute_sql calls.",
            next_action="Execute one read-only SQL query at a time.",
        )

    _ensure_baseline_read_only(cleaned)

    with db.readonly_sandbox() as cur:
        cur.execute(cleaned)
        if cur.description is None:
            return {"ok": True, "rows": [], "row_count": 0, "truncated": False}
        cols = [c.name for c in cur.description]
        fetched = cur.fetchmany(BASELINE_MAX_FETCH_ROWS + 1)

    truncated = len(fetched) > BASELINE_MAX_FETCH_ROWS
    kept_rows: list[Any] = list(fetched[:BASELINE_MAX_FETCH_ROWS])

    # Incrementally admit rows up to `max_chars` (50,000 chars) so output stays valid JSON <= 50k chars
    admitted: list[Any] = []
    running_chars = 160 + sum(len(c) + 4 for c in cols)
    for r in kept_rows:
        row_s = json.dumps(r, ensure_ascii=False, separators=(",", ":"), default=str)
        if admitted and (running_chars + len(row_s) + 2 > max_chars):
            truncated = True
            break
        if not admitted and (running_chars + len(row_s) + 2 > max_chars):
            # Single giant cell (e.g. huge raw EXPLAIN JSON): truncate string representation safely
            allow = max(256, max_chars - running_chars - 64)
            admitted.append({"_truncated_row": row_s[:allow] + "...[truncated at 50k limit]"})
            truncated = True
            break
        admitted.append(r)
        running_chars += len(row_s) + 2

    out: dict[str, Any] = {
        "ok": True,
        "columns": cols,
        "rows": admitted,
        "row_count": len(admitted),
        "truncated": truncated,
        "fallback_char_limit": max_chars,
    }
    while len(admitted) > 1 and _json_len(out) > max_chars:
        admitted.pop()
        out["row_count"] = len(admitted)
        out["truncated"] = True
    return out
