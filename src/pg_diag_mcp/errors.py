"""Structured agent-recovery error envelopes and PostgreSQL exception mappers."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import psycopg

from pg_diag_mcp.config import ServerConfig


class ErrorCode(StrEnum):
    EXT_MISSING_PG_STAT_STATEMENTS = "EXT_MISSING_PG_STAT_STATEMENTS"
    EXT_MISSING_HYPOPG = "EXT_MISSING_HYPOPG"
    PG_VERSION_UNSUPPORTED_GENERIC_PLAN = "PG_VERSION_UNSUPPORTED_GENERIC_PLAN"
    MISSING_QUERY_PARAMS = "MISSING_QUERY_PARAMS"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_CURSOR = "INVALID_CURSOR"
    OBJECT_NOT_FOUND = "OBJECT_NOT_FOUND"
    SQL_EMPTY = "SQL_EMPTY"
    SQL_SYNTAX_ERROR = "SQL_SYNTAX_ERROR"
    SQL_MULTI_STATEMENT_FORBIDDEN = "SQL_MULTI_STATEMENT_FORBIDDEN"
    SQL_FORBIDDEN_STATEMENT_TYPE = "SQL_FORBIDDEN_STATEMENT_TYPE"
    SQL_FORBIDDEN_FUNCTION = "SQL_FORBIDDEN_FUNCTION"
    INVALID_INDEX_DDL = "INVALID_INDEX_DDL"
    WRITE_ANALYZE_DISABLED = "WRITE_ANALYZE_DISABLED"
    STATEMENT_TIMEOUT = "STATEMENT_TIMEOUT"
    LOCK_TIMEOUT = "LOCK_TIMEOUT"
    DB_PERMISSION_DENIED = "DB_PERMISSION_DENIED"
    DB_CONNECTION_ERROR = "DB_CONNECTION_ERROR"
    DB_EXECUTION_ERROR = "DB_EXECUTION_ERROR"


class DiagnosticToolError(Exception):
    """Structured error carrying actionable recovery guidance for LLM agents."""

    def __init__(
        self,
        error_code: ErrorCode | str,
        message: str,
        hint: str,
        next_action: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.message = message
        self.hint = hint
        self.next_action = next_action
        self.details = details or {}

    def to_dict(self, config: ServerConfig | None = None) -> dict[str, Any]:
        err_obj: dict[str, Any] = {
            "error_code": self.error_code,
            "message": self.message,
        }
        if config is None or not config.strip_error_guidance:
            err_obj["hint"] = self.hint
            err_obj["next_action"] = self.next_action
        if self.details:
            err_obj["details"] = self.details
        return {"ok": False, "error": err_obj}


def map_pg_exception(exc: BaseException, config: ServerConfig | None = None) -> DiagnosticToolError:
    """Translate a psycopg database error into a structured DiagnosticToolError."""
    if isinstance(exc, DiagnosticToolError):
        return exc

    if isinstance(exc, psycopg.Error):
        sqlstate = getattr(exc, "sqlstate", None) or ""
        diag = getattr(exc, "diag", None)
        primary = getattr(diag, "message_primary", None) or str(exc).strip()

        if sqlstate == "57014" or isinstance(exc, psycopg.errors.QueryCanceled):
            timeout_ms = config.statement_timeout_ms if config else 10_000
            return DiagnosticToolError(
                error_code=ErrorCode.STATEMENT_TIMEOUT,
                message=f"Statement exceeded timeout ({timeout_ms} ms): {primary}",
                hint=(
                    "The query took too long to execute in real time (often due to huge nested loops "
                    "or full scans under EXPLAIN ANALYZE)."
                ),
                next_action=(
                    "Call explain_query with mode='estimate' or mode='generic' to inspect the planner's "
                    "chosen path immediately without executing the slow query."
                ),
            )

        if sqlstate == "55P03" or isinstance(exc, psycopg.errors.LockNotAvailable):
            return DiagnosticToolError(
                error_code=ErrorCode.LOCK_TIMEOUT,
                message=f"Could not acquire relation lock within lock_timeout: {primary}",
                hint="Another session holds a conflicting heavy lock on one of the target tables.",
                next_action="Inspect catalog metadata via db_overview or retry after lock contention clears.",
            )

        if sqlstate in {"42501", "25006"} or isinstance(
            exc, (psycopg.errors.InsufficientPrivilege, psycopg.errors.ReadOnlySqlTransaction)
        ):
            return DiagnosticToolError(
                error_code=ErrorCode.DB_PERMISSION_DENIED,
                message=f"Read-only safety boundary blocked operation: {primary}",
                hint=(
                    "The MCP server runs in a read-only transaction under a strictly read-only role "
                    "and never executes DDL, DML mutations, VACUUM, or ANALYZE."
                ),
                next_action=(
                    "Submit remediation statements via submit_diagnosis (after verifying candidate "
                    "indexes with simulate_indexes or SELECT rewrites with compare_queries)."
                ),
            )

        if sqlstate == "42P01" or isinstance(exc, psycopg.errors.UndefinedTable):
            return DiagnosticToolError(
                error_code=ErrorCode.OBJECT_NOT_FOUND,
                message=f"Referenced table or relation does not exist: {primary}",
                hint="Check schema qualification (default is 'public') and exact table spelling.",
                next_action="Call db_overview to list existing tables in the database.",
            )

        if sqlstate == "42601" or isinstance(exc, psycopg.errors.SyntaxError):
            return DiagnosticToolError(
                error_code=ErrorCode.SQL_SYNTAX_ERROR,
                message=f"PostgreSQL syntax error: {primary}",
                hint="Verify PostgreSQL 18 syntax, quoting, and parameter types.",
                next_action="Fix the SQL syntax error before calling explain_query or compare_queries again.",
            )

        if isinstance(exc, psycopg.OperationalError) and (
            not sqlstate or sqlstate.startswith("08")
        ):
            return DiagnosticToolError(
                error_code=ErrorCode.DB_CONNECTION_ERROR,
                message=f"Database connection failed: {exc}",
                hint="Verify that PostgreSQL is running and PG_DIAG_DSN points to an accessible database.",
                next_action="Stop retrying blind SQL queries; check db_overview once connectivity is restored.",
            )

        return DiagnosticToolError(
            error_code=ErrorCode.DB_EXECUTION_ERROR,
            message=f"PostgreSQL error (SQLSTATE {sqlstate or 'unknown'}): {primary}",
            hint="Inspect column data types and expression compatibility using inspect_table.",
            next_action="Call inspect_table on the involved tables to verify column names and types.",
        )

    return DiagnosticToolError(
        error_code=ErrorCode.DB_EXECUTION_ERROR,
        message=f"Unexpected tool execution error: {exc}",
        hint="Check input parameters passed to the tool.",
        next_action="Review tool parameter types and retry with detail='summary'.",
    )
