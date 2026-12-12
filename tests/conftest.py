"""Shared offline test doubles for DatabaseManager and psycopg cursors."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Iterator[None]:
    """When REQUIRE_LIVE=1, convert ANY skipped test (setup or call) into a hard failure."""
    outcome = yield
    report = outcome.get_result()
    if os.environ.get("REQUIRE_LIVE") == "1" and report.skipped:
        reason = str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = (
            f"[REQUIRE_LIVE=1] Skipped tests are strictly forbidden and treated as failures: "
            f"{item.nodeid} ({reason})"
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Every integration test needs the live database: tag it `live` too, so the offline suite
    is `pytest -m "not live"` (what CI runs)."""
    for item in items:
        if item.get_closest_marker("integration") is not None:
            item.add_marker(pytest.mark.live)


@dataclass
class FakeColumn:
    name: str
    type_code: int = 23


class ScriptedCursor:
    """Deterministic fake dict-row cursor matching psycopg3's Cursor interface."""

    def __init__(
        self,
        connection_id: int,
        handler: Callable[[str, Any, int], tuple[list[dict[str, Any]], list[FakeColumn] | None]],
        executed_log: list[tuple[int, str, Any]],
    ) -> None:
        self.connection_id = connection_id
        self._handler = handler
        self._rows: deque[dict[str, Any]] = deque()
        self.description: list[FakeColumn] | None = None
        self.executed_log = executed_log

    def execute(self, query: str, params: Any = None) -> None:
        norm_q = " ".join(query.strip().split())
        self.executed_log.append((self.connection_id, norm_q, params))
        rows, cols = self._handler(query, params, self.connection_id)
        self._rows = deque(rows)
        self.description = cols

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows.popleft() if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        out = list(self._rows)
        self._rows.clear()
        return out

    def fetchmany(self, size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while self._rows and len(out) < size:
            out.append(self._rows.popleft())
        return out


class FakeDatabaseManager(DatabaseManager):
    """Offline DatabaseManager test double tracking per-checkout `connection_id`."""

    def __init__(
        self,
        config: ServerConfig | None = None,
        *,
        version_num: int = 170002,
        extensions: set[str] | None = None,
        handler: Callable[..., tuple[list[dict[str, Any]], list[FakeColumn] | None]] | None = None,
    ) -> None:
        super().__init__(config or ServerConfig(dsn="postgresql://mcp_readonly:pw@localhost/test"))
        self._fake_version_num = version_num
        self._extensions = (
            {"pg_stat_statements", "hypopg", "pgstattuple", "pg_trgm"}
            if extensions is None
            else set(extensions)
        )
        self._custom_handler = handler
        self.executed_log: list[tuple[int, str, Any]] = []
        self.sandbox_modes: list[str] = []
        self._next_conn_id = 0

    def _call_custom_handler(
        self, query: str, params: Any, conn_id: int
    ) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if self._custom_handler is None:
            return [], None
        try:
            return self._custom_handler(query, params, conn_id)
        except TypeError:
            return self._custom_handler(query, params)

    def _dispatch(
        self, query: str, params: Any, conn_id: int
    ) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        q_norm = " ".join(query.strip().split())
        if q_norm == "SHOW server_version_num":
            return [{"server_version_num": str(self._fake_version_num)}], None
        if "FROM pg_extension WHERE extname =" in q_norm:
            ext = params[0] if params else ""
            return ([{"present": 1}] if ext in self._extensions else []), None
        return self._call_custom_handler(query, params, conn_id)

    @contextmanager
    def readonly_sandbox(self, *, repeatable_read: bool = False) -> Iterator[Any]:
        self._next_conn_id += 1
        conn_id = self._next_conn_id
        mode = "REPEATABLE_READ_RO" if repeatable_read else "RO"
        self.sandbox_modes.append(mode)
        cur = ScriptedCursor(conn_id, self._dispatch, self.executed_log)
        try:
            yield cur
        except BaseException as exc:
            raise map_pg_exception(exc, self.config) from exc

    @contextmanager
    def write_explain_rollback_sandbox(self) -> Iterator[Any]:
        if not self.config.allow_write_analyze:
            raise DiagnosticToolError(
                error_code=ErrorCode.WRITE_ANALYZE_DISABLED,
                message="EXPLAIN ANALYZE on write statements is disabled by default.",
                hint="Write DML execution is blocked by default.",
                next_action="Use mode='estimate' or mode='generic'.",
            )
        self._next_conn_id += 1
        conn_id = self._next_conn_id
        self.sandbox_modes.append("WRITE_ROLLBACK")
        cur = ScriptedCursor(conn_id, self._dispatch, self.executed_log)
        try:
            yield cur
        except BaseException as exc:
            raise map_pg_exception(exc, self.config) from exc
