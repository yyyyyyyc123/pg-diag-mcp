"""Database connection pool and transaction-level read-only / rollback sandboxes."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row
from psycopg.types.string import StrDumperUnknown
from psycopg_pool import ConnectionPool

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode, map_pg_exception

# libpq waits forever by default (the OS gives up on an unreachable host after a minute or more),
# holding a worker thread the whole time. Used unless the DSN or PGCONNECT_TIMEOUT sets one.
DEFAULT_CONNECT_TIMEOUT_S = 5


def connection_kwargs(dsn: str, environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Extra libpq parameters for the pool: a connect_timeout when none is configured."""
    env = os.environ if environ is None else environ
    try:
        explicit = "connect_timeout" in conninfo_to_dict(dsn)
    except psycopg.ProgrammingError:
        explicit = False  # malformed DSN: let the connection attempt report it
    if explicit or env.get("PGCONNECT_TIMEOUT"):
        return {}
    return {"connect_timeout": DEFAULT_CONNECT_TIMEOUT_S}


class _TimeoutGuardedCursor:
    """Cursor proxy that re-applies the sandbox timeouts before every statement.

    The SQL blacklist cannot see inside strings executed by other functions, so a statement
    may still manage to change `statement_timeout` / `lock_timeout` for the rest of the
    transaction. Re-issuing `SET LOCAL` before each statement bounds such a change to the one
    statement that made it; the transaction-level rollback undoes it entirely afterwards.
    """

    def __init__(self, cur: psycopg.Cursor[dict[str, Any]], guard_sql: str) -> None:
        self._cur = cur
        self._guard_sql = guard_sql

    def execute(self, query: Any, params: Any = None, **kwargs: Any) -> _TimeoutGuardedCursor:
        # In a failed transaction only ROLLBACK [TO SAVEPOINT] is accepted; the guard is
        # re-applied by the next statement after the rollback.
        if self._cur.connection.info.transaction_status != TransactionStatus.INERROR:
            self._cur.execute(self._guard_sql)
        self._cur.execute(query, params, **kwargs)
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cur, name)


class DatabaseManager:
    """Manages pooled connections and enforces read-only / rollback transaction sandboxes.

    Defense-in-depth:
    1. Primary boundary: Connects using the read-only PostgreSQL role configured in `dsn`.
    2. Secondary boundary: Wraps every diagnostic query inside an explicit transaction
       with `SET LOCAL statement_timeout`, `SET LOCAL lock_timeout`, `SET LOCAL transaction_read_only = on`
       (except when `allow_write_analyze=True` is explicitly configured for write-DML rollback analysis),
       and ALWAYS issues `ROLLBACK` on exit.
    """

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self._pool: ConnectionPool | None = None
        self._server_version_num: int | None = None

    @staticmethod
    def _configure_connection(conn: psycopg.Connection[Any]) -> None:
        # Send Python `str` parameters with OID 0 (UNSPECIFIED) so PostgreSQL infers
        # exact column types (timestamptz, uuid, bigint, numeric, varchar) on `$n` bindings.
        conn.adapters.register_dumper(str, StrDumperUnknown)

    @staticmethod
    def _reset_connection(conn: psycopg.Connection[Any]) -> None:
        # Runs on every check-in (after the sandbox ROLLBACK). Session-level advisory locks
        # are not released by ROLLBACK; the SQL guard blocks the pg_advisory* functions and
        # this is the second line of defence. An exception here makes the pool discard the
        # connection, which also releases everything it held.
        conn.execute("SELECT pg_advisory_unlock_all()")

    def _ensure_pool(self) -> ConnectionPool:
        if self._pool is None:
            self._pool = ConnectionPool(
                conninfo=self.config.dsn,
                min_size=self.config.pool_min_size,
                max_size=self.config.pool_max_size,
                # prepare_threshold=None: psycopg 3 otherwise server-prepares a statement after
                # 5 executions on a connection, and PostgreSQL may then switch to a generic
                # plan that ignores the parameter values. Repeated compare_queries / explain
                # runs would then silently measure a different plan than the application
                # (which sends unprepared statements) gets, e.g. a fast plan for a target that
                # is slow with its real parameters (seen on dev_003).
                kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None,
                        **connection_kwargs(self.config.dsn)},
                configure=self._configure_connection,
                reset=self._reset_connection,
                open=True,
            )
        return self._pool

    def _timeout_guard_sql(self) -> str:
        return (
            f"SET LOCAL statement_timeout = '{int(self.config.statement_timeout_ms)}ms'; "
            f"SET LOCAL lock_timeout = '{int(self.config.lock_timeout_ms)}ms'"
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    @contextmanager
    def readonly_sandbox(
        self,
        *,
        repeatable_read: bool = False,
    ) -> Iterator[psycopg.Cursor[dict[str, Any]]]:
        """Yield a dict-row cursor inside an explicit READ ONLY transaction that always rolls back."""
        try:
            pool = self._ensure_pool()
            with pool.connection() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    iso = "ISOLATION LEVEL REPEATABLE READ " if repeatable_read else ""
                    cur.execute(f"BEGIN {iso}READ ONLY")
                    try:
                        guard = self._timeout_guard_sql()
                        cur.execute(guard)
                        yield cast(Any, _TimeoutGuardedCursor(cur, guard))
                    finally:
                        try:
                            cur.execute("ROLLBACK")
                        except psycopg.Error:
                            pass
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise map_pg_exception(exc, self.config) from exc

    @contextmanager
    def write_explain_rollback_sandbox(self) -> Iterator[psycopg.Cursor[dict[str, Any]]]:
        """Sandbox for EXPLAIN ANALYZE of write DML when explicitly enabled via config.

        Disabled by default (`config.allow_write_analyze=False`). Always rolls back unconditionally.
        """
        if not self.config.allow_write_analyze:
            raise DiagnosticToolError(
                error_code=ErrorCode.WRITE_ANALYZE_DISABLED,
                message="EXPLAIN ANALYZE on write statements (INSERT/UPDATE/DELETE) is disabled by default.",
                hint=(
                    "Running EXPLAIN ANALYZE on mutating statements executes row modifications "
                    "before rolling back and is blocked by default safety policy."
                ),
                next_action=(
                    "Call explain_query with mode='estimate' or mode='generic', or extract the "
                    "slow WHERE/JOIN subquery as a pure SELECT statement to run mode='analyze'."
                ),
            )
        try:
            pool = self._ensure_pool()
            with pool.connection() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    cur.execute("BEGIN")
                    try:
                        cur.execute("SET LOCAL transaction_read_only = off")
                        guard = self._timeout_guard_sql()
                        cur.execute(guard)
                        yield cast(Any, _TimeoutGuardedCursor(cur, guard))
                    finally:
                        try:
                            cur.execute("ROLLBACK")
                        except psycopg.Error:
                            pass
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise map_pg_exception(exc, self.config) from exc

    def get_server_version_num(self, cur: psycopg.Cursor[dict[str, Any]]) -> int:
        """Return PostgreSQL `server_version_num` (e.g., 170002 for PG 17.2)."""
        if self._server_version_num is None:
            cur.execute("SHOW server_version_num")
            row = cur.fetchone()
            self._server_version_num = int(row["server_version_num"]) if row else 0
        return self._server_version_num

    @staticmethod
    def has_extension(cur: psycopg.Cursor[dict[str, Any]], extname: str) -> bool:
        cur.execute("SELECT 1 AS present FROM pg_extension WHERE extname = %s", (extname,))
        return cur.fetchone() is not None

    @staticmethod
    def lookup_sql_by_query_id(cur: psycopg.Cursor[dict[str, Any]], query_id: str) -> str:
        """Fetch normalized query text from `pg_stat_statements` by stringified `queryid`."""
        if not DatabaseManager.has_extension(cur, "pg_stat_statements"):
            raise DiagnosticToolError(
                error_code=ErrorCode.EXT_MISSING_PG_STAT_STATEMENTS,
                message="Extension 'pg_stat_statements' is not installed in this database.",
                hint=(
                    "Enable shared_preload_libraries='pg_stat_statements' in postgresql.conf "
                    "and run CREATE EXTENSION pg_stat_statements."
                ),
                next_action=(
                    "Follow fallback priority: (1) pass user-provided SQL directly via `sql=...`; "
                    "(2) inspect `auto_explain` or slow query logs (`log_min_duration_statement`); "
                    "(3) check `pg_stat_activity` (point-in-time snapshot only: misses finished slow "
                    "queries and fast high-frequency queries, truncated at `track_activity_query_size`, "
                    "and requires `pg_read_all_stats` privilege)."
                ),
            )
        try:
            qid_int = int(str(query_id).strip())
        except ValueError as exc:
            raise DiagnosticToolError(
                error_code=ErrorCode.INVALID_INPUT,
                message=f"Invalid query_id {query_id!r}; expected a signed 64-bit integer string.",
                hint="Use an exact `query_id` returned by find_slow_queries.",
                next_action="Call find_slow_queries to obtain valid query_id values, or pass `sql` directly.",
            ) from exc

        cur.execute(
            """
            SELECT query
            FROM pg_stat_statements
            WHERE queryid = %s
              AND dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
            LIMIT 1
            """,
            (qid_int,),
        )
        row = cur.fetchone()
        if not row or not row.get("query"):
            raise DiagnosticToolError(
                error_code=ErrorCode.OBJECT_NOT_FOUND,
                message=f"No entry found in pg_stat_statements for query_id={query_id!r}.",
                hint="pg_stat_statements may have been reset or evicted this query.",
                next_action="Call find_slow_queries to list active slow queries, or provide `sql` directly.",
            )
        query_text = str(row["query"])
        if query_text.strip() == "<insufficient privilege>":
            raise DiagnosticToolError(
                error_code=ErrorCode.DB_PERMISSION_DENIED,
                message="Current DB role lacks privilege to read query texts from pg_stat_statements.",
                hint="Grant `pg_read_all_stats` to the diagnostic role (`GRANT pg_read_all_stats TO mcp_readonly`).",
                next_action="Provide the target SQL string directly via `sql=...`.",
            )
        return query_text
