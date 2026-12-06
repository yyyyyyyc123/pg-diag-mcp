"""Deterministic template database freeze and per-trial isolated clone manager.

Guarantees benchmark reproducibility on PostgreSQL 18 by:
1. Running `VACUUM (FREEZE)` (without `ANALYZE`) on the seeded template database so all
   visibility-map (`all_visible` / `all_frozen`) bits are set without random sampling drift.
2. Restoring pre-exported reference statistics via `pg_restore_relation_stats` and
   `pg_restore_attribute_stats` (or per-scenario statistics inside cloned databases).
3. Marking the seeded database `IS_TEMPLATE = true` and `ALLOW_CONNECTIONS = false`.
4. Cloning a fresh per-trial database via `CREATE DATABASE ... TEMPLATE ... STRATEGY FILE_COPY`
   and dropping it `WITH (FORCE)` afterward.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")
_VALID_STRATEGIES = {"FILE_COPY", "WAL_LOG"}


def validate_identifier(name: str) -> str:
    """Validate a PostgreSQL identifier to prevent malformed DDL targets."""
    if not _IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Invalid PostgreSQL identifier {name!r}; must match {_IDENTIFIER_RE.pattern}"
        )
    return name


def replace_dsn_dbname(dsn: str, dbname: str) -> str:
    """Return a copy of a PostgreSQL URI DSN pointing at `dbname`."""
    validate_identifier(dbname)
    parts = urlsplit(dsn)
    if not parts.scheme.startswith("postgres"):
        raise ValueError(f"Expected a postgresql:// URI DSN, got scheme {parts.scheme!r}")
    return urlunsplit((parts.scheme, parts.netloc, f"/{dbname}", parts.query, parts.fragment))


def reset_statement_stats_for_db(cur: psycopg.Cursor, dbid: int) -> None:
    """pg_stat_statements_reset for one database on an autocommit admin cursor (no-op if the
    extension is not installed in the connected database)."""
    try:
        # The reset call would otherwise be recorded itself, right after it ran.
        cur.execute("SET pg_stat_statements.track = 'none'")
        cur.execute("SELECT pg_stat_statements_reset(0::oid, %s::oid, 0::bigint)", (dbid,))
    except psycopg.Error:
        pass


@dataclass(frozen=True)
class ClonedDatabase:
    """Connection metadata for an isolated per-trial cloned database."""

    db_name: str
    template_db: str
    admin_dsn: str
    readonly_dsn: str


class TemplateCloneManager:
    """Manages template database freezing and isolated per-trial database clones."""

    def __init__(self, admin_dsn: str, readonly_base_dsn: str | None = None) -> None:
        self.admin_dsn = admin_dsn
        self.readonly_base_dsn = readonly_base_dsn

    def _connect_admin(self, dbname: str | None = None) -> psycopg.Connection:
        dsn = replace_dsn_dbname(self.admin_dsn, dbname) if dbname else self.admin_dsn
        return psycopg.connect(dsn, autocommit=True)

    def ensure_bench_roles(
        self,
        app_role: str = "bench_app",
        app_password: str = "bench_app_pass",
    ) -> None:
        """Idempotently create the workload-replay role (mirrors docker initdb `1b`)."""
        validate_identifier(app_role)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (app_role,))
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL(
                        "CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB "
                        "NOCREATEROLE NOREPLICATION NOBYPASSRLS"
                    ).format(sql.Identifier(app_role), sql.Literal(app_password))
                )
            cur.execute(
                sql.SQL("GRANT pg_read_all_data TO {}").format(sql.Identifier(app_role))
            )
            cur.execute(
                sql.SQL("ALTER ROLE {} SET statement_timeout = '60s'").format(
                    sql.Identifier(app_role)
                )
            )

    def database_exists(self, db_name: str) -> bool:
        validate_identifier(db_name)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
            return cur.fetchone() is not None

    def terminate_connections(self, db_name: str) -> int:
        """Terminate all other sessions connected to `db_name`."""
        validate_identifier(db_name)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*)
                FROM (
                    SELECT pg_terminate_backend(pid)
                    FROM pg_stat_activity
                    WHERE datname = %s
                      AND pid <> pg_backend_pid()
                ) AS terminated
                """,
                (db_name,),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def unfreeze_template(self, db_name: str) -> None:
        """Allow connections and mutations on an existing template database for re-seeding."""
        validate_identifier(db_name)
        if not self.database_exists(db_name):
            return
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "ALTER DATABASE {} WITH IS_TEMPLATE = false ALLOW_CONNECTIONS = true"
                ).format(sql.Identifier(db_name))
            )

    def freeze_as_template(self, db_name: str, run_vacuum_freeze: bool = True) -> None:
        """Run VACUUM (FREEZE) (NEVER ANALYZE) and lock `db_name` as a read-only template."""
        validate_identifier(db_name)
        if run_vacuum_freeze:
            with self._connect_admin(dbname=db_name) as db_conn, db_conn.cursor() as cur:
                # Strictly VACUUM (FREEZE) without ANALYZE so imported pg_statistic / pg_class
                # reference stats are preserved intact while freezing tuple XIDs & VM bits.
                cur.execute("VACUUM (FREEZE)")
                cur.execute("CHECKPOINT")

        self.terminate_connections(db_name)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "ALTER DATABASE {} WITH IS_TEMPLATE = true ALLOW_CONNECTIONS = false"
                ).format(sql.Identifier(db_name))
            )
            cur.execute("CHECKPOINT")

    def clone_database(
        self,
        template_db: str,
        target_db: str,
        strategy: str = "FILE_COPY",
    ) -> ClonedDatabase:
        """Clone `target_db` from `template_db` and reset `pg_stat_statements` for it."""
        validate_identifier(template_db)
        validate_identifier(target_db)
        strategy_upper = strategy.upper()
        if strategy_upper not in _VALID_STRATEGIES:
            raise ValueError(f"Unsupported clone strategy {strategy!r}; choose {_VALID_STRATEGIES}")
        if template_db == target_db:
            raise ValueError("target_db must differ from template_db")

        self.terminate_connections(template_db)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(target_db))
            )
            cur.execute(
                sql.SQL("CREATE DATABASE {} WITH TEMPLATE {} STRATEGY {}").format(
                    sql.Identifier(target_db),
                    sql.Identifier(template_db),
                    sql.SQL(strategy_upper),
                )
            )
            cur.execute(
                sql.SQL(
                    "ALTER DATABASE {} WITH IS_TEMPLATE = false ALLOW_CONNECTIONS = true"
                ).format(sql.Identifier(target_db))
            )
            # Clear any leftover statement stats tied to the new database OID if extension exists
            cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'pg_stat_statements'")
            if cur.fetchone() is not None:
                cur.execute(
                    """
                    SELECT pg_stat_statements_reset(0::oid, oid, 0::bigint)
                    FROM pg_database
                    WHERE datname = %s
                    """,
                    (target_db,),
                )

        admin_clone_dsn = replace_dsn_dbname(self.admin_dsn, target_db)
        readonly_clone_dsn = (
            replace_dsn_dbname(self.readonly_base_dsn, target_db)
            if self.readonly_base_dsn
            else admin_clone_dsn
        )
        return ClonedDatabase(
            db_name=target_db,
            template_db=template_db,
            admin_dsn=admin_clone_dsn,
            readonly_dsn=readonly_clone_dsn,
        )

    def drop_database(self, target_db: str) -> None:
        """Force-drop a cloned trial database and forget its pg_stat_statements entries.

        pg_stat_statements is instance-wide and keeps entries of dropped databases: thousands
        of them piled up over test / validate / dry runs, so a role that reads the raw view
        (Profile E) saw earlier scenarios' queries and even their fault-injection SQL, and at
        `pg_stat_statements.max` the least-called entries -- a target called 8 times -- were
        evicted during a trial.
        """
        validate_identifier(target_db)
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute("SELECT oid FROM pg_database WHERE datname = %s", (target_db,))
            row = cur.fetchone()
            cur.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(target_db))
            )
            if row is not None:
                reset_statement_stats_for_db(cur, int(row[0]))

    def purge_orphan_statement_stats(self) -> int:
        """Reset pg_stat_statements entries of databases that no longer exist."""
        with self._connect_admin() as conn, conn.cursor() as cur:
            try:
                cur.execute(
                    "SELECT DISTINCT dbid FROM pg_stat_statements "
                    "WHERE dbid NOT IN (SELECT oid FROM pg_database)"
                )
            except psycopg.Error:
                return 0  # extension not available in the maintenance database
            dbids = [int(r[0]) for r in cur.fetchall()]
            for dbid in dbids:
                reset_statement_stats_for_db(cur, dbid)
            return len(dbids)

    def reset_maintenance_db_statement_stats(self) -> None:
        """Forget statements recorded in the admin's maintenance database (the runner's own
        ranking / setup probes), which a raw pg_stat_statements reader would otherwise see."""
        with self._connect_admin() as conn, conn.cursor() as cur:
            cur.execute("SET pg_stat_statements.track = 'none'")
            cur.execute("SELECT oid FROM pg_database WHERE datname = current_database()")
            reset_statement_stats_for_db(cur, int(cur.fetchone()[0]))

    @contextmanager
    def isolated_trial_db(
        self,
        template_db: str = "bench_template",
        prefix: str = "bench_trial",
        strategy: str = "FILE_COPY",
    ) -> Iterator[ClonedDatabase]:
        """Context manager creating a fresh cloned DB per benchmark trial and dropping on exit."""
        validate_identifier(prefix)
        short_id = uuid.uuid4().hex[:10]
        target_db = f"{prefix}_{short_id}"[:63]
        cloned = self.clone_database(
            template_db=template_db,
            target_db=target_db,
            strategy=strategy,
        )
        try:
            yield cloned
        finally:
            self.drop_database(target_db)
