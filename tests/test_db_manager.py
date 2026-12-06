"""Unit tests for deterministic template database cloning & DSN rewriting."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pg_diag_mcp.bench.db_manager import (
    TemplateCloneManager,
    replace_dsn_dbname,
    validate_identifier,
)


def test_validate_identifier_and_replace_dsn() -> None:
    assert validate_identifier("bench_template_01") == "bench_template_01"
    with pytest.raises(ValueError):
        validate_identifier("bad-name; DROP DATABASE x")

    rewritten = replace_dsn_dbname(
        "postgresql://mcp_readonly:secret@127.0.0.1:54329/postgres?connect_timeout=5",
        "bench_trial_abc",
    )
    assert (
        rewritten
        == "postgresql://mcp_readonly:secret@127.0.0.1:54329/bench_trial_abc?connect_timeout=5"
    )


def test_isolated_trial_db_clones_with_file_copy_and_drops_on_exit() -> None:
    executed_queries: list[str] = []

    fake_cur = MagicMock()

    def record_exec(query: Any, params: Any = None) -> None:
        text = query.as_string(None) if hasattr(query, "as_string") else str(query)
        executed_queries.append(" ".join(text.split()))

    fake_cur.execute.side_effect = record_exec
    fake_cur.fetchone.return_value = (1,)
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.__exit__.return_value = False

    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cur
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.__exit__.return_value = False

    mgr = TemplateCloneManager(
        admin_dsn="postgresql://bench_admin:pw@127.0.0.1:54329/postgres",
        readonly_base_dsn="postgresql://mcp_readonly:ro_pw@127.0.0.1:54329/postgres",
    )

    with patch("psycopg.connect", return_value=fake_conn):
        with mgr.isolated_trial_db(template_db="bench_template", prefix="trial") as cloned:
            assert cloned.db_name.startswith("trial_")
            assert cloned.readonly_dsn.endswith(f"/{cloned.db_name}")
            assert "mcp_readonly" in cloned.readonly_dsn

    joined = "\n".join(executed_queries)
    assert "STRATEGY FILE_COPY" in joined
    assert "pg_stat_statements_reset" in joined
    # The clone's pg_stat_statements entries outlive it, so they are reset right after the drop.
    drop_idx = max(i for i, q in enumerate(executed_queries) if q.startswith('DROP DATABASE IF EXISTS "trial_'))
    assert "WITH (FORCE)" in executed_queries[drop_idx]
    assert any("pg_stat_statements_reset" in q for q in executed_queries[drop_idx + 1:])


def test_no_blanket_function_grant_to_mcp_readonly() -> None:
    """Regression: a blanket EXECUTE grant re-enables pg_stat_statements_reset() for mcp_readonly."""
    import importlib.util
    import re
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    initdb_sql = (
        repo / "docker" / "postgres" / "initdb" / "01_roles_and_extensions.sql"
    ).read_text(encoding="utf-8")

    script_path = repo / "scripts" / "seed_ecommerce.py"
    spec = importlib.util.spec_from_file_location("seed_ecommerce_grants", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["seed_ecommerce_grants"] = mod
    spec.loader.exec_module(mod)

    blanket = re.compile(
        r"^\s*GRANT\s+EXECUTE\s+ON\s+ALL\s+FUNCTIONS", re.IGNORECASE | re.MULTILINE
    )
    for name, text in (("initdb", initdb_sql), ("seed SCHEMA_DDL", mod.SCHEMA_DDL)):
        assert not blanket.search(text), f"blanket EXECUTE grant found in {name}"
        assert "REVOKE EXECUTE ON FUNCTION pg_stat_statements_reset" in text, name
    assert "GRANT pg_stat_scan_tables TO mcp_readonly" in initdb_sql


def test_seed_ecommerce_queries_pass_psycopg_placeholder_parser() -> None:
    """Ensure every parameterized SQL statement in seed_ecommerce.py parses cleanly in psycopg3."""
    import importlib.util
    import sys
    from pathlib import Path

    from psycopg._queries import PostgresQuery
    from psycopg.adapt import Transformer

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "seed_ecommerce.py"
    spec = importlib.util.spec_from_file_location("seed_ecommerce", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["seed_ecommerce"] = mod
    spec.loader.exec_module(mod)

    fake_cur = MagicMock()

    def validate_psycopg_placeholders(query: Any, params: Any = None) -> None:
        if params is not None and isinstance(query, str):
            pq = PostgresQuery(Transformer())
            pq.convert(query, params)
            pq.dump(params)

    fake_cur.execute.side_effect = validate_psycopg_placeholders
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.__exit__.return_value = False

    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cur
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.__exit__.return_value = False

    with patch("psycopg.connect", return_value=fake_conn):
        mod.populate_tables("postgresql://localhost/bench_template", mod.SCALE_PRESETS["tiny"])
