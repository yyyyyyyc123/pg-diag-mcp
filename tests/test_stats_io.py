"""Offline unit tests for PostgreSQL 18 statistics export/restore (`stats_io.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pg_diag_mcp.bench.stats_io import (
    _restore_on_cursor,
    load_stats_snapshot,
    save_stats_snapshot,
)


def test_stats_snapshot_roundtrip_and_pg18_restore_sql(tmp_path: Path) -> None:
    sample_snapshot = {
        "format_version": 1,
        "source_pg_version_num": 180007,
        "scope": "tables",
        "schemas": ["public"],
        "target_tables": ["orders"],
        "relations": [
            {
                "schemaname": "public",
                "relname": "orders",
                "relkind": "r",
                "relpages": 4200,
                "reltuples": 300000.0,
                "relallvisible": 4200,
                "relallfrozen": 4200,
            }
        ],
        "attributes": [
            {
                "schemaname": "public",
                "relname": "orders",
                "attname": "status",
                "inherited": False,
                "null_frac": 0.0,
                "avg_width": 9,
                "n_distinct": 5.0,
                "most_common_vals": "{completed,shipped,cancelled,pending,disputed}",
                "most_common_freqs": [0.78, 0.10, 0.08, 0.03, 0.01],
                "correlation": 0.12,
            }
        ],
    }

    out_file = save_stats_snapshot(sample_snapshot, tmp_path / "orders_stats.json")
    loaded = load_stats_snapshot(out_file)
    assert loaded == sample_snapshot

    executed: list[tuple[str, Any]] = []
    cur = MagicMock()

    def side_effect(sql: str, params: Any = None) -> None:
        executed.append((" ".join(sql.split()), params))

    cur.execute.side_effect = side_effect
    cur.fetchall.side_effect = [
        # indexes of the table (captured before clearing); scenario_idx is not in the snapshot
        [("public", "scenario_idx", 7, 1234.0, 0, 0)],
        [("id",), ("status",)],  # pg_attribute columns for clear
        [("orders_pkey",), ("scenario_idx",)],  # pg_index indexes for clear
    ]
    cur.fetchone.side_effect = [
        (180007,),  # SHOW server_version_num
        (True,),  # pg_restore_relation_stats (orders)
        (True,),  # pg_restore_relation_stats (preserved scenario_idx)
        (True,),  # pg_restore_attribute_stats
    ]

    counts = _restore_on_cursor(cur, loaded, clear_existing=True)
    assert counts == {
        "restored_relations": 2,
        "restored_attributes": 1,
        "skipped_missing_relations": 0,
    }
    # The index created after the snapshot keeps the stats CREATE INDEX computed for it.
    preserved = [p for q, p in executed if "pg_restore_relation_stats" in q and p[1] == "scenario_idx"]
    assert preserved and preserved[0][3:5] == (7, 1234.0)

    sql_log = "\n".join(q for q, _ in executed)
    assert "pg_clear_attribute_stats" in sql_log
    assert "pg_clear_relation_stats" in sql_log
    assert "pg_restore_relation_stats" in sql_log
    assert "pg_restore_attribute_stats" in sql_log


def test_restore_rejects_pre_pg18_server() -> None:
    cur = MagicMock()
    cur.fetchone.return_value = (170002,)
    with pytest.raises(RuntimeError, match="PostgreSQL 18"):
        _restore_on_cursor(cur, {"relations": [], "attributes": []}, clear_existing=False)


def test_freeze_as_template_uses_vacuum_freeze_without_analyze() -> None:
    from pg_diag_mcp.bench.db_manager import TemplateCloneManager

    executed: list[str] = []
    cur = MagicMock()
    cur.execute.side_effect = lambda q, p=None: executed.append(
        q.as_string(None) if hasattr(q, "as_string") else str(q)
    )
    cur.fetchone.return_value = (0,)
    cur.__enter__.return_value = cur
    cur.__exit__.return_value = False

    conn = MagicMock()
    conn.cursor.return_value = cur
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False

    mgr = TemplateCloneManager("postgresql://bench_admin:pw@localhost:54329/postgres")
    with patch("psycopg.connect", return_value=conn):
        mgr.freeze_as_template("bench_template", run_vacuum_freeze=True)

    assert "VACUUM (FREEZE)" in executed
    assert not any("ANALYZE" in s.upper() for s in executed)
