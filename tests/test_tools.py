"""Unit tests covering all 7 diagnostic tools, same-connection hypopg, float tolerance, & Profile E."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.db import DatabaseManager
from pg_diag_mcp.server import DiagnosticService
from pg_diag_mcp.tools.baseline import BASELINE_FALLBACK_CHAR_LIMIT
from pg_diag_mcp.tools.query_comparator import multiset_rows_equivalent_with_tolerance
from tests.conftest import FakeColumn, FakeDatabaseManager


def _sample_explain_plan(
    *,
    node_type: str = "Seq Scan",
    index_name: str | None = None,
    total_cost: float = 1200.0,
    hit_blocks: int = 800,
    read_blocks: int = 200,
    actual_rows: int = 250,
    analyzed: bool = False,
) -> list[dict[str, Any]]:
    plan: dict[str, Any] = {
        "Node Type": node_type,
        "Relation Name": "orders",
        "Startup Cost": 0.0,
        "Total Cost": total_cost,
        "Plan Rows": 250,
        "Shared Hit Blocks": hit_blocks,
        "Shared Read Blocks": read_blocks,
    }
    if index_name:
        plan["Index Name"] = index_name
    if analyzed:
        plan["Actual Rows"] = actual_rows
        plan["Actual Loops"] = 1
        plan["Actual Total Time"] = 5.2
    doc: dict[str, Any] = {"Plan": plan, "Planning Time": 0.15}
    if analyzed:
        doc["Execution Time"] = 5.4
    return [doc]


def test_db_overview_tool() -> None:
    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "current_database() AS db_name" in query:
            return [{"db_name": "bench_trial_1", "full_version": "PostgreSQL 17.2"}], None
        if "FROM pg_extension" in query:
            return [
                {"extname": "pg_stat_statements", "extversion": "1.11"},
                {"extname": "hypopg", "extversion": "1.4.1"},
            ], None
        if "FROM pg_settings" in query and "boot_val" in query:
            return [{"name": "enable_nestloop", "setting": "off", "unit": None, "source": "database"}], None
        if "FROM pg_settings" in query:
            return [{"name": "autovacuum", "setting": "off", "unit": None}], None
        if "FROM pg_stat_database" in query:
            return [
                {
                    "db_bytes": 104857600,
                    "db_size_pretty": "100 MB",
                    "blks_hit": 990,
                    "blks_read": 10,
                    "cache_hit_pct": 99.0,
                    "temp_files": 0,
                    "temp_bytes": 0,
                    "deadlocks": 0,
                }
            ], None
        if "ORDER BY pg_total_relation_size" in query:
            return [
                {
                    "schemaname": "public",
                    "table_name": "orders",
                    "total_bytes": 80000000,
                    "total_size": "76 MB",
                    "est_rows": 3000000,
                    "n_live_tup": 3000000,
                    "n_dead_tup": 0,
                    "dead_tup_pct": 0.0,
                    "n_mod_since_analyze": 0,
                    "seq_scan": 12,
                    "idx_scan": 500,
                    "last_analyzed_at": None,
                }
            ], None
        if "unused_non_unique_indexes" in query:
            return [{"unused_non_unique_indexes": 1}], None
        return [], None

    svc = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"), FakeDatabaseManager(handler=handler)
    )
    res = svc.db_overview()
    assert res["ok"] is True
    assert res["pg_major_version"] == 17
    assert res["supports_generic_plan"] is True
    assert res["extensions"]["hypopg"]["installed"] is True
    assert res["top_tables"][0]["table"] == "orders"
    # Non-default planner settings are listed in the default (summary) output with their
    # source, so a database-level `enable_nestloop = off` is visible without detail="full".
    assert res["non_default_planner_settings"] == {
        "enable_nestloop": {"value": "off", "source": "database"}
    }


def test_explain_summary_keeps_planner_settings() -> None:
    from pg_diag_mcp.plan_analyzer import summarize_explain_json

    doc = {
        "Plan": {"Node Type": "Seq Scan", "Relation Name": "t", "Total Cost": 1.0, "Plan Rows": 1},
        "Settings": {"enable_nestloop": "off"},
    }
    out = summarize_explain_json([doc], mode="estimate", detail="summary")
    assert out["planner_settings"] == {"enable_nestloop": "off"}


def test_find_slow_queries_degradation_order_and_pagination() -> None:
    svc_no_ext = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"),
        FakeDatabaseManager(extensions=set()),
    )
    err_res = svc_no_ext.find_slow_queries()
    assert err_res["ok"] is False
    assert err_res["error"]["error_code"] == "EXT_MISSING_PG_STAT_STATEMENTS"
    next_act = err_res["error"]["next_action"]
    # Verify exact 3-step degradation order & caveats are present
    idx_user_sql = next_act.index("sql=...")
    idx_auto_explain = next_act.index("auto_explain")
    idx_activity = next_act.index("pg_stat_activity")
    assert idx_user_sql < idx_auto_explain < idx_activity
    assert "pg_read_all_stats" in next_act

    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "FROM pg_stat_statements" in query:
            return [
                {
                    "query_id": "-8123456789012345678",
                    "calls": 50,
                    "total_exec_time_ms": 2500.0,
                    "mean_exec_time_ms": 50.0,
                    "max_exec_time_ms": 90.0,
                    "total_rows": 500,
                    "shared_blks_hit": 40000,
                    "shared_blks_read": 5000,
                    "total_shared_buffers": 45000,
                    "temp_blks_written": 0,
                    "query": "SELECT * FROM orders WHERE user_id = $1",
                },
                {
                    "query_id": "2222222222222222222",
                    "calls": 10,
                    "total_exec_time_ms": 800.0,
                    "mean_exec_time_ms": 80.0,
                    "max_exec_time_ms": 120.0,
                    "total_rows": 10,
                    "shared_blks_hit": 9000,
                    "shared_blks_read": 0,
                    "total_shared_buffers": 9000,
                    "temp_blks_written": 0,
                    "query": "SELECT * FROM products WHERE title LIKE '%Pro%'",
                },
                {
                    "query_id": "3333333333333333333",
                    "calls": 5,
                    "total_exec_time_ms": 100.0,
                    "mean_exec_time_ms": 20.0,
                    "max_exec_time_ms": 25.0,
                    "total_rows": 5,
                    "shared_blks_hit": 500,
                    "shared_blks_read": 0,
                    "total_shared_buffers": 500,
                    "temp_blks_written": 0,
                    "query": "SELECT 1",
                },
            ], None
        return [], None

    svc = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"), FakeDatabaseManager(handler=handler)
    )
    page1 = svc.find_slow_queries(page_size=2)
    assert page1["ok"] is True
    assert page1["returned_count"] == 2
    assert page1["truncated"] is True
    assert page1["next_cursor"] is not None


def test_explain_query_generic_pg17_vs_pg15_and_write_dml_gate() -> None:
    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if query.lstrip().startswith("EXPLAIN"):
            return [{"QUERY PLAN": _sample_explain_plan(analyzed="ANALYZE" in query)}], None
        return [], None

    svc_17 = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"),
        FakeDatabaseManager(version_num=170002, handler=handler),
    )
    ok_gen = svc_17.explain_query(sql="SELECT * FROM orders WHERE user_id = $1", mode="generic")
    assert ok_gen["ok"] is True
    assert ok_gen["plan"]["summary_metrics"]["mode"] == "generic"

    svc_15 = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"),
        FakeDatabaseManager(version_num=150006, handler=handler),
    )
    err_15 = svc_15.explain_query(sql="SELECT * FROM orders WHERE user_id = $1", mode="generic")
    assert err_15["ok"] is False
    assert err_15["error"]["error_code"] == "PG_VERSION_UNSUPPORTED_GENERIC_PLAN"

    blocked_upd = svc_17.explain_query(
        sql="UPDATE orders SET status = 'shipped' WHERE id = 10", mode="analyze"
    )
    assert blocked_upd["ok"] is False
    assert blocked_upd["error"]["error_code"] == "WRITE_ANALYZE_DISABLED"

    cfg_allow = ServerConfig(dsn="postgresql://localhost/db", allow_write_analyze=True)
    fake_db_allow = FakeDatabaseManager(config=cfg_allow, version_num=170002, handler=handler)
    svc_allow = DiagnosticService(cfg_allow, fake_db_allow)
    allowed_upd = svc_allow.explain_query(
        sql="UPDATE orders SET status = 'shipped' WHERE id = 10", mode="analyze"
    )
    assert allowed_upd["ok"] is True
    assert fake_db_allow.sandbox_modes == ["WRITE_ROLLBACK"]


def test_get_query_context_aggregates_without_hardcoded_conclusions() -> None:
    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "FROM pg_stat_statements" in query:
            return [{"query": "SELECT * FROM orders WHERE user_id = $1"}], None
        if query.lstrip().startswith("EXPLAIN"):
            return [{"QUERY PLAN": _sample_explain_plan()}], None
        if "FROM pg_class c" in query:
            return [
                {
                    "relid": 16384,
                    "schema_name": "public",
                    "table_name": "orders",
                    "relkind": "r",
                    "planner_est_rows": 3000000,
                    "planner_relpages": 42000,
                    "total_bytes": 350000000,
                    "total_size": "334 MB",
                    "heap_size": "310 MB",
                    "indexes_size": "24 MB",
                }
            ], None
        if "FROM pg_attribute a" in query:
            return [
                {
                    "column_name": "id",
                    "data_type": "bigint",
                    "nullable": False,
                    "default_expr": None,
                },
                {
                    "column_name": "user_id",
                    "data_type": "bigint",
                    "nullable": False,
                    "default_expr": None,
                },
            ], None
        if "FROM pg_index ix" in query:
            return [
                {
                    "index_name": "orders_pkey",
                    "access_method": "btree",
                    "is_primary": True,
                    "is_unique": True,
                    "is_valid": True,
                    "index_size": "24 MB",
                    "index_bytes": 24000000,
                    "idx_scan": 120,
                    "idx_tup_read": 120,
                    "idx_tup_fetch": 120,
                    "index_def": "CREATE UNIQUE INDEX orders_pkey ON public.orders USING btree (id)",
                }
            ], None
        if "FROM pg_stat_user_tables" in query:
            return [
                {
                    "seq_scan": 45,
                    "seq_tup_read": 90000000,
                    "idx_scan": 120,
                    "idx_tup_fetch": 120,
                    "n_live_tup": 3000000,
                    "n_dead_tup": 1200,
                    "n_mod_since_analyze": 500,
                    "last_vacuum": None,
                    "last_autovacuum": None,
                    "last_analyze": None,
                    "last_autoanalyze": None,
                }
            ], None
        if "est_row_data_bytes" in query:
            return [{"est_row_data_bytes": 96}], None
        if "FROM pg_stats" in query:
            return [
                {
                    "column_name": "user_id",
                    "null_frac": 0.0,
                    "n_distinct": 450000.0,
                    "avg_width": 8,
                    "correlation": 0.02,
                    "mcv_text": "{1,2,3}",
                    "mcf_text": "{0.01,0.008,0.005}",
                }
            ], None
        return [], None

    svc = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"), FakeDatabaseManager(handler=handler)
    )
    ctx = svc.get_query_context(query_id="987654321")
    assert ctx["ok"] is True
    assert ctx["explain_mode_used"] == "generic"
    assert len(ctx["referenced_tables"]) == 1
    assert "root_cause" not in ctx
    assert "recommendations" not in ctx


def test_simulate_indexes_same_connection_invariant_and_max_3_cap() -> None:
    # Model backend-local hypopg memory strictly scoped per connection_id!
    # If EXPLAIN ran on a different connection from hypopg_create_index, `conn_hypo[conn_id]`
    # would be empty and the planner would NOT see the hypothetical index!
    conn_hypo_state: dict[int, list[str]] = {}

    def handler(
        query: str, params: Any, conn_id: int
    ) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "hypopg_reset()" in query:
            conn_hypo_state[conn_id] = []
            return [{"hypopg_reset": None}], None
        if "FROM hypopg_create_index" in query:
            idx_name = "<99901>btree_orders_user_id"
            conn_hypo_state.setdefault(conn_id, []).append(idx_name)
            return [
                {
                    "indexrelid": 99901,
                    "indexname": idx_name,
                    "est_size": "64 MB",
                    "est_bytes": 67_108_864,
                }
            ], None
        if query.lstrip().startswith("EXPLAIN"):
            active_hypo = conn_hypo_state.get(conn_id, [])
            if active_hypo:
                return [
                    {
                        "QUERY PLAN": _sample_explain_plan(
                            node_type="Index Scan",
                            index_name=active_hypo[0],
                            total_cost=14.5,
                        )
                    }
                ], None
            return [
                {"QUERY PLAN": _sample_explain_plan(node_type="Seq Scan", total_cost=45000.0)}
            ], None
        return [], None

    fake_db = FakeDatabaseManager(handler=handler)
    svc = DiagnosticService(ServerConfig(dsn="postgresql://localhost/db"), fake_db)

    # 1. Rejects > 3 candidate indexes
    too_many = svc.simulate_indexes(
        sql="SELECT * FROM orders WHERE user_id = 42",
        index_ddls=[f"CREATE INDEX idx_{i} ON orders (user_id)" for i in range(4)],
    )
    assert too_many["ok"] is False
    assert too_many["error"]["error_code"] == "INVALID_INPUT"

    # 2. Executes hypopg_reset -> baseline EXPLAIN -> hypopg_create_index -> after EXPLAIN -> hypopg_reset
    #    on the EXACT SAME connection_id, and cleans up backend-local hypopg memory afterward
    sim = svc.simulate_indexes(
        sql="SELECT * FROM orders WHERE user_id = 42",
        index_ddls=["CREATE INDEX CONCURRENTLY idx_orders_user_id ON orders (user_id)"],
    )
    assert sim["ok"] is True
    assert sim["cost_comparison"]["any_hypothetical_index_used"] is True
    assert sim["cost_comparison"]["total_proposed_index_bytes"] == 67_108_864
    assert sim["cost_comparison"]["chosen_index_bytes"] == 67_108_864

    used_conn_ids = {cid for cid, _, _ in fake_db.executed_log}
    assert len(used_conn_ids) == 1, f"Expected single connection for hypopg, got {used_conn_ids}"
    only_cid = next(iter(used_conn_ids))
    assert conn_hypo_state[only_cid] == []

    # 3. Also verify real DatabaseManager.readonly_sandbox checks out pool.connection() exactly once
    real_db = DatabaseManager(ServerConfig(dsn="postgresql://localhost/db"))
    mock_pool = MagicMock()
    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_pool.connection.return_value.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    real_db._pool = mock_pool
    with real_db.readonly_sandbox() as c:
        c.execute("SELECT hypopg_create_index('CREATE INDEX ON orders (user_id)')")
        c.execute("EXPLAIN SELECT * FROM orders WHERE user_id = 1")
    assert mock_pool.connection.call_count == 1


def test_multiset_float_tolerance_and_compare_queries() -> None:
    # Direct unit checks on tolerance-aware multiset matcher (shuffled rows, duplicate multiplicity, NaN)
    rows_a = [
        ("us-east", 100.00000001, float("nan")),
        ("us-west", 50.0, 1.0),
        ("us-west", 50.0, 1.0),
    ]
    rows_b = [
        ("us-west", 50.000000004, 1.0),
        ("us-east", 100.00000002, float("nan")),
        ("us-west", 49.999999996, 1.0),
    ]
    assert multiset_rows_equivalent_with_tolerance(rows_a, rows_b, [1, 2]) is True

    # Multiplicity mismatch ({A, A, B} vs {A, B, B}) MUST fail
    rows_bad_mult = [
        ("us-east", 100.0, float("nan")),
        ("us-east", 100.0, float("nan")),
        ("us-west", 50.0, 1.0),
    ]
    assert multiset_rows_equivalent_with_tolerance(rows_a, rows_bad_mult, [1, 2]) is False

    # Difference exceeding tolerance MUST fail
    rows_bad_tol = [
        ("us-east", 100.05, float("nan")),
        ("us-west", 50.0, 1.0),
        ("us-west", 50.0, 1.0),
    ]
    assert multiset_rows_equivalent_with_tolerance(rows_a, rows_bad_tol, [1, 2]) is False

    # Full compare_queries flow with float8 column (OID 701)
    explain_step = [0]
    select_step = [0]

    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if query.lstrip().startswith("EXPLAIN"):
            explain_step[0] += 1
            if explain_step[0] == 1:
                return [
                    {
                        "QUERY PLAN": _sample_explain_plan(
                            node_type="Seq Scan",
                            total_cost=9000.0,
                            hit_blocks=4800,
                            read_blocks=200,
                            actual_rows=2,
                            analyzed=True,
                        )
                    }
                ], None
            return [
                {
                    "QUERY PLAN": _sample_explain_plan(
                        node_type="Index Scan",
                        index_name="idx_orders_created",
                        total_cost=25.0,
                        hit_blocks=12,
                        read_blocks=0,
                        actual_rows=2,
                        analyzed=True,
                    )
                }
            ], None
        if "_q_arity LIMIT 0" in query:
            # 25 = text, 701 = float8
            return [], [FakeColumn("region", 25), FakeColumn("avg_total", 701)]
        select_step[0] += 1
        if select_step[0] == 1:
            return [
                {"region": "us-east", "avg_total": 123.45678901},
                {"region": "eu-central", "avg_total": 88.0},
            ], None
        return [
            {"region": "eu-central", "avg_total": 88.000000001},
            {"region": "us-east", "avg_total": 123.45678902},
        ], None

    fake_db = FakeDatabaseManager(handler=handler)
    svc = DiagnosticService(ServerConfig(dsn="postgresql://localhost/db"), fake_db)
    cmp_res = svc.compare_queries(
        original_sql="SELECT shipping_region AS region, avg(total_cents::float8) AS avg_total FROM orders GROUP BY shipping_region",
        rewritten_sql="SELECT shipping_region AS region, sum(total_cents::float8)/count(*) AS avg_total FROM orders GROUP BY shipping_region",
    )
    assert cmp_res["ok"] is True
    assert cmp_res["equivalence"]["comparison_method"] == "multiset_with_float_tolerance"
    assert cmp_res["equivalence"]["results_identical"] is True
    assert cmp_res["performance_delta"]["shared_buffers_reduction_pct"] == 99.76


def test_profile_e_execute_sql_enforces_50k_char_fallback_truncation() -> None:
    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        big_rows = [{"id": i, "payload": "x" * 500} for i in range(200)]
        return big_rows, [FakeColumn("id", 20), FakeColumn("payload", 25)]

    cfg_e = ServerConfig(dsn="postgresql://localhost/db", ablation_profile="E")
    svc = DiagnosticService(cfg_e, FakeDatabaseManager(config=cfg_e, handler=handler))
    res = svc.execute_sql("SELECT id, payload FROM orders")
    serialized = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
    assert res["ok"] is True
    assert res["truncated"] is True
    assert res["fallback_char_limit"] == BASELINE_FALLBACK_CHAR_LIMIT
    assert len(serialized) <= BASELINE_FALLBACK_CHAR_LIMIT


def test_profile_e_explain_uses_the_same_ast_guard_as_plain_queries() -> None:
    """Profile E used substring matching for EXPLAIN / SHOW: identifiers or literals that merely
    contained a keyword ('last_update ', 'is_delete ') or a function name were rejected, which
    only the baseline arm suffered from. The statement inside EXPLAIN now goes through
    analyze_sql like a plain query."""
    import pytest

    from pg_diag_mcp.errors import DiagnosticToolError
    from pg_diag_mcp.tools.baseline import _ensure_baseline_read_only

    accepted = [
        "EXPLAIN SELECT id FROM orders ORDER BY last_update DESC",
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT 'please DELETE me', is_delete FROM t",
        "explain analyze verbose SELECT 'pg_sleep(1)' AS note",
        "EXPLAIN (FORMAT 'json') WITH x AS (SELECT 1) SELECT * FROM x",
        "SELECT 'DROP TABLE x' AS s",
        "SHOW work_mem",
        "SHOW ALL",
        "SHOW TRANSACTION ISOLATION LEVEL",
    ]
    for q in accepted:
        _ensure_baseline_read_only(q)
    rejected = [
        "EXPLAIN ANALYZE DELETE FROM orders",
        "EXPLAIN (ANALYZE) UPDATE orders SET status = 'x'",
        "EXPLAIN ANALYZE WITH d AS (DELETE FROM orders RETURNING 1) SELECT * FROM d",
        "EXPLAIN ANALYZE SELECT pg_sleep(10)",
        "EXPLAIN SELECT set_config('enable_seqscan', 'off', false)",
        "EXPLAIN CREATE TABLE t AS SELECT 1",
        "EXPLAIN (ANALYZE)",
        "SHOW (work_mem)",
        "DELETE FROM orders",
    ]
    for q in rejected:
        with pytest.raises(DiagnosticToolError):
            _ensure_baseline_read_only(q)


def test_setting_display_never_glues_value_to_block_unit() -> None:
    from pg_diag_mcp.tools.overview import _setting_display

    assert _setting_display({"setting": "196608", "unit": "8kB", "display": "1536MB"}) == "1536MB"
    # Without PostgreSQL's rendering, a block unit must not be read as "1966088kB".
    assert _setting_display({"setting": "196608", "unit": "8kB"}) == "196608 x 8kB"
    assert _setting_display({"setting": "16384", "unit": "kB"}) == "16384kB"
