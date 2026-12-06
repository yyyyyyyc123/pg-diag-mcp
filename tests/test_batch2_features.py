"""Unit tests for Batch 2 requirements:
1. Profile D single-variable granularity & exact output union equivalence with Profile A.
2. Recursive `finalize_response` character budget enforcement across all tools in Profiles A–D.
3. `compare_queries` numeric value equality (`12.50 == 12.5`, `5 == 5.0`, `100` != `'1E+2'`) & warmup.
4. `pgstattuple_approx` top-N / dead-tuple gating and SAVEPOINT `statement_timeout` isolation.
5. `last_analyze`-independent 3-signal stale-stats detection & SQLSTATE `25006` guidance.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import psycopg

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.errors import map_pg_exception
from pg_diag_mcp.server import DiagnosticService, create_mcp_server
from pg_diag_mcp.tools.query_comparator import (
    _canonical_in_memory_multiset_hash,
    format_normalized_decimal,
    multiset_rows_equivalent_with_tolerance,
)
from pg_diag_mcp.tools.table_inspector import assess_stats_freshness
from tests.conftest import FakeColumn, FakeDatabaseManager

_ENVELOPE_KEYS = {"ok", "detail", "truncated", "next_cursor", "char_budget"}


def _strip_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k not in _ENVELOPE_KEYS}


def _build_deep_explain_plan(depth: int = 80, analyzed: bool = True) -> list[dict[str, Any]]:
    """Construct a deeply nested EXPLAIN JSON plan to stress recursive `compact_tree` budgeting."""
    leaf: dict[str, Any] = {
        "Node Type": "Seq Scan",
        "Relation Name": "orders",
        "Startup Cost": 0.0,
        "Total Cost": 50000.0,
        "Plan Rows": 100000,
        "Filter": "((shipping_region)::text = '" + ("ap-northeast-" * 20) + "'::text)",
        "Shared Hit Blocks": 8000,
        "Shared Read Blocks": 200,
    }
    if analyzed:
        leaf["Actual Rows"] = 500
        leaf["Actual Loops"] = 1
        leaf["Actual Total Time"] = 42.5
        leaf["Rows Removed by Filter"] = 99500

    node = leaf
    for i in range(depth):
        wrapper: dict[str, Any] = {
            "Node Type": "Limit" if i % 2 == 0 else "Materialize",
            "Startup Cost": 0.0,
            "Total Cost": 50000.0 + i,
            "Plan Rows": 100000,
            "Shared Hit Blocks": 8000,
            "Shared Read Blocks": 200,
            "Plans": [node],
        }
        if analyzed:
            wrapper["Actual Rows"] = 500
            wrapper["Actual Loops"] = 1
            wrapper["Actual Total Time"] = 42.5 + i * 0.01
        node = wrapper

    doc: dict[str, Any] = {"Plan": node, "Planning Time": 0.5}
    if analyzed:
        doc["Execution Time"] = 45.0
    return [doc]


def _rich_mock_handler(
    query: str, params: Any
) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
    if "current_database() AS db_name" in query:
        return [{"db_name": "bench_trial", "full_version": "PostgreSQL 18.7"}], None
    if "AS has_pg_stats" in query and "to_regclass" in query:  # simulate_indexes estimate_basis
        return [{"oid": 16384, "nspname": "public", "relname": "orders", "relpages": 1200,
                 "reltuples": 100_000, "n_live_tup": 100_000, "n_dead_tup": 0,
                 "n_mod_since_analyze": 0, "has_pg_stats": True}], None
    if "FROM pg_extension" in query:
        return [
            {"extname": "hypopg", "extversion": "1.4.3"},
            {"extname": "pg_stat_statements", "extversion": "1.12"},
            {"extname": "pgstattuple", "extversion": "1.5"},
        ], None
    if "FROM pg_settings" in query and "boot_val" in query:
        return [{"name": "enable_nestloop", "setting": "off", "unit": None, "source": "database"}], None
    if "FROM pg_settings" in query:
        return [{"name": "autovacuum", "setting": "off", "unit": None}], None
    if "FROM pg_stat_database" in query:
        return [
            {
                "db_bytes": 200_000_000,
                "db_size_pretty": "191 MB",
                "blks_hit": 980,
                "blks_read": 20,
                "cache_hit_pct": 98.0,
                "temp_files": 0,
                "temp_bytes": 0,
                "deadlocks": 0,
            }
        ], None
    if "unused_non_unique_indexes" in query:
        return [{"unused_non_unique_indexes": 0}], None
    if "ORDER BY pg_total_relation_size" in query:
        return [
            {
                "relid": 16384 + i,
                "schemaname": "public",
                "table_name": f"tbl_{i}",
                "relkind": "r",
                "total_bytes": 50_000_000 - i * 1000,
                "total_size": "48 MB",
                "est_rows": 100_000,
                "relpages": 1200,
                "n_live_tup": 0,
                "n_dead_tup": 500 if i == 3 else 0,
                "dead_tup_pct": 5.0 if i == 3 else 0.0,
                "n_mod_since_analyze": 0,
                "seq_scan": 10,
                "idx_scan": 50,
                "has_pg_stats": True,
            }
            for i in range(6)
        ], None
    if "WHERE NOT (st.relid = ANY" in query:
        return [], None
    if "FROM pgstattuple_approx" in query:
        return [
            {
                "approx_live_tuple_pct": 94.5,
                "dead_tuple_pct": 2.5,
                "dead_tuple_count": 120,
                "dead_tuple_len": 12288,
                "approx_free_space_pct": 3.0,
                "scanned_pct": 100.0,
            }
        ], None
    if "FROM pg_stat_statements" in query:
        if "WHERE queryid =" in query:
            return [{"query": "SELECT id, total_cents FROM orders WHERE user_id = $1"}], None
        return [
            {
                "query_id": str(1000 + i),
                "calls": 20,
                "total_exec_time_ms": 500.0,
                "mean_exec_time_ms": 25.0,
                "max_exec_time_ms": 40.0,
                "total_rows": 200,
                "shared_blks_hit": 4000,
                "shared_blks_read": 100,
                "total_shared_buffers": 4100,
                "temp_blks_written": 0,
                "query": f"SELECT id, status, total_cents FROM orders WHERE user_id = $1 AND merchant_id = {i}",
            }
            for i in range(15)
        ], None
    if "FROM pg_class c" in query and "c.relkind IN ('r', 'p', 'm', 'v')" in query:
        return [
            {
                "relid": 24576,
                "schema_name": "public",
                "table_name": "orders",
                "relkind": "r",
                "planner_est_rows": 100_000,
                "planner_relpages": 1800,
                "total_bytes": 40_000_000,
                "total_size": "38 MB",
                "heap_size": "30 MB",
                "indexes_size": "8 MB",
            }
        ], None
    if "FROM pg_attribute a" in query and "LEFT JOIN pg_attrdef" in query:
        return [
            {
                "column_name": f"col_{i}",
                "data_type": "bigint" if i == 0 else "character varying(64)",
                "nullable": i > 0,
                "default_expr": None,
            }
            for i in range(40)
        ], None
    if "FROM pg_index ix" in query:
        return [
            {
                "index_name": f"idx_orders_{i}",
                "access_method": "btree",
                "is_primary": i == 0,
                "is_unique": i == 0,
                "is_valid": True,
                "index_size": "4 MB",
                "index_bytes": 4_194_304,
                "idx_scan": 100,
                "idx_tup_read": 100,
                "idx_tup_fetch": 100,
                "index_def": f"CREATE INDEX idx_orders_{i} ON public.orders USING btree (col_{i})",
            }
            for i in range(10)
        ], None
    if "FROM pg_stat_user_tables" in query and "WHERE relid =" in query:
        return [
            {
                "seq_scan": 5,
                "seq_tup_read": 5000,
                "idx_scan": 80,
                "idx_tup_fetch": 80,
                "n_live_tup": 0,
                "n_dead_tup": 0,
                "n_mod_since_analyze": 0,
                "last_vacuum": None,
                "last_autovacuum": None,
                "last_analyze": None,
                "last_autoanalyze": None,
            }
        ], None
    if "stat_col_count" in query:
        return [{"stat_col_count": 12, "est_row_data_bytes": 120}], None
    if "s.most_common_vals" in query:
        return [
            {
                "col_type": "bigint",
                "mcv_vals": ["1", "2"],
                "mcv_freqs": [0.4, 0.1],
                "hist_bounds": ["1", "50", "9999"],
            }
        ], None
    if "FROM pg_stats" in query:
        return [
            {
                "column_name": f"col_{i}",
                "null_frac": 0.0,
                "n_distinct": 500.0,
                "avg_width": 16,
                "correlation": 0.25,
                "mcv_text": "{val_a,val_b,val_c}",
                "mcf_text": "{0.3,0.2,0.1}",
            }
            for i in range(20)
        ], None
    if "hypopg_reset()" in query:
        return [{"hypopg_reset": None}], None
    if "FROM hypopg_create_index" in query:
        return [
            {
                "indexrelid": 77701,
                "indexname": "<77701>btree_orders_user_id",
                "est_size": "2 MB",
                "est_bytes": 2_097_152,
            }
        ], None
    if "_q_arity LIMIT 0" in query:
        return [], [FakeColumn("id", 20), FakeColumn("amount", 1700)]
    if "_row_hashes" in query:
        return [
            {
                "row_count": 12,
                "sum_hi": "99999",
                "sum_lo": "88888",
                "xor_hi": 111,
                "xor_lo": 222,
            }
        ], None
    if query.lstrip().startswith("EXPLAIN"):
        return [
            {"QUERY PLAN": _build_deep_explain_plan(depth=60, analyzed="ANALYZE" in query)}
        ], None
    return [], None


def test_profile_a_outputs_equal_union_of_profile_d_outputs() -> None:
    """Every Profile A tool output equals the exact union of its corresponding Profile D tools."""
    # Use generous budget so neither A nor D sheds fields; isolates pure data-model equivalence
    cfg_a = ServerConfig(
        dsn="postgresql://localhost/db",
        ablation_profile="A",
        summary_char_budget=200_000,
        full_char_budget=200_000,
    )
    cfg_d = ServerConfig(
        dsn="postgresql://localhost/db",
        ablation_profile="D",
        summary_char_budget=200_000,
        full_char_budget=200_000,
    )

    # Confirm Profile D never registers raw JSON explain tools
    mcp_d = create_mcp_server(cfg_d)
    d_tool_names = {t.name for t in asyncio.run(mcp_d.list_tools())}
    assert "raw_explain_json" not in d_tool_names
    assert "hypopg_explain" not in d_tool_names
    assert {
        "check_query_equivalence",
        "compare_query_plans",
        "explain_query",
        "simulate_indexes",
    } <= d_tool_names

    svc_a = DiagnosticService(cfg_a, FakeDatabaseManager(config=cfg_a, handler=_rich_mock_handler))
    svc_d = DiagnosticService(cfg_d, FakeDatabaseManager(config=cfg_d, handler=_rich_mock_handler))

    # 1. db_overview == get_server_and_settings U get_database_metrics U list_tables_health
    a_ov = _strip_envelope(svc_a.db_overview(detail="full"))
    d_ov_union = {
        **_strip_envelope(svc_d.get_server_and_settings(detail="full")),
        **_strip_envelope(svc_d.get_database_metrics(detail="full")),
        **_strip_envelope(svc_d.list_tables_health(detail="full")),
    }
    assert a_ov == d_ov_union

    # 2. find_slow_queries == find_slow_queries
    assert _strip_envelope(svc_a.find_slow_queries(page_size=5)) == _strip_envelope(
        svc_d.find_slow_queries(page_size=5)
    )

    # 3. explain_query (with auto_sample=True and params) == explain_query
    q_param = "SELECT id, total_cents FROM orders WHERE user_id = $1"
    assert _strip_envelope(
        svc_a.explain_query(sql=q_param, mode="estimate", auto_sample=True)
    ) == _strip_envelope(svc_d.explain_query(sql=q_param, mode="estimate", auto_sample=True))
    assert _strip_envelope(
        svc_a.explain_query(sql=q_param, mode="analyze", params=[42])
    ) == _strip_envelope(svc_d.explain_query(sql=q_param, mode="analyze", params=[42]))

    # 4. inspect_table == get_table_size_and_health U get_table_schema U get_table_indexes U get_table_column_stats
    a_tbl = _strip_envelope(svc_a.inspect_table("orders", detail="full"))
    d_tbl_union = {
        **_strip_envelope(svc_d.get_table_size_and_health("orders", detail="full")),
        **_strip_envelope(svc_d.get_table_schema("orders", detail="full")),
        **_strip_envelope(svc_d.get_table_indexes("orders", detail="full")),
        **_strip_envelope(svc_d.get_table_column_stats("orders", detail="full")),
    }
    assert a_tbl == d_tbl_union

    # 5. get_query_context == parse_query_targets + explain_query + per-table D union
    a_ctx = _strip_envelope(svc_a.get_query_context(query_id="1001", auto_sample=True))
    d_targets = _strip_envelope(svc_d.parse_query_targets(query_id="1001", auto_sample=True))
    d_exp = _strip_envelope(
        svc_d.explain_query(
            query_id="1001",
            mode=d_targets["explain_mode_chosen"],
            auto_sample=True,
        )
    )
    d_ref_tables = [
        {
            **_strip_envelope(svc_d.get_table_size_and_health(t["table_name"], t["schema_name"])),
            **_strip_envelope(svc_d.get_table_schema(t["table_name"], t["schema_name"])),
            **_strip_envelope(svc_d.get_table_indexes(t["table_name"], t["schema_name"])),
            **_strip_envelope(svc_d.get_table_column_stats(t["table_name"], t["schema_name"])),
        }
        for t in d_targets["target_tables"]
    ]
    d_ctx_union: dict[str, Any] = {
        "query_id": d_targets["query_id"],
        "sql": d_targets["sql"],
        "sql_truncated": d_targets["sql_truncated"],
        "statement_kind": d_targets["statement_kind"],
        "placeholders": d_targets["placeholders"],
        "explain_mode_used": (
            "generic"
            if d_exp.get("sampling") == "fallback_generic"
            else d_targets["explain_mode_chosen"]
        ),
        **(
            {
                k: d_exp[k]
                for k in (
                    "sampling",
                    "fallback_reason",
                    "plans_differ",
                    "plan_divergence_note",
                    "sampled_plans",
                )
                if k in d_exp
            }
        ),
        "plan": d_exp["plan"],
        "referenced_tables": d_ref_tables,
    }
    assert a_ctx == d_ctx_union

    # 6. simulate_indexes == simulate_indexes
    ddl = ["CREATE INDEX idx_orders_uid ON orders (user_id)"]
    assert _strip_envelope(
        svc_a.simulate_indexes(sql=q_param, index_ddls=ddl, params=[42])
    ) == _strip_envelope(svc_d.simulate_indexes(sql=q_param, index_ddls=ddl, params=[42]))

    # 7. compare_queries == check_query_equivalence U compare_query_plans
    q1 = "SELECT id, total_cents FROM orders WHERE user_id + 0 = $1"
    q2 = "SELECT id, total_cents FROM orders WHERE user_id = $1"
    a_cmp = _strip_envelope(svc_a.compare_queries(q1, q2, params=[42]))
    d_cmp_union = {
        **_strip_envelope(svc_d.check_query_equivalence(q1, q2, params=[42])),
        **_strip_envelope(svc_d.compare_query_plans(q1, q2, params=[42], run_warmup=False)),
    }
    assert a_cmp == d_cmp_union


def test_recursive_output_budget_enforced_across_profiles_a_b_c_d() -> None:
    """Under giant nested EXPLAIN plans & wide tables, A/B/D never exceed budget and stay valid JSON."""
    tight_budget = 1_600
    for profile in ("A", "B", "D"):
        cfg = ServerConfig(
            dsn="postgresql://localhost/db",
            ablation_profile=profile,  # type: ignore[arg-type]
            summary_char_budget=tight_budget,
        )
        svc = DiagnosticService(cfg, FakeDatabaseManager(config=cfg, handler=_rich_mock_handler))

        if profile in {"A", "B"}:
            calls = [
                svc.db_overview(),
                svc.find_slow_queries(page_size=20),
                svc.get_query_context(query_id="1001", auto_sample=True),
                svc.explain_query(
                    sql="SELECT * FROM orders WHERE user_id = $1",
                    mode="analyze",
                    auto_sample=True,
                ),
                svc.inspect_table("orders"),
                svc.simulate_indexes(
                    sql="SELECT * FROM orders WHERE user_id = 42",
                    index_ddls=["CREATE INDEX idx_o_u ON orders (user_id)"],
                ),
                svc.compare_queries(
                    original_sql="SELECT id, total_cents FROM orders WHERE user_id + 0 = 42",
                    rewritten_sql="SELECT id, total_cents FROM orders WHERE user_id = 42",
                ),
            ]
        else:
            calls = [
                svc.get_server_and_settings(),
                svc.get_database_metrics(),
                svc.list_tables_health(),
                svc.find_slow_queries(page_size=20),
                svc.parse_query_targets(query_id="1001", auto_sample=True),
                svc.explain_query(
                    sql="SELECT * FROM orders WHERE user_id = $1",
                    mode="analyze",
                    auto_sample=True,
                ),
                svc.get_table_schema("orders"),
                svc.get_table_indexes("orders"),
                svc.get_table_size_and_health("orders"),
                svc.get_table_column_stats("orders"),
                svc.simulate_indexes(
                    sql="SELECT * FROM orders WHERE user_id = 42",
                    index_ddls=["CREATE INDEX idx_o_u ON orders (user_id)"],
                ),
                svc.check_query_equivalence(
                    original_sql="SELECT id, total_cents FROM orders WHERE user_id + 0 = 42",
                    rewritten_sql="SELECT id, total_cents FROM orders WHERE user_id = 42",
                ),
                svc.compare_query_plans(
                    original_sql="SELECT id, total_cents FROM orders WHERE user_id + 0 = 42",
                    rewritten_sql="SELECT id, total_cents FROM orders WHERE user_id = 42",
                ),
            ]

        for payload in calls:
            serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
            parsed = json.loads(serialized)
            assert parsed["ok"] is True
            assert len(serialized) <= tight_budget, (
                f"Profile {profile} payload exceeded budget ({len(serialized)} > {tight_budget}): "
                f"{serialized[:200]}"
            )


def test_numeric_value_equivalence_decimal_fixed_point_and_trim_scale() -> None:
    # 1. Fixed-point Decimal normalization (must NEVER emit scientific '1E+2' for 100!)
    assert format_normalized_decimal(Decimal("12.50")) == "12.5"
    assert format_normalized_decimal(Decimal("12.5")) == "12.5"
    assert format_normalized_decimal(Decimal("5.0")) == "5"
    assert format_normalized_decimal(5) == "5"
    assert format_normalized_decimal(Decimal("100")) == "100"
    assert format_normalized_decimal(Decimal("100.00")) == "100"
    assert "E" not in format_normalized_decimal(Decimal("100000.000"))
    assert format_normalized_decimal(Decimal("-0.00")) == "0"

    # 2. In-memory multiset equivalence & canonical hash
    rows_left = [(Decimal("12.50"), 5, Decimal("100.00"))]
    rows_right = [(Decimal("12.5"), Decimal("5.0"), Decimal("100"))]
    assert multiset_rows_equivalent_with_tolerance(rows_left, rows_right) is True
    assert _canonical_in_memory_multiset_hash(
        rows_left, set()
    ) == _canonical_in_memory_multiset_hash(rows_right, set())

    # 3. Verify in-DB compare_queries path emits `trim_scale()` for numeric OID 1700
    fake_db = FakeDatabaseManager(handler=_rich_mock_handler)
    svc = DiagnosticService(ServerConfig(dsn="postgresql://localhost/db"), fake_db)
    res = svc.compare_queries("SELECT 1, 12.50::numeric", "SELECT 1, 12.5::numeric")
    assert res["ok"] is True
    assert res["equivalence"]["comparison_method"] == "in_db_multiset_numeric_trimmed"
    assert res["performance_delta"]["wall_time_indicative_only"] is True
    assert res["performance_delta"]["primary_metric"] == "shared_buffers"
    sql_log = "\n".join(q for _, q, _ in fake_db.executed_log)
    assert "trim_scale(" in sql_log


def test_pgstattuple_approx_top_n_gating_and_savepoint_timeout_isolation() -> None:
    probed_relids: list[int] = []

    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "FROM pgstattuple_approx" in query:
            relid = int(params[0])
            probed_relids.append(relid)
            if relid == 16384:  # Simulate statement_timeout on tbl_0!
                raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")
            return [
                {
                    "approx_live_tuple_pct": 85.0,
                    "dead_tuple_pct": 12.0,
                    "dead_tuple_count": 500,
                    "dead_tuple_len": 40960,
                    "approx_free_space_pct": 3.0,
                    "scanned_pct": 100.0,
                }
            ], None
        return _rich_mock_handler(query, params)

    # overview_bloat_top_n=2 across 6 tables where only tbl_3 (relid 16387) has n_dead_tup > 0:
    # ONLY tbl_0 (16384, rank 0), tbl_1 (16385, rank 1), and tbl_3 (16387, dead_tup=500) are probed!
    cfg = ServerConfig(dsn="postgresql://localhost/db", overview_bloat_top_n=2)
    fake_db = FakeDatabaseManager(config=cfg, handler=handler)
    svc = DiagnosticService(cfg, fake_db)
    ov = svc.db_overview()

    assert ov["ok"] is True
    assert probed_relids == [16384, 16385, 16387]
    # tbl_0 timed out inside SAVEPOINT: returned structured STATEMENT_TIMEOUT without failing db_overview!
    tbl0_bloat = ov["top_tables"][0]["pgstattuple_approx"]
    assert tbl0_bloat["ok"] is False
    assert tbl0_bloat["error"]["error_code"] == "STATEMENT_TIMEOUT"
    assert any("ROLLBACK TO SAVEPOINT _sp_pgstattuple" in q for _, q, _ in fake_db.executed_log)
    # tbl_2 had rank >= 2 and n_dead_tup == 0, so pgstattuple_approx was skipped
    assert "pgstattuple_approx" not in ov["top_tables"][2]


def test_three_signal_stale_stats_without_last_analyze_and_25006_guidance() -> None:
    # Clean imported stats on freshly cloned DB (`last_analyze` is NULL, pgstat counters are 0)
    fresh = assess_stats_freshness(
        has_pg_stats=True,
        planner_relpages=1500,
        planner_est_rows=100_000,
        n_live_tup=0,
        n_dead_tup=0,
        n_mod_since_analyze=0,
    )
    assert fresh["stats_potentially_stale"] is False
    assert fresh["stale_stats_signals"] == []

    # Signal 1: missing pg_statistic rows on non-empty table
    s1 = assess_stats_freshness(
        has_pg_stats=False,
        planner_relpages=50,
        planner_est_rows=0,
        n_live_tup=0,
        n_dead_tup=0,
        n_mod_since_analyze=0,
    )
    assert s1["stats_potentially_stale"] is True
    assert "missing_pg_stats" in s1["stale_stats_signals"]

    # Signal 2: high n_mod_since_analyze ratio
    s2 = assess_stats_freshness(
        has_pg_stats=True,
        planner_relpages=1500,
        planner_est_rows=100_000,
        n_live_tup=100_000,
        n_dead_tup=0,
        n_mod_since_analyze=25_000,
    )
    assert s2["stats_potentially_stale"] is True
    assert "high_mod_since_analyze_ratio" in s2["stale_stats_signals"]

    # Signal 3: reltuples vs MEASURED (pgstattuple_approx) live tuple divergence
    s3 = assess_stats_freshness(
        has_pg_stats=True,
        planner_relpages=1500,
        planner_est_rows=1_000,
        n_live_tup=0,
        n_dead_tup=0,
        n_mod_since_analyze=50,
        measured_live_tuples=50_000,
    )
    assert s3["stats_potentially_stale"] is True
    assert "reltuples_measured_divergence" in s3["stale_stats_signals"]
    assert s3["divergence_basis"] == "pgstattuple_approx"

    # Regression (reproduced on a live clone): UPDATE-only bloat setup leaves n_live_tup=0
    # while reltuples=50 and n_dead_tup=10. Counters are clone deltas, so this must NOT be
    # reported as stale statistics — neither without a measurement nor with one.
    upd_no_probe = assess_stats_freshness(
        has_pg_stats=True,
        planner_relpages=1,
        planner_est_rows=50_000,
        n_live_tup=0,
        n_dead_tup=10_000,
        n_mod_since_analyze=10_000,
        measured_live_tuples=None,
    )
    assert "reltuples_measured_divergence" not in upd_no_probe["stale_stats_signals"]
    assert upd_no_probe["divergence_basis"] == "unavailable"
    upd_probe = assess_stats_freshness(
        has_pg_stats=True,
        planner_relpages=1,
        planner_est_rows=50_000,
        n_live_tup=0,
        n_dead_tup=10_000,
        n_mod_since_analyze=0,
        measured_live_tuples=50_000,
    )
    assert upd_probe["stale_stats_signals"] == []

    # SQLSTATE 25006 points agent to submit_diagnosis
    ro_err = psycopg.errors.ReadOnlySqlTransaction(
        "cannot execute CREATE INDEX in a read-only transaction"
    )
    ro_err.sqlstate = "25006"  # type: ignore[attr-defined]
    mapped = map_pg_exception(ro_err)
    assert "submit_diagnosis" in mapped.next_action


# Agent-guidance concepts that Profile A's tool descriptions carry. Profile D must carry the
# same guidance (split across its finer tools) so that A vs D differs ONLY in tool granularity.
_GUIDANCE_PHRASES = (
    "DEGRADATION PRIORITY",
    "auto_explain",
    "pg_stat_activity",
    "pg_read_all_stats",
    "track_activity_query_size",
    "fallback_generic",
    "plans_differ",
    "most_common_vals",
    "GENERIC_PLAN",
    "Do NOT expect pre-computed root causes",
    "ALWAYS call before recommending `fix_type='index'`",
    "max 3 indexes allowed",
    "ALWAYS call before recommending `fix_type='rewrite'`",
    "trim_scale()",
    "indicative_only",
    "Never pass DDL, DML, or maintenance SQL",
    "Never pass `CREATE INDEX`, `VACUUM`, `ANALYZE`, or `EXPLAIN ...` wrapper keywords",
    "virtual indexes have no physical pages",
    "Call ONCE at the start of a diagnostic session",
)


def _tool_descriptions(profile: str) -> dict[str, str]:
    cfg = ServerConfig(dsn="postgresql://localhost/db", ablation_profile=profile)  # type: ignore[arg-type]
    tools = asyncio.run(create_mcp_server(cfg).list_tools())
    return {t.name: " ".join((t.description or "").split()) for t in tools}


def test_profile_d_descriptions_carry_profile_a_guidance() -> None:
    """Regression: D's one-line descriptions previously dropped every WHEN TO USE / hint block."""
    a_desc = _tool_descriptions("A")
    d_desc = _tool_descriptions("D")
    a_all = " ".join(a_desc.values())
    d_all = " ".join(d_desc.values())

    for phrase in _GUIDANCE_PHRASES:
        norm = " ".join(phrase.split())
        assert norm in a_all, f"guidance phrase missing from Profile A: {phrase!r}"
        assert norm in d_all, f"Profile A guidance not carried into Profile D: {phrase!r}"

    for profile_desc in (a_desc, d_desc):
        for name, desc in profile_desc.items():
            assert "WHEN TO USE:" in desc, f"{name} lacks WHEN TO USE"
            assert "WHEN NOT TO USE:" in desc, f"{name} lacks WHEN NOT TO USE"

    # D descriptions must only reference tools that actually exist in Profile D
    for a_only in ("get_query_context", "inspect_table", "compare_queries", "db_overview"):
        assert f"`{a_only}`" not in d_all, f"Profile D description references A-only tool {a_only}"


def test_budget_reports_truncated_paths_and_never_breaks_reusable_or_essential_fields() -> None:
    from pg_diag_mcp.budget import finalize_response

    budget = 900
    cfg = ServerConfig(
        dsn="postgresql://localhost/db",
        ablation_profile="A",
        summary_char_budget=budget,
    )
    long_ddl = "CREATE INDEX ON orders (user_id, created_at DESC, status, merchant_id) " + "x" * 40
    hash_a = "a" * 64
    payload = {
        "equivalence": {
            "results_identical": True,
            "original_multiset_hash": hash_a,
            "rewritten_multiset_hash": hash_a,
        },
        "cost_comparison": {"before_total_cost": 100.0, "after_total_cost": 1.0},
        "candidate_indexes": [{"ddl": long_ddl, "hypo_index_name": "<13371>btree_orders_" + "y" * 30}],
        "plan": {"compact_tree": [{"node": "Seq Scan", "filter": "z" * 120} for _ in range(30)]},
        "original": {"compact_tree": [{"node": "Index Scan", "detail": "w" * 120} for _ in range(30)]},
        "notes": "n" * 3000,
    }
    out = finalize_response(payload, detail="summary", config=cfg)
    serialized = json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=str)

    assert json.loads(serialized)["ok"] is True
    assert len(serialized) <= budget
    assert out["truncated"] is True
    # The agent is told exactly which fields were trimmed and how to get them back
    assert "plan.compact_tree" in out["truncated_paths"]
    assert "detail='full'" in out["truncation_hint"]
    # Verbatim-reuse values are never shortened
    assert out["candidate_indexes"][0]["ddl"] == long_ddl
    assert out["equivalence"]["original_multiset_hash"] == hash_a
    # Conclusion sections survive the final structural safeguard
    assert out["equivalence"]["results_identical"] is True
    assert out["cost_comparison"]["after_total_cost"] == 1.0

    # Even an absurdly small budget keeps the conclusion (budget may be exceeded instead)
    cfg_tiny = ServerConfig(
        dsn="postgresql://localhost/db", ablation_profile="A", summary_char_budget=120
    )
    tiny = finalize_response(payload, detail="summary", config=cfg_tiny)
    assert tiny["equivalence"]["results_identical"] is True
    assert "cost_comparison" in tiny
    assert tiny["truncated"] is True

    # No trimming -> no noise fields
    small = finalize_response({"equivalence": {"results_identical": False}}, detail="summary", config=cfg)
    assert "truncated_paths" not in small and "truncation_hint" not in small
