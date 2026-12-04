"""Unit tests for deterministic `pg_stats` `auto_sample` and `fallback_generic`."""

from __future__ import annotations

from typing import Any

import pytest

from pg_diag_mcp.auto_sampler import map_placeholders_to_columns
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import DiagnosticService
from tests.conftest import FakeColumn, FakeDatabaseManager


@pytest.mark.parametrize(
    "unmappable_sql",
    [
        "SELECT * FROM orders ORDER BY id DESC LIMIT $1",
        "SELECT * FROM orders OFFSET $1",
        "SELECT * FROM users WHERE lower(email) = lower($1)",
        "SELECT * FROM orders WHERE created_at >= to_timestamp($1)",
        "SELECT * FROM users WHERE lower(email) = $1",
        "SELECT * FROM orders WHERE status IN ($1, $2)",
        "SELECT * FROM orders WHERE external_order_no LIKE $1",
        "SELECT * FROM orders WHERE user_id = $1 OR merchant_id = $1",
    ],
)
def test_unmappable_placeholders_detected_and_fallback_to_generic(unmappable_sql: str) -> None:
    # Verify AST mapper flags all ambiguous/expression/LIMIT/IN cases cleanly
    placeholders = [1, 2] if "$2" in unmappable_sql else [1]
    outcome = map_placeholders_to_columns(unmappable_sql, placeholders)
    assert outcome.mappable is False
    assert outcome.fallback_reason is not None

    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if query.lstrip().startswith("EXPLAIN (GENERIC_PLAN"):
            return [
                {
                    "QUERY PLAN": [
                        {
                            "Plan": {
                                "Node Type": "Seq Scan",
                                "Relation Name": "orders",
                                "Startup Cost": 0.0,
                                "Total Cost": 500.0,
                                "Plan Rows": 100,
                                "Shared Hit Blocks": 0,
                                "Shared Read Blocks": 0,
                            }
                        }
                    ]
                }
            ], None
        raise AssertionError(f"Expected GENERIC_PLAN fallback, got unexpected query: {query}")

    svc = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db"),
        FakeDatabaseManager(version_num=170002, handler=handler),
    )
    res = svc.explain_query(sql=unmappable_sql, mode="analyze", auto_sample=True)
    assert res["ok"] is True
    assert res["sampling"] == "fallback_generic"
    assert res["fallback_reason"]


def test_auto_sample_selects_mcv_vs_non_mcv_histogram_boundary_and_flags_plan_flip() -> None:
    def handler(query: str, params: Any) -> tuple[list[dict[str, Any]], list[FakeColumn] | None]:
        if "s.most_common_vals" in query:
            # Notice histogram_bounds[0] ('1') overlaps MCV '1'; auto_sample MUST skip '1'
            # and pick '999999' (near upper boundary and NOT in MCVs)!
            return [
                {
                    "col_type": "bigint",
                    "mcv_vals": ["1", "2", "3"],
                    "mcv_freqs": [0.35, 0.12, 0.05],
                    "hist_bounds": ["1", "50", "5000", "999999"],
                }
            ], None
        if query.lstrip().startswith("EXPLAIN"):
            bound_val = params["p1"]
            if bound_val == 1:
                # High-frequency VIP user -> Seq Scan
                return [
                    {
                        "QUERY PLAN": [
                            {
                                "Plan": {
                                    "Node Type": "Seq Scan",
                                    "Relation Name": "orders",
                                    "Startup Cost": 0.0,
                                    "Total Cost": 28000.0,
                                    "Plan Rows": 1050000,
                                    "Shared Hit Blocks": 12000,
                                    "Shared Read Blocks": 0,
                                }
                            }
                        ]
                    }
                ], None
            if bound_val == 999999:
                # Low-frequency boundary non-MCV user -> Index Scan
                return [
                    {
                        "QUERY PLAN": [
                            {
                                "Plan": {
                                    "Node Type": "Index Scan",
                                    "Relation Name": "orders",
                                    "Index Name": "idx_orders_user_id",
                                    "Startup Cost": 0.43,
                                    "Total Cost": 8.45,
                                    "Plan Rows": 1,
                                    "Shared Hit Blocks": 4,
                                    "Shared Read Blocks": 0,
                                }
                            }
                        ]
                    }
                ], None
        return [], None

    svc = DiagnosticService(
        ServerConfig(dsn="postgresql://localhost/db", full_char_budget=16000),
        FakeDatabaseManager(version_num=170002, handler=handler),
    )

    # Run twice to prove 100% deterministic selection (zero randomness)
    res1 = svc.explain_query(
        sql="SELECT id, total_cents FROM orders o WHERE o.user_id = $1",
        mode="estimate",
        auto_sample=True,
        detail="full",
    )
    res2 = svc.explain_query(
        sql="SELECT id, total_cents FROM orders o WHERE o.user_id = $1",
        mode="estimate",
        auto_sample=True,
        detail="full",
    )
    assert res1 == res2
    assert res1["ok"] is True
    assert res1["sampling"] == "pg_stats_auto_sample"
    assert res1["plans_differ"] is True
    assert "plan_divergence_note" in res1
    assert res1["sampled_plans"]["high_frequency"]["params"] == [1]
    assert res1["sampled_plans"]["low_frequency"]["params"] == [999999]
    assert res1["parameter_sources"][0]["low_freq_source"] == "histogram_bounds_boundary_non_mcv"
