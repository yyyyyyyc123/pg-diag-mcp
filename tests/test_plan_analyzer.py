"""Unit tests for PostgreSQL EXPLAIN JSON distillation (`plan_analyzer.py`)."""

from __future__ import annotations

from pg_diag_mcp.plan_analyzer import summarize_explain_json


def test_exclusive_self_buffers_and_row_mismatch_extraction() -> None:
    explain_doc = [
        {
            "Planning Time": 0.42,
            "Execution Time": 84.5,
            "Plan": {
                "Node Type": "Nested Loop",
                "Startup Cost": 0.43,
                "Total Cost": 1520.0,
                "Plan Rows": 15,
                "Actual Rows": 12000,
                "Actual Loops": 1,
                "Actual Total Time": 84.0,
                "Shared Hit Blocks": 5100,
                "Shared Read Blocks": 200,
                "Temp Read Blocks": 0,
                "Temp Written Blocks": 0,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "orders",
                        "Startup Cost": 0.0,
                        "Total Cost": 900.0,
                        "Plan Rows": 10,
                        "Actual Rows": 12000,
                        "Actual Loops": 1,
                        "Actual Total Time": 60.0,
                        "Filter": "((status)::text = 'disputed'::text)",
                        "Rows Removed by Filter": 2988000,
                        "Shared Hit Blocks": 4800,
                        "Shared Read Blocks": 200,
                    },
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "users",
                        "Index Name": "users_pkey",
                        "Startup Cost": 0.43,
                        "Total Cost": 0.62,
                        "Plan Rows": 1,
                        "Actual Rows": 1,
                        "Actual Loops": 12000,
                        "Actual Total Time": 0.0015,
                        "Index Cond": "(id = orders.user_id)",
                        "Shared Hit Blocks": 300,
                        "Shared Read Blocks": 0,
                    },
                ],
            },
        }
    ]

    summary = summarize_explain_json(explain_doc, mode="analyze", detail="summary")

    metrics = summary["summary_metrics"]
    assert metrics["total_shared_buffers"] == 5300
    assert metrics["shared_hit_blocks"] == 5100
    assert metrics["shared_read_blocks"] == 200
    assert metrics["execution_time_ms"] == 84.5

    # Nested Loop inclusive buffers = 5300, children = 5000 + 300 => Nested Loop self_buffers = 0!
    # Therefore `Seq Scan on orders` (self_buffers = 5000) MUST rank #1 hottest node!
    hottest = summary["hottest_nodes"]
    assert hottest[0]["node_type"] == "Seq Scan"
    assert hottest[0]["self_shared_buffers"] == 5000

    # Seq scan details captured
    assert len(summary["large_seq_scans"]) == 1
    assert summary["large_seq_scans"][0]["rows_removed_by_filter"] == 2988000

    # Row estimation mismatch (10 est vs 12000 actual => 1200x underestimated)
    mismatches = summary["row_estimation_mismatches"]
    assert any(
        m["target"] == "Seq Scan on orders"
        and m["mismatch_factor"] == 1200.0
        and m["direction"] == "underestimated"
        for m in mismatches
    )
    assert summary["used_indexes"] == ["users_pkey"]


def test_disk_sort_and_hash_batch_spills_captured() -> None:
    doc = [
        {
            "Plan": {
                "Node Type": "Sort",
                "Startup Cost": 500.0,
                "Total Cost": 550.0,
                "Plan Rows": 5000,
                "Actual Rows": 5000,
                "Actual Loops": 1,
                "Actual Total Time": 12.0,
                "Sort Key": ["created_at DESC"],
                "Sort Method": "external merge",
                "Sort Space Used": 24576,
                "Sort Space Type": "Disk",
                "Shared Hit Blocks": 100,
                "Shared Read Blocks": 0,
                "Plans": [
                    {
                        "Node Type": "Hash",
                        "Startup Cost": 100.0,
                        "Total Cost": 100.0,
                        "Plan Rows": 5000,
                        "Actual Rows": 5000,
                        "Actual Loops": 1,
                        "Actual Total Time": 4.0,
                        "Hash Batches": 8,
                        "Peak Memory Usage": 16384,
                        "Shared Hit Blocks": 100,
                        "Shared Read Blocks": 0,
                    }
                ],
            }
        }
    ]
    summary = summarize_explain_json(doc, mode="analyze")
    spill_types = {s["type"] for s in summary["spill_warnings"]}
    assert spill_types == {"disk_sort", "hash_batches_spill"}
