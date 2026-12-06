"""PostgreSQL EXPLAIN JSON plan distiller.

Transforms verbose PostgreSQL `EXPLAIN (..., FORMAT JSON)` trees into compact,
agent-oriented summaries with:
  - Exclusive (self) shared buffers and exclusive execution time per node
  - Hottest bottleneck nodes
  - Large sequential scans & filter selectivity waste
  - Row estimation mismatch factors (est vs actual)
  - Disk sort / hash batch spills
  - Index usage extraction (including hypothetical `<12345>hypo_...` indexes)
"""

from __future__ import annotations

from typing import Any

from pg_diag_mcp.config import DetailLevel

ROW_MISMATCH_FACTOR_THRESHOLD = 5.0
ROW_MISMATCH_MIN_ROWS = 100


def _node_total_shared_buffers(node: dict[str, Any]) -> int:
    return int(node.get("Shared Hit Blocks", 0)) + int(node.get("Shared Read Blocks", 0))


def _node_target_label(node: dict[str, Any]) -> str:
    node_type = node.get("Node Type", "Unknown")
    rel = node.get("Relation Name") or node.get("Alias")
    idx = node.get("Index Name")
    if idx and rel:
        return f"{node_type} on {rel} using {idx}"
    if idx:
        return f"{node_type} using {idx}"
    if rel:
        return f"{node_type} on {rel}"
    return node_type


def summarize_explain_json(
    explain_json_root: list[dict[str, Any]] | dict[str, Any],
    *,
    mode: str,
    detail: DetailLevel = "summary",
) -> dict[str, Any]:
    """Distill a PostgreSQL FORMAT JSON explain document into a compact diagnostic structure."""
    doc = explain_json_root[0] if isinstance(explain_json_root, list) else explain_json_root
    root_plan: dict[str, Any] = doc.get("Plan", {})
    is_analyzed = "Actual Total Time" in root_plan

    flat_nodes: list[dict[str, Any]] = []
    seq_scans: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    spills: list[dict[str, Any]] = []
    used_indexes: list[str] = []
    seen_indexes: set[str] = set()
    compact_lines: list[str] = []

    max_tree_lines = 40 if detail == "full" else 16
    max_hot_nodes = 8 if detail == "full" else 4

    def walk(node: dict[str, Any], depth: int, node_id_counter: list[int]) -> tuple[float, int]:
        node_id_counter[0] += 1
        nid = node_id_counter[0]
        children: list[dict[str, Any]] = node.get("Plans") or []

        loops = max(1, int(node.get("Actual Loops", 1))) if is_analyzed else 1
        inclusive_time_ms = (
            float(node.get("Actual Total Time", 0.0)) * loops if is_analyzed else 0.0
        )
        inclusive_buffers = _node_total_shared_buffers(node)

        label = _node_target_label(node)
        est_rows = int(node.get("Plan Rows", 0))
        total_cost = round(float(node.get("Total Cost", 0.0)), 2)

        # Build compact tree line before recursing so tree order is top-down
        line_idx = len(compact_lines)
        if line_idx < max_tree_lines:
            indent = "  " * depth
            if is_analyzed:
                actual_rows_once = int(node.get("Actual Rows", 0))
                compact_lines.append(
                    f"{indent}-> {label} (cost={total_cost}, est_rows={est_rows}, "
                    f"actual_rows={actual_rows_once} x{loops}, buf={inclusive_buffers})"
                )
            else:
                compact_lines.append(f"{indent}-> {label} (cost={total_cost}, est_rows={est_rows})")

        child_time_sum = 0.0
        child_buf_sum = 0
        for child in children:
            c_time, c_buf = walk(child, depth + 1, node_id_counter)
            child_time_sum += c_time
            child_buf_sum += c_buf

        self_time_ms = round(max(0.0, inclusive_time_ms - child_time_sum), 3)
        self_buffers = max(0, inclusive_buffers - child_buf_sum)

        idx_name = node.get("Index Name")
        if idx_name and idx_name not in seen_indexes:
            seen_indexes.add(idx_name)
            used_indexes.append(str(idx_name))

        node_summary: dict[str, Any] = {
            "node_id": nid,
            "node_type": node.get("Node Type"),
            "target": label,
            "total_cost": total_cost,
            "est_rows": est_rows,
            "self_shared_buffers": self_buffers,
            "inclusive_shared_buffers": inclusive_buffers,
        }
        if node.get("Relation Name"):
            node_summary["relation"] = node["Relation Name"]
        if idx_name:
            node_summary["index_name"] = idx_name
        if node.get("Filter"):
            node_summary["filter"] = node["Filter"]
        if node.get("Index Cond"):
            node_summary["index_cond"] = node["Index Cond"]
        if node.get("Hash Cond"):
            node_summary["hash_cond"] = node["Hash Cond"]
        if node.get("Join Filter"):
            node_summary["join_filter"] = node["Join Filter"]
        if detail == "full" and node.get("Output"):
            node_summary["output"] = node["Output"][:12]

        if is_analyzed:
            actual_rows_per_loop = int(node.get("Actual Rows", 0))
            node_summary["actual_rows_per_loop"] = actual_rows_per_loop
            node_summary["actual_loops"] = loops
            node_summary["self_time_ms"] = self_time_ms
            if "Rows Removed by Filter" in node:
                node_summary["rows_removed_by_filter"] = int(node["Rows Removed by Filter"])
            if "Rows Removed by Index Recheck" in node:
                node_summary["rows_removed_by_recheck"] = int(node["Rows Removed by Index Recheck"])
            if "Heap Fetches" in node:
                node_summary["heap_fetches"] = int(node["Heap Fetches"])

            # Row estimation mismatch check (per-loop basis matches PG Plan Rows semantics)
            if max(est_rows, actual_rows_per_loop) >= ROW_MISMATCH_MIN_ROWS:
                denom_est = max(1, est_rows)
                denom_act = max(1, actual_rows_per_loop)
                factor = max(denom_act / denom_est, denom_est / denom_act)
                if factor >= ROW_MISMATCH_FACTOR_THRESHOLD:
                    mismatches.append(
                        {
                            "node_id": nid,
                            "target": label,
                            "est_rows": est_rows,
                            "actual_rows": actual_rows_per_loop,
                            "mismatch_factor": round(factor, 1),
                            "direction": (
                                "underestimated"
                                if actual_rows_per_loop > est_rows
                                else "overestimated"
                            ),
                        }
                    )

        # Track Sequential Scans
        if node.get("Node Type") == "Seq Scan":
            seq_entry: dict[str, Any] = {
                "relation": node.get("Relation Name"),
                "total_cost": total_cost,
                "est_rows": est_rows,
                "self_shared_buffers": self_buffers,
            }
            if node.get("Filter"):
                seq_entry["filter"] = node["Filter"]
            if is_analyzed:
                seq_entry["actual_rows"] = int(node.get("Actual Rows", 0)) * loops
                seq_entry["rows_removed_by_filter"] = (
                    int(node.get("Rows Removed by Filter", 0)) * loops
                )
                seq_entry["self_time_ms"] = self_time_ms
            seq_scans.append(seq_entry)

        # Track disk sort / hash spill signals
        if node.get("Sort Space Type") == "Disk":
            spills.append(
                {
                    "type": "disk_sort",
                    "target": label,
                    "sort_space_used_kb": int(node.get("Sort Space Used", 0)),
                    "sort_key": node.get("Sort Key"),
                }
            )
        if int(node.get("Hash Batches", 1)) > 1:
            spills.append(
                {
                    "type": "hash_batches_spill",
                    "target": label,
                    "hash_batches": int(node.get("Hash Batches", 1)),
                    "peak_memory_usage_kb": int(node.get("Peak Memory Usage", 0)),
                }
            )

        flat_nodes.append(node_summary)
        return inclusive_time_ms, inclusive_buffers

    counter = [0]
    if root_plan:
        walk(root_plan, 0, counter)

    # Rank hottest nodes by exclusive buffers (primary) -> exclusive time -> total cost
    hottest = sorted(
        flat_nodes,
        key=lambda x: (
            x.get("self_shared_buffers", 0),
            x.get("self_time_ms", 0.0),
            x.get("total_cost", 0.0),
        ),
        reverse=True,
    )[:max_hot_nodes]

    mismatches.sort(key=lambda x: x["mismatch_factor"], reverse=True)
    seq_scans.sort(
        key=lambda x: (x.get("self_shared_buffers", 0), x.get("total_cost", 0.0)),
        reverse=True,
    )

    root_hit = int(root_plan.get("Shared Hit Blocks", 0))
    root_read = int(root_plan.get("Shared Read Blocks", 0))
    summary_metrics: dict[str, Any] = {
        "mode": mode,
        "root_node_type": root_plan.get("Node Type"),
        "startup_cost": round(float(root_plan.get("Startup Cost", 0.0)), 2),
        "total_cost": round(float(root_plan.get("Total Cost", 0.0)), 2),
        "plan_rows": int(root_plan.get("Plan Rows", 0)),
        "total_shared_buffers": root_hit + root_read,
        "shared_hit_blocks": root_hit,
        "shared_read_blocks": root_read,
        "temp_read_blocks": int(root_plan.get("Temp Read Blocks", 0)),
        "temp_written_blocks": int(root_plan.get("Temp Written Blocks", 0)),
    }
    if "Planning Time" in doc:
        summary_metrics["planning_time_ms"] = round(float(doc["Planning Time"]), 3)
    if "Execution Time" in doc:
        summary_metrics["execution_time_ms"] = round(float(doc["Execution Time"]), 3)
    if is_analyzed:
        summary_metrics["actual_rows"] = int(root_plan.get("Actual Rows", 0))

    result: dict[str, Any] = {
        "summary_metrics": summary_metrics,
        "hottest_nodes": hottest,
        "large_seq_scans": seq_scans[:6],
        "row_estimation_mismatches": mismatches[:6],
        "spill_warnings": spills[:6],
        "used_indexes": used_indexes,
        "compact_tree": compact_lines,
        "total_plan_nodes": counter[0],
        "tree_truncated": counter[0] > len(compact_lines),
    }
    # EXPLAIN (SETTINGS) lists only planner settings that differ from the built-in defaults, so
    # it is short; kept at every detail level (a database-level `enable_nestloop = off` must be
    # visible without asking for detail="full").
    if doc.get("Settings"):
        result["planner_settings"] = doc["Settings"]
    return result
