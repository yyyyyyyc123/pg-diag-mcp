"""Output character budgeting (recursive nested trimming), SQL truncation, and cursors."""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Callable
from typing import Any

from pg_diag_mcp.config import DetailLevel, ServerConfig
from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode

SUMMARY_SQL_MAX_CHARS = 260
FULL_SQL_MAX_CHARS = 2_400

# Envelope keys that must never be dropped or corrupted during recursive budget trimming
_PROTECTED_ROOT_KEYS = frozenset({"ok", "detail", "truncated", "next_cursor", "char_budget"})
_PROTECTED_STRING_KEYS = frozenset(
    {"ok", "detail", "next_cursor", "error_code", "query_id", "sampling", "mode"}
)

# Priority tiers for recursive list shedding (lowest-priority verbose lists shed first)
_LOW_PRIORITY_LIST_KEYS = frozenset(
    {
        "compact_tree",
        "planner_settings",
        "column_stats",
        "pg_stats",
        "most_common_vals",
        "most_common_freqs",
        "parameter_sources",
        "spill_warnings",
        "tables_needing_attention",
        "settings",
        "unresolved_relations",
    }
)

_MEDIUM_PRIORITY_LIST_KEYS = frozenset(
    {
        "hottest_nodes",
        "large_seq_scans",
        "row_estimation_mismatches",
        "columns",
        "indexes",
        "used_indexes",
        "candidate_indexes",
        "referenced_tables",
        "top_tables",
        "queries",
        "tables",
        "statements",
        "extensions",
    }
)

_OPTIONAL_VERBOSE_DICT_KEYS = (
    "sampled_plans",
    "all_installed_extensions",
    "full_version_banner",
)


def encode_cursor(payload: dict[str, Any]) -> str:
    """Encode pagination state into a compact URL-safe cursor token."""
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> dict[str, Any]:
    """Decode an opaque pagination cursor token or raise INVALID_CURSOR."""
    try:
        padding = "=" * (-len(cursor) % 4)
        decoded = base64.urlsafe_b64decode((cursor + padding).encode("ascii"))
        obj = json.loads(decoded.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Cursor payload must be a JSON object")
        return obj
    except Exception as exc:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_CURSOR,
            message=f"Malformed pagination cursor {cursor!r}.",
            hint="Pagination cursors are opaque tokens returned in `next_cursor`.",
            next_action="Restart pagination by calling the tool with cursor=None.",
        ) from exc


def truncate_sql(
    sql_text: str,
    detail: DetailLevel = "summary",
    disable_truncation: bool = False,
) -> tuple[str, bool]:
    """Normalize whitespace slightly and truncate long SQL strings within budget."""
    normalized = " ".join(sql_text.strip().split())
    if disable_truncation:
        return sql_text.strip(), False
    limit = FULL_SQL_MAX_CHARS if detail == "full" else SUMMARY_SQL_MAX_CHARS
    if len(normalized) <= limit:
        return normalized, False
    return normalized[: limit - 15].rstrip() + " ...[truncated]", True


def _serialized_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str))


def _collect_nested_lists(
    node: Any,
    target_keys: frozenset[str] | None,
    min_len: int,
) -> list[tuple[dict[str, Any] | list[Any], str | int, list[Any]]]:
    """Find all nested lists matching `target_keys` (or any list if `target_keys is None`)."""
    found: list[tuple[dict[str, Any] | list[Any], str | int, list[Any]]] = []

    def walk(cur: Any) -> None:
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(v, list):
                    if (target_keys is None or k in target_keys) and len(v) > min_len:
                        found.append((cur, k, v))
                    for item in v:
                        walk(item)
                elif isinstance(v, dict):
                    walk(v)
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                if isinstance(item, list) and target_keys is None and len(item) > min_len:
                    found.append((cur, idx, item))
                walk(item)

    walk(node)
    return found


def _shrink_lists_to_cap(
    root: dict[str, Any],
    *,
    budget: int,
    target_keys: frozenset[str] | None,
    cap: int,
    skip_root_key: str | None = None,
) -> bool:
    """Progressively trim matching nested lists down to `cap` elements until within budget."""
    changed = False
    while _serialized_len(root) > budget:
        candidates = [
            (parent, key, lst)
            for parent, key, lst in _collect_nested_lists(root, target_keys, cap)
            if not (parent is root and key == skip_root_key and cap == 0)
        ]
        if not candidates:
            break
        # Trim the largest list (by serialized character footprint) first
        candidates.sort(
            key=lambda item: len(
                json.dumps(item[2], ensure_ascii=False, separators=(",", ":"), default=str)
            ),
            reverse=True,
        )
        _, _, target_list = candidates[0]
        # Halve toward `cap` for smooth progressive shedding without over-pruning
        new_len = max(cap, (len(target_list) + cap) // 2)
        if new_len == len(target_list):
            new_len = cap
        del target_list[new_len:]
        changed = True
        root["truncated"] = True
    return changed


def _truncate_nested_strings(root: dict[str, Any], *, budget: int, max_str_len: int) -> bool:
    """Recursively cap long string leaves anywhere in `root` to `max_str_len`."""
    changed = False
    suffix = " ...[truncated]"
    keep = max(8, max_str_len - len(suffix))

    def walk(cur: Any) -> None:
        nonlocal changed
        if _serialized_len(root) <= budget:
            return
        if isinstance(cur, dict):
            for k in list(cur.keys()):
                if k in _PROTECTED_STRING_KEYS:
                    continue
                val = cur[k]
                if isinstance(val, str) and len(val) > max_str_len:
                    cur[k] = val[:keep].rstrip() + suffix
                    changed = True
                    root["truncated"] = True
                elif isinstance(val, (dict, list)):
                    walk(val)
        elif isinstance(cur, list):
            for idx in range(len(cur)):
                if _serialized_len(root) <= budget:
                    return
                val = cur[idx]
                if isinstance(val, str) and len(val) > max_str_len:
                    cur[idx] = val[:keep].rstrip() + suffix
                    changed = True
                    root["truncated"] = True
                elif isinstance(val, (dict, list)):
                    walk(val)

    walk(root)
    return changed


def finalize_response(
    data: dict[str, Any],
    detail: DetailLevel,
    config: ServerConfig,
    *,
    list_key: str | None = None,
    cursor_builder: Callable[[int], str] | None = None,
    already_truncated: bool = False,
    next_cursor: str | None = None,
) -> dict[str, Any]:
    """Enforce character budget recursively while preserving valid JSON and cursors.

    Never slices mid-JSON. When serialized output exceeds `config.budget_for(detail)`:
    1. Paginates `list_key` (if present), updating `next_cursor` via `cursor_builder`.
    2. Recursively sheds low-priority verbose lists (`compact_tree`, `column_stats`, etc.)
       at any nesting depth (`plan.compact_tree`, `original.compact_tree`, `referenced_tables[*].*`).
    3. Recursively sheds medium-priority lists (`hottest_nodes`, `columns`, `indexes`, etc.)
       and optional verbose blocks (`sampled_plans`) if still above budget.
    4. Caps oversized string values (long `Filter` predicates, index definitions, SQL) and
       finally drops excess non-envelope keys if a tight budget still requires it.
    """
    out = copy.deepcopy(data)
    out["ok"] = True
    out["detail"] = detail

    if config.disable_truncation:
        out["truncated"] = bool(already_truncated)
        out["next_cursor"] = next_cursor
        return out

    budget = config.budget_for(detail)
    truncated = bool(already_truncated)
    cur_token = next_cursor

    out["truncated"] = truncated
    out["next_cursor"] = cur_token
    out["char_budget"] = budget

    if _serialized_len(out) <= budget:
        return out

    # Step 1: Trim top-level paginated collection (`list_key`) first so `next_cursor` stays lossless
    if list_key and isinstance(out.get(list_key), list):
        items: list[Any] = out[list_key]
        while len(items) > 1 and _serialized_len(out) > budget:
            items.pop()
            truncated = True
            if cursor_builder is not None:
                cur_token = cursor_builder(len(items))
            out["truncated"] = True
            out["next_cursor"] = cur_token

    # Step 2: Recursively trim low-priority nested lists (e.g. `plan.compact_tree`, `original.compact_tree`)
    for cap in (5, 2, 0):
        if _serialized_len(out) <= budget:
            break
        if _shrink_lists_to_cap(
            out,
            budget=budget,
            target_keys=_LOW_PRIORITY_LIST_KEYS,
            cap=cap,
            skip_root_key=list_key,
        ):
            truncated = True

    # Step 3: Drop optional secondary blocks (`sampled_plans` duplicates `plan` high-freq summary)
    for opt_key in _OPTIONAL_VERBOSE_DICT_KEYS:
        if _serialized_len(out) <= budget:
            break
        if opt_key in out:
            del out[opt_key]
            truncated = True
            out["truncated"] = True

    # Step 4: Recursively trim medium-priority nested lists (`hottest_nodes`, `columns`, `indexes`, ...)
    for cap in (4, 2, 1, 0):
        if _serialized_len(out) <= budget:
            break
        if _shrink_lists_to_cap(
            out,
            budget=budget,
            target_keys=_MEDIUM_PRIORITY_LIST_KEYS,
            cap=cap,
            skip_root_key=list_key,
        ):
            truncated = True

    # Step 5: Any remaining arbitrary nested list
    for cap in (2, 0):
        if _serialized_len(out) <= budget:
            break
        if _shrink_lists_to_cap(
            out,
            budget=budget,
            target_keys=None,
            cap=cap,
            skip_root_key=list_key,
        ):
            truncated = True

    # Step 6: Recursively cap long string leaves (e.g. giant Filter expressions or index DDLs)
    for str_cap in (400, 160, 64, 24):
        if _serialized_len(out) <= budget:
            break
        if _truncate_nested_strings(out, budget=budget, max_str_len=str_cap):
            truncated = True

    # Step 7: Final structural safeguard for ultra-small budgets — prune non-protected keys
    removable_keys = [k for k in list(out.keys()) if k not in _PROTECTED_ROOT_KEYS]
    while removable_keys and _serialized_len(out) > budget:
        drop_k = removable_keys.pop()
        val = out[drop_k]
        if isinstance(val, dict) and val:
            # Prune nested keys from bottom up before dropping the whole section
            sub_keys = list(val.keys())
            while sub_keys and _serialized_len(out) > budget:
                del val[sub_keys.pop()]
                truncated = True
                out["truncated"] = True
            if _serialized_len(out) <= budget:
                break
        del out[drop_k]
        truncated = True
        out["truncated"] = True

    out["truncated"] = truncated
    out["next_cursor"] = cur_token
    out["char_budget"] = budget
    return out
