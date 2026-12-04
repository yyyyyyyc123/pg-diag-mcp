"""Output character budgeting, SQL truncation, and opaque pagination cursors."""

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
    """Enforce character budget while preserving valid JSON and pagination cursors.

    Never slices mid-JSON. If serialized output exceeds the configured character budget:
    1. Progressively trims tail elements from `list_key` (keeping >= 1 item) and sets
       `next_cursor` via `cursor_builder(kept_count)` so the agent can fetch the rest.
    2. If still over budget, trims optional verbose sections (`compact_tree`, `columns`,
       `column_stats`) and marks `truncated=True`.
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

    if list_key and isinstance(out.get(list_key), list):
        items: list[Any] = out[list_key]
        while len(items) > 1:
            out["truncated"] = True
            out["next_cursor"] = cursor_builder(len(items)) if cursor_builder else cur_token
            if _serialized_len(out) <= budget:
                break
            items.pop()
            truncated = True
            if cursor_builder is not None:
                cur_token = cursor_builder(len(items))

    # Secondary graceful shedding for non-paginated nested structures if still over budget
    shed_keys = ("column_stats", "compact_tree", "sample_mcvs", "settings")
    for key in shed_keys:
        if _serialized_len(out) <= budget:
            break
        if key in out and isinstance(out[key], list) and len(out[key]) > 3:
            out[key] = out[key][:3]
            out[f"{key}_omitted"] = True
            truncated = True

    if _serialized_len(out) > budget:
        truncated = True

    out["truncated"] = truncated
    out["next_cursor"] = cur_token
    out["char_budget"] = budget
    return out
