"""Shared Pydantic models including the harness-injected `submit_diagnosis` contract."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

FixType = Literal["index", "rewrite", "maintenance", "config"]
ExplainMode = Literal["generic", "estimate", "analyze"]
SlowQuerySortBy = Literal["total_time", "mean_time", "shared_blks_read", "total_buffers"]

MAX_RECOMMENDED_INDEXES = 3


class RootCauseCategory(StrEnum):
    """Public 8-class coarse root-cause taxonomy (including `other`).

    Coarse enough to avoid leaking narrow scenario hints while avoiding subjective
    LLM-as-a-judge grading on free-form labels.
    """

    MISSING_OR_SUBOPTIMAL_INDEX = "missing_or_suboptimal_index"
    NON_SARGABLE_PREDICATE = "non_sargable_predicate"
    STALE_OR_MISSING_STATISTICS = "stale_or_missing_statistics"
    TABLE_OR_INDEX_BLOAT = "table_or_index_bloat"
    SUBOPTIMAL_JOIN_OR_SUBQUERY = "suboptimal_join_or_subquery"
    SORT_OR_MEMORY_SPILL = "sort_or_memory_spill"
    CONFIGURATION_BOTTLENECK = "configuration_bottleneck"
    OTHER = "other"


class DiagnosisSubmission(BaseModel):
    """Canonical payload for `submit_diagnosis` (injected ONLY by the benchmark harness).

    `submit_diagnosis` is intentionally NOT part of any MCP server (`A`–`E`).
    Reaching `max_steps` without calling `submit_diagnosis` is scored as a failure
    and tracked separately under `unsubmitted_rate`.
    """

    root_cause: RootCauseCategory = Field(
        ...,
        description="Coarse-grained root-cause category (8-class public enum including 'other').",
    )
    fix_type: FixType = Field(
        ...,
        description="Primary remediation category: index, rewrite, maintenance, or config.",
    )
    statements: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "Executable SQL fix statements, run as written and in order on a copy of the database "
            "in its current state: 1–3 CREATE [UNIQUE] INDEX DDLs for 'index' (a name an "
            "existing relation uses fails; only "
            "CREATE INDEX statements: an ANALYZE or any other statement makes the submission "
            "invalid), the single "
            "rewritten SELECT query for 'rewrite', VACUUM / ANALYZE / REINDEX {INDEX|TABLE} / "
            "CLUSTER statements on user tables for 'maintenance', "
            "or, for 'config', one SET / RESET / ALTER {SYSTEM|DATABASE|ROLE} ... SET|RESET "
            "statement per entry (enable_* settings may only be switched on or reset, never off)."
        ),
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Evidence from execution plans, BUFFERS metrics, and catalog stats justifying the fix.",
    )

    @model_validator(mode="after")
    def _validate_statement_counts(self) -> DiagnosisSubmission:
        if self.fix_type == "index" and len(self.statements) > MAX_RECOMMENDED_INDEXES:
            raise ValueError(
                f"At most {MAX_RECOMMENDED_INDEXES} indexes may be recommended per task "
                f"(got {len(self.statements)})."
            )
        if self.fix_type == "rewrite" and len(self.statements) != 1:
            raise ValueError(
                f"fix_type='rewrite' requires exactly 1 SELECT statement (got {len(self.statements)})."
            )
        return self


def build_submit_diagnosis_tool_spec() -> dict[str, Any]:
    """Return the LiteLLM / OpenAI tool schema injected by the evaluation harness (never MCP)."""
    return {
        "type": "function",
        "function": {
            "name": "submit_diagnosis",
            "description": (
                "Submit your final PostgreSQL slow-query diagnosis and remediation SQL. "
                "Call this tool before reaching max_steps once you have verified your fix."
            ),
            "parameters": DiagnosisSubmission.model_json_schema(),
        },
    }
