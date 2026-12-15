"""Runtime configuration and ablation profile settings for pg-diag-mcp."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

AblationProfile = Literal["A", "B", "C", "D", "E"]
DetailLevel = Literal["summary", "full"]
MIN_TIMEOUT_MS = 100
MISSING_DSN_MESSAGE = (
    "no database to connect to: pass --dsn or set PG_DIAG_DSN, e.g. "
    "postgresql://READONLY_USER:PASSWORD@HOST:5432/DBNAME (with the bundled Docker database: "
    "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres)"
)


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerConfig:
    """Immutable configuration governing DB sandboxing, budgets, and ablation modes.

    Ablation profiles (for M3 controlled experiments):
      - A: Full ergonomic design (structured recovery hints, budgets/pagination, 7 coarse tools)
      - B: Raw errors only (`hint` and `next_action` stripped from error responses)
      - C: Unbounded output (no SQL truncation, no character budget or page capping)
      - D: Fine-grained unmerged catalog/explain tools
      - E: Single `execute_sql` read-only baseline tool
    """

    dsn: str
    statement_timeout_ms: int = 10_000
    lock_timeout_ms: int = 2_000
    allow_write_analyze: bool = False
    summary_char_budget: int = 4_500
    full_char_budget: int = 16_000
    overview_bloat_top_n: int = 5
    ablation_profile: AblationProfile = "A"
    pool_min_size: int = 1
    pool_max_size: int = 6

    def __post_init__(self) -> None:
        # 0 disables the timeout in PostgreSQL; a negative value is rejected by the server only
        # at connection time. Both would remove a sandbox guarantee, so refuse them here.
        for name in ("statement_timeout_ms", "lock_timeout_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < MIN_TIMEOUT_MS:
                raise ValueError(f"{name} must be an integer >= {MIN_TIMEOUT_MS} ms, got {value!r}")

    @property
    def strip_error_guidance(self) -> bool:
        """True in Ablation Profile B: omit `hint` and `next_action`."""
        return self.ablation_profile == "B"

    @property
    def disable_truncation(self) -> bool:
        """True in Ablation Profile C: disable character budgets and SQL truncation."""
        return self.ablation_profile == "C"

    def budget_for(self, detail: DetailLevel) -> int:
        return self.full_char_budget if detail == "full" else self.summary_char_budget

    @classmethod
    def from_env(cls, dsn_override: str | None = None) -> ServerConfig:
        # No built-in default: the benchmark's bench_template refuses connections, and guessing
        # any other database would only turn a missing setting into a 30 s connection timeout.
        dsn = (dsn_override or os.environ.get("PG_DIAG_DSN") or "").strip()
        if not dsn:
            raise ValueError(MISSING_DSN_MESSAGE)
        raw_profile = os.environ.get("PG_DIAG_ABLATION_PROFILE", "A").strip().upper()
        if raw_profile not in {"A", "B", "C", "D", "E"}:
            raise ValueError(
                f"Invalid PG_DIAG_ABLATION_PROFILE={raw_profile!r}; expected one of A, B, C, D, E"
            )
        return cls(
            dsn=dsn,
            statement_timeout_ms=int(os.environ.get("PG_DIAG_STATEMENT_TIMEOUT_MS", "10000")),
            lock_timeout_ms=int(os.environ.get("PG_DIAG_LOCK_TIMEOUT_MS", "2000")),
            allow_write_analyze=_parse_bool(
                os.environ.get("PG_DIAG_ALLOW_WRITE_ANALYZE"), default=False
            ),
            summary_char_budget=int(os.environ.get("PG_DIAG_SUMMARY_CHAR_BUDGET", "4500")),
            full_char_budget=int(os.environ.get("PG_DIAG_FULL_CHAR_BUDGET", "16000")),
            overview_bloat_top_n=max(0, int(os.environ.get("PG_DIAG_OVERVIEW_BLOAT_TOP_N", "5"))),
            ablation_profile=raw_profile,  # type: ignore[arg-type]
        )
