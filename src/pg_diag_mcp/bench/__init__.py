"""Benchmark database template, statistics export/restore, and per-trial clone utilities."""

from pg_diag_mcp.bench.db_manager import (
    ClonedDatabase,
    TemplateCloneManager,
    replace_dsn_dbname,
    validate_identifier,
)
from pg_diag_mcp.bench.scenarios import (
    Scenario,
    ScenarioError,
    ScenarioRunner,
    TrialEnv,
    discover_scenarios,
    load_scenario,
)
from pg_diag_mcp.bench.stats_io import (
    clear_tables_stats,
    export_stats_snapshot,
    load_stats_snapshot,
    restore_stats_file,
    restore_stats_snapshot,
    save_stats_snapshot,
)

__all__ = [
    "ClonedDatabase",
    "Scenario",
    "ScenarioError",
    "ScenarioRunner",
    "TrialEnv",
    "discover_scenarios",
    "load_scenario",
    "TemplateCloneManager",
    "clear_tables_stats",
    "export_stats_snapshot",
    "load_stats_snapshot",
    "replace_dsn_dbname",
    "restore_stats_file",
    "restore_stats_snapshot",
    "save_stats_snapshot",
    "validate_identifier",
]
