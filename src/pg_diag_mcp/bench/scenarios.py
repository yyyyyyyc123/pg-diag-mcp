"""Scenario definitions and the per-trial runner (clone -> setup -> replay -> verify).

A scenario lives in `scenarios/<split>/<id>/scenario.toml` and is executed as:

1. Clone `bench_template` (`CREATE DATABASE ... TEMPLATE ... STRATEGY FILE_COPY`).
2. Admin connection runs `setup.index_sql` (add/drop indexes) FIRST, because
   `CREATE INDEX` overwrites the heap's `reltuples` / `relpages`. Then `setup.failing_sql`
   runs in one session: `SET` / `RESET` entries must succeed, every other entry MUST raise
   (e.g. `CREATE INDEX CONCURRENTLY` cancelled by a short `statement_timeout`, leaving an
   INVALID index behind, as in production).
3. Import the scenario's planner statistics (`setup.stats_file`, default: the template's
   reference stats) via `pg_restore_*_stats` -- never a sampling `ANALYZE`.
4. Admin connection runs `setup.data_sql` (inserts/updates that make statistics stale,
   create bloat, ...). Statistics are deliberately NOT refreshed afterwards. Finally every
   `setup.assert_sql` query must return a single true value, so a fault that did not
   materialise (e.g. the timeout fired too early on a faster machine) fails loudly.
5. Reset `pg_stat_statements` for the clone's dbid only.
6. Replay `[[workload]]` as the `bench_app` role (a different user from `mcp_readonly`,
   whose own statements `find_slow_queries` hides).
7. Verify the target query ranks #1 by both `total_exec_time` and total shared buffers;
   otherwise the scenario is invalid (the agent could not reasonably find it).

Workload/target SQL uses PostgreSQL-style `$1, $2, ...` placeholders (exactly what the agent
later sees in `pg_stat_statements`). Each `$n` must appear once, in ascending order.
"""

from __future__ import annotations

import re
import sys
import tomllib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.string import StrDumperUnknown

from pg_diag_mcp.bench.db_manager import (
    ClonedDatabase,
    TemplateCloneManager,
    replace_dsn_dbname,
    validate_identifier,
)
from pg_diag_mcp.bench.stats_io import load_stats_snapshot, restore_stats_file
from pg_diag_mcp.models import FixType, RootCauseCategory

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENARIO_ROOT = REPO_ROOT / "scenarios"
DEFAULT_REFERENCE_STATS = REPO_ROOT / "data" / "reference_stats" / "ecommerce_medium.json"
DEFAULT_ADMIN_DSN = "postgresql://bench_admin:bench_admin_pass@127.0.0.1:54329/postgres"
DEFAULT_READONLY_DSN = "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres"
DEFAULT_APP_DSN = "postgresql://bench_app:bench_app_pass@127.0.0.1:54329/postgres"

_PLACEHOLDER_RE = re.compile(r"\$(\d+)")
_VALID_SPLITS = {"dev", "blind"}
_TOP_KEYS = {"id", "split", "title", "root_cause", "user_prompt", "setup", "workload", "grading"}
_SETUP_KEYS = {"index_sql", "failing_sql", "failing_sqlstate", "stats_file", "data_sql", "assert_sql"}
_GRADING_KEYS = {
    "target_params",
    "metric",
    "min_reduction_pct",
    "allowed_fix_types",
    "post_analyze_stats",
    "reference_fix",
    "alternate_fixes",
    "negative_fixes",
}


class ScenarioError(RuntimeError):
    """Raised when a scenario file is malformed or its fault state is not reproduced."""


def to_psycopg_sql(sql_text: str, n_params: int) -> str:
    """Convert `$1..$n` placeholders into psycopg `%s` (escaping literal `%`).

    psycopg converts `%s` back to `$1..$n` in order, so the text recorded by
    `pg_stat_statements` is identical to the authored SQL.
    """
    found = [int(m.group(1)) for m in _PLACEHOLDER_RE.finditer(sql_text)]
    if found != list(range(1, len(found) + 1)):
        raise ScenarioError(
            f"Placeholders must be $1..$n, each used once in ascending order; got {found}"
        )
    if len(found) != n_params:
        raise ScenarioError(f"SQL has {len(found)} placeholders but {n_params} params were given")
    return _PLACEHOLDER_RE.sub("%s", sql_text.replace("%", "%%"))


@dataclass(frozen=True)
class WorkloadItem:
    name: str
    sql: str
    params: list[list[Any]]
    repeat: int
    target: bool = False

    def param_sets(self) -> Iterator[list[Any]]:
        sets = self.params or [[]]
        for i in range(self.repeat):
            yield sets[i % len(sets)]


@dataclass(frozen=True)
class ReferenceFix:
    fix_type: FixType
    statements: list[str]


@dataclass(frozen=True)
class GradingSpec:
    target_params: list[Any]
    # Threshold on the reduction of `metric` ("blocks" or "rows", see grader.measure_query).
    min_reduction_pct: float
    reference_fix: ReferenceFix
    negative_fixes: list[ReferenceFix] = field(default_factory=list)
    alternate_fixes: list[ReferenceFix] = field(default_factory=list)
    post_analyze_stats: Path | None = None  # defaults to <scenario dir>/post_analyze_stats.json
    metric: str = "blocks"
    # Fix types that can score on this scenario (others are graded "fail"); defaults per
    # root cause, see DEFAULT_ALLOWED_FIX_TYPES.
    allowed_fix_types: tuple[str, ...] = ("index", "rewrite", "maintenance", "config")


@dataclass(frozen=True)
class Scenario:
    id: str
    split: str
    title: str
    root_cause: RootCauseCategory
    user_prompt: str
    base_dir: Path
    index_sql: list[str]
    stats_file: Path
    data_sql: list[str]
    workload: list[WorkloadItem]
    grading: GradingSpec
    failing_sql: list[str] = field(default_factory=list)
    # SQLSTATE every non-SET failing_sql statement must raise (e.g. "57014" query_canceled),
    # so a typo that fails with a syntax error is not mistaken for the intended failure.
    # Required whenever failing_sql has a statement that must fail.
    failing_sqlstate: str | None = None
    assert_sql: list[str] = field(default_factory=list)

    @property
    def target(self) -> WorkloadItem:
        return next(w for w in self.workload if w.target)


def _as_str_list(value: Any, ctx: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ScenarioError(f"{ctx} must be a string or a list of strings")


def _parse_fix(raw: dict[str, Any], ctx: str) -> ReferenceFix:
    fix_type = raw.get("fix_type")
    if fix_type not in {"index", "rewrite", "maintenance", "config"}:
        raise ScenarioError(f"{ctx}.fix_type must be index/rewrite/maintenance/config")
    stmts = _as_str_list(raw.get("statements"), f"{ctx}.statements")
    if not stmts:
        raise ScenarioError(f"{ctx}.statements must not be empty")
    return ReferenceFix(fix_type=fix_type, statements=stmts)


_METRICS = ("blocks", "rows")
_ALL_FIX_TYPES: tuple[str, ...] = ("index", "rewrite", "maintenance", "config")

# Fix types that can score, per root cause, unless a scenario overrides it with
# `[grading] allowed_fix_types`. A query rewrite never refreshes statistics: on a statistics
# fault it can only win by hiding the predicate from the planner's statistics
# (`status || '' = $1`, `lower(status) = lower($1)`, ...), a planner hint like
# `enable_* = off`, while every other query on the column keeps its bad estimates.
DEFAULT_ALLOWED_FIX_TYPES: dict[RootCauseCategory, tuple[str, ...]] = {
    RootCauseCategory.STALE_OR_MISSING_STATISTICS: ("index", "maintenance", "config"),
}


def _parse_allowed_fix_types(value: Any, root_cause: RootCauseCategory, sid: str) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_ALLOWED_FIX_TYPES.get(root_cause, _ALL_FIX_TYPES)
    if (
        not isinstance(value, list)
        or not value
        or any(v not in _ALL_FIX_TYPES for v in value)
        or len(set(value)) != len(value)
    ):
        raise ScenarioError(
            f"{sid}: grading.allowed_fix_types must be a non-empty list of distinct values from "
            f"{list(_ALL_FIX_TYPES)}, got {value!r}"
        )
    return tuple(v for v in _ALL_FIX_TYPES if v in value)


def _parse_metric(value: Any, sid: str) -> str:
    if value is None:
        return "blocks"
    if value not in _METRICS:
        raise ScenarioError(f"{sid}: grading.metric must be one of {list(_METRICS)}, got {value!r}")
    return str(value)


def _parse_sqlstate(value: Any, sid: str) -> str | None:
    if value is None:
        return None
    if not (isinstance(value, str) and re.fullmatch(r"[0-9A-Z]{5}", value)):
        raise ScenarioError(f"{sid}: setup.failing_sqlstate must be a 5-character SQLSTATE such as '57014'")
    return value


def _parse_threshold(g: dict[str, Any], sid: str) -> float:
    value = g.get("min_reduction_pct")
    if value is None:
        # Never default: a forgotten threshold would silently grade against some fixed number.
        raise ScenarioError(f"{sid}: grading.min_reduction_pct is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 100:
        raise ScenarioError(f"{sid}: grading.min_reduction_pct must be a number in (0, 100], got {value!r}")
    return float(value)


_SET_OR_RESET_RE = re.compile(r"\s*(SET|RESET)\b", re.I)


def load_scenario(path: str | Path) -> Scenario:
    """Parse and validate one `scenario.toml`."""
    toml_path = Path(path)
    if toml_path.is_dir():
        toml_path = toml_path / "scenario.toml"
    base_dir = toml_path.parent
    raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    sid = str(raw.get("id") or "")
    validate_identifier(sid)
    if sid != base_dir.name:
        raise ScenarioError(f"Scenario id {sid!r} must equal its directory name {base_dir.name!r}")
    split = str(raw.get("split") or "")
    if split not in _VALID_SPLITS:
        raise ScenarioError(f"{sid}: split must be one of {sorted(_VALID_SPLITS)}")
    try:
        root_cause = RootCauseCategory(str(raw.get("root_cause")))
    except ValueError as exc:
        raise ScenarioError(f"{sid}: unknown root_cause {raw.get('root_cause')!r}") from exc

    setup = raw.get("setup") or {}
    stats_rel = setup.get("stats_file")
    stats_file = (base_dir / stats_rel).resolve() if stats_rel else DEFAULT_REFERENCE_STATS

    workload: list[WorkloadItem] = []
    for i, w in enumerate(raw.get("workload") or []):
        params = w.get("params") or []
        if params and not all(isinstance(p, list) for p in params):
            raise ScenarioError(f"{sid}: workload[{i}].params must be a list of lists")
        item = WorkloadItem(
            name=str(w.get("name") or f"w{i}"),
            sql=str(w["sql"]),
            params=[list(p) for p in params],
            repeat=int(w.get("repeat", 1)),
            target=bool(w.get("target", False)),
        )
        for p in item.params or [[]]:
            to_psycopg_sql(item.sql, len(p))
        workload.append(item)
    if sum(1 for w in workload if w.target) != 1:
        raise ScenarioError(f"{sid}: exactly one [[workload]] entry must set target = true")

    unknown_top = set(raw) - _TOP_KEYS
    if unknown_top:
        raise ScenarioError(f"{sid}: unknown top-level keys {sorted(unknown_top)}")
    unknown_setup = set(setup) - _SETUP_KEYS
    if unknown_setup:
        raise ScenarioError(f"{sid}: unknown [setup] keys {sorted(unknown_setup)}")
    g = raw.get("grading") or {}
    unknown_grading = set(g) - _GRADING_KEYS
    if unknown_grading:
        # e.g. a misspelled threshold would silently fall back to the default
        raise ScenarioError(f"{sid}: unknown [grading] keys {sorted(unknown_grading)}")
    target_item = next(w for w in workload if w.target)
    target_params = list(g.get("target_params") or (target_item.params[0] if target_item.params else []))
    to_psycopg_sql(target_item.sql, len(target_params))
    post_rel = g.get("post_analyze_stats")
    grading = GradingSpec(
        target_params=target_params,
        min_reduction_pct=_parse_threshold(g, sid),
        metric=_parse_metric(g.get("metric"), sid),
        reference_fix=_parse_fix(g.get("reference_fix") or {}, f"{sid}.grading.reference_fix"),
        negative_fixes=[
            _parse_fix(n, f"{sid}.grading.negative_fixes[{i}]")
            for i, n in enumerate(g.get("negative_fixes") or [])
        ],
        alternate_fixes=[
            _parse_fix(n, f"{sid}.grading.alternate_fixes[{i}]")
            for i, n in enumerate(g.get("alternate_fixes") or [])
        ],
        post_analyze_stats=(base_dir / (post_rel or "post_analyze_stats.json")).resolve(),
        allowed_fix_types=_parse_allowed_fix_types(g.get("allowed_fix_types"), root_cause, sid),
    )
    for label, fix in [("reference_fix", grading.reference_fix)] + [
        (f"alternate_fixes[{i}]", a) for i, a in enumerate(grading.alternate_fixes)
    ]:
        if fix.fix_type not in grading.allowed_fix_types:
            raise ScenarioError(
                f"{sid}: grading.{label} has fix_type {fix.fix_type!r}, which this scenario does not "
                f"accept (allowed_fix_types = {list(grading.allowed_fix_types)})"
            )

    failing_sql = _as_str_list(setup.get("failing_sql"), f"{sid}.setup.failing_sql")
    failing_sqlstate = _parse_sqlstate(setup.get("failing_sqlstate"), sid)
    if failing_sqlstate is None and any(not _SET_OR_RESET_RE.match(s) for s in failing_sql):
        raise ScenarioError(
            f"{sid}: setup.failing_sqlstate is required when setup.failing_sql has a statement "
            "that must fail (otherwise any error, even a syntax error, would count)"
        )

    return Scenario(
        id=sid,
        split=split,
        title=str(raw.get("title") or sid),
        root_cause=root_cause,
        user_prompt=str(raw.get("user_prompt") or "").strip(),
        base_dir=base_dir,
        index_sql=_as_str_list(setup.get("index_sql"), f"{sid}.setup.index_sql"),
        stats_file=stats_file,
        data_sql=_as_str_list(setup.get("data_sql"), f"{sid}.setup.data_sql"),
        workload=workload,
        grading=grading,
        failing_sql=failing_sql,
        failing_sqlstate=failing_sqlstate,
        assert_sql=_as_str_list(setup.get("assert_sql"), f"{sid}.setup.assert_sql"),
    )


def discover_scenarios(
    root: str | Path = DEFAULT_SCENARIO_ROOT,
    split: str | None = None,
) -> list[Scenario]:
    """Load every `scenario.toml` under `root` (optionally only one split), sorted by id."""
    root_path = Path(root)
    out = [load_scenario(p) for p in sorted(root_path.glob("*/*/scenario.toml"))]
    if split is not None:
        out = [s for s in out if s.split == split]
    return sorted(out, key=lambda s: s.id)


@dataclass(frozen=True)
class TrialEnv:
    """Everything a benchmark trial needs after the fault state and workload are in place."""

    scenario: Scenario
    clone: ClonedDatabase
    target_query_id: str
    ranking: list[dict[str, Any]]

    def mcp_server_command(self, profile: str = "A") -> list[str]:
        """argv for a fresh stdio MCP server process bound to this clone (read-only role)."""
        return [
            sys.executable,
            "-m",
            "pg_diag_mcp.cli",
            "--dsn",
            self.clone.readonly_dsn,
            "--profile",
            profile,
        ]


def _connect_with_unknown_str(dsn: str) -> psycopg.Connection[Any]:
    conn = psycopg.connect(dsn, autocommit=True)
    # psycopg 3 auto-prepares a statement after 5 executions (prepare_threshold=5); the
    # server may then switch to a GENERIC plan that ignores the parameter values, so the
    # replayed plan could differ from what the agent sees with EXPLAIN. Never prepare.
    conn.prepare_threshold = None
    # Send every parameter as an untyped literal so the server infers the column type;
    # this keeps $n parameter types (and therefore queryid) independent of Python types.
    conn.adapters.register_dumper(str, StrDumperUnknown)
    return conn


def _as_text_params(params: Sequence[Any]) -> list[Any]:
    return [None if p is None else str(p) for p in params]


class ScenarioRunner:
    """Builds per-trial clones in the exact fault state described by a scenario."""

    def __init__(
        self,
        admin_dsn: str = DEFAULT_ADMIN_DSN,
        readonly_base_dsn: str = DEFAULT_READONLY_DSN,
        app_base_dsn: str = DEFAULT_APP_DSN,
        template_db: str = "bench_template",
        reference_stats_file: Path = DEFAULT_REFERENCE_STATS,
    ) -> None:
        self.admin_dsn = admin_dsn
        self.reference_stats_file = reference_stats_file
        self.readonly_base_dsn = readonly_base_dsn
        self.app_base_dsn = app_base_dsn
        self.template_db = template_db
        self.manager = TemplateCloneManager(admin_dsn, readonly_base_dsn)
        self._roles_ready = False
        self._verified_stats_files: set[Path] = set()

    def _ensure_roles(self) -> None:
        if not self._roles_ready:
            self.manager.ensure_bench_roles()
            self._roles_ready = True

    # -- setup ---------------------------------------------------------------------

    def verify_stats_match_data(self, clone: ClonedDatabase, stats_file: Path) -> None:
        """Fail fast if the template was seeded at a different scale than `stats_file`.

        Planner stats (and every scenario's post_analyze_stats.json) were generated for one
        seed scale; importing them over a differently sized template would silently change
        plans and grades. Checked on the untouched clone (before setup), once per file.
        Only the template's reference stats are checked: a scenario may deliberately ship a
        stale `stats_file` whose row counts are *supposed* to disagree with the data.
        """
        if stats_file in self._verified_stats_files:
            return
        snap = load_stats_snapshot(stats_file)
        mismatches: list[str] = []
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            for rel in snap.get("relations", []):
                if rel.get("relkind") not in {"r", "p", "m"} or float(rel["reltuples"]) < 0:
                    continue
                cur.execute(
                    sql.SQL("SELECT count(*) FROM {}.{}").format(
                        sql.Identifier(rel["schemaname"]), sql.Identifier(rel["relname"])
                    )
                )
                row = cur.fetchone()
                actual = int(row[0]) if row else 0
                expected = float(rel["reltuples"])
                # ANALYZE's reltuples is an estimate for large tables: allow 2% (min 100 rows).
                if abs(actual - expected) > max(100.0, 0.02 * expected):
                    mismatches.append(f"{rel['relname']}: stats {expected:,.0f} vs data {actual:,}")
        if mismatches:
            raise ScenarioError(
                f"Statistics file {stats_file.name} does not match the seeded data "
                f"(was bench_template seeded at another scale?): " + "; ".join(mismatches)
            )
        self._verified_stats_files.add(stats_file)

    def apply_setup(self, clone: ClonedDatabase, scenario: Scenario) -> None:
        """index_sql -> failing_sql -> stats import -> data_sql -> assert_sql (order is
        load-bearing, see module doc).

        `{db}` in setup SQL is replaced by the quoted clone name, e.g.
        `ALTER DATABASE {db} SET work_mem = '1MB'` (database-level settings are not copied by
        CREATE DATABASE ... TEMPLATE, so they must be applied per clone). They take effect for
        every later connection: workload replay, the MCP server and grader measurements.
        """
        db_ident = '"' + clone.db_name.replace('"', '""') + '"'
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            for stmt in scenario.index_sql:
                cur.execute(stmt.replace("{db}", db_ident))
        if scenario.failing_sql:
            with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
                for stmt in scenario.failing_sql:
                    sql_text = stmt.replace("{db}", db_ident)
                    if _SET_OR_RESET_RE.match(sql_text):
                        cur.execute(sql_text)
                        continue
                    try:
                        cur.execute(sql_text)
                    except psycopg.Error as exc:
                        expected = scenario.failing_sqlstate
                        if exc.sqlstate != expected:
                            raise ScenarioError(
                                f"{scenario.id}: setup.failing_sql failed with SQLSTATE "
                                f"{exc.sqlstate}, expected {expected}: {sql_text[:120]}: {exc}"
                            ) from exc
                        continue
                    raise ScenarioError(
                        f"{scenario.id}: setup.failing_sql statement unexpectedly succeeded: "
                        f"{sql_text[:120]}"
                    )
                # A failed statement's effects on pgstat counters (e.g. n_dead_tup from a
                # rolled-back import) are flushed now, not whenever this backend exits.
                cur.execute("SELECT pg_stat_force_next_flush()")
        restore_stats_file(
            clone.admin_dsn,
            scenario.stats_file,
            clear_existing=True,
            skip_missing_relations=True,
        )
        with psycopg.connect(clone.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            for stmt in scenario.data_sql:
                cur.execute(stmt.replace("{db}", db_ident))
            # Push this backend's pgstat counters (n_dead_tup, n_mod_since_analyze, ...) now.
            cur.execute("SELECT pg_stat_force_next_flush()")
            for stmt in scenario.assert_sql:
                sql_text = stmt.replace("{db}", db_ident)
                try:
                    cur.execute(sql_text)
                    row = cur.fetchone()
                except psycopg.Error as exc:
                    raise ScenarioError(
                        f"{scenario.id}: setup.assert_sql failed: {sql_text[:120]}: {exc}"
                    ) from exc
                if row is None or row[0] is not True:
                    raise ScenarioError(
                        f"{scenario.id}: setup.assert_sql did not return true: {sql_text[:120]}"
                    )

    def reset_statement_stats(self, clone: ClonedDatabase) -> None:
        with psycopg.connect(self.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT pg_stat_statements_reset(0::oid, oid, 0::bigint) "
                "FROM pg_database WHERE datname = %s",
                (clone.db_name,),
            )

    def replay_workload(self, clone: ClonedDatabase, scenario: Scenario) -> None:
        app_dsn = replace_dsn_dbname(self.app_base_dsn, clone.db_name)
        with _connect_with_unknown_str(app_dsn) as conn, conn.cursor() as cur:
            for item in scenario.workload:
                for params in item.param_sets():
                    cur.execute(to_psycopg_sql(item.sql, len(params)), _as_text_params(params))
                    if cur.description is not None:
                        cur.fetchall()

    def statement_ranking(self, clone: ClonedDatabase) -> list[dict[str, Any]]:
        """bench_app statements of this clone, ordered by total_exec_time."""
        with psycopg.connect(self.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT queryid::text, query, calls, total_exec_time,
                       shared_blks_hit + shared_blks_read AS total_buffers
                FROM pg_stat_statements
                WHERE dbid = (SELECT oid FROM pg_database WHERE datname = %s)
                  AND userid = (SELECT oid FROM pg_roles WHERE rolname = 'bench_app')
                ORDER BY total_exec_time DESC
                """,
                (clone.db_name,),
            )
            return [
                {
                    "query_id": r[0],
                    "query": r[1],
                    "calls": int(r[2]),
                    "total_exec_time_ms": float(r[3]),
                    "total_buffers": int(r[4]),
                }
                for r in cur.fetchall()
            ]

    def target_query_id(self, clone: ClonedDatabase, scenario: Scenario) -> str:
        """queryid of the target via `EXPLAIN (VERBOSE)` (text matching is unreliable:
        pg_stat_statements also normalizes constants such as `LIMIT 20` into `$n`)."""
        target = scenario.target
        params = _as_text_params(target.params[0] if target.params else [])
        with _connect_with_unknown_str(clone.admin_dsn) as conn, conn.cursor() as cur:
            cur.execute(
                f"EXPLAIN (VERBOSE, FORMAT JSON) {to_psycopg_sql(target.sql, len(params))}",
                params,
            )
            row = cur.fetchone()
        qid = row[0][0].get("Query Identifier") if row else None
        if qid is None:
            raise ScenarioError(
                f"{scenario.id}: EXPLAIN (VERBOSE) returned no Query Identifier "
                "(is compute_query_id enabled?)"
            )
        return str(qid)

    def verify_target_ranking(
        self, clone: ClonedDatabase, scenario: Scenario, qid: str
    ) -> tuple[str, list[dict[str, Any]]]:
        ranking = self.statement_ranking(clone)
        if not any(r["query_id"] == qid for r in ranking):
            raise ScenarioError(
                f"{scenario.id}: target queryid {qid} not found in pg_stat_statements after replay"
            )
        by_time = ranking[0]["query_id"]
        by_buf = max(ranking, key=lambda r: r["total_buffers"])["query_id"]
        if qid != by_time or qid != by_buf:
            raise ScenarioError(
                f"{scenario.id}: target query must rank #1 by total_exec_time and total buffers "
                f"(time #1={by_time}, buffers #1={by_buf}, target={qid})"
            )
        return qid, ranking

    # -- lifecycle -------------------------------------------------------------------

    @contextmanager
    def prepared_clone(
        self,
        scenario: Scenario,
        prefix: str = "trial",
        strategy: str = "FILE_COPY",
    ) -> Iterator[ClonedDatabase]:
        """Clone + setup only (used by the grader); dropped on exit."""
        self._ensure_roles()
        with self.manager.isolated_trial_db(
            template_db=self.template_db, prefix=prefix, strategy=strategy
        ) as clone:
            self.verify_stats_match_data(clone, self.reference_stats_file)
            self.apply_setup(clone, scenario)
            yield clone

    @contextmanager
    def trial(
        self,
        scenario: Scenario,
        prefix: str = "trial",
        strategy: str = "FILE_COPY",
    ) -> Iterator[TrialEnv]:
        """Full trial environment: clone -> setup -> reset statements -> replay -> verify."""
        with self.prepared_clone(scenario, prefix=prefix, strategy=strategy) as clone:
            # The queryid probe (EXPLAIN VERBOSE as bench_admin) is itself recorded by
            # pg_stat_statements; run it BEFORE the reset so the agent can never spot the
            # target via include_system=True. queryid depends only on the parse tree and
            # relation OIDs, which are identical before and after replay.
            target_qid = self.target_query_id(clone, scenario)
            self.reset_statement_stats(clone)
            # Only this clone's application statements may be visible to the agent: drop
            # entries left by dropped databases (and the runner's probes in the maintenance
            # database) so they neither leak other scenarios nor push the target out of
            # pg_stat_statements.max.
            self.manager.purge_orphan_statement_stats()
            self.manager.reset_maintenance_db_statement_stats()
            self.replay_workload(clone, scenario)
            query_id, ranking = self.verify_target_ranking(clone, scenario, target_qid)
            self.manager.reset_maintenance_db_statement_stats()  # the ranking probe itself
            yield TrialEnv(scenario=scenario, clone=clone, target_query_id=query_id, ranking=ranking)
