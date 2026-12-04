# pg-diag-mcp

**Agent-ergonomic PostgreSQL slow-query diagnostic MCP Server + Multi-Model Tool-Design Ablation Benchmark.**

> Can a fast, inexpensive model armed with well-designed coarse-grained diagnostic tools outperform a frontier model given only raw `execute_sql`?

Full architecture, M0–M3 experimental design, safety invariants, and statistical methodology are documented in [`docs/DESIGN.md`](docs/DESIGN.md).

## Highlights

- **7 Coarse-Grained, Context-Budgeted Tools** (`db_overview`, `find_slow_queries`, `get_query_context`, `explain_query`, `inspect_table`, `simulate_indexes`, `compare_queries`) — tools eliminate mechanical catalog stitching and plan noise while leaving root-cause reasoning to the model.
- **Deterministic Skew-Aware `auto_sample`**: `explain_query(..., auto_sample=True)` deterministically samples high-frequency (`most_common_vals`) and low-frequency (`histogram_bounds` non-MCV) parameter bindings from `pg_stats` without randomness, annotates plan divergence, and falls back to `EXPLAIN (GENERIC_PLAN)` (`sampling: "fallback_generic"`) when `sqlglot` cannot unambiguously map a parameter to a column (`LIMIT $1`, `func($1)`, `IN (...)`).
- **Two-Layer Read-Only Safety**: Dedicated read-only PostgreSQL role (`pg_read_all_data` + `pg_read_all_stats`) + `sqlglot` AST single-statement & writable-CTE guard. Never executes DDL or maintenance commands.
- **Deterministic What-If Verification**:
  - `simulate_indexes`: Same-connection zero-disk virtual index verification via `hypopg` (capped at max 3 candidate indexes, tracking added index byte size).
  - `compare_queries`: Read-only `REPEATABLE READ` execution comparing `BUFFERS` (`shared_hit + shared_read`) and order-independent multiset equivalence (with floating-point tolerance).
- **100% Reproducible Benchmark Infrastructure**: Locked PostgreSQL `17.2-bookworm`, `autovacuum=off`, `max_parallel_workers_per_gather=0`, `VACUUM (FREEZE, ANALYZE)` frozen template database, per-trial isolated database clone (`STRATEGY FILE_COPY`) + fresh MCP server process, and workload replay before every trial.

## Benchmark Submission Contract & Public `root_cause` Taxonomy

In benchmark evaluations, **`submit_diagnosis` is injected by the evaluation harness** and is not part of any MCP server. Hitting `max_steps` without calling `submit_diagnosis` is scored as a failure and tracked separately via **`unsubmitted_rate`**.

Primary grading executes `statements` on an isolated cloned database to measure `BUFFERS` reduction, added index byte size (max 3 indexes), or multiset equivalence. Secondary grading checks `root_cause` against the **8-class coarse enum**:

| `root_cause` Enum Value | Scope |
|---|---|
| `missing_or_suboptimal_index` | Missing index, wrong composite column order, or missing partial/covering index |
| `non_sargable_predicate` | Function/expression on indexed column, implicit cast, `OR` disabling index scan, leading-wildcard `LIKE '%x'` |
| `stale_or_missing_statistics` | Missing/outdated `ANALYZE` statistics or multi-column correlation skew |
| `table_or_index_bloat` | Excessive dead-tuple ratio or physical heap/index bloat requiring `VACUUM` |
| `suboptimal_join_or_subquery` | Inefficient correlated subquery, join order/method choice, or unnecessary materialization |
| `sort_or_memory_spill` | Unindexed `ORDER BY`/`GROUP BY` or `work_mem` disk sort / multi-batch hash spills |
| `configuration_bottleneck` | Suboptimal planner or server GUC configuration |
| `other` | Any performance bottleneck outside the 7 categories above |

## Single-Variable Ablation Profiles (`A`–`E`)

- **`A` (Full)**: All 7 coarse-grained tools + structured `{error_code, message, hint, next_action}` + character budgets & pagination.
- **`B` (-Hints)**: Identical to `A`, except `hint` and `next_action` are stripped from errors.
- **`C` (-Budget)**: Identical to `A`, except output truncation and pagination caps are disabled.
- **`D` (-Coarse)**: Identical error guidance and budgets to `A`, but split into 10 fine-grained single-view tools.
- **`E` (Community Single-Tool Baseline)**: Modeled after standard community PostgreSQL MCP servers exposing a single read-only `execute_sql` tool, equipped with a **50,000-character fallback output truncation** to prevent catastrophic context-window overflow.

## Quick Start (MCP Server)

```bash
uvx --from . pg-diag-mcp --dsn "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/ecommerce"
```

## Milestone Status

- [x] **M0**: `docs/DESIGN.md`, repository skeleton, locked PG 17.2 + `hypopg` + `pg_stat_statements` Docker setup, configurable 10M-row deterministic e-commerce generator, snapshot & `TEMPLATE` clone manager.
- [x] **M1**: 7 diagnostic MCP tools (`auto_sample`, same-connection `hypopg`, float-tolerant `compare_queries`, 3-tier degradation), 2-layer safety sandbox, ablation profiles `A`–`E`, unit tests.
- [ ] **M2**: Dev & Blind-Test scenario suites + workload replay + automated `BUFFERS`/equivalence/bloat grader.
- [ ] **M3**: Pre-registration + multi-model LiteLLM runner + bootstrap CIs + token & USD cost reports.
- [ ] **M4**: Final benchmark charts, demo GIF, MCP directory publishing.
