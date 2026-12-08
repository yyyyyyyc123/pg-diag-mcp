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
- **Reproducible Benchmark Infrastructure**: PostgreSQL `18.7` pinned by digest + source-built `hypopg 1.4.3`, `autovacuum=off`, `max_parallel_workers_per_gather=0`; template seeded with `VACUUM (FREEZE)` only and planner statistics imported via PG18 `pg_restore_*_stats` (never a sampling `ANALYZE`); per-trial clone (`STRATEGY FILE_COPY`, ~0.7 s for the 2.26M-row template) → scenario setup → workload replay as `bench_app` → fresh MCP server process.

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
- **`D` (-Coarse)**: Identical error guidance, budgets and description guidance to `A`, but split into 13 fine-grained single-view tools.
- **`E` (Community Single-Tool Baseline)**: Modeled after standard community PostgreSQL MCP servers exposing a single read-only `execute_sql` tool, equipped with a **50,000-character fallback output truncation** to prevent catastrophic context-window overflow. Unlike `find_slow_queries` (which hides the caller's own statements by default, reports how many it hid, and warns when the application seems to share the diagnostic role), raw `pg_stat_statements` reads in `E` also show the agent's own executions — as in real community servers.

## Quick Start (MCP Server)

```bash
uvx --from . pg-diag-mcp --dsn "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/ecommerce"
```

## Benchmark Scenarios (M2)

```bash
# 1. Seed the template (default scale `medium`, 2.26M rows; uses the committed reference stats)
.venv/bin/python scripts/seed_ecommerce.py
# 2. List / self-validate scenarios (reference fix must pass, negative fixes must fail)
.venv/bin/python scripts/scenario_ctl.py list
.venv/bin/python scripts/scenario_ctl.py validate
# 3. Build one ready trial (clone + setup + bench_app replay) and print the MCP command
.venv/bin/python scripts/scenario_ctl.py trial dev_001_orders_by_user_missing_index --hold
```

Scenarios live in `scenarios/<dev|blind>/<id>/scenario.toml`; the format, setup order (indexes → stats import → data changes) and grader rules are specified in `docs/DESIGN.md` §2.3 and §4. Grading counts shared **and temp** blocks, so `work_mem` spills are measurable; `config` fixes are accepted as `SET` statements for an allow-listed set of planner/memory settings (`enable_*` only when switched back on). Known limitation: `CREATE STATISTICS` scenarios are excluded (extended stats cannot be imported on PG18).

## Milestone Status

- [x] **M0**: `docs/DESIGN.md`, repository skeleton, pinned PG 18.7 + source-built `hypopg` + `pg_stat_statements` + `pgstattuple` Docker setup, deterministic e-commerce generator (`tiny` … `10m`, default `medium`), PG18 statistics export/import, `TEMPLATE` clone manager.
- [x] **M1**: 7 diagnostic MCP tools (`auto_sample`, same-connection `hypopg`, float-tolerant `compare_queries`, 3-tier degradation), 2-layer safety sandbox, ablation profiles `A`–`E`, unit tests.
- [x] **M2**: Scenario runner (clone → setup → `bench_app` replay → validity gate), deterministic grader, agent harness and dry-run script (`scripts/dry_run.py`); **22 self-validating scenarios**: 12 dev scenarios (six target classes × 2; used for the DeepSeek dry runs of Profiles A, D and E, fixes listed in DESIGN 5.4) and **10 blind scenarios** (`scenarios/blind/blind_001`–`blind_010`: index ×2, non-sargable ×2, statistics ×2, join/subquery ×2, bloat ×1, configuration ×1), authored independently after the final `m1-freeze` (tool code, descriptions, error texts, `submit_diagnosis` schema and system prompt locked). The blind set was first run by the pre-registered M3 matrix.
- [x] **M3**: Pre-registration locked at tag `prereg-v1` ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)), multi-model LiteLLM matrix runner (resumable, budget-capped, DeepSeek cache-hit/miss and off-peak cost accounting), two-stage cluster bootstrap CIs, exact sign-flip tests with Holm / fixed-sequence correction. Blind run: 3 DeepSeek configurations (`deepseek-flash` without / with thinking, `deepseek-v4-pro` with thinking) × profiles × 10 blind scenarios × K = 3 = **360 trials**, $9.40 at standard price; results, audit archive and the disclosed deviations in [`results/m3-blind/`](results/m3-blind/).
- [ ] **M4**: Final benchmark charts, demo GIF, MCP directory publishing.
