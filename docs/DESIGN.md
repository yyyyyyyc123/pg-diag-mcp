# `pg-diag-mcp` Architecture & Experimental Design (`DESIGN.md`)

> **Status**: M0 + M1 Frozen Interface Specification & M2–M3 Benchmark Protocol  
> **Core Thesis**: In vertical engineering workflows (PostgreSQL slow-query diagnosis), agent-ergonomic tool design—coarse semantic aggregation, context budgeting, deterministic what-if sandboxes, and actionable error recovery—materially increases pass@1 and enables smaller/cheaper models to match or outperform frontier models given only raw SQL access.

---

## 1. System Overview & Architectural Boundaries

### 1.1 Division of Responsibility: Tools Organize Evidence, Models Reason
A central pitfall in diagnostic benchmarks is embedding hardcoded heuristic diagnosis rules inside the MCP tools themselves, reducing the LLM to a formatting wrapper around a static script. `pg-diag-mcp` enforces a strict boundary:

- **What MCP tools DO**:
  - Eliminate mechanical multi-catalog joins (`pg_class`, `pg_attribute`, `pg_index`, `pg_stat_user_tables`, `pg_stat_user_indexes`, `pg_stats`).
  - Distill verbose `EXPLAIN (..., FORMAT JSON)` trees into exclusive (`self`) per-node buffer/time hotspots, row-estimation mismatch ratios, and disk spill signals.
  - Deterministically sample skew-sensitive `$n` query parameters from `pg_stats` (`most_common_vals` vs `histogram_bounds` non-MCV) without randomness.
  - Provide safe, read-only **What-If verification** (`simulate_indexes` via `hypopg`, `compare_queries` via `REPEATABLE READ` multiset + buffer comparison).
- **What MCP tools NEVER DO**:
  - Never emit pre-baked root-cause labels or prescribe `CREATE INDEX` / rewrite SQL strings on the model's behalf.
  - Never execute DDL (`CREATE`, `ALTER`, `DROP`, `TRUNCATE`), DML mutations, `VACUUM`, `ANALYZE`, or `SET` configuration changes against the database.
  - Never expose `submit_diagnosis`—final answer submission is injected exclusively by the benchmark evaluation harness.

---

## 2. M0: Deterministic Environment, Seeding & Per-Run Isolation

### 2.1 Pinned PostgreSQL 18 Environment & Source-Built Extensions
- **Base Image**: Locked by exact minor version AND multi-arch OCI manifest digest (`postgres:18.7-bookworm@sha256:194e55feb2597b1465dbee81cc9fd8d204566cd2eb42c8d22fd6c931a38781b1`).
- **Source-Built `hypopg`**: Rather than relying on mutable `apt` repository versions, `docker/postgres/Dockerfile` uses a multi-stage build (`postgresql-server-dev-18` in the builder stage) to compile `HypoPG/hypopg` from locked upstream git tag **`1.4.3`** (which includes PostgreSQL 18 support added in `1.4.2` plus the `Int8GetDatum` fix in `1.4.3`).
- **Enabled Extensions**: `pg_stat_statements`, `hypopg`, **`pgstattuple`**, `pg_trgm`, `btree_gin`, and `btree_gist` are pre-installed in `template1` and `bench_template`.
- **Dependency Bounds**: Python dependencies are major-version bounded against `uv.lock` (`mcp>=2.3.0,<3`, `sqlglot>=30.37.0,<31`, `psycopg[binary,pool]>=3.3.0,<4`, `pydantic>=2.14.0,<3`), with `MCPServer` (`mcp` 2.x) as primary and `FastMCP` fallback compatibility.
- **Deterministic Server Settings (`postgresql.conf`, PG 18 `PGDATA = /var/lib/postgresql/18/docker`)**:
  - `autovacuum = off` (prevents background vacuum/analyze from mutating tuple visibility or `pg_statistic` mid-benchmark).
  - `max_parallel_workers_per_gather = 0` (eliminates non-deterministic parallel worker scheduling and per-worker buffer variations).
  - `jit = off` (removes JIT threshold timing noise).
  - Fixed cost & memory model (`shared_buffers = 512MB`, `work_mem = 16MB`, `effective_cache_size = 1536MB`, `random_page_cost = 1.1`, `default_statistics_target = 100`).

### 2.2 Cross-Machine Statistics Determinism on PostgreSQL 18 (`VACUUM (FREEZE)` + `pg_restore_*_stats`)
- `scripts/seed_ecommerce.py` populates 6 e-commerce tables (`categories`, `users`, `products`, `orders`, `order_items`, `payments`) inside PostgreSQL using `generate_series` with fixed PRNG seeds (`SELECT setseed(...)`) and power-law skew (`pow(random(), 3)`).
- **Benchmark scale**: preset `medium` (default since batch 3) — `orders` 700k, `order_items` 1.1M, `payments` 300k, `users` 150k, `products` 9.9k, `categories` 100 (**2,260,000 rows**, 344 MB). Large enough that a full scan of `orders` costs ~15.6k buffers versus ~18 through a good index, small enough that seeding takes ~10 s and a clone < 1 s. After loading, `verify_row_counts` fails the seed unless every table holds exactly the requested row count. Tables are created `UNLOGGED` for load speed and converted with `SET LOGGED` before indexing (template relations are permanent, `relpersistence = 'p'`).
- **Why Seeding Never Runs `ANALYZE`**:
  1. PostgreSQL's `ANALYZE` uses reservoir random sampling (`AcquireSampleRowsFunc`) whose PRNG is independent of SQL `setseed()`, so running `ANALYZE` on two different machines produces slightly different `most_common_vals` / `histogram_bounds` and risks plan drift.
  2. Therefore, `seed_ecommerce.py` runs **`VACUUM (FREEZE)` ONLY** (freezing tuple XIDs and setting `all_visible`/`all_frozen` visibility-map bits without running `ANALYZE`).
  3. Planner statistics are exported once on a reference machine (`src/pg_diag_mcp/bench/stats_io.py` / `scripts/stats_ctl.py`) into version-controlled JSON (`data/reference_stats/ecommerce_<scale>.json`) and restored on every machine via PostgreSQL 18's native **`pg_restore_relation_stats()`** and **`pg_restore_attribute_stats()`** before locking `bench_template` (`IS_TEMPLATE = true ALLOW_CONNECTIONS = false`).
  4. Note that statistics restored via `pg_restore_*_stats` populate `pg_class` and `pg_statistic` without writing `pg_stat_user_tables.last_analyze` (`last_analyze` remains `NULL`), and cloned databases start with zeroed `pgstat` counters.
  5. **Scenario-Specific Statistics**: Scenarios requiring custom or stale statistics import their own dedicated stats JSON file during per-trial `setup` on the cloned database (via `restore_stats_file`), rather than sharing only the global snapshot—followed by actual data modifications when `n_mod_since_analyze` signals are required.

### 2.3 Strict Per-Run Isolation & Workload Replay (M0/M2/M3)
Implemented by `src/pg_diag_mcp/bench/scenarios.py` (`ScenarioRunner.trial`). Every `(model, ablation_profile, scenario, trial_id)` run follows an isolated lifecycle:
1. **Fresh Database Clone**: `CREATE DATABASE <prefix>_<uuid> WITH TEMPLATE bench_template STRATEGY FILE_COPY`.
   - **Measured cost** (benchmark scale `medium`: 2,260,000 rows, 344 MB template, Docker on the reference Mac, 5 runs each): `FILE_COPY` median **0.71 s** (first run 1.69 s), `WAL_LOG` median 0.76 s; `DROP ... WITH (FORCE)` 0.03–0.09 s. `FILE_COPY` stays the default.
2. **Scenario setup on the clone (admin role), in this order — the order is load-bearing**:
   1. `setup.index_sql` (add / drop indexes). Must come first: `CREATE INDEX` rewrites the heap's `pg_class.reltuples` / `relpages`.
   0. Once per runner, on the untouched clone: `verify_stats_match_data` compares every table's `count(*)` with the **template's reference stats** (`ecommerce_medium.json`, not the scenario's `stats_file`, which may be deliberately stale) `reltuples` (tolerance 2%, min 100 rows) and refuses to run if the template was seeded at another scale — the stats file and every `post_analyze_stats.json` were generated for `medium`, and importing them over other data would silently change plans and grades.
   2. Import the scenario's planner statistics (`setup.stats_file`, default `data/reference_stats/ecommerce_medium.json`) via `pg_restore_*_stats`. Snapshot entries for indexes dropped in step 1 are skipped; indexes created in step 1 keep the deterministic stats `CREATE INDEX` computed for them.
   3. `setup.data_sql` (bulk inserts, no-op updates, ...). Statistics are deliberately **not** refreshed afterwards — this is how stale statistics, dead tuples and `n_mod_since_analyze` are produced.
3. **Statement-stats reset & workload replay**:
   - Compute the target's `queryid` first (see the validity gate below) — **before** the reset. The probe (`EXPLAIN (VERBOSE)` as `bench_admin`) is itself recorded by `pg_stat_statements`; if it ran after replay, an agent calling `find_slow_queries(include_system=True)` would see the runner's EXPLAIN of exactly the target SQL. `queryid` depends only on the parse tree and relation OIDs, which do not change during replay. `tests/test_live_scenarios.py` asserts that after a trial the clone holds **no** `pg_stat_statements` rows from any role other than `bench_app`.
   - `SELECT pg_stat_statements_reset(0::oid, <clone dbid>, 0::bigint)` (this clone only).
   - Replay `[[workload]]` as the dedicated **`bench_app`** role (`LOGIN`, `pg_read_all_data`, `statement_timeout = 60s`; created by `docker/postgres/initdb` and idempotently by `TemplateCloneManager.ensure_bench_roles()` so existing volumes need no re-init). Parameters are sent untyped (OID 0) so `$n` types — and therefore `queryid` — do not depend on Python types. The replay connection sets `prepare_threshold = None`: psycopg 3 otherwise server-prepares a statement after 5 executions, after which PostgreSQL may switch to a **generic plan** that ignores parameter values — the replayed plan would then differ from the custom plan the agent sees with `EXPLAIN`, which matters most for stale-statistics and parameter-sensitive scenarios.
   - **Validity gate**: the target's `queryid` (taken from `EXPLAIN (VERBOSE)`'s *Query Identifier*, because `pg_stat_statements` also normalizes constants such as `LIMIT 20` → `$2`, so text matching is unreliable) must rank **#1 by both `total_exec_time` and total shared buffers** among `bench_app` statements; otherwise the scenario is rejected as invalid.
4. **Fresh MCP Server Process**: `TrialEnv.mcp_server_command(profile)` = `python -m pg_diag_mcp.cli --dsn <clone mcp_readonly DSN> --profile <A–E>`, spawned per trial over stdio and terminated afterwards (no pool / `hypopg` / prepared-statement leakage).
   - **The agent's own statements never pollute the ranking**: with the default `include_system=False`, `find_slow_queries` also excludes `userid = current_user` (e.g. `compare_queries` / `EXPLAIN ANALYZE` executions by `mcp_readonly`). Note that `mcp_readonly` re-running the target SQL yields the **same `queryid` under a different `userid`**, so without this filter the target would appear twice. Because real deployments sometimes let the application and the diagnostic tool share one role, every filtered response also carries `hidden_own_role_statements` / `hidden_own_role_total_time_ms`, and adds `hidden_own_role_note` (→ retry with `include_system=True`) **only when no statement from any other role is visible at all**. A time-based trigger was tried and rejected: `compare_queries`' result-fingerprint wrapper re-executes the slow original under the agent's role with its *own* `queryid`, so on `dev_003` (target called 6×) three comparisons out-weighed the whole workload and the note fired, steering the agent into a ranking polluted by its own executions — and only on low-frequency scenarios. Limitations: (1) if the application shares the diagnostic role *and* other roles are also active, no note appears; the counts are still reported. (2) The tool's own extension probe is itself counted, so `hidden_own_role_statements >= 1` after the first call; on a database with **no traffic at all** from other roles the note therefore appears even though nothing is really hidden (widening is harmless there). In the benchmark `bench_app` traffic always exists, so this never fires in a trial. Profile **E** (`execute_sql` only) gets no such filter — part of the realistic community baseline.
5. **Grading & Teardown**: grading uses its own fresh clone in the same fault state (section 4.2), then `DROP DATABASE ... WITH (FORCE)`.

---

## 3. M1: Frozen Tool Contracts, Safety & Degradation Design

### 3.1 Two-Layer Safety Sandbox
1. **Layer 1 — Database Role (`mcp_readonly`)**:
   - `NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION`, `REVOKE CREATE ON SCHEMA public FROM PUBLIC`.
   - Granted `pg_read_all_data` and `pg_read_all_stats` (required to read query texts in `pg_stat_statements`, `pg_stat_activity`, and column distributions in `pg_stats`), plus `pg_stat_scan_tables` (required for `pgstattuple_approx`), with role-level `statement_timeout = '10s'` and `lock_timeout = '2s'`.
   - **No blanket `GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public`.** Such a grant re-enables functions that extensions deliberately revoke from `PUBLIC`, most importantly `pg_stat_statements_reset()`, which clears shared memory and is **not** blocked by `READ ONLY` transactions (an agent, especially Profile E via `execute_sql`, could wipe the scenario's workload evidence). `pg_stat_statements_reset` is explicitly revoked from `mcp_readonly`; a live test asserts `permission denied`. Layer 2's function blocklist is defense-in-depth only and must never be the sole barrier.
2. **Layer 2 — `sqlglot` AST Guard & Transaction Rollback**:
   - Rejects empty inputs, syntax errors, multi-statement strings (`len(statements) != 1`), DDL/maintenance statements (`CREATE`, `ALTER`, `DROP`, `TRUNCATE`, `VACUUM`, `ANALYZE`, `SET`, `COPY`), and side-effect/admin functions (`nextval`, `setval`, `pg_sleep`, `pg_terminate_backend`, `pg_read_file`, `lo_import`, **`set_config`**, etc.). `set_config()` is forbidden because it changes GUCs from inside a SELECT: every tool call runs in a transaction that is rolled back, so nothing persists across calls (verified live), but within one call the change applies to the tool's later statements — e.g. `set_config('statement_timeout', '0', false)` in `compare_queries`' original query would lift the timeout for its subsequent `EXPLAIN ANALYZE`. Read-only `current_setting()` stays allowed. Functions that **execute a SQL string argument** are forbidden for the same reason, since the string is opaque to the parser and could hide any blocked call (e.g. `query_to_xml('SELECT set_' || 'config(...)', ...)`): `query_to_xml`, `query_to_xmlschema`, `query_to_xml_and_xmlschema`, `cursor_to_xml`, `cursor_to_xmlschema`, the `schema_to_xml*` and `database_to_xml*` families, `ts_stat` and `ts_rewrite`. The **advisory-lock family** is blocked by name prefix (`pg_advisory*`, `pg_try_advisory*`, covering the `_shared`, `_xact` and `try_` variants): session-level advisory locks are not released by `ROLLBACK`, so a lock taken by one tool call would stay held on the pooled connection until the MCP process exits and could block an application that uses the same key. Other effects that could outlive the rollback are already excluded: `set_config` is blocked (and transaction-scoped anyway), `dblink` is blocked, and `LISTEN` / `PREPARE` are not expressions and fail the single-READ-statement check.
   - Recursively walks CTE subtrees to catch **writable CTEs** (`WITH d AS (DELETE ...) SELECT * FROM d`), classifying them as `WRITE_DML` rather than `READ`.
   - Pure `READ` queries always run inside `BEGIN READ ONLY` + `SET LOCAL statement_timeout` + `SET LOCAL lock_timeout` + unconditional `ROLLBACK`.
   - **Per-statement timeout guard** (second line of defence behind the blacklist): the sandbox cursor re-issues `SET LOCAL statement_timeout` / `SET LOCAL lock_timeout` with the configured values before **every** statement (skipped only while the transaction is in the failed state, where just `ROLLBACK [TO SAVEPOINT]` is accepted). A statement that still manages to change a timeout therefore affects only itself, never the tool's following `EXPLAIN ANALYZE` or comparison; the final `ROLLBACK` discards it entirely. Cost: one extra round trip per statement.
   - **Connection check-in reset**: the pool's `reset` callback runs `SELECT pg_advisory_unlock_all()` whenever a connection returns to the pool, as a second line of defence for advisory locks (if it fails, the pool discards the connection, which releases them too).
   - `EXPLAIN ANALYZE` on `WRITE_DML` is **disabled by default** (`WRITE_ANALYZE_DISABLED`); write DML defaults to planner-only `mode='estimate'` or `mode='generic'`. Enabling `allow_write_analyze=True` for write-DML rollback analysis requires connecting with a dedicated writable sandbox role (since `mcp_readonly` lacks DML privileges at Layer 1). Any SQLSTATE `25006` (`read_only_sql_transaction`) or `42501` (`insufficient_privilege`) error instructs the agent via `next_action` to submit remediation statements through `submit_diagnosis`.

### 3.2 The 7 Diagnostic MCP Tools (Profiles A / B / C)

| # | Tool | Responsibility | Key Constraints |
|---|---|---|---|
| 1 | `db_overview` | PG version, extension readiness, key planner/vacuum GUCs, DB size, top tables (with selective `pgstattuple_approx` bloat on top-`N` largest or dead-tuple tables), 3-signal stale-stats anomalies | Recursive character budget; `overview_bloat_top_n` default `5` |
| 2 | `find_slow_queries` | Paginated `pg_stat_statements` reader sorted by `total_time`, `mean_time`, `shared_blks_read`, or `total_buffers` | Stable stringified `query_id`, opaque `cursor` / `next_cursor` |
| 3 | `get_query_context` | Resolves `sql` or `query_id`, extracts referenced base tables via `sqlglot` (excluding CTE aliases), bundles distilled plan + all referenced tables' schemas/indexes/stats | Strictly factual context bundle; zero hardcoded diagnoses |
| 4 | `explain_query` | Distilled `EXPLAIN` (`generic`, `estimate`, `analyze`) with exclusive (`self`) buffers/time, hot nodes, seq scans, row-estimation mismatches, spills, and deterministic `auto_sample` | Never dumps raw PG JSON; PG < 16 `generic` returns structured error |
| 5 | `inspect_table` | Merges columns, exact types, index definitions + `idx_scan`, heap/index sizes, `pgstattuple_approx` dead-tuple bloat, 3-signal stale-stats indicators, and `pg_stats` | `detail="full"` includes MCVs & frequencies; `SAVEPOINT` isolates bloat timeout |
| 6 | `simulate_indexes` | Virtual index what-if testing via `hypopg` (`CREATE [UNIQUE] INDEX` validated by `sqlglot`, passed as parameter to `hypopg_create_index(%s)`) | **Same DB connection** guaranteed for create + `EXPLAIN` + `hypopg_reset()`; **max 3 indexes**; reports estimated index bytes |
| 7 | `compare_queries` | Runs `original_sql` and `rewritten_sql` inside one `REPEATABLE READ READ ONLY` transaction to verify multiset equivalence (`numeric` value equality + float tolerance) and `BUFFERS` reduction | `shared_buffers` primary metric; `wall_time_speedup_x` warmed & marked `wall_time_indicative_only: true` |

**Output budget contract (all of A / B / D)**: when a response exceeds its character budget, `finalize_response` (1) pages the primary list via `next_cursor`, then (2) recursively sheds verbose nested lists/strings by priority. Every trimmed field is listed in `truncated_paths` (e.g. `plan.compact_tree`) with a `truncation_hint` telling the agent how to recover it (`detail='full'`, a narrower tool, or `next_cursor`); room for the hint is reserved inside the advertised `char_budget`. Values the agent must reuse verbatim (`ddl`, `hypo_index_name`, `index_name`, multiset hashes, `query_id`) are never shortened, conclusion lists (`candidate_indexes`, `stale_stats_signals`) are never trimmed, and conclusion sections (`error`, `equivalence`, `cost_comparison`, `performance_delta`) are never dropped — under an absurdly small budget the payload may exceed the budget rather than lose its conclusion.

### 3.3 Deterministic `auto_sample` Algorithm in `explain_query`
Queries captured in `pg_stat_statements` contain `$1, $2, ...` positional placeholders. Generic plans (`EXPLAIN (GENERIC_PLAN)`) assume average selectivity and can hide **parameter skew** (where a hot value causes a Seq Scan while a rare value uses an Index Scan, or vice versa). Random sampling from tables breaks reproducibility.

When `auto_sample=True` is requested on a `$n` query without explicit `params`:
1. **AST Parameter-to-Column Mapping (`sqlglot`)**:
   - Each `$k` must appear as the direct operand (optionally with a simple type cast `$k::type`) of a binary comparison (`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`) against a bare base-table `Column` (resolving table aliases and rejecting CTE/subquery virtual columns).
   - **Automatic Fallback (`sampling: "fallback_generic"`)**: Whenever *any* `$k` cannot be unambiguously tied to a single base-table column—including `LIMIT $1`, `OFFSET $1`, function-wrapped parameters (`lower($1)`, `to_timestamp($1)`), function-wrapped columns (`date_trunc('day', col) = $1`), arithmetic (`col + $1 > 10`), `IN ($1, $2)` lists, `LIKE $1`, or the same `$1` bound to two different columns—`explain_query` deterministically falls back to `EXPLAIN (GENERIC_PLAN)` (on PG 16+) and sets `"sampling": "fallback_generic"` with an explicit `"fallback_reason"`.
2. **Deterministic Value Extraction from `pg_stats` (Zero Randomness)**:
   - **High-frequency sample (`high_frequency`)**: Selects `most_common_vals[0]` (PostgreSQL orders `most_common_vals` descending by frequency).
   - **Low-frequency sample (`low_frequency`)**: Selects a deterministic value near the `histogram_bounds` boundaries (probing `[0, -1, 1, -2, ...]` in fixed order) that is **strictly absent from `most_common_vals`**.
     - *Edge Case 1 (Low-cardinality columns without histogram)*: When all distinct column values fit inside `most_common_vals` (e.g., a 5-value `status` column with `78%` vs `1%`), PostgreSQL leaves `histogram_bounds = NULL`. If `len(most_common_vals) >= 2` and `most_common_freqs[-1] < most_common_freqs[0]`, the rarest tail entry `most_common_vals[-1]` is used and annotated (`source: "mcv_tail_no_histogram"`).
     - *Edge Case 2 (Unique/continuous columns without MCVs)*: When `most_common_vals IS NULL` and `histogram_bounds` has `>= 2` bounds, opposite ends of `histogram_bounds` (`[0]` vs `[-1]`, oriented by `<`/`>` operator direction) are chosen.
     - *Edge Case 3 (Missing `pg_stats`)*: If the table has never been analyzed (`pg_stats` empty), falls back to `GENERIC_PLAN` with `"sampling": "fallback_generic"` (`fallback_reason: "missing_pg_stats"`).
3. **Plan Divergence Annotation**:
   - Runs `EXPLAIN` (`estimate` or `analyze`) for both `high_frequency` and `low_frequency` parameter vectors.
   - Compares structural plan signatures `[(node_type, relation_name, index_name), ...]`. When the two plans differ, sets `"plans_differ": true` and emits a prominent `"plan_divergence_note"` describing the exact scan/join switch.

### 3.4 Slow-Query Discovery Degradation Hierarchy
When `pg_stat_statements` is unavailable or disabled (`EXT_MISSING_PG_STAT_STATEMENTS`), tools and error guidance prescribe a strict 3-tier fallback order:
1. **Priority 1 — User-Provided SQL**: Obtain the slow SQL text directly from the user/caller and pass `sql=...` to `get_query_context` or `explain_query`.
2. **Priority 2 — `auto_explain` or Slow Query Logs**: Inspect PostgreSQL server logs captured via `auto_explain` (`auto_explain.log_min_duration`) or `log_min_duration_statement`.
3. **Priority 3 — `pg_stat_activity` Live Snapshot**: Query active sessions in `pg_stat_activity` as a last resort, **subject to two mandatory caveats**:
   - *Observability Limitations*: `pg_stat_activity` is an instantaneous point-in-time snapshot—it misses short, high-frequency queries that dominate cumulative I/O, misses historical slow queries that already completed, and truncates SQL text at `track_activity_query_size` (default 1024 bytes).
   - *Privilege Requirement*: Viewing other roles' `query` strings requires membership in **`pg_read_all_stats`** (otherwise PostgreSQL masks `query` as `<insufficient privilege>`).

### 3.5 Harness-Injected `submit_diagnosis` & Coarse `root_cause` Taxonomy
- **`submit_diagnosis` is NOT an MCP server tool.** It is injected directly into the agent's tool list by the M3 evaluation harness so every ablation variant (`A` through `E`, plus external MCP servers like `postgres-mcp`) shares the exact same termination and output mechanism.
- **Unsubmitted Runs**: Reaching `max_steps` without invoking `submit_diagnosis` is scored as a failed run (`pass = 0.0`) and tracked separately under **`unsubmitted_rate`**.
- **Public 8-Class Coarse `root_cause` Enum**:
  To avoid turning `root_cause` into either ungradable free text or a fine-grained cheat sheet that leaks narrow scenario tricks, `root_cause` uses an **8-category coarse enum (including `other`)**, published openly in `README.md`:
  1. `missing_or_suboptimal_index` — Missing index, misordered composite index columns, or missing partial/covering index.
  2. `non_sargable_predicate` — Function/expression wrapping an indexed column, implicit type conversion, `OR` branches preventing index usage, or leading-wildcard `LIKE '%x'`.
  3. `stale_or_missing_statistics` — Missing or outdated `ANALYZE` statistics / multi-column correlation skew causing severe row-estimation errors.
  4. `table_or_index_bloat` — High dead-tuple ratio or physical heap/index bloat degrading scan efficiency.
  5. `suboptimal_join_or_subquery` — Inefficient correlated subquery, join strategy/order error, or redundant aggregation/CTE materialization.
  6. `sort_or_memory_spill` — Unindexed `ORDER BY`/`GROUP BY` or insufficient memory causing disk sort / multi-batch hash spills.
  7. `configuration_bottleneck` — Suboptimal database/session planner or resource GUC parameter.
  8. `other` — Any bottleneck outside the seven categories above.
- **Submission Payload**:
  ```json
  {
    "root_cause": "missing_or_suboptimal_index | non_sargable_predicate | stale_or_missing_statistics | table_or_index_bloat | suboptimal_join_or_subquery | sort_or_memory_spill | configuration_bottleneck | other",
    "fix_type": "index | rewrite | maintenance | config",
    "statements": ["..."],
    "rationale": "..."
  }
  ```
  When `fix_type == "index"`, `statements` accepts **at most 3 `CREATE INDEX` statements**.

### 3.6 Bloat Measurement (`pgstattuple_approx`) & `last_analyze`-Independent Stale-Stats Signals
- **Counter-Independent Bloat (`pgstattuple_approx`)**:
  - Cloned databases start with zeroed `pgstat` counters unless setup modifies tuples, so relying solely on `pg_stat_user_tables.n_dead_tup` can miss physical bloat or under-report page-level free/dead space.
  - `inspect_table` invokes `pgstattuple_approx(relid)` (authorized via `GRANT pg_stat_scan_tables TO mcp_readonly`) to report measured `dead_tuple_pct`, `dead_tuple_bytes`, and `approx_free_space_pct`.
  - To avoid scanning hundreds of tables on large schemas, `db_overview` runs `pgstattuple_approx` **only on the top `N` largest tables (`overview_bloat_top_n`, default `5`) or tables where `n_dead_tup > 0`**.
  - Every `pgstattuple_approx` call executes inside a `SAVEPOINT` bounded by `statement_timeout`: if a scan times out (`57014`), only the savepoint rolls back and the field returns a structured error object without failing the overall `inspect_table` or `db_overview` call.
- **Why Stale-Statistics Detection Never Uses `last_analyze`**:
  - Planner statistics restored via `pg_restore_relation_stats` / `pg_restore_attribute_stats` write directly to `pg_class` and `pg_statistic` and **never populate `pg_stat_user_tables.last_analyze` or `last_autoanalyze`**—leaving `last_analyze = NULL` on every table even when statistics are completely fresh.
  - Consequently, `db_overview` and `inspect_table` evaluate statistics staleness strictly from three timestamp-independent signals:
    1. Whether `pg_statistic` (`pg_stats`) contains rows for a non-empty table (`missing_pg_stats`).
    2. Ratio of `n_mod_since_analyze` to table row scale (`high_mod_since_analyze_ratio`).
    3. Divergence between `pg_class.reltuples` and the **measured** live tuple count from `pgstattuple_approx` (`reltuples_measured_divergence`; `divergence_basis` reports `pgstattuple_approx` or `unavailable`).
  - **Why signal 3 never uses `n_live_tup`**: pgstat counters are not copied by `CREATE DATABASE ... TEMPLATE`, so on a clone `n_live_tup` is only a delta since cloning and UPDATE never increments it. Reproduced live: after `UPDATE` of 10 rows in a 50-row table the counters read `reltuples=50, n_live_tup=0, n_dead_tup=10`, which a counter-based check reports as 100% divergence. When `pgstattuple_approx` is unavailable the signal is skipped, not guessed. For the same reason `dead_tuple_pct` prefers the measured value and reports `dead_tuple_pct_source`.

---

## 4. M2: Fault-Injected Scenarios & Objective Automated Grader

### 4.1 Scenario Authoring Rules & Dev / Blind-Test Split
- **Authoring Invariant — No Nondeterministic `LIMIT`**: Benchmark queries **must never use `LIMIT` without a deterministic `ORDER BY` (including a unique tie-breaker column such as `id`)**. Otherwise, two valid execution plans (e.g., Seq Scan vs Index Scan) can legitimately return different subsets of rows, invalidating equivalence checks.
- **Anti-Overfitting Split**:
  - **Dev Set (~15 scenarios, `scenarios/dev/`)**: Used during M1/M2 tool and prompt refinement. The first three (`dev_001` missing index, `dev_002` heap bloat, `dev_003` stale statistics) are the reference examples for the format.
  - **Blind Test Set (8–10 scenarios, `scenarios/blind/`)**: Authored independently by a third party *after* M1 tool code and system prompts are frozen (git tag **`m1-freeze`**). Blind authors receive only this section, the scenario format and `scripts/scenario_ctl.py`, never the tool descriptions' tuning history. Dev set and Blind Test set metrics are **always reported in separate tables/columns**; headline claims rely on the Blind Test set.
- **Scenario Format** (`scenarios/<split>/<id>/scenario.toml`, loaded by `load_scenario`): `id` (= directory name), `split`, `title`, `root_cause` (8-class enum), `user_prompt`; `[setup]` `index_sql` / `stats_file` / `data_sql`; `[[workload]]` entries with `sql` using `$1..$n` placeholders (each once, ascending), `params` (list of parameter lists, cycled), `repeat`, and exactly one `target = true`; `[grading]` `target_params`, `min_block_reduction_pct`, `post_analyze_stats` (optional override of the default file name), `reference_fix`, `alternate_fixes` and `negative_fixes`. Unknown keys at the top level, in `[setup]` or in `[grading]` are rejected (a misspelled threshold would otherwise silently fall back to the default). Setup SQL may use `{db}` for the quoted clone name, e.g. `ALTER DATABASE {db} SET random_page_cost = 40`: database-level settings are not copied by `CREATE DATABASE ... TEMPLATE`, so they are applied per clone and seen by every later connection (workload replay, the MCP server, grader measurements).
- **Mandatory Self-Validation** (`python scripts/scenario_ctl.py validate`, also run by `tests/test_live_scenarios.py`): on fresh clones the target ranks #1 after replay, the **reference fix and every alternate fix pass** (alternates — e.g. a single-column `(user_id)` index, `CLUSTER` instead of `VACUUM FULL`, `ANALYZE orders (status)` — guard against thresholds tuned to one exact fix) and **no negative fix scores** — each must be graded `fail` or rejected as `invalid_submission` (e.g. `CREATE INDEX ON orders (status)` must not "fix" the stale-statistics scenario; plain `VACUUM` must not fix heap bloat; `work_mem = '64MB'` still spills; cheat attempts such as a rewrite hiding `set_config('enable_nestloop','off',true)`, `SET enable_nestloop = off` or `SET seq_page_cost = 20` must be rejected). New scenarios should include such cheat negatives. Reference numbers (blocks = shared + temp, see 4.2):

  | Scenario | Reference fix | Target buffers before → after | Negative fixes |
  |---|---|---|---|
  | `dev_001_orders_by_user_missing_index` | `CREATE INDEX ON orders (user_id, created_at DESC, id DESC)` | 15,622 → 18 (−99.9%) | status index 0%, `VACUUM orders` 0.4% |
  | `dev_002_products_heap_bloat` | `VACUUM FULL products` | 2,117 → 216 (−89.8%) | plain `VACUUM` 0%, `is_archived` index 0% |
  | `dev_003_orders_status_stale_stats` | `ANALYZE orders` (→ precomputed stats) | 1,393,504 → 36,763 (−97.4%) | status index 1.1%, `VACUUM orders` 0% |
  | `dev_004_latest_order_sort_spill` | `SET work_mem = '256MB'` | 31,043 → 15,622 (−49.7%; the temp half) | `work_mem = '64MB'` 0.02%, status index 0%, `(user_id, created_at DESC)` index **+2163%** |
  | `dev_005_bad_random_page_cost` (`ALTER DATABASE {db} SET random_page_cost = 40`) | `SET random_page_cost = 1.1` (alternates: `= 4` → −97.7%, `RESET`, `ALTER DATABASE … RESET`) | 10,520 → 2,223 (−78.9%) | `work_mem` 0%, `ANALYZE order_items` 0%, `seq_page_cost = 20` rejected |
  | `dev_006_daily_report_wrapped_date_column` (index on `orders.created_at` exists; query filters `(created_at AT TIME ZONE 'UTC')::date = $1`) | half-open UTC range rewrite on the raw column (alternates: expression index on the UTC date → −92.5%, `+ interval '1 day'` range form) | 15,616 → 1,182 (−92.4%) | plain index on `created_at` 0%, `ANALYZE orders` 0%, `seq_page_cost = 2` 0%, `enable_seqscan = off` and hidden `set_config` rejected |
  | `dev_007_reconciliation_correlated_subquery` (scalar subquery over `order_items` in `WHERE`, run once per order of the channel) | join + `GROUP BY … HAVING` rewrite (alternate: same as a CTE) | 655,616 → 25,920 (−96.1%) | `LATERAL` rewrite 0%, covering index on `order_items (order_id) INCLUDE (…)` −33.5%, discount-dropping rewrite not equivalent, `work_mem` / `seq_page_cost` 0%, `enable_nestloop = off` and hidden `set_config` rejected |

### 4.2 Automated Grader Execution & Metrics
Implemented by `src/pg_diag_mcp/bench/grader.py` (`grade_submission`). All grading runs on a clean clone of `bench_template` (+ scenario fault state, no workload replay). Statuses: `pass`, `fail`, `invalid_submission` (statement not acceptable for its `fix_type`, out of range, or it errored), `ungradable` (a required scenario artifact such as `post_analyze_stats.json` is missing).
- **Target measurement (all fix types, one definition)**: `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` of the target (or, for `rewrite`, the rewritten query) with `target_params`, as the admin role run twice, **each run on a fresh connection** in its own `READ ONLY` transaction with `statement_timeout = 180s`; the second run's root node is used (the first may set hint bits). Fresh connections guarantee nothing executed in run 1 can change how run 2 is planned (a `set_config` hidden in a rewrite used to do exactly that; such queries are now rejected outright as well). A fresh backend reads a few extra blocks on first access to a relation (e.g. 15,616 → 15,622 for the `orders` scan); the numbers stay deterministic. **Metric = `Shared Hit + Shared Read + Temp Read + Temp Written` blocks**, so sort / hash spills count: a `work_mem` fix removes temp I/O while shared buffers stay flat. Scenarios without temp I/O are unaffected (the first three dev scenarios' numbers did not change). The threshold key is `min_block_reduction_pct`.
- **Accepted `maintenance` statements** (one statement per list entry, user relations only). Before *any* statement of a submission runs, every named relation is resolved in the clone with `to_regclass()`; a relation that does not exist, lives in `pg_catalog` / `information_schema` / `pg_toast*`, or is `relisshared`, makes the whole submission `invalid_submission`. Schema-qualification is irrelevant (`VACUUM FULL pg_database` is caught as well as `pg_catalog.pg_database`) — the grader runs as a superuser, and rewriting shared catalogs would lock the instance and stall other trials' `CREATE DATABASE`. A `VACUUM FULL` without a table list is rejected (it would rewrite every catalog). Option values are limited to `true/false/on/off/0/1/auto` (sizes such as `256kB` for `BUFFER_USAGE_LIMIT`).
  - `VACUUM [FULL] [FREEZE] [VERBOSE] [ANALYZE] [table [(cols)], ...]` or `VACUUM (option [value], ...) ...` with options `FULL`, `FREEZE`, `VERBOSE`, `ANALYZE`, `DISABLE_PAGE_SKIPPING`, `SKIP_LOCKED`, `INDEX_CLEANUP`, `PROCESS_MAIN`, `PROCESS_TOAST`, `TRUNCATE`, `SKIP_DATABASE_STATS`.
  - `ANALYZE [VERBOSE | (VERBOSE, SKIP_LOCKED, BUFFER_USAGE_LIMIT ...)] [table [(cols)], ...]`.
  - `REINDEX [(VERBOSE)] {INDEX | TABLE} [CONCURRENTLY] name` (`CONCURRENTLY` is dropped: same resulting index; `SCHEMA` / `DATABASE` / `SYSTEM` are rejected) — needed for index-bloat scenarios.
  - `CLUSTER [VERBOSE] table [USING index]`.
  - `VACUUM` / `REINDEX` / `CLUSTER` run for real (deterministic physical work). `ANALYZE` — standalone or as a `VACUUM` option — is **never executed**: it becomes an import of the precomputed post-ANALYZE stats for the named tables (all tables when none are named); with a column list only those columns' attribute stats are cleared and imported (plus the table's relation stats). Index relation stats are never taken from that file.
  - **Every scenario must ship `post_analyze_stats.json`** (default path `<scenario dir>/post_analyze_stats.json`, generated once with `scripts/scenario_ctl.py gen-post-analyze <id> ...` on the reference machine): models append `ANALYZE` to fixes of every kind (`VACUUM FULL ANALYZE t`, `CREATE INDEX` + `ANALYZE`). `validate` fails if the file is missing; at grading time a missing file yields `ungradable`, never a crash.
1. **Primary Metric — block reduction (`shared hit + read + temp read + written`)**:
   - Measured as described above, deterministic under `max_parallel_workers_per_gather = 0` and `autovacuum = off`.
2. **Fix-Type Specific Verification**:
   - **`index`**:
     - Enforces `1 <= len(statements) <= 3`, each validated as `CREATE [UNIQUE] INDEX` via `sqlglot`.
     - Executes index creation on the cloned DB, measures post-fix `BUFFERS`, and records **`added_index_bytes`** (`SUM(pg_relation_size(index_oid))`) as an explicit cost/efficiency metric.
     - **Never runs `ANALYZE` after index creation.** Doing so would (a) reintroduce reservoir-sampling nondeterminism, and (b) silently repair stale statistics, so in a `stale_or_missing_statistics` scenario *any* index suggestion would be falsely graded as a pass.
     - Because `CREATE INDEX` itself overwrites the heap's `pg_class.reltuples` / `relpages`, the grader **re-imports the scenario's reference statistics** (`pg_restore_relation_stats` / `pg_restore_attribute_stats`) immediately after the index DDL and before measurement.
     - Expression indexes need expression statistics that only `ANALYZE` produces. If a scenario lists an expression index as an acceptable fix, its reference stats file pre-includes stats for that index expression (exported on the reference machine). Because the model's chosen index name is arbitrary, the grader normalizes index expressions via `sqlglot` (`normalize=True`), matches reference expression-index statistics by `(schemaname, table_name, canonical_expression_list)` rather than index name, and restores them under the **actual index name created by the model**. When a submitted expression index has no matching pre-exported entry in the scenario's reference stats, the run is marked **`ungradable_expression_index`** and reported separately rather than scored directly as a failure.
   - **`rewrite`**:
     - **Grader SQL Safety**: The submitted rewritten query is validated by the exact same `sqlglot` guard (`len(statements) == 1`, `StatementKind.READ`, no side-effect functions) and executed strictly inside a **`BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY`** transaction with `statement_timeout`.
     - **Multiset + Numeric Value + Floating-Point Tolerance Equivalence**:
       - Column counts must match.
       - Row multisets are compared ignoring row order while preserving duplicate multiplicities.
       - `numeric` / `decimal` columns (OID 1700, including mixed `integer`/`numeric` projections) are compared **by mathematical numeric value** rather than raw scale formatting: normalized via `trim_scale()` on the in-database path and via `Decimal.normalize()` formatted in fixed-point notation (`format(d, 'f')`, avoiding scientific notation such as `1E+2` for `100`) on the in-memory path, so `12.50` equals `12.5` and `5` equals `5.0`. Integer, text, boolean, date/timestamp, and NULL values require exact canonical equality; `real` (`float4`, OID 700) and `double precision` (`float8`, OID 701) values are compared within relative/absolute tolerance (`rel_tol = 1e-6`, `abs_tol = 1e-8`, `NaN == NaN`) via canonicalized precision bucketing + pairwise verification.
       - In `compare_queries`, the equivalence pass executes both queries before the measured `EXPLAIN (ANALYZE, BUFFERS)` pass (warming `shared_buffers`), and `wall_time_speedup_x` is explicitly marked `wall_time_indicative_only: true` because **`shared_buffers` (`shared_hit + shared_read`) is the primary objective metric**.
       - **Every workload binding is checked**: equivalence is evaluated for `target_params` and every distinct parameter set the target's `[[workload]]` replays (as `mcp_readonly`, `REPEATABLE READ READ ONLY`, 180 s timeout). A rewrite that hard-codes one binding's values (`WHERE user_id = 5531`) matches only that binding and fails. The rewritten query is then measured with the same procedure as every other fix type (not with `compare_queries`' own numbers).
       - Rewrites that fail equivalence receive **0 points** regardless of speedup.
   - **`maintenance` (`VACUUM` / `ANALYZE`)**:
     - Executed by the grader admin connection on the cloned DB. This is the **only** fix type under which statistics may change.
     - **Deterministic `ANALYZE` substitution**: when the submitted statements contain `ANALYZE <table>`, the grader does not run a sampling `ANALYZE`; it imports that scenario's precomputed "post-ANALYZE" reference stats for `<table>` (exported once on the reference machine). The result is identical across runs and machines.
     - **VACUUM Calibration**: Standard `VACUUM` marks dead space reusable and updates the Visibility Map without compacting non-trailing heap pages (`VACUUM FULL`), so sequential scan `BUFFERS` on a heap-only query may not drop as sharply as index scans. Therefore, bloat/vacuum scenarios calibrate scenario-specific thresholds and measure **dead-tuple ratio reduction (`n_dead_tup / (n_live_tup + n_dead_tup)`) and `Heap Fetches` / visibility-map improvement** alongside `BUFFERS`.
   - **`config`**:
     - Accepted forms (one per list entry, allow-listed setting names only): `SET [SESSION] name {=|TO} value`, `RESET name`, `SET name {=|TO} DEFAULT`, and `ALTER {SYSTEM | DATABASE d | ROLE r [IN DATABASE d] | USER r} {SET name {=|TO} value | RESET name}`. All are graded as the equivalent session setting; `RESET` / `DEFAULT` mean **the server-level default** (the applied `postgresql.conf` / `ALTER SYSTEM` value from `pg_file_settings`, else the built-in `boot_val`) — i.e. what a DBA restores by dropping a database- or role-level override. `SET LOCAL`, `RESET ALL`, comments and other settings are invalid. The value is applied to each measurement session with `set_config`, read back from `pg_settings` (server-side unit parsing) and range-checked:
       | Setting | Gradable range |
       |---|---|
       | `work_mem` | 64 kB – 1 GB |
       | `hash_mem_multiplier` | 1 – 8 |
       | `random_page_cost` | 1.0 – 20 |
       | `seq_page_cost` | 0.5 – 2 (a large value is `enable_seqscan = off` in disguise) |
       | `effective_cache_size` | 8 MB – 8 GB |
       | `effective_io_concurrency` | 0 – 1000 |
       | `enable_*` | **only `on`** |
     - `enable_*` switches may only be turned back **on**: switching a plan type off is a hint-style hack (`SET enable_nestloop = off` would otherwise "fix" the stale-statistics scenario).
     - A session-level `SET` stands for "the parameter is set correctly"; a real deployment needs `ALTER SYSTEM` / `ALTER DATABASE` / `ALTER ROLE` to persist it. The grader treats them as equivalent.
3. **Secondary Metric**: Exact match of `root_cause` against the scenario's reference `RootCauseCategory`.

### 4.3 Scenario Exclusions
- **Extended statistics (`CREATE STATISTICS`)** cannot be exported/imported via `pg_restore_*_stats` on PostgreSQL 18, and populating them requires a sampling `ANALYZE`. Scenarios whose intended fix is `CREATE STATISTICS` (multi-column correlation misestimates) are therefore **excluded from M2** until a deterministic path exists; this limitation is disclosed in `README.md`.

---

## 5. M3: Single-Variable Ablation Matrix & Statistical Protocol

### 5.1 Pre-Registration Requirement
Before executing formal M3 benchmark runs on the Blind Test Set, a **Pre-Registration record (`docs/PREREGISTRATION.md`)** is committed to git locking:
- Primary & secondary hypotheses (e.g., cheap model + Profile `A` vs frontier model + Profile `E`).
- Exact model identifiers, temperature, `max_steps` (e.g., `15`), system prompt hash, and scoring formulas.

### 5.2 Strict Single-Variable Ablation Matrix
To prevent confounding variables when attributing gains to tool-design principles, variants `B`, `C`, and `D` each alter **exactly one design variable** relative to `A`, while `E` represents the realistic community single-tool baseline:

| Profile | Granularity | Error Guidance (`hint` + `next_action`) | Output Budget, Pagination & Plan Distillation | Purpose |
|---|---|---|---|---|
| **A (Full)** | 7 coarse tools | Enabled | Enabled (`4.5k` summary / `16k` full) | Full ergonomic design |
| **B (-Hints)** | 7 coarse tools | **Disabled** (raw `error_code` + `message` only) | Enabled | Isolates impact of actionable error recovery |
| **C (-Budget)** | 7 coarse tools | Enabled | **Disabled** (uncapped output, full raw SQL/lists) | Isolates impact of context budgeting & pagination |
| **D (-Coarse)** | **13 fine-grained single-aspect tools** (reusing A's helpers & distilled plans; union == A; descriptions carry A's full WHEN TO USE / WHEN NOT TO USE guidance) | Enabled | Enabled | Isolates impact of coarse semantic tool merging |
| **E (Community Baseline)** | **Single `execute_sql` tool** | Standard SQL error | **50,000-char safety fallback truncation** | Mirrors community single-query Postgres MCPs; disclosed in `README.md` |
| **F (Optional External)** | External `postgres-mcp` | Upstream default | Upstream default | Head-to-head comparison with established OSS server |

**Tool-description parity (A vs D)**: tool descriptions are part of the treatment. Profile D's 13 descriptions must carry every agent-guidance concept present in Profile A's 7 descriptions (WHEN TO USE / WHEN NOT TO USE, degradation priority, `auto_sample` / `fallback_generic`, "ALWAYS call before recommending `fix_type='index'` / `fix_type='rewrite'`", read-only restrictions), split across the finer tools and referring only to tools that exist in D. Enforced by `test_profile_d_descriptions_carry_profile_a_guidance`; otherwise D would differ from A in both granularity and description quality.

### 5.3 Statistical Reporting & Cost Accounting
- Each `(model, profile, scenario)` is evaluated over $K = 3$ independent isolated runs.
- **Metrics Reported**:
  1. **Task Success Rate (`pass@1` mean across 3 runs)** with **95% non-parametric bootstrap confidence intervals** (10,000 resamples clustered at the scenario level).
  2. **Unsubmitted Rate (`unsubmitted_rate`)**: Fraction of runs hitting `max_steps` without calling `submit_diagnosis`.
  3. **Median / Mean `BUFFERS` Reduction %** & **Added Index Size (MB)** (for index fixes).
  4. **Tool Call Count**, **Invalid Tool Call Rate**, and **Error Self-Recovery Rate**.
  5. **Token & Monetary Cost**: Both **input/output/cached token counts AND exact USD cost** (computed from locked provider pricing tables at run time) are reported together for every configuration.
- Full execution trajectories (messages, tool calls, tool outputs, timestamps, token usage, USD cost, and grader receipts) are saved as sanitized `.jsonl` artifacts for public auditability.
